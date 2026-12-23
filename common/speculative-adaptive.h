#pragma once

#include <algorithm>
#include <cstdint>

// Adaptive draft depth controller for MTP speculative decoding (draft-mtp-adaptive).
//
// Hysteresis state machine with a climb counter and a weighted drop-pressure
// accumulator. The depth N climbs one step after N_CLIMB(N) consecutive verifies
// that accepted every drafted token. The climb cost is low at the floor and at
// depth, high in the middle: 2 at depth 1, 4 at depth 2, 6 at depth 3, then
// 5/4/3/2 from depth 4 upward. Getting from the floor to depth 3 needs only 6
// full accepts, but pushing past 3 (where prose acceptance collapses) costs 6
// full accepts of 3-token drafts, which predictable content clears quickly and
// marginal content never does. Any miss adds (n_draft - n_accepted) to a
// drop-pressure accumulator; when it reaches depth * 5 the depth drops one step
// and the pressure resets. A near miss (n_draft-1) adds 1, a total miss adds
// n_draft, so high depths fall quickly while low depths hold. The drop budget
// scales with depth but never drops below 20, so shallow depths shed bad content
// quickly without collapsing to the floor on a few bad rounds; deep depths hold
// a little longer. At the floor no pressure accumulates at all. The depth starts
// at the floor max(1, --spec-draft-n-min-adaptive) and stays in
// [floor, n_max]; --spec-draft-n-max bounds the upper end of the adaptive
// range.
struct common_speculative_adaptive {
    int n_cur   = 0; // current adaptive draft depth N
    int n_climb = 0; // consecutive verifies that accepted every drafted token
    int n_drop  = 0; // accumulated drop pressure: sum of (n_draft - n_accepted)

    // consecutive full accepts needed to climb one step from depth N; low at the
    // floor and at depth, high in the middle where acceptance is marginal
    static int climb_threshold(int depth) {
        switch (depth) {
            case 1: return 2;
            case 2: return 4;
            case 3: return 6;
            case 4: return 5;
            case 5: return 4;
            case 6: return 3;
            default: return 2; // depth >= 7
        }
    }

    // accumulated (n_draft - n_accepted) needed to drop one step from depth N;
    // scaled by depth, with a floor so shallow depths do not collapse too fast
    static int drop_pressure(int depth) {
        return std::max(depth * 5, 20);
    }

    // reset to the floor max(1, n_min_adaptive), bounded by the ceiling n_max;
    // the controller climbs from there once acceptance feedback arrives
    void reset(int n_max, int n_min_adaptive) {
        const int cap   = std::max(1, n_max);
        const int floor = std::max(1, n_min_adaptive);

        n_cur   = std::min(floor, cap);
        n_climb = 0;
        n_drop  = 0;
    }

    // feed one verification result: n_draft is the number of tokens this
    // implementation drafted, n_accepted the number the target accepted
    // Cost-aware path (lane-310 D170, HQ112 ruling): with a measured round time (draft + verify, us) the depth is the
    // cap with the most expected tokens per us. Per position k: q[k] = P(first k drafts accepted | k drafted) and
    // r[k] = P(k drafted | cap >= k) (p-min cuts drafts short), both EMAs over rounds. Expected tokens at cap d =
    // 1 + sum_{k<=d} q[k] r[k]; cost = a + b * sum_{k<=d} r[k], the line through the EMA round times of the two
    // most-sampled drafted counts. Positions never drafted extrapolate geometrically from the last two. One step per round, and only
    // when the neighbour beats the current cap by more than 1%. The hysteresis path below (no timing) keeps its
    // full-accept pressure reset; production passes timing, so that reset no longer decides any depth.
    static constexpr int    MAXD  = 16;
    static constexpr double ALPHA = 1.0 / 32;
    double q[MAXD + 1] = {};
    double r[MAXD + 1] = {};
    int    nq[MAXD + 1] = {};
    int    nr[MAXD + 1] = {};
    double tm[MAXD + 1] = {}; // EMA round time (us) by drafted count
    int    nt[MAXD + 1] = {};
    int64_t n_timed = 0;

    static double ema(double cur, double x, int n) {
        const double a = std::max(ALPHA, 1.0 / (n + 1)); // plain mean while warming up
        return cur + a * (x - cur);
    }

    void observe(int n_draft, int n_accepted, int64_t t_round_us) {
        for (int k = 1; k <= std::min(n_cur, MAXD); ++k) {
            r[k] = ema(r[k], k <= n_draft ? 1.0 : 0.0, nr[k]); nr[k]++;
        }
        for (int k = 1; k <= std::min(n_draft, MAXD); ++k) {
            q[k] = ema(q[k], n_accepted >= k ? 1.0 : 0.0, nq[k]); nq[k]++;
        }
        const int n = std::min(n_draft, MAXD);
        tm[n] = ema(tm[n], (double) t_round_us, nt[n]); nt[n]++;
    }

    // expected tokens per us at cap d (0 when nothing is measured yet)
    double rate(int d) const {
        // cost line through the two most-sampled drafted counts
        int i = -1, j = -1;
        for (int n = 1; n <= MAXD; ++n) {
            if (!nt[n]) continue;
            if (i < 0 || nt[n] > nt[i]) { j = i; i = n; } else if (j < 0 || nt[n] > nt[j]) { j = n; }
        }
        if (i < 0) {
            return 0;
        }
        // Tile-cliff-aware cost model (Wave 4D-2):
        //   1. Anchor the fallback linear prior at the most-sampled depth i with slope clamped so
        //      a = tm[i] - b * i >= 1.0 ALWAYS holds (a cliff between i and j can never inflate a + b*i != tm[i]).
        //   2. When depth d has direct timing samples (nt[d] > 0), blend tm[d] directly (w = nt[d] / (nt[d] + 2.0))
        //      so both upward GPU tile cliffs (N=8->9, N=16->17) and downward WMMA speedups (EXL3 N=4->5) are
        //      respected instead of masked by a 2-point global line.
        const double b_raw = j < 0 ? 0.06 * tm[i] : (tm[i] - tm[j]) / (i - j);
        const double b_cap = (i > 0 && tm[i] > 1.0) ? ((tm[i] - 1.0) / i) : 0.0;
        const double b     = std::min(std::max(b_raw, 0.0), b_cap);
        double tok = 1, drafted = 0, qk = 1, rk = 1, qp = 1;
        for (int k = 1; k <= d && k <= MAXD; ++k) {
            // a thinly sampled position leans on the geometric guess (prior weight 8 rounds)
            const double guess = std::min(qk, qk * qk / std::max(qp, 1e-6));
            const double qn = (nq[k] * q[k] + 8 * guess) / (nq[k] + 8);
            qp = qk; qk = qn;
            rk = nr[k] ? r[k] : rk;
            tok += qk * rk; drafted += rk;
        }
        // For unmeasured d, extrapolate from the nearest measured neighbor rather than across a cliff.
        int near = i;
        for (int n = 1; n <= MAXD; ++n) {
            if (nt[n] && std::abs(n - d) < std::abs(near - d)) {
                near = n;
            }
        }
        const double b_loc    = std::min(b, (near > 0 && tm[near] > 1.0) ? ((tm[near] - 1.0) / near) : 0.0);
        const double a_loc    = std::max(tm[near] - b_loc * near, 1.0);
        const double cost_lin = std::max(a_loc + b_loc * drafted, 1.0);
        double cost = cost_lin;
        if (d >= 1 && d <= MAXD && nt[d] > 0) {
            const double w        = (double) nt[d] / (nt[d] + 2.0);
            const double full_lin = std::max(a_loc + b_loc * d, 1.0);
            const double cost_dir = std::max(tm[d] * (cost_lin / full_lin), 1.0);
            cost = cost_lin + w * (cost_dir - cost_lin);
        }
        return tok / cost;
    }

    void update(int n_draft, int n_accepted, int n_max, int n_min_adaptive, int64_t t_round_us) {
        if (t_round_us < 0) {
            update(n_draft, n_accepted, n_max, n_min_adaptive);
            return;
        }
        if (n_draft <= 0) {
            return;
        }
        observe(n_draft, n_accepted, t_round_us);
        const int cap = std::max(1, std::min(n_max, MAXD)), floor = std::min(std::max(1, n_min_adaptive), cap);
        // one probe round one step deeper every 64 rounds keeps the deeper estimate fresh as content changes
        if (++n_timed % 64 == 0 && n_cur < cap) {
            n_cur++;
            return;
        }
        // Pick global best depth in [floor, cap] and step 1 toward it (escapes non-convex GPU tile-cliff valleys)
        const double here = rate(n_cur);
        int    best_d = n_cur;
        double best_r = here;
        for (int d = floor; d <= cap; ++d) {
            if (d == n_cur) continue;
            const double rd = rate(d);
            if (rd > best_r) {
                best_r = rd;
                best_d = d;
            }
        }
        if (best_d != n_cur && best_r > here * 1.01) {
            n_cur += (best_d > n_cur) ? 1 : -1;
        }
    }

    void update(int n_draft, int n_accepted, int n_max, int n_min_adaptive) {
        if (n_draft <= 0) {
            return;
        }

        const int cap   = std::max(1, n_max);
        const int floor = std::max(1, n_min_adaptive);

        if (n_accepted == n_draft) {
            n_drop = 0;

            // full acceptance: reset the drop pressure, accumulate the climb streak
            if (n_cur < cap && ++n_climb >= climb_threshold(n_cur)) {
                n_cur++;
                n_climb = 0;
            }
        } else {
            n_climb = 0;

            // any miss adds (n_draft - n_accepted) to the drop pressure; drop one
            // step when the accumulated pressure reaches the depth-scaled budget
            if (n_cur > floor) {
                n_drop += n_draft - n_accepted;
                if (n_drop >= drop_pressure(n_cur)) {
                    n_cur--;
                    n_drop = 0;
                }
            }
        }
    }
};
