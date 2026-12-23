#undef NDEBUG

#include "speculative-adaptive.h"

#include <cassert>
#include <cstdio>

static void test_reset(void) {
    common_speculative_adaptive ctrl;

    // cold start at the floor max(1, n_min_adaptive)
    ctrl.reset(8, 1);
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_climb == 0);
    assert(ctrl.n_drop == 0);

    // the default adaptive floor of 3 starts the controller at depth 3
    ctrl.reset(8, 3);
    assert(ctrl.n_cur == 3);

    // the ceiling clamps the cold start to n_max
    ctrl.reset(1, 3);
    assert(ctrl.n_cur == 1);
}

static void test_climb(void) {
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1); // ceiling 8, cold start at the floor 1

    // depth 1 climbs after 2 consecutive full accepts
    ctrl.update(1, 1, 8, 1);
    assert(ctrl.n_cur == 1);
    ctrl.update(1, 1, 8, 1);
    assert(ctrl.n_cur == 2);

    // a miss resets the climb streak
    ctrl.update(2, 1, 8, 1); // near miss
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_climb == 0);

    // depth 2 climbs after 4 consecutive full accepts
    for (int i = 0; i < 3; ++i) {
        ctrl.update(2, 2, 8, 1);
        assert(ctrl.n_cur == 2);
    }
    ctrl.update(2, 2, 8, 1);
    assert(ctrl.n_cur == 3);

    // depth 3 is the barrier: 6 consecutive full accepts to reach depth 4
    for (int i = 0; i < 5; ++i) {
        ctrl.update(3, 3, 8, 1);
        assert(ctrl.n_cur == 3);
    }
    ctrl.update(3, 3, 8, 1);
    assert(ctrl.n_cur == 4);

    // a full accept of a draft truncated below the depth (e.g. clamped by the
    // server context bound) counts as a full accept, not as a miss
    ctrl.update(3, 3, 8, 1); // depth 4, only 3 tokens drafted, all accepted
    assert(ctrl.n_climb == 1);
    assert(ctrl.n_drop == 0);

    // depth 4-5 need 5 consecutive full accepts
    for (int i = 0; i < 4; ++i) {
        ctrl.update(4, 4, 8, 1);
    }
    assert(ctrl.n_cur == 5);

    // depth 5 needs 4 consecutive full accepts
    for (int i = 0; i < 3; ++i) {
        ctrl.update(5, 5, 8, 1);
        assert(ctrl.n_cur == 5);
    }
    ctrl.update(5, 5, 8, 1);
    assert(ctrl.n_cur == 6);

    // depth 6 needs 3 consecutive full accepts
    for (int i = 0; i < 2; ++i) {
        ctrl.update(6, 6, 8, 1);
        assert(ctrl.n_cur == 6);
    }
    ctrl.update(6, 6, 8, 1);
    assert(ctrl.n_cur == 7);

    // depth 7+ needs 2 consecutive full accepts
    ctrl.update(7, 7, 8, 1);
    assert(ctrl.n_cur == 7);
    ctrl.update(7, 7, 8, 1);
    assert(ctrl.n_cur == 8);

    // the ceiling blocks further climbs
    for (int i = 0; i < 8; ++i) {
        ctrl.update(8, 8, 8, 1);
    }
    assert(ctrl.n_cur == 8);

    // no feedback for a zero-length draft
    ctrl.update(0, 0, 8, 1);
    assert(ctrl.n_cur == 8);
    assert(ctrl.n_climb == 0);
}

static void test_drop(void) {
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1); // cold start at the floor

    // at the floor no pressure accumulates at all
    for (int i = 0; i < 100; ++i) {
        ctrl.update(1, 0, 8, 1);
    }
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_drop == 0);

    // climb to depth 3 (2 + 4 full accepts)
    for (int i = 0; i < 2; ++i) {
        ctrl.update(1, 1, 8, 1);
    }
    for (int i = 0; i < 4; ++i) {
        ctrl.update(2, 2, 8, 1);
    }
    assert(ctrl.n_cur == 3);

    // at depth 3 the drop budget is floored at 20: a total miss adds 3, so
    // 7 misses drop one step
    for (int i = 0; i < 6; ++i) {
        ctrl.update(3, 0, 8, 1);
        assert(ctrl.n_cur == 3);
    }
    assert(ctrl.n_drop == 18);
    ctrl.update(3, 0, 8, 1);
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_drop == 0);

    // at depth 2 the budget is floored at 20: a near miss adds 1, so 20 near
    // misses drop one step (the depth-1 collapse needs real sustained failure)
    for (int i = 0; i < 19; ++i) {
        ctrl.update(2, 1, 8, 1);
        assert(ctrl.n_cur == 2);
    }
    assert(ctrl.n_drop == 19);
    ctrl.update(2, 1, 8, 1);
    assert(ctrl.n_cur == 1);

    // back at the floor, misses no longer accumulate pressure
    for (int i = 0; i < 100; ++i) {
        ctrl.update(1, 0, 8, 1);
    }
    assert(ctrl.n_cur == 1);
    assert(ctrl.n_drop == 0);

    // deep depths hold a little longer: at depth 5 the budget is 25, a total
    // miss adds 5, so 5 misses drop one step
    ctrl.reset(8, 1);
    ctrl.n_cur = 5; // simulate a controller that already climbed to 5
    for (int i = 0; i < 4; ++i) {
        ctrl.update(5, 0, 8, 1);
        assert(ctrl.n_cur == 5);
    }
    assert(ctrl.n_drop == 20);
    ctrl.update(5, 0, 8, 1); // 20 + 5 = 25 -> drop
    assert(ctrl.n_cur == 4);
    assert(ctrl.n_drop == 0);
}

static void test_full_accept_resets_pressure(void) {
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1);
    ctrl.n_cur = 3;

    // accumulate pressure, then a full accept wipes it out
    for (int i = 0; i < 5; ++i) {
        ctrl.update(3, 1, 8, 1); // near miss: +2 pressure at depth 3
    }
    assert(ctrl.n_drop == 10);
    ctrl.update(3, 3, 8, 1);
    assert(ctrl.n_drop == 0);

    // the miss pressure uses the drafted count, not the depth: a truncated
    // draft (2 tokens at depth 3) with 1 accepted adds 1, not 2
    ctrl.update(2, 1, 8, 1);
    assert(ctrl.n_drop == 1);
}

static void test_floor(void) {
    common_speculative_adaptive ctrl;

    // with the floor at 2 the depth never drops below 2, no matter how bad
    // the content gets
    ctrl.reset(8, 2);
    for (int i = 0; i < 1000; ++i) {
        ctrl.update(2, 0, 8, 2);
    }
    assert(ctrl.n_cur == 2);
    assert(ctrl.n_drop == 0);

    // climbs still work from the floor
    for (int i = 0; i < 4; ++i) {
        ctrl.update(2, 2, 8, 2);
    }
    assert(ctrl.n_cur == 3);

    // and drops stop at the floor, not below it
    for (int i = 0; i < 100; ++i) {
        ctrl.update(3, 0, 8, 2);
    }
    assert(ctrl.n_cur == 2);
}

// lane-310 D170: the timed path picks the cap with the most tokens per us (round = 240 ms + 17 ms per drafted token)
static int run_cost_aware(const double * q, int n_max, int start) {
    common_speculative_adaptive ctrl;
    ctrl.reset(n_max, 1);
    ctrl.n_cur = start;
    uint32_t s = 12345;
    auto u = [&s]() { s = s * 1664525u + 1013904223u; return (s >> 8) / 16777216.0; };
    int hist[17] = {};
    for (int i = 0; i < 4000; ++i) {
        const int d = ctrl.n_cur;
        int acc = 0;
        while (acc < d && u() < q[acc + 1] / q[acc]) {
            acc++;
        }
        ctrl.update(d, acc, n_max, 1, (int64_t) (240000 + 17000 * d));
        if (i >= 2000) {
            hist[ctrl.n_cur]++;
        }
    }
    int best = 1;
    for (int d = 1; d <= 16; ++d) {
        if (hist[d] > hist[best]) best = d;
    }
    return best;
}

static void test_cost_aware(void) {
    // tokens/round 1 + sum q: d3 = 2.88 / 291 ms beats d2 2.53 / 274 and d4 2.98 / 308
    const double mid[] = { 1.0, 0.90, 0.63, 0.35, 0.10, 0.03, 0.01, 0.0, 0.0 };
    assert(run_cost_aware(mid, 6, 2) == 3);
    assert(run_cost_aware(mid, 6, 6) == 3);
    // high acceptance climbs to the ceiling; poor acceptance falls to the floor
    const double hi[]  = { 1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84 };
    assert(run_cost_aware(hi, 6, 1) == 6);
    const double lo[]  = { 1.0, 0.10, 0.01, 0.001, 0.0, 0.0, 0.0, 0.0, 0.0 };
    assert(run_cost_aware(lo, 6, 4) == 1);
    // no timing = the hysteresis path, unchanged
    common_speculative_adaptive ctrl;
    ctrl.reset(8, 1);
    ctrl.update(1, 1, 8, 1, -1);
    ctrl.update(1, 1, 8, 1, -1);
    assert(ctrl.n_cur == 2);
}

static void test_tile_cliff(void) {
    // Non-linear GPU tile cliff: d=1..7 sit on a cheap 240 + 8*d ms curve (BN=8 tile),
    // while d>=8 jumps +140 ms (crossing into a slower verify tile). Even with strong
    // acceptance at d=8 (q8=0.60), d=7 beats d=8 in tok/s:
    //   d=7: ~6.14 tok / 296 ms = 20.7 tok/s
    //   d=8: ~6.74 tok / 444 ms = 15.2 tok/s
    // A 2-point global linear fit through d=6,7 would falsely climb onto d=8 and stay there;
    // tile-cliff-aware tm[d] blending must stay at d=7.
    const double hi_acc[] = { 1.0, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55 };
    common_speculative_adaptive ctrl;
    ctrl.reset(9, 1);
    ctrl.n_cur = 5;
    uint32_t s = 54321;
    auto u = [&s]() { s = s * 1664525u + 1013904223u; return (s >> 8) / 16777216.0; };
    int hist[17] = {};
    for (int i = 0; i < 4000; ++i) {
        const int d = ctrl.n_cur;
        int acc = 0;
        while (acc < d && u() < hi_acc[acc + 1] / hi_acc[acc]) {
            acc++;
        }
        const int64_t t_us = (d <= 7) ? (240000 + 8000 * d) : (380000 + 8000 * d);
        ctrl.update(d, acc, 9, 1, t_us);
        if (i >= 2000) {
            hist[ctrl.n_cur]++;
        }
    }
    int best = 1;
    for (int d = 1; d <= 16; ++d) {
        if (hist[d] > hist[best]) best = d;
    }
    assert(best == 7);

    // Opposite (beneficial) WMMA crossover: d=4 (N=5) is FASTER than d=3 (N=4) because
    // cooperative-matrix kicks in at N=5 (e.g. EXL3 cm1_min_n=5). Controller must prefer d=4 over d=3.
    const double mild[] = { 1.0, 0.70, 0.45, 0.25, 0.15, 0.02, 0.01 };
    common_speculative_adaptive ctrl2;
    ctrl2.reset(6, 1);
    ctrl2.n_cur = 3;
    int hist2[17] = {};
    for (int i = 0; i < 4000; ++i) {
        const int d = ctrl2.n_cur;
        int acc = 0;
        while (acc < d && u() < mild[acc + 1] / mild[acc]) {
            acc++;
        }
        const int64_t t_us = (d <= 3) ? (260000 + 18000 * d) : (265000 + 18000 * (d - 4));
        ctrl2.update(d, acc, 6, 1, t_us);
        if (i >= 2000) {
            hist2[ctrl2.n_cur]++;
        }
    }
    int best2 = 1;
    for (int d = 1; d <= 16; ++d) {
        if (hist2[d] > hist2[best2]) best2 = d;
    }
    assert(best2 == 4);
}

int main(void) {
    test_cost_aware();
    test_tile_cliff();
    test_reset();
    test_climb();
    test_drop();
    test_full_accept_resets_pressure();
    test_floor();

    printf("test-speculative-adaptive: all tests OK\n\n");

    return 0;
}
