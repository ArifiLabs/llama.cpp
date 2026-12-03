// lane-304 D891: FLASH_ATTN_EXT row identity, row r of an nb-row batch vs the same row alone (nb = 1), same K/V data and
// the same mask row; the alone run may use a different KV padding (FARC_PAD_ALONE, cells all masked), as a plain decode
// step sees a differently padded cache than a verify batch. Shape by env: FAGC_HS, FAGC_HSV (V head size, default HS), FAGC_NHKV, FAGC_GQA; FAGC_KV / FAGC_NB
// lists; FAGC_PAD = batch padding; FAGC_F16ACC=1 = f16 accumulation; FARC_PLANT=1 = 4-f16-ulp change in the alone run's Q
// (must report rows_equal < nb: the comparison can see a one-ulp move); plant_moved = planted alone != unplanted alone (the
// plant reached the output at all); FARC_PLANT_ULPS / FARC_PLANT_ALL size it. One JSON line per (kv, nb).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static std::vector<long long> list(const char * env, const char * dflt) {
    std::vector<long long> v; std::stringstream ss(getenv(env) ? getenv(env) : dflt); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(atoll(x.c_str()));
    return v;
}

// one FA over nb query rows; q rows / mask rows given; K/V = first kv cells of kd / vd, then pad masked cells
static std::vector<float> run(ggml_backend_t be, int64_t hs, int64_t hsv, int64_t nh_kv, int64_t gqa, long long kv, long long pad,
                              const std::vector<float> & qd, long long nb, const std::vector<long long> & vis,
                              const std::vector<ggml_fp16_t> & kd, const std::vector<ggml_fp16_t> & vd, int * rc,
                              long long zero_from_all = -1, const char * pad_fill = nullptr) {
    const long long kva = kv + pad;
    ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh_kv * gqa, 1);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, kva, nh_kv, 1);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hsv, kva, nh_kv, 1);
    ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kva, nb, 1, 1);
    ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) hs), 0.0f, 0.0f);
    if (!getenv("FAGC_F16ACC")) ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(q, qd.data(), 0, ggml_nbytes(q));
    for (auto pr : { std::make_pair(k, &kd), std::make_pair(v, &vd) }) {
        const int64_t d = pr.first->ne[0];
        // FARC_ZERO_ONLY=K|V: only that tensor's tail is zeroed / filled; the other keeps real data (which product leaks)
        const char * zo = getenv("FARC_ZERO_ONLY");
        const long long zero_from = (zo && zo[0] != (pr.first == k ? 'K' : 'V')) ? -1 : zero_from_all;
        std::vector<ggml_fp16_t> h((size_t) (d * kva * nh_kv), ggml_fp32_to_fp16(0.0f));
        // lane-304 D1240 FARC_PAD_FILL: padded cells [kv, kva) (masked for every row) hold this value instead of 0 (stale KV)
        // FARC_PAD_FILL_ONLY=K|V: fill only that tensor (NaN in K would poison S even where V is zeroed)
        const char * pfo = getenv("FARC_PAD_FILL_ONLY");
        if (pad_fill && (!pfo || pfo[0] == (pr.first == k ? 'K' : 'V'))) for (int64_t hd = 0; hd < nh_kv; ++hd) for (long long c = kv; c < kva; ++c)
            for (int64_t e = 0; e < d; ++e) h[(size_t) ((hd * kva + c) * d + e)] = ggml_fp32_to_fp16((float) atof(pad_fill));
        // FARC_TAIL_K / FARC_TAIL_V: value of the masked tail [zero_from, kv) (default 0); correct masking = same bits for any value
        const char * tv = getenv(pr.first == k ? "FARC_TAIL_K" : "FARC_TAIL_V");
        if (zero_from >= 0 && tv) for (int64_t hd = 0; hd < nh_kv; ++hd) for (long long c = zero_from; c < kv; ++c)
            for (int64_t e = 0; e < d; ++e) h[(size_t) ((hd * kva + c) * d + e)] = ggml_fp32_to_fp16((float) atof(tv));
        // zero_from >= 0: cells from it on stay zero (a served single step sees unwritten cells where the batch holds its later rows)
        for (int64_t hd = 0; hd < nh_kv; ++hd) for (long long c = 0; c < (zero_from >= 0 ? std::min(kv, zero_from) : kv); ++c)
            memcpy(&h[(size_t) ((hd * kva + c) * d)], &(*pr.second)[(size_t) ((hd * kv + c) * d)], (size_t) d * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(pr.first, h.data(), 0, ggml_nbytes(pr.first));
    }
    std::vector<ggml_fp16_t> mh((size_t) (kva * nb), ggml_fp32_to_fp16(-INFINITY));
    for (long long r = 0; r < nb; ++r) for (long long c = 0; c < vis[r]; ++c) mh[(size_t) (r * kva + c)] = ggml_fp32_to_fp16(0.0f);
    ggml_backend_tensor_set(m, mh.data(), 0, ggml_nbytes(m));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    *rc = (int) ggml_backend_graph_compute(be, gf);
    std::vector<float> o(ggml_nelements(out));
    ggml_backend_tensor_get(out, o.data(), 0, ggml_nbytes(out));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return o;  // layout [hsv, n_head, nb]
}

int main() {
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!be) be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
    if (!be) { fprintf(stderr, "no GPU backend\n"); return 1; }
    const int64_t hs = getenv("FAGC_HS") ? atoll(getenv("FAGC_HS")) : 512;
    const int64_t hsv = getenv("FAGC_HSV") ? atoll(getenv("FAGC_HSV")) : hs;   // MLA: K 576, V 512
    const int64_t nh_kv = getenv("FAGC_NHKV") ? atoll(getenv("FAGC_NHKV")) : 2;
    const int64_t gqa = getenv("FAGC_GQA") ? atoll(getenv("FAGC_GQA")) : 4;
    const long long pad = getenv("FAGC_PAD") ? atoll(getenv("FAGC_PAD")) : 0;
    const long long pad1 = getenv("FARC_PAD_ALONE") ? atoll(getenv("FARC_PAD_ALONE")) : pad;
    const bool plant = getenv("FARC_PLANT") != nullptr;
    const bool zero_alone = getenv("FARC_ALONE_ZERO") != nullptr;   // alone runs: K/V cells past the row's last visible cell = 0
    const int plant_ulps =getenv("FARC_PLANT_ULPS") ? atoi(getenv("FARC_PLANT_ULPS")) : 4;
    const int64_t nh = nh_kv * gqa;
    for (long long kv : list("FAGC_KV", "256,1024,4096")) {
        for (long long nb : list("FAGC_NB", "1,2,3,4")) {
            std::mt19937 rng((uint32_t) (kv * 131 + nb));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> qd((size_t) (hs * nb * nh));
            for (auto & x : qd) x = nd(rng);
            std::vector<ggml_fp16_t> kd((size_t) (hs * kv * nh_kv)), vd((size_t) (hsv * kv * nh_kv));
            for (auto & x : kd) x = ggml_fp32_to_fp16(nd(rng) * 0.5f);
            for (auto & x : vd) x = ggml_fp32_to_fp16(nd(rng) * 0.5f);
            std::vector<long long> vis(nb);
            for (long long r = 0; r < nb; ++r) vis[r] = kv - (nb - 1 - r);  // verify batch at the end of the cache
            int rc = 0, rc1 = 0;
            const std::vector<float> ob = run(be, hs, hsv, nh_kv, gqa, kv, pad, qd, nb, vis, kd, vd, &rc);
            // lane-304 D1112: FARC_REPS=N re-runs the batch N-1 more times (perf-logger timing: the reader drops the first-use call)
            for (int rep = 1, reps = getenv("FARC_REPS") ? atoi(getenv("FARC_REPS")) : 1; rep < reps; ++rep) {
                int rc2 = 0; (void) run(be, hs, hsv, nh_kv, gqa, kv, pad, qd, nb, vis, kd, vd, &rc2); rc |= rc2;
            }
            // lane-304 D1240: FARC_PAD_FILL=<v> re-runs the batch with stale padding; every row must keep its bits (F-218 class, any nb)
            long long pf_eq = -1; float pf_md = 0.0f;
            // lane-304 D1262: FNV-1a 64 of the whole batch output = cross-build byte-equality key (same seeded inputs every build)
            unsigned long long oh = 1469598103934665603ull;
            const unsigned char * ob8 = (const unsigned char *) ob.data();
            for (size_t i = 0; i < ob.size() * sizeof(float); ++i) { oh = (oh ^ ob8[i]) * 1099511628211ull; }
            if (const char * pf = getenv("FARC_PAD_FILL")) {
                int rc3 = 0;
                const std::vector<float> obp = run(be, hs, hsv, nh_kv, gqa, kv, pad, qd, nb, vis, kd, vd, &rc3, -1, pf); rc |= rc3;
                pf_eq = 0;
                for (long long r = 0; r < nb; ++r) {
                    const size_t o = (size_t) (r * hsv * nh), n = (size_t) (hsv * nh);
                    for (size_t i = 0; i < n; ++i) pf_md = std::max(pf_md, std::fabs(ob[o + i] - obp[o + i]));
                    pf_eq += memcmp(&ob[o], &obp[o], n * sizeof(float)) == 0;
                }
            }
            if (getenv("FARC_SKIP_ALONE")) {  // prefill sizes: row-vs-alone is not bit-equal by design, only the pad-fill rows count
                printf("{\"kv\":%lld,\"nb\":%lld,\"pad\":%lld,\"hs\":%lld,\"hsv\":%lld,\"nhkv\":%lld,\"gqa\":%lld,\"rc\":%d,\"padfill_equal\":%lld,\"padfill_maxdiff\":%g,\"out_hash\":\"%016llx\"}\n",
                       kv, nb, pad, (long long) hs, (long long) hsv, (long long) nh_kv, (long long) gqa, rc, pf_eq, (double) pf_md, oh);
                fflush(stdout);
                continue;
            }
            long long eq = 0, first = -1; size_t nonfinite = 0;
            float row_md = 0.0f, plant_md = 0.0f; bool plant_moved = false;
            for (float x : ob) nonfinite += !std::isfinite(x);
            for (long long r = 0; r < nb; ++r) {
                std::vector<float> q1((size_t) (hs * nh));
                for (int64_t h = 0; h < nh; ++h)  // q layout [hs, nb, nh]
                    memcpy(&q1[(size_t) (h * hs)], &qd[(size_t) ((h * nb + r) * hs)], (size_t) hs * sizeof(float));
                // FARC_PLANT_ULPS f16 ulps (default 4) on Q[0] of row 0, or on all of head 0 with FARC_PLANT_ALL (c202 plant silent, D1030)
                if (plant && r == 0) {
                    const std::vector<float> o0 = run(be, hs, hsv, nh_kv, gqa, kv, pad1, q1, 1, { vis[r] }, kd, vd, &rc1, zero_alone ? vis[r] : -1);
                    rc |= rc1;
                    const int64_t n_pl = getenv("FARC_PLANT_ALL") ? hs : 1;
                    for (int64_t i = 0; i < n_pl; ++i)
                        q1[i] = ggml_fp16_to_fp32((ggml_fp16_t) (ggml_fp32_to_fp16(q1[i]) + plant_ulps));
                    const std::vector<float> op = run(be, hs, hsv, nh_kv, gqa, kv, pad1, q1, 1, { vis[r] }, kd, vd, &rc1, zero_alone ? vis[r] : -1);
                    rc |= rc1;
                    for (size_t i = 0; i < op.size(); ++i) plant_md = std::max(plant_md, std::fabs(op[i] - o0[i]));
                    plant_moved = memcmp(op.data(), o0.data(), op.size() * sizeof(float)) != 0;
                }
                const std::vector<float> o1 = run(be, hs, hsv, nh_kv, gqa, kv, pad1, q1, 1, { vis[r] }, kd, vd, &rc1, zero_alone ? vis[r] : -1);
                rc |= rc1;
                for (int64_t i = 0; i < hsv * nh; ++i) row_md = std::max(row_md, std::fabs(ob[(size_t) (r * hsv * nh + i)] - o1[(size_t) i]));
                if (memcmp(&ob[(size_t) (r * hsv * nh)], o1.data(), (size_t) (hsv * nh) * sizeof(float)) == 0) ++eq;
                else if (first < 0) first = r;
            }
            printf("{\"kv\":%lld,\"nb\":%lld,\"pad\":%lld,\"pad_alone\":%lld,\"hs\":%lld,\"hsv\":%lld,\"nhkv\":%lld,\"gqa\":%lld,\"rc\":%d,"
                   "\"nonfinite\":%zu,\"rows_equal\":%lld,\"first_diff_row\":%lld,\"row_maxdiff\":%g,\"plant\":%d,\"plant_ulps\":%d,"
                   "\"plant_moved\":%d,\"plant_maxdiff\":%g,\"alone_zero\":%d,\"padfill_equal\":%lld,\"padfill_maxdiff\":%g,\"out_hash\":\"%016llx\"}\n",
                   kv, nb, pad, pad1, (long long) hs, (long long) hsv, (long long) nh_kv, (long long) gqa, rc, nonfinite, eq, first,
                   (double) row_md, (int) plant, plant_ulps, (int) plant_moved, (double) plant_md, (int) zero_alone, pf_eq, (double) pf_md, oh);
            fflush(stdout);
        }
    }
    ggml_backend_free(be);
    return 0;
}
