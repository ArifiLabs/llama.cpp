// lane-304 D667 (HQ134 20:55): model-free bit-compare of one FLASH_ATTN_EXT output across split-k layouts. Ornith decode
// shape (hs 256, 2 KV heads, gqa 8, f16 K/V, f32 accumulation), seeded data, a causal tail mask (row r of an nb-row batch sees
// all but the last nb-1-r cells, as a verify batch at the end of the cache). Prints one JSON line per (kv, nb) with an FNV
// hash of the output bytes. The split layout comes from the environment of THIS process (GGML_ARIFI_FA_SPLIT_FIXED,
// GGML_ARIFI_FA_SPLIT_GROUP, GGML_ARIFI_FA_GROUP_PLANT), so arms are separate processes compared by hash.
// usage: FAGC_KV=32768,131072,262144 FAGC_NB=1,4,8,16 arifi-fa-groupcmp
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

static uint64_t fnv(const void * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= ((const uint8_t *) p)[i]; h *= 1099511628211ull; }
    return h;
}

static std::vector<long long> list(const char * env, const char * dflt) {
    std::vector<long long> v; std::stringstream ss(getenv(env) ? getenv(env) : dflt); std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) v.push_back(atoll(x.c_str()));
    return v;
}

int main() {
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!be) be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
    if (!be) { fprintf(stderr, "no GPU backend\n"); return 1; }
    // D752: shape by env (default Ornith 256:2:8). FAGC_PAD=<cells> grows the KV tensor by that many cells, all masked for
    // every row, data of the first kv cells unchanged: the padded-KV invariance arm (hash must equal the FAGC_PAD=0 run).
    // FAGC_REPS=<n> times n computes after one warm-up and prints med_us (directional).
    const int64_t hs = getenv("FAGC_HS") ? atoll(getenv("FAGC_HS")) : 256;
    const int64_t nh_kv = getenv("FAGC_NHKV") ? atoll(getenv("FAGC_NHKV")) : 2;
    const int64_t gqa = getenv("FAGC_GQA") ? atoll(getenv("FAGC_GQA")) : 8;
    const long long pad = getenv("FAGC_PAD") ? atoll(getenv("FAGC_PAD")) : 0;
    const int reps = getenv("FAGC_REPS") ? atoi(getenv("FAGC_REPS")) : 0;
    for (long long kv : list("FAGC_KV", "32768,131072,262144")) {
        for (long long nb : list("FAGC_NB", "1,4,8,16")) {
            const long long kva = kv + pad;
            ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, hs, nb, nh_kv * gqa, 1);
            ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, kva, nh_kv, 1);
            ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, hs, kva, nh_kv, 1);
            ggml_tensor * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kva, nb, 1, 1);
            ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / sqrtf((float) hs), 0.0f, 0.0f);
            if (!getenv("FAGC_F16ACC")) ggml_prec_set_acc(out, GGML_PREC_F32);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            std::mt19937 rng((uint32_t) (kv * 131 + nb));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            { std::vector<float> f(ggml_nelements(q)); for (auto & x : f) x = nd(rng); ggml_backend_tensor_set(q, f.data(), 0, ggml_nbytes(q)); }
            for (ggml_tensor * t : { k, v }) {   // the first kv cells of every head draw the same values whatever the pad
                std::vector<ggml_fp16_t> h(ggml_nelements(t), ggml_fp32_to_fp16(0.0f));
                for (int64_t hd = 0; hd < nh_kv; ++hd) for (long long c = 0; c < kv; ++c) for (int64_t d = 0; d < hs; ++d)
                    h[(size_t) ((hd * kva + c) * hs + d)] = ggml_fp32_to_fp16(nd(rng) * 0.5f);
                ggml_backend_tensor_set(t, h.data(), 0, ggml_nbytes(t));
            }
            {   // causal tail: row r sees cells [0, kv - (nb - 1 - r)), the rest (and every pad cell) -inf
                std::vector<ggml_fp16_t> h((size_t) (kva * nb), ggml_fp32_to_fp16(0.0f));
                const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
                for (long long r = 0; r < nb; ++r) for (long long c = kv - (nb - 1 - r); c < kva; ++c) h[(size_t) (r * kva + c)] = ninf;
                ggml_backend_tensor_set(m, h.data(), 0, ggml_nbytes(m));
            }
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            const int rc = (int) ggml_backend_graph_compute(be, gf);
            double med_us = 0.0;
            if (reps > 0) {
                std::vector<double> t;
                for (int i = 0; i < reps; ++i) {
                    const int64_t t0 = ggml_time_us();
                    ggml_backend_graph_compute(be, gf);
                    t.push_back((double) (ggml_time_us() - t0));
                }
                std::sort(t.begin(), t.end());
                med_us = t[t.size() / 2];
            }
            std::vector<uint8_t> o(ggml_nbytes(out));
            ggml_backend_tensor_get(out, o.data(), 0, o.size());
            size_t nonfinite = 0;
            for (size_t i = 0; i < o.size() / 4; ++i) { float x; memcpy(&x, o.data() + 4 * i, 4); if (!std::isfinite(x)) ++nonfinite; }
            printf("{\"kv\":%lld,\"nb\":%lld,\"pad\":%lld,\"hs\":%lld,\"nhkv\":%lld,\"gqa\":%lld,\"rc\":%d,\"nonfinite\":%zu,\"hash\":\"%016llx\",\"med_us\":%.1f}\n",
                   kv, nb, pad, (long long) hs, (long long) nh_kv, (long long) gqa, rc, nonfinite,
                   (unsigned long long) fnv(o.data(), o.size()), med_us);
            fflush(stdout);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(be);
    return 0;
}
