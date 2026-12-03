// lane-300 GOAL 3b op-level, extended by lane-304: does a MUL_MAT / MUL_MAT_ID output column depend on how many columns
// share the dispatch? A = seeded random weights quantized to `type`. Every column j of the n-column result is
// byte-compared with the n=1 run of column j alone (lane-300's version compared column 0 only).
// env: MMVW_TYPES=q4_K,q6_K,...  MMVW_SHAPES=6144x2560,... (m x k)  MMVW_N=1,2,3,4,8  MMVW_SCALE=1 (B magnitude)
//      MMVW_REPS=<r> timed repeats per (shape, n) -> med_us   MMVW_NOREF=1 skip the n=1 references (RGP capture runs)
//      MMVW_ID=<n_exp>,<n_used>[,<pool>]: MUL_MAT_ID mode, A [k, m, n_exp], ids [n_used, n] drawn from the first <pool>
//      experts (default n_exp; a small pool makes tokens share experts). MMVW_ID_DOWN=1: B [k, n_used, n] (down
//      projection, one input row per slot); else B [k, 1, n] (gate/up).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// lane-309: MMVW_GREP=<r> puts r copies of the op in one graph (med_us is per copy: host submit cost amortized);
// every result line carries "hash" = FNV-1a 64 of the output bytes, so two env arms compare bit for bit.
static ggml_backend_t g_be;
static int g_reps = 0;
static int g_grep = 1;
// lane-308 D68: MMVW_HEADS=<H>: A [k, m, H], B [k, 1, H, n] (llama_mul_mat_rowstable layout, MLA heads); column j = token j
static int64_t g_heads = 0;
static double g_med_us = 0;

static unsigned long long fnv(const std::vector<float> & v) {
    unsigned long long h = 1469598103934665603ULL;
    const unsigned char * p = (const unsigned char *) v.data();
    for (size_t i = 0; i < v.size() * sizeof(float); ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

struct id_cfg { int n_exp = 0, n_used = 0, pool = 0; bool down = false; };

static std::vector<std::string> split(const char * s, const char * dflt) {
    std::vector<std::string> r;
    std::stringstream ss(s && *s ? s : dflt);
    std::string x;
    while (std::getline(ss, x, ',')) if (!x.empty()) r.push_back(x);
    return r;
}

// columns [c0, c0+n) of B (and of ids in ID mode); returns dst as f32, token-major
static std::vector<float> run(ggml_type t, int64_t m, int64_t k, int64_t c0, int64_t n, const id_cfg & id,
                              const std::vector<uint8_t> & aq, const std::vector<float> & b, const std::vector<int32_t> & ids) {
    const int grep = g_grep;
    ggml_init_params ip = { (size_t) (8 + grep) * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a, * x, * y = nullptr, * ti = nullptr;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    int64_t bcols = 1;
    if (id.n_exp) {
        bcols = id.down ? id.n_used : 1;
        a  = ggml_new_tensor_3d(ctx, t, k, m, id.n_exp);
        x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, bcols, n);
        ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, id.n_used, n);
        for (int r = 0; r < grep; ++r) { y = ggml_mul_mat_id(ctx, a, x, ti); ggml_build_forward_expand(gf, y); }
    } else if (g_heads) {
        bcols = g_heads;
        a = ggml_new_tensor_3d(ctx, t, k, m, g_heads);
        x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, 1, g_heads, n);
        for (int r = 0; r < grep; ++r) { y = ggml_mul_mat(ctx, a, x); ggml_build_forward_expand(gf, y); }
    } else {
        a = ggml_new_tensor_2d(ctx, t, k, m);
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
        for (int r = 0; r < grep; ++r) { y = ggml_mul_mat(ctx, a, x); ggml_build_forward_expand(gf, y); }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, g_be);
    ggml_backend_tensor_set(a, aq.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(x, b.data() + c0 * bcols * k, 0, (size_t) (k * bcols * n) * sizeof(float));
    if (ti) ggml_backend_tensor_set(ti, ids.data() + c0 * id.n_used, 0, (size_t) (id.n_used * n) * sizeof(int32_t));
    ggml_backend_graph_compute(g_be, gf);
    std::vector<double> us;
    for (int r = 0; r < g_reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(g_be, gf);
        ggml_backend_synchronize(g_be);
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(us.begin(), us.end());
    g_med_us = us.empty() ? 0 : us[us.size() / 2] / grep;
    std::vector<float> out((size_t) ggml_nelements(y));
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main() {
    ggml_backend_load_all();
    g_be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!g_be) g_be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);  // UMA iGPU reports IGPU
    if (!g_be) { fprintf(stderr, "no GPU backend\n"); return 1; }
    printf("{\"backend\":\"%s\"}\n", ggml_backend_name(g_be));
    const float scale = getenv("MMVW_SCALE") ? (float) atof(getenv("MMVW_SCALE")) : 1.0f;
    g_reps = getenv("MMVW_REPS") ? atoi(getenv("MMVW_REPS")) : 0;
    g_grep = getenv("MMVW_GREP") ? std::max(1, atoi(getenv("MMVW_GREP"))) : 1;
    const bool noref = getenv("MMVW_NOREF") != nullptr;
    g_heads = getenv("MMVW_HEADS") ? atoll(getenv("MMVW_HEADS")) : 0;
    id_cfg id;
    if (const char * s = getenv("MMVW_ID")) {
        auto v = split(s, "");
        id.n_exp = atoi(v.at(0).c_str()); id.n_used = atoi(v.at(1).c_str());
        id.pool = v.size() > 2 ? atoi(v[2].c_str()) : id.n_exp;
        id.down = getenv("MMVW_ID_DOWN") != nullptr;
    }
    std::vector<int64_t> ns;
    for (auto & s : split(getenv("MMVW_N"), "1,2,3,4,5,8")) ns.push_back(atoll(s.c_str()));
    const int64_t nmax = *std::max_element(ns.begin(), ns.end());
    int red_total = 0;
    for (auto & tn : split(getenv("MMVW_TYPES"), "q4_K,q5_K,q6_K,q8_0,iq4_xs,f16")) {
        ggml_type t = GGML_TYPE_COUNT;
        for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
            const char * nm = ggml_type_name((ggml_type) i);
            if (nm && tn == nm) t = (ggml_type) i;
        }
        if (t == GGML_TYPE_COUNT) { printf("{\"type\":\"%s\",\"error\":\"unknown type\"}\n", tn.c_str()); continue; }
        for (auto & sh : split(getenv("MMVW_SHAPES"), "6144x2560,10240x2560,2560x6144,6144x2048,6144x4096,6144x3072")) {
            const int64_t m = atoll(sh.c_str()), k = atoll(sh.c_str() + sh.find('x') + 1);
            const int64_t nmat = id.n_exp ? id.n_exp : (g_heads ? g_heads : 1);
            std::mt19937 rng((uint32_t) (m * 31 + k));
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> af((size_t) (m * k));
            std::vector<uint8_t> aq(ggml_row_size(t, k) * m * nmat);
            for (int64_t e = 0; e < nmat; ++e) {   // one f32 staging matrix reused per expert (host RAM bound)
                for (auto & v : af) v = nd(rng) * 0.02f;
                uint8_t * dst = aq.data() + e * ggml_row_size(t, k) * m;
                if (t == GGML_TYPE_F16) ggml_fp32_to_fp16_row(af.data(), (ggml_fp16_t *) dst, m * k);
                else if (t == GGML_TYPE_F32) memcpy(dst, af.data(), af.size() * sizeof(float));
                else if (t == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(af.data(), (ggml_bf16_t *) dst, m * k);
                else {   // lane-308: IQ2_XXS/IQ2_XS/IQ1 refuse a null imatrix; a flat one keeps the weights random
                    static std::vector<float> flat; flat.assign((size_t) k, 1.0f);
                    ggml_quantize_chunk(t, af.data(), dst, 0, m, k, ggml_quantize_requires_imatrix(t) ? flat.data() : nullptr);
                }
            }
            const int64_t bcols = id.n_exp && id.down ? id.n_used : (g_heads ? g_heads : 1);
            std::vector<float> bf((size_t) (k * bcols * nmax));
            for (auto & v : bf) v = nd(rng) * scale;
            std::vector<int32_t> ids;
            if (id.n_exp) {
                for (int64_t j = 0; j < nmax; ++j) {
                    std::set<int> used;
                    while ((int) used.size() < id.n_used) used.insert((int) (rng() % id.pool));
                    for (int e : used) ids.push_back(e);
                }
            }
            const int64_t per_col = m * (id.n_exp ? id.n_used : (g_heads ? g_heads : 1));   // dst elements per column/token
            std::vector<std::vector<float>> ref;
            if (!noref) for (int64_t j = 0; j < nmax; ++j) ref.push_back(run(t, m, k, j, 1, id, aq, bf, ids));
            for (int64_t n : ns) {
                const std::vector<float> o = run(t, m, k, 0, n, id, aq, bf, ids);
                if (noref) {
                    printf("{\"type\":\"%s\",\"m\":%lld,\"k\":%lld,\"n\":%lld,\"med_us\":%.2f,\"hash\":\"%016llx\"}\n", tn.c_str(), (long long) m, (long long) k, (long long) n, g_med_us, fnv(o));
                    fflush(stdout);
                    continue;
                }
                const double med = g_med_us;
                int cols_red = 0; long first_col = -1, first_row = -1; double mx = 0;
                for (int64_t j = 0; j < n; ++j) {
                    long nd0 = 0;
                    for (int64_t i = 0; i < per_col; ++i) {
                        const float a = o[j * per_col + i], r = ref[j][i];
                        if (memcmp(&a, &r, 4) != 0) {
                            if (nd0++ == 0 && first_col < 0) { first_col = (long) j; first_row = (long) i; }
                            mx = std::max(mx, (double) std::fabs(a - r));
                        }
                    }
                    cols_red += nd0 ? 1 : 0;
                }
                red_total += cols_red ? 1 : 0;
                printf("{\"op\":\"%s\",\"type\":\"%s\",\"m\":%lld,\"k\":%lld,\"n\":%lld,\"cols_red\":%d,\"first_col\":%ld,\"first_row\":%ld,"
                       "\"maxdiff\":%.6g,\"red\":%d,\"med_us\":%.2f,\"hash\":\"%016llx\"}\n",
                    id.n_exp ? (id.down ? "MUL_MAT_ID_down" : "MUL_MAT_ID") : (g_heads ? "MUL_MAT_heads" : "MUL_MAT"), tn.c_str(), (long long) m, (long long) k,
                    (long long) n, cols_red, first_col, first_row, mx, cols_red ? 1 : 0, med, fnv(o));
                fflush(stdout);
            }
        }
    }
    printf("{\"red_total\":%d}\n", red_total);
    ggml_backend_free(g_be);
    return 0;
}
