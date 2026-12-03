// lane-300 determinism probe: run the same prompt R times in one process, teacher-force runs 2..R to run 1's
// greedy ids, and compare per-step logits (and optionally every graph node's output bytes) against run 1.
// env: DETP_TOKENS=<file of comma/space separated ids>  DETP_RUNS=3  DETP_N=32
//      DETP_HASH=0|1|layer   0: logits only (graph untouched), 1: hash every node (one node per submit),
//                            layer: hash only nodes whose name starts with DETP_HASH_NAMES (comma list)
//      DETP_OUT=<jsonl file>
//      DETP_RS_SEQ=<n>: recurrent snapshot slots as a drafted target gets (n_rs_seq = draft n_max)
//      DETP_EXTRACT=<layer ids>: extract these layer inputs as a DFlash target does; DETP_EXTRACT_DEV=1 = device buffer
//      DETP_SPEC=<widths>: served verify walk, see below
// usage: arifi-det-probe -m model.gguf -ngl 999 -fa on -c 2048 [any common args]
#include "arg.h"
#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct rec { int step; std::string name; int op; int64_t ne[4]; uint64_t h; };
struct rrec { std::string name; int op; std::vector<float> last; std::vector<uint64_t> rh; int amb = 0; size_t n = 0; int at_last = 0; };   // ROWS per-op: last token's slice; ops=3: every token slice's hash

struct probe {
    int mode = 0;                       // 0 off, 1 all nodes, 2 name-filtered
    std::vector<std::string> names;
    int step = 0;
    std::vector<rec> * cur = nullptr;
    std::vector<uint8_t> buf;
    bool rows_mode = false;
    int n_tok = 1;
    std::vector<rrec> * rows_cur = nullptr;
    bool per_row = false;               // DETP_ROWS_OPS=3
};

static void badd(llama_batch & b, llama_token id, llama_pos pos, bool out) {
    b.token[b.n_tokens] = id;
    b.pos[b.n_tokens] = pos;
    b.n_seq_id[b.n_tokens] = 1;
    b.seq_id[b.n_tokens][0] = 0;
    b.logits[b.n_tokens] = out;
    b.n_tokens++;
}

static uint64_t fnv(const uint8_t * p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

static bool is_index_op(const ggml_tensor * t) {
    return t->op == GGML_OP_ARGSORT || t->op == GGML_OP_TOP_K;
}

// stride-aware: hash each row's live bytes only (never the gaps of a view); index rows hash as a sorted set
static uint64_t hash_tensor(probe * p, const ggml_tensor * t) {
    const size_t nb = ggml_nbytes(t);
    p->buf.resize(nb);
    ggml_backend_tensor_get(t, p->buf.data(), 0, nb);
    const size_t row = ggml_row_size(t->type, t->ne[0]);
    const bool rows_ok = t->nb[0] == ggml_type_size(t->type) || ggml_is_quantized(t->type);
    uint64_t h = 1469598103934665603ull;
    std::vector<int32_t> ids;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
        const uint8_t * r = p->buf.data() + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
        if (is_index_op(t) && t->type == GGML_TYPE_I32 && rows_ok) {
            ids.assign((const int32_t *) r, (const int32_t *) r + t->ne[0]);
            std::sort(ids.begin(), ids.end());
            h = fnv((const uint8_t *) ids.data(), ids.size()*4, h);
        } else if (rows_ok) {
            h = fnv(r, row, h);
        } else {
            for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) h = fnv(r + i0*t->nb[0], ggml_type_size(t->type), h);
        }
    }
    return h;
}

// DETP_FA=1: for every FLASH_ATTN_EXT, report which KV columns the mask leaves live and the state of the dead ones
static FILE * g_fa_out = nullptr;
static int g_run = 0;

static std::vector<float> to_f32(const ggml_tensor * t) {
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::vector<float> f((size_t) ggml_nelements(t));
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
    for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
    for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
        const uint8_t * e = raw.data() + i0*t->nb[0] + i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3];
        f[k++] = t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(*(const ggml_fp16_t *) e) : *(const float *) e;
    }
    return f;
}

static void fa_report(int step, const ggml_tensor * t) {
    const ggml_tensor * q = t->src[0], * k = t->src[1], * v = t->src[2], * m = t->src[3];
    if (!m || (m->type != GGML_TYPE_F16 && m->type != GGML_TYPE_F32) ||
        (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) || (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_F32)) {
        fprintf(g_fa_out, "{\"run\":%d,\"fa\":\"%s\",\"step\":%d,\"skip_types\":\"%s/%s/%s\"}\n", g_run, t->name, step,
            ggml_type_name(k->type), ggml_type_name(v->type), m ? ggml_type_name(m->type) : "none");
        return;
    }
    const int64_t n_kv = k->ne[1], n_q = q->ne[1];
    const std::vector<float> mf = to_f32(m), kf = to_f32(k), vf = to_f32(v);
    // live[c] = some real query row leaves column c finite; mask rows beyond n_q are padding
    std::vector<char> live(n_kv, 0);
    long mask_nan = 0, mask_pinf = 0, row0_live = 0, rowl_live = 0, maxcol = -1;
    for (int64_t i2 = 0; i2 < m->ne[2] * m->ne[3]; ++i2)
    for (int64_t r = 0; r < std::min<int64_t>(n_q, m->ne[1]); ++r)
    for (int64_t c = 0; c < std::min<int64_t>(n_kv, m->ne[0]); ++c) {
        const float x = mf[(i2*m->ne[1] + r)*m->ne[0] + c];
        if (std::isnan(x)) ++mask_nan;
        if (x == INFINITY) ++mask_pinf;
        if (x > -INFINITY) { live[c] = 1; if (c > maxcol) maxcol = (long) c; if (i2 == 0 && r == 0) ++row0_live; if (i2 == 0 && r == n_q - 1) ++rowl_live; }
    }
    long n_live = 0; for (char c : live) n_live += c;
    auto side = [&](const std::vector<float> & f, const ggml_tensor * x, bool want_live, long & nonfin, double & maxabs) {
        uint64_t h = 1469598103934665603ull; nonfin = 0; maxabs = 0;
        const int64_t d = x->ne[0], nh = x->ne[2] * x->ne[3];
        for (int64_t h2 = 0; h2 < nh; ++h2)
        for (int64_t c = 0; c < n_kv; ++c) {
            if ((bool) live[c] != want_live) continue;
            const float * row = f.data() + (h2*n_kv + c)*d;
            h = fnv((const uint8_t *) row, sizeof(float)*d, h);
            for (int64_t i = 0; i < d; ++i) { if (!std::isfinite(row[i])) ++nonfin; else maxabs = std::max(maxabs, (double) std::fabs(row[i])); }
        }
        return h;
    };
    long kln, kdn, vln, vdn; double klm, kdm, vlm, vdm;
    const uint64_t klh = side(kf, k, true, kln, klm), kdh = side(kf, k, false, kdn, kdm);
    const uint64_t vlh = side(vf, v, true, vln, vlm), vdh = side(vf, v, false, vdn, vdm);
    std::vector<uint8_t> mraw(ggml_nbytes(m)); ggml_backend_tensor_get(m, mraw.data(), 0, mraw.size());
    fprintf(g_fa_out, "{\"run\":%d,\"fa\":\"%s\",\"step\":%d,\"n_q\":%lld,\"n_kv\":%lld,\"mask_type\":\"%s\",\"mask_ne\":[%lld,%lld,%lld,%lld],"
        "\"n_live\":%ld,\"maxcol\":%ld,\"row0_live\":%ld,\"rowlast_live\":%ld,\"mask_nan\":%ld,\"mask_pinf\":%ld,"
        "\"k_live_h\":\"%016llx\",\"k_dead_h\":\"%016llx\",\"k_live_nonfinite\":%ld,\"k_dead_nonfinite\":%ld,\"k_dead_maxabs\":%.4g,\"k_live_maxabs\":%.4g,"
        "\"v_live_h\":\"%016llx\",\"v_dead_h\":\"%016llx\",\"v_live_nonfinite\":%ld,\"v_dead_nonfinite\":%ld,\"v_dead_maxabs\":%.4g,\"v_live_maxabs\":%.4g,\"mask_h\":\"%016llx\"}\n",
        g_run, t->name, step, (long long) n_q, (long long) n_kv, ggml_type_name(m->type),
        (long long) m->ne[0], (long long) m->ne[1], (long long) m->ne[2], (long long) m->ne[3],
        n_live, maxcol, row0_live, rowl_live, mask_nan, mask_pinf,
        (unsigned long long) klh, (unsigned long long) kdh, kln, kdn, kdm, klm,
        (unsigned long long) vlh, (unsigned long long) vdh, vln, vdn, vdm, vlm,
        (unsigned long long) fnv(mraw.data(), mraw.size(), 1469598103934665603ull));
}

// DETP_FA_DUMP=<prefix>: per run, the first FA node whose q has != 512 rows -> <prefix>-run<r>.bin
// layout: 5 x { int64 ne[4]; float data[] } for q, k, v, mask, dst (f32, logical order), then float op_params[0..4]
static const char * g_fa_dump = nullptr;
static int g_fa_dumped_run = -1;

static void fa_dump(const ggml_tensor * t) {
    if (!g_fa_dump || g_fa_dumped_run == g_run || t->src[0]->ne[1] == 512) return;
    g_fa_dumped_run = g_run;
    char fn[1024]; snprintf(fn, sizeof fn, "%s-run%d.bin", g_fa_dump, g_run);
    FILE * f = fopen(fn, "wb");
    const ggml_tensor * ts[5] = { t->src[0], t->src[1], t->src[2], t->src[3], t };
    for (const ggml_tensor * x : ts) {
        const std::vector<float> v = to_f32(x);
        fwrite(x->ne, sizeof(int64_t), 4, f);
        fwrite(v.data(), sizeof(float), v.size(), f);
    }
    fwrite(t->op_params, sizeof(float), 5, f);
    fclose(f);
}

static bool want(const probe * p, const ggml_tensor * t) {
    if (g_fa_out && t->op == GGML_OP_FLASH_ATTN_EXT) return true;
    if (p->mode == 1) return true;
    for (const auto & n : p->names) if (strncmp(t->name, n.c_str(), n.size()) == 0) return true;
    return false;
}

// last token's slice: the highest dim whose size equals the batch width (ASSUMED token dim); width 1 = whole tensor
static void rows_rec(probe * p, const ggml_tensor * t) {
    if (strncmp(t->name, "cache_", 6) == 0) return;
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_I32) return;   // I32: bit-copied, equality only
    const std::vector<float> f = to_f32(t);
    if (p->per_row && (t->op == GGML_OP_GATED_DELTA_NET || t->op == GGML_OP_SSM_SCAN)) {
        // lane-304 D1033: output = token-major y rows, then the state written after the batch (K snapshots); the state is one
        // record at the batch's last position, so "state after a width-w batch == state after w single steps" is checked
        const ggml_tensor * x = t->op == GGML_OP_SSM_SCAN ? t->src[1] : t->src[2];
        const int64_t ny = ggml_nelements(x), nt = x->ne[2] * x->ne[3], per = ny / nt;
        rrec y { t->name, (int) t->op, {} }, st { std::string(t->name) + "#state", (int) t->op, {} };
        y.n = (size_t) per;
        for (int64_t s = 0; s < nt; ++s) y.rh.push_back(fnv((const uint8_t *) (f.data() + s * per), per * 4, 1469598103934665603ull));
        st.n = f.size() - (size_t) ny; st.at_last = 1;
        st.rh.push_back(fnv((const uint8_t *) (f.data() + ny), st.n * 4, 1469598103934665603ull));
        p->rows_cur->push_back(std::move(y));
        p->rows_cur->push_back(std::move(st));
        return;
    }
    if (p->per_row) {   // ops=3: hash of every token slice; a width that equals 2+ dims is ambiguous and not sliced
        rrec r { t->name, (int) t->op, {} };
        int d = -1, cnt = 0;
        if (p->n_tok > 1) for (int i = 1; i < 4; ++i) if (t->ne[i] == p->n_tok) { d = i; ++cnt; }
        if (p->n_tok == 1) { r.n = f.size(); r.rh.push_back(fnv((const uint8_t *) f.data(), f.size() * 4, 1469598103934665603ull)); }
        else if (cnt != 1) { r.amb = cnt; }
        else {
            int64_t inner = 1; for (int i = 0; i < d; ++i) inner *= t->ne[i];
            int64_t outer = 1; for (int i = d + 1; i < 4; ++i) outer *= t->ne[i];
            r.n = (size_t) (inner * outer);
            for (int64_t s = 0; s < t->ne[d]; ++s) {
                uint64_t h = 1469598103934665603ull;
                for (int64_t o = 0; o < outer; ++o) h = fnv((const uint8_t *) (f.data() + (o * t->ne[d] + s) * inner), inner * 4, h);
                r.rh.push_back(h);
            }
        }
        p->rows_cur->push_back(std::move(r));
        return;
    }
    int d = -1;
    if (p->n_tok > 1) for (int i = 3; i >= 1; --i) if (t->ne[i] == p->n_tok) { d = i; break; }
    rrec r { t->name, (int) t->op, {} };
    if (d < 0) r.last = f;
    else {
        int64_t inner = 1; for (int i = 0; i < d; ++i) inner *= t->ne[i];
        int64_t outer = 1; for (int i = d + 1; i < 4; ++i) outer *= t->ne[i];
        for (int64_t o = 0; o < outer; ++o) {
            const float * s = f.data() + (o * t->ne[d] + (t->ne[d] - 1)) * inner;
            r.last.insert(r.last.end(), s, s + inner);
        }
    }
    p->rows_cur->push_back(std::move(r));
}

static bool cb(ggml_tensor * t, bool ask, void * ud) {
    probe * p = (probe *) ud;
    if (p->rows_mode) {
        if (!p->rows_cur) return ask ? false : true;
        if (ask) return true;
        rows_rec(p, t);
        return true;
    }
    if (p->mode == 0 || !p->cur) return ask ? false : true;
    if (ask) return want(p, t);
    if (g_fa_out && t->op == GGML_OP_FLASH_ATTN_EXT) { fa_report(p->step, t); fa_dump(t); }
    rec r { p->step, t->name, (int) t->op, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, hash_tensor(p, t) };
    p->cur->push_back(r);
    return true;
}

static std::vector<llama_token> read_ids(const char * f) {
    std::ifstream in(f);
    std::stringstream ss; ss << in.rdbuf();
    std::string s = ss.str();
    std::replace(s.begin(), s.end(), ',', ' ');
    std::istringstream is(s);
    std::vector<llama_token> v; long long x;
    while (is >> x) v.push_back((llama_token) x);
    return v;
}

static int envi(const char * k, int d) { const char * v = getenv(k); return v ? atoi(v) : d; }

int main(int argc, char ** argv) {
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    common_init();

    const char * tf = getenv("DETP_TOKENS");
    const char * of = getenv("DETP_OUT");
    if (!tf || !of) { fprintf(stderr, "DETP_TOKENS and DETP_OUT required\n"); return 1; }
    const int R = envi("DETP_RUNS", 3), N = envi("DETP_N", 32);

    probe pr;
    const char * hm = getenv("DETP_HASH");
    if (hm && strcmp(hm, "1") == 0) pr.mode = 1;
    if (hm && strcmp(hm, "layer") == 0) {
        pr.mode = 2;
        std::string s = getenv("DETP_HASH_NAMES") ? getenv("DETP_HASH_NAMES") : "l_out,ffn_out,ffn_moe_out,attn_out,result_output";
        std::istringstream is(s); std::string tok;
        while (std::getline(is, tok, ',')) if (!tok.empty()) pr.names.push_back(tok);
    }
    if (const char * ff = getenv("DETP_FA")) {
        g_fa_out = fopen(ff, "w");
        if (pr.mode == 0) pr.mode = 2;   // no names: only FA nodes are asked for (and hashed)
    }
    g_fa_dump = getenv("DETP_FA_DUMP");
    // DETP_ROWS_OPS=1: name-walk compare (first 40 diffs); =2: also dump every node's last-row hash per width (offline match)
    const int rows_ops = envi("DETP_ROWS_OPS", 0);
    pr.rows_mode = getenv("DETP_ROWS") && rows_ops >= 1;
    pr.per_row = pr.rows_mode && rows_ops == 3;
    if (pr.mode != 0 || pr.rows_mode) { params.cb_eval = cb; params.cb_eval_user_data = &pr; }
    params.warmup = false;
    if (envi("DETP_RS_SEQ", 0) > 0) {
        params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        params.speculative.draft.n_max = envi("DETP_RS_SEQ", 0);
    }

    llama_backend_init();
    auto init = common_init_from_params(params);
    llama_model * model = init->model();
    llama_context * ctx = init->context();
    if (!model || !ctx) { fprintf(stderr, "load failed\n"); return 1; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    int n_extract = 0;
    if (const char * ex = getenv("DETP_EXTRACT")) {
        std::string s = ex; std::replace(s.begin(), s.end(), ',', ' ');
        std::istringstream is(s); int l;
        while (is >> l) { llama_set_embeddings_layer_inp(ctx, (uint32_t) l, true); ++n_extract; }
        if (envi("DETP_EXTRACT_DEV", 0)) llama_set_embeddings_layer_inp_dev(ctx, true);
    }
    printf("DETP config n_rs_seq=%u extract=%d extract_dev=%d\n", llama_n_rs_seq(ctx), n_extract, envi("DETP_EXTRACT_DEV", 0));

    // DETP_SPEC="7,4,2": served verify walk, teacher-forced to the greedy ids. Ref: prefill + single steps (logits per position).
    // Walk: from the same prefill, decode S[p..p+n-1] as one all-logits batch, compare each row to ref, keep a = DETP_SPEC_ACC
    // drafts (cycled), seq_rm(p+a+1, -1) as the server does, continue at p+a+1. Rows past a re-run after the rollback.
    if (const char * sw = getenv("DETP_SPEC")) {
        std::vector<int> W, A;
        { std::string s = sw; std::replace(s.begin(), s.end(), ',', ' '); std::istringstream is(s); int x; while (is >> x) W.push_back(x); }
        { std::string s = getenv("DETP_SPEC_ACC") ? getenv("DETP_SPEC_ACC") : "3,0,6,1,5,2,4"; std::replace(s.begin(), s.end(), ',', ' ');
          std::istringstream is(s); int x; while (is >> x) A.push_back(x); }
        const std::vector<llama_token> prompt = read_ids(tf);
        const int np = (int) prompt.size();
        FILE * out = fopen(of, "w");
        llama_memory_t mem = llama_get_memory(ctx);
        auto argmax = [&](const float * lg) { int a = 0; for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[a]) a = i; return a; };
        auto hlg = [&](const float * lg) { return fnv((const uint8_t *) lg, sizeof(float) * n_vocab, 1469598103934665603ull); };
        auto prefill = [&]() {
            llama_memory_clear(mem, true);
            llama_batch b = llama_batch_init(np, 0, 1);
            for (int i = 0; i < np; ++i) badd(b, prompt[i], (llama_pos) i, i + 1 == np);
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "spec prefill failed\n"); exit(3); }
            llama_batch_free(b);
        };
        std::vector<llama_token> S = prompt;
        std::vector<uint64_t> ref_h(np + N, 0);
        prefill();
        S.push_back(argmax(llama_get_logits_ith(ctx, -1)));
        for (int q = np; q < np + N - 1; ++q) {
            llama_batch c = llama_batch_init(1, 0, 1);
            badd(c, S[q], (llama_pos) q, true);
            if (llama_decode(ctx, c) != 0) { fprintf(stderr, "spec ref step failed\n"); exit(3); }
            llama_batch_free(c);
            const float * lg = llama_get_logits_ith(ctx, -1);
            ref_h[q] = hlg(lg);
            S.push_back(argmax(lg));
            fprintf(out, "{\"ref\":true,\"p\":%d,\"argmax\":%d,\"h\":\"%016llx\"}\n", q, S.back(), (unsigned long long) ref_h[q]);
        }
        prefill();
        int p = np, k = 0, rows = 0, red = 0, first = -1, rb = 0, rb_fail = 0;
        while (p < np + N - 1) {
            const int n = std::min(W[k % W.size()], np + N - 1 - p);
            llama_batch b = llama_batch_init(n, 0, 1);
            for (int j = 0; j < n; ++j) badd(b, S[p + j], (llama_pos) (p + j), true);
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "spec verify failed\n"); exit(3); }
            llama_batch_free(b);
            for (int j = 0; j < n; ++j) {
                const float * lg = llama_get_logits_ith(ctx, j);
                const uint64_t h = hlg(lg);
                const bool r = h != ref_h[p + j];
                rows++; red += r;
                if (r && first < 0) first = p + j;
                fprintf(out, "{\"spec_row\":true,\"k\":%d,\"p\":%d,\"j\":%d,\"w\":%d,\"argmax\":%d,\"ref_argmax\":%d,\"h\":\"%016llx\",\"red\":%d}\n",
                        k, p + j, j, n, argmax(lg), S[p + j + 1], (unsigned long long) h, (int) r);
            }
            const int a = std::min(A[k % A.size()], n - 1);
            if (a < n - 1) {
                const bool ok = llama_memory_seq_rm(mem, 0, p + a + 1, -1);
                rb++; rb_fail += !ok;
                fprintf(out, "{\"rollback\":true,\"k\":%d,\"from\":%d,\"n\":%d,\"ok\":%d}\n", k, p + a + 1, n - 1 - a, (int) ok);
            }
            p += a + 1; k++;
        }
        fprintf(out, "{\"summary\":true,\"spec\":true,\"rows\":%d,\"red\":%d,\"first_red_pos\":%d,\"rollbacks\":%d,\"rollback_fail\":%d,\"n_rs_seq\":%u,\"extract\":%d}\n",
                rows, red, first, rb, rb_fail, llama_n_rs_seq(ctx), n_extract);
        fclose(out);
        printf("DETP spec rows=%d red=%d first_red_pos=%d rollbacks=%d rollback_fail=%d\n", rows, red, first, rb, rb_fail);
        llama_backend_free();
        return 0;
    }

    const std::vector<llama_token> prompt = read_ids(tf);
    FILE * out = fopen(of, "w");
    std::vector<llama_token> ref;                       // run-1 greedy ids
    std::vector<uint64_t> ref_lh;                       // run-1 logits hash per step
    std::vector<rec> ref_nodes;
    int n_bad_runs = 0;

    // history arms: DETP_CLEAR=data|nodata|seq (how memory is reset between runs; seq = llama-server style seq_rm),
    // DETP_PRE=<ids file>: before every odd run, decode this prompt + DETP_PRE_N greedy steps, then reset again
    const char * cm = getenv("DETP_CLEAR");
    const int clear_mode = !cm || strcmp(cm, "data") == 0 ? 0 : strcmp(cm, "nodata") == 0 ? 1 : 2;
    const char * pf = getenv("DETP_PRE");
    const std::vector<llama_token> pre = pf ? read_ids(pf) : std::vector<llama_token>();
    const int pre_n = envi("DETP_PRE_N", 16);
    auto reset = [&]() {
        llama_memory_t mem = llama_get_memory(ctx);
        if (clear_mode == 2) llama_memory_seq_rm(mem, 0, -1, -1);
        else llama_memory_clear(mem, clear_mode == 0);
    };
    auto pollute = [&]() {
        llama_batch b = llama_batch_init((int) pre.size(), 0, 1);
        for (size_t i = 0; i < pre.size(); ++i) badd(b, pre[i], (llama_pos) i, i + 1 == pre.size());
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "pre decode failed\n"); exit(3); }
        llama_batch_free(b);
        for (int s = 0; s < pre_n; ++s) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            int a = 0; for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[a]) a = i;
            llama_batch c = llama_batch_init(1, 0, 1);
            badd(c, a, (llama_pos) (pre.size() + s), true);
            if (llama_decode(ctx, c) != 0) { fprintf(stderr, "pre step failed\n"); exit(3); }
            llama_batch_free(c);
        }
    };
    // GOAL 3b, DETP_ROWS="1,2,4,5,8,1": row-independence. Build S = prompt + greedy ids (zeroed memory), then for each
    // target position t (DETP_ROWS_POS offsets from the last prompt position) and width w: zero memory, prefill
    // S[0..t-8], single-step S[t-7..t-w], decode S[t-w+1..t] as ONE batch (every row outputs), compare row t's logits.
    if (const char * rw = getenv("DETP_ROWS")) {
        std::vector<int> widths, offs;
        { std::string s = rw; std::replace(s.begin(), s.end(), ',', ' '); std::istringstream is(s); int x; while (is >> x) widths.push_back(x); }
        { std::string s = getenv("DETP_ROWS_POS") ? getenv("DETP_ROWS_POS") : "0,36"; std::replace(s.begin(), s.end(), ',', ' ');
          std::istringstream is(s); int x; while (is >> x) offs.push_back(x); }
        const int max_off = *std::max_element(offs.begin(), offs.end());
        // lane-304 PL-LI-180: every width single-steps the same window [t-span+1, t-w] so a w > 8 batch row has a
        // single-step reference (served plain decodes those positions one at a time, never as prefill).
        const int span = std::max(8, *std::max_element(widths.begin(), widths.end()));
        llama_memory_t mem = llama_get_memory(ctx);
        auto dec = [&](const std::vector<llama_token> & S, int p0, int p1, bool all) {   // positions [p0, p1)
            if (p1 <= p0) return;
            llama_batch b = llama_batch_init(p1 - p0, 0, 1);
            for (int i = p0; i < p1; ++i) badd(b, S[i], (llama_pos) i, all || i + 1 == p1);
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "rows decode failed\n"); exit(3); }
            llama_batch_free(b);
        };
        std::vector<llama_token> S = prompt;
        llama_memory_clear(mem, true);
        dec(S, 0, (int) S.size(), false);
        for (int s = 0; s < max_off; ++s) {
            const float * lg = llama_get_logits_ith(ctx, -1);
            int a = 0; for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[a]) a = i;
            S.push_back(a);
            dec(S, (int) S.size() - 1, (int) S.size(), true);
        }
        int bad = 0;
        for (int off : offs) {
            const int t = (int) prompt.size() - 1 + off;
            std::vector<float> ref_lg;
            uint64_t ref_h = 0;
            std::vector<rrec> ref_ops;
            for (size_t wi = 0; wi < widths.size(); ++wi) {
                const int w = widths[wi];
                llama_memory_clear(mem, true);
                pr.step = (int) wi;
                dec(S, 0, t - span + 1, false);
                // ops=3: every node's per-token hash, keyed by absolute position p; single steps are the per-position reference
                auto dump3 = [&](const std::vector<rrec> & v, int p0, int nw, bool single) {
                    for (size_t i = 0; i < v.size(); ++i) {
                        const rrec & o = v[i];
                        if (o.amb) { fprintf(out, "{\"r3\":true,\"t\":%d,\"w\":%d,\"s\":%d,\"i\":%zu,\"name\":\"%s\",\"op\":\"%s\",\"amb\":%d}\n",
                                             t, w, (int) single, i, o.name.c_str(), ggml_op_name((ggml_op) o.op), o.amb); continue; }
                        for (size_t r = 0; r < o.rh.size(); ++r)
                            fprintf(out, "{\"r3\":true,\"t\":%d,\"w\":%d,\"s\":%d,\"p\":%d,\"i\":%zu,\"name\":\"%s\",\"op\":\"%s\",\"n\":%zu,\"h\":\"%016llx\"}\n",
                                    t, w, (int) single, p0 + (nw == 1 ? 0 : (o.at_last ? nw - 1 : (int) r)), i, o.name.c_str(), ggml_op_name((ggml_op) o.op), o.n,
                                    (unsigned long long) o.rh[r]);
                    }
                };
                for (int i = t - span + 1; i <= t - w; ++i) {
                    std::vector<rrec> sops;
                    if (pr.per_row) { pr.n_tok = 1; pr.rows_cur = &sops; }
                    dec(S, i, i + 1, true);
                    pr.rows_cur = nullptr;
                    if (pr.per_row) dump3(sops, i, 1, true);
                }
                std::vector<rrec> ops;
                pr.n_tok = w; pr.rows_cur = pr.rows_mode ? &ops : nullptr;
                dec(S, t - w + 1, t + 1, true);
                pr.rows_cur = nullptr;
                if (pr.per_row) dump3(ops, t - w + 1, w, false);
                if (pr.rows_mode && rows_ops == 2) {
                    for (size_t i = 0; i < ops.size(); ++i) {
                        const rrec & o = ops[i];
                        double ma = 0; for (float x : o.last) ma = std::max(ma, (double) std::fabs(x));
                        fprintf(out, "{\"node\":true,\"t\":%d,\"w\":%d,\"i\":%zu,\"name\":\"%s\",\"op\":\"%s\",\"n\":%zu,\"h\":\"%016llx\",\"ma\":%.6g}\n",
                                t, w, i, o.name.c_str(), ggml_op_name((ggml_op) o.op), o.last.size(),
                                (unsigned long long) fnv((const uint8_t *) o.last.data(), o.last.size() * 4, 1469598103934665603ull), ma);
                    }
                }
                if (pr.rows_mode) {
                    if (wi == 0) ref_ops = ops;
                    else {   // walk both node lists in order, matching by name; report the first 40 value differences
                        size_t j = 0; int nd = 0, nskip = 0;
                        for (size_t i = 0; i < ops.size() && nd < 40; ++i) {
                            size_t k = j;
                            while (k < ref_ops.size() && ref_ops[k].name != ops[i].name) ++k;
                            if (k == ref_ops.size()) { ++nskip; continue; }
                            j = k + 1;
                            const rrec & a = ref_ops[k]; const rrec & b = ops[i];
                            if (a.last.size() != b.last.size()) { ++nskip; continue; }
                            double md = 0; for (size_t e = 0; e < a.last.size(); ++e) md = std::max(md, (double) std::fabs(a.last[e] - b.last[e]));
                            if (memcmp(a.last.data(), b.last.data(), a.last.size() * 4) != 0) {
                                fprintf(out, "{\"rows_op\":true,\"t\":%d,\"w\":%d,\"idx\":%zu,\"name\":\"%s\",\"op\":\"%s\",\"n\":%zu,\"maxdiff\":%.6g}\n",
                                        t, w, i, b.name.c_str(), ggml_op_name((ggml_op) b.op), b.last.size(), md);
                                ++nd;
                            }
                        }
                        fprintf(out, "{\"rows_ops_summary\":true,\"t\":%d,\"w\":%d,\"nodes\":%zu,\"ref_nodes\":%zu,\"shape_or_name_skips\":%d,\"diffs_listed\":%d}\n",
                                t, w, ops.size(), ref_ops.size(), nskip, nd);
                    }
                }
                const float * lg = llama_get_logits_ith(ctx, -1);
                const uint64_t h = fnv((const uint8_t *) lg, sizeof(float) * n_vocab, 1469598103934665603ull);
                int a = 0; for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[a]) a = i;
                double md = 0;
                if (wi == 0) { ref_lg.assign(lg, lg + n_vocab); ref_h = h; }
                else for (int i = 0; i < n_vocab; ++i) md = std::max(md, (double) std::fabs(lg[i] - ref_lg[i]));
                const bool red = wi > 0 && h != ref_h;
                bad += red;
                fprintf(out, "{\"rows\":true,\"t\":%d,\"w\":%d,\"argmax\":%d,\"lh\":\"%016llx\",\"maxdiff_vs_first\":%.6g,\"red\":%d}\n",
                        t, w, a, (unsigned long long) h, md, (int) red);
                printf("rows t=%d w=%d argmax=%d lh=%016llx maxdiff=%.6g %s\n", t, w, a, (unsigned long long) h, md, red ? "RED" : "ok");
                fflush(out);
            }
        }
        fprintf(out, "{\"summary\":true,\"rows_mode\":true,\"bad\":%d}\n", bad);
        fclose(out);
        if (g_fa_out) fclose(g_fa_out);
        printf("DETP rows bad=%d\n", bad);
        llama_backend_free();
        return 0;
    }

    // cost mode, DETP_VERIFY=<continuation ids file>: teacher-forced, so every arm decodes the SAME ids (no path confound).
    // Per rep and width w (DETP_VERIFY_W="1,4"): seq_rm, prefill prompt, then decode the continuation in w-row all-logits
    // batches (w=1 = plain decode, w>1 = draft verify shape); each decode timed to llama_synchronize. Rep 0 = warm.
    if (const char * vf = getenv("DETP_VERIFY")) {
        const std::vector<llama_token> cont = read_ids(vf);
        std::vector<int> widths;
        { std::string s = getenv("DETP_VERIFY_W") ? getenv("DETP_VERIFY_W") : "1,4"; std::replace(s.begin(), s.end(), ',', ' ');
          std::istringstream is(s); int x; while (is >> x) widths.push_back(x); }
        const int reps = envi("DETP_VERIFY_REPS", 6);
        llama_memory_t mem = llama_get_memory(ctx);
        for (int rep = 0; rep < reps; ++rep) {
            for (int w : widths) {
                llama_memory_seq_rm(mem, 0, -1, -1);
                const size_t np = prompt.size();
                llama_batch b = llama_batch_init((int) np, 0, 1);
                for (size_t i = 0; i < np; ++i) badd(b, prompt[i], (llama_pos) i, i + 1 == np);
                int64_t t0 = ggml_time_us();
                if (llama_decode(ctx, b) != 0) { fprintf(stderr, "verify prefill failed\n"); return 2; }
                llama_synchronize(ctx);
                const double pp_ms = (ggml_time_us() - t0) / 1000.0;
                llama_batch_free(b);
                double dec_ms = 0; int steps = 0; uint64_t h = 1469598103934665603ull;
                for (size_t i = 0; i < cont.size(); i += w) {
                    const int n = (int) std::min<size_t>(w, cont.size() - i);
                    llama_batch c = llama_batch_init(n, 0, 1);
                    for (int j = 0; j < n; ++j) badd(c, cont[i + j], (llama_pos) (np + i + j), true);
                    t0 = ggml_time_us();
                    if (llama_decode(ctx, c) != 0) { fprintf(stderr, "verify step failed\n"); return 2; }
                    llama_synchronize(ctx);
                    dec_ms += (ggml_time_us() - t0) / 1000.0; ++steps;
                    llama_batch_free(c);
                    h = fnv((const uint8_t *) llama_get_logits_ith(ctx, n - 1), sizeof(float) * n_vocab, h);
                }
                fprintf(out, "{\"verify\":true,\"rep\":%d,\"w\":%d,\"prompt\":%zu,\"cont\":%zu,\"pp_ms\":%.3f,\"steps\":%d,"
                        "\"dec_ms\":%.3f,\"step_ms\":%.4f,\"tok_s\":%.3f,\"lh\":\"%016llx\"}\n", rep, w, np, cont.size(), pp_ms,
                        steps, dec_ms, dec_ms / steps, cont.size() * 1000.0 / dec_ms, (unsigned long long) h);
                printf("verify rep=%d w=%d pp_ms=%.1f step_ms=%.3f tok_s=%.2f\n", rep, w, pp_ms, dec_ms / steps, cont.size() * 1000.0 / dec_ms);
                fflush(out);
            }
        }
        fclose(out);
        llama_backend_free();
        return 0;
    }

    fprintf(out, "{\"clear_mode\":%d,\"pre\":%zu,\"pre_n\":%d}\n", clear_mode, pre.size(), pre_n);

    for (int r = 0; r < R; ++r) {
        g_run = r;
        if (r == 0) llama_memory_clear(llama_get_memory(ctx), true);
        else reset();
        if (!pre.empty() && (r & 1)) { pr.cur = nullptr; pollute(); reset(); }
        std::vector<rec> nodes;
        pr.cur = &nodes;
        std::vector<llama_token> ids;
        int first_logit_diff = -1, first_id_diff = -1;
        for (int s = 0; s < N; ++s) {
            pr.step = s;
            int rc;
            if (s == 0) {
                llama_batch b = llama_batch_init((int) prompt.size(), 0, 1);
                for (size_t i = 0; i < prompt.size(); ++i) badd(b, prompt[i], (llama_pos) i, i + 1 == prompt.size());
                rc = llama_decode(ctx, b);
                llama_batch_free(b);
            } else {
                llama_token t = r == 0 ? ids.back() : ref[s - 1];
                llama_batch b = llama_batch_init(1, 0, 1);
                badd(b, t, (llama_pos) (prompt.size() + s - 1), true);
                rc = llama_decode(ctx, b);
                llama_batch_free(b);
            }
            if (rc != 0) { fprintf(stderr, "decode rc=%d run %d step %d\n", rc, r, s); return 2; }
            const float * lg = llama_get_logits_ith(ctx, -1);
            int a = 0, b2 = -1;
            for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[a]) a = i;
            for (int i = 0; i < n_vocab; ++i) if (i != a && (b2 < 0 || lg[i] > lg[b2])) b2 = i;
            // log-softmax gap top1-top2 equals the raw logit gap
            const double gap = (double) lg[a] - (double) lg[b2];
            const uint64_t lh = fnv((const uint8_t *) lg, sizeof(float) * n_vocab, 1469598103934665603ull);
            ids.push_back(a);
            if (r == 0) { ref.push_back(a); ref_lh.push_back(lh); }
            else {
                if (first_logit_diff < 0 && lh != ref_lh[s]) first_logit_diff = s;
                if (first_id_diff < 0 && a != ref[s]) first_id_diff = s;
            }
            fprintf(out, "{\"run\":%d,\"step\":%d,\"argmax\":%d,\"second\":%d,\"gap\":%.6f,\"lh\":\"%016llx\"}\n",
                    r, s, a, b2, gap, (unsigned long long) lh);
        }
        pr.cur = nullptr;
        if (r == 0) { ref_nodes = nodes; fprintf(out, "{\"run\":0,\"nodes\":%zu}\n", nodes.size()); }
        else {
            if (first_logit_diff >= 0) ++n_bad_runs;
            // first node whose values differ, in graph order; plus the first 12 differing nodes of that step
            long first = -1; int nd = 0;
            const size_t m = std::min(nodes.size(), ref_nodes.size());
            for (size_t i = 0; i < m; ++i) {
                const rec & x = nodes[i]; const rec & y = ref_nodes[i];
                if (x.name != y.name || x.step != y.step) { fprintf(out, "{\"run\":%d,\"node_misalign\":%zu}\n", r, i); break; }
                // whole-cache views/writes hash stale cells too, so they differ by construction under DETP_PRE
                if (x.h != y.h && strncmp(x.name.c_str(), "cache_", 6) != 0) {
                    if (first < 0) first = (long) i;
                    if (x.step != nodes[first].step) break;
                    if (nd++ < 40) {
                        fprintf(out, "{\"run\":%d,\"diff_node\":%zu,\"step\":%d,\"name\":\"%s\",\"op\":\"%s\",\"ne\":[%lld,%lld,%lld,%lld]}\n",
                            r, i, x.step, x.name.c_str(), ggml_op_name((ggml_op) x.op),
                            (long long) x.ne[0], (long long) x.ne[1], (long long) x.ne[2], (long long) x.ne[3]);
                    }
                }
            }
            fprintf(out, "{\"run\":%d,\"first_logit_diff_step\":%d,\"first_id_diff_step\":%d,\"nodes\":%zu,\"first_diff_node\":%ld}\n",
                    r, first_logit_diff, first_id_diff, nodes.size(), first);
            printf("run %d: first_logit_diff_step=%d first_id_diff_step=%d first_diff_node=%ld %s\n", r, first_logit_diff,
                   first_id_diff, first, first >= 0 ? nodes[first].name.c_str() : "");
        }
        fflush(out);
    }
    fprintf(out, "{\"summary\":true,\"runs\":%d,\"n\":%d,\"bad_runs\":%d,\"hash_mode\":%d}\n", R, N, n_bad_runs, pr.mode);
    fclose(out);
    if (g_fa_out) fclose(g_fa_out);
    printf("DETP runs=%d n=%d bad_runs=%d hash_mode=%d\n", R, N, n_bad_runs, pr.mode);
    llama_backend_free();
    return 0;
}
