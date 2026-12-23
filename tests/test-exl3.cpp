// Permanent CPU <-> Vulkan parity test for clean-room MITNC-1.0 GGML_TYPE_EXL3 (203).
// Covers EXL3-KFC (MUL1 + TILE_TC + half-bit 2.5/3.5 + 6/8bpw), EXL3-INT8 (MUL24_INT8 + TILE_WMMA),
// MCG/3INST FP32 fallback, view_2d prefix views, WMMA prefill (N=64), and per-expert mixed-K MoE MUL_MAT_ID!

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../ggml/src/ggml-exl3.h"
#include "ggml-vulkan.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

static uint32_t xorshift32(uint32_t & s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static std::vector<uint8_t> build_exl3_blob(
    uint32_t M, uint32_t K, uint32_t n_experts,
    uint32_t codebook, uint32_t flags,
    const std::vector<uint32_t> & exp_rates_x2, uint32_t seed) {
    const uint32_t pad_rows = (M + 127u) & ~127u;
    const uint32_t pad_cols = (K + 127u) & ~127u;
    const uint32_t nt = pad_rows >> 4;
    const uint32_t kt = pad_cols >> 4;
    const bool per_exp = (flags & GGML_EXL3_FLAG_PER_EXPERT_META) != 0u;

    uint64_t trellis_words = 0;
    std::vector<ggml_exl3_expert_meta> metas(n_experts);
    for (uint32_t e = 0; e < n_experts; ++e) {
        const uint32_t rx2 = exp_rates_x2[e % exp_rates_x2.size()];
        metas[e].trellis_u32_off = trellis_words;
        metas[e].rate_x2         = rx2;
        metas[e].reserved        = 0;
        trellis_words += (uint64_t) nt * kt * (4u * rx2);
    }

    auto align16 = [](uint64_t v) -> uint64_t { return (v + 15ull) & ~15ull; };
    const uint64_t trellis_off = GGML_EXL3_HEADER_BYTES;
    const uint64_t trellis_bytes = trellis_words * sizeof(uint32_t);
    uint64_t cur = align16(trellis_off + trellis_bytes);

    uint64_t suh_off = 0;
    if (flags & GGML_EXL3_FLAG_HAS_SUH) {
        suh_off = cur;
        cur = align16(cur + (uint64_t) n_experts * pad_cols * sizeof(ggml_fp16_t));
    }
    uint64_t svh_off = 0;
    if (flags & GGML_EXL3_FLAG_HAS_SVH) {
        svh_off = cur;
        cur = align16(cur + (uint64_t) n_experts * pad_rows * sizeof(ggml_fp16_t));
    }
    uint64_t meta_off = 0;
    if (per_exp) {
        meta_off = cur;
        cur = align16(cur + (uint64_t) n_experts * sizeof(ggml_exl3_expert_meta));
    }
    const uint64_t blob_bytes = cur;

    std::vector<uint8_t> blob(blob_bytes, 0);
    ggml_exl3_header hdr = {};
    hdr.magic       = GGML_EXL3_MAGIC;
    hdr.version     = GGML_EXL3_VERSION;
    hdr.rows        = M;
    hdr.cols        = K;
    hdr.padded_rows = pad_rows;
    hdr.padded_cols = pad_cols;
    hdr.n_experts   = n_experts;
    hdr.codebook    = codebook;
    hdr.rate_x2     = per_exp ? 0u : exp_rates_x2[0];
    hdr.flags       = flags;
    hdr.trellis_off = trellis_off;
    hdr.suh_off     = suh_off;
    hdr.svh_off     = svh_off;
    hdr.meta_off    = meta_off;
    hdr.blob_bytes  = blob_bytes;
    static_assert(sizeof(hdr) == GGML_EXL3_HEADER_BYTES, "hdr size");
    memcpy(blob.data(), &hdr, sizeof(hdr));

    uint32_t rng = seed;
    uint32_t * tr_p = reinterpret_cast<uint32_t *>(blob.data() + trellis_off);
    for (uint64_t i = 0; i < trellis_words; ++i) {
        tr_p[i] = xorshift32(rng);
    }
    if (suh_off) {
        ggml_fp16_t * p = reinterpret_cast<ggml_fp16_t *>(blob.data() + suh_off);
        for (uint64_t i = 0; i < (uint64_t) n_experts * pad_cols; ++i) {
            p[i] = ggml_fp32_to_fp16((xorshift32(rng) & 1u) ? 1.0f : -1.0f);
        }
    }
    if (svh_off) {
        ggml_fp16_t * p = reinterpret_cast<ggml_fp16_t *>(blob.data() + svh_off);
        for (uint64_t i = 0; i < (uint64_t) n_experts * pad_rows; ++i) {
            float sc = 0.02f + 0.08f * ((float)(xorshift32(rng) & 1023u) / 1023.0f);
            if (xorshift32(rng) & 1u) sc = -sc;
            p[i] = ggml_fp32_to_fp16(sc);
        }
    }
    if (meta_off) {
        memcpy(blob.data() + meta_off, metas.data(), metas.size() * sizeof(ggml_exl3_expert_meta));
    }
    return blob;
}

static bool run_case(
    ggml_backend_t cpu, ggml_backend_t gpu,
    const char * label,
    const std::vector<uint8_t> & blob,
    uint32_t M, uint32_t K, uint32_t n_exp,
    int op_kind, // 0=MUL_MAT, 1=MUL_MAT_VIEW, 2=MUL_MAT_ID
    int n_tok, int s1_ne1, float rel_tol) {
    ggml_exl3_header hdr;
    if (!ggml_exl3_parse_header(blob.data(), blob.size(), &hdr)) {
        printf("[FAIL] %s: parse_header failed\n", label);
        return false;
    }

    std::vector<float> out_cpu, out_gpu;
    for (int is_gpu = 0; is_gpu < 2; ++is_gpu) {
        ggml_backend_t bk = is_gpu ? gpu : cpu;
        ggml_init_params ip = { 128u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * w = (n_exp > 1)
            ? ggml_new_tensor_3d(ctx, GGML_TYPE_EXL3, K, M, n_exp)
            : ggml_new_tensor_2d(ctx, GGML_TYPE_EXL3, K, M);
        w->nb[0] = 1;
        w->nb[1] = 1;
        w->nb[2] = blob.size();
        w->nb[3] = blob.size();
        uint32_t max_rx2 = hdr.rate_x2;
        auto is_le10 = [](uint32_t r) { return r == 4u || r == 5u || r == 6u || r == 7u || r == 8u || r == 10u; };
        uint32_t all_le10 = is_le10(hdr.rate_x2) ? 1u : 0u;
        if ((hdr.flags & GGML_EXL3_FLAG_PER_EXPERT_META) != 0u && hdr.n_experts > 0u) {
            max_rx2 = 0u;
            all_le10 = 1u;
            const auto * em = reinterpret_cast<const ggml_exl3_expert_meta *>(blob.data() + hdr.meta_off);
            for (uint32_t ei = 0; ei < hdr.n_experts; ++ei) {
                if (em[ei].rate_x2 > max_rx2) max_rx2 = em[ei].rate_x2;
                if (!is_le10(em[ei].rate_x2)) all_le10 = 0u;
            }
        }
        uint32_t meta_u32[6] = {
            hdr.padded_rows,
            hdr.padded_cols,
            (hdr.codebook & 0xFFu) | ((hdr.rate_x2 & 0xFFu) << 8) | ((hdr.flags & 0xFFFFu) << 16),
            hdr.n_experts,
            max_rx2,
            all_le10,
        };
        memcpy(w->op_params, meta_u32, sizeof(meta_u32));

        ggml_tensor * x = nullptr;
        ggml_tensor * ids = nullptr;
        ggml_tensor * dst = nullptr;
        if (op_kind == 0) {
            x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tok);
            dst = ggml_mul_mat(ctx, w, x);
        } else if (op_kind == 1) {
            ggml_tensor * w_sub = ggml_view_2d(ctx, w, K, M / 2, w->nb[1], 0);
            x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tok);
            dst = ggml_mul_mat(ctx, w_sub, x);
        } else {
            const int n_ids = 4;
            x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, s1_ne1, n_tok);
            ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tok);
            dst = ggml_mul_mat_id(ctx, w, x, ids);
        }

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(w, blob.data(), 0, blob.size());

        std::vector<float> hx(ggml_nelements(x));
        uint32_t rng = 0x12345678u;
        for (size_t i = 0; i < hx.size(); ++i) {
            hx[i] = ((float)(xorshift32(rng) & 2047u) / 1024.0f - 1.0f) * 0.5f;
        }
        ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));

        if (ids) {
            std::vector<int32_t> hi(ggml_nelements(ids));
            for (size_t i = 0; i < hi.size(); ++i) {
                hi[i] = (int32_t) (xorshift32(rng) % n_exp);
            }
            ggml_backend_tensor_set(ids, hi.data(), 0, hi.size() * sizeof(int32_t));
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_backend_graph_compute(bk, gf);

        std::vector<float> & out = is_gpu ? out_gpu : out_cpu;
        out.resize(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    int nans = 0;
    for (size_t i = 0; i < out_cpu.size(); ++i) {
        if (!std::isfinite(out_gpu[i]) || !std::isfinite(out_cpu[i])) { ++nans; continue; }
        double d = (double) out_gpu[i] - (double) out_cpu[i];
        err2 += d * d;
        ref2 += (double) out_cpu[i] * (double) out_cpu[i];
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    }
    double rel_l2 = std::sqrt(err2 / (ref2 + 1e-12));
    bool pass = (nans == 0) && (rel_l2 <= rel_tol);
    printf("[%s] %-42s N=%-3d max_abs=%.3e rel_l2=%.3e nan=%d (ref=%.5f got=%.5f)\n",
        pass ? "PASS" : "FAIL", label, n_tok, max_abs, rel_l2, nans,
        out_cpu.empty() ? 0.0f : out_cpu[0], out_gpu.empty() ? 0.0f : out_gpu[0]);
    return pass;
}

static bool run_get_rows_case(
    ggml_backend_t cpu, ggml_backend_t gpu,
    const char * label,
    const std::vector<uint8_t> & blob,
    uint32_t M, uint32_t K, int n_rows, float rel_tol) {
    ggml_exl3_header hdr;
    if (!ggml_exl3_parse_header(blob.data(), blob.size(), &hdr)) {
        printf("[FAIL] %s: parse_header failed\n", label);
        return false;
    }
    std::vector<float> out_cpu, out_gpu;
    for (int is_gpu = 0; is_gpu < 2; ++is_gpu) {
        ggml_backend_t bk = is_gpu ? gpu : cpu;
        ggml_init_params ip = { 64u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_EXL3, K, M);
        w->nb[0] = 1; w->nb[1] = 1; w->nb[2] = blob.size(); w->nb[3] = blob.size();
        uint32_t meta_u32[4] = {
            hdr.padded_rows, hdr.padded_cols,
            (hdr.codebook & 0xFFu) | ((hdr.rate_x2 & 0xFFu) << 8) | ((hdr.flags & 0xFFFFu) << 16),
            hdr.n_experts
        };
        memcpy(w->op_params, meta_u32, sizeof(meta_u32));
        ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows);
        ggml_tensor * dst = ggml_get_rows(ctx, w, ids);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(w, blob.data(), 0, blob.size());
        std::vector<int32_t> hi(n_rows);
        uint32_t rng = 0x55AA1234u;
        for (int i = 0; i < n_rows; ++i) hi[i] = (int32_t) (xorshift32(rng) % M);
        ggml_backend_tensor_set(ids, hi.data(), 0, hi.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_backend_graph_compute(bk, gf);
        std::vector<float> & out = is_gpu ? out_gpu : out_cpu;
        out.resize(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    int nans = 0;
    for (size_t i = 0; i < out_cpu.size(); ++i) {
        if (!std::isfinite(out_gpu[i]) || !std::isfinite(out_cpu[i])) { ++nans; continue; }
        double d = (double) out_gpu[i] - (double) out_cpu[i];
        err2 += d * d; ref2 += (double) out_cpu[i] * (double) out_cpu[i];
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    }
    double rel_l2 = std::sqrt(err2 / (ref2 + 1e-12));
    bool pass = (nans == 0) && (rel_l2 <= rel_tol);
    printf("[%s] %-42s R=%-3d max_abs=%.3e rel_l2=%.3e nan=%d (ref=%.5f got=%.5f)\n",
        pass ? "PASS" : "FAIL", label, n_rows, max_abs, rel_l2, nans,
        out_cpu.empty() ? 0.0f : out_cpu[0], out_gpu.empty() ? 0.0f : out_gpu[0]);
    return pass;
}

static bool run_moe_gu_case(
    ggml_backend_t cpu, ggml_backend_t gpu,
    const char * label,
    const std::vector<uint8_t> & blob_g,
    const std::vector<uint8_t> & blob_u,
    uint32_t M, uint32_t K, uint32_t n_exp,
    int n_tok, float rel_tol) {
    ggml_exl3_header hg, hu;
    if (!ggml_exl3_parse_header(blob_g.data(), blob_g.size(), &hg) ||
        !ggml_exl3_parse_header(blob_u.data(), blob_u.size(), &hu)) {
        printf("[FAIL] %s: parse_header failed\n", label);
        return false;
    }
    auto fill_meta = [](ggml_tensor * w, const std::vector<uint8_t> & b, const ggml_exl3_header & h) {
        w->nb[0] = 1; w->nb[1] = 1; w->nb[2] = b.size(); w->nb[3] = b.size();
        uint32_t max_rx2 = h.rate_x2;
        auto is_le10 = [](uint32_t r) { return r == 4u || r == 5u || r == 6u || r == 7u || r == 8u || r == 10u; };
        uint32_t all_le10 = is_le10(h.rate_x2) ? 1u : 0u;
        if ((h.flags & GGML_EXL3_FLAG_PER_EXPERT_META) != 0u && h.n_experts > 0u) {
            max_rx2 = 0u; all_le10 = 1u;
            const auto * em = reinterpret_cast<const ggml_exl3_expert_meta *>(b.data() + h.meta_off);
            for (uint32_t ei = 0; ei < h.n_experts; ++ei) {
                if (em[ei].rate_x2 > max_rx2) max_rx2 = em[ei].rate_x2;
                if (!is_le10(em[ei].rate_x2)) all_le10 = 0u;
            }
        }
        uint32_t m[6] = {
            h.padded_rows, h.padded_cols,
            (h.codebook & 0xFFu) | ((h.rate_x2 & 0xFFu) << 8) | ((h.flags & 0xFFFFu) << 16),
            h.n_experts, max_rx2, all_le10
        };
        memcpy(w->op_params, m, sizeof(m));
    };
    std::vector<float> out_cpu, out_gpu;
    for (int is_gpu = 0; is_gpu < 2; ++is_gpu) {
        ggml_backend_t bk = is_gpu ? gpu : cpu;
        ggml_init_params ip = { 128u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * wg  = ggml_new_tensor_3d(ctx, GGML_TYPE_EXL3, K, M, n_exp);
        ggml_tensor * wu  = ggml_new_tensor_3d(ctx, GGML_TYPE_EXL3, K, M, n_exp);
        fill_meta(wg, blob_g, hg);
        fill_meta(wu, blob_u, hu);
        const int n_ids = 4;
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, n_tok);
        ggml_tensor * mg  = ggml_mul_mat_id(ctx, wg, x, ids);
        ggml_tensor * mu  = ggml_mul_mat_id(ctx, wu, x, ids);
        ggml_tensor * dst = ggml_swiglu_split(ctx, mg, mu);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(wg, blob_g.data(), 0, blob_g.size());
        ggml_backend_tensor_set(wu, blob_u.data(), 0, blob_u.size());
        std::vector<float> hx(ggml_nelements(x));
        uint32_t rng = 0x98765432u;
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = ((float)(xorshift32(rng) & 2047u) / 1024.0f - 1.0f) * 0.5f;
        ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
        std::vector<int32_t> hi(ggml_nelements(ids));
        for (size_t i = 0; i < hi.size(); ++i) hi[i] = (int32_t) (xorshift32(rng) % n_exp);
        ggml_backend_tensor_set(ids, hi.data(), 0, hi.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_backend_graph_compute(bk, gf);
        std::vector<float> & out = is_gpu ? out_gpu : out_cpu;
        out.resize(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    int nans = 0;
    for (size_t i = 0; i < out_cpu.size(); ++i) {
        if (!std::isfinite(out_gpu[i]) || !std::isfinite(out_cpu[i])) { ++nans; continue; }
        double d = (double) out_gpu[i] - (double) out_cpu[i];
        err2 += d * d; ref2 += (double) out_cpu[i] * (double) out_cpu[i];
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
    }
    double rel_l2 = std::sqrt(err2 / (ref2 + 1e-12));
    bool pass = (nans == 0) && (rel_l2 <= rel_tol);
    printf("[%s] %-42s N=%-3d max_abs=%.3e rel_l2=%.3e nan=%d (ref=%.5f got=%.5f)\n",
        pass ? "PASS" : "FAIL", label, n_tok, max_abs, rel_l2, nans,
        out_cpu.empty() ? 0.0f : out_cpu[0], out_gpu.empty() ? 0.0f : out_gpu[0]);
    return pass;
}

static int audit_gguf_weights(const char * exl3_path, const char * ref_path) {
    struct gguf_init_params p1 = { true, nullptr };
    struct gguf_context * g1 = gguf_init_from_file(exl3_path, p1);
    struct gguf_context * g2 = gguf_init_from_file(ref_path, p1);
    if (!g1 || !g2) {
        fprintf(stderr, "Failed to open GGUF(s): %s / %s\n", exl3_path, ref_path);
        return 1;
    }
    std::ifstream f1(exl3_path, std::ios::binary);
    std::ifstream f2(ref_path, std::ios::binary);
    const size_t off1 = gguf_get_data_offset(g1);
    const size_t off2 = gguf_get_data_offset(g2);

    printf("Auditing EXL3 GGUF (%s) vs Ref GGUF (%s):\n", exl3_path, ref_path);
    int64_t n1 = gguf_get_n_tensors(g1);
    int bad = 0;
    for (int64_t i = 0; i < n1; ++i) {
        const char * name = gguf_get_tensor_name(g1, i);
        const ggml_type t1 = gguf_get_tensor_type(g1, i);
        std::string sname(name);
        if (sname.rfind("blk.0.", 0) != 0 && sname.rfind("blk.3.", 0) != 0 &&
            sname != "output.weight" && sname != "token_embd.weight" &&
            sname.rfind("output_hc_", 0) != 0) continue;
        int64_t j = gguf_find_tensor(g2, name);
        size_t ref_row_offset = 0;
        if (j < 0 && sname.find(".attn_qkv.weight") != std::string::npos) {
            std::string merged = sname.substr(0, sname.find(".attn_qkv.weight")) + ".attn_qkv_gate.weight";
            j = gguf_find_tensor(g2, merged.c_str());
        } else if (j < 0 && sname.find(".attn_gate.weight") != std::string::npos) {
            std::string merged = sname.substr(0, sname.find(".attn_gate.weight")) + ".attn_qkv_gate.weight";
            j = gguf_find_tensor(g2, merged.c_str());
            ref_row_offset = 8192;
        }
        if (j < 0) {
            printf("  [SKIP] %-32s (not in ref)\n", name);
            continue;
        }
        const ggml_type t2 = gguf_get_tensor_type(g2, j);
        const auto * traits1 = ggml_get_type_traits(t1);
        const auto * traits2 = ggml_get_type_traits(t2);
        const size_t o1 = off1 + gguf_get_tensor_offset(g1, i);
        const size_t o2 = off2 + gguf_get_tensor_offset(g2, j);
        if (t1 != GGML_TYPE_EXL3) {
            const size_t ne1 = gguf_get_tensor_size(g1, i);
            const size_t ne2 = gguf_get_tensor_size(g2, j);
            const int64_t n_el = (int64_t) (ne1 / ggml_type_size(t1)) * ggml_blck_size(t1);
            const int64_t n_cmp = std::min<int64_t>(n_el, 262144);
            const int64_t n_cmp_blk = (n_cmp / std::max<int64_t>(ggml_blck_size(t1), ggml_blck_size(t2))) * std::max<int64_t>(ggml_blck_size(t1), ggml_blck_size(t2));
            if (n_cmp_blk <= 0) continue;
            std::vector<uint8_t> r1(ggml_row_size(t1, n_cmp_blk)), r2(ggml_row_size(t2, n_cmp_blk));
            f1.seekg((std::streamoff) o1); f1.read(reinterpret_cast<char *>(r1.data()), (std::streamsize) r1.size());
            f2.seekg((std::streamoff) o2); f2.read(reinterpret_cast<char *>(r2.data()), (std::streamsize) r2.size());
            std::vector<float> v1(n_cmp_blk), v2(n_cmp_blk);
            if (t1 == GGML_TYPE_F32) memcpy(v1.data(), r1.data(), n_cmp_blk * 4); else traits1->to_float(r1.data(), v1.data(), n_cmp_blk);
            if (t2 == GGML_TYPE_F32) memcpy(v2.data(), r2.data(), n_cmp_blk * 4); else traits2->to_float(r2.data(), v2.data(), n_cmp_blk);
            double dot = 0, n1_2 = 0, n2_2 = 0, diff2 = 0;
            for (int64_t k = 0; k < n_cmp_blk; ++k) {
                double a = v1[k], b = v2[k];
                dot += a * b; n1_2 += a * a; n2_2 += b * b; diff2 += (a - b) * (a - b);
            }
            double cos_sim = dot / (std::sqrt(n1_2 * n2_2) + 1e-12);
            double rel_l2  = std::sqrt(diff2 / (n2_2 + 1e-12));
            bool ok_t = cos_sim > 0.95;
            if (!ok_t) ++bad;
            printf("  [%s] %-32s %-6s vs %-6s (n=%lld) cos=%.5f rel_l2=%.4f norm_ratio=%.4f\n",
                ok_t ? " OK " : "BAD!", name, ggml_type_name(t1), ggml_type_name(t2), (long long) n_cmp_blk,
                cos_sim, rel_l2, std::sqrt(n1_2 / (n2_2 + 1e-12)));
            (void) ne2;
            continue;
        }
        const size_t sz1 = gguf_get_tensor_size(g1, i);
        std::vector<uint8_t> b1(sz1);
        f1.seekg((std::streamoff) o1);
        f1.read(reinterpret_cast<char *>(b1.data()), (std::streamsize) sz1);
        ggml_exl3_header hdr;
        if (!ggml_exl3_parse_header(b1.data(), b1.size(), &hdr)) {
            printf("  [FAIL] %-32s parse_header failed\n", name);
            ++bad;
            continue;
        }
        const uint32_t rows_cmp = (sname.find(".attn_qkv.weight") != std::string::npos || sname.find(".attn_gate.weight") != std::string::npos)
            ? hdr.rows : std::min<uint32_t>(hdr.rows, 256u);
        const uint32_t n_exp_cmp = std::min<uint32_t>(hdr.n_experts, 4u);
        const size_t row_bytes2 = ggml_row_size(t2, hdr.cols);
        const size_t exp_bytes2 = row_bytes2 * hdr.rows;
        const size_t o2_ex = o2 + ref_row_offset * row_bytes2;

        std::vector<float> w1((size_t) hdr.rows * hdr.cols);
        std::vector<float> w2((size_t) rows_cmp * hdr.cols);
        std::vector<uint8_t> raw2(row_bytes2 * rows_cmp);
        double dot = 0.0, n1_2 = 0.0, n2_2 = 0.0, diff2 = 0.0;
        for (uint32_t e = 0; e < n_exp_cmp; ++e) {
            ggml_exl3_dequant_f32(b1.data(), b1.size(), e, w1.data(), hdr.rows, true);
            f2.seekg((std::streamoff) (o2_ex + (size_t) e * exp_bytes2));
            f2.read(reinterpret_cast<char *>(raw2.data()), (std::streamsize) raw2.size());
            if (traits2->to_float) {
                for (uint32_t r = 0; r < rows_cmp; ++r) {
                    traits2->to_float(raw2.data() + r * row_bytes2, w2.data() + (size_t) r * hdr.cols, hdr.cols);
                }
            }
            for (size_t k = 0; k < (size_t) rows_cmp * hdr.cols; ++k) {
                double a = w1[k], b = w2[k];
                dot += a * b; n1_2 += a * a; n2_2 += b * b; diff2 += (a - b) * (a - b);
            }
        }
        double cos_sim = dot / (std::sqrt(n1_2 * n2_2) + 1e-12);
        double rel_l2  = std::sqrt(diff2 / (n2_2 + 1e-12));
        bool ok_t = cos_sim > 0.90;
        if (!ok_t) ++bad;
        printf("  [%s] %-32s [%ux%ux%u] ref=%-6s cos=%.5f rel_l2=%.4f norm_ratio=%.4f\n",
            ok_t ? " OK " : "BAD!", name, hdr.cols, hdr.rows, hdr.n_experts, ggml_type_name(t2),
            cos_sim, rel_l2, std::sqrt(n1_2 / (n2_2 + 1e-12)));
    }
    gguf_free(g1);
    gguf_free(g2);
    return bad == 0 ? 0 : 1;
}

int main(int argc, char ** argv) {
    if (argc == 4 && strcmp(argv[1], "--audit-gguf") == 0) {
        return audit_gguf_weights(argv[2], argv[3]);
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t gpu = ggml_backend_vk_init(0);
    if (!cpu || !gpu) {
        fprintf(stderr, "Failed to init CPU/Vulkan backends\n");
        return 1;
    }
    printf("Testing GGML_TYPE_EXL3 (203): CPU vs Vulkan0\n");

    bool ok = true;
    const uint32_t f_tc   = GGML_EXL3_FLAG_HAS_SUH | GGML_EXL3_FLAG_HAS_SVH;
    const uint32_t f_wmma = f_tc | GGML_EXL3_FLAG_TILE_WMMA;

    // 1. EXL3-KFC (MUL1 + TILE_TC): integer 3, 4, 6, 8 bpw + half-bit 2.5 (5) & 3.5 (7) bpw!
    for (uint32_t rx2 : {5u, 6u, 7u, 8u, 12u, 16u}) {
        auto blob = build_exl3_blob(512, 512, 1, GGML_EXL3_CB_MUL1, f_tc, {rx2}, 100u + rx2);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "EXL3-KFC MUL1 %.1fbpw [512x512]", 0.5 * rx2);
        for (int n : {1, 5, 8, 14, 16, 64, 128}) {
            ok &= run_case(cpu, gpu, lbl, blob, 512, 512, 1, 0, n, 1, 1.2e-2f);
        }
    }

    // 2. EXL3-INT8 (MUL24_INT8 + TILE_WMMA): 3.0, 3.5, 4.0, 6.0 bpw (zero-LUT 4-weights/DP4A!)
    for (uint32_t rx2 : {6u, 7u, 8u, 12u}) {
        auto blob = build_exl3_blob(512, 512, 1, GGML_EXL3_CB_MUL24_INT8, f_wmma, {rx2}, 200u + rx2);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "EXL3-INT8 MUL24 %.1fbpw [512x512]", 0.5 * rx2);
        for (int n : {1, 5, 8, 14, 16, 64, 128}) {
            ok &= run_case(cpu, gpu, lbl, blob, 512, 512, 1, 0, n, 1, 1.2e-2f);
        }
    }

    // 3. Portable FP32 codebooks (MCG & 3INST)
    {
        auto b_mcg = build_exl3_blob(256, 512, 1, GGML_EXL3_CB_MCG, f_tc, {8u}, 301u);
        auto b_3in = build_exl3_blob(256, 512, 1, GGML_EXL3_CB_3INST, f_tc, {6u}, 302u);
        for (int n : {1, 8, 64}) {
            const float tol = (n >= 24) ? 5e-3f : 2e-3f; // N>=24 uses FP16 dequant + WMMA
            ok &= run_case(cpu, gpu, "EXL3 MCG 4.0bpw [256x512]",   b_mcg, 256, 512, 1, 0, n, 1, tol);
            ok &= run_case(cpu, gpu, "EXL3 3INST 3.0bpw [256x512]", b_3in, 256, 512, 1, 0, n, 1, tol);
        }
    }

    // 4. Prefix view_2d + non-128-multiple M (e.g. Muse-Glimmer lm_head 202048 padded to 202112!)
    {
        auto b_head = build_exl3_blob(512, 512, 1, GGML_EXL3_CB_MUL1, f_tc, {12u}, 401u);
        for (int n : {1, 8}) {
            ok &= run_case(cpu, gpu, "EXL3-KFC view_2d [0..256)", b_head, 512, 512, 1, 1, n, 1, 1.2e-2f);
        }
        auto b_unaligned = build_exl3_blob(448, 512, 1, GGML_EXL3_CB_MUL1, f_tc, {12u}, 402u);
        for (int n : {1, 8, 64}) {
            ok &= run_case(cpu, gpu, "EXL3-KFC unaligned M=448 (pad 512)", b_unaligned, 448, 512, 1, 0, n, 1, 1.2e-2f);
        }
    }

    // 4b. Dense WY=4 FUSED_HAD_IN (M=2048, n_blocks=16) & huge-M non-fused specialized (M=8704, n_blocks=68)
    {
        auto b_kfc_w4 = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_MUL1,       f_tc,   {7u}, 411u);
        auto b_i8_w4  = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_MUL24_INT8, f_wmma, {6u}, 412u);
        auto b_kfc_lg = build_exl3_blob(8704, 512, 1, GGML_EXL3_CB_MUL1,       f_tc,   {7u}, 413u);
        auto b_i8_lg  = build_exl3_blob(8704, 512, 1, GGML_EXL3_CB_MUL24_INT8, f_wmma, {6u}, 414u);
        for (int n : {1, 8, 14, 16}) {
            ok &= run_case(cpu, gpu, "EXL3-KFC WY=4 FUSED_IN [2048x512]",  b_kfc_w4, 2048, 512, 1, 0, n, 1, 1.2e-2f);
            ok &= run_case(cpu, gpu, "EXL3-INT8 WY=4 FUSED_IN [2048x512]", b_i8_w4,  2048, 512, 1, 0, n, 1, 1.2e-2f);
            ok &= run_case(cpu, gpu, "EXL3-KFC large-M spec [8704x512]",   b_kfc_lg, 8704, 512, 1, 0, n, 1, 1.2e-2f);
            ok &= run_case(cpu, gpu, "EXL3-INT8 large-M spec [8704x512]",  b_i8_lg,  8704, 512, 1, 0, n, 1, 1.2e-2f);
        }
        // split_k small-M (Qwen4 m=512, k=2048) & wave-tail (Muse m=6656, k=2048) at N=7 & N=14!
        auto b_kfc_sk = build_exl3_blob(512, 2048, 1, GGML_EXL3_CB_MUL1, f_tc, {7u}, 415u);
        auto b_kfc_wt = build_exl3_blob(6656, 2048, 1, GGML_EXL3_CB_MUL1, f_tc, {7u}, 416u);
        for (int n : {1, 7, 14}) {
            ok &= run_case(cpu, gpu, "EXL3-KFC split_k small-M [512x2048]", b_kfc_sk, 512, 2048, 1, 0, n, 1, 1.2e-2f);
            ok &= run_case(cpu, gpu, "EXL3-KFC split_k tail [6656x2048]",   b_kfc_wt, 6656, 2048, 1, 0, n, 1, 1.2e-2f);
        }
    }

    // 5. MoE MUL_MAT_ID with PER-EXPERT MIXED-K (EXL3-KFC Qwen4-35B style: 2.0/2.5/3.0/3.5/4.0/5.0 bpw!)
    {
        std::vector<uint32_t> mixed     = {4u, 5u, 6u, 7u, 8u, 10u, 5u, 7u};
        std::vector<uint32_t> mixed2    = {5u, 4u, 7u, 6u, 10u, 8u, 7u, 5u};
        std::vector<uint32_t> mixed_le8 = {4u, 5u, 6u, 7u, 8u, 6u, 5u, 7u};
        auto b_moe_kfc   = build_exl3_blob(256, 512, 8, GGML_EXL3_CB_MUL1,       f_tc   | GGML_EXL3_FLAG_PER_EXPERT_META, mixed,     501u);
        auto b_moe_i8    = build_exl3_blob(256, 512, 8, GGML_EXL3_CB_MUL24_INT8, f_wmma | GGML_EXL3_FLAG_PER_EXPERT_META, mixed,     502u);
        auto b_moe_kfc8  = build_exl3_blob(256, 512, 8, GGML_EXL3_CB_MUL1,       f_tc   | GGML_EXL3_FLAG_PER_EXPERT_META, mixed_le8, 507u);
        auto b_moe_kfc2  = build_exl3_blob(512, 1024, 8, GGML_EXL3_CB_MUL1,       f_tc   | GGML_EXL3_FLAG_PER_EXPERT_META, mixed,     503u);
        auto b_moe_kfc3  = build_exl3_blob(512, 1024, 8, GGML_EXL3_CB_MUL1,       f_tc   | GGML_EXL3_FLAG_PER_EXPERT_META, mixed2,    504u);
        auto b_moe_i8_2  = build_exl3_blob(512, 1024, 8, GGML_EXL3_CB_MUL24_INT8, f_wmma | GGML_EXL3_FLAG_PER_EXPERT_META, mixed,     505u);
        auto b_moe_i8_3  = build_exl3_blob(512, 1024, 8, GGML_EXL3_CB_MUL24_INT8, f_wmma | GGML_EXL3_FLAG_PER_EXPERT_META, mixed2,    506u);
        for (int n : {1, 2, 5, 7, 8, 16, 32, 64}) {
            ok &= run_case(cpu, gpu, "MoE EXL3-KFC mixed-K (s1=1)",  b_moe_kfc, 256, 512, 8, 2, n, 1, 1.2e-2f);
            ok &= run_case(cpu, gpu, "MoE EXL3-KFC mixed-K (s1=4)",  b_moe_kfc, 256, 512, 8, 2, n, 4, 1.2e-2f);
            ok &= run_case(cpu, gpu, "MoE EXL3-INT8 mixed-K (s1=1)", b_moe_i8,  256, 512, 8, 2, n, 1, 1.2e-2f);
            ok &= run_case(cpu, gpu, "MoE EXL3-INT8 mixed-K (s1=4)", b_moe_i8,  256, 512, 8, 2, n, 4, 1.2e-2f);
        }
        for (int n : {32, 64}) {
            ok &= run_case(cpu, gpu, "MoE EXL3-KFC le8 CM1 (s1=1)",  b_moe_kfc8, 256, 512, 8, 2, n, 1, 1.2e-2f);
            ok &= run_case(cpu, gpu, "MoE EXL3-KFC le8 CM1 (s1=4)",  b_moe_kfc8, 256, 512, 8, 2, n, 4, 1.2e-2f);
        }
        for (int n : {1, 2, 7, 16, 32, 64}) {
            ok &= run_moe_gu_case(cpu, gpu, "MoE EXL3-KFC FUSED GATE+UP+SwiGLU",  b_moe_kfc2, b_moe_kfc3, 512, 1024, 8, n, 2.0e-2f);
            ok &= run_moe_gu_case(cpu, gpu, "MoE EXL3-INT8 FUSED GATE+UP+SwiGLU", b_moe_i8_2, b_moe_i8_3, 512, 1024, 8, n, 2.0e-2f);
        }
    }

    // 5b. Native Vulkan GGML_OP_GET_ROWS for EXL3 (fixes Qwen3.8 EXL3 + DSpine-b16!)
    {
        auto b_gr_kfc = build_exl3_blob(448, 512, 1, GGML_EXL3_CB_MUL1,       f_tc,   {7u}, 551u);
        auto b_gr_i8  = build_exl3_blob(512, 512, 1, GGML_EXL3_CB_MUL24_INT8, f_wmma, {6u}, 552u);
        for (int r : {1, 16}) {
            ok &= run_get_rows_case(cpu, gpu, "GET_ROWS EXL3-KFC [448x512]",  b_gr_kfc, 448, 512, r, 2.0e-3f);
            ok &= run_get_rows_case(cpu, gpu, "GET_ROWS EXL3-INT8 [512x512]", b_gr_i8,  512, 512, r, 2.0e-3f);
        }
    }

    // 6. Qwen4-35B exact MoE scale stress + repeat determinism check (256 experts, n_ids=8, N=512!)
    {
        std::vector<uint32_t> q4_mix = {4u, 4u, 4u, 5u, 5u, 6u, 7u, 8u, 10u};
        auto b_q4 = build_exl3_blob(512, 2048, 256, GGML_EXL3_CB_MUL1, f_tc | GGML_EXL3_FLAG_PER_EXPERT_META, q4_mix, 601u);
        ggml_exl3_header hdr;
        ggml_exl3_parse_header(b_q4.data(), b_q4.size(), &hdr);
        std::vector<float> r1, r2;
        for (int run = 0; run < 2; ++run) {
            ggml_init_params ip = { 128u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_EXL3, 2048, 512, 256);
            w->nb[0] = 1; w->nb[1] = 1; w->nb[2] = b_q4.size(); w->nb[3] = b_q4.size();
            uint32_t meta_u32[4] = { hdr.padded_rows, hdr.padded_cols,
                (hdr.codebook & 0xFFu) | ((hdr.rate_x2 & 0xFFu) << 8) | ((hdr.flags & 0xFFFFu) << 16), hdr.n_experts };
            memcpy(w->op_params, meta_u32, sizeof(meta_u32));
            ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2048, 1, 512);
            ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 512);
            ggml_tensor * dst = ggml_mul_mat_id(ctx, w, x, ids);
            ggml_tensor * dst2 = ggml_mul_mat_id(ctx, w, x, ids);
            auto b_dn = build_exl3_blob(2048, 512, 256, GGML_EXL3_CB_MUL1, f_tc | GGML_EXL3_FLAG_PER_EXPERT_META, q4_mix, 602u);
            ggml_exl3_header hdr_dn; ggml_exl3_parse_header(b_dn.data(), b_dn.size(), &hdr_dn);
            ggml_tensor * w_dn = ggml_new_tensor_3d(ctx, GGML_TYPE_EXL3, 512, 2048, 256);
            w_dn->nb[0] = 1; w_dn->nb[1] = 1; w_dn->nb[2] = b_dn.size(); w_dn->nb[3] = b_dn.size();
            uint32_t meta_dn[4] = { hdr_dn.padded_rows, hdr_dn.padded_cols,
                (hdr_dn.codebook & 0xFFu) | ((hdr_dn.rate_x2 & 0xFFu) << 8) | ((hdr_dn.flags & 0xFFFFu) << 16), hdr_dn.n_experts };
            memcpy(w_dn->op_params, meta_dn, sizeof(meta_dn));
            ggml_tensor * dst3 = ggml_mul_mat_id(ctx, w_dn, dst2, ids);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            ggml_backend_tensor_set(w, b_q4.data(), 0, b_q4.size());
            ggml_backend_tensor_set(w_dn, b_dn.data(), 0, b_dn.size());
            std::vector<float> hx(ggml_nelements(x));
            uint32_t rng = 0xCAFEBABEu;
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = ((float)(xorshift32(rng) & 2047u) / 1024.0f - 1.0f) * 0.5f;
            ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
            std::vector<int32_t> hi(ggml_nelements(ids));
            // Skewed realistic Qwen4 routing: hot experts (b_cnt up to ~90) + cold experts (b_cnt == 0)!
            uint32_t irng = 0xDEADBEEFu;
            for (int t = 0; t < 512; ++t) {
                for (int s = 0; s < 8; ++s) {
                    uint32_t u = xorshift32(irng);
                    hi[t * 8 + s] = (int32_t) ((u & 3u) == 0u ? (s * 2 + (u >> 8) % 16u) : ((u >> 4) % 200u));
                }
            }
            ggml_backend_tensor_set(ids, hi.data(), 0, hi.size() * sizeof(int32_t));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, dst);
            ggml_build_forward_expand(gf, dst3);
            ggml_backend_graph_compute(gpu, gf);
            auto & out = (run == 0) ? r1 : r2;
            out.resize(ggml_nelements(dst3));
            ggml_backend_tensor_get(dst3, out.data(), 0, out.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        double max_d = 0.0;
        size_t diff_cnt = 0;
        for (size_t i = 0; i < r1.size(); ++i) {
            double d = std::fabs((double) r1[i] - (double) r2[i]);
            if (d > max_d) max_d = d;
            if (d > 0.0) ++diff_cnt;
        }
        bool det_ok = (max_d == 0.0);
        ok &= det_ok;
        printf("[%s] Qwen4 MoE 256-exp N=512 determinism       max_abs=%.3e diffs=%zu/%zu\n",
            det_ok ? "PASS" : "FAIL", max_d, diff_cnt, r1.size());
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    printf("\nOVERALL: %s\n", ok ? "ALL PASS" : "FAILURES DETECTED");
    return ok ? 0 : 1;
}
