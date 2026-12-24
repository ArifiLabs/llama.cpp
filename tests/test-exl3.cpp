// Permanent CPU <-> Vulkan parity test for clean-room MITNC-1.0 GGML_TYPE_EXL3 (203).
// Covers EXL3-KFC (MUL1 + TILE_TC + half-bit 2.5/3.5 + 6/8bpw), EXL3-INT8 (MUL24_INT8 + TILE_WMMA),
// MCG/3INST FP32 fallback, view_2d prefix views, WMMA prefill (N=64), and per-expert mixed-K MoE MUL_MAT_ID!

#include "ggml.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-exl3.h"
#include "gguf.h"

#include <chrono>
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
    const bool has_rscale = (flags & GGML_EXL3_FLAG_FITQ_ROW_SCALES) != 0u;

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
    if ((flags & GGML_EXL3_FLAG_HAS_SVH) || has_rscale) {
        svh_off = cur;
        if (flags & GGML_EXL3_FLAG_HAS_SVH) {
            cur = align16(cur + (uint64_t) n_experts * pad_rows * sizeof(ggml_fp16_t));
        }
        if (has_rscale) {
            cur = align16(cur + (uint64_t) n_experts * pad_rows * sizeof(float));
        }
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
    if (flags & GGML_EXL3_FLAG_HAS_SVH) {
        ggml_fp16_t * p = reinterpret_cast<ggml_fp16_t *>(blob.data() + svh_off);
        for (uint64_t i = 0; i < (uint64_t) n_experts * pad_rows; ++i) {
            float sc = has_rscale
                ? ((xorshift32(rng) & 1u) ? 1.0f : -1.0f)
                : ((0.02f + 0.08f * ((float)(xorshift32(rng) & 1023u) / 1023.0f)) * ((xorshift32(rng) & 1u) ? -1.0f : 1.0f));
            p[i] = ggml_fp32_to_fp16(sc);
        }
    }
    if (has_rscale) {
        const uint64_t rsc_off = svh_off + ((flags & GGML_EXL3_FLAG_HAS_SVH)
            ? (uint64_t) n_experts * pad_rows * sizeof(ggml_fp16_t) : 0ull);
        float * rp = reinterpret_cast<float *>(blob.data() + rsc_off);
        for (uint64_t e = 0; e < n_experts; ++e) {
            const uint32_t rx2 = exp_rates_x2[e % exp_rates_x2.size()];
            float unit = 0.03677842f;
            if (codebook == GGML_EXL3_CB_FITQ2) {
                static const float k_f2_unit[13] = {
                    0.0f,
                    0.75292885f, 0.20955482f, 0.15032513f, 0.12524486f,
                    0.13025466f, 0.14904827f, 0.14546478f, 0.12019884f,
                    0.12347700f, 0.03301749f, 0.03854005f, 0.03549775f,
                };
                unit = (rx2 <= 12u) ? k_f2_unit[rx2] : 0.03549775f;
            } else {
                unit = (rx2 == 4u) ? 0.01878815f : (rx2 == 5u) ? 0.02053940f : (rx2 == 6u) ? 0.02089974f
                     : (rx2 == 7u) ? 0.14546478f : (rx2 == 8u) ? 0.12019884f : (rx2 == 10u) ? 0.03301749f : 0.03677842f;
            }
            for (uint64_t r = 0; r < pad_rows; ++r) {
                const float srow = (r < M) ? (0.25f + 0.75f * ((float)(xorshift32(rng) & 1023u) / 1023.0f)) : 0.0f;
                rp[e * pad_rows + r] = unit * srow;
            }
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

static void fill_exl3_meta(ggml_tensor * w, const std::vector<uint8_t> & b, const ggml_exl3_header & h) {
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
    uint64_t suh_hash = 0ull;
    uint32_t suh_unif = 1u;
    if ((h.flags & GGML_EXL3_FLAG_HAS_SUH) != 0u) {
        const size_t row_bytes = (size_t) h.padded_cols * sizeof(ggml_fp16_t);
        const size_t suh_bytes = (size_t) h.n_experts * row_bytes;
        if (suh_bytes > 0 && h.suh_off + suh_bytes <= b.size()) {
            uint64_t h64 = 14695981039346656037ull;
            for (size_t bi = 0; bi < suh_bytes; ++bi) {
                h64 ^= (uint64_t) b[h.suh_off + bi];
                h64 *= 1099511628211ull;
            }
            suh_hash = h64 | 1ull;
            for (uint32_t ei = 1; ei < h.n_experts; ++ei) {
                if (memcmp(b.data() + h.suh_off + (size_t) ei * row_bytes, b.data() + h.suh_off, row_bytes) != 0) {
                    suh_unif = 0u;
                    break;
                }
            }
        } else {
            suh_unif = 0u;
        }
    }
    uint32_t m[9] = {
        h.padded_rows, h.padded_cols,
        (h.codebook & 0xFFu) | ((h.rate_x2 & 0xFFu) << 8) | ((h.flags & 0xFFFFu) << 16),
        h.n_experts, max_rx2, all_le10,
        (uint32_t) (suh_hash & 0xFFFFFFFFull), (uint32_t) (suh_hash >> 32), suh_unif
    };
    memcpy(w->op_params, m, sizeof(m));
}

static bool run_dense_gu_case(
    ggml_backend_t cpu, ggml_backend_t gpu,
    const char * label,
    const std::vector<uint8_t> & blob_g,
    const std::vector<uint8_t> & blob_u,
    uint32_t M, uint32_t K, int n_tok, float rel_tol) {
    ggml_exl3_header hg, hu;
    if (!ggml_exl3_parse_header(blob_g.data(), blob_g.size(), &hg) ||
        !ggml_exl3_parse_header(blob_u.data(), blob_u.size(), &hu)) {
        printf("[FAIL] %s: parse_header failed\n", label);
        return false;
    }
    auto fill_meta = fill_exl3_meta;
    std::vector<float> out_cpu, out_gpu;
    for (int is_gpu = 0; is_gpu < 2; ++is_gpu) {
        ggml_backend_t bk = is_gpu ? gpu : cpu;
        ggml_init_params ip = { 128u * 1024u * 1024u, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * wg  = ggml_new_tensor_2d(ctx, GGML_TYPE_EXL3, K, M);
        ggml_tensor * wu  = ggml_new_tensor_2d(ctx, GGML_TYPE_EXL3, K, M);
        fill_meta(wg, blob_g, hg);
        fill_meta(wu, blob_u, hu);
        ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_tok);
        ggml_tensor * mg  = ggml_mul_mat(ctx, wg, x);
        ggml_tensor * mu  = ggml_mul_mat(ctx, wu, x);
        ggml_tensor * dst = ggml_swiglu_split(ctx, mg, mu);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(wg, blob_g.data(), 0, blob_g.size());
        ggml_backend_tensor_set(wu, blob_u.data(), 0, blob_u.size());
        std::vector<float> hx(ggml_nelements(x));
        uint32_t rng = 0x51A7F00Du;
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = ((float)(xorshift32(rng) & 2047u) / 1024.0f - 1.0f) * 0.5f;
        ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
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
        if (!std::isfinite(out_gpu[i])) { ++nans; continue; }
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
    auto fill_meta = fill_exl3_meta;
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

static int audit_gguf_weights(const char * exl3_path, const char * ref_path, bool all_layers = false) {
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
        if (!all_layers && sname.rfind("blk.0.", 0) != 0 && sname.rfind("blk.3.", 0) != 0 &&
            sname.rfind("blk.37.", 0) != 0 &&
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
        const uint32_t rows_cmp = (all_layers ? std::min<uint32_t>(hdr.rows, 128u)
            : ((sname.find(".attn_qkv.weight") != std::string::npos || sname.find(".attn_gate.weight") != std::string::npos)
                ? hdr.rows : std::min<uint32_t>(hdr.rows, 256u)));
        const uint32_t n_exp_cmp = std::min<uint32_t>(hdr.n_experts, 4u);
        std::vector<uint32_t> cmp_eids;
        if (all_layers && hdr.n_experts >= 65u) {
            cmp_eids = {0u, 6u};
        } else if (hdr.n_experts >= 65u) {
            cmp_eids = {0u, 6u, 8u, 10u, 64u};
        } else {
            for (uint32_t e = 0; e < n_exp_cmp; ++e) cmp_eids.push_back(e);
        }
        const size_t row_bytes2 = ggml_row_size(t2, hdr.cols);
        const size_t exp_bytes2 = row_bytes2 * hdr.rows;
        const size_t o2_ex = o2 + ref_row_offset * row_bytes2;

        std::vector<float> w1((size_t) hdr.rows * hdr.cols);
        std::vector<float> w2((size_t) rows_cmp * hdr.cols);
        std::vector<uint8_t> raw2(row_bytes2 * rows_cmp);
        double dot = 0.0, n1_2 = 0.0, n2_2 = 0.0, diff2 = 0.0;
        for (uint32_t e : cmp_eids) {
            ggml_exl3_dequant_f32(b1.data(), b1.size(), e, w1.data(), hdr.rows, true);
            f2.seekg((std::streamoff) (o2_ex + (size_t) e * exp_bytes2));
            f2.read(reinterpret_cast<char *>(raw2.data()), (std::streamsize) raw2.size());
            if (traits2->to_float) {
                for (uint32_t r = 0; r < rows_cmp; ++r) {
                    traits2->to_float(raw2.data() + r * row_bytes2, w2.data() + (size_t) r * hdr.cols, hdr.cols);
                }
            }
            double edot = 0.0, en1 = 0.0, en2 = 0.0;
            for (size_t k = 0; k < (size_t) rows_cmp * hdr.cols; ++k) {
                double a = w1[k], b = w2[k];
                dot += a * b; n1_2 += a * a; n2_2 += b * b; diff2 += (a - b) * (a - b);
                edot += a * b; en1 += a * a; en2 += b * b;
            }
            if (hdr.n_experts >= 65u) {
                uint32_t erx2 = hdr.rate_x2;
                if ((hdr.flags & GGML_EXL3_FLAG_PER_EXPERT_META) != 0u) {
                    const auto * em = reinterpret_cast<const ggml_exl3_expert_meta *>(b1.data() + hdr.meta_off);
                    erx2 = em[e].rate_x2;
                }
                double ecos = edot / (std::sqrt(en1 * en2) + 1e-12);
                if (ecos < 0.90) {
                    printf("    [EXP-BAD!] %s e=%u (rx2=%u) cos=%.5f nr=%.4f\n", name, e, erx2, ecos, std::sqrt(en1 / (en2 + 1e-12)));
                } else {
                    printf("    [exp] %-30s e=%-3u rx2=%-2u cos=%.5f nr=%.4f\n", name, e, erx2, ecos, std::sqrt(en1 / (en2 + 1e-12)));
                }
            }
        }
        double cos_sim = dot / (std::sqrt(n1_2 * n2_2) + 1e-12);
        double rel_l2  = std::sqrt(diff2 / (n2_2 + 1e-12));
        bool ok_t = cos_sim > 0.90;
        if (!ok_t) ++bad;
        if (!ok_t || !all_layers) {
            printf("  [%s] %-32s [%ux%ux%u] ref=%-6s cos=%.5f rel_l2=%.4f norm_ratio=%.4f\n",
                ok_t ? " OK " : "BAD!", name, hdr.cols, hdr.rows, hdr.n_experts, ggml_type_name(t2),
                cos_sim, rel_l2, std::sqrt(n1_2 / (n2_2 + 1e-12)));
        }
    }
    if (all_layers) {
        printf("ALL-LAYERS AUDIT COMPLETE: %d bad tensors out of %lld checked\n", bad, (long long) n1);
    }
    gguf_free(g1);
    gguf_free(g2);
    return bad == 0 ? 0 : 1;
}

// Official Morrowmake/fitq v1.0 §6.8 bit-exact conformance suite (all 19 test vectors + pad-bit rejection)
static bool run_fitq_spec_vectors() {
    struct FitqVec {
        const char * name;
        uint32_t rate_x2;
        uint32_t n_vals;
        uint32_t unit_u32;   // 0 if short ring (no w[0:8])
        uint16_t srow_f16;
        uint32_t expected_sum;
        uint32_t expected_check;
        std::vector<uint32_t> words; // empty => generate from xorshift32(0x12345678)
        uint32_t pad_mask_word_idx;  // for non-zero pad bit rejection (UINT32_MAX if none)
        uint32_t pad_mask_clear;     // mask applied to generated word
        uint32_t exp_w8[8];
    };

    auto gen_xorshift = [](size_t n) {
        std::vector<uint32_t> w(n);
        uint32_t x = 0x12345678u;
        for (size_t i = 0; i < n; ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            w[i] = x;
        }
        return w;
    };

    const std::vector<FitqVec> vecs = {
        { "t2 (256)",         4u, 256u, 0x3C99E99Bu, 0x3555u, 32953u, 0x0043D88Eu, {}, UINT32_MAX, 0u,
          { 0xBF2DADD8u, 0x3E824B99u, 0xBD6FEDC0u, 0x3E045C8Cu, 0xBF240FD8u, 0x3F014321u, 0xBDEB5EDDu, 0xBE87C7B6u } },
        { "t2p5 (256)",       5u, 256u, 0x3CA84241u, 0x3555u, 31815u, 0x003F11F1u, {}, UINT32_MAX, 0u,
          { 0x3E17B545u, 0xBE8D6D5Du, 0xBD9F2EBEu, 0xBE0EAC46u, 0xBE7ED16Fu, 0xBE9EF32Bu, 0x3F22568Au, 0x3E876E60u } },
        { "t2p5 ring 160",    5u, 160u, 0u, 0u, 20388u, 0x00199276u,
          { 0xF41BFF65u, 0xF514495Eu, 0xFBC95F61u, 0xD487F913u, 0x5F1414E1u, 0x6C831E85u, 0xE5249CACu, 0xA095D974u,
            0x6CD1C189u, 0xC8F9B4D9u, 0x323F96E8u, 0xDCBC25B9u, 0x596E0000u }, 12u, 0u, {} },
        { "t2p5 ring 32",     5u,  32u, 0u, 0u,  3584u, 0x0000DE96u, {}, 2u, 0xFFFF0000u, {} },
        { "t3 (256)",         6u, 256u, 0x3CAB35F1u, 0x3555u, 33981u, 0x0040FF36u, {}, UINT32_MAX, 0u,
          { 0x3F5553CDu, 0x3EA2C4EEu, 0x3F38CC96u, 0x3E21806Du, 0xBC8664F3u, 0x3DC2A06Bu, 0x3E1A5E9Fu, 0xBE1F70A7u } },
        { "t3 ring 160",      6u, 160u, 0u, 0u, 20040u, 0x0018BCCDu,
          { 0xECDB3505u, 0xC501D738u, 0x0333B1ABu, 0xD5DB8E28u, 0x27C558C7u, 0x17622B89u, 0x10777280u, 0x3AC6BFF3u,
            0x4A2D848Fu, 0xAD3F23F1u, 0x6165CD71u, 0xC1BBA394u, 0x0CE65770u, 0x070EBAF4u, 0xDA5A095Cu }, UINT32_MAX, 0u, {} },
        { "t3 ring 32",       6u,  32u, 0u, 0u,  4353u, 0x00011CC9u, {}, UINT32_MAX, 0u, {} },
        { "t3p5 (256)",       7u, 256u, 0x3E14F4B8u, 0x3555u,  5395u, 0x000A6906u, {}, UINT32_MAX, 0u,
          { 0xBF3A2642u, 0xBEADBD4Fu, 0x3E14EB69u, 0x00000000u, 0xBEC68F36u, 0xBEC68F36u, 0x3F5F611Du, 0x3EF83304u } },
        { "t3p5 ring 160",    7u, 160u, 0u, 0u,  3394u, 0x00042672u, {}, 7u, 0xFFFF0000u, {} },
        { "t3p5 ring 32",     7u,  32u, 0u, 0u,   633u, 0x00002C29u, {}, 1u, 0xFFFF0000u, {} },
        { "t4 (256)",         8u, 256u, 0x3DF62ACFu, 0x3555u,  7444u, 0x000E8E63u, {}, UINT32_MAX, 0u,
          { 0x3E0F8FFFu, 0x3DCD16DAu, 0xBEAE536Du, 0x3E99D124u, 0xBF002E49u, 0x3DCD16DAu, 0x3F2932DAu, 0x3F14B092u } },
        { "t4 ring 160",      8u, 160u, 0u, 0u,  4656u, 0x0005B47Du, {}, UINT32_MAX, 0u, {} },
        { "t4 ring 32",       8u,  32u, 0u, 0u,   879u, 0x000039F6u, {}, UINT32_MAX, 0u, {} },
        { "t5 (256)",        10u, 256u, 0x3D073D59u, 0x3555u, 29464u, 0x00395CEAu, {}, UINT32_MAX, 0u,
          { 0xBD4ACF58u, 0x3E5BB5F4u, 0xBD92794Eu, 0x3F089D72u, 0xBECDA073u, 0xBD92794Eu, 0x3E8A05FFu, 0x3E39E8BBu } },
        { "t5 ring 160",     10u, 160u, 0u, 0u, 18894u, 0x00173B1Bu, {}, UINT32_MAX, 0u, {} },
        { "t5 ring 32",      10u,  32u, 0u, 0u,  3459u, 0x0000DCD3u, {}, UINT32_MAX, 0u, {} },
        { "t6 (256)",        12u, 256u, 0x3D16A4F8u, 0x3555u, 29236u, 0x0038D490u, {}, UINT32_MAX, 0u,
          { 0xBE03C81Cu, 0xBCFB0341u, 0x3D2FB57Bu, 0x3F2B009Eu, 0xBE86EB59u, 0x3DBC4270u, 0x3F087CF8u, 0x3F1509EFu } },
        { "t6 ring 160",     12u, 160u, 0u, 0u, 18658u, 0x0016F249u, {}, UINT32_MAX, 0u, {} },
        { "t6 ring 32",      12u,  32u, 0u, 0u,  3540u, 0x0000E2CDu, {}, UINT32_MAX, 0u, {} },
    };

    bool ok = true;
    int passed = 0;
    for (const auto & v : vecs) {
        const size_t n_words = (v.n_vals * v.rate_x2 + 63u) / 64u;
        std::vector<uint32_t> words = v.words.empty() ? gen_xorshift(n_words) : v.words;
        if (v.words.empty() && v.pad_mask_word_idx != UINT32_MAX) {
            words[v.pad_mask_word_idx] &= v.pad_mask_clear;
        }
        bool pad_ok = ggml_fitq_check_ring_pad_bits(words.data(), v.n_vals, v.rate_x2);
        uint8_t q[256] = {};
        bool dec_ok = ggml_fitq_decode_ring_u8(words.data(), v.n_vals, v.rate_x2, q);
        uint32_t sum = 0u, check = 0u;
        for (uint32_t p = 0; p < v.n_vals; ++p) {
            sum   += (uint32_t) q[p];
            check += (p + 1u) * (uint32_t) q[p];
        }
        bool w_ok = true;
        if (v.unit_u32 != 0u) {
            float unit = 0.0f;
            memcpy(&unit, &v.unit_u32, sizeof(unit));
            const float srow = ggml_fp16_to_fp32(v.srow_f16);
            const float centre = ggml_fitq_centre_f32(v.rate_x2);
            for (int i = 0; i < 8; ++i) {
                float wf = (((float) q[i] - centre) * unit) * srow;
                uint32_t wu = 0u;
                memcpy(&wu, &wf, sizeof(wu));
                if (wu != v.exp_w8[i]) {
                    printf("  [DIFF] %s w[%d]: got=%08X exp=%08X\n", v.name, i, wu, v.exp_w8[i]);
                    w_ok = false;
                }
            }
        }
        bool bad_pad_rejected = true;
        if (v.pad_mask_word_idx != UINT32_MAX) {
            std::vector<uint32_t> bad = words;
            bad[v.pad_mask_word_idx] |= 0x00000001u;
            bad_pad_rejected = !ggml_fitq_check_ring_pad_bits(bad.data(), v.n_vals, v.rate_x2);
        }
        bool v_ok = pad_ok && dec_ok && (sum == v.expected_sum) && (check == v.expected_check) && w_ok && bad_pad_rejected;
        if (v_ok) ++passed;
        else {
            printf("[FAIL] FITQ §6.8 vector %-16s sum=%u(exp %u) check=%08X(exp %08X) pad=%d dec=%d w=%d rej=%d\n",
                v.name, sum, v.expected_sum, check, v.expected_check, pad_ok, dec_ok, w_ok, bad_pad_rejected);
        }
        ok &= v_ok;
    }
    printf("[%s] FITQ §6.8 official conformance vectors     (%d/19 exact bit-match + pad-bit rejection)\n",
        ok ? "PASS" : "FAIL", passed);
    return ok;
}

static int bench_fitq_vs_exl3(ggml_backend_t gpu) {
    printf("\nBenchmarking FITQ vs EXL3 on Vulkan0 (Qwen3.8 real shapes + 5120x5120):\n");
    struct BenchCfg {
        const char * name;
        uint32_t M;
        uint32_t K;
        uint32_t cb;
        uint32_t flags;
        uint32_t rx2;
    };
    const uint32_t f_tc   = GGML_EXL3_FLAG_HAS_SUH | GGML_EXL3_FLAG_HAS_SVH;
    const uint32_t f_wmma = f_tc | GGML_EXL3_FLAG_TILE_WMMA;
    const uint32_t f_fitq128 = f_tc | GGML_EXL3_FLAG_FITQ_ROW_SCALES | ggml_exl3_make_rot_flags(128u, 128u);
    const uint32_t f_fitq1k  = f_tc | GGML_EXL3_FLAG_FITQ_ROW_SCALES | ggml_exl3_make_rot_flags(1024u, 128u);
    const std::vector<BenchCfg> cfgs = {
        { "EXL3-I8 3b [5120x5120]",    5120,  5120, GGML_EXL3_CB_MUL24_INT8, f_wmma,    6u },
        { "EXL3-I8 3b [17408x5120]",  17408,  5120, GGML_EXL3_CB_MUL24_INT8, f_wmma,    6u },
        { "EXL3-I8 3b [5120x17408]",   5120, 17408, GGML_EXL3_CB_MUL24_INT8, f_wmma,    6u },
        { "EXL3-I8 3b [5120x6144]",    5120,  6144, GGML_EXL3_CB_MUL24_INT8, f_wmma,    6u },
        { "FITQ-t3 3b [5120x17408]",   5120, 17408, GGML_EXL3_CB_FITQ_SYAV,  f_fitq1k,  6u },
        { "FITQ-t3 3b [17408x5120]",  17408,  5120, GGML_EXL3_CB_FITQ_SYAV,  f_fitq1k,  6u },
        { "FITQ-t4 4b [5120x5120]",    5120,  5120, GGML_EXL3_CB_FITQ_SPLIT, f_fitq128, 8u },
        { "EXL3-KFC 3.5b [5120x5120]", 5120,  5120, GGML_EXL3_CB_MUL1,       f_tc,      7u },
    };
    const int ns[] = { 1, 2, 4, 5, 8, 9, 14, 16, 32, 64 };
    printf("%-28s", "Format");
    for (int n : ns) printf("  N=%-4d", n);
    printf("\n");
    for (const auto & c : cfgs) {
        const uint32_t M = c.M, K = c.K;
        auto blob = build_exl3_blob(M, K, 1, c.cb, c.flags, {c.rx2}, 900u + c.rx2);
        ggml_exl3_header hdr;
        ggml_exl3_parse_header(blob.data(), blob.size(), &hdr);
        printf("%-28s", c.name);
        for (int n : ns) {
            ggml_init_params ip = { 64u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_EXL3, K, M);
            w->nb[0] = 1; w->nb[1] = 1; w->nb[2] = blob.size(); w->nb[3] = blob.size();
            uint32_t meta[6] = { hdr.padded_rows, hdr.padded_cols,
                (hdr.codebook & 0xFFu) | ((hdr.rate_x2 & 0xFFu) << 8) | ((hdr.flags & 0xFFFFu) << 16),
                hdr.n_experts, hdr.rate_x2, (hdr.rate_x2 <= 10u) ? 1u : 0u };
            memcpy(w->op_params, meta, sizeof(meta));
            ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n);
            const int n_ops = (n >= 64) ? 4 : 16; // chain ops in 1 submit to eliminate WDDM fence latency!
            std::vector<ggml_tensor *> dsts(n_ops);
            for (int oi = 0; oi < n_ops; ++oi) dsts[oi] = ggml_mul_mat(ctx, w, x);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            ggml_backend_tensor_set(w, blob.data(), 0, blob.size());
            std::vector<float> hx((size_t) K * n, 0.125f);
            ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            for (int oi = 0; oi < n_ops; ++oi) ggml_build_forward_expand(gf, dsts[oi]);
            for (int wi = 0; wi < 3; ++wi) ggml_backend_graph_compute(gpu, gf);
            const int iters = (n >= 64) ? 8 : 20;
            auto t0 = std::chrono::high_resolution_clock::now();
            for (int it = 0; it < iters; ++it) ggml_backend_graph_compute(gpu, gf);
            auto t1 = std::chrono::high_resolution_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (iters * n_ops);
            if (n <= 16) {
                double gbs = ((double) blob.size() / 1e9) / (us * 1e-6);
                printf(" %5.1fG", gbs);
            } else {
                double tops = (2.0 * (double) M * K * n / 1e12) / (us * 1e-6);
                printf(" %5.2fT", tops);
            }
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
        }
        printf("\n");
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 4 && strcmp(argv[1], "--audit-gguf") == 0) {
        return audit_gguf_weights(argv[2], argv[3], false);
    }
    if (argc == 4 && strcmp(argv[1], "--audit-gguf-all") == 0) {
        return audit_gguf_weights(argv[2], argv[3], true);
    }
    ggml_backend_load_all();
    auto init_gpu_backend = []() -> ggml_backend_t {
        if (ggml_backend_dev_t dev = ggml_backend_dev_by_name("Vulkan0")) {
            return ggml_backend_dev_init(dev, nullptr);
        }
        if (ggml_backend_t b = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr)) {
            return b;
        }
        return ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
    };
    if (argc == 2 && strcmp(argv[1], "--bench-fitq") == 0) {
        ggml_backend_t gpu = init_gpu_backend();
        if (!gpu) return 1;
        int rc = bench_fitq_vs_exl3(gpu);
        ggml_backend_free(gpu);
        return rc;
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu = init_gpu_backend();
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

    // 7. FITQ v1.0 official §6.8 bit-exact conformance vectors (all 19 vectors + pad-bit rejection)
    ok &= run_fitq_spec_vectors();

    // 8. Native Vulkan FITQ (t2, t2p5, t3, t3p5, t4, t5, t6) dense CPU <-> Vulkan parity!
    {
        const uint32_t f_fitq = GGML_EXL3_FLAG_HAS_SUH | GGML_EXL3_FLAG_HAS_SVH | GGML_EXL3_FLAG_FITQ_ROW_SCALES;
        for (uint32_t rx2 : {4u, 5u, 6u, 7u, 8u, 10u, 12u}) {
            const uint32_t cb = (rx2 <= 6u) ? GGML_EXL3_CB_FITQ_SYAV : GGML_EXL3_CB_FITQ_SPLIT;
            auto blob = build_exl3_blob(512, 512, 1, cb, f_fitq | ggml_exl3_make_rot_flags(128u, 128u), {rx2}, 700u + rx2);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "FITQ %s %.1fbpw [512x512]", (rx2 <= 6u) ? "SyAv " : "Split", 0.5 * rx2);
            for (int n : {1, 5, 8, 9, 14, 16, 64, 128}) {
                ok &= run_case(cpu, gpu, lbl, blob, 512, 512, 1, 0, n, 1, 1.5e-2f);
            }
        }
        // Arbitrary rot_in in {1..4096} & rot_out in {1..128} (including Kronecker H_P (x) H_128 wide Hadamard!)
        const uint32_t rot_cases[][4] = {
            { 512u,  512u,    1u,   1u },
            { 512u,  512u,   16u,  16u },
            { 448u,  512u,   64u,  32u },
            { 512u,  512u,  512u, 128u },
            { 256u, 2048u, 2048u,  64u },
            { 256u, 4096u, 4096u, 128u },
        };
        for (const auto & rc : rot_cases) {
            const uint32_t rm = rc[0], rk = rc[1], rin = rc[2], rout = rc[3];
            uint32_t flg = GGML_EXL3_FLAG_FITQ_ROW_SCALES | ggml_exl3_make_rot_flags(rin, rout);
            if (rin > 1u)  flg |= GGML_EXL3_FLAG_HAS_SUH;
            if (rout > 1u) flg |= GGML_EXL3_FLAG_HAS_SVH;
            auto b_sy = build_exl3_blob(rm, rk, 1, GGML_EXL3_CB_FITQ_SYAV,  flg, {6u}, 750u + rin + rout);
            auto b_sp = build_exl3_blob(rm, rk, 1, GGML_EXL3_CB_FITQ_SPLIT, flg, {8u}, 780u + rin + rout);
            char lbl1[64], lbl2[64];
            snprintf(lbl1, sizeof(lbl1), "FITQ-t3 rot(%u,%u) [%ux%u]", rin, rout, rm, rk);
            snprintf(lbl2, sizeof(lbl2), "FITQ-t4 rot(%u,%u) [%ux%u]", rin, rout, rm, rk);
            for (int n : {1, 8, 16, 64}) {
                ok &= run_case(cpu, gpu, lbl1, b_sy, rm, rk, 1, 0, n, 1, 1.5e-2f);
                ok &= run_case(cpu, gpu, lbl2, b_sp, rm, rk, 1, 0, n, 1, 1.5e-2f);
            }
        }
        // Mixed-code FITQ MoE (ALL 7 codes t2..t6 in ONE tensor + pure SyAv + wide rot_in=512 + FUSED GATE+UP+SwiGLU!)
        std::vector<uint32_t> fitq_syav_mix = {4u, 5u, 6u, 5u, 6u, 4u, 6u, 5u};
        std::vector<uint32_t> fitq_all7_mix = {4u, 5u, 6u, 7u, 8u, 10u, 12u, 6u};
        const uint32_t f_moe_128 = f_fitq | GGML_EXL3_FLAG_PER_EXPERT_META | ggml_exl3_make_rot_flags(128u, 128u);
        const uint32_t f_moe_512 = f_fitq | GGML_EXL3_FLAG_PER_EXPERT_META | ggml_exl3_make_rot_flags(512u, 128u);
        auto b_fmoe_sy = build_exl3_blob(256,  512, 8, GGML_EXL3_CB_FITQ_SYAV,  f_moe_128, fitq_syav_mix, 801u);
        auto b_fmoe_a7 = build_exl3_blob(256,  512, 8, GGML_EXL3_CB_FITQ_SPLIT, f_moe_512, fitq_all7_mix, 802u);
        auto b_fmoe_g  = build_exl3_blob(512, 1024, 8, GGML_EXL3_CB_FITQ_SYAV,  f_moe_512, fitq_syav_mix, 803u);
        auto b_fmoe_u  = build_exl3_blob(512, 1024, 8, GGML_EXL3_CB_FITQ_SPLIT, f_moe_512, fitq_all7_mix, 804u);
        for (int n : {1, 2, 5, 7, 8, 16, 32, 64}) {
            ok &= run_case(cpu, gpu, "MoE FITQ-SyAv (rot128, s1=1)",    b_fmoe_sy, 256, 512, 8, 2, n, 1, 1.5e-2f);
            ok &= run_case(cpu, gpu, "MoE FITQ-All7 (rot512, s1=4)",    b_fmoe_a7, 256, 512, 8, 2, n, 4, 1.5e-2f);
        }
        for (int n : {1, 2, 7, 16, 32, 64}) {
            ok &= run_moe_gu_case(cpu, gpu, "MoE FITQ SyAv+Split FUSED GU", b_fmoe_g, b_fmoe_u, 512, 1024, 8, n, 2.5e-2f);
        }
        // FITQ GET_ROWS (packedrow-style unrotated embedding)
        const uint32_t f_gr = GGML_EXL3_FLAG_FITQ_ROW_SCALES | ggml_exl3_make_rot_flags(1u, 1u);
        auto b_fgr_sy = build_exl3_blob(448, 512, 1, GGML_EXL3_CB_FITQ_SYAV,  f_gr, {6u}, 811u);
        auto b_fgr_sp = build_exl3_blob(448, 512, 1, GGML_EXL3_CB_FITQ_SPLIT, f_gr, {8u}, 812u);
        for (int r : {1, 16}) {
            ok &= run_get_rows_case(cpu, gpu, "GET_ROWS FITQ-t3 [448x512]", b_fgr_sy, 448, 512, r, 2.0e-3f);
            ok &= run_get_rows_case(cpu, gpu, "GET_ROWS FITQ-t4 [448x512]", b_fgr_sp, 448, 512, r, 2.0e-3f);
        }

        // 9. Dense Fused EXL3 / FITQ GATE + UP + SwiGLU (Qwen3.8-27B / Qwen3.5-4B hot path!)
        const uint32_t f_fitq_shared = GGML_EXL3_FLAG_FITQ_ROW_SCALES | ggml_exl3_make_rot_flags(128u, 128u);
        auto b_dgu_i8_g  = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_MUL24_INT8, f_wmma, {6u}, 901u);
        auto b_dgu_i8_u  = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_MUL24_INT8, f_wmma, {6u}, 902u);
        auto b_dgu_kfc_g = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_MUL1,       f_tc,   {7u}, 903u);
        auto b_dgu_kfc_u = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_MUL1,       f_tc,   {7u}, 904u);
        auto b_dgu_ft3_g = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_FITQ_SYAV,  f_fitq_shared, {6u}, 905u);
        auto b_dgu_ft3_u = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_FITQ_SYAV,  f_fitq_shared, {6u}, 906u);
        auto b_dgu_ft4_u = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_FITQ_SPLIT, f_fitq_shared, {8u}, 907u);
        for (int n : {1, 2, 4, 5, 8, 14, 16}) {
            ok &= run_dense_gu_case(cpu, gpu, "Dense EXL3-INT8 FUSED GU [2048x512]",   b_dgu_i8_g,  b_dgu_i8_u,  2048, 512, n, 2.0e-2f);
            ok &= run_dense_gu_case(cpu, gpu, "Dense EXL3-KFC  FUSED GU [2048x512]",   b_dgu_kfc_g, b_dgu_kfc_u, 2048, 512, n, 2.0e-2f);
            ok &= run_dense_gu_case(cpu, gpu, "Dense FITQ-t3 shared_b FUSED GU",       b_dgu_ft3_g, b_dgu_ft3_u, 2048, 512, n, 2.5e-2f);
            ok &= run_dense_gu_case(cpu, gpu, "Dense FITQ-t3+t4 mixed FUSED GU",       b_dgu_ft3_g, b_dgu_ft4_u, 2048, 512, n, 2.5e-2f);
        }
        // 10. Native FITQ 2.0 (fq0p5..fq6, CB=6): ALL 12 rates + Qwen4 mixed MoE + shared-suh Fused GU!
        {
            const uint32_t f_f2_128 = f_fitq | ggml_exl3_make_rot_flags(128u, 128u);
            for (uint32_t rx2 = 1u; rx2 <= 12u; ++rx2) {
                auto blob = build_exl3_blob(512, 512, 1, GGML_EXL3_CB_FITQ2, f_f2_128, {rx2}, 1000u + rx2);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "FITQ2 fq%.1f [512x512]", 0.5 * rx2);
                for (int n : {1, 5, 8, 9, 16, 64}) {
                    ok &= run_case(cpu, gpu, lbl, blob, 512, 512, 1, 0, n, 1, 1.5e-2f);
                }
            }
            // FITQ2 GET_ROWS (fq2, fq3, fq6)
            for (uint32_t rx2 : {4u, 6u, 12u}) {
                auto b_gr = build_exl3_blob(448, 512, 1, GGML_EXL3_CB_FITQ2, f_f2_128, {rx2}, 1030u + rx2);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "GET_ROWS FITQ2 fq%.1f [448x512]", 0.5 * rx2);
                for (int r : {1, 16}) {
                    ok &= run_get_rows_case(cpu, gpu, lbl, b_gr, 448, 512, r, 2.0e-3f);
                }
            }
            // FITQ2 Mixed MoE matching Qwen4-35B-A3B-FITQ2-3bpw-mixed (all_le8 cap=2) + all-12-rates (cap=0)
            std::vector<uint32_t> f2_q4_mix  = {4u, 5u, 6u, 7u, 8u, 6u, 5u, 7u};
            std::vector<uint32_t> f2_all12   = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u};
            const uint32_t f_f2_moe = f_f2_128 | GGML_EXL3_FLAG_PER_EXPERT_META;
            auto b_f2m_q4 = build_exl3_blob(256, 512, 8,  GGML_EXL3_CB_FITQ2, f_f2_moe, f2_q4_mix, 1051u);
            auto b_f2m_12 = build_exl3_blob(256, 512, 12, GGML_EXL3_CB_FITQ2, f_f2_moe, f2_all12,  1052u);
            for (int n : {1, 2, 7, 16, 32, 64}) {
                ok &= run_case(cpu, gpu, "MoE FITQ2 Qwen4-le8 (s1=1)", b_f2m_q4, 256, 512, 8,  2, n, 1, 1.5e-2f);
                ok &= run_case(cpu, gpu, "MoE FITQ2 Qwen4-le8 (s1=4)", b_f2m_q4, 256, 512, 8,  2, n, 4, 1.5e-2f);
                ok &= run_case(cpu, gpu, "MoE FITQ2 All12 (s1=1)",     b_f2m_12, 256, 512, 12, 2, n, 1, 1.5e-2f);
            }
            // Copy gate suh -> up suh to exercise BOTH distinct-suh AND shared-suh (HAS_SUH + matching FNV-1a hash) Fused GU!
            auto share_suh = [](const std::vector<uint8_t> & src, std::vector<uint8_t> & dst) {
                ggml_exl3_header hs, hd;
                if (ggml_exl3_parse_header(src.data(), src.size(), &hs) &&
                    ggml_exl3_parse_header(dst.data(), dst.size(), &hd) &&
                    hs.n_experts == hd.n_experts && hs.padded_cols == hd.padded_cols) {
                    const size_t nbytes = (size_t) hs.n_experts * hs.padded_cols * sizeof(ggml_fp16_t);
                    memcpy(dst.data() + hd.suh_off, src.data() + hs.suh_off, nbytes);
                }
            };
            auto b_f2m_g  = build_exl3_blob(512, 1024, 8, GGML_EXL3_CB_FITQ2, f_f2_moe, f2_q4_mix, 1061u);
            auto b_f2m_ud = build_exl3_blob(512, 1024, 8, GGML_EXL3_CB_FITQ2, f_f2_moe, f2_q4_mix, 1062u);
            auto b_f2m_us = b_f2m_ud;
            share_suh(b_f2m_g, b_f2m_us);
            for (int n : {1, 2, 7, 16, 32, 64}) {
                ok &= run_moe_gu_case(cpu, gpu, "MoE FITQ2 distinct-suh FUSED GU", b_f2m_g, b_f2m_ud, 512, 1024, 8, n, 2.5e-2f);
                ok &= run_moe_gu_case(cpu, gpu, "MoE FITQ2 shared-suh   FUSED GU", b_f2m_g, b_f2m_us, 512, 1024, 8, n, 2.5e-2f);
            }
            auto b_f2d_g  = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_FITQ2, f_f2_128, {12u}, 1071u);
            auto b_f2d_ud = build_exl3_blob(2048, 512, 1, GGML_EXL3_CB_FITQ2, f_f2_128, {12u}, 1072u);
            auto b_f2d_us = b_f2d_ud;
            share_suh(b_f2d_g, b_f2d_us);
            for (int n : {1, 2, 5, 8, 16}) {
                ok &= run_dense_gu_case(cpu, gpu, "Dense FITQ2-fq6 distinct-suh GU", b_f2d_g, b_f2d_ud, 2048, 512, n, 2.5e-2f);
                ok &= run_dense_gu_case(cpu, gpu, "Dense FITQ2-fq6 shared-suh   GU", b_f2d_g, b_f2d_us, 2048, 512, n, 2.5e-2f);
            }
        }
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    printf("\nOVERALL: %s\n", ok ? "ALL PASS" : "FAILURES DETECTED");
    return ok ? 0 : 1;
}
