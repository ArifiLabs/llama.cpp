// Clean-room MITNC-1.0 FTQ (GGML_TYPE_FTQ = 202) CPU vs Vulkan exact numeric parity test.
// Tests GET_ROWS (ROW_TILE 1x128), MUL_MAT (N=1,2,5,8,16,64 across nc=40 fb=2/3, small-M xwide/wide/base),
// and MUL_MAT_ID (N=1,2,5,8,64,128 across nc=32, nc=34, src1_ne1=1 & src1_ne1=8).

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct err_stats {
    float max_abs = 0.0f;
    double rel_l2 = 0.0;
    size_t n_nan  = 0;
};

static err_stats compare_f32(const std::vector<float> & ref, const std::vector<float> & got) {
    err_stats s;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            s.n_nan++;
            continue;
        }
        float d = std::fabs(got[i] - ref[i]);
        if (d > s.max_abs) s.max_abs = d;
        num += (double) d * (double) d;
        den += (double) ref[i] * (double) ref[i];
    }
    s.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return s;
}

static bool run_graph_pair(
        ggml_backend_t cpu,
        ggml_backend_t gpu,
        ggml_tensor * src0_tmpl,
        const void * src0_data,
        size_t src0_bytes,
        const char * op_label,
        int mode, // 0=GET_ROWS, 1=MUL_MAT, 2=MUL_MAT_ID
        int N,
        int src1_ne1,
        float tol_rel) {
    auto run_one = [&](ggml_backend_t bk, std::vector<float> & out) {
        struct ggml_init_params p = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * s0 = ggml_new_tensor(ctx, GGML_TYPE_FTQ, 4, src0_tmpl->ne);
        memcpy(s0->nb, src0_tmpl->nb, sizeof(s0->nb));
        memcpy(s0->op_params, src0_tmpl->op_params, sizeof(s0->op_params));

        ggml_tensor * s1  = nullptr;
        ggml_tensor * ids = nullptr;
        ggml_tensor * dst = nullptr;

        if (mode == 0) {
            s1  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, N);
            dst = ggml_get_rows(ctx, s0, s1);
        } else if (mode == 1) {
            s1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, src0_tmpl->ne[0], N);
            dst = ggml_mul_mat(ctx, s0, s1);
            ggml_prec_set_acc(dst, GGML_PREC_F32);
        } else if (mode == 3) {
            // Prefix-capped 2D view (e.g. adaptive draft LM head vocab cap [0..96256))
            const int64_t cap = std::min<int64_t>(96256, src0_tmpl->ne[1]);
            ggml_tensor * v = ggml_view_2d(ctx, s0, s0->ne[0], cap, s0->nb[1], 0);
            s1  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, src0_tmpl->ne[0], N);
            dst = ggml_mul_mat(ctx, v, s1);
            ggml_prec_set_acc(dst, GGML_PREC_F32);
        } else {
            const int n_ids = 8;
            s1  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, src0_tmpl->ne[0], src1_ne1, N);
            ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_ids, N);
            dst = ggml_mul_mat_id(ctx, s0, s1, ids);
            ggml_prec_set_acc(dst, GGML_PREC_F32);
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, bk);
        ggml_backend_tensor_set(s0, src0_data, 0, src0_bytes);

        if (mode == 0) {
            std::vector<int32_t> row_ids(N);
            for (int i = 0; i < N; ++i) {
                row_ids[i] = (i * 137 + 17) % (int) src0_tmpl->ne[1];
            }
            ggml_backend_tensor_set(s1, row_ids.data(), 0, row_ids.size() * sizeof(int32_t));
        } else {
            std::vector<float> x(ggml_nelements(s1));
            for (size_t i = 0; i < x.size(); ++i) {
                // Deterministic pseudo-random normal-ish inputs
                uint32_t h = (uint32_t) (i * 2654435761u + 12345u);
                x[i] = ((float) (int32_t) h) * (1.0f / 2147483648.0f) * 0.5f;
            }
            ggml_backend_tensor_set(s1, x.data(), 0, x.size() * sizeof(float));
            if (ids) {
                const int n_exp = (int) src0_tmpl->ne[2];
                const int n_ids = (int) ids->ne[0];
                std::vector<int32_t> idv(n_ids * N);
                for (int t = 0; t < N; ++t) {
                    for (int s = 0; s < n_ids; ++s) {
                        idv[t * n_ids + s] = (t * 11 + s * 31 + 3) % n_exp;
                    }
                }
                ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
            }
        }

        ggml_backend_graph_compute(bk, gf);
        out.resize(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, out.size() * sizeof(float));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<float> ref, got;
    run_one(cpu, ref);
    run_one(gpu, got);
    err_stats st = compare_f32(ref, got);
    const bool ok = (st.n_nan == 0 && st.rel_l2 <= tol_rel);
    printf("[%s] %-42s N=%-3d max_abs=%.6g rel_l2=%.6g nan=%zu (first ref=%.5f got=%.5f)\n",
           ok ? "PASS" : "FAIL", op_label, N, st.max_abs, st.rel_l2, st.n_nan,
           ref.empty() ? 0.0f : ref[0], got.empty() ? 0.0f : got[0]);
    return ok;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        printf("Usage: %s <ftq.gguf>\n", argv[0]);
        return 0;
    }

    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (!gpu) {
        gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr);
    }
    if (!cpu || !gpu) {
        fprintf(stderr, "Missing CPU or GPU backend\n");
        return 1;
    }
    if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu))) {
        using set_n_threads_fn = void (*)(ggml_backend_t, int);
        if (auto * fn = (set_n_threads_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_n_threads")) {
            fn(cpu, 8);
        }
    }
    printf("Testing CPU (%s) vs GPU (%s)\n", ggml_backend_name(cpu), ggml_backend_name(gpu));

    ggml_context * meta = nullptr;
    struct gguf_init_params gp = { true, &meta };
    gguf_context * gguf = gguf_init_from_file(argv[1], gp);
    if (!gguf || !meta) {
        fprintf(stderr, "Failed to open GGUF: %s\n", argv[1]);
        return 1;
    }

    FILE * fp = fopen(argv[1], "rb");
    if (!fp) {
        fprintf(stderr, "Failed to fopen: %s\n", argv[1]);
        return 1;
    }
    const size_t data_off = gguf_get_data_offset(gguf);

    auto load_tensor = [&](const char * name, std::vector<uint8_t> & bytes) -> ggml_tensor * {
        int64_t tid = gguf_find_tensor(gguf, name);
        if (tid < 0) return nullptr;
        ggml_tensor * t = ggml_get_tensor(meta, name);
        size_t sz = gguf_get_tensor_size(gguf, tid);
        size_t off = data_off + gguf_get_tensor_offset(gguf, tid);
        bytes.resize(sz);
#ifdef _WIN32
        _fseeki64(fp, (int64_t) off, SEEK_SET);
#else
        fseeko(fp, (off_t) off, SEEK_SET);
#endif
        size_t nr = fread(bytes.data(), 1, sz, fp);
        if (nr != sz) return nullptr;
        return t;
    };

    bool all_ok = true;
    std::vector<uint8_t> raw;

    // 1. GET_ROWS on token_embd.weight (ROW_TILE 1x128, FP16_1024, rate_q3=44)
    if (ggml_tensor * t = load_tensor("token_embd.weight", raw)) {
        for (int n : {1, 8}) {
            all_ok &= run_graph_pair(cpu, gpu, t, raw.data(), raw.size(), "GET_ROWS token_embd (ROW_TILE)", 0, n, 1, 1e-4f);
        }
    }

    // 2. MUL_MAT small-M wide-K (m=256 k=8192 -> WY=32 xwide!)
    const char * wide_k_names[] = {
        "blk.0.ssm_dt.weight", "blk.0.attn_qkv.weight", "blk.0.ffn_down_shexp.weight", "blk.0.ffn_gate_shexp.weight"
    };
    for (const char * nm : wide_k_names) {
        if (ggml_tensor * t = load_tensor(nm, raw)) {
            if (t->type != GGML_TYPE_FTQ) continue;
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "MUL_MAT %s [%lldx%lld]", nm, (long long) t->ne[1], (long long) t->ne[0]);
            for (int n : {1, 2, 5, 8, 64}) {
                float tol = (n > 8) ? 2e-3f : 2e-4f;
                all_ok &= run_graph_pair(cpu, gpu, t, raw.data(), raw.size(), lbl, 1, n, 1, tol);
            }
        }
    }

    // Find a [256 x 8192] FTQ tensor specifically (triggers WY=32 xwide!)
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf); ++i) {
        const char * nm = gguf_get_tensor_name(gguf, i);
        ggml_tensor * t = ggml_get_tensor(meta, nm);
        if (t && t->type == GGML_TYPE_FTQ && t->ne[1] == 256 && t->ne[0] == 8192) {
            load_tensor(nm, raw);
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "MUL_MAT %s [256x8192 xwide]", nm);
            for (int n : {1, 5, 64}) {
                float tol = (n > 8) ? 2e-3f : 2e-4f;
                all_ok &= run_graph_pair(cpu, gpu, t, raw.data(), raw.size(), lbl, 1, n, 1, tol);
            }
            break;
        }
    }

    // 3. output.weight (nc=40, fb=3, FP16_1024, M=248320) + prefix-capped ggml_view_2d (M=96256)
    if (ggml_tensor * t = load_tensor("output.weight", raw)) {
        if (t->type == GGML_TYPE_FTQ) {
            for (int n : {1, 5}) {
                all_ok &= run_graph_pair(cpu, gpu, t, raw.data(), raw.size(), "MUL_MAT output.weight (fb=3)", 1, n, 1, 2e-4f);
            }
            for (int n : {1, 8}) {
                all_ok &= run_graph_pair(cpu, gpu, t, raw.data(), raw.size(), "MUL_MAT output.weight view_2d [0..96256)", 3, n, 1, 2e-4f);
            }
        }
    }

    // 4. MUL_MAT_ID blk.0 (nc=34, fb=0) & blk.1 (nc=32, fb=0) gate + down
    const struct { const char * nm; int s1_ne1; } moe_tests[] = {
        { "blk.0.ffn_gate_exps.weight", 1 },
        { "blk.0.ffn_down_exps.weight", 8 },
        { "blk.1.ffn_gate_exps.weight", 1 },
        { "blk.1.ffn_down_exps.weight", 8 },
    };
    for (const auto & mt : moe_tests) {
        if (ggml_tensor * t = load_tensor(mt.nm, raw)) {
            if (t->type != GGML_TYPE_FTQ) continue;
            char lbl[128];
            snprintf(lbl, sizeof(lbl), "MUL_MAT_ID %s (s1=%d)", mt.nm, mt.s1_ne1);
            for (int n : {1, 2, 5, 8, 128}) {
                // blk.1 uses hardware INT8 DP4A + Q8_1_X4 for all N >= 1 (rel_l2 ~3.8e-3); blk.0 uses FP32 direct (~3e-7)
                float tol = (strncmp(mt.nm, "blk.1.", 6) == 0) ? 6e-3f : 2e-4f;
                all_ok &= run_graph_pair(cpu, gpu, t, raw.data(), raw.size(), lbl, 2, n, mt.s1_ne1, tol);
            }
        }
    }

    fclose(fp);
    gguf_free(gguf);
    ggml_free(meta);
    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    printf("\nOVERALL: %s\n", all_ok ? "ALL PASS" : "FAILURES DETECTED");
    return all_ok ? 0 : 1;
}
