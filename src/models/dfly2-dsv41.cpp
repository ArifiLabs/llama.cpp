#include "models.h"

#include "llama-impl.h"

#include <cmath>
#include <cstring>

// DeepSeek-V4.1-Flash DFly2 (DFlyDeepseekV41DraftModel):
//   - Zero extra draft KV cache: reads ctx_tgt's 1:1 HCA compressed KV latents [kv(512) | idx_k(128)]
//     from layer 20 at the sparse indexer top-512 picks of target layers [28, 32, 36] (row anchor - 1).
//   - Single fused graph (no intermediate GPU->CPU syncs):
//       1. MTPFusion (slot 0): emb[0] += gate * eh_proj([enorm(E(anchor)); hnorm(h_{a-1})])
//       2. 3 layers (blk.0..2): staggered single-pass mHC (hc_mult=4) + RoPE latent MQA (head_dim=512,
//          rope_dim=64, offset=448, YaRN theta=160000, attn_sinks, inverse-RoPE + grouped wo_a -> wo_b)
//          + 128-expert sqrtsoftplus MoE (3 active, swiglu_clamp=10) + shared expert
//       3. Final collapse + output_norm -> out_h [n_embd, n_tokens]
//       4. Unrolled slot-by-slot HiddenStatesCorrection + DSV41AttentiveCorrection (j = 1..n_draft):
//          - SwiGLU delta on [h_norm_j; e_norm_{j-1}]
//          - AttentiveCorrection: RoPE Q -> context attention over target layer 36 HCA latents (with corr.attn_sinks)
//            + gated causal block prefix attention over RoPE block keys blk_k[0..j] (with block_rel_bias & block_sinks)
//            -> inverse RoPE -> grouped corr.attn_output_a -> corr.attn_output_b -> add to delta
//          - h_corr = h_j + delta -> shared target lm_head -> GPU argmax + top-1 prob

void llama_model_dflash::load_hparams_dfly2_dsv41(llama_model_loader & ml) {
    {
        uint32_t mask_u = 0;
        if (ml.get_key(LLM_KV_TOKENIZER_MASK_ID, mask_u, false) ||
            ml.get_key(LLM_KV_DFLASH_MASK_TOKEN_ID, mask_u, false)) {
            hparams.dflash_mask_token_id = (int32_t) mask_u;
        }
    }

    hparams.dflash_causal = false;
    if (!ml.get_key(LLM_KV_ATTENTION_CAUSAL, hparams.dflash_causal, false)) {
        ml.get_key(LLM_KV_DFLASH_CAUSAL, hparams.dflash_causal, false);
    }

    if (!ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hparams.dflash_target_index_topk, false)) {
        if (!ml.get_key(LLM_KV_DFLASH_TARGET_INDEX_TOP_K, hparams.dflash_target_index_topk, false)) {
            ml.get_key(LLM_KV_DFLASH_TARGET_INDEX_TOPK, hparams.dflash_target_index_topk, false);
        }
    }
    if (hparams.dflash_target_index_topk == 0) {
        hparams.dflash_target_index_topk = 512;
    }

    ml.get_key(LLM_KV_DFLASH_HC_INTERMEDIATE_SIZE, hparams.dflash_hc_intermediate_size, false);
    if (hparams.dflash_hc_intermediate_size == 0) {
        hparams.dflash_hc_intermediate_size = hparams.n_embd;
    }
    {
        uint32_t src_u = 0;
        if (ml.get_key(LLM_KV_DFLASH_HC_SOURCE_LAYER, src_u, false)) {
            hparams.dflash_hc_source_layer = (int32_t) src_u;
        }
    }
    if (hparams.dflash_hc_source_layer < 0) {
        hparams.dflash_hc_source_layer = (int32_t) hparams.n_layer() - 1;
    }

    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,                hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,         hparams.dsv4_o_group_count);
    ml.get_key(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,           hparams.dsv4_o_lora_rank);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINGLE_PASS,         hparams.dsv4_hc_single_pass, false);

    GGML_ASSERT(hparams.dsv4_hc_mult == 4 && "DFly2 DeepSeek-V4.1 requires hc_mult == 4");
    GGML_ASSERT(hparams.dsv4_o_group_count > 0 && "DFly2 DeepSeek-V4.1 requires output_group_count > 0");

    {
        bool got_ff = false;
        try { got_ff = ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false); } catch (...) {}
        if (!got_ff) {
            std::vector<int32_t> ff_i;
            if (ml.get_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, ff_i, false) && !ff_i.empty()) {
                for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
                    hparams.n_ff_exp_arr[i] = (uint32_t) ff_i[std::min<size_t>(i, ff_i.size() - 1)];
                }
                got_ff = true;
            }
        }
        if (!got_ff) {
            throw std::runtime_error("DFly2 DeepSeek-V4.1 missing expert_feed_forward_length");
        }
    }

    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,  hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE, hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,  hparams.expert_weights_norm,  false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,   hparams.expert_gating_func,   false);
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS;
    }

    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hparams.swiglu_clamp_exp, hparams.n_layer_all, false);
    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP, hparams.swiglu_clamp_shexp, hparams.n_layer_all, false)) {
        hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
    }

    LLAMA_LOG_INFO("%s: DFly2 DeepSeek-V4.1-Flash loaded (layers=%u, block_size=%u, mask_id=%d, topk=%u, o_groups=%u, target_kv_layers=%u, ZERO extra KV cache)\n",
            __func__, hparams.n_layer(), hparams.dflash_block_size, hparams.dflash_mask_token_id,
            hparams.dflash_target_index_topk, hparams.dsv4_o_group_count, hparams.n_dflash_target_kv_layers);
}

void llama_model_dflash::load_tensors_dfly2_dsv41() {
    LLAMA_LOAD_LOCALS;

    const int64_t hc          = hparams.dsv4_hc_mult;
    const int64_t hc_mix_dim  = (2 + hc) * hc;
    const int64_t q_lora_rank = hparams.n_lora_q;
    const int64_t n_embd_head = hparams.n_embd_head_k();
    const int64_t o_groups    = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank = hparams.dsv4_o_lora_rank;
    const int64_t hc_inter    = hparams.dflash_hc_intermediate_size;

    // Helper: try primary tensor enum (mxxm-t fusion.*/corr.*), fall back to dfly.* alias if present
    auto create_either = [&](llm_tensor a, llm_tensor b, const char * suf, std::initializer_list<int64_t> ne, int flags) -> ggml_tensor * {
        ggml_tensor * t = create_tensor(tn(a, suf), ne, flags | TENSOR_NOT_REQUIRED);
        if (!t) {
            t = create_tensor(tn(b, suf), ne, flags | TENSOR_NOT_REQUIRED);
        }
        return t;
    };

    // MTPFusion (slot 0)
    dfly_mtp_enorm   = create_either(LLM_TENSOR_DFLY_FUS_ENORM,   LLM_TENSOR_DFLY_MTP_ENORM,   "weight", { n_embd },             0);
    dfly_mtp_hnorm   = create_either(LLM_TENSOR_DFLY_FUS_HNORM,   LLM_TENSOR_DFLY_MTP_HNORM,   "weight", { n_embd },             0);
    dfly_mtp_eh_proj = create_either(LLM_TENSOR_DFLY_FUS_EH_PROJ, LLM_TENSOR_DFLY_MTP_EH_PROJ, "weight", { 2 * n_embd, n_embd }, 0);
    dfly_mtp_gate    = create_either(LLM_TENSOR_DFLY_FUS_GATE,    LLM_TENSOR_DFLY_MTP_GATE,    "weight", { n_embd },             0);

    // HiddenStatesCorrection + DSV41AttentiveCorrection
    dfly_hc_hnorm = create_either(LLM_TENSOR_DFLY_CORR_HNORM,    LLM_TENSOR_DFLY_HC_HNORM, "weight", { n_embd },               0);
    dfly_hc_enorm = create_either(LLM_TENSOR_DFLY_CORR_ENORM,    LLM_TENSOR_DFLY_HC_ENORM, "weight", { n_embd },               0);
    dfly_hc_gate  = create_either(LLM_TENSOR_DFLY_CORR_FFN_GATE, LLM_TENSOR_DFLY_HC_GATE,  "weight", { 2 * n_embd, hc_inter }, 0);
    dfly_hc_up    = create_either(LLM_TENSOR_DFLY_CORR_FFN_UP,   LLM_TENSOR_DFLY_HC_UP,    "weight", { 2 * n_embd, hc_inter }, 0);
    dfly_hc_down  = create_either(LLM_TENSOR_DFLY_CORR_FFN_DOWN, LLM_TENSOR_DFLY_HC_DOWN,  "weight", { hc_inter, n_embd },     0);

    dfly_hc_attn_q_in         = create_either(LLM_TENSOR_DFLY_CORR_ATTN_Q_A,        LLM_TENSOR_DFLY_HC_ATTN_Q_IN,            "weight", { 2 * n_embd, q_lora_rank }, 0);
    dfly_hc_attn_q_a_norm     = create_either(LLM_TENSOR_DFLY_CORR_ATTN_Q_A_NORM,   LLM_TENSOR_DFLY_HC_ATTN_Q_A_NORM,        "weight", { q_lora_rank },             0);
    dfly_hc_attn_q_b          = create_either(LLM_TENSOR_DFLY_CORR_ATTN_Q_B,        LLM_TENSOR_DFLY_HC_ATTN_Q_B,             "weight", { q_lora_rank, n_head * n_embd_head }, 0);
    dfly_hc_attn_kv_in        = create_either(LLM_TENSOR_DFLY_CORR_ATTN_KV,         LLM_TENSOR_DFLY_HC_ATTN_KV_IN,           "weight", { 2 * n_embd, n_embd_head }, 0);
    dfly_hc_attn_kv_a_norm    = create_either(LLM_TENSOR_DFLY_CORR_ATTN_KV_A_NORM,  LLM_TENSOR_DFLY_HC_ATTN_KV_A_NORM,       "weight", { n_embd_head },             0);
    dfly_hc_attn_sinks        = create_tensor(tn(LLM_TENSOR_DFLY_CORR_ATTN_SINKS, "weight"), { n_head }, TENSOR_NOT_REQUIRED);
    dfly_hc_attn_o_a          = create_tensor(tn(LLM_TENSOR_DFLY_CORR_ATTN_OUT_A, "weight"), { n_head * n_embd_head / o_groups, o_lora_rank, o_groups }, TENSOR_NOT_REQUIRED | TENSOR_ALLOW_RESHAPE);
    dfly_hc_attn_o_b          = create_tensor(tn(LLM_TENSOR_DFLY_CORR_ATTN_OUT_B, "weight"), { o_groups * o_lora_rank, n_embd }, TENSOR_NOT_REQUIRED);
    dfly_hc_attn_block_gate   = create_either(LLM_TENSOR_DFLY_CORR_BLOCK_GATE,      LLM_TENSOR_DFLY_HC_ATTN_BLOCK_GATE,      "weight", { 2 * n_embd, n_head }, 0);
    dfly_hc_attn_block_gate_b = create_either(LLM_TENSOR_DFLY_CORR_BLOCK_GATE_BIAS, LLM_TENSOR_DFLY_HC_ATTN_BLOCK_GATE_BIAS, "weight", { 16, n_head },         0);
    dfly_hc_attn_block_rel_b  = create_either(LLM_TENSOR_DFLY_CORR_BLOCK_REL_BIAS,  LLM_TENSOR_DFLY_HC_ATTN_BLOCK_REL_BIAS,  "weight", { 16, n_head },         0);
    dfly_hc_attn_block_sink   = create_either(LLM_TENSOR_DFLY_CORR_BLOCK_SINKS,     LLM_TENSOR_DFLY_HC_ATTN_BLOCK_SINK,      "weight", { n_head },             0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), { n_embd }, 0);
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), { n_embd }, 0);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), { n_head }, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), { hc * n_embd, hc_mix_dim }, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), { hc_mix_dim }, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), { 3 }, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), { hc * n_embd, hc_mix_dim }, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), { hc_mix_dim }, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), { 3 }, 0);

        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), { n_embd, q_lora_rank }, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), { q_lora_rank }, 0);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), { q_lora_rank, n_head * n_embd_head }, 0);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), { n_embd, n_embd_head }, 0);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM,"weight", i), { n_embd_head }, TENSOR_NOT_REQUIRED);
        if (!layer.attn_kv_norm) {
            layer.attn_kv_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM, "weight", i), { n_embd_head }, 0);
        }
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), { n_head * n_embd_head / o_groups, o_lora_rank, o_groups }, TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), { o_groups * o_lora_rank, n_embd }, 0);

        const int64_t n_ff_exp        = hparams.n_ff_exp(i);
        const int64_t n_expert_shared = hparams.n_expert_shared;

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), { n_embd, n_expert }, 0);
        prec_policy.set_acc(layer.ffn_gate_inp, GGML_PREC_F32);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), { n_expert }, 0);

        layer.ffn_gate_exps   = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,   "weight", i), { n_embd,   n_ff_exp, n_expert }, 0);
        layer.ffn_down_exps   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,   "weight", i), { n_ff_exp, n_embd,   n_expert }, 0);
        layer.ffn_up_exps     = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,     "weight", i), { n_embd,   n_ff_exp, n_expert }, 0);

        layer.ffn_gate_shexp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,  "weight", i), { n_embd, n_ff_exp * n_expert_shared }, 0);
        layer.ffn_down_shexp  = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,  "weight", i), { n_ff_exp * n_expert_shared, n_embd }, 0);
        layer.ffn_up_shexp    = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,    "weight", i), { n_embd, n_ff_exp * n_expert_shared }, 0);
    }
}

namespace {

struct dfly41_raw_input : public llm_graph_input_i {
    struct item {
        ggml_tensor *        t = nullptr;
        std::vector<uint8_t> bytes;
    };
    std::vector<item> items;

    void add_f32(ggml_tensor * t, const float * src, size_t n) {
        item it;
        it.t = t;
        it.bytes.resize(n * sizeof(float));
        if (src) {
            std::memcpy(it.bytes.data(), src, n * sizeof(float));
        } else {
            std::memset(it.bytes.data(), 0, n * sizeof(float));
        }
        items.push_back(std::move(it));
    }

    void add_f16(ggml_tensor * t, const ggml_fp16_t * src, size_t n) {
        item it;
        it.t = t;
        it.bytes.resize(n * sizeof(ggml_fp16_t));
        if (src) {
            std::memcpy(it.bytes.data(), src, n * sizeof(ggml_fp16_t));
        } else {
            std::memset(it.bytes.data(), 0, n * sizeof(ggml_fp16_t));
        }
        items.push_back(std::move(it));
    }

    void add_i32(ggml_tensor * t, const int32_t * src, size_t n) {
        item it;
        it.t = t;
        it.bytes.resize(n * sizeof(int32_t));
        if (src) {
            std::memcpy(it.bytes.data(), src, n * sizeof(int32_t));
        } else {
            std::memset(it.bytes.data(), 0, n * sizeof(int32_t));
        }
        items.push_back(std::move(it));
    }

    void set_input(const llama_ubatch * /*ubatch*/) override {
        for (const auto & it : items) {
            ggml_backend_tensor_set(it.t, it.bytes.data(), 0, it.bytes.size());
        }
    }

    bool can_reuse(const llm_graph_params & /*params*/) override {
        return false;
    }
};

static ggml_tensor * dfly41_view_1d(ggml_context * ctx0, ggml_tensor * x, int64_t n, int64_t offset) {
    return ggml_view_1d(ctx0, x, n, (size_t) offset * x->nb[0]);
}

static ggml_tensor * dfly41_view_2d(ggml_context * ctx0, ggml_tensor * x, int64_t n, int64_t nt, int64_t offset) {
    return ggml_view_2d(ctx0, x, n, nt, x->nb[1], (size_t) offset * x->nb[0]);
}

static ggml_tensor * dfly41_hc_affine(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * scale, ggml_tensor * base) {
    return ggml_add(ctx0, ggml_mul(ctx0, x, scale), base);
}

struct dfly41_hc_mix {
    ggml_tensor * pre;
    ggml_tensor * post;
    ggml_tensor * comb;
};

static ggml_tensor * dfly41_build_hc_sinkhorn(llm_graph_context & g, ggml_tensor * comb) {
    ggml_context * ctx0 = g.ctx0;
    comb = ggml_soft_max(ctx0, comb);
    ggml_tensor * eps = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), g.hparams.dsv4_hc_eps);
    comb = ggml_add(ctx0, comb, eps);

    auto norm_cols = [&]() {
        ggml_tensor * t = ggml_cont(ctx0, ggml_permute(ctx0, comb, 1, 0, 2, 3));
        ggml_tensor * s = ggml_add(ctx0, ggml_sum_rows(ctx0, t), eps);
        comb = ggml_div(ctx0, comb, ggml_permute(ctx0, s, 1, 0, 2, 3));
    };
    auto norm_rows = [&]() {
        ggml_tensor * s = ggml_add(ctx0, ggml_sum_rows(ctx0, comb), eps);
        comb = ggml_div(ctx0, comb, s);
    };

    norm_cols();
    for (uint32_t i = 1; i < g.hparams.dsv4_hc_sinkhorn_iters; ++i) {
        norm_rows();
        norm_cols();
    }
    return comb;
}

static dfly41_hc_mix dfly41_build_hc_mix(
        llm_graph_context & g,
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) {
    ggml_context * ctx0 = g.ctx0;
    const int64_t hc         = g.hparams.dsv4_hc_mult;
    const int64_t hc_dim     = hc * g.n_embd;
    const int64_t hc_mix_dim = (2 + hc) * hc;
    const int64_t nt         = x->ne[2];
    GGML_ASSERT(hc == 4 && hc_fn->ne[1] == hc_mix_dim);

    ggml_tensor * flat      = ggml_reshape_2d(ctx0, x, hc_dim, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, g.norm_rms_eps);
    ggml_tensor * mixes     = g.build_lora_mm(hc_fn, flat_norm);

    ggml_tensor * scale_pre  = dfly41_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = dfly41_view_1d(ctx0, hc_scale, 1, 1);
    ggml_tensor * base_pre   = dfly41_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post  = dfly41_view_1d(ctx0, hc_base, hc, hc);

    ggml_tensor * pre = dfly41_view_2d(ctx0, mixes, hc, nt, 0);
    pre = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, dfly41_hc_affine(ctx0, pre, scale_pre, base_pre)), 1.0f, g.hparams.dsv4_hc_eps);

    ggml_tensor * post = dfly41_view_2d(ctx0, mixes, hc, nt, hc);
    post = ggml_scale(ctx0, ggml_sigmoid(ctx0, dfly41_hc_affine(ctx0, post, scale_post, base_post)), 2.0f);

    ggml_tensor * comb = nullptr;
    if (g.cparams.fused_dsv4_hc_comb) {
        comb = ggml_dsv4_hc_comb(ctx0, mixes, hc_scale, hc_base, g.hparams.dsv4_hc_eps,
                (int32_t) g.hparams.dsv4_hc_sinkhorn_iters);
        g.res->add_fused_node({ LLM_FUSED_OP_DSV4_HC_COMB, comb, il });
    } else {
        ggml_tensor * scale_comb = dfly41_view_1d(ctx0, hc_scale, 1, 2);
        ggml_tensor * base_comb  = dfly41_view_1d(ctx0, hc_base, hc * hc, 2 * hc);
        comb = dfly41_view_2d(ctx0, mixes, hc * hc, nt, 2 * hc);
        comb = ggml_reshape_3d(ctx0, dfly41_hc_affine(ctx0, comb, scale_comb, base_comb), hc, hc, nt);
        comb = dfly41_build_hc_sinkhorn(g, comb);
    }

    return { pre, post, comb };
}

static ggml_tensor * dfly41_build_hc_collapse(
        llm_graph_context & g,
        ggml_tensor * x,
        ggml_tensor * pre,
        int il) {
    ggml_context * ctx0 = g.ctx0;
    if (g.cparams.fused_dsv4_hc_pre) {
        ggml_tensor * collapsed = ggml_dsv4_hc_pre(ctx0, x, pre);
        g.res->add_fused_node({ LLM_FUSED_OP_DSV4_HC_PRE, collapsed, il });
        return collapsed;
    }
    const int64_t hc = g.hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    ggml_tensor * collapsed = nullptr;
    for (int64_t k = 0; k < hc; ++k) {
        ggml_tensor * xk = ggml_view_2d(ctx0, x, g.n_embd, nt, x->nb[2], (size_t) k * x->nb[1]);
        ggml_tensor * pk = ggml_view_2d(ctx0, pre, 1, nt, pre->nb[1], (size_t) k * pre->nb[0]);
        ggml_tensor * term = ggml_mul(ctx0, xk, pk);
        collapsed = collapsed ? ggml_add(ctx0, collapsed, term) : term;
    }
    return collapsed;
}

static ggml_tensor * dfly41_build_hc_post(
        llm_graph_context & g,
        ggml_tensor * x,
        ggml_tensor * residual,
        ggml_tensor * post,
        ggml_tensor * comb,
        int il) {
    ggml_context * ctx0 = g.ctx0;
    if (g.cparams.fused_dsv4_hc_post) {
        ggml_tensor * result = ggml_dsv4_hc_post(ctx0, x, residual, post, comb);
        g.res->add_fused_node({ LLM_FUSED_OP_DSV4_HC_POST, result, il });
        return result;
    }
    const int64_t hc = g.hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[1];
    ggml_tensor * out = nullptr;
    for (int64_t dst = 0; dst < hc; ++dst) {
        ggml_tensor * post_dst = ggml_view_2d(ctx0, post, 1, nt, post->nb[1], (size_t) dst * post->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, x, post_dst);
        for (int64_t src = 0; src < hc; ++src) {
            ggml_tensor * res_src = ggml_view_2d(ctx0, residual, g.n_embd, nt, residual->nb[2], (size_t) src * residual->nb[1]);
            ggml_tensor * comb_sd = ggml_view_2d(ctx0, comb, 1, nt, comb->nb[2], (size_t) dst * comb->nb[0] + (size_t) src * comb->nb[1]);
            cur = ggml_add(ctx0, cur, ggml_mul(ctx0, res_src, comb_sd));
        }
        cur = ggml_reshape_3d(ctx0, cur, g.n_embd, 1, nt);
        out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }
    return out;
}

// Gather target HCA compressed KV rows and slice the leading `n_embd_head` (512) latent channels
// (target HCA storage holds [kv(512) | idx_k(128)] = 640 wide rows with YaRN theta=160000 RoPE already applied).
static ggml_tensor * dfly41_gather_tgt_k(
        ggml_context * ctx0,
        ggml_tensor * k_tgt_storage,
        ggml_tensor * inp_idxs,
        int64_t n_embd_head) {
    const int64_t full_dim   = k_tgt_storage->ne[0];
    const int64_t total_rows = k_tgt_storage->ne[1] * k_tgt_storage->ne[2];
    ggml_tensor * k_2d = ggml_reshape_2d(ctx0, k_tgt_storage, full_dim, total_rows);
    ggml_tensor * gathered = ggml_get_rows(ctx0, k_2d, inp_idxs); // [full_dim, n_ctx_sel] F32
    if (full_dim == n_embd_head) {
        return gathered;
    }
    GGML_ASSERT(full_dim > n_embd_head);
    return ggml_cont(ctx0, ggml_view_2d(ctx0, gathered, n_embd_head, gathered->ne[1], gathered->nb[1], 0));
}

} // namespace

llama_model_dflash::graph_dfly2_dsv41::graph_dfly2_dsv41(const llm_graph_params & params) :
    llm_graph_context(params) {

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_groups         = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank      = hparams.dsv4_o_lora_rank;
    const int64_t hc               = hparams.dsv4_hc_mult;
    const float   kq_scale         = 1.0f / sqrtf((float) n_embd_head);
    const float   attn_factor_l    = dsv4_rope_attn_factor(freq_scale, ext_factor);

    const auto rope = [&](ggml_tensor * t, ggml_tensor * pos) {
        t = ggml_rope_ext(ctx0, t, pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig,
                freq_base, freq_scale, ext_factor, attn_factor_l, beta_fast, beta_slow);
        return ggml_rope_set_offset(t, n_embd_head_nope);
    };

    const auto derope = [&](ggml_tensor * t, ggml_tensor * pos) {
        t = ggml_rope_ext_back(ctx0, t, pos, nullptr, n_embd_head_rope, rope_type, n_ctx_orig,
                freq_base, freq_scale, ext_factor, attn_factor_l, beta_fast, beta_slow);
        return ggml_rope_set_offset(t, n_embd_head_nope);
    };

    ggml_tensor * tok_embd = get_tok_embd(*this, model);
    ggml_tensor * lm_head  = get_lm_head(*this, model);

    auto raw_inp = std::make_unique<dfly41_raw_input>();

    const bool is_reserve = (dfly_step == nullptr);
    const int32_t n_draft = is_reserve
        ? std::max<int32_t>(0, (int32_t) n_tokens - 1)
        : std::min<int32_t>(dfly_step->n_draft, std::max<int32_t>(0, (int32_t) n_tokens - 1));
    const int32_t topk_lm    = is_reserve ? 0 : dfly_step->topk_lm_head;
    const bool    need_probs = is_reserve || dfly_step->need_probs;
    const int32_t anchor_pos = is_reserve ? 0 : (int32_t) dfly_step->anchor_pos;

    // Input tokens & positions for the draft block [anchor, MASK x n_draft]
    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    res->t_inp_tokens = inp_tokens;
    {
        auto inp_tok = std::make_unique<llm_graph_input_embd>(n_embd);
        inp_tok->tokens = inp_tokens;
        res->add_input(std::move(inp_tok));
    }

    ggml_tensor * inp_pos = build_inp_pos();

    ggml_tensor * raw_emb = ggml_get_rows(ctx0, tok_embd, inp_tokens); // [n_embd, n_tokens]
    ggml_tensor * emb = raw_emb;
    cb(emb, "dfly_inp_embd", -1);

    // MTPFusion (slot 0): add gate * eh_proj([enorm(E(x_a)); hnorm(h_{a-1})]) to slot 0
    if (model.dfly_mtp_eh_proj && (is_reserve || dfly_step->has_h_prev)) {
        ggml_tensor * inp_h_prev = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, 1);
        ggml_set_input(inp_h_prev);
        raw_inp->add_f32(inp_h_prev, is_reserve ? nullptr : dfly_step->h_prev, (size_t) n_embd);

        ggml_tensor * anchor_emb = ggml_cont(ctx0, ggml_view_2d(ctx0, raw_emb, n_embd, 1, raw_emb->nb[1], 0));
        ggml_tensor * en  = build_norm(anchor_emb, model.dfly_mtp_enorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * hn  = build_norm(inp_h_prev, model.dfly_mtp_hnorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * cat = ggml_concat(ctx0, en, hn, 0); // [2*n_embd, 1]
        ggml_tensor * fused = ggml_mul(ctx0, build_lora_mm(model.dfly_mtp_eh_proj, cat), model.dfly_mtp_gate);
        if (n_tokens > 1) {
            fused = ggml_pad_ext(ctx0, fused, 0, 0, 0, n_tokens - 1, 0, 0, 0, 0);
        }
        emb = ggml_add(ctx0, emb, fused);
        cb(emb, "dfly_mtp_fused", -1);
    }

    // Staggered single-pass mHC: layer 0 attention collapses with identity (copy 0 = `emb`)
    ggml_tensor * collapsed = emb;
    ggml_tensor * inpL = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, emb, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);

    const int src_il = hparams.dflash_hc_source_layer >= 0 ? hparams.dflash_hc_source_layer : (int) n_layer - 1;
    ggml_tensor * k_ctx_src = nullptr; // reuse gathered target layer 36 HCA latents for AttentiveCorrection!

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // --- Staggered mHC pre-attention ---
        ggml_tensor * residual = inpL;
        dfly41_hc_mix attn_hc = dfly41_build_hc_mix(*this, residual, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);
        ggml_tensor * cur = build_norm(collapsed, layer.attn_norm, nullptr, LLM_NORM_RMS, il);

        // --- DeepSeek-V4.1 RoPE Latent MQA reading target's HCA latent + draft block ---
        ggml_tensor * qr = build_norm(build_lora_mm(layer.wq_a, cur), layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * q  = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq_b, qr), n_embd_head, n_head, n_tokens);
        q = rope(q, inp_pos); // [512, 64, n_tokens]

        ggml_tensor * draft_lat = build_norm(build_lora_mm(layer.wkv, cur), layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
        draft_lat = rope(ggml_reshape_3d(ctx0, draft_lat, n_embd_head, 1, n_tokens), inp_pos);
        draft_lat = ggml_reshape_2d(ctx0, draft_lat, n_embd_head, n_tokens); // [512, n_tokens]

        int64_t n_ctx_sel = 0;
        ggml_tensor * k_ctx = nullptr;
        ggml_tensor * k_all = draft_lat;
        if (!is_reserve && il < (int) dfly_step->k_tgt_storage.size() &&
            dfly_step->k_tgt_storage[il] != nullptr && !dfly_step->ctx_cells[il].empty()) {
            n_ctx_sel = (int64_t) dfly_step->ctx_cells[il].size();
            ggml_tensor * inp_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_ctx_sel);
            ggml_set_input(inp_idxs);
            raw_inp->add_i32(inp_idxs, dfly_step->ctx_cells[il].data(), (size_t) n_ctx_sel);

            k_ctx = dfly41_gather_tgt_k(ctx0, dfly_step->k_tgt_storage[il], inp_idxs, n_embd_head);
            k_all = ggml_concat(ctx0, k_ctx, draft_lat, 1); // [512, n_ctx_sel + n_tokens]
        } else if (is_reserve) {
            const int64_t reserve_ctx = std::min<int64_t>(
                    hparams.dflash_target_index_topk > 0 ? hparams.dflash_target_index_topk + 4 : 516,
                    std::max<int64_t>(n_ctx, 516));
            n_ctx_sel = reserve_ctx;
            k_ctx = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_head, n_ctx_sel), 0.0f);
            k_all = ggml_concat(ctx0, k_ctx, draft_lat, 1);
        }
        if (il == src_il && k_ctx != nullptr) {
            k_ctx_src = k_ctx;
        }

        const int64_t n_kv_all = n_ctx_sel + n_tokens;
        ggml_tensor * out = nullptr;
        if (cparams.flash_attn) {
            ggml_tensor * q_fa      = ggml_permute(ctx0, ggml_reshape_4d(ctx0, q, n_embd_head, n_head, n_tokens, 1), 0, 2, 1, 3);
            ggml_tensor * k_all_f16 = ggml_cast(ctx0, ggml_reshape_4d(ctx0, k_all, n_embd_head, n_kv_all, 1, 1), GGML_TYPE_F16);
            ggml_tensor * kq_mask   = nullptr;
            if (hparams.dflash_causal && n_tokens > 1) {
                const int64_t n_tok_pad = GGML_PAD(n_tokens, 64);
                kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F16, n_kv_all, n_tok_pad, 1, 1);
                ggml_set_input(kq_mask);
                std::vector<ggml_fp16_t> mask_f16((size_t) n_kv_all * n_tok_pad, ggml_fp32_to_fp16(0.0f));
                const ggml_fp16_t neg_inf_h = ggml_fp32_to_fp16(-INFINITY);
                for (int64_t qi = 0; qi < n_tokens; ++qi) {
                    for (int64_t ki = qi + 1; ki < n_tokens; ++ki) {
                        mask_f16[(size_t) qi * n_kv_all + (size_t) (n_ctx_sel + ki)] = neg_inf_h;
                    }
                }
                raw_inp->add_f16(kq_mask, mask_f16.data(), mask_f16.size());
            }
            ggml_tensor * fa = ggml_flash_attn_ext(ctx0, q_fa, k_all_f16, k_all_f16, kq_mask, kq_scale, 0.0f, 0.0f);
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            if (layer.attn_sinks) {
                ggml_flash_attn_ext_set_sinks(fa, layer.attn_sinks);
            }
            // fa is [512, n_head, n_tokens, 1]
            out = ggml_reshape_3d(ctx0, fa, n_embd_head, n_head, n_tokens);
        } else {
            ggml_tensor * q_perm   = ggml_permute(ctx0, q, 0, 2, 1, 3); // [512, n_tokens, n_head]
            ggml_tensor * k_all_3d = ggml_reshape_3d(ctx0, k_all, n_embd_head, n_kv_all, 1);
            ggml_tensor * kq       = ggml_mul_mat(ctx0, k_all_3d, q_perm); // [n_kv_all, n_tokens, n_head]

            ggml_tensor * kq_mask = nullptr;
            if (hparams.dflash_causal && n_tokens > 1) {
                kq_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_kv_all, n_tokens);
                ggml_set_input(kq_mask);
                std::vector<float> mask_data((size_t) n_kv_all * n_tokens, 0.0f);
                for (int64_t qi = 0; qi < n_tokens; ++qi) {
                    for (int64_t ki = qi + 1; ki < n_tokens; ++ki) {
                        mask_data[(size_t) qi * n_kv_all + (size_t) (n_ctx_sel + ki)] = -INFINITY;
                    }
                }
                raw_inp->add_f32(kq_mask, mask_data.data(), mask_data.size());
            }
            kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, 0.0f);
            if (layer.attn_sinks) {
                ggml_soft_max_add_sinks(kq, layer.attn_sinks);
            }
            ggml_tensor * v_t = ggml_cont(ctx0, ggml_transpose(ctx0, k_all_3d)); // [n_kv_all, 512, 1]
            out = ggml_cont(ctx0, ggml_permute(ctx0, ggml_mul_mat(ctx0, v_t, kq), 0, 2, 1, 3)); // [512, n_head, n_tokens]
        }

        // Inverse RoPE + grouped wo_a -> wo_b (exact DeepSeek-V4.1 output projection)
        out = derope(out, inp_pos);
        out = ggml_permute(ctx0, ggml_reshape_3d(ctx0, out, n_head / n_groups * n_embd_head, n_groups, n_tokens), 0, 2, 1, 3);
        ggml_tensor * oa = build_lora_mm(layer.wo_a, out);
        oa = ggml_cont_2d(ctx0, ggml_permute(ctx0, oa, 0, 2, 1, 3), o_lora_rank * n_groups, n_tokens);
        cur = build_lora_mm(layer.wo_b, oa);

        inpL = dfly41_build_hc_post(*this, cur, residual, attn_hc.post, attn_hc.comb, il);

        // --- Staggered mHC pre-FFN (collapses with `attn_hc.pre`) ---
        residual = inpL;
        dfly41_hc_mix ffn_hc = dfly41_build_hc_mix(*this, residual, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        ggml_tensor * ffn_in = dfly41_build_hc_collapse(*this, residual, attn_hc.pre, il);
        cur = build_norm(ffn_in, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm && n_expert_used > 1,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp,   nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        inpL = dfly41_build_hc_post(*this, cur, residual, ffn_hc.post, ffn_hc.comb, il);
        collapsed = dfly41_build_hc_collapse(*this, inpL, ffn_hc.pre, il);
    }

    ggml_tensor * out_h = build_norm(collapsed, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(out_h, "dfly_backbone_norm", -1);

    if (n_draft <= 0) {
        res->t_embd = out_h;
        ggml_build_forward_expand(gf, out_h);
        res->add_input(std::move(raw_inp));
        return;
    }

    // =========================================================================
    // UNROLLED HiddenStatesCorrection + DSV41AttentiveCorrection + GPU Argmax
    // =========================================================================
    const int64_t n_vocab = (int64_t) model.vocab.n_tokens();

    ggml_tensor * e_anchor      = ggml_cont(ctx0, ggml_view_2d(ctx0, raw_emb, n_embd, 1, raw_emb->nb[1], 0));
    ggml_tensor * h_norm_all    = build_norm(out_h, model.dfly_hc_hnorm, nullptr, LLM_NORM_RMS, -1);
    ggml_tensor * e_anchor_norm = build_norm(e_anchor, model.dfly_hc_enorm, nullptr, LLM_NORM_RMS, -1);

    // Precompute shared context K/V (already YaRN-rotated from target layer 20) and transposed rel_bias ONCE
    ggml_tensor * k_ctx_f16 = nullptr;
    ggml_tensor * k_ctx_3d  = nullptr;
    ggml_tensor * v_ct      = nullptr;
    if (k_ctx_src != nullptr) {
        if (cparams.flash_attn) {
            k_ctx_f16 = ggml_cast(ctx0, ggml_reshape_4d(ctx0, k_ctx_src, n_embd_head, k_ctx_src->ne[1], 1, 1), GGML_TYPE_F16);
        } else {
            k_ctx_3d = ggml_reshape_3d(ctx0, k_ctx_src, n_embd_head, k_ctx_src->ne[1], 1);
            v_ct     = ggml_cont(ctx0, ggml_transpose(ctx0, k_ctx_3d)); // [n_ctx_sel, 512, 1]
        }
    }
    ggml_tensor * rb_t = model.dfly_hc_attn_block_rel_b
        ? ggml_cont(ctx0, ggml_transpose(ctx0, model.dfly_hc_attn_block_rel_b)) // [n_head, 16]
        : nullptr;

    // Optional batched base lm_head + top-K candidate rerank
    ggml_tensor * top_cand_ids = nullptr;
    if (topk_lm > 0 && topk_lm < (int32_t) n_vocab) {
        ggml_tensor * h_tail = ggml_cont(ctx0, ggml_view_2d(ctx0, out_h, n_embd, n_draft, out_h->nb[1], out_h->nb[1]));
        ggml_tensor * base_logits = build_lora_mm(lm_head, h_tail);
        if (!model.d2t && base_logits->ne[0] > n_vocab) {
            base_logits = ggml_cont(ctx0, ggml_view_2d(ctx0, base_logits, n_vocab, n_draft, base_logits->nb[1], 0));
        }
        top_cand_ids = ggml_top_k(ctx0, base_logits, topk_lm);
    }

    auto make_pos_1 = [&](int32_t pos_val) -> ggml_tensor * {
        ggml_tensor * p = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 1);
        ggml_set_input(p);
        raw_inp->add_i32(p, &pos_val, 1);
        return p;
    };

    // Slot 0: anchor block key blk_k[0] (RoPE at anchor_pos)
    ggml_tensor * blk_all = nullptr;
    if (model.dfly_hc_attn_kv_in) {
        ggml_tensor * h0_norm = ggml_cont(ctx0, ggml_view_2d(ctx0, h_norm_all, n_embd, 1, h_norm_all->nb[1], 0));
        ggml_tensor * inp0    = ggml_concat(ctx0, h0_norm, e_anchor_norm, 0);
        ggml_tensor * pos0    = make_pos_1(anchor_pos);
        ggml_tensor * blk0    = build_norm(build_lora_mm(model.dfly_hc_attn_kv_in, inp0), model.dfly_hc_attn_kv_a_norm, nullptr, LLM_NORM_RMS, -1);
        blk0 = rope(ggml_reshape_3d(ctx0, blk0, n_embd_head, 1, 1), pos0);
        blk_all = ggml_reshape_2d(ctx0, blk0, n_embd_head, 1); // [512, 1]
    }

    ggml_tensor * prev_tok_t  = nullptr;
    ggml_tensor * draft_toks  = nullptr;
    ggml_tensor * draft_probs = nullptr;

    for (int32_t j = 1; j <= n_draft; ++j) {
        ggml_tensor * h_j      = ggml_cont(ctx0, ggml_view_2d(ctx0, out_h,      n_embd, 1, out_h->nb[1],      (size_t) j * out_h->nb[1]));
        ggml_tensor * h_j_norm = ggml_cont(ctx0, ggml_view_2d(ctx0, h_norm_all, n_embd, 1, h_norm_all->nb[1], (size_t) j * h_norm_all->nb[1]));

        ggml_tensor * e_j_norm = nullptr;
        if (j == 1) {
            e_j_norm = e_anchor_norm;
        } else {
            ggml_tensor * prev_e = ggml_get_rows(ctx0, tok_embd, prev_tok_t);
            e_j_norm = build_norm(prev_e, model.dfly_hc_enorm, nullptr, LLM_NORM_RMS, -1);
        }

        ggml_tensor * inp   = ggml_concat(ctx0, h_j_norm, e_j_norm, 0); // [2*n_embd, 1]
        ggml_tensor * pos_j = make_pos_1(anchor_pos + j);

        // Append slot j's RoPE block key to blk_all -> [512, j + 1]
        if (model.dfly_hc_attn_kv_in && blk_all != nullptr) {
            ggml_tensor * blk_k_j = build_norm(build_lora_mm(model.dfly_hc_attn_kv_in, inp), model.dfly_hc_attn_kv_a_norm, nullptr, LLM_NORM_RMS, -1);
            blk_k_j = rope(ggml_reshape_3d(ctx0, blk_k_j, n_embd_head, 1, 1), pos_j);
            blk_all = ggml_concat(ctx0, blk_all, ggml_reshape_2d(ctx0, blk_k_j, n_embd_head, 1), 1);
        }

        // 1. SwiGLU hidden states correction delta (contiguous gate + up -> swiglu_split unlocks fused MUL_MAT_GATE_UP_SWIGLU)
        ggml_tensor * g_raw = build_lora_mm(model.dfly_hc_gate, inp);
        ggml_tensor * u_raw = build_lora_mm(model.dfly_hc_up, inp);
        ggml_tensor * delta = build_lora_mm(model.dfly_hc_down, ggml_swiglu_split(ctx0, g_raw, u_raw)); // [n_embd, 1]

        // 2. DSV41AttentiveCorrection (RoPE Q -> context latent attn + gated causal block prefix -> inverse RoPE -> grouped wo_a -> wo_b)
        if (model.dfly_hc_attn_q_in) {
            ggml_tensor * qr = build_norm(build_lora_mm(model.dfly_hc_attn_q_in, inp), model.dfly_hc_attn_q_a_norm, nullptr, LLM_NORM_RMS, -1);
            ggml_tensor * q  = ggml_reshape_3d(ctx0, build_lora_mm(model.dfly_hc_attn_q_b, qr), n_embd_head, n_head, 1);
            q = rope(q, pos_j); // [512, 64, 1]
            ggml_tensor * q_perm = ggml_permute(ctx0, q, 0, 2, 1, 3); // [512, 1, 64]

            ggml_tensor * read = nullptr; // [512, 1, n_head]
            if (k_ctx_f16 != nullptr) {
                ggml_tensor * q_fa = ggml_permute(ctx0, ggml_reshape_4d(ctx0, q, n_embd_head, n_head, 1, 1), 0, 2, 1, 3);
                ggml_tensor * fa   = ggml_flash_attn_ext(ctx0, q_fa, k_ctx_f16, k_ctx_f16, nullptr, kq_scale, 0.0f, 0.0f);
                ggml_prec_set_acc(fa, GGML_PREC_F32);
                if (model.dfly_hc_attn_sinks) {
                    ggml_flash_attn_ext_set_sinks(fa, model.dfly_hc_attn_sinks);
                }
                // fa is [512, n_head, 1, 1] -> reshape to [512, 1, n_head]
                read = ggml_reshape_3d(ctx0, fa, n_embd_head, 1, n_head);
            } else if (k_ctx_3d != nullptr && v_ct != nullptr) {
                ggml_tensor * kq_c = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, k_ctx_3d, q_perm), nullptr, kq_scale, 0.0f);
                if (model.dfly_hc_attn_sinks) {
                    ggml_soft_max_add_sinks(kq_c, model.dfly_hc_attn_sinks);
                }
                read = ggml_mul_mat(ctx0, v_ct, kq_c); // [512, 1, n_head]
            }

            if (blk_all != nullptr && model.dfly_hc_attn_block_gate) {
                const int64_t n_blk  = (int64_t) j + 1;
                ggml_tensor * blk_3d = ggml_reshape_3d(ctx0, blk_all, n_embd_head, n_blk, 1);
                ggml_tensor * kq_b   = ggml_mul_mat(ctx0, blk_3d, q_perm); // [n_blk, 1, n_head]

                ggml_tensor * rel_mask = nullptr;
                if (rb_t != nullptr) {
                    ggml_tensor * inp_back = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_blk);
                    ggml_set_input(inp_back);
                    std::vector<int32_t> back_idxs((size_t) n_blk);
                    for (int32_t k = 0; k < (int32_t) n_blk; ++k) {
                        back_idxs[(size_t) k] = j - k;
                    }
                    raw_inp->add_i32(inp_back, back_idxs.data(), (size_t) n_blk);

                    ggml_tensor * rb_sel = ggml_get_rows(ctx0, rb_t, inp_back); // [n_head, n_blk]
                    rel_mask = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, rb_sel)), n_blk, 1, n_head);
                }

                kq_b = ggml_soft_max_ext(ctx0, kq_b, rel_mask, kq_scale, 0.0f);
                if (model.dfly_hc_attn_block_sink) {
                    ggml_soft_max_add_sinks(kq_b, model.dfly_hc_attn_block_sink);
                }

                ggml_tensor * v_bt   = ggml_cont(ctx0, ggml_transpose(ctx0, blk_3d));
                ggml_tensor * read_b = ggml_mul_mat(ctx0, v_bt, kq_b); // [512, 1, n_head]

                ggml_tensor * gate_lin = ggml_reshape_2d(ctx0, build_lora_mm(model.dfly_hc_attn_block_gate, inp), 1, n_head);
                if (model.dfly_hc_attn_block_gate_b) {
                    ggml_tensor * gb = ggml_cont(ctx0, ggml_view_2d(ctx0, model.dfly_hc_attn_block_gate_b,
                            1, n_head, model.dfly_hc_attn_block_gate_b->nb[1],
                            (size_t) j * model.dfly_hc_attn_block_gate_b->nb[0]));
                    gate_lin = ggml_add(ctx0, gate_lin, gb);
                }
                ggml_tensor * gate = ggml_reshape_3d(ctx0, ggml_tanh(ctx0, gate_lin), 1, 1, n_head);
                read_b = ggml_mul(ctx0, read_b, gate);

                read = read ? ggml_add(ctx0, read, read_b) : read_b;
            }

            if (read != nullptr && model.dfly_hc_attn_o_a && model.dfly_hc_attn_o_b) {
                // read is [512, 1, n_head] -> reshape to [512, n_head, 1] -> inverse RoPE -> grouped wo_a -> wo_b
                ggml_tensor * r_out = ggml_reshape_3d(ctx0, read, n_embd_head, n_head, 1);
                r_out = derope(r_out, pos_j);
                r_out = ggml_permute(ctx0, ggml_reshape_3d(ctx0, r_out, n_head / n_groups * n_embd_head, n_groups, 1), 0, 2, 1, 3);
                ggml_tensor * oa = build_lora_mm(model.dfly_hc_attn_o_a, r_out);
                oa = ggml_cont_2d(ctx0, ggml_permute(ctx0, oa, 0, 2, 1, 3), o_lora_rank * n_groups, 1);
                delta = ggml_add(ctx0, delta, build_lora_mm(model.dfly_hc_attn_o_b, oa));
            }
        }

        ggml_tensor * h_corr = ggml_add(ctx0, h_j, delta);

        ggml_tensor * tok_j  = nullptr;
        ggml_tensor * prob_j = nullptr;
        if (top_cand_ids != nullptr) {
            ggml_tensor * cand_ids   = ggml_cont(ctx0, ggml_view_1d(ctx0, top_cand_ids, topk_lm, (size_t) (j - 1) * top_cand_ids->nb[1]));
            ggml_tensor * w_sub      = ggml_get_rows(ctx0, lm_head, cand_ids);
            ggml_tensor * sub_logits = ggml_mul_mat(ctx0, w_sub, h_corr);
            ggml_tensor * best_local = ggml_argmax(ctx0, sub_logits);
            if (need_probs) {
                ggml_tensor * sub_probs = ggml_soft_max(ctx0, sub_logits);
                prob_j = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, sub_probs, 1, topk_lm), best_local), 1);
            }
            ggml_tensor * cand_f32   = ggml_cast(ctx0, ggml_reshape_2d(ctx0, cand_ids, 1, topk_lm), GGML_TYPE_F32);
            tok_j = ggml_reshape_1d(ctx0, ggml_cast(ctx0, ggml_get_rows(ctx0, cand_f32, best_local), GGML_TYPE_I32), 1);
        } else {
            ggml_tensor * logits = build_lora_mm(lm_head, h_corr);
            if (!model.d2t && logits->ne[0] > n_vocab) {
                logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, n_vocab, 1, logits->nb[1], 0));
            }
            tok_j = ggml_argmax(ctx0, logits);
            if (need_probs) {
                ggml_tensor * probs = ggml_soft_max(ctx0, logits);
                prob_j = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, probs, 1, probs->ne[0]), tok_j), 1);
            }
        }

        prev_tok_t  = tok_j;
        draft_toks  = draft_toks  ? ggml_concat(ctx0, draft_toks,  tok_j,  0) : tok_j;
        if (prob_j) {
            draft_probs = draft_probs ? ggml_concat(ctx0, draft_probs, prob_j, 0) : prob_j;
        }
    }

    cb(draft_toks, "dfly_draft_toks", -1);
    ggml_set_output(draft_toks);
    res->t_h_nextn = draft_toks;
    ggml_build_forward_expand(gf, draft_toks);

    if (draft_probs) {
        cb(draft_probs, "dfly_draft_probs", -1);
        ggml_set_output(draft_probs);
        res->t_logits = draft_probs;
        ggml_build_forward_expand(gf, draft_probs);
    }

    res->add_input(std::move(raw_inp));
}
