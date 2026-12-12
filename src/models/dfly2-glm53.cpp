#include "models.h"

#include "llama-impl.h"

#include <cmath>
#include <cstring>

// GLM-5.3-Flash DFly2 (DFlyGlm53DraftModel):
//   - Zero extra draft KV cache: reads ctx_tgt's cached MLA latents for target_kv_layers [35, 39, 43]
//     at the top-2048 sparse indexer positions of row (anchor - 1).
//   - Backbone (mode 0, n_tokens = block_size = 6):
//       MTPFusion (slot0) -> mHC init (hc_mult=4) -> 3x (mHC + NoPE MLA + 128-expert MoE + shared expert)
//       -> mHC mean -> final_norm -> t_embd [n_embd, block_size]
//   - Slot-by-slot HiddenStatesCorrection + AttentiveCorrection (mode 1, n_tokens = 1):
//       slot 0: computes blk_k[0] from [norm(h_0); norm(E(anchor))] -> t_h_nextn [kv_lora_rank, 1]
//       slot j (1..5): computes blk_k[j] -> t_h_nextn, SwiGLU delta + AttentiveCorrection
//       (context MLA over target layer 43 + gated causal block prefix over blk_k[0..j] with rel_bias & sink)
//       -> shared target lm_head -> t_logits [n_vocab, 1]

void llama_model_dflash::load_hparams_dfly2_glm53(llama_model_loader & ml) {
    {
        uint32_t mask_u = 0;
        if (ml.get_key(LLM_KV_DFLASH_MASK_TOKEN_ID, mask_u, false)) {
            hparams.dflash_mask_token_id = (int32_t) mask_u;
        }
    }
    ml.get_key(LLM_KV_DFLASH_CAUSAL,               hparams.dflash_causal,               false);
    ml.get_key(LLM_KV_DFLASH_TARGET_INDEX_TOPK,    hparams.dflash_target_index_topk,    false);
    ml.get_key(LLM_KV_DFLASH_HC_INTERMEDIATE_SIZE, hparams.dflash_hc_intermediate_size, false);
    {
        uint32_t src_u = 0;
        if (ml.get_key(LLM_KV_DFLASH_HC_SOURCE_LAYER, src_u, false)) {
            hparams.dflash_hc_source_layer = (int32_t) src_u;
        }
    }

    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);

    hparams.n_embd_head_v_full = hparams.n_lora_kv;

    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,               hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, hparams.dsv4_hc_sinkhorn_iters);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,             hparams.dsv4_hc_eps);
    GGML_ASSERT(hparams.dsv4_hc_mult == 4 && "DFly2 GLM-5.3 requires hc_mult == 4");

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
            throw std::runtime_error("DFly2 GLM-5.3 missing expert_feed_forward_length");
        }
    }
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm,  false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func,   false);
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    }
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP,   hparams.swiglu_clamp_exp,   hparams.n_layer_all, false);
    if (!ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_SHEXP, hparams.swiglu_clamp_shexp, hparams.n_layer_all, false)) {
        hparams.swiglu_clamp_shexp = hparams.swiglu_clamp_exp;
    }

    if (hparams.dflash_hc_intermediate_size == 0) {
        hparams.dflash_hc_intermediate_size = hparams.n_embd;
    }
    if (hparams.dflash_hc_source_layer < 0) {
        hparams.dflash_hc_source_layer = (int32_t) hparams.n_layer() - 1;
    }

    LLAMA_LOG_INFO("%s: DFly2 GLM-5.3-Flash loaded (layers=%u, block_size=%u, mask_id=%d, topk=%u, target_kv_layers=%u, ZERO extra KV cache)\n",
            __func__, hparams.n_layer(), hparams.dflash_block_size, hparams.dflash_mask_token_id,
            hparams.dflash_target_index_topk, hparams.n_dflash_target_kv_layers);
}

void llama_model_dflash::load_tensors_dfly2_glm53() {
    LLAMA_LOAD_LOCALS;

    const int64_t hc               = hparams.dsv4_hc_mult;
    const int64_t hc_mix_dim       = (2 + hc) * hc;
    const int64_t q_lora_rank      = hparams.n_lora_q;
    const int64_t kv_lora_rank     = hparams.n_lora_kv;
    const int64_t qk_nope_head_dim = hparams.n_embd_head_k_mla();
    const int64_t v_head_dim       = hparams.n_embd_head_v_mla();
    const int64_t hc_inter         = hparams.dflash_hc_intermediate_size;

    // MTP fusion (slot0)
    dfly_mtp_enorm   = create_tensor(tn(LLM_TENSOR_DFLY_MTP_ENORM,   "weight"), { n_embd },            TENSOR_NOT_REQUIRED);
    dfly_mtp_hnorm   = create_tensor(tn(LLM_TENSOR_DFLY_MTP_HNORM,   "weight"), { n_embd },            TENSOR_NOT_REQUIRED);
    dfly_mtp_eh_proj = create_tensor(tn(LLM_TENSOR_DFLY_MTP_EH_PROJ, "weight"), { 2 * n_embd, n_embd },TENSOR_NOT_REQUIRED);
    dfly_mtp_gate    = create_tensor(tn(LLM_TENSOR_DFLY_MTP_GATE,    "weight"), { n_embd },            TENSOR_NOT_REQUIRED);

    // HiddenStatesCorrection + AttentiveCorrection
    dfly_hc_hnorm = create_tensor(tn(LLM_TENSOR_DFLY_HC_HNORM, "weight"), { n_embd },              TENSOR_NOT_REQUIRED);
    dfly_hc_enorm = create_tensor(tn(LLM_TENSOR_DFLY_HC_ENORM, "weight"), { n_embd },              TENSOR_NOT_REQUIRED);
    dfly_hc_gate  = create_tensor(tn(LLM_TENSOR_DFLY_HC_GATE,  "weight"), { 2 * n_embd, hc_inter },TENSOR_NOT_REQUIRED);
    dfly_hc_up    = create_tensor(tn(LLM_TENSOR_DFLY_HC_UP,    "weight"), { 2 * n_embd, hc_inter },TENSOR_NOT_REQUIRED);
    dfly_hc_down  = create_tensor(tn(LLM_TENSOR_DFLY_HC_DOWN,  "weight"), { hc_inter, n_embd },    TENSOR_NOT_REQUIRED);

    dfly_hc_attn_q_in         = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_Q_IN,            "weight"), { 2 * n_embd, q_lora_rank },          TENSOR_NOT_REQUIRED);
    dfly_hc_attn_q_a_norm     = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_Q_A_NORM,        "weight"), { q_lora_rank },                      TENSOR_NOT_REQUIRED);
    dfly_hc_attn_q_b          = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_Q_B,             "weight"), { q_lora_rank, n_head * qk_nope_head_dim }, TENSOR_NOT_REQUIRED);
    dfly_hc_attn_kv_in        = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_KV_IN,           "weight"), { 2 * n_embd, kv_lora_rank },         TENSOR_NOT_REQUIRED);
    dfly_hc_attn_kv_a_norm    = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_KV_A_NORM,       "weight"), { kv_lora_rank },                     TENSOR_NOT_REQUIRED);
    dfly_hc_attn_k_b          = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_K_B,             "weight"), { qk_nope_head_dim, kv_lora_rank, n_head }, TENSOR_NOT_REQUIRED);
    dfly_hc_attn_v_b          = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_V_B,             "weight"), { kv_lora_rank, v_head_dim, n_head }, TENSOR_NOT_REQUIRED);
    dfly_hc_attn_o            = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_O,               "weight"), { n_head * v_head_dim, n_embd },      TENSOR_NOT_REQUIRED);
    dfly_hc_attn_block_gate   = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_BLOCK_GATE,      "weight"), { 2 * n_embd, n_head },               TENSOR_NOT_REQUIRED);
    dfly_hc_attn_block_gate_b = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_BLOCK_GATE_BIAS, "weight"), { 16, n_head },                       TENSOR_NOT_REQUIRED);
    dfly_hc_attn_block_rel_b  = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_BLOCK_REL_BIAS,  "weight"), { 16, n_head },                       TENSOR_NOT_REQUIRED);
    dfly_hc_attn_block_sink   = create_tensor(tn(LLM_TENSOR_DFLY_HC_ATTN_BLOCK_SINK,      "weight"), { n_head },                           TENSOR_NOT_REQUIRED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);
        layer.ffn_norm  = create_tensor(tn(LLM_TENSOR_FFN_NORM,  "weight", i), { n_embd }, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), { hc * n_embd, hc_mix_dim }, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), { hc_mix_dim }, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), { 3 }, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), { hc * n_embd, hc_mix_dim }, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), { hc_mix_dim }, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), { 3 }, 0);

        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), { q_lora_rank }, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), { kv_lora_rank }, 0);

        layer.wq_a      = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), { n_embd, q_lora_rank }, 0);
        layer.wq_b      = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), { q_lora_rank, n_head * qk_nope_head_dim }, 0);
        layer.wkv_a_mqa = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA, "weight", i), { n_embd, kv_lora_rank }, 0);
        layer.wk_b      = create_tensor(tn(LLM_TENSOR_ATTN_K_B,      "weight", i), { qk_nope_head_dim, kv_lora_rank, n_head }, 0);
        layer.wv_b      = create_tensor(tn(LLM_TENSOR_ATTN_V_B,      "weight", i), { kv_lora_rank, v_head_dim, n_head }, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,      "weight", i), { n_head * v_head_dim, n_embd }, 0);

        const int64_t n_ff_exp        = hparams.n_ff_exp(i);
        const int64_t n_expert_shared = hparams.n_expert_shared;

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), { n_embd, n_expert }, 0);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), { n_expert }, 0);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), { n_embd, n_ff_exp, n_expert }, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), { n_ff_exp, n_embd, n_expert }, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), { n_embd, n_ff_exp, n_expert }, 0);

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), { n_embd, n_ff_exp * n_expert_shared }, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), { n_ff_exp * n_expert_shared, n_embd }, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), { n_embd, n_ff_exp * n_expert_shared }, 0);
    }
}

namespace {

// Copy-only input helper for host-fed DFly2 tensors (h_prev, h_slot, blk_k_prev, ctx_idxs, causal masks, rel_bias idxs)
struct dfly_raw_input : public llm_graph_input_i {
    struct item {
        ggml_tensor * t;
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

static ggml_tensor * dfly_view_1d(ggml_context * ctx0, ggml_tensor * x, int64_t n, int64_t offset) {
    return ggml_view_1d(ctx0, x, n, (size_t) offset * x->nb[0]);
}

static ggml_tensor * dfly_view_2d(ggml_context * ctx0, ggml_tensor * x, int64_t n, int64_t nt, int64_t offset) {
    return ggml_view_2d(ctx0, x, n, nt, x->nb[1], (size_t) offset * x->nb[0]);
}

static ggml_tensor * dfly_hc_affine(ggml_context * ctx0, ggml_tensor * x, ggml_tensor * scale, ggml_tensor * base) {
    return ggml_add(ctx0, ggml_mul(ctx0, x, scale), base);
}

struct dfly_hc_mix {
    ggml_tensor * pre;
    ggml_tensor * post;
    ggml_tensor * comb;
};

static ggml_tensor * dfly_build_hc_sinkhorn(llm_graph_context & g, ggml_tensor * comb) {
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

static dfly_hc_mix dfly_build_hc_mix(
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

    ggml_tensor * scale_pre  = dfly_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = dfly_view_1d(ctx0, hc_scale, 1, 1);
    ggml_tensor * base_pre   = dfly_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post  = dfly_view_1d(ctx0, hc_base, hc, hc);

    ggml_tensor * pre = dfly_view_2d(ctx0, mixes, hc, nt, 0);
    pre = ggml_scale_bias(ctx0, ggml_sigmoid(ctx0, dfly_hc_affine(ctx0, pre, scale_pre, base_pre)), 1.0f, g.hparams.dsv4_hc_eps);

    ggml_tensor * post = dfly_view_2d(ctx0, mixes, hc, nt, hc);
    post = ggml_scale(ctx0, ggml_sigmoid(ctx0, dfly_hc_affine(ctx0, post, scale_post, base_post)), 2.0f);

    ggml_tensor * comb = nullptr;
    if (g.cparams.fused_dsv4_hc_comb) {
        comb = ggml_dsv4_hc_comb(ctx0, mixes, hc_scale, hc_base, g.hparams.dsv4_hc_eps,
                (int32_t) g.hparams.dsv4_hc_sinkhorn_iters);
        g.res->add_fused_node({ LLM_FUSED_OP_DSV4_HC_COMB, comb, il });
    } else {
        ggml_tensor * scale_comb = dfly_view_1d(ctx0, hc_scale, 1, 2);
        ggml_tensor * base_comb  = dfly_view_1d(ctx0, hc_base, hc * hc, 2 * hc);
        comb = dfly_view_2d(ctx0, mixes, hc * hc, nt, 2 * hc);
        comb = ggml_reshape_3d(ctx0, dfly_hc_affine(ctx0, comb, scale_comb, base_comb), hc, hc, nt);
        comb = dfly_build_hc_sinkhorn(g, comb);
    }

    return { pre, post, comb };
}

static ggml_tensor * dfly_build_hc_collapse(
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

static ggml_tensor * dfly_build_hc_post(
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

static ggml_tensor * dfly_gather_tgt_k(
        ggml_context * ctx0,
        ggml_tensor * k_tgt_storage,
        ggml_tensor * inp_idxs,
        int64_t kv_lora_rank) {
    // k_tgt_storage is [kv_lora_rank, kv_size, n_stream] (1 KV head for MLA)
    const int64_t total_rows = k_tgt_storage->ne[1] * k_tgt_storage->ne[2];
    ggml_tensor * k_2d = ggml_reshape_2d(ctx0, k_tgt_storage, kv_lora_rank, total_rows);
    return ggml_get_rows(ctx0, k_2d, inp_idxs); // [kv_lora_rank, n_ctx_sel] F32
}

} // namespace

llama_model_dflash::graph_dfly2_glm53::graph_dfly2_glm53(const llm_graph_params & params) :
    llm_graph_context(params) {

    const int64_t kv_lora_rank     = hparams.n_lora_kv;
    const int64_t qk_nope_head_dim = hparams.n_embd_head_k_mla();
    const int64_t v_head_dim       = hparams.n_embd_head_v_mla();
    const int64_t hc               = hparams.dsv4_hc_mult;
    const float   kq_scale         = 1.0f / sqrtf((float) qk_nope_head_dim);

    ggml_tensor * tok_embd = get_tok_embd(*this, model);
    ggml_tensor * lm_head  = get_lm_head(*this, model);

    auto raw_inp = std::make_unique<dfly_raw_input>();

    // During sched_reserve (dfly_step == nullptr), reserve worst-case fused backbone + unrolled correction graph
    const bool is_reserve = (dfly_step == nullptr);
    const int32_t n_draft = is_reserve
        ? std::max<int32_t>(0, (int32_t) n_tokens - 1)
        : std::min<int32_t>(dfly_step->n_draft, std::max<int32_t>(0, (int32_t) n_tokens - 1));
    const int32_t topk_lm    = is_reserve ? 0 : dfly_step->topk_lm_head;
    const bool    need_probs = is_reserve || dfly_step->need_probs;

    // =========================================================================
    // SINGLE-GRAPH FUSED DFly2: Backbone + Unrolled Correction Slots + GPU Argmax
    // =========================================================================
    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    res->t_inp_tokens = inp_tokens;
    {
        auto inp_tok = std::make_unique<llm_graph_input_embd>(n_embd);
        inp_tok->tokens = inp_tokens;
        res->add_input(std::move(inp_tok));
    }

    ggml_tensor * raw_emb = ggml_get_rows(ctx0, tok_embd, inp_tokens); // [n_embd, n_tokens]
    ggml_tensor * emb = raw_emb;
    cb(emb, "dfly_inp_embd", -1);

    // MTPFusion (slot0): add gate * eh_proj(enorm(E(x_a)) :: hnorm(h_{a-1})) to slot 0
    if (model.dfly_mtp_eh_proj && (is_reserve || dfly_step->has_h_prev)) {
        ggml_tensor * inp_h_prev = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, 1);
        ggml_set_input(inp_h_prev);
        raw_inp->add_f32(inp_h_prev, is_reserve ? nullptr : dfly_step->h_prev, (size_t) n_embd);

        ggml_tensor * anchor_emb = ggml_cont(ctx0, ggml_view_2d(ctx0, raw_emb, n_embd, 1, raw_emb->nb[1], 0));
        ggml_tensor * en = build_norm(anchor_emb, model.dfly_mtp_enorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * hn = build_norm(inp_h_prev, model.dfly_mtp_hnorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * cat = ggml_concat(ctx0, en, hn, 0); // [2*n_embd, 1]
        ggml_tensor * fused = build_lora_mm(model.dfly_mtp_eh_proj, cat);
        fused = ggml_mul(ctx0, fused, model.dfly_mtp_gate);
        if (n_tokens > 1) {
            fused = ggml_pad_ext(ctx0, fused, 0, 0, 0, n_tokens - 1, 0, 0, 0, 0);
        }
        emb = ggml_add(ctx0, emb, fused);
        cb(emb, "dfly_mtp_fused", -1);
    }

    // Staggered DSV4.1 / AngelSpec mHC: equal copies at first, layer 0 attention reads `emb` directly
    ggml_tensor * collapsed = emb;
    ggml_tensor * inpL = ggml_reshape_3d(ctx0, emb, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);

    const int src_il = hparams.dflash_hc_source_layer >= 0 ? hparams.dflash_hc_source_layer : (int) n_layer - 1;
    ggml_tensor * k_ctx_src = nullptr; // reuse gathered target layer 43 context latents for AttentiveCorrection!

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // --- Staggered mHC pre-attention (mixes on residual; attention runs on `collapsed`) ---
        ggml_tensor * residual = inpL;
        dfly_hc_mix attn_hc = dfly_build_hc_mix(*this, residual, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);
        ggml_tensor * cur = build_norm(collapsed, layer.attn_norm, nullptr, LLM_NORM_RMS, il);

        // --- Absorbed NoPE MLA reading target's cached latent + draft block ---
        ggml_tensor * qr = build_lora_mm(layer.wq_a, cur);
        qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);

        ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
        q = ggml_reshape_3d(ctx0, q, qk_nope_head_dim, n_head, n_tokens);

        // absorb wk_b: [qk_nope, kv_lora, n_head] x [qk_nope, n_tokens, n_head] -> [kv_lora, n_tokens, n_head]
        ggml_tensor * q_abs = build_lora_mm(layer.wk_b, ggml_permute(ctx0, q, 0, 2, 1, 3));

        ggml_tensor * draft_lat = build_lora_mm(layer.wkv_a_mqa, cur);
        draft_lat = build_norm(draft_lat, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il); // [kv_lora, n_tokens]

        int64_t n_ctx_sel = 0;
        ggml_tensor * k_ctx = nullptr;
        ggml_tensor * k_all = draft_lat;
        if (!is_reserve && il < (int) dfly_step->k_tgt_storage.size() &&
            dfly_step->k_tgt_storage[il] != nullptr && !dfly_step->ctx_cells[il].empty()) {
            n_ctx_sel = (int64_t) dfly_step->ctx_cells[il].size();
            ggml_tensor * inp_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_ctx_sel);
            ggml_set_input(inp_idxs);
            raw_inp->add_i32(inp_idxs, dfly_step->ctx_cells[il].data(), (size_t) n_ctx_sel);

            k_ctx = dfly_gather_tgt_k(ctx0, dfly_step->k_tgt_storage[il], inp_idxs, kv_lora_rank);
            k_all = ggml_concat(ctx0, k_ctx, draft_lat, 1); // [kv_lora, n_ctx_sel + n_tokens]
        } else if (is_reserve) {
            const int64_t reserve_ctx = std::min<int64_t>(
                    hparams.dflash_target_index_topk > 0 ? hparams.dflash_target_index_topk + 4 : 2052,
                    std::max<int64_t>(n_ctx, 2052));
            n_ctx_sel = reserve_ctx;
            k_ctx = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kv_lora_rank, n_ctx_sel), 0.0f);
            k_all = ggml_concat(ctx0, k_ctx, draft_lat, 1);
        }
        if (il == src_il && k_ctx != nullptr) {
            k_ctx_src = k_ctx;
        }

        const int64_t n_kv_all = n_ctx_sel + n_tokens;
        ggml_tensor * kqv = nullptr;
        if (cparams.flash_attn) {
            ggml_tensor * k_all_f16 = ggml_cast(ctx0, ggml_reshape_4d(ctx0, k_all, kv_lora_rank, n_kv_all, 1, 1), GGML_TYPE_F16);
            ggml_tensor * q_fa      = ggml_reshape_4d(ctx0, q_abs, kv_lora_rank, n_tokens, n_head, 1);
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
            // fa is [kv_lora, n_head, n_tokens, 1] -> permute to [kv_lora, n_tokens, n_head]
            kqv = ggml_permute(ctx0, fa, 0, 2, 1, 3);
        } else {
            ggml_tensor * k_all_3d = ggml_reshape_3d(ctx0, k_all, kv_lora_rank, n_kv_all, 1);
            ggml_tensor * kq = ggml_mul_mat(ctx0, k_all_3d, q_abs); // [n_kv_all, n_tokens, n_head]

            // Causal mask over [ctx (all visible) | draft (lower triangular when causal)]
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

            ggml_tensor * v_t = ggml_cont(ctx0, ggml_transpose(ctx0, k_all_3d)); // [n_kv_all, kv_lora, 1]
            kqv = ggml_mul_mat(ctx0, v_t, kq);                                   // [kv_lora, n_tokens, n_head]
        }
        kqv = build_lora_mm(layer.wv_b, kqv);                                // [v_head_dim, n_tokens, n_head]
        kqv = ggml_cont_2d(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3), v_head_dim * n_head, n_tokens);
        cur = build_lora_mm(layer.wo, kqv);

        inpL = dfly_build_hc_post(*this, cur, residual, attn_hc.post, attn_hc.comb, il);

        // --- Staggered mHC pre-FFN (mixes on post-attn inpL; FFN collapses with `attn_hc.pre`!) ---
        residual = inpL;
        dfly_hc_mix ffn_hc = dfly_build_hc_mix(*this, residual, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        ggml_tensor * ffn_in = dfly_build_hc_collapse(*this, residual, attn_hc.pre, il);
        cur = build_norm(ffn_in, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp,   nullptr,
                layer.ffn_gate_shexp, nullptr,
                layer.ffn_down_shexp, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        inpL = dfly_build_hc_post(*this, cur, residual, ffn_hc.post, ffn_hc.comb, il);
        collapsed = dfly_build_hc_collapse(*this, inpL, ffn_hc.pre, il);
    }

    // Last layer collapsed the copies with its FFN's mixes -> final_norm
    ggml_tensor * out_h = build_norm(collapsed, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(out_h, "dfly_backbone_norm", -1);

    if (n_draft <= 0) {
        res->t_embd = out_h;
        ggml_build_forward_expand(gf, out_h);
        res->add_input(std::move(raw_inp));
        return;
    }

    // =========================================================================
    // UNROLLED HiddenStatesCorrection + AttentiveCorrection + GPU Argmax (slots 0..n_draft)
    // Zero intermediate GPU->CPU syncs; reuses k_ctx_src from backbone layer `src_il`!
    // =========================================================================
    const int64_t n_vocab = (int64_t) model.vocab.n_tokens();

    ggml_tensor * e_anchor = ggml_cont(ctx0, ggml_view_2d(ctx0, raw_emb, n_embd, 1, raw_emb->nb[1], 0));
    ggml_tensor * h_norm_all = build_norm(out_h, model.dfly_hc_hnorm, nullptr, LLM_NORM_RMS, -1); // [n_embd, n_tokens]

    // Precompute shared context K/V and transposed rel_bias ONCE for all slots 1..n_draft
    ggml_tensor * k_ctx_f16 = nullptr;
    ggml_tensor * k_ctx_3d  = nullptr;
    ggml_tensor * v_ct      = nullptr;
    if (k_ctx_src != nullptr) {
        if (cparams.flash_attn) {
            k_ctx_f16 = ggml_cast(ctx0, ggml_reshape_4d(ctx0, k_ctx_src, kv_lora_rank, k_ctx_src->ne[1], 1, 1), GGML_TYPE_F16);
        } else {
            k_ctx_3d = ggml_reshape_3d(ctx0, k_ctx_src, kv_lora_rank, k_ctx_src->ne[1], 1);
            v_ct     = ggml_cont(ctx0, ggml_transpose(ctx0, k_ctx_3d)); // [n_ctx_sel, kv_lora, 1]
        }
    }
    ggml_tensor * rb_t = model.dfly_hc_attn_block_rel_b
        ? ggml_cont(ctx0, ggml_transpose(ctx0, model.dfly_hc_attn_block_rel_b)) // [n_head, 16]
        : nullptr;

    // Optional batched base lm_head + top-K candidate selection (1 batched GEMM instead of n_draft matvecs)
    ggml_tensor * top_cand_ids = nullptr; // [topk_lm, n_draft] I32
    if (topk_lm > 0 && topk_lm < (int32_t) n_vocab) {
        ggml_tensor * h_tail = ggml_cont(ctx0, ggml_view_2d(ctx0, out_h, n_embd, n_draft, out_h->nb[1], out_h->nb[1]));
        ggml_tensor * base_logits = build_lora_mm(lm_head, h_tail); // [n_vocab_w, n_draft]
        if (!model.d2t && base_logits->ne[0] > n_vocab) {
            base_logits = ggml_cont(ctx0, ggml_view_2d(ctx0, base_logits, n_vocab, n_draft, base_logits->nb[1], 0));
        }
        top_cand_ids = ggml_top_k(ctx0, base_logits, topk_lm); // [topk_lm, n_draft] I32
    }

    ggml_tensor * e_anchor_norm = build_norm(e_anchor, model.dfly_hc_enorm, nullptr, LLM_NORM_RMS, -1);

    // Slot 0: anchor block key blk_k[0]
    ggml_tensor * blk_all = nullptr;
    if (model.dfly_hc_attn_kv_in) {
        ggml_tensor * h0_norm = ggml_cont(ctx0, ggml_view_2d(ctx0, h_norm_all, n_embd, 1, h_norm_all->nb[1], 0));
        ggml_tensor * inp0    = ggml_concat(ctx0, h0_norm, e_anchor_norm, 0);
        blk_all = build_norm(build_lora_mm(model.dfly_hc_attn_kv_in, inp0), model.dfly_hc_attn_kv_a_norm, nullptr, LLM_NORM_RMS, -1); // [kv_lora, 1]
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
            ggml_tensor * prev_e = ggml_get_rows(ctx0, tok_embd, prev_tok_t); // [n_embd, 1]
            e_j_norm = build_norm(prev_e, model.dfly_hc_enorm, nullptr, LLM_NORM_RMS, -1);
        }

        ggml_tensor * inp = ggml_concat(ctx0, h_j_norm, e_j_norm, 0); // [2*n_embd, 1]

        // Append slot j's block key to blk_all -> [kv_lora, j + 1]
        if (model.dfly_hc_attn_kv_in && blk_all != nullptr) {
            ggml_tensor * blk_k_j = build_norm(build_lora_mm(model.dfly_hc_attn_kv_in, inp), model.dfly_hc_attn_kv_a_norm, nullptr, LLM_NORM_RMS, -1);
            blk_all = ggml_concat(ctx0, blk_all, blk_k_j, 1);
        }

        // 1. TreeFlash SwiGLU correction delta (contiguous gate + up -> swiglu_split unlocks fused MUL_MAT_GATE_UP_SWIGLU)
        ggml_tensor * g_raw = build_lora_mm(model.dfly_hc_gate, inp);
        ggml_tensor * u_raw = build_lora_mm(model.dfly_hc_up, inp);
        ggml_tensor * delta = build_lora_mm(model.dfly_hc_down, ggml_swiglu_split(ctx0, g_raw, u_raw)); // [n_embd, 1]

        // 2. AttentiveCorrection (shared context MLA + gated causal block prefix)
        if (model.dfly_hc_attn_q_in) {
            ggml_tensor * qr    = build_norm(build_lora_mm(model.dfly_hc_attn_q_in, inp), model.dfly_hc_attn_q_a_norm, nullptr, LLM_NORM_RMS, -1);
            ggml_tensor * q     = ggml_reshape_3d(ctx0, build_lora_mm(model.dfly_hc_attn_q_b, qr), qk_nope_head_dim, n_head, 1);
            ggml_tensor * q_abs = build_lora_mm(model.dfly_hc_attn_k_b, ggml_permute(ctx0, q, 0, 2, 1, 3)); // [kv_lora, 1, n_head]

            ggml_tensor * read = nullptr;
            if (k_ctx_f16 != nullptr) {
                ggml_tensor * q_fa = ggml_reshape_4d(ctx0, q_abs, kv_lora_rank, 1, n_head, 1);
                ggml_tensor * fa = ggml_flash_attn_ext(ctx0, q_fa, k_ctx_f16, k_ctx_f16, nullptr, kq_scale, 0.0f, 0.0f);
                ggml_prec_set_acc(fa, GGML_PREC_F32);
                read = ggml_reshape_3d(ctx0, fa, kv_lora_rank, 1, n_head);
            } else if (k_ctx_3d != nullptr && v_ct != nullptr) {
                ggml_tensor * kq_c = ggml_soft_max_ext(ctx0, ggml_mul_mat(ctx0, k_ctx_3d, q_abs), nullptr, kq_scale, 0.0f);
                read = ggml_mul_mat(ctx0, v_ct, kq_c); // [kv_lora, 1, n_head]
            }

            if (blk_all != nullptr && model.dfly_hc_attn_block_gate) {
                const int64_t n_blk = (int64_t) j + 1;
                ggml_tensor * blk_3d = ggml_reshape_3d(ctx0, blk_all, kv_lora_rank, n_blk, 1);
                ggml_tensor * kq_b   = ggml_mul_mat(ctx0, blk_3d, q_abs); // [n_blk, 1, n_head]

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
                ggml_tensor * read_b = ggml_mul_mat(ctx0, v_bt, kq_b); // [kv_lora, 1, n_head]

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

            if (read != nullptr) {
                ggml_tensor * v_out = build_lora_mm(model.dfly_hc_attn_v_b, read); // [v_head_dim, 1, n_head]
                v_out = ggml_cont_2d(ctx0, ggml_permute(ctx0, v_out, 0, 2, 1, 3), v_head_dim * n_head, 1);
                delta = ggml_add(ctx0, delta, build_lora_mm(model.dfly_hc_attn_o, v_out));
            }
        }

        ggml_tensor * h_corr = ggml_add(ctx0, h_j, delta); // [n_embd, 1]

        ggml_tensor * tok_j  = nullptr;
        ggml_tensor * prob_j = nullptr;
        if (top_cand_ids != nullptr) {
            // Fast top-K candidate rerank: gather only `topk_lm` rows of lm_head -> dot with h_corr -> GPU argmax (+ optional top-1 prob)
            ggml_tensor * cand_ids   = ggml_cont(ctx0, ggml_view_1d(ctx0, top_cand_ids, topk_lm, (size_t) (j - 1) * top_cand_ids->nb[1]));
            ggml_tensor * w_sub      = ggml_get_rows(ctx0, lm_head, cand_ids); // [n_embd, topk_lm] F32
            ggml_tensor * sub_logits = ggml_mul_mat(ctx0, w_sub, h_corr);      // [topk_lm, 1] F32
            ggml_tensor * best_local = ggml_argmax(ctx0, sub_logits);          // [1] I32
            if (need_probs) {
                ggml_tensor * sub_probs = ggml_soft_max(ctx0, sub_logits);     // [topk_lm, 1] F32
                prob_j = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, sub_probs, 1, topk_lm), best_local), 1);
            }
            ggml_tensor * cand_f32   = ggml_cast(ctx0, ggml_reshape_2d(ctx0, cand_ids, 1, topk_lm), GGML_TYPE_F32);
            tok_j = ggml_reshape_1d(ctx0, ggml_cast(ctx0, ggml_get_rows(ctx0, cand_f32, best_local), GGML_TYPE_I32), 1);
        } else {
            ggml_tensor * logits = build_lora_mm(lm_head, h_corr); // [n_vocab_w, 1]
            if (!model.d2t && logits->ne[0] > n_vocab) {
                logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, n_vocab, 1, logits->nb[1], 0));
            }
            tok_j = ggml_argmax(ctx0, logits); // [1] I32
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
