#include "models.h"

#include "llama-impl.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

// Tencent Hy4-Flash DFly drafter (`general.architecture = "hy_v4_next_dfly"`, e.g. hy4-flash_dfly_Q8_0.gguf):
//   - Zero extra draft KV cache: reads ctx_tgt's cached MLA latents [kv_cmpr(512) | k_pe(64)] for
//     target_kv_layers [25, 29, 33, 37, 41] at the sparse indexer picks (top-2048 when engaged, or full prefix).
//   - Single fused graph (no intermediate GPU->CPU syncs):
//       1. x = E([anchor, MASK x k]); slot 0 MTP fusion:
//          x[0] += (dfly_fusion_eh @ [RMSNorm(E(anchor), f_enorm); RMSNorm(h_target, f_hnorm)]) * f_gate (raw gate, no sigmoid)
//       2. 5 layers (blk.0..4):
//          Hy4-Flash gated MLA with norm_adjacent RoPE (or NeoX-reordered if target uses M-RoPE),
//          attn_sinks, sigmoid(attn_gate(u)), wo, post_attention_norm, residual;
//          dense SwiGLU FFN (ffn_norm -> gate/up/down -> residual, no post-FFN norm).
//          Target cached [kv_cmpr | k_pe] is concatenated read-only in-graph with the w draft block rows.
//       3. hs = RMSNorm(x, output_norm) -> [n_embd, w]
//       4. Unrolled slot-by-slot correction (j = 1..k):
//          prev = (j == 1) ? E(anchor) : E(draft[j-2])
//          c_in = [RMSNorm(hs[j], c_hnorm); RMSNorm(prev, c_enorm)]  (H first, then E)
//          h_corr = hs[j] + c_down(SiLU(c_gate(c_in)) * c_up(c_in))
//          logits = target.output @ h_corr -> GPU argmax -> draft[j-1]
//          conf   = sigmoid(dot(h_corr, dfly_confidence.weight) + dfly_confidence.bias)
//                   (or GPU softmax top-1 prob if confidence head is absent / LLAMA_DFLY_CONF_MODE=softmax)

void llama_model_dflash::load_hparams_dfly2_hy4(llama_model_loader & ml) {
    {
        uint32_t mask_u = 0;
        if (ml.get_key(LLM_KV_TOKENIZER_MASK_ID, mask_u, false) ||
            ml.get_key(LLM_KV_DFLASH_MASK_TOKEN_ID, mask_u, false)) {
            hparams.dflash_mask_token_id = (int32_t) mask_u;
        }
    }

    hparams.dflash_causal = true;
    if (!ml.get_key(LLM_KV_ATTENTION_CAUSAL, hparams.dflash_causal, false)) {
        ml.get_key(LLM_KV_DFLASH_CAUSAL, hparams.dflash_causal, false);
    }

    if (!ml.get_key(LLM_KV_DFLASH_TARGET_INDEX_TOP_K, hparams.dflash_target_index_topk, false)) {
        ml.get_key(LLM_KV_DFLASH_TARGET_INDEX_TOPK, hparams.dflash_target_index_topk, false);
    }

    if (!ml.get_key(LLM_KV_DFLASH_HC_LENGTH, hparams.dflash_hc_intermediate_size, false)) {
        ml.get_key(LLM_KV_DFLASH_HC_INTERMEDIATE_SIZE, hparams.dflash_hc_intermediate_size, false);
    }
    if (hparams.dflash_hc_intermediate_size == 0) {
        hparams.dflash_hc_intermediate_size = hparams.n_embd;
    }

    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hparams.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,      hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,     hparams.n_lora_kv);

    hparams.n_embd_head_v_full = hparams.n_lora_kv;

    bool has_conf = false;
    ml.get_key(LLM_KV_DFLASH_HAS_CONFIDENCE_HEAD, has_conf, false);

    LLAMA_LOG_INFO("%s: Hy4-Flash DFly loaded (layers=%u, block_size=%u, mask_id=%d, causal=%d, topk=%u, hc_len=%u, conf_head=%d, target_kv_layers=%u, ZERO extra KV cache)\n",
            __func__, hparams.n_layer(), hparams.dflash_block_size, hparams.dflash_mask_token_id,
            (int) hparams.dflash_causal, hparams.dflash_target_index_topk,
            hparams.dflash_hc_intermediate_size, (int) has_conf, hparams.n_dflash_target_kv_layers);
}

void llama_model_dflash::load_tensors_dfly2_hy4() {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank       = hparams.n_lora_q;
    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t qk_nope_head_dim  = n_embd_head_k_mla - n_rot;
    const int64_t hc_inter          = hparams.dflash_hc_intermediate_size;

    GGML_ASSERT(qk_nope_head_dim > 0 && "hy_v4_next_dfly requires key_length_mla > rope.dimension_count");

    // Slot-0 MTP fusion
    dfly_mtp_enorm   = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_ENORM, "weight"), { n_embd },            0);
    dfly_mtp_hnorm   = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_HNORM, "weight"), { n_embd },            0);
    dfly_mtp_eh_proj = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_EH,    "weight"), { 2 * n_embd, n_embd }, 0);
    dfly_mtp_gate    = create_tensor(tn(LLM_TENSOR_DFLY_FUSION_GATE,  "weight"), { n_embd },            0);

    // Slot-by-slot SwiGLU hidden correction
    dfly_hc_hnorm = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_HNORM, "weight"), { n_embd },               0);
    dfly_hc_enorm = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_ENORM, "weight"), { n_embd },               0);
    dfly_hc_gate  = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_GATE,  "weight"), { 2 * n_embd, hc_inter }, 0);
    dfly_hc_up    = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_UP,    "weight"), { 2 * n_embd, hc_inter }, 0);
    dfly_hc_down  = create_tensor(tn(LLM_TENSOR_DFLY_CORRECTION_DOWN,  "weight"), { hc_inter, n_embd },     0);

    // Built-in per-slot confidence head (weight is [n_embd, 1] or [n_embd], bias is [1])
    dfly_conf_w = create_tensor(tn(LLM_TENSOR_DFLY_CONFIDENCE, "weight"), { n_embd, 1 }, TENSOR_NOT_REQUIRED);
    dfly_conf_b = create_tensor(tn(LLM_TENSOR_DFLY_CONFIDENCE, "bias"),   { 1 },         TENSOR_NOT_REQUIRED);

    // 5 transformer layers (gated MLA + sinks + post_attention_norm + dense SwiGLU FFN)
    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), { n_embd }, 0);
        layer.wq_a           = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,       "weight", i), { n_embd, q_lora_rank }, 0);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), { q_lora_rank }, 0);
        layer.wq_b           = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,       "weight", i), { q_lora_rank, n_head * n_embd_head_k_mla }, 0);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), { n_embd, kv_lora_rank + n_rot }, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), { kv_lora_rank }, 0);
        layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), { qk_nope_head_dim, kv_lora_rank, n_head }, 0);
        layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), { kv_lora_rank, n_embd_head_v_mla, n_head }, 0);
        layer.attn_sinks     = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,     "weight", i), { n_head }, 0);
        layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), { n_embd, n_head * n_embd_head_v_mla }, 0);
        layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), { n_head * n_embd_head_v_mla, n_embd }, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd }, 0);

        layer.ffn_norm       = create_tensor(tn(LLM_TENSOR_FFN_NORM,       "weight", i), { n_embd }, 0);
        layer.ffn_gate       = create_tensor(tn(LLM_TENSOR_FFN_GATE,       "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_up         = create_tensor(tn(LLM_TENSOR_FFN_UP,         "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down       = create_tensor(tn(LLM_TENSOR_FFN_DOWN,       "weight", i), { n_ff, n_embd }, 0);
    }
}

namespace {

// Copy-only input helper for host-fed Hy4 DFly tensors (positions, h_prev, ctx_idxs, causal masks)
struct dfly_hy4_raw_input : public llm_graph_input_i {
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

// Reorder interleaved norm_adjacent RoPE pairs into NeoX halves when paired with an M-RoPE Hy4-Flash target
// (whose cached k_pe rows were stored in NeoX-reordered layout by hy-v4-flash.cpp).
static ggml_tensor * dfly_hy4_rope_to_neox(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_rot = x->ne[0];
    x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), 2, n_rot / 2, x->ne[1], x->ne[2]);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, x, n_rot, x->ne[2], x->ne[3]);
}

static ggml_tensor * dfly_hy4_gather_tgt_k(
        ggml_context * ctx0,
        ggml_tensor * k_tgt_storage,
        ggml_tensor * inp_idxs,
        int64_t k_dim) {
    // k_tgt_storage is [kv_lora_rank + n_rot, kv_size, n_stream] (1 KV head for MLA; k_dim = 576)
    GGML_ASSERT(k_tgt_storage->ne[0] == k_dim);
    const int64_t total_rows = k_tgt_storage->ne[1] * k_tgt_storage->ne[2];
    ggml_tensor * k_2d = ggml_reshape_2d(ctx0, k_tgt_storage, k_dim, total_rows);
    return ggml_get_rows(ctx0, k_2d, inp_idxs); // [k_dim, n_ctx_sel] F32
}

} // namespace

llama_model_dflash::graph_dfly2_hy4::graph_dfly2_hy4(const llm_graph_params & params) :
    llm_graph_context(params) {

    const int64_t kv_lora_rank       = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla  = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla  = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_rot;
    const int64_t k_dim              = kv_lora_rank + n_rot;
    const float   kq_scale           = 1.0f / sqrtf((float) n_embd_head_k_mla);

    ggml_tensor * tok_embd = get_tok_embd(*this, model);
    ggml_tensor * lm_head  = get_lm_head(*this, model);

    // Match target KV cache k_pe layout: text-only Hy4-Flash stores NORM-adjacent k_pe,
    // while M-RoPE VL Hy4-Flash reorders k_pe via rope_to_neox before IMROPE.
    const llama_model * model_tgt = cparams.ctx_other ? llama_get_model(cparams.ctx_other) : nullptr;
    const bool tgt_mrope = model_tgt != nullptr && model_tgt->hparams.use_mrope();
    const int  eff_rope_type = tgt_mrope ? GGML_ROPE_TYPE_NEOX : GGML_ROPE_TYPE_NORMAL;

    static const bool force_softmax_conf = [] {
        const char * env = std::getenv("LLAMA_DFLY_CONF_MODE");
        return env != nullptr && std::strcmp(env, "softmax") == 0;
    }();
    const bool use_conf_head = !force_softmax_conf && (model.dfly_conf_w != nullptr);

    auto raw_inp = std::make_unique<dfly_hy4_raw_input>();

    // During sched_reserve (dfly_step == nullptr), reserve worst-case fused backbone + unrolled correction graph
    const bool is_reserve = (dfly_step == nullptr);
    const int32_t n_draft = is_reserve
        ? std::max<int32_t>(0, (int32_t) n_tokens - 1)
        : std::min<int32_t>(dfly_step->n_draft, std::max<int32_t>(0, (int32_t) n_tokens - 1));
    const int32_t topk_lm = is_reserve ? 0 : dfly_step->topk_lm_head;

    // =========================================================================
    // SINGLE-GRAPH FUSED HY4 DFLY: Backbone + Unrolled Correction + Argmax/Conf
    // =========================================================================
    ggml_tensor * inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_tokens);
    res->t_inp_tokens = inp_tokens;
    {
        auto inp_tok = std::make_unique<llm_graph_input_embd>(n_embd);
        inp_tok->tokens = inp_tokens;
        res->add_input(std::move(inp_tok));
    }

    // Explicit draft block positions: [a, a + 1, ..., a + w - 1]
    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_pos);
    {
        const int32_t a0 = is_reserve ? 0 : (int32_t) dfly_step->anchor_pos;
        std::vector<int32_t> pos_data((size_t) n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            pos_data[(size_t) i] = a0 + (int32_t) i;
        }
        raw_inp->add_i32(inp_pos, pos_data.data(), (size_t) n_tokens);
    }

    ggml_tensor * raw_emb = ggml_get_rows(ctx0, tok_embd, inp_tokens); // [n_embd, n_tokens]
    ggml_tensor * inpL = raw_emb;
    cb(inpL, "dfly_inp_embd", -1);

    // Slot-0 MTPFusion: x[0] += (dfly_fusion_eh @ [RMSNorm(E(anchor), f_enorm); RMSNorm(h_prev, f_hnorm)]) * f_gate
    // NOTE: raw elementwise multiply by f_gate (NO sigmoid), E first then H.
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
        inpL = ggml_add(ctx0, inpL, fused);
        cb(inpL, "dfly_mtp_fused", -1);
    }

    // 5 Hy4-Flash MLA + dense SwiGLU layers
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // Pre-attention RMSNorm (kept as `u` for attn_gate)
        ggml_tensor * u = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(u, "attn_norm", il);

        // Q projection + Q LoRA norm + split [q_nope(192), q_pe(64)]
        ggml_tensor * qr = build_lora_mm(layer.wq_a, u);
        qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);

        ggml_tensor * q = build_lora_mm(layer.wq_b, qr);
        ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head, n_tokens,
                ggml_row_size(q->type, n_embd_head_k_mla),
                ggml_row_size(q->type, n_embd_head_k_mla) * n_head, 0);
        ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_rot, n_head, n_tokens,
                ggml_row_size(q->type, n_embd_head_k_mla),
                ggml_row_size(q->type, n_embd_head_k_mla) * n_head,
                ggml_row_size(q->type, n_embd_head_qk_nope));

        // Draft KV projection + split [draft_kv_cmpr(512), draft_k_pe(64)]
        ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, u);
        ggml_tensor * draft_kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, k_dim), 0);
        ggml_tensor * draft_k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_rot, 1, n_tokens,
                ggml_row_size(kv_cmpr_pe->type, k_dim),
                ggml_row_size(kv_cmpr_pe->type, k_dim),
                ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

        draft_kv_cmpr = build_norm(draft_kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

        // RoPE at positions a..a+w-1 (freq_base = 10000000.0 from GGUF)
        q_pe       = tgt_mrope ? dfly_hy4_rope_to_neox(ctx0, q_pe)       : ggml_cont(ctx0, q_pe);
        draft_k_pe = tgt_mrope ? dfly_hy4_rope_to_neox(ctx0, draft_k_pe) : ggml_cont(ctx0, draft_k_pe);
        q_pe = ggml_rope_ext(ctx0, q_pe, inp_pos, nullptr, n_rot, eff_rope_type,
                n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        draft_k_pe = ggml_rope_ext(ctx0, draft_k_pe, inp_pos, nullptr, n_rot, eff_rope_type,
                n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);

        // Absorb wk_b into q_nope: [192, 512, 32] x [192, w, 32] -> [512, w, 32]
        ggml_tensor * q_nope_abs = build_lora_mm(layer.wk_b, ggml_permute(ctx0, q_nope, 0, 2, 1, 3));
        ggml_tensor * q_pe_t     = ggml_cont(ctx0, ggml_permute(ctx0, q_pe, 0, 2, 1, 3)); // [64, w, 32]
        ggml_tensor * Qcur       = ggml_concat(ctx0, q_nope_abs, q_pe_t, 0);              // [576, w, 32]

        // Draft K = [draft_kv_cmpr(512) | draft_k_pe(64)] -> [576, w]
        ggml_tensor * draft_k = ggml_concat(ctx0, draft_kv_cmpr,
                ggml_reshape_2d(ctx0, draft_k_pe, n_rot, n_tokens), 0);

        // Read-only gather of target's cached MLA KV latents [576, n_ctx_sel] + concat with draft_k
        int64_t n_ctx_sel = 0;
        ggml_tensor * k_all = draft_k;
        if (!is_reserve && il < (int) dfly_step->k_tgt_storage.size() &&
            dfly_step->k_tgt_storage[il] != nullptr && !dfly_step->ctx_cells[il].empty()) {
            n_ctx_sel = (int64_t) dfly_step->ctx_cells[il].size();
            ggml_tensor * inp_idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_ctx_sel);
            ggml_set_input(inp_idxs);
            raw_inp->add_i32(inp_idxs, dfly_step->ctx_cells[il].data(), (size_t) n_ctx_sel);

            ggml_tensor * k_ctx = dfly_hy4_gather_tgt_k(ctx0, dfly_step->k_tgt_storage[il], inp_idxs, k_dim);
            k_all = ggml_concat(ctx0, k_ctx, draft_k, 1); // [576, n_ctx_sel + w]
        } else if (is_reserve) {
            const int64_t reserve_ctx = std::min<int64_t>(
                    hparams.dflash_target_index_topk > 0 ? (int64_t) hparams.dflash_target_index_topk + 4 : 2052,
                    std::max<int64_t>(n_ctx, 2052));
            n_ctx_sel = reserve_ctx;
            ggml_tensor * k_ctx = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, k_dim, n_ctx_sel), 0.0f);
            k_all = ggml_concat(ctx0, k_ctx, draft_k, 1);
        }

        const int64_t n_kv_all = n_ctx_sel + n_tokens;
        ggml_tensor * kqv = nullptr;
        if (cparams.flash_attn) {
            ggml_tensor * k_all_f16 = ggml_cast(ctx0, ggml_reshape_4d(ctx0, k_all, k_dim, n_kv_all, 1, 1), GGML_TYPE_F16);
            ggml_tensor * v_all_f16 = ggml_view_4d(ctx0, k_all_f16, kv_lora_rank, n_kv_all, 1, 1,
                    k_all_f16->nb[1], k_all_f16->nb[2], k_all_f16->nb[3], 0);
            ggml_tensor * q_fa = ggml_reshape_4d(ctx0, Qcur, k_dim, n_tokens, n_head, 1);

            ggml_tensor * kq_mask = nullptr;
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

            ggml_tensor * fa = ggml_flash_attn_ext(ctx0, q_fa, k_all_f16, v_all_f16, kq_mask, kq_scale, 0.0f, 0.0f);
            ggml_flash_attn_ext_set_sinks(fa, layer.attn_sinks);
            ggml_prec_set_acc(fa, GGML_PREC_F32);
            // fa is [kv_lora, n_head, n_tokens, 1] -> permute to [kv_lora, n_tokens, n_head]
            kqv = ggml_permute(ctx0, fa, 0, 2, 1, 3);
        } else {
            ggml_tensor * k_all_3d = ggml_reshape_3d(ctx0, k_all, k_dim, n_kv_all, 1);
            ggml_tensor * v_all_3d = ggml_view_3d(ctx0, k_all_3d, kv_lora_rank, n_kv_all, 1,
                    k_all_3d->nb[1], k_all_3d->nb[2], 0);
            ggml_tensor * kq = ggml_mul_mat(ctx0, k_all_3d, Qcur); // [n_kv_all, n_tokens, n_head]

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
            ggml_soft_max_add_sinks(kq, layer.attn_sinks);

            ggml_tensor * v_t = ggml_cont(ctx0, ggml_transpose(ctx0, v_all_3d)); // [n_kv_all, kv_lora, 1]
            kqv = ggml_mul_mat(ctx0, v_t, kq);                                   // [kv_lora, n_tokens, n_head]
        }

        // Decompress V latent via wv_b: [512, 256, 32] x [512, w, 32] -> [256, w, 32]
        kqv = build_lora_mm(layer.wv_b, kqv);
        kqv = ggml_cont_2d(ctx0, ggml_permute(ctx0, kqv, 0, 2, 1, 3), n_embd_head_v_mla * n_head, n_tokens); // [8192, w]

        // Gated MLA output: sigmoid(attn_gate(u)) * kqv -> wo -> post_attention_norm -> residual
        ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, u));
        kqv = ggml_mul(ctx0, kqv, gate);

        ggml_tensor * attn_out = build_lora_mm(layer.wo, kqv);
        attn_out = build_norm(attn_out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(attn_out, "attn_out", il);

        inpL = ggml_add(ctx0, inpL, attn_out);

        // Dense SwiGLU FFN (no post-FFN norm)
        ggml_tensor * ffn_in = build_norm(inpL, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * ffn_out = build_ffn(ffn_in,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_out, "ffn_out", il);

        inpL = ggml_add(ctx0, inpL, ffn_out);
        cb(inpL, "l_out", il);
    }

    // Final backbone RMSNorm -> [n_embd, w]
    ggml_tensor * out_h = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(out_h, "dfly_backbone_norm", -1);

    if (n_draft <= 0) {
        res->t_embd = out_h;
        ggml_build_forward_expand(gf, out_h);
        res->add_input(std::move(raw_inp));
        return;
    }

    // =========================================================================
    // UNROLLED SLOT-BY-SLOT CORRECTION + SHARED LM HEAD + CONFIDENCE HEAD
    // =========================================================================
    const int64_t n_vocab = (int64_t) model.vocab.n_tokens();

    ggml_tensor * e_anchor      = ggml_cont(ctx0, ggml_view_2d(ctx0, raw_emb, n_embd, 1, raw_emb->nb[1], 0));
    ggml_tensor * e_anchor_norm = build_norm(e_anchor, model.dfly_hc_enorm, nullptr, LLM_NORM_RMS, -1);
    ggml_tensor * h_norm_all    = build_norm(out_h,    model.dfly_hc_hnorm, nullptr, LLM_NORM_RMS, -1); // [n_embd, w]

    ggml_tensor * conf_w_2d = use_conf_head ? ggml_reshape_2d(ctx0, model.dfly_conf_w, n_embd, 1) : nullptr;

    // Optional batched base lm_head + top-K candidate selection (opt-in via LLAMA_DFLY_TOPK)
    ggml_tensor * top_cand_ids = nullptr; // [topk_lm, n_draft] I32
    if (topk_lm > 0 && topk_lm < (int32_t) n_vocab) {
        ggml_tensor * h_tail = ggml_cont(ctx0, ggml_view_2d(ctx0, out_h, n_embd, n_draft, out_h->nb[1], out_h->nb[1]));
        ggml_tensor * base_logits = build_lora_mm(lm_head, h_tail); // [n_vocab_w, n_draft]
        if (!model.d2t && base_logits->ne[0] > n_vocab) {
            base_logits = ggml_cont(ctx0, ggml_view_2d(ctx0, base_logits, n_vocab, n_draft, base_logits->nb[1], 0));
        }
        top_cand_ids = ggml_top_k(ctx0, base_logits, topk_lm); // [topk_lm, n_draft] I32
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

        // H first, then E (exact match to dfly.cu lines 755-756)
        ggml_tensor * c_in = ggml_concat(ctx0, h_j_norm, e_j_norm, 0); // [2*n_embd, 1]

        ggml_tensor * cg_raw  = build_lora_mm(model.dfly_hc_gate, c_in);
        ggml_tensor * cu_raw  = build_lora_mm(model.dfly_hc_up, c_in);
        ggml_tensor * c_delta = build_lora_mm(model.dfly_hc_down, ggml_swiglu_split(ctx0, cg_raw, cu_raw));
        ggml_tensor * h_corr  = ggml_add(ctx0, h_j, c_delta); // [n_embd, 1]

        ggml_tensor * tok_j  = nullptr;
        ggml_tensor * prob_j = nullptr;
        if (top_cand_ids != nullptr) {
            ggml_tensor * cand_ids   = ggml_cont(ctx0, ggml_view_1d(ctx0, top_cand_ids, topk_lm, (size_t) (j - 1) * top_cand_ids->nb[1]));
            ggml_tensor * w_sub      = ggml_get_rows(ctx0, lm_head, cand_ids); // [n_embd, topk_lm] F32
            ggml_tensor * sub_logits = ggml_mul_mat(ctx0, w_sub, h_corr);      // [topk_lm, 1] F32
            ggml_tensor * best_local = ggml_argmax(ctx0, sub_logits);          // [1] I32
            ggml_tensor * cand_f32   = ggml_cast(ctx0, ggml_reshape_2d(ctx0, cand_ids, 1, topk_lm), GGML_TYPE_F32);
            tok_j = ggml_reshape_1d(ctx0, ggml_cast(ctx0, ggml_get_rows(ctx0, cand_f32, best_local), GGML_TYPE_I32), 1);
            if (!use_conf_head) {
                ggml_tensor * sub_probs = ggml_soft_max(ctx0, sub_logits);
                prob_j = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, sub_probs, 1, topk_lm), best_local), 1);
            }
        } else {
            ggml_tensor * logits = build_lora_mm(lm_head, h_corr); // [n_vocab_w, 1]
            if (!model.d2t && logits->ne[0] > n_vocab) {
                logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, n_vocab, 1, logits->nb[1], 0));
            }
            tok_j = ggml_argmax(ctx0, logits); // [1] I32
            if (!use_conf_head) {
                ggml_tensor * probs = ggml_soft_max(ctx0, logits);
                prob_j = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, probs, 1, probs->ne[0]), tok_j), 1);
            }
        }

        if (use_conf_head) {
            // Built-in confidence head on corrected hidden state: sigmoid(dot(h_corr, conf_w) + conf_b)
            ggml_tensor * conf_z = ggml_mul_mat(ctx0, conf_w_2d, h_corr); // [1, 1]
            if (model.dfly_conf_b != nullptr) {
                conf_z = ggml_add(ctx0, conf_z, model.dfly_conf_b);
            }
            prob_j = ggml_reshape_1d(ctx0, ggml_sigmoid(ctx0, conf_z), 1); // [1] F32
        }

        prev_tok_t  = tok_j;
        draft_toks  = draft_toks  ? ggml_concat(ctx0, draft_toks,  tok_j,  0) : tok_j;
        draft_probs = draft_probs ? ggml_concat(ctx0, draft_probs, prob_j, 0) : prob_j;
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
