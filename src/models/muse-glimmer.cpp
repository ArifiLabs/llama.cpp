#include "models.h"
#include "../llama-kv-cache-iswa.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace {

static bool glimmer_qsa_dense_forced() {
    const char * e = std::getenv("LLAMA_QSA_DENSE");
    return e != nullptr && std::atoi(e) != 0;
}

} // namespace

void llama_model_muse_glimmer::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,    hparams.n_swa);
    ml.get_key(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     hparams.f_final_logit_softcapping, false);
    ml.get_key(LLM_KV_LOGIT_SCALE,                 hparams.f_logit_scale);

    hparams.rope_freq_base_train_swa = hparams.rope_freq_base_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    load_swa_pattern(ml, 4);
    hparams.rope_pattern = hparams.is_swa_impl;

    // Optional Qwen4-style NoPE QSA indexer metadata (e.g. kvmem/qsa-glimmer packed GGUF)
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head, false);
    if (hparams.indexer_n_head > 0) {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
        ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);
        uint32_t kpool = 0;
        for (uint32_t i = 0; i < hparams.n_layer(); ++i) {
            if (!hparams.is_swa(i) && hparams.dsv4_compress_ratios[i] > 0) {
                kpool = std::max(kpool, hparams.dsv4_compress_ratios[i]);
            }
        }
        hparams.indexer_kpool = kpool > 0 ? kpool : 4u;
        if (const char * tk = std::getenv("GLIMMER_QSA_TOPK"); tk != nullptr && std::atoi(tk) > 0) {
            hparams.indexer_top_k = (uint32_t) std::atoi(tk);
        }
    }

    switch (hparams.n_layer()) {
        case 52: type = LLM_TYPE_30B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_muse_glimmer::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        // Pre/post-attention norms (Muse Glimmer's `weight + 1` applied at conversion time).
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Q/K/V/O projections.
        create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        // QK-norm. Weights are synthesized at conversion time to absorb `qk_scale_factor`.
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // Attention output gate: sigmoid(gate) * attn_out before o_proj (same as afmoe).
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);

        // Optional distilled NoPE QSA indexer heads on global layers
        if (!hparams.is_swa(i) && hparams.indexer_head_size > 0) {
            const int64_t d = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", i), {n_embd, d * hparams.indexer_n_head}, TENSOR_NOT_REQUIRED);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", i), {n_embd, d}, TENSOR_NOT_REQUIRED);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", i), {d}, TENSOR_NOT_REQUIRED);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), {d}, TENSOR_NOT_REQUIRED);
        }

        // Pre/post-FFN norms (FFN_PRE_NORM is aliased to LLM_TENSOR_FFN_NORM).
        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Dense FFN (unlike afmoe, no MoE branches).
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
    }

    // EXL3 checkpoints keep HF rotate_half (NEOX) Q/K row layout because the 128-point
    // Hadamard output rotation prevents within-head row interleaving at conversion time.
    if (!layers.empty() && layers[0].wq != nullptr && layers[0].wq->type == GGML_TYPE_EXL3) {
        hparams.rope_type = LLAMA_ROPE_TYPE_NEOX;
    }
}

class llama_model_muse_glimmer::llm_graph_input_pool : public llm_graph_input_i {
public:
    llm_graph_input_pool(
            const llama_kv_cache_iswa_context * mctx_iswa,
            uint32_t kpool,
            uint32_t top_k_eff,
            bool use_qsa_sel,
            bool stride_causal,
            bool decode_all_out) :
        mctx_iswa(mctx_iswa),
        mctx_idx(mctx_iswa->get_idx()),
        kpool(kpool),
        top_k_eff(top_k_eff),
        use_qsa_sel(use_qsa_sel),
        stride_causal(stride_causal),
        decode_all_out(decode_all_out) {}
    virtual ~llm_graph_input_pool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx_idx->set_input_k_idxs(k_idxs, ubatch);
        mctx_iswa->set_input_kpool_incr(pool_idxs, pool_mask, tail_idxs,
                new_pool_idxs, new_pool_pos, new_pool_slots, ubatch, kpool);
        if (!sel_nodes.empty()) {
            const bool stride_ok = stride_causal && decode_all_out &&
                                   ubatch->n_seqs_unq == 1 && ubatch->n_tokens <= 16 &&
                                   pool_mask != nullptr && pool_mask->type == GGML_TYPE_F16;
            const int32_t stride_meta = stride_ok ? (1 | ((int32_t) ubatch->seq_id_unq[0] << 1)) : 0;
            const int32_t stride_pos0 = (ubatch->n_tokens > 0 && ubatch->pos != nullptr) ? (int32_t) ubatch->pos[0] : -1;
            for (ggml_tensor * sel : sel_nodes) {
                sel->op_params[1] = stride_meta;
                sel->op_params[2] = stride_pos0;
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx_iswa = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);
        if (mctx_iswa == nullptr || mctx_iswa->get_idx() == nullptr || !mctx_iswa->has_kpool_cache()) {
            return false;
        }
        mctx_idx = mctx_iswa->get_idx();

        const int64_t cur_n_kv   = mctx_idx->get_n_kv();
        const int64_t cur_n_pool = n_pool(mctx_idx, params.cparams.n_seq_max, kpool);
        const bool want_qsa_sel  = !glimmer_qsa_dense_forced() &&
                                   params.cparams.causal_attn &&
                                   cur_n_pool > (int64_t) (top_k_eff / kpool) + 1;

        bool res = true;
        res &= n_kv              == cur_n_kv;
        res &= pool_idxs->ne[1]  == cur_n_pool;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        res &= use_qsa_sel       == want_qsa_sel;
        res &= decode_all_out    == (params.n_outputs == params.ubatch.n_tokens);
        if (res) {
            const uint32_t n_dirty = mctx_iswa->count_kpool_dirty(params.ubatch, kpool);
            res &= (int64_t) n_dirty <= new_pool_slots->ne[0];
        }
        return res;
    }

    static int64_t n_pool(const llama_kv_cache_context * mctx_idx, uint32_t n_seq_max, uint32_t kpool) {
        return mctx_idx->get_n_kv() / kpool + std::max(n_seq_max, 4u);
    }

    static int64_t n_new_bucket(uint32_t n_dirty) {
        if (n_dirty <= 4)   { return 4; }
        if (n_dirty <= 16)  { return 16; }
        if (n_dirty <= 136) { return 136; }
        return (int64_t) n_dirty;
    }

    ggml_tensor * k_idxs         = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_idxs      = nullptr; // I32 [kpool, n_pool]
    ggml_tensor * pool_mask      = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs      = nullptr; // I32 [kpool, n_tokens]
    ggml_tensor * new_pool_idxs  = nullptr; // I32 [kpool*n_new_cap]
    ggml_tensor * new_pool_pos   = nullptr; // I32 [n_new_cap*n_pos_per_embd]
    ggml_tensor * new_pool_slots = nullptr; // I64 [n_new_cap]

    const llama_kv_cache_iswa_context * mctx_iswa;
    const llama_kv_cache_context      * mctx_idx;
    const uint32_t kpool;
    const uint32_t top_k_eff;
    const bool use_qsa_sel;
    const bool stride_causal;
    const bool decode_all_out;
    int64_t n_kv  = 0;
    int64_t n_sel = 0;
    std::vector<ggml_tensor *> sel_nodes;
};

llama_model_muse_glimmer::llm_graph_input_pool * llama_model_muse_glimmer::graph::build_inp_pool(
        const llama_kv_cache_iswa_context * mctx_iswa,
        uint32_t top_k_eff,
        bool use_qsa_sel) {
    const auto * mctx_idx = mctx_iswa->get_idx();
    const uint32_t kpool  = hparams.indexer_kpool > 0 ? hparams.indexer_kpool : 4u;
    const int64_t  n_pool = llm_graph_input_pool::n_pool(mctx_idx, cparams.n_seq_max, kpool);

    auto inp = std::make_unique<llm_graph_input_pool>(
            mctx_iswa, kpool, top_k_eff, use_qsa_sel, cparams.causal_attn, n_outputs == n_tokens);

    inp->k_idxs    = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->n_kv      = mctx_idx->get_n_kv();
    inp->pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_tokens);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    const uint32_t n_dirty   = mctx_iswa->count_kpool_dirty(ubatch, kpool);
    const int64_t  n_new_cap = llm_graph_input_pool::n_new_bucket(n_dirty);
    inp->new_pool_idxs  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, kpool * n_new_cap);
    inp->new_pool_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_new_cap * hparams.n_pos_per_embd());
    inp->new_pool_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_new_cap);
    ggml_set_input(inp->new_pool_idxs);
    ggml_set_input(inp->new_pool_pos);
    ggml_set_input(inp->new_pool_slots);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, (int64_t) (top_k_eff / kpool));
    inp->n_sel = kpool * n_top_pool + kpool;

    return (llm_graph_input_pool *) res->add_input(std::move(inp));
}

ggml_tensor * llama_model_muse_glimmer::graph::build_qsa_sel(
        const llama_kv_cache_iswa_context * mctx_iswa,
        llm_graph_input_pool * inp_pool,
        ggml_tensor * attn_inp,
        int il) {
    const auto * mctx_idx = mctx_iswa->get_idx();
    const auto & layer    = model.layers[il];

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_pool->kpool;
    const int64_t n_pool  = inp_pool->pool_idxs->ne[1];
    const int64_t n_kv    = inp_pool->n_kv;

    // 1) Write raw NoPE indexer key into kv_idx
    ggml_tensor * k_raw = build_lora_mm(layer.index_k_proj, attn_inp);
    k_raw = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
    cb(k_raw, "indexer_k_raw", il);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, k_raw, inp_pool->k_idxs, il));

    // 2) O(1) incremental mean(kpool) + RMSNorm update into kv_pool (NoPE)
    ggml_tensor * k_lid = mctx_idx->get_k(ctx0, il);
    ggml_tensor * k_lid_2d = ggml_view_2d(ctx0, k_lid, idx_dim, n_kv, k_lid->nb[2], 0);
    const int64_t n_work_pool = inp_pool->new_pool_slots->ne[0];

    ggml_tensor * rows = ggml_get_rows(ctx0, k_lid_2d, inp_pool->new_pool_idxs);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_work_pool);

    ggml_tensor * pooled_work = nullptr;
    for (int64_t j = 0; j < kpool; ++j) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_work_pool, rows->nb[2], j * rows->nb[1]);
        pooled_work = pooled_work ? ggml_add(ctx0, pooled_work, slice) : ggml_cont(ctx0, slice);
    }
    pooled_work = ggml_scale(ctx0, pooled_work, 1.0f / (float) kpool);
    pooled_work = build_norm(pooled_work, layer.index_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(pooled_work, "indexer_pool_k_new", il);

    ggml_tensor * k_pool_raw = mctx_iswa->get_k_pool_raw(il);
    ggml_tensor * k_pool_2d  = ggml_view_2d(ctx0, k_pool_raw, idx_dim, k_pool_raw->ne[1] * k_pool_raw->ne[2], k_pool_raw->nb[1], 0);
    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, k_pool_2d, pooled_work, inp_pool->new_pool_slots));

    // Short prefix (<= top_k tokens): keep kv_idx/kv_pool warm, bypass indexer scoring & use exact dense SDPA
    if (!inp_pool->use_qsa_sel) {
        return nullptr;
    }

    ggml_tensor * pooled = ggml_view_3d(ctx0, k_pool_raw, idx_dim, 1, n_pool, k_pool_raw->nb[1], k_pool_raw->nb[1], 0);
    cb(pooled, "indexer_pool_k", il);

    // 3) Score pooled blocks via native ggml_lightning_indexer (ReLU head sum, NoPE)
    ggml_tensor * q_idx = build_lora_mm(layer.index_q_proj, attn_inp);
    q_idx = ggml_reshape_3d(ctx0, q_idx, idx_dim, n_idx_h, n_tokens);
    q_idx = build_norm(q_idx, layer.index_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(q_idx, "indexer_q", il);

    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f / sqrtf((float) idx_dim));
    ggml_tensor * score   = ggml_lightning_indexer(ctx0, q_idx, pooled, weights, inp_pool->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, (int64_t) (inp_pool->top_k_eff / kpool));
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens]
    cb(top_k, "indexer_top_k", il);

    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    if (cparams.fused_top_k_mask) {
        const bool use_i32_sel = cparams.fused_top_k_indices && cparams.flash_attn &&
                                 (cparams.auto_ftki || n_tokens <= 16 || n_kv >= 2 * inp_pool->n_sel);
        if (use_i32_sel) {
            ggml_tensor * sel = ggml_top_k_indices(ctx0, n_kv, top_k, score, inp_pool->pool_idxs, inp_pool->tail_idxs);
            inp_pool->sel_nodes.push_back(sel);
            res->add_fused_node({LLM_FUSED_OP_TOP_K_INDICES, sel, il});
            cb(sel, "indexer_sel", il);
            return sel;
        }

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_pool->pool_idxs, inp_pool->tail_idxs);
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);
        return sel;
    }

    // Unfused fallback
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_pool->pool_idxs,
            ggml_reshape_1d(ctx0, ggml_cont(ctx0, top_k), n_top_pool * n_tokens));
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool * n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_pool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];

    ggml_tensor * mask_all = ggml_repeat_4d(ctx0, ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1), -INFINITY), n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);
    ggml_tensor * zeros = ggml_repeat_4d(ctx0, ggml_fill(ctx0, ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1), 0.0f), n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k);
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool * n_top_pool, n_tokens);
    ggml_tensor * live_tail = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kpool, n_tokens), 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0);

    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));
    sel = ggml_cont(ctx0, ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0));
    cb(sel, "indexer_sel", il);
    return sel;
}

ggml_tensor * llama_model_muse_glimmer::graph::build_attn_qsa(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * sel,
        int64_t n_sel,
        float kq_scale,
        int il) {
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }
    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_base = inp->mctx->get_base();
    ggml_build_forward_expand(gf, mctx_base->cpy_k(ctx0, k_cur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_base->cpy_v(ctx0, v_cur, inp->get_v_idxs(), il));

    ggml_tensor * k = mctx_base->get_k(ctx0, il);
    ggml_tensor * v = mctx_base->get_v(ctx0, il);

    const int64_t n_stream = k->ne[3];
    GGML_ASSERT((sel->type == GGML_TYPE_I32 || sel->ne[0] == k->ne[2]) && sel->ne[1] % n_stream == 0);
    sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1] / n_stream, 1, n_stream);
    cb(sel, "kq_mask_qsa", il);

    const bool use_qsa_photon_res = cparams.qsa_photon && n_tokens <= 16 &&
                                    inp->self_attn_mask.rows == nullptr &&
                                    cparams.qsa_photon_topk == 0;
    ggml_tensor * full_mask = use_qsa_photon_res ? inp->self_attn_mask.raw : nullptr;
    ggml_tensor * cur = build_attn_mha(q_cur, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale,
            mctx_base->get_k_scale(il), mctx_base->get_v_scale(il), il, full_mask);
    cb(cur, "kqv_out", il);

    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

llama_model_muse_glimmer::graph::graph(const llm_graph_params & params)
    : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Different to f_norm_rms_eps for post-attn / post-FFN norms
    const float post_norm_eps = 1e-8f;

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);
    inpL = build_norm(inpL, nullptr, nullptr, LLM_NORM_RMS, -1);
    cb(inpL, "embd_norm", -1);

    ggml_tensor * inp_pos = build_inp_pos();
    auto * inp_attn = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f / sqrtf(float(n_embd_head));

    // Optional QSA pool inputs shared across all 13 global NoPE layers
    const auto * mctx_iswa = static_cast<const llama_kv_cache_iswa_context *>(mctx);
    llm_graph_input_pool * inp_pool = nullptr;
    if (hparams.indexer_head_size > 0 && hparams.indexer_top_k > 0 &&
        mctx_iswa != nullptr && mctx_iswa->get_idx() != nullptr && mctx_iswa->has_kpool_cache()) {
        bool has_idx_weights = false;
        for (int il = 0; il < n_layer; ++il) {
            if (!hparams.is_swa(il) && model.layers[il].index_q_proj != nullptr && model.layers[il].index_k_proj != nullptr) {
                has_idx_weights = true;
                break;
            }
        }
        if (has_idx_weights) {
            const uint32_t kpool = hparams.indexer_kpool > 0 ? hparams.indexer_kpool : 4u;
            const uint32_t top_k_eff = hparams.indexer_top_k;
            const int64_t n_pool = llm_graph_input_pool::n_pool(mctx_iswa->get_idx(), cparams.n_seq_max, kpool);
            const bool use_qsa_sel = !glimmer_qsa_dense_forced() &&
                                     cparams.causal_attn &&
                                     n_pool > (int64_t) (top_k_eff / kpool) + 1;
            inp_pool = build_inp_pool(mctx_iswa, top_k_eff, use_qsa_sel);
        }
    }

    for (int il = 0; il < n_layer; ++il) {
        // expose per-layer residual for speculative drafts (see LLM_KV_TARGET_LAYERS).
        res->t_layer_inp[il] = inpL;

        ggml_tensor * inpSA = inpL;

        // pre-attention norm (weight+1 folded at conversion time)
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self-attention: attention output gate around SDPA (afmoe.cpp:147-191)
        {
            ggml_tensor * attn_inp = cur;  // save input for gate & QSA indexer computation

            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            // QK-norm. attn_q_norm weight was synthesized at conversion to broadcast
            // qk_scale_factor across head_dim; attn_k_norm is identity (ones).
            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            Qcur = build_rope(Qcur, inp_pos, il);
            cb(Qcur, "Qcur_rope", il);

            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Kcur, "Kcur_rope", il);

            ggml_tensor * sel = nullptr;
            if (inp_pool != nullptr && !hparams.is_swa(il) &&
                model.layers[il].index_q_proj != nullptr && model.layers[il].index_k_proj != nullptr) {
                sel = build_qsa_sel(mctx_iswa, inp_pool, attn_inp, il);
            }

            // SDPA. wo is deferred; the gate goes between attn_out and o_proj.
            if (sel != nullptr) {
                cur = build_attn_qsa(inp_attn, Qcur, Kcur, Vcur, sel, inp_pool->n_sel, kq_scale, il);
            } else {
                cur = build_attn(inp_attn,
                        NULL, NULL,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            }
            cb(cur, "attn_out", il);

            if (il == n_layer - 1 && inp_out_ids) {
                cur      = ggml_get_rows(ctx0, cur,      inp_out_ids);
                attn_inp = ggml_get_rows(ctx0, attn_inp, inp_out_ids);
                inpSA    = ggml_get_rows(ctx0, inpSA,    inp_out_ids);
            }

            // gate = wqkv_gate @ attn_inp (from pre-attn hidden state)
            ggml_tensor * gate = build_lora_mm(model.layers[il].wqkv_gate, attn_inp);
            cb(gate, "attn_gate_proj", il);

            gate = ggml_sigmoid(ctx0, gate);
            cb(gate, "attn_gate_sig", il);
            cur = ggml_mul(ctx0, cur, gate);
            cb(cur, "attn_gated", il);

            cur = build_lora_mm(model.layers[il].wo, cur);
            cb(cur, "attn_o_proj", il);
        }

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].attn_post_norm);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // pre-FFN norm
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // SwiGLU dense FFN
        cur = build_ffn(cur,
                model.layers[il].ffn_up,   NULL,
                model.layers[il].ffn_gate, NULL,
                model.layers[il].ffn_down, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_rms_norm(ctx0, cur, post_norm_eps);
        cur = ggml_mul(ctx0, cur, model.layers[il].ffn_post_norm);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = inpL;

    // final norm
    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head, followed by output multiplier
    cur = build_lora_mm(model.output, cur);
    cur = ggml_scale(ctx0, cur, hparams.f_logit_scale);

    // Final logit tanh softcap (from gemma3.cpp).
    if (hparams.f_final_logit_softcapping) {
        cur = ggml_scale(ctx0, cur, 1.0f / hparams.f_final_logit_softcapping);
        cur = ggml_tanh(ctx0, cur);
        cur = ggml_scale(ctx0, cur, hparams.f_final_logit_softcapping);
    }

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::unique_ptr<llm_graph_context> llama_model_muse_glimmer::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}
