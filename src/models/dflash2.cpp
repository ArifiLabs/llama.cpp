#include "models.h"

#include "llama-impl.h"

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    const bool has_conv_k = hparams.dflash_conv_kernel_size > 0;
    const bool has_conv_g = hparams.dflash_conv_group_size  > 0;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            has_conv_k != has_conv_g) {
        throw std::runtime_error("DFlash2 model is missing selector metadata or has incomplete conv metadata");
    }
    if (n_embd < hparams.dflash_selector_top_k * (hparams.dflash_selector_top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    dflash_selector_prev   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_PREV,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_next   = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT,   "weight"), { rank, n_vocab }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    const int64_t n_depths = (int64_t) hparams.dflash_block_size - 1;
    if (n_depths > 0) {
        dflash_selector_unary_scale = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_UNARY_SCALE, "weight"), { n_depths }, TENSOR_NOT_REQUIRED);
        dflash_selector_corr_scale  = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_CORR_SCALE,  "weight"), { n_depths }, TENSOR_NOT_REQUIRED);
    }

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u, depth_scales = %d\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k,
            (int) (dflash_selector_unary_scale != nullptr || dflash_selector_corr_scale != nullptr));
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeff_all = ggml_view_4d(ctx0, coeffs, 1, n_groups, kernel_size, n_tokens,
            coeffs->nb[0], coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);
    coeff_all = ggml_repeat_4d(ctx0, coeff_all, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);
    if (base_side->type != coeff_all->type) {
        base_side = ggml_cast(ctx0, base_side, coeff_all->type);
    }

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_2d(ctx0, values, hidden_size, n_tokens);

        // Each token stores all taps. Read the selected tap with the token stride.
        ggml_tensor * weight = ggml_view_2d(ctx0, weight_all, hidden_size, n_tokens,
                weight_all->nb[3], tap * weight_all->nb[2]);

        ggml_tensor * term = ggml_mul(ctx0, weight, values);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

ggml_tensor * llama_model_dflash::slice_dflash2_scored(
        llm_graph_context & g,
        ggml_tensor * cur,
        int64_t & out_slot_beg,
        int64_t & out_n_scored) {
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    const int64_t tokens_per_block = (n_blocks > 0 && g.n_tokens % n_blocks == 0) ? (g.n_tokens / n_blocks) : g.n_tokens;
    const int64_t block_size = std::min<int64_t>(tokens_per_block, g.hparams.dflash_block_size);
    const bool    is_dmtp    = g.hparams.dflash_mtp_prefix;
    // D-MTP scores slots [1 .. block_size - 2] (drops anchor slot 0 and unused tail slot block_size - 1 -> -25% LM-head/TOP_K).
    // DFlash2 scores slots [1 .. block_size - 1] (drops anchor slot 0 -> -12.5% LM-head/TOP_K).
    const int64_t n_scored = is_dmtp ? (block_size >= 3 ? block_size - 2 : (block_size == 2 ? 1 : 0))
                                     : (block_size >= 2 ? block_size - 1 : 0);
    if (g.n_outputs == 0 && n_blocks > 0 && n_scored > 0 && n_scored < tokens_per_block) {
        out_slot_beg = 1;
        out_n_scored = n_scored;
        if (n_blocks == 1) {
            return ggml_view_2d(g.ctx0, cur, cur->ne[0], n_scored, cur->nb[1], cur->nb[1]);
        }
        ggml_tensor * cur_3d = ggml_reshape_3d(g.ctx0, cur, cur->ne[0], tokens_per_block, n_blocks);
        ggml_tensor * view   = ggml_view_3d(g.ctx0, cur_3d, cur->ne[0], n_scored, n_blocks,
                cur_3d->nb[1], cur_3d->nb[2], cur_3d->nb[1]);
        return ggml_reshape_2d(g.ctx0, ggml_cont(g.ctx0, view), cur->ne[0], n_scored * n_blocks);
    }
    // During sched_reserve()'s worst-case n_ubatch pass, tokens_per_block >> block_size:
    // keep only block_size scored rows per sequence so lm_head/selector reserve block_size rows instead of n_ubatch.
    if (g.n_outputs > 0 && n_blocks > 0 && block_size > 0 && tokens_per_block > block_size) {
        out_slot_beg = 0;
        out_n_scored = block_size;
        if (n_blocks == 1) {
            return ggml_view_2d(g.ctx0, cur, cur->ne[0], block_size, cur->nb[1], 0);
        }
        ggml_tensor * cur_3d = ggml_reshape_3d(g.ctx0, cur, cur->ne[0], tokens_per_block, n_blocks);
        ggml_tensor * view   = ggml_view_3d(g.ctx0, cur_3d, cur->ne[0], block_size, n_blocks,
                cur_3d->nb[1], cur_3d->nb[2], 0);
        return ggml_reshape_2d(g.ctx0, ggml_cont(g.ctx0, view), cur->ne[0], block_size * n_blocks);
    }
    out_slot_beg = 0;
    out_n_scored = tokens_per_block;
    return cur;
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
void llama_model_dflash::build_dflash2_selector(
        llm_graph_context & g,
        const llama_model & model,
        ggml_tensor * tokens,
        ggml_tensor * embd_scored,
        int64_t slot_beg,
        int64_t n_scored) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    if (n_scored < 0) {
        n_scored = tokens_per_block;
    }
    const int64_t n_logit_rows = n_scored * n_blocks;
    GGML_ASSERT(res->t_logits->ne[1] == n_logit_rows);

    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    ggml_tensor * candidates  = ggml_top_k(ctx0, res->t_logits, top_k);
    ggml_tensor * logits_rows = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_logit_rows);
    ggml_tensor * unary       = ggml_reshape_2d(ctx0,
            ggml_get_rows(ctx0, logits_rows, candidates), top_k, n_logit_rows);
    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, embd_scored ? embd_scored : res->t_embd);

    // Everything below indexes [.., n_scored, n_blocks]: the scored block
    // position (starting at slot_beg) varies fastest, sequences are outer.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, n_scored, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, n_scored, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  n_scored, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        const int64_t loc_beg = beg_pos - slot_beg;
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], loc_beg * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], loc_beg * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], loc_beg * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, gate_bcast);
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (model.dflash_selector_corr_scale) {
            ggml_tensor * c_scale = ggml_reshape_4d(ctx0,
                    ggml_view_1d(ctx0, model.dflash_selector_corr_scale, n_pos,
                            (beg_pos - 1) * model.dflash_selector_corr_scale->nb[0]),
                    1, 1, n_pos, 1);
            score = ggml_mul(ctx0, score, c_scale);
        }
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        if (model.dflash_selector_unary_scale) {
            ggml_tensor * u_scale = ggml_reshape_4d(ctx0,
                    ggml_view_1d(ctx0, model.dflash_selector_unary_scale, n_pos,
                            (beg_pos - 1) * model.dflash_selector_unary_scale->nb[0]),
                    1, 1, n_pos, 1);
            unary_bcast = ggml_mul(ctx0, unary_bcast, u_scale);
        }
        score = ggml_add(ctx0, score, unary_bcast);
        if (hparams.dflash_softcap_post && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f / cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    const bool is_dmtp = hparams.dflash_mtp_prefix;
    if (is_dmtp) {
        // D-MTP block = [A, T1, M1..M6], scored_query_slots = [1..6] predicting [T2..T7].
        // Position 1's predecessor is T1 (slot 1), positions 2..block_size-2 read cand_blk[1..block_size-3].
        if (block_size > 1) {
            ggml_tensor * t1_ids = ggml_cont_1d(ctx0,
                    ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], tokens->nb[0]), n_blocks);
            packed = ggml_concat(ctx0, packed, score_run(1, 1, t1_ids), 1);
        }
        if (block_size > 3) {
            const int64_t n_rest = block_size - 3;
            ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                    ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_rest, n_blocks,
                            cand_blk->nb[1], cand_blk->nb[2], (1 - slot_beg) * cand_blk->nb[1])),
                    top_k * n_rest * n_blocks);
            packed = ggml_concat(ctx0, packed, score_run(2, n_rest, prev_ids), 1);
        }
        if (block_size > 2) {
            // Pad slot block_size-1 with zeros so packed keeps [n_embd, block_size, n_blocks] layout
            ggml_tensor * pad_tail = ggml_fill(ctx0,
                    ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);
            packed = ggml_concat(ctx0, packed, pad_tail, 1);
        }
    } else {
        if (block_size > 1) {
            // Position 1 alone: its predecessor is the anchor token, one id per
            // sequence rather than a candidate set.
            ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                    ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
            packed = ggml_concat(ctx0, packed, score_run(1, 1, anchor_ids), 1);
        }
        if (block_size > 2) {
            ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                    ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                            cand_blk->nb[1], cand_blk->nb[2], (1 - slot_beg) * cand_blk->nb[1])),
                    top_k * (block_size - 2) * n_blocks);
            packed = ggml_concat(ctx0, packed, score_run(2, block_size - 2, prev_ids), 1);
        }
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

void llama_model_dflash::load_tensors_dmtp() {
    LLAMA_LOAD_LOCALS;

    load_tensors_dflash2();

    const int64_t rank = hparams.dflash_mtp_prefix_rank > 0 ? (int64_t) hparams.dflash_mtp_prefix_rank : 256;
    dflash_mtp_prefix_norm = create_tensor(tn(LLM_TENSOR_DFLASH_MTP_PREFIX_NORM, "weight"), { n_embd }, 0);
    dflash_mtp_prefix_down = create_tensor(tn(LLM_TENSOR_DFLASH_MTP_PREFIX_DOWN, "weight"), { n_embd, rank }, 0);
    dflash_mtp_prefix_up   = create_tensor(tn(LLM_TENSOR_DFLASH_MTP_PREFIX_UP,   "weight"), { rank, n_embd }, 0);

    LLAMA_LOG_INFO("%s: D-MTP T1 low-rank linear conditioner rank = %lld, consecutive_mask = %d, mask_token_id = %d\n",
            __func__, (long long) rank, (int) hparams.dflash_consecutive_mask, hparams.dflash_mask_token_id);
}

void llama_model_dflash::load_hparams_qwen4_hc(llama_model_loader & ml) {
    if (ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa, false) && hparams.n_swa > 0) {
        hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
        ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
        hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
        hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    }
    LLAMA_LOG_INFO("%s: Qwen4 HC DFlash backbone: hc_count = %u, hc_low_rank = %u, swa = %u, clip_mlp = %.1f\n",
            __func__, hparams.dsv4_hc_mult, hparams.hc_low_rank, hparams.n_swa, hparams.dflash_clip_mlp_output);
}

void llama_model_dflash::load_tensors_layers_qwen4_hc() {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    // Final HC mixer replaces output_norm
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, 0);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, 0);

    auto load_hc_down_inject = [&](int il, llm_tensor t_merged, llm_tensor t_down, llm_tensor t_inj,
            ggml_tensor *& merged, ggml_tensor *& down, ggml_tensor *& inj) {
        merged = create_tensor(tn(t_merged, "weight", il), { hc_dim, hc_lr + hc }, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
        if (!merged) {
            down = create_tensor(tn(t_down, "weight", il), { hc_dim, hc_lr }, 0);
            inj  = create_tensor(tn(t_inj,  "weight", il), { hc_dim, hc },    0);
        }
    };

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.hc_attn_norm = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM, "weight", i), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up   = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,   "weight", i), { hc_lr, hc_dim }, 0);
        load_hc_down_inject(i, LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);

        layer.hc_ffn_norm  = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,  "weight", i), { n_embd, hc }, TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up    = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,    "weight", i), { hc_lr, hc_dim }, 0);
        load_hc_down_inject(i, LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        layer.wq        = create_tensor(tn(LLM_TENSOR_ATTN_Q,      "weight", i), { n_embd, n_embd_head_k * n_head }, 0);
        layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE,   "weight", i), { n_embd, n_embd_head_k * n_head }, TENSOR_NOT_REQUIRED);
        layer.wk        = create_tensor(tn(LLM_TENSOR_ATTN_K,      "weight", i), { n_embd, n_embd_k_gqa }, 0);
        layer.wv        = create_tensor(tn(LLM_TENSOR_ATTN_V,      "weight", i), { n_embd, n_embd_v_gqa }, 0);
        layer.wo        = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), { n_embd_head_k * n_head, n_embd }, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
    }
}

llama_model_dflash::graph_qwen4_hc::graph_qwen4_hc(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens     = nullptr;
    ggml_tensor * mtp_state      = nullptr;
    ggml_tensor * mtp_state_rows = nullptr;
    const bool has_mtp_dev_rows = hparams.dflash_mtp_prefix && embd_dev_src != nullptr &&
                                  ubatch.data && !ubatch.data->embd_state_row.empty();
    if (has_mtp_dev_rows) {
        inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_tokens);
        res->t_inp_tokens = inp_tokens;

        auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
        inp->tokens = inp_tokens;
        inp->h_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->h_rows);
        ggml_set_name(inp->h_rows, "dmtp_t1_rows");
        mtp_state_rows = inp->h_rows;
        res->add_input(std::move(inp));
    } else if (hparams.dflash_mtp_prefix && ubatch.embd_state) {
        inp_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_tokens);
        res->t_inp_tokens = inp_tokens;

        auto inp = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
        inp->tokens = inp_tokens;
        inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_set_input(inp->h);
        mtp_state = inp->h;
        res->add_input(std::move(inp));
    } else {
        inp_tokens = build_inp_tokens();
    }

    // Anchor-relative SWA window across the whole draft block
    if (use_iswa) {
        inp_attn_iswa->self_attn_mask_swa.block_uniform = true;
    }

    ggml_tensor * inpL = ggml_get_rows(ctx0, get_tok_embd(*this, model), inp_tokens);
    if (model.tok_norm) {
        inpL = build_norm(inpL, model.tok_norm, nullptr, LLM_NORM_RMS, -1);
    }
    if (hparams.f_embedding_scale != 0.0f) {
        inpL = ggml_scale(ctx0, inpL, hparams.f_embedding_scale);
    }

    // D-MTP FrozenT1LowRankResidualConditioner: emb[:, 1] += proj(down_proj(RMSNorm(h_mtp, eps) * norm_w))
    const int64_t n_blocks = ubatch.n_seqs_unq;
    if ((mtp_state || mtp_state_rows) && model.dflash_mtp_prefix_norm && n_blocks > 0 && n_tokens % n_blocks == 0 && (n_tokens / n_blocks) >= 2) {
        const int64_t bsz = n_tokens / n_blocks;
        ggml_tensor * h_t1 = nullptr;
        if (mtp_state_rows) {
            // Each block repeats its ctx_mtp output row index at offset 0 (aligned on all Vulkan/Metal/CUDA devices).
            ggml_tensor * r1 = (n_blocks == 1)
                ? ggml_view_1d(ctx0, mtp_state_rows, 1, 0)
                : ggml_cont_1d(ctx0, ggml_view_2d(ctx0, mtp_state_rows, 1, n_blocks, bsz * mtp_state_rows->nb[0], 0), n_blocks);
            h_t1 = ggml_get_rows(ctx0, embd_dev_src, r1);
        } else {
            h_t1 = ggml_view_3d(ctx0, mtp_state, n_embd, 1, n_blocks,
                    mtp_state->nb[1], bsz * mtp_state->nb[1], mtp_state->nb[1]);
            h_t1 = ggml_cont_2d(ctx0, h_t1, n_embd, n_blocks);
        }

        ggml_tensor * delta = build_norm(h_t1, model.dflash_mtp_prefix_norm, nullptr, LLM_NORM_RMS, -1);
        delta = build_lora_mm(model.dflash_mtp_prefix_down, delta);
        delta = build_lora_mm(model.dflash_mtp_prefix_up,   delta);
        cb(delta, "mtp_prefix_delta", -1);

        ggml_tensor * blk = ggml_reshape_3d(ctx0, inpL, n_embd, bsz, n_blocks);
        ggml_tensor * s0  = ggml_view_3d(ctx0, blk, n_embd, 1, n_blocks, blk->nb[1], blk->nb[2], 0);
        ggml_tensor * s1  = ggml_view_3d(ctx0, blk, n_embd, 1, n_blocks, blk->nb[1], blk->nb[2], blk->nb[1]);
        ggml_tensor * s1c = ggml_add(ctx0, s1, ggml_reshape_3d(ctx0, delta, n_embd, 1, n_blocks));
        ggml_tensor * cat = ggml_concat(ctx0, s0, s1c, 1);
        if (bsz > 2) {
            ggml_tensor * s2 = ggml_view_3d(ctx0, blk, n_embd, bsz - 2, n_blocks, blk->nb[1], blk->nb[2], 2 * blk->nb[1]);
            cat = ggml_concat(ctx0, cat, s2, 1);
        }
        inpL = ggml_reshape_2d(ctx0, cat, n_embd, n_tokens);
    }
    cb(inpL, "inp_noise_embd", -1);

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const float kq_scale = hparams.f_attention_scale != 0.0f ? hparams.f_attention_scale : 1.0f / sqrtf(float(n_embd_head));

    struct hc_mix_res {
        ggml_tensor * cur;
        ggml_tensor * inject;
    };

    auto build_hc_mix = [&](ggml_tensor * x, ggml_tensor * w_norm, ggml_tensor * w_down, ggml_tensor * w_up,
            ggml_tensor * w_inject, ggml_tensor * w_down_inject, int il) -> hc_mix_res {
        const int64_t nt = x->ne[2];
        ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
        xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
        cb(xn, "hc_norm", il);

        ggml_tensor * lo = nullptr;
        ggml_tensor * inject = nullptr;
        if (w_down_inject) {
            const int64_t n_lo = w_down_inject->ne[1] - hc;
            ggml_tensor * lo_inject = ggml_scale(ctx0, build_lora_mm(w_down_inject, xn), 1.0f / (float) hc);
            lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
            inject = ggml_view_2d(ctx0, lo_inject, hc,   nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
            cb(inject, "hc_inject", il);
        } else {
            lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
        }
        lo = ggml_silu(ctx0, lo);
        ggml_tensor * gate = build_lora_mm(w_up, lo);
        cb(gate, "hc_gate", il);

        ggml_tensor * mixed = nullptr;
        if (cparams.fused_dsv4_hc_pre && il >= 0) {
            mixed = ggml_dsv4_hc_pre_gated(ctx0,
                    ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                    ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
            res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
        } else {
            ggml_tensor * gated = ggml_reshape_3d(ctx0, ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate)), n_embd, hc, nt);
            mixed = ggml_cont(ctx0, ggml_view_2d(ctx0, gated, n_embd, nt, ggml_row_size(gated->type, n_embd) * hc, 0));
            for (int64_t c = 1; c < hc; ++c) {
                ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                        ggml_row_size(gated->type, n_embd) * hc, ggml_row_size(gated->type, n_embd) * c);
                mixed = ggml_add(ctx0, mixed, s);
            }
            mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
        }
        cb(mixed, "hc_mixed", il);

        if (!w_down_inject && w_inject) {
            inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
            cb(inject, "hc_inject", il);
        }
        return { mixed, inject };
    };

    auto build_hc_combine = [&](ggml_tensor * residual, ggml_tensor * block_out, ggml_tensor * inject, int il) -> ggml_tensor * {
        const int64_t nt = residual->ne[2];
        ggml_tensor * w = ggml_scale(ctx0, ggml_sigmoid(ctx0, inject), 2.0f);
        ggml_tensor * cur = nullptr;
        if (cparams.fused_dsv4_hc_post && il >= 0) {
            cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
            res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
        } else {
            w = ggml_reshape_3d(ctx0, w, 1, hc, nt);
            ggml_tensor * b = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt), n_embd, hc, nt, 1);
            cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
        }
        cb(cur, "hc_combine", il);
        return cur;
    };

    // Broadcast [n_embd, n_tokens] -> [n_embd, hc, n_tokens]
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        hc_mix_res attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                layer.hc_attn_inject, layer.hc_attn_down_inject, il);
        ggml_tensor * attn_in = attn_mix.cur;

        ggml_tensor * attn_dynamic = nullptr;
        if (layer.dflash_attn_conv_proj) {
            attn_dynamic = build_lora_mm(layer.dflash_attn_conv_proj, attn_in);
            attn_in = build_dflash2_conv(*this, attn_in, attn_dynamic, layer.dflash_attn_conv_base, 0);
            cb(attn_in, "attn_conv_in", il);
        }

        ggml_tensor * Qcur = build_lora_mm(layer.wq, attn_in);
        ggml_tensor * Kcur = build_lora_mm(layer.wk, attn_in);
        ggml_tensor * Vcur = build_lora_mm(layer.wv, attn_in);

        Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head,    n_tokens);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);

        Qcur = build_rope(Qcur, inp_pos, il);
        Kcur = build_rope(Kcur, inp_pos, il);
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);

        ggml_tensor * cur = nullptr;
        if (layer.wqkv_gate) {
            cur = use_iswa
                ? build_attn(inp_attn_iswa, nullptr, nullptr, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il)
                : build_attn(inp_attn,      nullptr, nullptr, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il);
            ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(layer.wqkv_gate, attn_in));
            cur = ggml_mul(ctx0, cur, gate);
            cur = build_lora_mm(layer.wo, cur);
        } else {
            cur = use_iswa
                ? build_attn(inp_attn_iswa, layer.wo, nullptr, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il)
                : build_attn(inp_attn,      layer.wo, nullptr, Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, nullptr, kq_scale, il);
        }
        cb(cur, "attn_out", il);

        if (attn_dynamic) {
            cur = build_dflash2_conv(*this, cur, attn_dynamic, layer.dflash_attn_conv_base, 1);
            cb(cur, "attn_conv_out", il);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix_res ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
        cur = ffn_mix.cur;

        ggml_tensor * ffn_dynamic = nullptr;
        if (layer.dflash_ffn_conv_proj) {
            ffn_dynamic = build_lora_mm(layer.dflash_ffn_conv_proj, cur);
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 0);
            cb(cur, "ffn_conv_in", il);
        }

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr,
                layer.ffn_gate, nullptr,
                layer.ffn_down, nullptr,
                nullptr,
                hparams.llm_ffn_op, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        if (ffn_dynamic) {
            cur = build_dflash2_conv(*this, cur, ffn_dynamic, layer.dflash_ffn_conv_base, 1);
            cb(cur, "ffn_conv_out", il);
        }

        if (hparams.dflash_clip_mlp_output > 0.0f) {
            cur = ggml_clamp(ctx0, cur, -hparams.dflash_clip_mlp_output, hparams.dflash_clip_mlp_output);
            cb(cur, "ffn_clamped", il);
        }

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
        cb(res_hc, "l_out", il);
    }

    // Final HC mixer produces [n_embd, n_tokens] (replaces final layernorm)
    hc_mix_res head_mix = build_hc_mix(res_hc, model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.dflash_selector_hidden) {
        int64_t slot_beg = 0, n_scored = -1;
        ggml_tensor * cur_scored = slice_dflash2_scored(*this, cur, slot_beg, n_scored);
        build_logits(cur_scored);
        build_dflash2_selector(*this, model, inp_tokens, cur_scored, slot_beg, n_scored);
    } else {
        build_logits(cur);
    }
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * cur        = build_layers(inp_tokens);

    int64_t slot_beg = 0, n_scored = -1;
    ggml_tensor * cur_scored = slice_dflash2_scored(*this, cur, slot_beg, n_scored);
    build_logits(cur_scored);
    build_dflash2_selector(*this, model, inp_tokens, cur_scored, slot_beg, n_scored);
}
