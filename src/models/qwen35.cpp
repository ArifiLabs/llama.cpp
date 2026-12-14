#include "models.h"
#include "llama-loop-adapter.h"
#include "llama-memory-recurrent.h"

void llama_model_qwen35::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    // Load linear attention (gated delta net) parameters
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // Mark recurrent layers (linear attention layers). MTP layers are dense
    // attention-only and must be flagged non-recurrent.
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    switch (hparams.n_layer()) {
        case 24: type = hparams.n_embd == 1024 ? LLM_TYPE_0_8B : LLM_TYPE_2B; break;
        case 32: type = hparams.n_embd == 2560 ? LLM_TYPE_4B : LLM_TYPE_9B; break;
        case 64: type = LLM_TYPE_27B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen35::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const auto nf = nextn_flags(ml);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    int64_t n_vocab_out = n_vocab;
    const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t");
    if (ml.load_mtp && nf.trunk != 0 && d2t_meta) {
        n_vocab_out = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
        LLAMA_LOG_INFO("%s: QWEN MTP using d2t draft-vocab trim (draft_vocab_size = %lld)\n",
                __func__, (long long) n_vocab_out);
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // output
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    if (has_lm_head()) {
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_NOT_REQUIRED);

        // if output is NULL, init from the input tok embed
        if (output == NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // optional projection of the embeddings output
    cls_out   = create_tensor(tn(LLM_TENSOR_CLS_OUT, "weight"), { n_embd, hparams.n_embd_out() }, TENSOR_NOT_REQUIRED);
    cls_out_b = create_tensor(tn(LLM_TENSOR_CLS_OUT, "bias"),   { hparams.n_embd_out() },         TENSOR_NOT_REQUIRED);

    auto load_block_trunk = [&](int il, int flags) {
        auto & layer = layers[il];

        // Calculate dimensions from hyperparameters
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, flags);

        if (!hparams.is_recr(il)) {
            // Attention layers
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            // Q/K normalization for attention layers
            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);
        } else {
            // Linear attention (gated delta net) specific tensors
            // Create tensors with calculated dimensions
            const int separate_flags = flags & TENSOR_SKIP ? flags | TENSOR_NOT_REQUIRED : flags;
            layer.wqkv_z = create_tensor(tn(LLM_TENSOR_ATTN_QKV_GATE, "weight", il), { n_embd, key_dim * 2 + value_dim * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wqkv_z) {
                layer.wqkv      = create_tensor(tn(LLM_TENSOR_ATTN_QKV,  "weight", il), { n_embd, key_dim * 2 + value_dim }, separate_flags);
                layer.wqkv_gate = create_tensor(tn(LLM_TENSOR_ATTN_GATE, "weight", il), { n_embd, value_dim }, separate_flags);
            }
            layer.ssm_conv1d     = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt         = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a          = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_beta_alpha_cat = create_tensor(tn(LLM_TENSOR_SSM_BETA_ALPHA_CAT, "weight", il), { n_embd, n_v_heads * 2 }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.ssm_beta_alpha_cat) {
                layer.ssm_beta  = create_tensor(tn(LLM_TENSOR_SSM_BETA,  "weight", il), { n_embd, n_v_heads }, separate_flags);
                layer.ssm_alpha = create_tensor(tn(LLM_TENSOR_SSM_ALPHA, "weight", il), { n_embd, n_v_heads }, separate_flags);
            }
            layer.ssm_norm       = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", il), { head_v_dim }, flags);
            layer.ssm_out        = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", il), { value_dim, n_embd }, flags);
        }

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, flags);
    };

    auto load_block_mtp = [&](int il) {
        auto & layer = layers[il];

        // MTP block looks like a full-attention Qwen3.5 decoder block.
        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", il), { n_embd }, mtp_flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", il), { n_embd }, mtp_flags);

        create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, mtp_flags);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", il), { n_embd_head_k * n_head, n_embd }, mtp_flags);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, mtp_flags);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, mtp_flags);

        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), {n_embd,   n_ff}, mtp_flags);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), {  n_ff, n_embd}, mtp_flags);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), {n_embd,   n_ff}, mtp_flags);

        // NextN-specific tensors that define the MTP block.
        layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", il), { 2 * n_embd, n_embd }, mtp_flags);
        layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", il), { n_embd },              mtp_flags);
        layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", il), { n_embd, n_vocab },     mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", il), { n_embd, n_vocab_out }, mtp_flags|TENSOR_NOT_REQUIRED);
        layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", il), { n_embd },              mtp_flags|TENSOR_NOT_REQUIRED);
    };

    for (int i = 0; i < n_layer; ++i) {
        load_block_trunk(i, trunk_flags);
    }
    for (int i = n_layer; i < n_layer_all; ++i) {
        load_block_mtp(i);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen35::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

ggml_tensor * llama_model_qwen35::graph::add_loop_lora(
        ggml_tensor * y,
        ggml_tensor * x,
        int           pass,
        int           il,
        int           target) {
    const auto * la = model.loop_adapter.get();
    if (!la || !la->active() || cparams.loop_passes_override == 1) {
        return y;
    }
    const auto * lp = la->lora(pass, il, (llama_loop_target) target);
    if (!lp) {
        return y;
    }
    ggml_tensor * tmp = ggml_mul_mat(ctx0, lp->a, x);
    ggml_tensor * dy  = ggml_mul_mat(ctx0, lp->b_eff, tmp);
    return ggml_add(ctx0, y, dy);
}

ggml_tensor * llama_model_qwen35::graph::build_loop_workspace_entry(
        ggml_tensor * anchor,
        ggml_tensor * m_prev,
        int           pass_idx) {
    const auto & la     = *model.loop_adapter;
    const auto & we     = la.we;
    constexpr float eps = 1e-6f;

    ggml_tensor * ns_w  = ggml_reshape_1d(ctx0, we.norm_s_w, n_embd);
    ggml_tensor * na_w  = ggml_reshape_1d(ctx0, we.norm_a_w, n_embd);
    ggml_tensor * gs_w  = ggml_reshape_1d(ctx0, we.gs_eff[(size_t) pass_idx], n_embd);
    ggml_tensor * gm_w  = ggml_reshape_1d(ctx0, we.gm_eff[(size_t) pass_idx], n_embd);

    ggml_tensor * ns    = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_prev, eps), ns_w);
    ggml_tensor * na    = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor, eps), na_w);

    ggml_tensor * a_ms  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, anchor)), 1.0f / (float) n_embd);
    ggml_tensor * rms_a = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, a_ms, 1.0f, eps));
    ggml_tensor * s_hat = ggml_mul(ctx0, ns, rms_a);

    ggml_tensor * cat   = ggml_concat(ctx0, ns, na, 0);
    ggml_tensor * tmp   = ggml_mul_mat(ctx0, we.entry_a, cat);
    ggml_tensor * delta = ggml_mul_mat(ctx0, we.entry_b, tmp);

    ggml_tensor * out = ggml_add(ctx0, anchor, ggml_mul(ctx0, ggml_sub(ctx0, s_hat, anchor), gs_w));
    out               = ggml_add(ctx0, out,    ggml_mul(ctx0, delta, gm_w));
    cb(out, "loop_workspace_entry", pass_idx);
    return out;
}

ggml_tensor * llama_model_qwen35::graph::build_loop_cross_pass_mixer(
        ggml_tensor * x,
        ggml_tensor * m_prev,
        int           pass_idx,
        int           core_step) {
    const auto & la     = *model.loop_adapter;
    const auto & mx     = la.mixers[(size_t) core_step];
    constexpr float eps = 1e-6f;

    ggml_tensor * nw    = ggml_reshape_1d(ctx0, mx.norm_w, n_embd);
    ggml_tensor * gw    = ggml_reshape_1d(ctx0, mx.g_eff[(size_t) pass_idx], n_embd);
    ggml_tensor * dkw   = ggml_reshape_1d(ctx0, mx.one_plus_dk_eff[(size_t) pass_idx], n_embd);

    ggml_tensor * mp_n  = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_prev, eps), nw);
    ggml_tensor * tmp   = ggml_mul_mat(ctx0, mx.mix_a, mp_n);
    ggml_tensor * delta = ggml_mul_mat(ctx0, mx.mix_b, tmp);

    ggml_tensor * out = ggml_add(ctx0, ggml_mul(ctx0, x, dkw), ggml_mul(ctx0, delta, gw));
    cb(out, "loop_cross_pass_mixer", core_step);
    return out;
}

ggml_tensor * llama_model_qwen35::graph::build_loop_cd_hidden(
        ggml_tensor * m_cur,
        ggml_tensor * m_ref,
        float         omega) {
    constexpr float eps = 1e-6f;
    ggml_tensor * blend = ggml_add(ctx0, m_cur, ggml_scale(ctx0, ggml_sub(ctx0, m_cur, m_ref), omega));
    ggml_tensor * rms_c = ggml_sqrt(ctx0, ggml_scale_bias(ctx0,
            ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, m_cur)), 1.0f / (float) n_embd), 1.0f, eps));
    ggml_tensor * rms_b = ggml_sqrt(ctx0, ggml_scale_bias(ctx0,
            ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, blend)), 1.0f / (float) n_embd), 1.0f, eps));
    ggml_tensor * out   = ggml_mul(ctx0, blend, ggml_div(ctx0, rms_c, rms_b));
    cb(out, "loop_cd_hidden", -1);
    return out;
}

llama_model_qwen35::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const auto * la = model.loop_adapter.get();
    if (!la || !la->active() || cparams.loop_passes_override == 1) {
        // MTP/NextN layers are loaded as extra decoder blocks but not executed in the main pass.
        for (int il = 0; il < n_layer; ++il) {
            res->t_layer_inp[il] = inpL;

            ggml_tensor * inpSA = inpL;

            cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            ggml_build_forward_expand(gf, cur);

            const bool crop_last_attn = (il == n_layer - 1 && !hparams.is_recr(il) && crop_before_nextn(inp_out_ids));

            // Determine layer type and build appropriate attention mechanism
            if (hparams.is_recr(il)) {
                // Linear attention layer (gated delta net)
                cur = build_layer_attn_linear(inp->get_recr(), cur, il);
            } else {
                // Full attention layer
                cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il, 0, -1, crop_last_attn ? inp_out_ids : nullptr);
            }

            if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
                if (!crop_last_attn) {
                    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                }
                inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            }

            // Residual connection
            cur = ggml_add(ctx0, cur, inpSA);
            cb(cur, "attn_residual", il);

            // Save the tensor before post-attention norm for residual connection
            ggml_tensor * ffn_residual = cur;

            // Post-attention norm
            ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(attn_post_norm, "attn_post_norm", il);

            // Dense FFN layer - without residual connection
            cur = build_layer_ffn(attn_post_norm, il);
            cb(cur, "ffn_out", il);

            // Residual connection for FFN - add to the tensor from before post_attention_layernorm
            cur = ggml_add(ctx0, cur, ffn_residual);
            cb(cur, "post_ffn", il);

            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);

            // Input for next layer
            inpL = cur;
        }
    } else {
        auto run_layer = [&](int il, int pass) {
            const int il_mem = la->mem_layer(pass, il, hparams.n_layer_all);

            ggml_tensor * inpSA = inpL;

            cur = build_norm(inpL, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(cur, "attn_norm", il);

            ggml_build_forward_expand(gf, cur);

            const bool crop_last_attn = (pass == 0 && il == n_layer - 1 && !hparams.is_recr(il) && crop_before_nextn(inp_out_ids));
            if (hparams.is_recr(il)) {
                cur = build_layer_attn_linear(inp->get_recr(), cur, il, pass, il_mem);
            } else {
                cur = build_layer_attn(inp->get_attn(), cur, inp_pos, il, pass, il_mem, crop_last_attn ? inp_out_ids : nullptr);
            }

            if (pass == 0 && il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
                if (!crop_last_attn) {
                    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                }
                inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
            }

            cur = ggml_add(ctx0, cur, inpSA);
            cb(cur, "attn_residual", il);

            ggml_tensor * ffn_residual = cur;

            ggml_tensor * attn_post_norm = build_norm(cur, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(attn_post_norm, "attn_post_norm", il);

            cur = build_layer_ffn(attn_post_norm, il, pass);
            cb(cur, "ffn_out", il);

            cur = ggml_add(ctx0, cur, ffn_residual);
            cb(cur, "post_ffn", il);

            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);

            inpL = cur;
        };

        // 1. Prelude: [0, core_start) on pass 0
        for (int il = 0; il < la->core_start; ++il) {
            res->t_layer_inp[il] = inpL;
            run_layer(il, 0);
        }
        ggml_tensor * anchor = inpL;

        // 2. Core pass 0: [core_start, core_end)
        for (int il = la->core_start; il < la->core_end; ++il) {
            if (la->num_passes == 1) {
                res->t_layer_inp[il] = inpL;
            }
            run_layer(il, 0);
        }
        ggml_tensor * m0       = inpL;
        ggml_tensor * m_prev   = m0;
        ggml_tensor * m_penult = m0;

        // 3. Extra core passes: p = 1 .. T-1
        for (int p = 1; p < la->num_passes; ++p) {
            m_penult = m_prev;
            inpL = build_loop_workspace_entry(anchor, m_prev, p - 1);
            for (int il = la->core_start; il < la->core_end; ++il) {
                inpL = build_loop_cross_pass_mixer(inpL, m_prev, p - 1, il - la->core_start);
                if (p == la->num_passes - 1) {
                    res->t_layer_inp[il] = inpL;
                }
                run_layer(il, p);
            }
            m_prev = inpL;
        }

        // 4. Optional LoopCD-Hidden
        if (la->cd_omega != 0.0f) {
            ggml_tensor * m_ref = la->cd_ref_first ? m0 : m_penult;
            inpL = build_loop_cd_hidden(inpL, m_ref, la->cd_omega);
        }

        // 5. Coda + tail: [core_end, n_layer) on pass 0
        for (int il = la->core_end; il < n_layer; ++il) {
            res->t_layer_inp[il] = inpL;
            run_layer(il, 0);
        }
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (model.cls_out) {
        ggml_tensor * embd = build_lora_mm(model.cls_out, cur);
        if (model.cls_out_b) {
            embd = ggml_add(ctx0, embd, model.cls_out_b);
        }
        cb(embd, "result_embd_proj", -1);
        res->t_embd = embd;
        ggml_build_forward_expand(gf, embd);
    }

    // LM head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen35::graph::build_qkvz(
                ggml_tensor * input,
                        int   il,
                        int   pass) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = nullptr;
        if (cparams.loop_passes_override != 1 && model.loop_adapter && model.loop_adapter->lora(pass, il, LLAMA_LOOP_TARGET_GDN_QKV) != nullptr) {
            ggml_tensor * qkv_2d = ggml_view_2d(ctx0, qkvz, n_qkv, n_seq_tokens * n_seqs, qkvz->nb[1], 0);
            qkv_2d    = add_loop_lora(qkv_2d, input, pass, il, LLAMA_LOOP_TARGET_GDN_QKV);
            qkv_mixed = ggml_reshape_3d(ctx0, qkv_2d, n_qkv, n_seq_tokens, n_seqs);
        } else {
            qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        }
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        z = add_loop_lora(z, input, pass, il, LLAMA_LOOP_TARGET_GDN_Z);
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = add_loop_lora(qkv_mixed, input, pass, il, LLAMA_LOOP_TARGET_GDN_QKV);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    z = add_loop_lora(z, input, pass, il, LLAMA_LOOP_TARGET_GDN_Z);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen35::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated_silu = ggml_silu(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated_silu);
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il,
        int                       pass,
        int                       il_mem,
        ggml_tensor *             inp_out_ids) {
    if (il_mem < 0) {
        il_mem = il;
    }
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // Order: joint QG projection, QG split, Q norm, KV projection, K norm, RoPE, attention

    // Qwen3Next uses a single Q projection that outputs query + gate
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    Qcur_full = add_loop_lora(Qcur_full, cur, pass, il, LLAMA_LOOP_TARGET_QSA_Q);
    Kcur      = add_loop_lora(Kcur,      cur, pass, il, LLAMA_LOOP_TARGET_QSA_K);
    Vcur      = add_loop_lora(Vcur,      cur, pass, il, LLAMA_LOOP_TARGET_QSA_V);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    // Apply Q normalization
    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    // Apply K normalization
    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply MRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    // Attention computation
    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp,
                nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il_mem);
    cb(cur, "attn_pregate", il);

    if (inp_out_ids) {
        cur  = ggml_get_rows(ctx0, cur,  inp_out_ids);
        gate = ggml_get_rows(ctx0, gate, inp_out_ids);
    }

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    ggml_tensor * cur_gated = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(cur_gated, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur_gated);
    cur = add_loop_lora(cur, cur_gated, pass, il, LLAMA_LOOP_TARGET_QSA_O);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il,
        int                  pass,
        int                  il_mem) {
    if (il_mem < 0) {
        il_mem = il;
    }
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);

    // Input projections
    auto qkvz = build_qkvz(cur, il, pass);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    const bool has_ab_lora = cparams.loop_passes_override != 1 && model.loop_adapter &&
        (model.loop_adapter->lora(pass, il, LLAMA_LOOP_TARGET_GDN_A) != nullptr ||
         model.loop_adapter->lora(pass, il, LLAMA_LOOP_TARGET_GDN_B) != nullptr);
    if (model.layers[il].ssm_beta_alpha_cat) {
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        if (has_ab_lora) {
            ggml_tensor * beta_2d  = ggml_view_2d(ctx0, ba, num_v_heads, n_seq_tokens * n_seqs, ba->nb[1], 0);
            beta_2d = add_loop_lora(beta_2d, cur, pass, il, LLAMA_LOOP_TARGET_GDN_B);
            beta    = ggml_reshape_4d(ctx0, beta_2d, 1, num_v_heads, n_seq_tokens, n_seqs);

            ggml_tensor * alpha_2d = ggml_view_2d(ctx0, ba, num_v_heads, n_seq_tokens * n_seqs, ba->nb[1], ggml_row_size(ba->type, num_v_heads));
            alpha_2d = add_loop_lora(alpha_2d, cur, pass, il, LLAMA_LOOP_TARGET_GDN_A);
            alpha    = ggml_reshape_3d(ctx0, alpha_2d, num_v_heads, n_seq_tokens, n_seqs);
        } else {
            beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                    ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
            alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                    ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
        }
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = add_loop_lora(beta, cur, pass, il, LLAMA_LOOP_TARGET_GDN_B);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = add_loop_lora(alpha, cur, pass, il, LLAMA_LOOP_TARGET_GDN_A);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il_mem);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il_mem);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2 * hparams.ssm_n_group * hparams.ssm_d_state;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il_mem);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    // Calculate the total conv dimension
    int64_t qkv_dim = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;
    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, qkv_dim);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    //q_conv = ggml_cont_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //k_conv = ggml_cont_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
    //v_conv = ggml_cont_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il_mem);

    // z: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * n_tokens * n_seqs, head_dim]
    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // Apply gated normalization: self.norm(core_attn_out, z)
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    // Final reshape: [head_dim, n_heads, n_tokens, n_seqs] -> [n_heads * head_dim , n_tokens * n_seqs ]
    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    // Output projection
    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cur = add_loop_lora(cur, final_output, pass, il, LLAMA_LOOP_TARGET_GDN_OUT);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen35::graph::build_layer_ffn(ggml_tensor * cur, const int il, const int pass) {
    // Qwen3.5 does not use MoE FFN
    GGML_ASSERT(model.layers[il].ffn_gate_inp == nullptr);

    if (cparams.loop_passes_override != 1 && model.loop_adapter && model.loop_adapter->has_mlp_lora(pass, il)) {
        ggml_tensor * up   = build_lora_mm(model.layers[il].ffn_up, cur);
        up                 = add_loop_lora(up, cur, pass, il, LLAMA_LOOP_TARGET_MLP_UP);
        ggml_tensor * gate = build_lora_mm(model.layers[il].ffn_gate, cur);
        gate               = add_loop_lora(gate, cur, pass, il, LLAMA_LOOP_TARGET_MLP_GATE);
        ggml_tensor * act  = ggml_mul(ctx0, ggml_silu(ctx0, gate), up);
        cur                = build_lora_mm(model.layers[il].ffn_down, act);
        cur                = add_loop_lora(cur, act, pass, il, LLAMA_LOOP_TARGET_MLP_DOWN);
        cb(cur, "ffn_out", il);
        return cur;
    }

    cur = build_ffn(cur,
        model.layers[il].ffn_up, NULL,
        model.layers[il].ffn_gate, NULL,
        model.layers[il].ffn_down, NULL,
        NULL,
        LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "ffn_out", il);

    return cur;
}

// LLM_GRAPH_TYPE_DECODER_MTP draft head for Qwen3.5/3.6 dense series
llama_model_qwen35::graph_mtp::graph_mtp(const llm_graph_params & params)
    : llm_graph_context(params) {
    GGML_ASSERT(hparams.n_layer_nextn > 0 && "QWEN35 MTP requires n_layer_nextn > 0");
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "QWEN35 MTP currently only supports a single MTP block");

    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // hparams.n_layer includes both main model layers and MTP layers. The MTP
    // layer is stored immediately after the main layers in model.layers[].
    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && "MTP block missing nextn.eh_proj");
    GGML_ASSERT(layer.nextn.enorm   && "MTP block missing nextn.enorm");
    GGML_ASSERT(layer.nextn.hnorm   && "MTP block missing nextn.hnorm");

    // TODO: extract in a common llm_graph_context::build_inp_embd_h()
    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    // TODO: make static using `ggml_build_forward_select()`
    //       see llm_graph_context::build_inp_embd() for reference
    ggml_tensor * tok_embd;
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.token) {
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        tok_embd = ggml_get_rows(ctx0, tok_embd_w, inp->tokens);

        // a Hadamard-latent table stores rotated rows; restore the primal basis
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd_w); it != hdmd->inv.end()) {
                tok_embd = llama_mul_mat_hadamard(ctx0, tok_embd, it->second.rot);
                if (it->second.signs) {
                    tok_embd = ggml_mul(ctx0, tok_embd, it->second.signs);
                }
            }
        }
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd);

    ggml_tensor * h_embd = inp->h;

    res->add_input(std::move(inp));

    // A ubatch with no output row (prefill / catch-up) is only read later through its K/V cache.
    const bool kv_only = n_outputs == 0 && cparams.embeddings_nextn_masked;

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = kv_only ? nullptr : build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    // chained drafting (llm_graph_context::build_mtp_chain, row 67): this arch supplies its block
    if (!kv_only && mtp_chain_active()) {
        const float kq_scale = hparams.f_attention_scale == 0.0f
                ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;
        ggml_tensor * tok_embd_w = layer.nextn.embed_tokens ? layer.nextn.embed_tokens : model.tok_embd;

        int64_t n_lead_kv = 0;
        if (cparams.embeddings_nextn_masked && ubatch.output &&
                inp_attn->self_k_rot[il] == nullptr && inp_attn->self_v_rot[il] == nullptr) {
            while (n_lead_kv < n_tokens && ubatch.output[n_lead_kv] == 0) {
                n_lead_kv++;
            }
        }

        llm_mtp_chain_arch chain;
        chain.tok_embd_w = tok_embd_w;

        chain.proj = [&](ggml_tensor * tok_in, ggml_tensor * h_in) -> ggml_tensor * {
            ggml_tensor * h_norm_b = build_norm(h_in, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
            ggml_tensor * e_norm_b = build_norm(tok_in, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);

            return build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm_b, h_norm_b, 0));
        };

        chain.block = [&](ggml_tensor * cur_in, int64_t row0, int64_t width) -> ggml_tensor * {
            ggml_tensor * cur_b   = cur_in;
            ggml_tensor * inpSA_b = cur_b;

            cur_b = build_norm(cur_b, layer.attn_norm, nullptr, LLM_NORM_RMS, il);

            ggml_tensor * pos_b = build_pos_rows(inp_pos, row0, width);

            if (row0 + width <= n_lead_kv) {
                ggml_tensor * K_b, * V_b;
                if (layer.wqkv && (!loras || loras->empty())) {
                    const int64_t n_q = n_embd_head * 2 * n_head;
                    const int64_t n_k = n_embd_head * n_head_kv;
                    ggml_tensor * wkv = ggml_view_2d(ctx0, layer.wqkv, layer.wqkv->ne[0], n_k * 2,
                            layer.wqkv->nb[1], (size_t) n_q * layer.wqkv->nb[1]);
                    ggml_tensor * kv_b = build_lora_mm(wkv, cur_b);
                    if (layer.wqkv_b) {
                        ggml_tensor * wkv_b = ggml_view_1d(ctx0, layer.wqkv_b, n_k * 2,
                                (size_t) n_q * layer.wqkv_b->nb[0]);
                        kv_b = ggml_add(ctx0, kv_b, wkv_b);
                    }
                    K_b = ggml_cont(ctx0, ggml_view_2d(ctx0, kv_b, n_k, width, kv_b->nb[1], 0));
                    V_b = ggml_cont(ctx0, ggml_view_2d(ctx0, kv_b, n_k, width, kv_b->nb[1], ggml_row_size(kv_b->type, n_k)));
                } else {
                    K_b = build_lora_mm(layer.wk, cur_b);
                    V_b = build_lora_mm(layer.wv, cur_b);
                }
                K_b = ggml_reshape_3d(ctx0, K_b, n_embd_head, n_head_kv, width);
                K_b = build_norm(K_b, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
                K_b = build_rope(K_b, pos_b, il);
                V_b = ggml_reshape_3d(ctx0, V_b, n_embd_head, n_head_kv, width);
                build_attn_store(inp_attn, K_b, V_b, il, row0, width);
                return nullptr;
            }

            // fused-QKV GGUF (create_tensor_qkv) leaves wq/wk/wv null; slice over `width` rows
            ggml_tensor * Qfull_b, * K_b, * V_b;
            if (layer.wqkv) {
                ggml_tensor * qkv_b = build_lora_mm(layer.wqkv, cur_b);
                if (layer.wqkv_b) {
                    qkv_b = ggml_add(ctx0, qkv_b, layer.wqkv_b);
                }
                const int64_t n_q = n_embd_head * 2 * n_head;
                const int64_t n_k = n_embd_head * n_head_kv;
                Qfull_b = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv_b, n_q, width, qkv_b->nb[1], 0));
                K_b     = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv_b, n_k, width, qkv_b->nb[1], ggml_row_size(qkv_b->type, n_q)));
                V_b     = ggml_cont(ctx0, ggml_view_2d(ctx0, qkv_b, n_k, width, qkv_b->nb[1], ggml_row_size(qkv_b->type, n_q + n_k)));
            } else {
                Qfull_b = build_lora_mm(layer.wq, cur_b);
                K_b     = build_lora_mm(layer.wk, cur_b);
                V_b     = build_lora_mm(layer.wv, cur_b);
            }

            ggml_tensor * Q_b = ggml_view_3d(ctx0, Qfull_b,
                    n_embd_head, n_head, width,
                    ggml_element_size(Qfull_b) * n_embd_head * 2,
                    ggml_element_size(Qfull_b) * n_embd_head * 2 * n_head,
                    0);
            Q_b = build_norm(Q_b, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);

            ggml_tensor * gate_b = ggml_view_3d(ctx0, Qfull_b,
                    n_embd_head, n_head, width,
                    ggml_element_size(Qfull_b) * n_embd_head * 2,
                    ggml_element_size(Qfull_b) * n_embd_head * 2 * n_head,
                    ggml_element_size(Qfull_b) * n_embd_head);
            gate_b = ggml_cont_2d(ctx0, gate_b, n_embd_head * n_head, width);

            K_b = ggml_reshape_3d(ctx0, K_b, n_embd_head, n_head_kv, width);
            K_b = build_norm(K_b, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);

            V_b = ggml_reshape_3d(ctx0, V_b, n_embd_head, n_head_kv, width);

            Q_b = build_rope(Q_b, pos_b, il);
            K_b = build_rope(K_b, pos_b, il);

            cur_b = build_attn_rows(inp_attn, Q_b, K_b, V_b, row0, width, kq_scale, il);

            cur_b = ggml_mul(ctx0, cur_b, ggml_sigmoid(ctx0, gate_b));
            cur_b = build_lora_mm(layer.wo, cur_b);

            cur_b = ggml_add(ctx0, cur_b, inpSA_b);

            ggml_tensor * ffn_res_b = cur_b;
            cur_b = build_norm(cur_b, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);

            cur_b = build_ffn(cur_b,
                    layer.ffn_up,   nullptr,
                    layer.ffn_gate, nullptr,
                    layer.ffn_down, nullptr,
                    nullptr,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);

            cur_b = ggml_add(ctx0, cur_b, ffn_res_b);

            ggml_tensor * head_norm_w2 = layer.nextn.shared_head_norm
                    ? layer.nextn.shared_head_norm
                    : model.output_norm;
            GGML_ASSERT(head_norm_w2 && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");

            return build_norm(cur_b, head_norm_w2, nullptr, LLM_NORM_RMS, -1);
        };

        chain.head = [&](ggml_tensor * h_next, int64_t n_rows_max) -> ggml_tensor * {
            ggml_tensor * head_w2 = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;

            const int64_t eff_rows_max = n_rows_max > 0 ? n_rows_max : cparams.draft_vocab_cap;
            if (eff_rows_max > 0 && eff_rows_max < head_w2->ne[1]) {
                ggml_tensor * head_sub = ggml_view_2d(ctx0, head_w2,
                        head_w2->ne[0], eff_rows_max, head_w2->nb[1], 0);
                return ggml_mul_mat(ctx0, head_sub, h_next);
            }
            return build_lora_mm(head_w2, h_next);
        };

        build_mtp_chain(chain, tok_embd, h_embd, inp_out_ids);
        return;
    }

    ggml_tensor * h_norm = build_norm(h_embd, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    cb(e_norm, "mtp_enorm", il);

    ggml_tensor * concat = ggml_concat(ctx0, e_norm, h_norm, /*dim=*/ 0);
    cb(concat, "mtp_concat", il);

    ggml_tensor * cur = build_lora_mm(layer.nextn.eh_proj, concat);
    cb(cur, "mtp_eh_proj", il);

    ggml_tensor * inpSA = cur;

    cur = build_norm(cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_norm", il);

    if (kv_only) {
        // Q, attention, FFN and head have no reader on output-free prefill ubatches: store K/V and stop.
        ggml_tensor * Kcur, * Vcur;
        if (layer.wqkv && (!loras || loras->empty())) {
            const int64_t n_q = n_embd_head * 2 * n_head;
            const int64_t n_k = n_embd_head * n_head_kv;
            ggml_tensor * wkv = ggml_view_2d(ctx0, layer.wqkv, layer.wqkv->ne[0], n_k * 2,
                    layer.wqkv->nb[1], (size_t) n_q * layer.wqkv->nb[1]);
            ggml_tensor * kv = build_lora_mm(wkv, cur);
            if (layer.wqkv_b) {
                ggml_tensor * wkv_b = ggml_view_1d(ctx0, layer.wqkv_b, n_k * 2,
                        (size_t) n_q * layer.wqkv_b->nb[0]);
                kv = ggml_add(ctx0, kv, wkv_b);
            } else if (layer.wk_b && layer.wv_b) {
                kv = ggml_add(ctx0, kv, ggml_concat(ctx0, layer.wk_b, layer.wv_b, 0));
            }
            Kcur = ggml_cont(ctx0, ggml_view_2d(ctx0, kv, n_k, n_tokens, kv->nb[1], 0));
            Vcur = ggml_cont(ctx0, ggml_view_2d(ctx0, kv, n_k, n_tokens, kv->nb[1], ggml_row_size(kv->type, n_k)));
        } else if (!layer.wqkv) {
            Kcur = build_lora_mm(layer.wk, cur);
            if (layer.wk_b) { Kcur = ggml_add(ctx0, Kcur, layer.wk_b); }
            Vcur = build_lora_mm(layer.wv, cur);
            if (layer.wv_b) { Vcur = ggml_add(ctx0, Vcur, layer.wv_b); }
        } else {
            auto [Qcur_unused, Kcur_tmp, Vcur_tmp] = build_qkv(layer, cur,
                    n_embd_head * 2, n_head, n_embd_head, n_head_kv, n_embd_head, n_head_kv, il, false);
            (void) Qcur_unused;
            Kcur = Kcur_tmp;
            Vcur = Vcur_tmp;
        }
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = build_rope(Kcur, inp_pos, il);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
        build_attn_store(inp_attn, Kcur, Vcur, il);
        return;
    }

    auto [Qcur_full, Kcur, Vcur] = build_qkv(layer, cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "mtp_Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "mtp_Qcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full,
            n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full) * n_embd_head * 2,
            ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
            ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "mtp_gate", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "mtp_Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);
    cb(Vcur, "mtp_Vcur", il);

    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    const float kq_scale = hparams.f_attention_scale == 0.0f
            ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    cur = build_attn(inp_attn,
            nullptr, nullptr,
            Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    cb(cur, "mtp_attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "mtp_attn_out", il);

    const bool crop_out = crop_before_nextn(inp_out_ids);
    if (crop_out) {
        cur   = ggml_get_rows(ctx0, cur,   inp_out_ids);
        inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
    }

    cur = ggml_add(ctx0, cur, inpSA);
    cb(cur, "mtp_attn_residual", il);

    ggml_tensor * ffn_residual = cur;
    cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(cur, "mtp_attn_post_norm", il);

    cur = build_ffn(cur,
            layer.ffn_up,   nullptr,
            layer.ffn_gate, nullptr,
            layer.ffn_down, nullptr,
            nullptr,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(cur, "mtp_ffn_out", il);

    cur = ggml_add(ctx0, cur, ffn_residual);
    cb(cur, "mtp_post_ffn", il);

    ggml_tensor * head_norm_w = layer.nextn.shared_head_norm
            ? layer.nextn.shared_head_norm
            : model.output_norm;
    GGML_ASSERT(head_norm_w && "QWEN35 MTP: missing both nextn.shared_head_norm and output_norm");
    cur = build_norm(cur, head_norm_w, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (!crop_out && inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "mtp_shared_head_norm", -1);

    ggml_tensor * head_w = layer.nextn.shared_head_head ? layer.nextn.shared_head_head : model.output;
    GGML_ASSERT(head_w && "QWEN35 MTP: missing LM head (nextn.shared_head_head or model.output)");
    if (model.d2t) {
        GGML_ASSERT(head_w->ne[1] == model.d2t->ne[0] && "QWEN MTP: selected LM head output dimension must match d2t draft vocabulary size");
    } else if (cparams.draft_vocab_cap > 0 && cparams.draft_vocab_cap < head_w->ne[1]) {
        head_w = ggml_view_2d(ctx0, head_w, head_w->ne[0], cparams.draft_vocab_cap, head_w->nb[1], 0);
    }
    cur = build_lora_mm(head_w, cur);
    cb(cur, "result_output", -1);

    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab_full  = (int64_t) model.vocab.n_tokens();

        ggml_tensor * logits = ggml_fill(ctx0,
                ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab_full, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab_full, n_outputs);
        cb(cur, "result_output_d2t", -1);
    }

    res->t_logits = cur;
}
