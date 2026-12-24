#include "models.h"
#include "llama-impl.h"

#include <cstdlib>

int llama_model_inkling2_loop::layer_phys(int il) const {
    if (il < n_phys) {
        return il;
    }
    if (loopcd_omega > 0.0f && il >= n_slot_base) {
        return (int) core_end + (il - n_slot_base);
    }
    return (int) core_start + (il - n_phys) % (int) (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }

    // LoopCD-Logits (Maxrio9/TensorFold c0b2c27bc): opt-in pass-1 reference coda via LLAMA_INKLING2_LOOPCD_OMEGA (>0, e.g. 0.5)
    if (const char * e = getenv("LLAMA_INKLING2_LOOPCD_OMEGA"); e && *e) {
        const float w = std::strtof(e, nullptr);
        if (w > 0.0f && n_passes >= 2u) {
            loopcd_omega = w;
        }
    }

    n_slot_base = n_phys + (int) ((n_passes - 1) * (core_end - core_start));
    const size_t n_coda_ref = (loopcd_omega > 0.0f) ? (size_t) (n_phys - (int) core_end) : 0u;
    const size_t n_slot = (size_t) n_slot_base + n_coda_ref;
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }
    if (loopcd_omega > 0.0f) {
        LLAMA_LOG_INFO("%s: Inkling-2 LoopCD-Logits enabled (omega_max=%.3f, +%zu reference coda cache slots)\n",
                __func__, loopcd_omega, n_coda_ref);
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, TENSOR_NO_SCALE);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    auto * cur = build_inputs();
    std::vector<ggml_tensor *> blocks;

    // DSpark target features are indexed by layer visit, not by cache slot
    int visit = 0;

    for (int il = 0; il < start; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    ggml_tensor * cur_p0 = nullptr;
    std::vector<ggml_tensor *> blocks_p0;
    const uint32_t eff_passes = (cparams.loop_passes_override >= 1 && (uint32_t) cparams.loop_passes_override < m.n_passes)
        ? (uint32_t) cparams.loop_passes_override
        : m.n_passes;
    for (uint32_t pass = 0; pass < eff_passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            res->t_layer_inp[visit++] = cur;
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query), &loop);
        }
        if (pass == 0 && m.loopcd_omega > 0.0f) {
            cur_p0    = cur;
            blocks_p0 = blocks;
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        res->t_layer_inp[visit++] = cur;
        cur = build_layer(il, il, cur, blocks);
    }
    GGML_ASSERT(eff_passes < m.n_passes || visit == m.n_slot_base);

    static const bool loopcd_batch_lmhead = [] {
        const char * e = getenv("LLAMA_INKLING2_LOOPCD_BATCH_LMHEAD");
        return e == nullptr || atoi(e) != 0;
    }();

    // LoopCD-Logits pass-1 reference coda on appended cache slots [m.n_slot_base .. n_layer)
    if (m.loopcd_omega > 0.0f && cur_p0 != nullptr && loopcd_batch_lmhead) {
        // Final-pass output norm & DFlash2/DSpark target feature export
        cur = ggml_reshape_2d(ctx0, mix(blocks, cur, model.output_res_query), n_embd, n_tokens);
        cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
        res->t_layer_inp[n_layer] = cur;
        if (m.n_slot_base != n_layer) {
            res->t_layer_inp[m.n_slot_base] = cur;
        }
        if (inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
        cb(cur, "result_norm", -1);
        res->t_embd = cur;

        // Pass-1 reference coda (updates reference cache slots for all tokens)
        ggml_tensor * rcur = cur_p0;
        for (int ip = end; ip < m.n_phys; ++ip) {
            const int il_ref = m.n_slot_base + (ip - end);
            rcur = build_layer(il_ref, ip, rcur, blocks_p0);
        }
        rcur = ggml_reshape_2d(ctx0, mix(blocks_p0, rcur, model.output_res_query), n_embd, n_tokens);
        rcur = build_norm(rcur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
        if (inp_out_ids) {
            rcur = ggml_get_rows(ctx0, rcur, inp_out_ids);
        }

        // Batched [final; ref] LM-head matmul: reads model.output ONCE instead of TWICE per step
        const int64_t n_out_rows = cur->ne[1];
        ggml_tensor * both = ggml_concat(ctx0, cur, rcur, 1); // [n_embd, 2 * n_out_rows]
        both = build_lora_mm(model.output, both);
        if (hparams.f_final_logit_softcapping != 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            both = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, both, 1.0f/cap)), cap);
        }
        ggml_tensor * logits_main = ggml_cont(ctx0, ggml_view_2d(ctx0, both, hparams.n_vocab_unpadded, n_out_rows, both->nb[1], 0));
        ggml_tensor * logits_ref  = ggml_cont(ctx0, ggml_view_2d(ctx0, both, hparams.n_vocab_unpadded, n_out_rows, both->nb[1], n_out_rows * both->nb[1]));
        cb(logits_main, "result_output", -1);
        res->t_logits = logits_main;
        ggml_set_output(logits_ref);
        ggml_build_forward_expand(gf, logits_ref);
        res->t_logits_ref = logits_ref;
    } else {
        build_output(cur, blocks);
        // DFlash2/DSpark draft models index final-norm target features at m.n_slot_base (the non-LoopCD n_layer).
        // When LoopCD appends reference-coda cache slots, build_output() populates res->t_layer_inp[n_layer] (> m.n_slot_base),
        // so alias m.n_slot_base to the same final-norm tensor to support LoopCD + DFlash2/DSpark together.
        if (m.n_slot_base != n_layer) {
            res->t_layer_inp[m.n_slot_base] = res->t_layer_inp[n_layer];
        }

        if (m.loopcd_omega > 0.0f && cur_p0 != nullptr) {
            ggml_tensor * rcur = cur_p0;
            for (int ip = end; ip < m.n_phys; ++ip) {
                const int il_ref = m.n_slot_base + (ip - end);
                rcur = build_layer(il_ref, ip, rcur, blocks_p0);
            }
            rcur = ggml_reshape_2d(ctx0, mix(blocks_p0, rcur, model.output_res_query), n_embd, n_tokens);
            rcur = build_norm(rcur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
            if (inp_out_ids) {
                rcur = ggml_get_rows(ctx0, rcur, inp_out_ids);
            }
            rcur = build_lora_mm(model.output, rcur);
            if (hparams.f_final_logit_softcapping != 0.0f) {
                const float cap = hparams.f_final_logit_softcapping;
                rcur = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, rcur, 1.0f/cap)), cap);
            }
            rcur = ggml_cont(ctx0, ggml_view_2d(ctx0, rcur, hparams.n_vocab_unpadded, rcur->ne[1], rcur->nb[1], 0));
            ggml_set_output(rcur);
            ggml_build_forward_expand(gf, rcur);
            res->t_logits_ref = rcur;
        }
    }
}
