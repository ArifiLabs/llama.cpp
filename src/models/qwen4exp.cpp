#include "models.h"
#include "llama-df11.h"
#include "llama-impl.h"
#include "llama-loop-adapter.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-mmap.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

// lane-299 layout copies: PLE taps skip per-tap CONT/CAST (one transpose-copy + one kernel cast; same bytes).
// LLAMA_L299_LAYOUT_OFF=1 restores the old graph.
static bool l299_layout() {
    static const bool on = getenv("LLAMA_L299_LAYOUT_OFF") == nullptr;
    return on;
}

// lane-299 item B: ssm_dt bias joins the ssm_alpha mat-vec before reshape so MUL_MAT + ADD are adjacent
// (backend MUL_MAT_ADD fusion; same math). LLAMA_L299_ALPHA_OFF=1 restores the old order.
static bool l299_alpha() {
    static const bool on = getenv("LLAMA_L299_ALPHA_OFF") == nullptr;
    return on;
}

// selfcheck RED switch (row 48): hand the MTP head the wrong residual (the layer-0 input) so acceptance must collapse
static bool qwen4exp_mtp_red() {
    static const bool red = getenv("LLAMA_QWEN4EXP_MTP_RED") != nullptr;
    return red;
}

static const arifi_df11::mmap_reader * qwen4exp_df11_ple_for_shape(int64_t expected_head_dim, int64_t min_rows);

// row 52 (lane-307): a zero-output MTP ubatch (the catch-up rows) runs only up to its K/V store, as Strata does
// (mtp.cpp:461-538, record_forward(T, -1)). Default ON (1); LLAMA_ARIFI_MTP_KV_ONLY=0 restores the full block for A/B;
// LLAMA_QWEN4EXP_MTP_KV_RED=1 is the selfcheck plant (K and V stored as zeros, returns 2).
static int qwen4exp_mtp_kv_only() {
    static const int v = [] {
        if (getenv("LLAMA_QWEN4EXP_MTP_KV_RED") != nullptr) {
            return 2;
        }
        if (const char * e = getenv("LLAMA_ARIFI_MTP_KV_ONLY")) {
            return atoi(e) != 0 ? 1 : 0;
        }
        return 1;
    }();
    return v;
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    // MTP sidecars overlaid via --shard onto a base GGUF without MTP metadata leave dsv4_compress_ratios[il] == 0
    // even when the MTP block ships QSA indexer weights (e.g. Qwen3.8-Flash-Next blk.48.indexer.k_proj.weight).
    // Inherit the model's shared QSA compress ratio so build_inp_kpool() and build_layer_attn() agree.
    if (hparams.indexer_kpool > 0) {
        for (uint32_t il = hparams.n_layer(); il < hparams.n_layer_all; ++il) {
            if (hparams.dsv4_compress_ratios[il] == 0 &&
                ml.get_tensor_meta(format("blk.%u.indexer.k_proj.weight", il).c_str()) != nullptr) {
                hparams.dsv4_compress_ratios[il] = hparams.indexer_kpool;
            }
        }
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    // an MTP sidecar may carry a reduced draft head: output rows for a token subset + d2t (Strata draft_vocab, row 50)
    int64_t n_vocab_out = n_vocab;
    if (const ggml_tensor * d2t_meta = ml.get_tensor_meta("d2t")) {
        n_vocab_out = d2t_meta->ne[0];
        d2t = create_tensor(tn(LLM_TENSOR_D2T), { n_vocab_out }, 0);
        LLAMA_LOG_INFO("%s: QWEN4EXP MTP draft head over %lld tokens (d2t)\n", __func__, (long long) n_vocab_out);
    }

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab_out }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        // T1-25: if --ple-df11 provides a validated lossless DF11 BF16 PLE sidecar, allow
        // split-PLE base models (e.g. Dondon Q3_K_S or shard 1-of-2) to load without a redundant GGUF PLE shard.
        int ple_flags = TENSOR_READ_LAZY;
        if (llama_has_ple_df11_path()) {
            const arifi_df11::mmap_reader * df11 = qwen4exp_df11_ple_for_shape(hparams.ple_head_dim, ple_rows);
            if (df11 == nullptr) {
                throw std::runtime_error(format("DF11 PLE sidecar (--ple-df11) failed to open or shape mismatch (expected [%" PRId64 ", >=%" PRId64 "])",
                                                (int64_t) hparams.ple_head_dim, ple_rows));
            }
            ple_flags |= TENSOR_NOT_REQUIRED;
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, ple_flags);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim   = hparams.indexer_head_size;
            // MTP sidecars (Strata mtp.cpp:215) drop the QSA indexer and run dense attention over the MTP KV cache;
            // upstream #29761 files carry the indexer tensors, so mark them optional on the MTP layer alone.
            const int     idx_flags = flags | (il >= n_layer ? TENSOR_NOT_REQUIRED : 0);
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, idx_flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, idx_flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, idx_flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, idx_flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP, #33778)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        // upstream #29761 stores the MTP block's final mixer under nextn.hc_head_*; ArifiLabs/Strata sidecars store
        // it under output_hc_* (model.hc_head_*), so mark nextn.hc_head_* optional and fall back in graph_mtp
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_NOT_REQUIRED | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags | TENSOR_NOT_REQUIRED);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags | TENSOR_NOT_REQUIRED);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject, xn };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::add_loop_lora(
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

ggml_tensor * llama_model_qwen4exp::graph::build_loop_workspace_entry(
        ggml_tensor * anchor,
        ggml_tensor * m_prev,
        int           pass_idx) {
    const auto & la      = *model.loop_adapter;
    const auto & we      = la.we;
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = anchor->ne[2];
    constexpr float eps  = 1e-6f;

    ggml_tensor * ns = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_prev, eps), we.norm_s_w);
    ggml_tensor * na = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor, eps), we.norm_a_w);

    // RMS of anchor per (stream, token): sqrt(mean(anchor^2) + eps) -> [1, hc, nt]
    ggml_tensor * a_ms  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, anchor)), 1.0f / (float) n_embd);
    ggml_tensor * rms_a = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, a_ms, 1.0f, eps));
    ggml_tensor * s_hat = la.s_hat_rms_match
        ? ggml_mul(ctx0, ggml_rms_norm(ctx0, ns, eps), rms_a)
        : ggml_mul(ctx0, ns, rms_a);

    ggml_tensor * cat   = ggml_concat(ctx0,
            ggml_reshape_2d(ctx0, ns, hc_dim, nt),
            ggml_reshape_2d(ctx0, na, hc_dim, nt), 0);
    ggml_tensor * tmp   = ggml_mul_mat(ctx0, we.entry_a, cat);
    ggml_tensor * delta = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, we.entry_b, tmp), n_embd, hc, nt);
    if (la.delta_rms_match) {
        delta = ggml_mul(ctx0, ggml_rms_norm(ctx0, delta, eps), rms_a);
    }

    ggml_tensor * out = ggml_add(ctx0, anchor, ggml_mul(ctx0, ggml_sub(ctx0, s_hat, anchor), we.gs_eff[(size_t) pass_idx]));
    out               = ggml_add(ctx0, out,    ggml_mul(ctx0, delta, we.gm_eff[(size_t) pass_idx]));
    cb(out, "loop_workspace_entry", pass_idx);
    return out;
}

ggml_tensor * llama_model_qwen4exp::graph::build_loop_cross_pass_mixer(
        ggml_tensor * x,
        ggml_tensor * m_prev,
        int           pass_idx,
        int           core_step) {
    const auto & la      = *model.loop_adapter;
    if ((size_t) core_step >= la.mixers.size()) {
        return x;
    }
    const auto & mx      = la.mixers[(size_t) core_step];
    if (!mx.mix_a || !mx.mix_b) {
        return x;
    }
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];
    constexpr float eps  = 1e-6f;

    ggml_tensor * mp_n  = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_prev, eps), mx.norm_w);
    ggml_tensor * tmp   = ggml_mul_mat(ctx0, mx.mix_a, ggml_reshape_2d(ctx0, mp_n, hc_dim, nt));
    ggml_tensor * delta = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, mx.mix_b, tmp), n_embd, hc, nt);
    if (la.delta_rms_match) {
        ggml_tensor * x_ms  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, x)), 1.0f / (float) n_embd);
        ggml_tensor * rms_x = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, x_ms, 1.0f, eps));
        delta = ggml_mul(ctx0, ggml_rms_norm(ctx0, delta, eps), rms_x);
    }

    ggml_tensor * out = ggml_add(ctx0,
            ggml_mul(ctx0, x,     mx.one_plus_dk_eff[(size_t) pass_idx]),
            ggml_mul(ctx0, delta, mx.g_eff[(size_t) pass_idx]));
    cb(out, "loop_cross_pass_mixer", core_step);
    return out;
}

ggml_tensor * llama_model_qwen4exp::graph::build_loop_depth_attnres_mix(
        ggml_tensor * ref,
        const std::vector<ggml_tensor *> & prevs,
        ggml_tensor * q_proj,
        ggml_tensor * k_proj,
        ggml_tensor * q_hor,
        ggml_tensor * slot_biases,
        ggml_tensor * rms_ref,
        float         eps) {
    const int64_t H  = hparams.dsv4_hc_mult;
    const int64_t nt = ref->ne[2];
    const int64_t Q  = q_proj->ne[1];
    const int64_t K  = 1 + (int64_t) prevs.size();

    std::vector<ggml_tensor *> cands;
    cands.reserve((size_t) K);
    cands.push_back(ref);
    for (ggml_tensor * prev : prevs) {
        cands.push_back(ggml_mul(ctx0, ggml_rms_norm(ctx0, prev, eps), rms_ref));
    }

    // q = einsum("thd,hdq->thq", rms_norm(ref), q_proj) + q_hor -> [Q, nt, H]
    ggml_tensor * ref_unit = ggml_rms_norm(ctx0, ref, eps);
    ggml_tensor * ref_u_p  = ggml_cont(ctx0, ggml_permute(ctx0, ref_unit, 0, 2, 1, 3));
    ggml_tensor * q        = ggml_add(ctx0, ggml_mul_mat(ctx0, q_proj, ref_u_p), q_hor);

    // k = einsum("tkhd,hdq->tkhq", rms_norm(cands), k_proj) -> [Q, nt, K, H]
    ggml_tensor * cand_cat = cands[0];
    for (int64_t j = 1; j < K; ++j) {
        cand_cat = ggml_concat(ctx0, cand_cat, cands[(size_t) j], 2);
    }
    ggml_tensor * c_unit = ggml_rms_norm(ctx0, cand_cat, eps);
    ggml_tensor * c_u_p  = ggml_cont(ctx0, ggml_permute(ctx0, c_unit, 0, 2, 1, 3));
    ggml_tensor * k_flat = ggml_mul_mat(ctx0, k_proj, c_u_p);
    ggml_tensor * k4     = ggml_reshape_4d(ctx0, k_flat, Q, nt, K, H);

    // logits[j, t, h] = (sum_q k4[q, t, j, h] * q[q, t, h]) / sqrt(Q) + slot_biases[j, 0, h]
    ggml_tensor * q4     = ggml_reshape_4d(ctx0, q, Q, nt, 1, H);
    ggml_tensor * dots   = ggml_sum_rows(ctx0, ggml_mul(ctx0, k4, q4));
    ggml_tensor * dots3  = ggml_reshape_3d(ctx0, dots, nt, K, H);
    ggml_tensor * logits = ggml_cont(ctx0, ggml_permute(ctx0, dots3, 1, 0, 2, 3));
    logits = ggml_scale(ctx0, logits, 1.0f / sqrtf((float) Q));
    logits = ggml_add(ctx0, logits, slot_biases);

    // alpha = softmax(logits, dim=0) -> [K, nt, H] -> permute to [H, nt, K]
    ggml_tensor * alpha    = ggml_soft_max(ctx0, logits);
    ggml_tensor * alpha_3d = ggml_cont(ctx0, ggml_permute(ctx0, alpha, 2, 1, 0, 3));

    ggml_tensor * mixed = nullptr;
    for (int64_t j = 0; j < K; ++j) {
        ggml_tensor * alpha_j = ggml_view_3d(ctx0, alpha_3d, 1, H, nt,
                alpha_3d->nb[0], alpha_3d->nb[1], (size_t) j * alpha_3d->nb[2]);
        ggml_tensor * term = ggml_mul(ctx0, cands[(size_t) j], alpha_j);
        mixed = (j == 0) ? term : ggml_add(ctx0, mixed, term);
    }
    return mixed;
}

ggml_tensor * llama_model_qwen4exp::graph::build_loop_v3_workspace_entry(
        ggml_tensor * anchor,
        const std::vector<ggml_tensor *> & prev_exits,
        int           pass_idx) {
    const auto & la      = *model.loop_adapter;
    const auto & we      = la.we;
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = anchor->ne[2];
    const float   eps    = la.rms_eps;

    ggml_tensor * a_ms  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, anchor)), 1.0f / (float) n_embd);
    ggml_tensor * rms_a = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, a_ms, 1.0f, eps));

    ggml_tensor * s_tilde = build_loop_depth_attnres_mix(
            anchor, prev_exits, we.q_proj, we.k_proj,
            we.q_hor[(size_t) pass_idx], we.slot_biases[(size_t) pass_idx], rms_a, eps);

    ggml_tensor * ns  = ggml_mul(ctx0, ggml_rms_norm(ctx0, s_tilde, eps), we.norm_s_w);
    ggml_tensor * na  = ggml_mul(ctx0, ggml_rms_norm(ctx0, anchor,  eps), we.norm_a_w);
    ggml_tensor * cat = ggml_concat(ctx0,
            ggml_reshape_2d(ctx0, ns, hc_dim, nt),
            ggml_reshape_2d(ctx0, na, hc_dim, nt), 0);
    ggml_tensor * tmp   = ggml_mul_mat(ctx0, we.entry_a, cat);
    ggml_tensor * delta = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, we.entry_b, tmp), n_embd, hc, nt);
    delta = ggml_mul(ctx0, ggml_rms_norm(ctx0, delta, eps), rms_a);

    ggml_tensor * out = ggml_add(ctx0, anchor, ggml_mul(ctx0, ggml_sub(ctx0, s_tilde, anchor), we.gs_eff[(size_t) pass_idx]));
    out               = ggml_add(ctx0, out,    ggml_mul(ctx0, delta, we.gm_eff[(size_t) pass_idx]));
    cb(out, "loop_v3_workspace_entry", pass_idx);
    return out;
}

ggml_tensor * llama_model_qwen4exp::graph::build_loop_v3_cross_pass_mixer(
        ggml_tensor * x,
        const std::vector<ggml_tensor *> & prev_taps,
        int           pass_idx,
        int           core_step) {
    const auto & la      = *model.loop_adapter;
    if ((size_t) core_step >= la.mixers.size()) {
        return x;
    }
    const auto & mx      = la.mixers[(size_t) core_step];
    if (!mx.mix_a || !mx.mix_b) {
        return x;
    }
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];
    const float   eps    = la.rms_eps;

    ggml_tensor * x_ms  = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, x)), 1.0f / (float) n_embd);
    ggml_tensor * rms_x = ggml_sqrt(ctx0, ggml_scale_bias(ctx0, x_ms, 1.0f, eps));

    ggml_tensor * m_tilde = build_loop_depth_attnres_mix(
            x, prev_taps, mx.q_proj, mx.k_proj,
            mx.q_hor[(size_t) pass_idx], mx.slot_biases[(size_t) pass_idx], rms_x, eps);

    ggml_tensor * u     = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_tilde, eps), mx.norm_w);
    ggml_tensor * tmp   = ggml_mul_mat(ctx0, mx.mix_a, ggml_reshape_2d(ctx0, u, hc_dim, nt));
    ggml_tensor * delta = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, mx.mix_b, tmp), n_embd, hc, nt);
    delta = ggml_mul(ctx0, ggml_rms_norm(ctx0, delta, eps), rms_x);

    ggml_tensor * out = ggml_add(ctx0, x,   ggml_mul(ctx0, ggml_sub(ctx0, m_tilde, x), mx.g_state_eff[(size_t) pass_idx]));
    out               = ggml_add(ctx0, out, ggml_mul(ctx0, delta, mx.g_eff[(size_t) pass_idx]));
    cb(out, "loop_v3_cross_pass_mixer", core_step);
    return out;
}

ggml_tensor * llama_model_qwen4exp::graph::build_loop_cd_hidden(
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

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);
    ggml_tensor * res_hc_init = res_hc;

    const bool use_next_layer_mix = [&]() {
        if (const char * e = std::getenv("GGML_ARIFI_QWEN4_DFLASH_MIX")) {
            return std::atoi(e) != 0;
        }
        return cparams.embeddings_layer_inp_next_mix;
    }();
    // D-MTP post_next_hc_mix for completed last layer (il=39) taps head_mix.cur at slot n_layer (=40)
    const bool tap_final_mix = use_next_layer_mix &&
            (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];

    const auto * la = model.loop_adapter.get();
    const bool hc_cascade_active = (la && la->hc_cascade && cparams.loop_passes_override != 1);
    if (!la || !la->active() || la->hc_cascade || cparams.loop_passes_override == 1) {
        for (int il = 0; il < n_layer; ++il) {
            if (!use_next_layer_mix && (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
                res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
                cb(res->t_layer_inp[il], "layer_inp", il);
                ggml_build_forward_expand(gf, res->t_layer_inp[il]);
            }

            if (hparams.is_ple(il)) {
                res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
            }

            hc_mix attn_mix = build_hc_mix(res_hc,
                    model.layers[il].hc_attn_norm,
                    model.layers[il].hc_attn_down,
                    model.layers[il].hc_attn_up,
                    model.layers[il].hc_attn_inject,
                    model.layers[il].hc_attn_down_inject,
                    il);
            ggml_tensor * cur = attn_mix.cur;

            ggml_build_forward_expand(gf, cur);

            if (use_next_layer_mix && (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
                res->t_layer_inp[il] = cur;
                cb(res->t_layer_inp[il], "layer_inp", il);
            }

            const bool crop_last_attn = (!tap_final_mix && il == n_layer - 1 && !hparams.is_recr(il) && crop_before_nextn(inp_out_ids));
            if (hparams.is_recr(il)) {
                cur = build_layer_attn_linear(inp->get_recr(), cur, il);
            } else {
                cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il, 0, -1, crop_last_attn ? inp_out_ids : nullptr);
            }

            if (!tap_final_mix && il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
                // everything below is per token, so drop the rows that produce no output
                if (!crop_last_attn) {
                    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                }
                attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

                res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
                res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
                res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
            }

            cur = build_ablate_write(cur, il);
            res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

            hc_mix ffn_mix = build_hc_mix(res_hc,
                    model.layers[il].hc_ffn_norm,
                    model.layers[il].hc_ffn_down,
                    model.layers[il].hc_ffn_up,
                    model.layers[il].hc_ffn_inject,
                    model.layers[il].hc_ffn_down_inject,
                    il);
            cur = ffn_mix.cur;

            cur = build_layer_ffn(cur, il, 0, hc_cascade_active ? ffn_mix.xn : nullptr);
            cb(cur, "ffn_out", il);

            cur = build_ablate_write(cur, il);
            res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

            if (hc_cascade_active) {
                res_hc = build_hc_cascade_hop2(res_hc, il);
            }

            res_hc = build_cvec(res_hc, il, /*apply_ablate=*/false);
            cb(res_hc, "l_last", il);
        }
    } else {
        auto maybe_tap_layer_inp = [&](int next_il) {
            if (!use_next_layer_mix && next_il >= 0 && (size_t) next_il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[next_il]) {
                res->t_layer_inp[next_il] = hc_stream_mean(ctx0, res_hc);
                cb(res->t_layer_inp[next_il], "layer_inp", next_il);
                ggml_build_forward_expand(gf, res->t_layer_inp[next_il]);
            }
        };

        auto run_layer = [&](int il, int pass) {
            const int il_mem = la->mem_layer(pass, il, hparams.n_layer_all);

            if (pass == 0 && hparams.is_ple(il)) {
                res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
            }

            hc_mix attn_mix = build_hc_mix(res_hc,
                    model.layers[il].hc_attn_norm,
                    model.layers[il].hc_attn_down,
                    model.layers[il].hc_attn_up,
                    model.layers[il].hc_attn_inject,
                    model.layers[il].hc_attn_down_inject,
                    il);
            ggml_tensor * cur = attn_mix.cur;

            ggml_build_forward_expand(gf, cur);

            const bool is_final_visit = (il < la->core_start || il >= la->core_end)
                ? (pass == 0)
                : (pass == la->num_passes - 1);
            if (use_next_layer_mix && is_final_visit && (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
                res->t_layer_inp[il] = cur;
                cb(res->t_layer_inp[il], "layer_inp", il);
            }

            const bool crop_last_attn = (!tap_final_mix && pass == 0 && il == n_layer - 1 && !hparams.is_recr(il) && crop_before_nextn(inp_out_ids));
            if (hparams.is_recr(il)) {
                cur = build_layer_attn_linear(inp->get_recr(), cur, il, pass, il_mem);
            } else {
                cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il, pass, il_mem, crop_last_attn ? inp_out_ids : nullptr);
            }

            if (!tap_final_mix && pass == 0 && il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
                if (!crop_last_attn) {
                    cur = ggml_get_rows(ctx0, cur, inp_out_ids);
                }
                attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

                res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
                res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
                res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
            }

            cur = build_ablate_write(cur, il);
            res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

            hc_mix ffn_mix = build_hc_mix(res_hc,
                    model.layers[il].hc_ffn_norm,
                    model.layers[il].hc_ffn_down,
                    model.layers[il].hc_ffn_up,
                    model.layers[il].hc_ffn_inject,
                    model.layers[il].hc_ffn_down_inject,
                    il);
            cur = ffn_mix.cur;

            cur = build_layer_ffn(cur, il, pass);
            cb(cur, "ffn_out", il);

            cur = build_ablate_write(cur, il);
            res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
            res_hc = build_cvec(res_hc, il, /*apply_ablate=*/false);
            cb(res_hc, "l_last", il);
        };

        maybe_tap_layer_inp(0);

        // 1. Prelude: [0, core_start) on pass 0
        for (int il = 0; il < la->core_start; ++il) {
            run_layer(il, 0);
            maybe_tap_layer_inp(il + 1);
        }
        ggml_tensor * anchor = res_hc;

        // 2-4. Looped core [core_start, core_end)
        const bool apply_bridges = (cparams.loop_passes_override != 2);
        if (la->depth_attnres) {
            std::vector<std::vector<ggml_tensor *>> prev_taps((size_t) la->core_len());

            // Core pass 0: [core_start, core_end)
            for (int il = la->core_start; il < la->core_end; ++il) {
                run_layer(il, 0);
                const int step = il - la->core_start;
                if ((size_t) step < la->mixers.size() && la->mixers[(size_t) step].mix_a != nullptr) {
                    prev_taps[(size_t) step].push_back(res_hc);
                }
            }
            ggml_tensor * m0       = res_hc;
            ggml_tensor * m_prev   = m0;
            ggml_tensor * m_penult = m0;
            std::vector<ggml_tensor *> prev_exits;
            prev_exits.push_back(m0);

            // Extra core passes: p = 1 .. T-1
            for (int p = 1; p < la->num_passes; ++p) {
                m_penult = m_prev;
                res_hc = apply_bridges
                    ? build_loop_v3_workspace_entry(anchor, prev_exits, p - 1)
                    : anchor;
                for (int il = la->core_start; il < la->core_end; ++il) {
                    run_layer(il, p);
                    const int step = il - la->core_start;
                    if ((size_t) step < la->mixers.size() && la->mixers[(size_t) step].mix_a != nullptr) {
                        if (apply_bridges) {
                            res_hc = build_loop_v3_cross_pass_mixer(res_hc, prev_taps[(size_t) step], p - 1, step);
                        }
                        prev_taps[(size_t) step].push_back(res_hc);
                    }
                    if (p == la->num_passes - 1 && il + 1 < la->core_end) {
                        maybe_tap_layer_inp(il + 1);
                    }
                }
                prev_exits.push_back(res_hc);
                m_prev = res_hc;
            }

            if (!apply_bridges) {
                res_hc = m0;
            } else if (la->cd_omega != 0.0f) {
                ggml_tensor * m_ref = la->cd_ref_first ? m0 : m_penult;
                res_hc = build_loop_cd_hidden(res_hc, m_ref, la->cd_omega);
            }
        } else {
            // Legacy gated_workspace / Open-Channel v4 / Adaptive-Looped v3 path
            for (int il = la->core_start; il < la->core_end; ++il) {
                run_layer(il, 0);
            }
            ggml_tensor * m0       = res_hc;
            ggml_tensor * m1       = nullptr;
            ggml_tensor * m_prev   = m0;
            ggml_tensor * m_penult = m0;

            for (int p = 1; p < la->num_passes; ++p) {
                m_penult = m_prev;
                res_hc = apply_bridges
                    ? build_loop_workspace_entry(anchor, m_prev, p - 1)
                    : anchor;
                for (int il = la->core_start; il < la->core_end; ++il) {
                    if (apply_bridges) {
                        res_hc = build_loop_cross_pass_mixer(res_hc, m_prev, p - 1, il - la->core_start);
                    }
                    run_layer(il, p);
                    if (p == la->num_passes - 1 && il + 1 < la->core_end) {
                        maybe_tap_layer_inp(il + 1);
                    }
                }
                if (p == 1) {
                    m1 = res_hc;
                }
                m_prev = res_hc;
            }

            if (!apply_bridges) {
                res_hc = m0;
            } else {
                if (cparams.loop_adaptive && la->num_passes == 3 && m1 != nullptr) {
                    // Zero-parameter 4-stream HC unit-residual syndrome early-exit (Adaptive-Looped-Qwen4)
                    float tau1 = 2.536153f;
                    float tau2 = 2.607781f;
                    if (const char * e1 = std::getenv("LLAMA_LOOP_TAU_P1"); e1 && e1[0] != '\0') {
                        tau1 = std::strtof(e1, nullptr);
                    }
                    if (const char * e2 = std::getenv("LLAMA_LOOP_TAU_P2"); e2 && e2[0] != '\0') {
                        tau2 = std::strtof(e2, nullptr);
                    }
                    const int64_t nt = m0->ne[2];
                    auto build_hc_syndrome = [&](ggml_tensor * h) -> ggml_tensor * {
                        ggml_tensor * l2    = ggml_scale_bias(ctx0, ggml_sqrt(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, h))), 1.0f, 1e-8f);
                        ggml_tensor * u     = ggml_div(ctx0, h, l2);
                        ggml_tensor * u_t   = ggml_cont(ctx0, ggml_permute(ctx0, u, 1, 0, 2, 3));
                        ggml_tensor * s_vec = ggml_reshape_3d(ctx0, ggml_sum_rows(ctx0, u_t), n_embd, 1, nt);
                        ggml_tensor * s_sq  = ggml_sum_rows(ctx0, ggml_sqr(ctx0, s_vec));
                        return ggml_scale_bias(ctx0, s_sq, -1.0f / (float) hc, (float) hc);
                    };
                    ggml_tensor * syn1   = build_hc_syndrome(m0);
                    ggml_tensor * syn2   = build_hc_syndrome(m1);
                    ggml_tensor * mask1  = ggml_step(ctx0, ggml_scale_bias(ctx0, syn1, -1.0f, tau1));
                    ggml_tensor * m2_raw = ggml_step(ctx0, ggml_scale_bias(ctx0, syn2, -1.0f, tau2));
                    ggml_tensor * not_m1 = ggml_scale_bias(ctx0, mask1, -1.0f, 1.0f);
                    ggml_tensor * mask2  = ggml_mul(ctx0, not_m1, m2_raw);
                    ggml_tensor * mask3  = ggml_mul(ctx0, not_m1, ggml_scale_bias(ctx0, m2_raw, -1.0f, 1.0f));
                    res_hc = ggml_add(ctx0,
                            ggml_add(ctx0, ggml_mul(ctx0, m0, mask1), ggml_mul(ctx0, m1, mask2)),
                            ggml_mul(ctx0, res_hc, mask3));
                    cb(res_hc, "loop_adaptive_out", -1);
                }
                if (la->cd_omega != 0.0f) {
                    ggml_tensor * m_ref = la->cd_ref_first ? m0 : m_penult;
                    res_hc = build_loop_cd_hidden(res_hc, m_ref, la->cd_omega);
                }
            }
        }
        maybe_tap_layer_inp(la->core_end);

        // 5. Coda: [core_end, n_layer) on pass 0 (with coda LoRAs on [core_end, core_end + coda_lora_layers))
        for (int il = la->core_end; il < n_layer; ++il) {
            run_layer(il, 0);
            if (il + 1 < n_layer) {
                maybe_tap_layer_inp(il + 1);
            }
        }
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    ggml_tensor * h_nextn_src = (cparams.embeddings_nextn && qwen4exp_mtp_red()) ? res_hc_init : res_hc;
    res->t_h_nextn = ggml_reshape_2d(ctx0, h_nextn_src, n_embd*hc, h_nextn_src->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (!tap_final_mix && crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    if (tap_final_mix) {
        res->t_layer_inp[n_layer] = cur;
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
        if (inp_out_ids && (crop_before_nextn(inp_out_ids) || crop_after_nextn(inp_out_ids))) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    const bool nextn_mix = layer.nextn.hc_head_norm != nullptr;
    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm &&
            (nextn_mix ? (layer.nextn.hc_head_down && layer.nextn.hc_head_up)
                       : (model.hc_head_norm && model.hc_head_down && model.hc_head_up)) &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    // a ubatch with no output row (the sequential catch-up or prefill) is only read later through its K/V
    // and (when QSA-indexed) its indexer raw/pooled K cache
    const bool kv_only = n_outputs == 0 && cparams.embeddings_nextn_masked && qwen4exp_mtp_kv_only() > 0;

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0 && hparams.dsv4_compress_ratios[il] > 0 && layer.index_k_proj != nullptr) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb, kv_only);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = kv_only ? nullptr : build_inp_out_ids();

    // chained drafting (llm_graph_context::build_mtp_chain, row 67) for dense-attention MTP sidecars
    if (!kv_only && mtp_chain_active() && inp_kpool == nullptr) {
        const int64_t hc_dim      = n_embd * hc;
        const int64_t n_embd_head = hparams.n_embd_head_v();
        const float   kq_scale    = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

        int64_t n_lead_kv = 0;
        if (qwen4exp_mtp_kv_only() > 0 && ubatch.output) {
            while (n_lead_kv < n_tokens && ubatch.output[n_lead_kv] == 0) {
                n_lead_kv++;
            }
        }

        llm_mtp_chain_arch chain;
        chain.tok_embd_w = model.tok_embd;
        chain.d2t        = model.d2t;

        chain.proj = [&](ggml_tensor * tok_in, ggml_tensor * h_in) -> ggml_tensor * {
            const int64_t nt = tok_in->ne[1];
            ggml_tensor * h_norm_b = build_norm(h_in, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
            h_norm_b = ggml_reshape_3d(ctx0, h_norm_b, n_embd, hc, nt);
            cb(h_norm_b, "mtp_hnorm", il);

            ggml_tensor * e_norm_b = build_norm(tok_in, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
            e_norm_b = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm_b, n_embd, 1, nt), n_embd, hc, nt, 1);
            cb(e_norm_b, "mtp_enorm", il);

            ggml_tensor * eh_in    = ggml_concat(ctx0, e_norm_b, h_norm_b, 0);
            ggml_tensor * res_hc_b = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2 * n_embd, hc * nt));
            cb(res_hc_b, "mtp_eh_proj", il);

            return ggml_reshape_2d(ctx0, res_hc_b, hc_dim, nt);
        };

        chain.block = [&](ggml_tensor * x, int64_t row0, int64_t width) -> ggml_tensor * {
            ggml_tensor * res_hc_b = ggml_reshape_3d(ctx0, x, n_embd, hc, width);

            hc_mix attn_mix_b = build_hc_mix(res_hc_b, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                    layer.hc_attn_inject, layer.hc_attn_down_inject, il);
            ggml_tensor * cur_b = attn_mix_b.cur;

            ggml_tensor * pos_b = build_pos_rows(inp_pos, row0, width);

            ggml_tensor * K_b = build_lora_mm(layer.wk, cur_b);
            K_b = ggml_reshape_3d(ctx0, K_b, n_embd_head, n_head_kv, width);
            K_b = build_norm(K_b, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
            K_b = build_rope(K_b, pos_b, il);

            ggml_tensor * V_b = build_lora_mm(layer.wv, cur_b);
            V_b = ggml_reshape_3d(ctx0, V_b, n_embd_head, n_head_kv, width);

            if (row0 + width <= n_lead_kv) {
                const bool red = qwen4exp_mtp_kv_only() == 2;
                build_attn_store(inp_hyb->get_attn(),
                        red ? ggml_scale(ctx0, K_b, 0.0f) : K_b,
                        red ? ggml_scale(ctx0, V_b, 0.0f) : V_b, il, row0, width);
                return nullptr;
            }

            ggml_tensor * Qfull_b = build_lora_mm(layer.wq, cur_b);
            ggml_tensor * Q_b = ggml_view_3d(ctx0, Qfull_b, n_embd_head, n_head, width,
                    ggml_element_size(Qfull_b) * n_embd_head * 2,
                    ggml_element_size(Qfull_b) * n_embd_head * 2 * n_head, 0);
            Q_b = build_norm(Q_b, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
            Q_b = build_rope(Q_b, pos_b, il);

            ggml_tensor * gate_b = ggml_view_3d(ctx0, Qfull_b, n_embd_head, n_head, width,
                    ggml_element_size(Qfull_b) * n_embd_head * 2,
                    ggml_element_size(Qfull_b) * n_embd_head * 2 * n_head,
                    ggml_element_size(Qfull_b) * n_embd_head);
            gate_b = ggml_cont_2d(ctx0, gate_b, n_embd_head * n_head, width);

            cur_b = build_attn_rows(inp_hyb->get_attn(), Q_b, K_b, V_b, row0, width, kq_scale, il);
            cur_b = ggml_mul(ctx0, cur_b, ggml_sigmoid(ctx0, gate_b));
            cur_b = build_lora_mm(layer.wo, cur_b);
            cb(cur_b, "mtp_attn_out", il);

            res_hc_b = build_hc_combine(res_hc_b, cur_b, attn_mix_b.inject, il);

            hc_mix ffn_mix_b = build_hc_mix(res_hc_b, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                    layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
            cur_b = build_layer_ffn(ffn_mix_b.cur, il);
            res_hc_b = build_hc_combine(res_hc_b, cur_b, ffn_mix_b.inject, il);
            cb(res_hc_b, "mtp_l_out", il);

            return ggml_reshape_2d(ctx0, res_hc_b, hc_dim, width);
        };

        chain.head = [&](ggml_tensor * carry, int64_t n_rows_max) -> ggml_tensor * {
            hc_mix head_mix_b = build_hc_mix(ggml_reshape_3d(ctx0, carry, n_embd, hc, carry->ne[1]),
                    nextn_mix ? layer.nextn.hc_head_norm : model.hc_head_norm,
                    nextn_mix ? layer.nextn.hc_head_down : model.hc_head_down,
                    nextn_mix ? layer.nextn.hc_head_up   : model.hc_head_up,
                    nullptr, nullptr, il);
            ggml_tensor * head_w = model.output;
            const int64_t eff_rows_max = n_rows_max > 0 ? n_rows_max : (!model.d2t ? cparams.draft_vocab_cap : 0);
            if (eff_rows_max > 0 && eff_rows_max < head_w->ne[1]) {
                head_w = ggml_view_2d(ctx0, head_w, head_w->ne[0], eff_rows_max, head_w->nb[1], 0);
            }
            return build_lora_mm(head_w, head_mix_b.cur);
        };

        build_mtp_chain(chain, tok_embd, h, inp_out_ids);
        return;
    }

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    if (kv_only) {
        // Q, attention, experts and head have no reader: update indexer K-pool (if QSA) and stop at the K/V store (row 52)
        if (inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0) {
            build_qsa_k_store(mctx_hyb, inp_kpool, cur, il, il);
        }
        const int64_t n_embd_head = hparams.n_embd_head_v();
        ggml_tensor * Kcur = build_lora_mm(layer.wk, cur);
        Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
        Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
        Kcur = build_rope(Kcur, inp_pos, il);

        ggml_tensor * Vcur = build_lora_mm(layer.wv, cur);
        Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

        const bool red = qwen4exp_mtp_kv_only() == 2;
        build_attn_store(inp_hyb->get_attn(),
                red ? ggml_scale(ctx0, Kcur, 0.0f) : Kcur,
                red ? ggml_scale(ctx0, Vcur, 0.0f) : Vcur, il);
        return;
    }

    // When masked nextn exports only output rows (e.g. D-MTP catch-up + anchor), crop dead catch-up rows
    // immediately after attention so gate/wo/hc_combine and the 256-expert MoE FFN only run on output rows.
    const bool crop_mtp_out = cparams.embeddings_nextn_masked && inp_out_ids != nullptr && n_outputs > 0 && n_outputs < n_tokens && qwen4exp_mtp_kv_only() > 0;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il, 0, -1, crop_mtp_out ? inp_out_ids : nullptr);
    if (crop_mtp_out) {
        ggml_tensor * res_flat = ggml_reshape_2d(ctx0, res_hc, n_embd * hc, n_tokens);
        res_hc = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, res_flat, inp_out_ids), n_embd, hc, n_outputs);
        if (attn_mix.inject) {
            attn_mix.inject = ggml_get_rows(ctx0, ggml_cont(ctx0, attn_mix.inject), inp_out_ids);
        }
    }
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, crop_mtp_out ? n_outputs : n_tokens);
    ggml_tensor * flat_out = (!crop_mtp_out && inp_out_ids) ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            nextn_mix ? layer.nextn.hc_head_norm : model.hc_head_norm,
            nextn_mix ? layer.nextn.hc_head_down : model.hc_head_down,
            nextn_mix ? layer.nextn.hc_head_up   : model.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    ggml_tensor * head_w = model.output;
    if (!model.d2t && cparams.draft_vocab_cap > 0 && cparams.draft_vocab_cap < head_w->ne[1]) {
        head_w = ggml_view_2d(ctx0, head_w, head_w->ne[0], cparams.draft_vocab_cap, head_w->nb[1], 0);
    }
    cur = build_lora_mm(head_w, cur);

    // reduced draft head (row 50): scatter the subset logits into a -inf target vector (dflash.cpp pattern),
    // so greedy and p over the full vector equal those over the subset (Strata mtp.cpp:629-644)
    if (model.d2t) {
        const int64_t n_draft_vocab = cur->ne[0];
        const int64_t n_outputs     = cur->ne[1];
        const int64_t n_vocab       = (int64_t) model.vocab.n_tokens();

        GGML_ASSERT(model.d2t->type == GGML_TYPE_I64 || model.d2t->type == GGML_TYPE_I32);
        GGML_ASSERT(model.d2t->ne[0] == n_draft_vocab);

        ggml_tensor * logits = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_vocab, n_outputs), -INFINITY);
        cur = ggml_set_rows(ctx0, logits,
                ggml_reshape_3d(ctx0, cur,       1,             n_draft_vocab, n_outputs),
                ggml_reshape_3d(ctx0, model.d2t, n_draft_vocab, 1,             1));
        cur = ggml_reshape_2d(ctx0, cur, n_vocab, n_outputs);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il,
                        int   pass) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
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

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool, uint32_t top_k, bool by_order,
                          bool k_only = false, bool stride_causal = false, bool decode_all_out = false) :
        mctx(mctx), kpool(kpool), top_k(top_k), by_order(by_order), k_only(k_only),
        stride_causal(stride_causal), decode_all_out(decode_all_out) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
        if (prefix_mask) {
            mctx->set_input_kpool_prefix_mask(prefix_mask, ubatch);
        }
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
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        bool res = true;

        res &= k_idxs->ne[0] == params.ubatch.n_tokens;
        if (k_only) {
            res &= params.n_outputs == 0;
        } else {
            const uint32_t n_pool = mctx->get_n_kpool();
            const bool want_prefix = by_order && params.cparams.causal_attn && n_pool > 0 && n_pool - 1 <= top_k / kpool;
            res &= (prefix_mask != nullptr) == want_prefix;
            if (prefix_mask != nullptr) {
                res &= prefix_mask->ne[0] == idx->get_n_kv();
                res &= prefix_mask->ne[1] == params.ubatch.n_tokens;
            } else {
                res &= pool_cells->ne[0] == n_pool;
                res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
                res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
            }
        }
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= pool_stride       == mctx->get_kpool_stride();
        res &= decode_all_out    == (params.n_outputs == params.ubatch.n_tokens);

        return res;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * prefix_mask   = nullptr; // [n_kv, n_tokens] causal mask in QSA cell order
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    const uint32_t top_k;
    const bool     by_order;
    const bool     k_only;
    const bool     stride_causal;
    const bool     decode_all_out;
    std::vector<ggml_tensor *> sel_nodes;
    llama_memory_hybrid_idx_context::kpool_stride pool_stride;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        bool k_only) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();
    // Hybrid QSA-PHOTON (ArifiLabs v1.3.0): when --qsa-photon-topk K is set (e.g. 512), apply top-K
    // clamping on multi-token prefill (n_tokens > 16 -> +11% prefill speed) while using exact native
    // QSA top-K (2048, O(1) 252 us/layer up to 1M) on decode (n_tokens <= 16), avoiding the O(KV)
    // Hopfield residual scan cliff at 234K-1M unless GGML_ARIFI_QSA_PHOTON_DECODE=1 opts in.
    static const bool qsa_photon_decode_env = [] {
        const char * s = std::getenv("GGML_ARIFI_QSA_PHOTON_DECODE");
        return s != nullptr && s[0] == '1';
    }();
    // ArifiLabs v1.3.1: never clamp QSA top-K below native indexer_top_k when the entire KV already fits inside
    // native top-K (keeps exact zero-indexer want_prefix on <=2K prompts), and keep full native top-K on the final
    // output-generating prompt chunk (n_outputs > 0) so cache_prompt=false matches cache_prompt=true quality & acc.
    const bool exceeds_native_topk = (n_pool > 0) && ((n_pool - 1) > (hparams.indexer_top_k / kpool));
    const bool clamp_qsa_topk = (cparams.qsa_photon_topk > 0) &&
                                ((exceeds_native_topk && n_tokens > 16 && n_outputs == 0) || !cparams.qsa_photon || qsa_photon_decode_env);
    const uint32_t top_k_eff = clamp_qsa_topk
        ? std::max<uint32_t>(kpool, std::min<uint32_t>(hparams.indexer_top_k, (uint32_t) cparams.qsa_photon_topk))
        : hparams.indexer_top_k;
    const bool want_prefix = hparams.indexer_kpool_by_order && cparams.causal_attn &&
                             n_pool > 0 && n_pool - 1 <= top_k_eff / kpool;

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool, top_k_eff, hparams.indexer_kpool_by_order, k_only,
                                                       cparams.causal_attn, n_outputs == n_tokens);

    inp->k_idxs      = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->n_kv        = mctx_idx->get_n_kv();
    inp->n_new       = mctx_hyb->get_n_kpool_new();
    inp->pool_stride = mctx_hyb->get_kpool_stride();
    // When k_only is active (kv_only MTP catch-up/prefill), omit all query selection leaves.
    // Otherwise, when every live k-pool fits inside top_k_eff, top-k selection retains all causal cells.
    if (!k_only) {
        if (want_prefix) {
            const ggml_type type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
            inp->prefix_mask = ggml_new_tensor_2d(ctx0, type, inp->n_kv, n_tokens);
            ggml_set_input(inp->prefix_mask);
        } else {
            inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
            inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
            inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
            inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
            ggml_set_input(inp->pool_cells);
            ggml_set_input(inp->pool_idxs);
            ggml_set_input(inp->pool_mask);
            ggml_set_input(inp->tail_idxs);

            // set_input fills them all, so keep them allocated even when no op reads them
            ggml_build_forward_expand(gf, inp->pool_cells);
            ggml_build_forward_expand(gf, inp->pool_idxs);
            ggml_build_forward_expand(gf, inp->pool_mask);
            ggml_build_forward_expand(gf, inp->tail_idxs);
        }
    }
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, top_k_eff / kpool) + kpool - 1;

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

void llama_model_qwen4exp::graph::build_qsa_k_store(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        int                                     il,
        int                                     il_mem) {
    if (il_mem < 0) {
        il_mem = il;
    }
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    if (mctx_hyb->has_kpool_blk()) {
        // Compact layout: mem_idx stores only raw key (1 column); pooled block keys live in mem_blk.
        ggml_tensor * packed = ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens);
        ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il_mem));
    } else {
        ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
        ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il_mem));
    }

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il_mem, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        int                                     il,
        int                                     il_mem) {
    if (il_mem < 0) {
        il_mem = il;
    }

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;

    build_qsa_k_store(mctx_hyb, inp_kpool, cur, il, il_mem);

    // Keep raw and pooled keys valid so transitions past indexer_top_k remain exact,
    // but bypass indexer Q projection, scoring, top-k, and mask scatter while all pools fit.
    if (inp_kpool->prefix_mask) {
        return inp_kpool->prefix_mask;
    }

    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il_mem, idx_dim);
    const int64_t n_pool = inp_kpool->pool_cells->ne[0];
    ggml_tensor * pooled = kpool_cache.gather_pooled_3d(inp_kpool->pool_cells, inp_kpool->pool_stride);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    const uint32_t top_k_eff = inp_kpool->top_k;
    const int64_t n_top_pool = std::min<int64_t>(n_pool, (int64_t) (top_k_eff / kpool));
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        // On multi-token prefill when KV < 2*n_sel (~4102), dense Br=32 FA beats sparse GQA Br=16 by 3x
        // while the F16 mask is <= 8 MiB. Above 2*n_sel (and on all decode/probe batches), emit compact I32 indices.
        const bool use_i32_sel = cparams.fused_top_k_indices && cparams.flash_attn &&
                                 (cparams.auto_ftki || n_tokens <= 16 || inp_kpool->n_kv >= 2 * inp_kpool->n_sel);
        if (use_i32_sel) {
            ggml_tensor * sel = ggml_top_k_indices(ctx0, inp_kpool->n_kv, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_sel, n_tokens] I32
            inp_kpool->sel_nodes.push_back(sel);
            res->add_fused_node({LLM_FUSED_OP_TOP_K_INDICES, sel, il});
            cb(sel, "indexer_sel", il);

            return sel;
        }

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    // the selection replaces the kq_mask: split it into the streams of the K view
    const int64_t n_stream = k->ne[3];
    GGML_ASSERT((sel->type == GGML_TYPE_I32 || sel->ne[0] == k->ne[2]) && sel->ne[1] % n_stream == 0);
    sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
    cb(sel, "kq_mask_qsa", il);

    static const bool qsa_photon_decode_env = [] {
        const char * s = std::getenv("GGML_ARIFI_QSA_PHOTON_DECODE");
        return s != nullptr && s[0] == '1';
    }();
    const bool use_qsa_photon_res = cparams.qsa_photon && n_tokens <= 16 &&
                                    inp->self_attn_mask.rows == nullptr &&
                                    (cparams.qsa_photon_topk == 0 || qsa_photon_decode_env);
    ggml_tensor * full_mask = use_qsa_photon_res ? inp->self_attn_mask.raw : nullptr;
    ggml_tensor * cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale,
            mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il), il, full_mask);
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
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

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, il, il_mem) : nullptr;

    // Each query head packs the query and gate together (fused QKV support #33853, preserving Looped LoRAs).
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

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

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

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, inp_kpool->n_sel, kq_scale, il_mem);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il_mem);
    }
    cb(cur, "attn_pregate", il);

    if (inp_out_ids) {
        cur  = ggml_get_rows(ctx0, cur,  inp_out_ids);
        gate = ggml_get_rows(ctx0, gate, inp_out_ids);
    }

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    ggml_tensor * attn_gated = ggml_mul(ctx0, cur, gate_sigmoid);
    cb(attn_gated, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, attn_gated);
    cur = add_loop_lora(cur, attn_gated, pass, il, LLAMA_LOOP_TARGET_QSA_O);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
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
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, il, pass);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    ggml_tensor * alpha_biased = nullptr;
    const bool has_ab_lora = cparams.loop_passes_override != 1 && model.loop_adapter &&
        (model.loop_adapter->lora(pass, il, LLAMA_LOOP_TARGET_GDN_A) != nullptr ||
         model.loop_adapter->lora(pass, il, LLAMA_LOOP_TARGET_GDN_B) != nullptr);
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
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
        cb(beta, "beta", il);
        cb(alpha, "alpha", il);
        alpha_biased = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = add_loop_lora(beta, cur, pass, il, LLAMA_LOOP_TARGET_GDN_B);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);
        cb(beta, "beta", il);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = add_loop_lora(alpha, cur, pass, il, LLAMA_LOOP_TARGET_GDN_A);
        if (l299_alpha()) {
            // lane-299 item B: bias before the reshape so MUL_MAT + ADD are adjacent (backend MUL_MAT_ADD fusion; same math)
            static const bool plant = getenv("LLAMA_L299_ALPHA_PLANT") != nullptr; // RED check: bias added twice
            alpha_biased = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
            if (plant) {
                alpha_biased = ggml_add(ctx0, alpha_biased, model.layers[il].ssm_dt);
            }
            alpha_biased = ggml_reshape_3d(ctx0, alpha_biased, num_v_heads, n_seq_tokens, n_seqs);
        } else {
            alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
            cb(alpha, "alpha", il);
            alpha_biased = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
        }
    }

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il_mem);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il_mem);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il_mem);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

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

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il_mem);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cur = add_loop_lora(cur, final_output, pass, il, LLAMA_LOOP_TARGET_GDN_OUT);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(
        ggml_tensor * cur, const int il, const int pass, ggml_tensor * hc_norm_flat) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * router_logits = nullptr;
    if (cparams.loop_passes_override != 1 && model.loop_adapter) {
        if (model.loop_adapter->hc_cascade && hc_norm_flat != nullptr &&
            (size_t) il < model.loop_adapter->cascade_routers.size() &&
            model.loop_adapter->cascade_routers[(size_t) il].valid()) {
            const auto & cr = model.loop_adapter->cascade_routers[(size_t) il];
            ggml_tensor * base_logits = build_lora_mm(model.layers[il].ffn_gate_inp, cur);
            ggml_tensor * rr = ggml_mul_mat(ctx0, cr.down_proj, hc_norm_flat);
            rr = ggml_silu(ctx0, rr);
            rr = ggml_mul_mat(ctx0, cr.up_proj, rr);
            if (model.loop_adapter->router_max_logit_delta > 0.0f) {
                const float M = model.loop_adapter->router_max_logit_delta;
                rr = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, rr, 1.0f / M)), M);
            }
            router_logits = ggml_add(ctx0, base_logits, rr);
            cb(router_logits, "ffn_moe_logits", il);
        } else if (model.loop_adapter->lora(pass, il, LLAMA_LOOP_TARGET_MOE_GATE) != nullptr) {
            router_logits = build_lora_mm(model.layers[il].ffn_gate_inp, cur);
            router_logits = add_loop_lora(router_logits, cur, pass, il, LLAMA_LOOP_TARGET_MOE_GATE);
            cb(router_logits, "ffn_moe_logits", il);
        }
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            router_logits, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp = nullptr;
        if (cparams.loop_passes_override != 1 && model.loop_adapter && model.loop_adapter->has_sh_lora(pass, il)) {
            ggml_tensor * sh_up   = build_lora_mm(model.layers[il].ffn_up_shexp, cur);
            sh_up   = add_loop_lora(sh_up,   cur, pass, il, LLAMA_LOOP_TARGET_SH_UP);
            ggml_tensor * sh_gate = build_lora_mm(model.layers[il].ffn_gate_shexp, cur);
            sh_gate = add_loop_lora(sh_gate, cur, pass, il, LLAMA_LOOP_TARGET_SH_GATE);
            ggml_tensor * sh_act  = ggml_swiglu_split(ctx0, sh_gate, sh_up);
            ffn_shexp = build_lora_mm(model.layers[il].ffn_down_shexp, sh_act);
            ffn_shexp = add_loop_lora(ffn_shexp, sh_act, pass, il, LLAMA_LOOP_TARGET_SH_DOWN);
        } else {
            ffn_shexp =
                build_ffn(cur,
                    model.layers[il].ffn_up_shexp, NULL,
                    model.layers[il].ffn_gate_shexp, NULL,
                    model.layers[il].ffn_down_shexp, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// HC-Cascade v4.0 StatelessTwoHopMoECascade: second routed top-k pass over the SAME frozen 256 experts,
// gated by u_t = sigmoid(w_u^T RMSNorm(h_post1) + b_u) and injected strictly into orthogonal target lanes (2, 3).
ggml_tensor * llama_model_qwen4exp::graph::build_hc_cascade_hop2(ggml_tensor * res_hc, const int il) {
    const auto * la = model.loop_adapter.get();
    if (!la || !la->hc_cascade || (size_t) il >= la->cascade_hop2s.size() || !la->cascade_hop2s[(size_t) il].valid()) {
        return res_hc;
    }
    if (model.layers[il].ffn_gate_inp == nullptr) {
        return res_hc;
    }
    const auto & h2 = la->cascade_hop2s[(size_t) il];
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = res_hc->ne[2];
    const int64_t n_tl   = (int64_t) la->hop2_target_lanes.size();

    // 1. Unweighted per-stream RMSNorm + per-token uncertainty gate u_t -> [1, nt]
    ggml_tensor * h_unit4     = ggml_rms_norm(ctx0, res_hc, la->rms_eps);
    ggml_tensor * h_unit_flat = ggml_reshape_2d(ctx0, h_unit4, hc_dim, nt);
    ggml_tensor * u_t         = ggml_sigmoid(ctx0, ggml_add(ctx0, ggml_mul_mat(ctx0, h2.u_gate_w, h_unit_flat), h2.u_gate_b));

    // 2. Hop-2 query: mean normalized stream + 8192 -> 64 -> 2048 adapter
    ggml_tensor * q_base  = hc_stream_mean(ctx0, h_unit4);
    ggml_tensor * q_delta = ggml_mul_mat(ctx0, h2.query_up, ggml_silu(ctx0, ggml_mul_mat(ctx0, h2.query_down, h_unit_flat)));
    ggml_tensor * q_hop2  = ggml_add(ctx0, q_base, q_delta);

    // 3. Second sequential top-k dispatch through the SAME frozen routed experts (no shared expert)
    ggml_tensor * base_logits2 = build_lora_mm(model.layers[il].ffn_gate_inp, q_hop2);
    ggml_tensor * r_delta2     = ggml_mul_mat(ctx0, h2.router_delta_up, ggml_silu(ctx0, ggml_mul_mat(ctx0, h2.router_delta_down, q_hop2)));
    if (la->router_max_logit_delta > 0.0f) {
        const float M = la->router_max_logit_delta;
        r_delta2 = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, r_delta2, 1.0f / M)), M);
    }
    ggml_tensor * router_logits2 = ggml_add(ctx0, base_logits2, r_delta2);
    ggml_tensor * exp_out2 = build_moe_ffn(q_hop2,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            router_logits2, model.layers[il].ffn_gate_up_exps);

    // 4. Orthogonal injection strictly into target_lanes (default lanes 2, 3), leaving lanes 0, 1 untouched
    ggml_tensor * exp_unit   = ggml_rms_norm(ctx0, exp_out2, la->rms_eps);
    ggml_tensor * proj       = ggml_silu(ctx0, ggml_mul_mat(ctx0, h2.out_down, exp_unit));
    ggml_tensor * lane_delta = ggml_reshape_3d(ctx0, ggml_mul_mat(ctx0, h2.out_up, proj), n_embd, n_tl, nt);
    ggml_tensor * u_t_3d     = ggml_reshape_3d(ctx0, u_t, 1, 1, nt);
    ggml_tensor * scaled     = ggml_mul(ctx0, ggml_mul(ctx0, lane_delta, h2.g_hop2_tanh), u_t_3d);

    ggml_tensor * out_hc = nullptr;
    if (hc == 4 && n_tl == 2 && la->hop2_target_lanes[0] == 2 && la->hop2_target_lanes[1] == 3) {
        ggml_tensor * l01     = ggml_cont(ctx0, ggml_view_3d(ctx0, res_hc, n_embd, 2, nt, res_hc->nb[1], res_hc->nb[2], 0));
        ggml_tensor * l23     = ggml_view_3d(ctx0, res_hc, n_embd, 2, nt, res_hc->nb[1], res_hc->nb[2], 2 * res_hc->nb[1]);
        ggml_tensor * l23_new = ggml_add(ctx0, l23, scaled);
        out_hc = ggml_concat(ctx0, l01, l23_new, 1);
    } else {
        for (int64_t s = 0; s < hc; ++s) {
            ggml_tensor * sl = ggml_view_3d(ctx0, res_hc, n_embd, 1, nt, res_hc->nb[1], res_hc->nb[2], (size_t) s * res_hc->nb[1]);
            int match = -1;
            for (int64_t k = 0; k < n_tl; ++k) {
                if (la->hop2_target_lanes[(size_t) k] == (int) s) {
                    match = (int) k;
                    break;
                }
            }
            if (match >= 0) {
                ggml_tensor * sc_s = ggml_view_3d(ctx0, scaled, n_embd, 1, nt, scaled->nb[1], scaled->nb[2], (size_t) match * scaled->nb[1]);
                sl = ggml_add(ctx0, sl, sc_s);
            } else {
                sl = ggml_cont(ctx0, sl);
            }
            out_hc = (s == 0) ? sl : ggml_concat(ctx0, out_hc, sl, 1);
        }
    }
    cb(out_hc, "hc_cascade_hop2", il);
    return out_hc;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

struct llama_model_qwen4exp::ple_row_cache {
    static constexpr uint32_t N_SETS = 1u << 17; // 524,288 rows (~38.5 MiB for IQ4_NL) to avoid re-faulting hot n-grams
    static constexpr uint32_t WAYS   = 4;

    struct set_meta {
        std::array<int32_t, WAYS> rows  = { -1, -1, -1, -1 };
        std::array<uint8_t, WAYS> order = { 0, 1, 2, 3 }; // order[0] = MRU, order[3] = LRU
    };

    size_t                row_bytes = 0;
    std::vector<set_meta> sets;
    std::vector<uint8_t>  data;
    std::mutex            mtx;

    // ArifiLabs v1.3.1: persistent background async lookahead pre-decoder (overlaps chunk k+1 NVMe + DF11 Huffman with chunk k GPU prefill)
    struct bg_job {
        std::vector<int32_t>            rows;
        const arifi_df11::mmap_reader * df11 = nullptr;
        const uint8_t *                 ple_base = nullptr;
    };
    std::mutex              bg_mtx;
    std::condition_variable bg_cv;
    bool                    bg_stop = false;
    std::deque<bg_job>      bg_queue;
    std::thread             bg_worker;

    explicit ple_row_cache(size_t row_bytes) :
        row_bytes(row_bytes),
        sets(N_SETS),
        data((size_t) N_SETS * WAYS * row_bytes) {
        GGML_ASSERT(row_bytes > 0);
    }

    ~ple_row_cache() {
        {
            std::lock_guard<std::mutex> lock(bg_mtx);
            bg_stop = true;
            bg_queue.clear();
        }
        bg_cv.notify_all();
        if (bg_worker.joinable()) {
            bg_worker.join();
        }
    }

    void run_bg_worker() {
        std::vector<int32_t>  rows;
        std::vector<int32_t>  miss;
        std::vector<uint16_t> dec_buf;
        for (;;) {
            const arifi_df11::mmap_reader * df11 = nullptr;
            const uint8_t * ple_base = nullptr;
            {
                std::unique_lock<std::mutex> lk(bg_mtx);
                bg_cv.wait(lk, [&]() { return bg_stop || !bg_queue.empty(); });
                if (bg_stop) {
                    return;
                }
                bg_job job = std::move(bg_queue.front());
                bg_queue.pop_front();
                rows     = std::move(job.rows);
                df11     = job.df11;
                ple_base = job.ple_base;
            }
            if (rows.empty()) {
                continue;
            }
            std::sort(rows.begin(), rows.end());
            rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

            miss.clear();
            miss.reserve(rows.size());
            {
                std::lock_guard<std::mutex> lock(mtx);
                for (const int32_t r : rows) {
                    if (lookup_locked(r) == nullptr) {
                        miss.push_back(r);
                    }
                }
            }
            if (miss.empty()) {
                continue;
            }

            if (df11 != nullptr) {
                const size_t n_u = miss.size();
                if (n_u >= 4) {
                    llama_memory_ranges mr_off;
                    mr_off.reserve(n_u);
                    for (size_t i = 0; i < n_u; ++i) {
                        mr_off.push_back({ df11->offset_ptr((uint64_t) miss[i]), 2 * sizeof(uint64_t) });
                    }
                    llama_prefetch(std::move(mr_off));

                    llama_memory_ranges mr_pay;
                    mr_pay.reserve(n_u);
                    for (size_t i = 0; i < n_u; ++i) {
                        size_t nb = 0;
                        const uint8_t * ptr = df11->row_ptr((uint64_t) miss[i], nb);
                        if (nb > 0) {
                            mr_pay.push_back({ ptr, nb });
                        }
                    }
                    llama_prefetch(std::move(mr_pay));
                }

                const size_t head_dim = row_bytes / sizeof(uint16_t);
                dec_buf.resize(n_u * head_dim);
                const unsigned hw = std::thread::hardware_concurrency();
                // Keep <=6 background decoder threads so Vulkan submission & GPU queues suffer zero CPU starvation.
                const unsigned n_thr = (n_u >= 256 && hw > 3) ? std::min<unsigned>(6u, std::max<unsigned>(2u, hw / 4)) : 1u;
                if (n_thr > 1) {
                    std::vector<std::thread> sub;
                    sub.reserve(n_thr - 1);
                    const size_t chunk = (n_u + n_thr - 1) / n_thr;
                    auto run_slice = [&](size_t beg, size_t end) {
                        for (size_t u = beg; u < end; ++u) {
                            df11->decode_row_bf16((uint64_t) miss[u], dec_buf.data() + u * head_dim);
                        }
                    };
                    for (unsigned t = 1; t < n_thr; ++t) {
                        const size_t beg = t * chunk;
                        if (beg >= n_u) {
                            break;
                        }
                        sub.emplace_back(run_slice, beg, std::min(n_u, beg + chunk));
                    }
                    run_slice(0, std::min(n_u, chunk));
                    for (auto & w : sub) {
                        w.join();
                    }
                } else {
                    for (size_t u = 0; u < n_u; ++u) {
                        df11->decode_row_bf16((uint64_t) miss[u], dec_buf.data() + u * head_dim);
                    }
                }

                {
                    std::lock_guard<std::mutex> lock(mtx);
                    for (size_t u = 0; u < n_u; ++u) {
                        insert_predecoded_locked(miss[u], (const uint8_t *) (dec_buf.data() + u * head_dim));
                    }
                }
            } else if (ple_base != nullptr) {
                if (miss.size() >= 4) {
                    llama_memory_ranges mr;
                    mr.reserve(miss.size());
                    for (const int32_t r : miss) {
                        mr.push_back({ ple_base + (size_t) r * row_bytes, row_bytes });
                    }
                    llama_prefetch(std::move(mr));
                }
                std::lock_guard<std::mutex> lock(mtx);
                size_t dummy = 0;
                for (const int32_t r : miss) {
                    (void) get_or_insert_locked(r, ple_base, dummy);
                }
            }
        }
    }

    void enqueue_async(std::vector<int32_t> && rows, const arifi_df11::mmap_reader * df11, const uint8_t * ple_base) {
        if (rows.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(bg_mtx);
            if (bg_stop) {
                return;
            }
            if (!bg_worker.joinable()) {
                bg_worker = std::thread([this]() { run_bg_worker(); });
            }
            if (bg_queue.size() >= 3) {
                bg_queue.pop_front();
            }
            bg_queue.push_back({ std::move(rows), df11, ple_base });
        }
        bg_cv.notify_one();
    }

    static uint32_t set_index(int32_t row) {
        uint32_t h = (uint32_t) row * 2654435761u;
        h ^= h >> 16;
        return h & (N_SETS - 1);
    }

    uint8_t * touch_locked(uint32_t si, int32_t row) {
        set_meta & s = sets[si];
        for (uint32_t p = 0; p < WAYS; ++p) {
            const uint8_t w = s.order[p];
            if (s.rows[w] == row) {
                for (uint32_t q = p; q > 0; --q) {
                    s.order[q] = s.order[q - 1];
                }
                s.order[0] = w;
                return data.data() + ((size_t) si * WAYS + w) * row_bytes;
            }
        }
        return nullptr;
    }

    const uint8_t * lookup_locked(int32_t row) {
        return touch_locked(set_index(row), row);
    }

    const uint8_t * get_or_insert_locked(int32_t row, const uint8_t * ple_base, size_t & n_faulted) {
        const uint32_t si = set_index(row);
        if (const uint8_t * hit = touch_locked(si, row)) {
            return hit;
        }
        ++n_faulted;
        set_meta & s = sets[si];
        const uint8_t victim = s.order[WAYS - 1];
        for (uint32_t q = WAYS - 1; q > 0; --q) {
            s.order[q] = s.order[q - 1];
        }
        s.order[0] = victim;
        s.rows[victim] = row;
        uint8_t * dst = data.data() + ((size_t) si * WAYS + victim) * row_bytes;
        std::memcpy(dst, ple_base + (size_t) row * row_bytes, row_bytes);
        return dst;
    }

    const uint8_t * get_or_decode_df11_locked(int32_t row, const arifi_df11::mmap_reader & df11, size_t & n_faulted) {
        const uint32_t si = set_index(row);
        if (const uint8_t * hit = touch_locked(si, row)) {
            return hit;
        }
        ++n_faulted;
        set_meta & s = sets[si];
        const uint8_t victim = s.order[WAYS - 1];
        for (uint32_t q = WAYS - 1; q > 0; --q) {
            s.order[q] = s.order[q - 1];
        }
        s.order[0] = victim;
        s.rows[victim] = row;
        uint8_t * dst = data.data() + ((size_t) si * WAYS + victim) * row_bytes;
        df11.decode_row_bf16((uint64_t) row, (uint16_t *) dst);
        return dst;
    }

    void insert_predecoded_locked(int32_t row, const uint8_t * raw_bytes) {
        const uint32_t si = set_index(row);
        if (touch_locked(si, row) != nullptr) {
            return;
        }
        set_meta & s = sets[si];
        const uint8_t victim = s.order[WAYS - 1];
        for (uint32_t q = WAYS - 1; q > 0; --q) {
            s.order[q] = s.order[q - 1];
        }
        s.order[0] = victim;
        s.rows[victim] = row;
        uint8_t * dst = data.data() + ((size_t) si * WAYS + victim) * row_bytes;
        std::memcpy(dst, raw_bytes, row_bytes);
    }
};

// Optional T1-25 lossless DF11 BF16 PLE sidecar (--ple-df11 <path.df11> or LLAMA_PLE_DF11=<path.df11>).
// Zero overhead when neither CLI flag nor env var is set.
static std::mutex  g_ple_df11_mtx;
static std::string g_ple_df11_path;
static bool        g_ple_df11_init = false;
static arifi_df11::mmap_reader g_ple_df11_reader;

void llama_set_ple_df11_path(const char * path) {
    std::lock_guard<std::mutex> lock(g_ple_df11_mtx);
    g_ple_df11_reader.close();
    g_ple_df11_path = (path != nullptr) ? std::string(path) : std::string();
    g_ple_df11_init = false;
}

bool llama_has_ple_df11_path(void) {
    std::lock_guard<std::mutex> lock(g_ple_df11_mtx);
    if (!g_ple_df11_path.empty()) {
        return true;
    }
    const char * env = std::getenv("LLAMA_PLE_DF11");
    return env != nullptr && *env != '\0';
}

static const arifi_df11::mmap_reader * qwen4exp_df11_ple_for_shape(int64_t expected_head_dim, int64_t min_rows) {
    if (!g_ple_df11_init) {
        std::lock_guard<std::mutex> lock(g_ple_df11_mtx);
        if (!g_ple_df11_init) {
            std::string path = g_ple_df11_path;
            if (path.empty()) {
                const char * env = std::getenv("LLAMA_PLE_DF11");
                if (env != nullptr && *env != '\0') {
                    path = env;
                }
            }
            if (!path.empty()) {
                if (g_ple_df11_reader.open(path)) {
                    const double raw_gib = (double) (g_ple_df11_reader.n_rows() * g_ple_df11_reader.row_len() * 2ULL) / (1024.0 * 1024.0 * 1024.0);
                    const double df11_gib = (double) g_ple_df11_reader.bytes() / (1024.0 * 1024.0 * 1024.0);
                    const double save_pct = raw_gib > 0.0 ? (1.0 - df11_gib / raw_gib) * 100.0 : 0.0;
                    LLAMA_LOG_INFO("%s: loaded lossless DF11 BF16 PLE sidecar '%s' (%" PRIu64 "x%" PRIu64 ", %.2f GiB vs %.2f GiB BF16, -%.1f%%, u8_slens=%d)\n",
                            __func__, path.c_str(), g_ple_df11_reader.n_rows(), g_ple_df11_reader.row_len(),
                            df11_gib, raw_gib, save_pct, (int) g_ple_df11_reader.u8_slens());
                } else {
                    LLAMA_LOG_WARN("%s: failed to open DF11 PLE sidecar '%s'; falling back to GGUF PLE table\n", __func__, path.c_str());
                }
            }
            g_ple_df11_init = true;
        }
    }

    if (!g_ple_df11_reader.is_open()) {
        return nullptr;
    }
    if (g_ple_df11_reader.row_len() != (uint64_t) expected_head_dim || g_ple_df11_reader.n_rows() < (uint64_t) min_rows) {
        return nullptr;
    }
    return &g_ple_df11_reader;
}

static const arifi_df11::mmap_reader * qwen4exp_df11_ple(const ggml_tensor * ple, int64_t head_dim) {
    const int64_t min_rows = (ple != nullptr) ? ple->ne[1] : 1;
    return qwen4exp_df11_ple_for_shape(head_dim, min_rows);
}

void llama_prefetch_ple_tokens(const struct llama_model * model, const llama_token * tokens, int32_t n_tokens, int32_t offset, int32_t count) {
    static const bool async_enabled = []() {
        const char * e = std::getenv("LLAMA_QWEN4_PLE_ASYNC");
        return e == nullptr || *e == '\0' || std::atoi(e) != 0;
    }();
    if (!async_enabled || model == nullptr || model->arch != LLM_ARCH_QWEN4EXP ||
        tokens == nullptr || n_tokens <= 0 || count <= 0 || offset >= n_tokens) {
        return;
    }
    const auto & hparams = model->hparams;
    const int64_t head_dim = hparams.ple_head_dim;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    if (head_dim <= 0 || n_heads <= 0 || n_gram < 2 || n_gram > LLAMA_MAX_PLE_NGRAM) {
        return;
    }

    const auto & qwen4_model = static_cast<const llama_model_qwen4exp &>(*model);
    ggml_tensor * ple = model->per_layer_tok_embd;
    const arifi_df11::mmap_reader * df11 = qwen4exp_df11_ple(ple, head_dim);
    const bool mmap_ple = (df11 == nullptr && ple != nullptr && ple->data != nullptr &&
                           ple->buffer != nullptr && ggml_backend_buffer_is_host(ple->buffer) &&
                           model->can_prefetch.count(ple) > 0);
    if (df11 == nullptr && !mmap_ple) {
        return;
    }

    std::shared_ptr<llama_model_qwen4exp::ple_row_cache> cache;
    {
        std::lock_guard<std::mutex> lock(qwen4_model.ple_cache_mtx);
        if (!qwen4_model.ple_cache) {
            const size_t row_bytes = (df11 != nullptr) ? (size_t) head_dim * sizeof(uint16_t) : ple->nb[1];
            qwen4_model.ple_cache = std::make_shared<llama_model_qwen4exp::ple_row_cache>(row_bytes);
            LLAMA_LOG_INFO("%s: enabled 4-way RAM hot-row cache (%zu MiB) with direct GPU PLE upload (type=%s)\n",
                __func__, (qwen4_model.ple_cache->data.size()) >> 20, df11 != nullptr ? "DF11-BF16" : ggml_type_name(ple->type));
        }
        cache = qwen4_model.ple_cache;
    }
    if (!cache) {
        return;
    }

    const int64_t beg = std::max<int64_t>(0, offset);
    const int64_t end = std::min<int64_t>(n_tokens, beg + count);
    if (beg >= end) {
        return;
    }

    const llama_token eos = hparams.ple_eos_token_id;
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : eos;
    const int64_t max_rows = (df11 != nullptr) ? (int64_t) df11->n_rows() : ple->ne[1];

    std::vector<int32_t> row_ids;
    row_ids.reserve((size_t) (end - beg) * (size_t) n_heads);
    for (int64_t i = beg; i < end; ++i) {
        int64_t ctx[LLAMA_MAX_PLE_NGRAM];
        const llama_token t0 = tokens[i];
        ctx[0] = (t0 == LLAMA_TOKEN_NULL) ? img_tok : t0;
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const llama_token t = (cut || i - s < 0) ? LLAMA_TOKEN_NULL : tokens[i - s];
            const llama_token tv = (t == LLAMA_TOKEN_NULL) ? (i - s < 0 ? LLAMA_TOKEN_NULL : img_tok) : t;
            cut = cut || tv < 0 || tv == eos;
            ctx[s] = cut ? eos : tv;
        }
        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                const int32_t rid = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
                if (rid >= 0 && rid < max_rows) {
                    row_ids.push_back(rid);
                }
            }
        }
    }

    cache->enqueue_async(std::move(row_ids), df11, mmap_ple ? (const uint8_t *) ple->data : nullptr);
}

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx,
                        std::shared_ptr<llama_model_qwen4exp::ple_row_cache> cache) :
        model(model), mctx(mctx), cache(std::move(cache)) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        if (emb != nullptr) {
            return emb->ne[1] == params.ubatch.n_tokens;
        }
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens] (fallback path)
    ggml_tensor * emb  = nullptr;   // F32 [ple_head_dim * ple_n_heads, n_tokens] (direct host-dequantized path)

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;
    std::shared_ptr<llama_model_qwen4exp::ple_row_cache> cache;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
    std::vector<int32_t>     idx_buf;
    std::vector<int32_t>     miss_rows;
    std::vector<uint32_t>    miss_slots;
    std::vector<uint16_t>    df11_decode_buf;
    std::vector<float>       host_emb;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    idx_buf.resize((size_t) n_heads * n_tokens);
    int32_t * idx = idx_buf.data();

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        int64_t ctx[LLAMA_MAX_PLE_NGRAM];
        GGML_ASSERT(n_gram <= LLAMA_MAX_PLE_NGRAM);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    ggml_tensor * ple = model.per_layer_tok_embd;
    size_t n_faulted = 0;

    if (emb != nullptr) {
        const int64_t head_dim = hparams.ple_head_dim;
        const arifi_df11::mmap_reader * df11 = qwen4exp_df11_ple(ple, head_dim);
        GGML_ASSERT(df11 != nullptr || (ple != nullptr && ple->data != nullptr));
        const size_t  n_total  = idx_buf.size();
        const uint8_t * ple_base = (ple != nullptr) ? (const uint8_t *) ple->data : nullptr;
        const ggml_to_float_t to_float = (ple != nullptr) ? ggml_get_type_traits(ple->type)->to_float : nullptr;
        const bool has_scale = model.per_layer_tok_embd_s != nullptr;
        const float ple_scale = has_scale ? model.per_layer_tok_embd_scale : 1.0f;

        host_emb.resize(n_total * (size_t) head_dim);

        auto dequant_row = [&](const uint8_t * raw, float * dst) {
            switch (ple->type) {
                case GGML_TYPE_F32:
                    std::memcpy(dst, raw, (size_t) head_dim * sizeof(float));
                    break;
                case GGML_TYPE_F16:
                    ggml_fp16_to_fp32_row((const ggml_fp16_t *) raw, dst, head_dim);
                    break;
                case GGML_TYPE_BF16:
                    ggml_bf16_to_fp32_row((const ggml_bf16_t *) raw, dst, head_dim);
                    break;
                default:
                    GGML_ASSERT(to_float != nullptr);
                    to_float(raw, dst, head_dim);
                    break;
            }
            if (has_scale) {
                for (int64_t d = 0; d < head_dim; ++d) {
                    dst[d] *= ple_scale;
                }
            }
        };

        const int64_t max_rows = (df11 != nullptr) ? (int64_t) df11->n_rows() : ple->ne[1];
        for (size_t k = 0; k < n_total; ++k) {
            GGML_ASSERT(idx[k] >= 0 && idx[k] < max_rows);
        }

        if (df11 != nullptr) {
            // 2-stage OS batch prefetch (offsets table -> compressed BF16 row payloads) so NVMe runs at full queue depth.
            auto prefetch_df11_rows = [&](const int32_t * rids, size_t n_rids) {
                if (n_rids < 4) {
                    return;
                }
                llama_memory_ranges mr_off;
                mr_off.reserve(n_rids);
                for (size_t i = 0; i < n_rids; ++i) {
                    mr_off.push_back({ df11->offset_ptr((uint64_t) rids[i]), 2 * sizeof(uint64_t) });
                }
                llama_prefetch(std::move(mr_off));

                llama_memory_ranges mr_pay;
                mr_pay.reserve(n_rids);
                for (size_t i = 0; i < n_rids; ++i) {
                    size_t nb = 0;
                    const uint8_t * ptr = df11->row_ptr((uint64_t) rids[i], nb);
                    if (nb > 0) {
                        mr_pay.push_back({ ptr, nb });
                    }
                }
                llama_prefetch(std::move(mr_pay));
            };

            auto bf16_to_host_emb = [&](const uint16_t * src_bf16, float * dst) {
                ggml_bf16_to_fp32_row((const ggml_bf16_t *) src_bf16, dst, head_dim);
                if (has_scale) {
                    for (int64_t d = 0; d < head_dim; ++d) {
                        dst[d] *= ple_scale;
                    }
                }
            };

            if (cache != nullptr && cache->row_bytes == (size_t) head_dim * sizeof(uint16_t)) {
                miss_rows.clear();
                miss_slots.clear();
                {
                    std::lock_guard<std::mutex> lock(cache->mtx);
                    for (size_t k = 0; k < n_total; ++k) {
                        if (const uint8_t * hit = cache->lookup_locked(idx[k])) {
                            bf16_to_host_emb((const uint16_t *) hit, host_emb.data() + k * (size_t) head_dim);
                        } else {
                            miss_slots.push_back((uint32_t) k);
                            miss_rows.push_back(idx[k]);
                        }
                    }
                }

                if (!miss_rows.empty()) {
                    std::sort(miss_rows.begin(), miss_rows.end());
                    miss_rows.erase(std::unique(miss_rows.begin(), miss_rows.end()), miss_rows.end());
                    const size_t n_unique = miss_rows.size();
                    n_faulted += n_unique;

                    prefetch_df11_rows(miss_rows.data(), n_unique);

                    df11_decode_buf.resize(n_unique * (size_t) head_dim);
                    const unsigned hw = std::thread::hardware_concurrency();
                    const unsigned n_thr = (n_unique >= 128 && hw > 1) ? std::min<unsigned>(12u, std::max<unsigned>(2u, hw / 2)) : 1u;
                    if (n_thr > 1) {
                        std::vector<std::thread> workers;
                        workers.reserve(n_thr - 1);
                        const size_t chunk = (n_unique + n_thr - 1) / n_thr;
                        auto run_slice = [&](size_t beg, size_t end) {
                            for (size_t u = beg; u < end; ++u) {
                                df11->decode_row_bf16((uint64_t) miss_rows[u], df11_decode_buf.data() + u * (size_t) head_dim);
                            }
                        };
                        for (unsigned t = 1; t < n_thr; ++t) {
                            const size_t beg = t * chunk;
                            if (beg >= n_unique) {
                                break;
                            }
                            const size_t end = std::min(n_unique, beg + chunk);
                            workers.emplace_back(run_slice, beg, end);
                        }
                        run_slice(0, std::min(n_unique, chunk));
                        for (auto & w : workers) {
                            w.join();
                        }
                    } else {
                        for (size_t u = 0; u < n_unique; ++u) {
                            df11->decode_row_bf16((uint64_t) miss_rows[u], df11_decode_buf.data() + u * (size_t) head_dim);
                        }
                    }

                    {
                        std::lock_guard<std::mutex> lock(cache->mtx);
                        for (size_t u = 0; u < n_unique; ++u) {
                            cache->insert_predecoded_locked(miss_rows[u], (const uint8_t *) (df11_decode_buf.data() + u * (size_t) head_dim));
                        }
                    }

                    for (const uint32_t k : miss_slots) {
                        const auto it = std::lower_bound(miss_rows.begin(), miss_rows.end(), idx[k]);
                        const size_t u = (size_t) (it - miss_rows.begin());
                        bf16_to_host_emb(df11_decode_buf.data() + u * (size_t) head_dim, host_emb.data() + (size_t) k * (size_t) head_dim);
                    }
                    miss_rows.clear();
                    miss_slots.clear();
                }
            } else {
                n_faulted = n_total;
                const float scale = has_scale ? ple_scale : 1.0f;
                miss_rows.assign(idx, idx + n_total);
                std::sort(miss_rows.begin(), miss_rows.end());
                miss_rows.erase(std::unique(miss_rows.begin(), miss_rows.end()), miss_rows.end());
                prefetch_df11_rows(miss_rows.data(), miss_rows.size());
                miss_rows.clear();

                const unsigned hw = std::thread::hardware_concurrency();
                const unsigned n_thr = (n_total >= 128 && hw > 1) ? std::min<unsigned>(8u, std::max<unsigned>(2u, hw / 2)) : 1u;
                if (n_thr > 1) {
                    std::vector<std::thread> workers;
                    workers.reserve(n_thr - 1);
                    const size_t chunk = (n_total + n_thr - 1) / n_thr;
                    auto run_slice = [&](size_t beg, size_t end) {
                        for (size_t k = beg; k < end; ++k) {
                            df11->decode_row_f32((uint64_t) idx[k], host_emb.data() + k * (size_t) head_dim, scale);
                        }
                    };
                    for (unsigned t = 1; t < n_thr; ++t) {
                        const size_t beg = t * chunk;
                        if (beg >= n_total) {
                            break;
                        }
                        const size_t end = std::min(n_total, beg + chunk);
                        workers.emplace_back(run_slice, beg, end);
                    }
                    run_slice(0, std::min(n_total, chunk));
                    for (auto & w : workers) {
                        w.join();
                    }
                } else {
                    for (size_t k = 0; k < n_total; ++k) {
                        df11->decode_row_f32((uint64_t) idx[k], host_emb.data() + k * (size_t) head_dim, scale);
                    }
                }
            }
        } else if (cache != nullptr) {
            if (model.can_prefetch.count(ple)) {
                miss_rows.clear();
                std::lock_guard<std::mutex> lock(cache->mtx);
                for (size_t k = 0; k < n_total; ++k) {
                    if (cache->lookup_locked(idx[k]) == nullptr) {
                        miss_rows.push_back(idx[k]);
                    }
                }
            }
            if (!miss_rows.empty()) {
                llama_prefetch_rows(ple, miss_rows.data(), miss_rows.size());
                miss_rows.clear();
            }

            std::lock_guard<std::mutex> lock(cache->mtx);
            for (size_t k = 0; k < n_total; ++k) {
                const uint8_t * raw = cache->get_or_insert_locked(idx[k], ple_base, n_faulted);
                dequant_row(raw, host_emb.data() + k * (size_t) head_dim);
            }
        } else {
            n_faulted = n_total;
            for (size_t k = 0; k < n_total; ++k) {
                const uint8_t * raw = ple_base + (size_t) idx[k] * ple->nb[1];
                dequant_row(raw, host_emb.data() + k * (size_t) head_dim);
            }
        }

        ggml_backend_tensor_set(emb, host_emb.data(), 0, host_emb.size() * sizeof(float));
    } else {
        n_faulted = idx_buf.size();
        if (model.can_prefetch.count(ple)) {
            llama_prefetch_rows(ple, idx_buf.data(), idx_buf.size());
        }

        ggml_backend_tensor_set(rows, idx_buf.data(), 0, idx_buf.size()*ggml_element_size(rows));
    }

    // lane-298 item 5 (Strata --ple-io semantics): the lazy PLE table is a file mapping, and on Windows every gathered
    // row page stays in the working set (~64 KiB per novel token). Once the rows faulted since the last trim could
    // fill LLAMA_PLE_RELEASE_MIB (default 256), ONE VirtualUnlock over the whole table drops them to standby; later
    // reads soft-refault. With the 4-way RAM cache (#33976), only cache misses fault the mapping.
    static const bool release = getenv("LLAMA_PLE_RELEASE") == nullptr || std::string(getenv("LLAMA_PLE_RELEASE")) != "0";
    static const size_t budget = (getenv("LLAMA_PLE_RELEASE_MIB") ? strtoull(getenv("LLAMA_PLE_RELEASE_MIB"), nullptr, 10) : 256) << 20;
    static size_t since = 0;
    static bool mapped = true;
    const ggml_tensor * tab = model.per_layer_tok_embd;
    const arifi_df11::mmap_reader * df11_trim = qwen4exp_df11_ple(tab, hparams.ple_head_dim);
    if (release && mapped && n_faulted > 0) {
        if (df11_trim != nullptr && df11_trim->raw_base() != nullptr) {
            // Each DF11 row is ~350 B payload + 5 B metadata; 1024 B/row is still ~2.8x conservative
            // while avoiding 230 ms Windows VirtualUnlock stalls every ~8 s during long-context prefill.
            since += n_faulted * 1024;
            if (since >= budget) {
                const int64_t t0 = ggml_time_us();
                if (!llama_release_mapped_pages(const_cast<void *>(static_cast<const void *>(df11_trim->raw_base())), df11_trim->bytes())) {
                    mapped = false;
                } else {
                    LLAMA_LOG_INFO("%s: DF11 PLE trim: %zu MiB budget hit, table unlock %.2f ms\n", __func__, budget >> 20,
                            (ggml_time_us() - t0) / 1000.0);
                }
                since = 0;
            }
        } else if (tab && tab->data && tab->buffer && ggml_backend_buffer_is_host(tab->buffer)) {
            since += n_faulted * std::max<size_t>(tab->nb[1], 4096); // upper bound: each row on its own page
            if (since >= budget) {
                const int64_t t0 = ggml_time_us();
                if (!llama_release_mapped_pages(tab->data, ggml_nbytes(tab))) {
                    mapped = false; // not a file mapping (or no OS call): never try again
                    LLAMA_LOG_WARN("%s: PLE release off: table is not a file mapping\n", __func__);
                } else {
                    LLAMA_LOG_WARN("%s: PLE trim: %zu MiB budget hit, table unlock %.2f ms\n", __func__, budget >> 20,
                            (ggml_time_us() - t0) / 1000.0);
                }
                since = 0;
            }
        }
    }
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;
    const auto & qwen4_model = static_cast<const llama_model_qwen4exp &>(model);
    ggml_tensor * ple = model.per_layer_tok_embd;

    static const bool ple_cache_enabled = []() {
        const char * env = std::getenv("LLAMA_QWEN4_PLE_CACHE");
        return env == nullptr || *env == '\0' || std::atoi(env) != 0;
    }();
    const bool type_ok = ple != nullptr &&
        ple->ne[0] == hparams.ple_head_dim &&
        ple->nb[0] == ggml_type_size(ple->type) &&
        (size_t) ple->nb[1] >= ggml_row_size(ple->type, hparams.ple_head_dim) && (
            ple->type == GGML_TYPE_F32 ||
            ple->type == GGML_TYPE_F16 ||
            ple->type == GGML_TYPE_BF16 ||
            ggml_get_type_traits(ple->type)->to_float != nullptr);
    const arifi_df11::mmap_reader * df11 = qwen4exp_df11_ple(ple, hparams.ple_head_dim);
    const bool use_direct_ple = df11 != nullptr || (ple_cache_enabled && type_ok &&
        ple->buffer != nullptr && ggml_backend_buffer_is_host(ple->buffer));

    if (use_direct_ple) {
        std::shared_ptr<llama_model_qwen4exp::ple_row_cache> cache;
        if (df11 != nullptr || (ple->data != nullptr && model.can_prefetch.count(ple) > 0)) {
            std::lock_guard<std::mutex> lock(qwen4_model.ple_cache_mtx);
            if (!qwen4_model.ple_cache) {
                const size_t row_bytes = df11 != nullptr ? (size_t) hparams.ple_head_dim * sizeof(uint16_t) : ple->nb[1];
                qwen4_model.ple_cache = std::make_shared<llama_model_qwen4exp::ple_row_cache>(row_bytes);
                LLAMA_LOG_INFO("%s: enabled 4-way RAM hot-row cache (%zu MiB) with direct GPU PLE upload (type=%s)\n",
                    __func__, (qwen4_model.ple_cache->data.size()) >> 20, df11 != nullptr ? "DF11-BF16" : ggml_type_name(ple->type));
            }
            cache = qwen4_model.ple_cache;
        }

        // dequantizing host-resident PLE rows on the host avoids splitting the graph across backends
        auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn(), std::move(cache));
        ple_inp->emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.ple_head_dim * n_heads, n_tokens);
        ggml_set_input(ple_inp->emb);
        ggml_tensor * emb = ple_inp->emb;
        cb(emb, "ple_embd", -1);
        res->add_input(std::move(ple_inp));
        return emb;
    }

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn(), nullptr);

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;
    if (l299_layout()) {
        // lane-299: one transpose-copy of the history and one cast of the [hc_dim, kern] kernel replace the
        // per-tap CONTs and casts; tap views have contiguous rows (same values, same add order).
        // b12898 #33380 loads ple_conv1d as 3D [kern, 1, hc_dim], so reshape to 2D [kern, hc_dim] first.
        ggml_tensor * conv_out = nullptr;
        static const bool plant = getenv("LLAMA_L299_LAYOUT_PLANT") != nullptr; // RED check: shifted tap-0 history
        ggml_tensor * w_2d = ggml_reshape_2d(ctx0, w, kern, hc_dim);
        ggml_tensor * w_t = ggml_transpose(ctx0, w_2d);
        ggml_tensor * w_all = w_t->type == GGML_TYPE_F32 ? ggml_cont(ctx0, w_t) : ggml_cast(ctx0, w_t, GGML_TYPE_F32);
        ggml_tensor * pt = ggml_cont(ctx0, ggml_permute(ctx0, padded, 1, 0, 2, 3)); // [hc_dim, hist + T, n_seqs]
        for (int64_t k = 0; k < kern; ++k) {
            int64_t start = hist - (kern - 1 - k) * dil;
            if (plant && k == 0 && hist > 0) {
                start = 1;
            }
            ggml_tensor * shifted = ggml_view_3d(ctx0, pt, hc_dim, n_seq_tokens, n_seqs,
                    pt->nb[1], pt->nb[2], start * pt->nb[1]);
            ggml_tensor * wk = ggml_view_1d(ctx0, w_all, hc_dim, k * w_all->nb[1]);
            ggml_tensor * term = ggml_mul(ctx0, shifted, wk);
            conv_out = conv_out ? ggml_add(ctx0, conv_out, term) : term;
        }
        conv_out = ggml_silu(ctx0, conv_out);
        conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
        cb(conv_out, "ple_conv_out", il);
        return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
    }

    ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
    ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
    ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
    ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
    ggml_tensor * conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
