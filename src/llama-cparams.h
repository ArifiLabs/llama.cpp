#pragma once

#include "llama.h"
#include "llama-ext.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    bool     rs_replay;       // roll back by replaying kept tokens instead of keeping n_rs_seq snapshots
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool dspark_greedy = false;      // skip DSpark RNN probabilistic draw subgraph when all seqs are greedy
    bool logits_argmax_only = false; // ArifiLabs v1.3.0: caller only reads exact argmax per output row from logits
    int32_t logits_top_k    = 0;     // ArifiLabs v1.3.0: >0 (1..32) caller only reads exact top-k ids & values per output row
    bool mtp_chain;               // chained MTP drafting (build_mtp_chain)
    int32_t     mtp_chain_top_k;
    int32_t     mtp_chain_sub;
    int32_t     draft_vocab_cap       = 0; // ArifiLabs v1.2.7/v1.3.0: zero-copy [0, cap) output.weight row cap for speculative drafters (0 = full vocab)
    int32_t     draft_vocab_extra_beg = 0; // ArifiLabs v1.3.0: optional 2nd zero-copy ASCII-char slice start (Gemma/Nemotron/Nanbeige 262K vocabs)
    int32_t     draft_vocab_extra_len = 0; // ArifiLabs v1.3.0: optional 2nd zero-copy ASCII-char slice length (0 = single slice)
    int32_t     mtp_chain_pen_k;
    float       mtp_chain_pen_strength;
    bool        mtp_chain_check;
    llama_token mtp_chain_hist[LLAMA_MTP_CHAIN_HIST_MAX];
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;    // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_top_k_indices; // use direct-indexed I32 sparse attention indices (skips [n_kv, n_tokens] FP16 mask)
    bool auto_ftki;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool auto_fkvr;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool kv_quantized;       // quantized K or V cache: the cache may rotate Q/K/V and the attention output
    bool loop_think_only = false; // dynamic T-pass inside <think>...</think>, 1-pass outside
    bool loop_prompt_split = false; // Prompt-Split (T_prompt=1 -> T_gen=T): bypass bridges on prompt prefill, apply on decode
    bool loop_adaptive = false; // 4-stream HC syndrome adaptive early-exit (T=3)
    int32_t loop_passes_override = 0; // 0 = adapter default T, 1 = 1-pass base model, 2 = prompt-split prefill (no bridges, emit m0)
    bool    lora_enabled         = true; // SoloSpec fast zero-reserve LoRA toggle (false skips LoRA matmuls on verify)
    int32_t lora_row_start       = 0;    // SoloSpec one-pass row-selective LoRA start row (0 = all rows)
    bool    qsa_photon       = false; // opt-in native Vulkan PHOTON-Hopfield QSA residual
    float   qsa_photon_alpha = 1.0f;  // QSA Hopfield residual mass multiplier
    int32_t qsa_photon_topk  = 0;     // clamp QSA raw selection budget (0 = model default)
    float   photon_open      = -1.0f; // opt-in native Vulkan PHOTON-Hopfield dense KV open ratio (< 0 = disabled)
    uint32_t kv_size_init    = 0;     // initial KV cells per sequence for dynamic KV growth (0 = disabled)
    uint32_t kv_tail         = 0;     // opt-in native Vulkan FP16 KV precision tail size (0 = disabled)
    uint32_t moe_k           = 0;     // runtime MoE active-expert count override (0 = model default)
    uint32_t moe_coprune     = 0;     // opt-in LuckySpec CoPrune mode (0=off, 1=safe, 2=balanced, 3=fast)
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool moe_random_routing; // benchmark only: random expert ids in the MoE GEMMs

    size_t moe_cache_size;
    float  moe_cache_cpu_share;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_layer_inp_next_mix; // qwen4exp: capture post-HC-mix attn_mix.cur instead of hc_stream_mean
    uint32_t embeddings_layer_inp_rows; // > 0: extracted layer inputs past the first KV-shared layer are valid only for the last N rows of each ubatch
    uint32_t embeddings_layer_inp_min_rows; // the row window applies only to a ubatch with at least this many rows (0 = any)
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()
    bool embeddings_dev;           // write res->t_embd rows to a device buffer instead of host, see llama_set_embeddings_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;

    // DFly2: [n_layer()] capture sparse indexer selection masks for paired target DSA layers
    std::vector<bool> dfly_capture_sel;
};
