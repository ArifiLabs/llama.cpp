#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

struct llama_model;

enum llama_loop_target : int {
    LLAMA_LOOP_TARGET_GDN_QKV  = 0,
    LLAMA_LOOP_TARGET_GDN_Z    = 1,
    LLAMA_LOOP_TARGET_GDN_A    = 2,
    LLAMA_LOOP_TARGET_GDN_B    = 3,
    LLAMA_LOOP_TARGET_GDN_OUT  = 4,
    LLAMA_LOOP_TARGET_QSA_Q    = 5,
    LLAMA_LOOP_TARGET_QSA_K    = 6,
    LLAMA_LOOP_TARGET_QSA_V    = 7,
    LLAMA_LOOP_TARGET_QSA_O    = 8,
    LLAMA_LOOP_TARGET_MOE_GATE = 9,
    LLAMA_LOOP_TARGET_SH_GATE  = 10,
    LLAMA_LOOP_TARGET_SH_UP    = 11,
    LLAMA_LOOP_TARGET_SH_DOWN  = 12,
    LLAMA_LOOP_TARGET_MLP_GATE = 13,
    LLAMA_LOOP_TARGET_MLP_UP   = 14,
    LLAMA_LOOP_TARGET_MLP_DOWN = 15,
    LLAMA_LOOP_TARGET_DSV41_WQ_A = 16,
    LLAMA_LOOP_TARGET_DSV41_WQ_B = 17,
    LLAMA_LOOP_TARGET_DSV41_WKV  = 18,
    LLAMA_LOOP_TARGET_DSV41_WO_A = 19,
    LLAMA_LOOP_TARGET_DSV41_WO_B = 20,
    LLAMA_LOOP_TARGET_COUNT    = 21,
};

struct llama_loop_lora_pair {
    ggml_tensor * a     = nullptr; // [in_dim, rank] F32
    ggml_tensor * b_eff = nullptr; // [rank, out_dim] F32 (alpha/rank * pass_gate pre-folded)
    int in_dim  = 0;
    int out_dim = 0;
    int rank    = 0;

    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

struct llama_loop_workspace_entry {
    ggml_tensor * norm_s_w = nullptr; // [n_embd, hc] F32 (nullptr for unscaled RMSNorm, e.g. sushi-dsv41-loop-v1)
    ggml_tensor * norm_a_w = nullptr; // [n_embd, hc] F32
    ggml_tensor * entry_a  = nullptr; // [2 * hc_dim, entry_rank] F32 (shared-entry mode)
    ggml_tensor * entry_b  = nullptr; // [entry_rank, hc_dim] F32 (shared-entry mode)
    std::vector<ggml_tensor *> entry_a_pass; // [extra_passes] -> [2 * n_embd, entry_rank] F32 (per-stream mode)
    std::vector<ggml_tensor *> entry_b_pass; // [extra_passes] -> [entry_rank, n_embd] F32 (per-stream mode)
    std::vector<bool>          entry_is_zero; // [extra_passes] -> true iff gs==0 && gm==0
    std::vector<ggml_tensor *> gs_eff; // [extra_passes] -> [n_embd, hc] F32 (tanh pre-folded; g_open_eff for Loop4-HC v3)
    std::vector<ggml_tensor *> gm_eff; // [extra_passes] -> [n_embd, hc] F32 (g_mix_eff for Loop4-HC v3)
    // Loop4-HC v3.0 Depth-AttnRes fields (non-null iff adapter.depth_attnres == true)
    ggml_tensor * q_proj = nullptr; // [n_embd, query_dim, hc] F32
    ggml_tensor * k_proj = nullptr; // [n_embd, query_dim, hc] F32
    std::vector<ggml_tensor *> q_hor;       // [extra_passes] -> [query_dim, 1, hc] F32
    std::vector<ggml_tensor *> slot_biases; // [extra_passes] -> [p + 1, 1, hc] F32
    bool per_stream = false;
};

struct llama_loop_cross_pass_mixer {
    ggml_tensor * norm_w = nullptr; // [n_embd, hc] F32 (1 + w pre-folded for Loop4-HC v3)
    ggml_tensor * mix_a  = nullptr; // [hc_dim, mixer_rank] F32
    ggml_tensor * mix_b  = nullptr; // [mixer_rank, hc_dim] F32
    std::vector<ggml_tensor *> g_eff;           // [extra_passes] -> [n_embd, hc] F32 (gamma_eff for Loop4-HC v3)
    std::vector<ggml_tensor *> one_plus_dk_eff; // [extra_passes] -> [n_embd, hc] F32 (1 + delta_kappa, v1/v2/v4)
    // Loop4-HC v3.0 Depth-AttnRes fields
    ggml_tensor * q_proj = nullptr; // [n_embd, query_dim, hc] F32
    ggml_tensor * k_proj = nullptr; // [n_embd, query_dim, hc] F32
    std::vector<ggml_tensor *> q_hor;       // [extra_passes] -> [query_dim, 1, hc] F32
    std::vector<ggml_tensor *> slot_biases; // [extra_passes] -> [p + 1, 1, hc] F32
    std::vector<ggml_tensor *> g_state_eff; // [extra_passes] -> [n_embd, hc] F32 (tanh pre-folded)
};

struct llama_hc_cascade_router_refine {
    ggml_tensor * down_proj = nullptr; // [hc_dim, rank]
    ggml_tensor * up_proj   = nullptr; // [rank, n_expert]

    bool valid() const { return down_proj != nullptr && up_proj != nullptr; }
};

struct llama_hc_cascade_hop2 {
    ggml_tensor * u_gate_w          = nullptr; // [hc_dim, 1] F32
    ggml_tensor * u_gate_b          = nullptr; // [1, 1] F32
    ggml_tensor * query_down        = nullptr; // [hc_dim, query_rank]
    ggml_tensor * query_up          = nullptr; // [query_rank, n_embd]
    ggml_tensor * router_delta_down = nullptr; // [n_embd, router_rank]
    ggml_tensor * router_delta_up   = nullptr; // [router_rank, n_expert]
    ggml_tensor * out_down          = nullptr; // [n_embd, out_rank]
    ggml_tensor * out_up            = nullptr; // [out_rank, num_target_lanes * n_embd]
    ggml_tensor * g_hop2_tanh       = nullptr; // [n_embd, num_target_lanes] F32 (tanh pre-folded)

    bool valid() const {
        return u_gate_w != nullptr && u_gate_b != nullptr &&
               query_down != nullptr && query_up != nullptr &&
               router_delta_down != nullptr && router_delta_up != nullptr &&
               out_down != nullptr && out_up != nullptr && g_hop2_tanh != nullptr;
    }
};

// Backend-agnostic looped recurrent-core adapter (e.g. Loop4-HC v3.0, Adaptive-Looped-Qwen4, HC-Cascade v4.0, Looped-Qwen3.8-Flash-Next).
// Loads FP32/BF16/F16 .safetensors + optional sibling .json into ggml backend buffers on the model's devices.
struct llama_loop_adapter {
    int   num_passes       = 1;     // T (2..8 when active)
    int   core_start       = 16;    // inclusive physical layer
    int   core_end         = 32;    // exclusive physical layer
    int   coda_lora_layers = 8;     // layers [core_end, core_end + coda_lora_layers)
    int   t_max            = -1;    // checkpoint trained T_max (< 2 => unclamped)
    float lora_alpha       = 32.0f;
    float cd_omega         = 0.0f;  // optional LoopCD-Hidden weight
    bool  cd_ref_first     = false; // false = "prev" (m_{T-2}), true = "first" (m_0)
    bool  delta_rms_match  = false; // Open-Channel v4 / Adaptive-Looped v3: per-stream RMS-match delta to target stream + tanh gates
    bool  s_hat_rms_match  = false; // Adaptive-Looped v3: s_hat = rms_match(ns, anchor) instead of ns * rms(anchor)
    bool  depth_attnres    = false; // Loop4-HC v3.0: Depth-AttnRes WorkspaceEntry + post-layer CrossPassMixers
    bool  hc_cascade       = false; // HC-Cascade v4.0: 1.00x KV/GDN 4-stream router refiner + stateless 2-hop MoE cascade
    bool  hc_cascade_uniform = false; // HC-Cascade v4.0: true = always-on uniform cascade, false = <think>-only phase-gated (default)
    int   router_refine_start = 12;
    int   router_refine_end   = 40;
    int   hop2_start          = 12;
    int   hop2_end            = 28;
    float router_max_logit_delta = 2.0f;
    std::vector<int> hop2_target_lanes;
    int   query_dim        = 0;     // Loop4-HC v3.0 Depth-AttnRes query projection dim (e.g. 64)
    float rms_eps          = 1e-6f; // RMSNorm epsilon for loop bridges
    int64_t n_layers       = 48;
    int64_t n_embd         = 2560;
    int64_t hc             = 4;
    int64_t hc_dim         = 10240;
    int   entry_rank       = 0;
    int   mixer_rank       = 0;
    int   total_lora_hooks = 0;
    std::string mode       = "gated_workspace";
    std::string ckpt_path;

    llama_loop_workspace_entry we;
    std::vector<llama_loop_cross_pass_mixer> mixers; // [core_len]

    // Core LoRAs: [(pass - 1) * core_len + (layer - core_start)] * COUNT + target
    std::vector<llama_loop_lora_pair> core_loras;
    // Coda LoRAs: [(layer - core_end)] * COUNT + target
    std::vector<llama_loop_lora_pair> coda_loras;
    // HC-Cascade v4.0 per-layer modules (indexed by physical layer il in [0, n_layers))
    std::vector<llama_hc_cascade_router_refine> cascade_routers;
    std::vector<llama_hc_cascade_hop2>          cascade_hop2s;

    // Backing ggml contexts & allocated backend buffers
    std::vector<ggml_context *> ctxs;
    std::vector<ggml_backend_buffer_t> bufs;

    ~llama_loop_adapter();

    bool active() const { return hc_cascade || (num_passes >= 2 && core_end > core_start); }
    int core_len() const { return core_end - core_start; }
    int extra_passes() const { return (!hc_cascade && active()) ? (num_passes - 1) : 0; }
    uint32_t extra_layers() const { return (!hc_cascade && active()) ? (uint32_t) (extra_passes() * core_len()) : 0u; }

    // Map virtual memory layer index (>= n_layer_all) back to its physical core layer [core_start, core_end).
    uint32_t mem_to_phys(uint32_t il_mem, uint32_t n_layer_all) const {
        if (!active() || il_mem < n_layer_all) {
            return il_mem;
        }
        const uint32_t rel = il_mem - n_layer_all;
        return (uint32_t) core_start + (rel % (uint32_t) core_len());
    }

    // Virtual memory layer index for (pass, physical layer).
    int mem_layer(int pass, int il_phys, uint32_t n_layer_all) const {
        if (pass <= 0 || !active()) {
            return il_phys;
        }
        return (int) n_layer_all + (pass - 1) * core_len() + (il_phys - core_start);
    }

    const llama_loop_lora_pair * lora(int pass, int il_phys, llama_loop_target target) const;

    bool has_sh_lora(int pass, int il_phys) const {
        return lora(pass, il_phys, LLAMA_LOOP_TARGET_SH_GATE) != nullptr ||
               lora(pass, il_phys, LLAMA_LOOP_TARGET_SH_UP)   != nullptr ||
               lora(pass, il_phys, LLAMA_LOOP_TARGET_SH_DOWN) != nullptr;
    }

    bool has_mlp_lora(int pass, int il_phys) const {
        return lora(pass, il_phys, LLAMA_LOOP_TARGET_MLP_GATE) != nullptr ||
               lora(pass, il_phys, LLAMA_LOOP_TARGET_MLP_UP)   != nullptr ||
               lora(pass, il_phys, LLAMA_LOOP_TARGET_MLP_DOWN) != nullptr;
    }
};

// Load a .safetensors loop adapter checkpoint onto the model's layer devices.
// Throws std::runtime_error on error. Returns nullptr if path is empty or num_passes <= 1.
std::unique_ptr<llama_loop_adapter> llama_loop_adapter_load(
        const llama_model & model,
        const char        * safetensors_path,
        int                 num_passes,
        float               cd_omega);
