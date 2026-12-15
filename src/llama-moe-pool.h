#pragma once

// GGML_ARIFI_MOE_POOL=1 (needs GGML_ARIFI_MOE_NVME=1): every routed expert is computed by the backend's own
// MUL_MAT_ID kernel from a per-expert pool in device memory. One host op per MoE layer reads the routed ids, promotes
// missing experts from NVMe into pool slots (least-recently-used victims), and emits slot ids. The pool is sized from
// the device's free memory at load (GGML_ARIFI_MOE_POOL_DEVICE_GB caps total device use), so it serves any budget.

#include "ggml.h"
#include "ggml-backend.h"

struct llama_model;
struct llama_moe_pool_layer;

bool llama_moe_pool_enabled();

// At load, before the first routed-expert tensor is placed (GGML_ARIFI_MOE_NVME=1 only): probe what the device will
// allocate and choose the pool when its predicted coverage of the expert bytes reaches the measured crossover, else the
// legacy streamed placement. Decided once per process; returns the choice.
bool llama_moe_pool_choose(ggml_backend_buffer_type_t buft, size_t expert_bytes, size_t nonexpert_bytes, size_t scratch_bytes);

// True once a pool was built: every NVMe-registered expert layer then computes from the pool, never the cache provider.
bool llama_moe_pool_active();

// After weights load: name the model the pool serves. Nothing is allocated until llama_moe_pool_ensure.
void llama_moe_pool_build(llama_model & model);

// Before a reserve or decode of `model`: form the pool (pools for every layer whose gate/up/down expert tensors are
// NVMe-registered) from the device memory free now, unless it is formed already. No-op for other models.
// ctx_device_bytes: what the calling context already holds on the pool's device (its KV cache); the default reserve,
// sized to cover KV + compute, is netted by it so KV is not counted twice (lane-308 D95).
void llama_moe_pool_ensure(const llama_model * model, size_t ctx_device_bytes = 0);
// lane-308 D420 (HQ123 order, lane-310 D407): a context created after the pool formed (an MTP draft context) reserves its
// compute buffer AFTER the pool re-forms, into whatever the re-form left. The re-form for such a context is therefore
// split: llama_moe_pool_reform_pending() says one is due; ensure_unfilled() allocates the pool without the warm fill;
// the context measures its compute need (graph_reserve split_only + sizes, no allocation); fit(need) shrinks the pool when
// need + slack exceeds the reserve the pool kept; fill() then runs the warm fill once. lane-308 D544: the first form takes
// the same path (form_pending), so a long context whose KV ate the default reserve never fills before it fits.
bool llama_moe_pool_reform_pending(const llama_model * model);
bool llama_moe_pool_form_pending(const llama_model * model);
void llama_moe_pool_ensure_unfilled(const llama_model * model, size_t ctx_device_bytes);
void llama_moe_pool_fit(size_t need_bytes);
void llama_moe_pool_fill();
// After a context of `model` has reserved its graphs: the bytes it now holds on the pool's device (KV + compute buffers).
// A later re-form (after a yield for a draft model) nets them from the default reserve instead of counting the compute
// buffer twice (lane-308 D243: the drafted arm lost 2.2 GiB of pool to a reserve that still covered an allocated buffer).
// No-op for other models; never shrinks the recorded bytes.
void llama_moe_pool_note_ctx_bytes(const llama_model * model, size_t ctx_device_bytes);
// Copy the current decode round's expert-id union prefix into `out` (up to `n_max`); returns count written.
int32_t llama_moe_pool_round_prefix_union(int32_t * out, int32_t n_max);
// The pool's device buffer type once an owner is named (null otherwise).
ggml_backend_buffer_type_t llama_moe_pool_buft();
// The pool device's host-visible (staging/UMA) buffer type once an owner is named (null otherwise).
ggml_backend_buffer_type_t llama_moe_pool_host_buft();

// Before another model loads or a context is created: free the pool's device memory so that allocation is placed
// first (a draft model, its context, an MTP context); the pool re-forms at its model's next ensure (lane-308 D73).
void llama_moe_pool_yield();
// After a context is fully created: re-form a pool that was formed once and then yielded (no-op otherwise).
void llama_moe_pool_reform();

// Prompt node in dual-source mode (lane-308 P-2, default; GGML_ARIFI_MOE_POOL_DUAL=0 = off): pool hits are computed from the pool slots
// in place, misses from the prompt scratch; `ids` holds the scratch pass's expert ids (-1 = row served by the pool pass).
struct llama_moe_pool_second {
    ggml_tensor * ids = nullptr;
    ggml_tensor * up = nullptr, * gate = nullptr, * down = nullptr;
};

// Graph hook. Returns nullptr when up_exps has no pool; else the slot ids for `ids` and swaps in the pool tensors.
// cur = the layer's FFN input (the lookahead runs the next layer's router on it; may be null).
// second (may be null): filled when this node runs the dual-source prompt path; then every expert matmul of the layer
// is followed by llama_moe_pool_mm_id_second on the same input.
ggml_tensor * llama_moe_pool_remap(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * cur,
        ggml_tensor ** up_exps, ggml_tensor ** gate_exps, ggml_tensor ** down_exps, llama_moe_pool_second * second = nullptr);

// The scratch pass of a dual-source node: MUL_MAT_ID of `w` (the scratch) over `b`, written into the rows of `first`
// (the pool pass's result) that `ids` names; rows with id -1 keep the pool pass's values. Returns the completed tensor.
ggml_tensor * llama_moe_pool_mm_id_second(ggml_context * ctx, ggml_tensor * first, ggml_tensor * w, ggml_tensor * b, ggml_tensor * ids);
