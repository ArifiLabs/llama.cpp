#include "llama-moe-pool.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama.h"
#include "llama-model.h"
#include "llama-moe-disk.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-backend-moe-cache.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

static int g_pool_choice = -1; // engine decision at load: -1 undecided, 0 legacy streaming, 1 pool

static bool nvme_on() { const char * n = getenv("GGML_ARIFI_MOE_NVME"); return n && strcmp(n, "1") == 0; }

// The lane-branch GGML_ARIFI_MOE_POOL A/B override is stripped at merge (PL-LI-103): the engine always chooses.
static int pool_override() { return -1; }

bool llama_moe_pool_enabled() {
    if (!nvme_on()) { return false; }
    const int o = pool_override();
    return o >= 0 ? o == 1 : g_pool_choice == 1;
}

namespace {

using clk = std::chrono::steady_clock;
static double secs(clk::time_point a) { return std::chrono::duration<double>(clk::now() - a).count(); }

enum { T_UP = 0, T_GATE = 1, T_DOWN = 2, T_N = 3 };

struct pool_stats {
    uint64_t nodes = 0, tokens = 0, hits = 0, misses = 0, bytes = 0, overflow = 0;
    double read_s = 0, upload_s = 0, op_s = 0, d2d_s = 0;
    uint64_t d2d_bytes = 0;
    // lookahead early read (lane-308 D293): misses scored, of them served from the early read, experts read early, bytes,
    // time the remap waited on the early read, time the early reads took (off the critical path when the GPU covers it)
    uint64_t ah_miss = 0, ah_served = 0, ah_experts = 0, ah_bytes = 0;
    double ah_wait_s = 0, ah_read_s = 0;
    // D320 auto budget: early reads issued, predicted experts cut by the budget, issues the budget cut to zero, GPU windows
    uint64_t ah_issue = 0, ah_trim = 0, ah_skip = 0, ah_g_n = 0;
    double ah_g_s = 0;
    // lane-308 D514 early-read precision: predicted non-resident experts scored at their layer's next node, of them real
    // misses; candidates the PMIN gate cut, of them real misses; real misses among the candidates the budget cut
    uint64_t ah_cand = 0, ah_cand_miss = 0, ah_gate = 0, ah_gate_miss = 0, ah_trim_miss = 0;
    // lane-308 v8z stage 2 RAM tier: misses served from RAM, experts copied out to RAM (async), time waiting on copy-outs
    uint64_t rt_hit = 0, rt_out = 0, rt_out_bytes = 0;
    double rt_wait_s = 0, rt_up_s = 0;
    // lane-308 r364 COUNT2 (count only): multi-token pool nodes, their per-token misses summed vs the node's union (PF-17
    // grouping); lead s = 2 candidates (router of il + 2 on il's FFN input) vs lead s = 1 candidates on the same nodes
    uint64_t g_nodes = 0, g_miss_tok = 0, g_miss = 0, g_pick_tok = 0, g_pick = 0;
    uint64_t l2_nodes = 0, l2_miss = 0, l2_cand = 0, l2_hit = 0, l1_cand = 0, l1_hit = 0;
};

} // namespace

struct llama_moe_pool_layer {
    int il = -1;
    int64_t n_expert = 0;
    int32_t n_slots = 0;
    ggml_tensor * src[T_N] = {};   // NVMe-registered host tensors (virtual mapping, never computed)
    ggml_tensor * pool[T_N] = {};  // device tensors [ne0, ne1, n_slots]
    ggml_tensor * scratch[T_N] = {}; // shared full-layer device tensors [ne0, ne1, n_expert] for prompt batches
    std::vector<int32_t> slot_of;  // expert -> slot or -1
    std::vector<int32_t> expert_of; // slot -> expert or -1
    std::vector<uint64_t> last_use; // slot -> tick
    std::vector<uint8_t> prot;     // D458 SLRU: slot -> protected (empty = plain LRU)
    int32_t n_prot = 0;
    uint64_t tick = 0;
    bool first = false;            // first pooled layer: counts decode tokens
    llama_moe_pool_layer * next = nullptr; // pooled layer il + 1: its router runs on this layer's FFN input (lookahead)
    ggml_tensor * next_router = nullptr, * next_bias = nullptr;
    // hq145 Wave 4 Rank 1: cached host F32 copy of next_router [next_router_ne0, next_router_ne1] and next_bias [next_router_ne1]
    std::vector<float> next_router_f32;
    std::vector<float> next_bias_f32;
    int64_t next_router_ne0 = 0;
    int64_t next_router_ne1 = 0;
    std::vector<int32_t> pf_e;     // experts of THIS layer read early (by the previous layer's remap), staged in S().ahead_buf
    std::vector<size_t> pf_off;    // their stage offsets, T_N per expert (role order)
    // hq145 Wave 4 Rank 2B: experts of THIS layer already async-uploaded to scratch[pf_scratch_bank * scratch_half + p]
    std::vector<int32_t> pf_scratch_e;
    int pf_scratch_bank = -1;
    double g_ema = 0;              // D320: seconds the GPU runs between the previous remap's end and this remap's start
    int li = -1;                   // index in S().layers
    std::vector<int32_t> tier_of;  // v8z stage 2: expert -> RAM tier slot or -1
    std::vector<uint64_t> pick_cnt; // hq145 (Maya a2cc0167): per-expert pick counts when PROFILE_SAVE is set
    std::vector<uint64_t> p_use;   // v8z pa: expert -> last prompt node (L.tick) that routed to it, 0 = never
    // lane-308 D514: this layer's predicted non-resident experts (set by the previous layer's remap, scored at this layer's
    // next node), and per predicted rank how many were scored / were real misses. sc, kth, nxt = router score of the
    // expert, of the last predicted rank and of the best expert outside the prediction (AHEAD_LOG only, else 0).
    struct ah_cand { int32_t e, rank; int state; float sc, kth, nxt; }; // state: 0 cut by the gate, 1 by the budget, 2 read
    std::vector<ah_cand> pc;
    std::vector<uint32_t> ah_n, ah_u;
    // lane-308 r364 COUNT2: pooled layer il + 2 and its router; pc2 = this layer's non-resident experts predicted two
    // layers early (set by layer il - 2's remap, scored at this layer's next node, never read)
    llama_moe_pool_layer * next2 = nullptr;
    ggml_tensor * next2_router = nullptr, * next2_bias = nullptr;
    std::vector<int32_t> pc2;
    bool pc2_set = false;
};

namespace {

struct pool_state {
    std::mutex mu;
    std::vector<std::unique_ptr<llama_moe_pool_layer>> layers;
    std::unordered_map<const ggml_tensor *, llama_moe_pool_layer *> by_up;
    ggml_context * ctx = nullptr;
    std::vector<ggml_backend_buffer_t> bufs;
    std::vector<uint8_t> stage;
    uint8_t * pin = nullptr; // backend host (pinned) stage, so uploads skip the staging memcpy; pageable when absent
    size_t pin_cap = 0;
    pool_stats st, last, pf;
    // ArifiLabs v1.3.0/v1.3.1: live per-round NVMe miss latency (ms/token EMA) and miss-rate EMA across all pooled layers
    // exposed via llama_moe_pool_ema_miss_ms() / llama_moe_pool_ema_miss_rate() for speculative AutoConf and BigRabbit slot throttling.
    double              round_op_s   = 0.0;
    int64_t             round_n_tok  = 0;
    uint64_t            round_hits   = 0;
    uint64_t            round_misses = 0;
    std::atomic<double> ema_miss_ms_per_tok{0.0};
    std::atomic<double> ema_miss_rate{0.0};
    // lane-308 layer B: expert union of tokens 0..t (t < ru_n), summed over pooled layers, for the latest small pass
    static constexpr int RU_MAX = 17;
    int32_t ru_n = 0;
    int64_t ru[RU_MAX] = {};
    int stats_every = 64;
    int small_max = 8;   // nodes with more tokens read the shared scratch, not the pool
    bool d2d = true;    // prompt nodes copy pool hits device-to-device (default code; the A/B switch was stripped, PL-LI-103)
    // lane-308 P-2 dual source (default code since HQ124 2026-11-02; GGML_ARIFI_MOE_POOL_DUAL=0 off): prompt nodes of dual_min+ tokens
    // compute hits from the pool slots in place (no pool -> scratch copy) and misses from the scratch, two MUL_MAT_ID
    // passes into one result. Vulkan only (its tiled MUL_MAT_ID skips rows whose id is out of range); nodes at or under
    // the backend's mat-vec width keep the copy path. dual_plant=1 (test only): misses read the next expert's scratch row.
    bool dual = false, dual_plant = false;
    bool remap_plant = false; // GGML_ARIFI_MOE_POOL_REMAP_PLANT=1 (test only): decode remap points each expert at the next slot (RED)
    int dual_min = 17;
    // lane-308 D196 levers (lane switches until they win, then default code): prompt nodes promote their NVMe misses into
    // the pool; device copies batched into one submit per tensor; slots split round-robin across layers without a profile
    bool promote = true, batch = true, even = true;
    // GGML_ARIFI_MOE_POOL_PROMOTE_OPT=0|1 (default 1): batch all 3 roles into one D2D submit/fence wait, and during wide
    // prompt prefill (n_tok >= dual_min) only promote misses hit >= 2 times, capped at 2 * n_used per layer per chunk.
    bool promote_opt = true;
    bool slru = true; // lane-308 D461: SLRU victim (upstream 33d6135cbe form), plain code (PL-LI-309)
    int n_used = 8;
    uint64_t first_nodes = 0;
    using copy_regions_fn = bool (*)(const ggml_tensor *, ggml_tensor *, const size_t *, const size_t *, size_t, size_t);
    copy_regions_fn copy_regions = nullptr;
    using upload_regions_fn = bool (*)(const void *, ggml_tensor * const *, const size_t *, const size_t *, const size_t *, size_t);
    upload_regions_fn upload_regions = nullptr; // lane-308 D277: one submit for a merged read's uploads (Vulkan)
    using upload_regions_async_fn = uint64_t (*)(const void *, ggml_tensor * const *, const size_t *, const size_t *, const size_t *, size_t);
    using upload_wait_fn = void (*)(uint64_t);
    upload_regions_async_fn upload_regions_async = nullptr; // hq145 Wave 4: async coalesced upload on transfer_queue
    upload_wait_fn upload_wait = nullptr;
    // hq145 Wave 4/5 switches (direct_promote & async_scratch default ON=1; cpu_ahead default OFF=0; env overrides kept):
    bool cpu_ahead = false;      // GGML_ARIFI_MOE_POOL_CPU_AHEAD: CPU lookahead router off the critical path (0 GPU ops)
    bool direct_promote = true;  // GGML_ARIFI_MOE_POOL_DIRECT_PROMOTE: upload promoted prompt misses directly into L.pool
    bool async_scratch = true;   // GGML_ARIFI_MOE_POOL_ASYNC_SCRATCH: compact ping-pong scratch + async transfer_queue upload
    bool scratch_alias = true;   // GGML_ARIFI_MOE_POOL_SCRATCH_ALIAS: alias mixed-quant prompt scratch onto 1 shared buffer/role
    bool scratch_aliased = false; // true once s.scratch_raw[T_N] backs mixed-quant scratch views
    ggml_tensor * scratch_raw[T_N] = {}; // shared raw byte backing buffer per role (created before views in s.ctx)
    size_t scratch_max_nb2[T_N] = {};    // max expert byte stride per role across all pooled layers
    int64_t scratch_slots = 0;   // actual ne[2] of shared scratch tensors (<= n_expert)
    int32_t scratch_half = 0;    // ping-pong bank width (> 0 when 2 banks fit in scratch_slots)
    uint64_t pf_ul_ticket = 0;   // in-flight async scratch upload ticket (written by ahead_worker, waited by ahead_wait)
    struct pf_cpu_result {
        bool active = false;
        uint64_t ah_issue = 0, ah_trim = 0, ah_skip = 0, ah_experts = 0, ah_bytes = 0;
    } pf_cpu_res;
    // reusable handoff buffers for CPU lookahead worker (written under s.mu after ahead_wait, read-only on ahead_worker)
    std::vector<float> cpu_ah_cur;
    std::vector<uint8_t> cpu_ah_res;
    std::vector<uint8_t> cpu_ah_cut;
    llama_model * owner = nullptr; // the model whose experts the pool serves (set at load, formed lazily)
    ggml_backend_buffer_t buf = nullptr; // the device allocation (pool slots + prompt scratch); null while yielded
    bool off = false;    // budget too small for one token's experts: the pool stays off for this process
    int forms = 0;
    // lane-308 D420: split re-form for a context created after the pool formed (llama-moe-pool.h)
    bool defer_fill = false;   // pool_form sizes and allocates, skips the warm fill (llama_moe_pool_fill runs it)
    bool unfilled = false;     // allocated, warm fill not run yet
    size_t min_reserve = 0;    // reserve floor, raised by fit() to a later context's measured compute need + slack
    size_t reserve_kept = 0;   // the reserve the last form kept out of what the device fit
    size_t avail_last = 0;     // available device memory seen by the last form
    std::map<int, std::vector<uint64_t>> prof; // the last form's profile ranking (the warm fill's order)
    // lane-308 D293 lookahead (lane switch GGML_ARIFI_MOE_POOL_AHEAD=K, A/B only): the next layer's router on this layer's
    // FFN input names K experts; the non-resident ones are read early into `ahead_buf` while the GPU runs; the next remap
    // uploads its misses from there. Pool decisions are unchanged, so the bytes in every slot are the same as without it.
    int ahead = 0, ahead_plant = 0;
    uint8_t * ahead_buf = nullptr;     // pinned stage for early reads (pf = prompt-node stats above)
    size_t pf_cap = 0;
    llama_moe_pool_layer * pf_layer = nullptr; // the layer the in-flight early read is for
    bool pf_busy = false;
    double pf_last_s = 0;              // the last early read's duration (written by its worker, read after wait)
    // lane-308 D320: lookahead is the engine's default (GGML_ARIFI_MOE_POOL_AHEAD unset): K = n_expert_used, and each early
    // read is cut to what the measured GPU window hides (g_ema per layer x rate_ema / expert bytes, rounded). AHEAD=0 = off,
    // AHEAD=K = the D293 forced path (no budget), both lane A/B switches only.
    bool ahead_auto = false;
    // GGML_ARIFI_MOE_POOL_AHEAD_MIN_MISSING=N (default 999 = decode lookahead off, 0 = legacy all_resident only): skip building the lookahead
    // router for a layer when its next layer has fewer than N non-resident experts (n_expert - n_slots < N).
    int ahead_min_missing = 999;
    // lane-308 D514 (lane switches, A/B only). GGML_ARIFI_MOE_POOL_AHEAD_PMIN=p: a predicted rank whose measured share of
    // real misses in its layer is under p is not read early (0 = off, the shipped early read). Reads change timing only,
    // never a slot's bytes. GGML_ARIFI_MOE_POOL_AHEAD_LOG=<file>: one row per scored candidate; adds the router scores as
    // a third input of the remap op.
    double ah_pmin = 0;
    FILE * ah_log = nullptr;
    // lane-308 r364 (lane switch, count only) GGML_ARIFI_MOE_POOL_COUNT2=1: counts PF-17 grouping and lead s = 2 early-read
    // precision; reads, slots and outputs unchanged (the il + 2 router is computed and only scored)
    bool count2 = false;
    // lane-308 D518 GGML_ARIFI_MOE_POOL_NOBOUNCE=0|1 (default 1): decode misses and early reads are staged where
    // each address is congruent to its file offset, so the unbuffered reader fills the stage in place (no scratch read +
    // memcpy per expert). Same bytes in every slot. NOBOUNCE_PLANT=1 (test-only) breaks the congruence: every read bounces.
    bool nobounce = true;
    int nb_plant = 0;
    double rate_ema = 0;               // early-read bytes per second (EMA over completed early reads)
    size_t pf_last_bytes = 0;
    llama_moe_pool_layer * g_layer = nullptr; // the layer whose GPU window is being timed
    clk::time_point g_t0;
    uint8_t * pf_buf = nullptr;        // the stage the in-flight / last early read wrote (ahead_buf or pa_buf)
    bool pf_prompt = false;            // that read was a prompt-ahead read (its rate feeds rate_p, not rate_ema)
    // lane-308 v8z pa (engine default since D400; GGML_ARIFI_MOE_POOL_PROMPT_AHEAD=0 = off): at the end of a prompt node's staging,
    // the next pooled layer's non-resident experts are read into pa_buf while the GPU computes this layer; the next stage
    // uploads them from RAM instead of waiting on NVMe. Same experts, same bytes in every scratch row.
    bool pa_on = false;
    uint8_t * pa_buf = nullptr;
    size_t pa_cap = 0;
    double rate_p = 0;                 // prompt early-read bytes per second (EMA)
    double gp_tok = 0;                 // prompt GPU window per token (EMA): end of one stage to the start of the next
    int gp_n = 0;                      // gp_tok samples taken (D426: the cut needs two)
    llama_moe_pool_layer * gp_layer = nullptr;
    clk::time_point gp_t0;
    size_t ctx_bytes = 0; // the owner context's device bytes at its first ensure (KV), netted from the default reserve
    // lane-308 v8z stage 2 RAM tier (lane switch GGML_ARIFI_MOE_POOL_RAM_GB until it wins): pinned host pieces hold experts
    // copied out of the pool; a miss held there uploads from RAM, not NVMe. After a remap with misses, the layer's LRU
    // experts are copied out in the background and their slots stay spare for the next misses (off the critical path).
    struct tier_state {
        std::vector<uint8_t *> piece;   // pinned bases
        size_t per_piece = 0;           // tier slots per piece
        size_t eb = 0;                  // bytes per tier slot = the largest layer's expert (all roles); mixed-quant files
                                        // (Maya-S-v2: iq2_xxs / iq2_s / iq3_xxs layers) leave a smaller layer's tail unused
        std::vector<int64_t> owner;     // tier slot -> layer index * n_expert + expert, or -1
        std::vector<uint64_t> tick;     // tier LRU
        uint64_t clock = 0;
        int spare = 2;                  // free pool slots kept per layer
        uint64_t ticket = 0;            // in-flight copy-out
        int plant = 0;                  // GGML_ARIFI_MOE_POOL_RAM_PLANT=1: test-only, a tier hit uploads the next tier slot
        // offset of role r of layer L's expert inside tier slot t's piece (roles packed in L's own sizes)
        size_t off(int32_t t, const llama_moe_pool_layer & L, int r) const {
            size_t o = (size_t(t) % per_piece) * eb;
            for (int q = 0; q < r; ++q) { o += L.src[q]->nb[2]; }
            return o;
        }
    } tier;
    using dl_async_fn = uint64_t (*)(ggml_tensor * const *, const size_t *, void *, const size_t *, const size_t *, size_t);
    using dl_wait_fn = void (*)(uint64_t);
    dl_async_fn dl_async = nullptr;
    dl_wait_fn dl_wait = nullptr;
    std::string prof_save_path; // GGML_ARIFI_MOE_POOL_PROFILE_SAVE=<path> (Maya a2cc0167/2bbbc30f atomic persistence)
    void save_profile() const {
        if (prof_save_path.empty() || layers.empty()) { return; }
        const std::string tmp = prof_save_path + ".tmp";
        std::ofstream out(tmp, std::ios::trunc);
        if (!out) { return; }
        out << "# nvme-profile-v1 learned hotness\n";
        for (const auto & M : layers) {
            if (M->pick_cnt.empty()) { continue; }
            for (int64_t e = 0; e < (int64_t) M->pick_cnt.size(); ++e) {
                if (M->pick_cnt[e] > 0) {
                    out << "blk." << M->il << ".ffn_gate_exps.weight " << e << ' ' << M->pick_cnt[e] << " 0 0\n";
                }
            }
        }
        out.close();
        if (!out) { return; }
#ifdef _WIN32
        MoveFileExA(tmp.c_str(), prof_save_path.c_str(), MOVEFILE_REPLACE_EXISTING);
#else
        std::rename(tmp.c_str(), prof_save_path.c_str());
#endif
    }
    // ponytail: buffers are released by process exit; freeing here could run after the backend is gone.
    ~pool_state() {
        save_profile();
        if (st.tokens) { print_stats("final"); }
        if (pf.nodes) {
            fprintf(stderr, "[moe-pool] prompt nodes=%llu tokens=%llu experts/node=%.1f GB=%.2f read_s=%.2f upload_s=%.2f op_s=%.2f\n",
                    (unsigned long long)pf.nodes, (unsigned long long)pf.tokens, double(pf.misses) / pf.nodes, pf.bytes / 1e9,
                    pf.read_s, pf.upload_s, pf.op_s);
            if (pa_on) {
                fprintf(stderr, "[moe-pool] prompt ahead misses=%llu served=%.2f%% early_experts=%llu early_GB=%.2f wait_s=%.2f "
                        "early_read_s=%.2f\n", (unsigned long long)pf.misses, 100.0 * pf.ah_served / std::max<uint64_t>(1, pf.misses),
                        (unsigned long long)pf.ah_experts, pf.ah_bytes / 1e9, pf.ah_wait_s, pf.ah_read_s);
            }
        }
    }
    void print_stats(const char * tag) {
        const pool_stats & s = st;
        const double t = std::max<uint64_t>(1, s.tokens);
        const double probes = std::max<uint64_t>(1, s.hits + s.misses);
        fprintf(stderr, "[moe-pool] %s tokens=%llu nodes=%llu hit=%.2f%% miss/tok=%.2f MB/tok=%.1f read_ms/tok=%.2f "
                "upload_ms/tok=%.2f op_ms/tok=%.2f overflow=%llu\n", tag, (unsigned long long)s.tokens,
                (unsigned long long)s.nodes, 100.0 * s.hits / probes, s.misses / t, s.bytes / t / 1e6,
                1e3 * s.read_s / t, 1e3 * s.upload_s / t, 1e3 * s.op_s / t, (unsigned long long)s.overflow);
        fprintf(stderr, "[moe-pool] %s reader nobounce=%d bounced_MB=%.1f\n", tag, int(nobounce), moe_disk_bounced.load() / 1e6);
        if (count2) {
            // named = real misses a lead's candidates named; cand - named = candidates that were not misses (untrimmed
            // candidates, not issued reads: the budget may cut them)
            fprintf(stderr, "[moe-pool] %s count2 group nodes=%llu miss_per_token_sum=%llu miss_union=%llu | lead2 nodes=%llu "
                    "misses=%llu s1_cand=%llu s1_named=%llu s2_cand=%llu s2_named=%llu | picks_per_token_sum=%llu picks_union=%llu\n",
                    tag, (unsigned long long) s.g_nodes,
                    (unsigned long long) s.g_miss_tok, (unsigned long long) s.g_miss, (unsigned long long) s.l2_nodes,
                    (unsigned long long) s.l2_miss, (unsigned long long) s.l1_cand, (unsigned long long) s.l1_hit,
                    (unsigned long long) s.l2_cand, (unsigned long long) s.l2_hit, (unsigned long long) s.g_pick_tok,
                    (unsigned long long) s.g_pick);
        }
        if (!tier.owner.empty()) {
            fprintf(stderr, "[moe-pool] %s ram tier GB=%.2f slots=%zu hits/tok=%.2f (%.1f%% of misses) upload_ms/tok=%.2f "
                    "copied_out/tok=%.2f out_MB/tok=%.1f out_wait_ms/tok=%.3f\n", tag, tier.owner.size() * tier.eb / 1e9,
                    tier.owner.size(), s.rt_hit / t, 100.0 * s.rt_hit / std::max<uint64_t>(1, s.misses), 1e3 * s.rt_up_s / t,
                    s.rt_out / t, s.rt_out_bytes / t / 1e6, 1e3 * s.rt_wait_s / t);
        }
        if (ahead > 0) {
            fprintf(stderr, "[moe-pool] %s ahead K=%d misses=%llu served=%.2f%% early_experts/tok=%.2f early_MB/tok=%.1f "
                    "wait_ms/tok=%.2f early_read_ms/tok=%.2f\n", tag, ahead, (unsigned long long)s.ah_miss,
                    100.0 * s.ah_served / std::max<uint64_t>(1, s.ah_miss), s.ah_experts / t, s.ah_bytes / t / 1e6,
                    1e3 * s.ah_wait_s / t, 1e3 * s.ah_read_s / t);
            // D514: not_pred = misses no prediction named (the first pooled layer has no predictor and counts here)
            fprintf(stderr, "[moe-pool] %s ahead-prec pmin=%.2f cand/tok=%.2f cand_miss=%.2f%% early_used=%.2f%% gate_cut/tok=%.2f "
                    "gate_cut_miss/tok=%.3f trim_miss/tok=%.3f not_pred/tok=%.3f\n", tag, ah_pmin, s.ah_cand / t,
                    100.0 * s.ah_cand_miss / std::max<uint64_t>(1, s.ah_cand), 100.0 * s.ah_served / std::max<uint64_t>(1, s.ah_experts),
                    s.ah_gate / t, s.ah_gate_miss / t, s.ah_trim_miss / t,
                    (double(s.ah_miss) - double(s.rt_hit) - double(s.ah_cand_miss)) / t);
            if (ah_log) { fflush(ah_log); } // the cell may end the server without running destructors
        }
        if (ahead > 0 && ahead_auto) {
            int router_layers = 0, router_cand = 0; // layers that build the next-layer router / layers that could
            for (auto & M : layers) {
                if (!M->next || !M->next_router) { continue; }
                router_cand++;
                router_layers += ahead_layer_enabled(*M);
            }
            fprintf(stderr, "[moe-pool] %s ahead-auto issues/tok=%.2f trimmed/tok=%.2f skipped/tok=%.2f g_ms=%.3f rate_GBs=%.2f "
                    "router_layers=%d/%d\n", tag, s.ah_issue / t, s.ah_trim / t, s.ah_skip / t,
                    1e3 * s.ah_g_s / std::max<uint64_t>(1, s.ah_g_n), rate_ema / 1e9, router_layers, router_cand);
        }
        if (strcmp(tag, "stat") == 0) { save_profile(); }
    }
    bool ahead_layer_enabled(const llama_moe_pool_layer & M) const {
        if (!M.next || !M.next_router) { return false; }
        if (!ahead_auto) { return true; }
        const int64_t missing = M.next->n_expert - M.next->n_slots;
        return missing > 0 && missing >= ahead_min_missing;
    }
};

static pool_state & S() { static pool_state s; return s; }

static int env_int(const char * k, int def) { const char * v = getenv(k); return v && *v ? atoi(v) : def; }
static double env_f(const char * k, double def) { const char * v = getenv(k); return v && *v ? atof(v) : def; }

// nvme-profile-v1: "<tensor> <expert> <count> <expert_bytes> <type>" -> per layer, per expert demand (tensors summed).
static std::map<int, std::vector<uint64_t>> read_profile(const char * path, int64_t n_expert) {
    std::map<int, std::vector<uint64_t>> out;
    if (!path || !*path) { return out; }
    std::ifstream f(path);
    if (!f) { LLAMA_LOG_WARN("[moe-pool] profile %s unreadable; slots start cold\n", path); return out; }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') { continue; }
        std::istringstream in(line);
        std::string name; long long e = -1, c = 0;
        if (!(in >> name >> e >> c) || name.rfind("blk.", 0) != 0) { continue; }
        const int il = atoi(name.c_str() + 4);
        auto & v = out[il];
        if (v.empty()) { v.assign(n_expert, 0); }
        if (e >= 0 && e < n_expert) { v[e] += (uint64_t) c; }
    }
    return out;
}

// lane-310 v9b (lane-308 mpab WIN, catalog l308-maya36-profile-mpab): GLM-5.3 Flash files ship no expert profile, so the
// pool ranks slots by Maya 1.1.36's for that shape (glm5-next, 288 experts, 3 dense lead layers); demand = n - rank.
// Dec 4 2026: DeepSeek-V4.1-Flash (deepseek41, 384 experts, 0 dense lead layers) uses Hyperflare Apache-2.0 uniform-slot
// round-robin priority ordering so 2-bank compact ping-pong scratch is preserved while hottest experts per layer pre-warm.
#include "llama-moe-profile-glm53f.inc"
#include "llama-moe-profile-dsv41f.inc"
static const char * builtin_profile(const llama_model & model, int64_t n_expert, std::map<int, std::vector<uint64_t>> & out) {
    if (model.arch == LLM_ARCH_GLM5_NEXT && n_expert == 288 && model.hparams.n_layer_dense_lead == 3) {
        const size_t n = sizeof(k_moe_prof_glm53f) / sizeof(k_moe_prof_glm53f[0]);
        for (size_t r = 0; r < n; ++r) {
            auto & v = out[k_moe_prof_glm53f[r][0]];
            if (v.empty()) { v.assign(n_expert, 0); }
            v[k_moe_prof_glm53f[r][1]] = n - r;
        }
        return "built-in glm53f (Maya 1.1.36)";
    }
    if (model.arch == LLM_ARCH_DEEPSEEK41 && n_expert == 384 && model.hparams.n_layer_dense_lead == 0) {
        const size_t n = sizeof(k_moe_prof_dsv41f) / sizeof(k_moe_prof_dsv41f[0]);
        for (size_t r = 0; r < n; ++r) {
            auto & v = out[k_moe_prof_dsv41f[r][0]];
            if (v.empty()) { v.assign(n_expert, 0); }
            v[k_moe_prof_dsv41f[r][1]] = n - r;
        }
        return "built-in dsv41f (Hyperflare Apache-2.0)";
    }
    return nullptr;
}

// One persistent helper thread for the pipelined copy: runs the next NVMe read while the caller uploads.
struct pipe_worker {
    std::mutex m;
    std::condition_variable cv;
    std::function<bool()> job;
    bool has_job = false, done = true, ok = true;
    pipe_worker() {
        std::thread([this] {
            llama_arifi_power_thread();
            for (;;) {
                std::unique_lock<std::mutex> lk(m);
                cv.wait(lk, [&] { return has_job; });
                auto fn = std::move(job);
                has_job = false;
                lk.unlock();
                const bool r = fn();
                lk.lock();
                ok = r; done = true;
                cv.notify_all();
            }
        }).detach(); // ponytail: leaked with the process, like the NVMe lane workers
    }
    void start(std::function<bool()> fn) { std::lock_guard<std::mutex> lk(m); job = std::move(fn); has_job = true; done = false; cv.notify_all(); }
    bool wait() { std::unique_lock<std::mutex> lk(m); cv.wait(lk, [&] { return done; }); return ok; }
};

// lane-308 D518 no-bounce: the first stage offset >= cur whose address is congruent to the file offset mod 4096 (covers
// 512 and 4096 byte sectors). The gap before it takes the in-place read's head bytes, the gap after the range its tail,
// so two ranges never share a spilled byte. A range costs under 2 x 4096 bytes of stage on top of its own size.
static constexpr size_t NB_ALIGN = moe_disk_inplace_align;
static size_t nb_at(const uint8_t * buf, size_t cur, uint64_t file_off) {
    const uintptr_t a = (uintptr_t(buf) + cur + NB_ALIGN - 1) & ~uintptr_t(NB_ALIGN - 1);
    return size_t(a - uintptr_t(buf)) + size_t(file_off & (NB_ALIGN - 1));
}

// Copy `experts` of a layer from NVMe into index `idx[i]` of dst[t] (pool slots or the prefill scratch):
// <=64 ranges per read call, one upload per run of consecutive destination indices.
static bool copy_experts(llama_moe_pool_layer & L, ggml_tensor * const dst[T_N], const std::vector<int32_t> & idx,
                         const std::vector<int32_t> & experts, pool_stats * st) {
    auto & s = S();
    struct step { int t; size_t b, n; };
    std::vector<step> steps;
    // steps fit half the pinned stage, so wide prompt nodes take the read/upload pipe too (64-expert steps never did)
    for (int t = 0; t < T_N; ++t) {
        const size_t per = s.pin ? std::max<size_t>(1, std::min<size_t>(64, s.pin_cap / 2 / L.src[t]->nb[2])) : 64;
        for (size_t b = 0; b < idx.size(); b += per) { steps.push_back({ t, b, std::min<size_t>(per, idx.size() - b) }); }
    }
    // stage w (0/1): the pinned host buffer when it holds the step, else the pageable vector
    auto buf = [&](size_t need) -> uint8_t * {
        if (s.pin && need <= s.pin_cap) { return s.pin; }
        if (s.stage.size() < need) { s.stage.resize(need); }
        return s.stage.data();
    };
    auto read = [&](const step & k, uint8_t * stage) {
        const size_t nb2 = L.src[k.t]->nb[2];
        std::vector<ggml_moe_disk_range> r(k.n);
        for (size_t i = 0; i < k.n; ++i) { r[i] = { uint64_t(experts[k.b + i]) * nb2, stage + i * nb2, nb2 }; }
        uint64_t phys = 0;
        if (!ggml_moe_disk_read_batch(L.src[k.t]->data, r.data(), k.n, &phys)) {
            LLAMA_LOG_ERROR("[moe-pool] NVMe read failed layer %d tensor %s\n", L.il, L.src[k.t]->name);
            return false;
        }
        return true;
    };
    auto upload = [&](const step & k, const uint8_t * stage) {
        const size_t nb2 = L.src[k.t]->nb[2];
        for (size_t i = 0; i < k.n;) {
            size_t j = i + 1;
            while (j < k.n && idx[k.b + j] == idx[k.b + j - 1] + 1) { ++j; }
            ggml_backend_tensor_set(dst[k.t], stage + i * nb2, size_t(idx[k.b + i]) * nb2, (j - i) * nb2);
            i = j;
        }
        if (st) { st->bytes += k.n * nb2; }
    };
    // lane-308 D276: when each role is one step and all roles fit the pinned stage (decode misses), read the roles in ONE
    // batch: the reader's lanes take up/gate/down side by side instead of one role per call (D273: one-role decode calls
    // of 3.2-4.5 MB read at 2.55-2.85 GiB/s; rbench rd-pool calls of ~14 MB at 5.4 GiB/s). Same bytes, same
    // destinations, same upload order. Default code; the per-role A/B switch was deleted (lane-310 D489).
    if (s.pin && steps.size() == T_N) {
        size_t total = 0;
        moe_disk_reader * rd[T_N] = {};
        bool ok = true;
        for (int t = 0; t < T_N && ok; ++t) {
            const step & k = steps[t];
            total += k.n * L.src[k.t]->nb[2];
            void * r = nullptr;
            ok = ggml_moe_disk_batch_of(L.src[k.t]->data, &r) == moe_disk_batch && r;
            rd[t] = static_cast<moe_disk_reader *>(r);
        }
        if (ok && total <= s.pin_cap) {
            std::vector<ggml_moe_disk_range> rr[T_N];
            const ggml_moe_disk_range * rp[T_N];
            size_t rn[T_N];
            uint8_t * at[T_N];
            // D518 no-bounce: each range sits where nb_at puts it (when the padded sum fits), else back to back as before
            const bool nb = s.nobounce && total + (T_N * idx.size() * 2 + 1) * NB_ALIGN <= s.pin_cap;
            std::vector<size_t> po[T_N]; // stage offset of each range
            size_t off = 0;
            for (int t = 0; t < T_N; ++t) {
                const step & k = steps[t];
                const size_t nb2 = L.src[k.t]->nb[2];
                for (size_t i = 0; i < k.n; ++i) {
                    const uint64_t fo = uint64_t(experts[k.b + i]) * nb2;
                    const size_t o = nb ? nb_at(s.pin, off, rd[t]->offset + fo + s.nb_plant) : off;
                    po[t].push_back(o);
                    rr[t].push_back({ fo, s.pin + o, nb2 });
                    off = o + nb2;
                }
                at[t] = s.pin + po[t][0];
                rp[t] = rr[t].data(); rn[t] = k.n;
            }
            const auto t0 = clk::now();
            const int rc = moe_disk_batch_multi(rd, rp, rn, T_N, nullptr, nb);
            if (rc == 0) {
                LLAMA_LOG_ERROR("[moe-pool] NVMe merged read failed layer %d\n", L.il);
                return false;
            }
            if (rc == 1) {
                if (st) { st->read_s += secs(t0); }
                // D277: the three roles' uploads (one copy per run of consecutive slots) in one submit + one fence wait
                if (s.upload_regions) {
                    std::vector<ggml_tensor *> ud;
                    std::vector<size_t> us, uo, un;
                    for (int t = 0; t < T_N; ++t) {
                        const step & k = steps[t];
                        const size_t nb2 = L.src[k.t]->nb[2];
                        for (size_t i = 0; i < k.n;) {
                            size_t j = i + 1;
                            while (j < k.n && idx[k.b + j] == idx[k.b + j - 1] + 1 && po[t][j] == po[t][j - 1] + nb2) { ++j; }
                            ud.push_back(dst[k.t]);
                            us.push_back(po[t][i]);
                            uo.push_back(size_t(idx[k.b + i]) * nb2);
                            un.push_back((j - i) * nb2);
                            i = j;
                        }
                    }
                    const auto tu = clk::now();
                    if (s.upload_regions(s.pin, ud.data(), us.data(), uo.data(), un.data(), ud.size())) {
                        if (st) {
                            st->upload_s += secs(tu);
                            for (int t = 0; t < T_N; ++t) { st->bytes += steps[t].n * L.src[steps[t].t]->nb[2]; }
                        }
                        return true;
                    }
                }
                for (int t = 0; t < T_N; ++t) {
                    const auto tu = clk::now();
                    if (nb) { // padded stage: one set per expert
                        const step & k = steps[t];
                        const size_t nb2 = L.src[k.t]->nb[2];
                        for (size_t i = 0; i < k.n; ++i) { ggml_backend_tensor_set(dst[k.t], s.pin + po[t][i], size_t(idx[k.b + i]) * nb2, nb2); }
                        if (st) { st->bytes += k.n * nb2; }
                    } else {
                        upload(steps[t], at[t]);
                    }
                    if (st) { st->upload_s += secs(tu); }
                }
                return true;
            }
            // rc < 0: the roles live in different sources, read them per role below
        }
    }
    // Pipelined (default when every step fits half the pinned stage): step k+1 reads into the other half on a helper
    // thread while step k uploads. Same bytes, same destinations, same order. Default code (race 308h WIN).
    static const bool pipe_on = (1) != 0;
    size_t half = 0;
    if (pipe_on && s.pin && steps.size() > 1) {
        half = s.pin_cap / 2;
        for (const auto & k : steps) { if (k.n * L.src[k.t]->nb[2] > half) { half = 0; break; } }
    }
    if (!half) {
        for (const auto & k : steps) {
            const auto t0 = clk::now();
            if (!read(k, buf(k.n * L.src[k.t]->nb[2]))) { return false; }
            const auto t1 = clk::now();
            upload(k, buf(k.n * L.src[k.t]->nb[2]));
            if (st) { st->read_s += std::chrono::duration<double>(t1 - t0).count(); st->upload_s += secs(t1); }
        }
        return true;
    }
    // read_s = time the caller waited on reads (overlapped reads are not counted), upload_s = upload time
    static pipe_worker worker;
    uint8_t * cur = s.pin, * nxt = s.pin + half;
    auto t0 = clk::now();
    if (!read(steps[0], cur)) { return false; }
    if (st) { st->read_s += secs(t0); }
    for (size_t k = 0; k < steps.size(); ++k) {
        const bool more = k + 1 < steps.size();
        if (more) { worker.start([&, k, nxt] { return read(steps[k + 1], nxt); }); }
        const auto tu = clk::now();
        upload(steps[k], cur);
        if (st) { st->upload_s += secs(tu); }
        if (more) {
            const auto tw = clk::now();
            if (!worker.wait()) { return false; }
            if (st) { st->read_s += secs(tw); }
            std::swap(cur, nxt);
        }
    }
    return true;
}

static bool fill(llama_moe_pool_layer & L, const std::vector<int32_t> & slots, const std::vector<int32_t> & experts,
                 pool_stats * st) {
    return copy_experts(L, L.pool, slots, experts, st);
}

// Device-to-device: expert block si[i] of src[t] -> block di[i] of dst[t], every role. With promote_opt, all roles are
// batched into ONE backend submit + fence wait (one vkCmdCopyBuffer when roles share buffer & expert size, else
// ggml_backend_tensor_copy_n); otherwise one batched copy per role when offered (Vulkan), else one generic copy per block.
static void copy_d2d(ggml_tensor * const src[T_N], const std::vector<int32_t> & si, ggml_tensor * const dst[T_N],
                     const std::vector<int32_t> & di, pool_stats * st) {
    if (si.empty()) { return; }
    auto & s = S();
    const auto tc = clk::now();
    if (s.promote_opt && s.batch) {
        bool same_vk_group = s.copy_regions != nullptr && src[0]->buffer != nullptr && dst[0]->buffer != nullptr;
        const size_t nb2_0 = src[0]->nb[2];
        for (int t = 0; t < T_N && same_vk_group; ++t) {
            same_vk_group = src[t]->buffer == src[0]->buffer && dst[t]->buffer == dst[0]->buffer &&
                            src[t]->view_src == nullptr && dst[t]->view_src == nullptr &&
                            src[t]->view_offs == 0 && dst[t]->view_offs == 0 &&
                            src[t]->data != nullptr && dst[t]->data != nullptr &&
                            src[t]->nb[2] == nb2_0 && dst[t]->nb[2] == nb2_0;
        }
        bool done = false;
        if (same_vk_group) {
            int s_min = 0, d_min = 0;
            for (int t = 1; t < T_N; ++t) {
                if ((uintptr_t) src[t]->data < (uintptr_t) src[s_min]->data) { s_min = t; }
                if ((uintptr_t) dst[t]->data < (uintptr_t) dst[d_min]->data) { d_min = t; }
            }
            std::vector<size_t> so, dof;
            so.reserve(T_N * si.size());
            dof.reserve(T_N * si.size());
            for (int t = 0; t < T_N; ++t) {
                const size_t s_delta = size_t((const uint8_t *) src[t]->data - (const uint8_t *) src[s_min]->data);
                const size_t d_delta = size_t((const uint8_t *) dst[t]->data - (const uint8_t *) dst[d_min]->data);
                for (size_t i = 0; i < si.size(); ++i) {
                    so.push_back(s_delta + size_t(si[i]) * nb2_0);
                    dof.push_back(d_delta + size_t(di[i]) * nb2_0);
                }
            }
            done = s.copy_regions(src[s_min], dst[d_min], so.data(), dof.data(), nb2_0, so.size());
        }
        if (!done) {
            // Mixed-quant or multi-buffer split: batch all roles into one backend submit via ggml_backend_tensor_copy_n
            const size_t n_total = T_N * si.size();
            ggml_init_params vp = { (2 * n_total + 1) * ggml_tensor_overhead(), nullptr, true };
            ggml_context * vctx = ggml_init(vp);
            std::vector<const ggml_tensor *> vs_all;
            std::vector<ggml_tensor *> vd_all;
            vs_all.reserve(n_total);
            vd_all.reserve(n_total);
            for (int t = 0; t < T_N; ++t) {
                const size_t nb2 = src[t]->nb[2];
                const int64_t n_el = src[t]->ne[0] * src[t]->ne[1];
                for (size_t i = 0; i < si.size(); ++i) {
                    ggml_tensor * vs = ggml_view_1d(vctx, src[t], n_el, size_t(si[i]) * nb2);
                    ggml_tensor * vd = ggml_view_1d(vctx, dst[t], n_el, size_t(di[i]) * nb2);
                    ggml_backend_view_init(vs);
                    ggml_backend_view_init(vd);
                    vs_all.push_back(vs);
                    vd_all.push_back(vd);
                }
            }
            ggml_backend_tensor_copy_n(vs_all.data(), vd_all.data(), n_total);
            ggml_free(vctx);
        }
        if (st) {
            for (int t = 0; t < T_N; ++t) { st->d2d_bytes += si.size() * src[t]->nb[2]; }
            st->d2d_s += secs(tc);
        }
        return;
    }
    for (int t = 0; t < T_N; ++t) {
        const size_t nb2 = src[t]->nb[2];
        bool done = false;
        if (s.batch && s.copy_regions) {
            std::vector<size_t> so(si.size()), dof(si.size());
            for (size_t i = 0; i < si.size(); ++i) { so[i] = size_t(si[i]) * nb2; dof[i] = size_t(di[i]) * nb2; }
            done = s.copy_regions(src[t], dst[t], so.data(), dof.data(), nb2, si.size());
        }
        if (!done) {
            ggml_init_params vp = { 2 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * vctx = ggml_init(vp);
            const int64_t n_el = src[t]->ne[0] * src[t]->ne[1];
            for (size_t i = 0; i < si.size(); ++i) {
                ggml_reset(vctx);
                ggml_tensor * vs = ggml_view_1d(vctx, src[t], n_el, size_t(si[i]) * nb2);
                ggml_tensor * vd = ggml_view_1d(vctx, dst[t], n_el, size_t(di[i]) * nb2);
                ggml_backend_view_init(vs);
                ggml_backend_view_init(vd);
                ggml_backend_tensor_copy(vs, vd);
            }
            ggml_free(vctx);
        }
        if (st) { st->d2d_bytes += si.size() * nb2; }
    }
    if (st) { st->d2d_s += secs(tc); }
}

// lane-308 D293 lookahead early read. One persistent worker; the next remap waits for it before any read of its own.
static pipe_worker & ahead_worker() { static pipe_worker w; return w; }

// Wait for the in-flight early read; true when it holds data for L (its experts are L.pf_e).
static constexpr double AH_EMA = 0.125; // D320, pre-registered: weight of a new sample in g_ema / rate_ema
static double ema(double old, double x) { return old > 0 ? old + AH_EMA * (x - old) : x; }
// lane-308 D426: a prompt window can hold a first-use pipeline compile (first node of each new shape: blk 3, 6, 9 of the
// first prompt), 5-10x a normal window. The first two samples seed with their minimum; later a sample counts at most 2x.
static double ema_win(double old, double x, int n) {
    return n == 0 ? x : n == 1 ? std::min(old, x) : ema(old, std::min(x, 2.0 * old));
}

static void ahead_wait_drain() {
    auto & s = S();
    if (s.pf_busy) {
        pool_stats & st = s.pf_prompt ? s.pf : s.st; // v8z pa: a prompt read's wait and rate stay out of the decode budget
        const auto t0 = clk::now();
        const bool ok = ahead_worker().wait();
        if (s.pf_ul_ticket && s.upload_wait) {
            s.upload_wait(s.pf_ul_ticket);
            s.pf_ul_ticket = 0;
        }
        st.ah_wait_s += secs(t0);
        st.ah_read_s += s.pf_last_s;
        s.pf_busy = false;
        if (s.pf_cpu_res.active) {
            s.st.ah_issue += s.pf_cpu_res.ah_issue;
            s.st.ah_trim += s.pf_cpu_res.ah_trim;
            s.st.ah_skip += s.pf_cpu_res.ah_skip;
            s.st.ah_experts += s.pf_cpu_res.ah_experts;
            s.st.ah_bytes += s.pf_cpu_res.ah_bytes;
            s.pf_cpu_res = {};
        }
        if (!ok && s.pf_layer) {
            s.pf_layer->pf_e.clear();
            s.pf_layer->pf_scratch_e.clear();
            s.pf_layer->pf_scratch_bank = -1;
            s.pf_layer = nullptr;
        }
        double & rate = s.pf_prompt ? s.rate_p : s.rate_ema;
        if (ok && s.pf_last_bytes && s.pf_last_s > 0) { rate = ema(rate, s.pf_last_bytes / s.pf_last_s); }
    } else if (s.pf_ul_ticket && s.upload_wait) {
        s.upload_wait(s.pf_ul_ticket);
        s.pf_ul_ticket = 0;
    }
}

static bool ahead_wait(llama_moe_pool_layer & L) {
    auto & s = S();
    if (s.g_layer == &L) { // D320: the GPU window this layer's early read overlapped (taken before any wait)
        const double g = secs(s.g_t0);
        L.g_ema = ema(L.g_ema, g);
        s.st.ah_g_s += g;
        s.st.ah_g_n++;
    }
    s.g_layer = nullptr;
    ahead_wait_drain();
    return s.pf_layer == &L && !L.pf_e.empty();
}

static bool ahead_issue(llama_moe_pool_layer & N, std::vector<int32_t> want, uint8_t * buf, size_t cap, bool prompt, int async_bank = -1);

// lane-308 D514, pre-registered: candidates a (layer, rank) must have scored before the PMIN gate may cut it
static constexpr uint32_t AH_SEED = 8;

// lane-308 D514: score L's predicted candidates against `miss` (the experts this node needs from outside the pool). Every
// candidate is scored, read or cut, so the precision the PMIN gate reads is never censored by the gate's own cuts.
static void ahead_score(llama_moe_pool_layer & L, const std::vector<int32_t> & miss, int64_t n_tok) {
    auto & s = S();
    for (const auto & c : L.pc) {
        const bool m = std::find(miss.begin(), miss.end(), c.e) != miss.end();
        L.ah_n[c.rank]++;
        L.ah_u[c.rank] += m;
        s.st.ah_cand++;
        s.st.ah_cand_miss += m;
        if (c.state == 0) { s.st.ah_gate++; s.st.ah_gate_miss += m; }
        if (c.state == 1) { s.st.ah_trim_miss += m; }
        if (s.ah_log) {
            fprintf(s.ah_log, "%d\t%llu\t%lld\t%d\t%d\t%d\t%d\t%.7g\t%.7g\t%.7g\n", L.il, (unsigned long long) L.tick,
                    (long long) n_tok, c.rank, c.e, c.state, int(m), c.sc, c.kth, c.nxt);
        }
    }
    L.pc.clear();
}

// Read N's predicted non-resident experts (pred: [K, n_tok] expert ids, best rank first) into the early stage on the
// worker. Called at the end of the previous layer's remap; the GPU runs that layer's experts meanwhile.
// sel (AHEAD_LOG only, else null): [n_expert, n_tok] the router scores pred was ranked from.
static void ahead_start(llama_moe_pool_layer & N, const ggml_tensor * pred, const ggml_tensor * sel) {
    auto & s = S();
    if (s.pf_layer) { s.pf_layer->pf_e.clear(); s.pf_layer->pf_scratch_e.clear(); s.pf_layer->pf_scratch_bank = -1; s.pf_layer = nullptr; }
    if (s.ahead_auto) { s.g_layer = &N; s.g_t0 = clk::now(); } // D320: N's GPU window starts now
    size_t per = 0;
    for (int t = 0; t < T_N; ++t) { per += N.src[t]->nb[2]; }
    const int64_t K = pred->ne[0];
    if ((int64_t) N.ah_n.size() < K) { N.ah_n.resize(K, 0); N.ah_u.resize(K, 0); }
    N.pc.clear(); // candidates no node of N scored are dropped
    std::vector<int32_t> want;
    for (int64_t r = 0; r < K; ++r) {
        for (int64_t t = 0; t < pred->ne[1]; ++t) {
            const int32_t * pt = (const int32_t *) ((const char *) pred->data + t * pred->nb[1]);
            const int32_t e = pt[r];
            // v8z stage 2: a RAM tier hit needs no early read
            if (e >= 0 && e < N.n_expert && N.slot_of[e] < 0 && (N.tier_of.empty() || N.tier_of[e] < 0) &&
                std::find_if(N.pc.begin(), N.pc.end(), [e](const llama_moe_pool_layer::ah_cand & c) { return c.e == e; }) == N.pc.end()) {
                // D514 gate: this rank of this layer was a real miss less often than PMIN, so its read costs more than it hides
                const bool cut = s.ah_pmin > 0 && N.ah_n[r] >= AH_SEED && N.ah_u[r] < s.ah_pmin * N.ah_n[r];
                llama_moe_pool_layer::ah_cand c = { e, (int32_t) r, cut ? 0 : 1, 0.0f, 0.0f, 0.0f };
                if (sel) {
                    GGML_ASSERT(sel->type == GGML_TYPE_F32 && sel->ne[0] == N.n_expert);
                    const float * sc = (const float *) ((const char *) sel->data + t * sel->nb[1]);
                    c.sc = sc[e];
                    c.kth = sc[pt[K - 1]];
                    c.nxt = -INFINITY;
                    for (int64_t x = 0; x < sel->ne[0]; ++x) {
                        if (sc[x] > c.nxt && std::find(pt, pt + K, (int32_t) x) == pt + K) { c.nxt = sc[x]; }
                    }
                }
                N.pc.push_back(c);
                if (!cut) { want.push_back(e); }
            }
        }
    }
    if (s.ahead_auto && per) {
        // D320 budget: an early read longer than the GPU window makes the next remap wait, and past the window an expert
        // saves at most its own read (if it really misses) while a wrong guess costs its whole read; so read, best rank
        // first, what the measured window hides. One expert while either rate is still unmeasured.
        // ponytail: the rate is measured at the sizes we read (a QD-bound drive reads small batches slower), so the budget
        // errs low; one window per layer, decode and verify widths share it.
        const size_t n_fit = N.g_ema > 0 && s.rate_ema > 0 ? size_t(N.g_ema * s.rate_ema / double(per) + 0.5) : 1;
        if (want.size() > n_fit) {
            s.st.ah_trim += want.size() - n_fit;
            if (n_fit == 0) { s.st.ah_skip++; }
            want.resize(n_fit);
        }
    }
    // counted only when a read starts, so a budget that cuts every read shows 0
    if (!ahead_issue(N, std::move(want), s.ahead_buf, s.pf_cap, false)) { return; }
    if (s.ahead_auto) { s.st.ah_issue++; }
    for (auto & c : N.pc) {
        if (c.state == 1 && std::find(N.pf_e.begin(), N.pf_e.end(), c.e) != N.pf_e.end()) { c.state = 2; }
    }
}

// hq145 Wave 4 Rank 1: CPU lookahead router on ahead_worker (0 GPU ops, 100% off the critical path).
// Copies cur ([n_embd, n_tok] F32) and N's residency bitmap (~2 us on main thread), then runs next_router GEMV +
// sigmoid + bias + top-K + NVMe pre-read on ahead_worker while Vulkan executes layer L.
static float dot_f32_unroll8(const float * GGML_RESTRICT w, const float * GGML_RESTRICT x, int64_t n) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    int64_t k = 0;
    for (; k + 8 <= n; k += 8) {
        s0 += w[k + 0] * x[k + 0]; s1 += w[k + 1] * x[k + 1];
        s2 += w[k + 2] * x[k + 2]; s3 += w[k + 3] * x[k + 3];
        s4 += w[k + 4] * x[k + 4]; s5 += w[k + 5] * x[k + 5];
        s6 += w[k + 6] * x[k + 6]; s7 += w[k + 7] * x[k + 7];
    }
    float sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (; k < n; ++k) { sum += w[k] * x[k]; }
    return sum;
}

static void ahead_start_cpu(llama_moe_pool_layer & L, const ggml_tensor * cur) {
    auto & s = S();
    if (!L.next || !cur || !s.ahead_buf || L.next_router_f32.empty()) { return; }
    if (cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float) || cur->ne[0] != L.next_router_ne0) { return; }
    llama_moe_pool_layer & N = *L.next;
    const int64_t n_embd = L.next_router_ne0;
    const int64_t n_exp = L.next_router_ne1;
    const int64_t n_tok = cur->ne[1];
    if (n_tok <= 0 || n_embd <= 0 || n_exp != N.n_expert) { return; }
    if (s.pf_layer) {
        s.pf_layer->pf_e.clear();
        s.pf_layer->pf_scratch_e.clear();
        s.pf_layer->pf_scratch_bank = -1;
        s.pf_layer = nullptr;
    }
    if (s.ahead_auto) { s.g_layer = &N; s.g_t0 = clk::now(); }
    const int64_t K = std::min<int64_t>(s.ahead, n_exp);
    if (K <= 0) { return; }
    if ((int64_t) N.ah_n.size() < K) { N.ah_n.resize((size_t) K, 0); N.ah_u.resize((size_t) K, 0); }

    s.cpu_ah_cur.resize(size_t(n_tok) * size_t(n_embd));
    for (int64_t t = 0; t < n_tok; ++t) {
        memcpy(s.cpu_ah_cur.data() + size_t(t) * size_t(n_embd),
               (const char *) cur->data + size_t(t) * cur->nb[1],
               size_t(n_embd) * sizeof(float));
    }
    s.cpu_ah_res.assign((size_t) n_exp, 0);
    for (int64_t e = 0; e < n_exp; ++e) {
        if (N.slot_of[e] >= 0 || (!N.tier_of.empty() && N.tier_of[e] >= 0)) { s.cpu_ah_res[(size_t) e] = 1; }
    }
    s.cpu_ah_cut.assign((size_t) K, 0);
    for (int64_t r = 0; r < K; ++r) {
        if (s.ah_pmin > 0 && N.ah_n[(size_t) r] >= AH_SEED && N.ah_u[(size_t) r] < s.ah_pmin * N.ah_n[(size_t) r]) {
            s.cpu_ah_cut[(size_t) r] = 1;
        }
    }
    size_t per = 0;
    for (int t = 0; t < T_N; ++t) { per += N.src[t]->nb[2]; }
    const size_t n_fit = (s.ahead_auto && per)
        ? (N.g_ema > 0 && s.rate_ema > 0 ? size_t(N.g_ema * s.rate_ema / double(per) + 0.5) : 1)
        : SIZE_MAX;
    const bool ahead_auto = s.ahead_auto;
    uint8_t * const buf = s.ahead_buf;
    const size_t cap = s.pf_cap;
    const int plant = s.ahead_plant == 1 ? 1 : 0;
    const bool want_nb = s.nobounce;
    const int nb_plant = s.nb_plant;

    N.pc.clear();
    N.pf_e.clear();
    N.pf_scratch_e.clear();
    N.pf_scratch_bank = -1;
    s.pf_layer = &N;
    s.pf_busy = true;
    s.pf_buf = buf;
    s.pf_prompt = false;
    s.pf_last_s = 0;
    s.pf_last_bytes = 0;
    s.pf_cpu_res = {};
    s.pf_cpu_res.active = true;

    llama_moe_pool_layer * lp = &L;
    llama_moe_pool_layer * np = &N;
    ahead_worker().start([lp, np, n_tok, n_embd, n_exp, K, per, ahead_auto, n_fit, buf, cap, plant, want_nb, nb_plant] {
        auto & s = S();
        const auto & L = *lp;
        auto & N = *np;
        const auto t0 = clk::now();
        const float * const w_base = L.next_router_f32.data();
        const bool has_bias = !L.next_bias_f32.empty();
        const float * const b_base = has_bias ? L.next_bias_f32.data() : nullptr;

        std::vector<float> scores((size_t) n_exp);
        std::vector<int32_t> idx((size_t) n_exp);
        std::vector<int32_t> pred(size_t(n_tok) * size_t(K));
        for (int64_t t = 0; t < n_tok; ++t) {
            const float * const x = s.cpu_ah_cur.data() + size_t(t) * size_t(n_embd);
            for (int64_t e = 0; e < n_exp; ++e) {
                float v = dot_f32_unroll8(w_base + size_t(e) * size_t(n_embd), x, n_embd);
                if (has_bias) { v = 1.0f / (1.0f + std::exp(-v)) + b_base[e]; }
                scores[(size_t) e] = v;
                idx[(size_t) e] = (int32_t) e;
            }
            std::partial_sort(idx.begin(), idx.begin() + static_cast<decltype(idx)::difference_type>(K), idx.end(), [&](int32_t a, int32_t b) {
                return scores[(size_t) a] != scores[(size_t) b] ? scores[(size_t) a] > scores[(size_t) b] : a < b;
            });
            for (int64_t r = 0; r < K; ++r) { pred[size_t(t) * size_t(K) + size_t(r)] = idx[(size_t) r]; }
        }

        std::vector<int32_t> want;
        want.reserve(size_t(K) * size_t(n_tok));
        for (int64_t r = 0; r < K; ++r) {
            const bool cut = s.cpu_ah_cut[(size_t) r] != 0;
            for (int64_t t = 0; t < n_tok; ++t) {
                const int32_t e = pred[size_t(t) * size_t(K) + size_t(r)];
                if (e >= 0 && e < n_exp && !s.cpu_ah_res[(size_t) e] &&
                    std::find_if(N.pc.begin(), N.pc.end(), [e](const llama_moe_pool_layer::ah_cand & c) { return c.e == e; }) == N.pc.end()) {
                    N.pc.push_back({ e, (int32_t) r, cut ? 0 : 1, 0.0f, 0.0f, 0.0f });
                    if (!cut) { want.push_back(e); }
                }
            }
        }
        if (ahead_auto && per && want.size() > n_fit) {
            s.pf_cpu_res.ah_trim += want.size() - n_fit;
            if (n_fit == 0) { s.pf_cpu_res.ah_skip++; }
            want.resize(n_fit);
        }

        moe_disk_reader * rd[T_N] = {};
        bool multi = true;
        for (int t = 0; t < T_N; ++t) {
            void * r = nullptr;
            multi = multi && ggml_moe_disk_batch_of(N.src[t]->data, &r) == moe_disk_batch && r;
            rd[t] = static_cast<moe_disk_reader *>(r);
        }
        const bool nb = want_nb && multi;
        const size_t slot = per + (nb ? T_N * 2 * NB_ALIGN : 0);
        const size_t room = nb && cap > NB_ALIGN ? cap - NB_ALIGN : cap;
        if (per && want.size() > room / slot) { want.resize(room / slot); }
        if (want.empty()) {
            s.pf_last_s = 0;
            s.pf_last_bytes = 0;
            return true;
        }

        N.pf_e = std::move(want);
        N.pf_off.assign(N.pf_e.size() * T_N, 0);
        std::vector<ggml_moe_disk_range> rr[T_N];
        const ggml_moe_disk_range * rp[T_N];
        size_t rn[T_N];
        size_t off = 0;
        for (int t = 0; t < T_N; ++t) {
            const size_t nb2 = N.src[t]->nb[2];
            rr[t].reserve(N.pf_e.size());
            for (size_t i = 0; i < N.pf_e.size(); ++i) {
                if (nb) { off = nb_at(buf, off, rd[t]->offset + uint64_t(N.pf_e[i]) * nb2 + nb_plant); }
                N.pf_off[i * T_N + t] = off;
                const int32_t e = plant ? (N.pf_e[i] + 1) % (int32_t) N.n_expert : N.pf_e[i];
                rr[t].push_back({ uint64_t(e) * nb2, buf + off, nb2 });
                off += nb2;
            }
            rp[t] = rr[t].data();
            rn[t] = rr[t].size();
        }
        int rc = multi ? moe_disk_batch_multi(rd, rp, rn, T_N, nullptr, nb) : -1;
        for (int t = 0; rc < 0 && t < T_N; ++t) {
            uint64_t phys = 0;
            if (!ggml_moe_disk_read_batch(N.src[t]->data, rr[t].data(), rr[t].size(), &phys)) { rc = 0; }
            if (t == T_N - 1 && rc < 0) { rc = 1; }
        }
        const size_t bytes = N.pf_e.size() * per;
        s.pf_last_s = secs(t0);
        s.pf_last_bytes = bytes;
        if (rc == 1) {
            if (ahead_auto) { s.pf_cpu_res.ah_issue = 1; }
            s.pf_cpu_res.ah_experts = N.pf_e.size();
            s.pf_cpu_res.ah_bytes = bytes;
            for (auto & c : N.pc) {
                if (c.state == 1 && std::find(N.pf_e.begin(), N.pf_e.end(), c.e) != N.pf_e.end()) { c.state = 2; }
            }
        }
        return rc == 1;
    });
}

// Start the early read of N's experts `want` (in that order, cut to what `buf` holds) on the one early-read worker. The
// caller has waited for the previous read (ahead_wait). prompt = a prompt-ahead read (v8z pa): its stats go to s.pf.
// async_bank >= 0 (Rank 2B): after the NVMe read lands in `buf`, immediately submit an async transfer_queue upload
// into N.scratch[async_bank * scratch_half + i] while the GPU computes the current layer on the other bank.
static bool ahead_issue(llama_moe_pool_layer & N, std::vector<int32_t> want, uint8_t * buf, size_t cap, bool prompt, int async_bank) {
    auto & s = S();
    size_t per = 0;
    for (int t = 0; t < T_N; ++t) { per += N.src[t]->nb[2]; }
    // D518 no-bounce: the readers' file offsets place each range (nb_at); a padded expert needs up to 2 sectors a role more
    moe_disk_reader * rd0[T_N] = {};
    bool nb = s.nobounce;
    for (int t = 0; t < T_N && nb; ++t) {
        void * r = nullptr;
        nb = ggml_moe_disk_batch_of(N.src[t]->data, &r) == moe_disk_batch && r;
        rd0[t] = static_cast<moe_disk_reader *>(r);
    }
    const size_t slot = per + (nb ? T_N * 2 * NB_ALIGN : 0), room = nb && cap > NB_ALIGN ? cap - NB_ALIGN : cap;
    if (per && want.size() > room / slot) { want.resize(room / slot); }
    if (async_bank >= 0 && s.scratch_half > 0 && want.size() > (size_t) s.scratch_half) { want.resize((size_t) s.scratch_half); }
    if (want.empty() || !buf) { return false; }
    if (s.pf_layer && s.pf_layer != &N) {
        s.pf_layer->pf_e.clear();
        s.pf_layer->pf_scratch_e.clear();
        s.pf_layer->pf_scratch_bank = -1;
    } // a stage never read by its layer is dropped
    N.pf_e = std::move(want);
    N.pf_scratch_e.clear();
    N.pf_scratch_bank = -1;
    N.pf_off.assign(N.pf_e.size() * T_N, 0);
    size_t off = 0;
    for (int t = 0; t < T_N; ++t) {
        const size_t nb2 = N.src[t]->nb[2];
        for (size_t i = 0; i < N.pf_e.size(); ++i) {
            if (nb) { off = nb_at(buf, off, rd0[t]->offset + uint64_t(N.pf_e[i]) * nb2 + s.nb_plant); }
            N.pf_off[i * T_N + t] = off;
            off += nb2;
        }
    }
    off = N.pf_e.size() * per; // the bytes read (stats), not the padded stage extent
    pool_stats & st = prompt ? s.pf : s.st;
    s.pf_layer = &N;
    s.pf_busy = true;
    s.pf_buf = buf;
    s.pf_prompt = prompt;
    s.pf_cpu_res = {};
    s.pf_ul_ticket = 0;
    st.ah_experts += N.pf_e.size();
    st.ah_bytes += off;
    s.pf_last_bytes = off;
    llama_moe_pool_layer * np = &N;
    // AHEAD_PLANT=1: every early read takes wrong bytes; =2 (v8z pa): prompt-ahead reads only (test-only RED arms)
    const int plant = s.ahead_plant == 1 || (s.ahead_plant == 2 && prompt) ? 1 : 0;
    const bool do_async_ul = prompt && async_bank >= 0 && s.async_scratch && s.scratch_half > 0 &&
                             s.upload_regions_async != nullptr && s.upload_wait != nullptr && N.scratch[0] != nullptr;
    const int32_t ul_base = do_async_ul ? async_bank * s.scratch_half : 0;
    ahead_worker().start([np, plant, buf, nb, do_async_ul, async_bank, ul_base] {
        auto & s = S();
        auto & N = *np;
        const auto t0 = clk::now();
        std::vector<ggml_moe_disk_range> rr[T_N];
        moe_disk_reader * rd[T_N] = {};
        const ggml_moe_disk_range * rp[T_N];
        size_t rn[T_N];
        bool multi = true;
        for (int t = 0; t < T_N; ++t) {
            const size_t nb2 = N.src[t]->nb[2];
            for (size_t i = 0; i < N.pf_e.size(); ++i) {
                // GGML_ARIFI_MOE_POOL_AHEAD_PLANT=1: test-only planted arm, the early read takes the next expert's bytes
                const int32_t e = plant ? (N.pf_e[i] + 1) % (int32_t) N.n_expert : N.pf_e[i];
                rr[t].push_back({ uint64_t(e) * nb2, buf + N.pf_off[i * T_N + t], nb2 });
            }
            void * r = nullptr;
            multi = multi && ggml_moe_disk_batch_of(N.src[t]->data, &r) == moe_disk_batch && r;
            rd[t] = static_cast<moe_disk_reader *>(r);
            rp[t] = rr[t].data();
            rn[t] = rr[t].size();
        }
        int rc = multi ? moe_disk_batch_multi(rd, rp, rn, T_N, nullptr, nb) : -1;
        for (int t = 0; rc < 0 && t < T_N; ++t) {
            uint64_t phys = 0;
            if (!ggml_moe_disk_read_batch(N.src[t]->data, rr[t].data(), rr[t].size(), &phys)) { rc = 0; }
            if (t == T_N - 1 && rc < 0) { rc = 1; }
        }
        s.pf_last_s = secs(t0);
        if (rc == 1 && do_async_ul && !N.pf_e.empty()) {
            const size_t n_e = N.pf_e.size();
            std::vector<ggml_tensor *> ul_d;
            std::vector<size_t> ul_so, ul_do, ul_n;
            ul_d.reserve(n_e * T_N); ul_so.reserve(n_e * T_N); ul_do.reserve(n_e * T_N); ul_n.reserve(n_e * T_N);
            // Role-major order so consecutive experts coalesce into contiguous VkBufferCopy runs when unpadded
            for (int r = 0; r < T_N; ++r) {
                const size_t nb2 = N.src[r]->nb[2];
                for (size_t i = 0; i < n_e; ++i) {
                    ul_d.push_back(N.scratch[r]);
                    ul_so.push_back(N.pf_off[i * T_N + r]);
                    ul_do.push_back(size_t(ul_base + (int32_t) i) * nb2);
                    ul_n.push_back(nb2);
                }
            }
            const uint64_t tk = s.upload_regions_async(buf, ul_d.data(), ul_so.data(), ul_do.data(), ul_n.data(), ul_d.size());
            if (tk != 0) {
                s.pf_ul_ticket = tk;
                N.pf_scratch_e = N.pf_e;
                N.pf_scratch_bank = async_bank;
            }
        }
        return rc == 1;
    });
    return true;
}

// v8z stage 2: wait for the in-flight copy-out. Every reader of the pool maps (remap, stage) calls this first, so a copied-out
// slot is never reused and a tier entry never read before its copy landed.
static void tier_wait() {
    auto & s = S();
    if (!s.tier.ticket) { return; }
    const auto t0 = clk::now();
    s.dl_wait(s.tier.ticket);
    s.st.rt_wait_s += secs(t0);
    s.tier.ticket = 0;
}

// The least recently used tier slot; its old expert leaves the tier.
static int32_t tier_alloc() {
    auto & s = S();
    auto & T = s.tier;
    int32_t best = 0;
    for (int32_t t = 1; t < (int32_t) T.owner.size(); ++t) {
        if (T.tick[t] < T.tick[best]) { best = t; }
    }
    if (T.owner[best] >= 0) {
        const int64_t ne = s.layers[0]->n_expert; // every pooled layer routes the same expert count
        s.layers[size_t(T.owner[best] / ne)]->tier_of[size_t(T.owner[best] % ne)] = -1;
        T.owner[best] = -1;
    }
    return best;
}

// D458 SLRU (upstream 33d6135cbe form) + hq145 Magnitude ec12dc53 eviction-pump guard:
// a hit protects its slot (at most half the slots; overflow demotes the oldest protected slot to the newest probation one).
// When the RAM tier is active, prefer empty slots then slots already backed in L.tier_of before evicting VRAM-only experts
// (prevents dropping VRAM-only residents straight to NVMe while RAM-backed experts sit in VRAM).
static int32_t pool_victim(const llama_moe_pool_layer & L, uint64_t node_tick, bool occupied_only) {
    const bool two = !L.prot.empty();
    const bool has_tier = !S().tier.owner.empty() && !L.tier_of.empty();
    for (int pass = 0; pass < (two ? 2 : 1); ++pass) {
        int32_t v_empty = -1, v_backed = -1, v_any = -1;
        uint64_t best_backed = UINT64_MAX, best_any = UINT64_MAX;
        for (int32_t sl = 0; sl < L.n_slots; ++sl) {
            const int32_t ex = L.expert_of[sl];
            if (occupied_only && ex < 0) { continue; }
            if (two && (L.prot[sl] != 0) != (pass == 1)) { continue; }
            if (L.last_use[sl] == node_tick) { continue; }
            if (ex < 0) {
                if (v_empty < 0) { v_empty = sl; }
                continue;
            }
            if (has_tier && L.tier_of[ex] >= 0 && L.last_use[sl] < best_backed) {
                best_backed = L.last_use[sl];
                v_backed = sl;
            }
            if (L.last_use[sl] < best_any) {
                best_any = L.last_use[sl];
                v_any = sl;
            }
        }
        if (v_empty >= 0) { return v_empty; }
        if (v_backed >= 0) { return v_backed; }
        if (v_any >= 0) { return v_any; }
    }
    return -1;
}
static void pool_hit(llama_moe_pool_layer & L, int32_t sl, uint64_t node_tick) {
    if (L.prot.empty() || L.prot[sl]) { return; }
    L.prot[sl] = 1;
    if (++L.n_prot <= L.n_slots / 2) { return; }
    int32_t d = -1;
    uint64_t best = UINT64_MAX;
    for (int32_t x = 0; x < L.n_slots; ++x) {
        if (L.prot[x] && L.last_use[x] != node_tick && L.last_use[x] < best) { best = L.last_use[x]; d = x; }
    }
    if (d >= 0) { L.prot[d] = 0; L.n_prot--; L.last_use[d] = node_tick - 1; }
}
static void pool_free(llama_moe_pool_layer & L, int32_t sl) {
    if (!L.prot.empty() && L.prot[sl]) { L.prot[sl] = 0; L.n_prot--; }
}

// After L's remap: keep T.spare free slots in L. The LRU experts this node does not use leave the pool; the ones not yet in
// RAM are copied out on the transfer queue without a wait (the GPU computes this layer meanwhile; it never reads them).
static void tier_copy_out(llama_moe_pool_layer & L, uint64_t node_tick) {
    auto & s = S();
    auto & T = s.tier;
    if (T.owner.empty()) { return; }
    int32_t n_free = 0;
    for (int32_t e : L.expert_of) { n_free += e < 0; }
    struct reg { ggml_tensor * src; size_t so, dofs, n; };
    std::map<size_t, std::vector<reg>> by_piece;
    while (n_free < T.spare) {
        const int32_t v = pool_victim(L, node_tick, true);
        if (v < 0) { break; }
        pool_free(L, v);
        const int32_t x = L.expert_of[v];
        if (L.tier_of[x] < 0) {
            const int32_t t = tier_alloc();
            T.owner[t] = int64_t(L.li) * L.n_expert + x;
            L.tier_of[x] = t;
            for (int r = 0; r < T_N; ++r) {
                const size_t nb2 = L.src[r]->nb[2];
                by_piece[size_t(t) / T.per_piece].push_back({ L.pool[r], size_t(v) * nb2, T.off(t, L, r), nb2 });
                s.st.rt_out_bytes += nb2;
            }
            s.st.rt_out++;
        }
        T.tick[L.tier_of[x]] = ++T.clock;
        L.slot_of[x] = -1;
        L.expert_of[v] = -1;
        L.last_use[v] = 0;
        n_free++;
    }
    for (auto & kv : by_piece) {
        std::vector<ggml_tensor *> src;
        std::vector<size_t> so, dofs, n;
        for (auto & r : kv.second) { src.push_back(r.src); so.push_back(r.so); dofs.push_back(r.dofs); n.push_back(r.n); }
        const uint64_t tk = s.dl_async(src.data(), so.data(), T.piece[kv.first], dofs.data(), n.data(), src.size());
        if (!tk) { GGML_ABORT("[moe-pool] ram tier copy-out refused by the backend"); }
        T.ticket = std::max(T.ticket, tk);
    }
}

// Host op: routed expert ids -> pool slot ids, promoting misses. Single task (n_tasks = 1).
// pred (lookahead, may be null): [K, n_tok] the next layer's experts predicted from this layer's FFN input.
// cur (Rank 1 CPU lookahead, may be null): [n_embd, n_tok] F32 FFN input passed directly to ahead_worker.
static void remap_core(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * pred, const ggml_tensor * sel, llama_moe_pool_layer & L,
        const ggml_tensor * pred2 = nullptr, const ggml_tensor * cur = nullptr);
// lane-308 r364 COUNT2: c = the il + 2 experts predicted from this layer's FFN input [K, n_tok] (scored only)
static void remap_op3c(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * c, int ith, int nth, void * ud) {
    (void) nth;
    if (ith == 0) { remap_core(dst, a, b, nullptr, *(llama_moe_pool_layer *) ud, c); }
}
static void remap_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * ud) {
    (void) nth;
    if (ith == 0) { remap_core(dst, a, nullptr, nullptr, *(llama_moe_pool_layer *) ud); }
}
static void remap_op2(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * ud) {
    (void) nth;
    if (ith == 0) { remap_core(dst, a, b, nullptr, *(llama_moe_pool_layer *) ud); }
}
// hq145 Wave 4 Rank 1: b = cur ([n_embd, n_tok] F32) for off-critical-path CPU lookahead router on ahead_worker
static void remap_op2_cur(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, int ith, int nth, void * ud) {
    (void) nth;
    if (ith == 0) { remap_core(dst, a, nullptr, nullptr, *(llama_moe_pool_layer *) ud, nullptr, b); }
}
// lane-308 D514 AHEAD_LOG: c = the router scores [n_expert, n_tok] behind the prediction b
static void remap_op3(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * b, const ggml_tensor * c, int ith, int nth, void * ud) {
    (void) nth;
    if (ith == 0) { remap_core(dst, a, b, c, *(llama_moe_pool_layer *) ud); }
}
static void remap_core(ggml_tensor * dst, const ggml_tensor * a, const ggml_tensor * pred, const ggml_tensor * sel, llama_moe_pool_layer & L,
        const ggml_tensor * pred2, const ggml_tensor * cur) {
    const auto t0 = clk::now();
    auto & s = S();
    std::lock_guard<std::mutex> lock(s.mu);
    tier_wait();
    const bool have_pf = (s.ahead > 0 || s.pa_on) && ahead_wait(L);
    const int64_t k = a->ne[0], n_tok = a->ne[1];
    const uint64_t node_tick = ++L.tick;
    std::vector<int32_t> miss_e;
    uint64_t miss_tok = 0; // COUNT2: per-token misses summed (each token's row reading alone)
    uint64_t uniq_hit = 0; // COUNT2: distinct resident experts of this node
    // pin every hit first so no promotion of this node evicts an expert the node uses
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t * row = (const int32_t *) ((const char *) a->data + t * a->nb[1]);
        for (int64_t j = 0; j < k; ++j) {
            const int32_t e = row[j];
            GGML_ASSERT(e >= 0 && e < L.n_expert);
            if (!L.pick_cnt.empty()) { L.pick_cnt[e]++; }
            const int32_t sl = L.slot_of[e];
            if (sl >= 0) {
                if (L.last_use[sl] != node_tick) { s.st.hits++; uniq_hit++; L.last_use[sl] = node_tick; pool_hit(L, sl, node_tick); }
            } else {
                miss_tok++;
                if (std::find(miss_e.begin(), miss_e.end(), e) == miss_e.end()) { miss_e.push_back(e); }
            }
        }
    }
    s.st.misses += miss_e.size();
    if (s.count2) {
        if (n_tok > 1) {
            s.st.g_nodes++; s.st.g_miss_tok += miss_tok; s.st.g_miss += miss_e.size();
            // PF-17 (GPU side): expert weight reads per token summed vs once per expert of the node, hits included
            s.st.g_pick_tok += (uint64_t) (n_tok * k); s.st.g_pick += uniq_hit + miss_e.size();
        }
        if (L.pc2_set) {
            // same nodes for both leads: s = 1 candidates are scored here before ahead_score clears them
            auto named = [&](int32_t e) { return std::find(miss_e.begin(), miss_e.end(), e) != miss_e.end(); };
            s.st.l2_nodes++;
            s.st.l2_miss += miss_e.size();
            s.st.l2_cand += L.pc2.size();
            for (int32_t e : L.pc2) { s.st.l2_hit += named(e); }
            s.st.l1_cand += L.pc.size();
            for (const auto & c : L.pc) { s.st.l1_hit += named(c.e); }
            L.pc2.clear();
            L.pc2_set = false;
        }
    }
    ahead_score(L, miss_e, n_tok);
    if (!miss_e.empty()) {
        std::vector<int32_t> slots;
        slots.reserve(miss_e.size());
        for (int32_t e : miss_e) {
            const int32_t victim = pool_victim(L, node_tick, false);
            if (victim < 0) {
                s.st.overflow++;
                GGML_ABORT("[moe-pool] layer %d: node needs more distinct experts than its %d slots (lower -ub)", L.il, L.n_slots);
            }
            if (L.expert_of[victim] >= 0) { L.slot_of[L.expert_of[victim]] = -1; }
            pool_free(L, victim);
            L.expert_of[victim] = e;
            L.slot_of[e] = victim;
            L.last_use[victim] = node_tick;
            slots.push_back(victim);
        }
        // D293: misses read early are uploaded from the early stage; the rest are read from NVMe as before. Same slots,
        // same bytes per slot.
        std::vector<int32_t> ds, de;
        std::vector<ggml_tensor *> ud;
        std::vector<size_t> us, uo, un;
        struct treg { ggml_tensor * dst; size_t so, dofs, n; };
        std::map<size_t, std::vector<treg>> tier_up; // v8z stage 2: misses held in RAM, per pinned piece
        auto & T = s.tier;
        size_t n_ram = 0;
        for (size_t i = 0; i < miss_e.size(); ++i) {
            const auto it = have_pf ? std::find(L.pf_e.begin(), L.pf_e.end(), miss_e[i]) : L.pf_e.end();
            if (it == L.pf_e.end() && !L.tier_of.empty() && L.tier_of[miss_e[i]] >= 0) {
                int32_t t = L.tier_of[miss_e[i]];
                T.tick[t] = ++T.clock;
                if (T.plant) { t = (t + 1) % (int32_t) T.owner.size(); } // GGML_ARIFI_MOE_POOL_RAM_PLANT=1: test-only wrong bytes (RED)
                for (int r = 0; r < T_N; ++r) {
                    const size_t nb2 = L.src[r]->nb[2];
                    tier_up[size_t(t) / T.per_piece].push_back({ L.pool[r], T.off(t, L, r), size_t(slots[i]) * nb2, nb2 });
                }
                s.st.rt_hit++;
                n_ram++;
                continue;
            }
            if (it == L.pf_e.end()) { ds.push_back(slots[i]); de.push_back(miss_e[i]); continue; }
            const size_t p = size_t(it - L.pf_e.begin());
            for (int t = 0; t < T_N; ++t) {
                const size_t nb2 = L.src[t]->nb[2];
                ud.push_back(L.pool[t]); us.push_back(L.pf_off[p * T_N + t]); uo.push_back(size_t(slots[i]) * nb2); un.push_back(nb2);
            }
        }
        if (s.ahead > 0) { s.st.ah_miss += miss_e.size(); s.st.ah_served += miss_e.size() - ds.size() - n_ram; }
        if (!tier_up.empty()) {
            const auto tu = clk::now();
            for (auto & kv : tier_up) {
                std::vector<ggml_tensor *> dd;
                std::vector<size_t> so, dofs, n;
                for (auto & r : kv.second) { dd.push_back(r.dst); so.push_back(r.so); dofs.push_back(r.dofs); n.push_back(r.n); }
                if (!s.upload_regions || !s.upload_regions(T.piece[kv.first], dd.data(), so.data(), dofs.data(), n.data(), dd.size())) {
                    for (size_t j = 0; j < dd.size(); ++j) { ggml_backend_tensor_set(dd[j], T.piece[kv.first] + so[j], dofs[j], n[j]); }
                }
                for (size_t x : n) { s.st.bytes += x; }
            }
            s.st.rt_up_s += secs(tu);
        }
        // When both early-read hits (ud in pf_buf) and cold NVMe misses (ds) exist, start ud's DMA on transfer_queue
        // asynchronously before fill() reads ds from NVMe so ud overlaps ds's read and avoids a second critical-path wait.
        uint64_t ud_tk = 0;
        if (!ud.empty() && !ds.empty() && s.upload_regions_async && s.upload_wait) {
            ud_tk = s.upload_regions_async(s.pf_buf, ud.data(), us.data(), uo.data(), un.data(), ud.size());
        }
        if (!ds.empty() && !fill(L, ds, de, &s.st)) {
            if (ud_tk) { s.upload_wait(ud_tk); }
            GGML_ABORT("[moe-pool] promotion failed");
        }
        if (!ud.empty()) {
            const auto tu = clk::now();
            if (ud_tk) {
                s.upload_wait(ud_tk);
            } else if (!s.upload_regions || !s.upload_regions(s.pf_buf, ud.data(), us.data(), uo.data(), un.data(), ud.size())) {
                for (size_t i = 0; i < ud.size(); ++i) { ggml_backend_tensor_set(ud[i], s.pf_buf + us[i], uo[i], un[i]); }
            }
            s.st.upload_s += secs(tu);
            for (size_t n : un) { s.st.bytes += n; }
        }
    }
    if (have_pf) { L.pf_e.clear(); L.pf_scratch_e.clear(); L.pf_scratch_bank = -1; s.pf_layer = nullptr; } // consumed: never reuse stale stage if later layers skip lookahead
    int32_t * out = (int32_t *) dst->data;
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t * row = (const int32_t *) ((const char *) a->data + t * a->nb[1]);
        for (int64_t j = 0; j < k; ++j) {
            const int32_t sl = L.slot_of[row[j]];
            out[t * k + j] = s.remap_plant ? (sl + 1) % L.n_slots : sl;
        }
    }
    tier_copy_out(L, node_tick);
    if (cur && L.next && s.ahead > 0 && s.cpu_ahead) {
        ahead_start_cpu(L, cur);
    } else if (pred && L.next && s.ahead > 0) {
        ahead_start(*L.next, pred, sel);
    }
    if (pred2 && L.next2) {
        // COUNT2: record il + 2's non-resident predicted experts (union over tokens); scored at its next node, never read
        llama_moe_pool_layer & N2 = *L.next2;
        N2.pc2.clear();
        for (int64_t t = 0; t < pred2->ne[1]; ++t) {
            const int32_t * pt = (const int32_t *) ((const char *) pred2->data + t * pred2->nb[1]);
            for (int64_t r = 0; r < pred2->ne[0]; ++r) {
                const int32_t e = pt[r];
                if (e >= 0 && e < N2.n_expert && N2.slot_of[e] < 0 && (N2.tier_of.empty() || N2.tier_of[e] < 0) &&
                    std::find(N2.pc2.begin(), N2.pc2.end(), e) == N2.pc2.end()) {
                    N2.pc2.push_back(e);
                }
            }
        }
        N2.pc2_set = true;
    }
    // lane-308 layer B: prefix unions for this pass (the first pooled layer opens a pass; a node of another width, e.g. an
    // MTP head after the verify, does not mix in)
    if (L.first) {
        s.ru_n = (int32_t) std::min<int64_t>(n_tok, pool_state::RU_MAX);
        std::fill(s.ru, s.ru + pool_state::RU_MAX, 0);
    }
    if (n_tok == s.ru_n) {
        int32_t seen[pool_state::RU_MAX * 16];
        int32_t n_seen = 0;
        for (int64_t t = 0; t < n_tok; ++t) {
            const int32_t * row = (const int32_t *) ((const char *) a->data + t * a->nb[1]);
            for (int64_t j = 0; j < k && n_seen < (int32_t) (sizeof(seen) / sizeof(seen[0])); ++j) {
                if (std::find(seen, seen + n_seen, row[j]) == seen + n_seen) { seen[n_seen++] = row[j]; }
            }
            s.ru[t] += n_seen;
        }
    }
    const double layer_op_s = secs(t0);
    s.st.nodes++;
    s.st.op_s += layer_op_s;
    if (L.first) {
        if (s.round_n_tok > 0) {
            const double cur_ms_per_tok = (s.round_op_s * 1000.0) / (double) s.round_n_tok;
            const double prev = s.ema_miss_ms_per_tok.load(std::memory_order_relaxed);
            const double next = (prev <= 0.0) ? cur_ms_per_tok : (0.80 * prev + 0.20 * cur_ms_per_tok);
            s.ema_miss_ms_per_tok.store(next, std::memory_order_relaxed);

            const uint64_t dh = s.st.hits   >= s.round_hits   ? (s.st.hits   - s.round_hits)   : 0;
            const uint64_t dm = s.st.misses >= s.round_misses ? (s.st.misses - s.round_misses) : 0;
            if (dh + dm > 0) {
                const double cur_rate  = (double) dm / (double) (dh + dm);
                const double prev_rate = s.ema_miss_rate.load(std::memory_order_relaxed);
                const double next_rate = (prev_rate <= 0.0) ? cur_rate : (0.80 * prev_rate + 0.20 * cur_rate);
                s.ema_miss_rate.store(next_rate, std::memory_order_relaxed);
            }
        }
        s.round_op_s   = layer_op_s;
        s.round_n_tok  = n_tok;
        s.round_hits   = s.st.hits;
        s.round_misses = s.st.misses;
        // drafted decode verifies 2-3 tokens per node, so count tokens per node (n_tok == 1 only never printed, D195)
        s.st.tokens += (uint64_t) n_tok;
        if (s.stats_every > 0 && ++s.first_nodes % s.stats_every == 0) { s.print_stats("stat"); }
        // lane-308 D926 GGML_ARIFI_MOE_POOL_ROUND=1: raw cumulative counters once per decode pass; a reader diffs them
        static const bool round_log = getenv("GGML_ARIFI_MOE_POOL_ROUND") && atoi(getenv("GGML_ARIFI_MOE_POOL_ROUND")) == 1;
        if (round_log) {
            const pool_stats & c = s.st;
            fprintf(stderr, "[moe-pool] round us=%lld n_tok=%lld tokens=%llu nodes=%llu hits=%llu misses=%llu bytes=%llu "
                    "ah_experts=%llu ah_bytes=%llu ah_served=%llu rt_hit=%llu read_us=%.0f upload_us=%.0f ah_read_us=%.0f "
                    "ah_wait_us=%.0f op_us=%.0f\n",
                    (long long) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count(),
                    (long long) n_tok, (unsigned long long) c.tokens, (unsigned long long) c.nodes,
                    (unsigned long long) c.hits, (unsigned long long) c.misses, (unsigned long long) c.bytes,
                    (unsigned long long) c.ah_experts, (unsigned long long) c.ah_bytes, (unsigned long long) c.ah_served,
                    (unsigned long long) c.rt_hit, 1e6 * c.read_s, 1e6 * c.upload_s, 1e6 * c.ah_read_s, 1e6 * c.ah_wait_s,
                    1e6 * c.op_s);
        }
    } else {
        s.round_op_s += layer_op_s;
    }
}

// Host op for prompt batches: load every expert the node routes to into the shared full-layer scratch (indexed by
// expert id), so the backend MUL_MAT_ID runs the whole batch at once; ids pass through unchanged. Pool hits are copied
// device-to-device, misses read from NVMe.
// ponytail: one backend copy per expert per role (a submit each); a multi-region copy is the upgrade if it shows.
// out2 == nullptr: copy path, out = the expert ids (the scratch holds every routed expert). out2 != nullptr: dual path,
// out = pool slot of each hit (-1 for a miss), out2 = expert id of each miss in the scratch (-1 for a hit); no hit copy.
static void stage_core(int32_t * out, int32_t * out2, const ggml_tensor * a, llama_moe_pool_layer & L) {
    const auto t0 = clk::now();
    auto & s = S();
    std::lock_guard<std::mutex> lock(s.mu);
    tier_wait();
    const int64_t k = a->ne[0], n_tok = a->ne[1];
    // v8z pa: the GPU window this node's early read overlapped (per token), then wait for that read (one early-read worker)
    if (s.gp_layer == &L) { s.gp_tok = ema_win(s.gp_tok, secs(s.gp_t0) / double(n_tok), s.gp_n++); }
    s.gp_layer = nullptr;
    const bool have_pf = (s.ahead > 0 || s.pa_on) && ahead_wait(L);
    std::vector<int32_t> need(L.n_expert, 0); // tokens routed to each expert in this node
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t * row = (const int32_t *) ((const char *) a->data + t * a->nb[1]);
        for (int64_t j = 0; j < k; ++j) {
            GGML_ASSERT(row[j] >= 0 && row[j] < L.n_expert);
            need[row[j]]++;
        }
    }
    const uint64_t node_tick = ++L.tick;
    std::vector<int32_t> experts, hit_e, hit_sl;
    if (L.p_use.empty()) { L.p_use.assign(L.n_expert, 0); }
    for (int32_t e = 0; e < (int32_t) L.n_expert; ++e) {
        if (!need[e]) { continue; }
        L.p_use[e] = node_tick;
        if (s.d2d && L.slot_of[e] >= 0) {
            // no SLRU protect here: a prompt node hits nearly every slot at once (no recency signal), and protecting them
            // all would leave the pool fully protected = plain LRU for decode
            hit_e.push_back(e); hit_sl.push_back(L.slot_of[e]); L.last_use[L.slot_of[e]] = node_tick;
        } else { experts.push_back(e); }
    }
    ahead_score(L, experts, n_tok); // D514: a decode prediction whose layer runs next as a prompt node
    L.pc2.clear(); L.pc2_set = false; // COUNT2: a lead-2 guess consumed by a prompt node is not scored

    const int32_t scr_cap = (int32_t) L.scratch[0]->ne[2];
    const bool ping_pong = out2 != nullptr && s.scratch_half > 0;
    const int cur_bank = ping_pong ? (L.li & 1) : 0;
    const int32_t bank_base = ping_pong ? cur_bank * s.scratch_half : 0;
    const bool use_direct = out2 != nullptr && s.direct_promote && !s.dual_plant && s.promote && s.d2d && !experts.empty();

    size_t n_prom = 0;
    if (use_direct) {
        // hq145 Wave 4 Rank 2A (Direct-Promote): select promoted misses BEFORE building out/out2 and BEFORE uploading,
        // assign their pool slots now, upload them straight into L.pool[victim], and route them through Pass 1 (out).
        // Zero copy_d2d during prompt prefill (d2d_ms = 0.0), 100% bit-identical output.
        const bool opt_wide = s.promote_opt && n_tok >= s.dual_min;
        std::vector<int32_t> cand;
        if (opt_wide) {
            cand.reserve(experts.size());
            for (int32_t e : experts) {
                if (need[e] >= 2) { cand.push_back(e); }
            }
        } else {
            cand = experts;
        }
        const size_t max_prom = opt_wide ? size_t(2) * size_t(s.n_used) : size_t(s.small_max) * size_t(s.n_used);
        const size_t cap = std::min<size_t>(max_prom, L.n_slots > (int32_t) hit_e.size() ? L.n_slots - hit_e.size() : 0);
        if (!cand.empty() && cap > 0) {
            std::stable_sort(cand.begin(), cand.end(), [&](int32_t x, int32_t y) { return need[x] > need[y]; });
            if (cand.size() > cap) { cand.resize(cap); }
            for (int32_t e : cand) {
                const int32_t victim = pool_victim(L, node_tick, false);
                if (victim < 0) { break; }
                if (L.expert_of[victim] >= 0) { L.slot_of[L.expert_of[victim]] = -1; }
                pool_free(L, victim);
                L.expert_of[victim] = e;
                L.slot_of[e] = victim;
                L.last_use[victim] = node_tick;
                n_prom++;
            }
        }
    }

    // Assign scratch slot index for every expert that will live in L.scratch:
    // - dual + ping_pong: compact indices in [bank_base, bank_base + scratch_half), reusing async-preloaded slots in place
    // - dual + !ping_pong: raw expert id e in [0, n_expert)
    // - non-dual (!out2) + compact scratch: compact indices 0..n_unique-1 (all hits + misses fit in scratch_slots)
    // - non-dual (!out2) + full scratch: raw expert id e in [0, n_expert)
    std::vector<int32_t> scratch_idx(L.n_expert, -1);
    std::vector<uint8_t> scr_preloaded(L.n_expert, 0);
    if (out2) {
        if (ping_pong) {
            std::vector<uint8_t> bank_used((size_t) s.scratch_half, 0);
            const bool have_async_bank = have_pf && L.pf_scratch_bank == cur_bank && !L.pf_scratch_e.empty();
            if (have_async_bank) {
                for (int32_t e : experts) {
                    if (L.slot_of[e] >= 0) { continue; } // direct-promoted -> goes to L.pool, not L.scratch
                    const auto it = std::find(L.pf_scratch_e.begin(), L.pf_scratch_e.end(), e);
                    if (it != L.pf_scratch_e.end()) {
                        const size_t p = size_t(it - L.pf_scratch_e.begin());
                        if (p < (size_t) s.scratch_half) {
                            scratch_idx[e] = bank_base + (int32_t) p;
                            bank_used[p] = 1;
                            scr_preloaded[e] = 1;
                        }
                    }
                }
            }
            int32_t next_free = 0;
            for (int32_t e : experts) {
                if (L.slot_of[e] >= 0 || scratch_idx[e] >= 0) { continue; }
                while (next_free < s.scratch_half && bank_used[(size_t) next_free]) { next_free++; }
                GGML_ASSERT(next_free < s.scratch_half);
                bank_used[(size_t) next_free] = 1;
                scratch_idx[e] = bank_base + next_free;
            }
        } else {
            for (int32_t e : experts) {
                if (L.slot_of[e] < 0) { scratch_idx[e] = e; }
            }
        }
        for (int64_t t = 0; t < n_tok; ++t) {
            const int32_t * row = (const int32_t *) ((const char *) a->data + t * a->nb[1]);
            for (int64_t j = 0; j < k; ++j) {
                const int32_t e = row[j], sl = L.slot_of[e];
                out[t * k + j] = sl;
                if (sl >= 0) {
                    out2[t * k + j] = -1;
                } else {
                    const int32_t si = scratch_idx[e];
                    GGML_ASSERT(si >= 0 && si < scr_cap);
                    out2[t * k + j] = s.dual_plant ? int32_t((si + 1) % scr_cap) : si;
                }
            }
        }
    } else {
        const bool compact_nondual = scr_cap < (int32_t) L.n_expert;
        int32_t next_idx = 0;
        for (int32_t e = 0; e < (int32_t) L.n_expert; ++e) {
            if (!need[e]) { continue; }
            scratch_idx[e] = compact_nondual ? next_idx++ : e;
        }
        GGML_ASSERT(!compact_nondual || next_idx <= scr_cap);
        for (int64_t t = 0; t < n_tok; ++t) {
            const int32_t * row = (const int32_t *) ((const char *) a->data + t * a->nb[1]);
            for (int64_t j = 0; j < k; ++j) {
                out[t * k + j] = scratch_idx[row[j]];
            }
        }
    }

    pool_stats one;
    // Partition misses by source (already preloaded in async scratch bank, early-read pf_buf, RAM tier, or NVMe)
    // and destination (L.pool[L.slot_of[e]] for direct-promoted misses, L.scratch[scratch_idx[e]] for unpromoted misses).
    std::vector<int32_t> nvme_pool_sl, nvme_pool_e;
    std::vector<int32_t> nvme_scr_idx, nvme_scr_e;
    struct staged_reg { ggml_tensor * dst; size_t so, dofs, n; };
    std::map<size_t, std::vector<staged_reg>> tier_up; // piece -> regions
    auto & T = s.tier;
    std::vector<std::pair<size_t, std::pair<bool, int32_t>>> pf_hits; // (pf index, (to_pool, dst_slot))
    size_t n_pf = 0;
    for (int32_t e : experts) {
        const bool to_pool = out2 != nullptr && L.slot_of[e] >= 0;
        const int32_t dst_slot = to_pool ? L.slot_of[e] : scratch_idx[e];
        GGML_ASSERT(dst_slot >= 0);
        if (!to_pool && scr_preloaded[e]) {
            // Rank 2B: already landed in L.scratch[dst_slot] via async transfer_queue upload during previous layer!
            for (int r = 0; r < T_N; ++r) { one.bytes += L.src[r]->nb[2]; }
            n_pf++;
            continue;
        }
        const auto it = have_pf ? std::find(L.pf_e.begin(), L.pf_e.end(), e) : L.pf_e.end();
        if (it != L.pf_e.end()) {
            pf_hits.push_back({ size_t(it - L.pf_e.begin()), { to_pool, dst_slot } });
            n_pf++;
            continue;
        }
        if (L.tier_of.empty() || L.tier_of[e] < 0) {
            if (to_pool) { nvme_pool_sl.push_back(dst_slot); nvme_pool_e.push_back(e); }
            else         { nvme_scr_idx.push_back(dst_slot); nvme_scr_e.push_back(e); }
            continue;
        }
        int32_t t = L.tier_of[e];
        T.tick[t] = ++T.clock;
        if (T.plant) { t = (t + 1) % (int32_t) T.owner.size(); }
        for (int r = 0; r < T_N; ++r) {
            const size_t nb2 = L.src[r]->nb[2];
            tier_up[size_t(t) / T.per_piece].push_back({ to_pool ? L.pool[r] : L.scratch[r], T.off(t, L, r), size_t(dst_slot) * nb2, nb2 });
        }
    }
    if (!nvme_pool_e.empty() && !copy_experts(L, L.pool, nvme_pool_sl, nvme_pool_e, &one)) { GGML_ABORT("[moe-pool] prompt direct-promote failed"); }
    if (!nvme_scr_e.empty() && !copy_experts(L, L.scratch, nvme_scr_idx, nvme_scr_e, &one)) { GGML_ABORT("[moe-pool] prompt staging failed"); }
    if (!pf_hits.empty()) {
        std::vector<ggml_tensor *> pf_d;
        std::vector<size_t> pf_so, pf_do, pf_n;
        pf_d.reserve(pf_hits.size() * T_N); pf_so.reserve(pf_hits.size() * T_N);
        pf_do.reserve(pf_hits.size() * T_N); pf_n.reserve(pf_hits.size() * T_N);
        for (int r = 0; r < T_N; ++r) {
            const size_t nb2 = L.src[r]->nb[2];
            for (const auto & h : pf_hits) {
                pf_d.push_back(h.second.first ? L.pool[r] : L.scratch[r]);
                pf_so.push_back(L.pf_off[h.first * T_N + r]);
                pf_do.push_back(size_t(h.second.second) * nb2);
                pf_n.push_back(nb2);
            }
        }
        const auto tu = clk::now();
        if (!s.upload_regions || !s.upload_regions(s.pf_buf, pf_d.data(), pf_so.data(), pf_do.data(), pf_n.data(), pf_d.size())) {
            for (size_t j = 0; j < pf_d.size(); ++j) { ggml_backend_tensor_set(pf_d[j], s.pf_buf + pf_so[j], pf_do[j], pf_n[j]); }
        }
        one.upload_s += secs(tu);
        for (size_t x : pf_n) { one.bytes += x; }
    }
    if (n_pf > 0) { s.pf.ah_served += n_pf; }
    if (have_pf) { L.pf_e.clear(); L.pf_scratch_e.clear(); L.pf_scratch_bank = -1; s.pf_layer = nullptr; } // consumed: a later node of L never reads this stage again
    for (auto & kv : tier_up) {
        std::vector<ggml_tensor *> dd;
        std::vector<size_t> so, dofs, n;
        for (auto & x : kv.second) {
            dd.push_back(x.dst); so.push_back(x.so); dofs.push_back(x.dofs); n.push_back(x.n);
        }
        const auto tu = clk::now();
        if (!s.upload_regions || !s.upload_regions(T.piece[kv.first], dd.data(), so.data(), dofs.data(), n.data(), dd.size())) {
            for (size_t j = 0; j < dd.size(); ++j) { ggml_backend_tensor_set(dd[j], T.piece[kv.first] + so[j], dofs[j], n[j]); }
        }
        one.upload_s += secs(tu);
        for (size_t x : n) { one.bytes += x; }
    }
    if (!out2 && !hit_e.empty()) {
        std::vector<int32_t> hit_dst(hit_e.size());
        for (size_t i = 0; i < hit_e.size(); ++i) { hit_dst[i] = scratch_idx[hit_e[i]]; }
        copy_d2d(L.pool, hit_sl, L.scratch, hit_dst, &one); // pool slot -> scratch[idx]; dual: hits read in place
    }
    if (!use_direct && s.promote && s.d2d && !experts.empty()) {
        // Legacy / non-dual promotion: promote the node's most-routed misses via scratch[idx] -> pool slot.
        const bool opt_wide = s.promote_opt && n_tok >= s.dual_min;
        std::vector<int32_t> cand;
        if (opt_wide) {
            cand.reserve(experts.size());
            for (int32_t e : experts) {
                if (need[e] >= 2) { cand.push_back(e); }
            }
        } else {
            cand = experts;
        }
        const size_t max_prom = opt_wide ? size_t(2) * size_t(s.n_used) : size_t(s.small_max) * size_t(s.n_used);
        const size_t cap = std::min<size_t>(max_prom, L.n_slots > (int32_t) hit_e.size() ? L.n_slots - hit_e.size() : 0);
        if (!cand.empty() && cap > 0) {
            std::stable_sort(cand.begin(), cand.end(), [&](int32_t x, int32_t y) { return need[x] > need[y]; });
            if (cand.size() > cap) { cand.resize(cap); }
            std::vector<int32_t> cand_src, slots;
            cand_src.reserve(cand.size());
            slots.reserve(cand.size());
            for (int32_t e : cand) {
                const int32_t victim = pool_victim(L, node_tick, false);
                if (victim < 0) { break; }
                if (L.expert_of[victim] >= 0) { L.slot_of[L.expert_of[victim]] = -1; }
                pool_free(L, victim);
                L.expert_of[victim] = e;
                L.slot_of[e] = victim;
                L.last_use[victim] = node_tick;
                cand_src.push_back(scratch_idx[e]);
                slots.push_back(victim);
            }
            copy_d2d(L.scratch, cand_src, L.pool, slots, &one);
            n_prom = slots.size();
        }
    }
    // v8z pa + hq145 Wave 4 Rank 2B: read the next pooled layer's non-resident experts while the GPU computes this one,
    // and (when dual + ping-pong scratch is active) async-upload them straight into N's scratch bank on transfer_queue.
    size_t n_issue = 0;
    if (s.pa_on && s.pa_buf && L.next) {
        auto & N = *L.next;
        std::vector<int32_t> want;
        for (int32_t e = 0; e < (int32_t) N.n_expert; ++e) {
            if (N.slot_of[e] < 0 && (N.tier_of.empty() || N.tier_of[e] < 0)) { want.push_back(e); }
        }
        if (!N.p_use.empty()) { std::stable_sort(want.begin(), want.end(), [&](int32_t x, int32_t y) { return N.p_use[x] > N.p_use[y]; }); }
        size_t per = 0;
        for (int r = 0; r < T_N; ++r) { per += N.src[r]->nb[2]; }
        size_t n_fit = 1;
        if (s.gp_n >= 2 && s.gp_tok > 0 && s.rate_p > 0 && per) {
            n_fit = std::max<size_t>(1, size_t(s.gp_tok * double(n_tok) * s.rate_p / double(per)));
        }
        if (want.size() > n_fit) { want.resize(n_fit); }
        const int next_bank = (ping_pong && s.async_scratch && (N.li & 1) != cur_bank) ? (N.li & 1) : -1;
        if (next_bank >= 0 && want.size() > (size_t) s.scratch_half) { want.resize((size_t) s.scratch_half); }
        n_issue = std::min(want.size(), per ? s.pa_cap / per : 0);
        if (ahead_issue(N, std::move(want), s.pa_buf, s.pa_cap, true, next_bank)) { s.gp_layer = &N; s.gp_t0 = clk::now(); }
    }
    one.op_s = secs(t0);
    s.pf.nodes++; s.pf.tokens += (uint64_t) n_tok; s.pf.misses += experts.size(); s.pf.hits += hit_e.size(); s.pf.bytes += one.bytes;
    s.pf.read_s += one.read_s; s.pf.upload_s += one.upload_s; s.pf.op_s += one.op_s; s.pf.d2d_s += one.d2d_s;
    if (s.stats_every > 0) {
        fprintf(stderr, "[moe-pool] prompt layer=%d tokens=%lld nvme_experts=%zu pool_experts=%zu promoted=%zu MB=%.0f read_ms=%.1f "
                "upload_ms=%.1f d2d_ms=%.1f op_ms=%.1f ahead_served=%zu ahead_next=%zu dual=%d\n", L.il, (long long) n_tok, experts.size(),
                hit_e.size(), n_prom, one.bytes / 1e6, 1e3 * one.read_s, 1e3 * one.upload_s, 1e3 * one.d2d_s, 1e3 * one.op_s,
                n_pf, n_issue, out2 ? 1 : 0);
    }
}

static void stage_op(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * ud) {
    (void) nth;
    if (ith != 0) { return; }
    stage_core((int32_t *) dst->data, nullptr, a, *(llama_moe_pool_layer *) ud);
}

// dst = [k, R + n_tok] I32: rows [0, n_tok) the pool pass's slot ids, rows [R, R + n_tok) the scratch pass's expert ids
static void stage_op_dual(ggml_tensor * dst, int ith, int nth, void * ud) {
    (void) nth;
    if (ith != 0) { return; }
    const ggml_tensor * a = dst->src[0];
    const int64_t R = dst->ne[1] - a->ne[1];
    stage_core((int32_t *) dst->data, (int32_t *) ((char *) dst->data + R * dst->nb[1]), a, *(llama_moe_pool_layer *) ud);
}

} // namespace

// Default VRAM reserve (MiB) kept outside the expert pool for compute + KV + verify buffers + driver headroom.
// Must stay 4096 MiB so -fa off (padded V cache + wider non-FA compute buffer) and DFlash2 never spill to host RAM.
// Netted by owner ctx_bytes (floor 1 GiB) and checked against measured pp compute need + 512 MiB slack in fit().
// Override via GGML_ARIFI_MOE_POOL_RESERVE_MIB.
static constexpr int k_default_reserve_mib = 4096;

// Size and allocate the pool from the device memory free NOW, then warm-fill it. First form: create the tensors and
// layers. Later forms (after a yield): same tensor and layer objects, slot counts re-sized in place, so graphs built
// earlier stay valid.
static bool cache_tensor_f32(const ggml_tensor * t, std::vector<float> & out) {
    if (!t || !t->buffer || !t->data || !ggml_is_contiguous(t)) { return false; }
    const int64_t ne = ggml_nelements(t);
    if (ne <= 0) { return false; }
    if (t->type == GGML_TYPE_F32) {
        out.resize((size_t) ne);
        ggml_backend_tensor_get(t, out.data(), 0, size_t(ne) * sizeof(float));
        return true;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    if (!traits || !traits->to_float) { return false; }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    out.resize((size_t) ne);
    traits->to_float(raw.data(), out.data(), ne);
    return true;
}

static void warm_fill();
static void pool_form() {
    auto & s = S();
    llama_model & model = *s.owner;
    s.forms++;
    s.stats_every = (64);
    s.d2d = (1) != 0;
    s.promote = (1) != 0;  // lane-308 pp2 (8872f2afa3) A/B switches stripped at merge, PL-LI-103
    s.n_used = (int) std::max<int64_t>(1, model.hparams.n_expert_used_max());
    const int64_t n_expert = model.hparams.n_expert;
    s.promote_opt = env_int("GGML_ARIFI_MOE_POOL_PROMOTE_OPT", 1) != 0;
    // CPU next-layer router lookahead (0 VRAM, 0 GPU ops, off critical path on ahead_worker) hides ~48-50% of decode
    // NVMe misses across ALL pooled MoE models (GLM-5.3 Maya-S-v2 +5.8%, GLM-5.3 GSQ-RCO 3.0-bit +16.6-22.4%,
    // DeepSeek-V4.1 +3.9-14.3%); automatically skips any layer that is 100% resident (missing == 0).
    s.cpu_ahead = env_int("GGML_ARIFI_MOE_POOL_CPU_AHEAD", 1) != 0;
    s.direct_promote = env_int("GGML_ARIFI_MOE_POOL_DIRECT_PROMOTE", 1) != 0;
    s.async_scratch = env_int("GGML_ARIFI_MOE_POOL_ASYNC_SCRATCH", 1) != 0;
    s.batch = (1) != 0;
    s.even = (1) != 0;
    s.slru = (1) != 0; // D461: fewer misses at 16 and 72 GB, ids exact; switch stripped (PL-LI-309)
    LLAMA_LOG_INFO("[moe-pool] victim policy SLRU, promote_opt=%d, cpu_ahead=%d, direct_promote=%d, async_scratch=%d\n",
            int(s.promote_opt), int(s.cpu_ahead), int(s.direct_promote), int(s.async_scratch));
    // D320 + hq145 Wave 5 + Dec 4 2026: decode lookahead ON for n_expert >= 320 at K = n_used (avoids K=12 DDR5 flood).
    s.ahead_auto = true;
    const int default_ahead = s.n_used;
    s.ahead = std::max(0, std::min<int>(std::min<int>(64, (int) n_expert), env_int("GGML_ARIFI_MOE_POOL_AHEAD_K", default_ahead)));
    const int default_min_missing = s.cpu_ahead ? 1 : 999;
    s.ahead_min_missing = std::max(0, env_int("GGML_ARIFI_MOE_POOL_AHEAD_MIN_MISSING", default_min_missing));
    s.ahead_plant = env_int("GGML_ARIFI_MOE_POOL_AHEAD_PLANT", 0);
    s.remap_plant = env_int("GGML_ARIFI_MOE_POOL_REMAP_PLANT", 0) == 1;
    if (s.remap_plant) { LLAMA_LOG_INFO("[moe-pool] REMAP_PLANT=1: test-only wrong slots, outputs are wrong by design\n"); }
    s.ah_pmin = env_f("GGML_ARIFI_MOE_POOL_AHEAD_PMIN", 0);
    s.nobounce = env_int("GGML_ARIFI_MOE_POOL_NOBOUNCE", 1) != 0;
    s.nb_plant = env_int("GGML_ARIFI_MOE_POOL_NOBOUNCE_PLANT", 0) != 0;
    LLAMA_LOG_INFO("[moe-pool] no-bounce expert reads %s%s\n", s.nobounce ? "on" : "off (GGML_ARIFI_MOE_POOL_NOBOUNCE=0)",
            s.nobounce && s.nb_plant ? " (PLANT: congruence broken, every read bounces)" : "");
    const char * ah_log = getenv("GGML_ARIFI_MOE_POOL_AHEAD_LOG");
    if (ah_log && *ah_log && !s.ah_log) {
        s.ah_log = fopen(ah_log, "w");
        if (!s.ah_log) { GGML_ABORT("[moe-pool] GGML_ARIFI_MOE_POOL_AHEAD_LOG: cannot write %s", ah_log); }
        fprintf(s.ah_log, "layer\ttick\tn_tok\trank\texpert\tstate\tmiss\tscore\tkth\tnext\n");
    }
    s.count2 = env_int("GGML_ARIFI_MOE_POOL_COUNT2", 0) != 0;
    if (s.count2 && s.ah_log) { GGML_ABORT("[moe-pool] GGML_ARIFI_MOE_POOL_COUNT2 and AHEAD_LOG both take the remap op's third input"); }
    if (s.count2) { LLAMA_LOG_INFO("[moe-pool] count2 on: PF-17 grouping + lead s = 2 counts (count only)\n"); }
    if (s.ah_pmin > 0 || s.ah_log) {
        LLAMA_LOG_INFO("[moe-pool] early-read precision gate pmin=%.2f (seed %u), log %s\n", s.ah_pmin, AH_SEED, s.ah_log ? ah_log : "off");
    }

    struct cand { int il; ggml_tensor * t[T_N]; size_t expert_bytes; };
    std::vector<cand> cands;
    for (int il = 0; il < (int) model.layers.size(); ++il) {
        const auto & l = model.layers[il];
        ggml_tensor * t[T_N] = { l.ffn_up_exps, l.ffn_gate_exps, l.ffn_down_exps };
        bool ok = true;
        size_t eb = 0;
        for (auto * x : t) {
            ok = ok && x && x->ne[2] == n_expert && ggml_moe_disk_contains(x->data);
            if (ok) { eb += x->nb[2]; }
        }
        if (ok) { cands.push_back({ il, { t[0], t[1], t[2] }, eb }); }
    }
    if (cands.empty()) { LLAMA_LOG_WARN("[moe-pool] no NVMe-registered expert layers; pool off\n"); s.off = true; return; }

    ggml_backend_dev_t dev = model.dev_layer(cands[0].il);
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        s.copy_regions = reg ? (pool_state::copy_regions_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_copy_regions") : nullptr;
        s.upload_regions = reg ? (pool_state::upload_regions_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_upload_regions") : nullptr;
        s.upload_regions_async = reg ? (pool_state::upload_regions_async_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_upload_regions_async") : nullptr;
        s.upload_wait = reg ? (pool_state::upload_wait_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_upload_wait") : nullptr;
        if (s.forms == 1) { // default code (HQ124 2026-11-02); the GGML_ARIFI_MOE_POOL_DUAL off switch was deleted (lane-310 D489)
            // the Vulkan MUL_MAT_ID mat-vec path runs ids <= 16 (verify width max) per token and would read an
            // out-of-range id; only wider nodes take the dual path (same bound as the backend's own width test)
            s.dual = s.copy_regions != nullptr;
            s.dual_plant = env_int("GGML_ARIFI_MOE_POOL_DUAL_PLANT", 0) == 1;
            s.dual_min = 16 + 1;
            LLAMA_LOG_INFO("[moe-pool] prompt dual source (default): %s, nodes of %d+ tokens%s\n",
                    s.dual ? "on" : "not offered by the backend (Vulkan only)", s.dual_min,
                    s.dual_plant ? " DUAL_PLANT=1 (test only, misses read the wrong expert)" : "");
        }
    }
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    const double cap_gb = env_f("GGML_ARIFI_MOE_POOL_DEVICE_GB", 0.0);  // total device use cap (Maya: STRATA_GLM_VRAM_GB)
    const bool reserve_set = getenv("GGML_ARIFI_MOE_POOL_RESERVE_MIB") && *getenv("GGML_ARIFI_MOE_POOL_RESERVE_MIB");
    size_t reserve = size_t(env_int("GGML_ARIFI_MOE_POOL_RESERVE_MIB", k_default_reserve_mib)) << 20; // compute + KV + scratch
    if (!reserve_set && s.ctx_bytes > 0) {
        // The pool forms after the owner's KV is on the device, so `free` already excludes it; keep only the rest of
        // the reserve (compute), floor 2 GiB on >= 32 GiB hosts (1 GiB on small budgets) so long-context + drafter
        // decode retains WDDM/runtime headroom. Lane-308 D95: the full reserve cost 0.65 GiB of pool, +2.8 ms/token.
        const size_t min_floor = free >= (size_t(32) << 30) ? (size_t(2) << 30) : (size_t(1) << 30);
        reserve = std::max<size_t>(min_floor, reserve > s.ctx_bytes ? reserve - s.ctx_bytes : 0);
    }
    size_t avail = free;
    if (cap_gb > 0) {
        const size_t cap = size_t(cap_gb * (1ull << 30));
        // cap = this model's own device use (Maya's STRATA_GLM_VRAM_GB). Not total - free: on a UMA iGPU Vulkan sums
        // the host heap into total, so Windows' own memory was billed to the cap (48 GiB cap -> pool 30.4 GiB, D35).
        const auto mb = model.memory_breakdown();
        const auto it_used = mb.find(buft);
        const size_t used = it_used != mb.end() ? it_used->second : 0;
        avail = std::min(avail, cap > used ? cap - used : 0);
    }
    // prompt scratch: one shared raw backing buffer per role (aliased across quant types on mixed-quant models so
    // GSQ-RCO 3.0-bit / IQ2_XXS don't waste 6+ GiB on duplicate per-type scratch buffers); with async_scratch=1 +
    // dual=1, compact ping-pong sizing allocates 2 * half_slots (<= n_expert) with disjoint even/odd byte halves
    // and shifts freed VRAM straight into resident pool slots.
    s.small_max = (8);
    const bool prompt_scratch = (1) != 0;
    if (s.forms == 1) {
        s.scratch_alias = env_int("GGML_ARIFI_MOE_POOL_SCRATCH_ALIAS", 1) != 0;
    }
    const size_t scratch_align = std::max<size_t>(256, ggml_backend_buft_get_alignment(buft));
    size_t distinct_type_roles = 0;
    size_t sum_unit_bytes = 0;
    size_t max_nb2[T_N] = {};
    {
        std::set<std::string> uniq_keys;
        for (auto & c : cands) {
            for (int t = 0; t < T_N; ++t) {
                max_nb2[t] = std::max(max_nb2[t], c.t[t]->nb[2]);
                const std::string k = std::to_string(t) + ":" + std::to_string(c.t[t]->type) + ":" +
                                      std::to_string(c.t[t]->ne[0]) + ":" + std::to_string(c.t[t]->ne[1]);
                if (uniq_keys.insert(k).second) { sum_unit_bytes += c.t[t]->nb[2]; }
            }
        }
        distinct_type_roles = uniq_keys.size();
    }
    if (s.forms == 1) {
        for (int t = 0; t < T_N; ++t) { s.scratch_max_nb2[t] = max_nb2[t]; }
        s.scratch_aliased = prompt_scratch && s.scratch_alias && distinct_type_roles > T_N;
    }
    const bool use_scratch_alias = s.scratch_aliased;
    std::map<std::string, ggml_tensor *> scratch_by_key;
    auto scratch_key = [&](size_t ci, int t, const ggml_tensor * x) {
        const std::string base = std::to_string(t) + ":" + std::to_string(x->type) + ":" +
                                 std::to_string(x->ne[0]) + ":" + std::to_string(x->ne[1]);
        return use_scratch_alias ? (std::to_string(ci & 1) + ":" + base) : base;
    };
    size_t scratch_unit_bytes = 0;
    if (prompt_scratch) {
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            for (int t = 0; t < T_N; ++t) {
                scratch_by_key.emplace(scratch_key(ci, t, cands[ci].t[t]), nullptr);
            }
        }
        if (use_scratch_alias) {
            for (int t = 0; t < T_N; ++t) { scratch_unit_bytes += s.scratch_max_nb2[t]; }
        } else {
            scratch_unit_bytes = sum_unit_bytes;
        }
    }
    auto scratch_raw_bytes_for = [&](int t, int64_t slots, int32_t half) -> size_t {
        if (!prompt_scratch || slots <= 0) { return 0; }
        const size_t base = size_t(slots) * s.scratch_max_nb2[t] + (half > 0 ? scratch_align : 0);
        return (base + scratch_align - 1) & ~(scratch_align - 1);
    };
    auto scratch_total_bytes_for = [&](int64_t slots, int32_t half) -> size_t {
        if (!prompt_scratch || slots <= 0) { return 0; }
        if (!use_scratch_alias) { return size_t(slots) * scratch_unit_bytes; }
        size_t tot = 0;
        for (int t = 0; t < T_N; ++t) { tot += scratch_raw_bytes_for(t, slots, half); }
        return tot;
    };
    int64_t cur_scratch_slots = prompt_scratch ? n_expert : 0;
    int32_t cur_scratch_half = 0;
    size_t scratch_bytes = scratch_total_bytes_for(cur_scratch_slots, cur_scratch_half);
    auto budget_for = [&](size_t r) {
        const size_t a = avail > r ? avail - r : 0;
        return a > scratch_bytes ? a - scratch_bytes : 0;
    };
    size_t budget0 = budget_for(reserve);
    // Small/medium device budgets (< 16 GiB avail): smoothly scale the default 4 GiB reserve (sized for a 72 GiB
    // pool) with available headroom so pool budget is strictly monotonic in `avail` (d(budget)/d(avail) >= 0.75,
    // floor 1 GiB, unchanged above 16 GiB avail). Fixes the CAP=6 vs CAP=8 cliff where CAP=6 dropped reserve to
    // 1 GiB (~41 slots) while CAP=8 kept the full 4 GiB reserve (~25-31 slots). Explicit GGML_ARIFI_MOE_POOL_RESERVE_MIB
    // is never overridden, and s.min_reserve (D420 runtime compute fit) still applies below.
    if (!reserve_set) {
        const size_t scaled_reserve = std::min(reserve, std::max<size_t>(size_t(1) << 30, avail / 4));
        if (scaled_reserve < reserve) {
            reserve = scaled_reserve;
            budget0 = budget_for(reserve);
            LLAMA_LOG_WARN("[moe-pool] small budget: reserve scaled to %.2f GiB (avail %.2f GiB)\n",
                    reserve / 1073741824.0, avail / 1073741824.0);
        }
    }
    if (s.min_reserve > reserve) { // D420: a later context's measured compute need (fit), kept for every later form
        reserve = s.min_reserve;
        budget0 = budget_for(reserve);
    }

    // slots: floor min(64, n_expert) per layer when affordable, then the global (layer, expert) profile ranking
    // GGML_ARIFI_MOE_POOL_PROFILE=<file> overrides the built-in profile; =none turns it off
    const char * prof_env = getenv("GGML_ARIFI_MOE_POOL_PROFILE");
    const bool prof_none = prof_env && strcmp(prof_env, "none") == 0;
    auto prof = prof_none ? std::map<int, std::vector<uint64_t>>() : read_profile(prof_env, n_expert);
    const char * prof_builtin_label = (!prof_none && (!prof_env || !*prof_env)) ? builtin_profile(model, n_expert, prof) : nullptr;
    const bool prof_builtin = prof_builtin_label != nullptr;
    bool sized_ranked = false; // the last size_slots() ranked by profile (the 64-slot floor fit)
    std::vector<int32_t> nslots(cands.size(), 0);
    size_t spent = 0;
    const int32_t floor_slots = (int32_t) std::min<int64_t>(64, n_expert);
    auto size_slots = [&](size_t budget) {
        std::fill(nslots.begin(), nslots.end(), 0);
        size_t floor_bytes = 0;
        for (auto & c : cands) { floor_bytes += floor_slots * c.expert_bytes; }
        sized_ranked = floor_bytes <= budget;
        if (floor_bytes > budget) {
            size_t per_layer_bytes = 0;
            for (auto & c : cands) { per_layer_bytes += c.expert_bytes; }
            const int32_t even = (int32_t) std::min<size_t>(n_expert, budget / std::max<size_t>(1, per_layer_bytes));
            std::fill(nslots.begin(), nslots.end(), even);
            spent = even * per_layer_bytes;
            return;
        }
        std::fill(nslots.begin(), nslots.end(), floor_slots);
        spent = floor_bytes;
        struct rk { uint64_t c; size_t ci; };
        std::vector<rk> ranked;
        if (prof.empty() && s.even) {
            // no profile = every (layer, expert) ties: round-robin across layers, so the budget splits evenly instead of
            // filling the first layers whole (D195: layers 3-11 at 288 of 288 slots, 12+ at 64, misses 70-90%)
            for (int64_t r = floor_slots; r < n_expert; ++r) { for (size_t ci = 0; ci < cands.size(); ++ci) { ranked.push_back({ 1, ci }); } }
        }
        for (size_t ci = 0; ci < cands.size() && !(prof.empty() && s.even); ++ci) {
            auto it = prof.find(cands[ci].il);
            std::vector<uint64_t> v = it != prof.end() ? it->second : std::vector<uint64_t>(n_expert, 1);
            std::sort(v.begin(), v.end(), std::greater<uint64_t>());
            for (int64_t r = floor_slots; r < n_expert; ++r) { ranked.push_back({ v[r], ci }); }
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const rk & x, const rk & y) { return x.c > y.c; });
        for (auto & r : ranked) {
            if (spent + cands[r.ci].expert_bytes > budget) { continue; }
            nslots[r.ci]++;
            spent += cands[r.ci].expert_bytes;
        }
    };
    // hq145 Wave 4 Rank 2B: compute compact ping-pong scratch layout (2 * half_slots <= n_expert) from nslots and
    // reclaim any saved scratch VRAM directly into resident pool slots.
    auto compute_scratch_layout = [&](const std::vector<int32_t> & ns, int64_t & out_slots, int32_t & out_half) {
        if (!prompt_scratch) { out_slots = 0; out_half = 0; return; }
        out_slots = n_expert;
        out_half = 0;
        if (!s.async_scratch || !s.dual) { return; }
        int64_t max_missing = 0;
        for (size_t ci = 0; ci < ns.size(); ++ci) {
            max_missing = std::max<int64_t>(max_missing, n_expert - ns[ci]);
        }
        int64_t half = std::max<int64_t>(1, max_missing);
        half = (half + 15) & ~int64_t(15);
        // Non-dual small prompt nodes (small_max < n_tok < dual_min) stage hits+misses together in L.scratch
        const int64_t min_nondual = std::min<int64_t>(n_expert, int64_t(s.dual_min - 1) * int64_t(s.n_used));
        if (2 * half < min_nondual) {
            half = ((min_nondual + 1) / 2 + 15) & ~int64_t(15);
        }
        if (2 * half <= n_expert) {
            out_half = (int32_t) half;
            out_slots = 2 * half;
        }
    };
    auto apply_compact_scratch = [&](size_t base_pool_budget) {
        int64_t cs = prompt_scratch ? n_expert : 0;
        int32_t ch = 0;
        compute_scratch_layout(nslots, cs, ch);
        cur_scratch_slots = cs;
        cur_scratch_half = ch;
        scratch_bytes = scratch_total_bytes_for(cur_scratch_slots, cur_scratch_half);
        if (prompt_scratch && cs < n_expert) {
            const size_t full_bytes = scratch_total_bytes_for(n_expert, 0);
            const size_t freed = full_bytes > scratch_bytes ? full_bytes - scratch_bytes : 0;
            size_slots(base_pool_budget + freed);
            int64_t actual_max_missing = 0;
            for (size_t ci = 0; ci < nslots.size(); ++ci) {
                actual_max_missing = std::max<int64_t>(actual_max_missing, n_expert - nslots[ci]);
            }
            if (actual_max_missing > ch) {
                // Guard against pathological mixed-quant non-monotonicity: fall back cleanly to full scratch
                cur_scratch_slots = n_expert;
                cur_scratch_half = 0;
                scratch_bytes = scratch_total_bytes_for(cur_scratch_slots, cur_scratch_half);
                size_slots(base_pool_budget);
            }
        }
    };
    // tensors + one device allocation for the current nslots; nullptr (and nothing kept) when the device refuses it
    auto build = [&]() -> ggml_backend_buffer_t {
        if (s.layers.empty()) {
            const size_t raw_cnt = use_scratch_alias ? T_N : 0;
            ggml_init_params ip = { ggml_tensor_overhead() * (cands.size() * T_N + scratch_by_key.size() + raw_cnt + 2), nullptr, true };
            s.ctx = ggml_init(ip);
            if (use_scratch_alias) {
                for (int t = 0; t < T_N; ++t) {
                    const size_t rb = std::max<size_t>(scratch_align, scratch_raw_bytes_for(t, std::max<int64_t>(1, cur_scratch_slots), cur_scratch_half));
                    s.scratch_raw[t] = ggml_new_tensor_1d(s.ctx, GGML_TYPE_I8, (int64_t) rb);
                    ggml_format_name(s.scratch_raw[t], "pool.scratch.raw.%d", t);
                }
            }
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                auto & c = cands[ci];
                for (int t = 0; prompt_scratch && t < T_N; ++t) {
                    ggml_tensor *& sc = scratch_by_key[scratch_key(ci, t, c.t[t])];
                    if (!sc) {
                        sc = ggml_new_tensor_3d(s.ctx, c.t[t]->type, c.t[t]->ne[0], c.t[t]->ne[1], std::max<int64_t>(1, cur_scratch_slots));
                        if (use_scratch_alias) {
                            sc->view_src = s.scratch_raw[t];
                            sc->view_offs = 0;
                            ggml_format_name(sc, "pool.scratch.p%d.%d.%s", (int)(ci & 1), t, ggml_type_name(c.t[t]->type));
                        } else {
                            ggml_format_name(sc, "pool.scratch.%d.%s", t, ggml_type_name(c.t[t]->type));
                        }
                    }
                }
            }
            for (size_t ci = 0; ci < cands.size(); ++ci) {
                auto L = std::make_unique<llama_moe_pool_layer>();
                L->il = cands[ci].il;
                L->n_expert = n_expert;
                for (int t = 0; t < T_N; ++t) {
                    ggml_tensor * src = cands[ci].t[t];
                    L->src[t] = src;
                    L->pool[t] = ggml_new_tensor_3d(s.ctx, src->type, src->ne[0], src->ne[1], 1);
                    ggml_format_name(L->pool[t], "pool.%s", src->name);
                    L->scratch[t] = prompt_scratch ? scratch_by_key[scratch_key(ci, t, src)] : nullptr;
                }
                L->first = ci == 0;
                s.layers.push_back(std::move(L));
            }
        }
        GGML_ASSERT(s.layers.size() == cands.size());
        if (use_scratch_alias) {
            for (int t = 0; t < T_N; ++t) {
                const size_t rb = std::max<size_t>(scratch_align, scratch_raw_bytes_for(t, std::max<int64_t>(1, cur_scratch_slots), cur_scratch_half));
                s.scratch_raw[t]->ne[0] = (int64_t) rb;
                s.scratch_raw[t]->nb[1] = rb;
                s.scratch_raw[t]->nb[2] = rb;
                s.scratch_raw[t]->nb[3] = rb;
            }
        }
        // slot counts set in place: the tensor objects stay the same across forms (graphs hold their pointers)
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            auto & L = *s.layers[ci];
            L.n_slots = nslots[ci];
            for (int t = 0; t < T_N; ++t) {
                L.pool[t]->ne[2] = std::max<int32_t>(1, L.n_slots);
                L.pool[t]->nb[3] = L.pool[t]->nb[2] * L.pool[t]->ne[2];
                if (prompt_scratch && L.scratch[t]) {
                    L.scratch[t]->ne[2] = std::max<int64_t>(1, cur_scratch_slots);
                    L.scratch[t]->nb[3] = L.scratch[t]->nb[2] * L.scratch[t]->ne[2];
                    if (use_scratch_alias && L.scratch[t]->view_src) {
                        if ((ci & 1) == 1 && cur_scratch_half > 0) {
                            const size_t nb2 = L.scratch[t]->nb[2];
                            const size_t diff = s.scratch_max_nb2[t] > nb2 ? s.scratch_max_nb2[t] - nb2 : 0;
                            const size_t raw_off = size_t(cur_scratch_half) * diff;
                            L.scratch[t]->view_offs = (raw_off + scratch_align - 1) & ~(scratch_align - 1);
                            GGML_ASSERT(L.scratch[t]->view_offs + L.scratch[t]->nb[3] <= (size_t) s.scratch_raw[t]->ne[0]);
                        } else {
                            L.scratch[t]->view_offs = 0;
                        }
                    }
                }
            }
            L.slot_of.assign(n_expert, -1);
            L.expert_of.assign(L.n_slots, -1);
            L.last_use.assign(L.n_slots, 0);
            L.prot.assign(s.slru ? L.n_slots : 0, 0);
            L.n_prot = 0;
            L.tick = 0;
            L.pf_e.clear();
            L.pf_scratch_e.clear();
            L.pf_scratch_bank = -1;
        }
        for (ggml_tensor * t = ggml_get_first_tensor(s.ctx); t; t = ggml_get_next_tensor(s.ctx, t)) {
            t->buffer = nullptr;
            t->data = nullptr;
        }
        return ggml_backend_alloc_ctx_tensors_from_buft(s.ctx, buft);
    };
#ifdef _WIN32
    size_t host_free_before = 0, host_total_sys = 0;
    ggml_backend_dev_t cpu_dev_guard = (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU)
        ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)
        : nullptr;
    if (cpu_dev_guard) {
        ggml_backend_dev_memory(cpu_dev_guard, &host_free_before, &host_total_sys);
    }
#endif
    size_slots(budget0);
    apply_compact_scratch(budget0);
    ggml_backend_buffer_t buf = build();
    if (!buf) {
        // The device reported more free memory than it will allocate (Vulkan on an integrated GPU sums every heap,
        // host heap included). Probe against full scratch so `fit` matches the exact reserve accounting, then reclaim
        // any compact ping-pong scratch savings directly into resident pool slots.
        cur_scratch_slots = prompt_scratch ? n_expert : 0;
        cur_scratch_half = 0;
        scratch_bytes = scratch_total_bytes_for(cur_scratch_slots, cur_scratch_half);
        size_slots(budget0);
        size_t want = spent;
        size_t refused = spent; // the smallest size the device refused so far
        for (int i = 0; i < 60 && !buf && want > 0; ++i) {
            refused = want;
            want = want / 100 * 95;
            size_slots(want);
            buf = build();
        }
        if (buf) {
            // lane-308 D249: the 5 % steps left up to 3 GiB of pool unused (race9s u1-D: 62.93 refused, 59.77 fit; the
            // re-form 58.2 -> 55.26). Bisect between the last refusal and the fit down to 256 MiB, then keep the reserve
            // out of what fit. Each probe is one allocation attempt, no fill.
            size_t fit = spent;
            for (int i = 0; i < 8 && refused > fit + (size_t(256) << 20); ++i) {
                const size_t mid = fit + (refused - fit) / 2;
                ggml_backend_buffer_free(buf);
                buf = nullptr;
                size_slots(mid);
                buf = build();
                if (buf) { fit = spent; } else { refused = mid; }
            }
            if (buf) { ggml_backend_buffer_free(buf); }
            const size_t pool_after_reserve = fit > reserve ? fit - reserve : 0;
            size_slots(pool_after_reserve);
            apply_compact_scratch(pool_after_reserve);
            buf = build();
            if (!buf && cur_scratch_slots < n_expert) {
                cur_scratch_slots = prompt_scratch ? n_expert : 0;
                cur_scratch_half = 0;
                scratch_bytes = scratch_total_bytes_for(cur_scratch_slots, cur_scratch_half);
                size_slots(pool_after_reserve);
                buf = build();
            }
            LLAMA_LOG_WARN("[moe-pool] device refused %.2f GiB; %.2f GiB fit (bisected under %.2f); pool resized to %.2f GiB (reserve %.2f GiB kept)\n",
                    budget0 / 1073741824.0, fit / 1073741824.0, refused / 1073741824.0, spent / 1073741824.0, reserve / 1073741824.0);
        }
    }
#ifdef _WIN32
    // Windows UMA WDDM host-RAM spill guard (zero device-ID gating):
    // On integrated GPUs where Vulkan sums Device-Local carved VRAM + WDDM Shared Host RAM into `free`,
    // allocating the pool past carved VRAM spills into Windows host RAM (WorkingSet64) and drains
    // Available MBytes down to OOM / RAM-guard breach during 64K-1M runs. Keep a healthy host-RAM floor
    // (default min(8.5 GiB, 40% of physical host RAM), plus 1.25 GiB staging margin on first form;
    // override via GGML_ARIFI_MOE_POOL_HOST_RESERVE_MIB, =0 disables).
    if (buf && cpu_dev_guard && host_free_before > 0 && host_total_sys > 0) {
        const char * hr_env = getenv("GGML_ARIFI_MOE_POOL_HOST_RESERVE_MIB");
        // Universal host-RAM reserve formula across 16-128 GiB Windows UMA hosts:
        // clamp(12.5% of host RAM, 2.5 GiB, 3.0 GiB) + 1.5 GiB post-form staging/checkpoint margin on first form (+ 256 MiB trim pad).
        // Accounts for stage (~196 MiB) + early (~115 MiB) + prompt_ahead (~480 MiB) + router (~185 MiB) + context checkpoints (~200 MiB)
        // so 300B+ NVMe MoEs (Hydra-1-Flash 321B / GLM-5.3 / DeepSeek-1017) never graze the host RAM floor across 2K-256K.
        const size_t default_floor = std::clamp<size_t>(host_total_sys / 8, size_t(2560) << 20, size_t(3072) << 20);
        const size_t stage_margin  = (!s.pin || (prompt_scratch && !s.pa_buf)) ? (size_t(1536) << 20) : 0;
        // When llama_moe_pool_fit() re-forms the pool before sched_reserve() allocates a large (>1.5 GiB)
        // long-context compute buffer (256K-1M), include that upcoming allocation in the WDDM host-RAM floor
        // so sched_reserve() spilling past carved UMA VRAM cannot drain host Available MBytes to OOM.
        const size_t compute_margin = (s.defer_fill && s.min_reserve > (size_t(1536) << 20))
            ? (s.min_reserve - (size_t(512) << 20))
            : 0;
        const size_t want_floor    = hr_env
            ? (size_t) std::max(0, atoi(hr_env)) << 20
            : std::min<size_t>(host_free_before > (size_t(512) << 20) ? host_free_before - (size_t(512) << 20) : host_free_before,
                               default_floor + stage_margin + compute_margin);
        if (want_floor > 0) {
            for (int iter = 0; iter < 3 && buf; ++iter) {
                size_t host_free_after = 0, host_total_tmp = 0;
                ggml_backend_dev_memory(cpu_dev_guard, &host_free_after, &host_total_tmp);
                // Only trim when s.buf actually spilled into Windows host RAM (host_free dropped > 256 MiB)
                if (host_free_after + (size_t(192) << 20) >= want_floor || host_free_before <= host_free_after + (size_t(256) << 20)) {
                    break;
                }
                const size_t deficit = want_floor - host_free_after;
                const size_t pad     = size_t(256) << 20;
                const size_t prev_spent = spent;
                const size_t prev_total = spent + scratch_bytes;
                if (prev_total <= deficit + pad) {
                    break;
                }
                const size_t target_total   = prev_total - deficit - pad;
                const size_t full_scratch   = scratch_total_bytes_for(prompt_scratch ? n_expert : 0, 0);
                const size_t trimmed_budget = target_total > full_scratch ? target_total - full_scratch : 0;
                ggml_backend_buffer_free(buf);
                buf = nullptr;
                cur_scratch_slots = prompt_scratch ? n_expert : 0;
                cur_scratch_half  = 0;
                scratch_bytes = full_scratch;
                size_slots(trimmed_budget);
                apply_compact_scratch(trimmed_budget);
                buf = build();
                if (!buf && cur_scratch_slots < n_expert) {
                    cur_scratch_slots = prompt_scratch ? n_expert : 0;
                    cur_scratch_half  = 0;
                    scratch_bytes = scratch_total_bytes_for(cur_scratch_slots, cur_scratch_half);
                    size_slots(trimmed_budget);
                    buf = build();
                }
                size_t host_free_now = 0;
                ggml_backend_dev_memory(cpu_dev_guard, &host_free_now, &host_total_tmp);
                LLAMA_LOG_WARN("[moe-pool] WDDM host-RAM spill guard (iter %d): host free %.2f -> %.2f GiB (< %.2f GiB floor); "
                        "trimmed pool %.2f -> %.2f GiB (host free now %.2f GiB)\n",
                        iter + 1, host_free_before / 1073741824.0, host_free_after / 1073741824.0,
                        want_floor / 1073741824.0, prev_spent / 1073741824.0, spent / 1073741824.0,
                        host_free_now / 1073741824.0);
            }
        }
    }
#endif
    if (!buf) { GGML_ABORT("[moe-pool] device allocation of %.2f GiB failed", spent / 1073741824.0); }
    s.scratch_slots = cur_scratch_slots;
    s.scratch_half = cur_scratch_half;
    if (s.scratch_half > 0) {
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            GGML_ASSERT(n_expert - nslots[ci] <= s.scratch_half);
        }
    }
    // lane-308 S1 (HQ140 overlap 4): the device fit reads free memory that the placement order decides; name what the slots got
    LLAMA_LOG_INFO("[moe-pool] slot buffer: type=%s host=%d size=%.2f GiB\n", ggml_backend_buft_name(ggml_backend_buffer_get_type(buf)),
            (int) ggml_backend_buffer_is_host(buf), ggml_backend_buffer_get_size(buf) / 1073741824.0);
    // ponytail: the built-in profile's win (mpab) was measured with ranked sizing only; below the floor it stays off
    // until lane-308's budget cell (16/32/48 GiB caps) reads
    if (prof_builtin && !sized_ranked) { prof.clear(); }
    s.reserve_kept = reserve;
    s.avail_last   = avail;
    int32_t min_slots = INT32_MAX, max_slots = 0;
    for (auto n : nslots) { min_slots = std::min(min_slots, n); max_slots = std::max(max_slots, n); }
    LLAMA_LOG_INFO("[moe-pool] device %s free=%.2f GiB total=%.2f GiB cap=%.1f GiB reserve=%.2f GiB -> pool %.2f GiB, "
            "%zu layers, slots/layer %d..%d of %lld, profile=%s, prompt scratch %.2f GiB (%lld slots%s%s, batches > %d tokens)\n",
            ggml_backend_dev_name(dev), free / 1073741824.0,
            total / 1073741824.0, cap_gb, reserve / 1073741824.0, spent / 1073741824.0, cands.size(), min_slots, max_slots,
            (long long) n_expert, prof.empty() ? "none" : prof_builtin_label ? prof_builtin_label : "yes",
            scratch_bytes / 1073741824.0, (long long) s.scratch_slots,
            s.scratch_half > 0 ? ", 2-bank ping-pong" : "",
            use_scratch_alias ? ", shared-type" : "", s.small_max);
    const int64_t n_used = std::max<int64_t>(1, model.hparams.n_expert_used_max());
    if (min_slots < n_used) {
        if (s.forms > 1) {
            // graphs already route through the pool; memory taken since the first form leaves too little
            GGML_ABORT("[moe-pool] re-form: %d slots on a layer, one token routes %lld experts (device memory taken by a "
                       "later model or context)", min_slots, (long long) n_used);
        }
        LLAMA_LOG_ERROR("[moe-pool] budget gives %d slots on a layer; one token routes %lld experts. pool off\n",
                min_slots, (long long) n_used);
        ggml_backend_buffer_free(buf);
        for (ggml_tensor * t = ggml_get_first_tensor(s.ctx); t; t = ggml_get_next_tensor(s.ctx, t)) { t->buffer = nullptr; t->data = nullptr; }
        s.by_up.clear();
        s.off = true;
        return;
    }
    if (min_slots < n_expert && min_slots < s.small_max * n_used) {
        // small budgets: pool nodes shrink so their routed experts always fit; wider nodes take the scratch path
        s.small_max = (int) (min_slots / n_used);
        LLAMA_LOG_WARN("[moe-pool] %d slots on the smallest layer: pool nodes capped at %d tokens\n", min_slots, s.small_max);
        if (!prompt_scratch) { LLAMA_LOG_WARN("[moe-pool] prompt scratch off: keep -ub <= %d\n", s.small_max); }
    }
    s.buf = buf;
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    size_t free_before_stage = 0, total_stage_tmp = 0;
    ggml_backend_dev_memory(dev, &free_before_stage, &total_stage_tmp);
    if (!s.pin) {
        // NVMe misses stage in the device's host (pinned) buffer when it has one (lane-308 pin cells: upload 20.8 ->
        // 13.3 ms/token, ids exact); one copy step = <= 64 experts of one tensor. Host RAM, not the device pool.
        size_t nb2_max = 0;
        for (auto & c : cands) { for (auto * x : c.t) { nb2_max = std::max(nb2_max, x->nb[2]); } }
        ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
        ggml_backend_buffer_t pb = hb ? ggml_backend_buft_alloc_buffer(hb, 64 * nb2_max) : nullptr;
        if (pb) {
            s.bufs.push_back(pb);
            s.pin = (uint8_t *) ggml_backend_buffer_get_base(pb);
            s.pin_cap = 64 * nb2_max;
        }
        LLAMA_LOG_INFO("[moe-pool] stage %.1f MiB: %s\n", 64 * nb2_max / 1048576.0, pb ? ggml_backend_buft_name(hb) : "pageable");
    }
    if (s.ahead > 0 && !s.ahead_buf) {
        // D293: early-read stage, pinned (host RAM), 2K experts of the largest layer (a drafted node's union fits)
        size_t per = 0;
        for (auto & c : cands) { per = std::max(per, c.expert_bytes); }
        ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
        const size_t cap = 2 * size_t(s.ahead) * per;
        ggml_backend_buffer_t pb = hb ? ggml_backend_buft_alloc_buffer(hb, cap) : nullptr;
        if (pb) {
            s.bufs.push_back(pb);
            s.ahead_buf = (uint8_t *) ggml_backend_buffer_get_base(pb);
            s.pf_cap = cap;
        }
        LLAMA_LOG_INFO("[moe-pool] lookahead %s K=%d min_missing=%d early stage %.1f MiB%s%s\n",
                s.ahead_auto ? "auto (engine default: n_expert_used, window budget)" : "forced (GGML_ARIFI_MOE_POOL_AHEAD, no budget)",
                s.ahead, s.ahead_min_missing, cap / 1048576.0,
                pb ? "" : " NOT allocated: lookahead reads nothing", s.ahead_plant ? " AHEAD_PLANT=1 (test-only)" : "");
    }
    // v8z pa, engine default (lane-308 D400 after the timed paab win): prompt-ahead stage, pinned host RAM, sized to the
    // largest count of non-resident experts on any layer, cut to 1 GiB and to 1/8 of the host RAM free at load (a small-RAM
    // box keeps its headroom; a smaller stage only shortens the overlap). The A/B off switch was deleted (lane-310 D489).
    s.pa_on = prompt_scratch;
    if (s.pa_on && !s.pa_buf) {
        size_t cap = 0;
        for (auto & M : s.layers) {
            size_t per = 0;
            for (int r = 0; r < T_N; ++r) { per += M->src[r]->nb[2]; }
            cap = std::max(cap, size_t(std::max<int64_t>(0, M->n_expert - M->n_slots)) * per);
        }
        cap = std::min(cap, size_t(1) << 30); // ponytail: 1 GiB pinned at most; the budget cuts reads to what fits
        size_t host_free = 0, host_total = 0;
        if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
            ggml_backend_dev_memory(cpu, &host_free, &host_total);
        }
        if (host_free) { cap = std::min(cap, host_free / 8); }
        ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
        ggml_backend_buffer_t pb = hb && cap ? ggml_backend_buft_alloc_buffer(hb, cap) : nullptr;
        if (pb) {
            s.bufs.push_back(pb);
            s.pa_buf = (uint8_t *) ggml_backend_buffer_get_base(pb);
            s.pa_cap = cap;
        }
        LLAMA_LOG_INFO("[moe-pool] prompt ahead (engine default): stage %.1f MiB, host free %.2f GiB%s%s\n", cap / 1048576.0,
                host_free / 1073741824.0, pb ? "" : " NOT allocated: prompt ahead reads nothing",
                s.ahead_plant == 2 ? " AHEAD_PLANT=2 (test-only, prompt reads)" : "");
    }
    // On UMA hosts (e.g. Windows WDDM iGPU), Vulkan_Host staging buffers (s.pin + s.ahead_buf + s.pa_buf, up to ~1.3 GiB)
    // share the device memory pool with s.buf. Subtract the measured device-memory delta caused by staging allocation
    // (zero on discrete GPUs where host-pinned RAM is separate from VRAM) so llama_moe_pool_fit() sees exact headroom.
    {
        size_t free_after_stage = 0, total_after_stage = 0;
        ggml_backend_dev_memory(dev, &free_after_stage, &total_after_stage);
        const size_t stage_dev_cost = free_before_stage > free_after_stage ? free_before_stage - free_after_stage : 0;
        if (stage_dev_cost > 0) {
            s.reserve_kept = s.reserve_kept > stage_dev_cost ? s.reserve_kept - stage_dev_cost : 0;
        }
    }

    // v8z stage 2 RAM tier (lane switch GGML_ARIFI_MOE_POOL_RAM_GB): pinned pieces of at most 1 GiB, whole experts each.
    // hq145 (Magnitude 895508c9): enforce WDDM non-device-local shared-heap headroom (reserve >= 6 GiB and <= 50% of
    // host_free unpinned so vkQueueSubmit / Vulkan staging never exhaust pinned memory on UMA hosts).
    const double ram_gb = env_f("GGML_ARIFI_MOE_POOL_RAM_GB", 0.0);
    if (ram_gb > 0 && s.tier.owner.empty()) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        s.dl_async = reg ? (pool_state::dl_async_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_download_regions_async") : nullptr;
        s.dl_wait = reg ? (pool_state::dl_wait_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_download_wait") : nullptr;
        ggml_backend_buffer_type_t hb = ggml_backend_dev_host_buffer_type(dev);
        auto & T = s.tier;
        T.eb = 0; // one slot holds the largest layer's expert (D391: Maya-S-v2 mixes expert quants per layer)
        for (auto & c : cands) {
            size_t e = 0;
            for (int r = 0; r < T_N; ++r) { e += c.t[r]->nb[2]; }
            T.eb = std::max(T.eb, e);
        }
        size_t host_free = 0, host_total = 0;
        if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
            ggml_backend_dev_memory(cpu, &host_free, &host_total);
        }
        const size_t wddm_reserve = size_t(6) << 30;
        size_t req_bytes = (size_t) (ram_gb * 1073741824.0);
        if (host_free > 0) {
            const size_t safe_cap = host_free > wddm_reserve ? std::min(host_free - wddm_reserve, host_free / 2) : 0;
            if (req_bytes > safe_cap) {
                LLAMA_LOG_WARN("[moe-pool] ram tier %.2f GiB capped to %.2f GiB (WDDM headroom guard, host free %.2f GiB)\n",
                        ram_gb, safe_cap / 1073741824.0, host_free / 1073741824.0);
                req_bytes = safe_cap;
            }
        }
        if (s.dl_async && s.dl_wait && hb && T.eb && req_bytes >= T.eb) {
            T.per_piece = std::max<size_t>(1, (size_t(1) << 30) / T.eb);
            size_t want = req_bytes / T.eb, got = 0;
            bool hit_wall = false;
            while (got < want) {
                const size_t cnt = std::min(T.per_piece, want - got);
                ggml_backend_buffer_t pb = ggml_backend_buft_alloc_buffer(hb, cnt * T.eb);
                if (!pb) { hit_wall = true; break; }
                s.bufs.push_back(pb);
                T.piece.push_back((uint8_t *) ggml_backend_buffer_get_base(pb));
                got += cnt;
                if (cnt < T.per_piece) { break; } // the last piece is short; nothing follows it
            }
            if (hit_wall && T.piece.size() > 1) {
                // Keep 1 GiB margin below the WDDM pinned allocation wall so Vulkan compute staging stays healthy
                ggml_backend_buffer_free(s.bufs.back());
                s.bufs.pop_back();
                T.piece.pop_back();
                got = T.piece.size() * T.per_piece;
            }
            T.owner.assign(got, -1);
            T.tick.assign(got, 0);
            T.spare = 2; // default code; the GGML_ARIFI_MOE_POOL_RAM_SPARE knob was deleted (lane-310 D489)
            T.plant = env_int("GGML_ARIFI_MOE_POOL_RAM_PLANT", 0);
        }
        LLAMA_LOG_INFO("[moe-pool] ram tier %.2f GiB asked: %zu experts pinned (%.2f GiB, %.1f MiB each), %d spare slots per layer%s%s\n",
                ram_gb, T.owner.size(), T.owner.size() * T.eb / 1073741824.0, T.eb / 1048576.0, T.spare,
                T.owner.empty() ? " - OFF (no async download, no host buffer type, or WDDM headroom cap)" : "",
                T.plant ? " RAM_PLANT=1 (test-only wrong bytes)" : "");
    }

    const char * prof_save_env = getenv("GGML_ARIFI_MOE_POOL_PROFILE_SAVE");
    if (prof_save_env && *prof_save_env) {
        s.prof_save_path = prof_save_env;
    }
    int cpu_router_cached = 0, cpu_router_cand = 0;
    size_t cpu_router_bytes = 0;
    for (size_t li = 0; li < s.layers.size(); ++li) {
        auto & M = *s.layers[li];
        M.li = (int) li;
        if (M.tier_of.empty()) { M.tier_of.assign(n_expert, -1); }
        if (!s.prof_save_path.empty() && M.pick_cnt.empty()) { M.pick_cnt.assign(n_expert, 0); }
        // lane-308 D556: formed = active, filled or not (a deferred first fill left by_up empty -> context abort)
        s.by_up[M.src[T_UP]] = &M;
        if (!M.next && li + 1 < s.layers.size() && s.layers[li + 1]->il == M.il + 1) {
            M.next = s.layers[li + 1].get();
            M.next_router = model.layers[M.il + 1].ffn_gate_inp;
            M.next_bias = model.layers[M.il + 1].ffn_exp_probs_b;
        }
        if (s.cpu_ahead && s.ahead > 0 && M.next && M.next_router) {
            cpu_router_cand++;
            if (M.next_router_f32.empty() && M.next_router->ne[1] == M.next->n_expert &&
                M.next_router->ne[2] == 1 && M.next_router->ne[3] == 1) {
                std::vector<float> rw, rb;
                bool ok = cache_tensor_f32(M.next_router, rw);
                if (ok && M.next_bias) {
                    ok = ggml_nelements(M.next_bias) == M.next->n_expert && cache_tensor_f32(M.next_bias, rb);
                }
                if (ok) {
                    M.next_router_f32 = std::move(rw);
                    M.next_bias_f32 = std::move(rb);
                    M.next_router_ne0 = M.next_router->ne[0];
                    M.next_router_ne1 = M.next_router->ne[1];
                }
            }
            if (!M.next_router_f32.empty()) {
                cpu_router_cached++;
                cpu_router_bytes += (M.next_router_f32.size() + M.next_bias_f32.size()) * sizeof(float);
            }
        }
    }
    if (s.cpu_ahead && s.ahead > 0 && cpu_router_cand > 0) {
        LLAMA_LOG_INFO("[moe-pool] cpu lookahead router: cached %d/%d layers (%.1f MiB host F32, 0 VRAM, K=%d, min_missing=%d)\n",
                cpu_router_cached, cpu_router_cand, cpu_router_bytes / 1048576.0, s.ahead, s.ahead_min_missing);
    }
    s.prof = std::move(prof);
    if (s.defer_fill) {
        // D420: the context that triggered this re-form measures its compute need first (llama_moe_pool_fit), then fills
        s.defer_fill = false;
        s.unfilled = true;
        LLAMA_LOG_INFO("[moe-pool] warm fill deferred: the new context measures its compute buffer first (reserve %.2f GiB kept)\n",
                reserve / 1073741824.0);
        return;
    }
    warm_fill();
}

// warm start: each layer's top-n_slots experts by profile demand (expert id order without a profile)
static void warm_fill() {
    auto & s = S();
    const auto & prof = s.prof;
    const int64_t n_expert = s.layers.empty() ? 0 : s.layers[0]->n_expert;
    s.unfilled = false;
    const auto t0 = clk::now();
    pool_stats warm;
    for (auto & L : s.layers) {
        std::vector<int32_t> order(n_expert);
        for (int64_t e = 0; e < n_expert; ++e) { order[e] = (int32_t) e; }
        auto it = prof.find(L->il);
        if (it != prof.end()) {
            const auto & v = it->second;
            std::stable_sort(order.begin(), order.end(), [&](int32_t x, int32_t y) { return v[x] > v[y]; });
        }
        std::vector<int32_t> slots(L->n_slots), experts(order.begin(), order.begin() + L->n_slots);
        for (int32_t sl = 0; sl < L->n_slots; ++sl) {
            slots[sl] = sl;
            L->slot_of[experts[sl]] = sl;
            L->expert_of[sl] = experts[sl];
            L->last_use[sl] = uint64_t(L->n_slots - sl); // hottest looks most recent, so LRU evicts the coldest first
        }
        L->tick = uint64_t(L->n_slots);
        if (!fill(*L, slots, experts, &warm)) { GGML_ABORT("[moe-pool] warm fill failed"); }
    }
    LLAMA_LOG_INFO("[moe-pool] warm fill %.2f GB in %.1f s (read %.1f s, upload %.1f s)\n", warm.bytes / 1e9, secs(t0),
            warm.read_s, warm.upload_s);
}

void llama_moe_pool_build(llama_model & model) {
    if (!llama_moe_pool_enabled() || S().owner) { return; }
    // only a model with NVMe-registered experts owns the pool: a later draft model (-md) must not take it over
    // (race 308d u1-D: the draft took ownership, the target's pool tensors fell into a 59 GB compute buffer)
    for (const auto & l : model.layers) {
        if (l.ffn_up_exps && ggml_moe_disk_contains(l.ffn_up_exps->data)) {
            S().owner = &model; // formed at this model's first reserve or decode, after its KV cache and any later model
            return;
        }
    }
}

void llama_moe_pool_ensure(const llama_model * model, size_t ctx_device_bytes) {
    auto & s = S();
    if (s.buf && s.unfilled) { llama_moe_pool_fill(); return; } // D420: a deferred fill never outlives the next ensure
    if (!llama_moe_pool_enabled() || s.owner == nullptr || s.owner != model || s.buf || s.off) { return; }
    std::lock_guard<std::mutex> lock(s.mu);
    s.ctx_bytes = std::max(s.ctx_bytes, ctx_device_bytes); // the owner's device bytes so far; a re-form after a yield keeps them
    pool_form();
}

bool llama_moe_pool_reform_pending(const llama_model * model) {
    auto & s = S();
    return llama_moe_pool_enabled() && s.owner != nullptr && s.owner == model && !s.buf && !s.off && s.forms > 0;
}

// lane-308 D544: any form of the owner's pool still to come, the first one included. The first form used to fill before
// its context measured the compute buffer; at -c 262144 the KV (4.8 GiB) ate the whole default reserve, the 1 GiB floor
// was kept, and the 1.65 GiB pp compute buffer was refused after a 58.09 GB fill (cell ctx256, exe 908c246566).
bool llama_moe_pool_form_pending(const llama_model * model) {
    auto & s = S();
    return llama_moe_pool_enabled() && s.owner != nullptr && s.owner == model && !s.buf && !s.off;
}

void llama_moe_pool_ensure_unfilled(const llama_model * model, size_t ctx_device_bytes) {
    auto & s = S();
    if (!llama_moe_pool_form_pending(model)) { llama_moe_pool_ensure(model, ctx_device_bytes); return; }
    std::lock_guard<std::mutex> lock(s.mu);
    s.ctx_bytes = std::max(s.ctx_bytes, ctx_device_bytes);
    s.defer_fill = true;
    pool_form();
    s.defer_fill = false;
}

void llama_moe_pool_fit(size_t need_bytes) {
    auto & s = S();
    if (!s.buf || !s.unfilled) { return; }
    std::lock_guard<std::mutex> lock(s.mu);
    // A context whose measured need fits the reserve kept sizes exactly as before (lane-310 glmadc A2 / R1 / R2: MTP pp
    // buffer 1177.42 MiB in 1.25-1.39 GiB kept). Only a need over it (A3: 1177.42 MiB > 1.10 GiB kept) re-sizes the pool.
    // ponytail: fixed slack on a re-size for what the pp measurement does not see (per-width verify scheduler
    // buffers made at decode, WDDM driver objects & staging headroom); 1.25 GiB on >= 32 GiB hosts, 512 MiB on smaller.
    const size_t slack = s.avail_last >= (size_t(32) << 30) ? (size_t(1280) << 20) : (size_t(512) << 20);
    const size_t want = need_bytes + slack;
    if (want <= s.reserve_kept) {
        LLAMA_LOG_INFO("[moe-pool] new context compute need %.2f GiB (+ %.2f GiB slack) <= reserve kept %.2f GiB: pool unchanged\n",
                need_bytes / 1073741824.0, slack / 1073741824.0, s.reserve_kept / 1073741824.0);
        return;
    }
    LLAMA_LOG_WARN("[moe-pool] new context compute need %.2f GiB (+ %.2f GiB slack) > reserve kept %.2f GiB: pool re-sized before its fill, reserve %.2f GiB\n",
            need_bytes / 1073741824.0, slack / 1073741824.0, s.reserve_kept / 1073741824.0, want / 1073741824.0);
    const size_t prev_min = s.min_reserve;
    s.min_reserve = std::max(s.min_reserve, want);
    tier_wait();
    ahead_wait_drain();
    if (s.pf_layer) { s.pf_layer->pf_e.clear(); s.pf_layer->pf_scratch_e.clear(); s.pf_layer->pf_scratch_bank = -1; s.pf_layer = nullptr; }
    ggml_backend_buffer_free(s.buf);
    s.buf = nullptr;
    s.unfilled = false;
    for (ggml_tensor * t = ggml_get_first_tensor(s.ctx); t; t = ggml_get_next_tensor(s.ctx, t)) { t->buffer = nullptr; t->data = nullptr; }
    s.defer_fill = true;
    pool_form();
    s.defer_fill = false;
    s.min_reserve = prev_min;
}

void llama_moe_pool_fill() {
    auto & s = S();
    if (!s.buf || !s.unfilled) { return; }
    std::lock_guard<std::mutex> lock(s.mu);
    warm_fill();
}

void llama_moe_pool_note_ctx_bytes(const llama_model * model, size_t ctx_device_bytes) {
    auto & s = S();
    if (!llama_moe_pool_enabled() || s.owner == nullptr || s.owner != model) { return; }
    std::lock_guard<std::mutex> lock(s.mu);
    // ponytail: ctx_bytes is the MAX over the owner's contexts, not their sum; right for one serving context (-np 1,
    // llama-server). Several owner contexts would under-net the reserve by the extra contexts' buffers: sum per context
    // (a map keyed by the llama_context) if that shape ever ships.
    if (ctx_device_bytes > s.ctx_bytes) {
        LLAMA_LOG_INFO("[moe-pool] owner context holds %.2f GiB on the device (KV + compute); a re-form nets it from the reserve\n",
                       ctx_device_bytes / 1073741824.0);
        s.ctx_bytes = ctx_device_bytes;
    }
}

int32_t llama_moe_pool_round_prefix_union(int32_t * out, int32_t n_max) {
    auto & s = S();
    std::lock_guard<std::mutex> lock(s.mu);
    const int32_t n = std::min(s.ru_n, n_max);
    for (int32_t t = 0; t < n; ++t) { out[t] = (int32_t) s.ru[t]; }
    return std::max(n, 0);
}

ggml_backend_buffer_type_t llama_moe_pool_buft() {
    auto & s = S();
    if (!s.owner) { return nullptr; }
    for (int il = 0; il < (int) s.owner->layers.size(); ++il) {
        const auto * t = s.owner->layers[il].ffn_up_exps;
        if (t && ggml_moe_disk_contains(t->data)) { return ggml_backend_dev_buffer_type(s.owner->dev_layer(il)); }
    }
    return nullptr;
}

ggml_backend_buffer_type_t llama_moe_pool_host_buft() {
    auto & s = S();
    if (!s.owner) { return nullptr; }
    for (int il = 0; il < (int) s.owner->layers.size(); ++il) {
        const auto * t = s.owner->layers[il].ffn_up_exps;
        if (t && ggml_moe_disk_contains(t->data)) { return ggml_backend_dev_host_buffer_type(s.owner->dev_layer(il)); }
    }
    return nullptr;
}

void llama_moe_pool_yield() {
    auto & s = S();
    if (!s.buf) { return; }
    std::lock_guard<std::mutex> lock(s.mu);
    tier_wait(); // a copy-out still reading the pool
    ahead_wait_drain(); // any in-flight early read or async scratch upload touching s.buf
    if (s.pf_layer) { s.pf_layer->pf_e.clear(); s.pf_layer->pf_scratch_e.clear(); s.pf_layer->pf_scratch_bank = -1; s.pf_layer = nullptr; }
    // ponytail: no backend sync here; callers yield at load time, when no graph is in flight
    LLAMA_LOG_INFO("[moe-pool] yield %.2f GiB: a model or context is being created; the pool re-forms at the next "
                   "reserve or decode of its model\n", ggml_backend_buffer_get_size(s.buf) / 1073741824.0);
    ggml_backend_buffer_free(s.buf);
    s.buf = nullptr;
    s.unfilled = false;
    for (ggml_tensor * t = ggml_get_first_tensor(s.ctx); t; t = ggml_get_next_tensor(s.ctx, t)) { t->buffer = nullptr; t->data = nullptr; }
}

void llama_moe_pool_reform() {
    auto & s = S();
    if (!llama_moe_pool_enabled() || !s.owner || s.buf || s.off || s.forms == 0) { return; }
    std::lock_guard<std::mutex> lock(s.mu);
    pool_form();
}

bool llama_moe_pool_active() { return llama_moe_pool_enabled() && !S().by_up.empty(); }

bool llama_moe_pool_is_active(void) { return llama_moe_pool_active(); }

double llama_moe_pool_ema_miss_ms(void) {
    return llama_moe_pool_active() ? S().ema_miss_ms_per_tok.load(std::memory_order_relaxed) : 0.0;
}

double llama_moe_pool_ema_miss_rate(void) {
    return llama_moe_pool_active() ? S().ema_miss_rate.load(std::memory_order_relaxed) : 0.0;
}

// Measured crossover (lane-308 D66, GLM-5.3 Flash Maya-S-v2 IQ2_XXS, Radeon 890M, pool profile on): decode wins at pool
// coverage 0.432 (48 GiB cap, pool 34.62 of 80.12 GiB loaded experts, 2.83 vs 2.26 t/s), loses at 0.232 (32 GiB, 2.09 vs
// 2.59). 0.40 = the win point minus the load-time prediction error. Coverage 0.232..0.40 is untested and goes to legacy.
static constexpr double POOL_MIN_COVERAGE = 0.40;

// Bytes the device will actually allocate, up to `want` (Vulkan on an integrated GPU reports free memory with the host
// heap summed in, so `free` overstates the device; lane-308 u1-P: 72.98 GiB reported, 59.77 GiB fit).
static size_t probe_alloc(ggml_backend_buffer_type_t buft, size_t want) {
    const size_t chunk = std::max<size_t>(size_t(1) << 28, std::min<size_t>(ggml_backend_buft_get_max_size(buft), size_t(4) << 30));
    std::vector<ggml_backend_buffer_t> held;
    size_t got = 0;
    while (got < want) {
        ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, std::min(chunk, want - got));
        if (!b) { break; }
        got += ggml_backend_buffer_get_size(b);
        held.push_back(b);
    }
    for (auto * b : held) { ggml_backend_buffer_free(b); }
    return got;
}

bool llama_moe_pool_choose(ggml_backend_buffer_type_t buft, size_t expert_bytes, size_t nonexpert_bytes, size_t scratch_bytes) {
    if (!nvme_on()) { return false; }
    if (g_pool_choice >= 0 || !buft || expert_bytes == 0) { return llama_moe_pool_enabled(); }
    const size_t reserve = size_t(env_int("GGML_ARIFI_MOE_POOL_RESERVE_MIB", k_default_reserve_mib)) << 20;
    const size_t fixed = nonexpert_bytes + reserve + scratch_bytes;
    const double cap_gb = env_f("GGML_ARIFI_MOE_POOL_DEVICE_GB", 0.0);
    size_t want = fixed + size_t(POOL_MIN_COVERAGE * double(expert_bytes)) + (size_t(1) << 30);
    if (cap_gb > 0) { want = std::min(want, size_t(cap_gb * (1ull << 30))); }
    const size_t fit = pool_override() >= 0 ? want : probe_alloc(buft, want);
    const size_t pool = fit > fixed ? fit - fixed : 0;
    const double coverage = double(pool) / double(expert_bytes);
    // Legacy streaming needs its own slab budget (GGML_ARIFI_MOE_NVME_CACHE_MIB > 0, a matching --moe-cache, -ub <= 8);
    // without it the legacy context aborts (lane-308 a48: NVME_CONTEXT_CACHE_BUDGET_MISMATCH). The pool runs at any
    // budget (D66: prefill 6.6-9.5x legacy at every cap), so an unconfigured legacy path never wins the choice.
    const char * slab = getenv("GGML_ARIFI_MOE_NVME_CACHE_MIB");
    const bool legacy_ready = slab && strtoull(slab, nullptr, 10) > 0;
    g_pool_choice = coverage >= POOL_MIN_COVERAGE || !legacy_ready ? 1 : 0;
    const int o = pool_override();
    LLAMA_LOG_INFO("[moe-pool] decision: %s (experts %.2f GiB, non-expert %.2f GiB, scratch %.2f GiB, reserve %.2f GiB, "
            "device fit %.2f of %.2f GiB probed, cap %.1f GiB -> predicted pool %.2f GiB, coverage %.3f, threshold %.2f)%s\n",
            llama_moe_pool_enabled() ? "POOL" : "LEGACY streaming", expert_bytes / 1073741824.0, nonexpert_bytes / 1073741824.0,
            scratch_bytes / 1073741824.0, reserve / 1073741824.0, fit / 1073741824.0, want / 1073741824.0, cap_gb,
            pool / 1073741824.0, coverage, POOL_MIN_COVERAGE,
            o < 0 && coverage < POOL_MIN_COVERAGE && !legacy_ready ? " [legacy slab budget not set: pool kept]" :
            o >= 0 ? (o == 1 ? " [lane override GGML_ARIFI_MOE_POOL=1, probe skipped]" : " [lane override GGML_ARIFI_MOE_POOL=0, probe skipped]") : "");
    return llama_moe_pool_enabled();
}

ggml_tensor * llama_moe_pool_mm_id_second(ggml_context * ctx, ggml_tensor * first, ggml_tensor * w, ggml_tensor * b, ggml_tensor * ids) {
    // the scratch pass writes into `first` (the ggml_cpy pattern: the result is a view of the tensor it writes); src[3]
    // keeps the pool pass ordered before it and makes the backend sync on the shared rows
    ggml_tensor * ref = ggml_mul_mat_id(ctx, w, b, ids); // shape and op params only, never computed
    GGML_ASSERT(ggml_are_same_shape(ref, first) && ref->type == first->type);
    ggml_tensor * out = ggml_view_tensor(ctx, first);
    out->op = GGML_OP_MUL_MAT_ID;
    memcpy(out->op_params, ref->op_params, sizeof(out->op_params));
    out->src[0] = w;
    out->src[1] = b;
    out->src[2] = ids;
    out->src[3] = first;
    ggml_format_name(out, "%s-dual", first->name);
    return out;
}

ggml_tensor * llama_moe_pool_remap(ggml_context * ctx, ggml_tensor * ids, ggml_tensor * cur,
        ggml_tensor ** up_exps, ggml_tensor ** gate_exps, ggml_tensor ** down_exps, llama_moe_pool_second * second) {
    if (!llama_moe_pool_enabled() || !up_exps || !*up_exps) { return nullptr; }
    auto & s = S();
    auto it = s.by_up.find(*up_exps);
    if (it == s.by_up.end()) { return nullptr; }
    llama_moe_pool_layer * L = it->second;
    if (!s.buf) { std::lock_guard<std::mutex> lock(s.mu); pool_form(); } // yielded and this graph skipped ensure
    // never let unplaced pool tensors reach the graph allocator (it would size them as compute buffers)
    GGML_ASSERT(s.buf && "[moe-pool] pool tensors have no device memory");
    GGML_ASSERT(gate_exps && *gate_exps == L->src[T_GATE] && down_exps && *down_exps == L->src[T_DOWN]);
    const bool wide = ids->ne[1] > s.small_max;
    if (wide && !L->scratch[T_UP]) {
        GGML_ABORT("[moe-pool] %lld-token node over the pool limit %d and prompt scratch off", (long long) ids->ne[1], s.small_max);
    }
    ggml_tensor * const * w = wide ? L->scratch : L->pool;
    *up_exps = w[T_UP];
    *gate_exps = w[T_GATE];
    *down_exps = w[T_DOWN];
    if (s.ahead > 0 && !L->next && s.owner && L->il + 1 < (int) s.owner->layers.size()) {
        for (auto & M : s.layers) { if (M->il == L->il + 1) { L->next = M.get(); } }
        if (L->next) {
            L->next_router = s.owner->layers[L->il + 1].ffn_gate_inp;
            L->next_bias = s.owner->layers[L->il + 1].ffn_exp_probs_b;
        }
    }
    if (s.count2 && s.ahead > 0 && !L->next2 && s.owner && L->il + 2 < (int) s.owner->layers.size()) {
        for (auto & M : s.layers) { if (M->il == L->il + 2) { L->next2 = M.get(); } }
        if (L->next2) {
            L->next2_router = s.owner->layers[L->il + 2].ffn_gate_inp;
            L->next2_bias = s.owner->layers[L->il + 2].ffn_exp_probs_b;
        }
    }
    if (wide && s.dual && second && ids->ne[1] >= s.dual_min) {
        // rows per 256 bytes, so the scratch pass's ids start on a 256-byte boundary (bindable as its own buffer range)
        const int64_t k = ids->ne[0], n = ids->ne[1];
        int64_t step = 1;
        while ((step * k * (int64_t) sizeof(int32_t)) % 256 != 0) { step++; }
        const int64_t R = (n + step - 1) / step * step;
        ggml_tensor * args[1] = { ids };
        ggml_tensor * both = ggml_custom_4d(ctx, GGML_TYPE_I32, k, R + n, 1, 1, args, 1, stage_op_dual, 1, L);
        ggml_format_name(both, "moe_pool_stage_dual-%d", L->il);
        *up_exps = L->pool[T_UP];
        *gate_exps = L->pool[T_GATE];
        *down_exps = L->pool[T_DOWN];
        second->ids = ggml_view_2d(ctx, both, k, n, both->nb[1], R * both->nb[1]);
        second->up = L->scratch[T_UP];
        second->gate = L->scratch[T_GATE];
        second->down = L->scratch[T_DOWN];
        return ggml_view_2d(ctx, both, k, n, both->nb[1], 0);
    }
    ggml_tensor * out = nullptr;
    // D320 clause 1 + AHEAD_MIN_MISSING: skip building the next-layer lookahead router when the next layer is fully or
    // near-resident (n_expert - n_slots < ahead_min_missing; 0 = legacy n_slots >= n_expert only).
    if (!wide && s.ahead > 0 && cur && s.ahead_layer_enabled(*L)) {
        const bool use_cpu_ahead = s.cpu_ahead && !s.count2 && !s.ah_log &&
                                   cur->type == GGML_TYPE_F32 &&
                                   !L->next_router_f32.empty() &&
                                   L->next_router_ne0 == cur->ne[0] &&
                                   L->next_router_ne1 == L->next->n_expert;
        if (use_cpu_ahead) {
            // hq145 Wave 4 Rank 1: zero GPU lookahead ops — pass `cur` ([n_embd, n_tok] F32, already expanded before ids)
            // straight to remap_op2_cur; the next-layer router GEMV + top-K runs off the critical path on ahead_worker.
            out = ggml_map_custom2(ctx, ids, cur, remap_op2_cur, 1, L);
        } else {
            // D293 lookahead: the next layer's router on THIS layer's FFN input (Maya glm_fast_path.cu:4378, lane-308 stat
            // e2496c6fde: 75.8 % of next-layer misses named at K=16). Ranking only.
            // ponytail: sigmoid+bias selection (GLM/DeepSeek-V3 gating); expert groups ignored, a ranking approximation.
            ggml_tensor * lg = ggml_mul_mat(ctx, L->next_router, cur);
            ggml_tensor * sel = L->next_bias ? ggml_add(ctx, ggml_sigmoid(ctx, lg), L->next_bias) : lg;
            ggml_tensor * pred = ggml_argsort_top_k(ctx, sel, s.ahead);
            if (s.count2 && L->next2 && L->next2_router) {
                // COUNT2: il + 2's router on THIS layer's FFN input (lead s = 2), same ranking as lead s = 1; scored only
                ggml_tensor * lg2 = ggml_mul_mat(ctx, L->next2_router, cur);
                ggml_tensor * sel2 = L->next2_bias ? ggml_add(ctx, ggml_sigmoid(ctx, lg2), L->next2_bias) : lg2;
                out = ggml_map_custom3(ctx, ids, pred, ggml_argsort_top_k(ctx, sel2, s.ahead), remap_op3c, 1, L);
            } else {
                out = s.ah_log ? ggml_map_custom3(ctx, ids, pred, sel, remap_op3, 1, L) : ggml_map_custom2(ctx, ids, pred, remap_op2, 1, L);
            }
        }
    } else {
        out = ggml_map_custom1(ctx, ids, wide ? stage_op : remap_op, 1, L);
    }
    ggml_format_name(out, wide ? "moe_pool_stage-%d" : "moe_pool_slots-%d", L->il);
    return out;
}
