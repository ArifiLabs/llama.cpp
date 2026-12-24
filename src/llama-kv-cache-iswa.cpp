#include "llama-kv-cache-iswa.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <numeric>

//
// llama_kv_cache_iswa
//

llama_kv_cache_iswa::llama_kv_cache_iswa(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share) :
    llama_kv_cache_iswa(model, no_alloc, model.hparams, type_k, type_v, v_trans, offload, swa_full, unified,
            kv_size, n_seq_max, n_ubatch, mem_other, filter, reuse, share) {
}

llama_kv_cache_iswa::llama_kv_cache_iswa(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share) : unified(unified), swa_full(swa_full),
        n_swa_cap(GGML_PAD(hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch, 256)),
        n_seq_max_save(n_seq_max), hparams_idx(hparams), hparams_pool(hparams) {

    // chain filters
    const layer_filter_cb filter_base = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return !model.hparams.is_swa(model.loop_mem_to_phys(il));
    };

    const layer_filter_cb filter_swa  = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return  model.hparams.is_swa(model.loop_mem_to_phys(il));
    };

    const uint32_t size_base = kv_size;

    // note: the SWA cache is always padded to 256 for performance
    //       https://github.com/ggml-org/llama.cpp/issues/17037
    uint32_t size_swa = GGML_PAD(std::min(size_base, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);

    // when using full-size SWA cache, we set the SWA cache size to be equal to the base cache size
    if (swa_full) {
        LLAMA_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                __func__, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");

        size_swa = size_base;
    }

    LLAMA_LOG_INFO("%s: creating non-SWA KV cache, size = %u cells\n", __func__, size_base);

    llama_memory_t mem_other_base = nullptr;
    if (mem_other) {
        mem_other_base = static_cast<llama_kv_cache_iswa *>(mem_other)->get_base();
    }

    llama_memory_t mem_other_swa = nullptr;
    if (mem_other) {
        mem_other_swa = static_cast<llama_kv_cache_iswa *>(mem_other)->get_swa();
    }

    kv_base = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v,
            v_trans, offload, unified, size_base, n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, mem_other_base, filter_base, reuse, share);

    LLAMA_LOG_INFO("%s: creating     SWA KV cache, size = %u cells\n", __func__, size_swa);

    kv_swa = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v,
            v_trans, offload, unified, size_swa, n_seq_max,
            hparams.n_swa, hparams.swa_type, mem_other_swa, filter_swa, reuse, share);

    // Optional Qwen4-style NoPE QSA indexer + incremental block-pool cache for Muse-Glimmer global layers
    const bool use_qsa_idx = (model.arch == LLM_ARCH_MUSE_GLIMMER && hparams.indexer_head_size > 0 && !mem_other);
    if (use_qsa_idx) {
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        hparams_idx.n_embd_head_k_full     = hparams.indexer_head_size;
        hparams_idx.n_embd_head_k_mla_impl = hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = hparams.indexer_head_size;
        std::fill(hparams_idx.rope_pattern.begin(), hparams_idx.rope_pattern.end(), 0);
        std::iota(hparams_idx.kv_source_impl.begin(), hparams_idx.kv_source_impl.end(), 0);

        LLAMA_LOG_INFO("%s: creating Glimmer QSA indexer cache (F16), size = %u cells\n", __func__, size_base);

        kv_idx = std::make_unique<llama_kv_cache>(
                model, no_alloc, hparams_idx, GGML_TYPE_F16, type_v,
                false, offload, unified, size_base, n_seq_max,
                0, LLAMA_SWA_TYPE_NONE, nullptr, filter_base, nullptr, nullptr, "idx_", true, false);

        kpool_size = hparams.indexer_kpool > 0 ? hparams.indexer_kpool : 4u;
        if (kpool_size > 0 && (unified || n_seq_max == 1)) {
            hparams_pool = hparams_idx;
            const uint32_t pool_cap = GGML_PAD(size_base / kpool_size + std::max(n_seq_max, 4u) + 4, 256);

            LLAMA_LOG_INFO("%s: creating Glimmer QSA incremental k-pool cache (F16), size = %u pools (r=%u)\n",
                    __func__, pool_cap, kpool_size);

            kv_pool = std::make_unique<llama_kv_cache>(
                    model, no_alloc, hparams_pool, GGML_TYPE_F16, type_v,
                    false, offload, unified, pool_cap, n_seq_max,
                    0, LLAMA_SWA_TYPE_NONE, nullptr, filter_base, nullptr, nullptr, "pool_", true, false);
        }
    }
}

void llama_kv_cache_iswa::clear(bool data) {
    kv_base->clear(data);
    kv_swa ->clear(data);
    if (kv_idx) { kv_idx->clear(data); }
    kpool_cache.invalidate_all();
}

bool llama_kv_cache_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    bool res = true;

    res = res & kv_base->seq_rm(seq_id, p0, p1);
    res = res & kv_swa ->seq_rm(seq_id, p0, p1);
    if (kv_idx) {
        res = res & kv_idx->seq_rm(seq_id, p0, p1);
        if (p1 >= 0) {
            kpool_cache.invalidate_all();
        } else {
            kpool_cache.invalidate_from_pos(p0, kpool_size);
        }
    }

    return res;
}

void llama_kv_cache_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_base->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_swa ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    if (kv_idx) {
        kv_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        kpool_cache.invalidate_all();
    }
}

void llama_kv_cache_iswa::seq_keep(llama_seq_id seq_id) {
    kv_base->seq_keep(seq_id);
    kv_swa ->seq_keep(seq_id);
    if (kv_idx) {
        kv_idx->seq_keep(seq_id);
        kpool_cache.invalidate_all();
    }
}

void llama_kv_cache_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_base->seq_add(seq_id, p0, p1, shift);
    kv_swa ->seq_add(seq_id, p0, p1, shift);
    if (kv_idx) {
        kv_idx->seq_add(seq_id, p0, p1, shift);
        kpool_cache.invalidate_all();
    }
}

void llama_kv_cache_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_base->seq_div(seq_id, p0, p1, d);
    kv_swa ->seq_div(seq_id, p0, p1, d);
    if (kv_idx) {
        kv_idx->seq_div(seq_id, p0, p1, d);
        kpool_cache.invalidate_all();
    }
}

llama_pos llama_kv_cache_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // the base cache is a superset of the SWA cache, so we can just check the SWA cache
    return kv_swa->seq_pos_min(seq_id);
}

llama_pos llama_kv_cache_iswa::seq_pos_max(llama_seq_id seq_id) const {
    return kv_swa->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_base->memory_breakdown();
    for (const auto & buft_size : kv_swa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    if (kv_idx) {
        for (const auto & buft_size : kv_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }
    if (kv_pool) {
        for (const auto & buft_size : kv_pool->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }
    return mb;
}

llama_memory_context_ptr llama_kv_cache_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // first try simple split
    do {
        if (!unified) {
            // requires equal splits, so we skip the simple split
            break;
        }

        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_simple(n_ubatch);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        llama_kv_cache::slot_info_vec_t sinfos_idx;
        if (kv_idx) {
            sinfos_idx = kv_idx->prepare(ubatches);
            if (sinfos_idx.empty()) {
                break;
            }
            assert(sinfos_idx.size() == sinfos_base.size());
        }

        assert(sinfos_base.size() == sinfos_swa.size());

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(sinfos_idx), std::move(ubatches));
    } while (false);

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, !unified, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        llama_kv_cache::slot_info_vec_t sinfos_idx;
        if (kv_idx) {
            sinfos_idx = kv_idx->prepare(ubatches);
            if (sinfos_idx.empty()) {
                break;
            }
            assert(sinfos_idx.size() == sinfos_base.size());
        }

        assert(sinfos_base.size() == sinfos_swa.size());

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(sinfos_idx), std::move(ubatches));
    } while (false);

    // TODO: if we fail again, we should attempt different splitting strategies
    //       but to do that properly, we first have to refactor the batches to be more flexible

    return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_full() {
    return std::make_unique<llama_kv_cache_iswa_context>(this);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_iswa_context>(this, lctx, optimize);
}

bool llama_kv_cache_iswa::get_can_shift() const {
    return kv_base->get_can_shift() &&
           kv_swa->get_can_shift() &&
           kv_base->get_size() == kv_swa->get_size() &&
           kv_idx == nullptr;
}

void llama_kv_cache_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    kv_base->state_write(io, seq_id, flags);
    kv_swa ->state_write(io, seq_id, flags);
    if (kv_idx) { kv_idx->state_write(io, seq_id, flags); }
}

void llama_kv_cache_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    kv_base->state_read(io, seq_id, flags);
    kv_swa ->state_read(io, seq_id, flags);
    if (kv_idx) {
        kv_idx->state_read(io, seq_id, flags);
        kpool_cache.invalidate_all();
    }
}

void llama_kv_cache_iswa::set_kv_size_max(uint32_t kv_size_max) {
    kv_base->set_kv_size_max(kv_size_max);
    kv_swa ->set_kv_size_max(swa_full ? kv_size_max : std::min(kv_size_max, n_swa_cap));
    if (kv_idx) {
        kv_idx->set_kv_size_max(kv_size_max);
    }
    if (kv_pool && kpool_size > 0) {
        kv_pool->set_kv_size_max(GGML_PAD(kv_size_max / kpool_size + std::max(n_seq_max_save, 4u) + 4, 256));
    }
}

bool llama_kv_cache_iswa::grow_if_needed(uint32_t min_extra) {
    bool grew = false;
    if (swa_full) {
        uint32_t target = std::max(kv_base->compute_grow_target(min_extra), kv_swa->compute_grow_target(min_extra));
        if (kv_idx) {
            target = std::max(target, kv_idx->compute_grow_target(min_extra));
        }
        if (target > 0) {
            const bool g0 = kv_base->grow(target);
            const bool g1 = kv_swa ->grow(target);
            const bool g2 = kv_idx ? kv_idx->grow(target) : false;
            grew = g0 || g1 || g2;
            if (kv_pool && kpool_size > 0) {
                const uint32_t pool_target = GGML_PAD(target / kpool_size + std::max(n_seq_max_save, 4u) + 4, 256);
                if (pool_target > kv_pool->get_size() && kv_pool->grow(pool_target)) {
                    grew = true;
                    kpool_cache.invalidate_all();
                }
            }
        }
    } else {
        if (kv_idx) {
            const uint32_t target = std::max(kv_base->compute_grow_target(min_extra), kv_idx->compute_grow_target(min_extra));
            if (target > 0) {
                const bool g0 = kv_base->grow(target);
                const bool g1 = kv_idx ->grow(target);
                grew = g0 || g1;
                if (kv_pool && kpool_size > 0) {
                    const uint32_t pool_target = GGML_PAD(target / kpool_size + std::max(n_seq_max_save, 4u) + 4, 256);
                    if (pool_target > kv_pool->get_size() && kv_pool->grow(pool_target)) {
                        grew = true;
                        kpool_cache.invalidate_all();
                    }
                }
            }
        } else if (kv_base->grow_if_needed(min_extra)) {
            grew = true;
        }
        if (kv_swa->grow_if_needed(min_extra)) {
            grew = true;
        }
    }
    return grew;
}

bool llama_kv_cache_iswa::consume_needs_reserve() {
    const bool r0 = kv_base->consume_needs_reserve();
    const bool r1 = kv_swa ->consume_needs_reserve();
    const bool r2 = kv_idx  ? kv_idx ->consume_needs_reserve() : false;
    const bool r3 = kv_pool ? kv_pool->consume_needs_reserve() : false;
    return r0 || r1 || r2 || r3;
}

llama_kv_cache * llama_kv_cache_iswa::get_base() const {
    return kv_base.get();
}

llama_kv_cache * llama_kv_cache_iswa::get_swa() const {
    return kv_swa.get();
}

llama_kv_cache * llama_kv_cache_iswa::get_idx() const {
    return kv_idx.get();
}

llama_kv_cache * llama_kv_cache_iswa::get_pool() const {
    return kv_pool.get();
}

//
// llama_kv_cache_iswa_context
//

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv) :
    kv_owner(kv),
    ctx_base(kv->get_base()->init_full()),
    ctx_swa (kv->get_swa ()->init_full()),
    ctx_idx (kv->get_idx () ? kv->get_idx()->init_full() : nullptr),
    status(llama_memory_status_combine(
            llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status()),
            ctx_idx ? ctx_idx->get_status() : LLAMA_MEMORY_STATUS_SUCCESS)) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        llama_context * lctx,
        bool optimize) :
    kv_owner(kv),
    ctx_base(kv->get_base()->init_update(lctx, optimize)),
    ctx_swa (kv->get_swa ()->init_update(lctx, optimize)),
    ctx_idx (kv->get_idx () ? kv->get_idx()->init_update(lctx, optimize) : nullptr),
    status(llama_memory_status_combine(
            llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status()),
            ctx_idx ? ctx_idx->get_status() : LLAMA_MEMORY_STATUS_NO_UPDATE)) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        slot_info_vec_t sinfos_base,
        slot_info_vec_t sinfos_swa,
        slot_info_vec_t sinfos_idx,
        std::vector<llama_ubatch> ubatches) :
    kv_owner(kv),
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_base(new llama_kv_cache_context(kv->get_base(), std::move(sinfos_base), this->ubatches)),
    ctx_swa (new llama_kv_cache_context(kv->get_swa (), std::move(sinfos_swa),  this->ubatches)),
    ctx_idx (kv->get_idx() ? new llama_kv_cache_context(kv->get_idx(), std::move(sinfos_idx), this->ubatches) : nullptr),
    status(llama_memory_status_combine(
            llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status()),
            ctx_idx ? ctx_idx->get_status() : LLAMA_MEMORY_STATUS_SUCCESS)) {
}

llama_kv_cache_iswa_context:: ~llama_kv_cache_iswa_context() = default;

bool llama_kv_cache_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_base->next();
    ctx_swa ->next();
    if (ctx_idx) { ctx_idx->next(); }

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_iswa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_base->apply();
    res = res & ctx_swa ->apply();
    if (ctx_idx) { res = res & ctx_idx->apply(); }

    return res;
}

llama_memory_status llama_kv_cache_iswa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_iswa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_base() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_base.get());
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_swa()  const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_swa.get());
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_idx()  const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

bool llama_kv_cache_iswa_context::has_kpool_cache() const {
    return kv_owner != nullptr && kv_owner->has_kpool_cache();
}

ggml_tensor * llama_kv_cache_iswa_context::get_k_pool_raw(int32_t il) const {
    assert(has_kpool_cache());
    return kv_owner->get_pool()->get_k_raw(il);
}

uint32_t llama_kv_cache_iswa_context::get_kpool_dummy_slot() const {
    assert(has_kpool_cache());
    return kv_owner->get_pool()->get_size() - 1;
}

uint32_t llama_kv_cache_iswa_context::count_kpool_dirty(const llama_ubatch & ubatch, uint32_t kpool) const {
    assert(has_kpool_cache());
    const auto * idx = get_idx();
    if (idx->is_full()) {
        return std::max<uint32_t>(16u, (ubatch.n_tokens + kpool - 1) / kpool + 4u);
    }
    return idx->count_kpool_dirty(&ubatch, kpool, kv_owner->kpool_cache_mut());
}

void llama_kv_cache_iswa_context::set_input_kpool_incr(
        ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_pos, ggml_tensor * new_pool_slots,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    assert(has_kpool_cache());
    get_idx()->set_input_kpool_incr(pool_idxs, pool_mask, tail_idxs,
            new_pool_idxs, new_pool_pos, new_pool_slots,
            get_kpool_dummy_slot(), ubatch, kpool, kv_owner->kpool_cache_mut());
}
