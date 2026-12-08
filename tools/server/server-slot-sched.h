#pragma once

#include "server-common.h"
#include "server-task.h"

#include <condition_variable>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

struct server_prompt_disk_lora {
    std::string path;
    float       scale = 0.0f;
};

struct server_prompt_disk_entry {
    std::string path;
    server_tokens tokens;
    std::vector<server_prompt_disk_lora> lora;
    uint64_t file_bytes     = 0;
    uint64_t payload_offset = 0;
    uint64_t main_size      = 0;
    uint64_t drft_size      = 0;
    uint32_t n_ckpt         = 0;
    uint64_t token_hash     = 0;
    int64_t  lru_tick       = 0;
};

struct server_prompt_disk_save_job {
    int32_t                                                      id_slot       = -1;
    uint64_t                                                     model_fp      = 0;
    uint64_t                                                     tok_hash      = 0;
    uint64_t                                                     est_bytes     = 0;
    std::string                                                  fname;
    std::string                                                  final_path;
    std::string                                                  tmp_path;
    server_tokens                                                tokens;
    std::vector<server_prompt_disk_lora>                         lora;
    common_state_data                                            main_buf;
    common_state_data                                            drft_buf;
    std::vector<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;
    int64_t                                                      t_enqueued_us = 0;
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens, bool ram_on = true) {
        this->ram_enabled  = ram_on;
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    ~server_prompt_cache();

    server_prompt_cache(const server_prompt_cache &) = delete;
    server_prompt_cache & operator=(const server_prompt_cache &) = delete;

    bool ram_enabled = true;

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // L2 restart-persistent NVMe/SSD prefix cache (opt-in via --cache-disk-dir)
    std::string disk_dir;
    uint64_t    disk_limit_bytes  = 0; // 0 = no limit
    size_t      disk_min_tokens   = 512;
    uint64_t    disk_model_fp     = 0;
    int32_t     disk_max_ckpts    = 32;
    int64_t     disk_lru_clock    = 0;
    std::list<server_prompt_disk_entry> disk_entries;

    // Async background NVMe writer state (protects disk_entries, disk_lru_clock, disk_queue, active metadata)
    mutable std::mutex                     disk_mtx;
    std::condition_variable                disk_cv;
    mutable std::condition_variable        disk_idle_cv;
    std::deque<server_prompt_disk_save_job> disk_queue;
    std::thread                            disk_worker;
    bool                                   disk_worker_busy   = false;
    bool                                   disk_stop          = false;
    bool                                   disk_sync_mode     = false;
    uint64_t                               disk_pending_bytes = 0;
    server_tokens                          disk_active_tokens;
    std::vector<server_prompt_disk_lora>   disk_active_lora;

    bool disk_enabled() const { return !disk_dir.empty(); }

    void init_disk(const std::string & dir, int32_t limit_mib, int32_t min_tokens, uint64_t model_fp, int32_t max_ckpts);

    bool save_disk(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void flush_disk() const;

    void stop_disk_worker();

    void disk_worker_loop();

    bool write_disk_job(server_prompt_disk_save_job && job, bool is_async);

    size_t disk_size() const;

    void evict_disk();

    size_t disk_size_locked() const;

    void evict_disk_locked();

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    std::list<server_prompt_disk_entry>::const_iterator find_better_disk_locked(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_out, float & f_sim_out) const;

    std::list<server_prompt_disk_entry>::const_iterator find_better_disk(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_out, float & f_sim_out) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better (RAM L1 or NVMe L2) into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
