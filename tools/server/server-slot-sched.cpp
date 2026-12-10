#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

namespace {

static constexpr uint32_t AKVC_MAGIC   = 0x43564B41u; // "AKVC"
static constexpr uint32_t AKVC_VERSION = 2u;

static uint64_t fnv1a64_update(uint64_t h, const void * data, size_t n) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t fnv1a64_init() {
    return 14695981039346656037ull;
}

static std::vector<server_prompt_disk_lora> extract_disk_loras(const std::vector<common_adapter_lora_info> & loras) {
    std::vector<server_prompt_disk_lora> out;
    for (const auto & l : loras) {
        if (l.scale != 0.0f) {
            out.push_back({ l.path, l.scale });
        }
    }
    std::sort(out.begin(), out.end(), [](const server_prompt_disk_lora & a, const server_prompt_disk_lora & b) {
        return a.path < b.path;
    });
    return out;
}

static bool disk_loras_equal(const std::vector<server_prompt_disk_lora> & a, const std::vector<common_adapter_lora_info> & b_raw) {
    const auto b = extract_disk_loras(b_raw);
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].path != b[i].path || a[i].scale != b[i].scale) {
            return false;
        }
    }
    return true;
}

static uint64_t hash_tokens_and_loras(const llama_tokens & toks, const std::vector<server_prompt_disk_lora> & loras) {
    uint64_t h = fnv1a64_init();
    if (!toks.empty()) {
        h = fnv1a64_update(h, toks.data(), toks.size() * sizeof(llama_token));
    }
    for (const auto & l : loras) {
        h = fnv1a64_update(h, l.path.data(), l.path.size());
        h = fnv1a64_update(h, &l.scale, sizeof(l.scale));
    }
    return h;
}

template <typename T>
static bool akvc_read_pod(std::ifstream & ifs, T & v) {
    return static_cast<bool>(ifs.read(reinterpret_cast<char *>(&v), sizeof(T)));
}

template <typename T>
static bool akvc_write_pod(std::ofstream & ofs, const T & v) {
    return static_cast<bool>(ofs.write(reinterpret_cast<const char *>(&v), sizeof(T)));
}

template <typename Buf>
static bool akvc_write_buf(std::ofstream & ofs, const Buf & buf) {
    const uint64_t n = buf.size();
    if (!akvc_write_pod(ofs, n)) {
        return false;
    }
    return n == 0 || static_cast<bool>(ofs.write(reinterpret_cast<const char *>(buf.data()), n));
}

template <typename Buf>
static bool akvc_read_buf(std::ifstream & ifs, Buf & buf, uint64_t & remaining) {
    uint64_t n = 0;
    if (remaining < sizeof(n) || !akvc_read_pod(ifs, n)) {
        return false;
    }
    remaining -= sizeof(n);
    if (n > remaining) {
        return false;
    }
    buf.resize(n);
    if (n > 0 && !ifs.read(reinterpret_cast<char *>(buf.data()), n)) {
        return false;
    }
    remaining -= n;
    return true;
}

} // namespace

server_prompt_cache::~server_prompt_cache() {
    stop_disk_worker();
}

void server_prompt_cache::flush_disk() const {
    std::unique_lock<std::mutex> lk(disk_mtx);
    disk_idle_cv.wait(lk, [&]() {
        return disk_queue.empty() && !disk_worker_busy;
    });
}

void server_prompt_cache::stop_disk_worker() {
    {
        std::lock_guard<std::mutex> lk(disk_mtx);
        disk_stop = true;
    }
    disk_cv.notify_all();
    if (disk_worker.joinable()) {
        disk_worker.join();
    }
    std::lock_guard<std::mutex> lk(disk_mtx);
    disk_stop          = false;
    disk_worker_busy   = false;
    disk_pending_bytes = 0;
    disk_active_tokens.clear();
    disk_active_lora.clear();
}

size_t server_prompt_cache::disk_size_locked() const {
    size_t res = 0;
    for (const auto & e : disk_entries) {
        res += (size_t) e.file_bytes;
    }
    return res;
}

size_t server_prompt_cache::disk_size() const {
    std::lock_guard<std::mutex> lk(disk_mtx);
    return disk_size_locked();
}

void server_prompt_cache::evict_disk_locked() {
    if (!disk_enabled() || disk_limit_bytes == 0) {
        return;
    }
    std::error_code ec;
    while (!disk_entries.empty() && disk_size_locked() > disk_limit_bytes) {
        const auto & oldest = disk_entries.front();
        SRV_INF("NVMe prefix cache evicting LRU entry '%s' (%.2f MiB)\n",
                oldest.path.c_str(), oldest.file_bytes / (1024.0 * 1024.0));
        std::filesystem::remove(oldest.path, ec);
        disk_entries.pop_front();
    }
}

void server_prompt_cache::evict_disk() {
    std::lock_guard<std::mutex> lk(disk_mtx);
    evict_disk_locked();
}

void server_prompt_cache::init_disk(const std::string & dir, int32_t limit_mib, int32_t min_tokens, uint64_t model_fp, int32_t max_ckpts) {
    stop_disk_worker();
    {
        std::lock_guard<std::mutex> lk(disk_mtx);
        disk_dir.clear();
        disk_entries.clear();
    }
    if (dir.empty()) {
        return;
    }
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        SRV_WRN("NVMe prefix cache disabled: failed to create directory '%s': %s\n", dir.c_str(), ec.message().c_str());
        return;
    }

    disk_dir         = dir;
    disk_limit_bytes = limit_mib < 0 ? 0ull : (uint64_t) limit_mib * 1024ull * 1024ull;
    disk_min_tokens  = min_tokens < 0 ? 0u : (size_t) min_tokens;
    disk_model_fp    = model_fp;
    disk_max_ckpts   = std::max<int32_t>(1, max_ckpts);
    {
        const char * s = std::getenv("LLAMA_ARIFI_CACHE_DISK_SYNC");
        disk_sync_mode = (s && s[0] == '1');
    }

    struct loaded_item {
        std::filesystem::file_time_type mtime;
        server_prompt_disk_entry        entry;
    };
    std::vector<loaded_item> found;

    const int64_t t0 = ggml_time_us();
    for (const auto & de : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) {
            break;
        }
        if (!de.is_regular_file(ec)) {
            continue;
        }
        const auto p = de.path();
        const std::string fname = p.filename().string();
        if (fname.size() > 9 && fname.compare(fname.size() - 9, 9, ".akvc.tmp") == 0) {
            std::filesystem::remove(p, ec);
            continue;
        }
        if (p.extension() != ".akvc") {
            continue;
        }
        const uint64_t fsz = de.file_size(ec);
        if (ec || fsz < 56) {
            continue;
        }

        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) {
            continue;
        }
        uint32_t magic = 0, version = 0, n_tokens = 0, n_lora = 0, n_ckpt = 0, flags = 0;
        uint64_t fp = 0, main_sz = 0, drft_sz = 0, tok_hash = 0;
        if (!akvc_read_pod(ifs, magic)    || magic != AKVC_MAGIC ||
            !akvc_read_pod(ifs, version)  || version != AKVC_VERSION ||
            !akvc_read_pod(ifs, fp)       ||
            !akvc_read_pod(ifs, n_tokens) ||
            !akvc_read_pod(ifs, n_lora)   ||
            !akvc_read_pod(ifs, n_ckpt)   ||
            !akvc_read_pod(ifs, flags)    ||
            !akvc_read_pod(ifs, main_sz)  ||
            !akvc_read_pod(ifs, drft_sz)  ||
            !akvc_read_pod(ifs, tok_hash)) {
            continue;
        }
        if (fp != model_fp || n_tokens == 0 || n_tokens > (1u << 24) || n_lora > 256u) {
            continue;
        }
        const uint64_t tok_bytes = (uint64_t) n_tokens * sizeof(llama_token);
        if (56ull + tok_bytes > fsz) {
            continue;
        }
        llama_tokens toks(n_tokens);
        if (!ifs.read(reinterpret_cast<char *>(toks.data()), tok_bytes)) {
            continue;
        }
        std::vector<server_prompt_disk_lora> loras;
        loras.reserve(n_lora);
        bool lora_ok = true;
        for (uint32_t i = 0; i < n_lora; ++i) {
            uint32_t plen = 0;
            if (!akvc_read_pod(ifs, plen) || plen > 4096u) {
                lora_ok = false;
                break;
            }
            std::string lp(plen, '\0');
            float sc = 0.0f;
            if ((plen > 0 && !ifs.read(lp.data(), plen)) || !akvc_read_pod(ifs, sc)) {
                lora_ok = false;
                break;
            }
            loras.push_back({ std::move(lp), sc });
        }
        if (!lora_ok) {
            continue;
        }
        const auto pos_now = ifs.tellg();
        if (pos_now < 0) {
            continue;
        }
        const uint64_t payload_off = (uint64_t) pos_now;
        if (payload_off + main_sz + drft_sz > fsz) {
            continue;
        }
        if (hash_tokens_and_loras(toks, loras) != tok_hash) {
            SRV_WRN("NVMe prefix cache ignoring corrupted entry '%s'\n", p.string().c_str());
            continue;
        }

        server_prompt_disk_entry ent;
        ent.path           = p.string();
        ent.tokens         = server_tokens(toks, false);
        ent.lora           = std::move(loras);
        ent.file_bytes     = fsz;
        ent.payload_offset = payload_off;
        ent.main_size      = main_sz;
        ent.drft_size      = drft_sz;
        ent.n_ckpt         = n_ckpt;
        ent.token_hash     = tok_hash;

        auto mt = de.last_write_time(ec);
        found.push_back({ mt, std::move(ent) });
    }

    std::sort(found.begin(), found.end(), [](const loaded_item & a, const loaded_item & b) {
        return a.mtime < b.mtime;
    });
    {
        std::lock_guard<std::mutex> lk(disk_mtx);
        for (auto & item : found) {
            item.entry.lru_tick = ++disk_lru_clock;
            disk_entries.push_back(std::move(item.entry));
        }
        evict_disk_locked();

        SRV_INF("NVMe prefix cache ready at '%s': %zu matching entries (%.2f MiB / limit %s, min_tokens=%zu, %s, scan %.2f ms)\n",
                disk_dir.c_str(), disk_entries.size(), disk_size_locked() / (1024.0 * 1024.0),
                disk_limit_bytes == 0 ? "unlimited" : (std::to_string(disk_limit_bytes / (1024ull * 1024ull)) + " MiB").c_str(),
                disk_min_tokens, disk_sync_mode ? "sync writer" : "async writer", (ggml_time_us() - t0) / 1000.0);
    }
}

bool server_prompt_cache::write_disk_job(server_prompt_disk_save_job && job, bool is_async) {
    const int64_t t_io_start = ggml_time_us();
    const auto &  toks       = job.tokens.get_tokens();
    const size_t  n_tok      = toks.size();
    const size_t  main_size  = job.main_buf.size();
    const size_t  drft_size  = job.drft_buf.size();

    const std::filesystem::path final_path(job.final_path);
    const std::filesystem::path tmp_path(job.tmp_path);

    uint64_t payload_offset = 0;
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            SRV_WRN("NVMe prefix cache: failed to open '%s' for write\n", tmp_path.string().c_str());
            return false;
        }
        const uint32_t magic    = AKVC_MAGIC;
        const uint32_t version  = AKVC_VERSION;
        const uint32_t n_u32    = (uint32_t) n_tok;
        const uint32_t nl_u32   = (uint32_t) job.lora.size();
        const uint32_t nc_u32   = (uint32_t) job.checkpoints.size();
        const uint32_t flags    = 0u;
        const uint64_t msz_u64  = main_size;
        const uint64_t dsz_u64  = drft_size;

        bool ok = akvc_write_pod(ofs, magic)        &&
                  akvc_write_pod(ofs, version)      &&
                  akvc_write_pod(ofs, job.model_fp) &&
                  akvc_write_pod(ofs, n_u32)        &&
                  akvc_write_pod(ofs, nl_u32)       &&
                  akvc_write_pod(ofs, nc_u32)       &&
                  akvc_write_pod(ofs, flags)        &&
                  akvc_write_pod(ofs, msz_u64)      &&
                  akvc_write_pod(ofs, dsz_u64)      &&
                  akvc_write_pod(ofs, job.tok_hash);
        if (ok) {
            ok = static_cast<bool>(ofs.write(reinterpret_cast<const char *>(toks.data()), n_tok * sizeof(llama_token)));
        }
        for (const auto & l : job.lora) {
            if (!ok) {
                break;
            }
            const uint32_t plen = (uint32_t) l.path.size();
            ok = akvc_write_pod(ofs, plen) &&
                 (plen == 0 || static_cast<bool>(ofs.write(l.path.data(), plen))) &&
                 akvc_write_pod(ofs, l.scale);
        }
        if (ok) {
            payload_offset = (uint64_t) ofs.tellp();
            ok = static_cast<bool>(ofs.write(reinterpret_cast<const char *>(job.main_buf.data()), main_size));
        }
        if (ok && drft_size > 0) {
            ok = static_cast<bool>(ofs.write(reinterpret_cast<const char *>(job.drft_buf.data()), drft_size));
        }
        for (const auto & ckpt : job.checkpoints) {
            if (!ok) {
                break;
            }
            const auto & cur = *ckpt;
            ok = akvc_write_pod(ofs, cur.n_tokens) &&
                 akvc_write_pod(ofs, cur.pos_min)  &&
                 akvc_write_pod(ofs, cur.pos_max)  &&
                 akvc_write_buf(ofs, cur.data_tgt) &&
                 akvc_write_buf(ofs, cur.data_dft) &&
                 akvc_write_buf(ofs, cur.data_spec);
        }
        ofs.flush();
        if (!ok || !ofs.good()) {
            ofs.close();
            std::error_code ec;
            std::filesystem::remove(tmp_path, ec);
            SRV_WRN("NVMe prefix cache: failed writing '%s'\n", tmp_path.string().c_str());
            return false;
        }
    }

    std::error_code ec;
    const uint64_t written_bytes = std::filesystem::file_size(tmp_path, ec);
    if (std::filesystem::exists(final_path, ec)) {
        std::filesystem::remove(final_path, ec);
    }
    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        SRV_WRN("NVMe prefix cache: atomic rename failed for '%s': %s\n", final_path.string().c_str(), ec.message().c_str());
        return false;
    }

    auto loras_match = [](const std::vector<server_prompt_disk_lora> & a, const std::vector<server_prompt_disk_lora> & b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i) {
            if (a[i].path != b[i].path || a[i].scale != b[i].scale) {
                return false;
            }
        }
        return true;
    };

    {
        std::lock_guard<std::mutex> lk(disk_mtx);
        // remove older strict-prefix disk entries superseded by this longer prefix
        for (auto it = disk_entries.begin(); it != disk_entries.end(); ) {
            if (it->path == job.final_path) {
                it = disk_entries.erase(it);
            } else if (loras_match(it->lora, job.lora) &&
                       it->tokens.get_common_prefix(job.tokens) == it->tokens.size()) {
                std::filesystem::remove(it->path, ec);
                it = disk_entries.erase(it);
            } else {
                ++it;
            }
        }

        server_prompt_disk_entry ent;
        ent.path           = job.final_path;
        ent.tokens         = std::move(job.tokens);
        ent.lora           = std::move(job.lora);
        ent.file_bytes     = written_bytes;
        ent.payload_offset = payload_offset;
        ent.main_size      = main_size;
        ent.drft_size      = drft_size;
        ent.n_ckpt         = (uint32_t) job.checkpoints.size();
        ent.token_hash     = job.tok_hash;
        ent.lru_tick       = ++disk_lru_clock;
        disk_entries.push_back(std::move(ent));
        evict_disk_locked();
    }

    const double dt_s = std::max(1e-6, (ggml_time_us() - t_io_start) / 1e6);
    SRV_INF("slot %d: NVMe prefix cache SAVED '%s' (%zu tokens, %.2f MiB, %zu ckpts) in %.1f ms%s (%.2f GB/s)\n",
            job.id_slot, job.fname.c_str(), n_tok, written_bytes / (1024.0 * 1024.0), job.checkpoints.size(),
            dt_s * 1000.0, is_async ? " async" : "", (written_bytes / (1024.0 * 1024.0 * 1024.0)) / dt_s);
    return true;
}

void server_prompt_cache::disk_worker_loop() {
    for (;;) {
        server_prompt_disk_save_job job;
        {
            std::unique_lock<std::mutex> lk(disk_mtx);
            disk_cv.wait(lk, [&]() {
                return disk_stop || !disk_queue.empty();
            });
            if (disk_queue.empty()) {
                if (disk_stop) {
                    break;
                }
                continue;
            }
            job = std::move(disk_queue.front());
            disk_queue.pop_front();
            disk_worker_busy   = true;
            disk_active_tokens = job.tokens.clone();
            disk_active_lora   = job.lora;
        }

        const uint64_t job_bytes = job.est_bytes;
        write_disk_job(std::move(job), true);

        {
            std::lock_guard<std::mutex> lk(disk_mtx);
            disk_pending_bytes = (disk_pending_bytes >= job_bytes) ? (disk_pending_bytes - job_bytes) : 0ull;
            disk_worker_busy   = false;
            disk_active_tokens.clear();
            disk_active_lora.clear();
        }
        disk_idle_cv.notify_all();
    }
}

bool server_prompt_cache::save_disk(const server_prompt & prompt, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    if (!disk_enabled() || prompt.tokens.empty() || prompt.tokens.has_mtmd) {
        return false;
    }
    const size_t n_tok = prompt.tokens.size();
    if (n_tok < disk_min_tokens) {
        return false;
    }

    // skip if already fully contained in an existing disk entry, active async job, or queued job with matching lora
    {
        std::lock_guard<std::mutex> lk(disk_mtx);
        for (auto it = disk_entries.begin(); it != disk_entries.end(); ++it) {
            if (disk_loras_equal(it->lora, prompt.lora) &&
                it->tokens.get_common_prefix(prompt.tokens) == n_tok) {
                it->lru_tick = ++disk_lru_clock;
                disk_entries.splice(disk_entries.end(), disk_entries, it);
                return true;
            }
        }
        if (disk_worker_busy &&
            disk_loras_equal(disk_active_lora, prompt.lora) &&
            disk_active_tokens.get_common_prefix(prompt.tokens) == n_tok) {
            return true;
        }
        for (const auto & qj : disk_queue) {
            if (disk_loras_equal(qj.lora, prompt.lora) &&
                qj.tokens.get_common_prefix(prompt.tokens) == n_tok) {
                return true;
            }
        }
    }

    const int64_t t_start = ggml_time_us();

    const size_t main_size =           llama_state_seq_get_size_ext(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
    const size_t drft_size = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
    if (main_size == 0) {
        return false;
    }

    size_t ckpt_bytes = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        ckpt_bytes += ckpt->size() + 40;
    }
    const uint64_t est_bytes = 64ull + n_tok * sizeof(llama_token) + main_size + drft_size + ckpt_bytes;
    if (disk_limit_bytes > 0 && est_bytes > disk_limit_bytes) {
        SRV_WRN("NVMe prefix cache: entry %.2f MiB exceeds disk limit %.2f MiB, skipping\n",
                est_bytes / (1024.0 * 1024.0), disk_limit_bytes / (1024.0 * 1024.0));
        return false;
    }

    // Backpressure: cap total pending host staging RAM at max(4 GiB, disk_limit/2)
    if (!disk_sync_mode) {
        const uint64_t max_pending = std::max<uint64_t>(4ull * 1024ull * 1024ull * 1024ull, disk_limit_bytes / 2ull);
        std::unique_lock<std::mutex> lk(disk_mtx);
        disk_idle_cv.wait(lk, [&]() {
            return (disk_pending_bytes + est_bytes <= max_pending) || (disk_queue.empty() && !disk_worker_busy);
        });
    }

    common_state_data main_buf;
    common_state_data drft_buf;
    try {
        main_buf.resize(main_size);
        drft_buf.resize(drft_size);
    } catch (const std::bad_alloc &) {
        SRV_WRN("%s", "NVMe prefix cache: out of host memory staging state, skipping\n");
        return false;
    }

    if (llama_state_seq_get_data_ext(ctx_tgt, main_buf.data(), main_size, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) != main_size) {
        return false;
    }
    if (ctx_dft && drft_size > 0 &&
        llama_state_seq_get_data_ext(ctx_dft, drft_buf.data(), drft_size, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) != drft_size) {
        return false;
    }

    const auto & toks  = prompt.tokens.get_tokens();
    const auto   loras = extract_disk_loras(prompt.lora);
    const uint64_t tok_hash = hash_tokens_and_loras(toks, loras);

    char fname[128];
    snprintf(fname, sizeof(fname), "akvc_%016llx_%016llx_%zu.akvc",
             (unsigned long long) disk_model_fp, (unsigned long long) tok_hash, n_tok);
    const std::filesystem::path final_path = std::filesystem::path(disk_dir) / fname;
    const std::filesystem::path tmp_path   = std::filesystem::path(disk_dir) / (std::string(fname) + ".tmp");

    server_prompt_disk_save_job job;
    job.id_slot       = id_slot;
    job.model_fp      = disk_model_fp;
    job.tok_hash      = tok_hash;
    job.est_bytes     = est_bytes;
    job.fname         = fname;
    job.final_path    = final_path.string();
    job.tmp_path      = tmp_path.string();
    job.tokens        = server_tokens(toks, false);
    job.lora          = loras;
    job.main_buf      = std::move(main_buf);
    job.drft_buf      = std::move(drft_buf);
    job.checkpoints.assign(prompt.checkpoints.begin(), prompt.checkpoints.end());
    job.t_enqueued_us = ggml_time_us();

    if (disk_sync_mode) {
        return write_disk_job(std::move(job), false);
    }

    const size_t n_ckpts = job.checkpoints.size();
    {
        std::lock_guard<std::mutex> lk(disk_mtx);
        if (!disk_worker.joinable()) {
            disk_stop   = false;
            disk_worker = std::thread(&server_prompt_cache::disk_worker_loop, this);
        }
        disk_pending_bytes += est_bytes;
        disk_queue.push_back(std::move(job));
    }
    disk_cv.notify_one();

    const double snap_ms = (ggml_time_us() - t_start) / 1000.0;
    SRV_INF("slot %d: NVMe prefix cache QUEUED '%s' (%zu tokens, ~%.2f MiB, %zu ckpts) snapshot %.1f ms (async write)\n",
            id_slot, fname, n_tok, est_bytes / (1024.0 * 1024.0), n_ckpts, snap_ms);
    return true;
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    if (!ram_enabled) {
        return nullptr;
    }
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    auto cached_ckpts = prompt.checkpoints;
    size_t checkpoints_size = 0;
    for (const auto & ckpt : cached_ckpts) {
        checkpoints_size += ckpt->size();
    }

    // If base state fits within limit_size but accumulated recurrent checkpoints push over limit_size,
    // trim intermediate checkpoints (preserving front() system-prompt anchor last) instead of dropping
    // the entire prompt cache entry and forcing full re-prefill on subsequent turns.
    if (limit_size > 0 && state_size_tgt + state_size_dft <= limit_size &&
        state_size_tgt + state_size_dft + checkpoints_size > limit_size) {
        size_t trimmed = 0;
        while (!cached_ckpts.empty() && state_size_tgt + state_size_dft + checkpoints_size > limit_size) {
            auto erase_it = (cached_ckpts.size() >= 2)
                ? std::next(cached_ckpts.begin())
                : cached_ckpts.begin();
            checkpoints_size -= (*erase_it)->size();
            cached_ckpts.erase(erase_it);
            trimmed++;
        }
        if (trimmed > 0) {
            SRV_INF(" - trimmed %zu cached context checkpoint(s) to fit --cache-ram %.3f MiB (kept %zu, total %.3f MiB)\n",
                    trimmed, limit_size / (1024.0 * 1024.0), cached_ckpts.size(),
                    (state_size_tgt + state_size_dft + checkpoints_size) / (1024.0 * 1024.0));
        }
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ std::move(cached_ckpts),
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    if (tokens_new.empty()) {
        lcp = 0;
        return states.cend();
    }

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base lcp = %d, f_keep = %.3f, f_sim = %.3f\n", lcp, f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // Rank candidates primarily by largest common prefix (lcp_cur) while guarding against
    // trashing large cached prompts (f_keep_cur >= 0.25). Break ties among cache entries
    // by higher f_keep_cur (and newer recency via >= since newer entries sit later).
    // Never replace a live slot prompt with a cache entry of equal or shorter lcp.
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);
        if (lcp_cur <= 0) {
            continue;
        }

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        const bool beats = (lcp_cur > lcp) ||
                           (it_best != states.cend() && lcp_cur == lcp && f_keep_cur >= f_keep_best);
        if (beats) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with lcp = %d, f_keep = %.3f, f_sim = %.3f\n", lcp, f_keep_best, f_sim_best);
    }

    return it_best;
}

std::list<server_prompt_disk_entry>::const_iterator server_prompt_cache::find_better_disk_locked(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_out, float & f_sim_out) const {
    f_keep_out = -1.0f;
    f_sim_out  = 0.0f;
    if (!disk_enabled() || disk_entries.empty() || tokens_new.empty()) {
        lcp = 0;
        return disk_entries.cend();
    }

    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : (int) prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    float f_sim_best  = float(lcp) / tokens_new.size();

    auto it_best = disk_entries.cend();

    for (auto it = disk_entries.cbegin(); it != disk_entries.cend(); ++it) {
        if (!disk_loras_equal(it->lora, lora_new)) {
            continue;
        }
        const int lcp_cur = (int) it->tokens.get_common_prefix(tokens_new);
        if (lcp_cur <= 0) {
            continue;
        }
        const float f_keep_cur = float(lcp_cur) / it->tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        if (f_keep_cur < 0.25f) {
            continue;
        }

        const bool beats = (lcp_cur > lcp) ||
                           (it_best != disk_entries.cend() && lcp_cur == lcp && f_keep_cur >= f_keep_best);
        if (beats) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;
            it_best     = it;
        }
    }

    if (it_best != disk_entries.cend()) {
        f_keep_out = f_keep_best;
        f_sim_out  = f_sim_best;
    }
    return it_best;
}

std::list<server_prompt_disk_entry>::const_iterator server_prompt_cache::find_better_disk(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_out, float & f_sim_out) const {
    std::lock_guard<std::mutex> lk(disk_mtx);
    return find_better_disk_locked(prompt, tokens_new, lora_new, lcp, f_keep_out, f_sim_out);
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;
    if (find_better(prompt, tokens_new, lora_new, lcp) != states.cend()) {
        return true;
    }
    if (!disk_enabled() || tokens_new.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lk(disk_mtx);
    int lcp_d = 0;
    float fk = -1.0f, fs = 0.0f;
    if (find_better_disk_locked(prompt, tokens_new, lora_new, lcp_d, fk, fs) != disk_entries.cend()) {
        return true;
    }
    if (!disk_worker_busy && disk_queue.empty()) {
        return false;
    }
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);
    const int lcp_base = is_empty ? 0 : (int) prompt.tokens.get_common_prefix(tokens_new);
    auto pending_better = [&](const server_tokens & toks, const std::vector<server_prompt_disk_lora> & loras) {
        if (toks.empty() || !disk_loras_equal(loras, lora_new)) {
            return false;
        }
        const int lcp_cur = (int) toks.get_common_prefix(tokens_new);
        if (lcp_cur <= 0) {
            return false;
        }
        const float f_keep_cur = float(lcp_cur) / toks.size();
        return f_keep_cur >= 0.25f && lcp_cur > lcp_base;
    };
    if (disk_worker_busy && pending_better(disk_active_tokens, disk_active_lora)) {
        return true;
    }
    for (const auto & qj : disk_queue) {
        if (pending_better(qj.tokens, qj.lora)) {
            return true;
        }
    }
    return false;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_ram  = 0;
    int lcp_disk = 0;
    float fk_disk = -1.0f, fs_disk = 0.0f;

    const auto it_found_ram = find_better(prompt, tokens_new, lora_new, lcp_ram);

    if (disk_enabled()) {
        // Only wait for in-flight async NVMe writes when a pending write could beat RAM L1 or when we are about to read NVMe.
        // Waiting drains the background writer so disk_entries is settled and evict_disk cannot race with ifstream.
        bool need_flush = false;
        {
            std::lock_guard<std::mutex> lk(disk_mtx);
            if (!disk_queue.empty() || disk_worker_busy) {
                auto beats_ram = [&](const server_tokens & toks, const std::vector<server_prompt_disk_lora> & loras) {
                    if (toks.empty() || !disk_loras_equal(loras, lora_new)) {
                        return false;
                    }
                    const int lcp_cur = (int) toks.get_common_prefix(tokens_new);
                    if (lcp_cur <= 0 || float(lcp_cur) / toks.size() < 0.25f) {
                        return false;
                    }
                    return it_found_ram == states.cend() || lcp_cur > lcp_ram;
                };
                if (disk_worker_busy && beats_ram(disk_active_tokens, disk_active_lora)) {
                    need_flush = true;
                }
                for (const auto & qj : disk_queue) {
                    if (need_flush || beats_ram(qj.tokens, qj.lora)) {
                        need_flush = true;
                        break;
                    }
                }
                if (!need_flush) {
                    int tmp_lcp = 0;
                    float tmp_fk = -1.0f, tmp_fs = 0.0f;
                    const auto it_d = find_better_disk_locked(prompt, tokens_new, lora_new, tmp_lcp, tmp_fk, tmp_fs);
                    if (it_d != disk_entries.cend() && (it_found_ram == states.cend() || tmp_lcp > lcp_ram)) {
                        need_flush = true;
                    }
                }
            }
        }
        if (need_flush) {
            flush_disk();
        }
    }

    // disk_worker is now guaranteed idle whenever we touch disk_entries (only main thread enqueues jobs).
    // Retry next-best disk candidate (and eventually fall back to RAM L1) if a file is corrupt/incompatible.
    while (disk_enabled()) {
        std::list<server_prompt_disk_entry>::const_iterator it_found_disk;
        bool use_disk = false;
        {
            std::lock_guard<std::mutex> lk(disk_mtx);
            it_found_disk = find_better_disk_locked(prompt, tokens_new, lora_new, lcp_disk, fk_disk, fs_disk);
            use_disk = it_found_disk != disk_entries.cend() &&
                       (it_found_ram == states.cend() || lcp_disk > lcp_ram);
        }
        if (!use_disk) {
            break;
        }

        const auto it_disk = disk_entries.erase(it_found_disk, it_found_disk);
        const std::string bad_path = it_disk->path;
        auto drop_disk_entry = [&](bool unlink_file) {
            if (unlink_file) {
                std::error_code ec;
                std::filesystem::remove(bad_path, ec);
            }
            std::lock_guard<std::mutex> lk(disk_mtx);
            disk_entries.erase(it_disk);
        };

        const int64_t t_start = ggml_time_us();

        std::ifstream ifs(it_disk->path, std::ios::binary);
        if (!ifs || !ifs.seekg((std::streamoff) it_disk->payload_offset)) {
            SRV_WRN("slot %d: NVMe prefix cache missing/unreadable '%s' - dropping index entry and retrying\n",
                    id_slot, it_disk->path.c_str());
            ifs.close();
            drop_disk_entry(false);
            continue;
        }

        uint64_t remaining = it_disk->file_bytes - it_disk->payload_offset;
        if (it_disk->main_size + it_disk->drft_size > remaining) {
            SRV_WRN("slot %d: NVMe prefix cache truncated '%s' - removing and retrying\n", id_slot, it_disk->path.c_str());
            ifs.close();
            drop_disk_entry(true);
            continue;
        }

        common_state_data main_buf;
        common_state_data drft_buf;
        try {
            main_buf.resize((size_t) it_disk->main_size);
            drft_buf.resize((size_t) it_disk->drft_size);
        } catch (const std::bad_alloc &) {
            SRV_ERR("slot %d: NVMe prefix cache OOM staging %.2f MiB - falling back to RAM cache\n",
                    id_slot, (it_disk->main_size + it_disk->drft_size) / (1024.0 * 1024.0));
            break;
        }

        if ((it_disk->main_size > 0 && !ifs.read(reinterpret_cast<char *>(main_buf.data()), it_disk->main_size)) ||
            (it_disk->drft_size > 0 && !ifs.read(reinterpret_cast<char *>(drft_buf.data()), it_disk->drft_size))) {
            SRV_WRN("slot %d: NVMe prefix cache read error '%s' - removing and retrying\n", id_slot, it_disk->path.c_str());
            ifs.close();
            drop_disk_entry(true);
            continue;
        }
        remaining -= (it_disk->main_size + it_disk->drft_size);

        std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < it_disk->n_ckpt; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1;
            const uint64_t hdr_sz = sizeof(cur.n_tokens) + sizeof(cur.pos_min) + sizeof(cur.pos_max);
            if (remaining < hdr_sz ||
                !akvc_read_pod(ifs, cur.n_tokens) ||
                !akvc_read_pod(ifs, cur.pos_min)  ||
                !akvc_read_pod(ifs, cur.pos_max)) {
                checkpoints.clear();
                break;
            }
            remaining -= hdr_sz;
            if (!akvc_read_buf(ifs, cur.data_tgt, remaining) ||
                !akvc_read_buf(ifs, cur.data_dft, remaining) ||
                !akvc_read_buf(ifs, cur.data_spec, remaining) ||
                cur.data_tgt.empty()) {
                checkpoints.clear();
                break;
            }
            checkpoints.push_back(std::move(ckpt));
            while (checkpoints.size() > (size_t) disk_max_ckpts) {
                if (disk_max_ckpts >= 2 && checkpoints.size() >= 2) {
                    checkpoints.erase(std::next(checkpoints.begin()));
                } else {
                    checkpoints.pop_front();
                }
            }
        }
        ifs.close();

        const size_t n_tgt = llama_state_seq_set_data_ext(ctx_tgt, main_buf.data(), main_buf.size(), id_slot, 0);
        if (n_tgt != main_buf.size()) {
            SRV_WRN("slot %d: NVMe prefix cache incompatible/corrupt target state '%s' (%zu/%zu bytes) - unlinking and retrying\n",
                    id_slot, it_disk->path.c_str(), n_tgt, main_buf.size());
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
            if (ctx_dft) {
                llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
            }
            drop_disk_entry(true);
            continue;
        }
        if (!drft_buf.empty()) {
            if (!ctx_dft) {
                SRV_WRN("slot %d: NVMe prefix cache '%s' contains draft state without active draft context - unlinking and retrying\n",
                        id_slot, it_disk->path.c_str());
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
                drop_disk_entry(true);
                continue;
            }
            const size_t n_dft = llama_state_seq_set_data_ext(ctx_dft, drft_buf.data(), drft_buf.size(), id_slot, 0);
            if (n_dft != drft_buf.size()) {
                SRV_WRN("slot %d: NVMe prefix cache incompatible/corrupt draft state '%s' (%zu/%zu bytes) - unlinking and retrying\n",
                        id_slot, it_disk->path.c_str(), n_dft, drft_buf.size());
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
                llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
                drop_disk_entry(true);
                continue;
            }
        }

        prompt.tokens      = it_disk->tokens.clone();
        prompt.lora        = lora_new;
        prompt.checkpoints = std::move(checkpoints);

        // refresh LRU order without deleting the persistent NVMe file
        {
            std::lock_guard<std::mutex> lk(disk_mtx);
            it_disk->lru_tick = ++disk_lru_clock;
            disk_entries.splice(disk_entries.end(), disk_entries, it_disk);
        }

        const double dt_s = std::max(1e-6, (ggml_time_us() - t_start) / 1e6);
        SRV_INF("slot %d: NVMe prefix cache HIT '%s' (lcp=%d/%zu tokens, %.2f MiB, %zu ckpts) restored in %.1f ms (%.2f GB/s)\n",
                id_slot, std::filesystem::path(it_disk->path).filename().string().c_str(),
                lcp_disk, it_disk->tokens.size(), it_disk->file_bytes / (1024.0 * 1024.0),
                prompt.checkpoints.size(), dt_s * 1000.0,
                (it_disk->file_bytes / (1024.0 * 1024.0 * 1024.0)) / dt_s);
        return true;
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found_ram, it_found_ram);
    const int lcp_best = lcp_ram;

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            states.pop_front();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
