#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <map>
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <thread>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    return cur;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

ggml_tensor * llama_adapter_cvec::ablate_tensor_for(int il) const {
    if (ablate_scale == 0.0f || il < 0 || il < ablate_layer_start || il > ablate_layer_end || (size_t) il >= ablate_tensors.size()) {
        return nullptr;
    }

    return ablate_tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_ablate_to(ggml_context * ctx, ggml_tensor * cur, int il, bool is_write) const {
    ggml_tensor * dir = ablate_tensor_for(il);
    if (dir == nullptr) {
        return cur;
    }

    // Orthogonal projection: cur <- cur - s * (cur . d) * d.
    // On residual writes (attn_out / ffn_out), use full ablate_scale (e.g. maya.ablate.scale = 1.75).
    // On accumulated residual streams (generic build_cvec fallback), clamp to <= 1.0 to avoid oscillation.
    const float s = is_write ? ablate_scale : std::min(ablate_scale, 1.0f);
    if (s == 0.0f) {
        return cur;
    }

    ggml_tensor * proj  = ggml_mul_mat(ctx, dir, cur); // [1, ne1, ne2, ne3]
    if (s != 1.0f) {
        proj = ggml_scale(ctx, proj, s);
    }
    ggml_tensor * dir_t = ggml_reshape_2d(ctx, dir, 1, dir->ne[0]); // [1, n_embd]
    ggml_tensor * delta = ggml_mul_mat(ctx, dir_t, proj);          // [n_embd, ne1, ne2, ne3]
    return ggml_sub(ctx, cur, delta);
}

bool llama_adapter_cvec::ablate_init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(ablate_tensors.empty());
    GGML_ASSERT(ablate_ctxs.empty());
    GGML_ASSERT(ablate_bufs.empty());

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ (hparams.n_layer() + 1) * ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ablate_ctxs.emplace_back(ctx);
            return ctx;
        }
        return it->second;
    };

    ablate_tensors.reserve(hparams.n_layer());
    for (size_t il = 0; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for ablation vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd, 1);
        ablate_tensors.push_back(tensor);
    }

    ablate_bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(it.second, it.first);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for ablation vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        ablate_bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::ablate_apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        float scale,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr || len == 0 || scale == 0.0f) {
        ablate_layer_start = -1;
        ablate_layer_end   = -1;
        ablate_scale       = 0.0f;
        return true;
    }

    if (n_embd != (int32_t) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: ablation vector n_embd (%d) does not match model (%u)\n", __func__, n_embd, hparams.n_embd);
        return false;
    }

    const bool shared = (len == (size_t) n_embd);
    if (!shared && len < (size_t) n_embd * hparams.n_layer()) {
        LLAMA_LOG_ERROR("%s: ablation vector length (%zu) must be %d (shared) or %zu (per-layer)\n",
                __func__, len, n_embd, (size_t) n_embd * hparams.n_layer());
        return false;
    }

    if (ablate_tensors.empty()) {
        if (!ablate_init(model)) {
            return false;
        }
    }

    ablate_layer_start = il_start < 0 ? 0 : il_start;
    ablate_layer_end   = il_end   < 0 ? (int32_t) hparams.n_layer() - 1 : std::min<int32_t>(il_end, (int32_t) hparams.n_layer() - 1);
    ablate_scale       = scale;

    std::vector<float> unit((size_t) n_embd);
    for (size_t il = 0; il < hparams.n_layer(); il++) {
        const float * src = shared ? data : (data + il * (size_t) n_embd);
        double norm2 = 0.0;
        for (int32_t j = 0; j < n_embd; ++j) {
            if (!std::isfinite(src[j])) {
                LLAMA_LOG_ERROR("%s: non-finite value in ablation vector at layer %zu\n", __func__, il);
                return false;
            }
            norm2 += (double) src[j] * (double) src[j];
        }
        if (norm2 > 0.0) {
            const float inv = (float) (1.0 / std::sqrt(norm2));
            for (int32_t j = 0; j < n_embd; ++j) {
                unit[(size_t) j] = src[j] * inv;
            }
        } else {
            std::fill(unit.begin(), unit.end(), 0.0f);
        }
        ggml_backend_tensor_set(ablate_tensors[il], unit.data(), 0, (size_t) n_embd * sizeof(float));
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        if (general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking) -> use the CPU in that case
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

                auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                if (!cpu_dev) {
                    throw std::runtime_error(format("%s: no CPU backend found", __func__));
                }
                buft = ggml_backend_dev_buffer_type(cpu_dev);

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto dev  = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

namespace {

static bool llama_lora_type_can_requant_no_imatrix(ggml_type type) {
    if (ggml_quantize_requires_imatrix(type)) {
        return false;
    }
    if (type != GGML_TYPE_F32 && ggml_get_type_traits(type)->to_float == nullptr) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static bool llama_lora_tensor_to_f32(const ggml_tensor * t, std::vector<float> & out) {
    const int64_t nelem = ggml_nelements(t);
    out.resize((size_t) nelem);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, (size_t) nelem * sizeof(float));
        return true;
    }
    const auto * traits = ggml_get_type_traits(t->type);
    if (!traits || !traits->to_float) {
        return false;
    }
    std::vector<uint8_t> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const int64_t K = t->ne[0];
    const int64_t M = nelem / K;
    const size_t row_bytes = ggml_row_size(t->type, K);
    for (int64_t m = 0; m < M; ++m) {
        traits->to_float(raw.data() + (size_t) m * row_bytes, out.data() + (size_t) m * K, K);
    }
    return true;
}

} // anonymous namespace

int32_t llama_adapter_lora_merge(llama_model * model, llama_adapter_lora * adapter, float scale, enum ggml_type dst_type) {
    if (!model || !adapter) {
        return -1;
    }
    if (scale == 0.0f || adapter->ab_map.empty()) {
        return 0;
    }
    if (!adapter->alora_invocation_tokens.empty()) {
        LLAMA_LOG_WARN("%s: skipping merge for aLoRA adapter (conditional invocation tokens must stay dynamic)\n", __func__);
        return 0;
    }
    if (dst_type != GGML_TYPE_COUNT && dst_type != GGML_TYPE_Q8_0 && dst_type != GGML_TYPE_F16) {
        LLAMA_LOG_ERROR("%s: unsupported dst_type %s (supported: inplace/COUNT, q8_0, f16)\n", __func__, ggml_type_name(dst_type));
        return -1;
    }

    const int64_t t0 = ggml_time_us();
    const size_t total_pairs = adapter->ab_map.size();
    const size_t n_threads = std::min<size_t>(16, std::max<size_t>(1, std::thread::hardware_concurrency()));

    struct merge_item {
        std::string name;
        llama_adapter_lora_weight lw;
        ggml_tensor * w;
        ggml_tensor * w_new; // nullptr when merging in-place
        ggml_type target_type;
    };

    std::vector<merge_item> items;
    items.reserve(total_pairs);
    size_t skipped_mmap = 0;
    size_t skipped_type = 0;
    size_t skipped_other = 0;

    // Pass 1: classify each adapter tensor and pick target precision
    std::map<ggml_backend_buffer_type_t, std::vector<size_t>> upgrade_by_buft;
    for (const auto & [name, lw] : adapter->ab_map) {
        if (!lw.a || !lw.b) {
            skipped_other++;
            continue;
        }
        if (name.size() >= 17 && name.compare(name.size() - 17, 17, "token_embd.weight") == 0) {
            skipped_other++;
            continue;
        }
        if (model->hdmd.weight_blocks.count(name) || model->hdmd.inverse_blocks.count(name)) {
            skipped_other++;
            continue;
        }
        if (model->has_cold_experts() && name.find("_exps.weight") != std::string::npos) {
            skipped_other++;
            continue;
        }

        ggml_tensor * w = const_cast<ggml_tensor *>(model->get_tensor(name.c_str()));
        if (!w || !w->buffer || ggml_n_dims(w) > 2 || w->ne[2] != 1 || w->ne[3] != 1) {
            skipped_other++;
            continue;
        }
        if (ggml_needs_scale(w->type)) {
            skipped_type++;
            continue;
        }
        if (w->type != GGML_TYPE_F32 && ggml_get_type_traits(w->type)->to_float == nullptr) {
            skipped_type++;
            continue;
        }

        const int64_t K = w->ne[0];
        const int64_t M = w->ne[1];
        const int64_t R = lw.a->ne[1];
        if (lw.a->ne[0] != K || lw.b->ne[0] != R || lw.b->ne[1] != M || R <= 0) {
            skipped_other++;
            continue;
        }

        ggml_type target_type = w->type;
        if (dst_type == GGML_TYPE_F16 &&
            w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16 && w->type != GGML_TYPE_BF16) {
            target_type = GGML_TYPE_F16;
        } else if (dst_type == GGML_TYPE_Q8_0 &&
                   ggml_is_quantized(w->type) && w->type != GGML_TYPE_Q8_0) {
            target_type = GGML_TYPE_Q8_0;
        }

        const bool is_upgrade = (target_type != w->type);
        if (!is_upgrade) {
            if (strcmp(ggml_backend_buffer_name(w->buffer), "CPU_Mapped") == 0) {
                skipped_mmap++;
                continue;
            }
            if (w->extra != nullptr) {
                skipped_other++;
                continue;
            }
            if (!llama_lora_type_can_requant_no_imatrix(target_type)) {
                skipped_type++;
                continue;
            }
        }

        const size_t idx = items.size();
        items.push_back({ name, lw, w, nullptr, target_type });
        if (is_upgrade) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(w->buffer);
            if (strcmp(ggml_backend_buffer_name(w->buffer), "CPU_Mapped") == 0) {
                buft = ggml_backend_cpu_buffer_type();
            }
            upgrade_by_buft[buft].push_back(idx);
        }
    }

    // Pass 2: allocate auxiliary weight buffers for precision-upgraded tensors (owned by llama_model)
    size_t upgraded_bytes = 0;
    size_t n_upgraded     = 0;
    for (auto & [buft, idxs] : upgrade_by_buft) {
        ggml_init_params gparams = {
            /*.mem_size   =*/ idxs.size() * ggml_tensor_overhead() + 4096,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_new(ggml_init(gparams));
        if (!ctx_new) {
            LLAMA_LOG_ERROR("%s: failed to create ggml context for upgraded LoRA weights\n", __func__);
            return -1;
        }
        for (size_t idx : idxs) {
            auto & it = items[idx];
            it.w_new = ggml_new_tensor_2d(ctx_new.get(), it.target_type, it.w->ne[0], it.w->ne[1]);
            ggml_set_name(it.w_new, it.w->name);
        }
        ggml_backend_buffer_ptr buf_new(ggml_backend_alloc_ctx_tensors_from_buft(ctx_new.get(), buft));
        if (!buf_new) {
            LLAMA_LOG_ERROR("%s: failed to allocate %s buffer for upgraded LoRA weights\n", __func__, ggml_backend_buft_name(buft));
            return -1;
        }
        ggml_backend_buffer_set_usage(buf_new.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        upgraded_bytes += ggml_backend_buffer_get_size(buf_new.get());
        n_upgraded     += idxs.size();
        model->add_extra_weight_buffer(std::move(ctx_new), std::move(buf_new));
    }

    // Pass 3: parallel row-streaming dequant -> add (scale * B @ A) -> requant -> upload
    std::vector<std::string> merged_names;
    merged_names.reserve(items.size());
    std::vector<float>   a_f32;
    std::vector<float>   b_f32;
    std::vector<uint8_t> raw_w;
    std::vector<uint8_t> out_w;

    for (auto & it : items) {
        ggml_tensor * w = it.w;
        const int64_t K = w->ne[0];
        const int64_t M = w->ne[1];
        const int64_t R = it.lw.a->ne[1];

        if (!llama_lora_tensor_to_f32(it.lw.a, a_f32) || !llama_lora_tensor_to_f32(it.lw.b, b_f32)) {
            skipped_type++;
            continue;
        }

        const float eff_scale    = it.lw.get_scale(adapter->alpha, scale);
        const size_t src_nbytes  = ggml_nbytes(w);
        const size_t src_row_sz  = ggml_row_size(w->type, K);
        const size_t dst_row_sz  = ggml_row_size(it.target_type, K);
        const size_t dst_nbytes  = (size_t) M * dst_row_sz;
        raw_w.resize(src_nbytes);
        out_w.resize(dst_nbytes);
        ggml_backend_tensor_get(w, raw_w.data(), 0, src_nbytes);

        ggml_quantize_init(it.target_type);
        const auto to_float    = ggml_get_type_traits(w->type)->to_float;
        const ggml_type src_tp = w->type;
        const ggml_type dst_tp = it.target_type;

        auto worker = [&](int64_t m0, int64_t m1) {
            std::vector<float> row_f32((size_t) K);
            for (int64_t m = m0; m < m1; ++m) {
                const uint8_t * src_row = raw_w.data() + (size_t) m * src_row_sz;
                if (src_tp == GGML_TYPE_F32) {
                    memcpy(row_f32.data(), src_row, (size_t) K * sizeof(float));
                } else {
                    to_float(src_row, row_f32.data(), K);
                }

                const float * b_row = b_f32.data() + (size_t) m * R;
                for (int64_t r = 0; r < R; ++r) {
                    const float s = eff_scale * b_row[r];
                    const float * a_row = a_f32.data() + (size_t) r * K;
                    for (int64_t k = 0; k < K; ++k) {
                        row_f32[(size_t) k] += s * a_row[k];
                    }
                }

                ggml_quantize_chunk(dst_tp, row_f32.data(), out_w.data() + (size_t) m * dst_row_sz, 0, 1, K, nullptr);
            }
        };

        const size_t use_threads = (M >= 64) ? std::min<size_t>(n_threads, (size_t) (M / 16)) : 1;
        if (use_threads <= 1) {
            worker(0, M);
        } else {
            std::vector<std::thread> ths;
            ths.reserve(use_threads);
            const int64_t chunk = (M + (int64_t) use_threads - 1) / (int64_t) use_threads;
            for (size_t ti = 0; ti < use_threads; ++ti) {
                const int64_t m0 = (int64_t) ti * chunk;
                const int64_t m1 = std::min<int64_t>(M, m0 + chunk);
                if (m0 < m1) {
                    ths.emplace_back(worker, m0, m1);
                }
            }
            for (auto & th : ths) {
                th.join();
            }
        }

        if (it.w_new != nullptr) {
            ggml_backend_tensor_set(it.w_new, out_w.data(), 0, dst_nbytes);
            w->type   = it.w_new->type;
            w->nb[0]  = it.w_new->nb[0];
            w->nb[1]  = it.w_new->nb[1];
            w->nb[2]  = it.w_new->nb[2];
            w->nb[3]  = it.w_new->nb[3];
            w->buffer = it.w_new->buffer;
            w->data   = it.w_new->data;
            w->extra  = it.w_new->extra;
        } else {
            ggml_backend_tensor_set(w, out_w.data(), 0, dst_nbytes);
        }
        merged_names.push_back(it.name);
    }

    for (const auto & name : merged_names) {
        adapter->ab_map.erase(name);
    }
    if (adapter->ab_map.empty()) {
        adapter->bufs.clear();
        adapter->ctxs.clear();
    }

    const double ms = (ggml_time_us() - t0) / 1000.0;
    const char * mode_name = (dst_type == GGML_TYPE_F16) ? "f16" : (dst_type == GGML_TYPE_Q8_0) ? "q8_0" : "inplace";
    LLAMA_LOG_INFO("%s: merged %zu/%zu LoRA tensors (mode=%s, upgraded=%zu [%.1f MiB], scale=%.3f) in %.1f ms (remaining runtime=%zu, skipped: mmap=%zu type=%zu other=%zu)\n",
        __func__, merged_names.size(), total_pairs, mode_name, n_upgraded, upgraded_bytes / 1024.0 / 1024.0,
        scale, ms, adapter->ab_map.size(), skipped_mmap, skipped_type, skipped_other);

    return (int32_t) merged_names.size();
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}
