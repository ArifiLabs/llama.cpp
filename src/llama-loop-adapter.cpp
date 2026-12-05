#include "llama-loop-adapter.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kMaxLoraRank = 256;

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float>   data;
};

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char * p   = nullptr;
    const char * end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
            ++p;
        }
    }

    bool parse_str(std::string & out) {
        skip_ws();
        if (p >= end || *p != '"') {
            return false;
        }
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) {
                    return false;
                }
                switch (*p) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(*p);   break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') {
            return false;
        }
        ++p;
        return true;
    }

    bool parse_val(JsonVal & out) {
        skip_ws();
        if (p >= end) {
            return false;
        }
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') {
                ++p;
                return true;
            }
            for (;;) {
                std::string k;
                if (!parse_str(k)) {
                    return false;
                }
                skip_ws();
                if (p >= end || *p != ':') {
                    return false;
                }
                ++p;
                JsonVal v;
                if (!parse_val(v)) {
                    return false;
                }
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') {
                    ++p;
                    continue;
                }
                if (p < end && *p == '}') {
                    ++p;
                    return true;
                }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') {
                ++p;
                return true;
            }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) {
                    return false;
                }
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') {
                    ++p;
                    continue;
                }
                if (p < end && *p == ']') {
                    ++p;
                    return true;
                }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool;
            out.b    = true;
            p += 4;
            return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool;
            out.b    = false;
            p += 5;
            return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull;
            p += 4;
            return true;
        }
        char * ep = nullptr;
        out.type  = JsonVal::kNum;
        out.num   = std::strtod(p, &ep);
        if (ep == p) {
            return false;
        }
        p = ep;
        return true;
    }
};

bool parse_json(const std::string & text, JsonVal & root) {
    JsonParser jp{ text.data(), text.data() + text.size() };
    return jp.parse_val(root);
}

void load_safetensors_cpu(const std::string & path, std::map<std::string, HostTensor> & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("loop_adapter: cannot open " + path);
    }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char *>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        throw std::runtime_error("loop_adapter: invalid safetensors header length in " + path);
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) {
        throw std::runtime_error("loop_adapter: truncated safetensors header in " + path);
    }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        throw std::runtime_error("loop_adapter: failed to parse safetensors JSON header in " + path);
    }

    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;

    for (const auto & [name, val] : root.obj) {
        if (name == "__metadata__" || val.type != JsonVal::kObj) {
            continue;
        }
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            throw std::runtime_error("loop_adapter: malformed tensor entry '" + name + "'");
        }
        const std::string & dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) {
            throw std::runtime_error("loop_adapter: invalid offsets for " + name);
        }
        const uint64_t nbytes = off1 - off0;

        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto & d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }

        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) nbytes);
        if (!f) {
            throw std::runtime_error("loop_adapter: truncated tensor data for " + name);
        }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) {
                throw std::runtime_error("loop_adapter: F32 byte size mismatch for " + name);
            }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) {
                throw std::runtime_error("loop_adapter: BF16 byte size mismatch for " + name);
            }
            const auto * src = reinterpret_cast<const ggml_bf16_t *>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) {
                ht.data[i] = ggml_bf16_to_fp32(src[i]);
            }
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) {
                throw std::runtime_error("loop_adapter: F16 byte size mismatch for " + name);
            }
            const auto * src = reinterpret_cast<const ggml_fp16_t *>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) {
                ht.data[i] = ggml_fp16_to_fp32(src[i]);
            }
        } else {
            throw std::runtime_error("loop_adapter: unsupported dtype '" + dtype + "' for " + name);
        }
        out.emplace(name, std::move(ht));
    }
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) {
        cap = std::min(cap, max_slot);
    }
    return std::max(0, std::min(idx, cap));
}

const char * target_suffix(llama_loop_target t) {
    switch (t) {
        case LLAMA_LOOP_TARGET_GDN_QKV:  return "linear_attn.in_proj_qkv";
        case LLAMA_LOOP_TARGET_GDN_Z:    return "linear_attn.in_proj_z";
        case LLAMA_LOOP_TARGET_GDN_A:    return "linear_attn.in_proj_a";
        case LLAMA_LOOP_TARGET_GDN_B:    return "linear_attn.in_proj_b";
        case LLAMA_LOOP_TARGET_GDN_OUT:  return "linear_attn.out_proj";
        case LLAMA_LOOP_TARGET_QSA_Q:    return "self_attn.q_proj";
        case LLAMA_LOOP_TARGET_QSA_K:    return "self_attn.k_proj";
        case LLAMA_LOOP_TARGET_QSA_V:    return "self_attn.v_proj";
        case LLAMA_LOOP_TARGET_QSA_O:    return "self_attn.o_proj";
        case LLAMA_LOOP_TARGET_MOE_GATE: return "mlp.gate";
        case LLAMA_LOOP_TARGET_SH_GATE:  return "mlp.shared_expert.gate_proj";
        case LLAMA_LOOP_TARGET_SH_UP:    return "mlp.shared_expert.up_proj";
        case LLAMA_LOOP_TARGET_SH_DOWN:  return "mlp.shared_expert.down_proj";
        case LLAMA_LOOP_TARGET_MLP_GATE: return "mlp.gate_proj";
        case LLAMA_LOOP_TARGET_MLP_UP:   return "mlp.up_proj";
        case LLAMA_LOOP_TARGET_MLP_DOWN: return "mlp.down_proj";
        default: return "";
    }
}

struct PendingUpload {
    ggml_tensor *      tensor   = nullptr;
    std::vector<float> data;
    ggml_type          dst_type = GGML_TYPE_F32;
};

struct BuftAllocator {
    struct BuftCmp {
        bool operator()(const ggml_backend_buffer_type_t & a, const ggml_backend_buffer_type_t & b) const {
            return std::strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };

    const llama_model & model;
    std::map<ggml_backend_buffer_type_t, ggml_context *, BuftCmp> ctx_map;
    std::vector<PendingUpload> uploads;
    size_t    max_tensors = 2048;
    ggml_type mat_type    = GGML_TYPE_F32;

    BuftAllocator(const llama_model & m, size_t max_t, ggml_type use_mat_type)
        : model(m), max_tensors(max_t), mat_type(use_mat_type) {}

    ggml_context * ctx_for_layer(int il) {
        ggml_backend_dev_t dev = model.dev_layer(il);
        ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second;
        }
        ggml_init_params p = {
            /*.mem_size   =*/ max_tensors * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(p);
        if (!ctx) {
            throw std::runtime_error("loop_adapter: ggml_init failed");
        }
        ctx_map.emplace(buft, ctx);
        return ctx;
    }

    ggml_tensor * add_2d(int il, int64_t ne0, int64_t ne1, const std::string & name, std::vector<float> data, bool is_mat = false) {
        GGML_ASSERT((int64_t) data.size() == ne0 * ne1);
        ggml_type dtype = GGML_TYPE_F32;
        if (is_mat) {
            if (mat_type == GGML_TYPE_Q8_0) {
                dtype = (ne0 % 32 == 0) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            } else {
                dtype = mat_type;
            }
        }
        ggml_context * ctx = ctx_for_layer(il);
        ggml_tensor * t = ggml_new_tensor_2d(ctx, dtype, ne0, ne1);
        ggml_set_name(t, name.c_str());
        uploads.push_back({ t, std::move(data), dtype });
        return t;
    }

    ggml_tensor * add_3d(int il, int64_t ne0, int64_t ne1, int64_t ne2, const std::string & name, std::vector<float> data, bool is_mat = false) {
        GGML_ASSERT((int64_t) data.size() == ne0 * ne1 * ne2);
        ggml_type dtype = GGML_TYPE_F32;
        if (is_mat) {
            if (mat_type == GGML_TYPE_Q8_0) {
                dtype = (ne0 % 32 == 0) ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
            } else {
                dtype = mat_type;
            }
        }
        ggml_context * ctx = ctx_for_layer(il);
        ggml_tensor * t = ggml_new_tensor_3d(ctx, dtype, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        uploads.push_back({ t, std::move(data), dtype });
        return t;
    }

    void finalize(llama_loop_adapter & la) {
        size_t total_bytes = 0;
        for (auto & [buft, ctx] : ctx_map) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
            if (!buf) {
                throw std::runtime_error(std::string("loop_adapter: failed to allocate buffer on ") +
                                         ggml_backend_buft_name(buft));
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            total_bytes += ggml_backend_buffer_get_size(buf);
            la.ctxs.push_back(ctx);
            la.bufs.push_back(buf);
        }
        ctx_map.clear();

        std::vector<ggml_fp16_t> tmp16;
        std::vector<uint8_t>     tmpq;
        for (auto & u : uploads) {
            if (u.dst_type == GGML_TYPE_Q8_0) {
                const size_t nbytes = ggml_nbytes(u.tensor);
                tmpq.resize(nbytes);
                ggml_quantize_chunk(GGML_TYPE_Q8_0, u.data.data(), tmpq.data(), 0, ggml_nrows(u.tensor), u.tensor->ne[0], nullptr);
                ggml_backend_tensor_set(u.tensor, tmpq.data(), 0, nbytes);
            } else if (u.dst_type == GGML_TYPE_F16) {
                tmp16.resize(u.data.size());
                ggml_fp32_to_fp16_row(u.data.data(), tmp16.data(), (int64_t) u.data.size());
                ggml_backend_tensor_set(u.tensor, tmp16.data(), 0, tmp16.size() * sizeof(ggml_fp16_t));
            } else {
                ggml_backend_tensor_set(u.tensor, u.data.data(), 0, u.data.size() * sizeof(float));
            }
        }
        uploads.clear();

        const char * mode_str = mat_type == GGML_TYPE_Q8_0 ? "Q8_0-mat/F32-vec" :
                                mat_type == GGML_TYPE_F16  ? "F16-mat/F32-vec"  : "FP32";
        LLAMA_LOG_INFO("%s: uploaded %.2f MiB of %s loop adapter weights\n",
                __func__, (double) total_bytes / (1024.0 * 1024.0), mode_str);
    }

    ~BuftAllocator() {
        for (auto & [_, ctx] : ctx_map) {
            ggml_free(ctx);
        }
    }
};

} // namespace

llama_loop_adapter::~llama_loop_adapter() {
    for (ggml_backend_buffer_t b : bufs) {
        if (b) {
            ggml_backend_buffer_free(b);
        }
    }
    for (ggml_context * c : ctxs) {
        if (c) {
            ggml_free(c);
        }
    }
}

const llama_loop_lora_pair * llama_loop_adapter::lora(int pass, int il_phys, llama_loop_target target) const {
    if (!active()) {
        return nullptr;
    }
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LLAMA_LOOP_TARGET_COUNT) {
        return nullptr;
    }
    if (pass >= 1 && pass < num_passes && il_phys >= core_start && il_phys < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (il_phys - core_start)) *
                (size_t) LLAMA_LOOP_TARGET_COUNT +
            (size_t) ti;
        if (idx < core_loras.size() && core_loras[idx].valid()) {
            return &core_loras[idx];
        }
        return nullptr;
    }
    if (pass == 0 && il_phys >= core_end && il_phys < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (il_phys - core_end) * (size_t) LLAMA_LOOP_TARGET_COUNT + (size_t) ti;
        if (idx < coda_loras.size() && coda_loras[idx].valid()) {
            return &coda_loras[idx];
        }
        return nullptr;
    }
    return nullptr;
}

static std::vector<float> transpose_2d(const std::vector<float> & src, int64_t rows, int64_t cols, float scale = 1.0f) {
    GGML_ASSERT((int64_t) src.size() == rows * cols);
    std::vector<float> dst((size_t) (rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            dst[(size_t) (c * rows + r)] = src[(size_t) (r * cols + c)] * scale;
        }
    }
    return dst;
}

static std::unique_ptr<llama_loop_adapter> load_sushi_dsv41_loop(
        const llama_model & model,
        const std::string & input_path,
        int                 num_passes,
        float               cd_omega) {
    std::string dir = input_path;
    while (!dir.empty() && (dir.back() == '/' || dir.back() == '\\')) {
        dir.pop_back();
    }
    const std::string lj_suffix = "loop.json";
    if (dir.size() >= lj_suffix.size() && dir.compare(dir.size() - lj_suffix.size(), lj_suffix.size(), lj_suffix) == 0) {
        const size_t sep = dir.find_last_of("/\\");
        dir = (sep == std::string::npos) ? "." : dir.substr(0, sep);
    }

    const std::string meta_path = dir + "/loop.json";
    std::ifstream jf(meta_path);
    if (!jf) {
        throw std::runtime_error("loop_adapter: cannot open " + meta_path + " (expected sushi-dsv41-loop-v1 export dir)");
    }
    std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    JsonVal jroot;
    if (!parse_json(jtxt, jroot) || jroot.type != JsonVal::kObj) {
        throw std::runtime_error("loop_adapter: failed to parse " + meta_path);
    }

    auto la = std::make_unique<llama_loop_adapter>();
    la->num_passes = num_passes;
    la->cd_omega   = cd_omega;
    la->n_layers   = model.hparams.n_layer();
    la->n_embd     = model.hparams.n_embd;
    la->hc         = model.hparams.dsv4_hc_mult;
    la->hc_dim     = la->n_embd * la->hc;
    la->ckpt_path  = dir;
    la->mode       = "sushi-dsv41-loop-v1";
    la->we.per_stream = true;

    if (const char * ref_env = std::getenv("LLAMA_LOOP_CD_REF"); ref_env && std::strcmp(ref_env, "first") == 0) {
        la->cd_ref_first = true;
    }

    int trained_passes = 3;
    float lora_scale   = 2.0f;
    if (auto it = jroot.obj.find("core"); it != jroot.obj.end() && it->second.type == JsonVal::kArr && it->second.arr.size() == 2) {
        la->core_start = (int) it->second.arr[0].num;
        la->core_end   = (int) it->second.arr[1].num;
    } else {
        la->core_start = 24;
        la->core_end   = 36;
    }
    if (auto it = jroot.obj.find("coda"); it != jroot.obj.end() && it->second.type == JsonVal::kArr) {
        la->coda_lora_layers = (int) it->second.arr.size();
    } else {
        la->coda_lora_layers = (int) (la->n_layers - la->core_end);
    }
    if (auto it = jroot.obj.find("passes"); it != jroot.obj.end() && it->second.type == JsonVal::kNum) {
        trained_passes = (int) it->second.num;
    }
    if (auto it = jroot.obj.find("lora_scale"); it != jroot.obj.end() && it->second.type == JsonVal::kNum) {
        lora_scale = (float) it->second.num;
    }
    la->t_max = trained_passes;

    if (la->core_start < 0 || la->core_end <= la->core_start || la->core_end > la->n_layers) {
        throw std::runtime_error("loop_adapter: invalid core range for deepseek41");
    }
    for (int il = la->core_start; il < la->core_end; ++il) {
        if (model.hparams.dsv41_kv_src[il] == il) {
            throw std::runtime_error("loop_adapter: deepseek41 core layer " + std::to_string(il) + " cannot be a kv_source layer");
        }
    }

    const int extra_p  = la->num_passes - 1;
    const int core_len = la->core_len();
    const int n_coda   = std::max(0, std::min(la->coda_lora_layers, (int) (la->n_layers - la->core_end)));
    la->coda_lora_layers = n_coda;

    std::map<std::string, HostTensor> entry_tensors;
    load_safetensors_cpu(dir + "/entry.safetensors", entry_tensors);

    const char * q8_env  = std::getenv("GGML_ARIFI_LOOP_ADAPTER_Q8");
    const char * f16_env = std::getenv("GGML_ARIFI_LOOP_ADAPTER_F16");
    const ggml_type mat_type = (q8_env  && std::atoi(q8_env)  != 0) ? GGML_TYPE_Q8_0 :
                               (f16_env && std::atoi(f16_env) != 0) ? GGML_TYPE_F16  : GGML_TYPE_F32;

    const size_t max_tensors = (size_t) (extra_p * 6 + (core_len + n_coda) * 20 + 64);
    BuftAllocator alloc(model, max_tensors, mat_type);

    // 1. Per-pass WorkspaceEntry (entry.p{slot}.{gs,gm,a,b})
    la->we.gs_eff.resize((size_t) extra_p, nullptr);
    la->we.gm_eff.resize((size_t) extra_p, nullptr);
    la->we.entry_a_pass.resize((size_t) extra_p, nullptr);
    la->we.entry_b_pass.resize((size_t) extra_p, nullptr);
    la->we.entry_is_zero.resize((size_t) extra_p, false);

    auto req_from = [](const std::map<std::string, HostTensor> & m, const std::string & name) -> const HostTensor & {
        auto it = m.find(name);
        if (it == m.end()) {
            throw std::runtime_error("loop_adapter: missing tensor '" + name + "'");
        }
        return it->second;
    };

    for (int p = 1; p < la->num_passes; ++p) {
        const int p_idx = p - 1;
        const int slot  = std::min(p, std::max(1, trained_passes - 1));
        const std::string pfx = "entry.p" + std::to_string(slot) + ".";

        const auto & gs_t = req_from(entry_tensors, pfx + "gs");
        const auto & gm_t = req_from(entry_tensors, pfx + "gm");
        const auto & a_t  = req_from(entry_tensors, pfx + "a");
        const auto & b_t  = req_from(entry_tensors, pfx + "b");

        if (gs_t.shape.size() != 2 || gs_t.shape[0] != la->hc || gs_t.shape[1] != la->n_embd ||
            gm_t.shape.size() != 2 || gm_t.shape[0] != la->hc || gm_t.shape[1] != la->n_embd ||
            a_t.shape.size()  != 2 || a_t.shape[0]  != 2 * la->n_embd ||
            b_t.shape.size()  != 2 || b_t.shape[0]  != a_t.shape[1] || b_t.shape[1] != la->n_embd) {
            throw std::runtime_error("loop_adapter: dsv41 entry tensor shape mismatch at " + pfx);
        }
        const int64_t er = a_t.shape[1];
        la->entry_rank = (int) er;

        bool all_zero = true;
        std::vector<float> gs_tanh(gs_t.data.size());
        for (size_t i = 0; i < gs_t.data.size(); ++i) {
            if (gs_t.data[i] != 0.0f || gm_t.data[i] != 0.0f) {
                all_zero = false;
            }
            gs_tanh[i] = std::tanh(gs_t.data[i]);
        }
        la->we.entry_is_zero[(size_t) p_idx] = all_zero;

        const int il_we = la->core_start;
        la->we.gs_eff[(size_t) p_idx]       = alloc.add_2d(il_we, la->n_embd, la->hc, "loop.we.gs_p" + std::to_string(p), std::move(gs_tanh));
        la->we.gm_eff[(size_t) p_idx]       = alloc.add_2d(il_we, la->n_embd, la->hc, "loop.we.gm_p" + std::to_string(p), gm_t.data);
        la->we.entry_a_pass[(size_t) p_idx] = alloc.add_2d(il_we, 2 * la->n_embd, er, "loop.we.a_p" + std::to_string(p), transpose_2d(a_t.data, 2 * la->n_embd, er), true);
        la->we.entry_b_pass[(size_t) p_idx] = alloc.add_2d(il_we, er, la->n_embd, "loop.we.b_p" + std::to_string(p), transpose_2d(b_t.data, er, la->n_embd), true);
    }

    // 2. Helper to load one sushi adapter.safetensors layer (blocks.{il}.*)
    const int64_t o_groups = model.hparams.dsv4_o_group_count;
    struct Dsv41TargetMap {
        llama_loop_target tgt;
        const char *      suffix;
    };
    static const Dsv41TargetMap kTargets2D[] = {
        { LLAMA_LOOP_TARGET_DSV41_WQ_A, "attn.linears.wq_a"        },
        { LLAMA_LOOP_TARGET_DSV41_WQ_B, "attn.linears.wq_b"        },
        { LLAMA_LOOP_TARGET_DSV41_WKV,  "attn.linears.wkv"         },
        { LLAMA_LOOP_TARGET_DSV41_WO_B, "attn.linears.wo_b"        },
        { LLAMA_LOOP_TARGET_SH_GATE,    "ffn.shared_experts.w1"    },
        { LLAMA_LOOP_TARGET_SH_DOWN,    "ffn.shared_experts.w2"    },
        { LLAMA_LOOP_TARGET_SH_UP,      "ffn.shared_experts.w3"    },
    };

    int total_hooks = 0;
    auto load_layer_loras = [&](const std::map<std::string, HostTensor> & m, int il_phys, const std::string & tag_pfx,
                                llama_loop_lora_pair * dst_row) {
        const std::string bp = "blocks." + std::to_string(il_phys) + ".";
        for (const auto & tm : kTargets2D) {
            auto ita = m.find(bp + tm.suffix + ".lora_a");
            auto itb = m.find(bp + tm.suffix + ".lora_b");
            if (ita == m.end() || itb == m.end()) {
                continue;
            }
            const auto & ta = ita->second;
            const auto & tb = itb->second;
            if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[1] != tb.shape[0]) {
                throw std::runtime_error("loop_adapter: dsv41 LoRA shape mismatch for " + bp + tm.suffix);
            }
            const int64_t in_dim  = ta.shape[0];
            const int64_t rank    = ta.shape[1];
            const int64_t out_dim = tb.shape[1];
            const std::string tag = tag_pfx + ".t" + std::to_string((int) tm.tgt);
            auto & lp = dst_row[(int) tm.tgt];
            lp.a       = alloc.add_2d(il_phys, in_dim, rank, tag + ".a", transpose_2d(ta.data, in_dim, rank), true);
            lp.b_eff   = alloc.add_2d(il_phys, rank, out_dim, tag + ".b", transpose_2d(tb.data, rank, out_dim, lora_scale), true);
            lp.in_dim  = (int) in_dim;
            lp.out_dim = (int) out_dim;
            lp.rank    = (int) rank;
            ++total_hooks;
        }

        // Grouped wo_a (g0..g{o_groups-1}) -> stacked 3D [group_in, rank, o_groups] and [rank, group_out, o_groups]
        auto it0a = m.find(bp + "attn.linears.wo_a.g0.lora_a");
        auto it0b = m.find(bp + "attn.linears.wo_a.g0.lora_b");
        if (it0a != m.end() && it0b != m.end()) {
            const int64_t g_in  = it0a->second.shape[0];
            const int64_t rank  = it0a->second.shape[1];
            const int64_t g_out = it0b->second.shape[1];
            std::vector<float> all_a;
            std::vector<float> all_b;
            all_a.reserve((size_t) (o_groups * g_in * rank));
            all_b.reserve((size_t) (o_groups * rank * g_out));
            for (int64_t g = 0; g < o_groups; ++g) {
                const std::string gp = bp + "attn.linears.wo_a.g" + std::to_string(g);
                const auto & ga = req_from(m, gp + ".lora_a");
                const auto & gb = req_from(m, gp + ".lora_b");
                if (ga.shape.size() != 2 || gb.shape.size() != 2 ||
                    ga.shape[0] != g_in || ga.shape[1] != rank || gb.shape[0] != rank || gb.shape[1] != g_out) {
                    throw std::runtime_error("loop_adapter: dsv41 wo_a group shape mismatch for " + gp);
                }
                auto ta_t = transpose_2d(ga.data, g_in, rank);
                auto tb_t = transpose_2d(gb.data, rank, g_out, lora_scale);
                all_a.insert(all_a.end(), ta_t.begin(), ta_t.end());
                all_b.insert(all_b.end(), tb_t.begin(), tb_t.end());
            }
            auto & lp = dst_row[(int) LLAMA_LOOP_TARGET_DSV41_WO_A];
            const std::string tag = tag_pfx + ".wo_a";
            lp.a       = alloc.add_3d(il_phys, g_in, rank, o_groups, tag + ".a", std::move(all_a), true);
            lp.b_eff   = alloc.add_3d(il_phys, rank, g_out, o_groups, tag + ".b", std::move(all_b), true);
            lp.in_dim  = (int) g_in;
            lp.out_dim = (int) g_out;
            lp.rank    = (int) rank;
            ++total_hooks;
        }
    };

    const size_t n_tgt = (size_t) LLAMA_LOOP_TARGET_COUNT;
    la->core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    {
        std::map<std::string, HostTensor> core_tensors;
        load_safetensors_cpu(dir + "/core/adapter.safetensors", core_tensors);
        for (int i = 0; i < core_len; ++i) {
            const int il_phys = la->core_start + i;
            llama_loop_lora_pair * row0 = &la->core_loras[(size_t) i * n_tgt];
            load_layer_loras(core_tensors, il_phys, "loop.dsv41.c" + std::to_string(il_phys), row0);
            // Share identical core LoRA tensors across all extra passes p = 1 .. T-1
            for (int p = 2; p < la->num_passes; ++p) {
                llama_loop_lora_pair * rowp = &la->core_loras[((size_t) (p - 1) * (size_t) core_len + (size_t) i) * n_tgt];
                std::copy(row0, row0 + n_tgt, rowp);
            }
        }
    }

    la->coda_loras.resize((size_t) n_coda * n_tgt);
    if (n_coda > 0) {
        std::map<std::string, HostTensor> coda_tensors;
        load_safetensors_cpu(dir + "/coda/adapter.safetensors", coda_tensors);
        for (int j = 0; j < n_coda; ++j) {
            const int il_phys = la->core_end + j;
            load_layer_loras(coda_tensors, il_phys, "loop.dsv41.coda" + std::to_string(il_phys),
                    &la->coda_loras[(size_t) j * n_tgt]);
        }
    }

    alloc.finalize(*la);
    la->total_lora_hooks = total_hooks;

    LLAMA_LOG_INFO("%s: loaded sushi-dsv41-loop-v1 '%s' (T=%d trained=%d core=[%d,%d) coda=%d scale=%.2f hooks=%d cd_omega=%.3f cd_ref=%s extra_mem_layers=%u)\n",
            __func__, dir.c_str(), la->num_passes, trained_passes, la->core_start, la->core_end,
            la->coda_lora_layers, lora_scale, la->total_lora_hooks,
            la->cd_omega, la->cd_ref_first ? "first" : "prev", la->extra_layers());

    return la;
}

static std::unique_ptr<llama_loop_adapter> load_mlx_qwen4_loop(
        const llama_model & model,
        const std::string & st_path,
        const JsonVal     & jroot,
        int                 num_passes,
        float               cd_omega) {
    if (model.arch != LLM_ARCH_QWEN4EXP) {
        throw std::runtime_error("loop_adapter: mlx_serve_looped_qwen4_exp_v1 requires a qwen4exp model");
    }

    auto la = std::make_unique<llama_loop_adapter>();
    la->num_passes       = num_passes;
    la->cd_omega         = cd_omega;
    la->n_layers         = model.hparams.n_layer();
    la->n_embd           = model.hparams.n_embd;
    la->hc               = model.hparams.dsv4_hc_mult;
    la->hc_dim           = la->n_embd * la->hc;
    la->ckpt_path        = st_path;
    la->core_start       = 12;
    la->core_end         = 28;
    la->coda_lora_layers = 0;
    la->t_max            = 3;
    la->cd_ref_first     = true;
    la->mode             = "gated_workspace_v4";

    bool sushi_compat = false;
    int  hc_json      = (int) la->hc;
    int  hidden_json  = (int) la->n_embd;

    auto get_int = [&](const char * k, int & dst) {
        auto it = jroot.obj.find(k);
        if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) {
            dst = (int) it->second.num;
        }
    };
    auto get_bool = [&](const char * k, bool & dst) {
        auto it = jroot.obj.find(k);
        if (it != jroot.obj.end() && it->second.type == JsonVal::kBool) {
            dst = it->second.b;
        }
    };
    auto get_str = [&](const char * k, std::string & dst) {
        auto it = jroot.obj.find(k);
        if (it != jroot.obj.end() && it->second.type == JsonVal::kStr) {
            dst = it->second.str;
        }
    };

    get_int("core_start", la->core_start);
    get_int("core_end", la->core_end);
    get_int("coda_lora_layers", la->coda_lora_layers);
    get_int("max_trained_passes", la->t_max);
    get_int("hc_count", hc_json);
    get_int("hidden_size", hidden_json);
    get_bool("delta_rms_match", la->delta_rms_match);
    get_bool("sushi_compat", sushi_compat);

    std::string cd_ref = "first";
    get_str("loop_cd_ref", cd_ref);
    la->cd_ref_first = (cd_ref == "first");

    if (hc_json != (int) la->hc || hidden_json != (int) la->n_embd) {
        throw std::runtime_error("loop_adapter: mlx_serve_looped_qwen4_exp_v1 shape mismatch (model hc=" +
                std::to_string(la->hc) + " n_embd=" + std::to_string(la->n_embd) +
                ", adapter hc=" + std::to_string(hc_json) + " hidden=" + std::to_string(hidden_json) + ")");
    }
    if (la->core_start < 0 || la->core_end <= la->core_start || la->core_end > la->n_layers) {
        throw std::runtime_error("loop_adapter: invalid core range [" + std::to_string(la->core_start) + ", " +
                std::to_string(la->core_end) + ") for n_layers=" + std::to_string(la->n_layers));
    }

    std::vector<int> mixer_layers;
    auto it_ml = jroot.obj.find("mixer_layers");
    if (it_ml != jroot.obj.end() && it_ml->second.type == JsonVal::kArr) {
        for (const auto & v : it_ml->second.arr) {
            if (v.type == JsonVal::kNum) {
                mixer_layers.push_back((int) v.num);
            }
        }
    }

    std::map<std::string, HostTensor> tensors;
    load_safetensors_cpu(st_path, tensors);

    auto req = [&](const std::string & name) -> const HostTensor & {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("loop_adapter: missing tensor '" + name + "' in " + st_path);
        }
        return it->second;
    };

    const int extra_p        = la->num_passes - 1;
    const int core_len       = la->core_len();
    const int trained_passes = std::max(2, la->t_max);

    const size_t max_tensors =
        (size_t) (16 + extra_p * 2) +
        mixer_layers.size() * (size_t) (4 + 2 * extra_p) + 32u;

    const char * q8_env  = std::getenv("GGML_ARIFI_LOOP_ADAPTER_Q8");
    const char * f16_env = std::getenv("GGML_ARIFI_LOOP_ADAPTER_F16");
    const ggml_type mat_type = (q8_env  && std::atoi(q8_env)  != 0) ? GGML_TYPE_Q8_0 :
                               (f16_env && std::atoi(f16_env) != 0) ? GGML_TYPE_F16  : GGML_TYPE_F32;

    BuftAllocator alloc(model, max_tensors, mat_type);

    // 1. HCWorkspaceEntry (placed on core_start device)
    {
        const auto & ns_w = req("workspace_entry.norm_s.weight");
        const auto & na_w = req("workspace_entry.norm_a.weight");
        const auto & ea   = req("workspace_entry.entry_a_t");
        const auto & eb   = req("workspace_entry.entry_b_t");

        if ((int64_t) ns_w.data.size() != la->hc_dim || (int64_t) na_w.data.size() != la->hc_dim ||
            ea.shape.size() != 2 || ea.shape[0] != 2 * la->hc_dim ||
            eb.shape.size() != 2 || eb.shape[0] != ea.shape[1] || eb.shape[1] != la->hc_dim) {
            throw std::runtime_error("loop_adapter: mlx qwen4 workspace_entry tensor shape mismatch");
        }
        const int64_t er = ea.shape[1];
        la->entry_rank = (int) er;
        if (la->entry_rank <= 0 || la->entry_rank > kMaxLoraRank) {
            throw std::runtime_error("loop_adapter: unsupported workspace_entry rank");
        }

        const int il_we = la->core_start;
        la->we.norm_s_w = alloc.add_2d(il_we, la->n_embd, la->hc, "loop.we.norm_s", ns_w.data);
        la->we.norm_a_w = alloc.add_2d(il_we, la->n_embd, la->hc, "loop.we.norm_a", na_w.data);
        la->we.entry_a  = alloc.add_2d(il_we, 2 * la->hc_dim, er, "loop.we.entry_a",
                transpose_2d(ea.data, 2 * la->hc_dim, er), true);
        la->we.entry_b  = alloc.add_2d(il_we, er, la->hc_dim, "loop.we.entry_b",
                transpose_2d(eb.data, er, la->hc_dim), true);

        la->we.gs_eff.resize((size_t) extra_p, nullptr);
        la->we.gm_eff.resize((size_t) extra_p, nullptr);

        for (int p = 1; p < la->num_passes; ++p) {
            const int p_idx = p - 1;
            const int slot  = std::min(p, trained_passes - 1);
            const std::string pfx = "pass." + std::to_string(slot) + ".workspace_entry.";

            std::vector<float> gs;
            auto it_gst = tensors.find(pfx + "gs_tanh");
            if (it_gst != tensors.end()) {
                gs = it_gst->second.data;
            } else {
                gs = req(pfx + "gs").data;
                for (float & v : gs) { v = std::tanh(v); }
            }

            std::vector<float> gm;
            auto it_gmt = tensors.find(pfx + "gm_tanh");
            if (la->delta_rms_match && it_gmt != tensors.end()) {
                gm = it_gmt->second.data;
            } else {
                gm = req(pfx + "gm").data;
                if (la->delta_rms_match && !sushi_compat) {
                    for (float & v : gm) { v = std::tanh(v); }
                }
            }

            if ((int64_t) gs.size() != la->hc_dim || (int64_t) gm.size() != la->hc_dim) {
                throw std::runtime_error("loop_adapter: mlx qwen4 workspace_entry gate shape mismatch at " + pfx);
            }

            la->we.gs_eff[(size_t) p_idx] = alloc.add_2d(il_we, la->n_embd, la->hc,
                    "loop.we.gs_p" + std::to_string(p), std::move(gs));
            la->we.gm_eff[(size_t) p_idx] = alloc.add_2d(il_we, la->n_embd, la->hc,
                    "loop.we.gm_p" + std::to_string(p), std::move(gm));
        }
    }

    // 2. Sparse HCCrossPassMixers on mixer_layers (e.g. [15, 19, 23, 27])
    la->mixers.resize((size_t) core_len);
    for (int il_phys : mixer_layers) {
        if (il_phys < la->core_start || il_phys >= la->core_end) {
            throw std::runtime_error("loop_adapter: mixer_layer " + std::to_string(il_phys) + " outside core range");
        }
        const int step = il_phys - la->core_start;
        const std::string mpfx = "mixer." + std::to_string(il_phys) + ".";
        const auto & nw = req(mpfx + "norm.weight");
        const auto & ma = req(mpfx + "mix_a_t");
        const auto & mb = req(mpfx + "mix_b_t");

        if ((int64_t) nw.data.size() != la->hc_dim ||
            ma.shape.size() != 2 || ma.shape[0] != la->hc_dim ||
            mb.shape.size() != 2 || mb.shape[0] != ma.shape[1] || mb.shape[1] != la->hc_dim) {
            throw std::runtime_error("loop_adapter: mlx qwen4 mixer shape mismatch at layer " + std::to_string(il_phys));
        }
        const int64_t mr = ma.shape[1];
        la->mixer_rank = (int) mr;

        auto & mx = la->mixers[(size_t) step];
        mx.norm_w = alloc.add_2d(il_phys, la->n_embd, la->hc, "loop.mx" + std::to_string(il_phys) + ".norm", nw.data);
        mx.mix_a  = alloc.add_2d(il_phys, la->hc_dim, mr, "loop.mx" + std::to_string(il_phys) + ".a",
                transpose_2d(ma.data, la->hc_dim, mr), true);
        mx.mix_b  = alloc.add_2d(il_phys, mr, la->hc_dim, "loop.mx" + std::to_string(il_phys) + ".b",
                transpose_2d(mb.data, mr, la->hc_dim), true);

        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.one_plus_dk_eff.resize((size_t) extra_p, nullptr);

        for (int p = 1; p < la->num_passes; ++p) {
            const int p_idx = p - 1;
            const int slot  = std::min(p, trained_passes - 1);
            const std::string ppfx = "pass." + std::to_string(slot) + ".mixer." + std::to_string(il_phys) + ".";

            std::vector<float> gv;
            auto it_gt = tensors.find(ppfx + "gamma_tanh");
            if (la->delta_rms_match && it_gt != tensors.end()) {
                gv = it_gt->second.data;
            } else {
                gv = req(ppfx + "gamma").data;
                if (la->delta_rms_match && !sushi_compat) {
                    for (float & v : gv) { v = std::tanh(v); }
                }
            }

            std::vector<float> dv;
            auto it_dt = tensors.find(ppfx + "one_plus_dkappa_tanh");
            if (la->delta_rms_match && it_dt != tensors.end()) {
                dv = it_dt->second.data;
            } else {
                dv = req(ppfx + "one_plus_dkappa").data;
                if (la->delta_rms_match && !sushi_compat) {
                    for (float & v : dv) { v = 1.0f + std::tanh(v - 1.0f); }
                }
            }

            if ((int64_t) gv.size() != la->hc_dim || (int64_t) dv.size() != la->hc_dim) {
                throw std::runtime_error("loop_adapter: mlx qwen4 mixer gate shape mismatch at " + ppfx);
            }

            mx.g_eff[(size_t) p_idx] = alloc.add_2d(il_phys, la->n_embd, la->hc,
                    "loop.mx" + std::to_string(il_phys) + ".g_p" + std::to_string(p), std::move(gv));
            mx.one_plus_dk_eff[(size_t) p_idx] = alloc.add_2d(il_phys, la->n_embd, la->hc,
                    "loop.mx" + std::to_string(il_phys) + ".dk_p" + std::to_string(p), std::move(dv));
        }
    }

    alloc.finalize(*la);
    la->total_lora_hooks = 0;

    LLAMA_LOG_INFO("%s: loaded mlx_serve_looped_qwen4_exp_v1 '%s' (T=%d trained=%d core=[%d,%d) mixers=%zu delta_rms_match=%d sushi_compat=%d entry_r=%d mixer_r=%d hooks=0 cd_omega=%.3f cd_ref=%s extra_mem_layers=%u)\n",
            __func__, st_path.c_str(), la->num_passes, trained_passes, la->core_start, la->core_end,
            mixer_layers.size(), (int) la->delta_rms_match, (int) sushi_compat, la->entry_rank, la->mixer_rank,
            la->cd_omega, la->cd_ref_first ? "first" : "prev", la->extra_layers());

    return la;
}

std::unique_ptr<llama_loop_adapter> llama_loop_adapter_load(
        const llama_model & model,
        const char        * safetensors_path,
        int                 num_passes,
        float               cd_omega) {
    if (!safetensors_path || safetensors_path[0] == '\0') {
        return nullptr;
    }
    if (num_passes <= 1) {
        LLAMA_LOG_INFO("%s: --loop-passes=%d <= 1, loop adapter disabled (bit-exact stock path)\n",
                __func__, num_passes);
        return nullptr;
    }
    if (num_passes > 8) {
        throw std::runtime_error("loop_adapter: --loop-passes > 8 is not supported");
    }
    if (model.arch == LLM_ARCH_DEEPSEEK41) {
        return load_sushi_dsv41_loop(model, safetensors_path, num_passes, cd_omega);
    }
    if (model.arch != LLM_ARCH_QWEN4EXP && model.arch != LLM_ARCH_QWEN35) {
        throw std::runtime_error("loop_adapter: currently supported for qwen4exp, qwen35, and deepseek41 models only");
    }

    // Check for directory-style or file-style mlx_serve_looped_qwen4_exp_v1 sidecar (e.g. Looped-Qwen4-35B-A3B)
    {
        std::string p = safetensors_path;
        while (!p.empty() && (p.back() == '/' || p.back() == '\\')) {
            p.pop_back();
        }
        std::string cand_json;
        std::string cand_st;
        const size_t dot = p.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == p.size()) {
            cand_st   = p;
            cand_json = p.substr(0, dot) + ".json";
        } else {
            cand_json = p + "/loop_adapter_mlx.json";
            cand_st   = p + "/loop_adapter_mlx.safetensors";
        }
        std::ifstream jf(cand_json);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                auto it_fmt = jroot.obj.find("format");
                if (it_fmt != jroot.obj.end() && it_fmt->second.type == JsonVal::kStr &&
                    it_fmt->second.str == "mlx_serve_looped_qwen4_exp_v1") {
                    return load_mlx_qwen4_loop(model, cand_st, jroot, num_passes, cd_omega);
                }
            }
        }
    }

    auto la = std::make_unique<llama_loop_adapter>();
    la->num_passes = num_passes;
    la->cd_omega   = cd_omega;
    la->n_layers   = model.hparams.n_layer();
    la->n_embd     = model.hparams.n_embd;
    la->hc         = (model.arch == LLM_ARCH_QWEN4EXP) ? model.hparams.dsv4_hc_mult : 1;
    la->hc_dim     = la->n_embd * la->hc;
    la->ckpt_path  = safetensors_path;

    bool per_pass_cond = true;

    // Parse optional sibling JSON (<stem>.json), supporting both nested "loop_config" and flat keys.
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) {
            jpath.replace(dot, 12, ".json");
        }
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                const JsonVal * cfg_obj = &jroot;
                auto it_lc = jroot.obj.find("loop_config");
                if (it_lc != jroot.obj.end() && it_lc->second.type == JsonVal::kObj) {
                    cfg_obj = &it_lc->second;
                }
                auto get_int = [&](const char * k, int & dst) {
                    auto it = cfg_obj->obj.find(k);
                    if (it != cfg_obj->obj.end() && it->second.type == JsonVal::kNum) {
                        dst = (int) it->second.num;
                    }
                };
                auto get_flt = [&](const char * k, float & dst) {
                    auto it = cfg_obj->obj.find(k);
                    if (it != cfg_obj->obj.end() && it->second.type == JsonVal::kNum) {
                        dst = (float) it->second.num;
                    }
                };
                auto get_bool = [&](const char * k, bool & dst) {
                    auto it = cfg_obj->obj.find(k);
                    if (it != cfg_obj->obj.end() && it->second.type == JsonVal::kBool) {
                        dst = it->second.b;
                    }
                };
                auto get_str = [&](const char * k, std::string & dst) {
                    auto it = cfg_obj->obj.find(k);
                    if (it != cfg_obj->obj.end() && it->second.type == JsonVal::kStr) {
                        dst = it->second.str;
                    }
                };
                get_int("core_start", la->core_start);
                get_int("core_end", la->core_end);
                get_int("coda_lora_layers", la->coda_lora_layers);
                get_int("t_max", la->t_max);
                get_flt("lora_alpha", la->lora_alpha);
                get_bool("per_pass_conditioning", per_pass_cond);
                get_str("mode", la->mode);
                std::string cd_ref = "prev";
                get_str("loop_cd_ref", cd_ref);
                la->cd_ref_first = (cd_ref == "first");
            }
        }
    }

    if (la->core_start < 0 || la->core_end <= la->core_start || la->core_end > la->n_layers) {
        throw std::runtime_error("loop_adapter: invalid core range [" + std::to_string(la->core_start) + ", " +
                                 std::to_string(la->core_end) + ") for n_layers=" + std::to_string(la->n_layers));
    }
    if (la->mode != "gated_workspace") {
        throw std::runtime_error("loop_adapter: unsupported mode '" + la->mode + "' (expected 'gated_workspace')");
    }

    std::map<std::string, HostTensor> tensors;
    load_safetensors_cpu(safetensors_path, tensors);

    auto req = [&](const std::string & name) -> const HostTensor & {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            throw std::runtime_error("loop_adapter: missing tensor '" + name + "'");
        }
        return it->second;
    };

    const int extra_p  = la->num_passes - 1;
    const int core_len = la->core_len();
    const int max_slot = (la->t_max >= 2) ? std::max(0, la->t_max - 2) : -1;
    const int n_coda   = std::max(0, std::min(la->coda_lora_layers, (int) (la->n_layers - la->core_end)));
    la->coda_lora_layers = n_coda;

    // Conservative upper bound on ggml tensors per buffer type
    const size_t max_tensors =
        (size_t) (16 + extra_p * 2) +
        (size_t) core_len * (size_t) (4 + 2 * extra_p + LLAMA_LOOP_TARGET_COUNT * (1 + extra_p)) +
        (size_t) n_coda * (size_t) (LLAMA_LOOP_TARGET_COUNT * 2) + 64u;

    // FP32 exact by default (matches Strata/reference);
    // GGML_ARIFI_LOOP_ADAPTER_F16=1 halves adapter VRAM (~134 MiB);
    // GGML_ARIFI_LOOP_ADAPTER_Q8=1 quantizes matrix weights to Q8_0 (~75 MiB, ~3.6x less bandwidth!).
    const char * q8_env  = std::getenv("GGML_ARIFI_LOOP_ADAPTER_Q8");
    const char * f16_env = std::getenv("GGML_ARIFI_LOOP_ADAPTER_F16");
    const ggml_type mat_type = (q8_env  && std::atoi(q8_env)  != 0) ? GGML_TYPE_Q8_0 :
                               (f16_env && std::atoi(f16_env) != 0) ? GGML_TYPE_F16  : GGML_TYPE_F32;

    BuftAllocator alloc(model, max_tensors, mat_type);

    // 1. WorkspaceEntry (placed on core_start device)
    {
        const auto & ns_w = req("workspace_entry.norm_s.weight");
        const auto & na_w = req("workspace_entry.norm_a.weight");
        const auto & ea   = req("workspace_entry.entry_a");
        const auto & eb   = req("workspace_entry.entry_b");
        const auto & gsb  = req("workspace_entry.g_state_base");
        const auto & gmb  = req("workspace_entry.g_mix_base");

        if ((int64_t) ns_w.data.size() != la->hc_dim || (int64_t) na_w.data.size() != la->hc_dim ||
            ea.shape.size() != 2 || ea.shape[1] != 2 * la->hc_dim ||
            eb.shape.size() != 2 || eb.shape[0] != la->hc_dim || eb.shape[1] != ea.shape[0]) {
            throw std::runtime_error("loop_adapter: workspace_entry tensor shape mismatch");
        }
        la->entry_rank = (int) ea.shape[0];
        if (la->entry_rank <= 0 || la->entry_rank > kMaxLoraRank) {
            throw std::runtime_error("loop_adapter: unsupported workspace_entry rank");
        }

        const int il_we = la->core_start;
        la->we.norm_s_w = alloc.add_2d(il_we, la->n_embd, la->hc, "loop.we.norm_s", ns_w.data);
        la->we.norm_a_w = alloc.add_2d(il_we, la->n_embd, la->hc, "loop.we.norm_a", na_w.data);
        la->we.entry_a  = alloc.add_2d(il_we, 2 * la->hc_dim, la->entry_rank, "loop.we.entry_a", ea.data, true);
        la->we.entry_b  = alloc.add_2d(il_we, la->entry_rank, la->hc_dim, "loop.we.entry_b", eb.data, true);

        la->we.gs_eff.resize((size_t) extra_p, nullptr);
        la->we.gm_eff.resize((size_t) extra_p, nullptr);

        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");

        for (int p = 1; p < la->num_passes; ++p) {
            const int p_idx   = p - 1;
            const int rem_idx = la->num_passes - 1 - p;
            std::vector<float> gs = gsb.data;
            std::vector<float> gm = gmb.data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() &&
                it_gmp != tensors.end() && it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi  = clamp_slot(p_idx, nsl, max_slot);
                const int ri  = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < la->hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) la->hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) la->hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) la->hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) la->hc_dim + (size_t) j];
                }
            }
            for (float & v : gs) {
                v = std::tanh(v);
            }
            la->we.gs_eff[(size_t) p_idx] = alloc.add_2d(il_we, la->n_embd, la->hc,
                    "loop.we.gs_p" + std::to_string(p), std::move(gs));
            la->we.gm_eff[(size_t) p_idx] = alloc.add_2d(il_we, la->n_embd, la->hc,
                    "loop.we.gm_p" + std::to_string(p), std::move(gm));
        }
    }

    // 2. CrossPassMixers [core_len]
    la->mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const int il_phys = la->core_start + i;
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const auto & nw = req(pfx + "norm.weight");
        const auto & ma = req(pfx + "mix_a");
        const auto & mb = req(pfx + "mix_b");
        const auto & gm = req(pfx + "gamma");
        const auto & dk = req(pfx + "delta_kappa");

        if ((int64_t) nw.data.size() != la->hc_dim || ma.shape.size() != 2 || ma.shape[1] != la->hc_dim ||
            mb.shape.size() != 2 || mb.shape[0] != la->hc_dim || mb.shape[1] != ma.shape[0]) {
            throw std::runtime_error("loop_adapter: mixer shape mismatch at core step " + std::to_string(i));
        }
        la->mixer_rank = (int) ma.shape[0];
        auto & mx = la->mixers[(size_t) i];
        mx.norm_w = alloc.add_2d(il_phys, la->n_embd, la->hc, "loop.mx" + std::to_string(i) + ".norm", nw.data);
        mx.mix_a  = alloc.add_2d(il_phys, la->hc_dim, la->mixer_rank, "loop.mx" + std::to_string(i) + ".a", ma.data, true);
        mx.mix_b  = alloc.add_2d(il_phys, la->mixer_rank, la->hc_dim, "loop.mx" + std::to_string(i) + ".b", mb.data, true);

        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.one_plus_dk_eff.resize((size_t) extra_p, nullptr);

        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");

        for (int p = 1; p < la->num_passes; ++p) {
            const int p_idx   = p - 1;
            const int rem_idx = la->num_passes - 1 - p;
            std::vector<float> gv = gm.data;
            std::vector<float> dv = dk.data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() &&
                it_dp != tensors.end() && it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi  = clamp_slot(p_idx, nsl, max_slot);
                const int ri  = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < la->hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) la->hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) la->hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) la->hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) la->hc_dim + (size_t) j];
                }
            }
            for (float & v : dv) {
                v += 1.0f;
            }
            mx.g_eff[(size_t) p_idx] = alloc.add_2d(il_phys, la->n_embd, la->hc,
                    "loop.mx" + std::to_string(i) + ".g_p" + std::to_string(p), std::move(gv));
            mx.one_plus_dk_eff[(size_t) p_idx] = alloc.add_2d(il_phys, la->n_embd, la->hc,
                    "loop.mx" + std::to_string(i) + ".dk_p" + std::to_string(p), std::move(dv));
        }
    }

    auto make_folded_lora = [&](int il_phys, const std::string & pfx, const std::string & tag,
                                int p_idx, int rem_idx, bool use_per_pass,
                                ggml_tensor * shared_a, llama_loop_lora_pair & dst) -> ggml_tensor * {
        auto ita = tensors.find(pfx + ".lora_a");
        auto itb = tensors.find(pfx + ".lora_b");
        if (ita == tensors.end() || itb == tensors.end()) {
            return nullptr;
        }
        const auto & ta = ita->second;
        const auto & tb = itb->second;
        if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
            throw std::runtime_error("loop_adapter: invalid LoRA shapes for " + pfx);
        }
        const int rank    = (int) ta.shape[0];
        const int in_dim  = (int) ta.shape[1];
        const int out_dim = (int) tb.shape[0];
        if (rank <= 0 || rank > kMaxLoraRank) {
            throw std::runtime_error("loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx);
        }

        const float scale = (la->lora_alpha > 0.0f) ? (la->lora_alpha / (float) rank) : 1.0f;
        std::vector<float> gate((size_t) rank, 1.0f);
        if (use_per_pass && p_idx >= 0 && rem_idx >= 0) {
            auto itp = tensors.find(pfx + ".pass_delta");
            auto itr = tensors.find(pfx + ".rem_delta");
            if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
                itp->second.shape[1] == rank) {
                const int ns = (int) itp->second.shape[0];
                const int pi = clamp_slot(p_idx, ns, max_slot);
                const int ri = clamp_slot(rem_idx, ns, max_slot);
                for (int r = 0; r < rank; ++r) {
                    gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                        itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
                }
            }
        }

        std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
        for (int o = 0; o < out_dim; ++o) {
            for (int r = 0; r < rank; ++r) {
                b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                    tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
            }
        }

        ggml_tensor * a_t = shared_a ? shared_a : alloc.add_2d(il_phys, in_dim, rank, tag + ".a", ta.data, true);
        ggml_tensor * b_t = alloc.add_2d(il_phys, rank, out_dim, tag + ".b", std::move(b_eff), true);
        dst.a       = a_t;
        dst.b_eff   = b_t;
        dst.in_dim  = in_dim;
        dst.out_dim = out_dim;
        dst.rank    = rank;
        return a_t;
    };

    // 3. Core per-pass LoRAs (share lora_a across extra passes p=1..T-1)
    const size_t n_tgt = (size_t) LLAMA_LOOP_TARGET_COUNT;
    la->core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    for (int i = 0; i < core_len; ++i) {
        const int il_phys = la->core_start + i;
        const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
        for (int t = 0; t < (int) LLAMA_LOOP_TARGET_COUNT; ++t) {
            ggml_tensor * shared_a = nullptr;
            const std::string fpfx = lpfx + target_suffix((llama_loop_target) t);
            for (int p = 1; p < la->num_passes; ++p) {
                const int p_idx   = p - 1;
                const int rem_idx = la->num_passes - 1 - p;
                auto & dst = la->core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                const std::string tag = "loop.c" + std::to_string(i) + ".t" + std::to_string(t) + ".p" + std::to_string(p);
                shared_a = make_folded_lora(il_phys, fpfx, tag, p_idx, rem_idx, per_pass_cond, shared_a, dst);
                if (dst.valid()) {
                    ++total_hooks;
                }
            }
        }
    }

    // 4. Coda LoRAs
    la->coda_loras.resize((size_t) n_coda * n_tgt);
    for (int j = 0; j < n_coda; ++j) {
        const int il_phys = la->core_end + j;
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LLAMA_LOOP_TARGET_COUNT; ++t) {
            auto & dst = la->coda_loras[(size_t) j * n_tgt + (size_t) t];
            const std::string tag = "loop.coda" + std::to_string(j) + ".t" + std::to_string(t);
            make_folded_lora(il_phys, cpfx + target_suffix((llama_loop_target) t), tag, -1, -1, false, nullptr, dst);
            if (dst.valid()) {
                ++total_hooks;
            }
        }
    }

    alloc.finalize(*la);
    la->total_lora_hooks = total_hooks;

    LLAMA_LOG_INFO("%s: loaded '%s' (T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f cd_ref=%s extra_mem_layers=%u)\n",
            __func__, safetensors_path, la->num_passes, la->core_start, la->core_end,
            la->coda_lora_layers, la->total_lora_hooks, la->mode.c_str(),
            la->cd_omega, la->cd_ref_first ? "first" : "prev", la->extra_layers());

    return la;
}
