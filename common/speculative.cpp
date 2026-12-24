#include "speculative.h"
#include "speculative-adaptive.h"
#include "arifi-sam.h"

#include "common.h"
#include "../src/llama-ext.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",          COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-mtp-adaptive", COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-dmtp",     COMMON_SPECULATIVE_TYPE_DRAFT_DMTP},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"draft-dfly2",    COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2},
    {"draft-solospec", COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    // ArifiLabs v1.3.1: inject an explicit list of target batch rows for seq_id (2-branch tree verify)
    virtual bool process_rows(llama_seq_id /*seq_id*/, const common_batch & /*batch*/, const std::vector<int32_t> & /*rows*/) {
        return true;
    }

    // lane-310 D1985 form (a): prompt rows below this position are not injected into the draft (only DFlash heads use it)
    virtual void set_draft_window(llama_seq_id /*seq_id*/, int32_t /*n_prompt*/) {}

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const bool sampled_q = dparams.at(seq_id).result_q != nullptr;
                const llama_token id = sampled_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens (arifi v1.1.5: p_min applies to greedy only; sampled always uses 0)
                const float eff_p_min = sampled_q ? 0.0f : params.p_min;
                if (cur_p->data[0].p < eff_p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                const int32_t eff_n_max = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
                if (eff_n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// ArifiLabs v1.2.7: detect sparse MoE targets (where every extra verify token loads ~6-8 routed experts)
static bool arifi_model_is_moe(const llama_model * model) {
    if (!model) {
        return false;
    }
    char arch[64] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) <= 0) {
        return false;
    }
    char buf[32] = {};
    const std::string key = std::string(arch) + ".expert_count";
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) >= 0) {
        return std::atoi(buf) > 1;
    }
    return false;
}

// ArifiLabs v1.2.7 (T1-27): lossless adaptive zero-copy draft LM-head vocab cap.
// ArifiLabs v1.3.0: auto-discovered zero-copy draft LM head vocab slicing (single-slice & dual-slice).
// At startup (<1 ms), scans the target vocabulary to:
//   1. Skip non-Latin-prefix vocabs (e.g. Inkling-2-Mini where [0..32K) is <55% ASCII).
//   2. Detect Gemma/Nemotron/Nanbeige-style SentencePiece BPE vocabs where single-char ASCII punctuation/digits
//      live in a tight <=1024-row island above 64K (e.g. [236736..237024) on 262K vocabs), enabling a zero-copy
//      dual-slice [0, cap) U [extra_beg, extra_beg+extra_len) on DFlash without losing punctuation.
//   3. Auto-detect the exact Latin/Code->CJK cliff (e.g. 96,256 on Qwen 248K & GLM-5.3 155K) for large/block
//      targets (0% English/code acceptance loss) while using 65,536 on small <=10B autoregressive MTP targets.
//   4. Ignore all special/user-defined tokens (e.g. Qwen3.5 <think>/</think>) and expand cleanly to full vocab
//      (cap=0) per sequence whenever prompt (>=25%) or sustained output is CJK/Cyrillic/multilingual.
// Override/opt-out: LLAMA_SPEC_DRAFT_VOCAB_CAP=0|<N>, LLAMA_SPEC_DRAFT_VOCAB_EXTRA=0.
struct arifi_draft_vocab_ctrl {
    const llama_vocab * vocab = nullptr;
    int32_t base_cap          = 0;
    int32_t extra_beg         = 0;
    int32_t extra_len         = 0;
    bool    forced_explicit   = false;
    std::vector<uint8_t> seq_full;
    std::vector<uint8_t> high_hits;

    static bool is_ignorable_token(const llama_vocab * v, llama_token t) {
        if (!v || t < 0 || llama_vocab_is_control(v, t) || llama_vocab_is_eog(v, t)) {
            return true;
        }
        const llama_token_attr attr = llama_vocab_get_attr(v, t);
        return (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED |
                        LLAMA_TOKEN_ATTR_UNUSED  | LLAMA_TOKEN_ATTR_UNKNOWN)) != 0;
    }

    static bool is_ascii_like_piece(const char * s) {
        if (!s || s[0] == '\0') {
            return false;
        }
        for (size_t i = 0; s[i] != '\0'; ) {
            const unsigned char c0 = (unsigned char) s[i];
            if ((c0 >= 0x20 && c0 <= 0x7E) || c0 == '\n' || c0 == '\t' || c0 == '\r') {
                ++i;
            } else if (c0 == 0xC4 && ((unsigned char) s[i + 1] == 0xA0 || (unsigned char) s[i + 1] == 0x8A || (unsigned char) s[i + 1] == 0x89)) {
                i += 2; // GPT-2 byte-BPE space/newline/tab markers (Ġ, Ċ, ĉ)
            } else if (c0 == 0xE2 && (unsigned char) s[i + 1] == 0x96 && (unsigned char) s[i + 2] == 0x81) {
                i += 3; // SentencePiece space marker (▁)
            } else {
                return false;
            }
        }
        return true;
    }

    static bool is_single_ascii_char(const char * s) {
        if (!s || s[0] == '\0') {
            return false;
        }
        if (s[1] == '\0') {
            const unsigned char c = (unsigned char) s[0];
            return c >= 0x21 && c <= 0x7E;
        }
        return (unsigned char) s[0] == 0xE2 && (unsigned char) s[1] == 0x96 &&
               (unsigned char) s[2] == 0x81 && s[3] == '\0';
    }

    bool is_covered(llama_token t) const {
        if (t < base_cap) {
            return true;
        }
        return extra_len > 0 && t >= extra_beg && t < extra_beg + extra_len;
    }

    void init(const llama_model * model_tgt, uint32_t n_seq, bool allow_dual_slice = false, bool is_small_ar_mtp = false, bool is_dfly2 = false) {
        seq_full.assign(n_seq, 0);
        high_hits.assign(n_seq, 0);
        base_cap        = 0;
        extra_beg       = 0;
        extra_len       = 0;
        forced_explicit = false;
        if (!model_tgt) {
            return;
        }
        vocab = llama_model_get_vocab(model_tgt);
        if (!vocab) {
            return;
        }
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);

        bool extra_env_enabled = true;
        if (const char * ee = std::getenv("LLAMA_SPEC_DRAFT_VOCAB_EXTRA")) {
            extra_env_enabled = (std::atoi(ee) != 0);
        }

        // Scan for a compact high-ID single-char ASCII island (e.g. Gemma/Nemotron 262K [236736..237024))
        int32_t hi_1ch_cnt = 0;
        int32_t hi_1ch_min = n_vocab;
        int32_t hi_1ch_max = -1;
        if (n_vocab >= 100000) {
            for (int32_t t = 65536; t < n_vocab; ++t) {
                if (is_ignorable_token(vocab, t)) {
                    continue;
                }
                const char * txt = llama_vocab_get_text(vocab, t);
                if (is_single_ascii_char(txt)) {
                    ++hi_1ch_cnt;
                    if (t < hi_1ch_min) hi_1ch_min = t;
                    if (t > hi_1ch_max) hi_1ch_max = t;
                }
            }
        }

        auto enable_island_if_valid = [&](int32_t cap) -> bool {
            if (hi_1ch_cnt < 40) {
                return true; // no high-ID ASCII island needed
            }
            if (!allow_dual_slice || !extra_env_enabled || (hi_1ch_max - hi_1ch_min) >= 1024) {
                return false;
            }
            const int32_t eb = hi_1ch_min & ~31;
            const int32_t ee = std::min<int32_t>(n_vocab, (hi_1ch_max + 1 + 31) & ~31);
            if (eb >= cap && ee > eb) {
                extra_beg = eb;
                extra_len = ee - eb;
                return true;
            }
            return false;
        };

        if (const char * e = std::getenv("LLAMA_SPEC_DRAFT_VOCAB_CAP")) {
            const int32_t v = std::atoi(e);
            forced_explicit = true;
            base_cap = (v > 0 && v < n_vocab) ? v : 0;
            if (base_cap > 0) {
                enable_island_if_valid(base_cap);
                if (extra_len > 0) {
                    LOG_INF("%s: draft LM head vocab slice = [0..%d) U [%d..%d) / %d (explicit LLAMA_SPEC_DRAFT_VOCAB_CAP)\n",
                            __func__, base_cap, extra_beg, extra_beg + extra_len, n_vocab);
                } else {
                    LOG_INF("%s: draft LM head vocab cap = %d / %d (explicit LLAMA_SPEC_DRAFT_VOCAB_CAP)\n",
                            __func__, base_cap, n_vocab);
                }
            }
            return;
        }

        const auto vtype = llama_vocab_type(vocab);
        if (n_vocab < 100000 || (vtype != LLAMA_VOCAB_TYPE_BPE && vtype != LLAMA_VOCAB_TYPE_SPM)) {
            return;
        }

        // Verify [0..32K) is genuinely Latin/ASCII-prefix-ordered (skips non-prefix vocabs like Inkling-2-Mini)
        auto block_ascii_frac = [&](int32_t beg, int32_t end) -> double {
            int32_t norm = 0;
            int32_t asc  = 0;
            for (int32_t t = beg; t < end && t < n_vocab; ++t) {
                if (is_ignorable_token(vocab, t)) {
                    continue;
                }
                ++norm;
                if (is_ascii_like_piece(llama_vocab_get_text(vocab, t))) {
                    ++asc;
                }
            }
            return norm > 0 ? (double) asc / (double) norm : 0.0;
        };

        if (block_ascii_frac(0, 32768) < 0.55) {
            return;
        }

        // Discover the exact Latin/Code -> CJK cliff in 2048-token blocks above 64K (e.g. 96,256 on Qwen/GLM)
        int32_t cliff_cap = 65536;
        for (int32_t b = 65536; b + 2048 <= n_vocab && b < 98304; b += 2048) {
            if (block_ascii_frac(b, b + 2048) >= 0.35) {
                cliff_cap = b + 2048;
            } else {
                break;
            }
        }

        const uint64_t n_params_tgt = llama_model_n_params(model_tgt);
        const bool is_moe_tgt = arifi_model_is_moe(model_tgt);
        // On giant >=100B MoE targets (130-500 ms/step: Qwen3.8-125B, Hy4-220B, GLM-5.3-460B, DeepSeek-V4.1-763B),
        // full draft vocab avoids top-k competitor distortion & out-of-cap code/stop-token misses
        // (+11.8% acc Q125, +26.5% GLM 64K, +7.1% code-edit & 100% 32K acc on DeepSeek-V4.1).
        GGML_UNUSED(is_dfly2);
        if (n_params_tgt >= 100ULL * 1000ULL * 1000ULL * 1000ULL) {
            return;
        }
        const bool small_tgt = (n_params_tgt > 0 && n_params_tgt <= 10ULL * 1000ULL * 1000ULL * 1000ULL);
        const bool dense_20b = (!is_moe_tgt && n_params_tgt >= 20ULL * 1000ULL * 1000ULL * 1000ULL);
        // Dense >=20B targets (e.g. Qwen3.8-27B DSpine n_max=15, p_min=0.50) keep 65536 single-slice (fastest LM head
        // across 15 draft tokens & matches calibrated p_min=0.50 softmax mass: +4.2% @ 2K, +25% @ 128K vs full vocab).
        int32_t chosen_cap = ((small_tgt && is_small_ar_mtp) || dense_20b)
                ? 65536
                : std::max<int32_t>(65536, std::min<int32_t>(98304, cliff_cap));

        if (!enable_island_if_valid(chosen_cap)) {
            return;
        }
        if (chosen_cap + extra_len > (n_vocab * 4) / 5) {
            extra_beg = 0;
            extra_len = 0;
            return;
        }

        base_cap = chosen_cap;
        if (extra_len > 0) {
            LOG_INF("%s: adaptive draft LM head dual-slice = [0..%d) U [%d..%d) / %d (zero-copy ASCII+island auto, CJK auto-expand)\n",
                    __func__, base_cap, extra_beg, extra_beg + extra_len, n_vocab);
        } else {
            LOG_INF("%s: adaptive draft LM head vocab cap = %d / %d (zero-copy ASCII-cliff auto, CJK auto-expand)\n",
                    __func__, base_cap, n_vocab);
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) {
        if (base_cap <= 0 || seq_id < 0 || (size_t) seq_id >= seq_full.size()) {
            return;
        }
        seq_full[seq_id]  = 0;
        high_hits[seq_id] = 0;
        if (forced_explicit || !vocab) {
            return;
        }
        // Inspect up to the last 256 normal (non-control/non-user-defined) prompt tokens;
        // expand to full vocab iff >= 25% (or >= 4 on tiny <12-tok prompts) fall outside covered slice(s).
        int32_t checked = 0;
        int32_t high    = 0;
        for (int32_t i = (int32_t) prompt.size() - 1; i >= 0 && checked < 256; --i) {
            const llama_token t = prompt[i];
            if (is_ignorable_token(vocab, t)) {
                continue;
            }
            checked++;
            if (!is_covered(t)) {
                high++;
            }
        }
        if ((checked >= 12 && high * 4 >= checked) || (checked < 12 && high >= 4)) {
            seq_full[seq_id] = 1;
        }
    }

    void observe(llama_seq_id seq_id, llama_token tok) {
        if (base_cap <= 0 || forced_explicit || !vocab || seq_id < 0 || (size_t) seq_id >= seq_full.size()) {
            return;
        }
        if (seq_full[seq_id] || is_ignorable_token(vocab, tok)) {
            return;
        }
        if (!is_covered(tok)) {
            high_hits[seq_id] = (uint8_t) std::min<int>(12, (int) high_hits[seq_id] + 2);
            if (high_hits[seq_id] >= 8) {
                seq_full[seq_id] = 1;
            }
        } else if (high_hits[seq_id] > 0) {
            high_hits[seq_id]--;
        }
    }

    int32_t cap_for_batch(const common_speculative_draft_params_vec & dparams) {
        if (base_cap <= 0) {
            return 0;
        }
        for (llama_seq_id s = 0; s < (llama_seq_id) dparams.size() && (size_t) s < seq_full.size(); ++s) {
            if (!dparams[s].drafting) {
                continue;
            }
            observe(s, dparams[s].id_last);
            if (seq_full[s]) {
                return 0;
            }
        }
        return base_cap;
    }

    void apply_for_batch(llama_context * ctx, const common_speculative_draft_params_vec & dparams) {
        const int32_t cap = cap_for_batch(dparams);
        if (cap > 0) {
            llama_set_draft_vocab_slice(ctx, cap, extra_beg, extra_len);
        } else {
            llama_set_draft_vocab_slice(ctx, 0, 0, 0);
        }
    }
};

// ArifiLabs v1.2.7: unified online EMA AutoConf pruning controller shared across DSpark, DFly2, D-MTP & LiliCorr.
// Prunes low-confidence draft tails before target verify (huge MoE expert-load savings) while opening wide on easy spans.
struct arifi_auto_conf_state {
    bool   enabled       = false;
    bool   explicit_conf = false;
    bool   is_moe_tgt    = false;
    double fixed_conf    = 0.0;
    double floor_conf    = 0.0;
    double max_conf      = 0.45;
    double init_conf     = 0.0;

    std::vector<double>  dyn_conf;
    std::vector<double>  ema_acc;
    std::vector<int32_t> last_len;
    std::vector<int32_t> last_cap;
    std::vector<int32_t> zero_streak;

    void init(uint32_t n_seq, bool moe_tgt, double fixed, bool is_explicit, bool enable_auto,
              double floor_c = 0.0, double init_c = -1.0, double max_c = -1.0) {
        is_moe_tgt    = moe_tgt;
        fixed_conf    = fixed;
        explicit_conf = is_explicit;
        enabled       = enable_auto && !is_explicit;
        floor_conf    = std::max(0.0, floor_c);
        init_conf     = (init_c >= 0.0) ? init_c : std::max(fixed_conf, floor_conf);
        max_conf      = (max_c > 0.0) ? max_c : (moe_tgt ? 0.65 : 0.45);
        dyn_conf.assign(n_seq, enabled ? init_conf : fixed_conf);
        ema_acc.assign(n_seq, 0.70);
        last_len.assign(n_seq, 0);
        last_cap.assign(n_seq, 0);
        zero_streak.assign(n_seq, 0);
    }

    void reset_seq(llama_seq_id seq_id) {
        if (seq_id >= 0 && seq_id < (llama_seq_id) dyn_conf.size()) {
            dyn_conf[seq_id]    = enabled ? init_conf : fixed_conf;
            ema_acc[seq_id]     = 0.70;
            last_len[seq_id]    = 0;
            last_cap[seq_id]    = 0;
            zero_streak[seq_id] = 0;
        }
    }

    double threshold(llama_seq_id seq_id) const {
        if (explicit_conf || !enabled) {
            return fixed_conf;
        }
        return (seq_id >= 0 && seq_id < (llama_seq_id) dyn_conf.size()) ? dyn_conf[seq_id] : fixed_conf;
    }

    void record_draft(llama_seq_id seq_id, int32_t dlen, int32_t dcap) {
        if (!enabled || seq_id < 0 || seq_id >= (llama_seq_id) last_len.size()) {
            return;
        }
        last_len[seq_id] = dlen;
        last_cap[seq_id] = std::max(0, dcap);
        if (dlen == 0) {
            // server-context does not call accept() when n_draft == 0; relax after 3 consecutive empty drafts
            // so a flat/uncalibrated drafter can never starve at zero, without letting a single uncertain token
            // collapse floor_conf on NVMe-streamed giant MoEs (only drop below floor_conf after 6 empty steps).
            const int32_t z = ++zero_streak[seq_id];
            if (z >= 3 && dyn_conf[seq_id] > 0.0) {
                const double halved = (dyn_conf[seq_id] <= 0.08) ? 0.0 : dyn_conf[seq_id] * 0.5;
                if (z >= 6 || dyn_conf[seq_id] <= floor_conf + 1e-6) {
                    dyn_conf[seq_id] = halved;
                    zero_streak[seq_id] = 0;
                } else {
                    dyn_conf[seq_id] = std::max(floor_conf, halved);
                }
            }
        } else {
            zero_streak[seq_id] = 0;
        }
    }

    void on_accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) {
        if (!enabled || is_other || seq_id < 0 || seq_id >= (llama_seq_id) last_len.size()) {
            return;
        }
        const int32_t dlen = last_len[seq_id];
        const int32_t dcap = last_cap[seq_id];
        if (dlen == 0) {
            if (dyn_conf[seq_id] > 0.0) {
                dyn_conf[seq_id] = (dyn_conf[seq_id] <= 0.08) ? 0.0 : dyn_conf[seq_id] * 0.5;
            }
        } else {
            const double step_acc = std::min(1.0, (double) n_accepted / (double) dlen);
            ema_acc[seq_id] = 0.70 * ema_acc[seq_id] + 0.30 * step_acc;
            const bool   nvme_active  = llama_moe_pool_is_active();
            const double nvme_miss_ms = nvme_active ? llama_moe_pool_ema_miss_ms() : 0.0;
            // Live NVMe-latency-aware AutoConf: on NVMe-streamed MoEs every wasted tail token triggers
            // costly expert faults so keep lo_acc >= 0.56 (0.62 on slower drives); VRAM-resident MoEs stay aggressive.
            const double lo_acc = nvme_active
                ? (nvme_miss_ms >= 25.0 ? 0.62 : 0.56)
                : (is_moe_tgt ? 0.45 : ((dcap >= 12) ? 0.45 : 0.38));
            const double hi_acc = nvme_active ? 0.80 : ((dcap >= 12) ? 0.72 : 0.62);
            const double tighten_step = (nvme_active && nvme_miss_ms >= 25.0) ? 0.10 : 0.08;
            if (step_acc >= 0.999 && dlen >= 3 && dlen < dcap && dyn_conf[seq_id] > floor_conf) {
                const double next = (dyn_conf[seq_id] <= 0.12) ? 0.0 : dyn_conf[seq_id] * 0.5;
                dyn_conf[seq_id] = std::max(floor_conf, next);
            } else if (ema_acc[seq_id] < lo_acc && dlen >= 2) {
                dyn_conf[seq_id] = std::min(max_conf, std::max(dyn_conf[seq_id] + tighten_step, std::max(0.15, floor_conf)));
            } else if (ema_acc[seq_id] > hi_acc && dlen < dcap && dyn_conf[seq_id] > floor_conf) {
                dyn_conf[seq_id] = std::max(floor_conf, dyn_conf[seq_id] - 0.06);
            } else if (dlen <= 1 && dyn_conf[seq_id] > std::max(0.08, floor_conf) && ema_acc[seq_id] >= 0.65) {
                dyn_conf[seq_id] = std::max(floor_conf, dyn_conf[seq_id] * 0.75);
            }
        }
        last_len[seq_id] = 0;
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
// lane-310 D1893 form (3): the row window the DFlash draft set on its target, so the server can switch it per request
static struct { llama_context * ctx = nullptr; int32_t k = 0; int32_t min_rows = 0; } g_dflash_win;

struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // lane-310 row window (env LLAMA_DFLASH_CTX_ROWS, default 64, 0 = off): one K drives the target window and the injection skip
    int32_t ctx_rows = 0;

    // lane-310 D1985 form (a), opt-in LLAMA_DFLASH_DRAFT_WIN=K (unset = 0 = off, unchanged): the draft gets only the last K prompt
    // rows of each request on every target; the verified text never changes, only what the draft proposes
    int32_t draft_win = 0;
    bool    draft_win_auto = false;
    std::vector<llama_pos> win_floor;

    // ArifiLabs v1.2.6: online EMA AutoConf chain-confidence pruning for draft-dflash (v1)
    bool                 dflash_auto_conf = false;
    std::vector<double>  dflash_dyn_conf;
    std::vector<double>  dflash_ema_acc;
    std::vector<int32_t> dflash_last_len;
    std::vector<int32_t> dflash_last_cap;

    void set_draft_window(llama_seq_id seq_id, int32_t n_prompt) override {
        if (draft_win > 0 && seq_id >= 0 && seq_id < (llama_seq_id) win_floor.size()) {
            int32_t floor = std::max(0, n_prompt - draft_win);
            // arifi v1.1.6-rc2: align auto all-SWA win_floor down to a multiple of n_ubatch (and only engage
            // when n_prompt >= draft_win + 2*n_ubatch) so medium prompts (e.g. 2.7K @ ubatch=512) never split
            // a ubatch into an unaligned odd-width draft injection, while 4K-250K-1M prompts keep full SWA skips.
            if (draft_win_auto && floor > 0 && this->params.ctx_tgt != nullptr) {
                const int32_t ubatch = (int32_t) llama_n_ubatch(this->params.ctx_tgt);
                if (ubatch > 0) {
                    floor = (n_prompt < draft_win + 2 * ubatch) ? 0 : (floor / ubatch) * ubatch;
                }
            }
            win_floor[seq_id] = floor;
        }
    }

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        if (this->params.p_min <= 0.0f) {
            const char * s = std::getenv("LLAMA_DFLASH_AUTOCONF");
            dflash_auto_conf = !(s && *s && std::atoi(s) == 0);
        }
        dflash_dyn_conf.assign(n_seq, 0.0);
        dflash_ema_acc.assign(n_seq, 0.70);
        dflash_last_len.assign(n_seq, 0);
        dflash_last_cap.assign(n_seq, 0);
        if (dflash_auto_conf) {
            LOG_INF("%s: DFlash AutoConf online pruning enabled (LLAMA_DFLASH_AUTOCONF=0 to disable)\n", __func__);
        }

        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    arifi_draft_vocab_ctrl vocab_ctrl;

    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));
        vocab_ctrl.init(model_tgt, n_seq, /*allow_dual_slice=*/ type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, /*is_small_ar_mtp=*/ false);

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // Qwen4-35B-A3B causal DFlash2 drafters (RadixArk/foobarbif) are trained on next_layer_mix
        // (post-HC-mix attn_mix.cur), whereas Flash-Next non-causal DFlash2 uses hc_stream_mean.
        // Priority: --spec-draft-feature-source flag > dflash.target.feature_source (#33879) >
        // dflash.target_hidden_reduction > causal_attn default.
        {
            bool use_next_mix = causal_attn;
            const char * why = causal_attn ? "default (causal_attn)" : "default (non-causal)";
            if (params.feature_source == "attn_mix") {
                use_next_mix = true;
                why = "flag --spec-draft-feature-source attn_mix";
            } else if (params.feature_source == "mean") {
                use_next_mix = false;
                why = "flag --spec-draft-feature-source mean";
            } else {
                char fs_buf[64] = {};
                if (llama_model_meta_val_str(model_dft, "dflash.target.feature_source", fs_buf, sizeof(fs_buf)) >= 0) {
                    if (std::strcmp(fs_buf, "attn_mix") == 0) {
                        use_next_mix = true;
                        why = "metadata dflash.target.feature_source=attn_mix";
                    } else if (std::strcmp(fs_buf, "mean") == 0) {
                        use_next_mix = false;
                        why = "metadata dflash.target.feature_source=mean";
                    }
                } else {
                    char red_buf[64] = {};
                    if (llama_model_meta_val_str(model_dft, "dflash.target_hidden_reduction", red_buf, sizeof(red_buf)) >= 0) {
                        if (std::strcmp(red_buf, "next_layer_mix") == 0) {
                            use_next_mix = true;
                            why = "metadata dflash.target_hidden_reduction=next_layer_mix";
                        } else if (std::strcmp(red_buf, "stream_mean") == 0 || std::strcmp(red_buf, "none") == 0) {
                            use_next_mix = false;
                            why = "metadata dflash.target_hidden_reduction=stream_mean";
                        }
                    }
                }
            }
            llama_set_embeddings_layer_inp_next_mix(ctx_tgt, use_next_mix);
            LOG_INF("%s: DFlash target hidden reduction = %s (%s)\n", __func__, use_next_mix ? "next_layer_mix" : "stream_mean", why);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise

        // LiliCorr keeps embeddings across sequences, so it never takes the window
        // default K=64 (HQ141 2026-11-24, rwgab); LLAMA_DFLASH_CTX_ROWS=0 turns it off; only KV-shared targets (gemma4) read it
        const char * e_rows = getenv("LLAMA_DFLASH_CTX_ROWS");
        const bool is_lilicorr = this->type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        ctx_rows = is_lilicorr ? 0 : (e_rows ? std::max(0, atoi(e_rows)) : 64);
        if (ctx_rows > 0) {
            // LLAMA_DFLASH_WIN_MIN_ROWS=M: window only on a ubatch of at least M rows (unset = 0 = any, unchanged)
            const char *  e_min    = getenv("LLAMA_DFLASH_WIN_MIN_ROWS");
            const int32_t min_rows = e_min ? std::max(0, atoi(e_min)) : 0;
            llama_set_embeddings_layer_inp_rows(ctx_tgt, (uint32_t) ctx_rows, (uint32_t) min_rows);
            g_dflash_win = { ctx_tgt, ctx_rows, min_rows };
            LOG_INF("%s: DFlash row window: the draft sees the last %d prompt rows (min ubatch rows %d)\n", __func__, ctx_rows, min_rows);
        }

        const char * e_win = getenv("LLAMA_DFLASH_DRAFT_WIN");
        const bool is_dspark = this->type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;
        const int32_t auto_swa_win = (!is_lilicorr && !is_dspark) ? llama_model_dflash_swa_window(model_dft) : 0;
        // arifi v1.1.6: for all-SWA DFlash/DFlash2/DSpine drafters, any prompt token older than n_swa is evicted
        // from the drafter's SWA KV cache before generation starts anyway. Auto-setting draft_win = n_swa skips
        // 75-99% of wasted drafter injection compute on 32K-250K+ prompts while producing an identical final draft KV.
        // Opt-out: LLAMA_DFLASH_DRAFT_WIN=0 injects every prompt row.
        draft_win_auto = !is_lilicorr && e_win == nullptr && auto_swa_win > 0;
        draft_win = is_lilicorr ? 0 : (e_win ? std::max(0, atoi(e_win)) : auto_swa_win);
        win_floor.assign(n_seq, 0);
        if (draft_win > 0) {
            LOG_INF("%s: DFlash draft window: only the last %d prompt rows of a request are injected into the draft (%s)\n",
                    __func__, draft_win, e_win ? "LLAMA_DFLASH_DRAFT_WIN" : "auto all-SWA");
        }
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}
    virtual bool needs_per_seq_inject() const { return false; }

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (dflash_auto_conf && seq_id < (llama_seq_id) dflash_dyn_conf.size()) {
            dflash_dyn_conf[seq_id] = 0.0;
            dflash_ema_acc[seq_id]  = 0.70;
            dflash_last_len[seq_id] = 0;
            dflash_last_cap[seq_id] = 0;
        }
        vocab_ctrl.begin(seq_id, prompt);

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }

    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        // lane-310 row window: every row is injected (the draft KV needs consecutive positions); with the window on, the
        // rows before it carry the first KV-shared layer's input in the slots of the higher taps (approximate features)

        // ArifiLabs v1.3.1 (RQ-04): batch multi-sequence DFlash/DFlash2 injection into ONE ctx_dft decode
        // instead of N_SLOTS serial calls (build_inject() is 100% per-token independent: fc + norm + KV store).
        // Cuts ctx_dft injection submits, reallocs, and weight reads by 4x at -np 4 and 8x at -np 8!
        static const bool batch_inject_multi = [] {
            const char * e = std::getenv("LLAMA_DFLASH_BATCH_INJECT");
            return !(e != nullptr && e[0] == '0' && e[1] == '\0');
        }();
        int32_t n_active_seqs = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] >= 0) {
                ++n_active_seqs;
            }
        }
        if (batch_inject_multi && n_active_seqs > 1 && !needs_per_seq_inject()) {
            struct inject_item {
                int32_t      row;
                llama_seq_id seq_id;
            };
            std::vector<inject_item> all_items;
            all_items.reserve((size_t) batch_in.size());
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
                if (has_embeddings && i_batch_end[seq_id] > i_batch_beg[seq_id] && pos_pinned) {
                    continue;
                }
                const size_t seq_start = all_items.size();
                for (int32_t k = i_batch_beg[seq_id]; k <= i_batch_end[seq_id]; ++k) {
                    if (batch_in.tokens[k].seq_id != seq_id) {
                        continue;
                    }
                    if (seq_id >= (llama_seq_id) win_floor.size() || batch_in.tokens[k].pos[0] >= win_floor[seq_id]) {
                        all_items.push_back({ k, seq_id });
                    }
                }
                if (all_items.size() > seq_start) {
                    const llama_pos first_pos = batch_in.tokens[all_items[seq_start].row].pos[0];
                    const llama_pos p0        = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (p0 >= 0 && first_pos > p0 + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                }
            }
            const int32_t n_total = (int32_t) all_items.size();
            for (int32_t offset = 0; offset < n_total; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_total - offset);
                if (use_dev_features) {
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const auto    & it         = all_items[offset + i];
                        const llama_pos p          = batch_in.tokens[it.row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(it.row, pos_arr, it.seq_id, false);
                    }
                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: batched llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    continue;
                }
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) all_items[offset + i].row * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }
                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const auto    & it         = all_items[offset + i];
                    const llama_pos p          = batch_in.tokens[it.row].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, it.seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: batched llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
            }
            return true;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && i_batch_end[seq_id] > i_batch_beg[seq_id] && pos_pinned) {
                continue;
            }

            std::vector<int32_t> rows;
            for (int32_t k = i_batch_beg[seq_id]; k <= i_batch_end[seq_id]; ++k) {
                if (batch_in.tokens[k].seq_id != seq_id) {
                    continue;
                }
                if (seq_id >= (llama_seq_id) win_floor.size() || batch_in.tokens[k].pos[0] >= win_floor[seq_id]) {
                    rows.push_back(k);
                }
            }
            const int32_t n_rows = (int32_t) rows.size();

            if (n_rows > 0) {
                const llama_pos first_pos = batch_in.tokens[rows[0]].pos[0];
                const llama_pos p0        = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (p0 >= 0 && first_pos > p0 + 1) {
                    // Draft window skipped [p0 + 1, first_pos): clear stale out-of-window prefix in ctx_dft
                    // so non-M-RoPE all-SWA drafters (e.g. Inkling-2-Mini, Nemotron-3.5-Bolt) accept the new window.
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = rows[offset + i];
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) rows[offset + i] * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[rows[offset + i]].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    bool process_rows(llama_seq_id seq_id, const common_batch & batch_in, const std::vector<int32_t> & rows_in) override {
        if (rows_in.empty() || seq_id < 0 || seq_id >= (llama_seq_id) n_seq || batch_in.size() <= 0) {
            return true;
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        std::vector<int32_t> rows;
        rows.reserve(rows_in.size());
        for (const int32_t k : rows_in) {
            if (k >= 0 && k < batch_in.size() &&
                (seq_id >= (llama_seq_id) win_floor.size() || batch_in.tokens[k].pos[0] >= win_floor[seq_id])) {
                rows.push_back(k);
            }
        }
        const int32_t n_rows = (int32_t) rows.size();
        if (n_rows <= 0) {
            return true;
        }
        const llama_pos first_pos = batch_in.tokens[rows[0]].pos[0];
        const llama_pos p0        = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (p0 >= 0 && first_pos > p0 + 1) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
        }

        for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);
            if (use_dev_features) {
                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const int32_t   row        = rows[offset + i];
                    const llama_pos p          = batch_in.tokens[row].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
                continue;
            }
            features_buf.resize((size_t) n_chunk * n_embd_enc);
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                if (!layer) {
                    GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                }
                for (int32_t i = 0; i < n_chunk; ++i) {
                    float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                    const float * src = layer + (size_t) rows[offset + i] * n_embd_tgt;
                    std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                }
            }
            batch_inject.clear();
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos p = batch_in.tokens[rows[offset + i]].pos[0];
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            if (rc != 0) {
                LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        __func__, rc, (int) n_chunk, (int) offset);
                return false;
            }
            store_context_features(seq_id, n_chunk);
        }
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        // DFlash/DFlash2 block graphs require uniform block_size per batch (n_tokens == n_seqs_unq * block_size).
        // Group drafting sequences by block length so mixed-dp.n_max multi-slot tails never mix lengths in one decode.
        std::vector<int32_t> req_len(n_seq, 0);
        std::vector<int32_t> lens;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            const int32_t n_draft = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            req_len[seq_id] = n_block_tokens;
            if (std::find(lens.begin(), lens.end(), n_block_tokens) == lens.end()) {
                lens.push_back(n_block_tokens);
            }
        }
        if (lens.empty()) {
            return;
        }

        for (const int32_t target_len : lens) {
        batch.clear();

        // build one batch holding every drafting sequence's noise block of length target_len into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (req_len[seq_id] != target_len) {
                continue;
            }
            auto & dp = dparams[seq_id];

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_block_tokens = target_len;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            continue;
        }

        // decode all sequence's noise block in a single batch
        vocab_ctrl.apply_for_batch(ctx_dft, dparams);
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            continue;
        }

        // ArifiLabs v1.3.1 (RQ-04): on hybrid/recurrent targets (which require equal_seqs ubatches in split_equal),
        // truncating individual slots to different draft lengths forces split_equal to serialize N slots into N
        // separate full-model target forward passes! Keep uniform draft lengths whenever >=2 slots draft together.
        static const bool multi_uniform_env = [] {
            const char * e = std::getenv("LLAMA_DFLASH_MULTI_UNIFORM");
            return !(e != nullptr && e[0] == '0' && e[1] == '\0');
        }();
        int32_t n_batch_seqs = 0;
        for (llama_seq_id sid = 0; sid < (llama_seq_id) n_seq; ++sid) {
            if (i_block_beg[sid] >= 0) { ++n_batch_seqs; }
        }
        const bool tgt_split_equal = multi_uniform_env && n_batch_seqs >= 2 && this->params.ctx_tgt != nullptr &&
            (llama_model_is_hybrid(llama_get_model(this->params.ctx_tgt)) ||
             llama_model_is_recurrent(llama_get_model(this->params.ctx_tgt)));

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            const double cur_conf = (!tgt_split_equal && dflash_auto_conf && seq_id < (llama_seq_id) dflash_dyn_conf.size()) ? dflash_dyn_conf[seq_id] : 0.0;
            double chain = 1.0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample(smpl, ctx_dft, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;
                const float p0 = cur_p->data[0].p;

                if (p0 < params.p_min) {
                    break;
                }
                if (cur_conf > 0.0 && (chain *= (double) p0) < cur_conf) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
            if (dflash_auto_conf && seq_id < (llama_seq_id) dflash_last_len.size()) {
                dflash_last_len[seq_id] = (int32_t) result.size();
                dflash_last_cap[seq_id] = std::max(0, n_block_tokens - 1);
            }
        }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }
        if (dflash_auto_conf && seq_id >= 0 && seq_id < (llama_seq_id) dflash_last_len.size()) {
            const int32_t dlen = dflash_last_len[seq_id];
            const int32_t dcap = dflash_last_cap[seq_id];
            if (dlen == 0) {
                if (dflash_dyn_conf[seq_id] > 0.0) {
                    dflash_dyn_conf[seq_id] = (dflash_dyn_conf[seq_id] <= 0.08) ? 0.0 : dflash_dyn_conf[seq_id] * 0.5;
                }
            } else {
                const double step_acc = std::min(1.0, (double) n_accepted / (double) dlen);
                dflash_ema_acc[seq_id] = 0.70 * dflash_ema_acc[seq_id] + 0.30 * step_acc;
                const double lo_acc = (dcap >= 12) ? 0.45 : 0.38;
                const double hi_acc = (dcap >= 12) ? 0.72 : 0.62;
                if (step_acc >= 0.999 && dlen < dcap && dflash_dyn_conf[seq_id] > 0.0) {
                    dflash_dyn_conf[seq_id] = (dflash_dyn_conf[seq_id] <= 0.12) ? 0.0 : dflash_dyn_conf[seq_id] * 0.5;
                } else if (dflash_ema_acc[seq_id] < lo_acc && dlen >= 3) {
                    dflash_dyn_conf[seq_id] = std::min(0.45, std::max(dflash_dyn_conf[seq_id] + 0.06, 0.12));
                } else if (dflash_ema_acc[seq_id] > hi_acc && dlen < dcap && dflash_dyn_conf[seq_id] > 0.0) {
                    dflash_dyn_conf[seq_id] = std::max(0.0, dflash_dyn_conf[seq_id] - 0.08);
                } else if (dlen <= 1 && dflash_dyn_conf[seq_id] > 0.08 && dflash_ema_acc[seq_id] >= 0.55) {
                    dflash_dyn_conf[seq_id] *= 0.5;
                }
            }
            dflash_last_len[seq_id] = 0;
        }
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;
    bool has_conf_head      = false;
    arifi_auto_conf_state dspark_ac;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        {
            char buf[16] = {};
            has_conf_head =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
        }
        if (this->params.p_min > 0.0f && !has_conf_head) {
            throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
        }

        {
            const llama_model * model_tgt = llama_get_model(this->params.ctx_tgt);
            const bool moe_tgt = arifi_model_is_moe(model_tgt);
            double fixed_c = 0.0;
            bool explicit_c = false;
            bool enable_auto = (this->params.p_min <= 0.0f);
            if (const char * s = std::getenv("LLAMA_DSPARK_DRAFT_CONF")) {
                fixed_c = std::atof(s);
                explicit_c = true;
                enable_auto = false;
            } else if (const char * s = std::getenv("LLAMA_DSPARK_AUTOCONF")) {
                enable_auto = enable_auto && (std::atoi(s) != 0);
            }
            const double floor_c = moe_tgt ? (has_conf_head ? 0.35 : 0.25) : 0.0;
            const double prior_c = moe_tgt ? (has_conf_head ? 0.45 : 0.35) : 0.0;
            const double max_c   = moe_tgt ? (has_conf_head ? 0.65 : 0.48) : 0.45;
            dspark_ac.init(n_seq, moe_tgt, fixed_c, explicit_c, enable_auto,
                    /*floor_c=*/ floor_c,
                    /*init_c=*/ prior_c,
                    /*max_c=*/ max_c);
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s, has_conf_head=%s, auto_conf=%d (init=%.2f, fixed=%.2f, moe_tgt=%d)\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false",
                has_conf_head ? "true" : "false", (int) dspark_ac.enabled, dspark_ac.init_conf, dspark_ac.fixed_conf, (int) dspark_ac.is_moe_tgt);

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    bool needs_per_seq_inject() const override { return has_markov_context; }
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }
        dspark_ac.reset_seq(seq_id);

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        dspark_ac.on_accept(seq_id, n_accepted, is_other);
        common_speculative_impl_draft_dflash::accept(seq_id, n_accepted, is_other);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        // DSpark/DSpine block graphs require uniform block_size per batch (n_tokens == n_seqs_unq * block_size).
        std::vector<int32_t> req_len(n_seq, 0);
        std::vector<int32_t> lens;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            const int32_t n_draft = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);
            if (n_block_tokens <= 0 || (uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }
            req_len[seq_id] = n_block_tokens;
            if (std::find(lens.begin(), lens.end(), n_block_tokens) == lens.end()) {
                lens.push_back(n_block_tokens);
            }
        }
        if (lens.empty()) {
            return;
        }

        for (const int32_t target_len : lens) {
        batch.clear();

        // build one batch holding every drafting sequence's noise block of length target_len into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (req_len[seq_id] != target_len) {
                continue;
            }
            auto & dp = dparams[seq_id];

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;
            const int32_t n_block_tokens = target_len;

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            continue;
        }

        if (has_markov_context) {
            bool any_sampled = false;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] >= 0 && sampled[seq_id]) {
                    any_sampled = true;
                    break;
                }
            }
            llama_set_dspark_greedy(ctx_dft, !any_sampled);
        }

        // decode all sequence's noise block in a single batch
        vocab_ctrl.apply_for_batch(ctx_dft, dparams);
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            continue;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;
            const int32_t draft_cap   = std::max(0, n_block_tokens - i_draft_beg);
            const double  cur_conf    = dspark_ac.threshold(seq_id);

            if (sampled[seq_id]) {
                // the tokens the graph drew, and the distribution q each one was drawn from
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                double chain = 1.0;
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    const int32_t n_cand = (int32_t) row[1];
                    // row[2 + n_cand] is max_k q_i[k] (sorted descending in graph), independent of slot i's draw u_i
                    if (cur_conf > 0.0 && n_cand > 0 && (chain *= (double) row[2 + n_cand]) < cur_conf) {
                        break;
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(n_cand);
                    for (int32_t k = 0; k < n_cand; ++k) {
                        const float p = row[2 + n_cand + k];
                        q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    dp.result_q->clear();
                }
                dspark_ac.record_draft(seq_id, (int32_t) result.size(), draft_cap);
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence / AutoConf threshold
            const float * conf = (has_conf_head && (params.p_min > 0.0f || cur_conf > 0.0))
                    ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            double chain = 1.0;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf) {
                    const float c = conf[(size_t) idx * n_embd_dec];
                    if ((params.p_min > 0.0f && c < params.p_min) || (cur_conf > 0.0 && c < cur_conf)) {
                        break;
                    }
                }

                common_sampler_sample(smpl, ctx_dft, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                if (!conf && cur_conf > 0.0 && (chain *= (double) cur_p->data[0].p) < cur_conf) {
                    break;
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
            dspark_ac.record_draft(seq_id, (int32_t) result.size(), draft_cap);
        }
        }
    }
};

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;
    double  draft_conf     = 0.0; // PL-LI-333 chain-confidence stop (row 106); 0 = off
    bool    draft_conf_explicit = false;
    bool    auto_conf      = true; // ArifiLabs v1.2.6: online EMA self-calibrating draft_conf
    bool    use_dp         = false; // UBTree exact Expected-Accepted-Length Bellman DP
    bool    tree_enabled   = true;  // ArifiLabs v1.3.1: Ocyroe 2-branch shared-prefix optimal tree-spec (pure-attention models; 0 env vars)
    int32_t tree_branch_len = 3;    // shared-prefix optimal budget: fork_d=0 -> (3,3) = 1+3+3=7; fork_d=1 -> (3,3) = 1+1+2+2=6 (beats L=4 on code!)
    float   tree_gain_min  = 1.04f; // require E_tree > E_lin * tree_gain_min
    float   tree_alt_min   = 0.15f; // require runner-up marginal gain >= 0.15 expected tokens

    // Per-sequence online AutoConf closed-loop state (unified across DSpark/DFly2/D-MTP/LiliCorr/DFlash2)
    arifi_auto_conf_state dflash2_ac;

    // Bellman DP scratch buffers (reused across rounds)
    std::vector<float>   dp_val_next;
    std::vector<float>   dp_val_cur;
    std::vector<int32_t> dp_best_k;
    std::vector<float>   dp_best_p;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);
        selector_top_k = llama_model_dflash_selector_top_k(model_dft);
        const bool has_depth_scales = llama_model_dflash_selector_has_depth_scales(model_dft);
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        if (const char * s = std::getenv("LLAMA_DFLASH2_AUTOCONF")) {
            auto_conf = std::atoi(s) != 0;
        }

        // LLAMA_DFLASH2_DP: "0" = force greedy, "1" = force Bellman DP;
        // unset = ON automatically when UBTree per-depth selector scales are present, OFF for legacy DFlash2.
        if (const char * s = std::getenv("LLAMA_DFLASH2_DP")) {
            use_dp = std::atoi(s) != 0;
        } else {
            use_dp = has_depth_scales;
        }

        if (const char * s = std::getenv("LLAMA_ARIFI_SPEC_TREE")) {
            tree_enabled = s[0] != '0';
        }
        if (const char * s = std::getenv("LLAMA_ARIFI_SPEC_TREE_LEN"); s != nullptr && *s) {
            tree_branch_len = std::clamp(std::atoi(s), 2, 7);
        }
        if (const char * s = std::getenv("LLAMA_ARIFI_SPEC_TREE_GAIN"); s != nullptr && *s) {
            tree_gain_min = std::max(0.5f, (float) std::atof(s));
        }
        if (const char * s = std::getenv("LLAMA_ARIFI_SPEC_TREE_ALT_MIN"); s != nullptr && *s) {
            tree_alt_min = std::max(0.0f, (float) std::atof(s));
        }

        // LLAMA_SPEC_DRAFT_CONF=P sets a fixed chain-confidence stop (0 = off).
        // Unset: preserve calibrated 0.35 prior for qwen4exp / dspine (and 0.35 floor for wide n_max>=12 blocks
        // like Ornith n=15); MoE targets (e.g. GLM-5.3-460B NVMe MoE) start at 0.42 (floor 0.30, max 0.55) to trim
        // doomed speculative tail tokens before paying MoE/NVMe expert faults; dense targets probe-start at 0.0.
        const llama_model * model_tgt = llama_get_model(this->params.ctx_tgt);
        const bool moe_tgt = arifi_model_is_moe(model_tgt);
        double floor_c = 0.0;
        double init_c  = 0.0;
        double max_c   = 0.45;
        if (const char * s = std::getenv("LLAMA_SPEC_DRAFT_CONF")) {
            draft_conf = std::atof(s);
            draft_conf_explicit = true;
            auto_conf = false;
        } else {
            char arch[64] = {};
            if (model_tgt && llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch)) >= 0 &&
                std::strcmp(arch, "qwen4exp") == 0) {
                draft_conf = 0.35;
                auto_conf  = false; // qwen4exp is already calibrated at 0.35 (89.7 peak, 41.3 @ 64K)
            } else if (model_tgt && std::strcmp(arch, "nemochonk") == 0) {
                // NemoChonk-95B has 512 experts (10 active/tok = +0.78 GB/draft token); tighter 0.45 floor beats 0.35 (+7.6..8.3%)
                draft_conf = 0.45;
                floor_c    = 0.40;
                init_c     = 0.45;
                max_c      = 0.55;
            } else if (llama_model_dflash_is_dspine(model_dft)) {
                draft_conf = 0.35;
                auto_conf  = false;
            } else if (block_size >= 13) {
                draft_conf = 0.35; // wide n>=12 blocks (e.g. Ornith n=15) floor at 0.35 (82.5 peak, 32.6 @ 64K)
                floor_c    = 0.35;
                init_c     = 0.35;
                max_c      = 0.45;
            } else if (moe_tgt && llama_moe_pool_is_active()) {
                // ArifiLabs Bonus L2 (v1.3.0 hardware-adaptive): apply the 0.30/0.42 floor strictly to
                // NVMe-streamed MoE targets (where wasted tail tokens cause ~20 NVMe faults), NOT VRAM-resident MoEs.
                floor_c    = 0.30;
                init_c     = 0.42;
                max_c      = 0.55;
            }
        }

        dflash2_ac.init(n_seq, moe_tgt, draft_conf, draft_conf_explicit, auto_conf,
                /*floor_c=*/ floor_c, /*init_c=*/ init_c, /*max_c=*/ max_c);

        LOG_INF("%s: DFlash2 selector top_k = %d, depth_scales = %d, dp = %d, draft_conf = %.3f, auto_conf = %d (init=%.2f, floor=%.2f, moe_tgt=%d)\n",
                __func__, selector_top_k, (int) has_depth_scales, (int) use_dp, draft_conf, (int) dflash2_ac.enabled,
                dflash2_ac.init_conf, dflash2_ac.floor_conf, (int) dflash2_ac.is_moe_tgt);

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
            dflash2_ac.reset_seq(seq_id);
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        dflash2_ac.on_accept(seq_id, n_accepted, is_other);
        common_speculative_impl_draft_dflash::accept(seq_id, n_accepted, is_other);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        // DFlash2 conv/selector graphs require uniform block_size per batch (n_tokens == n_seqs_unq * block_size).
        // Group drafting sequences by block length so mixed-dp.n_max multi-slot tails never hit dflash2.cpp:76 assert.
        std::vector<int32_t> req_len(n_seq, 0);
        std::vector<int32_t> lens;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            const int32_t n_draft = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            req_len[seq_id] = n_block_tokens;
            if (std::find(lens.begin(), lens.end(), n_block_tokens) == lens.end()) {
                lens.push_back(n_block_tokens);
            }
        }
        if (lens.empty()) {
            return;
        }

        for (const int32_t target_len : lens) {
        batch.clear();

        // build one batch holding every drafting sequence's noise block of length target_len into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (req_len[seq_id] != target_len) {
                continue;
            }
            auto & dp = dparams[seq_id];

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_block_tokens = target_len;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            continue;
        }

        // decode all sequence's noise block in a single batch
        vocab_ctrl.apply_for_batch(ctx_dft, dparams);
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            continue;
        }

        // ArifiLabs v1.3.1 (RQ-04): on hybrid/recurrent targets (split_equal), keep uniform draft length across
        // >=2 concurrent slots instead of truncating each slot to a different length (which serializes N slots into N
        // separate target forward passes!). Opt-out: LLAMA_DFLASH_MULTI_UNIFORM=0.
        static const bool multi_uniform_env = [] {
            const char * e = std::getenv("LLAMA_DFLASH_MULTI_UNIFORM");
            return !(e != nullptr && e[0] == '0' && e[1] == '\0');
        }();
        int32_t n_batch_seqs = 0;
        for (llama_seq_id sid = 0; sid < (llama_seq_id) n_seq; ++sid) {
            if (i_block_beg[sid] >= 0) { ++n_batch_seqs; }
        }
        const bool tgt_split_equal = multi_uniform_env && n_batch_seqs >= 2 && this->params.ctx_tgt != nullptr &&
            (llama_model_is_hybrid(llama_get_model(this->params.ctx_tgt)) ||
             llama_model_is_recurrent(llama_get_model(this->params.ctx_tgt)));

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            const double cur_draft_conf = tgt_split_equal ? 0.0 : dflash2_ac.threshold(seq_id);
            double lin_expected_acc = 0.0;
            if (use_dp && !sample && n_block_tokens > 1) {
                // Exact Expected-Accepted-Length Bellman DP over the D x K x K transition matrix:
                //   E[D][k] = 0
                //   E[t][p] = max_k P(k | p, t) * (1 + E[t+1][k])
                // where P(k | p, t) = softmax_k(L[t, p, :]) over k = 0..K-1.
                const int32_t D = n_block_tokens - 1;
                const int32_t K = selector_top_k;

                dp_val_next.assign((size_t) K, 0.0f);
                dp_val_cur .resize((size_t) K);
                dp_best_k  .resize((size_t) D * (size_t) K);
                dp_best_p  .resize((size_t) D * (size_t) K);
                probs      .resize((size_t) K);

                for (int32_t t = D - 1; t >= 0; --t) {
                    const float * row = lattice + (size_t) (beg + t + 1) * n_embd_dec;
                    const int32_t n_pred = (t == 0) ? 1 : K;
                    for (int32_t p = 0; p < n_pred; ++p) {
                        const float * scores = row + K + (size_t) p * K;
                        float max_s = scores[0];
                        for (int32_t k = 1; k < K; ++k) {
                            if (scores[k] > max_s) {
                                max_s = scores[k];
                            }
                        }
                        float sum = 0.0f;
                        for (int32_t k = 0; k < K; ++k) {
                            const float e = std::exp(scores[k] - max_s);
                            probs[k] = e;
                            sum += e;
                        }
                        const float inv_sum = 1.0f / sum;

                        int32_t best_k = 0;
                        float   best_v = -1.0f;
                        float   best_p = 0.0f;
                        for (int32_t k = 0; k < K; ++k) {
                            const float pk = probs[k] * inv_sum;
                            const float v  = pk * (1.0f + dp_val_next[k]);
                            if (v > best_v) {
                                best_v = v;
                                best_k = k;
                                best_p = pk;
                            }
                        }
                        dp_val_cur[p] = best_v;
                        dp_best_k[(size_t) t * K + p] = best_k;
                        dp_best_p[(size_t) t * K + p] = best_p;
                    }
                    std::swap(dp_val_next, dp_val_cur);
                }

                // Forward trace from anchor predecessor p = 0 at t = 0
                double chain = 1.0;
                int32_t p = 0;
                for (int32_t t = 0; t < D; ++t) {
                    const int32_t k      = dp_best_k[(size_t) t * K + p];
                    const float   step_p = dp_best_p[(size_t) t * K + p];
                    if (params.p_min > 0.0f && step_p < params.p_min) {
                        break;
                    }
                    if (cur_draft_conf > 0.0 && (chain * (double) step_p) < cur_draft_conf) {
                        break;
                    }
                    chain *= (double) step_p;
                    lin_expected_acc += chain;
                    const float * row = lattice + (size_t) (beg + t + 1) * n_embd_dec;
                    result.push_back((llama_token) row[k]);
                    p = k;
                }
            } else {
                // lane-310 PL-LI-333 (Strata eeb21d0e/73a470da, row 106): draft_conf = P ends the window where the PRODUCT of
                // the selector's top probabilities so far falls below P (the chance every draft holds); set in the constructor.
                double chain = 1.0;
                int32_t predecessor = 0;
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                    const int32_t top_k = selector_top_k;
                    const float * scores = row + top_k + (size_t) predecessor * top_k;

                    predecessor = (int32_t) std::distance(scores,
                            std::max_element(scores, scores + top_k));
                    double step_p_greedy = 1.0;
                    if (params.p_min > 0.0f || sample || cur_draft_conf > 0.0 || tree_enabled) {
                        // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                        probs.resize(top_k);
                        float sum = 0.0f;
                        for (int32_t k = 0; k < top_k; ++k) {
                            probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                            sum += probs[k];
                        }
                        // arifi v1.1.5: p_min applies to greedy requests only; probabilistic sampling always uses 0
                        const float eff_p_min = sample ? 0.0f : params.p_min;
                        if (eff_p_min > 0.0f && 1.0f / sum < eff_p_min) {
                            break;
                        }
                        const double eff_draft_conf = cur_draft_conf;
                        float p_sum = sum;
                        if (temp != 1.0f) {
                            p_sum = 0.0f;
                            for (int32_t k = 0; k < top_k; ++k) {
                                p_sum += std::exp(scores[k] - scores[predecessor]);
                            }
                        }
                        step_p_greedy = 1.0 / (double) p_sum;
                        if (eff_draft_conf > 0.0 && (chain * step_p_greedy) < eff_draft_conf) {
                            break;
                        }
                        if (sample) {
                            for (int32_t k = 0; k < top_k; ++k) {
                                probs[k] /= sum;
                            }
                        }
                    }
                    chain *= step_p_greedy;
                    lin_expected_acc += chain;
                    if (sample) {
                        // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                        sorted_idx.resize(top_k);
                        for (int32_t k = 0; k < top_k; ++k) {
                            sorted_idx[k] = k;
                        }
                        std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                        // a round-off overshoot keeps the argmax, which has q > 0
                        double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                        for (const int32_t k : sorted_idx) {
                            u -= probs[k];
                            if (u < 0.0) {
                                predecessor = k;
                                break;
                            }
                        }

                        auto & q = dp.result_q->emplace_back();
                        q.reserve(top_k);
                        for (int32_t k = 0; k < top_k; ++k) {
                            q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                        }
                    }
                    result.push_back((llama_token) row[predecessor]);
                }
            }

            // ArifiLabs v1.3.1: Ocyroe 2-branch shared-prefix optimal tree-spec extractor (0 extra draft passes).
            // With shared-prefix multi-seq batching on pure-KV models:
            //   fork_depth=0 -> primary L_b (4) + alt L_alt=max(2, L_b-1) (3) + 1 shared root = 8 tokens (single BN=8 tile!)
            //   fork_depth=1 -> primary L_b (4) + alt L_b (4) sharing root + d[0] = 1+1+3+3 = 8 tokens!
            if (tree_enabled && dp.alt_result != nullptr && n_block_tokens >= 4) {
                const int32_t D     = n_block_tokens - 1;
                const int32_t K     = selector_top_k;
                const int32_t L_b   = std::min<int32_t>({ D, tree_branch_len, dp.n_max > 0 ? dp.n_max : D });
                const int32_t L_alt = (L_b >= 4) ? (L_b - 1) : L_b; // keeps 1 + L_b + L_alt <= 8 for fork_depth=0
                if (L_b >= 2 && K >= 2) {
                    if (!sample) {
                        std::vector<float>   tv_next((size_t) K, 0.0f);
                        std::vector<float>   tv_cur((size_t) K, 0.0f);
                        std::vector<int32_t> t_best_k((size_t) L_b * (size_t) K, 0);
                        std::vector<float>   t_val_at_1((size_t) K, 0.0f);
                        std::vector<float>   t_val_at_2((size_t) K, 0.0f);
                        probs.resize((size_t) K);

                        for (int32_t t = L_b - 1; t >= 0; --t) {
                            if (t == 1) { t_val_at_2 = tv_next; }
                            if (t == 0) { t_val_at_1 = tv_next; }
                            const float * row = lattice + (size_t) (beg + t + 1) * n_embd_dec;
                            const int32_t n_pred = (t == 0) ? 1 : K;
                            for (int32_t p = 0; p < n_pred; ++p) {
                                const float * scores = row + K + (size_t) p * K;
                                float max_s = scores[0];
                                for (int32_t k = 1; k < K; ++k) { if (scores[k] > max_s) { max_s = scores[k]; } }
                                float sum = 0.0f;
                                for (int32_t k = 0; k < K; ++k) { probs[k] = std::exp(scores[k] - max_s); sum += probs[k]; }
                                const float inv_sum = 1.0f / sum;
                                int32_t bk = 0;
                                float   bv = -1.0f;
                                for (int32_t k = 0; k < K; ++k) {
                                    const float v = (probs[k] * inv_sum) * (1.0f + tv_next[k]);
                                    if (v > bv) { bv = v; bk = k; }
                                }
                                tv_cur[p] = bv;
                                t_best_k[(size_t) t * K + p] = bk;
                            }
                            std::swap(tv_next, tv_cur);
                        }

                        // Exact Bellman values for shorter alt branch L_alt (when L_alt < L_b) at fork_depth=0
                        std::vector<float>   t_val_at_1_alt = t_val_at_1;
                        std::vector<int32_t> t_best_k_alt   = t_best_k;
                        if (L_alt < L_b) {
                            std::fill(tv_next.begin(), tv_next.end(), 0.0f);
                            t_best_k_alt.assign((size_t) L_alt * (size_t) K, 0);
                            for (int32_t t = L_alt - 1; t >= 1; --t) {
                                const float * row = lattice + (size_t) (beg + t + 1) * n_embd_dec;
                                for (int32_t p = 0; p < K; ++p) {
                                    const float * scores = row + K + (size_t) p * K;
                                    float max_s = scores[0];
                                    for (int32_t k = 1; k < K; ++k) { if (scores[k] > max_s) { max_s = scores[k]; } }
                                    float sum = 0.0f;
                                    for (int32_t k = 0; k < K; ++k) { probs[k] = std::exp(scores[k] - max_s); sum += probs[k]; }
                                    const float inv_sum = 1.0f / sum;
                                    int32_t bk = 0;
                                    float   bv = -1.0f;
                                    for (int32_t k = 0; k < K; ++k) {
                                        const float v = (probs[k] * inv_sum) * (1.0f + tv_next[k]);
                                        if (v > bv) { bv = v; bk = k; }
                                    }
                                    tv_cur[p] = bv;
                                    t_best_k_alt[(size_t) t * K + p] = bk;
                                }
                                std::swap(tv_next, tv_cur);
                            }
                            t_val_at_1_alt = tv_next;
                        }

                        const float * row0 = lattice + (size_t) (beg + 1) * n_embd_dec;
                        const float * sc0  = row0 + K;
                        float max0 = sc0[0];
                        for (int32_t k = 1; k < K; ++k) { if (sc0[k] > max0) { max0 = sc0[k]; } }
                        float sum0 = 0.0f;
                        for (int32_t k = 0; k < K; ++k) { probs[k] = std::exp(sc0[k] - max0); sum0 += probs[k]; }
                        const float inv0 = 1.0f / sum0;
                        int32_t k0 = -1, k1 = -1;
                        float s0 = -1.0f, s1 = -1.0f, p_k0 = 0.0f;
                        for (int32_t k = 0; k < K; ++k) {
                            const float pk = probs[k] * inv0;
                            const float v  = pk * (1.0f + t_val_at_1[k]);
                            if (v > s0) {
                                s0 = v; k0 = k; p_k0 = pk;
                            }
                        }
                        for (int32_t k = 0; k < K; ++k) {
                            if (k == k0) { continue; }
                            const float pk = probs[k] * inv0;
                            const float v  = pk * (1.0f + t_val_at_1_alt[k]);
                            if (v > s1) {
                                s1 = v; k1 = k;
                            }
                        }
                        const float e_d0 = s0 + std::max(0.0f, s1);
                        const float m_d0 = std::max(0.0f, s1);

                        int32_t j0 = -1, j1 = -1;
                        float e_d1 = -1.0f, m_d1 = 0.0f;
                        if (L_b >= 3 && k0 >= 0) {
                            const float * row1 = lattice + (size_t) (beg + 2) * n_embd_dec;
                            const float * sc1  = row1 + K + (size_t) k0 * K;
                            float max1 = sc1[0];
                            for (int32_t j = 1; j < K; ++j) { if (sc1[j] > max1) { max1 = sc1[j]; } }
                            float sum1 = 0.0f;
                            for (int32_t j = 0; j < K; ++j) { probs[j] = std::exp(sc1[j] - max1); sum1 += probs[j]; }
                            const float inv1 = 1.0f / sum1;
                            float u0 = -1.0f, u1 = -1.0f;
                            for (int32_t j = 0; j < K; ++j) {
                                const float pj = probs[j] * inv1;
                                const float v  = pj * (1.0f + t_val_at_2[j]);
                                if (v > u0) {
                                    u1 = u0; j1 = j0;
                                    u0 = v;  j0 = j;
                                } else if (v > u1) {
                                    u1 = v;  j1 = j;
                                }
                            }
                            e_d1 = p_k0 * (1.0f + u0 + std::max(0.0f, u1));
                            m_d1 = p_k0 * std::max(0.0f, u1);
                        }

                        const bool use_d1 = (e_d1 > e_d0 && j0 >= 0 && j1 >= 0);
                        const int32_t best_d = use_d1 ? 1 : 0;
                        const float   e_tree = use_d1 ? e_d1 : e_d0;
                        const float   alt_m  = use_d1 ? m_d1 : m_d0;

                        if (k0 >= 0 && (best_d == 0 ? k1 >= 0 : (j0 >= 0 && j1 >= 0)) &&
                            e_tree > (float) lin_expected_acc * tree_gain_min && alt_m >= tree_alt_min) {
                            llama_tokens b0, b1;
                            b0.reserve(L_b);
                            b1.reserve(best_d == 0 ? L_alt : L_b);
                            auto trace_tail = [&](llama_tokens & dst, int32_t start_t, int32_t len, int32_t cur_k, const std::vector<int32_t> & bk_tbl) {
                                for (int32_t t = start_t; t < len; ++t) {
                                    const float * rw = lattice + (size_t) (beg + t + 1) * n_embd_dec;
                                    dst.push_back((llama_token) rw[cur_k]);
                                    if (t + 1 < len) {
                                        cur_k = bk_tbl[(size_t) (t + 1) * K + cur_k];
                                    }
                                }
                            };
                            if (best_d == 0) {
                                trace_tail(b0, 0, L_b,   k0, t_best_k);
                                trace_tail(b1, 0, L_alt, k1, t_best_k_alt);
                            } else {
                                const llama_token tok_t1 = (llama_token) row0[k0];
                                b0.push_back(tok_t1);
                                b1.push_back(tok_t1);
                                trace_tail(b0, 1, L_b, j0, t_best_k);
                                trace_tail(b1, 1, L_b, j1, t_best_k);
                            }
                            const size_t exp_b1 = (size_t) (best_d == 0 ? L_alt : L_b);
                            if (b0.size() == (size_t) L_b && b1.size() == exp_b1 && b0[best_d] != b1[best_d]) {
                                result            = std::move(b0);
                                *dp.alt_result    = std::move(b1);
                                dp.alt_fork_depth = best_d;
                            }
                        }
                    } else if (dp.result_q && dp.alt_result_q && !result.empty() && !dp.result_q->empty()) {
                        const auto & q0 = (*dp.result_q)[0];
                        const llama_token x0 = result[0];
                        float p_x0 = 0.0f;
                        for (const auto & e : q0) { if (e.id == x0) { p_x0 = e.p; break; } }
                        const float rem_mass = 1.0f - p_x0;
                        const int32_t eff_lb  = std::min<int32_t>((int32_t) result.size(), L_b);
                        const int32_t eff_alt = std::min<int32_t>(eff_lb, L_alt);
                        if (rem_mass >= 0.25f && eff_lb >= 2) {
                            const float * row0 = lattice + (size_t) (beg + 1) * n_embd_dec;
                            std::vector<llama_token_data> q1;
                            q1.reserve(q0.size());
                            float sum_q1 = 0.0f;
                            for (const auto & e : q0) {
                                const float p_adj = (e.id == x0) ? 0.0f : (e.p / rem_mass);
                                q1.push_back({ e.id, e.logit, p_adj });
                                sum_q1 += p_adj;
                            }
                            if (sum_q1 > 0.0f) {
                                int32_t k1 = -1;
                                double u = std::uniform_real_distribution<double>(0.0, (double) sum_q1)(dflash2_rng[seq_id]);
                                for (int32_t k = 0; k < (int32_t) q1.size(); ++k) {
                                    if (q1[k].p <= 0.0f) { continue; }
                                    k1 = k;
                                    u -= q1[k].p;
                                    if (u <= 0.0) { break; }
                                }
                                if (k1 >= 0 && q1[k1].id != x0) {
                                    result.resize(eff_lb);
                                    dp.result_q->resize(eff_lb);
                                    dp.alt_result->clear();
                                    dp.alt_result_q->clear();
                                    dp.alt_result->push_back(q1[k1].id);
                                    dp.alt_result_q->push_back(std::move(q1));
                                    int32_t pred = 0;
                                    for (int32_t k = 0; k < K; ++k) {
                                        if ((llama_token) row0[k] == (*dp.alt_result)[0]) { pred = k; break; }
                                    }
                                    for (int32_t i = 2; i <= eff_alt; ++i) {
                                        const float * rw = lattice + (size_t) (beg + i) * n_embd_dec;
                                        const float * sc = rw + K + (size_t) pred * K;
                                        int32_t best_k = (int32_t) std::distance(sc, std::max_element(sc, sc + K));
                                        probs.resize(K);
                                        float sm = 0.0f;
                                        for (int32_t k = 0; k < K; ++k) {
                                            probs[k] = std::exp((sc[k] - sc[best_k]) / temp);
                                            sm += probs[k];
                                        }
                                        for (int32_t k = 0; k < K; ++k) { probs[k] /= sm; }
                                        sorted_idx.resize(K);
                                        for (int32_t k = 0; k < K; ++k) { sorted_idx[k] = k; }
                                        std::sort(sorted_idx.begin(), sorted_idx.end(), [rw](int32_t a, int32_t b) { return rw[a] < rw[b]; });
                                        double u2 = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                                        pred = best_k;
                                        for (const int32_t k : sorted_idx) {
                                            u2 -= probs[k];
                                            if (u2 < 0.0) { pred = k; break; }
                                        }
                                        auto & qstep = dp.alt_result_q->emplace_back();
                                        qstep.reserve(K);
                                        for (int32_t k = 0; k < K; ++k) { qstep.push_back({ (llama_token) rw[k], sc[k], probs[k] }); }
                                        dp.alt_result->push_back((llama_token) rw[pred]);
                                    }
                                    dp.alt_fork_depth = 0;
                                }
                            }
                        }
                    }
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
                if (dp.alt_result) {
                    dp.alt_result->clear();
                    dp.alt_fork_depth = -1;
                }
                if (dp.alt_result_q) {
                    dp.alt_result_q->clear();
                }
            }
            dflash2_ac.record_draft(seq_id, (int32_t) result.size(), std::max(0, n_block_tokens - 1));
        }
        }
    }
};

// D-MTP (Native MTP T1 -> DFlash2 HC T2..T7 cascade with FrozenT1LowRankResidualConditioner):
//   1. Native target MTP head (own committed-only 1-layer ctx_mtp) predicts T1 and exports head_mix.cur (mtp_t1_hidden).
//   2. DFlash2 HC draft (ctx_dft) takes [A, T1, M1..M6] with mtp_t1_hidden conditioned onto slot 1 (T1) only,
//      runs 5 GatedResidual HC layers + grouped conv + top-k candidate selector on scored_query_slots=[1..6] -> T2..T7.
//   3. Combined 7-token proposal [T1, T2..T7] is verified in one target forward pass (100% lossless / TOKENS_EXACT).
// ArifiLabs v1.2.6: Size-aware drafter/MTP KV cache quantization (when -ctkd/-ctvd were not explicitly passed).
// Tiny / SWA drafter KV caches (<= 128 MiB at F16, e.g. Qwen4 DFlash2 SWA ~30 MiB or 1-layer MTP <= 64K) keep
// lossless F16 to avoid acceptance drops; medium caches (128..512 MiB) cap at lossless Q8_0 (2x savings);
// large caches (> 512 MiB, e.g. Nanbeige/Ornith 64K-256K or Qwen4 1M MTP) inherit target -ctk/-ctv with V >= IQ4_NL.
static void arifi_apply_draft_kv_tier(
        const llama_model * model,
        llama_context_params & cparams,
        bool k_explicit,
        bool v_explicit,
        bool is_mtp,
        const char * tag) {
    static const bool dft_kv_inherit = [] {
        const char * s = std::getenv("LLAMA_ARIFI_DFT_KV_INHERIT");
        return !(s && *s && std::atoi(s) == 0);
    }();
    if (!dft_kv_inherit || (k_explicit && v_explicit) || !model) {
        return;
    }
    if (!v_explicit) {
        if (cparams.type_v == GGML_TYPE_IQ2_NL || cparams.type_v == GGML_TYPE_Q2_K ||
            cparams.type_v == GGML_TYPE_IQ2_XXS || cparams.type_v == GGML_TYPE_IQ2_XS ||
            cparams.type_v == GGML_TYPE_IQ2_S || cparams.type_v == GGML_TYPE_IQ1_S ||
            cparams.type_v == GGML_TYPE_IQ1_M) {
            cparams.type_v = GGML_TYPE_IQ4_NL;
        }
    }
    const bool effective_mtp = is_mtp || (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && llama_model_n_layer_nextn(model) > 0);
    const int64_t n_layer   = effective_mtp
        ? std::max<int64_t>(1, (int64_t) llama_model_n_layer_nextn(model))
        : std::max<int64_t>(1, (int64_t) llama_model_n_layer(model));
    const int64_t n_head    = std::max<int64_t>(1, (int64_t) llama_model_n_head(model));
    const int64_t n_head_kv = std::max<int64_t>(1, (int64_t) llama_model_n_head_kv(model));
    const int64_t n_embd    = std::max<int64_t>(1, (int64_t) llama_model_n_embd(model));
    const int64_t head_dim  = std::max<int64_t>(64, n_embd / n_head);
    int64_t swa = 0;
    int64_t n_layer_swa = 0;
    if (!effective_mtp) {
        swa = llama_model_n_swa(model);
        if (swa <= 0) {
            swa = llama_model_dflash_swa_window(model);
        }
        if (swa > 0) {
            n_layer_swa = llama_model_n_layer_swa(model);
        }
    }
    const int64_t n_layer_full = std::max<int64_t>(0, n_layer - n_layer_swa);
    bool is_qsa_mtp = false;
    if (effective_mtp) {
        char arch[64] = {};
        if (llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch)) > 0) {
            is_qsa_mtp = (std::strcmp(arch, "qwen4exp") == 0 ||
                          std::strcmp(arch, "deepseek41") == 0 ||
                          std::strcmp(arch, "deepseek4") == 0 ||
                          std::strcmp(arch, "nemochonk") == 0);
        }
    }
    const int64_t eff_ctx_swa = (swa > 0 && swa < (int64_t) cparams.n_ctx)
        ? std::min<int64_t>(cparams.n_ctx, swa + (int64_t) cparams.n_ubatch + 256)
        : (int64_t) cparams.n_ctx;
    const int64_t eff_ctx_total = n_layer_swa * eff_ctx_swa + n_layer_full * (int64_t) cparams.n_ctx;
    const double f16_kv_mib = (double)(eff_ctx_total * n_head_kv * head_dim * 4LL) / (1024.0 * 1024.0);
    auto is_sub_q8 = [](ggml_type t) {
        return ggml_is_quantized(t) && t != GGML_TYPE_Q8_0 && t != GGML_TYPE_Q8_1 && t != GGML_TYPE_Q8_K;
    };
    // Dense full-attention MTP layers at > 16K context read the entire KV cache on every draft step;
    // keep inherited quantized KV (with V >= IQ4_NL floor above) so 32K-256K MTP decode stays bandwidth-lean.
    const bool dense_long_mtp = effective_mtp && !is_qsa_mtp && cparams.n_ctx > 16384u;
    if (!dense_long_mtp) {
        if (f16_kv_mib <= 128.0) {
            if (!k_explicit) cparams.type_k = GGML_TYPE_F16;
            if (!v_explicit) cparams.type_v = GGML_TYPE_F16;
        } else if (f16_kv_mib <= 512.0) {
            if (!k_explicit && is_sub_q8(cparams.type_k)) cparams.type_k = GGML_TYPE_Q8_0;
            if (!v_explicit && is_sub_q8(cparams.type_v)) cparams.type_v = GGML_TYPE_Q8_0;
        }
    }
    LOG_INF("%s: %s KV auto-tier: est_f16 = %.1f MiB (n_layer = %" PRId64 " [swa=%" PRId64 ", full=%" PRId64 "], n_ctx = %u, dense_long_mtp = %d) -> type_k = %s, type_v = %s\n",
            __func__, tag, f16_kv_mib, n_layer, n_layer_swa, n_layer_full, cparams.n_ctx, (int) dense_long_mtp, ggml_type_name(cparams.type_k), ggml_type_name(cparams.type_v));
}

struct common_speculative_impl_draft_dmtp final : public common_speculative_impl_draft_dflash {
    llama_context_ptr ctx_mtp;
    common_batch      batch_mtp;

    std::vector<common_sampler_ptr>      smpls_mtp;
    std::vector<common_params_sampling>  smpls_mtp_cfg;
    std::vector<llama_sampler *>         backend_chains_mtp;

    int32_t n_embd_mtp       = 0;
    int32_t n_batch_tgt      = 0;
    int32_t selector_top_k   = 16;
    bool    consecutive_mask = false;
    bool    dev_h_rows       = false; // ArifiLabs v1.4.0: ctx_tgt -> ctx_mtp h_nextn_dev zero-copy
    bool    dev_t1_rows      = false; // ArifiLabs v1.4.0: ctx_mtp -> ctx_dft embd_dev (h_t1) zero-copy
    bool    use_dp           = false; // ArifiLabs v1.3.1: UBTree exact Expected-Accepted-Length Bellman DP for T2..T7
    double  t1_skip_ratio    = 0.75;  // ArifiLabs v1.3.1: skip Phase-2 ctx_dft when t1_prob < tail_conf / t1_skip_ratio (dead-zone guard)
    double  t1_skip_override = -1.0;
    double  draft_conf       = 0.0;
    bool    draft_conf_explicit = false;
    arifi_auto_conf_state dmtp_ac;
    std::vector<float>    dp_val_next;
    std::vector<float>    dp_val_cur;
    std::vector<int32_t>  dp_best_k;
    std::vector<float>    dp_best_p;

    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    struct mtp_row {
        llama_token        tok;
        llama_pos          pos;
        std::vector<float> h;
    };

    std::vector<std::vector<float>>       pending_h;             // [n_seq][n_embd_mtp]
    std::vector<std::vector<float>>       prev_pending_h;        // [n_seq][n_embd_mtp] saved before other-speculator verify
    std::vector<bool>                     has_pending_h;         // [n_seq]
    std::vector<llama_pos>                pending_h_pos;         // [n_seq] target pos that produced pending_h
    std::vector<bool>                     expect_verify;         // [n_seq]
    std::vector<bool>                     anchor_already_in_mtp; // [n_seq] true when draft_dmtp itself ran A in ctx_mtp
    std::vector<llama_pos>                draft_pos0;            // [n_seq]
    std::vector<std::vector<float>>       verify_h;      // [n_seq][n_rows * n_embd_mtp]
    std::vector<int32_t>                  verify_row0;   // [n_seq] start row in ctx_tgt h_nextn_dev when dev_h_rows
    std::vector<std::vector<llama_token>> verify_tok;    // [n_seq]
    std::vector<std::vector<llama_pos>>   verify_pos;    // [n_seq]
    std::vector<std::vector<mtp_row>>     mtp_catchup;   // [n_seq] committed rows queued for next draft()
    std::vector<float>                    dmtp_block_state;

    // Compact FP16 history of target h_nextn per sequence so LCP prefix reuse restores exact h_{pos_beg-1} with zero holes
    static constexpr int32_t              H_HIST_CAP = 16384;
    std::vector<std::vector<ggml_fp16_t>> h_hist_f16;

    void save_h_hist(llama_seq_id seq_id, llama_pos pos, const float * h_row) {
        if (pos < 0 || pos >= H_HIST_CAP) {
            return;
        }
        auto & buf = h_hist_f16[seq_id];
        const size_t need = (size_t) (pos + 1) * (size_t) n_embd_mtp;
        if (buf.size() < need) {
            buf.resize(need, 0);
        }
        ggml_fp32_to_fp16_row(h_row, buf.data() + (size_t) pos * (size_t) n_embd_mtp, n_embd_mtp);
    }

    bool load_h_hist(llama_seq_id seq_id, llama_pos pos, float * dst) const {
        if (pos < 0 || pos >= H_HIST_CAP) {
            return false;
        }
        const auto & buf = h_hist_f16[seq_id];
        const size_t need = (size_t) (pos + 1) * (size_t) n_embd_mtp;
        if (buf.size() < need) {
            return false;
        }
        ggml_fp16_to_fp32_row(buf.data() + (size_t) pos * (size_t) n_embd_mtp, dst, n_embd_mtp);
        return true;
    }

    // Optional diagnostic counters (gated by LLAMA_DMTP_DEBUG=1)
    int      dbg_level       = 0;
    int64_t  dbg_mtp_us      = 0;
    int64_t  dbg_dft_us      = 0;
    int64_t  dbg_rounds      = 0;
    int64_t  dbg_dft_skipped = 0;
    int64_t  dbg_pos_acc[8]  = {};
    int64_t  dbg_pos_tot[8]  = {};
    std::vector<int32_t> dbg_last_drafted;

    void dbg_flush(const char * tag) {
        if (dbg_level <= 0 || dbg_rounds == 0) {
            return;
        }
        char buf[512];
        const int64_t dft_runs = std::max<int64_t>(1, dbg_rounds - dbg_dft_skipped);
        int off = std::snprintf(buf, sizeof(buf),
                "DMTP_DBG[%s]: rounds=%lld dft_skip=%lld avg_mtp=%.2fms avg_dft=%.2fms | pos_acc:",
                tag, (long long) dbg_rounds, (long long) dbg_dft_skipped,
                (double) dbg_mtp_us / (1000.0 * (double) dbg_rounds),
                (double) dbg_dft_us / (1000.0 * (double) dft_runs));
        for (int p = 0; p < 7 && off < (int) sizeof(buf) - 32; ++p) {
            const double pct = dbg_pos_tot[p] > 0 ? 100.0 * (double) dbg_pos_acc[p] / (double) dbg_pos_tot[p] : 0.0;
            off += std::snprintf(buf + off, sizeof(buf) - off, " T%d=%lld/%lld(%.0f%%)",
                    p + 1, (long long) dbg_pos_acc[p], (long long) dbg_pos_tot[p], pct);
        }
        LOG_INF("%s\n", buf);
        dbg_mtp_us = dbg_dft_us = dbg_rounds = dbg_dft_skipped = 0;
        std::memset(dbg_pos_acc, 0, sizeof(dbg_pos_acc));
        std::memset(dbg_pos_tot, 0, sizeof(dbg_pos_tot));
    }

    common_speculative_impl_draft_dmtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DMTP)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        const llama_model * model_tgt = llama_get_model(ctx_tgt);
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        if (llama_model_n_layer_nextn(model_tgt) < 1) {
            throw std::runtime_error("draft-dmtp requires a target model with native MTP weights (n_layer_nextn >= 1)");
        }

        selector_top_k   = std::max(1, llama_model_dflash_selector_top_k(model_dft));
        consecutive_mask = llama_model_dflash_consecutive_mask(model_dft);
        const int32_t meta_mask = llama_model_dflash_mask_token_id(model_dft);
        if (meta_mask >= 0) {
            mask_token_id = meta_mask;
        }

        const bool has_depth_scales = llama_model_dflash_selector_has_depth_scales(model_dft);
        if (const char * s = std::getenv("LLAMA_DMTP_DP")) {
            use_dp = std::atoi(s) != 0;
        } else {
            use_dp = has_depth_scales;
        }
        if (const char * s = std::getenv("LLAMA_DMTP_T1_SKIP")) {
            t1_skip_override = std::atof(s);
        }

        bool dmtp_auto_conf = (this->params.p_min <= 0.0f);
        if (const char * s = std::getenv("LLAMA_DMTP_AUTOCONF")) {
            dmtp_auto_conf = dmtp_auto_conf && (std::atoi(s) != 0);
        }
        const bool dmtp_moe_tgt = arifi_model_is_moe(model_tgt);
        double dmtp_floor = dmtp_moe_tgt ? 0.20 : 0.0;
        double dmtp_init  = dmtp_moe_tgt ? 0.30 : 0.0;
        double dmtp_max   = dmtp_moe_tgt ? 0.55 : 0.45;
        if (const char * s = std::getenv("LLAMA_SPEC_DRAFT_CONF")) {
            draft_conf = std::atof(s);
            draft_conf_explicit = true;
            dmtp_auto_conf = false;
        } else {
            char arch[64] = {};
            if (model_tgt && llama_model_meta_val_str(model_tgt, "general.architecture", arch, sizeof(arch)) >= 0 &&
                std::strcmp(arch, "qwen4exp") == 0) {
                draft_conf = 0.35;
                dmtp_auto_conf = false; // tail_conf calibrated at 0.35; dead-zone Phase-2 calls pruned by t1_skip_conf
            }
        }
        dmtp_ac.init(n_seq, dmtp_moe_tgt, draft_conf, draft_conf_explicit, dmtp_auto_conf,
                dmtp_floor, dmtp_init, dmtp_max);
        if (const char * s = std::getenv("LLAMA_DMTP_DEBUG")) {
            dbg_level = std::atoi(s);
        }
        dbg_last_drafted.assign(n_seq, 0);
        h_hist_f16.resize(n_seq);

        n_embd_mtp = llama_model_n_embd_out(model_tgt);

        // Create dedicated committed-only MTP context on the target model's weights
        const bool tgt_unified = llama_n_seq_max(ctx_tgt) > 1 && llama_n_ctx(ctx_tgt) == llama_n_ctx_seq(ctx_tgt);
        llama_context_params mtp_cparams = llama_context_default_params();
        mtp_cparams.ctx_type        = LLAMA_CONTEXT_TYPE_MTP;
        mtp_cparams.n_ctx           = llama_n_ctx(ctx_tgt);
        mtp_cparams.n_batch         = llama_n_batch(ctx_tgt);
        mtp_cparams.n_ubatch        = llama_n_ubatch(ctx_tgt);
        mtp_cparams.n_seq_max       = llama_n_seq_max(ctx_tgt);
        mtp_cparams.n_outputs_max   = mtp_cparams.n_seq_max;
        mtp_cparams.n_outputs_max_per_seq = 1;
        mtp_cparams.kv_unified      = tgt_unified;
        mtp_cparams.n_threads       = llama_n_threads(ctx_tgt);
        mtp_cparams.n_threads_batch = llama_n_threads_batch(ctx_tgt);
        mtp_cparams.kv_size_init     = this->params.kv_size_init;
        mtp_cparams.qsa_photon       = this->params.tgt_qsa_photon;
        mtp_cparams.qsa_photon_alpha = this->params.tgt_qsa_photon_alpha;
        mtp_cparams.qsa_photon_topk  = this->params.tgt_qsa_photon_topk;
        mtp_cparams.photon_open      = this->params.tgt_photon_open;
        mtp_cparams.type_k          = this->params.cache_type_k_explicit ? this->params.cache_type_k : this->params.tgt_cache_type_k;
        mtp_cparams.type_v          = this->params.cache_type_v_explicit ? this->params.cache_type_v : this->params.tgt_cache_type_v;
        arifi_apply_draft_kv_tier(model_tgt, mtp_cparams,
                this->params.cache_type_k_explicit, this->params.cache_type_v_explicit,
                /*is_mtp=*/ true, "d-mtp");
        mtp_cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        mtp_cparams.embeddings      = true; // exports head_mix.cur (mtp_t1_hidden) via res->t_embd
        mtp_cparams.n_rs_seq        = 0;
        mtp_cparams.ctx_other       = nullptr;

        ctx_mtp.reset(llama_init_from_model(const_cast<llama_model *>(model_tgt), mtp_cparams));
        if (!ctx_mtp) {
            throw std::runtime_error("draft-dmtp: failed to create native MTP context on target model (check --load-mtp / VRAM)");
        }
        // Keep embeddings_nextn_masked=true so kv_only prefill fast-path applies when eligible,
        // while disabling t_h_nextn copy-out on ctx_mtp (we only ever run 1 MTP step).
        llama_set_embeddings_nextn(ctx_mtp.get(), false, /*masked*/ true);
        // Target must export unmasked hc-wide h_nextn for every prefill & verify token.
        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        bool dev_state_en = true;
        if (const char * s = std::getenv("LLAMA_DMTP_DEV_STATE")) {
            dev_state_en = std::atoi(s) != 0;
        }
        if (dev_state_en) {
            dev_h_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_mtp.get(), ctx_tgt);
            if (!dev_h_rows) {
                llama_set_ctx_state_src(ctx_mtp.get(), nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
            dev_t1_rows = llama_set_embeddings_dev(ctx_mtp.get(), true) && llama_set_ctx_state_src(this->params.ctx_dft, ctx_mtp.get());
            if (!dev_t1_rows) {
                llama_set_ctx_state_src(this->params.ctx_dft, nullptr);
                llama_set_embeddings_dev(ctx_mtp.get(), false);
            }
        }

        batch_mtp = common_batch(ctx_mtp.get());

        smpls_mtp.resize(n_seq);
        for (auto & s : smpls_mtp) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = selector_top_k;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_tgt, sparams));
        }

        backend_chains_mtp.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(selector_top_k));
                if (!llama_set_sampler(ctx_mtp.get(), seq_id, chain)) {
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains_mtp[seq_id] = chain;
            }
        }

        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);

        pending_h.assign(n_seq, std::vector<float>(n_embd_mtp, 0.0f));
        prev_pending_h.assign(n_seq, std::vector<float>(n_embd_mtp, 0.0f));
        has_pending_h.assign(n_seq, false);
        pending_h_pos.assign(n_seq, -1);
        expect_verify.assign(n_seq, false);
        anchor_already_in_mtp.assign(n_seq, false);
        draft_pos0.assign(n_seq, -1);
        verify_h.resize(n_seq);
        verify_row0.assign(n_seq, -1);
        verify_tok.resize(n_seq);
        verify_pos.resize(n_seq);
        mtp_catchup.resize(n_seq);

        LOG_INF("%s: D-MTP active: block_size=%d, mask_token_id=%d, consecutive_mask=%d, selector_top_k=%d, n_embd_mtp=%d, dp=%d, draft_conf=%.3f, t1_skip=%.3f, dev_h=%d, dev_t1=%d\n",
                __func__, block_size, mask_token_id, (int) consecutive_mask, selector_top_k, n_embd_mtp,
                (int) use_dp, draft_conf,
                t1_skip_override >= 0.0 ? t1_skip_override : (draft_conf > 0.0 ? std::min(0.85, draft_conf / t1_skip_ratio) : 0.0),
                (int) dev_h_rows, (int) dev_t1_rows);

        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    ~common_speculative_impl_draft_dmtp() override {
        dbg_flush("shutdown");
        if (dev_t1_rows) {
            if (this->params.ctx_dft) {
                llama_set_ctx_state_src(this->params.ctx_dft, nullptr);
            }
            if (ctx_mtp) {
                llama_set_embeddings_dev(ctx_mtp.get(), false);
            }
        }
        if (dev_h_rows) {
            if (ctx_mtp) {
                llama_set_ctx_state_src(ctx_mtp.get(), nullptr);
            }
            if (this->params.ctx_tgt) {
                llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
            }
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains_mtp.size(); ++seq_id) {
            if (backend_chains_mtp[seq_id] == nullptr) {
                continue;
            }
            if (ctx_mtp) {
                llama_set_sampler(ctx_mtp.get(), seq_id, nullptr);
            }
            llama_sampler_free(backend_chains_mtp[seq_id]);
        }
        backend_chains_mtp.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        dbg_flush("prev_req");
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            dflash2_seed[seq_id]  = -1;
            expect_verify[seq_id] = false;
            mtp_catchup[seq_id].clear();
            verify_tok[seq_id].clear();
            verify_pos[seq_id].clear();
            common_sampler_reset(smpls_mtp[seq_id].get());
            dmtp_ac.reset_seq(seq_id);
        }
        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    bool process(const common_batch & batch_in) override {
        // 1. Inject target post_next_hc_mix features into ctx_dft KV cache
        if (!common_speculative_impl_draft_dflash::process(batch_in)) {
            return false;
        }
        if (batch_in.size() <= 0 || (!batch_in.has_token() && !batch_in.has_embd())) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();
        std::vector<int32_t> i_beg(n_seq, -1);
        std::vector<int32_t> i_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id sid = batch_in.tokens[k].seq_id;
            if (sid < 0 || sid >= (llama_seq_id) n_seq) {
                continue;
            }
            i_end[sid] = k;
            if (i_beg[sid] < 0) {
                i_beg[sid] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        const float * h_tgt = dev_h_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);
        if (!dev_h_rows && !h_tgt) {
            LOG_ERR("%s: target h_nextn missing during D-MTP process()\n", __func__);
            return false;
        }

        const size_t row_bytes = (size_t) n_embd_mtp * sizeof(float);
        auto * mem_tgt = llama_get_memory(ctx_tgt);
        auto * mem_mtp = llama_get_memory(ctx_mtp.get());
        const int32_t n_ubatch_mtp = (int32_t) llama_n_ubatch(ctx_mtp.get());

        // Mirror idle-slot evictions performed by server-context on ctx_tgt so unified ctx_mtp never leaks KV cells
        for (llama_seq_id sid = 0; sid < (llama_seq_id) n_seq; ++sid) {
            if (i_beg[sid] < 0 && llama_memory_seq_pos_max(mem_tgt, sid) < 0 && llama_memory_seq_pos_max(mem_mtp, sid) >= 0) {
                llama_memory_seq_rm(mem_mtp, sid, -1, -1);
                has_pending_h[sid] = false;
                pending_h_pos[sid] = -1;
                h_hist_f16[sid].clear();
                mtp_catchup[sid].clear();
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_beg[seq_id] < 0) {
                continue;
            }
            const int32_t beg    = i_beg[seq_id];
            const int32_t end    = i_end[seq_id];
            const int32_t n_rows = end - beg + 1;
            const llama_pos pos_beg = batch_in.tokens[beg].pos[0];

            // Verify batch (either drafted by us OR by a higher-priority speculator such as prompt-copy/ngram):
            // stash h_nextn/tokens/pos so accept() commits ONLY the accepted subset into ctx_mtp!
            // Note: multi-chunk prompt prefills have output=false on non-final tokens, whereas every verify batch
            // marks ALL rows [A, d1..dk] with output=true; require all_output so prefill chunks never trigger other_verify.
            bool all_output = (n_rows > 1);
            for (int32_t k = beg; all_output && k <= end; ++k) {
                if (!batch_in.tokens[k].output) {
                    all_output = false;
                }
            }
            const bool own_verify = expect_verify[seq_id] && pos_beg == draft_pos0[seq_id];
            const bool other_verify = !own_verify && all_output && pos_beg > 0 &&
                has_pending_h[seq_id] && pending_h_pos[seq_id] == pos_beg - 1;
            if (own_verify || other_verify) {
                expect_verify[seq_id]         = false;
                anchor_already_in_mtp[seq_id] = own_verify;
                if (other_verify) {
                    prev_pending_h[seq_id] = pending_h[seq_id];
                }
                verify_row0[seq_id] = beg;
                verify_tok[seq_id].resize(n_rows);
                verify_pos[seq_id].resize(n_rows);
                if (!dev_h_rows) {
                    verify_h[seq_id].resize((size_t) n_rows * n_embd_mtp);
                }
                for (int32_t r = 0; r < n_rows; ++r) {
                    const auto & t = batch_in.tokens[beg + r];
                    verify_tok[seq_id][r] = t.id;
                    verify_pos[seq_id][r] = t.pos[0];
                    if (!dev_h_rows) {
                        std::memcpy(verify_h[seq_id].data() + (size_t) r * n_embd_mtp,
                                h_tgt + (size_t) (beg + r) * n_embd_mtp, row_bytes);
                    }
                }
                continue;
            }

            // Prefill or non-verify decode: run committed-only MTP catch-up with shifted_prompt layout:
            // pair (h_{p-1}, tok_p) at MTP position (p - 1) for every p > 0.
            expect_verify[seq_id] = false;
            mtp_catchup[seq_id].clear();
            verify_tok[seq_id].clear();
            verify_pos[seq_id].clear();

            if (pos_beg == 0) {
                llama_memory_seq_rm(mem_mtp, seq_id, -1, -1);
                has_pending_h[seq_id] = false;
                pending_h_pos[seq_id] = -1;
                h_hist_f16[seq_id].clear();
            } else {
                llama_memory_seq_rm(mem_mtp, seq_id, pos_beg - 1, -1);
                if (!has_pending_h[seq_id] || pending_h_pos[seq_id] != pos_beg - 1) {
                    if (load_h_hist(seq_id, pos_beg - 1, pending_h[seq_id].data())) {
                        pending_h_pos[seq_id] = pos_beg - 1;
                        has_pending_h[seq_id] = true;
                    }
                }
                const size_t keep_sz = (size_t) std::min<llama_pos>(pos_beg, H_HIST_CAP) * (size_t) n_embd_mtp;
                if (h_hist_f16[seq_id].size() > keep_sz) {
                    h_hist_f16[seq_id].resize(keep_sz);
                }
            }

            // Collect catch-up indices in [beg, end]
            std::vector<int32_t> ks;
            ks.reserve(n_rows);
            for (int32_t k = beg; k <= end; ++k) {
                const llama_pos p = batch_in.tokens[k].pos[0];
                if (p <= 0) {
                    continue;
                }
                if (k == beg) {
                    if (!has_pending_h[seq_id] || pending_h_pos[seq_id] != p - 1) {
                        continue;
                    }
                }
                ks.push_back(k);
            }

            if (dev_h_rows && !ks.empty() && ks[0] == beg) {
                llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
            }

            for (size_t off = 0; off < ks.size(); off += (size_t) n_ubatch_mtp) {
                const size_t n_chunk = std::min<size_t>((size_t) n_ubatch_mtp, ks.size() - off);
                batch_mtp.clear();
                for (size_t i = 0; i < n_chunk; ++i) {
                    const int32_t k = ks[off + i];
                    const auto & t  = batch_in.tokens[k];
                    const llama_pos mtp_p = t.pos[0] - 1;
                    const llama_pos pos_arr[4] = { mtp_p, mtp_p, mtp_p, 0 };
                    const int32_t idx = t.id != LLAMA_TOKEN_NULL
                        ? batch_mtp.add(t.id, mtp_p, seq_id, false)
                        : batch_mtp.add_embd(t.embd, pos_arr, seq_id, false);
                    if (dev_h_rows) {
                        batch_mtp.set_embd_state_row(idx, (k == beg) ? (n_batch_tgt + seq_id) : (k - 1));
                    } else {
                        const float * h_row = (k == beg)
                            ? pending_h[seq_id].data()
                            : h_tgt + (size_t) (k - 1) * n_embd_mtp;
                        batch_mtp.set_embd_state(idx, { h_row, 1, (size_t) n_embd_mtp });
                    }
                }
                const int32_t rc = llama_process(ctx_mtp.get(), LLAMA_PROCESS_TYPE_DECODE, batch_mtp.get());
                if (rc != 0) {
                    LOG_ERR("%s: ctx_mtp prefill catch-up failed rc=%d (seq=%d, n=%zu)\n",
                            __func__, rc, (int) seq_id, n_chunk);
                    return false;
                }
            }

            if (dev_h_rows) {
                // Only fetch the single final pending_h row (plus compact tail window if < H_HIST_CAP for multi-turn LCP trim).
                const int32_t tail_n = (batch_in.tokens[end].pos[0] < H_HIST_CAP) ? std::min<int32_t>(n_rows, 32) : 1;
                const int32_t tail_beg = end - tail_n + 1;
                std::vector<float> tail_buf((size_t) tail_n * (size_t) n_embd_mtp);
                llama_get_embeddings_nextn_rows(ctx_tgt, tail_beg, tail_n, tail_buf.data());
                for (int32_t r = 0; r < tail_n; ++r) {
                    save_h_hist(seq_id, batch_in.tokens[tail_beg + r].pos[0], tail_buf.data() + (size_t) r * n_embd_mtp);
                }
                std::memcpy(pending_h[seq_id].data(), tail_buf.data() + (size_t) (tail_n - 1) * n_embd_mtp, row_bytes);
            } else {
                for (int32_t k = beg; k <= end; ++k) {
                    save_h_hist(seq_id, batch_in.tokens[k].pos[0], h_tgt + (size_t) k * n_embd_mtp);
                }
                std::memcpy(pending_h[seq_id].data(), h_tgt + (size_t) end * n_embd_mtp, row_bytes);
            }
            pending_h_pos[seq_id] = batch_in.tokens[end].pos[0];
            has_pending_h[seq_id] = true;
        }

        return true;
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        const int32_t n_rows = (int32_t) verify_tok[seq_id].size();
        if (n_rows <= 0) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd_mtp * sizeof(float);
        const int32_t i_h = std::min<int32_t>((int32_t) n_accepted, n_rows - 1);
        if (dev_h_rows) {
            // Download ONLY the accepted prefix [0..i_h] from ctx_tgt h_nextn_dev (skipping all rejected rows).
            const int32_t n_fetch = i_h + 1;
            verify_h[seq_id].resize((size_t) n_fetch * n_embd_mtp);
            llama_get_embeddings_nextn_rows(this->params.ctx_tgt, verify_row0[seq_id], n_fetch, verify_h[seq_id].data());
        }
        // When draft_dmtp itself drafted, row 0 (anchor A) was already decoded by ctx_mtp in draft().
        // When a higher-priority speculator (e.g. prompt-copy) drafted, row 0 also needs catch-up using prev_pending_h.
        const int32_t j_start = anchor_already_in_mtp[seq_id] ? 1 : 0;
        for (int32_t j = j_start; j <= (int32_t) n_accepted && j < n_rows; ++j) {
            mtp_row row;
            row.tok = verify_tok[seq_id][j];
            row.pos = verify_pos[seq_id][j] - 1;
            row.h.resize(n_embd_mtp);
            const float * h_src = (j == 0)
                ? prev_pending_h[seq_id].data()
                : verify_h[seq_id].data() + (size_t) (j - 1) * n_embd_mtp;
            std::memcpy(row.h.data(), h_src, row_bytes);
            mtp_catchup[seq_id].push_back(std::move(row));
        }

        for (int32_t j = 0; j <= i_h; ++j) {
            save_h_hist(seq_id, verify_pos[seq_id][j], verify_h[seq_id].data() + (size_t) j * n_embd_mtp);
        }
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd_mtp, row_bytes);
        pending_h_pos[seq_id] = verify_pos[seq_id][i_h];
        has_pending_h[seq_id] = true;

        if (dbg_level > 0 && anchor_already_in_mtp[seq_id]) {
            const int32_t nd = std::min<int32_t>(dbg_last_drafted[seq_id], 7);
            for (int32_t p = 0; p < nd; ++p) {
                dbg_pos_tot[p]++;
                if (p < (int32_t) n_accepted) {
                    dbg_pos_acc[p]++;
                }
            }
        }
        dmtp_ac.on_accept(seq_id, n_accepted, !anchor_already_in_mtp[seq_id]);
        verify_tok[seq_id].clear();
        verify_pos[seq_id].clear();
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_dft = this->params.ctx_dft;
        auto * mem_mtp = llama_get_memory(ctx_mtp.get());

        // Phase 1: Single batched ctx_mtp forward -> T1 + mtp_t1_hidden (2048-dim head_mix.cur)
        // ArifiLabs T1-36: flush long catch-up queues (e.g., after sustained 32-token suffix copy streaks)
        // in n_ubatch_mtp chunks so Phase 1 batch_mtp can never exceed llama_n_batch(ctx_mtp).
        const int32_t n_ubatch_mtp = std::max<int32_t>(1, (int32_t) llama_n_ubatch(ctx_mtp.get()));
        const int32_t n_batch_mtp  = std::max<int32_t>(1, (int32_t) llama_n_batch(ctx_mtp.get()));
        const int32_t max_inline_catchup = std::max<int32_t>(0, (n_batch_mtp / std::max<int32_t>(1, (int32_t) n_seq)) - 2);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || !has_pending_h[seq_id] || dp.pos0 <= 0) {
                continue;
            }
            if ((int32_t) mtp_catchup[seq_id].size() <= max_inline_catchup) {
                continue;
            }
            const llama_pos anchor_mtp_pos = dp.pos0 - 1;
            const llama_pos min_pos = std::min(anchor_mtp_pos, mtp_catchup[seq_id].front().pos);
            if (llama_memory_seq_pos_max(mem_mtp, seq_id) >= min_pos) {
                llama_memory_seq_rm(mem_mtp, seq_id, min_pos, -1);
            }
            std::vector<size_t> valid_idx;
            valid_idx.reserve(mtp_catchup[seq_id].size());
            for (size_t k = 0; k < mtp_catchup[seq_id].size(); ++k) {
                if (mtp_catchup[seq_id][k].pos < anchor_mtp_pos) {
                    valid_idx.push_back(k);
                }
            }
            for (size_t off = 0; off < valid_idx.size(); off += (size_t) n_ubatch_mtp) {
                const size_t n_chunk = std::min<size_t>((size_t) n_ubatch_mtp, valid_idx.size() - off);
                batch_mtp.clear();
                for (size_t j = 0; j < n_chunk; ++j) {
                    const auto & r = mtp_catchup[seq_id][valid_idx[off + j]];
                    const int32_t idx = batch_mtp.add(r.tok, r.pos, seq_id, false);
                    batch_mtp.set_embd_state(idx, { r.h.data(), 1, (size_t) n_embd_mtp });
                }
                const int rc_cu = llama_process(ctx_mtp.get(), LLAMA_PROCESS_TYPE_DECODE, batch_mtp.get());
                if (rc_cu != 0) {
                    LOG_WRN("%s: ctx_mtp chunked catch-up failed rc=%d (seq=%d, n=%zu)\n",
                            __func__, rc_cu, (int) seq_id, n_chunk);
                    break;
                }
            }
            mtp_catchup[seq_id].clear();
        }

        batch_mtp.clear();
        std::vector<int32_t> i_mtp_out(n_seq, -1);
        std::vector<bool>    active_seq(n_seq, false);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || !has_pending_h[seq_id] || dp.pos0 <= 0) {
                continue;
            }
            if ((uint64_t) dp.pos0 > llama_n_ctx_seq(ctx_mtp.get())) {
                continue;
            }

            const llama_pos anchor_mtp_pos = dp.pos0 - 1;
            const llama_pos min_pos = mtp_catchup[seq_id].empty()
                ? anchor_mtp_pos
                : std::min(anchor_mtp_pos, mtp_catchup[seq_id].front().pos);

            if (llama_memory_seq_pos_max(mem_mtp, seq_id) >= min_pos) {
                llama_memory_seq_rm(mem_mtp, seq_id, min_pos, -1);
            }

            for (const auto & r : mtp_catchup[seq_id]) {
                if (r.pos < anchor_mtp_pos) {
                    const int32_t idx = batch_mtp.add(r.tok, r.pos, seq_id, false);
                    batch_mtp.set_embd_state(idx, { r.h.data(), 1, (size_t) n_embd_mtp });
                }
            }

            const int32_t idx_out = batch_mtp.add(dp.id_last, anchor_mtp_pos, seq_id, true);
            batch_mtp.set_embd_state(idx_out, { pending_h[seq_id].data(), 1, (size_t) n_embd_mtp });
            i_mtp_out[seq_id]  = idx_out;
            active_seq[seq_id] = true;
        }

        if (batch_mtp.size() == 0) {
            return;
        }

        const int32_t eff_vocab_cap = vocab_ctrl.cap_for_batch(dparams);
        llama_set_draft_vocab_cap(ctx_mtp.get(), eff_vocab_cap);
        const int64_t t_mtp_0 = dbg_level > 0 ? ggml_time_us() : 0;
        const int ret_mtp = llama_process(ctx_mtp.get(), LLAMA_PROCESS_TYPE_DECODE, batch_mtp.get());
        if (dbg_level > 0) {
            dbg_mtp_us += ggml_time_us() - t_mtp_0;
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (active_seq[seq_id]) {
                mtp_catchup[seq_id].clear();
            }
        }
        if (ret_mtp != 0) {
            LOG_WRN("%s: ctx_mtp llama_process returned %d\n", __func__, ret_mtp);
            return;
        }

        // Read T1 + mtp_t1_hidden per sequence and assemble Phase 2 DFlash2 HC draft batch
        std::vector<llama_token>                  t1_tok(n_seq, LLAMA_TOKEN_NULL);
        std::vector<double>                       t1_prob(n_seq, 1.0);
        std::vector<std::vector<llama_token_data>> t1_q(n_seq);
        std::vector<int32_t>                      i_block_beg(n_seq, -1);
        std::vector<int32_t>                      n_draft_req(n_seq, 0);

        batch.clear();
        dmtp_block_state.clear();
        dmtp_block_state.reserve((size_t) n_seq * (size_t) block_size * (size_t) n_embd_dec);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!active_seq[seq_id]) {
                continue;
            }
            auto & dp = dparams[seq_id];
            const bool sample = params.probabilistic && dp.result_q;

            llama_token id_t1 = LLAMA_TOKEN_NULL;
            const double eff_draft_conf = dmtp_ac.threshold(seq_id);

            if (sample) {
                spec_retune(smpls_mtp, smpls_mtp_cfg, llama_get_model(ctx_mtp.get()), seq_id, dp.temp, dp.seed);
                auto * smpl = smpls_mtp[seq_id].get();
                const llama_token id_sampled = common_sampler_sample(smpl, ctx_mtp.get(), i_mtp_out[seq_id], true);
                const auto * cur_p = common_sampler_get_candidates(smpl, true);
                if (!cur_p || cur_p->size == 0) {
                    active_seq[seq_id] = false;
                    continue;
                }
                id_t1 = id_sampled;
                t1_q[seq_id].assign(cur_p->data, cur_p->data + cur_p->size);
                if (eff_draft_conf > 0.0) {
                    float max_l = cur_p->data[0].logit;
                    for (size_t k = 1; k < cur_p->size; ++k) {
                        if (cur_p->data[k].logit > max_l) {
                            max_l = cur_p->data[k].logit;
                        }
                    }
                    const float cutoff = max_l - 20.0f;
                    double sum_e = 0.0;
                    for (size_t k = 0; k < cur_p->size; ++k) {
                        if (cur_p->data[k].logit > cutoff) {
                            sum_e += std::exp((double) (cur_p->data[k].logit - max_l));
                        }
                    }
                    t1_prob[seq_id] = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                }
            } else {
                // ArifiLabs v1.3.1: Direct greedy argmax + truncated-tail softmax on ctx_mtp outputs
                // (respects GPU backend sampler outputs first, then raw logits; avoids 151K vector copy/sort & 99.95% of exp()).
                const float *       s_probs  = llama_get_sampled_probs_ith     (ctx_mtp.get(), i_mtp_out[seq_id]);
                const float *       s_logits = llama_get_sampled_logits_ith    (ctx_mtp.get(), i_mtp_out[seq_id]);
                const llama_token * s_ids    = llama_get_sampled_candidates_ith(ctx_mtp.get(), i_mtp_out[seq_id]);
                if (s_probs != nullptr && s_ids != nullptr) {
                    const uint32_t cnt = llama_get_sampled_probs_count_ith(ctx_mtp.get(), i_mtp_out[seq_id]);
                    if (cnt == 0u) {
                        active_seq[seq_id] = false;
                        continue;
                    }
                    uint32_t best_k = 0u;
                    float    best_p = s_probs[0];
                    for (uint32_t k = 1u; k < cnt; ++k) {
                        if (s_probs[k] > best_p) {
                            best_p = s_probs[k];
                            best_k = k;
                        }
                    }
                    id_t1 = s_ids[best_k];
                    if (eff_draft_conf > 0.0) {
                        t1_prob[seq_id] = (double) best_p;
                    }
                } else if (s_logits != nullptr && s_ids != nullptr) {
                    const uint32_t cnt = llama_get_sampled_logits_count_ith(ctx_mtp.get(), i_mtp_out[seq_id]);
                    if (cnt == 0u) {
                        active_seq[seq_id] = false;
                        continue;
                    }
                    uint32_t best_k = 0u;
                    float    max_l  = s_logits[0];
                    for (uint32_t k = 1u; k < cnt; ++k) {
                        if (s_logits[k] > max_l) {
                            max_l  = s_logits[k];
                            best_k = k;
                        }
                    }
                    id_t1 = s_ids[best_k];
                    if (eff_draft_conf > 0.0) {
                        const float cutoff = max_l - 20.0f;
                        double sum_e = 0.0;
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            if (s_logits[k] > cutoff) {
                                sum_e += std::exp((double) (s_logits[k] - max_l));
                            }
                        }
                        t1_prob[seq_id] = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                    }
                } else {
                    const float * logits = llama_get_logits_ith(ctx_mtp.get(), i_mtp_out[seq_id]);
                    const int32_t n_vocab_full = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_mtp.get())));
                    const int32_t n_scan = (eff_vocab_cap > 0 && eff_vocab_cap < n_vocab_full) ? eff_vocab_cap : n_vocab_full;
                    if (!logits || n_scan <= 0) {
                        active_seq[seq_id] = false;
                        continue;
                    }
                    int32_t best_id = 0;
                    float   max_l   = logits[0];
                    for (int32_t k = 1; k < n_scan; ++k) {
                        const float v = logits[k];
                        if (v > max_l) {
                            max_l   = v;
                            best_id = k;
                        }
                    }
                    id_t1 = (llama_token) best_id;
                    if (eff_draft_conf > 0.0) {
                        const float cutoff = max_l - 20.0f;
                        double sum_e = 0.0;
                        for (int32_t k = 0; k < n_scan; ++k) {
                            const float v = logits[k];
                            if (v > cutoff) {
                                sum_e += std::exp((double) (v - max_l));
                            }
                        }
                        t1_prob[seq_id] = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                    }
                }
            }
            t1_tok[seq_id] = id_t1;

            const int32_t n_draft = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
            n_draft_req[seq_id] = n_draft;

            if (n_draft <= 1 || (uint64_t) dp.pos0 + block_size > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }
            // ArifiLabs v1.3.1: D-MTP Phase-2 dead-zone guard — skip 5-layer ctx_dft when t1_prob is so close to
            // tail_conf that T2 would almost always be pruned by t1_prob * p(T2|T1) < tail_conf anyway.
            const double t1_skip_conf = (t1_skip_override >= 0.0)
                ? t1_skip_override
                : (eff_draft_conf > 0.0 ? std::min(0.85, eff_draft_conf / t1_skip_ratio) : 0.0);
            if (t1_skip_conf > 0.0 && t1_prob[seq_id] < t1_skip_conf) {
                if (dbg_level > 0) {
                    dbg_dft_skipped++;
                }
                continue;
            }

            const int32_t mtp_out_row = dev_t1_rows ? llama_get_output_row(ctx_mtp.get(), i_mtp_out[seq_id]) : -1;
            const float * h_t1 = dev_t1_rows ? nullptr : llama_get_embeddings_ith(ctx_mtp.get(), i_mtp_out[seq_id]);
            if (dev_t1_rows) {
                GGML_ASSERT(mtp_out_row >= 0 && "D-MTP: ctx_mtp produced invalid output row for embd_dev");
            } else {
                GGML_ASSERT(h_t1 && "D-MTP: ctx_mtp produced no t_embd (mtp_t1_hidden)");
            }

            i_block_beg[seq_id] = batch.size();
            const llama_pos p0 = dp.pos0;
            for (int32_t slot = 0; slot < block_size; ++slot) {
                llama_token tok;
                if (slot == 0) {
                    tok = dp.id_last;
                } else if (slot == 1) {
                    tok = id_t1;
                } else {
                    tok = consecutive_mask ? (mask_token_id + slot - 1) : mask_token_id;
                }
                const int32_t idx = batch.add(tok, p0 + slot, seq_id, false);
                if (dev_t1_rows) {
                    // Zero-copy GPU-resident h_t1: pass ctx_mtp output row index (0-offset aligned for n_blocks==1 & multi-slot).
                    batch.set_embd_state_row(idx, mtp_out_row);
                } else {
                    float * dst = dmtp_block_state.data() + dmtp_block_state.size();
                    if (slot == 1) {
                        dmtp_block_state.insert(dmtp_block_state.end(), h_t1, h_t1 + n_embd_dec);
                    } else {
                        dmtp_block_state.resize(dmtp_block_state.size() + (size_t) n_embd_dec, 0.0f);
                    }
                    batch.set_embd_state(idx, { dst, 1, (size_t) n_embd_dec });
                }
            }
        }

        // Phase 2: Single batched ctx_dft (DFlash2 HC + T1 conditioner) forward -> T2..T7
        const float * lattice = nullptr;
        if (batch.size() > 0) {
            llama_set_draft_vocab_cap(ctx_dft, eff_vocab_cap);
            const int64_t t_dft_0 = dbg_level > 0 ? ggml_time_us() : 0;
            const int ret_dft = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (dbg_level > 0) {
                dbg_dft_us += ggml_time_us() - t_dft_0;
            }
            if (ret_dft != 0) {
                LOG_WRN("%s: ctx_dft llama_process returned %d (falling back to T1 only)\n", __func__, ret_dft);
                std::fill(i_block_beg.begin(), i_block_beg.end(), -1);
            } else {
                lattice = llama_get_embeddings_nextn(ctx_dft);
            }
        }

        std::vector<float>   probs;
        std::vector<int32_t> sorted_idx;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!active_seq[seq_id]) {
                continue;
            }
            auto & dp     = dparams[seq_id];
            auto & result = *dp.result;
            const bool sample = params.probabilistic && dp.result_q;

            // Emit T1 first (from native MTP head)
            result.push_back(t1_tok[seq_id]);
            if (sample) {
                dp.result_q->push_back(std::move(t1_q[seq_id]));
            }

            // Walk DFlash2 selector lattice for T2..T7 (rows 1..n_tail in lattice, anchored at T1)
            const int32_t beg    = i_block_beg[seq_id];
            const int32_t n_tail = std::min(n_draft_req[seq_id] - 1, block_size - 2);
            const double  eff_draft_conf = dmtp_ac.threshold(seq_id);
            if (beg >= 0 && lattice != nullptr && n_tail > 0) {
                const float temp = sample ? dp.temp : 1.0f;
                if (sample && dflash2_seed[seq_id] != dp.seed) {
                    dflash2_seed[seq_id] = dp.seed;
                    dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                }

                double  chain       = (eff_draft_conf > 0.0) ? t1_prob[seq_id] : 1.0;
                const int32_t top_k = selector_top_k;
                if (use_dp && !sample && n_tail > 1) {
                    // ArifiLabs v1.3.1: Exact Expected-Accepted-Length Bellman DP over the D x K x K transition matrix for T2..T7.
                    const int32_t D = n_tail;
                    const int32_t K = top_k;
                    dp_val_next.assign((size_t) K, 0.0f);
                    dp_val_cur .resize((size_t) K);
                    dp_best_k  .resize((size_t) D * (size_t) K);
                    dp_best_p  .resize((size_t) D * (size_t) K);
                    probs      .resize((size_t) K);

                    for (int32_t t = D - 1; t >= 0; --t) {
                        const float * row = lattice + (size_t) (beg + t + 1) * n_embd_dec;
                        const int32_t n_pred = (t == 0) ? 1 : K;
                        for (int32_t p = 0; p < n_pred; ++p) {
                            const float * scores = row + K + (size_t) p * K;
                            float max_s = scores[0];
                            for (int32_t k = 1; k < K; ++k) {
                                if (scores[k] > max_s) {
                                    max_s = scores[k];
                                }
                            }
                            float sum = 0.0f;
                            for (int32_t k = 0; k < K; ++k) {
                                const float e = std::exp(scores[k] - max_s);
                                probs[k] = e;
                                sum += e;
                            }
                            const float inv_sum = 1.0f / sum;
                            int32_t best_k = 0;
                            float   best_v = -1.0f;
                            float   best_p = 0.0f;
                            for (int32_t k = 0; k < K; ++k) {
                                const float pk = probs[k] * inv_sum;
                                const float v  = pk * (1.0f + dp_val_next[k]);
                                if (v > best_v) {
                                    best_v = v;
                                    best_k = k;
                                    best_p = pk;
                                }
                            }
                            dp_val_cur[p] = best_v;
                            dp_best_k[(size_t) t * K + p] = best_k;
                            dp_best_p[(size_t) t * K + p] = best_p;
                        }
                        std::swap(dp_val_next, dp_val_cur);
                    }

                    int32_t p = 0;
                    for (int32_t t = 0; t < D; ++t) {
                        const int32_t k      = dp_best_k[(size_t) t * K + p];
                        const float   step_p = dp_best_p[(size_t) t * K + p];
                        if (params.p_min > 0.0f && step_p < params.p_min) {
                            break;
                        }
                        if (eff_draft_conf > 0.0 && (chain *= (double) step_p) < eff_draft_conf) {
                            break;
                        }
                        const float * row = lattice + (size_t) (beg + t + 1) * n_embd_dec;
                        result.push_back((llama_token) row[k]);
                        p = k;
                    }
                } else {
                int32_t predecessor = 0;
                for (int32_t i = 1; i <= n_tail; ++i) {
                    const float * row    = lattice + (size_t) (beg + i) * n_embd_dec;
                    const float * scores = row + top_k + (size_t) predecessor * top_k;

                    predecessor = (int32_t) std::distance(scores, std::max_element(scores, scores + top_k));
                    if (params.p_min > 0.0f || sample || eff_draft_conf > 0.0) {
                        probs.resize(top_k);
                        float sum = 0.0f;
                        for (int32_t k = 0; k < top_k; ++k) {
                            probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                            sum += probs[k];
                        }
                        const float eff_p_min = sample ? 0.0f : params.p_min;
                        if (eff_p_min > 0.0f && 1.0f / sum < eff_p_min) {
                            break;
                        }
                        if (eff_draft_conf > 0.0) {
                            float p_sum = sum;
                            if (temp != 1.0f) {
                                p_sum = 0.0f;
                                for (int32_t k = 0; k < top_k; ++k) {
                                    p_sum += std::exp(scores[k] - scores[predecessor]);
                                }
                            }
                            if ((chain *= 1.0 / (double) p_sum) < eff_draft_conf) {
                                break;
                            }
                        }
                        if (sample) {
                            for (int32_t k = 0; k < top_k; ++k) {
                                probs[k] /= sum;
                            }
                        }
                    }
                    if (sample) {
                        sorted_idx.resize(top_k);
                        for (int32_t k = 0; k < top_k; ++k) {
                            sorted_idx[k] = k;
                        }
                        std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });
                        double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                        for (const int32_t k : sorted_idx) {
                            u -= probs[k];
                            if (u < 0.0) {
                                predecessor = k;
                                break;
                            }
                        }
                        auto & q = dp.result_q->emplace_back();
                        q.reserve(top_k);
                        for (int32_t k = 0; k < top_k; ++k) {
                            q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                        }
                    }
                    result.push_back((llama_token) row[predecessor]);
                }
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            }

            if (!result.empty()) {
                expect_verify[seq_id] = true;
                draft_pos0[seq_id]    = dp.pos0;
                if (dbg_level > 0) {
                    dbg_rounds++;
                    dbg_last_drafted[seq_id] = (int32_t) result.size();
                }
            }
            dmtp_ac.record_draft(seq_id, (int32_t) result.size(), n_draft_req[seq_id]);
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;
    arifi_auto_conf_state lili_ac;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        const bool moe_tgt = arifi_model_is_moe(llama_get_model(this->params.ctx_tgt));
        bool enable_auto = (this->params.p_min <= 0.0f);
        if (const char * s = std::getenv("LLAMA_LILICORR_AUTOCONF")) {
            enable_auto = enable_auto && (std::atoi(s) != 0);
        }
        lili_ac.init(n_seq, moe_tgt, 0.0, false, enable_auto,
                /*floor_c=*/ moe_tgt ? 0.20 : 0.0,
                /*init_c=*/ moe_tgt ? 0.30 : 0.0,
                /*max_c=*/ moe_tgt ? 0.60 : 0.45);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    bool needs_per_seq_inject() const override { return true; }
    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        lili_ac.reset_seq(seq_id);
        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        lili_ac.on_accept(seq_id, n_accepted, is_other);
        common_speculative_impl_draft_dflash::accept(seq_id, n_accepted, is_other);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        vocab_ctrl.apply_for_batch(ctx_dft, dparams);
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            const double cur_conf = lili_ac.threshold(seq_id);
            double chain = 1.0;
            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f || cur_conf > 0.0) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    const float p_step = 1.0f / sum;
                    if (params.p_min > 0.0f && p_step < params.p_min) {
                        break;
                    }
                    if (cur_conf > 0.0 && (chain *= (double) p_step) < cur_conf) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
            lili_ac.record_draft(seq_id, (int32_t) result.size(), params.n_max);
        }
    }
};

// DFly2 speculative decoding (zero extra draft KV cache; shares target MLA latents + sparse indexer picks)
struct common_speculative_impl_draft_dfly2 : public common_speculative_impl {
    common_params_speculative_draft params;

    int32_t block_size = 6;
    int32_t n_embd     = 0;
    bool    has_conf_head = false;
    arifi_auto_conf_state  dfly_ac;
    arifi_draft_vocab_ctrl vocab_ctrl;

    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t>            verify_h_rows;
    std::vector<int32_t>            verify_sel_row0;

    std::vector<std::vector<float>> pending_h;
    std::vector<bool>               has_pending_h;
    std::vector<int32_t>            pending_sel_row;

    common_speculative_impl_draft_dfly2(const common_params_speculative & spec_params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2, n_seq, spec_params.draft.n_max)
        , params(spec_params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft || !ctx_tgt) {
            throw std::runtime_error("draft-dfly2 requires both target and draft contexts");
        }

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        n_embd = llama_model_n_embd_out(model_tgt);

        char buf[64] = {};
        char arch_buf[64] = {};
        bool got_bs = false;
        if (llama_model_meta_val_str(model_dft, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
            const std::string key = std::string(arch_buf) + ".block_size";
            if (llama_model_meta_val_str(model_dft, key.c_str(), buf, sizeof(buf)) >= 0) {
                block_size = std::max(2, std::atoi(buf));
                got_bs = true;
            }
            const std::string conf_key = std::string(arch_buf) + ".has_confidence_head";
            if (llama_model_meta_val_str(model_dft, conf_key.c_str(), buf, sizeof(buf)) >= 0) {
                has_conf_head = (std::strcmp(buf, "true") == 0);
            }
        }
        if (!got_bs && llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
            block_size = std::max(2, std::atoi(buf));
        }

        {
            const bool moe_tgt = arifi_model_is_moe(model_tgt);
            double fixed_c = 0.0;
            bool explicit_c = false;
            bool enable_auto = (this->params.p_min <= 0.0f);
            if (const char * s = std::getenv("LLAMA_DFLY_DRAFT_CONF")) {
                fixed_c = std::atof(s);
                explicit_c = true;
                enable_auto = false;
            } else if (const char * s = std::getenv("LLAMA_DFLY_AUTOCONF")) {
                enable_auto = enable_auto && (std::atoi(s) != 0);
            }
            const bool nvme_moe = moe_tgt && llama_moe_pool_is_active();
            const double floor_c = moe_tgt ? (has_conf_head ? 0.25 : (nvme_moe ? 0.28 : 0.20)) : 0.0;
            const double prior_c = moe_tgt ? (has_conf_head ? 0.35 : (nvme_moe ? 0.44 : 0.35)) : 0.0;
            const double max_c   = moe_tgt ? (has_conf_head ? 0.50 : (nvme_moe ? 0.60 : 0.48)) : 0.45;
            dfly_ac.init(n_seq, moe_tgt, fixed_c, explicit_c, enable_auto,
                    /*floor_c=*/ floor_c,
                    /*init_c=*/ prior_c,
                    /*max_c=*/ max_c);
        }

        const int32_t n_draft_max = block_size - 1;
        this->n_max = std::min(this->params.n_max, n_draft_max);
        if (this->params.n_max > n_draft_max) {
            SPC_INF("draft-dfly2: clamping n_max %d -> %d (block_size=%d)\n",
                    this->params.n_max, n_draft_max, block_size);
            this->params.n_max = n_draft_max;
        }
        if (this->params.n_min > this->params.n_max) {
            this->params.n_min = this->params.n_max;
        }

        // Enable target post-norm hidden state export (for MTPFusion slot0) and sparse indexer selection capture
        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_dfly_capture_model(ctx_tgt, model_dft);
        vocab_ctrl.init(model_tgt, n_seq, /*allow_dual_slice=*/ false, /*is_small_ar_mtp=*/ false, /*is_dfly2=*/ true);

        verify_h       .resize(n_seq);
        verify_h_rows  .assign(n_seq, 0);
        verify_sel_row0.assign(n_seq, -1);
        pending_h      .resize(n_seq);
        has_pending_h  .assign(n_seq, false);
        pending_sel_row.assign(n_seq, -1);
        for (uint32_t s = 0; s < n_seq; ++s) {
            pending_h[s].assign((size_t) n_embd, 0.0f);
        }

        SPC_INF("adding speculative implementation 'draft-dfly2' (block_size=%d, n_max=%d, n_min=%d, p_min=%.2f, has_conf_head=%d, auto_conf=%d, init=%.2f, ZERO extra draft KV cache)\n",
                block_size, this->params.n_max, this->params.n_min, this->params.p_min,
                (int) has_conf_head, (int) dfly_ac.enabled, dfly_ac.init_conf);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        verify_h_rows[seq_id]   = 0;
        verify_sel_row0[seq_id] = -1;
        has_pending_h[seq_id]   = false;
        pending_sel_row[seq_id] = -1;
        dfly_ac.reset_seq(seq_id);
        vocab_ctrl.begin(seq_id, prompt);
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_tgt = params.ctx_tgt;
        const int32_t n_tokens = (int32_t) batch_in.size();
        if (n_tokens <= 0) {
            return true;
        }

        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id s = batch_in.tokens[k].seq_id;
            if (s < 0 || s >= (llama_seq_id) n_seq) {
                continue;
            }
            if (i_batch_beg[s] < 0) {
                i_batch_beg[s] = k;
            }
            i_batch_end[s] = k;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }
            if (!batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });

            const int32_t h_rows   = all_rows_output ? n_rows : 1;
            const int32_t h_offset = all_rows_output ? i_batch_beg[seq_id] : i_batch_end[seq_id];

            verify_h_rows[seq_id]   = h_rows;
            verify_sel_row0[seq_id] = h_offset;
            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                if (h) {
                    std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
                } else {
                    std::memset(verify_h[seq_id].data() + (size_t) i * n_embd, 0, row_bytes);
                }
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
            has_pending_h[seq_id]   = true;
            pending_sel_row[seq_id] = h_offset + h_rows - 1;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto * ctx_dft = params.ctx_dft;
        auto * ctx_tgt = params.ctx_tgt;

        std::vector<llama_token> draft_buf((size_t) std::max(1, block_size));
        std::vector<float>       prob_buf((size_t) std::max(1, block_size), 1.0f);

        llama_set_draft_vocab_cap(ctx_dft, vocab_ctrl.cap_for_batch(dparams));

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            int32_t cap = std::min(this->n_max, params.n_max);
            if (dp.n_max > 0 && dp.n_max < cap) {
                cap = dp.n_max;
            }
            if (cap <= 0) {
                continue;
            }

            const double cur_conf = dfly_ac.threshold(seq_id);
            const bool need_probs = params.p_min > 0.0f || cur_conf > 0.0;
            const int32_t n_got = llama_dfly_draft(
                    ctx_dft,
                    ctx_tgt,
                    seq_id,
                    dp.id_last,
                    dp.pos0,
                    has_pending_h[seq_id] ? pending_h[seq_id].data() : nullptr,
                    pending_sel_row[seq_id],
                    cap,
                    draft_buf.data(),
                    need_probs ? prob_buf.data() : nullptr);

            auto & result = *dp.result;
            result.clear();
            double chain = 1.0;
            for (int32_t i = 0; i < n_got; ++i) {
                const double p_i = (double) prob_buf[(size_t) i];
                if (params.p_min > 0.0f && p_i < (double) params.p_min) {
                    break;
                }
                if (cur_conf > 0.0) {
                    if (has_conf_head) {
                        // Never starve pos[0] (80%+ hit rate on Hy4 DFly2) unless confidence is truly flat (<0.20)
                        const double pos_thresh = (i == 0) ? std::min(cur_conf, 0.20) : cur_conf;
                        if (p_i < pos_thresh) {
                            break;
                        }
                    } else if ((chain *= p_i) < cur_conf) {
                        break;
                    }
                }
                result.push_back(draft_buf[(size_t) i]);
            }
            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
            dfly_ac.record_draft(seq_id, (int32_t) result.size(), cap);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        dfly_ac.on_accept(seq_id, n_accepted, is_other);
        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }
        const int32_t i_h = std::min<int32_t>((int32_t) n_accepted, n_rows - 1);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
        has_pending_h[seq_id]   = true;
        pending_sel_row[seq_id] = verify_sel_row0[seq_id] + i_h;
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || !has_pending_h[seq_id]) {
            return false;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
        has_pending_h[seq_id]   = true;
        pending_sel_row[seq_id] = -1;
    }
};

static bool common_speculative_env_enabled(const char * name, bool default_val) {
    const char * v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return default_val;
    }
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
}

static bool common_speculative_mtp_chain_enabled(const common_params_speculative_draft & params) {
    if (params.chain) {
        return true;
    }
    return common_speculative_env_enabled("LLAMA_SPEC_CHAIN", false);
}

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;
    int32_t batch_capacity = 0;
    int32_t ubatch_capacity = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe / qwen4exp): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // catch-up rows deferred from process() and prepended to the first draft decode (row 67)
    static constexpr int32_t defer_max = 64;
    bool defer_enabled = false;
    bool chain_graph   = false;

    // lane-298 OW-036 default ON (HQ78 Q7b, row 51): k=4 strength=3.0; LLAMA_SPEC_DRAFT_RECENT_PENALTY=0:0 turns it off
    int   recent_pen_k        = 4;
    float recent_pen_strength = 3.0f;

    // lane-303 (row 67) + lane-310 D172 (row 83): generic chained MTP drafting; qwen35 defaults to legacy pick
    // (argmax over first chain_sub rows, default 65536; LLAMA_SPEC_CHAIN_SUB overrides), other arches default to
    // the sequential top-k + penalty pick; LLAMA_SPEC_CHAIN_HEAD=legacy|seq overrides.
    static constexpr int32_t draft_top_k = 10;
    bool    chain_legacy = false;
    int     long_pos_n1  = 0; // > 0: draft depth capped at 1 from this position (arch-chosen, row 98)
    int32_t chain_sub    = 65536;
    bool    chain_check  = false;
    bool    chain_gate   = false;
    int64_t chain_check_rows = 0;
    int64_t chain_check_bad  = 0;

    struct {
        std::vector<llama_token>  tok;
        std::vector<llama_pos>    pos;
        std::vector<llama_seq_id> seq;
        std::vector<float>        embd;
    } defer;

    std::vector<float> zero_h; // dummy zero hidden row for chained draft slots j > 0

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    // Adaptive draft depth (draft-mtp-adaptive, row 82), see common_speculative_adaptive
    arifi_draft_vocab_ctrl vocab_ctrl;
    bool adaptive          = false;
    bool adaptive_cost_off = false; // LLAMA_SPEC_ADAPTIVE_COST_OFF=1 falls back to untimed hysteresis for A/B
    std::vector<int> n_cap;   // [n_seq] effective draft cap for the current draft() call
    std::vector<int> n_last;  // [n_seq] drafts attempted in the most recent draft() call
    std::vector<common_speculative_adaptive> adaptive_ctrl; // [n_seq] per-seq adaptive depth controller
    std::vector<int64_t> adaptive_t0; // [n_seq] draft() start of the open round (us), for cost-aware depth
    int64_t adaptive_rounds = 0;

    int32_t defer_capacity() const {
        const int32_t draft_rows = std::max(this->params.n_max, (int32_t) n_seq);
        const int32_t decode_capacity = std::min(batch_capacity, ubatch_capacity);
        return std::min(defer_max, std::max(0, decode_capacity - draft_rows));
    }

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq, bool adaptive = false)
        : common_speculative_impl(adaptive ? COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE : COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        this->adaptive          = adaptive;
        this->adaptive_cost_off = common_speculative_env_enabled("LLAMA_SPEC_ADAPTIVE_COST_OFF", false);
        n_cap.assign(n_seq, 0);
        n_last.assign(n_seq, 0);

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch_capacity  = (int32_t) llama_n_batch(ctx_dft);
        ubatch_capacity = (int32_t) llama_n_ubatch(ctx_dft);
        batch = common_batch(ctx_dft);
        zero_h.assign(n_embd, 0.0f);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = draft_top_k;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        const bool chain_enabled = common_speculative_mtp_chain_enabled(this->params);

        // HQ92 2026-10-13: Qwen3.5 defaults to the legacy pick; other arches default to sequential.
        // LLAMA_SPEC_CHAIN_HEAD=legacy|seq overrides for every arch.
        {
            char arch[32] = {0};
            llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", arch, sizeof(arch));
            chain_legacy = std::strcmp(arch, "qwen35") == 0;
            // lane-310 D435 (row 98, glmadclab timed WIN: long decode +8.0%, ids EXACT): GLM-5 own-head MTP drafts 1 from position 1024
            // (own head only = draft context on the target model; a sidecar file is unmeasured)
            const bool own_head = llama_get_model(ctx_dft) == llama_get_model(ctx_tgt);
            long_pos_n1 = own_head && std::strcmp(arch, "glm5-next") == 0 ? 1024 : 0;
        }
        if (const char * v = std::getenv("LLAMA_SPEC_LONG_POS_N1")) {
            long_pos_n1 = std::atoi(v);
        }
        if (const char * head = std::getenv("LLAMA_SPEC_CHAIN_HEAD")) {
            chain_legacy = std::strcmp(head, "legacy") == 0;
        }
        if (const char * sub = std::getenv("LLAMA_SPEC_CHAIN_SUB")) {
            chain_sub = std::atoi(sub);
        }
        chain_check = common_speculative_env_enabled("LLAMA_SPEC_CHAIN_CHECK", false);
        chain_gate  = common_speculative_env_enabled("LLAMA_SPEC_CHAIN_GATE",  false);

        if (const char * pen = std::getenv("LLAMA_SPEC_DRAFT_RECENT_PENALTY")) {
            if (std::sscanf(pen, "%d:%f", &recent_pen_k, &recent_pen_strength) != 2 || recent_pen_k < 0) {
                recent_pen_k = 0;
            }
            SPC_INF("draft recent-token penalty: k=%d strength=%.2f\n", recent_pen_k, recent_pen_strength);
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;
        chain_graph   = !is_mem_shared && !chain_heads && chain_enabled && llama_model_supports_mtp_chain(llama_get_model(ctx_dft));

        if (chain_enabled && !is_mem_shared && !chain_heads && !chain_graph) {
            SPC_WRN("%s", "chained MTP is not supported for this model; using sequential MTP\n");
        }

        // offload draft sampling to the backend (chained drafting outputs [id, p] rows directly)
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && !chain_graph) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(draft_top_k));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        if (chain_graph) {
            // the chain decode absorbs the deferred catch-up rows, one eval per round
            defer_enabled = true;
            SPC_INF("chained MTP drafting: pick=%s (top_k=%d sub=%d penalty k=%d strength=%.2f) check=%d gate=%d\n",
                    chain_legacy ? "legacy" : "sequential", chain_legacy ? 0 : (int) draft_top_k,
                    chain_legacy ? (int) chain_sub : 0, recent_pen_k, recent_pen_strength, (int) chain_check, (int) chain_gate);
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);
        vocab_ctrl.init(llama_get_model(ctx_tgt), n_seq, /*allow_dual_slice=*/ false, /*is_small_ar_mtp=*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        if (adaptive) {
            if (this->params.n_min_adaptive < 1 || this->params.n_min_adaptive > this->params.n_max) {
                GGML_ABORT("%s: invalid adaptive draft range: n_min_adaptive=%d, n_max=%d (n_min_adaptive must be in [1, n_max])",
                        __func__, this->params.n_min_adaptive, this->params.n_max);
            }

            adaptive_ctrl.assign(n_seq, common_speculative_adaptive());
            adaptive_t0.assign(n_seq, 0);
            for (uint32_t s = 0; s < n_seq; ++s) {
                adaptive_ctrl[s].reset(this->params.n_max, this->params.n_min_adaptive);
            }
            SPC_TRC("%s", "adaptive draft depth enabled (draft-mtp-adaptive)\n");
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory, chained heads, and chained graph (which defers host rows) keep the host rows
        if (!is_mem_shared && !chain_heads && !chain_graph) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        if (chain_check) {
            SPC_INF("chain check: %lld/%lld rows where the reduced-head id differs from the full-vocabulary id\n",
                    (long long) chain_check_bad, (long long) chain_check_rows);
        }

        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    // decode deferred catch-up rows standalone (no logits); used when no draft decode follows to absorb them
    bool flush_deferred() {
        if (defer.tok.empty()) {
            return true;
        }
        GGML_ASSERT(!is_mem_shared);

        auto * ctx_dft = this->params.ctx_dft;
        auto * mem_dft = llama_get_memory(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            llama_pos pos_min = -1;
            for (size_t k = 0; k < defer.pos.size(); ++k) {
                if (defer.seq[k] == seq_id) {
                    pos_min = pos_min < 0 ? defer.pos[k] : std::min(pos_min, defer.pos[k]);
                }
            }
            if (pos_min < 0) {
                continue;
            }
            const llama_pos pos_max_pre = llama_memory_seq_pos_max(mem_dft, seq_id);
            if (pos_max_pre >= pos_min) {
                SPC_WRN("stale draft KV for seq %d at deferred flush: pos_max %d >= flush start %d, trimming\n",
                        (int) seq_id, (int) pos_max_pre, (int) pos_min);
            }
            if (!llama_memory_seq_rm(mem_dft, seq_id, pos_min, -1)) {
                SPC_ERR("failed to trim draft memory for sequence %d at deferred flush\n", (int) seq_id);
                return false;
            }
        }

        batch.clear();
        for (size_t k = 0; k < defer.tok.size(); ++k) {
            const int32_t idx = batch.add(defer.tok[k], defer.pos[k], defer.seq[k], false);
            batch.set_embd_state(idx, { defer.embd.data() + k * (size_t) n_embd, 1, (size_t) n_embd });
        }

        const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        defer.tok.clear();
        defer.pos.clear();
        defer.seq.clear();
        defer.embd.clear();
        if (rc != 0) {
            SPC_ERR("llama_process(ctx_dft) deferred flush failed rc=%d\n", (int) rc);
            return false;
        }
        return true;
    }

    // drop deferred rows of seq_id with pos >= pos_from; returns true if any dropped
    bool drop_deferred_from(llama_seq_id seq_id, llama_pos pos_from) {
        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        size_t w = 0;
        for (size_t k = 0; k < defer.tok.size(); ++k) {
            if (defer.seq[k] == seq_id && defer.pos[k] >= pos_from) {
                continue;
            }
            if (w != k) {
                defer.tok[w] = defer.tok[k];
                defer.pos[w] = defer.pos[k];
                defer.seq[w] = defer.seq[k];
                std::memmove(defer.embd.data() + w * (size_t) n_embd,
                             defer.embd.data() + k * (size_t) n_embd, row_bytes);
            }
            w++;
        }

        const bool dropped = w < defer.tok.size();
        defer.tok.resize(w);
        defer.pos.resize(w);
        defer.seq.resize(w);
        defer.embd.resize(w * (size_t) n_embd);

        return dropped;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
        vocab_ctrl.begin(seq_id, prompt);

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max_mem = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        llama_pos pos_max_defer = -1;
        if (defer_enabled) {
            for (size_t k = 0; k < defer.pos.size(); ++k) {
                if (defer.seq[k] == seq_id) {
                    pos_max_defer = std::max(pos_max_defer, defer.pos[k]);
                }
            }
        }
        const llama_pos pos_max = std::max(pos_max_mem, pos_max_defer);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // Deferred rows at or past the incoming batch positions are stale: drop before any decode.
        if (defer_enabled && !defer.tok.empty()) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                drop_deferred_from(seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0]);
            }
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        const int32_t defer_cap = defer_capacity();
        if (!is_mem_shared && defer_enabled && batch_in.has_token() && n_tokens <= defer_cap) {
            // defer the catch-up rows; the first draft decode absorbs them, saving one eval per round
            if (!defer.tok.empty() && (int32_t) defer.tok.size() + n_tokens > defer_cap) {
                if (!flush_deferred()) {
                    return false;
                }
            }

            const size_t k0 = defer.tok.size();
            defer.tok.resize(k0 + n_tokens);
            defer.pos.resize(k0 + n_tokens);
            defer.seq.resize(k0 + n_tokens);
            defer.embd.resize((k0 + n_tokens) * (size_t) n_embd);

            const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];
                defer.tok[k0 + k] = t.id;
                defer.pos[k0 + k] = t.pos[0];
                defer.seq[k0 + k] = t.seq_id;
                if (k > 0) {
                    std::memcpy(defer.embd.data() + (k0 + k) * (size_t) n_embd, h_tgt + (size_t) (k - 1) * n_embd, row_bytes);
                }
            }
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                std::memcpy(defer.embd.data() + (k0 + i_batch_beg[seq_id]) * (size_t) n_embd, pending_h[seq_id].data(), row_bytes);
            }
        } else if (!is_mem_shared) {
            if (defer_enabled && !flush_deferred()) {
                return false;
            }

            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        bool any_drafting = false;
        if (adaptive && !adaptive_cost_off) {
            const int64_t t_now = ggml_time_us();
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (dparams[s].drafting) {
                    adaptive_t0[s] = t_now;
                }
            }
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            any_drafting = any_drafting || dparams[seq_id].drafting;
        }
        if (any_drafting) {
            llama_set_draft_vocab_cap(ctx_dft, vocab_ctrl.cap_for_batch(dparams));
        }

        // chained drafting (row 67): one decode drafts n_max tokens for a single greedy sequence.
        // Consumes deferred catch-up rows itself and prepends them to the chain batch.
        if (chain_graph && any_drafting && !params.probabilistic) {
            llama_seq_id seq_one = -1;
            int n_seq_drafting = 0;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq; ++s) {
                if (dparams[s].drafting) {
                    n_seq_drafting++;
                    seq_one = s;
                }
            }

            if (n_seq_drafting == 1 && !dparams[seq_one].result_q) {
                auto & dp = dparams[seq_one];
                auto * smpl = smpls[seq_one].get();
                common_sampler_reset(smpl);

                n_cap[seq_one] = adaptive ? adaptive_ctrl[seq_one].n_cur : params.n_max;
                if (dp.n_max > 0 && dp.n_max < n_cap[seq_one]) {
                    n_cap[seq_one] = dp.n_max;
                }
                if (long_pos_n1 > 0 && dp.pos0 >= long_pos_n1) {
                    n_cap[seq_one] = std::min(n_cap[seq_one], 1);
                }
                const int n_cap_one = n_cap[seq_one];
                int n_chain = chain_gate ? 1 : n_cap_one;

                // deferred rows at or past pos0 hold rejected verify candidates; drop them
                drop_deferred_from(seq_one, dp.pos0);

                bool defer_other = false;
                for (size_t k = 0; k < defer.tok.size(); ++k) {
                    defer_other = defer_other || defer.seq[k] != seq_one;
                }
                if (defer_other && !flush_deferred()) {
                    return;
                }

                batch.clear();

                // deferred catch-up rows ride along before the chain rows; keep defer alive until llama_process returns
                const int n_catchup = (int) defer.tok.size();
                for (int k = 0; k < n_catchup; ++k) {
                    const int32_t idx = batch.add(defer.tok[k], defer.pos[k], defer.seq[k], false);
                    batch.set_embd_state(idx, { defer.embd.data() + (size_t) k * n_embd, 1, (size_t) n_embd });
                }

                for (int j = 0; j < n_chain; ++j) {
                    const int32_t idx = batch.add(j == 0 ? dp.id_last : 0, dp.pos0 + j, seq_one, true);
                    batch.set_embd_state(idx, { j == 0 ? pending_h[seq_one].data() : zero_h.data(), 1, (size_t) n_embd });
                }

                if (batch.size() > 0) {
                    llama_pos pos_min = batch.tokens[0].pos[0];
                    for (int k = 1; k < batch.size(); ++k) {
                        pos_min = std::min(pos_min, batch.tokens[k].pos[0]);
                    }
                    auto * mem_dft = llama_get_memory(ctx_dft);
                    const llama_pos pos_max_pre = llama_memory_seq_pos_max(mem_dft, seq_one);
                    if (pos_max_pre >= pos_min) {
                        SPC_WRN("stale draft KV for seq %d before chain decode: pos_max %d >= batch start %d, trimming\n",
                                (int) seq_one, (int) pos_max_pre, (int) pos_min);
                    }
                    if (!llama_memory_seq_rm(mem_dft, seq_one, pos_min, -1)) {
                        SPC_ERR("failed to trim draft memory for sequence %d before chain decode\n", (int) seq_one);
                        defer.tok.clear();
                        defer.pos.clear();
                        defer.seq.clear();
                        defer.embd.clear();
                        return;
                    }
                }

                auto & result = *dp.result;
                std::vector<float> gate_h;
                bool first_decode = true;
                while (true) {
                    llama_token hist[LLAMA_MTP_CHAIN_HIST_MAX];
                    int32_t n_hist = 0;
                    for (int r = (int) result.size() - 1; r >= 0 && n_hist < LLAMA_MTP_CHAIN_HIST_MAX; --r) {
                        hist[n_hist++] = result[r];
                    }
                    if (n_hist < LLAMA_MTP_CHAIN_HIST_MAX) {
                        hist[n_hist++] = dp.id_last;
                    }
                    if (dp.prompt) {
                        for (int r = (int) dp.prompt->size() - 1; r >= 0 && n_hist < LLAMA_MTP_CHAIN_HIST_MAX; --r) {
                            hist[n_hist++] = (*dp.prompt)[r];
                        }
                    }
                    if (chain_legacy) {
                        llama_set_mtp_chain_pick(ctx_dft, 0, chain_sub, 0, 0.0f, nullptr, 0, chain_check);
                    } else {
                        llama_set_mtp_chain_pick(ctx_dft, draft_top_k, 0, recent_pen_k, recent_pen_strength, hist, n_hist, chain_check);
                    }

                    llama_set_mtp_chain(ctx_dft, true);
                    const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                    llama_set_mtp_chain(ctx_dft, false);

                    if (first_decode) {
                        defer.tok.clear();
                        defer.pos.clear();
                        defer.seq.clear();
                        defer.embd.clear();
                        first_decode = false;
                    }

                    if (ret != 0) {
                        SPC_ERR("llama_process(chain) returned %d\n", ret);
                        return;
                    }

                    const float * lp = llama_get_logits(ctx_dft);
                    const int stride = chain_check ? 4 : 2;

                    if (chain_check) {
                        for (int j = 0; j < n_chain; ++j) {
                            if (++chain_check_rows % 256 == 0) {
                                SPC_INF("chain check: %lld/%lld rows differ\n", (long long) chain_check_bad, (long long) chain_check_rows);
                            }
                            if (lp[stride*j + 2] != lp[stride*j + 3]) {
                                chain_check_bad++;
                                SPC_WRN("chain check: row %d reduced-head id %d != full-vocabulary id %d (%lld/%lld rows differ)\n",
                                        j, (int) lp[stride*j + 2], (int) lp[stride*j + 3],
                                        (long long) chain_check_bad, (long long) chain_check_rows);
                            }
                        }
                    }

                    bool cut = false;
                    for (int j = 0; j < n_chain; ++j) {
                        const llama_token id = (llama_token) lp[stride*j + 0];
                        const float       p  =               lp[stride*j + 1];

                        SPC_DBG(" - seq_id %d, chain candidate %3d: %6d (%8.3f) '%s'\n",
                                seq_one, (int) result.size(), id, p,
                                common_token_to_piece(ctx_dft, id).c_str());

                        if (p < params.p_min) {
                            cut = true;
                            break;
                        }

                        result.push_back(id);

                        if ((int) result.size() >= n_cap_one) {
                            break;
                        }
                    }

                    if (!chain_gate || cut || (int) result.size() >= n_cap_one) {
                        break;
                    }

                    const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, batch.size() - 1);
                    gate_h.assign(h_row, h_row + n_embd);
                    batch.clear();
                    const int32_t idx = batch.add(result.back(), dp.pos0 + (llama_pos) result.size(), seq_one, true);
                    batch.set_embd_state(idx, { gate_h.data(), 1, (size_t) n_embd });
                    n_chain = 1;
                }

                n_last[seq_one] = (int) result.size();

                if (!adaptive && dp.result->size() < (size_t) params.n_min) {
                    dp.result->clear();
                }
                return;
            }
        }

        // multi-sequence / probabilistic fallback: flush any deferred catch-up rows before sequential drafting
        if (any_drafting && !defer.tok.empty()) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (dparams[seq_id].drafting) {
                    drop_deferred_from(seq_id, dparams[seq_id].pos0);
                }
            }
            if (!flush_deferred()) {
                return;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            n_cap[seq_id] = adaptive ? adaptive_ctrl[seq_id].n_cur : params.n_max;
            if (dp.n_max > 0 && dp.n_max < n_cap[seq_id]) {
                n_cap[seq_id] = dp.n_max;
            }
            if (long_pos_n1 > 0 && dp.pos0 >= long_pos_n1) {
                n_cap[seq_id] = std::min(n_cap[seq_id], 1);
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                // add drafted token for each sequence
                llama_token id    = dp.result_q ? id_sampled : cur_p->data[0].id;
                float       p_top = cur_p->data[0].p;

                // lane-298 OW-036 (row 51): LLAMA_SPEC_DRAFT_RECENT_PENALTY="k:strength" subtracts `strength` from the
                // draft logit of tokens among the last k history tokens, then re-picks over the top-k candidates.
                // Greedy draft side only (!dp.result_q): probabilistic rejection sampling keeps raw q unchanged.
                if (!dp.result_q && recent_pen_k > 0 && cur_p->size > 0) {
                    std::vector<llama_token> recent;
                    for (int r = (int) result.size() - 1; r >= 0 && (int) recent.size() < recent_pen_k; --r) {
                        recent.push_back(result[r]);
                    }
                    if ((int) recent.size() < recent_pen_k) {
                        recent.push_back(dp.id_last);
                    }
                    if (dp.prompt) {
                        for (int r = (int) dp.prompt->size() - 1; r >= 0 && (int) recent.size() < recent_pen_k; --r) {
                            recent.push_back((*dp.prompt)[r]);
                        }
                    }
                    float l_max = -INFINITY;
                    std::vector<float> l(cur_p->size);
                    for (size_t c = 0; c < cur_p->size; ++c) {
                        l[c] = cur_p->data[c].logit;
                        if (std::find(recent.begin(), recent.end(), cur_p->data[c].id) != recent.end()) {
                            l[c] -= recent_pen_strength;
                        }
                        l_max = std::max(l_max, l[c]);
                    }
                    const float l_cutoff = l_max - 20.0f;
                    double z = 0.0;
                    size_t c_best = 0;
                    for (size_t c = 0; c < cur_p->size; ++c) {
                        if (l[c] > l_cutoff) {
                            z += std::exp((double) (l[c] - l_max));
                        }
                        if (l[c] > l[c_best]) {
                            c_best = c;
                        }
                    }
                    id    = cur_p->data[c_best].id;
                    p_top = (float) (std::exp((double) (l[c_best] - l_max)) / z);
                }

                // only collect very high-confidence draft tokens (arifi v1.1.5: p_min applies to greedy only; sampled always uses 0)
                const float eff_p_min = dp.result_q ? 0.0f : params.p_min;
                if (p_top < eff_p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if (n_cap[seq_id] <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            n_last[seq_id] = (int) dp.result->size();

            if (!adaptive && dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        if (adaptive && !is_other) {
            const int depth_before = adaptive_ctrl[seq_id].n_cur;
            const int64_t t_round = (!adaptive_cost_off && adaptive_t0[seq_id] > 0) ? (ggml_time_us() - adaptive_t0[seq_id]) : -1;
            adaptive_t0[seq_id] = 0;
            adaptive_ctrl[seq_id].update(n_last[seq_id], n_accepted, params.n_max, params.n_min_adaptive, t_round);
            if (t_round >= 0 && ++adaptive_rounds % 32 == 0) {
                const auto & c = adaptive_ctrl[seq_id];
                SPC_INF("adaptive depth seq %d: cap %d, tokens/s at cap-1 %.2f cap %.2f cap+1 %.2f, q = (%.2f %.2f %.2f %.2f %.2f)\n",
                        (int) seq_id, c.n_cur, c.rate(std::max(1, c.n_cur - 1)) * 1e6, c.rate(c.n_cur) * 1e6, c.rate(c.n_cur + 1) * 1e6,
                        c.q[1], c.q[2], c.q[3], c.q[4], c.q[5]);
            }
            if (adaptive_ctrl[seq_id].n_cur != depth_before) {
                SPC_DBG("adaptive draft depth seq %d: %d -> %d (n_draft=%d, n_accepted=%d)\n",
                        (int) seq_id, depth_before, adaptive_ctrl[seq_id].n_cur, n_last[seq_id], n_accepted);
            }
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }
};

// ArifiLabs T1-36: Fast O(1) hash-indexed Longest-Suffix / Copy-Paste speculative drafter cascaded
// ahead of neural drafters (DFlash2, D-MTP, DSpine, DFlash, DFly2, DSpark, MTP).
// - Zero GPU cost (<1 us CPU lookup even at 128K-1M context via 65536-bucket incremental 4-gram index).
// - 100% lossless / bit-exact (0.0 KLD) on both greedy (temp=0) and sampled (temp>0) requests.
// - Adaptive draft length (8 -> 16 -> 32 tokens) + streak/cooldown gating so fresh text stays at
//   ~0% overhead while code edits, refactoring, structured JSON, and RAG jump to 150-300+ tok/s.
struct common_speculative_impl_prompt_copy final : public common_speculative_impl {
    static constexpr uint32_t HASH_BITS  = 16u;
    static constexpr uint32_t HASH_SIZE  = 1u << HASH_BITS;
    static constexpr uint32_t HASH_MASK  = HASH_SIZE - 1u;
    static constexpr int32_t  MAX_WIN    = 1048576; // 1M-token window (~4 MiB CPU RAM, 0 GPU VRAM)
    static constexpr uint32_t SAM_MAX_WIN = 262144u; // 256K exact Link-Cut-Tree Suffix Automaton window
    static constexpr int32_t  MAX_CHAIN  = 24;
    static constexpr int32_t  MAX_EXT    = 64;

    struct bucket_entry {
        int32_t  pos = -1;
        uint32_t gen = 0u;
    };

    struct seq_state {
        std::vector<bucket_entry> bucket;
        std::vector<int32_t>      prev_occ;
        uint32_t                  gen = 1u;
        int32_t                   win_base = 0;
        int32_t                   indexed_len = 0;
        llama_token               check_first = LLAMA_TOKEN_NULL;
        llama_token               check_last  = LLAMA_TOKEN_NULL;
        arifi_token_sam           sam { SAM_MAX_WIN };
        bool                      sam_armed = false;
        int32_t                   sam_indexed_len = 0;
        llama_token               sam_check_first = LLAMA_TOKEN_NULL;
        llama_token               sam_check_mid   = LLAMA_TOKEN_NULL;
        llama_token               sam_check_last  = LLAMA_TOKEN_NULL;
        int32_t                   streak = 0;
        int32_t                   cooldown = 0;
        int32_t                   last_draft_len = 0;
    };

    int32_t match_n = 6;
    int32_t cap_max = 48;
    int32_t tgt_rs_limit = 0;
    bool    has_neural = true;
    bool    sam_enabled = true;
    std::vector<seq_state> states;

    static inline uint32_t hash4(llama_token t0, llama_token t1, llama_token t2, llama_token t3) {
        uint64_t h = (uint64_t) (uint32_t) t0 * 0x9e3779b97f4a7c15ULL;
        h ^= (uint64_t) (uint32_t) t1 * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
        h ^= (uint64_t) (uint32_t) t2 * 0x9e3779b97f4a7c15ULL;
        h = (h ^ (h >> 27)) * 0xbf58476d1ce4e5b9ULL;
        h ^= (uint64_t) (uint32_t) t3;
        h ^= h >> 31;
        return (uint32_t) (h & HASH_MASK);
    }

    void reset_seq(seq_state & s) {
        if (++s.gen == 0u) {
            std::fill(s.bucket.begin(), s.bucket.end(), bucket_entry{ -1, 0u });
            s.gen = 1u;
        }
        s.win_base        = 0;
        s.indexed_len     = 0;
        s.check_first     = LLAMA_TOKEN_NULL;
        s.check_last      = LLAMA_TOKEN_NULL;
        if (s.sam.initialized()) {
            s.sam.reset();
        }
        s.sam_armed       = false;
        s.sam_indexed_len = 0;
        s.sam_check_first = LLAMA_TOKEN_NULL;
        s.sam_check_mid   = LLAMA_TOKEN_NULL;
        s.sam_check_last  = LLAMA_TOKEN_NULL;
        s.streak          = 0;
        s.cooldown        = 0;
        s.last_draft_len  = 0;
    }

    bool update_sam(seq_state & s, const llama_tokens & hist) {
        if (!sam_enabled) {
            return false;
        }
        const int32_t L = (int32_t) hist.size();
        const int32_t target_len = L - 1; // index hist[0..L-2] so query_tail2(hist[L-1], id_last) always has >=1 continuation
        if (target_len <= 0 || (uint32_t) target_len > SAM_MAX_WIN) {
            if (s.sam.initialized()) {
                s.sam.release();
            }
            s.sam_indexed_len = 0;
            return false;
        }
        const bool need_rebuild =
            s.sam_indexed_len == 0 ||
            target_len < s.sam_indexed_len ||
            hist[0] != s.sam_check_first ||
            hist[s.sam_indexed_len / 2] != s.sam_check_mid ||
            hist[s.sam_indexed_len - 1] != s.sam_check_last;
        if (need_rebuild) {
            s.sam.reset();
            s.sam_indexed_len = 0;
        }
        for (int32_t i = s.sam_indexed_len; i < target_len; ++i) {
            if (!s.sam.extend_one((uint32_t) hist[i])) {
                s.sam.release();
                s.sam_indexed_len = 0;
                return false;
            }
        }
        s.sam_indexed_len = target_len;
        s.sam_check_first = hist[0];
        s.sam_check_mid   = hist[target_len / 2];
        s.sam_check_last  = hist[target_len - 1];
        return true;
    }

    void update_index(seq_state & s, const llama_tokens & hist) {
        const int32_t L = (int32_t) hist.size();
        if (s.bucket.empty()) {
            s.bucket.resize(HASH_SIZE);
        }
        const bool need_rebuild =
            s.indexed_len == 0 ||
            L < s.indexed_len ||
            (L - s.win_base) > (MAX_WIN + 16384) ||
            hist[s.win_base] != s.check_first ||
            hist[s.indexed_len - 1] != s.check_last;

        int32_t start_end = s.indexed_len;
        if (need_rebuild) {
            if (++s.gen == 0u) {
                std::fill(s.bucket.begin(), s.bucket.end(), bucket_entry{ -1, 0u });
                s.gen = 1u;
            }
            s.win_base = std::max(0, L - MAX_WIN);
            s.prev_occ.assign((size_t) (L - s.win_base) + 64u, -1);
            start_end = s.win_base + 3;
        } else {
            const size_t need_sz = (size_t) (L - s.win_base);
            if (s.prev_occ.size() < need_sz) {
                s.prev_occ.resize(std::max(need_sz, s.prev_occ.size() * 2u), -1);
            }
        }

        // Index every 4-gram hist[i..i+3] with end_pos = i+3 in [max(win_base+3, start_end) .. L-1]
        const int32_t end_lo = std::max(s.win_base + 3, start_end);
        for (int32_t end_pos = end_lo; end_pos < L; ++end_pos) {
            const int32_t i = end_pos - 3;
            const uint32_t b = hash4(hist[i], hist[i + 1], hist[i + 2], hist[i + 3]);
            auto & ent = s.bucket[b];
            const int32_t old_pos = (ent.gen == s.gen) ? ent.pos : -1;
            s.prev_occ[(size_t) (i - s.win_base)] = old_pos;
            ent.pos = i;
            ent.gen = s.gen;
        }

        s.indexed_len = L;
        if (L > s.win_base) {
            s.check_first = hist[s.win_base];
            s.check_last  = hist[L - 1];
        }
    }

    common_speculative_impl_prompt_copy(uint32_t n_seq, int32_t match_n, int32_t cap_max, int32_t tgt_rs_limit, bool has_neural)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, cap_max)
        , match_n(std::max(4, match_n))
        , cap_max(std::max(1, cap_max))
        , tgt_rs_limit(std::max(0, tgt_rs_limit))
        , has_neural(has_neural)
        , sam_enabled([] {
            const char * e = std::getenv("LLAMA_ARIFI_SPEC_SAM");
            return !(e != nullptr && e[0] == '0');
        }())
        , states(n_seq)
    {
        SPC_INF("suffix-cascade lossless fast-path enabled: min_match=%d, cap_max=%d, rs_limit=%d, has_neural=%d, sam=%d (256K LCT)\n",
                this->match_n, this->cap_max, this->tgt_rs_limit, this->has_neural ? 1 : 0, this->sam_enabled ? 1 : 0);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) states.size()) {
            reset_seq(states[seq_id]);
        }
    }

    bool process(const common_batch & /*batch*/) override { return true; }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) states.size()) {
            return;
        }
        auto & s = states[seq_id];
        if (is_other) {
            if (s.cooldown > 0) {
                s.cooldown--;
            }
            if (n_accepted < 2) {
                s.streak = 0;
            }
            return;
        }
        if (n_accepted >= 4 || (s.last_draft_len > 0 && (int32_t) n_accepted >= s.last_draft_len - 1 && n_accepted >= 2)) {
            s.streak = std::min(s.streak + 1, 8);
            s.cooldown = 0;
        } else if (n_accepted <= 1) {
            s.streak = 0;
            if (has_neural) {
                s.cooldown = 6;
            } else if (s.indexed_len >= 16384 && n_accepted == 0) {
                s.cooldown = 2;
            }
        } else {
            s.streak = std::max(0, s.streak - 1);
            s.cooldown = 0;
        }
        s.last_draft_len = 0;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || dp.prompt == nullptr) {
                continue;
            }
            const auto & hist = *dp.prompt;
            const int32_t L = (int32_t) hist.size();
            if (L < 5) {
                continue;
            }

            auto & s = states[seq_id];
            update_index(s, hist);

            const llama_token k0 = hist[L - 3];
            const llama_token k1 = hist[L - 2];
            const llama_token k2 = hist[L - 1];
            const llama_token k3 = dp.id_last;

            const uint32_t b = hash4(k0, k1, k2, k3);
            const auto & ent = s.bucket[b];
            const bool has_hash_hit = (ent.gen == s.gen && ent.pos >= 0);
            if (!has_hash_hit && !s.sam_armed) {
                continue;
            }

            // Effective minimum match length:
            // - In a locked copy streak: drop to max(4, match_n - 2) so single-token edits re-lock instantly.
            // - In post-miss cooldown with a neural drafter behind us: require an unmistakable long match (+4).
            // - At long context (>=16K) with a neural drafter behind us (cold streak=0): raise initial lock by +2
            //   to avoid birthday-paradox collisions on repeated boilerplate / haystacks.
            int32_t eff_min = match_n;
            if (has_neural && match_n >= 16 && L >= 8192) {
                // Giant-MoE long-context guard: require a 32-token verbatim span so repeated boilerplate /
                // archive notes at 32K-1M never steal steps from 0-KV DFly2, while 2K code-edit keeps match=16.
                eff_min = 32;
            } else if (s.streak >= 1) {
                eff_min = std::max(4, match_n - 2);
            } else if (has_neural && s.cooldown > 0) {
                eff_min = match_n + 4;
            } else if (has_neural && L >= 16384) {
                eff_min = match_n + 2;
            } else if (!has_neural && s.cooldown > 0) {
                eff_min = match_n + 2;
            }

            int32_t match_pos = -1;
            int32_t best_len = 0;
            llama_token best_next = LLAMA_TOKEN_NULL;
            int32_t second_conflict_len = 0;
            bool hash_truncated = false;
            if (has_hash_hit) {
                int32_t hops = 0;
                int32_t pos = ent.pos;
                for (; pos >= s.win_base && hops < MAX_CHAIN; pos = s.prev_occ[(size_t) (pos - s.win_base)], ++hops) {
                    // Need at least 1 continuation token after pos+3 (and don't overlap the trailing key itself)
                    if (pos + 4 >= L) {
                        continue;
                    }
                    if (hist[pos + 3] != k3 || hist[pos + 2] != k2 || hist[pos + 1] != k1 || hist[pos] != k0) {
                        continue;
                    }
                    int32_t ext = 0;
                    const int32_t max_ext = std::min({ MAX_EXT, pos - s.win_base, L - 3 });
                    while (ext < max_ext && hist[pos - 1 - ext] == hist[L - 4 - ext]) {
                        ++ext;
                    }
                    const int32_t mlen = 4 + ext;
                    const llama_token next_tok = hist[pos + 4];
                    if (mlen > best_len) {
                        if (match_pos >= 0 && best_next != next_tok && best_len > second_conflict_len) {
                            second_conflict_len = best_len;
                        }
                        best_len  = mlen;
                        match_pos = pos + 4;
                        best_next = next_tok;
                        if (best_len >= 24 && hops >= 4) {
                            break; // unmistakable long verbatim span; prefer most recent
                        }
                    } else if (match_pos >= 0 && next_tok != best_next && mlen > second_conflict_len) {
                        second_conflict_len = mlen;
                    }
                }
                if (hops == MAX_CHAIN && pos >= s.win_base) {
                    hash_truncated = true;
                }
            }

            // ArifiLabs v1.3.1: Lazy-armed exact Link-Cut-Tree SAM lookup.
            // Zero overhead / zero RAM on short clean prompts where the 4-gram chain never truncates;
            // automatically arms the moment a boilerplate-heavy bucket hits MAX_CHAIN=24, bypassing
            // chain truncation and MAX_EXT=64 for the rest of the sequence (+29.6% on multi-file edits).
            if (sam_enabled && (hash_truncated || s.sam_armed)) {
                s.sam_armed = true;
                if (update_sam(s, hist)) {
                    const auto sr = s.sam.query_tail2((uint32_t) hist[L - 1], (uint32_t) dp.id_last);
                    if ((int32_t) sr.match_len > best_len && (int32_t) sr.match_end < L) {
                        if (match_pos >= 0 && best_next != hist[sr.match_end] && best_len > second_conflict_len) {
                            second_conflict_len = best_len;
                        }
                        best_len  = (int32_t) sr.match_len;
                        match_pos = (int32_t) sr.match_end;
                    }
                }
            }

            if (match_pos < 0 || best_len < eff_min) {
                continue;
            }
            // Ambiguity guard (ArifiLabs v1.3.0): if a long-context prompt has multiple occurrences of the
            // same suffix predicting DIFFERENT next tokens (e.g. repeated haystack / boilerplate phrases),
            // avoid gambling an expensive verify burst on the wrong branch.
            if (second_conflict_len >= eff_min && second_conflict_len + 2 >= best_len &&
                ((has_neural && L >= 4096 && best_len < 16) || (!has_neural && L >= 16384 && best_len < 12))) {
                continue;
            }

            // Adaptive draft length: cautious 8-token probe on first hit, ramping smoothly to cap_max (32) on long/locked spans
            int32_t k_draft = cap_max;
            if (has_neural) {
                if (s.streak == 0 && best_len < match_n + 2) {
                    k_draft = std::min(cap_max, 8);
                } else if (s.streak <= 1 && best_len < match_n + 6) {
                    k_draft = std::min(cap_max, std::max(16, best_len * 2));
                }
            }

            int32_t limit = (dp.n_max > 0) ? std::min(k_draft, dp.n_max) : k_draft;
            if (tgt_rs_limit > 0) {
                limit = std::min(limit, tgt_rs_limit);
            }
            const int32_t avail = std::min(limit, L - match_pos);
            const int32_t min_emit = has_neural ? 3 : 1;
            if (avail < min_emit) {
                continue;
            }

            auto & result = *dp.result;
            result.reserve((size_t) avail);
            for (int32_t j = 0; j < avail; ++j) {
                result.push_back(hist[match_pos + j]);
            }
            s.last_draft_len = avail;
        }
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;

        // lane-298 miss-cost gate: emitted draft length cap (0 = gate off)
        int cap = 0;
    };

    std::vector<seq_info> sinfos;

    // lane-298: LLAMA_SPEC_NGRAM_CAP0=c caps each ngram draft at c tokens after a miss; the cap doubles on
    // every fully accepted draft up to n_max. The n_min match test is unchanged (still looked up in full), so a
    // miss costs a (c+1)-row verify instead of an (n_max+1)-row one. Verify decides the tokens: lossless.
    int cap0 = 0;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        if (const char * c = std::getenv("LLAMA_SPEC_NGRAM_CAP0")) {
            cap0 = std::max(0, std::atoi(c));
            SPC_INF("ngram_mod miss-cost gate: cap0=%d n_max=%d\n", cap0, this->params.n_max);
        }

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;
        sinfo.cap = cap0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        if (sinfo.cap > 0 && (int) result.size() > sinfo.cap) {
            result.resize(sinfo.cap);
        }

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        if (cap0 > 0 && sinfo.n_draft_last > 0) {
            sinfo.cap = n_accepted >= sinfo.n_draft_last ? std::min(2 * std::max(sinfo.cap, cap0), params.n_max) : cap0;
        }

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// NVIDIA SoloSpec (NVlabs/SoloSpec) native self-drafting on target weights:
// Uses a lightweight LoRA adapter toggled ON during non-causal block diffusion drafting
// (with exact top-8 soft carry embeddings from the prior verifier tail) and OFF during
// standard causal verification, with zero separate draft model and zero sched_reserve stalls.
struct common_speculative_impl_draft_solospec : public common_speculative_impl {
    static constexpr int32_t CARRY_TOPK = 8;

    common_params_speculative_draft params;
    llama_context * ctx_tgt   = nullptr;
    llama_model   * model_tgt = nullptr;
    llama_adapter_lora * lora = nullptr;
    llama_batch_ext    * bext = nullptr;

    llama_token mask_id = LLAMA_TOKEN_NULL;
    int32_t     n_embd  = 0;
    int32_t     n_vocab = 0;

    std::vector<float> mask_embd;
    std::vector<float> tmp_embd;
    std::vector<float> batch_embd;
    std::unordered_map<llama_token, std::vector<float>> embd_cache;

    struct seq_state {
        int32_t last_width = 0;
        std::vector<std::array<llama_token, CARRY_TOPK>> carry_ids;
        std::vector<std::array<float,       CARRY_TOPK>> carry_w;
        int32_t carry_len = 0;
    };
    std::vector<seq_state> seqs;

    bool fetch_embd(llama_token tok, float * dst) {
        if (tok == mask_id && !mask_embd.empty()) {
            std::memcpy(dst, mask_embd.data(), (size_t) n_embd * sizeof(float));
            return true;
        }
        auto it = embd_cache.find(tok);
        if (it != embd_cache.end()) {
            std::memcpy(dst, it->second.data(), (size_t) n_embd * sizeof(float));
            return true;
        }
        if (!llama_model_get_token_embd(model_tgt, tok, dst, n_embd)) {
            return false;
        }
        if (embd_cache.size() >= 4096) {
            embd_cache.clear();
        }
        embd_cache.emplace(tok, std::vector<float>(dst, dst + n_embd));
        return true;
    }

    common_speculative_impl_draft_solospec(const common_params_speculative & sp, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC, n_seq, std::clamp(sp.draft.n_max, 1, 31))
        , params(sp.draft)
        , ctx_tgt(sp.draft.ctx_tgt)
    {
        if (!ctx_tgt) {
            throw std::runtime_error("draft-solospec requires target context (ctx_tgt)");
        }
        model_tgt = const_cast<llama_model *>(llama_get_model(ctx_tgt));
        const std::string & adapter_path = params.mparams.path;
        if (adapter_path.empty()) {
            throw std::runtime_error("draft-solospec requires a SoloSpec GGUF LoRA adapter path (-md <lora.gguf>)");
        }

        lora = llama_adapter_lora_init(model_tgt, adapter_path.c_str());
        if (!lora) {
            throw std::runtime_error("draft-solospec: failed to load SoloSpec LoRA adapter: " + adapter_path);
        }

        // Attach dedicated SoloSpec LoRA (immune to per-request server LoRA resets) so sched_reserve()
        // reserves compute buffers once, then disable for base prefill & verify passes.
        llama_set_solospec_lora(ctx_tgt, lora);
        llama_set_lora_enabled(ctx_tgt, false);

        n_embd  = llama_model_n_embd(model_tgt);
        const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
        n_vocab = llama_vocab_n_tokens(vocab);

        // Resolve mask token from adapter metadata or default Qwen <|fim_pad|>
        std::string mask_str = "<|fim_pad|>";
        char buf[128] = {};
        if (llama_adapter_meta_val_str(lora, "adapter.solospec.mask_token", buf, sizeof(buf)) > 0) {
            mask_str = buf;
        }
        std::vector<llama_token> mtoks(4);
        int32_t nm = llama_tokenize(vocab, mask_str.c_str(), (int32_t) mask_str.size(), mtoks.data(), (int32_t) mtoks.size(), false, true);
        if (nm == 1) {
            mask_id = mtoks[0];
        } else {
            // Fallback scan exact token text match
            for (llama_token tid = 0; tid < n_vocab; ++tid) {
                const char * txt = llama_vocab_get_text(vocab, tid);
                if (txt && mask_str == txt) {
                    mask_id = tid;
                    break;
                }
            }
        }
        if (mask_id == LLAMA_TOKEN_NULL) {
            mask_id = llama_vocab_fim_pad(vocab);
        }
        if (mask_id == LLAMA_TOKEN_NULL) {
            throw std::runtime_error("draft-solospec: failed to resolve mask token '" + mask_str + "' in target vocab");
        }

        mask_embd.resize(n_embd);
        tmp_embd.resize(n_embd);
        if (!llama_model_get_token_embd(model_tgt, mask_id, mask_embd.data(), n_embd)) {
            throw std::runtime_error("draft-solospec: failed to read mask token embedding from target model");
        }

        seqs.resize(n_seq);
        bext = llama_batch_ext_init(ctx_tgt);
        SPC_INF("SoloSpec self-drafting active: adapter='%s', mask_token='%s' (id=%d), n_max=%d (width=%d), zero-reserve LoRA toggle enabled\n",
                adapter_path.c_str(), mask_str.c_str(), (int) mask_id, n_max, n_max + 1);
    }

    ~common_speculative_impl_draft_solospec() override {
        if (bext) {
            llama_batch_ext_free(bext);
            bext = nullptr;
        }
        if (ctx_tgt) {
            llama_set_lora_enabled(ctx_tgt, true);
            llama_set_lora_row_start(ctx_tgt, 0);
            llama_set_solospec_lora(ctx_tgt, nullptr);
        }
        if (lora) {
            llama_adapter_lora_free(lora);
            lora = nullptr;
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        if (seq_id >= 0 && (size_t) seq_id < seqs.size()) {
            seqs[seq_id].last_width = 0;
            seqs[seq_id].carry_len  = 0;
        }
    }

    bool process(const common_batch & /*batch*/) override {
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        llama_memory_t mem = llama_get_memory(ctx_tgt);
        if (!mem) {
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & cur = dparams[seq_id];
            if (!cur.drafting) {
                continue;
            }
            const int32_t max_draft = std::min(n_max, cur.n_max > 0 ? cur.n_max : n_max);
            if (max_draft < 1) {
                continue;
            }
            const int32_t width = max_draft + 1;
            const llama_pos pos0 = cur.pos0;
            if (pos0 <= 0) {
                continue;
            }

            // Build input embeddings [width, n_embd]:
            //   row 0: exact embedding of id_last (pending verified token)
            //   rows 1..carry_len: soft top-8 embedding blend from previous verifier tail
            //   remaining rows: mask token embedding
            batch_embd.resize((size_t) width * (size_t) n_embd);
            if (!fetch_embd(cur.id_last, batch_embd.data())) {
                continue;
            }
            auto & st = seqs[seq_id];
            for (int32_t j = 1; j < width; ++j) {
                float * dst = batch_embd.data() + (size_t) j * (size_t) n_embd;
                if (j - 1 < st.carry_len && (size_t) (j - 1) < st.carry_ids.size()) {
                    std::fill(dst, dst + n_embd, 0.0f);
                    const auto & cids = st.carry_ids[j - 1];
                    const auto & cw   = st.carry_w[j - 1];
                    bool ok = true;
                    for (int32_t k = 0; k < CARRY_TOPK; ++k) {
                        if (cw[k] <= 0.0f || cids[k] < 0) {
                            continue;
                        }
                        if (!fetch_embd(cids[k], tmp_embd.data())) {
                            ok = false;
                            break;
                        }
                        const float wk = cw[k];
                        for (int32_t d = 0; d < n_embd; ++d) {
                            dst[d] += wk * tmp_embd[d];
                        }
                    }
                    if (!ok) {
                        std::memcpy(dst, mask_embd.data(), (size_t) n_embd * sizeof(float));
                    }
                } else {
                    std::memcpy(dst, mask_embd.data(), (size_t) n_embd * sizeof(float));
                }
            }

            // Build non-causal draft batch on ctx_tgt at positions [pos0 .. pos0 + width - 1]
            // Pass M-RoPE text layout [p, p, p, 0] (1D RoPE models read mrope_pos[0] = p cleanly)
            llama_batch_ext_clear(bext);
            for (int32_t j = 0; j < width; ++j) {
                const float * row_ptr = batch_embd.data() + (size_t) j * (size_t) n_embd;
                const llama_embd e { row_ptr, 1, (size_t) n_embd };
                const int32_t idx = llama_batch_ext_add_embd(bext, seq_id, e);
                const llama_pos p = pos0 + j;
                const llama_pos mrope_pos[4] = { p, p, p, 0 };
                llama_batch_ext_set_pos(bext, idx, mrope_pos);
                llama_batch_ext_set_output_logits(bext, idx, true);
            }

            const bool prev_causal = llama_get_causal_attn(ctx_tgt);
            llama_set_lora_enabled(ctx_tgt, true);
            llama_set_causal_attn(ctx_tgt, false);
            llama_set_samplers_suspended(ctx_tgt, true);

            const int rc = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, bext);

            // Extract draft proposals from rows 1 .. width - 1 (excluding mask_id)
            llama_tokens proposed;
            if (rc == 0) {
                proposed.reserve(max_draft);
                for (int32_t j = 1; j < width; ++j) {
                    const float * row_logits = llama_get_logits_ith(ctx_tgt, j);
                    if (!row_logits) {
                        break;
                    }
                    llama_token best_tok = 0;
                    float best_val = -1e30f;
                    for (int32_t t = 0; t < n_vocab; ++t) {
                        if (t == mask_id) {
                            continue;
                        }
                        if (row_logits[t] > best_val) {
                            best_val = row_logits[t];
                            best_tok = t;
                        }
                    }
                    proposed.push_back(best_tok);
                }
            }

            // Roll back KV + Gated DeltaNet recurrent state cleanly to pos0 - 1
            const bool rm_ok = llama_memory_seq_rm(mem, seq_id, pos0, -1);

            // Restore target context to frozen causal base model
            llama_set_samplers_suspended(ctx_tgt, false);
            llama_set_causal_attn(ctx_tgt, prev_causal);
            llama_set_lora_enabled(ctx_tgt, false);

            if (rc != 0 || !rm_ok || proposed.empty()) {
                SPC_WRN("draft-solospec: seq=%d draft failed (rc=%d rm_ok=%d), falling back to plain decode\n",
                        (int) seq_id, rc, (int) rm_ok);
                st.last_width = 0;
                st.carry_len  = 0;
                continue;
            }

            *cur.result = std::move(proposed);
            st.last_width = width;
            st.carry_len  = 0;
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (seq_id < 0 || (size_t) seq_id >= seqs.size()) {
            return;
        }
        auto & st = seqs[seq_id];
        st.carry_len = 0;
        if (is_other || st.last_width <= 2) {
            st.last_width = 0;
            return;
        }
        // Carry top-8 verifier tail distributions from unverified slots [count .. width - 2]
        // into the next SoloSpec draft block (matching NVlabs/SoloSpec rollout.py)
        const int32_t count     = 1 + (int32_t) n_accepted;
        const int32_t carry_len = st.last_width - count - 1;
        if (carry_len <= 0) {
            st.last_width = 0;
            return;
        }
        st.carry_ids.resize(carry_len);
        st.carry_w.resize(carry_len);

        int32_t valid = 0;
        for (int32_t c = 0; c < carry_len; ++c) {
            const float * logits = llama_get_logits_ith(ctx_tgt, count + c);
            if (!logits) {
                break;
            }
            // Select top-8 logits (excluding mask_id)
            std::array<float,       CARRY_TOPK> top_v;
            std::array<llama_token, CARRY_TOPK> top_i;
            top_v.fill(-1e30f);
            top_i.fill(-1);
            float min_v = -1e30f;
            int   min_p = 0;

            for (int32_t t = 0; t < n_vocab; ++t) {
                if (t == mask_id) {
                    continue;
                }
                const float v = logits[t];
                if (v > min_v) {
                    top_v[min_p] = v;
                    top_i[min_p] = t;
                    min_v = top_v[0];
                    min_p = 0;
                    for (int k = 1; k < CARRY_TOPK; ++k) {
                        if (top_v[k] < min_v) {
                            min_v = top_v[k];
                            min_p = k;
                        }
                    }
                }
            }
            float max_v = top_v[0];
            for (int k = 1; k < CARRY_TOPK; ++k) {
                max_v = std::max(max_v, top_v[k]);
            }
            float sum_e = 0.0f;
            for (int k = 0; k < CARRY_TOPK; ++k) {
                if (top_i[k] >= 0) {
                    top_v[k] = std::exp(top_v[k] - max_v);
                    sum_e += top_v[k];
                } else {
                    top_v[k] = 0.0f;
                }
            }
            const float inv = sum_e > 0.0f ? (1.0f / sum_e) : 0.0f;
            for (int k = 0; k < CARRY_TOPK; ++k) {
                st.carry_ids[c][k] = top_i[k];
                st.carry_w[c][k]   = top_v[k] * inv;
            }
            valid++;
        }
        st.carry_len  = valid;
        st.last_width = 0;
    }
};

// CurveK (Alibaba-VELLDEPTH/CurveK): training-free EWMA throughput-curve dynamic draft-length controller.
// Maximizes R(k) = (1 + mean_{i in W} min(k, Z_i)) / (1 + k * c_r) across active requests W,
// with +1 right-censoring correction when d_i >= k_step < k_max and periodic probing when k* == 0.
struct common_curvek_controller {
    bool    enabled = false;
    float   c_r     = 0.08f;
    float   alpha   = 0.50f;
    int32_t probe   = 10;
    int32_t k_max   = 1;

    std::vector<float>   z_ewma;
    std::vector<bool>    warm;
    std::vector<int32_t> k_used;
    int32_t              disabled_streak = 0;

    void init(const common_params_speculative & params, uint32_t n_seq, int32_t n_max_eff) {
        enabled = params.curvek_enable;
        c_r     = std::max(0.0f, params.curvek_cr);
        alpha   = std::clamp(params.curvek_alpha, 0.01f, 1.0f);
        probe   = std::max<int32_t>(1, params.curvek_probe);
        k_max   = std::max<int32_t>(1, n_max_eff);
        z_ewma.assign(n_seq, 0.0f);
        warm.assign(n_seq, false);
        k_used.assign(n_seq, 0);
        disabled_streak = 0;
    }

    void reset_seq(llama_seq_id seq_id) {
        if (seq_id >= 0 && (size_t) seq_id < warm.size()) {
            warm[seq_id]   = false;
            z_ewma[seq_id] = 0.0f;
            k_used[seq_id] = 0;
        }
    }

    int32_t next_k(const std::vector<llama_seq_id> & active_seqs, int32_t limit_k) {
        const int32_t K = std::max<int32_t>(1, std::min(k_max, limit_k > 0 ? limit_k : k_max));
        int32_t n_warm = 0;
        for (llama_seq_id s : active_seqs) {
            if (s >= 0 && (size_t) s < warm.size() && warm[s]) {
                n_warm++;
            }
        }
        if (n_warm == 0) {
            disabled_streak = 0;
            return K;
        }
        // Single-stream guard (SER7 Item C): when only 1 slot is actively decoding (even under -np 2+),
        // target verify is memory-bandwidth-bound across k=1..K and block-parallel drafters (DFlash2/D-MTP)
        // pay one forward pass regardless of k. Auto-bypass CurveK (keep full K) on single-stream decode
        // so single-stream throughput and greedy output stay identical to unthrottled drafting, while still
        // updating z_ewma so CurveK engages immediately with warm stats when 2+ slots decode concurrently.
        if (active_seqs.size() <= 1) {
            disabled_streak = 0;
            return K;
        }
        int32_t best_k = 0;
        float   best_r = 1.0f; // R(0) = 1.0
        for (int32_t k = 1; k <= K; ++k) {
            float sum_acc = 0.0f;
            for (llama_seq_id s : active_seqs) {
                if (s >= 0 && (size_t) s < warm.size() && warm[s]) {
                    sum_acc += std::min((float) k, z_ewma[s]);
                }
            }
            const float mean_acc = sum_acc / (float) n_warm;
            const float r = (1.0f + mean_acc) / (1.0f + (float) k * c_r);
            if (r > best_r) {
                best_r = r;
                best_k = k;
            }
        }
        if (best_k == 0) {
            disabled_streak++;
            if (disabled_streak >= probe) {
                disabled_streak = 0;
                return 1;
            }
            return 0;
        }
        disabled_streak = 0;
        return best_k;
    }

    void update(llama_seq_id seq_id, uint16_t n_accepted) {
        if (!enabled || seq_id < 0 || (size_t) seq_id >= warm.size()) {
            return;
        }
        const int32_t k_step = k_used[seq_id];
        if (k_step <= 0) {
            return;
        }
        // +1 right-censoring correction when all drafted tokens were accepted and k_step < k_max
        const float v = (k_step < k_max && (int32_t) n_accepted >= k_step)
            ? (float) (k_step + 1)
            : (float) n_accepted;
        if (!warm[seq_id]) {
            z_ewma[seq_id] = v;
            warm[seq_id]   = true;
        } else {
            z_ewma[seq_id] = alpha * v + (1.0f - alpha) * z_ewma[seq_id];
        }
        k_used[seq_id] = 0;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;

    common_curvek_controller curvek;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:          return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE: return "draft-mtp-adaptive";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DMTP:     return "draft-dmtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2:    return "draft-dfly2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC: return "draft-solospec";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t type_id = gguf_find_key(gguf_ctx.get(), "general.type");
    if (type_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), type_id) == GGUF_TYPE_STRING &&
            std::string(gguf_get_val_str(gguf_ctx.get(), type_id)) == "adapter") {
        const int64_t at_id = gguf_find_key(gguf_ctx.get(), "adapter.type");
        if (at_id >= 0 && gguf_get_kv_type(gguf_ctx.get(), at_id) == GGUF_TYPE_STRING &&
                std::string(gguf_get_val_str(gguf_ctx.get(), at_id)) == "lora") {
            const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC;
            SPC_INF("auto-detected speculative type '%s' from LoRA adapter GGUF metadata\n", common_speculative_type_to_str(type).c_str());
            return { type };
        }
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // D-MTP needs the target's native MTP weights loaded, so detect it before target load
    const int64_t mtp_key = gguf_find_key(gguf_ctx.get(), "dflash.mtp_prefix");
    if ((mtp_key >= 0 && gguf_get_kv_type(gguf_ctx.get(), mtp_key) == GGUF_TYPE_BOOL && gguf_get_val_bool(gguf_ctx.get(), mtp_key))
            || gguf_find_tensor(gguf_ctx.get(), "mtp_prefix_norm.weight") >= 0) {
        const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DMTP;
        SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());
        return { type };
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

static bool arifi_spec_suffix_config(const common_params_speculative * spec, int32_t & match_n, int32_t & cap_max, bool & has_neural) {
    match_n = 6;
    cap_max = 48;
    has_neural = false;
    if (spec == nullptr || spec->has_synth()) {
        return false;
    }
    bool has_ngram = false;
    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DMTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC:
                has_neural = true;
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                has_ngram = true;
                break;
            default:
                break;
        }
    }
    // Giant MoEs (>= 150B params, e.g. Hy4-220B, GLM-5.3-460B, DeepSeek-V4.1-763B) pay steep
    // per-token expert bandwidth/NVMe costs on mispredicted drafts (match=8/cap=10 dropped Hy4 32K
    // from 10.92 -> 9.16 and 64K from 10.35 -> 8.00 via false boilerplate triggers). Require a
    // strict 16-token verbatim match and cap at 6 tokens so real code-edit/RAG copies still hit
    // while 32K-1M haystacks & prose run 0-KV DFly2 at full speed with zero expert miss storms.
    if (spec->draft.ctx_tgt != nullptr) {
        const llama_model * mtgt = llama_get_model(spec->draft.ctx_tgt);
        if (mtgt != nullptr && llama_model_n_params(mtgt) >= 150000000000ULL) {
            match_n = 16;
            cap_max = 6;
        }
    }
    // Under dense PHOTON (--photon-open >= 0), keep speculative verify batch neq1 <= 16 (cap_max <= 15)
    // so every suffix-cascade burst stays inside photon_dense (+ photon_dense_union + Hopfield residual)
    // instead of hitting the neq1=17..31 full-dense cliff or neq1>=32 zero-residual prefill pruning!
    if (spec->draft.tgt_photon_open >= 0.0f) {
        cap_max = std::min(cap_max, 15);
    }
    if (const char * e_max = std::getenv("LLAMA_ARIFI_SPEC_SUFFIX_MAX"); e_max != nullptr && *e_max) {
        cap_max = std::clamp(std::atoi(e_max), 4, 64);
    }
    if (spec->prompt_copy_n == 0) {
        return false;
    }
    if (spec->prompt_copy_n > 0) {
        match_n = spec->prompt_copy_n;
        return true;
    }
    // prompt_copy_n < 0 (default auto): enable lossless suffix cascade ahead of neural drafters unless opted out
    const char * e_suf = std::getenv("LLAMA_ARIFI_SPEC_SUFFIX");
    const bool env_on = !(e_suf != nullptr && e_suf[0] == '0' && e_suf[1] == '\0');
    return env_on && has_neural && !has_ngram;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DMTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    int32_t suf_n = 0, suf_cap = 0;
    bool suf_neural = false;
    if (arifi_spec_suffix_config(spec, suf_n, suf_cap, suf_neural)) {
        n_max = std::max(n_max, suf_cap);
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;
    result.loop_adapter_path.clear();
    result.loop_passes       = 0;
    result.loop_cd_omega     = 0.0f;
    result.loop_think_only   = false;
    result.loop_prompt_split = false;
    result.loop_adaptive     = false;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    static const bool dft_kv_inherit = [] {
        const char * s = std::getenv("LLAMA_ARIFI_DFT_KV_INHERIT");
        return !(s && *s && std::atoi(s) == 0);
    }();
    result.cache_type_k  = (params_spec.cache_type_k_explicit || !dft_kv_inherit) ? params_spec.cache_type_k : params.cache_type_k;
    if (params_spec.cache_type_v_explicit || !dft_kv_inherit) {
        result.cache_type_v = params_spec.cache_type_v;
    } else {
        // Clamp inherited drafter V cache at >= 4-bit (IQ4_NL) so 2-bit V (-ctv iq2_nl) never degrades
        // non-SWA drafter acceptance while still cutting drafter KV RAM & bandwidth 3.5x vs F16.
        ggml_type inherited_v = params.cache_type_v;
        if (inherited_v == GGML_TYPE_IQ2_NL || inherited_v == GGML_TYPE_Q2_K ||
            inherited_v == GGML_TYPE_IQ2_XXS || inherited_v == GGML_TYPE_IQ2_XS ||
            inherited_v == GGML_TYPE_IQ2_S || inherited_v == GGML_TYPE_IQ1_S ||
            inherited_v == GGML_TYPE_IQ1_M) {
            inherited_v = GGML_TYPE_IQ4_NL;
        }
        result.cache_type_v = inherited_v;
    }
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache and FP16 KV precision tail are only for the target context
    // (DFlash/DSpark drafters perform non-causal mask writes + per-step rollbacks and don't need FP16 tail overhead)
    result.moe_cache_size = 0;
    result.kv_tail        = 0;
    result.moe_k          = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DMTP    ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }
    if (params_spec.chain) {
        // chained MTP drafting decodes up to n_max + 1 tokens in one batch
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = std::max(result.n_outputs_max, params.n_parallel * per_seq);
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = std::max(result.n_outputs_max_per_seq, per_seq);
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::any_of(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    [](common_speculative_type t) {
                                        return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
                                               t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
                                    });

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        arifi_apply_draft_kv_tier(model_dft, cparams,
                params.speculative.draft.cache_type_k_explicit,
                params.speculative.draft.cache_type_v_explicit,
                /*is_mtp=*/ false, "draft");

        // ArifiLabs v1.2.8: when target enables --qsa-photon at long context (>= 128K) and the drafter
        // has dense full-attention layer(s) (e.g. D-MTP Qwen4's layer 4), auto-enable lossless dense PHOTON
        // on ctx_dft only (target verifies every drafted token 100% losslessly; opt-out LLAMA_ARIFI_DFT_PHOTON=0).
        static const bool dft_photon_auto = []() {
            const char * e = std::getenv("LLAMA_ARIFI_DFT_PHOTON");
            return !(e && e[0] == '0' && e[1] == '\0');
        }();
        if (dft_photon_auto && cparams.qsa_photon && cparams.photon_open < 0.0f && cparams.n_ctx >= 131072u) {
            const int32_t dft_n_layer     = llama_model_n_layer(model_dft);
            const int32_t dft_n_layer_swa = llama_model_n_layer_swa(model_dft);
            if (dft_n_layer > dft_n_layer_swa) {
                cparams.photon_open = 0.15f;
                LOG_INF("%s: auto-enabling dense PHOTON (photon_open=0.15) on hybrid full-attn drafter (%d full / %d total layers, n_ctx=%u)\n",
                        __func__, dft_n_layer - dft_n_layer_swa, dft_n_layer, cparams.n_ctx);
            }
        }

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        arifi_apply_draft_kv_tier(model_tgt, cparams,
                params.speculative.draft.cache_type_k_explicit,
                params.speculative.draft.cache_type_v_explicit,
                /*is_mtp=*/ true, "mtp");

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DMTP)   |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dmtp, draft-dspark, draft-lilicorr and draft-dfly2 cannot be combined");
        }

        // arifi v1.1.4: keep params.draft.p_min intact so greedy (temp=0) requests on a probabilistic server
        // preserve their p_min cutoff; individual drafters automatically apply eff_p_min=0 only on sampled requests
        // when --spec-draft-p-min was not explicitly passed.
        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 17);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,       params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,          params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE, params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,       params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,       params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DMTP,         params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR,     params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2,        params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC,     params.draft.ctx_tgt != nullptr && !params.draft.mparams.path.empty());
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    // ArifiLabs T1-36: O(1) lossless suffix/prompt-copy cascade layered ahead of neural drafters
    // (default ON with min_match=6, cap_max=32; opt-out LLAMA_ARIFI_SPEC_SUFFIX=0 or --spec-prompt-copy 0).
    int32_t suf_match_n = 0, suf_cap_max = 0;
    bool suf_has_neural = false;
    if ((!configs.empty() || params.prompt_copy_n > 0) &&
        arifi_spec_suffix_config(&params, suf_match_n, suf_cap_max, suf_has_neural)) {
        const int32_t rs_lim = (params.draft.ctx_tgt != nullptr) ? (int32_t) llama_n_rs_seq(params.draft.ctx_tgt) : 0;
        const int32_t eff_cap = (rs_lim > 0) ? std::min(suf_cap_max, rs_lim) : suf_cap_max;
        impls.push_back(std::make_unique<common_speculative_impl_prompt_copy>(n_seq, suf_match_n, eff_cap, rs_lim, suf_has_neural));
    }

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq, /*adaptive*/ false));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq, /*adaptive*/ true));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DMTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DMTP:     type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DMTP;     break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_DFLY2:    type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2;    break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DMTP:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dmtp>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dfly2>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_SOLOSPEC: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_solospec>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    // arifi v1.1.5: --spec-draft-p-min applies to greedy requests only; sampled requests automatically use 0 (no warning needed)
    (void) uses_p_min;

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
        /* .curvek      = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    result->curvek.init(params, n_seq, n_max_effective);
    if (result->curvek.enabled) {
        // ArifiLabs v1.2.5 (SER7 -np 2 verification): CurveK models linear O(k) autoregressive draft cost.
        // Parallel single-pass block drafters (DFlash/DFlash2/D-MTP/DSpark/LiliCorr/DFly2) have O(1) draft
        // cost per step, so shrinking k under high acceptance discards free accepted tokens (-37.8% at -np 2).
        // Auto-bypass unless GGML_ARIFI_CURVEK_FORCE=1 or an autoregressive drafter is active.
        auto is_parallel_block = [](enum common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DMTP    ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLY2;
        };
        auto is_autoregressive = [](enum common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP    ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE;
        };
        const bool has_parallel = std::any_of(params.types.begin(), params.types.end(), is_parallel_block);
        const bool has_ar       = std::any_of(params.types.begin(), params.types.end(), is_autoregressive);
        const char * force_env  = std::getenv("GGML_ARIFI_CURVEK_FORCE");
        const bool force_curvek = (force_env != nullptr && std::atoi(force_env) != 0);
        if (has_parallel && !has_ar && !force_curvek) {
            result->curvek.enabled = false;
            LOG_INF("%s: CurveK auto-bypassed for O(1) parallel block drafter (set GGML_ARIFI_CURVEK_FORCE=1 to override)\n",
                    __func__);
        } else {
            LOG_INF("%s: CurveK dynamic draft-length controller enabled (c_r=%.3f, alpha=%.2f, probe=%d, k_max=%d)\n",
                    __func__, result->curvek.c_r, result->curvek.alpha, result->curvek.probe, result->curvek.k_max);
        }
    }
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_dflash_reread(llama_context * ctx_tgt, bool reread) {
    // opt-in LLAMA_DFLASH_WIN_REREAD=1: window only when the request re-reads a cached prefix; a first read stays exact
    static const bool on = [] { const char * e = getenv("LLAMA_DFLASH_WIN_REREAD"); return e != nullptr && e[0] == '1'; }();
    if (!on || g_dflash_win.ctx != ctx_tgt || g_dflash_win.k <= 0) {
        return;
    }
    llama_set_embeddings_layer_inp_rows(ctx_tgt, reread ? (uint32_t) g_dflash_win.k : 0u, (uint32_t) g_dflash_win.min_rows);
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    spec->curvek.reset_seq(seq_id);

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

void common_speculative_end(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }
    spec->curvek.reset_seq(seq_id);
}

void common_speculative_set_draft_window(common_speculative * spec, llama_seq_id seq_id, int32_t n_prompt) {
    if (spec == nullptr) {
        return;
    }
    for (auto & impl : spec->impls) {
        impl->set_draft_window(seq_id, n_prompt);
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_process_rows(common_speculative * spec, llama_seq_id seq_id, const common_batch & batch, const std::vector<int32_t> & rows) {
    bool result = true;

    if (spec == nullptr || rows.empty()) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process_rows(seq_id, batch, rows);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }

        if (spec->curvek.enabled) {
            std::vector<llama_seq_id> active_seqs;
            active_seqs.reserve(n_drafting);
            int32_t min_limit = spec->curvek.k_max;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
                if (dparams[seq_id].drafting) {
                    active_seqs.push_back(seq_id);
                    if (dparams[seq_id].n_max > 0) {
                        min_limit = std::min(min_limit, dparams[seq_id].n_max);
                    }
                }
            }
            const int32_t k_batch = spec->curvek.next_k(active_seqs, min_limit);
            if (k_batch == 0) {
                for (llama_seq_id seq_id : active_seqs) {
                    dparams[seq_id].drafting = false;
                    spec->curvek.k_used[seq_id] = 0;
                }
                return;
            }
            for (llama_seq_id seq_id : active_seqs) {
                auto & dp = dparams[seq_id];
                dp.n_max = (dp.n_max > 0) ? std::min(dp.n_max, k_batch) : k_batch;
                spec->curvek.k_used[seq_id] = k_batch;
            }
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                        if (dp.alt_result && !dp.alt_result->empty()) {
                            if (dp.alt_fork_depth >= dp.n_max) {
                                dp.alt_result->clear();
                                dp.alt_fork_depth = -1;
                                if (dp.alt_result_q) { dp.alt_result_q->clear(); }
                            } else {
                                dp.alt_result->resize(dp.n_max);
                                if (dp.alt_result_q && !dp.alt_result_q->empty()) {
                                    dp.alt_result_q->resize(dp.n_max);
                                }
                            }
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
        spec->curvek.update(seq_id, n_accepted);
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
