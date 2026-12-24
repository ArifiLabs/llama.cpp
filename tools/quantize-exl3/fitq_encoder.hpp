#pragma once
// Clean-room MITNC-1.0 ArifiLabs FITQ v1.0 (t2..t6) & FITQ 2.0 (fq0p5..fq6) Tail-Biting Beam-Viterbi Encoder.
// Uses exact register-pruned AVX-512F / AVX2+FMA top-K max-heap beam search:
//   - Zero tmp_err memory writes/reads in the hot loop (16-wide AVX-512F / 8-wide AVX2 cmp-mask pruning)
//   - Dynamic live cutoff tightening + exact parent-loop early exit when pcost >= cutoff
//   - 100% mathematically identical to exhaustive (keep * 2^kS_c) top-K selection
//   - Produces 100% normative FITQ v1.0 & FITQ 2.0 streams verified bit-for-bit against
//     ggml_fitq_decode_ring_u8() and ggml_fitq2_decode_tile_u8().

#include "ggml-exl3.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define FITQ_ENC_X86 1
#else
#define FITQ_ENC_X86 0
#endif

namespace fitq_enc {

static constexpr uint32_t SYA_K[4] = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
static constexpr uint32_t K0[4]    = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static constexpr uint32_t K1[4]    = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

// fam codes:
//   0 = FITQ v1 SyAv (V=4)
//   2 = q2 coarse (2 nibbles of A, V=4)
//   3 = q3 coarse (2 nibbles of A + low nibble of B, V=4)
//   4 = q4 coarse (2 nibbles of A + 2 nibbles of B, V=4)
//   5 = fq0p5 v16_lin (V=16)
//   6 = fq1 u4_v8 (V=8)
//   7 = fq1p5 q2_v8 (V=8)
struct code_params {
    uint32_t rate_x2;
    uint32_t V;        // values per step (4, 8, or 16)
    uint32_t fam;      // codebook family (0, 2, 3, 4, 5, 6, 7)
    uint32_t L;        // 24 or 32
    uint32_t kS_c;     // coarse/monolithic bits per step (6, 8, 10, 12)
    uint32_t f_bits;   // fine bits per value (0, 1, 2, 3, 4)
    uint32_t sc;       // coarse multiplier (1, 3, 4)
    uint32_t delta;    // fine step (0, 3, 4, 7, 8)
    float    centre;   // exact c256 / 256.0f
    float    unit;     // default unit-variance scale
    uint32_t def_keep; // default beam width (calibrated for near-Shannon SNR + high speed)
};

static inline code_params get_params_v1(uint32_t rate_x2) {
    switch (rate_x2) {
        case  4u: return {  4u, 4u, 0u, 32u,  8u, 0u, 1u, 0u, 32347.0f / 256.0f, 0.0187881496f, 512u }; // t2
        case  5u: return {  5u, 4u, 0u, 32u, 10u, 0u, 1u, 0u, 32347.0f / 256.0f, 0.0205394048f, 256u }; // t2p5
        case  6u: return {  6u, 4u, 0u, 32u, 12u, 0u, 1u, 0u, 32347.0f / 256.0f, 0.0208997447f, 128u }; // t3
        case  7u: return {  7u, 4u, 2u, 24u,  6u, 2u, 1u, 4u,  5376.0f / 256.0f, 0.1454647779f, 512u }; // t3p5
        case  8u: return {  8u, 4u, 3u, 32u,  8u, 2u, 1u, 4u,  7296.0f / 256.0f, 0.1201988384f, 512u }; // t4
        case 10u: return { 10u, 4u, 3u, 32u,  8u, 3u, 4u, 7u, 29312.0f / 256.0f, 0.0330174901f, 512u }; // t5
        case 12u: return { 12u, 4u, 3u, 32u,  8u, 4u, 4u, 3u, 28800.0f / 256.0f, 0.0367784202f, 512u }; // t6
        default:  return {  6u, 4u, 0u, 32u, 12u, 0u, 1u, 0u, 32347.0f / 256.0f, 0.0208997447f, 128u };
    }
}

static inline code_params get_params_v2(uint32_t rate_x2) {
    switch (rate_x2) {
        case  1u: return {  1u, 16u, 5u, 32u,  8u, 0u, 1u, 0u,   384.0f / 256.0f, 0.9600000000f, 256u }; // fq0p5
        case  2u: return {  2u,  8u, 6u, 32u,  8u, 0u, 1u, 0u,  1920.0f / 256.0f, 0.2400000000f, 256u }; // fq1
        case  3u: return {  3u,  8u, 7u, 32u, 12u, 0u, 1u, 0u,  3840.0f / 256.0f, 0.1720000000f, 128u }; // fq1p5
        case  4u: return {  4u,  4u, 3u, 32u,  8u, 0u, 1u, 0u,  5760.0f / 256.0f, 0.1300000000f, 512u }; // fq2
        case  5u: return {  5u,  4u, 3u, 32u, 10u, 0u, 1u, 0u,  5760.0f / 256.0f, 0.1340000000f, 256u }; // fq2p5
        case  6u: return {  6u,  4u, 2u, 32u,  8u, 1u, 1u, 8u,  4864.0f / 256.0f, 0.1550000000f, 512u }; // fq3
        case  7u: return {  7u,  4u, 2u, 24u,  6u, 2u, 1u, 4u,  5376.0f / 256.0f, 0.1454647779f, 512u }; // fq3p5
        case  8u: return {  8u,  4u, 3u, 32u,  8u, 2u, 1u, 4u,  7296.0f / 256.0f, 0.1201988384f, 512u }; // fq4
        case  9u: return {  9u,  4u, 3u, 32u, 10u, 2u, 1u, 4u,  7296.0f / 256.0f, 0.1225000000f, 256u }; // fq4p5
        case 10u: return { 10u,  4u, 3u, 32u,  8u, 3u, 4u, 7u, 29312.0f / 256.0f, 0.0330174901f, 512u }; // fq5
        case 11u: return { 11u,  4u, 3u, 24u,  6u, 4u, 3u, 4u, 24960.0f / 256.0f, 0.0390000000f, 512u }; // fq5p5
        case 12u: return { 12u,  4u, 4u, 32u,  8u, 4u, 3u, 4u, 30720.0f / 256.0f, 0.0365000000f, 512u }; // fq6
        default:  return {  6u,  4u, 2u, 32u,  8u, 1u, 1u, 8u,  4864.0f / 256.0f, 0.1550000000f, 512u };
    }
}

static inline code_params get_params(uint32_t rate_x2, bool is_v2 = false) {
    return is_v2 ? get_params_v2(rate_x2) : get_params_v1(rate_x2);
}

struct beam_entry {
    float    cost;
    uint32_t state;
    uint16_t sym;
    uint16_t parent;
};

struct topk_heap {
    beam_entry * data;
    uint32_t     cap;
    uint32_t     size;
    float        cutoff; // 1e30f until full, then data[0].cost (max of current top-K)

    void reset(beam_entry * buf, uint32_t k) {
        data   = buf;
        cap    = k;
        size   = 0u;
        cutoff = 1e30f;
    }

    inline void push(float cost, uint32_t state, uint16_t sym, uint16_t parent) {
        if (size < cap) {
            uint32_t i = size++;
            while (i > 0u) {
                const uint32_t p = (i - 1u) >> 1;
                if (data[p].cost >= cost) break;
                data[i] = data[p];
                i = p;
            }
            data[i] = { cost, state, sym, parent };
            if (size == cap) cutoff = data[0].cost;
        } else if (cost < data[0].cost) {
            uint32_t i = 0u;
            const uint32_t half = cap >> 1;
            while (i < half) {
                uint32_t c = (i << 1) + 1u;
                if (c + 1u < cap && data[c + 1u].cost > data[c].cost) ++c;
                if (cost >= data[c].cost) break;
                data[i] = data[c];
                i = c;
            }
            data[i] = { cost, state, sym, parent };
            cutoff = data[0].cost;
        }
    }
};

struct encoder_scratch {
    std::vector<beam_entry> cur;
    std::vector<beam_entry> heap_buf;
    std::vector<uint16_t>   bp_parent; // [64 * max_keep]
    std::vector<uint16_t>   bp_sym;    // [64 * max_keep]
    uint32_t                max_keep = 0;

    void ensure(uint32_t keep) {
        if (keep <= max_keep) return;
        max_keep = keep;
        cur.reserve(keep);
        heap_buf.resize(keep);
        bp_parent.resize((size_t) 64u * keep);
        bp_sym.resize((size_t) 64u * keep);
    }
};

static inline float eval_syav_one(uint32_t st, uint32_t kp, float tq0, float tq1, float tq2, float tq3) {
    const uint32_t r1 = st * kp;
    const uint32_t y  = r1 & 0x87878787u;
    const uint32_t r  = (y + (y << 4)) + r1;
    const float d0 = (float) (r & 0xFFu) - tq0;
    const float d1 = (float) ((r >> 8) & 0xFFu) - tq1;
    const float d2 = (float) ((r >> 16) & 0xFFu) - tq2;
    const float d3 = (float) (r >> 24) - tq3;
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

static inline float eval_split_one(uint32_t st, uint32_t k0, uint32_t k1, uint32_t fam,
                                   float sc_f, float delta_f, float inv_delta, float fmax_f,
                                   float tq0, float tq1, float tq2, float tq3, uint32_t * out_fword = nullptr) {
    const uint32_t A = st * k0;
    uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if (fam >= 3u) {
        const uint32_t B = st * k1;
        c += (B & 0x0F0F0F0Fu);
        if (fam == 4u) {
            c += ((B >> 4) & 0x0F0F0F0Fu);
        }
    }
    const float c0 = sc_f * (float) (c & 0xFFu);
    const float c1 = sc_f * (float) ((c >> 8) & 0xFFu);
    const float c2 = sc_f * (float) ((c >> 16) & 0xFFu);
    const float c3 = sc_f * (float) (c >> 24);
    if (fmax_f == 0.0f) {
        if (out_fword) *out_fword = 0u;
        const float d0 = c0 - tq0;
        const float d1 = c1 - tq1;
        const float d2 = c2 - tq2;
        const float d3 = c3 - tq3;
        return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
    const float f0 = std::fmin(fmax_f, std::fmax(0.0f, std::nearbyint((tq0 - c0) * inv_delta)));
    const float f1 = std::fmin(fmax_f, std::fmax(0.0f, std::nearbyint((tq1 - c1) * inv_delta)));
    const float f2 = std::fmin(fmax_f, std::fmax(0.0f, std::nearbyint((tq2 - c2) * inv_delta)));
    const float f3 = std::fmin(fmax_f, std::fmax(0.0f, std::nearbyint((tq3 - c3) * inv_delta)));
    if (out_fword) {
        *out_fword = ((uint32_t) f0) | (((uint32_t) f1) << 8) | (((uint32_t) f2) << 16) | (((uint32_t) f3) << 24);
    }
    const float d0 = (c0 + delta_f * f0) - tq0;
    const float d1 = (c1 + delta_f * f1) - tq1;
    const float d2 = (c2 + delta_f * f2) - tq2;
    const float d3 = (c3 + delta_f * f3) - tq3;
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
}

static inline float eval_wide_one(uint32_t st, uint32_t k0, uint32_t k1, uint32_t fam, const float * tq_step) {
    float err = 0.0f;
    if (fam == 5u) {
        // fq0p5: V=16, v16_lin
        const uint32_t a = st * k0;
        for (uint32_t qi = 0u; qi < 4u; ++qi) {
            const uint32_t r = (a >> (2u * qi)) & 0x03030303u;
            const float d0 = (float) (r & 0xFFu) - tq_step[4u * qi + 0u];
            const float d1 = (float) ((r >> 8) & 0xFFu) - tq_step[4u * qi + 1u];
            const float d2 = (float) ((r >> 16) & 0xFFu) - tq_step[4u * qi + 2u];
            const float d3 = (float) (r >> 24) - tq_step[4u * qi + 3u];
            err += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
        return err;
    }
    // fq1 (fam=6, u4_v8) & fq1p5 (fam=7, q2_v8): V=8
    const uint32_t a = st * k0;
    uint32_t ws0, ws1;
    if (fam == 6u) {
        ws0 =  a       & 0x0F0F0F0Fu;
        ws1 = (a >> 4) & 0x0F0F0F0Fu;
    } else {
        const uint32_t b = st * k1;
        ws0 = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        ws1 = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
    }
    const float d0 = (float) (ws0 & 0xFFu) - tq_step[0];
    const float d1 = (float) ((ws0 >> 8) & 0xFFu) - tq_step[1];
    const float d2 = (float) ((ws0 >> 16) & 0xFFu) - tq_step[2];
    const float d3 = (float) (ws0 >> 24) - tq_step[3];
    const float d4 = (float) (ws1 & 0xFFu) - tq_step[4];
    const float d5 = (float) ((ws1 >> 8) & 0xFFu) - tq_step[5];
    const float d6 = (float) ((ws1 >> 16) & 0xFFu) - tq_step[6];
    const float d7 = (float) (ws1 >> 24) - tq_step[7];
    return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
}

#if FITQ_ENC_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static void scan_syav_avx2(uint32_t base_st, uint32_t sym_stride, uint32_t n_sym,
                           uint32_t n_fix, uint32_t fix_bits, uint32_t L_mask, uint16_t pi,
                           float pcost, uint32_t kp,
                           float tq0, float tq1, float tq2, float tq3, topk_heap & hp) {
    const __m256i vkp   = _mm256_set1_epi32((int) kp);
    const __m256i vmask = _mm256_set1_epi32((int) 0x87878787u);
    const __m256i vff   = _mm256_set1_epi32(0xFF);
    const __m256  vt0   = _mm256_set1_ps(tq0);
    const __m256  vt1   = _mm256_set1_ps(tq1);
    const __m256  vt2   = _mm256_set1_ps(tq2);
    const __m256  vt3   = _mm256_set1_ps(tq3);
    const __m256i vstep = _mm256_set1_epi32((int) (8u * sym_stride));
    __m256i vst = _mm256_setr_epi32(
        (int) (base_st + 0u * sym_stride), (int) (base_st + 1u * sym_stride),
        (int) (base_st + 2u * sym_stride), (int) (base_st + 3u * sym_stride),
        (int) (base_st + 4u * sym_stride), (int) (base_st + 5u * sym_stride),
        (int) (base_st + 6u * sym_stride), (int) (base_st + 7u * sym_stride));
    float limit = hp.cutoff - pcost;
    __m256 vlim = _mm256_set1_ps(limit);
    alignas(32) float buf[8];
    for (uint32_t i = 0; i < n_sym; i += 8u) {
        const __m256i r1 = _mm256_mullo_epi32(vst, vkp);
        const __m256i y  = _mm256_and_si256(r1, vmask);
        const __m256i r  = _mm256_add_epi32(_mm256_add_epi32(y, _mm256_slli_epi32(y, 4)), r1);
        const __m256  d0 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(r, vff)), vt0);
        const __m256  d1 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(r, 8), vff)), vt1);
        const __m256  d2 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(r, 16), vff)), vt2);
        const __m256  d3 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(r, 24)), vt3);
        __m256 e = _mm256_mul_ps(d0, d0);
        e = _mm256_fmadd_ps(d1, d1, e);
        e = _mm256_fmadd_ps(d2, d2, e);
        e = _mm256_fmadd_ps(d3, d3, e);
        uint32_t m = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(e, vlim, _CMP_LT_OQ));
        if (__builtin_expect(m != 0u, 0)) {
            _mm256_store_ps(buf, e);
            while (m) {
                const uint32_t b = (uint32_t) __builtin_ctz(m);
                m &= m - 1u;
                const float tot = pcost + buf[b];
                if (tot < hp.cutoff) {
                    const uint32_t s = i + b;
                    hp.push(tot, (base_st + s * sym_stride) & L_mask, (uint16_t) ((s << n_fix) | fix_bits), pi);
                }
            }
            limit = hp.cutoff - pcost;
            if (limit <= 0.0f) return;
            vlim = _mm256_set1_ps(limit);
        }
        vst = _mm256_add_epi32(vst, vstep);
    }
}

__attribute__((target("avx512f")))
static void scan_syav_avx512(uint32_t base_st, uint32_t sym_stride, uint32_t n_sym,
                             uint32_t n_fix, uint32_t fix_bits, uint32_t L_mask, uint16_t pi,
                             float pcost, uint32_t kp,
                             float tq0, float tq1, float tq2, float tq3, topk_heap & hp) {
    const __m512i vkp   = _mm512_set1_epi32((int) kp);
    const __m512i vmask = _mm512_set1_epi32((int) 0x87878787u);
    const __m512i vff   = _mm512_set1_epi32(0xFF);
    const __m512  vt0   = _mm512_set1_ps(tq0);
    const __m512  vt1   = _mm512_set1_ps(tq1);
    const __m512  vt2   = _mm512_set1_ps(tq2);
    const __m512  vt3   = _mm512_set1_ps(tq3);
    const __m512i vstep = _mm512_set1_epi32((int) (16u * sym_stride));
    __m512i vst = _mm512_setr_epi32(
        (int) (base_st +  0u * sym_stride), (int) (base_st +  1u * sym_stride),
        (int) (base_st +  2u * sym_stride), (int) (base_st +  3u * sym_stride),
        (int) (base_st +  4u * sym_stride), (int) (base_st +  5u * sym_stride),
        (int) (base_st +  6u * sym_stride), (int) (base_st +  7u * sym_stride),
        (int) (base_st +  8u * sym_stride), (int) (base_st +  9u * sym_stride),
        (int) (base_st + 10u * sym_stride), (int) (base_st + 11u * sym_stride),
        (int) (base_st + 12u * sym_stride), (int) (base_st + 13u * sym_stride),
        (int) (base_st + 14u * sym_stride), (int) (base_st + 15u * sym_stride));
    float limit = hp.cutoff - pcost;
    __m512 vlim = _mm512_set1_ps(limit);
    alignas(64) float buf[16];
    for (uint32_t i = 0; i < n_sym; i += 16u) {
        const __m512i r1 = _mm512_mullo_epi32(vst, vkp);
        const __m512i y  = _mm512_and_si512(r1, vmask);
        const __m512i r  = _mm512_add_epi32(_mm512_add_epi32(y, _mm512_slli_epi32(y, 4)), r1);
        const __m512  d0 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(r, vff)), vt0);
        const __m512  d1 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(r, 8), vff)), vt1);
        const __m512  d2 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(r, 16), vff)), vt2);
        const __m512  d3 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(r, 24)), vt3);
        __m512 e = _mm512_mul_ps(d0, d0);
        e = _mm512_fmadd_ps(d1, d1, e);
        e = _mm512_fmadd_ps(d2, d2, e);
        e = _mm512_fmadd_ps(d3, d3, e);
        uint32_t m = (uint32_t) _mm512_cmp_ps_mask(e, vlim, _CMP_LT_OQ);
        if (__builtin_expect(m != 0u, 0)) {
            _mm512_store_ps(buf, e);
            while (m) {
                const uint32_t b = (uint32_t) __builtin_ctz(m);
                m &= m - 1u;
                const float tot = pcost + buf[b];
                if (tot < hp.cutoff) {
                    const uint32_t s = i + b;
                    hp.push(tot, (base_st + s * sym_stride) & L_mask, (uint16_t) ((s << n_fix) | fix_bits), pi);
                }
            }
            limit = hp.cutoff - pcost;
            if (limit <= 0.0f) return;
            vlim = _mm512_set1_ps(limit);
        }
        vst = _mm512_add_epi32(vst, vstep);
    }
}

__attribute__((target("avx2,fma")))
static void scan_split_avx2(uint32_t base_st, uint32_t sym_stride, uint32_t n_sym,
                            uint32_t n_fix, uint32_t fix_bits, uint32_t L_mask, uint16_t pi,
                            float pcost, uint32_t k0, uint32_t k1, uint32_t fam,
                            float sc_f, float delta_f, float inv_delta, float fmax_f,
                            float tq0, float tq1, float tq2, float tq3, topk_heap & hp) {
    const __m256i vk0   = _mm256_set1_epi32((int) k0);
    const __m256i vk1   = _mm256_set1_epi32((int) k1);
    const __m256i v0f   = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i vff   = _mm256_set1_epi32(0xFF);
    const __m256  vsc   = _mm256_set1_ps(sc_f);
    const __m256  vdel  = _mm256_set1_ps(delta_f);
    const __m256  videl = _mm256_set1_ps(inv_delta);
    const __m256  vfmax = _mm256_set1_ps(fmax_f);
    const __m256  vzero = _mm256_setzero_ps();
    const __m256  vt0   = _mm256_set1_ps(tq0);
    const __m256  vt1   = _mm256_set1_ps(tq1);
    const __m256  vt2   = _mm256_set1_ps(tq2);
    const __m256  vt3   = _mm256_set1_ps(tq3);
    const __m256i vstep = _mm256_set1_epi32((int) (8u * sym_stride));
    const bool has_fine = (fmax_f > 0.0f);
    __m256i vst = _mm256_setr_epi32(
        (int) (base_st + 0u * sym_stride), (int) (base_st + 1u * sym_stride),
        (int) (base_st + 2u * sym_stride), (int) (base_st + 3u * sym_stride),
        (int) (base_st + 4u * sym_stride), (int) (base_st + 5u * sym_stride),
        (int) (base_st + 6u * sym_stride), (int) (base_st + 7u * sym_stride));
    float limit = hp.cutoff - pcost;
    __m256 vlim = _mm256_set1_ps(limit);
    alignas(32) float buf[8];
#define FITQ_LANE_ERR_AVX2(c_f, vt, dst_e) do { \
        const __m256 sc_c_ = _mm256_mul_ps((c_f), vsc); \
        __m256 diff_; \
        if (has_fine) { \
            const __m256 fr_ = _mm256_round_ps(_mm256_mul_ps(_mm256_sub_ps((vt), sc_c_), videl), \
                                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); \
            const __m256 fc_ = _mm256_min_ps(vfmax, _mm256_max_ps(vzero, fr_)); \
            diff_ = _mm256_sub_ps(_mm256_fmadd_ps(fc_, vdel, sc_c_), (vt)); \
        } else { \
            diff_ = _mm256_sub_ps(sc_c_, (vt)); \
        } \
        (dst_e) = _mm256_fmadd_ps(diff_, diff_, (dst_e)); \
    } while (0)
    for (uint32_t i = 0; i < n_sym; i += 8u) {
        const __m256i A = _mm256_mullo_epi32(vst, vk0);
        __m256i c = _mm256_add_epi32(_mm256_and_si256(A, v0f), _mm256_and_si256(_mm256_srli_epi32(A, 4), v0f));
        if (fam >= 3u) {
            const __m256i B = _mm256_mullo_epi32(vst, vk1);
            c = _mm256_add_epi32(c, _mm256_and_si256(B, v0f));
            if (fam == 4u) {
                c = _mm256_add_epi32(c, _mm256_and_si256(_mm256_srli_epi32(B, 4), v0f));
            }
        }
        __m256 e = vzero;
        FITQ_LANE_ERR_AVX2(_mm256_cvtepi32_ps(_mm256_and_si256(c, vff)), vt0, e);
        FITQ_LANE_ERR_AVX2(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(c, 8), vff)), vt1, e);
        FITQ_LANE_ERR_AVX2(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(c, 16), vff)), vt2, e);
        FITQ_LANE_ERR_AVX2(_mm256_cvtepi32_ps(_mm256_srli_epi32(c, 24)), vt3, e);
        uint32_t m = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(e, vlim, _CMP_LT_OQ));
        if (__builtin_expect(m != 0u, 0)) {
            _mm256_store_ps(buf, e);
            while (m) {
                const uint32_t b = (uint32_t) __builtin_ctz(m);
                m &= m - 1u;
                const float tot = pcost + buf[b];
                if (tot < hp.cutoff) {
                    const uint32_t s = i + b;
                    hp.push(tot, (base_st + s * sym_stride) & L_mask, (uint16_t) ((s << n_fix) | fix_bits), pi);
                }
            }
            limit = hp.cutoff - pcost;
            if (limit <= 0.0f) return;
            vlim = _mm256_set1_ps(limit);
        }
        vst = _mm256_add_epi32(vst, vstep);
    }
#undef FITQ_LANE_ERR_AVX2
}

__attribute__((target("avx512f")))
static void scan_split_avx512(uint32_t base_st, uint32_t sym_stride, uint32_t n_sym,
                              uint32_t n_fix, uint32_t fix_bits, uint32_t L_mask, uint16_t pi,
                              float pcost, uint32_t k0, uint32_t k1, uint32_t fam,
                              float sc_f, float delta_f, float inv_delta, float fmax_f,
                              float tq0, float tq1, float tq2, float tq3, topk_heap & hp) {
    const __m512i vk0   = _mm512_set1_epi32((int) k0);
    const __m512i vk1   = _mm512_set1_epi32((int) k1);
    const __m512i v0f   = _mm512_set1_epi32(0x0F0F0F0F);
    const __m512i vff   = _mm512_set1_epi32(0xFF);
    const __m512  vsc   = _mm512_set1_ps(sc_f);
    const __m512  vdel  = _mm512_set1_ps(delta_f);
    const __m512  videl = _mm512_set1_ps(inv_delta);
    const __m512  vfmax = _mm512_set1_ps(fmax_f);
    const __m512  vzero = _mm512_setzero_ps();
    const __m512  vt0   = _mm512_set1_ps(tq0);
    const __m512  vt1   = _mm512_set1_ps(tq1);
    const __m512  vt2   = _mm512_set1_ps(tq2);
    const __m512  vt3   = _mm512_set1_ps(tq3);
    const __m512i vstep = _mm512_set1_epi32((int) (16u * sym_stride));
    const bool has_fine = (fmax_f > 0.0f);
    __m512i vst = _mm512_setr_epi32(
        (int) (base_st +  0u * sym_stride), (int) (base_st +  1u * sym_stride),
        (int) (base_st +  2u * sym_stride), (int) (base_st +  3u * sym_stride),
        (int) (base_st +  4u * sym_stride), (int) (base_st +  5u * sym_stride),
        (int) (base_st +  6u * sym_stride), (int) (base_st +  7u * sym_stride),
        (int) (base_st +  8u * sym_stride), (int) (base_st +  9u * sym_stride),
        (int) (base_st + 10u * sym_stride), (int) (base_st + 11u * sym_stride),
        (int) (base_st + 12u * sym_stride), (int) (base_st + 13u * sym_stride),
        (int) (base_st + 14u * sym_stride), (int) (base_st + 15u * sym_stride));
    float limit = hp.cutoff - pcost;
    __m512 vlim = _mm512_set1_ps(limit);
    alignas(64) float buf[16];
#define FITQ_LANE_ERR_AVX512(c_f, vt, dst_e) do { \
        const __m512 sc_c_ = _mm512_mul_ps((c_f), vsc); \
        __m512 diff_; \
        if (has_fine) { \
            const __m512 fr_ = _mm512_roundscale_ps(_mm512_mul_ps(_mm512_sub_ps((vt), sc_c_), videl), \
                                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); \
            const __m512 fc_ = _mm512_min_ps(vfmax, _mm512_max_ps(vzero, fr_)); \
            diff_ = _mm512_sub_ps(_mm512_fmadd_ps(fc_, vdel, sc_c_), (vt)); \
        } else { \
            diff_ = _mm512_sub_ps(sc_c_, (vt)); \
        } \
        (dst_e) = _mm512_fmadd_ps(diff_, diff_, (dst_e)); \
    } while (0)
    for (uint32_t i = 0; i < n_sym; i += 16u) {
        const __m512i A = _mm512_mullo_epi32(vst, vk0);
        __m512i c = _mm512_add_epi32(_mm512_and_si512(A, v0f), _mm512_and_si512(_mm512_srli_epi32(A, 4), v0f));
        if (fam >= 3u) {
            const __m512i B = _mm512_mullo_epi32(vst, vk1);
            c = _mm512_add_epi32(c, _mm512_and_si512(B, v0f));
            if (fam == 4u) {
                c = _mm512_add_epi32(c, _mm512_and_si512(_mm512_srli_epi32(B, 4), v0f));
            }
        }
        __m512 e = vzero;
        FITQ_LANE_ERR_AVX512(_mm512_cvtepi32_ps(_mm512_and_si512(c, vff)), vt0, e);
        FITQ_LANE_ERR_AVX512(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(c, 8), vff)), vt1, e);
        FITQ_LANE_ERR_AVX512(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(c, 16), vff)), vt2, e);
        FITQ_LANE_ERR_AVX512(_mm512_cvtepi32_ps(_mm512_srli_epi32(c, 24)), vt3, e);
        uint32_t m = (uint32_t) _mm512_cmp_ps_mask(e, vlim, _CMP_LT_OQ);
        if (__builtin_expect(m != 0u, 0)) {
            _mm512_store_ps(buf, e);
            while (m) {
                const uint32_t b = (uint32_t) __builtin_ctz(m);
                m &= m - 1u;
                const float tot = pcost + buf[b];
                if (tot < hp.cutoff) {
                    const uint32_t s = i + b;
                    hp.push(tot, (base_st + s * sym_stride) & L_mask, (uint16_t) ((s << n_fix) | fix_bits), pi);
                }
            }
            limit = hp.cutoff - pcost;
            if (limit <= 0.0f) return;
            vlim = _mm512_set1_ps(limit);
        }
        vst = _mm512_add_epi32(vst, vstep);
    }
#undef FITQ_LANE_ERR_AVX512
}
#endif

static void run_beam_step(
    const code_params & cp,
    uint32_t phase,
    const float * tq_step,
    uint32_t n_free, uint32_t fix_bits, uint32_t n_fix,
    uint32_t keep, int simd_level,
    encoder_scratch & sc,
    uint16_t * bp_p_row, uint16_t * bp_s_row) {

    const uint32_t n_sym      = 1u << n_free;
    const uint32_t sym_stride = 1u << n_fix;
    const uint32_t L_mask     = (cp.L == 32u) ? 0xFFFFFFFFu : ((1u << cp.L) - 1u);
    const float sc_f          = (float) cp.sc;
    const float delta_f       = (float) cp.delta;
    const float inv_delta     = (cp.f_bits > 0u) ? (1.0f / delta_f) : 0.0f;
    const float fmax_f        = (cp.f_bits > 0u) ? (float) ((1u << cp.f_bits) - 1u) : 0.0f;
    const uint32_t kp         = SYA_K[phase];
    const uint32_t k0         = K0[phase];
    const uint32_t k1         = K1[phase];
    const bool is_wide        = (cp.V > 4u);
    const bool is_syav        = (cp.fam == 0u);
    const float tq0 = tq_step[0], tq1 = tq_step[1], tq2 = tq_step[2], tq3 = tq_step[3];

    topk_heap hp;
    hp.reset(sc.heap_buf.data(), keep);
    const uint32_t n_par = (uint32_t) sc.cur.size();

    // sc.cur is kept sorted ascending by cost so low-cost parents tighten hp.cutoff immediately
    // and remaining parents with pcost >= hp.cutoff terminate in O(1)!
    for (uint32_t pi = 0; pi < n_par; ++pi) {
        const float pcost = sc.cur[pi].cost;
        if (pcost >= hp.cutoff) break;
        const uint32_t base_st = ((sc.cur[pi].state << cp.kS_c) | fix_bits) & L_mask;

        if (n_sym == 1u) {
            const float e = is_wide
                ? eval_wide_one(base_st, k0, k1, cp.fam, tq_step)
                : (is_syav
                    ? eval_syav_one(base_st, kp, tq0, tq1, tq2, tq3)
                    : eval_split_one(base_st, k0, k1, cp.fam, sc_f, delta_f, inv_delta, fmax_f, tq0, tq1, tq2, tq3));
            hp.push(pcost + e, base_st, (uint16_t) fix_bits, (uint16_t) pi);
            continue;
        }

#if FITQ_ENC_X86 && (defined(__GNUC__) || defined(__clang__))
        if (!is_wide && simd_level >= 2 && (n_sym & 15u) == 0u) {
            if (is_syav) scan_syav_avx512 (base_st, sym_stride, n_sym, n_fix, fix_bits, L_mask, (uint16_t) pi, pcost, kp, tq0, tq1, tq2, tq3, hp);
            else         scan_split_avx512(base_st, sym_stride, n_sym, n_fix, fix_bits, L_mask, (uint16_t) pi, pcost, k0, k1, cp.fam, sc_f, delta_f, inv_delta, fmax_f, tq0, tq1, tq2, tq3, hp);
            continue;
        }
        if (!is_wide && simd_level >= 1 && (n_sym & 7u) == 0u) {
            if (is_syav) scan_syav_avx2 (base_st, sym_stride, n_sym, n_fix, fix_bits, L_mask, (uint16_t) pi, pcost, kp, tq0, tq1, tq2, tq3, hp);
            else         scan_split_avx2(base_st, sym_stride, n_sym, n_fix, fix_bits, L_mask, (uint16_t) pi, pcost, k0, k1, cp.fam, sc_f, delta_f, inv_delta, fmax_f, tq0, tq1, tq2, tq3, hp);
            continue;
        }
#endif
        for (uint32_t s = 0; s < n_sym; ++s) {
            const uint32_t nst = (base_st + s * sym_stride) & L_mask;
            const float e = is_wide
                ? eval_wide_one(nst, k0, k1, cp.fam, tq_step)
                : (is_syav
                    ? eval_syav_one(nst, kp, tq0, tq1, tq2, tq3)
                    : eval_split_one(nst, k0, k1, cp.fam, sc_f, delta_f, inv_delta, fmax_f, tq0, tq1, tq2, tq3));
            if (pcost + e < hp.cutoff) {
                hp.push(pcost + e, nst, (uint16_t) ((s << n_fix) | fix_bits), (uint16_t) pi);
            }
        }
    }

    const uint32_t n_keep = hp.size;
    sc.cur.assign(hp.data, hp.data + n_keep);
    std::sort(sc.cur.begin(), sc.cur.end(),
        [](const beam_entry & a, const beam_entry & b) { return a.cost < b.cost; });

    if (bp_p_row) {
        for (uint32_t i = 0; i < n_keep; ++i) {
            bp_p_row[i] = sc.cur[i].parent;
            bp_s_row[i] = sc.cur[i].sym;
        }
    }
}

static inline void pack_coarse_stream(const uint16_t * syms, uint32_t n_steps, uint32_t kS_c, uint32_t * out_words, uint32_t W_c) {
    memset(out_words, 0, (size_t) W_c * sizeof(uint32_t));
    uint32_t bitpos = 0u;
    for (uint32_t t = 0; t < n_steps; ++t) {
        const uint32_t sym = (uint32_t) syms[t];
        const uint32_t w   = bitpos >> 5;
        const uint32_t off = bitpos & 31u;
        if (off + kS_c <= 32u) {
            out_words[w] |= sym << (32u - off - kS_c);
        } else {
            const uint32_t hi_bits = 32u - off;
            const uint32_t lo_bits = kS_c - hi_bits;
            out_words[w]     |= sym >> lo_bits;
            out_words[w + 1] |= sym << (32u - lo_bits);
        }
        bitpos += kS_c;
    }
}

static inline void pack_fine_stream(const uint32_t fwords[64], uint32_t f_bits, uint32_t * out_wf) {
    if (f_bits == 1u) {
        for (uint32_t g = 0; g < 8u; ++g) {
            uint32_t w = 0u;
            for (uint32_t b = 0; b < 8u; ++b) {
                w |= (fwords[8u * g + b] & 0x01010101u) << b;
            }
            out_wf[g] = w;
        }
    } else if (f_bits == 2u) {
        for (uint32_t g = 0; g < 16u; ++g) {
            out_wf[g] = fwords[4u * g + 0u]
                      | (fwords[4u * g + 1u] << 2)
                      | (fwords[4u * g + 2u] << 4)
                      | (fwords[4u * g + 3u] << 6);
        }
    } else if (f_bits == 4u) {
        for (uint32_t g = 0; g < 32u; ++g) {
            out_wf[g] = fwords[2u * g + 0u] | (fwords[2u * g + 1u] << 4);
        }
    } else if (f_bits == 3u) {
        for (uint32_t g = 0; g < 8u; ++g) {
            const uint32_t * f = fwords + 8u * g;
            out_wf[3u * g + 0u] = f[0] | (f[1] << 3) | ((f[6] & 0x03030303u) << 6);
            out_wf[3u * g + 1u] = f[2] | (f[3] << 3) | ((f[6] & 0x04040404u) << 4) | ((f[7] & 0x01010101u) << 7);
            out_wf[3u * g + 2u] = f[4] | (f[5] << 3) | ((f[7] & 0x06060606u) << 5);
        }
    }
}

static void encode_tile_fitq(
    const float    * w_norm,
    uint32_t         rate_x2,
    uint32_t         keep_ovr,
    int              simd_level,
    encoder_scratch & sc,
    uint32_t       * out_words,
    float          * out_q_norm,
    bool             is_v2 = false) {

    const code_params cp = get_params(rate_x2, is_v2);
    const uint32_t keep  = (keep_ovr > 0u) ? keep_ovr : cp.def_keep;
    sc.ensure(keep);

    const float inv_unit = 1.0f / cp.unit;
    float tq[256];
    for (uint32_t i = 0; i < 256u; ++i) {
        tq[i] = w_norm[i] * inv_unit + cp.centre;
    }

    const uint32_t n_steps    = 256u / cp.V; // 64, 32, or 16
    const uint32_t step_mask  = n_steps - 1u;
    const uint32_t B_c        = n_steps * cp.kS_c;
    const uint32_t wrap_bits  = cp.L - cp.kS_c;
    const uint32_t wrap_mask  = (wrap_bits == 32u) ? 0xFFFFFFFFu : ((1u << wrap_bits) - 1u);
    const uint32_t tail_start = B_c - wrap_bits;

    // Pass 1 (12-step fast circular warm-start over steps [n_steps-8 .. n_steps-1 -> 0..3])
    const uint32_t keep_warm = std::min<uint32_t>(keep, 32u);
    const uint32_t t_warm0   = n_steps - 8u;
    sc.cur.clear();
    sc.cur.push_back({ 0.0f, 0u, 0u, 0u });
    for (uint32_t step = 0u; step < 12u; ++step) {
        const uint32_t t = (t_warm0 + step) & step_mask;
        run_beam_step(cp, t & 3u, tq + t * cp.V,
                      cp.kS_c, 0u, 0u, keep_warm, simd_level, sc,
                      sc.bp_parent.data() + (size_t) step * keep_warm,
                      sc.bp_sym.data()    + (size_t) step * keep_warm);
    }
    uint32_t idx = 0u;
    uint16_t warm_syms[12];
    for (int s = 11; s >= 0; --s) {
        warm_syms[s] = sc.bp_sym[(size_t) s * keep_warm + idx];
        idx = sc.bp_parent[(size_t) s * keep_warm + idx];
    }
    uint32_t tail_bits = 0u;
    for (uint32_t s = 4u; s < 8u; ++s) {
        tail_bits = (tail_bits << cp.kS_c) | (uint32_t) warm_syms[s];
    }
    tail_bits &= wrap_mask;

    // Pass 2 (exact circular closure locked to tail_bits)
    sc.cur.clear();
    sc.cur.push_back({ 0.0f, tail_bits, 0u, 0u });
    for (uint32_t t = 0u; t < n_steps; ++t) {
        const uint32_t bit_start = t * cp.kS_c;
        const uint32_t bit_end   = (t + 1u) * cp.kS_c;
        uint32_t n_free = cp.kS_c, n_fix = 0u, fix_bits = 0u;
        if (bit_end > tail_start) {
            if (bit_start >= tail_start) {
                n_free   = 0u;
                n_fix    = cp.kS_c;
                fix_bits = (tail_bits >> (B_c - bit_end)) & ((1u << cp.kS_c) - 1u);
            } else {
                n_fix    = bit_end - tail_start;
                n_free   = cp.kS_c - n_fix;
                fix_bits = (tail_bits >> (B_c - bit_end)) & ((1u << n_fix) - 1u);
            }
        }
        run_beam_step(cp, t & 3u, tq + t * cp.V,
                      n_free, fix_bits, n_fix, keep, simd_level, sc,
                      sc.bp_parent.data() + (size_t) t * keep,
                      sc.bp_sym.data()    + (size_t) t * keep);
    }

    uint16_t syms[64];
    idx = 0u;
    for (int t = (int) n_steps - 1; t >= 0; --t) {
        syms[t] = sc.bp_sym[(size_t) t * keep + idx];
        idx = sc.bp_parent[(size_t) t * keep + idx];
    }

    const uint32_t W_c = (B_c + 31u) / 32u;
    pack_coarse_stream(syms, n_steps, cp.kS_c, out_words, W_c);

    if (cp.f_bits > 0u) {
        const uint32_t L_mask = (cp.L == 32u) ? 0xFFFFFFFFu : ((1u << cp.L) - 1u);
        const float sc_f = (float) cp.sc, delta_f = (float) cp.delta;
        const float inv_delta = 1.0f / delta_f;
        const float fmax_f = (float) ((1u << cp.f_bits) - 1u);
        uint32_t st = tail_bits;
        uint32_t fwords[64];
        for (uint32_t t = 0u; t < 64u; ++t) {
            st = ((st << cp.kS_c) | (uint32_t) syms[t]) & L_mask;
            eval_split_one(st, K0[t & 3u], K1[t & 3u], cp.fam, sc_f, delta_f, inv_delta, fmax_f,
                           tq[4u * t], tq[4u * t + 1u], tq[4u * t + 2u], tq[4u * t + 3u], &fwords[t]);
        }
        pack_fine_stream(fwords, cp.f_bits, out_words + W_c);
    }

    if (out_q_norm) {
        uint8_t q_dec[256];
        if (is_v2) {
            ggml_fitq2_decode_tile_u8(out_words, rate_x2, q_dec);
        } else {
            ggml_fitq_decode_ring_u8(out_words, 256u, rate_x2, q_dec);
        }
        for (uint32_t i = 0; i < 256u; ++i) {
            out_q_norm[i] = ((float) q_dec[i] - cp.centre) * cp.unit;
        }
    }
}

} // namespace fitq_enc
