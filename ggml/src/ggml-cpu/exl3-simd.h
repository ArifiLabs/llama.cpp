#pragma once

// Clean-room MITNC-1.0 portable multi-ISA SIMD kernels for GGML_TYPE_EXL3 (203)
// covering EXL3 (3INST/MCG/MUL1/MUL24-INT8), FITQ v1.0, and FITQ 2.0 (fq0p5..fq6).
//
// Included ONLY inside ggml/src/ggml-cpu/ggml-cpu.c so that under
// GGML_BACKEND_DL=ON + GGML_CPU_ALL_VARIANTS=ON each CPU plugin compiles native
// AVX-512F / AVX2+FMA / ARM64 NEON / scalar code with ZERO %zmm leaks in libggml-base.

#include "ggml-exl3.h"
#include "ggml-impl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__AVX512F__)
static inline float exl3_simd_hsum512(__m512 v) {
    return _mm512_reduce_add_ps(v);
}

#if defined(__GNUC__) || defined(__clang__)
#define EXL3_ALWAYS_INLINE static inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define EXL3_ALWAYS_INLINE static __forceinline
#else
#define EXL3_ALWAYS_INLINE static inline
#endif

// Load words [0..min(16,nwords)-1] safely into one ZMM (ZERO pointers to __m512i, ZERO stack spills on MinGW64).
EXL3_ALWAYS_INLINE __m512i exl3_avx512_load_lo16(const uint32_t * src, uint32_t nwords) {
    if (nwords >= 16u) {
        return _mm512_loadu_si512(src);
    }
    return _mm512_maskz_loadu_epi32((__mmask16) ((1u << nwords) - 1u), src);
}

EXL3_ALWAYS_INLINE __m512i exl3_avx512_load_hi16(const uint32_t * src, uint32_t nwords) {
    if (nwords <= 16u) {
        return _mm512_setzero_si512();
    }
    const uint32_t rem = nwords - 16u;
    if (rem >= 16u) {
        return _mm512_loadu_si512(src + 16u);
    }
    return _mm512_maskz_loadu_epi32((__mmask16) ((1u << rem) - 1u), src + 16u);
}

EXL3_ALWAYS_INLINE __m512i exl3_avx512_lookup_words(__m512i vidx, __m512i vtw0, __m512i vtw1, bool fits_one_zmm) {
    return fits_one_zmm ? _mm512_permutexvar_epi32(vidx, vtw0) : _mm512_permutex2var_epi32(vtw0, vidx, vtw1);
}

// Decode 16 consecutive V=4 steps (t = t0..t0+15 => 64 uint8 weights = 4 rows of 16)
// for FITQ_SYAV, FITQ_SPLIT, or FITQ2 (rate_x2 in 4..12) directly in ZMM registers (ZERO gather, ZERO memcpy!).
EXL3_ALWAYS_INLINE __m512i exl3_avx512_fitq_decode16_steps(
    __m512i          vtw0,
    __m512i          vtw1,
    bool             c_one_zmm,
    uint32_t         W_c,
    __m512i          vwf,
    const uint32_t * wf,
    uint32_t         t0,
    uint32_t         kS,
    int              L,
    uint32_t         B_c,
    uint32_t         fam,
    uint32_t         f_bits,
    uint32_t         sc,
    uint32_t         delta) {
    const __m512i vt1    = _mm512_add_epi32(_mm512_set1_epi32((int) (t0 + 1u)),
                               _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    const __m512i vend   = _mm512_mullo_epi32(vt1, _mm512_set1_epi32((int) kS));
    const __m512i vL     = _mm512_set1_epi32(L);
    const __mmask16 m_wrap = _mm512_cmplt_epu32_mask(vend, vL);
    const __m512i vbase  = _mm512_sub_epi32(vend, vL);
    const __m512i vstart = _mm512_mask_add_epi32(vbase, m_wrap, vbase, _mm512_set1_epi32((int) B_c));
    const __m512i vwi    = _mm512_srli_epi32(vstart, 5);
    const __m512i vwi_p1 = _mm512_add_epi32(vwi, _mm512_set1_epi32(1));
    const __m512i vwi1   = _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(vwi_p1, _mm512_set1_epi32((int) W_c)), vwi_p1);
    const __m512i voff   = _mm512_and_si512(vstart, _mm512_set1_epi32(31));
    const __m512i vw0    = exl3_avx512_lookup_words(vwi,  vtw0, vtw1, c_one_zmm);
    const __m512i vw1    = exl3_avx512_lookup_words(vwi1, vtw0, vtw1, c_one_zmm);
    // VPSRLVD yields 0 when shift count == 32 (off == 0), making (vw0 << off) | (vw1 >> (32 - off)) branchless!
    __m512i vx = _mm512_or_si512(
        _mm512_sllv_epi32(vw0, voff),
        _mm512_srlv_epi32(vw1, _mm512_sub_epi32(_mm512_set1_epi32(32), voff)));
    if (L == 24) {
        vx = _mm512_srli_epi32(vx, 8);
    }

    if (fam == 0u) {
        const __m512i vK = _mm512_setr_epi32(
            (int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu,
            (int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu,
            (int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu,
            (int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu);
        const __m512i r1 = _mm512_mullo_epi32(vx, vK);
        const __m512i y  = _mm512_and_si512(r1, _mm512_set1_epi32((int) 0x87878787u));
        return _mm512_add_epi32(_mm512_add_epi32(y, _mm512_slli_epi32(y, 4)), r1);
    }

    const __m512i vK0 = _mm512_setr_epi32(
        (int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u,
        (int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u,
        (int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u,
        (int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u);
    const __m512i vm0f = _mm512_set1_epi32(0x0F0F0F0F);
    const __m512i vA   = _mm512_mullo_epi32(vx, vK0);
    __m512i vcv = _mm512_add_epi32(
        _mm512_and_si512(vA, vm0f),
        _mm512_and_si512(_mm512_srli_epi32(vA, 4), vm0f));
    if (fam >= 3u) {
        const __m512i vK1 = _mm512_setr_epi32(
            (int) 0xCA260199u, (int) 0xE0A3BAE7u, (int) 0x30541CA5u, (int) 0x6764AA37u,
            (int) 0xCA260199u, (int) 0xE0A3BAE7u, (int) 0x30541CA5u, (int) 0x6764AA37u,
            (int) 0xCA260199u, (int) 0xE0A3BAE7u, (int) 0x30541CA5u, (int) 0x6764AA37u,
            (int) 0xCA260199u, (int) 0xE0A3BAE7u, (int) 0x30541CA5u, (int) 0x6764AA37u);
        const __m512i vB = _mm512_mullo_epi32(vx, vK1);
        vcv = _mm512_add_epi32(vcv, _mm512_and_si512(vB, vm0f));
        if (fam == 4u) {
            vcv = _mm512_add_epi32(vcv, _mm512_and_si512(_mm512_srli_epi32(vB, 4), vm0f));
        }
    }

    if (f_bits == 0u) {
        return vcv;
    }

    __m512i vfv;
    const __m512i vt = _mm512_sub_epi32(vt1, _mm512_set1_epi32(1));
    if (f_bits == 1u) {
        const __m512i vfi = _mm512_srli_epi32(vt, 3);
        const __m512i vfs = _mm512_and_si512(vt, _mm512_set1_epi32(7));
        vfv = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(vfi, vwf), vfs),
                               _mm512_set1_epi32(0x01010101));
    } else if (f_bits == 2u) {
        const __m512i vfi = _mm512_srli_epi32(vt, 2);
        const __m512i vfs = _mm512_slli_epi32(_mm512_and_si512(vt, _mm512_set1_epi32(3)), 1);
        vfv = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(vfi, vwf), vfs),
                               _mm512_set1_epi32(0x03030303));
    } else if (f_bits == 4u) {
        // f_bits==4 has 32 fine words total -> 8 words per 16-step group (at wf + (t0>>1))
        const __m512i vfi = _mm512_srli_epi32(_mm512_sub_epi32(vt, _mm512_set1_epi32((int) t0)), 1);
        const __m512i vfs = _mm512_slli_epi32(_mm512_and_si512(vt, _mm512_set1_epi32(1)), 2);
        const __m512i vwf_loc = _mm512_maskz_loadu_epi32((__mmask16) 0x00FFu, wf + (t0 >> 1));
        vfv = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(vfi, vwf_loc), vfs), vm0f);
    } else {
        uint32_t ftmp[16];
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint32_t t = t0 + i;
            const uint32_t g = t >> 3;
            const uint32_t s = t & 7u;
            switch (s) {
                case 0u: ftmp[i] =  wf[3u * g + 0u]       & 0x07070707u; break;
                case 1u: ftmp[i] = (wf[3u * g + 0u] >> 3) & 0x07070707u; break;
                case 2u: ftmp[i] =  wf[3u * g + 1u]       & 0x07070707u; break;
                case 3u: ftmp[i] = (wf[3u * g + 1u] >> 3) & 0x07070707u; break;
                case 4u: ftmp[i] =  wf[3u * g + 2u]       & 0x07070707u; break;
                case 5u: ftmp[i] = (wf[3u * g + 2u] >> 3) & 0x07070707u; break;
                case 6u: ftmp[i] = ((wf[3u * g + 0u] >> 6) & 0x03030303u) | ((wf[3u * g + 1u] >> 4) & 0x04040404u); break;
                default: ftmp[i] = ((wf[3u * g + 1u] >> 7) & 0x01010101u) | ((wf[3u * g + 2u] >> 5) & 0x06060606u); break;
            }
        }
        vfv = _mm512_loadu_si512(ftmp);
    }

    __m512i vleft = (sc == 1u) ? vcv : (sc == 4u) ? _mm512_slli_epi32(vcv, 2) : _mm512_mullo_epi32(vcv, _mm512_set1_epi32((int) sc));
    __m512i vrgt  = (delta == 4u) ? _mm512_slli_epi32(vfv, 2)
                  : (delta == 8u) ? _mm512_slli_epi32(vfv, 3)
                  : _mm512_mullo_epi32(vfv, _mm512_set1_epi32((int) delta));
    return _mm512_add_epi32(vleft, vrgt);
}

static inline bool exl3_avx512_fitq_params(
    uint32_t codebook, uint32_t rate_x2,
    uint32_t * out_kS, int * out_L, uint32_t * out_fam, uint32_t * out_fbits, uint32_t * out_sc, uint32_t * out_delta) {
    if (codebook == GGML_EXL3_CB_FITQ2) {
        switch (rate_x2) {
            case  4u: *out_kS =  8u; *out_L = 32; *out_fam = 3u; *out_fbits = 0u; *out_sc = 1u; *out_delta = 0u; return true;
            case  5u: *out_kS = 10u; *out_L = 32; *out_fam = 3u; *out_fbits = 0u; *out_sc = 1u; *out_delta = 0u; return true;
            case  6u: *out_kS =  8u; *out_L = 32; *out_fam = 2u; *out_fbits = 1u; *out_sc = 1u; *out_delta = 8u; return true;
            case  7u: *out_kS =  6u; *out_L = 24; *out_fam = 2u; *out_fbits = 2u; *out_sc = 1u; *out_delta = 4u; return true;
            case  8u: *out_kS =  8u; *out_L = 32; *out_fam = 3u; *out_fbits = 2u; *out_sc = 1u; *out_delta = 4u; return true;
            case  9u: *out_kS = 10u; *out_L = 32; *out_fam = 3u; *out_fbits = 2u; *out_sc = 1u; *out_delta = 4u; return true;
            case 10u: *out_kS =  8u; *out_L = 32; *out_fam = 3u; *out_fbits = 3u; *out_sc = 4u; *out_delta = 7u; return true;
            case 11u: *out_kS =  6u; *out_L = 24; *out_fam = 3u; *out_fbits = 4u; *out_sc = 3u; *out_delta = 4u; return true;
            case 12u: *out_kS =  8u; *out_L = 32; *out_fam = 4u; *out_fbits = 4u; *out_sc = 3u; *out_delta = 4u; return true;
            default: return false;
        }
    }
    if (rate_x2 <= 6u) {
        *out_kS = 2u * rate_x2; *out_L = 32; *out_fam = 0u; *out_fbits = 0u; *out_sc = 1u; *out_delta = 0u; return true;
    }
    if (rate_x2 == 7u)  { *out_kS = 6u; *out_L = 24; *out_fam = 2u; *out_fbits = 2u; *out_sc = 1u; *out_delta = 4u; return true; }
    if (rate_x2 == 8u)  { *out_kS = 8u; *out_L = 32; *out_fam = 3u; *out_fbits = 2u; *out_sc = 1u; *out_delta = 4u; return true; }
    if (rate_x2 == 10u) { *out_kS = 8u; *out_L = 32; *out_fam = 3u; *out_fbits = 3u; *out_sc = 4u; *out_delta = 7u; return true; }
    if (rate_x2 == 12u) { *out_kS = 8u; *out_L = 32; *out_fam = 3u; *out_fbits = 4u; *out_sc = 4u; *out_delta = 3u; return true; }
    return false;
}

// Vectorized 16-state EXL3 extractor for WMMA row rn (t_lo = rn*8 + 0..7, t_hi = (rn+16)*8 + 0..7)
// using register VPERMD/VPERMT2D when tile_words <= 32 (all rates <= 4.0 bpw!) or gather fallback for > 4 bpw.
EXL3_ALWAYS_INLINE __m512 exl3_avx512_mul24_wmma_row(
    const uint32_t * tw,
    __m512i          vtw0,
    __m512i          vtw1,
    uint32_t         tile_words,
    uint32_t         rate_x2,
    uint32_t         nbits,
    uint32_t         rn) {
    const __m512i v_t_off = _mm512_setr_epi32(
        1, 2, 3, 4, 5, 6, 7, 8,
        129, 130, 131, 132, 133, 134, 135, 136);
    const __m512i vt1    = _mm512_add_epi32(_mm512_set1_epi32((int) (rn * 8u)), v_t_off);
    const __m512i vend_b = _mm512_srli_epi32(_mm512_mullo_epi32(vt1, _mm512_set1_epi32((int) rate_x2)), 1);
    const __m512i v16    = _mm512_set1_epi32(16);
    const __mmask16 m_w  = _mm512_cmplt_epu32_mask(vend_b, v16);
    const __m512i vp0_0  = _mm512_sub_epi32(vend_b, v16);
    const __m512i vp0    = _mm512_mask_add_epi32(vp0_0, m_w, vp0_0, _mm512_set1_epi32((int) nbits));
    const __m512i vwi    = _mm512_srli_epi32(vp0, 5);
    const __m512i voff   = _mm512_and_si512(vp0, _mm512_set1_epi32(31));
    __m512i va, vb;
    if (tile_words <= 32u) {
        const __m512i vwi_p1 = _mm512_add_epi32(vwi, _mm512_set1_epi32(1));
        const __m512i vwi1   = _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(vwi_p1, _mm512_set1_epi32((int) tile_words)), vwi_p1);
        const bool one_zmm   = (tile_words <= 16u);
        va = exl3_avx512_lookup_words(vwi,  vtw0, vtw1, one_zmm);
        vb = exl3_avx512_lookup_words(vwi1, vtw0, vtw1, one_zmm);
    } else {
        va = _mm512_i32gather_epi32(vwi, tw, 4);
        vb = _mm512_i32gather_epi32(_mm512_add_epi32(vwi, _mm512_set1_epi32(1)), tw, 4);
    }
    const __m512i v32    = _mm512_or_si512(
        _mm512_sllv_epi32(va, voff),
        _mm512_srlv_epi32(vb, _mm512_sub_epi32(_mm512_set1_epi32(32), voff)));
    const __m512i vs     = _mm512_srli_epi32(v32, 16);
    const __m512i px     = _mm512_mullo_epi32(vs, _mm512_set1_epi32(0x00DCD12D));
    const __m512i vmask  = _mm512_set1_epi32(255);
    const __m512i b0     = _mm512_and_si512(px, vmask);
    const __m512i b1     = _mm512_and_si512(_mm512_srli_epi32(px, 8),  vmask);
    const __m512i b2     = _mm512_and_si512(_mm512_srli_epi32(px, 16), vmask);
    const __m512i b3     = _mm512_srli_epi32(px, 24);
    const __m512i bs     = _mm512_add_epi32(_mm512_add_epi32(b0, b1), _mm512_add_epi32(b2, b3));
    const __m512i vq     = _mm512_srai_epi32(_mm512_sub_epi32(bs, _mm512_set1_epi32(509)), 2);
    return _mm512_cvtepi32_ps(vq);
}
#endif

#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX512F__)
static inline float exl3_simd_hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

// In-place Sylvester Walsh-Hadamard transform (unscaled, b power of 2).
static inline void exl3_simd_had_f32(float * x, uint32_t b) {
    uint32_t d = 1u;
    for (; d < b && d < 4u; d <<= 1) {
        for (uint32_t i = 0u; i < b; i += (d << 1)) {
            for (uint32_t j = 0u; j < d; ++j) {
                const float a = x[i + j];
                const float c = x[i + j + d];
                x[i + j]     = a + c;
                x[i + j + d] = a - c;
            }
        }
    }
#if defined(__AVX512F__)
    for (; d < b && d < 16u; d <<= 1) {
        for (uint32_t i = 0u; i < b; i += (d << 1)) {
            for (uint32_t j = 0u; j < d; ++j) {
                const float a = x[i + j];
                const float c = x[i + j + d];
                x[i + j]     = a + c;
                x[i + j + d] = a - c;
            }
        }
    }
    for (; d < b; d <<= 1) {
        for (uint32_t i = 0u; i < b; i += (d << 1)) {
            for (uint32_t j = 0u; j < d; j += 16u) {
                __m512 va = _mm512_loadu_ps(x + i + j);
                __m512 vc = _mm512_loadu_ps(x + i + j + d);
                _mm512_storeu_ps(x + i + j,     _mm512_add_ps(va, vc));
                _mm512_storeu_ps(x + i + j + d, _mm512_sub_ps(va, vc));
            }
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    for (; d < b && d < 8u; d <<= 1) {
        for (uint32_t i = 0u; i < b; i += (d << 1)) {
            for (uint32_t j = 0u; j < d; ++j) {
                const float a = x[i + j];
                const float c = x[i + j + d];
                x[i + j]     = a + c;
                x[i + j + d] = a - c;
            }
        }
    }
    for (; d < b; d <<= 1) {
        for (uint32_t i = 0u; i < b; i += (d << 1)) {
            for (uint32_t j = 0u; j < d; j += 8u) {
                __m256 va = _mm256_loadu_ps(x + i + j);
                __m256 vc = _mm256_loadu_ps(x + i + j + d);
                _mm256_storeu_ps(x + i + j,     _mm256_add_ps(va, vc));
                _mm256_storeu_ps(x + i + j + d, _mm256_sub_ps(va, vc));
            }
        }
    }
#elif defined(__ARM_NEON)
    for (; d < b; d <<= 1) {
        for (uint32_t i = 0u; i < b; i += (d << 1)) {
            for (uint32_t j = 0u; j < d; j += 4u) {
                float32x4_t va = vld1q_f32(x + i + j);
                float32x4_t vc = vld1q_f32(x + i + j + d);
                vst1q_f32(x + i + j,     vaddq_f32(va, vc));
                vst1q_f32(x + i + j + d, vsubq_f32(va, vc));
            }
        }
    }
#else
    for (; d < b; d <<= 1) {
        for (uint32_t i = 0u; i < b; i += (d << 1)) {
            for (uint32_t j = 0u; j < d; ++j) {
                const float a = x[i + j];
                const float c = x[i + j + d];
                x[i + j]     = a + c;
                x[i + j + d] = a - c;
            }
        }
    }
#endif
}

static inline void exl3_simd_scale_f32(float * x, uint32_t n, float sc) {
    uint32_t i = 0u;
#if defined(__AVX512F__)
    const __m512 vsc = _mm512_set1_ps(sc);
    for (; i + 16u <= n; i += 16u) {
        _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), vsc));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 vsc = _mm256_set1_ps(sc);
    for (; i + 8u <= n; i += 8u) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vsc));
    }
#elif defined(__ARM_NEON)
    const float32x4_t vsc = vdupq_n_f32(sc);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), vsc));
    }
#endif
    for (; i < n; ++i) {
        x[i] *= sc;
    }
}

static inline void exl3_simd_prepare_input_row(
    const float       * x_in,
    uint32_t            K_in,
    uint32_t            padded_cols,
    const ggml_fp16_t * suh,
    uint32_t            rot_in,
    float             * x_out) {
    if (suh) {
        uint32_t i = 0u;
#if defined(__AVX512F__)
        for (; i + 16u <= K_in; i += 16u) {
            __m512 vx = _mm512_loadu_ps(x_in + i);
            __m512 vs = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (suh + i)));
            _mm512_storeu_ps(x_out + i, _mm512_mul_ps(vx, vs));
        }
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        for (; i + 8u <= K_in; i += 8u) {
            __m256 vx = _mm256_loadu_ps(x_in + i);
            __m256 vs = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (suh + i)));
            _mm256_storeu_ps(x_out + i, _mm256_mul_ps(vx, vs));
        }
#endif
        for (; i < K_in; ++i) {
            x_out[i] = x_in[i] * ggml_fp16_to_fp32(suh[i]);
        }
    } else {
        memcpy(x_out, x_in, (size_t) K_in * sizeof(float));
    }
    if (padded_cols > K_in) {
        memset(x_out + K_in, 0, (size_t) (padded_cols - K_in) * sizeof(float));
    }
    if (rot_in > 1u) {
        const float sc = (rot_in == GGML_EXL3_HAD_SIZE) ? GGML_EXL3_HAD_SCALE : (1.0f / sqrtf((float) rot_in));
        for (uint32_t i = 0u; i < padded_cols; i += rot_in) {
            exl3_simd_had_f32(x_out + i, rot_in);
            exl3_simd_scale_f32(x_out + i, rot_in, sc);
        }
    }
}

static inline void exl3_simd_get_expert_trellis(
    const uint8_t          * base,
    const ggml_exl3_header * h,
    uint32_t                 eid,
    const uint32_t        ** out_ptr,
    uint32_t               * out_rate_x2) {
    const uint32_t * tr_base = (const uint32_t *) (base + h->trellis_off);
    if ((h->flags & GGML_EXL3_FLAG_PER_EXPERT_META) != 0u) {
        const ggml_exl3_expert_meta * meta = (const ggml_exl3_expert_meta *) (base + h->meta_off);
        *out_ptr     = tr_base + meta[eid].trellis_u32_off;
        *out_rate_x2 = meta[eid].rate_x2;
    } else {
        const uint64_t nt = h->padded_rows >> 4;
        const uint64_t kt = h->padded_cols >> 4;
        const uint64_t words_per_exp = nt * kt * (uint64_t) (4u * h->rate_x2);
        *out_ptr     = tr_base + (uint64_t) eid * words_per_exp;
        *out_rate_x2 = h->rate_x2;
    }
}

static inline const float * exl3_simd_get_rscale_ptr(const uint8_t * base, const ggml_exl3_header * h, uint32_t eid) {
    if ((h->flags & GGML_EXL3_FLAG_FITQ_ROW_SCALES) == 0u) {
        return NULL;
    }
    uint64_t off = h->svh_off;
    if ((h->flags & GGML_EXL3_FLAG_HAS_SVH) != 0u) {
        off += (uint64_t) h->n_experts * h->padded_rows * sizeof(ggml_fp16_t);
    }
    return (const float *) (base + off) + (size_t) eid * h->padded_rows;
}

static inline void exl3_simd_postprocess_128(
    float             * y_blk,
    const float       * rscale,
    const ggml_fp16_t * svh,
    uint32_t            nb,
    uint32_t            rot_out) {
    if (rscale) {
        const float * rs = rscale + (size_t) nb * 128u;
        uint32_t i = 0u;
#if defined(__AVX512F__)
        for (; i < 128u; i += 16u) {
            _mm512_storeu_ps(y_blk + i, _mm512_mul_ps(_mm512_loadu_ps(y_blk + i), _mm512_loadu_ps(rs + i)));
        }
#elif defined(__AVX2__) && defined(__FMA__)
        for (; i < 128u; i += 8u) {
            _mm256_storeu_ps(y_blk + i, _mm256_mul_ps(_mm256_loadu_ps(y_blk + i), _mm256_loadu_ps(rs + i)));
        }
#elif defined(__ARM_NEON)
        for (; i < 128u; i += 4u) {
            vst1q_f32(y_blk + i, vmulq_f32(vld1q_f32(y_blk + i), vld1q_f32(rs + i)));
        }
#else
        for (; i < 128u; ++i) {
            y_blk[i] *= rs[i];
        }
#endif
    }
    if (rot_out > 1u) {
        const float sc = (rot_out == GGML_EXL3_HAD_SIZE) ? GGML_EXL3_HAD_SCALE : (1.0f / sqrtf((float) rot_out));
        for (uint32_t i = 0u; i < 128u; i += rot_out) {
            exl3_simd_had_f32(y_blk + i, rot_out);
            exl3_simd_scale_f32(y_blk + i, rot_out, sc);
        }
    }
    if (svh) {
        const ggml_fp16_t * s = svh + (size_t) nb * 128u;
        uint32_t i = 0u;
#if defined(__AVX512F__)
        for (; i < 128u; i += 16u) {
            __m512 vs = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) (s + i)));
            _mm512_storeu_ps(y_blk + i, _mm512_mul_ps(_mm512_loadu_ps(y_blk + i), vs));
        }
#elif defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
        for (; i < 128u; i += 8u) {
            __m256 vs = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (s + i)));
            _mm256_storeu_ps(y_blk + i, _mm256_mul_ps(_mm256_loadu_ps(y_blk + i), vs));
        }
#else
        for (; i < 128u; ++i) {
            y_blk[i] *= ggml_fp16_to_fp32(s[i]);
        }
#endif
    }
}

static inline uint32_t exl3_simd_state_nowrap(const uint32_t * tw, uint32_t t, uint32_t rate_x2, uint32_t nbits) {
    const uint32_t end_b  = ((t + 1u) * rate_x2) >> 1;
    const uint32_t p0     = (end_b >= 16u) ? (end_b - 16u) : (end_b + nbits - 16u);
    const uint32_t wi     = p0 >> 5;
    const uint32_t off    = p0 & 31u;
    const uint64_t merged = ((uint64_t) tw[wi] << 32) | (uint64_t) tw[wi + 1u];
    return (uint32_t) ((merged >> (48u - off)) & 0xFFFFu);
}

// Compute up to BN<=4 tokens simultaneously for one 128-row block nb.
static void exl3_simd_dot_block128_batch(
    const uint32_t    * exp_trellis,
    uint32_t            rate_x2,
    uint32_t            codebook,
    bool                tile_wmma,
    uint32_t            kt,
    uint32_t            nb,
    const float * const * xh_ptrs,
    uint32_t            bn,
    const float       * rscale,
    const ggml_fp16_t * svh,
    uint32_t            rot_out,
    float               out_128[4][128]) {
    const uint32_t tile_words = 4u * rate_x2;
    const bool is_fitq = ggml_exl3_is_fitq(codebook);

    if (is_fitq) {
        const float centre = (codebook == GGML_EXL3_CB_FITQ2)
            ? ggml_fitq2_centre_f32(rate_x2)
            : ggml_fitq_centre_f32(rate_x2);

#if defined(__AVX512F__)
        uint32_t kS = 0u, fam = 0u, f_bits = 0u, sc = 1u, delta = 0u;
        int L = 32;
        const bool fast_v4 = exl3_avx512_fitq_params(codebook, rate_x2, &kS, &L, &fam, &f_bits, &sc, &delta);
        const uint32_t B_c = 64u * kS;
        const uint32_t W_c = B_c >> 5;
        const bool c_one_zmm = (W_c <= 16u);
        uint8_t q_tile[256];

        for (uint32_t tl = 0u; tl < 8u; ++tl) {
            const uint32_t nt_idx = nb * 8u + tl;
            const uint32_t * row_tiles = exp_trellis + (uint64_t) nt_idx * kt * tile_words;

            if (bn == 1u) {
                const float * xh0 = xh_ptrs[0];
                __m512 acc0  = _mm512_setzero_ps(), acc1  = _mm512_setzero_ps();
                __m512 acc2  = _mm512_setzero_ps(), acc3  = _mm512_setzero_ps();
                __m512 acc4  = _mm512_setzero_ps(), acc5  = _mm512_setzero_ps();
                __m512 acc6  = _mm512_setzero_ps(), acc7  = _mm512_setzero_ps();
                __m512 acc8  = _mm512_setzero_ps(), acc9  = _mm512_setzero_ps();
                __m512 acc10 = _mm512_setzero_ps(), acc11 = _mm512_setzero_ps();
                __m512 acc12 = _mm512_setzero_ps(), acc13 = _mm512_setzero_ps();
                __m512 acc14 = _mm512_setzero_ps(), acc15 = _mm512_setzero_ps();
                __m512 vx_sum = _mm512_setzero_ps();

                if (fast_v4) {
                    const __mmask16 m_wf = (f_bits == 1u) ? (__mmask16) 0x00FFu
                                         : (f_bits == 2u) ? (__mmask16) 0xFFFFu : (__mmask16) 0u;
                    for (uint32_t kti = 0u; kti < kt; ++kti) {
                        const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                        const __m512i vtw0 = exl3_avx512_load_lo16(tile_u32, W_c);
                        const __m512i vtw1 = exl3_avx512_load_hi16(tile_u32, W_c);
                        const uint32_t * wf = tile_u32 + W_c;
                        const __m512i vwf = (f_bits == 1u || f_bits == 2u) ? _mm512_maskz_loadu_epi32(m_wf, wf) : _mm512_setzero_si512();
                        const __m512 vx = _mm512_loadu_ps(xh0 + (size_t) kti * 16u);
                        vx_sum = _mm512_add_ps(vx_sum, vx);

                        const __m512i g0 = exl3_avx512_fitq_decode16_steps(vtw0, vtw1, c_one_zmm, W_c, vwf, wf,  0u, kS, L, B_c, fam, f_bits, sc, delta);
                        acc0  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g0, 0))), vx, acc0);
                        acc1  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g0, 1))), vx, acc1);
                        acc2  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g0, 2))), vx, acc2);
                        acc3  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g0, 3))), vx, acc3);

                        const __m512i g1 = exl3_avx512_fitq_decode16_steps(vtw0, vtw1, c_one_zmm, W_c, vwf, wf, 16u, kS, L, B_c, fam, f_bits, sc, delta);
                        acc4  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g1, 0))), vx, acc4);
                        acc5  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g1, 1))), vx, acc5);
                        acc6  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g1, 2))), vx, acc6);
                        acc7  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g1, 3))), vx, acc7);

                        const __m512i g2 = exl3_avx512_fitq_decode16_steps(vtw0, vtw1, c_one_zmm, W_c, vwf, wf, 32u, kS, L, B_c, fam, f_bits, sc, delta);
                        acc8  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g2, 0))), vx, acc8);
                        acc9  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g2, 1))), vx, acc9);
                        acc10 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g2, 2))), vx, acc10);
                        acc11 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g2, 3))), vx, acc11);

                        const __m512i g3 = exl3_avx512_fitq_decode16_steps(vtw0, vtw1, c_one_zmm, W_c, vwf, wf, 48u, kS, L, B_c, fam, f_bits, sc, delta);
                        acc12 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g3, 0))), vx, acc12);
                        acc13 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g3, 1))), vx, acc13);
                        acc14 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g3, 2))), vx, acc14);
                        acc15 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(g3, 3))), vx, acc15);
                    }
                } else {
                    for (uint32_t kti = 0u; kti < kt; ++kti) {
                        const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                        ggml_fitq2_decode_tile_u8(tile_u32, rate_x2, q_tile);
                        const __m512 vx = _mm512_loadu_ps(xh0 + (size_t) kti * 16u);
                        vx_sum = _mm512_add_ps(vx_sum, vx);
                        #define FITQ_FMA_ROW(R, ACC) \
                            ACC = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (q_tile + (R) * 16u)))), vx, ACC)
                        FITQ_FMA_ROW( 0, acc0);  FITQ_FMA_ROW( 1, acc1);
                        FITQ_FMA_ROW( 2, acc2);  FITQ_FMA_ROW( 3, acc3);
                        FITQ_FMA_ROW( 4, acc4);  FITQ_FMA_ROW( 5, acc5);
                        FITQ_FMA_ROW( 6, acc6);  FITQ_FMA_ROW( 7, acc7);
                        FITQ_FMA_ROW( 8, acc8);  FITQ_FMA_ROW( 9, acc9);
                        FITQ_FMA_ROW(10, acc10); FITQ_FMA_ROW(11, acc11);
                        FITQ_FMA_ROW(12, acc12); FITQ_FMA_ROW(13, acc13);
                        FITQ_FMA_ROW(14, acc14); FITQ_FMA_ROW(15, acc15);
                        #undef FITQ_FMA_ROW
                    }
                }
                const float cb = -centre * exl3_simd_hsum512(vx_sum);
                float * y = out_128[0] + tl * 16u;
                y[ 0] = exl3_simd_hsum512(acc0)  + cb; y[ 1] = exl3_simd_hsum512(acc1)  + cb;
                y[ 2] = exl3_simd_hsum512(acc2)  + cb; y[ 3] = exl3_simd_hsum512(acc3)  + cb;
                y[ 4] = exl3_simd_hsum512(acc4)  + cb; y[ 5] = exl3_simd_hsum512(acc5)  + cb;
                y[ 6] = exl3_simd_hsum512(acc6)  + cb; y[ 7] = exl3_simd_hsum512(acc7)  + cb;
                y[ 8] = exl3_simd_hsum512(acc8)  + cb; y[ 9] = exl3_simd_hsum512(acc9)  + cb;
                y[10] = exl3_simd_hsum512(acc10) + cb; y[11] = exl3_simd_hsum512(acc11) + cb;
                y[12] = exl3_simd_hsum512(acc12) + cb; y[13] = exl3_simd_hsum512(acc13) + cb;
                y[14] = exl3_simd_hsum512(acc14) + cb; y[15] = exl3_simd_hsum512(acc15) + cb;
            } else {
                float acc_buf[4][16][16];
                memset(acc_buf, 0, sizeof(acc_buf));
                __m512 vx_sum[4];
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    vx_sum[bi] = _mm512_setzero_ps();
                }
                for (uint32_t kti = 0u; kti < kt; ++kti) {
                    const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                    __m512 vx[4];
                    for (uint32_t bi = 0u; bi < bn; ++bi) {
                        vx[bi] = _mm512_loadu_ps(xh_ptrs[bi] + (size_t) kti * 16u);
                        vx_sum[bi] = _mm512_add_ps(vx_sum[bi], vx[bi]);
                    }
                    if (fast_v4) {
                        const __mmask16 m_wf = (f_bits == 1u) ? (__mmask16) 0x00FFu
                                             : (f_bits == 2u) ? (__mmask16) 0xFFFFu : (__mmask16) 0u;
                        const __m512i vtw0 = exl3_avx512_load_lo16(tile_u32, W_c);
                        const __m512i vtw1 = exl3_avx512_load_hi16(tile_u32, W_c);
                        const uint32_t * wf = tile_u32 + W_c;
                        const __m512i vwf = (f_bits == 1u || f_bits == 2u) ? _mm512_maskz_loadu_epi32(m_wf, wf) : _mm512_setzero_si512();
                        for (uint32_t g = 0u; g < 4u; ++g) {
                            const __m512i vg = exl3_avx512_fitq_decode16_steps(vtw0, vtw1, c_one_zmm, W_c, vwf, wf, g * 16u, kS, L, B_c, fam, f_bits, sc, delta);
                            const __m128i r0 = _mm512_extracti32x4_epi32(vg, 0);
                            const __m128i r1 = _mm512_extracti32x4_epi32(vg, 1);
                            const __m128i r2 = _mm512_extracti32x4_epi32(vg, 2);
                            const __m128i r3 = _mm512_extracti32x4_epi32(vg, 3);
                            const __m512 vq0 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r0));
                            const __m512 vq1 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r1));
                            const __m512 vq2 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r2));
                            const __m512 vq3 = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(r3));
                            const uint32_t rb = g * 4u;
                            for (uint32_t bi = 0u; bi < bn; ++bi) {
                                _mm512_storeu_ps(acc_buf[bi][rb + 0u], _mm512_fmadd_ps(vq0, vx[bi], _mm512_loadu_ps(acc_buf[bi][rb + 0u])));
                                _mm512_storeu_ps(acc_buf[bi][rb + 1u], _mm512_fmadd_ps(vq1, vx[bi], _mm512_loadu_ps(acc_buf[bi][rb + 1u])));
                                _mm512_storeu_ps(acc_buf[bi][rb + 2u], _mm512_fmadd_ps(vq2, vx[bi], _mm512_loadu_ps(acc_buf[bi][rb + 2u])));
                                _mm512_storeu_ps(acc_buf[bi][rb + 3u], _mm512_fmadd_ps(vq3, vx[bi], _mm512_loadu_ps(acc_buf[bi][rb + 3u])));
                            }
                        }
                    } else {
                        ggml_fitq2_decode_tile_u8(tile_u32, rate_x2, q_tile);
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            const __m512 vq = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *) (q_tile + r * 16u))));
                            for (uint32_t bi = 0u; bi < bn; ++bi) {
                                __m512 a = _mm512_loadu_ps(acc_buf[bi][r]);
                                _mm512_storeu_ps(acc_buf[bi][r], _mm512_fmadd_ps(vq, vx[bi], a));
                            }
                        }
                    }
                }
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const float cb = -centre * exl3_simd_hsum512(vx_sum[bi]);
                    float * y = out_128[bi] + tl * 16u;
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        y[r] = exl3_simd_hsum512(_mm512_loadu_ps(acc_buf[bi][r])) + cb;
                    }
                }
            }
        }
#elif defined(__AVX2__) && defined(__FMA__)
        uint8_t q_tile[256];
        for (uint32_t tl = 0u; tl < 8u; ++tl) {
            const uint32_t nt_idx = nb * 8u + tl;
            const uint32_t * row_tiles = exp_trellis + (uint64_t) nt_idx * kt * tile_words;
            float acc_buf[4][16][8];
            memset(acc_buf, 0, sizeof(acc_buf));
            __m256 vx_sum[4];
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                vx_sum[bi] = _mm256_setzero_ps();
            }
            for (uint32_t kti = 0u; kti < kt; ++kti) {
                const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                if (codebook == GGML_EXL3_CB_FITQ2) {
                    ggml_fitq2_decode_tile_u8(tile_u32, rate_x2, q_tile);
                } else {
                    ggml_fitq_decode_ring_u8(tile_u32, 256u, rate_x2, q_tile);
                }
                __m256 vx_lo[4], vx_hi[4];
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const float * xp = xh_ptrs[bi] + (size_t) kti * 16u;
                    vx_lo[bi] = _mm256_loadu_ps(xp);
                    vx_hi[bi] = _mm256_loadu_ps(xp + 8u);
                    vx_sum[bi] = _mm256_add_ps(vx_sum[bi], _mm256_add_ps(vx_lo[bi], vx_hi[bi]));
                }
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint8_t * qr = q_tile + r * 16u;
                    const __m256 vq_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) qr)));
                    const __m256 vq_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (qr + 8u))));
                    for (uint32_t bi = 0u; bi < bn; ++bi) {
                        __m256 a = _mm256_loadu_ps(acc_buf[bi][r]);
                        a = _mm256_fmadd_ps(vq_lo, vx_lo[bi], a);
                        a = _mm256_fmadd_ps(vq_hi, vx_hi[bi], a);
                        _mm256_storeu_ps(acc_buf[bi][r], a);
                    }
                }
            }
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                const float cb = -centre * exl3_simd_hsum256(vx_sum[bi]);
                float * y = out_128[bi] + tl * 16u;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    y[r] = exl3_simd_hsum256(_mm256_loadu_ps(acc_buf[bi][r])) + cb;
                }
            }
        }
#elif defined(__ARM_NEON)
        uint8_t q_tile[256];
        for (uint32_t tl = 0u; tl < 8u; ++tl) {
            const uint32_t nt_idx = nb * 8u + tl;
            const uint32_t * row_tiles = exp_trellis + (uint64_t) nt_idx * kt * tile_words;
            float acc_buf[4][16][4];
            memset(acc_buf, 0, sizeof(acc_buf));
            float32x4_t vx_sum[4];
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                vx_sum[bi] = vdupq_n_f32(0.0f);
            }
            for (uint32_t kti = 0u; kti < kt; ++kti) {
                const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                if (codebook == GGML_EXL3_CB_FITQ2) {
                    ggml_fitq2_decode_tile_u8(tile_u32, rate_x2, q_tile);
                } else {
                    ggml_fitq_decode_ring_u8(tile_u32, 256u, rate_x2, q_tile);
                }
                float32x4_t vx0[4], vx1[4], vx2[4], vx3[4];
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const float * xp = xh_ptrs[bi] + (size_t) kti * 16u;
                    vx0[bi] = vld1q_f32(xp +  0u);
                    vx1[bi] = vld1q_f32(xp +  4u);
                    vx2[bi] = vld1q_f32(xp +  8u);
                    vx3[bi] = vld1q_f32(xp + 12u);
                    vx_sum[bi] = vaddq_f32(vx_sum[bi], vaddq_f32(vaddq_f32(vx0[bi], vx1[bi]), vaddq_f32(vx2[bi], vx3[bi])));
                }
                for (uint32_t r = 0u; r < 16u; ++r) {
                    uint8x16_t b16 = vld1q_u8(q_tile + r * 16u);
                    uint16x8_t lo16 = vmovl_u8(vget_low_u8(b16));
                    uint16x8_t hi16 = vmovl_u8(vget_high_u8(b16));
                    float32x4_t q0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
                    float32x4_t q1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
                    float32x4_t q2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
                    float32x4_t q3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
                    for (uint32_t bi = 0u; bi < bn; ++bi) {
                        float32x4_t a = vld1q_f32(acc_buf[bi][r]);
                        a = vfmaq_f32(a, q0, vx0[bi]);
                        a = vfmaq_f32(a, q1, vx1[bi]);
                        a = vfmaq_f32(a, q2, vx2[bi]);
                        a = vfmaq_f32(a, q3, vx3[bi]);
                        vst1q_f32(acc_buf[bi][r], a);
                    }
                }
            }
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                const float cb = -centre * vaddvq_f32(vx_sum[bi]);
                float * y = out_128[bi] + tl * 16u;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    y[r] = vaddvq_f32(vld1q_f32(acc_buf[bi][r])) + cb;
                }
            }
        }
#else
        uint8_t q_tile[256];
        for (uint32_t tl = 0u; tl < 8u; ++tl) {
            const uint32_t nt_idx = nb * 8u + tl;
            const uint32_t * row_tiles = exp_trellis + (uint64_t) nt_idx * kt * tile_words;
            float y_loc[4][16];
            float xs_tot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            memset(y_loc, 0, sizeof(y_loc));
            for (uint32_t kti = 0u; kti < kt; ++kti) {
                const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                if (codebook == GGML_EXL3_CB_FITQ2) {
                    ggml_fitq2_decode_tile_u8(tile_u32, rate_x2, q_tile);
                } else {
                    ggml_fitq_decode_ring_u8(tile_u32, 256u, rate_x2, q_tile);
                }
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const float * xp = xh_ptrs[bi] + (size_t) kti * 16u;
                    float xs = 0.0f;
                    for (uint32_t c = 0u; c < 16u; ++c) xs += xp[c];
                    xs_tot[bi] += xs;
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        const uint8_t * qr = q_tile + r * 16u;
                        float s = 0.0f;
                        for (uint32_t c = 0u; c < 16u; ++c) s += (float) qr[c] * xp[c];
                        y_loc[bi][r] += s;
                    }
                }
            }
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                const float cb = -centre * xs_tot[bi];
                float * y = out_128[bi] + tl * 16u;
                for (uint32_t r = 0u; r < 16u; ++r) y[r] = y_loc[bi][r] + cb;
            }
        }
#endif
    } else {
        // EXL3 trellis (MUL24_INT8, MUL1, MCG, 3INST)
        const uint32_t nbits = 128u * rate_x2;
        uint32_t tw[65];

        for (uint32_t tl = 0u; tl < 8u; ++tl) {
            const uint32_t nt_idx = nb * 8u + tl;
            const uint32_t * row_tiles = exp_trellis + (uint64_t) nt_idx * kt * tile_words;

#if defined(__AVX512F__)
            if (codebook == GGML_EXL3_CB_MUL24_INT8 && tile_wmma) {
                // Fully vectorized 16-state extraction + MUL24_INT8 decode + live ZMM FMA (ZERO scalar state loops!).
                if (bn == 1u) {
                    const float * xh0 = xh_ptrs[0];
                    __m512 acc0  = _mm512_setzero_ps(), acc1  = _mm512_setzero_ps();
                    __m512 acc2  = _mm512_setzero_ps(), acc3  = _mm512_setzero_ps();
                    __m512 acc4  = _mm512_setzero_ps(), acc5  = _mm512_setzero_ps();
                    __m512 acc6  = _mm512_setzero_ps(), acc7  = _mm512_setzero_ps();
                    __m512 acc8  = _mm512_setzero_ps(), acc9  = _mm512_setzero_ps();
                    __m512 acc10 = _mm512_setzero_ps(), acc11 = _mm512_setzero_ps();
                    __m512 acc12 = _mm512_setzero_ps(), acc13 = _mm512_setzero_ps();
                    __m512 acc14 = _mm512_setzero_ps(), acc15 = _mm512_setzero_ps();

                    for (uint32_t kti = 0u; kti < kt; ++kti) {
                        const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                        __m512i vtw0 = _mm512_setzero_si512(), vtw1 = _mm512_setzero_si512();
                        if (tile_words <= 32u) {
                            vtw0 = exl3_avx512_load_lo16(tile_u32, tile_words);
                            vtw1 = exl3_avx512_load_hi16(tile_u32, tile_words);
                        } else {
                            memcpy(tw, tile_u32, (size_t) tile_words * sizeof(uint32_t));
                            tw[tile_words] = tile_u32[0];
                        }
                        const __m512 vx = _mm512_loadu_ps(xh0 + (size_t) kti * 16u);
                        #define EXL3_WMMA_FMA(RN, ACC) \
                            ACC = _mm512_fmadd_ps(exl3_avx512_mul24_wmma_row(tw, vtw0, vtw1, tile_words, rate_x2, nbits, (RN)), vx, ACC)
                        EXL3_WMMA_FMA( 0u, acc0);  EXL3_WMMA_FMA( 1u, acc1);
                        EXL3_WMMA_FMA( 2u, acc2);  EXL3_WMMA_FMA( 3u, acc3);
                        EXL3_WMMA_FMA( 4u, acc4);  EXL3_WMMA_FMA( 5u, acc5);
                        EXL3_WMMA_FMA( 6u, acc6);  EXL3_WMMA_FMA( 7u, acc7);
                        EXL3_WMMA_FMA( 8u, acc8);  EXL3_WMMA_FMA( 9u, acc9);
                        EXL3_WMMA_FMA(10u, acc10); EXL3_WMMA_FMA(11u, acc11);
                        EXL3_WMMA_FMA(12u, acc12); EXL3_WMMA_FMA(13u, acc13);
                        EXL3_WMMA_FMA(14u, acc14); EXL3_WMMA_FMA(15u, acc15);
                        #undef EXL3_WMMA_FMA
                    }
                    float * y = out_128[0] + tl * 16u;
                    y[ 0] = exl3_simd_hsum512(acc0)  * GGML_EXL3_INT8_GRID_STEP;
                    y[ 1] = exl3_simd_hsum512(acc1)  * GGML_EXL3_INT8_GRID_STEP;
                    y[ 2] = exl3_simd_hsum512(acc2)  * GGML_EXL3_INT8_GRID_STEP;
                    y[ 3] = exl3_simd_hsum512(acc3)  * GGML_EXL3_INT8_GRID_STEP;
                    y[ 4] = exl3_simd_hsum512(acc4)  * GGML_EXL3_INT8_GRID_STEP;
                    y[ 5] = exl3_simd_hsum512(acc5)  * GGML_EXL3_INT8_GRID_STEP;
                    y[ 6] = exl3_simd_hsum512(acc6)  * GGML_EXL3_INT8_GRID_STEP;
                    y[ 7] = exl3_simd_hsum512(acc7)  * GGML_EXL3_INT8_GRID_STEP;
                    y[ 8] = exl3_simd_hsum512(acc8)  * GGML_EXL3_INT8_GRID_STEP;
                    y[ 9] = exl3_simd_hsum512(acc9)  * GGML_EXL3_INT8_GRID_STEP;
                    y[10] = exl3_simd_hsum512(acc10) * GGML_EXL3_INT8_GRID_STEP;
                    y[11] = exl3_simd_hsum512(acc11) * GGML_EXL3_INT8_GRID_STEP;
                    y[12] = exl3_simd_hsum512(acc12) * GGML_EXL3_INT8_GRID_STEP;
                    y[13] = exl3_simd_hsum512(acc13) * GGML_EXL3_INT8_GRID_STEP;
                    y[14] = exl3_simd_hsum512(acc14) * GGML_EXL3_INT8_GRID_STEP;
                    y[15] = exl3_simd_hsum512(acc15) * GGML_EXL3_INT8_GRID_STEP;
                } else {
                    float acc_buf[4][16][16];
                    memset(acc_buf, 0, sizeof(acc_buf));
                    for (uint32_t kti = 0u; kti < kt; ++kti) {
                        const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                        __m512i vtw0 = _mm512_setzero_si512(), vtw1 = _mm512_setzero_si512();
                        if (tile_words <= 32u) {
                            vtw0 = exl3_avx512_load_lo16(tile_u32, tile_words);
                            vtw1 = exl3_avx512_load_hi16(tile_u32, tile_words);
                        } else {
                            memcpy(tw, tile_u32, (size_t) tile_words * sizeof(uint32_t));
                            tw[tile_words] = tile_u32[0];
                        }
                        __m512 vx[4];
                        for (uint32_t bi = 0u; bi < bn; ++bi) {
                            vx[bi] = _mm512_loadu_ps(xh_ptrs[bi] + (size_t) kti * 16u);
                        }
                        for (uint32_t rn = 0u; rn < 16u; ++rn) {
                            const __m512 vw = exl3_avx512_mul24_wmma_row(tw, vtw0, vtw1, tile_words, rate_x2, nbits, rn);
                            for (uint32_t bi = 0u; bi < bn; ++bi) {
                                _mm512_storeu_ps(acc_buf[bi][rn], _mm512_fmadd_ps(vw, vx[bi], _mm512_loadu_ps(acc_buf[bi][rn])));
                            }
                        }
                    }
                    for (uint32_t bi = 0u; bi < bn; ++bi) {
                        float * y = out_128[bi] + tl * 16u;
                        for (uint32_t rn = 0u; rn < 16u; ++rn) {
                            y[rn] = exl3_simd_hsum512(_mm512_loadu_ps(acc_buf[bi][rn])) * GGML_EXL3_INT8_GRID_STEP;
                        }
                    }
                }
                continue;
            }
#endif
            // General fast EXL3 path (handles MUL1, MCG, 3INST, and non-WMMA/non-AVX512 MUL24_INT8):
            float w_tile[16][16];
            float y_loc[4][16];
            memset(y_loc, 0, sizeof(y_loc));
            const bool is_int8 = (codebook == GGML_EXL3_CB_MUL24_INT8);
            const float mul1_a = (codebook == GGML_EXL3_CB_MUL1) ? ggml_fp16_to_fp32((ggml_fp16_t) 0x1eeeu) : 0.0f;
            const float mul1_b = (codebook == GGML_EXL3_CB_MUL1) ? ggml_fp16_to_fp32((ggml_fp16_t) 0xc931u) : 0.0f;

            for (uint32_t kti = 0u; kti < kt; ++kti) {
                const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                memcpy(tw, tile_u32, (size_t) tile_words * sizeof(uint32_t));
                tw[tile_words] = tile_u32[0];

                for (uint32_t t = 0u; t < 256u; ++t) {
                    const uint32_t lane = t >> 3;
                    const uint32_t j    = t & 7u;
                    const uint32_t rk   = tile_wmma ? (8u * (lane >> 4) + j) : ((lane & 3u) * 2u + (j & 1u) + 8u * ((j >> 1) & 1u));
                    const uint32_t rn   = tile_wmma ? (lane & 15u)           : ((lane >> 2) + 8u * (j >> 2));
                    const uint32_t st   = exl3_simd_state_nowrap(tw, t, rate_x2, nbits);
                    float w;
                    if (is_int8) {
                        const uint32_t px = st * 0x00DCD12Du;
                        const int32_t  bs = (int32_t) ((px & 255u) + ((px >> 8) & 255u) + ((px >> 16) & 255u) + (px >> 24));
                        w = (float) ((bs - 509) >> 2);
                    } else if (codebook == GGML_EXL3_CB_MUL1) {
                        const uint32_t px = st * 0x83DCD12Du;
                        const uint32_t bs = (px & 255u) + ((px >> 8) & 255u) + ((px >> 16) & 255u) + (px >> 24);
                        const float v = (1024.0f + (float) bs) * mul1_a + mul1_b;
                        w = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
                    } else {
                        w = ggml_exl3_codebook_f32(st, codebook);
                    }
                    w_tile[rn][rk] = w;
                }

#if defined(__AVX512F__)
                __m512 vx[4];
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    vx[bi] = _mm512_loadu_ps(xh_ptrs[bi] + (size_t) kti * 16u);
                }
                for (uint32_t rn = 0u; rn < 16u; ++rn) {
                    const __m512 vw = _mm512_loadu_ps(w_tile[rn]);
                    for (uint32_t bi = 0u; bi < bn; ++bi) {
                        y_loc[bi][rn] += exl3_simd_hsum512(_mm512_mul_ps(vw, vx[bi]));
                    }
                }
#elif defined(__AVX2__) && defined(__FMA__)
                __m256 vx_lo[4], vx_hi[4];
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const float * xp = xh_ptrs[bi] + (size_t) kti * 16u;
                    vx_lo[bi] = _mm256_loadu_ps(xp);
                    vx_hi[bi] = _mm256_loadu_ps(xp + 8u);
                }
                for (uint32_t rn = 0u; rn < 16u; ++rn) {
                    const __m256 vw_lo = _mm256_loadu_ps(w_tile[rn]);
                    const __m256 vw_hi = _mm256_loadu_ps(w_tile[rn] + 8u);
                    for (uint32_t bi = 0u; bi < bn; ++bi) {
                        __m256 s = _mm256_mul_ps(vw_lo, vx_lo[bi]);
                        s = _mm256_fmadd_ps(vw_hi, vx_hi[bi], s);
                        y_loc[bi][rn] += exl3_simd_hsum256(s);
                    }
                }
#elif defined(__ARM_NEON)
                float32x4_t vx0[4], vx1[4], vx2[4], vx3[4];
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const float * xp = xh_ptrs[bi] + (size_t) kti * 16u;
                    vx0[bi] = vld1q_f32(xp +  0u);
                    vx1[bi] = vld1q_f32(xp +  4u);
                    vx2[bi] = vld1q_f32(xp +  8u);
                    vx3[bi] = vld1q_f32(xp + 12u);
                }
                for (uint32_t rn = 0u; rn < 16u; ++rn) {
                    float32x4_t w0 = vld1q_f32(w_tile[rn] +  0u);
                    float32x4_t w1 = vld1q_f32(w_tile[rn] +  4u);
                    float32x4_t w2 = vld1q_f32(w_tile[rn] +  8u);
                    float32x4_t w3 = vld1q_f32(w_tile[rn] + 12u);
                    for (uint32_t bi = 0u; bi < bn; ++bi) {
                        float32x4_t s = vmulq_f32(w0, vx0[bi]);
                        s = vfmaq_f32(s, w1, vx1[bi]);
                        s = vfmaq_f32(s, w2, vx2[bi]);
                        s = vfmaq_f32(s, w3, vx3[bi]);
                        y_loc[bi][rn] += vaddvq_f32(s);
                    }
                }
#else
                for (uint32_t bi = 0u; bi < bn; ++bi) {
                    const float * xp = xh_ptrs[bi] + (size_t) kti * 16u;
                    for (uint32_t rn = 0u; rn < 16u; ++rn) {
                        float s = 0.0f;
                        for (uint32_t rk = 0u; rk < 16u; ++rk) s += w_tile[rn][rk] * xp[rk];
                        y_loc[bi][rn] += s;
                    }
                }
#endif
            }
            const float gstep = is_int8 ? GGML_EXL3_INT8_GRID_STEP : 1.0f;
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                float * y = out_128[bi] + tl * 16u;
                for (uint32_t rn = 0u; rn < 16u; ++rn) {
                    y[rn] = y_loc[bi][rn] * gstep;
                }
            }
        }
    }

    for (uint32_t bi = 0u; bi < bn; ++bi) {
        exl3_simd_postprocess_128(out_128[bi], rscale, svh, nb, rot_out);
    }
}

static void ggml_cpu_exl3_mul_mat_f32(
    const void  * src0_blob,
    size_t        src0_bytes,
    const float * src1,
    size_t        src1_nb1_f32,
    size_t        src1_nb2_f32,
    float       * dst,
    size_t        dst_nb1_f32,
    size_t        dst_nb2_f32,
    uint32_t      M_out,
    uint32_t      K_in,
    uint32_t      N_tok,
    uint32_t      ne12,
    uint32_t      r2,
    int           ith,
    int           nth) {
    ggml_exl3_header h;
    if (!ggml_exl3_parse_header(src0_blob, src0_bytes, &h)) {
        return;
    }
    const uint8_t * base = (const uint8_t *) src0_blob;
    const uint32_t kt       = h.padded_cols >> 4;
    const uint32_t n_blocks = (M_out + 127u) >> 7;
    const bool tile_wmma    = (h.flags & GGML_EXL3_FLAG_TILE_WMMA) != 0u;
    const uint32_t rot_in   = ggml_exl3_rot_in(h.flags);
    const uint32_t rot_out  = ggml_exl3_rot_out(h.flags);

    const uint32_t max_bn   = (N_tok >= 4u) ? 4u : ((N_tok >= 1u) ? N_tok : 1u);
    const uint32_t n_groups = (N_tok + max_bn - 1u) / max_bn;
    const size_t   xh_need  = (size_t) max_bn * h.padded_cols;

    float xh_stack[4096];
    float * xh_buf = (xh_need <= 4096u) ? xh_stack : (float *) malloc(xh_need * sizeof(float));
    if (!xh_buf) return;

    const uint64_t total_tasks = (uint64_t) ne12 * n_groups * n_blocks;
    const uint64_t t0 = (total_tasks * (uint64_t) ith) / (uint64_t) nth;
    const uint64_t t1 = (total_tasks * (uint64_t) (ith + 1)) / (uint64_t) nth;

    uint32_t last_b12 = UINT32_MAX, last_ng = UINT32_MAX, last_eid = UINT32_MAX;
    const float * xh_ptrs[4];
    float out_128[4][128];

    for (uint64_t task = t0; task < t1; ++task) {
        const uint32_t nb  = (uint32_t) (task % n_blocks);
        const uint64_t rem = task / n_blocks;
        const uint32_t ng  = (uint32_t) (rem % n_groups);
        const uint32_t b12 = (uint32_t) (rem / n_groups);
        const uint32_t n0  = ng * max_bn;
        const uint32_t bn  = (n0 + max_bn <= N_tok) ? max_bn : (N_tok - n0);
        const uint32_t b02 = (r2 > 0u) ? (b12 / r2) : 0u;
        const uint32_t eid = (b02 < h.n_experts) ? b02 : 0u;

        const uint32_t * exp_tr = NULL;
        uint32_t rate_x2 = 0u;
        exl3_simd_get_expert_trellis(base, &h, eid, &exp_tr, &rate_x2);

        const ggml_fp16_t * suh = (h.flags & GGML_EXL3_FLAG_HAS_SUH)
            ? (const ggml_fp16_t *) (base + h.suh_off) + (size_t) eid * h.padded_cols : NULL;
        const ggml_fp16_t * svh = (h.flags & GGML_EXL3_FLAG_HAS_SVH)
            ? (const ggml_fp16_t *) (base + h.svh_off) + (size_t) eid * h.padded_rows : NULL;
        const float * rscale = exl3_simd_get_rscale_ptr(base, &h, eid);

        if (b12 != last_b12 || ng != last_ng || eid != last_eid) {
            for (uint32_t bi = 0u; bi < bn; ++bi) {
                float * dst_xh = xh_buf + (size_t) bi * h.padded_cols;
                const float * x_row = src1 + (size_t) b12 * src1_nb2_f32 + (size_t) (n0 + bi) * src1_nb1_f32;
                exl3_simd_prepare_input_row(x_row, K_in, h.padded_cols, suh, rot_in, dst_xh);
                xh_ptrs[bi] = dst_xh;
            }
            last_b12 = b12;
            last_ng  = ng;
            last_eid = eid;
        }

        exl3_simd_dot_block128_batch(
            exp_tr, rate_x2, h.codebook, tile_wmma, kt, nb,
            xh_ptrs, bn, rscale, svh, rot_out, out_128);

        const uint32_t valid = (nb * 128u + 128u <= M_out) ? 128u : (M_out - nb * 128u);
        for (uint32_t bi = 0u; bi < bn; ++bi) {
            float * d_row = dst + (size_t) b12 * dst_nb2_f32 + (size_t) (n0 + bi) * dst_nb1_f32 + (size_t) nb * 128u;
            memcpy(d_row, out_128[bi], (size_t) valid * sizeof(float));
        }
    }

    if (xh_buf != xh_stack) free(xh_buf);
}

static void ggml_cpu_exl3_mul_mat_id_f32(
    const void    * src0_blob,
    size_t          src0_bytes,
    const float   * src1,
    uint32_t        src1_ne1,
    size_t          src1_nb1_f32,
    size_t          src1_nb2_f32,
    const int32_t * ids,
    size_t          ids_nb1_i32,
    float         * dst,
    size_t          dst_nb1_f32,
    size_t          dst_nb2_f32,
    uint32_t        M_out,
    uint32_t        K_in,
    uint32_t        n_experts,
    uint32_t        n_ids,
    uint32_t        n_tokens,
    int             ith,
    int             nth) {
    ggml_exl3_header h;
    if (!ggml_exl3_parse_header(src0_blob, src0_bytes, &h)) {
        return;
    }
    const uint8_t * base = (const uint8_t *) src0_blob;
    const uint32_t kt       = h.padded_cols >> 4;
    const uint32_t n_blocks = (M_out + 127u) >> 7;
    const bool tile_wmma    = (h.flags & GGML_EXL3_FLAG_TILE_WMMA) != 0u;
    const uint32_t rot_in   = ggml_exl3_rot_in(h.flags);
    const uint32_t rot_out  = ggml_exl3_rot_out(h.flags);

    float xh_stack[4096];
    float * xh = (h.padded_cols <= 4096u) ? xh_stack : (float *) malloc((size_t) h.padded_cols * sizeof(float));
    if (!xh) return;

    const uint64_t total_tasks = (uint64_t) n_tokens * n_ids * n_blocks;
    const uint64_t t0 = (total_tasks * (uint64_t) ith) / (uint64_t) nth;
    const uint64_t t1 = (total_tasks * (uint64_t) (ith + 1)) / (uint64_t) nth;

    uint32_t last_tok = UINT32_MAX, last_s1 = UINT32_MAX, last_eid = UINT32_MAX;
    const float * xh_ptrs[4] = { xh, NULL, NULL, NULL };
    float out_128[4][128];

    for (uint64_t task = t0; task < t1; ++task) {
        const uint32_t nb    = (uint32_t) (task % n_blocks);
        const uint64_t rem   = task / n_blocks;
        const uint32_t slot  = (uint32_t) (rem % n_ids);
        const uint32_t tok   = (uint32_t) (rem / n_ids);
        const int32_t  eid_i = ids[(size_t) tok * ids_nb1_i32 + slot];
        float * d_row = dst + (size_t) tok * dst_nb2_f32 + (size_t) slot * dst_nb1_f32 + (size_t) nb * 128u;
        const uint32_t valid = (nb * 128u + 128u <= M_out) ? 128u : (M_out - nb * 128u);

        if (eid_i < 0 || (uint32_t) eid_i >= n_experts || (uint32_t) eid_i >= h.n_experts) {
            memset(d_row, 0, (size_t) valid * sizeof(float));
            continue;
        }
        const uint32_t eid = (uint32_t) eid_i;
        const uint32_t * exp_tr = NULL;
        uint32_t rate_x2 = 0u;
        exl3_simd_get_expert_trellis(base, &h, eid, &exp_tr, &rate_x2);

        const ggml_fp16_t * suh = (h.flags & GGML_EXL3_FLAG_HAS_SUH)
            ? (const ggml_fp16_t *) (base + h.suh_off) + (size_t) eid * h.padded_cols : NULL;
        const ggml_fp16_t * svh = (h.flags & GGML_EXL3_FLAG_HAS_SVH)
            ? (const ggml_fp16_t *) (base + h.svh_off) + (size_t) eid * h.padded_rows : NULL;
        const float * rscale = exl3_simd_get_rscale_ptr(base, &h, eid);

        const uint32_t s1_row = (src1_ne1 == 1u) ? 0u : slot;
        if (tok != last_tok || s1_row != last_s1 || eid != last_eid) {
            const float * x_row = src1 + (size_t) tok * src1_nb2_f32 + (size_t) s1_row * src1_nb1_f32;
            exl3_simd_prepare_input_row(x_row, K_in, h.padded_cols, suh, rot_in, xh);
            last_tok = tok;
            last_s1  = s1_row;
            last_eid = eid;
        }

        exl3_simd_dot_block128_batch(
            exp_tr, rate_x2, h.codebook, tile_wmma, kt, nb,
            xh_ptrs, 1u, rscale, svh, rot_out, out_128);
        memcpy(d_row, out_128[0], (size_t) valid * sizeof(float));
    }

    if (xh != xh_stack) free(xh);
}
