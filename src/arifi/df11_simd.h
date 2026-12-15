#pragma once

// Arifi Engine v2 — Phase 1: DF11 Lossless BF16 SIMD Microkernel (AVX-512 / AVX2 / Scalar Oracle)
//
// Design laws (ARIFI-ENGINE-V2-ROADMAP.md):
//   1. Portable C++ scalar reference oracle stays intact and always callable for differential verification.
//   2. Runtime CPUID dispatch selects the highest verified ISA supported by both CPU and OS XSAVE state
//      (AVX-512F+BW+VL -> AVX2 -> Scalar), safe in both -march=native and portable -march=x86-64-v3 builds.
//   3. Branchless 4-stream 16-element unrolled decode:
//      With DF11_LMAX = 11, 4 symbols/stream consume at most 44 bits <= 57 bits available in
//      (load64_le(p) >> bit_off), eliminating ALL per-symbol refill branches and feeding 16 sign+mantissa
//      bytes + 16 decoded exponents straight into one AVX-512 (1 ZMM) or AVX2 (2 YMM) vector merge.
//   4. 0 bit error vs scalar oracle on every row length (aligned, unaligned, odd-dim, scale=1 & scale!=1).

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define ARIFI_DF11_X86_64 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#else
#define ARIFI_DF11_X86_64 0
#endif

namespace arifi_df11 {

enum simd_isa : int {
    ISA_SCALAR = 0,
    ISA_AVX2   = 1,
    ISA_AVX512 = 2,
};

inline const char * simd_isa_name(simd_isa isa) {
    switch (isa) {
        case ISA_AVX512: return "AVX-512";
        case ISA_AVX2:   return "AVX2";
        default:         return "SCALAR";
    }
}

namespace detail {

static inline uint64_t simd_load64_le(const uint8_t * p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline float bf16_to_f32_bits(uint16_t bf16) {
    const uint32_t u = (uint32_t) bf16 << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline void parse_streams(
    const uint8_t * row_ptr,
    size_t          row_len,
    bool            u8_slens,
    const uint8_t *& p0,
    const uint8_t *& p1,
    const uint8_t *& p2,
    const uint8_t *& p3
) {
    uint32_t slens[4];
    if (u8_slens) {
        const uint8_t * s8 = row_ptr + row_len;
        slens[0] = s8[0]; slens[1] = s8[1]; slens[2] = s8[2]; slens[3] = s8[3];
        p0 = s8 + 4;
    } else {
        uint16_t s16[4];
        std::memcpy(s16, row_ptr + row_len, sizeof(s16));
        slens[0] = s16[0]; slens[1] = s16[1]; slens[2] = s16[2]; slens[3] = s16[3];
        p0 = row_ptr + row_len + sizeof(s16);
    }
    p1 = p0 + slens[0];
    p2 = p1 + slens[1];
    p3 = p2 + slens[2];
}

// Macro ensures 100% inlining inside GCC/Clang __attribute__((target(...))) functions
// even on portable -march=x86-64-v3 builds (avoids GCC target-mismatch no-inline penalties).
#define ARIFI_DF11_DECODE_16_EXPS(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, pack0, pack1, pack2, pack3) \
    do {                                                                                                    \
        constexpr uint64_t _MASK = 2047u;                                                                   \
        uint64_t _w0, _w1, _w2, _w3;                                                                        \
        std::memcpy(&_w0, (p0), 8); _w0 >>= (bit0);                                                         \
        std::memcpy(&_w1, (p1), 8); _w1 >>= (bit1);                                                         \
        std::memcpy(&_w2, (p2), 8); _w2 >>= (bit2);                                                         \
        std::memcpy(&_w3, (p3), 8); _w3 >>= (bit3);                                                         \
        uint16_t _e0 = (lut)[_w0 & _MASK]; uint32_t _l0 = _e0 >> 8; _w0 >>= _l0; uint32_t _t0 = _l0;        \
        uint16_t _e1 = (lut)[_w1 & _MASK]; uint32_t _l1 = _e1 >> 8; _w1 >>= _l1; uint32_t _t1 = _l1;        \
        uint16_t _e2 = (lut)[_w2 & _MASK]; uint32_t _l2 = _e2 >> 8; _w2 >>= _l2; uint32_t _t2 = _l2;        \
        uint16_t _e3 = (lut)[_w3 & _MASK]; uint32_t _l3 = _e3 >> 8; _w3 >>= _l3; uint32_t _t3 = _l3;        \
        (pack0) = (uint32_t) (_e0 & 0xFFu)                                                                  \
                | ((uint32_t) (_e1 & 0xFFu) << 8)                                                           \
                | ((uint32_t) (_e2 & 0xFFu) << 16)                                                          \
                | ((uint32_t) (_e3 & 0xFFu) << 24);                                                         \
        _e0 = (lut)[_w0 & _MASK]; _l0 = _e0 >> 8; _w0 >>= _l0; _t0 += _l0;                                  \
        _e1 = (lut)[_w1 & _MASK]; _l1 = _e1 >> 8; _w1 >>= _l1; _t1 += _l1;                                  \
        _e2 = (lut)[_w2 & _MASK]; _l2 = _e2 >> 8; _w2 >>= _l2; _t2 += _l2;                                  \
        _e3 = (lut)[_w3 & _MASK]; _l3 = _e3 >> 8; _w3 >>= _l3; _t3 += _l3;                                  \
        (pack1) = (uint32_t) (_e0 & 0xFFu)                                                                  \
                | ((uint32_t) (_e1 & 0xFFu) << 8)                                                           \
                | ((uint32_t) (_e2 & 0xFFu) << 16)                                                          \
                | ((uint32_t) (_e3 & 0xFFu) << 24);                                                         \
        _e0 = (lut)[_w0 & _MASK]; _l0 = _e0 >> 8; _w0 >>= _l0; _t0 += _l0;                                  \
        _e1 = (lut)[_w1 & _MASK]; _l1 = _e1 >> 8; _w1 >>= _l1; _t1 += _l1;                                  \
        _e2 = (lut)[_w2 & _MASK]; _l2 = _e2 >> 8; _w2 >>= _l2; _t2 += _l2;                                  \
        _e3 = (lut)[_w3 & _MASK]; _l3 = _e3 >> 8; _w3 >>= _l3; _t3 += _l3;                                  \
        (pack2) = (uint32_t) (_e0 & 0xFFu)                                                                  \
                | ((uint32_t) (_e1 & 0xFFu) << 8)                                                           \
                | ((uint32_t) (_e2 & 0xFFu) << 16)                                                          \
                | ((uint32_t) (_e3 & 0xFFu) << 24);                                                         \
        _e0 = (lut)[_w0 & _MASK]; _l0 = _e0 >> 8; _t0 += _l0;                                               \
        _e1 = (lut)[_w1 & _MASK]; _l1 = _e1 >> 8; _t1 += _l1;                                               \
        _e2 = (lut)[_w2 & _MASK]; _l2 = _e2 >> 8; _t2 += _l2;                                               \
        _e3 = (lut)[_w3 & _MASK]; _l3 = _e3 >> 8; _t3 += _l3;                                               \
        (pack3) = (uint32_t) (_e0 & 0xFFu)                                                                  \
                | ((uint32_t) (_e1 & 0xFFu) << 8)                                                           \
                | ((uint32_t) (_e2 & 0xFFu) << 16)                                                          \
                | ((uint32_t) (_e3 & 0xFFu) << 24);                                                         \
        (bit0) += _t0; (p0) += ((bit0) >> 3); (bit0) &= 7u;                                                 \
        (bit1) += _t1; (p1) += ((bit1) >> 3); (bit1) &= 7u;                                                 \
        (bit2) += _t2; (p2) += ((bit2) >> 3); (bit2) &= 7u;                                                 \
        (bit3) += _t3; (p3) += ((bit3) >> 3); (bit3) &= 7u;                                                 \
    } while (0)

static inline void decode_tail_bf16(
    const uint16_t * lut,
    const uint8_t  * sm,
    size_t           i,
    size_t           row_len,
    uint16_t       * dst_bf16,
    const uint8_t  * ps[4],
    uint32_t         bits[4]
) {
    constexpr uint64_t MASK = 2047u;
    for (; i < row_len; ++i) {
        const int lane = (int) (i & 3u);
        const uint64_t w = simd_load64_le(ps[lane]) >> bits[lane];
        const uint16_t e = lut[w & MASK];
        const uint32_t l = e >> 8;
        bits[lane] += l;
        ps[lane]   += (bits[lane] >> 3);
        bits[lane] &= 7u;
        const uint8_t m = sm[i];
        dst_bf16[i] = (uint16_t) (((uint16_t) (m & 0x80u) << 8) | ((uint16_t) (e & 0xFFu) << 7) | (m & 0x7Fu));
    }
}

static inline void decode_tail_f32(
    const uint16_t * lut,
    const uint8_t  * sm,
    size_t           i,
    size_t           row_len,
    float          * dst_f32,
    float            scale,
    bool             do_scale,
    const uint8_t  * ps[4],
    uint32_t         bits[4]
) {
    constexpr uint64_t MASK = 2047u;
    for (; i < row_len; ++i) {
        const int lane = (int) (i & 3u);
        const uint64_t w = simd_load64_le(ps[lane]) >> bits[lane];
        const uint16_t e = lut[w & MASK];
        const uint32_t l = e >> 8;
        bits[lane] += l;
        ps[lane]   += (bits[lane] >> 3);
        bits[lane] &= 7u;
        const uint8_t m = sm[i];
        const uint16_t bf16 = (uint16_t) (((uint16_t) (m & 0x80u) << 8) | ((uint16_t) (e & 0xFFu) << 7) | (m & 0x7Fu));
        const float f = bf16_to_f32_bits(bf16);
        dst_f32[i] = do_scale ? (f * scale) : f;
    }
}

#if ARIFI_DF11_X86_64

#if defined(__GNUC__) || defined(__clang__)
#define ARIFI_DF11_TARGET_AVX2   __attribute__((noinline, target("avx2")))
#define ARIFI_DF11_TARGET_AVX512 __attribute__((noinline, target("avx512f,avx512bw,avx512vl")))
#else
#define ARIFI_DF11_TARGET_AVX2   __declspec(noinline)
#define ARIFI_DF11_TARGET_AVX512 __declspec(noinline)
#endif

static ARIFI_DF11_TARGET_AVX2 void decode_row_bf16_avx2(
    const uint16_t * lut,
    const uint8_t  * row_ptr,
    size_t           row_len,
    uint16_t       * dst_bf16,
    bool             u8_slens
) {
    const uint8_t * sm = row_ptr;
    const uint8_t * p0, * p1, * p2, * p3;
    parse_streams(row_ptr, row_len, u8_slens, p0, p1, p2, p3);
    uint32_t bit0 = 0, bit1 = 0, bit2 = 0, bit3 = 0;

    const __m256i v_m80 = _mm256_set1_epi16(0x0080);
    const __m256i v_m7f = _mm256_set1_epi16(0x007F);

    size_t i = 0;
    for (; i + 16 <= row_len; i += 16) {
        uint32_t pack0, pack1, pack2, pack3;
        ARIFI_DF11_DECODE_16_EXPS(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, pack0, pack1, pack2, pack3);

        const __m128i v_exp8 = _mm_set_epi32((int) pack3, (int) pack2, (int) pack1, (int) pack0);
        const __m128i v_sm8  = _mm_loadu_si128((const __m128i *) (sm + i));

        const __m256i sm16  = _mm256_cvtepu8_epi16(v_sm8);
        const __m256i exp16 = _mm256_cvtepu8_epi16(v_exp8);

        const __m256i sgn = _mm256_slli_epi16(_mm256_and_si256(sm16, v_m80), 8);
        const __m256i man = _mm256_and_si256(sm16, v_m7f);
        const __m256i eb  = _mm256_slli_epi16(exp16, 7);
        const __m256i out = _mm256_or_si256(_mm256_or_si256(sgn, eb), man);

        _mm256_storeu_si256((__m256i *) (dst_bf16 + i), out);
    }

    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_bf16(lut, sm, i, row_len, dst_bf16, ps, bits);
    }
}

static ARIFI_DF11_TARGET_AVX2 void decode_row_f32_avx2(
    const uint16_t * lut,
    const uint8_t  * row_ptr,
    size_t           row_len,
    float          * dst_f32,
    float            scale,
    bool             u8_slens
) {
    const uint8_t * sm = row_ptr;
    const uint8_t * p0, * p1, * p2, * p3;
    parse_streams(row_ptr, row_len, u8_slens, p0, p1, p2, p3);
    uint32_t bit0 = 0, bit1 = 0, bit2 = 0, bit3 = 0;

    const __m256i v_m80   = _mm256_set1_epi32(0x00000080);
    const __m256i v_m7f   = _mm256_set1_epi32(0x0000007F);
    const __m256  v_scale = _mm256_set1_ps(scale);
    const bool    do_scale = (scale != 1.0f);

    size_t i = 0;
    for (; i + 16 <= row_len; i += 16) {
        uint32_t pack0, pack1, pack2, pack3;
        ARIFI_DF11_DECODE_16_EXPS(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, pack0, pack1, pack2, pack3);

        const __m128i v_exp8 = _mm_set_epi32((int) pack3, (int) pack2, (int) pack1, (int) pack0);
        const __m128i v_sm8  = _mm_loadu_si128((const __m128i *) (sm + i));

        // Low 8 elements -> YMM
        const __m256i sm_lo  = _mm256_cvtepu8_epi32(v_sm8);
        const __m256i exp_lo = _mm256_cvtepu8_epi32(v_exp8);
        const __m256i b_lo   = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_slli_epi32(_mm256_and_si256(sm_lo, v_m80), 24),
                _mm256_slli_epi32(exp_lo, 23)),
            _mm256_slli_epi32(_mm256_and_si256(sm_lo, v_m7f), 16));
        __m256 f_lo = _mm256_castsi256_ps(b_lo);

        // High 8 elements -> YMM
        const __m256i sm_hi  = _mm256_cvtepu8_epi32(_mm_srli_si128(v_sm8, 8));
        const __m256i exp_hi = _mm256_cvtepu8_epi32(_mm_srli_si128(v_exp8, 8));
        const __m256i b_hi   = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_slli_epi32(_mm256_and_si256(sm_hi, v_m80), 24),
                _mm256_slli_epi32(exp_hi, 23)),
            _mm256_slli_epi32(_mm256_and_si256(sm_hi, v_m7f), 16));
        __m256 f_hi = _mm256_castsi256_ps(b_hi);

        if (do_scale) {
            f_lo = _mm256_mul_ps(f_lo, v_scale);
            f_hi = _mm256_mul_ps(f_hi, v_scale);
        }
        _mm256_storeu_ps(dst_f32 + i + 0, f_lo);
        _mm256_storeu_ps(dst_f32 + i + 8, f_hi);
    }

    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_f32(lut, sm, i, row_len, dst_f32, scale, do_scale, ps, bits);
    }
}

static ARIFI_DF11_TARGET_AVX512 void decode_row_bf16_avx512(
    const uint16_t * lut,
    const uint8_t  * row_ptr,
    size_t           row_len,
    uint16_t       * dst_bf16,
    bool             u8_slens
) {
    const uint8_t * sm = row_ptr;
    const uint8_t * p0, * p1, * p2, * p3;
    parse_streams(row_ptr, row_len, u8_slens, p0, p1, p2, p3);
    uint32_t bit0 = 0, bit1 = 0, bit2 = 0, bit3 = 0;

    // Use 256-bit EVEX VPTERNLOGD (AVX512VL+BW) to pack 16 BF16s in 1 instruction without ZMM clock penalty
    const __m256i v_m80 = _mm256_set1_epi16(0x0080);
    const __m256i v_m7f = _mm256_set1_epi16(0x007F);

    size_t i = 0;
    for (; i + 16 <= row_len; i += 16) {
        uint32_t pack0, pack1, pack2, pack3;
        ARIFI_DF11_DECODE_16_EXPS(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, pack0, pack1, pack2, pack3);

        const __m128i v_exp8 = _mm_set_epi32((int) pack3, (int) pack2, (int) pack1, (int) pack0);
        const __m128i v_sm8  = _mm_loadu_si128((const __m128i *) (sm + i));

        const __m256i sm16  = _mm256_cvtepu8_epi16(v_sm8);
        const __m256i exp16 = _mm256_cvtepu8_epi16(v_exp8);

        const __m256i sgn = _mm256_slli_epi16(_mm256_and_si256(sm16, v_m80), 8);
        const __m256i man = _mm256_and_si256(sm16, v_m7f);
        const __m256i eb  = _mm256_slli_epi16(exp16, 7);
        // 0xFE = A | B | C in one VPTERNLOGD instruction
        const __m256i out = _mm256_ternarylogic_epi32(sgn, eb, man, 0xFE);

        _mm256_storeu_si256((__m256i *) (dst_bf16 + i), out);
    }

    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_bf16(lut, sm, i, row_len, dst_bf16, ps, bits);
    }
}

static ARIFI_DF11_TARGET_AVX512 void decode_row_f32_avx512(
    const uint16_t * lut,
    const uint8_t  * row_ptr,
    size_t           row_len,
    float          * dst_f32,
    float            scale,
    bool             u8_slens
) {
    const uint8_t * sm = row_ptr;
    const uint8_t * p0, * p1, * p2, * p3;
    parse_streams(row_ptr, row_len, u8_slens, p0, p1, p2, p3);
    uint32_t bit0 = 0, bit1 = 0, bit2 = 0, bit3 = 0;

    const __m512i v_m80    = _mm512_set1_epi32(0x00000080);
    const __m512i v_m7f    = _mm512_set1_epi32(0x0000007F);
    const __m512  v_scale  = _mm512_set1_ps(scale);
    const bool    do_scale = (scale != 1.0f);

    size_t i = 0;
    for (; i + 16 <= row_len; i += 16) {
        uint32_t pack0, pack1, pack2, pack3;
        ARIFI_DF11_DECODE_16_EXPS(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, pack0, pack1, pack2, pack3);

        const __m128i v_exp8 = _mm_set_epi32((int) pack3, (int) pack2, (int) pack1, (int) pack0);
        const __m128i v_sm8  = _mm_loadu_si128((const __m128i *) (sm + i));

        const __m512i sm32  = _mm512_cvtepu8_epi32(v_sm8);
        const __m512i exp32 = _mm512_cvtepu8_epi32(v_exp8);

        const __m512i sgn  = _mm512_slli_epi32(_mm512_and_si512(sm32, v_m80), 24);
        const __m512i man  = _mm512_slli_epi32(_mm512_and_si512(sm32, v_m7f), 16);
        const __m512i eb   = _mm512_slli_epi32(exp32, 23);
        // 0xFE = A | B | C in one VPTERNLOGD instruction
        const __m512i bits = _mm512_ternarylogic_epi32(sgn, eb, man, 0xFE);

        __m512 fv = _mm512_castsi512_ps(bits);
        if (do_scale) {
            fv = _mm512_mul_ps(fv, v_scale);
        }
        _mm512_storeu_ps(dst_f32 + i, fv);
    }

    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_f32(lut, sm, i, row_len, dst_f32, scale, do_scale, ps, bits);
    }
}

static inline simd_isa detect_x86_isa() {
#if defined(_MSC_VER)
    int regs[4] = {};
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    if (max_leaf < 7) {
        return ISA_SCALAR;
    }
    __cpuid(regs, 1);
    const bool has_osxsave = (regs[2] & (1 << 27)) != 0;
    if (!has_osxsave) {
        return ISA_SCALAR;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    const bool os_ymm = (xcr0 & 0x06ull) == 0x06ull;
    const bool os_zmm = (xcr0 & 0xE6ull) == 0xE6ull;
    __cpuidex(regs, 7, 0);
    const bool has_avx2     = (regs[1] & (1 << 5)) != 0;
    const bool has_avx512f  = (regs[1] & (1 << 16)) != 0;
    const bool has_avx512bw = (regs[1] & (1 << 30)) != 0;
    const bool has_avx512vl = (regs[1] & (1 << 31)) != 0;
    if (os_zmm && has_avx512f && has_avx512bw && has_avx512vl) {
        return ISA_AVX512;
    }
    if (os_ymm && has_avx2) {
        return ISA_AVX2;
    }
    return ISA_SCALAR;
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")) {
        return ISA_AVX512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return ISA_AVX2;
    }
    return ISA_SCALAR;
#else
    return ISA_SCALAR;
#endif
}

#endif // ARIFI_DF11_X86_64

} // namespace detail

inline simd_isa active_isa() {
#if ARIFI_DF11_X86_64
    static const simd_isa cached = detail::detect_x86_isa();
    return cached;
#else
    return ISA_SCALAR;
#endif
}

inline bool isa_supported(simd_isa isa) {
    return (int) isa <= (int) active_isa();
}

} // namespace arifi_df11
