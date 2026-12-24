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
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#define ARIFI_DF11_X86_64 1
#define ARIFI_DF11_ARM64  0
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define ARIFI_DF11_X86_64 0
#define ARIFI_DF11_ARM64  1
#include <arm_neon.h>
#else
#define ARIFI_DF11_X86_64 0
#define ARIFI_DF11_ARM64  0
#endif

namespace arifi_df11 {

enum simd_isa : int {
    ISA_SCALAR = 0,
    ISA_AVX2   = 1,
    ISA_AVX512 = 2,
    ISA_NEON   = 3,
};

inline const char * simd_isa_name(simd_isa isa) {
    switch (isa) {
        case ISA_AVX512: return "AVX-512";
        case ISA_AVX2:   return "AVX2";
        case ISA_NEON:   return "NEON";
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

// Decode 4 consecutive symbols from a single bitstream into a packed 4-byte uint32_t.
// Decoding one stream at a time into an XMM register (followed by a single 1-cycle PSHUFB 4x4 byte transpose)
// cuts peak architectural GPR pressure from ~23 down to <=15 (eliminating GCC 16 x86-64 stack spills on Zen 4)
// while preserving full 4-stream out-of-order ILP across independent (p0..p3, bit0..bit3) chains.
#define ARIFI_DF11_DECODE_STREAM4(lut, p, bit, s_out)                                                       \
    do {                                                                                                    \
        constexpr uint64_t _MASK = 2047u;                                                                   \
        uint64_t _w;                                                                                        \
        std::memcpy(&_w, (p), 8);                                                                           \
        _w >>= (bit);                                                                                       \
        uint32_t _e = (lut)[_w & _MASK];                                                                    \
        uint32_t _s = _e & 0xFFu;                                                                           \
        _e >>= 8; _w >>= _e; (bit) += _e;                                                                   \
        _e = (lut)[_w & _MASK];                                                                             \
        _s |= (_e & 0xFFu) << 8;                                                                            \
        _e >>= 8; _w >>= _e; (bit) += _e;                                                                   \
        _e = (lut)[_w & _MASK];                                                                             \
        _s |= (_e & 0xFFu) << 16;                                                                           \
        _e >>= 8; _w >>= _e; (bit) += _e;                                                                   \
        _e = (lut)[_w & _MASK];                                                                             \
        _s |= (_e & 0xFFu) << 24;                                                                           \
        (bit) += (_e >> 8);                                                                                 \
        (p) += ((bit) >> 3);                                                                                \
        (bit) &= 7u;                                                                                        \
        (s_out) = _s;                                                                                       \
    } while (0)

#define ARIFI_DF11_DECODE_16_EXPS_XMM(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, v_tr, v_exp8_out)        \
    do {                                                                                                    \
        uint32_t _st;                                                                                       \
        ARIFI_DF11_DECODE_STREAM4(lut, p0, bit0, _st);                                                      \
        __m128i _vraw = _mm_cvtsi32_si128((int) _st);                                                       \
        ARIFI_DF11_DECODE_STREAM4(lut, p1, bit1, _st);                                                      \
        _vraw = _mm_insert_epi32(_vraw, (int) _st, 1);                                                      \
        ARIFI_DF11_DECODE_STREAM4(lut, p2, bit2, _st);                                                      \
        _vraw = _mm_insert_epi32(_vraw, (int) _st, 2);                                                      \
        ARIFI_DF11_DECODE_STREAM4(lut, p3, bit3, _st);                                                      \
        _vraw = _mm_insert_epi32(_vraw, (int) _st, 3);                                                      \
        (v_exp8_out) = _mm_shuffle_epi8(_vraw, (v_tr));                                                     \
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

#if defined(ARIFI_DF11_HAS_SPLIT_TU) && defined(_MSC_VER) && !defined(__clang__)
// Split-TU MSVC path: compiled in dedicated /arch:AVX2 and /arch:AVX512 translation units so
// zero VEX/EVEX instructions leak into baseline TUs while full AVX-512 EVEX codegen is enabled.
void decode_row_bf16_avx2(const uint16_t * lut, const uint8_t * row_ptr, size_t row_len, uint16_t * dst_bf16, bool u8_slens);
void decode_row_f32_avx2(const uint16_t * lut, const uint8_t * row_ptr, size_t row_len, float * dst_f32, float scale, bool u8_slens);
void decode_row_bf16_avx512(const uint16_t * lut, const uint8_t * row_ptr, size_t row_len, uint16_t * dst_bf16, bool u8_slens);
void decode_row_f32_avx512(const uint16_t * lut, const uint8_t * row_ptr, size_t row_len, float * dst_f32, float scale, bool u8_slens);
#else

#if defined(__GNUC__) || defined(__clang__)
#define ARIFI_DF11_TARGET_AVX2   __attribute__((noinline, target("avx2")))
#define ARIFI_DF11_TARGET_AVX512 __attribute__((noinline, target("avx512f,avx512bw,avx512vl")))
#else
#define ARIFI_DF11_TARGET_AVX2   __declspec(noinline)
#define ARIFI_DF11_TARGET_AVX512 __declspec(noinline)
#endif

#if !defined(ARIFI_DF11_ONLY_AVX512)
#if defined(ARIFI_DF11_BUILD_AVX2_TU)
void decode_row_bf16_avx2(
#else
static ARIFI_DF11_TARGET_AVX2 void decode_row_bf16_avx2(
#endif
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
    const __m128i v_tr  = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    const size_t n_blocks = row_len >> 4;
    const uint8_t * sm_cur = sm;
    uint16_t * dst_cur = dst_bf16;
    for (size_t blk = 0; blk < n_blocks; ++blk, sm_cur += 16, dst_cur += 16) {
        __m128i v_exp8;
        ARIFI_DF11_DECODE_16_EXPS_XMM(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, v_tr, v_exp8);

        const __m128i v_sm8 = _mm_loadu_si128((const __m128i *) sm_cur);

        const __m256i sm16  = _mm256_cvtepu8_epi16(v_sm8);
        const __m256i exp16 = _mm256_cvtepu8_epi16(v_exp8);

        const __m256i sgn = _mm256_slli_epi16(_mm256_and_si256(sm16, v_m80), 8);
        const __m256i man = _mm256_and_si256(sm16, v_m7f);
        const __m256i eb  = _mm256_slli_epi16(exp16, 7);
        const __m256i out = _mm256_or_si256(_mm256_or_si256(sgn, eb), man);

        _mm256_storeu_si256((__m256i *) dst_cur, out);
    }

    const size_t i = n_blocks << 4;
    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_bf16(lut, sm, i, row_len, dst_bf16, ps, bits);
    }
}

#if defined(ARIFI_DF11_BUILD_AVX2_TU)
void decode_row_f32_avx2(
#else
static ARIFI_DF11_TARGET_AVX2 void decode_row_f32_avx2(
#endif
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

    const __m256i v_m80    = _mm256_set1_epi32(0x00000080);
    const __m256i v_m7f    = _mm256_set1_epi32(0x0000007F);
    const __m256  v_scale  = _mm256_set1_ps(scale);
    const __m128i v_tr     = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const bool    do_scale = (scale != 1.0f);

    const size_t n_blocks = row_len >> 4;
    const uint8_t * sm_cur = sm;
    float * dst_cur = dst_f32;
    for (size_t blk = 0; blk < n_blocks; ++blk, sm_cur += 16, dst_cur += 16) {
        __m128i v_exp8;
        ARIFI_DF11_DECODE_16_EXPS_XMM(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, v_tr, v_exp8);

        const __m128i v_sm8 = _mm_loadu_si128((const __m128i *) sm_cur);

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
        _mm256_storeu_ps(dst_cur + 0, f_lo);
        _mm256_storeu_ps(dst_cur + 8, f_hi);
    }

    const size_t i = n_blocks << 4;
    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_f32(lut, sm, i, row_len, dst_f32, scale, do_scale, ps, bits);
    }
}
#endif // !defined(ARIFI_DF11_ONLY_AVX512)

#if !defined(ARIFI_DF11_ONLY_AVX2)
#if defined(ARIFI_DF11_BUILD_AVX512_TU)
void decode_row_bf16_avx512(
#else
static ARIFI_DF11_TARGET_AVX512 void decode_row_bf16_avx512(
#endif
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
    const __m128i v_tr  = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);

    const size_t n_blocks = row_len >> 4;
    const uint8_t * sm_cur = sm;
    uint16_t * dst_cur = dst_bf16;
    for (size_t blk = 0; blk < n_blocks; ++blk, sm_cur += 16, dst_cur += 16) {
        __m128i v_exp8;
        ARIFI_DF11_DECODE_16_EXPS_XMM(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, v_tr, v_exp8);

        const __m128i v_sm8 = _mm_loadu_si128((const __m128i *) sm_cur);

        const __m256i sm16  = _mm256_cvtepu8_epi16(v_sm8);
        const __m256i exp16 = _mm256_cvtepu8_epi16(v_exp8);

        const __m256i sgn = _mm256_slli_epi16(_mm256_and_si256(sm16, v_m80), 8);
        const __m256i man = _mm256_and_si256(sm16, v_m7f);
        const __m256i eb  = _mm256_slli_epi16(exp16, 7);
        // 0xFE = A | B | C in one VPTERNLOGD instruction
        const __m256i out = _mm256_ternarylogic_epi32(sgn, eb, man, 0xFE);

        _mm256_storeu_si256((__m256i *) dst_cur, out);
    }

    const size_t i = n_blocks << 4;
    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_bf16(lut, sm, i, row_len, dst_bf16, ps, bits);
    }
}

#if defined(ARIFI_DF11_BUILD_AVX512_TU)
void decode_row_f32_avx512(
#else
static ARIFI_DF11_TARGET_AVX512 void decode_row_f32_avx512(
#endif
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
    const __m128i v_tr     = _mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const bool    do_scale = (scale != 1.0f);

    const size_t n_blocks = row_len >> 4;
    const uint8_t * sm_cur = sm;
    float * dst_cur = dst_f32;
    for (size_t blk = 0; blk < n_blocks; ++blk, sm_cur += 16, dst_cur += 16) {
        __m128i v_exp8;
        ARIFI_DF11_DECODE_16_EXPS_XMM(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3, v_tr, v_exp8);

        const __m128i v_sm8 = _mm_loadu_si128((const __m128i *) sm_cur);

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
        _mm512_storeu_ps(dst_cur, fv);
    }

    const size_t i = n_blocks << 4;
    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_f32(lut, sm, i, row_len, dst_f32, scale, do_scale, ps, bits);
    }
}
#endif // !defined(ARIFI_DF11_ONLY_AVX2)
#endif // ARIFI_DF11_HAS_SPLIT_TU && _MSC_VER && !__clang__

static inline bool is_amd_zen4() {
    uint32_t eax = 0, ebx = 0, ecx = 0, edx = 0;
#if defined(_MSC_VER)
    int regs[4] = {};
    __cpuid(regs, 0);
    if (regs[0] < 1) { return false; }
    ebx = (uint32_t) regs[1];
    edx = (uint32_t) regs[3];
    ecx = (uint32_t) regs[2];
    if (ebx != 0x68747541u || edx != 0x69746e65u || ecx != 0x444d4163u) { // "AuthenticAMD"
        return false;
    }
    __cpuid(regs, 1);
    eax = (uint32_t) regs[0];
#elif defined(__GNUC__) || defined(__clang__)
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 1u) {
        return false;
    }
    if (ebx != 0x68747541u || edx != 0x69746e65u || ecx != 0x444d4163u) { // "AuthenticAMD"
        return false;
    }
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
#else
    return false;
#endif
    const uint32_t base_fam = (eax >> 8) & 0xFu;
    const uint32_t ext_fam  = (eax >> 20) & 0xFFu;
    const uint32_t family   = (base_fam == 0xFu) ? (base_fam + ext_fam) : base_fam;
    // AMD Family 0x19 = Zen 3 / Zen 4 (double-pumped 256-bit AVX-512 execution units: AVX2 edges AVX-512 by +4.5% on 7840HS).
    // AMD Family 0x1A+ = Zen 5+ (full native 512-bit datapath: AVX-512 wins).
    return family == 0x19u;
}

static inline simd_isa detect_x86_max_isa() {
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

static inline simd_isa select_x86_active_isa(simd_isa max_isa) {
    if (const char * env = std::getenv("ARIFI_DF11_ISA"); env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "scalar") == 0) { return ISA_SCALAR; }
        if (std::strcmp(env, "avx2")   == 0) { return (max_isa >= ISA_AVX2) ? ISA_AVX2 : max_isa; }
        if (std::strcmp(env, "avx512") == 0) { return (max_isa >= ISA_AVX512) ? ISA_AVX512 : max_isa; }
    }
    if (max_isa == ISA_AVX512 && is_amd_zen4()) {
        return ISA_AVX2;
    }
    return max_isa;
}

#endif // ARIFI_DF11_X86_64

#if ARIFI_DF11_ARM64

static inline uint8x16_t decode_16_exps_neon(
    const uint16_t * lut,
    const uint8_t *& p0, uint32_t & bit0,
    const uint8_t *& p1, uint32_t & bit1,
    const uint8_t *& p2, uint32_t & bit2,
    const uint8_t *& p3, uint32_t & bit3
) {
    uint32_t s0, s1, s2, s3;
    ARIFI_DF11_DECODE_STREAM4(lut, p0, bit0, s0);
    ARIFI_DF11_DECODE_STREAM4(lut, p1, bit1, s1);
    ARIFI_DF11_DECODE_STREAM4(lut, p2, bit2, s2);
    ARIFI_DF11_DECODE_STREAM4(lut, p3, bit3, s3);
    const uint32x4_t raw = { s0, s1, s2, s3 };
    static const uint8_t k_tr[16] = { 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15 };
    return vqtbl1q_u8(vreinterpretq_u8_u32(raw), vld1q_u8(k_tr));
}

static inline void decode_row_bf16_neon(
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

    const uint16x8_t v_m80 = vdupq_n_u16(0x0080u);
    const uint16x8_t v_m7f = vdupq_n_u16(0x007Fu);

    const size_t n_blocks = row_len >> 4;
    const uint8_t * sm_cur = sm;
    uint16_t * dst_cur = dst_bf16;
    for (size_t blk = 0; blk < n_blocks; ++blk, sm_cur += 16, dst_cur += 16) {
        const uint8x16_t v_exp8 = decode_16_exps_neon(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3);
        const uint8x16_t v_sm8  = vld1q_u8(sm_cur);

        const uint16x8_t sm_lo  = vmovl_u8(vget_low_u8(v_sm8));
        const uint16x8_t exp_lo = vmovl_u8(vget_low_u8(v_exp8));
        const uint16x8_t out_lo = vorrq_u16(
            vorrq_u16(vshlq_n_u16(vandq_u16(sm_lo, v_m80), 8), vshlq_n_u16(exp_lo, 7)),
            vandq_u16(sm_lo, v_m7f));

        const uint16x8_t sm_hi  = vmovl_u8(vget_high_u8(v_sm8));
        const uint16x8_t exp_hi = vmovl_u8(vget_high_u8(v_exp8));
        const uint16x8_t out_hi = vorrq_u16(
            vorrq_u16(vshlq_n_u16(vandq_u16(sm_hi, v_m80), 8), vshlq_n_u16(exp_hi, 7)),
            vandq_u16(sm_hi, v_m7f));

        vst1q_u16(dst_cur + 0, out_lo);
        vst1q_u16(dst_cur + 8, out_hi);
    }

    const size_t i = n_blocks << 4;
    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_bf16(lut, sm, i, row_len, dst_bf16, ps, bits);
    }
}

static inline void decode_row_f32_neon(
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

    const uint16x8_t v_m80    = vdupq_n_u16(0x0080u);
    const uint16x8_t v_m7f    = vdupq_n_u16(0x007Fu);
    const bool       do_scale = (scale != 1.0f);

    const size_t n_blocks = row_len >> 4;
    const uint8_t * sm_cur = sm;
    float * dst_cur = dst_f32;
    for (size_t blk = 0; blk < n_blocks; ++blk, sm_cur += 16, dst_cur += 16) {
        const uint8x16_t v_exp8 = decode_16_exps_neon(lut, p0, bit0, p1, bit1, p2, bit2, p3, bit3);
        const uint8x16_t v_sm8  = vld1q_u8(sm_cur);

        const uint16x8_t sm_lo  = vmovl_u8(vget_low_u8(v_sm8));
        const uint16x8_t exp_lo = vmovl_u8(vget_low_u8(v_exp8));
        const uint16x8_t b_lo   = vorrq_u16(
            vorrq_u16(vshlq_n_u16(vandq_u16(sm_lo, v_m80), 8), vshlq_n_u16(exp_lo, 7)),
            vandq_u16(sm_lo, v_m7f));

        const uint16x8_t sm_hi  = vmovl_u8(vget_high_u8(v_sm8));
        const uint16x8_t exp_hi = vmovl_u8(vget_high_u8(v_exp8));
        const uint16x8_t b_hi   = vorrq_u16(
            vorrq_u16(vshlq_n_u16(vandq_u16(sm_hi, v_m80), 8), vshlq_n_u16(exp_hi, 7)),
            vandq_u16(sm_hi, v_m7f));

        float32x4_t f0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(b_lo)),  16));
        float32x4_t f1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(b_lo)), 16));
        float32x4_t f2 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(b_hi)),  16));
        float32x4_t f3 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(b_hi)), 16));
        if (do_scale) {
            f0 = vmulq_n_f32(f0, scale);
            f1 = vmulq_n_f32(f1, scale);
            f2 = vmulq_n_f32(f2, scale);
            f3 = vmulq_n_f32(f3, scale);
        }
        vst1q_f32(dst_cur +  0, f0);
        vst1q_f32(dst_cur +  4, f1);
        vst1q_f32(dst_cur +  8, f2);
        vst1q_f32(dst_cur + 12, f3);
    }

    const size_t i = n_blocks << 4;
    if (i < row_len) {
        const uint8_t * ps[4] = { p0, p1, p2, p3 };
        uint32_t bits[4]      = { bit0, bit1, bit2, bit3 };
        decode_tail_f32(lut, sm, i, row_len, dst_f32, scale, do_scale, ps, bits);
    }
}

static inline simd_isa select_arm64_active_isa() {
    if (const char * env = std::getenv("ARIFI_DF11_ISA"); env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "scalar") == 0) { return ISA_SCALAR; }
        if (std::strcmp(env, "neon")   == 0) { return ISA_NEON; }
    }
    return ISA_NEON;
}

#endif // ARIFI_DF11_ARM64

} // namespace detail

inline simd_isa max_supported_isa() {
#if ARIFI_DF11_X86_64
    static const simd_isa cached = detail::detect_x86_max_isa();
    return cached;
#elif ARIFI_DF11_ARM64
    return ISA_NEON;
#else
    return ISA_SCALAR;
#endif
}

inline simd_isa active_isa() {
#if ARIFI_DF11_X86_64
    static const simd_isa cached = detail::select_x86_active_isa(max_supported_isa());
    return cached;
#elif ARIFI_DF11_ARM64
    static const simd_isa cached = detail::select_arm64_active_isa();
    return cached;
#else
    return ISA_SCALAR;
#endif
}

inline bool isa_supported(simd_isa isa) {
    if (isa == ISA_SCALAR) { return true; }
#if ARIFI_DF11_X86_64
    if (isa == ISA_AVX2 || isa == ISA_AVX512) {
        return (int) isa <= (int) max_supported_isa();
    }
    return false;
#elif ARIFI_DF11_ARM64
    return isa == ISA_NEON;
#else
    return false;
#endif
}

} // namespace arifi_df11
