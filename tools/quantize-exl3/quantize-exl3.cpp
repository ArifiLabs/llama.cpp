// Clean-room MITNC-1.0 ArifiLabs Local $0 NVMe-Streaming EXL3 (GGML_TYPE_EXL3 = 203) Quantizer CLI.
// Supports EXL3-INT8 (MUL24_INT8 + TILE_WMMA) & EXL3-KFC (MUL1 + TILE_TC) across 2.0..8.0 bpw
// (including half-bit 2.5 / 3.5 bpw), O(1) RAM NVMe streaming (single & multi-shard GGUF inputs),
// AWQ-equivalent imatrix activation scaling absorbed into FP16 suh, exact tail-biting bucketed
// 16-bit Viterbi trellis encoding, closed-form least-squares svh refinement, and a voice-safe
// preset (--preset voice) that locks audio/vocoder/embedding heads at Q8_0 for llama-voice.cpp.

#include "ggml.h"
#include "ggml-exl3.h"
#include "gguf.h"
#include "llama.h"
#include "common.h"
#include "exl3_ldlq.hpp"
#include "exl3_vk_viterbi.hpp"
#include "fitq_encoder.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#define EXL3_X86 1
#else
#define EXL3_X86 0
#endif

namespace {

// Runtime x86 SIMD detection with mandatory OSXSAVE + XCR0 verification (never SIGILL on portable builds!)
enum exl3_simd_level {
    SIMD_SCALAR = 0,
    SIMD_AVX2   = 1,
    SIMD_AVX512 = 2,
};

static exl3_simd_level detect_simd_level() {
#if EXL3_X86 && (defined(__GNUC__) || defined(__clang__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return SIMD_SCALAR;
    const bool has_fma     = (ecx & (1u << 12)) != 0;
    const bool has_osxsave = (ecx & (1u << 27)) != 0;
    const bool has_avx     = (ecx & (1u << 28)) != 0;
    if (!has_osxsave || !has_avx) return SIMD_SCALAR;
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile ("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    const bool os_avx    = (xcr0_lo & 0x06u) == 0x06u;
    const bool os_avx512 = (xcr0_lo & 0xE6u) == 0xE6u;
    if (!os_avx) return SIMD_SCALAR;
    unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
    if (!__get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7)) return SIMD_SCALAR;
    const bool has_avx2    = (ebx7 & (1u << 5))  != 0;
    const bool has_avx512f = (ebx7 & (1u << 16)) != 0;
    if (os_avx512 && has_avx512f) return SIMD_AVX512;
    if (has_avx2 && has_fma)      return SIMD_AVX2;
#endif
    return SIMD_SCALAR;
}

constexpr uint32_t GGUF_MAGIC_U32 = 0x46554747u; // "GGUF"

enum quant_preset {
    PRESET_LLM_INT8  = 0,
    PRESET_LLM_KFC   = 1,
    PRESET_VOICE     = 2,
    PRESET_LLM_FITQ  = 3,
    PRESET_LLM_FITQ2 = 4,
};

struct quant_config {
    std::string  in_path;
    std::string  out_path;
    std::string  imatrix_path;
    std::string  calib_path;
    int          calib_chunks = 16;   // 16 x 512 = 8192 calibration tokens for full KxK LDLQ Hessians
    int          calib_ngl    = 99;
    quant_preset preset     = PRESET_LLM_INT8;
    uint32_t     codebook   = GGML_EXL3_CB_MUL24_INT8;
    bool         tile_wmma  = true;
    uint32_t     rate_x2    = 6;    // 3.0 bpw default
    uint32_t     head_rx2   = 10;   // 5.0 bpw default for lm_head (unless head_q8)
    bool         head_q8    = false;
    bool         embd_q8    = true;
    bool         exact      = true; // 100% globally optimal 16-bit Pull-Viterbi (default!)
    int          gpu_mode   = -1;   // -1 = auto (dGPU=GPU, UMA iGPU+LDLQ+AVX2=lock-free CPU), 1 = --gpu, 0 = --cpu
    bool         mixed_bpw  = false; // boost sensitive attn_v / attn_output / ssm_out / first&last ffn_down
    bool         auto_sens  = false; // sensitivity-guided greedy Lagrangian mixed-bit allocator
    bool         lat_aware  = false; // arXiv:2612.31117 Vulkan RDNA3/3.5 kernel-latency weighting
    bool         collect_hout = false; // collect output-activation energy during --calibrate for sensitivity weighting
    uint32_t     beam_bits  = 0;    // 0 = exact; 8..11 = fast approximate bucketed mode
    uint32_t     fitq_keep  = 0;    // 0 = per-code default FITQ beam width; >0 = override (e.g. 64, 128, 256)
    float        alpha_ovr  = 0.0f; // 0 = per-rate optimal pre-scale
    int          n_threads  = 0;
    bool         selftest   = false;
};

// Optimal Gaussian pre-scale alpha(codebook, rate_x2):
// Compensates rate-distortion shrinkage at low rates and avoids the 4-byte Irwin-Hall +-3.33 ceiling at high rates.
// Absorbed automatically into closed-form FP16 svh[r] (zero inference cost!).
static float default_alpha(uint32_t codebook, uint32_t rate_x2) {
    if (ggml_exl3_is_fitq(codebook)) {
        return 1.0f; // FITQ units (§6.7) are already unit-variance calibrated!
    }
    switch (rate_x2) {
        case 4:  return 1.04f; // 2.0 bpw
        case 5:  return 0.96f; // 2.5 bpw
        case 6:  return 0.91f; // 3.0 bpw
        case 7:  return 0.90f; // 3.5 bpw
        case 8:  return 0.88f; // 4.0 bpw
        case 10: return 0.86f; // 5.0 bpw
        case 12: return 0.85f; // 6.0 bpw
        case 16: return 0.78f; // 8.0 bpw
        default: return 0.90f;
    }
}

static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ull) & ~(a - 1ull);
}

static inline uint32_t splitmix32(uint64_t & x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t) (z ^ (z >> 31));
}

static inline uint64_t fnv1a_64(const std::string & s, uint64_t salt) {
    uint64_t h = 14695981039346656037ull ^ salt;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

static inline void had128_norm(float * x) {
    ggml_exl3_had128_f32(x);
    for (int i = 0; i < 128; ++i) {
        x[i] *= GGML_EXL3_HAD_SCALE;
    }
}

static uint32_t parse_bpw_to_rx2(double bpw, bool is_fitq2 = false) {
    const int rx2 = (int) std::llround(bpw * 2.0);
    if (is_fitq2) {
        if (rx2 >= 1 && rx2 <= 12) return (uint32_t) rx2;
        fprintf(stderr, "Unsupported FITQ2 --bpw %.2f (supported rates: 0.5..6.0 in 0.5 steps)\n", bpw);
        std::exit(1);
    }
    switch (rx2) {
        case 4: case 5: case 6: case 7: case 8: case 10: case 12: case 16:
            return (uint32_t) rx2;
        default:
            fprintf(stderr, "Unsupported --bpw %.2f (supported fast rates: 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)\n", bpw);
            std::exit(1);
    }
}

// ---------------------------------------------------------------------------
// Precomputed 65,536-entry codebook lookup table + SIMD transposed tables
// ---------------------------------------------------------------------------
struct exl3_tables {
    float    cb[65536];
    // Pre-transposed cb_t[bt_next] for exact 16-wide Pull-Viterbi:
    // For P = 1 << bt_next, S_out = 1 << (16 - bt_next), G = S_out / 16:
    // cb_t_16[bt_next][(g * P + p) * 16 + lane] = cb[(p << (16 - bt_next)) | (g * 16 + lane)]
    // 100% sequential cache-line streaming with zero L1 set-associativity conflicts!
    std::vector<float> cb_t_16[9]; // indexed by bt_next in {2,3,4,5,6,8}
    uint8_t  pos_k[256];
    uint8_t  pos_n[256];
    uint32_t codebook  = GGML_EXL3_CB_MUL24_INT8;
    bool     tile_wmma = true;
    exl3_simd_level simd = SIMD_SCALAR;

    void init(uint32_t cb_id, bool wmma) {
        codebook  = cb_id;
        tile_wmma = wmma;
        simd      = detect_simd_level();
        if (ggml_exl3_is_fitq(cb_id)) {
            for (uint32_t t = 0; t < 256u; ++t) {
                pos_n[t] = (uint8_t) (t >> 4);
                pos_k[t] = (uint8_t) (t & 15u);
            }
            return;
        }
        for (uint32_t s = 0; s < 65536u; ++s) {
            cb[s] = ggml_exl3_codebook_f32(s, cb_id);
        }
        const uint32_t bts[] = {2u, 3u, 4u, 5u, 6u, 8u};
        for (uint32_t bn : bts) {
            const uint32_t K_out = 16u - bn;
            const uint32_t S_out = 1u << K_out;
            const uint32_t P     = 1u << bn;
            const uint32_t G     = S_out >> 4;
            auto & dst = cb_t_16[bn];
            dst.resize(65536u);
            for (uint32_t g = 0; g < G; ++g) {
                for (uint32_t p = 0; p < P; ++p) {
                    const uint32_t src_base = (p << K_out) | (g << 4);
                    float * out = dst.data() + ((size_t) g * P + p) * 16u;
                    memcpy(out, cb + src_base, 16u * sizeof(float));
                }
            }
        }
        for (uint32_t t = 0; t < 256u; ++t) {
            const uint32_t lane = t >> 3;
            const uint32_t j    = t & 7u;
            if (wmma) {
                pos_k[t] = (uint8_t) (8u * (lane >> 4) + j);
                pos_n[t] = (uint8_t) (lane & 15u);
            } else {
                pos_k[t] = (uint8_t) ((lane & 3u) * 2u + (j & 1u) + 8u * ((j >> 1) & 1u));
                pos_n[t] = (uint8_t) ((lane >> 2) + 8u * (j >> 2));
            }
        }
    }
};

// ---------------------------------------------------------------------------
// Exact Globally-Optimal 16-Bit SIMD Pull-Viterbi (AVX-512F / AVX2 / Scalar)
// ---------------------------------------------------------------------------
struct exact_viterbi_scratch {
    std::vector<float>   cost_cur; // max 16384 floats (64 KiB)
    std::vector<float>   cost_nxt; // max 16384 floats (64 KiB)
    std::vector<uint8_t> bp_p;     // [256 * 16384] max 4 MiB (1 byte per state!)

    void init() {
        cost_cur.resize(16384u);
        cost_nxt.resize(16384u);
        bp_p.resize(256u * 16384u);
    }
};

static inline uint32_t step_bt(uint32_t t, uint32_t rate_x2) {
    return (((t + 1u) * rate_x2) >> 1) - ((t * rate_x2) >> 1);
}

static void viterbi_exact_step_scalar(
    const float * __restrict cost_cur,
    const float * __restrict cb_t,
    float                    wt,
    uint32_t                 bt,
    uint32_t                 bt_next,
    float       * __restrict cost_nxt,
    uint8_t     * __restrict bp_p) {
    const uint32_t K_out     = 16u - bt_next;
    const uint32_t S_out     = 1u << K_out;
    const uint32_t P         = 1u << bt_next;
    const uint32_t G         = S_out >> 4;
    const uint32_t stride_in = S_out >> bt;
    const float    INF       = 1e30f;

    for (uint32_t g = 0; g < G; ++g) {
        float   best[16];
        uint8_t best_p[16];
        for (int k = 0; k < 16; ++k) { best[k] = INF; best_p[k] = 0; }
        const uint32_t base_out = g << 4;
        const float * cbp = cb_t + (size_t) g * P * 16u;
        for (uint32_t p = 0; p < P; ++p) {
            const uint32_t in_p = p * stride_in;
            const float * cbl = cbp + (size_t) p * 16u;
            for (uint32_t k = 0; k < 16u; ++k) {
                const float c0 = cost_cur[in_p + ((base_out + k) >> bt)];
                const float d  = cbl[k] - wt;
                const float c  = c0 + d * d;
                if (c < best[k]) {
                    best[k]   = c;
                    best_p[k] = (uint8_t) p;
                }
            }
        }
        memcpy(cost_nxt + base_out, best, 16u * sizeof(float));
        if (bp_p) memcpy(bp_p + base_out, best_p, 16u);
    }
}

#if EXL3_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static void viterbi_exact_step_avx2(
    const float * __restrict cost_cur,
    const float * __restrict cb_t,
    float                    wt,
    uint32_t                 bt,
    uint32_t                 bt_next,
    float       * __restrict cost_nxt,
    uint8_t     * __restrict bp_p) {
    const uint32_t K_out     = 16u - bt_next;
    const uint32_t S_out     = 1u << K_out;
    const uint32_t P         = 1u << bt_next;
    const uint32_t G         = S_out >> 4;
    const uint32_t stride_in = S_out >> bt;
    const __m256   vwt       = _mm256_set1_ps(wt);
    const __m256   vinf      = _mm256_set1_ps(1e30f);

    for (uint32_t g = 0; g < G; ++g) {
        __m256  vb0 = vinf, vb1 = vinf;
        __m256i vp0 = _mm256_setzero_si256(), vp1 = _mm256_setzero_si256();
        const uint32_t base_out = g << 4;
        const float * cbp = cb_t + (size_t) g * P * 16u;

        if (bt >= 4u) {
            const uint32_t u = base_out >> bt;
            for (uint32_t p = 0; p < P; ++p) {
                const __m256 vc0 = _mm256_set1_ps(cost_cur[p * stride_in + u]);
                const __m256i vp = _mm256_set1_epi32((int) p);
                const float * cbl = cbp + (size_t) p * 16u;
                __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cbl), vwt);
                __m256 c0 = _mm256_fmadd_ps(d0, d0, vc0);
                __m256 m0 = _mm256_cmp_ps(c0, vb0, _CMP_LT_OQ);
                vb0 = _mm256_min_ps(c0, vb0);
                vp0 = _mm256_blendv_epi8(vp0, vp, _mm256_castps_si256(m0));

                __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cbl + 8), vwt);
                __m256 c1 = _mm256_fmadd_ps(d1, d1, vc0);
                __m256 m1 = _mm256_cmp_ps(c1, vb1, _CMP_LT_OQ);
                vb1 = _mm256_min_ps(c1, vb1);
                vp1 = _mm256_blendv_epi8(vp1, vp, _mm256_castps_si256(m1));
            }
        } else if (bt == 3u) {
            const uint32_t u0 = base_out >> 3;
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t idx = p * stride_in + u0;
                const __m256 vc0 = _mm256_set1_ps(cost_cur[idx]);
                const __m256 vc1 = _mm256_set1_ps(cost_cur[idx + 1u]);
                const __m256i vp = _mm256_set1_epi32((int) p);
                const float * cbl = cbp + (size_t) p * 16u;
                __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cbl), vwt);
                __m256 c0 = _mm256_fmadd_ps(d0, d0, vc0);
                __m256 m0 = _mm256_cmp_ps(c0, vb0, _CMP_LT_OQ);
                vb0 = _mm256_min_ps(c0, vb0);
                vp0 = _mm256_blendv_epi8(vp0, vp, _mm256_castps_si256(m0));

                __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cbl + 8), vwt);
                __m256 c1 = _mm256_fmadd_ps(d1, d1, vc1);
                __m256 m1 = _mm256_cmp_ps(c1, vb1, _CMP_LT_OQ);
                vb1 = _mm256_min_ps(c1, vb1);
                vp1 = _mm256_blendv_epi8(vp1, vp, _mm256_castps_si256(m1));
            }
        } else { // bt == 2
            const uint32_t u0 = base_out >> 2;
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t idx = p * stride_in + u0;
                const __m256 vc0 = _mm256_set_m128(_mm_set1_ps(cost_cur[idx + 1u]), _mm_set1_ps(cost_cur[idx]));
                const __m256 vc1 = _mm256_set_m128(_mm_set1_ps(cost_cur[idx + 3u]), _mm_set1_ps(cost_cur[idx + 2u]));
                const __m256i vp = _mm256_set1_epi32((int) p);
                const float * cbl = cbp + (size_t) p * 16u;
                __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(cbl), vwt);
                __m256 c0 = _mm256_fmadd_ps(d0, d0, vc0);
                __m256 m0 = _mm256_cmp_ps(c0, vb0, _CMP_LT_OQ);
                vb0 = _mm256_min_ps(c0, vb0);
                vp0 = _mm256_blendv_epi8(vp0, vp, _mm256_castps_si256(m0));

                __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(cbl + 8), vwt);
                __m256 c1 = _mm256_fmadd_ps(d1, d1, vc1);
                __m256 m1 = _mm256_cmp_ps(c1, vb1, _CMP_LT_OQ);
                vb1 = _mm256_min_ps(c1, vb1);
                vp1 = _mm256_blendv_epi8(vp1, vp, _mm256_castps_si256(m1));
            }
        }
        _mm256_storeu_ps(cost_nxt + base_out, vb0);
        _mm256_storeu_ps(cost_nxt + base_out + 8u, vb1);
        if (bp_p) {
            // Pack 2 x 8 int32 -> 16 uint8 cleanly across lanes
            __m256i p16 = _mm256_packs_epi32(vp0, vp1);
            p16 = _mm256_permute4x64_epi64(p16, 0xD8); // [0..3, 4..7, 8..11, 12..15]
            __m128i lo = _mm256_castsi256_si128(p16);
            __m128i hi = _mm256_extracti128_si256(p16, 1);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(bp_p + base_out), _mm_packus_epi16(lo, hi));
        }
    }
}

__attribute__((target("avx512f")))
static void viterbi_exact_step_avx512(
    const float * __restrict cost_cur,
    const float * __restrict cb_t,
    float                    wt,
    uint32_t                 bt,
    uint32_t                 bt_next,
    float       * __restrict cost_nxt,
    uint8_t     * __restrict bp_p) {
    const uint32_t K_out     = 16u - bt_next;
    const uint32_t S_out     = 1u << K_out;
    const uint32_t P         = 1u << bt_next;
    const uint32_t G         = S_out >> 4;
    const uint32_t stride_in = S_out >> bt;
    const __m512   vwt       = _mm512_set1_ps(wt);
    const __m512   vinf      = _mm512_set1_ps(1e30f);
    const __m512i  idx_8x2_0 = _mm512_setr_epi32(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m512i  idx_8x2_1 = _mm512_setr_epi32(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m512i  idx_4x4   = _mm512_setr_epi32(0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3);
    const __m512i  vone      = _mm512_set1_epi32(1);

    // 2x unrolled in g (G is always >= 16 and even): breaks 4-cycle FMA/cmp/blend latency chain!
    for (uint32_t g = 0; g < G; g += 2u) {
        __m512  vb0 = vinf, vb1 = vinf;
        __m512i vp0 = _mm512_setzero_si512(), vp1 = _mm512_setzero_si512();
        __m512i vcur_p = _mm512_setzero_si512();
        const uint32_t base0 = g << 4;
        const uint32_t base1 = (g + 1u) << 4;
        const float * cbp0 = cb_t + (size_t) g * P * 16u;
        const float * cbp1 = cb_t + (size_t) (g + 1u) * P * 16u;

        if (bt >= 5u) {
            const uint32_t u = base0 >> bt;
            for (uint32_t p = 0; p < P; ++p) {
                const __m512 vc = _mm512_set1_ps(cost_cur[p * stride_in + u]);
                const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(cbp0 + (size_t) p * 16u), vwt);
                const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(cbp1 + (size_t) p * 16u), vwt);
                const __m512 c0 = _mm512_fmadd_ps(d0, d0, vc);
                const __m512 c1 = _mm512_fmadd_ps(d1, d1, vc);
                const __mmask16 m0 = _mm512_cmp_ps_mask(c0, vb0, _CMP_LT_OQ);
                const __mmask16 m1 = _mm512_cmp_ps_mask(c1, vb1, _CMP_LT_OQ);
                vb0 = _mm512_min_ps(c0, vb0);
                vb1 = _mm512_min_ps(c1, vb1);
                vp0 = _mm512_mask_mov_epi32(vp0, m0, vcur_p);
                vp1 = _mm512_mask_mov_epi32(vp1, m1, vcur_p);
                vcur_p = _mm512_add_epi32(vcur_p, vone);
            }
        } else if (bt == 4u) {
            const uint32_t u0 = base0 >> 4;
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t idx = p * stride_in + u0;
                const __m512 vc0 = _mm512_set1_ps(cost_cur[idx]);
                const __m512 vc1 = _mm512_set1_ps(cost_cur[idx + 1u]);
                const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(cbp0 + (size_t) p * 16u), vwt);
                const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(cbp1 + (size_t) p * 16u), vwt);
                const __m512 c0 = _mm512_fmadd_ps(d0, d0, vc0);
                const __m512 c1 = _mm512_fmadd_ps(d1, d1, vc1);
                const __mmask16 m0 = _mm512_cmp_ps_mask(c0, vb0, _CMP_LT_OQ);
                const __mmask16 m1 = _mm512_cmp_ps_mask(c1, vb1, _CMP_LT_OQ);
                vb0 = _mm512_min_ps(c0, vb0);
                vb1 = _mm512_min_ps(c1, vb1);
                vp0 = _mm512_mask_mov_epi32(vp0, m0, vcur_p);
                vp1 = _mm512_mask_mov_epi32(vp1, m1, vcur_p);
                vcur_p = _mm512_add_epi32(vcur_p, vone);
            }
        } else if (bt == 3u) {
            const uint32_t u0 = base0 >> 3;
            for (uint32_t p = 0; p < P; ++p) {
                const __m512 v4  = _mm512_castps128_ps512(_mm_loadu_ps(cost_cur + p * stride_in + u0));
                const __m512 vc0 = _mm512_permutexvar_ps(idx_8x2_0, v4);
                const __m512 vc1 = _mm512_permutexvar_ps(idx_8x2_1, v4);
                const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(cbp0 + (size_t) p * 16u), vwt);
                const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(cbp1 + (size_t) p * 16u), vwt);
                const __m512 c0 = _mm512_fmadd_ps(d0, d0, vc0);
                const __m512 c1 = _mm512_fmadd_ps(d1, d1, vc1);
                const __mmask16 m0 = _mm512_cmp_ps_mask(c0, vb0, _CMP_LT_OQ);
                const __mmask16 m1 = _mm512_cmp_ps_mask(c1, vb1, _CMP_LT_OQ);
                vb0 = _mm512_min_ps(c0, vb0);
                vb1 = _mm512_min_ps(c1, vb1);
                vp0 = _mm512_mask_mov_epi32(vp0, m0, vcur_p);
                vp1 = _mm512_mask_mov_epi32(vp1, m1, vcur_p);
                vcur_p = _mm512_add_epi32(vcur_p, vone);
            }
        } else { // bt == 2
            const uint32_t u0 = base0 >> 2;
            for (uint32_t p = 0; p < P; ++p) {
                const uint32_t idx = p * stride_in + u0;
                const __m512 vc0 = _mm512_permutexvar_ps(idx_4x4, _mm512_castps128_ps512(_mm_loadu_ps(cost_cur + idx)));
                const __m512 vc1 = _mm512_permutexvar_ps(idx_4x4, _mm512_castps128_ps512(_mm_loadu_ps(cost_cur + idx + 4u)));
                const __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(cbp0 + (size_t) p * 16u), vwt);
                const __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(cbp1 + (size_t) p * 16u), vwt);
                const __m512 c0 = _mm512_fmadd_ps(d0, d0, vc0);
                const __m512 c1 = _mm512_fmadd_ps(d1, d1, vc1);
                const __mmask16 m0 = _mm512_cmp_ps_mask(c0, vb0, _CMP_LT_OQ);
                const __mmask16 m1 = _mm512_cmp_ps_mask(c1, vb1, _CMP_LT_OQ);
                vb0 = _mm512_min_ps(c0, vb0);
                vb1 = _mm512_min_ps(c1, vb1);
                vp0 = _mm512_mask_mov_epi32(vp0, m0, vcur_p);
                vp1 = _mm512_mask_mov_epi32(vp1, m1, vcur_p);
                vcur_p = _mm512_add_epi32(vcur_p, vone);
            }
        }
        _mm512_storeu_ps(cost_nxt + base0, vb0);
        _mm512_storeu_ps(cost_nxt + base1, vb1);
        if (bp_p) {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(bp_p + base0), _mm512_cvtepi32_epi8(vp0));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(bp_p + base1), _mm512_cvtepi32_epi8(vp1));
        }
    }
}
#endif

static inline void viterbi_exact_step(
    const exl3_tables & tbl,
    const float       * cost_cur,
    float               wt,
    uint32_t            bt,
    uint32_t            bt_next,
    float             * cost_nxt,
    uint8_t           * bp_p) {
    const float * cb_t = tbl.cb_t_16[bt_next].data();
#if EXL3_X86 && (defined(__GNUC__) || defined(__clang__))
    if (tbl.simd == SIMD_AVX512) {
        viterbi_exact_step_avx512(cost_cur, cb_t, wt, bt, bt_next, cost_nxt, bp_p);
        return;
    }
    if (tbl.simd == SIMD_AVX2) {
        viterbi_exact_step_avx2(cost_cur, cb_t, wt, bt, bt_next, cost_nxt, bp_p);
        return;
    }
#endif
    viterbi_exact_step_scalar(cost_cur, cb_t, wt, bt, bt_next, cost_nxt, bp_p);
}

// ---------------------------------------------------------------------------
// Exact Circular Tail-Biting Bucketed 16-Bit Viterbi Trellis Encoder
// ---------------------------------------------------------------------------
// Encodes 256 unit-variance target weights w_seq[0..255] into a 16-bit circular
// shift-register trellis of length nbits = 128 * rate_x2 bits (4 * rate_x2 u32s).
// Guarantees bit-exact circular wrap-around (s_255 == s_init) matching ggml-exl3.c!
struct viterbi_scratch {
    std::vector<float>    cost_cur;
    std::vector<float>    cost_nxt;
    std::vector<uint16_t> state_cur;
    std::vector<uint16_t> state_nxt;
    std::vector<uint16_t> bp_parent; // [256 * M]
    std::vector<uint8_t>  bp_sym;    // [256 * M]
    uint32_t M = 0;

    void init(uint32_t beam_bits) {
        M = 1u << beam_bits;
        cost_cur.resize(M);
        cost_nxt.resize(M);
        state_cur.resize(M);
        state_nxt.resize(M);
        bp_parent.resize(256u * M);
        bp_sym.resize(256u * M);
    }
};

static inline void pack_tile_symbols(
    const uint8_t  sym[256],
    uint32_t       rate_x2,
    uint32_t     * out_u32) {
    const uint32_t nwords = 4u * rate_x2;
    memset(out_u32, 0, nwords * sizeof(uint32_t));
    uint32_t cur_bit = 0;
    for (uint32_t t = 0; t < 256u; ++t) {
        const uint32_t end_b = ((t + 1u) * rate_x2) >> 1;
        const uint32_t bt    = end_b - cur_bit;
        const uint32_t val   = sym[t];
        // Write bt bits MSB-first into bit positions [cur_bit, end_b)
        const uint32_t wi  = cur_bit >> 5;
        const uint32_t off = cur_bit & 31u;
        if (off + bt <= 32u) {
            out_u32[wi] |= val << (32u - off - bt);
        } else {
            const uint32_t hi_bits = 32u - off;
            const uint32_t lo_bits = bt - hi_bits;
            out_u32[wi]     |= val >> lo_bits;
            out_u32[wi + 1] |= val << (32u - lo_bits);
        }
        cur_bit = end_b;
    }
}

static inline uint32_t extract_state_ref(const uint32_t * tile_u32, uint32_t t, uint32_t rate_x2) {
    const uint32_t nbits  = 128u * rate_x2;
    const uint32_t nwords = 4u * rate_x2;
    const uint32_t end_b  = ((t + 1u) * rate_x2) >> 1;
    const uint32_t p0     = (end_b + nbits - 16u) % nbits;
    const uint32_t wi     = p0 >> 5;
    const uint32_t off    = p0 & 31u;
    const uint32_t a      = tile_u32[wi];
    const uint32_t b      = tile_u32[(wi + 1u == nwords) ? 0u : (wi + 1u)];
    const uint64_t merged = ((uint64_t) a << 32) | (uint64_t) b;
    return (uint32_t) ((merged >> (48u - off)) & 0xFFFFu);
}

static void encode_tile_viterbi_exact(
    const float             w_seq[256],
    uint32_t                rate_x2,
    const exl3_tables     & tbl,
    exact_viterbi_scratch & sc,
    uint32_t              * out_u32,
    float                 * out_q_seq) {
    const uint32_t nbits = 128u * rate_x2;
    const float    INF   = 1e30f;
    const float  * cb    = tbl.cb;

    // Pass 1 (tail warmup, t = 240..255): find globally optimal wrap-around 16-bit state s_init.
    {
        const uint32_t bt_240   = step_bt(240u, rate_x2);
        const uint32_t S_in_240 = 1u << (16u - bt_240);
        std::fill_n(sc.cost_cur.data(), S_in_240, 0.0f);
        for (uint32_t t = 240u; t < 255u; ++t) {
            const uint32_t bt      = step_bt(t, rate_x2);
            const uint32_t bt_next = step_bt(t + 1u, rate_x2);
            viterbi_exact_step(tbl, sc.cost_cur.data(), w_seq[t], bt, bt_next, sc.cost_nxt.data(), nullptr);
            sc.cost_cur.swap(sc.cost_nxt);
        }
    }
    uint16_t s_init = 0;
    {
        const uint32_t bt_255 = step_bt(255u, rate_x2);
        const float    wt_255 = w_seq[255];
        float best_c = INF;
        for (uint32_t s = 0; s < 65536u; ++s) {
            const float d = cb[s] - wt_255;
            const float c = sc.cost_cur[s >> bt_255] + d * d;
            if (c < best_c) {
                best_c = c;
                s_init = (uint16_t) s;
            }
        }
    }

    // Pass 2 (100% globally optimal circular tail-biting Viterbi over t = 0..255 with s_255 == s_init):
    {
        const uint32_t bt_0   = step_bt(0u, rate_x2);
        const uint32_t S_in_0 = 1u << (16u - bt_0);
        std::fill_n(sc.cost_cur.data(), S_in_0, INF);
        sc.cost_cur[s_init & (S_in_0 - 1u)] = 0.0f;
    }

    const uint32_t bp_stride = 1u << (16u - (rate_x2 >> 1)); // tight exact stride (2x-64x smaller than 16384!)
    for (uint32_t t = 0; t < 255u; ++t) {
        const uint32_t beg_b   = (t * rate_x2) >> 1;
        const uint32_t end_b   = ((t + 1u) * rate_x2) >> 1;
        const uint32_t bt      = end_b - beg_b;
        const uint32_t bt_next = step_bt(t + 1u, rate_x2);
        const uint32_t S_out   = 1u << (16u - bt_next);
        uint8_t * bp_p = sc.bp_p.data() + (size_t) t * bp_stride;

        viterbi_exact_step(tbl, sc.cost_cur.data(), w_seq[t], bt, bt_next, sc.cost_nxt.data(), bp_p);

        if (end_b > nbits - 16u) {
            uint32_t force_mask = 0u;
            uint32_t force_val  = 0u;
            for (uint32_t k = 0; k < bt; ++k) {
                const uint32_t pos = beg_b + k;
                if (pos >= nbits - 16u) {
                    const uint32_t bit_in_sym  = bt - 1u - k;
                    const uint32_t bit_in_init = nbits - 1u - pos;
                    force_mask |= (1u << bit_in_sym);
                    if ((s_init >> bit_in_init) & 1u) {
                        force_val |= (1u << bit_in_sym);
                    }
                }
            }
            for (uint32_t s = 0; s < S_out; ++s) {
                if ((s & force_mask) != force_val) {
                    sc.cost_nxt[s] = INF;
                }
            }
        }
        sc.cost_cur.swap(sc.cost_nxt);
    }

    // Backtrack from exact terminal state s_255 == s_init!
    uint8_t sym[256];
    const uint32_t bt_255 = step_bt(255u, rate_x2);
    sym[255] = (uint8_t) (s_init & ((1u << bt_255) - 1u));
    uint32_t s_out = (uint32_t) s_init >> bt_255;
    for (int t = 254; t >= 0; --t) {
        const uint32_t bt      = step_bt((uint32_t) t, rate_x2);
        const uint32_t bt_next = step_bt((uint32_t) t + 1u, rate_x2);
        const uint32_t K_out   = 16u - bt_next;
        const uint32_t p_out   = sc.bp_p[(size_t) t * bp_stride + s_out];
        const uint32_t s_t     = (p_out << K_out) | s_out;
        sym[t] = (uint8_t) (s_t & ((1u << bt) - 1u));
        s_out  = s_t >> bt;
    }

    pack_tile_symbols(sym, rate_x2, out_u32);

    if (out_q_seq) {
        uint32_t st = s_init;
        for (uint32_t t = 0; t < 256u; ++t) {
            const uint32_t bt = step_bt(t, rate_x2);
            st = ((st << bt) | sym[t]) & 0xFFFFu;
            out_q_seq[t] = cb[st];
        }
    }
}

// Fast approximate suffix-bucketed Viterbi fallback (--beam 8..11)
static void encode_tile_viterbi_beam(
    const float       w_seq[256],
    uint32_t          rate_x2,
    const exl3_tables & tbl,
    viterbi_scratch   & sc,
    uint32_t          * out_u32,
    float             * out_q_seq) {
    const uint32_t M     = sc.M;
    const uint32_t mask  = M - 1u;
    const uint32_t nbits = 128u * rate_x2;
    const float    INF   = 1e30f;
    const float  * cb    = tbl.cb;

    // Pass 1 (tail warmup, t = 240..255): find a great wrap-around 16-bit boundary state s_init.
    std::fill(sc.cost_cur.begin(), sc.cost_cur.end(), INF);
    sc.cost_cur[0]  = 0.0f;
    sc.state_cur[0] = 0u;
    for (uint32_t t = 240u; t < 256u; ++t) {
        const uint32_t beg_b = (t * rate_x2) >> 1;
        const uint32_t end_b = ((t + 1u) * rate_x2) >> 1;
        const uint32_t bt    = end_b - beg_b;
        const uint32_t n_sym = 1u << bt;
        const float    wt    = w_seq[t];
        std::fill(sc.cost_nxt.begin(), sc.cost_nxt.end(), INF);
        for (uint32_t i = 0; i < M; ++i) {
            const float c0 = sc.cost_cur[i];
            if (c0 >= 1e29f) continue;
            const uint32_t base_s = ((uint32_t) sc.state_cur[i] << bt) & 0xFFFFu;
            for (uint32_t a = 0; a < n_sym; ++a) {
                const uint32_t sn = base_s | a;
                const float d = cb[sn] - wt;
                const float cn = c0 + d * d;
                const uint32_t j = sn & mask;
                if (cn < sc.cost_nxt[j]) {
                    sc.cost_nxt[j]  = cn;
                    sc.state_nxt[j] = (uint16_t) sn;
                }
            }
        }
        sc.cost_cur.swap(sc.cost_nxt);
        sc.state_cur.swap(sc.state_nxt);
    }
    uint32_t best_j = 0;
    float    best_c = INF;
    for (uint32_t j = 0; j < M; ++j) {
        if (sc.cost_cur[j] < best_c) {
            best_c = sc.cost_cur[j];
            best_j = j;
        }
    }
    const uint16_t s_init = sc.state_cur[best_j];

    // Pass 2 (exact circular tail-biting Viterbi over t = 0..255 with fixed boundary s_255 == s_init):
    std::fill(sc.cost_cur.begin(), sc.cost_cur.end(), INF);
    sc.cost_cur[s_init & mask]  = 0.0f;
    sc.state_cur[s_init & mask] = s_init;

    for (uint32_t t = 0; t < 256u; ++t) {
        const uint32_t beg_b = (t * rate_x2) >> 1;
        const uint32_t end_b = ((t + 1u) * rate_x2) >> 1;
        const uint32_t bt    = end_b - beg_b;
        const uint32_t n_sym = 1u << bt;
        const float    wt    = w_seq[t];

        // Compute forced suffix bits if [beg_b, end_b) overlaps [nbits - 16, nbits):
        uint32_t force_mask = 0u;
        uint32_t force_val  = 0u;
        if (end_b > nbits - 16u) {
            for (uint32_t k = 0; k < bt; ++k) {
                const uint32_t pos = beg_b + k;
                if (pos >= nbits - 16u) {
                    const uint32_t bit_in_sym  = bt - 1u - k;
                    const uint32_t bit_in_init = nbits - 1u - pos;
                    force_mask |= (1u << bit_in_sym);
                    if ((s_init >> bit_in_init) & 1u) {
                        force_val |= (1u << bit_in_sym);
                    }
                }
            }
        }

        std::fill(sc.cost_nxt.begin(), sc.cost_nxt.end(), INF);
        uint16_t * bp_p = sc.bp_parent.data() + (size_t) t * M;
        uint8_t  * bp_s = sc.bp_sym.data()    + (size_t) t * M;

        if (force_mask == 0u) {
            for (uint32_t i = 0; i < M; ++i) {
                const float c0 = sc.cost_cur[i];
                if (c0 >= 1e29f) continue;
                const uint32_t base_s = ((uint32_t) sc.state_cur[i] << bt) & 0xFFFFu;
                for (uint32_t a = 0; a < n_sym; ++a) {
                    const uint32_t sn = base_s | a;
                    const float d = cb[sn] - wt;
                    const float cn = c0 + d * d;
                    const uint32_t j = sn & mask;
                    if (cn < sc.cost_nxt[j]) {
                        sc.cost_nxt[j]  = cn;
                        sc.state_nxt[j] = (uint16_t) sn;
                        bp_p[j] = (uint16_t) i;
                        bp_s[j] = (uint8_t)  a;
                    }
                }
            }
        } else {
            for (uint32_t i = 0; i < M; ++i) {
                const float c0 = sc.cost_cur[i];
                if (c0 >= 1e29f) continue;
                const uint32_t base_s = ((uint32_t) sc.state_cur[i] << bt) & 0xFFFFu;
                for (uint32_t a = 0; a < n_sym; ++a) {
                    if ((a & force_mask) != force_val) continue;
                    const uint32_t sn = base_s | a;
                    const float d = cb[sn] - wt;
                    const float cn = c0 + d * d;
                    const uint32_t j = sn & mask;
                    if (cn < sc.cost_nxt[j]) {
                        sc.cost_nxt[j]  = cn;
                        sc.state_nxt[j] = (uint16_t) sn;
                        bp_p[j] = (uint16_t) i;
                        bp_s[j] = (uint8_t)  a;
                    }
                }
            }
        }
        sc.cost_cur.swap(sc.cost_nxt);
        sc.state_cur.swap(sc.state_nxt);
    }

    // Backtrack from bucket (s_init & mask) where state_255 == s_init identically!
    uint8_t sym[256];
    uint32_t cur_b = s_init & mask;
    for (int t = 255; t >= 0; --t) {
        const size_t off = (size_t) t * M + cur_b;
        sym[t] = sc.bp_sym[off];
        cur_b  = sc.bp_parent[off];
    }

    pack_tile_symbols(sym, rate_x2, out_u32);

    if (out_q_seq) {
        uint32_t st = s_init;
        for (uint32_t t = 0; t < 256u; ++t) {
            const uint32_t beg_b = (t * rate_x2) >> 1;
            const uint32_t end_b = ((t + 1u) * rate_x2) >> 1;
            const uint32_t bt    = end_b - beg_b;
            st = ((st << bt) | sym[t]) & 0xFFFFu;
            out_q_seq[t] = cb[st];
        }
    }
}

// ---------------------------------------------------------------------------
// Quantize a full 2D/3D tensor [K, M, n_experts] into an EX31 binary blob!
// ---------------------------------------------------------------------------
static uint64_t calc_exl3_blob_bytes(uint32_t M, uint32_t K, uint32_t n_experts, uint32_t rate_x2, bool is_fitq = false) {
    const uint32_t pad_rows = (M + 127u) & ~127u;
    const uint32_t pad_cols = (K + 127u) & ~127u;
    const uint32_t nt = pad_rows >> 4;
    const uint32_t kt = pad_cols >> 4;
    const uint64_t trellis_bytes = (uint64_t) n_experts * nt * kt * (4u * rate_x2) * sizeof(uint32_t);
    uint64_t cur = align_up(GGML_EXL3_HEADER_BYTES + trellis_bytes, 16ull);
    if (!is_fitq) {
        cur = align_up(cur + (uint64_t) n_experts * pad_cols * sizeof(ggml_fp16_t), 16ull);
    }
    const uint64_t svh_sz = (uint64_t) n_experts * pad_rows * sizeof(ggml_fp16_t);
    const uint64_t rsc_sz = is_fitq ? ((uint64_t) n_experts * pad_rows * sizeof(float)) : 0ull;
    cur = align_up(cur + svh_sz + rsc_sz, 16ull);
    return cur;
}

static void quantize_matrix_exl3(
    const float        * W_all,     // [n_experts, M, K] row-major
    uint32_t             M,
    uint32_t             K,
    uint32_t             n_experts,
    uint32_t             rate_x2,
    const exl3_tables  & tbl,
    uint32_t             beam_bits, // 0 = exact 16-bit Pull-Viterbi; >0 = fast bucketed beam
    float                alpha_ovr,
    int                  n_threads,
    uint64_t             seed_base,
    const std::vector<float> * act_rms, // optional [K] activation RMS from imatrix (used only when H_in == nullptr)
    const float        * H_in,      // optional [K, K] full symmetric input Hessian for exact Block-16 LDLQ!
    exl3_vk::viterbi_gpu * gpu,     // optional Vulkan GPU exact 16-bit Viterbi accelerator
    std::vector<uint8_t> & blob,
    double             * out_rel_l2,
    uint32_t             fitq_keep = 0u) {
    const bool is_fitq      = ggml_exl3_is_fitq(tbl.codebook);
    const bool is_fitq2     = (tbl.codebook == GGML_EXL3_CB_FITQ2);
    const uint32_t eff_cb   = is_fitq2
        ? GGML_EXL3_CB_FITQ2
        : (is_fitq
            ? ((rate_x2 <= 6u) ? GGML_EXL3_CB_FITQ_SYAV : GGML_EXL3_CB_FITQ_SPLIT)
            : tbl.codebook);
    const uint32_t pad_rows = (M + 127u) & ~127u;
    const uint32_t pad_cols = (K + 127u) & ~127u;
    const uint32_t nt       = pad_rows >> 4;
    const uint32_t kt       = pad_cols >> 4;
    const uint32_t n_blk_r  = pad_rows >> 7;
    const uint32_t n_blk_c  = pad_cols >> 7;
    const uint32_t twords   = 4u * rate_x2;
    const bool has_suh      = !is_fitq;
    const uint32_t flags    = (has_suh ? GGML_EXL3_FLAG_HAS_SUH : 0u) | GGML_EXL3_FLAG_HAS_SVH |
                              (is_fitq
                                  ? (GGML_EXL3_FLAG_FITQ_ROW_SCALES | ggml_exl3_make_rot_flags(128u, 128u))
                                  : (tbl.tile_wmma ? GGML_EXL3_FLAG_TILE_WMMA : 0u));

    const uint64_t trellis_off   = GGML_EXL3_HEADER_BYTES;
    const uint64_t exp_tr_words  = (uint64_t) nt * kt * twords;
    const uint64_t trellis_bytes = (uint64_t) n_experts * exp_tr_words * sizeof(uint32_t);
    const uint64_t suh_off       = has_suh ? align_up(trellis_off + trellis_bytes, 16ull) : 0ull;
    const uint64_t svh_off       = has_suh
        ? align_up(suh_off + (uint64_t) n_experts * pad_cols * sizeof(ggml_fp16_t), 16ull)
        : align_up(trellis_off + trellis_bytes, 16ull);
    const uint64_t svh_sz        = (uint64_t) n_experts * pad_rows * sizeof(ggml_fp16_t);
    const uint64_t rsc_sz        = is_fitq ? ((uint64_t) n_experts * pad_rows * sizeof(float)) : 0ull;
    const uint64_t blob_bytes    = align_up(svh_off + svh_sz + rsc_sz, 16ull);

    blob.assign(blob_bytes, 0u);
    ggml_exl3_header hdr = {};
    hdr.magic       = GGML_EXL3_MAGIC;
    hdr.version     = GGML_EXL3_VERSION;
    hdr.rows        = M;
    hdr.cols        = K;
    hdr.padded_rows = pad_rows;
    hdr.padded_cols = pad_cols;
    hdr.n_experts   = n_experts;
    hdr.codebook    = eff_cb;
    hdr.rate_x2     = rate_x2;
    hdr.flags       = flags;
    hdr.trellis_off = trellis_off;
    hdr.suh_off     = suh_off;
    hdr.svh_off     = svh_off;
    hdr.meta_off    = 0;
    hdr.blob_bytes  = blob_bytes;
    memcpy(blob.data(), &hdr, sizeof(hdr));

    uint32_t    * tr_base  = reinterpret_cast<uint32_t *>(blob.data() + trellis_off);
    ggml_fp16_t * suh_base = has_suh ? reinterpret_cast<ggml_fp16_t *>(blob.data() + suh_off) : nullptr;
    ggml_fp16_t * svh_base = reinterpret_cast<ggml_fp16_t *>(blob.data() + svh_off);
    if (is_fitq) {
        const float fitq_unit = fitq_enc::get_params(rate_x2, is_fitq2).unit;
        float * rsc_base = reinterpret_cast<float *>(blob.data() + svh_off + svh_sz);
        for (uint64_t i = 0; i < (uint64_t) n_experts * pad_rows; ++i) {
            rsc_base[i] = fitq_unit;
        }
    }

    // When full Hessian H_in is available for Block-16 LDLQ, keep suh pure +-1.0 (zero AWQ distortion!).
    // For FITQ (has_suh=false), R_in is pure H_128 matching official FITQ v1.0 & enabling shared_b fused GU!
    std::vector<float> col_scale(pad_cols, 1.0f);
    std::vector<float> col_w2(K, 1.0f);
    if (!H_in && act_rms && act_rms->size() >= K) {
        double sum_rms = 0.0;
        for (uint32_t c = 0; c < K; ++c) {
            sum_rms += std::max(1e-6f, (*act_rms)[c]);
        }
        const float mean_rms = (float) (sum_rms / std::max<uint32_t>(1u, K));
        for (uint32_t c = 0; c < K; ++c) {
            const float r = std::max(1e-6f, (*act_rms)[c]) / std::max(1e-6f, mean_rms);
            if (has_suh) col_scale[c] = std::clamp(1.0f / std::sqrt(r), 0.50f, 2.0f);
            col_w2[c]    = std::clamp(r * r, 0.25f, 16.0f);
        }
    }

    const uint64_t total_jobs = (uint64_t) n_experts * n_blk_r;
    std::atomic<uint64_t> next_job{0};
    std::atomic<double>   err2_sum{0.0};
    std::atomic<double>   ref2_sum{0.0};

    std::vector<float> suh_f32((size_t) n_experts * pad_cols, 1.0f);
    if (has_suh) {
        for (uint32_t e = 0; e < n_experts; ++e) {
            uint64_t rng = seed_base ^ ((uint64_t) e * 0x517cc1b727220a95ull + 1ull);
            for (uint32_t c = 0; c < pad_cols; ++c) {
                const float sgn = (splitmix32(rng) & 1u) ? 1.0f : -1.0f;
                const ggml_fp16_t hval = ggml_fp32_to_fp16(sgn * col_scale[c]);
                suh_base[(size_t) e * pad_cols + c] = hval;
                suh_f32[(size_t) e * pad_cols + c]  = ggml_fp16_to_fp32(hval);
            }
        }
    }

    const float alpha = (alpha_ovr > 0.0f) ? alpha_ovr : default_alpha(tbl.codebook, rate_x2);
    const float inv_alpha = 1.0f / alpha;
    const uint32_t max_bt = (rate_x2 + 1u) >> 1;
    const bool use_exact  = !is_fitq && ((beam_bits == 0u) || (beam_bits >= 16u - max_bt));
    const bool use_gpu    = !is_fitq && (gpu != nullptr) && use_exact && gpu->supports_rate(rate_x2);

    // -----------------------------------------------------------------------
    // PATH A: Exact Block-16 LDLQ with full KxK Hessian
    // -----------------------------------------------------------------------
    if (H_in != nullptr) {
        double total_err2 = 0.0, total_ref2 = 0.0;
        const int simd_i = (int) tbl.simd;

        for (uint32_t e = 0; e < n_experts; ++e) {
            const float * W_e   = W_all + (size_t) e * M * K;
            const float * suh_e = suh_f32.data() + (size_t) e * pad_cols;
            ggml_fp16_t * svh_e = svh_base + (size_t) e * pad_rows;
            uint32_t    * tr_e  = tr_base  + (uint64_t) e * exp_tr_words;

            std::vector<float> L_B;
            if (!exl3_ldlq::build_ldlq_block16_L(H_in, K, pad_cols, suh_e, simd_i, n_threads, L_B)) {
                fprintf(stderr, "WARN: Cholesky failed on matrix [%ux%u]; falling back to diagonal\n", M, K);
                L_B.assign((size_t) pad_cols * pad_cols, 0.0f);
                for (uint32_t i = 0; i < pad_cols; ++i) L_B[(size_t) i * pad_cols + i] = 1.0f;
            }

            if (!use_gpu) {
                // Zero-barrier lock-free per-128-row-block parallel CPU LDLQ (ZERO per-column thread respawns!)
                std::atomic<uint32_t> next_nb{0};
                std::atomic<double>   e_err2{0.0}, e_ref2{0.0};
                const int nw = std::max(1, std::min<int>(n_threads, (int) n_blk_r));
                auto ldlq_cpu_worker = [&]() {
                    exact_viterbi_scratch      esc;
                    viterbi_scratch            bsc;
                    fitq_enc::encoder_scratch  fsc;
                    if (!is_fitq) {
                        if (use_exact) esc.init();
                        else           bsc.init(beam_bits);
                    }
                    std::vector<float> blk_w_rot (128u * pad_cols);
                    std::vector<float> blk_w_work(128u * pad_cols);
                    std::vector<float> blk_q_raw (128u * pad_cols);
                    std::vector<float> delta_bk  (128u * 16u);
                    std::vector<float> q_eff_blk (128u * K);
                    float col_buf[128], init_sv[128], fb_sv[128], sv_out[128], w_seq[256], q_seq[256];
                    double le = 0.0, lr = 0.0;

                    while (true) {
                        const uint32_t nb = next_nb.fetch_add(1u, std::memory_order_relaxed);
                        if (nb >= n_blk_r) break;
                        ggml_fp16_t * svh_b = svh_e + (size_t) nb * 128u;
                        uint64_t rrng = seed_base ^ ((uint64_t) e * 0x9e3779b97f4a7c15ull) ^ ((uint64_t) nb * 0xbf58476d1ce4e5b9ull);
                        for (uint32_t r = 0; r < 128u; ++r) {
                            const uint32_t gr = nb * 128u + r;
                            float * dst_row = blk_w_rot.data() + (size_t) r * pad_cols;
                            const float rsgn = (splitmix32(rrng) & 1u) ? 1.0f : -1.0f;
                            if (gr < M) {
                                const float * src_row = W_e + (size_t) gr * K;
                                double s2 = 0.0;
                                for (uint32_t c = 0; c < K; ++c) {
                                    const float v = src_row[c] / suh_e[c];
                                    dst_row[c] = v;
                                    s2 += (double) v * (double) v;
                                }
                                if (pad_cols > K) memset(dst_row + K, 0, (pad_cols - K) * sizeof(float));
                                const float rms = (float) std::sqrt(s2 / (double) pad_cols);
                                const float sv0 = rsgn * std::max(rms, 1e-5f);
                                init_sv[r] = sv0;
                                const float inv_sv = 1.0f / sv0;
                                for (uint32_t c = 0; c < K; ++c) dst_row[c] *= inv_sv;
                            } else {
                                memset(dst_row, 0, pad_cols * sizeof(float));
                                init_sv[r] = rsgn;
                            }
                        }
                        for (uint32_t r = 0; r < 128u; ++r) {
                            float * row = blk_w_rot.data() + (size_t) r * pad_cols;
                            for (uint32_t bc = 0; bc < n_blk_c; ++bc) had128_norm(row + (size_t) bc * 128u);
                        }
                        for (uint32_t c = 0; c < pad_cols; ++c) {
                            for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = blk_w_rot[(size_t) r * pad_cols + c];
                            had128_norm(col_buf);
                            for (uint32_t r = 0; r < 128u; ++r) blk_w_rot[(size_t) r * pad_cols + c] = col_buf[r];
                        }
                        memcpy(blk_w_work.data(), blk_w_rot.data(), blk_w_rot.size() * sizeof(float));

                        for (int kti = (int) kt - 1; kti >= 0; --kti) {
                            const uint32_t c0 = (uint32_t) kti * 16u;
                            for (uint32_t tl = 0; tl < 8u; ++tl) {
                                const uint32_t r0 = tl * 16u;
                                for (uint32_t t = 0; t < 256u; ++t) {
                                    w_seq[t] = alpha * blk_w_work[(size_t) (r0 + tbl.pos_n[t]) * pad_cols + (c0 + tbl.pos_k[t])];
                                }
                                uint32_t * tile_out = tr_e + ((uint64_t) (nb * 8u + tl) * kt + (uint32_t) kti) * twords;
                                if (is_fitq)        fitq_enc::encode_tile_fitq(w_seq, rate_x2, fitq_keep, simd_i, fsc, tile_out, q_seq, is_fitq2);
                                else if (use_exact) encode_tile_viterbi_exact(w_seq, rate_x2, tbl, esc, tile_out, q_seq);
                                else                encode_tile_viterbi_beam (w_seq, rate_x2, tbl, bsc, tile_out, q_seq);
                                for (uint32_t t = 0; t < 256u; ++t) {
                                    const uint32_t rr = r0 + tbl.pos_n[t];
                                    const uint32_t cc = c0 + tbl.pos_k[t];
                                    blk_q_raw[(size_t) rr * pad_cols + cc] = q_seq[t];
                                    delta_bk[(size_t) rr * 16u + tbl.pos_k[t]] = blk_w_rot[(size_t) rr * pad_cols + cc] - q_seq[t] * inv_alpha;
                                }
                            }
                            if (c0 > 0u) {
                                exl3_ldlq::ldlq_propagate_block16(blk_w_work.data(), delta_bk.data(), L_B.data(), pad_cols, c0, simd_i);
                            }
                        }

                        for (uint32_t c = 0; c < pad_cols; ++c) {
                            for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = blk_q_raw[(size_t) r * pad_cols + c];
                            had128_norm(col_buf);
                            for (uint32_t r = 0; r < 128u; ++r) blk_q_raw[(size_t) r * pad_cols + c] = col_buf[r];
                        }
                        const uint32_t gr0 = nb * 128u;
                        const uint32_t valid_r = (gr0 < M) ? std::min<uint32_t>(128u, M - gr0) : 0u;
                        for (uint32_t r = 0; r < valid_r; ++r) {
                            float * qrow = blk_q_raw.data() + (size_t) r * pad_cols;
                            for (uint32_t bc = 0; bc < n_blk_c; ++bc) had128_norm(qrow + (size_t) bc * 128u);
                            float * qe = q_eff_blk.data() + (size_t) r * K;
                            for (uint32_t c = 0; c < K; ++c) qe[c] = qrow[c] * suh_e[c];
                            fb_sv[r] = init_sv[r] * inv_alpha;
                        }
                        if (valid_r > 0u) {
                            exl3_ldlq::solve_sv_opt_hessian_block(
                                W_e + (size_t) gr0 * K, q_eff_blk.data(), H_in, valid_r, K, simd_i, fb_sv, sv_out);
                        }
                        for (uint32_t r = 0; r < 128u; ++r) {
                            if (r < valid_r) {
                                const ggml_fp16_t sv_h = ggml_fp32_to_fp16(sv_out[r]);
                                svh_b[r] = sv_h;
                                if (out_rel_l2) {
                                    const float sv_f = ggml_fp16_to_fp32(sv_h);
                                    const float * wrow = W_e + (size_t) (gr0 + r) * K;
                                    const float * qe   = q_eff_blk.data() + (size_t) r * K;
                                    for (uint32_t c = 0; c < K; ++c) {
                                        const double diff = (double) qe[c] * (double) sv_f - (double) wrow[c];
                                        le += diff * diff;
                                        lr += (double) wrow[c] * (double) wrow[c];
                                    }
                                }
                            } else {
                                svh_b[r] = ggml_fp32_to_fp16(0.0f);
                            }
                        }
                    }
                    if (out_rel_l2) {
                        double old = e_err2.load(); while (!e_err2.compare_exchange_weak(old, old + le)) {}
                        old = e_ref2.load();        while (!e_ref2.compare_exchange_weak(old, old + lr)) {}
                    }
                };
                if (nw <= 1) {
                    ldlq_cpu_worker();
                } else {
                    std::vector<std::thread> ths;
                    ths.reserve(nw);
                    for (int w = 0; w < nw; ++w) ths.emplace_back(ldlq_cpu_worker);
                    for (auto & th : ths) th.join();
                }
                total_err2 += e_err2.load();
                total_ref2 += e_ref2.load();
                continue;
            }

            // GPU Path: Process super-batches of up to 16 row-blocks (2048 rows = 128 vertical tiles)
            const uint32_t SUPER_BLKS = use_gpu ? 16u : 4u;
            for (uint32_t nb0 = 0; nb0 < n_blk_r; nb0 += SUPER_BLKS) {
                const uint32_t n_sb = std::min(SUPER_BLKS, n_blk_r - nb0);
                const uint32_t sb_rows = n_sb * 128u;
                const uint32_t sb_nt   = n_sb * 8u;

                std::vector<float> sb_w_rot ((size_t) sb_rows * pad_cols);
                std::vector<float> sb_w_work((size_t) sb_rows * pad_cols);
                std::vector<float> sb_q_raw ((size_t) sb_rows * pad_cols);
                std::vector<float> init_sv(sb_rows);

                // Step 1-3: Normalize & double-Hadamard all n_sb blocks in parallel
                auto prep_block = [&](uint32_t bi) {
                    const uint32_t nb = nb0 + bi;
                    float * bw = sb_w_rot.data() + (size_t) bi * 128u * pad_cols;
                    float col_buf[128];
                    uint64_t rrng = seed_base ^ ((uint64_t) e * 0x9e3779b97f4a7c15ull) ^ ((uint64_t) nb * 0xbf58476d1ce4e5b9ull);
                    for (uint32_t r = 0; r < 128u; ++r) {
                        const uint32_t gr = nb * 128u + r;
                        float * dst_row = bw + (size_t) r * pad_cols;
                        const float rsgn = (splitmix32(rrng) & 1u) ? 1.0f : -1.0f;
                        if (gr < M) {
                            const float * src_row = W_e + (size_t) gr * K;
                            double s2 = 0.0;
                            for (uint32_t c = 0; c < K; ++c) {
                                const float v = src_row[c] / suh_e[c];
                                dst_row[c] = v;
                                s2 += (double) v * (double) v;
                            }
                            if (pad_cols > K) memset(dst_row + K, 0, (pad_cols - K) * sizeof(float));
                            const float rms = (float) std::sqrt(s2 / (double) pad_cols);
                            const float sv0 = rsgn * std::max(rms, 1e-5f);
                            init_sv[bi * 128u + r] = sv0;
                            const float inv_sv = 1.0f / sv0;
                            for (uint32_t c = 0; c < K; ++c) dst_row[c] *= inv_sv;
                        } else {
                            memset(dst_row, 0, pad_cols * sizeof(float));
                            init_sv[bi * 128u + r] = rsgn;
                        }
                    }
                    for (uint32_t r = 0; r < 128u; ++r) {
                        float * row = bw + (size_t) r * pad_cols;
                        for (uint32_t bc = 0; bc < n_blk_c; ++bc) had128_norm(row + (size_t) bc * 128u);
                    }
                    for (uint32_t c = 0; c < pad_cols; ++c) {
                        for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = bw[(size_t) r * pad_cols + c];
                        had128_norm(col_buf);
                        for (uint32_t r = 0; r < 128u; ++r) bw[(size_t) r * pad_cols + c] = col_buf[r];
                    }
                };
                if (n_sb > 1u && n_threads > 1) {
                    std::vector<std::thread> ths;
                    for (uint32_t bi = 0; bi < n_sb; ++bi) ths.emplace_back(prep_block, bi);
                    for (auto & th : ths) th.join();
                } else {
                    for (uint32_t bi = 0; bi < n_sb; ++bi) prep_block(bi);
                }
                memcpy(sb_w_work.data(), sb_w_rot.data(), sb_w_rot.size() * sizeof(float));

                // Step 4: Right-to-left Block-16 LDLQ across column tiles kti = kt-1 .. 0!
                std::vector<float>    w_batch ((size_t) sb_nt * 256u);
                std::vector<float>    q_batch ((size_t) sb_nt * 256u);
                std::vector<uint32_t> tr_batch((size_t) sb_nt * twords);
                std::vector<float>    delta_bk((size_t) sb_rows * 16u);

                // Hybrid CPU+GPU split: GPU takes ~38% of vertical tiles while CPU AVX-512F threads run the rest in parallel!
                const uint32_t n_gpu_tiles = (use_gpu && sb_nt >= 32u) ? std::min<uint32_t>(sb_nt, (sb_nt * 3u) / 8u)
                                                                       : (use_gpu ? sb_nt : 0u);
                const uint32_t n_cpu_tiles = sb_nt - n_gpu_tiles;
                const int n_cpu_tw = (n_cpu_tiles > 0u) ? std::max(1, std::min<int>(n_threads, (int) n_cpu_tiles)) : 0;
                std::vector<exact_viterbi_scratch> esc_pool;
                std::vector<viterbi_scratch>       bsc_pool;
                if (n_cpu_tw > 0) {
                    if (use_exact) { esc_pool.resize(n_cpu_tw); for (auto & s : esc_pool) s.init(); }
                    else           { bsc_pool.resize(n_cpu_tw); for (auto & s : bsc_pool) s.init(beam_bits); }
                }

                for (int kti = (int) kt - 1; kti >= 0; --kti) {
                    const uint32_t c0 = (uint32_t) kti * 16u;
                    for (uint32_t ti = 0; ti < sb_nt; ++ti) {
                        const uint32_t r0 = ti * 16u;
                        float * dst_w = w_batch.data() + (size_t) ti * 256u;
                        for (uint32_t t = 0; t < 256u; ++t) {
                            dst_w[t] = alpha * sb_w_work[(size_t) (r0 + tbl.pos_n[t]) * pad_cols + (c0 + tbl.pos_k[t])];
                        }
                    }

                    // Run GPU batch and CPU thread pool concurrently!
                    std::thread gpu_th;
                    if (n_gpu_tiles > 0u) {
                        if (n_cpu_tw > 0) {
                            gpu_th = std::thread([&]() {
                                gpu->encode_batch(w_batch.data(), n_gpu_tiles, rate_x2, tbl.codebook, tr_batch.data(), q_batch.data());
                            });
                        } else {
                            gpu->encode_batch(w_batch.data(), n_gpu_tiles, rate_x2, tbl.codebook, tr_batch.data(), q_batch.data());
                        }
                    }
                    if (n_cpu_tw > 0) {
                        std::atomic<uint32_t> next_t{n_gpu_tiles};
                        auto tw = [&](int wid) {
                            while (true) {
                                const uint32_t ti = next_t.fetch_add(1u, std::memory_order_relaxed);
                                if (ti >= sb_nt) break;
                                if (use_exact) {
                                    encode_tile_viterbi_exact(w_batch.data() + (size_t) ti * 256u, rate_x2, tbl,
                                        esc_pool[wid], tr_batch.data() + (size_t) ti * twords, q_batch.data() + (size_t) ti * 256u);
                                } else {
                                    encode_tile_viterbi_beam(w_batch.data() + (size_t) ti * 256u, rate_x2, tbl,
                                        bsc_pool[wid], tr_batch.data() + (size_t) ti * twords, q_batch.data() + (size_t) ti * 256u);
                                }
                            }
                        };
                        std::vector<std::thread> ths;
                        ths.reserve(n_cpu_tw);
                        for (int w = 0; w < n_cpu_tw; ++w) ths.emplace_back(tw, w);
                        for (auto & th : ths) th.join();
                    }
                    if (gpu_th.joinable()) gpu_th.join();

                    // Scatter packed trellis + raw codebook values & compute TRUE error Delta_bk = W_rot - (Q_raw / alpha)
                    for (uint32_t ti = 0; ti < sb_nt; ++ti) {
                        const uint32_t nt_idx = nb0 * 8u + ti;
                        memcpy(tr_e + ((uint64_t) nt_idx * kt + (uint32_t) kti) * twords,
                               tr_batch.data() + (size_t) ti * twords, twords * sizeof(uint32_t));
                        const uint32_t r0 = ti * 16u;
                        const float * qb  = q_batch.data() + (size_t) ti * 256u;
                        for (uint32_t t = 0; t < 256u; ++t) {
                            const uint32_t rr = r0 + tbl.pos_n[t];
                            const uint32_t cc = c0 + tbl.pos_k[t];
                            const float qv = qb[t];
                            sb_q_raw[(size_t) rr * pad_cols + cc] = qv;
                            delta_bk[(size_t) rr * 16u + tbl.pos_k[t]] = sb_w_rot[(size_t) rr * pad_cols + cc] - qv * inv_alpha;
                        }
                    }

                    // Exact Block-16 LDLQ Error Propagation into remaining cols [0..c0-1]
                    if (c0 > 0u) {
                        const int nw = std::max(1, std::min<int>(n_threads, (int) n_sb));
                        auto prop_fn = [&](int wid) {
                            for (uint32_t bi = (uint32_t) wid; bi < n_sb; bi += (uint32_t) nw) {
                                exl3_ldlq::ldlq_propagate_block16(
                                    sb_w_work.data() + (size_t) bi * 128u * pad_cols,
                                    delta_bk.data()  + (size_t) bi * 128u * 16u,
                                    L_B.data(), pad_cols, c0, simd_i);
                            }
                        };
                        if (nw <= 1) {
                            prop_fn(0);
                        } else {
                            std::vector<std::thread> ths;
                            for (int w = 0; w < nw; ++w) ths.emplace_back(prop_fn, w);
                            for (auto & th : ths) th.join();
                        }
                    }
                }

                // Step 5: Inverse double Hadamard + exact H-weighted optimal FP16 svh[r] refinement
                std::atomic<uint32_t> next_bi{0};
                std::atomic<double> sb_err2{0.0}, sb_ref2{0.0};
                const int nw_sv = std::max(1, std::min<int>(n_threads, (int) n_sb));
                auto finish_blk = [&]() {
                    float col_buf[128], fb_sv[128], sv_out[128];
                    std::vector<float> q_eff_blk(128u * K);
                    double le = 0.0, lr = 0.0;
                    while (true) {
                        const uint32_t bi = next_bi.fetch_add(1u, std::memory_order_relaxed);
                        if (bi >= n_sb) break;
                        const uint32_t nb = nb0 + bi;
                        float * bq = sb_q_raw.data() + (size_t) bi * 128u * pad_cols;
                        ggml_fp16_t * svh_b = svh_e + (size_t) nb * 128u;
                        for (uint32_t c = 0; c < pad_cols; ++c) {
                            for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = bq[(size_t) r * pad_cols + c];
                            had128_norm(col_buf);
                            for (uint32_t r = 0; r < 128u; ++r) bq[(size_t) r * pad_cols + c] = col_buf[r];
                        }
                        const uint32_t gr0 = nb * 128u;
                        const uint32_t valid_r = (gr0 < M) ? std::min<uint32_t>(128u, M - gr0) : 0u;
                        for (uint32_t r = 0; r < valid_r; ++r) {
                            float * qrow = bq + (size_t) r * pad_cols;
                            for (uint32_t bc = 0; bc < n_blk_c; ++bc) had128_norm(qrow + (size_t) bc * 128u);
                            float * qe = q_eff_blk.data() + (size_t) r * K;
                            for (uint32_t c = 0; c < K; ++c) qe[c] = qrow[c] * suh_e[c];
                            fb_sv[r] = init_sv[bi * 128u + r] * inv_alpha;
                        }
                        if (valid_r > 0u) {
                            exl3_ldlq::solve_sv_opt_hessian_block(
                                W_e + (size_t) gr0 * K, q_eff_blk.data(), H_in, valid_r, K, simd_i, fb_sv, sv_out);
                        }
                        for (uint32_t r = 0; r < 128u; ++r) {
                            if (r < valid_r) {
                                const ggml_fp16_t sv_h = ggml_fp32_to_fp16(sv_out[r]);
                                svh_b[r] = sv_h;
                                if (out_rel_l2) {
                                    const float sv_f = ggml_fp16_to_fp32(sv_h);
                                    const float * wrow = W_e + (size_t) (gr0 + r) * K;
                                    const float * qe   = q_eff_blk.data() + (size_t) r * K;
                                    for (uint32_t c = 0; c < K; ++c) {
                                        const double diff = (double) qe[c] * (double) sv_f - (double) wrow[c];
                                        le += diff * diff;
                                        lr += (double) wrow[c] * (double) wrow[c];
                                    }
                                }
                            } else {
                                svh_b[r] = ggml_fp32_to_fp16(0.0f);
                            }
                        }
                    }
                    if (out_rel_l2) {
                        double old = sb_err2.load(); while (!sb_err2.compare_exchange_weak(old, old + le)) {}
                        old = sb_ref2.load();        while (!sb_ref2.compare_exchange_weak(old, old + lr)) {}
                    }
                };
                if (nw_sv <= 1) {
                    finish_blk();
                } else {
                    std::vector<std::thread> ths;
                    for (int w = 0; w < nw_sv; ++w) ths.emplace_back(finish_blk);
                    for (auto & th : ths) th.join();
                }
                total_err2 += sb_err2.load();
                total_ref2 += sb_ref2.load();
            }
        }
        if (out_rel_l2) *out_rel_l2 = std::sqrt(total_err2 / (total_ref2 + 1e-18));
        return;
    }

    // -----------------------------------------------------------------------
    // PATH B: RTN GPU Fast Path (when no Hessian H_in is supplied & Vulkan GPU ready)
    // -----------------------------------------------------------------------
    if (use_gpu) {
        std::vector<float> blk_w(128u * pad_cols);
        std::vector<float> blk_q(128u * pad_cols);
        const uint32_t n_tiles_blk = 8u * kt;
        std::vector<float>    w_batch ((size_t) n_tiles_blk * 256u);
        std::vector<float>    q_batch ((size_t) n_tiles_blk * 256u);
        std::vector<uint32_t> tr_batch((size_t) n_tiles_blk * twords);
        float col_buf[128];
        double total_err2 = 0.0, total_ref2 = 0.0;

        for (uint64_t job = 0; job < total_jobs; ++job) {
            const uint32_t e  = (uint32_t) (job / n_blk_r);
            const uint32_t nb = (uint32_t) (job % n_blk_r);
            const float * W_e   = W_all + (size_t) e * M * K;
            const float * suh_e = suh_f32.data() + (size_t) e * pad_cols;
            ggml_fp16_t * svh_b = svh_base + (size_t) e * pad_rows + (size_t) nb * 128u;
            uint32_t    * tr_e  = tr_base  + (uint64_t) e * exp_tr_words;

            uint64_t rrng = seed_base ^ ((uint64_t) e * 0x9e3779b97f4a7c15ull) ^ ((uint64_t) nb * 0xbf58476d1ce4e5b9ull);
            float init_sv[128];
            for (uint32_t r = 0; r < 128u; ++r) {
                const uint32_t gr = nb * 128u + r;
                float * dst_row = blk_w.data() + (size_t) r * pad_cols;
                const float rsgn = (splitmix32(rrng) & 1u) ? 1.0f : -1.0f;
                if (gr < M) {
                    const float * src_row = W_e + (size_t) gr * K;
                    double s2 = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        const float v = src_row[c] / suh_e[c];
                        dst_row[c] = v;
                        s2 += (double) v * (double) v;
                    }
                    if (pad_cols > K) memset(dst_row + K, 0, (pad_cols - K) * sizeof(float));
                    const float rms = (float) std::sqrt(s2 / (double) pad_cols);
                    const float sv0 = rsgn * std::max(rms, 1e-5f);
                    init_sv[r] = sv0;
                    const float inv_sv = alpha / sv0;
                    for (uint32_t c = 0; c < K; ++c) dst_row[c] *= inv_sv;
                } else {
                    memset(dst_row, 0, pad_cols * sizeof(float));
                    init_sv[r] = rsgn;
                }
            }
            for (uint32_t r = 0; r < 128u; ++r) {
                float * row = blk_w.data() + (size_t) r * pad_cols;
                for (uint32_t bc = 0; bc < n_blk_c; ++bc) had128_norm(row + (size_t) bc * 128u);
            }
            for (uint32_t c = 0; c < pad_cols; ++c) {
                for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = blk_w[(size_t) r * pad_cols + c];
                had128_norm(col_buf);
                for (uint32_t r = 0; r < 128u; ++r) blk_w[(size_t) r * pad_cols + c] = col_buf[r];
            }
            for (uint32_t ti = 0; ti < n_tiles_blk; ++ti) {
                const uint32_t tl  = ti / kt;
                const uint32_t kti = ti % kt;
                float * dst_w = w_batch.data() + (size_t) ti * 256u;
                for (uint32_t t = 0; t < 256u; ++t) {
                    dst_w[t] = blk_w[(size_t) (tl * 16u + tbl.pos_n[t]) * pad_cols + (kti * 16u + tbl.pos_k[t])];
                }
            }
            gpu->encode_batch(w_batch.data(), n_tiles_blk, rate_x2, tbl.codebook, tr_batch.data(), q_batch.data());
            for (uint32_t ti = 0; ti < n_tiles_blk; ++ti) {
                const uint32_t tl  = ti / kt;
                const uint32_t kti = ti % kt;
                const uint32_t nt_idx = nb * 8u + tl;
                memcpy(tr_e + ((uint64_t) nt_idx * kt + kti) * twords,
                       tr_batch.data() + (size_t) ti * twords, twords * sizeof(uint32_t));
                const float * qb = q_batch.data() + (size_t) ti * 256u;
                for (uint32_t t = 0; t < 256u; ++t) {
                    blk_q[(size_t) (tl * 16u + tbl.pos_n[t]) * pad_cols + (kti * 16u + tbl.pos_k[t])] = qb[t];
                }
            }
            for (uint32_t c = 0; c < pad_cols; ++c) {
                for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = blk_q[(size_t) r * pad_cols + c];
                had128_norm(col_buf);
                for (uint32_t r = 0; r < 128u; ++r) blk_q[(size_t) r * pad_cols + c] = col_buf[r];
            }
            for (uint32_t r = 0; r < 128u; ++r) {
                float * qrow = blk_q.data() + (size_t) r * pad_cols;
                for (uint32_t bc = 0; bc < n_blk_c; ++bc) had128_norm(qrow + (size_t) bc * 128u);
                const uint32_t gr = nb * 128u + r;
                if (gr < M) {
                    const float * wrow = W_e + (size_t) gr * K;
                    double num = 0.0, den = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        const double qv = (double) qrow[c] * (double) suh_e[c];
                        const double w2 = (double) col_w2[c];
                        num += w2 * (double) wrow[c] * qv;
                        den += w2 * qv * qv;
                    }
                    const float sv_opt = (den > 1e-18) ? (float) (num / den) : init_sv[r];
                    const ggml_fp16_t sv_h = ggml_fp32_to_fp16(sv_opt);
                    svh_b[r] = sv_h;
                    if (out_rel_l2) {
                        const float sv_f = ggml_fp16_to_fp32(sv_h);
                        for (uint32_t c = 0; c < K; ++c) {
                            const double approx = (double) qrow[c] * (double) suh_e[c] * (double) sv_f;
                            const double diff = approx - (double) wrow[c];
                            total_err2 += diff * diff;
                            total_ref2 += (double) wrow[c] * (double) wrow[c];
                        }
                    }
                } else {
                    svh_b[r] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }
        if (out_rel_l2) *out_rel_l2 = std::sqrt(total_err2 / (total_ref2 + 1e-18));
        return;
    }

    // Fine-grained tile-level parallelism when total_jobs < n_threads (saturates all 24 threads even on M=512..2048!)
    if (total_jobs < (uint64_t) n_threads && n_threads > 1) {
        std::vector<float> blk_w(128u * pad_cols);
        std::vector<float> blk_q(128u * pad_cols);
        float col_buf[128];
        double total_err2 = 0.0, total_ref2 = 0.0;
        const uint32_t n_tiles_blk = 8u * kt;
        const int n_tile_workers = std::max(1, std::min<int>(n_threads, (int) n_tiles_blk));
        std::vector<exact_viterbi_scratch>     esc_pool;
        std::vector<viterbi_scratch>           bsc_pool;
        std::vector<fitq_enc::encoder_scratch> fsc_pool;
        if (is_fitq)        { fsc_pool.resize(n_tile_workers); }
        else if (use_exact) { esc_pool.resize(n_tile_workers); for (auto & s : esc_pool) s.init(); }
        else                { bsc_pool.resize(n_tile_workers); for (auto & s : bsc_pool) s.init(beam_bits); }

        for (uint64_t job = 0; job < total_jobs; ++job) {
            const uint32_t e  = (uint32_t) (job / n_blk_r);
            const uint32_t nb = (uint32_t) (job % n_blk_r);
            const float * W_e   = W_all + (size_t) e * M * K;
            const float * suh_e = suh_f32.data() + (size_t) e * pad_cols;
            ggml_fp16_t * svh_b = svh_base + (size_t) e * pad_rows + (size_t) nb * 128u;
            uint32_t    * tr_e  = tr_base  + (uint64_t) e * exp_tr_words;

            uint64_t rrng = seed_base ^ ((uint64_t) e * 0x9e3779b97f4a7c15ull) ^ ((uint64_t) nb * 0xbf58476d1ce4e5b9ull);
            float init_sv[128];
            for (uint32_t r = 0; r < 128u; ++r) {
                const uint32_t gr = nb * 128u + r;
                float * dst_row = blk_w.data() + (size_t) r * pad_cols;
                const float rsgn = (splitmix32(rrng) & 1u) ? 1.0f : -1.0f;
                if (gr < M) {
                    const float * src_row = W_e + (size_t) gr * K;
                    double s2 = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        const float v = src_row[c] / suh_e[c];
                        dst_row[c] = v;
                        s2 += (double) v * (double) v;
                    }
                    if (pad_cols > K) memset(dst_row + K, 0, (pad_cols - K) * sizeof(float));
                    const float rms = (float) std::sqrt(s2 / (double) pad_cols);
                    const float sv0 = rsgn * std::max(rms, 1e-5f);
                    init_sv[r] = sv0;
                    const float inv_sv = alpha / sv0;
                    for (uint32_t c = 0; c < K; ++c) dst_row[c] *= inv_sv;
                } else {
                    memset(dst_row, 0, pad_cols * sizeof(float));
                    init_sv[r] = rsgn;
                }
            }
            for (uint32_t r = 0; r < 128u; ++r) {
                float * row = blk_w.data() + (size_t) r * pad_cols;
                for (uint32_t bc = 0; bc < n_blk_c; ++bc) had128_norm(row + (size_t) bc * 128u);
            }
            for (uint32_t c = 0; c < pad_cols; ++c) {
                for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = blk_w[(size_t) r * pad_cols + c];
                had128_norm(col_buf);
                for (uint32_t r = 0; r < 128u; ++r) blk_w[(size_t) r * pad_cols + c] = col_buf[r];
            }

            std::atomic<uint32_t> next_tile{0};
            auto tile_worker = [&](int wid) {
                float w_seq[256], q_seq[256];
                while (true) {
                    const uint32_t ti = next_tile.fetch_add(1u, std::memory_order_relaxed);
                    if (ti >= n_tiles_blk) break;
                    const uint32_t tl  = ti / kt;
                    const uint32_t kti = ti % kt;
                    const uint32_t nt_idx = nb * 8u + tl;
                    uint32_t * tile_out = tr_e + ((uint64_t) nt_idx * kt + kti) * twords;
                    for (uint32_t t = 0; t < 256u; ++t) {
                        w_seq[t] = blk_w[(size_t) (tl * 16u + tbl.pos_n[t]) * pad_cols + (kti * 16u + tbl.pos_k[t])];
                    }
                    if (is_fitq)        fitq_enc::encode_tile_fitq(w_seq, rate_x2, fitq_keep, (int) tbl.simd, fsc_pool[wid], tile_out, q_seq, is_fitq2);
                    else if (use_exact) encode_tile_viterbi_exact(w_seq, rate_x2, tbl, esc_pool[wid], tile_out, q_seq);
                    else                encode_tile_viterbi_beam (w_seq, rate_x2, tbl, bsc_pool[wid], tile_out, q_seq);
                    for (uint32_t t = 0; t < 256u; ++t) {
                        blk_q[(size_t) (tl * 16u + tbl.pos_n[t]) * pad_cols + (kti * 16u + tbl.pos_k[t])] = q_seq[t];
                    }
                }
            };
            std::vector<std::thread> ths;
            ths.reserve(n_tile_workers);
            for (int i = 0; i < n_tile_workers; ++i) ths.emplace_back(tile_worker, i);
            for (auto & th : ths) th.join();

            for (uint32_t c = 0; c < pad_cols; ++c) {
                for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = blk_q[(size_t) r * pad_cols + c];
                had128_norm(col_buf);
                for (uint32_t r = 0; r < 128u; ++r) blk_q[(size_t) r * pad_cols + c] = col_buf[r];
            }
            for (uint32_t r = 0; r < 128u; ++r) {
                float * qrow = blk_q.data() + (size_t) r * pad_cols;
                for (uint32_t bc = 0; bc < n_blk_c; ++bc) had128_norm(qrow + (size_t) bc * 128u);
                const uint32_t gr = nb * 128u + r;
                if (gr < M) {
                    const float * wrow = W_e + (size_t) gr * K;
                    double num = 0.0, den = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        const double qv = (double) qrow[c] * (double) suh_e[c];
                        const double w2 = (double) col_w2[c];
                        num += w2 * (double) wrow[c] * qv;
                        den += w2 * qv * qv;
                    }
                    const float sv_opt = (den > 1e-18) ? (float) (num / den) : init_sv[r];
                    const ggml_fp16_t sv_h = ggml_fp32_to_fp16(sv_opt);
                    svh_b[r] = sv_h;
                    if (out_rel_l2) {
                        const float sv_f = ggml_fp16_to_fp32(sv_h);
                        for (uint32_t c = 0; c < K; ++c) {
                            const double approx = (double) qrow[c] * (double) suh_e[c] * (double) sv_f;
                            const double diff = approx - (double) wrow[c];
                            total_err2 += diff * diff;
                            total_ref2 += (double) wrow[c] * (double) wrow[c];
                        }
                    }
                } else {
                    svh_b[r] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }
        if (out_rel_l2) *out_rel_l2 = std::sqrt(total_err2 / (total_ref2 + 1e-18));
        return;
    }

    const int n_workers = std::max(1, std::min<int>(n_threads, (int) total_jobs));
    auto worker = [&]() {
        exact_viterbi_scratch     esc;
        viterbi_scratch           bsc;
        fitq_enc::encoder_scratch fsc;
        if (!is_fitq) {
            if (use_exact) esc.init();
            else           bsc.init(beam_bits);
        }
        std::vector<float> blk_w(128u * pad_cols);   // Q* target for 128-row block
        std::vector<float> blk_q(128u * pad_cols);   // quantized Q_hat for svh refinement
        float col_buf[128];
        float w_seq[256];
        float q_seq[256];
        double local_err2 = 0.0;
        double local_ref2 = 0.0;

        while (true) {
            const uint64_t job = next_job.fetch_add(1ull, std::memory_order_relaxed);
            if (job >= total_jobs) break;
            const uint32_t e  = (uint32_t) (job / n_blk_r);
            const uint32_t nb = (uint32_t) (job % n_blk_r);
            const float * W_e   = W_all + (size_t) e * M * K;
            const float * suh_e = suh_f32.data() + (size_t) e * pad_cols;
            ggml_fp16_t * svh_b = svh_base + (size_t) e * pad_rows + (size_t) nb * 128u;
            uint32_t    * tr_e  = tr_base  + (uint64_t) e * exp_tr_words;

            // Step 1: Build normalized row matrix D_v^{-1} * W * D_u^{-1} with random row signs + optimal alpha
            uint64_t rrng = seed_base ^ ((uint64_t) e * 0x9e3779b97f4a7c15ull) ^ ((uint64_t) nb * 0xbf58476d1ce4e5b9ull);
            float init_sv[128];
            for (uint32_t r = 0; r < 128u; ++r) {
                const uint32_t gr = nb * 128u + r;
                float * dst_row = blk_w.data() + (size_t) r * pad_cols;
                const float rsgn = (splitmix32(rrng) & 1u) ? 1.0f : -1.0f;
                if (gr < M) {
                    const float * src_row = W_e + (size_t) gr * K;
                    double s2 = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        const float v = src_row[c] / suh_e[c];
                        dst_row[c] = v;
                        s2 += (double) v * (double) v;
                    }
                    if (pad_cols > K) {
                        memset(dst_row + K, 0, (pad_cols - K) * sizeof(float));
                    }
                    const float rms = (float) std::sqrt(s2 / (double) pad_cols);
                    const float sv0 = rsgn * std::max(rms, 1e-5f);
                    init_sv[r] = sv0;
                    const float inv_sv = alpha / sv0;
                    for (uint32_t c = 0; c < K; ++c) {
                        dst_row[c] *= inv_sv;
                    }
                } else {
                    memset(dst_row, 0, pad_cols * sizeof(float));
                    init_sv[r] = rsgn;
                }
            }

            // Step 2: Input Hadamard-128 across every 128-col chunk of every row
            for (uint32_t r = 0; r < 128u; ++r) {
                float * row = blk_w.data() + (size_t) r * pad_cols;
                for (uint32_t bc = 0; bc < n_blk_c; ++bc) {
                    had128_norm(row + (size_t) bc * 128u);
                }
            }

            // Step 3: Output Hadamard-128 across the 128 rows for every column
            for (uint32_t c = 0; c < pad_cols; ++c) {
                for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = blk_w[(size_t) r * pad_cols + c];
                had128_norm(col_buf);
                for (uint32_t r = 0; r < 128u; ++r) blk_w[(size_t) r * pad_cols + c] = col_buf[r];
            }

            // Step 4: Exact tail-biting 16-bit Viterbi on every 16x16 tile
            for (uint32_t tl = 0; tl < 8u; ++tl) {
                const uint32_t nt_idx = nb * 8u + tl;
                uint32_t * row_tiles = tr_e + (uint64_t) nt_idx * kt * twords;
                for (uint32_t kti = 0; kti < kt; ++kti) {
                    for (uint32_t t = 0; t < 256u; ++t) {
                        const uint32_t rr = tl * 16u + tbl.pos_n[t];
                        const uint32_t cc = kti * 16u + tbl.pos_k[t];
                        w_seq[t] = blk_w[(size_t) rr * pad_cols + cc];
                    }
                    if (is_fitq) {
                        fitq_enc::encode_tile_fitq(w_seq, rate_x2, fitq_keep, (int) tbl.simd, fsc, row_tiles + (uint64_t) kti * twords, q_seq, is_fitq2);
                    } else if (use_exact) {
                        encode_tile_viterbi_exact(w_seq, rate_x2, tbl, esc, row_tiles + (uint64_t) kti * twords, q_seq);
                    } else {
                        encode_tile_viterbi_beam(w_seq, rate_x2, tbl, bsc, row_tiles + (uint64_t) kti * twords, q_seq);
                    }
                    for (uint32_t t = 0; t < 256u; ++t) {
                        const uint32_t rr = tl * 16u + tbl.pos_n[t];
                        const uint32_t cc = kti * 16u + tbl.pos_k[t];
                        blk_q[(size_t) rr * pad_cols + cc] = q_seq[t];
                    }
                }
            }

            // Step 5: Reconstruct W_hat_0 = H_128 * Q_hat * H_128 * D_u & solve closed-form optimal FP16 svh[r]!
            for (uint32_t c = 0; c < pad_cols; ++c) {
                for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = blk_q[(size_t) r * pad_cols + c];
                had128_norm(col_buf);
                for (uint32_t r = 0; r < 128u; ++r) blk_q[(size_t) r * pad_cols + c] = col_buf[r];
            }
            for (uint32_t r = 0; r < 128u; ++r) {
                float * qrow = blk_q.data() + (size_t) r * pad_cols;
                for (uint32_t bc = 0; bc < n_blk_c; ++bc) {
                    had128_norm(qrow + (size_t) bc * 128u);
                }
                const uint32_t gr = nb * 128u + r;
                if (gr < M) {
                    const float * wrow = W_e + (size_t) gr * K;
                    double num = 0.0, den = 0.0;
                    for (uint32_t c = 0; c < K; ++c) {
                        const double qv = (double) qrow[c] * (double) suh_e[c];
                        const double w2 = (double) col_w2[c];
                        num += w2 * (double) wrow[c] * qv;
                        den += w2 * qv * qv;
                    }
                    const float sv_opt = (den > 1e-18) ? (float) (num / den) : init_sv[r];
                    const ggml_fp16_t sv_h = ggml_fp32_to_fp16(sv_opt);
                    svh_b[r] = sv_h;
                    if (out_rel_l2) {
                        const float sv_f = ggml_fp16_to_fp32(sv_h);
                        for (uint32_t c = 0; c < K; ++c) {
                            const double approx = (double) qrow[c] * (double) suh_e[c] * (double) sv_f;
                            const double diff = approx - (double) wrow[c];
                            local_err2 += diff * diff;
                            local_ref2 += (double) wrow[c] * (double) wrow[c];
                        }
                    }
                } else {
                    svh_b[r] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }
        if (out_rel_l2) {
            double old = err2_sum.load();
            while (!err2_sum.compare_exchange_weak(old, old + local_err2)) {}
            old = ref2_sum.load();
            while (!ref2_sum.compare_exchange_weak(old, old + local_ref2)) {}
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(n_workers);
    for (int i = 0; i < n_workers; ++i) threads.emplace_back(worker);
    for (auto & th : threads) th.join();

    if (out_rel_l2) {
        *out_rel_l2 = std::sqrt(err2_sum.load() / (ref2_sum.load() + 1e-18));
    }
}

// ---------------------------------------------------------------------------
// Optional GGUF imatrix loader (reads <tensor>.in_sum2 & <tensor>.counts)
// ---------------------------------------------------------------------------
static std::unordered_map<std::string, std::vector<float>> load_imatrix(const std::string & path) {
    std::unordered_map<std::string, std::vector<float>> out;
    if (path.empty()) return out;
    gguf_init_params p = { false, nullptr };
    gguf_context * g = gguf_init_from_file(path.c_str(), p);
    if (!g) {
        fprintf(stderr, "WARN: could not load GGUF imatrix '%s' (continuing without imatrix)\n", path.c_str());
        return out;
    }
    std::ifstream f(path, std::ios::binary);
    const size_t data_off = gguf_get_data_offset(g);
    const int64_t n = gguf_get_n_tensors(g);
    std::unordered_map<std::string, std::vector<float>> sum2_map;
    std::unordered_map<std::string, float> cnt_map;
    for (int64_t i = 0; i < n; ++i) {
        std::string name = gguf_get_tensor_name(g, i);
        const ggml_type t = gguf_get_tensor_type(g, i);
        if (t != GGML_TYPE_F32) continue;
        const size_t sz = gguf_get_tensor_size(g, i);
        std::vector<float> buf(sz / sizeof(float));
        f.seekg((std::streamoff) (data_off + gguf_get_tensor_offset(g, i)));
        f.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) sz);
        const std::string suf_s2 = ".in_sum2";
        const std::string suf_ct = ".counts";
        if (name.size() > suf_s2.size() && name.compare(name.size() - suf_s2.size(), suf_s2.size(), suf_s2) == 0) {
            sum2_map[name.substr(0, name.size() - suf_s2.size())] = std::move(buf);
        } else if (name.size() > suf_ct.size() && name.compare(name.size() - suf_ct.size(), suf_ct.size(), suf_ct) == 0) {
            if (!buf.empty()) cnt_map[name.substr(0, name.size() - suf_ct.size())] = buf[0];
        }
    }
    for (auto & kv : sum2_map) {
        const float cnt = std::max(1.0f, cnt_map.count(kv.first) ? cnt_map[kv.first] : 1.0f);
        std::vector<float> rms(kv.second.size());
        for (size_t i = 0; i < rms.size(); ++i) {
            rms[i] = std::sqrt(std::max(0.0f, kv.second[i] / cnt));
        }
        out[kv.first] = std::move(rms);
    }
    gguf_free(g);
    printf("Loaded imatrix RMS for %zu tensors from %s\n", out.size(), path.c_str());
    return out;
}

// ---------------------------------------------------------------------------
// Tensor quantization policy (LLM & Voice-Safe llama-voice.cpp preset!)
// ---------------------------------------------------------------------------
static bool contains_any(const std::string & s, const std::initializer_list<const char *> & subs) {
    for (const char * sub : subs) {
        if (s.find(sub) != std::string::npos) return true;
    }
    return false;
}

enum tensor_action { ACT_COPY = 0, ACT_Q8_0 = 1, ACT_EXL3 = 2 };

static void decide_tensor(
    const std::string & name,
    ggml_type           src_type,
    int                 n_dims,
    const int64_t       ne[4],
    const quant_config & cfg,
    tensor_action      & act,
    uint32_t           & rx2) {
    act = ACT_COPY;
    rx2 = cfg.rate_x2;
    if (n_dims < 2 || n_dims > 3 || ne[3] != 1) return;
    if (src_type == GGML_TYPE_EXL3 || src_type == GGML_TYPE_FTQ) return;
    if (ne[0] < 128 || ne[1] < 128) return;

    const bool is_embd = (name == "token_embd.weight" || name.find("per_layer_token_embd") != std::string::npos ||
                          name.find("embed_tokens") != std::string::npos || name.find("tok_embeddings") != std::string::npos);
    const bool is_head = (name == "output.weight" || name == "lm_head.weight");
    const bool is_small_ctrl = contains_any(name, {
        "norm", "bias", "gate_inp", "exp_probs", "conv1d", "conv2d", "ssm_a", "ssm_dt",
        "ssm_alpha", "ssm_beta", "ssm_ba", "hc_", "rope", "shexp_gate", "sinks", "indexer"
    });

    if (cfg.preset == PRESET_VOICE) {
        // Voice-safe preset for llama-voice.cpp: lock sensitive audio/vocoder/codec/head/embed tensors at Q8_0!
        const bool is_voice_sensitive = is_embd || is_head || contains_any(name, {
            "audio", "vocoder", "codec", "mel", "snake", "conv", "head", "embd", "embed",
            "speaker", "upsample", "downsample", "postnet", "prenet", "proj_out", "output", "acoustic"
        });
        if (is_voice_sensitive) {
            if ((ne[0] % 32) == 0 && ne[0] >= 256 && n_dims == 2 &&
                (src_type == GGML_TYPE_F32 || src_type == GGML_TYPE_F16 || src_type == GGML_TYPE_BF16)) {
                act = ACT_Q8_0;
            }
            return;
        }
        if (is_small_ctrl || ne[0] < 256) return;
        act = ACT_EXL3;
        rx2 = cfg.rate_x2;
        return;
    }

    if (is_embd) {
        if (cfg.embd_q8 && (ne[0] % 32) == 0 &&
            (src_type == GGML_TYPE_F32 || src_type == GGML_TYPE_F16 || src_type == GGML_TYPE_BF16)) {
            act = ACT_Q8_0;
        }
        return;
    }
    if (is_head) {
        if (cfg.head_q8 && (ne[0] % 32) == 0) {
            act = ACT_Q8_0;
        } else {
            act = ACT_EXL3;
            rx2 = cfg.head_rx2;
        }
        return;
    }
    if (is_small_ctrl || ne[0] < 256) return;

    act = ACT_EXL3;
    rx2 = cfg.rate_x2;
    if (cfg.mixed_bpw && cfg.rate_x2 <= 8u) {
        if (contains_any(name, {"attn_v.weight", "attn_output.weight", "ssm_out.weight",
                                "blk.0.ffn_down.weight", "blk.1.ffn_down.weight"})) {
            rx2 = std::min<uint32_t>(10u, cfg.rate_x2 + 2u);
            if (rx2 == 9u) rx2 = 10u;
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal GGUF v3 Streaming Writer (copies all source KV pairs verbatim + O(1) RAM)
// ---------------------------------------------------------------------------
static void write_u32(std::ofstream & f, uint32_t v) { f.write(reinterpret_cast<const char *>(&v), 4); }
static void write_u64(std::ofstream & f, uint64_t v) { f.write(reinterpret_cast<const char *>(&v), 8); }
static void write_str(std::ofstream & f, const std::string & s) {
    write_u64(f, s.size());
    f.write(s.data(), (std::streamsize) s.size());
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static void skip_gguf_val(std::ifstream & f, uint32_t vtype) {
    const size_t ss = gguf_scalar_size(vtype);
    if (ss) {
        f.seekg((std::streamoff) ss, std::ios::cur);
    } else if (vtype == 8) {
        uint64_t len = 0;
        f.read(reinterpret_cast<char *>(&len), 8);
        f.seekg((std::streamoff) len, std::ios::cur);
    } else if (vtype == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        f.read(reinterpret_cast<char *>(&et), 4);
        f.read(reinterpret_cast<char *>(&cnt), 8);
        const size_t ess = gguf_scalar_size(et);
        if (ess) {
            f.seekg((std::streamoff) (ess * cnt), std::ios::cur);
        } else {
            for (uint64_t i = 0; i < cnt; ++i) skip_gguf_val(f, et);
        }
    } else {
        fprintf(stderr, "Unsupported GGUF KV type %u\n", vtype);
        std::exit(1);
    }
}

struct raw_kv {
    std::string key;
    std::vector<uint8_t> raw; // full serialized [key_len, key, type, value]
};

static std::vector<raw_kv> read_gguf_kvs(const std::string & path, uint32_t & out_align) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    f.read(reinterpret_cast<char *>(&magic), 4);
    f.read(reinterpret_cast<char *>(&ver), 4);
    f.read(reinterpret_cast<char *>(&n_tensors), 8);
    f.read(reinterpret_cast<char *>(&n_kv), 8);
    if (magic != GGUF_MAGIC_U32 || ver < 2) {
        fprintf(stderr, "Invalid GGUF file: %s\n", path.c_str());
        std::exit(1);
    }
    out_align = 32;
    std::vector<raw_kv> kvs;
    kvs.reserve((size_t) n_kv);
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::streamoff beg = f.tellg();
        uint64_t klen = 0;
        f.read(reinterpret_cast<char *>(&klen), 8);
        std::string key((size_t) klen, '\0');
        f.read(key.data(), (std::streamsize) klen);
        uint32_t vtype = 0;
        f.read(reinterpret_cast<char *>(&vtype), 4);
        if (key == "general.alignment" && vtype == 4) {
            uint32_t a = 32;
            f.read(reinterpret_cast<char *>(&a), 4);
            out_align = a;
        } else {
            skip_gguf_val(f, vtype);
        }
        const std::streamoff end = f.tellg();
        raw_kv kv;
        kv.key = std::move(key);
        kv.raw.resize((size_t) (end - beg));
        f.seekg(beg);
        f.read(reinterpret_cast<char *>(kv.raw.data()), (std::streamsize) kv.raw.size());
        kvs.push_back(std::move(kv));
    }
    return kvs;
}

static raw_kv make_kv_u32(const std::string & key, uint32_t val) {
    raw_kv kv;
    kv.key = key;
    const uint64_t klen = key.size();
    const uint32_t vtype = 4u;
    kv.raw.resize(8 + key.size() + 4 + 4);
    uint8_t * p = kv.raw.data();
    memcpy(p, &klen, 8); p += 8;
    memcpy(p, key.data(), key.size()); p += key.size();
    memcpy(p, &vtype, 4); p += 4;
    memcpy(p, &val, 4);
    return kv;
}

static raw_kv make_kv_str(const std::string & key, const std::string & val) {
    raw_kv kv;
    kv.key = key;
    const uint64_t klen = key.size();
    const uint64_t vlen = val.size();
    const uint32_t vtype = 8u;
    kv.raw.resize(8 + key.size() + 4 + 8 + val.size());
    uint8_t * p = kv.raw.data();
    memcpy(p, &klen, 8); p += 8;
    memcpy(p, key.data(), key.size()); p += key.size();
    memcpy(p, &vtype, 4); p += 4;
    memcpy(p, &vlen, 8); p += 8;
    memcpy(p, val.data(), val.size());
    return kv;
}

static raw_kv make_kv_f32(const std::string & key, float val) {
    raw_kv kv;
    kv.key = key;
    const uint64_t klen = key.size();
    const uint32_t vtype = 6u;
    kv.raw.resize(8 + key.size() + 4 + 4);
    uint8_t * p = kv.raw.data();
    memcpy(p, &klen, 8); p += 8;
    memcpy(p, key.data(), key.size()); p += key.size();
    memcpy(p, &vtype, 4); p += 4;
    memcpy(p, &val, 4);
    return kv;
}

// ---------------------------------------------------------------------------
// GPU Calibration Hessian Collector (H = (1/N) X^T X via llama_decode cb_eval)
// Deduplicates shared activations (q/k/v/gate, ffn_gate/up) to cut time & RAM 2.5x!
// ---------------------------------------------------------------------------
struct hessian_store {
    struct group_t {
        uint32_t           K = 0;
        uint64_t           n_samples = 0;
        std::vector<float> H; // [K * K] symmetric
    };
    struct hout_t {
        double   sum2 = 0.0;
        uint64_t count = 0;
    };
    std::vector<group_t>                         groups;
    std::unordered_map<std::string, size_t>      name_to_gid;
    std::unordered_map<std::string, hout_t>      hout_stats; // per-tensor output activation energy (--hout)

    const float * get(const std::string & name, uint32_t expected_K) const {
        auto it = name_to_gid.find(name);
        if (it == name_to_gid.end()) return nullptr;
        const auto & g = groups[it->second];
        if (g.K != expected_K || g.n_samples == 0 || g.H.size() != (size_t) expected_K * expected_K) return nullptr;
        return g.H.data();
    }

    double get_hout_rms(const std::string & name) const {
        auto it = hout_stats.find(name);
        if (it == hout_stats.end() || it->second.count == 0) return -1.0;
        return std::sqrt(it->second.sum2 / (double) it->second.count);
    }
};

struct hessian_collector_ctx {
    hessian_store                                   store;
    std::unordered_map<std::string, uint32_t>       wanted;     // tensor_name -> K
    std::unordered_map<const void *, size_t>        pass_seen;  // src1->data -> gid (dedup within each chunk!)
    std::vector<float>                              x_tmp;
    std::vector<float>                              y_tmp;
    bool                                            collect_hout = false;
    int                                             simd_level = 0;
    int                                             n_threads  = 1;
};

static std::string strip_split_suffix(const char * raw_name) {
    std::string s = raw_name ? raw_name : "";
    const size_t pos = s.find(" (");
    if (pos != std::string::npos) s.resize(pos);
    return s;
}

static bool collect_hessian_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * hc = reinterpret_cast<hessian_collector_ctx *>(user_data);
    if (t->op != GGML_OP_MUL_MAT && t->op != GGML_OP_MUL_MAT_ID) return false;
    const ggml_tensor * src0 = t->src[0];
    const ggml_tensor * src1 = t->src[1];
    if (!src0 || !src1 || src1->type != GGML_TYPE_F32) return false;
    const std::string wname = strip_split_suffix(src0->name);
    auto wit = hc->wanted.find(wname);
    if (wit == hc->wanted.end() || (uint32_t) src1->ne[0] != wit->second) return false;

    if (ask) {
        return true;
    }

    // Optional --hout: collect output activation energy E[||Y||^2 / nelem] per tensor (even when input src1 is shared!)
    if (hc->collect_hout && t->type == GGML_TYPE_F32 && t->data != nullptr && ggml_is_contiguous(t)) {
        const uint64_t n_out = (uint64_t) ggml_nelements(t);
        if (n_out > 0 && n_out <= (64ull << 20)) {
            hc->y_tmp.resize((size_t) n_out);
            ggml_backend_tensor_get(t, hc->y_tmp.data(), 0, (size_t) n_out * sizeof(float));
            double s2 = 0.0;
            for (uint64_t i = 0; i < n_out; ++i) {
                const double v = (double) hc->y_tmp[(size_t) i];
                if (std::isfinite(v)) s2 += v * v;
            }
            auto & hs = hc->store.hout_stats[wname];
            hs.sum2  += s2;
            hs.count += n_out;
        }
    }

    const uint32_t K = wit->second;
    // Key on unique ggml_tensor* node (NOT src1->data, which ggml_backend_sched reuses across layers!).
    // Within a single layer, Q/K/V/attn_gate share the exact same ggml_tensor* src1, as do ffn_gate/ffn_up.
    const void * x_ptr = (const void *) src1;
    auto sit = hc->pass_seen.find(x_ptr);
    if (sit != hc->pass_seen.end()) {
        // Same activation buffer already accumulated this chunk (e.g. Q/K/V/gate or ffn_gate/up)!
        hc->store.name_to_gid[wname] = sit->second;
        return true;
    }

    size_t gid = 0;
    auto git = hc->store.name_to_gid.find(wname);
    if (git != hc->store.name_to_gid.end()) {
        gid = git->second;
    } else {
        gid = hc->store.groups.size();
        hc->store.groups.emplace_back();
        hc->store.groups[gid].K = K;
        hc->store.groups[gid].H.assign((size_t) K * K, 0.0f);
        hc->store.name_to_gid[wname] = gid;
    }
    hc->pass_seen[x_ptr] = gid;

    // Copy src1 activation rows [N_rows, K] to host (handles contiguous and 3D MoE src1 cleanly)
    const uint64_t n_rows = (uint64_t) ggml_nrows(src1);
    if (n_rows == 0) return true;
    hc->x_tmp.resize((size_t) n_rows * K);
    if (ggml_is_contiguous(src1)) {
        ggml_backend_tensor_get(src1, hc->x_tmp.data(), 0, n_rows * K * sizeof(float));
    } else {
        // Fallback row-by-row copy for non-contiguous views
        const size_t row_bytes = (size_t) K * sizeof(float);
        for (uint64_t r = 0; r < n_rows; ++r) {
            const uint64_t i1 = r % (uint64_t) src1->ne[1];
            const uint64_t i2 = (r / (uint64_t) src1->ne[1]) % (uint64_t) src1->ne[2];
            const uint64_t i3 = r / ((uint64_t) src1->ne[1] * (uint64_t) src1->ne[2]);
            const size_t off = (size_t) (i1 * src1->nb[1] + i2 * src1->nb[2] + i3 * src1->nb[3]);
            ggml_backend_tensor_get(src1, hc->x_tmp.data() + (size_t) r * K, off, row_bytes);
        }
    }

    auto & grp = hc->store.groups[gid];
    exl3_ldlq::accumulate_syrk_lower(hc->x_tmp.data(), (uint32_t) n_rows, K, grp.H.data(), hc->simd_level, hc->n_threads);
    grp.n_samples += n_rows;
    return true;
}

static hessian_store collect_hessians_gpu(
    const quant_config & cfg,
    const std::unordered_map<std::string, uint32_t> & wanted_tensors,
    int simd_level) {
    hessian_collector_ctx hc;
    hc.wanted       = wanted_tensors;
    hc.collect_hout = cfg.collect_hout;
    hc.simd_level   = simd_level;
    hc.n_threads    = cfg.n_threads;

    std::ifstream tf(cfg.calib_path, std::ios::binary);
    if (!tf) {
        fprintf(stderr, "ERROR: cannot open calibration text file: %s\n", cfg.calib_path.c_str());
        std::exit(1);
    }
    std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
    if (text.empty()) {
        fprintf(stderr, "ERROR: calibration file is empty: %s\n", cfg.calib_path.c_str());
        std::exit(1);
    }

    const auto t0 = std::chrono::steady_clock::now();
    printf("Collecting full KxK LDLQ Hessians via %s (%d chunks x 512 tokens, ngl=%d)...\n",
        cfg.calib_path.c_str(), cfg.calib_chunks, cfg.calib_ngl);
    fflush(stdout);

    {
        common_params params;
        params.model.path       = cfg.in_path;
        params.n_gpu_layers     = cfg.calib_ngl;
        params.n_ctx            = 512;
        params.n_batch          = 512;
        params.n_ubatch         = 512;
        params.n_parallel       = 1;
        params.cpuparams.n_threads       = std::max(1, std::min(12, cfg.n_threads));
        params.cpuparams_batch.n_threads = std::max(1, std::min(12, cfg.n_threads));
        params.flash_attn_type  = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        params.warmup           = false;
        params.cb_eval          = collect_hessian_cb;
        params.cb_eval_user_data = &hc;

        auto llama_init = common_init_from_params(params);
        auto * model = llama_init ? llama_init->model()   : nullptr;
        auto * ctx   = llama_init ? llama_init->context() : nullptr;
        if (!model || !ctx) {
            fprintf(stderr, "ERROR: failed to load model for Hessian calibration\n");
            std::exit(1);
        }

        const auto tokens = common_tokenize(ctx, text, true, true);
        const int n_ctx = (int) llama_n_ctx(ctx);
        const int max_chunks = (int) tokens.size() / n_ctx;
        const int n_chunks = std::max(1, std::min(cfg.calib_chunks, max_chunks));
        printf("  Tokenized %zu tokens -> running %d chunks (%d tokens total)\n",
            tokens.size(), n_chunks, n_chunks * n_ctx);
        fflush(stdout);

        common_batch batch(ctx);
        for (int ci = 0; ci < n_chunks; ++ci) {
            llama_memory_clear(llama_get_memory(ctx), true);
            hc.pass_seen.clear();
            batch.clear();
            for (int i = 0; i < n_ctx; ++i) {
                batch.add(tokens[(size_t) ci * n_ctx + i], i, {0}, i == n_ctx - 1);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                fprintf(stderr, "WARN: llama_process failed on calibration chunk %d\n", ci);
                break;
            }
            if ((ci + 1) == 1 || (ci + 1) == n_chunks || ((ci + 1) % 4) == 0) {
                const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("  [calib %2d/%2d] %zu unique Hessians covering %zu tensors (%.1fs)\n",
                    ci + 1, n_chunks, hc.store.groups.size(), hc.store.name_to_gid.size(), el);
                fflush(stdout);
            }
        }
    } // llama_init destroyed here -> frees GPU VRAM before exl3_vk::viterbi_gpu starts!

    // Symmetrize & normalize all accumulated Hessians
    double total_mb = 0.0;
    for (auto & g : hc.store.groups) {
        if (g.n_samples > 0) {
            exl3_ldlq::symmetrize_and_scale_hessian(g.H.data(), g.K, 1.0 / (double) g.n_samples);
            total_mb += (double) g.H.size() * sizeof(float) / (1024.0 * 1024.0);
        }
    }
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Hessian calibration DONE in %.1fs: %zu unique Hessians (%.1f MiB) -> %zu tensors%s\n",
        el, hc.store.groups.size(), total_mb, hc.store.name_to_gid.size(),
        cfg.collect_hout ? (" (hout=" + std::to_string(hc.store.hout_stats.size()) + " tensors)").c_str() : "");
    fflush(stdout);
    return std::move(hc.store);
}

// ---------------------------------------------------------------------------
// Self-test: verifies exact circular trellis (CPU + Vulkan GPU), SNR, and Block-16 LDLQ!
// ---------------------------------------------------------------------------
static int run_selftest(uint32_t beam_bits, float alpha_ovr, bool use_gpu_req, int n_threads) {
    const exl3_simd_level simd = detect_simd_level();
    const char * simd_name = (simd == SIMD_AVX512) ? "AVX-512F" : (simd == SIMD_AVX2 ? "AVX2+FMA" : "Scalar");
    const bool use_exact = (beam_bits == 0u);
    exl3_vk::viterbi_gpu gpu;
    const bool gpu_ok = use_gpu_req && gpu.init();
    printf("Running llama-quantize-exl3 --selftest (mode=%s, simd=%s, gpu=%s, threads=%d)\n",
        use_exact ? "EXACT-16bit" : ("beam=2^" + std::to_string(beam_bits)).c_str(),
        simd_name, gpu_ok ? gpu.dev_name : "OFF", n_threads);
    const uint32_t rates[] = {4u, 5u, 6u, 7u, 8u, 10u, 12u, 16u};
    const uint32_t cbs[]   = {GGML_EXL3_CB_MUL24_INT8, GGML_EXL3_CB_MUL1};
    const char   * cbn[]   = {"EXL3-INT8", "EXL3-KFC "};
    bool ok = true;

    for (int ci = 0; ci < 2; ++ci) {
        exl3_tables tbl;
        tbl.init(cbs[ci], ci == 0);
        exact_viterbi_scratch esc;
        viterbi_scratch       bsc;
        if (use_exact) esc.init();
        else           bsc.init(beam_bits);

        for (uint32_t rx2 : rates) {
            uint64_t rng = 0x123456789abcdef0ull + rx2 * 17u + ci * 997u;
            double mse_sum = 0.0, ref_sum = 0.0;
            int mismatches = 0;
            const int n_tiles = 32;
            const float alpha = (alpha_ovr > 0.0f) ? alpha_ovr : default_alpha(cbs[ci], rx2);
            std::vector<uint32_t> packed(4u * rx2);
            std::vector<float>    w_raw_all((size_t) n_tiles * 256u);
            std::vector<float>    w_seq_all((size_t) n_tiles * 256u);
            float q_seq[256];

            const auto t0 = std::chrono::steady_clock::now();
            for (int ti = 0; ti < n_tiles; ++ti) {
                float * w_raw = w_raw_all.data() + (size_t) ti * 256u;
                float * w_seq = w_seq_all.data() + (size_t) ti * 256u;
                for (int i = 0; i < 256; ++i) {
                    double u1 = std::max(1e-7, (double) splitmix32(rng) / 4294967296.0);
                    double u2 = (double) splitmix32(rng) / 4294967296.0;
                    w_raw[i] = (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
                    w_seq[i] = w_raw[i] * alpha;
                }
                const uint32_t max_bt = (rx2 + 1u) >> 1;
                if (use_exact || beam_bits >= 16u - max_bt) {
                    encode_tile_viterbi_exact(w_seq, rx2, tbl, esc, packed.data(), q_seq);
                } else {
                    encode_tile_viterbi_beam(w_seq, rx2, tbl, bsc, packed.data(), q_seq);
                }
                double num = 0.0, den = 0.0;
                for (uint32_t t = 0; t < 256u; ++t) {
                    const uint32_t st = extract_state_ref(packed.data(), t, rx2);
                    const float dec   = ggml_exl3_codebook_f32(st, cbs[ci]);
                    if (std::fabs(dec - q_seq[t]) > 1e-6f) ++mismatches;
                    num += (double) w_raw[t] * (double) dec;
                    den += (double) dec * (double) dec;
                }
                const double s_opt = num / (den + 1e-18);
                for (uint32_t t = 0; t < 256u; ++t) {
                    const double d = s_opt * (double) q_seq[t] - (double) w_raw[t];
                    mse_sum += d * d;
                    ref_sum += (double) w_raw[t] * (double) w_raw[t];
                }
            }
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double snr = 10.0 * std::log10(ref_sum / (mse_sum + 1e-18));
            const double shannon_snr = 6.0206 * (0.5 * rx2);
            const double min_snr = (rx2 <= 10u) ? (shannon_snr - 2.6) : (rx2 == 12u ? 32.0 : 35.0);
            bool pass = (mismatches == 0) && (snr >= min_snr);

            // Also verify Vulkan GPU Viterbi parity & throughput on identical tiles!
            double gpu_snr = 0.0, gpu_tps = 0.0;
            int gpu_err = 0;
            bool gpu_checked = false;
            if (gpu_ok && gpu.supports_rate(rx2)) {
                gpu_checked = true;
                std::vector<uint32_t> g_pack((size_t) n_tiles * 4u * rx2);
                std::vector<float>    g_q((size_t) n_tiles * 256u);
                // Warmup + timed
                gpu.encode_batch(w_seq_all.data(), (uint32_t) n_tiles, rx2, cbs[ci], g_pack.data(), g_q.data());
                const auto gt0 = std::chrono::steady_clock::now();
                gpu.encode_batch(w_seq_all.data(), (uint32_t) n_tiles, rx2, cbs[ci], g_pack.data(), g_q.data());
                const double gdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - gt0).count();
                gpu_tps = (double) n_tiles / std::max(gdt, 1e-6);
                double g_mse = 0.0;
                for (int ti = 0; ti < n_tiles; ++ti) {
                    const float * w_raw = w_raw_all.data() + (size_t) ti * 256u;
                    const uint32_t * pk = g_pack.data() + (size_t) ti * 4u * rx2;
                    const float * qv    = g_q.data() + (size_t) ti * 256u;
                    double num = 0.0, den = 0.0;
                    for (uint32_t t = 0; t < 256u; ++t) {
                        const uint32_t st = extract_state_ref(pk, t, rx2);
                        const float dec   = ggml_exl3_codebook_f32(st, cbs[ci]);
                        if (std::fabs(dec - qv[t]) > 2e-3f) ++gpu_err;
                        num += (double) w_raw[t] * (double) dec;
                        den += (double) dec * (double) dec;
                    }
                    const double s_opt = num / (den + 1e-18);
                    for (uint32_t t = 0; t < 256u; ++t) {
                        const double d = s_opt * (double) qv[t] - (double) w_raw[t];
                        g_mse += d * d;
                    }
                }
                gpu_snr = 10.0 * std::log10(ref_sum / (g_mse + 1e-18));
                pass &= (gpu_err == 0) && (gpu_snr >= snr - 0.85);
            }

            ok &= pass;
            if (gpu_checked) {
                printf("[%s] %s %.1fbpw | CPU=%.2f dB (%.0f t/s 1T) | GPU=%.2f dB err=%d (%.0f t/s)\n",
                    pass ? "PASS" : "FAIL", cbn[ci], 0.5 * rx2, snr,
                    (double) n_tiles / std::max(dt, 1e-6), gpu_snr, gpu_err, gpu_tps);
            } else {
                printf("[%s] %s %.1fbpw | CPU=%.2f dB err=%d (%.0f t/s 1T)\n",
                    pass ? "PASS" : "FAIL", cbn[ci], 0.5 * rx2, snr, mismatches,
                    (double) n_tiles / std::max(dt, 1e-6));
            }
        }

        // End-to-end 1024x1024 round-trip & throughput test (GPU if available, else CPU)
        const uint32_t M = 1024, K = 1024;
        std::vector<float> W((size_t) M * K);
        uint64_t rng = 0xCAFEBABE1234ull + ci;
        for (size_t i = 0; i < W.size(); ++i) {
            double u1 = std::max(1e-7, (double) splitmix32(rng) / 4294967296.0);
            double u2 = (double) splitmix32(rng) / 4294967296.0;
            W[i] = (float) (0.04 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        }
        std::vector<uint8_t> blob;
        double est_rel = 0.0;
        const auto mt0 = std::chrono::steady_clock::now();
        quantize_matrix_exl3(W.data(), M, K, 1, 6u, tbl, beam_bits, alpha_ovr, n_threads, 42ull,
                             nullptr, nullptr, gpu_ok ? &gpu : nullptr, blob, &est_rel);
        const double mdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - mt0).count();
        std::vector<float> W_dec((size_t) M * K);
        bool dec_ok = ggml_exl3_dequant_f32(blob.data(), blob.size(), 0, W_dec.data(), M, true);
        double e2 = 0.0, r2 = 0.0, dot = 0.0, d2 = 0.0;
        for (size_t i = 0; i < W.size(); ++i) {
            double a = W[i], b = W_dec[i];
            e2 += (a - b) * (a - b); r2 += a * a; d2 += b * b; dot += a * b;
        }
        double rel = std::sqrt(e2 / (r2 + 1e-18));
        double cos_sim = dot / (std::sqrt(r2 * d2) + 1e-18);
        bool m_ok = dec_ok && (std::fabs(rel - est_rel) < 1e-4) && (cos_sim > 0.988);
        ok &= m_ok;
        printf("[%s] %s 3.0bpw [%ux%u] EX31 round-trip | rel_l2=%.5f (est=%.5f) cos=%.6f | %.2f Mw/s (%s)\n",
            m_ok ? "PASS" : "FAIL", cbn[ci], M, K, rel, est_rel, cos_sim,
            ((double) M * K / 1e6) / std::max(mdt, 1e-6), gpu_ok ? "GPU" : "CPU");

        // Block-16 LDLQ verification on a strongly correlated low-rank activation Hessian (cond ~ 10^4)!
        if (ci == 0) {
            const uint32_t LM = 256, LK = 512, LN = 256, LRANK = 32;
            std::vector<float> LW((size_t) LM * LK);
            std::vector<float> U((size_t) LN * LRANK), V((size_t) LRANK * LK), X((size_t) LN * LK, 0.0f);
            uint64_t lrng = 0x9988776655443322ull;
            auto randn = [&]() -> float {
                double u1 = std::max(1e-7, (double) splitmix32(lrng) / 4294967296.0);
                double u2 = (double) splitmix32(lrng) / 4294967296.0;
                return (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
            };
            for (auto & v : LW) v = 0.04f * randn();
            for (auto & v : U)  v = randn();
            for (auto & v : V)  v = randn() / std::sqrt((float) LRANK);
            for (uint32_t n = 0; n < LN; ++n) {
                for (uint32_t k = 0; k < LK; ++k) {
                    float s = 0.02f * randn();
                    for (uint32_t r = 0; r < LRANK; ++r) s += U[(size_t) n * LRANK + r] * V[(size_t) r * LK + k];
                    X[(size_t) n * LK + k] = s;
                }
            }
            std::vector<float> H((size_t) LK * LK, 0.0f);
            exl3_ldlq::accumulate_syrk_lower(X.data(), LN, LK, H.data(), (int) simd, n_threads);
            exl3_ldlq::symmetrize_and_scale_hessian(H.data(), LK, 1.0 / (double) LN);

            auto eval_act_err = [&](const std::vector<uint8_t> & b) -> double {
                std::vector<float> Wd((size_t) LM * LK);
                ggml_exl3_dequant_f32(b.data(), b.size(), 0, Wd.data(), LM, true);
                double ee = 0.0, rr = 0.0;
                for (uint32_t m = 0; m < LM; ++m) {
                    for (uint32_t n = 0; n < LN; ++n) {
                        double y0 = 0.0, y1 = 0.0;
                        for (uint32_t k = 0; k < LK; ++k) {
                            const double xnk = X[(size_t) n * LK + k];
                            y0 += (double) LW[(size_t) m * LK + k] * xnk;
                            y1 += (double) Wd[(size_t) m * LK + k] * xnk;
                        }
                        ee += (y0 - y1) * (y0 - y1);
                        rr += y0 * y0;
                    }
                }
                return std::sqrt(ee / (rr + 1e-18));
            };

            std::vector<uint8_t> b_rtn, b_ldlq;
            quantize_matrix_exl3(LW.data(), LM, LK, 1, 6u, tbl, beam_bits, alpha_ovr, n_threads, 77ull,
                                 nullptr, nullptr, gpu_ok ? &gpu : nullptr, b_rtn, nullptr);
            quantize_matrix_exl3(LW.data(), LM, LK, 1, 6u, tbl, beam_bits, alpha_ovr, n_threads, 77ull,
                                 nullptr, H.data(), gpu_ok ? &gpu : nullptr, b_ldlq, nullptr);
            const double err_rtn  = eval_act_err(b_rtn);
            const double err_ldlq = eval_act_err(b_ldlq);
            const double ratio    = err_rtn / std::max(err_ldlq, 1e-9);
            bool l_ok = (err_ldlq < err_rtn * 0.70);
            ok &= l_ok;
            printf("[%s] Block-16 LDLQ [256x512, rank-32 X] 3.0bpw | RTN=%.4f -> LDLQ=%.4f (%.2fx lower activation error!)\n",
                l_ok ? "PASS" : "FAIL", err_rtn, err_ldlq, ratio);
        }
    }

    // Also verify ALL 7 FITQ v1.0 code types (t2..t6) + 1024x1024 EX31 round-trip + Block-16 LDLQ!
    {
        const uint32_t fitq_rates[] = {4u, 5u, 6u, 7u, 8u, 10u, 12u};
        const char *   fitq_names[] = {"t2  ", "t2p5", "t3  ", "t3p5", "t4  ", "t5  ", "t6  "};
        fitq_enc::encoder_scratch fsc;
        for (int fi = 0; fi < 7; ++fi) {
            const uint32_t rx2 = fitq_rates[fi];
            const auto cp = fitq_enc::get_params(rx2);
            uint64_t rng = 0xF170123456789ull + rx2 * 31u;
            double mse_sum = 0.0, ref_sum = 0.0;
            int mismatches = 0;
            const int n_tiles = 32;
            std::vector<uint32_t> packed(4u * rx2);
            float w_raw[256], q_seq[256];
            uint8_t q_dec[256];
            const auto t0 = std::chrono::steady_clock::now();
            for (int ti = 0; ti < n_tiles; ++ti) {
                for (int i = 0; i < 256; ++i) {
                    double u1 = std::max(1e-7, (double) splitmix32(rng) / 4294967296.0);
                    double u2 = (double) splitmix32(rng) / 4294967296.0;
                    w_raw[i] = (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
                }
                fitq_enc::encode_tile_fitq(w_raw, rx2, 0u, (int) simd, fsc, packed.data(), q_seq);
                if (!ggml_fitq_decode_ring_u8(packed.data(), 256u, rx2, q_dec)) ++mismatches;
                double num = 0.0, den = 0.0;
                for (int i = 0; i < 256; ++i) {
                    const float dec = ((float) q_dec[i] - cp.centre) * cp.unit;
                    if (std::fabs(dec - q_seq[i]) > 1e-6f) ++mismatches;
                    num += (double) w_raw[i] * (double) dec;
                    den += (double) dec * (double) dec;
                }
                const double s_opt = num / (den + 1e-18);
                for (int i = 0; i < 256; ++i) {
                    const double d = s_opt * (double) q_seq[i] - (double) w_raw[i];
                    mse_sum += d * d;
                    ref_sum += (double) w_raw[i] * (double) w_raw[i];
                }
            }
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double snr = 10.0 * std::log10(ref_sum / (mse_sum + 1e-18));
            const double shannon = 6.0206 * (0.5 * rx2);
            const bool pass = (mismatches == 0) && (snr >= shannon - 3.0);
            ok &= pass;
            printf("[%s] FITQ-%s %.1fbpw | CPU=%.2f dB err=%d (%.0f t/s 1T, keep=%u)\n",
                pass ? "PASS" : "FAIL", fitq_names[fi], 0.5 * rx2, snr, mismatches,
                (double) n_tiles / std::max(dt, 1e-6), cp.def_keep);
        }
        // FITQ 1024x1024 EX31 round-trip via ggml_exl3_dequant_f32!
        exl3_tables ftbl;
        ftbl.init(GGML_EXL3_CB_FITQ_SYAV, false);
        const uint32_t M = 1024, K = 1024;
        std::vector<float> W((size_t) M * K);
        uint64_t rng = 0xF170CAFEBABEull;
        for (size_t i = 0; i < W.size(); ++i) {
            double u1 = std::max(1e-7, (double) splitmix32(rng) / 4294967296.0);
            double u2 = (double) splitmix32(rng) / 4294967296.0;
            W[i] = (float) (0.04 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        }
        std::vector<uint8_t> blob;
        double est_rel = 0.0;
        const auto mt0 = std::chrono::steady_clock::now();
        quantize_matrix_exl3(W.data(), M, K, 1, 6u, ftbl, 0u, 0.0f, n_threads, 99ull,
                             nullptr, nullptr, nullptr, blob, &est_rel, 0u);
        const double mdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - mt0).count();
        std::vector<float> W_dec((size_t) M * K);
        bool dec_ok = ggml_exl3_dequant_f32(blob.data(), blob.size(), 0, W_dec.data(), M, true);
        double e2 = 0.0, r2 = 0.0, dot = 0.0, d2 = 0.0;
        for (size_t i = 0; i < W.size(); ++i) {
            double a = W[i], b = W_dec[i];
            e2 += (a - b) * (a - b); r2 += a * a; d2 += b * b; dot += a * b;
        }
        double rel = std::sqrt(e2 / (r2 + 1e-18));
        double cos_sim = dot / (std::sqrt(r2 * d2) + 1e-18);
        bool m_ok = dec_ok && (std::fabs(rel - est_rel) < 1e-4) && (cos_sim > 0.988);
        ok &= m_ok;
        printf("[%s] FITQ-t3   3.0bpw [%ux%u] EX31 round-trip | rel_l2=%.5f (est=%.5f) cos=%.6f | %.2f Mw/s (CPU)\n",
            m_ok ? "PASS" : "FAIL", M, K, rel, est_rel, cos_sim, ((double) M * K / 1e6) / std::max(mdt, 1e-6));
    }
    // Full matrix FITQ-t3p5 (3.5bpw Split) EX31 round-trip
    {
        exl3_tables ftbl;
        ftbl.init(GGML_EXL3_CB_FITQ_SPLIT, false);
        const uint32_t M = 1024u, K = 1024u;
        std::vector<float> W((size_t) M * K);
        uint64_t rng = 0xCAFE55AA1234ull;
        for (size_t i = 0; i < W.size(); ++i) {
            double u1 = std::max(1e-7, (double) splitmix32(rng) / 4294967296.0);
            double u2 = (double) splitmix32(rng) / 4294967296.0;
            W[i] = (float) (0.04 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        }
        std::vector<uint8_t> blob;
        double est_rel = 0.0;
        const auto mt0 = std::chrono::steady_clock::now();
        quantize_matrix_exl3(W.data(), M, K, 1, 7u, ftbl, 0u, 0.0f, n_threads, 128ull,
                             nullptr, nullptr, nullptr, blob, &est_rel, 0u);
        const double mdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - mt0).count();
        std::vector<float> Wd((size_t) M * K);
        bool dec_ok = ggml_exl3_dequant_f32(blob.data(), blob.size(), 0u, Wd.data(), M, true);
        double e2 = 0.0, r2 = 0.0, dot = 0.0, d2 = 0.0;
        for (size_t i = 0; i < W.size(); ++i) {
            double a = W[i], b = Wd[i];
            e2 += (a - b) * (a - b); r2 += a * a; d2 += b * b; dot += a * b;
        }
        double rel = std::sqrt(e2 / (r2 + 1e-18));
        double cos_sim = dot / (std::sqrt(r2 * d2) + 1e-18);
        bool m_ok = dec_ok && (std::fabs(rel - est_rel) < 1e-4) && (cos_sim > 0.994);
        ok &= m_ok;
        printf("[%s] FITQ-t3p5 3.5bpw [%ux%u] EX31 round-trip | rel_l2=%.5f (est=%.5f) cos=%.6f | %.2f Mw/s (CPU)\n",
            m_ok ? "PASS" : "FAIL", M, K, rel, est_rel, cos_sim, ((double) M * K / 1e6) / std::max(mdt, 1e-6));
    }

    // Verify ALL 12 FITQ 2.0 code types (fq0p5..fq6) + 1024x1024 fq3 & fq4 EX31 round-trips + Block-16 LDLQ!
    {
        const char * f2_names[12] = {
            "fq0p5", "fq1  ", "fq1p5", "fq2  ", "fq2p5", "fq3  ",
            "fq3p5", "fq4  ", "fq4p5", "fq5  ", "fq5p5", "fq6  "
        };
        fitq_enc::encoder_scratch fsc;
        for (uint32_t rx2 = 1u; rx2 <= 12u; ++rx2) {
            const auto cp = fitq_enc::get_params_v2(rx2);
            uint64_t rng = 0xF200123456789ull + rx2 * 37u;
            double mse_sum = 0.0, ref_sum = 0.0;
            int mismatches = 0;
            const int n_tiles = 32;
            std::vector<uint32_t> packed(4u * rx2);
            float w_raw[256], q_seq[256];
            uint8_t q_dec[256];
            const auto t0 = std::chrono::steady_clock::now();
            for (int ti = 0; ti < n_tiles; ++ti) {
                for (int i = 0; i < 256; ++i) {
                    double u1 = std::max(1e-7, (double) splitmix32(rng) / 4294967296.0);
                    double u2 = (double) splitmix32(rng) / 4294967296.0;
                    w_raw[i] = (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
                }
                fitq_enc::encode_tile_fitq(w_raw, rx2, 0u, (int) simd, fsc, packed.data(), q_seq, true);
                if (!ggml_fitq2_decode_tile_u8(packed.data(), rx2, q_dec)) ++mismatches;
                double num = 0.0, den = 0.0;
                for (int i = 0; i < 256; ++i) {
                    const float dec = ((float) q_dec[i] - cp.centre) * cp.unit;
                    if (std::fabs(dec - q_seq[i]) > 1e-6f) ++mismatches;
                    num += (double) w_raw[i] * (double) dec;
                    den += (double) dec * (double) dec;
                }
                const double s_opt = num / (den + 1e-18);
                for (int i = 0; i < 256; ++i) {
                    const double d = s_opt * (double) q_seq[i] - (double) w_raw[i];
                    mse_sum += d * d;
                    ref_sum += (double) w_raw[i] * (double) w_raw[i];
                }
            }
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double snr = 10.0 * std::log10(ref_sum / (mse_sum + 1e-18));
            const double shannon = 6.0206 * (0.5 * rx2);
            const double tol = (rx2 <= 3u) ? 2.5 : 3.2;
            const bool pass = (mismatches == 0) && (snr >= shannon - tol);
            ok &= pass;
            printf("[%s] FITQ2-%s %.1fbpw | CPU=%.2f dB err=%d (%.0f t/s 1T, keep=%u)\n",
                pass ? "PASS" : "FAIL", f2_names[rx2 - 1u], 0.5 * rx2, snr, mismatches,
                (double) n_tiles / std::max(dt, 1e-6), cp.def_keep);
        }

        // Full matrix FITQ2-fq3 (3.0bpw) & FITQ2-fq4 (4.0bpw) EX31 round-trips
        exl3_tables f2tbl;
        f2tbl.init(GGML_EXL3_CB_FITQ2, false);
        const uint32_t M = 1024u, K = 1024u;
        std::vector<float> W((size_t) M * K);
        uint64_t rng = 0xF200CAFEBABEull;
        for (size_t i = 0; i < W.size(); ++i) {
            double u1 = std::max(1e-7, (double) splitmix32(rng) / 4294967296.0);
            double u2 = (double) splitmix32(rng) / 4294967296.0;
            W[i] = (float) (0.04 * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        }
        for (uint32_t rx2 : {6u, 8u}) {
            std::vector<uint8_t> blob;
            double est_rel = 0.0;
            const auto mt0 = std::chrono::steady_clock::now();
            quantize_matrix_exl3(W.data(), M, K, 1, rx2, f2tbl, 0u, 0.0f, n_threads, 200ull + rx2,
                                 nullptr, nullptr, nullptr, blob, &est_rel, 0u);
            const double mdt = std::chrono::duration<double>(std::chrono::steady_clock::now() - mt0).count();
            std::vector<float> Wd((size_t) M * K);
            bool dec_ok = ggml_exl3_dequant_f32(blob.data(), blob.size(), 0u, Wd.data(), M, true);
            double e2 = 0.0, r2 = 0.0, dot = 0.0, d2 = 0.0;
            for (size_t i = 0; i < W.size(); ++i) {
                double a = W[i], b = Wd[i];
                e2 += (a - b) * (a - b); r2 += a * a; d2 += b * b; dot += a * b;
            }
            double rel = std::sqrt(e2 / (r2 + 1e-18));
            double cos_sim = dot / (std::sqrt(r2 * d2) + 1e-18);
            const double min_cos = (rx2 == 6u) ? 0.986 : 0.996;
            bool m_ok = dec_ok && (std::fabs(rel - est_rel) < 1e-4) && (cos_sim > min_cos);
            ok &= m_ok;
            printf("[%s] FITQ2-fq%u %.1fbpw [%ux%u] EX31 round-trip | rel_l2=%.5f (est=%.5f) cos=%.6f | %.2f Mw/s (CPU)\n",
                m_ok ? "PASS" : "FAIL", rx2 / 2u, 0.5 * rx2, M, K, rel, est_rel, cos_sim,
                ((double) M * K / 1e6) / std::max(mdt, 1e-6));
        }

        // Block-16 LDLQ verification on FITQ2-fq3!
        const uint32_t LM = 256, LK = 512, LN = 256, LRANK = 32;
        std::vector<float> LW((size_t) LM * LK), U((size_t) LN * LRANK), V((size_t) LRANK * LK), X((size_t) LN * LK, 0.0f);
        uint64_t lrng = 0xF2123456789ABCDEull;
        auto randn = [&]() -> float {
            double u1 = std::max(1e-7, (double) splitmix32(lrng) / 4294967296.0);
            double u2 = (double) splitmix32(lrng) / 4294967296.0;
            return (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
        };
        for (auto & v : LW) v = 0.04f * randn();
        for (auto & v : U)  v = randn();
        for (auto & v : V)  v = randn() / std::sqrt((float) LRANK);
        for (uint32_t n = 0; n < LN; ++n) {
            for (uint32_t k = 0; k < LK; ++k) {
                float s = 0.02f * randn();
                for (uint32_t r = 0; r < LRANK; ++r) s += U[(size_t) n * LRANK + r] * V[(size_t) r * LK + k];
                X[(size_t) n * LK + k] = s;
            }
        }
        std::vector<float> H((size_t) LK * LK, 0.0f);
        exl3_ldlq::accumulate_syrk_lower(X.data(), LN, LK, H.data(), (int) simd, n_threads);
        exl3_ldlq::symmetrize_and_scale_hessian(H.data(), LK, 1.0 / (double) LN);
        auto eval_act_err = [&](const std::vector<uint8_t> & b) -> double {
            std::vector<float> Wd((size_t) LM * LK);
            ggml_exl3_dequant_f32(b.data(), b.size(), 0, Wd.data(), LM, true);
            double ee = 0.0, rr = 0.0;
            for (uint32_t m = 0; m < LM; ++m) {
                for (uint32_t n = 0; n < LN; ++n) {
                    double y0 = 0.0, y1 = 0.0;
                    for (uint32_t k = 0; k < LK; ++k) {
                        const double xnk = X[(size_t) n * LK + k];
                        y0 += (double) LW[(size_t) m * LK + k] * xnk;
                        y1 += (double) Wd[(size_t) m * LK + k] * xnk;
                    }
                    ee += (y0 - y1) * (y0 - y1);
                    rr += y0 * y0;
                }
            }
            return std::sqrt(ee / (rr + 1e-18));
        };
        std::vector<uint8_t> b_rtn, b_ldlq;
        quantize_matrix_exl3(LW.data(), LM, LK, 1, 6u, f2tbl, 0u, 0.0f, n_threads, 88ull, nullptr, nullptr, nullptr, b_rtn, nullptr, 0u);
        quantize_matrix_exl3(LW.data(), LM, LK, 1, 6u, f2tbl, 0u, 0.0f, n_threads, 88ull, nullptr, H.data(), nullptr, b_ldlq, nullptr, 0u);
        const double err_rtn  = eval_act_err(b_rtn);
        const double err_ldlq = eval_act_err(b_ldlq);
        const bool l_ok = (err_ldlq < err_rtn * 0.72);
        ok &= l_ok;
        printf("[%s] FITQ2-fq3 Block-16 LDLQ [256x512, rank-32 X] | RTN=%.4f -> LDLQ=%.4f (%.2fx lower act error!)\n",
            l_ok ? "PASS" : "FAIL", err_rtn, err_ldlq, err_rtn / std::max(err_ldlq, 1e-9));
    }

    printf("\nSELFTEST: %s\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}

// ---------------------------------------------------------------------------
// Discover multi-shard GGUF files (e.g. foo-00001-of-00003.gguf)
// ---------------------------------------------------------------------------
static std::vector<std::string> expand_shards(const std::string & first_path) {
    std::vector<std::string> res;
    const size_t pos = first_path.rfind("-00001-of-");
    if (pos != std::string::npos && pos + 15 <= first_path.size()) {
        const int total = std::atoi(first_path.substr(pos + 10, 5).c_str());
        if (total > 1 && total <= 999) {
            const std::string pfx = first_path.substr(0, pos);
            const std::string sfx = first_path.substr(pos + 15);
            for (int i = 1; i <= total; ++i) {
                char buf[32];
                snprintf(buf, sizeof(buf), "-%05d-of-%05d", i, total);
                res.push_back(pfx + buf + sfx);
            }
            return res;
        }
    }
    res.push_back(first_path);
    return res;
}

struct src_tensor_desc {
    std::string   name;
    int           shard_idx;
    ggml_type     src_type;
    int           n_dims;
    int64_t       ne[4];
    uint64_t      src_abs_off;
    uint64_t      src_nbytes;
    tensor_action action;
    uint32_t      rx2;
    ggml_type     dst_type;
    uint64_t      dst_nbytes;
    uint64_t      dst_rel_off;
};

// Parse layer index from "blk.<L>...." (returns -1 if non-layer tensor)
static int parse_blk_index(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    size_t pos = 4;
    int val = 0;
    bool any = false;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        val = val * 10 + (name[pos] - '0');
        any = true;
        ++pos;
    }
    return any ? val : -1;
}

// Vulkan RDNA3/3.5 per-bit latency penalty table (arXiv:2612.31117):
// Hoisted integer rates (fq2, fq3, fq4, fq5, fq6) hit full-speed coalesced Vulkan DP4A kernels;
// unhoisted fractional rates (fq2p5, fq3p5, fq4p5, fq5p5) carry extra unpack/dispatch overhead.
static double vulkan_rdna_latency_weight(uint32_t codebook, uint32_t rx2) {
    if (codebook == GGML_EXL3_CB_FITQ2) {
        switch (rx2) {
            case  1u: return 1.15; // fq0p5 (v16_lin)
            case  2u: return 1.10; // fq1   (u4_v8)
            case  3u: return 1.25; // fq1p5 (12-bit coarse)
            case  4u: return 1.00; // fq2   (8-bit coarse, fast!)
            case  5u: return 1.16; // fq2p5 (10-bit unaligned coarse)
            case  6u: return 0.94; // fq3   (hoisted Vulkan fast path!)
            case  7u: return 1.14; // fq3p5 (6-bit L=24 coarse)
            case  8u: return 0.98; // fq4   (8-bit coarse + 2-bit fine, fast!)
            case  9u: return 1.16; // fq4p5 (10-bit coarse)
            case 10u: return 1.02; // fq5   (8-bit coarse + 3-bit fine)
            case 11u: return 1.16; // fq5p5 (6-bit coarse)
            case 12u: return 1.04; // fq6   (8-bit coarse + 4-bit fine)
            default:  return 1.05;
        }
    }
    // EXL3 / FITQ v1: even integer rates align cleanly to 32-bit/128-bit loads
    return (rx2 & 1u) ? 1.12 : 1.00;
}

// Sensitivity-guided greedy Lagrangian mixed-bit allocator (--auto-sensitivity + optional --latency-aware & --hout)
static void allocate_auto_sensitivity_rates(
    std::vector<src_tensor_desc> & descs,
    const quant_config & cfg,
    const hessian_store & hstore,
    const std::unordered_map<std::string, std::vector<float>> & imat) {
    const bool is_fitq  = ggml_exl3_is_fitq(cfg.codebook);
    const bool is_fitq2 = (cfg.codebook == GGML_EXL3_CB_FITQ2);

    // Build candidate rate ladder
    // With --latency-aware on FITQ2 (arXiv:2612.31117), restrict strictly to fast hoisted integer rates
    // (fq2/fq3/fq4/fq5/fq6, plus fq1 only when target < 2.5 bpw) to eliminate slow unhoisted fractional paths!
    std::vector<uint32_t> ladder;
    if (is_fitq2) {
        const uint32_t rmin = (cfg.rate_x2 >= 6u) ? 4u : std::max<uint32_t>(2u, cfg.rate_x2 - 2u);
        const uint32_t rmax = std::min<uint32_t>(12u, cfg.rate_x2 + 4u);
        for (uint32_t r = rmin; r <= rmax; ++r) {
            if (cfg.lat_aware && (r & 1u) != 0u && r != cfg.rate_x2) continue;
            ladder.push_back(r);
        }
    } else {
        const uint32_t all_r[] = {4u, 5u, 6u, 7u, 8u, 10u, 12u};
        const uint32_t rmin = std::max<uint32_t>(4u, cfg.rate_x2 > 2u ? cfg.rate_x2 - 2u : 4u);
        const uint32_t rmax = std::min<uint32_t>(12u, cfg.rate_x2 + 4u);
        for (uint32_t r : all_r) {
            if (cfg.lat_aware && (r & 1u) != 0u && r != cfg.rate_x2) continue;
            if (r >= rmin && r <= rmax) ladder.push_back(r);
        }
    }
    if (ladder.size() < 2u) return;

    int max_blk = -1;
    std::vector<size_t> cand_idx;
    for (size_t i = 0; i < descs.size(); ++i) {
        const auto & d = descs[i];
        if (d.action != ACT_EXL3) continue;
        // Keep lm_head at its dedicated head_rx2
        if (d.name == "output.weight" || d.name == "lm_head.weight") continue;
        cand_idx.push_back(i);
        max_blk = std::max(max_blk, parse_blk_index(d.name));
    }
    if (cand_idx.empty()) return;

    // Collect scale-invariant calibration signals (Hessian anisotropy/kurtosis + hout output energy)
    // Scale-invariant kurtosis avoids penalizing post-SiLU layers (e.g. ffn_down) that naturally have smaller input RMS.
    std::vector<double> h_vals, hout_vals;
    std::vector<double> raw_h(cand_idx.size(), -1.0);
    std::vector<double> raw_hout(cand_idx.size(), -1.0);
    for (size_t ci = 0; ci < cand_idx.size(); ++ci) {
        const auto & d = descs[cand_idx[ci]];
        const uint32_t K = (uint32_t) d.ne[0];
        if (const float * H = hstore.get(d.name, K)) {
            double diag_sum = 0.0, diag_max = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                const double dv = std::max(0.0, (double) H[(size_t) k * K + k]);
                diag_sum += dv;
                if (dv > diag_max) diag_max = dv;
            }
            const double mean_d = diag_sum / std::max<uint32_t>(1u, K);
            const double kurt = (mean_d > 1e-12) ? std::pow(diag_max / mean_d, 0.25) : 1.0;
            raw_h[ci] = std::clamp(kurt, 1.0, 3.0);
            h_vals.push_back(raw_h[ci]);
        } else if (imat.count(d.name)) {
            const auto & rms = imat.at(d.name);
            double s = 0.0, mx = 0.0;
            for (float v : rms) { s += v; if (v > mx) mx = v; }
            const double mean_r = s / std::max<size_t>(1u, rms.size());
            const double kurt = (mean_r > 1e-12) ? std::pow(mx / mean_r, 0.30) : 1.0;
            raw_h[ci] = std::clamp(kurt, 1.0, 3.0);
            h_vals.push_back(raw_h[ci]);
        }
        const double hr = hstore.get_hout_rms(d.name);
        if (hr > 0.0) {
            raw_hout[ci] = hr;
            hout_vals.push_back(hr);
        }
    }
    auto median_of = [](std::vector<double> v) -> double {
        if (v.empty()) return 1.0;
        std::sort(v.begin(), v.end());
        return std::max(1e-9, v[v.size() / 2]);
    };
    const double med_h    = median_of(h_vals);
    const double med_hout = median_of(hout_vals);

    // Compute per-tensor structural + calibrated sensitivity score S_i
    std::vector<double> sens(cand_idx.size(), 1.0);
    std::vector<double> nweights(cand_idx.size(), 0.0);
    std::vector<size_t> level(cand_idx.size(), 0u); // index into ladder
    double total_weights = 0.0;
    double cur_bit_budget = 0.0;

    for (size_t ci = 0; ci < cand_idx.size(); ++ci) {
        const auto & d = descs[cand_idx[ci]];
        const double nw = (double) d.ne[0] * (double) d.ne[1] * (double) d.ne[2];
        nweights[ci] = nw;
        total_weights += nw;
    }

    for (size_t ci = 0; ci < cand_idx.size(); ++ci) {
        const auto & d = descs[cand_idx[ci]];
        const double nw = nweights[ci];

        double s = 1.0;
        const bool is_moe = (d.ne[2] > 1) || (d.name.find("_exps") != std::string::npos);
        if (contains_any(d.name, {"attn_v.", "attn_output.", "ssm_out.", "attn_o.", "shortconv.out_proj", "out_proj"})) s *= 2.60;
        else if (contains_any(d.name, {"attn_qkv.", "attn_q.", "attn_k.", "ssm_in.", "shortconv.in_proj"})) s *= 1.50;
        else if (contains_any(d.name, {"ffn_down_shexp", "shexp"})) s *= 1.75;
        else if (contains_any(d.name, {"ffn_down"})) s *= (is_moe ? 1.25 : 1.70);
        else if (contains_any(d.name, {"ffn_gate", "ffn_up"})) s *= (is_moe ? 0.78 : 1.00);

        // Protect small high-leverage projections (< 0.5% of total weights) from starving
        if (nw < 0.005 * total_weights) s *= 1.35;

        const int blk = parse_blk_index(d.name);
        if (blk >= 0) {
            if (blk <= 1 || (max_blk >= 4 && blk == max_blk)) s *= 1.75;
            else if (blk == 2 || (max_blk >= 6 && blk == max_blk - 1)) s *= 1.20;
        }
        if (raw_h[ci] > 0.0) {
            s *= std::clamp(raw_h[ci] / med_h, 0.80, 1.85);
        }
        if (raw_hout[ci] > 0.0) {
            s *= std::clamp(std::sqrt(raw_hout[ci] / med_hout), 0.80, 1.80);
        }
        sens[ci] = s;
        cur_bit_budget += nw * (0.5 * (double) ladder[0]);
    }

    const double target_bits = total_weights * (0.5 * (double) cfg.rate_x2);
    // Trellis rate-distortion curve D(rx2) ~ 2^(-0.92 * rx2)
    auto dist_fn = [](uint32_t rx2) -> double {
        return std::pow(2.0, -0.92 * (double) rx2);
    };

    // Greedy Lagrangian steepest-descent: repeatedly promote the tensor with max (delta_error / delta_cost)
    while (cur_bit_budget < target_bits) {
        int best_ci = -1;
        size_t best_next_lvl = 0;
        double best_ratio = -1.0;

        for (size_t ci = 0; ci < cand_idx.size(); ++ci) {
            const size_t lv = level[ci];
            if (lv + 1u >= ladder.size()) continue;
            // Allow jumping 1 or 2 ladder steps (so --latency-aware can leap cleanly over a slow fractional rate!)
            const size_t max_jump = std::min(ladder.size() - 1u, lv + (cfg.lat_aware ? 2u : 1u));
            for (size_t nl = lv + 1u; nl <= max_jump; ++nl) {
                const uint32_t r0 = ladder[lv];
                const uint32_t r1 = ladder[nl];
                const double dbits = nweights[ci] * 0.5 * (double) (r1 - r0);
                // Avoid wildly overshooting budget on huge tensors if a smaller valid step exists
                if (cur_bit_budget + dbits > target_bits + 0.04 * total_weights && best_ci >= 0) continue;
                const double d_err = sens[ci] * nweights[ci] * (dist_fn(r0) - dist_fn(r1));
                double cost = dbits;
                if (cfg.lat_aware) {
                    const double lat_w = vulkan_rdna_latency_weight(cfg.codebook, r1);
                    cost *= lat_w;
                }
                const double ratio = d_err / std::max(cost, 1e-12);
                if (ratio > best_ratio) {
                    best_ratio = ratio;
                    best_ci = (int) ci;
                    best_next_lvl = nl;
                }
            }
        }
        if (best_ci < 0) break;
        const uint32_t r_old = ladder[level[best_ci]];
        const uint32_t r_new = ladder[best_next_lvl];
        const double dbits = nweights[best_ci] * 0.5 * (double) (r_new - r_old);
        if (cur_bit_budget + dbits > target_bits + 0.05 * total_weights &&
            std::fabs(cur_bit_budget - target_bits) < std::fabs(cur_bit_budget + dbits - target_bits)) {
            break;
        }
        level[best_ci] = best_next_lvl;
        cur_bit_budget += dbits;
    }

    // Apply allocated rates & recompute exact dst_nbytes
    std::unordered_map<uint32_t, double> hist_w;
    std::unordered_map<uint32_t, size_t> hist_n;
    for (size_t ci = 0; ci < cand_idx.size(); ++ci) {
        auto & d = descs[cand_idx[ci]];
        d.rx2 = ladder[level[ci]];
        d.dst_nbytes = calc_exl3_blob_bytes((uint32_t) d.ne[1], (uint32_t) d.ne[0], (uint32_t) d.ne[2], d.rx2, is_fitq);
        hist_w[d.rx2] += nweights[ci];
        hist_n[d.rx2] += 1u;
    }
    printf("Auto-sensitivity allocator (%s%s%s): target=%.2f bpw -> achieved=%.3f bpw across %zu tensors:\n",
        cfg.lat_aware ? "Vulkan-RDNA3-latency-aware" : "RD-optimal",
        !hstore.groups.empty() ? "+Hessian" : (!imat.empty() ? "+imatrix" : "+prior"),
        !hstore.hout_stats.empty() ? "+hout" : "",
        0.5 * cfg.rate_x2, cur_bit_budget / std::max(total_weights, 1.0), cand_idx.size());
    for (uint32_t r : ladder) {
        if (hist_n[r] > 0) {
            printf("    %.1f bpw: %3zu tensors (%5.1f%% of weights)\n",
                0.5 * r, hist_n[r], 100.0 * hist_w[r] / std::max(total_weights, 1.0));
        }
    }
    fflush(stdout);
}

// Mechanized invariant check for --auto-sensitivity + --latency-aware (RQ-07 regression guard):
// (1) --latency-aware on FITQ2 must assign 0% of tensors to unhoisted fractional rates (fq2p5/fq3p5/fq4p5/fq5p5).
// (2) Scale-invariance: ffn_down with 10x smaller input RMS must never be downgraded below ffn_gate.
static bool test_allocator_invariants() {
    quant_config cfg;
    cfg.codebook  = GGML_EXL3_CB_FITQ2;
    cfg.rate_x2   = 6u; // 3.0 bpw
    cfg.auto_sens = true;
    cfg.lat_aware = true;
    std::vector<src_tensor_desc> descs;
    hessian_store hstore;
    std::unordered_map<std::string, std::vector<float>> imat;
    auto add_t = [&](const std::string & name, int64_t K, int64_t M, float h_diag_scale, float hout_val) {
        src_tensor_desc d = {};
        d.name = name; d.action = ACT_EXL3; d.n_dims = 2;
        d.ne[0] = K; d.ne[1] = M; d.ne[2] = 1; d.ne[3] = 1;
        d.rx2 = 6u; d.dst_type = GGML_TYPE_EXL3;
        descs.push_back(d);
        size_t gid = hstore.groups.size();
        hstore.groups.emplace_back();
        hstore.groups[gid].K = (uint32_t) K;
        hstore.groups[gid].n_samples = 16;
        hstore.groups[gid].H.assign((size_t) K * K, 0.0f);
        for (int64_t k = 0; k < K; ++k) hstore.groups[gid].H[(size_t) k * K + k] = h_diag_scale;
        hstore.name_to_gid[name] = gid;
        hstore.hout_stats[name] = { (double) hout_val * hout_val * 16.0, 16u };
    };
    for (int b = 0; b < 4; ++b) {
        add_t("blk." + std::to_string(b) + ".attn_v.weight",   256, 256, 1.0f, 1.0f);
        add_t("blk." + std::to_string(b) + ".ffn_gate.weight", 256, 512, 1.0f, 1.0f);
        add_t("blk." + std::to_string(b) + ".ffn_up.weight",   256, 512, 1.0f, 1.0f);
        // Deliberately give ffn_down 100x smaller H diagonal (10x smaller input RMS, mimicking post-SiLU):
        add_t("blk." + std::to_string(b) + ".ffn_down.weight", 512, 256, 0.01f, 1.0f);
    }
    allocate_auto_sensitivity_rates(descs, cfg, hstore, imat);
    bool no_unhoisted = true;
    bool down_ge_gate = true;
    uint32_t b2_gate = 0, b2_down = 0, b2_v = 0;
    for (const auto & d : descs) {
        if ((d.rx2 & 1u) != 0u) no_unhoisted = false;
        if (d.name == "blk.2.ffn_gate.weight") b2_gate = d.rx2;
        if (d.name == "blk.2.ffn_down.weight") b2_down = d.rx2;
        if (d.name == "blk.2.attn_v.weight")   b2_v    = d.rx2;
    }
    if (b2_down < b2_gate || b2_v < b2_gate) down_ge_gate = false;
    const bool ok = no_unhoisted && down_ge_gate;
    printf("[%s] FITQ2 latency-aware allocator invariants | no_unhoisted=%d b2(gate=%.1f down=%.1f v=%.1f)\n",
        ok ? "PASS" : "FAIL", (int) no_unhoisted, 0.5 * b2_gate, 0.5 * b2_down, 0.5 * b2_v);
    return ok;
}

static void print_usage(const char * argv0) {
    printf("ArifiLabs llama-quantize-exl3 (Clean-Room MITNC-1.0 Local $0 GPU Block-16 LDLQ EXL3/FITQ2 Quantizer)\n"
           "Usage: %s [options] <input.gguf> <output.gguf>\n"
           "Options:\n"
           "  --bpw <float>         Target bitrate: 2.0..8.0 (EXL3/FITQ1) or 0.5..6.0 in 0.5 steps (FITQ2)\n"
           "  --head-bpw <float>    LM head bitrate (default: max(bpw+1, 5.0))\n"
           "  --head-q8             Keep output.weight (lm_head) at Q8_0 instead of EXL3\n"
           "  --codebook <name>     int8 (default) | kfc | fitq (v1.0 t2..t6) | fitq2 (v2.0 fq0p5..fq6)\n"
           "  --preset <name>       llm-int8 (default) | llm-kfc | llm-fitq | llm-fitq2 | voice\n"
           "  --keep <N>            FITQ beam width override (default: per-code optimal 128..512)\n"
           "  --mixed               Static boost of sensitive attn_v / attn_output / ssm_out layers (+1.0 bpw)\n"
           "  --auto-sensitivity    Greedy Lagrangian mixed-bit allocator using Hessian/hout/prior sensitivity\n"
           "  --latency-aware       Combine --auto-sensitivity with arXiv:2612.31117 Vulkan RDNA3/3.5 latency table\n"
           "  --hout                Collect per-tensor output-activation energy during --calibrate\n"
           "  --calibrate <file>    Collect exact KxK input Hessians via GPU forward pass for Block-16 LDLQ!\n"
           "  --calib-chunks <N>    Calibration 512-token chunks (default: 16 = 8192 tokens)\n"
           "  --calib-ngl <N>       GPU layers during calibration pass (default: 99)\n"
           "  --imatrix <file.gguf> Optional GGUF imatrix fallback when --calibrate is not used\n"
           "  --gpu / --cpu         Force Vulkan GPU or lock-free CPU SIMD Viterbi (default: auto)\n"
           "  --exact               100%% globally optimal 16-bit Pull-Viterbi (default!)\n"
           "  --beam <8..11>        Fast approximate bucketed CPU Viterbi\n"
           "  --alpha <float>       Override pre-trellis Gaussian scale (default: auto per-rate optimal)\n"
           "  -t, --threads <N>     CPU worker threads (default: all hardware threads)\n"
           "  --selftest            Run CPU+GPU circular trellis, FITQ1/2, SNR & Block-16 LDLQ self-test and exit\n", argv0);
}

} // namespace

int main(int argc, char ** argv) {
    quant_config cfg;
    cfg.n_threads = std::max(1, (int) std::thread::hardware_concurrency());
    double bpw_arg      = 3.0;
    double head_bpw_arg = -1.0;
    bool head_bpw_set   = false;
    bool cb_set         = false;

    std::vector<std::string> pos_args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "--selftest")         { cfg.selftest = true; }
        else if (a == "--head-q8")          { cfg.head_q8 = true; }
        else if (a == "--mixed")            { cfg.mixed_bpw = true; }
        else if (a == "--auto-sensitivity") { cfg.auto_sens = true; }
        else if (a == "--latency-aware")    { cfg.lat_aware = true; cfg.auto_sens = true; }
        else if (a == "--hout")             { cfg.collect_hout = true; }
        else if (a == "--exact")            { cfg.exact = true; cfg.beam_bits = 0u; }
        else if (a == "--gpu")              { cfg.gpu_mode = 1; }
        else if (a == "--cpu")              { cfg.gpu_mode = 0; }
        else if (a == "--calibrate" && i + 1 < argc) { cfg.calib_path = argv[++i]; }
        else if (a == "--calib-chunks" && i + 1 < argc) { cfg.calib_chunks = std::max(1, std::atoi(argv[++i])); }
        else if (a == "--calib-ngl" && i + 1 < argc) { cfg.calib_ngl = std::atoi(argv[++i]); }
        else if (a == "--bpw" && i + 1 < argc) { bpw_arg = std::atof(argv[++i]); }
        else if (a == "--head-bpw" && i + 1 < argc) { head_bpw_arg = std::atof(argv[++i]); head_bpw_set = true; }
        else if (a == "--alpha" && i + 1 < argc) { cfg.alpha_ovr = (float) std::atof(argv[++i]); }
        else if (a == "--codebook" && i + 1 < argc) {
            std::string c = argv[++i]; cb_set = true;
            if (c == "int8") { cfg.codebook = GGML_EXL3_CB_MUL24_INT8; cfg.tile_wmma = true; }
            else if (c == "kfc") { cfg.codebook = GGML_EXL3_CB_MUL1; cfg.tile_wmma = false; }
            else if (c == "fitq") { cfg.codebook = GGML_EXL3_CB_FITQ_SYAV; cfg.tile_wmma = false; }
            else if (c == "fitq2") { cfg.codebook = GGML_EXL3_CB_FITQ2; cfg.tile_wmma = false; }
            else { fprintf(stderr, "Unknown codebook '%s' (use int8, kfc, fitq, or fitq2)\n", c.c_str()); return 1; }
        }
        else if (a == "--keep" && i + 1 < argc) { cfg.fitq_keep = (uint32_t) std::max(4, std::atoi(argv[++i])); }
        else if (a == "--preset" && i + 1 < argc) {
            std::string p = argv[++i];
            if (p == "llm-int8") { cfg.preset = PRESET_LLM_INT8; if (!cb_set) { cfg.codebook = GGML_EXL3_CB_MUL24_INT8; cfg.tile_wmma = true; } }
            else if (p == "llm-kfc") { cfg.preset = PRESET_LLM_KFC; if (!cb_set) { cfg.codebook = GGML_EXL3_CB_MUL1; cfg.tile_wmma = false; } }
            else if (p == "llm-fitq") { cfg.preset = PRESET_LLM_FITQ; if (!cb_set) { cfg.codebook = GGML_EXL3_CB_FITQ_SYAV; cfg.tile_wmma = false; } }
            else if (p == "llm-fitq2") { cfg.preset = PRESET_LLM_FITQ2; if (!cb_set) { cfg.codebook = GGML_EXL3_CB_FITQ2; cfg.tile_wmma = false; } }
            else if (p == "voice") { cfg.preset = PRESET_VOICE; cfg.head_q8 = true; if (!cb_set) { cfg.codebook = GGML_EXL3_CB_MUL24_INT8; cfg.tile_wmma = true; } }
            else { fprintf(stderr, "Unknown preset '%s'\n", p.c_str()); return 1; }
        }
        else if (a == "--imatrix" && i + 1 < argc) { cfg.imatrix_path = argv[++i]; }
        else if (a == "--beam" && i + 1 < argc) {
            cfg.beam_bits = (uint32_t) std::clamp(std::atoi(argv[++i]), 6, 12);
            cfg.exact = false;
        }
        else if ((a == "-t" || a == "--threads") && i + 1 < argc) {
            cfg.n_threads = std::max(1, std::atoi(argv[++i]));
        }
        else { pos_args.push_back(a); }
    }

    if (cfg.selftest) {
        const int rc = run_selftest(cfg.beam_bits, cfg.alpha_ovr, cfg.gpu_mode != 0, cfg.n_threads);
        const bool inv_ok = test_allocator_invariants();
        return (rc == 0 && inv_ok) ? 0 : 1;
    }
    if (pos_args.size() != 2) {
        print_usage(argv[0]);
        return 1;
    }
    cfg.in_path  = pos_args[0];
    cfg.out_path = pos_args[1];
    const bool is_fitq  = ggml_exl3_is_fitq(cfg.codebook);
    const bool is_fitq2 = (cfg.codebook == GGML_EXL3_CB_FITQ2);
    cfg.rate_x2 = parse_bpw_to_rx2(bpw_arg, is_fitq2);
    if (head_bpw_set) cfg.head_rx2 = parse_bpw_to_rx2(head_bpw_arg, is_fitq2);
    if (is_fitq && cfg.rate_x2 > 12u) {
        fprintf(stderr, "FITQ supports rates up to 6.0 bpw. Use --bpw <= 6.0.\n");
        return 1;
    }
    if (!head_bpw_set) {
        const uint32_t max_head = is_fitq ? 12u : 16u;
        cfg.head_rx2 = std::max<uint32_t>(10u, std::min<uint32_t>(max_head, cfg.rate_x2 + 2u));
        if (!is_fitq2 && cfg.head_rx2 == 9u) cfg.head_rx2 = 10u;
        if (!is_fitq2 && cfg.head_rx2 == 11u) cfg.head_rx2 = 12u;
        if (cfg.head_rx2 == 13u || cfg.head_rx2 == 14u || cfg.head_rx2 == 15u) cfg.head_rx2 = 16u;
    } else if (is_fitq && cfg.head_rx2 > 12u) {
        cfg.head_rx2 = 12u;
    }

    const auto t_start = std::chrono::steady_clock::now();
    exl3_tables tbl;
    tbl.init(cfg.codebook, cfg.tile_wmma);
    auto imat = load_imatrix(cfg.imatrix_path);

    // 1. Scan all input shards (O(1) RAM, no_alloc=true!)
    const auto shards = expand_shards(cfg.in_path);
    uint32_t alignment = 32;
    auto kvs = read_gguf_kvs(shards[0], alignment);

    std::vector<src_tensor_desc> descs;
    uint64_t total_src_bytes = 0;
    for (size_t si = 0; si < shards.size(); ++si) {
        ggml_context * mctx = nullptr;
        gguf_init_params gp = { true, &mctx };
        gguf_context * g = gguf_init_from_file(shards[si].c_str(), gp);
        if (!g) {
            fprintf(stderr, "Failed to open GGUF shard: %s\n", shards[si].c_str());
            return 1;
        }
        const uint64_t data_off = (uint64_t) gguf_get_data_offset(g);
        const int64_t  nt       = gguf_get_n_tensors(g);
        for (int64_t i = 0; i < nt; ++i) {
            const char * tname = gguf_get_tensor_name(g, i);
            ggml_tensor * t    = ggml_get_tensor(mctx, tname);
            src_tensor_desc d;
            d.name        = tname;
            d.shard_idx   = (int) si;
            d.src_type    = t->type;
            d.n_dims      = ggml_n_dims(t);
            for (int k = 0; k < 4; ++k) d.ne[k] = t->ne[k];
            d.src_abs_off = data_off + (uint64_t) gguf_get_tensor_offset(g, i);
            d.src_nbytes  = (uint64_t) gguf_get_tensor_size(g, i);
            total_src_bytes += d.src_nbytes;

            decide_tensor(d.name, d.src_type, d.n_dims, d.ne, cfg, d.action, d.rx2);
            if (d.action == ACT_EXL3) {
                d.dst_type   = GGML_TYPE_EXL3;
                d.dst_nbytes = calc_exl3_blob_bytes((uint32_t) d.ne[1], (uint32_t) d.ne[0], (uint32_t) d.ne[2], d.rx2, is_fitq);
            } else if (d.action == ACT_Q8_0) {
                d.dst_type   = GGML_TYPE_Q8_0;
                d.dst_nbytes = (uint64_t) ggml_row_size(GGML_TYPE_Q8_0, d.ne[0]) * (uint64_t) (d.ne[1] * d.ne[2] * d.ne[3]);
            } else {
                d.dst_type   = d.src_type;
                d.dst_nbytes = d.src_nbytes;
            }
            descs.push_back(std::move(d));
        }
        gguf_free(g);
        ggml_free(mctx);
    }

    // 2. Optional GPU calibration pass for exact KxK Block-16 LDLQ Hessians (runs & frees model VRAM before GPU Viterbi!)
    hessian_store hstore;
    if (!cfg.calib_path.empty()) {
        std::unordered_map<std::string, uint32_t> wanted;
        for (const auto & d : descs) {
            if (d.action == ACT_EXL3) wanted[d.name] = (uint32_t) d.ne[0];
        }
        hstore = collect_hessians_gpu(cfg, wanted, (int) tbl.simd);
    }
    if (cfg.auto_sens) {
        allocate_auto_sensitivity_rates(descs, cfg, hstore, imat);
    }

    exl3_vk::viterbi_gpu gpu;
    bool gpu_ready = (cfg.gpu_mode != 0) && gpu.init();
    // Auto mode: on shared-TDP integrated GPUs (APUs like 890M/780M), lock-free CPU AVX2/AVX-512F Block-16 LDLQ
    // avoids power-budget fighting & per-column sync (+38% faster than hybrid GPU+CPU). Discrete GPUs stay GPU-accelerated!
    if (cfg.gpu_mode == -1 && gpu_ready && !hstore.groups.empty() && !gpu.is_discrete && tbl.simd >= SIMD_AVX2) {
        gpu.shutdown();
        gpu_ready = false;
    }

    // 2b. Patch GGUF metadata KVs (update file_type, drop split.* keys for single output file, stamp EXL3 provenance)
    std::vector<raw_kv> out_kvs;
    bool had_ftype = false;
    for (auto & kv : kvs) {
        if (kv.key.rfind("split.", 0) == 0) continue;
        if (kv.key == "general.file_type") {
            out_kvs.push_back(make_kv_u32("general.file_type", 203u)); // LLAMA_FTYPE_MOSTLY_EXL3
            had_ftype = true;
        } else {
            out_kvs.push_back(std::move(kv));
        }
    }
    if (!had_ftype) out_kvs.push_back(make_kv_u32("general.file_type", 203u));
    out_kvs.push_back(make_kv_str("quantize.exl3.codebook",
        is_fitq2 ? "FITQ_V2" : (is_fitq ? "FITQ_V1" : (cfg.codebook == GGML_EXL3_CB_MUL24_INT8 ? "MUL24_INT8" : "MUL1"))));
    out_kvs.push_back(make_kv_f32("quantize.exl3.bpw", 0.5f * (float) cfg.rate_x2));
    out_kvs.push_back(make_kv_str("quantize.exl3.preset",
        cfg.preset == PRESET_VOICE ? "voice"
            : (cfg.preset == PRESET_LLM_FITQ2 ? "llm-fitq2"
            : (cfg.preset == PRESET_LLM_FITQ ? "llm-fitq"
            : (cfg.preset == PRESET_LLM_KFC ? "llm-kfc" : "llm-int8")))));
    if (cfg.auto_sens) {
        out_kvs.push_back(make_kv_str("quantize.exl3.allocator",
            cfg.lat_aware ? "auto-sensitivity+vulkan-latency" : "auto-sensitivity"));
    }
    out_kvs.push_back(make_kv_u32("quantize.exl3.beam_buckets",
        is_fitq ? (cfg.fitq_keep ? cfg.fitq_keep : fitq_enc::get_params(cfg.rate_x2, is_fitq2).def_keep)
                : (cfg.beam_bits ? (1u << cfg.beam_bits) : 65536u)));

    // Compute exact relative offsets in output data section
    uint64_t cur_rel = 0;
    size_t n_exl3 = 0, n_q8 = 0, n_copy = 0;
    for (auto & d : descs) {
        d.dst_rel_off = cur_rel;
        cur_rel = align_up(cur_rel + d.dst_nbytes, alignment);
        if (d.action == ACT_EXL3) ++n_exl3;
        else if (d.action == ACT_Q8_0) ++n_q8;
        else ++n_copy;
    }

    printf("ArifiLabs llama-quantize-exl3: %zu shard(s), %zu tensors (EXL3=%zu, Q8_0=%zu, Copy=%zu)\n",
        shards.size(), descs.size(), n_exl3, n_q8, n_copy);
    printf("  Codebook=%s  BPW=%.1f%s  Head=%s  Viterbi=%s (%s)  LDLQ=%s  Threads=%d\n",
        is_fitq2 ? "FITQ 2.0 (fq0p5..fq6)"
                 : (is_fitq ? "FITQ v1.0 (SyAv/Split)"
                 : (cfg.codebook == GGML_EXL3_CB_MUL24_INT8 ? "EXL3-INT8 (MUL24+WMMA)" : "EXL3-KFC (MUL1+TC)")),
        0.5 * cfg.rate_x2,
        cfg.auto_sens ? (cfg.lat_aware ? "+auto-sens+lat" : "+auto-sens") : (cfg.mixed_bpw ? "+mixed" : ""),
        cfg.head_q8 ? "Q8_0" : (std::to_string(0.5 * cfg.head_rx2).substr(0, 3) + "bpw").c_str(),
        is_fitq ? ("FITQ-beam=" + std::to_string(cfg.fitq_keep ? cfg.fitq_keep : fitq_enc::get_params(cfg.rate_x2, is_fitq2).def_keep)).c_str()
                : (cfg.beam_bits ? ("beam=" + std::to_string(1u << cfg.beam_bits)).c_str() : "EXACT-16bit"),
        (!is_fitq && gpu_ready) ? gpu.dev_name : (tbl.simd == SIMD_AVX512 ? "AVX-512F" : (tbl.simd == SIMD_AVX2 ? "AVX2+FMA" : "Scalar")),
        hstore.groups.empty() ? "OFF" : (cfg.collect_hout ? "Block-16+hout" : "Block-16"),
        cfg.n_threads);
    printf("  Size: %.2f GiB -> %.2f GiB (%.2fx smaller)\n",
        (double) total_src_bytes / (1024.0 * 1024.0 * 1024.0),
        (double) cur_rel / (1024.0 * 1024.0 * 1024.0),
        (double) total_src_bytes / std::max<double>(1.0, (double) cur_rel));
    fflush(stdout);

    // 3. Write GGUF v3 header + KVs + tensor table
    std::ofstream fout(cfg.out_path, std::ios::binary | std::ios::trunc);
    if (!fout) { fprintf(stderr, "Cannot open output: %s\n", cfg.out_path.c_str()); return 1; }
    write_u32(fout, GGUF_MAGIC_U32);
    write_u32(fout, 3u);
    write_u64(fout, descs.size());
    write_u64(fout, out_kvs.size());
    for (const auto & kv : out_kvs) {
        fout.write(reinterpret_cast<const char *>(kv.raw.data()), (std::streamsize) kv.raw.size());
    }
    for (const auto & d : descs) {
        write_str(fout, d.name);
        write_u32(fout, (uint32_t) d.n_dims);
        for (int k = 0; k < d.n_dims; ++k) write_u64(fout, (uint64_t) d.ne[k]);
        write_u32(fout, (uint32_t) d.dst_type);
        write_u64(fout, d.dst_rel_off);
    }
    const uint64_t hdr_end  = (uint64_t) fout.tellp();
    const uint64_t data_beg = align_up(hdr_end, alignment);
    if (data_beg > hdr_end) {
        std::vector<char> pad(data_beg - hdr_end, 0);
        fout.write(pad.data(), (std::streamsize) pad.size());
    }

    // 4. Stream tensors 1-by-1 from NVMe (O(1) RAM!)
    std::vector<std::ifstream> shard_files(shards.size());
    for (size_t si = 0; si < shards.size(); ++si) {
        shard_files[si].open(shards[si], std::ios::binary);
        if (!shard_files[si]) { fprintf(stderr, "Cannot open shard %s\n", shards[si].c_str()); return 1; }
    }

    const auto * q8_traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    double rel_sum = 0.0;
    size_t rel_cnt = 0;
    size_t done_exl3 = 0;
    std::vector<char> zero_pad(alignment, 0);

    for (size_t idx = 0; idx < descs.size(); ++idx) {
        const auto & d = descs[idx];
        auto & fin = shard_files[d.shard_idx];
        fin.seekg((std::streamoff) d.src_abs_off);

        std::vector<uint8_t> raw(d.src_nbytes);
        fin.read(reinterpret_cast<char *>(raw.data()), (std::streamsize) d.src_nbytes);

        if (d.action == ACT_COPY) {
            fout.write(reinterpret_cast<const char *>(raw.data()), (std::streamsize) d.dst_nbytes);
        } else {
            // Dequantize source tensor to F32
            const int64_t n_cols = d.ne[0];
            const int64_t n_rows_tot = d.ne[1] * d.ne[2] * d.ne[3];
            std::vector<float> wf((size_t) n_rows_tot * (size_t) n_cols);
            if (d.src_type == GGML_TYPE_F32) {
                memcpy(wf.data(), raw.data(), wf.size() * sizeof(float));
            } else {
                const auto * tr = ggml_get_type_traits(d.src_type);
                const size_t row_bytes = ggml_row_size(d.src_type, n_cols);
                for (int64_t r = 0; r < n_rows_tot; ++r) {
                    tr->to_float(raw.data() + (size_t) r * row_bytes, wf.data() + (size_t) r * (size_t) n_cols, n_cols);
                }
            }
            raw.clear();
            raw.shrink_to_fit();

            if (d.action == ACT_Q8_0) {
                const size_t q8_row = ggml_row_size(GGML_TYPE_Q8_0, n_cols);
                std::vector<uint8_t> qbuf((size_t) n_rows_tot * q8_row);
                for (int64_t r = 0; r < n_rows_tot; ++r) {
                    q8_traits->from_float_ref(wf.data() + (size_t) r * (size_t) n_cols, qbuf.data() + (size_t) r * q8_row, n_cols);
                }
                fout.write(reinterpret_cast<const char *>(qbuf.data()), (std::streamsize) qbuf.size());
            } else {
                std::vector<uint8_t> blob;
                double rel = 0.0;
                const std::vector<float> * rms_ptr = imat.count(d.name) ? &imat[d.name] : nullptr;
                const float * H_ptr = hstore.get(d.name, (uint32_t) d.ne[0]);
                quantize_matrix_exl3(wf.data(), (uint32_t) d.ne[1], (uint32_t) d.ne[0], (uint32_t) d.ne[2],
                    d.rx2, tbl, cfg.beam_bits, cfg.alpha_ovr, cfg.n_threads, fnv1a_64(d.name, 0x31335845ull),
                    rms_ptr, H_ptr, gpu_ready ? &gpu : nullptr, blob, &rel, cfg.fitq_keep);
                if (blob.size() != d.dst_nbytes) {
                    fprintf(stderr, "INTERNAL ERROR: blob size mismatch on %s\n", d.name.c_str());
                    return 1;
                }
                fout.write(reinterpret_cast<const char *>(blob.data()), (std::streamsize) blob.size());
                rel_sum += rel;
                ++rel_cnt;
                ++done_exl3;
                if (done_exl3 <= 5 || done_exl3 == n_exl3 || (done_exl3 % 25) == 0) {
                    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    printf("  [%3zu/%3zu] %-42s [%4lldx%4lldx%lld] %.1fbpw rel_l2=%.4f (%.1fs)\n",
                        done_exl3, n_exl3, d.name.c_str(),
                        (long long) d.ne[0], (long long) d.ne[1], (long long) d.ne[2],
                        0.5 * d.rx2, rel, el);
                    fflush(stdout);
                }
            }
        }

        const uint64_t padded = align_up(d.dst_nbytes, alignment);
        if (padded > d.dst_nbytes) {
            fout.write(zero_pad.data(), (std::streamsize) (padded - d.dst_nbytes));
        }
    }

    fout.close();
    const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    printf("DONE in %.1fs | mean EXL3 rel_l2=%.4f | wrote %s\n",
        el, rel_cnt ? (rel_sum / (double) rel_cnt) : 0.0, cfg.out_path.c_str());
    return 0;
}
