#pragma once

// Clean-room MITNC-1.0 Block-16 LDLQ Hessian Linear Algebra Engine for llama-quantize-exl3.
// Implements:
//   - Fast symmetric rank-k update H += X^T X (AVX-512F / AVX2 / scalar)
//   - Double Hadamard-128 Hessian rotation H_rot = H_128 * D_u * H * D_u * H_128
//   - Adaptive-damped Cholesky factorization H_rot = C * C^T
//   - Exact Block-16 unit lower-triangular factor L_B (H_rot = L_B * D_B * L_B^T)
//   - Fast rank-16 LDLQ error propagation: W_work[:, 0:c0] += Delta_bk * L_B[c0:c0+16, 0:c0]
//   - Exact H-weighted closed-form row scale refinement: sv_opt = (w H q^T) / (q H q^T)

#include "ggml-exl3.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define EXL3_LDLQ_X86 1
#else
#define EXL3_LDLQ_X86 0
#endif

namespace exl3_ldlq {

static inline void had128_norm_vec(float * x) {
    ggml_exl3_had128_f32(x);
    for (int i = 0; i < 128; ++i) {
        x[i] *= GGML_EXL3_HAD_SCALE;
    }
}

// ---------------------------------------------------------------------------
// Dot product helpers (AVX-512F / AVX2 / scalar)
// ---------------------------------------------------------------------------
static inline float dot_f32_scalar(const float * a, const float * b, uint32_t n) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += (double) a[i] * (double) b[i];
    return (float) s;
}

#if EXL3_LDLQ_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
static inline float dot_f32_avx512(const float * a, const float * b, uint32_t n) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    uint32_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    for (; i + 16u <= n; i += 16u) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    }
    float res = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

__attribute__((target("avx2,fma")))
static inline float dot_f32_avx2(const float * a, const float * b, uint32_t n) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(s0);
    __m128 hi = _mm256_extractf128_ps(s0, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float res = _mm_cvtss_f32(s);
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

__attribute__((target("avx512f")))
static inline void fmadd_row_avx512(float * __restrict dst, const float * __restrict src, float scale, uint32_t n) {
    const __m512 vs = _mm512_set1_ps(scale);
    uint32_t i = 0;
    for (; i + 32u <= n; i += 32u) {
        _mm512_storeu_ps(dst + i,      _mm512_fmadd_ps(_mm512_loadu_ps(src + i),      vs, _mm512_loadu_ps(dst + i)));
        _mm512_storeu_ps(dst + i + 16, _mm512_fmadd_ps(_mm512_loadu_ps(src + i + 16), vs, _mm512_loadu_ps(dst + i + 16)));
    }
    for (; i + 16u <= n; i += 16u) {
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(_mm512_loadu_ps(src + i), vs, _mm512_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) dst[i] += scale * src[i];
}

__attribute__((target("avx2,fma")))
static inline void fmadd_row_avx2(float * __restrict dst, const float * __restrict src, float scale, uint32_t n) {
    const __m256 vs = _mm256_set1_ps(scale);
    uint32_t i = 0;
    for (; i + 16u <= n; i += 16u) {
        _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(_mm256_loadu_ps(src + i),     vs, _mm256_loadu_ps(dst + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(_mm256_loadu_ps(src + i + 8), vs, _mm256_loadu_ps(dst + i + 8)));
    }
    for (; i < n; ++i) dst[i] += scale * src[i];
}
#endif

static inline void fmadd_row(float * dst, const float * src, float scale, uint32_t n, int simd_level) {
#if EXL3_LDLQ_X86 && (defined(__GNUC__) || defined(__clang__))
    if (simd_level == 2) { fmadd_row_avx512(dst, src, scale, n); return; }
    if (simd_level == 1) { fmadd_row_avx2  (dst, src, scale, n); return; }
#else
    (void) simd_level;
#endif
    for (uint32_t i = 0; i < n; ++i) dst[i] += scale * src[i];
}

static inline float dot_f32(const float * a, const float * b, uint32_t n, int simd_level) {
#if EXL3_LDLQ_X86 && (defined(__GNUC__) || defined(__clang__))
    if (simd_level == 2) return dot_f32_avx512(a, b, n);
    if (simd_level == 1) return dot_f32_avx2  (a, b, n);
#else
    (void) simd_level;
#endif
    return dot_f32_scalar(a, b, n);
}

// ---------------------------------------------------------------------------
// Fast multi-threaded symmetric rank-k update: H[K, K] += X^T * X (X is [N, K] row-major)
// Writes lower triangle i >= j; caller mirrors to full symmetric matrix after all chunks finish.
// ---------------------------------------------------------------------------
static void accumulate_syrk_lower(
    const float * X,     // [N, K] row-major
    uint32_t      N,
    uint32_t      K,
    float       * H,     // [K, K] row-major (lower triangle updated)
    int           simd_level,
    int           n_threads) {
    const int n_workers = std::max(1, std::min<int>(n_threads, (int) ((K + 31u) / 32u)));
    auto worker = [&](int tid) {
        // Assign interleaved 16-row strips so triangular load is balanced across all threads!
        for (uint32_t i0 = (uint32_t) tid * 16u; i0 < K; i0 += (uint32_t) n_workers * 16u) {
            const uint32_t i1 = std::min(K, i0 + 16u);
            for (uint32_t n = 0; n < N; ++n) {
                const float * xn = X + (size_t) n * K;
                for (uint32_t i = i0; i < i1; ++i) {
                    const float xi = xn[i];
                    if (xi != 0.0f) {
                        fmadd_row(H + (size_t) i * K, xn, xi, i + 1u, simd_level);
                    }
                }
            }
        }
    };
    if (n_workers <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> ths;
        ths.reserve(n_workers);
        for (int t = 0; t < n_workers; ++t) ths.emplace_back(worker, t);
        for (auto & th : ths) th.join();
    }
}

static void symmetrize_and_scale_hessian(float * H, uint32_t K, double inv_n) {
    for (uint32_t i = 0; i < K; ++i) {
        float * hi = H + (size_t) i * K;
        for (uint32_t j = 0; j < i; ++j) {
            const float v = (float) ((double) hi[j] * inv_n);
            hi[j] = v;
            H[(size_t) j * K + i] = v;
        }
        hi[i] = (float) ((double) hi[i] * inv_n);
    }
}

// ---------------------------------------------------------------------------
// Rotate symmetric H [K, K] into padded H_rot = H_128 * D_u * H_pad * D_u * H_128 [pad_cols, pad_cols]
// and factor into Block-16 unit lower-triangular L_B [pad_cols, pad_cols] (H_rot = L_B * D_B * L_B^T).
// ---------------------------------------------------------------------------
static bool build_ldlq_block16_L(
    const float        * H_in,      // [K, K] symmetric PSD
    uint32_t             K,
    uint32_t             pad_cols,
    const float        * suh,       // [pad_cols]
    int                  simd_level,
    int                  n_threads,
    std::vector<float> & L_B,       // output [pad_cols, pad_cols] lower-triangular (unit 16x16 diag blocks)
    double             * out_damp_used = nullptr) {
    const uint32_t P = pad_cols;
    const uint32_t n_blk = P >> 7;
    const uint32_t kt = P >> 4;

    // 1. Copy H_in into padded H_rot, apply D_u on both sides, compute mean diagonal for damping
    std::vector<float> H_rot((size_t) P * P, 0.0f);
    double diag_sum = 0.0;
    for (uint32_t i = 0; i < K; ++i) {
        diag_sum += std::max(0.0, (double) H_in[(size_t) i * K + i] * (double) suh[i] * (double) suh[i]);
    }
    const double mean_diag = std::max(1e-8, diag_sum / std::max<uint32_t>(1u, K));

    for (uint32_t i = 0; i < P; ++i) {
        float * dst = H_rot.data() + (size_t) i * P;
        if (i < K) {
            const float * src = H_in + (size_t) i * K;
            const float si = suh[i];
            for (uint32_t j = 0; j < K; ++j) {
                dst[j] = src[j] * si * suh[j];
            }
        } else {
            dst[i] = (float) mean_diag;
        }
    }

    // 2. Apply H_128 across every row (right-multiply by H_128), then across every col (left-multiply by H_128)
    auto run_parallel = [&](uint32_t count, auto && fn) {
        const int nw = std::max(1, std::min<int>(n_threads, (int) count));
        if (nw <= 1) { fn(0u, count); return; }
        std::vector<std::thread> ths;
        ths.reserve(nw);
        for (int t = 0; t < nw; ++t) {
            const uint32_t a = (uint32_t) ((uint64_t) count * t / nw);
            const uint32_t b = (uint32_t) ((uint64_t) count * (t + 1) / nw);
            ths.emplace_back(fn, a, b);
        }
        for (auto & th : ths) th.join();
    };

    run_parallel(P, [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            float * row = H_rot.data() + (size_t) r * P;
            for (uint32_t b = 0; b < n_blk; ++b) {
                had128_norm_vec(row + (size_t) b * 128u);
            }
        }
    });
    run_parallel(P, [&](uint32_t c0, uint32_t c1) {
        float col_buf[128];
        for (uint32_t c = c0; c < c1; ++c) {
            for (uint32_t b = 0; b < n_blk; ++b) {
                const uint32_t base = b * 128u;
                for (uint32_t r = 0; r < 128u; ++r) col_buf[r] = H_rot[(size_t) (base + r) * P + c];
                had128_norm_vec(col_buf);
                for (uint32_t r = 0; r < 128u; ++r) H_rot[(size_t) (base + r) * P + c] = col_buf[r];
            }
        }
    });

    // Recompute mean diagonal in rotated domain (identical trace up to rounding)
    double rot_diag_sum = 0.0;
    for (uint32_t i = 0; i < P; ++i) rot_diag_sum += std::max(0.0, (double) H_rot[(size_t) i * P + i]);
    const double rot_mean_diag = std::max(1e-8, rot_diag_sum / (double) P);

    // 3. Adaptive-damped right-looking blocked Cholesky: H_rot + damp*I = C * C^T
    //    Uses 64x64 panel blocking so trailing-matrix SYRK runs in parallel across all threads!
    std::vector<float> C((size_t) P * P);
    const double damps[] = {0.01, 0.02, 0.05, 0.10, 0.25, 0.50};
    bool chol_ok = false;
    double used_damp = 0.01;

    for (double df : damps) {
        used_damp = df;
        // Copy lower triangle of H_rot + damp * rot_mean_diag * I into C
        const float dadd = (float) (df * rot_mean_diag);
        for (uint32_t i = 0; i < P; ++i) {
            memcpy(C.data() + (size_t) i * P, H_rot.data() + (size_t) i * P, (i + 1u) * sizeof(float));
            if (i + 1u < P) memset(C.data() + (size_t) i * P + (i + 1u), 0, (P - i - 1u) * sizeof(float));
            C[(size_t) i * P + i] += dadd;
        }

        bool ok = true;
        const uint32_t BS = 64u;
        for (uint32_t k0 = 0; k0 < P && ok; k0 += BS) {
            const uint32_t k1 = std::min(P, k0 + BS);
            const uint32_t kb = k1 - k0;

            // Factor diagonal panel [k0..k1, k0..k1]
            for (uint32_t j = k0; j < k1; ++j) {
                float * cj = C.data() + (size_t) j * P;
                const double s = (double) cj[j] - (double) dot_f32(cj + k0, cj + k0, j - k0, simd_level);
                if (s <= 1e-12 || !std::isfinite(s)) { ok = false; break; }
                const float diag = (float) std::sqrt(s);
                cj[j] = diag;
                const float inv_d = 1.0f / diag;
                for (uint32_t i = j + 1u; i < k1; ++i) {
                    float * ci = C.data() + (size_t) i * P;
                    const float v = ci[j] - dot_f32(ci + k0, cj + k0, j - k0, simd_level);
                    ci[j] = v * inv_d;
                }
            }
            if (!ok || k1 >= P) break;

            // TRSM on sub-panel C[k1..P, k0..k1] in parallel across rows i in [k1..P)
            run_parallel(P - k1, [&](uint32_t off0, uint32_t off1) {
                for (uint32_t i = k1 + off0; i < k1 + off1; ++i) {
                    float * ci = C.data() + (size_t) i * P;
                    for (uint32_t j = k0; j < k1; ++j) {
                        const float * cj = C.data() + (size_t) j * P;
                        const float v = ci[j] - dot_f32(ci + k0, cj + k0, j - k0, simd_level);
                        ci[j] = v / cj[j];
                    }
                }
            });

            // Trailing SYRK update: C[i, j] -= dot(C[i, k0..k1], C[j, k0..k1]) for k1 <= j <= i < P
            const uint32_t rem = P - k1;
            const int nw = std::max(1, std::min<int>(n_threads, (int) ((rem + 15u) / 16u)));
            auto syrk_worker = [&](int tid) {
                for (uint32_t ri = (uint32_t) tid * 8u; ri < rem; ri += (uint32_t) nw * 8u) {
                    const uint32_t r_end = std::min(rem, ri + 8u);
                    for (uint32_t r = ri; r < r_end; ++r) {
                        const uint32_t i = k1 + r;
                        float * ci = C.data() + (size_t) i * P;
                        const float * cik = ci + k0;
                        for (uint32_t j = k1; j <= i; ++j) {
                            const float * cjk = C.data() + (size_t) j * P + k0;
                            ci[j] -= dot_f32(cik, cjk, kb, simd_level);
                        }
                    }
                }
            };
            if (nw <= 1) {
                syrk_worker(0);
            } else {
                std::vector<std::thread> ths;
                ths.reserve(nw);
                for (int t = 0; t < nw; ++t) ths.emplace_back(syrk_worker, t);
                for (auto & th : ths) th.join();
            }
        }
        if (ok) { chol_ok = true; break; }
    }

    if (!chol_ok) {
        return false;
    }
    if (out_damp_used) *out_damp_used = used_damp;

    // 4. Convert scalar Cholesky C into Block-16 unit lower-triangular L_B:
    //    For each 16x16 block column bk (c0 = bk * 16):
    //      L_B[i, c0..c0+15] = C[i, c0..c0+15] * inv(C[c0..c0+15, c0..c0+15])   for i >= c0 + 16
    //      L_B[c0..c0+15, c0..c0+15] = I_16
    L_B.assign((size_t) P * P, 0.0f);
    for (uint32_t i = 0; i < P; ++i) L_B[(size_t) i * P + i] = 1.0f;

    run_parallel(kt, [&](uint32_t bk0, uint32_t bk1) {
        float invC[16][16];
        for (uint32_t bk = bk0; bk < bk1; ++bk) {
            const uint32_t c0 = bk * 16u;
            memset(invC, 0, sizeof(invC));
            // Invert 16x16 lower-triangular C_kk: invC * C_kk = I
            for (uint32_t r = 0; r < 16u; ++r) {
                const float diag = C[(size_t) (c0 + r) * P + (c0 + r)];
                const float inv_d = 1.0f / diag;
                invC[r][r] = inv_d;
                for (uint32_t col = 0; col < r; ++col) {
                    double sum = 0.0;
                    for (uint32_t k = col; k < r; ++k) {
                        sum += (double) C[(size_t) (c0 + r) * P + (c0 + k)] * (double) invC[k][col];
                    }
                    invC[r][col] = (float) (-sum * (double) inv_d);
                }
            }
            // Multiply C[i, c0..c0+15] * invC (invC is lower triangular -> col <= k < 16)
            for (uint32_t i = c0 + 16u; i < P; ++i) {
                const float * ci = C.data() + (size_t) i * P + c0;
                float * li = L_B.data() + (size_t) i * P + c0;
                for (uint32_t col = 0; col < 16u; ++col) {
                    float sum = 0.0f;
                    for (uint32_t k = col; k < 16u; ++k) {
                        sum += ci[k] * invC[k][col];
                    }
                    li[col] = sum;
                }
            }
        }
    });

    return true;
}

// ---------------------------------------------------------------------------
// Propagate 16-column tile error Delta_bk [128, 16] into remaining cols [0..c0-1]:
//   blk_w_work[r, 0:c0] += sum_{m=0..15} Delta_bk[r, m] * L_B[c0 + m, 0:c0]
// ---------------------------------------------------------------------------
static inline void ldlq_propagate_block16(
    float       * blk_w_work, // [128, P]
    const float * delta_bk,   // [128, 16] = W_rot[:, c0:c0+16] - Q[:, c0:c0+16]
    const float * L_B,        // [P, P]
    uint32_t      P,
    uint32_t      c0,
    int           simd_level) {
    if (c0 == 0u) return;
    for (uint32_t r = 0; r < 128u; ++r) {
        float * wrow = blk_w_work + (size_t) r * P;
        const float * drow = delta_bk + (size_t) r * 16u;
        for (uint32_t m = 0; m < 16u; ++m) {
            const float dm = drow[m];
            if (dm != 0.0f) {
                fmadd_row(wrow, L_B + (size_t) (c0 + m) * P, dm, c0, simd_level);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exact H-weighted optimal scalar gain for one row: sv_opt = (w H q^T) / (q H q^T)
// ---------------------------------------------------------------------------
static inline float solve_sv_opt_hessian(
    const float * w_row, // [K]
    const float * q_row, // [K] (unrotated q * suh)
    const float * H,     // [K, K] symmetric
    uint32_t      K,
    int           simd_level,
    float         fallback_sv) {
    double num = 0.0, den = 0.0;
    for (uint32_t i = 0; i < K; ++i) {
        const float hq = dot_f32(H + (size_t) i * K, q_row, K, simd_level);
        num += (double) w_row[i] * (double) hq;
        den += (double) q_row[i] * (double) hq;
    }
    return (den > 1e-18 && std::isfinite(num / den)) ? (float) (num / den) : fallback_sv;
}

// 128-row batched exact H-weighted optimal scalar gain:
// Reads each row H[i, :] ONCE into L1 cache across all n_rows rows (up to 128x less DRAM traffic!).
static inline void solve_sv_opt_hessian_block(
    const float * W_blk,       // [n_rows, K] row-major
    const float * Q_eff_blk,   // [n_rows, K] row-major (unrotated q * suh)
    const float * H,           // [K, K] symmetric
    uint32_t      n_rows,
    uint32_t      K,
    int           simd_level,
    const float * fallback_sv, // [n_rows]
    float       * out_sv) {    // [n_rows]
    double num[128] = {};
    double den[128] = {};
    for (uint32_t i = 0; i < K; ++i) {
        const float * hi = H + (size_t) i * K;
        for (uint32_t r = 0; r < n_rows; ++r) {
            const float * qr = Q_eff_blk + (size_t) r * K;
            const float hq = dot_f32(hi, qr, K, simd_level);
            num[r] += (double) W_blk[(size_t) r * K + i] * (double) hq;
            den[r] += (double) qr[i] * (double) hq;
        }
    }
    for (uint32_t r = 0; r < n_rows; ++r) {
        out_sv[r] = (den[r] > 1e-18 && std::isfinite(num[r] / den[r]))
            ? (float) (num[r] / den[r])
            : fallback_sv[r];
    }
}

} // namespace exl3_ldlq
