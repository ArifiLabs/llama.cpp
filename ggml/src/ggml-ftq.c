// Clean-room MITNC-1.0 FTQ (GGML_TYPE_FTQ = 202) binary format reader,
// canonical Gaussian-Fibonacci LUT builder, and CPU reference kernels.
// Implemented independently from the public FTQ v1 binary wire specification.

#include "ggml-ftq.h"
#include "ggml-impl.h"
#include "ggml-threading.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline uint16_t ftq_read_u16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

static inline uint32_t ftq_read_u32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static inline uint64_t ftq_read_u64(const uint8_t * p) {
    return (uint64_t) ftq_read_u32(p) | ((uint64_t) ftq_read_u32(p + 4) << 32);
}

static inline float ftq_read_f32(const uint8_t * p) {
    uint32_t u = ftq_read_u32(p);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint64_t ftq_align16(uint64_t x) {
    return (x + 15ull) & ~15ull;
}

static inline uint32_t ftq_align_u32(uint32_t x, uint32_t a) {
    return (x + (a - 1u)) & ~(a - 1u);
}

static inline size_t ftq_lut_entry_count(uint8_t lut_kind) {
    return (lut_kind == GGML_FTQ_LUT_INT8_1024 || lut_kind == GGML_FTQ_LUT_FP16_1024) ? 1024u : 512u;
}

static inline size_t ftq_lut_section_bytes(uint8_t lut_kind) {
    const size_t m = ftq_lut_entry_count(lut_kind);
    return (lut_kind == GGML_FTQ_LUT_INT8_1024 || lut_kind == GGML_FTQ_LUT_INT8_512) ? (m * 2u) : (m * 4u);
}

static inline uint32_t ftq_builtin_lut_offset(uint8_t lut_kind) {
    switch (lut_kind) {
        case GGML_FTQ_LUT_INT8_1024: return 0u;
        case GGML_FTQ_LUT_INT8_512:  return 1024u;
        case GGML_FTQ_LUT_FP16_1024: return 1536u;
        case GGML_FTQ_LUT_FP16_512:  return 2560u;
        default:                     return 0u;
    }
}

bool ggml_ftq_parse_header(const void * hdr_bytes, size_t len, struct ggml_ftq_header * out) {
    if (!hdr_bytes || !out || len < GGML_FTQ_HEADER_BYTES) {
        return false;
    }

    const uint8_t * b = (const uint8_t *) hdr_bytes;
    const uint32_t magic = ftq_read_u32(b + 0);
    if (magic != GGML_FTQ_MAGIC) {
        return false;
    }

    memset(out, 0, sizeof(*out));
    out->format_version = ftq_read_u32(b + 4);
    out->struct_size    = ftq_read_u32(b + 8);
    out->abi_version    = ftq_read_u32(b + 12);
    out->rows           = ftq_read_u32(b + 16);
    out->cols           = ftq_read_u32(b + 20);
    out->flags          = ftq_read_u32(b + 24);
    out->rate_q3        = ftq_read_u16(b + 28);
    out->lut_kind       = b[30];
    out->scale_kind     = b[31];
    out->fine_delta     = ftq_read_f32(b + 32);
    out->lut_id         = ftq_read_u16(b + 36);
    out->lut_version    = ftq_read_u16(b + 38);
    out->payload_bytes  = ftq_read_u64(b + 40);
    out->scales_bytes   = ftq_read_u64(b + 48);
    out->crc32          = ftq_read_u32(b + 56);
    out->flags_ext      = ftq_read_u32(b + 60);

    if (out->format_version != GGML_FTQ_FORMAT_VERSION ||
        out->abi_version    != GGML_FTQ_ABI_VERSION ||
        out->rows == 0u || out->cols == 0u ||
        out->lut_kind > GGML_FTQ_LUT_FP16_512 ||
        out->scale_kind > GGML_FTQ_SCALE_F32 ||
        (out->flags_ext & ~GGML_FTQ_FEXT_HAS_LUT) != 0u) {
        return false;
    }

    const bool is_row_tile = (out->flags & GGML_FTQ_FLAG_ROW_TILE) != 0u;
    const bool is_var_rate = (out->flags & GGML_FTQ_FLAG_VAR_RATE) != 0u;
    const bool has_rot_in  = (out->flags & GGML_FTQ_FLAG_ROT_IN_128) != 0u;
    const bool has_rot_out = (out->flags & GGML_FTQ_FLAG_ROT_OUT_128) != 0u;
    const bool has_custom  = (out->flags & GGML_FTQ_FLAG_CUSTOM_LUT) != 0u || (out->flags_ext & GGML_FTQ_FEXT_HAS_LUT) != 0u;

    if (is_row_tile && (has_rot_out || is_var_rate)) {
        return false;
    }
    if (!is_var_rate && (out->rate_q3 < 8u || out->rate_q3 > 64u)) {
        return false;
    }
    if (!has_custom) {
        if (out->lut_id != GGML_FTQ_LUT_ID_GAUSS_FIB || out->lut_version != GGML_FTQ_LUT_VER_V1) {
            return false;
        }
    }

    out->padded_rows = is_row_tile ? out->rows : ftq_align_u32(out->rows, has_rot_out ? 128u : 16u);
    out->padded_cols = ftq_align_u32(out->cols, (is_row_tile || has_rot_in) ? 128u : 16u);

    uint64_t off = GGML_FTQ_HEADER_BYTES;
    out->payload_off = off;
    off += ftq_align16(out->payload_bytes);

    out->scales_off = off;
    off += ftq_align16(out->scales_bytes);

    if (out->flags_ext & GGML_FTQ_FEXT_HAS_LUT) {
        out->lut_off = off;
        off += ftq_align16((uint64_t) ftq_lut_section_bytes(out->lut_kind));
    }
    if (has_rot_in) {
        out->signs_in_off = off;
        off += ftq_align16((uint64_t) (out->padded_cols / 8u));
    }
    if (has_rot_out) {
        out->signs_out_off = off;
        off += ftq_align16((uint64_t) (out->padded_rows / 8u));
    }
    if (is_var_rate) {
        out->row_meta_off = off;
        off += ftq_align16((uint64_t) (out->padded_rows / 16u) * 16ull);
    }

    out->blob_bytes = off;
    return true;
}

// Peter Acklam rational approximation to standard normal inverse CDF Phi^-1(p)
// Accurate to < 1.15e-9 across (0, 1).
static double ftq_norm_inv(double p) {
    static const double a[6] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static const double d[4] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };

    const double p_low  = 0.02425;
    const double p_high = 1.0 - p_low;

    if (p < p_low) {
        double q = sqrt(-2.0 * log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
    if (p <= p_high) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    }
    double q = sqrt(-2.0 * log(1.0 - p));
    return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
}

static uint32_t g_ftq_builtin_luts_h2[GGML_FTQ_BUILTIN_LUT_TOTAL_U32];
static uint32_t g_ftq_builtin_lut_i8_signed[GGML_FTQ_BUILTIN_LUT_I8_WORDS];
static bool     g_ftq_builtin_luts_init = false;

static void ftq_build_lut_pair(uint32_t * dst_h2, size_t M, bool is_int8) {
    const double phi = (sqrt(5.0) - 1.0) * 0.5;
    double a_vals[1024];
    double b_vals[1024];
    double max_ab = 0.0;

    for (size_t m = 0; m < M; ++m) {
        const double u = 0.5 + 0.5 * ((double) m + 0.5) / (double) M;
        const double t = (double) m * phi + 0.5 / (double) M;
        const double frac_t = t - floor(t);
        const double v = 0.5 + 0.5 * frac_t;
        const double a = ftq_norm_inv(u);
        const double b = ftq_norm_inv(v);
        a_vals[m] = a;
        b_vals[m] = b;
        if (a > max_ab) max_ab = a;
        if (b > max_ab) max_ab = b;
    }

    if (is_int8) {
        const double scale = 127.0 / max_ab;
        for (size_t m = 0; m < M; ++m) {
            int qa = (int) llround(a_vals[m] * scale);
            int qb = (int) llround(b_vals[m] * scale);
            if (qa < 0) qa = 0; else if (qa > 127) qa = 127;
            if (qb < 0) qb = 0; else if (qb > 127) qb = 127;
            // Exact dyadic factor 2^-6 (1/64): lossless in IEEE binary16.
            uint16_t ha = ggml_fp32_to_fp16((float) qa * (1.0f / 64.0f)) & 0x7FFFu;
            uint16_t hb = ggml_fp32_to_fp16((float) qb * (1.0f / 64.0f)) & 0x7FFFu;
            dst_h2[m] = (uint32_t) ha | ((uint32_t) hb << 16);
            if (M == 1024u) {
                for (uint32_t sa_bit = 0u; sa_bit < 2u; ++sa_bit) {
                    for (uint32_t sb_bit = 0u; sb_bit < 2u; ++sb_bit) {
                        const int8_t sa = sa_bit ? (int8_t) (-qa) : (int8_t) qa;
                        const int8_t sb = sb_bit ? (int8_t) (-qb) : (int8_t) qb;
                        const uint32_t k = (sa_bit << 11) | (sb_bit << 10) | (uint32_t) m;
                        g_ftq_builtin_lut_i8_signed[k] =
                            (uint32_t) (uint8_t) sa | ((uint32_t) (uint8_t) sb << 8);
                    }
                }
            }
        }
    } else {
        for (size_t m = 0; m < M; ++m) {
            uint16_t ha = ggml_fp32_to_fp16((float) a_vals[m]) & 0x7FFFu;
            uint16_t hb = ggml_fp32_to_fp16((float) b_vals[m]) & 0x7FFFu;
            dst_h2[m] = (uint32_t) ha | ((uint32_t) hb << 16);
        }
    }
}

const uint32_t * ggml_ftq_builtin_luts_h2(void) {
    if (!g_ftq_builtin_luts_init) {
        ggml_critical_section_start();
        if (!g_ftq_builtin_luts_init) {
            ftq_build_lut_pair(g_ftq_builtin_luts_h2 + 0u,    1024u, true);
            ftq_build_lut_pair(g_ftq_builtin_luts_h2 + 1024u,  512u, true);
            ftq_build_lut_pair(g_ftq_builtin_luts_h2 + 1536u, 1024u, false);
            ftq_build_lut_pair(g_ftq_builtin_luts_h2 + 2560u,  512u, false);
            g_ftq_builtin_luts_init = true;
        }
        ggml_critical_section_end();
    }
    return g_ftq_builtin_luts_h2;
}

const uint32_t * ggml_ftq_builtin_lut_i8_signed(void) {
    (void) ggml_ftq_builtin_luts_h2();
    return g_ftq_builtin_lut_i8_signed;
}

static inline void ftq_resolve_lut_h2(
        const uint8_t                * blob,
        const struct ggml_ftq_header * hdr,
        uint32_t                     * custom_buf_1024,
        const uint32_t              ** lut_out,
        uint32_t                     * shift_out,
        uint32_t                     * mask_out) {
    const bool is_1024 = (hdr->lut_kind == GGML_FTQ_LUT_INT8_1024 || hdr->lut_kind == GGML_FTQ_LUT_FP16_1024);
    *shift_out = is_1024 ? 21u : 22u;
    *mask_out  = is_1024 ? 1023u : 511u;

    if (hdr->flags_ext & GGML_FTQ_FEXT_HAS_LUT) {
        const size_t M = is_1024 ? 1024u : 512u;
        const uint8_t * lp = blob + hdr->lut_off;
        if (hdr->lut_kind == GGML_FTQ_LUT_INT8_1024 || hdr->lut_kind == GGML_FTQ_LUT_INT8_512) {
            const int8_t * q = (const int8_t *) lp;
            for (size_t m = 0; m < M; ++m) {
                uint16_t ha = ggml_fp32_to_fp16((float) q[2u * m + 0u] * (1.0f / 64.0f)) & 0x7FFFu;
                uint16_t hb = ggml_fp32_to_fp16((float) q[2u * m + 1u] * (1.0f / 64.0f)) & 0x7FFFu;
                custom_buf_1024[m] = (uint32_t) ha | ((uint32_t) hb << 16);
            }
        } else {
            for (size_t m = 0; m < M; ++m) {
                custom_buf_1024[m] = ftq_read_u32(lp + m * 4u) & 0x7FFF7FFFu;
            }
        }
        *lut_out = custom_buf_1024;
    } else {
        *lut_out = ggml_ftq_builtin_luts_h2() + ftq_builtin_lut_offset(hdr->lut_kind);
    }
}

static inline float ftq_load_scale(const uint8_t * blob, const struct ggml_ftq_header * hdr, uint32_t r) {
    const uint8_t * sp = blob + hdr->scales_off;
    if (hdr->scale_kind == GGML_FTQ_SCALE_F16) {
        return GGML_FP16_TO_FP32(ftq_read_u16(sp + (size_t) r * 2u));
    }
    return ftq_read_f32(sp + (size_t) r * 4u);
}

static inline void ftq_emit_pair(
        uint32_t         state,
        const uint32_t * lut_h2,
        uint32_t         shift,
        uint32_t         mask,
        float          * w0,
        float          * w1) {
    const uint32_t h = state * 0x61C88647u;
    const uint32_t idx = (h >> shift) & mask;
    const uint32_t ph2 = lut_h2[idx] ^ (h & 0x80008000u);
    *w0 = GGML_FP16_TO_FP32((uint16_t) (ph2 & 0xFFFFu));
    *w1 = GGML_FP16_TO_FP32((uint16_t) (ph2 >> 16));
}

void ggml_ftq_fwht128_f32(float * v, int64_t padded_len, const uint8_t * signs, bool inverse) {
    const float inv_sqrt128 = 0.08838834764831844f; // 1 / sqrt(128)
    for (int64_t base = 0; base < padded_len; base += 128) {
        float * blk = v + base;
        if (!inverse && signs != NULL) {
            for (int i = 0; i < 128; ++i) {
                const int64_t gi = base + i;
                if ((signs[gi >> 3] >> (gi & 7)) & 1u) {
                    blk[i] = -blk[i];
                }
            }
        }
        for (int step = 1; step < 128; step <<= 1) {
            for (int i = 0; i < 128; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    const float a = blk[i + j];
                    const float b = blk[i + j + step];
                    blk[i + j]        = a + b;
                    blk[i + j + step] = a - b;
                }
            }
        }
        if (inverse && signs != NULL) {
            for (int i = 0; i < 128; ++i) {
                const int64_t gi = base + i;
                const float sgn = ((signs[gi >> 3] >> (gi & 7)) & 1u) ? -inv_sqrt128 : inv_sqrt128;
                blk[i] *= sgn;
            }
        } else {
            for (int i = 0; i < 128; ++i) {
                blk[i] *= inv_sqrt128;
            }
        }
    }
}

static void ftq_decode_tile_16x16(
        const uint8_t  * tb,
        uint32_t         rate_q3,
        float            fine_delta,
        const uint32_t * lut_h2,
        uint32_t         shift,
        uint32_t         mask,
        float            tile[16][16]) {
    const uint32_t fb     = (rate_q3 < 24u) ? 0u : (rate_q3 - 16u) / 8u;
    const uint32_t nc     = (rate_q3 - 8u * fb) * 2u;
    const uint32_t cwords = nc / 2u;
    const uint32_t Bc     = 16u * nc;

    uint32_t cw[24];
    for (uint32_t k = 0; k < cwords; ++k) {
        cw[k] = ftq_read_u32(tb + k * 4u);
    }

    if (nc == 32u) {
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint32_t prev = cw[(r - 1u) & 15u];
            const uint32_t curr = cw[r];
            const uint64_t bits = ((uint64_t) (prev & 0xFFFFu) << 32) | (uint64_t) curr;
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t st = (uint32_t) ((bits >> (28u - 4u * i)) & 0xFFFFu);
                ftq_emit_pair(st, lut_h2, shift, mask, &tile[r][2u * i], &tile[r][2u * i + 1u]);
            }
        }
    } else {
        for (uint32_t r = 0; r < 16u; ++r) {
            for (uint32_t i = 0; i < 8u; ++i) {
                const uint32_t j = r * 8u + i;
                const uint32_t end_b = ((j + 1u) * nc) >> 3;
                const uint32_t start_b = (end_b + Bc - 16u) % Bc;
                const uint32_t wi = start_b >> 5;
                const uint32_t wo = start_b & 31u;
                const uint32_t w_hi = cw[wi];
                const uint32_t w_lo = cw[(wi + 1u) % cwords];
                const uint32_t st = (wo <= 16u)
                    ? ((w_hi >> (16u - wo)) & 0xFFFFu)
                    : (((w_hi << (wo - 16u)) | (w_lo >> (48u - wo))) & 0xFFFFu);
                ftq_emit_pair(st, lut_h2, shift, mask, &tile[r][2u * i], &tile[r][2u * i + 1u]);
            }
        }
    }

    if (fb > 0u) {
        const uint8_t * fp = tb + (size_t) cwords * 4u;
        const float bias = 0.5f * (float) ((1u << fb) - 1u);
        for (uint32_t r = 0; r < 16u; ++r) {
            uint32_t b4_lo = 0u, b4_hi = 0u, b2 = 0u, b1 = 0u;
            switch (fb) {
                case 1u:
                    b1 = ftq_read_u16(fp + r * 2u);
                    break;
                case 2u:
                    b2 = ftq_read_u32(fp + r * 4u);
                    break;
                case 3u:
                    b2 = ftq_read_u32(fp + r * 4u);
                    b1 = ftq_read_u16(fp + 64u + r * 2u);
                    break;
                case 4u:
                    b4_lo = ftq_read_u32(fp + r * 4u);
                    b4_hi = ftq_read_u32(fp + 64u + r * 4u);
                    break;
                case 5u:
                    b4_lo = ftq_read_u32(fp + r * 4u);
                    b4_hi = ftq_read_u32(fp + 64u + r * 4u);
                    b1    = ftq_read_u16(fp + 128u + r * 2u);
                    break;
                case 6u:
                    b4_lo = ftq_read_u32(fp + r * 4u);
                    b4_hi = ftq_read_u32(fp + 64u + r * 4u);
                    b2    = ftq_read_u32(fp + 128u + r * 4u);
                    break;
                default:
                    break;
            }
            for (uint32_t c = 0; c < 16u; ++c) {
                uint32_t u = 0u;
                switch (fb) {
                    case 1u: u = (b1 >> c) & 1u; break;
                    case 2u: u = (b2 >> (2u * c)) & 3u; break;
                    case 3u: u = ((b2 >> (2u * c)) & 3u) | (((b1 >> c) & 1u) << 2); break;
                    case 4u: u = (c < 8u) ? ((b4_lo >> (4u * c)) & 15u) : ((b4_hi >> (4u * (c - 8u))) & 15u); break;
                    case 5u: {
                        uint32_t u4 = (c < 8u) ? ((b4_lo >> (4u * c)) & 15u) : ((b4_hi >> (4u * (c - 8u))) & 15u);
                        u = u4 | (((b1 >> c) & 1u) << 4);
                    } break;
                    case 6u: {
                        uint32_t u4 = (c < 8u) ? ((b4_lo >> (4u * c)) & 15u) : ((b4_hi >> (4u * (c - 8u))) & 15u);
                        u = u4 | (((b2 >> (2u * c)) & 3u) << 4);
                    } break;
                    default: break;
                }
                tile[r][c] += fine_delta * ((float) u - bias);
            }
        }
    }
}

static void ftq_decode_row_tile_1x128(
        const uint8_t  * tb,
        uint32_t         rate_q3,
        float            fine_delta,
        float            row_scale,
        const uint32_t * lut_h2,
        uint32_t         shift,
        uint32_t         mask,
        float            out128[128]) {
    const uint32_t fb = (rate_q3 < 24u) ? 0u : (rate_q3 - 16u) / 8u;
    const uint32_t nc = (rate_q3 - 8u * fb) * 2u;
    const uint32_t Bc = 8u * nc;

    for (uint32_t j = 0; j < 64u; ++j) {
        const uint32_t end_b   = ((j + 1u) * nc) >> 3;
        const uint32_t start_b = (end_b + Bc - 16u) % Bc;
        const uint32_t bi = start_b >> 3;
        const uint32_t bo = start_b & 7u;
        const uint32_t v24 = ((uint32_t) tb[bi] << 16) |
                             ((uint32_t) tb[(bi + 1u) % nc] << 8) |
                             ((uint32_t) tb[(bi + 2u) % nc]);
        const uint32_t st = (v24 >> (8u - bo)) & 0xFFFFu;
        ftq_emit_pair(st, lut_h2, shift, mask, &out128[2u * j], &out128[2u * j + 1u]);
    }

    if (fb > 0u) {
        const uint8_t * fp = tb + nc;
        const float bias = 0.5f * (float) ((1u << fb) - 1u);
        for (uint32_t g = 0; g < 8u; ++g) {
            uint32_t b4_lo = 0u, b4_hi = 0u, b2 = 0u, b1 = 0u;
            switch (fb) {
                case 1u: b1 = ftq_read_u16(fp + g * 2u); break;
                case 2u: b2 = ftq_read_u32(fp + g * 4u); break;
                case 3u: b2 = ftq_read_u32(fp + g * 4u); b1 = ftq_read_u16(fp + 32u + g * 2u); break;
                case 4u: b4_lo = ftq_read_u32(fp + g * 4u); b4_hi = ftq_read_u32(fp + 32u + g * 4u); break;
                case 5u: b4_lo = ftq_read_u32(fp + g * 4u); b4_hi = ftq_read_u32(fp + 32u + g * 4u); b1 = ftq_read_u16(fp + 64u + g * 2u); break;
                case 6u: b4_lo = ftq_read_u32(fp + g * 4u); b4_hi = ftq_read_u32(fp + 32u + g * 4u); b2 = ftq_read_u32(fp + 64u + g * 4u); break;
                default: break;
            }
            for (uint32_t c = 0; c < 16u; ++c) {
                uint32_t u = 0u;
                switch (fb) {
                    case 1u: u = (b1 >> c) & 1u; break;
                    case 2u: u = (b2 >> (2u * c)) & 3u; break;
                    case 3u: u = ((b2 >> (2u * c)) & 3u) | (((b1 >> c) & 1u) << 2); break;
                    case 4u: u = (c < 8u) ? ((b4_lo >> (4u * c)) & 15u) : ((b4_hi >> (4u * (c - 8u))) & 15u); break;
                    case 5u: {
                        uint32_t u4 = (c < 8u) ? ((b4_lo >> (4u * c)) & 15u) : ((b4_hi >> (4u * (c - 8u))) & 15u);
                        u = u4 | (((b1 >> c) & 1u) << 4);
                    } break;
                    case 6u: {
                        uint32_t u4 = (c < 8u) ? ((b4_lo >> (4u * c)) & 15u) : ((b4_hi >> (4u * (c - 8u))) & 15u);
                        u = u4 | (((b2 >> (2u * c)) & 3u) << 4);
                    } break;
                    default: break;
                }
                out128[g * 16u + c] = row_scale * (out128[g * 16u + c] + fine_delta * ((float) u - bias));
            }
        }
    } else {
        for (uint32_t c = 0; c < 128u; ++c) {
            out128[c] *= row_scale;
        }
    }
}

static inline void ftq_get_tile_row_params(
        const uint8_t                * blob,
        const struct ggml_ftq_header * hdr,
        uint32_t                       tr,
        uint64_t                     * row_byte_off_out,
        uint32_t                     * rate_q3_out,
        float                        * fine_delta_out) {
    if (hdr->flags & GGML_FTQ_FLAG_VAR_RATE) {
        const uint8_t * mp = blob + hdr->row_meta_off + (size_t) tr * 16u;
        *row_byte_off_out = ftq_read_u64(mp + 0);
        *fine_delta_out   = ftq_read_f32(mp + 8);
        *rate_q3_out      = ftq_read_u16(mp + 12);
    } else {
        const uint64_t tpr = hdr->padded_cols / 16u;
        *row_byte_off_out = (uint64_t) tr * tpr * (uint64_t) (4u * hdr->rate_q3);
        *rate_q3_out      = hdr->rate_q3;
        *fine_delta_out   = hdr->fine_delta;
    }
}

void ggml_ftq_get_rows_f32(
        const void    * blob_v,
        const int32_t * row_ids,
        int64_t         n_rows,
        float         * dst,
        size_t          dst_row_stride_elems,
        int             ith,
        int             nth) {
    const uint8_t * blob = (const uint8_t *) blob_v;
    struct ggml_ftq_header hdr;
    if (!ggml_ftq_parse_header(blob, GGML_FTQ_HEADER_BYTES, &hdr)) {
        GGML_ABORT("ggml_ftq_get_rows_f32: invalid FTQ header");
    }

    uint32_t custom_lut[1024];
    const uint32_t * lut_h2 = NULL;
    uint32_t shift = 0u, mask = 0u;
    ftq_resolve_lut_h2(blob, &hdr, custom_lut, &lut_h2, &shift, &mask);

    const bool is_row_tile = (hdr.flags & GGML_FTQ_FLAG_ROW_TILE) != 0u;
    const bool has_rot_in  = (hdr.flags & GGML_FTQ_FLAG_ROT_IN_128) != 0u;
    const uint8_t * signs_in = has_rot_in ? (blob + hdr.signs_in_off) : NULL;

    float * row_tmp = has_rot_in ? (float *) malloc((size_t) hdr.padded_cols * sizeof(float)) : NULL;

    for (int64_t ir = ith; ir < n_rows; ir += nth) {
        const int32_t rid = row_ids[ir];
        GGML_ASSERT(rid >= 0 && (uint32_t) rid < hdr.rows);
        float * out_row = dst + (size_t) ir * dst_row_stride_elems;
        float * work = has_rot_in ? row_tmp : out_row;

        if (is_row_tile) {
            const uint32_t tpr    = hdr.padded_cols / 128u;
            const uint32_t tbytes = 2u * hdr.rate_q3;
            const float row_scale = ftq_load_scale(blob, &hdr, (uint32_t) rid);
            const uint8_t * rp = blob + hdr.payload_off + (size_t) rid * tpr * tbytes;
            float buf128[128];
            for (uint32_t t = 0; t < tpr; ++t) {
                ftq_decode_row_tile_1x128(rp + (size_t) t * tbytes, hdr.rate_q3, hdr.fine_delta, row_scale, lut_h2, shift, mask, buf128);
                const uint32_t c0 = t * 128u;
                const uint32_t lim = has_rot_in ? 128u : (c0 + 128u <= hdr.cols ? 128u : hdr.cols - c0);
                memcpy(work + c0, buf128, (size_t) lim * sizeof(float));
            }
        } else {
            const uint32_t tr = (uint32_t) rid / 16u;
            const uint32_t lr = (uint32_t) rid & 15u;
            const uint32_t tpr = hdr.padded_cols / 16u;
            uint64_t row_off = 0u;
            uint32_t rq3 = 0u;
            float fd = 0.0f;
            ftq_get_tile_row_params(blob, &hdr, tr, &row_off, &rq3, &fd);
            const uint32_t tbytes = 4u * rq3;
            const float row_scale = ftq_load_scale(blob, &hdr, (uint32_t) rid);
            const uint8_t * rp = blob + hdr.payload_off + row_off;
            float tile[16][16];
            for (uint32_t tc = 0; tc < tpr; ++tc) {
                ftq_decode_tile_16x16(rp + (size_t) tc * tbytes, rq3, fd, lut_h2, shift, mask, tile);
                const uint32_t c0 = tc * 16u;
                const uint32_t lim = has_rot_in ? 16u : (c0 + 16u <= hdr.cols ? 16u : hdr.cols - c0);
                for (uint32_t c = 0; c < lim; ++c) {
                    work[c0 + c] = row_scale * tile[lr][c];
                }
            }
        }

        if (has_rot_in) {
            // Stored row is w' = w * R_in^T => w = w' * R_in => since R_in = H * diag(s),
            // (w' * H) * diag(s) == inverse FWHT (diag(s) * H * w'^T)!
            ggml_ftq_fwht128_f32(work, hdr.padded_cols, signs_in, true);
            memcpy(out_row, work, (size_t) hdr.cols * sizeof(float));
        }
    }

    free(row_tmp);
}

void ggml_ftq_dequant_f32(
        const void * blob_v,
        float      * dst,
        int64_t      row_start,
        int64_t      n_rows,
        bool         keep_rotated_padded) {
    const uint8_t * blob = (const uint8_t *) blob_v;
    struct ggml_ftq_header hdr;
    if (!ggml_ftq_parse_header(blob, GGML_FTQ_HEADER_BYTES, &hdr)) {
        GGML_ABORT("ggml_ftq_dequant_f32: invalid FTQ header");
    }

    uint32_t custom_lut[1024];
    const uint32_t * lut_h2 = NULL;
    uint32_t shift = 0u, mask = 0u;
    ftq_resolve_lut_h2(blob, &hdr, custom_lut, &lut_h2, &shift, &mask);

    const uint32_t out_cols = keep_rotated_padded ? hdr.padded_cols : hdr.cols;
    const uint32_t tpr = hdr.padded_cols / 16u;
    const uint32_t tr0 = (uint32_t) row_start / 16u;
    const uint32_t tr1 = (uint32_t) ((row_start + n_rows + 15) / 16);

    float tile[16][16];
    for (uint32_t tr = tr0; tr < tr1; ++tr) {
        uint64_t row_off = 0u;
        uint32_t rq3 = 0u;
        float fd = 0.0f;
        ftq_get_tile_row_params(blob, &hdr, tr, &row_off, &rq3, &fd);
        const uint32_t tbytes = 4u * rq3;
        const uint8_t * rp = blob + hdr.payload_off + row_off;

        float scales[16];
        for (uint32_t r = 0; r < 16u; ++r) {
            const uint32_t gr = tr * 16u + r;
            scales[r] = (gr < hdr.padded_rows) ? ftq_load_scale(blob, &hdr, gr) : 0.0f;
        }

        for (uint32_t tc = 0; tc < tpr; ++tc) {
            ftq_decode_tile_16x16(rp + (size_t) tc * tbytes, rq3, fd, lut_h2, shift, mask, tile);
            const uint32_t c0 = tc * 16u;
            const uint32_t lim = (c0 + 16u <= out_cols) ? 16u : (c0 < out_cols ? out_cols - c0 : 0u);
            for (uint32_t r = 0; r < 16u; ++r) {
                const int64_t gr = (int64_t) (tr * 16u + r);
                if (gr >= row_start && gr < row_start + n_rows) {
                    float * out_row = dst + (size_t) (gr - row_start) * out_cols + c0;
                    const float sc = scales[r];
                    for (uint32_t c = 0; c < lim; ++c) {
                        out_row[c] = sc * tile[r][c];
                    }
                }
            }
        }
    }
}

void ggml_ftq_mul_mat_f32(
        const void  * blob_v,
        const float * x,
        int64_t       n_tokens,
        size_t        x_row_stride_elems,
        float       * dst,
        size_t        dst_row_stride_elems,
        int64_t       out_rows_limit,
        int           ith,
        int           nth) {
    const uint8_t * blob = (const uint8_t *) blob_v;
    struct ggml_ftq_header hdr;
    if (!ggml_ftq_parse_header(blob, GGML_FTQ_HEADER_BYTES, &hdr)) {
        GGML_ABORT("ggml_ftq_mul_mat_f32: invalid FTQ header");
    }
    GGML_ASSERT((hdr.flags & GGML_FTQ_FLAG_ROW_TILE) == 0u);

    uint32_t custom_lut[1024];
    const uint32_t * lut_h2 = NULL;
    uint32_t shift = 0u, mask = 0u;
    ftq_resolve_lut_h2(blob, &hdr, custom_lut, &lut_h2, &shift, &mask);

    const bool has_rot_in  = (hdr.flags & GGML_FTQ_FLAG_ROT_IN_128) != 0u;
    const bool has_rot_out = (hdr.flags & GGML_FTQ_FLAG_ROT_OUT_128) != 0u;
    const uint32_t pcols   = hdr.padded_cols;
    const uint32_t prows   = hdr.padded_rows;
    const uint32_t tpr     = pcols / 16u;
    const uint32_t eff_rows = (out_rows_limit > 0 && (uint64_t) out_rows_limit < hdr.rows)
        ? (uint32_t) out_rows_limit
        : hdr.rows;
    const uint32_t n_tr    = has_rot_out ? (prows / 16u) : ((eff_rows + 15u) / 16u);

    // Prepare rotated/padded X per token on stack/heap if needed
    float * x_rot = NULL;
    if (has_rot_in || pcols != hdr.cols) {
        x_rot = (float *) malloc((size_t) n_tokens * pcols * sizeof(float));
        for (int64_t t = 0; t < n_tokens; ++t) {
            float * xr = x_rot + (size_t) t * pcols;
            memcpy(xr, x + (size_t) t * x_row_stride_elems, (size_t) hdr.cols * sizeof(float));
            if (pcols > hdr.cols) {
                memset(xr + hdr.cols, 0, (size_t) (pcols - hdr.cols) * sizeof(float));
            }
            if (has_rot_in) {
                ggml_ftq_fwht128_f32(xr, pcols, blob + hdr.signs_in_off, false);
            }
        }
    }

    const float * x_use = x_rot ? x_rot : x;
    const size_t x_stride = x_rot ? (size_t) pcols : x_row_stride_elems;

    if (!has_rot_out) {
        // Parallelize across 16-row tile-rows
        float tile[16][16];
        for (uint32_t tr = (uint32_t) ith; tr < n_tr; tr += (uint32_t) nth) {
            uint64_t row_off = 0u;
            uint32_t rq3 = 0u;
            float fd = 0.0f;
            ftq_get_tile_row_params(blob, &hdr, tr, &row_off, &rq3, &fd);
            const uint32_t tbytes = 4u * rq3;
            const uint8_t * rp = blob + hdr.payload_off + row_off;

            float scales[16];
            for (uint32_t r = 0; r < 16u; ++r) {
                const uint32_t gr = tr * 16u + r;
                scales[r] = (gr < eff_rows) ? ftq_load_scale(blob, &hdr, gr) : 0.0f;
            }

            // Process tokens in blocks of 8 to maximize tile reuse in registers
            for (int64_t t0 = 0; t0 < n_tokens; t0 += 8) {
                const int64_t tb_n = (t0 + 8 <= n_tokens) ? 8 : (n_tokens - t0);
                float acc[8][16];
                memset(acc, 0, sizeof(acc));

                for (uint32_t tc = 0; tc < tpr; ++tc) {
                    ftq_decode_tile_16x16(rp + (size_t) tc * tbytes, rq3, fd, lut_h2, shift, mask, tile);
                    const uint32_t c0 = tc * 16u;
                    for (int64_t bt = 0; bt < tb_n; ++bt) {
                        const float * xt = x_use + (size_t) (t0 + bt) * x_stride + c0;
                        for (uint32_t r = 0; r < 16u; ++r) {
                            float s = 0.0f;
                            for (uint32_t c = 0; c < 16u; ++c) {
                                s += tile[r][c] * xt[c];
                            }
                            acc[bt][r] += s;
                        }
                    }
                }

                for (int64_t bt = 0; bt < tb_n; ++bt) {
                    float * dt = dst + (size_t) (t0 + bt) * dst_row_stride_elems;
                    for (uint32_t r = 0; r < 16u; ++r) {
                        const uint32_t gr = tr * 16u + r;
                        if (gr < eff_rows) {
                            dt[gr] = acc[bt][r] * scales[r];
                        }
                    }
                }
            }
        }
    } else {
        // Output-rotated: parallelize across 128-row blocks (8 tile-rows) so inverse FWHT-128 runs independently per block!
        const uint32_t n_blk128 = prows / 128u;
        const uint8_t * signs_out = blob + hdr.signs_out_off;
        float tile[16][16];
        for (uint32_t b128 = (uint32_t) ith; b128 < n_blk128; b128 += (uint32_t) nth) {
            for (int64_t t = 0; t < n_tokens; ++t) {
                float y128[128];
                memset(y128, 0, sizeof(y128));
                const float * xt = x_use + (size_t) t * x_stride;

                for (uint32_t sub = 0; sub < 8u; ++sub) {
                    const uint32_t tr = b128 * 8u + sub;
                    uint64_t row_off = 0u;
                    uint32_t rq3 = 0u;
                    float fd = 0.0f;
                    ftq_get_tile_row_params(blob, &hdr, tr, &row_off, &rq3, &fd);
                    const uint32_t tbytes = 4u * rq3;
                    const uint8_t * rp = blob + hdr.payload_off + row_off;

                    for (uint32_t tc = 0; tc < tpr; ++tc) {
                        ftq_decode_tile_16x16(rp + (size_t) tc * tbytes, rq3, fd, lut_h2, shift, mask, tile);
                        const uint32_t c0 = tc * 16u;
                        for (uint32_t r = 0; r < 16u; ++r) {
                            float s = 0.0f;
                            for (uint32_t c = 0; c < 16u; ++c) {
                                s += tile[r][c] * xt[c0 + c];
                            }
                            y128[sub * 16u + r] += s;
                        }
                    }
                    for (uint32_t r = 0; r < 16u; ++r) {
                        y128[sub * 16u + r] *= ftq_load_scale(blob, &hdr, tr * 16u + r);
                    }
                }

                ggml_ftq_fwht128_f32(y128, 128, signs_out + (size_t) b128 * 16u, true);
                float * dt = dst + (size_t) t * dst_row_stride_elems;
                const uint32_t r0 = b128 * 128u;
                for (uint32_t r = 0; r < 128u && r0 + r < eff_rows; ++r) {
                    dt[r0 + r] = y128[r];
                }
            }
        }
    }

    free(x_rot);
}

void ggml_ftq_mul_mat_id_f32(
        const void    * src0_base,
        size_t          expert_stride_bytes,
        int64_t         n_experts,
        const float   * x_base,
        size_t          x_nb1_elems,
        size_t          x_nb2_elems,
        int64_t         x_ne1,
        const int32_t * ids_base,
        size_t          ids_nb1_elems,
        int64_t         n_expert_used,
        int64_t         n_tokens,
        float         * dst_base,
        size_t          dst_nb1_elems,
        size_t          dst_nb2_elems,
        int             ith,
        int             nth) {
    const uint8_t * s0 = (const uint8_t *) src0_base;
    const int64_t total_pairs = n_tokens * n_expert_used;
    for (int64_t p = 0; p < total_pairs; ++p) {
        const int64_t tok  = p / n_expert_used;
        const int64_t slot = p % n_expert_used;
        const int32_t eid  = ids_base[(size_t) tok * ids_nb1_elems + (size_t) slot];
        GGML_ASSERT(eid >= 0 && eid < n_experts);
        const uint8_t * expert_blob = s0 + (size_t) eid * expert_stride_bytes;
        const float * x_row = x_base + (size_t) tok * x_nb2_elems + (size_t) (slot % x_ne1) * x_nb1_elems;
        float * d_row = dst_base + (size_t) tok * dst_nb2_elems + (size_t) slot * dst_nb1_elems;
        ggml_ftq_mul_mat_f32(expert_blob, x_row, 1, 0, d_row, 0, 0, ith, nth);
    }
}
