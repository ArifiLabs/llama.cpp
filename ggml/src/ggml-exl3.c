// Clean-room MITNC-1.0 EXL3 (GGML_TYPE_EXL3 = 203) binary blob reader and portable CPU reference.

#include "ggml-exl3.h"
#include "ggml-impl.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline uint32_t exl3_rd_u32(const uint8_t * p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint64_t exl3_rd_u64(const uint8_t * p) {
    uint64_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

bool ggml_exl3_rate_x2_valid(uint32_t rate_x2) {
    return ((rate_x2 & 1u) == 0u && rate_x2 >= 2u && rate_x2 <= 16u) ||
           rate_x2 == 3u || rate_x2 == 5u || rate_x2 == 7u || rate_x2 == 9u;
}

bool ggml_fitq_rate_x2_valid(uint32_t rate_x2) {
    return rate_x2 == 4u || rate_x2 == 5u || rate_x2 == 6u ||
           rate_x2 == 7u || rate_x2 == 8u || rate_x2 == 10u || rate_x2 == 12u;
}

float ggml_fitq_centre_f32(uint32_t rate_x2) {
    switch (rate_x2) {
        case  4u:
        case  5u:
        case  6u: return 32347.0f / 256.0f; /* 126.35546875f */
        case  7u: return  5376.0f / 256.0f; /*  21.0f */
        case  8u: return  7296.0f / 256.0f; /*  28.5f */
        case 10u: return 29312.0f / 256.0f; /* 114.5f */
        case 12u: return 28800.0f / 256.0f; /* 112.5f */
        default:  return 0.0f;
    }
}

static inline uint32_t fitq_stream_bit(const uint32_t * w, int64_t B, int64_t x) {
    x %= B;
    if (x < 0) x += B;
    return (w[x >> 5] >> (31 - (int) (x & 31))) & 1u;
}

static inline uint32_t fitq_window_fast(const uint32_t * w, uint32_t nwords, uint32_t end_bit, int L) {
    const uint32_t B     = nwords << 5;
    const uint32_t start = (end_bit >= (uint32_t) L) ? (end_bit - (uint32_t) L) : (end_bit + B - (uint32_t) L);
    const uint32_t wi    = start >> 5;
    const uint32_t off   = start & 31u;
    uint32_t v;
    if (off == 0u) {
        v = w[wi];
    } else {
        const uint32_t w0 = w[wi];
        const uint32_t w1 = w[(wi + 1u == nwords) ? 0u : (wi + 1u)];
        v = (w0 << off) | (w1 >> (32u - off));
    }
    return (L == 32) ? v : (v >> (32 - L));
}

static inline uint32_t fitq_window(const uint32_t * w, int64_t B, int64_t e, int L) {
    if ((B & 31) == 0 && B >= 32 && e >= 0 && e <= B) {
        return fitq_window_fast(w, (uint32_t) (B >> 5), (uint32_t) e, L);
    }
    uint32_t s = 0u;
    for (int i = 0; i < L; ++i) {
        s = (s << 1) | fitq_stream_bit(w, B, e - L + i);
    }
    return s;
}

static inline uint32_t fitq_word_syav(uint32_t x, uint32_t t) {
    static const uint32_t K[4] = { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu };
    const uint32_t r1 = x * K[t & 3u];
    const uint32_t y  = r1 & 0x87878787u;
    return (y + (y << 4)) + r1;
}

static inline uint32_t fitq_coarse_q2(uint32_t x, uint32_t phase) {
    static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    const uint32_t A = x * K0[phase & 3u];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
}

static inline uint32_t fitq_coarse_q3(uint32_t x, uint32_t phase) {
    static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    static const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };
    const uint32_t A = x * K0[phase & 3u];
    const uint32_t B = x * K1[phase & 3u];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

static inline uint32_t fitq_coarse_q4(uint32_t x, uint32_t phase) {
    static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    static const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };
    const uint32_t A = x * K0[phase & 3u];
    const uint32_t B = x * K1[phase & 3u];
    return (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu) + ((B >> 4) & 0x0F0F0F0Fu);
}

static inline uint32_t fitq_fine_word(const uint32_t * wf, uint32_t t, uint32_t f_bits) {
    if (f_bits == 1u) {
        return (wf[t >> 3] >> (t & 7u)) & 0x01010101u;
    }
    if (f_bits == 2u) {
        return (wf[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    }
    if (f_bits == 3u) {
        const uint32_t g = t >> 3;
        const uint32_t s = t & 7u;
        switch (s) {
            case 0u: return  wf[3u * g + 0u]       & 0x07070707u;
            case 1u: return (wf[3u * g + 0u] >> 3) & 0x07070707u;
            case 2u: return  wf[3u * g + 1u]       & 0x07070707u;
            case 3u: return (wf[3u * g + 1u] >> 3) & 0x07070707u;
            case 4u: return  wf[3u * g + 2u]       & 0x07070707u;
            case 5u: return (wf[3u * g + 2u] >> 3) & 0x07070707u;
            case 6u: return ((wf[3u * g + 0u] >> 6) & 0x03030303u) | ((wf[3u * g + 1u] >> 4) & 0x04040404u);
            default: return ((wf[3u * g + 1u] >> 7) & 0x01010101u) | ((wf[3u * g + 2u] >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4u) {
        const uint32_t u = wf[t >> 1];
        return (t & 1u) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

bool ggml_fitq_check_ring_pad_bits(const uint32_t * words, uint32_t nvals, uint32_t rate_x2) {
    if (!words || nvals == 0u || (nvals & 31u) != 0u || !ggml_fitq_rate_x2_valid(rate_x2)) {
        return false;
    }
    const uint32_t n_steps = nvals >> 2;
    if (rate_x2 <= 6u) {
        const uint32_t kS   = 2u * rate_x2; /* 8, 10, 12 */
        const uint32_t B    = n_steps * kS;
        const uint32_t nw   = (B + 31u) >> 5;
        const uint32_t cpad = 32u * nw - B;
        return !(cpad != 0u && (words[nw - 1u] & ((1u << cpad) - 1u)) != 0u);
    } else {
        const uint32_t kS_c = (rate_x2 == 7u) ? 6u : 8u;
        const uint32_t B_c  = n_steps * kS_c;
        const uint32_t W_c  = (B_c + 31u) >> 5;
        const uint32_t cpad = 32u * W_c - B_c;
        return !(cpad != 0u && (words[W_c - 1u] & ((1u << cpad) - 1u)) != 0u);
    }
}

bool ggml_fitq_decode_ring_u8(const uint32_t * words, uint32_t nvals, uint32_t rate_x2, uint8_t * out_q) {
    if (!words || !out_q || nvals == 0u || (nvals & 31u) != 0u || !ggml_fitq_rate_x2_valid(rate_x2)) {
        return false;
    }
    const uint32_t n_steps = nvals >> 2;
    if (rate_x2 <= 6u) {
        const uint32_t kS = 2u * rate_x2; /* 8, 10, 12 */
        const int64_t  B  = (int64_t) n_steps * kS;
        for (uint32_t t = 0u; t < n_steps; ++t) {
            const uint32_t x = fitq_window(words, B, (int64_t) (t + 1u) * kS, 32);
            const uint32_t r = fitq_word_syav(x, t);
            out_q[4u * t + 0u] = (uint8_t) (r & 0xFFu);
            out_q[4u * t + 1u] = (uint8_t) ((r >>  8) & 0xFFu);
            out_q[4u * t + 2u] = (uint8_t) ((r >> 16) & 0xFFu);
            out_q[4u * t + 3u] = (uint8_t) ((r >> 24) & 0xFFu);
        }
        return true;
    }
    const bool     is_q2  = (rate_x2 == 7u);
    const int      L      = is_q2 ? 24 : 32;
    const uint32_t kS_c   = is_q2 ? 6u : 8u;
    const uint32_t f_bits = (rate_x2 <= 8u) ? 2u : ((rate_x2 == 10u) ? 3u : 4u);
    const uint32_t sc     = (rate_x2 <= 8u) ? 1u : 4u;
    const uint32_t delta  = (rate_x2 <= 8u) ? 4u : ((rate_x2 == 10u) ? 7u : 3u);
    const int64_t  B_c    = (int64_t) n_steps * kS_c;
    const uint32_t W_c    = (uint32_t) ((B_c + 31) / 32);
    const uint32_t * wf   = words + W_c;
    for (uint32_t t = 0u; t < n_steps; ++t) {
        const uint32_t x  = fitq_window(words, B_c, (int64_t) (t + 1u) * kS_c, L);
        const uint32_t cv = is_q2 ? fitq_coarse_q2(x, t) : fitq_coarse_q3(x, t);
        const uint32_t fv = fitq_fine_word(wf, t, f_bits);
        const uint32_t r  = sc * cv + delta * fv;
        out_q[4u * t + 0u] = (uint8_t) (r & 0xFFu);
        out_q[4u * t + 1u] = (uint8_t) ((r >>  8) & 0xFFu);
        out_q[4u * t + 2u] = (uint8_t) ((r >> 16) & 0xFFu);
        out_q[4u * t + 3u] = (uint8_t) ((r >> 24) & 0xFFu);
    }
    return true;
}

bool ggml_fitq2_rate_x2_valid(uint32_t rate_x2) {
    return rate_x2 >= 1u && rate_x2 <= 12u;
}

float ggml_fitq2_centre_f32(uint32_t rate_x2) {
    switch (rate_x2) {
        case  1u: return   384.0f / 256.0f; /*   1.5f (fq0p5) */
        case  2u: return  1920.0f / 256.0f; /*   7.5f (fq1)   */
        case  3u: return  3840.0f / 256.0f; /*  15.0f (fq1p5) */
        case  4u:
        case  5u: return  5760.0f / 256.0f; /*  22.5f (fq2, fq2p5) */
        case  6u: return  4864.0f / 256.0f; /*  19.0f (fq3)   */
        case  7u: return  5376.0f / 256.0f; /*  21.0f (fq3p5) */
        case  8u:
        case  9u: return  7296.0f / 256.0f; /*  28.5f (fq4, fq4p5) */
        case 10u: return 29312.0f / 256.0f; /* 114.5f (fq5)   */
        case 11u: return 24960.0f / 256.0f; /*  97.5f (fq5p5) */
        case 12u: return 30720.0f / 256.0f; /* 120.0f (fq6)   */
        default:  return 0.0f;
    }
}

bool ggml_fitq2_decode_tile_u8(const uint32_t * words, uint32_t rate_x2, uint8_t * out_q) {
    static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
    static const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };
    if (!words || !out_q || !ggml_fitq2_rate_x2_valid(rate_x2)) {
        return false;
    }
    if (rate_x2 == 1u) {
        /* fq0p5: V=16, L=32, kS=8, W=4, v16_lin */
        const int64_t B = 16 * 8;
        for (uint32_t t = 0u; t < 16u; ++t) {
            const uint32_t x = fitq_window(words, B, (int64_t) (t + 1u) * 8, 32);
            const uint32_t a = x * K0[t & 3u];
            for (uint32_t qi = 0u; qi < 4u; ++qi) {
                const uint32_t r = (a >> (2u * qi)) & 0x03030303u;
                for (uint32_t ei = 0u; ei < 4u; ++ei) {
                    out_q[16u * t + 4u * qi + ei] = (uint8_t) ((r >> (8u * ei)) & 0xFFu);
                }
            }
        }
        return true;
    }
    if (rate_x2 == 2u || rate_x2 == 3u) {
        /* fq1 (u4_v8, kS=8, W=8) & fq1p5 (q2_v8, kS=12, W=12) */
        const uint32_t kS = (rate_x2 == 2u) ? 8u : 12u;
        const int64_t  B  = 32 * (int64_t) kS;
        for (uint32_t t = 0u; t < 32u; ++t) {
            const uint32_t x = fitq_window(words, B, (int64_t) (t + 1u) * kS, 32);
            const uint32_t a = x * K0[t & 3u];
            uint32_t ws[2];
            if (rate_x2 == 2u) {
                ws[0] =  a       & 0x0F0F0F0Fu;
                ws[1] = (a >> 4) & 0x0F0F0F0Fu;
            } else {
                const uint32_t b = x * K1[t & 3u];
                ws[0] = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
                ws[1] = (b & 0x0F0F0F0Fu) + ((b >> 4) & 0x0F0F0F0Fu);
            }
            for (uint32_t qi = 0u; qi < 2u; ++qi) {
                for (uint32_t ei = 0u; ei < 4u; ++ei) {
                    out_q[8u * t + 4u * qi + ei] = (uint8_t) ((ws[qi] >> (8u * ei)) & 0xFFu);
                }
            }
        }
        return true;
    }
    /* V=4 codes: fq2..fq6 (rate_x2 = 4..12) */
    uint32_t kS = 8u, f_bits = 0u, fam = 3u, sc = 1u, delta = 0u;
    int L = 32;
    switch (rate_x2) {
        case  4u: kS =  8u; L = 32; f_bits = 0u; fam = 3u; sc = 1u; delta = 0u; break; /* fq2   */
        case  5u: kS = 10u; L = 32; f_bits = 0u; fam = 3u; sc = 1u; delta = 0u; break; /* fq2p5 */
        case  6u: kS =  8u; L = 32; f_bits = 1u; fam = 2u; sc = 1u; delta = 8u; break; /* fq3   */
        case  7u: kS =  6u; L = 24; f_bits = 2u; fam = 2u; sc = 1u; delta = 4u; break; /* fq3p5 */
        case  8u: kS =  8u; L = 32; f_bits = 2u; fam = 3u; sc = 1u; delta = 4u; break; /* fq4   */
        case  9u: kS = 10u; L = 32; f_bits = 2u; fam = 3u; sc = 1u; delta = 4u; break; /* fq4p5 */
        case 10u: kS =  8u; L = 32; f_bits = 3u; fam = 3u; sc = 4u; delta = 7u; break; /* fq5   */
        case 11u: kS =  6u; L = 24; f_bits = 4u; fam = 3u; sc = 3u; delta = 4u; break; /* fq5p5 */
        case 12u: kS =  8u; L = 32; f_bits = 4u; fam = 4u; sc = 3u; delta = 4u; break; /* fq6   */
        default:  return false;
    }
    const int64_t    B_c = 64 * (int64_t) kS;
    const uint32_t   W_c = (uint32_t) (B_c / 32);
    const uint32_t * wf  = words + W_c;
    for (uint32_t t = 0u; t < 64u; ++t) {
        const uint32_t x  = fitq_window(words, B_c, (int64_t) (t + 1u) * kS, L);
        const uint32_t cv = (fam == 2u) ? fitq_coarse_q2(x, t)
                          : (fam == 3u) ? fitq_coarse_q3(x, t)
                                        : fitq_coarse_q4(x, t);
        const uint32_t fv = (f_bits > 0u) ? fitq_fine_word(wf, t, f_bits) : 0u;
        const uint32_t r  = sc * cv + delta * fv;
        out_q[4u * t + 0u] = (uint8_t) (r & 0xFFu);
        out_q[4u * t + 1u] = (uint8_t) ((r >>  8) & 0xFFu);
        out_q[4u * t + 2u] = (uint8_t) ((r >> 16) & 0xFFu);
        out_q[4u * t + 3u] = (uint8_t) ((r >> 24) & 0xFFu);
    }
    return true;
}

static inline float fitq_any_centre_f32(uint32_t codebook, uint32_t rate_x2) {
    return (codebook == GGML_EXL3_CB_FITQ2) ? ggml_fitq2_centre_f32(rate_x2) : ggml_fitq_centre_f32(rate_x2);
}

static inline bool fitq_any_decode_tile_u8(uint32_t codebook, const uint32_t * tile_u32, uint32_t rate_x2, uint8_t * out_q) {
    return (codebook == GGML_EXL3_CB_FITQ2)
        ? ggml_fitq2_decode_tile_u8(tile_u32, rate_x2, out_q)
        : ggml_fitq_decode_ring_u8(tile_u32, 256u, rate_x2, out_q);
}

static inline const float * exl3_get_rscale_ptr(const uint8_t * base, const ggml_exl3_header * h, uint32_t eid) {
    if ((h->flags & GGML_EXL3_FLAG_FITQ_ROW_SCALES) == 0u) {
        return NULL;
    }
    uint64_t off = h->svh_off;
    if ((h->flags & GGML_EXL3_FLAG_HAS_SVH) != 0u) {
        off += (uint64_t) h->n_experts * h->padded_rows * sizeof(ggml_fp16_t);
    }
    return (const float *) (base + off) + (size_t) eid * h->padded_rows;
}

bool ggml_exl3_parse_header(const void * data, size_t max_bytes, ggml_exl3_header * out) {
    if (!data || !out || max_bytes < GGML_EXL3_HEADER_BYTES) {
        return false;
    }
    const uint8_t * b = (const uint8_t *) data;
    out->magic       = exl3_rd_u32(b +  0);
    out->version     = exl3_rd_u32(b +  4);
    out->rows        = exl3_rd_u32(b +  8);
    out->cols        = exl3_rd_u32(b + 12);
    out->padded_rows = exl3_rd_u32(b + 16);
    out->padded_cols = exl3_rd_u32(b + 20);
    out->n_experts   = exl3_rd_u32(b + 24);
    out->codebook    = exl3_rd_u32(b + 28);
    out->rate_x2     = exl3_rd_u32(b + 32);
    out->flags       = exl3_rd_u32(b + 36);
    out->trellis_off = exl3_rd_u64(b + 40);
    out->suh_off     = exl3_rd_u64(b + 48);
    out->svh_off     = exl3_rd_u64(b + 56);
    out->meta_off    = exl3_rd_u64(b + 64);
    out->blob_bytes  = exl3_rd_u64(b + 72);

    if (out->magic != GGML_EXL3_MAGIC || out->version != GGML_EXL3_VERSION) {
        return false;
    }
    if (out->rows == 0 || out->cols == 0 || out->n_experts == 0) {
        return false;
    }
    if (out->padded_rows < out->rows || out->padded_cols < out->cols) {
        return false;
    }
    if ((out->padded_rows % 128u) != 0u || (out->padded_cols % 128u) != 0u) {
        return false;
    }
    if (out->codebook > GGML_EXL3_CB_FITQ2) {
        return false;
    }
    const bool per_exp = (out->flags & GGML_EXL3_FLAG_PER_EXPERT_META) != 0u;
    if (!per_exp) {
        if (out->codebook == GGML_EXL3_CB_FITQ_SYAV) {
            if (out->rate_x2 != 4u && out->rate_x2 != 5u && out->rate_x2 != 6u) {
                return false;
            }
        } else if (out->codebook == GGML_EXL3_CB_FITQ_SPLIT) {
            if (out->rate_x2 != 7u && out->rate_x2 != 8u && out->rate_x2 != 10u && out->rate_x2 != 12u) {
                return false;
            }
        } else if (out->codebook == GGML_EXL3_CB_FITQ2) {
            if (!ggml_fitq2_rate_x2_valid(out->rate_x2)) {
                return false;
            }
        } else if (!ggml_exl3_rate_x2_valid(out->rate_x2)) {
            return false;
        }
    }
    const uint32_t rot_in  = ggml_exl3_rot_in(out->flags);
    const uint32_t rot_out = ggml_exl3_rot_out(out->flags);
    if (rot_in > 4096u || rot_out > 128u ||
        (out->padded_cols % rot_in) != 0u || (out->padded_rows % rot_out) != 0u) {
        return false;
    }
    if (out->blob_bytes < GGML_EXL3_HEADER_BYTES || (max_bytes != (size_t)-1 && out->blob_bytes > (uint64_t) max_bytes)) {
        return false;
    }
    if (out->trellis_off < GGML_EXL3_HEADER_BYTES || out->trellis_off > out->blob_bytes || (out->trellis_off & 3u) != 0u) {
        return false;
    }
    if ((out->flags & GGML_EXL3_FLAG_HAS_SUH) != 0u) {
        const uint64_t need = (uint64_t) out->n_experts * out->padded_cols * sizeof(ggml_fp16_t);
        if (out->suh_off + need > out->blob_bytes) {
            return false;
        }
    }
    {
        const bool has_svh    = (out->flags & GGML_EXL3_FLAG_HAS_SVH) != 0u;
        const bool has_rscale = (out->flags & GGML_EXL3_FLAG_FITQ_ROW_SCALES) != 0u;
        if (has_svh || has_rscale) {
            uint64_t need = 0u;
            if (has_svh)    need += (uint64_t) out->n_experts * out->padded_rows * sizeof(ggml_fp16_t);
            if (has_rscale) need += (uint64_t) out->n_experts * out->padded_rows * sizeof(float);
            if ((out->svh_off & 3u) != 0u || out->svh_off + need > out->blob_bytes) {
                return false;
            }
        }
    }
    if (per_exp) {
        const uint64_t need = (uint64_t) out->n_experts * sizeof(ggml_exl3_expert_meta);
        if (out->meta_off + need > out->blob_bytes) {
            return false;
        }
    }
    return true;
}

float ggml_exl3_codebook_f32(uint32_t state, uint32_t codebook) {
    state &= 0xFFFFu;
    if (codebook == GGML_EXL3_CB_MUL24_INT8) {
        const uint32_t x = state * 0x00DCD12Du;
        const int32_t  b = (int32_t) ((x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24));
        const int8_t   q = (int8_t) ((b - 509) >> 2);
        return (float) q * GGML_EXL3_INT8_GRID_STEP;
    }
    if (codebook == GGML_EXL3_CB_MUL1) {
        const uint32_t x = state * 0x83DCD12Du;
        const uint16_t s = (uint16_t) (0x6400u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24));
        const float v = ggml_fp16_to_fp32((ggml_fp16_t) s) * ggml_fp16_to_fp32((ggml_fp16_t) 0x1eeeu)
                      + ggml_fp16_to_fp32((ggml_fp16_t) 0xc931u);
        return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
    }
    uint32_t x = (codebook == GGML_EXL3_CB_MCG)
        ? (state * 0xCBAC1FEDu)
        : (state * 89226354u + 64248484u);
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const float v = ggml_fp16_to_fp32((ggml_fp16_t) (x & 0xFFFFu))
                  + ggml_fp16_to_fp32((ggml_fp16_t) (x >> 16));
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
}

void ggml_exl3_had_f32(float * x, uint32_t b) {
    for (uint32_t d = 1u; d < b; d <<= 1) {
        for (uint32_t i = 0u; i < b; i += (d << 1)) {
            for (uint32_t j = 0u; j < d; ++j) {
                const float a = x[i + j];
                const float c = x[i + j + d];
                x[i + j]     = a + c;
                x[i + j + d] = a - c;
            }
        }
    }
}

void ggml_exl3_had128_f32(float * x) {
    ggml_exl3_had_f32(x, GGML_EXL3_HAD_SIZE);
}

static inline uint32_t exl3_extract_state(const uint32_t * tile_u32, uint32_t t, uint32_t rate_x2) {
    const uint32_t nbits  = 128u * rate_x2;
    const uint32_t nwords = 4u * rate_x2;
    const uint32_t end_b  = ((t + 1u) * rate_x2) >> 1;
    const uint32_t p0     = (end_b >= 16u) ? (end_b - 16u) : (end_b + nbits - 16u);
    const uint32_t wi     = p0 >> 5;
    const uint32_t off    = p0 & 31u;
    const uint32_t a      = tile_u32[wi];
    const uint32_t b      = tile_u32[(wi + 1u == nwords) ? 0u : (wi + 1u)];
    const uint64_t merged = ((uint64_t) a << 32) | (uint64_t) b;
    return (uint32_t) ((merged >> (48u - off)) & 0xFFFFu);
}

static inline void exl3_tile_pos(uint32_t t, bool tile_wmma, uint32_t * out_k, uint32_t * out_n) {
    const uint32_t lane = t >> 3;
    const uint32_t j    = t & 7u;
    if (tile_wmma) {
        *out_k = 8u * (lane >> 4) + j;
        *out_n = lane & 15u;
    } else {
        *out_k = (lane & 3u) * 2u + (j & 1u) + 8u * ((j >> 1) & 1u);
        *out_n = (lane >> 2) + 8u * (j >> 2);
    }
}

static void exl3_get_expert_trellis(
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

static void exl3_prepare_input_row(
    const float      * x_in,
    uint32_t           K_in,
    uint32_t           padded_cols,
    const ggml_fp16_t * suh,
    uint32_t           rot_in,
    float            * x_out) {
    for (uint32_t i = 0; i < padded_cols; ++i) {
        float v = (i < K_in) ? x_in[i] : 0.0f;
        if (suh) {
            v *= ggml_fp16_to_fp32(suh[i]);
        }
        x_out[i] = v;
    }
    if (rot_in > 1u) {
        const float sc = 1.0f / sqrtf((float) rot_in);
        for (uint32_t i = 0; i < padded_cols; i += rot_in) {
            ggml_exl3_had_f32(x_out + i, rot_in);
            for (uint32_t j = 0; j < rot_in; ++j) {
                x_out[i + j] *= sc;
            }
        }
    }
}

static void exl3_dot_block128(
    const uint32_t * exp_trellis,
    uint32_t         rate_x2,
    uint32_t         codebook,
    bool             tile_wmma,
    uint32_t         kt,
    uint32_t         nb,
    const float    * xh,
    const float    * rscale,
    const ggml_fp16_t * svh,
    uint32_t         rot_out,
    float          * out_128) {
    const uint32_t tile_words = 4u * rate_x2;
    const bool is_fitq = ggml_exl3_is_fitq(codebook);
    float y_blk[128];
    memset(y_blk, 0, sizeof(y_blk));

    if (is_fitq) {
        const float centre = fitq_any_centre_f32(codebook, rate_x2);
        uint8_t q_tile[256];
        for (uint32_t tl = 0; tl < 8u; ++tl) {
            const uint32_t nt_idx = nb * 8u + tl;
            const uint32_t * row_tiles = exp_trellis + (uint64_t) nt_idx * kt * tile_words;
            float * y_tile = y_blk + tl * 16u;
            float x_sum_tot = 0.0f;
            for (uint32_t kti = 0; kti < kt; ++kti) {
                const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                const float * x_tile = xh + (size_t) kti * 16u;
                fitq_any_decode_tile_u8(codebook, tile_u32, rate_x2, q_tile);
                float xs = 0.0f;
                for (uint32_t c = 0u; c < 16u; ++c) {
                    xs += x_tile[c];
                }
                x_sum_tot += xs;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint8_t * qr = q_tile + r * 16u;
                    float sum = 0.0f;
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        sum += (float) qr[c] * x_tile[c];
                    }
                    y_tile[r] += sum;
                }
            }
            const float c_bias = -centre * x_sum_tot;
            for (uint32_t r = 0u; r < 16u; ++r) {
                y_tile[r] += c_bias;
            }
        }
    } else {
        for (uint32_t tl = 0; tl < 8u; ++tl) {
            const uint32_t nt_idx = nb * 8u + tl;
            const uint32_t * row_tiles = exp_trellis + (uint64_t) nt_idx * kt * tile_words;
            float * y_tile = y_blk + tl * 16u;
            for (uint32_t kti = 0; kti < kt; ++kti) {
                const uint32_t * tile_u32 = row_tiles + (uint64_t) kti * tile_words;
                const float * x_tile = xh + (size_t) kti * 16u;
                for (uint32_t t = 0; t < 256u; ++t) {
                    uint32_t rk, rn;
                    exl3_tile_pos(t, tile_wmma, &rk, &rn);
                    const uint32_t st = exl3_extract_state(tile_u32, t, rate_x2);
                    const float    w  = ggml_exl3_codebook_f32(st, codebook);
                    y_tile[rn] += w * x_tile[rk];
                }
            }
        }
    }

    if (rscale) {
        const float * rs = rscale + (size_t) nb * 128u;
        for (uint32_t i = 0; i < 128u; ++i) {
            y_blk[i] *= rs[i];
        }
    }
    if (rot_out > 1u) {
        const float sc = 1.0f / sqrtf((float) rot_out);
        for (uint32_t i = 0u; i < 128u; i += rot_out) {
            ggml_exl3_had_f32(y_blk + i, rot_out);
            for (uint32_t j = 0u; j < rot_out; ++j) {
                y_blk[i + j] *= sc;
            }
        }
    }
    if (svh) {
        const ggml_fp16_t * s = svh + (size_t) nb * 128u;
        for (uint32_t i = 0; i < 128u; ++i) {
            y_blk[i] *= ggml_fp16_to_fp32(s[i]);
        }
    }
    memcpy(out_128, y_blk, sizeof(y_blk));
}

static void exl3_had_f64(double * x, uint32_t b) {
    for (uint32_t d = 1u; d < b; d <<= 1) {
        for (uint32_t i = 0u; i < b; i += (d << 1)) {
            for (uint32_t j = 0u; j < d; ++j) {
                const double a = x[i + j];
                const double c = x[i + j + d];
                x[i + j]     = a + c;
                x[i + j + d] = a - c;
            }
        }
    }
}

bool ggml_exl3_dequant_f32(
    const void * blob,
    size_t       blob_bytes,
    uint32_t     expert_idx,
    float      * dst,
    uint32_t     rows_limit,
    bool         apply_had_and_scales) {
    ggml_exl3_header h;
    if (!dst || !ggml_exl3_parse_header(blob, blob_bytes, &h) || expert_idx >= h.n_experts) {
        return false;
    }
    const uint8_t * base = (const uint8_t *) blob;
    const uint32_t * exp_tr = NULL;
    uint32_t rate_x2 = 0;
    exl3_get_expert_trellis(base, &h, expert_idx, &exp_tr, &rate_x2);
    const uint32_t tile_words = 4u * rate_x2;
    const uint32_t kt = h.padded_cols >> 4;
    const uint32_t nt = h.padded_rows >> 4;
    const bool tile_wmma = (h.flags & GGML_EXL3_FLAG_TILE_WMMA) != 0u;
    const bool is_fitq   = ggml_exl3_is_fitq(h.codebook);
    const float * rscale = exl3_get_rscale_ptr(base, &h, expert_idx);
    const uint32_t lim = (rows_limit > 0 && rows_limit < h.rows) ? rows_limit : h.rows;

    if (!apply_had_and_scales) {
        if (is_fitq) {
            const float centre = fitq_any_centre_f32(h.codebook, rate_x2);
            uint8_t q_tile[256];
            for (uint32_t nti = 0; nti < nt; ++nti) {
                if (nti * 16u >= lim) break;
                for (uint32_t kti = 0; kti < kt; ++kti) {
                    const uint32_t * tile_u32 = exp_tr + ((uint64_t) nti * kt + kti) * tile_words;
                    fitq_any_decode_tile_u8(h.codebook, tile_u32, rate_x2, q_tile);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        const uint32_t gr = nti * 16u + r;
                        if (gr >= lim) continue;
                        const float rs = rscale ? rscale[gr] : 1.0f;
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            const uint32_t gc = kti * 16u + c;
                            if (gc < h.cols) {
                                dst[(size_t) gr * h.cols + gc] = ((float) q_tile[r * 16u + c] - centre) * rs;
                            }
                        }
                    }
                }
            }
            return true;
        }
        for (uint32_t nti = 0; nti < nt; ++nti) {
            if (nti * 16u >= lim) break;
            for (uint32_t kti = 0; kti < kt; ++kti) {
                const uint32_t * tile_u32 = exp_tr + ((uint64_t) nti * kt + kti) * tile_words;
                for (uint32_t t = 0; t < 256u; ++t) {
                    uint32_t rk, rn;
                    exl3_tile_pos(t, tile_wmma, &rk, &rn);
                    const uint32_t gr = nti * 16u + rn;
                    const uint32_t gc = kti * 16u + rk;
                    if (gr < lim && gc < h.cols) {
                        const uint32_t st = exl3_extract_state(tile_u32, t, rate_x2);
                        dst[(size_t) gr * h.cols + gc] = ggml_exl3_codebook_f32(st, h.codebook);
                    }
                }
            }
        }
        return true;
    }

    // Full unrotated dequantization:
    //   EXL3: W = diag(svh) * H_out * T * H_in * diag(suh)
    //   FITQ: W = diag(svh) * H_out * (diag(rscale) * Q_centered) * H_in * diag(suh) (fp64 per FITQ §7.4!)
    const uint32_t rot_in  = ggml_exl3_rot_in(h.flags);
    const uint32_t rot_out = ggml_exl3_rot_out(h.flags);
    const ggml_fp16_t * suh = (h.flags & GGML_EXL3_FLAG_HAS_SUH)
        ? (const ggml_fp16_t *) (base + h.suh_off) + (size_t) expert_idx * h.padded_cols : NULL;
    const ggml_fp16_t * svh = (h.flags & GGML_EXL3_FLAG_HAS_SVH)
        ? (const ggml_fp16_t *) (base + h.svh_off) + (size_t) expert_idx * h.padded_rows : NULL;

    double * full = (double *) calloc((size_t) h.padded_rows * h.padded_cols, sizeof(double));
    if (!full) return false;
    if (is_fitq) {
        const float centre = fitq_any_centre_f32(h.codebook, rate_x2);
        uint8_t q_tile[256];
        for (uint32_t nti = 0; nti < nt; ++nti) {
            for (uint32_t kti = 0; kti < kt; ++kti) {
                const uint32_t * tile_u32 = exp_tr + ((uint64_t) nti * kt + kti) * tile_words;
                fitq_any_decode_tile_u8(h.codebook, tile_u32, rate_x2, q_tile);
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const uint32_t gr = nti * 16u + r;
                    const float rs = rscale ? rscale[gr] : 1.0f;
                    for (uint32_t c = 0u; c < 16u; ++c) {
                        const uint32_t gc = kti * 16u + c;
                        const float wt = ((float) q_tile[r * 16u + c] - centre) * rs;
                        full[(size_t) gr * h.padded_cols + gc] = (double) wt;
                    }
                }
            }
        }
    } else {
        for (uint32_t nti = 0; nti < nt; ++nti) {
            for (uint32_t kti = 0; kti < kt; ++kti) {
                const uint32_t * tile_u32 = exp_tr + ((uint64_t) nti * kt + kti) * tile_words;
                for (uint32_t t = 0; t < 256u; ++t) {
                    uint32_t rk, rn;
                    exl3_tile_pos(t, tile_wmma, &rk, &rn);
                    const uint32_t gr = nti * 16u + rn;
                    const uint32_t gc = kti * 16u + rk;
                    const uint32_t st = exl3_extract_state(tile_u32, t, rate_x2);
                    full[(size_t) gr * h.padded_cols + gc] = (double) ggml_exl3_codebook_f32(st, h.codebook);
                }
            }
        }
    }

    // Input Hadamard across rows (K) + suh
    if (rot_in > 1u || suh) {
        const double sc_in = (rot_in > 1u) ? (1.0 / sqrt((double) rot_in)) : 1.0;
        for (uint32_t r = 0; r < h.padded_rows; ++r) {
            double * rowp = full + (size_t) r * h.padded_cols;
            if (rot_in > 1u) {
                for (uint32_t c = 0; c < h.padded_cols; c += rot_in) {
                    exl3_had_f64(rowp + c, rot_in);
                    for (uint32_t j = 0; j < rot_in; ++j) rowp[c + j] *= sc_in;
                }
            }
            if (suh) {
                for (uint32_t c = 0; c < h.padded_cols; ++c) rowp[c] *= (double) ggml_fp16_to_fp32(suh[c]);
            }
        }
    }
    // Output Hadamard across columns (N) + svh
    if (rot_out > 1u) {
        const double sc_out = 1.0 / sqrt((double) rot_out);
        double col_buf[128];
        for (uint32_t r0 = 0; r0 < h.padded_rows; r0 += rot_out) {
            for (uint32_t c = 0; c < h.padded_cols; ++c) {
                for (uint32_t j = 0; j < rot_out; ++j) col_buf[j] = full[(size_t) (r0 + j) * h.padded_cols + c];
                exl3_had_f64(col_buf, rot_out);
                for (uint32_t j = 0; j < rot_out; ++j) full[(size_t) (r0 + j) * h.padded_cols + c] = col_buf[j] * sc_out;
            }
        }
    }
    for (uint32_t r = 0; r < lim; ++r) {
        const double sv = svh ? (double) ggml_fp16_to_fp32(svh[r]) : 1.0;
        for (uint32_t c = 0; c < h.cols; ++c) {
            dst[(size_t) r * h.cols + c] = (float) (full[(size_t) r * h.padded_cols + c] * sv);
        }
    }
    free(full);
    return true;
}

void ggml_exl3_get_rows_f32(
    const void    * src0_blob,
    size_t          src0_bytes,
    const int32_t * ids,
    int64_t         n_ids,
    float         * dst,
    size_t          dst_nb1_f32,
    int             ith,
    int             nth) {
    ggml_exl3_header h;
    if (!ggml_exl3_parse_header(src0_blob, src0_bytes, &h)) {
        return;
    }
    const uint8_t * base = (const uint8_t *) src0_blob;
    const bool tile_wmma = (h.flags & GGML_EXL3_FLAG_TILE_WMMA) != 0u;
    const bool is_fitq   = ggml_exl3_is_fitq(h.codebook);
    const uint32_t rot_in  = ggml_exl3_rot_in(h.flags);
    const uint32_t rot_out = ggml_exl3_rot_out(h.flags);
    const ggml_fp16_t * suh = (h.flags & GGML_EXL3_FLAG_HAS_SUH)
        ? (const ggml_fp16_t *) (base + h.suh_off) : NULL;
    const ggml_fp16_t * svh = (h.flags & GGML_EXL3_FLAG_HAS_SVH)
        ? (const ggml_fp16_t *) (base + h.svh_off) : NULL;
    const float * rscale = exl3_get_rscale_ptr(base, &h, 0u);

    uint32_t rate_x2 = h.rate_x2;
    const uint32_t * exp_tr = (const uint32_t *) (base + h.trellis_off);
    if (h.flags & GGML_EXL3_FLAG_PER_EXPERT_META) {
        const ggml_exl3_expert_meta * meta = (const ggml_exl3_expert_meta *) (base + h.meta_off);
        exp_tr  = (const uint32_t *) (base + h.trellis_off) + meta[0].trellis_u32_off;
        rate_x2 = meta[0].rate_x2;
    }
    const uint32_t kt         = h.padded_cols >> 4;
    const uint32_t tile_words = 4u * rate_x2;
    const float    centre     = is_fitq ? fitq_any_centre_f32(h.codebook, rate_x2) : 0.0f;

    // Buffer for 128-row Hadamard block [128, padded_cols]
    float * blk = (float *) malloc((size_t) 128u * h.padded_cols * sizeof(float));
    if (!blk) {
        return;
    }
    int64_t cached_nb = -1;
    uint8_t q_tile[256];

    for (int64_t i = ith; i < n_ids; i += nth) {
        int32_t row = ids[i];
        float * out = dst + (size_t) i * dst_nb1_f32;
        if (row < 0 || (uint32_t) row >= h.rows) {
            memset(out, 0, (size_t) h.cols * sizeof(float));
            continue;
        }
        const int64_t nb = (int64_t) ((uint32_t) row >> 7);
        const uint32_t r_loc = (uint32_t) row & 127u;
        if (nb != cached_nb) {
            for (uint32_t tg = 0u; tg < 8u; ++tg) {
                const uint32_t nti = (uint32_t) nb * 8u + tg;
                for (uint32_t kti = 0u; kti < kt; ++kti) {
                    const uint32_t * tile_u32 = exp_tr + ((uint64_t) nti * kt + kti) * tile_words;
                    if (is_fitq) {
                        fitq_any_decode_tile_u8(h.codebook, tile_u32, rate_x2, q_tile);
                        for (uint32_t r = 0u; r < 16u; ++r) {
                            const uint32_t lr = tg * 16u + r;
                            const float rs = rscale ? rscale[(size_t) nb * 128u + lr] : 1.0f;
                            for (uint32_t c = 0u; c < 16u; ++c) {
                                blk[(size_t) lr * h.padded_cols + kti * 16u + c] = ((float) q_tile[r * 16u + c] - centre) * rs;
                            }
                        }
                    } else {
                        for (uint32_t t = 0u; t < 256u; ++t) {
                            uint32_t rk, rn;
                            exl3_tile_pos(t, tile_wmma, &rk, &rn);
                            const uint32_t st = exl3_extract_state(tile_u32, t, rate_x2);
                            blk[(size_t) (tg * 16u + rn) * h.padded_cols + kti * 16u + rk] = ggml_exl3_codebook_f32(st, h.codebook);
                        }
                    }
                }
            }
            if (rot_in > 1u) {
                const float sc_in = 1.0f / sqrtf((float) rot_in);
                for (uint32_t r = 0u; r < 128u; ++r) {
                    float * rp = blk + (size_t) r * h.padded_cols;
                    for (uint32_t c = 0u; c < h.padded_cols; c += rot_in) {
                        ggml_exl3_had_f32(rp + c, rot_in);
                        for (uint32_t j = 0u; j < rot_in; ++j) rp[c + j] *= sc_in;
                    }
                }
            }
            if (suh) {
                for (uint32_t r = 0u; r < 128u; ++r) {
                    float * rp = blk + (size_t) r * h.padded_cols;
                    for (uint32_t c = 0u; c < h.padded_cols; ++c) rp[c] *= ggml_fp16_to_fp32(suh[c]);
                }
            }
            if (rot_out > 1u) {
                const float sc_out = 1.0f / sqrtf((float) rot_out);
                float col_buf[128];
                for (uint32_t c = 0u; c < h.padded_cols; ++c) {
                    for (uint32_t r0 = 0u; r0 < 128u; r0 += rot_out) {
                        for (uint32_t j = 0u; j < rot_out; ++j) col_buf[j] = blk[(size_t) (r0 + j) * h.padded_cols + c];
                        ggml_exl3_had_f32(col_buf, rot_out);
                        for (uint32_t j = 0u; j < rot_out; ++j) blk[(size_t) (r0 + j) * h.padded_cols + c] = col_buf[j] * sc_out;
                    }
                }
            }
            cached_nb = nb;
        }
        const float sv = svh ? ggml_fp16_to_fp32(svh[row]) : 1.0f;
        const float * rp = blk + (size_t) r_loc * h.padded_cols;
        for (uint32_t c = 0u; c < h.cols; ++c) {
            out[c] = rp[c] * sv;
        }
    }
    free(blk);
}

void ggml_exl3_mul_mat_f32(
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
    const uint32_t kt = h.padded_cols >> 4;
    const uint32_t n_blocks = (M_out + 127u) >> 7;
    const bool tile_wmma = (h.flags & GGML_EXL3_FLAG_TILE_WMMA) != 0u;
    const uint32_t rot_in  = ggml_exl3_rot_in(h.flags);
    const uint32_t rot_out = ggml_exl3_rot_out(h.flags);

    float xh_stack[4096];
    float * xh = (h.padded_cols <= 4096u) ? xh_stack : (float *) malloc((size_t) h.padded_cols * sizeof(float));
    if (!xh) return;

    const uint64_t total_tasks = (uint64_t) ne12 * N_tok * n_blocks;
    const uint64_t t0 = (total_tasks * (uint64_t) ith) / (uint64_t) nth;
    const uint64_t t1 = (total_tasks * (uint64_t) (ith + 1)) / (uint64_t) nth;
    uint32_t last_b12 = UINT32_MAX, last_n = UINT32_MAX, last_eid = UINT32_MAX;
    for (uint64_t task = t0; task < t1; ++task) {
        const uint32_t nb  = (uint32_t) (task % n_blocks);
        const uint64_t rem = task / n_blocks;
        const uint32_t n   = (uint32_t) (rem % N_tok);
        const uint32_t b12 = (uint32_t) (rem / N_tok);
        const uint32_t b02 = (r2 > 0u) ? (b12 / r2) : 0u;
        const uint32_t eid = (b02 < h.n_experts) ? b02 : 0u;

        const uint32_t * exp_tr = NULL;
        uint32_t rate_x2 = 0;
        exl3_get_expert_trellis(base, &h, eid, &exp_tr, &rate_x2);

        const ggml_fp16_t * suh = (h.flags & GGML_EXL3_FLAG_HAS_SUH)
            ? (const ggml_fp16_t *) (base + h.suh_off) + (size_t) eid * h.padded_cols : NULL;
        const ggml_fp16_t * svh = (h.flags & GGML_EXL3_FLAG_HAS_SVH)
            ? (const ggml_fp16_t *) (base + h.svh_off) + (size_t) eid * h.padded_rows : NULL;
        const float * rscale = exl3_get_rscale_ptr(base, &h, eid);

        if (b12 != last_b12 || n != last_n || eid != last_eid) {
            const float * x_row = src1 + (size_t) b12 * src1_nb2_f32 + (size_t) n * src1_nb1_f32;
            exl3_prepare_input_row(x_row, K_in, h.padded_cols, suh, rot_in, xh);
            last_b12 = b12;
            last_n   = n;
            last_eid = eid;
        }

        float out_128[128];
        exl3_dot_block128(exp_tr, rate_x2, h.codebook, tile_wmma, kt, nb, xh, rscale, svh, rot_out, out_128);

        float * d_row = dst + (size_t) b12 * dst_nb2_f32 + (size_t) n * dst_nb1_f32 + (size_t) nb * 128u;
        const uint32_t valid = (nb * 128u + 128u <= M_out) ? 128u : (M_out - nb * 128u);
        memcpy(d_row, out_128, (size_t) valid * sizeof(float));
    }

    if (xh != xh_stack) free(xh);
}

void ggml_exl3_mul_mat_id_f32(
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
    const uint32_t kt = h.padded_cols >> 4;
    const uint32_t n_blocks = (M_out + 127u) >> 7;
    const bool tile_wmma = (h.flags & GGML_EXL3_FLAG_TILE_WMMA) != 0u;
    const uint32_t rot_in  = ggml_exl3_rot_in(h.flags);
    const uint32_t rot_out = ggml_exl3_rot_out(h.flags);

    float xh_stack[4096];
    float * xh = (h.padded_cols <= 4096u) ? xh_stack : (float *) malloc((size_t) h.padded_cols * sizeof(float));
    if (!xh) return;

    const uint64_t total_tasks = (uint64_t) n_tokens * n_ids * n_blocks;
    const uint64_t t0 = (total_tasks * (uint64_t) ith) / (uint64_t) nth;
    const uint64_t t1 = (total_tasks * (uint64_t) (ith + 1)) / (uint64_t) nth;
    uint32_t last_tok = UINT32_MAX, last_s1 = UINT32_MAX, last_eid = UINT32_MAX;
    for (uint64_t task = t0; task < t1; ++task) {
        const uint32_t nb   = (uint32_t) (task % n_blocks);
        const uint64_t rem  = task / n_blocks;
        const uint32_t slot = (uint32_t) (rem % n_ids);
        const uint32_t tok  = (uint32_t) (rem / n_ids);
        const int32_t  eid_i = ids[(size_t) tok * ids_nb1_i32 + slot];
        float * d_row = dst + (size_t) tok * dst_nb2_f32 + (size_t) slot * dst_nb1_f32 + (size_t) nb * 128u;
        const uint32_t valid = (nb * 128u + 128u <= M_out) ? 128u : (M_out - nb * 128u);

        if (eid_i < 0 || (uint32_t) eid_i >= n_experts || (uint32_t) eid_i >= h.n_experts) {
            memset(d_row, 0, (size_t) valid * sizeof(float));
            continue;
        }
        const uint32_t eid = (uint32_t) eid_i;
        const uint32_t * exp_tr = NULL;
        uint32_t rate_x2 = 0;
        exl3_get_expert_trellis(base, &h, eid, &exp_tr, &rate_x2);

        const ggml_fp16_t * suh = (h.flags & GGML_EXL3_FLAG_HAS_SUH)
            ? (const ggml_fp16_t *) (base + h.suh_off) + (size_t) eid * h.padded_cols : NULL;
        const ggml_fp16_t * svh = (h.flags & GGML_EXL3_FLAG_HAS_SVH)
            ? (const ggml_fp16_t *) (base + h.svh_off) + (size_t) eid * h.padded_rows : NULL;
        const float * rscale = exl3_get_rscale_ptr(base, &h, eid);

        const uint32_t s1_row = (src1_ne1 == 1u) ? 0u : slot;
        if (tok != last_tok || s1_row != last_s1 || eid != last_eid) {
            const float * x_row = src1 + (size_t) tok * src1_nb2_f32 + (size_t) s1_row * src1_nb1_f32;
            exl3_prepare_input_row(x_row, K_in, h.padded_cols, suh, rot_in, xh);
            last_tok = tok;
            last_s1  = s1_row;
            last_eid = eid;
        }

        float out_128[128];
        exl3_dot_block128(exp_tr, rate_x2, h.codebook, tile_wmma, kt, nb, xh, rscale, svh, rot_out, out_128);
        memcpy(d_row, out_128, (size_t) valid * sizeof(float));
    }

    if (xh != xh_stack) free(xh);
}
