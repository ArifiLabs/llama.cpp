#pragma once

// Clean-room MITNC-1.0 EXL3 (GGML_TYPE_EXL3 = 203) binary blob reader,
// unified CPU reference decoder & matmul (supports EXL3-KFC mul1, EXL3-INT8 mul24 0xDCD12D,
// MCG, 3INST, integer 1..8 bpw + half-bit 1.5/2.5/3.5/4.5 bpw, and per-expert mixed-K MoE).

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_EXL3_MAGIC             0x31335845u /* "EX31" */
#define GGML_EXL3_VERSION           1u
#define GGML_EXL3_HEADER_BYTES      80u

#define GGML_EXL3_CB_3INST          0u /* x*89226354 + 64248484 -> mask -> lo+hi fp16 */
#define GGML_EXL3_CB_MCG            1u /* x*0xCBAC1FED -> mask -> lo+hi fp16 */
#define GGML_EXL3_CB_MUL1           2u /* x*0x83DCD12D -> bytesum -> fp16 fma(0x1eee, 0xc931) */
#define GGML_EXL3_CB_MUL24_INT8     3u /* x*0x00DCD12D -> ((bytesum - 509) >> 2) * (4*887/131072) */
#define GGML_EXL3_CB_FITQ_SYAV      4u /* FITQ §6.2 SyAv V=4 L=32 (t2=rx2:4, t2p5=rx2:5, t3=rx2:6) */
#define GGML_EXL3_CB_FITQ_SPLIT     5u /* FITQ §6.3 split-trellis V=4 (t3p5=rx2:7, t4=rx2:8, t5=rx2:10, t6=rx2:12; MoE may also mix rx2<=6) */
#define GGML_EXL3_CB_FITQ2          6u /* FITQ 2.0 (Apache-2.0 TensorFold): fq0p5..fq6 (rx2: 1..12, W = 4*rx2) */

#define GGML_EXL3_FLAG_HAS_SUH         (1u << 0)
#define GGML_EXL3_FLAG_HAS_SVH         (1u << 1)
#define GGML_EXL3_FLAG_TILE_WMMA       (1u << 2) /* 0=tensor-core (turboderp/KFC), 1=WMMA B-frag (shelf INT8) */
#define GGML_EXL3_FLAG_PER_EXPERT_META (1u << 3) /* meta[n_experts] of {uint64_t trellis_u32_off; uint32_t rate_x2; uint32_t pad;} */
#define GGML_EXL3_FLAG_NO_HAD_IN       (1u << 4)
#define GGML_EXL3_FLAG_NO_HAD_OUT      (1u << 5)
#define GGML_EXL3_FLAG_FITQ_ROW_SCALES (1u << 6) /* FP32 (unit * s_row)[n_experts * padded_rows] applied BEFORE H_out; stored at svh_off (+ n_exp*pad_rows*2 if HAS_SVH) */
#define GGML_EXL3_FLAG_ROT_IN_SHIFT    8u        /* 4-bit log2(rot_in): 0 -> default 128 (unless NO_HAD_IN), 1..12 -> 2..4096 */
#define GGML_EXL3_FLAG_ROT_OUT_SHIFT   12u       /* 4-bit log2(rot_out): 0 -> default 128 (unless NO_HAD_OUT), 1..7 -> 2..128 */
#define GGML_EXL3_FLAG_ROT_MASK        0xFu

#define GGML_EXL3_HAD_SIZE          128u
#define GGML_EXL3_HAD_SCALE         0.08838834764831844f /* 1 / sqrt(128) */
#define GGML_EXL3_INT8_GRID_STEP    (4.0f * 887.0f / 131072.0f)

static inline bool ggml_exl3_is_fitq(uint32_t codebook) {
    return codebook == GGML_EXL3_CB_FITQ_SYAV || codebook == GGML_EXL3_CB_FITQ_SPLIT || codebook == GGML_EXL3_CB_FITQ2;
}

static inline uint32_t ggml_exl3_rot_in(uint32_t flags) {
    if ((flags & GGML_EXL3_FLAG_NO_HAD_IN) != 0u) return 1u;
    const uint32_t l2 = (flags >> GGML_EXL3_FLAG_ROT_IN_SHIFT) & GGML_EXL3_FLAG_ROT_MASK;
    return (l2 == 0u) ? GGML_EXL3_HAD_SIZE : (1u << l2);
}

static inline uint32_t ggml_exl3_rot_out(uint32_t flags) {
    if ((flags & GGML_EXL3_FLAG_NO_HAD_OUT) != 0u) return 1u;
    const uint32_t l2 = (flags >> GGML_EXL3_FLAG_ROT_OUT_SHIFT) & GGML_EXL3_FLAG_ROT_MASK;
    return (l2 == 0u) ? GGML_EXL3_HAD_SIZE : (1u << l2);
}

static inline uint32_t ggml_exl3_make_rot_flags(uint32_t rot_in, uint32_t rot_out) {
    uint32_t f = 0u;
    if (rot_in <= 1u) {
        f |= GGML_EXL3_FLAG_NO_HAD_IN;
    } else if (rot_in != GGML_EXL3_HAD_SIZE) {
        uint32_t l2 = 0u;
        while ((1u << l2) < rot_in && l2 < 15u) ++l2;
        f |= (l2 & GGML_EXL3_FLAG_ROT_MASK) << GGML_EXL3_FLAG_ROT_IN_SHIFT;
    }
    if (rot_out <= 1u) {
        f |= GGML_EXL3_FLAG_NO_HAD_OUT;
    } else if (rot_out != GGML_EXL3_HAD_SIZE) {
        uint32_t l2 = 0u;
        while ((1u << l2) < rot_out && l2 < 15u) ++l2;
        f |= (l2 & GGML_EXL3_FLAG_ROT_MASK) << GGML_EXL3_FLAG_ROT_OUT_SHIFT;
    }
    return f;
}

typedef struct ggml_exl3_expert_meta {
    uint64_t trellis_u32_off; /* offset in uint32 words relative to hdr.trellis_off */
    uint32_t rate_x2;         /* 2..16 (even 2..16 or half-bit 3,5,7,9) */
    uint32_t reserved;
} ggml_exl3_expert_meta;

typedef struct ggml_exl3_header {
    uint32_t magic;
    uint32_t version;
    uint32_t rows;
    uint32_t cols;
    uint32_t padded_rows;
    uint32_t padded_cols;
    uint32_t n_experts;
    uint32_t codebook;
    uint32_t rate_x2;
    uint32_t flags;
    uint64_t trellis_off;
    uint64_t suh_off;
    uint64_t svh_off;
    uint64_t meta_off;
    uint64_t blob_bytes;
} ggml_exl3_header;

GGML_API bool ggml_exl3_rate_x2_valid(uint32_t rate_x2);

GGML_API bool ggml_exl3_parse_header(const void * data, size_t max_bytes, ggml_exl3_header * out);

// Decode one codebook 16-bit state to FP32.
GGML_API float ggml_exl3_codebook_f32(uint32_t state, uint32_t codebook);

// FITQ (§6.1-§6.7) normative C99 reference helpers:
GGML_API bool  ggml_fitq_rate_x2_valid(uint32_t rate_x2);
GGML_API float ggml_fitq_centre_f32(uint32_t rate_x2);
GGML_API bool  ggml_fitq_check_ring_pad_bits(const uint32_t * words, uint32_t nvals, uint32_t rate_x2);
GGML_API bool  ggml_fitq_decode_ring_u8(const uint32_t * words, uint32_t nvals, uint32_t rate_x2, uint8_t * out_q);

// FITQ 2.0 (fq0p5..fq6, rate_x2 in 1..12) normative C99 reference helpers:
GGML_API bool  ggml_fitq2_rate_x2_valid(uint32_t rate_x2);
GGML_API float ggml_fitq2_centre_f32(uint32_t rate_x2);
GGML_API bool  ggml_fitq2_decode_tile_u8(const uint32_t * words, uint32_t rate_x2, uint8_t * out_q);

// In-place b-point Sylvester Walsh-Hadamard transform (unscaled; b is a power of two >= 1).
GGML_API void ggml_exl3_had_f32(float * x, uint32_t b);

// In-place 128-point Sylvester Walsh-Hadamard transform (unscaled; caller multiplies by GGML_EXL3_HAD_SCALE).
GGML_API void ggml_exl3_had128_f32(float * x);

// Dequantize one expert/matrix (expert_idx = 0 for 2D) into row-major F32 [rows_out, cols] in trellis domain
// (or full unrotated domain when apply_had_and_scales is true).
GGML_API bool ggml_exl3_dequant_f32(
    const void * blob,
    size_t       blob_bytes,
    uint32_t     expert_idx,
    float      * dst,
    uint32_t     rows_limit,
    bool         apply_had_and_scales);

// Multi-threaded CPU GET_ROWS for EXL3 embeddings/output tables (decodes only the touched 128-row blocks).
GGML_API void ggml_exl3_get_rows_f32(
    const void    * src0_blob,
    size_t          src0_bytes,
    const int32_t * ids,
    int64_t         n_ids,
    float         * dst,
    size_t          dst_nb1_f32,
    int             ith,
    int             nth);

// Multi-threaded CPU reference MUL_MAT: dst[N, M] = x[N, K] * W^T
GGML_API void ggml_exl3_mul_mat_f32(
    const void * src0_blob,
    size_t       src0_bytes,
    const float * src1,
    size_t       src1_nb1_f32,
    size_t       src1_nb2_f32,
    float      * dst,
    size_t       dst_nb1_f32,
    size_t       dst_nb2_f32,
    uint32_t     M_out,
    uint32_t     K_in,
    uint32_t     N_tok,
    uint32_t     ne12,
    uint32_t     r2,
    int          ith,
    int          nth);

// Multi-threaded CPU reference MUL_MAT_ID (MoE, supports uniform and per-expert mixed-K):
GGML_API void ggml_exl3_mul_mat_id_f32(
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
    int             nth);

#ifdef __cplusplus
}
#endif
