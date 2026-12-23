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

#define GGML_EXL3_FLAG_HAS_SUH         (1u << 0)
#define GGML_EXL3_FLAG_HAS_SVH         (1u << 1)
#define GGML_EXL3_FLAG_TILE_WMMA       (1u << 2) /* 0=tensor-core (turboderp/KFC), 1=WMMA B-frag (shelf INT8) */
#define GGML_EXL3_FLAG_PER_EXPERT_META (1u << 3) /* meta[n_experts] of {uint64_t trellis_u32_off; uint32_t rate_x2; uint32_t pad;} */
#define GGML_EXL3_FLAG_NO_HAD_IN       (1u << 4)
#define GGML_EXL3_FLAG_NO_HAD_OUT      (1u << 5)

#define GGML_EXL3_HAD_SIZE          128u
#define GGML_EXL3_HAD_SCALE         0.08838834764831844f /* 1 / sqrt(128) */
#define GGML_EXL3_INT8_GRID_STEP    (4.0f * 887.0f / 131072.0f)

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

bool ggml_exl3_rate_x2_valid(uint32_t rate_x2);

bool ggml_exl3_parse_header(const void * data, size_t max_bytes, ggml_exl3_header * out);

// Decode one codebook 16-bit state to FP32.
float ggml_exl3_codebook_f32(uint32_t state, uint32_t codebook);

// In-place 128-point Sylvester Walsh-Hadamard transform (unscaled; caller multiplies by GGML_EXL3_HAD_SCALE).
void ggml_exl3_had128_f32(float * x);

// Dequantize one expert/matrix (expert_idx = 0 for 2D) into row-major F32 [rows_out, cols] in trellis domain
// (or full unrotated domain when apply_had_and_scales is true).
bool ggml_exl3_dequant_f32(
    const void * blob,
    size_t       blob_bytes,
    uint32_t     expert_idx,
    float      * dst,
    uint32_t     rows_limit,
    bool         apply_had_and_scales);

// Multi-threaded CPU GET_ROWS for EXL3 embeddings/output tables (decodes only the touched 128-row blocks).
void ggml_exl3_get_rows_f32(
    const void    * src0_blob,
    size_t          src0_bytes,
    const int32_t * ids,
    int64_t         n_ids,
    float         * dst,
    size_t          dst_nb1_f32,
    int             ith,
    int             nth);

// Multi-threaded CPU reference MUL_MAT: dst[N, M] = x[N, K] * W^T
void ggml_exl3_mul_mat_f32(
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
    int             nth);

#ifdef __cplusplus
}
#endif
