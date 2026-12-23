#pragma once

// Clean-room MITNC-1.0 FTQ (GGML_TYPE_FTQ = 202) binary format reader,
// canonical Gaussian-Fibonacci LUT builder, and CPU reference kernels.
// Implemented independently from the public FTQ v1 binary wire specification.

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_FTQ_MAGIC          0x31515446u /* "FTQ1" LE */
#define GGML_FTQ_FORMAT_VERSION 1u
#define GGML_FTQ_ABI_VERSION    1u
#define GGML_FTQ_HEADER_BYTES   64u

#define GGML_FTQ_FLAG_ROT_IN_128  (1u << 0)
#define GGML_FTQ_FLAG_ROT_OUT_128 (1u << 1)
#define GGML_FTQ_FLAG_VAR_RATE    (1u << 2)
#define GGML_FTQ_FLAG_CUSTOM_LUT  (1u << 3)
#define GGML_FTQ_FLAG_ROW_TILE    (1u << 4)

#define GGML_FTQ_FEXT_HAS_LUT     (1u << 0)

#define GGML_FTQ_LUT_INT8_1024    0u
#define GGML_FTQ_LUT_INT8_512     1u
#define GGML_FTQ_LUT_FP16_1024    2u
#define GGML_FTQ_LUT_FP16_512     3u

#define GGML_FTQ_SCALE_F16        0u
#define GGML_FTQ_SCALE_F32        1u

#define GGML_FTQ_LUT_ID_CUSTOM    0u
#define GGML_FTQ_LUT_ID_GAUSS_FIB 1u
#define GGML_FTQ_LUT_VER_V1       1u

// Total uint32 half2 entries across all 4 built-in canonical LUTs:
// [0..1023]    INT8_1024 (as lossless half2(q/64))
// [1024..1535] INT8_512  (as lossless half2(q/64))
// [1536..2559] FP16_1024 (half2)
// [2560..3071] FP16_512  (half2)
#define GGML_FTQ_BUILTIN_LUT_TOTAL_U32 3072u
#define GGML_FTQ_BUILTIN_LUT_BYTES     (GGML_FTQ_BUILTIN_LUT_TOTAL_U32 * sizeof(uint32_t))

// 4096 pre-signed INT8_1024 pairs packed in uint32_t low 16 bits:
// index k = (sign_a << 11) | (sign_b << 10) | idx -> (uint8_t)sa | ((uint8_t)sb << 8)
#define GGML_FTQ_BUILTIN_LUT_I8_WORDS  4096u
#define GGML_FTQ_BUILTIN_LUT_I8_BYTES  (GGML_FTQ_BUILTIN_LUT_I8_WORDS * sizeof(uint32_t))

struct ggml_ftq_header {
    uint32_t format_version;
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t rows;
    uint32_t cols;
    uint32_t flags;
    uint16_t rate_q3;
    uint8_t  lut_kind;
    uint8_t  scale_kind;
    float    fine_delta;
    uint16_t lut_id;
    uint16_t lut_version;
    uint64_t payload_bytes;
    uint64_t scales_bytes;
    uint32_t crc32;
    uint32_t flags_ext;

    // Derived layout metadata
    uint32_t padded_rows;
    uint32_t padded_cols;
    uint64_t payload_off;
    uint64_t scales_off;
    uint64_t lut_off;
    uint64_t signs_in_off;
    uint64_t signs_out_off;
    uint64_t row_meta_off;
    uint64_t blob_bytes;
};

// Parse and validate a 64-byte FTQ1 blob header. Returns true on success.
GGML_API bool ggml_ftq_parse_header(const void * hdr_bytes, size_t len, struct ggml_ftq_header * out);

// Returns pointer to the static 12 KiB (3072 uint32_t) packed IEEE binary16 half2 table
// holding all 4 canonical Gaussian-Fibonacci LUTs (thread-safe lazy init).
GGML_API const uint32_t * ggml_ftq_builtin_luts_h2(void);

// Returns pointer to the static 16 KiB (4096 uint32_t) pre-signed INT8_1024 table
// for direct hardware DP4A (dotPacked4x8EXT) matmul.
GGML_API const uint32_t * ggml_ftq_builtin_lut_i8_signed(void);

// Normalized Sylvester FWHT-128 with 1-bit sign mask (bit == 1 -> -1).
// inverse == false: R * x = H_128 * diag(s) * x
// inverse == true:  R^T * x = diag(s) * H_128 * x
GGML_API void ggml_ftq_fwht128_f32(float * v, int64_t padded_len, const uint8_t * signs, bool inverse);

// Clean-room CPU reference operations on FTQ tensors.
GGML_API void ggml_ftq_get_rows_f32(
        const void    * blob,
        const int32_t * row_ids,
        int64_t         n_rows,
        float         * dst,
        size_t          dst_row_stride_elems,
        int             ith,
        int             nth);

GGML_API void ggml_ftq_dequant_f32(
        const void * blob,
        float      * dst,
        int64_t      row_start,
        int64_t      n_rows,
        bool         keep_rotated_padded);

GGML_API void ggml_ftq_mul_mat_f32(
        const void  * blob,
        const float * x,
        int64_t       n_tokens,
        size_t        x_row_stride_elems,
        float       * dst,
        size_t        dst_row_stride_elems,
        int64_t       out_rows_limit,
        int           ith,
        int           nth);

GGML_API void ggml_ftq_mul_mat_id_f32(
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
        int             nth);

#ifdef __cplusplus
}
#endif
