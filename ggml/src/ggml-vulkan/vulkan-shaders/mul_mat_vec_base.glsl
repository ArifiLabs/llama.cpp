#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require

#if USE_SUBGROUP_ADD || USE_SUBGROUP_ADD_NO_SHMEM
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif
#ifdef ARIFI_SUBROW
#extension GL_KHR_shader_subgroup_shuffle : require
#endif

#ifdef MUL_MAT_ID
#define EXPERT_COUNT 8
#endif

#include "mul_mat_vec_iface.glsl"

layout (push_constant) uniform parameter
{
    uint ncols;
    uint stride_a;
    uint stride_b;
    uint stride_d;

    uint batch_stride_a;
    uint batch_stride_b;
    uint batch_stride_d;

    uint fusion_flags;

#ifdef MUL_MAT_ID
    uint nei0;
    uint ne11;
    uint expert_i1;
    uint nbi1;
#else
    uint base_work_group_y;
    uint ne02;
    uint ne12;
    uint broadcast2;
    uint broadcast3;
#endif
    float glu_limit;
} p;

layout (constant_id = 0) const uint BLOCK_SIZE = 32;
layout (constant_id = 1) const uint NUM_ROWS = 1;
layout (constant_id = 2) const uint NUM_COLS = 1;

#ifdef MUL_MAT_ID
uint expert_id;
bool expert_skip; // an id of -1 skips the slot, the result row is zeroed
#endif

#ifdef MUL_MAT_ID_PACKED
uint packed_b_off[NUM_COLS];
uint packed_d_off[NUM_COLS];
uint tile_nrows;
#endif

#ifdef MUL_MAT_ID_GATHER
// arifi lane-302 MUL_MAT_ID expert gather (width 1): one dispatch covers every (token, slot) = grid y, in slot-major
// order: consecutive linear workgroup ids walk the slots of one row block, so slots sharing an expert read it while it
// is in L2. A permutation of the per-token dispatches: each row keeps the per-token pipeline's arithmetic.
uint gather_linear() {
    return gl_WorkGroupID.x + gl_NumWorkGroups.x * (gl_WorkGroupID.y + gl_NumWorkGroups.y * gl_WorkGroupID.z);
}
#define WG_ROWBLOCK0 (gather_linear() / gl_NumWorkGroups.y)
#else
#define WG_ROWBLOCK0 (gl_WorkGroupID.x + gl_NumWorkGroups.x * gl_WorkGroupID.z)
#endif

void get_offsets(out uint a_offset, out uint b_offset, out uint d_offset) {
#if defined(MUL_MAT_ID_PACKED)
    // arifi v1.2.2: expert-grouped multi-column MUL_MAT_ID via count_experts + indirect dispatch.
    // data_ids holds expert_count_buf: [total_tiles, (expert, nrows)*, ..., packed (tok<<16|slot)* @ p.expert_i1].
    const uint tile_idx = gl_WorkGroupID.y;
    expert_id   = uint(data_ids[1u + 2u * tile_idx]);
    tile_nrows  = uint(data_ids[1u + 2u * tile_idx + 1u]);
    expert_skip = false;
    a_offset    = expert_id * (p.batch_stride_a / QUANT_K);
    b_offset    = 0u;
    d_offset    = 0u;
    const uint row_ids_base = p.expert_i1 + tile_idx * NUM_COLS;
    [[unroll]] for (uint j = 0u; j < NUM_COLS; ++j) {
        if (j < tile_nrows) {
            const uint packed_id = uint(data_ids[row_ids_base + j]);
            const uint tok_j  = packed_id >> 16u;
            const uint slot_j = packed_id & 0xffffu;
            packed_b_off[j] = (slot_j % p.ne11) * p.stride_b + tok_j * p.batch_stride_b;
            packed_d_off[j] = slot_j * p.stride_d + tok_j * p.batch_stride_d;
        } else {
            packed_b_off[j] = 0u;
            packed_d_off[j] = 0u;
        }
    }
#else
#if defined(MUL_MAT_ID_GATHER)
    const uint slot = gather_linear() % gl_NumWorkGroups.y;
    const uint expert_i1 = slot / p.nei0;
    const uint expert_i0 = slot - expert_i1 * p.nei0;
#elif defined(MUL_MAT_ID)
    const uint expert_i0 = gl_WorkGroupID.y;
    const uint expert_i1 = p.expert_i1;
#else
    const uint batch_idx = gl_WorkGroupID.y + p.base_work_group_y;
#endif

#ifndef MUL_MAT_ID
    uint batch_idx_a = 0;
    if (batch_idx != 0) {
        const uint i13 = batch_idx / p.ne12;
        const uint i12 = batch_idx % p.ne12;

        const uint i03 = i13 / p.broadcast3;
        const uint i02 = i12 / p.broadcast2;

        batch_idx_a = i03 * p.ne02 + i02;
    }
#else
    const int expert = data_ids[expert_i0 + expert_i1 * p.nbi1];
    expert_skip = expert == -1;
    expert_id   = expert_skip ? 0 : uint(expert); // clamp, so that the offsets below stay in range
#endif

    a_offset =
#ifdef MUL_MAT_ID
            expert_id * (p.batch_stride_a / QUANT_K);
#else
            batch_idx_a * (p.batch_stride_a / QUANT_K);
#endif
    b_offset =
#ifdef MUL_MAT_ID
            (expert_i0 % p.ne11) * p.stride_b + expert_i1 * p.batch_stride_b;
#else
            batch_idx * p.batch_stride_b;
#endif
    d_offset =
#ifdef MUL_MAT_ID
            expert_i0 * p.stride_d + expert_i1 * p.batch_stride_d;
#else
            batch_idx * p.batch_stride_d;
#endif
#endif
}

#ifdef ARIFI_SUBROW
// arifi lane-306 (rows 65/66/70): Strata's sub-warp rows. A subgroup holds SUB_ROWS rows of SUB_LANES lanes each;
// a row's lanes, k steps and xor-butterfly reduction do not depend on n. SUB_ROWS is its own spec constant (no
// spec-constant division at global scope). The host's row count per workgroup is NUM_ROWS * SUB_ROWS.
layout (constant_id = 15) const uint SUB_LANES = 16;
layout (constant_id = 16) const uint SUB_ROWS = 4;
#define ROW_TID (gl_LocalInvocationID.x % SUB_LANES)
#define ROW_WG SUB_LANES
#define ROW_BS SUB_LANES
#define WG_ROWBLOCK (WG_ROWBLOCK0 * SUB_ROWS + gl_LocalInvocationID.x / SUB_LANES)
#elif defined(ARIFI_CSPLIT)
// arifi lane-304 / lane-310 (rows 80, 81, 86): cross-subgroup column split (own SPIR-V, MUL_MAT only).
// The workgroup is ceil(CS_TOTAL / NUM_COLS) subgroups of CS_LANES lanes on the same rows; subgroup g
// computes columns g*NUM_COLS .. min(g*NUM_COLS + NUM_COLS, CS_TOTAL) - 1. Each subgroup executes its
// own subgroupAdd reduction independently, so every column keeps n=1's lane reduction geometry.
layout (constant_id = 20) const uint CS_LANES = 64;
layout (constant_id = 21) const uint CS_TOTAL = 8;
layout (constant_id = 22) const uint CS_PLANT = 0;
uint cs_c0 = 0;
#define ROW_TID (gl_LocalInvocationID.x % CS_LANES)
#define ROW_WG CS_LANES
#define ROW_BS CS_LANES
#define WG_ROWBLOCK WG_ROWBLOCK0
#else
#define ROW_TID gl_LocalInvocationID.x
#define ROW_WG gl_WorkGroupSize.x
#define ROW_BS BLOCK_SIZE
#define WG_ROWBLOCK WG_ROWBLOCK0
#endif

// Column-offset mapping is orthogonal to ARIFI_SUBROW so MUL_MAT_ID_PACKED composes with sub-warp rows.
#ifdef ARIFI_CSPLIT
#define GCOL_IF(j) if (cs_c0 + (j) < CS_TOTAL)
#define B_COL(j) (min(cs_c0 + (j) + CS_PLANT, CS_TOTAL - 1u)*p.batch_stride_b)
#define D_COL(j) ((cs_c0 + (j))*p.batch_stride_d)
#define FCOL(j) (cs_c0 + (j))
#define GATHER_WRITE(j) if (cs_c0 + (j) < CS_TOTAL)
#elif defined(MUL_MAT_ID_PACKED)
#define GCOL_IF(j) if ((j) < tile_nrows)
#define B_COL(j) packed_b_off[j]
#define D_COL(j) packed_d_off[j]
#define FCOL(j) (j)
#define GATHER_WRITE(j) if ((j) < tile_nrows)
#else
#define GCOL_IF(j)
#define B_COL(j) ((j)*p.batch_stride_b)
#define D_COL(j) ((j)*p.batch_stride_d)
#define FCOL(j) (j)
#define GATHER_WRITE(j)
#endif

#ifdef MUL_MAT_ID
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D) != 0) ? (expert_id * p.stride_d + (row)) : (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? expert_id : 0u))
#define UP_WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_UP_WEIGHT_SCALE_2D) != 0) ? (expert_id * p.stride_d + (row)) : (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_UP_WEIGHT_SCALE_VEC) != 0) ? expert_id : 0u))
#else
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? (row) : 0u)
#define UP_WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_UP_WEIGHT_SCALE_VEC) != 0) ? (row) : 0u)
#endif
#define APPLY_WEIGHT_SCALE(acc, row) \
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE) != 0) { \
        (acc) *= FLOAT_TYPE(data_fuse0[WEIGHT_SCALE_INDEX(row)]); \
    }
#ifdef ARIFI_GATE_UP_SWIGLU
#define APPLY_WEIGHT_SCALE_GU(acc_g, acc_u, row) \
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE) != 0) { \
        (acc_g) *= FLOAT_TYPE(data_scale_g[WEIGHT_SCALE_INDEX(row)]); \
    } \
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_UP_WEIGHT_SCALE) != 0) { \
        (acc_u) *= FLOAT_TYPE(data_scale_u[UP_WEIGHT_SCALE_INDEX(row)]); \
    }
#endif

#ifdef USE_SUBGROUP_ADD_NO_SHMEM
#ifndef ARIFI_GATE_UP_SWIGLU
void reduce_result(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        GCOL_IF(j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
#ifdef ARIFI_SUBROW
            for (uint o = 1; o < SUB_LANES; o <<= 1) {
                temp[j][n] += subgroupShuffleXor(temp[j][n], o);
            }
#else
            temp[j][n] = subgroupAdd(temp[j][n]);
#endif
        }
        }
    }

    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            GATHER_WRITE(j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                APPLY_WEIGHT_SCALE(temp[j][n], first_row + n);
#ifdef MUL_MAT_ID
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse0[expert_i0]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse1[expert_i0]);
                }
                if (expert_skip) {
                    temp[j][n] = FLOAT_TYPE(0);
                }
#else
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[FCOL(j)*p.batch_stride_d + d_offset + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse1[FCOL(j)*p.batch_stride_d + d_offset + first_row + n]);
                }
#endif
                data_d[D_COL(j) + d_offset + first_row + n] = D_TYPE(temp[j][n]);
            }
            }
        }
    }
}
#else
void reduce_result_gate_up(inout FLOAT_TYPE temp_g[NUM_COLS][NUM_ROWS], inout FLOAT_TYPE temp_u[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        GCOL_IF(j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
#ifdef ARIFI_SUBROW
            for (uint o = 1; o < SUB_LANES; o <<= 1) {
                temp_g[j][n] += subgroupShuffleXor(temp_g[j][n], o);
                temp_u[j][n] += subgroupShuffleXor(temp_u[j][n], o);
            }
#else
            temp_g[j][n] = subgroupAdd(temp_g[j][n]);
            temp_u[j][n] = subgroupAdd(temp_u[j][n]);
#endif
        }
        }
    }

    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            GATHER_WRITE(j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                APPLY_WEIGHT_SCALE_GU(temp_g[j][n], temp_u[j][n], first_row + n);
                float g = float(temp_g[j][n]);
                float u = float(temp_u[j][n]);
                if (p.glu_limit > 0.0f) {
                    g = min(g, p.glu_limit);
                    u = clamp(u, -p.glu_limit, p.glu_limit);
                }
                float res = (g / (1.0f + exp(-g))) * u;
#ifdef MUL_MAT_ID
                if (expert_skip) {
                    res = 0.0f;
                }
#endif
                data_d[D_COL(j) + d_offset + first_row + n] = D_TYPE(res);
            }
            }
        }
    }
}
#endif
#else
shared FLOAT_TYPE tmpsh[NUM_COLS][NUM_ROWS][BLOCK_SIZE];

#ifndef ARIFI_GATE_UP_SWIGLU
void reduce_result(FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    // subgroupAdd is probably faster on devices that support it,
    // particularly when the workgroup has more than one subgroup
#if USE_SUBGROUP_ADD
    // sum up partial sums within a subgroup
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    // Go through shared memory to sum partials across subgroups
    if (gl_SubgroupInvocationID == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                tmpsh[j][n][gl_SubgroupID] = temp[j][n];
            }
        }
    }
    barrier();
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            GATHER_WRITE(j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                temp[j][n] = FLOAT_TYPE(0);
                [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                    temp[j][n] += tmpsh[j][n][s];
                }
                APPLY_WEIGHT_SCALE(temp[j][n], first_row + n);
#ifdef MUL_MAT_ID
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse0[expert_i0]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    temp[j][n] *= FLOAT_TYPE(data_fuse1[expert_i0]);
                }
                if (expert_skip) {
                    temp[j][n] = FLOAT_TYPE(0);
                }
#else
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse0[j*p.batch_stride_d + d_offset + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
                    temp[j][n] += FLOAT_TYPE(data_fuse1[j*p.batch_stride_d + d_offset + first_row + n]);
                }
#endif
                data_d[D_COL(j) + d_offset + first_row + n] = D_TYPE(temp[j][n]);
            }
            }
        }
    }
#else
    // sum up partial sums and write back result
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            tmpsh[j][n][tid] = temp[j][n];
        }
    }
    barrier();
    [[unroll]] for (uint s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s) {
            [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
                [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                    tmpsh[j][n][tid] += tmpsh[j][n][tid + s];
                }
            }
        }
        barrier();
    }
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            GATHER_WRITE(j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                APPLY_WEIGHT_SCALE(tmpsh[j][n][0], first_row + n);
#ifdef MUL_MAT_ID
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    tmpsh[j][n][0] += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    tmpsh[j][n][0] *= FLOAT_TYPE(data_fuse0[expert_i0]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
                    const uint expert_i0 = gl_GlobalInvocationID.y;
                    tmpsh[j][n][0] *= FLOAT_TYPE(data_fuse1[expert_i0]);
                }
                if (expert_skip) {
                    tmpsh[j][n][0] = FLOAT_TYPE(0);
                }
#else
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
                    tmpsh[j][n][0] += FLOAT_TYPE(data_fuse0[j*p.batch_stride_d + d_offset + first_row + n]);
                }
                if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
                    tmpsh[j][n][0] += FLOAT_TYPE(data_fuse1[j*p.batch_stride_d + d_offset + first_row + n]);
                }
#endif
                data_d[D_COL(j) + d_offset + first_row + n] = D_TYPE(tmpsh[j][n][0]);
            }
            }
        }
    }
#endif
}
#else
void reduce_result_gate_up(FLOAT_TYPE temp_g[NUM_COLS][NUM_ROWS], FLOAT_TYPE temp_u[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
#if USE_SUBGROUP_ADD
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp_g[j][n] = subgroupAdd(temp_g[j][n]);
            temp_u[j][n] = subgroupAdd(temp_u[j][n]);
        }
    }
    if (gl_SubgroupInvocationID == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                tmpsh[j][n][gl_SubgroupID] = temp_g[j][n];
            }
        }
    }
    barrier();
    FLOAT_TYPE sum_g[NUM_COLS][NUM_ROWS];
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                sum_g[j][n] = FLOAT_TYPE(0);
                [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                    sum_g[j][n] += tmpsh[j][n][s];
                }
            }
        }
    }
    barrier();
    if (gl_SubgroupInvocationID == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                tmpsh[j][n][gl_SubgroupID] = temp_u[j][n];
            }
        }
    }
    barrier();
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            GATHER_WRITE(j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                FLOAT_TYPE sum_u = FLOAT_TYPE(0);
                [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                    sum_u += tmpsh[j][n][s];
                }
                APPLY_WEIGHT_SCALE_GU(sum_g[j][n], sum_u, first_row + n);
                float g = float(sum_g[j][n]);
                float u = float(sum_u);
                if (p.glu_limit > 0.0f) {
                    g = min(g, p.glu_limit);
                    u = clamp(u, -p.glu_limit, p.glu_limit);
                }
                float res = (g / (1.0f + exp(-g))) * u;
#ifdef MUL_MAT_ID
                if (expert_skip) {
                    res = 0.0f;
                }
#endif
                data_d[D_COL(j) + d_offset + first_row + n] = D_TYPE(res);
            }
            }
        }
    }
#else
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            tmpsh[j][n][tid] = temp_g[j][n];
        }
    }
    barrier();
    [[unroll]] for (uint s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s) {
            [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
                [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                    tmpsh[j][n][tid] += tmpsh[j][n][tid + s];
                }
            }
        }
        barrier();
    }
    FLOAT_TYPE sum_g[NUM_COLS][NUM_ROWS];
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                sum_g[j][n] = tmpsh[j][n][0];
            }
        }
    }
    barrier();
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            tmpsh[j][n][tid] = temp_u[j][n];
        }
    }
    barrier();
    [[unroll]] for (uint s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s) {
            [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
                [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                    tmpsh[j][n][tid] += tmpsh[j][n][tid + s];
                }
            }
        }
        barrier();
    }
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            GATHER_WRITE(j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                FLOAT_TYPE sg = sum_g[j][n];
                FLOAT_TYPE su = tmpsh[j][n][0];
                APPLY_WEIGHT_SCALE_GU(sg, su, first_row + n);
                float g = float(sg);
                float u = float(su);
                if (p.glu_limit > 0.0f) {
                    g = min(g, p.glu_limit);
                    u = clamp(u, -p.glu_limit, p.glu_limit);
                }
                float res = (g / (1.0f + exp(-g))) * u;
#ifdef MUL_MAT_ID
                if (expert_skip) {
                    res = 0.0f;
                }
#endif
                data_d[D_COL(j) + d_offset + first_row + n] = D_TYPE(res);
            }
            }
        }
    }
#endif
}
#endif
#endif
