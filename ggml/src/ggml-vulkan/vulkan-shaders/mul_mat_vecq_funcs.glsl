#extension GL_EXT_shader_explicit_arithmetic_types_int32 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#include "types.glsl"

#if defined(DATA_A_Q2_0)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib / 2].d);
}
#elif defined(DATA_A_PQ2_0)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib / 4].d);
}
#elif defined(DATA_A_Q4_0) || defined(DATA_A_Q5_0) || defined(DATA_A_Q8_0) || defined(DATA_A_IQ1_S) || defined(DATA_A_IQ2_XXS) || defined(DATA_A_IQ2_XS) || defined(DATA_A_IQ2_S) || defined(DATA_A_IQ3_XXS) || defined(DATA_A_IQ3_S) || defined(DATA_A_IQ4_XS) || defined(DATA_A_IQ4_NL)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(data_a[ib].d);
}
#endif

#if defined(DATA_A_Q4_1) || defined(DATA_A_Q5_1)
FLOAT_TYPEV2 get_dm(uint ib) {
    return FLOAT_TYPEV2(data_a_packed32[ib].dm);
}
#endif

#if defined(DATA_A_MXFP4)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(e8m0_to_fp32(data_a[ib].e));
}
#elif defined(DATA_A_ROCMFP4_FAST)
FLOAT_TYPE get_dm(uint ib) {
    return FLOAT_TYPE(rocmfp4_ue4m3_to_fp32(data_a[ib].e));
}
#endif

#if defined(DATA_A_Q2_K)
FLOAT_TYPEV2 get_dm(uint ib) {
    const uint ib_k = ib / 8;
    return FLOAT_TYPEV2(data_a_packed32[ib_k].dm);
}
#endif

// Each iqs value maps to a 32-bit integer
#if defined(DATA_A_Q2_0)
uint unpack_q2_0(uint bits) {
    // Move bit pairs [1:0], [3:2], [5:4], [7:6] to [1:0], [9:8], [17:16], [25:24].
    bits &= 0xffu;
    bits = (bits | (bits << 12u)) & 0x000f000fu;
    return (bits | (bits << 6u)) & 0x03030303u;
}

i32vec4 repack4(uint ib, uint iqs) {
    const uint qs_idx = (ib & 1u) * 4u + iqs * 2u;
    const uint bits = pack32(u16vec2(data_a_packed16[ib / 2].qs[qs_idx],
                                     data_a_packed16[ib / 2].qs[qs_idx + 1]));
    return i32vec4(unpack_q2_0(bits), unpack_q2_0(bits >> 8u),
                   unpack_q2_0(bits >> 16u), unpack_q2_0(bits >> 24u));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - dsb.y / float(sum_divisor)));
}
#endif

// PQ2_0: group-128 variant of the Q2_0 path (4 x 32-element chunks per block)
#if defined(DATA_A_PQ2_0)
uint unpack_pq2_0(uint bits) {
    bits &= 0xffu;
    bits = (bits | (bits << 12u)) & 0x000f000fu;
    return (bits | (bits << 6u)) & 0x03030303u;
}

i32vec4 repack4(uint ib, uint iqs) {
    const uint qs_idx = (ib & 3u) * 4u + iqs * 2u;
    const uint bits = pack32(u16vec2(data_a_packed16[ib / 4].qs[qs_idx],
                                     data_a_packed16[ib / 4].qs[qs_idx + 1]));
    return i32vec4(unpack_pq2_0(bits), unpack_pq2_0(bits >> 8u),
                   unpack_pq2_0(bits >> 16u), unpack_pq2_0(bits >> 24u));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - dsb.y / float(sum_divisor)));
}
#endif

#if defined(DATA_A_Q4_0)
// 2-byte loads for Q4_0 blocks (18 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (8 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q4_1)
// 4-byte loads for Q4_1 blocks (20 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t vui = data_a_packed32[ib].qs[iqs];
    return i32vec2( vui       & 0x0F0F0F0F,
                   (vui >> 4) & 0x0F0F0F0F);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q5_0)
// 2-byte loads for Q5_0 blocks (22 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t((uint32_t(data_a_packed16[ib].qh[1]) << 16 | data_a_packed16[ib].qh[0]) >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * (float(q_sum) * dsb.x - (16 / sum_divisor) * dsb.y));
}
#endif

#if defined(DATA_A_Q5_1)
// 4-byte loads for Q5_1 blocks (24 bytes)
i32vec2 repack(uint ib, uint iqs) {
    const u16vec2 quants = u16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                                   data_a_packed16[ib].qs[iqs * 2 + 1]);
    const uint32_t vui = pack32(quants);
    const int32_t qh = int32_t(data_a_packed32[ib].qh >> (4 * iqs));
    const int32_t v0 = int32_t(vui & 0x0F0F0F0F)
                     | ((qh & 0xF) * 0x02040810) & 0x10101010; // (0,1,2,3) -> (4,12,20,28)

    const int32_t v1 = int32_t((vui >> 4) & 0x0F0F0F0F)
                     | (((qh >> 16) & 0xF) * 0x02040810) & 0x10101010; // (16,17,18,19) -> (4,12,20,28)

    return i32vec2(v0, v1);
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const vec2 dma, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * dma.x * dsb.x + dma.y * dsb.y / sum_divisor);
}
#endif

#if defined(DATA_A_Q8_0)
// 2-byte loads for Q8_0 blocks (34 bytes)
int32_t repack(uint ib, uint iqs) {
    return pack32(i16vec2(data_a_packed16[ib].qs[iqs * 2    ],
                          data_a_packed16[ib].qs[iqs * 2 + 1]));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(float(q_sum) * da * dsb.x);
}
#endif

#if defined(DATA_A_ROCMFP4_FAST)
// 1-byte loads for rocmfp4 (17 bytes).
i32vec2 repack(uint ib, uint iqs) {
    const uint32_t qs = pack32(u8vec4(data_a[ib].qs[iqs * 4    ],
                                      data_a[ib].qs[iqs * 4 + 1],
                                      data_a[ib].qs[iqs * 4 + 2],
                                      data_a[ib].qs[iqs * 4 + 3]));

    const u8vec4 i_a0 = unpack8( qs       & 0x0F0F0F0F);
    const u8vec4 i_a1 = unpack8((qs >> 4) & 0x0F0F0F0F);
    return i32vec2(pack32(i8vec4(kvalues_rocmfp4[i_a0.x], kvalues_rocmfp4[i_a0.y], kvalues_rocmfp4[i_a0.z], kvalues_rocmfp4[i_a0.w])),
                   pack32(i8vec4(kvalues_rocmfp4[i_a1.x], kvalues_rocmfp4[i_a1.y], kvalues_rocmfp4[i_a1.z], kvalues_rocmfp4[i_a1.w])));
}

FLOAT_TYPE mul_q8_1(const int32_t q_sum, const float da, const vec2 dsb, const int32_t sum_divisor) {
    return FLOAT_TYPE(da * dsb.x * float(q_sum));
}
#endif

#if defined(DATA_A_Q2_0) || defined(DATA_A_PQ2_0)
struct mmvq_a_t {
    i32vec4 qs_a;
    FLOAT_TYPE d;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    mmvq_a_t a;
    a.qs_a = repack4(ib_a, iqs);
    a.d = get_dm(ib_a);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a.w, cache_b_qs[3]);

    // 16 quants per call => divide sums by 32/16 = 2
    return mul_q8_1(q_sum, a.d, cache_b_ds, 2);
}
#elif defined(DATA_A_NVFP4)
// ArifiLabs v1.2.7: NVFP4 full 32-weight (2x UE4M3 sub-block) DP4A (q8_1) MMVQ (K_PER_ITER=32).
// Single cache_b_ds load, single packed16 d load, 4x coalesced uint32 qs loads, inline UE4M3, 8x dotPacked4x8EXT.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPE d0;
    FLOAT_TYPE d1;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib_nv    = ib_a >> 1u;
    const uint half_idx = ib_a & 1u;
    const uint q0 = data_a_packed32[ib_nv].qs[half_idx * 4u + 0u];
    const uint q1 = data_a_packed32[ib_nv].qs[half_idx * 4u + 1u];
    const uint q2 = data_a_packed32[ib_nv].qs[half_idx * 4u + 2u];
    const uint q3 = data_a_packed32[ib_nv].qs[half_idx * 4u + 3u];
    const uint d01 = uint(data_a_packed16[ib_nv].d[half_idx]);

    const u8vec4 lo0 = unpack8( q0        & 0x0F0F0F0Fu);
    const u8vec4 lo1 = unpack8( q1        & 0x0F0F0F0Fu);
    const u8vec4 hi0 = unpack8((q0 >> 4u) & 0x0F0F0F0Fu);
    const u8vec4 hi1 = unpack8((q1 >> 4u) & 0x0F0F0F0Fu);
    const u8vec4 lo2 = unpack8( q2        & 0x0F0F0F0Fu);
    const u8vec4 lo3 = unpack8( q3        & 0x0F0F0F0Fu);
    const u8vec4 hi2 = unpack8((q2 >> 4u) & 0x0F0F0F0Fu);
    const u8vec4 hi3 = unpack8((q3 >> 4u) & 0x0F0F0F0Fu);

    mmvq_a_t a;
    a.qs_a0 = i32vec4(
        pack32(i8vec4(kvalues_mxfp4[lo0.x], kvalues_mxfp4[lo0.y], kvalues_mxfp4[lo0.z], kvalues_mxfp4[lo0.w])),
        pack32(i8vec4(kvalues_mxfp4[lo1.x], kvalues_mxfp4[lo1.y], kvalues_mxfp4[lo1.z], kvalues_mxfp4[lo1.w])),
        pack32(i8vec4(kvalues_mxfp4[hi0.x], kvalues_mxfp4[hi0.y], kvalues_mxfp4[hi0.z], kvalues_mxfp4[hi0.w])),
        pack32(i8vec4(kvalues_mxfp4[hi1.x], kvalues_mxfp4[hi1.y], kvalues_mxfp4[hi1.z], kvalues_mxfp4[hi1.w]))
    );
    a.qs_a1 = i32vec4(
        pack32(i8vec4(kvalues_mxfp4[lo2.x], kvalues_mxfp4[lo2.y], kvalues_mxfp4[lo2.z], kvalues_mxfp4[lo2.w])),
        pack32(i8vec4(kvalues_mxfp4[lo3.x], kvalues_mxfp4[lo3.y], kvalues_mxfp4[lo3.z], kvalues_mxfp4[lo3.w])),
        pack32(i8vec4(kvalues_mxfp4[hi2.x], kvalues_mxfp4[hi2.y], kvalues_mxfp4[hi2.z], kvalues_mxfp4[hi2.w])),
        pack32(i8vec4(kvalues_mxfp4[hi3.x], kvalues_mxfp4[hi3.y], kvalues_mxfp4[hi3.z], kvalues_mxfp4[hi3.w]))
    );
    a.d0 = FLOAT_TYPE(ue4m3_to_fp32(uint8_t(d01 & 0xFFu)));
    a.d1 = FLOAT_TYPE(ue4m3_to_fp32(uint8_t(d01 >> 8u)));
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum0 = 0;
    q_sum0 += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum0 += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum0 += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum0 += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);

    int32_t q_sum1 = 0;
    q_sum1 += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum1 += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum1 += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum1 += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);

    return FLOAT_TYPE(cache_b_ds.x * 0.5 * fma(a.d0, float(q_sum0), a.d1 * float(q_sum1)));
}
#elif defined(DATA_A_MXFP4)
// ArifiLabs v1.2.7: MXFP4 full 32-weight block DP4A (q8_1) MMVQ (K_PER_ITER=32).
// 4x fewer e8m0 scale loads, 4x fewer cache_b_ds loads, and 1 FP32 scale multiply across all 8x dotPacked4x8EXT.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPE d;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint q0 = pack32(u8vec4(data_a[ib_a].qs[ 0], data_a[ib_a].qs[ 1], data_a[ib_a].qs[ 2], data_a[ib_a].qs[ 3]));
    const uint q1 = pack32(u8vec4(data_a[ib_a].qs[ 4], data_a[ib_a].qs[ 5], data_a[ib_a].qs[ 6], data_a[ib_a].qs[ 7]));
    const uint q2 = pack32(u8vec4(data_a[ib_a].qs[ 8], data_a[ib_a].qs[ 9], data_a[ib_a].qs[10], data_a[ib_a].qs[11]));
    const uint q3 = pack32(u8vec4(data_a[ib_a].qs[12], data_a[ib_a].qs[13], data_a[ib_a].qs[14], data_a[ib_a].qs[15]));

    const u8vec4 lo0 = unpack8( q0        & 0x0F0F0F0Fu);
    const u8vec4 lo1 = unpack8( q1        & 0x0F0F0F0Fu);
    const u8vec4 lo2 = unpack8( q2        & 0x0F0F0F0Fu);
    const u8vec4 lo3 = unpack8( q3        & 0x0F0F0F0Fu);
    const u8vec4 hi0 = unpack8((q0 >> 4u) & 0x0F0F0F0Fu);
    const u8vec4 hi1 = unpack8((q1 >> 4u) & 0x0F0F0F0Fu);
    const u8vec4 hi2 = unpack8((q2 >> 4u) & 0x0F0F0F0Fu);
    const u8vec4 hi3 = unpack8((q3 >> 4u) & 0x0F0F0F0Fu);

    mmvq_a_t a;
    a.qs_a0 = i32vec4(
        pack32(i8vec4(kvalues_mxfp4[lo0.x], kvalues_mxfp4[lo0.y], kvalues_mxfp4[lo0.z], kvalues_mxfp4[lo0.w])),
        pack32(i8vec4(kvalues_mxfp4[lo1.x], kvalues_mxfp4[lo1.y], kvalues_mxfp4[lo1.z], kvalues_mxfp4[lo1.w])),
        pack32(i8vec4(kvalues_mxfp4[lo2.x], kvalues_mxfp4[lo2.y], kvalues_mxfp4[lo2.z], kvalues_mxfp4[lo2.w])),
        pack32(i8vec4(kvalues_mxfp4[lo3.x], kvalues_mxfp4[lo3.y], kvalues_mxfp4[lo3.z], kvalues_mxfp4[lo3.w]))
    );
    a.qs_a1 = i32vec4(
        pack32(i8vec4(kvalues_mxfp4[hi0.x], kvalues_mxfp4[hi0.y], kvalues_mxfp4[hi0.z], kvalues_mxfp4[hi0.w])),
        pack32(i8vec4(kvalues_mxfp4[hi1.x], kvalues_mxfp4[hi1.y], kvalues_mxfp4[hi1.z], kvalues_mxfp4[hi1.w])),
        pack32(i8vec4(kvalues_mxfp4[hi2.x], kvalues_mxfp4[hi2.y], kvalues_mxfp4[hi2.z], kvalues_mxfp4[hi2.w])),
        pack32(i8vec4(kvalues_mxfp4[hi3.x], kvalues_mxfp4[hi3.y], kvalues_mxfp4[hi3.z], kvalues_mxfp4[hi3.w]))
    );
    a.d = FLOAT_TYPE(e8m0_to_fp32(data_a[ib_a].e));
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);

    return FLOAT_TYPE(a.d * cache_b_ds.x * float(q_sum) * 0.5);
}
#elif defined(DATA_A_IQ3_S)
// ArifiLabs T1-6: IQ3_S full 32-weight sub-block DP4A (q8_1) MMVQ (K_PER_ITER=32).
// Single d/scale/qh/cache_b_ds load & single FP32 scale multiply across 8x dotPacked4x8EXT per 32 weights.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPE d;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib_k   = ib_a >> 3u;
    const uint ib32   = ib_a & 7u;
    const uint qs0    = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 0u]);
    const uint qs1    = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 1u]);
    const uint qs2    = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 2u]);
    const uint qs3    = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 3u]);
    const uint qh     = uint(data_a[ib_k].qh[ib32]);
    const uint signs0 = uint(data_a_packed16[ib_k].signs[ib32 * 2u + 0u]);
    const uint signs1 = uint(data_a_packed16[ib_k].signs[ib32 * 2u + 1u]);

#ifdef IQ_NO_SHMEM
    const uint g0 = iq_grid[IQ3S_GRID_OFFSET / 4u + (( qs0       & 0xFFu) | ((qh &   1u) << 8u))];
    const uint g1 = iq_grid[IQ3S_GRID_OFFSET / 4u + (((qs0 >> 8) & 0xFFu) | ((qh &   2u) << 7u))];
    const uint g2 = iq_grid[IQ3S_GRID_OFFSET / 4u + (( qs1       & 0xFFu) | ((qh &   4u) << 6u))];
    const uint g3 = iq_grid[IQ3S_GRID_OFFSET / 4u + (((qs1 >> 8) & 0xFFu) | ((qh &   8u) << 5u))];
    const uint g4 = iq_grid[IQ3S_GRID_OFFSET / 4u + (( qs2       & 0xFFu) | ((qh &  16u) << 4u))];
    const uint g5 = iq_grid[IQ3S_GRID_OFFSET / 4u + (((qs2 >> 8) & 0xFFu) | ((qh &  32u) << 3u))];
    const uint g6 = iq_grid[IQ3S_GRID_OFFSET / 4u + (( qs3       & 0xFFu) | ((qh &  64u) << 2u))];
    const uint g7 = iq_grid[IQ3S_GRID_OFFSET / 4u + (((qs3 >> 8) & 0xFFu) | ((qh & 128u) << 1u))];
#else
    const uint g0 = iq3s_grid[( qs0       & 0xFFu) | ((qh &   1u) << 8u)];
    const uint g1 = iq3s_grid[((qs0 >> 8) & 0xFFu) | ((qh &   2u) << 7u)];
    const uint g2 = iq3s_grid[( qs1       & 0xFFu) | ((qh &   4u) << 6u)];
    const uint g3 = iq3s_grid[((qs1 >> 8) & 0xFFu) | ((qh &   8u) << 5u)];
    const uint g4 = iq3s_grid[( qs2       & 0xFFu) | ((qh &  16u) << 4u)];
    const uint g5 = iq3s_grid[((qs2 >> 8) & 0xFFu) | ((qh &  32u) << 3u)];
    const uint g6 = iq3s_grid[( qs3       & 0xFFu) | ((qh &  64u) << 2u)];
    const uint g7 = iq3s_grid[((qs3 >> 8) & 0xFFu) | ((qh & 128u) << 1u)];
#endif

    const uint m0 = (( signs0         & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1 = (((signs0 >>  4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m2 = (((signs0 >>  8u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m3 = (((signs0 >> 12u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m4 = (( signs1         & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m5 = (((signs1 >>  4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m6 = (((signs1 >>  8u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m7 = (((signs1 >> 12u) & 0xFu) * 0x00204081u) & 0x01010101u;

    const uint scale = (uint(data_a[ib_k].scales[ib32 >> 1u]) >> ((ib32 & 1u) * 4u)) & 0xFu;

    mmvq_a_t a;
    a.qs_a0 = i32vec4(
        int32_t((g0 ^ (m0 * 0xFFu)) + m0),
        int32_t((g1 ^ (m1 * 0xFFu)) + m1),
        int32_t((g2 ^ (m2 * 0xFFu)) + m2),
        int32_t((g3 ^ (m3 * 0xFFu)) + m3)
    );
    a.qs_a1 = i32vec4(
        int32_t((g4 ^ (m4 * 0xFFu)) + m4),
        int32_t((g5 ^ (m5 * 0xFFu)) + m5),
        int32_t((g6 ^ (m6 * 0xFFu)) + m6),
        int32_t((g7 ^ (m7 * 0xFFu)) + m7)
    );
    a.d = FLOAT_TYPE(float(data_a[ib_k].d) * float(1u + 2u * scale));
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);

    return FLOAT_TYPE(a.d * cache_b_ds.x * float(q_sum));
}
#elif defined(DATA_A_IQ2_XS)
// ArifiLabs v1.2.7: IQ2_XS full 32-weight sub-block DP4A (q8_1) MMVQ (K_PER_ITER=32).
// Single d/scales/cache_b_ds load + integer sub-scale combine + 1 FP32 multiply across 8x dotPacked4x8EXT.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPE d;
    uint sc;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib_k  = ib_a >> 3u;
    const uint ib32  = ib_a & 7u;
    const uint qbase = ib32 * 4u;
    const uint qs0   = uint(data_a[ib_k].qs[qbase + 0u]);
    const uint qs1   = uint(data_a[ib_k].qs[qbase + 1u]);
    const uint qs2   = uint(data_a[ib_k].qs[qbase + 2u]);
    const uint qs3   = uint(data_a[ib_k].qs[qbase + 3u]);

#ifdef IQ_NO_SHMEM
    const uvec2 g0 = iq_grid[IQ2XS_GRID_OFFSET / 8u + (qs0 & 511u)];
    const uvec2 g1 = iq_grid[IQ2XS_GRID_OFFSET / 8u + (qs1 & 511u)];
    const uvec2 g2 = iq_grid[IQ2XS_GRID_OFFSET / 8u + (qs2 & 511u)];
    const uvec2 g3 = iq_grid[IQ2XS_GRID_OFFSET / 8u + (qs3 & 511u)];
#else
    const uvec2 g0 = iq2xs_grid[qs0 & 511u];
    const uvec2 g1 = iq2xs_grid[qs1 & 511u];
    const uvec2 g2 = iq2xs_grid[qs2 & 511u];
    const uvec2 g3 = iq2xs_grid[qs3 & 511u];
#endif

    const uint s0_7 = qs0 >> 9u;
    const uint s0   = s0_7 | ((uint(bitCount(s0_7)) & 1u) << 7u);
    const uint s1_7 = qs1 >> 9u;
    const uint s1   = s1_7 | ((uint(bitCount(s1_7)) & 1u) << 7u);
    const uint s2_7 = qs2 >> 9u;
    const uint s2   = s2_7 | ((uint(bitCount(s2_7)) & 1u) << 7u);
    const uint s3_7 = qs3 >> 9u;
    const uint s3   = s3_7 | ((uint(bitCount(s3_7)) & 1u) << 7u);

    const uint m0 = (( s0        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1 = (((s0 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m2 = (( s1        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m3 = (((s1 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m4 = (( s2        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m5 = (((s2 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m6 = (( s3        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m7 = (((s3 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;

    mmvq_a_t a;
    a.qs_a0 = i32vec4(
        int32_t((g0.x ^ (m0 * 0xFFu)) + m0),
        int32_t((g0.y ^ (m1 * 0xFFu)) + m1),
        int32_t((g1.x ^ (m2 * 0xFFu)) + m2),
        int32_t((g1.y ^ (m3 * 0xFFu)) + m3)
    );
    a.qs_a1 = i32vec4(
        int32_t((g2.x ^ (m4 * 0xFFu)) + m4),
        int32_t((g2.y ^ (m5 * 0xFFu)) + m5),
        int32_t((g3.x ^ (m6 * 0xFFu)) + m6),
        int32_t((g3.y ^ (m7 * 0xFFu)) + m7)
    );
    a.d  = FLOAT_TYPE(float(data_a[ib_k].d) * 0.125f);
    a.sc = uint(data_a[ib_k].scales[ib32]);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum0 = 0;
    q_sum0 += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum0 += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum0 += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum0 += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);

    int32_t q_sum1 = 0;
    q_sum1 += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum1 += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum1 += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum1 += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);

    const int32_t scaled_sum = q_sum0 * int32_t(1u + 2u * (a.sc & 0xFu))
                             + q_sum1 * int32_t(1u + 2u * (a.sc >> 4u));
    return FLOAT_TYPE(a.d * cache_b_ds.x * float(scaled_sum));
}
#elif defined(DATA_A_IQ2_S)
// ArifiLabs v1.2.7: IQ2_S full 32-weight sub-block DP4A (q8_1) MMVQ (K_PER_ITER=32).
// Single d/qh/scales/cache_b_ds load + integer sub-scale combine + 1 FP32 multiply across 8x dotPacked4x8EXT.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPE d;
    uint sc;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib_k   = ib_a >> 3u;
    const uint ib32   = ib_a & 7u;
    const uint qs0    = uint(data_a_packed16[ib_k].qs[ib32 * 2u + 0u]);
    const uint qs1    = uint(data_a_packed16[ib_k].qs[ib32 * 2u + 1u]);
    const uint sign0  = uint(data_a_packed16[ib_k].qs[16u + ib32 * 2u + 0u]);
    const uint sign1  = uint(data_a_packed16[ib_k].qs[16u + ib32 * 2u + 1u]);
    const uint qh     = uint(data_a[ib_k].qh[ib32]);

#ifdef IQ_NO_SHMEM
    const uvec2 g0 = iq_grid[IQ2S_GRID_OFFSET / 8u + (( qs0        & 0xFFu) | ((qh & 0x03u) << 8u))];
    const uvec2 g1 = iq_grid[IQ2S_GRID_OFFSET / 8u + (((qs0 >> 8u) & 0xFFu) | ((qh & 0x0Cu) << 6u))];
    const uvec2 g2 = iq_grid[IQ2S_GRID_OFFSET / 8u + (( qs1        & 0xFFu) | ((qh & 0x30u) << 4u))];
    const uvec2 g3 = iq_grid[IQ2S_GRID_OFFSET / 8u + (((qs1 >> 8u) & 0xFFu) | ((qh & 0xC0u) << 2u))];
#else
    const uvec2 g0 = iq2s_grid[( qs0        & 0xFFu) | ((qh & 0x03u) << 8u)];
    const uvec2 g1 = iq2s_grid[((qs0 >> 8u) & 0xFFu) | ((qh & 0x0Cu) << 6u)];
    const uvec2 g2 = iq2s_grid[( qs1        & 0xFFu) | ((qh & 0x30u) << 4u)];
    const uvec2 g3 = iq2s_grid[((qs1 >> 8u) & 0xFFu) | ((qh & 0xC0u) << 2u)];
#endif

    const uint m0 = (( sign0         & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1 = (((sign0 >>  4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m2 = (((sign0 >>  8u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m3 = (((sign0 >> 12u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m4 = (( sign1         & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m5 = (((sign1 >>  4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m6 = (((sign1 >>  8u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m7 = (((sign1 >> 12u) & 0xFu) * 0x00204081u) & 0x01010101u;

    mmvq_a_t a;
    a.qs_a0 = i32vec4(
        int32_t((g0.x ^ (m0 * 0xFFu)) + m0),
        int32_t((g0.y ^ (m1 * 0xFFu)) + m1),
        int32_t((g1.x ^ (m2 * 0xFFu)) + m2),
        int32_t((g1.y ^ (m3 * 0xFFu)) + m3)
    );
    a.qs_a1 = i32vec4(
        int32_t((g2.x ^ (m4 * 0xFFu)) + m4),
        int32_t((g2.y ^ (m5 * 0xFFu)) + m5),
        int32_t((g3.x ^ (m6 * 0xFFu)) + m6),
        int32_t((g3.y ^ (m7 * 0xFFu)) + m7)
    );
    a.d  = FLOAT_TYPE(float(data_a[ib_k].d) * 0.125f);
    a.sc = uint(data_a[ib_k].scales[ib32]);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum0 = 0;
    q_sum0 += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum0 += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum0 += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum0 += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);

    int32_t q_sum1 = 0;
    q_sum1 += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum1 += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum1 += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum1 += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);

    const int32_t scaled_sum = q_sum0 * int32_t(1u + 2u * (a.sc & 0xFu))
                             + q_sum1 * int32_t(1u + 2u * (a.sc >> 4u));
    return FLOAT_TYPE(a.d * cache_b_ds.x * float(scaled_sum));
}
#elif defined(DATA_A_IQ2_XXS)
// ArifiLabs v1.2.7: IQ2_XXS full 32-weight sub-block DP4A (q8_1) MMVQ (K_PER_ITER=32).
// Single signs/d/cache_b_ds load & single FP32 scale multiply across 8x dotPacked4x8EXT per 32 weights.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPE d;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib_k  = ib_a >> 3u;
    const uint ib32  = ib_a & 7u;
    const uint qs0   = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 0u]);
    const uint qs1   = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 1u]);
    const uint signs = pack32(u16vec2(
        data_a_packed16[ib_k].qs[ib32 * 4u + 2u],
        data_a_packed16[ib_k].qs[ib32 * 4u + 3u]
    ));
    const uint s0_7 =  signs         & 0x7Fu;
    const uint s1_7 = (signs >>  7u) & 0x7Fu;
    const uint s2_7 = (signs >> 14u) & 0x7Fu;
    const uint s3_7 = (signs >> 21u) & 0x7Fu;
    const uint s0   = s0_7 | ((uint(bitCount(s0_7)) & 1u) << 7u);
    const uint s1   = s1_7 | ((uint(bitCount(s1_7)) & 1u) << 7u);
    const uint s2   = s2_7 | ((uint(bitCount(s2_7)) & 1u) << 7u);
    const uint s3   = s3_7 | ((uint(bitCount(s3_7)) & 1u) << 7u);

    const uvec2 g0 = iq_grid[IQ2XXS_GRID_OFFSET / 8u + ( qs0        & 0xFFu)];
    const uvec2 g1 = iq_grid[IQ2XXS_GRID_OFFSET / 8u + ((qs0 >> 8u) & 0xFFu)];
    const uvec2 g2 = iq_grid[IQ2XXS_GRID_OFFSET / 8u + ( qs1        & 0xFFu)];
    const uvec2 g3 = iq_grid[IQ2XXS_GRID_OFFSET / 8u + ((qs1 >> 8u) & 0xFFu)];

    const uint m0 = (( s0        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1 = (((s0 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m2 = (( s1        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m3 = (((s1 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m4 = (( s2        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m5 = (((s2 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m6 = (( s3        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m7 = (((s3 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;

    mmvq_a_t a;
    a.qs_a0 = i32vec4(
        int32_t((g0.x ^ (m0 * 0xFFu)) + m0),
        int32_t((g0.y ^ (m1 * 0xFFu)) + m1),
        int32_t((g1.x ^ (m2 * 0xFFu)) + m2),
        int32_t((g1.y ^ (m3 * 0xFFu)) + m3)
    );
    a.qs_a1 = i32vec4(
        int32_t((g2.x ^ (m4 * 0xFFu)) + m4),
        int32_t((g2.y ^ (m5 * 0xFFu)) + m5),
        int32_t((g3.x ^ (m6 * 0xFFu)) + m6),
        int32_t((g3.y ^ (m7 * 0xFFu)) + m7)
    );
    a.d = FLOAT_TYPE(float(data_a[ib_k].d) * (0.125f + 0.25f * float(signs >> 28u)));
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);

    return FLOAT_TYPE(a.d * cache_b_ds.x * float(q_sum));
}
#elif defined(DATA_A_IQ3_XXS)
// ArifiLabs T1-6: IQ3_XXS full 32-weight sub-block DP4A (q8_1) MMVQ (K_PER_ITER=32).
// Single signs/d/cache_b_ds load & single FP32 scale multiply across 8x dotPacked4x8EXT per 32 weights.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPE d;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib_k  = ib_a >> 3u;
    const uint ib32  = ib_a & 7u;
    const uint qs0   = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 0u]);
    const uint qs1   = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 1u]);
    const uint qs2   = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 2u]);
    const uint qs3   = uint(data_a_packed16[ib_k].qs[ib32 * 4u + 3u]);
    const uint signs = pack32(u16vec2(
        data_a_packed16[ib_k].qs[32u + ib32 * 2u],
        data_a_packed16[ib_k].qs[32u + ib32 * 2u + 1u]
    ));
    const uint s0_7 =  signs         & 0x7Fu;
    const uint s1_7 = (signs >>  7u) & 0x7Fu;
    const uint s2_7 = (signs >> 14u) & 0x7Fu;
    const uint s3_7 = (signs >> 21u) & 0x7Fu;
    const uint s0   = s0_7 | ((bitCount(s0_7) & 1u) << 7u);
    const uint s1   = s1_7 | ((bitCount(s1_7) & 1u) << 7u);
    const uint s2   = s2_7 | ((bitCount(s2_7) & 1u) << 7u);
    const uint s3   = s3_7 | ((bitCount(s3_7) & 1u) << 7u);

    const uint g0 = iq_grid[IQ3XXS_GRID_OFFSET / 4u + ( qs0        & 0xFFu)];
    const uint g1 = iq_grid[IQ3XXS_GRID_OFFSET / 4u + ((qs0 >> 8u) & 0xFFu)];
    const uint g2 = iq_grid[IQ3XXS_GRID_OFFSET / 4u + ( qs1        & 0xFFu)];
    const uint g3 = iq_grid[IQ3XXS_GRID_OFFSET / 4u + ((qs1 >> 8u) & 0xFFu)];
    const uint g4 = iq_grid[IQ3XXS_GRID_OFFSET / 4u + ( qs2        & 0xFFu)];
    const uint g5 = iq_grid[IQ3XXS_GRID_OFFSET / 4u + ((qs2 >> 8u) & 0xFFu)];
    const uint g6 = iq_grid[IQ3XXS_GRID_OFFSET / 4u + ( qs3        & 0xFFu)];
    const uint g7 = iq_grid[IQ3XXS_GRID_OFFSET / 4u + ((qs3 >> 8u) & 0xFFu)];

    const uint m0 = (( s0        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1 = (((s0 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m2 = (( s1        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m3 = (((s1 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m4 = (( s2        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m5 = (((s2 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m6 = (( s3        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m7 = (((s3 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;

    mmvq_a_t a;
    a.qs_a0 = i32vec4(
        int32_t((g0 ^ (m0 * 0xFFu)) + m0),
        int32_t((g1 ^ (m1 * 0xFFu)) + m1),
        int32_t((g2 ^ (m2 * 0xFFu)) + m2),
        int32_t((g3 ^ (m3 * 0xFFu)) + m3)
    );
    a.qs_a1 = i32vec4(
        int32_t((g4 ^ (m4 * 0xFFu)) + m4),
        int32_t((g5 ^ (m5 * 0xFFu)) + m5),
        int32_t((g6 ^ (m6 * 0xFFu)) + m6),
        int32_t((g7 ^ (m7 * 0xFFu)) + m7)
    );
    a.d = FLOAT_TYPE(float(data_a[ib_k].d) * (0.25f + 0.5f * float(signs >> 28u)));
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);

    return FLOAT_TYPE(a.d * cache_b_ds.x * float(q_sum));
}
#elif defined(DATA_A_Q4_0)
// ArifiLabs Bonus I: Q4_0 full 32-weight block DP4A (q8_1) MMVQ (K_PER_ITER=32).
// 4x fewer d/cache_b_ds loads and 4x fewer FP32 scale/min ops across 8x dotPacked4x8EXT.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPE dm;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint q0 = pack32(u16vec2(data_a_packed16[ib_a].qs[0], data_a_packed16[ib_a].qs[1]));
    const uint q1 = pack32(u16vec2(data_a_packed16[ib_a].qs[2], data_a_packed16[ib_a].qs[3]));
    const uint q2 = pack32(u16vec2(data_a_packed16[ib_a].qs[4], data_a_packed16[ib_a].qs[5]));
    const uint q3 = pack32(u16vec2(data_a_packed16[ib_a].qs[6], data_a_packed16[ib_a].qs[7]));
    mmvq_a_t a;
    a.qs_a0 = i32vec4( q0        & 0x0F0F0F0Fu,  q1        & 0x0F0F0F0Fu,  q2        & 0x0F0F0F0Fu,  q3        & 0x0F0F0F0Fu);
    a.qs_a1 = i32vec4((q0 >> 4u) & 0x0F0F0F0Fu, (q1 >> 4u) & 0x0F0F0F0Fu, (q2 >> 4u) & 0x0F0F0F0Fu, (q3 >> 4u) & 0x0F0F0F0Fu);
    a.dm = get_dm(ib_a);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);
    return mul_q8_1(q_sum, a.dm, cache_b_ds, 1);
}
#elif defined(DATA_A_Q4_1)
// ArifiLabs Bonus I: Q4_1 full 32-weight block DP4A (q8_1) MMVQ (K_PER_ITER=32).
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPEV2 dm;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint q0 = data_a_packed32[ib_a].qs[0];
    const uint q1 = data_a_packed32[ib_a].qs[1];
    const uint q2 = data_a_packed32[ib_a].qs[2];
    const uint q3 = data_a_packed32[ib_a].qs[3];
    mmvq_a_t a;
    a.qs_a0 = i32vec4( q0        & 0x0F0F0F0Fu,  q1        & 0x0F0F0F0Fu,  q2        & 0x0F0F0F0Fu,  q3        & 0x0F0F0F0Fu);
    a.qs_a1 = i32vec4((q0 >> 4u) & 0x0F0F0F0Fu, (q1 >> 4u) & 0x0F0F0F0Fu, (q2 >> 4u) & 0x0F0F0F0Fu, (q3 >> 4u) & 0x0F0F0F0Fu);
    a.dm = get_dm(ib_a);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);
    return mul_q8_1(q_sum, a.dm, cache_b_ds, 1);
}
#elif defined(DATA_A_Q5_0)
// ArifiLabs Bonus I: Q5_0 full 32-weight block DP4A (q8_1) MMVQ (K_PER_ITER=32).
// 4x fewer d/qh/cache_b_ds loads and 4x fewer FP32 ops (OmniVoice + Qwen3-TTS-12Hz Talker + Q5_0 LLMs).
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPE dm;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint q0 = pack32(u16vec2(data_a_packed16[ib_a].qs[0], data_a_packed16[ib_a].qs[1]));
    const uint q1 = pack32(u16vec2(data_a_packed16[ib_a].qs[2], data_a_packed16[ib_a].qs[3]));
    const uint q2 = pack32(u16vec2(data_a_packed16[ib_a].qs[4], data_a_packed16[ib_a].qs[5]));
    const uint q3 = pack32(u16vec2(data_a_packed16[ib_a].qs[6], data_a_packed16[ib_a].qs[7]));
    const uint qh = (uint(data_a_packed16[ib_a].qh[1]) << 16u) | uint(data_a_packed16[ib_a].qh[0]);
    mmvq_a_t a;
    a.qs_a0 = i32vec4(
        int32_t((q0 & 0x0F0F0F0Fu) | ((( qh         & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t((q1 & 0x0F0F0F0Fu) | ((((qh >>  4u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t((q2 & 0x0F0F0F0Fu) | ((((qh >>  8u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t((q3 & 0x0F0F0F0Fu) | ((((qh >> 12u) & 0xFu) * 0x02040810u) & 0x10101010u))
    );
    a.qs_a1 = i32vec4(
        int32_t(((q0 >> 4u) & 0x0F0F0F0Fu) | ((((qh >> 16u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t(((q1 >> 4u) & 0x0F0F0F0Fu) | ((((qh >> 20u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t(((q2 >> 4u) & 0x0F0F0F0Fu) | ((((qh >> 24u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t(((q3 >> 4u) & 0x0F0F0F0Fu) | ((((qh >> 28u) & 0xFu) * 0x02040810u) & 0x10101010u))
    );
    a.dm = get_dm(ib_a);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);
    return mul_q8_1(q_sum, a.dm, cache_b_ds, 1);
}
#elif defined(DATA_A_Q5_1)
// ArifiLabs Bonus I: Q5_1 full 32-weight block DP4A (q8_1) MMVQ (K_PER_ITER=32) using 32-bit coalesced qs/qh loads.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    FLOAT_TYPEV2 dm;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint q0 = data_a_packed32[ib_a].qs[0];
    const uint q1 = data_a_packed32[ib_a].qs[1];
    const uint q2 = data_a_packed32[ib_a].qs[2];
    const uint q3 = data_a_packed32[ib_a].qs[3];
    const uint qh = data_a_packed32[ib_a].qh;
    mmvq_a_t a;
    a.qs_a0 = i32vec4(
        int32_t((q0 & 0x0F0F0F0Fu) | ((( qh         & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t((q1 & 0x0F0F0F0Fu) | ((((qh >>  4u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t((q2 & 0x0F0F0F0Fu) | ((((qh >>  8u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t((q3 & 0x0F0F0F0Fu) | ((((qh >> 12u) & 0xFu) * 0x02040810u) & 0x10101010u))
    );
    a.qs_a1 = i32vec4(
        int32_t(((q0 >> 4u) & 0x0F0F0F0Fu) | ((((qh >> 16u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t(((q1 >> 4u) & 0x0F0F0F0Fu) | ((((qh >> 20u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t(((q2 >> 4u) & 0x0F0F0F0Fu) | ((((qh >> 24u) & 0xFu) * 0x02040810u) & 0x10101010u)),
        int32_t(((q3 >> 4u) & 0x0F0F0F0Fu) | ((((qh >> 28u) & 0xFu) * 0x02040810u) & 0x10101010u))
    );
    a.dm = get_dm(ib_a);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);
    return mul_q8_1(q_sum, a.dm, cache_b_ds, 1);
}
#elif defined(DATA_A_Q8_0) || defined(DATA_A_ROCMFP4_FAST)
struct mmvq_a_t {
    i32vec2 qs_a;
    FLOAT_TYPE dm;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    mmvq_a_t a;
#if QUANT_R == 2
    a.qs_a = repack(ib_a, iqs);
#else
    a.qs_a = i32vec2(repack(ib_a, iqs * 2),
                     repack(ib_a, iqs * 2 + 1));
#endif
    a.dm = get_dm(ib_a);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a.x,
                             cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a.y,
                             cache_b_qs[1]);

    // 2 quants per call => divide sums by 8/2 = 4
    return mul_q8_1(q_sum, a.dm, cache_b_ds, 4);
}
#endif

#if defined(DATA_A_Q2_K)
// 4-byte loads for Q2_K blocks (84 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;

    return i32vec4((data_a_packed32[ib_k].qs[qs_idx    ] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 1] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 2] >> qs_shift) & 0x03030303,
                   (data_a_packed32[ib_k].qs[qs_idx + 3] >> qs_shift) & 0x03030303);
}

uint8_t get_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    return data_a[ib_k].scales[iqs_k / 4];
}

// ArifiLabs Bonus I: Q2_K hoisted cache_b_sum + pre-multiplied dm_d/dm_m (6 VGPRs vs 8; 4 DP4As vs 8; 0 inner IMULs).
struct mmvq_a_t {
    i32vec4 qs_a;
    float dm_d;
    float dm_m;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    mmvq_a_t a;
    a.qs_a = repack4(ib_a, iqs * 4);
    const uint8_t scale = get_scale(ib_a, iqs * 4);
    const vec2 dm = vec2(get_dm(ib_a));
    a.dm_d = dm.x * float(scale & 0xFu);
    a.dm_m = dm.y * float(scale >> 4u);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    q_sum += dotPacked4x8EXT(a.qs_a.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * (a.dm_d * float(q_sum) - a.dm_m * float(cache_b_sum)));
}
#endif

#if defined(DATA_A_Q3_K)
// 2-byte loads for Q3_K blocks (110 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint qs_idx = (iqs_k / 32) * 8 + (iqs_k % 8);
    const uint qs_shift = ((iqs_k % 32) / 8) * 2;
    const uint hm_shift = iqs_k / 8;

    const uvec4 qs = uvec4( uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].qs[qs_idx * 2 + 7]) << 16));

    const uvec4 hmask = uvec4( uint32_t(data_a_packed16[ib_k].hmask[iqs * 2    ]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 1]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 2]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 3]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 4]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 5]) << 16),
                               uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 6]) |
                              (uint32_t(data_a_packed16[ib_k].hmask[iqs * 2 + 7]) << 16));

    // bitwise OR to add 4 if hmask is set, subtract later
    const uint vals0 = ((    qs.x >> qs_shift) & 0x03030303) |
                       (((hmask.x >> hm_shift) & 0x01010101) << 2);
    const uint vals1 = ((    qs.y >> qs_shift) & 0x03030303) |
                       (((hmask.y >> hm_shift) & 0x01010101) << 2);
    const uint vals2 = ((    qs.z >> qs_shift) & 0x03030303) |
                       (((hmask.z >> hm_shift) & 0x01010101) << 2);
    const uint vals3 = ((    qs.w >> qs_shift) & 0x03030303) |
                       (((hmask.w >> hm_shift) & 0x01010101) << 2);

    // Subtract 4 by twiddling bits rather than using re-packing as mesa
    // compiles repacking poorly.
    return i32vec4(int32_t(((vals0 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals1 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals2 ^ 0x80808080) - 0x04040404) ^ 0x80808080),
                   int32_t(((vals3 ^ 0x80808080) - 0x04040404) ^ 0x80808080));
}

float get_d_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    const uint is = iqs_k / 4;

    const int8_t scale = int8_t(((data_a[ib_k].scales[is % 8      ] >> (4 * (is / 8))) & 0x0F0F) |
                               (((data_a[ib_k].scales[8 + (is % 4)] >> (2 * (is / 4))) & 0x0303) << 4));
    return float(data_a[ib_k].d) * float(scale - 32);
}

struct mmvq_a_t {
    i32vec4 qs_a;
    float d_scale;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    mmvq_a_t a;
    a.qs_a = repack4(ib_a, iqs * 4);
    a.d_scale = get_d_scale(ib_a, iqs * 4);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(a.qs_a.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * a.d_scale * float(q_sum));
}
#endif

#if defined(DATA_A_Q4_K) || defined(DATA_A_Q5_K)
// ArifiLabs Bonus I: Q4_K / Q5_K full 32-weight sub-block DP4A (q8_1) MMVQ (K_PER_ITER=32) with 128-bit uvec4 loads.
// Q4_K: 3x 128-bit loads (vs 12x 32-bit); Q5_K: 5x 128-bit loads (vs 20x 32-bit); 2x fewer scale unpacks & FP32 ops.
struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    vec2 dm_scale;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib_k     = ib_a >> 3u;
    const uint ib32     = ib_a & 7u;
    const uint qs_shift = (ib32 & 1u) * 4u;

#if defined(DATA_A_Q4_K)
    const uvec4 hdr = data_a_packed128[ib_k].q4k[0];
    const uint  qi  = 1u + (ib32 & 6u);
    const uvec4 q0  = data_a_packed128[ib_k].q4k[qi     ];
    const uvec4 q1  = data_a_packed128[ib_k].q4k[qi + 1u];
#else // defined(DATA_A_Q5_K)
    const uvec4 hdr = data_a_packed128[ib_k].q5k[0];
    const uvec4 h0  = data_a_packed128[ib_k].q5k[1];
    const uvec4 h1  = data_a_packed128[ib_k].q5k[2];
    const uint  qi  = 3u + (ib32 & 6u);
    const uvec4 q0  = data_a_packed128[ib_k].q5k[qi     ];
    const uvec4 q1  = data_a_packed128[ib_k].q5k[qi + 1u];
#endif

    const uvec3 scales = hdr.yzw;
    const uint scalesoffs = (ib32 & 3u) * 8u;
    const uint scidx0 = (ib32 < 4u) ? 0u : 2u;
    const uint scidxshift0 = scalesoffs;
    const uint scidxshift1 = (ib32 < 4u) ? scalesoffs : scalesoffs + 2u;
    const uint mbidx0 = (ib32 < 4u) ? 1u : 2u;
    const uint mbidxshift0 = (ib32 < 4u) ? scalesoffs : scalesoffs + 4u;
    const uint mbidxshift1 = (ib32 < 4u) ? scalesoffs : scalesoffs + 2u;
    const uint sc    = ((scales[scidx0] >> scidxshift0) & 0xFu) | ((scales[0] >> scidxshift1) & 0x30u);
    const uint mbyte = ((scales[mbidx0] >> mbidxshift0) & 0xFu) | ((scales[1] >> mbidxshift1) & 0x30u);

    mmvq_a_t a;
#if defined(DATA_A_Q4_K)
    a.qs_a0 = i32vec4((q0 >> qs_shift) & 0x0F0F0F0Fu);
    a.qs_a1 = i32vec4((q1 >> qs_shift) & 0x0F0F0F0Fu);
#else // defined(DATA_A_Q5_K)
    a.qs_a0 = i32vec4(((q0 >> qs_shift) & 0x0F0F0F0Fu) | (((h0 >> ib32) & 0x01010101u) << 4u));
    a.qs_a1 = i32vec4(((q1 >> qs_shift) & 0x0F0F0F0Fu) | (((h1 >> ib32) & 0x01010101u) << 4u));
#endif
    a.dm_scale = unpackHalf2x16(hdr.x) * vec2(float(sc), float(mbyte));
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);

#ifdef ARIFI_MMVQ_PRECISE
    // lane-304 F2: no FMA contraction, so every NUM_COLS specialization rounds column j as NUM_COLS 1 does.
    precise float r = float(cache_b_ds.x) * float(a.dm_scale.x) * float(q_sum) - float(a.dm_scale.y) * float(cache_b_ds.y);
    return FLOAT_TYPE(r);
#else
    return FLOAT_TYPE(float(cache_b_ds.x) * float(a.dm_scale.x) * float(q_sum) - float(a.dm_scale.y) * float(cache_b_ds.y));
#endif
}
#endif

#if defined(DATA_A_Q6_K)
// 2-byte loads for Q6_K blocks (210 bytes)
i32vec4 repack4(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;

    const uint ql_idx = (iqs_k / 32) * 16 + iqs_k % 16;
    const uint ql_shift = ((iqs_k % 32) / 16) * 4;

    const uint qh_idx = (iqs_k / 32) * 8 + iqs;
    const uint qh_shift = ((iqs_k % 32) / 8) * 2;

    const uvec4 ql = uvec4( uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].ql[ql_idx * 2 + 7]) << 16));

    const uvec4 qh = uvec4( uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2    ]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 1]) << 16),
                            uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 2]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 3]) << 16),
                            uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 4]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 5]) << 16),
                            uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 6]) |
                           (uint32_t(data_a_packed16[ib_k].qh[qh_idx * 2 + 7]) << 16));

    const uint vals0 = (( ql.x >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.x >> qh_shift) & 0x03030303) << 4);
    const uint vals1 = (( ql.y >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.y >> qh_shift) & 0x03030303) << 4);
    const uint vals2 = (( ql.z >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.z >> qh_shift) & 0x03030303) << 4);
    const uint vals3 = (( ql.w >> ql_shift) & 0x0F0F0F0F) |
                       (((qh.w >> qh_shift) & 0x03030303) << 4);

    // Subtract 32 by twiddling bits rather than using re-packing as mesa
    // compiles repacking poorly.
    return i32vec4(int32_t(((vals0 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                   int32_t(((vals1 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                   int32_t(((vals2 ^ 0x80808080) - 0x20202020) ^ 0x80808080),
                   int32_t(((vals3 ^ 0x80808080) - 0x20202020) ^ 0x80808080));
}

float get_d_scale(uint ib, uint iqs) {
    const uint ib_k = ib / 8;
    const uint iqs_k = (ib % 8) * 8 + iqs;
    return float(data_a[ib_k].d) * float(data_a[ib_k].scales[iqs_k / 4]);
}

struct mmvq_a_t {
    i32vec4 qs_a;
    float d_scale;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    mmvq_a_t a;
    a.qs_a = repack4(ib_a, iqs * 4);
    a.d_scale = get_d_scale(ib_a, iqs * 4);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(a.qs_a.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a.w, cache_b_qs[3]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(a.d_scale) * float(q_sum));
}
#endif

#if defined(DATA_A_IQ4_XS)
struct mmvq_a_t {
    i32vec2 qs_a[4];
    float d;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib = ib_a / 8;
    const uint ib32 = ib_a % 8;

    mmvq_a_t a;
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uint32_t vui = data_a_packed32[ib].qs[4 * ib32 + j];
        a.qs_a[j] = iq4nl_to_i8x8(vui);
    }

    const uint sl = (data_a_packed32[ib].scales_l >> (4 * ib32)) & 0xF;
    const uint sh = (data_a_packed32[ib].scales_h >> (2 * ib32)) & 3;
    a.d = float(data_a[ib].d) * float(int(sl | (sh << 4)) - 32);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        q_sum += dotPacked4x8EXT(a.qs_a[j].x, cache_b_qs[j]);
        q_sum += dotPacked4x8EXT(a.qs_a[j].y, cache_b_qs[j + 4]);
    }

    return FLOAT_TYPE(float(cache_b_ds.x) * a.d * float(q_sum));
}
#endif

#if defined(DATA_A_IQ4_NL)
// ArifiLabs v1.1.3: Full 32-weight block per iter (K_PER_ITER=32), 1x scale read + 8x DP4A per block.
struct mmvq_a_t {
    i32vec2 qs_a[4];
    float d;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    mmvq_a_t a;
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        const uint32_t vui = pack32(u16vec2(data_a_packed16[ib_a].qs[2 * j    ],
                                            data_a_packed16[ib_a].qs[2 * j + 1]));
        a.qs_a[j] = iq4nl_to_i8x8(vui);
    }
    a.d = float(data_a[ib_a].d);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;
    [[unroll]] for (uint j = 0; j < 4; ++j) {
        q_sum += dotPacked4x8EXT(a.qs_a[j].x, cache_b_qs[j]);
        q_sum += dotPacked4x8EXT(a.qs_a[j].y, cache_b_qs[j + 4]);
    }

    return FLOAT_TYPE(float(cache_b_ds.x) * a.d * float(q_sum));
}
#endif

#if defined(DATA_A_IQ1_S)
void repack8(uint ib, uint iqs, out i32vec4 out0, out i32vec4 out1) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];

    const uint qs16_0 = data_a_packed16[ib].qs[(4 * ib32 + 0) / 2];
    const uint qs16_1 = data_a_packed16[ib].qs[(4 * ib32 + 2) / 2];

    const uint qs0 = qs16_0 & 0xFF;
    const uint qs1 = qs16_0 >> 8;
    const uint qs2 = qs16_1 & 0xFF;
    const uint qs3 = qs16_1 >> 8;

    const uint hi0 = bitfieldExtract(qh, 3 * int(0), 3);
    const uint hi1 = bitfieldExtract(qh, 3 * int(1), 3);
    const uint hi2 = bitfieldExtract(qh, 3 * int(2), 3);
    const uint hi3 = bitfieldExtract(qh, 3 * int(3), 3);

    const int32_t grid0 = int32_t(iq1s_grid_gpu[qs0 | (hi0 << 8)]);
    const int32_t grid1 = int32_t(iq1s_grid_gpu[qs1 | (hi1 << 8)]);
    const int32_t grid2 = int32_t(iq1s_grid_gpu[qs2 | (hi2 << 8)]);
    const int32_t grid3 = int32_t(iq1s_grid_gpu[qs3 | (hi3 << 8)]);

    out0 = i32vec4((grid0 >> 0) & 0x0F0F0F0F,
                   (grid0 >> 4) & 0x0F0F0F0F,
                   (grid1 >> 0) & 0x0F0F0F0F,
                   (grid1 >> 4) & 0x0F0F0F0F);
    out1 = i32vec4((grid2 >> 0) & 0x0F0F0F0F,
                   (grid2 >> 4) & 0x0F0F0F0F,
                   (grid3 >> 0) & 0x0F0F0F0F,
                   (grid3 >> 4) & 0x0F0F0F0F);
}

vec2 get_dm(uint ib, uint iqs) {
    const uint ib32 = iqs / 32;

    const uint qh = data_a[ib].qh[ib32];
    const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;

    const float d = float(data_a[ib].d);
    const float dl = d * float(2 * bitfieldExtract(qh, 12, 3) + 1);

    // the -1 cancels out the bias in iq1s_grid_gpu
    return FLOAT_TYPEV2(dl, dl * (delta - 1));
}

struct mmvq_a_t {
    i32vec4 qs_a0;
    i32vec4 qs_a1;
    vec2 dm;
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    mmvq_a_t a;
    repack8(ib_k, iqs_k, a.qs_a0, a.qs_a1);
    a.dm = get_dm(ib_k, iqs_k);
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    int32_t q_sum = 0;

    q_sum += dotPacked4x8EXT(a.qs_a0.x, cache_b_qs[0]);
    q_sum += dotPacked4x8EXT(a.qs_a0.y, cache_b_qs[1]);
    q_sum += dotPacked4x8EXT(a.qs_a0.z, cache_b_qs[2]);
    q_sum += dotPacked4x8EXT(a.qs_a0.w, cache_b_qs[3]);
    q_sum += dotPacked4x8EXT(a.qs_a1.x, cache_b_qs[4]);
    q_sum += dotPacked4x8EXT(a.qs_a1.y, cache_b_qs[5]);
    q_sum += dotPacked4x8EXT(a.qs_a1.z, cache_b_qs[6]);
    q_sum += dotPacked4x8EXT(a.qs_a1.w, cache_b_qs[7]);

    return FLOAT_TYPE(float(cache_b_ds.x) * float(a.dm.x) * float(q_sum) + float(a.dm.y) * float(cache_b_ds.y));
}
#endif

#if defined(DATA_A_IQ1_M)
struct mmvq_a_t {
    int32_t grid[4];
    float dl[4];
    float delta_m1[4];
};

mmvq_a_t mmvq_load_a(const uint ib_a, const uint iqs) {
    const uint ib_k = ib_a / 8;
    const uint iqs_k = (ib_a % 8) * 32 + iqs * 32;

    const uint ib32 = iqs_k / 32;
    const uint ib64 = ib32 / 2;

    const uint16_t[4] scales = data_a[ib_k].scales;
    const u16vec4 s = u16vec4(scales[0], scales[1], scales[2], scales[3]) >> 12;
    const float d = float(unpackHalf2x16(s.x | (s.y << 4) | (s.z << 8) | (s.w << 12)).x);

    const uint qs32 = data_a_packed32[ib_k].qs[ib32];
    const uint qh16 = data_a_packed16[ib_k].qh[ib32];

    const uint sc = data_a[ib_k].scales[ib64];
    mmvq_a_t a;
    [[unroll]] for (int l = 0; l < 4; ++l) {
        const uint ib16 = 2 * ib32 + l / 2;
        a.dl[l] = d * (2 * bitfieldExtract(sc, 3 * int(ib16 & 3), 3) + 1);
        const uint qh = qh16 >> (4 * l);
        const uint qs = (qs32 >> (8 * l)) & 0xFF;
        const float delta = ((qh & 8) != 0) ? -IQ1M_DELTA : IQ1M_DELTA;
        // the -1 cancels out the bias in iq1s_grid_gpu
        a.delta_m1[l] = delta - 1;
        a.grid[l] = int32_t(iq1s_grid_gpu[qs | ((qh & 7) << 8)]);
    }
    return a;
}

FLOAT_TYPE mmvq_dot_a(const mmvq_a_t a) {
    float sum = 0;
    [[unroll]] for (int l = 0; l < 4; ++l) {
        int32_t q_sum = 0;
        q_sum += dotPacked4x8EXT((a.grid[l] >> 0) & 0x0F0F0F0F, cache_b_qs[2 * l + 0]);
        q_sum += dotPacked4x8EXT((a.grid[l] >> 4) & 0x0F0F0F0F, cache_b_qs[2 * l + 1]);

        int32_t y_sum = 0;
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 0]);
        y_sum += dotPacked4x8EXT(int(0x01010101), cache_b_qs[2 * l + 1]);

        sum += a.dl[l] * (q_sum + y_sum * a.delta_m1[l]);
    }
    sum *= float(cache_b_ds.x);

    return sum;
}
#endif

// arifi lane-235 / R48b (row 30): OFF arm calls this; ON arm calls mmvq_load_a() once per (row, k-slice)
// and mmvq_dot_a() per column (bit-identical by construction).
FLOAT_TYPE mmvq_dot_product(const uint ib_a, const uint iqs) {
    return mmvq_dot_a(mmvq_load_a(ib_a, iqs));
}
