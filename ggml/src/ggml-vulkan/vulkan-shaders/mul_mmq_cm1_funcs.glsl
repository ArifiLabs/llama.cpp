// Per-quant-type data structures and functions for the cm1 int8 coopmat path.
// Each quant type defines:
//   struct block_a_prefetch  — register data for one A-block per thread
//   block_a_load()           — load from global memory into a block_a_prefetch
//   block_a_to_shmem()       — unpack and write to shared memory
//   struct block_a_scale     - raw scale data of one A-block, loaded by a single thread
//   block_a_scale_load()     - load from global memory into a block_a_scale
//   block_a_scale_to_shmem() - decode and write to shared memory with a_scale_store()
//   A_IB_LO_MASK             - the low A-block index bits the decode depends on, passed as ib_lo
//                              (sub-block of a superblock, parity of a block that is not 4-byte aligned)
// Types with a common scale layout define A_SCALE_F16_D, A_SCALE_F16_DM or A_SCALE_K4 instead of
// the block_a_scale functions; the shared implementations follow the type list.
// block_a_load() should only issue loads: ALU work on loaded data belongs to the *_to_shmem functions,
// otherwise the prefetch has to wait for its own loads before the WMMA work it is meant to overlap.

// Q4_0, Q5_0, Q8_0 and IQ4_NL blocks are 2 mod 4 bytes long, so their 4-byte fields are 4-byte aligned
// only in every other block. block_a_load() loads the two 32-bit words covering such a field and the LDS store
// extracts it: extracting at load time (as compilers do for a merged 16-bit pair) makes the prefetch wait
// for its own loads.
uvec2 a_load_window(uint byte_off) {
    const uint i = byte_off >> 2;
    return uvec2(data_a_u32[i], data_a_u32[i + 1u]);
}

// 3x32-bit window covering an 8-byte 2-byte-aligned slice (Q6_K/Q3_K); pure global loads, zero ALU wait.
uvec3 a_load_window8(uint word_off) {
    return uvec3(data_a_u32[word_off], data_a_u32[word_off + 1u], data_a_u32[word_off + 2u]);
}

#ifndef ARIFI_CM1_UP_PASS
// The field from a_load_window(), for a block size and field offset both 2 mod 4.
uint32_t a_window_u32(uvec2 w, uint ib_lo) {
    return (ib_lo & 1u) == 0u ? (w.x >> 16u) | (w.y << 16u) : w.x;
}

// Extract an 8-byte 2-byte-aligned field from a_load_window8() for even (ib_k_odd==0) or odd (ib_k_odd==1) superblocks.
uvec2 a_window8_uvec2(uvec3 w, uint ib_k_odd) {
    return ib_k_odd != 0u
        ? uvec2((w.x >> 16u) | (w.y << 16u), (w.y >> 16u) | (w.z << 16u))
        : uvec2(w.x, w.y);
}

#ifdef A_KVALUES
// Four 4-bit indices, one per byte, to their int8 values.
uint32_t a_kvalues4(uint32_t idx) {
    const u8vec4 i = unpack8(idx);
    return pack32(i8vec4(cm1_kvalues[i.x], cm1_kvalues[i.y], cm1_kvalues[i.z], cm1_kvalues[i.w]));
}
#endif
#endif // !ARIFI_CM1_UP_PASS

// a_scale_fetch() returns (scale, -ACC_BIAS_F * scale, min) of scale group g for the epilogue.
#ifdef A_HAS_MIN
void a_scale_store(uint ks, uint row, float d, float m) {
    buf_a_dm[ks * BM + row] = vec2(d, m);
}
void a_scale_zero(uint ks, uint row) {
    a_scale_store(ks, row, 0.0, 0.0);
}
vec3 a_scale_fetch(uint ks, uint g, uint row) {
    const vec2 dm = buf_a_dm[ks * BM + row];
    return vec3(dm.x, -ACC_BIAS_F * dm.x, dm.y);
}
#elif KSCALES == 2
void a_scale_store(uint ks, uint row, float d0, float d1) {
    buf_a_d[(ks * KSCALES    ) * BM + row] = d0;
    buf_a_d[(ks * KSCALES + 1) * BM + row] = d1;
}
void a_scale_zero(uint ks, uint row) {
    a_scale_store(ks, row, 0.0, 0.0);
}
vec3 a_scale_fetch(uint ks, uint g, uint row) {
    const float d = buf_a_d[(ks * KSCALES + g) * BM + row];
    return vec3(d, -ACC_BIAS_F * d, 0.0);
}
#else
void a_scale_store(uint ks, uint row, float d) {
    buf_a_dn[ks * BM + row] = vec2(d, -ACC_BIAS_F * d);
}
void a_scale_zero(uint ks, uint row) {
    a_scale_store(ks, row, 0.0);
}
vec3 a_scale_fetch(uint ks, uint g, uint row) {
    return vec3(buf_a_dn[ks * BM + row], 0.0);
}
#endif

#if defined(DATA_A_Q4_0)

#define A_IB_LO_MASK 1u
#define A_SCALE_F16_D
struct block_a_prefetch {
    uvec2 qs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = a_load_window(ib * 18u + 2u + loadr * 4u);
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    const uint32_t qs = a_window_u32(blk.qs, ib_lo);
    uint32_t lo4 = qs & 0x0F0F0F0F;
    uint32_t hi4 = (qs >> 4) & 0x0F0F0F0F;
    lo4 = ((lo4 | 0x80808080) - 0x08080808) ^ 0x80808080;
    hi4 = ((hi4 | 0x80808080) - 0x08080808) ^ 0x80808080;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr    ] = lo4;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr + 4] = hi4;
}

#elif defined(DATA_A_Q4_1)

#define A_IB_LO_MASK 0u
#define A_SCALE_F16_DM
struct block_a_prefetch {
    uint32_t qs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = data_a_packed32[ib].qs[loadr];
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    // Store raw unsigned nibbles; the -8 offset is absorbed by the min term.
    uint32_t lo4 = blk.qs & 0x0F0F0F0F;
    uint32_t hi4 = (blk.qs >> 4) & 0x0F0F0F0F;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr    ] = lo4;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr + 4] = hi4;
}

#elif defined(DATA_A_Q5_0)

#define A_IB_LO_MASK 1u
#define A_SCALE_F16_D
struct block_a_prefetch {
    uvec2 qs;
    uvec2 qh;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = a_load_window(ib * 22u + 6u + loadr * 4u);
    blk.qh = a_load_window(ib * 22u + 2u);
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    const uint32_t qs = a_window_u32(blk.qs, ib_lo);
    const uint32_t qh = a_window_u32(blk.qh, ib_lo);
    uint32_t lo4 = qs & 0x0F0F0F0F;
    uint32_t hi4 = (qs >> 4) & 0x0F0F0F0F;
    lo4 |= ((qh >> (4u * loadr       )) & 0xFu) * 0x02040810u & 0x10101010u;
    hi4 |= ((qh >> (4u * loadr + 16u )) & 0xFu) * 0x02040810u & 0x10101010u;
    lo4 = ((lo4 | 0x80808080) - 0x10101010) ^ 0x80808080;
    hi4 = ((hi4 | 0x80808080) - 0x10101010) ^ 0x80808080;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr    ] = lo4;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr + 4] = hi4;
}

#elif defined(DATA_A_Q5_1)

#define A_IB_LO_MASK 0u
#define A_SCALE_F16_DM
struct block_a_prefetch {
    uint32_t qs;
    uint32_t qh;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = data_a_packed32[ib].qs[loadr];
    blk.qh = data_a_packed32[ib].qh;
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    // Store raw unsigned 5-bit values; the -16 offset is absorbed by the min term.
    uint32_t lo4 = blk.qs & 0x0F0F0F0F;
    uint32_t hi4 = (blk.qs >> 4) & 0x0F0F0F0F;
    lo4 |= ((blk.qh >> (4u * loadr       )) & 0xFu) * 0x02040810u & 0x10101010u;
    hi4 |= ((blk.qh >> (4u * loadr + 16u )) & 0xFu) * 0x02040810u & 0x10101010u;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr    ] = lo4;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr + 4] = hi4;
}

#elif defined(DATA_A_Q8_0)

#define A_IB_LO_MASK 1u
#define A_SCALE_F16_D
struct block_a_prefetch {
    uvec2 qs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = a_load_window(ib * 34u + 2u + loadr * 4u);
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr] = a_window_u32(blk.qs, ib_lo);
}

#elif defined(DATA_A_IQ4_NL)

#define A_IB_LO_MASK 1u
#define A_SCALE_F16_D
struct block_a_prefetch {
    uvec2 qs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = a_load_window(ib * 18u + 2u + loadr * 4u);
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    const uint32_t qs = a_window_u32(blk.qs, ib_lo);
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr    ] = a_kvalues4(qs & 0x0F0F0F0F);
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr + 4] = a_kvalues4((qs >> 4) & 0x0F0F0F0F);
}

#elif defined(DATA_A_IQ4_XS)

#define A_IB_LO_MASK 7u
struct block_a_prefetch {
    uint32_t qs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 8;
    const uint ib32 = ib % 8;
    blk.qs = data_a_packed32[ib_k].qs[4 * ib32 + loadr];
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr    ] = a_kvalues4(blk.qs & 0x0F0F0F0F);
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr + 4] = a_kvalues4((blk.qs >> 4) & 0x0F0F0F0F);
}

struct block_a_scale {
    float16_t d;
    uint16_t scales_h;
    uint32_t scales_l;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    const uint ib_k = ib / 8;
    sc.d = data_a_packed32[ib_k].d;
    sc.scales_h = data_a_packed32[ib_k].scales_h;
    sc.scales_l = data_a_packed32[ib_k].scales_l;
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    const uint sl = (sc.scales_l >> (4 * ib_lo)) & 0xF;
    const uint sh = (uint(sc.scales_h) >> (2 * ib_lo)) & 3;
    a_scale_store(ks, row, float(sc.d) * float(int(sl | (sh << 4)) - 32));
}

#elif defined(DATA_A_IQ3_S)

// ArifiLabs v1.2.5: A_PREFETCH_PAIR remaps loadr=0..3 across (ks0, ks0+1) so each lane loads
// 4 contiguous uint16s (qs0, qs1, qh, signs) with zero redundant qh/signs loads (-33% loads & pre_a VGPRs)
// and bank-conflict-free 4-word contiguous LDS stores.
#define A_IB_LO_MASK 7u
#define A_PREFETCH_PAIR
struct block_a_prefetch {
    uint16_t qs0;
    uint16_t qs1;
    uint16_t qh;
    uint16_t signs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib >> 3u;
    const uint ib32_pair = ib & 7u;
    const uint pair_ks = loadr >> 1u;
    const uint half_r  = loadr & 1u;
    const uint ib32 = ib32_pair + pair_ks;
    blk.qs0   = data_a_packed16[ib_k].qs[ib32 * 4u + half_r * 2u     ];
    blk.qs1   = data_a_packed16[ib_k].qs[ib32 * 4u + half_r * 2u + 1u];
    blk.qh    = data_a_packed16[ib_k].qh[ib32_pair >> 1u];
    blk.signs = data_a_packed16[ib_k].signs[ib32 * 2u + half_r];
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks0, uint loadr) {
    const uint pair_ks = loadr >> 1u;
    const uint half_r  = loadr & 1u;
    const uint ks = ks0 + pair_ks;
    const uint qs0 = uint(blk.qs0);
    const uint qs1 = uint(blk.qs1);
    const uint qh4 = (uint(blk.qh) >> (pair_ks * 8u + half_r * 4u)) & 0xFu;
    const uint signs = uint(blk.signs);
    const uint g0 = iq3s_grid[( qs0        & 0xFFu) | ((qh4 & 1u) << 8u)];
    const uint g1 = iq3s_grid[((qs0 >> 8u) & 0xFFu) | ((qh4 & 2u) << 7u)];
    const uint g2 = iq3s_grid[( qs1        & 0xFFu) | ((qh4 & 4u) << 6u)];
    const uint g3 = iq3s_grid[((qs1 >> 8u) & 0xFFu) | ((qh4 & 8u) << 5u)];
    const uint m0 = (( signs         & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1 = (((signs >>  4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m2 = (((signs >>  8u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m3 = (((signs >> 12u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint base = buf_ib * QPITCH + ks * (BK / 4u) + half_r * 4u;
    buf_a_qs[base + 0u] = (g0 ^ (m0 * 0xFFu)) + m0;
    buf_a_qs[base + 1u] = (g1 ^ (m1 * 0xFFu)) + m1;
    buf_a_qs[base + 2u] = (g2 ^ (m2 * 0xFFu)) + m2;
    buf_a_qs[base + 3u] = (g3 ^ (m3 * 0xFFu)) + m3;
}

struct block_a_scale {
    float16_t d;
    uint16_t scales;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    const uint ib_k = ib / 8u;
    const uint ib32 = ib % 8u;
    sc.d      = data_a_packed16[ib_k].d;
    sc.scales = data_a_packed16[ib_k].scales[ib32 >> 2u];
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    const uint scale = (uint(sc.scales) >> ((ib_lo & 3u) * 4u)) & 0xFu;
    a_scale_store(ks, row, float(sc.d) * float(1u + 2u * scale));
}

#elif defined(DATA_A_IQ3_XXS)

// ArifiLabs v1.2.5: IQ3_XXS INT8-CM1 with A_PREFETCH_PAIR + zero-ALU block_a_load()
// (eliminates vmcnt(0) prefetch stall on signs packing + cuts global loads & pre_a VGPRs by 33%).
#define A_IB_LO_MASK 7u
#define A_PREFETCH_PAIR
struct block_a_prefetch {
    uint16_t qs0;
    uint16_t qs1;
    uint16_t signs_lo;
    uint16_t signs_hi;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib >> 3u;
    const uint pair_ks = loadr >> 1u;
    const uint half_r  = loadr & 1u;
    const uint ib32 = (ib & 7u) + pair_ks;
    blk.qs0      = data_a_packed16[ib_k].qs[ib32 * 4u + half_r * 2u     ];
    blk.qs1      = data_a_packed16[ib_k].qs[ib32 * 4u + half_r * 2u + 1u];
    blk.signs_lo = data_a_packed16[ib_k].qs[32u + ib32 * 2u     ];
    blk.signs_hi = data_a_packed16[ib_k].qs[32u + ib32 * 2u + 1u];
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks0, uint loadr) {
    const uint pair_ks = loadr >> 1u;
    const uint half_r  = loadr & 1u;
    const uint ks = ks0 + pair_ks;
    const uint qs0 = uint(blk.qs0);
    const uint qs1 = uint(blk.qs1);
    const uint signs = uint(blk.signs_lo) | (uint(blk.signs_hi) << 16u);
    const uint s7_0 = bitfieldExtract(signs, int((half_r * 2u     ) * 7u), 7);
    const uint s7_1 = bitfieldExtract(signs, int((half_r * 2u + 1u) * 7u), 7);
    const uint s8_0 = s7_0 | ((uint(bitCount(s7_0)) & 1u) << 7u);
    const uint s8_1 = s7_1 | ((uint(bitCount(s7_1)) & 1u) << 7u);
    const uint g0 = iq3xxs_grid[ qs0        & 0xFFu];
    const uint g1 = iq3xxs_grid[(qs0 >> 8u) & 0xFFu];
    const uint g2 = iq3xxs_grid[ qs1        & 0xFFu];
    const uint g3 = iq3xxs_grid[(qs1 >> 8u) & 0xFFu];
    const uint m0 = (( s8_0        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1 = (((s8_0 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m2 = (( s8_1        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m3 = (((s8_1 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint base = buf_ib * QPITCH + ks * (BK / 4u) + half_r * 4u;
    buf_a_qs[base + 0u] = (g0 ^ (m0 * 0xFFu)) + m0;
    buf_a_qs[base + 1u] = (g1 ^ (m1 * 0xFFu)) + m1;
    buf_a_qs[base + 2u] = (g2 ^ (m2 * 0xFFu)) + m2;
    buf_a_qs[base + 3u] = (g3 ^ (m3 * 0xFFu)) + m3;
}

struct block_a_scale {
    float16_t d;
    uint16_t hi_sign;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    const uint ib_k = ib / 8u;
    const uint ib32 = ib % 8u;
    sc.d       = data_a_packed16[ib_k].d;
    sc.hi_sign = data_a_packed16[ib_k].qs[32u + ib32 * 2u + 1u];
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    a_scale_store(ks, row, float(sc.d) * (0.25f + 0.5f * float(uint(sc.hi_sign) >> 12u)));
}

#elif defined(DATA_A_IQ2_XXS)

// ArifiLabs v1.2.5: IQ2_XXS INT8-CM1 with A_PREFETCH_PAIR (3 loads vs 6, -50% global loads & pre_a VGPRs).
#define A_IB_LO_MASK 7u
#define A_PREFETCH_PAIR
struct block_a_prefetch {
    uint16_t qs;
    uint16_t signs_lo;
    uint16_t signs_hi;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib >> 3u;
    const uint pair_ks = loadr >> 1u;
    const uint half_r  = loadr & 1u;
    const uint ib32 = (ib & 7u) + pair_ks;
    blk.qs       = data_a_packed16[ib_k].qs[ib32 * 4u + half_r];
    blk.signs_lo = data_a_packed16[ib_k].qs[ib32 * 4u + 2u];
    blk.signs_hi = data_a_packed16[ib_k].qs[ib32 * 4u + 3u];
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks0, uint loadr) {
    const uint pair_ks = loadr >> 1u;
    const uint half_r  = loadr & 1u;
    const uint ks = ks0 + pair_ks;
    const uint qs = uint(blk.qs);
    const uint signs = uint(blk.signs_lo) | (uint(blk.signs_hi) << 16u);
    const uint s7_0  = bitfieldExtract(signs, int((half_r * 2u     ) * 7u), 7);
    const uint s7_1  = bitfieldExtract(signs, int((half_r * 2u + 1u) * 7u), 7);
    const uint s8_0  = s7_0 | ((uint(bitCount(s7_0)) & 1u) << 7u);
    const uint s8_1  = s7_1 | ((uint(bitCount(s7_1)) & 1u) << 7u);
    const uvec2 g0   = iq2xxs_grid[ qs        & 0xFFu];
    const uvec2 g1   = iq2xxs_grid[(qs >> 8u) & 0xFFu];
    const uint m0    = (( s8_0        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1    = (((s8_0 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m2    = (( s8_1        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m3    = (((s8_1 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint base  = buf_ib * QPITCH + ks * (BK / 4u) + half_r * 4u;
    buf_a_qs[base + 0u] = (g0.x ^ (m0 * 0xFFu)) + m0;
    buf_a_qs[base + 1u] = (g0.y ^ (m1 * 0xFFu)) + m1;
    buf_a_qs[base + 2u] = (g1.x ^ (m2 * 0xFFu)) + m2;
    buf_a_qs[base + 3u] = (g1.y ^ (m3 * 0xFFu)) + m3;
}

struct block_a_scale {
    float16_t d;
    uint16_t hi_sign;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    const uint ib_k = ib / 8u;
    const uint ib32 = ib % 8u;
    sc.d       = data_a_packed16[ib_k].d;
    sc.hi_sign = data_a_packed16[ib_k].qs[ib32 * 4u + 3u];
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    a_scale_store(ks, row, float(sc.d) * (0.125f + 0.25f * float(uint(sc.hi_sign) >> 12u)));
}

#elif defined(DATA_A_IQ2_XS)

// ArifiLabs v1.2.5: IQ2_XS INT8-CM1 (4 KiB LDS iq2xs_grid[512] uvec2 + bitCount parity + 3-op SWAR signs, KSCALES=2, Q8_1 B)
#define A_IB_LO_MASK 7u
struct block_a_prefetch {
    uint16_t qs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 8u;
    const uint ib32 = ib % 8u;
    blk.qs = data_a_packed16[ib_k].qs[ib32 * 4u + loadr];
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    const uint qs = uint(blk.qs);
    const uint s7 = qs >> 9u;
    const uint s8 = s7 | ((uint(bitCount(s7)) & 1u) << 7u);
    const uvec2 g = iq2xs_grid[qs & 511u];
    const uint m0 = (( s8        & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1 = (((s8 >> 4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2u     ] = (g.x ^ (m0 * 0xFFu)) + m0;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2u + 1u] = (g.y ^ (m1 * 0xFFu)) + m1;
}

struct block_a_scale {
    float16_t d;
    uint16_t scales;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    const uint ib_k = ib / 8u;
    const uint ib32 = ib % 8u;
    sc.d      = data_a_packed16[ib_k].d;
    sc.scales = data_a_packed16[ib_k].scales[ib32 >> 1u];
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    const uint sc_byte = (uint(sc.scales) >> ((ib_lo & 1u) * 8u)) & 0xFFu;
    const float d = float(sc.d);
    a_scale_store(ks, row, d * (0.125f + 0.25f * float(sc_byte & 0xFu)), d * (0.125f + 0.25f * float(sc_byte >> 4u)));
}

#elif defined(DATA_A_IQ2_S)

// ArifiLabs v1.2.5: IQ2_S INT8-CM1 with A_PREFETCH_PAIR (3 loads vs 6, -50% global loads & pre_a VGPRs, KSCALES=2, Q8_1 B).
#define A_IB_LO_MASK 7u
#define A_PREFETCH_PAIR
struct block_a_prefetch {
    uint16_t qs;
    uint16_t signs;
    uint16_t qh;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib >> 3u;
    const uint ib32_pair = ib & 7u;
    const uint pair_ks = loadr >> 1u;
    const uint half_r  = loadr & 1u;
    const uint ib32 = ib32_pair + pair_ks;
    blk.qs    = data_a_packed16[ib_k].qs[ib32 * 2u + half_r];
    blk.signs = data_a_packed16[ib_k].qs[16u + ib32 * 2u + half_r];
    blk.qh    = data_a_packed16[ib_k].qh[ib32_pair >> 1u];
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks0, uint loadr) {
    const uint pair_ks = loadr >> 1u;
    const uint half_r  = loadr & 1u;
    const uint ks  = ks0 + pair_ks;
    const uint qs  = uint(blk.qs);
    const uint qh4 = (uint(blk.qh) >> (pair_ks * 8u + half_r * 4u)) & 0xFu;
    const uint s16 = uint(blk.signs);
    const uvec2 g0 = iq2s_grid[( qs        & 0xFFu) | ((qh4 &  3u) << 8u)];
    const uvec2 g1 = iq2s_grid[((qs >> 8u) & 0xFFu) | ((qh4 & 12u) << 6u)];
    const uint m0  = (( s16         & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m1  = (((s16 >>  4u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m2  = (((s16 >>  8u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint m3  = (((s16 >> 12u) & 0xFu) * 0x00204081u) & 0x01010101u;
    const uint base = buf_ib * QPITCH + ks * (BK / 4u) + half_r * 4u;
    buf_a_qs[base + 0u] = (g0.x ^ (m0 * 0xFFu)) + m0;
    buf_a_qs[base + 1u] = (g0.y ^ (m1 * 0xFFu)) + m1;
    buf_a_qs[base + 2u] = (g1.x ^ (m2 * 0xFFu)) + m2;
    buf_a_qs[base + 3u] = (g1.y ^ (m3 * 0xFFu)) + m3;
}

struct block_a_scale {
    float16_t d;
    uint16_t scales;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    const uint ib_k = ib / 8u;
    const uint ib32 = ib % 8u;
    sc.d      = data_a_packed16[ib_k].d;
    sc.scales = data_a_packed16[ib_k].scales[ib32 >> 1u];
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    const uint sc_byte = (uint(sc.scales) >> ((ib_lo & 1u) * 8u)) & 0xFFu;
    const float d = float(sc.d);
    a_scale_store(ks, row, d * (0.125f + 0.25f * float(sc_byte & 0xFu)), d * (0.125f + 0.25f * float(sc_byte >> 4u)));
}

#elif defined(DATA_A_MXFP4)

// 17-byte blocks: block_a_load packs u8 loads (a 32-bit word window was not a consistent win).
#define A_IB_LO_MASK 0u
struct block_a_prefetch {
    uint32_t qs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = pack32(u8vec4(data_a[ib].qs[loadr * 4],
                            data_a[ib].qs[loadr * 4 + 1],
                            data_a[ib].qs[loadr * 4 + 2],
                            data_a[ib].qs[loadr * 4 + 3]));
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr    ] = a_kvalues4(blk.qs & 0x0F0F0F0F);
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr + 4] = a_kvalues4((blk.qs >> 4) & 0x0F0F0F0F);
}

struct block_a_scale {
    uint8_t e;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    sc.e = data_a[ib].e;
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    a_scale_store(ks, row, e8m0_to_fp32(sc.e) * 0.5);
}

// LOAD_VEC_A=8 for k-quants and NVFP4: loadr has 4 positions, each writes 2 uint32

#elif defined(DATA_A_Q4_K)

#define A_IB_LO_MASK 7u
#define A_SCALE_K4
struct block_a_prefetch {
    uvec2 qs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 8;
    const uint qs_base = ((ib % 8) >> 1) * 8;
    blk.qs = uvec2(data_a_packed32[ib_k].qs[qs_base + loadr * 2],
                   data_a_packed32[ib_k].qs[qs_base + loadr * 2 + 1]);
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    // Store raw unsigned nibbles; no -8 recentering needed.
    const uvec2 v = (blk.qs >> ((ib_lo & 1u) * 4u)) & 0x0F0F0F0Fu;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2    ] = v.x;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2 + 1] = v.y;
}

#elif defined(DATA_A_Q5_K)

#define A_IB_LO_MASK 7u
#define A_SCALE_K4
struct block_a_prefetch {
    uvec2 qs;
    uvec2 qh;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 8;
    const uint qs_base = ((ib % 8) >> 1) * 8;
    blk.qs = uvec2(data_a_packed32[ib_k].qs[qs_base + loadr * 2],
                   data_a_packed32[ib_k].qs[qs_base + loadr * 2 + 1]);
    blk.qh = uvec2(data_a_packed32[ib_k].qh[loadr * 2], data_a_packed32[ib_k].qh[loadr * 2 + 1]);
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    // Store raw unsigned 5-bit values (qs nibble | qh bit); no -16 recentering needed.
    const uvec2 v = ((blk.qs >> ((ib_lo & 1u) * 4u)) & 0x0F0F0F0Fu) | (((blk.qh >> ib_lo) & 0x01010101u) << 4);
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2    ] = v.x;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2 + 1] = v.y;
}

#elif defined(DATA_A_Q6_K)

// 210-byte superblocks (QK_K=256 = 8*BK): share ql0/ql1/qh across all BK_STEP (2 or 4) blocks via
// pure 32-bit a_load_window8() prefetches (zero ALU stall before WMMA, 3.5x fewer load instructions).
#define A_IB_LO_MASK 7u
#define A_PREFETCH_STEP
struct block_a_prefetch {
    uvec3 ql0;
    uvec3 ql1;
    uvec3 qh;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib >> 3u;
    const uint g = (ib >> 2u) & 1u;
    const uint base_w = ib_k * 52u + (ib_k >> 1u) + loadr * 2u;
    blk.ql0 = a_load_window8(base_w + g * 16u);
    blk.ql1 = a_load_window8(base_w + g * 16u + 8u);
    blk.qh  = a_load_window8(base_w + 32u + g * 8u);
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib, uint buf_ib, uint loadr) {
    const uint ib_k_odd = (ib >> 3u) & 1u;
    const uint j0 = ib & 3u;
    const uvec2 ql0 = a_window8_uvec2(blk.ql0, ib_k_odd);
    const uvec2 ql1 = a_window8_uvec2(blk.ql1, ib_k_odd);
    const uvec2 qh  = a_window8_uvec2(blk.qh,  ib_k_odd);
    [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
        const uint j = j0 + ks;
        const uvec2 ql_raw = ((j & 1u) == 0u) ? ql0 : ql1;
        const uvec2 ql = (j >= 2u) ? ((ql_raw >> 4u) & 0x0F0F0F0Fu) : (ql_raw & 0x0F0F0F0Fu);
        const uint qh_shift = j * 2u;
        const uvec2 qs = ql | (((qh >> qh_shift) & 0x03030303u) << 4u);
        const uvec2 v  = ((qs | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2u     ] = v.x;
        buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2u + 1u] = v.y;
    }
}

struct block_a_scale {
    int16_t sc;
    float16_t d;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    sc.sc = data_a_packed16[ib / 8].scales[ib % 8];
    sc.d = data_a_packed16[ib / 8].d;
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    const i8vec2 s = unpack8(int32_t(sc.sc)).xy;
    const float d = float(sc.d);
    a_scale_store(ks, row, d * float(s.x), d * float(s.y));
}

#elif defined(DATA_A_Q3_K)

// 110-byte superblocks (QK_K=256 = 8*BK): share qs/hmask across all BK_STEP (2 or 4) blocks via
// pure 32-bit a_load_window8() prefetches (zero ALU stall before WMMA, 5.3x fewer load instructions).
#define A_IB_LO_MASK 7u
#define A_PREFETCH_STEP
struct block_a_prefetch {
    uvec3 qs;
    uvec3 hm;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib >> 3u;
    const uint g = (ib >> 2u) & 1u;
    const uint base_w = ib_k * 27u + (ib_k >> 1u) + loadr * 2u;
    blk.hm = a_load_window8(base_w);
    blk.qs = a_load_window8(base_w + 8u + g * 8u);
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib, uint buf_ib, uint loadr) {
    const uint ib_k_odd = (ib >> 3u) & 1u;
    const uint g = (ib >> 2u) & 1u;
    const uint j0 = ib & 3u;
    const uvec2 qs = a_window8_uvec2(blk.qs, ib_k_odd);
    const uvec2 hm = a_window8_uvec2(blk.hm, ib_k_odd);
    [[unroll]] for (uint ks = 0u; ks < BK_STEP; ++ks) {
        const uint j = j0 + ks;
        const uint qs_shift = j * 2u;
        const uint hm_bit = j + g * 4u;
        const uvec2 q = ((qs >> qs_shift) & 0x03030303u) | (((hm >> hm_bit) & 0x01010101u) << 2u);
        const uvec2 v = ((q | 0x80808080u) - 0x04040404u) ^ 0x80808080u;
        buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2u     ] = v.x;
        buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + loadr * 2u + 1u] = v.y;
    }
}

struct block_a_scale {
    uint16_t lo;
    uint16_t hi;
    float16_t d;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    const uint ib_k = ib / 8;
    const uint is = (ib % 8) * 2;
    sc.lo = data_a_packed16[ib_k].scales[(is % 8) / 2];
    sc.hi = data_a_packed16[ib_k].scales[(8 + (is % 4)) / 2];
    sc.d = data_a_packed16[ib_k].d;
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    const uint is = ib_lo * 2;
    const uint lo = (uint(sc.lo) >> (4 * (is / 8))) & 0x0F0Fu;
    const uint hi = (uint(sc.hi) >> (2 * (is / 4))) & 0x0303u;
    const i8vec2 s = unpack8(int32_t(lo | (hi << 4))).xy;
    const float d = float(sc.d);
    a_scale_store(ks, row, d * float(int(s.x) - 32), d * float(int(s.y) - 32));
}

#elif defined(DATA_A_NVFP4)

#define A_IB_LO_MASK 0u
struct block_a_prefetch {
    uint32_t qs;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 2;
    const uint ihalf = ib % 2;
    const uint sub = ihalf * 2 + (loadr >> 1);
    const uint byte_group = loadr & 1u;

    blk.qs = data_a_packed32[ib_k].qs[sub * 2 + byte_group];

    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint ib_lo, uint buf_ib, uint ks, uint loadr) {
    const uint sub_base = (loadr >> 1) * 4;
    const uint byte_group = loadr & 1u;
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + sub_base + byte_group    ] = a_kvalues4(blk.qs & 0x0F0F0F0F);
    buf_a_qs[buf_ib * QPITCH + ks * (BK / 4) + sub_base + byte_group + 2] = a_kvalues4((blk.qs >> 4) & 0x0F0F0F0F);
}

struct block_a_scale {
    uint8_t d0;
    uint8_t d1;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    const uint ib_k = ib / 2;
    const uint ihalf = ib % 2;
    sc.d0 = data_a[ib_k].d[ihalf * 2];
    sc.d1 = data_a[ib_k].d[ihalf * 2 + 1];
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    a_scale_store(ks, row, ue4m3_to_fp32(sc.d0) * 0.5, ue4m3_to_fp32(sc.d1) * 0.5);
}

#endif

// ===== Shared A scale layouts =====

#if defined(A_SCALE_F16_D)

struct block_a_scale {
    float16_t d;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    sc.d = data_a_packed16[ib].d;
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    a_scale_store(ks, row, float(sc.d));
}

#elif defined(A_SCALE_F16_DM)

struct block_a_scale {
    f16vec2 dm;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    sc.dm = data_a_packed32[ib].dm;
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    a_scale_store(ks, row, float(sc.dm.x), float(sc.dm.y));
}

#elif defined(A_SCALE_K4)

struct block_a_scale {
    f16vec2 dm;
    uvec3 scales;
};

block_a_scale block_a_scale_load(uint ib) {
    block_a_scale sc;
    const uint ib_k = ib / 8;
    sc.dm = data_a_packed32[ib_k].dm;
    sc.scales = uvec3(data_a_packed32[ib_k].scales[0],
                      data_a_packed32[ib_k].scales[1],
                      data_a_packed32[ib_k].scales[2]);
    return sc;
}

void block_a_scale_to_shmem(block_a_scale sc, uint ib_lo, uint ks, uint row) {
    const uint sub = ib_lo;
    const uint j = sub & 3u;
    const uint s_j  = (sc.scales.x >> (8 * j)) & 0xFFu;
    const uint s_j4 = (sc.scales.y >> (8 * j)) & 0xFFu;
    const uint s_j8 = (sc.scales.z >> (8 * j)) & 0xFFu;
    const uint sc_val = (sub < 4) ? (s_j  & 0x3Fu) : ((s_j8 & 0x0Fu) | ((s_j  >> 6) << 4));
    const uint mn_val = (sub < 4) ? (s_j4 & 0x3Fu) : ((s_j8 >> 4)    | ((s_j4 >> 6) << 4));
    const vec2 dm = vec2(sc.dm);
    a_scale_store(ks, row, dm.x * float(sc_val), -(dm.y * float(mn_val)));
}

#endif

#ifndef ARIFI_CM1_UP_PASS
// ===== B-side: load and store =====

struct block_b_prefetch {
    ivec4 qs;
    float16_t d;
#ifdef A_HAS_MIN
    float16_t s;
#endif
};

block_b_prefetch block_b_load(uint ib_outer, uint ib_inner, uint loadr) {
    block_b_prefetch blk;
    blk.qs = data_b[ib_outer].qs[ib_inner * 2 + loadr];
    blk.d = data_b[ib_outer].ds[ib_inner].x;
#ifdef A_HAS_MIN
    blk.s = data_b[ib_outer].ds[ib_inner].y;
#endif
    return blk;
}

void block_b_to_shmem(block_b_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    const ivec4 v = in_bounds ? blk.qs : ivec4(0);
    buf_b_qs[(buf_ib * QPITCH + ks * (BK / 4)) / 4 + loadr] = uvec4(v);
    if (loadr == 0) {
        buf_b_d[ks * BN + buf_ib] = in_bounds ? float(blk.d) : 0.0f;
#ifdef A_HAS_MIN
        buf_b_s[ks * BN + buf_ib] = in_bounds ? float(blk.s) : 0.0f;
#endif
    }
}

// ===== Framework macros =====

#ifdef MUL_MAT_ID
#define B_IB_CALC                                                                               \
            const u16vec2 row_idx = row_ids[buf_ib];                                            \
            const uint ib = pos_b_ib + row_idx.y * p.batch_stride_b / BK                        \
                          + (row_idx.x % p.ne11) * p.stride_b / BK;
#else
#define B_IB_CALC                                                                               \
            const uint ib = pos_b_ib + buf_ib * p.stride_b / BK;
#endif

#ifdef MUL_MAT_ID
#define B_ROW_VALID(buf_ib) ((buf_ib) < _ne1)
#else
#define B_ROW_VALID(buf_ib) ((buf_ib) < BN)
#endif

#ifdef A_PREFETCH_STEP
#define A_STORE_LOOP_EX(fn_a, arr_a, IB)                                                        \
    [[unroll]] for (uint li = 0; li < A_LOADS; li++) {                                          \
        const uint buf_ib = loadc_a + li * loadstride_a;                                        \
        if (buf_ib < BM) {                                                                      \
            fn_a(arr_a[li], pos_a_ib + buf_ib * p.stride_a / BK, buf_ib, loadr_a);              \
        }                                                                                       \
    }
#elif defined(A_PREFETCH_PAIR)
#define A_STORE_LOOP_EX(fn_a, arr_a, IB)                                                        \
    [[unroll]] for (uint li = 0; li < A_LOADS; li++) {                                          \
        const uint buf_ib = loadc_a + li * loadstride_a;                                        \
        if (buf_ib < BM) {                                                                      \
            [[unroll]] for (uint kp = 0; kp < BK_STEP / 2u; kp++) {                             \
                fn_a(arr_a[li * (BK_STEP / 2u) + kp], 0u, buf_ib, kp * 2u, loadr_a);            \
            }                                                                                   \
        }                                                                                       \
    }
#else
#define A_STORE_LOOP_EX(fn_a, arr_a, IB)                                                        \
    [[unroll]] for (uint li = 0; li < A_LOADS; li++) {                                          \
        const uint buf_ib = loadc_a + li * loadstride_a;                                        \
        if (buf_ib < BM) {                                                                      \
            [[unroll]] for (uint ks = 0; ks < BK_STEP; ks++) {                                  \
                fn_a(arr_a[li * BK_STEP + ks], (IB) & A_IB_LO_MASK, buf_ib, ks, loadr_a);       \
            }                                                                                   \
        }                                                                                       \
    }
#endif

#define A_STORE_LOOP(IB) A_STORE_LOOP_EX(block_a_to_shmem, pre_a, IB)

// If the row stride keeps ib_lo and the k step starts at a multiple of BK_STEP, every row has the same ib_lo
// for block ks, and its bits below BK_STEP are ks: the decode then sees them as compile-time constants.
// Only the 32-bit word windows (A_IB_LO_MASK 1) gain from that; for the K-quants the second store loop does not pay off.
#define A_IB_LO_FIXED (A_IB_LO_MASK & (BK_STEP - 1u))
#define A_IB_LO_UNIFORM (A_IB_LO_MASK == 1u && (p.stride_a / BK) % 2u == 0u && (pos_a_ib & A_IB_LO_FIXED) == 0u)

// A scales are loaded with one (row, ks) block per thread instead of one per loadr group.
// A k step past end_k re-reads an in-bounds block; its scale is zeroed in STORE_BLOCK_TO_LDS.
#ifdef A_PREFETCH_STEP
#define PREFETCH_A_EX(blk, fn_sc, arr_sc, fn_a, arr_a)                                          \
    [[unroll]] for (uint li = 0; li < A_SCALE_LOADS; li++) {                                    \
        const uint s_idx = gl_LocalInvocationID.x + li * BLOCK_SIZE;                            \
        if (s_idx < BM * BK_STEP) {                                                             \
            const uint ks = s_idx % BK_STEP;                                                    \
            const uint ks_ld = ((blk) + ks * BK < end_k) ? ks : 0u;                             \
            arr_sc[li] = fn_sc(pos_a_ib + (s_idx / BK_STEP) * p.stride_a / BK + ks_ld);         \
        }                                                                                       \
    }                                                                                           \
    [[unroll]] for (uint li = 0; li < A_LOADS; li++) {                                          \
        const uint buf_ib = loadc_a + li * loadstride_a;                                        \
        if (buf_ib < BM) {                                                                      \
            const uint ib = pos_a_ib + buf_ib * p.stride_a / BK;                                \
            arr_a[li] = fn_a(ib, loadr_a);                                                      \
        }                                                                                       \
    }
#elif defined(A_PREFETCH_PAIR)
#define PREFETCH_A_EX(blk, fn_sc, arr_sc, fn_a, arr_a)                                          \
    [[unroll]] for (uint li = 0; li < A_SCALE_LOADS; li++) {                                    \
        const uint s_idx = gl_LocalInvocationID.x + li * BLOCK_SIZE;                            \
        if (s_idx < BM * BK_STEP) {                                                             \
            const uint ks = s_idx % BK_STEP;                                                    \
            const uint ks_ld = ((blk) + ks * BK < end_k) ? ks : 0u;                             \
            arr_sc[li] = fn_sc(pos_a_ib + (s_idx / BK_STEP) * p.stride_a / BK + ks_ld);         \
        }                                                                                       \
    }                                                                                           \
    [[unroll]] for (uint li = 0; li < A_LOADS; li++) {                                          \
        const uint buf_ib = loadc_a + li * loadstride_a;                                        \
        if (buf_ib < BM) {                                                                      \
            const uint ib = pos_a_ib + buf_ib * p.stride_a / BK;                                \
            [[unroll]] for (uint kp = 0; kp < BK_STEP / 2u; kp++) {                             \
                const uint ib_p = ((blk) + (kp * 2u) * BK < end_k) ? (ib + kp * 2u) : ib;       \
                arr_a[li * (BK_STEP / 2u) + kp] = fn_a(ib_p, loadr_a);                          \
            }                                                                                   \
        }                                                                                       \
    }
#else
#define PREFETCH_A_EX(blk, fn_sc, arr_sc, fn_a, arr_a)                                          \
    [[unroll]] for (uint li = 0; li < A_SCALE_LOADS; li++) {                                    \
        const uint s_idx = gl_LocalInvocationID.x + li * BLOCK_SIZE;                            \
        if (s_idx < BM * BK_STEP) {                                                             \
            const uint ks = s_idx % BK_STEP;                                                    \
            const uint ks_ld = ((blk) + ks * BK < end_k) ? ks : 0u;                             \
            arr_sc[li] = fn_sc(pos_a_ib + (s_idx / BK_STEP) * p.stride_a / BK + ks_ld);         \
        }                                                                                       \
    }                                                                                           \
    [[unroll]] for (uint li = 0; li < A_LOADS; li++) {                                          \
        const uint buf_ib = loadc_a + li * loadstride_a;                                        \
        if (buf_ib < BM) {                                                                      \
            const uint ib = pos_a_ib + buf_ib * p.stride_a / BK;                                \
            [[unroll]] for (uint ks = 0; ks < BK_STEP; ks++) {                                  \
                const uint ib_k = ((blk) + ks * BK < end_k) ? (ib + ks) : ib;                   \
                arr_a[li * BK_STEP + ks] = fn_a(ib_k, loadr_a);                                 \
            }                                                                                   \
        }                                                                                       \
    }
#endif

#define PREFETCH_B_ONLY(blk)                                                                    \
    [[unroll]] for (uint li = 0; li < B_LOADS; li++) {                                          \
        const uint buf_ib = loadc_b + li * loadstride_b;                                        \
        if (B_ROW_VALID(buf_ib)) {                                                              \
            B_IB_CALC                                                                           \
            [[unroll]] for (uint ks = 0; ks < BK_STEP; ks++) {                                  \
                const uint ib_k = ((blk) + ks * BK < end_k) ? (ib + ks) : ib;                   \
                pre_b[li * BK_STEP + ks] = block_b_load(ib_k / 4, ib_k % 4, loadr_b);          \
            }                                                                                   \
        }                                                                                       \
    }

#define PREFETCH_BLOCK(blk)                                                                     \
    PREFETCH_A_EX(blk, block_a_scale_load, pre_sc, block_a_load, pre_a)                         \
    PREFETCH_B_ONLY(blk)

#define STORE_A_TO_LDS_EX(blk, fn_sc, fn_zero, arr_sc, fn_a, arr_a)                             \
    [[unroll]] for (uint li = 0; li < A_SCALE_LOADS; li++) {                                    \
        const uint s_idx = gl_LocalInvocationID.x + li * BLOCK_SIZE;                            \
        if (s_idx < BM * BK_STEP) {                                                             \
            const uint ks = s_idx % BK_STEP;                                                    \
            if ((blk) + ks * BK < end_k) {                                                      \
                const uint ib = pos_a_ib + (s_idx / BK_STEP) * p.stride_a / BK + ks;            \
                fn_sc(arr_sc[li], ib & A_IB_LO_MASK, ks, s_idx / BK_STEP);                      \
            } else {                                                                            \
                fn_zero(ks, s_idx / BK_STEP);                                                   \
            }                                                                                   \
        }                                                                                       \
    }                                                                                           \
    if (A_IB_LO_UNIFORM) {                                                                      \
        A_STORE_LOOP_EX(fn_a, arr_a, (pos_a_ib & ~A_IB_LO_FIXED) + ks)                          \
    } else {                                                                                    \
        A_STORE_LOOP_EX(fn_a, arr_a, pos_a_ib + buf_ib * p.stride_a / BK + ks)                  \
    }

#define STORE_B_TO_LDS_ONLY(blk)                                                                \
    [[unroll]] for (uint li = 0; li < B_LOADS; li++) {                                          \
        const uint buf_ib = loadc_b + li * loadstride_b;                                        \
        if (buf_ib < BN) {                                                                      \
            const bool row_valid = B_ROW_VALID(buf_ib);                                         \
            [[unroll]] for (uint ks = 0; ks < BK_STEP; ks++) {                                  \
                const bool in_bounds = row_valid && ((blk) + ks * BK < end_k);                  \
                block_b_to_shmem(pre_b[li * BK_STEP + ks], buf_ib, ks, loadr_b, in_bounds);     \
            }                                                                                   \
        }                                                                                       \
    }

#define STORE_BLOCK_TO_LDS(blk)                                                                 \
    STORE_A_TO_LDS_EX(blk, block_a_scale_to_shmem, a_scale_zero, pre_sc, block_a_to_shmem, pre_a) \
    STORE_B_TO_LDS_ONLY(blk)
#endif // !ARIFI_CM1_UP_PASS
