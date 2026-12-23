// Clean-room MITNC-1.0 EXL3 (GGML_TYPE_EXL3 = 203) common GLSL helpers.
// Expects binding 0: readonly buffer A { uint data_src0[]; };

#ifndef EXL3_RD
#define EXL3_RD(idx) data_src0[(idx)]
#endif

#ifndef EXL3_FN
#define EXL3_FN(name) name
#endif

#ifndef EXL3_COMMON_SHARED_DEFINED
#define EXL3_COMMON_SHARED_DEFINED

const uint EXL3_CB_3INST      = 0u;
const uint EXL3_CB_MCG        = 1u;
const uint EXL3_CB_MUL1       = 2u;
const uint EXL3_CB_MUL24_INT8 = 3u;

const uint EXL3_FLAG_HAS_SUH         = (1u << 0);
const uint EXL3_FLAG_HAS_SVH         = (1u << 1);
const uint EXL3_FLAG_TILE_WMMA       = (1u << 2);
const uint EXL3_FLAG_PER_EXPERT_META = (1u << 3);
const uint EXL3_FLAG_NO_HAD_IN       = (1u << 4);
const uint EXL3_FLAG_NO_HAD_OUT      = (1u << 5);

const float EXL3_HAD_SCALE      = 0.08838834764831844; // 1 / sqrt(128)
const float EXL3_INT8_GRID_STEP = 4.0 * 887.0 / 131072.0;

struct exl3_hdr_t {
    uint rows;
    uint cols;
    uint padded_rows;
    uint padded_cols;
    uint n_experts;
    uint codebook;
    uint rate_x2;
    uint flags;
    uint trellis_u32; // byte offset >> 2
    uint suh_u32;
    uint svh_u32;
    uint meta_u32;
};

#endif

exl3_hdr_t EXL3_FN(exl3_parse_hdr)() {
    exl3_hdr_t h;
    h.rows        = EXL3_RD(2u);
    h.cols        = EXL3_RD(3u);
    h.padded_rows = EXL3_RD(4u);
    h.padded_cols = EXL3_RD(5u);
    h.n_experts   = EXL3_RD(6u);
    h.codebook    = EXL3_RD(7u);
    h.rate_x2     = EXL3_RD(8u);
    h.flags       = EXL3_RD(9u);
    // Offsets are 16-byte aligned; convert 64-bit byte offset to 32-bit uint32 word offset (supports up to 16 GiB/tensor)
    h.trellis_u32 = (EXL3_RD(10u) >> 2) | (EXL3_RD(11u) << 30);
    h.suh_u32     = (EXL3_RD(12u) >> 2) | (EXL3_RD(13u) << 30);
    h.svh_u32     = (EXL3_RD(14u) >> 2) | (EXL3_RD(15u) << 30);
    h.meta_u32    = (EXL3_RD(16u) >> 2) | (EXL3_RD(17u) << 30);
    return h;
}

void EXL3_FN(exl3_get_expert)(in exl3_hdr_t h, uint eid, out uint exp_tr_u32, out uint rate_x2) {
    if ((h.flags & EXL3_FLAG_PER_EXPERT_META) != 0u) {
        uint m = h.meta_u32 + eid * 4u;
        exp_tr_u32 = h.trellis_u32 + EXL3_RD(m + 0u);
        rate_x2    = EXL3_RD(m + 2u);
    } else {
        uint nt = h.padded_rows >> 4;
        uint kt = h.padded_cols >> 4;
        rate_x2    = h.rate_x2;
        exp_tr_u32 = h.trellis_u32 + eid * (nt * kt * (4u * rate_x2));
    }
}

float EXL3_FN(exl3_load_fp16)(uint u32_base, uint idx) {
    uint w = EXL3_RD(u32_base + (idx >> 1));
    vec2 v = unpackHalf2x16(w);
    return ((idx & 1u) == 0u) ? v.x : v.y;
}

#ifndef EXL3_COMMON_ALU_DEFINED
#define EXL3_COMMON_ALU_DEFINED
// Precomputed 4-state burst descriptor for ANY rate_x2 <= 8 (2.0..4.0 bpw):
// Total span of 4 consecutive 16-bit states is <= 16 + 12 = 28 <= 32 bits,
// so ALL 4 states ALWAYS extract from ONE 32-bit aligned window of 2 adjacent words!
struct exl3_burst4_t {
    uint wi0;
    uint wi1;
    uint off0;
    uint sh1;
    uint sh2;
    uint sh3;
};

exl3_burst4_t exl3_make_burst4(uint t0, uint rate_x2, uint nbits, uint nwords) {
    exl3_burst4_t b;
    uint e0 = ((t0 + 1u) * rate_x2) >> 1;
    uint p0 = e0 + nbits - 16u;
    if (p0 >= nbits) p0 -= nbits;
    b.wi0  = p0 >> 5;
    b.wi1  = (b.wi0 + 1u == nwords) ? 0u : (b.wi0 + 1u);
    b.off0 = p0 & 31u;
    b.sh1  = 16u - ((((t0 + 2u) * rate_x2) >> 1) - e0);
    b.sh2  = 16u - ((((t0 + 3u) * rate_x2) >> 1) - e0);
    b.sh3  = 16u - ((((t0 + 4u) * rate_x2) >> 1) - e0);
    return b;
}

uint exl3_fshift(uint w0, uint w1, uint off) {
    return (off == 0u) ? w0 : ((w0 << off) | (w1 >> (32u - off)));
}

void exl3_unpack4_pair(uint w0, uint w1, exl3_burst4_t b, out uint s0, out uint s1, out uint s2, out uint s3) {
    uint u = exl3_fshift(w0, w1, b.off0);
    s0 = (u >> 16u) & 0xFFFFu;
    s1 = (u >> b.sh1) & 0xFFFFu;
    s2 = (u >> b.sh2) & 0xFFFFu;
    s3 = (u >> b.sh3) & 0xFFFFu;
}

// Precomputed 2-state burst descriptor for ANY rate_x2 <= 16 (up to 8.0 bpw):
// Total span of 2 consecutive 16-bit states is <= 16 + 8 = 24 <= 32 bits!
struct exl3_burst2_t {
    uint wi0;
    uint wi1;
    uint off0;
    uint sh1;
};

exl3_burst2_t exl3_make_burst2(uint t0, uint rate_x2, uint nbits, uint nwords) {
    exl3_burst2_t b;
    uint e0 = ((t0 + 1u) * rate_x2) >> 1;
    uint p0 = e0 + nbits - 16u;
    if (p0 >= nbits) p0 -= nbits;
    b.wi0  = p0 >> 5;
    b.wi1  = (b.wi0 + 1u == nwords) ? 0u : (b.wi0 + 1u);
    b.off0 = p0 & 31u;
    b.sh1  = 16u - ((((t0 + 2u) * rate_x2) >> 1) - e0);
    return b;
}

void exl3_unpack2_pair(uint w0, uint w1, exl3_burst2_t b, out uint s0, out uint s1) {
    uint u = exl3_fshift(w0, w1, b.off0);
    s0 = (u >> 16u) & 0xFFFFu;
    s1 = (u >> b.sh1) & 0xFFFFu;
}

// Direct-L1D circular word index helper (branchless modulo for small positive delta < nwords).
uint exl3_wadd(uint wi, uint d, uint nwords) {
    uint w = wi + d;
    return (w >= nwords) ? (w - nwords) : w;
}
#endif

// Direct-L1D 8-state span extractors for TILE_WMMA across ALL active rates {4,5,6,7,8,10,12,16}:
// ZERO ds_bpermute, ZERO LDS, ZERO barriers!
void EXL3_FN(exl3_wmma8_r4)(uint tb, uint wi0, uint off,
                   out uint s0, out uint s1, out uint s2, out uint s3,
                   out uint s4, out uint s5, out uint s6, out uint s7) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + ((wi0 + 1u) & 15u));
    uint hi = exl3_fshift(u0, u1, off);
    s0 = (hi >> 16u) & 0xFFFFu;
    s1 = (hi >> 14u) & 0xFFFFu;
    s2 = (hi >> 12u) & 0xFFFFu;
    s3 = (hi >> 10u) & 0xFFFFu;
    s4 = (hi >>  8u) & 0xFFFFu;
    s5 = (hi >>  6u) & 0xFFFFu;
    s6 = (hi >>  4u) & 0xFFFFu;
    s7 = (hi >>  2u) & 0xFFFFu;
}

void EXL3_FN(exl3_wmma8_r5)(uint tb, uint wi0, uint off,
                   out uint s0, out uint s1, out uint s2, out uint s3,
                   out uint s4, out uint s5, out uint s6, out uint s7) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 20u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 20u));
    uint hi = exl3_fshift(u0, u1, off);
    uint lo = exl3_fshift(u1, u2, off);
    s0 = (hi >> 16u) & 0xFFFFu;
    s1 = (hi >> 13u) & 0xFFFFu;
    s2 = (hi >> 11u) & 0xFFFFu;
    s3 = (hi >>  8u) & 0xFFFFu;
    s4 = (hi >>  6u) & 0xFFFFu;
    s5 = (hi >>  3u) & 0xFFFFu;
    s6 = (hi >>  1u) & 0xFFFFu;
    s7 = ((hi << 2u) | (lo >> 30u)) & 0xFFFFu;
}

void EXL3_FN(exl3_wmma8_r6)(uint tb, uint wi0, uint off,
                   out uint s0, out uint s1, out uint s2, out uint s3,
                   out uint s4, out uint s5, out uint s6, out uint s7) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 24u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 24u));
    uint hi = exl3_fshift(u0, u1, off);
    uint lo = exl3_fshift(u1, u2, off);
    s0 = (hi >> 16u) & 0xFFFFu;
    s1 = (hi >> 13u) & 0xFFFFu;
    s2 = (hi >> 10u) & 0xFFFFu;
    s3 = (hi >>  7u) & 0xFFFFu;
    s4 = (hi >>  4u) & 0xFFFFu;
    s5 = (hi >>  1u) & 0xFFFFu;
    s6 = ((hi << 2u) | (lo >> 30u)) & 0xFFFFu;
    s7 = ((hi << 5u) | (lo >> 27u)) & 0xFFFFu;
}

void EXL3_FN(exl3_wmma8_r7)(uint tb, uint wi0, uint off,
                   out uint s0, out uint s1, out uint s2, out uint s3,
                   out uint s4, out uint s5, out uint s6, out uint s7) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 28u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 28u));
    uint hi = exl3_fshift(u0, u1, off);
    uint lo = exl3_fshift(u1, u2, off);
    s0 = (hi >> 16u) & 0xFFFFu;
    s1 = (hi >> 12u) & 0xFFFFu;
    s2 = (hi >>  9u) & 0xFFFFu;
    s3 = (hi >>  5u) & 0xFFFFu;
    s4 = (hi >>  2u) & 0xFFFFu;
    s5 = ((hi << 2u) | (lo >> 30u)) & 0xFFFFu;
    s6 = ((hi << 5u) | (lo >> 27u)) & 0xFFFFu;
    s7 = ((hi << 9u) | (lo >> 23u)) & 0xFFFFu;
}

void EXL3_FN(exl3_wmma8_r8)(uint tb, uint wi0, uint off,
                   out uint s0, out uint s1, out uint s2, out uint s3,
                   out uint s4, out uint s5, out uint s6, out uint s7) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + ((wi0 + 1u) & 31u));
    uint u2 = EXL3_RD(tb + ((wi0 + 2u) & 31u));
    uint hi = exl3_fshift(u0, u1, off);
    uint lo = exl3_fshift(u1, u2, off);
    s0 = (hi >> 16u) & 0xFFFFu;
    s1 = (hi >> 12u) & 0xFFFFu;
    s2 = (hi >>  8u) & 0xFFFFu;
    s3 = (hi >>  4u) & 0xFFFFu;
    s4 = hi & 0xFFFFu;
    s5 = ((hi <<  4u) | (lo >> 28u)) & 0xFFFFu;
    s6 = ((hi <<  8u) | (lo >> 24u)) & 0xFFFFu;
    s7 = ((hi << 12u) | (lo >> 20u)) & 0xFFFFu;
}

void EXL3_FN(exl3_wmma8_r10)(uint tb, uint wi0, uint off,
                    out uint s0, out uint s1, out uint s2, out uint s3,
                    out uint s4, out uint s5, out uint s6, out uint s7) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 40u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 40u));
    uint hi = exl3_fshift(u0, u1, off);
    uint lo = exl3_fshift(u1, u2, off);
    s0 = (hi >> 16u) & 0xFFFFu;
    s1 = (hi >> 11u) & 0xFFFFu;
    s2 = (hi >>  6u) & 0xFFFFu;
    s3 = (hi >>  1u) & 0xFFFFu;
    s4 = ((hi <<  4u) | (lo >> 28u)) & 0xFFFFu;
    s5 = ((hi <<  9u) | (lo >> 23u)) & 0xFFFFu;
    s6 = ((hi << 14u) | (lo >> 18u)) & 0xFFFFu;
    s7 = (lo >> 13u) & 0xFFFFu;
}

void EXL3_FN(exl3_wmma8_r12)(uint tb, uint wi0, uint off,
                    out uint s0, out uint s1, out uint s2, out uint s3,
                    out uint s4, out uint s5, out uint s6, out uint s7) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 48u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 48u));
    uint hi = exl3_fshift(u0, u1, off);
    uint lo = exl3_fshift(u1, u2, off);
    s0 = (hi >> 16u) & 0xFFFFu;
    s1 = (hi >> 10u) & 0xFFFFu;
    s2 = (hi >>  4u) & 0xFFFFu;
    s3 = ((hi <<  2u) | (lo >> 30u)) & 0xFFFFu;
    s4 = ((hi <<  8u) | (lo >> 24u)) & 0xFFFFu;
    s5 = ((hi << 14u) | (lo >> 18u)) & 0xFFFFu;
    s6 = (lo >> 12u) & 0xFFFFu;
    s7 = (lo >>  6u) & 0xFFFFu;
}

void EXL3_FN(exl3_wmma8_r16)(uint tb, uint wi0,
                    out uint s0, out uint s1, out uint s2, out uint s3,
                    out uint s4, out uint s5, out uint s6, out uint s7) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + ((wi0 + 1u) & 63u));
    uint u2 = EXL3_RD(tb + ((wi0 + 2u) & 63u));
    uint u3 = EXL3_RD(tb + ((wi0 + 3u) & 63u));
    uint f0 = (u0 << 24u) | (u1 >> 8u);
    uint f1 = (u1 << 24u) | (u2 >> 8u);
    uint f2 = (u2 << 24u) | (u3 >> 8u);
    s0 = (f0 >> 16u) & 0xFFFFu;
    s1 = (f0 >>  8u) & 0xFFFFu;
    s2 = f0 & 0xFFFFu;
    s3 = ((f0 << 8u) | (f1 >> 24u)) & 0xFFFFu;
    s4 = (f1 >> 16u) & 0xFFFFu;
    s5 = (f1 >>  8u) & 0xFFFFu;
    s6 = f1 & 0xFFFFu;
    s7 = ((f1 << 8u) | (f2 >> 24u)) & 0xFFFFu;
}

// Direct-L1D 16-state span extractors for TILE_TC across ALL active rates {4,5,6,7,8,10,12,16}:
// ZERO ds_bpermute, ZERO LDS, ZERO barriers!
void EXL3_FN(exl3_tc16_r4)(uint tb, uint wi0, uint off,
                  out uint a0, out uint a1, out uint a2, out uint a3,
                  out uint c0, out uint c1, out uint c2, out uint c3,
                  out uint d0, out uint d1, out uint d2, out uint d3,
                  out uint e0, out uint e1, out uint e2, out uint e3) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + ((wi0 + 1u) & 15u));
    uint u2 = EXL3_RD(tb + ((wi0 + 2u) & 15u));
    uint u3 = EXL3_RD(tb + ((wi0 + 3u) & 15u));
    uint f0 = exl3_fshift(u0, u1, off);
    uint f1 = exl3_fshift(u1, u2, off);
    uint f2 = exl3_fshift(u2, u3, off);
    uint fc = (f0 << 16u) | (f1 >> 16u);
    uint fe = (f1 << 16u) | (f2 >> 16u);
    a0 = (f0 >> 16u) & 0xFFFFu; a1 = (f0 >> 14u) & 0xFFFFu; a2 = (f0 >> 12u) & 0xFFFFu; a3 = (f0 >> 10u) & 0xFFFFu;
    c0 = (fc >> 16u) & 0xFFFFu; c1 = (fc >> 14u) & 0xFFFFu; c2 = (fc >> 12u) & 0xFFFFu; c3 = (fc >> 10u) & 0xFFFFu;
    d0 = (f1 >> 16u) & 0xFFFFu; d1 = (f1 >> 14u) & 0xFFFFu; d2 = (f1 >> 12u) & 0xFFFFu; d3 = (f1 >> 10u) & 0xFFFFu;
    e0 = (fe >> 16u) & 0xFFFFu; e1 = (fe >> 14u) & 0xFFFFu; e2 = (fe >> 12u) & 0xFFFFu; e3 = (fe >> 10u) & 0xFFFFu;
}

void EXL3_FN(exl3_tc16_r5)(uint tb, uint wi0, uint off,
                  out uint a0, out uint a1, out uint a2, out uint a3,
                  out uint c0, out uint c1, out uint c2, out uint c3,
                  out uint d0, out uint d1, out uint d2, out uint d3,
                  out uint e0, out uint e1, out uint e2, out uint e3) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 20u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 20u));
    uint u3 = EXL3_RD(tb + exl3_wadd(wi0, 3u, 20u));
    uint f0 = exl3_fshift(u0, u1, off);
    uint f1 = exl3_fshift(u1, u2, off);
    uint f2 = exl3_fshift(u2, u3, off);
    uint fc = (f0 << 20u) | (f1 >> 12u);
    uint fd = (f1 <<  8u) | (f2 >> 24u);
    uint fe = (f1 << 28u) | (f2 >>  4u);
    a0 = (f0 >> 16u) & 0xFFFFu; a1 = (f0 >> 13u) & 0xFFFFu; a2 = (f0 >> 11u) & 0xFFFFu; a3 = (f0 >> 8u) & 0xFFFFu;
    c0 = (fc >> 16u) & 0xFFFFu; c1 = (fc >> 13u) & 0xFFFFu; c2 = (fc >> 11u) & 0xFFFFu; c3 = (fc >> 8u) & 0xFFFFu;
    d0 = (fd >> 16u) & 0xFFFFu; d1 = (fd >> 13u) & 0xFFFFu; d2 = (fd >> 11u) & 0xFFFFu; d3 = (fd >> 8u) & 0xFFFFu;
    e0 = (fe >> 16u) & 0xFFFFu; e1 = (fe >> 13u) & 0xFFFFu; e2 = (fe >> 11u) & 0xFFFFu; e3 = (fe >> 8u) & 0xFFFFu;
}

void EXL3_FN(exl3_tc16_r6)(uint tb, uint wi0, uint off,
                  out uint a0, out uint a1, out uint a2, out uint a3,
                  out uint c0, out uint c1, out uint c2, out uint c3,
                  out uint d0, out uint d1, out uint d2, out uint d3,
                  out uint e0, out uint e1, out uint e2, out uint e3) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 24u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 24u));
    uint u3 = EXL3_RD(tb + exl3_wadd(wi0, 3u, 24u));
    uint f0 = exl3_fshift(u0, u1, off);
    uint f1 = exl3_fshift(u1, u2, off);
    uint f2 = exl3_fshift(u2, u3, off);
    uint f3 = u3 << off;
    uint fc = (f0 << 24u) | (f1 >>  8u);
    uint fd = (f1 << 16u) | (f2 >> 16u);
    uint fe = (f2 <<  8u) | (f3 >> 24u);
    a0 = (f0 >> 16u) & 0xFFFFu; a1 = (f0 >> 13u) & 0xFFFFu; a2 = (f0 >> 10u) & 0xFFFFu; a3 = (f0 >> 7u) & 0xFFFFu;
    c0 = (fc >> 16u) & 0xFFFFu; c1 = (fc >> 13u) & 0xFFFFu; c2 = (fc >> 10u) & 0xFFFFu; c3 = (fc >> 7u) & 0xFFFFu;
    d0 = (fd >> 16u) & 0xFFFFu; d1 = (fd >> 13u) & 0xFFFFu; d2 = (fd >> 10u) & 0xFFFFu; d3 = (fd >> 7u) & 0xFFFFu;
    e0 = (fe >> 16u) & 0xFFFFu; e1 = (fe >> 13u) & 0xFFFFu; e2 = (fe >> 10u) & 0xFFFFu; e3 = (fe >> 7u) & 0xFFFFu;
}

void EXL3_FN(exl3_tc16_r7)(uint tb, uint wi0, uint off,
                  out uint a0, out uint a1, out uint a2, out uint a3,
                  out uint c0, out uint c1, out uint c2, out uint c3,
                  out uint d0, out uint d1, out uint d2, out uint d3,
                  out uint e0, out uint e1, out uint e2, out uint e3) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 28u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 28u));
    uint u3 = EXL3_RD(tb + exl3_wadd(wi0, 3u, 28u));
    uint u4 = EXL3_RD(tb + exl3_wadd(wi0, 4u, 28u));
    uint f0 = exl3_fshift(u0, u1, off);
    uint f1 = exl3_fshift(u1, u2, off);
    uint f2 = exl3_fshift(u2, u3, off);
    uint f3 = exl3_fshift(u3, u4, off);
    uint fc = (f0 << 28u) | (f1 >>  4u);
    uint fd = (f1 << 24u) | (f2 >>  8u);
    uint fe = (f2 << 20u) | (f3 >> 12u);
    a0 = (f0 >> 16u) & 0xFFFFu; a1 = (f0 >> 12u) & 0xFFFFu; a2 = (f0 >> 9u) & 0xFFFFu; a3 = (f0 >> 5u) & 0xFFFFu;
    c0 = (fc >> 16u) & 0xFFFFu; c1 = (fc >> 12u) & 0xFFFFu; c2 = (fc >> 9u) & 0xFFFFu; c3 = (fc >> 5u) & 0xFFFFu;
    d0 = (fd >> 16u) & 0xFFFFu; d1 = (fd >> 12u) & 0xFFFFu; d2 = (fd >> 9u) & 0xFFFFu; d3 = (fd >> 5u) & 0xFFFFu;
    e0 = (fe >> 16u) & 0xFFFFu; e1 = (fe >> 12u) & 0xFFFFu; e2 = (fe >> 9u) & 0xFFFFu; e3 = (fe >> 5u) & 0xFFFFu;
}

void EXL3_FN(exl3_tc16_r8)(uint tb, uint wi0, uint off,
                  out uint a0, out uint a1, out uint a2, out uint a3,
                  out uint c0, out uint c1, out uint c2, out uint c3,
                  out uint d0, out uint d1, out uint d2, out uint d3,
                  out uint e0, out uint e1, out uint e2, out uint e3) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + ((wi0 + 1u) & 31u));
    uint u2 = EXL3_RD(tb + ((wi0 + 2u) & 31u));
    uint u3 = EXL3_RD(tb + ((wi0 + 3u) & 31u));
    uint u4 = EXL3_RD(tb + ((wi0 + 4u) & 31u));
    uint f0 = exl3_fshift(u0, u1, off);
    uint f1 = exl3_fshift(u1, u2, off);
    uint f2 = exl3_fshift(u2, u3, off);
    uint f3 = exl3_fshift(u3, u4, off);
    a0 = (f0 >> 16u) & 0xFFFFu; a1 = (f0 >> 12u) & 0xFFFFu; a2 = (f0 >> 8u) & 0xFFFFu; a3 = (f0 >> 4u) & 0xFFFFu;
    c0 = (f1 >> 16u) & 0xFFFFu; c1 = (f1 >> 12u) & 0xFFFFu; c2 = (f1 >> 8u) & 0xFFFFu; c3 = (f1 >> 4u) & 0xFFFFu;
    d0 = (f2 >> 16u) & 0xFFFFu; d1 = (f2 >> 12u) & 0xFFFFu; d2 = (f2 >> 8u) & 0xFFFFu; d3 = (f2 >> 4u) & 0xFFFFu;
    e0 = (f3 >> 16u) & 0xFFFFu; e1 = (f3 >> 12u) & 0xFFFFu; e2 = (f3 >> 8u) & 0xFFFFu; e3 = (f3 >> 4u) & 0xFFFFu;
}

void EXL3_FN(exl3_tc16_r10)(uint tb, uint wi0, uint off,
                   out uint a0, out uint a1, out uint a2, out uint a3,
                   out uint c0, out uint c1, out uint c2, out uint c3,
                   out uint d0, out uint d1, out uint d2, out uint d3,
                   out uint e0, out uint e1, out uint e2, out uint e3) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 40u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 40u));
    uint u3 = EXL3_RD(tb + exl3_wadd(wi0, 3u, 40u));
    uint u4 = EXL3_RD(tb + exl3_wadd(wi0, 4u, 40u));
    uint u5 = EXL3_RD(tb + exl3_wadd(wi0, 5u, 40u));
    uint f0 = exl3_fshift(u0, u1, off);
    uint f1 = exl3_fshift(u1, u2, off);
    uint f2 = exl3_fshift(u2, u3, off);
    uint f3 = exl3_fshift(u3, u4, off);
    uint f4 = exl3_fshift(u4, u5, off);
    uint fc = (f1 <<  8u) | (f2 >> 24u);
    uint fd = (f2 << 16u) | (f3 >> 16u);
    uint fe = (f3 << 24u) | (f4 >>  8u);
    a0 = (f0 >> 16u) & 0xFFFFu; a1 = (f0 >> 11u) & 0xFFFFu; a2 = (f0 >> 6u) & 0xFFFFu; a3 = (f0 >> 1u) & 0xFFFFu;
    c0 = (fc >> 16u) & 0xFFFFu; c1 = (fc >> 11u) & 0xFFFFu; c2 = (fc >> 6u) & 0xFFFFu; c3 = (fc >> 1u) & 0xFFFFu;
    d0 = (fd >> 16u) & 0xFFFFu; d1 = (fd >> 11u) & 0xFFFFu; d2 = (fd >> 6u) & 0xFFFFu; d3 = (fd >> 1u) & 0xFFFFu;
    e0 = (fe >> 16u) & 0xFFFFu; e1 = (fe >> 11u) & 0xFFFFu; e2 = (fe >> 6u) & 0xFFFFu; e3 = (fe >> 1u) & 0xFFFFu;
}

void EXL3_FN(exl3_tc16_r12)(uint tb, uint wi0, uint off,
                   out uint a0, out uint a1, out uint a2, out uint a3,
                   out uint c0, out uint c1, out uint c2, out uint c3,
                   out uint d0, out uint d1, out uint d2, out uint d3,
                   out uint e0, out uint e1, out uint e2, out uint e3) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + exl3_wadd(wi0, 1u, 48u));
    uint u2 = EXL3_RD(tb + exl3_wadd(wi0, 2u, 48u));
    uint u3 = EXL3_RD(tb + exl3_wadd(wi0, 3u, 48u));
    uint u4 = EXL3_RD(tb + exl3_wadd(wi0, 4u, 48u));
    uint u5 = EXL3_RD(tb + exl3_wadd(wi0, 5u, 48u));
    uint u6 = EXL3_RD(tb + exl3_wadd(wi0, 6u, 48u));
    uint f0 = exl3_fshift(u0, u1, off);
    uint f1 = exl3_fshift(u1, u2, off);
    uint f2 = exl3_fshift(u2, u3, off);
    uint f3 = exl3_fshift(u3, u4, off);
    uint f4 = exl3_fshift(u4, u5, off);
    uint f5 = exl3_fshift(u5, u6, off);
    a0 = (f0 >> 16u) & 0xFFFFu; a1 = (f0 >> 10u) & 0xFFFFu; a2 = (f0 >> 4u) & 0xFFFFu; a3 = ((f0 << 2u) | (f1 >> 30u)) & 0xFFFFu;
    c0 = f1 & 0xFFFFu;          c1 = ((f1 << 6u) | (f2 >> 26u)) & 0xFFFFu; c2 = ((f1 << 12u) | (f2 >> 20u)) & 0xFFFFu; c3 = (f2 >> 14u) & 0xFFFFu;
    d0 = (f3 >> 16u) & 0xFFFFu; d1 = (f3 >> 10u) & 0xFFFFu; d2 = (f3 >> 4u) & 0xFFFFu; d3 = ((f3 << 2u) | (f4 >> 30u)) & 0xFFFFu;
    e0 = f4 & 0xFFFFu;          e1 = ((f4 << 6u) | (f5 >> 26u)) & 0xFFFFu; e2 = ((f4 << 12u) | (f5 >> 20u)) & 0xFFFFu; e3 = (f5 >> 14u) & 0xFFFFu;
}

void EXL3_FN(exl3_tc16_r16)(uint tb, uint wi0,
                   out uint a0, out uint a1, out uint a2, out uint a3,
                   out uint c0, out uint c1, out uint c2, out uint c3,
                   out uint d0, out uint d1, out uint d2, out uint d3,
                   out uint e0, out uint e1, out uint e2, out uint e3) {
    uint u0 = EXL3_RD(tb + wi0);
    uint u1 = EXL3_RD(tb + ((wi0 + 1u) & 63u));
    uint u2 = EXL3_RD(tb + ((wi0 + 2u) & 63u));
    uint u3 = EXL3_RD(tb + ((wi0 + 3u) & 63u));
    uint u4 = EXL3_RD(tb + ((wi0 + 4u) & 63u));
    uint u5 = EXL3_RD(tb + ((wi0 + 5u) & 63u));
    uint u6 = EXL3_RD(tb + ((wi0 + 6u) & 63u));
    uint u7 = EXL3_RD(tb + ((wi0 + 7u) & 63u));
    uint u8 = EXL3_RD(tb + ((wi0 + 8u) & 63u));
    uint f0 = (u0 << 24u) | (u1 >> 8u);
    uint f1 = (u1 << 24u) | (u2 >> 8u);
    uint f2 = (u2 << 24u) | (u3 >> 8u);
    uint f3 = (u3 << 24u) | (u4 >> 8u);
    uint f4 = (u4 << 24u) | (u5 >> 8u);
    uint f5 = (u5 << 24u) | (u6 >> 8u);
    uint f6 = (u6 << 24u) | (u7 >> 8u);
    uint f7 = (u7 << 24u) | (u8 >> 8u);
    a0 = (f0 >> 16u) & 0xFFFFu; a1 = (f0 >> 8u) & 0xFFFFu; a2 = f0 & 0xFFFFu; a3 = ((f0 << 8u) | (f1 >> 24u)) & 0xFFFFu;
    c0 = (f2 >> 16u) & 0xFFFFu; c1 = (f2 >> 8u) & 0xFFFFu; c2 = f2 & 0xFFFFu; c3 = ((f2 << 8u) | (f3 >> 24u)) & 0xFFFFu;
    d0 = (f4 >> 16u) & 0xFFFFu; d1 = (f4 >> 8u) & 0xFFFFu; d2 = f4 & 0xFFFFu; d3 = ((f4 << 8u) | (f5 >> 24u)) & 0xFFFFu;
    e0 = (f6 >> 16u) & 0xFFFFu; e1 = (f6 >> 8u) & 0xFFFFu; e2 = f6 & 0xFFFFu; e3 = ((f6 << 8u) | (f7 >> 24u)) & 0xFFFFu;
}

// Universal exact circular bit-window state extraction from a tile's uint32 words in data_src0.
uint EXL3_FN(exl3_extract_state_global)(uint tile_u32, uint t, uint rate_x2) {
    uint nbits  = 128u * rate_x2;
    uint nwords = 4u * rate_x2;
    uint end_b  = ((t + 1u) * rate_x2) >> 1;
    uint p0     = (end_b + nbits - 16u);
    if (p0 >= nbits) p0 -= nbits;
    uint wi     = p0 >> 5;
    uint off    = p0 & 31u;
    uint wi1    = (wi + 1u == nwords) ? 0u : (wi + 1u);
    uint a      = EXL3_RD(tile_u32 + wi);
    uint b      = EXL3_RD(tile_u32 + wi1);
    return (off <= 16u)
        ? ((a >> (16u - off)) & 0xFFFFu)
        : (((a << (off - 16u)) | (b >> (48u - off))) & 0xFFFFu);
}

#ifndef EXL3_COMMON_DEC_DEFINED
#define EXL3_COMMON_DEC_DEFINED
// Decode any of the 4 EXL3 codebooks to FP32.
float exl3_decode_f32(uint state, uint codebook) {
    if (codebook == EXL3_CB_MUL24_INT8) {
        uint x = state * 0x00DCD12Du;
        int  b = int((x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24));
        int  q = (b - 509) >> 2;
        return float(q) * EXL3_INT8_GRID_STEP;
    }
    if (codebook == EXL3_CB_MUL1) {
        uint x = state * 0x83DCD12Du;
        uint s = 0x6400u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
        float k_inv = unpackHalf2x16(0x1eeeu).x;
        float bias  = unpackHalf2x16(0xc931u).x;
        float v     = fma(unpackHalf2x16(s).x, k_inv, bias);
        return unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x;
    }
    uint x = (codebook == EXL3_CB_MCG)
        ? (state * 0xCBAC1FEDu)
        : (state * 89226354u + 64248484u);
    x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
    vec2 p = unpackHalf2x16(x);
    float v = p.x + p.y;
    return unpackHalf2x16(packHalf2x16(vec2(v, 0.0))).x;
}
#endif
