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
const uint EXL3_CB_FITQ_SYAV  = 4u;
const uint EXL3_CB_FITQ_SPLIT = 5u;
const uint EXL3_CB_FITQ2      = 6u;

const uint EXL3_FLAG_HAS_SUH         = (1u << 0);
const uint EXL3_FLAG_HAS_SVH         = (1u << 1);
const uint EXL3_FLAG_TILE_WMMA       = (1u << 2);
const uint EXL3_FLAG_PER_EXPERT_META = (1u << 3);
const uint EXL3_FLAG_NO_HAD_IN       = (1u << 4);
const uint EXL3_FLAG_NO_HAD_OUT      = (1u << 5);
const uint EXL3_FLAG_FITQ_ROW_SCALES = (1u << 6);

const float EXL3_HAD_SCALE      = 0.08838834764831844; // 1 / sqrt(128)
const float EXL3_INT8_GRID_STEP = 4.0 * 887.0 / 131072.0;

// Exact IEEE-754 1/sqrt(rot) constants for all supported power-of-2 Hadamard sizes
// (avoids hardware v_rsq_f32 1-ULP error from inversesqrt() that flips greedy tokens).
float exl3_had_scale(uint rot) {
    if (rot == 128u)  return EXL3_HAD_SCALE;
    if (rot == 64u)   return 0.125;
    if (rot == 32u)   return 0.17677669529663689;
    if (rot == 16u)   return 0.25;
    if (rot == 256u)  return 0.0625;
    if (rot == 512u)  return 0.04419417382415922;
    if (rot == 1024u) return 0.03125;
    if (rot == 2048u) return 0.02209708691207961;
    if (rot == 4096u) return 0.015625;
    if (rot <= 1u)    return 1.0;
    return inversesqrt(float(rot));
}

uint exl3_rot_in(uint flags) {
    if ((flags & EXL3_FLAG_NO_HAD_IN) != 0u) return 1u;
    uint l2 = (flags >> 8u) & 0xFu;
    return (l2 == 0u) ? 128u : (1u << l2);
}

uint exl3_rot_out(uint flags) {
    if ((flags & EXL3_FLAG_NO_HAD_OUT) != 0u) return 1u;
    uint l2 = (flags >> 12u) & 0xFu;
    return (l2 == 0u) ? 128u : (1u << l2);
}

float fitq_i8_bias(uint rate_x2) {
    if (rate_x2 <= 6u) return 421.0 / 256.0; // +1.64453125 (q_s8 = q - 128, c = 32347/256)
    if (rate_x2 == 7u) return -21.0;         // q in [0..42] (no XOR), c = 21.0
    if (rate_x2 == 8u) return -28.5;         // q in [0..57] (no XOR), c = 28.5
    if (rate_x2 == 10u) return 13.5;         // q_s8 = q - 128, c = 114.5
    return 15.5;                             // t6: q_s8 = q - 128, c = 112.5
}

float fitq2_i8_bias(uint rate_x2) {
    if (rate_x2 ==  4u || rate_x2 == 5u) return -22.5; // fq2/fq2p5: q in [0..45]
    if (rate_x2 ==  6u) return -19.0;                  // fq3:   q in [0..38]
    if (rate_x2 ==  7u) return -21.0;                  // fq3p5: q in [0..42]
    if (rate_x2 ==  8u || rate_x2 == 9u) return -28.5; // fq4/fq4p5: q in [0..57]
    if (rate_x2 == 10u) return  13.5;                  // fq5:   q_s8 = q - 128, c = 114.5
    if (rate_x2 == 11u) return  30.5;                  // fq5p5: q_s8 = q - 128, c =  97.5
    if (rate_x2 == 12u) return   8.0;                  // fq6:   q_s8 = q - 128, c = 120.0
    if (rate_x2 ==  1u) return  -1.5;                  // fq0p5: q in [0..3]
    if (rate_x2 ==  2u) return  -7.5;                  // fq1:   q in [0..15]
    return -15.0;                                      // fq1p5: q in [0..30]
}

float fitq_i8_bias_cb(uint cb, uint rate_x2) {
    return (cb == EXL3_CB_FITQ2) ? fitq2_i8_bias(rate_x2) : fitq_i8_bias(rate_x2);
}

uint fitq_syav_u32(uint x, uint K) {
    uint r1 = x * K;
    uint y  = r1 & 0x87878787u;
    return (y + (y << 4u)) + r1;
}

uint fitq_q2_u32(uint x, uint K0) {
    uint A = x * K0;
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu);
}

uint fitq_q3_u32(uint x, uint K0, uint K1) {
    uint A = x * K0;
    uint B = x * K1;
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
}

uint fitq_q4_u32(uint x, uint K0, uint K1) {
    uint A = x * K0;
    uint B = x * K1;
    return (A & 0x0F0F0F0Fu) + ((A >> 4u) & 0x0F0F0F0Fu)
         + (B & 0x0F0F0F0Fu) + ((B >> 4u) & 0x0F0F0F0Fu);
}

void fitq_unpack4_f32(uint w_i8, float bias, out float f0, out float f1, out float f2, out float f3) {
    f0 = float(bitfieldExtract(int(w_i8),  0, 8)) + bias;
    f1 = float(bitfieldExtract(int(w_i8),  8, 8)) + bias;
    f2 = float(bitfieldExtract(int(w_i8), 16, 8)) + bias;
    f3 = float(bitfieldExtract(int(w_i8), 24, 8)) + bias;
}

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

float EXL3_FN(exl3_load_rscale)(in exl3_hdr_t h, uint eid, uint row) {
    if ((h.flags & EXL3_FLAG_FITQ_ROW_SCALES) == 0u) {
        return 1.0;
    }
    uint base = h.svh_u32;
    if ((h.flags & EXL3_FLAG_HAS_SVH) != 0u) {
        base += (h.n_experts * h.padded_rows) >> 1;
    }
    return uintBitsToFloat(EXL3_RD(base + eid * h.padded_rows + row));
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

// Direct-L1D FITQ 16-weight row decoders -> 4 packed signed int8 u32s (exact FORMAT.md §6.2, §6.3, §9.3)!
// When EXL3_R16_IN_SUBGROUP is set (lanes 0..15 hold r=0..15 of the same tile), obtain u0 = tile[(r+15)&15]
// via a 2-cycle subgroup shuffle instead of a redundant global load (guarded by gl_SubgroupSize >= 16u for Intel SIMD8).
uint EXL3_FN(fitq_load_u0)(uint tb, uint r, uint u1) {
#if defined(EXL3_R16_IN_SUBGROUP) && defined(USE_SUBGROUP_SHUFFLE)
    if (gl_SubgroupSize >= 16u) {
        return subgroupShuffle(u1, (gl_SubgroupInvocationID & ~15u) | ((r + 15u) & 15u));
    }
#endif
    return EXL3_RD(tb + ((r + 15u) & 15u));
}

void EXL3_FN(fitq_syav_row16_i8)(uint tb, uint r, uint eff_r,
                                 out uint w0, out uint w1, out uint w2, out uint w3) {
    uint x0, x1, x2, x3;
    if (eff_r == 4u) {
        uint u1 = EXL3_RD(tb + r);
        uint u0 = EXL3_FN(fitq_load_u0)(tb, r, u1);
        x0 = (u0 <<  8u) | (u1 >> 24u);
        x1 = (u0 << 16u) | (u1 >> 16u);
        x2 = (u0 << 24u) | (u1 >>  8u);
        x3 = u1;
    } else if (eff_r == 5u) {
        uint s0  = (r == 0u) ? 618u : (40u * r - 22u);
        uint wi0 = s0 >> 5;
        uint off = s0 & 31u;
        uint u0  = EXL3_RD(tb + wi0);
        uint u1  = EXL3_RD(tb + exl3_wadd(wi0, 1u, 20u));
        uint u2  = EXL3_RD(tb + exl3_wadd(wi0, 2u, 20u));
        uint f0  = exl3_fshift(u0, u1, off);
        uint f1  = exl3_fshift(u1, u2, off);
        x0 = f0;
        x1 = (f0 << 10u) | (f1 >> 22u);
        x2 = (f0 << 20u) | (f1 >> 12u);
        x3 = (f0 << 30u) | (f1 >>  2u);
    } else {
        uint s0  = (r == 0u) ? 748u : (48u * r - 20u);
        uint wi0 = s0 >> 5;
        uint off = s0 & 31u;
        uint u0  = EXL3_RD(tb + wi0);
        uint u1  = EXL3_RD(tb + exl3_wadd(wi0, 1u, 24u));
        uint u2  = EXL3_RD(tb + exl3_wadd(wi0, 2u, 24u));
        uint f0  = (u0 << off) | (u1 >> (32u - off));
        uint f1  = (u1 << off) | (u2 >> (32u - off));
        uint f2  = u2 << off;
        x0 = f0;
        x1 = (f0 << 12u) | (f1 >> 20u);
        x2 = (f0 << 24u) | (f1 >>  8u);
        x3 = (f1 <<  4u) | (f2 >> 28u);
    }
    w0 = fitq_syav_u32(x0, 0x229C08B7u) ^ 0x80808080u;
    w1 = fitq_syav_u32(x1, 0x1721C301u) ^ 0x80808080u;
    w2 = fitq_syav_u32(x2, 0x1CBE79B1u) ^ 0x80808080u;
    w3 = fitq_syav_u32(x3, 0xEF93FDEDu) ^ 0x80808080u;
}

void EXL3_FN(fitq_split_row16_i8)(uint tb, uint r, uint eff_r,
                                  out uint w0, out uint w1, out uint w2, out uint w3) {
    if (eff_r == 7u) {
        uint s0  = (r == 0u) ? 366u : (24u * r - 18u);
        uint wi0 = s0 >> 5;
        uint off = s0 & 31u;
        uint u0  = EXL3_RD(tb + wi0);
        uint u1  = EXL3_RD(tb + exl3_wadd(wi0, 1u, 12u));
        uint u2  = EXL3_RD(tb + exl3_wadd(wi0, 2u, 12u));
        uint f0  = (u0 << off) | (u1 >> (32u - off));
        uint f1  = (u1 << off) | (u2 >> (32u - off));
        uint x0  = f0 >> 8u;
        uint x1  = (f0 >> 2u) & 0x00FFFFFFu;
        uint x2  = ((f0 << 4u) | (f1 >> 28u)) & 0x00FFFFFFu;
        uint x3  = ((f0 << 10u) | (f1 >> 22u)) & 0x00FFFFFFu;
        uint fw  = EXL3_RD(tb + 12u + r);
        w0 = fitq_q2_u32(x0, 0xA4B0A0D3u) + ((fw       & 0x03030303u) << 2u);
        w1 = fitq_q2_u32(x1, 0x56A38BFBu) + (((fw >> 2u) & 0x03030303u) << 2u);
        w2 = fitq_q2_u32(x2, 0x67BC822Du) + (((fw >> 4u) & 0x03030303u) << 2u);
        w3 = fitq_q2_u32(x3, 0xED744423u) + (((fw >> 6u) & 0x03030303u) << 2u);
    } else {
        uint u1 = EXL3_RD(tb + r);
        uint u0 = EXL3_FN(fitq_load_u0)(tb, r, u1);
        uint c0 = fitq_q3_u32((u0 <<  8u) | (u1 >> 24u), 0xA4B0A0D3u, 0xCA260199u);
        uint c1 = fitq_q3_u32((u0 << 16u) | (u1 >> 16u), 0x56A38BFBu, 0xE0A3BAE7u);
        uint c2 = fitq_q3_u32((u0 << 24u) | (u1 >>  8u), 0x67BC822Du, 0x30541CA5u);
        uint c3 = fitq_q3_u32(u1,                        0xED744423u, 0x6764AA37u);
        if (eff_r == 8u) {
            uint fw = EXL3_RD(tb + 16u + r);
            w0 = c0 + ((fw       & 0x03030303u) << 2u);
            w1 = c1 + (((fw >> 2u) & 0x03030303u) << 2u);
            w2 = c2 + (((fw >> 4u) & 0x03030303u) << 2u);
            w3 = c3 + (((fw >> 6u) & 0x03030303u) << 2u);
        } else if (eff_r == 10u) {
            uint g = r >> 1;
            uint fv0, fv1, fv2, fv3;
            if ((r & 1u) == 0u) {
                uint fw0 = EXL3_RD(tb + 16u + 3u * g + 0u);
                uint fw1 = EXL3_RD(tb + 16u + 3u * g + 1u);
                fv0 =  fw0        & 0x07070707u;
                fv1 = (fw0 >> 3u) & 0x07070707u;
                fv2 =  fw1        & 0x07070707u;
                fv3 = (fw1 >> 3u) & 0x07070707u;
            } else {
                uint fw0 = EXL3_RD(tb + 16u + 3u * g + 0u);
                uint fw1 = EXL3_RD(tb + 16u + 3u * g + 1u);
                uint fw2 = EXL3_RD(tb + 16u + 3u * g + 2u);
                fv0 =  fw2        & 0x07070707u;
                fv1 = (fw2 >> 3u) & 0x07070707u;
                fv2 = ((fw0 >> 6u) & 0x03030303u) | ((fw1 >> 4u) & 0x04040404u);
                fv3 = ((fw1 >> 7u) & 0x01010101u) | ((fw2 >> 5u) & 0x06060606u);
            }
            w0 = ((c0 << 2u) + ((fv0 << 3u) - fv0)) ^ 0x80808080u;
            w1 = ((c1 << 2u) + ((fv1 << 3u) - fv1)) ^ 0x80808080u;
            w2 = ((c2 << 2u) + ((fv2 << 3u) - fv2)) ^ 0x80808080u;
            w3 = ((c3 << 2u) + ((fv3 << 3u) - fv3)) ^ 0x80808080u;
        } else {
            uint fw0 = EXL3_RD(tb + 16u + 2u * r + 0u);
            uint fw1 = EXL3_RD(tb + 16u + 2u * r + 1u);
            uint fv0 =  fw0        & 0x0F0F0F0Fu;
            uint fv1 = (fw0 >> 4u) & 0x0F0F0F0Fu;
            uint fv2 =  fw1        & 0x0F0F0F0Fu;
            uint fv3 = (fw1 >> 4u) & 0x0F0F0F0Fu;
            w0 = ((c0 << 2u) + (fv0 + (fv0 << 1u))) ^ 0x80808080u;
            w1 = ((c1 << 2u) + (fv1 + (fv1 << 1u))) ^ 0x80808080u;
            w2 = ((c2 << 2u) + (fv2 + (fv2 << 1u))) ^ 0x80808080u;
            w3 = ((c3 << 2u) + (fv3 + (fv3 << 1u))) ^ 0x80808080u;
        }
    }
}

// Dedicated branchless 4-VGPR FITQ2 fq3 (rate_x2=6, ~85% of mixed MoE experts) decoder for K-loop hoisting.
void EXL3_FN(fitq2_row16_r6_i8)(uint tb, uint r, out uint w0, out uint w1, out uint w2, out uint w3) {
    uint u1 = EXL3_RD(tb + r);
    uint u0 = EXL3_FN(fitq_load_u0)(tb, r, u1);
    uint fw = EXL3_RD(tb + 16u + (r >> 1));
    uint sh = (r & 1u) << 2u;
    w0 = fitq_q2_u32((u0 <<  8u) | (u1 >> 24u), 0xA4B0A0D3u) + (((fw >> (sh + 0u)) & 0x01010101u) << 3u);
    w1 = fitq_q2_u32((u0 << 16u) | (u1 >> 16u), 0x56A38BFBu) + (((fw >> (sh + 1u)) & 0x01010101u) << 3u);
    w2 = fitq_q2_u32((u0 << 24u) | (u1 >>  8u), 0x67BC822Du) + (((fw >> (sh + 2u)) & 0x01010101u) << 3u);
    w3 = fitq_q2_u32(u1,                        0xED744423u) + (((fw >> (sh + 3u)) & 0x01010101u) << 3u);
}

void EXL3_FN(fitq2_row16_i8_cap)(uint tb, uint r, uint eff_r, uint cap,
                                 out uint w0, out uint w1, out uint w2, out uint w3) {
    if (eff_r == 4u) {
        uint u1 = EXL3_RD(tb + r);
        uint u0 = EXL3_FN(fitq_load_u0)(tb, r, u1);
        w0 = fitq_q3_u32((u0 <<  8u) | (u1 >> 24u), 0xA4B0A0D3u, 0xCA260199u);
        w1 = fitq_q3_u32((u0 << 16u) | (u1 >> 16u), 0x56A38BFBu, 0xE0A3BAE7u);
        w2 = fitq_q3_u32((u0 << 24u) | (u1 >>  8u), 0x67BC822Du, 0x30541CA5u);
        w3 = fitq_q3_u32(u1,                        0xED744423u, 0x6764AA37u);
    } else if (eff_r == 5u) {
        uint s0  = (r == 0u) ? 618u : (40u * r - 22u);
        uint wi0 = s0 >> 5;
        uint off = s0 & 31u;
        uint u0  = EXL3_RD(tb + wi0);
        uint u1  = EXL3_RD(tb + exl3_wadd(wi0, 1u, 20u));
        uint u2  = EXL3_RD(tb + exl3_wadd(wi0, 2u, 20u));
        uint f0  = exl3_fshift(u0, u1, off);
        uint f1  = exl3_fshift(u1, u2, off);
        w0 = fitq_q3_u32(f0,                        0xA4B0A0D3u, 0xCA260199u);
        w1 = fitq_q3_u32((f0 << 10u) | (f1 >> 22u), 0x56A38BFBu, 0xE0A3BAE7u);
        w2 = fitq_q3_u32((f0 << 20u) | (f1 >> 12u), 0x67BC822Du, 0x30541CA5u);
        w3 = fitq_q3_u32((f0 << 30u) | (f1 >>  2u), 0xED744423u, 0x6764AA37u);
    } else if (eff_r == 6u) {
        uint u1 = EXL3_RD(tb + r);
        uint u0 = EXL3_FN(fitq_load_u0)(tb, r, u1);
        uint fw = EXL3_RD(tb + 16u + (r >> 1));
        uint sh = (r & 1u) << 2u;
        w0 = fitq_q2_u32((u0 <<  8u) | (u1 >> 24u), 0xA4B0A0D3u) + (((fw >> (sh + 0u)) & 0x01010101u) << 3u);
        w1 = fitq_q2_u32((u0 << 16u) | (u1 >> 16u), 0x56A38BFBu) + (((fw >> (sh + 1u)) & 0x01010101u) << 3u);
        w2 = fitq_q2_u32((u0 << 24u) | (u1 >>  8u), 0x67BC822Du) + (((fw >> (sh + 2u)) & 0x01010101u) << 3u);
        w3 = fitq_q2_u32(u1,                        0xED744423u) + (((fw >> (sh + 3u)) & 0x01010101u) << 3u);
    } else if (eff_r == 7u) {
        uint s0  = (r == 0u) ? 366u : (24u * r - 18u);
        uint wi0 = s0 >> 5;
        uint off = s0 & 31u;
        uint u0  = EXL3_RD(tb + wi0);
        uint u1  = EXL3_RD(tb + exl3_wadd(wi0, 1u, 12u));
        uint u2  = EXL3_RD(tb + exl3_wadd(wi0, 2u, 12u));
        uint f0  = exl3_fshift(u0, u1, off);
        uint f1  = exl3_fshift(u1, u2, off);
        uint x0  = f0 >> 8u;
        uint x1  = (f0 >> 2u) & 0x00FFFFFFu;
        uint x2  = ((f0 << 4u) | (f1 >> 28u)) & 0x00FFFFFFu;
        uint x3  = ((f0 << 10u) | (f1 >> 22u)) & 0x00FFFFFFu;
        uint fw  = EXL3_RD(tb + 12u + r);
        w0 = fitq_q2_u32(x0, 0xA4B0A0D3u) + ((fw       & 0x03030303u) << 2u);
        w1 = fitq_q2_u32(x1, 0x56A38BFBu) + (((fw >> 2u) & 0x03030303u) << 2u);
        w2 = fitq_q2_u32(x2, 0x67BC822Du) + (((fw >> 4u) & 0x03030303u) << 2u);
        w3 = fitq_q2_u32(x3, 0xED744423u) + (((fw >> 6u) & 0x03030303u) << 2u);
    } else if (cap == 2u || eff_r == 8u) {
        uint u1 = EXL3_RD(tb + r);
        uint u0 = EXL3_FN(fitq_load_u0)(tb, r, u1);
        uint fw = EXL3_RD(tb + 16u + r);
        w0 = fitq_q3_u32((u0 <<  8u) | (u1 >> 24u), 0xA4B0A0D3u, 0xCA260199u) + ((fw       & 0x03030303u) << 2u);
        w1 = fitq_q3_u32((u0 << 16u) | (u1 >> 16u), 0x56A38BFBu, 0xE0A3BAE7u) + (((fw >> 2u) & 0x03030303u) << 2u);
        w2 = fitq_q3_u32((u0 << 24u) | (u1 >>  8u), 0x67BC822Du, 0x30541CA5u) + (((fw >> 4u) & 0x03030303u) << 2u);
        w3 = fitq_q3_u32(u1,                        0xED744423u, 0x6764AA37u) + (((fw >> 6u) & 0x03030303u) << 2u);
    } else if (cap == 1u || eff_r == 10u) {
        uint u1 = EXL3_RD(tb + r);
        uint u0 = EXL3_FN(fitq_load_u0)(tb, r, u1);
        uint c0 = fitq_q3_u32((u0 <<  8u) | (u1 >> 24u), 0xA4B0A0D3u, 0xCA260199u);
        uint c1 = fitq_q3_u32((u0 << 16u) | (u1 >> 16u), 0x56A38BFBu, 0xE0A3BAE7u);
        uint c2 = fitq_q3_u32((u0 << 24u) | (u1 >>  8u), 0x67BC822Du, 0x30541CA5u);
        uint c3 = fitq_q3_u32(u1,                        0xED744423u, 0x6764AA37u);
        uint g = r >> 1;
        uint fv0, fv1, fv2, fv3;
        if ((r & 1u) == 0u) {
            uint fw0 = EXL3_RD(tb + 16u + 3u * g + 0u);
            uint fw1 = EXL3_RD(tb + 16u + 3u * g + 1u);
            fv0 =  fw0        & 0x07070707u;
            fv1 = (fw0 >> 3u) & 0x07070707u;
            fv2 =  fw1        & 0x07070707u;
            fv3 = (fw1 >> 3u) & 0x07070707u;
        } else {
            uint fw0 = EXL3_RD(tb + 16u + 3u * g + 0u);
            uint fw1 = EXL3_RD(tb + 16u + 3u * g + 1u);
            uint fw2 = EXL3_RD(tb + 16u + 3u * g + 2u);
            fv0 =  fw2        & 0x07070707u;
            fv1 = (fw2 >> 3u) & 0x07070707u;
            fv2 = ((fw0 >> 6u) & 0x03030303u) | ((fw1 >> 4u) & 0x04040404u);
            fv3 = ((fw1 >> 7u) & 0x01010101u) | ((fw2 >> 5u) & 0x06060606u);
        }
        w0 = ((c0 << 2u) + ((fv0 << 3u) - fv0)) ^ 0x80808080u;
        w1 = ((c1 << 2u) + ((fv1 << 3u) - fv1)) ^ 0x80808080u;
        w2 = ((c2 << 2u) + ((fv2 << 3u) - fv2)) ^ 0x80808080u;
        w3 = ((c3 << 2u) + ((fv3 << 3u) - fv3)) ^ 0x80808080u;
    } else if (eff_r == 12u) {
        uint u1 = EXL3_RD(tb + r);
        uint u0 = EXL3_FN(fitq_load_u0)(tb, r, u1);
        uint c0 = fitq_q4_u32((u0 <<  8u) | (u1 >> 24u), 0xA4B0A0D3u, 0xCA260199u);
        uint c1 = fitq_q4_u32((u0 << 16u) | (u1 >> 16u), 0x56A38BFBu, 0xE0A3BAE7u);
        uint c2 = fitq_q4_u32((u0 << 24u) | (u1 >>  8u), 0x67BC822Du, 0x30541CA5u);
        uint c3 = fitq_q4_u32(u1,                        0xED744423u, 0x6764AA37u);
        uint fw0 = EXL3_RD(tb + 16u + 2u * r + 0u);
        uint fw1 = EXL3_RD(tb + 16u + 2u * r + 1u);
        uint fv0 =  fw0        & 0x0F0F0F0Fu;
        uint fv1 = (fw0 >> 4u) & 0x0F0F0F0Fu;
        uint fv2 =  fw1        & 0x0F0F0F0Fu;
        uint fv3 = (fw1 >> 4u) & 0x0F0F0F0Fu;
        w0 = ((c0 + (c0 << 1u)) + (fv0 << 2u)) ^ 0x80808080u;
        w1 = ((c1 + (c1 << 1u)) + (fv1 << 2u)) ^ 0x80808080u;
        w2 = ((c2 + (c2 << 1u)) + (fv2 << 2u)) ^ 0x80808080u;
        w3 = ((c3 + (c3 << 1u)) + (fv3 << 2u)) ^ 0x80808080u;
    } else if (eff_r == 9u) {
        uint s0  = (r == 0u) ? 618u : (40u * r - 22u);
        uint wi0 = s0 >> 5;
        uint off = s0 & 31u;
        uint u0  = EXL3_RD(tb + wi0);
        uint u1  = EXL3_RD(tb + exl3_wadd(wi0, 1u, 20u));
        uint u2  = EXL3_RD(tb + exl3_wadd(wi0, 2u, 20u));
        uint f0  = exl3_fshift(u0, u1, off);
        uint f1  = exl3_fshift(u1, u2, off);
        uint fw  = EXL3_RD(tb + 20u + r);
        w0 = fitq_q3_u32(f0,                        0xA4B0A0D3u, 0xCA260199u) + ((fw       & 0x03030303u) << 2u);
        w1 = fitq_q3_u32((f0 << 10u) | (f1 >> 22u), 0x56A38BFBu, 0xE0A3BAE7u) + (((fw >> 2u) & 0x03030303u) << 2u);
        w2 = fitq_q3_u32((f0 << 20u) | (f1 >> 12u), 0x67BC822Du, 0x30541CA5u) + (((fw >> 4u) & 0x03030303u) << 2u);
        w3 = fitq_q3_u32((f0 << 30u) | (f1 >>  2u), 0xED744423u, 0x6764AA37u) + (((fw >> 6u) & 0x03030303u) << 2u);
    } else if (eff_r == 11u) {
        uint s0  = (r == 0u) ? 366u : (24u * r - 18u);
        uint wi0 = s0 >> 5;
        uint off = s0 & 31u;
        uint u0  = EXL3_RD(tb + wi0);
        uint u1  = EXL3_RD(tb + exl3_wadd(wi0, 1u, 12u));
        uint u2  = EXL3_RD(tb + exl3_wadd(wi0, 2u, 12u));
        uint f0  = exl3_fshift(u0, u1, off);
        uint f1  = exl3_fshift(u1, u2, off);
        uint x0  = f0 >> 8u;
        uint x1  = (f0 >> 2u) & 0x00FFFFFFu;
        uint x2  = ((f0 << 4u) | (f1 >> 28u)) & 0x00FFFFFFu;
        uint x3  = ((f0 << 10u) | (f1 >> 22u)) & 0x00FFFFFFu;
        uint c0  = fitq_q3_u32(x0, 0xA4B0A0D3u, 0xCA260199u);
        uint c1  = fitq_q3_u32(x1, 0x56A38BFBu, 0xE0A3BAE7u);
        uint c2  = fitq_q3_u32(x2, 0x67BC822Du, 0x30541CA5u);
        uint c3  = fitq_q3_u32(x3, 0xED744423u, 0x6764AA37u);
        uint fw0 = EXL3_RD(tb + 12u + 2u * r + 0u);
        uint fw1 = EXL3_RD(tb + 12u + 2u * r + 1u);
        uint fv0 =  fw0        & 0x0F0F0F0Fu;
        uint fv1 = (fw0 >> 4u) & 0x0F0F0F0Fu;
        uint fv2 =  fw1        & 0x0F0F0F0Fu;
        uint fv3 = (fw1 >> 4u) & 0x0F0F0F0Fu;
        w0 = ((c0 + (c0 << 1u)) + (fv0 << 2u)) ^ 0x80808080u;
        w1 = ((c1 + (c1 << 1u)) + (fv1 << 2u)) ^ 0x80808080u;
        w2 = ((c2 + (c2 << 1u)) + (fv2 << 2u)) ^ 0x80808080u;
        w3 = ((c3 + (c3 << 1u)) + (fv3 << 2u)) ^ 0x80808080u;
    } else if (eff_r == 1u) {
        uint w   = r >> 2;
        uint p_w = EXL3_RD(tb + ((w + 3u) & 3u));
        uint c_w = EXL3_RD(tb + w);
        uint ph  = r & 3u;
        uint sh  = 24u - (ph << 3u);
        uint x   = (sh == 0u) ? c_w : ((p_w << (32u - sh)) | (c_w >> sh));
        uint k0  = (ph == 0u) ? 0xA4B0A0D3u : ((ph == 1u) ? 0x56A38BFBu : ((ph == 2u) ? 0x67BC822Du : 0xED744423u));
        uint a   = x * k0;
        w0 =  a        & 0x03030303u;
        w1 = (a >> 2u) & 0x03030303u;
        w2 = (a >> 4u) & 0x03030303u;
        w3 = (a >> 6u) & 0x03030303u;
    } else if (eff_r == 2u) {
        uint w   = r >> 1;
        uint p_w = EXL3_RD(tb + ((w + 7u) & 7u));
        uint c_w = EXL3_RD(tb + w);
        uint x0, x1, a0, a1;
        if ((r & 1u) == 0u) {
            x0 = (p_w <<  8u) | (c_w >> 24u);
            x1 = (p_w << 16u) | (c_w >> 16u);
            a0 = x0 * 0xA4B0A0D3u;
            a1 = x1 * 0x56A38BFBu;
        } else {
            x0 = (p_w << 24u) | (c_w >>  8u);
            x1 = c_w;
            a0 = x0 * 0x67BC822Du;
            a1 = x1 * 0xED744423u;
        }
        w0 =  a0        & 0x0F0F0F0Fu;
        w1 = (a0 >> 4u) & 0x0F0F0F0Fu;
        w2 =  a1        & 0x0F0F0F0Fu;
        w3 = (a1 >> 4u) & 0x0F0F0F0Fu;
    } else {
        uint s0  = (r == 0u) ? 364u : (24u * r - 20u);
        uint wi0 = s0 >> 5;
        uint off = s0 & 31u;
        uint u0  = EXL3_RD(tb + wi0);
        uint u1  = EXL3_RD(tb + exl3_wadd(wi0, 1u, 12u));
        uint u2  = EXL3_RD(tb + exl3_wadd(wi0, 2u, 12u));
        uint x0  = exl3_fshift(u0, u1, off);
        uint f1  = exl3_fshift(u1, u2, off);
        uint x1  = (x0 << 12u) | (f1 >> 20u);
        if ((r & 1u) == 0u) {
            w0 = fitq_q2_u32(x0, 0xA4B0A0D3u);
            w1 = fitq_q2_u32(x0, 0xCA260199u);
            w2 = fitq_q2_u32(x1, 0x56A38BFBu);
            w3 = fitq_q2_u32(x1, 0xE0A3BAE7u);
        } else {
            w0 = fitq_q2_u32(x0, 0x67BC822Du);
            w1 = fitq_q2_u32(x0, 0x30541CA5u);
            w2 = fitq_q2_u32(x1, 0xED744423u);
            w3 = fitq_q2_u32(x1, 0x6764AA37u);
        }
    }
}

void EXL3_FN(fitq_row16_i8_cb)(uint cb, uint tb, uint r, uint eff_r, uint cap,
                               out uint w0, out uint w1, out uint w2, out uint w3) {
    if (cb == EXL3_CB_FITQ2) {
        EXL3_FN(fitq2_row16_i8_cap)(tb, r, eff_r, cap, w0, w1, w2, w3);
    } else if (cb == EXL3_CB_FITQ_SYAV || eff_r <= 6u) {
        EXL3_FN(fitq_syav_row16_i8)(tb, r, eff_r, w0, w1, w2, w3);
    } else {
        EXL3_FN(fitq_split_row16_i8)(tb, r, eff_r, w0, w1, w2, w3);
    }
}

void EXL3_FN(fitq_row16_i8)(uint tb, uint r, uint eff_r,
                            out uint w0, out uint w1, out uint w2, out uint w3) {
    if (eff_r <= 6u) {
        EXL3_FN(fitq_syav_row16_i8)(tb, r, eff_r, w0, w1, w2, w3);
    } else {
        EXL3_FN(fitq_split_row16_i8)(tb, r, eff_r, w0, w1, w2, w3);
    }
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
