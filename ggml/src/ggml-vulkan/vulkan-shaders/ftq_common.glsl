// Clean-room MITNC-1.0 FTQ v1 GLSL common helpers.
// Included by ftq_get_rows.comp, ftq_dequant.comp, ftq_mul_mat_vec.comp, ftq_mul_mat_id.comp.

const uint FTQ_FLAG_ROT_IN_128  = 1u;
const uint FTQ_FLAG_ROT_OUT_128 = 2u;
const uint FTQ_FLAG_VAR_RATE    = 4u;
const uint FTQ_FLAG_CUSTOM_LUT  = 8u;
const uint FTQ_FLAG_ROW_TILE    = 16u;
const uint FTQ_FEXT_HAS_LUT     = 1u;

struct ftq_hdr_t {
    uint rows;
    uint cols;
    uint flags;
    uint rate_q3;
    uint lut_kind;
    uint scale_kind;
    float fine_delta;
    uint flags_ext;
    uint padded_rows;
    uint padded_cols;
    uint payload_u32;
    uint scales_u32;
    uint lut_u32;
    uint signs_in_u32;
    uint signs_out_u32;
    uint row_meta_u32;
    uint lut_base;
    uint lut_shift;
    uint lut_mask;
    bool custom_lut;
    bool custom_lut_i8;
};

uint ftq_align16_u32(uint bytes) {
    return ((bytes + 15u) & ~15u) >> 2;
}

uint ftq_align_u32(uint x, uint a) {
    return (x + (a - 1u)) & ~(a - 1u);
}

// Parse 64-byte FTQ1 header starting at word index `base_u32` in buffer `data_src0`.
ftq_hdr_t ftq_parse_hdr(uint base_u32) {
    ftq_hdr_t h;
    h.rows         = data_src0[base_u32 + 4u];
    h.cols         = data_src0[base_u32 + 5u];
    h.flags        = data_src0[base_u32 + 6u];
    uint w7        = data_src0[base_u32 + 7u];
    h.rate_q3      = w7 & 0xFFFFu;
    h.lut_kind     = (w7 >> 16) & 0xFFu;
    h.scale_kind   = (w7 >> 24) & 0xFFu;
    h.fine_delta   = uintBitsToFloat(data_src0[base_u32 + 8u]);
    uint pay_lo    = data_src0[base_u32 + 10u];
    uint sc_lo     = data_src0[base_u32 + 12u];
    h.flags_ext    = data_src0[base_u32 + 15u];

    bool is_row    = (h.flags & FTQ_FLAG_ROW_TILE) != 0u;
    bool rot_in    = (h.flags & FTQ_FLAG_ROT_IN_128) != 0u;
    bool rot_out   = (h.flags & FTQ_FLAG_ROT_OUT_128) != 0u;
    bool var_rate  = (h.flags & FTQ_FLAG_VAR_RATE) != 0u;

    h.padded_rows  = is_row ? h.rows : ftq_align_u32(h.rows, rot_out ? 128u : 16u);
    h.padded_cols  = ftq_align_u32(h.cols, (is_row || rot_in) ? 128u : 16u);

    uint off_u32   = base_u32 + 16u;
    h.payload_u32  = off_u32;
    off_u32       += ftq_align16_u32(pay_lo);

    h.scales_u32   = off_u32;
    off_u32       += ftq_align16_u32(sc_lo);

    h.custom_lut    = (h.flags_ext & FTQ_FEXT_HAS_LUT) != 0u;
    h.custom_lut_i8 = (h.lut_kind <= 1u);
    uint M          = (h.lut_kind == 0u || h.lut_kind == 2u) ? 1024u : 512u;
    h.lut_shift     = (M == 1024u) ? 21u : 22u;
    h.lut_mask      = M - 1u;

    if (h.lut_kind == 0u)      h.lut_base = 0u;
    else if (h.lut_kind == 1u) h.lut_base = 1024u;
    else if (h.lut_kind == 2u) h.lut_base = 1536u;
    else                       h.lut_base = 2560u;

    h.lut_u32 = off_u32;
    if (h.custom_lut) {
        uint lut_bytes = h.custom_lut_i8 ? (M * 2u) : (M * 4u);
        off_u32 += ftq_align16_u32(lut_bytes);
    }

    h.signs_in_u32 = off_u32;
    if (rot_in) {
        off_u32 += ftq_align16_u32(h.padded_cols >> 3);
    }

    h.signs_out_u32 = off_u32;
    if (rot_out) {
        off_u32 += ftq_align16_u32(h.padded_rows >> 3);
    }

    h.row_meta_u32 = off_u32;
    return h;
}

vec2 ftq_emit_pair(uint state, ftq_hdr_t h) {
    uint hash = state * 0x61C88647u;
    uint idx  = (hash >> h.lut_shift) & h.lut_mask;
    if (!h.custom_lut) {
        uint ph2 = data_lut[h.lut_base + idx] ^ (hash & 0x80008000u);
        return unpackHalf2x16(ph2);
    }
    if (!h.custom_lut_i8) {
        uint ph2 = (data_src0[h.lut_u32 + idx] & 0x7FFF7FFFu) ^ (hash & 0x80008000u);
        return unpackHalf2x16(ph2);
    }
    // Custom INT8 LUT: 2 signed bytes per entry, scale 1/64
    uint w   = data_src0[h.lut_u32 + (idx >> 1)];
    uint p16 = (w >> ((idx & 1u) * 16u)) & 0xFFFFu;
    float a  = float(int(bitfieldExtract(p16, 0, 8))) * (1.0 / 64.0);
    float b  = float(int(bitfieldExtract(p16, 8, 8))) * (1.0 / 64.0);
    if ((hash & 0x00008000u) != 0u) a = -a;
    if ((hash & 0x80000000u) != 0u) b = -b;
    return vec2(a, b);
}

float ftq_load_scale(ftq_hdr_t h, uint row) {
    if (h.scale_kind == 0u) {
        uint w = data_src0[h.scales_u32 + (row >> 1)];
        vec2 p = unpackHalf2x16(w);
        return ((row & 1u) == 0u) ? p.x : p.y;
    }
    return uintBitsToFloat(data_src0[h.scales_u32 + row]);
}

void ftq_get_row_params(ftq_hdr_t h, uint tr, out uint row_pay_u32, out uint rq3, out float fdelta) {
    if ((h.flags & FTQ_FLAG_VAR_RATE) != 0u) {
        uint mp     = h.row_meta_u32 + tr * 4u;
        uint off_lo = data_src0[mp + 0u];
        // row_meta offsets are 4-byte aligned (tile_bytes = 4 * rate_q3)
        row_pay_u32 = h.payload_u32 + (off_lo >> 2);
        fdelta      = uintBitsToFloat(data_src0[mp + 2u]);
        rq3         = data_src0[mp + 3u] & 0xFFFFu;
    } else {
        uint tpr    = h.padded_cols >> 4;
        row_pay_u32 = h.payload_u32 + tr * tpr * h.rate_q3;
        rq3         = h.rate_q3;
        fdelta      = h.fine_delta;
    }
}

void ftq_load_fine_row(uint fp_u32, uint fb, uint r, out uint b4_lo, out uint b4_hi, out uint b2, out uint b1) {
    b4_lo = 0u; b4_hi = 0u; b2 = 0u; b1 = 0u;
    if (fb == 1u) {
        b1 = (data_src0[fp_u32 + (r >> 1)] >> ((r & 1u) * 16u)) & 0xFFFFu;
    } else if (fb == 2u) {
        b2 = data_src0[fp_u32 + r];
    } else if (fb == 3u) {
        b2 = data_src0[fp_u32 + r];
        b1 = (data_src0[fp_u32 + 16u + (r >> 1)] >> ((r & 1u) * 16u)) & 0xFFFFu;
    } else if (fb == 4u) {
        b4_lo = data_src0[fp_u32 + r];
        b4_hi = data_src0[fp_u32 + 16u + r];
    } else if (fb == 5u) {
        b4_lo = data_src0[fp_u32 + r];
        b4_hi = data_src0[fp_u32 + 16u + r];
        b1    = (data_src0[fp_u32 + 32u + (r >> 1)] >> ((r & 1u) * 16u)) & 0xFFFFu;
    } else if (fb == 6u) {
        b4_lo = data_src0[fp_u32 + r];
        b4_hi = data_src0[fp_u32 + 16u + r];
        b2    = data_src0[fp_u32 + 32u + r];
    }
}

uint ftq_extract_fine_code(uint fb, uint c, uint b4_lo, uint b4_hi, uint b2, uint b1) {
    if (fb == 1u) return (b1 >> c) & 1u;
    if (fb == 2u) return (b2 >> (2u * c)) & 3u;
    if (fb == 3u) return ((b2 >> (2u * c)) & 3u) | (((b1 >> c) & 1u) << 2);
    uint u4 = (c < 8u) ? ((b4_lo >> (4u * c)) & 15u) : ((b4_hi >> (4u * (c - 8u))) & 15u);
    if (fb == 4u) return u4;
    if (fb == 5u) return u4 | (((b1 >> c) & 1u) << 4);
    return u4 | (((b2 >> (2u * c)) & 3u) << 4);
}
