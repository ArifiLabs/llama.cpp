// Shared exact 32-element block dequantizer for ArifiLabs Vulkan 2-stage Bit-Plane LM Head.
// Guarantees 100% bit-identical weight reconstruction between repack (rho upper-bound) and exact stage-2 scoring.
// Requires types.glsl + layout(binding = 0) readonly buffer Src0Buf { A_TYPE data_a[]; }; to be declared before inclusion.

// Compute exact dequantized FP32 weights w[0..31] for row `row`, 256-elem super-group `g`, 32-elem sub-block `b` (0..7).
void bp_dequant_block32(const uint row, const uint K, const uint g, const uint b, out float w[32]) {
#if defined(DATA_A_Q8_0)
    const uint nblk = K >> 5u;
    const uint ib   = row * nblk + (g << 3u) + b;
    const float d   = float(data_a[ib].d);
    [[unroll]] for (uint j = 0u; j < 32u; ++j) {
        w[j] = d * float(data_a[ib].qs[j]);
    }
#elif defined(DATA_A_Q6_K)
    const uint ngrp = K >> 8u;
    const uint ig   = row * ngrp + g;
    const float d   = float(data_a[ig].d);
    const uint ip   = b >> 2u;   // 0 or 1 (128-elem half)
    const uint quad = b & 3u;    // 0 (+0), 1 (+32), 2 (+64), 3 (+96)
    const uint ql_off = 64u * ip + ((quad & 1u) != 0u ? 32u : 0u);
    const uint qh_off = 32u * ip;
    const uint qh_sh  = quad << 1u;
    const bool hi_nib = (quad >= 2u);
    const uint sc_off = 8u * ip + (quad << 1u);
    [[unroll]] for (uint j = 0u; j < 32u; ++j) {
        const uint ql_b = uint(data_a[ig].ql[ql_off + j]);
        const uint q4   = hi_nib ? (ql_b >> 4u) : (ql_b & 0xFu);
        const uint qh_b = (uint(data_a[ig].qh[qh_off + j]) >> qh_sh) & 3u;
        const int  q    = int(q4 | (qh_b << 4u)) - 32;
        const float sc  = float(data_a[ig].scales[sc_off + (j >> 4u)]);
        w[j] = d * sc * float(q);
    }
#elif defined(DATA_A_Q5_K)
    const uint ngrp   = K >> 8u;
    const uint ig     = row * ngrp + g;
    const float dall  = float(data_a[ig].dm.x);
    const float dmin  = float(data_a[ig].dm.y);
    const uint il     = b >> 1u;
    const bool hi_nib = (b & 1u) != 0u;
    uint sc, m;
    if (b < 4u) {
        sc = uint(data_a[ig].scales[b]) & 63u;
        m  = uint(data_a[ig].scales[b + 4u]) & 63u;
    } else {
        sc = (uint(data_a[ig].scales[b + 4u]) & 0xFu) | ((uint(data_a[ig].scales[b - 4u]) >> 6u) << 4u);
        m  = (uint(data_a[ig].scales[b + 4u]) >> 4u)  | ((uint(data_a[ig].scales[b     ]) >> 6u) << 4u);
    }
    const float d_eff = dall * float(sc);
    const float m_eff = dmin * float(m);
    const uint  hm    = 1u << b;
    const uint  qs_off = 32u * il;
    [[unroll]] for (uint j = 0u; j < 32u; ++j) {
        const uint qs_b = uint(data_a[ig].qs[qs_off + j]);
        const uint q4   = hi_nib ? (qs_b >> 4u) : (qs_b & 0xFu);
        const uint qh_b = ((uint(data_a[ig].qh[j]) & hm) != 0u) ? 16u : 0u;
        w[j] = d_eff * float(q4 + qh_b) - m_eff;
    }
#endif
}

float16_t bp_f32_to_f16_round_up(const float v) {
    if (!(v > 0.0f)) { return float16_t(0.0); }
    if (v > 65504.0f) { return uint16BitsToFloat16(uint16_t(0x7C00u)); } // +Inf guarantees conservative survival
    float16_t h = float16_t(v);
    if (float(h) < v) {
        uint16_t bits = float16BitsToUint16(h);
        if (bits < uint16_t(0x7BFFu)) {
            h = uint16BitsToFloat16(uint16_t(bits + uint16_t(1u)));
        } else {
            h = uint16BitsToFloat16(uint16_t(0x7C00u));
        }
    }
    return h;
}
