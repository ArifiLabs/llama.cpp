// Asymmetric K/V flash attention: aliased SSBO views of bindings 1 (K) and 2 (V)
// covering every supported FA element type, plus an uber dequantize4() that
// switches on FaTypeK / FaTypeV. After spec-constant specialization the driver
// folds away every path except the one matching the K/V type for this pipeline.
//
// Included by flash_attn.comp and flash_attn_cm1.comp. Not included by
// flash_attn_cm2.comp, which has its own buffer_reference-based decode path.
//
// We use macros (rather than per-quant decode functions taking a struct) on
// purpose: the FA shaders don't enable GL_EXT_shader_explicit_arithmetic_types_float16
// when FLOAT16 isn't defined, which makes float16-containing struct values
// illegal to return from / pass to functions. Macros expand inline where the
// float16 stays in storage and is converted to FLOAT_TYPE at use.

// F32 is fed as a vec4 "block" (4 floats), matching what dequant_funcs_cm2.glsl
// does for F32 in the cm2 shader. FaBlockBytesK/V == 16 for F32.
layout (binding = 1) readonly buffer K_PACKED_F32  { vec4 data[]; }                k_packed_f32;
layout (binding = 2) readonly buffer V_PACKED_F32  { vec4 data[]; }                v_packed_f32;

layout (binding = 1) readonly buffer K_PACKED_Q4_0 { block_q4_0_packed16 data[]; } k_packed_q4_0;
layout (binding = 2) readonly buffer V_PACKED_Q4_0 { block_q4_0_packed16 data[]; } v_packed_q4_0;
layout (binding = 1) readonly buffer K_PACKED_Q4_1 { block_q4_1_packed16 data[]; } k_packed_q4_1;
layout (binding = 2) readonly buffer V_PACKED_Q4_1 { block_q4_1_packed16 data[]; } v_packed_q4_1;
layout (binding = 1) readonly buffer K_PACKED_Q5_0 { block_q5_0_packed16 data[]; } k_packed_q5_0;
layout (binding = 2) readonly buffer V_PACKED_Q5_0 { block_q5_0_packed16 data[]; } v_packed_q5_0;
layout (binding = 1) readonly buffer K_PACKED_Q5_1 { block_q5_1_packed16 data[]; } k_packed_q5_1;
layout (binding = 2) readonly buffer V_PACKED_Q5_1 { block_q5_1_packed16 data[]; } v_packed_q5_1;
layout (binding = 1) readonly buffer K_PACKED_Q8_0 { block_q8_0_packed16 data[]; } k_packed_q8_0;
layout (binding = 2) readonly buffer V_PACKED_Q8_0 { block_q8_0_packed16 data[]; } v_packed_q8_0;
layout (binding = 1) readonly buffer K_PACKED_IQ4_NL { block_iq4_nl_packed16 data[]; } k_packed_iq4_nl;
layout (binding = 2) readonly buffer V_PACKED_IQ4_NL { block_iq4_nl_packed16 data[]; } v_packed_iq4_nl;
layout (binding = 1) readonly buffer K_PACKED_IQ2_NL { block_iq2_nl_packed16 data[]; } k_packed_iq2_nl;
layout (binding = 2) readonly buffer V_PACKED_IQ2_NL { block_iq2_nl_packed16 data[]; } v_packed_iq2_nl;

layout (binding = 1) readonly buffer K_PACKED_BF16 { u16vec4 data[]; } k_packed_bf16;
layout (binding = 2) readonly buffer V_PACKED_BF16 { u16vec4 data[]; } v_packed_bf16;

layout (binding = 1) readonly buffer K_PACKED_F8_E4M3 { uint data[]; } k_packed_f8_e4m3;
layout (binding = 2) readonly buffer V_PACKED_F8_E4M3 { uint data[]; } v_packed_f8_e4m3;

// Q4_1 and Q5_1 packed32 views: aliased to the same memory as the packed16
// views, used by the MMQ K-side hot path for fast 4-uint loads.
layout (binding = 1) readonly buffer K_PACKED_Q4_1_P32 { block_q4_1_packed32 data[]; } k_packed_q4_1_p32;
layout (binding = 1) readonly buffer K_PACKED_Q5_1_P32 { block_q5_1_packed32 data[]; } k_packed_q5_1_p32;

// Per-quant decode bodies are expanded once for the K view set and once for
// the V view set. The macros take the buffer name as a parameter.
#define FA_DEQUANT4_F32(BUF) \
    return FLOAT_TYPEV4(BUF.data[a_offset + ib]);

#define FA_DEQUANT4_Q4_0(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * (nibbles - FLOAT_TYPE(8.0f));                  \
}

#define FA_DEQUANT4_Q4_1(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * nibbles                                        \
         + FLOAT_TYPE(BUF.data[a_offset + ib].m);                                                 \
}

#define FA_DEQUANT4_Q5_0(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    uint qh = uint(BUF.data[a_offset + ib].qh[0])                                                 \
            | (uint(BUF.data[a_offset + ib].qh[1]) << 16);                                        \
    FLOAT_TYPEV4 hb = FLOAT_TYPEV4((qh >> iqs)       & 1, (qh >> (iqs + 1)) & 1,                  \
                                   (qh >> (iqs + 2)) & 1, (qh >> (iqs + 3)) & 1)                  \
                      * FLOAT_TYPE(16.0f);                                                        \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * (nibbles + hb - FLOAT_TYPE(16.0f));            \
}

#define FA_DEQUANT4_Q5_1(BUF) {                                                                   \
    uint vui_lo = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 0]);                          \
    uint vui_hi = uint(BUF.data[a_offset + ib].qs[(iqs & 0xF) / 2 + 1]);                          \
    uint shift = (iqs & 0x10) >> 2;                                                               \
    vui_lo >>= shift;                                                                             \
    vui_hi >>= shift;                                                                             \
    uint qh = BUF.data[a_offset + ib].qh;                                                         \
    FLOAT_TYPEV4 hb = FLOAT_TYPEV4((qh >> iqs)       & 1, (qh >> (iqs + 1)) & 1,                  \
                                   (qh >> (iqs + 2)) & 1, (qh >> (iqs + 3)) & 1)                  \
                      * FLOAT_TYPE(16.0f);                                                        \
    FLOAT_TYPEV4 nibbles = FLOAT_TYPEV4(vui_lo & 0xF, (vui_lo >> 8) & 0xF,                        \
                                        vui_hi & 0xF, (vui_hi >> 8) & 0xF);                       \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * (nibbles + hb)                                 \
         + FLOAT_TYPE(BUF.data[a_offset + ib].m);                                                 \
}

#define FA_DEQUANT4_Q8_0(BUF) {                                                                   \
    const i8vec2 v0 = unpack8(int32_t(BUF.data[a_offset + ib].qs[iqs / 2    ])).xy;               \
    const i8vec2 v1 = unpack8(int32_t(BUF.data[a_offset + ib].qs[iqs / 2 + 1])).xy;               \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * FLOAT_TYPEV4(v0.x, v0.y, v1.x, v1.y);          \
}

#define FA_DEQUANT4_IQ4_NL(BUF) {                                                                 \
    const uint shift = (iqs & 0x10) >> 2;                                                         \
    const uint qs_i = (iqs & 0xC) >> 1;                                                           \
    const uint qsw = uint(BUF.data[a_offset + ib].qs[qs_i])                                       \
                   | (uint(BUF.data[a_offset + ib].qs[qs_i + 1u]) << 16);                         \
    const FLOAT_TYPE d = FLOAT_TYPE(BUF.data[a_offset + ib].d);                                   \
    const u8vec4 q = unpack8((qsw >> shift) & 0x0F0F0F0Fu);                                       \
    return d * FLOAT_TYPEV4(kvalues_iq4nl[q.x], kvalues_iq4nl[q.y],                               \
                            kvalues_iq4nl[q.z], kvalues_iq4nl[q.w]);                              \
}

#if defined(FLOAT16)
// ArifiLabs v1.2.5: bit-exact pure-FP16 IQ2_NL decode (0x373F = +0.45278, 0x3E0B = +1.51042, bit1 = sign).
// Eliminates 8x int->fp32 casts, 12x fp32 ops, and 4x fp32->fp16 casts per vec4.
#define FA_DEQUANT4_IQ2_NL(BUF) {                                                                 \
    const uint b = uint(BUF.data[a_offset + ib].qs[iqs >> 3u]) >> ((iqs & 4u) << 1u);             \
    const uint h0 = (((b &   1u) != 0u) ? 0x3E0Bu : 0x373Fu) | ((b &   2u) << 14u);               \
    const uint h1 = (((b &   4u) != 0u) ? 0x3E0Bu : 0x373Fu) | ((b &   8u) << 12u);               \
    const uint h2 = (((b &  16u) != 0u) ? 0x3E0Bu : 0x373Fu) | ((b &  32u) << 10u);               \
    const uint h3 = (((b &  64u) != 0u) ? 0x3E0Bu : 0x373Fu) | ((b & 128u) <<  8u);               \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * FLOAT_TYPEV4(                                  \
        unpackFloat2x16(h0 | (h1 << 16u)), unpackFloat2x16(h2 | (h3 << 16u)));                    \
}
#else
#define FA_DEQUANT4_IQ2_NL(BUF) {                                                                 \
    const uint b = uint(BUF.data[a_offset + ib].qs[iqs >> 3u]) >> ((iqs & 4u) << 1u);             \
    const uvec4 q = (uvec4(b) >> uvec4(0u, 2u, 4u, 6u)) & 3u;                                     \
    const vec4 mag = vec4(q & 1u) * 1.0576376f + 0.4527800f;                                      \
    const vec4 sgn = vec4(1.0f) - vec4(q & 2u);                                                   \
    return FLOAT_TYPE(BUF.data[a_offset + ib].d) * FLOAT_TYPEV4(sgn * mag);                       \
}
#endif

#define FA_DEQUANT4_BF16(BUF) \
    return FLOAT_TYPEV4(bf16_to_fp32(uvec4(BUF.data[(a_offset + ib) / 4])));

#if defined(FLOAT16)
// ArifiLabs v1.2.5: 256/256 bit-exact branchless pure-FP16 F8_E4M3 decode (eliminates branches + FP32->FP16 casts).
f16vec2 fa_e4m3_pair_to_f16(const uint b0, const uint b1) {
    const uint s0 = (b0 & 0x80u) << 8u;
    const uint u0 =  b0 & 0x7Fu;
    const uint h0 = (u0 == 0x7Fu) ? (s0 | 0x7E00u) : (s0 | ((u0 << 7u) + 0x2000u));

    const uint s1 = (b1 & 0x80u) << 8u;
    const uint u1 =  b1 & 0x7Fu;
    const uint h1 = (u1 == 0x7Fu) ? (s1 | 0x7E00u) : (s1 | ((u1 << 7u) + 0x2000u));

    const f16vec2 norm = unpackFloat2x16(h0 | (h1 << 16u));
    const f16vec2 sc   = unpackFloat2x16((s0 | 0x1800u) | ((s1 | 0x1800u) << 16u)); // +-2^-9 (1/512)
    const f16vec2 sub  = f16vec2(float16_t(u0), float16_t(u1)) * sc;
    return mix(norm, sub, bvec2(u0 < 8u, u1 < 8u));
}

#define FA_DEQUANT4_F8_E4M3(BUF) {                                                                 \
    const uint w = BUF.data[a_offset + ib];                                                        \
    return FLOAT_TYPEV4(                                                                           \
        fa_e4m3_pair_to_f16( w         & 0xFFu, (w >>  8u) & 0xFFu),                               \
        fa_e4m3_pair_to_f16((w >> 16u) & 0xFFu,  w >> 24u));                                       \
}
#else
#define FA_DEQUANT4_F8_E4M3(BUF) { \
    const uint w = BUF.data[a_offset + ib]; \
    return FLOAT_TYPEV4(e4m3_to_fp32(w & 0xFFu), e4m3_to_fp32((w >> 8u) & 0xFFu), \
                        e4m3_to_fp32((w >> 16u) & 0xFFu), e4m3_to_fp32(w >> 24u)); \
}
#endif

FLOAT_TYPEV4 dequantize4(uint ib, uint iqs, uint a_offset, uint binding_idx) {
    if (binding_idx == BINDING_IDX_K) {
        switch (FaTypeK) {
            case GGML_TYPE_F32:  FA_DEQUANT4_F32 (k_packed_f32)
            case GGML_TYPE_Q4_0: FA_DEQUANT4_Q4_0(k_packed_q4_0)
            case GGML_TYPE_Q4_1: FA_DEQUANT4_Q4_1(k_packed_q4_1)
            case GGML_TYPE_Q5_0: FA_DEQUANT4_Q5_0(k_packed_q5_0)
            case GGML_TYPE_Q5_1: FA_DEQUANT4_Q5_1(k_packed_q5_1)
            case GGML_TYPE_Q8_0: FA_DEQUANT4_Q8_0(k_packed_q8_0)
            case GGML_TYPE_IQ4_NL: FA_DEQUANT4_IQ4_NL(k_packed_iq4_nl)
            case GGML_TYPE_IQ2_NL: FA_DEQUANT4_IQ2_NL(k_packed_iq2_nl)
            case GGML_TYPE_BF16: FA_DEQUANT4_BF16(k_packed_bf16)
            case GGML_TYPE_F8_E4M3: FA_DEQUANT4_F8_E4M3(k_packed_f8_e4m3)
        }
    } else {
        switch (FaTypeV) {
            case GGML_TYPE_F32:  FA_DEQUANT4_F32 (v_packed_f32)
            case GGML_TYPE_Q4_0: FA_DEQUANT4_Q4_0(v_packed_q4_0)
            case GGML_TYPE_Q4_1: FA_DEQUANT4_Q4_1(v_packed_q4_1)
            case GGML_TYPE_Q5_0: FA_DEQUANT4_Q5_0(v_packed_q5_0)
            case GGML_TYPE_Q5_1: FA_DEQUANT4_Q5_1(v_packed_q5_1)
            case GGML_TYPE_Q8_0: FA_DEQUANT4_Q8_0(v_packed_q8_0)
            case GGML_TYPE_IQ4_NL: FA_DEQUANT4_IQ4_NL(v_packed_iq4_nl)
            case GGML_TYPE_IQ2_NL: FA_DEQUANT4_IQ2_NL(v_packed_iq2_nl)
            case GGML_TYPE_BF16: FA_DEQUANT4_BF16(v_packed_bf16)
            case GGML_TYPE_F8_E4M3: FA_DEQUANT4_F8_E4M3(v_packed_f8_e4m3)
        }
    }
    return FLOAT_TYPEV4(0);
}
