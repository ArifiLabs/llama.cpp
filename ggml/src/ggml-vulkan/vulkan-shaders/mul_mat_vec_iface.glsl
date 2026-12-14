#include "types.glsl"

#define MAT_VEC_FUSION_FLAGS_BIAS0 0x1
#define MAT_VEC_FUSION_FLAGS_BIAS1 0x2
#define MAT_VEC_FUSION_FLAGS_SCALE0 0x4
#define MAT_VEC_FUSION_FLAGS_SCALE1 0x8
// weight scale in data_fuse0; _VEC: per-output (dense) / per-expert (id), else scalar;
// _2D (id only): per-channel-per-expert [n_out, n_expert]
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE 0x10
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC 0x20
#define MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D 0x40
#define MAT_VEC_FUSION_FLAGS_UP_WEIGHT_SCALE 0x100
#define MAT_VEC_FUSION_FLAGS_UP_WEIGHT_SCALE_VEC 0x200
#define MAT_VEC_FUSION_FLAGS_UP_WEIGHT_SCALE_2D 0x400

layout (binding = 0) readonly buffer A {A_TYPE data_a[];};
#if defined(DATA_A_F32) && !defined(A_TYPEV4)
#define A_TYPEV4 vec4
#endif
#if defined(A_TYPEV4)
layout (binding = 0) readonly buffer AV4 {A_TYPEV4 data_a_v4[];};
#endif
#if defined(A_TYPE_PACKED16)
layout (binding = 0) readonly buffer A_PACKED16 {A_TYPE_PACKED16 data_a_packed16[];};
#endif
#if defined(A_TYPE_PACKED32)
layout (binding = 0) readonly buffer A_PACKED32 {A_TYPE_PACKED32 data_a_packed32[];};
#endif
#if defined(A_TYPE_PACKED64)
layout (binding = 0) readonly buffer A_PACKED64 {A_TYPE_PACKED64 data_a_packed64[];};
#endif
#if defined(A_TYPE_PACKED128)
layout (binding = 0) readonly buffer A_PACKED128 {A_TYPE_PACKED128 data_a_packed128[];};
#endif

layout (binding = 1) readonly buffer B {B_TYPE data_b[];};
#ifdef B_TYPEV2
layout (binding = 1) readonly buffer BV2 {B_TYPEV2 data_b_v2[];};
#endif
#ifdef B_TYPEV4
layout (binding = 1) readonly buffer BV4 {B_TYPEV4 data_b_v4[];};
#endif

layout (binding = 2) writeonly buffer D {D_TYPE data_d[];};

#ifdef ARIFI_GATE_UP_SWIGLU
layout (binding = 3) readonly buffer AUp {A_TYPE data_a_up[];};
#if defined(A_TYPE_PACKED16)
layout (binding = 3) readonly buffer AUp_PACKED16 {A_TYPE_PACKED16 data_a_up_packed16[];};
#endif
#if defined(A_TYPE_PACKED32)
layout (binding = 3) readonly buffer AUp_PACKED32 {A_TYPE_PACKED32 data_a_up_packed32[];};
#endif
#if defined(A_TYPE_PACKED64)
layout (binding = 3) readonly buffer AUp_PACKED64 {A_TYPE_PACKED64 data_a_up_packed64[];};
#endif
#if defined(A_TYPE_PACKED128)
layout (binding = 3) readonly buffer AUp_PACKED128 {A_TYPE_PACKED128 data_a_up_packed128[];};
#endif
layout (binding = 4) readonly buffer ScaleG {D_TYPE data_scale_g[];};
#ifdef MUL_MAT_ID
layout (binding = 5) readonly buffer IDS {int data_ids[];};
layout (binding = 6) readonly buffer ScaleU {D_TYPE data_scale_u[];};
#else
layout (binding = 5) readonly buffer ScaleU {D_TYPE data_scale_u[];};
#endif
#else
layout (binding = 3) readonly buffer Fuse0 {D_TYPE data_fuse0[];};
layout (binding = 4) readonly buffer Fuse1 {D_TYPE data_fuse1[];};

#ifdef MUL_MAT_ID
layout (binding = 5) readonly buffer IDS {int data_ids[];};
#endif
#endif

