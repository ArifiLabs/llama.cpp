void main() {
    const uint i = gl_GlobalInvocationID.z * 262144 + gl_GlobalInvocationID.y * 512 + gl_GlobalInvocationID.x;

    if (i >= p.N) {
        return;
    }

#ifdef GLU_VEC4
    if ((p.mode & 4u) != 0u) {
        const uint m = p.mode & 3u;
        const uint aoff4 = get_aoffset() >> 2u;
        const uint doff4 = get_doffset() >> 2u;
        if (m == 2u) {
            const uint boff4 = get_boffset() >> 2u;
            const vec4 a = data_a_v4[aoff4 + i];
            const vec4 b = data_b_v4[boff4 + i];
            data_d_v4[doff4 + i] = vec4(op(a.x, b.x), op(a.y, b.y), op(a.z, b.z), op(a.w, b.w));
        } else {
            const uint row = fastdiv(i, p.ne2_0mp, p.ne2_0L);
            const uint col = i - row * p.ne20;
            const uint base = aoff4 + row * (2u * p.ne20) + col;
            const vec4 x0 = data_a_v4[base];
            const vec4 x1 = data_a_v4[base + p.ne20];
            if (m == 0u) {
                data_d_v4[doff4 + i] = vec4(op(x0.x, x1.x), op(x0.y, x1.y), op(x0.z, x1.z), op(x0.w, x1.w));
            } else {
                data_d_v4[doff4 + i] = vec4(op(x1.x, x0.x), op(x1.y, x0.y), op(x1.z, x0.z), op(x1.w, x0.w));
            }
        }
        return;
    }
#endif

    const uint i23 = fastdiv(i, p.ne2_012mp, p.ne2_012L);
    const uint i23_offset = i23 * p.ne22*p.ne21*p.ne20;
    const uint i22 = fastdiv(i - i23_offset, p.ne2_01mp, p.ne2_01L);
    const uint i22_offset = i22*p.ne21*p.ne20;
    const uint i21 = fastdiv(i - i23_offset - i22_offset, p.ne2_0mp, p.ne2_0L);
    const uint i20 = i - i23_offset - i22_offset - i21*p.ne20;

    const uint src_idx_a = get_aoffset() + i23 * p.nb03 + i22 * p.nb02 + i21 * p.nb01 + i20 * p.nb00;
    const uint src_idx_b = get_boffset() + i23 * p.nb13 + i22 * p.nb12 + i21 * p.nb11 + i20 * p.nb10;
    const uint dst_idx = get_doffset() + i23 * p.nb23 + i22 * p.nb22 + i21 * p.nb21 + i20 * p.nb20;

    if (p.mode == 0) {
        // Default
        const uint offset = (p.ne00 / 2) * p.nb00;
        const uint idx = src_idx_a;

        data_d[dst_idx] = FLOAT_TO_D(op(A_TO_FLOAT(data_a[idx]), A_TO_FLOAT(data_a[idx + offset])));
    } else if (p.mode == 1) {
        // Swapped
        const uint offset = (p.ne00 / 2) * p.nb00;
        const uint idx = src_idx_a;

        data_d[dst_idx] = FLOAT_TO_D(op(A_TO_FLOAT(data_a[idx + offset]), A_TO_FLOAT(data_a[idx])));
    } else {
        // Split
        data_d[dst_idx] = FLOAT_TO_D(op(A_TO_FLOAT(data_a[src_idx_a]), A_TO_FLOAT(data_b[src_idx_b])));
    }
}
