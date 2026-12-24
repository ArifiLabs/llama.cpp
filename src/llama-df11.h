#pragma once

// ArifiLabs T1-25: DF11 Lossless BF16 4-Stream Canonical Huffman (L_max = 11, 4 KiB LUT)
// Based on DFloat11 (arXiv:2504.11651): compresses redundant 8-bit BF16 exponents (~2.5-2.7 bits
// entropy on LLM/PLE weights) losslessly while preserving the 1-bit sign + 7-bit mantissa verbatim.
//
// Features:
//   - Optimal length-limited canonical Huffman (L_max = 11) via package-merge
//   - 4 KiB L1-resident single-cycle decode LUT (2048 x uint16_t)
//   - 4-stream interleaved per-row bitstreams with O(1) random-access row offset table
//   - 100% bit-exact BF16 round-trip (0 bit error, 0.0000 KLD, ~31-33% smaller on disk & NVMe I/O)
//   - Cross-platform mmap reader (Windows MapViewOfFile / POSIX mmap) for zero-RAM lazy PLE reads

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "arifi/df11_simd.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace arifi_df11 {

static constexpr char     DF11_MAGIC[8]     = { 'A', 'R', 'I', 'F', 'I', 'D', 'F', '1' };
static constexpr uint32_t DF11_VERSION      = 1u;
static constexpr uint32_t DF11_FLAG_U8_SLENS = 1u; // compact uint8_t slens[4] when row_len <= 512 (saves 4 B/row)
static constexpr int      DF11_LMAX         = 11;
static constexpr int      DF11_LUT_BITS   = DF11_LMAX;
static constexpr int      DF11_LUT_SIZE   = 1 << DF11_LUT_BITS; // 2048 entries * 2B = 4 KiB
static constexpr int      DF11_STREAMS    = 4;
static constexpr size_t   DF11_TAIL_GUARD = 32; // trailing zero bytes for branchless 64-bit loads

struct codec {
    std::array<uint8_t,  256>           code_len  = {};
    std::array<uint16_t, 256>           enc_bits  = {}; // LSB-first bit-reversed canonical code
    std::array<uint16_t, DF11_LUT_SIZE> dec_lut   = {}; // low 8 = sym, high 8 = len

    static inline uint16_t bit_reverse(uint16_t v, int bits) {
        uint16_t r = 0;
        for (int i = 0; i < bits; ++i) {
            r = (uint16_t) ((r << 1) | (v & 1u));
            v >>= 1;
        }
        return r;
    }

    // Build canonical encoder codes and 4 KiB LSB-first decode LUT directly from code_len[256].
    bool build_tables(const uint8_t lens[256]) {
        std::array<int, DF11_LMAX + 1> bl_count = {};
        int active = 0;
        for (int s = 0; s < 256; ++s) {
            const uint8_t l = lens[s];
            if (l > DF11_LMAX) {
                return false;
            }
            code_len[s] = l;
            if (l > 0) {
                bl_count[l]++;
                active++;
            }
        }
        if (active == 0) {
            return false;
        }

        // Verify Kraft inequality: sum(2^(LMAX - len)) <= 2^LMAX
        int kraft = 0;
        for (int l = 1; l <= DF11_LMAX; ++l) {
            kraft += bl_count[l] << (DF11_LMAX - l);
        }
        if (kraft > DF11_LUT_SIZE) {
            return false;
        }

        std::array<uint16_t, DF11_LMAX + 1> next_code = {};
        uint16_t code = 0;
        for (int l = 1; l <= DF11_LMAX; ++l) {
            code = (uint16_t) ((code + bl_count[l - 1]) << 1);
            next_code[l] = code;
        }

        enc_bits.fill(0);
        dec_lut.fill(0);

        for (int s = 0; s < 256; ++s) {
            const int l = code_len[s];
            if (l == 0) {
                continue;
            }
            const uint16_t msb_code = next_code[l]++;
            const uint16_t lsb_code = bit_reverse(msb_code, l);
            enc_bits[s] = lsb_code;

            const uint16_t entry = (uint16_t) ((l << 8) | s);
            const int step = 1 << l;
            for (int idx = lsb_code; idx < DF11_LUT_SIZE; idx += step) {
                dec_lut[idx] = entry;
            }
        }
        return true;
    }

    // Optimal length-limited Huffman (L_max = 11) via Package-Merge algorithm.
    bool build_from_histogram(const uint64_t hist[256]) {
        std::vector<std::pair<uint64_t, int>> syms;
        syms.reserve(256);
        for (int s = 0; s < 256; ++s) {
            if (hist[s] > 0) {
                syms.emplace_back(hist[s], s);
            }
        }
        if (syms.empty()) {
            return false;
        }

        std::array<uint8_t, 256> lens = {};
        if (syms.size() == 1) {
            lens[syms[0].second] = 1;
            return build_tables(lens.data());
        }

        std::sort(syms.begin(), syms.end());
        const size_t n = syms.size();

        struct pm_item {
            uint64_t weight;
            std::vector<uint8_t> leaves;
        };

        std::vector<pm_item> prev_pkgs;
        for (int level = 0; level < DF11_LMAX; ++level) {
            std::vector<pm_item> cur;
            cur.reserve(n + prev_pkgs.size());
            size_t i = 0;
            size_t j = 0;
            while (i < n || j < prev_pkgs.size()) {
                if (j >= prev_pkgs.size() || (i < n && syms[i].first <= prev_pkgs[j].weight)) {
                    pm_item it;
                    it.weight = syms[i].first;
                    it.leaves.push_back((uint8_t) syms[i].second);
                    cur.push_back(std::move(it));
                    i++;
                } else {
                    cur.push_back(std::move(prev_pkgs[j]));
                    j++;
                }
            }
            if (level == DF11_LMAX - 1) {
                const size_t take = 2 * n - 2;
                for (size_t k = 0; k < take && k < cur.size(); ++k) {
                    for (uint8_t sym : cur[k].leaves) {
                        lens[sym]++;
                    }
                }
            } else {
                prev_pkgs.clear();
                prev_pkgs.reserve(cur.size() / 2);
                for (size_t k = 0; k + 1 < cur.size(); k += 2) {
                    pm_item pkg;
                    pkg.weight = cur[k].weight + cur[k + 1].weight;
                    pkg.leaves.reserve(cur[k].leaves.size() + cur[k + 1].leaves.size());
                    pkg.leaves.insert(pkg.leaves.end(), cur[k].leaves.begin(), cur[k].leaves.end());
                    pkg.leaves.insert(pkg.leaves.end(), cur[k + 1].leaves.begin(), cur[k + 1].leaves.end());
                    prev_pkgs.push_back(std::move(pkg));
                }
            }
        }
        return build_tables(lens.data());
    }

    // Encode one BF16 row [row_len] into DF11 4-stream format:
    //   [sm_bytes: row_len] [stream_len x 4 (u8 if u8_slens else u16)] [stream0..3]
    void encode_row(const uint16_t * bf16_row, size_t row_len, std::vector<uint8_t> & out, bool u8_slens = false) const {
        const size_t slen_bytes = u8_slens ? (size_t) DF11_STREAMS : (size_t) DF11_STREAMS * sizeof(uint16_t);
        const size_t start_off = out.size();
        out.resize(start_off + row_len + slen_bytes);
        uint8_t * sm_dst = out.data() + start_off;

        std::array<std::vector<uint8_t>, DF11_STREAMS> streams;
        for (int lane = 0; lane < DF11_STREAMS; ++lane) {
            streams[lane].reserve((row_len / DF11_STREAMS) + 16);
        }

        std::array<uint64_t, DF11_STREAMS> acc = {};
        std::array<int,      DF11_STREAMS> cnt = {};

        for (size_t i = 0; i < row_len; ++i) {
            const uint16_t b   = bf16_row[i];
            const uint8_t  exp = (uint8_t) ((b >> 7) & 0xFFu);
            sm_dst[i]          = (uint8_t) (((b >> 8) & 0x80u) | (b & 0x7Fu));

            const int lane = (int) (i & 3u);
            acc[lane] |= (uint64_t) enc_bits[exp] << cnt[lane];
            cnt[lane] += (int) code_len[exp];
            while (cnt[lane] >= 8) {
                streams[lane].push_back((uint8_t) (acc[lane] & 0xFFu));
                acc[lane] >>= 8;
                cnt[lane] -= 8;
            }
        }

        if (u8_slens) {
            uint8_t slens[DF11_STREAMS];
            for (int lane = 0; lane < DF11_STREAMS; ++lane) {
                if (cnt[lane] > 0) {
                    streams[lane].push_back((uint8_t) (acc[lane] & 0xFFu));
                }
                slens[lane] = (uint8_t) streams[lane].size();
            }
            std::memcpy(out.data() + start_off + row_len, slens, sizeof(slens));
        } else {
            uint16_t slens[DF11_STREAMS];
            for (int lane = 0; lane < DF11_STREAMS; ++lane) {
                if (cnt[lane] > 0) {
                    streams[lane].push_back((uint8_t) (acc[lane] & 0xFFu));
                }
                slens[lane] = (uint16_t) streams[lane].size();
            }
            std::memcpy(out.data() + start_off + row_len, slens, sizeof(slens));
        }
        for (int lane = 0; lane < DF11_STREAMS; ++lane) {
            out.insert(out.end(), streams[lane].begin(), streams[lane].end());
        }
    }

    static inline uint64_t load64_le(const uint8_t * p) {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }

    static inline void refill(uint64_t & b, int & c, const uint8_t * & p) {
        if (c < DF11_LMAX) {
            b = (b & ((uint64_t(1) << c) - 1u)) | (load64_le(p) << c);
            p += (63 - c) >> 3;
            c |= 56;
        }
    }

    // Portable C++ scalar reference oracle: 4-stream decode into raw BF16 [row_len] (100% bit-exact).
    // Caller must ensure `row_ptr` has at least DF11_TAIL_GUARD valid readable bytes past end of row.
    inline void decode_row_bf16_scalar(const uint8_t * row_ptr, size_t row_len, uint16_t * dst_bf16, bool u8_slens = false) const {
        const uint8_t * sm = row_ptr;
        uint32_t slens[DF11_STREAMS];
        const uint8_t * p0;
        if (u8_slens) {
            const uint8_t * s8 = row_ptr + row_len;
            slens[0] = s8[0]; slens[1] = s8[1]; slens[2] = s8[2]; slens[3] = s8[3];
            p0 = s8 + 4;
        } else {
            uint16_t s16[DF11_STREAMS];
            std::memcpy(s16, row_ptr + row_len, sizeof(s16));
            slens[0] = s16[0]; slens[1] = s16[1]; slens[2] = s16[2]; slens[3] = s16[3];
            p0 = row_ptr + row_len + sizeof(s16);
        }
        const uint8_t * p1 = p0 + slens[0];
        const uint8_t * p2 = p1 + slens[1];
        const uint8_t * p3 = p2 + slens[2];

        uint64_t b0 = load64_le(p0); p0 += 8; int c0 = 64;
        uint64_t b1 = load64_le(p1); p1 += 8; int c1 = 64;
        uint64_t b2 = load64_le(p2); p2 += 8; int c2 = 64;
        uint64_t b3 = load64_le(p3); p3 += 8; int c3 = 64;

        const uint16_t * lut = dec_lut.data();
        const size_t n4 = row_len & ~size_t(3);

        size_t i = 0;
        for (; i < n4; i += 4) {
            refill(b0, c0, p0);
            refill(b1, c1, p1);
            refill(b2, c2, p2);
            refill(b3, c3, p3);

            const uint16_t e0 = lut[b0 & (DF11_LUT_SIZE - 1)];
            const uint16_t e1 = lut[b1 & (DF11_LUT_SIZE - 1)];
            const uint16_t e2 = lut[b2 & (DF11_LUT_SIZE - 1)];
            const uint16_t e3 = lut[b3 & (DF11_LUT_SIZE - 1)];

            const int l0 = e0 >> 8; b0 >>= l0; c0 -= l0;
            const int l1 = e1 >> 8; b1 >>= l1; c1 -= l1;
            const int l2 = e2 >> 8; b2 >>= l2; c2 -= l2;
            const int l3 = e3 >> 8; b3 >>= l3; c3 -= l3;

            const uint8_t m0 = sm[i + 0];
            const uint8_t m1 = sm[i + 1];
            const uint8_t m2 = sm[i + 2];
            const uint8_t m3 = sm[i + 3];

            dst_bf16[i + 0] = (uint16_t) (((uint16_t) (m0 & 0x80u) << 8) | ((uint16_t) (e0 & 0xFFu) << 7) | (m0 & 0x7Fu));
            dst_bf16[i + 1] = (uint16_t) (((uint16_t) (m1 & 0x80u) << 8) | ((uint16_t) (e1 & 0xFFu) << 7) | (m1 & 0x7Fu));
            dst_bf16[i + 2] = (uint16_t) (((uint16_t) (m2 & 0x80u) << 8) | ((uint16_t) (e2 & 0xFFu) << 7) | (m2 & 0x7Fu));
            dst_bf16[i + 3] = (uint16_t) (((uint16_t) (m3 & 0x80u) << 8) | ((uint16_t) (e3 & 0xFFu) << 7) | (m3 & 0x7Fu));
        }

        // Tail elements (when row_len % 4 != 0)
        uint64_t * bs[4] = { &b0, &b1, &b2, &b3 };
        int      * cs[4] = { &c0, &c1, &c2, &c3 };
        const uint8_t ** ps[4] = { &p0, &p1, &p2, &p3 };
        for (; i < row_len; ++i) {
            const int lane = (int) (i & 3u);
            refill(*bs[lane], *cs[lane], *ps[lane]);
            const uint16_t e = lut[*bs[lane] & (DF11_LUT_SIZE - 1)];
            const int l = e >> 8;
            *bs[lane] >>= l;
            *cs[lane]  -= l;
            const uint8_t m = sm[i];
            dst_bf16[i] = (uint16_t) (((uint16_t) (m & 0x80u) << 8) | ((uint16_t) (e & 0xFFu) << 7) | (m & 0x7Fu));
        }
    }

    // Explicit ISA selector for differential oracle testing & benchmarking
    inline void decode_row_bf16_isa(simd_isa isa, const uint8_t * row_ptr, size_t row_len, uint16_t * dst_bf16, bool u8_slens = false) const {
#if ARIFI_DF11_X86_64
        if (isa == ISA_AVX512 && isa_supported(ISA_AVX512)) {
            detail::decode_row_bf16_avx512(dec_lut.data(), row_ptr, row_len, dst_bf16, u8_slens);
            return;
        }
        if (isa == ISA_AVX2 && isa_supported(ISA_AVX2)) {
            detail::decode_row_bf16_avx2(dec_lut.data(), row_ptr, row_len, dst_bf16, u8_slens);
            return;
        }
#elif ARIFI_DF11_ARM64
        if (isa == ISA_NEON && isa_supported(ISA_NEON)) {
            detail::decode_row_bf16_neon(dec_lut.data(), row_ptr, row_len, dst_bf16, u8_slens);
            return;
        }
#else
        (void) isa;
#endif
        decode_row_bf16_scalar(row_ptr, row_len, dst_bf16, u8_slens);
    }

    inline void decode_row_bf16(const uint8_t * row_ptr, size_t row_len, uint16_t * dst_bf16, bool u8_slens = false) const {
        decode_row_bf16_isa(active_isa(), row_ptr, row_len, dst_bf16, u8_slens);
    }

    // Portable C++ scalar reference oracle: fused 4-stream decode directly to F32 [row_len]
    inline void decode_row_f32_scalar(const uint8_t * row_ptr, size_t row_len, float * dst_f32, float scale = 1.0f, bool u8_slens = false) const {
        const uint8_t * sm = row_ptr;
        uint32_t slens[DF11_STREAMS];
        const uint8_t * p0;
        if (u8_slens) {
            const uint8_t * s8 = row_ptr + row_len;
            slens[0] = s8[0]; slens[1] = s8[1]; slens[2] = s8[2]; slens[3] = s8[3];
            p0 = s8 + 4;
        } else {
            uint16_t s16[DF11_STREAMS];
            std::memcpy(s16, row_ptr + row_len, sizeof(s16));
            slens[0] = s16[0]; slens[1] = s16[1]; slens[2] = s16[2]; slens[3] = s16[3];
            p0 = row_ptr + row_len + sizeof(s16);
        }
        const uint8_t * p1 = p0 + slens[0];
        const uint8_t * p2 = p1 + slens[1];
        const uint8_t * p3 = p2 + slens[2];

        uint64_t b0 = load64_le(p0); p0 += 8; int c0 = 64;
        uint64_t b1 = load64_le(p1); p1 += 8; int c1 = 64;
        uint64_t b2 = load64_le(p2); p2 += 8; int c2 = 64;
        uint64_t b3 = load64_le(p3); p3 += 8; int c3 = 64;

        const uint16_t * lut = dec_lut.data();
        const size_t n4 = row_len & ~size_t(3);
        const bool do_scale = (scale != 1.0f);

        auto to_f32 = [](uint16_t bf16) -> float {
            uint32_t u = (uint32_t) bf16 << 16;
            float f;
            std::memcpy(&f, &u, sizeof(f));
            return f;
        };

        size_t i = 0;
        for (; i < n4; i += 4) {
            refill(b0, c0, p0);
            refill(b1, c1, p1);
            refill(b2, c2, p2);
            refill(b3, c3, p3);

            const uint16_t e0 = lut[b0 & (DF11_LUT_SIZE - 1)];
            const uint16_t e1 = lut[b1 & (DF11_LUT_SIZE - 1)];
            const uint16_t e2 = lut[b2 & (DF11_LUT_SIZE - 1)];
            const uint16_t e3 = lut[b3 & (DF11_LUT_SIZE - 1)];

            const int l0 = e0 >> 8; b0 >>= l0; c0 -= l0;
            const int l1 = e1 >> 8; b1 >>= l1; c1 -= l1;
            const int l2 = e2 >> 8; b2 >>= l2; c2 -= l2;
            const int l3 = e3 >> 8; b3 >>= l3; c3 -= l3;

            const uint8_t m0 = sm[i + 0];
            const uint8_t m1 = sm[i + 1];
            const uint8_t m2 = sm[i + 2];
            const uint8_t m3 = sm[i + 3];

            float f0 = to_f32((uint16_t) (((uint16_t) (m0 & 0x80u) << 8) | ((uint16_t) (e0 & 0xFFu) << 7) | (m0 & 0x7Fu)));
            float f1 = to_f32((uint16_t) (((uint16_t) (m1 & 0x80u) << 8) | ((uint16_t) (e1 & 0xFFu) << 7) | (m1 & 0x7Fu)));
            float f2 = to_f32((uint16_t) (((uint16_t) (m2 & 0x80u) << 8) | ((uint16_t) (e2 & 0xFFu) << 7) | (m2 & 0x7Fu)));
            float f3 = to_f32((uint16_t) (((uint16_t) (m3 & 0x80u) << 8) | ((uint16_t) (e3 & 0xFFu) << 7) | (m3 & 0x7Fu)));

            if (do_scale) {
                f0 *= scale; f1 *= scale; f2 *= scale; f3 *= scale;
            }
            dst_f32[i + 0] = f0;
            dst_f32[i + 1] = f1;
            dst_f32[i + 2] = f2;
            dst_f32[i + 3] = f3;
        }

        uint64_t * bs[4] = { &b0, &b1, &b2, &b3 };
        int      * cs[4] = { &c0, &c1, &c2, &c3 };
        const uint8_t ** ps[4] = { &p0, &p1, &p2, &p3 };
        for (; i < row_len; ++i) {
            const int lane = (int) (i & 3u);
            refill(*bs[lane], *cs[lane], *ps[lane]);
            const uint16_t e = lut[*bs[lane] & (DF11_LUT_SIZE - 1)];
            const int l = e >> 8;
            *bs[lane] >>= l;
            *cs[lane]  -= l;
            const uint8_t m = sm[i];
            float f = to_f32((uint16_t) (((uint16_t) (m & 0x80u) << 8) | ((uint16_t) (e & 0xFFu) << 7) | (m & 0x7Fu)));
            dst_f32[i] = do_scale ? (f * scale) : f;
        }
    }

    inline void decode_row_f32_isa(simd_isa isa, const uint8_t * row_ptr, size_t row_len, float * dst_f32, float scale = 1.0f, bool u8_slens = false) const {
#if ARIFI_DF11_X86_64
        if (isa == ISA_AVX512 && isa_supported(ISA_AVX512)) {
            detail::decode_row_f32_avx512(dec_lut.data(), row_ptr, row_len, dst_f32, scale, u8_slens);
            return;
        }
        if (isa == ISA_AVX2 && isa_supported(ISA_AVX2)) {
            detail::decode_row_f32_avx2(dec_lut.data(), row_ptr, row_len, dst_f32, scale, u8_slens);
            return;
        }
#elif ARIFI_DF11_ARM64
        if (isa == ISA_NEON && isa_supported(ISA_NEON)) {
            detail::decode_row_f32_neon(dec_lut.data(), row_ptr, row_len, dst_f32, scale, u8_slens);
            return;
        }
#else
        (void) isa;
#endif
        decode_row_f32_scalar(row_ptr, row_len, dst_f32, scale, u8_slens);
    }

    inline void decode_row_f32(const uint8_t * row_ptr, size_t row_len, float * dst_f32, float scale = 1.0f, bool u8_slens = false) const {
        decode_row_f32_isa(active_isa(), row_ptr, row_len, dst_f32, scale, u8_slens);
    }
};

struct file_header {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint64_t n_rows;
    uint64_t row_len;
    uint8_t  code_lens[256];
};
static_assert(sizeof(file_header) == 288, "DF11 header must be 288 bytes");

// Write a complete BF16 matrix [n_rows, row_len] into a DF11 file on disk.
inline bool write_file(const std::string & path, const uint16_t * bf16_data, uint64_t n_rows, uint64_t row_len,
                       size_t * out_file_bytes = nullptr) {
    uint64_t hist[256] = {};
    const uint64_t total = n_rows * row_len;
    for (uint64_t i = 0; i < total; ++i) {
        hist[(bf16_data[i] >> 7) & 0xFFu]++;
    }

    codec c;
    if (!c.build_from_histogram(hist)) {
        return false;
    }

    std::vector<uint64_t> offsets(n_rows + 1, 0);
    std::vector<uint8_t>  payload;
    payload.reserve((size_t) (total * 11 / 8) + (size_t) n_rows * 16 + DF11_TAIL_GUARD);

    const bool u8_slens = (row_len <= 512);
    for (uint64_t r = 0; r < n_rows; ++r) {
        offsets[r] = payload.size();
        c.encode_row(bf16_data + r * row_len, (size_t) row_len, payload, u8_slens);
    }
    offsets[n_rows] = payload.size();
    payload.resize(payload.size() + DF11_TAIL_GUARD, 0);

    file_header hdr = {};
    std::memcpy(hdr.magic, DF11_MAGIC, 8);
    hdr.version = DF11_VERSION;
    hdr.flags   = u8_slens ? DF11_FLAG_U8_SLENS : 0u;
    hdr.n_rows  = n_rows;
    hdr.row_len = row_len;
    std::memcpy(hdr.code_lens, c.code_len.data(), 256);

    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        return false;
    }
    bool ok = true;
    ok = ok && std::fwrite(&hdr, sizeof(hdr), 1, f) == 1;
    ok = ok && std::fwrite(offsets.data(), sizeof(uint64_t), offsets.size(), f) == offsets.size();
    ok = ok && std::fwrite(payload.data(), 1, payload.size(), f) == payload.size();
    std::fclose(f);

    if (ok && out_file_bytes) {
        *out_file_bytes = sizeof(hdr) + offsets.size() * sizeof(uint64_t) + payload.size();
    }
    return ok;
}

// Memory-mapped DF11 reader for zero-RAM lazy random-access PLE row decoding.
class mmap_reader {
public:
    mmap_reader() = default;
    ~mmap_reader() { close(); }

    mmap_reader(const mmap_reader &) = delete;
    mmap_reader & operator=(const mmap_reader &) = delete;

    bool open(const std::string & path) {
        close();
#ifdef _WIN32
        h_file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file == INVALID_HANDLE_VALUE) {
            return false;
        }
        LARGE_INTEGER fsz = {};
        if (!GetFileSizeEx(h_file, &fsz) || fsz.QuadPart < (LONGLONG) sizeof(file_header)) {
            close();
            return false;
        }
        file_size = (size_t) fsz.QuadPart;
        h_map = CreateFileMappingA(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map) {
            close();
            return false;
        }
        base = (const uint8_t *) MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, 0);
        if (!base) {
            close();
            return false;
        }
#else
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            return false;
        }
        struct stat st = {};
        if (fstat(fd, &st) != 0 || (size_t) st.st_size < sizeof(file_header)) {
            close();
            return false;
        }
        file_size = (size_t) st.st_size;
        void * p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            close();
            return false;
        }
        base = (const uint8_t *) p;
#endif
        file_header hdr = {};
        std::memcpy(&hdr, base, sizeof(hdr));
        if (std::memcmp(hdr.magic, DF11_MAGIC, 8) != 0 || hdr.version != DF11_VERSION) {
            close();
            return false;
        }
        n_rows_   = hdr.n_rows;
        row_len_  = hdr.row_len;
        u8_slens_ = (hdr.flags & DF11_FLAG_U8_SLENS) != 0;
        const size_t off_bytes = (size_t) (n_rows_ + 1) * sizeof(uint64_t);
        if (sizeof(file_header) + off_bytes > file_size) {
            close();
            return false;
        }
        if (!codec_.build_tables(hdr.code_lens)) {
            close();
            return false;
        }
        offsets_ = (const uint64_t *) (base + sizeof(file_header));
        payload_ = base + sizeof(file_header) + off_bytes;
        payload_size_ = file_size - (sizeof(file_header) + off_bytes);
        return true;
    }

    void close() {
#ifdef _WIN32
        if (base) { UnmapViewOfFile(base); base = nullptr; }
        if (h_map) { CloseHandle(h_map); h_map = nullptr; }
        if (h_file != INVALID_HANDLE_VALUE) { CloseHandle(h_file); h_file = INVALID_HANDLE_VALUE; }
#else
        if (base) { munmap(const_cast<void *>(static_cast<const void *>(base)), file_size); base = nullptr; }
        if (fd >= 0) { ::close(fd); fd = -1; }
#endif
        file_size = 0;
        n_rows_ = 0;
        row_len_ = 0;
        u8_slens_ = false;
        offsets_ = nullptr;
        payload_ = nullptr;
        payload_size_ = 0;
    }

    bool     is_open() const { return base != nullptr; }
    uint64_t n_rows()  const { return n_rows_; }
    uint64_t row_len() const { return row_len_; }
    size_t   bytes()   const { return file_size; }
    bool     u8_slens() const { return u8_slens_; }
    const uint8_t * raw_base() const { return base; }

    inline const uint64_t * offset_ptr(uint64_t row) const {
        return offsets_ + row;
    }

    inline const uint8_t * row_ptr(uint64_t row, size_t & out_bytes) const {
        const uint64_t off0 = offsets_[row];
        const uint64_t off1 = offsets_[row + 1];
        out_bytes = (size_t) (off1 - off0);
        return payload_ + off0;
    }

    inline void decode_row_bf16(uint64_t row, uint16_t * dst_bf16) const {
        codec_.decode_row_bf16(payload_ + offsets_[row], (size_t) row_len_, dst_bf16, u8_slens_);
    }

    inline void decode_row_bf16_isa(simd_isa isa, uint64_t row, uint16_t * dst_bf16) const {
        codec_.decode_row_bf16_isa(isa, payload_ + offsets_[row], (size_t) row_len_, dst_bf16, u8_slens_);
    }

    inline void decode_row_f32(uint64_t row, float * dst_f32, float scale = 1.0f) const {
        codec_.decode_row_f32(payload_ + offsets_[row], (size_t) row_len_, dst_f32, scale, u8_slens_);
    }

    inline void decode_row_f32_isa(simd_isa isa, uint64_t row, float * dst_f32, float scale = 1.0f) const {
        codec_.decode_row_f32_isa(isa, payload_ + offsets_[row], (size_t) row_len_, dst_f32, scale, u8_slens_);
    }

private:
#ifdef _WIN32
    HANDLE h_file = INVALID_HANDLE_VALUE;
    HANDLE h_map  = nullptr;
#else
    int fd = -1;
#endif
    const uint8_t  * base         = nullptr;
    size_t           file_size    = 0;
    uint64_t         n_rows_      = 0;
    uint64_t         row_len_     = 0;
    bool             u8_slens_    = false;
    const uint64_t * offsets_     = nullptr;
    const uint8_t  * payload_     = nullptr;
    size_t           payload_size_= 0;
    codec            codec_;
};

} // namespace arifi_df11
