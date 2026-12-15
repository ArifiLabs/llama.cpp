// Unit test & throughput benchmark for ArifiLabs T1-25 DF11 Lossless BF16 4-Stream Codec

#include "llama-df11.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t) (u >> 16);
}

static bool test_roundtrip(const char * label, const std::vector<uint16_t> & src, uint64_t n_rows, uint64_t row_len) {
    const std::string tmp = "test_df11_tmp.df11";
    size_t out_bytes = 0;
    if (!arifi_df11::write_file(tmp, src.data(), n_rows, row_len, &out_bytes)) {
        std::fprintf(stderr, "[FAIL] %s: write_file failed\n", label);
        return false;
    }

    arifi_df11::mmap_reader rdr;
    if (!rdr.open(tmp)) {
        std::fprintf(stderr, "[FAIL] %s: mmap_reader::open failed\n", label);
        std::remove(tmp.c_str());
        return false;
    }

    if (rdr.n_rows() != n_rows || rdr.row_len() != row_len) {
        std::fprintf(stderr, "[FAIL] %s: header mismatch\n", label);
        rdr.close();
        std::remove(tmp.c_str());
        return false;
    }

    std::vector<uint16_t> dec_bf16(row_len);
    std::vector<float>    dec_f32(row_len);
    for (uint64_t r = 0; r < n_rows; ++r) {
        rdr.decode_row_bf16(r, dec_bf16.data());
        if (std::memcmp(dec_bf16.data(), src.data() + r * row_len, row_len * sizeof(uint16_t)) != 0) {
            std::fprintf(stderr, "[FAIL] %s: BF16 bit mismatch at row %llu\n", label, (unsigned long long) r);
            rdr.close();
            std::remove(tmp.c_str());
            return false;
        }
        rdr.decode_row_f32(r, dec_f32.data());
        for (uint64_t d = 0; d < row_len; ++d) {
            uint32_t expected_u = (uint32_t) src[r * row_len + d] << 16;
            uint32_t got_u;
            std::memcpy(&got_u, &dec_f32[d], 4);
            if (got_u != expected_u) {
                std::fprintf(stderr, "[FAIL] %s: F32 bit mismatch at row %llu col %llu\n", label,
                        (unsigned long long) r, (unsigned long long) d);
                rdr.close();
                std::remove(tmp.c_str());
                return false;
            }
        }
    }

    const double raw_bytes = (double) (n_rows * row_len * sizeof(uint16_t));
    const double ratio     = (double) out_bytes / raw_bytes;
    const double saved_pct = (1.0 - ratio) * 100.0;
    const double bpp       = ratio * 16.0;
    std::printf("[PASS] %-28s rows=%6llu dim=%4llu raw=%7.2f MiB df11=%7.2f MiB (%.2f bpp, -%.2f%%, 0 bit err)\n",
            label, (unsigned long long) n_rows, (unsigned long long) row_len,
            raw_bytes / (1024.0 * 1024.0), (double) out_bytes / (1024.0 * 1024.0), bpp, saved_pct);

    // Benchmark random-access row decode on large matrices
    if (n_rows >= 4096) {
        std::mt19937 rng(42);
        std::uniform_int_distribution<uint64_t> dist(0, n_rows - 1);
        constexpr int N_LOOKUP = 100000;
        std::vector<uint64_t> idxs(N_LOOKUP);
        for (int i = 0; i < N_LOOKUP; ++i) {
            idxs[i] = dist(rng);
        }

        // Warmup
        for (int i = 0; i < 2000; ++i) {
            rdr.decode_row_f32(idxs[i], dec_f32.data());
        }

        auto t0 = std::chrono::steady_clock::now();
        volatile float sink = 0.0f;
        for (int i = 0; i < N_LOOKUP; ++i) {
            rdr.decode_row_f32(idxs[i], dec_f32.data());
            sink = sink + dec_f32[0];
        }
        auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double us_per_row = (sec * 1e6) / N_LOOKUP;
        const double gb_s_bf16  = ((double) N_LOOKUP * row_len * 2.0) / (sec * 1e9);
        const double gb_s_f32   = ((double) N_LOOKUP * row_len * 4.0) / (sec * 1e9);
        std::printf("       Random-access 1-core decode: %.3f us/row | %.2f GB/s (BF16 eq) | %.2f GB/s (F32 out) [sink=%.2f]\n",
                us_per_row, gb_s_bf16, gb_s_f32, (float) sink);
    }

    rdr.close();
    std::remove(tmp.c_str());
    return true;
}

int main(int argc, char ** argv) {
    bool ok = true;

    // 1. Single-symbol corner case (all identical exponents)
    {
        std::vector<uint16_t> v(16 * 17, f32_to_bf16(0.125f));
        ok = ok && test_roundtrip("single-exp-odd-dim17", v, 16, 17);
    }

    // 2. All 256 exponents present (exercises L_max=11 package-merge ceiling cleanly)
    {
        std::vector<uint16_t> v(64 * 259);
        for (size_t i = 0; i < v.size(); ++i) {
            uint8_t exp = (uint8_t) (i < 256 ? i : ((i * 7) % 12 + 120));
            uint8_t s   = (uint8_t) (i & 1u);
            uint8_t man = (uint8_t) ((i * 37) & 0x7Fu);
            v[i] = (uint16_t) ((s << 15) | (exp << 7) | man);
        }
        ok = ok && test_roundtrip("all-256-exps-odd-dim259", v, 64, 259);
    }

    // 3. Realistic Qwen4 PLE Gaussian weight distribution (std=0.02, head_dim=512, 32768 rows = 32 MiB)
    {
        std::mt19937 rng(12345);
        std::normal_distribution<float> nd(0.0f, 0.02f);
        const uint64_t n_rows = 32768;
        const uint64_t dim    = 512;
        std::vector<uint16_t> v(n_rows * dim);
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = f32_to_bf16(nd(rng));
        }
        ok = ok && test_roundtrip("qwen4-ple-gauss-dim512", v, n_rows, dim);
    }

    // 4. Optional:
    //   test-df11 --verify-pair <file.df11> <raw_bf16.bin>  (cross-verify Python/external .df11 vs raw BF16)
    //   test-df11 <raw_bf16.bin> [row_len]                  (C++ encode + decode + benchmark)
    if (argc >= 4 && std::strcmp(argv[1], "--verify-pair") == 0) {
        arifi_df11::mmap_reader rdr;
        if (!rdr.open(argv[2])) {
            std::fprintf(stderr, "[FAIL] verify-pair: failed to open %s\n", argv[2]);
            return 1;
        }
        FILE * f = std::fopen(argv[3], "rb");
        if (!f) {
            std::fprintf(stderr, "[FAIL] verify-pair: failed to open %s\n", argv[3]);
            return 1;
        }
        const uint64_t n_rows = rdr.n_rows();
        const uint64_t row_len = rdr.row_len();
        std::vector<uint16_t> raw(n_rows * row_len);
        if (std::fread(raw.data(), sizeof(uint16_t), raw.size(), f) != raw.size()) {
            std::fprintf(stderr, "[FAIL] verify-pair: short read on %s\n", argv[3]);
            std::fclose(f);
            return 1;
        }
        std::fclose(f);
        std::vector<uint16_t> dec(row_len);
        for (uint64_t r = 0; r < n_rows; ++r) {
            rdr.decode_row_bf16(r, dec.data());
            if (std::memcmp(dec.data(), raw.data() + r * row_len, row_len * sizeof(uint16_t)) != 0) {
                std::fprintf(stderr, "[FAIL] verify-pair: bit mismatch at row %llu\n", (unsigned long long) r);
                return 1;
            }
        }
        std::printf("[PASS] verify-pair %-24s rows=%llu dim=%llu df11=%.2f MiB (0 bit err)\n",
                argv[2], (unsigned long long) n_rows, (unsigned long long) row_len,
                (double) rdr.bytes() / (1024.0 * 1024.0));
    } else if (argc >= 2) {
        const char * bin_path = argv[1];
        const uint64_t row_len = argc >= 3 ? (uint64_t) std::strtoull(argv[2], nullptr, 10) : 512;
        FILE * f = std::fopen(bin_path, "rb");
        if (f) {
            std::fseek(f, 0, SEEK_END);
            long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            if (sz > 0) {
                const uint64_t n_rows = (uint64_t) sz / (row_len * sizeof(uint16_t));
                std::vector<uint16_t> v(n_rows * row_len);
                if (std::fread(v.data(), sizeof(uint16_t), v.size(), f) == v.size()) {
                    ok = ok && test_roundtrip("real-bf16-weights", v, n_rows, row_len);
                }
            }
            std::fclose(f);
        }
    }

    if (!ok) {
        return 1;
    }
    std::printf("[df11] All lossless BF16 round-trip tests passed!\n");
    return 0;
}
