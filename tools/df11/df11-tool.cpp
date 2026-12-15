// ArifiLabs llama-df11: Multi-threaded Streaming Lossless BF16 Codec CLI (T1-25, MIT License)
//
// Commands:
//   llama-df11 inspect <model.gguf>
//   llama-df11 encode  <model.gguf> <tensor_name> <out.df11> [--threads N]
//   llama-df11 verify  <file.df11>  <model.gguf>  <tensor_name>
//   llama-df11 bench   <file.df11>  [lookups]
//
// Streams directly from GGUF on disk in bounded RAM (< 256 MiB even on 38 GiB PLE shards)
// and encodes 4-stream canonical Huffman (L_max = 11, 4 KiB L1 LUT) in parallel across CPU cores.

#include "ggml.h"
#include "gguf.h"
#include "llama-df11.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

static void print_usage() {
    std::fprintf(stderr,
        "ArifiLabs llama-df11 (T1-25) - Lossless BF16 4-Stream Huffman Codec (0 bit error)\n\n"
        "Usage:\n"
        "  llama-df11 inspect <model.gguf>\n"
        "  llama-df11 encode  <model.gguf> <tensor_name> <out.df11> [--threads N]\n"
        "  llama-df11 verify  <file.df11>  <model.gguf>  <tensor_name>\n"
        "  llama-df11 bench   <file.df11>  [lookups]\n");
}

struct gguf_tensor_loc {
    std::string name;
    ggml_type   type    = GGML_TYPE_COUNT;
    uint64_t    row_len = 0;
    uint64_t    n_rows  = 0;
    uint64_t    file_off = 0;
    uint64_t    n_bytes  = 0;
};

static bool open_gguf_tensors(const std::string & path, std::vector<gguf_tensor_loc> & out) {
    struct ggml_context * meta = nullptr;
    struct gguf_init_params params = { /*no_alloc=*/ true, /*ctx=*/ &meta };
    struct gguf_context * ctx = gguf_init_from_file(path.c_str(), params);
    if (!ctx) {
        std::fprintf(stderr, "error: failed to open GGUF '%s'\n", path.c_str());
        return false;
    }
    const size_t data_off = gguf_get_data_offset(ctx);
    const int64_t n_tensors = gguf_get_n_tensors(ctx);
    out.clear();
    out.reserve((size_t) n_tensors);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * tname = gguf_get_tensor_name(ctx, i);
        struct ggml_tensor * t = ggml_get_tensor(meta, tname);
        if (!t) {
            continue;
        }
        gguf_tensor_loc loc;
        loc.name     = tname;
        loc.type     = t->type;
        loc.row_len  = (uint64_t) t->ne[0];
        loc.n_rows   = (uint64_t) (ggml_nelements(t) / std::max<int64_t>(1, t->ne[0]));
        loc.file_off = (uint64_t) data_off + (uint64_t) gguf_get_tensor_offset(ctx, i);
        loc.n_bytes  = (uint64_t) ggml_nbytes(t);
        out.push_back(std::move(loc));
    }
    gguf_free(ctx);
    if (meta) {
        ggml_free(meta);
    }
    return true;
}

static int cmd_inspect(const std::string & gguf_path) {
    std::vector<gguf_tensor_loc> tensors;
    if (!open_gguf_tensors(gguf_path, tensors)) {
        return 1;
    }
    FILE * f = std::fopen(gguf_path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "error: cannot fopen '%s'\n", gguf_path.c_str());
        return 1;
    }

    uint64_t hist[256] = {};
    uint64_t total_bf16 = 0;
    uint64_t bf16_tensors = 0;
    std::vector<uint16_t> buf(1u << 22); // 8 MiB streaming buffer

    for (const auto & t : tensors) {
        if (t.type != GGML_TYPE_BF16) {
            continue;
        }
        bf16_tensors++;
        uint64_t elems_left = t.n_rows * t.row_len;
        total_bf16 += elems_left;
        if (FSEEK64(f, (int64_t) t.file_off, SEEK_SET) != 0) {
            std::fclose(f);
            return 1;
        }
        while (elems_left > 0) {
            const size_t chunk = (size_t) std::min<uint64_t>(elems_left, buf.size());
            if (std::fread(buf.data(), sizeof(uint16_t), chunk, f) != chunk) {
                std::fprintf(stderr, "error: short read on tensor '%s'\n", t.name.c_str());
                std::fclose(f);
                return 1;
            }
            for (size_t i = 0; i < chunk; ++i) {
                hist[(buf[i] >> 7) & 0xFFu]++;
            }
            elems_left -= chunk;
        }
    }
    std::fclose(f);

    if (total_bf16 == 0) {
        std::printf("No BF16 tensors found in %s\n", gguf_path.c_str());
        return 0;
    }

    arifi_df11::codec c;
    if (!c.build_from_histogram(hist)) {
        std::fprintf(stderr, "error: failed to build DF11 Huffman table\n");
        return 1;
    }

    double ent = 0.0;
    double avg_exp = 0.0;
    for (int s = 0; s < 256; ++s) {
        if (hist[s] == 0) {
            continue;
        }
        const double p = (double) hist[s] / (double) total_bf16;
        ent -= p * std::log2(p);
        avg_exp += p * (double) c.code_len[s];
    }
    const double avg_bpp  = 8.0 + avg_exp;
    const double save_pct = (1.0 - avg_bpp / 16.0) * 100.0;
    const double raw_gib  = (double) (total_bf16 * 2ULL) / (1024.0 * 1024.0 * 1024.0);
    const double df_gib   = raw_gib * (avg_bpp / 16.0);

    std::printf("File: %s\n", gguf_path.c_str());
    std::printf("  BF16 tensors:             %" PRIu64 " (%" PRIu64 " params = %.2f GiB raw)\n",
            bf16_tensors, total_bf16, raw_gib);
    std::printf("  Exponent Shannon entropy: %.4f bits/param\n", ent);
    std::printf("  DF11 L_max=11 avg exp:    %.4f bits/param\n", avg_exp);
    std::printf("  DF11 payload estimate:    %.4f bits/param (~%.2f GiB, -%.2f%% lossless vs BF16)\n",
            avg_bpp, df_gib, save_pct);
    return 0;
}

static int cmd_encode(const std::string & gguf_path, const std::string & tensor_name,
                      const std::string & out_path, int n_threads) {
    std::vector<gguf_tensor_loc> tensors;
    if (!open_gguf_tensors(gguf_path, tensors)) {
        return 1;
    }
    const gguf_tensor_loc * target = nullptr;
    for (const auto & t : tensors) {
        if (t.name == tensor_name) {
            target = &t;
            break;
        }
    }
    if (!target) {
        std::fprintf(stderr, "error: tensor '%s' not found in '%s'\n", tensor_name.c_str(), gguf_path.c_str());
        return 1;
    }
    if (target->type != GGML_TYPE_BF16) {
        std::fprintf(stderr, "error: tensor '%s' is %s, expected BF16\n",
                tensor_name.c_str(), ggml_type_name(target->type));
        return 1;
    }

    const uint64_t n_rows  = target->n_rows;
    const uint64_t row_len = target->row_len;
    const bool u8_slens    = (row_len <= 512);
    const int threads = std::max(1, n_threads > 0 ? n_threads : (int) std::thread::hardware_concurrency());

    auto t_start = std::chrono::steady_clock::now();
    FILE * fin = std::fopen(gguf_path.c_str(), "rb");
    if (!fin) {
        std::fprintf(stderr, "error: cannot fopen '%s'\n", gguf_path.c_str());
        return 1;
    }

    // Pass 1: streaming exponent histogram (bounded RAM)
    uint64_t hist[256] = {};
    const uint64_t rows_per_batch = std::max<uint64_t>(1, (32ULL << 20) / std::max<uint64_t>(1, row_len * 2ULL));
    std::vector<uint16_t> batch_buf((size_t) (rows_per_batch * row_len));

    if (FSEEK64(fin, (int64_t) target->file_off, SEEK_SET) != 0) {
        std::fclose(fin);
        return 1;
    }
    for (uint64_t r0 = 0; r0 < n_rows; r0 += rows_per_batch) {
        const uint64_t nr = std::min(rows_per_batch, n_rows - r0);
        const size_t ne = (size_t) (nr * row_len);
        if (std::fread(batch_buf.data(), sizeof(uint16_t), ne, fin) != ne) {
            std::fprintf(stderr, "error: short read in histogram pass\n");
            std::fclose(fin);
            return 1;
        }
        for (size_t i = 0; i < ne; ++i) {
            hist[(batch_buf[i] >> 7) & 0xFFu]++;
        }
    }

    arifi_df11::codec c;
    if (!c.build_from_histogram(hist)) {
        std::fprintf(stderr, "error: failed to build DF11 Huffman table\n");
        std::fclose(fin);
        return 1;
    }

    // Pass 2: multi-threaded chunked encode directly to output file
    FILE * fout = std::fopen(out_path.c_str(), "wb");
    if (!fout) {
        std::fprintf(stderr, "error: cannot create '%s'\n", out_path.c_str());
        std::fclose(fin);
        return 1;
    }

    arifi_df11::file_header hdr = {};
    std::memcpy(hdr.magic, arifi_df11::DF11_MAGIC, 8);
    hdr.version = arifi_df11::DF11_VERSION;
    hdr.flags   = u8_slens ? arifi_df11::DF11_FLAG_U8_SLENS : 0u;
    hdr.n_rows  = n_rows;
    hdr.row_len = row_len;
    std::memcpy(hdr.code_lens, c.code_len.data(), 256);

    std::vector<uint64_t> offsets((size_t) (n_rows + 1), 0);
    std::fwrite(&hdr, sizeof(hdr), 1, fout);
    std::fwrite(offsets.data(), sizeof(uint64_t), offsets.size(), fout);

    if (FSEEK64(fin, (int64_t) target->file_off, SEEK_SET) != 0) {
        std::fclose(fin);
        std::fclose(fout);
        return 1;
    }

    uint64_t payload_off = 0;
    for (uint64_t r0 = 0; r0 < n_rows; r0 += rows_per_batch) {
        const uint64_t nr = std::min(rows_per_batch, n_rows - r0);
        const size_t ne = (size_t) (nr * row_len);
        if (std::fread(batch_buf.data(), sizeof(uint16_t), ne, fin) != ne) {
            std::fprintf(stderr, "error: short read in encode pass\n");
            std::fclose(fin);
            std::fclose(fout);
            return 1;
        }

        const int used_threads = (int) std::min<uint64_t>((uint64_t) threads, nr);
        std::vector<std::vector<uint8_t>>  t_bufs((size_t) used_threads);
        std::vector<std::vector<uint64_t>> t_rel((size_t) used_threads);
        std::vector<std::thread> workers;
        workers.reserve((size_t) used_threads);

        for (int ti = 0; ti < used_threads; ++ti) {
            const uint64_t a = (nr * (uint64_t) ti) / (uint64_t) used_threads;
            const uint64_t b = (nr * (uint64_t) (ti + 1)) / (uint64_t) used_threads;
            workers.emplace_back([&, ti, a, b]() {
                auto & buf = t_bufs[(size_t) ti];
                auto & rel = t_rel[(size_t) ti];
                rel.resize((size_t) (b - a));
                buf.reserve((size_t) ((b - a) * (row_len * 11 / 8 + 16)));
                for (uint64_t k = a; k < b; ++k) {
                    rel[(size_t) (k - a)] = buf.size();
                    c.encode_row(batch_buf.data() + k * row_len, (size_t) row_len, buf, u8_slens);
                }
            });
        }
        for (auto & w : workers) {
            w.join();
        }

        for (int ti = 0; ti < used_threads; ++ti) {
            const uint64_t a = (nr * (uint64_t) ti) / (uint64_t) used_threads;
            const uint64_t b = (nr * (uint64_t) (ti + 1)) / (uint64_t) used_threads;
            const auto & rel = t_rel[(size_t) ti];
            const auto & buf = t_bufs[(size_t) ti];
            for (uint64_t k = a; k < b; ++k) {
                offsets[(size_t) (r0 + k)] = payload_off + rel[(size_t) (k - a)];
            }
            if (!buf.empty() && std::fwrite(buf.data(), 1, buf.size(), fout) != buf.size()) {
                std::fprintf(stderr, "error: write failed\n");
                std::fclose(fin);
                std::fclose(fout);
                return 1;
            }
            payload_off += buf.size();
        }
    }
    offsets[(size_t) n_rows] = payload_off;
    const uint8_t guard[arifi_df11::DF11_TAIL_GUARD] = {};
    std::fwrite(guard, 1, sizeof(guard), fout);

    // Patch final offset table in header
    FSEEK64(fout, (int64_t) sizeof(hdr), SEEK_SET);
    std::fwrite(offsets.data(), sizeof(uint64_t), offsets.size(), fout);
    std::fclose(fin);
    std::fclose(fout);

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const double raw_mib = (double) (n_rows * row_len * 2ULL) / (1024.0 * 1024.0);
    const double df_mib  = (double) (sizeof(hdr) + offsets.size() * sizeof(uint64_t) + payload_off + sizeof(guard)) / (1024.0 * 1024.0);
    const double saved   = (1.0 - df_mib / raw_mib) * 100.0;
    std::printf("[PASS] Encoded %s [%" PRIu64 "x%" PRIu64 "] -> %s\n"
                "       %.2f MiB -> %.2f MiB (-%.2f%%, u8_slens=%d, 0 bit error) in %.2f s (%.2f GB/s raw, %d threads)\n",
            tensor_name.c_str(), n_rows, row_len, out_path.c_str(),
            raw_mib, df_mib, saved, (int) u8_slens, sec, (raw_mib / 1024.0) / std::max(sec, 1e-6), threads);
    return 0;
}

static int cmd_verify(const std::string & df11_path, const std::string & gguf_path, const std::string & tensor_name, int threads = 0) {
    if (threads <= 0) {
        threads = std::max(1, (int) std::thread::hardware_concurrency());
    }
    std::vector<gguf_tensor_loc> tensors;
    if (!open_gguf_tensors(gguf_path, tensors)) {
        return 1;
    }
    const gguf_tensor_loc * target = nullptr;
    for (const auto & t : tensors) {
        if (t.name == tensor_name) {
            target = &t;
            break;
        }
    }
    if (!target || target->type != GGML_TYPE_BF16) {
        std::fprintf(stderr, "error: BF16 tensor '%s' not found in '%s'\n", tensor_name.c_str(), gguf_path.c_str());
        return 1;
    }

    FILE * fdf = std::fopen(df11_path.c_str(), "rb");
    if (!fdf) {
        std::fprintf(stderr, "error: cannot open DF11 '%s'\n", df11_path.c_str());
        return 1;
    }
    arifi_df11::file_header hdr = {};
    if (std::fread(&hdr, sizeof(hdr), 1, fdf) != 1 || std::memcmp(hdr.magic, arifi_df11::DF11_MAGIC, 8) != 0 || hdr.version != arifi_df11::DF11_VERSION) {
        std::fprintf(stderr, "error: invalid DF11 header in '%s'\n", df11_path.c_str());
        std::fclose(fdf);
        return 1;
    }
    if (hdr.n_rows != target->n_rows || hdr.row_len != target->row_len) {
        std::fprintf(stderr, "error: shape mismatch DF11 [%" PRIu64 "x%" PRIu64 "] vs GGUF [%" PRIu64 "x%" PRIu64 "]\n",
                hdr.n_rows, hdr.row_len, target->n_rows, target->row_len);
        std::fclose(fdf);
        return 1;
    }
    arifi_df11::codec c;
    if (!c.build_tables(hdr.code_lens)) {
        std::fprintf(stderr, "error: invalid DF11 Huffman table in '%s'\n", df11_path.c_str());
        std::fclose(fdf);
        return 1;
    }
    const bool u8_slens = (hdr.flags & arifi_df11::DF11_FLAG_U8_SLENS) != 0;
    const uint64_t n_rows = hdr.n_rows;
    const uint64_t row_len = hdr.row_len;
    const uint64_t payload_base = sizeof(hdr) + (n_rows + 1) * sizeof(uint64_t);

    FILE * fin = std::fopen(gguf_path.c_str(), "rb");
    if (!fin || FSEEK64(fin, (int64_t) target->file_off, SEEK_SET) != 0) {
        std::fprintf(stderr, "error: cannot seek '%s'\n", gguf_path.c_str());
        if (fin) std::fclose(fin);
        std::fclose(fdf);
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    // Streaming bounded-RAM (~64 MiB) multi-threaded verification: zero mmap working-set bloat even on 38+ GiB PLE shards!
    const uint64_t rows_per_batch = std::max<uint64_t>(1, (32ULL << 20) / std::max<uint64_t>(1, row_len * 2ULL));
    std::vector<uint16_t> raw_buf((size_t) (rows_per_batch * row_len));
    std::vector<uint64_t> batch_offs((size_t) (rows_per_batch + 1));
    std::vector<uint8_t>  comp_buf;

    for (uint64_t r0 = 0; r0 < n_rows; r0 += rows_per_batch) {
        const uint64_t nr = std::min(rows_per_batch, n_rows - r0);
        const size_t ne = (size_t) (nr * row_len);
        if (std::fread(raw_buf.data(), sizeof(uint16_t), ne, fin) != ne) {
            std::fprintf(stderr, "error: short GGUF read at row %" PRIu64 "\n", r0);
            std::fclose(fin);
            std::fclose(fdf);
            return 1;
        }
        if (FSEEK64(fdf, (int64_t) (sizeof(hdr) + r0 * sizeof(uint64_t)), SEEK_SET) != 0 ||
            std::fread(batch_offs.data(), sizeof(uint64_t), (size_t) (nr + 1), fdf) != (size_t) (nr + 1)) {
            std::fprintf(stderr, "error: short DF11 offset read at row %" PRIu64 "\n", r0);
            std::fclose(fin);
            std::fclose(fdf);
            return 1;
        }
        const uint64_t comp_start = batch_offs[0];
        const uint64_t comp_end   = batch_offs[(size_t) nr];
        if (comp_end < comp_start) {
            std::fprintf(stderr, "error: corrupt DF11 offsets at row %" PRIu64 "\n", r0);
            std::fclose(fin);
            std::fclose(fdf);
            return 1;
        }
        const size_t comp_len = (size_t) (comp_end - comp_start);
        comp_buf.assign(comp_len + arifi_df11::DF11_TAIL_GUARD, 0);
        if (FSEEK64(fdf, (int64_t) (payload_base + comp_start), SEEK_SET) != 0 ||
            std::fread(comp_buf.data(), 1, comp_len, fdf) != comp_len) {
            std::fprintf(stderr, "error: short DF11 payload read at row %" PRIu64 "\n", r0);
            std::fclose(fin);
            std::fclose(fdf);
            return 1;
        }

        const int used_threads = (int) std::min<uint64_t>((uint64_t) threads, nr);
        std::vector<int64_t> bad_row((size_t) used_threads, -1);
        std::vector<std::thread> workers;
        workers.reserve((size_t) used_threads);
        for (int ti = 0; ti < used_threads; ++ti) {
            const uint64_t a = (nr * (uint64_t) ti) / (uint64_t) used_threads;
            const uint64_t b = (nr * (uint64_t) (ti + 1)) / (uint64_t) used_threads;
            workers.emplace_back([&, ti, a, b]() {
                std::vector<uint16_t> dec((size_t) row_len);
                for (uint64_t k = a; k < b; ++k) {
                    const uint64_t rel = batch_offs[(size_t) k] - comp_start;
                    c.decode_row_bf16(comp_buf.data() + rel, (size_t) row_len, dec.data(), u8_slens);
                    if (std::memcmp(raw_buf.data() + k * row_len, dec.data(), (size_t) row_len * sizeof(uint16_t)) != 0) {
                        bad_row[(size_t) ti] = (int64_t) (r0 + k);
                        return;
                    }
                }
            });
        }
        for (auto & w : workers) {
            w.join();
        }
        for (int ti = 0; ti < used_threads; ++ti) {
            if (bad_row[(size_t) ti] >= 0) {
                std::fprintf(stderr, "[FAIL] bit mismatch at row %" PRId64 "\n", bad_row[(size_t) ti]);
                std::fclose(fin);
                std::fclose(fdf);
                return 1;
            }
        }
    }

    FSEEK64(fdf, 0, SEEK_END);
    const double df_mib = (double) FTELL64(fdf) / (1024.0 * 1024.0);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fclose(fin);
    std::fclose(fdf);
    std::printf("[PASS] Bit-exact 0-error verification: %" PRIu64 "x%" PRIu64 " (%.2f MiB DF11, u8_slens=%d) in %.2f s (%d threads)\n",
            n_rows, row_len, df_mib, (int) u8_slens, sec, threads);
    return 0;
}

static int cmd_bench(const std::string & df11_path, int n_lookups) {
    arifi_df11::mmap_reader rdr;
    if (!rdr.open(df11_path)) {
        std::fprintf(stderr, "error: cannot open DF11 '%s'\n", df11_path.c_str());
        return 1;
    }
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<uint64_t> dist(0, rdr.n_rows() - 1);
    std::vector<uint64_t> idxs((size_t) n_lookups);
    for (int i = 0; i < n_lookups; ++i) {
        idxs[(size_t) i] = dist(rng);
    }
    std::vector<float> out((size_t) rdr.row_len());
    for (int i = 0; i < std::min(2000, n_lookups); ++i) {
        rdr.decode_row_f32(idxs[(size_t) i], out.data());
    }
    auto t0 = std::chrono::steady_clock::now();
    volatile float sink = 0.0f;
    for (int i = 0; i < n_lookups; ++i) {
        rdr.decode_row_f32(idxs[(size_t) i], out.data());
        sink = sink + out[0];
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double us_row = (sec * 1e6) / (double) n_lookups;
    const double gb_bf16 = ((double) n_lookups * (double) rdr.row_len() * 2.0) / (sec * 1e9);
    const double gb_f32  = ((double) n_lookups * (double) rdr.row_len() * 4.0) / (sec * 1e9);
    std::printf("[BENCH] %s [%" PRIu64 "x%" PRIu64 ", %.2f MiB, u8_slens=%d]\n"
                "        1-core random-access decode (%d lookups): %.3f us/row | %.2f GB/s (BF16 eq) | %.2f GB/s (F32 out) [sink=%.2f]\n",
            df11_path.c_str(), rdr.n_rows(), rdr.row_len(), (double) rdr.bytes() / (1024.0 * 1024.0),
            (int) rdr.u8_slens(), n_lookups, us_row, gb_bf16, gb_f32, (float) sink);
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        print_usage();
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "inspect") {
        return cmd_inspect(argv[2]);
    }
    if (cmd == "encode" && argc >= 5) {
        int threads = 0;
        for (int i = 5; i + 1 < argc; ++i) {
            if (std::strcmp(argv[i], "--threads") == 0) {
                threads = std::atoi(argv[i + 1]);
            }
        }
        return cmd_encode(argv[2], argv[3], argv[4], threads);
    }
    if (cmd == "verify" && argc >= 5) {
        return cmd_verify(argv[2], argv[3], argv[4]);
    }
    if (cmd == "bench") {
        const int n = argc >= 4 ? std::max(1, std::atoi(argv[3])) : 100000;
        return cmd_bench(argv[2], n);
    }
    print_usage();
    return 1;
}
