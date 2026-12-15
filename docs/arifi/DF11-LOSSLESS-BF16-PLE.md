# DF11 Lossless BF16 Codec & Lazy PLE Sidecar Guide (`T1-25`)

> **TL;DR:** DF11 compresses raw 16-bit `BF16` weights down to `~10.7-10.9` bits/param (**`-30%` to `-33%` smaller on disk and NVMe I/O**) with **literally zero bit error (`0.0000` KLD, `memcmp == 0`)**. On a single CPU core, `llama-df11` decodes random-access rows at **`0.65-1.23 us/row`** (`3.17-3.73 GB/s` fused directly to F32) and plugs directly into `llama-server --ple-df11 <file.df11>` with **zero environment variables** and **zero extra GPU VRAM**.

---

## 1. What DF11 Is (Plain English)

Every `BF16` neural network weight is 16 bits wide:
- **1 sign bit** (positive or negative)
- **7 mantissa bits** (fine-grained fraction, nearly uniform random noise)
- **8 exponent bits** (scale / magnitude, 256 possible values)

In real trained LLMs and per-layer embedding (PLE / Engram) tables, weights cluster tightly around zero. Out of 256 possible 8-bit exponents, real weights only use **`2.6-2.8` bits of Shannon entropy** - the remaining `~5.2` bits per weight are pure redundancy.

Based on **DFloat11** (`arXiv:2504.11651`), ArifiLabs's `ARIFIDF1` format:
1. Leaves the **1 sign bit + 7 mantissa bits completely untouched** (1 raw byte per weight).
2. Compresses the **8-bit exponent** with an optimal length-limited canonical Huffman table (`L_max = 11` bits via Package-Merge).
3. Stores an **O(1) random-access row offset table** so any single embedding row can be decoded independently on demand without decompressing the file.

Because every sign, exponent, and mantissa bit is reconstructed identically, DF11 is **100% lossless (`0` bit error, `0.0000` KL divergence)** - mathematically identical to raw `BF16`.

---

## 2. What It Gains (Measured Real-Weight Results)

All measurements verified with `llama-df11` and `test-df11` on Windows 11 (`Ryzen AI 9 HX 370`, 0 bit error across every row):

| Real BF16 Source | BF16 Tensors / Params | Raw BF16 Size | Exponent Entropy | DF11 Avg Bits/Param | Lossless Size Savings | 1-Core Random-Access Decode |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-27B mmproj-BF16.gguf` (all BF16) | 110 / 455.9M | `0.85 GiB` | `2.6295 b` | `10.6947 b` | **`-33.16%`** (`~0.57 GiB`) | `1.23 us/row` (`3.73 GB/s` F32, `dim=1152`) |
| `NVIDIA-Nemotron-3.5-Bolt-E4B-BF16.gguf` | 381 / 7.52B | `14.00 GiB` | `2.8177 b` | `10.8771 b` | **`-32.02%`** (`~9.52 GiB`) | - |
| `Qwen4 PLE` shape (`32768 x 512`, `u8_slens`) | 1 / 16.8M | `32.00 MiB` | `~2.68 b` | `10.81 b` (incl. headers) | **`-32.42%`** (`21.63 MiB`) | **`0.646 us/row`** (`3.17 GB/s` F32) |
| `Qwen4-35B-A3B` official BF16 PLE (`160M x 128`) | 1 / 20.48B | `38.15 GiB` | `~2.7 b` | `~11.2-11.5 b` (incl. 8B offset + 4B slens) | **`~-28% to -30%`** (`~27.0 GiB`) | `~0.18 us/row` (`~1.5 us` for 8 heads/tok) |

### What this unlocks:
- **Exact BF16 quality at ~30% less SSD space and NVMe traffic:** On `Qwen4-35B-A3B`, raw BF16 PLE is `38.15 GiB`; DF11 cuts `~11 GiB` of disk space and NVMe page-fault bandwidth with **zero quantization loss**.
- **Zero GPU VRAM overhead:** Lazy PLE rows live on NVMe and decode into `qwen4exp`'s existing 4-way host RAM hot-row cache before uploading the tiny per-token embedding vector (`F32`) to the GPU.
- **Zero runtime overhead when unused:** If `--ple-df11` is not passed, `llama-server` takes the standard GGUF PLE path with zero syscalls and zero extra memory.

---

## 3. What It Costs (Honest Tradeoffs vs Quantized PLE)

Do not pick DF11 blindly - pick the tier that matches your SSD budget and quality goal. On `Qwen4-35B-A3B` (`per_layer_token_embd.weight`, `160,003,584 x 128`, all four tiers add **`0 MiB` GPU VRAM** with `--lazy-mode on`):

| Lazy PLE Tier | SSD Footprint | Quality (WikiText-2 PLE Error) | Host RAM Cache (524K hot rows) | Decode CPU Cost (8 heads/tok) | Best For |
|---|---:|---|---:|---:|---|
| `UD-IQ3_S` / `IQ3_XXS` PLE | `10.73 GiB` | Slight (`KLD ~0.0190`) | `~36 MiB` | `~2 us` | Tight SSDs / laptops (`16-32 GB` RAM) |
| **`Q8_0` PLE** (daily default) | `20.27 GiB` | Near-lossless (`KLD 0.0158`) | `~68 MiB` | `~2 us` | Best daily quality-per-GB sweet spot |
| **`DF11 BF16` PLE (`--ple-df11`)** | **`~27.0 GiB`** | **Exact BF16 (`0` bit error, `0.0000` PLE KLD)** | `~128 MiB` | **`~1.5-5 us`** (invisible behind NVMe) | Zero-loss BF16 fidelity without paying 38.15 GiB |
| Raw uncompressed `BF16` PLE | `38.15 GiB` | Exact BF16 (`0` bit error) | `~128 MiB` | `~1 us` | Baseline reference (wastes `~11 GiB` SSD & NVMe I/O) |

**Exact costs of DF11:**
1. **Disk vs `Q8_0`:** DF11 BF16 (`~10.9-11.4` bpp incl. random-access offsets) is **`~28-32%` smaller than raw BF16**, but **`~33%` larger than lossy `Q8_0`** (`8.5` bpp). Use `Q8_0` when you want the smallest near-lossless footprint; use `DF11` when you want **exact zero-loss BF16**.
2. **Host RAM:** The 4-way hot-row cache stores decoded BF16 rows (`~128 MiB` for `dim=128`, vs `~68 MiB` for `Q8_0`).
3. **CPU decode:** `~0.65 us` per 512-element row (`~1.5-5 us` per generated token on 1 core) - less than `0.02%` of a decode step.
4. **One-time encode time:** `llama-df11` streams from disk using `< 256 MiB` RAM across all CPU cores (encodes `38 GiB` in under a minute on NVMe).

---

## 4. How It Works Under the Hood

```text
ARIFIDF1 v1 File Layout (mmap-friendly, O(1) random access)
+-------------------------------------------------------------------------+
| Header (288 bytes): magic="ARIFIDF1", version=1, flags, n_rows, row_len |
|                     code_lens[256] (canonical Huffman lengths <= 11)    |
+-------------------------------------------------------------------------+
| Row Offsets ((n_rows + 1) * uint64_t): byte offset into Payload         |
+-------------------------------------------------------------------------+
| Payload: Per-row independent blocks + 32-byte zero tail guard           |
|   Row r: [sign+mantissa bytes: row_len]                                 |
|          [stream lengths: 4x uint8 (if row_len<=512) else 4x uint16]     |
|          [bitstream lane 0] [lane 1] [lane 2] [lane 3]                  |
+-------------------------------------------------------------------------+
```

- **4-way ILP branchless decode:** Each row interleaves elements `i % 4` into 4 independent LSB-first bitstreams. All 4 bitbuffers refill and look up the same **4 KiB L1-resident LUT** (`2048 x uint16_t`, `{len:8, sym:8}`) in parallel with zero data-dependent branches.
- **Compact headers for PLE (`DF11_FLAG_U8_SLENS`):** When `row_len <= 512` (including `Qwen4`'s `dim=128`), each lane holds at most `128 * 11 = 1,408` bits (`176` bytes `<= 255`), so stream lengths pack into 4 bytes instead of 8 - saving **610 MiB** on `Qwen4`'s 160M-row table.
- **Direct F32 fusion:** On uncached reads, `decode_row_f32` shifts reconstructed BF16 directly into IEEE-754 F32 (`(uint32_t) bf16 << 16`) with optional scaling in one register pass.

---

## 5. Tools & Step-by-Step Recipes

Two interchangeable, wire-compatible tools ship in ArifiLabs `llama.cpp`:
1. **`llama-df11` (Native C++ multi-threaded CLI - recommended for multi-GB shards):** built directly in `bin/llama-df11(.exe)` (`tools/df11/df11-tool.cpp`). Uses `< 256 MiB` RAM regardless of file size.
2. **`scripts/df11_ple_codec.py` (Zero-torch Python CLI - `numpy` + `gguf-py` only):** great for quick inspection and small-tensor scripting.

### Step 1: Inspect any BF16 GGUF (exact entropy & savings before encoding)
```bash
./llama-df11 inspect /path/to/Qwen4-35B-A3B-BF16-00003-of-00003.gguf
```

### Step 2: Encode a BF16 PLE shard to `.df11` (streaming, low-RAM, multi-threaded)
```bash
./llama-df11 encode \
  /path/to/Qwen4-35B-A3B-BF16-00003-of-00003.gguf \
  per_layer_token_embd.weight \
  Qwen4-35B-A3B-PLE-BF16.df11
```

### Step 3: Verify 100% bit-exactness (`0` bit error) and benchmark single-core speed
```bash
./llama-df11 verify Qwen4-35B-A3B-PLE-BF16.df11 /path/to/Qwen4-35B-A3B-BF16-00003-of-00003.gguf per_layer_token_embd.weight
./llama-df11 bench  Qwen4-35B-A3B-PLE-BF16.df11 100000
```

### Step 4: Run `llama-server` with `--ple-df11` (zero environment variables!)
```bash
./llama-server \
  -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf \
  --shard Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf,mtp-Qwen4-35B-A3B-exps-IQ4_NL.gguf \
  --lazy-mode on \
  --ple-df11 Qwen4-35B-A3B-PLE-BF16.df11 \
  -md dmtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dmtp \
  -dev Vulkan0 -ngl 999 -fa on -c 131072 --qsa-photon --qsa-photon-topk 512
```
*(When `--ple-df11` is active, `qwen4exp` validates the row/dim shape and decodes every PLE lookup directly from the memory-mapped `.df11` sidecar into the 4-way RAM hot-row cache - never faulting a single page of the GGUF PLE table.)*

---

## 6. Hugging Face Publishing Recipe (For Ready-Made `.df11` Sidecars)

Whenever publishing a pre-compressed `.df11` PLE sidecar to `https://huggingface.co/ArifiLabs/<Model>-PLE-DF11`:
1. Generate the `.df11` file with `llama-df11 encode` and confirm `[PASS] Bit-exact 0-error verification` via `llama-df11 verify`.
2. Compute `SHA256SUMS.txt` covering the `.df11` file and bundled `df11_ple_codec.py`.
3. Include a `README.md` model card citing:
   - The exact upstream BF16 source repo and license (e.g., Apache-2.0 / Qwen / NVIDIA Open Model Agreement)
   - DFloat11 (`arXiv:2504.11651`) algorithmic reference
   - Exact raw BF16 vs `.df11` byte sizes, compression `%`, and `llama-df11 verify` / `bench` receipts
   - Exact copy-paste `llama-server --ple-df11 ...` command and link to `https://arifilabs.com/llama-cpp/`.
