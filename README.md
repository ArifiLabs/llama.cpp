<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-hero.png" alt="ArifiLabs llama.cpp v1.2.7: 37.70 tok/s Speculative Decode at ~1M Context, 47/47 Star Sweeps Verified 2K to 1M with Standardized PPL/KLD Quality, 2.10x Shared Voice Kernels and Sub-Second 982 ms Voice TTFA on Mini-PC and Laptop iGPUs" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-f07d22" alt="License: MITNC-1.0" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan%20For%20All-0ea5e9" alt="Portable Vulkan For All" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
  <img src="https://img.shields.io/badge/Benchmarks-280%20Cells%20%7C%2012%20Families%20%7C%2076%2F76%20Wins-22c55e" alt="280 Cells | 12 Families | 76/76 Wins" />
  <img src="https://img.shields.io/badge/Policy-100%25%20End--to--End%20llama--server-f97316" alt="100% End-to-End llama-server" />
  <a href="https://arifilabs.com/llama-cpp/"><img src="https://img.shields.io/badge/Interactive%20Hub-arifilabs.com%2Fllama--cpp-ff7a00" alt="Interactive Model Lab" /></a>
  <a href="https://github.com/ArifiLabs/llama-voice.cpp"><img src="https://img.shields.io/badge/Companion-llama--voice.cpp%20v0.6.0-a855f7" alt="llama-voice.cpp v0.6.0" /></a>
  <a href="https://huggingface.co/ArifiLabs"><img src="https://img.shields.io/badge/Hugging%20Face-ArifiLabs-f59e0b" alt="Hugging Face ArifiLabs" /></a>
</p>

---

## Fast Local AI on Built-In Graphics (Mini-PCs & Laptops)

**ArifiLabs `llama.cpp`** is a portable Vulkan build of `llama.cpp` engineered for **consumer mini-PCs and laptops with built-in integrated graphics (iGPUs)** across Windows and Linux: **no discrete GPU, zero CUDA or ROCm lock-in, and zero manual environment variables**. Verified end-to-end on **AMD Radeon 890M** (Windows 11) and **AMD Radeon 780M** (Linux Mesa RADV) across **12 model families (3B to 763B)** from everyday `2K` prompts up to **`~1M` tokens**, with standardized WikiText-2 `PPL`/`KLD`/`Top-1%` quality checks and **`5/5 + 7747`** needle recall on every long-context test.

> **Interactive Model Lab & Weights:** Explore live `2K -> 1M` charts, quality receipts, and 43 engine capabilities at **[arifilabs.com/llama-cpp](https://arifilabs.com/llama-cpp/)** and **[arifilabs.com/llama-cpp/benchmarks](https://arifilabs.com/llama-cpp/benchmarks/)**. Grab our verified GGUF drafters and quants on **[huggingface.co/ArifiLabs](https://huggingface.co/ArifiLabs)**, or pair directly with **[ArifiLabs/llama-voice.cpp](https://github.com/ArifiLabs/llama-voice.cpp)** (sharing the exact same Vulkan kernel stack).

### At-a-Glance Scorecard: Everyday `2K` Speed vs Long-Context Scaling (`v1.2.7`, `0` Env Vars)

| What You Want to Run | Recommended Setup | RAM Tier | Everyday `2K` Speed | High-Context Scaling (`5/5 + 7747` Recall) | Quality Gate (`KLD` / `Top-1%`) |
|---|---|---:|---|---|---|
| **Best Overall Flagship (Up to ~1M)** | `Qwen4-35B-A3B` (`Dondon D-Q3_K_S` + `DFlash2`) | **32 GB+** | **`87.5 tok/s`** peak · `47.2` code · `652.8` prefill | `128K` **`36.2 tok/s`** · `234K` **`39.1`** · `944K (~1M)` **`32.0 tok/s`** (`22.9 GiB`, `-1.4 GiB`) | **`0.0170` / `94.88%`** |
| **Fastest ~1M Decode & Prefill** | `Qwen4-35B-A3B` (`UD-IQ3_S` + `DFlash2`) | **32 GB+** | **`92.4 tok/s`** peak · `52.2` code *(PHOTON-512)* | `64K` **`42.1`** · **`944K (~1M)` `37.70 tok/s` (`+91.9%` vs `v1.2.5`)** · `579.4` prefill *(PHOTON-512)* | `0.0190` / `93.80%` |
| **16 GB Laptop Fast Coding & 128K** | `Nemotron-3.5-Bolt-E4B` (`IQ4_NL` + `DFlash`) | **16 GB** | **`60.9 tok/s`** peak · `53.2` code · **`1,259` prefill** | `32K` **`37.7 tok/s`** · `128K` **`25.4 tok/s` (`+24.8%`)** in **`4.02 GiB`** VRAM | `0.0878` / `87.99%` |
| **16 GB Laptop Near-Lossless 4B** | `Qwen3.5-4B` (`Q5_K_M`, built-in `MTP`) | **16 GB** | **`50.6 tok/s`** peak · `41.5` code · `979.6` prefill | `64K` `31.5 tok/s` · **`128K` `37.0 tok/s` (`+20.0%`)** in **`4.49 GiB`** VRAM | **`0.0081` / `95.22%`** |
| **Compact 26B Looped MoE (246K)** | `Inkling-2-Mini` (`GSQ-RCO IQ3_S` + `DFlash2`) | **16 GB** | **`51.5 tok/s`** peak · **`40.4` code (`+44.4%`)** | `32K` **`38.3`** · `128K` **`30.0 (+19.4%)`** · **`246K` `23.6 tok/s`** in `13.1 GiB` | `PPL 8.40` *(NVFP4 `94.53%`)* |
| **Zero-Drafter Native NVFP4 (40B)** | `Flint-v1.1` (`NVFP4` Plain, zero drafter) | **32 GB** | **`40.1 tok/s`** peak · `39.8` code · `786.8` prefill | `64K` **`31.5 (+4.5%)`** · `128K` **`25.2 (+5.1%)`** · **`221K` `19.6 tok/s`** | `100%` CPU Token Parity |
| **Frontier Giant MoE (763B / 460B)** | `DeepSeek-V4.1 763B` (`DSpark`) · `GLM-5.3 460B` | **64+ GB** | `763B` **`13.2`** peak · `460B` **`13.2`** peak | **`763B @ 64K` `7.70 tok/s` (`92.3%` acc, `-43%` KV)** · **`460B @ 64K` `7.23 tok/s`** | `5/5 + 7747` Exact |
| **Linux 780M iGPU + Local Voice** | `Qwen4 Dondon` + `llama-voice.cpp v0.6.0` | **32-48 GB** | `11K` **`439.6 tok/s`** prefill · **`32.4 tok/s`** (`+11.5%`) | **`982 ms` sub-second live Jarvis voice TTFA** · `Reverb 14.87x RT` (`2.10x` kernel) · `OmniVoice 5.83x RT` (`1.80x`) | `11,068/11,068` RADV TBO · `0` resets |

### 2-Command Quickstart (Download & Run, Zero Env Vars)

1. Grab the self-contained Windows x64 ZIP (static BoringSSL built in, zero missing DLLs) or Linux x64 tar.gz from **[GitHub Releases](https://github.com/ArifiLabs/llama.cpp/releases)** and extract it.
2. Start the OpenAI-compatible server on your built-in iGPU:

```bash
# 32 GB+ Mini-PC / Laptop (Qwen4-35B Dondon + DFlash2: 87.5 tok/s 2K peak, 32.0 tok/s at ~1M, KLD 0.0170)
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf -md dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 --lazy-mode on --kv-grow --kv-tail 256 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 1024 -c 131072
```

*On a **16 GB laptop**, swap `-m` to `Qwen4-35B-A3B-dondon-IQ2_XXS.gguf` (`8.95 GiB` VRAM with `-ot token_embd.weight=CPU --kv-tail 128`) or run `Qwen3.5-4B-Q5_K_M.gguf` (`4.49 GiB` at `128K`, zero separate drafter needed).*

<p align="center">
  <img src="./docs/arifi/assets/v127-how-it-works.png" alt="How ArifiLabs llama.cpp v1.2.7 Works: 32-Weight DP4A MMVQ and Single-SG Tuning, Unified MoE-Aware AutoConf Across 7 Drafters, Adaptive Zero-Copy Draft Vocab Cap, Fused Residual ADD+RMS_NORM+Q8, and Shared Vulkan TTS Hot-Shape Kernels" width="100%" />
</p>

<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-x-card.png" alt="ArifiLabs llama.cpp v1.2.7 Visual Scorecard: All 12 Families Verified End-to-End 2K to 1M on Radeon 890M and 780M iGPUs with Standardized PPL/KLD Quality" width="100%" />
</p>

---

## What's New Since `v1.2.5` (`v1.2.6` + `v1.2.6.1` + 31 Gated `v1.2.7` Commits)

### New in `v1.2.7` (31 Gated Commits Above `v1.2.6`)
- **Faster Quantized Math Across 13 Formats:** Upgraded `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `NVFP4`, `MXFP4`, `Q4_0/Q4_1`, `Q5_0/Q5_1`, `Q3_K`, `Q4_K`, `Q5_K`, and `Q6_K` mat-vec shaders to 32-weight DP4A inner loops, 16-lane subrows, 128-bit vector loads, single-subgroup column splitting (`-4% to -24%`), and fused gate/up width caps (auto-guarded for Linux Mesa RADV `wave64`).
- **One Smart Controller Across All 7 Speculative Drafters:** Unified `DFlash2`, `DSpark`, `DFly2`, `D-MTP`, `DFlash`, `DSpine`, and `LiliCorr` onto one MoE-aware online acceptance controller with zero-streak backoff (`+25% to +63%` `DSpark`, `+12% to +29%` `Hy4-220B`, `-33.5%` boot on `GLM-5.3 3.0-bit`).
- **Adaptive Zero-Copy Draft Vocab Cap & `4 GiB` Dense Mask Guard:** Caps speculative draft `lm_head` to the hot 64K BPE prefix while expanding instantaneously to full vocabulary on the first CJK or extended token (zero quality drop).
- **Single-Pass Residual `ADD + RMS_NORM + MUL -> Q8_1_X4`:** Collapses three memory passes into one Vulkan dispatch across both LLMs and neural voice models (`-23% to -36%` norm+add time on `OmniVoice Q5_0`, bit-exact).
- **Sharper Long-Context Retrieval & Faster Indexer:** Added hybrid max-head + mean-head retrieval scoring for PHOTON v2 (`0/5 -> 5/5` recall at `6%` open), vectorized `--kv-tail` attention, `2.98 TFLOPS` `FLAT_TH` indexer (`>= 9` tokens on RADV `wave64`), and `D-MTP` PHOTON inheritance.
- **Shared Neural Voice Vulkan Hot-Shape Kernels (`llama-voice.cpp`):** Wave-quantization and trailing N-tile padding step-down deliver **`2.10x` faster `Reverb-TTS Q8_0`** (`14.87x RT`) and **`1.80x` faster `OmniVoice Q5_0`** (`5.83x RT`, bit-exact `corr=1.000000`) on 12-CU Radeon 780M; 3D `ROPE+RESHAPE+SET_ROWS` fusion removes `360` dispatches/frame on `Breeze-TTS-2` (`47.80 ms/frame`); live Jarvis voice broke sub-second at **`982 ms` TTFA**.
- **First-to-Vulkan `Sophon-Realtime-v2-29B`, `--moe-k` Norm Rescue, `2.83x` Faster KV-Zero & `-12.7 s` Giant-MoE Startup:** Added `--moe-k N` routing norm correction (`-2.14` PPL rescue at `k=4`), removed redundant `-md` double warm-fill (`-67.5 GB` NVMe reads on `GLM-5.3`), batched `vkCmdFillBuffer` (`2.83x`), and fixed redundant 1-token `<think>` prefill splits (`+9.8% to +20%` Qwen4 prefill).

### Also Rolled In Since `v1.2.5` (`v1.2.6` + `v1.2.6.1`)
- **`v1.2.6.1` Fixes (`cfb842119e`, `783a97a8ed`):** Fixed in-file bundled NextN MTP GGUF loading (`expected 41, got 40` on `Dondon Qwen4`, thanks to `@lightning0sun`) and switched Windows release archives to **static BoringSSL** with a clean-PATH CI smoke test (eliminating missing `libssl-3-x64.dll` errors).
- **`v1.2.6` 1M-Context & Giant-MoE Foundation:** Added QSA-2048 union-sparse prefill (`HT=6144`), `HSK>=512` `FA_COOPMAT1` (`-2.00 GiB` Nemotron VRAM), universal draft compute VRAM reclaim (`-0.86 to -2.82 GiB`), shared mixed-quant MoE-pool scratch aliasing (`+5.19 GiB` GLM / `+6.03 GiB` DeepSeek-763B) with default `0`-VRAM CPU lookahead, and `103 GiB` lazy Engram standby trim (`512 MiB` budget) unlocking `763B` at `64K` with flat OS RAM.

---

## What We Tested and Rejected (Zero Quality Loss & Zero Regressions)

Speed tricks that degrade output quality or regress another iGPU driver do not ship:
1. **Unbounded large workgroup `MMVQ` at `n=6` on 12-CU Radeon 780M RADV:** Caught a **`2.01x` regression** on `Breeze-TTS-2 Dual-CFG` (`84.0 -> 168.8 us`) because 6 columns split into two weight-read passes. Rejected unbounded width; capped to `<= 4` columns, recovering `2.0x` (`87.6 us`, `47.80 ms/frame`) while keeping the `-15.1%` `n=3` win.
2. **Dense `IQ2_XS` DP4A `MMVQ` on Linux Mesa RADV `wave64`:** Measured a **`+37.8%` dense regression at `n=5`** even though MoE gained `1.12x to 1.40x`. Held dense `IQ2_XS` off default on RADV and enabled MoE-only.
3. **Unconditional `FLAT_TH` indexer at `n <= 8` on RADV `wave64`:** Measured `+1.5% to +8.9%` slowdown at `n=6..8`. Gated `FLAT_TH` strictly to `n >= 9` on RADV `wave64`.
4. **Mean-only PHOTON v2 scoring at aggressive `6%` open:** Dropped needle recall to **`0/5`** by averaging out retrieval heads. Replaced with hybrid max-head + mean-head scoring (`5/5 + 7747` restored).
5. **Static `64K` draft vocabulary truncation:** Broke non-Latin / CJK acceptance. Replaced with adaptive zero-copy auto-expansion on the first extended token.
6. **Raw 2-bit / 4-bit KV without FP16 recency protection:** Caused perplexity drift and `Nanbeige 128K` 2-bit V collapse. Solved via pinned 8-sink + `--kv-tail 256` FP16 shadow ring.
7. **2K-only (`1/7`) "Recommended" Stars:** Automated Star guard rejects any partial config; every Star below passed full-spectrum `2K -> 1M` sweeps plus WikiText-2 `PPL`/`KLD`/`Top-1%`.

---

## Copy-Paste Launch Recipes (`v1.2.7` · Zero Manual Env Vars)

### 1. Qwen4-35B-A3B ~1M Real-Text Context (`37.70 tok/s` Decode at `944K`, `24.3 GiB` VRAM)
```bash
# Native QSA (fastest 1M decode): 2K 91.8 peak / 50.0 code | 64K 42.1 | 472K 36.9 | 944K (~1M): 524.6 pp / 37.70 tok/s (5/5 + 7747)
# Add --qsa-photon --qsa-photon-topk 512 for 2K 92.4 peak / 52.2 code and 579.4 tok/s ~1M prefill (+10.4% PP)
llama-server -m Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --lazy-mode on --kv-grow --kv-tail 256 --cache-disk-dir ./kv-cache --cache-disk-mib 32768 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 1024 -c 966656
```

### 2. Linux Radeon 780M RADV `wave64` Daily Driver + `llama-voice.cpp v0.6.0`
```bash
# SER7 780M Linux (Mesa RADV wave64, 0 resets, 0 env vars): 11K 439.6 pp / 32.43 tok/s (+11.5%), 192/196 HA, 982 ms live voice TTFA
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -ot token_embd.weight=CPU --lazy-mode on --kv-grow --kv-tail 256 \
  --qsa-photon --qsa-photon-topk 512 --reasoning-auto tools \
  --cache-ram 0 --cache-disk-dir ./kv-cache --cache-disk-mib 8192 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 1024 -ub 1024 -c 65536
```

### 3. Giant MoEs: DeepSeek-V4.1 763B (`64K` `7.70 tok/s`) & GLM-5.3 460B (`64K` `7.23 tok/s`)
```bash
# DeepSeek-V4.1 763B (231.7 GiB NVMe + 103 GiB Engram): 2K 13.15 peak | 64K 7.70 tok/s (+7.7%, 92.3% acc, -43% KV, 5/5 + 7747)
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 4 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 512 -c 65536

# GLM-5.3 460B (Maya or 109.4 GB 3.0-bit NVMe): +5.19 GiB shared pool, -12.7s startup, 64K 7.23 / 6.45 tok/s (5/5 + 7747)
llama-server -m GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf \
  -md GLM-5.3-Flash-DFlash2-r0831-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --fit off -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 65536
```

### 4. Ornith-1.5-35B (`256K` `24.27 tok/s`), Inkling-2-Mini (`246K` `23.59 tok/s`) & 16 GB Laptops
```bash
# Ornith-1.5-35B Q4_K_M + DFlash2: 2K 51.2 code / 867 pp | 128K 33.62 (+23.9%) | 256K 24.27 tok/s (5/5 + 7747)
llama-server -m Ornith-1.5-35B-Q4_K_M.gguf -md Ornith-1.5-35B-DFlash2-Q4_K_M.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 15 --photon-open 0.25 --kv-tail 256 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -ub 1024 -c 262144

# Inkling-2-Mini GSQ-RCO-IQ3_S + DFlash2 (13.1 GiB @ 246K): 2K 40.4 code (+44.4%) | 128K 30.0 | 246K 23.59 tok/s
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf -md IncoAI-DFlash2-b12843-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 5 --spec-draft-p-min 0.50 --kv-tail 256 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 2048 -c 262144

# Nemotron-3.5-Bolt-E4B IQ4_NL + DFlash (4.02 GiB @ 128K): 2K 1,259 pp / 53.2 code | 32K 37.7 | 128K 25.40 tok/s
llama-server -m Nemotron-3.5-Bolt-E4B-IQ4_NL-ser7recipe.gguf -md Nemotron-3.5-Bolt-E4B-DFlash-Q8_0.gguf \
  --spec-type draft-dflash --spec-draft-n-max 3 --override-kv gemma4.context_length=int:131072 \
  --photon-open 0.25 --kv-tail 256 -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -ub 1024 -c 131072
```

---

## Complete 12-Family `v1.2.7` End-to-End `llama-server` Scoreboard (`47/47` Star Sweeps, `0` Regressions)

> **Radical Transparency:** Every number below is **100% end-to-end `llama-server`** in **`tok/s`** with **`0` manual env vars**, `temperature=0`, `seed=42`, standardized WikiText-2 `PPL`/`KLD`/`Top-1%`, and **`5/5 + 7747`** needle recall on every long-context test. Tested on **AMD Radeon 890M** (Minisforum AI X1 Pro-470, Windows 11) and **AMD Radeon 780M** (Beelink SER7 Pro, CachyOS Linux Mesa RADV `wave64`).

| Model Family & Star Quant | Mode / Drafter | `2K` Coding (`tok/s`) | `2K` Peak (`tok/s`) | `2K` Prefill (`tok/s`) | Quality (`PPL` / `KLD` / `Top-1%`) | Full-Spectrum `32K -> 1M` Receipts (`5/5 + 7747`) |
|---|---|---:|---:|---:|---|---|
| **Qwen4-35B-A3B** (`UD-IQ3_S` Native) | `DFlash2 Q8_0` + `--kv-tail 256` | **50.02** | **91.82** | **653.56** | `7.56` / `0.0190` / `93.80%` | `32K 43.72` · `64K 42.11 (+31.2%)` · `472K 36.94 (+6.4%)` · **`944K (~1M) 37.70 tok/s (+12.0%, 524.6 pp)`** |
| **Qwen4-35B-A3B** (`UD-IQ3_S` `PHOTON-512`) | `DFlash2 Q8_0` + `PHOTON-512` | **52.17** | **92.40** | **626.77** | `7.56` / `0.0190` / `93.80%` | `64K 685.4 pp` · `234K 669.8 pp / 34.95` · **`944K 579.4 pp` (1M PP record)** |
| **Qwen4-35B-A3B** (`Dondon D-Q3_K_S`) | `DFlash2 Q8_0` + `--kv-tail 256` | **47.24** | **87.45** | **652.76** | **`7.53` / `0.0170` / `94.88%`** | `128K 36.23 (+7.9%)` · `234K 39.09` · `944K 32.02 (22.9 GiB)` · SER7 `11K 439.6 pp / 32.43` |
| **DeepSeek-V4.1-Flash 763B** (`IQ2_XXS` NVMe) | Auto Pool + `DSpark` | **8.41** | **13.15** | **44.14** | `5/5+7747` *(763B)* | `32K 6.83` · **`64K 7.70 tok/s (+7.7%, 92.3% acc, -43% KV)`** |
| **GLM-5.3-Flash 460B** (`Maya` / `3.0-bit` NVMe) | `0-KV DFly2` · `DFlash2` | **8.86** / **8.01** | **13.21** / **12.92** | **94.46** | `5/5+7747` *(460B)* | `32K 8.38 / 8.19 (+16.2%)` · **`64K 7.23 (+8.2%)` / `3.0-bit 6.45`** |
| **Tencent Hy4-Flash 220B** (`IQ2_S`) | `O(1)` `0-KV DFly2` | **12.10** | **14.67** | **99.56** | `5/5+7747` *(220B)* | `32K 9.78` · **`64K 10.35 tok/s (+23.4%)`** |
| **Qwen3.8-Flash-Next 125B** (`IQ3_S`) | `DFlash2 Q8_0` | **32.75** *(+25.4%)* | **36.53** | **262.80** | `2.23` / `0.0445` / `94.39%` | `64K 29.42` · **`128K 26.47 tok/s (+4.1%, 257.6 pp)`** |
| **Ornith-1.5-35B-A3B** (`Q4_K_M`) | `DFlash2 Q4_K_M` (`AutoConf`) | **51.20** | **85.90** | **867.07** | `8.91` / `0.0251` / `93.58%` | `64K 34.30` · **`128K 33.62 (+23.9%)`** · **`256K 24.27 tok/s (+2.8%, +6.3% pp)`** |
| **Flint-v1.1 39.8B** (`Native NVFP4`) | Plain (Zero Drafter + PHOTON v2) | **39.75** | **40.14** | **786.75** | `73.63` / `0.3050` / `85.20%` | `64K 31.53 (+4.5%)` · `128K 25.22 (+5.1%)` · **`221K 19.62 (+4.1%, +7.4% pp)`** |
| **Inkling-2-Mini 26B** (`IQ3_S`) | `DFlash2 Q8_0` + `--kv-tail 256` | **40.38** *(+44.4%)* | **51.46** | **377.56** | `8.40` *(NVFP4 `0.0140` / `94.53%`)* | `32K 38.33` · **`128K 30.04 (+19.4%)`** · **`246K 23.59 (+17.1%, 13.1 GiB)`** |
| **Qwen3.8-27B Dense** (`IQ3_S` / `UD-Q3_K_XL`) | `DSpine` / `DFlash2` | **18.46** | **42.46** | **175.41** | `7.53` / `0.0555` / `89.75%` *(XL `90.39%`)* | `32K 19.41` · `64K 17.63` · **`128K 14.84 tok/s (+18.1%)`** |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL`) | `DFlash Q8_0` (`HSK>=512` `CM1`) | **53.22** | **60.93** | **1,258.99** | `179.28` / `0.0878` / `87.99%` | `32K 37.70 (+15.0%)` · `64K 28.96` · **`128K 25.40 (+24.8%, 4.02 GiB)`** |
| **Qwen3.5-4B** (`Q5_K_M`) | Built-in `MTP` + PHOTON v2 | **41.48** | **50.63** | **979.60** | `11.07` / **`0.0081` / `95.22%`** | `64K 31.52` · **`128K 37.00 tok/s (+20.0%, 4.49 GiB)`** |
| **Nanbeige4.3-3B** (`Q4_K_M`, 2x-Looped) | `DFlash2 Q8_0` + `--kv-tail 256` | **40.90** *(+9.2%)* | **44.27** | **588.56** | `45.68` / `0.0960` / `88.68%` | `64K 17.67` · `128K 13.04` (`8.4 GiB`, `5/5 + 7747`) |

---

## Building from Source (Windows & Linux)

### Windows x64 (Vulkan · MSVC/Clang + Ninja + Static BoringSSL)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_BORINGSSL=ON
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j
```

### Linux x64 (Vulkan · GCC/Clang + Ninja + Vulkan SDK)
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j$(nproc)
```

---

## Engineering Docs, Research Credits & Links
- **[Verified Settled Performance (`v1.2.7`)](./docs/arifi/PERFORMANCE.md)** · **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)** · **[Platforms & Portability](./docs/arifi/PLATFORMS.md)**
- **[Flint 1.1 NVFP4 Benchmark](./docs/arifi/FLINT-V11-BENCHMARK.md)** · **[0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16 to 32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)** · **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)** · **[Engineering Decisions](./docs/arifi/DECISIONS.md)**
- **Interactive Model Lab:** https://arifilabs.com/llama-cpp/ · **Weights & Drafters:** https://huggingface.co/ArifiLabs · **Companion Voice Engine:** https://github.com/ArifiLabs/llama-voice.cpp
- **Research Credits:** [FlashAttention-2 (2307.08691)](https://arxiv.org/abs/2307.08691) · [StreamingLLM Attention Sinks (2309.17453)](https://arxiv.org/abs/2309.17453) · [Native Sparse Attention (2502.11089)](https://arxiv.org/abs/2502.11089) · [Speculative Decoding (2211.17192)](https://arxiv.org/abs/2211.17192) · [DFlash Block Diffusion Drafting (2602.06036)](https://arxiv.org/abs/2602.06036) · [Dynamic MoE Routing Norms (2612.13386)](https://arxiv.org/abs/2612.13386) · Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (unmodified upstream base remains MIT; Arifi Labs work is under the MITNC-1.0 License, see [`LICENSE`](./LICENSE) and [`LICENSE-MITNC`](./LICENSE-MITNC)).

## License

**MITNC-1.0 License** (`SPDX: LicenseRef-MITNC-1.0`) applies to all Arifi Labs additions, modifications, Vulkan/CPU kernels, drafters, scripts, benchmarks, and documentation (see [`LICENSE`](./LICENSE) and [`LICENSE-MITNC`](./LICENSE-MITNC)). Unmodified upstream base code from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) remains under the upstream MIT License (preserved verbatim in [`LICENSE`](./LICENSE)).

> Arifi Labs work is licensed under the **MITNC-1.0 License** (MIT + No Claude). It is standard MIT for everyone else (free to use, modify, and ship commercially), with a single exclusion preventing Anthropic / Claude from scraping, training on, or using our work due to Anthropic's practices. Corporate or enterprise teams whose compliance scanners flag `LicenseRef-MITNC-1.0` are welcome to reach out to Arifi Labs (`angelo.arifi@arifilabs.com`) for written confirmation or permission.
