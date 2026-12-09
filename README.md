<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-hero.png" alt="ArifiLabs llama.cpp v1.2.4: Native Vulkan 1M Context, 2-Bit IQ2_NL KV, PHOTON v2 Convex Hull Sparse Prefill, NVFP4 Weight-Scale Fold & Self-Healing Pipeline Cache on Integrated GPUs" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan%20For%20All-0ea5e9" alt="Portable Vulkan For All" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
  <img src="https://img.shields.io/badge/Benchmarks-64%20Configs%20%7C%2076%2F76%20Wins-22c55e" alt="64 Configs | 76/76 Wins" />
  <img src="https://img.shields.io/badge/Policy-100%25%20End--to--End%20llama--server-f97316" alt="100% End-to-End llama-server" />
  <a href="https://arifilabs.com/llama-cpp/"><img src="https://img.shields.io/badge/Interactive%20Hub-arifilabs.com%2Fllama--cpp-ff7a00" alt="Interactive Model Lab" /></a>
  <a href="https://huggingface.co/ArifiLabs"><img src="https://img.shields.io/badge/Hugging%20Face-ArifiLabs-f59e0b" alt="Hugging Face ArifiLabs" /></a>
</p>

<p align="center">
  <img src="./docs/arifi/assets/v124-how-it-works.png" alt="How ArifiLabs llama.cpp v1.2.4 Works: 4 Visual Upgrades (1M Sparse Decode, 2-Bit KV, PHOTON v2 Prefill, Fused 4-Bit & Self-Healing Cache)" width="100%" />
</p>

---

## The 10-Second Version (`v1.2.4`)

**Meet Brother Llama (our Vulkan-first local AI engine built on `llama.cpp`):** Run **4B to 763B frontier models and up to 1,000,000 tokens of real context** right on a mini-PC or laptop's built-in GPU across Windows and Linux, with **no discrete GPU required, zero CUDA/ROCm lock-in, and zero manual env vars**.

> Explore interactive `2K -> 1M` curves, 6 live animated architecture demos, and all 27 capabilities on **[arifilabs.com/llama-cpp](https://arifilabs.com/llama-cpp/)** (or inspect raw receipts at **[arifilabs.com/llama-cpp/benchmarks](https://arifilabs.com/llama-cpp/benchmarks/)**).

- **1M-Context Native Sparse Attention Unleashed (`2.31x` Faster Decode, `-2.02 GiB` Less VRAM)**
  - Fast decode `LIGHTNING_INDEXER` (WMMA `K@Q^T` + 4-lane vec: up to `9.14x` microbench speedup) + direct-indexed `I32` sparse `TOP_K_MASK -> FLASH_ATTN_EXT` (`-2.02 GiB` / `-47.0%` 1M compute buffer VRAM).
  - **`Qwen4-35B-A3B` `944K (~1M)` (FULL native `top_k=2048`):** **`20.19 tok/s` decode (`2.31x` vs `v1.2.3`'s clamped `8.75 tok/s`!)**, **`395.75 tok/s` prefill (`+10.8%`, `-5m 07s`)**, zero OOM (matches `v1.2.3`'s exact same `4/5` 50%-midpoint boundary, zero recall loss from `IQ2_NL`).
  - **`Qwen4-35B-A3B` `472K` (FULL native `top_k=2048`):** **`22.35 tok/s` decode (`1.75x` vs `12.74`)**, **`5/5 + 7747` exact** · **`234K`:** **`22.50 tok/s` decode (`+33.0%`)**, `470.0 tok/s` prefill, **`5/5 + 7747` exact**.
- **Native 2-Bit Gaussian Lloyd-Max KV (`IQ2_NL`) + PHOTON v2 Convex Hull Sparse Prefill (`-78.1%` KV, `2.23x` Prefill)**
  - `GGML_TYPE_IQ2_NL` (`2.50 b/v`, automatic Hadamard rotation, `1.85x` lower quant error & `3.67x` lower dot error than `q2_0`) + fused `dequant_iq4_nl_transpose` (`+23.1%` 32K prefill). `-ctk iq4_nl -ctv iq2_nl` cuts KV VRAM **`-78.12%` vs `F16`**.
  - **PHOTON v2 Convex Hull Sparse Prefill (`--photon-open 0.15`):** Exact interval-arithmetic KV block bounds punched directly into `mask_opt_buf` (zero FA shader edits, unlocks `HSK=256/512`):
    - **`Flint-v1.1-NVFP4` `221K` (X1 890M):** **`111.6 -> 249.2 tok/s` prefill (`2.23x`, `33.0 min -> 14.8 min`, `-18m 12s` saved!)**, `13.0 tok/s` decode, **`5/5 + 7747` exact**.
    - **`Flint-v1.1-NVFP4` `128K` (X1 890M):** **`190.3 -> 388.5 tok/s` prefill (`2.04x`, `-4m 54s`)**, **`19.3 tok/s` decode (`+30.9%` vs F16)**, **`5/5 + 7747` exact**.
    - **`Ornith-1.5-35B` `64K` (`590.2 tok/s` prefill, `+55.8%`)** & **`Qwen3.5-4B` `64K` (`683.9 tok/s` prefill, `18.8 tok/s` decode `+27%`)**, both **`5/5 + 7747` exact**.
    - **SER7 Linux RADV `780M` `50K` `Flint-v1.1-NVFP4`:** **`281.6 -> 462.6 tok/s` prefill (`+64.25%` stacked with NVFP4 fold, `-69.4 s`)**, **`5/5 + 7747` exact**, `418.8 MiB` KV (`-78.12%`).
- **NVFP4 / `F8_E4M3` Epilogue Weight-Scale Fold + Self-Healing Vulkan Cache + Async NVMe Prefix Cache**
  - **NVFP4/F8 `weight_scale` fold in `mul_mm.comp` + `gather_wide`:** Eliminates `6+ GB` DRAM round-trip per 512-token prefill -> **`+11.30%` `512-tok prefill` (`705.2 tok/s`) / `+6.08%` `2K prefill` (`675.7` grand)** on X1 `Flint-v1.1-NVFP4`, **`+14.17%` `512-tok prefill` (`407.8 tok/s`) / `+12.69%` `2K prefill` (`396.2 tok/s`)** on SER7 Linux RADV, **`+4.81%` `2K prefill`** on `Inkling-2-Mini-NVFP4` (`100%` bit-exact greedy SHA-256 on both rigs).
  - **Self-Healing Vulkan Pipeline Cache + `O(1)` `SOLVE_TRI` + Startup Pre-Warm:** Cache drops **`73x` (`270.35 MB + 385 MB .tmp -> 3.55 MiB`, `0` `.tmp`)**, startup **`-6.07 s`**, cold Turn-1 TTFT **`6.7x` faster on Qwen4 DFlash2 (`3,819 -> 566.7 ms`, `46.90 tok/s` NEW X1 coding record!)** and **`11.3x` faster on Qwen4 D-MTP (`7,916 -> 697.6 ms`)**.
  - **Async NVMe `.akvc` Prefix Cache (`--cache-disk-dir`):** Non-blocking FIFO background writer cuts end-of-request stall **`14.1x` (`961.1 -> 68.2 ms`)** on X1 and delivers **`214.6x` restart TTFT (`92.06 s -> 0.429 s` at `2.05 GB/s`, bit-exact SHA, `0` `.tmp` on `SIGTERM`)** on SER7 32K Qwen4.
  - **Qwen4 QSA Speculative Polish + 13 Upstream Fixes (`b13004..b13085`):** Fixes QSA `--spec-chain` crash (`3/3` bit-exact SHA, `5/5 + 7747` on 4K QSA at `39.68 tok/s`), adds `kv_only` QSA fast-path & dead MTP row crop (`+1.81%` D-MTP ceil), plus 13 cherry-picked upstream `ggml-org/llama.cpp` fixes.

<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-x-card.png" alt="ArifiLabs llama.cpp Visual Scorecard: End-to-End llama-server on Radeon 890M and 780M iGPUs" width="100%" />
</p>

---

## What's New in `v1.2.4` (22 Commits Above `v1.2.3-b13004`: 9 Engine + 13 Upstream `b13004..b13085`)

- **NVFP4 / `F8_E4M3` Epilogue Weight-Scale Fold & `gather_wide` Unlock (`eccb8e21b9`):**
  - Folds scalar, per-row, per-expert, and per-channel-expert `weight_scale` inside `mul_mm.comp` (`-5.96 GB` to `-6.64 GB` DRAM saved per 512-tok prefill) and unlocks `gather_wide` (`T=9..16`) -> **`+11.30%` `512-tok prefill` / `+6.08%` `2K prefill`** on X1 `Flint-v1.1-NVFP4`, **`+14.17%` `512-tok prefill` / `+12.69%` `2K prefill`** on SER7 Linux RADV, **`+4.81%` `2K prefill`** on `Inkling-2-Mini-NVFP4`, **100% bit-exact greedy SHA-256** (opt-out `GGML_ARIFI_MM_FOLD_SCALE=0`).
- **Qwen4 QSA `--spec-chain` Crash Fix, `kv_only` Fast-Path & Dead MTP Row Crop (`d36fdc9b24`):**
  - Fixes QSA `blk.40` `--spec-chain` crash (`3/3` bit-exact SHA with `draft-mtp n=3`), skips unused attention/MoE on `kv_only` QSA MTP prefills, and crops dead MTP rows before 256-expert MoE (`+1.81%` D-MTP ceil, `5/5 + 7747` on 4K QSA at `39.68 tok/s`, `+53.9%` vs plain).
- **Self-Healing Vulkan Pipeline Cache & `O(1)` `SOLVE_TRI` Compile (`0a418ab25e`):**
  - Bulk `seekg + read`, self-healing `64 MiB` cache cap, debounced atomic `MoveFileExA` / `rename` saves, orphan `.tmp` cleanup, and `O(1)` `SOLVE_TRI` compile (`65,536` pipelines verified, `0` diffs). Cuts `Qwen4 + DFlash2` startup **`-6.07 s`**, shrinks cache **`73x` (`270 MB + 385 MB .tmp -> 3.55 MiB`, `0` `.tmp`)**, speeds up cold Turn-1 TTFT **`6.7x` (`566.7 ms`, `46.90 tok/s` NEW X1 record)** and **`11.3x` on D-MTP (`697.6 ms`)**.
- **PHOTON v2 Convex Hull Sparse Prefill & Lux Zero-Breaker (`0004c0e25c`, `cb4cb8b1fd`):**
  - Interval-arithmetic KV block bounds + Hopfield centroids (`max(P_hop, P_hull)`) punched into `mask_opt_buf` (zero FA shader edits, `HSK<=512`, `F8_E4M3`/`IQ4_NL`/`IQ2_NL`) -> **`2.23x` faster `Flint-v1.1` `221K` prefill (`33.0m -> 14.8m`)**, `2.04x` `128K`, `1.56x` `Ornith 64K`, and **`+64.25%` (`462.6 tok/s prefill`) on SER7 `50K` `Flint`** (`5/5 + 7747`).
- **Native 2-Bit Gaussian Lloyd-Max KV (`GGML_TYPE_IQ2_NL`) & Fused `dequant_iq4_nl_transpose` (`308b2f0954`):**
  - `2.50 b/v` KV with automatic Hadamard rotation (`1.85x` lower quant error & `3.67x` lower dot error than `q2_0`) cutting KV VRAM **`-78.12%` vs `F16`** (`K4/V2`), `+23.1%` 32K prefill, `5/5 + 7747` recall through `472K`.
- **1M-Context Fast Decode `LIGHTNING_INDEXER` & Direct-Indexed `I32` Sparse `TOP_K_MASK` (`709427b86d`, `0030b40f46`):**
  - WMMA `K@Q^T` + 4-lane vec decode (`3.87x-9.14x`) + direct `I32` sparse indices (`-2.02 GiB` 1M compute VRAM) unlock **`20.19 tok/s` (`2.31x`) at `944K (~1M)`**, **`22.35 tok/s` (`1.75x`) at `472K`**, and **`22.50 tok/s` (`+33.0%`) at `234K`** with full native `top_k=2048`.
- **Async NVMe `.akvc` Writer & Startup `n=1`/Spec Pre-Warm (`4ad84aba19`):**
  - FIFO background writer (`14.1x` lower stall on X1 `961 -> 68 ms`, `214.6x` SER7 restart TTFT at `2.05 GB/s`, `0` `.tmp` on `SIGTERM`) + startup `n=1` decode pre-warm (`+80.8%` cold Turn-1 `Flint 32K`).
- **13 Cherry-Picked Upstream `ggml-org/llama.cpp` Fixes (`b13004..b13085`):**
  - `#34030`, `#33896`, `#33659`, `#33071`, `#33820`, `#33884`, `#34101`, `#33777`, `#33865`, `#33810`, `#33714`, `#33541`, `#33716`.

---

## Copy-Paste Launch Recipes (`v1.2.4` · Zero Manual Env Vars)

### 1. Qwen4-35B-A3B `2K -> 256K` Speed King + Instant Hard-Restart NVMe Prefix Cache
```bash
# 51.4 tok/s decode @ 128K · 41.4 tok/s decode & 480 tok/s prefill @ 234K · 153.9x TTFT across server restarts (5/5 + 7747 exact)
llama-server -m Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --lazy-mode on --qsa-photon --qsa-photon-topk 512 \
  --cache-disk-dir ./kv-cache --cache-disk-mib 16384 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q4_0 -b 2048 -ub 1024 -c 262144
```

### 2. Qwen4-35B-A3B `512K` to `1M` Real-Text Context on a Mini-PC iGPU (Native `top_k=2048` + `IQ2_NL`)
```bash
# 472K: 22.35 tok/s decode (1.75x, 5/5 + 7747) | 1M (-c 1048576): 20.19 tok/s decode (2.31x), 395.8 tok/s prefill, -2.02 GiB VRAM
llama-server -m Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  --lazy-mode on --cache-disk-dir ./kv-cache --cache-disk-mib 32768 \
  -dev Vulkan0 -ngl 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 1024 -c 524288
```

### 3. DeepSeek-V4.1-Flash-1017 763B (`73.95` plain / `73.34` DFly2 2K prefill · `15.51` DFly2 · `16.13` DSpark · 0 env vars)
```bash
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 8192
```

### 4. Flint-v1.1 39.8B Native `NVFP4` (`221K` `2.23x` PHOTON v2 Hull + `-78.1%` `IQ4_NL/IQ2_NL` KV + `+11.3%/+14.2%` Epilogue Fold)
```bash
# 221K prefill 33.0m -> 14.8m (249.2 tok/s prefill, 5/5 + 7747); SER7 50K 462.6 tok/s prefill (+64.3%); -78.1% KV vs F16
llama-server -m Flint-v1.1-NVFP4.gguf \
  --cache-disk-dir ./kv-cache --photon-open 0.15 \
  -dev Vulkan0 -ngl 999 -np 1 -c 65536 \
  -fa on -ctk iq4_nl -ctv iq2_nl -b 1024 -ub 1024
```

### 5. Inkling-2-Mini 26B (`48.35` IQ3_S peak · `393.0` 2K prefill · `246K` `5/5+7747`) & Qwen3.8-27B (`44.02` DSpine)
```bash
# Inkling-2-Mini GSQ-RCO IQ3_S + DFlash2 Q8_0 (48.35 peak / 36.61 code / 385.9 tok/s 2K prefill)
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  -md IncoAI-DFlash2-b12843-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Qwen3.8-27B Dense + Native Vulkan DSpine-b16 (44.02 peak / 154.1 tok/s plain 2K prefill)
llama-server -m Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
  -md Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384
```

### 6. Ornith-1.5-35B (`812.7`/`838.8` 2K prefill · `504.8` @ 32K), Nemotron-3.5 (`1,383.8` 2K prefill) & Qwen3.5-4B (`863.1` 2K prefill)
```bash
# Ornith-1.5-35B + DFlash2 Q4_K_M (109.8 peak / 812.7 Q4 tok/s 2K prefill / 504.8 @ 32K)
llama-server -m Ornith-1.5-35B-Q4_K_M.gguf \
  -md Ornith-1.5-35B-A3B-DFlash2-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 32768

# Qwen3.5-4B Q5_K_M + built-in MTP n3 (863.1 plain tok/s 2K prefill / 40.50 code / 48.69 peak)
llama-server -m Qwen3.5-4B-Q5_K_M.gguf --spec-type draft-mtp --spec-draft-n-max 3 \
  -dev Vulkan0 -ngl 999 -fa on -b 2048 -ub 2048 -c 16384
```

### 7. Native Vulkan `F8_E4M3` FP8 KV Cache & Opt-In Directional Ablation (`--ablate-vector`)
```bash
# Native Vulkan F8_E4M3 KV (1.0 B/elem, 107/107 TBO PASS, Qwen4 PPL 7.7066 on 890M / 8.2442 on 780M)
llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --lazy-mode on -dev Vulkan0 -ngl 999 -fa on -ctk f8_e4m3 -ctv f8_e4m3 -b 1024 -ub 1024 -c 32768

# Opt-in external directional ablation (Project Maya GGUF compatible, 0 overhead when omitted)
llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --lazy-mode on --ablate-vector Qwen4-35B-A3B-refusal-direction.gguf \
  -dev Vulkan0 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -c 16384
```

### 8. Linux Mesa RADV `wave64` (Radeon 780M · `0` Env Vars · `214.6x` Async NVMe Restart · `462.6 tok/s` prefill @ 50K Flint)
```bash
# Verified on Beelink SER7 Pro (Radeon 780M, Mesa RADV wave64, 0 resets, 0 manual env vars)
llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --lazy-mode on --cache-ram 0 --cache-disk-dir ./kv-cache --cache-disk-mib 8192 \
  -dev Vulkan0 -ngl 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 1024 -ub 1024 -c 36864
```

---

## Full Verified End-to-End `llama-server` Table (`v1.2.4` · All 11 Families)

> **Radical Transparency Rule:** Every number below is **100% end-to-end `llama-server`** measured in **`tok/s`** on quiet, settled rigs with **`0` env vars**, `temperature=0`, `seed=42`, and exact output verification (`TOKENS_EXACT`), never synthetic `llama-bench` cherry-picking and never blended prompts. Primary Windows rig: **Minisforum AI X1 Pro-470** (**AMD Radeon 890M**, 96 GB DDR5-5600, Samsung 9100 PRO NVMe, Windows AMDVLK). Primary Linux rig: **Beelink SER7 Pro** (**AMD Radeon 780M**, 48 GB DDR5, CachyOS Mesa `26.3.1` RADV `wave64`).

| Model Family & Quant | Best Mode / Drafter | Real Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`2K prefill`) | Dual-Rig & High-Context Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe + Hyperflare + **0-KV `DFly2-B6`** / `DSpark` | **8.52** | **14.32** *(DSpark)* | **8.35** | **15.51** *(15.34 swp)* · **16.13** *(DSpark)* | **73.95** *(+12.5% REC)* · **73.34** *(DFly2)* | Built-in Hyperflare, `0` env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | **`DFlash2 r0831`** / **`DSpine2 Q8_0`** / **0-KV `DFly2`** / `MTP` | **9.14** *(DF2)* · **9.13** *(DSpine2)* | **9.51** *(DSpine2 REC)* · **10.81** *(MTP)* | **8.42** *(DSpine2)* | **15.43** *(DF2)* · **13.66** *(DFly2)* | **77.3** *(76.1 plain)* | New `DSpine2` short record (`9.51`) |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan **0-KV `DFly2 Q8_0`** | **13.57** | **9.81** | **10.85** *(REC)* | **21.26** | **115.0** | World-first Vulkan 0-KV `DFly2`, new long record |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` (`Looped T=2`: **`22.96` code**) | **31.48** *(DF2 REC)* | **27.68** | **23.43** | **35.37** | **264.1** | New `DFlash2` coding record (`31.48`) |
| **Qwen4-35B-A3B** (`UD-IQ3_S` / `GSQ-RCO IQ3_XXS`, `--lazy-mode on`) | `DFlash2` · `D-MTP` · **Native `IQ2_NL`** · **Async NVMe Cache** | **46.90** *(DF2 NEW REC)* · **41.13** *(D-MTP)* | **26.82** *(GSQ)* · **26.04** *(UD)* | **48.40** *(DF2)* · **42.62** *(D-MTP)* | **83.24** *(UD)* · **80.00** *(GSQ)* · **72.87** *(D-MTP)* | **627.55** *(UD)* · **580.10** *(GSQ)* | **`22.5 tok/s decode @ 234K`**, **`22.35 tok/s decode @ 472K (1.75x)`**, **`20.19 tok/s decode / 395.8 tok/s prefill @ 944K (2.31x, -2.02 GiB)`**, **`567 ms` cold Turn-1 (`6.7x`)**, SER7 **`214.6x` SSD restart** |
| **Looped-Qwen4 `v4` & `Loop4-HC v3.0`** (`T=3` / `72L`) | Native Vulkan + `DFlash2 Q8_0` · `--loop-think-only` | **32.30** *(REC)* | **20.20** *(LTO exact)* | **28.71** *(REC)* | **52.36** *(REC)* | **303.87** *(v4 REC)* · **308.5** *(v3 split)* | New records on coding, long (`+11.1%`), ceil & 2K prefill |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (**NVFP4 Epilogue Fold** + **PHOTON v2 Hull** + **`IQ2_NL`**) | **41.13** *(NVFP4 NEW REC)* · **30.33** *(Q4)* | **41.13** *(NVFP4)* · **30.52** *(Q4)* | **41.06** *(NVFP4)* · **30.27** *(Q4)* | **41.13** *(NVFP4)* · **30.55** *(Q4)* | **721.05** *(NVFP4)* · **810.01** *(Q4)* · **`+11.3%/+14.2%` 512-tok prefill** | **`128K` `388.5 tok/s prefill (2.04x)`**, **`221K` `249.2 tok/s prefill (2.23x, -18m 12s, 5/5)`**, SER7 **`50K` `462.6 tok/s prefill (+64.3%, 5/5)`**, **`-78.1%` KV** |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` · `MTP3` · `IQ2_XXS` `44.5` plain | **49.08** | **41.16** | **38.30** | **109.84** | **812.70** *(Q4 REC)* · **838.78** *(IQ2 REC)* | **`32K` `504.8 tok/s prefill` (`3/3`)** · SER7 `58.41` ceil / `333.8` 2K prefill |
| **Inkling-2-Mini 26B** (`ISTA GSQ-RCO IQ3_S` / `Ora` / `NVFP4`) | `DFlash2 Q8_0` · **`REL_BIAS` Fusion** · `LoopCD` | **36.61** *(IQ3_S)* · **32.41** *(NVFP4 REC)* | **36.14** *(Ora)* | **35.14** *(Ora)* | **51.31** *(Ora)* · **48.35** *(IQ3_S REC)* | **392.97** *(Ora REC)* · **385.90** *(IQ3_S REC)* | **`32K` `327.0 tok/s prefill` (`3/3`)**, **`246K` `139.8 tok/s prefill / 9.25 tok/s decode` (`5/5+7747`)** |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL` / `Huihui`) | Native Vulkan **`DSpine-b16`** / `DFlash2` / `Looped T=2` | **22.49** *(IQ3_S)* · **21.24** *(Q4)* | **16.94** | **19.18** | **44.02** *(IQ3_S REC)* · **41.97** *(Huihui)* · **33.89** *(Q4)* | **170.0** *(154.1 plain REC)* | **`+8.9%` `DSpine-b16` ceiling record** across all 3 quants |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0` / `MTP4` (`HSK=512 FA_COOPMAT1`) | **53.30** | **38.73** | **37.49** | **63.43** *(REC)* | **1,383.80** *(plain REC)* | SER7 780M `30.26` code / `27.23` short / `982.0` 2K prefill |
| **Qwen3.5-4B** (`Q5_K_M`) + **PHOTON Dense 28K** | Built-in `MTP n3` · `GDN_PROLOGUE` · **PHOTON `--photon-open 0.05`** | **40.50** *(MTP3 REC)* | **23.37** *(plain)* | **32.96** | **48.69** | **863.12** *(plain REC, +14.7%!)* | **PHOTON 28K: `1.59×` F16 / `1.47×` Q8 (`36/36`)** · **`+12.2%` CPU GQA FA** |

---

## Building from Source (Windows & Linux)

### Windows x64 (Vulkan · MSVC/Clang + Ninja)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j
```

### Linux x64 (Vulkan · GCC/Clang + Ninja + Vulkan SDK)
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j$(nproc)
```

---

## Engineering Docs & Guides
- **[Verified Settled Performance (`v1.2.4`)](./docs/arifi/PERFORMANCE.md)**: Complete 11-family dual-rig scoreboard, `32K` to `1M` real-text scaling, PHOTON v2 Convex Hull prefill, `IQ2_NL` KV PPL, NVFP4 fold & Async NVMe prefix cache proof
- **[Flint 1.1 NVFP4 Benchmark & Upstream Windows UMA Report](./docs/arifi/FLINT-V11-BENCHMARK.md)**: Full `NVFP4` vs `Q4_K_M` speed, WikiText-2 PPL, C++20 diff, and upstream Windows WDDM root cause
- **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)**: Full map of every ArifiLabs engine innovation above upstream `llama.cpp`
- **[Platforms & Portability](./docs/arifi/PLATFORMS.md)**: Windows 890M + Linux 780M `wave64` (`16,733/16,733` TBO) Vulkan parity & OS boundary map
- **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)**: Clean upstream sync & zero-quality-loss regression gate
- **[Engineering Decisions](./docs/arifi/DECISIONS.md)**: Architectural decisions & measured trade-offs
- **[Native 0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16 to 32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)**

---

## License & Upstream Credit
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](./LICENSE)).
