<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-hero.png" alt="ArifiLabs llama.cpp v1.2.0 — 763B on an Integrated GPU" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan-0ea5e9" alt="Portable Vulkan" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
  <img src="https://img.shields.io/badge/Benchmarks-50%20Configs%20%7C%2071%2F71%20Wins-22c55e" alt="50 Configs | 71/71 Wins" />
</p>

---

## The 10-Second Version (`v1.2.0-b12943`)

Everyone says you need an H100 or dual RTX 5090s to run massive frontier LLMs.

**We run 11 frontier families from 4B to 763B — plus all 4 open-source Looped models — on mini-PC integrated GPUs** (AMD Radeon 890M Windows AMDVLK & AMD Radeon 780M Linux Mesa RADV `wave64`) using **100% portable `ggml-vulkan`** — no discrete GPU, no proprietary ROCm/CUDA lock-in, zero manual placement env vars.

- **763B `DeepSeek-V4.1-Flash-1017`** (`231.7 GiB`) → **`15.17 t/s`** **world-first native Vulkan 0-KV `DFly2-B6`** (`68.0` pp2k, built-in **Hyperflare** warm profile + wide-MoE `CPU_AHEAD`, `-39.4%` pool stall) · **`16.13 t/s`** `DSpark` peak · **`-57.9%`** 640K compute buffer — **zero manual flags**
- **35B `Qwen4-35B-A3B` Sparse Hybrid MoE + Native Vulkan `Looped-Qwen4 v4`** → **`70.94 t/s`** `DFlash2 Q8_0` (`413.2` pp2k) · **`421.34 t/s` prefill at `50K` (`3/3` needles)**, verified to `256K`/`512K` · **Native Vulkan `Looped-Qwen4 Open-Channel v4` (`22.8 MB` adapter, `T=3` / `72` virtual layers) + `DFlash2`:** **`20.41 t/s` code / `40.88 t/s` ceil** (`+52%` vs plain looped, `18K` `3/3` needles)
- **All 4 Native Vulkan Looped Models (`--loop-adapter`)** → `Qwen4-35B-A3B` (`v4 T=3 + DFlash2`, **`40.88` ceil**) · `Qwen3.8-27B` (`T=2 + DFlash2`, **`+17.2%` faster than stock**) · `Qwen3.8-Flash-Next 125B` (`T=2 + DFlash2`, **`27.83`**) · `DeepSeek-V4.1-Flash 763B` (`T=2 + 0-KV DFly2-B6`)
- **39.8B `Flint-v1.1` Native `NVFP4`** (`21.1 GiB`) → **`41.34 t/s`** `llama-bench` (`39.71` server short · `38.53` code) · **`630.26 t/s` `pp2k`** (`359.20 t/s` at `36K`, `3/3` needles) · **Linux SER7 780M `wave64`:** **`28.41 t/s` tg64 / `540.04 t/s` pp2k peak** (`+70%` vs `v1.0.1`, `5/5 TOKENS_EXACT`) · **`-21.8%` lower PPL** than `Q4_K_M` (`Q4_K_M`: `30.20` tg / `713.58` pp2k; upstream Vulkan crashes on load — [full report](./docs/arifi/FLINT-V11-BENCHMARK.md))
- **460B `GLM-5.3-Flash` & 220B `Tencent Hy4-Flash`** → `GLM-5.3` **`15.43 t/s`** `DFlash2` / **`13.66 t/s`** native 0-KV `DFly2` (`77.3` pp2k, `4/4` exact) · `Hy4-Flash` **`21.26 t/s`** peak / **`13.57` code** native 0-KV `DFly2` (`115.0` pp2k, `4/4` exact)
- **Daily Drivers on Windows 890M & Linux 780M** → **`Ornith-1.5 35B`** `109.84` ceil / `49.08` code / `749` pp2k (`32K` `414.4 pp` `3/3` needles) · **`Inkling-2-Mini 26B`** `50.58` `Ora` ceil & **new `ISTA GSQ-RCO IQ3_S` (`99.2%` base):** **`32.81` code (`+20.9%` vs Ora) / `36.33` ceil (`4/4` exact)** & SER7 780M `28.25` ceil / `202.6` pp2k · **`Qwen3.8-27B Dense`** **`39.76`** `DSpine-b16` (`22.27` code, `4/4` exact) · **`Nemotron-3.5 Bolt E4B`** **`60.86`** ceil / **`52.78`** code (`1,358` pp512 X1 · `1,043` pp512 / `20.45` tg SER7) · **`Qwen3.5-4B`** **`47.36`** MTP n3 (`39.95` code) · **`Flash-Next 125B`** **`35.37`** (`31.05` code / `264` pp2k)

<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-x-card.png" alt="ArifiLabs llama.cpp v1.2.0 Visual Scorecard — 4B to 763B on Radeon 890M & 780M iGPUs" width="100%" />
</p>

---

## What's New in `v1.2.0` (`b12943`, `33f0412ec5`)

- **Cross-Model `MOE_WEIGHTED_SUM` Vulkan Fusion (`T >= 16`):** Fuses `MUL + K*VIEW + (K-1)*ADD` with `precise` IEEE-754 accumulation — `+11.4%–20.9%` MoE prefill on Linux RADV `wave64` while keeping `T=1` decode and `T=2..15` speculative verify (`DFlash2`/`DSpark`/`DFly2`/`MTP`) on peak `MUL_MAT_ID_MUL + MULTI_ADD` paths (`+2.6%–13.3%` SER7 decode recovery + `+1.15%` X1 `Flint` decode).
- **Non-CoopMat2 `F32` Small-Tile Occupancy:** Steps down under-filled `F32` `MUL_MAT` (`<= 2/3` CUs, e.g. 256-expert MoE router) from `128×128 + split_k_reduce` to full-occupancy `64×64` (`+14.9%` on `Qwen4-35B-A3B` router, `+7.6%` on `Ornith-1.5`, zero quantized matmul regression).
- **`Flint-v1.1` `[TAG_MOE_AMAX_SCALE]` Power-of-2 Weight Fold + 10-Op Fused Vulkan Shader:** Eliminates `1.16 GB`/batch (`MUL 31.10 -> 0.14 ms`) and fuses 10 scale ops into `amax_scale_f16.comp` → `630.3 t/s` `pp2k` / `41.3 t/s` `tg64` on 890M and `540.0 t/s` `pp2k` / `28.4 t/s` `tg64` on 780M (`5/5 TOKENS_EXACT`).
- **3-Op `HC_POST_GATE` Fusion:** Fuses `{SIGMOID, SCALE, DSV4_HC_POST}` into `dsv4_hc_post.comp` (`-160` dispatches/tok on `Qwen4-35B-A3B`, `-192` on `Flash-Next`, `-288` on `Looped-Qwen4 T=3`).
- **Native Vulkan `Looped-Qwen4-35B-A3B` Open-Channel `v4` (`delta_rms_match` + Sparse QSA Mixers):** Full native Vulkan loader for `22.8 MB` `mlx_serve_looped_qwen4_exp_v1` sidecars (`mlx/default_t3` & `loop/`), composable with `DFlash2 Q8_0` (`40.88 t/s` ceil / `20.41` code, `18K` `3/3` needles).
- **`DeepSeek-V4.1-Flash` Built-In Hyperflare Warm Profile + Wide-MoE `CPU_AHEAD` (`K=6`):** Zero-env Apache-2.0 uniform-slot warm profile (`+9.0%` pp, `+7.3%` tg, `-39.4%` NVMe pool stall, `TOKENS_EXACT=True`).
- **Wave 1 Kernels:** `IQ1_S`/`IQ1_M` `IQ_NO_SHMEM` (`2.76×` `MUL_MAT_ID`), quantized sparse FA `min_ratio=2` (`Qwen4 50K` **`421.34 t/s`**), branchless sparse compact bitmask (`FLASH_ATTN_EXT 6,008/6,008` PASS).
- **Dual-Rig Zero-Reset Gate:** `6,294/6,294` X1 + `2,035/2,035` SER7 Vulkan0 `test-backend-ops`, `test-alloc` + `test-chat` PASS, `3/3` multi-needle recall at `32K / 36K / 50K / 256K`, **`0` AMDGPU resets**.

---

## Supported Features, Speculative Drafters, Quants & Platforms (At a Glance)

Everything below works natively in **`ggml-vulkan`** on **Windows x64 & Linux x64** with **zero vendor lock-in** and **zero manual placement env vars**:

| Category | Supported in `ArifiLabs/llama.cpp v1.2.0` | Key Flags / Notes |
|---|---|---|
| **Speculative Decoding Engines** | **`DFlash`** · **`DFlash2`** (+ **Exact Bellman DP**) · **`DSpark`** · **`DSpine-b16`** · **Native 0-KV `DFly2`** (`DeepSeek-V4.1`, `GLM-5.3`, `Hy4-Flash`) · **`MTP / NextN`** (+ `--spec-chain` & adaptive depth) · **`EAGLE-3`** · **`LiliCorr`** · **`ngram-*`** | `--spec-type draft-dflash2\|draft-dspark\|draft-dfly2\|draft-mtp\|draft-eagle3\|draft-lilicorr`, `--spec-draft-n-max`, `--spec-draft-p-min`, `--spec-draft-sampling {greedy,probabilistic}`, `LLAMA_DFLASH2_DP=1` |
| **Recurrent Depth & Adapters (4/4 Looped)** | **Native `--loop-adapter`** (`Qwen4-35B-A3B` Open-Channel v4, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash` — raw `.safetensors`, `F32`/`F16`/`Q8_0`) · **`LoopCD-Hidden`** · **Live `--lora`** on `NVFP4`/quantized models | `--loop-adapter loop_adapter_mlx.safetensors --loop-passes 2..8 --loop-cd-omega 0.15` (composable with `DFlash2` & `0-KV DFly2`) |
| **Giant-Model Memory Tech (100B–763B+)** | **Auto NVMe MoE Expert Pool** (`arifi_auto_moe_pool`, built-in **Hyperflare** warm profile + SLRU + wide-MoE `CPU_AHEAD` + async transfer queue) · **Lazy Disk Engram** (`0` VRAM wasted on 64B–196B tables, incl. `f8_e4m3`) · **Idle VRAM/GTT Eviction** | Engages automatically when model > VRAM; `--sleep-idle-seconds 300` frees GTT/VRAM while idle and keeps `/health` `200` |
| **Hardware-Accelerated Quants (Vulkan)** | **DP4A (`q8_1`) MMVQ + `id` + `idg` Expert-Gather:** `NVFP4`, `MXFP4`, `IQ1_S`/`IQ1_M` (`IQ_NO_SHMEM` `2.76×`), `IQ2_XXS`, `IQ2_S` (LDS), `IQ3_XXS`, `IQ3_S`, `IQ4_NL` (`K=32`), `IQ4_XS`, `Q2_K`–`Q6_K`, `Q4_0`/`Q5_0`/`Q8_0` · **Driver-Aware RDNA3 Prefill (FP16-WMMA Windows / INT8 MMQ Linux RADV)** · **Community Quants:** `GSQ-RCO`, `Ora`, `Unsloth UD`, `Maya-S` | 100% stock HuggingFace GGUF compatibility (zero proprietary weight formats required) |
| **Model-Specific & Cross-Model Vulkan Fusions** | **`MOE_WEIGHTED_SUM`** (`T>=16`) · **`HC_POST_GATE`** (3-op) · **`AMAX_SCALE`** (`Flint-v1.1` power-of-2 fold + 10-op shader) · **`F32_TILE_OCC`** · **`Inkling-2`** 5-op fused kernels + Banded FA · **`GDN`/`KDA`** (`GDN_BANK` + `REPLAY`) · **Quantized Sparse FA (`min_ratio=2` + branchless bitmask)** · **`deepseek41`** Zero-Copy Broadcast Candidate Mask (`-57.9%` 640K compute buffer) | All active automatically out of the box (every fusion has a clean opt-out toggle) |
| **Zero-Quality-Loss Verification** | Automated release gate (`bench/arifi_release_gate.py`): `test-backend-ops` (`6,294` X1 + `2,035` SER7) + decode-path (`-b 1`/`-b 8`) KLD + `TOKENS_EXACT` + `32K–256K` `3/3` multi-needle recall | Every optimization is blocked if decode KLD or long-context recall drifts |
| **Platforms & Hardware** | **Windows 11 x64** (AMD Radeon 890M / Strix Halo / RDNA3+ / NVIDIA / Intel) · **Linux x64** (Mesa RADV 780M `wave64` / 890M / Strix Halo / dGPUs — zero placement env vars) | Portable Vulkan SDK, zero ROCm/CUDA lock-in |

---

## Copy-Paste Launch Recipes (`v1.2.0-b12943`)

### 1. DeepSeek-V4.1-Flash-1017 763B (`15.17 t/s` 0-KV DFly2-B6 · `16.13` DSpark · 0 manual env vars)
```bash
# Auto NVMe MoE pool + Hyperflare warm profile + lazy disk Engram engage automatically
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 8192
```

### 2. Qwen4-35B-A3B (`70.94 t/s` DFlash2 · `421.3` pp @ 50K · `40.88 t/s` Native Vulkan Looped v4 T=3)
```bash
# Stock Qwen4-35B-A3B + DFlash2 Q8_0 (70.94 t/s ceil, 413.2 pp2k)
llama-server -m Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Add Native Vulkan Looped-Qwen4 Open-Channel v4 (22.8 MB adapter, T=3 = 72 virtual layers):
#   --loop-adapter loop_adapter_mlx.safetensors --loop-passes 3
```

### 3. RecursiveSI Flint-v1.1 39.8B Native `NVFP4` (`41.34` bench / `39.71` server · `630.3` pp2k · SER7 `540.0` pp2k)
```bash
# Native QAD+OPD NVFP4 beats PTQ Q4_K_M by +31–39% speed AND -21.8% WikiText-2 PPL (36K 3/3 needles PASS)
llama-server -m Flint-v1.1-NVFP4.gguf \
  -dev Vulkan0 -ngl 999 -np 1 -c 16384 \
  -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048
```

### 4. Inkling-2-Mini 26B Looped MoE (`32.81` GSQ-RCO IQ3_S code `99.2%` base · `50.58` Ora ceil · SER7 `28.25` ceil)
```bash
# 99.2% Base Quality Tier (ISTA GSQ-RCO IQ3_S, 11.43 GB) + DFlash2 Q8_0 (32.81 code / 36.33 ceil, 4/4 EXACT)
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  -md IncoAI-DFlash2-b12843-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384
```

### 5. Qwen3.8-27B Dense (`39.76` DSpine-b16 · `22.27` code `4/4` exact · Native Vulkan Looped T=2 `+17.2%` vs stock)
```bash
llama-server -m Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
  -md Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 15 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384
```

### 6. Ornith-1.5-35B-A3B (`109.84` ceil / `49.08` code · `749` pp2k · `32K` `3/3` needles)
```bash
LLAMA_DFLASH2_DP=1 llama-server -m Ornith-1.5-35B-Q4_K_M.gguf \
  -md Ornith-1.5-35B-A3B-DFlash2-Q4_K_M.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 15 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384
```

### 7. Tencent Hy4-Flash 220B (`21.26` peak / `13.57` code) & GLM-5.3-Flash 460B (`15.43` DFlash2 / `13.66` 0-KV DFly2)
```bash
# Hy4-Flash 220B + Native 0-KV DFly2 Q8_0
llama-server -m Hy4-Flash-Maya-S-IQ2_S-00001-of-00002.gguf \
  -md hy4-flash_dfly_Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 8192

# GLM-5.3-Flash 460B + Native 0-KV DFly2 IQ3_S
llama-server -m GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf \
  -md GLM-5.3-Flash-DFly2-B6-IQ3_S.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 8192
```

### 8. Qwen3.8-Flash-Next 125B (`35.37` ceil / `31.05` code), Nemotron-3.5 Bolt E4B (`60.86` ceil) & Qwen3.5-4B (`47.36` MTP3)
```bash
# Qwen3.8-Flash-Next 125B + DFlash2 Q8_0 (add --loop-adapter ckpt_final.safetensors --loop-passes 2 for Looped T=2)
llama-server -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  -md Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 5 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Nemotron-3.5-Bolt-E4B IQ4_NL + DFlash Q8_0 (52.78 code / 60.86 ceil)
llama-server -m Nemotron-3.5-Bolt-E4B-IQ4_NL-ser7recipe.gguf \
  -md Nemotron-3.5-Bolt-E4B-DFlash-Q8_0.gguf \
  --spec-type draft-dflash --spec-draft-n-max 3 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 16384

# Qwen3.5-4B Q5_K_M + built-in MTP n3 (39.95 code / 47.36 ceil)
llama-server -m Qwen3.5-4B-Q5_K_M.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -dev Vulkan0 -ngl 999 -fa on -b 2048 -ub 2048 -c 16384
```

---

## Full Verified Benchmark Table (`v1.2.0-b12943` · All 11 Families · Zero Blanks)

> **Radical Transparency Rule:** Every number below was measured on a quiet, settled **Minisforum AI X1 Pro** (Ryzen AI 9 HX 370 · **AMD Radeon 890M** · 96 GB DDR5-5600 · Gen4 NVMe · `ggml-vulkan` · **`v1.2.0-b12943`**, commit `33f0412ec5`) plus Linux **Beelink SER7 Pro** (**AMD Radeon 780M** · Mesa RADV `wave64`) with `temperature=0` and exact output verification (`TOKENS_EXACT`). Prompts are **never** blended.

| Model Family & Quant | Best Mode / Drafter | Real Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`pp2k`) | Dual-Rig & Verification Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe + Hyperflare + **0-KV `DFly2-B6`** / `DSpark` | **8.37** | **14.32** *(DSpark)* | **8.35** | **15.17** *(DFly2)* · **16.13** *(DSpark)* | **68.0** | Built-in Hyperflare warm profile (`-39.4%` stall), `0` env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | Auto NVMe + **`DFlash2`** / **0-KV `DFly2`** / `MTP` | **8.11** *(MTP)* · **7.07** *(DFly2)* | **10.81** *(MTP)* | **8.14** *(MTP)* | **15.43** *(DF2)* · **13.66** *(DFly2)* | **77.3** | `4/4 TOKENS_EXACT` on MTP & 0-KV DFly2 · `109 GB` 3-bit `8.59` |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan **0-KV `DFly2 Q8_0`** | **13.57** | **9.81** | **10.46** | **21.26** | **115.0** | World-first Vulkan 0-KV `DFly2` · `4/4 TOKENS_EXACT` |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` / `Q4_0` (`Looped T=2`: `27.83`) | **31.05** | **27.68** | **23.43** | **35.37** | **264.1** | `HC_POST_GATE` (`-192` disp/tok) · Looped T=2 native Vulkan |
| **Qwen4-35B-A3B** (`UD-IQ3_S`, Sparse Hybrid MoE) | **`DFlash2 Q8_0 n7`** · **`50K` Sparse** | **29.45** | **25.61** *(plain)* | **30.90** | **70.94** | **413.2** | **`50K` `421.34 pp` (`3/3` needles)** · verified `256K`/`512K` |
| **Looped-Qwen4-35B-A3B `v4`** (`22.8 MB` adapter, `T=3` / `72L`) | Native Vulkan Open-Channel v4 + `DFlash2 Q8_0` | **20.41** | **13.39** | **20.09** | **40.88** | **230.2** | **`+52%` vs plain looped** · `18K` `3/3` needles · `mlx == loop` exact |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (`AMAX_SCALE` fold + fused shader + `MOE_WSUM`) | **38.53** *(NVFP4)* · 29.35 *(Q4)* | **39.71** *(41.34 bench)* · **30.20** *(Q4)* | **38.76** *(NVFP4)* | **39.40** *(NVFP4)* | **630.3** *(NVFP4)* · **713.6** *(Q4)* | **`36K` `359.2 pp` `3/3` needles** · **SER7 780M `28.41 tg / 540.0 pp2k`** |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` (`n15` ceil) · `IQ2_XXS` `44.5` plain | **49.08** | **41.16** | **38.30** | **109.84** | **749.0** | **`32K` `414.4 pp` `3/3` needles** · `F32_TILE_OCC` `+7.6%` router |
| **Inkling-2-Mini 26B** (`Ora-2.6bpw` / **`ISTA GSQ-RCO IQ3_S`**) | `IncoAI DFlash2 Q8_0` (`99.2%` base `IQ3_S` / `Ora`) | **32.81** *(IQ3_S)* · 27.13 *(Ora)* | **36.14** *(Ora)* · 21.48 *(IQ3_S)* | **35.14** *(Ora)* | **50.58** *(Ora)* · **36.33** *(IQ3_S)* | **337.0** *(Ora)* · **318.8** *(IQ3_S)* | **`IQ3_S` `+20.9%` code vs Ora (`4/4` exact)** · **SER7 780M `28.25` / `202.6` pp2k** |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL` / `Looped T=2`) | Native Vulkan **`DSpine-b16`** / `DFlash2` | **22.27** *(IQ3_S)* · **20.88** *(Q4)* | **16.94** | **19.18** | **39.76** *(IQ3_S)* · **31.47** *(Q4)* | **170.0** | **`4/4 TOKENS_EXACT`** · Looped T=2 `+17.2%` vs stock |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0 n3` / Plain (`K=32` DP4A) | **52.78** | **38.73** | **35.46** | **60.86** | **1,358.2** *(pp512)* | **SER7 780M `1,043.4 pp512` / `20.45 tg128`** (new SER7 records) |
| **Qwen3.5-4B** (`Q5_K_M`) | Built-in **`MTP n3`** / Plain (`22.76`) | **39.95** | **22.76** *(plain)* | **31.51** | **47.36** | **614.3** | **`+50.8%`** MTP n3 gain over prior best |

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
- **[Flint 1.1 NVFP4 Benchmark & Upstream Windows UMA Report](./docs/arifi/FLINT-V11-BENCHMARK.md)** — Full `NVFP4` vs `Q4_K_M` speed, WikiText-2 PPL, C++20 diff, and upstream Windows WDDM root cause
- **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)** — Full map of every ArifiLabs engine innovation above upstream `llama.cpp`
- **[Platforms & Portability](./docs/arifi/PLATFORMS.md)** — Windows 890M + Linux 780M `wave64` Vulkan parity & OS boundary map
- **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)** — Clean upstream sync & zero-quality-loss regression gate
- **[Engineering Decisions](./docs/arifi/DECISIONS.md)** — Architectural decisions & measured trade-offs
- **[Native 0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16–32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)**

---

## License & Upstream Credit
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](./LICENSE)).
