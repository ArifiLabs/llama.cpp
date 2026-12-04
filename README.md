<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-hero.png" alt="ArifiLabs llama.cpp — 763B on an Integrated GPU" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan-0ea5e9" alt="Portable Vulkan" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
</p>

---

## The 10-Second Version

Everyone says you need an H100 or dual RTX 5090s to run massive frontier LLMs.

**We run 27B to 763B models on a mini-PC integrated GPU** (AMD Radeon 890M · 96 GB DDR5 · Gen4 NVMe) using **100% portable `ggml-vulkan`** — no discrete GPU, no proprietary ROCm/CUDA lock-in, works on **Windows and Linux**.

- **763B `DeepSeek-V4.1-Flash`** (`231.7 GB`) → **`14.1 t/s`** warm chat · **`16.1 t/s`** peak · **`-57.9%` 640K compute buffer** — **zero manual flags** (auto NVMe MoE streaming + lazy disk Engram)
- **220B `Tencent Hy4-Flash`** (`108.3 GB`) → **`13.6 t/s`** C++20 coding · **`22.2 t/s`** peak (`2.55×`) — **world-first native Vulkan 0-KV `DFly2`**
- **460B `GLM-5.3-Flash`** (`85–109 GB`) → **`10.8–12.0 t/s`** on Maya · **`8.6 t/s`** off NVMe (`2.9×` faster, `10.4×` prefill) — **zero extra draft KV**
- **39.8B `Flint 1.1` Native `NVFP4`** (`21.1 GiB`) → **`37.3 t/s`** coding · **`37.7 t/s`** chat · **`245K` `3/3` needles** (**`0.000001` KLD / `100.0%` top-1**, `+20%` faster & `-21.8%` lower PPL than `Q4_K_M`; upstream `b12898` crashes on Windows AMD Vulkan — [full report](./docs/arifi/FLINT-V11-BENCHMARK.md))
- **27B Dense `Qwen3.8-27B` Native Vulkan `DSpine-b16` + `Looped-Qwen3.8-27B`** (`9.7–11.3 GiB` `IQ3_XXS`/`IQ3_S`) → **`29.43 t/s`** peak (`4.2×` plain!) · **`19.54 t/s`** math (**`19.18 t/s` at `32K`!**) · **`17.20 t/s`** coding (`+36.6%` vs `DFlash2`) · **`13.92 t/s`** `Looped T=2` coding (`+17.2%` faster & smarter than unlooped stock, incl. `Huihui-abliterated`!)
- **Daily Drivers on iGPU** → **Ornith 35B `42.8` (`49.1` pk) coding / `105.4` N15 ceil / `24.3` at `131K` / `16.8` at `262K`** · **Inkling-2-Mini `36.1` (`50.6` pk) on 890M & `+26.0%` `pp2k` (`199.2 t/s`) / `+82.4%` greedy `short` (`19.1 t/s`) on 780M RADV** · **Nemotron E4B `+18.4%` plain / `+7.4–52.8%` DFlash vs official `b12898`** · **Flash-Next 125B `27.7` (`258` pp2k)** · **Flint 1.1 NVFP4 `391.9 t/s` `pp2k` on Linux 780M RADV (`5/5` exact)**

<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-x-card.png" alt="ArifiLabs llama.cpp Visual Scorecard — 27B to 763B on Radeon 890M iGPU" width="100%" />
</p>

---

## Supported Features, Speculative Drafters, Quants & Platforms (At a Glance)

Everything below works natively in **`ggml-vulkan`** on **Windows x64 & Linux x64** with **zero vendor lock-in** and **zero manual placement env vars**:

| Category | Supported in `ArifiLabs/llama.cpp` | Key Flags / Notes |
|---|---|---|
| **Speculative Decoding Engines** | **`DFlash`** · **`DFlash2`** (+ **Exact Bellman DP**) · **`DSpark`** · **`DSpine`** · **Native 0-KV `DFly2`** (`GLM-5.3` & `Hy4-Flash`) · **`MTP / NextN`** (+ `--spec-chain` & adaptive depth) · **`EAGLE-3`** · **`LiliCorr`** · **`ngram-*`** (`simple`, `map-k`, `map-k4v`, `mod`, `cache`) | `--spec-type draft-dflash2\|draft-dspark\|draft-dfly2\|draft-mtp\|draft-eagle3\|draft-lilicorr`, `--spec-draft-p-min`, `--spec-draft-sampling {greedy,probabilistic}`, `LLAMA_DFLASH2_DP=1` |
| **Recurrent Depth & Adapters** | **Native `--loop-adapter`** (raw `.safetensors`, `F32`/`F16`/`Q8_0`) · **`LoopCD-Hidden`** (zero-extra-FLOPs contrastive decoding) · **Live `--lora`** on quantized/NVFP4 models | `--loop-adapter ckpt_final.safetensors --loop-passes 2..8 --loop-cd-omega 0.3` (`Qwen3.8-Flash-Next` & `Qwen3.8-27B`) |
| **Giant-Model Memory Tech (100B–763B+)** | **Auto NVMe MoE Expert Pool** (`arifi_auto_moe_pool`, SLRU hot-slot cache + async transfer queue) · **Lazy Disk Engram** (`0` VRAM wasted on 64B–196B Engram tables, incl. `f8_e4m3`) · **Idle VRAM/GTT Eviction** | Engages automatically when model > VRAM; `--sleep-idle-seconds 300` frees GTT/VRAM while idle and keeps `/health` `200` |
| **Hardware-Accelerated Quants (Vulkan)** | **DP4A (`q8_1`) MMVQ + `id` + `idg` Expert-Gather:** `NVFP4`, `MXFP4`, `IQ2_XXS`, `IQ2_S` (LDS), `IQ3_XXS`, `IQ3_S`, `IQ4_NL` (`K=32`), `IQ4_XS`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`, `Q5_0`, `Q8_0`, `IQ1_S`, `IQ1_M` · **Driver-Aware RDNA3 Prefill (FP16-WMMA on Windows AMDVLK / INT8 MMQ on Linux RADV):** `NVFP4`, `IQ4_NL`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `BF16`, `F8_E4M3` · **Community Quants:** `GSQ-RCO`, `Ora`, `Unsloth UD`, `Maya-S` | 100% stock HuggingFace GGUF compatibility (no proprietary weight formats required) |
| **Model-Specific Vulkan Fusions** | **`Inkling-2`** 5-op fused kernels (`SITU`, `L2_CLIP`, `SHORT_CONV`, `DEPTH_MIX`, `LOOP_CTRL` + subgroup reductions + Banded 1D Rel-Bias FA) · **`Gated DeltaNet` (`GDN`) & `KDA`** (`GDN_BANK` + `REPLAY`) · **`deepseek41`** Zero-Copy Broadcast Candidate Mask (`-57.9%` 640K compute buffer) · **`Flint-v1.1`** `F16`-guarded Outlier Precision (`0.000001` KLD) | All active automatically out of the box |
| **Zero-Quality-Loss Verification** | Automated release gate (`bench/arifi_release_gate.py`): `test-backend-ops` + real decode-path (`-b 1`/`-b 8`) KL-divergence + `TOKENS_EXACT` + `32K–262K` `3/3` multi-needle recall | Every speed win is blocked if decode KLD or 262K needle recall drifts |
| **Platforms & Hardware** | **Windows 11 x64** (AMD Radeon 890M / Strix Halo / RDNA3+ / NVIDIA / Intel) · **Linux x64** (Mesa RADV 780M / 890M / Strix Halo / dGPUs — zero placement env vars) | Portable Vulkan SDK, zero ROCm/CUDA lock-in |

---

## What Makes This Fork Fast (4 Core Innovations)

1. **Auto NVMe MoE Expert Pool (`arifi_auto_moe_pool`) + Lazy Disk Engram:** Exceeds VRAM? It turns itself on automatically — zero `-ngl` guesswork, SLRU hot-slot caching, async Vulkan transfer uploads, and on-demand disk lookups for giant 64B–196B Engram tables (`0` VRAM wasted).
2. **World-First Native Vulkan 0-KV `DFly2` (`GLM-5.3` & `Hy4-Flash`):** Reuses the target model's cached MLA KV latents directly (**zero extra draft KV cache**, `O(1)` up to 1M context) + GPU top-1 softmax confidence gating (`--spec-draft-p-min`, 20 bytes/step readback).
3. **Tuned RDNA 3.5 / Portable `ggml-vulkan` Kernels:** Uniform `mul_mat_vecq` subgroup trip-count (`#33488`), AMD CoopMat1 `mul_mmq_cm1` (`#32528`), depth-2 ring-pipelined `IQ2_XXS`/`IQ2_S`, 4-row B-hoist `Q6_K`/`IQ3_XXS`, `BN=32` `MUL_MAT_ID` expert gather, `BF16` FP16-WMMA, 5-op `Inkling-2` Vulkan fusions, and Exact Bellman DP (`LLAMA_DFLASH2_DP=1`).
4. **Native `--loop-adapter` + `LoopCD-Hidden`:** Zero-shot safetensors recurrent-depth adapter (`F16` 134 MiB / `Q8_0` 75 MiB) on Vulkan.

---

## Copy-Paste Launch Recipes

### 1. DeepSeek-V4.1-Flash-1017 763B (`14.12 t/s` chat · `16.13` peak · 0 manual env vars)
```bash
# Auto NVMe MoE pool + lazy disk Engram engage automatically
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -c 8192
```

### 2. Tencent Hy4-Flash 220B (`12.31 t/s` coding · `22.24` peak · 0 extra draft KV)
```bash
llama-server -m Hy4-Flash-Maya-S-00001-of-00002.gguf \
  -md hy4-flash_dfly_Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -c 8192
```

### 3. GLM-5.3-Flash 460B (`8.59 t/s` on 109 GB 3.0-bit NVMe · `12.00` ceiling on Maya)
```bash
llama-server -m GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf \
  -md GLM-5.3-Flash-DFly2-B6-IQ3_S.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 4 --spec-draft-n-min 1 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on --fit off -c 4096
```

### 4. Ornith-1.5-35B-A3B (`41.87` / `42.34` peak coding w/ Bellman DP · `44.05` chat · `61.38` ceiling)
```bash
LLAMA_DFLASH2_DP=1 llama-server -m Ornith-1.5-35B-Q4_K_M.gguf \
  -md Ornith-1.5-35B-A3B-DFlash2-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -c 4096
```

### 5. Qwen3.8-Flash-Next 125B (`27.68` chat · `23.81` coding · `35.37` ceiling · `253.5` pp2k)
```bash
llama-server -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  -md Qwen3.8-Flash-Next-DFlash2-Q4_0-from-BF16.gguf \
  --spec-type draft-dflash --spec-draft-n-max 5 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 -c 4096
```
*Add `--loop-adapter ckpt_final.safetensors --loop-passes 2` (`GGML_ARIFI_LOOP_ADAPTER_F16=1` or `_Q8=1`) for Looped T=2, or `--loop-passes 3 --loop-cd-omega 0.3` for `LoopCD-Hidden`.*

### 6. Inkling-2-Mini (`36.14` chat · `35.14` long · `50.58` ceiling · `337` pp2k)
```bash
llama-server -m Inkling-2-Mini-Ora-2.6bpw.gguf \
  -md IncoAI-DFlash2-b12843-Q8_0.gguf \
  --spec-type draft-dflash --spec-draft-n-max 5 --spec-draft-p-min 0.50 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 -c 4096
```

### 7. Qwen3.8-27B Dense & World-First Native Vulkan `Looped-Qwen3.8-27B` (`13.92` looped coding `+17.2%` vs stock · `17.01` short · `22.59` ceil · `32K–253K` `3/3` needles)
```bash
# 3-bit Speed Tier + DFlash2 + World-First Native Vulkan Looped-Qwen3.8-27B (T=2: 13.92 t/s coding, +17.2% faster & smarter than stock!)
llama-server -m Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
  -md Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 8 --spec-draft-p-min 0.50 \
  --loop-adapter ckpt_final.safetensors --loop-passes 2 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -c 8192
```
*Add `--loop-passes 3 --loop-cd-omega 0.5` for `T=3 + LoopCD-Hidden` (`96` effective layers, fewer thinking tokens), or drop `--loop-adapter` for stock `T=1` (also works with `Huihui-Qwen3.8-27B-abliterated` and `UD-Q4_K_XL` up to `256K` context).*

### 8. RecursiveSI Flint 1.1 39.8B Native `NVFP4` (`37.31` coding · `37.72` chat · `245K` `3/3` needles · `0.000001` KLD)
```bash
# Native QAD+OPD NVFP4 beats PTQ Q4_K_M by +20% speed AND -21.8% WikiText-2 PPL (full report: docs/arifi/FLINT-V11-BENCHMARK.md)
llama-server -m Flint-v1.1-NVFP4.gguf \
  -dev Vulkan0 -ngl 999 -np 1 -c 4096 \
  -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048
```

---

## Models, Quants, Drafters & Adapters (Exact Sources)

All 11 base models are **100% stock HuggingFace GGUFs** (zero custom base quants). Only 3 drafters were locally converted/quantized from official safetensors/BF16 checkpoints — exact commands noted below.

| Model | Base Quant & HuggingFace Source | Drafter / Adapter & Source | Locally Converted? |
|---|---|---|---|
| **DeepSeek-V4.1-Flash-1017 (763B)** | `GSQ-RCO IQ2_XXS` (6 shards, 231.7 GiB) · [`ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (7.43 GiB) · [`unsloth/DeepSeek-V4.1-Flash-1017-GGUF`](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | No — stock HF |
| **Tencent Hy4-Flash (220B)** | `Maya-S IQ2_S` (2 shards, 108.3 GiB) · [`peasantsmith/Hy4-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/Hy4-Flash-Maya-GGUF) | `hy4-flash_dfly_Q8_0.gguf` (862 MB, 0-KV DFly2) · [`AngelSlim/Hy4-Flash-GGUF`](https://huggingface.co/AngelSlim/Hy4-Flash-GGUF) | No — stock HF |
| **GLM-5.3-Flash (460B) — Maya** | `Maya-S-v2 IQ2_XXS` (3 shards, 85.4 GB) · [`peasantsmith/GLM-5.3-Flash-Maya-GGUF`](https://huggingface.co/peasantsmith/GLM-5.3-Flash-Maya-GGUF) | **MTP:** built-in NextN head · **0-KV DFly2 (`12.00` ceil):** [`AngelSlim/GLM-5.3-Flash-DFly2-B6`](https://huggingface.co/AngelSlim/GLM-5.3-Flash-DFly2-B6) (prebuilt GGUF also at [`mxxm-t/GLM-5.3-Flash-DFly2-GGUF`](https://huggingface.co/mxxm-t/GLM-5.3-Flash-DFly2-GGUF)) · **DFlash2 (`10.05` chat):** `Anbeeld` / `incoai` `Q8_0` | **Yes (DFly2)** — `scripts/convert_dfly2_glm53_to_gguf.py` + `llama-quantize … IQ3_S` (see [`DFLY2-GUIDE.md`](./docs/arifi/DFLY2-GUIDE.md)) |
| **GLM-5.3-Flash (460B) — 3.0-bit NVMe** | `GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf` (109.4 GB) · [`pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF`](https://huggingface.co/pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF) | Same `GLM-5.3-Flash-DFly2-B6-IQ3_S.gguf` from [`AngelSlim/GLM-5.3-Flash-DFly2-B6`](https://huggingface.co/AngelSlim/GLM-5.3-Flash-DFly2-B6) | **Yes (DFly2)** — same converter in repo |
| **Qwen3.8-Flash-Next (125B)** | `GSQ-RCO IQ3_S` (2 shards) · [`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | **Chat/code:** `Q8_0` (stock) · **Ceil/pp2k:** `Q4_0` quantized from BF16 · [`incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF) | **Yes (`Q4_0` only)** — `llama-quantize BF16 → Q4_0` (stock `Q4_K_M`/`Q8_0` also work directly) |
| **Qwen3.8-Flash-Next Looped (T=2/T=3)** | Same `ISTA-DASLab` `IQ3_S` base | **Loop Adapter:** `ckpt_final.safetensors` + `ckpt_final.json` (268 MB) · [`alesha-pro/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) + stock `incoai` DFlash2 | No — raw safetensors loaded natively via `--loop-adapter` |
| **Ornith-1.5-35B-A3B (35B)** | `Ornith-1.5-35B-Q4_K_M.gguf` · [`ornith-ai/Ornith-1.5-35B-A3B-GGUF`](https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-GGUF) | `Ornith-1.5-35B-A3B-DFlash2-Q4_K_M.gguf` · [`jzinno/Ornith-1.5-35B-A3B-DFlash2`](https://huggingface.co/jzinno/Ornith-1.5-35B-A3B-DFlash2) | No — stock HF |
| **RecursiveSI Flint 1.1 (39.8B MoE)** | `Flint-v1.1-NVFP4.gguf` (21.07 GiB, native QAD+OPD from [`RecursiveSI/flint-v1.1-nvfp4`](https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4)) & `Flint-v1.1-Q4_K_M.gguf` (21.78 GiB) · [`ggml-org/Flint-v1.1-GGUF`](https://huggingface.co/ggml-org/Flint-v1.1-GGUF) | None yet (plain decode; text-only source) | No — stock HF |
| **Inkling-2-Mini (26B)** | `Inkling-2-Mini-Ora-2.6bpw.gguf` (8.4 GB) · [`oracomputing/Inkling-2-Mini-Ora-GGUF`](https://huggingface.co/oracomputing/Inkling-2-Mini-Ora-GGUF) | `DFlash2 Q8_0` · [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (prebuilt GGUF also at [`magnitudedev/Inkling-2-Mini-DFlash2-GGUF`](https://huggingface.co/magnitudedev/Inkling-2-Mini-DFlash2-GGUF)) | Converted to `Q8_0` GGUF from `incoai` safetensors (or grab prebuilt GGUF) |
| **Qwen3.8-27B Dense & Looped (27B)** | **3-bit Speed Tier:** [`ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF) (`IQ3_S-mtp`, 11.3 GiB) & `Huihui GSQ-RCO-IQ3_S` · **4-bit Quality Tier:** `UD-Q4_K_XL` ([`unsloth`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) / [`huihui-ai`](https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF)) | **DFlash2:** [`incoai/Qwen3.8-27B-DFlash2-GGUF`](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF) & [`1bit-MONSTER`](https://huggingface.co/1bit-MONSTER/Qwen3.8-27B-DFlash2-GGUF) · **Loop Adapter:** [`sliderforthewin/Looped-Qwen3.8-27B`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) (`ckpt_final.safetensors` + `.json`, 240 MB) | No — stock HF (raw safetensors loaded natively via `--loop-adapter`) |
| **Nemotron-3.5-Bolt-E4B** | `Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf` · [`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB) | `Nemotron-3.5-Bolt-E4B-DFlash-BF16.gguf` · [`nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB-DFlash) | No — stock HF |

### Reproducing the 3 Locally Converted / Quantized Drafters
Every converter and quantization tool is included directly in this repo and prebuilt releases (`llama-quantize`):

```bash
# 1. GLM-5.3-Flash 0-KV DFly2 (pure stdlib + numpy, zero PyTorch required — full walkthrough in docs/arifi/DFLY2-GUIDE.md)
python scripts/convert_dfly2_glm53_to_gguf.py \
  --model-dir /path/to/GLM-5.3-Flash-DFly2-B6 \
  --vocab-gguf /path/to/GLM-5.3-Flash-target-00001.gguf \
  --outfile GLM-5.3-Flash-DFly2-B6-F16.gguf
llama-quantize GLM-5.3-Flash-DFly2-B6-F16.gguf GLM-5.3-Flash-DFly2-B6-IQ3_S.gguf IQ3_S

# 2. Qwen3.8-Flash-Next DFlash2 Q4_0 (from incoai BF16 GGUF; or use incoai's stock Q4_K_M / Q8_0 directly)
llama-quantize Qwen3.8-Flash-Next-DFlash2-BF16.gguf Qwen3.8-Flash-Next-DFlash2-Q4_0-from-BF16.gguf Q4_0

# 3. Inkling-2-Mini DFlash2 Q8_0 (or download prebuilt GGUF from magnitudedev/Inkling-2-Mini-DFlash2-GGUF)
python convert_hf_to_gguf.py /path/to/Inkling-2-Mini-DFlash2 --outtype q8_0 --outfile IncoAI-DFlash2-Q8_0.gguf
```

---

## Full Verified Benchmark Table (All 11 Models · Zero Blanks)

> **Radical Transparency Rule:** Every number below was measured on a quiet, settled **Minisforum AI X1 Pro** (Ryzen AI 9 HX 370 · **AMD Radeon 890M iGPU** · 96 GB DDR5-5600 UMA · Gen4 NVMe · `ggml-vulkan` · `b12898`) with `temperature=0`, `seed=42`, and exact output verification (`TOKENS_EXACT`). We **never** mix prompts: **Real C++20 Coding**, **Short Chat**, **Long Prose**, **Max Ceiling** (`Count 1..300`, 100% acceptance upper bound), and **2k Prefill (`pp2k`)** are always reported separately.

| Model & Quant | Best Mode / Drafter | Real C++20 Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`pp2k`) | Headline vs Rival / Baseline |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash-1017 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe + Engram) | Auto NVMe Pool + `DSpark Q8_0` (`n4 p0.55`) | **7.59** plain / **7.57** drafted | **14.12** warm *(88.9% acc)* | **8.35** warm *(78.9% acc)* | **16.13** peak *(100% acc)* | **59.9** plain / **57.8** drafted | **763B on iGPU** · `+76%` over Plain · 0 env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | Auto NVMe Pool + `MTP` / 0-KV `DFly2` (`p0.60`) | **9.03** *(MTP)* · **6.20** *(DFly2)* | **10.75** *(MTP)* · **10.05** *(DFly2)* | **10.75** *(MTP)* · **5.72** *(DFly2)* | **12.00** *(DFly2)* | **68.7** plain | **`+28.8%`** vs Maya HIP `8.35` · **`11.95×`** official pp2k |
| **GLM-5.3-Flash 460B** (`GSQ-RCO 3.0-bit`, 109.4 GB NVMe) | Auto NVMe Pool + `DFly2 IQ3_S` (`p0.55`, 0-KV) | **3.29** warm *(3.16 mean)* | **8.59** warm *(98.9% acc)* | **3.25** warm *(77.6% acc)* | **9.51** warm | **45.9** warm | **`2.90×`** vs prior `v0.1.3.2` (`2.96`) · **`10.4×`** pp2k (`4.4`) |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB VRAM + 59 GiB Engram) | Native Vulkan `hy_v4_next_dfly` `Q8_0` (0-KV) | **12.31** warm *(74% acc, +40%)* | **11.29** warm | **11.60** warm | **22.24** peak *(2.55×)* | **114.5** plain / **112.6** drafted | **Windows AMD Vulkan + 0-KV DFly2** (`+40%` code / `2.55×` ceil) |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` (chat/code) / `Q4_0` (ceil/pp) | **23.81** | **27.68** | **23.43** | **35.37** peak | **253.5** plain *(257.9 peak)* | **`+38.4%`** vs `v0.1.3.2` (`20.0`) · **`+13.1%`** pp2k vs Strata HIP (`224.2`) |
| **Qwen3.8-Flash-Next Looped T=2** (64 eff. layers) | `--loop-adapter` (`F16` / `Q8_0`) + `DFlash2` | **16.92** warm | **21.40** | **16.04** | **26.82** peak | **173.3** peak | Native Vulkan `--loop-adapter` + `LoopCD-Hidden` |
| **Ornith-1.5-35B-A3B** (`Q4_K_M`) | `DFlash2 Q4_K_M n5` (`p0.55` + Bellman DP) | **41.87** *(42.34 peak)* | **44.05** *(44.4 peak)* | **37.62** | **61.38** *(61.65 peak)* | **739.4** plain *(749 peak)* | **`+25.9%`** vs `v0.1.3.2` (`35.0`) · **`+2.5%`** pp2k w/ `#32528` |
| **RecursiveSI Flint 1.1 39.8B** (`NVFP4` vs `Q4_K_M`, 21.1 GiB) | Plain (RDNA3.5 `NVFP4` FP16-WMMA, 0 env vars) | **33.72** *(NVFP4)* / 28.16 *(Q4)* | **34.39** *(34.89 peak)* / 28.48 *(Q4)* | **33.21** *(NVFP4)* / 27.87 *(Q4)* | **34.69** *(NVFP4)* / 28.66 *(Q4)* | **538.0** *(NVFP4)* / **588.2** *(Q4)* | **`+20%` speed & `-21.8%` PPL** (`66.98` vs `85.65`) · **`~6.8×`** upstream CPU (`4.97`; upstream Vulkan crashes on load) |
| **Inkling-2-Mini** (`Ora-2.6bpw`, 7.87 GB) | 5 Vulkan Fusions + `DFlash2 Q8_0 n5` (`p0.50`) | **26.21** warm | **36.14** *(36.4 peak)* | **35.14** *(35.2 peak)* | **50.58** peak *(n7 p55)* | **337.0** peak | **`+34.4%`** chat · **`+104.8%`** long vs ungated |
| **Qwen3.8-27B Dense** (`Huihui-abliterated UD-Q4_K_XL`) | `DFlash2 Q4_K_M n15` (`p0.45 / 0.55`) | **9.48** *(1bit-MONSTER)* / **9.20** *(incoai)* | **14.01** *(73.0% acc)* | **10.44** | **20.30** peak *(4.40×)* | **131.6** peak | Plain `4.69` = **`98.5%` DDR5 BW** · **`+15.8%`** vs `v0.1.3.2` (`12.1`) |
| **Nemotron-3.5-Bolt-E4B** (`Q4_K_M`) | `DFlash BF16 n3` / Plain | **37.46** *(63.3% acc)* | **43.09** *(73.8% acc)* | **26.10** | **52.49** peak | **1,033.1** plain / **918.8** drafted | **`+76%`** pp2k vs upstream `b12898` (`521.8`) |

---

## Building from Source (Windows & Linux)

### Windows x64 (Vulkan · Visual Studio / MSVC + Ninja)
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
- **[Flint 1.1 NVFP4 Benchmark & Upstream Windows UMA Report](./docs/arifi/FLINT-V11-BENCHMARK.md)** — Full `NVFP4` vs `Q4_K_M` speed, WikiText-2 PPL, C++20 diff, and upstream `b12898` Windows WDDM root cause
- **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)** — Full map of every ArifiLabs engine innovation above upstream `b12898`
- **[Platforms & Portability](./docs/arifi/PLATFORMS.md)** — Windows + Linux Vulkan parity & OS boundary map
- **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)** — Clean upstream sync & regression gate procedure
- **[Engineering Decisions](./docs/arifi/DECISIONS.md)** — Why Vulkan > ROCm, linear DFlash2 > UBTree on 890M, Ora > ISTA on Inkling-2, etc.
- **[Native 0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16–32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)**

---

## License & Upstream Credit
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](./LICENSE)).
