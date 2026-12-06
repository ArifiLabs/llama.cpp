<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-hero.png" alt="ArifiLabs llama.cpp v1.2.1-b12977 — Portable Vulkan for All & AMD iGPUs (4B to 763B)" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan%20For%20All-0ea5e9" alt="Portable Vulkan For All" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
  <img src="https://img.shields.io/badge/Benchmarks-50%20Configs%20%7C%2073%2F73%20Wins-22c55e" alt="50 Configs | 73/73 Wins" />
</p>

---

## The 10-Second Version (`v1.2.1-b12977`)

Everyone says you need an H100, RTX 5090, or proprietary CUDA/ROCm lock-in to run frontier local AI.

**We build 100% portable `ggml-vulkan` for all Windows & Linux GPUs — tuned on mini-PC AMD integrated GPUs** (AMD Radeon 890M on Ryzen AI 9 HX 470 Windows AMDVLK & AMD Radeon 780M Linux Mesa RADV `wave64`) running **11 frontier model families from 4B to 763B** — plus **all 4 open-source Looped models + Loop4-HC v3.0** — with zero discrete GPU, zero CUDA/ROCm lock-in, and zero manual placement env vars.

- **35B `Qwen4-35B-A3B` Sparse Hybrid MoE + Native Vulkan Looped (`v4` & `Loop4-HC v3.0`)** → **`82.90 t/s` peak / `80.47 t/s` sweep** `DFlash2 Q8_0` (**`100.0%` 279/279 ceil acc**, **`44.59 t/s` peak / `43.88` sweep real coding `+49.0%`**, **`43.94` peak / `43.23` sweep long `+59.3%`**) · **`528.41 t/s` plain `pp2k` (`+34.4%`)** · **`497.61 t/s` prefill at `50K` (`3/3` needles)**, verified to `256K`/`512K` · **Looped-Qwen4 v4 (`T=3` / `72L`) + `DFlash2`:** **`31.89 t/s` code (`+58.0%`) / `42.10` ceil / `288.6` pp2k** · **`--loop-think-only`:** **`+47.2%` plain (`13.72 → 20.20 t/s`, exact)** · **Native `Loop4-HC v3.0` Zero-LoRA Depth-AttnRes + `--loop-prompt-split` (`+8.4%..+10.5%` prefill)**
- **763B `DeepSeek-V4.1-Flash-1017`** (`231.7 GiB`) → **`15.17 t/s`** **world-first native Vulkan 0-KV `DFly2-B6`** (`68.0` pp2k, built-in **Hyperflare** warm profile + wide-MoE `CPU_AHEAD`, `-39.4%` pool stall) · **`16.13 t/s`** `DSpark` peak · **`-57.9%`** 640K compute buffer — **zero manual flags**
- **39.8B `Flint-v1.1` Native `NVFP4`** (`21.1 GiB`) → **`41.34 t/s`** `llama-bench` (`40.23` server short · **`39.81` code** · **`39.92` ceil**) · **`816.92 t/s` bench `pp2048` (`+5.4%` Wave 5C)** · **`410.34 t/s` at `36K` (`+14.2%`, `3/3` needles)** · **`+17.0%` decode at `d=32K` (`28.21 t/s`)** via `FA_SCALAR MMQ` · **Linux SER7 780M `wave64`:** **`28.41 t/s` tg64 / `540.04 t/s` pp2k** · `Q4_K_M`: **`30.52` short / `650.4` pp2k (`+44.6%`)** ([full report](./docs/arifi/FLINT-V11-BENCHMARK.md))
- **26B `Inkling-2-Mini` Looped MoE (`0× CONT` Zero-Copy Depth Mix + `MMID BM128`)** → **`Ora-2.6bpw`:** **`50.58` ceil** · **`371.60` `DFlash2` pp2k (`+32.8%`)** · **`363.89` plain pp2k (`+31.7%`)** · `420.15` bench `pp2048` (`+17.1%` stacked) | **`ISTA GSQ-RCO IQ3_S` (`99.2%` base):** **`43.73` ceil (`+20.4%`)** · **`36.43` code** · **`370.67` pp2k (`+34.1%`, `c:4/4`)** · **`314.42` pp @ `32K` (`3/3` needles)** · `426.65` bench `pp2048`
- **460B `GLM-5.3-Flash` & 220B `Tencent Hy4-Flash`** → `GLM-5.3` **`15.43 t/s`** `DFlash2` / **`13.66 t/s`** native 0-KV `DFly2` / **`9.03` MTP / `8.73` DSpine2 code** (`77.3` pp2k, `4/4` exact) · `Hy4-Flash` **`21.26 t/s`** peak / **`13.57` code** native 0-KV `DFly2` (`115.0` pp2k, `4/4` exact)
- **Daily Drivers on Windows 890M & Linux 780M** → **`Ornith-1.5 35B`** `109.84` ceil / `49.08` code / `749` pp2k (**`32K` `494.31 pp` `+19.3%`, `3/3` needles**; `1.64×` faster `Q6_K down_proj`) · **`Nemotron-3.5 Bolt E4B`** **`62.82` ceil (`+35.5%`) / `53.16` code** / `24.90` plain `tg64` / **`+32.6%` `pp2048_d4k_q8`** (`HSK=512 FA_COOPMAT1` in 32 KB LDS) · **`Qwen3.8-27B Dense`** **`40.39` `DSpine-b16`** (`22.49` code, `4/4` exact, `146.5` plain pp2k) · **`Qwen3.5-4B`** `47.36` MTP n3 · **`Flash-Next 125B`** `35.37` (`31.05` code / `264` pp2k)

<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-x-card.png" alt="ArifiLabs llama.cpp v1.2.1-b12977 Visual Scorecard — Portable Vulkan on Radeon 890M & 780M iGPUs" width="100%" />
</p>

---

## What's New in `v1.2.1-b12977` (32 Commits Above `v1.2.0-b12944`)

- **Post-HC-Mix `next_layer_mix` Feature Capture for Causal `Qwen4-35B-A3B` `DFlash2` (`83e8fbe1ee`):** Captures `attn_mix.cur` instead of `hc_stream_mean` for causal `Qwen4` DFlash2 drafters (preserving `stream_mean` for `Flash-Next`) while removing 5 `hc_stream_mean` dispatches per pass — rocketing `Qwen4-35B-A3B + DFlash2` **`+49.0%` on coding (`43.88` sweep / `44.59` peak)**, **`+59.3%` on long prose (`43.23` / `43.94`)**, and **`+28.4%` on ceiling (`80.47` / `82.90`, `100.0%` 279/279 acc)**, and jumping `Looped-Qwen4 v4 + DFlash2` coding **`+58.0%` (`20.18 → 31.89 t/s`)**!
- **Wave 5C — FP16-WMMA `MUL_MAT_ID` `BM=128, BN=64, BS=256` Tile (`73c66c22a5`):** Doubles B-tile reuse and halves workgroups + NVFP4/IQ LUT inits inside 32 KB LDS (same 4 waves/CU occupancy) → `Flint_NVFP4 pp2048` **`+5.36%` (`816.92 t/s`)**, `Inkling_IQ3S pp2048` **`+4.65%` (`426.65 t/s`)**, `Inkling_Ora pp2048` **`+4.35%` (`420.15 t/s`)**.
- **Wave 5B — Zero-Copy `Inkling2` `depth_mix` `[d,T,Q]` + Prefill `loop_ctrl` + Prefill `SIGMOID_MUL` Keep (`6b8070c2a8`, `1300160af8`):** Eliminates **`200× CONT`** copies per pass (`0× CONT` on `pp2048`), adds prefill `INKLING2_LOOP_CTRL_NORM`/`APPLY`, preserves prefill `{SIGMOID, MUL}` (`>= 65536` elements), and unrolls `MAX_ROWS` in `ARIFI_VEC4` `inkling2_depth_mix.comp` for Mesa RADV ACO VGPR promotion → `Inkling pp2048` **`+11.1%..+12.2%`** (`+16%..+17%` stacked w/ W5C) and `Qwen4 pp2048 +1.4%`.
- **Wave 5A — `HSK>=512` `FA_COOPMAT1` in 32 KB LDS via `sfsh` PV Staging (`109b0a2c97`) + `FA_SCALAR d_split` (`d896aead42`):** Unlocks Cooperative Matrix Flash Attention for 512-dim heads inside RDNA3/3.5's 32 KB LDS (`Nemotron/Gemma4 E4B` `pp2048_d4k_q8` **`+32.56%`**, `DFlash` ceiling **`62.82 t/s` `+35.5%`**) and eliminates register spilling on `FA_SCALAR` (`Nemotron F16 tg64` **`24.90 t/s` `+6.3%`**).
- **Waves 4B–4E — Cross-Architecture Vulkan Fusions (`70c0f7d920`..`f053fecdb0`):** Zero-transpose `SSM_CONV_CONCAT`, gated `RMS_NORM_MUL_GATED`, dual-output `HC_POST_GATE_RMS_NORM_MUL`, GDN `RMS_NORM_SCALE`, and `SHEXP_GATE_ADD(2)`.
- **Waves 1–3 — Core Vulkan & Looped Upgrades (`2bfbda484f`..`d8f166ea85`):**
  - **Long-Context `FA_SCALAR MMQ` (DP4A) for `HSK<=128` Quantized KV (`7fb130c839`, `b98846ff51`):** `Flint-v1.1` decode **`+11.1%` @ `16K` (`32.68`)** and **`+17.0%` @ `32K` (`28.21`)**, `Inkling 32K +3.9%` (with short-ctx warmup pre-compile and automatic Mesa RADV `wave64` gating).
  - **`ARIFI_SUBROW` (`sub16`/`sub32`) for F32 `Q6_K`/`Q4_K` `MUL_MAT_ID` (`4a1c9f9d9e`):** `1.64×` faster `Ornith Q6_K down_proj` (`23.02 → 14.02 ms`, `p=16 +5.0%`, `Ornith 32K +13.6%`).
  - **Fused MoE `gate+up+SwiGLU` (`f0cac0aa14`), `TOPK_MOE_SIGMOID_NORM` (`0b31bd2fe2`, `-68%` Flint router), `IQ2_XS` DP4A MMVQ (`3e9db71a5f`, `2aa5621256`), and Early Last-Layer Token Crop (`122069ef82`, `e69dbb5331`).**
  - **Native `Loop4-HC v3.0` Zero-LoRA Depth-AttnRes + `--loop-prompt-split` (`5e539b3431`) + `--loop-think-only` (`d836308da9`):** Full native Vulkan ecosystem support for recurrent-depth adapters, cutting the 2× loop latency overhead (`--loop-think-only` **`+47.2%` plain**, `exact=True`; `--loop-prompt-split` **`+8.4%..+10.5%` prefill**).
  - **Upstream PR Ports:** `#33702`, `#33778`, `#32957`, `#33683`, `#33705`, `#33701`, `#33734`, `#29143`, `#33800` (RDNA3/4 vision encoder), `#33786` (`qwen4exp` control vectors).
- **Dual-Rig Zero-Quality-Loss Gate:** X1 `test-alloc` + `test-chat` + **`25,086 / 25,491`** full `Vulkan0` `test-backend-ops` (`0` failures on any added/modified op) · SER7 Linux RADV `wave64` **`2,901/2,901`** `Vulkan0` TBO + `34/34` `test-alloc` + `test-chat` PASS · **4/4 High-Ctx `3/3` Multi-Needle Recall PASS** (all 4 at new all-time prefill records: `Qwen4 50K 497.6`, `Flint 36K 410.3`, `Ornith 32K 494.3`, `Inkling 32K 314.4`) · **`0` AMDGPU resets**.

---

## Supported Features, Speculative Drafters, Quants & Platforms (At a Glance)

Everything below works natively in **`ggml-vulkan`** on **Windows x64 & Linux x64** with **zero vendor lock-in** and **zero manual placement env vars**:

| Category | Supported in `ArifiLabs/llama.cpp v1.2.1-b12977` | Key Flags / Notes |
|---|---|---|
| **Speculative Decoding Engines** | **`DFlash`** · **`DFlash2`** (+ **`next_layer_mix` Qwen4 capture** + **Exact Bellman DP**) · **`DSpark`** · **`DSpine-b16`** · **Native 0-KV `DFly2`** (`DeepSeek-V4.1`, `GLM-5.3`, `Hy4-Flash`) · **`MTP / NextN`** (+ `--spec-chain` & `d2t` vocab trim) · **`EAGLE-3`** · **`LiliCorr`** · **`ngram-*`** | `--spec-type draft-dflash2\|draft-dspark\|draft-dfly2\|draft-mtp\|draft-eagle3\|draft-lilicorr`, `--spec-draft-n-max`, `--spec-draft-p-min`, `LLAMA_DFLASH2_DP=1` |
| **Recurrent Depth & Adapters (4/4 Looped + Loop4-HC v3.0)** | **Native `--loop-adapter`** (`Qwen4-35B-A3B` Open-Channel v4 & **Loop4-HC v3.0**, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash` — raw `.safetensors`, `F32`/`BF16`/`F16`/`Q8_0`) · **`--loop-think-only`** · **`--loop-prompt-split`** · **`LoopCD-Hidden`** · **Live `--lora`** on `NVFP4`/quantized models | `--loop-adapter <path.safetensors> --loop-passes 2..8 --loop-think-only --loop-prompt-split --loop-cd-omega 0.15` |
| **Giant-Model Memory Tech (100B–763B+)** | **Auto NVMe MoE Expert Pool** (`arifi_auto_moe_pool`, built-in **Hyperflare** warm profile + SLRU + wide-MoE `CPU_AHEAD` + async transfer queue) · **Lazy Disk Engram** (`0` VRAM wasted on 64B–196B tables, incl. `f8_e4m3`) · **Idle VRAM/GTT Eviction** | Engages automatically when model > VRAM; `--sleep-idle-seconds 300` frees GTT/VRAM while idle and keeps `/health` `200` |
| **Hardware-Accelerated Quants (Vulkan)** | **DP4A (`q8_1`) MMVQ + `id` + `idg` + `BM=128×64` FP16-WMMA MMID + `ARIFI_SUBROW`:** `NVFP4`, `MXFP4`, `IQ1_S`/`IQ1_M` (`2.76×`), `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL` (`K=32`), `IQ4_XS`, `Q2_K`–`Q6_K`, `Q4_0`/`Q5_0`/`Q8_0` · **Driver-Aware RDNA3/3.5 Prefill** · **Community Quants:** `GSQ-RCO`, `Ora`, `Unsloth UD`, `Maya-S` | 100% stock HuggingFace GGUF compatibility (zero proprietary weight formats required) |
| **Cross-Model Vulkan Fusions** | **`SSM_CONV_CONCAT`** · **`RMS_NORM_MUL_GATED`** · **`HC_POST_GATE_RMS_NORM_MUL`** · **`RMS_NORM_SCALE`** · **`SHEXP_GATE_ADD`** · **`GATE_UP_SWIGLU` MoE** · **`TOPK_MOE_SIGMOID_NORM`** · **`MOE_WEIGHTED_SUM`** (`T>=16`) · **`AMAX_SCALE`** · **`FA_COOPMAT1 HSK>=512` (32 KB LDS)** · **`FA_SCALAR MMQ` (`d>=4K`)** · **Zero-Copy `Inkling2` (`0× CONT`)** · **Quantized Sparse FA** | Active automatically out of the box (every fusion has a clean env kill-switch) |
| **Zero-Quality-Loss Verification** | Automated release gate (`bench/arifi_release_gate.py`): `test-backend-ops` (`25,086` X1 + `2,901` SER7) + decode-path KLD + `TOKENS_EXACT` + `32K–256K` `3/3` multi-needle recall | Every optimization is blocked if decode KLD or long-context recall drifts |
| **Platforms & Hardware** | **Windows 11 x64** (AMD Radeon 890M / Strix Halo / RDNA3+ / NVIDIA / Intel) · **Linux x64** (Mesa RADV 780M `wave64` / 890M / Strix Halo / dGPUs — zero placement env vars) | Portable Vulkan SDK for all, zero ROCm/CUDA lock-in |

---

## Copy-Paste Launch Recipes (`v1.2.1-b12977`)

### 1. Qwen4-35B-A3B (`82.90` ceil / `44.59` code / `528.4` pp2k / `497.6` pp @ `50K` · Looped `v4` & `Loop4-HC v3.0`)
```bash
# Stock Qwen4-35B-A3B + DFlash2 Q8_0 (82.90 peak / 80.47 sweep ceil 100% acc, 44.59 peak / 43.88 sweep code, 43.94 long)
llama-server -m Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Add Looped-Qwen4 v4 T=3 (31.89 code / 42.10 ceil) or Loop4-HC v3.0 (+ --loop-think-only / --loop-prompt-split):
#   --loop-adapter loop_adapter_mlx.safetensors --loop-passes 3 --loop-think-only
#   --loop-adapter loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors --loop-prompt-split
```

### 2. DeepSeek-V4.1-Flash-1017 763B (`15.17 t/s` 0-KV DFly2-B6 · `16.13` DSpark · 0 manual env vars)
```bash
# Auto NVMe MoE pool + Hyperflare warm profile + lazy disk Engram engage automatically
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 8192
```

### 3. RecursiveSI Flint-v1.1 39.8B Native `NVFP4` (`41.34` bench / `40.23` short / `816.9` bench pp2k / `410.3` pp @ `36K`)
```bash
# Native QAD+OPD NVFP4 beats PTQ Q4_K_M by +31–39% speed AND -21.8% WikiText-2 PPL (36K 3/3 needles PASS)
llama-server -m Flint-v1.1-NVFP4.gguf \
  -dev Vulkan0 -ngl 999 -np 1 -c 16384 \
  -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048
```

### 4. Inkling-2-Mini 26B Looped MoE (`43.73` IQ3_S ceil / `50.58` Ora ceil / `371.6` pp2k / `0× CONT`)
```bash
# 99.2% Base Quality Tier (ISTA GSQ-RCO IQ3_S, 11.43 GB) + DFlash2 Q8_0 (43.73 ceil / 36.43 code / 370.7 pp2k, c:4/4)
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  -md IncoAI-DFlash2-b12843-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384
```

### 5. Qwen3.8-27B Dense (`40.39` DSpine-b16 · `22.49` code `4/4` exact · Native Vulkan Looped T=2 `+17.2%` vs stock)
```bash
llama-server -m Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
  -md Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 15 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384
```

### 6. Ornith-1.5-35B-A3B (`109.84` ceil / `49.08` code · `749` pp2k · `32K` `494.3 pp` `3/3` needles)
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

### 8. Qwen3.8-Flash-Next 125B (`35.37` ceil / `31.05` code), Nemotron-3.5 Bolt E4B (`62.82` ceil) & Qwen3.5-4B (`47.36` MTP3)
```bash
# Qwen3.8-Flash-Next 125B + DFlash2 Q8_0 (add --loop-adapter ckpt_final.safetensors --loop-passes 2 for Looped T=2)
llama-server -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  -md Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 5 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Nemotron-3.5-Bolt-E4B IQ4_NL + DFlash Q8_0 (53.16 code / 62.82 ceil / +32.6% HSK512 FA CM1)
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

## Full Verified Benchmark Table (`v1.2.1-b12977` · All 11 Families · Zero Blanks)

> **Radical Transparency Rule:** Every number below was measured on a quiet, settled **Minisforum AI X1 Pro-470** (AMD Ryzen AI 9 HX 470 · **AMD Radeon 890M** · 96 GB DDR5-5600 · Samsung 9100 PRO NVMe · `ggml-vulkan` · **`v1.2.1-b12977`**, engine `1300160af8`) plus Linux **Beelink SER7 Pro** (**AMD Radeon 780M** · Mesa RADV `wave64`) with `temperature=0` and exact output verification (`TOKENS_EXACT`). Prompts are **never** blended.

| Model Family & Quant | Best Mode / Drafter | Real Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`pp2k`) | Dual-Rig & Verification Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe + Hyperflare + **0-KV `DFly2-B6`** / `DSpark` | **8.37** | **14.32** *(DSpark)* | **8.35** | **15.17** *(DFly2)* · **16.13** *(DSpark)* | **68.0** | Built-in Hyperflare warm profile (`-39.4%` stall), `0` env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | Auto NVMe + **`DFlash2`** / **0-KV `DFly2`** / `DSpine2` / `MTP` | **9.03** *(MTP)* · **8.73** *(DSpine2)* | **10.81** *(MTP)* | **8.14** *(MTP)* | **15.43** *(DF2)* · **13.66** *(DFly2)* | **77.3** | `4/4 TOKENS_EXACT` on MTP & 0-KV DFly2 · `109 GB` 3-bit `8.59` |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan **0-KV `DFly2 Q8_0`** | **13.57** | **9.81** | **10.46** | **21.26** | **115.0** | World-first Vulkan 0-KV `DFly2` · `4/4 TOKENS_EXACT` |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` / `Q4_0` (`Looped T=2`: `27.83`) | **31.05** | **27.68** | **23.43** | **35.37** | **264.1** | `HC_POST_GATE_RMS_NORM_MUL` · Looped T=2 native Vulkan |
| **Qwen4-35B-A3B** (`UD-IQ3_S`, Sparse Hybrid MoE) | **`DFlash2 Q8_0 n7` (`next_layer_mix`)** · **`50K` Sparse** | **44.59** *(43.88 sweep)* | **26.22** *(plain)* | **43.94** *(43.23 sweep)* | **82.90** *(80.47 sweep)* | **528.4** *(plain)* · **483.2** *(DF2)* | **`100%` ceil acc** · **`50K` `497.61 pp` (`3/3` needles)** · verified `256K`/`512K` |
| **Looped-Qwen4-35B-A3B `v4` / `Loop4-HC v3.0`** (`T=3` / `72L`) | Native Vulkan + `DFlash2 Q8_0` · `--loop-think-only` | **31.89** *(+58%)* | **15.01** *(20.2 LTO)* | **20.09** | **42.10** | **288.6** *(v4)* · **308.5** *(v3 split)* | **`+47.2%` `--loop-think-only` exact** · **`+8.4%..+10.5%` `--loop-prompt-split`** |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (`MMID BM128` + `FA_MMQ` + `AMAX_SCALE`) | **39.81** *(NVFP4)* · **30.14** *(Q4)* | **40.23** *(41.34 bench)* · **30.52** *(Q4)* | **39.55** *(NVFP4)* · **30.27** *(Q4)* | **39.92** *(NVFP4)* · **30.20** *(Q4)* | **645.6** *(816.9 bench)* · **713.6** *(Q4)* | **`36K` `410.34 pp` `3/3` needles** · **`32K` `+17%` FA MMQ** · SER7 `28.41 tg / 540 pp` |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` (`n15` ceil) · `IQ2_XXS` `44.5` plain | **49.08** | **41.16** | **38.30** | **109.84** *(109.1 live)* | **749.0** | **`32K` `494.31 pp` (`+19.3%`, `3/3` needles)** · `1.64×` `Q6_K down_proj` |
| **Inkling-2-Mini 26B** (`Ora-2.6bpw` / **`ISTA GSQ-RCO IQ3_S`**) | `IncoAI DFlash2 Q8_0` (`0× CONT` + `MMID BM128`) | **36.43** *(IQ3_S)* · 27.13 *(Ora)* | **36.14** *(Ora)* · 22.82 *(Ora plain)* | **35.14** *(Ora)* · 22.79 *(Ora plain)* | **50.58** *(Ora)* · **43.73** *(IQ3_S)* | **371.6** *(Ora)* · **370.7** *(IQ3_S)* | **`426.7` bench `pp2048` (`+16.1%`)** · **`32K` `314.4 pp` (`3/3`)** · `c:4/4` exact |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL` / `Looped T=2`) | Native Vulkan **`DSpine-b16`** / `DFlash2` | **22.49** *(IQ3_S)* · **20.88** *(Q4)* | **16.94** | **19.18** | **40.39** *(IQ3_S)* · **31.47** *(Q4)* | **170.0** *(146.5 plain)* | **`4/4 TOKENS_EXACT`** · Looped T=2 `+17.2%` vs stock |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0 n3` / Plain (`HSK=512 FA_COOPMAT1`) | **53.16** | **38.73** *(24.9 plain)* | **35.46** | **62.82** *(+35.5%)* | **1,358.2** *(pp2k)* · **1,405.0** *(pp512)* | **`+32.6%` `pp2048_d4k_q8` (32 KB LDS)** · SER7 780M `1,043.4 pp512` / `20.45 tg` |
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
- **[Verified Settled Performance (`v1.2.1-b12977`)](./docs/arifi/PERFORMANCE.md)** — Complete 11-family dual-rig scoreboard & high-context recall gates
- **[Flint 1.1 NVFP4 Benchmark & Upstream Windows UMA Report](./docs/arifi/FLINT-V11-BENCHMARK.md)** — Full `NVFP4` vs `Q4_K_M` speed, WikiText-2 PPL, C++20 diff, and upstream Windows WDDM root cause
- **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)** — Full map of every ArifiLabs engine innovation above upstream `llama.cpp`
- **[Platforms & Portability](./docs/arifi/PLATFORMS.md)** — Windows 890M + Linux 780M `wave64` Vulkan parity & OS boundary map
- **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)** — Clean upstream sync & zero-quality-loss regression gate
- **[Engineering Decisions](./docs/arifi/DECISIONS.md)** — Architectural decisions & measured trade-offs
- **[Native 0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16–32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)**

---

## License & Upstream Credit
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](./LICENSE)).
