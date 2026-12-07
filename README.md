<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-hero.png" alt="ArifiLabs llama.cpp v1.2.2-b12985 — Native Vulkan PHOTON-Hopfield + D-MTP on Integrated GPUs (4B to 763B)" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan%20For%20All-0ea5e9" alt="Portable Vulkan For All" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
  <img src="https://img.shields.io/badge/Benchmarks-59%20Configs%20%7C%2076%2F76%20Wins-22c55e" alt="59 Configs | 76/76 Wins" />
  <img src="https://img.shields.io/badge/Policy-100%25%20End--to--End%20llama--server-f97316" alt="100% End-to-End llama-server" />
</p>

---

## The 10-Second Version (`v1.2.2-b12985`)

Everyone says you need an H100, RTX 5090, or proprietary CUDA/ROCm lock-in to run frontier local AI.

**We build 100% portable `ggml-vulkan` for all Windows & Linux GPUs — dual-rig verified on mini-PC AMD integrated GPUs** (Windows 11 AMD Radeon 890M on Ryzen AI 9 HX 470 & Linux Mesa RADV `wave64` AMD Radeon 780M) running **11 frontier model families from 4B to 763B** — plus **all 4 open-source Looped models + Loop4-HC v3.0**, **Native Vulkan PHOTON-Hopfield**, and **Native Vulkan D-MTP** — with **zero discrete GPU, zero CUDA/ROCm lock-in, and zero manual env vars**.

- **World-First Native Vulkan PHOTON-Hopfield (`#8511` QSA Residual + `#8510` Dense-KV Routing · 5 `wave16`/`32`/`64` Shaders · 100% Opt-In, `0` Overhead OFF)** →
  - **28K Dense-KV Routing (`--photon-open 0.05`):** **`1.59×` F16 (`10.65 → 16.92 t/s`)** and **`1.47×` Q8_0 (`11.81 → 17.36 t/s`)** on Windows 890M (`Qwen3-4B`, **`36/36` needles = `100%`**, `0%` pp overhead, `EXACT_MATCH` @ `1.0`) · **`1.30–1.36×` F16 (`18.15–19.05 t/s`, `36/36` needles, `12/12` multi-slot zero contamination)** on Linux SER7 780M (`MiniCPM5-2B`, 42 FA layers).
  - **12.2K Sparse QSA Residual (`--qsa-photon --qsa-photon-topk 64..512`):** **`+11.5%` Q8_0 prefill (`532.9` vs `477.8`)** on Windows 890M (`3/3` needles, exact D-MTP parity) · **`+13.1%` Q8_0 prefill (`387.6 t/s`)** and **`+9.2–12.4%` DFlash2 decode (`35.91–36.96 t/s`, `85.1%` acc)** on Linux SER7 780M (**`51/51` needles**, bit-exact SHA across `stock`/`photon`/`topk 512`/`topk 256`).
- **35B `Qwen4-35B-A3B` Sparse Hybrid MoE + Native Vulkan `D-MTP` Cascade + Looped `v4` / `Loop4-HC v3.0`** →
  - **Native Vulkan `D-MTP Q8_0`:** **`64.70 t/s` at `10.2K` warm context (`95.5%` acc, `2.0×` faster than DFlash2, `6/6` bit-exact)** · **`72.44` ceil / `41.56` long / `41.13` coding**.
  - **New All-Time Server Prefill Records:** **`604.66 t/s` plain `pp2k` (`+14.4%` vs `v1.2.1`)**, **`557.31 t/s` DFlash2 `pp2k` (`+15.3%`)**, **`509.50 t/s` at `50K` (`3/3` needles)**, verified to `256K`/`512K`.
  - **Compact `GSQ-RCO IQ3_XXS` (`--lazy-mode on`, `18.1 GiB` GPU / `2.66 GiB` RSS):** **`76.33` ceil / `41.92` coding / `537.0` pp2k** on X1 890M, and **`192/196 = 98.0%`** official Home Assistant `datasets/assist-mini` tool-calling accuracy on Linux SER7 780M!
  - **New Speculative & Thinking Controls:** **`--temp-think`** (independent temperature for `<think>` vs final answer) + **`--spec-prompt-copy`** (zero-overhead long-context prompt/code copying).
- **Frontier Giants on a Mini-PC (Zero Manual Flags)** →
  - **763B `DeepSeek-V4.1-Flash-1017`** (`231.7 GiB` NVMe): **`15.51 t/s` peak / `15.23` sweep** world-first native Vulkan 0-KV `DFly2-B6` (**`8.52` coding**), **`16.13 t/s`** `DSpark`, built-in **Hyperflare** warm profile + lazy Engram.
  - **460B `GLM-5.3-Flash`** (`85.4 GB` NVMe): **`9.14` coding (`+47.7%` vs `6.19`) / `14.08` ceil / `72.07` pp2k** (`DFlash2 r0831`), **`9.43` short / `9.13` coding / `13.48` ceil / `72.50` pp2k** (`DSpine2 Q8_0`), **`13.66`** 0-KV `DFly2`, `4/4` exact.
  - **220B `Tencent Hy4-Flash`** (`49.3 GiB` + `59 GiB` lazy Engram): **`21.26 t/s` peak / `13.57` coding** native Vulkan 0-KV `DFly2`.
  - **125B `Qwen3.8-Flash-Next`**: **`35.37` ceil / `30.52` coding** (`DFlash2`), **`22.96` coding** (`Looped T=2`, new record).
- **Daily Drivers & Dual-Rig Linux 780M Parity (`8,167/8,167` Vulkan0 TBO, `0` Resets, `0` Env Vars)** →
  - **`Flint-v1.1 39.8B NVFP4`**: **`708.78 t/s` end-to-end server `pp2k` (`+9.8%` record)**, **`39.4–40.9` plain decode**, **`403.95 pp / 21.32 tg` @ `36K` (`3/3` needles)**; `Q4_K_M` **`793.48` server `pp2k` (`+11.2%` record)**; SER7 780M **`28.41 tg / 540.0 pp2k`** ([full report](./docs/arifi/FLINT-V11-BENCHMARK.md)).
  - **`Inkling-2-Mini 26B`**: `GSQ-RCO IQ3_S` **`44.36` ceil / `36.61` coding / `383.91` pp2k** (all 3 new records · `32K` `313.7 pp` `3/3` needles); `Ora 2.6bpw` **`50.76` LoopCD (`--loop-cd-omega 0.5`, `+79.5%`) / `50.75` DF2 / `377.2` pp2k**; SER7 780M **`201.22 pp2k` (`+11.3%`)**.
  - **`Ornith-1.5 35B`**: **`109.09` ceil (`109.84` peak) / `777.32` Q4 plain pp2k / `785.99` IQ2_XXS pp2k / `492.1` @ `32K` (`3/3` needles)**; SER7 780M **`58.41` peak ceil / `333.8` pp2k**.
  - **`Qwen3.8-27B Dense`**: **`40.44` DSpine-b16 ceil record (`ISTA IQ3_S`)**, **`21.24` code (`UD-Q4_K_XL` DSpine)**, **`19.25` code (`IQ3_XXS DF2 N=12`)**, `4/4` exact.
  - **`Nemotron-3.5 Bolt E4B`**: **`53.30` coding / `61.47` ceil (`62.82` peak) / `1,347` pp2k** (`IQ4_NL`); SER7 780M **`30.26` coding / `27.23` short / `982.0` pp2k**.
  - **`Qwen3.5-4B Q5_K_M`**: **`752.41` plain `pp2k` record / `40.30` MTP3 coding / `48.69` ceil**.

<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-x-card.png" alt="ArifiLabs llama.cpp v1.2.2-b12985 Visual Scorecard — End-to-End llama-server on Radeon 890M & 780M iGPUs" width="100%" />
</p>

---

## What's New in `v1.2.2-b12985` (7 Engine Commits Above `v1.2.1-b12977`)

- **Native Opt-In Vulkan PHOTON-Hopfield (`afbad97894` — `#8511` QSA Residual + `#8510` Dense-KV Routing):**
  - Clean-room MIT native Vulkan implementation using **5 new GLSL compute shaders** (`wave16`/`32`/`64` safe, zero overhead when OFF):
    1. **QSA Hopfield Residual (`--qsa-photon`, `--qsa-photon-topk N`):** Replaces truncated sparse-attention tail mass via Hopfield-weighted compressed residual blocks, letting `Qwen4-35B-A3B` cap top-K to `64–512` for **`+11.5–13.1%` 12.2K prefill** and **`+9.2–12.4%` DFlash2 decode** with **`51/51` needles (`100%`)** and bit-exact SHA parity!
    2. **Dense-KV Hierarchical Block Routing (`--photon-open R`):** Training-free block-max key-norm + Hopfield summary routing cuts 28K KV bandwidth **`1.47–1.59×`** on Windows 890M (`Qwen3-4B`) and **`1.30–1.36×`** on Linux 780M (`MiniCPM5-2B`) with **`36/36` needles (`100%`)**, **`EXACT_MATCH` at `1.0`**, **`0%` prefill overhead**, and **`12/12` zero-contamination multi-slot** safety!
- **Native Vulkan `D-MTP` Cascade + Long-Context Unified-KV Sync (`2974aac066`, `ef0958f2d1`):**
  - Runs `D-MTP` speculative drafters natively on `ggml-vulkan`, fixing `>4K` unified KV alignment, multi-chunk prefill (`-b`), and idle-slot synchronization.
  - **`Qwen4-35B-A3B UD-IQ3_S + D-MTP Q8_0`** hits **`64.70 t/s` at `10.2K` warm context (`95.5%` acceptance, `2.0×` faster than `DFlash2`, `6/6` bit-exact)** and **`72.44` ceiling / `41.56` long / `41.13` coding**.
- **Independent Thinking Temperature & Prompt-Copy Speculation (`2974aac066`):**
  - **`--temp-think <float>`:** Applies an independent sampling temperature inside `<think>…</think>` reasoning spans while keeping crisp deterministic/low-temp final answers.
  - **`--spec-prompt-copy`:** Zero-cost n-gram prompt-copy matching for editing, refactoring, and long-context grounding.
- **Wave 1 — Expert-Grouped `MUL_MAT_ID_PACKED` + `ARIFI_SUBROW` + Fused `idp_gu` (`96507037ca`):**
  - Packs expert-sorted rows and fuses MoE `gate+up` packed dispatch on Vulkan → launches **all-time server `pp2k` records across 7 models**: `Qwen4` **`604.66` (`+14.4%`)**, `Flint NVFP4` **`708.78` (`+9.8%`)**, `Flint Q4_K_M` **`793.48` (`+11.2%`)**, `Ornith` **`777.32` / `785.99`**, `Inkling` **`383.91`**, `Qwen3.5-4B` **`752.41`**, and `GLM-5.3` **`9.14` DF2 coding (`+47.7%`) / `9.13` DSpine2 coding**!
- **Wave 2A (`5efed8afc3`) + Wave 2D (`e8ccb73167`) + Automatic `!is_radv` Dual-Driver Guards (`6315db706b`):**
  - Enables `Q5_K`/`Q6_K` INT8-CoopMat1 on RDNA3 AMDVLK and `128×128` F32 long-K tiles for `m ∈ (32, 64]`, while **automatically gating both off on Linux Mesa RADV `wave64`** so Linux users get **zero GPU hangs, zero env vars, and `+11.3%` Inkling / `+8.6%` Nemotron 780M gains out of the box**.
- **Dual-Rig Zero-Quality-Loss Gate — 100% GREEN:**
  - **Windows 890M:** `os-check` PASS · `test-alloc` PASS · `test-chat` PASS · `Vulkan0` `test-backend-ops` (`MUL_MAT_ID`, `MUL_MAT`, `FLASH_ATTN_EXT`) PASS · **`12/12` High-Ctx Multi-Needle Recall PASS** (`Qwen4 50K 509.5`, `Flint 36K 404.0`, `Ornith 32K 492.1`, `Inkling 32K 313.7`) · **`0` resets**.
  - **Linux SER7 780M Mesa RADV `wave64`:** `os-check` PASS · `test-alloc` `30/30` PASS · `test-chat` PASS · **`8,167 / 8,167` Vulkan0 TBO PASS** (`MUL_MAT_ID` `1,312/1,312`, `MUL_MAT` `843/843`, `FLASH_ATTN_EXT` `6,012/6,012`) · **`51/51` QSA + `36/36` Dense needles PASS** · **`0` AMDGPU resets**.

---

## Supported Features, Speculative Drafters, Quants & Platforms (At a Glance)

Everything below works natively in **`ggml-vulkan`** on **Windows x64 & Linux x64** with **zero vendor lock-in** and **zero manual placement env vars**:

| Category | Supported in `ArifiLabs/llama.cpp v1.2.2-b12985` | Key Flags / Notes |
|---|---|---|
| **Long-Context Sparse Attention (NEW)** | **Native Vulkan PHOTON-Hopfield:** QSA Hopfield Residual (`#8511`, `Qwen4-35B-A3B`) + Hierarchical Dense-KV Routing (`#8510`, any FA model) · 5 `wave16`/`32`/`64` GLSL shaders · `0` overhead OFF | `--qsa-photon --qsa-photon-topk 256` · `--photon-open 0.05` (`1.0` = exact baseline) |
| **Speculative Decoding Engines** | **Native Vulkan `D-MTP`** (`64.7 t/s` @ 10.2K) · **`DFlash`** · **`DFlash2`** (`next_layer_mix` + **Exact Bellman DP**) · **`DSpark`** · **`DSpine-b16`** · **Native 0-KV `DFly2`** (`DeepSeek-V4.1`, `GLM-5.3`, `Hy4-Flash`) · **`MTP / NextN`** · **`EAGLE-3`** · **`LiliCorr`** · **`--spec-prompt-copy`** | `--spec-type draft-dflash2\|draft-dspark\|draft-dfly2\|draft-mtp\|draft-eagle3`, `--spec-prompt-copy`, `--temp-think`, `--spec-draft-p-min` |
| **Recurrent Depth & Adapters (4/4 Looped + Loop4-HC v3.0)** | **Native `--loop-adapter`** (`Qwen4-35B-A3B` Open-Channel v4 & **Loop4-HC v3.0**, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `DeepSeek-V4.1-Flash` — raw `.safetensors`, `F32`/`BF16`/`F16`/`Q8_0`) · **`--loop-think-only`** (`+47.2%`) · **`--loop-prompt-split`** (`+10.5%`) · **`LoopCD-Hidden`** (`--loop-cd-omega`, `50.76` Inkling) · **Live `--lora`** | `--loop-adapter <path.safetensors> --loop-passes 2..8 --loop-think-only --loop-prompt-split --loop-cd-omega 0.5` |
| **Giant-Model Memory Tech (100B–763B+)** | **Auto NVMe MoE Expert Pool** (`arifi_auto_moe_pool`, built-in **Hyperflare** warm profile + SLRU + wide-MoE `CPU_AHEAD` + async transfer queue) · **Lazy Disk Engram** (`--lazy-mode on`, `0` VRAM wasted on 64B–196B tables, incl. `f8_e4m3`) · **Idle VRAM/GTT Eviction** | Engages automatically when model > VRAM; `--lazy-mode on` keeps Qwen4 in `18.1 GiB` GPU / `2.66 GiB` RSS; `--sleep-idle-seconds 300` |
| **Hardware-Accelerated Quants (Vulkan)** | **`MUL_MAT_ID_PACKED` + `idp_gu` + `BM=128×64` FP16-WMMA + `Q5_K`/`Q6_K` CM1 (`!is_radv` guarded) + `ARIFI_SUBROW` + DP4A MMVQ:** `NVFP4` (quality-clean F32/F16 guard), `MXFP4`, `IQ1_S`/`IQ1_M` (`2.76×`), `IQ2_XXS`–`IQ4_XS`, `Q2_K`–`Q6_K`, `Q4_0`/`Q5_0`/`Q8_0` · `GSQ-RCO`, `Ora`, `Unsloth UD`, `Maya-S` | 100% stock HuggingFace GGUF compatibility (zero proprietary weight formats required) |
| **Cross-Model Vulkan Fusions** | **`SSM_CONV_CONCAT`** · **`RMS_NORM_MUL_GATED`** · **`HC_POST_GATE_RMS_NORM_MUL`** · **`RMS_NORM_SCALE`** · **`SHEXP_GATE_ADD`** · **`GATE_UP_SWIGLU` MoE** · **`TOPK_MOE_SIGMOID_NORM`** · **`MOE_WEIGHTED_SUM`** (`T>=16`) · **`AMAX_SCALE`** · **`FA_COOPMAT1 HSK>=512` (32 KB LDS)** · **`FA_SCALAR MMQ`** · **Zero-Copy `Inkling2` (`0× CONT`)** · **Early Last-Layer Crop** | Active automatically out of the box with driver-aware AMDVLK / Mesa RADV `wave64` dispatch |
| **Zero-Quality-Loss Verification** | Dual-rig release gate: **`8,167/8,167` SER7 Linux Vulkan0 TBO** + X1 AMDVLK TBO + decode-path KLD + `TOKENS_EXACT` + `12/12` `32K–50K` multi-needle recall + `51/51` QSA & `36/36` Dense PHOTON needles + **`98.0%` official HA `assist-mini`** | **100% end-to-end `llama-server`** numbers — never synthetic `llama-bench` cherry-picking |
| **Platforms & Hardware** | **Windows 11 x64** (AMD Radeon 890M / Strix Halo / RDNA3+ / NVIDIA / Intel) · **Linux x64** (Mesa RADV 780M `wave64` / 890M / Strix Halo / dGPUs — zero env vars, `0` resets) | Portable Vulkan SDK for all, zero ROCm/CUDA lock-in |

---

## Copy-Paste Launch Recipes (`v1.2.2-b12985`)

### 1. Native Vulkan PHOTON-Hopfield (`1.59×` 28K Dense KV · `+13.1%` QSA Prefill · 0 Overhead OFF)
```bash
# Dense-KV Hierarchical Routing (#8510): 1.59x 28K F16 / 1.47x Q8_0 on 890M, 1.36x on 780M (36/36 needles, 100% recall)
llama-server -m Qwen3-4B-Q4_K_M.gguf \
  --photon-open 0.05 -dev Vulkan0 -ngl 999 -fa on -c 32768

# Qwen4-35B-A3B QSA Hopfield Residual (#8511): +11.5-13.1% 12.2K pp & +12.4% DFlash2 tg (51/51 needles, bit-exact)
llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --qsa-photon --qsa-photon-topk 256 --lazy-mode on \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 1024 -ub 1024 -c 16384
```

### 2. Qwen4-35B-A3B + Native Vulkan `D-MTP` (`64.70 t/s` @ 10.2K · `604.7` plain pp2k · `509.5` @ 50K)
```bash
# Native Vulkan D-MTP Cascade (64.70 t/s @ 10.2K warm ctx = 2.0x DFlash2, 6/6 exact; 72.44 ceil / 41.56 long)
llama-server -m Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  -md dmtp-Qwen4-35B-A3B-Q8_0.gguf --lazy-mode on \
  --temp-think 0.6 --spec-prompt-copy \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Add Looped-Qwen4 v4 T=3 (50.37 ceil / 31.37 code) or Loop4-HC v3.0 (+ --loop-think-only / --loop-prompt-split):
#   --loop-adapter loop_adapter_mlx.safetensors --loop-passes 3 --loop-think-only
#   --loop-adapter loop4hc_v30_qwen4_35b_zero_lora_fp32.safetensors --loop-prompt-split
```

### 3. DeepSeek-V4.1-Flash-1017 763B (`15.51` peak / `15.23` sweep 0-KV DFly2-B6 · `8.52` coding · 0 env vars)
```bash
# Auto NVMe MoE pool + Hyperflare warm profile + lazy disk Engram engage automatically
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 8192
```

### 4. RecursiveSI Flint-v1.1 39.8B Native `NVFP4` (`708.8` server pp2k · `39.6–40.9` plain · `404.0 pp / 21.3 tg` @ 36K)
```bash
# Native QAD+OPD NVFP4 beats PTQ Q4_K_M by +31% decode AND -21.8% WikiText-2 PPL (36K 3/3 needles PASS)
llama-server -m Flint-v1.1-NVFP4.gguf \
  -dev Vulkan0 -ngl 999 -np 1 -c 16384 \
  -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048
```

### 5. Inkling-2-Mini 26B (`44.36` IQ3_S / `50.76` LoopCD · `383.9` pp2k · `0× CONT`)
```bash
# 99.2% Base Quality Tier (ISTA GSQ-RCO IQ3_S, 11.43 GB) + DFlash2 Q8_0 (44.36 ceil / 36.61 code / 383.9 pp2k)
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  -md IncoAI-DFlash2-b12843-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Optional LoopCD contrastive recurrent boost (Ora 2.6bpw -> 50.76 ceil / 377.2 pp2k):
#   --loop-cd-omega 0.5
```

### 6. Qwen3.8-27B Dense (`40.44` DSpine-b16 · `21.24` Q4 code) & Ornith-1.5-35B (`109.1` ceil · `777.3` pp2k)
```bash
# Qwen3.8-27B Dense + Native Vulkan DSpine-b16 (40.44 ceil / 4/4 exact)
llama-server -m Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
  -md Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 15 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Ornith-1.5-35B-A3B + DFlash2 Q4_K_M (109.09 ceil / 777.3 plain pp2k / 492.1 @ 32K 3/3 needles)
llama-server -m Ornith-1.5-35B-Q4_K_M.gguf \
  -md Ornith-1.5-35B-A3B-DFlash2-Q4_K_M.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 15 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384
```

### 7. GLM-5.3-Flash 460B (`9.14` DF2 / `9.13` DSpine2 code · `13.66` 0-KV DFly2) & Tencent Hy4-Flash 220B (`21.26` peak)
```bash
# GLM-5.3-Flash 460B + DSpine2 Q8_0 (9.43 short / 9.13 code / 13.48 ceil / 72.50 pp2k)
llama-server -m GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf \
  -md GLM-5.3-Flash-DSpine2-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 8192

# Hy4-Flash 220B + Native 0-KV DFly2 Q8_0 (21.26 peak / 13.57 code)
llama-server -m Hy4-Flash-Maya-S-IQ2_S-00001-of-00002.gguf \
  -md hy4-flash_dfly_Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 8192
```

### 8. Qwen3.8-Flash-Next 125B (`35.37` / `22.96` Looped), Nemotron-3.5 Bolt E4B (`53.30` code) & Qwen3.5-4B (`752.4` pp2k)
```bash
# Qwen3.8-Flash-Next 125B + DFlash2 Q8_0 (add --loop-adapter ckpt_final.safetensors --loop-passes 2 for 22.96 Looped code)
llama-server -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  -md Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 5 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Nemotron-3.5-Bolt-E4B IQ4_NL + DFlash Q8_0 (53.30 code / 61.47 ceil / 1,347 pp2k)
llama-server -m Nemotron-3.5-Bolt-E4B-IQ4_NL-ser7recipe.gguf \
  -md Nemotron-3.5-Bolt-E4B-DFlash-Q8_0.gguf \
  --spec-type draft-dflash --spec-draft-n-max 3 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 16384

# Qwen3.5-4B Q5_K_M + built-in MTP n3 (40.30 code / 48.69 ceil / 752.4 plain pp2k)
llama-server -m Qwen3.5-4B-Q5_K_M.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  -dev Vulkan0 -ngl 999 -fa on -b 2048 -ub 2048 -c 16384
```

---

## Full Verified End-to-End `llama-server` Table (`v1.2.2-b12985` · All 11 Families)

> **Radical Transparency Rule:** Every number below is **100% end-to-end `llama-server`** measured on quiet, settled rigs with **`0` env vars**, `temperature=0`, `seed=42`, and exact output verification (`TOKENS_EXACT`) — never synthetic `llama-bench` cherry-picking and never blended prompts. Primary Windows rig: **Minisforum AI X1 Pro-470** (**AMD Radeon 890M**, 96 GB DDR5-5600, Samsung 9100 PRO NVMe, Windows AMDVLK). Primary Linux rig: **Beelink SER7 Pro** (**AMD Radeon 780M**, 48 GB DDR5, CachyOS Mesa `26.3.1` RADV `wave64`).

| Model Family & Quant | Best Mode / Drafter | Real Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`pp2k`) | Dual-Rig & Verification Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe + Hyperflare + **0-KV `DFly2-B6`** / `DSpark` | **8.52** | **14.32** *(DSpark)* | **8.35** | **15.51** *(15.23 swp)* · **16.13** *(DSpark)* | **68.0** | Built-in Hyperflare (`-39.4%` stall), `0` env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | **`DFlash2 r0831`** / **`DSpine2 Q8_0`** / **0-KV `DFly2`** / `MTP` | **9.14** *(DF2)* · **9.13** *(DSpine2)* | **9.43** *(DSpine2)* · **10.81** *(MTP)* | **8.42** *(DSpine2)* | **15.43** *(DF2)* · **13.66** *(DFly2)* | **77.3** *(72.5 DSpine2)* | **`+47.7%` DF2 coding & `+53%` DSpine2 ceil** · `4/4` exact |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan **0-KV `DFly2 Q8_0`** | **13.57** | **9.81** | **10.76** | **21.26** | **115.0** | World-first Vulkan 0-KV `DFly2` · `4/4 TOKENS_EXACT` |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` (`Looped T=2`: **`22.96` code**) | **31.05** *(30.52 swp)* | **27.68** | **23.43** | **35.37** *(34.85 swp)* | **264.1** | **New Looped T=2 code record (`22.96`)** · `HC_POST_GATE` |
| **Qwen4-35B-A3B** (`UD-IQ3_S` / `GSQ-RCO IQ3_XXS`, `--lazy-mode on`) | **`D-MTP Q8_0`** · **`DFlash2 Q8_0`** · **PHOTON QSA** | **44.59** *(DF2)* · **41.13** *(D-MTP)* | **26.82** *(GSQ)* · **25.63** *(UD)* | **43.94** *(DF2)* · **41.56** *(D-MTP)* | **83.24** *(DF2)* · **72.44** *(D-MTP)* | **604.7** *(plain REC)* · **557.3** *(DF2)* | **`64.7 t/s` D-MTP @ 10.2K (`6/6`)** · **`509.5 pp` @ 50K (`3/3`)** · **SER7 `98.0%` HA `assist-mini`** |
| **Looped-Qwen4 `v4` & `Loop4-HC v3.0`** (`T=3` / `72L`) | Native Vulkan + `DFlash2 Q8_0` · `--loop-think-only` | **32.02** *(31.37 swp)* | **20.20** *(LTO exact)* | **25.84** | **51.14** *(50.37 swp)* | **290.7** *(v4)* · **308.5** *(v3 split)* | **`+47.2%` `--loop-think-only`** · **`+10.5%` `--loop-prompt-split`** |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (`MUL_MAT_ID_PACKED` + `BM128` + `FA_MMQ` + `AMAX_SCALE`) | **39.81** *(NVFP4)* · **30.23** *(Q4)* | **40.23** *(NVFP4)* · **30.52** *(Q4)* | **39.55** *(NVFP4)* · **30.27** *(Q4)* | **40.88** *(NVFP4)* · **30.20** *(Q4)* | **708.8** *(NVFP4 REC)* · **793.5** *(Q4 REC)* | **`36K` `404.0 pp / 21.3 tg` (`3/3`)** · SER7 `28.41 tg / 540.0 pp2k` |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` · `MTP3` (`42.30` code) · `IQ2_XXS` `44.5` plain | **49.08** | **41.16** | **38.30** | **109.84** *(109.09 swp)* | **777.3** *(Q4 REC)* · **786.0** *(IQ2 REC)* | **`32K` `492.1 pp` (`3/3`)** · SER7 `58.41` ceil / `333.8` pp2k |
| **Inkling-2-Mini 26B** (`ISTA GSQ-RCO IQ3_S` / `Ora-2.6bpw`) | `DFlash2 Q8_0` · **`LoopCD` (`--loop-cd-omega 0.5`)** | **36.61** *(IQ3_S REC)* · 27.13 *(Ora)* | **36.14** *(Ora)* · 22.90 *(plain)* | **35.14** *(Ora)* | **51.31** *(Ora)* · **50.76** *(LoopCD)* · **44.36** *(IQ3_S)* | **383.9** *(IQ3_S REC)* · **377.2** *(Ora)* | **`32K` `313.7 pp` (`3/3`)** · SER7 **`201.2 pp2k` (`+11.3%`)** |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL` / `IQ3_XXS`) | Native Vulkan **`DSpine-b16`** / `DFlash2` / `Looped T=2` | **22.49** *(IQ3_S)* · **21.24** *(Q4)* | **16.94** | **19.18** | **40.44** *(IQ3_S REC)* · **31.47** *(Q4)* | **170.0** *(146.5 plain)* | **`4/4 TOKENS_EXACT`** · `IQ3_XXS DF2 N=12`: `19.25` code / `22.87` ceil |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0` / `MTP4` (`HSK=512 FA_COOPMAT1`) | **53.30** *(REC)* | **38.73** *(24.9 plain)* | **37.49** | **62.82** *(61.47 swp)* | **1,358.2** *(1,347 swp)* | SER7 780M **`30.26` code / `27.23` short / `982.0` pp2k** |
| **Qwen3.5-4B** (`Q5_K_M`) + **PHOTON Dense 28K** | Built-in `MTP n3` · **PHOTON `--photon-open 0.05`** | **40.30** *(MTP3 REC)* | **23.37** *(plain)* | **32.96** | **48.69** *(MTP3 REC)* | **752.4** *(plain REC)* | **PHOTON 28K: `1.59×` F16 (`16.92`) / `1.47×` Q8 (`17.36`), `36/36` needles** |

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
- **[Verified Settled Performance (`v1.2.2-b12985`)](./docs/arifi/PERFORMANCE.md)** — Complete 11-family dual-rig scoreboard, PHOTON-Hopfield matrix, D-MTP 10.2K & high-context recall gates
- **[Flint 1.1 NVFP4 Benchmark & Upstream Windows UMA Report](./docs/arifi/FLINT-V11-BENCHMARK.md)** — Full `NVFP4` vs `Q4_K_M` speed, WikiText-2 PPL, C++20 diff, and upstream Windows WDDM root cause
- **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)** — Full map of every ArifiLabs engine innovation above upstream `llama.cpp`
- **[Platforms & Portability](./docs/arifi/PLATFORMS.md)** — Windows 890M + Linux 780M `wave64` (`8,167/8,167` TBO) Vulkan parity & OS boundary map
- **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)** — Clean upstream sync & zero-quality-loss regression gate
- **[Engineering Decisions](./docs/arifi/DECISIONS.md)** — Architectural decisions & measured trade-offs
- **[Native 0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16–32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)**

---

## License & Upstream Credit
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](./LICENSE)).
