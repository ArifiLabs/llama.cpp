<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-hero.png" alt="ArifiLabs llama.cpp v1.2.5: 500 tok/s at 1M Context, FP16 KV Precision Tail (--kv-tail), Cold-Expert Sleep/Wake, Adaptive Thinking, and 28.4x Shared Vulkan Voice Kernels on Built-In GPUs" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan%20For%20All-0ea5e9" alt="Portable Vulkan For All" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
  <img src="https://img.shields.io/badge/Benchmarks-71%20Configs%20%7C%2012%20Families%20%7C%2076%2F76%20Wins-22c55e" alt="71 Configs | 12 Families | 76/76 Wins" />
  <img src="https://img.shields.io/badge/Policy-100%25%20End--to--End%20llama--server-f97316" alt="100% End-to-End llama-server" />
  <a href="https://arifilabs.com/llama-cpp/"><img src="https://img.shields.io/badge/Interactive%20Hub-arifilabs.com%2Fllama--cpp-ff7a00" alt="Interactive Model Lab" /></a>
  <a href="https://github.com/ArifiLabs/llama-voice.cpp"><img src="https://img.shields.io/badge/Companion-llama--voice.cpp%20v0.6.0-a855f7" alt="llama-voice.cpp v0.6.0" /></a>
  <a href="https://huggingface.co/ArifiLabs"><img src="https://img.shields.io/badge/Hugging%20Face-ArifiLabs-f59e0b" alt="Hugging Face ArifiLabs" /></a>
</p>

<p align="center">
  <img src="./docs/arifi/assets/v125-how-it-works.png" alt="How ArifiLabs llama.cpp v1.2.5 Works: FP16 KV Tail + --kv-grow, Union-Sparse GQA FA + 3-Tier TOP_K, Cold-Expert Sleep + Adaptive Voice Bridge, and 28.4x Shared Vulkan Audio Pipeline" width="100%" />
</p>

---

## The 10-Second Version (`v1.2.5`)

**Meet Brother Llama (ArifiLabs' portable Vulkan-first local AI engine built on `llama.cpp`):** Run **3B to 763B frontier models and up to 1,000,000 tokens of real context** right on a mini-PC or laptop's built-in integrated graphics (iGPU) across Windows and Linux, **without a discrete GPU, zero CUDA or ROCm lock-in, and zero manual environment variables**.

> Explore interactive `2K -> 1M` context curves, animated architecture walkthroughs, and quality receipts on **[arifilabs.com/llama-cpp](https://arifilabs.com/llama-cpp/)** (or filter all 71 verified setups at **[arifilabs.com/llama-cpp/benchmarks](https://arifilabs.com/llama-cpp/benchmarks/)**). Running local voice? Pair this engine directly with **[ArifiLabs/llama-voice.cpp v0.6.0](https://github.com/ArifiLabs/llama-voice.cpp)** (live now, sharing the exact same `ggml-vulkan` kernel stack!).

- **Half-a-Thousand `tok/s` Prefill at ~1M Context (`944K` Real Text, `5/5 + 7747` Exact Recall in `22.5 GiB` Total VRAM)**
  - Deterministic **Union-Sparse GQA FlashAttention** (`+40%` FA op), **3-tier roofline `TOP_K`** (12+10+10 radix + zero-DRAM LDS ties), **zero-barrier PHOTON v2**, and **`vec4` Q `LIGHTNING_INDEXER`** (`+13% to +39%` prefill, `+22.5%` decode).
  - **`Qwen4-35B-A3B` (`Dondon D-Q3_K_S`, `IQ4_NL/IQ2_NL` + `--kv-tail 256`) at `944K` (`888,236` real tokens):** **`357.2 -> 499.7 tok/s` prefill (`+40.0%` vs `v1.2.3`, `+26.3%` vs `v1.2.4`)**, **`8.75 -> 22.00 tok/s` decode (`2.51x`)**, **`5.32 GiB`** 1M KV (`22.48 GiB` total VRAM, fits inside a 32 GB laptop!), **`5/5 + 7747` exact recall**, `0` GPU resets.
  - **`234K` + `DFlash2`:** **`573.8 tok/s` prefill / `40.13 tok/s` decode (`5/5 + 7747`)** (first `>40 tok/s` at 234K on an iGPU). **`472K`:** **`542.6 tok/s` prefill / `23.72 tok/s` decode (`5/5 + 7747`)**.
- **FP16 KV Precision Tail (`--kv-tail N`) + Dynamic KV Growth (`--kv-grow`)**
  - Keeps the 8 attention-sink cells plus the most recent `N` tokens (`64..2048`) in an exact FP16 shadow ring on top of ultra-compact `IQ4_NL/IQ2_NL` KV for only `+8 to +16 MiB` RAM.
  - Cuts Qwen4 `6.5K` WikiText-2 NLL in half (`0.834 -> 0.465`), closes 30% of `Qwen3.5-4B` quantized KV PPL gap at `0.0 s` overhead, fixes 2-bit V collapse on `Nanbeige4.3-3B` (unlocking **`128K` `5/5 + 7747` in just `7.53 GiB` total VRAM**), and lifts **SER7 Linux 780M 31K live Jarvis decode `24.92 -> 37.82 tok/s (+51.8%)`** while holding **`191/196` (`97.4%`)** on Home Assistant `assist-mini`.
  - `--kv-grow` cuts startup KV RAM **`-83.4%`** on Qwen4 and **`-90.7%`** on Nanbeige4.3-3B across main, D-MTP, and speculative draft contexts.
- **Cold-Expert Idle Sleep/Wake (`--sleep-cold-experts`) + Adaptive Thinking Voice Bridge (`--reasoning-auto`) + Load-Time `--lora-merge`**
  - Releases `11.5 to 13.4 GiB` of cold MoE experts in `60 to 205 ms` when idle while keeping the hot dense core and KV cache warm; wakes in **`1.68 s` on Windows (`5.8x` faster than reload)** and **`3.77 s` on Linux RADV**, 100% bit-exact SHA, KV cache intact.
  - `--reasoning-auto tools` probes early token confidence to skip `<think>` on routine commands/chat while escalating hard queries, emitting **SSE chunk-0 telemetry** + zero-LM-head `n_predict=0` prefix prewarm for sub-second voice bridges in `llama-voice.cpp v0.6.0`.
  - `--lora-merge` merges LoRA adapters directly into quantized weights at load time (`1.7 s`, zero runtime LoRA overhead, `+38% to +43%` faster prefill on 780M).
- **28.4x Faster Shared Vulkan Audio Kernels Powering `llama-voice.cpp v0.6.0`**
  - New `vec4 TILE_OUT=128` `CONV_TRANSPOSE_1D` cuts 4-stage HiFi-GAN vocoder latency **`110.58 -> 3.94 ms` (`28.4x` cumulative speedup over `v1.2.4` on 890M; `5.49 ms` on 780M RADV)**, tiled `COL2IM_1D` adds `3.5x to 28.8x`, and zero-spill wide-BN `64x128 BS=256` INT8 CoopMat1 `MUL_MAT_GATE_UP_SWIGLU` speeds up `OmniVoice Q5_0` `2.31x` per layer (`844 -> 720 ms` full 12-step synthesis, **`4.52x` real-time, bit-exact**; `Reverb-TTS Q8_0` at **`12.0x` real-time**).
  - Full honest combined LLM + Voice RAM: **`Qwen4-35B Dondon IQ2_XXS` + `DFlash2` + `llama-voice.cpp v0.6.0`** runs `16K` context (`72.45 tok/s` decode, `5/5 + 7747`) in **`~10.0 GiB` total combined RAM** on 16 GB laptops!
- **All 12 Model Families Verified `2K -> 1M` With Zero Quality Loss & Zero Regressions**
  - Dual-rig Gate 1: **`10,812 / 10,812`** X1 Windows 890M Vulkan0 + **`4,477 / 4,477`** SER7 Linux 780M Mesa RADV `wave64` `test-backend-ops` PASS + `test-chat` PASS + **`100%` token-for-token Vulkan0 == Pure CPU parity on `Flint-v1.1 NVFP4`** + **`0`** GPU resets.
  - All 4 Frontier Giants (`DeepSeek-V4.1 763B`, `GLM-5.3 460B`, `Hy4 220B`, `Flash-Next 125B`) now verified **`5/5 + 7747` exact recall** at `32K` to `64K` on a single Radeon 890M mini-PC!

<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-x-card.png" alt="ArifiLabs llama.cpp v1.2.5 Visual Scorecard: All 12 Families Verified End-to-End 2K to 1M on Radeon 890M and 780M iGPUs" width="100%" />
</p>

---

## What's New in `v1.2.5` (80 Gated Commits Ahead of `v1.2.4`)

### User-Facing Capabilities & CLI Flags
- **FP16 KV Precision Tail (`--kv-tail N`, `N` power-of-2 in `64..2048`):** Keeps 8 pinned attention sinks + `N` recent tokens in an exact FP16 shadow ring on top of any quantized KV (`iq4_nl/iq2_nl`, `q8_0`, `q4_0`). Zero overhead when off; `+44.9% to +51.8%` 31K decode on SER7 780M and half Qwen4 6.5K NLL when on.
- **Cold-Expert Idle Sleep & Fast Wake (`--sleep-cold-experts`, `--sleep-idle-seconds`):** Reclaims `11.5 to 13.4 GiB` of MoE weights in `60 to 205 ms` with dense core + KV kept warm (`1.68 s` Windows wake, `3.77 s` Linux 2-thread wake, bit-exact SHA).
- **Confidence-Gated Adaptive Thinking & Voice Hooks (`--reasoning-auto [tools|all]`, `--thinking-temperature`):** PEG trigger-token logprob gate (`0%` false escalations on conversational prose), Turn-2 `role==tool` fast-path with automatic error recovery, **nested SSE chunk-0 `reasoning_auto` telemetry**, and **zero-LM-head `n_predict=0` prefix prewarm**.
- **Dynamic Growable KV (`--kv-grow`, `--kv-init`):** Doubles KV on demand across main `ctx`, D-MTP `ctx_mtp`, and speculative `ctx_dft` (`-83.4%` Qwen4 / `-90.7%` Nanbeige startup KV).
- **Load-Time Quant-Aware LoRA Merge (`--lora-merge`, `--lora-merge-type`):** Merges LoRA adapters directly into quantized weights at load (`1.7 s`, zero runtime LoRA overhead, `+38% to +43%` prefill vs runtime LoRA).
- **Native Looped Transformers (`Adaptive-Looped-Qwen4` v3 sidecar + `HC-Cascade v4.0`):** Auto-discovers `loop_sidecar.safetensors` (`23.9 MB` 72L `T=3`), portable 4-stream HC syndrome early exit (`--loop-adaptive`), and `1.00x` KV/GDN `<think>` phase-gated HC-Cascade v4.0.
- **Zero-Repack MTP Sidecar Overlay (`--shard`), Compact QSA Indexer (`-37.5%` indexer KV), & PePITE Vision Pruning (`--vision-prune-ratio`):** Overlay external MTP/PLE shards cleanly without repacking GGUFs; save `503 to 945 MiB` of 1M QSA indexer KV.
- **Production `.akvc` v2 Prefix Cache & Multi-Slot Stability:** Auto-caps recurrent checkpoints (`491 MiB` vs `2.85 GiB`, async `78 ms` save), LCP-primary ranking, `AKVC_VERSION=2` layout fingerprint + self-healing corrupt unlink/retry, eliminates 2-slot concurrent prefill+cancel OOM (`16.0 GiB` flat vs old `36.6 GiB`), CurveK auto-bypass for O(1) parallel block drafters, and probabilistic draft confidence preservation (`+10%` at `temp=0.72`).

### Portable `ggml-vulkan` Kernel & Fusion Upgrades (Zero Manual Env Vars)
- **Long Context & Sparse Attention:** Deterministic Union-Sparse GQA FA prefill (`fa_sparse_union.comp`, `+40%` FA op, `GQA_TOK=4` on 64 KiB RADV), zero-barrier adaptive-vec PHOTON v2, zero-barrier `photon_merge_reduce`, 3-tier roofline `TOP_K` (12+10+10 radix + zero-DRAM LDS ties), `vec4` Q + FastWCol `LIGHTNING_INDEXER`, pure-FP16 `IQ2_NL`/`F8_E4M3` FA decode, and subgroup-parallel `SET_ROWS` (`2.91x` decode).
- **Prefill & MatMul / MoE Fusions:** 2D L2 swizzle in `mul_mm` (`+54% to +56%` F16/BF16, `+13%` NVFP4), zero-spill wide-BN `64x128 BS=256` INT8 CoopMat1 `MUL_MAT_ID_GATE_UP_SWIGLU` + dense `MUL_MAT_GATE_UP_SWIGLU`, `128x128 BK_STEP=2 BS=256` on 32 KiB LDS, dual-LDS FP16-WMMA NVFP4 `GATE_UP_SWIGLU`, full `Q2_K`/`Q3_K` MoE parity, `IQ3_XXS`/`IQ2_*` INT8-CM1 prefill + `A_PREFETCH_PAIR`, F32-activation `idg_gu` MoE fusion (`batch=2..8`), and generalized `CSPLIT` across 17 MMVQ quants.
- **Qwen4 / Hybrid / Graph Fusions:** Fused `MUL_MAT + DSV4_HC_PRE_GATED`, 4-stream coalesced `dsv4_hc_post_rms_norm -> Q8_1_X4`, fused `RMS_NORM_MUL_GATED -> Q8_1_X4` with dead-F32 elision, fused `MOE_WEIGHTED_SUM + SHEXP_GATE_ADD`, single-scale `GATED_DELTA_NET` (`+23.5%`), `DFLASH2_CONV` prepass fusion, and 8-slot LRU reused-graph prepass cache.
- **Shared Audio / Vocoder Ops (`llama-voice.cpp v0.6.0`):** `vec4 TILE_OUT=128` `CONV_TRANSPOSE_1D` (**`28.4x`** over `v1.2.4` on 890M, `1.72x` on 780M RADV) and 2D tiled LDS `COL2IM_1D` (`3.5x to 28.8x`).

---

## Copy-Paste Launch Recipes (`v1.2.5` · Zero Manual Env Vars)

### 1. Qwen4-35B-A3B Flagship Daily Driver (`2K -> 256K`, `16K` Voice-Ready in `16.4 GiB` VRAM)
```bash
# 2K: 82.8 tok/s peak (85.3 n15), 656.8 prefill | 32K: 44.2 decode | 234K: 40.13 decode / 573.8 prefill (5/5 + 7747)
# Add -ot token_embd.weight=CPU to save ~1 GiB GPU RAM; use Dondon IQ2_XXS for 16 GB laptops (8.95 GiB total VRAM!)
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --lazy-mode on --kv-grow --kv-tail 256 --qsa-photon --qsa-photon-topk 512 \
  --reasoning-auto tools --cache-disk-dir ./kv-cache --cache-disk-mib 16384 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 1024 -c 262144
```

### 2. Qwen4-35B-A3B ~1M Real-Text Context on a 32 GB+ Mini-PC/Laptop (`22.5 GiB` Total VRAM)
```bash
# 944K (~1M): 499.7 tok/s prefill (+40%), 22.00 tok/s decode (2.51x), 5.32 GiB 1M KV, 5/5 + 7747 exact recall!
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf \
  --lazy-mode on --kv-tail 256 --cache-disk-dir ./kv-cache --cache-disk-mib 32768 \
  -dev Vulkan0 -ngl 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 1024 -c 1048576
```

### 3. Cold-Expert Idle Sleep & Fast Wake (`1.68 s` Windows / `3.77 s` Linux, Reclaims `13.4 GiB` Idle)
```bash
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf \
  --lazy-mode on --sleep-cold-experts --sleep-idle-seconds 60 \
  --kv-grow --kv-tail 256 -dev Vulkan0 -ngl 999 -fa on -ctk iq4_nl -ctv iq2_nl -c 65536
```

### 4. Flint-v1.1 39.8B Native `NVFP4` (Zero-Drafter, `866.3 tok/s` 2K Prefill, `221K` `5/5 + 7747`)
```bash
# 100% Vulkan0 == CPU token-exact parity | 32K: 698/34.7 | 128K: 433/26.9 | 221K: 196.8 prefill / 18.22 decode (+40.2%)
llama-server -m Flint-v1.1-NVFP4.gguf \
  --cache-disk-dir ./kv-cache --photon-open 0.25 --kv-tail 256 \
  -dev Vulkan0 -ngl 999 -np 1 -c 262144 -fa on -ctk iq4_nl -ctv iq2_nl -b 1024 -ub 1024
```

### 5. Nanbeige4.3-3B + `DFlash2 Q8_0` (2x-Looped 44L Dense, `70.4 tok/s` Peak, `128K` in `7.5 GiB` VRAM)
```bash
# 2K: 35.38 coding / 70.36 n7 peak (76.7 n15) in 4.23 GiB | 64K: 15.56 decode in 6.26 GiB | 128K plain: 8.41 in 7.53 GiB
llama-server -m Nanbeige4.3-3B-Q4_K_M.gguf \
  -md Nanbeige4.3-3B-Dflash2-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --kv-grow --kv-tail 256 --photon-open 0.25 -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -c 65536
```

### 6. Frontier Giants on a Mini-PC iGPU (`DeepSeek-V4.1 763B`, `GLM-5.3 460B`, `Hy4 220B`, `Flash-Next 125B`)
```bash
# DeepSeek-V4.1-Flash 763B + 0-KV DFly2-B6: 15.79 peak / 8.66 coding / 74.33 2K prefill | 32K: 7.07 decode (89.3% acc, 5/5+7747)
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 6 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 32768
```

### 7. Linux Mesa RADV `wave64` (Radeon 780M + `llama-voice.cpp v0.6.0` Live Stack)
```bash
# SER7 780M Linux (Mesa 26.3.2 RADV, 0 resets, 0 env vars): 37.82 tok/s @ 31K (+51.8% vs --kv-tail 0), 191/196 (97.4%) HA
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -ot token_embd.weight=CPU --lazy-mode on --kv-grow --kv-tail 256 \
  --qsa-photon --qsa-photon-topk 512 --reasoning-auto tools \
  --cache-ram 0 --cache-disk-dir ./kv-cache --cache-disk-mib 8192 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 1024 -ub 1024 -c 65536
```

---

## Full Verified End-to-End `llama-server` Table (`v1.2.5` · All 12 Families, `2K -> 1M`)

> **Radical Transparency Rule:** Every number below is **100% end-to-end `llama-server`** measured in **`tok/s`** on quiet, settled rigs with **`0` manual env vars**, `temperature=0`, `seed=42`, and exact output verification (`TOKENS_EXACT` + `5/5 + 7747` multi-needle recall). Windows rig: **Minisforum AI X1 Pro-470** (**AMD Radeon 890M**, 96 GB DDR5-5600, Samsung 9100 PRO NVMe, Windows AMDVLK). Linux rig: **Beelink SER7 Pro** (**AMD Radeon 780M**, 48 GB DDR5, CachyOS Mesa `26.3.2` RADV `wave64`).

| Model Family & Quant | Best Mode / Drafter | Real Coding (`tok/s`) | Short Chat (`tok/s`) | Long Prose (`tok/s`) | Max Ceiling (`tok/s`) | 2K Prefill (`tok/s`) | High-Context (`32K -> 1M`) & Dual-Rig Proof |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe + Hyperflare + **0-KV `DFly2-B6`** / `Looped 52L` | **8.66** *(NEW REC)* | **14.32** *(DSpark)* | **8.35** | **15.79** *(DFly2 REC)* | **76.50** *(plain +3.4%)* · **74.33** *(DFly2)* | **`32K` `7.07 tok/s` decode (`89.3%` acc, `5/5+7747`)** · Looped 52L `+18.2%` coding |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | **`DFlash2 r0831`** / **`DSpine2`** / **0-KV `DFly2`** / `MTP n2` | **9.63** *(DF2 REC)* · **9.49** *(DSpine2)* | **10.81** *(MTP)* | **8.73** *(DSpine2 REC)* | **13.75** *(DSpine2 REC)* | **79.81** *(MTP +6.4%)* · **78.47** *(plain)* | **`32K` `6.55 tok/s` decode (`84.1%` acc, `5/5+7747`)** · GSQ 3-bit `+15% to +17%` |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan **0-KV `DFly2 Q8_0`** | **11.23** *(13.57 best)* | **8.66** *(plain)* | **10.85** | **21.26** | **102.14** *(plain +5.1%)* · **102.00** *(DFly2)* | **`32K` `54.24` prefill / `6.82` decode (`52.2%` acc, `5/5+7747`)** |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` (`Looped T=2`: **`23.06` code REC**) | **26.51** *(DF2)* · **23.06** *(Loop REC)* | **21.20** | **27.06** | **40.65** *(DF2)* · **26.25** *(Loop REC)* | **275.11** *(DF2)* · **178.43** *(Loop +11.5%)* | **`64K` `261.9` prefill / `21.89` decode (`58.3%` acc, `5/5+7747`)** |
| **Qwen4-35B-A3B** (`Dondon D-Q3_K_S` / `UD-IQ3_S` / `IQ2_XXS`) | `DFlash2 Q8_0` · `D-MTP` · **`--kv-tail 256`** · **`--kv-grow`** | **55.45** *(GSQ +46.6%)* · **52.04** *(UD +22.8%)* · **51.34** *(IQ2)* | **36.95** *(Q2_K_S)* | **49.26** *(D-MTP +17.9%)* | **86.40** *(UD REC)* · **84.54** *(IQ2)* · **82.80** *(Q3)* | **755.79** *(UD +20.4%)* · **733.24** *(DF2 +27.8%)* | **`128K` `45.21` dec (`+49%`), `234K` `40.13` dec / `573.8` prefill, `472K` `542.6` prefill, `944K (~1M)` `499.7` prefill / `22.00` dec (`5/5+7747`, `22.5 GiB`)** · SER7 780M `31K` **`37.82` dec (`+51.8%`)**, `97.4%` HA |
| **Looped-Qwen4 `v4` & `Adaptive-Looped v3`** (`T=3` / `72L`) | Native Vulkan + `DFlash2 Q8_0` · `--loop-adaptive` | **31.79** *(v4)* | **20.54** *(+39.3%)* | **26.32** | **52.79** *(v4 REC)* | **395.15** *(v4 +30.0% REC)* | `23.9 MB` zero-drift sidecar (`--loop-adaptive` 4-stream HC syndrome) |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (**Zero Drafter** + **PHOTON v2** + **`--kv-tail 256`**) | **39.73** *(NVFP4)* · **30.26** *(Q4)* | **37.78** | **39.55** | **40.00** *(NVFP4)* | **866.32** *(NVFP4 +20.1% REC)* · **807.74** *(Q4)* | **100% Vulkan0 == CPU parity** · `32K` `698/34.7`, `64K` `602/31.4`, `128K` `433/26.9`, **`221K` `196.8` prefill / `18.22` decode (`+40.2%`, `5/5+7747`)** |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` · `MTP3` · `IQ2_XXS` `46.13` plain | **46.13** *(IQ2 REC)* · **37.49** *(DF2)* | **43.87** *(IQ2)* | **44.27** *(IQ2)* | **109.42** *(DF2)* · **45.29** *(IQ2)* | **971.46** *(Q4 +19.5% REC)* · **968.31** *(IQ2 REC)* | **`32K` `680.1` prefill (`+34.7%`) / `30.17` decode**, `64K` `601.6/26.8`, **`128K` `426.9/25.52` (`+21.7%`, all `5/5+7747`)** |
| **Inkling-2-Mini 26B** (`ISTA GSQ-RCO IQ3_S` / `Ora` / `NVFP4`) | `DFlash2 Q8_0` · `LoopCD` · `DSpark` | **40.12** *(IQ3_S +39.3% REC)* · **26.46** *(LoopCD +27%)* | **19.49** | **25.32** | **47.76** *(IQ3_S)* · **42.76** *(LoopCD +32.4%)* | **421.28** *(Ora +9.2%)* · **409.72** *(IQ3_S +8.5%)* | NVFP4 WT2 PPL `7.1185` bit-exact · `32K` `29.05` dec (`+7.9%`), `128K` `213.6/12.01`, **`246K` `146.8/8.75` (`5/5+7747`)** |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL` / `Huihui`) | Native Vulkan `DSpine-b16` / `DFlash2` / `Looped T=2` | **25.14** *(IQ3_S +26.5% REC)* · **21.77** *(Q4 +33.8%)* | **11.41** *(IQ3_XXS)* | **12.81** | **42.46** *(DSpine)* · **28.27** *(IQ3_XXS +24.8%)* | **186.72** *(Q4 DF2 +35.0% REC)* · **186.05** *(plain +24.9%)* | **`32K` `150.0/11.56` (`5/5+7747`)**, **`64K` `136.3/4.37` (`5/5+7747`)** · Looped T=2 `+40.2%` coding |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0` / `MTP4` | **54.49** *(DF +29.3%)* | **35.06** | **34.79** | **93.37** *(n3 peak)* · **62.93** *(sweep)* | **1,396.34** *(plain REC)* · **1,299.59** *(DF)* | **`32K` `1,014.4` prefill / `14.82` decode (`5/5+7747`)** |
| **Qwen3.5-4B** (`Q5_K_M`) | Built-in `MTP n3` · PHOTON v2 + `--kv-tail 256` | **40.51** *(MTP3)* | **27.46** *(MTP3 +14.8%)* | **30.86** | **48.17** *(MTP3)* | **1,031.27** *(plain +19.5% REC)* · **970.44** *(MTP +33.5%)* | **`64K` `707.1` prefill / `20.41` decode (`+7.3%`, `5/5+7747`)** · `--kv-tail` cuts 30% KV PPL gap |
| **Nanbeige4.3-3B** (`Q4_K_M`, 2x-Looped 44L Dense) | **NEW `DFlash2 Q8_0`** + `--kv-grow` + `--kv-tail 256` | **35.38** *(2.11x vs plain)* | **24.78** | **23.63** *(32K)* | **70.36** *(n7, 4.2x)* · **76.70** *(n15, 4.6x)* | **566.14** *(plain)* · **556.59** *(DF2)* | `4.23 GiB` VRAM @ 2K · `32K` `23.63`, `64K` `15.56` (`6.26 GiB`), **`128K` `8.41` in `7.53 GiB` VRAM (`5/5+7747`)** |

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
- **[Verified Settled Performance (`v1.2.5`)](./docs/arifi/PERFORMANCE.md)**: Complete 12-family dual-rig scoreboard, `2K` to `1M` real-text scaling, `--kv-tail` & `16K` Voice-tier RAM budgets, cold-expert sleep/wake, and Vulkan0 == CPU parity proofs
- **[Flint 1.1 NVFP4 Benchmark & Upstream Windows UMA Report](./docs/arifi/FLINT-V11-BENCHMARK.md)**: Full `NVFP4` vs `Q4_K_M` speed, WikiText-2 PPL, C++20 diff, and upstream Windows WDDM root cause
- **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)**: Complete map of every ArifiLabs engine innovation above upstream `llama.cpp` through `v1.2.5`
- **[Platforms & Portability](./docs/arifi/PLATFORMS.md)**: Windows 890M (`10,812/10,812` TBO) + Linux 780M `wave64` (`4,477/4,477` TBO) Vulkan parity & OS boundary map
- **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)**: Clean upstream sync & zero-quality-loss regression gate
- **[Engineering Decisions](./docs/arifi/DECISIONS.md)**: Architectural decisions & measured trade-offs
- **[Native 0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16 to 32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)**
- **[Companion Voice Engine: ArifiLabs/llama-voice.cpp v0.6.0](https://github.com/ArifiLabs/llama-voice.cpp)**: Real-time local speech-to-text, full-duplex turn-taking, and text-to-speech sharing this Vulkan backend

---

## License & Upstream Credit
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](./LICENSE)).
