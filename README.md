<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-hero.png" alt="ArifiLabs llama.cpp v1.2.3 — Native Vulkan 1M Context, NVMe Prefix Cache, WMMA Indexer & 11 Frontier Models on Integrated GPUs (4B to 763B)" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan%20For%20All-0ea5e9" alt="Portable Vulkan For All" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
  <img src="https://img.shields.io/badge/Benchmarks-63%20Configs%20%7C%2076%2F76%20Wins-22c55e" alt="63 Configs | 76/76 Wins" />
  <img src="https://img.shields.io/badge/Policy-100%25%20End--to--End%20llama--server-f97316" alt="100% End-to-End llama-server" />
</p>

---

## The 10-Second Version (`v1.2.3`)

Everyone says you need an H100, RTX 5090, or proprietary CUDA/ROCm lock-in to run frontier local AI — especially at `128K–1M` context.

**We build 100% portable `ggml-vulkan` for all Windows & Linux GPUs — dual-rig verified on mini-PC AMD integrated GPUs** (Windows 11 AMD Radeon 890M on Ryzen AI 9 HX 470 & Linux Mesa RADV `wave64` AMD Radeon 780M) running **11 frontier model families from 4B to 763B** — from **2K chat to 1,000,000-token real-text context**, with **universal restart-persistent NVMe SSD prefix caching**, **WMMA Lightning Indexer**, **6.95× faster `TOP_K`**, **Native Vulkan `F8_E4M3` KV**, **PHOTON-Hopfield**, and **zero discrete GPU, zero CUDA/ROCm lock-in, and zero manual env vars**.

- **Universal Restart-Persistent Bit-Exact NVMe SSD Prefix Cache (`--cache-disk-dir`)** →
  - Survives hard `SIGKILL` restarts across **all 11 architectures** (hybrid GDN+QSA, ISWA, MLA, Mamba, speculative drafts) and all KV quants with atomic crash-safe writes, strict 64-bit model/KV/context fingerprint isolation, and `--cache-ram 0` support.
  - **`Qwen4-35B-A3B` `128K` (`117,344` real tokens):** Cold `202.3 s` → **`1.31 s` (`153.9×` TTFT!)** same prompt & **`2.17 s` (`93.1×` TTFT!)** brand-new question (`1.50 GiB`, `4.92 ms` scan, `5/5` needles + `7747`).
  - **`Qwen4-35B-A3B` `32K`:** **`50.6×` TTFT** (`62.8 s -> 1.24 s`, X1 890M) & **`211.1×` TTFT** (`95.4 s -> 0.452 s`, `2.12 GB/s`, SER7 Linux 780M + **`31.4×`** brand-new unseen follow-up), **100% bit-exact SHA** matching cold & in-RAM slots · **`Flint-v1.1` `32K` ISWA:** **`28.2×` TTFT**, **100% bit-exact** vs in-RAM slot.
- **Real-World `128K → 256K → 512K → 1M` Breakthroughs on an Integrated GPU (Zero Env Vars)** →
  - **CoopMat1 `16×16×16` WMMA `LIGHTNING_INDEXER` (`2.78×` on X1 890M, `5.54–7.85×` on SER7 Linux RADV `wave64` + eliminates 2 s ring timeout!)** + **11-bit LDS-compacted `TOP_K` radix select (`6.95×` faster `Qwen4 TOP_K` at `62.7 GB/s` wire speed!)** + **PHOTON-512**:
  - **`Qwen4-35B-A3B` `128K`:** **`580.09 t/s` prefill** (`PHOTON-512+K8V4`) & **`51.42 t/s` decode** (`DFlash2`, `85.6%` acc, `2.47×` plain!) — `5/5` + `7747`.
  - **`Qwen4-35B-A3B` `256K` (`234,034` tok):** **`547.33 t/s` prefill (`+50%`!)** & **`41.42 t/s` decode** (`DFlash2`, `86.2%` acc, `2.45×` plain at quarter-million context!) — `5/5` + `7747`.
  - **`Qwen4-35B-A3B` `512K` (`472,322` tok):** **`480.72 t/s` prefill (`+67.4%`!)**, `12.74 t/s` tg — `5/5` + `7747`.
  - **`Qwen4-35B-A3B` `1M` (`944,291` tok):** **`357.18 t/s` cumulative prefill (`+78.9%` vs prior `199.6`!)**, `8.75 t/s` tg, zero OOM.
  - **`Flint-v1.1 NVFP4` `221K` (`111.6 pp / 13.1 tg`) & `Inkling-2-Mini NVFP4` `246K` (`139.8 pp / 9.25 tg`):** both **`5/5` needles + `7747` exact**!
- **Native Vulkan `F8_E4M3` KV Cache + Upstream `#33912` `unit_scales` Fix + Hadamard `IQ4_NL` KV** →
  - Full native Vulkan `F8_E4M3` (`SET_ROWS`, `CPY`, `FLASH_ATTN_EXT`, `LIGHTNING_INDEXER`, `107/107` TBO PASS) + fixed silent `unit_scales` `clear()` zeroing across both CPU & Vulkan (`Qwen4` `F8_E4M3` PPL `7.7066` edging `Q8_0` `7.7084`; SER7 RADV `8.2442` `+0.20%`, zero aborts across 4 architectures).
  - Automatic Hadamard KV rotation + native Vulkan **`IQ4_NL`** (4-bit Gaussian Lloyd-Max) beats `Q4_0` by **`-4.1%` PPL** and `F16` by **`-1.6%` PPL** on `Flint-v1.1 NVFP4`!
- **All-Time Server Records Across All 11 Families (`v1.2.3` Full Sweep, `0` Env Vars)** →
  - **`DeepSeek-V4.1 763B`:** **`73.95` plain pp2k (`+12.5%`) / `73.34` DFly2 pp2k (`+7.9%`)**, `15.51` DFly2 / `16.13` DSpark · **`GLM-5.3 460B`:** **`9.51` DSpine2 short record**, `9.14` DF2 coding · **`Hy4-Flash 220B`:** **`10.85` long record**, `21.26` ceil · **`Flash-Next 125B`:** **`31.48` DFlash2 coding record**!
  - **`Qwen4-35B-A3B`:** **`627.55` UD / `580.10` GSQ plain pp2k**, **`80.00` GSQ DF2 ceil**, **`48.40` DF2 long (`+10.2%`)**, **`554.6` / `507.2` D-MTP pp2k (`+12.8–24.3%`)**, **`547.5` @ 50K (`+7.5%`)**, **`Looped v4` `32.30` code / `28.71` long (`+11.1%`) / `52.36` ceil / `303.9` pp2k**!
  - **`Flint-v1.1`:** **`721.05` NVFP4 / `810.01` Q4_K_M pp2k**, `36K` `405.3 pp / 26.0 tg` (`+22%` decode!) · **`Ornith-1.5`:** **`812.70` Q4 / `838.78` IQ2 pp2k**, **`504.8` @ 32K** · **`Inkling-2-Mini`:** **`48.35` IQ3_S DF2 ceil (`+9.0%`)**, **`393.0` Ora / `385.9` IQ3_S pp2k**, `32K` `327.0 pp` · **`Qwen3.8-27B`:** **`44.02` IQ3_S / `41.97` Huihui / `33.89` Q4 DSpine ceil records**, `154.1` plain pp2k · **`Nemotron-3.5`:** **`1,383.8` pp2k / `63.43` ceil** · **`Qwen3.5-4B`:** **`863.12` pp2k (`+14.7%`!) / `40.50` MTP3 code** + **`+12.2%` CPU GQA FlashAttention**!

<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-x-card.png" alt="ArifiLabs llama.cpp Visual Scorecard — End-to-End llama-server on Radeon 890M & 780M iGPUs" width="100%" />
</p>

---

## What's New in `v1.2.3` (17 Engine Commits Above `v1.2.2-b12985`)

- **Universal Restart-Persistent Bit-Exact NVMe SSD Prefix Cache (`0426cfe961` — `--cache-disk-dir`, `--cache-disk-mib`, `--cache-disk-min-tokens`):**
  - L2 persistent `.akvc` prefix store inside `server_prompt_cache` saving full KV + recurrent checkpoints + speculative draft state atomically before response delivery, with strict 64-bit model/KV/context fingerprint isolation and fast startup header scan (`<5 ms`). Delivers **`153.9×` TTFT @ 128K** (`202.3 s → 1.31 s`), **`93.1×`** on brand-new questions, and **100% bit-exact SHA parity** across hard restarts!
- **11-Bit LDS-Compacted `TOP_K` Radix Select (`8d5f6a7338`):**
  - Upgrades `topk_radix_select.comp` from 4-pass 8-bit (`5×` reads) to 11+11+10-bit radix with early-exit & Pass-1 LDS compaction (`2×` reads, `24.8 KiB <= 32 KiB` LDS) and routes `k >= 256` directly to radix select → **`6.95×` faster `Qwen4 TOP_K`** (`65.4 → 9.41 ms`, `62.7 GB/s` DDR5 wire speed, `534/534` TBO PASS).
- **CoopMat1 `16×16×16` WMMA `LIGHTNING_INDEXER` Prefill Kernel (`fd7ab8104f`):**
  - Hardware tensor-core indexer kernel (`sg32` + `sg64`, `30.3 KiB <= 32 KiB` LDS) supporting `f16`/`q8_0`/`f8_e4m3`: **`2.78×` faster at 64K** on X1 890M (`138.5 → 49.8 ms`) and **`5.54–7.85×` faster (`3.67 TFLOPS`)** on SER7 Linux Mesa RADV `wave64` — eliminating the AMDGPU 2 s compute-ring timeout at `kv=65536 nb=2048` (`>2.4 s → 302 ms`, `0` resets)!
- **Native Vulkan `F8_E4M3` KV Cache & Upstream `#33912` `unit_scales` Fix (`75cab0bc4a`):**
  - Full Vulkan `F8_E4M3` support across `SET_ROWS`, `CPY`, `FLASH_ATTN_EXT` (scalar/CM1/CM2/sparse), and `LIGHTNING_INDEXER` (`107/107` TBO PASS), plus fixes the silent `unit_scales` `clear()` zeroing bug across both CPU & Vulkan.
- **Vulkan & CPU Kernel Fusion Wave (`20d9ccaede`..`d52645b569`):**
  - **AMD `mul_mmq_cm1` load-only A + split scale prefetch** (`58d677b4e1`, incl. custom `IQ3_S` 16-bit prefetch) → `+7.6–14.7%` `pp2k` across the fleet!
  - **Parallel `split_k_reduce` `K_PARTS=8` + `IQ4_NL` scalar MMQ (`20d9ccaede`)** → `+22.1%` `Flint 36K` decode!
  - **`Q4_0` KV `dequant_q4_0_transpose` (`1b19db73f5`)** → `+13.0%` `Flint Q4_0` KV prefill!
  - **`Inkling-2` `REL_BIAS` fusion (`c7ce615bd6`)** (`2.05×` faster op, `+3.3%` decode, `+3.2%` pp2k) · **`GDN_PROLOGUE` 9-op fusion (`a2728d336c`)** · **`SSM_CONV_HIST` 10-op replay fusion (`d52645b569`, `3.56×` faster, `-120` dispatches/step)** · **Qwen4 4-way RAM hot-row PLE cache (`85d77da97e`)** & **lossless short-ctx indexer bypass (`a274dcac53`)**.
  - **MIT CPU AVX2/AVX-512 GQA Split-KV FlashAttention (`80f9010839`, `+12.2%` server decode)** + **CPU FA `mask32`/barrier skip (`0864d96837`, `+7.7%` pp128)**.
- **Universal Directional Ablation & API Upgrades (`7ed1783ac8`, `84aa5eb212`, `44fa7db7fe`):**
  - `--ablate-vector` / `--ablate-vector-scale` / `--ablate-vector-layer-range` (all backends, all 60+ architectures, Project Maya GGUF compatible), Anthropic named `tool_choice`, Qwen4 `chat_template_kwargs.reasoning_effort`, JSON schema `oneOf`/`anyOf` preservation, and `--spec-draft-feature-source`.

---

## Copy-Paste Launch Recipes (`v1.2.3` · Zero Manual Env Vars)

### 1. Qwen4-35B-A3B `2K → 256K` Speed King + Instant Hard-Restart NVMe Prefix Cache
```bash
# 51.4 t/s @ 128K · 41.4 t/s & 480 pp @ 234K · 153.9x TTFT across server restarts (5/5 + 7747 exact)
llama-server -m Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --lazy-mode on --qsa-photon --qsa-photon-topk 512 \
  --cache-disk-dir ./kv-cache --cache-disk-mib 16384 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q4_0 -b 2048 -ub 1024 -c 262144
```

### 2. Qwen4-35B-A3B `512K → 1M` Real-Text Context on a Mini-PC iGPU
```bash
# 512K: 480.7 t/s pp (5/5 + 7747) | 1M (-c 1048576 -ctk q4_0 -ctv q4_0): 357.2 t/s pp, zero OOM
llama-server -m Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  --lazy-mode on --qsa-photon --qsa-photon-topk 512 \
  --cache-disk-dir ./kv-cache --cache-disk-mib 32768 \
  -dev Vulkan0 -ngl 999 -fa on -ctk q8_0 -ctv q4_0 -b 2048 -ub 1024 -c 524288
```

### 3. DeepSeek-V4.1-Flash-1017 763B (`73.95` plain / `73.34` DFly2 pp2k · `15.51` DFly2 · `16.13` DSpark · 0 env vars)
```bash
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md DeepSeek-V4.1-Flash-DFly2-MXFP4-Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 8192
```

### 4. Flint-v1.1 39.8B Native `NVFP4` (`721.1` NVFP4 / `810.0` Q4 pp2k · `221K` `5/5+7747` · Hadamard `IQ4_NL` KV)
```bash
# Hadamard-rotated IQ4_NL KV beats F16 PPL (-1.6%) and Q4_0 PPL (-4.1%) while cutting KV 75% vs F16
llama-server -m Flint-v1.1-NVFP4.gguf \
  --cache-disk-dir ./kv-cache \
  -dev Vulkan0 -ngl 999 -np 1 -c 65536 \
  -fa on -ctk iq4_nl -ctv iq4_nl -b 2048 -ub 1024
```

### 5. Inkling-2-Mini 26B (`48.35` IQ3_S ceil · `393.0` pp2k · `246K` `5/5+7747`) & Qwen3.8-27B (`44.02` DSpine)
```bash
# Inkling-2-Mini GSQ-RCO IQ3_S + DFlash2 Q8_0 (48.35 ceil / 36.61 code / 385.9 pp2k)
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  -md IncoAI-DFlash2-b12843-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384

# Qwen3.8-27B Dense + Native Vulkan DSpine-b16 (44.02 ceil / 154.1 plain pp2k)
llama-server -m Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
  -md Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 16384
```

### 6. Ornith-1.5-35B (`812.7`/`838.8` pp2k · `504.8` @ 32K), Nemotron-3.5 (`1,383.8` pp2k) & Qwen3.5-4B (`863.1` pp2k)
```bash
# Ornith-1.5-35B + DFlash2 Q4_K_M (109.8 ceil / 812.7 Q4 pp2k / 504.8 @ 32K)
llama-server -m Ornith-1.5-35B-Q4_K_M.gguf \
  -md Ornith-1.5-35B-A3B-DFlash2-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 -c 32768

# Qwen3.5-4B Q5_K_M + built-in MTP n3 (863.1 plain pp2k / 40.50 code / 48.69 ceil)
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

### 8. Linux Mesa RADV `wave64` (Radeon 780M · `0` Env Vars · `211.1×` NVMe Restart · `387.2` pp @ 32K)
```bash
# Verified on Beelink SER7 Pro (Radeon 780M, Mesa RADV wave64, 0 resets, 0 manual env vars)
llama-server -m Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --lazy-mode on --qsa-photon --qsa-photon-topk 512 \
  --cache-disk-dir ./kv-cache --cache-disk-mib 8192 \
  -dev Vulkan0 -ngl 999 -fa on -ctk q8_0 -ctv q4_0 -b 1024 -ub 1024 -c 36864
```

---

## Full Verified End-to-End `llama-server` Table (`v1.2.3` · All 11 Families)

> **Radical Transparency Rule:** Every number below is **100% end-to-end `llama-server`** measured on quiet, settled rigs with **`0` env vars**, `temperature=0`, `seed=42`, and exact output verification (`TOKENS_EXACT`) — never synthetic `llama-bench` cherry-picking and never blended prompts. Primary Windows rig: **Minisforum AI X1 Pro-470** (**AMD Radeon 890M**, 96 GB DDR5-5600, Samsung 9100 PRO NVMe, Windows AMDVLK). Primary Linux rig: **Beelink SER7 Pro** (**AMD Radeon 780M**, 48 GB DDR5, CachyOS Mesa `26.3.1` RADV `wave64`).

| Model Family & Quant | Best Mode / Drafter | Real Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`pp2k`) | Dual-Rig & High-Context Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe + Hyperflare + **0-KV `DFly2-B6`** / `DSpark` | **8.52** | **14.32** *(DSpark)* | **8.35** | **15.51** *(15.34 swp)* · **16.13** *(DSpark)* | **73.95** *(+12.5% REC)* · **73.34** *(DFly2)* | Built-in Hyperflare, `0` env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | **`DFlash2 r0831`** / **`DSpine2 Q8_0`** / **0-KV `DFly2`** / `MTP` | **9.14** *(DF2)* · **9.13** *(DSpine2)* | **9.51** *(DSpine2 REC)* · **10.81** *(MTP)* | **8.42** *(DSpine2)* | **15.43** *(DF2)* · **13.66** *(DFly2)* | **77.3** *(76.1 plain)* | New `DSpine2` short record (`9.51`) |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan **0-KV `DFly2 Q8_0`** | **13.57** | **9.81** | **10.85** *(REC)* | **21.26** | **115.0** | World-first Vulkan 0-KV `DFly2`, new long record |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` (`Looped T=2`: **`22.96` code**) | **31.48** *(DF2 REC)* | **27.68** | **23.43** | **35.37** | **264.1** | New `DFlash2` coding record (`31.48`) |
| **Qwen4-35B-A3B** (`UD-IQ3_S` / `GSQ-RCO IQ3_XXS`, `--lazy-mode on`) | `DFlash2` · `D-MTP` · **PHOTON-512** · **NVMe Cache** | **44.59** *(DF2)* · **41.13** *(D-MTP)* | **26.82** *(GSQ)* · **25.63** *(UD)* | **48.40** *(DF2 REC)* · **42.62** *(D-MTP)* | **83.24** *(UD)* · **80.00** *(GSQ REC)* · **72.87** *(D-MTP)* | **627.55** *(UD REC)* · **580.10** *(GSQ REC)* | **`51.4 tg @ 128K`**, **`41.4 tg / 547 pp @ 234K`**, **`481 pp @ 472K`**, **`357 pp @ 1M`**, **`153.9×` NVMe TTFT**, SER7 **`387.2 pp @ 32K`** |
| **Looped-Qwen4 `v4` & `Loop4-HC v3.0`** (`T=3` / `72L`) | Native Vulkan + `DFlash2 Q8_0` · `--loop-think-only` | **32.30** *(REC)* | **20.20** *(LTO exact)* | **28.71** *(REC)* | **52.36** *(REC)* | **303.87** *(v4 REC)* · **308.5** *(v3 split)* | New records on coding, long (`+11.1%`), ceil & pp2k |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (`MUL_MAT_ID_PACKED` + `BM128` + `FA_MMQ` + Hadamard `IQ4_NL`) | **39.81** *(NVFP4)* · **30.33** *(Q4)* | **40.23** *(NVFP4)* · **30.52** *(Q4)* | **39.55** *(NVFP4)* · **30.27** *(Q4)* | **40.88** *(NVFP4)* · **30.55** *(Q4)* | **721.05** *(NVFP4 REC)* · **810.01** *(Q4 REC)* | **`36K` `405.3 pp / 26.0 tg`**, **`221K` `5/5+7747`**, **`28.2×` NVMe TTFT**, `IQ4_NL` beats `F16` PPL |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` · `MTP3` · `IQ2_XXS` `44.5` plain | **49.08** | **41.16** | **38.30** | **109.84** | **812.70** *(Q4 REC)* · **838.78** *(IQ2 REC)* | **`32K` `504.8 pp` (`3/3`)** · SER7 `58.41` ceil / `333.8` pp2k |
| **Inkling-2-Mini 26B** (`ISTA GSQ-RCO IQ3_S` / `Ora` / `NVFP4`) | `DFlash2 Q8_0` · **`REL_BIAS` Fusion** · `LoopCD` | **36.61** *(IQ3_S)* · **32.41** *(NVFP4 REC)* | **36.14** *(Ora)* | **35.14** *(Ora)* | **51.31** *(Ora)* · **48.35** *(IQ3_S REC)* | **392.97** *(Ora REC)* · **385.90** *(IQ3_S REC)* | **`32K` `327.0 pp` (`3/3`)**, **`246K` `139.8 pp / 9.25 tg` (`5/5+7747`)** |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL` / `Huihui`) | Native Vulkan **`DSpine-b16`** / `DFlash2` / `Looped T=2` | **22.49** *(IQ3_S)* · **21.24** *(Q4)* | **16.94** | **19.18** | **44.02** *(IQ3_S REC)* · **41.97** *(Huihui)* · **33.89** *(Q4)* | **170.0** *(154.1 plain REC)* | **`+8.9%` `DSpine-b16` ceiling record** across all 3 quants |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0` / `MTP4` (`HSK=512 FA_COOPMAT1`) | **53.30** | **38.73** | **37.49** | **63.43** *(REC)* | **1,383.80** *(plain REC)* | SER7 780M `30.26` code / `27.23` short / `982.0` pp2k |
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
- **[Verified Settled Performance (`v1.2.3`)](./docs/arifi/PERFORMANCE.md)** — Complete 11-family dual-rig scoreboard, `32K → 1M` real-text scaling, NVMe prefix cache proof, KV quant PPL & Best Running Presets
- **[Flint 1.1 NVFP4 Benchmark & Upstream Windows UMA Report](./docs/arifi/FLINT-V11-BENCHMARK.md)** — Full `NVFP4` vs `Q4_K_M` speed, WikiText-2 PPL, C++20 diff, and upstream Windows WDDM root cause
- **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)** — Full map of every ArifiLabs engine innovation above upstream `llama.cpp`
- **[Platforms & Portability](./docs/arifi/PLATFORMS.md)**: Windows 890M + Linux 780M `wave64` (`16,733/16,733` TBO) Vulkan parity & OS boundary map
- **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)** — Clean upstream sync & zero-quality-loss regression gate
- **[Engineering Decisions](./docs/arifi/DECISIONS.md)** — Architectural decisions & measured trade-offs
- **[Native 0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16–32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)**

---

## License & Upstream Credit
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](./LICENSE)).
