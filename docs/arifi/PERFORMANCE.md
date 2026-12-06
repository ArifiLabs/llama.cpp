# ArifiLabs `llama.cpp` — Verified Settled Performance (`v1.2.1-b12977`)

**Primary Windows Rig:** Minisforum AI X1 Pro-470 · **AMD Ryzen AI 9 HX 470** · **AMD Radeon 890M integrated GPU** · 96 GB DDR5-5600 UMA (72 GB VRAM carve) · Samsung 9100 PRO NVMe · **Zero discrete GPU**
**Primary Linux Rig:** Beelink SER7 Pro · **AMD Radeon 780M integrated GPU** · 48 GB DDR5 · Mesa RADV `wave64`
**Backend:** 100% Portable `ggml-vulkan` (`Vulkan0` — Windows AMDVLK & Linux Mesa RADV, zero CUDA/ROCm lock-in)
**Method:** Quiet settled hardware, `temperature=0`, `seed=42`, exact output verification (`TOKENS_EXACT`). Five workloads always separated — **never mixed**: Real Coding, Short Chat, Long Prose, Max Ceiling, and 2k Prefill (`pp2k`).

---

## Complete 11-Family Scoreboard (4B to 763B · Zero Blanks)

| Model & Quant | Best Mode / Drafter | Real Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`pp2k`) | Verification / Dual-Rig Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash-1017 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe Pool + Hyperflare + 0-KV `DFly2-B6` / `DSpark` | **8.37** | **14.32** *(DSpark)* | **8.35** | **15.17** *(DFly2)* · **16.13** *(DSpark)* | **68.0** | `-39.4%` NVMe pool stall, `0` manual env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | Auto NVMe Pool + `DFlash2` / 0-KV `DFly2` / `DSpine2` / `MTP` | **9.03** *(MTP)* · **8.73** *(DSpine2)* | **10.81** *(MTP)* | **8.14** *(MTP)* | **15.43** *(DF2)* · **13.66** *(DFly2)* | **77.3** | `4/4 TOKENS_EXACT` · `109 GB` 3-bit `8.59` |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan `hy_v4_next_dfly` `Q8_0` (0-KV) | **13.57** | **9.81** | **10.46** | **21.26** | **115.0** | World-first Vulkan 0-KV `DFly2` · `4/4 TOKENS_EXACT` |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` / `Q4_0` (`Looped T=2`: `27.83`) | **31.05** | **27.68** | **23.43** | **35.37** | **264.1** | `2.17×` Strata HIP pp2k · Native Vulkan Looped T=2 |
| **Qwen4-35B-A3B** (`UD-IQ3_S`, Sparse Hybrid MoE) | `DFlash2 Q8_0 n7` (`next_layer_mix`) · `50K` Sparse | **44.59** *(43.88 sweep)* | **26.22** *(plain)* | **43.94** *(43.23 sweep)* | **82.90** *(80.47 sweep)* | **528.4** *(plain)* · **483.2** *(DF2)* | **`100%` ceil acc** · **`50K` `497.61 pp` (`3/3` needles)** |
| **Looped-Qwen4-35B-A3B `v4` & `Loop4-HC v3.0`** (`T=3` / `72L`) | Native Vulkan + `DFlash2 Q8_0` · `--loop-think-only` | **31.89** *(+58%)* | **15.01** *(20.2 LTO)* | **20.09** | **42.10** | **288.6** *(v4)* · **308.5** *(v3 split)* | **`+47.2%` LTO exact** · **`+8.4%..+10.5%` prompt-split** |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (`MMID BM128` + `FA_MMQ` + `AMAX_SCALE`) | **39.81** *(NVFP4)* · **30.14** *(Q4)* | **40.23** *(41.34 bench)* · **30.52** *(Q4)* | **39.55** *(NVFP4)* · **30.27** *(Q4)* | **39.92** *(NVFP4)* · **30.20** *(Q4)* | **645.6** *(816.9 bench)* · **713.6** *(Q4)* | **`36K` `410.34 pp` (`3/3`)** · **`32K` `+17%`** · SER7 `28.41 / 540` |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` (`n15` ceil) · `IQ2_XXS` `44.5` plain | **49.08** | **41.16** | **38.30** | **109.84** | **749.0** | **`32K` `494.31 pp` (`3/3` needles)** · `1.64×` `Q6_K down_proj` |
| **Inkling-2-Mini 26B** (`Ora-2.6bpw` / `ISTA GSQ-RCO IQ3_S`) | `IncoAI DFlash2 Q8_0` (`0× CONT` + `MMID BM128`) | **36.43** *(IQ3_S)* · 27.13 *(Ora)* | **36.14** *(Ora)* · 22.82 *(Ora plain)* | **35.14** *(Ora)* | **50.58** *(Ora)* · **43.73** *(IQ3_S)* | **371.6** *(Ora)* · **370.7** *(IQ3_S)* | **`426.7` bench `pp2048`** · **`32K` `314.4 pp` (`3/3`)** · `c:4/4` |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL`) | Native Vulkan `DSpine-b16` / `DFlash2` | **22.49** *(IQ3_S)* · **20.88** *(Q4)* | **16.94** | **19.18** | **40.39** *(IQ3_S)* · **31.47** *(Q4)* | **170.0** *(146.5 plain)* | **`4/4 TOKENS_EXACT`** · Looped T=2 `+17.2%` vs stock |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0 n3` / Plain (`HSK=512 FA_COOPMAT1`) | **53.16** | **38.73** *(24.9 plain)* | **35.46** | **62.82** | **1,358.2** *(pp2k)* · **1,405.0** *(pp512)* | **`+32.6%` `pp2048_d4k_q8`** · SER7 `1,043 pp512 / 20.45 tg` |
| **Qwen3.5-4B** (`Q5_K_M`) | Built-in `MTP n3` / Plain | **39.95** | **22.76** *(plain)* | **31.51** | **47.36** | **614.3** | **`+50.8%`** MTP n3 gain |

---

## High-Context Multi-Needle Recall Gate (`v1.2.1-b12977` — `12/12` Needles PASS)

| Model | Prompt Context | KV Quant | Prefill (`t/s`) | Decode (`t/s`) | Needles |
|---|---:|---|---:|---:|---:|
| `Qwen4-35B-A3B UD-IQ3_S` | `49,677` | `q4_0` | **`497.61`** *(+18.1% vs v1.2.0)* | `16.28` | **`3/3` PASS** |
| `Flint-v1.1 NVFP4` | `35,814` | `q8_0` | **`410.34`** *(+14.2% vs v1.2.0)* | `12.61` | **`3/3` PASS** |
| `Ornith-1.5 Q4_K_M` | `31,746` | `q8_0` | **`494.31`** *(+19.3% vs v1.2.0)* | `17.47` | **`3/3` PASS** |
| `Inkling-2-Mini GSQ-RCO IQ3_S` | `31,735` | `q8_0` | **`314.42`** | `16.76` | **`3/3` PASS** |

---

## Verification & Reproducibility
- **Windows 890M Vulkan0:** `test-alloc` PASS · `test-chat` PASS · `test-backend-ops -b Vulkan0` **`25,086 / 25,491`** PASS (`0` failures on any added/modified op).
- **Linux 780M Mesa RADV `wave64`:** `34/34 test-alloc` · `test-chat` PASS · **`2,901 / 2,901`** `Vulkan0` `test-backend-ops` PASS · `0` AMDGPU resets.
- **Interactive Explorer:** https://arifilabs.com/llama-cpp/benchmarks/
