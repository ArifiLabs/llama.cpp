# ArifiLabs `llama.cpp` — Verified Settled Performance (`v1.2.2-b12985`)

**Primary Windows Rig:** Minisforum AI X1 Pro-470 · **AMD Ryzen AI 9 HX 470** · **AMD Radeon 890M integrated GPU** · 96 GB DDR5-5600 UMA (72 GB VRAM carve) · Samsung 9100 PRO NVMe · **Zero discrete GPU**
**Primary Linux Rig:** Beelink SER7 Pro · **AMD Radeon 780M integrated GPU** · 48 GB DDR5 · CachyOS Linux · Mesa `26.3.1` RADV `wave64`
**Backend:** 100% Portable `ggml-vulkan` (`Vulkan0` — Windows AMDVLK & Linux Mesa RADV, zero CUDA/ROCm lock-in, **zero manual env vars**)
**Method:** **100% end-to-end `llama-server`** (no synthetic `llama-bench` cherry-picking), quiet settled hardware, `temperature=0`, `seed=42`, exact output verification (`TOKENS_EXACT`). Five workloads always separated — **never mixed**: Real Coding, Short Chat, Long Prose, Max Ceiling, and 2k Prefill (`pp2k`).

---

## 1. Complete 11-Family Scoreboard — X1 `890M` Windows (`v1.2.2-b12985`, `afbad97894`)

| Model & Quant | Best Mode / Drafter | Real Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`pp2k`) | Verification / Dual-Rig Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash-1017 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe + Hyperflare + 0-KV `DFly2-B6` / `DSpark` | **8.52** | **14.32** *(DSpark)* | **8.35** | **15.51** *(15.23 swp)* · **16.13** *(DSpark)* | **68.0** | `-39.4%` NVMe pool stall, `0` manual env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | `DFlash2 r0831` / `DSpine2 Q8_0` / 0-KV `DFly2` / `MTP` | **9.14** *(DF2)* · **9.13** *(DSpine2)* | **9.43** *(DSpine2)* · **10.81** *(MTP)* | **8.42** *(DSpine2)* | **15.43** *(DF2)* · **13.66** *(DFly2)* | **77.3** *(72.5 DSpine2)* | **`+47.7%` DF2 code · `+53%` DSpine2 ceil** · `4/4` exact |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan `hy_v4_next_dfly` `Q8_0` (0-KV) | **13.57** | **9.81** | **10.76** | **21.26** | **115.0** | World-first Vulkan 0-KV `DFly2` · `4/4 TOKENS_EXACT` |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` (`Looped T=2`: **`22.96` code**) | **31.05** *(30.52 swp)* | **27.68** | **23.43** | **35.37** *(34.85 swp)* | **264.1** | New Looped T=2 code record (`22.96` / `25.86` ceil) |
| **Qwen4-35B-A3B** (`UD-IQ3_S`, `--lazy-mode on`) | `DFlash2 Q8_0 n7` · **`D-MTP Q8_0`** · **50K Sparse** | **44.59** *(DF2)* · **41.13** *(D-MTP)* | **25.63** *(plain)* | **43.94** *(DF2)* · **41.56** *(D-MTP)* | **83.24** *(DF2)* · **72.44** *(D-MTP)* | **604.7** *(plain REC)* · **557.3** *(DF2)* | **`64.70 t/s` D-MTP @ 10.2K (`6/6`)** · **`509.5 pp` @ 50K (`3/3`)** |
| **Qwen4-35B-A3B** (`GSQ-RCO IQ3_XXS`, `--lazy-mode on`, `18.1 GiB`) | `DFlash2 Q8_0` / `D-MTP Q8_0` / **PHOTON QSA** | **41.92** *(DF2)* · **35.76** *(D-MTP)* | **26.82** *(plain)* | **38.24** *(D-MTP)* | **76.33** *(DF2)* · **66.03** *(D-MTP)* | **537.0** *(DF2)* · **532.9** *(PHOTON 12K)* | **SER7 780M: `192/196 (98.0%)` official HA `assist-mini`** |
| **Looped-Qwen4-35B-A3B `v4` & `Loop4-HC v3.0`** (`T=3` / `72L`) | Native Vulkan + `DFlash2 Q8_0` · `--loop-think-only` | **32.02** *(31.37 swp)* | **20.20** *(LTO exact)* | **25.84** | **51.14** *(50.37 swp)* | **290.7** *(v4)* · **308.5** *(v3 split)* | **`+47.2%` LTO exact** · **`+8.4%..+10.5%` prompt-split** |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (`MUL_MAT_ID_PACKED` + `BM128` + `FA_MMQ` + `AMAX_SCALE`) | **39.81** *(NVFP4)* · **30.23** *(Q4)* | **40.23** *(NVFP4)* · **30.52** *(Q4)* | **39.55** *(NVFP4)* · **30.27** *(Q4)* | **40.88** *(NVFP4)* · **30.20** *(Q4)* | **708.8** *(NVFP4 REC)* · **793.5** *(Q4 REC)* | **`36K` `404.0 pp / 21.3 tg` (`3/3`)** · SER7 `28.41 / 540.0` |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` · `MTP3` (`42.30` code) · `IQ2_XXS` `44.5` plain | **49.08** | **41.16** | **38.30** | **109.84** *(109.09 swp)* | **777.3** *(Q4 REC)* · **786.0** *(IQ2 REC)* | **`32K` `492.1 pp` (`3/3`)** · SER7 `58.41` ceil / `333.8` pp2k |
| **Inkling-2-Mini 26B** (`ISTA GSQ-RCO IQ3_S` / `Ora-2.6bpw`) | `IncoAI DFlash2 Q8_0` · **`LoopCD` (`--loop-cd-omega 0.5`)** | **36.61** *(IQ3_S REC)* · 27.13 *(Ora)* | **36.14** *(Ora)* · 22.90 *(plain)* | **35.14** *(Ora)* | **51.31** *(Ora)* · **50.76** *(LoopCD)* · **44.36** *(IQ3_S)* | **383.9** *(IQ3_S REC)* · **377.2** *(Ora)* | **`32K` `313.7 pp` (`3/3`)** · SER7 `201.2 pp2k (+11.3%)` |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL` / `IQ3_XXS`) | Native Vulkan `DSpine-b16` / `DFlash2` / `Looped T=2` | **22.49** *(IQ3_S)* · **21.24** *(Q4)* | **16.94** | **19.18** | **40.44** *(IQ3_S REC)* · **31.47** *(Q4)* | **170.0** *(146.5 plain)* | **`4/4 TOKENS_EXACT`** · `IQ3_XXS DF2 N=12`: `19.25` code |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0` / `MTP4` (`HSK=512 FA_COOPMAT1`) | **53.30** *(REC)* | **38.73** *(24.9 plain)* | **37.49** | **62.82** *(61.47 swp)* | **1,358.2** *(1,347 swp)* | SER7 780M `30.26` code / `27.23` short / `982.0` pp2k |
| **Qwen3.5-4B** (`Q5_K_M`) | Built-in `MTP n3` / Plain | **40.30** *(REC)* | **23.37** *(plain)* | **32.96** | **48.69** *(REC)* | **752.4** *(plain REC)* | New plain pp2k (+22.5%) & MTP3 records |

---

## 2. Native Vulkan PHOTON-Hopfield Dual-Rig Verification (`#8511` QSA + `#8510` Dense KV)

| Rig & Driver | Workload & Model | Baseline (OFF) | PHOTON-Hopfield (ON) | Speedup | Recall & Exactness Gate |
|---|---|---:|---:|---:|---|
| **X1 `890M` Win AMDVLK** | `Qwen3-4B` `28K` Dense `F16` KV (`--photon-open 0.05`) | `10.65 tg` | **`16.92 tg`** | **`1.59×`** | **`36/36` needles (`100%`)**, `0%` pp overhead, `EXACT_MATCH` @ `1.0` |
| **X1 `890M` Win AMDVLK** | `Qwen3-4B` `28K` Dense `Q8_0` KV (`--photon-open 0.05`) | `11.81 tg` | **`17.36 tg`** | **`1.47×`** | **`36/36` needles (`100%`)**, `3/3` multi-slot zero contamination |
| **X1 `890M` Win AMDVLK** | `Qwen4-35B-A3B GSQ` `12.2K` QSA `Q8_0` (`--qsa-photon-topk 64`) | `477.8 pp` | **`532.9 pp`** | **`+11.5%`** | **`3/3` needles**, `0` decode overhead, exact `D-MTP` `31/40` parity |
| **SER7 `780M` Linux RADV** | `MiniCPM5-2B` (42 FA) `28K` Dense `F16` (`--photon-open 0.05`) | `13.97 tg` | **`19.05 tg`** | **`1.36×`** | **`36/36` needles**, `EXACT_MATCH=True`, `12/12` zero contamination |
| **SER7 `780M` Linux RADV** | `Qwen4-35B-A3B GSQ` `12.2K` QSA `Q8_0` Plain (`topk 256..512`) | `342.7 pp` | **`387.6 pp`** | **`+13.1%`** | **`51/51` needles (`100%`)**, bit-exact SHA `e40044f65e4780cc` |
| **SER7 `780M` Linux RADV** | `Qwen4-35B-A3B GSQ` `12.2K` QSA `Q8_0` + `DFlash2` (`n7`) | `336.1 pp / 32.9 tg` | **`364.7 pp / 36.96 tg`** | **`+8.5% pp / +12.4% tg`** | **`85.1%` acc**, bit-exact SHA, **`0` AMDGPU resets** |

---

## 3. Native Vulkan `D-MTP` 10.2K Warm-Context Cascade (`Qwen4-35B-A3B UD-IQ3_S`, X1 `890M`)

| Mode | 10.2K Warm Decode (`t/s`) | Mean Draft Len | Acceptance | vs. Plain | vs. DFlash2 | Exactness |
|---|---:|---:|---:|---:|---:|---|
| Plain (`--lazy-mode on`) | `24.62` | `1.00` | — | `1.00×` | `0.76×` | Baseline |
| `DFlash2 Q8_0 (n7)` | `32.56` | `3.27` | `75.5%` | `1.32×` | `1.00×` | `6/6` Exact |
| **Native Vulkan `D-MTP Q8_0`** | **`64.70`** | **`6.82`** | **`95.5%`** | **`2.63×`** | **`1.99×`** | **`6/6` Bit-Exact** |

---

## 4. SER7 `780M` Linux Mesa RADV `wave64` Public Engine Suite (`v1.2.2-b12985`, `0` Env Vars, `0` Resets)

| Model & Mode (`Linux Mesa 26.3.1 RADV wave64`) | Short (`tg`) | Code (`tg`) | Peak Ceil (`tg`) | `pp2k` (`pp`) | Notes |
|---|---:|---:|---:|---:|---|
| `Qwen4-35B-A3B GSQ-RCO IQ3_XXS` + `DFlash2` + PHOTON | `24.0` | `27.3` | **`54.1`** | **`387.6`** *(12K PHOTON)* | **`192/196 (98.0%)` official HA `datasets/assist-mini`** (`18.1 GiB` GPU / `2.66 GiB` RSS) |
| `Ornith-1.5 IQ2_XXS` + `DFlash2 Q4_K_M` | `27.23` | `27.23` | **`58.41`** | **`333.79`** | `3/3` exact |
| `Inkling-2-Mini GSQ-RCO IQ3_S` + `DFlash2 Q8_0` | `12.19` | `12.19` | **`29.37`** | **`201.22`** | **`+11.3%` pp2k vs `v1.2.1`**, `5/5` exact |
| `Nemotron-3.5-Bolt-E4B IQ4_NL` + `MTP4` | **`27.23`** | **`30.26`** | **`30.26`** | **`982.01`** | **`+8.6%` code vs `rc3`**, `3/3` exact |
| `Flint-v1.1 NVFP4` Plain | **`28.41`** | `28.09` | `28.41` | **`540.04`** | **`+70%` vs `v1.0.1`**, `5/5` exact |

---

## 5. High-Context Multi-Needle Recall Gate (`v1.2.2-b12985` — `12/12` Needles PASS)

| Model | Prompt Context | KV Quant | Prefill (`t/s`) | Decode (`t/s`) | Needles |
|---|---:|---|---:|---:|---:|
| `Qwen4-35B-A3B UD-IQ3_S` (`--lazy-mode on`) | `49,681` | `q4_0` | **`509.50`** *(new record!)* | `16.44` | **`3/3` PASS** |
| `Flint-v1.1 NVFP4` | `35,818` | `q8_0` | **`403.95`** | **`21.32`** | **`3/3` PASS** |
| `Ornith-1.5 Q4_K_M` | `31,750` | `q8_0` | **`492.05`** | `16.76` | **`3/3` PASS** |
| `Inkling-2-Mini GSQ-RCO IQ3_S` | `31,740` | `q8_0` | **`313.69`** | `14.94` | **`3/3` PASS** |

---

## 6. Verification & Reproducibility
- **Windows 890M Vulkan0:** `scripts/os-check.py` PASS · `test-alloc` PASS · `test-chat` PASS · `test-backend-ops -b Vulkan0` (`MUL_MAT_ID`, `MUL_MAT`, `FLASH_ATTN_EXT`) PASS · `0` resets.
- **Linux 780M Mesa RADV `wave64`:** `scripts/os-check.py` PASS · `test-alloc` `30/30` PASS · `test-chat` PASS · **`8,167 / 8,167` `Vulkan0` `test-backend-ops` PASS** (`MUL_MAT_ID` `1,312/1,312`, `MUL_MAT` `843/843`, `FLASH_ATTN_EXT` `6,012/6,012`) · **`0` AMDGPU resets**.
- **Interactive Explorer (890M + 780M):** https://arifilabs.com/llama-cpp/benchmarks/
