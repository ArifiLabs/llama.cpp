# ArifiLabs `llama.cpp` Verified Settled Performance (`v1.2.6-b13122`)

**Primary Windows Rig:** Minisforum AI X1 Pro-470 · **AMD Ryzen AI 9 HX 470** · **AMD Radeon 890M integrated GPU** · 96 GB DDR5-5600 UMA (72 GB VRAM carve) · Samsung 9100 PRO NVMe · **Without a discrete GPU**
**Primary Linux Rig:** Beelink SER7 Pro · **AMD Radeon 780M integrated GPU** · 48 GB DDR5 · CachyOS Linux · Mesa `26.3.2-1` RADV `wave64`
**Backend:** 100% Portable `ggml-vulkan` (`Vulkan0`: Windows AMDVLK & Linux Mesa RADV, zero CUDA or ROCm lock-in, **zero manual environment variables**)
**Method:** **100% end-to-end `llama-server`** (no synthetic `llama-bench` cherry-picking), quiet settled hardware, `temperature=0`, `seed=42`, exact output verification (`TOKENS_EXACT` + Vulkan0 == Pure CPU parity + `5/5 + 7747` multi-needle recall). Five workloads are always separated and never mixed: Real Coding, Short Chat, Long Prose, Max Ceiling, and 2K Prefill.

---

## 0. `v1.2.6-b13122` Verified Full-Spectrum Highlights (`193/193` Cells, All `12` Families `2K -> 944K`, `11d493a14a`)

*Every cell below was measured end-to-end on `llama-server` (`v1.2.6-b13122`, `0` manual env vars, `0` GPU resets) and is browsable interactively with full curves & CLI recipes at [arifilabs.com/llama-cpp](https://arifilabs.com/llama-cpp/) and [arifilabs.com/llama-cpp/benchmarks](https://arifilabs.com/llama-cpp/benchmarks/).*

| Model Family | Flagship `v1.2.6` Setup (`0` env vars) | `2K` Highlights (`pp / code / peak`) | High-Context Decode (`32K -> 944K ~1M`) | VRAM / Recall Gate |
|---|---|---:|---|---|
| **Qwen4-35B-A3B** | `UD-IQ3_S` / `GSQ-IQ3_XXS` / `Dondon` + `DFlash2` + `--kv-tail 256` | `726.3 / 50.34 / 79.76` (`IQ2_XXS` **`85.18`**) | `234K` **`38.03`** · `472K` **`38.50`** · **`944K (888Kt)` `33.65 tok/s` (`+71.2%` vs v1.2.5; `572.5 pp` PHOTON-512)** | `24.3 GiB` @ 1M (`21.1` GSQ) · `5/5+7747` |
| **DeepSeek-V4.1-763B** | `GSQ-RCO IQ2_XXS` + Auto NVMe + `DFly2` / `DSpark` (`103G` Engram trim) | `49.23 / 9.31 / 13.00` (`DSpark` bit-exact) | `32K Plain` `5.66` · **`32K DFly2` `8.48` (`100%` acc)** · **`64K (52.6Kt) DSpark` `7.15 tok/s` (`85.7%` acc)** | `+6.03 GiB` pool · `4.43 GiB` OS free flat · `5/5+7747` |
| **GLM-5.3-460B** | `GSQ-RCO 3.0-bit` (`109.4 GB`) & `Maya-S-v2` + `DFlash2` / `0-KV DFly2` | `GSQ 3.0-bit` **`10.19 peak (+35-39%)`** · `Maya DF2` **`9.05 / 12.22`** | `32K GSQ 3.0-bit` `6.19` · **`64K GSQ 3.0-bit` `6.08`** · **`64K Maya DFly2` `7.10 tok/s`** | `+5.19 GiB` pool · `-55.6%` NVMe wait · `5/5+7747` |
| **Ornith-1.5-35B-A3B** | `Q4_K_M` + `DFlash2` `n15 AutoConf` / `MTP n3` | `971.5 / 38.2 / 95.06` (`+18.6%`) | `64K` `33.92` · **`128K` `27.14` (`+137.7%`, `MTP 31.54`)** · **`256K (206Kt)` `23.62 tok/s` (`2.07x` v1.2.5 @ 128K)** | `5/5+7747` |
| **Inkling-2-Mini 26B** | `GSQ-RCO IQ3_S` / `NVFP4` / `Ora` + `DFlash2` / `DSpark` | `400.7 / 27.96 / 30.57` (`Ora DF2` `41.18`) | `32K` **`34.71`** (`Ora DSpark` **`35.77`**) · `128K` **`25.17`** · **`246K (217Kt)` `20.15 tok/s` (`NVFP4 2.10x`)** | `-1.43 GiB` reclaimed · `13.1 GiB` @ 246K · `5/5+7747` |
| **Nemotron-3.5-Bolt-E4B** | `IQ4_NL` / `Q4_K_M` + `DFlash` (`HSK>=512` `FA_COOPMAT1`) | `1,396.3 / 54.49 / 93.37` | **`32K Dense` `32.79` (`+121.3%`)** · `64K` **`32.60`** · **`128K Q4_K_M + DFlash` `717.2 pp / 23.97 tok/s`** | **`-2.00 GiB` VRAM reclaimed** (`4.30 GiB` @ 128K) · `5/5+7747` |
| **Qwen3.8-Flash-Next 125B** | `GSQ-RCO IQ3_S` + `DFlash2` / `MTP` | `275.1 / 26.51 / 40.65` | `64K` **`30.99`** (`MTP 25.92`) · **`128K` `258.5 pp / 25.43 tok/s`** | `5/5+7747` |
| **Tencent Hy4-Flash 220B** | `Maya-S IQ2_S` + `O(1)` `0-KV DFly2` | `102.1 / 11.23 / 21.26` | **`32K` `10.37 tok/s` (`+52.1%`)** · **`64K` `8.39 tok/s`** | `5/5+7747` |
| **Qwen3.8-27B Dense** | `ISTA IQ3_S` / `UD-Q4_K_XL` + `DSpine` / `MTP` | `186.7 / 25.14 / 40.96` | `32K` `20.21` · **`64K DSpine` `18.23` (`4.4x` plain)** · **`128K DSpine` `12.56 tok/s`** (`MTP 64K 11.20` bit-exact) | `5/5+7747` |
| **Flint-v1.1 39.8B** | Native `NVFP4` & Uncensored `LoRA` (PHOTON v2) | `866.3 / 39.73 / 40.00` | `64K LoRA` **`27.69`** · `128K NVFP4` **`24.00`** · `221K` `18.22` | `5/5+7747` |
| **Qwen3.5-4B** | `Q5_K_M` + `MTP-adaptive` | `1,031.3 / 44.1 / 53.84` | `64K` **`39.96`** · **`128K` `30.83 tok/s` (`100%` acc)** | `5/5+7747` |
| **Nanbeige4.3-3B** | `Q4_K_M` + `DFlash2` + `--kv-tail 256` | `566.1 / 35.38 / 76.70` | `64K` **`21.57` (`+38.6%`)** · **`128K` `16.03 tok/s` (`+90.6%`)** | `7.53 GiB` @ 128K · `5/5+7747` |
| **SER7 Linux `780M` RADV** | Live Jarvis `Qwen4 Dondon` `-np 2` + `llama-voice.cpp v0.6.0` | `395.9 pp` @ 11K | **`31K` `32.22 tok/s` (`+26.0%`, bit-exact)** · **`192/196 (98.0%)` HA record** · `OmniVoice -6.2%` / `Reverb -6.7%` / TTFA `-16.3%` | **`-995 MiB` live RAM** · `0` resets · `0` env vars |

---

## 1. Complete 12-Family Scoreboard: X1 `890M` Windows (Baseline `v1.2.5`, `03557e8be7`)

| Model & Quant | Best Mode / Drafter | Real Coding (`tok/s`) | Short Chat (`tok/s`) | Long Prose (`tok/s`) | Max Ceiling (`tok/s`) | 2K Prefill (`tok/s`) | Verification & High-Context Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash-1017 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe + Hyperflare + 0-KV `DFly2-B6` / `DSpark` / `Looped 52L` | **8.66** *(DFly2 REC)* · **6.90** *(Loop +18.2%)* | **14.32** *(DSpark)* | **8.35** | **15.79** *(DFly2 REC)* · **7.39** *(plain +8.4%)* | **76.50** *(plain +3.4%)* · **74.33** *(DFly2)* | **`32K` `7.07 tok/s` decode (`89.3%` acc, `5/5+7747`)**, `0` env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | `DFlash2 r0831` / `DSpine2` / 0-KV `DFly2` / `MTP n2` | **9.63** *(DF2 REC)* · **9.49** *(DSpine2)* | **10.81** *(MTP)* | **8.73** *(DSpine2 REC)* · **8.40** *(MTP +11.6%)* | **13.75** *(DSpine2 REC)* | **79.81** *(MTP +6.4%)* · **78.47** *(plain)* | **`32K` `6.55 tok/s` decode (`84.1%` acc, `5/5+7747`)** · GSQ 3-bit `+15% to +17%` |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan `hy_v4_next_dfly` `Q8_0` (0-KV) | **11.23** *(13.57 best)* | **8.66** *(plain)* | **10.85** | **21.26** | **102.14** *(plain +5.1%)* · **102.00** *(DFly2)* | **`32K` `54.24` prefill / `6.82` decode (`52.2%` acc, `5/5+7747`)** |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` / `MTP dven40k` / `Looped T=2` | **26.51** *(DF2)* · **23.06** *(Loop REC)* | **21.20** *(DF2)* · **18.27** *(MTP +5.4%)* | **27.06** | **40.65** *(DF2)* · **26.25** *(Loop REC)* | **275.11** *(DF2)* · **255.17** *(swp +14.7%)* · **178.43** *(Loop +11.5%)* | **`64K` `261.9` prefill / `21.89` decode (`58.3%` acc, `5/5+7747`)** |
| **Qwen4-35B-A3B** (`Dondon D-Q3_K_S` / `Q2_K_S` / `IQ2_XXS` / `UD-IQ3_S`) | `DFlash2 Q8_0` · `D-MTP` · `PHOTON-512` · `--kv-tail 256` | **55.45** *(GSQ +46.6%)* · **52.04** *(UD +22.8%)* · **51.34** *(IQ2)* | **36.95** *(Q2_K_S)* · **36.56** *(Q3_K_S)* | **49.26** *(D-MTP +17.9%)* | **86.40** *(UD REC)* · **84.54** *(IQ2)* · **82.80** *(Q3)* | **755.79** *(UD +20.4%)* · **733.24** *(DF2 +27.8%)* | **`128K` `45.21` dec (`+49%`), `234K` `40.13` / `573.8`, `472K` `542.6` / `23.72`, `944K (~1M)` `499.7` prefill / `22.00` dec (`5/5+7747`, `22.5 GiB`)** |
| **Looped-Qwen4 `v4` & `Adaptive-Looped v3`** (`T=3` / `72L`) | Native Vulkan + `DFlash2 Q8_0` · `--loop-adaptive` | **31.79** *(v4)* | **20.54** *(+39.3%)* | **26.32** | **52.79** *(v4 REC)* | **395.15** *(v4 +30.0% REC)* | `23.9 MB` zero-drift sidecar (`--loop-adaptive` 4-stream HC syndrome) |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (Zero Drafter + PHOTON v2 + `--kv-tail 256`) | **39.73** *(NVFP4)* · **30.26** *(Q4)* | **37.78** | **39.55** | **40.00** *(NVFP4)* | **866.32** *(NVFP4 +20.1% REC)* · **807.74** *(Q4)* | **100% Vulkan0 == CPU parity** · `32K` `698/34.7`, `64K` `602/31.4`, `128K` `433/26.9`, **`221K` `196.8` / `18.22` (`+40.2%`, `5/5+7747`)** |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` · `MTP3` · `IQ2_XXS` `46.13` plain | **46.13** *(IQ2 REC)* · **37.49** *(DF2)* | **43.87** *(IQ2)* | **44.27** *(IQ2)* | **109.42** *(DF2)* · **45.29** *(IQ2)* | **971.46** *(Q4 +19.5% REC)* · **968.31** *(IQ2 REC)* | **`32K` `680.1` prefill (`+34.7%`) / `30.17` dec**, `64K` `601.6/26.8`, **`128K` `426.9/25.52` (`+21.7%`, `5/5+7747`)** |
| **Inkling-2-Mini 26B** (`ISTA IQ3_S` / `Ora` / `NVFP4`) | `DFlash2 Q8_0` · `LoopCD` · `DSpark` | **40.12** *(IQ3_S +39.3% REC)* · **26.46** *(LoopCD +27%)* | **19.49** | **25.32** | **47.76** *(IQ3_S)* · **42.76** *(LoopCD +32.4%)* | **421.28** *(Ora +9.2%)* · **409.72** *(IQ3_S +8.5%)* | NVFP4 WT2 PPL `7.1185` bit-exact · `32K` `29.05` dec (`+7.9%`), `128K` `213.6/12.01`, **`246K` `146.8/8.75` (`5/5+7747`)** |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL` / `Huihui`) | Native Vulkan `DSpine-b16` / `DFlash2` / `Looped T=2` | **25.14** *(IQ3_S +26.5% REC)* · **21.77** *(Q4 +33.8%)* | **11.41** *(IQ3_XXS)* | **12.81** | **42.46** *(DSpine)* · **28.27** *(IQ3_XXS +24.8%)* | **186.72** *(Q4 DF2 +35.0% REC)* · **186.05** *(plain +24.9%)* | **`32K` `150.0/11.56` (`5/5+7747`)**, **`64K` `136.3/4.37` (`5/5+7747`)** · Looped T=2 `+40.2%` coding |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0` / `MTP4` | **54.49** *(DF +29.3%)* | **35.06** | **34.79** | **93.37** *(n3 peak)* · **62.93** *(swp)* | **1,396.34** *(plain REC)* · **1,299.59** *(DF)* | **`32K` `1,014.4` prefill / `14.82` decode (`5/5+7747`)** |
| **Qwen3.5-4B** (`Q5_K_M`) | Built-in `MTP n3` · PHOTON v2 + `--kv-tail 256` | **40.51** *(MTP3)* | **27.46** *(MTP3 +14.8%)* | **30.86** | **48.17** *(MTP3)* | **1,031.27** *(plain +19.5% REC)* · **970.44** *(MTP +33.5%)* | **`64K` `707.1` prefill / `20.41` decode (`+7.3%`, `5/5+7747`)** · `--kv-tail` cuts 30% KV PPL gap |
| **Nanbeige4.3-3B** (`Q4_K_M`, 2x-Looped 44L Dense) | **NEW `DFlash2 Q8_0`** + `--kv-grow` + `--kv-tail 256` | **35.38** *(2.11x vs plain)* | **24.78** | **23.63** *(32K)* | **70.36** *(n7, 4.2x)* · **76.70** *(n15, 4.6x)* | **566.14** *(plain)* · **556.59** *(DF2)* | `4.23 GiB` VRAM @ 2K · `32K` `23.63`, `64K` `15.56` (`6.26 GiB`), **`128K` `8.41` in `7.53 GiB` VRAM (`5/5+7747`)** |

---

## 2. Real-World High-Context Scaling (`32K` to `1M`, X1 `890M` & SER7 `780M`, `03557e8be7`)

*Non-repetitive WikiText-2 articles with 5 planted needles (`ALPHA-9142` through `ECHO-7747` at 10% to 90% depth) + exact cross-needle `7747` verification key, measured end-to-end on `llama-server` (`v1.2.5`, `0` manual env vars).*

| Model & Rig | Context (`prompt_n`) | Setup (`--kv-tail 256` where noted) | Prefill (`tok/s`) | Decode (`tok/s`) | Recall Gate | Key `v1.2.5` Win |
|---|---:|---|---:|---:|---|---|
| **`Qwen4-35B` Dondon `D-Q3_K_S` (X1 890M)** | **`944K` (`888,236`)** | Native `top_k=2048` `IQ4_NL/IQ2_NL` + `--kv-tail 256` | **`499.71`** | **`22.00`** | **`5/5 + 7747`** | **`+40.0%` prefill (`+26.3%` vs v1.2.4), `2.51x` decode vs v1.2.3, `5.32 GiB` 1M KV (`22.5 GiB` total)** |
| **`Qwen4-35B` Dondon `D-Q3_K_S` (X1 890M)** | `472K` (`445,593`) | Native `top_k=2048` `IQ4_NL/IQ2_NL` + `--kv-tail 256` | **`542.55`** | **`23.72`** | **`5/5 + 7747`** | **`+12.9%` prefill vs v1.2.4, `1.86x` decode vs v1.2.3, `19.01 GiB` total VRAM** |
| **`Qwen4-35B` Dondon `D-Q3_K_S` (X1 890M)** | `234K` (`219,691`) | Native + `DFlash2 Q8_0` + `--kv-tail 256` | **`573.82`** | **`40.13`** | **`5/5 + 7747`** | **First `>40 tok/s` at 234K on an iGPU (`+13.6%` decode, `+8.2%` prefill)** |
| **`Qwen4-35B` `UD-IQ3_S` (X1 890M)** | `128K` | Native + `DFlash2 Q8_0` + `--kv-tail 256` | **`581.30`** | **`45.21`** | **`5/5 + 7747`** | **`+49.0%` decode jump (`30.35 -> 45.21 tok/s`)** |
| **`Flint-v1.1 NVFP4` (X1 890M)** | `128K` / `221K` | PHOTON v2 `0.25` + `IQ4_NL/IQ2_NL` + `--kv-tail 256` | **`433.2`** / **`196.8`** | **`26.94`** / **`18.22`** | **`5/5 + 7747`** | **`+23.6%` 128K / `+40.2%` 221K decode vs v1.2.4 (`max_tokens=1024`)** |
| **`Ornith-1.5-35B Q4_K_M` (X1 890M)** | `32K` / `128K` | `DFlash2` (`32K`) / PHOTON v2 (`128K`) | **`680.1`** / **`426.9`** | **`30.17`** / **`25.52`** | **`5/5 + 7747`** | **`+34.7%` 32K prefill vs v1.2.3; `+21.7%` 128K decode** |
| **`Inkling-2-Mini` `GSQ-RCO IQ3_S` (X1 890M)** | `128K` / `246K` | `IQ4_NL/IQ2_NL` + `--kv-tail 256` | **`213.6`** / **`146.8`** | **`12.01`** / **`8.75`** | **`5/5 + 7747`** | **`+5.1%` 246K prefill vs v1.2.3; NVFP4 32K `29.05` dec (`+7.9%`)** |
| **`Nanbeige4.3-3B` `Q4_K_M` (X1 890M)** | `64K` / `128K` | `DFlash2` (`64K`) / Plain (`128K`) + `--kv-tail 256` | `244.5` / `128.8` | **`15.56`** / **`8.41`** | **`5/5 + 7747`** | **`128K` exact recall in just `7.53 GiB` total VRAM!** |
| **`Qwen3.8-27B` `UD-Q4_K_XL` (X1 890M)** | `32K` / `64K` | `DFlash2` (`32K`) / PHOTON v2 (`64K`) | **`150.0`** / **`136.3`** | **`11.56`** / **`4.37`** | **`5/5 + 7747`** | Exact dense recall at `32K` and `64K` |
| **`Qwen3.8-Flash-Next 125B` (X1 890M)** | `64K` (`61,834`) | `DFlash2 Q8_0` | **`261.89`** | **`21.89`** | **`5/5 + 7747`** | **`58.3%` draft acceptance at 64K** |
| **`DeepSeek-V4.1 763B` (X1 890M)** | `32K` (`30,851`) | Auto NVMe + `0-KV DFly2-B6` | `27.86` | **`7.07`** | **`5/5 + 7747`** | **`89.3%` draft acceptance at 32K on a 763B model on a mini-PC!** |
| **`GLM-5.3 460B` (X1 890M)** | `32K` (`31,026`) | Auto NVMe + `0-KV DFly2 IQ3_S` | `45.75` | **`6.55`** | **`5/5 + 7747`** | **`84.1%` draft acceptance at 32K** |
| **`Tencent Hy4-Flash 220B` (X1 890M)** | `32K` (`30,775`) | Auto NVMe + `0-KV DFly2 Q8_0` | `54.24` | **`6.82`** | **`5/5 + 7747`** | **`52.2%` draft acceptance at 32K** |
| **`Qwen4-35B` Dondon `D-Q3_K_S` (SER7 780M)** | `31K` (`31,409`) | `DFlash2` + `PHOTON-512` + **`--kv-tail 128`** | **`390.40`** | **`37.82`** | **`191/196` HA** | **`+51.8%` decode vs `--kv-tail 0` (`24.92 -> 37.82`) for `+8.1 MiB` RAM** |

---

## 3. Honest `16K` Combined LLM + Voice RAM Budget (`03557e8be7`, `-c 32768 --kv-grow -ot token_embd.weight=CPU`)

| Tier (`Qwen4-35B-A3B` + `DFlash2 Q8_0`) | Total GPU VRAM | 16K Prefill (`tok/s`) | 16K Sustained Code (`tok/s`) | Recall | Target Machine (+ `1.05 GiB` `llama-voice.cpp v0.6.0`) |
|---|---:|---:|---:|---|---|
| **Dondon `D-Q3_K_S` (`--kv-tail 256`) ★** | **`16.41 GiB`** | **`682.23`** | **`60.78`** | **`5/5 + 7747`** | 32 to 96 GB PCs (SER7 48 GB live: `21.90 GiB` combined, `15.0 GiB` free) |
| **Dondon `Q2_K_S` (`--kv-tail 256`)** | **`12.67 GiB`** | **`661.32`** | **`64.97`** | **`5/5 + 7747`** | 24 to 32 GB laptops (`10+ GiB` OS headroom) |
| **Dondon `IQ2_XXS` (`--kv-tail 128`)** | **`8.95 GiB`** | **`691.46`** | **`72.45`** | **`5/5 + 7747`** | **16 GB consumer laptops (`~10.0 GiB` combined LLM + Voice!)** |

---

## 4. Zero Quality Loss Proofs (`03557e8be7`, Vulkan0, 0 Env Vars)

- **NVFP4 Vulkan0 == Pure CPU Parity:** `test-backend-ops` `MUL_MAT nvfp4` **`51/51 PASS`**, `MUL_MAT_ID nvfp4` **`75/75 PASS`**. `Flint-v1.1 NVFP4` `/v1/chat/completions` matches pure CPU (`-dev none`) **100% token-for-token**. `Inkling-2-Mini NVFP4` WikiText-2 PPL (`b=8`) is **`7.1185` vs `7.1185`** (4-decimal identical across all `v1.2.5` kernel toggles, bit-exact SHA `0f4c351a3a8e`).
- **`--kv-tail 256` Perplexity Recovery:** On `Qwen3.5-4B` (`-c 2048`, 20 chunks), `iq4_nl/iq2_nl --kv-tail 256` recovers **30% of the quantized KV PPL gap** (`9.1539 -> 9.0309`, `0.0 s` overhead). On `Qwen4-35B` Dondon `D-Q3_K_S`, `iq4_nl/iq2_nl --kv-tail 256` hits **`5.7615`** (within `0.0138` of F16 KV `5.7477`) and cuts 6.5K WikiText-2 NLL in half (`0.8337 -> 0.4652`). Adding `--lora omp-v3 --lora-merge` drops 32-chunk PPL to **`5.5125`**.
- **Cold-Expert Sleep & Wake:** `11.5 to 13.4 GiB` released in `60 to 205 ms`; `1.68 s` Windows wake (`5.8x` vs reload) and `3.77 to 5.4 s` Linux 2-thread wake, **100% bit-exact greedy SHA**, KV cache `100%` intact.

---

## 5. SER7 `780M` Linux Mesa `26.3.2-1` RADV `wave64` Verification (`v1.2.5`, `03557e8be7`, `0` Env Vars, `0` Resets)

| Gate / Workload (`Linux Mesa 26.3.2-1 RADV wave64`) | Result | Measured Performance & Parity |
|---|---|---|
| **Build & Gate 1 TBO** | **100% PASS** | Zero-patch `582/582` GCC Release build, `test-chat` PASS, **`4,477 / 4,477`** Vulkan0 RADV TBO PASS (including `18/18` Union-Sparse GQA FA `i32_sparse=1` on 64 KiB LDS `GQA_TOK=4`), `0` AMDGPU resets |
| **4-Pass ABBA 11K Live Jarvis (`Dondon D-Q3_K_S`)** | **`+17.2%` decode** | Steady prefill **`405.10 tok/s` (`+1.48%`)**, warm decode **`28.88 -> 33.86 tok/s` (`+17.2%`)** |
| **31K Live Jarvis + `voice-unified` (`--kv-tail 128/256`)** | **`+51.8%` decode** | `--kv-tail 0`: `24.92 tok/s` -> **`--kv-tail 128`: `37.82 tok/s` (`+8.1 MiB`)** / **`--kv-tail 256`: `36.12 tok/s` (`+16.0 MiB`)**, `21.90 GiB` combined (`15.0 GiB` free) |
| **196-Task HA `assist-mini` Live Gate** | **`191/196` (`97.4%`)** | Tied #1 all-time, `start_vacuum-2` PASS, `0/199` Turn-2 false escalations, Turn-2 median **`950.2 -> 907.7 ms (-4.5%)`** |
| **Production `.akvc` v2 + 2-Slot OOM + Voice SSE** | **4/4 PASS** | LCP-primary `.akvc` ranking, `AKVC_VERSION=2` corrupt self-heal, 2-slot `15.3K` cancel flat at `16.01 GiB` (old `36.6 GiB` OOM gone), nested chunk-0 `reasoning_auto` verified against `llama-voice.cpp v0.6.0` |
| **Shared `llama-voice.cpp v0.6.0` Vulkan Ops** | **`1.72x` / `-14.7%`** | `CONV_TRANSPOSE_1D` `9.46 -> 5.49 ms` (`1.72x`), `OmniVoice Q5_0` `2.31x` per layer / **`844.0 -> 720.1 ms` (`-14.7%`, `4.52x RT`, bit-exact)**, `Reverb-TTS Q8_0` **`279.1 ms` (`12.0x RT`)** |

---

## 6. Interactive Explorer & Machine Receipts
- **Interactive Model Lab & Curves:** https://arifilabs.com/llama-cpp/
- **Filterable 71-Config Benchmark Matrix:** https://arifilabs.com/llama-cpp/benchmarks/
