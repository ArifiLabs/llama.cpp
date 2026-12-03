# ArifiLabs `llama.cpp` — Verified Settled Performance (`v1.0.0-b12898`)

**Hardware:** Minisforum AI X1 Pro · AMD Ryzen AI 9 HX 370 · **AMD Radeon 890M integrated GPU** · 96 GB DDR5-5600 UMA · Gen4 NVMe · **Zero discrete GPU**
**Backend:** Portable `ggml-vulkan` (`Vulkan0`, Windows 11 Adrenalin)
**Method:** Quiet settled box, `temperature=0`, `seed=42`, exact output verification (`TOKENS_EXACT`). Five workloads always separated — **never mixed**: Real C++20 Coding, Short Chat, Long Prose, Max Ceiling (`Count 1..300`), and 2k Prefill (`pp2k`).

---

## Complete 10-Model Scoreboard (27B to 763B · Zero Blanks)

| Model & Quant | Best Mode / Drafter | Real C++20 Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`pp2k`) | Receipt |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash-1017 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe MoE + Lazy Engram) | Auto NVMe Pool + `DSpark Q8_0` (`n4 p0.55`) | **7.59** plain / **7.57** drafted | **14.12** warm *(88.9% acc)* | **8.35** warm *(78.9% acc)* | **16.13** peak *(100% acc)* | **59.9** plain / **57.8** drafted | `bench/receipts/wave10-deepseek-v41-763b__READ-dsv41.txt` |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | Auto NVMe Pool + `MTP` / Native 0-KV `DFly2` (`p0.60`) | **9.03** *(MTP)* · **6.20** *(DFly2)* | **10.75** *(MTP)* · **10.05** *(DFly2)* | **10.75** *(MTP)* · **5.72** *(DFly2)* | **12.00** *(DFly2)* | **68.7** plain | `bench/receipts/wave6-blanks-drafters-cm1__READ-wave6.txt` |
| **GLM-5.3-Flash 460B** (`GSQ-RCO 3.0-bit`, 109.4 GB NVMe) | Auto NVMe Pool + `DFly2 IQ3_S` (`p0.55`, 0-KV) | **3.29** warm *(3.16 mean)* | **8.59** warm *(98.9% acc)* | **3.25** warm *(77.6% acc)* | **9.51** warm | **45.9** warm | `bench/receipts/wave3b-glm-nvme-ram__READ-wave3b-glm.txt` |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB VRAM + 59.0 GiB Lazy Engram) | Native Vulkan `hy_v4_next_dfly` `Q8_0` (0-KV) | **12.31** warm *(74% acc, +40%)* | **11.29** warm | **11.60** warm | **22.24** peak *(2.55× Plain)* | **114.5** plain / **112.6** drafted | `bench/receipts/wave8-hy4-dfly2__READ-hy4-dfly2.txt` |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` (chat/code) / `Q4_0` (ceil/pp) | **23.81** | **27.68** | **23.43** | **35.37** peak | **253.5** plain *(257.9 peak)* | `bench/receipts/wave6b-cm1-warm__READ-cm1-warm.txt` |
| **Qwen3.8-Flash-Next Looped T=2** (64 eff. layers) | `--loop-adapter` (`F16` 134 MiB / `Q8_0` 75 MiB) + `DFlash2` | **16.92** warm | **21.40** | **16.04** | **26.82** peak | **173.3** peak | `bench/receipts/wave24-nt-ink-loop__READ-wave24.txt` |
| **Ornith-1.5-35B-A3B** (`Q4_K_M`) | `DFlash2 Q4_K_M n5` (`p0.55` + Bellman DP) | **41.87** *(42.34 peak)* | **44.05** *(44.4 peak)* | **37.62** | **61.38** *(61.65 peak)* | **739.4** plain *(749.0 peak)* | `bench/receipts/wave9-ubtree-dp__READ-wave9.txt` |
| **Inkling-2-Mini** (`Ora-2.6bpw`, 7.87 GB) | 5 Vulkan Fusions + `DFlash2 Q8_0 n5` (`p0.50 -ub 4096`) | **26.21** warm | **36.14** *(36.4 peak)* | **35.14** *(35.2 peak)* | **50.58** peak *(n7 p55)* | **337.0** peak | `bench/receipts/wave3-nvme-q27-ink__READ-wave3.txt` |
| **Qwen3.8-27B Dense** (`UD-Q4_K_XL`) | `DFlash2 Q4_K_M n15` (`p0.45/0.55`) | **9.48** *(1bit-MONSTER)* / **9.20** *(incoai)* | **14.01** *(73.0% acc)* | **10.44** | **20.30** peak *(4.40× Plain)* | **131.6** peak | `bench/receipts/wave6-blanks-drafters-cm1__READ-wave6.txt` |
| **Nemotron-3.5-Bolt-E4B** (`Q4_K_M`) | `DFlash BF16 n3` / Plain | **37.46** *(63.3% acc)* | **43.09** *(73.8% acc)* | **26.10** | **52.49** peak | **1,033.1** plain / **918.8** drafted | `bench/receipts/wave6-blanks-drafters-cm1__READ-wave6.txt` |

---

## Reproducing Locally
- **Windows:** `.\bench\BENCHMARK-REPRO.ps1`
- **Linux:** `bash ./bench/bench_repro.sh`
- **Canonical prompts:** `bench/prompts/` (`prompt-coding.txt`, `prompt-hq76.txt`, `prompt-long.txt`, `prompt-fixed.txt`, `prompt-2k.txt`)
