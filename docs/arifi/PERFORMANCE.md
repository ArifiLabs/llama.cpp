# ArifiLabs `llama.cpp` Verified Settled Performance (`v1.2.4`)

**Primary Windows Rig:** Minisforum AI X1 Pro-470 · **AMD Ryzen AI 9 HX 470** · **AMD Radeon 890M integrated GPU** · 96 GB DDR5-5600 UMA (72 GB VRAM carve) · Samsung 9100 PRO NVMe · **Without a discrete GPU**
**Primary Linux Rig:** Beelink SER7 Pro · **AMD Radeon 780M integrated GPU** · 48 GB DDR5 · CachyOS Linux · Mesa `26.3.1` RADV `wave64`
**Backend:** 100% Portable `ggml-vulkan` (`Vulkan0` — Windows AMDVLK & Linux Mesa RADV, zero CUDA/ROCm lock-in, **zero manual env vars**)
**Method:** **100% end-to-end `llama-server`** (no synthetic `llama-bench` cherry-picking), quiet settled hardware, `temperature=0`, `seed=42`, exact output verification (`TOKENS_EXACT`). Five workloads always separated — **never mixed**: Real Coding, Short Chat, Long Prose, Max Ceiling, and 2k Prefill (`2K prefill`).

---

## 1. Complete 11-Family Scoreboard: X1 `890M` Windows (`v1.2.4`, `eccb8e21b9`)

| Model & Quant | Best Mode / Drafter | Real Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`2K prefill`) | Verification / Dual-Rig Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash-1017 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe) | Auto NVMe + Hyperflare + 0-KV `DFly2-B6` / `DSpark` | **8.52** *(8.49 swp)* | **14.32** *(DSpark)* | **8.35** | **15.51** *(15.34 swp)* · **16.13** *(DSpark)* | **73.95** *(plain REC, +12.5%)* · **73.34** *(DFly2 REC)* | **`+12.5%` plain / `+7.9%` DFly2 2K prefill records**, `0` env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | `DFlash2 r0831` / `DSpine2 Q8_0` / 0-KV `DFly2` / `MTP` | **9.14** *(DF2)* · **9.13** *(DSpine2)* | **9.51** *(DSpine2 REC)* · **10.81** *(MTP)* | **8.42** *(DSpine2)* | **15.43** *(DF2)* · **13.66** *(DFly2)* | **77.3** *(76.1 plain / 72.2 DF2)* | New `DSpine2` short record (`9.51`), `4/4` exact |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB + 59 GiB Engram) | Native Vulkan `hy_v4_next_dfly` `Q8_0` (0-KV) | **13.57** | **9.81** | **10.85** *(REC)* | **21.26** | **115.0** | World-first Vulkan 0-KV `DFly2`, new long record |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` (`Looped T=2`: **`22.96` code**) | **31.48** *(DF2 REC)* | **27.68** | **23.43** | **35.37** *(34.67 swp)* | **264.1** | New `DFlash2` coding record (`31.48`) |
| **Qwen4-35B-A3B** (`UD-IQ3_S`, `--lazy-mode on`) | `DFlash2 Q8_0 n7` · `D-MTP Q8_0` · **PHOTON-512** · **NVMe Cache** | **44.59** *(DF2)* · **41.13** *(D-MTP)* | **25.63** *(plain)* | **48.40** *(DF2 REC, +10.2%)* · **42.62** *(D-MTP REC)* | **83.24** *(DF2)* · **72.87** *(D-MTP REC)* | **627.55** *(plain REC)* · **573.52** *(DF2 REC)* · **554.59** *(D-MTP REC)* | **`547.5 tok/s prefill @ 50K` (`3/3`)** · **`51.4 tok/s decode @ 128K`** · **`41.4 tok/s decode / 547 tok/s prefill @ 234K`** · **`481 tok/s prefill @ 472K`** · **`357 tok/s prefill @ 944K (~1M)`** |
| **Qwen4-35B-A3B** (`GSQ-RCO IQ3_XXS`, `--lazy-mode on`, `18.1 GiB`) | `DFlash2 Q8_0` / `D-MTP Q8_0` / **PHOTON-512 + K8V4** | **41.92** *(DF2)* · **35.76** *(D-MTP)* | **26.82** *(plain)* | **38.24** *(D-MTP)* | **80.00** *(DF2 REC, +4.8%)* · **71.13** *(D-MTP REC, +7.7%)* | **580.10** *(plain REC, +11.2%)* · **555.94** *(DF2 REC)* · **507.23** *(D-MTP REC, +24.3%)* | **SER7 780M: `387.2 tok/s prefill @ 32K PHOTON+K8V4`, `332.9 tok/s prefill @ 63.5K`, `192/196 (98.0%)` HA `assist-mini`** |
| **Looped-Qwen4-35B-A3B `v4` & `Loop4-HC v3.0`** (`T=3` / `72L`) | Native Vulkan + `DFlash2 Q8_0` · `--loop-think-only` | **32.30** *(REC)* | **20.20** *(LTO exact)* | **28.71** *(REC, +11.1%)* | **52.36** *(REC)* | **303.87** *(v4 REC)* · **308.5** *(v3 split)* | New all-time records on coding, long, ceiling & 2K prefill |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M`, 21.1 GiB) | Plain (`MUL_MAT_ID_PACKED` + `BM128` + `FA_MMQ` + `AMAX_SCALE`) | **39.81** *(NVFP4)* · **30.33** *(Q4 REC)* | **40.23** *(NVFP4)* · **30.52** *(Q4)* | **39.55** *(NVFP4)* · **30.27** *(Q4)* | **40.88** *(NVFP4)* · **30.55** *(Q4 REC)* | **721.05** *(NVFP4 REC)* · **810.01** *(Q4 REC)* | **`36K` `405.3 tok/s prefill / 26.0 tok/s decode` (`3/3`)** · **`221K` `111.6 tok/s prefill / 13.1 tok/s decode` (`5/5 + 7747`)** · **Hadamard `IQ4_NL` beats `F16` PPL** |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M` · `MTP3` (`42.30` code) · `IQ2_XXS` `44.5` plain | **49.08** | **41.16** | **38.30** | **109.84** *(108.64 swp)* | **812.70** *(Q4 REC, +4.6%)* · **838.78** *(IQ2 REC, +6.7%)* | **`32K` `504.8 tok/s prefill` (`3/3`, smashed 500+!)** · SER7 `58.41` ceil / `333.8` 2K prefill |
| **Inkling-2-Mini 26B** (`ISTA GSQ-RCO IQ3_S` / `Ora-2.6bpw` / `NVFP4`) | `IncoAI DFlash2 Q8_0` · **`REL_BIAS` Fusion** · `LoopCD` | **36.61** *(IQ3_S)* · **32.41** *(NVFP4 REC)* | **36.14** *(Ora)* · **23.20** *(Ora plain REC)* | **35.14** *(Ora)* | **51.31** *(Ora)* · **48.35** *(IQ3_S REC, +9.0%)* | **392.97** *(Ora REC)* · **385.90** *(IQ3_S REC)* · **352.02** *(NVFP4 REC)* | **`32K` `327.0 tok/s prefill` (`3/3`)** · **`246K` `139.8 tok/s prefill / 9.25 tok/s decode` (`5/5 + 7747`)** · `2.05×` faster `REL_BIAS` |
| **Qwen3.8-27B Dense** (`ISTA IQ3_S` / `UD-Q4_K_XL` / `Huihui IQ3_S`) | Native Vulkan `DSpine-b16` / `DFlash2` / `Looped T=2` | **22.49** *(IQ3_S)* · **21.24** *(Q4)* | **16.94** | **19.18** | **44.02** *(IQ3_S REC, +8.9%)* · **41.97** *(Huihui REC)* · **33.89** *(Q4 REC, +7.7%)* | **170.0** *(154.1 plain REC, +5.2%)* | New all-time `DSpine-b16` records across all 3 quants |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0` / `MTP4` (`HSK=512 FA_COOPMAT1`) | **53.30** | **38.73** *(24.9 plain)* | **37.49** | **63.43** *(REC)* | **1,383.80** *(plain REC)* · **1,302.43** *(DF REC)* | SER7 780M `30.26` code / `27.23` short / `982.0` 2K prefill |
| **Qwen3.5-4B** (`Q5_K_M`) | Built-in `MTP n3` / Plain (`GDN_PROLOGUE` + `CM1` Prefetch) | **40.50** *(MTP3 REC)* | **23.37** *(plain)* | **32.96** | **48.69** | **863.12** *(plain REC, +14.7%!)* · **726.87** *(MTP3 REC)* | **`+14.7%` plain `2K prefill` record** + **`+12.2%` CPU GQA FA** |

---

## 2. Real-World Context Scaling (`32K` to `1M`, X1 `890M` & SER7 `780M`, Zero Env Vars)

*Non-repetitive WikiText-2 articles with 5 planted needles (`ALPHA-1` through `OMEGA-5` at 10% to 90% depth) + exact cross-needle `7747` verification key, measured end-to-end on `llama-server` (`v1.2.4`, `0` manual env vars).*

| Model & Rig | Context (`prompt_n`) | Preset / KV | Prefill (`tok/s`) | Decode (`tok/s`) | Recall & Math Gate | Key `v1.2.4` Win |
|---|---:|---|---:|---:|---|---|
| **`Qwen4-35B-A3B` (X1 890M)** | `234,034` (`256K`) | Native `top_k=2048` `K8V4` | **`469.98 tok/s`** | **`22.50 tok/s`** | **`5/5` + `7747`** | **`+33.0%` decode / `+4.7%` prefill** vs `v1.2.3` (`16.92 tok/s decode`) |
| **`Qwen4-35B-A3B` (X1 890M)** | `472,322` (`512K`) | Native `top_k=2048` `IQ4_NL/IQ2_NL` | **`480.72 tok/s`** | **`22.35 tok/s`** | **`5/5` + `7747`** | **`1.75x` decode (`+75.4%` vs `12.74`)** at `4x` wider native `top_k` |
| **`Qwen4-35B-A3B` (X1 890M)** | **`944,291` (`~1M`)** | Native `top_k=2048` `IQ4_NL/IQ2_NL` | **`395.75 tok/s`** | **`20.19 tok/s`** | `4/5` needles *(same midpoint boundary as `v1.2.3`)* | **`2.31x` decode (`+130.7%` vs `8.75`), `+10.8%` prefill (`-5m 07s`), `-2.02 GiB` compute VRAM** |
| **`Flint-v1.1 NVFP4` (X1 890M)** | `109,836` (`128K`) | `IQ4_NL/IQ2_NL` + `PHOTON v2` `0.15` | **`388.46 tok/s`** | **`19.29 tok/s`** | **`5/5` + `7747`** | **`2.04x` prefill (`-4m 54s`), `+30.9%` decode vs F16, `-78.1%` KV** |
| **`Flint-v1.1 NVFP4` (X1 890M)** | **`220,707` (`256K`)** | `IQ4_NL/IQ2_NL` + `PHOTON v2` `0.15` | **`249.21 tok/s`** | **`13.00 tok/s`** | **`5/5` + `7747`** | **`2.23x` prefill (`33.0 min -> 14.8 min`, `-18m 12s`!), `-78.1%` KV** |
| **`Ornith-1.5-35B` (X1 890M)** | `52,210` (`64K`) | `IQ4_NL/IQ2_NL` + `PHOTON v2` `0.15` | **`590.24 tok/s`** | **`24.58 tok/s`** | **`5/5` + `7747`** | **`1.56x` prefill (`+55.8%`), `+10.3%` decode vs F16, `-78.1%` KV** |
| **`Qwen3.5-4B` (X1 890M)** | `46,593` (`64K`) | `IQ4_NL/IQ2_NL` + `PHOTON v2` `0.15` | **`683.85 tok/s`** | **`18.81 tok/s`** | **`5/5` + `7747`** | **`+57%` prefill vs dense, `+27.1%` decode vs F16, `-78.1%` KV** |
| **`Flint-v1.1 NVFP4` (SER7 780M)** | `49,946` (`64K`) | `IQ4_NL/IQ2_NL` + `PHOTON v2` `0.15` | **`462.59 tok/s`** | **`19.02 tok/s`** | **`5/5` + `7747`** | **`+64.25%` prefill (`-69.4 s`) vs dense, `-78.12%` KV (`418.8 MiB`)** |
| **`Ornith-1.5 IQ2_XXS` (SER7 780M)** | `49,492` (`64K`) | `IQ4_NL/IQ2_NL` + `PHOTON v2` `0.15` | **`368.17 tok/s`** | **`17.16 tok/s`** | **`5/5` + `7747`** | **`+24.4%` prefill vs dense, `-78.12%` KV (`280.0 MiB`)** |

---

## 3. Universal Restart-Persistent Bit-Exact NVMe SSD Prefix Cache (`--cache-disk-dir`)

Works across **all model architectures** (ISWA, Hybrid GDN+QSA, MLA, Mamba, Speculative Drafts) and **all KV quant types**, surviving hard `SIGKILL` process restarts with atomic `.tmp → .akvc` writes, strict 64-bit model/KV/context fingerprint isolation, and zero RAM cache requirement (`--cache-ram 0`):

| Model & Context | Cold TTFT | After Hard Restart (Same Prompt) | After Hard Restart (Brand-New Question) | NVMe File & I/O Speed | Exactness & Recall |
|---|---:|---:|---:|---|---|
| **`Qwen4-35B-A3B` `128K`** (`117,344` tok, `PHOTON-512+K8V4`) | `202,284 ms` (`580.1 tok/s`) | **`1,315 ms` (`153.9×` TTFT!)** | **`2,172 ms` (`93.1×` TTFT!)** | `1.50 GiB` · scan `4.92 ms` · save `0.88–1.32 GB/s` · load `0.80 GB/s` | **`5/5` + `7747` exact** |
| **`Qwen4-35B-A3B` `32K`** (`30,561` tok, `Q8_0` KV) | `62,783 ms` (`486.8 tok/s`) | **`1,240 ms` (`50.6×` TTFT!)** | **`2,495 ms` (`25.2×` TTFT!)** | `660 MiB` (`3` GDN+QSA ckpts) · scan `2.83 ms` · save `1.20 GB/s` | **100% Bit-Exact SHA** (`0687fb17a376423c`) + cross-model isolation |
| **`Qwen4-35B-A3B` `32K` (SER7 780M Linux)** (`33,598` tok, `PHOTON-512+K8V4`) | `95,417 ms` (`352.1 tok/s`) | **`452 ms` (`211.1×` TTFT!)** | **`3,039 ms` (`31.4×` TTFT!)** | `610 MiB` (`3` ckpts) · scan `0.68 ms` · save `0.84-1.12 GB/s` · load **`2.12 GB/s`** | **100% Bit-Exact SHA** (`ae5841d01d80db6b`), `3/3` replay + `2/2` unseen needles |
| **`Flint-v1.1 NVFP4` `32K`** (`28,485` tok, ISWA `Q8_0` KV) | `68,916 ms` (`413.3 tok/s`) | **`2,442 ms` (`28.2×` TTFT!)** | **`3,515 ms` (`19.6×` TTFT!)** | `477 MiB` (`2` ISWA ckpts) · scan `2.66 ms` · save `1.23 GB/s` | **100% Bit-Exact vs in-proc** (`ec9ae76f2c3a7c89`), **`5/5` + `7747`** |

---

## 4. KV Cache Quantization Quality (WikiText-2 PPL, Vulkan0, Automatic Hadamard Rotation)

| Model (Vulkan0, `-fa on -c 512`) | `F16` KV | `Q8_0` KV | `F8_E4M3` KV | `K8V4` (`q8_0`/`q4_0`) | `K8VIQ4` (`q8_0`/`iq4_nl`) | `Q4_0` KV | Hadamard `IQ4_NL` KV |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B UD-IQ3_S`** (10 chunks) | `7.6755` | `7.7084` (`+0.43%`) | **`7.7066`** (`+0.41%`) | **`7.6824`** (`+0.09%`) | `7.6906` (`+0.20%`) | **`7.6866`** (`+0.14%`) | `7.7250` (`+0.64%`) |
| **`Flint-v1.1 NVFP4`** (8 chunks) | `78.3916` | `79.3339` | `80.9937` | — | — | `80.3931` | **`77.1193` (`-1.6%` vs F16, `-4.1%` vs Q4_0!)** |

*On Linux SER7 780M Mesa RADV `wave64`: `Qwen4` `F8_E4M3` PPL `8.2442` (`+0.20%` vs `F16` `8.2278`), `Inkling-2` `F8_E4M3` PPL `7.0223` (`-0.05%` vs `Q8_0` `7.0255`).*

---

## 5. Best Running Presets (Zero Manual Env Vars)

| Model Family | Context / Workload | Exact Recommended Flags | Why It Wins |
|---|---|---|---|
| **`Qwen4-35B-A3B`** | **Daily Coding / Chat (`<= 256K`)** | `--lazy-mode on -fa on -ctk q8_0 -ctv q4_0 --qsa-photon --qsa-photon-topk 512 -md <dflash2> --spec-type draft-dflash2 --spec-draft-n-max 7 --cache-disk-dir <dir>` | **`51.4 tok/s @ 128K`**, **`41.4 tok/s / 480 tok/s prefill @ 234K`**, **`153.9×` NVMe restart TTFT**, `5/5 + 7747` exact |
| **`Qwen4-35B-A3B`** | **Ultra-Long (`256K → 512K`)** | `--lazy-mode on -fa on -ctk q8_0 -ctv q4_0 --qsa-photon --qsa-photon-topk 512 -b 2048 -ub 1024 --cache-disk-dir <dir>` | **`547 tok/s prefill @ 234K`**, **`481 tok/s prefill @ 472K`**, `-62.5%` KV vs F16, **`5/5 + 7747` exact** (drop DFlash2 `>= 512K`) |
| **`Qwen4-35B-A3B`** | **Full `1M` Context** | `--lazy-mode on -fa on -c 1048576 -ctk q4_0 -ctv q4_0` *(add `--qsa-photon --qsa-photon-topk 512` for **`357 tok/s prefill`** max speed; omit topk clamp for native `5/5`)* | Fits `1M` in `~16 GB` KV (`+0.14%` PPL vs F16), zero OOM |
| **`Flint-v1.1 NVFP4`** | **All Contexts (`2K → 256K`)** | `-fa on -ctk iq4_nl -ctv iq4_nl` *(best PPL)* or `-ctk q4_0 -ctv q4_0` *(fastest)* `+ --cache-disk-dir <dir>` | **`721 2K prefill`**, `221K` `5/5 + 7747`, **`28.2×` NVMe restart TTFT**, Hadamard `IQ4_NL` beats `F16` PPL |
| **`Inkling-2-Mini`** | **All Contexts (`2K → 256K`)** | `-fa on -ctk q4_0 -ctv q4_0` *(+ DFlash2 `n=7` for `<=32K`)* | **`48.35` IQ3_S ceil**, **`393` Ora 2K prefill**, `246K` `5/5 + 7747` |
| **FP8-Calibrated GGUFs** | **Calibrated `k_scale`/`v_scale`** | `-fa on -ctk f8_e4m3 -ctv f8_e4m3` | Native Vulkan `F8_E4M3` (`1.0 B/elem`, zero block overhead, `107/107` TBO PASS) |

---

## 6. SER7 `780M` Linux Mesa RADV `wave64` Dual-Rig Verification (`v1.2.4`, `0` Env Vars, `0` Resets)

| Gate / Workload (`Linux Mesa 26.3.1 RADV wave64`) | Result | Measured Performance & Parity |
|---|---|---|
| **Stage 0 Gates (`v1.2.4`)** | **100% PASS** | `os-check` `13/13`, `5/5` unit suites, **`645/645`** TBO (`475` Vulkan0 + `170` CPU in `<4.6 s`) + `744/744` `IQ2_NL`/`LIGHTNING_INDEXER`/`TOP_K_MASK` TBO (`0` AMDGPU resets) |
| **`Flint-v1.1-NVFP4` Epilogue Scale Fold (A-B-B-A)** | **`+14.17%` 512-tok prefill** | `512-tok prefill`: `357.16 -> 407.78 tok/s` (`409.78` peak), `2K prefill`: **`+12.69%` (`351.57 -> 396.18 tok/s`)**, `16-tok prefill`: `+1.99%`, `64-tok decode`: parity (`26.65`), **`2/2` bit-exact SHA-256** |
| **`Flint-v1.1-NVFP4` `50K` PHOTON v2 (`49,946` tok)** | **`+64.25%` prefill** | **`462.59 tok/s` prefill (`107.97 s` TTFT)** vs `281.63` dense (`-69.4 s`), `19.02 tok/s` decode, **`5/5 + 7747` exact**, `418.8 MiB` KV (`-78.12%` vs F16) |
| **`Ornith-1.5-35B-IQ2_XXS` `50K` PHOTON v2 (`49,492` tok)** | **`+24.4%` prefill** | **`368.17 tok/s` prefill** / **`17.16 tok/s` decode**, **`5/5 + 7747` exact**, `280.0 MiB` KV (`-78.12%` vs F16) |
| **Async NVMe Prefix Cache (`32K` Qwen4, `--cache-ram 0`)** | **`214.6x` TTFT** | `92.061 s -> 0.429 s` (`441.3 MiB`, **`2.05 GB/s`** restore, **`1.98-2.78 GB/s`** async save, `0` `.tmp` on `SIGTERM`, bit-exact SHA `829fbd6ba160feb8`, `3/3` + `2/2` unseen needles) |
| **`Qwen4-35B` `32K` `IQ4_NL/IQ2_NL` KV + Cold Pre-Warm** | **`-46.38%` KV** | `388.1 -> 208.1 MiB` vs `K8V4`, `+2.87%` prefill (`358.6 tok/s`), `+2.33%` decode (`14.47 tok/s`), identical SHA `57f4b1462fc1a4fb`, cold Turn-1 parity (`14.81` vs `14.87` warm) |
| **Vulkan Pipeline Cache Hygiene** | **CLEAN** | `1.26 MiB` active RADV cache (under `64 MiB` cap), **`0` orphan `.tmp` files**, all 6 live services restored & healthy |

---

## 7. Verification & Reproducibility
- **Windows 890M Vulkan0 (`v1.2.4`):** `17/17` Stage 0 gates PASS (`os-check` `13/13`, `test-quantize-fns`, `test-alloc`, `test-backend-sched`, `test-jinja`, `test-chat`, `11/11` Vulkan0 + CPU TBO suites) · `4/4` bit-exact NVFP4 SHA-256 · `3.55 MiB` pipeline cache (`0` `.tmp`) · `0` resets.
- **Linux 780M Mesa RADV `wave64` + Zen 4 CPU (`v1.2.4`):** `13/13` `os-check`, `5/5` host unit suites, `645/645` + `744/744` Vulkan0/CPU TBO PASS · `2/2` bit-exact NVFP4 SHA-256 · `0` AMDGPU resets · `0` manual env vars.
- **Interactive Explorer (890M + 780M):** https://arifilabs.com/llama-cpp/benchmarks/
