# ArifiLabs `llama.cpp` Verified Settled Performance (`v1.2.7`)

**Primary Windows Rig:** Minisforum AI X1 Pro-470 · **AMD Ryzen AI 9 HX 470** · **AMD Radeon 890M integrated GPU** · 96 GB DDR5-5600 UMA (72 GB VRAM carve) · Samsung 9100 PRO NVMe · **Consumer mini-PC / laptop iGPU class (no discrete GPU)**
**Primary Linux Rig:** Beelink SER7 Pro · **AMD Ryzen 7 7840HS** · **AMD Radeon 780M integrated GPU** · 48 GB DDR5 · CachyOS Linux · Mesa RADV `wave64`
**Backend:** 100% Portable `ggml-vulkan` (`Vulkan0`: Windows AMDVLK & Linux Mesa RADV, zero CUDA or ROCm lock-in, **zero manual environment variables**)
**Method:** **100% end-to-end `llama-server`** (zero synthetic `llama-bench` cherry-picking), quiet settled hardware, `temperature=0`, `seed=42`, exact output verification (`TOKENS_EXACT` + Vulkan0 == Pure CPU parity + standardized WikiText-2 `PPL`/`KLD`/`Top-1%` + `5/5 + 7747` multi-needle recall). Five workloads are always separated and never mixed: Real Coding, Short Chat, Long Prose, Max Ceiling, and 2K Prefill.

---

## 0. `v1.2.7` Verified Full-Spectrum Highlights (`47/47` Star Sweeps Across All `12` Families `2K -> 944K`, `2885ffb94b`)

*Every cell below was measured end-to-end on `llama-server` (`v1.2.7`, `0` manual env vars, `0` regressions vs frozen `v1.2.6-b13122`, `0` GPU resets) and is browsable interactively with full curves, explicit quality metrics, and CLI recipes at https://arifilabs.com/llama-cpp/ and https://arifilabs.com/llama-cpp/benchmarks/.*

| Model Family | Flagship `v1.2.7` Setup (`0` env vars) | `2K` (`pp / code / peak`) | High-Context Decode (`32K -> 944K ~1M`) | Standardized Quality (`PPL` / `KLD` / `Top-1%`) & Recall |
|---|---|---:|---|---|
| **Qwen4-35B-A3B (Native QSA)** | `UD-IQ3_S` + `DFlash2` + `--kv-tail 256` | `653.6 / 50.02 / 91.82` | `32K` **`43.72`** · `64K` **`42.11 (+31.2%)`** · `472K` **`36.94 (+6.4%)`** · **`944K (~1M)` `37.70 tok/s (+12.0%, 524.6 pp)`** | `7.56` / `0.0190` / `93.80%` · `24.3 GiB` @ 1M · `5/5+7747` |
| **Qwen4-35B-A3B (`PHOTON-512`)** | `UD-IQ3_S` + `DFlash2` + `PHOTON-512` | `626.8 / 52.17 / 92.40` | `32K` `677.3 pp / 41.50` · `64K` **`685.4 pp`** · `234K` `669.8 pp / 34.95` · **`944K` `579.4 pp` (1M PP record)** | `7.56` / `0.0190` / `93.80%` · `24.3 GiB` @ 1M · `5/5+7747` |
| **Qwen4-35B-A3B (`Dondon`)** | `D-Q3_K_S` + `DFlash2` + `--kv-tail 256` | `652.8 / 47.24 / 87.45` | `64K` **`43.34`** · `128K` **`36.23 (+7.9%)`** · `234K` **`39.09`** · **`944K` `32.02` (`524.6 pp`, `-1.4 GiB` VRAM)** | **`7.53` / `0.0170` / `94.88%`** · `22.9 GiB` @ 1M · `5/5+7747` |
| **DeepSeek-V4.1-763B** | `GSQ-RCO IQ2_XXS` + Auto NVMe + `DSpark` (`103G` Engram trim) | `44.1 / 8.41 / 13.15` | `32K` `6.83` (`29.4 pp`) · **`64K` `7.70 tok/s (+7.7%, +3.5% pp, 92.3% acc, -43% KV)`** | `+6.03 GiB` pool · `5/5+7747` |
| **GLM-5.3-460B** | `Maya-S-v2` & `GSQ-RCO 3.0-bit` (`109.4 GB`) + `DF2` / `0-KV DFly2` | `94.5 / 8.86 / 13.21` | `Maya DFly2 32K` **`8.38 (+10.8%)`** · `Maya DF2 32K/64K` **`8.19 (+16.2%) / 7.23 (+8.2%)`** · `3.0-bit 64K` **`6.45 (+6.1%)`** | `+5.19 GiB` pool · `-12.7s` startup · `5/5+7747` |
| **Tencent Hy4-Flash 220B** | `Maya-S IQ2_S` + `O(1)` `0-KV DFly2` | `99.6 / 12.10 / 14.67` | `32K` `9.78` (`55.7 pp`) · **`64K` `10.35 tok/s (+23.4%)`** | `5/5+7747` |
| **Qwen3.8-Flash-Next 125B** | `GSQ-RCO IQ3_S` + `DFlash2` | `262.8 / 32.75 / 36.53` | `32K` `24.46` · `64K` **`29.42`** · **`128K` `26.47 tok/s (+4.1%, 257.6 pp)`** | `2.23` / `0.0445` / `94.39%` · `5/5+7747` |
| **Ornith-1.5-35B-A3B** | `Q4_K_M` + `DFlash2` (`AutoConf`) | `867.1 / 51.20 / 85.90` | `64K` **`34.30`** · **`128K` `33.62 (+23.9%)`** · **`256K` `24.27 tok/s (+2.8%, +6.3% pp)`** | `8.91` / `0.0251` / `93.58%` · `5/5+7747` |
| **Flint-v1.1 39.8B** | Native `NVFP4` Plain (Zero Drafter + PHOTON v2) | `786.8 / 39.75 / 40.14` | `32K` `32.83` · `64K` **`31.53 (+4.5%)`** · `128K` **`25.22 (+5.1%)`** · **`221K` `19.62 (+4.1%, +7.4% pp)`** | `73.63` / `0.3050` / `85.20%` · `5/5+7747` |
| **Inkling-2-Mini 26B** | `GSQ-RCO IQ3_S` + `DFlash2` (`NVFP4 + DSpark`) | `377.6 / 40.38 / 51.46` | `32K` **`38.33`** · `128K` **`30.04 (+19.4%, +30.8% pp)`** · **`246K` `23.59 (+17.1%, +41.3% pp)`** | `8.40` (NVFP4 `0.0140` / `94.53%`) · `13.1 GiB` · `5/5+7747` |
| **Qwen3.8-27B Dense** | `ISTA IQ3_S` + `DSpine` (`UD-Q3_K_XL` + `DF2`) | `175.4 / 18.46 / 42.46` | `32K` **`19.41`** · `64K` **`17.63`** · **`128K` `14.84 tok/s (+18.1%)`** (`UD-Q3_K_XL` `12.06`) | `7.53` / `0.0555` / `89.75%` (`XL` `0.0440` / `90.39%`) · `5/5+7747` |
| **Nemotron-3.5-Bolt-E4B** | `IQ4_NL` + `DFlash` (`HSK>=512` `FA_COOPMAT1`) | `1,259.0 / 53.22 / 60.93` | `32K` **`37.70 (+15.0%)`** · `64K` `28.96` · **`128K` `25.40 tok/s (+24.8%)`** | `179.28` / `0.0878` / `87.99%` · `4.02 GiB` @ 128K · `5/5+7747` |
| **Qwen3.5-4B** | `Q5_K_M` + `MTP` + PHOTON v2 | `979.6 / 41.48 / 50.63` | `64K` `31.52` (`708.1 pp`) · **`128K` `37.00 tok/s (+20.0%)`** | `11.07` / **`0.0081` / `95.22%`** · `4.49 GiB` · `5/5+7747` |
| **Nanbeige4.3-3B** | `Q4_K_M` + `DFlash2` + `--kv-tail 256` | `588.6 / 40.90 / 44.27` | `64K` `17.67` (`5.9 GiB`) · `128K` `13.04` (`8.4 GiB`) | `45.68` / `0.0960` / `88.68%` · `5/5+7747` |
| **SER7 Linux `780M` RADV** | Live Jarvis `Qwen4 Dondon` `-np 2` + `llama-voice.cpp v0.6.0` | `439.6 pp` @ 11K | **`11K` `32.43 tok/s (+11.5% TG)`** · **`192/196 (98.0%)` HA** · **Sub-second `982 ms` voice TTFA** · `Reverb 14.87x RT` · `OmniVoice 5.83x RT` · `Breeze 47.80 ms/f` | `11,068/11,068` TBO + `40/40` Voice ctests · `0` resets |

### Apples-to-Apples Regression Isolation vs Frozen `v1.2.6-b13122` (`0` Regressions)
Every tight delta flagged during the 47-cell `v1.2.7` Star sweep was isolated back-to-back against frozen `v1.2.6-b13122` on identical prompts, hardware state, and flags. **5/5 proved to be wins:**
- `Qwen3.5-4B` (`64K`): `32.32 -> 48.84 tok/s` (**`+51.1%`**, bit-exact)
- `Qwen3.8-27B IQ3_S + DSpine` (`2K`): `13.77 -> 18.08 tok/s` (**`+31.3%`**, bit-exact)
- `Nanbeige4.3-3B` (`64K`): `19.65 -> 20.96 tok/s` (**`+6.7%`**, `+2.3%` prefill)
- `Qwen4 Dondon D-Q3_K_S` (`32K`): `42.05 -> 44.58 tok/s` (**`+6.0%`**, bit-exact)
- `Qwen3.8-Flash-Next 125B` (`32K`): `26.53 -> 27.37 tok/s` (**`+3.2%`**, bit-exact)

---

## 1. SER7 `780M` Linux Mesa RADV `wave64` + `llama-voice.cpp` Verification (`v1.2.7`, `2885ffb94b`, `0` Env Vars, `0` Resets)

| Gate / Workload (`Linux Mesa RADV wave64`) | Result | Measured Performance & Parity |
|---|---|---|
| **Gate 1 Correctness & TBO** | **100% PASS** | Clean zero-patch GCC 16.2.1 Release build, `test-chat` PASS, **`11,068 / 11,068`** unfiltered Vulkan0 RADV TBO PASS + **`432 / 432`** Bonus P `MUL_MAT` TBO PASS, **`0` AMDGPU resets** |
| **Live Jarvis `11K` & `32K` Needles (`Dondon D-Q3_K_S`)** | **`+11.5%` TG** | `11K` prefill **`439.56 tok/s`**, warm decode **`29.08 -> 32.43 tok/s (+11.5%)`**, `32K` Native QSA **`+4.7%` prefill / `-155 MiB` RAM** (`5/5 + 7747`), `192/196 (98.0%)` HA assist-mini record |
| **Live `voice-unified.service` E2E (`llama-voice.cpp`)** | **Sub-Second TTFA** | **`40/40` native + `40/40` portable (`-march=x86-64-v3`) ctests PASS**, `check_jarvis_e2e.py` `11/11 PASS`, live `wyoming_tts_ttfa` broke sub-second at **`982 ms`** |
| **Reverb-TTS `Q8_0` (`138` frames, 4-pass ABBA)** | **`2.10x` Kernel / `14.87x RT`** | `MUL_MAT q8_0 m=1024 n=138 k=2048`: `274.1 -> 130.7 us` (**`2,111 -> 4,429 GFLOPS/s`, `2.10x`**); main steps **`-12.30%` + `-1.66%`** stacked (`STRICT 4/4 WIN`, 100% verbatim ASR, `sha=EQ`) |
| **OmniVoice `Q5_0` Short / Med / Long (4-pass ABBA)** | **`1.80x` Kernel / `5.83x RT`** | `m=1024 n=218/258/406`: `4,926 to 5,366 GFLOPS/s` (`1.53x to 1.80x` faster); Short **`-7.63% to -10.28%`** (`4.39x RT`), Med **`-5.34%`** (`5.28x RT`), Long **`-4.92%`** (`5.83x RT`), all **bit-exact (`corr=1.000000`, `sha=EQ`)** |
| **Breeze-TTS-2 Dual-CFG (`B=3, Q4_K`, 4-pass ABBA)** | **`47.80 ms/frame`** | Bonus M eliminated 100% of separate K `SET_ROWS` (`-360` dispatches/frame); Bonus P recovered `m=1024 n=6 k=8192` **`2.0x`** (`168.79 -> 87.63 us`, `596 -> 1,194 GFLOPS/s`), Depth Decoder **`47.80 ms/frame`** (`STRICT 4/4 WIN`) |

---

## 2. Historical `v1.2.6` & `v1.2.5` Reference Context (Progression Proof)

### `Qwen4-35B-A3B` ~1M (`944K` / `888K` Real Tokens) Decode Progression on Radeon 890M iGPU
- `v1.2.3`: `8.80 tok/s` decode / `357.2 tok/s` prefill (`5/5 + 7747`)
- `v1.2.4`: `20.19 tok/s` decode / `395.5 tok/s` prefill (`5/5 + 7747`)
- `v1.2.5`: `22.00 tok/s` (Dondon) / `19.65 tok/s` (UD-IQ3_S) / `499.7 tok/s` prefill (`5/5 + 7747`)
- `v1.2.6`: `33.65 tok/s` decode (UD-IQ3_S) / `572.5 tok/s` prefill (PHOTON-512) (`5/5 + 7747`)
- **`v1.2.7`: `37.70 tok/s` decode (`UD-IQ3_S` Native QSA, `+4.28x` vs `v1.2.3`) / `579.4 tok/s` prefill (`PHOTON-512`) / `32.02 tok/s` in `22.9 GiB` (`Dondon D-Q3_K_S`, `KLD 0.0170`, `Top-1 94.88%`), all `5/5 + 7747`**

### Honest `16K` Combined LLM + Voice RAM Budget (`-c 32768 --kv-grow -ot token_embd.weight=CPU`)

| Tier (`Qwen4-35B-A3B` + `DFlash2 Q8_0`) | Total GPU VRAM | 16K Prefill (`tok/s`) | 16K Sustained Code (`tok/s`) | Recall | Target Machine (+ `1.05 GiB` `llama-voice.cpp v0.6.0`) |
|---|---:|---:|---:|---|---|
| **Dondon `D-Q3_K_S` (`--kv-tail 256`)** | **`16.41 GiB`** | **`682.23`** | **`60.78`** | **`5/5 + 7747`** | 32 to 96 GB mini-PCs & laptops (SER7 48 GB live: `21.90 GiB` combined, `15.0 GiB` free) |
| **Dondon `Q2_K_S` (`--kv-tail 256`)** | **`12.67 GiB`** | **`661.32`** | **`64.97`** | **`5/5 + 7747`** | 24 to 32 GB laptops (`10+ GiB` OS headroom) |
| **Dondon `IQ2_XXS` (`--kv-tail 128`)** | **`8.95 GiB`** | **`691.46`** | **`72.45`** | **`5/5 + 7747`** | **16 GB consumer laptops (`~10.0 GiB` combined LLM + Voice)** |

---

## 3. Zero Quality Loss Proofs (`v1.2.7`, Vulkan0, `0` Env Vars)

- **Standardized WikiText-2 `PPL` / `KLD` / `Top-1%` Quality Gate:** All `27` Star and candidate setups across the 12-family fleet have explicit, top-level `ppl`, `kld`, and `top1_pct` fields published directly in Schema v2 (`Dondon D-Q3_K_S` `KLD 0.0170` / `94.88%` beats `UD-IQ3_S` `0.0190` / `93.80%` at `-1.4 GiB` VRAM; `Qwen3.5-4B Q5_K_M` `KLD 0.0081` / `95.22%`; `Inkling-2-Mini NVFP4` `KLD 0.0140` / `94.53%`; `Qwen3.8-Flash-Next` `KLD 0.0445` / `94.39%`).
- **NVFP4 Vulkan0 == Pure CPU Parity:** `test-backend-ops` `MUL_MAT nvfp4` **`51/51 PASS`**, `MUL_MAT_ID nvfp4` **`75/75 PASS`**. `Flint-v1.1 NVFP4` `/v1/chat/completions` matches pure CPU (`-dev none`) **100% token-for-token**.
- **`--kv-tail 256` Perplexity Recovery:** Recovers **30%** of quantized KV PPL gap on `Qwen3.5-4B` at `0.0 s` overhead and brings `Qwen4-35B` `iq4_nl/iq2_nl` within `0.0138` of F16 KV while cutting 6.5K NLL in half (`0.8337 -> 0.4652`).
- **Cold-Expert Sleep & Wake:** `11.5 to 13.4 GiB` released in `60 to 205 ms`; `1.68 s` Windows wake (`5.8x` vs reload) and `3.77 to 5.4 s` Linux wake, **100% bit-exact greedy SHA**, KV cache `100%` intact.

---

## 4. Interactive Explorer & Machine Receipts
- **Interactive Model Lab & Curves:** https://arifilabs.com/llama-cpp/
- **Filterable 280-Cell Benchmark Matrix & H2H Ledger:** https://arifilabs.com/llama-cpp/benchmarks/
