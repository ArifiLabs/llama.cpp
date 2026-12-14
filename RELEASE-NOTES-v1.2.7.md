# ArifiLabs `llama.cpp` `v1.2.7-b13157`: 37.70 tok/s at ~1M Context, Standardized PPL/KLD Quality, Unified 7-Drafter AutoConf & 2.10x Shared Voice Kernels

Run **3B to 763B frontier models and up to 1,000,000 tokens of real context** on consumer **mini-PCs and laptops with built-in integrated graphics (iGPUs)** across Windows and Linux: **no discrete GPU, zero CUDA or ROCm lock-in, and zero manual environment variables**. Verified end-to-end on **AMD Radeon 890M** (Windows 11) and **AMD Radeon 780M** (Linux Mesa RADV `wave64`).

> **Interactive Explorer & Downloads:** Browse `2K -> 1M` curves, standardized WikiText-2 `PPL`/`KLD`/`Top-1%` quality receipts, **43** interactive capabilities, and copy-paste launch flags at https://arifilabs.com/llama-cpp/ and https://arifilabs.com/llama-cpp/benchmarks/. Verified GGUF weights & drafters: https://huggingface.co/ArifiLabs. Companion local voice engine: https://github.com/ArifiLabs/llama-voice.cpp (sharing the exact same `ggml-vulkan` kernel stack).

---

## 2-Command Quickstart & RAM Tiers (Zero Env Vars)

1. Extract the self-contained Windows x64 ZIP (built with **static BoringSSL**, zero missing DLLs) or Linux x64 tar.gz attached below.
2. Launch `llama-server` on your built-in iGPU:

```bash
# 32 GB+ Mini-PC / Laptop (Qwen4-35B Dondon + DFlash2: 87.5 tok/s 2K peak -> 32.0 tok/s at ~1M, KLD 0.0170)
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf -md dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 --lazy-mode on --kv-grow --kv-tail 256 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 1024 -c 131072
```

- **16 GB Laptops:** `Qwen3.5-4B Q5_K_M` (`4.49 GiB` @ 128K, `37.0 tok/s`, `KLD 0.0081`), `Nemotron-3.5-Bolt IQ4_NL` (`4.02 GiB` @ 128K, `1,259 tok/s` prefill, `25.4 tok/s`), `Inkling-2-Mini IQ3_S` (`13.1 GiB` @ 246K, `23.6 tok/s`), or `Qwen4 Dondon IQ2_XXS` (`8.95 GiB` @ 16K).
- **32 GB Mini-PCs / Laptops:** `Qwen4-35B Dondon D-Q3_K_S` (`22.9 GiB` @ 1M, `KLD 0.0170`), `Qwen4 UD-IQ3_S` (`37.70 tok/s` @ 1M / `579.4 tok/s` `PHOTON-512` prefill), `Ornith-1.5-35B Q4_K_M` (`256K` `24.3 tok/s`), or `Flint-v1.1 NVFP4` (`221K` `19.6 tok/s`, zero drafter).
- **64+ GB Mini-PCs / Workstations:** `Qwen3.8-Flash-Next 125B` (`128K` `26.5 tok/s`), `Hy4-Flash 220B` (`64K` `10.4 tok/s`), `GLM-5.3 460B` (`64K` `7.23 tok/s`), and `DeepSeek-V4.1 763B` (`64K` `7.70 tok/s`, `92.3%` acc).

---

## Headline Verified Wins (`v1.2.7` · `47/47` Star Sweeps `2K -> 944K`, `0` Regressions)

- **New ~1M-Context iGPU Record (`37.70 tok/s` Decode & `579.4 tok/s` Prefill at `944K` / `888,249` Real Tokens):**
  - **`Qwen4-35B-A3B` (`UD-IQ3_S` + `DFlash2`, Native QSA):** `2K` **`91.82 peak / 50.02 code / 653.6 prefill`** -> `64K` **`42.11 (+31.2%)`** -> `472K` **`36.94 (+6.4%)`** -> **`944K (~1M)` `37.70 tok/s` (`+12.0%` vs `v1.2.6`, `+91.9%` vs `v1.2.5`, `524.6 prefill`, `24.3 GiB` VRAM, `5/5 + 7747`)**.
  - **`Qwen4-35B-A3B` (`UD-IQ3_S` + `DFlash2`, `PHOTON-512`):** `2K` **`92.40 peak / 52.17 code`**, `32K to 944K` **`+7% to +14%` faster prefill** (`685.4 tok/s` at 64K, **`579.4 tok/s`** at 944K, all-time ~1M iGPU prefill record).
  - **`Qwen4-35B-A3B` (`Dondon D-Q3_K_S` + `DFlash2`):** Best measured quality (**`PPL 7.5267`, `KLD 0.0170`, `Top-1 94.88%`**) and `-1.4 GiB` lower VRAM (`22.9 GiB` at 944K): `2K` `87.45 peak` -> `128K` **`36.23 (+7.9%)`** -> `234K` **`39.09`** -> `944K` **`32.02 tok/s` (`524.6 prefill`, `5/5 + 7747`)**.
- **Everyday `2K` & Long-Context Gains Across All 12 Families (`5/5 + 7747` Recall):**
  - **`Inkling-2-Mini 26B` (`GSQ-RCO IQ3_S`):** `2K` **`51.46 peak / 40.38 code (+44.4%)`** -> `128K` **`30.04 (+19.4%)`** -> **`246K` `23.59 tok/s (+17.1%, +41.3% pp, 13.1 GiB)`**.
  - **`Ornith-1.5-35B` (`Q4_K_M`):** `2K` **`85.90 peak / 51.20 code / 867.1 pp`** -> `128K` **`33.62 (+23.9%)`** -> **`256K` `24.27 tok/s (+2.8%, +6.3% pp)`** (`KLD 0.0251`, `Top-1 93.58%`).
  - **`Flint-v1.1 39.8B` (`Native NVFP4` Plain):** `2K` **`40.14 peak / 39.75 code`** -> `64K` **`31.53 (+4.5%)`** -> `128K` **`25.22 (+5.1%)`** -> **`221K` `19.62 tok/s (+4.1%)`**.
  - **`Nemotron-3.5-Bolt-E4B` (`IQ4_NL`):** `2K` **`60.93 peak / 53.22 code / 1,259 pp`** -> `32K` **`37.70 (+15.0%)`** -> **`128K` `25.40 tok/s (+24.8%, 4.02 GiB)`**.
  - **`Qwen3.5-4B` (`Q5_K_M`):** `2K` **`50.63 peak / 41.48 code`** -> **`128K` `37.00 tok/s (+20.0%)`** (`KLD 0.0081`, `Top-1 95.22%`).
  - **`Qwen3.8-27B Dense` (`IQ3_S` `DSpine`):** `2K` `42.46 peak` -> **`128K` `14.84 tok/s (+18.1%)`** · **`Nanbeige4.3-3B`:** `2K` **`40.90 code (+9.2%)`**.
  - **Frontier Giants (`125B -> 763B`):** **`DeepSeek-V4.1 763B`** (`2K 13.15` -> **`64K 7.70 tok/s, +7.7%, 92.3% acc, -43% KV`**) · **`GLM-5.3 460B`** (`2K 13.21` -> `32K 8.38 / 8.19 (+16.2%)` -> **`64K 7.23 (+8.2%)`**, `-12.7 s` startup) · **`Hy4-Flash 220B`** (`2K 14.67` -> **`64K 10.35 (+23.4%)`**) · **`Qwen3.8-Flash-Next 125B`** (`2K 32.75 (+25.4%)` -> **`128K 26.47 (+4.1%)`**).
- **Shared Neural Voice Vulkan Breakthroughs on Linux Radeon 780M Mesa RADV `wave64` (`0` Env Vars, `0` Resets):**
  - **`11,068/11,068`** unfiltered Vulkan0 TBO + `432/432` Bonus P `MUL_MAT` TBO + `test-chat` PASS + **`40/40` native & `40/40` portable `llama-voice.cpp` ctests PASS**.
  - Live Jarvis `11K` **`439.56 pp / 32.43 tok/s (+11.5% TG)`**, `192/196 (98.0%)` HA record, and **sub-second live voice `wyoming_tts_ttfa = 982 ms`**.
  - **`Reverb-TTS Q8_0`:** **`2.10x`** kernel (`4,429 GFLOPS/s`), **`-12.30%` + `-1.66%`** stacked (**`14.87x RT`**, 100% verbatim ASR).
  - **`OmniVoice Q5_0`:** **`1.80x`** kernel (`4,926 to 5,366 GFLOPS/s`), Short **`-7.6% to -10.3%`**, Med **`-5.34%` (`5.28x RT`)**, Long **`-4.92%` (`5.83x RT`)**, **bit-exact (`corr=1.000000`)**.
  - **`Breeze-TTS-2 Dual-CFG (B=3, Q4_K)`:** **`47.80 ms/frame`** (`2.0x` `n=6` recovery, 0% separate K `SET_ROWS`).

---

## What's New in `v1.2.7` (31 Gated Commits Above `v1.2.6-b13122`)

1. **32-Weight DP4A `MMVQ`, 128-Bit Loads & Single-SG Width Tuning:** Upgrades 13 quantized mat-vec formats (`IQ2_XXS/XS/S`, `IQ3_XXS/S`, `NVFP4`, `MXFP4`, `Q4_0/Q4_1`, `Q5_0/Q5_1`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) with `K_PER_ITER=32`, 16-lane subrows, `packed128` loads, single-subgroup `csplit` (`-4% to -24%`), and fused `GATE_UP_SWIGLU` width caps (auto-guarded for Mesa RADV `wave64`).
2. **Unified MoE-Aware Online `AutoConf` Across All 7 Drafters:** Unifies `DFlash2`, `DSpark`, `DFly2`, `D-MTP`, `DFlash`, `DSpine`, and `LiliCorr` onto one online acceptance controller with `zero_streak>=3` backoff (`+25% to +63%` `DSpark`, `+12% to +29%` `Hy4 DFly2`, `-33.5%` boot on `GLM 3.0-bit`).
3. **Adaptive Zero-Copy Draft LM Head Vocab Cap & `4 GiB` Dense Mask Guard:** Caps draft `lm_head` to the hot 64K BPE prefix with automatic zero-copy CJK/extended-token expansion and guards dense `kq_mask` allocations cleanly.
4. **Fused Residual `ADD + RMS_NORM + MUL -> Q8_1_X4`:** Single-dispatch residual add, RMS norm, weight multiply, and `Q8_1_X4` quantization across LLMs and neural TTS (`-23% to -36%` norm+add time on `OmniVoice Q5_0`, bit-exact).
5. **PHOTON v2 Retrieval-Head Max+Mean Scoring, Bias-Banded Union, Vectorized KV-Tail & `2.98 TFLOPS` Indexer:** Lifts retrieval-head recall (`0/5 -> 5/5` at `6%` open), accelerates `kv_tail_attn` + `kv_tail_filter_idx` + LDS `mask_patch`, adds `BT_DEC=16` `FLAT_TH` `LIGHTNING_INDEXER` (guarded `>= 9` tokens on RADV `wave64`), and propagates PHOTON config cleanly into `D-MTP` `ctx_mtp`.
6. **Shared Neural Voice Vulkan Hot-Shape Fusions:** Wave-quantization & trailing N-tile padding step-down for quantized `MUL_MAT` (`2.10x` Reverb / `1.80x` OmniVoice), small-M long-K `MMVQ` (capped `<= 4` cols for `2.0x` Breeze `n=6` recovery), 3D `ROPE/RMS_NORM_MUL_ROPE + RESHAPE + SET_ROWS` fusion (`-360` dispatches/frame), tiny-KV scalar FA routing (`1.50x to 2.19x`), and `GDN` prologue hoisting.
7. **First-to-Vulkan `Sophon-Realtime-v2-29B`, GDN Prefix Checkpoints, `--moe-k` Norm Rescue, `2.83x` KV-Zero & `-12.7 s` Giant-MoE Startup:** Adds `--moe-k N` with routing norm correction (`-2.14` PPL rescue at `k=4`), removes redundant `-md` double warm-fill (`-12.7 s`, `-67.5 GB` NVMe reads on `GLM-5.3`), batches `vkCmdFillBuffer` (`2.83x` faster KV-zero), fixes redundant 1-token `<think>` prefill split (`+9.8% to +20%` Qwen4 PP), and accounts `LIGHTNING_INDEXER`/`TOP_K` submit work cleanly.

---

## Also Included Since `v1.2.5-b13109` (`v1.2.6` + `v1.2.6.1` Cumulative Rollup)

Upgrading from `v1.2.5-b13109` or earlier brings every `v1.2.6` and `v1.2.6.1` milestone in one drop:
- **`v1.2.6.1` Community & Packaging Fixes (`cfb842119e`, `783a97a8ed`):** Bundled in-file NextN MTP per-layer array tail replication (fixes `Dondon Qwen4` `compress_ratios` / `recurrent_layers` load error reported by `@lightning0sun`) + self-contained Windows release ZIP built with static BoringSSL (`-DLLAMA_BUILD_BORINGSSL=ON`) and clean-PATH CI smoke test (eliminates missing `libssl-3-x64.dll` `0xC0000135`).
- **`v1.2.6` 1M-Context & Giant-MoE Foundation:** QSA-2048 union-sparse prefill (`HT=6144` + exact parallel rank merge), `HSK>=512` `FA_COOPMAT1` (`+121%` Nemotron 32K, `-2.00 GiB` VRAM), universal draft compute VRAM reclaim (`-0.86 to -2.82 GiB`, `-995 MiB` live RAM on SER7), shared mixed-quant MoE-pool scratch aliasing (`+5.19 GiB` GLM / `+6.03 GiB` DeepSeek-763B) + default `0`-VRAM CPU lookahead (`-55.6%` NVMe wait), `103 GiB` lazy Engram standby trim (`512 MiB` budget, unlocking `763B` at `64K` with flat OS RAM), and fused `RMS_NORM_MUL -> Q8_1_X4` dead-F32 elision.

---

## What We Tested and Rejected (Quality & Cross-Driver Honesty)

- **Unbounded `n=6` wide-WG `MMVQ` on 12-CU Radeon 780M:** Caught a `2.01x` regression on `Breeze-TTS-2 Dual-CFG` (`84.0 -> 168.8 us`). Capped to `<= 4` columns, recovering `2.0x` (`47.80 ms/frame`).
- **Dense `IQ2_XS` DP4A `MMVQ` on Linux RADV `wave64`:** Caught a `+37.8%` slowdown at `n=5`. Held dense `IQ2_XS` off default on RADV and enabled MoE-only (`1.12x to 1.40x`).
- **Unconditional `FLAT_TH` indexer at `n <= 8` on RADV `wave64`:** Caught `+1.5% to +8.9%` overhead at small verify widths. Gated strictly to `n >= 9` on RADV.
- **Mean-only PHOTON v2 scoring at `6%` open:** Dropped needle recall to `0/5`. Replaced with hybrid max-head + mean-head retrieval scoring (`5/5 + 7747` restored).
- **Static `64K` draft vocabulary truncation:** Broke CJK/extended-token acceptance. Replaced with adaptive zero-copy auto-expansion on the first extended token.
- **Partial `2K`-only Star picks:** Automated Star guard rejects unverified partial sweeps; all 14 Stars below passed full-spectrum `2K -> 1M` sweeps plus WikiText-2 `PPL`/`KLD`/`Top-1%`.

---

## Full Verified 12-Family `v1.2.7` Star Scoreboard (`llama-server`, `0` Env Vars, `5/5 + 7747` Recall)

| Model Family & Star Quant | Mode / Drafter | `2K` Code (`tok/s`) | `2K` Peak (`tok/s`) | `2K` Prefill (`tok/s`) | Quality (`PPL` / `KLD` / `Top-1%`) | High-Context `32K -> 944K (~1M)` |
|---|---|---:|---:|---:|---|---|
| **Qwen4-35B-A3B (`UD-IQ3_S` Native)** | `DFlash2` + `--kv-tail 256` | **50.02** | **91.82** | **653.56** | `7.56` / `0.0190` / `93.80%` | `64K 42.11` · `472K 36.94` · **`944K 37.70 (+12.0%, 524.6 pp)`** |
| **Qwen4-35B-A3B (`UD-IQ3_S` PHOTON-512)** | `DFlash2` + `PHOTON-512` | **52.17** | **92.40** | **626.77** | `7.56` / `0.0190` / `93.80%` | `64K 685.4 pp` · `234K 669.8 pp` · **`944K 579.4 pp (1M PP record)`** |
| **Qwen4-35B-A3B (`Dondon D-Q3_K_S`)** | `DFlash2` + `--kv-tail 256` | **47.24** | **87.45** | **652.76** | **`7.53` / `0.0170` / `94.88%`** | `128K 36.23 (+7.9%)` · `234K 39.09` · `944K 32.02 (22.9 GiB)` |
| **DeepSeek-V4.1-763B (`IQ2_XXS` NVMe)** | Auto Pool + `DSpark` | **8.41** | **13.15** | **44.14** | `5/5+7747` *(763B)* | `32K 6.83` · **`64K 7.70 (+7.7%, 92.3% acc, -43% KV)`** |
| **GLM-5.3-460B (`Maya` / `3.0-bit` NVMe)** | `0-KV DFly2` / `DFlash2` | **8.86** / **8.01** | **13.21** / **12.92** | **94.46** | `5/5+7747` *(460B)* | `32K 8.38 / 8.19 (+16.2%)` · **`64K 7.23 (+8.2%)` / `3.0-bit 6.45`** |
| **Tencent Hy4-Flash 220B (`IQ2_S`)** | `O(1)` `0-KV DFly2` | **12.10** | **14.67** | **99.56** | `5/5+7747` *(220B)* | `32K 9.78` · **`64K 10.35 (+23.4%)`** |
| **Qwen3.8-Flash-Next 125B (`IQ3_S`)** | `DFlash2` | **32.75** | **36.53** | **262.80** | `2.23` / `0.0445` / `94.39%` | `64K 29.42` · **`128K 26.47 (+4.1%, 257.6 pp)`** |
| **Ornith-1.5-35B (`Q4_K_M`)** | `DFlash2` (`AutoConf`) | **51.20** | **85.90** | **867.07** | `8.91` / `0.0251` / `93.58%` | `64K 34.30` · **`128K 33.62 (+23.9%)`** · **`256K 24.27 (+2.8%)`** |
| **Flint-v1.1 39.8B (`Native NVFP4`)** | Plain + PHOTON v2 | **39.75** | **40.14** | **786.75** | `73.63` / `0.3050` / `85.20%` | `64K 31.53 (+4.5%)` · `128K 25.22 (+5.1%)` · **`221K 19.62 (+4.1%)`** |
| **Inkling-2-Mini 26B (`IQ3_S`)** | `DFlash2` + `--kv-tail 256` | **40.38** | **51.46** | **377.56** | `8.40` *(NVFP4 `0.0140` / `94.53%`)* | `32K 38.33` · **`128K 30.04 (+19.4%)`** · **`246K 23.59 (+17.1%, 13.1 GiB)`** |
| **Qwen3.8-27B Dense (`IQ3_S`)** | `DSpine` (`UD-Q3_K_XL` `DF2`) | **18.46** | **42.46** | **175.41** | `7.53` / `0.0555` / `89.75%` | `32K 19.41` · `64K 17.63` · **`128K 14.84 (+18.1%)`** |
| **Nemotron-3.5-Bolt-E4B (`IQ4_NL`)** | `DFlash` (`HSK>=512` `CM1`) | **53.22** | **60.93** | **1,258.99** | `179.28` / `0.0878` / `87.99%` | `32K 37.70 (+15.0%)` · `64K 28.96` · **`128K 25.40 (+24.8%, 4.02 GiB)`** |
| **Qwen3.5-4B (`Q5_K_M`)** | Built-in `MTP` + PHOTON v2 | **41.48** | **50.63** | **979.60** | `11.07` / **`0.0081` / `95.22%`** | `64K 31.52` · **`128K 37.00 (+20.0%, 4.49 GiB)`** |
| **Nanbeige4.3-3B (`Q4_K_M`)** | `DFlash2` + `--kv-tail 256` | **40.90** | **44.27** | **588.56** | `45.68` / `0.0960` / `88.68%` | `64K 17.67` · `128K 13.04` (`5/5 + 7747`) |

---

## Verification Gates & Research Credits
- **Windows 11 Radeon 890M (`AMDVLK`):** `3,835/3,835` Vulkan0 TBO PASS, `47/47` Star sweeps (`2K -> 944K`), `5/5` apples-to-apples regression isolations vs frozen `v1.2.6-b13122` (`+3.2% to +51.1%`, **`0` regressions**), `100%` `5/5 + 7747` needle recall, `27` standardized WikiText-2 `PPL`/`KLD`/`Top-1%` receipts.
- **Linux CachyOS Radeon 780M (`Mesa RADV wave64`):** Clean GCC 16.2.1 build, **`11,068/11,068`** unfiltered Vulkan0 TBO + `432/432` Bonus P `MUL_MAT` TBO + `test-chat` PASS, **`40/40` native + `40/40` portable `llama-voice.cpp` ctests PASS**, `check_jarvis_e2e.py` `11/11 PASS` (`982 ms` live voice TTFA), **`0` AMDGPU resets**.
- **Research & Upstream Credits:** Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT) · [FlashAttention-2 (2307.08691)](https://arxiv.org/abs/2307.08691) · [StreamingLLM Attention Sinks (2309.17453)](https://arxiv.org/abs/2309.17453) · [Native Sparse Attention (2502.11089)](https://arxiv.org/abs/2502.11089) · [Speculative Decoding (2211.17192)](https://arxiv.org/abs/2211.17192) · [DFlash (2602.06036)](https://arxiv.org/abs/2602.06036) · [Dynamic MoE Routing Norms (2612.13386)](https://arxiv.org/abs/2612.13386).
