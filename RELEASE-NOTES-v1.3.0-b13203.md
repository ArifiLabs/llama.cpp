# ArifiLabs `llama.cpp` `v1.3.0-b13203`: Triple-1M Crown (35B, 220B & 460B at ~1M Context), 15/15 Families 100% Ready & Dual-Rig `[arifi-advisor]`

Run **1.7B to 763B frontier models and up to ~1,000,000 tokens of real context** on consumer **mini-PCs and laptops with built-in integrated graphics (iGPUs)** across Windows and Linux: **no discrete GPU, zero CUDA or ROCm lock-in, and zero manual environment variables**. Verified end-to-end on **AMD Radeon 890M** (Windows 11) and **AMD Radeon 780M** (Linux Mesa RADV `wave64`) with **15/15 model families 100% release-ready**, `0` regressions, `0` recall failures, and `0` GPU resets.

> **Interactive Explorer & Downloads:** Browse `2K -> 1M` curves across **15 model families** (`110` unified series), standardized WikiText-2 `PPL`/`KLD`/`Top-1%` quality receipts, **58** interactive capabilities, and copy-paste launch recipes at https://arifilabs.com/llama-cpp/ and https://arifilabs.com/llama-cpp/benchmarks/. Verified GGUF weights & drafters: https://huggingface.co/ArifiLabs. Companion local voice engine: https://github.com/ArifiLabs/llama-voice.cpp (sharing the exact same `ggml-vulkan` kernel stack).

---

## 2-Command Quickstart & RAM Tiers (Zero Env Vars)

1. Extract the self-contained Windows x64 ZIP (built with **static BoringSSL**, zero missing DLLs) or Linux x64 tar.gz attached below.
2. Launch `llama-server` on your built-in iGPU (`[arifi-advisor]` automatically checks your storage bus, NVMe sleep states, power plan, and RAM channel layout read-only at startup):

```bash
# 32 GB+ Mini-PC / Laptop (Qwen4-35B Dondon + Lossless DF11 PLE + DFlash2: 61.2 code / 95.7 peak / 194.6 edit -> 32.5 tok/s at ~1M)
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf --ple-df11 Qwen4-35B-A3B-ple-bf16.df11 \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --lazy-mode on --kv-grow --kv-tail 256 -dev Vulkan0 -ngl 999 -ngld 999 -fa on \
  -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 1024 -c 131072
```

- **8-16 GB Laptops:** `LFM3-1.7B Q4_K_M` (`1.19 GiB` VRAM, `2,530 tok/s` prefill, `670.7 tok/s` code edit), `Qwen3.5-4B Q5_K_M` (`4.54 GiB` @ 128K, `55.4 code / 203.6 edit / 37.6 @ 128K`), `Nemotron-3.5-Bolt-E4B Q4_K_M` (`3.66 GiB`, `74.1 code / 112.0 peak / 287.9 edit`), `Qwen3.5-9B Q4_K_M` (`5.08 GiB` @ 2K / `6.13 GiB` @ 128K), or **`Ternary-Bonsai-2.5-27B PTQ1_0`** (a full **27B dense model in `6.16 GiB` VRAM**, `66.9 edit`, `14.5 tok/s` @ 128K!).
- **32 GB Mini-PCs / Laptops:** `Qwen4-35B Dondon D-Q3_K_S` (`15.78 GiB` @ 2K -> `23.0 GiB` @ ~1M, `61.2 code / 95.7 peak / 194.6 edit`, `D-MTP` `74.7 tok/s` @ 32K), `Ornith-1.5-35B Q4_K_M` (`115.5 peak / 177.3 edit / 24.2 @ 256K`), `Flint-v1.1 NVFP4` (`39.7 code / 28.8 @ 128K / 20.0 @ 221K`), `Inkling-2-Mini NVFP4` (`44.4 peak / 23.0 @ 246K`), or `Qwen3.8-27B Dense` (`44.0 peak / 88.9 edit / 14.4 @ 128K`).
- **64-96 GB Mini-PCs / Workstations:** `Qwen3.8-Flash-Next 125B` (`33.6 code / 30.3 @ 256K`, `252.0 pp`), **`Hy4-Flash 220B`** (`14.80 @ 256K` -> **`13.80 tok/s @ 944K ~1M`**), **`GLM-5.3 460B`** (`9.71 @ 256K` -> **`9.56 tok/s @ 944K ~1M` in `22.7 GiB` VRAM**), and **`DeepSeek-V4.1 763B`** (**`8.29 tok/s @ 128K`** in `430 MiB` lossless F16 MLA KV).

---

## World-First Triple-1M Crown on a Single Mini-PC iGPU (`5/5 + 7747` Recall, `0` Env Vars)

Three different frontier architectures spanning **35B to 460B parameters** now run real **~1,000,000-token (`944K`) contexts** end-to-end through `llama-server` on a single built-in AMD Radeon 890M iGPU with **100% exact `5/5 + 7747` needle recall** and zero crashes:

| Model (Parameters & Quant) | Drafter / Setup | Real Prompt Tokens | Decode (`tok/s`) | Prefill (`tok/s`) | KV Cache | Peak VRAM | Recall |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B (`D-Q3_K_S` + DF11 PLE)** | `DFlash2` + `--kv-tail 256` | `888K` (`944K`) | **32.47** *(28.36 PHOTON)* | **506.63** *(562.91 PHOTON)* | `5.42 GiB` | `23.00 GiB` | **5/5 + 7747** |
| **Tencent Hy4-Flash (`220B` `Maya-IQ2_S`)** | `0-KV DFly2` + `kpool` Cache | `863,581` (`944K`) | **13.80** *(-3.3% vs 2K)* | **85.85** *(-12.4% across 32x)* | `11.13 GiB` | `61.83 GiB` | **5/5 + 7747** |
| **GLM-5.3-Flash (`460B` `Maya-IQ2_XXS`)** | `0-KV DFly2` + WDDM 1M Guard | `836,844` (`944K`) | **9.56** *(90.0% draft acc)* | **63.25** | `9.32 GiB` | **22.74 GiB** | **5/5 + 7747** |

- **`Hy4-Flash-220B` Sparse MLA Curve (`32K -> 944K`):** `32K` **`18.32`** (`98.0 pp`) -> `64K` `14.36` -> `128K` `16.30` -> **`256K` `14.80` (`2.75x` vs `5.38`) / `93.98 pp` (`2.84x` vs `33.07`)** -> `512K` `14.00` (`90.7 pp`) -> **`944K` `13.80 tok/s` (`85.85 pp`)**.
- **`GLM-5.3-460B` Sparse MLA Curve (`32K -> 944K`):** `32K` **`11.44`** (`90.9 pp`) -> `64K` `10.22` -> `128K` `10.10` -> **`256K` `9.71` (`2.25x` vs `4.31`) / `74.87 pp` (`2.54x` vs `29.45`)** -> `512K` `9.36` (`71.8 pp`) -> **`944K` `9.56 tok/s` (`63.25 pp`, `22.74 GiB` VRAM)**.
- **Companion Giant-MoE Milestones:** **`DeepSeek-V4.1-763B`** hits **`128K` at `8.29 tok/s`** (`96.2%` acc, `430 MiB` lossless F16 MLA KV, `14.29 GiB` VRAM, `5/5 + 7747`); **`Qwen3.8-Flash-Next-125B`** hits **native `256K` at `30.31 tok/s` and `252.04 tok/s` prefill** (`53.89 GiB` VRAM, `5/5 + 7747`).

---

## What's New in `v1.3.0-b13203` (27 Gated Commits Above `v1.2.8-b13176`)

1. **`FA_COOPMAT1` 16-Head & Direct-Indexed `I32` Sparse MLA (`HSK=512/576` Wave32 LDS Fit):** Upgrades `220B-763B` sparse MLA layers from scalar `O(KV)` mask scans to 16-head WMMA Tensor Core dispatch (`bcedcf0669`, `8e461425f5`), fitting `HSK=576` inside `32 KiB` LDS via `Bc=32` + `subgroup_size=32`, deduplicating Hy4 padded tail indices, and adding quantized `K_DBUF`. Delivers **`2.75x` decode / `2.84x` prefill** on `Hy4-Flash-220B` @ 256K, **`2.25x` decode / `2.54x` prefill** on `GLM-5.3-460B` @ 256K, and **`+6.9%`** on `DeepSeek-V4.1-763B` with **`6,316/6,316` `FLASH_ATTN_EXT` TBO PASS** on both Windows AMDVLK and Linux Mesa RADV.
2. **Incremental F16 `kpool` Cache for `Hy4-Flash-220B` (~1M Context):** Caches pooled indexer keys incrementally (`~192 MiB` @ 256K, `~768 MiB` @ 1M) with exact geometry validation and selective speculative-rejection tail invalidation (`8e461425f5`), eliminating `O(S^2)` prefill and `~31 GB/step` decode re-pooling so `220B` sustains `85.85 tok/s` prefill and `13.80 tok/s` decode at `863,581` tokens.
3. **Windows WDDM UMA 1M Compute-Spill Guard & TDR In-Flight Fence Pacing:** Reserves upcoming `>1.5 GiB` long-context compute buffers inside `llama_moe_pool_fit()` (`5dba8add16`, `b09a2e54f7`, `277067c435`) so `GLM-5.3-460B` processes `836,844` tokens (`3h 42m`) continuously without WDDM host-RAM exhaustion, paired with automatic AMD iGPU in-flight fence pacing (`aee8a061a7`, `a27bd652d1`, `5fe37c1bd5`) for `0` TDR resets.
4. **Native 1.75-Bit `Ternary-Bonsai-2.5-27B` on Portable Vulkan (`PTQ1_0` / `PQ2_0` + `FWHT_SIGNED` + Hadamard-MTP):** Implements mod-256 ring-homomorphism SWAR `PTQ1_0` unpack (`+54.9%` prefill, `10.6 TFLOPS`), low-VGPR row-sequential DP4A `mmvq` (`CG=2/4`), non-adjacent `FWHT_SIGNED` prepass (`257/258` fused), and 3 Hadamard-MTP chain fixes (`10.5% -> 73-100%` acc) (`29687cede9`, `c0de25ba9b`). Runs a **27B dense model in `6.16 GiB` VRAM** (`66.9 edit`, `14.5 @ 128K`, `161/161 PTQ1_0` + `394/394 FWHT` TBO PASS on Windows & Linux).
5. **Exact 2-Stage Bit-Plane LM Head (`ARGMAX` + Autoregressive `MTP` `TOP_K`):** Prunes `>99%` of giant `248K`-vocab LM head rows via exact MSB bit-plane upper bounds before exact FP32 Stage-2 scoring (`6093889f44`, `9636de7767`, `6f02006612`). Delivers **`+22.1%` on `Ornith MTP`** (`40.3 -> 49.2 tok/s`), **`+8.6%` fresh text on SER7 780M**, and `33/33` exact Vulkan0 TBO parity.
6. **Runtime-Dispatched Low-GPR `PSHUFB` AVX2 & AVX-512 DF11 SIMD Microkernel:** Replaces scalar DF11 BF16 PLE decode with CPUID-dispatched branchless 16-wide 4-stream Huffman + vector unpacking (`6bb2489d3d`, `b087e0edaf`, `6093889f44`), lifting single-core decode from `3.13 -> 5.27 GB/s` (`0` bit error vs scalar oracle, safe in portable `x86-64-v3` builds) + `8x` fewer Windows `VirtualUnlock` stalls (`79a1ca5059`) + 2-shard `--ple-df11` support (`754bf07f65`).
7. **Decode-Only `SWIGLU_CLAMP` Gate+Up Fusion, Subgroup Row-Parallel `MMVQ` & `IQ4_NL` `sub16` `MUL_MAT_ID`:** Fuses clamped SwiGLU gate+up on decode/verify batches (`74c4cd6a3e`, `9f966ef319`), adds `16`-lane subgroup row-parallel MoE & zero-spill `n<=4` dense `sub32` kernels (`0848e94977`, `14f4c52267`, `+14%` on `Qwen3.8-27B`), and accelerates `IQ4_NL` `MUL_MAT_ID` by `-42%` (`9e40ac520e`).
8. **Cross-Platform Read-Only `[arifi-advisor]` (Windows & Linux):** Automatically diagnoses storage bus (`NVMe` vs `SATA`/`HDD`), Windows native `nvmedisk` vs legacy `stornvme`, Linux `btrfs`/`ZFS`/`overlayfs` backing devices via `/proc/self/mountinfo`, NVMe APST sleep latency (`default_ps_max_latency_us`), PCIe ASPM, CPU governor / Windows Power Plan, AMDGPU DPM, and single-channel / asymmetric Flex-mode RAM (`SMBIOS` + `/proc/meminfo` fallback) with actionable tips and **zero OS or registry mutations** (`277067c435`, `6ca84b2d40`).
9. **Opt-In `--moe-coprune` (LuckySpec Verification Pruning, Default OFF) & Speculative Hygiene:** Adds strictly opt-in `--moe-coprune off|safe|balanced|fast` (`9e89f3398b`, default `off` = `0.000` KLD lossless, `694/694 TOPK_MOE` PASS), adaptive ASCII-cliff + full verify-heavy draft vocab (`b087e0edaf`, `9e40ac520e`, `5fe37c1bd5`, `+25%` Qwen3.8-27B 128K), non-SoloSpec RS-slot reclaim (`-320 MiB` GLM), voice-tag `[mood:...]/[expr:...]` reasoning-auto exemption (`3fce48d48f`), and Hybrid QSA-PHOTON (`6f02006612`).

---

## Dual-Rig Linux Mesa RADV Verification (`SER7` Radeon 780M, `UNCONDITIONAL GO`)

Verified independently on **Beelink SER7 Pro** (Ryzen 7 7840HS / Radeon 780M 12 CUs, 48 GB DDR5 Flex-mode, CachyOS Linux 7.4, Mesa RADV 26.3.2 `wave64`, GCC 16.2.1, `0` env vars, `0` GCC 16 warnings in ArifiLabs files, `0` AMDGPU resets, `0.0 MiB` evicted VRAM):

- **Correctness (`100% PASS`):** `6,316/6,316 FLASH_ATTN_EXT` (`16`-head MLA WMMA + `I32` sparse `HSK=576` on RADV `wave64`), `161/161 PTQ1_0`, `75/75 PQ2_0`, `394/394 FWHT`, `694/694 TOPK_MOE`, `418/418 LIGHTNING_INDEXER`, `38/38 TOP_K_MASK`, `168/168 IQ2/IQ3/IQ4`, and `test-chat` PASS.
- **4/4 Linux `[arifi-advisor]` Detection PASS:** Detects `storage=NVMe (nvme (native))` through `btrfs /dev/nvme0n1p2`, flags `APST default_ps_max_latency_us=100000 us` with `GRUB_CMDLINE_LINUX_DEFAULT` tip, reads `power=performance`, and detects `43 GiB` non-power-of-two Flex-mode RAM even when `/sys/firmware/dmi/tables/DMI` is `0400 root:root`.
- **Headline SER7 780M Speedups (`v1.2.8` -> `v1.3.0`, `5/5 + 7747` Recall):**
  - **`Qwen3.5-9B` (`Q4_K_M` `MTP`):** `2K` code **`14.31 -> 17.67 (+23.5%)`**, chat **`9.55 -> 12.75 (+33.5%)`**, edit **`92.65 (+8.7%)`**, `128K` `14.19` (`5/5 + 7747`).
  - **`Qwen3.5-4B` (`Q5_K_M` `MTP`):** `2K` code **`21.78 -> 27.73 (+27.3%)`**, chat **`16.34 -> 20.23 (+23.8%)`**, edit **`136.15 (+7.7%)`**, `128K` `23.09` (`5/5 + 7747`).
  - **`Qwen4-35B-A3B` (`D-Q3_K_S` + DF11 PLE + `DFlash2`):** `2K` code **`+4.9%` (`40.71`)**, chat **`+12.0%` (`22.20`)**, **`32K` `+18.0%` (`22.62 -> 26.69`)**, plus NEW `64K` **`25.79`** and `128K` **`22.66`** (`5/5 + 7747`).
  - **`Ternary-Bonsai-2.5-27B` (`PTQ1_0` `MTP`, NEW):** `2K` `13.83 code / 41.73 edit`, **`32K` `15.72 tok/s`** (`100%` acc, `8.11 GiB` VRAM, `5/5 + 7747`).
  - **`Qwen3.8-27B` (`ISTA-IQ3_S` `DFlash2`):** `2K` code **`+8.9%` (`17.91`)**, NEW `32K` `9.43` / `64K` `7.77` (`5/5 + 7747`).
  - **`Nanbeige4.3-3B` (`Q4_K_M` `DFlash2`):** `2K` edit **`93.87 -> 119.48 (+27.3%)`**, `32K` `12.07` (`5/5 + 7747`).

---

## What We Tested and Adjusted (Quality & Regression Honesty)

- **Short-K `Q8_0` CoopMat1 Verify Dispatch (`af33cd8db2` -> `79a1ca5059`):** Cut `68x` Qwen4 `[8192,256]` projections `-27.8%` (`61.8 -> 44.6 us`), lifting Qwen4 code `+7.06%` while improving WikiText-2 PPL (`5.8520 -> 5.8508`). Cross-workload auditing later caught a minor `DFlash2` chat/long-context regression, so we switched it **default OFF** (`79a1ca5059`) while retaining the path opt-in.
- **`Q5_K` Bit-Plane LM Head Default (`14f4c52267`):** Dropped `Q5_K` from the automatic bit-plane default after sub-threshold speedup on small vocabs, keeping `Q8_0`/`Q6_K` self-calibrating automatic.
- **Unbounded Suffix-Cascade on `>=150B` NVMe MoEs (`aee8a061a7`):** Tightened giant-MoE suffix-cascade to `match=16, cap=6` to prevent cold-expert miss storms on NVMe-pooled `460B/763B` runs.
- **SER7 Minor Trade-Offs Logged Openly:** On 12-CU Radeon 780M, `Nanbeige4.3-3B` `2K` edit jumped `+27.3%` (`119.48`) while non-edit `2K` tasks shifted `-7.7% to -9.1%` (`+290 MiB` VRAM), and `Flint-v1.1` `32K` prefill shifted `-7.5%` (`436.8 -> 404.2`) while passing `128K` (`5/5 + 7747`).

---

## Full Verified 15-Family `v1.3.0` Scoreboard (`x1-win-890m`, `llama-server`, `0` Env Vars, `5/5 + 7747` Recall)

| Model Family & Quant | Mode / Drafter | `2K` Code (`tok/s`) | `2K` Peak / Edit (`tok/s`) | `2K` Prefill (`tok/s`) | VRAM (`2K -> Max`) | Verified Long-Context (`32K -> 944K ~1M`) |
|---|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B (`D-Q3_K_S` + DF11)** | `DFlash2` / `D-MTP` | **61.16** | **95.66** / **194.62** | **612.1** | `15.8 -> 23.0 GiB` | `32K 74.70 (D-MTP)` · `128K 47.80` · `472K 41.02` · **`944K 32.47 (562.9 pp PHOTON)`** |
| **Tencent Hy4-Flash 220B (`Maya-IQ2_S`)** | `0-KV DFly2` + `kpool` | **14.27** | `12.25` / `12.77` | **100.3** | `50.2 -> 61.8 GiB` | `32K 18.32` · **`256K 14.80 (2.75x)`** · `512K 14.00` · **`944K 13.80 (85.9 pp)`** |
| **GLM-5.3-Flash 460B (`Maya-IQ2_XXS`)** | `0-KV DFly2` + WDDM 1M | **8.52** | `12.80` / `7.69` | **90.0** | `11.8 -> 22.7 GiB` | `32K 11.44` · **`256K 9.71 (2.25x)`** · `512K 9.36` · **`944K 9.56 (63.3 pp)`** |
| **DeepSeek-V4.1 763B (`ISTA-IQ2_XXS`)** | `0-KV DFly2` + Auto Pool | **8.41** | `12.55` / `13.85` | **44.7** | `13.2 -> 14.3 GiB` | `32K 8.11` · `64K 8.09` · **`128K 8.29 (430 MiB F16 MLA KV, 96.2% acc)`** |
| **Qwen3.8-Flash-Next 125B (`ISTA-IQ3_S`)** | `DFlash2` | **33.59** | `37.55` / `44.77` | **261.4** | `52.2 -> 53.9 GiB` | `32K 30.36` · `64K 30.14` · `128K 25.69` · **`256K 30.31 (252.0 pp)`** |
| **Ternary-Bonsai-2.5-27B (`PTQ1_0`)** *(NEW)* | Built-in `MTP` + `FWHT` | **18.98** | `23.44` / **66.94** | **153.6** | **`6.16 -> 8.17 GiB`** | `32K 19.20` · `64K 16.64` · **`128K 14.47 (5/5 + 7747)`** |
| **Ornith-1.5-35B (`Q4_K_M`)** | `DFlash2` / `MTP` | **53.77** | **115.52** / **177.30** | **838.1** | `20.3 -> 21.9 GiB` | `32K 34.42` · `64K 33.82` · `128K 33.99` · **`256K 24.20`** *(MTP `+22.1%`)* |
| **Flint-v1.1 39.8B (`Native NVFP4`)** | Plain + PHOTON v2 | **39.74** | `39.53` / `37.70` | **782.4** | `21.0 -> 23.0 GiB` | `32K 34.14` · `64K 33.30` · `128K 28.77` · **`221K 19.97`** |
| **Inkling-2-Mini 26B (`NVFP4`)** | `DFlash2` + `LoopCD` | **31.18** | `44.35` / `27.85` | **368.6** | `17.1 -> 19.3 GiB` | `32K 31.46` · `64K 29.83` · `128K 27.97` · **`246K 22.99`** |
| **Qwen3.8-27B Dense (`ISTA-IQ3_S`)** | `DSpine` / `SoloSpec` | **20.23** | `44.04` / **88.87** | **180.5** | `12.7 -> 14.4 GiB` | `32K 19.37` · `64K 17.71` · **`128K 14.43`** *(SoloSpec 32K `19.33`)* |
| **Nemotron-3.5-Bolt-E4B (`Q4_K_M`/`IQ4_NL`)** | `DFlash` + 1M Suffix | **74.61** | **112.00** / **287.94** | **1,316.8** | `3.37 -> 4.31 GiB` | `32K 37.03` · `64K 27.31` · **`128K 25.28`** |
| **Qwen3.5-9B (`Q4_K_M`)** *(NEW)* | Plain / SER7 `MTP` | **15.31** | `15.54` / **215.62** | **626.6** | `5.08 -> 6.13 GiB` | `32K 10.90` · `64K 11.36` · **`128K 10.20`** *(SER7 MTP `128K 14.19`)* |
| **Qwen3.5-4B (`Q5_K_M`)** | Built-in `MTP` | **55.43** | `70.97` / **203.63** | **977.5** | `3.37 -> 4.54 GiB` | `32K 55.65` · `64K 50.04` · **`128K 37.56`** |
| **Nanbeige4.3-3B (`Q4_K_M`)** | `DFlash2` | **45.10** | `36.89` / `34.47` | **585.5** | `3.83 -> 8.43 GiB` | `32K 31.08` · `64K 21.73` · **`128K 16.06`** *(SER7 Edit `119.48`)* |
| **LFM3-1.7B (`Q4_K_M` / `HA-v0.1`)** *(NEW)* | Plain + 1M Suffix | **66.72** | `64.25` / **670.67** | **2,738.1** | **`1.14 -> 1.41 GiB`** | `HA-v0.1`: `32K 53.73` · **`64K 39.89 (5/5 + 7747)`** *(SER7 32K `29.09`)* |

---

## Verification & Checksums

- **GitHub Tag & Commit:** `v1.3.0-b13203` @ `6ca84b2d40` (fast-forward on `main`, `27` gated commits above `v1.2.8-b13176`).
- **Automated Quality Gates:** `audit-release --strict` **`15/15 READY`** (`recall_fail=0`, `prior_regr=0`, `open_crit=0`), **`9/9` isolated Tier-1 Commit Canary PASS** (`58/58` features covered, Context Swap `5/5 A + 5/5 B`, `0/5` leakage, `prod_leak=False`), **`6,316/6,316` `FLASH_ATTN_EXT` TBO PASS** on both Windows AMDVLK & Linux Mesa RADV, **`test-df11`** `0` bit error across `SCALAR`/`AVX2`/`AVX-512`, and **`test-chat`** PASS on both OSes.
- **Release Binaries Attached Below:**
  - `arifilabs-llama.cpp-v1.3.0-b13203-win-x64-vulkan.zip` (self-contained Windows x64 Vulkan, static BoringSSL, clean-PATH CI smoke-tested)
  - `arifilabs-llama.cpp-v1.3.0-b13203-linux-x64-vulkan.tar.gz` (portable Linux x64 Vulkan)
  - `SHA256SUMS.txt`

**Full Changelog:** https://github.com/ArifiLabs/llama.cpp/compare/v1.2.8-b13176...v1.3.0-b13203
