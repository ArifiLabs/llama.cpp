# Verified Release Fact Sheet (6ca84b2d40 (v1.3.0-b13203))
Generated: `2026-12-22T20:48:19Z` | Validator: `v2.1.0` | `0` violations, `0` leaks.

## Headline Numbers (Safe to Quote Anywhere)
- **Coverage:** `17/17` model families ready | `76` active setups (`114` total incl. archived history) | `16` active Linux 780M curves | `83/83` Head-to-Head wins.
- **Qwen4-35B @ ~1M (944K) on Windows 890M:** `46.3` code / `149.3` edit / `578.5` prefill tok/s (`5/5 + 7747`).
- **Qwen4-35B @ ~1M (944K) on Linux 780M (48 GB SER7):** `74.2` edit / `26.1` long tok/s (`5/5 + 7747`, `0` GPU resets).
- **Giant MoEs on One Mini-PC iGPU:** `Hy4-220B` `13.8` tok/s @ 944K | `GLM-5.3 460B` `9.6` tok/s @ 944K | `Hydra-1-Flash 321B + GLM-5.3 DFlash2` `9.0` tok/s @ 128K in `<10 GiB` VRAM.

## Pick by Machine RAM (Plain English)
- **8-16 GB Laptop:** `nemotron-4b` - **66.2 -> 43.8 tok/s @ 128K · 91 edit · 4.4 GiB VRAM** (Fastest 16 GB laptop hybrid (or Ternary-Bonsai-2.5 27B in 6.2 GiB VRAM, LFM3 in 2.2 GiB).)
- **24-32 GB Daily Driver:** `qwen4-35b` - **58.4 -> 46.3 tok/s @ 944K · 149 edit · 22.5 GiB VRAM** (Best overall balance: KLD 0.0170, lossless DF11 PLE, verified ~1M context on consumer unified memory.)
- **48 GB Linux Mini-PC (780M):** `qwen4-35b` - **30.1 -> 14.2 tok/s @ 944K · 74 edit · 29.3 GiB VRAM** (Full ~1M context on a 12-CU Radeon 780M under Mesa RADV + APST=0 with 0 resets and RAM headroom to spare.)
- **64-96 GB Giant MoE (321B-763B):** `hydra-1-flash-321b` - **9.7 -> 9.0 tok/s @ 128K · 10 edit · 9.7 GiB VRAM** (321B Perplexity Hydra + GLM-5.3 DFlash2 via Auto NVMe MoE Pool (plus 460B GLM-5.3 & 220B Hy4 at ~1M, 763B DeepSeek at 128K).)

## One-Line Per-Model Summaries (Windows 890M)
- **Qwen4-35B-A3B** (`32 GB+`): D-Q3_K_S · DFlash2 (PHOTON-512 + DF11 PLE) · 58.4 -> 46.3 tok/s @ 944K · 188 -> 149 edit · KLD 0.0170 · 22.5 GiB
- **Flint-v1.1 NVFP4** (`32 GB+`): NVFP4 · Plain (PHOTON v2 + Suffix-Copy) · 39.8 -> 19.5 tok/s @ 221K · 38 -> 19 edit · KLD 0.3050 · 22.8 GiB
- **Ornith-1.5-35B** (`32 GB+`): Q4_K_M · DFlash2 (kv-tail 256 + PHOTON v2) · 55.6 -> 29.3 tok/s @ 256K · 196 -> 57 edit · KLD 0.0251 · 21.8 GiB
- **Inkling-2-Mini** (`24 GB+`): NVFP4 · DFlash2 (kv-tail 256 + PHOTON v2) · 34.4 -> 9.9 tok/s @ 472K · 28 -> 11 edit · KLD 0.0140 · 21.5 GiB
- **Qwen3.8-27B Dense** (`24 GB+`): IQ3_S · DFlash2 (kv-tail 256 + PHOTON v2) · 27.4 -> 13.8 tok/s @ 256K · 86 -> 22 edit · KLD 0.0555 · 16.6 GiB
- **DeepSeek-V4.1-Flash-1017** (`64 GB+`): IQ2_XXS · 0-KV DFly2 (Auto NVMe) · 8.4 -> 8.3 tok/s @ 128K · 14 edit · KLD 0.0000 · 14.3 GiB
- **GLM-5.3-Flash** (`64 GB+`): IQ2_XXS · 0-KV DFly2 (Auto NVMe) · 8.6 -> 9.6 tok/s @ 944K · 8 edit · KLD 0.0318 · 22.7 GiB
- **Tencent Hy4-Flash** (`64 GB+`): IQ2_S · 0-KV DFly2 (Auto NVMe) · 14.3 -> 13.8 tok/s @ 944K · 13 edit · KLD 0.1618 · 61.8 GiB
- **Qwen3.8-Flash-Next** (`64 GB+`): IQ3_S · DFlash2 (kv-tail 256 + PHOTON v2) · 35.5 -> 28.2 tok/s @ 256K · 46 -> 43 edit · KLD 0.0445 · 53.9 GiB
- **Qwen3.5-4B** (`16 GB+`): Q5_K_M · MTP (kv-tail 256 + PHOTON v2) · 54.1 -> 21.4 tok/s @ 256K · 323 -> 55 edit · KLD 0.0081 · 5.8 GiB
- **Nemotron-3.5-Bolt-E4B** (`16 GB+`): Q4_K_M · DFlash (kv-tail 256 + PHOTON v2) · 66.2 -> 43.8 tok/s @ 128K · 284 -> 91 edit · KLD 0.1381 · 4.4 GiB
- **Nanbeige4.3-3B** (`16 GB+`): Q4_K_M · DFlash2 (PHOTON v2 + kv-tail 256) · 35.2 -> 16.1 tok/s @ 128K · 35 edit · KLD 0.0960 · 8.4 GiB
- **Ternary-Bonsai-2.5-27B** (`16 GB+`): PTQ1_0 · MTP (kv-tail 256 + PHOTON v2) · 17.2 -> 9.2 tok/s @ 256K · 67 -> 20 edit · KLD 0.0058 · 10.0 GiB
- **Qwen3.5-9B** (`16 GB+`): Q4_K_M · DFlash (PHOTON v2 + kv-tail 256) · 47.4 -> 24.2 tok/s @ 256K · 249 -> 54 edit · KLD 0.0405 · 9.0 GiB
- **LFM3-1.7B / Omni-2B** (`8 GB+`): HA-v0.1 · Plain (Suffix-Copy + Q8_0 KV) · 67.2 -> 33.9 tok/s @ 128K · 394 -> 33 edit · KLD 0.0028 · 2.2 GiB
- **Muse-Glimmer-1.5-30B** (`32 GB+`): UD-Q4_K_XL · DFlash2 (kv-tail 256 + PHOTON v2) · 12.4 -> 10.1 tok/s @ 234K · 25 -> 11 edit · KLD 0.0033 · 17.4 GiB
- **Perplexity Hydra-1-Flash** (`64 GB+`): IQ2_XXS · DFlash2 (Auto NVMe) · 9.7 -> 9.0 tok/s @ 128K · 11 -> 10 edit · KLD 0.0325 · 9.7 GiB
