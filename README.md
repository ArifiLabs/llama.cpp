<p align="center">
  <img src="./docs/arifi/assets/v130-hero-card.png" alt="ArifiLabs llama.cpp v1.3.0-b13203: Triple-1M Crown (35B, 220B &amp; 460B at ~1M Context), 15/15 Families Ready, I32 Sparse MLA WMMA (2.75x/2.25x), 1.75-Bit 27B Dense in 6.16 GiB VRAM, and Dual-Rig [arifi-advisor]" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-f07d22" alt="License: MITNC-1.0" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan%20For%20All-0ea5e9" alt="Portable Vulkan For All" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
  <img src="https://img.shields.io/badge/Benchmarks-15%20Families%20%7C%2087%2F87%20Wins-22c55e" alt="15 Families | 87/87 Wins" />
  <img src="https://img.shields.io/badge/Policy-100%25%20End--to--End%20llama--server-f97316" alt="100% End-to-End llama-server" />
  <a href="https://arifilabs.com/llama-cpp/"><img src="https://img.shields.io/badge/Interactive%20Hub-arifilabs.com%2Fllama--cpp-ff7a00" alt="Interactive Model Lab" /></a>
  <a href="https://github.com/ArifiLabs/llama-voice.cpp"><img src="https://img.shields.io/badge/Companion-llama--voice.cpp%20v0.7.3-a855f7" alt="llama-voice.cpp v0.7.3" /></a>
  <a href="https://huggingface.co/ArifiLabs"><img src="https://img.shields.io/badge/Hugging%20Face-ArifiLabs-f59e0b" alt="Hugging Face ArifiLabs" /></a>
</p>

---

## Fast Local AI on Built-In Graphics (Mini-PCs & Laptops)

**ArifiLabs `llama.cpp` (`v1.3.0-b13203`)** is a portable Vulkan build of `llama.cpp` tuned for **consumer mini-PCs and laptops with built-in integrated graphics (iGPUs)** across Windows and Linux: **no discrete GPU, zero CUDA or ROCm lock-in, and zero manual environment variables**. Verified end-to-end on **AMD Radeon 890M** (Windows 11) and **AMD Radeon 780M** (Linux Mesa RADV `wave64`) across **15 release-ready model families (1.7B to 763B)** from `2K` prompts up to **`~1M` tokens**, with standardized WikiText-2 `PPL`/`KLD`/`Top-1%` quality checks and exact **`5/5 + 7747`** needle recall on every long-context test (`0` regressions, `0` GPU resets).

> **Interactive Model Lab & Downloads:** Explore `2K -> 1M` curves, WikiText-2 quality metrics, 58 capabilities, and copy-paste launch recipes at **[arifilabs.com/llama-cpp](https://arifilabs.com/llama-cpp/)** and **[arifilabs.com/llama-cpp/benchmarks](https://arifilabs.com/llama-cpp/benchmarks/)**. Grab verified GGUF weights and drafters on **[huggingface.co/ArifiLabs](https://huggingface.co/ArifiLabs)**, or pair with our companion local voice engine **[ArifiLabs/llama-voice.cpp v0.7.3](https://github.com/ArifiLabs/llama-voice.cpp)** (sharing the exact same `ggml-vulkan` kernel stack).

---

## Quickstart & RAM Tiers (Zero Env Vars)

1. Extract the self-contained Windows x64 ZIP (built with **static BoringSSL**, zero missing DLLs) or portable Linux x64 tar.gz from **[GitHub Releases (`v1.3.0-b13203`)](https://github.com/ArifiLabs/llama.cpp/releases/tag/v1.3.0-b13203)**.
2. Start `llama-server` on your built-in iGPU (`[arifi-advisor]` automatically checks storage bus, NVMe sleep states, power plan, and RAM layout read-only at startup):

```bash
# 32 GB+ Mini-PC / Laptop (Qwen4-35B Dondon + Lossless DF11 PLE + DFlash2: 61.2 code / 95.7 peak / 194.6 edit -> 32.5 tok/s at ~1M)
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf --ple-df11 Qwen4-35B-A3B-ple-bf16.df11 \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --lazy-mode on --kv-grow --kv-tail 256 -dev Vulkan0 -ngl 999 -ngld 999 -fa on \
  -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 1024 -c 131072
```

- **8 to 16 GB Laptops:** `LFM3-1.7B Q4_K_M` (`1.14 GiB`, `2,738 tok/s` prefill, `670.7` edit), `Qwen3.5-4B Q5_K_M` (`4.54 GiB` @ 128K, `55.4` code / `37.6` @ 128K), `Nemotron-3.5-Bolt-E4B Q4_K_M` (`3.37 GiB`, `74.6` code / `112.0` peak / `287.9` edit), `Qwen3.5-9B Q4_K_M` (`5.08 -> 6.13 GiB`), or **`Ternary-Bonsai-2.5-27B PTQ1_0`** (a full **27B dense model in `6.16 GiB` VRAM**, `66.9` edit, `14.5 tok/s` @ 128K).
- **32 GB Mini-PCs / Laptops:** `Qwen4-35B Dondon D-Q3_K_S` (`15.8 -> 23.0 GiB` @ ~1M, `61.2` code / `95.7` peak / `194.6` edit, `D-MTP` `74.7` @ 32K), `Ornith-1.5-35B Q4_K_M` (`115.5` peak / `177.3` edit / `24.2` @ 256K), `Flint-v1.1 NVFP4` (`39.7` code / `28.8` @ 128K / `20.0` @ 221K), `Inkling-2-Mini NVFP4` (`44.4` peak / `23.0` @ 246K), or `Qwen3.8-27B Dense` (`44.0` peak / `88.9` edit / `14.4` @ 128K).
- **64 to 96 GB Mini-PCs / Workstations:** `Qwen3.8-Flash-Next 125B` (`33.6` code / `30.3` @ 256K), **`Hy4-Flash 220B`** (`14.80` @ 256K -> **`13.80 tok/s` @ 944K ~1M**), **`GLM-5.3 460B`** (`9.71` @ 256K -> **`9.56 tok/s` @ 944K ~1M** in `22.7 GiB` VRAM), and **`DeepSeek-V4.1 763B`** (**`8.29 tok/s` @ 128K** in `430 MiB` lossless F16 MLA KV).

<p align="center">
  <img src="./docs/arifi/assets/v130-how-it-works.png" alt="How ArifiLabs llama.cpp v1.3.0 Works: Triple-1M Crown, I32 Sparse MLA WMMA, 1.75-Bit Ternary 27B + Bit-Plane LM Head, and Cross-Platform [arifi-advisor]" width="100%" />
</p>

<p align="center">
  <img src="./docs/arifi/assets/v130-dual-rig-scorecard.png" alt="ArifiLabs llama.cpp v1.3.0 Dual-Rig Scorecard: Windows 890M and Linux Mesa RADV 780M Parity" width="100%" />
</p>

---

## What's New in `v1.3.0-b13203`

- **Triple-1M Crown on One Built-In iGPU:** Three architectures spanning 35B to 460B run real ~1M (`944K`) contexts end-to-end through `llama-server` with exact `5/5 + 7747` recall: `Qwen4-35B` (`32.47 tok/s`, `562.9 pp` PHOTON), `Hy4-Flash 220B` (`13.80 tok/s`), and `GLM-5.3 460B` (`9.56 tok/s` in `22.74 GiB` VRAM).
- **Direct-Indexed `I32` Sparse MLA WMMA (`2.75x` / `2.25x`):** Zero-gather 16-head MLA cooperative-matrix attention lifts `Hy4-220B @ 256K` from `5.38 -> 14.80 tok/s`, `GLM-460B @ 256K` from `4.31 -> 9.71 tok/s`, and `DeepSeek-763B @ 128K` to `8.29 tok/s` in `430 MiB` lossless F16 MLA KV (`6,316/6,316 FLASH_ATTN_EXT` PASS).
- **1.75-Bit Dense 27B (`6.16 GiB`) & Lossless DF11 PLE (`0` Bit Error):** Native `PTQ1_0`/`PQ2_0` + `FWHT` kernels fit `Ternary-Bonsai-2.5-27B` into 16 GB laptops (`66.9` edit, `14.5 tok/s` @ 128K), alongside Exact Bit-Plane LM Head (`+22.1%` Ornith MTP), lossless DFloat11 BF16 PLE compression, and zero-draft-KV `SoloSpec`.
- **Cross-Platform Read-Only `[arifi-advisor]` & Linux Mesa RADV Go:** Auto-detects NVMe APST sleep latency, power governor, btrfs NVMe mountinfo, and Flex-mode RAM read-only at startup; Linux Radeon 780M Mesa RADV gained `+23.5% to +33.5%` on `Qwen3.5-4B/9B` and `+18.0%` on `Qwen4-35B @ 32K` (`0` GCC 16 warnings, `0` GPU resets).
- **Shared Voice Engine Kernels (`llama-voice.cpp v0.7.3`):** Fixed 3 Vulkan graph fusion gaps lifting `Kokoro-82M` to `22.8x RT` (`+69%`), `12 Hz BigVGAN` to `17.3x RT` (`+38%`), `Cohere Nano STT` to `64.5x RT` (`+15%`), and `Breeze-TTS-2` by `+15.4%`.

---

## Full Verified 15-Family `v1.3.0` Scoreboard (`llama-server`, `0` Env Vars, `5/5 + 7747` Recall)

> **End-to-End Methodology:** Every row below is measured end-to-end through `llama-server` (`temperature=0`, `seed=42`, `0` manual env vars) with standardized WikiText-2 `PPL`/`KLD`/`Top-1%` quality checks and exact `5/5 + 7747` needle recall on every long-context test across **AMD Radeon 890M** (Windows 11) and **AMD Radeon 780M** (Linux Mesa RADV `wave64`). Full interactive charts & Linux/Windows dual-rig breakdown: **[arifilabs.com/llama-cpp/benchmarks](https://arifilabs.com/llama-cpp/benchmarks/)**.

| Model Family & Quant | Mode / Drafter | `2K` Code (`tok/s`) | `2K` Peak / Edit (`tok/s`) | `2K` Prefill (`tok/s`) | VRAM (`2K -> Max`) | Verified Long-Context (`32K -> 944K ~1M`) |
|---|---|---:|---:|---:|---:|---|
| **Qwen4-35B-A3B (`D-Q3_K_S` + DF11)** | `DFlash2` / `D-MTP` | **61.16** | **95.66** / **194.62** | **612.1** | `15.8 -> 23.0 GiB` | `32K 74.70 (D-MTP)` · `128K 47.80` · `472K 41.02` · **`944K 32.47 (562.9 pp PHOTON)`** |
| **Tencent Hy4-Flash 220B (`Maya-IQ2_S`)** | `0-KV DFly2` + `kpool` | **14.27** | `12.25` / `12.77` | **100.3** | `50.2 -> 61.8 GiB` | `32K 18.32` · **`256K 14.80 (2.75x)`** · `512K 14.00` · **`944K 13.80 (85.9 pp)`** |
| **GLM-5.3-Flash 460B (`Maya-IQ2_XXS`)** | `0-KV DFly2` + WDDM 1M | **8.52** | `12.80` / `7.69` | **90.0** | `11.8 -> 22.7 GiB` | `32K 11.44` · **`256K 9.71 (2.25x)`** · `512K 9.36` · **`944K 9.56 (63.3 pp)`** |
| **DeepSeek-V4.1 763B (`ISTA-IQ2_XXS`)** | `0-KV DFly2` + Auto Pool | **8.41** | `12.55` / `13.85` | **44.7** | `13.2 -> 14.3 GiB` | `32K 8.11` · `64K 8.09` · **`128K 8.29 (430 MiB F16 MLA KV, 96.2% acc)`** |
| **Qwen3.8-Flash-Next 125B (`ISTA-IQ3_S`)** | `DFlash2` | **33.59** | `37.55` / `44.77` | **261.4** | `52.2 -> 53.9 GiB` | `32K 30.36` · `64K 30.14` · `128K 25.69` · **`256K 30.31 (252.0 pp)`** |
| **Ternary-Bonsai-2.5-27B (`PTQ1_0`)** | Built-in `MTP` + `FWHT` | **18.98** | `23.44` / **66.94** | **153.6** | **`6.16 -> 8.17 GiB`** | `32K 19.20` · `64K 16.64` · **`128K 14.47 (5/5 + 7747)`** |
| **Ornith-1.5-35B (`Q4_K_M`)** | `DFlash2` / `MTP` | **53.77** | **115.52** / **177.30** | **838.1** | `20.3 -> 21.9 GiB` | `32K 34.42` · `64K 33.82` · `128K 33.99` · **`256K 24.20`** *(MTP `+22.1%`)* |
| **Flint-v1.1 39.8B (`Native NVFP4`)** | Plain + PHOTON v2 | **39.74** | `39.53` / `37.70` | **782.4** | `21.0 -> 23.0 GiB` | `32K 34.14` · `64K 33.30` · `128K 28.77` · **`221K 19.97`** |
| **Inkling-2-Mini 26B (`NVFP4`)** | `DFlash2` + `LoopCD` | **31.18** | `44.35` / `27.85` | **368.6** | `17.1 -> 19.3 GiB` | `32K 31.46` · `64K 29.83` · `128K 27.97` · **`246K 22.99`** |
| **Qwen3.8-27B Dense (`ISTA-IQ3_S`)** | `DSpine` / `SoloSpec` | **20.23** | `44.04` / **88.87** | **180.5** | `12.7 -> 14.4 GiB` | `32K 19.37` · `64K 17.71` · **`128K 14.43`** *(SoloSpec 32K `19.33`)* |
| **Nemotron-3.5-Bolt-E4B (`Q4_K_M`/`IQ4_NL`)** | `DFlash` + 1M Suffix | **74.61** | **112.00** / **287.94** | **1,316.8** | `3.37 -> 4.31 GiB` | `32K 37.03` · `64K 27.31` · **`128K 25.28`** |
| **Qwen3.5-9B (`Q4_K_M`)** | Plain / Linux `MTP` | **15.31** | `15.54` / **215.62** | **626.6** | `5.08 -> 6.13 GiB` | `32K 10.90` · `64K 11.36` · **`128K 10.20`** *(Linux 780M MTP `128K 14.19`)* |
| **Qwen3.5-4B (`Q5_K_M`)** | Built-in `MTP` | **55.43** | `70.97` / **203.63** | **977.5** | `3.37 -> 4.54 GiB` | `32K 55.65` · `64K 50.04` · **`128K 37.56`** |
| **Nanbeige4.3-3B (`Q4_K_M`)** | `DFlash2` | **45.10** | `36.89` / `34.47` | **585.5** | `3.83 -> 8.43 GiB` | `32K 31.08` · `64K 21.73` · **`128K 16.06`** *(Linux 780M Edit `119.48`)* |
| **LFM3-1.7B (`Q4_K_M` / `HA-v0.1`)** | Plain + 1M Suffix | **66.72** | `64.25` / **670.67** | **2,738.1** | **`1.14 -> 1.41 GiB`** | `HA-v0.1`: `32K 53.73` · **`64K 39.89 (5/5 + 7747)`** |

---

## Building from Source (Windows & Linux)

### Windows x64 (Vulkan · MSVC/Clang + Ninja + Static BoringSSL)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DLLAMA_BUILD_BORINGSSL=ON
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j
```

### Linux x64 (Vulkan · GCC/Clang + Ninja + Vulkan SDK)
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j$(nproc)
```

---

## Engineering Docs, Research Credits & Links

- **[Full v1.3.0 Release Report](https://arifilabs.com/news/llamacpp-v1-3-0/)** · **[Verified Performance](./docs/arifi/PERFORMANCE.md)** · **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)** · **[Platforms & Portability](./docs/arifi/PLATFORMS.md)**
- **[Flint 1.1 NVFP4 Benchmark](./docs/arifi/FLINT-V11-BENCHMARK.md)** · **[0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16 to 32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)** · **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)** · **[Engineering Decisions](./docs/arifi/DECISIONS.md)**
- **Interactive Model Lab:** https://arifilabs.com/llama-cpp/ · **Weights & Drafters:** https://huggingface.co/ArifiLabs · **Companion Voice Engine (`v0.7.3`):** https://github.com/ArifiLabs/llama-voice.cpp
- **Research Credits:** [FlashAttention-2 (2307.08691)](https://arxiv.org/abs/2307.08691) · [StreamingLLM Attention Sinks (2309.17453)](https://arxiv.org/abs/2309.17453) · [Native Sparse Attention (2502.11089)](https://arxiv.org/abs/2502.11089) · [Speculative Decoding (2211.17192)](https://arxiv.org/abs/2211.17192) · [DFlash Block Diffusion Drafting (2602.06036)](https://arxiv.org/abs/2602.06036) · [Dynamic MoE Routing Norms (2612.13386)](https://arxiv.org/abs/2612.13386) · Built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (unmodified upstream base remains MIT; Arifi Labs work is under the MITNC-1.0 License, see [`LICENSE`](./LICENSE) and [`LICENSE-MITNC`](./LICENSE-MITNC)).

## License

**MITNC-1.0 License** (`SPDX: LicenseRef-MITNC-1.0`) applies to all Arifi Labs additions, modifications, Vulkan/CPU kernels, drafters, scripts, benchmarks, and documentation (see [`LICENSE`](./LICENSE) and [`LICENSE-MITNC`](./LICENSE-MITNC)). Unmodified upstream base code from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) remains under the upstream MIT License (preserved verbatim in [`LICENSE`](./LICENSE)).

> Arifi Labs work is licensed under the **MITNC-1.0 License** (`SPDX: LicenseRef-MITNC-1.0`). It is standard MIT for everyone else (free to use, modify, and ship commercially), with a single exclusion preventing Anthropic from scraping, training on, or using our work. Corporate or enterprise teams whose compliance scanners flag `LicenseRef-MITNC-1.0` are welcome to reach out to Arifi Labs (`angelo.arifi@arifilabs.com`) for written confirmation or permission.
