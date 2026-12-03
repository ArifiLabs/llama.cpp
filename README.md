# ArifiLabs `llama.cpp` — Portable Vulkan & iGPU Release (`v1.0.0-b12898`)

[![ArifiLabs CI](https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg)](https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml)

**Run frontier 27B–763B LLMs on integrated GPUs with standard `ggml-vulkan` — zero discrete GPU, zero proprietary driver lock-in, Windows x64 & Linux x64.**

Built on upstream **`ggml-org/llama.cpp` `b12898` (`441d045986`)** and verified on an **AMD Radeon 890M integrated GPU** (Minisforum AI X1 Pro · Ryzen AI 9 HX 370 · 96 GB DDR5-5600 UMA · Gen4 NVMe).

---

## Highlights (`v1.0.0-b12898`)
- **763B MoE (`DeepSeek-V4.1-Flash-1017`, `231.7 GiB`) on an iGPU — zero manual env vars:** Automatic NVMe MoE expert pool (`arifi_auto_moe_pool`) + lazy on-demand disk Engram (`TENSOR_READ_LAZY`) + `DSpark Q8_0` → **`14.12 t/s` warm chat (`88.9%` acc)** and **`16.13 t/s` peak ceiling (`100%` acc)**, bit-identical to Plain.
- **First Windows AMD Vulkan run + world-first 0-KV `DFly2` for 220B `Tencent Hy4-Flash`:** `49.3 GiB` VRAM + `59.0 GiB` lazy NVMe Engram + native `hy_v4_next_dfly` reusing cached MLA KV layers `[25,29,33,37,41]` → **`12.31 t/s` warm C++20 coding (`+40%` vs Plain)** and **`22.24 t/s` peak ceiling (`2.55×`)**.
- **World-first native C++/Vulkan 0-KV `DFly2` for 460B `GLM-5.3-Flash`:** Reuses target MLA KV directly (0 extra draft KV, `O(1)` 1M-context indexer) + GPU-side top-1 softmax `p_min` gating → **`10.05 t/s` warm chat / `12.00` ceiling** on Maya `IQ2_XXS`, and **`8.59 t/s` warm chat (`2.90×` Oct) / `45.9` pp2k (`10.4×`)** on 109.4 GB 3.0-bit streamed from NVMe.
- **Tuned RDNA 3.5 / Portable `ggml-vulkan` Kernels:** Uniform `mul_mat_vecq` subgroup trip-count (`#33488`), AMD CoopMat1 `mul_mmq_cm1` (`#32528`), depth-2 ring-pipelined `IQ2_XXS`/`IQ2_S`, 4-row B-hoist `Q6_K`/`IQ3_XXS`, `BN=32` `MUL_MAT_ID` expert gather, `BF16` FP16-WMMA, 5-op `Inkling-2` Vulkan fusions, and Exact Expected-Length Bellman DP (`LLAMA_DFLASH2_DP=1`).
- **Native `--loop-adapter` + `LoopCD-Hidden`:** Zero-shot safetensors recurrent-depth adapter (`F16` 134 MiB / `Q8_0` 75 MiB) on Vulkan.
- **Windows + Linux First-Class:** Both platforms compiled & unit-tested automatically on every push via GitHub Actions (`.github/workflows/arifi-ci.yml`) and guarded by `scripts/os-check.py`.

---

## Verified Settled Benchmarks (AMD Radeon 890M iGPU · `ggml-vulkan` · `v1.0.0-b12898`)

> **Radical Transparency Rule:** Every number below was measured on a quiet, settled box with `temperature=0`, `seed=42`, and exact output verification (`TOKENS_EXACT`). We **never** mix prompts: **Real C++20 Coding**, **Short Chat**, **Long Prose**, **Max Ceiling** (`Count 1..300`, 100% acceptance upper bound), and **2k Prefill (`pp2k`)** are always reported separately. **Zero blanks across all 10 models (27B to 763B).**

| Model & Quant | Best Mode / Drafter | Real C++20 Coding | Short Chat | Long Prose | Max Ceiling | 2k Prefill (`pp2k`) | Headline vs Rival / Baseline |
|---|---|---:|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash-1017 763B** (`GSQ-RCO IQ2_XXS`, 231.7 GiB NVMe + Engram) | Auto NVMe Pool + `DSpark Q8_0` (`n4 p0.55`) | **7.59** plain / **7.57** drafted | **14.12** warm *(88.9% acc)* | **8.35** warm *(78.9% acc)* | **16.13** peak *(100% acc)* | **59.9** plain / **57.8** drafted | **763B on iGPU** · `+76%` over Plain · 0 env vars |
| **GLM-5.3-Flash 460B** (`Maya-S-v2 IQ2_XXS`, 85.4 GB NVMe) | Auto NVMe Pool + `MTP` / 0-KV `DFly2` (`p0.60`) | **9.03** *(MTP)* · **6.20** *(DFly2)* | **10.75** *(MTP)* · **10.05** *(DFly2)* | **10.75** *(MTP)* · **5.72** *(DFly2)* | **12.00** *(DFly2)* | **68.7** plain | **`+28.8%`** vs Maya HIP `8.35` · **`11.95×`** official pp2k |
| **GLM-5.3-Flash 460B** (`GSQ-RCO 3.0-bit`, 109.4 GB NVMe) | Auto NVMe Pool + `DFly2 IQ3_S` (`p0.55`, 0-KV) | **3.29** warm *(3.16 mean)* | **8.59** warm *(98.9% acc)* | **3.25** warm *(77.6% acc)* | **9.51** warm | **45.9** warm | **`2.90×`** vs prior `v0.1.3.2` (`2.96`) · **`10.4×`** pp2k (`4.4`) |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, 49.3 GiB VRAM + 59 GiB Engram) | Native Vulkan `hy_v4_next_dfly` `Q8_0` (0-KV) | **12.31** warm *(74% acc, +40%)* | **11.29** warm | **11.60** warm | **22.24** peak *(2.55×)* | **114.5** plain / **112.6** drafted | **Windows AMD Vulkan + 0-KV DFly2** (`+40%` code / `2.55×` ceil) |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` (chat/code) / `Q4_0` (ceil/pp) | **23.81** | **27.68** | **23.43** | **35.37** peak | **253.5** plain *(257.9 peak)* | **`+38.4%`** vs `v0.1.3.2` (`20.0`) · **`+13.1%`** pp2k vs Strata HIP (`224.2`) |
| **Qwen3.8-Flash-Next Looped T=2** (64 eff. layers) | `--loop-adapter` (`F16` / `Q8_0`) + `DFlash2` | **16.92** warm | **21.40** | **16.04** | **26.82** peak | **173.3** peak | Native Vulkan `--loop-adapter` + `LoopCD-Hidden` |
| **Ornith-1.5-35B-A3B** (`Q4_K_M`) | `DFlash2 Q4_K_M n5` (`p0.55` + Bellman DP) | **41.87** *(42.34 peak)* | **44.05** *(44.4 peak)* | **37.62** | **61.38** *(61.65 peak)* | **739.4** plain *(749 peak)* | **`+25.9%`** vs `v0.1.3.2` (`35.0`) · **`+2.5%`** pp2k w/ `#32528` |
| **Inkling-2-Mini** (`Ora-2.6bpw`, 7.87 GB) | 5 Vulkan Fusions + `DFlash2 Q8_0 n5` (`p0.50`) | **26.21** warm | **36.14** *(36.4 peak)* | **35.14** *(35.2 peak)* | **50.58** peak *(n7 p55)* | **337.0** peak | **`+34.4%`** chat · **`+104.8%`** long vs ungated |
| **Qwen3.8-27B Dense** (`UD-Q4_K_XL`) | `DFlash2 Q4_K_M n15` (`p0.45 / 0.55`) | **9.48** *(1bit-MONSTER)* / **9.20** *(incoai)* | **14.01** *(73.0% acc)* | **10.44** | **20.30** peak *(4.40×)* | **131.6** peak | Plain `4.69` = **`98.5%` DDR5 BW** · **`+15.8%`** vs `v0.1.3.2` (`12.1`) |
| **Nemotron-3.5-Bolt-E4B** (`Q4_K_M`) | `DFlash BF16 n3` / Plain | **37.46** *(63.3% acc)* | **43.09** *(73.8% acc)* | **26.10** | **52.49** peak | **1,033.1** plain / **918.8** drafted | **`+76%`** pp2k vs upstream `b12898` (`521.8`) |

---

## Copy-Paste Launch Recipes

### 1. DeepSeek-V4.1-Flash-1017 763B (`14.12 t/s` chat · `16.13` peak · 0 manual env vars)
```bash
# Auto NVMe MoE pool + lazy disk Engram engage automatically
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 4 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -c 8192
```

### 2. Tencent Hy4-Flash 220B (`12.31 t/s` coding · `22.24` peak · 0 extra draft KV)
```bash
llama-server -m Hy4-Flash-Maya-S-00001-of-00002.gguf \
  -md hy4-flash_dfly_Q8_0.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -c 8192
```

### 3. GLM-5.3-Flash 460B (`8.59 t/s` on 109 GB 3.0-bit NVMe · `12.00` ceiling on Maya)
```bash
llama-server -m GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf \
  -md GLM-5.3-Flash-DFly2-B6-IQ3_S.gguf \
  --spec-type draft-dfly2 --spec-draft-n-max 4 --spec-draft-n-min 1 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on --fit off -c 4096
```

### 4. Ornith-1.5-35B-A3B (`41.87` coding w/ Bellman DP · `44.05` chat · `61.38` ceiling)
```bash
LLAMA_DFLASH2_DP=1 llama-server -m Ornith-1.5-35B-Q4_K_M.gguf \
  -md Ornith-1.5-35B-A3B-DFlash2-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 5 --spec-draft-p-min 0.55 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -c 4096
```

### 5. Qwen3.8-Flash-Next 125B (`27.68` chat · `23.81` coding · `35.37` ceiling · `253.5` pp2k)
```bash
llama-server -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  -md Qwen3.8-Flash-Next-DFlash2-Q4_0-from-BF16.gguf \
  --spec-type draft-dflash --spec-draft-n-max 5 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 -c 4096
```
*Add `--loop-adapter ckpt_final.safetensors --loop-passes 2` (`GGML_ARIFI_LOOP_ADAPTER_F16=1` or `_Q8=1`) for Looped T=2, or `--loop-passes 3 --loop-cd-omega 0.3` for `LoopCD-Hidden`.*

### 6. Inkling-2-Mini (`36.14` chat · `35.14` long · `50.58` ceiling · `337` pp2k)
```bash
llama-server -m Inkling-2-Mini-Ora-2.6bpw.gguf \
  -md IncoAI-DFlash2-b12843-Q8_0.gguf \
  --spec-type draft-dflash --spec-draft-n-max 5 --spec-draft-p-min 0.50 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 -c 4096
```

### 7. Qwen3.8-27B Dense (`14.01` chat · `9.48` coding · `20.30` ceiling)
```bash
llama-server -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -md Qwen3.8-27B-DFlash2-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 --spec-draft-p-min 0.45 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -c 4096
```

---

## Building from Source (Windows & Linux)

### Windows x64 (Vulkan · Visual Studio / MSVC + Ninja)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j
```

### Linux x64 (Vulkan · Clang/GCC + Ninja + `libvulkan-dev` + `glslc`)
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j$(nproc)
```

---

## Documentation
- **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)** — Full map of every ArifiLabs engine innovation above upstream `b12898`
- **[Platforms & Portability](./docs/arifi/PLATFORMS.md)** — Windows + Linux Vulkan parity & OS boundary map
- **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)** — Clean upstream sync & regression gate procedure
- **[Engineering Decisions](./docs/arifi/DECISIONS.md)** — Why Vulkan > ROCm, linear DFlash2 > UBTree on 890M, Ora > ISTA on Inkling-2, etc.
- **[Native 0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16–32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)**

---

## License & Upstream Credit
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](./LICENSE)).
