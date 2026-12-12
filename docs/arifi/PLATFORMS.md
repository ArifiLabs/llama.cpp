# ArifiLabs `llama.cpp`: Platforms & Portability (Windows + Linux)

> **Goal:** One codebase (`ArifiLabs/llama.cpp`), one release train, identical portable Vulkan kernels and speculative decoding on **Windows x64** and **Linux x64** with zero regressions on either OS, verified automatically on every commit in GitHub Actions CI.

---

## Target Platforms

| Platform | Reference Hardware | Vulkan Driver / Runtime | Status |
|---|---|---|---|
| **Windows 11 x64** | Minisforum AI X1 Pro-470 (Ryzen AI 9 HX 470, Radeon 890M iGPU, 96 GB DDR5-5600 UMA, Samsung 9100 PRO NVMe) | AMD Adrenalin Vulkan (`Vulkan0`, 32 KiB LDS) | **Primary (12/12 families settled GREEN `2K -> 1M`, `10,812/10,812` TBO PASS, `1.68 s` cold-expert wake, `0` resets)** |
| **Linux x64** | Beelink SER7 Pro (Radeon 780M iGPU, 48 GB DDR5, CachyOS / Arch / Ubuntu 24.04) | Mesa `26.3.2-1` RADV Vulkan `wave64` (`Vulkan0`, 64 KiB LDS) | **First-class CI + dual-rig validated (`4,477/4,477` TBO + `582/582` zero-patch GCC build, `191/196` HA, `llama-voice.cpp v0.6.0` live, `0` resets, `0` env vars)** |

---

## Portable Core (~98% of ArifiLabs Code)
Everything below is **100% OS-independent C++17 / GLSL Vulkan**:
- All custom GLSL compute shaders (`mul_mat_vec_*`, `mul_mmq_cm1`, `mul_mat_id_packed`, `flash_attn*`, `lightning_indexer_cm1.comp`, `topk_radix_select.comp`, `ssm_conv_hist.comp`, 5 **PHOTON-Hopfield** `wave16`/`32`/`64` shaders, `inkling2_*` incl. fused `REL_BIAS`, `soft_max_short`, `sum_rows_short`, `gated_delta_net` 9-op prologue fusion, `rms_norm_partials`, `amax_scale_f16`, `moe_weighted_sum`)
- Native Vulkan `F8_E4M3` FP8 KV cache (`SET_ROWS`, `CPY`, `FLASH_ATTN_EXT`, `LIGHTNING_INDEXER`) + `Q4_0` KV transpose dequant + `IQ4_NL` scalar MMQ + MIT AVX2/FMA/F16C GQA split-KV CPU FlashAttention
- Driver-aware automatic `!is_radv` dispatch guarding AMDVLK-specific CoopMat1/F32 tiles cleanly on Linux Mesa RADV `wave64` (zero env vars required)
- Native Vulkan `D-MTP` cascade, 0-KV `DFly2` (`dfly2-glm53.cpp`, `dfly2-hy4.cpp`), `DFlash2` + Bellman DP + `--spec-draft-feature-source`, `--temp-think`, `--spec-prompt-copy`, `--ablate-vector`
- Native `--loop-adapter` (`F32`/`BF16`/`F16`/`Q8_0`) + `--loop-think-only` + `--loop-prompt-split` + `LoopCD-Hidden`
- `Inkling-2-Mini` 5-op fusions + zero-copy `depth_mix` (`0× CONT`) + 1D banded FA + PQSink
- UMA device-local-first allocator, lazy Engram mapping (`--lazy-mode on`), lazy pipeline compile, KV-zero freed cells, `arifi-op-probe`

---

## OS-Specific Boundaries (Guarded by `scripts/os-check.py`)

Only **5 small boundaries** touch OS APIs directly, and every single one has a clean `#ifdef _WIN32` / POSIX split:

| Boundary | File(s) | Windows Implementation | Linux Implementation |
|---|---|---|---|
| **1. Direct NVMe I/O (MoE Pool)** | `src/llama-moe-disk.h`, `src/llama-moe-pool.cpp` | `CreateFileW` + `FILE_FLAG_OVERLAPPED` / `FILE_FLAG_NO_BUFFERING` async batch reads | POSIX `open` + `pread` (and optional `O_DIRECT` / `io_uring` path) |
| **2. Timer Resolution & EcoQoS** | `src/llama-arifi-power.cpp` | Win32 RAII `timeBeginPeriod(1)` + `SetProcessInformation(ProcessPowerThrottling)` | Clean no-op (Linux scheduler / `gamemoderun` / CPU governor handles latency) |
| **3. On-Disk `VkPipelineCache` Path** | `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | `%LOCALAPPDATA%\arifi-llama\vk-cache` (or `GGML_VK_PIPELINE_CACHE_DIR`) | `$XDG_CACHE_HOME/arifi-llama/vk-cache` or `$HOME/.cache/...` |
| **4. Host RAM / WDDM Headroom Query** | `src/llama-moe-pool.cpp` | `GlobalMemoryStatusEx` | `/proc/meminfo` (`MemAvailable`) |
| **5. Atomic NVMe Prefix Cache (`.akvc` v2) & Cold-Expert Sleep/Wake** | `tools/server/server-slot-sched.cpp`, `src/llama-model.cpp` | `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING)` atomic `.tmp -> .akvc`; `FILE_FLAG_NO_BUFFERING` + `HOST_CACHED` staging (`1.68 s` wake) | POSIX `rename()` atomic `.tmp -> .akvc`; default 2-thread native destroy + `pread` (`3.77 s` warm wake) |

**Portability Law:** `scripts/os-check.py` runs in CI on every push/PR and fails the build if any **new** ArifiLabs file outside the allowlisted boundary files imports `<windows.h>`, Win32 APIs, or Linux-only `/proc` paths without proper `#ifdef _WIN32` / `#ifdef __linux__` guards.

---

## Build Commands

### Windows x64 (Vulkan · MSVC + Ninja)
```powershell
cmake -S source -B build-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DGGML_VULKAN=ON `
  -DGGML_NATIVE=OFF `
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-win --target llama-server llama-cli llama-bench llama-quantize arifi-mmv-width test-speculative-adaptive -j
```

### Linux x64 (Vulkan · Clang/GCC + Ninja)
```bash
cmake -S source -B build-linux -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_NATIVE=OFF \
  -DLLAMA_BUILD_TESTS=ON
cmake --build build-linux --target llama-server llama-cli llama-bench llama-quantize arifi-mmv-width test-speculative-adaptive -j$(nproc)
```

---

## Cross-Platform Parity (Windows ↔ Linux)
When switching or dual-booting between Windows and Linux:
1. **Code & binaries:** Compiles natively on both OSes via the exact commands above (CI-verified on `windows-latest` and `ubuntu-24.04`).
2. **Benchmarks:** Same 5-prompt suite across Windows and Linux (Adrenalin vs. Mesa RADV) for apples-to-apples comparisons.
3. **Models:** GGUF files are byte-identical across Windows and Linux with zero re-quantization required.
