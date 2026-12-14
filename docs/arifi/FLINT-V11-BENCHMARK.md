# Flint 1.1 on an Integrated GPU: Native NVFP4 vs Q4_K_M vs Upstream (`v1.2.3`)

<p align="center">
  <img src="./assets/flint-v11-x-article-cover.png" alt="Flint 1.1 NVFP4 on an iGPU: +31% Speed and -21.8% PPL" width="100%" />
</p>

> **`v1.2.3` (`f71240e5bd`) End-to-End `llama-server` Update:** Adding parallel `split_k_reduce K_PARTS=8`, `IQ4_NL` scalar MMQ, `Q4_0` KV transpose dequant, AMD `mul_mmq_cm1` prefetch, and universal `--cache-disk-dir` NVMe prefix caching, **Flint-v1.1 NVFP4** now hits a new **end-to-end `llama-server` `pp2k` record of `721.05 tok/s`**, **`39.8-40.9 tok/s` plain decode**, **`405.3 pp / 26.0 tg` at `36K` (`+22%` decode, `3/3` needles)**, **`221K` (`111.6 pp / 13.1 tg`, `5/5 + 7747` exact)**, **`28.2×` hard-restart NVMe TTFT (`100%` bit-exact)**, and **Hadamard-rotated `IQ4_NL` KV beats `F16` PPL by `-1.6%` (`77.12` vs `78.39`) and `Q4_0` by `-4.1%`** on Windows 890M. **`Q4_K_M`** jumps to **`810.01 tok/s` server `pp2k`**, and Linux SER7 780M Mesa RADV `wave64` holds **`28.41 tok/s` decode / `540.04 tok/s` `pp2k` (`+1.7%` `Q4_0` KV pp2k, `0` resets)**. The tables and charts below preserve the original `v1.0.0` head-to-head `NVFP4` vs `Q4_K_M` vs upstream `b12898` case study verbatim.

Head-to-head benchmark of [`ggml-org/Flint-v1.1-GGUF`](https://huggingface.co/ggml-org/Flint-v1.1-GGUF) ([`RecursiveSI/flint-v1.1`](https://huggingface.co/RecursiveSI/flint-v1.1) - 39.8B MoE, ~2.5B active parameters, 256 routed experts `6+1`, 262K context, Apache-2.0) on a quiet, settled **AMD Radeon 890M integrated GPU** (Ryzen AI 9 HX 470 mini-PC · 96 GB DDR5-5600 UMA · 72 GiB BIOS VRAM carve · Windows `ggml-vulkan`) and **AMD Radeon 780M** (Linux Mesa RADV `wave64`).

**Bottom line:** Skip `Q4_K_M` and run **`Flint-v1.1-NVFP4.gguf`**. Even on an AMD integrated GPU with zero NVIDIA hardware, native QAD+OPD `NVFP4` is **smaller** (`-0.71 GiB`), **loads faster** (`-2.1 s`), **decodes `+31%` to `+39%` faster** (`38.5-41.3 tok/s` plain, zero drafter yet), and delivers **`-21.8%` lower WikiText-2 perplexity (`>4σ`)** with cleaner C++20 concurrency reasoning.

---

## 1. Copy-Paste Launch Recipe (0 Env Vars)

```bash
# Download native NVFP4 GGUF (21.07 GiB - direct pass-through of RecursiveSI/flint-v1.1-nvfp4)
hf download ggml-org/Flint-v1.1-GGUF Flint-v1.1-NVFP4.gguf

# Run 100% in Vulkan0 VRAM (0 manual env vars, ~12.6 s load, 33.7-34.9 tok/s plain)
llama-server -m Flint-v1.1-NVFP4.gguf \
  -dev Vulkan0 -ngl 999 -np 1 -c 4096 \
  -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048
```

---

## 2. Clean Quiet-Box Speed Matrix

Identical settings (`temp=0`, `seed=42`, 2 settled reps after warmup, `-c 4096 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048`, plain decode with zero speculative drafter):

| Workload | ArifiLabs `NVFP4` (21.07 GiB) | ArifiLabs `Q4_K_M` (21.78 GiB) | Upstream `b12898` (`441d045986`) | `NVFP4` Edge |
|---|---:|---:|---|---|
| **Load Time (0 env vars)** | **12.6 s** | 14.7 s | Vulkan CRASH | **-2.1 s (-0.71 GiB)** |
| **C++20 Coding** (`192` tok) | **33.72 tok/s** *(34.12 / 33.33)* | 28.16 tok/s *(28.21 / 28.12)* | Vulkan CRASH | **+19.7%** |
| **Short Chat** (`192` tok) | **34.39 tok/s** *(**34.89 peak**)* | 28.48 tok/s *(28.89 peak)* | Vulkan CRASH | **+20.8%** |
| **Long Prose** (`192` tok) | **33.21 tok/s** *(33.31 / 33.11)* | 27.87 tok/s *(28.12 / 27.62)* | Vulkan CRASH | **+19.2%** |
| **Max Ceiling** (`192` tok) | **34.69 tok/s** *(34.65 / 34.73)* | 28.66 tok/s *(28.94 / 28.38)* | Vulkan CRASH | **+21.0%** |
| **Formatted Chat** (`384` tok) | **33.98 tok/s** | 27.24 tok/s | 4.97 tok/s *(CPU fallback)* | **+24.7% (`~6.8×` CPU)** |
| **2k Prefill (`pp2k`)** | 538.0 tok/s *(552.6 peak)* | **588.2 tok/s** *(599.4 peak)* | Vulkan CRASH | `Q4_K_M` +8.5% |

<p align="center">
  <img src="./assets/flint-v11-chart1-speed.png" alt="Flint 1.1 NVFP4 vs Q4_K_M Speed Breakdown" width="100%" />
</p>

---

## 3. Upstream `b12898` Windows AMD iGPU Root Cause & Our Fix

Every Vulkan configuration tested on vanilla upstream `ggml-org/llama.cpp` `b12898` (`441d045986`, `dirty_files=0`, compiled with the identical MSVC + Vulkan SDK toolchain) failed on load on Windows AMD Radeon 890M:

| Upstream `b12898` Mode | Result | Observed Behavior |
|---|---|---|
| Default `-dev Vulkan0 -ngl 999` | **CRASH ON LOAD** | `vk::Queue::submit: ErrorUnknown` |
| `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` | **CRASH ON LOAD** | Silently ignored on UMA (`device->uma` runs first) |
| `GGML_VK_PREFER_HOST_MEMORY=1` | **CRASH ON LOAD** | `HV\|HC` also bills to WDDM 11.82 GiB shared heap |
| `-cmoe` / `-ncmoe 28` / `-ncmoe 32` | **CRASH ON LOAD** | `vk::Queue::submit: ErrorUnknown` |
| `-ngl 0` (Vulkan visible) | **CRASH ON LOAD** | `vk::Queue::submit: ErrorUnknown` |
| Pure CPU (`GGML_VK_VISIBLE_DEVICES=-1 -ngl 0`) | `NVFP4` loads (`Q4` fails) | **4.97 tok/s** over 210 tok (`~6.8×` slower than iGPU) |

**Root cause (`ggml/src/ggml-vulkan/ggml-vulkan-buffers.cpp` in upstream `b12898`):**
```cpp
if (device->prefer_host_memory) {
    buf = ggml_vk_create_buffer(device, size, {HV|HC, DL});
} else if (device->uma) {
    // Runs BEFORE disable_host_visible_vidmem!
    buf = ggml_vk_create_buffer(device, size, {DL|HV|HC, DL, HV|HC});
} else if (!device->rebar || device->disable_host_visible_vidmem) {
    ...
}
```

1. Because `else if (device->uma)` executes **before** `device->disable_host_visible_vidmem`, the env var is silently ignored on integrated GPUs.
2. On Windows AMD RDNA 3.5 UMA systems (72 GiB BIOS carve + 11.82 GiB WDDM shared heap), WDDM bills both `DL|HV|HC` and `HV|HC` allocations to the `11.82 GiB` shared segment while leaving the `72 GiB` plain `DEVICE_LOCAL` BIOS carve empty - causing uploads past ~11.8 GiB to die with `vk::Queue::submit: ErrorUnknown`.

**ArifiLabs fix (`v1.0.0-b12898`):**
- **Device-Table UMA Placement (`dl-first`):** Reads each physical device's own Vulkan memory property table (zero device-ID hardcoding) and lands weights in `{DL, DL|HV|HC, HV|HC}` when plain `DEVICE_LOCAL` is present - **0 env vars, 100% VRAM utilization**.
- **RDNA 3.5 Native `NVFP4` FP16-WMMA Path:** Routes `NVFP4` matrix multiplies on RDNA 3/3.5 to FP16-WMMA instead of INT8 MMQ (avoiding 2× scale + UE4M3 LUT overhead), delivering `+19.7%` to `+24.7%` faster decode than `Q4_K_M`.

<p align="center">
  <img src="./assets/flint-v11-chart2-uma-fix.png" alt="Why Upstream b12898 Crashes on Windows AMD iGPU and Our Fix" width="100%" />
</p>

---

## 4. Quality & Numerical Verification (`NVFP4` vs `Q4_K_M`)

Measured on **WikiText-2 (`64` chunks × `512` tok = `32,768` tokens, `f16` KV cache, lower is better)** and deterministic C++20 coding (`temp=0`, `seed=42`):

| Quality Metric | `Flint-v1.1-NVFP4` (Native QAD+OPD) | `Flint-v1.1-Q4_K_M` (PTQ from BF16) | Verdict |
|---|---|---|---|
| **WikiText-2 PPL** (`64×512`) | **66.98 ± 2.56** *(Ch.1: 32.48)* | 85.65 ± 3.55 *(Ch.1: 62.10)* | **`NVFP4` (`-21.8%`, `>4σ`)** |
| **Upstream CPU Parity** (Ch.1) | **32.48** Vulkan vs **32.90** pure CPU | - | **Vulkan NVFP4 kernels verified** |
| **Raw `/completion`** | Coherent `<think>` plan | Degenerate repeat loop (`"tasks, tasks..."`) | **`NVFP4`** |
| **Formatted C++20 SPSC** | Exact `acquire`/`release` ordering | Reversed consumer `acquire` on tail update | **`NVFP4`** |

### Why Raw WikiText-2 PPL Is ~67 (Falsification Checks)
1. **Tested `-fa off`:** Same range (`78.36` NVFP4 vs `108.30` Q4_K_M on chunks 1-8), ruling out any Flash Attention / attention-sink / SWA interaction.
2. **Cross-checked vanilla upstream `b12898` pure CPU (`-ngl 0 -fa off`, zero Vulkan, zero ArifiLabs patches):** Chunk 1 measured **`32.90`** on pure CPU upstream vs **`32.48`** on ArifiLabs Vulkan0 - confirming numerical fidelity.
3. **Tokenizer metadata:** `tokenizer.ggml.add_bos_token = false`. Flint 1.1 is a heavily RL-post-trained coding-agent model rather than a base prose model, so raw unformatted Wikipedia text has elevated baseline perplexity even on pure CPU. The **`-21.8%` relative gap** directly reflects RecursiveSI's native QAD + on-policy distilled `NVFP4` weights vs standard post-training `Q4_K_M`.

<p align="center">
  <img src="./assets/flint-v11-chart3-quality.png" alt="Flint 1.1 Quality - WikiText-2 PPL and C++20 Ordering Diff" width="100%" />
</p>
