# Running Frontier Models on 16 GB & 32 GB Consumer Machines (No Discrete GPU)

Most local AI users have **16 GB or 32 GB total system RAM** - not a 96-128 GB workstation or a discrete desktop GPU. ArifiLabs `llama.cpp` is designed from the ground up so **every tier gets maximum speed** via standard Vulkan (`ggml-vulkan`), zero-extra-KV speculative decoding, and automatic NVMe MoE expert pooling.

---

## What Fits Where (Measured on Radeon 890M & Linux 780M iGPUs, Vulkan0, `v1.2.3`)

| Machine Tier | Recommended Models | Mode | Measured Speed | Why It Works |
|---|---|---|---|---|
| **16 GB Total RAM** (8-12 GB VRAM/UMA) | `Inkling-2-Mini Ora-2.6bpw` (~8.4-11 GB) | Plain / `DFlash2` / `LoopCD` | **`23.4` Plain · `48.4` IQ3_S · `51.3` Ora (`393` pp2k)** | `0× CONT` + fused `REL_BIAS` + 1D banded FA |
| **16 GB Total RAM** | `Qwen3.5-4B Q5_K_M` (~3.5 GB) | Plain / Built-in MTP `n3` | **`40.5` MTP3 code · `48.7` ceil (`863.1` pp2k)** | Fits 100% in VRAM; `+14.7%` pp2k in `v1.2.3` |
| **24-32 GB Total RAM** | `Qwen4-35B-A3B GSQ-RCO IQ3_XXS` (`18.1 GiB` GPU) | `--lazy-mode on` + `PHOTON-512` + `--cache-disk-dir` | **`41.9` code / `80.0` ceil (890M) · `387.2` pp @ 32K & `211.1×` NVMe restart (780M)** | Lazy Engram + 4-way PLE cache fits 35B MoE in ~18 GB GPU |
| **24-32 GB Total RAM** | `Qwen3.8-27B` (`IQ3_S` / `UD-Q4_K_XL`, ~12-17 GB) | Plain / `DFlash2` / `DSpine-b16` | **`44.0` IQ3_S · `33.9` Q4 DSpine (`154.1` plain pp2k)** | Dense 27B at 34-44 tok/s peak on an iGPU |
| **24-32 GB Total RAM** | `Ornith-1.5-35B-A3B` (`Q4_K_M` / `IQ2_XXS`, ~10-20 GB) | Plain / `MTP3` / `DFlash2` | **`49.1` code · `109.8` ceil (`812.7` Q4 / `838.8` IQ2 pp2k)** | Fast 35B MoE fits completely in 24-32 GB |
| **32 GB Total RAM** (`24 GB` VRAM cap) | **`GLM-5.3-Flash GSQ-RCO 3.0-bit` (`109.4 GB` 460B MoE!)** | Auto NVMe Pool + `DFly2` (`0-KV`) | **`1.63` Plain · `2.12` DFly2 fixed (`24.2` pp)** | **460B flagship MoE streamed live off NVMe!** |
| **48-64 GB Total RAM** | `Qwen3.8-Flash-Next IQ3_S` (~33 GB) | Plain / `MTP` / `DFlash2` / `Looped T=2` | **`31.5` code · `35.4` ceil (`264.1` pp2k)** | Fits 100% in VRAM; beats Strata HIP on Vulkan |
| **96-128 GB Total RAM** | **`GLM-5.3` 460B · `Hy4` 220B · `DeepSeek-V4.1` 763B** | Auto NVMe Pool + Hyperflare + 0-KV `DFly2` | **`15.4` GLM · `21.3` Hy4 · `15.5-16.1` DeepSeek (`73.95` pp2k)** | Zero manual flags; pair with `--cache-disk-dir` for instant restarts |

---

## Running a 109.4 GB 460B MoE on a 32 GB Machine (24 GB VRAM)

`arifi_auto_moe_pool` activates **automatically** whenever a MoE model exceeds free VRAM - no manual layer-splitting guesswork required.

### Exact Command (32 GB UMA / Zero Manual Env Vars)

```bash
# Auto NVMe MoE Pool detects free VRAM automatically; add --cache-disk-dir for instant restarts
llama-server \
  -m GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf \
  --cache-disk-dir ./kv-cache \
  -dev Vulkan0 -ngl 999 -np 1 -c 4096 -fa on

# Coding / Structured text (+30% speedup with zero-extra-KV DFly2 IQ3_S):
llama-server \
  -m GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf \
  -md GLM-5.3-Flash-DFly2-B6-IQ3_S.gguf \
  --spec-draft-n-max 4 --spec-draft-n-min 1 \
  --cache-disk-dir ./kv-cache \
  -dev Vulkan0 -ngl 999 -ngld 999 -np 1 --fit off -c 4096 -fa on
```

### Honest Hardware Floors & Practical Tradeoffs

1. **Measured minimum VRAM floor for `GLM-5.3-Flash GSQ-RCO 3.0-bit` (`109.4 GiB`):** `~16 GB` VRAM (`9.57 GiB` non-expert dense/attention/embedding weights + KV + compute reserve + minimum `>= 8` active expert slots across 42 MoE layers). At `14 GB`, the pool refuses cleanly rather than silently thrashing system RAM.
2. **Drafter vs Expert Pool Tradeoff at 24 GB:** `DFly2 IQ3_S` uses `4.37 GB` VRAM (`0` KV cache). On `24 GB` total VRAM, those `4.37 GB` come out of the expert pool - so **coding/structured prompts gain `+30%` (`1.63 → 2.12 tok/s`, `78.3%` acceptance)**, while open prose is slightly faster in Plain (`1.63` vs `1.58 tok/s`). On `48-96 GB` systems, `DFly2` wins massively on **both** prose (`+41%-56%`) and coding (`+86%`).
3. **Storage Matters:** Place the GGUF on a PCIe Gen4 or Gen5 NVMe SSD. `arifi_auto_moe_pool` uses direct unbuffered multi-lane NVMe reads (`no-bounce` staging + prompt lookahead), achieving `24.2-43.9 tok/s` prompt evaluation on a 109.4 GB model directly from disk.
