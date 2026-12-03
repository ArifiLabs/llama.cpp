# Running Frontier Models on 16 GB & 32 GB Consumer Machines (No Discrete GPU)

Most local AI users have **16 GB or 32 GB total system RAM** — not a 96–128 GB workstation or a \$2,000 discrete GPU. ArifiLabs `llama.cpp` is designed from the ground up so **every tier gets maximum speed** via standard Vulkan (`ggml-vulkan`), zero-extra-KV speculative decoding, and automatic NVMe MoE expert pooling.

---

## What Fits Where (Measured on Radeon 890M iGPU, Vulkan0)

| Machine Tier | Recommended Models | Mode | Measured Speed | Why It Works |
|---|---|---|---|---|
| **16 GB Total RAM** (8–12 GB VRAM/UMA) | `Inkling-2-Mini Ora-2.6bpw` (~11 GB) | Plain / `DSpark` / `DFlash2` | **`22.2` Plain · `37.7` DSpark · `39.6` DFlash2** (`329` pp) | Banded FA cuts rel-bias `805 MB → 401 KB` (`2,000×`) |
| **16 GB Total RAM** | `Qwen3.5-4B Q5_K_M` (~3.5 GB) | Plain / MTP `n3` | **`21.1` Plain · `31.4` MTP** | Fits 100% in VRAM with room for long context |
| **24–32 GB Total RAM** | `Qwen3.8-27B UD-Q4_K_XL` (~17 GB) | Plain / MTP `n3` / `DFlash2` | **`4.69` Plain · `13.41` MTP · `18.80` DFlash2** | Dense 27B at nearly 19 t/s on an iGPU |
| **24–32 GB Total RAM** | `Ornith-1.5-35B-A3B Q4_K_M` (~20 GB) | Plain / MTP `n3` / `DFlash2` | **`31.98` Plain · `46.71` MTP · `45.94` DFlash2** (`549` pp) | Fast 35B MoE fits completely in 24–32 GB |
| **32 GB Total RAM** (`24 GB` VRAM cap) | **`GLM-5.3-Flash GSQ-RCO 3.0-bit` (`109.4 GB` 460B MoE!)** | Auto NVMe Pool + `DFly2` (`0-KV`) | **`1.63` Plain · `2.12` DFly2 fixed (`24.2` pp)** | **460B flagship MoE streamed live off NVMe!** |
| **48–64 GB Total RAM** | `Qwen3.8-Flash-Next IQ3_S` (~33 GB) | Plain / MTP / `DFlash2` / `Looped T=2` | **`12.80` Plain · `26.85` MTP · `35.02` DFlash2** | Fits 100% in VRAM; `9.8×` faster than stock `-cmoe` |
| **96–128 GB Total RAM** | **`GLM-5.3-Flash` (`Maya IQ2_XXS` / `3.0-bit`)** | Auto NVMe Pool + MTP / `DFly2` | **`10.75` MTP · `12.00` DFly2 Maya · `9.51` DFly2 3.0-bit** | Beats specialized HIP forks on plain & drafted |

---

## Running a 109.4 GB 460B MoE on a 32 GB Machine (24 GB VRAM)

`arifi_auto_moe_pool` activates **automatically** whenever a MoE model exceeds free VRAM — no manual layer-splitting guesswork required.

### Exact Command (32 GB UMA / 24 GB GPU Budget)

```powershell
# Cap total GPU/VRAM use to 24 GB (leave ~8 GB for Windows/OS on a 32 GB machine)
$env:GGML_ARIFI_MOE_POOL_DEVICE_GB = "24"

# Plain (best for open prose when VRAM is tight — keeps max pool slots for experts):
./build/bin/llama-server `
  -m GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf `
  -dev Vulkan0 -ngl 999 -np 1 -c 4096 -fa on

# Coding / Structured text (+30% speedup with zero-extra-KV DFly2 IQ3_S):
./build/bin/llama-server `
  -m GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf `
  -md GLM-5.3-Flash-DFly2-B6-IQ3_S.gguf `
  --spec-draft-n-max 4 --spec-draft-n-min 1 `
  -dev Vulkan0 -ngl 999 -ngld 999 -np 1 --fit off -c 4096 -fa on
```

### Honest Hardware Floors & Practical Tradeoffs

1. **Measured minimum VRAM floor for `GLM-5.3-Flash GSQ-RCO 3.0-bit` (`109.4 GiB`):** `~16 GB` VRAM (`9.57 GiB` non-expert dense/attention/embedding weights + KV + compute reserve + minimum `>= 8` active expert slots across 42 MoE layers). At `14 GB`, the pool refuses cleanly rather than silently thrashing system RAM.
2. **Drafter vs Expert Pool Tradeoff at 24 GB:** `DFly2 IQ3_S` uses `4.37 GB` VRAM (`0` KV cache). On `24 GB` total VRAM, those `4.37 GB` come out of the expert pool — so **coding/structured prompts gain `+30%` (`1.63 → 2.12 t/s`, `78.3%` acceptance)**, while open prose is slightly faster in Plain (`1.63` vs `1.58 t/s`). On `48–96 GB` systems, `DFly2` wins massively on **both** prose (`+41%–56%`) and coding (`+86%`).
3. **Storage Matters:** Place the GGUF on a PCIe Gen4 or Gen5 NVMe SSD. `arifi_auto_moe_pool` uses direct unbuffered multi-lane NVMe reads (`no-bounce` staging + prompt lookahead), achieving `24.2–43.9 t/s` prompt evaluation on a 109.4 GB model directly from disk.
