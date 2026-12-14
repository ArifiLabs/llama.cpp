# Native `DFly2` Guide for `GLM-5.3-Flash` (`DFlyGlm53DraftModel`)

ArifiLabs `llama.cpp` ships the **first native C++ / `ggml-vulkan` implementation of AngelSlim's `DFly2`** (`AngelSlim/GLM-5.3-Flash-DFly2-B6`) for `GLM-5.3-Flash`, plus native 0-KV `DFly2` for `Tencent Hy4-Flash 220B` and `DeepSeek-V4.1-Flash 763B`.

> **`v1.2.3` End-to-End `llama-server` Update:** On `v1.2.3`, **GLM-5.3-Flash 460B** hits **`13.66` ceiling / `77.3 pp2k`** with 0-KV `DFly2` (`9.14` code / `15.43` peak `DFlash2`, `9.51` short `DSpine2`), **Hy4-Flash 220B** hits **`13.57` code / `10.85` long / `21.26` peak / `115.0` pp2k**, and **DeepSeek-V4.1-Flash 763B** hits **`8.52` code / `15.51` peak / `73.34` pp2k** (all zero env vars, portable Vulkan). The walkthrough below preserves the original `GLM-5.3-Flash` conversion and launch guide.

---

## Why `DFly2` Changes `GLM-5.3-Flash` Local Inference

| Property | Built-in MTP (`d=2`) | Stock `DFlash2` | **Native `DFly2` (Ours)** |
|---|---|---|---|
| Draft tokens / step | Max `2` (hard ceiling) | Up to `5` | **Up to `5` (block size 6)** |
| Extra draft KV cache | `0` | Requires full draft KV | **`0 bytes` (reuses target KV `[35, 39, 43]`)** |
| Works on stripped quants (no MTP layer) | No | Needs target hidden hooks | **Yes (`GSQ-RCO 3.0-bit`: `9.51 tok/s`!)** |
| 1M-context indexer cost | N/A | Dense `O(ctx)` scan | **True `O(1)` compact `I32` (`<= 8.2 KB/row`)** |
| Speed drop across `2,048`-tok boundary | N/A | Drops on sparse ctx | **`0.0%` (`6.17 tok/s` @ 1,397 vs `6.17 tok/s` @ 3,787)** |
| `GLM-5.3-Flash Maya IQ2_XXS` peak | `11.75 tok/s` (`100%` acc) | - | **`12.00 tok/s` (`79.3%` acc, `4.97/6` tok/step)** |

---

## Step 1: Convert & Quantize `AngelSlim/GLM-5.3-Flash-DFly2-B6`

Download the Hugging Face checkpoint (`AngelSlim/GLM-5.3-Flash-DFly2-B6`) and convert to F16 GGUF:

```bash
python scripts/convert_dfly2_glm53_to_gguf.py \
  --model-dir /path/to/GLM-5.3-Flash-DFly2-B6 \
  --vocab-gguf /path/to/GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf \
  --outfile GLM-5.3-Flash-DFly2-B6-F16.gguf
```

Quantize with our MLA / mHC / correction-gate precision guards built into `llama-quantize`:

```powershell
# Recommended (4.37 GB - fastest on memory-constrained / moe-pool systems):
./build/bin/llama-quantize GLM-5.3-Flash-DFly2-B6-F16.gguf GLM-5.3-Flash-DFly2-B6-IQ3_S.gguf IQ3_S

# Highest acceptance (5.88 GB - +2.3% acceptance on code/structured text):
./build/bin/llama-quantize GLM-5.3-Flash-DFly2-B6-F16.gguf GLM-5.3-Flash-DFly2-B6-Q4_K_M.gguf Q4_K_M
```

### `IQ3_S` (`4.37 GB`) vs `Q4_K_M` (`5.88 GB`) on `GLM-5.3-Flash`

| Quant | Size | `hq76` (`n=5` / `n=4`) | `fixed` (`n=5`) | Acceptance (`fixed`) | Best For |
|---|---:|---:|---:|---:|---|
| **`IQ3_S`** | **`4.37 GB`** | `9.48` / **`10.05 tok/s`** | **`12.00 tok/s`** | `79.3%` (`4.97/6`) | **Default winner** - leaves `+1.51 GB` more VRAM for target `moe-pool` |
| **`Q4_K_M`** | `5.88 GB` | `9.13 tok/s` | `11.94 tok/s` | **`81.6%` (`5.08/6`)** | Systems where the target model fits 100% in VRAM |

---

## Step 2: Run with `llama-server` or `llama-completion`

`DFly2` is **auto-detected** whenever you pass `-md <dfly2.gguf>` (explicit `--spec-type draft-dfly2` also works):

```powershell
./build/bin/llama-server `
  -m GLM-5.3-Flash-Maya-S-v2-IQ2_XXS-00001-of-00003.gguf `
  -md GLM-5.3-Flash-DFly2-B6-IQ3_S.gguf `
  --spec-draft-n-max 5 --spec-draft-n-min 1 `
  -dev Vulkan0 -ngl 999 -ngld 999 -np 1 --fit off -c 8192 -fa on
```

- **Code editing / refactoring (`1.4K-3.8K+` context) & stripped `3.0-bit` quants:** `--spec-draft-n-max 5` (`3.98` tok/step @ `60.4%` acc on 1.4K C++ refactor, `0%` speed drop across the `2,048`-token boundary; **`9.51 tok/s`** ceiling on stripped `109.4 GB` `GSQ-RCO 3.0-bit`, **`12.00 tok/s`** ceiling on Maya `IQ2_XXS`).
- **Open prose:** `--spec-draft-n-max 4` (higher acceptance + smaller verify batch → **`10.05 tok/s`** warm, `10.13` peak on Maya `IQ2_XXS`; **`7.21 tok/s`** warm on `GSQ-RCO 3.0-bit`).
- **Honest note on greenfield scratch coding with 2.5-bit (`IQ2_XXS`) targets:** `DFly2` was trained against BF16 `GLM-5.3-Flash`. When writing brand-new code from scratch with zero reference code in context on a 2.5-bit `IQ2_XXS` target, acceptance drops (`~29%`), so fixed `n=5` (`6`-token `moe-pool` verify) is slower than built-in `MTP d=2` (`9.03 tok/s`, `79.2%` acc). Use `3.0-bit+` target quants or built-in `MTP d=2` for greenfield `IQ2_XXS` scratch coding; dynamic confidence-gated early stop (`--spec-draft-p-min` for `DFly2`) is our top `v1.1` upgrade.

---

## Engineering Architecture Notes

1. **Single-Graph Unrolled Draft (`src/models/dfly2-glm53.cpp`):**
   - Runs MTPFusion slot 0 + 3× **staggered AngelSpec/DSV4.1 mHC** NoPE MLA + 128-expert MoE + shared expert + all unrolled TreeFlash SwiGLU / `AttentiveCorrection` slots + GPU `ggml_argmax` in **one single Vulkan compute graph** with **one GPU sync** and a **20-byte `I32` readback**.
2. **True `O(1)` 1M-Context Indexer Capture (`src/models/glm5-next.cpp`):**
   - `GLM-5.3-Flash`'s sparse indexer selects at most `2,048` KV positions regardless of total context length.
   - Instead of scanning a dense `[n_kv]` mask (`4 MB` per token at 1M context), `build_kpool_select()` exports compact `I32` `[n_sel <= 2051, n_tokens]` cell IDs (`<= 8.2 KB/row` at 4K, 128K, or **1,048,576** tokens).
   - Native Vulkan `D=512` `F16` `ggml_flash_attn_ext` executes both backbone MLA and `AttentiveCorrection` context reads (`-40 ms/step` at `ctx=2051`, zero speed cliff across the 2,048-token boundary).
3. **Optional Env Toggles:**
   - `LLAMA_DFLY_TOPK=0` (default): exact full-vocab `lm_head` (recommended - `GLM-5.3-Flash-DFly2-B6` was trained without top-k hidden correction; `TOPK=64` drops acceptance by ~12%).
   - `LLAMA_DFLY_PROFILE=1`: prints per-step draft latency breakdown to stderr (zero overhead when unset).
