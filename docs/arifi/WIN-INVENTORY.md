# ArifiLabs `llama.cpp` — Win Inventory (`v1.2.0-b12943`)

> **Purpose:** Single source of truth for every engineering change in ArifiLabs `llama.cpp` above upstream **`ggml-org/llama.cpp`**. Before every future upstream rebase, check each module against upstream commits so merged PRs drop cleanly and **zero wins are ever lost**.

**Baseline:** `ggml-org/llama.cpp` `b12898` (`441d045986`)
**ArifiLabs Release:** **`v1.2.0-b12943`** (verified dual-rig at `arifi/main` `33f0412ec5` on Windows 890M AMDVLK + Linux 780M Mesa RADV `wave64`)

## `v1.2.0` (`b12943`, `33f0412ec5`) New Modules & Kernel Wins
- **Cross-Model `MOE_WEIGHTED_SUM` Vulkan Fusion (`moe_weighted_sum.comp`, `T >= 16`):** Fuses `MUL + K*VIEW + (K-1)*ADD` with `precise` IEEE-754 accumulation (`GGML_ARIFI_MOE_WSUM_MIN_T=16`), yielding `+11.4%–20.9%` MoE prefill on Linux RADV `wave64` while keeping `T=1` decode & `T=2..15` speculative verify (`DFlash2`/`DSpark`/`DFly2`/`MTP`) on peak `MUL_MAT_ID_MUL + MULTI_ADD` paths (`+2.6%–13.3%` SER7 decode recovery, `+1.15%` X1 Flint decode).
- **Non-CoopMat2 `F32` Small-Tile Occupancy (`GGML_ARIFI_F32_TILE_OCC`):** Steps down under-filled `F32` `MUL_MAT` (`<= 2/3` CUs, e.g. 256-expert MoE router `m=256 n=512 k=2048`) to `64×64` (`+14.9%` on `Qwen4-35B-A3B`, `+7.6%` on `Ornith-1.5`, zero quantized matmul regressions).
- **`Flint-v1.1` `[TAG_MOE_AMAX_SCALE]` Power-of-2 Weight Fold + 10-Op Fused Vulkan Shader (`amax_scale_f16.comp`):** Saves `1.16 GB`/batch (`MUL 31.10 -> 0.14 ms`) → X1 `630.3 pp2k / 41.34 tg64 / 36K 359.2 pp 3/3 needles`, SER7 `540.0 pp2k peak / 28.41 tg64`, `5/5 TOKENS_EXACT`.
- **3-Op `HC_POST_GATE` Fusion (`{SIGMOID, SCALE, DSV4_HC_POST}`):** Reuses `dsv4_hc_post.comp` (`-160` dispatches/tok on `Qwen4-35B-A3B`, `-192` on `Flash-Next`, `-288` on `Looped-Qwen4 T=3`).
- **Native Vulkan `Looped-Qwen4-35B-A3B` Open-Channel `v4` (`delta_rms_match` + Sparse QSA Mixers):** `mlx_serve_looped_qwen4_exp_v1` loader (`22.8 MB` adapter, `T=3` / `72` virtual layers) composable with `DFlash2 Q8_0` (`40.88` ceil / `20.41` code, `18K` `3/3` needles) — completing **4/4 native Vulkan Looped models**.
- **`DeepSeek-V4.1-Flash` Built-In Hyperflare Warm Profile (`llama-moe-profile-dsv41f.inc`) + Wide-MoE `CPU_AHEAD` (`K=6`):** Zero-env Apache-2.0 uniform-slot warm profile (`+9.0%` pp, `+7.3%` tg, `-39.4%` pool stall).
- **Wave 1 Kernels:** `IQ1_S`/`IQ1_M` `IQ_NO_SHMEM` (`2.76×` `MUL_MAT_ID`), quantized sparse FA `min_ratio=2` (`Qwen4 50K` **`421.34 t/s`**), branchless sparse compact bitmask (`6,008/6,008` `FLASH_ATTN_EXT` PASS).

---

## Module 1 — Portable `ggml-vulkan` RDNA 3.5 / iGPU Kernel Suite
- **Files:**
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml-vulkan-buffers.cpp`, `ggml-vulkan-common.h`, `ggml-vulkan-push-constants.h`, `ggml-vulkan-types.h`
  - `ggml/src/ggml-vulkan/vulkan-shaders/`: `mul_mat_vec.comp`, `mul_mat_vec_base.glsl`, `mul_mat_vec_iface.glsl`, `mul_mat_vecq.comp`, `mul_mat_vecq_funcs.glsl`, `mul_mat_vec_q6_k.comp`, `mul_mat_vec_q5_k.comp`, `mul_mat_vec_iq2_s.comp`, `mul_mat_vec_iq2_xxs.comp`, `mul_mat_vec_iq3_s.comp`, `mul_mat_vec_iq3_xxs.comp`, `mul_mat_vec_iq4_xs.comp`, `mul_mm.comp`, `mul_mm_funcs.glsl`, `mul_mmq_cm1.comp`, `mul_mmq_cm1_funcs.glsl`, `soft_max_short.comp`, `sum_rows_short.comp`, `rms_norm_partials.comp`, `gated_delta_net.comp`, `count_experts.comp`, `dequant_funcs.glsl`, `types.glsl`, `vulkan-shaders-gen.cpp`
- **Key Wins:**
  - **PR #33488** (upstream candidate): Uniform `mul_mat_vecq` trip count across subgroup → Ornith Plain `31.98 t/s`, Q27 Plain `4.69 t/s` (`98.5%` DDR5 BW).
  - **PR #32528** (upstream AMD CoopMat1): `mul_mmq_cm1` `uvec4` LDS + magic bias → Ornith plain `pp2k` `721.5 → 739.4 t/s` (`749.0` peak, `+2.49%`), Flash-Next `253.5 t/s` (`257.9` peak).
  - **PR #33197 / #32915** (upstream): Short-row `soft_max_short` / `sum_rows_short` + 28 KiB IQ grid SSBO.
  - **Q6_K / IQ2 / IQ3 / Q8_0 / BF16-WMMA / MMID-indirect:** Depth-2 ring-pipelined `IQ2_XXS`/`IQ2_S`, 4-row B-hoist + A-load-ahead (`Q6_K`, `IQ3_XXS`), `BN=32` `MUL_MAT_ID` expert gather, `BF16` FP16-WMMA, `GDN_BANK` fusion for in-place recurrent state views, row-stable `ADD → RMS_NORM` partials across verify widths (`arifi-mmv-width` 0 RED).
- **Rebase Note:** Check whether upstream has merged `#33488`, `#32528`, `#33197`, `#32915`, `#33373`. Drop any merged upstream hunk cleanly; preserve all ArifiLabs Q6_K/IQ2/IQ3/MMID/WMMA shader improvements.

## Module 2 — Automatic NVMe-to-Vulkan MoE Expert Pool + Lazy Engram
- **Files:**
  - `src/llama-moe-pool.h`, `src/llama-moe-pool.cpp`, `src/llama-moe-disk.h`, `src/llama-moe-profile-glm53f.inc`
  - `ggml/src/ggml-backend-moe-cache.h`, `ggml/src/ggml-backend.cpp`
  - `src/llama-model-loader.cpp`, `src/llama-model-loader.h`, `src/llama-model.cpp`, `src/llama-mmap.cpp`, `src/llama-mmap.h`
- **Key Wins:**
  - **`arifi_auto_moe_pool`:** Automatically engages whenever an MoE model exceeds free Vulkan VRAM (zero manual env vars needed; `GGML_ARIFI_MOE_NVME=0` overrides).
  - **SLRU hot-slot eviction + direct NVMe no-bounce batch I/O + async Vulkan `transfer_queue` ping-pong prompt scratch + manual NVMe `mmap` safety guard.**
  - **Lazy `f8_e4m3` Engram Fix (`llama-model-loader.cpp`):** Excludes `TENSOR_READ_LAZY` `GET_ROWS` tables from VRAM budget and post-load matmul `.scale` checks — enables **763B DeepSeek-V4.1-Flash-1017** (`128.7 GiB` NVMe MoE + `103.0 GiB` lazy Engram) and **220B Tencent Hy4-Flash** (`49.3 GiB` VRAM + `59.0 GiB` lazy Engram) on a single Radeon 890M iGPU.
- **Measured Proof:** GLM 460B Maya `68.7 t/s` pp2k (`11.95×` official), GLM 3.0-bit 109 GB `45.9 t/s` pp2k (`10.4×` Oct), DeepSeek-V4.1-Flash 763B `8.02 t/s` Plain / `14.12 t/s` DSpark (`16.13` peak), Hy4-Flash 220B `8.84 t/s` Plain / `114.5 t/s` pp2k.

## Module 3 — World-First Native Vulkan 0-KV `DFly2` (`GLM-5.3-Flash` + `Tencent Hy4-Flash`)
- **Files:**
  - `src/models/dfly2-glm53.cpp`, `src/models/dfly2-hy4.cpp`, `src/models/glm5-next.cpp`, `src/models/hy-v4-flash.cpp`, `src/models/models.h`
  - `src/llama-arch.cpp`, `src/llama-arch.h`, `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-graph.cpp`, `src/llama-graph.h`
  - `common/speculative.cpp`, `common/speculative.h`, `scripts/convert_dfly2_glm53_to_gguf.py`
  - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`, `flash_attn_base.glsl`, `flash_attn_cm1.comp`, `flash_attn_cm1_flip.comp`, `flash_attn_split_k_reduce.comp` (Vulkan FA-512)
- **Key Wins:**
  - Single-graph fused zero-extra-KV MLA drafter reusing target's cached KV latents directly (`O(1)` sparse indexer up to 1M context).
  - **GPU-side top-1 softmax confidence gating (`--spec-draft-p-min`):** 20-byte GPU readback per step, zero extra matmuls — `+31.3%` on GLM real coding (`6.20 t/s`), `98.9%` acceptance on 109 GB NVMe GLM (`8.59 t/s` warm / `9.51` ceiling).
  - **Tencent Hy4-Flash `hy_v4_next_dfly`:** Reuses Hy4 cached KV layers `[25, 29, 33, 37, 41]` + built-in `dfly_confidence` head → **`12.31 t/s` warm coding (`+40%` vs Plain, `74%` acc)** and **`22.24 t/s` peak ceiling (`2.55×` Plain)**.

## Module 4 — `DFlash2` + UBTree Option-A + Exact Expected-Length Bellman DP
- **Files:**
  - `src/models/dflash2.cpp`, `src/models/dflash.cpp`, `common/speculative.cpp`, `common/speculative-adaptive.h`, `tests/test-speculative-adaptive.cpp`
- **Key Wins:**
  - Optional conv + per-depth UBTree scales + **Exact Expected-Accepted-Length Bellman DP** (`LLAMA_DFLASH2_DP=1`).
  - **Ornith-1.5-35B:** New Real C++20 Coding record **`41.87 t/s` (`42.34` peak)**, **`44.05` chat**, **`61.38` ceiling**.
  - **Qwen3.8-Flash-Next 125B:** **`27.68` chat (`+38.4%` vs Oct)**, **`23.81` coding**, **`35.37` peak ceiling**.
  - **Qwen3.8-27B Dense:** **`14.01` chat**, **`9.48` coding**, **`20.30` ceiling (`4.40×` Plain)**.

## Module 5 — Native `--loop-adapter` + `LoopCD-Hidden`
- **Files:**
  - `src/llama-loop-adapter.h`, `src/llama-loop-adapter.cpp`, `src/models/qwen4exp.cpp`, `common/arg.cpp`, `common/common.h`, `common/common.cpp`
- **Key Wins:**
  - Backend-agnostic zero-shot safetensors recurrent-depth adapter with `F16` (`134 MiB`, `GGML_ARIFI_LOOP_ADAPTER_F16=1`) and `Q8_0` (`75 MiB`, `GGML_ARIFI_LOOP_ADAPTER_Q8=1`) modes + `LoopCD-Hidden` (`--loop-cd-omega`).
  - **Looped-Flash-Next T=2:** `16.92` coding, `21.40` chat, `26.82` peak ceiling, `173.3` pp2k; `T=3` LoopCD raises coding acceptance `63.6% → 67.5%`.

## Module 6 — `Inkling-2-Mini` 5-Op Vulkan Fusions + Banded FA + Native PQSink
- **Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/inkling2_situ.comp`, `inkling2_l2_clip.comp`, `inkling2_short_conv.comp`, `inkling2_depth_mix.comp`, `inkling2_loop_ctrl_down.comp`, `inkling2_loop_ctrl_up.comp`
  - `src/models/inkling2.cpp`, `ggml/include/ggml.h`, `ggml/src/ggml.c`
- **Key Wins:**
  - Fuses all 5 Inkling-2 custom op chains + compact 1D banded relative-bias flash attention + native per-query sinks.
  - **Inkling-2-Mini (Ora 2.6bpw):** **`36.14` chat**, **`35.14` long (`+104.8%` vs ungated)**, **`50.58` peak ceiling**, **`337.0` pp2k**.

## Module 7 — UMA Memory, Pipeline Cache, KV-Zero & OS Power Hygiene
- **Files:**
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (UMA device-local-first `{DL, DL|HV|HC (capped), HV|HC}`, on-disk `VkPipelineCache`, lazy pipeline compile)
  - `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h` (`LLAMA_ARIFI_KV_ZERO_FREED` producer fix)
  - `src/llama-arifi-power.h`, `src/llama-arifi-power.cpp` (Win32 1 ms timer resolution + EcoQoS opt-out; clean no-op on Linux)
  - `common/arifi-profile.h`, `common/arifi-profile.cpp`, `tools/server/server-context.cpp` (upstream `#33373`), `tools/arifi-op-probe/*` (`mmv-width`, `det-probe`, `fa-rowcmp`, `fa-groupcmp`)

## Module 8 — Parked Custom Formats (Opt-In, Default OFF)
- **Files:** `ggml/rocmfp4/*`, `ggml/rocmfpx/*`, `ggml/src/ggml-vulkan/vulkan-shaders/dequant_rocmfp4_fast.comp`, `ggml/src/ggml-cpu/*`
- **Status:** Default `OFF` in CMake (`GGML_ARIFI_ROCMFPX_FORMATS=OFF`, `GGML_ARIFI_TURBO_WEIGHT_QUANTS=OFF`). Kept intact for backward compatibility; not part of the default hot path.
