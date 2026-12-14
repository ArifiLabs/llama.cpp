# ArifiLabs `llama.cpp`: Win Inventory (`v1.2.7`)

> **Purpose:** Single source of truth for every engineering change in ArifiLabs `llama.cpp` above upstream **`ggml-org/llama.cpp`**. Before every future upstream rebase, check each module against upstream commits so merged PRs drop cleanly and **zero wins are ever lost**.

**Baseline:** `ggml-org/llama.cpp` `b12898` (`441d045986`) + cherry-picked upstream fixes through `b13085`
**ArifiLabs Release:** **`v1.2.7`** (engine `2885ffb94b`, **+31 gated commits** ahead of `v1.2.6-b13122` / **+43 gated commits** ahead of `v1.2.5-b13109`, verified dual-rig on Windows Radeon 890M AMDVLK `47/47` Star sweeps `2K -> 944K` with standardized WikiText-2 `PPL`/`KLD`/`Top-1%` + Linux Radeon 780M Mesa RADV `wave64` `11,068/11,068` unfiltered TBO + `432/432` Bonus P TBO + `40/40` `llama-voice.cpp` native & portable ctests, `0` resets, `0` manual env vars)

## `v1.2.7` (`2885ffb94b`, +31 Gated Commits Above `v1.2.6-b13122`, Incl. `v1.2.6.1`) New Modules & Kernel Wins
- **`v1.2.6.1` Community & Packaging Fixes (`cfb842119e`, `783a97a8ed`):**
  - Replicates trunk-only per-layer GGUF arrays (`compress_ratios`, `recurrent_layers`) cleanly onto bundled in-file NextN MTP layers (fixes `Dondon Qwen4` `expected 41, got 40` load error).
  - Builds release Windows ZIP with static BoringSSL (`-DLLAMA_BUILD_BORINGSSL=ON`) + clean-PATH CI smoke test, eliminating missing `libssl-3-x64.dll` (`0xC0000135`) on clean Windows hosts.
- **32-Weight DP4A `MMVQ`, 128-Bit Loads, Single-SG `csplit` & Width Tuning (`10081d6cb7`, `f6ca49e077`, `1161cab03a`, `f7c7218938`, `c3946439b2`, `b27018de99`, `3ee22c98c6`, `9be7bc72ad`):**
  - Upgrades `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `NVFP4`, `MXFP4`, `Q4_0/Q4_1`, `Q5_0/Q5_1`, `Q3_K`, `Q4_K`, `Q5_K`, and `Q6_K` mat-vec shaders to `K_PER_ITER=32`, 16-lane subrows, `packed128` / `data_b_v4` loads, single-subgroup `csplit` (`-4% to -24%` across 13/13 quants), and fused `GATE_UP_SWIGLU` width caps (auto-guarded for Mesa RADV `wave64`: `IQ2_XS` MoE `1.12x to 1.40x` enabled, dense `n=5` guarded).
- **Unified MoE-Aware Online `AutoConf` Across All 7 Drafters & Adaptive Zero-Copy Draft Vocab Cap (`5a038623f7`, `abd821ab59`, `dd8cf2e741`):**
  - Unifies `DFlash2`, `DSpark`, `DFly2`, `D-MTP`, `DFlash`, `DSpine`, and `LiliCorr` onto `arifi_auto_conf_state` with `zero_streak>=3` backoff (`+25% to +63%` `DSpark`, `+12% to +29%` `Hy4-220B DFly2`, `+8.1%` prose / `+14.0%` ceil / `-33.5%` boot on `GLM-5.3 3.0-bit`).
  - Caps draft `lm_head` to the hot 64K BPE prefix with automatic zero-copy CJK/extended-token expansion and guards dense `kq_mask` allocations cleanly (`4 GiB` cap).
- **Fused Residual `ADD + RMS_NORM + MUL -> Q8_1_X4` & Shared Neural TTS Vulkan Hot-Shape Fusions (`866f089828`, `e4d8043cce`, `0a84a486f6`, `b50928c13c`, `eb85960e83`, `2885ffb94b`):**
  - Collapses residual add + RMS norm + mul + `Q8_1_X4` into one dispatch (`-23% to -36%` norm+add on `OmniVoice Q5_0`), fuses 3D `ROPE/RMS_NORM_MUL_ROPE + RESHAPE + SET_ROWS` (`-360` dispatches/frame, `0%` separate K `SET_ROWS` on Breeze-TTS-2), routes tiny-KV (`n_kv<=64, n_rows<=4`) FA to `FA_SCALAR` (`1.50x to 2.19x`), and adds wave-quantization + trailing N-tile padding step-down for quantized `MUL_MAT` (**`2.10x`** `Reverb-TTS Q8_0` `14.87x RT`, **`1.80x`** `OmniVoice Q5_0` `5.83x RT`, `2.0x` Breeze `n=6` recovery at `47.80 ms/f`, sub-second **`982 ms`** live Jarvis voice TTFA on SER7 780M).
- **PHOTON v2 Retrieval-Head Max+Mean Scoring, Bias-Banded Union, Vectorized KV-Tail & `2.98 TFLOPS` Indexer (`398dbcd7f2`, `6b223acd06`, `fdacdcedbe`, `7558b270d2`, `1f1d6a2e26`, `80f35d632f`):**
  - Adds 2-slot `mask_opt` cache, `bias_banded` PHOTON v2 prefill/decode/verify union, retrieval-head `max_h+mean_h` scoring (`0/5 -> 5/5` at 6% open), vectorized `kv_tail_attn` + single-pass `kv_tail_filter_idx` + LDS `mask_patch`, `BT_DEC=16` `FLAT_TH` `LIGHTNING_INDEXER` (guarded `>= 9` tokens on RADV `wave64`), and `D-MTP` `ctx_mtp` PHOTON inheritance. Lifts `Qwen4-35B` `944K (~1M)` decode to **`37.70 tok/s` (`+12.0%` vs `v1.2.6`, `+91.9%` vs `v1.2.5`)** and `PHOTON-512` 944K prefill to **`579.4 tok/s`**.
- **First-to-Vulkan `Sophon-Realtime-v2-29B`, GDN Prefix Checkpoints, `--moe-k` Norm Rescue, 2.83x KV-Zero & `-12.7 s` Giant-MoE Startup (`85aaf643f6`, `aebaed270a`, `2dcac6113f`, `37f05c674a`, `c2399ac544`, `0db0ac1eb8`):**
  - Adds `Sophon-Realtime-v2-29B` Vulkan support + GDN/SWA media & reasoning-tail checkpoint reuse, `--moe-k N` with routing norm correction (`-2.14` PPL rescue at `k=4`), batched `vkCmdFillBuffer` (`2.83x` faster KV-zero), `LIGHTNING_INDEXER`/`TOP_K` WDDM submit accounting, `-12.7 s` / `-67.5 GB` NVMe startup win (eliminates redundant `-md` double warm-fill), and fixes redundant 1-token `<think>` prefill split (`+9.8% to +20%` Qwen4 PP).

## `v1.2.6-b13122` (`11d493a14a`, +12 Gated Engine Commits Above `v1.2.5-b13109`) New Modules & Kernel Wins
- **QSA-2048 Union-Sparse Prefill (`HT=6144` + Exact Parallel Rank Merge), `FLAT_TH` WMMA `LIGHTNING_INDEXER`, PHOTON v2 Max-Pool Verify Union & Zero-Dead-Zone `AutoConf` (`752ade5bfc`, `21d68506d0`, `84218a022a`, `5d6c0fdc6f`):**
  - Extends union-sparse FlashAttention to Native QSA-2048 prefill (`-21.5%` FA op), flattens `(token, head)` WMMA indexing (`+9.2% to +19.1%` at 1M verify widths, cleanly guarded off Mesa RADV `wave64` to retain peak `1.66 to 1.77 TFLOPS` `dec_vec`), adds PHOTON v2 dense verify union (`+66%` Nanbeige 64K, `+29%` Ornith 128K), and prunes low-confidence draft tails across `draft-dflash` and `draft-dflash2`. Lifts `Qwen4-35B` `944K (~1M, 888,249t)` speculative decode to **`33.65 tok/s` (`+71.2%` vs v1.2.5)**, `Ornith 256K` to **`23.62 tok/s` (`2.07x`)**, and `Inkling 246K` to **`20.15 tok/s` (`NVFP4 2.10x`)** with `5/5 + 7747` recall.
- **Shared Mixed-Quant MoE-Pool Scratch Aliasing + `0`-VRAM CPU Lookahead (`c0e3de7a92`) & `DeepSeek-V4.1` `103 GiB` Engram Working-Set Trim (`11d493a14a`):**
  - Aliases mixed-quant MoE prompt scratch onto one shared raw buffer per role with disjoint even/odd ping-pong banks, reclaiming **`+5.19 GiB`** on `GLM-5.3 GSQ-RCO 3.0-bit` (`10.19 peak`, `+35% to +39%`, `64K 6.08`) and **`+6.03 GiB`** on `DeepSeek-V4.1-763B` (`9.31 code / 13.00 peak` bit-exact) while running `0`-VRAM CPU next-layer lookahead by default (`-55.6%` NVMe stall).
  - Periodic 512 MiB `llama_release_mapped_pages()` standby trim on `DeepSeek-V4.1`'s `103 GiB` lazy-mmap Engram table eliminates 32K/64K Windows working-set bloat, unlocking **`DFly2 32K 8.48 tok/s` (`100%` acc)** and **`DSpark 64K (52.6Kt) 7.15 tok/s` (`85.7%` acc, `5/5 + 7747`, `4.43 GiB` free OS RAM flat)**!
- **Fused `RMS_NORM_MUL -> Q8_1_X4` + `ADD_RMS_NORM_PARTIALS` (`25195077d6`):**
  - Dead-F32 elision fuses `RMS_NORM_MUL` directly into `Q8_1_X4` across wave32 (AMDVLK) and wave64 (Mesa RADV) for all LLMs and `llama-voice.cpp`: `OmniVoice Q5_0` norm `-34.5%` / total **`-6.20%`**, `Reverb-TTS Q8_0` main steps **`-6.70%`** (PyTorch FP32 cos `0.999985`), live SER7 Cinema TTFA **`-16.3%`** (`1,048 -> 877 ms`).
- **`HSK>=512` `FA_COOPMAT1`, Universal Draft Compute VRAM Reclaim (`-0.86 to -2.82 GiB`), 3-Tier Draft KV, UMA Pool Fit & 5 Drafter Fixes (`6a18455b70`, `d1ac523c47`, `d2701db843`, `d6f73bdccb`, `9b38f4d654`):**
  - Promotes `HSK>=512` GQA attention to `FA_COOPMAT1` (`Nemotron 32K +121.3%`, **`-2.00 GiB` compute VRAM**), reclaims wasted `ctx_dft`/`ctx_mtp` compute VRAM (`-995 MiB` live RAM on SER7 `-np 2`, new **`192/196 (98.0%)` HA assist-mini record**), auto-tiers compact draft KV to FP16, bounds `DFly2` `ctx_cells` to `O(1)` (`+52.1%` Hy4 32K), adds UMA staging-aware MoE pool fit, and fixes `DeepSeek-V4.1` `DSpark` NaN, `Inkling` `DSpark`, `Qwen3.8` & `GLM` `DSpine`, `MTP` `kv_only`, and `GLM` `DFly2` commit OOM.

## `v1.2.5` (`03557e8be7`, +80 Gated Commits Above `v1.2.4-b13085`) New Modules & Kernel Wins
- **FP16 KV Precision Tail with Pinned Attention Sinks (`4128c0a7b5`, `96a49b1051`, `--kv-tail N`):**
  - Keeps 8 attention-sink cells (`0..7`) plus the most recent `N` tokens (`64..2048`) per stream in an exact FP16 shadow ring on top of any quantized KV cache (`iq4_nl/iq2_nl`, `q8_0`, `q4_0`). Cuts Qwen4 6.5K WikiText-2 NLL in half (`0.8337 -> 0.4652`), recovers 30% of `Qwen3.5-4B` quantized KV PPL gap at `0.0 s` overhead, fixes 2-bit V collapse on `Nanbeige4.3-3B` (`128K` `5/5+7747` in `7.53 GiB`), and lifts SER7 780M 31K `DFlash2` decode **`+44.9% to +51.8%`** (`24.92 -> 37.82 tok/s`) for `+8.1 to +16.0 MiB` RAM.
- **Union-Sparse GQA FlashAttention, 3-Tier Roofline `TOP_K`, Zero-Barrier PHOTON v2 & `vec4` `LIGHTNING_INDEXER` (`23b773a314`, `bdbd99b464`, `e2118a1223`, `33db1d78f0`):**
  - Deduplicates sparse KV block loads across GQA query heads (`fa_sparse_union.comp`, `+40%` FA op, `GQA_TOK=4` on 64 KiB RADV), adds 12+10+10 radix + zero-DRAM LDS tie handling + 1-pass streaming `TOP_K`, eliminates intra-tile barriers in PHOTON v2 + `photon_merge_reduce`, and adds `vec4` Q + FastWCol `LIGHTNING_INDEXER` (`+13% to +39%` prefill, `+22.5%` decode). Drives `Qwen4-35B` `944K (~1M)` real-text prefill to **`499.71 tok/s` (`+40.0%` vs v1.2.3)** and decode to **`22.00 tok/s` (`2.51x`)** with **`5/5 + 7747` exact recall** in `22.48 GiB` total VRAM.
- **Hot Core / Cold MoE Experts Idle Sleep & Fast Wake (`f0a54f56be`, `af94096280`, `da8ea1fbcc`, `9326f07431`, `9a003fa076`, `--sleep-cold-experts`, `--sleep-idle-seconds`):**
  - Releases `11.5 to 13.4 GiB` of cold MoE experts in `60 to 205 ms` when idle while keeping hot dense core + KV warm; wakes in **`1.68 s` on Windows (`NO_BUFFERING + HOST_CACHED` staging, `5.8x` faster than reload)** and **`3.77 to 5.4 s` on Linux RADV (default 2-thread native destroy/pread)**, 100% bit-exact SHA, KV intact.
- **Confidence-Gated Adaptive Thinking + Sub-Second Voice Telemetry (`4af4a02bb8`..`a1108ffd6a`, `--reasoning-auto [tools|all]`, `--thinking-temperature`):**
  - Early-token confidence/entropy probing with PEG trigger-token logprob gate (`0%` false escalations on `[mood:...]` chat), Turn-2 `role==tool` fast-path with error-recovery detection, **nested SSE chunk-0 `reasoning_auto` telemetry** consumed directly by `llama-voice.cpp v0.6.0`, and zero-LM-head `n_predict=0` prefix prewarm (`191/196` `97.4%` HA assist-mini, `0/199` Turn-2 false escalations).
- **Shared Vulkan Audio / Vocoder Acceleration (`03557e8be7`, `2291f00adb`):**
  - `vec4`-kernel `TILE_OUT=128` `CONV_TRANSPOSE_1D` (**`28.4x`** cumulative HiFi-GAN speedup over `v1.2.4` on 890M: `110.58 -> 3.94 ms`; `1.72x` on 780M RADV to `5.49 ms`), 2D tiled LDS `COL2IM_1D` (`3.5x to 28.8x`), and zero-spill wide-BN `64x128 BS=256` INT8 CoopMat1 `MUL_MAT_GATE_UP_SWIGLU` (`2.31x` per layer on `OmniVoice Q5_0`, cutting 12-step synthesis `844.0 -> 720.1 ms` `-14.7%`, `4.52x RT`, bit-exact).
- **Dynamic KV Growth (`--kv-grow`, `--kv-init`), Load-Time LoRA Merge (`--lora-merge`), Looped v3 Sidecar (`--loop-adaptive`), `--shard` Overlay, Compact QSA Indexer & PePITE Vision Pruning:**
  - `-83.4%` Qwen4 / `-90.7%` Nanbeige startup KV across main + `ctx_mtp` + `ctx_dft`; `1.7 s` load-time quant-aware LoRA merge (`+38% to +43%` prefill vs runtime LoRA); `23.9 MB` zero-drift `Adaptive-Looped-Qwen4` v3 sidecar + `HC-Cascade v4.0`; `-37.5%` QSA indexer KV (`-503 to -945 MiB` at 1M); `O(N*D)` PePITE vision pruning.
- **2D L2 Swizzle, Zero-Spill CoopMat1 / NVFP4 / `Q2_K`/`Q3_K`/`IQ2`/`IQ3` Fusions & Production `.akvc` v2 Stability:**
  - 2D L2 swizzle in `mul_mm` (`+54% to +56%` F16/BF16, `+13%` NVFP4), `128x128 BK_STEP=2 BS=256`, dual-LDS NVFP4 `GATE_UP_SWIGLU`, fused `DSV4_HC_PRE_GATED`, `dsv4_hc_post_rms_norm -> Q8_1_X4`, `RMS_NORM_MUL_GATED -> Q8_1_X4`, generalized `CSPLIT` (17 quants), 8-slot LRU reused-graph prepass cache, LCP-primary `.akvc` v2 with corrupt self-heal, 2-slot concurrent prefill+cancel OOM elimination (`16.0 GiB` flat), and CurveK parallel-drafter auto-bypass.

## `v1.2.4-b13085` (`eccb8e21b9`, +22 Commits Above `v1.2.3-b13004`: 9 Engine + 13 Upstream) New Modules & Kernel Wins
- **NVFP4 / `F8_E4M3` Epilogue Weight-Scale Fold & `gather_wide` Unlock (`eccb8e21b9`):**
  - Folds scalar, per-row, per-expert, and per-channel-expert `weight_scale` inside `mul_mm.comp` (`split_k==1`, `!stream_k`, `f32acc`, `-5.96 GB` to `-6.64 GB` DRAM saved per 512-tok prefill) and unlocks `gather_wide` (`T=9..16`) for weight-scaled MoE ops -> **`+11.30%` `512-tok prefill` / `+6.08%` `2K prefill`** on X1 `Flint-v1.1-NVFP4`, **`+14.17%` `512-tok prefill` / `+12.69%` `2K prefill`** on SER7 Linux RADV, **`+4.81%` `2K prefill`** on `Inkling-2-Mini-NVFP4`, **100% bit-exact greedy SHA-256**.
- **Qwen4 QSA `--spec-chain` Fix, `kv_only` Fast-Path & Dead MTP Row Crop (`d36fdc9b24`):**
  - Fixes QSA `blk.40` `--spec-chain` crash (`3/3` bit-exact SHA with `draft-mtp n=3`), extracts `build_qsa_k_store()` + `k_only` `llm_graph_input_kpool` to skip unused attention/MoE on `kv_only` QSA prefills, and crops dead MTP rows before 256-expert MoE (`+1.81%` D-MTP ceil, `5/5 + 7747` on 4K QSA at `39.68 tok/s`).
- **Self-Healing Vulkan Pipeline Cache & `O(1)` `SOLVE_TRI` Compile (`0a418ab25e`):**
  - Bulk `seekg + read`, self-healing `64 MiB` cache cap, debounced atomic `MoveFileExA`/`rename` saves, orphan `.tmp` cleanup, and `O(1)` `SOLVE_TRI` `CompileTask` registration (`65,536` pipelines verified, `0` diffs). Cuts `Qwen4 + DFlash2` startup `-6.07 s`, shrinks cache `73x` (`270 MB + 385 MB .tmp -> 3.55 MiB`, `0` `.tmp`), speeds up cold Turn-1 TTFT `6.7x` (`566.7 ms`, `46.90 tok/s` NEW X1 record) and `11.3x` on D-MTP (`697.6 ms`).
- **PHOTON v2 Convex Hull Sparse Prefill & Lux Zero-Breaker (`0004c0e25c`, `cb4cb8b1fd`):**
  - New `photon_prefill_score.comp` & `photon_prefill_prune.comp` (`sg16/32/64`), exact interval-arithmetic KV block upper bounds + Hopfield centroids (`max(P_hop, P_hull)`), `MASK_OPT_ALL_NEG_INF` pruning into `mask_opt_buf` (zero FA shader edits), FP16 LDS `HSK<=512` support (`F8_E4M3`/`IQ4_NL`/`IQ2_NL`). Speeds up `Flint-v1.1` `221K` prefill `2.23x` (`33.0m -> 14.8m`), `128K` `2.04x`, `Ornith` `64K` `1.56x`, and SER7 `50K` `Flint` `+64.25%` (`462.6 tok/s prefill`, `5/5 + 7747`).
- **Native 2-Bit Gaussian Lloyd-Max KV (`GGML_TYPE_IQ2_NL = 200`, `2.50 b/v`) & Fused `dequant_iq4_nl_transpose` (`308b2f0954`):**
  - `1.85x` lower quant error & `3.67x` lower dot error than `q2_0` with automatic Hadamard rotation, cutting KV VRAM `-78.12%` vs `F16` (`K4/V2`), `+23.1%` 32K prefill, and `5/5 + 7747` recall through `472K`.
- **1M-Context Fast Decode `LIGHTNING_INDEXER` & Direct-Indexed `I32` Sparse `TOP_K_MASK` (`709427b86d`, `0030b40f46`):**
  - WMMA `K@Q^T` + 4-lane vec decode shaders (`3.87x-9.14x`) + zero-copy strided `kpool` + direct `I32` sparse indices (`-2.02 GiB` / `-47.0%` 1M compute VRAM) deliver `20.19 tok/s` (`2.31x`) at `944K (~1M)`, `22.35 tok/s` (`1.75x`) at `472K`, and `22.50 tok/s` (`+33.0%`) at `234K` with full native `top_k=2048`.
- **Async NVMe `.akvc` Writer & Startup `n=1`/Spec Pre-Warm (`4ad84aba19`):**
  - FIFO background writer + immediate HTTP response (`14.1x` lower stall on X1 `961 -> 68 ms`, `214.6x` SER7 restart TTFT at `2.05 GB/s`, clean `SIGTERM`/`CTRL_BREAK` drain with `0` `.tmp`) + startup `n=1` decode pre-warm (`+80.8%` cold Turn-1 `Flint 32K`).
- **13 Cherry-Picked Upstream `ggml-org/llama.cpp` Fixes (`b13004..b13085`):**
  - `#34030`, `#33896`, `#33659`, `#33071`, `#33820`, `#33884`, `#34101`, `#33777`, `#33865`, `#33810`, `#33714`, `#33541`, `#33716`.

## `v1.2.3` (`0426cfe961`, +17 Engine Commits Above `v1.2.2-b12985`) New Modules & Kernel Wins
- **Universal Restart-Persistent Bit-Exact NVMe SSD Prefix Cache (`0426cfe961`: `--cache-disk-dir`, `--cache-disk-mib`, `--cache-disk-min-tokens`):**
  - Crash-safe L2 `.akvc` store inside `server_prompt_cache` (`tools/server/server-slot-sched.{h,cpp}`) saving KV + recurrent checkpoints + speculative draft state atomically via `.tmp -> .akvc` rename, isolated by a strict 64-bit model/KV/context fingerprint and supporting `--cache-ram 0`. Delivers **`153.9x` cold-restart TTFT on 128K Qwen4** (`202.3 s -> 1.31 s`) and **`93.1x`** on brand-new questions on X1 890M, plus **`211.1x` TTFT (`95.4 s -> 0.452 s`, `2.12 GB/s` load, bit-exact SHA)** and **`31.4x`** unseen follow-up (`2/2` needles) after `SIGKILL` on SER7 Linux 780M, and **`28.2x` bit-exact** on Flint-v1.1 32K ISWA.
- **11-Bit LDS-Compacted `TOP_K` Radix Select (`8d5f6a7338`):**
  - Upgrades `topk_radix_select.comp` to 11+11+10-bit radix with early-exit and Pass-1 LDS compaction (`24.8 KiB <= 32 KiB` LDS, cutting passes from `5x` to `2x` reads) and routes `k >= 256` directly to radix select -> **`6.95x` faster Qwen4 `TOP_K`** (`65.4 -> 9.41 ms`, `62.7 GB/s` wire speed) on X1 890M and **`1.13-2.02x` faster** (`534/534` `TOP_K` + `38/38` `TOP_K_MASK` PASS) on SER7 Linux RADV `wave64`.
- **CoopMat1 `16x16x16` WMMA `LIGHTNING_INDEXER` Prefill Kernel (`fd7ab8104f`):**
  - `lightning_indexer_cm1.comp` (`sg32` + `sg64`, `30.3 KiB <= 32 KiB` LDS, `f16`/`q8_0`/`f8_e4m3`) -> **`2.78x` faster at 64K** on X1 890M and **`5.54-7.85x` faster (`3.67 TFLOPS`)** on SER7 RADV `wave64` (`294/294` TBO PASS, eliminates the Linux AMDGPU 2 s ring timeout at `kv=65536 nb=2048`), unlocking `Qwen4` **`128K` `580.1 tok/s prefill`**, **`234K` `547.3 tok/s prefill` / `41.4` DFlash2**, **`472K` `480.7 tok/s prefill`**, and **`944K (~1M)` `357.2 tok/s prefill` (`+78.9%`)**.
- **Native Vulkan `F8_E4M3` FP8 KV Cache & Upstream `#33912` `unit_scales` Fix (`75cab0bc4a`, `85d77da97e`):**
  - Native Vulkan `F8_E4M3` across `SET_ROWS`, `CPY`, `FLASH_ATTN_EXT` (scalar/CM1/CM2/sparse), and `LIGHTNING_INDEXER` (`169/169` Vulkan0+CPU TBO PASS) plus fixes `llama-kv-cache.cpp` `unit_scales` `clear()` zeroing across both CPU and Vulkan (`Qwen4` PPL `7.7066` on 890M / `8.2442` on 780M; `4/4` architectures green).
- **Vulkan & CPU Kernel Fusion Wave (`20d9ccaede`..`d52645b569`):**
  - **AMD `mul_mmq_cm1` load-only A + split scale prefetch** (`58d677b4e1`, `#32919` + `IQ3_S` upgrade): fleet-wide `2K prefill` records (`Qwen3.5-4B` `863.1 +14.7%`, `Ornith` `812.7`/`838.8`, `Flint` `721.1`/`810.0`, `DeepSeek 763B` `73.95 +12.5%`, SER7 `MiniCPM5` `+8.3%`).
  - **Parallel `split_k_reduce K_PARTS=8` (#33267) + `IQ4_NL` scalar MMQ (#31764) (`20d9ccaede`):** `+22.1%` Flint 36K decode and Hadamard `IQ4_NL` KV beating F16 PPL by `-1.6%`.
  - **`Q4_0` KV `dequant_q4_0_transpose` (#30738), exact `op_round` (#33528), Qwen3-Coder empty newline (#33772) (`1b19db73f5`):** `+13.0%` Flint `Q4_0` KV prefill on 890M, `+1.7%` on SER7 780M.
  - **Fused Recurrent & Bias Shaders:** 9-op `GDN_PROLOGUE` (`a2728d336c`, wave32 + wave64, #33868 part 1), 10-op replay `SSM_CONV_HIST` (`d52645b569`, `3.56x`, `-120` dispatches/step, #33868 part 2), `Inkling-2` `REL_BIAS` (`c7ce615bd6`, `2.05x`, #33726), strided F32 `OUT_PROD` (`44fa7db7fe`, #33538), 4-way Qwen4 PLE RAM hot-row cache (`85d77da97e`, #33976), lossless short-ctx QSA indexer bypass (`a274dcac53`, #33873).
  - **MIT CPU AVX2+FMA+F16C GQA Split-KV FlashAttention (`80f9010839`) + CPU FA `mask32`/barrier trim (`0864d96837`, #33960):** `+12.2%` server CPU decode on X1 and `+10.1%` `d2048` / `+14.0%` `d4096` decode on SER7 Zen 4 (`6,228/6,228` CPU FA TBO PASS).
- **Universal Directional Ablation & API Upgrades (`7ed1783ac8`, `84aa5eb212`, `44fa7db7fe`, `a274dcac53`):**
  - Opt-in `--ablate-vector` / `--ablate-vector-scale` / `--ablate-vector-layer-range` (Project Maya GGUF compatible, `2/8 -> 0/8` refusals on SER7 with `3/3` needles preserved), 64-bit detokenize (#33802), Anthropic named `tool_choice` (#33931), Qwen4 `chat_template_kwargs.reasoning_effort`, JSON schema `oneOf`/`anyOf` (#33927), and DFlash `--spec-draft-feature-source` (#33879).

## `v1.2.2-b12985` (`afbad97894`, +7 Engine Commits Above `v1.2.1-b12977`) Modules & Kernel Wins
- **Native Opt-In Vulkan PHOTON-Hopfield (`afbad97894`: `#8511` QSA Residual + `#8510` Dense-KV Routing):** Clean-room MIT implementation adding 5 GLSL compute shaders (`wave16`/`32`/`64` safe, zero overhead when OFF):
  - **QSA Residual (`--qsa-photon`, `--qsa-photon-topk N`):** Hopfield-weighted tail recovery for sparse QSA (`Qwen4-35B-A3B`) -> **`+11.5%` Q8_0 12.2K pp (`532.9`)** on X1 890M (`3/3` needles, exact D-MTP parity) and **`+13.1%` Q8_0 pp (`387.6`) / `+9.2 to 12.4%` DFlash2 tg (`35.91 to 36.96`)** on SER7 780M (`51/51` needles, bit-exact SHA).
  - **Dense-KV Routing (`--photon-open R`):** Block-max key-norm + Hopfield summary selection -> **`1.59x` F16 (`16.92`) / `1.47x` Q8_0 (`17.36`)** @ 28K on X1 890M (`Qwen3-4B`, `36/36` needles, `EXACT_MATCH` @ `1.0`, `0%` pp overhead) and **`1.30 to 1.36x` F16 (`18.15 to 19.05`)** on SER7 780M (`MiniCPM5-2B`, `36/36` needles, `12/12` zero-contamination multi-slot).
- **Native Vulkan `D-MTP` Cascade + Long-Context Unified-KV Fix (`2974aac066`, `ef0958f2d1`):** Native Vulkan `D-MTP` drafter with fixed `>4K` unified KV alignment, multi-chunk prefill (`-b`), and idle-slot sync -> `Qwen4-35B-A3B UD-IQ3_S` **`64.70 tok/s` @ `10.2K` warm ctx (`95.5%` acc, `2.0x` DFlash2, `6/6` bit-exact)** and **`72.44` ceil / `41.56` long / `41.13` coding**.
- **`--temp-think` & `--spec-prompt-copy` (`2974aac066`):** Independent sampling temperature for `<think>` reasoning spans (`--temp-think`) and zero-cost n-gram prompt-copy speculation (`--spec-prompt-copy`).
- **Wave 1: Expert-Grouped `MUL_MAT_ID_PACKED` + `ARIFI_SUBROW` + Fused `idp_gu` (`96507037ca`):** Packs expert-sorted rows and fuses MoE `gate+up` packed dispatch -> all-time server `2K prefill` records across 7 models (`Qwen4 604.66 +14.4%`, `Flint NVFP4 708.78 +9.8%`, `Flint Q4_K_M 793.48 +11.2%`, `Ornith 777.32/785.99`, `Inkling 383.91`, `Qwen3.5-4B 752.41`) and `GLM-5.3` `9.14` DF2 coding (`+47.7%`) / `9.13` DSpine2 coding.
- **Wave 2A (`5efed8afc3`) + Wave 2D (`e8ccb73167`) + Automatic `!is_radv` Guards (`6315db706b`):** Enables `Q5_K`/`Q6_K` INT8-CM1 on RDNA3 AMDVLK and `128x128` F32 long-K tiles (`m ∈ (32, 64]`), automatically gated off on Linux Mesa RADV `wave64` (`8,167/8,167` SER7 TBO PASS, `0` resets, `0` env vars).

## `v1.2.1-b12977` (`1300160af8`, +32 Commits Above `v1.2.0-b12944`) Modules & Kernel Wins
- **Post-HC-Mix `next_layer_mix` Capture for Causal `Qwen4-35B-A3B` `DFlash2` (`83e8fbe1ee`):** Adds `llama_set_embeddings_layer_inp_next_mix()` (driven by `dflash.target_hidden_reduction` / `dflash.attention.causal`), capturing `attn_mix.cur` instead of `hc_stream_mean` for `Qwen4-35B-A3B` while preserving `stream_mean` for `Flash-Next` and removing 5 `hc_stream_mean` dispatches per pass -> `Qwen4 + DFlash2` **`44.59` peak / `43.88` sweep coding (`+49.0%`)**, **`43.94` / `43.23` long (`+59.3%`)**, **`82.90` / `80.47` ceil (`100%` acc)**; `Looped-Qwen4 v4 + DFlash2` coding **`+58.0%` (`31.89 tok/s`)**.
- **Wave 5C: FP16-WMMA `MUL_MAT_ID` `BM=128, BN=64, BS=256` Medium Tile (`73c66c22a5`):** Doubles B-tile reuse and halves workgroups + NVFP4/IQ LUT inits inside 32 KB LDS (4 waves/CU) -> `Flint_NVFP4 2K prefill` **`+5.36%` (`816.92 tok/s`)**, `Inkling_IQ3S 2K prefill` **`+4.65%` (`426.65`)**, `Inkling_Ora 2K prefill` **`+4.35%` (`420.15`)**.
- **Wave 5B: Zero-Copy `Inkling2` `depth_mix` `[d,T,Q]` + Prefill `loop_ctrl` + Prefill `SIGMOID_MUL` Keep + RADV ACO Unroll (`6b8070c2a8`, `1300160af8`):** Eliminates `200x CONT` per pass (`0x CONT` on `2K prefill`), adds `INKLING2_LOOP_CTRL_NORM`/`APPLY`, keeps prefill `{SIGMOID, MUL}` (`>= 65536` elems), and unrolls `MAX_ROWS` in `ARIFI_VEC4` `inkling2_depth_mix.comp` for Mesa RADV ACO VGPR promotion -> `Inkling 2K prefill +11.1%..+12.2%` (`+16%..+17%` stacked w/ W5C).
- **Wave 5A: `HSK>=512` `FA_COOPMAT1` in 32 KB LDS via `sfsh` PV Staging (`109b0a2c97`) + `FA_SCALAR d_split` (`d896aead42`):** `Nemotron/Gemma4 E4B` `pp2048_d4k_q8` **`+32.56%`**, `DFlash` ceiling **`62.82 tok/s` (`+35.5%`)**, `F16 64-tok decode` **`24.90 tok/s` (`+6.3%`)**.
- **Waves 4B to 4E: Cross-Model Fusions (`70c0f7d920`..`f053fecdb0`):** Zero-transpose `SSM_CONV_CONCAT`, `RMS_NORM_MUL_GATED`, dual-output `HC_POST_GATE_RMS_NORM_MUL`, GDN `RMS_NORM_SCALE`, and `SHEXP_GATE_ADD(2)`.
- **Native `Loop4-HC v3.0` Zero-LoRA Depth-AttnRes + `--loop-prompt-split` (`5e539b3431`) + `--loop-think-only` (`d836308da9`):** Full native Vulkan support for `0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B` (`+8.4%..+10.5%` prefill with `--loop-prompt-split`) and `--loop-think-only` (`+47.2%` plain, `exact=True`).
- **Waves 1 to 3 Core Wins:** Long-ctx `FA_SCALAR MMQ` (`7fb130c839`, `b98846ff51`, `Flint 32K +17.0%`), `ARIFI_SUBROW` F32 `Q6_K`/`Q4_K` MMID (`4a1c9f9d9e`, `1.64x` `Ornith Q6_K down_proj`), MoE `gate+up+SwiGLU` (`f0cac0aa14`), `TOPK_MOE_SIGMOID_NORM` (`0b31bd2fe2`, `-68%` router), `IQ2_XS` DP4A MMVQ (`3e9db71a5f`, `2aa5621256`), early last-layer token crop (`122069ef82`, `e69dbb5331`), plus 10 upstream PR ports (`#33702`, `#33778`, `#32957`, `#33683`, `#33705`, `#33701`, `#33734`, `#29143`, `#33800`, `#33786`).

## `v1.2.0` (`b12944`, `33f0412ec5`) Modules & Kernel Wins
- **Cross-Model `MOE_WEIGHTED_SUM` Vulkan Fusion (`moe_weighted_sum.comp`, `T >= 16`):** Fuses `MUL + K*VIEW + (K-1)*ADD` with `precise` IEEE-754 accumulation (`T >= 16`), yielding `+11.4% to 20.9%` MoE prefill on Linux RADV `wave64` while keeping `T=1` decode & `T=2..15` speculative verify (`DFlash2`/`DSpark`/`DFly2`/`MTP`) on peak `MUL_MAT_ID_MUL + MULTI_ADD` paths (`+2.6% to 13.3%` SER7 decode recovery, `+1.15%` X1 Flint decode).
- **Non-CoopMat2 `F32` Small-Tile Occupancy:** Steps down under-filled `F32` `MUL_MAT` (`<= 2/3` CUs, e.g. 256-expert MoE router `m=256 n=512 k=2048`) to `64x64` (`+14.9%` on `Qwen4-35B-A3B`, `+7.6%` on `Ornith-1.5`, zero quantized matmul regressions).
- **`Flint-v1.1` `[TAG_MOE_AMAX_SCALE]` Power-of-2 Weight Fold + 10-Op Fused Vulkan Shader (`amax_scale_f16.comp`):** Saves `1.16 GB`/batch (`MUL 31.10 -> 0.14 ms`) -> X1 `630.3 2K prefill / 41.34 64-tok decode / 36K 359.2 tok/s prefill 3/3 needles`, SER7 `540.0 2K prefill peak / 28.41 64-tok decode`, `5/5 TOKENS_EXACT`.
- **3-Op `HC_POST_GATE` Fusion (`{SIGMOID, SCALE, DSV4_HC_POST}`):** Reuses `dsv4_hc_post.comp` (`-160` dispatches/tok on `Qwen4-35B-A3B`, `-192` on `Flash-Next`, `-288` on `Looped-Qwen4 T=3`).
- **Native Vulkan `Looped-Qwen4-35B-A3B` Open-Channel `v4` (`delta_rms_match` + Sparse QSA Mixers):** `mlx_serve_looped_qwen4_exp_v1` loader (`22.8 MB` adapter, `T=3` / `72` virtual layers) composable with `DFlash2 Q8_0` (`40.88` ceil / `20.41` code, `18K` `3/3` needles): completing **4/4 native Vulkan Looped models**.
- **`DeepSeek-V4.1-Flash` Built-In Hyperflare Warm Profile (`llama-moe-profile-dsv41f.inc`) + Wide-MoE `CPU_AHEAD` (`K=6`):** Zero-env Apache-2.0 uniform-slot warm profile (`+9.0%` pp, `+7.3%` tg, `-39.4%` pool stall).
- **Wave 1 Kernels:** `IQ1_S`/`IQ1_M` `IQ_NO_SHMEM` (`2.76x` `MUL_MAT_ID`), quantized sparse FA `min_ratio=2` (`Qwen4 50K` **`421.34 tok/s`**), branchless sparse compact bitmask (`6,008/6,008` `FLASH_ATTN_EXT` PASS).

---

## Module 1: Portable `ggml-vulkan` RDNA 3.5 / iGPU Kernel Suite
- **Files:**
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml-vulkan-buffers.cpp`, `ggml-vulkan-common.h`, `ggml-vulkan-push-constants.h`, `ggml-vulkan-types.h`
  - `ggml/src/ggml-vulkan/vulkan-shaders/`: `mul_mat_vec.comp`, `mul_mat_vec_base.glsl`, `mul_mat_vec_iface.glsl`, `mul_mat_vecq.comp`, `mul_mat_vecq_funcs.glsl`, `mul_mat_vec_q6_k.comp`, `mul_mat_vec_q5_k.comp`, `mul_mat_vec_iq2_s.comp`, `mul_mat_vec_iq2_xxs.comp`, `mul_mat_vec_iq3_s.comp`, `mul_mat_vec_iq3_xxs.comp`, `mul_mat_vec_iq4_xs.comp`, `mul_mm.comp`, `mul_mm_funcs.glsl`, `mul_mmq_cm1.comp`, `mul_mmq_cm1_funcs.glsl`, `soft_max_short.comp`, `sum_rows_short.comp`, `rms_norm_partials.comp`, `gated_delta_net.comp`, `count_experts.comp`, `dequant_funcs.glsl`, `types.glsl`, `vulkan-shaders-gen.cpp`
- **Key Wins:**
  - **PR #33488** (upstream candidate): Uniform `mul_mat_vecq` trip count across subgroup -> Ornith Plain `31.98 tok/s`, Q27 Plain `4.69 tok/s` (`98.5%` DDR5 BW).
  - **PR #32528** (upstream AMD CoopMat1): `mul_mmq_cm1` `uvec4` LDS + magic bias -> Ornith plain `2K prefill` `721.5 -> 739.4 tok/s` (`749.0` peak, `+2.49%`), Flash-Next `253.5 tok/s` (`257.9` peak).
  - **PR #33197 / #32915** (upstream): Short-row `soft_max_short` / `sum_rows_short` + 28 KiB IQ grid SSBO.
  - **Q6_K / IQ2 / IQ3 / Q8_0 / BF16-WMMA / MMID-indirect:** Depth-2 ring-pipelined `IQ2_XXS`/`IQ2_S`, 4-row B-hoist + A-load-ahead (`Q6_K`, `IQ3_XXS`), `BN=32` `MUL_MAT_ID` expert gather, `BF16` FP16-WMMA, `GDN_BANK` fusion for in-place recurrent state views, row-stable `ADD -> RMS_NORM` partials across verify widths (`arifi-mmv-width` 0 RED).
- **Rebase Note:** Check whether upstream has merged `#33488`, `#32528`, `#33197`, `#32915`, `#33373`. Drop any merged upstream hunk cleanly; preserve all ArifiLabs Q6_K/IQ2/IQ3/MMID/WMMA shader improvements.

## Module 2: Automatic NVMe-to-Vulkan MoE Expert Pool + Lazy Engram
- **Files:**
  - `src/llama-moe-pool.h`, `src/llama-moe-pool.cpp`, `src/llama-moe-disk.h`, `src/llama-moe-profile-glm53f.inc`
  - `ggml/src/ggml-backend-moe-cache.h`, `ggml/src/ggml-backend.cpp`
  - `src/llama-model-loader.cpp`, `src/llama-model-loader.h`, `src/llama-model.cpp`, `src/llama-mmap.cpp`, `src/llama-mmap.h`
- **Key Wins:**
  - **`arifi_auto_moe_pool`:** Automatically engages whenever an MoE model exceeds free Vulkan VRAM (zero manual env vars needed).
  - **SLRU hot-slot eviction + direct NVMe no-bounce batch I/O + async Vulkan `transfer_queue` ping-pong prompt scratch + manual NVMe `mmap` safety guard.**
  - **Lazy `f8_e4m3` Engram Fix (`llama-model-loader.cpp`):** Excludes `TENSOR_READ_LAZY` `GET_ROWS` tables from VRAM budget and post-load matmul `.scale` checks: enables **763B DeepSeek-V4.1-Flash-1017** (`128.7 GiB` NVMe MoE + `103.0 GiB` lazy Engram) and **220B Tencent Hy4-Flash** (`49.3 GiB` VRAM + `59.0 GiB` lazy Engram) on a single Radeon 890M iGPU.
- **Measured Proof:** GLM 460B Maya `68.7 tok/s` 2K prefill (`11.95x` official), GLM 3.0-bit 109 GB `45.9 tok/s` 2K prefill (`10.4x` Oct), DeepSeek-V4.1-Flash 763B `8.02 tok/s` Plain / `14.12 tok/s` DSpark (`16.13` peak), Hy4-Flash 220B `8.84 tok/s` Plain / `114.5 tok/s` 2K prefill.

## Module 3: World-First Native Vulkan 0-KV `DFly2` (`GLM-5.3-Flash` + `Tencent Hy4-Flash`)
- **Files:**
  - `src/models/dfly2-glm53.cpp`, `src/models/dfly2-hy4.cpp`, `src/models/glm5-next.cpp`, `src/models/hy-v4-flash.cpp`, `src/models/models.h`
  - `src/llama-arch.cpp`, `src/llama-arch.h`, `src/llama-context.cpp`, `src/llama-context.h`, `src/llama-graph.cpp`, `src/llama-graph.h`
  - `common/speculative.cpp`, `common/speculative.h`, `scripts/convert_dfly2_glm53_to_gguf.py`
  - `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn.comp`, `flash_attn_base.glsl`, `flash_attn_cm1.comp`, `flash_attn_cm1_flip.comp`, `flash_attn_split_k_reduce.comp` (Vulkan FA-512)
- **Key Wins:**
  - Single-graph fused zero-extra-KV MLA drafter reusing target's cached KV latents directly (`O(1)` sparse indexer up to 1M context).
  - **GPU-side top-1 softmax confidence gating (`--spec-draft-p-min`):** 20-byte GPU readback per step, zero extra matmuls: `+31.3%` on GLM real coding (`6.20 tok/s`), `98.9%` acceptance on 109 GB NVMe GLM (`8.59 tok/s` warm / `9.51` ceiling).
  - **Tencent Hy4-Flash `hy_v4_next_dfly`:** Reuses Hy4 cached KV layers `[25, 29, 33, 37, 41]` + built-in `dfly_confidence` head -> **`12.31 tok/s` warm coding (`+40%` vs Plain, `74%` acc)** and **`22.24 tok/s` peak ceiling (`2.55x` Plain)**.

## Module 4: `DFlash2` + UBTree Option-A + Exact Expected-Length Bellman DP
- **Files:**
  - `src/models/dflash2.cpp`, `src/models/dflash.cpp`, `common/speculative.cpp`, `common/speculative-adaptive.h`, `tests/test-speculative-adaptive.cpp`
- **Key Wins:**
  - Optional conv + per-depth UBTree scales + **Exact Expected-Accepted-Length Bellman DP**.
  - **Ornith-1.5-35B:** New Real C++20 Coding record **`41.87 tok/s` (`42.34` peak)**, **`44.05` chat**, **`61.38` ceiling**.
  - **Qwen3.8-Flash-Next 125B:** **`27.68` chat (`+38.4%` vs Oct)**, **`23.81` coding**, **`35.37` peak ceiling**.
  - **Qwen3.8-27B Dense:** **`14.01` chat**, **`9.48` coding**, **`20.30` ceiling (`4.40x` Plain)**.

## Module 5: Native `--loop-adapter` + `LoopCD-Hidden`
- **Files:**
  - `src/llama-loop-adapter.h`, `src/llama-loop-adapter.cpp`, `src/models/qwen4exp.cpp`, `common/arg.cpp`, `common/common.h`, `common/common.cpp`
- **Key Wins:**
  - Backend-agnostic zero-shot safetensors recurrent-depth adapter with `F16` (`134 MiB`) and `Q8_0` (`75 MiB`) modes + `LoopCD-Hidden` (`--loop-cd-omega`).
  - **Looped-Flash-Next T=2:** `16.92` coding, `21.40` chat, `26.82` peak ceiling, `173.3` 2K prefill; `T=3` LoopCD raises coding acceptance `63.6% -> 67.5%`.

## Module 6: `Inkling-2-Mini` 5-Op Vulkan Fusions + Banded FA + Native PQSink
- **Files:**
  - `ggml/src/ggml-vulkan/vulkan-shaders/inkling2_situ.comp`, `inkling2_l2_clip.comp`, `inkling2_short_conv.comp`, `inkling2_depth_mix.comp`, `inkling2_loop_ctrl_down.comp`, `inkling2_loop_ctrl_up.comp`
  - `src/models/inkling2.cpp`, `ggml/include/ggml.h`, `ggml/src/ggml.c`
- **Key Wins:**
  - Fuses all 5 Inkling-2 custom op chains + compact 1D banded relative-bias flash attention + native per-query sinks.
  - **Inkling-2-Mini (Ora 2.6bpw):** **`36.14` chat**, **`35.14` long (`+104.8%` vs ungated)**, **`50.58` peak ceiling**, **`337.0` 2K prefill**.

## Module 7: UMA Memory, Pipeline Cache, KV-Zero & OS Power Hygiene
- **Files:**
  - `ggml/src/ggml-vulkan/ggml-vulkan.cpp` (UMA device-local-first `{DL, DL|HV|HC (capped), HV|HC}`, on-disk `VkPipelineCache`, lazy pipeline compile)
  - `src/llama-kv-cache.cpp`, `src/llama-kv-cache.h` (KV-zero freed-cell producer fix)
  - `src/llama-arifi-power.h`, `src/llama-arifi-power.cpp` (Win32 1 ms timer resolution + EcoQoS opt-out; clean no-op on Linux)
  - `common/arifi-profile.h`, `common/arifi-profile.cpp`, `tools/server/server-context.cpp` (upstream `#33373`), `tools/arifi-op-probe/*` (`mmv-width`, `det-probe`, `fa-rowcmp`, `fa-groupcmp`)

## Module 8: Parked Custom Formats (Opt-In, Default OFF)
- **Files:** `ggml/rocmfp4/*`, `ggml/rocmfpx/*`, `ggml/src/ggml-vulkan/vulkan-shaders/dequant_rocmfp4_fast.comp`, `ggml/src/ggml-cpu/*`
- **Status:** Default `OFF` in CMake (custom format CMake flags OFF by default). Kept intact for backward compatibility; not part of the default hot path.
