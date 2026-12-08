# ArifiLabs `llama.cpp` — Key Engineering Decisions

Every decision below is backed by settled A/B measurements on the reference AMD Radeon 890M iGPU (Minisforum AI X1 Pro, 96 GB DDR5-5600 UMA, Gen4 NVMe).

1. **Portable `ggml-vulkan` over ROCm/HIP for AMD iGPUs**
   - *Decision:* Standardize 100% on portable `ggml-vulkan` for both Windows (Adrenalin) and Linux (Mesa RADV).
   - *Why:* Zero proprietary driver lock-in, works out-of-the-box on Windows & Linux laptops/mini-PCs, and our tuned Vulkan kernels **beat** both Strata HIP (`+13.1%` Flash-Next 2K prefill, `+23.8%` chat) and Project Maya HIP (`+28.8%` GLM decode, `+9.5%` 2K prefill) while delivering the first Windows AMD Vulkan run of 220B Hy4-Flash and 763B DeepSeek-V4.1-Flash.

2. **Automatic NVMe MoE Pool (`arifi_auto_moe_pool`) — Zero Manual Env Vars**
   - *Decision:* Engage NVMe MoE expert streaming automatically whenever `(model_bytes - lazy_engram_bytes) + 4 GiB reserve > free Vulkan VRAM`.
   - *Why:* Users should never have to hand-tune layer splits (`-ngl`) or `mmap` flags to run a 109 GB GLM-5.3 or 231.7 GB DeepSeek-V4.1-Flash on an iGPU.

3. **Linear `DFlash2` + Exact Bellman DP Beats `UBTree` Branching Trees on 890M iGPU**
   - *Decision:* Keep sharp linear `DFlash2` (`incoai` / `1bit-MONSTER`) as default on Qwen3.8-27B and promote Option-A (`LLAMA_DFLASH2_DP=1`, Bellman DP) on `arifi/main` (`41.87` / `42.34` peak coding on Ornith-35B).
   - *Why:* On 890M, `mul_mat_vec_max_cols = 8` creates a steep verify latency cliff (`W=7`: `295 ms` vs `W=16`: `545–705 ms`). High-temperature tree-diversity drafters (`inclusionAI/UBTree`) require discrete-GPU `W=32` parallel verification to win (`9.41` chat linear vs `14.01` `incoai` DFlash2).

4. **`Ora 2.6bpw` Over ISTA `GSQ-RCO IQ2_S` for `Inkling-2-Mini`**
   - *Decision:* Ship `oracomputing/Inkling-2-Mini-Ora-GGUF` (`Ora 2.6bpw`) as our recommended Inkling-2-Mini quant.
   - *Why:* Ora Computing's Dec 2, 2026 evaluation confirmed `Ora 2.6bpw` is `0.5 GB` smaller (`8.4` vs `9.0 GB`), retains higher benchmark accuracy (`97.9%` vs `97.2%`, `+3.9 tok/s prefill` BFCL single-turn, `+2.05 tok/s prefill` AIME25), and stays closer to original KL divergence on `94%` of replies — and runs at `36.14` chat / `50.58` ceiling with our 5-op Vulkan fusions.

5. **`Q8_0` Over `Q4_K_M` for `Hy4-Flash` Native 0-KV `DFly2`**
   - *Decision:* Recommend `AngelSlim/Hy4-Flash-GGUF/hy4-flash_dfly_Q8_0.gguf` (`862 MB`).
   - *Why:* Wave 9 A/B proved `Q8_0` beats quantized `Q4_K_M` (`474 MB`) on every axis (`12.31` vs `11.88` warm coding, `22.24` vs `21.73` ceiling) because the 846M drafter already fits trivially in VRAM and higher drafter precision directly lifts acceptance rate.

6. **Park 7 Legacy Custom Weight Formats (Default OFF)**
   - *Decision:* Keep `ROCmFP4/FPX`, `TQ3/TQ4`, `S-X8`, `Escha`, `TurboQuant KV` opt-in (`OFF` by default) rather than maintaining them on the hot path.
   - *Why:* Standard ISTA-DASLab `GSQ-RCO` (`IQ2_XXS`/`IQ2_XS`/`IQ3_S`) and `Ora` quants achieve `97.9%–99.8%` recovery using standard GGUF quant types that stay 100% compatible with upstream `llama.cpp` and our tuned Vulkan kernels.

7. **Radical Benchmark Transparency (Never Mix Prompts)**
   - *Decision:* Every benchmark table separates **Real C++20 Coding**, **Short Chat**, **Long Prose**, **Max Ceiling** (`Count 1..300`, 100% acceptance upper bound), and **2k Prefill (`2K prefill`)** with `temperature=0`, `seed=42`, and `TOKENS_EXACT` checks.


8. **100% End-to-End `llama-server` Transparency Policy (`v1.2.2-b12985`)**
   - *Decision:* Every live headline, hero card, README table, and website benchmark card reports **end-to-end `llama-server` HTTP API** measurements (including tokenization, slot management, KV sync, and streaming) with `0` manual env vars — never synthetic `llama-bench` numbers passed off as live server speeds.
   - *Why:* Users run `llama-server`, not synthetic single-prompt microbenchmarks. `llama-bench` remains a great internal kernel A/B profiler, while every public release metric reflects real production serving throughput.

9. **Opt-In Native Vulkan PHOTON-Hopfield (`#8510` Dense + `#8511` QSA) with Zero-Overhead OFF Guarantee**
   - *Decision:* Keep both `--photon-open` (Dense KV hierarchical routing) and `--qsa-photon` / `--qsa-photon-topk` (QSA Hopfield residual) strictly **opt-in** (default OFF) with an exact identity check at `--photon-open 1.0 == stock`.
   - *Why:* Guarantees zero regression and bit-exact stock behavior for every existing workflow while unlocking `1.36–1.59×` 28K dense decode and `+11.5–13.1%` QSA prefill (`51/51` QSA & `36/36` Dense needles) whenever users explicitly enable long-context routing.

10. **Driver-Aware Automatic `!is_radv` Guards over Manual Env Vars (`6315db706b`)**
    - *Decision:* Automatically guard AMDVLK-tuned Wave 2A (`Q5_K`/`Q6_K` INT8-CM1) and Wave 2D (`128×128` F32 `m ∈ (32, 64]`) tiles off on Linux Mesa RADV `wave64`, rather than asking Linux users to export workaround env vars.
    - *Why:* Delivers `16,733/16,733` SER7 Linux Vulkan0 + CPU TBO PASS, `0` AMDGPU resets, and automatic gains across both Windows AMDVLK and Linux Mesa RADV from a single portable binary.

11. **Crash-Safe Persistent NVMe Prefix Cache (`.akvc`) with 64-Bit Fingerprint Isolation (`0426cfe961`)**
    - *Decision:* Persist complete `server_prompt_cache` slots (KV + recurrent checkpoints + speculative state) to `--cache-disk-dir` via atomic `.tmp -> .akvc` rename and strict 64-bit model/KV/context fingerprint keys, supporting `--cache-ram 0`.
    - *Why:* Eliminates multi-minute cold prefill waits across reboots and `SIGKILL` crashes (`153.9×` TTFT on 128K X1 890M; `211.1×` TTFT at `2.12 GB/s` on 32K SER7 780M, 100% bit-exact SHA) while preventing cross-model or KV-quant corruption.

12. **Native Vulkan `F8_E4M3` KV Cache & `unit_scales clear()` Producer Fix (`75cab0bc4a`)**
    - *Decision:* Implement full Vulkan `F8_E4M3` support across `SET_ROWS`, `CPY`, `FLASH_ATTN_EXT`, and `LIGHTNING_INDEXER`, and fix upstream `#33912`'s silent `unit_scales` zeroing on KV `clear()`.
    - *Why:* Closes the gap where `-ctk f8_e4m3 -ctv f8_e4m3` aborted on Vulkan (`169/169` Vulkan0+CPU TBO PASS, `Qwen4` PPL `7.7066` on 890M / `8.2442` on 780M, `4/4` architectures green).

13. **Dual-Subgroup (`sg32` + `sg64`) CoopMat1 `16×16×16` WMMA `LIGHTNING_INDEXER` (`fd7ab8104f`)**
    - *Decision:* Replace the scalar prefill lightning indexer with a 30.3 KiB LDS cooperative-matrix kernel supporting both AMDVLK `wave32` and Mesa RADV `wave64`.
    - *Why:* Delivers `2.78×` at 64K on X1 890M and `5.54-7.85×` (`3.67 TFLOPS`) on SER7 RADV `wave64` while eliminating the Linux AMDGPU 2 s compute-ring watchdog timeout at `kv=65536 nb=2048` (`>2.4 s -> 302 ms`).

14. **11-Bit LDS-Compacted `TOP_K` Radix Select Routing `k >= 256` (`8d5f6a7338`)**
    - *Decision:* Move from 4-pass 8-bit (`5×` reads) to 11+11+10-bit LDS-compacted radix select (`24.8 KiB` LDS, `2×` reads) and route `k >= 256` to radix select.
    - *Why:* Speeds up Qwen4 `TOP_K` `6.95×` (`65.4 -> 9.41 ms`, `62.7 GB/s` wire speed) on X1 and `1.13-2.02×` across `9/9` large `k=2048` shapes on SER7 RADV `wave64` (`534/534` `TOP_K` + `38/38` `TOP_K_MASK` PASS).

15. **Native 2-Bit Gaussian Lloyd-Max KV (`IQ2_NL`) Paired with `IQ4_NL` Keys (`308b2f0954`)**
    - *Decision:* Ship native `GGML_TYPE_IQ2_NL` (`2.50 b/v`) with automatic Hadamard rotation and fused `dequant_iq4_nl_transpose` instead of uniform 2-bit KV quantization.
    - *Why:* Cuts KV VRAM `-78.12%` vs `F16` (`K4/V2`) with `1.85x` lower quant error and `3.67x` lower dot error than `q2_0`, holding `5/5 + 7747` recall from `32K` to `472K` and character-for-character F16 parity on 32K SER7 Flint.

16. **PHOTON v2 Convex Hull Sparse Prefill via `mask_opt_buf` (`0004c0e25c`, `cb4cb8b1fd`)**
    - *Decision:* Compute exact interval-arithmetic KV block bounds in Pass 1 and punch `MASK_OPT_ALL_NEG_INF` into `mask_opt_buf` rather than forking every FlashAttention shader.
    - *Why:* Delivers `2.04x-2.23x` faster `128K-221K` prefill on X1 and `+64.25%` on SER7 `50K` with zero FlashAttention shader edits and `5/5 + 7747` exact recall.

17. **NVFP4 `weight_scale` Epilogue Fold in `mul_mm` Only; Reject `T=1` `MUL_MAT_ADD` Serialization (`eccb8e21b9`)**
    - *Decision:* Fold `weight_scale` into `mul_mm.comp` (`T > 1`) and unlock `gather_wide` (`T=9..16`), while rejecting `T=1` `MUL_MAT_ADD` / `MUL_MAT_ID_MUL` fusion on NVFP4.
    - *Why:* `mul_mm` fold saves `6+ GB` DRAM per prefill (`+11.30%` X1 / `+14.17%` SER7 `512-tok prefill`, `100%` bit-exact SHA-256), whereas `T=1` fusion serialized `shared_expert_down` behind MoE `down_proj` (`-0.61%` to `-1.34%` on `Flint 64-tok decode`) and was cleanly discarded.

18. **Self-Healing `64 MiB` Vulkan Pipeline Cache + Atomic Save + FIFO Async NVMe `.akvc` (`0a418ab25e`, `4ad84aba19`)**
    - *Decision:* Cap Vulkan pipeline cache at `64 MiB` with bulk I/O, debounced atomic `MoveFileExA`/`rename` saves, and orphan `.tmp` cleanup, and move `.akvc` disk saves onto a FIFO background thread.
    - *Why:* Eliminates `270 MB + 385 MB .tmp` cache bloat (`-> 3.55 MiB`, `-6.07 s` startup, `6.7x-11.3x` faster cold Turn-1 TTFT) and cuts NVMe end-of-request stalls `14.1x` (`961 -> 68 ms`) with clean `SIGTERM`/`CTRL_BREAK` draining.


15. **Strictly Opt-In External Directional Ablation (`--ablate-vector`, `7ed1783ac8`)**
    - *Decision:* Support Project Maya GGUF refusal-direction vectors only when explicitly passed on the CLI, with zero baked vectors and zero overhead when omitted.
    - *Why:* Gives local researchers reversible, inspectable control (`2/8 -> 0/8` refusals on SER7 with `3/3` needles preserved and `-1.0%` decode delta) without shipping modified weights or touching default outputs.
