# ArifiLabs `llama.cpp` — Key Engineering Decisions

Every decision below is backed by settled A/B measurements on the reference AMD Radeon 890M iGPU (Minisforum AI X1 Pro, 96 GB DDR5-5600 UMA, Gen4 NVMe).

1. **Portable `ggml-vulkan` over ROCm/HIP for AMD iGPUs**
   - *Decision:* Standardize 100% on portable `ggml-vulkan` for both Windows (Adrenalin) and Linux (Mesa RADV).
   - *Why:* Zero proprietary driver lock-in, works out-of-the-box on Windows & Linux laptops/mini-PCs, and our tuned Vulkan kernels **beat** both Strata HIP (`+13.1%` Flash-Next pp2k, `+23.8%` chat) and Project Maya HIP (`+28.8%` GLM decode, `+9.5%` pp2k) while delivering the first Windows AMD Vulkan run of 220B Hy4-Flash and 763B DeepSeek-V4.1-Flash.

2. **Automatic NVMe MoE Pool (`arifi_auto_moe_pool`) — Zero Manual Env Vars**
   - *Decision:* Engage NVMe MoE expert streaming automatically whenever `(model_bytes - lazy_engram_bytes) + 4 GiB reserve > free Vulkan VRAM`.
   - *Why:* Users should never have to hand-tune layer splits (`-ngl`) or `mmap` flags to run a 109 GB GLM-5.3 or 231.7 GB DeepSeek-V4.1-Flash on an iGPU.

3. **Linear `DFlash2` + Exact Bellman DP Beats `UBTree` Branching Trees on 890M iGPU**
   - *Decision:* Keep sharp linear `DFlash2` (`incoai` / `1bit-MONSTER`) as default on Qwen3.8-27B and promote Option-A (`LLAMA_DFLASH2_DP=1`, Bellman DP) on `arifi/main` (`41.87` / `42.34` peak coding on Ornith-35B).
   - *Why:* On 890M, `mul_mat_vec_max_cols = 8` creates a steep verify latency cliff (`W=7`: `295 ms` vs `W=16`: `545–705 ms`). High-temperature tree-diversity drafters (`inclusionAI/UBTree`) require discrete-GPU `W=32` parallel verification to win (`9.41` chat linear vs `14.01` `incoai` DFlash2).

4. **`Ora 2.6bpw` Over ISTA `GSQ-RCO IQ2_S` for `Inkling-2-Mini`**
   - *Decision:* Ship `oracomputing/Inkling-2-Mini-Ora-GGUF` (`Ora 2.6bpw`) as our recommended Inkling-2-Mini quant.
   - *Why:* Ora Computing's Dec 2, 2026 evaluation confirmed `Ora 2.6bpw` is `0.5 GB` smaller (`8.4` vs `9.0 GB`), retains higher benchmark accuracy (`97.9%` vs `97.2%`, `+3.9 pp` BFCL single-turn, `+2.05 pp` AIME25), and stays closer to original KL divergence on `94%` of replies — and runs at `36.14` chat / `50.58` ceiling with our 5-op Vulkan fusions.

5. **`Q8_0` Over `Q4_K_M` for `Hy4-Flash` Native 0-KV `DFly2`**
   - *Decision:* Recommend `AngelSlim/Hy4-Flash-GGUF/hy4-flash_dfly_Q8_0.gguf` (`862 MB`).
   - *Why:* Wave 9 A/B proved `Q8_0` beats quantized `Q4_K_M` (`474 MB`) on every axis (`12.31` vs `11.88` warm coding, `22.24` vs `21.73` ceiling) because the 846M drafter already fits trivially in VRAM and higher drafter precision directly lifts acceptance rate.

6. **Park 7 Legacy Custom Weight Formats (Default OFF)**
   - *Decision:* Keep `ROCmFP4/FPX`, `TQ3/TQ4`, `S-X8`, `Escha`, `TurboQuant KV` opt-in (`OFF` by default) rather than maintaining them on the hot path.
   - *Why:* Standard ISTA-DASLab `GSQ-RCO` (`IQ2_XXS`/`IQ2_XS`/`IQ3_S`) and `Ora` quants achieve `97.9%–99.8%` recovery using standard GGUF quant types that stay 100% compatible with upstream `llama.cpp` and our tuned Vulkan kernels.

7. **Radical Benchmark Transparency (Never Mix Prompts)**
   - *Decision:* Every benchmark table separates **Real C++20 Coding**, **Short Chat**, **Long Prose**, **Max Ceiling** (`Count 1..300`, 100% acceptance upper bound), and **2k Prefill (`pp2k`)** with `temperature=0`, `seed=42`, and `TOKENS_EXACT` checks.


8. **100% End-to-End `llama-server` Transparency Policy (`v1.2.2-b12985`)**
   - *Decision:* Every live headline, hero card, README table, and website benchmark card reports **end-to-end `llama-server` HTTP API** measurements (including tokenization, slot management, KV sync, and streaming) with `0` manual env vars — never synthetic `llama-bench` numbers passed off as live server speeds.
   - *Why:* Users run `llama-server`, not synthetic single-prompt microbenchmarks. `llama-bench` remains a great internal kernel A/B profiler, while every public release metric reflects real production serving throughput.

9. **Opt-In Native Vulkan PHOTON-Hopfield (`#8510` Dense + `#8511` QSA) with Zero-Overhead OFF Guarantee**
   - *Decision:* Keep both `--photon-open` (Dense KV hierarchical routing) and `--qsa-photon` / `--qsa-photon-topk` (QSA Hopfield residual) strictly **opt-in** (default OFF) with an exact identity check at `--photon-open 1.0 == stock`.
   - *Why:* Guarantees zero regression and bit-exact stock behavior for every existing workflow while unlocking `1.36–1.59×` 28K dense decode and `+11.5–13.1%` QSA prefill (`51/51` QSA & `36/36` Dense needles) whenever users explicitly enable long-context routing.

10. **Driver-Aware Automatic `!is_radv` Guards over Manual Env Vars (`6315db706b`)**
    - *Decision:* Automatically guard AMDVLK-tuned Wave 2A (`Q5_K`/`Q6_K` INT8-CM1) and Wave 2D (`128×128` F32 `m ∈ (32, 64]`) tiles off on Linux Mesa RADV `wave64`, rather than asking Linux users to export workaround env vars.
    - *Why:* Delivers `8,167/8,167` SER7 Linux Vulkan0 TBO PASS, `0` AMDGPU resets, and automatic `+11.3%` Inkling / `+8.6%` Nemotron gains across both Windows AMDVLK and Linux Mesa RADV from a single portable binary.
