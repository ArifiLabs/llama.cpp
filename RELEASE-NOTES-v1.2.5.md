# ArifiLabs `llama.cpp v1.2.5`: 500 tok/s at ~1M Context, FP16 KV Tail (`--kv-tail`), 1.68 s Cold-Expert Wake, Adaptive Thinking & 28.4x Shared Voice Kernels

**Release:** `v1.2.5` (**80 gated commits** ahead of `v1.2.4-b13085`, frozen engine `03557e8be7`)
**License:** MIT (built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp))
**Platforms:** Windows x64 Vulkan & Linux x64 Vulkan (portable `GGML_NATIVE=OFF`, running on built-in integrated graphics without a discrete GPU, zero CUDA or ROCm lock-in, zero manual environment variables)
**Companion Release:** Powers **[ArifiLabs/llama-voice.cpp v0.6.0](https://github.com/ArifiLabs/llama-voice.cpp/releases/tag/v0.6.0)** (live now, sharing the exact same `ggml-vulkan` backend)
**Dual-Rig Verified:**
- **Windows 11 (`Minisforum AI X1 Pro-470`, Radeon 890M RDNA 3.5, 96 GB DDR5-5600):** `10,812 / 10,812` Vulkan0 `test-backend-ops` PASS, `test-chat` PASS, `100%` token-for-token Vulkan0 == Pure CPU parity on `Flint-v1.1 NVFP4`, all **12 model families** verified `2K -> 1M` (`5/5 + 7747`), **`0`** GPU resets.
- **Linux (`Beelink SER7 Pro`, Radeon 780M RDNA 3, Mesa `26.3.2-1` RADV `wave64`, 48 GB DDR5):** `582/582` zero-patch GCC Release build, `4,477 / 4,477` Vulkan0 RADV `test-backend-ops` PASS, `test-chat` PASS, `191/196` (`97.4%`) live Home Assistant `assist-mini`, `35/35` native + `35/35` portable `x86-64-v3` `llama-voice.cpp v0.6.0` ctest PASS, **`0`** AMDGPU kernel resets.

---

## Highlights in `v1.2.5`

### 1. Half-a-Thousand `tok/s` Real-Text Prefill at ~1M Context (`5/5 + 7747` Exact Recall in `22.5 GiB` VRAM)
- **Union-Sparse GQA FlashAttention (`fa_sparse_union.comp`):** Deduplicates sparse KV block loads across GQA query heads sharing one KV head (`+40%` FA op speed, `GQA_TOK=4` on 64 KiB Linux RADV).
- **3-Tier Roofline `TOP_K` + Zero-Barrier PHOTON v2 + `vec4` `LIGHTNING_INDEXER`:** 12+10+10 radix select with zero-DRAM LDS tie handling, barrier-free `photon_merge_reduce`, and `+13% to +39%` faster prefill / `+22.5%` faster decode indexer.
- **`Qwen4-35B-A3B` (`Dondon D-Q3_K_S`, `IQ4_NL/IQ2_NL` + `--kv-tail 256`, X1 890M):**
  - **`944K (~1M, 888,236 real tokens)`:** **`357.2 -> 499.71 tok/s` prefill (`+40.0%` vs `v1.2.3`, `+26.3%` vs `v1.2.4`)**, **`8.75 -> 22.00 tok/s` decode (`2.51x`)**, **`5.32 GiB`** 1M KV (`22.48 GiB` total VRAM, fits inside a 32 GB laptop), **`5/5 + 7747` exact recall**.
  - **`472K`:** **`542.55 tok/s` prefill (`+12.9%` vs `v1.2.4`)**, **`23.72 tok/s` decode (`1.86x`)**, `19.01 GiB` total VRAM, **`5/5 + 7747` exact**.
  - **`234K` + `DFlash2 Q8_0`:** **`573.82 tok/s` prefill (`+8.2%`)**, **`40.13 tok/s` decode (`+13.6%`, first `>40 tok/s` at 234K on an iGPU)**, **`5/5 + 7747` exact**.
  - **`128K` `UD-IQ3_S` + `DFlash2`:** **`30.35 -> 45.21 tok/s` decode (`+49.0%`)**, **`5/5 + 7747` exact**.

### 2. Standalone FP16 KV Precision Tail (`--kv-tail N`) & Dynamic KV Growth (`--kv-grow`)
- **`--kv-tail N` (`N` power-of-2 in `64..2048`):** Keeps the 8 attention-sink cells plus the most recent `N` tokens per stream in an exact FP16 shadow ring on top of `iq4_nl/iq2_nl`, `q8_0`, or `q4_0` KV (`0` overhead when off).
  - **SER7 780M Linux 31K live Jarvis (`Dondon Q3_K_S` + `DFlash2` alongside live `voice-unified`):** **`24.92 -> 37.82 tok/s` decode (`+51.8%`)** at `--kv-tail 128` (`+8.1 MiB` RAM) and **`36.12 tok/s` (`+44.9%`)** at `--kv-tail 256` (`+16.0 MiB` RAM) inside `21.90 GiB` combined RAM (`15.0 GiB` free), while holding **`191/196` (`97.4%`)** on Home Assistant `assist-mini` and cutting Turn-2 median latency **`-4.5%` (`950.2 -> 907.7 ms`)**.
  - **Quality recovery:** Cuts `Qwen4` 6.5K WikiText-2 NLL in half (`0.8337 -> 0.4652`), recovers 30% of `Qwen3.5-4B` quantized KV PPL gap at `0.0 s` overhead, and eliminates 2-bit V collapse on `Nanbeige4.3-3B` (unlocking `128K` `5/5 + 7747` in **`7.53 GiB`** total VRAM).
- **`--kv-grow` & `--kv-init`:** Grows KV dynamically on demand across main `ctx`, D-MTP `ctx_mtp`, and speculative `ctx_dft`, cutting startup KV **`-83.4%`** on Qwen4 and **`-90.7%`** on Nanbeige4.3-3B.

### 3. Cold-Expert Idle Sleep/Wake (`--sleep-cold-experts`), Adaptive Thinking Voice Hooks (`--reasoning-auto`) & `--lora-merge`
- **Cold-Expert Sleep & Fast Wake:** Releases `11.5 to 13.4 GiB` of idle MoE expert weights in `60 to 205 ms` while keeping dense layers and KV cache warm; wakes in **`1.68 s` on Windows (`5.8x` faster than cold reload)** and **`3.77 s` on Linux RADV** (default 2-thread wake), 100% bit-exact SHA, KV cache intact.
- **Confidence-Gated Adaptive Thinking + Voice Bridge:** PEG trigger-token logprob gate (`0%` false escalations on `[mood:...]` prose), Turn-2 `role==tool` fast-path with automatic error recovery, **nested SSE chunk-0 `reasoning_auto` telemetry**, and **zero-LM-head `n_predict=0` prefix prewarm** verified directly against `llama-voice.cpp v0.6.0`.
- **Load-Time Quant-Aware LoRA Merge (`--lora-merge`):** Merges LoRA adapters into quantized weights at load (`1.7 s`, zero runtime LoRA overhead, `+38% to +43%` faster 2K prefill on 780M; `omp-v3` drops 32-chunk Qwen4 PPL to **`5.5125`**).
- **Native Looped v3 (`--loop-adaptive`), `--shard` Overlay, Compact QSA Indexer & `.akvc` v2:** Auto-discovers `23.9 MB` `Adaptive-Looped-Qwen4` sidecar, cuts QSA indexer KV `-37.5%` (`-503 to -945 MiB` at 1M), fixes `.akvc` LCP-primary ranking with `AKVC_VERSION=2` corrupt self-heal, eliminates 2-slot concurrent prefill+cancel OOM (`16.0 GiB` flat vs old `36.6 GiB`), and auto-bypasses CurveK for O(1) parallel block drafters.

### 4. 28.4x Faster Shared Vulkan Audio Kernels (Powering `llama-voice.cpp v0.6.0`)
- **`vec4 TILE_OUT=128` `CONV_TRANSPOSE_1D`:** Cuts 4-stage HiFi-GAN vocoder latency **`110.58 -> 3.94 ms` (`28.4x` cumulative speedup over `v1.2.4` on 890M; `9.46 -> 5.49 ms` on 780M RADV)**.
- **2D Tiled LDS `COL2IM_1D` (`3.5x to 28.8x`) & Zero-Spill `64x128 BS=256` INT8 CoopMat1 `MUL_MAT_GATE_UP_SWIGLU`:** Eliminates the `n=276` spill cliff (`1,594 -> 690 us/layer`, **`2.31x`**), cutting full 12-step `OmniVoice Q5_0` synthesis **`844.0 -> 720.1 ms` (`-14.7%`, `4.52x` real-time, bit-exact)** alongside `Reverb-TTS Q8_0` (`279.1 ms`, `12.0x` real-time).
- **Honest 16 GB Laptop LLM + Voice Stack:** `Qwen4-35B Dondon IQ2_XXS` + `DFlash2` (`8.95 GiB` VRAM at 16K, `691.5 tok/s` prefill / `72.45 tok/s` decode, `5/5 + 7747`) + `llama-voice.cpp v0.6.0` (`1.05 GiB`) = **`~10.0 GiB` combined RAM**!

### 5. All 12 Model Families Verified `2K -> 1M` (Zero Quality Loss, Zero Regressions)
- **Frontier Giants Verified at `32K` to `64K` (`5/5 + 7747` exact on X1 890M):**
  - `DeepSeek-V4.1 763B` (`0-KV DFly2-B6`): `8.66` coding / `15.79` peak / `76.50` plain prefill at 2K; **`7.07 tok/s` decode (`89.3%` acc) at 32K**.
  - `GLM-5.3 460B` (`DFlash2 r0831` / `DSpine2` / `DFly2`): **`9.63` coding / `13.75` peak / `79.81` prefill** at 2K; **`6.55 tok/s` decode (`84.1%` acc) at 32K**.
  - `Tencent Hy4-Flash 220B`: `102.14` prefill at 2K; **`54.24` prefill / `6.82` decode at 32K**.
  - `Qwen3.8-Flash-Next 125B`: `255.2` prefill (`+14.7%`), Looped T=2 all-time records on all 5 metrics; **`261.9` prefill / `21.89` decode at 64K**.
- **Daily Drivers & Compact Champions (`2K -> 246K`, `5/5 + 7747` exact):**
  - `Flint-v1.1 NVFP4`: **`866.3 tok/s` 2K prefill (`+20.1%`)**, **100% token-exact Vulkan0 == CPU parity**, `221K` decode **`18.22 tok/s` (`+40.2%`)**.
  - `Ornith-1.5-35B Q4_K_M`: **`971.5 tok/s` 2K prefill (`+19.5%`)**, `109.4` peak, `32K` **`680.1` prefill (`+34.7%`)**, `128K` **`25.52` decode (`+21.7%`)**.
  - `Nanbeige4.3-3B + DFlash2`: **`70.36` n7 peak (`4.2x` vs plain)** in `4.23 GiB`, `32K/64K/128K` exact recall (`7.53 GiB` at 128K).
  - `Inkling-2-Mini`: **`40.12` coding (`+39.3%`)**, NVFP4 WikiText-2 PPL `7.1185` bit-exact, `128K` & `246K` exact recall (`146.8` prefill).
  - `Qwen3.8-27B Dense`: **`186.7` prefill (`+35.0%`)**, `25.14` coding (`+26.5%`), `32K` & `64K` exact recall.
  - `Qwen3.5-4B` (**`1,031.3` 2K prefill**, `64K` `707.1 / 20.41`) & `Nemotron-3.5-Bolt-E4B` (**`1,396.3` 2K prefill**, `32K` `1,014.4`).

---

## Interactive Benchmarks & Full Receipts
- **Interactive Model Lab (`2K -> 1M` curves):** https://arifilabs.com/llama-cpp/
- **Filterable 71-Config Scoreboard (`76/76` H2H wins):** https://arifilabs.com/llama-cpp/benchmarks/
- **Full Technical Report:** [`docs/arifi/PERFORMANCE.md`](https://github.com/ArifiLabs/llama.cpp/blob/main/docs/arifi/PERFORMANCE.md) & [`docs/arifi/WIN-INVENTORY.md`](https://github.com/ArifiLabs/llama.cpp/blob/main/docs/arifi/WIN-INVENTORY.md)
