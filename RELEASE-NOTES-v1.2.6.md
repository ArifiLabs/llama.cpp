# ArifiLabs `llama.cpp v1.2.6`: 33.65 tok/s Speculative Decode at ~1M Context (+71%), 763B at 64K Context, GLM-5.3 3.0-bit 10.19 tok/s, Up to -2.82 GiB VRAM Reclaimed & SER7 RADV + Voice Speedups

**Release:** `v1.2.6-b13122` (**12 gated engine commits** ahead of `v1.2.5-b13109`, verified across **193 full-spectrum `2K -> 1M` cells** across all **12 model families** and **7 drafter architectures**)
**License:** MIT (built on [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp))
**Platforms:** Windows x64 Vulkan & Linux x64 Vulkan (portable `GGML_NATIVE=OFF`, running on built-in integrated graphics without a discrete GPU, zero CUDA or ROCm lock-in, zero manual environment variables)
**Companion Release:** Powers **[ArifiLabs/llama-voice.cpp v0.6.0](https://github.com/ArifiLabs/llama-voice.cpp/releases/tag/v0.6.0)** (sharing the exact same `ggml-vulkan` backend)
**Dual-Rig Verified:**
- **Windows 11 (`Minisforum AI X1 Pro-470`, Radeon 890M RDNA 3.5, 96 GB DDR5-5600):** `3,835 / 3,835` Vulkan0 `test-backend-ops` PASS, `test-chat` PASS, **`193 / 193`** full-spectrum `2K -> 944K` (~1M) cells across all **12 model families** (`0` errors, `5/5 + 7747` recall), **`0`** GPU resets.
- **Linux (`Beelink SER7 Pro`, Radeon 780M RDNA 3, Mesa `26.3.2-1` RADV `wave64`, 48 GB DDR5):** `421/421` clean zero-patch GCC 16.2.1 Release build (`0` new warnings), `2,615 / 2,615` Vulkan0 RADV `test-backend-ops` PASS, `test-chat` PASS, **new all-time record `192/196 (98.0%)`** live Home Assistant `assist-mini` (`0%` false escalations), `40/40` native + `40/40` portable `x86-64-v3` `llama-voice.cpp` ctests PASS, **`0`** AMDGPU kernel resets.

---

## Highlights in `v1.2.6-b13122`

### 1. ~1M-Context Speculative Decode Breakthrough (`33.65 tok/s` at `888,249` Real Tokens, `5/5 + 7747`)
- **QSA-2048 Union-Sparse Prefill (`HT=6144` + Exact Parallel Rank Merge):** Extends deduplicated union-sparse FlashAttention to Native QSA-2048 prefill (`-21.5%` FA op).
- **`FLAT_TH` Flattened `(token, head)` WMMA `LIGHTNING_INDEXER`:** `+9.2% to +19.1%` faster indexer at 1M verify widths on wave32 AMDVLK, while automatically guarding off Mesa RADV `wave64` to preserve peak `1.66 to 1.77 TFLOPS` `dec_vec` performance (`1.23x to 1.35x` recovery).
- **`Qwen4-35B-A3B` (`2K -> 944K` ~1M, X1 890M, `0` env vars):**
  - `UD-IQ3_S + DFlash2`: `2K` **`50.34 code / 79.76 peak`** -> `64K` `32.10` -> `234K` **`34.54`** -> `472K` **`34.71`** -> **`944K` (`888,249` tokens) `508.95 pp` / `33.65 tok/s` (`+71.2%` vs `v1.2.5` `19.65`, `24.3 GiB` total VRAM, `5/5 + 7747`)**!
  - `GSQ-RCO-IQ3_XXS + DFlash2`: **`472K` `38.50 tok/s` in `17.6 GiB` VRAM** · **`944K` `31.41 tok/s` in `21.1 GiB` VRAM** (`5/5 + 7747`).
  - `Dondon + DFlash2 + PHOTON-512` `944K`: **`572.46 tok/s` prefill** (new all-time ~1M iGPU prefill record, `+15.9%` vs `v1.2.5`), `5/5 + 7747`.
  - `Dondon IQ2_XXS + DFlash2`: `2K` **`643.43 pp / 50.95 code / 85.18 peak`** (`8.26 GiB`) · `234K` **`38.03 tok/s` in `9.90 GiB` VRAM** (`5/5 + 7747`).

### 2. High-Context Decode Cliffs Crushed Across Every Model Family (`3B -> 763B`)
- **`Ornith-1.5-35B` (`Q4_K_M` + `DFlash2` `n15 AutoConf`):** `2K` **`95.06 peak`** (`+18.6%`), `64K` **`33.92`** (`+26.6%`), **`128K` `27.14` (`+137.7%`)**, **`256K` (`206Kt`) `23.62 tok/s`** (**`2.07x` faster at 256K than `v1.2.5` was at 128K!**), plus `MTP n3` `128K` **`31.54 tok/s`** (`5/5 + 7747`).
- **`Nemotron-3.5-Bolt-E4B` (`HSK>=512` `FA_COOPMAT1`):** Reclaims **`-2.00 GiB` compute VRAM (`3.37 GiB` total)**, jumps `32K Dense` **`+121.3%` (`32.79 tok/s`)**, holds `64K` flat at **`32.60 tok/s`** (`0%` drop!), and hits **`128K` `717.2 pp / 23.97 tok/s` (`4.30 GiB`)** on `Q4_K_M + DFlash` (`5/5 + 7747`).
- **`Inkling-2-Mini` (`-1.43 GiB` VRAM Reclaimed):** `GSQ-RCO-IQ3_S + DFlash2` hits `32K` **`34.71`**, `64K` **`28.57`**, `128K` **`25.17`**, **`246K` (`217Kt`) `20.15 tok/s` in `13.1 GiB` VRAM** (`NVFP4` **`2.10x`** faster at `246K`); `Ora + DSpark` fixed -> `32K` **`35.77 tok/s`** (`5/5 + 7747`).
- **`Qwen3.8-27B Dense`:** `DSpine` crash fixed -> `2K` **`40.96 peak`**, `64K` **`18.23 tok/s` (`4.4x` Plain)**, **`128K` `12.56 tok/s`** (`UD-Q4_K_XL + MTP` `64K` `11.20`, `99.7%` retention, bit-exact SHA).
- **`Flint-v1.1` (`128K` `24.00` `NVFP4`, `64K` `27.69` Uncensored LoRA)**, **`Qwen3.5-4B` (`2K` `53.84` `MTP-adaptive`, `64K` `39.96`, `128K` `30.83` `100%` acc)**, **`Nanbeige4.3-3B` (`64K` `21.57` `+38.6%`, `128K` `16.03` `+90.6%`)**, all `5/5 + 7747`.

### 3. Frontier Giants (`125B -> 763B`): `+5.2 to +6.5 GiB` Shared Mixed-Quant MoE Pool & `103 GiB` Engram Trim
- **Shared Mixed-Quant MoE-Pool Scratch Aliasing + `0`-VRAM CPU Lookahead (`c0e3de7a92`):** Aliases per-quant prompt scratch buffers onto one shared raw buffer per role with disjoint even/odd ping-pong banks, reclaiming **`+5.19 GiB`** on `GLM-5.3 GSQ-RCO 3.0-bit` and **`+6.03 GiB`** on `DeepSeek-V4.1-763B` straight into resident expert pool slots while running `0`-VRAM CPU next-layer lookahead by default (`-55.6%` NVMe wait, 100% bit-exact!).
  - **`GLM-5.3-460B` `GSQ-RCO 3.0-bit` (`109.4 GB` NVMe):** First **`>10 tok/s` (`10.19 peak`, `+35% to +39%`)**, `32K` **`6.19`**, **`64K` `6.08 tok/s` (`5/5 + 7747`)**!
  - **`GLM-5.3-460B` `Maya-S-v2`:** `DFlash2 (n=5)` **`9.05 code / 9.78 long / 12.22 peak`** · `0-KV DFly2 64K` **`7.10 tok/s`** · `Plain 2K` **`113.54 pp`**.
- **`DeepSeek-V4.1-763B` `103 GiB` Engram Working-Set Trim (`11d493a14a`) & `DSpark` NaN Fix:** Periodically releases read-only mapped Engram pages to OS standby (`512 MiB` budget) before ubatch prefetch, eliminating `13+ GiB` Windows working-set bloat at `32K/64K`:
  - **`DSpark 2K`:** `44.04 pp` / **`9.31 code` / `13.00 peak`** (bit-exact with Plain `49.23 pp / 6.34`)
  - **`DFly2 32K` (`26.7Kt`):** **`31.46 pp` / `8.48 tok/s` (`100.0%` acc, `5/5 + 7747`)**
  - **`DSpark 64K` (`52.6Kt`):** **`21.36 pp` / `7.15 tok/s` (`85.7%` acc, `5/5 + 7747`, `4.43 GiB` free OS RAM flat!)**
- **`Qwen3.8-Flash-Next 125B` (`128K` `258.5 pp / 25.43 tok/s`, `64K` `30.99`, `MTP 64K` `25.92`)** & **`Hy4-Flash-220B` (`O(1)` `DFly2` `32K` `10.37` `+52.1%`, `64K` `8.39 tok/s`)**, all `5/5 + 7747`.

### 4. Fused `RMS_NORM_MUL -> Q8_1_X4`, `-985 MiB` to `-2.82 GiB` VRAM Reclaim & SER7 Linux RADV + Voice Wins
- **Dead-F32 Elision `RMS_NORM_MUL -> Q8_1_X4` (`25195077d6`):** Works across wave32 (AMDVLK) and wave64 (Mesa RADV) for all standard LLMs and `llama-voice.cpp`.
- **Universal Speculative Compute VRAM Reclaim (`-0.86 to -2.82 GiB`) + 3-Tier Size-Aware Draft KV:** Cuts live SER7 `-np 2` RAM by **`-995 MiB`** (`18.42 -> 17.45 GiB` boot; `21.00 GiB` combined LLM + live `voice-unified` at 31K with `16.8 GiB` free!).
- **SER7 Live Jarvis & `llama-voice.cpp` (`0` env vars, `0` resets):**
  - **196-task HA `assist-mini`:** **`192/196 (98.0%)`** new all-time record (`0` real failures, `0%` false escalations, `-22.9%` median turn latency `1,855 -> 1,431 ms`); `31K` warm decode **`32.22 tok/s` (`+26.0%`)**, bit-exact SHA.
  - **`llama-voice.cpp` (`40/40` native + portable ctests):** `OmniVoice Q5_0` norm `-34.5%` / total **`-6.20%`** (WeSpeaker `0.7485 -> 0.7734`, `0.00%` STT WER), `Reverb-TTS Q8_0` main steps **`-6.70%`** (PyTorch FP32 cos `0.999985`), `Qwen3-TTS-12Hz` `+2.4%`, live Cinema TTFA **`1,048 -> 877 ms (-16.3%)`**.

---

## Interactive Benchmarks & Full Receipts
- **Interactive Model Lab (`2K -> 1M` curves & 35 Engine Capabilities):** https://arifilabs.com/llama-cpp/
- **Filterable Full-Spectrum Scoreboard (`193` cells, `12` families, `76/76` H2H wins):** https://arifilabs.com/llama-cpp/benchmarks/
- **Full Technical Report:** [`docs/arifi/PERFORMANCE.md`](https://github.com/ArifiLabs/llama.cpp/blob/main/docs/arifi/PERFORMANCE.md) & [`docs/arifi/WIN-INVENTORY.md`](https://github.com/ArifiLabs/llama.cpp/blob/main/docs/arifi/WIN-INVENTORY.md)
