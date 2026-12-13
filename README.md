<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-hero.png" alt="ArifiLabs llama.cpp v1.2.6: 33.65 tok/s Speculative Decode at ~1M Context, 763B at 64K Context, GLM-5.3 3.0-bit 10.19 tok/s, Up to -2.82 GiB VRAM Reclaimed, and All 12 Families Verified 2K to 1M on Built-In GPUs" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml"><img src="https://github.com/ArifiLabs/llama.cpp/actions/workflows/arifi-ci.yml/badge.svg" alt="ArifiLabs CI (Windows + Linux Vulkan)" /></a>
  <a href="https://github.com/ArifiLabs/llama.cpp/releases"><img src="https://img.shields.io/github/v/release/ArifiLabs/llama.cpp?color=ff6a00&label=Release" alt="Release" /></a>
  <img src="https://img.shields.io/badge/Backend-Portable%20Vulkan%20For%20All-0ea5e9" alt="Portable Vulkan For All" />
  <img src="https://img.shields.io/badge/Platforms-Windows%20x64%20%7C%20Linux%20x64-10b981" alt="Windows + Linux" />
  <img src="https://img.shields.io/badge/Benchmarks-193%20Cells%20%7C%2012%20Families%20%7C%2076%2F76%20Wins-22c55e" alt="193 Cells | 12 Families | 76/76 Wins" />
  <img src="https://img.shields.io/badge/Policy-100%25%20End--to--End%20llama--server-f97316" alt="100% End-to-End llama-server" />
  <a href="https://arifilabs.com/llama-cpp/"><img src="https://img.shields.io/badge/Interactive%20Hub-arifilabs.com%2Fllama--cpp-ff7a00" alt="Interactive Model Lab" /></a>
  <a href="https://github.com/ArifiLabs/llama-voice.cpp"><img src="https://img.shields.io/badge/Companion-llama--voice.cpp%20v0.6.0-a855f7" alt="llama-voice.cpp v0.6.0" /></a>
  <a href="https://huggingface.co/ArifiLabs"><img src="https://img.shields.io/badge/Hugging%20Face-ArifiLabs-f59e0b" alt="Hugging Face ArifiLabs" /></a>
</p>

<p align="center">
  <img src="./docs/arifi/assets/v125-how-it-works.png" alt="How ArifiLabs llama.cpp Works: Native 1M Context QSA + PHOTON v2, FP16 KV Tail, Shared Mixed-Quant MoE Pool, Fused RMS_NORM_MUL->Q8_1_X4, and Shared Vulkan Audio Pipeline" width="100%" />
</p>

---

## The 10-Second Version (`v1.2.6-b13122`)

**Meet Brother Llama (ArifiLabs' portable Vulkan-first local AI engine built on `llama.cpp`):** Run **3B to 763B frontier models and up to 1,000,000 tokens of real context** right on a mini-PC or laptop's built-in integrated graphics (iGPU) across Windows and Linux, **without a discrete GPU, zero CUDA or ROCm lock-in, and zero manual environment variables**.

> Explore interactive `2K -> 1M` context curves, full-spectrum retention charts, and 35 engine capabilities on **[arifilabs.com/llama-cpp](https://arifilabs.com/llama-cpp/)** (or filter all 193 verified setups across 12 families at **[arifilabs.com/llama-cpp/benchmarks](https://arifilabs.com/llama-cpp/benchmarks/)**). Running local voice? Pair this engine directly with **[ArifiLabs/llama-voice.cpp v0.6.0](https://github.com/ArifiLabs/llama-voice.cpp)** (sharing the exact same `ggml-vulkan` kernel stack!).

- **1M-Context Speculative Decode Breakthrough (`33.65 tok/s` at `888,249` Real Tokens, `5/5 + 7747` Exact Recall in `24.3 GiB` VRAM)**
  - **QSA-2048 Union-Sparse Prefill (`HT=6144` + exact parallel rank merge)** + **`FLAT_TH` WMMA `LIGHTNING_INDEXER`** (`+9.2% to +19.1%` at 1M verify widths) + **PHOTON v2 max-pool verify union** + **zero-dead-zone AutoConf online pruning** crush the high-context cliff across all 12 model families!
  - **`Qwen4-35B-A3B` (`UD-IQ3_S` + `DFlash2`, X1 890M):** `2K` **`50.34 code / 79.76 peak`** -> `64K` `32.10` -> `234K` **`34.54`** -> `472K` **`34.71`** -> **`944K (~1M, 888,249 real tokens)` `508.95 tok/s` prefill / `33.65 tok/s` decode (`+71.2%` vs `v1.2.5` `19.65`, `24.3 GiB` VRAM, `5/5 + 7747`)**!
  - **`Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS` + `DFlash2`):** **`472K` `38.50 tok/s` in `17.6 GiB` VRAM** · **`944K` `31.41 tok/s` in `21.1 GiB` VRAM** (`5/5 + 7747`). **`Dondon` + `PHOTON-512` `944K`:** **`572.46 tok/s` prefill** (all-time ~1M iGPU prefill record!).
- **High-Context Cliffs Crushed Across ALL 12 Families (`2K -> 256K+`, `193/193` Cells, `0` Errors)**
  - **`Ornith-1.5-35B` (`Q4_K_M` + `DFlash2`):** `128K` **`27.14 tok/s` (`+137.7%`)**, **`256K` (`206Kt`) `23.62 tok/s` (`2.07x` faster at 256K than `v1.2.5` at 128K, `5/5 + 7747`)**.
  - **`Inkling-2-Mini` (`GSQ-RCO-IQ3_S` / `NVFP4` + `DFlash2`):** `-1.43 GiB` VRAM reclaimed; `GSQ-RCO-IQ3_S` hits **`34.71 tok/s` at 32K**, **`25.17 tok/s` at 128K**, and **`20.15 tok/s` at 246K (`217Kt`) in `13.1 GiB` VRAM** (`NVFP4` **`2.10x`** faster at `246K`, all `5/5 + 7747`).
  - **`Nemotron-3.5-Bolt-E4B`:** Fixed `HSK>=512` FA_COOPMAT1 -> **`-2.00 GiB` compute VRAM reclaimed (`3.37 GiB` total)**, `32K Dense` **`32.79 tok/s` (`+121.3%`)**, `64K` **`32.60 tok/s`** (`0%` drop!), **`128K` `Q4_K_M + DFlash` `717.2 pp / 23.97 tok/s` in `4.30 GiB` (`5/5 + 7747`)**.
  - **`Qwen3.8-27B Dense` (`128K` `12.56 tok/s` `DSpine` / `18.23` at `64K`)**, **`Qwen3.5-4B` (`128K` `30.83 tok/s` `MTP`, `100%` acc)**, **`Nanbeige4.3-3B` (`128K` `16.03 tok/s`, `+90.6%`)**, **`Flint-v1.1` (`128K` `24.00 tok/s` `NVFP4` / `64K` `27.69` Uncensored LoRA)**, all **`5/5 + 7747`**.
- **Frontier Giants (`125B -> 763B`): `+5.2 to +6.5 GiB` Shared Mixed-Quant MoE Pool + `103 GiB` Engram Trim**
  - **Shared Mixed-Quant MoE-Pool Scratch Aliasing + `0`-VRAM CPU Lookahead:** Reclaims **`+5.19 GiB`** on `GLM-5.3 GSQ-RCO 3.0-bit` and **`+6.03 GiB`** on `DeepSeek-V4.1-763B` straight into resident expert slots while hiding ~50% of decode NVMe misses (`-55.6%` wait, 100% bit-exact!).
    - **`GLM-5.3-460B` (`109.4 GB` `GSQ-RCO 3.0-bit` + `DFlash2`):** First **`>10 tok/s` (`10.19 peak`, `+35% to +39%`!)**, `64K` **`6.08 tok/s` (`5/5 + 7747`)** · `Maya-S-v2 + DFlash2 (n=5)` **`9.05 code / 9.78 long / 12.22 peak`** · `0-KV DFly2 64K` **`7.10 tok/s`** · `Plain 2K` **`113.54 pp`**.
  - **`DeepSeek-V4.1-763B` (`103 GiB` Engram Working-Set Trim + DSpark NaN Fix):** Periodic 512 MiB mapped-page standby trim eliminates 32K/64K OS RAM bloat -> **`DSpark 2K` `9.31 code / 13.00 peak` (bit-exact)**, **`DFly2 32K` `8.48 tok/s` (`100%` acc)**, **`DSpark 64K` (`52.6Kt`) `7.15 tok/s` (`85.7%` acc, `5/5 + 7747`, `4.43 GiB` free OS RAM flat!)**.
  - **`Qwen3.8-Flash-Next 125B` (`128K` `258.5 pp / 25.43 tok/s`, `64K` `30.99`, `MTP 64K` `25.92`)** & **`Hy4-Flash-220B` (`32K` `10.37` `+52.1%`, `64K` `8.39 tok/s`)**, all **`5/5 + 7747`**.
- **Fused `RMS_NORM_MUL -> Q8_1_X4` + Up to `-2.82 GiB` Draft VRAM Reclaim + SER7 Linux RADV UNCONDITIONAL GO**
  - Dead-F32 elision fuses `RMS_NORM_MUL` directly into `Q8_1_X4` across both LLMs and `llama-voice.cpp`, while reclaiming `0.86 to 2.82 GiB` of unused draft/MTP compute VRAM (`-995 MiB` live RAM on SER7!).
  - **SER7 Linux (`780M` Mesa `26.3.2-1` RADV `wave64`, `0` env vars, `0` resets):** `1,865/1,865` Vulkan0 TBO + `test-chat` PASS, **new all-time record `192/196 (98.0%)` live Home Assistant `assist-mini`** (`0%` false escalations, `-22.9%` median turn latency), `31K` **`32.22 tok/s` (`+26.0%`)**, and `llama-voice.cpp` `40/40` ctests (`OmniVoice Q5_0` **`-6.20%`**, `Reverb-TTS Q8_0` **`-6.70%`**, live Cinema TTFA **`-16.3%`**).

<p align="center">
  <img src="./docs/arifi/assets/arifi-llama-x-card.png" alt="ArifiLabs llama.cpp Visual Scorecard: All 12 Families Verified End-to-End 2K to 1M on Radeon 890M and 780M iGPUs" width="100%" />
</p>

---

## What's New in `v1.2.6-b13122` (12 Gated Engine Commits Ahead of `v1.2.5-b13109`)

### High-Context & Speculative Kernel Upgrades (Zero Manual Env Vars)
- **QSA-2048 Union-Sparse Prefill (`HT=6144` + Exact Parallel Rank Merge) & `FLAT_TH` WMMA `LIGHTNING_INDEXER`:** Extends union-sparse FA to Native QSA-2048 prefill (`-21.5%` FA op) and flattens `(token, head)` WMMA indexing (`+9.2% to +19.1%` at 1M verify widths), automatically guarded on Mesa RADV `wave64` for peak 1.66 to 1.77 TFLOPS `dec_vec` throughput.
- **PHOTON v2 Max-Pool Dense Verify Union & Zero-Dead-Zone `AutoConf` Online Pruning:** Unions PHOTON v2 hull blocks across speculative verify tokens (`+66%` Nanbeige 64K, `+29%` Ornith 128K, `+8.6%` Qwen3.8-27B 64K) and prunes low-confidence draft tails dynamically across `draft-dflash` and `draft-dflash2`.
- **Fused `RMS_NORM_MUL -> Q8_1_X4` + `ADD_RMS_NORM_PARTIALS` (Dead-F32 Elision):** Eliminates intermediate F32 DRAM roundtrips before quantized `MUL_MAT` and `MUL_MAT_GATE_UP_SWIGLU` on both LLMs and `llama-voice.cpp` (`OmniVoice` `-34.5%` norm time / `-6.2%` total; `Reverb-TTS` `-30.9%` norm / `-6.7%` main steps, bit-exact).
- **`HSK>=512` `FA_COOPMAT1` Promotion (`Nemotron-3.5-Bolt` / Gemma4 Long-Context):** Eliminates the scalar VGPR-spill cliff on `HSK=512` GQA attention (`+121%` Nemotron 32K dense, `-2.00 GiB` compute VRAM).
- **Universal Speculative VRAM Reclaim (`-0.86 to -2.82 GiB`) + 3-Tier Size-Aware Draft KV + 5 Drafter Fixes:** Reclaims dead `ctx_dft`/`ctx_mtp` compute buffers (`-970 MiB` on SER7 `-np 2`), keeps compact draft KV in FP16 while quantizing large draft KV automatically, bounds `DFly2` `ctx_cells` to `O(1)` (`+52%` Hy4 32K), and fixes `DeepSeek-V4.1` `DSpark` NaN, `Inkling` `DSpark` / `Qwen3.8` & `GLM` `DSpine` crashes, `MTP` `kv_only`, and `GLM` `DFly2` commit OOM.
- **Shared Mixed-Quant MoE-Pool Scratch Aliasing + `0`-VRAM CPU Lookahead + `103 GiB` Engram Working-Set Trim:** Reclaims `+5.19 GiB` (GLM 3.0-bit) and `+6.03 GiB` (DeepSeek-V4.1-763B) into resident expert pool slots (`+35% to +39%` GLM 3.0-bit -> `10.19` peak; `763B` `13.00` peak) and trims Windows working-set pages on DeepSeek-V4.1's `103 GiB` lazy Engram table (`512 MiB` budget) so `763B` runs `32K` (`8.48 tok/s` `DFly2`) and `64K` (`7.15 tok/s` `DSpark`, `5/5 + 7747`) with flat OS RAM!

*(Includes all `v1.2.5` capabilities: `--kv-tail N`, `--kv-grow`, `--sleep-cold-experts`, `--reasoning-auto`, `--lora-merge`, `--loop-adaptive`, `--shard`, `.akvc` v2 self-heal, and 28.4x Vulkan audio/vocoder kernels.)*

---

## Copy-Paste Launch Recipes (`v1.2.6` · Zero Manual Env Vars)

### 1. Qwen4-35B-A3B ~1M Real-Text Context (`33.65 tok/s` Decode at `888K`, `24.3 GiB` VRAM)
```bash
# 2K: 50.3 code / 79.8 peak | 234K: 34.5 | 472K: 34.7 | 944K (888Kt ~1M): 509.0 pp / 33.65 tok/s (5/5 + 7747)
# Use GSQ-RCO-IQ3_XXS for 17.6 GiB @ 472K (38.5 tok/s) / 21.1 GiB @ 944K (31.4 tok/s), or Dondon IQ2_XXS for 16 GB laptops!
llama-server -m Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --lazy-mode on --kv-grow --kv-tail 256 --cache-disk-dir ./kv-cache --cache-disk-mib 32768 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 1024 -c 966656
```

### 2. Qwen4-35B-A3B Daily Driver + Linux RADV `wave64` + `llama-voice.cpp v0.6.0`
```bash
# SER7 780M Linux (Mesa 26.3.2 RADV, 0 resets, 0 env vars): 32.22 tok/s @ 31K, -995 MiB RAM, 192/196 (98.0%) HA record!
# Tip: try --kv-tail 128 on bandwidth-limited 32 GB laptops (860M/780M) for extra decode headroom.
llama-server -m Qwen4-35B-A3B-dondon-Q3_K_S.gguf \
  -md dflash2-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  -ot token_embd.weight=CPU --lazy-mode on --kv-grow --kv-tail 256 \
  --qsa-photon --qsa-photon-topk 512 --reasoning-auto tools \
  --cache-ram 0 --cache-disk-dir ./kv-cache --cache-disk-mib 8192 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 1024 -ub 1024 -c 65536
```

### 3. GLM-5.3-Flash 460B `GSQ-RCO 3.0-bit` (`109.4 GB` NVMe, `10.19 tok/s` Peak, `64K` `6.08 tok/s`)
```bash
# Auto moe-pool reclaims +5.19 GiB scratch + 0-VRAM CPU lookahead: 10.19 peak, 7.65 long, 64K 6.08 tok/s (5/5 + 7747)
# For Maya-S-v2 IQ2_XXS use --spec-draft-n-max 5 for 9.05 code / 9.78 long / 12.22 peak (or DFly2 for 64K 7.10 tok/s)
llama-server -m GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf \
  -md GLM-5.3-Flash-DFlash2-r0831-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 \
  --fit off -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 2048 -c 65536
```

### 4. DeepSeek-V4.1-Flash 763B (`231.7 GiB` NVMe + `103 GiB` Engram, `32K` `8.48` / `64K` `7.15 tok/s`)
```bash
# Auto +6.03 GiB scratch alias + 512 MiB Engram trim: 2K 9.31 code / 13.00 peak | 64K (52.6Kt) 7.15 tok/s (5/5 + 7747)
# Or swap -md to DFly2-MXFP4-Q8_0 (--spec-type draft-dfly2 --spec-draft-n-max 5 --spec-draft-p-min 0.55) for 32K 8.48 tok/s!
llama-server -m DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf \
  -md dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 4 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -b 2048 -ub 512 -c 65536
```

### 5. Ornith-1.5-35B (`256K` `23.62 tok/s`) & Inkling-2-Mini (`246K` `20.15 tok/s` in `13.1 GiB`)
```bash
# Ornith-1.5-35B Q4_K_M + DFlash2: 2K 95.1 peak | 64K 33.9 | 128K 27.1 (+138%) | 256K 23.62 tok/s (5/5 + 7747)
llama-server -m Ornith-1.5-35B-Q4_K_M.gguf \
  -md Ornith-1.5-35B-DFlash2-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15 \
  --photon-open 0.25 --kv-tail 256 -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -ub 1024 -c 262144

# Inkling-2-Mini GSQ-RCO-IQ3_S + DFlash2: 32K 34.7 | 128K 25.2 | 246K 20.15 tok/s in 13.1 GiB VRAM (5/5 + 7747)
llama-server -m Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf \
  -md IncoAI-DFlash2-b12843-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 5 --spec-draft-p-min 0.50 \
  --kv-tail 256 -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -b 2048 -ub 2048 -c 262144
```

### 6. Nemotron-3.5-Bolt-E4B (`128K` `23.97 tok/s` in `4.3 GiB`) & Qwen3.8-27B Dense (`128K` `12.56 tok/s`)
```bash
# Nemotron-3.5-Bolt-E4B Q4_K_M + DFlash: 2K 92.1 peak | 128K 717.2 pp / 23.97 tok/s in 4.30 GiB (5/5 + 7747)
llama-server -m Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf \
  -md Nemotron-3.5-Bolt-E4B-DFlash-Q8_0.gguf --spec-type draft-dflash --spec-draft-n-max 7 \
  --override-kv gemma4.context_length=int:131072 --photon-open 0.25 --kv-tail 256 \
  -dev Vulkan0 -ngl 999 -ngld 999 -fa on -ctk iq4_nl -ctv iq2_nl -ub 1024 -c 131072
```

---

## Full Verified End-to-End `llama-server` Table (`v1.2.6-b13122` · All 12 Families, `193/193` Cells)

> **Radical Transparency Rule:** Every number below is **100% end-to-end `llama-server`** measured in **`tok/s`** with **`0` manual env vars**, `temperature=0`, `seed=42`, and exact output verification (`SHA-256` + **`5/5 + 7747`** multi-needle recall). Windows rig: **Minisforum AI X1 Pro-470** (**AMD Radeon 890M**, 96 GB DDR5-5600, Samsung 9100 PRO NVMe, Windows AMDVLK). Linux rig: **Beelink SER7 Pro** (**AMD Radeon 780M**, 48 GB DDR5, CachyOS Mesa `26.3.2-1` RADV `wave64`).

| Model Family & Quant | Best Mode / Drafter | Real Coding (`tok/s`) | Long / High-Ctx (`tok/s`) | Max Ceiling (`tok/s`) | 2K Prefill (`tok/s`) | Full-Spectrum `32K -> 1M` Receipts (`5/5 + 7747`) |
|---|---|---:|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash 763B** (`GSQ-RCO IQ2_XXS`, `231.7 GiB` NVMe) | Auto NVMe + **`+6.03 GiB` Pool** + **`Engram Trim`** + `DSpark` / `DFly2` | **9.31** *(DSpark)* | **8.48** *(32K DFly2)* | **13.00** *(DSpark)* | **49.23** *(Plain)* · **46.43** *(DFly2)* | **`32K` `DFly2` `8.48 tok/s` (`100%` acc)** · **`64K` (`52.6Kt`) `DSpark` `7.15 tok/s` (`85.7%` acc, `5/5 + 7747`, flat RAM!)** |
| **GLM-5.3-Flash 460B** (`Maya-S-v2` / `GSQ-RCO 3.0-bit`, NVMe) | **`+5.19 GiB` Pool** + `DFlash2` / `DSpine` / `0-KV DFly2` / `MTP` | **9.14** *(DSpine)* · **9.05** *(DF2 n5)* | **9.78** *(DF2 n5)* · **7.65** *(3.0-bit)* | **12.22** *(Maya)* · **10.19** *(3.0-bit)* | **113.54** *(Plain REC)* · **81.20** *(3.0-bit)* | **`64K` `Maya DFly2` `7.10 tok/s`**, **`64K` `GSQ 3.0-bit DF2` `6.08 tok/s`**, **`32K` `6.19` (`5/5 + 7747`)** |
| **Tencent Hy4-Flash 220B** (`Maya-S IQ2_S`, `49.3 GiB` + `59 GiB` Engram) | Native Vulkan **`O(1)` 0-KV `DFly2 Q8_0`** / Plain | **11.25** *(DFly2)* | **10.37** *(32K DFly2)* | **12.59** *(DFly2)* | **100.11** *(Plain)* · **99.90** *(DFly2)* | **`32K` `10.37 tok/s` (`+52.1%`, `83.3%` acc)** · **`64K` `8.39 tok/s` (`5/5 + 7747`)** |
| **Qwen3.8-Flash-Next 125B** (`GSQ-RCO IQ3_S`) | `DFlash2 Q8_0` · `MTP dven40k` · `Looped T=2` | **27.05** *(MTP)* · **26.12** *(DF2)* | **31.75** *(32K DF2)* · **26.93** *(32K MTP)* | **41.03** *(DF2)* | **278.74** *(Plain)* · **271.56** *(DF2)* | **`64K` `DF2` `30.99 tok/s` (`+41.6%`)**, `MTP` **`25.92`** · **`128K` `258.5 pp / 25.43 tok/s` (`5/5 + 7747`)** |
| **Qwen4-35B-A3B** (`UD-IQ3_S` / `Dondon` / `GSQ-RCO` / `Ora-3.5bpw`) | `DFlash2` · `D-MTP` · `MTP` · `PHOTON-512` · `Looped T=3` | **50.95** *(IQ2)* · **50.34** *(UD)* · **48.61** *(Q2)* | **44.89** *(64K Q2)* · **38.50** *(472K XXS)* | **85.20** *(Q2/IQ2)* · **83.66** *(Dondon)* | **647.48** *(CurveK)* · **643.43** *(IQ2)* | **`64K` `49.73` (`D-MTP`)**, **`234K` `41.87`**, **`472K` `38.86` / `38.50` (`17.6 GiB`)**, **`944K (~1M)` `509.0 pp / 33.65 tok/s` (`+71.2%`)** & `572.5 pp` (`PHOTON-512`), SER7 `31K` **`32.22`** + **`192/196` HA** |
| **Ornith-1.5-35B-A3B** (`Q4_K_M` / `IQ2_XXS`) | `DFlash2 Q4_K_M (n15 AutoConf)` · `MTP n3` · `IQ2_XXS` | **44.41** *(IQ2)* · **44.07** *(DF2)* | **37.32** *(64K IQ2)* · **34.29** *(64K MTP)* | **95.06** *(DF2)* | **906.81** *(Q4)* · **879.01** *(IQ2)* | **`64K` `33.92` (`+26.6%`)**, **`128K` `27.14` (`+137.7%`)** & `MTP` **`31.54`**, **`256K` (`206Kt`) `23.62 tok/s` (`2.07x` `v1.2.5` `128K`, `5/5 + 7747`)** |
| **Flint-v1.1 39.8B** (`Native NVFP4` / `Q4_K_M` / `Uncensored LoRA`) | Plain (**Zero Drafter** + **PHOTON v2** + `--kv-tail 256`) | **37.44** *(NVFP4)* · **34.39** *(LoRA)* | **30.17** *(64K NVFP4)* · **27.69** *(64K LoRA)* | **37.24** *(NVFP4)* | **793.99** *(NVFP4)* · **734.28** *(Q4)* | **`64K` `583.8 pp / 30.17` (`NVFP4`)** & **`27.69` (`LoRA`)** · **`128K` `345.9 pp / 24.00` (`NVFP4`)** & `20.02` (`Q4`, all `5/5 + 7747`) |
| **Inkling-2-Mini 26B** (`GSQ-RCO IQ3_S` / `Ora-2.6bpw` / `NVFP4`) | `DFlash2 Q8_0` · `DSpark` (Fixed) · `LoopCD` | **28.73** *(Ora)* · **27.96** *(IQ3_S)* | **35.77** *(32K DSpark)* · **34.71** *(32K IQ3_S)* | **37.64** *(Ora)* · **32.68** *(IQ3_S)* | **400.72** *(IQ3_S)* · **382.30** *(Ora)* | **`64K` `28.95` (`Ora`)**, **`128K` `25.85` (`Ora`, `9.8 GiB`)** / `25.17` (`IQ3_S`), **`246K` (`217Kt`) `20.15 tok/s` (`13.1 GiB`, `IQ3_S`)** & `18.41` (`NVFP4`, **`2.10x`**, `5/5 + 7747`) |
| **Qwen3.8-27B Dense** (`Huihui` / `GSQ-RCO IQ3_S` / `UD-Q4_K_XL`) | `DSpine` (Fixed) · `DFlash2` · `MTP n3` · `Looped T=2` | **20.97** *(DSpine)* · **19.27** *(Huihui)* | **19.13** *(32K DSpine)* · **18.23** *(64K DSpine)* | **40.96** *(Huihui DSpine)* | **181.90** *(Q4 DF2)* · **179.20** *(IQ3_S)* | **`64K` `DSpine` `18.23 tok/s` (`4.4x` Plain)** · **`128K` `DSpine` `12.56 tok/s`** & `DFlash2` `12.10` (`IQ3_XXS`) / `9.62` (`UD-Q4_K_XL`, all `5/5 + 7747`) |
| **Nemotron-3.5-Bolt-E4B** (`IQ4_NL` / `Q4_K_M`) | `DFlash Q8_0` (`HSK=512 FA_COOPMAT1`, `-2.0 GiB` VRAM) | **53.63** *(IQ4 DF)* · **44.69** *(Q4 DF)* | **32.79** *(32K Dense)* · **32.60** *(64K)* | **94.77** *(IQ4)* · **92.09** *(Q4)* | **1,388.07** *(Q4)* · **1,378.39** *(IQ4)* | **`32K` `32.79` (`+121.3%`)**, **`64K` `32.60` (`0%` drop!)**, **`128K` `Q4 DF` `717.2 pp / 23.97 tok/s` (`4.30 GiB`)** & `IQ4 DF` `20.35` (`4.02 GiB`, `5/5 + 7747`) |
| **Qwen3.5-4B** (`Q5_K_M` / `Q8_0`) | `MTP-adaptive n4` · `MTP n3` · PHOTON v2 | **33.59** *(MTP-ad)* · **31.89** *(MTP3)* | **39.96** *(64K MTP3, 100% acc)* | **53.84** *(MTP-ad +10.2%)* | **1,060.25** *(Q8)* · **1,026.49** *(Q5)* | **`64K` `39.96 tok/s`**, **`128K` `30.83 tok/s` (`+72.5%` vs Plain `17.87`, `100%` acc, `5/5 + 7747`)** |
| **Nanbeige4.3-3B** (`Q4_K_M`, 2x-Looped 44L Dense) | `DFlash2 Q8_0` + `--kv-grow` + `--kv-tail 256` | **37.44** *(+5.8%)* | **21.57** *(64K, +38.6%)* | **70.15** *(DF2)* | **581.09** *(Plain)* · **550.61** *(DF2)* | **`64K` `21.57 tok/s` (`+38.6%`, `5.9 GiB`)** · **`128K` `16.03 tok/s` (`+90.6% / 1.91x`, `8.4 GiB`, `5/5 + 7747`)** |

---

## Building from Source (Windows & Linux)

### Windows x64 (Vulkan · MSVC/Clang + Ninja)
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j
```

### Linux x64 (Vulkan · GCC/Clang + Ninja + Vulkan SDK)
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=OFF
cmake --build build --target llama-server llama-cli llama-bench llama-quantize -j$(nproc)
```

---

## Engineering Docs & Guides
- **[Verified Settled Performance (`v1.2.6`)](./docs/arifi/PERFORMANCE.md)**: Complete 12-family dual-rig scoreboard (`193` cells, `2K -> 1M`), SER7 RADV `wave64` + `llama-voice.cpp` receipts, and zero-quality-loss gates
- **[Flint 1.1 NVFP4 Benchmark & Upstream Windows UMA Report](./docs/arifi/FLINT-V11-BENCHMARK.md)**: Full `NVFP4` vs `Q4_K_M` speed, WikiText-2 PPL, C++20 diff, and upstream Windows WDDM root cause
- **[Win Inventory](./docs/arifi/WIN-INVENTORY.md)**: Complete map of every ArifiLabs engine innovation above upstream `llama.cpp` through `v1.2.6`
- **[Platforms & Portability](./docs/arifi/PLATFORMS.md)**: Windows 890M + Linux 780M `wave64` Vulkan parity & OS boundary map
- **[Rebase Playbook](./docs/arifi/REBASE-PLAYBOOK.md)** · **[Engineering Decisions](./docs/arifi/DECISIONS.md)**
- **[Native 0-KV DFly2 Guide](./docs/arifi/DFLY2-GUIDE.md)** · **[16 to 32 GB NVMe Guide](./docs/arifi/COMMUNITY-16-32GB-NVME-GUIDE.md)**
- **[Companion Voice Engine: ArifiLabs/llama-voice.cpp v0.6.0](https://github.com/ArifiLabs/llama-voice.cpp)**: Real-time local speech-to-text, full-duplex turn-taking, and text-to-speech sharing this Vulkan backend

---

## License & Upstream Credit
Built on top of [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) under the MIT License (see [`LICENSE`](./LICENSE)).
