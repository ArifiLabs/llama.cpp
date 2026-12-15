# Arifi Engine v2 — Architecture, Evolution & No-Regression Blueprint

> **Status:** President-Endorsed Architecture Decision Record (ADR) · **Date:** 2026-12-15
> **Branch / Baseline:** `ArifiLabs/llama.cpp` `v1.3.0-dev` above frozen `main` (`v1.2.8-b13176` / `3b43b60ab8`)
> **Goal:** Push portable Vulkan + x86-64/ARM CPU local inference far beyond stock `llama.cpp` - cutting dispatch overhead, memory bandwidth waste, and SSD stall while keeping 100% model-family breadth, bit-exact quality, zero vendor lock-in, and zero silent regressions.

---

## 1. Strategic Architecture: Strangler-Fig Inside `ArifiLabs/llama.cpp` (Never a Clean-Room Rewrite)

Why we **stay in `ArifiLabs/llama.cpp`** instead of creating a clean-room engine repo from scratch (the trap that slows down custom single-purpose engines):

| Layer | Owner | Why |
|---|---|---|
| **Model loaders, tokenizers, Jinja chat templates, GGUF metadata, HTTP/OpenAI server** | Upstream `ggml-org/llama.cpp` (`upstream/master`) | New architectures (`Qwen4`, `DeepSeek-V4.1-1214`, `GLM-5.3`, `Hy4`, `MiniCPM5`, etc.) drop into our engine in **hours**, not months. |
| **Hot Execution Engine, Custom Codecs, Speculative Stack, MoE Pool, Vulkan Shaders, CPU SIMD/ASM** | **ArifiLabs** (`src/arifi/`, `ggml/src/ggml-vulkan/arifi/`, `tools/arifi/`, `tools/arifi-converters/`) | Clean boundary keeps upstream merges low-conflict while allowing us to replace any hot path piece-by-piece ("Strangler-Fig") with zero capability loss. |

### Git & Tooling Governance Law
1. **Branch discipline:**
   - `main` = **frozen public release** (`v1.2.7-b13157` / `df9cf32d3a`). Never receives unverified dev commits; website `--channel prod` exports strictly from frozen releases.
   - `v1.2.8-dev` (active dev branch) = all gated R&D, verified continuously in HQ Live (`--channel dev`) and on SER7 `:8080` + `:10208`.
   - `upstream/master` = read-only upstream tracking branch; merged selectively on deliberate sync windows, never blindly over Arifi hot paths.
2. **Line endings & diff hygiene:** Enforce `.gitattributes` `eol=lf` across `src/`, `ggml/`, `common/`, `tools/`, and `tests/` so Windows X1 <-> Linux SER7 patches stay 100% conflict-free.
3. **Single canonical tool home (zero scattered scripts):**
   - Runtime binaries (`llama-server`, `llama-df11`, future `arifi-bench-canary`) live in `source/tools/arifi/`.
   - All custom HF/Safetensors/LoRA/DF11 converters (`convert_dmtp_to_gguf.py`, `convert_dfly2_glm53_to_gguf.py`, `convert_solospec_lora_to_gguf.py`, `df11_ple_codec.py`) consolidate cleanly under `source/tools/arifi-converters/` so every release ships the exact reproducible converter alongside its engine.
4. **Ready-made Hugging Face Publish Law:** Every custom format, adapter, or codec we introduce (`D-MTP`, `DFly2`, `SoloSpec`, `DF11 PLE`, future `EXL3`/`FitQ`) ships **ready-made** on `https://huggingface.co/ArifiLabs` with:
   - Ready-to-run binary artifact (`.gguf` / `.df11`)
   - Full `README.md` (what it is, measured gains, costs, exact commands, upstream attribution)
   - Standalone converter script copied from canonical `source/`
   - `SHA256SUMS.txt` verified via `scripts/publish_hf_gguf.py`

---

## 2. Multi-Hardware Portability Matrix (No RDNA3/3.5 Lock-In)

We physically own **Radeon 890M (RDNA3.5, Win11)** and **Radeon 780M (RDNA3, Linux Mesa RADV wave64)** today, while users run RDNA4, future RDNA5/UDNA, NVIDIA RTX, Intel Arc, and Apple/Qualcomm hardware.

### GPU Dispatch Rule: Capability-Driven, Never PCI-ID Hardcoded
Every Arifi Vulkan shader/pipeline selects its variant strictly from queried **Vulkan device capabilities**:
- `subgroupSize` (`32` vs `64`) and `subgroupSizeControl`
- `VK_KHR_cooperative_matrix` (`coopmat1` FP16/BF16/INT8 tile shapes) and `VK_NV_cooperative_matrix2`
- `VK_KHR_shader_integer_dot_product` (hardware `DP4A` `dotPacked4x8EXT`)
- `VK_KHR_shader_bfloat16` / `float8` / `16bit_storage`
- Memory topology: Unified Memory (`UMA` `DL|HV|HC` vs discrete VRAM + PCIe staging)
- Local workgroup memory & VGPR budget

### CPU Dispatch Rule: Runtime CPUID ISA Selection Behind C++ Oracles
Every CPU microkernel (`DF11` Huffman decode, `Q4_K`/`IQ3` dequant, router Top-K, suffix matching) follows a strict 4-tier runtime dispatch table:
1. **AVX-512 + VBMI + BF16** (Zen 4 / Zen 5, e.g. Ryzen 7840HS & Ryzen AI 9 HX 470)
2. **AVX2 + FMA + BMI2** (universal x86-64-v3 portable floor)
3. **ARM NEON / SVE2** (Apple Silicon / Snapdragon / ARM Linux)
4. **Portable Scalar C++ Reference Oracle** (ALWAYS compiled and ALWAYS tested against every SIMD/ASM kernel in CI!)

> **Absolute ASM/SIMD Safety Rule:** No handwritten SIMD or assembly kernel ever ships unless a deterministic unit test proves **`0` bit error** (for lossless codecs like DF11) or **`<= 1e-5` max abs diff** (for FP kernels) against the scalar C++ oracle across aligned, unaligned, odd-dimension, and fuzz inputs.

---

## 3. The 3-Tier No-Regression Verification Pyramid (Built FIRST — Phase 0)

Because a small team cannot run 3-hour sweeps after every commit, regressions are stopped by **three fast, automated tiers** backed by `arifi-bench-db v1.1.0` (`contract.json`, `schema_hash=bdc90ecd94da9ab4`):

| Tier | Runtime | Scope | Blocking Gate |
|---|---|---|---|
| **Tier 1: Fast Commit Canary** | **~4 min (X1)** | `test-df11`, `test-chat`, targeted `test-backend-ops`, 3 anchor models (2K bit-exact SHA + `code_edit_tps` + 32K `5/5+7747` needle) + `capability-tests.json` feature smoke | **Mandatory before every `v1.2.8-dev` push** |
| **Tier 2: Cross-Rig & Voice Sweep** | **~2.5 h (X1) + ~20 min (SER7)** | Full 12-family ladder (`2K..944K`), `arifi_bench_db.py build` + `audit-curves` (V-dips, cliffs, gaps) + SER7 780M RADV TBO + `41/41` `llama-voice.cpp` CTest + 4-pass warm ABBA | **Mandatory weekly & before feature-merge milestones** |
| **Tier 3: Release Gate (`--channel prod`)** | **Pre-release** | WikiText-2 PPL / KLD / Top-1% matrix + 944K (~1M) needle + **Context Swap Test** (from OpenBMB audit: proves long-context compressors actually read history, not priors!) + `0` AMDGPU/TDR resets + `--channel prod` zero-dev-leak check | **Mandatory before promoting `v1.2.8-dev` -> `main` & `arifilabs.com`** |

### Feature Non-Regression Registry (`capability-tests.json`)
Every capability in `features-catalog.json` (48 features and counting) gets a declarative test entry in `bench-ledger/catalog/capability-tests.json` asserting:
- Required CLI/auto trigger
- Expected log signature (e.g. `suffix-cascade lossless fast-path enabled`, `loaded lossless DF11 BF16 PLE sidecar`, `SoloSpec`, `PHOTON-512`)
- Bit-exact SHA or `5/5 + 7747` quality floor
- Minimum throughput guard (fails loudly if a refactor silently disables a fusion or drafter!)

---

## 4. Phased Engineering Roadmap (Phases 0 -> 6, Smallest Wins First)

### Phase 0 — Verification Wall & Repo Hygiene (DONE — 2026-12-15, `144b6f6386`)
- [x] Add `.gitattributes` (`eol=lf` on code/shaders) and consolidate converters under `source/tools/arifi-converters/`.
- [x] Create `bench-ledger/catalog/capability-tests.json` + `scripts/run_tier1_canary.py` (~2.6-minute commit gate covering all 48 capabilities + 3 anchor models).
- [x] Add **Context Swap Test** to `scripts/bench_prompts.py` (inspired by `@OpenBMB` Dec 2026 audit: verified `A=5/5 (leak=0/5), B=5/5 (leak=0/5)` at 32K on Radeon 890M).
- [x] Fix `Qwen3.8-Flash-Next 125B + Built-in MTP` (`GGML_ASSERT(buffer)` at `ggml-backend.cpp:459` — inherited shared QSA `indexer_kpool` compress ratio for `--shard` MTP blocks, verified bit-exact `sha:a4833251c7702c8e`, `43.24` Edit, `17.11` Chat, `45/45` sweep complete).

### Phase 1 — SIMD / AVX2 / AVX-512 CPU Microkernels (IN PROGRESS on `v1.3.0-dev`)
- [x] *Proven in `v1.2.8` (`d75e9028d7`):* 2-stage OS batch NVMe prefetch + multi-threaded DF11 row decode jumped Qwen4 `--ple-df11` prefill **`325.0 -> 613.0 tok/s (+88.6%)`** and 2K code **`45.5 -> 54.6 tok/s (+20.1%)`**, bit-exact!
- [x] *Shipped on `v1.3.0-dev` (`src/arifi/df11_simd.h`):* Branchless 4-stream 16-element unrolled DF11 decode + runtime CPUID-dispatched **AVX-512 (`VPTERNLOGD`) & AVX2** microkernels behind the portable scalar C++ oracle (`0` bit error across all 3 ISAs on aligned/unaligned, odd-dim 17 & 259, `scale=1` & `scale!=1`): **SCALAR `0.655 us/row` (`3.13 GB/s`) -> AVX2 `0.539 us/row` (`1.21x`, `3.80 GB/s`) -> AVX-512 `0.509 us/row` (`1.29x`, `4.02 GB/s` single-core F32)** — hiding 100% of sign/mantissa/exponent packing inside the 4-stream L1 LUT latency shadow!
- [ ] **Next:** AVX-512/AVX2 fast router Top-K & MoE slot remapping (`src/arifi/moe_router_simd.h`).

### Phase 2 — Single-Submit Speculative Decode & UMA Zero-Copy Staging
- *Insight reinforced by `@bebuu_ai` pure-C++ Qwen showdown (Dec 2026):* at small batch sizes (`bs = 1..8`), framework/dispatch/synchronization bubbles eat a huge fraction of wall-clock latency compared to raw memory bandwidth.
- Collapse multi-step draft-loop + target-verify + GPU-side greedy/top-k sampling into minimal Vulkan queue submissions with zero host fence round-trips between draft steps (`vkCmdCopyBuffer` + indirect dispatch / device-resident `h_nextn` & token ring buffer).
- Eliminate redundant host<->UMA staging copies on unified memory (`DL|HV|HC` direct pointer sharing).

### Phase 3 — Compiled Persistent Vulkan Command Graphs (Decode Widths `1..16`)
- Pre-record immutable `VkCommandBuffer` instances per fixed decode/verify batch width (`n = 1, 2, 4, 6, 8, 16`) with dynamic descriptor offsets / push constants for `pos`, `kv_len`, and `slot_id`.
- Cuts per-token CPU graph-build + scheduler + Vulkan command-recording overhead by **>80%** (massive win on fast 3B-35B models where decode steps are `<15 ms`, pushing `Nemotron`/`Qwen3.5-4B`/`Qwen4-35B` and real-time voice models even closer to theoretical DRAM bandwidth).

### Phase 4 — Load-Time Weight Swizzling & Cache-Line Tile Packing
- Repack hot quantized weight matrices (`Q4_K`, `IQ3_S`, `IQ3_XXS`, `IQ2_XXS`, `Q8_0`, `NVFP4`) once at GPU upload time into RDNA wave64/wave32 tile-coalesced layouts (zero GGUF format break — standard GGUFs on disk, optimal L1/L2 coalescing in VRAM!).
- Pair with `T1-38` on-the-fly 8-bit activation quantization (`Q8_1` / `DP4A`) for large-N prefill & batched MTP verify (`+24-54%` measured in `kaiLLM`).

### Phase 5 — Direct Async NVMe Engine (`Win32 IOCP/IORING` + `Linux io_uring`)
- Replace synchronous mmap page faults in 220B-763B MoE expert streaming and `27-103 GiB` PLE/Engram tables with true asynchronous direct NVMe queues (`FILE_FLAG_OVERLAPPED` / Windows `IORING` / Linux `io_uring`) overlapped directly with Vulkan compute + transfer queues.
- Zero OS working-set bloat, zero page-cache eviction cliffs, and sustained QD64 NVMe throughput on `DeepSeek-V4.1-Flash-1214` (763B), `GLM-5.3` (460B), and `Hy4` (220B).

### Phase 6 — Portable Vulkan Next-Gen Quants (`EXL3` Trellis/QTIP, `FitQ`, 1-Bit Dynamic 3.0) + Agent KV Intelligence
- Bring CUDA-only frontier ultra-low-bit quant formats (`EXL3` trellis/QTIP 2-3 bpw, `FitQ`, 1-bit `UD-IQ1_S`/`IQ1_M` for 748B/763B on 64-96 GB rigs) natively to **portable Vulkan shaders** inside standard GGUF containers — complete with ArifiLabs HF conversions and `0`-regression WikiText-2 KLD gates.
- Evaluate agent-aware KV extensions alongside `PHOTON v2`:
  - `T1-39` **FlashStates** hybrid GDN/Mamba recurrent-state disk prefix caching (`--cache-disk-dir` extension for multi-turn coding agents).
  - **KV-Cheese** (`@YuvrajInfer` Dec 2026): reuse-aware KV eviction for long-horizon coding trajectories (strictly gated by our `5/5+7747` + Context Swap Test!).
  - **FWEM** (`@TheAITimeline` / `github.com/sdkyuanpanda/FWEM` MIT): external fast-weight MLP memory for constant-VRAM 1M+ episodic recall (watch/research track).

---

## 5. Non-Negotiable Engineering Laws

1. **Measured evidence only:** Every phase ships behind an isolated ABBA receipt + bit-exact SHA / `5/5+7747` proof + `0` GPU resets.
2. **Zero manual env vars:** Every winning optimization becomes auto-enabled via hardware capability probing; env vars exist only as kill-switches for A/B testing.
3. **Two-channel truth:** Dev wins land immediately in `arifi-bench-db v1.1.0` (`--channel dev` -> HQ Live); `arifilabs.com` (`--channel prod`) stays strictly frozen until a full Tier-3 Release Gate passes.
4. **Ship ready-made for users:** No user should ever have to build a codec or run a fragile Python converter just to use an Arifi feature — every custom artifact ships verified on `huggingface.co/ArifiLabs`.
