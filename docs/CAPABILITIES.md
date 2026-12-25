<!-- AUTO-GENERATED FROM docs/facts/capabilities.json BY tools/ship_gate.py --generate-docs -->
<!-- DO NOT HAND-EDIT THIS FILE: tools/ship_gate.py FAILS ON ANY DRIFT -->

# ArifiLabs llama.cpp — Verified Capabilities (Spec-as-Code v2)

- **Branch:** `v1.3.1-dev`
- **License:** `MITNC-1.0 (ArifiLabs additions) over upstream MIT`
- **Total Verified Capabilities:** `11`

| ID | Area | User Promise | Owner Files | Automated Checks |
|---|---|---|---|---|
| `exl3-fitq2-vulkan-cpu` | L1/L2 Quantization & Kernels | Run native EXL3 (3INST/MCG/MUL1/MUL24-INT8), FITQ v1.0, and FITQ 2.0 (fq0p5..fq6) models on Vulkan and CPU with bit-exact parity and local $0 quantization. | `ggml/src/ggml-exl3.h`, `ggml/src/ggml-exl3.c`, `ggml/src/ggml-cpu/exl3-simd.h`, `ggml/src/ggml-vulkan/vulkan-shaders/exl3_common.glsl` (+8) | `test-exl3` (quick), `llama-quantize-exl3` (quick) |
| `ftq-trellis-202` | L1/L2 Quantization & Kernels | Run clean-room MITNC GGML_TYPE_FTQ (type 202) 57-level mixed-bitrate trellis weights natively on CPU and Vulkan. | `ggml/src/ggml-ftq.h`, `ggml/src/ggml-ftq.c`, `tests/test-ftq.cpp` | `test-ftq` (full) |
| `df11-lossless-bf16-ple-simd` | L1 Compression & SIMD | Decode lossless DF11 BF16 PLE tables with 0 bit error across scalar, AVX2, AVX-512 (split-TU on MSVC/GCC), and ARM64 NEON plus 3-slot async lookahead. | `src/llama-df11.h`, `src/arifi/df11_simd.h`, `src/arifi/df11_simd_avx2.cpp`, `src/arifi/df11_simd_avx512.cpp` (+1) | `test-df11` (quick) |
| `portable-cpu-variants-and-simd` | L2/L6 Portability & CPU SIMD | Ship portable multi-variant CPU plugins (GGML_BACKEND_DL + GGML_CPU_ALL_VARIANTS with OSXSAVE/XCR0 gating) plus AVX-512 ZMM Q5_0/Q8_0/Q4_K vec_dot, ARM64 NEON quantize_row_q8_K, and SIMD GroupNorm/IM2COL/Conv2D. | `ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp`, `ggml/src/ggml-cpu/arch/x86/quants.c`, `ggml/src/ggml-cpu/arch/arm/quants.c`, `ggml/src/ggml-cpu/ops.cpp` (+2) | `test-backend-ops` (quick), `test-backend-ops` (full), `test-backend-ops` (full) |
| `vulkan-cross-vendor-and-device-lost` | L2/L6 Vulkan Reliability | Scope RDNA3/4-specific Vulkan heuristics to AMD vendor ID (leaving Intel Arc/NVIDIA clean) and return GGML_STATUS_FAILED cleanly on VK_ERROR_DEVICE_LOST without SIGSEGV. | `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan-types.h` | `test-backend-ops` (full) |
| `vulkan-voice-studio-hotspots` | L2 Vulkan Compute Kernels (SisLlama Voice/Studio) | Accelerate voice, music, and diffusion audio pipelines on Vulkan with generalized 1-axis/dim-0 Snake2D fusion, portable small-Cout (1..8) halo-tiled CONV_2D[_ADD], and large-N CoopMat1 MUL_MAT + bias/residual ADD(+ADD) epilogue fusion at exact 0.0000 LLM PPL parity. | `ggml/src/ggml-vulkan/vulkan-shaders/snake.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/conv2d_small_oc.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp` (+2) | `test-backend-ops` (quick) |
| `speculative-adaptive-ocyroe-sam` | L4 Speculative Decoding | Accelerate decode losslessly across DFlash2, D-MTP, 0-KV DFly2, DSpark, DSpine, SoloSpec, Ocyroe 2-branch trees, and 1M lazy SAM suffix matching with tile-cliff-aware adaptive n_max. | `common/speculative.cpp`, `common/speculative-adaptive.h`, `common/arifi-sam.h`, `src/models/dflash2.cpp` (+3) | `test-speculative-adaptive` (quick), `test-backend-ops` (quick), `test-backend-ops` (quick) |
| `nested-moe-and-nvme-pool` | L3 Memory & Offload | Stream 220B-763B MoEs off NVMe with SLRU + async L+1 lookahead + 1536 MiB WDDM host-RAM floor, slice prefix experts zero-copy via --max-experts, and apply shape-matched --slim-trunk quantized overlays without re-writing MoE experts. | `src/llama-moe-pool.cpp`, `src/llama-moe-pool.h`, `src/llama-model-loader.cpp`, `common/arg.cpp` (+1) | `llama-server` (quick), `llama-server` (quick), `llama-server` (quick) |
| `nvme-kv-rs-checkpoints-and-akvc` | L3/L5 Persistent NVMe KV & Recurrent State | Persist full KV + recurrent-state (GDN/Mamba) + speculative checkpoints to NVMe via crash-safe async FIFO --cache-disk-dir (.akvc) and 5-second llama_state_seq_save_file/load_file checkpoints (scripts/kv_checkpoint_bench.py + abba_bench.py --ckpt) so 32K-1M benches and multi-turn agents never re-prefill from scratch. | `tools/server/server-context.cpp`, `src/llama-context.cpp`, `common/arg.cpp` | `llama-server` (quick) |
| `model-archs-and-chat-parsers` | L4/L6 Model & Tool-Call Support | Support all 17+ ArifiLabs model families (including Qwen4, NemoChonk/Mistral 5, Muse-Glimmer-1.5, DeepSeek-V4.1, GLM-5.3, Hy4, Hydra-1, Inkling-2, Bonsai-2.5, LFM3) with verified Jinja templates and tool-call parsers. | `src/llama-arch.cpp`, `src/models/nemochonk.cpp`, `common/chat.cpp`, `common/parsers/muse.cpp` (+4) | `test-chat` (quick), `test-llama-archs` (quick) |
| `anti-drift-ledger-and-site-truth` | L6 Governance & Benchmark Truth | Enforce single-source benchmark truth (bench.sqlite -> site JSON + HQ Live), machine-readable R&D backlog (rd-queue.json), zero prod leaks, zero Claude trailers, and zero docs drift. | `docs/facts/capabilities.json`, `docs/CAPABILITIES.md`, `docs/adr/ADR-001-brollama-rename.md`, `tools/ship_gate.py` (+1) | `docs_drift` (quick), `owner_files` (quick), `claude_trailers` (quick), `dl_api_hygiene` (quick), `tidy_hygiene` (quick), `strings_hygiene` (quick), `python_lint_and_tools` (quick), `parent_ledger_and_site` (quick) |

## Machine-Readable Requirements Summary

### `exl3-fitq2-vulkan-cpu` (L1/L2 Quantization & Kernels)
- **Promise:** Run native EXL3 (3INST/MCG/MUL1/MUL24-INT8), FITQ v1.0, and FITQ 2.0 (fq0p5..fq6) models on Vulkan and CPU with bit-exact parity and local $0 quantization.
- **Requirements:** `{"codebooks": ["3INST", "MCG", "MUL1", "MUL24_INT8", "FITQ_SYAV", "FITQ_SPLIT", "FITQ2"], "ggml_type_id": 203, "ppl_parity_delta": 0.0, "zero_env_vars": true}`
- **Owner files:** `ggml/src/ggml-exl3.h`, `ggml/src/ggml-exl3.c`, `ggml/src/ggml-cpu/exl3-simd.h`, `ggml/src/ggml-vulkan/vulkan-shaders/exl3_common.glsl`, `ggml/src/ggml-vulkan/vulkan-shaders/exl3_mul_mat_vec.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/exl3_mul_mat_gu.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/exl3_mul_mat_id.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/exl3_mul_mm_cm1_i8.comp`, `tools/quantize-exl3/quantize-exl3.cpp`, `tools/quantize-exl3/fitq_encoder.hpp`, `scripts/convert_fitq_to_gguf.py`, `tests/test-exl3.cpp`

### `ftq-trellis-202` (L1/L2 Quantization & Kernels)
- **Promise:** Run clean-room MITNC GGML_TYPE_FTQ (type 202) 57-level mixed-bitrate trellis weights natively on CPU and Vulkan.
- **Requirements:** `{"ggml_type_id": 202, "zero_env_vars": true}`
- **Owner files:** `ggml/src/ggml-ftq.h`, `ggml/src/ggml-ftq.c`, `tests/test-ftq.cpp`

### `df11-lossless-bf16-ple-simd` (L1 Compression & SIMD)
- **Promise:** Decode lossless DF11 BF16 PLE tables with 0 bit error across scalar, AVX2, AVX-512 (split-TU on MSVC/GCC), and ARM64 NEON plus 3-slot async lookahead.
- **Requirements:** `{"async_lookahead_slots": 3, "bit_error_max": 0, "isas": ["scalar", "avx2", "avx512", "neon"]}`
- **Owner files:** `src/llama-df11.h`, `src/arifi/df11_simd.h`, `src/arifi/df11_simd_avx2.cpp`, `src/arifi/df11_simd_avx512.cpp`, `tests/test-df11.cpp`

### `portable-cpu-variants-and-simd` (L2/L6 Portability & CPU SIMD)
- **Promise:** Ship portable multi-variant CPU plugins (GGML_BACKEND_DL + GGML_CPU_ALL_VARIANTS with OSXSAVE/XCR0 gating) plus AVX-512 ZMM Q5_0/Q8_0/Q4_K vec_dot, ARM64 NEON quantize_row_q8_K, and SIMD GroupNorm/IM2COL/Conv2D.
- **Requirements:** `{"build_shared_libs_with_dl": true, "cpu_tbo_zero_failures": true, "osxsave_xcr0_guarded": true}`
- **Owner files:** `ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp`, `ggml/src/ggml-cpu/arch/x86/quants.c`, `ggml/src/ggml-cpu/arch/arm/quants.c`, `ggml/src/ggml-cpu/ops.cpp`, `ggml/src/ggml-cpu/CMakeLists.txt`, `.github/workflows/arifi-release.yml`

### `vulkan-cross-vendor-and-device-lost` (L2/L6 Vulkan Reliability)
- **Promise:** Scope RDNA3/4-specific Vulkan heuristics to AMD vendor ID (leaving Intel Arc/NVIDIA clean) and return GGML_STATUS_FAILED cleanly on VK_ERROR_DEVICE_LOST without SIGSEGV.
- **Requirements:** `{"amd_vendor_scoped_defaults": ["mmvq_a_hoist", "cm1_int_min_n", "MMID_BN32", "MMID_L_BS256", "moe_packed_effective_maxn"], "device_lost_no_segfault": true, "zero_driver_bug_workarounds": true}`
- **Owner files:** `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml/src/ggml-vulkan/ggml-vulkan-types.h`

### `vulkan-voice-studio-hotspots` (L2 Vulkan Compute Kernels (SisLlama Voice/Studio))
- **Promise:** Accelerate voice, music, and diffusion audio pipelines on Vulkan with generalized 1-axis/dim-0 Snake2D fusion, portable small-Cout (1..8) halo-tiled CONV_2D[_ADD], and large-N CoopMat1 MUL_MAT + bias/residual ADD(+ADD) epilogue fusion at exact 0.0000 LLM PPL parity.
- **Requirements:** `{"conv2d_small_oc_max_oc": 8, "mm_add_large_n_preserves_add_rms_norm": true, "ppl_parity_delta": 0.0, "snake_axes": ["dim0", "dim1", "dim2", "scalar"]}`
- **Owner files:** `ggml/src/ggml-vulkan/vulkan-shaders/snake.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/conv2d_small_oc.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp`, `ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq_cm1.comp`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `tests/test-backend-ops.cpp`

### `speculative-adaptive-ocyroe-sam` (L4 Speculative Decoding)
- **Promise:** Accelerate decode losslessly across DFlash2, D-MTP, 0-KV DFly2, DSpark, DSpine, SoloSpec, Ocyroe 2-branch trees, and 1M lazy SAM suffix matching with tile-cliff-aware adaptive n_max.
- **Requirements:** `{"bit_exact_greedy": true, "distribution_exact_sampling": true, "multi_slot_uniform_block_grouping": true}`
- **Owner files:** `common/speculative.cpp`, `common/speculative-adaptive.h`, `common/arifi-sam.h`, `src/models/dflash2.cpp`, `ggml/src/ggml-vulkan/vulkan-shaders/gdn_replay_store.comp`, `tests/test-speculative-adaptive.cpp`, `tests/test-speculative-rejection-sampling.cpp`

### `nested-moe-and-nvme-pool` (L3 Memory & Offload)
- **Promise:** Stream 220B-763B MoEs off NVMe with SLRU + async L+1 lookahead + 1536 MiB WDDM host-RAM floor, slice prefix experts zero-copy via --max-experts, and apply shape-matched --slim-trunk quantized overlays without re-writing MoE experts.
- **Requirements:** `{"nested_moe_flag": "--max-experts", "slim_trunk_flag": "--slim-trunk", "wddm_stage_margin_mib_min": 1536}`
- **Owner files:** `src/llama-moe-pool.cpp`, `src/llama-moe-pool.h`, `src/llama-model-loader.cpp`, `common/arg.cpp`, `tests/test-alloc.cpp`

### `nvme-kv-rs-checkpoints-and-akvc` (L3/L5 Persistent NVMe KV & Recurrent State)
- **Promise:** Persist full KV + recurrent-state (GDN/Mamba) + speculative checkpoints to NVMe via crash-safe async FIFO --cache-disk-dir (.akvc) and 5-second llama_state_seq_save_file/load_file checkpoints (scripts/kv_checkpoint_bench.py + abba_bench.py --ckpt) so 32K-1M benches and multi-turn agents never re-prefill from scratch.
- **Requirements:** `{"async_fifo_disk_save": true, "fingerprint_64bit_isolation": true, "recurrent_state_included": true}`
- **Owner files:** `tools/server/server-context.cpp`, `src/llama-context.cpp`, `common/arg.cpp`

### `model-archs-and-chat-parsers` (L4/L6 Model & Tool-Call Support)
- **Promise:** Support all 17+ ArifiLabs model families (including Qwen4, NemoChonk/Mistral 5, Muse-Glimmer-1.5, DeepSeek-V4.1, GLM-5.3, Hy4, Hydra-1, Inkling-2, Bonsai-2.5, LFM3) with verified Jinja templates and tool-call parsers.
- **Requirements:** `{"arch_tests_pass": true, "chat_parser_tests_pass": true}`
- **Owner files:** `src/llama-arch.cpp`, `src/models/nemochonk.cpp`, `common/chat.cpp`, `common/parsers/muse.cpp`, `models/templates/mistralai-NemoChonk.jinja`, `models/templates/muse-glimmer-1.5.jinja`, `tests/test-chat.cpp`, `tests/test-llama-archs.cpp`

### `anti-drift-ledger-and-site-truth` (L6 Governance & Benchmark Truth)
- **Promise:** Enforce single-source benchmark truth (bench.sqlite -> site JSON + HQ Live), machine-readable R&D backlog (rd-queue.json), zero prod leaks, zero Claude trailers, and zero docs drift.
- **Requirements:** `{"docs_capabilities_exact_match": true, "rd_queue_valid_schema": true, "zero_claude_trailers": true, "zero_prod_leaks": true}`
- **Owner files:** `docs/facts/capabilities.json`, `docs/CAPABILITIES.md`, `docs/adr/ADR-001-brollama-rename.md`, `tools/ship_gate.py`, `.githooks/pre-push`
