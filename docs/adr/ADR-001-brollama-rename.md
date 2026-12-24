# ADR-001: Rename ArifiLabs/llama.cpp to BroLlama for v1.4.0 Launch

- **Status:** Accepted (Founder decision 2026-12-24; prep on private `v1.3.1-dev`, cutover at `v1.4.0` public launch)
- **Deciders:** President (Arifi Labs), Company Lane, BroLlama Engine Lane (X1), SisLlama Voice Lane (SER7)
- **Related:** `00-lanes/work/brollama-rename-and-page-rework-plan.md`, `docs/facts/capabilities.json`

## Context
Our portable Vulkan local LLM engine has diverged far beyond an upstream `llama.cpp` fork (native EXL3/FITQ 2.0/FTQ trellis kernels, 1M-context PHOTON v2/QSA, DF11 lossless BF16 PLE, NVMe MoE streaming up to 763B, 8 speculative drafter families, and portable multi-variant CPU plugins). Shipping under the generic name `ArifiLabs/llama.cpp` blurs brand identity and creates confusion with upstream `ggml-org/llama.cpp`.

## Decision
1. **Brand & Companion Pairing:** Rename our public LLM engine from `ArifiLabs/llama.cpp` to **BroLlama** (paired with **SisLlama** for `llama-voice.cpp`) starting with our next public release **`v1.4.0`** (all stacked work currently on private `v1.3.1-dev` ships directly as `v1.4.0`).
2. **Coordinated Single Cutover (No Mid-Cycle Breakage):** Do NOT rename the GitHub repository, rewrite live `v1.3.0` site-data (`origin/site-data/v1.3.0`), or break existing release URLs mid-cycle. Keep `v1.3.0` prod exports 100% compatible until Company Lane flips GitHub (`ArifiLabs/BroLlama` / `ArifiLabs/brollama.cpp`), `arifilabs.com` 301 redirects, Hugging Face, and social channels together at `v1.4.0`.
3. **CLI & Binary Naming:**
   - Primary user-facing CLI entrypoints for `v1.4.0`: `brollama` (interactive/one-shot + `brollama bench --igpu` everyday-iGPU benchmark & shareable receipt mode) and `brollama-server` (OpenAI-compatible server + WebUI).
   - Upstream compatibility shims: ship thin symlinks/wrapper binaries (`llama-cli`, `llama-server`, `llama-completion`, `llama-perplexity`, `llama-quantize-exl3`) for one major cycle (`v1.4.x`) so existing automation, `SisLlama` (`llama-voice.cpp`), and scripts keep working without silent breakage.
   - Internal C/C++ library ABI (`libggml-*`, `libllama`, `GGML_BACKEND_DL=ON` multi-variant plugins) remains 100% upstream-compatible so `SisLlama` consumes staged `libggml` plugins with zero source forks.
4. **License Retention:** Preserve **`MITNC-1.0`** on all ArifiLabs additions layered over upstream `MIT` (zero AGPL/GPL contamination).
5. **Shrink-on-Replace & Zero-Drift Hygiene:** When cutover lands, remove stale `ArifiLabs/llama.cpp` branding from user-facing banners, README templates, and `capabilities.json` in the same PR (zero dead aliases, zero warnings, enforced by `tools/ship_gate.py`).

## Verification & Rollback
- **Gates:** `python tools/ship_gate.py --full`, `docs/catalog/site_data_validator.py --channel prod` (blocks any premature `v1.4.0` leak into `v1.3.0` prod JSON), and `brollama bench --igpu --selftest`.
- **Rollback:** Because the `v1.3.0` `site-data/v1.3.0` branch and GitHub links remain untouched until cutover day, rollback before launch is zero-cost; post-launch rollback is preserved via GitHub repo redirects and 1-cycle `llama-*` shims.
