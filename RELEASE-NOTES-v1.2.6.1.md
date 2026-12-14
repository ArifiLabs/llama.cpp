# ArifiLabs `llama.cpp` `v1.2.6.1-b13125` (Hotfix Release)

This hotfix release on top of [`v1.2.6-b13122`](https://github.com/ArifiLabs/llama.cpp/releases/tag/v1.2.6-b13122) ships two focused community and Windows packaging fixes with zero changes to Vulkan compute kernels:

### What's Fixed
1. **In-File Bundled NextN MTP GGUF Loader Fix (`cfb842119e`):**
   - Fixes `error loading model hyperparameters: key qwen4exp.attention.compress_ratios has wrong array length; expected 41, got 40` when loading community GGUFs (such as the Dondon Qwen4 quant) whose converter writes trunk-only per-layer arrays (`compress_ratios`, `recurrent_layers`) while bundling an in-file NextN MTP layer.
   - `llama-model-loader.cpp` now cleanly accepts `len == n_layer < n_layer_all` and replicates the tail entry onto bundled NextN layers (matching the existing sidecar MTP path). Huge thanks to `@lightning0sun` for the exact reproduction and root-cause report!
2. **Self-Contained Windows Release ZIP via Static BoringSSL (`d8071ddfe1`):**
   - Builds the official Windows x64 Vulkan release archive with `-DLLAMA_BUILD_BORINGSSL=ON` and adds a clean-PATH Windows ZIP smoke test in CI, eliminating `0xC0000135` missing `libssl-3-x64.dll` startup errors on machines without a system OpenSSL installation.

### Full Downloads & Interactive Benchmarks
- **Binaries attached below:** Windows x64 Portable Vulkan ZIP (`arifilabs-llama.cpp-v1.2.6.1-b13125-win-x64-vulkan.zip`), Linux x64 Portable Vulkan tar.gz (`arifilabs-llama.cpp-v1.2.6.1-b13125-linux-x64-vulkan.tar.gz`), and `SHA256SUMS.txt`.
- **Interactive 2K -> 1M Model Lab & Benchmarks:** https://arifilabs.com/llama-cpp/
- **Full Changelog:** https://github.com/ArifiLabs/llama.cpp/compare/v1.2.6-b13122...v1.2.6.1-b13125
