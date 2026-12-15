# ArifiLabs Canonical Converters & Codecs (`tools/arifi-converters/`)

Single source of truth for every custom Hugging Face / Safetensors / LoRA / DF11 converter maintained by ArifiLabs.
Legacy paths under `scripts/` remain as lightweight forwarding shims so existing docs and recipes keep working unchanged.

> **Ready-Made Artifact Policy:** Users do NOT need to run these converters manually — every artifact below is already published verified with `SHA256SUMS.txt` on [huggingface.co/ArifiLabs](https://huggingface.co/ArifiLabs). These scripts exist for full reproducibility and custom user checkpoints.

| Script | Purpose | Ready-Made Hugging Face Repo | Upstream Credit |
|---|---|---|---|
| `convert_dmtp_to_gguf.py` | Convert Qwen4 D-MTP checkpoints to portable Vulkan GGUF | `ArifiLabs/Qwen4-35B-A3B-DMTP-GGUF` | `Piggy12/Qwen4-35B-A3B-dmtp` |
| `convert_dfly2_glm53_to_gguf.py` | Convert GLM-5.3 0-KV DFly2-B6 drafter to GGUF | `ArifiLabs/GLM-5.3-Flash-DFly2-B6-GGUF` | `AngelSlim/GLM-5.3-Flash-DFly2-B6` |
| `convert_solospec_lora_to_gguf.py` | Zero-torch SoloSpec LoRA -> GGUF (auto GDN grouped-V reorder) | `ArifiLabs/Qwen3.8-27B-SoloSpec-GGUF` | `SoloSpec` / `Qwen3.8-27B` |
| `df11_ple_codec.py` | Reference Python DF11 BF16 4-stream Huffman encoder/decoder (for multi-GB shards prefer native `bin/llama-df11`) | `ArifiLabs/Qwen4-35B-A3B-PLE-DF11` | DFloat11 (`arXiv:2504.11651`) / `unsloth/Qwen4-35B-A3B-GGUF` |
