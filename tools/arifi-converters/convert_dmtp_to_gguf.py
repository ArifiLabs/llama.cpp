#!/usr/bin/env python3
"""Convert Piggy12/Qwen4-35B-A3B-dmtp (and compatible HC DFlash2/DMTP checkpoints) to GGUF.

Produces a clean LLM_ARCH_DFLASH GGUF with:
  - Qwen4 GatedResidual hyper-connections (hc_count=4, hc_low_rank=256)
  - Folded +1.0 zero-centered gammas (hidden_norm, q_norm, k_norm, hc_norm)
  - Unfolded standard RMSNorm for mtp_prefix_conditioner.norm (zero_centered_gamma=false)
  - Merged hc_{attn,ffn}_down_inject weights (saves 10 matmuls/block)
  - Exact post_next_hc_mix target layer taps ([0,10,20,30,39] -> [1,11,21,31,40])
  - Native DFlash2 grouped convolutions + rank-256 top-16 candidate selector
  - Tokenizer copied from the matching target/draft GGUF with mask_token_id=248280
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType  # noqa: E402


def load_safetensors_bf16(path: Path) -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        data_offset = 8 + header_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            dtype = meta["dtype"]
            shape = meta["shape"]
            f.seek(data_offset + start)
            buf = f.read(end - start)
            if dtype == "BF16":
                u16 = np.frombuffer(buf, dtype=np.uint16)
                arr = (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
            elif dtype == "F16":
                arr = np.frombuffer(buf, dtype=np.float16).astype(np.float32).reshape(shape)
            elif dtype == "F32":
                arr = np.frombuffer(buf, dtype=np.float32).reshape(shape).copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")
            tensors[name] = arr
    return tensors


def copy_tokenizer_from_gguf(writer: GGUFWriter, src_gguf: Path, mask_token_id: int) -> None:
    reader = GGUFReader(str(src_gguf))
    copied = 0
    has_mask = False
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        if key == "tokenizer.ggml.mask_token_id":
            writer.add_uint32(key, mask_token_id)
            has_mask = True
            copied += 1
            continue
        val_type = field.types[0]
        contents = field.contents()
        if val_type == gguf.GGUFValueType.STRING:
            writer.add_string(key, str(contents))
        elif val_type == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(contents))
        elif val_type == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(contents))
        elif val_type == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(contents))
        elif val_type == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(contents))
        elif val_type == gguf.GGUFValueType.ARRAY:
            elem_type = field.types[1]
            if elem_type == gguf.GGUFValueType.STRING:
                writer.add_array(key, [str(x) for x in contents])
            elif elem_type == gguf.GGUFValueType.FLOAT32:
                writer.add_array(key, [float(x) for x in contents])
            elif elem_type == gguf.GGUFValueType.INT32:
                writer.add_array(key, [int(x) for x in contents])
            elif elem_type == gguf.GGUFValueType.UINT32:
                writer.add_array(key, [int(x) for x in contents])
            else:
                raise ValueError(f"Unsupported tokenizer array elem type {elem_type} for {key}")
        else:
            raise ValueError(f"Unsupported tokenizer field type {val_type} for {key}")
        copied += 1
    if not has_mask:
        writer.add_uint32("tokenizer.ggml.mask_token_id", mask_token_id)
    print(f"Copied {copied} tokenizer.* metadata fields from {src_gguf.name} (mask_token_id={mask_token_id})")


def add_tensor_quant(
    writer: GGUFWriter,
    name: str,
    arr_f32: np.ndarray,
    out_type: str,
    keep_f32: bool = False,
    keep_f16: bool = False,
) -> None:
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if keep_f32 or arr.ndim == 1:
        writer.add_tensor(name, arr, raw_dtype=GGMLQuantizationType.F32)
        return
    if keep_f16 or out_type == "f16":
        writer.add_tensor(name, arr.astype(np.float16), raw_dtype=GGMLQuantizationType.F16)
        return
    if out_type == "bf16":
        q = gguf.quants.quantize(arr, GGMLQuantizationType.BF16)
        writer.add_tensor(name, q, raw_dtype=GGMLQuantizationType.BF16)
        return
    if out_type == "q8_0":
        if arr.shape[-1] % 32 == 0:
            q = gguf.quants.quantize(arr, GGMLQuantizationType.Q8_0)
            writer.add_tensor(name, q, raw_dtype=GGMLQuantizationType.Q8_0)
        else:
            writer.add_tensor(name, arr.astype(np.float16), raw_dtype=GGMLQuantizationType.F16)
        return
    raise ValueError(f"Unsupported out_type: {out_type}")


def convert(model_dir: Path, tokenizer_gguf: Path, out_path: Path, out_type: str) -> None:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    dc = cfg["dflash_config"]
    zcg = dc.get("zero_centered_gamma") or {}

    n_layer = int(cfg["num_hidden_layers"])
    n_embd = int(cfg["hidden_size"])
    n_ff = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    n_ctx = int(cfg.get("max_position_embeddings", 262144))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(cfg.get("rope_theta", 1e7))
    partial_rotary = float(cfg.get("partial_rotary_factor", dc.get("partial_rotary_factor", 1.0)))
    n_rot = int(round(head_dim * partial_rotary))

    hc_count = int(dc["hc_count"])
    hc_lowrank = int(dc["hc_lowrank"])
    block_size = int(dc.get("block_size", cfg.get("block_size", 8)))
    conv_k = int(dc["conv_kernel_size"])
    conv_g = int(dc["conv_group_size"])
    sel_rank = int(dc["selector_rank"])
    sel_topk = int(dc["selector_top_k"])
    mask_token_id = int(dc["mask_token_id"])
    consecutive_mask = dc.get("mask_mode") == "consecutive"
    is_causal = bool(dc.get("is_causal", cfg.get("is_causal", False)))
    swa_window = int(dc.get("swa_window_size", cfg.get("sliding_window", 0)))
    layer_types = cfg.get("layer_types", ["full_attention"] * n_layer)
    swa_pattern = [lt == "sliding_attention" for lt in layer_types]
    clip_mlp = float(dc.get("clip_mlp_output") or 0.0)

    # Target layer taps:
    # In SGLang Qwen4ExpModel, feature_source="post_next_hc_mix" with completed layer IDs
    # [0, 10, 20, 30, 39] captures layers[id+1].attn_hc.mix for id < n_target_layers-1,
    # and final head_hc.mix (layer index n_target_layers = 40) for id == n_target_layers-1.
    raw_target_layers = [int(x) for x in dc["target_layer_ids"]]
    feature_source = dc.get("feature_source", dc.get("target_hidden_source", "post_next_hc_mix"))
    if feature_source == "post_next_hc_mix":
        target_layers_gguf = [lid + 1 for lid in raw_target_layers]
        target_hidden_reduction = "next_layer_mix"
    else:
        target_layers_gguf = raw_target_layers
        target_hidden_reduction = "stream_mean"

    mtp_prefix = bool(dc.get("mtp_prefix") or dc.get("mtp_t1_residual") or dc.get("mtp"))
    mtp_prefix_rank = int(dc.get("mtp_t1_residual_rank", dc.get("mtp_prefix_rank", 256)))

    print(f"Loading safetensors from {model_dir / 'model.safetensors'} ...")
    st = load_safetensors_bf16(model_dir / "model.safetensors")
    print(f"Loaded {len(st)} tensors. Converting to {out_path} (out_type={out_type}) ...")

    writer = GGUFWriter(str(out_path), arch="dflash")
    writer.add_type(gguf.GGUFType.MODEL)
    writer.add_name("Qwen4-35B-A3B-DMTP")
    writer.add_string("general.license", "apache-2.0")
    writer.add_uint32("general.quantization_version", gguf.GGML_QUANT_VERSION)

    ftype_map = {
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
    }
    writer.add_file_type(ftype_map[out_type])

    # Core architecture hparams
    writer.add_uint32("dflash.block_count", n_layer)
    writer.add_uint32("dflash.context_length", n_ctx)
    writer.add_uint32("dflash.embedding_length", n_embd)
    writer.add_uint32("dflash.feed_forward_length", n_ff)
    writer.add_uint32("dflash.attention.head_count", n_head)
    writer.add_uint32("dflash.attention.head_count_kv", n_head_kv)
    writer.add_uint32("dflash.attention.key_length", head_dim)
    writer.add_uint32("dflash.attention.value_length", head_dim)
    writer.add_float32("dflash.attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_float32("dflash.rope.freq_base", rope_theta)
    writer.add_uint32("dflash.rope.dimension_count", n_rot)
    # Degenerate M-RoPE sections matching Qwen4 text positions [p, p, p, 0] with NeoX half-split over n_rot=64
    writer.add_array("dflash.rope.dimension_sections", [n_rot // 2, 0, 0, 0])

    # Sliding window + non-causal attention
    writer.add_bool("dflash.attention.causal", is_causal)
    if swa_window > 0 and any(swa_pattern):
        writer.add_uint32("dflash.attention.sliding_window", swa_window)
        writer.add_array("dflash.attention.sliding_window_pattern", swa_pattern)

    # Qwen4 GatedResidual Hyper-Connections
    writer.add_uint32("dflash.hyper_connection.count", hc_count)
    writer.add_uint32("dflash.hyper_connection.low_rank", hc_lowrank)

    # DFlash2 + DMTP contract
    writer.add_uint32("dflash.block_size", block_size)
    writer.add_uint32("dflash.conv_kernel_size", conv_k)
    writer.add_uint32("dflash.conv_group_size", conv_g)
    writer.add_uint32("dflash.selector_rank", sel_rank)
    writer.add_uint32("dflash.selector_top_k", sel_topk)
    writer.add_float32("dflash.logit_scale", 1.0)
    writer.add_array("dflash.target_layers", target_layers_gguf)
    writer.add_string("dflash.target_hidden_reduction", target_hidden_reduction)
    writer.add_uint32("dflash.mask_token_id", mask_token_id)
    writer.add_bool("dflash.consecutive_mask", consecutive_mask)
    writer.add_bool("dflash.mtp_prefix", mtp_prefix)
    writer.add_uint32("dflash.mtp_prefix_rank", mtp_prefix_rank)
    if clip_mlp > 0.0:
        writer.add_float32("dflash.clip_mlp_output", clip_mlp)

    copy_tokenizer_from_gguf(writer, tokenizer_gguf, mask_token_id)

    consumed: set[str] = set()

    def take(name: str) -> np.ndarray:
        assert name in st, f"Missing expected tensor: {name}"
        consumed.add(name)
        return st[name]

    fold_hidden = bool(zcg.get("hidden_norm", False))
    fold_block = bool(zcg.get("block_norms", False))
    fold_hc = bool(zcg.get("hc_norm", False))
    fold_mtp = bool(dc.get("mtp_t1_residual_norm_zero_centered_gamma", False))
    assert not fold_mtp, "Unexpected zero-centered gamma on mtp_prefix_conditioner.norm"

    # Top-level encoder projection + hidden norm
    add_tensor_quant(writer, "fc.weight", take("fc.weight"), out_type)
    hn = take("hidden_norm.weight")
    add_tensor_quant(writer, "enc.output_norm.weight", hn + 1.0 if fold_hidden else hn, out_type, keep_f32=True)

    # Final HC mixer (replaces output_norm; zero-centered grouped norm reshaped to [hc, n_embd] -> GGML [n_embd, hc])
    hcn = take("hc_mixer.hc_norm.weight")
    hcn = (hcn + 1.0 if fold_hc else hcn).reshape(hc_count, n_embd)
    add_tensor_quant(writer, "output_hc_norm.weight", hcn, out_type, keep_f32=True)
    add_tensor_quant(writer, "output_hc_down.weight", take("hc_mixer.input_mix_weight_down.weight"), out_type)
    add_tensor_quant(writer, "output_hc_up.weight", take("hc_mixer.input_mix_weight_up.weight"), out_type)

    # Candidate selector
    add_tensor_quant(writer, "selector_hidden.weight", take("candidate_selector.hidden_projection.weight"), out_type)
    add_tensor_quant(writer, "selector_predecessor.weight", take("candidate_selector.predecessor_codebook"), out_type)
    add_tensor_quant(writer, "selector_successor.weight", take("candidate_selector.successor_codebook"), out_type)

    # MTP T1 low-rank linear residual conditioner (small: keep norm F32 and down/up F16 for max accuracy!)
    if mtp_prefix:
        add_tensor_quant(writer, "mtp_prefix_norm.weight", take("mtp_prefix_conditioner.norm.weight"), out_type, keep_f32=True)
        add_tensor_quant(writer, "mtp_prefix_down.weight", take("mtp_prefix_conditioner.down_proj.weight"), out_type, keep_f16=True)
        add_tensor_quant(writer, "mtp_prefix_up.weight", take("mtp_prefix_conditioner.proj.weight"), out_type, keep_f16=True)

    # 5 HC + DFlash2 layers
    for i in range(n_layer):
        p = f"layers.{i}"

        # Attention HC (merge down [256, 8192] + inject [4, 8192] -> [260, 8192])
        an = take(f"{p}.attn_hc.hc_norm.weight")
        an = (an + 1.0 if fold_hc else an).reshape(hc_count, n_embd)
        add_tensor_quant(writer, f"blk.{i}.hc_attn_norm.weight", an, out_type, keep_f32=True)
        adown_inj = np.concatenate(
            [take(f"{p}.attn_hc.input_mix_weight_down.weight"), take(f"{p}.attn_hc.block_inject_weight.weight")],
            axis=0,
        )
        add_tensor_quant(writer, f"blk.{i}.hc_attn_down_inject.weight", adown_inj, out_type)
        add_tensor_quant(writer, f"blk.{i}.hc_attn_up.weight", take(f"{p}.attn_hc.input_mix_weight_up.weight"), out_type)

        # FFN HC (merge down + inject -> [260, 8192])
        fn = take(f"{p}.mlp_hc.hc_norm.weight")
        fn = (fn + 1.0 if fold_hc else fn).reshape(hc_count, n_embd)
        add_tensor_quant(writer, f"blk.{i}.hc_ffn_norm.weight", fn, out_type, keep_f32=True)
        fdown_inj = np.concatenate(
            [take(f"{p}.mlp_hc.input_mix_weight_down.weight"), take(f"{p}.mlp_hc.block_inject_weight.weight")],
            axis=0,
        )
        add_tensor_quant(writer, f"blk.{i}.hc_ffn_down_inject.weight", fdown_inj, out_type)
        add_tensor_quant(writer, f"blk.{i}.hc_ffn_up.weight", take(f"{p}.mlp_hc.input_mix_weight_up.weight"), out_type)

        # DFlash2 grouped convolutions (base_kernel already identity-folded, keep F32)
        add_tensor_quant(writer, f"blk.{i}.attn_conv_base", take(f"{p}.attention_conv.base_kernel"), out_type, keep_f32=True)
        add_tensor_quant(writer, f"blk.{i}.attn_conv_proj.weight", take(f"{p}.attention_conv.kernel_projection.weight"), out_type)
        add_tensor_quant(writer, f"blk.{i}.ffn_conv_base", take(f"{p}.mlp_conv.base_kernel"), out_type, keep_f32=True)
        add_tensor_quant(writer, f"blk.{i}.ffn_conv_proj.weight", take(f"{p}.mlp_conv.kernel_projection.weight"), out_type)

        # Attention Q/K/V/O + output_gate_proj + QK norms
        add_tensor_quant(writer, f"blk.{i}.attn_q.weight", take(f"{p}.self_attn.q_proj.weight"), out_type)
        add_tensor_quant(writer, f"blk.{i}.attn_gate.weight", take(f"{p}.self_attn.output_gate_proj.weight"), out_type)
        add_tensor_quant(writer, f"blk.{i}.attn_k.weight", take(f"{p}.self_attn.k_proj.weight"), out_type)
        add_tensor_quant(writer, f"blk.{i}.attn_v.weight", take(f"{p}.self_attn.v_proj.weight"), out_type)
        add_tensor_quant(writer, f"blk.{i}.attn_output.weight", take(f"{p}.self_attn.o_proj.weight"), out_type)
        qn = take(f"{p}.self_attn.q_norm.weight")
        kn = take(f"{p}.self_attn.k_norm.weight")
        add_tensor_quant(writer, f"blk.{i}.attn_q_norm.weight", qn + 1.0 if fold_block else qn, out_type, keep_f32=True)
        add_tensor_quant(writer, f"blk.{i}.attn_k_norm.weight", kn + 1.0 if fold_block else kn, out_type, keep_f32=True)

        # MLP SwiGLU
        add_tensor_quant(writer, f"blk.{i}.ffn_gate.weight", take(f"{p}.mlp.gate_proj.weight"), out_type)
        add_tensor_quant(writer, f"blk.{i}.ffn_up.weight", take(f"{p}.mlp.up_proj.weight"), out_type)
        add_tensor_quant(writer, f"blk.{i}.ffn_down.weight", take(f"{p}.mlp.down_proj.weight"), out_type)

    leftover = sorted(set(st.keys()) - consumed)
    if leftover:
        raise RuntimeError(f"Unconsumed safetensors weights: {leftover}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"WROTE {out_path} ({size_mb:.1f} MiB, consumed all {len(consumed)}/{len(st)} tensors, target_layers={target_layers_gguf})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-gguf", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--outtype", choices=["f16", "bf16", "q8_0"], default="q8_0")
    args = ap.parse_args()
    convert(args.model_dir, args.tokenizer_gguf, args.out, args.outtype)


if __name__ == "__main__":
    main()
