#!/usr/bin/env python3
"""Convert AngelSlim/GLM-5.3-Flash-DFly2-B6 (DFlyGlm53DraftModel) safetensors to GGUF.

Pure stdlib + numpy + repo gguf-py (zero torch dependency).
Copies tokenizer metadata from a target GLM-5.3-Flash GGUF (--vocab-gguf) so
the draft GGUF shares the exact target vocabulary and runs natively with
ArifiLabs llama.cpp (--spec-type draft-dfly2 / draft-dflash -md <dfly2.gguf>)
with ZERO extra draft KV cache.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
import gguf  # noqa: E402
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType  # noqa: E402


def bf16_bytes_to_f32(raw: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


class ShardedSafetensors:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx_path = model_dir / "model.safetensors.index.json"
        self.weight_map: Dict[str, str] = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        self._headers: Dict[str, Tuple[int, dict]] = {}
        self._files: Dict[str, object] = {}

    def _open(self, shard: str):
        if shard not in self._files:
            f = open(self.model_dir / shard, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
            self._headers[shard] = (8 + hlen, hdr)
            self._files[shard] = f
        return self._files[shard], self._headers[shard]

    def read_f32(self, key: str) -> np.ndarray:
        shard = self.weight_map[key]
        f, (boff, hdr) = self._open(shard)
        info = hdr[key]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        s0, s1 = info["data_offsets"]
        f.seek(boff + s0)
        raw = f.read(s1 - s0)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "BF16":
            return bf16_bytes_to_f32(raw, shape)
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        raise ValueError(f"Unsupported dtype {dtype} for {key}")

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()


def copy_tokenizer_metadata(writer: GGUFWriter, vocab_gguf: Path) -> None:
    reader = GGUFReader(str(vocab_gguf))
    copied = 0
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        ft = field.types[0]
        if ft == gguf.GGUFValueType.ARRAY:
            elem_t = field.types[1]
            if elem_t == gguf.GGUFValueType.STRING:
                vals = [bytes(field.parts[i]).decode("utf-8") for i in field.data]
                writer.add_array(key, vals)
            else:
                vals = [field.parts[i].tolist()[0] for i in field.data]
                writer.add_array(key, vals)
        elif ft == gguf.GGUFValueType.STRING:
            val = bytes(field.parts[field.data[0]]).decode("utf-8")
            writer.add_string(key, val)
        elif ft == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.parts[field.data[0]].tolist()[0]))
        elif ft == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.parts[field.data[0]].tolist()[0]))
        elif ft == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(field.parts[field.data[0]].tolist()[0]))
        elif ft == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.parts[field.data[0]].tolist()[0]))
        else:
            continue
        copied += 1
    print(f"Copied {copied} tokenizer.* metadata keys from {vocab_gguf.name}", flush=True)


def to_out_tensor(arr_f32: np.ndarray, force_f32: bool, out_type: str) -> Tuple[np.ndarray, GGMLQuantizationType]:
    if force_f32 or arr_f32.ndim < 2:
        return np.ascontiguousarray(arr_f32, dtype=np.float32), GGMLQuantizationType.F32
    if out_type == "f32":
        return np.ascontiguousarray(arr_f32, dtype=np.float32), GGMLQuantizationType.F32
    arr_f16 = arr_f32.astype(np.float16)
    if not np.isfinite(arr_f16).all():
        print("  WARN: F16 overflow detected, keeping tensor in F32", flush=True)
        return np.ascontiguousarray(arr_f32, dtype=np.float32), GGMLQuantizationType.F32
    return np.ascontiguousarray(arr_f16, dtype=np.float16), GGMLQuantizationType.F16


def convert(model_dir: Path, vocab_gguf: Path, out_path: Path, out_type: str = "f16") -> None:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    dcfg = cfg["dflash_config"]
    hccfg = dcfg["hidden_correction"]
    acfg = hccfg["attentive"]

    n_layer = int(cfg["num_hidden_layers"])
    n_embd = int(cfg["hidden_size"])
    n_head = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg["num_key_value_heads"])
    n_ff = int(cfg["intermediate_size"])
    n_ff_exp = int(cfg["moe_intermediate_size"])
    n_expert = int(cfg["n_routed_experts"])
    n_expert_used = int(cfg["num_experts_per_tok"])
    n_expert_shared = int(cfg["n_shared_experts"])
    q_lora_rank = int(cfg["q_lora_rank"])
    kv_lora_rank = int(cfg["kv_lora_rank"])
    qk_nope_head_dim = int(cfg["qk_nope_head_dim"])
    v_head_dim = int(cfg["v_head_dim"])
    hc_mult = int(cfg["hc_mult"])
    hc_iters = int(cfg["hc_sinkhorn_iters"])
    hc_eps = float(cfg["hc_eps"])
    rms_eps = float(cfg["rms_norm_eps"])
    vocab_size = int(cfg["vocab_size"])
    max_pos = int(cfg["max_position_embeddings"])
    swiglu_limit = float(cfg["swiglu_limit"])
    routed_scale = float(cfg["routed_scaling_factor"])
    target_kv_layers = [int(x) for x in dcfg["target_kv_layers"]]
    block_size = int(dcfg["block_size"])
    mask_token_id = int(dcfg["mask_token_id"])
    target_index_topk = int(dcfg["target_index_topk"])
    hc_inter = int(hccfg["intermediate_size"])
    hc_src_layer = int(acfg["source_layer"])
    if hc_src_layer < 0:
        hc_src_layer = n_layer + hc_src_layer

    arch = "dflash"
    writer = GGUFWriter(str(out_path), arch=arch, use_temp_file=False)
    writer.add_name("GLM-5.3-Flash-DFly2-B6")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if out_type == "f16" else gguf.LlamaFileType.ALL_F32)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    # Core architecture hparams (prefixed with "dflash.")
    writer.add_uint32(f"{arch}.context_length", max_pos)
    writer.add_uint32(f"{arch}.embedding_length", n_embd)
    writer.add_uint32(f"{arch}.block_count", n_layer)
    writer.add_uint32(f"{arch}.feed_forward_length", n_ff)
    writer.add_uint32(f"{arch}.attention.head_count", n_head)
    writer.add_uint32(f"{arch}.attention.head_count_kv", n_head_kv)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_uint32(f"{arch}.attention.key_length", kv_lora_rank)
    writer.add_uint32(f"{arch}.attention.value_length", kv_lora_rank)
    writer.add_uint32(f"{arch}.attention.key_length_mla", qk_nope_head_dim)
    writer.add_uint32(f"{arch}.attention.value_length_mla", v_head_dim)
    writer.add_uint32(f"{arch}.attention.q_lora_rank", q_lora_rank)
    writer.add_uint32(f"{arch}.attention.kv_lora_rank", kv_lora_rank)
    writer.add_uint32(f"{arch}.rope.dimension_count", 0)
    writer.add_uint32(f"{arch}.vocab_size", vocab_size)

    # MoE + mHC hparams (identical to glm5-next)
    writer.add_uint32(f"{arch}.expert_count", n_expert)
    writer.add_uint32(f"{arch}.expert_used_count", n_expert_used)
    writer.add_uint32(f"{arch}.expert_shared_count", n_expert_shared)
    writer.add_array(f"{arch}.expert_feed_forward_length", [n_ff_exp] * n_layer)
    writer.add_float32(f"{arch}.expert_weights_scale", routed_scale)
    writer.add_bool(f"{arch}.expert_weights_norm", bool(cfg["norm_topk_prob"]))
    writer.add_uint32(f"{arch}.expert_gating_func", 2)  # LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID
    writer.add_array(f"{arch}.swiglu_clamp_exp", [swiglu_limit] * n_layer)
    writer.add_array(f"{arch}.swiglu_clamp_shexp", [swiglu_limit] * n_layer)
    writer.add_uint32(f"{arch}.hyper_connection.count", hc_mult)
    writer.add_uint32(f"{arch}.hyper_connection.sinkhorn_iterations", hc_iters)
    writer.add_float32(f"{arch}.hyper_connection.epsilon", hc_eps)

    # DFly2 metadata
    writer.add_uint32(f"{arch}.block_size", block_size)
    writer.add_uint32(f"{arch}.mask_token_id", mask_token_id)
    writer.add_bool(f"{arch}.causal", bool(dcfg.get("causal", True)))
    writer.add_array(f"{arch}.target_layers", target_kv_layers)
    writer.add_array(f"{arch}.target_kv_layers", target_kv_layers)
    writer.add_uint32(f"{arch}.target_index_topk", target_index_topk)
    writer.add_uint32(f"{arch}.hidden_correction.intermediate_size", hc_inter)
    writer.add_uint32(f"{arch}.hidden_correction.source_layer", hc_src_layer)

    copy_tokenizer_metadata(writer, vocab_gguf)

    st = ShardedSafetensors(model_dir)
    # Build ordered tensor plan (metadata first -> streaming write_tensor_data so peak RAM < 2.2 GB)
    plan = []

    def add_single(gname: str, hf_key: str, force_f32: bool = False):
        shard = st.weight_map[hf_key]
        _, (_, hdr) = st._open(shard)
        shape = tuple(hdr[hf_key]["shape"])
        is_f32 = force_f32 or len(shape) < 2 or out_type == "f32"
        np_dt = np.dtype(np.float32) if is_f32 else np.dtype(np.float16)
        qtype = GGMLQuantizationType.F32 if is_f32 else GGMLQuantizationType.F16
        nbytes = int(np.prod(shape)) * np_dt.itemsize
        writer.add_tensor_info(gname, shape, np_dt, nbytes, raw_dtype=qtype)
        plan.append(("single", gname, hf_key, is_f32))

    def add_kv_b_split(hf_key: str, k_name: str, v_name: str):
        is_f32 = (out_type == "f32")
        np_dt = np.dtype(np.float32) if is_f32 else np.dtype(np.float16)
        qtype = GGMLQuantizationType.F32 if is_f32 else GGMLQuantizationType.F16
        k_shape = (n_head, kv_lora_rank, qk_nope_head_dim)
        v_shape = (n_head, v_head_dim, kv_lora_rank)
        writer.add_tensor_info(k_name, k_shape, np_dt, int(np.prod(k_shape)) * np_dt.itemsize, raw_dtype=qtype)
        writer.add_tensor_info(v_name, v_shape, np_dt, int(np.prod(v_shape)) * np_dt.itemsize, raw_dtype=qtype)
        plan.append(("kv_b", k_name, v_name, hf_key, is_f32))

    def add_exps(gname: str, il: int, hf_proj: str):
        sample_key = f"model.layers.{il}.mlp.experts.0.{hf_proj}.weight"
        shard = st.weight_map[sample_key]
        _, (_, hdr) = st._open(shard)
        sub_shape = tuple(hdr[sample_key]["shape"])
        shape = (n_expert, sub_shape[0], sub_shape[1])
        is_f32 = (out_type == "f32")
        np_dt = np.dtype(np.float32) if is_f32 else np.dtype(np.float16)
        qtype = GGMLQuantizationType.F32 if is_f32 else GGMLQuantizationType.F16
        writer.add_tensor_info(gname, shape, np_dt, int(np.prod(shape)) * np_dt.itemsize, raw_dtype=qtype)
        plan.append(("exps", gname, il, hf_proj, is_f32))

    # 1. Final norm
    add_single("output_norm.weight", "model.final_norm.weight", force_f32=True)

    # 2. MTP fusion (slot0)
    add_single("dfly.mtp_enorm.weight",   "model.mtp_fusion.enorm.weight",   force_f32=True)
    add_single("dfly.mtp_hnorm.weight",   "model.mtp_fusion.hnorm.weight",   force_f32=True)
    add_single("dfly.mtp_eh_proj.weight", "model.mtp_fusion.eh_proj.weight", force_f32=False)
    add_single("dfly.mtp_gate.weight",    "model.mtp_fusion.gate",           force_f32=True)

    # 3. Hidden correction (SwiGLU + AttentiveCorrection)
    add_single("dfly.hc_hnorm.weight", "model.hidden_correction.hidden_norm.weight", force_f32=True)
    add_single("dfly.hc_enorm.weight", "model.hidden_correction.embed_norm.weight",  force_f32=True)
    add_single("dfly.hc_gate.weight",  "model.hidden_correction.gate_proj.weight",   force_f32=False)
    add_single("dfly.hc_up.weight",    "model.hidden_correction.up_proj.weight",     force_f32=False)
    add_single("dfly.hc_down.weight",  "model.hidden_correction.down_proj.weight",   force_f32=False)

    ap = "model.hidden_correction.attention"
    add_single("dfly.hc_attn_q_in.weight",            f"{ap}.q_in.weight",            force_f32=False)
    add_single("dfly.hc_attn_q_a_norm.weight",        f"{ap}.q_a_layernorm.weight",   force_f32=True)
    add_single("dfly.hc_attn_q_b.weight",             f"{ap}.q_b_proj.weight",        force_f32=False)
    add_single("dfly.hc_attn_kv_in.weight",           f"{ap}.kv_in.weight",           force_f32=False)
    add_single("dfly.hc_attn_kv_a_norm.weight",       f"{ap}.kv_a_layernorm.weight",  force_f32=True)
    add_kv_b_split(f"{ap}.kv_b_proj.weight", "dfly.hc_attn_k_b.weight", "dfly.hc_attn_v_b.weight")
    add_single("dfly.hc_attn_o.weight",               f"{ap}.o_proj.weight",          force_f32=False)
    add_single("dfly.hc_attn_block_gate.weight",      f"{ap}.block_gate.weight",      force_f32=False)
    add_single("dfly.hc_attn_block_gate_bias.weight", f"{ap}.block_gate_bias",        force_f32=True)
    add_single("dfly.hc_attn_block_rel_bias.weight",  f"{ap}.block_rel_bias",         force_f32=True)
    add_single("dfly.hc_attn_block_sink.weight",      f"{ap}.block_sink",             force_f32=True)

    # 4. 3 MoE + NoPE MLA + mHC layers
    for il in range(n_layer):
        lp = f"model.layers.{il}"
        add_single(f"blk.{il}.attn_norm.weight", f"{lp}.input_layernorm.weight",          force_f32=True)
        add_single(f"blk.{il}.ffn_norm.weight",  f"{lp}.post_attention_layernorm.weight", force_f32=True)
        for hc_name in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            add_single(f"blk.{il}.{hc_name}.weight", f"{lp}.{hc_name}", force_f32=True)
        add_single(f"blk.{il}.attn_q_a.weight",       f"{lp}.self_attn.q_a_proj.weight",          force_f32=False)
        add_single(f"blk.{il}.attn_q_a_norm.weight",  f"{lp}.self_attn.q_a_layernorm.weight",     force_f32=True)
        add_single(f"blk.{il}.attn_q_b.weight",       f"{lp}.self_attn.q_b_proj.weight",          force_f32=False)
        add_single(f"blk.{il}.attn_kv_a_mqa.weight",  f"{lp}.self_attn.kv_a_proj_with_mqa.weight",force_f32=False)
        add_single(f"blk.{il}.attn_kv_a_norm.weight", f"{lp}.self_attn.kv_a_layernorm.weight",    force_f32=True)
        add_kv_b_split(f"{lp}.self_attn.kv_b_proj.weight", f"blk.{il}.attn_k_b.weight", f"blk.{il}.attn_v_b.weight")
        add_single(f"blk.{il}.attn_output.weight",    f"{lp}.self_attn.o_proj.weight",            force_f32=False)
        add_single(f"blk.{il}.ffn_gate_inp.weight",   f"{lp}.mlp.gate.weight",                    force_f32=True)
        add_single(f"blk.{il}.exp_probs_b.bias",      f"{lp}.mlp.gate.e_score_correction_bias",   force_f32=True)
        add_single(f"blk.{il}.ffn_gate_shexp.weight", f"{lp}.mlp.shared_experts.gate_proj.weight",force_f32=False)
        add_single(f"blk.{il}.ffn_up_shexp.weight",   f"{lp}.mlp.shared_experts.up_proj.weight",  force_f32=False)
        add_single(f"blk.{il}.ffn_down_shexp.weight", f"{lp}.mlp.shared_experts.down_proj.weight",force_f32=False)
        for hf_proj, g_proj in (("gate_proj", "ffn_gate_exps"), ("up_proj", "ffn_up_exps"), ("down_proj", "ffn_down_exps")):
            add_exps(f"blk.{il}.{g_proj}.weight", il, hf_proj)

    print(f"Writing header & streaming {len(plan)} tensor ops to {out_path}...", flush=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    for idx, item in enumerate(plan):
        kind = item[0]
        if kind == "single":
            _, gname, hf_key, is_f32 = item
            arr = st.read_f32(hf_key)
            out_arr = np.ascontiguousarray(arr, dtype=np.float32 if is_f32 else np.float16)
            assert np.isfinite(out_arr).all(), f"Non-finite values in {gname}"
            writer.write_tensor_data(out_arr)
        elif kind == "kv_b":
            _, k_name, v_name, hf_key, is_f32 = item
            w = st.read_f32(hf_key)
            w3 = w.reshape(n_head, qk_nope_head_dim + v_head_dim, kv_lora_rank)
            dt = np.float32 if is_f32 else np.float16
            k_b = np.ascontiguousarray(w3[:, :qk_nope_head_dim, :].transpose(0, 2, 1), dtype=dt)
            v_b = np.ascontiguousarray(w3[:, qk_nope_head_dim:, :], dtype=dt)
            assert np.isfinite(k_b).all() and np.isfinite(v_b).all(), f"Non-finite in {hf_key}"
            writer.write_tensor_data(k_b)
            writer.write_tensor_data(v_b)
        elif kind == "exps":
            _, gname, il, hf_proj, is_f32 = item
            print(f"  Streaming {gname} (128 experts)...", flush=True)
            dt = np.float32 if is_f32 else np.float16
            sample = st.read_f32(f"model.layers.{il}.mlp.experts.0.{hf_proj}.weight")
            buf = np.empty((n_expert, sample.shape[0], sample.shape[1]), dtype=dt)
            buf[0] = sample.astype(dt)
            for eid in range(1, n_expert):
                buf[eid] = st.read_f32(f"model.layers.{il}.mlp.experts.{eid}.{hf_proj}.weight").astype(dt)
            assert np.isfinite(buf).all(), f"Non-finite in {gname}"
            writer.write_tensor_data(buf)
            del buf

    st.close()
    writer.close()
    print(f"DONE: {out_path} ({out_path.stat().st_size / 1e9:.2f} GB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path)
    ap.add_argument("--vocab-gguf", required=True, type=Path)
    ap.add_argument("--outfile", required=True, type=Path)
    ap.add_argument("--outtype", choices=("f16", "f32"), default="f16")
    args = ap.parse_args()
    convert(args.model_dir, args.vocab_gguf, args.outfile, args.outtype)


if __name__ == "__main__":
    main()
