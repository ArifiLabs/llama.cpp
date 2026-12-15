#!/usr/bin/env python3
"""
Convert an NVIDIA SoloSpec (or PEFT) LoRA adapter directory (adapter_config.json +
adapter_model.safetensors) directly into a llama.cpp GGUF LoRA adapter file using only
NumPy and gguf-py (no PyTorch or transformers required).

Supports Qwen3.5 / Qwen3.8 / Qwen4 hybrid attention + Gated DeltaNet architectures
(self_attn.{q,k,v,o}_proj, linear_attn.out_proj -> blk.{bid}.ssm_out, mlp.{gate,up,down}_proj)
as well as standard Llama/Gemma/Nemotron LoRA targets.

Example:
  python scripts/convert_solospec_lora_to_gguf.py \
      --adapter-dir D:/ArifiLabs/models/hf/nvidia/Qwen3.8-27B-SoloSpec \
      --arch qwen35 \
      --out D:/ArifiLabs/models/hf/nvidia/Qwen3.8-27B-SoloSpec/Qwen3.8-27B-SoloSpec-F16.gguf \
      --outtype f16
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import struct
import sys

import numpy as np

# Allow running directly from the llama.cpp source tree without pip-installing gguf
_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
_GGUF_PY = _SCRIPT_DIR.parent / "gguf-py"
if _GGUF_PY.is_dir() and str(_GGUF_PY) not in sys.path:
    sys.path.insert(0, str(_GGUF_PY))

import gguf  # noqa: E402


MODULE_MAP = {
    "self_attn.q_proj": "blk.{bid}.attn_q.weight",
    "self_attn.k_proj": "blk.{bid}.attn_k.weight",
    "self_attn.v_proj": "blk.{bid}.attn_v.weight",
    "self_attn.o_proj": "blk.{bid}.attn_output.weight",
    "linear_attn.out_proj": "blk.{bid}.ssm_out.weight",
    "linear_attn.in_proj_qkv": "blk.{bid}.attn_qkv.weight",
    "linear_attn.in_proj_z": "blk.{bid}.attn_gate.weight",
    "linear_attn.in_proj_a": "blk.{bid}.ssm_alpha.weight",
    "linear_attn.in_proj_b": "blk.{bid}.ssm_beta.weight",
    "mlp.gate_proj": "blk.{bid}.ffn_gate.weight",
    "mlp.up_proj": "blk.{bid}.ffn_up.weight",
    "mlp.down_proj": "blk.{bid}.ffn_down.weight",
}

LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.default)?\.weight$")


def _load_safetensors_raw(path: pathlib.Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    hdr_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    data_buf = raw[8 + hdr_len :]
    return header, data_buf


def _tensor_to_f32(entry: dict, data_buf: bytes) -> np.ndarray:
    dtype = entry["dtype"]
    shape = tuple(entry["shape"])
    s0, s1 = entry["data_offsets"]
    chunk = data_buf[s0:s1]
    if dtype == "F32":
        return np.frombuffer(chunk, dtype=np.float32).reshape(shape).copy()
    if dtype == "F16":
        return np.frombuffer(chunk, dtype=np.float16).reshape(shape).astype(np.float32)
    if dtype == "BF16":
        u16 = np.frombuffer(chunk, dtype=np.uint16).reshape(shape)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    raise ValueError(f"Unsupported safetensors dtype: {dtype}")


def _reorder_v_heads_perm(num_k_heads: int, num_v_heads: int, head_v_dim: int) -> np.ndarray:
    num_v_per_k = num_v_heads // num_k_heads
    n = num_v_heads * head_v_dim
    return np.arange(n, dtype=np.int64).reshape(num_k_heads, num_v_per_k, head_v_dim).transpose(1, 0, 2).reshape(n)


def _read_gguf_ssm_heads(base_gguf: pathlib.Path, arch: str) -> tuple[int, int, int]:
    reader = gguf.GGUFReader(str(base_gguf))
    def get_int(key: str) -> int:
        f = reader.get_field(key)
        if f is None:
            return 0
        return int(f.contents())
    k_heads = get_int(f"{arch}.ssm.group_count")
    v_heads = get_int(f"{arch}.ssm.time_step_rank")
    head_dim = get_int(f"{arch}.ssm.state_size")
    return k_heads, v_heads, head_dim


def convert(
    adapter_dir: pathlib.Path,
    arch: str,
    out_path: pathlib.Path,
    outtype: str = "f16",
    mask_token: str = "<|fim_pad|>",
    default_width: int = 32,
    base_gguf: pathlib.Path | None = None,
    ssm_k_heads: int = 0,
    ssm_v_heads: int = 0,
    ssm_head_dim: int = 0,
) -> None:
    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}")
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing {st_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", cfg.get("r", 1)))
    rank = int(cfg.get("r", 0))
    base_model = str(cfg.get("base_model_name_or_path") or "")

    if base_gguf is not None and (ssm_k_heads == 0 or ssm_v_heads == 0 or ssm_head_dim == 0):
        gk, gv, gd = _read_gguf_ssm_heads(base_gguf, arch)
        ssm_k_heads = ssm_k_heads or gk
        ssm_v_heads = ssm_v_heads or gv
        ssm_head_dim = ssm_head_dim or gd

    v_perm: np.ndarray | None = None
    if ssm_k_heads > 0 and ssm_v_heads > 0 and ssm_k_heads != ssm_v_heads and ssm_head_dim > 0:
        v_perm = _reorder_v_heads_perm(ssm_k_heads, ssm_v_heads, ssm_head_dim)
        print(
            f"Applying GDN grouped-V head reorder (k_heads={ssm_k_heads}, v_heads={ssm_v_heads}, "
            f"head_dim={ssm_head_dim}, dim={len(v_perm)}) to linear_attn.out_proj.lora_A"
        )

    header, data_buf = _load_safetensors_raw(st_path)
    out_dtype = np.float16 if outtype == "f16" else np.float32

    writer = gguf.GGUFWriter(str(out_path), arch=arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha)
    if base_model:
        writer.add_string("general.base_model.0.name", base_model)
    writer.add_string("adapter.solospec.mask_token", mask_token)
    writer.add_uint32("adapter.solospec.width", int(default_width))

    n_written = 0
    n_reordered = 0
    skipped: list[str] = []
    for key, entry in sorted(header.items()):
        if key == "__metadata__":
            continue
        m = LAYER_RE.search(key)
        if not m:
            skipped.append(key)
            continue
        bid, mod, ab = m.group(1), m.group(2), m.group(3)
        if mod not in MODULE_MAP:
            skipped.append(key)
            continue
        base_name = MODULE_MAP[mod].format(bid=bid)
        gguf_name = f"{base_name}.lora_{ab.lower()}"
        arr = _tensor_to_f32(entry, data_buf)
        # Match conversion/qwen.py::_reorder_v_heads for Qwen3.5/3.8/4 Gated DeltaNet:
        # linear_attn.out_proj weight columns were permuted from (k, v_per_k, d) -> (v_per_k, k, d),
        # so out_proj.lora_A [rank, in_dim] must permute its columns identically.
        if v_perm is not None and mod == "linear_attn.out_proj" and ab == "A" and arr.shape[-1] == len(v_perm):
            arr = arr[:, v_perm]
            n_reordered += 1
        elif v_perm is not None and mod == "linear_attn.in_proj_z" and ab == "B" and arr.shape[0] == len(v_perm):
            arr = arr[v_perm, :]
            n_reordered += 1
        # Note on GGUF LoRA layout (verified against src/llama-adapter.cpp):
        #   PyTorch lora_A is [rank, in_dim] -> NumPy row-major writes ggml ne=[in_dim, rank]
        #   PyTorch lora_B is [out_dim, rank] -> NumPy row-major writes ggml ne=[rank, out_dim]
        # No transpose needed!
        arr_out = np.ascontiguousarray(arr, dtype=out_dtype)
        writer.add_tensor(gguf_name, arr_out)
        n_written += 1

    if skipped:
        print(f"WARNING: skipped {len(skipped)} unmapped tensors (first 5: {skipped[:5]})", file=sys.stderr)
    if n_written == 0:
        raise RuntimeError("No LoRA tensors converted!")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mib = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Converted {n_written} tensors ({n_reordered} GDN-reordered, arch={arch}, r={rank}, alpha={alpha}, dtype={outtype}) "
        f"-> {out_path} ({size_mib:.2f} MiB)"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter-dir", required=True, type=pathlib.Path)
    ap.add_argument("--arch", required=True, help="GGUF general.architecture (e.g. qwen35, qwen4exp, nemotron_h)")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("--mask-token", default="<|fim_pad|>")
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--base-gguf", type=pathlib.Path, default=None, help="Optional base GGUF to auto-read GDN ssm head counts")
    ap.add_argument("--ssm-k-heads", type=int, default=0)
    ap.add_argument("--ssm-v-heads", type=int, default=0)
    ap.add_argument("--ssm-head-dim", type=int, default=0)
    args = ap.parse_args()
    convert(
        args.adapter_dir,
        args.arch,
        args.out,
        args.outtype,
        args.mask_token,
        args.width,
        args.base_gguf,
        args.ssm_k_heads,
        args.ssm_v_heads,
        args.ssm_head_dim,
    )


if __name__ == "__main__":
    main()
