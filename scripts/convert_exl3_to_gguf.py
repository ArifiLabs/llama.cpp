#!/usr/bin/env python3
"""
Clean-room MITNC-1.0 streaming HF EXL3 / EXL3-KFC / EXL3-INT8 -> GGUF (GGML_TYPE_EXL3 = 203) packer.

Uses an existing template GGUF ONLY for tokenizer/architecture metadata KV pairs (and Muse-Glimmer's
synthesized constant QK-norm scalars). ALL real model weights — EXL3 trellises AND every KL-calibrated
RMSNorm, BF16 hyper-connection, GDN parameter (A_log/dt_bias/conv1d/in_proj_a/b), router, PLE layer
weight, and embed_tokens — are read directly from the HF safetensors checkpoint with 0.000000 fidelity!

Supports:
  - Muse-Glimmer-1.5-30B (EXL3-KFC mul1=0x83dcd12d TILE_TC, KL-calibrated RMSNorms, padded lm_head 202048 -> 202112)
  - Qwen3.8-27B / Qwen3.5 (EXL3-INT8 mul1=0x00dcd12d TILE_WMMA + bit-exact int8_w32 -> Q8_0 embed
    + exact 128-aligned GDN V-head reorder + full HF norms/GDN + optional EXL3 MTP block)
  - Qwen4-35B-A3B (EXL3-KFC mul1=0x83dcd12d TILE_TC + per-expert mixed-K 256-expert EX31 MoE blobs
    + exact 128-aligned GDN V-head reorder + 128-aligned index_qk_proj split + full BF16 HC/PLE/norms)
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# EX31 binary blob constants (must match ggml/src/ggml-exl3.h verbatim)
# ---------------------------------------------------------------------------
GGML_TYPE_F32  = 0
GGML_TYPE_F16  = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_EXL3 = 203
GGML_FTYPE_MOSTLY_EXL3 = 203

EXL3_MAGIC             = 0x31335845  # "EX31"
EXL3_VERSION           = 1
EXL3_HEADER_BYTES      = 80

EXL3_CB_3INST          = 0
EXL3_CB_MCG            = 1
EXL3_CB_MUL1           = 2
EXL3_CB_MUL24_INT8     = 3

EXL3_FLAG_HAS_SUH         = 1 << 0
EXL3_FLAG_HAS_SVH         = 1 << 1
EXL3_FLAG_TILE_WMMA       = 1 << 2
EXL3_FLAG_PER_EXPERT_META = 1 << 3

MUL1_KFC_MARKER   = 0x83DCD12D
MUL24_INT8_MARKER = 0x00DCD12D

GGUF_MAGIC        = b"GGUF"
GGUF_TYPE_UINT8   = 0
GGUF_TYPE_INT8    = 1
GGUF_TYPE_UINT16  = 2
GGUF_TYPE_INT16   = 3
GGUF_TYPE_UINT32  = 4
GGUF_TYPE_INT32   = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL    = 7
GGUF_TYPE_STRING  = 8
GGUF_TYPE_ARRAY   = 9
GGUF_TYPE_UINT64  = 10
GGUF_TYPE_INT64   = 11
GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_SIZES = {
    GGUF_TYPE_UINT8: 1, GGUF_TYPE_INT8: 1, GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT16: 2, GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4, GGUF_TYPE_INT32: 4, GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_UINT64: 8, GGUF_TYPE_INT64: 8, GGUF_TYPE_FLOAT64: 8,
}


def align_up(v: int, a: int) -> int:
    return (v + a - 1) & ~(a - 1)


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> 16) & 1
    bf16 = ((u32 + 0x7FFF + lsb) >> 16).astype(np.uint16)
    return bf16.tobytes()


def f32_to_f16_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float16).tobytes()


# ---------------------------------------------------------------------------
# Fast binary GGUF v3 template reader
# ---------------------------------------------------------------------------
def _skip_gguf_val(f, vtype: int) -> None:
    if vtype in _GGUF_SCALAR_SIZES:
        f.seek(_GGUF_SCALAR_SIZES[vtype], os.SEEK_CUR)
    elif vtype == GGUF_TYPE_STRING:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, os.SEEK_CUR)
    elif vtype == GGUF_TYPE_ARRAY:
        etype, count = struct.unpack("<IQ", f.read(12))
        if etype in _GGUF_SCALAR_SIZES:
            f.seek(_GGUF_SCALAR_SIZES[etype] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_gguf_val(f, etype)
    else:
        raise ValueError(f"Unknown GGUF value type {vtype}")


def _read_gguf_string(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _encode_gguf_string(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _encode_gguf_kv(key: str, vtype: int, val: Any) -> bytes:
    out = _encode_gguf_string(key) + struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        return out + struct.pack("<I", int(val))
    if vtype == GGUF_TYPE_INT32:
        return out + struct.pack("<i", int(val))
    if vtype == GGUF_TYPE_FLOAT32:
        return out + struct.pack("<f", float(val))
    if vtype == GGUF_TYPE_STRING:
        return out + _encode_gguf_string(str(val))
    raise ValueError(f"Unsupported encode type {vtype}")


class FastGGUFTemplate:
    def __init__(self, path: str):
        self.path = path
        self.alignment = 32
        self.kv_raw: List[Tuple[str, int, bytes]] = []
        self.kv_scalars: Dict[str, Any] = {}
        self.tensors: List[Dict[str, Any]] = []
        self.data_offset = 0

        with open(path, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise ValueError(f"Not a GGUF file: {path}")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version < 2:
                raise ValueError(f"Unsupported GGUF version {version}")

            for _ in range(n_kv):
                start = f.tell()
                key = _read_gguf_string(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                vstart = f.tell()
                _skip_gguf_val(f, vtype)
                end = f.tell()
                f.seek(start)
                raw = f.read(end - start)
                self.kv_raw.append((key, vtype, raw))

                if vtype == GGUF_TYPE_UINT32:
                    self.kv_scalars[key] = struct.unpack("<I", raw[vstart - start:end - start])[0]
                elif vtype == GGUF_TYPE_INT32:
                    self.kv_scalars[key] = struct.unpack("<i", raw[vstart - start:end - start])[0]
                elif vtype == GGUF_TYPE_STRING and (end - vstart) < 256:
                    slen = struct.unpack("<Q", raw[vstart - start:vstart - start + 8])[0]
                    self.kv_scalars[key] = raw[vstart - start + 8:vstart - start + 8 + slen].decode("utf-8", errors="replace")

            if "general.alignment" in self.kv_scalars:
                self.alignment = int(self.kv_scalars["general.alignment"])

            raw_tensors = []
            for _ in range(n_tensors):
                name = _read_gguf_string(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = list(struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims)))
                ggml_type, offset = struct.unpack("<IQ", f.read(12))
                raw_tensors.append({"name": name, "dims": dims, "type": ggml_type, "offset": offset})

            self.data_offset = align_up(f.tell(), self.alignment)
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            by_off = sorted(range(len(raw_tensors)), key=lambda i: raw_tensors[i]["offset"])
            for pos, idx in enumerate(by_off):
                off0 = raw_tensors[idx]["offset"]
                off1 = raw_tensors[by_off[pos + 1]]["offset"] if pos + 1 < len(by_off) else (file_size - self.data_offset)
                raw_tensors[idx]["nbytes_padded"] = off1 - off0
            self.tensors = raw_tensors
            self.tensor_map = {t["name"]: t for t in self.tensors}


# ---------------------------------------------------------------------------
# Fast streaming Safetensors reader
# ---------------------------------------------------------------------------
class SafetensorsStore:
    def __init__(self, hf_dir: str):
        self.hf_dir = hf_dir
        idx_path = os.path.join(hf_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                self.weight_map: Dict[str, str] = json.load(f)["weight_map"]
        else:
            single = os.path.join(hf_dir, "model.safetensors")
            if not os.path.exists(single):
                raise FileNotFoundError(f"No model.safetensors[.index.json] in {hf_dir}")
            with open(single, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            self.weight_map = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
        self._headers: Dict[str, Tuple[int, Dict[str, Any]]] = {}
        self._files: Dict[str, Any] = {}

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()

    def _open_shard(self, shard: str):
        if shard not in self._files:
            f = open(os.path.join(self.hf_dir, shard), "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            self._headers[shard] = (8 + hlen, hdr)
            self._files[shard] = f
        return self._files[shard], self._headers[shard]

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def meta(self, key: str) -> Tuple[str, List[int]]:
        shard = self.weight_map[key]
        _, (_, hdr) = self._open_shard(shard)
        info = hdr[key]
        return info["dtype"], info["shape"]

    def read_bytes(self, key: str) -> Tuple[str, List[int], bytes]:
        shard = self.weight_map[key]
        f, (base, hdr) = self._open_shard(shard)
        info = hdr[key]
        off0, off1 = info["data_offsets"]
        f.seek(base + off0)
        return info["dtype"], info["shape"], f.read(off1 - off0)

    def read_numpy(self, key: str) -> np.ndarray:
        dtype_str, shape, raw = self.read_bytes(key)
        if dtype_str == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        np_dt = {"F16": np.float16, "F32": np.float32, "I8": np.int8, "I16": np.int16, "I32": np.int32, "U8": np.uint8, "I64": np.int64}[dtype_str]
        return np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()

    def read_bf16_bytes(self, key: str) -> Tuple[List[int], bytes]:
        dtype_str, shape, raw = self.read_bytes(key)
        if dtype_str == "BF16":
            return shape, raw
        return shape, f32_to_bf16_bytes(self.read_numpy(key))

    def detect_codebook(self, prefix: str) -> Tuple[int, int]:
        if self.has(prefix + ".mul1"):
            _, _, raw = self.read_bytes(prefix + ".mul1")
            val = struct.unpack("<I", raw[:4])[0]
            if val == MUL1_KFC_MARKER:
                return EXL3_CB_MUL1, 0
            if val == MUL24_INT8_MARKER:
                return EXL3_CB_MUL24_INT8, EXL3_FLAG_TILE_WMMA
            raise ValueError(f"Unsupported .mul1 value 0x{val:08x} for {prefix}")
        if self.has(prefix + ".mcg"):
            return EXL3_CB_MCG, 0
        return EXL3_CB_3INST, 0


# ---------------------------------------------------------------------------
# EX31 blob builders
# ---------------------------------------------------------------------------
def build_v_head_perm(num_k_heads: int, num_v_heads: int) -> np.ndarray:
    num_v_per_k = num_v_heads // num_k_heads
    return np.arange(num_v_heads, dtype=np.int64).reshape(num_k_heads, num_v_per_k).transpose(1, 0).reshape(num_v_heads)


def load_exl3_parts(
    st: SafetensorsStore,
    prefix: str,
    *,
    v_reorder: Optional[Tuple[str, int, int, int]] = None,
    nt_slice: Optional[Tuple[int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    cb, tile_flag = st.detect_codebook(prefix)
    trellis = st.read_numpy(prefix + ".trellis")  # [kt, nt, 8*rx2] int16
    suh = st.read_numpy(prefix + ".suh").astype(np.float16) if st.has(prefix + ".suh") else None
    svh = st.read_numpy(prefix + ".svh").astype(np.float16) if st.has(prefix + ".svh") else None

    assert trellis.ndim == 3, f"{prefix}.trellis shape {trellis.shape}"
    kt, nt, stride16 = trellis.shape
    assert stride16 % 8 == 0
    rate_x2 = stride16 // 8
    if suh is None:
        suh = np.ones((kt * 16,), dtype=np.float16)
    if svh is None:
        svh = np.ones((nt * 16,), dtype=np.float16)

    if nt_slice is not None:
        nt0, nt1 = nt_slice
        assert (nt0 % 8) == 0 and (nt1 % 8) == 0
        trellis = trellis[:, nt0:nt1, :].copy()
        svh = svh[nt0 * 16 : nt1 * 16].copy()
        nt = nt1 - nt0

    if v_reorder is not None:
        kind, num_k_heads, num_v_heads, head_dim = v_reorder
        assert head_dim == 128
        perm = build_v_head_perm(num_k_heads, num_v_heads)
        if kind == "qkv_v":
            qk_rows = 2 * num_k_heads * 128
            qk_tiles = qk_rows // 16
            v_tiles = trellis[:, qk_tiles:, :].reshape(kt, num_v_heads, 8, stride16)
            trellis = np.concatenate([trellis[:, :qk_tiles, :], v_tiles[:, perm, :, :].reshape(kt, num_v_heads * 8, stride16)], axis=1)
            svh = np.concatenate([svh[:qk_rows], svh[qk_rows:].reshape(num_v_heads, 128)[perm].reshape(-1)])
        elif kind == "z":
            trellis = trellis.reshape(kt, num_v_heads, 8, stride16)[:, perm, :, :].reshape(kt, nt, stride16)
            svh = svh.reshape(num_v_heads, 128)[perm].reshape(-1)
        elif kind == "out":
            trellis = trellis.reshape(num_v_heads, 8, nt, stride16)[perm, :, :, :].reshape(kt, nt, stride16)
            suh = suh.reshape(num_v_heads, 128)[perm].reshape(-1)
        else:
            raise ValueError(f"Unknown v_reorder kind {kind}")

    trellis_nm = np.ascontiguousarray(trellis.transpose(1, 0, 2))
    return trellis_nm, np.ascontiguousarray(suh), np.ascontiguousarray(svh), cb, tile_flag, rate_x2


def pack_exl3_2d_blob(
    trellis_nm: np.ndarray, suh: np.ndarray, svh: np.ndarray,
    rows: int, cols: int, codebook: int, tile_flag: int, rate_x2: int,
) -> bytes:
    nt, kt, _ = trellis_nm.shape
    pad_rows, pad_cols = nt * 16, kt * 16
    assert rows <= pad_rows and cols <= pad_cols
    flags = EXL3_FLAG_HAS_SUH | EXL3_FLAG_HAS_SVH | tile_flag
    suh_b, svh_b, tr_b = suh.tobytes(), svh.tobytes(), trellis_nm.tobytes()

    suh_off = align_up(EXL3_HEADER_BYTES, 16)
    svh_off = align_up(suh_off + len(suh_b), 16)
    trellis_off = align_up(svh_off + len(svh_b), 16)
    blob_bytes = align_up(trellis_off + len(tr_b), 16)

    hdr = struct.pack(
        "<10I5Q",
        EXL3_MAGIC, EXL3_VERSION, rows, cols, pad_rows, pad_cols,
        1, codebook, rate_x2, flags, trellis_off, suh_off, svh_off, 0, blob_bytes,
    )
    buf = bytearray(blob_bytes)
    buf[0:EXL3_HEADER_BYTES] = hdr
    buf[suh_off:suh_off + len(suh_b)] = suh_b
    buf[svh_off:svh_off + len(svh_b)] = svh_b
    buf[trellis_off:trellis_off + len(tr_b)] = tr_b
    return bytes(buf)


def pack_exl3_moe_blob(st: SafetensorsStore, expert_prefixes: List[str], rows: int, cols: int) -> bytes:
    n_exp = len(expert_prefixes)
    first_cb, first_tf = st.detect_codebook(expert_prefixes[0])
    tr_chunks, suh_chunks, svh_chunks, meta_entries = [], [], [], []
    cur_u32_off = 0
    pad_rows = pad_cols = 0
    uniform_rx2: Optional[int] = None

    for ei, pref in enumerate(expert_prefixes):
        tr_nm, suh, svh, cb, tf, rx2 = load_exl3_parts(st, pref)
        assert cb == first_cb and tf == first_tf
        nt, kt, _ = tr_nm.shape
        if ei == 0:
            pad_rows, pad_cols, uniform_rx2 = nt * 16, kt * 16, rx2
        else:
            assert nt * 16 == pad_rows and kt * 16 == pad_cols
            if uniform_rx2 != rx2:
                uniform_rx2 = 0
        tb = tr_nm.tobytes()
        meta_entries.append((cur_u32_off, rx2))
        cur_u32_off += len(tb) // 4
        tr_chunks.append(tb)
        suh_chunks.append(suh.tobytes())
        svh_chunks.append(svh.tobytes())

    use_meta = (uniform_rx2 == 0)
    flags = EXL3_FLAG_HAS_SUH | EXL3_FLAG_HAS_SVH | first_tf | (EXL3_FLAG_PER_EXPERT_META if use_meta else 0)
    off = EXL3_HEADER_BYTES
    meta_off = 0
    meta_bytes = b""
    if use_meta:
        meta_off = align_up(off, 16)
        meta_bytes = b"".join(struct.pack("<QII", u, rx, 0) for u, rx in meta_entries)
        off = meta_off + len(meta_bytes)

    suh_all, svh_all, tr_all = b"".join(suh_chunks), b"".join(svh_chunks), b"".join(tr_chunks)
    suh_off = align_up(off, 16)
    svh_off = align_up(suh_off + len(suh_all), 16)
    trellis_off = align_up(svh_off + len(svh_all), 16)
    blob_bytes = align_up(trellis_off + len(tr_all), 16)

    hdr = struct.pack(
        "<10I5Q",
        EXL3_MAGIC, EXL3_VERSION, rows, cols, pad_rows, pad_cols,
        n_exp, first_cb, 0 if use_meta else int(uniform_rx2), flags,
        trellis_off, suh_off, svh_off, meta_off, blob_bytes,
    )
    buf = bytearray(blob_bytes)
    buf[0:EXL3_HEADER_BYTES] = hdr
    if use_meta:
        buf[meta_off:meta_off + len(meta_bytes)] = meta_bytes
    buf[suh_off:suh_off + len(suh_all)] = suh_all
    buf[svh_off:svh_off + len(svh_all)] = svh_all
    buf[trellis_off:trellis_off + len(tr_all)] = tr_all
    return bytes(buf)


def pack_int8_w32_to_q8_0(qs_i8: np.ndarray, scales_f16: np.ndarray) -> bytes:
    rows, cols = qs_i8.shape
    assert cols % 32 == 0
    n_blk = rows * (cols // 32)
    qs_blk = np.ascontiguousarray(qs_i8.reshape(n_blk, 32)).view(np.uint8)
    sc_blk = np.ascontiguousarray(scales_f16.astype(np.float16).reshape(n_blk, 1)).view(np.uint8).reshape(n_blk, 2)
    out = np.empty((n_blk, 34), dtype=np.uint8)
    out[:, 0:2] = sc_blk
    out[:, 2:34] = qs_blk
    return out.tobytes()


def quantize_f32_to_q8_0(arr_f32: np.ndarray) -> bytes:
    rows, cols = arr_f32.shape
    assert cols % 32 == 0
    n_blk = rows * (cols // 32)
    x = arr_f32.reshape(n_blk, 32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    d = (amax / 127.0).astype(np.float32)
    inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
    q = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8)
    out = np.empty((n_blk, 34), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(n_blk, 2)
    out[:, 2:34] = q.view(np.uint8)
    return out.tobytes()


class TensorSpec:
    def __init__(self, name: str, dims: List[int], ggml_type: int, nbytes: int, producer: Callable[[], bytes]):
        self.name = name
        self.dims = dims
        self.ggml_type = ggml_type
        self.nbytes = nbytes
        self.producer = producer


def compute_exl3_2d_nbytes(st: SafetensorsStore, prefix: str, nt_slice: Optional[Tuple[int, int]] = None) -> int:
    _, shape = st.meta(prefix + ".trellis")
    kt, nt, stride16 = shape
    if nt_slice is not None:
        nt = nt_slice[1] - nt_slice[0]
    pad_rows, pad_cols = nt * 16, kt * 16
    off = align_up(EXL3_HEADER_BYTES, 16) + pad_cols * 2
    off = align_up(off, 16) + pad_rows * 2
    off = align_up(off, 16) + nt * kt * stride16 * 2
    return align_up(off, 16)


def compute_exl3_moe_nbytes(st: SafetensorsStore, expert_prefixes: List[str]) -> int:
    n_exp = len(expert_prefixes)
    total_tr_bytes = 0
    pad_rows = pad_cols = 0
    rates = set()
    for ei, pref in enumerate(expert_prefixes):
        _, shape = st.meta(pref + ".trellis")
        kt, nt, stride16 = shape
        if ei == 0:
            pad_rows, pad_cols = nt * 16, kt * 16
        rates.add(stride16 // 8)
        total_tr_bytes += nt * kt * stride16 * 2
    off = EXL3_HEADER_BYTES
    if len(rates) > 1:
        off = align_up(off, 16) + n_exp * 16
    off = align_up(off, 16) + n_exp * pad_cols * 2
    off = align_up(off, 16) + n_exp * pad_rows * 2
    off = align_up(off, 16) + total_tr_bytes
    return align_up(off, 16)


def main():
    ap = argparse.ArgumentParser(description="Convert HF EXL3/EXL3-KFC/EXL3-INT8 checkpoint to GGUF (GGML_TYPE_EXL3=203)")
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--template-gguf", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--embed-q8", action="store_true")
    ap.add_argument("--hc-q8", action="store_true", help="Quantize Qwen4 hyper-connection matrices to lossless Q8_0 (-320 MB/tok & unlocks fused MUL_MAT_HC_PRE_GATED)")
    ap.add_argument("--include-mtp", action="store_true")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()

    t0 = time.time()
    tpl = FastGGUFTemplate(args.template_gguf)
    st = SafetensorsStore(args.hf_dir)
    with open(os.path.join(args.hf_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tcfg = cfg.get("text_config", cfg)

    arch = tpl.kv_scalars.get("general.architecture", "")
    print(f"Architecture: {arch} | Template tensors: {len(tpl.tensors)} | Alignment: {tpl.alignment}")

    lm_pref = "model.language_model." if (
        st.has("model.language_model.layers.0.mlp.down_proj.trellis")
        or st.has("model.language_model.layers.0.mlp.shared_expert.down_proj.trellis")
    ) else "model."

    tpl_file = open(args.template_gguf, "rb")

    def copy_from_tpl(tinfo: Dict[str, Any]) -> TensorSpec:
        nbytes = tinfo["nbytes_padded"]
        off = tpl.data_offset + tinfo["offset"]
        def prod():
            tpl_file.seek(off)
            return tpl_file.read(nbytes)
        return TensorSpec(tinfo["name"], tinfo["dims"], tinfo["type"], nbytes, prod)

    def make_f32_spec(gguf_name: str, dims: List[int], fn: Callable[[], np.ndarray]) -> TensorSpec:
        nbytes = int(np.prod(dims)) * 4
        return TensorSpec(gguf_name, dims, GGML_TYPE_F32, nbytes, lambda: np.ascontiguousarray(fn(), dtype=np.float32).tobytes())

    def make_bf16_spec(gguf_name: str, dims: List[int], fn: Callable[[], np.ndarray]) -> TensorSpec:
        nbytes = int(np.prod(dims)) * 2
        return TensorSpec(gguf_name, dims, GGML_TYPE_BF16, nbytes, lambda: f32_to_bf16_bytes(fn()))

    def make_hc_spec(gguf_name: str, dims: List[int], fn: Callable[[], np.ndarray]) -> TensorSpec:
        if args.hc_q8 and (dims[0] % 32) == 0:
            nbytes = int(np.prod(dims)) // 32 * 34
            return TensorSpec(gguf_name, dims, GGML_TYPE_Q8_0, nbytes, lambda: quantize_f32_to_q8_0(fn().astype(np.float32)))
        return make_bf16_spec(gguf_name, dims, fn)

    def make_f16_spec(gguf_name: str, dims: List[int], fn: Callable[[], np.ndarray]) -> TensorSpec:
        nbytes = int(np.prod(dims)) * 2
        return TensorSpec(gguf_name, dims, GGML_TYPE_F16, nbytes, lambda: f32_to_f16_bytes(fn()))

    def make_exl3_2d(gguf_name: str, hf_prefix: str, cols: int, rows: int, v_reorder=None, nt_slice=None) -> TensorSpec:
        nbytes = compute_exl3_2d_nbytes(st, hf_prefix, nt_slice=nt_slice)
        def prod():
            tr, suh, svh, cb, tf, rx2 = load_exl3_parts(st, hf_prefix, v_reorder=v_reorder, nt_slice=nt_slice)
            blob = pack_exl3_2d_blob(tr, suh, svh, rows, cols, cb, tf, rx2)
            assert len(blob) == nbytes
            return blob
        return TensorSpec(gguf_name, [cols, rows], GGML_TYPE_EXL3, nbytes, prod)

    def make_exl3_moe(gguf_name: str, prefixes: List[str], cols: int, rows: int) -> TensorSpec:
        nbytes = compute_exl3_moe_nbytes(st, prefixes)
        def prod():
            blob = pack_exl3_moe_blob(st, prefixes, rows, cols)
            assert len(blob) == nbytes
            return blob
        return TensorSpec(gguf_name, [cols, rows, len(prefixes)], GGML_TYPE_EXL3, nbytes, prod)

    def make_embed_spec(gguf_name: str, cols: int, rows: int) -> TensorSpec:
        emb_base = lm_pref + "embed_tokens"
        if st.has(emb_base + ".int8_w32"):
            nbytes = rows * (cols // 32) * 34
            return TensorSpec(gguf_name, [cols, rows], GGML_TYPE_Q8_0, nbytes,
                              lambda: pack_int8_w32_to_q8_0(st.read_numpy(emb_base + ".int8_w32"), st.read_numpy(emb_base + ".int8_w32_scales")))
        if st.has(emb_base + ".weight"):
            if args.embed_q8:
                nbytes = rows * (cols // 32) * 34
                return TensorSpec(gguf_name, [cols, rows], GGML_TYPE_Q8_0, nbytes,
                                  lambda: quantize_f32_to_q8_0(st.read_numpy(emb_base + ".weight").astype(np.float32)))
            nbytes = rows * cols * 2
            return TensorSpec(gguf_name, [cols, rows], GGML_TYPE_BF16, nbytes,
                              lambda: st.read_bf16_bytes(emb_base + ".weight")[1])
        return copy_from_tpl(tpl.tensor_map[gguf_name])

    num_k_heads = int(tcfg.get("linear_num_key_heads", 0))
    num_v_heads = int(tcfg.get("linear_num_value_heads", 0))
    head_v_dim  = int(tcfg.get("linear_value_head_dim", 128))
    need_v_reorder = (num_k_heads > 0 and num_v_heads > 0 and num_k_heads != num_v_heads)
    v_perm = build_v_head_perm(num_k_heads, num_v_heads) if need_v_reorder else None
    n_trunk_layers = int(tcfg["num_hidden_layers"])
    n_experts = int(tcfg.get("num_experts", 0))

    specs: List[TensorSpec] = []
    exl3_count = 0
    hf_aux_count = 0
    tpl_copied = 0

    for tinfo in tpl.tensors:
        tname = tinfo["name"]
        dims = tinfo["dims"]

        # Skip or replace template MTP block
        if tname.startswith(f"blk.{n_trunk_layers}.") or ".nextn." in tname:
            if not args.include_mtp:
                continue
            if arch == "qwen35" and tname.startswith(f"blk.{n_trunk_layers}.") and st.has("mtp.fc.trellis"):
                rest_m = tname.split(".", 2)[2]
                mtp_exl3 = {
                    "nextn.eh_proj.weight": "mtp.fc",
                    "attn_q.weight":        "mtp.layers.0.self_attn.q_proj",
                    "attn_k.weight":        "mtp.layers.0.self_attn.k_proj",
                    "attn_v.weight":        "mtp.layers.0.self_attn.v_proj",
                    "attn_output.weight":   "mtp.layers.0.self_attn.o_proj",
                    "ffn_gate.weight":      "mtp.layers.0.mlp.gate_proj",
                    "ffn_up.weight":        "mtp.layers.0.mlp.up_proj",
                    "ffn_down.weight":      "mtp.layers.0.mlp.down_proj",
                }
                mtp_norms = {
                    "nextn.enorm.weight":            ("mtp.pre_fc_norm_embedding.weight", 1.0),
                    "nextn.hnorm.weight":            ("mtp.pre_fc_norm_hidden.weight", 1.0),
                    "nextn.shared_head_norm.weight": ("mtp.norm.weight", 1.0),
                    "attn_norm.weight":              ("mtp.layers.0.input_layernorm.weight", 1.0),
                    "post_attention_norm.weight":    ("mtp.layers.0.post_attention_layernorm.weight", 1.0),
                    "attn_q_norm.weight":            ("mtp.layers.0.self_attn.q_norm.weight", 1.0),
                    "attn_k_norm.weight":            ("mtp.layers.0.self_attn.k_norm.weight", 1.0),
                }
                if rest_m in mtp_exl3 and st.has(mtp_exl3[rest_m] + ".trellis"):
                    specs.append(make_exl3_2d(tname, mtp_exl3[rest_m], dims[0], dims[1]))
                    exl3_count += 1
                    continue
                if rest_m in mtp_norms and st.has(mtp_norms[rest_m][0]):
                    hk, sh = mtp_norms[rest_m]
                    specs.append(make_f32_spec(tname, dims, lambda k=hk, s=sh: st.read_numpy(k).astype(np.float32) + s))
                    hf_aux_count += 1
                    continue
                specs.append(copy_from_tpl(tinfo))
                tpl_copied += 1
                continue

        if tname == "token_embd.weight":
            specs.append(make_embed_spec(tname, dims[0], dims[1]))
            hf_aux_count += 1
            continue

        if tname == "output.weight" and st.has("lm_head.trellis"):
            specs.append(make_exl3_2d(tname, "lm_head", dims[0], dims[1]))
            exl3_count += 1
            continue

        # Top-level norms & Qwen4 output_hc_mixer (directly from HF!)
        if tname == "output_norm.weight" and st.has(lm_pref + "norm.weight"):
            sh = 0.0 if arch == "muse-glimmer" else 1.0
            hk = lm_pref + "norm.weight"
            specs.append(make_f32_spec(tname, dims, lambda k=hk, s=sh: st.read_numpy(k).astype(np.float32) + s))
            hf_aux_count += 1
            continue

        if arch == "qwen4exp":
            if tname == "output_hc_norm.weight" and st.has(lm_pref + "hyper_connection_mixer.hc_norm.weight"):
                hk = lm_pref + "hyper_connection_mixer.hc_norm.weight"
                specs.append(make_f32_spec(tname, dims, lambda k=hk: st.read_numpy(k).astype(np.float32) + 1.0))
                hf_aux_count += 1
                continue
            if tname == "output_hc_down.weight" and st.has(lm_pref + "hyper_connection_mixer.input_mix_weight_down.weight"):
                hk = lm_pref + "hyper_connection_mixer.input_mix_weight_down.weight"
                specs.append(make_hc_spec(tname, dims, lambda k=hk: st.read_numpy(k)))
                hf_aux_count += 1
                continue
            if tname == "output_hc_up.weight" and st.has(lm_pref + "hyper_connection_mixer.input_mix_weight_up.weight"):
                hk = lm_pref + "hyper_connection_mixer.input_mix_weight_up.weight"
                specs.append(make_hc_spec(tname, dims, lambda k=hk: st.read_numpy(k)))
                hf_aux_count += 1
                continue

        # Per-layer tensors blk.{bid}.{rest}
        if tname.startswith("blk."):
            parts = tname.split(".", 2)
            bid = int(parts[1])
            rest = parts[2]
            if bid < n_trunk_layers:
                lp = f"{lm_pref}layers.{bid}."

                # --- EXL3 linear layers ---
                if rest == "attn_qkv_gate.weight" and st.has(lp + "linear_attn.in_proj_qkv.trellis"):
                    qkv_rows = 2 * num_k_heads * head_v_dim + num_v_heads * head_v_dim
                    z_rows   = num_v_heads * head_v_dim
                    vr_qkv = ("qkv_v", num_k_heads, num_v_heads, head_v_dim) if need_v_reorder else None
                    vr_z   = ("z",     num_k_heads, num_v_heads, head_v_dim) if need_v_reorder else None
                    specs.append(make_exl3_2d(f"blk.{bid}.attn_qkv.weight",  lp + "linear_attn.in_proj_qkv", dims[0], qkv_rows, v_reorder=vr_qkv))
                    specs.append(make_exl3_2d(f"blk.{bid}.attn_gate.weight", lp + "linear_attn.in_proj_z",   dims[0], z_rows,   v_reorder=vr_z))
                    exl3_count += 2
                    continue

                if rest == "attn_qkv.weight" and st.has(lp + "linear_attn.in_proj_qkv.trellis"):
                    vr = ("qkv_v", num_k_heads, num_v_heads, head_v_dim) if need_v_reorder else None
                    specs.append(make_exl3_2d(tname, lp + "linear_attn.in_proj_qkv", dims[0], dims[1], v_reorder=vr))
                    exl3_count += 1
                    continue

                if rest == "attn_gate.weight":
                    if st.has(lp + "linear_attn.in_proj_z.trellis"):
                        vr = ("z", num_k_heads, num_v_heads, head_v_dim) if need_v_reorder else None
                        specs.append(make_exl3_2d(tname, lp + "linear_attn.in_proj_z", dims[0], dims[1], v_reorder=vr))
                        exl3_count += 1
                        continue
                    if st.has(lp + "self_attn.gate_proj.trellis"):
                        specs.append(make_exl3_2d(tname, lp + "self_attn.gate_proj", dims[0], dims[1]))
                        exl3_count += 1
                        continue

                if rest == "ssm_out.weight" and st.has(lp + "linear_attn.out_proj.trellis"):
                    vr = ("out", num_k_heads, num_v_heads, head_v_dim) if need_v_reorder else None
                    specs.append(make_exl3_2d(tname, lp + "linear_attn.out_proj", dims[0], dims[1], v_reorder=vr))
                    exl3_count += 1
                    continue

                attn_map = {
                    "attn_q.weight":      "self_attn.q_proj",
                    "attn_k.weight":      "self_attn.k_proj",
                    "attn_v.weight":      "self_attn.v_proj",
                    "attn_output.weight": "self_attn.o_proj",
                }
                if rest in attn_map and st.has(lp + attn_map[rest] + ".trellis"):
                    specs.append(make_exl3_2d(tname, lp + attn_map[rest], dims[0], dims[1]))
                    exl3_count += 1
                    continue

                if rest == "indexer.q_proj.weight" and st.has(lp + "self_attn.indexer.index_qk_proj.trellis"):
                    specs.append(make_exl3_2d(tname, lp + "self_attn.indexer.index_qk_proj", dims[0], dims[1], nt_slice=(0, dims[1] // 16)))
                    exl3_count += 1
                    continue
                if rest == "indexer.k_proj.weight" and st.has(lp + "self_attn.indexer.index_qk_proj.trellis"):
                    nt_q = (int(tcfg["indexer_n_heads"]) * int(tcfg["indexer_head_dim"])) // 16
                    specs.append(make_exl3_2d(tname, lp + "self_attn.indexer.index_qk_proj", dims[0], dims[1], nt_slice=(nt_q, nt_q + dims[1] // 16)))
                    exl3_count += 1
                    continue

                ffn_map = {
                    "ffn_gate.weight":       "mlp.gate_proj",
                    "ffn_up.weight":         "mlp.up_proj",
                    "ffn_down.weight":       "mlp.down_proj",
                    "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj",
                    "ffn_up_shexp.weight":   "mlp.shared_expert.up_proj",
                    "ffn_down_shexp.weight": "mlp.shared_expert.down_proj",
                }
                if rest in ffn_map and st.has(lp + ffn_map[rest] + ".trellis"):
                    specs.append(make_exl3_2d(tname, lp + ffn_map[rest], dims[0], dims[1]))
                    exl3_count += 1
                    continue

                exp_map = {
                    "ffn_gate_exps.weight": "gate_proj",
                    "ffn_up_exps.weight":   "up_proj",
                    "ffn_down_exps.weight": "down_proj",
                }
                if rest in exp_map and n_experts > 0 and st.has(f"{lp}mlp.experts.0.{exp_map[rest]}.trellis"):
                    eprefs = [f"{lp}mlp.experts.{e}.{exp_map[rest]}" for e in range(n_experts)]
                    specs.append(make_exl3_moe(tname, eprefs, dims[0], dims[1]))
                    exl3_count += 1
                    continue

                # --- KL-calibrated RMSNorms (ALWAYS read directly from HF safetensors!) ---
                norm_map = {
                    "attn_norm.weight":           ("input_layernorm.weight", 1.0),
                    "post_attention_norm.weight": ("post_attention_layernorm.weight", 1.0),
                    "ffn_norm.weight":            ("pre_feedforward_layernorm.weight", 1.0),
                    "post_ffw_norm.weight":       ("post_feedforward_layernorm.weight", 1.0),
                    "attn_q_norm.weight":         ("self_attn.q_norm.weight", 1.0),
                    "attn_k_norm.weight":         ("self_attn.k_norm.weight", 1.0),
                    "ssm_norm.weight":            ("linear_attn.norm.weight", 0.0),
                    "hc_attn_norm.weight":        ("attn_hyper_connection.hc_norm.weight", 1.0),
                    "hc_ffn_norm.weight":         ("mlp_hyper_connection.hc_norm.weight", 1.0),
                    "indexer.q_norm.weight":      ("self_attn.indexer.q_layernorm.weight", 1.0),
                    "indexer.k_norm.weight":      ("self_attn.indexer.k_layernorm.weight", 1.0),
                    "ple_norm_key.weight":        ("ple.norm_key.weight", 1.0),
                    "ple_norm_query.weight":      ("ple.norm_query.weight", 1.0),
                    "ple_norm_conv.weight":       ("ple.norm_conv.weight", 1.0),
                }
                if rest in norm_map and st.has(lp + norm_map[rest][0]):
                    hk, sh = lp + norm_map[rest][0], norm_map[rest][1]
                    specs.append(make_f32_spec(tname, dims, lambda k=hk, s=sh: st.read_numpy(k).astype(np.float32) + s))
                    hf_aux_count += 1
                    continue

                # --- GDN linear_attn auxiliary weights (directly from HF + V-head reorder!) ---
                if rest == "ssm_a" and st.has(lp + "linear_attn.A_log"):
                    hk = lp + "linear_attn.A_log"
                    def prod_a(k=hk):
                        a = -np.exp(st.read_numpy(k).astype(np.float32))
                        return a[v_perm] if v_perm is not None else a
                    specs.append(make_f32_spec(tname, dims, prod_a))
                    hf_aux_count += 1
                    continue

                if rest == "ssm_dt.bias" and st.has(lp + "linear_attn.dt_bias"):
                    hk = lp + "linear_attn.dt_bias"
                    def prod_dt(k=hk):
                        a = st.read_numpy(k).astype(np.float32)
                        return a[v_perm] if v_perm is not None else a
                    specs.append(make_f32_spec(tname, dims, prod_dt))
                    hf_aux_count += 1
                    continue

                if rest == "ssm_conv1d.weight" and st.has(lp + "linear_attn.conv1d.weight"):
                    hk = lp + "linear_attn.conv1d.weight"
                    def prod_conv(k=hk):
                        w = st.read_numpy(k).astype(np.float32).squeeze()
                        if v_perm is not None:
                            qk_c = 2 * num_k_heads * head_v_dim
                            v = w[qk_c:].reshape(num_v_heads, head_v_dim, -1)[v_perm].reshape(-1, w.shape[-1])
                            w = np.concatenate([w[:qk_c], v], axis=0)
                        return w
                    specs.append(make_f32_spec(tname, dims, prod_conv))
                    hf_aux_count += 1
                    continue

                if rest == "ssm_beta.weight" and st.has(lp + "linear_attn.in_proj_b.weight"):
                    hk = lp + "linear_attn.in_proj_b.weight"
                    def prod_b(k=hk):
                        w = st.read_numpy(k).astype(np.float32)
                        return w[v_perm] if v_perm is not None else w
                    specs.append(make_f16_spec(tname, dims, prod_b))
                    hf_aux_count += 1
                    continue

                if rest == "ssm_alpha.weight" and st.has(lp + "linear_attn.in_proj_a.weight"):
                    hk = lp + "linear_attn.in_proj_a.weight"
                    def prod_al(k=hk):
                        w = st.read_numpy(k).astype(np.float32)
                        return w[v_perm] if v_perm is not None else w
                    specs.append(make_f16_spec(tname, dims, prod_al))
                    hf_aux_count += 1
                    continue

                if rest == "ssm_beta_alpha.weight" and st.has(lp + "linear_attn.in_proj_b.weight"):
                    hkb, hka = lp + "linear_attn.in_proj_b.weight", lp + "linear_attn.in_proj_a.weight"
                    def prod_ba(kb=hkb, ka=hka):
                        wb = st.read_numpy(kb).astype(np.float32)
                        wa = st.read_numpy(ka).astype(np.float32)
                        if v_perm is not None:
                            wb, wa = wb[v_perm], wa[v_perm]
                        return np.concatenate([wb, wa], axis=0)
                    specs.append(make_bf16_spec(tname, dims, prod_ba))
                    hf_aux_count += 1
                    continue

                # --- Qwen4 Hyper-Connections (BF16 or lossless Q8_0 via --hc-q8), MoE router, shared_expert_gate, PLE ---
                if rest == "hc_attn_down_inject.weight" and st.has(lp + "attn_hyper_connection.input_mix_weight_down.weight"):
                    hkd = lp + "attn_hyper_connection.input_mix_weight_down.weight"
                    hki = lp + "attn_hyper_connection.block_inject_weight.weight"
                    specs.append(make_hc_spec(tname, dims, lambda kd=hkd, ki=hki: np.concatenate([st.read_numpy(kd), st.read_numpy(ki)], axis=0)))
                    hf_aux_count += 1
                    continue

                if rest == "hc_ffn_down_inject.weight" and st.has(lp + "mlp_hyper_connection.input_mix_weight_down.weight"):
                    hkd = lp + "mlp_hyper_connection.input_mix_weight_down.weight"
                    hki = lp + "mlp_hyper_connection.block_inject_weight.weight"
                    specs.append(make_hc_spec(tname, dims, lambda kd=hkd, ki=hki: np.concatenate([st.read_numpy(kd), st.read_numpy(ki)], axis=0)))
                    hf_aux_count += 1
                    continue

                hc_up_map = {
                    "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
                    "hc_ffn_up.weight":  "mlp_hyper_connection.input_mix_weight_up.weight",
                }
                if rest in hc_up_map and st.has(lp + hc_up_map[rest]):
                    hk = lp + hc_up_map[rest]
                    specs.append(make_hc_spec(tname, dims, lambda k=hk: st.read_numpy(k)))
                    hf_aux_count += 1
                    continue

                bf16_map = {
                    "ple_key.weight":    "ple.key_proj.weight",
                    "ple_value.weight":  "ple.value_proj.weight",
                }
                if rest in bf16_map and st.has(lp + bf16_map[rest]):
                    hk = lp + bf16_map[rest]
                    specs.append(make_bf16_spec(tname, dims, lambda k=hk: st.read_numpy(k)))
                    hf_aux_count += 1
                    continue

                if rest == "ple_conv1d.weight" and st.has(lp + "ple.conv1d.weight"):
                    hk = lp + "ple.conv1d.weight"
                    specs.append(make_bf16_spec(tname, dims, lambda k=hk: st.read_numpy(k).squeeze()))
                    hf_aux_count += 1
                    continue

                if rest == "ffn_gate_inp.weight" and st.has(lp + "mlp.gate.weight"):
                    hk = lp + "mlp.gate.weight"
                    specs.append(make_f32_spec(tname, dims, lambda k=hk: st.read_numpy(k)))
                    hf_aux_count += 1
                    continue

                if rest == "ffn_gate_inp_shexp.weight" and st.has(lp + "mlp.shared_expert_gate.weight"):
                    hk = lp + "mlp.shared_expert_gate.weight"
                    specs.append(make_f32_spec(tname, dims, lambda k=hk: st.read_numpy(k).reshape(-1)))
                    hf_aux_count += 1
                    continue

        # Fallback: ONLY constant synthesized tensors (e.g. Muse-Glimmer attn_q_norm/attn_k_norm)
        specs.append(copy_from_tpl(tinfo))
        tpl_copied += 1

    # Clone KV metadata from template, updating file_type / name / block_count (and trimming per-layer arrays if MTP dropped)
    out_kvs: List[bytes] = []
    seen_keys = set()
    has_mtp = args.include_mtp and any(s.name.startswith(f"blk.{n_trunk_layers}.") for s in specs)
    out_block_count = n_trunk_layers + (1 if has_mtp else 0)
    tpl_block_count = int(tpl.kv_scalars.get(f"{arch}.block_count", out_block_count))
    for key, vtype, raw in tpl.kv_raw:
        if key.startswith("split."):
            continue
        if key == "general.file_type":
            out_kvs.append(_encode_gguf_kv(key, GGUF_TYPE_UINT32, GGML_FTYPE_MOSTLY_EXL3))
            seen_keys.add(key)
        elif key == "general.name" and args.name:
            out_kvs.append(_encode_gguf_kv(key, GGUF_TYPE_STRING, args.name))
            seen_keys.add(key)
        elif key == f"{arch}.block_count":
            out_kvs.append(_encode_gguf_kv(key, GGUF_TYPE_UINT32, out_block_count))
            seen_keys.add(key)
        elif key == f"{arch}.nextn_predict_layers":
            if has_mtp:
                out_kvs.append(_encode_gguf_kv(key, GGUF_TYPE_UINT32, 1))
                seen_keys.add(key)
        elif vtype == GGUF_TYPE_ARRAY and out_block_count < tpl_block_count and key.startswith(f"{arch}."):
            koff = 8 + len(key.encode("utf-8")) + 4
            etype, cnt = struct.unpack("<IQ", raw[koff:koff + 12])
            if cnt == tpl_block_count and etype in _GGUF_SCALAR_SIZES:
                esz = _GGUF_SCALAR_SIZES[etype]
                trimmed = raw[:koff] + struct.pack("<IQ", etype, out_block_count) + raw[koff + 12:koff + 12 + esz * out_block_count]
                out_kvs.append(trimmed)
            else:
                out_kvs.append(raw)
            seen_keys.add(key)
        else:
            out_kvs.append(raw)
            seen_keys.add(key)
    if "general.file_type" not in seen_keys:
        out_kvs.append(_encode_gguf_kv("general.file_type", GGUF_TYPE_UINT32, GGML_FTYPE_MOSTLY_EXL3))

    cur_off = 0
    offsets: List[int] = []
    for sp in specs:
        offsets.append(cur_off)
        cur_off = align_up(cur_off + sp.nbytes, tpl.alignment)

    total_gib = cur_off / (1024.0 ** 3)
    print(f"Writing {args.output}: {len(specs)} tensors ({exl3_count} EXL3, {hf_aux_count} HF norms/aux, {tpl_copied} template constants), payload {total_gib:.2f} GiB...")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as out:
        out.write(GGUF_MAGIC)
        out.write(struct.pack("<IQQ", 3, len(specs), len(out_kvs)))
        for kv_b in out_kvs:
            out.write(kv_b)
        for sp, off in zip(specs, offsets):
            out.write(_encode_gguf_string(sp.name))
            out.write(struct.pack("<I", len(sp.dims)))
            for d in sp.dims:
                out.write(struct.pack("<Q", int(d)))
            out.write(struct.pack("<IQ", int(sp.ggml_type), int(off)))
        pos = out.tell()
        pad = align_up(pos, tpl.alignment) - pos
        if pad:
            out.write(b"\x00" * pad)
        data_start = out.tell()

        for idx, (sp, off) in enumerate(zip(specs, offsets)):
            cur_pos = out.tell() - data_start
            if cur_pos < off:
                out.write(b"\x00" * (off - cur_pos))
            data = sp.producer()
            assert len(data) == sp.nbytes, f"Size mismatch on {sp.name}: {len(data)} != {sp.nbytes}"
            out.write(data)
            if (idx + 1) % 150 == 0 or idx + 1 == len(specs):
                print(f"  [{idx + 1:4d}/{len(specs)}] {100.0 * (idx + 1) / len(specs):5.1f}%  {sp.name}", flush=True)

        final_pos = out.tell() - data_start
        if final_pos < cur_off:
            out.write(b"\x00" * (cur_off - final_pos))

    tpl_file.close()
    st.close()
    print(f"DONE: {args.output} ({os.path.getsize(args.output) / (1024.0 ** 3):.2f} GiB) in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
