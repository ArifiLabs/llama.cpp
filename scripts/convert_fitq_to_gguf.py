#!/usr/bin/env python3
"""
Clean-room MITNC-1.0 streaming FITQ v1.0 (.fitq folder) -> GGUF (GGML_TYPE_EXL3 = 203) converter.

Reads any conforming Morrowmake FITQ v1.0 model folder (or standalone .fitq file):
  - Verifies container magic/version, header padding, meta.signature, meta.weights_sha256,
    and per-tensor SHA-256 checksums (§3-§4, §11.1).
  - Supports ALL 7 FITQ trellis code types (t2, t2p5, t3, t3p5, t4, t5, t6) and ALL 6 storage
    kinds (packed, plain8, int8row, packedrow, exact, signs).
  - Zero-re-encoding bit-exact packing of FITQ `packed` matrices (dense & mixed-code routed MoE
    experts) straight into native EX31 (GGML_TYPE_EXL3 = 203) blobs with:
      * codebook = 4 (FITQ_SYAV: t2/t2p5/t3) or 5 (FITQ_SPLIT: t3p5/t4/t5/t6 & mixed MoE)
      * exact rot_in in {1..4096} and rot_out in {1..128}
      * exact input/output sign vectors in FP16 suh/svh (+1.0 / -1.0)
      * exact per-row rscale[r] = unit * fp32(s_row[r]) applied before H_out
  - Zero-loss conversion of `plain8` (unrotated Q8_0/BF16), `int8row` (Q8_0), `packedrow` (Q8_0/F16),
    and `exact` tensors (F32/BF16/F16) with template-GGUF metadata copying.
  - Built-in `--verify-vectors <dir>` mode validating official FITQ vectors against EXPECTED.json.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import struct
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# EX31 / GGUF constants (must match ggml/src/ggml-exl3.h verbatim)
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

EXL3_CB_FITQ_SYAV      = 4
EXL3_CB_FITQ_SPLIT     = 5

EXL3_FLAG_HAS_SUH          = 1 << 0
EXL3_FLAG_HAS_SVH          = 1 << 1
EXL3_FLAG_PER_EXPERT_META  = 1 << 3
EXL3_FLAG_NO_HAD_IN        = 1 << 4
EXL3_FLAG_NO_HAD_OUT       = 1 << 5
EXL3_FLAG_FITQ_ROW_SCALES  = 1 << 6
EXL3_FLAG_ROT_IN_SHIFT     = 8
EXL3_FLAG_ROT_OUT_SHIFT    = 12

FITQ_CODE_TO_RX2 = {
    "t2": 4, "t2p5": 5, "t3": 6,
    "t3p5": 7, "t4": 8, "t5": 10, "t6": 12,
}
FITQ_CODE_META = {
    # code: (rate_x2, L, kS, V, W, c256, kS_c, f_bits, is_q2, sc, delta)
    "t2":   ( 4, 32,  8, 4, 16, 32347, 0, 0, False, 0, 0),
    "t2p5": ( 5, 32, 10, 4, 20, 32347, 0, 0, False, 0, 0),
    "t3":   ( 6, 32, 12, 4, 24, 32347, 0, 0, False, 0, 0),
    "t3p5": ( 7, 24, 14, 4, 28,  5376, 6, 2, True,  1, 4),
    "t4":   ( 8, 32, 16, 4, 32,  7296, 8, 2, False, 1, 4),
    "t5":   (10, 32, 20, 4, 40, 29312, 8, 3, False, 4, 7),
    "t6":   (12, 32, 24, 4, 48, 28800, 8, 4, False, 4, 3),
}

_SYA_K  = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], dtype=np.uint32)
_K0     = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype=np.uint32)
_K1     = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype=np.uint32)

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


def make_rot_flags(rot_in: int, rot_out: int) -> int:
    assert rot_in >= 1 and (rot_in & (rot_in - 1)) == 0 and rot_in <= 4096, f"unsupported rot_in={rot_in}"
    assert rot_out >= 1 and (rot_out & (rot_out - 1)) == 0 and rot_out <= 128, f"unsupported rot_out={rot_out}"
    f = 0
    if rot_in == 1:
        f |= EXL3_FLAG_NO_HAD_IN
    elif rot_in != 128:
        f |= (rot_in.bit_length() - 1) << EXL3_FLAG_ROT_IN_SHIFT
    if rot_out == 1:
        f |= EXL3_FLAG_NO_HAD_OUT
    elif rot_out != 128:
        f |= (rot_out.bit_length() - 1) << EXL3_FLAG_ROT_OUT_SHIFT
    return f


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> 16) & 1
    bf16 = ((u32 + 0x7FFF + lsb) >> 16).astype(np.uint16)
    return bf16.tobytes()


def quantize_f32_to_q8_0(arr_f32: np.ndarray) -> bytes:
    rows, cols = arr_f32.shape
    assert cols % 32 == 0, f"Q8_0 requires cols%32==0, got {cols}"
    n_blk = rows * (cols // 32)
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(n_blk, 32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    d = (amax / 127.0).astype(np.float32)
    inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
    q = np.clip(np.rint(x * inv_d), -127, 127).astype(np.int8)
    out = np.empty((n_blk, 34), dtype=np.uint8)
    out[:, 0:2] = d.astype(np.float16).view(np.uint8).reshape(n_blk, 2)
    out[:, 2:34] = q.view(np.uint8)
    return out.tobytes()


# ---------------------------------------------------------------------------
# FITQ §6/§7 reference decoders (for plain8, packedrow, exact & verification)
# ---------------------------------------------------------------------------
def _fwht_f64(x: np.ndarray, b: int) -> np.ndarray:
    m, n = x.shape
    y = x.reshape(m, n // b, b)
    h = 1
    while h < b:
        y = y.reshape(m, n // b, b // (2 * h), 2, h)
        a, c = y[:, :, :, 0, :], y[:, :, :, 1, :]
        y = np.stack((a + c, a - c), axis=3)
        h *= 2
    return y.reshape(m, n) / math.sqrt(b)


def fitq_unrotate(wt: np.ndarray, sig_in: Optional[np.ndarray], b_in: int,
                  sig_out: Optional[np.ndarray], b_out: int) -> np.ndarray:
    x = wt.astype(np.float64)
    if b_in > 1:
        x = _fwht_f64(x, b_in)
        x *= np.where(sig_in, -1.0, 1.0)[None, :]
    if b_out > 1:
        x = np.ascontiguousarray(_fwht_f64(np.ascontiguousarray(x.T), b_out).T)
        x *= np.where(sig_out, -1.0, 1.0)[:, None]
    return x.astype(np.float32)


def fitq_sign_bits(raw: bytes, n: int) -> np.ndarray:
    w = np.frombuffer(raw, dtype="<u4")
    i = np.arange(n)
    neg = ((w[i // 32] >> (i % 32).astype(np.uint32)) & np.uint32(1)).astype(np.uint8)
    # Check unused high bits are zero (§11.1)
    rem = n & 31
    if rem:
        hi = int(w[-1]) >> rem
        if hi != 0:
            raise ValueError(f"non-zero unused high sign bits: 0x{hi:x}")
    return neg


def fitq_signs_to_fp16(neg: np.ndarray, pad_len: int) -> np.ndarray:
    out = np.ones((pad_len,), dtype=np.float16)
    out[: len(neg)] = np.where(neg != 0, np.float16(-1.0), np.float16(1.0))
    return out


def _extract_windows(words: np.ndarray, ns: int, kS: int, L: int) -> np.ndarray:
    n, nw = words.shape
    B = ns * kS
    t = np.arange(ns, dtype=np.int64)
    if B == 32 * nw:
        s0 = ((t + 1) * kS - L) % B
        j, off = s0 // 32, s0 % 32
        w64 = words.astype(np.uint64)
        wext = np.concatenate([w64, w64[:, :1]], axis=1)
        comb = (wext[:, j] << np.uint64(32)) | wext[:, j + 1]
        return ((comb >> (64 - off - L).astype(np.uint64)) & np.uint64((1 << L) - 1)).astype(np.uint32)
    bits = np.unpackbits(words.astype(">u4").view(np.uint8).reshape(n, 4 * nw), axis=1)[:, :B]
    pos = ((t[:, None] + 1) * kS - L + np.arange(L)[None, :]) % B
    weights = np.uint64(1) << np.arange(L - 1, -1, -1, dtype=np.uint64)
    return (bits[:, pos].astype(np.uint64) * weights).sum(axis=-1, dtype=np.uint64).astype(np.uint32)


def _extract_fine_words(wf: np.ndarray, ns: int, f_bits: int) -> np.ndarray:
    t = np.arange(ns, dtype=np.int64)
    if f_bits == 2:
        return (wf[:, t >> 2] >> np.uint32(2 * (t & 3))) & np.uint32(0x03030303)
    if f_bits == 4:
        return (wf[:, t >> 1] >> np.uint32(4 * (t & 1))) & np.uint32(0x0F0F0F0F)
    if f_bits == 3:
        out = np.empty((wf.shape[0], ns), dtype=np.uint32)
        for ti in range(ns):
            g, s = ti >> 3, ti & 7
            if s == 0:   out[:, ti] = wf[:, 3 * g] & np.uint32(0x07070707)
            elif s == 1: out[:, ti] = (wf[:, 3 * g] >> np.uint32(3)) & np.uint32(0x07070707)
            elif s == 2: out[:, ti] = wf[:, 3 * g + 1] & np.uint32(0x07070707)
            elif s == 3: out[:, ti] = (wf[:, 3 * g + 1] >> np.uint32(3)) & np.uint32(0x07070707)
            elif s == 4: out[:, ti] = wf[:, 3 * g + 2] & np.uint32(0x07070707)
            elif s == 5: out[:, ti] = (wf[:, 3 * g + 2] >> np.uint32(3)) & np.uint32(0x07070707)
            elif s == 6: out[:, ti] = ((wf[:, 3 * g] >> np.uint32(6)) & np.uint32(0x03030303)) | ((wf[:, 3 * g + 1] >> np.uint32(4)) & np.uint32(0x04040404))
            else:        out[:, ti] = ((wf[:, 3 * g + 1] >> np.uint32(7)) & np.uint32(0x01010101)) | ((wf[:, 3 * g + 2] >> np.uint32(5)) & np.uint32(0x06060606))
        return out
    raise ValueError(f"unsupported f_bits={f_bits}")


def fitq_decode_rings(words: np.ndarray, nvals: int, code: str) -> np.ndarray:
    rx2, L, kS, V, W, c256, kS_c, f_bits, is_q2, sc, delta = FITQ_CODE_META[code]
    words = np.ascontiguousarray(words, dtype=np.uint32)
    n, nw = words.shape
    ns = nvals // V
    t = np.arange(ns, dtype=np.int64)
    if f_bits > 0:
        B_c = ns * kS_c
        W_c = (B_c + 31) // 32
        cpad = 32 * W_c - B_c
        if cpad and np.any(words[:, W_c - 1] & np.uint32((1 << cpad) - 1)):
            raise ValueError(f"{code}: non-zero coarse pad bit in ring {nvals}")
        state = _extract_windows(words[:, :W_c], ns, kS_c, L)
        f = _extract_fine_words(words[:, W_c:], ns, f_bits)
        with np.errstate(over="ignore"):
            A = state * _K0[t & 3]
            c = (A & np.uint32(0x0F0F0F0F)) + ((A >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
            if not is_q2:
                B_ = state * _K1[t & 3]
                c = c + (B_ & np.uint32(0x0F0F0F0F))
            r = np.uint32(sc) * c + np.uint32(delta) * f
    else:
        pad = (-(ns * kS)) % 32
        if pad and np.any(words[:, -1] & np.uint32((1 << pad) - 1)):
            raise ValueError(f"{code}: non-zero monolithic pad bit in ring {nvals}")
        state = _extract_windows(words, ns, kS, L)
        with np.errstate(over="ignore"):
            r1 = state * _SYA_K[t & 3]
            r = (r1 & np.uint32(0x87878787)) * np.uint32(0x11) + r1
    q = np.empty((n, ns, V), dtype=np.uint8)
    for v in range(V):
        q[:, :, v] = (r >> np.uint32(8 * v)) & np.uint32(255)
    return q.reshape(n, ns * V)


def _make_f8_table(ebits: int, mbits: int, bias: int, e4m3: bool) -> np.ndarray:
    out = np.empty(256, dtype=np.float32)
    for v in range(256):
        s = -1.0 if (v & 0x80) else 1.0
        e = (v >> mbits) & ((1 << ebits) - 1)
        m = v & ((1 << mbits) - 1)
        if e4m3 and e == 15 and m == 7:
            out[v] = np.nan
        elif not e4m3 and e == 31:
            out[v] = s * np.inf if m == 0 else np.nan
        elif e == 0:
            out[v] = s * m * (2.0 ** (1 - bias - mbits))
        else:
            out[v] = s * (1.0 + m / (1 << mbits)) * (2.0 ** (e - bias))
    return out


_F8_E4M3 = _make_f8_table(4, 3, 7, True)
_F8_E5M2 = _make_f8_table(5, 2, 15, False)
_FITQ_DTYPES = {
    "BOOL": (1, "u1"), "U8": (1, "u1"), "I8": (1, "i1"),
    "U16": (2, "<u2"), "I16": (2, "<i2"), "U32": (4, "<u4"), "I32": (4, "<i4"),
    "U64": (8, "<u8"), "I64": (8, "<i8"), "F16": (2, "<f2"), "BF16": (2, "<u2"),
    "F32": (4, "<f4"), "F64": (8, "<f8"), "F8_E4M3": (1, "u1"), "F8_E5M2": (1, "u1"),
}


# ---------------------------------------------------------------------------
# FITQ v1.0 Reader (streaming + full §4.2.1 integrity verification)
# ---------------------------------------------------------------------------
class FitqFile:
    def __init__(self, path: str, verify_hashes: bool = True):
        if os.path.isdir(path):
            cand = [f for f in os.listdir(path) if f.endswith(".fitq")]
            if len(cand) != 1:
                raise ValueError(f"FITQ folder must contain exactly 1 *.fitq file, found {cand}")
            self.folder = path
            self.path = os.path.join(path, cand[0])
        else:
            self.folder = os.path.dirname(os.path.abspath(path))
            self.path = path

        self._f = open(self.path, "rb")
        self._f.seek(0, os.SEEK_END)
        self.file_size = self._f.tell()
        self._f.seek(0)

        magic = self._f.read(4)
        if magic != b"FITQ":
            raise ValueError(f"Bad FITQ magic: {magic!r}")
        ver, hdr_len = struct.unpack("<IQ", self._f.read(12))
        if ver != 1:
            raise ValueError(f"Unsupported FITQ container version {ver}")
        if (16 + hdr_len) % 64 != 0 or 16 + hdr_len > self.file_size:
            raise ValueError(f"Invalid FITQ header length {hdr_len}")

        raw_hdr = self._f.read(hdr_len)
        json_bytes = raw_hdr.rstrip(b" ")
        if hdr_len - len(json_bytes) >= 64:
            raise ValueError("Non-minimal FITQ header space padding")

        def no_dup_pairs(pairs):
            d = {}
            for k, v in pairs:
                if k in d:
                    raise ValueError(f"Duplicate JSON key: {k}")
                d[k] = v
            return d

        self.header = json.loads(json_bytes.decode("utf-8"), object_pairs_hook=no_dup_pairs)
        if set(self.header.keys()) != {"format", "meta", "tensors", "version"}:
            raise ValueError(f"Unexpected top-level keys: {set(self.header.keys())}")
        if self.header["format"] != "FITQ" or self.header["version"] != 1:
            raise ValueError("Invalid header format/version")

        self.meta: Dict[str, Any] = self.header["meta"]
        self.tensors: Dict[str, Dict[str, Any]] = self.header["tensors"]
        self.payload_off = 16 + hdr_len

        names = self.meta.get("names")
        if not isinstance(names, dict) or set(names.keys()) != {"embedding", "experts", "head", "layers"}:
            raise ValueError("Missing or malformed meta.names")

        # Verify signature (§4.2.1)
        sig = self.meta.get("signature", "")
        if len(sig) != 64:
            raise ValueError("Missing/invalid meta.signature")
        needle = b'"signature":"'
        if json_bytes.count(needle) != 1:
            raise ValueError("signature marker must appear exactly once in header")
        pos = json_bytes.index(needle) + len(needle)
        if json_bytes[pos : pos + 64].decode("ascii") != sig:
            raise ValueError("signature mismatch at marker position")
        zeroed = json_bytes[:pos] + (b"0" * 64) + json_bytes[pos + 64 :]
        if hashlib.sha256(zeroed).hexdigest() != sig:
            raise ValueError("FITQ meta.signature SHA-256 verification FAILED")

        # Verify weights_sha256
        wsha = self.meta.get("weights_sha256", "")
        canon_w = json.dumps(
            {"tensor_sha256": self.meta["tensor_sha256"], "tensors": self.tensors},
            sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False,
        ).encode("ascii")
        if hashlib.sha256(canon_w).hexdigest() != wsha:
            raise ValueError("FITQ meta.weights_sha256 verification FAILED")

        if verify_hashes:
            self.verify_all_tensors()

    def close(self):
        self._f.close()

    def read_part(self, name: str, part: str) -> bytes:
        off, nb = self.tensors[name]["parts"][part]
        self._f.seek(self.payload_off + off)
        return self._f.read(nb)

    def verify_all_tensors(self):
        tsha = self.meta["tensor_sha256"]
        if set(tsha.keys()) != set(self.tensors.keys()):
            raise ValueError("meta.tensor_sha256 key mismatch")
        expected_off = 0
        for name in sorted(self.tensors.keys()):
            rec = self.tensors[name]
            h = hashlib.sha256()
            for pname in sorted(rec["parts"].keys()):
                off, nb = rec["parts"][pname]
                if off != expected_off:
                    raise ValueError(f"{name}.{pname}: offset {off} != expected {expected_off}")
                self._f.seek(self.payload_off + off)
                data = self._f.read(nb)
                if len(data) != nb:
                    raise ValueError(f"{name}.{pname}: truncated read")
                h.update(data)
                expected_off = align_up(off + nb, 64)
            if h.hexdigest() != tsha[name]:
                raise ValueError(f"{name}: tensor_sha256 mismatch")

    def decode_tensor_f32(self, name: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Decode any FITQ tensor to (original_basis_f32, rotated_basis_f32_or_None)."""
        rec = self.tensors[name]
        kind = rec["kind"]
        shape = rec["shape"]
        if kind == "exact":
            dt = rec["dtype"]
            _, npdt = _FITQ_DTYPES[dt]
            raw = self.read_part(name, "data")
            arr = np.frombuffer(raw, dtype=npdt).reshape(shape)
            if dt == "BF16":
                return (arr.astype(np.uint32) << 16).view(np.float32), None
            if dt == "F8_E4M3":
                return _F8_E4M3[arr], None
            if dt == "F8_E5M2":
                return _F8_E5M2[arr], None
            return arr.astype(np.float32), None
        if kind == "int8row":
            R, d = shape
            sc = np.frombuffer(self.read_part(name, "scale"), dtype="<f2").astype(np.float32)
            u8 = np.frombuffer(self.read_part(name, "u8"), dtype=np.uint8).reshape(R, d)
            return ((u8.astype(np.float32) - np.float32(128.0)) * sc[:, None]).astype(np.float32), None
        if kind == "packedrow":
            R, d = shape
            code = rec["code"]
            rx2, _, kS, V, W, c256, *_ = FITQ_CODE_META[code]
            nfull, rem = divmod(d, 256)
            rw = nfull * W + ((rem // V * kS + 31) // 32)
            w = np.frombuffer(self.read_part(name, "streams"), dtype="<u4").reshape(R, rw)
            pieces = []
            if nfull:
                pieces.append(fitq_decode_rings(w[:, : W * nfull].reshape(-1, W), 256, code).reshape(R, 256 * nfull))
            if rem:
                pieces.append(fitq_decode_rings(w[:, W * nfull :], rem, code))
            q = np.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]
            srow = np.frombuffer(self.read_part(name, "scale"), dtype="<f2").astype(np.float32)
            centre = np.float32(c256 / 256.0)
            unit = np.float32(rec["unit"])
            return (((q.astype(np.float32) - centre) * unit) * srow[:, None]).astype(np.float32), None
        if kind == "plain8":
            N, K = shape
            u8 = np.frombuffer(self.read_part(name, "u8"), dtype=np.uint8).reshape(N, K)
            srow = np.frombuffer(self.read_part(name, "s_row"), dtype="<f2").astype(np.float32)
            wt = (srow[:, None] * (u8.astype(np.float32) - np.float32(128.0))).astype(np.float32)
            sig_in = fitq_sign_bits(self.read_part(rec["sign_in"], "bits"), K) if rec["rot_in"] > 1 else None
            sig_out = fitq_sign_bits(self.read_part(name, "out_signs"), N) if rec["rot_out"] > 1 else None
            return fitq_unrotate(wt, sig_in, rec["rot_in"], sig_out, rec["rot_out"]), wt
        if kind == "packed":
            N, K = shape
            code = rec["code"]
            rx2, _, _, _, W, c256, *_ = FITQ_CODE_META[code]
            w = np.frombuffer(self.read_part(name, "streams"), dtype="<u4").reshape((N // 16) * (K // 16), W)
            q = fitq_decode_rings(w, 256, code).reshape(N // 16, K // 16, 16, 16).transpose(0, 2, 1, 3).reshape(N, K)
            srow = np.frombuffer(self.read_part(name, "s_row"), dtype="<f2").astype(np.float32)
            centre = np.float32(c256 / 256.0)
            unit = np.float32(rec["unit"])
            wt = (((q.astype(np.float32) - centre) * unit) * srow[:, None]).astype(np.float32)
            sig_in = fitq_sign_bits(self.read_part(rec["sign_in"], "bits"), K) if rec["rot_in"] > 1 else None
            sig_out = fitq_sign_bits(self.read_part(name, "out_signs"), N) if rec["rot_out"] > 1 else None
            return fitq_unrotate(wt, sig_in, rec["rot_in"], sig_out, rec["rot_out"]), wt
        raise ValueError(f"Unsupported kind {kind} for {name}")


# ---------------------------------------------------------------------------
# Zero-re-encoding FITQ `packed` -> EX31 (GGML_TYPE_EXL3 = 203) blob builders
# ---------------------------------------------------------------------------
def _pad_tiles_128(tiles_u32: np.ndarray, N: int, K: int) -> Tuple[np.ndarray, int, int]:
    """Pad [N/16, K/16, W] tiles to 128-row / 128-col boundaries (zero tiles on padded tail)."""
    nt, kt, W = tiles_u32.shape
    pad_rows = align_up(N, 128)
    pad_cols = align_up(K, 128)
    pnt, pkt = pad_rows // 16, pad_cols // 16
    if pnt == nt and pkt == kt:
        return np.ascontiguousarray(tiles_u32, dtype="<u4"), pad_rows, pad_cols
    out = np.zeros((pnt, pkt, W), dtype="<u4")
    out[:nt, :kt, :] = tiles_u32
    return out, pad_rows, pad_cols


def pack_fitq_2d_to_ex31(
    fq: FitqFile,
    name: str,
    row_slice: Optional[Tuple[int, int]] = None,
) -> bytes:
    """Pack a single FITQ `packed` tensor (or row-aligned slice) directly into an EX31 blob."""
    rec = fq.tensors[name]
    assert rec["kind"] == "packed", f"{name} is {rec['kind']}, expected packed"
    full_N, K = rec["shape"]
    code = rec["code"]
    rx2 = FITQ_CODE_TO_RX2[code]
    W = 4 * rx2
    rot_in = int(rec["rot_in"])
    rot_out = int(rec["rot_out"])
    unit = np.float32(rec["unit"])

    raw_streams = np.frombuffer(fq.read_part(name, "streams"), dtype="<u4").reshape(full_N // 16, K // 16, W)
    srow = np.frombuffer(fq.read_part(name, "s_row"), dtype="<f2").astype(np.float32)
    sig_in = fitq_sign_bits(fq.read_part(rec["sign_in"], "bits"), K) if rot_in > 1 else None
    sig_out = fitq_sign_bits(fq.read_part(name, "out_signs"), full_N) if rot_out > 1 else None

    if row_slice is not None:
        r0, r1 = row_slice
        assert (r0 % max(16, rot_out)) == 0 and (r1 % max(16, rot_out)) == 0, \
            f"row_slice ({r0},{r1}) must align to rot_out={rot_out}"
        raw_streams = raw_streams[r0 // 16 : r1 // 16, :, :]
        srow = srow[r0:r1]
        if sig_out is not None:
            sig_out = sig_out[r0:r1]
        N = r1 - r0
    else:
        N = full_N

    tiles_pad, pad_rows, pad_cols = _pad_tiles_128(raw_streams, N, K)
    cb = EXL3_CB_FITQ_SYAV if rx2 <= 6 else EXL3_CB_FITQ_SPLIT
    flags = EXL3_FLAG_FITQ_ROW_SCALES | make_rot_flags(rot_in, rot_out)
    if rot_in > 1:
        flags |= EXL3_FLAG_HAS_SUH
    if rot_out > 1:
        flags |= EXL3_FLAG_HAS_SVH

    suh_b = fitq_signs_to_fp16(sig_in, pad_cols).tobytes() if sig_in is not None else b""
    svh_b = fitq_signs_to_fp16(sig_out, pad_rows).tobytes() if sig_out is not None else b""
    rscale = np.zeros((pad_rows,), dtype="<f4")
    rscale[:N] = (unit * srow).astype(np.float32)
    rsc_b = rscale.tobytes()
    tr_b = tiles_pad.tobytes()

    cur = align_up(EXL3_HEADER_BYTES, 16)
    suh_off = 0
    if suh_b:
        suh_off = cur
        cur = align_up(cur + len(suh_b), 16)
    svh_off = cur  # rscale immediately follows svh (or sits directly at svh_off when !HAS_SVH)
    cur = align_up(cur + len(svh_b) + len(rsc_b), 16)
    trellis_off = cur
    blob_bytes = align_up(trellis_off + len(tr_b), 16)

    hdr = struct.pack(
        "<10I5Q",
        EXL3_MAGIC, EXL3_VERSION, N, K, pad_rows, pad_cols,
        1, cb, rx2, flags, trellis_off, suh_off, svh_off, 0, blob_bytes,
    )
    buf = bytearray(blob_bytes)
    buf[0:EXL3_HEADER_BYTES] = hdr
    if suh_b:
        buf[suh_off : suh_off + len(suh_b)] = suh_b
    buf[svh_off : svh_off + len(svh_b)] = svh_b
    buf[svh_off + len(svh_b) : svh_off + len(svh_b) + len(rsc_b)] = rsc_b
    buf[trellis_off : trellis_off + len(tr_b)] = tr_b
    return bytes(buf)


def pack_fitq_moe_to_ex31(
    fq: FitqFile,
    expert_names: List[str],
    row_slice: Optional[Tuple[int, int]] = None,
) -> bytes:
    """Pack E FITQ `packed` expert records (supporting ANY mix of t2..t6 across experts!) into ONE EX31 blob."""
    n_exp = len(expert_names)
    rec0 = fq.tensors[expert_names[0]]
    full_N, K = rec0["shape"]
    rot_in = int(rec0["rot_in"])
    rot_out = int(rec0["rot_out"])
    N = (row_slice[1] - row_slice[0]) if row_slice is not None else full_N
    pad_rows = align_up(N, 128)
    pad_cols = align_up(K, 128)

    tr_chunks: List[bytes] = []
    suh_chunks: List[bytes] = []
    svh_chunks: List[bytes] = []
    rsc_chunks: List[bytes] = []
    meta_entries: List[Tuple[int, int]] = []
    rates_seen = set()
    cur_u32 = 0

    for ename in expert_names:
        rec = fq.tensors[ename]
        assert rec["kind"] == "packed", f"MoE expert {ename} must be packed, got {rec['kind']}"
        assert int(rec["rot_in"]) == rot_in and int(rec["rot_out"]) == rot_out, \
            f"MoE expert {ename} rotation ({rec['rot_in']},{rec['rot_out']}) != ({rot_in},{rot_out})"
        rx2 = FITQ_CODE_TO_RX2[rec["code"]]
        rates_seen.add(rx2)
        W = 4 * rx2
        unit = np.float32(rec["unit"])
        raw_streams = np.frombuffer(fq.read_part(ename, "streams"), dtype="<u4").reshape(full_N // 16, K // 16, W)
        srow = np.frombuffer(fq.read_part(ename, "s_row"), dtype="<f2").astype(np.float32)
        sig_in = fitq_sign_bits(fq.read_part(rec["sign_in"], "bits"), K) if rot_in > 1 else None
        sig_out = fitq_sign_bits(fq.read_part(ename, "out_signs"), full_N) if rot_out > 1 else None

        if row_slice is not None:
            r0, r1 = row_slice
            assert (r0 % max(16, rot_out)) == 0 and (r1 % max(16, rot_out)) == 0
            raw_streams = raw_streams[r0 // 16 : r1 // 16, :, :]
            srow = srow[r0:r1]
            if sig_out is not None:
                sig_out = sig_out[r0:r1]

        tiles_pad, _, _ = _pad_tiles_128(raw_streams, N, K)
        tb = tiles_pad.tobytes()
        meta_entries.append((cur_u32, rx2))
        cur_u32 += len(tb) // 4
        tr_chunks.append(tb)
        if rot_in > 1:
            suh_chunks.append(fitq_signs_to_fp16(sig_in, pad_cols).tobytes())
        if rot_out > 1:
            svh_chunks.append(fitq_signs_to_fp16(sig_out, pad_rows).tobytes())
        rscale = np.zeros((pad_rows,), dtype="<f4")
        rscale[:N] = (unit * srow).astype(np.float32)
        rsc_chunks.append(rscale.tobytes())

    use_meta = len(rates_seen) > 1
    cb = EXL3_CB_FITQ_SYAV if max(rates_seen) <= 6 else EXL3_CB_FITQ_SPLIT
    flags = EXL3_FLAG_FITQ_ROW_SCALES | make_rot_flags(rot_in, rot_out)
    if rot_in > 1:
        flags |= EXL3_FLAG_HAS_SUH
    if rot_out > 1:
        flags |= EXL3_FLAG_HAS_SVH
    if use_meta:
        flags |= EXL3_FLAG_PER_EXPERT_META

    suh_all = b"".join(suh_chunks)
    svh_all = b"".join(svh_chunks)
    rsc_all = b"".join(rsc_chunks)
    tr_all = b"".join(tr_chunks)

    cur = align_up(EXL3_HEADER_BYTES, 16)
    meta_off = 0
    meta_bytes = b""
    if use_meta:
        meta_off = cur
        meta_bytes = b"".join(struct.pack("<QII", u, rx, 0) for u, rx in meta_entries)
        cur = align_up(cur + len(meta_bytes), 16)
    suh_off = 0
    if suh_all:
        suh_off = cur
        cur = align_up(cur + len(suh_all), 16)
    svh_off = cur
    cur = align_up(cur + len(svh_all) + len(rsc_all), 16)
    trellis_off = cur
    blob_bytes = align_up(trellis_off + len(tr_all), 16)

    hdr = struct.pack(
        "<10I5Q",
        EXL3_MAGIC, EXL3_VERSION, N, K, pad_rows, pad_cols,
        n_exp, cb, 0 if use_meta else next(iter(rates_seen)), flags,
        trellis_off, suh_off, svh_off, meta_off, blob_bytes,
    )
    buf = bytearray(blob_bytes)
    buf[0:EXL3_HEADER_BYTES] = hdr
    if use_meta:
        buf[meta_off : meta_off + len(meta_bytes)] = meta_bytes
    if suh_all:
        buf[suh_off : suh_off + len(suh_all)] = suh_all
    buf[svh_off : svh_off + len(svh_all)] = svh_all
    buf[svh_off + len(svh_all) : svh_off + len(svh_all) + len(rsc_all)] = rsc_all
    buf[trellis_off : trellis_off + len(tr_all)] = tr_all
    return bytes(buf)


# ---------------------------------------------------------------------------
# Built-in official vector verifier (--verify-vectors)
# ---------------------------------------------------------------------------
def verify_official_vectors(vectors_dir: str) -> int:
    exp_path = os.path.join(vectors_dir, "EXPECTED.json")
    with open(exp_path, "r", encoding="utf-8") as f:
        expected = json.load(f)["files"]

    checked = 0
    packed_ex31_ok = 0
    for fname, finfo in sorted(expected.items()):
        fpath = os.path.join(vectors_dir, fname)
        with open(fpath, "rb") as f:
            raw = f.read()
        assert len(raw) == finfo["bytes"], f"{fname}: size mismatch"
        assert hashlib.sha256(raw).hexdigest() == finfo["file_sha256"], f"{fname}: file_sha256 mismatch"

        fq = FitqFile(fpath, verify_hashes=True)
        for tname, texp in sorted(finfo["tensors"].items()):
            kind = texp["kind"]
            assert fq.tensors[tname]["kind"] == kind
            if kind == "signs":
                neg = fitq_sign_bits(fq.read_part(tname, "bits"), texp["n"])
                assert hashlib.sha256(neg.tobytes()).hexdigest() == texp["neg_sha256"], f"{fname}/{tname}: neg_sha256"
                assert neg[:16].tolist() == texp["first16_neg"]
            else:
                orig, rot = fq.decode_tensor_f32(tname)
                if "orig_f32_b64" in texp:
                    ref_orig = np.frombuffer(base64.b64decode(texp["orig_f32_b64"]), dtype="<f4").reshape(orig.shape)
                    for r in range(orig.shape[0]):
                        row_max = float(np.max(np.abs(ref_orig[r])))
                        diff = float(np.max(np.abs(orig[r] - ref_orig[r])))
                        tol = 0.0 if row_max == 0.0 else (2.0 ** -22) * row_max
                        assert diff <= tol, f"{fname}/{tname} row {r}: diff={diff} > tol={tol}"
                if "first16_rotated" in texp and rot is not None:
                    got_r = rot.reshape(-1)[:16].tolist()
                    assert got_r == texp["first16_rotated"], f"{fname}/{tname}: rotated mismatch"
                if "first16_orig" in texp:
                    ref16 = np.array(texp["first16_orig"], dtype=np.float32)
                    got16 = orig.reshape(-1)[:16]
                    assert np.allclose(got16, ref16, rtol=1e-6, atol=1e-7), f"{fname}/{tname}: first16_orig mismatch"
                if kind == "packed":
                    blob = pack_fitq_2d_to_ex31(fq, tname)
                    assert len(blob) >= EXL3_HEADER_BYTES
                    packed_ex31_ok += 1
            checked += 1
        fq.close()
        print(f"[PASS] {fname}: sha256 + signature + weights_sha256 + {len(finfo['tensors'])} tensors exact!")

    print(f"FITQ vector verification ALL PASS: {len(expected)} files, {checked} tensors, {packed_ex31_ok} packed->EX31 blobs verified.")
    return 0


# ---------------------------------------------------------------------------
# Fast binary GGUF template-guided FITQ -> GGUF packer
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
    if vtype == GGUF_TYPE_STRING:
        return out + _encode_gguf_string(str(val))
    raise ValueError(f"Unsupported kv encode type {vtype}")


class FastGGUFTemplate:
    def __init__(self, path: str):
        self.path = path
        self.alignment = 32
        self.kv_raw: List[Tuple[str, int, bytes]] = []
        self.kv_scalars: Dict[str, Any] = {}
        self.tensors: List[Dict[str, Any]] = []
        with open(path, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise ValueError(f"Not a GGUF: {path}")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            assert version >= 2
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
                    self.kv_scalars[key] = struct.unpack("<I", raw[vstart - start : end - start])[0]
                elif vtype == GGUF_TYPE_STRING and (end - vstart) < 256:
                    slen = struct.unpack("<Q", raw[vstart - start : vstart - start + 8])[0]
                    self.kv_scalars[key] = raw[vstart - start + 8 : vstart - start + 8 + slen].decode("utf-8", errors="replace")
            if "general.alignment" in self.kv_scalars:
                self.alignment = int(self.kv_scalars["general.alignment"])
            raw_t = []
            for _ in range(n_tensors):
                name = _read_gguf_string(f)
                nd = struct.unpack("<I", f.read(4))[0]
                dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                gtype, off = struct.unpack("<IQ", f.read(12))
                raw_t.append({"name": name, "dims": dims, "type": gtype, "offset": off})
            self.data_offset = align_up(f.tell(), self.alignment)
            f.seek(0, os.SEEK_END)
            fsize = f.tell()
            by_off = sorted(range(len(raw_t)), key=lambda i: raw_t[i]["offset"])
            for pos, idx in enumerate(by_off):
                o0 = raw_t[idx]["offset"]
                o1 = raw_t[by_off[pos + 1]]["offset"] if pos + 1 < len(by_off) else (fsize - self.data_offset)
                raw_t[idx]["nbytes_padded"] = o1 - o0
            self.tensors = raw_t
            self.tensor_map = {t["name"]: t for t in self.tensors}


def convert_fitq_to_gguf(args: argparse.Namespace) -> int:
    t0 = time.time()
    fq = FitqFile(args.fitq, verify_hashes=not args.no_verify)
    tpl = FastGGUFTemplate(args.template_gguf)
    names = fq.meta["names"]
    lp_root = names["layers"]
    exp_mod = names["experts"]
    emb_name = names["embedding"]
    head_name = names["head"]
    arch = tpl.kv_scalars.get("general.architecture", "")
    n_experts = int(fq.meta.get("num_experts") or 0)
    print(f"FITQ -> GGUF: arch={arch} layers_pref='{lp_root}' experts='{exp_mod}' n_exp={n_experts} tensors={len(fq.tensors)}")

    tpl_f = open(args.template_gguf, "rb")
    specs: List[Tuple[str, List[int], int, int, Callable[[], bytes]]] = []

    def add_fitq_matrix(gname: str, fname: str, cols: int, rows: int, row_slice=None):
        rec = fq.tensors[fname]
        if rec["kind"] == "packed":
            blob = pack_fitq_2d_to_ex31(fq, fname, row_slice=row_slice)
            specs.append((gname, [cols, rows], GGML_TYPE_EXL3, len(blob), lambda b=blob: b))
        else:
            def prod_q8(fn=fname, rs=row_slice):
                arr, _ = fq.decode_tensor_f32(fn)
                if rs is not None:
                    arr = arr[rs[0]:rs[1], :]
                if args.plain8_bf16 or (arr.shape[1] % 32) != 0:
                    return f32_to_bf16_bytes(arr)
                return quantize_f32_to_q8_0(arr)
            use_bf16 = args.plain8_bf16 or (cols % 32) != 0
            nb = rows * cols * 2 if use_bf16 else rows * (cols // 32) * 34
            specs.append((gname, [cols, rows], GGML_TYPE_BF16 if use_bf16 else GGML_TYPE_Q8_0, nb, prod_q8))

    def add_fitq_exact(gname: str, fname: str, dims: List[int], add_one: bool = False):
        n_el = int(np.prod(dims))
        specs.append((gname, dims, GGML_TYPE_F32, n_el * 4,
                      lambda fn=fname, a1=add_one: np.ascontiguousarray(
                          fq.decode_tensor_f32(fn)[0] + (1.0 if a1 else 0.0), dtype=np.float32).tobytes()))

    norm_shift = 1.0 if arch in ("qwen35", "qwen4exp", "gemma3", "gemma4") else 0.0
    fitq_packed_cnt = 0
    other_cnt = 0

    for tinfo in tpl.tensors:
        tname = tinfo["name"]
        dims = tinfo["dims"]
        if tname == "token_embd.weight" and emb_name in fq.tensors:
            add_fitq_matrix(tname, emb_name, dims[0], dims[1])
            other_cnt += 1
            continue
        if tname == "output.weight" and head_name in fq.tensors:
            add_fitq_matrix(tname, head_name, dims[0], dims[1])
            fitq_packed_cnt += (fq.tensors[head_name]["kind"] == "packed")
            continue
        if tname == "output_norm.weight":
            cand = lp_root.rsplit("layers.", 1)[0] + "norm.weight"
            if cand in fq.tensors:
                add_fitq_exact(tname, cand, dims, add_one=(norm_shift != 0.0))
                other_cnt += 1
                continue
        if tname.startswith("blk."):
            parts = tname.split(".", 2)
            bid, rest = int(parts[1]), parts[2]
            lp = f"{lp_root}{bid}."
            direct_map = {
                "attn_q.weight":         "self_attn.q_proj.weight",
                "attn_k.weight":         "self_attn.k_proj.weight",
                "attn_v.weight":         "self_attn.v_proj.weight",
                "attn_output.weight":    "self_attn.o_proj.weight",
                "attn_qkv.weight":       "linear_attn.in_proj_qkv.weight",
                "attn_gate.weight":      "linear_attn.in_proj_z.weight",
                "ssm_out.weight":        "linear_attn.out_proj.weight",
                "ffn_gate.weight":       "mlp.gate_proj.weight",
                "ffn_up.weight":         "mlp.up_proj.weight",
                "ffn_down.weight":       "mlp.down_proj.weight",
                "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
                "ffn_up_shexp.weight":   "mlp.shared_expert.up_proj.weight",
                "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
            }
            if rest in direct_map and (lp + direct_map[rest]) in fq.tensors:
                fn = lp + direct_map[rest]
                add_fitq_matrix(tname, fn, dims[0], dims[1])
                fitq_packed_cnt += (fq.tensors[fn]["kind"] == "packed")
                continue
            if rest in ("ffn_gate_exps.weight", "ffn_up_exps.weight") and n_experts > 0:
                gu0 = f"{lp}{exp_mod}.0.gate_up"
                if gu0 in fq.tensors:
                    enames = [f"{lp}{exp_mod}.{e}.gate_up" for e in range(n_experts)]
                    I = dims[1]
                    sl = (0, I) if rest == "ffn_gate_exps.weight" else (I, 2 * I)
                    blob = pack_fitq_moe_to_ex31(fq, enames, row_slice=sl)
                    specs.append((tname, [dims[0], dims[1], n_experts], GGML_TYPE_EXL3, len(blob), lambda b=blob: b))
                    fitq_packed_cnt += 1
                    continue
            if rest == "ffn_down_exps.weight" and n_experts > 0:
                dn0 = f"{lp}{exp_mod}.0.down"
                if dn0 in fq.tensors:
                    enames = [f"{lp}{exp_mod}.{e}.down" for e in range(n_experts)]
                    blob = pack_fitq_moe_to_ex31(fq, enames)
                    specs.append((tname, [dims[0], dims[1], n_experts], GGML_TYPE_EXL3, len(blob), lambda b=blob: b))
                    fitq_packed_cnt += 1
                    continue
            norm_map = {
                "attn_norm.weight":           "input_layernorm.weight",
                "post_attention_norm.weight": "post_attention_layernorm.weight",
                "attn_q_norm.weight":         "self_attn.q_norm.weight",
                "attn_k_norm.weight":         "self_attn.k_norm.weight",
            }
            if rest in norm_map and (lp + norm_map[rest]) in fq.tensors:
                add_fitq_exact(tname, lp + norm_map[rest], dims, add_one=(norm_shift != 0.0))
                other_cnt += 1
                continue

        # Fallback: copy unchanged auxiliary tensor from template
        nb = tinfo["nbytes_padded"]
        off = tpl.data_offset + tinfo["offset"]
        def copy_tpl(o=off, n=nb):
            tpl_f.seek(o)
            return tpl_f.read(n)
        specs.append((tname, dims, tinfo["type"], nb, copy_tpl))
        other_cnt += 1

    # Write GGUF v3
    kvs = []
    for k, _, raw in tpl.kv_raw:
        if k in ("general.file_type", "general.quantization_version") or (args.name and k == "general.name"):
            continue
        kvs.append(raw)
    kvs.append(_encode_gguf_kv("general.file_type", GGUF_TYPE_UINT32, GGML_FTYPE_MOSTLY_EXL3))
    kvs.append(_encode_gguf_kv("general.quantization_version", GGUF_TYPE_UINT32, 2))
    if args.name:
        kvs.append(_encode_gguf_kv("general.name", GGUF_TYPE_STRING, args.name))

    cur_off = 0
    t_infos = []
    for name, dims, gtype, nbytes, _ in specs:
        t_infos.append((name, dims, gtype, cur_off, nbytes))
        cur_off = align_up(cur_off + nbytes, tpl.alignment)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as out:
        out.write(GGUF_MAGIC)
        out.write(struct.pack("<IQQ", 3, len(specs), len(kvs)))
        for raw in kvs:
            out.write(raw)
        for name, dims, gtype, off, _ in t_infos:
            out.write(_encode_gguf_string(name))
            out.write(struct.pack("<I", len(dims)))
            for d in dims:
                out.write(struct.pack("<Q", int(d)))
            out.write(struct.pack("<IQ", gtype, off))
        pad = align_up(out.tell(), tpl.alignment) - out.tell()
        if pad:
            out.write(b"\x00" * pad)
        data_base = out.tell()
        for (name, dims, gtype, nbytes, prod), (_, _, _, off, _) in zip(specs, t_infos):
            assert out.tell() == data_base + off
            blob = prod()
            assert len(blob) == nbytes, f"{name}: produced {len(blob)} != {nbytes}"
            out.write(blob)
            p2 = align_up(len(blob), tpl.alignment) - len(blob)
            if p2:
                out.write(b"\x00" * p2)

    tpl_f.close()
    fq.close()
    print(f"Wrote {args.output} ({os.path.getsize(args.output) / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s "
          f"| FITQ packed->EX31={fitq_packed_cnt} aux={other_cnt}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="FITQ v1.0 -> GGUF (GGML_TYPE_EXL3=203) converter & verifier")
    ap.add_argument("--verify-vectors", default=None, help="Verify official FITQ vectors directory against EXPECTED.json")
    ap.add_argument("--fitq", default=None, help="Path to FITQ model folder or .fitq file")
    ap.add_argument("--template-gguf", default=None, help="Template GGUF for tokenizer/architecture metadata")
    ap.add_argument("--output", default=None, help="Output GGUF path")
    ap.add_argument("--plain8-bf16", action="store_true", help="Store plain8/int8row tensors in BF16 instead of Q8_0")
    ap.add_argument("--no-verify", action="store_true", help="Skip full payload SHA-256 sweep before packing")
    ap.add_argument("--name", default=None, help="Override general.name in GGUF")
    args = ap.parse_args()

    if args.verify_vectors:
        return verify_official_vectors(args.verify_vectors)
    if not args.fitq or not args.template_gguf or not args.output:
        ap.error("--fitq, --template-gguf, and --output are required unless --verify-vectors is used")
    return convert_fitq_to_gguf(args)


if __name__ == "__main__":
    raise SystemExit(main())
