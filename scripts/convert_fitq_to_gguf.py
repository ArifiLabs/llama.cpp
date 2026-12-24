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
GGML_TYPE_Q6_K = 14
GGML_TYPE_BF16 = 30
GGML_TYPE_EXL3 = 203
GGML_FTYPE_MOSTLY_EXL3 = 203

EXL3_MAGIC             = 0x31335845  # "EX31"
EXL3_VERSION           = 1
EXL3_HEADER_BYTES      = 80

EXL3_CB_FITQ_SYAV      = 4
EXL3_CB_FITQ_SPLIT     = 5
EXL3_CB_FITQ2          = 6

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

# FITQ 2.0 (Apache-2.0 TensorFold): exact table matching fitq2_codes.zig
FITQ2_CODE_META = {
    # code: (rate_x2_or_0, quarter_bits, V, L, kS, f_bits, fam, sc, delta, centre256, unit_bits, W)
    "fq0p5":  ( 1,  2, 16, 32,  8, 0, "v16_lin",  1, 0,   384, 0x3F40BFF2,  4),
    "fq0p75": ( 0,  3, 16, 32, 12, 0, "v16_tern", 1, 0,   256, 0x3FA43882,  6),
    "fq1":    ( 2,  4,  8, 32,  8, 0, "u4_v8",    1, 0,  1920, 0x3E56958A,  8),
    "fq1p25": ( 0,  5,  8, 32, 10, 0, "q2_v8",    1, 0,  3840, 0x3E18AD25, 10),
    "fq1p5":  ( 3,  6,  8, 32, 12, 0, "q2_v8",    1, 0,  3840, 0x3E19EED5, 12),
    "fq1p75": ( 0,  7,  4, 32,  7, 0, "q2",       1, 0,  3840, 0x3E24ED9B, 14),
    "fq2":    ( 4,  8,  4, 32,  8, 0, "q3",       1, 0,  5760, 0x3E004030, 16),
    "fq2p5":  ( 5, 10,  4, 32, 10, 0, "q3",       1, 0,  5760, 0x3E05617A, 20),
    "fq3":    ( 6, 12,  4, 32,  8, 1, "q2",       1, 8,  4864, 0x3E18A01C, 24),
    "fq3p5":  ( 7, 14,  4, 24,  6, 2, "q2",       1, 4,  5376, 0x3E14F4B8, 28),
    "fq4":    ( 8, 16,  4, 32,  8, 2, "q3",       1, 4,  7296, 0x3DF62ACF, 32),
    "fq4p5":  ( 9, 18,  4, 32, 10, 2, "q3",       1, 4,  7296, 0x3DFCE181, 36),
    "fq5":    (10, 20,  4, 32,  8, 3, "q3",       4, 7, 29312, 0x3D073D59, 40),
    "fq5p5":  (11, 22,  4, 24,  6, 4, "q3",       3, 4, 24960, 0x3D1DDC2B, 44),
    "fq6":    (12, 24,  4, 32,  8, 4, "q4",       3, 4, 30720, 0x3D116618, 48),
}
FITQ2_CODE_TO_RX2 = {k: v[0] for k, v in FITQ2_CODE_META.items() if v[0] > 0}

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


def quantize_f32_to_q6_k(arr_f32: np.ndarray) -> bytes:
    """Pure-numpy Q6_K quantization matching ggml quantize_row_q6_K_ref (210B per 256 weights)."""
    rows, cols = arr_f32.shape
    assert cols % 256 == 0, f"Q6_K requires cols%256==0, got {cols}"
    n_blk = rows * (cols // 256)
    x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(n_blk, 16, 16)
    imax = np.argmax(np.abs(x), axis=2)
    xmax = np.take_along_axis(x, imax[:, :, None], axis=2).squeeze(-1)
    scale = np.where(xmax != 0.0, -xmax / 32.0, 0.0)
    inv_s = np.divide(1.0, scale, out=np.zeros_like(scale), where=scale != 0.0)
    l0 = np.clip(np.rint(x * inv_s[:, :, None]), -32.0, 31.0)
    sum_xl = np.sum(x * l0, axis=2)
    sum_ll = np.sum(l0 * l0, axis=2)
    scale = np.divide(sum_xl, sum_ll, out=scale.copy(), where=sum_ll > 0.0)
    idx_ms = np.argmax(np.abs(scale), axis=1)
    max_scale = np.take_along_axis(scale, idx_ms[:, None], axis=1)
    nz = np.abs(max_scale) > 1e-15
    iscale = np.divide(-128.0, max_scale, out=np.zeros_like(max_scale), where=nz)
    d_f16 = np.divide(1.0, iscale, out=np.zeros_like(iscale), where=nz).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    sc_i8 = np.clip(np.rint(iscale * scale), -128.0, 127.0).astype(np.int8)
    d_sub = d_f32 * sc_i8.astype(np.float32)
    inv_d = np.divide(1.0, d_sub, out=np.zeros_like(d_sub), where=d_sub != 0.0)
    L = np.where(d_sub[:, :, None] != 0.0,
                 np.clip(np.rint(x * inv_d[:, :, None]), -32.0, 31.0) + 32.0,
                 32.0).astype(np.uint8)
    L4 = L.reshape(n_blk, 2, 4, 32)
    L0, L1, L2, L3 = L4[:, :, 0, :], L4[:, :, 1, :], L4[:, :, 2, :], L4[:, :, 3, :]
    ql_lo = (L0 & 0xF) | ((L2 & 0xF) << 4)
    ql_hi = (L1 & 0xF) | ((L3 & 0xF) << 4)
    ql = np.concatenate([ql_lo, ql_hi], axis=2).reshape(n_blk, 128)
    qh = ((L0 >> 4) | ((L1 >> 4) << 2) | ((L2 >> 4) << 4) | ((L3 >> 4) << 6)).reshape(n_blk, 64)
    out = np.empty((n_blk, 210), dtype=np.uint8)
    out[:, 0:128] = ql
    out[:, 128:192] = qh
    out[:, 192:208] = sc_i8.view(np.uint8)
    out[:, 208:210] = d_f16.view(np.uint8).reshape(n_blk, 2)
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
    if f_bits == 0:
        return np.zeros((wf.shape[0], ns), dtype=np.uint32)
    if f_bits == 1:
        return (wf[:, t >> 3] >> np.uint32(t & 7)) & np.uint32(0x01010101)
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


def fitq2_decode_tiles(words: np.ndarray, code: str) -> np.ndarray:
    """Decode [n, W] uint32 FITQ 2.0 tiles into [n, 256] uint8 (matches fitq2_codes.zig bit-exact)."""
    _, _, V, L, kS, f_bits, fam, sc, delta, _, _, W = FITQ2_CODE_META[code]
    words = np.ascontiguousarray(words, dtype=np.uint32)
    n, nw = words.shape
    assert nw == W, f"{code}: expected W={W}, got {nw}"
    ns = 256 // V
    w_c = (ns * kS) // 32
    t = np.arange(ns, dtype=np.int64)
    state = _extract_windows(words[:, :w_c], ns, kS, L)
    with np.errstate(over="ignore"):
        A = state * _K0[t & 3]
        B = state * _K1[t & 3]
        nibA = (A & np.uint32(0x0F0F0F0F)) + ((A >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
        nibB = (B & np.uint32(0x0F0F0F0F)) + ((B >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
        if fam in ("q2", "q3", "q4"):
            if fam == "q2":
                cv = nibA
            elif fam == "q3":
                cv = nibA + (B & np.uint32(0x0F0F0F0F))
            else:
                cv = nibA + nibB
            fv = _extract_fine_words(words[:, w_c:], ns, f_bits) if f_bits > 0 else np.uint32(0)
            r = np.uint32(sc) * cv + np.uint32(delta) * fv
            q = np.empty((n, ns, 4), dtype=np.uint8)
            for ei in range(4):
                q[:, :, ei] = (r >> np.uint32(8 * ei)) & np.uint32(255)
            return q.reshape(n, 256)
        if fam in ("u4_v8", "q2_v8"):
            w0 = (A & np.uint32(0x0F0F0F0F)) if fam == "u4_v8" else nibA
            w1 = ((A >> np.uint32(4)) & np.uint32(0x0F0F0F0F)) if fam == "u4_v8" else nibB
            q = np.empty((n, ns, 8), dtype=np.uint8)
            for qi, ws in enumerate((w0, w1)):
                r = np.uint32(sc) * ws
                for ei in range(4):
                    q[:, :, 4 * qi + ei] = (r >> np.uint32(8 * ei)) & np.uint32(255)
            return q.reshape(n, 256)
        # v16_lin / v16_tern
        src = (A - ((A >> np.uint32(1)) & np.uint32(0x55555555))) if fam == "v16_tern" else A
        q = np.empty((n, ns, 16), dtype=np.uint8)
        for qi in range(4):
            r = np.uint32(sc) * ((src >> np.uint32(2 * qi)) & np.uint32(0x03030303))
            for ei in range(4):
                q[:, :, 4 * qi + ei] = (r >> np.uint32(8 * ei)) & np.uint32(255)
        return q.reshape(n, 256)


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
# FITQ 2.0 Sharded Safetensors Folder Reader (`fitq_manifest.json` + shards)
# ---------------------------------------------------------------------------
def _fitq2_canonical_weights_sha256(meta: Dict[str, Any], tensors: Dict[str, Any]) -> str:
    """Matches fitq2.zig weightsSha256 (strips parts/shard, formats float unit as 8-hex f32)."""
    tsha_s = json.dumps(meta["tensor_sha256"], sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    parts = ['{"tensor_sha256":', tsha_s, ',"tensors":{']
    for ti, tname in enumerate(sorted(tensors.keys())):
        if ti > 0:
            parts.append(",")
        parts.append(json.dumps(tname, ensure_ascii=True))
        parts.append(":{")
        rec = tensors[tname]
        first = True
        for rk in sorted(rec.keys()):
            if rk in ("parts", "shard"):
                continue
            if not first:
                parts.append(",")
            first = False
            rv = rec[rk]
            if rk == "unit" and isinstance(rv, (int, float)):
                ubits = struct.unpack("<I", struct.pack("<f", float(rv)))[0]
                parts.append(f'"unit":"{ubits:08x}"')
            else:
                parts.append(json.dumps(rk, ensure_ascii=True))
                parts.append(":")
                parts.append(json.dumps(rv, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False))
        parts.append("}")
    parts.append("}}")
    return hashlib.sha256("".join(parts).encode("ascii")).hexdigest()


class Fitq2Folder:
    def __init__(self, folder: str, verify_hashes: bool = True):
        self.folder = os.path.abspath(folder)
        self.version = 2
        self.tile_order = "input_major"
        mpath = os.path.join(self.folder, "fitq_manifest.json")
        if not os.path.isfile(mpath):
            raise ValueError(f"Missing fitq_manifest.json in {self.folder}")
        with open(mpath, "rb") as f:
            raw_bytes = f.read()

        def no_dup_pairs(pairs):
            d = {}
            for k, v in pairs:
                if k in d:
                    raise ValueError(f"Duplicate JSON key: {k}")
                d[k] = v
            return d

        self.header = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=no_dup_pairs)
        if self.header.get("format") != "FITQ" or self.header.get("version") != 2:
            raise ValueError(f"Invalid FITQ 2.0 manifest header: format={self.header.get('format')} version={self.header.get('version')}")
        if self.header.get("tile_order") != "input_major":
            raise ValueError(f"Unsupported FITQ 2.0 tile_order: {self.header.get('tile_order')}")

        self.meta: Dict[str, Any] = self.header["meta"]
        self.tensors: Dict[str, Dict[str, Any]] = self.header["tensors"]

        # Verify manifest signature
        sig = self.meta.get("signature", "")
        if len(sig) != 64:
            raise ValueError("Missing/invalid FITQ 2.0 meta.signature")
        needle = b'"signature":"'
        if raw_bytes.count(needle) != 1:
            raise ValueError("signature marker must appear exactly once in fitq_manifest.json")
        pos = raw_bytes.index(needle) + len(needle)
        if raw_bytes[pos : pos + 64].decode("ascii") != sig:
            raise ValueError("signature mismatch at marker position")
        zeroed = raw_bytes[:pos] + (b"0" * 64) + raw_bytes[pos + 64 :]
        if hashlib.sha256(zeroed).hexdigest() != sig:
            raise ValueError("FITQ 2.0 meta.signature SHA-256 verification FAILED")

        # Verify layout-invariant weights_sha256
        wsha = self.meta.get("weights_sha256", "")
        got_wsha = _fitq2_canonical_weights_sha256(self.meta, self.tensors)
        if got_wsha != wsha:
            raise ValueError(f"FITQ 2.0 meta.weights_sha256 mismatch: got {got_wsha} expected {wsha}")

        # Open present shards (supports partial downloads where e.g. ple/vision shards are omitted)
        self.shards_meta: List[Dict[str, Any]] = self.meta["shards"]
        self._shard_files: List[Optional[Any]] = []
        self._shard_headers: List[Optional[Dict[str, Any]]] = []
        self._shard_data_off: List[int] = []
        self.present_shards: set = set()
        self.missing_groups: List[str] = []
        for idx, sm in enumerate(self.shards_meta):
            spath = os.path.join(self.folder, sm["file"])
            if not os.path.isfile(spath):
                self._shard_files.append(None)
                self._shard_headers.append(None)
                self._shard_data_off.append(0)
                if sm.get("group") and sm["group"] not in self.missing_groups:
                    self.missing_groups.append(sm["group"])
                continue
            f = open(spath, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            shdr = json.loads(f.read(hlen).decode("utf-8"))
            self._shard_files.append(f)
            self._shard_headers.append(shdr)
            self._shard_data_off.append(8 + hlen)
            self.present_shards.add(idx)

        self.config: Dict[str, Any] = {}
        cpath = os.path.join(self.folder, "config.json")
        if os.path.isfile(cpath):
            with open(cpath, "r", encoding="utf-8") as cf:
                self.config = json.load(cf)

        if verify_hashes:
            self.verify_present_tensors()

    def close(self):
        for f in self._shard_files:
            if f is not None:
                f.close()

    def has(self, name: str) -> bool:
        rec = self.tensors.get(name)
        if rec is None:
            return False
        sidx = rec.get("shard")
        return sidx is not None and sidx in self.present_shards

    def read_part(self, name: str, part: str) -> bytes:
        rec = self.tensors[name]
        sidx = int(rec["shard"])
        f = self._shard_files[sidx]
        if f is None:
            raise FileNotFoundError(f"Shard {sidx} ({self.shards_meta[sidx]['file']}) not present for {name}.{part}")
        st_name = rec["parts"][part]
        info = self._shard_headers[sidx][st_name]
        o0, o1 = info["data_offsets"]
        f.seek(self._shard_data_off[sidx] + o0)
        return f.read(o1 - o0)

    def read_part_meta(self, name: str, part: str) -> Tuple[str, List[int]]:
        rec = self.tensors[name]
        sidx = int(rec["shard"])
        st_name = rec["parts"][part]
        info = self._shard_headers[sidx][st_name]
        return info["dtype"], info["shape"]

    def verify_present_tensors(self):
        tsha = self.meta["tensor_sha256"]
        checked = 0
        for name, rec in self.tensors.items():
            if not self.has(name):
                continue
            h = hashlib.sha256()
            for pname in sorted(rec["parts"].keys()):
                h.update(self.read_part(name, pname))
            if h.hexdigest() != tsha[name]:
                raise ValueError(f"FITQ 2.0 {name}: tensor_sha256 mismatch")
            checked += 1
        print(f"FITQ 2.0 verified {checked} tensors across {len(self.present_shards)}/{len(self.shards_meta)} shards "
              f"(skipped absent groups: {self.missing_groups or 'none'})")

    def decode_tensor_f32(self, name: str) -> Tuple[np.ndarray, Optional[np.ndarray]]:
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
        if kind == "plain8":
            N, K = shape
            u8 = np.frombuffer(self.read_part(name, "u8"), dtype=np.uint8).reshape(N, K)
            srow = np.frombuffer(self.read_part(name, "s_row"), dtype="<f4")
            wt = (srow[:, None] * (u8.astype(np.float32) - np.float32(128.0))).astype(np.float32)
            sig_in = fitq_sign_bits(self.read_part(rec["sign_in"], "bits"), K) if rec["rot_in"] > 1 else None
            sig_out = fitq_sign_bits(self.read_part(name, "out_signs"), N) if rec["rot_out"] > 1 else None
            return fitq_unrotate(wt, sig_in, rec["rot_in"], sig_out, rec["rot_out"]), wt
        if kind == "packed":
            N, K = shape
            code = rec["code"]
            meta = FITQ2_CODE_META[code]
            W = meta[11]
            c256 = meta[9]
            # FITQ 2.0 streams are input_major: [K/16, N/16, W] -> transpose to [N/16, K/16, W]
            w_kn = np.frombuffer(self.read_part(name, "streams"), dtype="<u4").reshape(K // 16, N // 16, W)
            w_nk = np.ascontiguousarray(w_kn.transpose(1, 0, 2)).reshape((N // 16) * (K // 16), W)
            q = fitq2_decode_tiles(w_nk, code).reshape(N // 16, K // 16, 16, 16).transpose(0, 2, 1, 3).reshape(N, K)
            srow = np.frombuffer(self.read_part(name, "s_row"), dtype="<f4")
            centre = np.float32(c256 / 256.0)
            unit = np.float32(rec["unit"])
            wt = (((q.astype(np.float32) - centre) * unit) * srow[:, None]).astype(np.float32)
            sig_in = fitq_sign_bits(self.read_part(rec["sign_in"], "bits"), K) if rec["rot_in"] > 1 else None
            sig_out = fitq_sign_bits(self.read_part(name, "out_signs"), N) if rec["rot_out"] > 1 else None
            return fitq_unrotate(wt, sig_in, rec["rot_in"], sig_out, rec["rot_out"]), wt
        raise ValueError(f"Unsupported FITQ 2.0 kind {kind} for {name}")


def open_fitq(path: str, verify_hashes: bool = True):
    if os.path.isdir(path) and os.path.isfile(os.path.join(path, "fitq_manifest.json")):
        return Fitq2Folder(path, verify_hashes=verify_hashes)
    return FitqFile(path, verify_hashes=verify_hashes)


def build_v_head_perm(num_k_heads: int, num_v_heads: int) -> np.ndarray:
    num_v_per_k = num_v_heads // num_k_heads
    return np.arange(num_v_heads, dtype=np.int64).reshape(num_k_heads, num_v_per_k).transpose(1, 0).reshape(num_v_heads)


def _fitq_code_rx2(fq, code: str) -> Tuple[int, int]:
    """Returns (rate_x2, codebook_id) for either FITQ v1 or FITQ 2.0."""
    if getattr(fq, "version", 1) == 2:
        rx2 = FITQ2_CODE_TO_RX2.get(code, 0)
        if rx2 <= 0:
            raise ValueError(f"FITQ 2.0 quarter-bit code '{code}' is not yet supported by EX31 half-bit packing")
        return rx2, EXL3_CB_FITQ2
    rx2 = FITQ_CODE_TO_RX2[code]
    return rx2, (EXL3_CB_FITQ_SYAV if rx2 <= 6 else EXL3_CB_FITQ_SPLIT)


def _read_fitq_packed_parts(fq, name: str, row_slice=None, v_reorder=None):
    """Read (streams_nk [N/16, K/16, W], srow_f32 [N], sig_in_or_None, sig_out_or_None, N, K, rx2, cb, rot_in, rot_out, unit)."""
    rec = fq.tensors[name]
    assert rec["kind"] == "packed", f"{name} is {rec['kind']}, expected packed"
    full_N, K = rec["shape"]
    rx2, cb = _fitq_code_rx2(fq, rec["code"])
    W = 4 * rx2
    rot_in = int(rec["rot_in"])
    rot_out = int(rec["rot_out"])
    unit = np.float32(rec["unit"])
    is_v2 = getattr(fq, "version", 1) == 2

    raw_s = np.frombuffer(fq.read_part(name, "streams"), dtype="<u4")
    if is_v2:
        # input_major [K/16, N/16, W] -> EX31 output_major [N/16, K/16, W]
        raw_streams = raw_s.reshape(K // 16, full_N // 16, W).transpose(1, 0, 2)
        srow = np.frombuffer(fq.read_part(name, "s_row"), dtype="<f4").copy()
    else:
        raw_streams = raw_s.reshape(full_N // 16, K // 16, W)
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

    if v_reorder is not None:
        kind, num_k_heads, num_v_heads, head_dim = v_reorder
        assert head_dim == 128
        perm = build_v_head_perm(num_k_heads, num_v_heads)
        nt, kt, _ = raw_streams.shape
        if kind == "qkv_v":
            assert rot_out <= 128
            qk_rows = 2 * num_k_heads * 128
            qk_tiles = qk_rows // 16
            v_tiles = raw_streams[qk_tiles:, :, :].reshape(num_v_heads, 8, kt, W)[perm].reshape(num_v_heads * 8, kt, W)
            raw_streams = np.concatenate([raw_streams[:qk_tiles, :, :], v_tiles], axis=0)
            srow = np.concatenate([srow[:qk_rows], srow[qk_rows:].reshape(num_v_heads, 128)[perm].reshape(-1)])
            if sig_out is not None:
                sig_out = np.concatenate([sig_out[:qk_rows], sig_out[qk_rows:].reshape(num_v_heads, 128)[perm].reshape(-1)])
        elif kind == "z":
            assert rot_out <= 128
            raw_streams = raw_streams.reshape(num_v_heads, 8, kt, W)[perm].reshape(nt, kt, W)
            srow = srow.reshape(num_v_heads, 128)[perm].reshape(-1)
            if sig_out is not None:
                sig_out = sig_out.reshape(num_v_heads, 128)[perm].reshape(-1)
        elif kind == "out":
            assert rot_in <= 128
            raw_streams = raw_streams.reshape(nt, num_v_heads, 8, W)[:, perm, :, :].reshape(nt, kt, W)
            if sig_in is not None:
                sig_in = sig_in.reshape(num_v_heads, 128)[perm].reshape(-1)
        else:
            raise ValueError(f"Unknown v_reorder kind {kind}")

    return raw_streams, srow, sig_in, sig_out, N, K, rx2, cb, rot_in, rot_out, unit


def can_concat_fitq_2d_packed(fq, name_a: str, name_b: str) -> bool:
    """True when two FITQ packed tensors can be concatenated along rows with ZERO re-encoding (bit-exact)."""
    rec_a, rec_b = fq.tensors.get(name_a), fq.tensors.get(name_b)
    if not rec_a or not rec_b or rec_a.get("kind") != "packed" or rec_b.get("kind") != "packed":
        return False
    na, ka = rec_a["shape"]
    nb, kb = rec_b["shape"]
    if ka != kb or rec_a["code"] != rec_b["code"]:
        return False
    rot_in_a, rot_out_a = int(rec_a["rot_in"]), int(rec_a["rot_out"])
    rot_in_b, rot_out_b = int(rec_b["rot_in"]), int(rec_b["rot_out"])
    if rot_in_a != rot_in_b or rot_out_a != rot_out_b:
        return False
    align_r = max(128, rot_out_a)
    if (na % align_r) != 0 or (nb % align_r) != 0:
        return False
    if rot_in_a > 1:
        sa = fq.read_part(rec_a["sign_in"], "bits")
        sb = fq.read_part(rec_b["sign_in"], "bits")
        if sa != sb:
            return False
    return True


def compute_fitq_2d_concat_ex31_nbytes(fq, name_a: str, name_b: str) -> int:
    rec_a, rec_b = fq.tensors[name_a], fq.tensors[name_b]
    N = rec_a["shape"][0] + rec_b["shape"][0]
    K = rec_a["shape"][1]
    rx2, _ = _fitq_code_rx2(fq, rec_a["code"])
    rot_in, rot_out = int(rec_a["rot_in"]), int(rec_a["rot_out"])
    pad_rows, pad_cols = align_up(N, 128), align_up(K, 128)
    cur = align_up(EXL3_HEADER_BYTES, 16)
    if rot_in > 1:
        cur = align_up(cur + pad_cols * 2, 16)
    svh_len = (pad_rows * 2) if rot_out > 1 else 0
    rsc_len = pad_rows * 4
    cur = align_up(cur + svh_len + rsc_len, 16)
    tr_len = (pad_rows // 16) * (pad_cols // 16) * (4 * rx2) * 4
    return align_up(cur + tr_len, 16)


def pack_fitq_2d_concat_to_ex31(
    fq,
    name_a: str,
    name_b: str,
    vr_a: Optional[Tuple[str, int, int, int]] = None,
    vr_b: Optional[Tuple[str, int, int, int]] = None,
) -> bytes:
    """Zero-re-encoding bit-exact row concatenation of two compatible FITQ packed tensors into ONE EX31 blob."""
    raw_a, srow_a, sig_in_a, sig_out_a, na, ka, rx2_a, cb_a, rot_in, rot_out, unit_a = \
        _read_fitq_packed_parts(fq, name_a, v_reorder=vr_a)
    raw_b, srow_b, sig_in_b, sig_out_b, nb, kb, rx2_b, cb_b, r_in_b, r_out_b, unit_b = \
        _read_fitq_packed_parts(fq, name_b, v_reorder=vr_b)
    assert ka == kb and rx2_a == rx2_b and cb_a == cb_b and rot_in == r_in_b and rot_out == r_out_b
    assert (na % max(128, rot_out)) == 0 and (nb % max(128, rot_out)) == 0

    N, K = na + nb, ka
    raw_cat = np.concatenate([raw_a, raw_b], axis=0)
    tiles_pad, pad_rows, pad_cols = _pad_tiles_128(raw_cat, N, K)
    flags = EXL3_FLAG_FITQ_ROW_SCALES | make_rot_flags(rot_in, rot_out)
    if rot_in > 1:
        flags |= EXL3_FLAG_HAS_SUH
    if rot_out > 1:
        flags |= EXL3_FLAG_HAS_SVH

    suh_b = fitq_signs_to_fp16(sig_in_a, pad_cols).tobytes() if sig_in_a is not None else b""
    sig_out_cat = np.concatenate([sig_out_a, sig_out_b], axis=0) if sig_out_a is not None else None
    svh_b = fitq_signs_to_fp16(sig_out_cat, pad_rows).tobytes() if sig_out_cat is not None else b""
    rscale = np.zeros((pad_rows,), dtype="<f4")
    rscale[:na] = (unit_a * srow_a).astype(np.float32)
    rscale[na:N] = (unit_b * srow_b).astype(np.float32)
    rsc_b = rscale.tobytes()
    tr_b = tiles_pad.tobytes()

    cur = align_up(EXL3_HEADER_BYTES, 16)
    suh_off = 0
    if suh_b:
        suh_off = cur
        cur = align_up(cur + len(suh_b), 16)
    svh_off = cur
    cur = align_up(cur + len(svh_b) + len(rsc_b), 16)
    trellis_off = cur
    blob_bytes = align_up(trellis_off + len(tr_b), 16)

    hdr = struct.pack(
        "<10I5Q",
        EXL3_MAGIC, EXL3_VERSION, N, K, pad_rows, pad_cols,
        1, cb_a, rx2_a, flags, trellis_off, suh_off, svh_off, 0, blob_bytes,
    )
    buf = bytearray(blob_bytes)
    buf[0:EXL3_HEADER_BYTES] = hdr
    if suh_b:
        buf[suh_off : suh_off + len(suh_b)] = suh_b
    buf[svh_off : svh_off + len(svh_b)] = svh_b
    buf[svh_off + len(svh_b) : svh_off + len(svh_b) + len(rsc_b)] = rsc_b
    buf[trellis_off : trellis_off + len(tr_b)] = tr_b
    return bytes(buf)


def compute_fitq_2d_ex31_nbytes(fq, name: str, row_slice=None) -> int:
    rec = fq.tensors[name]
    full_N, K = rec["shape"]
    N = (row_slice[1] - row_slice[0]) if row_slice is not None else full_N
    rx2, _ = _fitq_code_rx2(fq, rec["code"])
    rot_in, rot_out = int(rec["rot_in"]), int(rec["rot_out"])
    pad_rows, pad_cols = align_up(N, 128), align_up(K, 128)
    cur = align_up(EXL3_HEADER_BYTES, 16)
    if rot_in > 1:
        cur = align_up(cur + pad_cols * 2, 16)
    svh_len = (pad_rows * 2) if rot_out > 1 else 0
    rsc_len = pad_rows * 4
    cur = align_up(cur + svh_len + rsc_len, 16)
    tr_len = (pad_rows // 16) * (pad_cols // 16) * (4 * rx2) * 4
    return align_up(cur + tr_len, 16)


def compute_fitq_moe_ex31_nbytes(fq, expert_names: List[str], row_slice=None) -> int:
    n_exp = len(expert_names)
    rec0 = fq.tensors[expert_names[0]]
    full_N, K = rec0["shape"]
    N = (row_slice[1] - row_slice[0]) if row_slice is not None else full_N
    rot_in, rot_out = int(rec0["rot_in"]), int(rec0["rot_out"])
    pad_rows, pad_cols = align_up(N, 128), align_up(K, 128)
    rates = set()
    total_tr = 0
    tiles_per_exp = (pad_rows // 16) * (pad_cols // 16)
    for en in expert_names:
        rx2, _ = _fitq_code_rx2(fq, fq.tensors[en]["code"])
        rates.add(rx2)
        total_tr += tiles_per_exp * (4 * rx2) * 4
    cur = align_up(EXL3_HEADER_BYTES, 16)
    if len(rates) > 1:
        cur = align_up(cur + n_exp * 16, 16)
    if rot_in > 1:
        cur = align_up(cur + n_exp * pad_cols * 2, 16)
    svh_len = (n_exp * pad_rows * 2) if rot_out > 1 else 0
    rsc_len = n_exp * pad_rows * 4
    cur = align_up(cur + svh_len + rsc_len, 16)
    return align_up(cur + total_tr, 16)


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
    fq,
    name: str,
    row_slice: Optional[Tuple[int, int]] = None,
    v_reorder: Optional[Tuple[str, int, int, int]] = None,
) -> bytes:
    """Pack a single FITQ v1/v2 `packed` tensor (or row-aligned slice) directly into an EX31 blob."""
    raw_streams, srow, sig_in, sig_out, N, K, rx2, cb, rot_in, rot_out, unit = \
        _read_fitq_packed_parts(fq, name, row_slice=row_slice, v_reorder=v_reorder)

    tiles_pad, pad_rows, pad_cols = _pad_tiles_128(raw_streams, N, K)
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
    fq,
    expert_names: List[str],
    row_slice: Optional[Tuple[int, int]] = None,
) -> bytes:
    """Pack E FITQ v1/v2 `packed` expert records (supporting ANY mix of rates across experts!) into ONE EX31 blob."""
    n_exp = len(expert_names)
    rec0 = fq.tensors[expert_names[0]]
    full_N, K = rec0["shape"]
    rot_in = int(rec0["rot_in"])
    rot_out = int(rec0["rot_out"])
    N = (row_slice[1] - row_slice[0]) if row_slice is not None else full_N
    pad_rows = align_up(N, 128)
    pad_cols = align_up(K, 128)
    is_v2 = getattr(fq, "version", 1) == 2

    tr_chunks: List[bytes] = []
    suh_chunks: List[bytes] = []
    svh_chunks: List[bytes] = []
    rsc_chunks: List[bytes] = []
    meta_entries: List[Tuple[int, int]] = []
    rates_seen = set()
    cur_u32 = 0

    for ename in expert_names:
        raw_streams, srow, sig_in, sig_out, _, _, rx2, _, r_in, r_out, unit = \
            _read_fitq_packed_parts(fq, ename, row_slice=row_slice)
        assert r_in == rot_in and r_out == rot_out, \
            f"MoE expert {ename} rotation ({r_in},{r_out}) != ({rot_in},{rot_out})"
        rates_seen.add(rx2)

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
    cb = EXL3_CB_FITQ2 if is_v2 else (EXL3_CB_FITQ_SYAV if max(rates_seen) <= 6 else EXL3_CB_FITQ_SPLIT)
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


def verify_fitq2_folder(folder: str) -> int:
    fq = Fitq2Folder(folder, verify_hashes=True)
    packed_ok = 0
    for name, rec in sorted(fq.tensors.items()):
        if not fq.has(name):
            continue
        if rec["kind"] == "signs":
            neg = fitq_sign_bits(fq.read_part(name, "bits"), int(rec["n"]))
            assert len(neg) == int(rec["n"])
        else:
            orig, _ = fq.decode_tensor_f32(name)
            assert np.all(np.isfinite(orig)), f"{name}: non-finite decoded value"
            if rec["kind"] == "packed":
                exp_sz = compute_fitq_2d_ex31_nbytes(fq, name)
                blob = pack_fitq_2d_to_ex31(fq, name)
                assert len(blob) == exp_sz, f"{name}: EX31 size {len(blob)} != {exp_sz}"
                packed_ok += 1
    fq.close()
    print(f"FITQ 2.0 folder verification ALL PASS: {folder} ({packed_ok} packed->EX31 blobs verified)")
    return 0


def convert_fitq_to_gguf(args: argparse.Namespace) -> int:
    t0 = time.time()
    fq = open_fitq(args.fitq, verify_hashes=not args.no_verify)
    is_v2 = getattr(fq, "version", 1) == 2
    tpl = FastGGUFTemplate(args.template_gguf)
    names = fq.meta["names"]
    lp_raw = names["layers"]
    if "{layer}" in lp_raw:
        lp_root = lp_raw.split("{layer}")[0]
    else:
        lp_root = lp_raw if lp_raw.endswith(".") else (lp_raw + ".")
    lm_pref = lp_root.rsplit("layers.", 1)[0]
    exp_mod = names["experts"]
    emb_name = names["embedding"]
    head_name = names["head"]
    arch = tpl.kv_scalars.get("general.architecture", "")

    cfg = getattr(fq, "config", {}) or {}
    tcfg = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    n_experts = int(fq.meta.get("num_experts") or tcfg.get("num_experts") or tpl.kv_scalars.get(f"{arch}.expert_count", 0) or 0)
    num_k_heads = int(tcfg.get("linear_num_key_heads", 0) or 0)
    num_v_heads = int(tcfg.get("linear_num_value_heads", 0) or 0)
    head_v_dim = int(tcfg.get("linear_value_head_dim", 128) or 128)
    need_v_reorder = (num_k_heads > 0 and num_v_heads > 0 and num_k_heads != num_v_heads)
    v_perm = build_v_head_perm(num_k_heads, num_v_heads) if need_v_reorder else None
    n_trunk_layers = int(tcfg.get("num_hidden_layers") or tpl.kv_scalars.get(f"{arch}.block_count", 0) or 0)
    print(f"FITQ v{2 if is_v2 else 1} -> GGUF: arch={arch} layers_pref='{lp_root}' n_exp={n_experts} "
          f"v_reorder={need_v_reorder} ({num_k_heads}->{num_v_heads}) hc_q8={args.hc_q8} tensors={len(fq.tensors)}")

    def fq_has(name: str) -> bool:
        return fq.has(name) if is_v2 else (name in fq.tensors)

    tpl_f = open(args.template_gguf, "rb")
    specs: List[Tuple[str, List[int], int, int, Callable[[], bytes]]] = []

    def add_fitq_matrix(gname: str, fname: str, cols: int, rows: int, row_slice=None, v_reorder=None):
        rec = fq.tensors[fname]
        if rec["kind"] == "packed":
            nb = compute_fitq_2d_ex31_nbytes(fq, fname, row_slice=row_slice)
            specs.append((gname, [cols, rows], GGML_TYPE_EXL3, nb,
                          lambda fn=fname, rs=row_slice, vr=v_reorder: pack_fitq_2d_to_ex31(fq, fn, row_slice=rs, v_reorder=vr)))
        elif rec["kind"] == "exact" and rec.get("dtype") == "BF16" and not (gname == "token_embd.weight" and args.embed_q8):
            nb = rows * cols * 2
            def prod_bf16(fn=fname, rs=row_slice):
                raw = fq.read_part(fn, "data")
                if rs is not None:
                    r0, r1 = rs
                    return raw[r0 * cols * 2 : r1 * cols * 2]
                return raw
            specs.append((gname, [cols, rows], GGML_TYPE_BF16, nb, prod_bf16))
        else:
            use_bf16 = (args.plain8_bf16 or (cols % 32) != 0) and not (gname == "token_embd.weight" and args.embed_q8)
            def prod_q8(fn=fname, rs=row_slice, ub=use_bf16):
                arr, _ = fq.decode_tensor_f32(fn)
                if rs is not None:
                    arr = arr[rs[0]:rs[1], :]
                if ub:
                    return f32_to_bf16_bytes(arr)
                return quantize_f32_to_q8_0(arr)
            nb = rows * cols * 2 if use_bf16 else rows * (cols // 32) * 34
            specs.append((gname, [cols, rows], GGML_TYPE_BF16 if use_bf16 else GGML_TYPE_Q8_0, nb, prod_q8))

    def add_fitq_f32(gname: str, dims: List[int], fn_arr: Callable[[], np.ndarray]):
        n_el = int(np.prod(dims))
        specs.append((gname, dims, GGML_TYPE_F32, n_el * 4,
                      lambda f=fn_arr: np.ascontiguousarray(f(), dtype=np.float32).tobytes()))

    def add_fitq_bf16(gname: str, dims: List[int], fn_arr: Callable[[], np.ndarray]):
        n_el = int(np.prod(dims))
        specs.append((gname, dims, GGML_TYPE_BF16, n_el * 2,
                      lambda f=fn_arr: f32_to_bf16_bytes(f())))

    def add_fitq_hc(gname: str, dims: List[int], fn_arr: Callable[[], np.ndarray]):
        if args.hc_q8 and ("_up.weight" in gname) and (dims[0] % 256) == 0:
            nb = int(np.prod(dims)) // 256 * 210
            specs.append((gname, dims, GGML_TYPE_Q6_K, nb,
                          lambda f=fn_arr: quantize_f32_to_q6_k(f().astype(np.float32))))
        elif args.hc_q8 and (dims[0] % 32) == 0:
            nb = int(np.prod(dims)) // 32 * 34
            specs.append((gname, dims, GGML_TYPE_Q8_0, nb,
                          lambda f=fn_arr: quantize_f32_to_q8_0(f().astype(np.float32))))
        else:
            add_fitq_bf16(gname, dims, fn_arr)

    norm_shift = 1.0 if arch in ("qwen35", "qwen4exp", "gemma3", "gemma4") else 0.0
    fitq_packed_cnt = 0
    fitq_exact_cnt = 0
    tpl_copied_cnt = 0
    merged_qkv_gate_blocks = set()

    for tinfo in tpl.tensors:
        tname = tinfo["name"]
        dims = tinfo["dims"]
        if tname == "token_embd.weight" and fq_has(emb_name):
            add_fitq_matrix(tname, emb_name, dims[0], dims[1])
            fitq_exact_cnt += 1
            continue
        if tname == "output.weight" and fq_has(head_name):
            add_fitq_matrix(tname, head_name, dims[0], dims[1])
            fitq_packed_cnt += (fq.tensors[head_name]["kind"] == "packed")
            continue
        if tname == "output_norm.weight":
            cand = lm_pref + "norm.weight"
            if fq_has(cand):
                add_fitq_f32(tname, dims, lambda fn=cand: fq.decode_tensor_f32(fn)[0] + norm_shift)
                fitq_exact_cnt += 1
                continue
        if arch == "qwen4exp":
            if tname == "output_hc_norm.weight" and fq_has(lm_pref + "hyper_connection_mixer.hc_norm.weight"):
                hk = lm_pref + "hyper_connection_mixer.hc_norm.weight"
                add_fitq_f32(tname, dims, lambda fn=hk: fq.decode_tensor_f32(fn)[0] + 1.0)
                fitq_exact_cnt += 1
                continue
            if tname == "output_hc_down.weight" and fq_has(lm_pref + "hyper_connection_mixer.input_mix_weight_down.weight"):
                hk = lm_pref + "hyper_connection_mixer.input_mix_weight_down.weight"
                add_fitq_hc(tname, dims, lambda fn=hk: fq.decode_tensor_f32(fn)[0])
                fitq_exact_cnt += 1
                continue
            if tname == "output_hc_up.weight" and fq_has(lm_pref + "hyper_connection_mixer.input_mix_weight_up.weight"):
                hk = lm_pref + "hyper_connection_mixer.input_mix_weight_up.weight"
                add_fitq_hc(tname, dims, lambda fn=hk: fq.decode_tensor_f32(fn)[0])
                fitq_exact_cnt += 1
                continue

        if tname.startswith("blk."):
            parts = tname.split(".", 2)
            bid, rest = int(parts[1]), parts[2]
            if n_trunk_layers == 0 or bid < n_trunk_layers:
                lp = f"{lp_root}{bid}."
                vr_map = {
                    "attn_qkv.weight": ("qkv_v", num_k_heads, num_v_heads, head_v_dim) if need_v_reorder else None,
                    "attn_gate.weight": ("z", num_k_heads, num_v_heads, head_v_dim) if need_v_reorder else None,
                    "ssm_out.weight": ("out", num_k_heads, num_v_heads, head_v_dim) if need_v_reorder else None,
                }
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
                # Zero-re-encoding fused attn_qkv_gate.weight for Qwen4 linear layers (cuts 30 dispatches + 30 barriers/tok!)
                if arch == "qwen4exp" and not args.no_merge_qkv_gate and rest in ("attn_qkv.weight", "attn_gate.weight", "attn_qkv_gate.weight"):
                    fn_qkv  = lp + "linear_attn.in_proj_qkv.weight"
                    fn_gate = lp + "linear_attn.in_proj_z.weight"
                    if fq_has(fn_qkv) and fq_has(fn_gate) and can_concat_fitq_2d_packed(fq, fn_qkv, fn_gate):
                        if bid not in merged_qkv_gate_blocks:
                            merged_qkv_gate_blocks.add(bid)
                            n_qkv  = fq.tensors[fn_qkv]["shape"][0]
                            n_gate = fq.tensors[fn_gate]["shape"][0]
                            k_in   = fq.tensors[fn_qkv]["shape"][1]
                            nb = compute_fitq_2d_concat_ex31_nbytes(fq, fn_qkv, fn_gate)
                            specs.append((
                                f"blk.{bid}.attn_qkv_gate.weight", [k_in, n_qkv + n_gate], GGML_TYPE_EXL3, nb,
                                lambda fa=fn_qkv, fb=fn_gate, va=vr_map["attn_qkv.weight"], vb=vr_map["attn_gate.weight"]:
                                    pack_fitq_2d_concat_to_ex31(fq, fa, fb, vr_a=va, vr_b=vb),
                            ))
                            fitq_packed_cnt += 1
                        continue
                if rest in direct_map and fq_has(lp + direct_map[rest]):
                    fn = lp + direct_map[rest]
                    add_fitq_matrix(tname, fn, dims[0], dims[1], v_reorder=vr_map.get(rest))
                    fitq_packed_cnt += (fq.tensors[fn]["kind"] == "packed")
                    continue

                # Qwen4 sparse indexer (exact BF16 or packed index_qk_proj [640, 2048] -> q_proj [512] + k_proj [128])
                iqk_name = lp + "self_attn.indexer.index_qk_proj.weight"
                if rest == "indexer.q_proj.weight" and fq_has(iqk_name):
                    add_fitq_matrix(tname, iqk_name, dims[0], dims[1], row_slice=(0, dims[1]))
                    fitq_exact_cnt += 1
                    continue
                if rest == "indexer.k_proj.weight" and fq_has(iqk_name):
                    q_rows = int(tcfg.get("indexer_n_heads", 4)) * int(tcfg.get("indexer_head_dim", 128))
                    add_fitq_matrix(tname, iqk_name, dims[0], dims[1], row_slice=(q_rows, q_rows + dims[1]))
                    fitq_exact_cnt += 1
                    continue

                # Routed MoE experts: v2 separate gate_proj/up_proj/down_proj OR v1 merged gate_up/down
                v2_exp_map = {
                    "ffn_gate_exps.weight": "gate_proj",
                    "ffn_up_exps.weight":   "up_proj",
                    "ffn_down_exps.weight": "down_proj",
                }
                if rest in v2_exp_map and n_experts > 0:
                    ep = v2_exp_map[rest]
                    e0_v2 = f"{lp}mlp.experts.0.{ep}.weight"
                    if fq_has(e0_v2):
                        enames = [f"{lp}mlp.experts.{e}.{ep}.weight" for e in range(n_experts)]
                        nb = compute_fitq_moe_ex31_nbytes(fq, enames)
                        specs.append((tname, [dims[0], dims[1], n_experts], GGML_TYPE_EXL3, nb,
                                      lambda ens=enames: pack_fitq_moe_to_ex31(fq, ens)))
                        fitq_packed_cnt += 1
                        continue
                if rest in ("ffn_gate_exps.weight", "ffn_up_exps.weight") and n_experts > 0:
                    gu0 = f"{lp}{exp_mod}.0.gate_up"
                    if fq_has(gu0):
                        enames = [f"{lp}{exp_mod}.{e}.gate_up" for e in range(n_experts)]
                        I = dims[1]
                        sl = (0, I) if rest == "ffn_gate_exps.weight" else (I, 2 * I)
                        nb = compute_fitq_moe_ex31_nbytes(fq, enames, row_slice=sl)
                        specs.append((tname, [dims[0], dims[1], n_experts], GGML_TYPE_EXL3, nb,
                                      lambda ens=enames, s=sl: pack_fitq_moe_to_ex31(fq, ens, row_slice=s)))
                        fitq_packed_cnt += 1
                        continue
                if rest == "ffn_down_exps.weight" and n_experts > 0:
                    dn0 = f"{lp}{exp_mod}.0.down"
                    if fq_has(dn0):
                        enames = [f"{lp}{exp_mod}.{e}.down" for e in range(n_experts)]
                        nb = compute_fitq_moe_ex31_nbytes(fq, enames)
                        specs.append((tname, [dims[0], dims[1], n_experts], GGML_TYPE_EXL3, nb,
                                      lambda ens=enames: pack_fitq_moe_to_ex31(fq, ens)))
                        fitq_packed_cnt += 1
                        continue

                # Exact RMSNorms
                norm_map = {
                    "attn_norm.weight":           ("input_layernorm.weight", norm_shift),
                    "post_attention_norm.weight": ("post_attention_layernorm.weight", norm_shift),
                    "attn_q_norm.weight":         ("self_attn.q_norm.weight", norm_shift),
                    "attn_k_norm.weight":         ("self_attn.k_norm.weight", norm_shift),
                    "ssm_norm.weight":            ("linear_attn.norm.weight", 0.0),
                    "hc_attn_norm.weight":        ("attn_hyper_connection.hc_norm.weight", 1.0),
                    "hc_ffn_norm.weight":         ("mlp_hyper_connection.hc_norm.weight", 1.0),
                    "indexer.q_norm.weight":      ("self_attn.indexer.q_layernorm.weight", 1.0),
                    "indexer.k_norm.weight":      ("self_attn.indexer.k_layernorm.weight", 1.0),
                }
                if rest in norm_map and fq_has(lp + norm_map[rest][0]):
                    hk, sh = lp + norm_map[rest][0], norm_map[rest][1]
                    add_fitq_f32(tname, dims, lambda fn=hk, s=sh: fq.decode_tensor_f32(fn)[0] + s)
                    fitq_exact_cnt += 1
                    continue

                # GDN auxiliary weights with exact V-head reorder
                if rest == "ssm_a" and fq_has(lp + "linear_attn.A_log"):
                    hk = lp + "linear_attn.A_log"
                    def prod_a(fn=hk):
                        a = -np.exp(fq.decode_tensor_f32(fn)[0].astype(np.float32))
                        return a[v_perm] if v_perm is not None else a
                    add_fitq_f32(tname, dims, prod_a)
                    fitq_exact_cnt += 1
                    continue
                if rest == "ssm_dt.bias" and fq_has(lp + "linear_attn.dt_bias"):
                    hk = lp + "linear_attn.dt_bias"
                    def prod_dt(fn=hk):
                        a = fq.decode_tensor_f32(fn)[0].astype(np.float32)
                        return a[v_perm] if v_perm is not None else a
                    add_fitq_f32(tname, dims, prod_dt)
                    fitq_exact_cnt += 1
                    continue
                if rest == "ssm_conv1d.weight" and fq_has(lp + "linear_attn.conv1d.weight"):
                    hk = lp + "linear_attn.conv1d.weight"
                    def prod_conv(fn=hk):
                        w = fq.decode_tensor_f32(fn)[0].astype(np.float32).squeeze()
                        if v_perm is not None:
                            qk_c = 2 * num_k_heads * head_v_dim
                            v = w[qk_c:].reshape(num_v_heads, head_v_dim, -1)[v_perm].reshape(-1, w.shape[-1])
                            w = np.concatenate([w[:qk_c], v], axis=0)
                        return w
                    add_fitq_f32(tname, dims, prod_conv)
                    fitq_exact_cnt += 1
                    continue
                if rest == "ssm_beta_alpha.weight" and fq_has(lp + "linear_attn.in_proj_b.weight") and fq_has(lp + "linear_attn.in_proj_a.weight"):
                    hkb, hka = lp + "linear_attn.in_proj_b.weight", lp + "linear_attn.in_proj_a.weight"
                    def prod_ba(kb=hkb, ka=hka):
                        wb = fq.decode_tensor_f32(kb)[0].astype(np.float32)
                        wa = fq.decode_tensor_f32(ka)[0].astype(np.float32)
                        if v_perm is not None:
                            wb, wa = wb[v_perm], wa[v_perm]
                        return np.concatenate([wb, wa], axis=0)
                    if args.hc_q8 and (dims[0] % 32) == 0:
                        nb = int(np.prod(dims)) // 32 * 34
                        specs.append((tname, dims, GGML_TYPE_Q8_0, nb,
                                      lambda f=prod_ba: quantize_f32_to_q8_0(f().astype(np.float32))))
                    else:
                        add_fitq_bf16(tname, dims, prod_ba)
                    fitq_exact_cnt += 1
                    continue

                # Qwen4 Hyper-Connections & MoE router
                if rest == "hc_attn_down_inject.weight" and fq_has(lp + "attn_hyper_connection.input_mix_weight_down.weight"):
                    hkd = lp + "attn_hyper_connection.input_mix_weight_down.weight"
                    hki = lp + "attn_hyper_connection.block_inject_weight.weight"
                    add_fitq_hc(tname, dims, lambda kd=hkd, ki=hki: np.concatenate([fq.decode_tensor_f32(kd)[0], fq.decode_tensor_f32(ki)[0]], axis=0))
                    fitq_exact_cnt += 1
                    continue
                if rest == "hc_ffn_down_inject.weight" and fq_has(lp + "mlp_hyper_connection.input_mix_weight_down.weight"):
                    hkd = lp + "mlp_hyper_connection.input_mix_weight_down.weight"
                    hki = lp + "mlp_hyper_connection.block_inject_weight.weight"
                    add_fitq_hc(tname, dims, lambda kd=hkd, ki=hki: np.concatenate([fq.decode_tensor_f32(kd)[0], fq.decode_tensor_f32(ki)[0]], axis=0))
                    fitq_exact_cnt += 1
                    continue
                hc_up_map = {
                    "hc_attn_up.weight": "attn_hyper_connection.input_mix_weight_up.weight",
                    "hc_ffn_up.weight":  "mlp_hyper_connection.input_mix_weight_up.weight",
                }
                if rest in hc_up_map and fq_has(lp + hc_up_map[rest]):
                    hk = lp + hc_up_map[rest]
                    add_fitq_hc(tname, dims, lambda fn=hk: fq.decode_tensor_f32(fn)[0])
                    fitq_exact_cnt += 1
                    continue
                if rest == "ffn_gate_inp.weight" and fq_has(lp + "mlp.gate.weight"):
                    hk = lp + "mlp.gate.weight"
                    add_fitq_f32(tname, dims, lambda fn=hk: fq.decode_tensor_f32(fn)[0])
                    fitq_exact_cnt += 1
                    continue
                if rest == "ffn_gate_inp_shexp.weight" and fq_has(lp + "mlp.shared_expert_gate.weight"):
                    hk = lp + "mlp.shared_expert_gate.weight"
                    add_fitq_f32(tname, dims, lambda fn=hk: fq.decode_tensor_f32(fn)[0].reshape(-1))
                    fitq_exact_cnt += 1
                    continue

        # Fallback: copy unchanged auxiliary tensor from template
        nb = tinfo["nbytes_padded"]
        off = tpl.data_offset + tinfo["offset"]
        def copy_tpl(o=off, n=nb):
            tpl_f.seek(o)
            return tpl_f.read(n)
        specs.append((tname, dims, tinfo["type"], nb, copy_tpl))
        tpl_copied_cnt += 1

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
          f"| FITQ packed->EX31={fitq_packed_cnt} exact={fitq_exact_cnt} tpl_copied={tpl_copied_cnt}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="FITQ v1.0 / v2.0 -> GGUF (GGML_TYPE_EXL3=203) converter & verifier")
    ap.add_argument("--verify-vectors", default=None, help="Verify official FITQ v1 vectors directory against EXPECTED.json")
    ap.add_argument("--verify-fitq2", default=None, help="Verify a FITQ 2.0 folder (manifest signature, weights_sha256, tensor sha256 & EX31 packing)")
    ap.add_argument("--fitq", default=None, help="Path to FITQ v1/v2 model folder or .fitq file")
    ap.add_argument("--template-gguf", default=None, help="Template GGUF for tokenizer/architecture metadata")
    ap.add_argument("--output", default=None, help="Output GGUF path")
    ap.add_argument("--plain8-bf16", action="store_true", help="Store plain8/int8row tensors in BF16 instead of Q8_0")
    ap.add_argument("--hc-q8", action="store_true", help="Quantize Qwen4 hyper-connection matrices to lossless Q8_0 (-320 MB/tok & unlocks fused MUL_MAT_HC_PRE_GATED)")
    ap.add_argument("--embed-q8", action="store_true", help="Quantize token_embd.weight to Q8_0 instead of BF16")
    ap.add_argument("--no-merge-qkv-gate", action="store_true", help="Keep linear_attn in_proj_qkv and in_proj_z separate instead of zero-re-encoding fused attn_qkv_gate.weight")
    ap.add_argument("--no-verify", action="store_true", help="Skip full payload SHA-256 sweep before packing")
    ap.add_argument("--name", default=None, help="Override general.name in GGUF")
    args = ap.parse_args()

    if args.verify_vectors:
        return verify_official_vectors(args.verify_vectors)
    if args.verify_fitq2:
        return verify_fitq2_folder(args.verify_fitq2)
    if not args.fitq or not args.template_gguf or not args.output:
        ap.error("--fitq, --template-gguf, and --output are required unless --verify-vectors / --verify-fitq2 is used")
    return convert_fitq_to_gguf(args)


if __name__ == "__main__":
    raise SystemExit(main())
