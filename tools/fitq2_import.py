#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unified streaming FITQ 2.0 safetensors importer for MISFIT (.gguf / .torc).

Supports two source layouts without a second lossy quantisation:
  - ``exl3_fitq``: EXL3-layout safetensors checkpoints (``quantization_config.json``
    + ``model.safetensors.index.json``, e.g. NemoChonk-Nano ``1.90`` / ``3.15``),
    preserving native ``FTQ2`` v2 dense slabs, ``FTQG`` 4 KiB-aligned routed expert
    groups, DeltaNet ``24x3`` reorder flags, dead-row ``svh_zero`` masks, and optional
    SHA-256-verified BF16 MTP ``blk.40`` overlays.
  - ``manifest_v2``: canonical FITQ 2.0 ``fitq_manifest.json`` v2.0 (``input_major``
    tiles, e.g. dense ``qwen35`` text models), converting ``int8row`` embeddings
    losslessly to ``Q8_0`` and preserving exact norms/conv/gates in ``F32``.

All code IDs use the canonical MISFIT/FITQ 2.0 wire IDs from
``kernels/src/quant/fitq2.rs`` (never table ordinals; e.g. ``plain8`` is wire ID ``8``,
table index ``15``).

Design properties:
  - Two-pass streaming writer: Pass 1 validates metadata, shard bounds, codebooks,
    and geometry before allocating or writing payload bytes; Pass 2 streams one
    tensor/expert-group at a time via read-only ``mmap`` into an atomic temp file.
  - Zero runtime dependencies beyond the Python standard library and NumPy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import os
import pathlib
import re
import struct
import subprocess
import sys
import time
from typing import Any, Callable

import numpy as np

# ── Canonical FTQ2 v2 constants (must match kernels/src/quant/fitq2.rs) ───────

FITQ2_MAGIC = 0x3251_5446  # "FTQ2" little-endian
FITQ2_VERSION = 2
FITQ2_SWIZZLE_ORYON_NT_KT_V1 = 1
FITQ2_FLAG_REORDER_DELTANET_24X3 = 1
PAGE_ALIGN = 4096

# (wire_code_id, name, k_x4, words_u32, centre_x2, unit_bits)
CODE_TABLE: list[tuple[int, str, int, int, int, int]] = [
    (20050, "fq0p5",   2,  4,   3, 0x3F40_BFF2),
    (20075, "fq0p75",  3,  6,   2, 0x3FA4_3882),
    (20100, "fq1",     4,  8,  15, 0x3E56_958A),
    (20125, "fq1p25",  5, 10,  30, 0x3E18_AD25),
    (20150, "fq1p5",   6, 12,  30, 0x3E19_EED5),
    (20175, "fq1p75",  7, 14,  30, 0x3E24_ED9B),
    (2020,  "fq2",     8, 16,  45, 0x3E00_4030),
    (10325, "fq2p5",  10, 20,  45, 0x3E05_617A),
    (2030,  "fq3",    12, 24,  38, 0x3E18_A01C),
    (10235, "fq3p5",  14, 28,  42, 0x3E14_F4B8),
    (4,     "fq4",    16, 32,  57, 0x3DF6_2ACF),
    (10345, "fq4p5",  18, 36,  57, 0x3DFC_E181),
    (1035,  "fq5",    20, 40, 229, 0x3D07_3D59),
    (10355, "fq5p5",  22, 44, 195, 0x3D1D_DC2B),
    (1046,  "fq6",    24, 48, 240, 0x3D11_6618),
    (8,     "plain8", 32, 64, 256, 0x3F80_0000),
]
CODE_BY_ID: dict[int, tuple[str, int, int, int, int]] = {
    cid: (name, kx4, words, centre, unit) for cid, name, kx4, words, centre, unit in CODE_TABLE
}
CODE_BY_NAME: dict[str, tuple[int, int, int, int, int]] = {
    name: (cid, kx4, words, centre, unit) for cid, name, kx4, words, centre, unit in CODE_TABLE
}

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_IQ1_M = 29
GGML_TYPE_IQ4_NL = 20

# Sorted ascending by byte footprint per 256 elements: (ggml_type, bytes_per_256, block_k)
ENVELOPES: list[tuple[int, int, int]] = [
    (GGML_TYPE_IQ1_S,   50, 256),
    (GGML_TYPE_IQ1_M,   56, 256),
    (GGML_TYPE_IQ2_XXS, 66, 256),
    (GGML_TYPE_IQ2_XS,  74, 256),
    (GGML_TYPE_IQ2_S,   82, 256),
    (GGML_TYPE_IQ3_XXS, 98, 256),
    (GGML_TYPE_IQ3_S,  110, 256),
    (GGML_TYPE_IQ4_XS, 136, 256),
    (GGML_TYPE_Q4_K,   144, 256),
    (GGML_TYPE_Q4_1,   160,  32),
    (GGML_TYPE_Q5_0,   176,  32),
    (GGML_TYPE_Q5_K,   176, 256),
    (GGML_TYPE_Q5_1,   192,  32),
    (GGML_TYPE_Q6_K,   210, 256),
    (GGML_TYPE_Q8_0,   272,  32),
    (GGML_TYPE_Q8_K,   292, 256),
    (GGML_TYPE_F16,    512,   1),
    (GGML_TYPE_F32,   1024,   1),
]

# Manifest v2 (qwen35 etc.) envelope table matching Agent C's proven Q4_K..F32 contract
FTQ2_ENVELOPES: list[tuple[int, int, int]] = [
    (GGML_TYPE_Q4_K,   144, 256),
    (GGML_TYPE_Q5_K,   176, 256),
    (GGML_TYPE_Q6_K,   210, 256),
    (GGML_TYPE_Q8_0,   272,  32),
    (GGML_TYPE_Q8_K,   292, 256),
    (GGML_TYPE_F16,    512,   1),
    (GGML_TYPE_F32,   1024,   1),
]

# GGUF v3 metadata value types
GGUF_UINT8 = 0
GGUF_INT8 = 1
GGUF_UINT16 = 2
GGUF_INT16 = 3
GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_UINT64 = 10
GGUF_INT64 = 11
GGUF_FLOAT64 = 12

DEFAULT_S125_SHA256 = "f592a88a876e62ede9e4c6746e5d4e63eb07b89de5059cea25d99f399231c488"

_ST_DTYPE_MAP: dict[str, tuple[Any, int]] = {
    "F32":  (np.float32, 4),
    "F16":  (np.float16, 2),
    "BF16": (np.uint16,  2),
    "I32":  (np.int32,   4),
    "U32":  (np.uint32,  4),
    "I16":  (np.int16,   2),
    "U16":  (np.uint16,  2),
    "I8":   (np.int8,    1),
    "U8":   (np.uint8,   1),
}

_NEMO_DENSE_MAP: dict[str, str] = {
    "attention_norm": "attn_norm",
    "ffn_norm": "ffn_norm",
    "ffn.w1": "ffn_up",
    "ffn.w2": "ffn_down",
    "ffn.shared_w1": "ffn_up_shexp",
    "ffn.shared_w2": "ffn_down_shexp",
    "ffn.gate": "ffn_gate_inp",
    "ffn.routed_expert_up_proj": "ffn_latent_up",
    "ffn.routed_expert_down_proj": "ffn_latent_down",
    "ffn.routed_expert_norm": "ffn_routed_norm",
    "ffn.router_biases": "exp_probs_b",
    "ffn.shortcut_moe_pre_norm": "ffn_pre_exp_norm",
    "ffn.shortcut_moe_reader.read_logit": "hc_moe_read",
    "mixer.q_proj": "attn_q",
    "mixer.k_proj": "attn_k",
    "mixer.v_proj": "attn_v",
    "mixer.o_proj": "attn_output",
    "mixer.o_gate_proj": "attn_gate",
    "mixer.A_log": "ssm_a",
    "mixer.beta_proj": "ssm_beta",
    "mixer.decay_proj": "ssm_alpha",
    "mixer.conv1d": "ssm_conv1d",
    "mixer.o_norm": "ssm_norm",
    "mixer.dt_bias": "ssm_dt",
    "mixer.indexer_k_norm": "indexer.k_norm",
    "mixer.indexer_q_input_norm": "indexer.q_norm",
    "mixer.indexer_weights_proj": "indexer.proj",
    "mixer.indexer_wk": "indexer.attn_k",
    "mixer.indexer_wq_b": "indexer.attn_q_b",
}
for _src, _dst in (("attention", "attn"), ("ffn", "ffn")):
    for _logit, _kind in (("reader.read", "read"), ("writer.retention", "mix"), ("writer.write", "write")):
        _NEMO_DENSE_MAP[f"{_src}_connection.{_logit}_logit"] = f"hc_{_dst}_{_kind}"

S125_TO_HF_OVERLAY: dict[str, str] = {
    "mtp_norm_e.weight": "mtp.pre_fc_norm_embedding.weight",
    "mtp_norm_h.weight": "mtp.pre_fc_norm_hidden.weight",
    "mtp_linear.weight": "mtp.fc.weight",
    "mtp_norm.weight": "mtp.norm.weight",
    "mtp_layers.0.attention_norm.weight": "mtp.layers.0.attention_norm.weight",
    "mtp_layers.0.attention.wq.weight": "mtp.layers.0.mixer.q_proj.weight",
    "mtp_layers.0.attention.wk.weight": "mtp.layers.0.mixer.k_proj.weight",
    "mtp_layers.0.attention.wv.weight": "mtp.layers.0.mixer.v_proj.weight",
    "mtp_layers.0.attention.wo.weight": "mtp.layers.0.mixer.o_proj.weight",
    "mtp_layers.0.ffn_norm.weight": "mtp.layers.0.ffn_norm.weight",
    "mtp_layers.0.shortcut_moe_pre_norm.weight": "mtp.layers.0.ffn.shortcut_moe_pre_norm.weight",
    "mtp_layers.0.gate.weight": "mtp.layers.0.ffn.gate.weight",
    "mtp_layers.0.router_biases": "mtp.layers.0.ffn.router_biases",
    "mtp_layers.0.routed_expert_down_proj.weight": "mtp.layers.0.ffn.routed_expert_down_proj.weight",
    "mtp_layers.0.routed_expert_norm.weight": "mtp.layers.0.ffn.routed_expert_norm.weight",
    "mtp_layers.0.routed_expert_up_proj.weight": "mtp.layers.0.ffn.routed_expert_up_proj.weight",
    "mtp_layers.0.shared_experts.w1.weight": "mtp.layers.0.ffn.shared_w1.weight",
    "mtp_layers.0.shared_experts.w2.weight": "mtp.layers.0.ffn.shared_w2.weight",
}

MTP_DENSE_SPECS: dict[str, tuple[str, str]] = {
    "mtp.pre_fc_norm_embedding.weight": ("blk.40.nextn.enorm.weight", "F32"),
    "mtp.pre_fc_norm_hidden.weight": ("blk.40.nextn.hnorm.weight", "F32"),
    "mtp.fc.weight": ("blk.40.nextn.eh_proj.weight", "Q8_0"),
    "mtp.norm.weight": ("blk.40.nextn.shared_head_norm.weight", "F32"),
    "mtp.layers.0.attention_norm.weight": ("blk.40.attn_norm.weight", "F32"),
    "mtp.layers.0.mixer.q_proj.weight": ("blk.40.attn_q.weight", "Q8_0"),
    "mtp.layers.0.mixer.k_proj.weight": ("blk.40.attn_k.weight", "Q8_0"),
    "mtp.layers.0.mixer.v_proj.weight": ("blk.40.attn_v.weight", "Q8_0"),
    "mtp.layers.0.mixer.o_proj.weight": ("blk.40.attn_output.weight", "Q8_0"),
    "mtp.layers.0.mixer.indexer_k_norm.weight": ("blk.40.indexer.k_norm.weight", "F32"),
    "mtp.layers.0.mixer.indexer_k_norm.bias": ("blk.40.indexer.k_norm.bias", "F32"),
    "mtp.layers.0.mixer.indexer_q_input_norm.weight": ("blk.40.indexer.q_norm.weight", "F32"),
    "mtp.layers.0.mixer.indexer_q_input_norm.bias": ("blk.40.indexer.q_norm.bias", "F32"),
    "mtp.layers.0.mixer.indexer_weights_proj.weight": ("blk.40.indexer.proj.weight", "F32"),
    "mtp.layers.0.mixer.indexer_wk.weight": ("blk.40.indexer.attn_k.weight", "Q8_0"),
    "mtp.layers.0.mixer.indexer_wq_b.weight": ("blk.40.indexer.attn_q_b.weight", "Q8_0"),
    "mtp.layers.0.ffn_norm.weight": ("blk.40.ffn_norm.weight", "F32"),
    "mtp.layers.0.ffn.shortcut_moe_pre_norm.weight": ("blk.40.ffn_pre_exp_norm.weight", "F32"),
    "mtp.layers.0.ffn.gate.weight": ("blk.40.ffn_gate_inp.weight", "F32"),
    "mtp.layers.0.ffn.routed_expert_down_proj.weight": ("blk.40.ffn_latent_down.weight", "Q8_0"),
    "mtp.layers.0.ffn.routed_expert_norm.weight": ("blk.40.ffn_routed_norm.weight", "F32"),
    "mtp.layers.0.ffn.routed_expert_up_proj.weight": ("blk.40.ffn_latent_up.weight", "Q8_0"),
    "mtp.layers.0.ffn.router_biases": ("blk.40.exp_probs_b.bias", "F32"),
    "mtp.layers.0.ffn.shared_w1.weight": ("blk.40.ffn_up_shexp.weight", "Q8_0"),
    "mtp.layers.0.ffn.shared_w2.weight": ("blk.40.ffn_down_shexp.weight", "Q8_0"),
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_bytes(key: str, typ: int, val: Any) -> bytes:
    hdr = pack_str(key) + struct.pack("<I", typ)
    if typ == GGUF_UINT8:
        return hdr + struct.pack("<B", int(val))
    if typ == GGUF_INT8:
        return hdr + struct.pack("<b", int(val))
    if typ == GGUF_UINT32:
        return hdr + struct.pack("<I", int(val))
    if typ == GGUF_INT32:
        return hdr + struct.pack("<i", int(val))
    if typ == GGUF_FLOAT32:
        return hdr + struct.pack("<f", float(val))
    if typ == GGUF_BOOL:
        return hdr + struct.pack("<B", 1 if val else 0)
    if typ == GGUF_STRING:
        return hdr + pack_str(str(val))
    if typ == GGUF_UINT64:
        return hdr + struct.pack("<Q", int(val))
    if typ == GGUF_INT64:
        return hdr + struct.pack("<q", int(val))
    raise ValueError(f"Unsupported GGUF scalar KV type {typ} for key {key!r}")


def kv_array(key: str, elem_type: int, vals: list[Any]) -> bytes:
    hdr = pack_str(key) + struct.pack("<IIQ", GGUF_ARRAY, elem_type, len(vals))
    if elem_type == GGUF_STRING:
        return hdr + b"".join(pack_str(str(v)) for v in vals)
    if elem_type == GGUF_INT32:
        return hdr + np.asarray(vals, dtype="<i4").tobytes()
    if elem_type == GGUF_UINT32:
        return hdr + np.asarray(vals, dtype="<u4").tobytes()
    if elem_type == GGUF_FLOAT32:
        return hdr + np.asarray(vals, dtype="<f4").tobytes()
    if elem_type == GGUF_BOOL:
        return hdr + np.asarray([1 if v else 0 for v in vals], dtype=np.uint8).tobytes()
    raise ValueError(f"Unsupported GGUF array elem type {elem_type} for key {key!r}")


def pick_envelope(rows_n: int, cols_k: int, min_bytes: int, *, block_table: list[tuple[int, int, int]] = ENVELOPES) -> tuple[int, int]:
    """Select the smallest valid GGML tensor envelope holding ``min_bytes``."""
    for ggml_ty, b256, blk_k in block_table:
        if cols_k % blk_k != 0:
            continue
        env_len = (rows_n * cols_k * b256) // 256
        if env_len >= min_bytes:
            return ggml_ty, env_len
    raise ValueError(f"No GGML envelope fits ({rows_n}x{cols_k}, {min_bytes} bytes)")


def quantize_q8_0(arr_f32: np.ndarray) -> bytes:
    """Standard GGML Q8_0 block-32 symmetric quantisation (f16 scale + 32 x i8)."""
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    flat = a.reshape(-1)
    if flat.size % 32 != 0:
        raise ValueError(f"quantize_q8_0: element count {flat.size} not divisible by 32")
    blocks = flat.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d_f32 = amax / np.float32(127.0)
    d_f16 = d_f32.astype("<f2")
    inv_d = np.where(d_f32 != 0.0, np.float32(1.0) / d_f32, np.float32(0.0))
    scaled = blocks * inv_d[:, None]
    # Round half away from zero to match ggml_quantize_q8_0
    q = np.where(scaled >= 0.0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5))
    q_i8 = np.clip(q, -128.0, 127.0).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q_i8.view(np.uint8)
    return out.tobytes()


def v_head_group_perm(nk: int, nv_per_k: int) -> np.ndarray:
    """Permutation from HF GDN V-head order to llama.cpp/MISFIT interleaved order."""
    return np.arange(nk * nv_per_k, dtype=np.int64).reshape(nk, nv_per_k).T.reshape(-1)


def int8row_to_q8_0(q_u8: np.ndarray, scales_f16: np.ndarray) -> bytes:
    """Lossless conversion of FITQ2 ``int8row`` [R, K] -> GGML ``Q8_0``."""
    r, k = q_u8.shape
    if k % 32 != 0:
        raise ValueError(f"int8row_to_q8_0: width {k} not divisible by 32")
    if scales_f16.shape != (r,):
        raise ValueError(f"int8row_to_q8_0: scale shape {scales_f16.shape} != ({r},)")
    nb = k // 32
    q_i8 = (q_u8.astype(np.int16) - 128).astype(np.int8).reshape(r, nb, 32)
    s_u16 = scales_f16.astype("<f2").view(np.uint16).reshape(r, 1, 1)
    s_bytes = np.broadcast_to(s_u16, (r, nb, 1)).copy().view(np.uint8)
    out = np.concatenate([s_bytes, q_i8.view(np.uint8)], axis=2)
    return out.tobytes()


def pack_sign_bits(mask: np.ndarray) -> bytes:
    raw = np.packbits(np.asarray(mask, dtype=bool).reshape(-1), bitorder="little").tobytes()
    return raw.ljust(align_up(len(raw), 4), b"\x00")


def ftq2_slab_size(rows_n: int, cols_k: int, words_u32: int, has_suh: bool, has_svh: bool, has_zero: bool) -> int:
    pos = 64
    if has_suh:
        pos = align_up(pos, 4) + align_up((cols_k + 31) // 32 * 4, 4)
    if has_svh:
        pos = align_up(pos, 4) + align_up((rows_n + 31) // 32 * 4, 4)
    if has_zero:
        pos = align_up(pos, 4) + align_up((rows_n + 31) // 32 * 4, 4)
    pos = align_up(pos, 4) + rows_n * 4
    pos = align_up(pos, 64) + (rows_n // 16) * (cols_k // 16) * words_u32 * 4
    return pos


def _coerce_u32_bits(bits: bytes | np.ndarray | None, expected_elems: int, label: str) -> bytes | None:
    if bits is None:
        return None
    need_words = (expected_elems + 31) // 32
    need_bytes = need_words * 4
    if isinstance(bits, (bytes, bytearray, memoryview)):
        raw = bytes(bits)
        if len(raw) != need_bytes:
            raise ValueError(f"FTQ2 {label} byte length {len(raw)} != expected {need_bytes}")
        return raw
    arr = np.ascontiguousarray(bits, dtype="<u4")
    if arr.shape != (need_words,):
        raise ValueError(f"FTQ2 {label} shape {arr.shape} != expected ({need_words},)")
    return arr.tobytes()


def build_ftq2_slab(
    code_id: int | str,
    rows_n: int,
    cols_k: int,
    rot_in: int,
    rot_out: int,
    s_row_f32: np.ndarray,
    tiles_nt_kt_w_u32: np.ndarray,
    suh_bits: bytes | np.ndarray | None,
    svh_bits: bytes | np.ndarray | None,
    svh_zero_bits: bytes | np.ndarray | None = None,
    flags: int = 0,
) -> bytes:
    """Build a 64-byte-header ``FTQ2`` v2 slab matching ``Fitq2View::parse``."""
    if isinstance(code_id, str):
        if code_id not in CODE_BY_NAME:
            raise ValueError(f"Unsupported FITQ2 code: {code_id!r}")
        cid = CODE_BY_NAME[code_id][0]
    else:
        cid = int(code_id)
        if cid not in CODE_BY_ID:
            raise ValueError(f"Unknown FITQ2 wire code_id: {cid}")
    _name, _kx4, words_u32, centre_x2, unit_bits = CODE_BY_ID[cid]
    if rows_n <= 0 or cols_k <= 0 or rows_n % 16 != 0 or cols_k % 16 != 0:
        raise ValueError(f"FTQ2 dims must be positive multiples of 16, got ({rows_n}, {cols_k})")
    if rot_in > 1 and cols_k % rot_in != 0:
        raise ValueError(f"FTQ2 cols_k={cols_k} not divisible by rot_in={rot_in}")
    if rot_out > 1 and rows_n % rot_out != 0:
        raise ValueError(f"FTQ2 rows_n={rows_n} not divisible by rot_out={rot_out}")
    expected_shape = (rows_n // 16, cols_k // 16, words_u32)
    if tiles_nt_kt_w_u32.shape != expected_shape:
        raise ValueError(f"FTQ2 tiles shape {tiles_nt_kt_w_u32.shape} != expected {expected_shape}")
    srow = np.ascontiguousarray(s_row_f32, dtype="<f4")
    if srow.shape != (rows_n,):
        raise ValueError(f"FTQ2 s_row shape {srow.shape} != ({rows_n},)")
    if not np.isfinite(srow).all() or np.any(srow <= 0.0):
        raise ValueError("FTQ2 s_row must contain only finite positive values")

    suh_b = _coerce_u32_bits(suh_bits, cols_k, "suh")
    svh_b = _coerce_u32_bits(svh_bits, rows_n, "svh")
    zero_b = _coerce_u32_bits(svh_zero_bits, rows_n, "svh_zero")

    raw = bytearray(64)
    pos = 64

    def put(data: bytes, align: int = 4) -> int:
        nonlocal pos
        q = align_up(pos, align)
        if q > pos:
            raw.extend(b"\x00" * (q - pos))
        raw.extend(data)
        pos = q + len(data)
        return q

    off_suh = put(suh_b) if suh_b is not None else 0
    off_svh = put(svh_b) if svh_b is not None else 0
    off_zero = put(zero_b) if zero_b is not None else 0
    off_srow = put(srow.tobytes())
    off_tiles = put(np.ascontiguousarray(tiles_nt_kt_w_u32, dtype="<u4").tobytes(), 64)
    total = len(raw)

    hdr = struct.pack(
        "<IHH iIIHhIHHIIIIIIII",
        FITQ2_MAGIC,
        FITQ2_VERSION,
        FITQ2_SWIZZLE_ORYON_NT_KT_V1,
        cid,
        rows_n,
        cols_k,
        words_u32,
        centre_x2,
        unit_bits,
        rot_in,
        rot_out,
        off_suh,
        off_svh,
        off_zero,
        off_srow,
        off_tiles,
        total,
        0,
        flags,
    )
    assert len(hdr) == 64
    raw[:64] = hdr
    return bytes(raw)


def _reorder_updates(a: np.ndarray) -> np.ndarray:
    """GGML DeltaNet groups updates first, then the 24 heads."""
    return a.reshape(24, 3, -1, a.shape[1]).transpose(1, 0, 2, 3).reshape(a.shape)


# ── Safe, validated zero-dependency safetensors reader ────────────────────────

class SafetensorsShard:
    """Validated read-only mmap reader for a single ``.safetensors`` file."""

    def __init__(self, path: pathlib.Path):
        self.path = path
        self.size = path.stat().st_size
        if self.size < 8:
            raise ValueError(f"{path}: truncated safetensors (<8 bytes)")
        self._fp = path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        hdr_len = struct.unpack_from("<Q", self._mm, 0)[0]
        if hdr_len == 0 or 8 + hdr_len > self.size:
            self.close()
            raise ValueError(f"{path}: invalid or truncated safetensors header (len={hdr_len}, file={self.size})")
        try:
            self.header: dict[str, Any] = json.loads(self._mm[8:8 + hdr_len].decode("utf-8"))
        except Exception as exc:
            self.close()
            raise ValueError(f"{path}: invalid safetensors JSON header: {exc}") from exc
        self.data_base = 8 + hdr_len
        data_len = self.size - self.data_base
        # Validate every tensor offset lies inside file bounds (catches truncated shards pre-allocation).
        for k, meta in self.header.items():
            if k == "__metadata__":
                continue
            dt = meta.get("dtype")
            sh = meta.get("shape")
            offs = meta.get("data_offsets")
            if dt not in _ST_DTYPE_MAP:
                self.close()
                raise ValueError(f"{path}: unsupported dtype {dt!r} on tensor {k!r}")
            if not isinstance(sh, list) or not isinstance(offs, list) or len(offs) != 2:
                self.close()
                raise ValueError(f"{path}: malformed metadata on tensor {k!r}")
            a, b = int(offs[0]), int(offs[1])
            if a < 0 or b < a or b > data_len:
                self.close()
                raise ValueError(f"{path}: truncated tensor {k!r} offsets=[{a},{b}] data_len={data_len}")
            n_elem = 1
            for d in sh:
                if int(d) < 0:
                    self.close()
                    raise ValueError(f"{path}: negative dim in shape {sh} for {k!r}")
                n_elem *= int(d)
            need_bytes = n_elem * _ST_DTYPE_MAP[dt][1]
            if b - a != need_bytes:
                self.close()
                raise ValueError(f"{path}: byte length mismatch on {k!r}: {b - a} != {need_bytes} ({dt} {sh})")

    def keys(self) -> list[str]:
        return [k for k in self.header if k != "__metadata__"]

    def meta(self, key: str) -> tuple[str, list[int], int, int]:
        x = self.header[key]
        a, b = int(x["data_offsets"][0]), int(x["data_offsets"][1])
        return x["dtype"], [int(d) for d in x["shape"]], self.data_base + a, self.data_base + b

    def raw_bytes(self, key: str) -> bytes:
        _, _, a, b = self.meta(key)
        return bytes(self._mm[a:b])

    def array(self, key: str) -> np.ndarray:
        dt, sh, a, b = self.meta(key)
        np_dt, itemsize = _ST_DTYPE_MAP[dt]
        cnt = (b - a) // itemsize
        return np.frombuffer(self._mm, dtype=np_dt, count=cnt, offset=a).reshape(sh)

    def array_f32(self, key: str) -> np.ndarray:
        dt, _sh, _a, _b = self.meta(key)
        arr = self.array(key)
        if dt == "BF16":
            return (arr.astype(np.uint32) << 16).view(np.float32)
        return arr.astype(np.float32)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None


class ShardPool:
    """Bounded cache of open safetensors shards (header-validated at construction)."""

    def __init__(self, root: pathlib.Path, max_open: int = 8):
        self.root = root
        self.max_open = max_open
        idx_path = root / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = idx["weight_map"]
            self.shard_names = sorted(set(self.weight_map.values()))
        elif (root / "model.safetensors").is_file():
            sf = SafetensorsShard(root / "model.safetensors")
            self.weight_map = {k: "model.safetensors" for k in sf.keys()}
            self.shard_names = ["model.safetensors"]
            sf.close()
        else:
            raise FileNotFoundError(f"No model.safetensors or index found in {root}")
        self._open: dict[str, SafetensorsShard] = {}
        self._order: list[str] = []
        self.tensor_meta: dict[str, tuple[str, str, list[int]]] = {}
        # Validate every shard header up front (zero payload reads!)
        for sname in self.shard_names:
            sp = root / sname
            if not sp.is_file():
                raise FileNotFoundError(f"Missing shard: {sp}")
            sf = SafetensorsShard(sp)
            for k in sf.keys():
                dt, sh, _, _ = sf.meta(k)
                self.tensor_meta[k] = (sname, dt, sh)
            sf.close()
        # Verify every index entry exists in the declared shard
        for k, sname in self.weight_map.items():
            if k not in self.tensor_meta or self.tensor_meta[k][0] != sname:
                raise ValueError(f"Index mismatch for tensor {k!r} (expected in {sname})")

    def get_shard(self, sname: str) -> SafetensorsShard:
        if sname in self._open:
            self._order.remove(sname)
            self._order.append(sname)
            return self._open[sname]
        while len(self._order) >= self.max_open:
            evict = self._order.pop(0)
            self._open.pop(evict).close()
        sf = SafetensorsShard(self.root / sname)
        self._open[sname] = sf
        self._order.append(sname)
        return sf

    def has(self, key: str) -> bool:
        return key in self.tensor_meta

    def meta(self, key: str) -> tuple[str, list[int]]:
        _sn, dt, sh = self.tensor_meta[key]
        return dt, sh

    def array(self, key: str) -> np.ndarray:
        return self.get_shard(self.weight_map[key]).array(key)

    def array_f32(self, key: str) -> np.ndarray:
        return self.get_shard(self.weight_map[key]).array_f32(key)

    def close(self) -> None:
        for sf in self._open.values():
            sf.close()
        self._open.clear()
        self._order.clear()


# ── GGUF template metadata copy (optional for byte-identical tokenizers) ──────

def _skip_gguf_val(mm: mmap.mmap, pos: int, typ: int) -> int:
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if typ in sizes:
        return pos + sizes[typ]
    if typ == GGUF_STRING:
        n = struct.unpack_from("<Q", mm, pos)[0]
        return pos + 8 + n
    if typ == GGUF_ARRAY:
        et, cnt = struct.unpack_from("<IQ", mm, pos)
        pos += 12
        for _ in range(cnt):
            pos = _skip_gguf_val(mm, pos, et)
        return pos
    raise ValueError(f"Unsupported GGUF metadata type {typ}")


def read_template_meta(path: pathlib.Path, *, include_mtp: bool) -> tuple[list[bytes], dict[str, list[int]]]:
    with path.open("rb") as fp:
        mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if mm[:4] != b"GGUF":
                raise ValueError(f"{path}: not a GGUF file")
            nt, nkv = struct.unpack_from("<QQ", mm, 8)
            pos = 24
            raw_kvs: list[bytes] = []
            append_arrs = {
                "nemochonk.feed_forward_length": 0,
                "nemochonk.attention.head_count_kv": 1,
                "nemochonk.expert_feed_forward_length": 4096,
            }
            for _ in range(nkv):
                start = pos
                klen = struct.unpack_from("<Q", mm, pos)[0]
                key = bytes(mm[pos + 8:pos + 8 + klen]).decode("utf-8")
                pos += 8 + klen
                val_start = pos
                typ = struct.unpack_from("<I", mm, pos)[0]
                pos = _skip_gguf_val(mm, pos + 4, typ)
                if include_mtp and key == "nemochonk.nextn_predict_layers":
                    continue
                if key.startswith(("nemochonk.", "tokenizer.")) or key == "general.architecture":
                    if include_mtp and key == "nemochonk.block_count" and typ in (GGUF_UINT32, GGUF_INT32):
                        fmt = "<i" if typ == GGUF_INT32 else "<I"
                        cur = struct.unpack_from(fmt, mm, val_start + 4)[0]
                        if cur != 40:
                            raise ValueError(f"Expected template block_count=40, got {cur}")
                        raw_kvs.append(kv_bytes(key, typ, 41))
                    elif include_mtp and key in append_arrs and typ == GGUF_ARRAY:
                        et, cnt = struct.unpack_from("<IQ", mm, val_start + 4)
                        if et not in (GGUF_UINT32, GGUF_INT32) or cnt != 40:
                            raise ValueError(f"Expected int/uint32[40] for {key}, got et={et} len={cnt}")
                        ch = "i" if et == GGUF_INT32 else "I"
                        vals = list(struct.unpack_from(f"<{cnt}{ch}", mm, val_start + 16))
                        vals.append(append_arrs[key])
                        raw_kvs.append(kv_array(key, et, vals))
                    else:
                        raw_kvs.append(bytes(mm[start:pos]))
            layout: dict[str, list[int]] = {}
            for _ in range(nt):
                nlen = struct.unpack_from("<Q", mm, pos)[0]
                name = bytes(mm[pos + 8:pos + 8 + nlen]).decode("utf-8")
                pos += 8 + nlen
                nd = struct.unpack_from("<I", mm, pos)[0]
                pos += 4
                layout[name] = list(reversed(struct.unpack_from(f"<{nd}Q", mm, pos)))
                pos += 8 * nd + 12
            return raw_kvs, layout
        finally:
            mm.close()


# ── Two-pass streaming GGUF v3 writer ─────────────────────────────────────────

class StreamingTensorPlan:
    def __init__(
        self,
        name: str,
        shape_c: list[int],
        ggml_type: int,
        nbytes: int,
        producer: Callable[[], bytes],
        *,
        provenance: dict[str, Any] | None = None,
        hash_key: str | None = None,
        hash_len: int | None = None,
    ):
        self.name = name
        self.shape_c = shape_c
        self.ggml_type = ggml_type
        self.nbytes = nbytes
        self.producer = producer
        self.provenance = provenance
        self.hash_key = hash_key
        self.hash_len = hash_len


def write_gguf_streaming(
    out_path: pathlib.Path,
    kv_entries: list[bytes],
    plans: list[StreamingTensorPlan],
    alignment: int = PAGE_ALIGN,
) -> tuple[int, str]:
    """Write GGUF v3 atomically, streaming one tensor/group payload at a time."""
    names = [p.name for p in plans]
    if len(names) != len(set(names)):
        dups = [n for n in names if names.count(n) > 1]
        raise ValueError(f"Duplicate GGUF tensor names: {dups[:5]}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    h = hashlib.sha256()

    offsets: list[int] = []
    pos = 0
    for p in plans:
        pos = align_up(pos, alignment)
        offsets.append(pos)
        pos += p.nbytes

    def emit(f, data: bytes) -> None:
        f.write(data)
        h.update(data)

    try:
        with tmp_path.open("wb") as f:
            emit(f, b"GGUF" + struct.pack("<IQQ", 3, len(plans), len(kv_entries)))
            for kv in kv_entries:
                emit(f, kv)
            for p, off in zip(plans, offsets):
                dims_gguf = list(reversed(p.shape_c))
                emit(
                    f,
                    pack_str(p.name)
                    + struct.pack("<I", len(dims_gguf))
                    + b"".join(struct.pack("<Q", int(d)) for d in dims_gguf)
                    + struct.pack("<IQ", int(p.ggml_type), off),
                )
            hdr_end = f.tell()
            data_start = align_up(hdr_end, alignment)
            if data_start > hdr_end:
                emit(f, b"\x00" * (data_start - hdr_end))

            cur = 0
            for p, off in zip(plans, offsets):
                if off > cur:
                    emit(f, b"\x00" * (off - cur))
                    cur = off
                payload = p.producer()
                if len(payload) != p.nbytes:
                    raise ValueError(f"Tensor {p.name!r}: produced {len(payload)} bytes != planned {p.nbytes}")
                if p.provenance is not None and p.hash_key is not None:
                    hlen = p.hash_len if p.hash_len is not None else len(payload)
                    p.provenance[p.hash_key] = sha256_bytes(payload[:hlen])
                emit(f, payload)
                cur += len(payload)
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return out_path.stat().st_size, h.hexdigest()


# ── Format 1: EXL3-layout FITQ 2.0 (NemoChonk-Nano CRUCIBLE etc.) ─────────────

def _native_expert_key(prefix: str) -> tuple[int, str, int] | None:
    lm = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
    em = re.search(r"(?:^|\.)(?:experts|expert)\.(\d+)(?:\.|$)", prefix)
    if not lm or not em:
        return None
    low = prefix.lower()
    if any(x in low for x in ("w1", "up_proj", "up_projection", "gate_up", "gate")):
        role = "up"
    elif any(x in low for x in ("w2", "down_proj", "down_projection", "down")):
        role = "down"
    else:
        return None
    return int(lm.group(1)), role, int(em.group(1))


def _nemo_dense_key(key: str) -> str:
    short = key.removeprefix("model.language_model.").removesuffix(".weight").removesuffix(".bias")
    if short.startswith("layers."):
        _, layer, role = short.split(".", 2)
        if role not in _NEMO_DENSE_MAP:
            raise KeyError(f"Unmapped NemoChonk dense tensor role: {role!r} (from {key!r})")
        suffix = "bias" if key.endswith(".bias") or role in ("ffn.router_biases", "mixer.dt_bias") else "weight"
        return f"blk.{layer}.{_NEMO_DENSE_MAP[role]}.{suffix}"
    top = {
        "embed_tokens": "token_embd",
        "norm": "output_norm",
        "lm_head": "output",
        "wide_residual_readout.read_logit": "hc_head_read",
    }
    if short not in top:
        raise KeyError(f"Unmapped NemoChonk top-level tensor: {short!r} (from {key!r})")
    return top[short] + ".weight"


def _inspect_exl3_fitq_meta(pool: ShardPool, prefix: str) -> tuple[int, int, int, int, bool]:
    """Validate an EXL3 FITQ2 matrix using headers + small metadata tensors only."""
    for sfx in ("fitq", "suh", "svh", "fitq_srow", "trellis"):
        if not pool.has(f"{prefix}.{sfx}"):
            raise KeyError(f"{prefix}: missing required tensor '{prefix}.{sfx}'")
    cid_arr = pool.array(f"{prefix}.fitq").reshape(-1)
    if cid_arr.size != 1:
        raise ValueError(f"{prefix}.fitq: expected scalar code ID, got shape {cid_arr.shape}")
    cid = int(cid_arr[0])
    if cid not in CODE_BY_ID:
        raise ValueError(f"{prefix}: unknown FITQ2 wire code_id={cid}")
    _name, _kx4, words, _centre, _unit = CODE_BY_ID[cid]
    _suh_dt, suh_sh = pool.meta(f"{prefix}.suh")
    _svh_dt, svh_sh = pool.meta(f"{prefix}.svh")
    _sr_dt, sr_sh = pool.meta(f"{prefix}.fitq_srow")
    tr_dt, tr_sh = pool.meta(f"{prefix}.trellis")
    n = math.prod(svh_sh)
    k = math.prod(suh_sh)
    if math.prod(sr_sh) != n:
        raise ValueError(f"{prefix}: fitq_srow length {math.prod(sr_sh)} != rows_n {n}")
    if n <= 0 or k <= 0 or n % 128 != 0 or k % 128 != 0:
        raise ValueError(f"{prefix}: shape ({n}, {k}) must be positive and 128-aligned")
    if cid == 8 and tr_dt == "U8" and tr_sh == [n, k]:
        pass
    elif tr_dt == "I16" and tr_sh == [k // 16, n // 16, words * 2]:
        pass
    elif tr_dt in ("U32", "I32") and tr_sh == [k // 16, n // 16, words]:
        pass
    else:
        raise ValueError(f"{prefix}: unexpected trellis shape={tr_sh} dtype={tr_dt} for code_id={cid} (words={words})")
    svh = np.asarray(pool.array_f32(f"{prefix}.svh")).reshape(-1)
    has_zero = bool(np.any(svh == 0.0))
    return cid, n, k, words, has_zero


def _pack_exl3_fitq_blob(pool: ShardPool, prefix: str, *, flags: int = 0) -> tuple[bytes, int, int, int]:
    cid = int(pool.array(f"{prefix}.fitq").reshape(-1)[0])
    if cid not in CODE_BY_ID:
        raise ValueError(f"{prefix}: unknown FITQ2 wire code_id={cid}")
    _name, _kx4, words, _centre, _unit = CODE_BY_ID[cid]
    suh = np.asarray(pool.array_f32(f"{prefix}.suh")).reshape(-1)
    svh = np.asarray(pool.array_f32(f"{prefix}.svh")).reshape(-1)
    srow = np.asarray(pool.array_f32(f"{prefix}.fitq_srow")).reshape(-1)
    n, k = len(svh), len(suh)
    if not (np.all(np.abs(suh) == 1.0) and np.isin(svh, (-1.0, 0.0, 1.0)).all()):
        raise ValueError(f"{prefix}: invalid suh/svh signs (must be +/-1, svh may be 0 for dead rows)")
    if len(srow) != n or not np.isfinite(srow).all() or np.any(srow <= 0.0):
        raise ValueError(f"{prefix}: invalid fitq_srow")
    tr_dt, tr_sh = pool.meta(f"{prefix}.trellis")
    trel = pool.array(f"{prefix}.trellis")
    if cid == 8 and tr_dt == "U8" and tr_sh == [n, k]:
        tiles = np.ascontiguousarray(
            trel.reshape(n // 16, 16, k // 16, 16).transpose(0, 2, 1, 3)
        ).view("<u4").reshape(n // 16, k // 16, 64)
    elif tr_dt == "I16" and tr_sh == [k // 16, n // 16, words * 2]:
        trel_u32 = np.ascontiguousarray(trel, dtype="<i2").view("<u4").reshape(k // 16, n // 16, words)
        tiles = np.ascontiguousarray(trel_u32.transpose(1, 0, 2))
    elif tr_dt in ("U32", "I32") and tr_sh == [k // 16, n // 16, words]:
        trel_u32 = np.ascontiguousarray(trel).view("<u4").reshape(k // 16, n // 16, words)
        tiles = np.ascontiguousarray(trel_u32.transpose(1, 0, 2))
    else:
        raise ValueError(f"{prefix}: unexpected trellis shape={tr_sh} dtype={tr_dt} for code_id={cid}")

    suh_bits = pack_sign_bits(suh < 0.0)
    svh_bits = pack_sign_bits(svh < 0.0)
    zero_mask = (svh == 0.0)
    svh_zero_bits = pack_sign_bits(zero_mask) if np.any(zero_mask) else None
    blob = build_ftq2_slab(cid, n, k, 128, 128, srow, tiles, suh_bits, svh_bits, svh_zero_bits, flags=flags)
    return blob, cid, n, k


def _plan_ftqg_size(blob_sizes: list[int], n: int, k: int) -> tuple[int, int, list[int]]:
    count = len(blob_sizes)
    offsets = [PAGE_ALIGN]
    for sz in blob_sizes:
        offsets.append(offsets[-1] + align_up(sz, PAGE_ALIGN))
    total_raw = offsets[-1]
    for ggml_ty, b256, blk_k in ENVELOPES:
        if k % blk_k != 0:
            continue
        env_bytes = (n * k * count * b256) // 256
        if env_bytes >= total_raw:
            return ggml_ty, env_bytes, offsets
    raise ValueError(f"No GGML envelope fits FTQG group ({count}x{n}x{k}, {total_raw} B)")


def _build_ftqg_producer(pool: ShardPool, stems: dict[int, str], count: int, n: int, k: int, env_bytes: int, offsets: list[int]) -> Callable[[], bytes]:
    def produce() -> bytes:
        packed = bytearray(env_bytes)
        struct.pack_into("<4sII", packed, 0, b"FTQG", 1, count)
        struct.pack_into(f"<{count + 1}I", packed, 12, *offsets)
        for eid in range(count):
            if eid not in stems:
                continue
            blob, _cid, bn, bk = _pack_exl3_fitq_blob(pool, stems[eid], flags=0)
            if bn != n or bk != k:
                raise ValueError(f"Expert {eid} shape mismatch: ({bn},{bk}) != ({n},{k})")
            off = offsets[eid]
            if off + len(blob) > offsets[eid + 1]:
                raise ValueError(f"Expert {eid} blob grew beyond planned slot")
            packed[off:off + len(blob)] = blob
        return bytes(packed)
    return produce


def _build_nemo_plain_plan(pool: ShardPool, key: str, cfg: dict[str, Any]) -> StreamingTensorPlan:
    name = _nemo_dense_key(key)
    dt, sh = pool.meta(key)
    if name == "token_embd.weight":
        if dt != "BF16" or len(sh) != 2 or sh[1] % 32 != 0:
            raise ValueError(f"{key}: expected BF16 [V, D] with D%32==0, got {dt} {sh}")
        nbytes = (sh[0] * sh[1] // 32) * 34
        def produce_emb() -> bytes:
            raw = pool.array(key)
            out = bytearray()
            for r0 in range(0, sh[0], 1024):
                chunk = (raw[r0:r0 + 1024].astype(np.uint32) << 16).view(np.float32)
                out.extend(quantize_q8_0(chunk))
            return bytes(out)
        return StreamingTensorPlan(name, sh, GGML_TYPE_Q8_0, nbytes, produce_emb)

    # Compute exact output shape after any tiny transform
    out_sh = list(sh)
    if key.endswith(".retention_logit"):
        if len(sh) != 1:
            raise ValueError(f"{key}: expected 1D retention_logit, got {sh}")
        out_sh = [sh[0], sh[0]]
    elif key.endswith(".conv1d.weight"):
        out_sh = [math.prod(sh) // 4, 4]
    use_q8 = (len(out_sh) == 2 and out_sh[1] >= 128 and out_sh[1] % 32 == 0)
    ggml_ty = GGML_TYPE_Q8_0 if use_q8 else GGML_TYPE_F32
    nbytes = (out_sh[0] * out_sh[1] // 32) * 34 if use_q8 else math.prod(out_sh) * 4

    def produce() -> bytes:
        a = np.asarray(pool.array_f32(key), dtype=np.float32)
        if key.endswith(".read_logit"):
            a = 1.0 / (1.0 + np.exp(-a))
        elif key.endswith(".write_logit"):
            a = 2.0 / (1.0 + np.exp(-a))
        elif key.endswith(".retention_logit"):
            forget = float(cfg["wide_residual_max_forget"])
            a = np.diag(1.0 - forget / (1.0 + np.exp(a)))
        elif key.endswith(".A_log"):
            a = -np.exp(a)
        elif key.endswith(".beta_proj.weight"):
            a = _reorder_updates(a)
        elif key.endswith(".conv1d.weight"):
            a = a.reshape(-1, 4)
            q, k, v = np.split(a, (3072, 12288))
            a = np.concatenate((q, _reorder_updates(k), _reorder_updates(v)))
        if not np.isfinite(a).all():
            raise ValueError(f"{key}: non-finite values after transform")
        if use_q8:
            return quantize_q8_0(a)
        return np.ascontiguousarray(a, dtype="<f4").tobytes()

    return StreamingTensorPlan(name, out_sh, ggml_ty, nbytes, produce)


def _build_nemo_tokenizer_kvs(ckpt_dir: pathlib.Path, tcfg: dict[str, Any]) -> list[bytes]:
    tok_json = json.loads((ckpt_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab_size = int(tcfg["vocab_size"])
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    added = {int(t["id"]): t for t in tok_json.get("added_tokens", [])}
    tokens = [""] * vocab_size
    token_types = [1] * vocab_size
    scores = [0] * vocab_size
    for s, idx in vocab.items():
        if 0 <= idx < vocab_size:
            tokens[idx] = s
    for idx, info in added.items():
        if 0 <= idx < vocab_size:
            tokens[idx] = info["content"]
            token_types[idx] = 3 if info.get("special", False) else 4
    merges = [" ".join(m) if isinstance(m, list) else str(m) for m in tok_json["model"].get("merges", [])]
    kvs = [
        kv_bytes("tokenizer.ggml.model", GGUF_STRING, "gpt2"),
        kv_bytes("tokenizer.ggml.pre", GGUF_STRING, "tekken-num3"),
        kv_array("tokenizer.ggml.merges", GGUF_STRING, merges),
        kv_bytes("tokenizer.ggml.bos_token_id", GGUF_UINT32, int(tcfg.get("bos_token_id", 1))),
        kv_bytes("tokenizer.ggml.eos_token_id", GGUF_UINT32, int(tcfg.get("eos_token_id", 2))),
        kv_bytes("tokenizer.ggml.unknown_token_id", GGUF_UINT32, 0),
        kv_bytes("tokenizer.ggml.padding_token_id", GGUF_UINT32, int(tcfg.get("pad_token_id", 11))),
        kv_array("tokenizer.ggml.tokens", GGUF_STRING, tokens),
        kv_array("tokenizer.ggml.scores", GGUF_INT32, scores),
        kv_array("tokenizer.ggml.token_type", GGUF_INT32, token_types),
        kv_bytes("tokenizer.ggml.add_bos_token", GGUF_BOOL, True),
        kv_bytes("tokenizer.ggml.add_eos_token", GGUF_BOOL, False),
    ]
    tmpl = ckpt_dir / "chat_template.jinja"
    if tmpl.is_file():
        kvs.append(kv_bytes("tokenizer.chat_template", GGUF_STRING, tmpl.read_text(encoding="utf-8")))
    return kvs


def _build_nemo_arch_kvs(tcfg: dict[str, Any], *, include_mtp: bool) -> list[bytes]:
    n_layer = int(tcfg["num_hidden_layers"])
    pat = tcfg["hybrid_layer_pattern"]
    d_ff = int(tcfg["intermediate_size"])
    n_kv = int(tcfg["num_key_value_heads"])
    d_exp = int(tcfg["moe_expert_hidden_dim"])
    ff_arr: list[int] = []
    kv_arr: list[int] = []
    exp_arr: list[int] = []
    # Hybrid pattern uses pairs per layer: 'M-' (DeltaNet+Dense), '*E' (Attn+MoE), 'EM' etc.
    if len(pat) != 2 * n_layer:
        raise ValueError(f"Unexpected hybrid_layer_pattern len={len(pat)} for n_layer={n_layer}")
    for l in range(n_layer):
        attn_c, ffn_c = pat[2 * l], pat[2 * l + 1]
        kv_arr.append(n_kv if attn_c == "*" else 0)
        ff_arr.append(d_ff if ffn_c == "-" else 0)
        exp_arr.append(d_exp if ffn_c == "E" else 0)
    if include_mtp:
        kv_arr.append(n_kv)
        ff_arr.append(0)
        exp_arr.append(d_exp)
    kvs = [
        kv_bytes("general.architecture", GGUF_STRING, "nemochonk"),
        kv_bytes("nemochonk.block_count", GGUF_UINT32, n_layer + (1 if include_mtp else 0)),
        kv_bytes("nemochonk.context_length", GGUF_UINT32, int(tcfg.get("max_position_embeddings", 1048576))),
        kv_bytes("nemochonk.embedding_length", GGUF_UINT32, int(tcfg["hidden_size"])),
        kv_array("nemochonk.feed_forward_length", GGUF_INT32, ff_arr),
        kv_bytes("nemochonk.attention.head_count", GGUF_UINT32, int(tcfg["num_attention_heads"])),
        kv_array("nemochonk.attention.head_count_kv", GGUF_INT32, kv_arr),
        kv_bytes("nemochonk.rope.freq_base", GGUF_FLOAT32, 10000.0),
        kv_bytes("nemochonk.attention.layer_norm_rms_epsilon", GGUF_FLOAT32, float(tcfg["rms_norm_eps"])),
        kv_bytes("nemochonk.attention.key_length", GGUF_UINT32, int(tcfg["head_dim"])),
        kv_bytes("nemochonk.attention.value_length", GGUF_UINT32, int(tcfg["head_dim"])),
        kv_bytes("nemochonk.expert_count", GGUF_UINT32, int(tcfg["moe_num_experts"])),
        kv_bytes("nemochonk.expert_used_count", GGUF_UINT32, int(tcfg["moe_num_experts_per_tok"])),
        kv_bytes("nemochonk.expert_shared_count", GGUF_UINT32, int(tcfg["moe_num_shared_experts"])),
        kv_array("nemochonk.expert_feed_forward_length", GGUF_INT32, exp_arr),
        kv_bytes("nemochonk.expert_weights_scale", GGUF_FLOAT32, float(tcfg["moe_routed_scale"])),
        kv_bytes("nemochonk.expert_weights_norm", GGUF_BOOL, True),
        kv_bytes("nemochonk.expert_gating_func", GGUF_UINT32, 2),
        kv_bytes("nemochonk.moe_latent_size", GGUF_UINT32, int(tcfg["moe_expert_latent_dim"])),
        kv_bytes("nemochonk.attention.indexer.head_count", GGUF_UINT32, int(tcfg["dsa_n_heads"])),
        kv_bytes("nemochonk.attention.indexer.key_length", GGUF_UINT32, int(tcfg["dsa_head_dim"])),
        kv_bytes("nemochonk.attention.indexer.top_k", GGUF_UINT32, int(tcfg["dsa_topk"])),
        kv_bytes("nemochonk.attention.layer_norm_epsilon", GGUF_FLOAT32, float(tcfg["dsa_norm_eps"])),
        kv_bytes("nemochonk.ssm.conv_kernel", GGUF_UINT32, int(tcfg["gdp_conv_kernel_size"])),
        kv_bytes("nemochonk.ssm.group_count", GGUF_UINT32, int(tcfg["gdp_n_qk_heads"])),
        kv_bytes("nemochonk.ssm.state_size", GGUF_UINT32, int(tcfg["gdp_qk_head_dim"])),
        kv_bytes("nemochonk.ssm.time_step_rank", GGUF_UINT32, int(tcfg["gdp_n_v_heads"])),
        kv_bytes("nemochonk.ssm.inner_size", GGUF_UINT32, int(tcfg["gdp_n_v_heads"]) * int(tcfg["gdp_v_head_dim"])),
        kv_bytes("nemochonk.router_bias_space", GGUF_STRING, str(tcfg.get("moe_router_bias_space", "score"))),
        kv_bytes("nemochonk.hyper_connection.count", GGUF_UINT32, int(tcfg["wide_residual_num_streams"])),
        kv_bytes("nemochonk.vocab_size", GGUF_UINT32, int(tcfg["vocab_size"])),
    ]
    if include_mtp:
        kvs.append(kv_bytes("nemochonk.nextn_predict_layers", GGUF_UINT32, 1))
    return kvs


def import_exl3_fitq(
    ckpt_dir: pathlib.Path,
    out_gguf: pathlib.Path,
    receipt_path: pathlib.Path,
    *,
    template_gguf: pathlib.Path | None = None,
    include_mtp: bool = True,
    mtp_overlay: pathlib.Path | None = None,
    skip_overlay_sha256: bool = False,
    allow_sparse_experts: bool = False,
    embed_bf16: pathlib.Path | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    qcfg_path = ckpt_dir / "quantization_config.json"
    if not qcfg_path.is_file():
        raise FileNotFoundError(f"Missing quantization_config.json in {ckpt_dir}")
    cfg_raw = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw)
    if tcfg.get("model_type") in ("gemma4_unified_text", "gemma4_text", "gemma4"):
        return import_exl3_fitq_gemma4(
            ckpt_dir,
            out_gguf,
            receipt_path,
            template_gguf=template_gguf,
            embed_bf16=embed_bf16,
        )
    if tcfg.get("model_type") not in ("nemochonk_text", "nemochonk"):
        raise ValueError(f"exl3_fitq supports nemochonk and dense gemma4, got model_type={tcfg.get('model_type')!r}")

    pool = ShardPool(ckpt_dir)
    overlay_sf: SafetensorsShard | None = None
    overlay_sha256: str | None = None
    try:
        wm = pool.weight_map
        text_keys = {k for k in wm if k.startswith(("model.language_model.", "model.layers.", "lm_head."))}
        prefixes = sorted(k[:-5] for k in text_keys if k.endswith(".fitq"))
        if not prefixes:
            raise ValueError(f"No FITQ tensors (*.fitq) found under text scope in {ckpt_dir}")

        fitq_keys = {f"{p}.{s}" for p in prefixes for s in ("fitq", "trellis", "suh", "svh", "fitq_srow")}
        groups: dict[tuple[int, str], dict[int, str]] = {}
        dense_prefixes: list[str] = []
        hist: dict[str, int] = {}
        plans: list[StreamingTensorPlan] = []

        # Pass 1: validate every FITQ tensor metadata & compute exact sizes
        expert_meta: dict[tuple[int, str], tuple[int, int, list[int]]] = {}
        for p in prefixes:
            cid, n, k, words, has_zero = _inspect_exl3_fitq_meta(pool, p)
            hist[str(cid)] = hist.get(str(cid), 0) + 1
            resolved = _native_expert_key(p)
            if resolved is not None:
                layer, role, eid = resolved
                groups.setdefault((layer, role), {})[eid] = p
                sz = ftq2_slab_size(n, k, words, True, True, has_zero)
                prev = expert_meta.get((layer, role))
                if prev is None:
                    expert_meta[(layer, role)] = (n, k, [])
                elif (prev[0], prev[1]) != (n, k):
                    raise ValueError(f"Layer {layer} {role}: inconsistent expert dims {(n,k)} != {(prev[0],prev[1])}")
            else:
                dense_prefixes.append(p)
                sz = ftq2_slab_size(n, k, words, True, True, has_zero)
                ggml_ty, env_len = pick_envelope(n, k, sz)
                flags = FITQ2_FLAG_REORDER_DELTANET_24X3 if (
                    p.endswith(("mixer.k_proj", "mixer.v_proj")) and n in (9216, 4608)
                ) else 0
                dst_name = _nemo_dense_key(p + ".weight")

                def make_dense_prod(pfx: str = p, fl: int = flags, el: int = env_len) -> Callable[[], bytes]:
                    def prod() -> bytes:
                        blob, _c, _n, _k = _pack_exl3_fitq_blob(pool, pfx, flags=fl)
                        return blob + b"\x00" * (el - len(blob))
                    return prod

                plans.append(StreamingTensorPlan(dst_name, [n, k], ggml_ty, env_len, make_dense_prod()))

        if not allow_sparse_experts and (len(groups) != 56 or len({l for l, _ in groups}) != 28):
            raise ValueError(f"Expected 28 MoE layers x 2 projections = 56 groups, got {len(groups)}")

        for (layer, role), stems in sorted(groups.items()):
            n, k, _ = expert_meta[(layer, role)]
            count = max(stems) + 1
            if not allow_sparse_experts and set(stems) != set(range(512)):
                raise ValueError(f"Layer {layer} {role}: incomplete experts ({len(stems)}/512)")
            blob_sizes: list[int] = []
            for eid in range(count):
                if eid in stems:
                    _cid, en, ek, words, has_zero = _inspect_exl3_fitq_meta(pool, stems[eid])
                    if (en, ek) != (n, k):
                        raise ValueError(f"Expert {layer}/{role}/{eid}: dim mismatch")
                    blob_sizes.append(ftq2_slab_size(en, ek, words, True, True, has_zero))
                else:
                    blob_sizes.append(PAGE_ALIGN)
            ggml_ty, env_bytes, offsets = _plan_ftqg_size(blob_sizes, n, k)
            plans.append(
                StreamingTensorPlan(
                    f"blk.{layer}.ffn_{role}_exps.weight",
                    [count, n, k],
                    ggml_ty,
                    env_bytes,
                    _build_ftqg_producer(pool, stems, count, n, k, env_bytes, offsets),
                )
            )

        # Plain (non-FITQ) text tensors
        for k in sorted(text_keys - fitq_keys):
            plans.append(_build_nemo_plain_plan(pool, k, tcfg))

        # Optional native blk.40 MTP head with SHA-256-verified s125 BF16 overlay
        has_mtp_in_ckpt = "mtp.fc.weight" in wm or mtp_overlay is not None
        do_mtp = bool(include_mtp and has_mtp_in_ckpt)
        overlay_map: dict[str, str] = {}
        if do_mtp:
            ov_path = mtp_overlay
            if ov_path is None:
                cand = ckpt_dir / "mtp-s125-bf16-overlay.safetensors"
                if cand.is_file():
                    ov_path = cand
            if ov_path is not None:
                if not ov_path.is_file():
                    raise FileNotFoundError(f"Missing MTP overlay: {ov_path}")
                overlay_sha256 = sha256_file(ov_path)
                if not skip_overlay_sha256 and overlay_sha256 != DEFAULT_S125_SHA256:
                    raise ValueError(f"MTP overlay SHA-256 mismatch: {overlay_sha256} != {DEFAULT_S125_SHA256}")
                overlay_sf = SafetensorsShard(ov_path)
                ov_keys = set(overlay_sf.keys())
                for s125_k, hf_k in S125_TO_HF_OVERLAY.items():
                    pick = hf_k if hf_k in ov_keys else s125_k
                    if pick not in ov_keys:
                        raise KeyError(f"Overlay missing {hf_k} / {s125_k}")
                    overlay_map[hf_k] = pick

            for role, proj in (("up", "w1"), ("down", "w2")):
                pat = re.compile(rf"^mtp\.layers\.0\.ffn\.experts\.(\d+)\.{proj}\.fitq$")
                stems: dict[int, str] = {}
                dims_seen: set[tuple[int, int]] = set()
                for k in wm:
                    m = pat.match(k)
                    if m:
                        eid = int(m.group(1))
                        pfx = k[:-5]
                        cid, en, ek, _w, _z = _inspect_exl3_fitq_meta(pool, pfx)
                        hist[str(cid)] = hist.get(str(cid), 0) + 1
                        stems[eid] = pfx
                        dims_seen.add((en, ek))
                if not allow_sparse_experts and set(stems) != set(range(512)):
                    raise ValueError(f"MTP blk.40 {role}: incomplete experts ({len(stems)}/512)")
                if len(dims_seen) != 1:
                    raise ValueError(f"MTP blk.40 {role}: inconsistent dims {dims_seen}")
                n, k = next(iter(dims_seen))
                count = max(stems) + 1
                blob_sizes = []
                for eid in range(count):
                    if eid in stems:
                        _cid, en, ek, words, has_zero = _inspect_exl3_fitq_meta(pool, stems[eid])
                        blob_sizes.append(ftq2_slab_size(en, ek, words, True, True, has_zero))
                    else:
                        blob_sizes.append(PAGE_ALIGN)
                ggml_ty, env_bytes, offsets = _plan_ftqg_size(blob_sizes, n, k)
                plans.append(
                    StreamingTensorPlan(
                        f"blk.40.ffn_{role}_exps.weight",
                        [count, n, k],
                        ggml_ty,
                        env_bytes,
                        _build_ftqg_producer(pool, stems, count, n, k, env_bytes, offsets),
                    )
                )

            for hf_k, (dst_name, codec) in sorted(MTP_DENSE_SPECS.items()):
                if overlay_sf is not None and hf_k in overlay_map:
                    ov_k = overlay_map[hf_k]
                    _dt, sh, _, _ = overlay_sf.meta(ov_k)
                    def make_ov(src_k: str = ov_k, cd: str = codec) -> Callable[[], bytes]:
                        def prod() -> bytes:
                            a = overlay_sf.array_f32(src_k)
                            if not np.isfinite(a).all():
                                raise ValueError(f"Overlay {src_k}: non-finite values")
                            return quantize_q8_0(a) if cd == "Q8_0" else np.ascontiguousarray(a, dtype="<f4").tobytes()
                        return prod
                    ggml_ty = GGML_TYPE_Q8_0 if codec == "Q8_0" else GGML_TYPE_F32
                    nbytes = (sh[0] * sh[1] // 32) * 34 if codec == "Q8_0" else math.prod(sh) * 4
                    plans.append(StreamingTensorPlan(dst_name, sh, ggml_ty, nbytes, make_ov()))
                else:
                    if not pool.has(hf_k):
                        raise KeyError(f"Missing MTP tensor {hf_k!r}")
                    _dt, sh = pool.meta(hf_k)
                    def make_m(src_k: str = hf_k, cd: str = codec) -> Callable[[], bytes]:
                        def prod() -> bytes:
                            a = pool.array_f32(src_k)
                            if not np.isfinite(a).all():
                                raise ValueError(f"MTP {src_k}: non-finite values")
                            return quantize_q8_0(a) if cd == "Q8_0" else np.ascontiguousarray(a, dtype="<f4").tobytes()
                        return prod
                    ggml_ty = GGML_TYPE_Q8_0 if codec == "Q8_0" else GGML_TYPE_F32
                    nbytes = (sh[0] * sh[1] // 32) * 34 if codec == "Q8_0" else math.prod(sh) * 4
                    plans.append(StreamingTensorPlan(dst_name, sh, ggml_ty, nbytes, make_m()))

        # Build GGUF metadata
        kv_entries = [
            kv_bytes("general.alignment", GGUF_UINT32, PAGE_ALIGN),
            kv_bytes("general.name", GGUF_STRING, out_gguf.name),
            kv_bytes("snap.fitq2.version", GGUF_UINT32, 2),
            kv_bytes("snap.fitq2.swizzle", GGUF_STRING, "oryon_nt_kt_v1"),
            kv_bytes("snap.fitq2.group_offsets", GGUF_UINT32, 1),
            kv_bytes("snap.fitq2.dense_native", GGUF_UINT32, 1),
            kv_bytes("snap.fitq2.mtp_s125", GGUF_UINT32, 1 if do_mtp else 0),
            kv_bytes("snap.fitq2.code_histogram", GGUF_STRING, json.dumps(hist, separators=(",", ":"))),
        ]
        if template_gguf is not None:
            tmpl_kvs, tmpl_layout = read_template_meta(template_gguf, include_mtp=do_mtp)
            kv_entries.extend(tmpl_kvs)
            if do_mtp:
                kv_entries.append(kv_bytes("nemochonk.nextn_predict_layers", GGUF_UINT32, 1))
            got = {p.name: p.shape_c for p in plans}
            bad = [n for n, s in got.items() if n in tmpl_layout and tmpl_layout[n] != s]
            extra = [n for n in got if n not in tmpl_layout and not n.startswith("blk.40.")]
            missing = set(tmpl_layout) - set(got)
            if bad or extra or (missing and not allow_sparse_experts):
                raise ValueError(f"Template geometry mismatch: bad={bad[:5]} extra={extra[:5]} missing={sorted(missing)[:5]}")
        else:
            kv_entries.extend(_build_nemo_arch_kvs(tcfg, include_mtp=do_mtp))
            kv_entries.extend(_build_nemo_tokenizer_kvs(ckpt_dir, tcfg))

        # Pass 2: stream write atomically
        out_bytes, out_sha256 = write_gguf_streaming(out_gguf, kv_entries, plans, alignment=PAGE_ALIGN)
        receipt = {
            "format": "misfit-fitq2-import/1",
            "source_format": "exl3_fitq",
            "arch": "nemochonk",
            "native_dense": True,
            "include_mtp": do_mtp,
            "mtp_overlay_sha256": overlay_sha256,
            "out_gguf": str(out_gguf.name),
            "out_gguf_bytes": out_bytes,
            "out_gguf_sha256": out_sha256,
            "n_tensors": len(plans),
            "fitq_tensors": len(prefixes) + (1024 if do_mtp else 0),
            "code_histogram": hist,
            "elapsed_s": round(time.time() - t0, 2),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt
    finally:
        if overlay_sf is not None:
            overlay_sf.close()
        pool.close()


# ── Format 1b: exl3_fitq dense Gemma 4 (12B Unified / 31B) ────────────────────
#
# Trellis-coded token embedding decoder (`_exl3_mul1_codebook`, `_exl3_unpack_rings`,
# `_exl3_hadamard_256`, `_decode_exl3_embed_chunk`) ported to pure NumPy from:
#   turboderp-org/exllamav3, exllamav3/modules/quant/exl3_lib/ngram_codec.py
#   commit a7c9ade2940f58281d77a556699ccb3c1bfe8454
#   MIT License, Copyright (c) 2025 Turboderp.

_EXL3_EMB_GROUP_DIM = 256
_EXL3_MUL1 = 0x83DCD12D

_GEMMA4_FITQ_MAP = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
}

_GEMMA4_NORM_MAP = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "post_attention_norm.weight",
    "pre_feedforward_layernorm.weight": "ffn_norm.weight",
    "post_feedforward_layernorm.weight": "post_ffw_norm.weight",
    "layer_scalar": "layer_output_scale.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
}


def _exl3_mul1_codebook() -> np.ndarray:
    """All 65,536 decoded mul1 codebook entries (matches exllamav3 ngram_codec.mul1_codebook)."""
    s = np.arange(65536, dtype=np.uint64)
    prod = (s * np.uint64(_EXL3_MUL1)) & np.uint64(0xFFFFFFFF)
    bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    h = (np.uint64(1024) + bsum).astype(np.float32)
    k_inv = np.uint16(0x1EEE).view(np.float16).astype(np.float32)
    k_bias = np.uint16(0xC931).view(np.float16).astype(np.float32)
    return (h * k_inv + k_bias).astype(np.float16).astype(np.float32)


def _exl3_hadamard_256(x: np.ndarray) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform over the last dim (size 256), butterfly order."""
    n = _EXL3_EMB_GROUP_DIM
    y = x.reshape(-1, n).astype(np.float32, copy=True)
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = np.stack((a + b, a - b), axis=2).reshape(-1, n)
        h *= 2
    y *= np.float32(n ** -0.5)
    return y


def _decode_exl3_embed_chunk(
    packed_i16: np.ndarray,
    signs_f32: np.ndarray,
    codebook: np.ndarray,
    hidden_size: int,
) -> np.ndarray:
    """Decode [rows, groups * (1 + 16*K)] int16 rings -> [rows, hidden_size] float32."""
    rows, row_words = packed_i16.shape
    groups = signs_f32.shape[0]
    if signs_f32.shape[1] != _EXL3_EMB_GROUP_DIM:
        raise ValueError(f"embed_tokens.signs expected width 256, got {signs_f32.shape}")
    if row_words % groups != 0 or groups * _EXL3_EMB_GROUP_DIM < hidden_size:
        raise ValueError(f"embed_tokens.trellis shape {packed_i16.shape} incompatible with groups={groups}, d={hidden_size}")
    w_per_g = row_words // groups
    if (w_per_g - 1) % 16 != 0:
        raise ValueError(f"embed_tokens ring words {w_per_g} not 1 + 16*K")
    k_bits = (w_per_g - 1) // 16
    if k_bits <= 0 or k_bits > 16:
        raise ValueError(f"embed_tokens invalid ring bit rate K={k_bits}")

    rings = np.ascontiguousarray(packed_i16, dtype="<i2").reshape(rows * groups, w_per_g)
    scales = rings[:, 0].view("<f2").astype(np.float32)
    stream = rings[:, 1:].view("<u2").astype(np.int64)
    words = w_per_g - 1
    bit = np.arange(_EXL3_EMB_GROUP_DIM, dtype=np.int64) * k_bits
    window = stream[:, bit >> 4] | (stream[:, ((bit >> 4) + 1) % words] << 16)
    symbols = (window >> (bit & 15)) & ((1 << k_bits) - 1)
    states = np.zeros_like(symbols)
    for j in range((15 + k_bits) // k_bits):
        states |= np.roll(symbols, j, axis=1) << (j * k_bits)
    states &= 0xFFFF

    out = codebook[states] * scales[:, None]
    out = _exl3_hadamard_256(out).reshape(rows, groups, _EXL3_EMB_GROUP_DIM)
    out *= signs_f32[None, :, :]
    return out.reshape(rows, groups * _EXL3_EMB_GROUP_DIM)[:, :hidden_size]


def _build_gemma4_arch_kvs(tcfg: dict[str, Any]) -> list[bytes]:
    n_layer = int(tcfg["num_hidden_layers"])
    layer_types = tcfg.get("layer_types")
    if not isinstance(layer_types, list) or len(layer_types) != n_layer:
        raise ValueError(f"gemma4: expected layer_types list of len {n_layer}, got {type(layer_types)}")
    swa_flags = [lt == "sliding_attention" for lt in layer_types]
    if not all(lt in ("sliding_attention", "full_attention") for lt in layer_types):
        raise ValueError(f"gemma4: unexpected layer_types entries: {sorted(set(layer_types))}")
    n_kv_swa = int(tcfg["num_key_value_heads"])
    n_kv_full = int(tcfg.get("num_global_key_value_heads", n_kv_swa))
    kv_arr = [n_kv_swa if is_swa else n_kv_full for is_swa in swa_flags]
    hd_swa = int(tcfg["head_dim"])
    hd_full = int(tcfg.get("global_head_dim", hd_swa))
    rp = tcfg.get("rope_parameters", {})
    full_theta = float(rp.get("full_attention", {}).get("rope_theta", tcfg.get("rope_theta", 1000000.0)))
    swa_theta = float(rp.get("sliding_attention", {}).get("rope_theta", 10000.0))
    return [
        kv_bytes("general.architecture", GGUF_STRING, "gemma4"),
        kv_bytes("gemma4.block_count", GGUF_UINT32, n_layer),
        kv_bytes("gemma4.context_length", GGUF_UINT32, int(tcfg.get("max_position_embeddings", 262144))),
        kv_bytes("gemma4.embedding_length", GGUF_UINT32, int(tcfg["hidden_size"])),
        kv_bytes("gemma4.feed_forward_length", GGUF_UINT32, int(tcfg["intermediate_size"])),
        kv_bytes("gemma4.attention.head_count", GGUF_UINT32, int(tcfg["num_attention_heads"])),
        kv_array("gemma4.attention.head_count_kv", GGUF_INT32, kv_arr),
        kv_bytes("gemma4.rope.freq_base", GGUF_FLOAT32, full_theta),
        kv_bytes("gemma4.rope.freq_base_swa", GGUF_FLOAT32, swa_theta),
        kv_bytes("gemma4.attention.layer_norm_rms_epsilon", GGUF_FLOAT32, float(tcfg["rms_norm_eps"])),
        kv_bytes("gemma4.attention.key_length", GGUF_UINT32, hd_full),
        kv_bytes("gemma4.attention.value_length", GGUF_UINT32, hd_full),
        kv_bytes("gemma4.attention.key_length_swa", GGUF_UINT32, hd_swa),
        kv_bytes("gemma4.attention.value_length_swa", GGUF_UINT32, hd_swa),
        kv_bytes("gemma4.rope.dimension_count", GGUF_UINT32, hd_full),
        kv_bytes("gemma4.rope.dimension_count_swa", GGUF_UINT32, hd_swa),
        kv_bytes("gemma4.final_logit_softcapping", GGUF_FLOAT32, float(tcfg.get("final_logit_softcapping", 0.0))),
        kv_bytes("gemma4.attention.sliding_window", GGUF_UINT32, int(tcfg["sliding_window"])),
        kv_bytes("gemma4.attention.shared_kv_layers", GGUF_UINT32, int(tcfg.get("num_kv_shared_layers", 0))),
        kv_bytes(
            "gemma4.embedding_length_per_layer_input",
            GGUF_UINT32,
            int(tcfg.get("hidden_size_per_layer_input", 0)),
        ),
        kv_array("gemma4.attention.sliding_window_pattern", GGUF_BOOL, swa_flags),
    ]


def _build_gemma4_tokenizer_kvs(ckpt_dir: pathlib.Path, tcfg: dict[str, Any]) -> list[bytes]:
    tok_json = json.loads((ckpt_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab_size = int(tcfg["vocab_size"])
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    added = {int(t["id"]): t for t in tok_json.get("added_tokens", [])}
    unk_id = int(tcfg.get("unk_token_id", vocab.get("<unk>", 3)))
    tokens = [""] * vocab_size
    token_types = [1] * vocab_size
    scores = [0.0] * vocab_size
    byte_re = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
    for s, idx in vocab.items():
        if 0 <= idx < vocab_size:
            tokens[idx] = s
            if byte_re.match(s):
                token_types[idx] = 6
    if 0 <= unk_id < vocab_size:
        token_types[unk_id] = 2
    for idx, info in added.items():
        if 0 <= idx < vocab_size:
            tokens[idx] = info["content"]
            if idx != unk_id:
                token_types[idx] = 3 if info.get("special", False) else 4
    merges = [" ".join(m) if isinstance(m, list) else str(m) for m in tok_json["model"].get("merges", [])]
    kvs = [
        kv_bytes("tokenizer.ggml.model", GGUF_STRING, "gemma4"),
        kv_array("tokenizer.ggml.tokens", GGUF_STRING, tokens),
        kv_array("tokenizer.ggml.scores", GGUF_FLOAT32, scores),
        kv_array("tokenizer.ggml.token_type", GGUF_INT32, token_types),
        kv_array("tokenizer.ggml.merges", GGUF_STRING, merges),
        kv_bytes("tokenizer.ggml.bos_token_id", GGUF_UINT32, int(tcfg.get("bos_token_id", 2))),
        kv_bytes("tokenizer.ggml.eos_token_id", GGUF_UINT32, int(tcfg.get("eos_token_id", 1))),
        kv_bytes("tokenizer.ggml.unknown_token_id", GGUF_UINT32, unk_id),
        kv_bytes("tokenizer.ggml.padding_token_id", GGUF_UINT32, int(tcfg.get("pad_token_id", 0))),
        kv_bytes("tokenizer.ggml.mask_token_id", GGUF_UINT32, int(vocab.get("<mask>", 4))),
        kv_bytes("tokenizer.ggml.add_space_prefix", GGUF_BOOL, False),
        kv_bytes("tokenizer.ggml.add_bos_token", GGUF_BOOL, True),
    ]
    tmpl = ckpt_dir / "chat_template.jinja"
    if tmpl.is_file():
        kvs.append(kv_bytes("tokenizer.chat_template", GGUF_STRING, tmpl.read_text(encoding="utf-8")))
    return kvs


def import_exl3_fitq_gemma4(
    ckpt_dir: pathlib.Path,
    out_gguf: pathlib.Path,
    receipt_path: pathlib.Path,
    *,
    template_gguf: pathlib.Path | None = None,
    embed_bf16: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Stream-import dense Gemma 4 exl3_fitq safetensors (12B Unified / 31B) into a compact FTQ2 GGUF."""
    t0 = time.time()
    cfg_raw = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg_raw.get("text_config", cfg_raw)
    if bool(tcfg.get("enable_moe_block", False)):
        raise ValueError("gemma4 exl3_fitq importer currently supports dense checkpoints (enable_moe_block=false)")
    if int(tcfg.get("num_kv_shared_layers", 0)) != 0 or int(tcfg.get("hidden_size_per_layer_input", 0)) != 0:
        raise ValueError("gemma4 shared KV layers / per-layer embeddings (E2B, E4B) are not supported")

    n_layer = int(tcfg["num_hidden_layers"])
    d_model = int(tcfg["hidden_size"])
    n_vocab = int(tcfg["vocab_size"])
    if d_model % 32 != 0:
        raise ValueError(f"gemma4 hidden_size {d_model} must be divisible by 32")

    pool = ShardPool(ckpt_dir)
    emb_override_sf: SafetensorsShard | None = None
    try:
        wm = pool.weight_map
        text_keys = {k for k in wm if k.startswith(("model.language_model.", "model.layers.", "lm_head."))}
        fitq_prefixes = sorted(k[:-5] for k in text_keys if k.endswith(".fitq"))
        if not fitq_prefixes:
            raise ValueError(f"No FITQ tensors (*.fitq) found under text scope in {ckpt_dir}")

        plans: list[StreamingTensorPlan] = []
        hist: dict[str, int] = {}
        consumed_keys: set[str] = set()

        def strip_lm_prefix(k: str) -> str:
            if k.startswith("model.language_model."):
                return k[len("model.language_model."):]
            if k.startswith("model."):
                return k[len("model."):]
            return k

        # 1. FITQ2 linear layers + optional separate lm_head
        for p in fitq_prefixes:
            cid, n, k, words, has_zero = _inspect_exl3_fitq_meta(pool, p)
            hist[str(cid)] = hist.get(str(cid), 0) + 1
            for sfx in ("fitq", "trellis", "suh", "svh", "fitq_srow"):
                consumed_keys.add(f"{p}.{sfx}")
            if p == "lm_head":
                dst_name = "output.weight"
            else:
                rel = strip_lm_prefix(p)
                m = re.match(r"^layers\.(\d+)\.(.+)$", rel)
                if not m:
                    raise ValueError(f"Unexpected gemma4 FITQ tensor prefix: {p!r}")
                li, sub = int(m.group(1)), m.group(2)
                if sub not in _GEMMA4_FITQ_MAP:
                    raise ValueError(f"Unexpected gemma4 FITQ projection {sub!r} at layer {li}")
                dst_name = f"blk.{li}.{_GEMMA4_FITQ_MAP[sub]}"
            sz = ftq2_slab_size(n, k, words, True, True, has_zero)
            ggml_ty, env_len = pick_envelope(n, k, sz)

            def make_dense_prod(pfx: str = p, el: int = env_len) -> Callable[[], bytes]:
                def prod() -> bytes:
                    blob, _c, _n, _k = _pack_exl3_fitq_blob(pool, pfx, flags=0)
                    return blob + b"\x00" * (el - len(blob))
                return prod

            plans.append(StreamingTensorPlan(dst_name, [n, k], ggml_ty, env_len, make_dense_prod()))

        # 2. Token embeddings (optional BF16 override, plain embed_tokens.weight, or EXL3 trellis+signs)
        emb_source = "none"
        emb_nbytes = (n_vocab * d_model // 32) * 34
        if embed_bf16 is not None:
            emb_override_sf = SafetensorsShard(embed_bf16)
            cand_keys = [k for k in emb_override_sf.keys() if "embed" in k or k == "weight"]
            if not cand_keys:
                raise ValueError(f"No embedding tensor found in override {embed_bf16}")
            ekey = cand_keys[0]
            dt, sh, _, _ = emb_override_sf.meta(ekey)
            if sh != [n_vocab, d_model] or dt not in ("BF16", "F16", "F32"):
                raise ValueError(f"Override embedding {ekey}: expected [{n_vocab}, {d_model}] BF16/F16/F32, got {dt} {sh}")
            emb_source = f"override:{embed_bf16.name}"

            def produce_emb_override(sf: SafetensorsShard = emb_override_sf, kname: str = ekey, edt: str = dt) -> bytes:
                raw = sf.array(kname)
                out = bytearray()
                for r0 in range(0, n_vocab, 2048):
                    sl = raw[r0:r0 + 2048]
                    if edt == "BF16":
                        chunk = (sl.astype(np.uint32) << 16).view(np.float32)
                    else:
                        chunk = sl.astype(np.float32)
                    out.extend(quantize_q8_0(chunk))
                return bytes(out)

            plans.append(StreamingTensorPlan("token_embd.weight", [n_vocab, d_model], GGML_TYPE_Q8_0, emb_nbytes, produce_emb_override))
            for k in list(text_keys):
                if strip_lm_prefix(k) in ("embed_tokens.weight", "embed_tokens.trellis", "embed_tokens.signs"):
                    consumed_keys.add(k)
        else:
            trel_key = next((k for k in text_keys if strip_lm_prefix(k) == "embed_tokens.trellis"), None)
            signs_key = next((k for k in text_keys if strip_lm_prefix(k) == "embed_tokens.signs"), None)
            plain_key = next((k for k in text_keys if strip_lm_prefix(k) == "embed_tokens.weight"), None)
            if trel_key is not None and signs_key is not None:
                tdt, tsh = pool.meta(trel_key)
                sdt, ssh = pool.meta(signs_key)
                if tdt != "I16" or tsh[0] != n_vocab:
                    raise ValueError(f"{trel_key}: expected I16 [{n_vocab}, *], got {tdt} {tsh}")
                if sdt not in ("F16", "BF16", "F32") or len(ssh) != 2 or ssh[1] != _EXL3_EMB_GROUP_DIM:
                    raise ValueError(f"{signs_key}: expected [groups, 256], got {sdt} {ssh}")
                consumed_keys.add(trel_key)
                consumed_keys.add(signs_key)
                emb_source = "exl3_mul1_trellis"

                def produce_emb_trellis(tk: str = trel_key, sk: str = signs_key) -> bytes:
                    cb = _exl3_mul1_codebook()
                    signs = np.asarray(pool.array_f32(sk), dtype=np.float32)
                    trel = pool.array(tk)
                    try:
                        out = bytearray()
                        for r0 in range(0, n_vocab, 2048):
                            chunk = _decode_exl3_embed_chunk(trel[r0:r0 + 2048], signs, cb, d_model)
                            if not np.isfinite(chunk).all():
                                raise ValueError(f"{tk}: non-finite decoded embedding values at rows {r0}..{r0 + 2048}")
                            out.extend(quantize_q8_0(chunk))
                        return bytes(out)
                    finally:
                        del trel

                plans.append(StreamingTensorPlan("token_embd.weight", [n_vocab, d_model], GGML_TYPE_Q8_0, emb_nbytes, produce_emb_trellis))
            elif plain_key is not None:
                dt, sh = pool.meta(plain_key)
                if sh != [n_vocab, d_model] or dt not in ("BF16", "F16", "F32"):
                    raise ValueError(f"{plain_key}: expected [{n_vocab}, {d_model}] BF16/F16/F32, got {dt} {sh}")
                consumed_keys.add(plain_key)
                emb_source = f"plain_{dt}"

                def produce_emb_plain(pk: str = plain_key, pdt: str = dt) -> bytes:
                    raw = pool.array(pk)
                    out = bytearray()
                    for r0 in range(0, n_vocab, 2048):
                        sl = raw[r0:r0 + 2048]
                        chunk = (sl.astype(np.uint32) << 16).view(np.float32) if pdt == "BF16" else sl.astype(np.float32)
                        out.extend(quantize_q8_0(chunk))
                    return bytes(out)

                plans.append(StreamingTensorPlan("token_embd.weight", [n_vocab, d_model], GGML_TYPE_Q8_0, emb_nbytes, produce_emb_plain))
            else:
                raise ValueError(f"Missing embed_tokens in {ckpt_dir} (expected trellis+signs, weight, or --embed-bf16)")

        # 3. Remaining plain text tensors (norms, layer_scalar, optional plain lm_head.weight)
        for k in sorted(text_keys - consumed_keys):
            rel = strip_lm_prefix(k)
            if rel == "norm.weight":
                dst_name = "output_norm.weight"
            elif rel == "lm_head.weight":
                dst_name = "output.weight"
            else:
                m = re.match(r"^layers\.(\d+)\.(.+)$", rel)
                if not m:
                    raise ValueError(f"Unexpected gemma4 text tensor: {k!r}")
                li, sub = int(m.group(1)), m.group(2)
                if sub not in _GEMMA4_NORM_MAP:
                    raise ValueError(f"Unexpected gemma4 layer tensor {sub!r} at layer {li}")
                dst_name = f"blk.{li}.{_GEMMA4_NORM_MAP[sub]}"
            dt, sh = pool.meta(k)
            if dst_name == "output.weight":
                if sh != [n_vocab, d_model] or dt not in ("BF16", "F16", "F32"):
                    raise ValueError(f"{k}: expected [{n_vocab}, {d_model}], got {dt} {sh}")
                nbytes = (n_vocab * d_model // 32) * 34

                def produce_head_plain(hk: str = k, hdt: str = dt) -> bytes:
                    raw = pool.array(hk)
                    out = bytearray()
                    for r0 in range(0, n_vocab, 2048):
                        sl = raw[r0:r0 + 2048]
                        chunk = (sl.astype(np.uint32) << 16).view(np.float32) if hdt == "BF16" else sl.astype(np.float32)
                        out.extend(quantize_q8_0(chunk))
                    return bytes(out)

                plans.append(StreamingTensorPlan(dst_name, sh, GGML_TYPE_Q8_0, nbytes, produce_head_plain))
            else:
                out_sh = [int(x) for x in sh] or [1]
                nbytes = math.prod(out_sh) * 4

                def produce_f32(sk: str = k, sz_n: int = math.prod(out_sh)) -> bytes:
                    a = np.asarray(pool.array_f32(sk), dtype=np.float32).reshape(sz_n)
                    if not np.isfinite(a).all():
                        raise ValueError(f"{sk}: non-finite values")
                    return np.ascontiguousarray(a, dtype="<f4").tobytes()

                plans.append(StreamingTensorPlan(dst_name, out_sh, GGML_TYPE_F32, nbytes, produce_f32))

        # 4. Proportional RoPE frequency tensor for full-attention layers
        full_rp = tcfg.get("rope_parameters", {}).get("full_attention", {})
        if full_rp.get("rope_type") == "proportional":
            hd_full = int(tcfg.get("global_head_dim", tcfg["head_dim"]))
            half = hd_full // 2
            factor = float(full_rp["partial_rotary_factor"])
            n_rot_pairs = int(round(half * factor))
            rf = np.full(half, 1.0e30, dtype=np.float32)
            rf[:n_rot_pairs] = np.float32(1.0)
            rf_bytes = rf.astype("<f4").tobytes()
            plans.append(StreamingTensorPlan("rope_freqs.weight", [half], GGML_TYPE_F32, len(rf_bytes), lambda b=rf_bytes: b))

        # Validate every layer has required dense FFN weights
        present = {p.name for p in plans}
        for li in range(n_layer):
            for req in ("attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_output.weight",
                        "attn_q_norm.weight", "attn_k_norm.weight", "post_attention_norm.weight",
                        "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                        "post_ffw_norm.weight"):
                full_name = f"blk.{li}.{req}"
                if full_name not in present:
                    raise ValueError(f"gemma4: missing required tensor {full_name}")

        kv_entries = [
            kv_bytes("general.alignment", GGUF_UINT32, PAGE_ALIGN),
            kv_bytes("general.name", GGUF_STRING, out_gguf.name),
            kv_bytes("snap.fitq2.version", GGUF_UINT32, 2),
            kv_bytes("snap.fitq2.swizzle", GGUF_STRING, "oryon_nt_kt_v1"),
            kv_bytes("snap.fitq2.dense_native", GGUF_UINT32, 1),
            kv_bytes("snap.fitq2.code_histogram", GGUF_STRING, json.dumps(hist, separators=(",", ":"))),
        ]
        if template_gguf is not None:
            tmpl_kvs, _tmpl_layout = read_template_meta(template_gguf, include_mtp=False)
            kv_entries.extend(tmpl_kvs)
        else:
            kv_entries.extend(_build_gemma4_arch_kvs(tcfg))
            kv_entries.extend(_build_gemma4_tokenizer_kvs(ckpt_dir, tcfg))

        out_bytes, out_sha256 = write_gguf_streaming(out_gguf, kv_entries, plans, alignment=PAGE_ALIGN)
        receipt = {
            "format": "misfit-fitq2-import/1",
            "source_format": "exl3_fitq",
            "arch": "gemma4",
            "model_type": tcfg.get("model_type"),
            "embed_source": emb_source,
            "native_dense": True,
            "out_gguf": str(out_gguf.name),
            "out_gguf_bytes": out_bytes,
            "out_gguf_sha256": out_sha256,
            "n_tensors": len(plans),
            "fitq_tensors": len(fitq_prefixes),
            "code_histogram": hist,
            "elapsed_s": round(time.time() - t0, 2),
            "attributions": [
                "exl3_mul1_trellis decoder ported from turboderp-org/exllamav3 (MIT License, commit a7c9ade2940f58281d77a556699ccb3c1bfe8454)"
            ] if emb_source == "exl3_mul1_trellis" else [],
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt
    finally:
        if emb_override_sf is not None:
            emb_override_sf.close()
        pool.close()


# ── Format 2: canonical fitq_manifest.json v2.0 (dense qwen35 etc.) ───────────

def _permute_ftq_out_vheads(
    tiles_nt_kt_w: np.ndarray,
    srow: np.ndarray,
    svh_u32: np.ndarray | None,
    perm: np.ndarray,
    row_offset: int,
    head_dim: int,
    rot_out: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Permute contiguous ``head_dim`` output-row blocks (aligned to 32 and ``rot_out``)."""
    if head_dim % 32 != 0 or row_offset % 32 != 0:
        raise ValueError(f"V-head output permutation requires 32-element alignment (offset={row_offset}, head_dim={head_dim})")
    if rot_out > 1 and (head_dim % rot_out != 0 or row_offset % rot_out != 0):
        raise ValueError(f"V-head output permutation crosses rot_out={rot_out} boundary (offset={row_offset}, head_dim={head_dim})")
    nv = int(perm.size)
    tp = head_dim // 16
    t0 = row_offset // 16
    t1 = t0 + nv * tp
    k_tiles, w_u32 = tiles_nt_kt_w.shape[1], tiles_nt_kt_w.shape[2]
    tiles_out = tiles_nt_kt_w.copy()
    blk = tiles_nt_kt_w[t0:t1].reshape(nv, tp, k_tiles, w_u32)
    tiles_out[t0:t1] = blk[perm].reshape(nv * tp, k_tiles, w_u32)

    r1 = row_offset + nv * head_dim
    srow_out = srow.copy()
    srow_out[row_offset:r1] = srow[row_offset:r1].reshape(nv, head_dim)[perm].reshape(nv * head_dim)

    svh_out = None
    if svh_u32 is not None:
        wp = head_dim // 32
        w0 = row_offset // 32
        w1 = w0 + nv * wp
        svh_out = svh_u32.copy()
        svh_out[w0:w1] = svh_u32[w0:w1].reshape(nv, wp)[perm].reshape(nv * wp)
    return tiles_out, srow_out, svh_out


def _permute_ftq_in_vheads(
    tiles_nt_kt_w: np.ndarray,
    suh_u32: np.ndarray | None,
    perm: np.ndarray,
    head_dim: int,
    rot_in: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Permute contiguous ``head_dim`` input-column blocks (aligned to 32 and ``rot_in``)."""
    if head_dim % 32 != 0:
        raise ValueError(f"V-head input permutation requires 32-element alignment (head_dim={head_dim})")
    if rot_in > 1 and head_dim % rot_in != 0:
        raise ValueError(f"V-head input permutation crosses rot_in={rot_in} boundary (head_dim={head_dim})")
    nv = int(perm.size)
    tp = head_dim // 16
    n_tiles, k_tiles, w_u32 = tiles_nt_kt_w.shape
    if k_tiles != nv * tp:
        raise ValueError(f"V-head input permutation width mismatch: k_tiles={k_tiles} != {nv * tp}")
    tiles_out = np.ascontiguousarray(tiles_nt_kt_w.reshape(n_tiles, nv, tp, w_u32)[:, perm, :, :].reshape(n_tiles, k_tiles, w_u32))
    suh_out = None
    if suh_u32 is not None:
        wp = head_dim // 32
        if suh_u32.shape != (nv * wp,):
            raise ValueError(f"V-head input sign shape {suh_u32.shape} != ({nv * wp},)")
        suh_out = np.ascontiguousarray(suh_u32.reshape(nv, wp)[perm].reshape(nv * wp))
    return tiles_out, suh_out


def _build_ftqg_v1_from_producers(
    blob_prods: list[Callable[[], bytes]],
    env_bytes: int,
    offsets: list[int],
) -> bytes:
    count = len(blob_prods)
    if count == 0 or 12 + (count + 1) * 4 > PAGE_ALIGN:
        raise ValueError(f"FTQG v1 cannot hold count={count} in {PAGE_ALIGN}-byte header")
    if offsets[-1] >= (1 << 32):
        raise ValueError(f"FTQG v1 offset overflow: {offsets[-1]}")
    packed = bytearray(env_bytes)
    struct.pack_into("<4sII", packed, 0, b"FTQG", 1, count)
    struct.pack_into(f"<{count + 1}I", packed, 12, *offsets)
    for eid, fn in enumerate(blob_prods):
        blob = fn()
        off = offsets[eid]
        if off + len(blob) > offsets[eid + 1]:
            raise ValueError(f"FTQG entry {eid}: blob size {len(blob)} > slot {offsets[eid + 1] - off}")
        packed[off:off + len(blob)] = blob
    return bytes(packed)


def import_manifest_v2(
    pack_dir: pathlib.Path,
    out_gguf: pathlib.Path,
    receipt_path: pathlib.Path,
) -> dict[str, Any]:
    """Import a canonical FITQ 2.0 ``fitq_manifest.json`` v2.0 (``input_major``) pack.

    Supports both dense ``qwen35`` and MoE ``qwen35moe`` (including fused ``gate_up``
    expert splits into ``FTQG`` v1 groups, shared experts, ``int8row`` embeddings/heads,
    and block-aligned DeltaNet V-head permutation when ``linear_num_value_heads > linear_num_key_heads``).
    """
    t0 = time.time()
    manifest_path = pack_dir / "fitq_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing fitq_manifest.json in {pack_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fmt = str(manifest.get("format") or manifest.get("fitq_format") or "").strip().lower()
    if not fmt or not fmt.startswith("fitq"):
        raise ValueError(f"Unsupported manifest format={fmt!r} (expected 'fitq*')")
    ver_raw = manifest.get("version")
    ver = "" if ver_raw is None else str(ver_raw).strip()
    if ver not in ("2", "2.0"):
        raise ValueError(f"Unsupported manifest version={ver!r} (expected '2' or '2.0')")
    if manifest.get("tile_order", "input_major") != "input_major":
        raise ValueError(f"Unsupported tile_order={manifest.get('tile_order')!r}")

    raw_recs = manifest.get("tensors")
    if raw_recs is None:
        raw_recs = manifest.get("records")
    records: dict[str, dict[str, Any]] = {}
    if isinstance(raw_recs, list):
        for r in raw_recs:
            name = r["name"]
            if name in records:
                raise ValueError(f"Duplicate manifest record: {name}")
            records[name] = r
    elif isinstance(raw_recs, dict):
        records = raw_recs
    else:
        raise ValueError("Manifest missing 'tensors'/'records'")

    cfg = json.loads((pack_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)
    n_layers = int(tcfg["num_hidden_layers"])
    d_model = int(tcfg["hidden_size"])
    n_experts = int(tcfg.get("num_experts") or 0)
    is_moe = n_experts > 0
    if is_moe:
        n_used = int(tcfg["num_experts_per_tok"])
        moe_ff = int(tcfg.get("moe_intermediate_size", tcfg["intermediate_size"]))
        shared_ff = int(tcfg.get("shared_expert_intermediate_size") or 0)
        d_ff = shared_ff if shared_ff > 0 else moe_ff
        arch = "qwen35moe"
        if n_used <= 0 or n_used > n_experts:
            raise ValueError(f"Invalid num_experts_per_tok={n_used} for num_experts={n_experts}")
        if moe_ff <= 0 or moe_ff % 128 != 0:
            raise ValueError(f"MoE expert intermediate_size={moe_ff} must be a positive multiple of 128")
        if shared_ff < 0 or (shared_ff > 0 and shared_ff % 128 != 0):
            raise ValueError(f"shared_expert_intermediate_size={shared_ff} must be 0 or a multiple of 128")
    else:
        n_used = 0
        moe_ff = 0
        shared_ff = 0
        d_ff = int(tcfg["intermediate_size"])
        arch = "qwen35"
    n_head = int(tcfg["num_attention_heads"])
    n_head_kv = int(tcfg["num_key_value_heads"])
    head_dim = int(tcfg["head_dim"])
    vocab_size = int(tcfg["vocab_size"])
    rms_eps = float(tcfg["rms_norm_eps"])
    full_attn_interval = int(tcfg.get("full_attention_interval", 4))
    nk = int(tcfg["linear_num_key_heads"])
    nv = int(tcfg["linear_num_value_heads"])
    dk = int(tcfg["linear_key_head_dim"])
    dv = int(tcfg["linear_value_head_dim"])
    d_conv = int(tcfg["linear_conv_kernel_dim"])
    d_inner = nv * dv
    rope_cfg = tcfg.get("rope_parameters", {})
    rope_theta = float(rope_cfg.get("rope_theta", tcfg.get("rope_theta", 10000000.0)))
    n_rot = int(round(head_dim * float(rope_cfg.get("partial_rotary_factor", 0.25))))
    mrope_sec = list(rope_cfg.get("mrope_section", [11, 11, 10]))
    while len(mrope_sec) < 4:
        mrope_sec.append(0)
    layer_types = tcfg.get("layer_types") or [
        "full_attention" if (l + 1) % full_attn_interval == 0 else "linear_attention"
        for l in range(n_layers)
    ]
    if len(layer_types) != n_layers:
        raise ValueError(f"layer_types length {len(layer_types)} != num_hidden_layers {n_layers}")
    if nv % nk != 0 or nv < nk:
        raise ValueError(f"linear_num_value_heads={nv} must be a positive multiple of linear_num_key_heads={nk}")
    nv_per_k = nv // nk
    v_perm = v_head_group_perm(nk, nv_per_k) if nv_per_k > 1 else None
    if v_perm is not None and (dv % 32 != 0):
        raise ValueError(f"linear_value_head_dim={dv} must be divisible by 32 for V-head permutation")

    pool = ShardPool(pack_dir)
    try:
        plans: list[StreamingTensorPlan] = []
        used: set[str] = set()
        hist: dict[str, int] = {}

        def _rec_part(rec: dict[str, Any], src: str, part: str, fallback: str) -> str:
            parts = rec.get("parts")
            if isinstance(parts, dict) and part in parts:
                return str(parts[part])
            return fallback

        def _sign_key(rec: dict[str, Any]) -> str | None:
            sik = rec.get("signs_in") or rec.get("in_signs") or rec.get("sign_in")
            if not sik:
                return None
            if sik in records:
                sk = _rec_part(records[sik], sik, "bits", f"{sik}.signs")
                if pool.has(sk):
                    return sk
            if pool.has(f"{sik}.signs"):
                return f"{sik}.signs"
            if pool.has(sik):
                return sik
            raise KeyError(f"Missing sign tensor for sign_in={sik!r}")

        def _fitq_info(src: str) -> tuple[dict[str, Any], str, int, int, int, int, int, int, str | None, bool]:
            if src not in records:
                raise KeyError(f"Missing manifest FITQ2 record {src!r}")
            rec = records[src]
            kind = rec["kind"]
            n, k = int(rec["shape"][0]), int(rec["shape"][1])
            rot_in = int(rec.get("rot_in", 1))
            rot_out = int(rec.get("rot_out", 1))
            if kind == "packed":
                cname = rec["code"] if isinstance(rec["code"], str) else rec["code"]["code"]
                if cname not in CODE_BY_NAME:
                    raise ValueError(f"{src}: unknown FITQ2 code {cname!r}")
                cid, _kx4, words, _c, _u = CODE_BY_NAME[cname]
            elif kind == "plain8":
                cname = "plain8"
                cid, _kx4, words, _c, _u = CODE_BY_NAME["plain8"]
            else:
                raise ValueError(f"{src}: unsupported kind={kind!r}")
            sk = _sign_key(rec) if rot_in > 1 else None
            has_svh = pool.has(_rec_part(rec, src, "out_signs", f"{src}.out_signs"))
            return rec, kind, cid, n, k, words, rot_in, rot_out, sk, has_svh

        def _load_fitq_parts(
            rec: dict[str, Any], src: str, kind: str, rn: int, ck: int, words: int, sk: str | None, has_svh: bool,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
            suh_u32 = np.ascontiguousarray(pool.array(sk), dtype="<u4") if sk else None
            svh_key = _rec_part(rec, src, "out_signs", f"{src}.out_signs")
            svh_u32 = np.ascontiguousarray(pool.array(svh_key), dtype="<u4") if has_svh else None
            srow = pool.array_f32(_rec_part(rec, src, "s_row", f"{src}.s_row"))
            if kind == "packed":
                streams = np.ascontiguousarray(pool.array(_rec_part(rec, src, "streams", f"{src}.streams")), dtype="<u4")
                tiles = np.ascontiguousarray(streams.transpose(1, 0, 2))
            else:
                q_u8 = np.ascontiguousarray(pool.array(_rec_part(rec, src, "u8", f"{src}.q")), dtype=np.uint8)
                tiles = np.ascontiguousarray(
                    q_u8.reshape(rn // 16, 16, ck // 16, 16).transpose(0, 2, 1, 3)
                ).view("<u4").reshape(rn // 16, ck // 16, 64)
            return tiles, srow, suh_u32, svh_u32

        def add_fitq(src: str, dst: str, *, perm_out_offset: int | None = None, perm_in: bool = False) -> None:
            if src in used:
                raise ValueError(f"Duplicate mapping for {src!r}")
            used.add(src)
            rec, kind, cid, n, k, words, rot_in, rot_out, sk, has_svh = _fitq_info(src)
            cname = CODE_BY_ID[cid][0]
            if v_perm is not None:
                if perm_out_offset is not None and (dv % rot_out != 0 or perm_out_offset % rot_out != 0):
                    raise ValueError(f"{src}: V-head output perm crosses rot_out={rot_out}")
                if perm_in and dv % rot_in != 0:
                    raise ValueError(f"{src}: V-head input perm crosses rot_in={rot_in}")
            sz = ftq2_slab_size(n, k, words, sk is not None, has_svh, False)
            ggml_ty, env_len = pick_envelope(n, k, sz, block_table=FTQ2_ENVELOPES)
            hist[str(cid)] = hist.get(str(cid), 0) + 1
            prov: dict[str, Any] = {
                "dst": dst,
                "dims": [k, n],
                "ggml_type": ggml_ty,
                "src": src,
                "kind": kind,
                "code": cname,
                "code_id": cid,
                "shape_nk": [n, k],
                "rot_in": rot_in,
                "rot_out": rot_out,
                "slab_bytes": sz,
                "env_bytes": env_len,
            }
            if v_perm is not None and (perm_out_offset is not None or perm_in):
                prov["v_head_perm"] = "grouped->strided"

            def prod(
                r_obj: dict[str, Any] = rec, s: str = src, c_id: int = cid, kd: str = kind,
                rn: int = n, ck: int = k, ws: int = words, ri: int = rot_in, ro: int = rot_out,
                s_key: str | None = sk, h_svh: bool = has_svh, el: int = env_len,
                po: int | None = perm_out_offset, pi: bool = perm_in,
            ) -> bytes:
                tiles, srow, suh_u32, svh_u32 = _load_fitq_parts(r_obj, s, kd, rn, ck, ws, s_key, h_svh)
                if v_perm is not None and po is not None:
                    tiles, srow, svh_u32 = _permute_ftq_out_vheads(tiles, srow, svh_u32, v_perm, po, dv, ro)
                if v_perm is not None and pi:
                    tiles, suh_u32 = _permute_ftq_in_vheads(tiles, suh_u32, v_perm, dv, ri)
                slab = build_ftq2_slab(
                    c_id, rn, ck, ri, ro, srow, tiles,
                    suh_u32.tobytes() if suh_u32 is not None else None,
                    svh_u32.tobytes() if svh_u32 is not None else None,
                    None, flags=0,
                )
                return slab + b"\x00" * (el - len(slab))

            plans.append(
                StreamingTensorPlan(
                    dst, [n, k], ggml_ty, env_len, prod,
                    provenance=prov, hash_key="slab_sha256", hash_len=sz,
                )
            )

        def add_int8row_as_q8_0(src: str, dst: str) -> None:
            if src not in records:
                raise KeyError(f"Missing manifest record {src!r}")
            if src in used:
                raise ValueError(f"Duplicate mapping for {src!r}")
            used.add(src)
            rec = records[src]
            q_key = _rec_part(rec, src, "u8", f"{src}.q")
            sc_key = _rec_part(rec, src, "scale", f"{src}.scales")
            _qdt, q_sh = pool.meta(q_key)
            if len(q_sh) != 2 or q_sh[1] % 32 != 0:
                raise ValueError(f"{src}: int8row shape {q_sh} invalid for Q8_0")
            rn, ck = q_sh[0], q_sh[1]
            nbytes = (rn * ck // 32) * 34
            prov: dict[str, Any] = {
                "dst": dst,
                "dims": [ck, rn],
                "ggml_type": GGML_TYPE_Q8_0,
                "src": src,
                "kind": "int8row->Q8_0_lossless",
                "shape_nk": [rn, ck],
                "bytes": nbytes,
            }

            def prod(qk: str = q_key, sk: str = sc_key, rows_n: int = rn, cols_k: int = ck) -> bytes:
                q_arr = pool.array(qk)
                s_arr = pool.array(sk)
                out = bytearray(nbytes)
                row_bytes = (cols_k // 32) * 34
                chunk = 8192
                for r0 in range(0, rows_n, chunk):
                    r1 = min(r0 + chunk, rows_n)
                    q_c = np.ascontiguousarray(q_arr[r0:r1], dtype=np.uint8)
                    if str(s_arr.dtype) != "float16":
                        raise ValueError(f"{src}: expected float16 int8row scales, got {s_arr.dtype}")
                    s_c = np.ascontiguousarray(s_arr[r0:r1], dtype="<f2")
                    out[r0 * row_bytes:r1 * row_bytes] = int8row_to_q8_0(q_c, s_c)
                return bytes(out)

            plans.append(
                StreamingTensorPlan(
                    dst, [rn, ck], GGML_TYPE_Q8_0, nbytes, prod,
                    provenance=prov, hash_key="sha256",
                )
            )

        def add_f32(src: str, dst: str, transform: str = "identity") -> None:
            if src not in records:
                raise KeyError(f"Missing manifest record {src!r}")
            if src in used:
                raise ValueError(f"Duplicate mapping for {src!r}")
            used.add(src)
            data_key = _rec_part(records[src], src, "data", src)
            _dt, sh = pool.meta(data_key)
            out_sh = [sh[0], sh[2]] if (transform in ("squeeze_conv1d", "squeeze_conv1d_perm_v") and len(sh) == 3 and sh[1] == 1) else list(sh)
            nbytes = math.prod(out_sh) * 4
            prov: dict[str, Any] = {
                "dst": dst,
                "dims": list(reversed(out_sh)),
                "ggml_type": GGML_TYPE_F32,
                "src": src,
                "kind": "exact",
                "transform": transform,
                "shape": out_sh,
                "bytes": nbytes,
            }
            if v_perm is not None and transform in ("squeeze_conv1d_perm_v", "perm_v_rows"):
                prov["v_head_perm"] = "grouped->strided"

            def prod(dk_name: str = data_key, s: str = src, tr: str = transform) -> bytes:
                a = pool.array_f32(dk_name)
                if tr == "plus_one":
                    a = a + np.float32(1.0)
                elif tr == "neg_exp":
                    a = -np.exp(a)
                    if v_perm is not None:
                        a = a[v_perm]
                elif tr == "squeeze_conv1d" and a.ndim == 3 and a.shape[1] == 1:
                    a = a[:, 0, :]
                elif tr == "squeeze_conv1d_perm_v":
                    if a.ndim == 3 and a.shape[1] == 1:
                        a = a[:, 0, :]
                    if v_perm is not None:
                        a = a.copy()
                        v0 = 2 * nk * dk
                        a[v0:] = a[v0:].reshape(nv, dv, a.shape[1])[v_perm].reshape(nv * dv, a.shape[1])
                elif tr == "perm_v_rows":
                    if v_perm is not None:
                        a = a[v_perm]
                elif tr != "identity":
                    raise ValueError(f"Unknown transform {tr!r}")
                if not np.isfinite(a).all():
                    raise ValueError(f"{s}: non-finite values")
                return np.ascontiguousarray(a, dtype="<f4").tobytes()

            plans.append(
                StreamingTensorPlan(
                    dst, out_sh, GGML_TYPE_F32, nbytes, prod,
                    provenance=prov, hash_key="sha256",
                )
            )

        def add_moe_experts_layer(l: int, p: str) -> None:
            gate_up_0 = f"{p}.mlp.experts.0.gate_up"
            if gate_up_0 not in records:
                raise KeyError(f"Layer {l}: expected fused expert record {gate_up_0!r} (other MoE layouts not yet supported)")
            if moe_ff % 128 != 0:
                raise ValueError(f"Layer {l}: moe_ff={moe_ff} must be divisible by 128 to split fused gate_up")
            gate_prods: list[Callable[[], bytes]] = []
            up_prods: list[Callable[[], bytes]] = []
            down_prods: list[Callable[[], bytes]] = []
            gate_szs: list[int] = []
            up_szs: list[int] = []
            down_szs: list[int] = []
            for e in range(n_experts):
                gu_src = f"{p}.mlp.experts.{e}.gate_up"
                dn_src = f"{p}.mlp.experts.{e}.down"
                if gu_src in used or dn_src in used:
                    raise ValueError(f"Duplicate mapping for expert {l}/{e}")
                used.add(gu_src)
                used.add(dn_src)
                gu_rec, gu_kd, gu_cid, gu_n, gu_k, gu_w, gu_ri, gu_ro, gu_sk, gu_svh = _fitq_info(gu_src)
                dn_rec, dn_kd, dn_cid, dn_n, dn_k, dn_w, dn_ri, dn_ro, dn_sk, dn_svh = _fitq_info(dn_src)
                if gu_kd != "packed":
                    raise ValueError(f"{gu_src}: expected kind='packed' for fused gate_up split, got {gu_kd!r}")
                if (gu_n, gu_k) != (2 * moe_ff, d_model):
                    raise ValueError(f"{gu_src}: shape {(gu_n, gu_k)} != {(2 * moe_ff, d_model)}")
                if (dn_n, dn_k) != (d_model, moe_ff):
                    raise ValueError(f"{dn_src}: shape {(dn_n, dn_k)} != {(d_model, moe_ff)}")
                if gu_ro > 1 and moe_ff % gu_ro != 0:
                    raise ValueError(f"{gu_src}: split at {moe_ff} crosses rot_out={gu_ro}")
                half_sz = ftq2_slab_size(moe_ff, d_model, gu_w, gu_sk is not None, gu_svh, False)
                dn_sz = ftq2_slab_size(d_model, moe_ff, dn_w, dn_sk is not None, dn_svh, False)
                gate_szs.append(half_sz)
                up_szs.append(half_sz)
                down_szs.append(dn_sz)
                # Count gate, up, and down slabs (matches per-slab histogram across routed matrices)
                hist[str(gu_cid)] = hist.get(str(gu_cid), 0) + 2
                hist[str(dn_cid)] = hist.get(str(dn_cid), 0) + 1

                def mk_half(
                    r_obj: dict[str, Any] = gu_rec, s: str = gu_src, c_id: int = gu_cid,
                    ri: int = gu_ri, ro: int = gu_ro, s_key: str | None = gu_sk, h_svh: bool = gu_svh,
                    half: int = 0,
                ) -> Callable[[], bytes]:
                    def prod() -> bytes:
                        suh_b = np.ascontiguousarray(pool.array(s_key), dtype="<u4").tobytes() if s_key else None
                        streams = pool.array(_rec_part(r_obj, s, "streams", f"{s}.streams"))
                        t0_r = half * (moe_ff // 16)
                        t1_r = (half + 1) * (moe_ff // 16)
                        tiles = np.ascontiguousarray(streams[:, t0_r:t1_r, :], dtype="<u4").transpose(1, 0, 2)
                        tiles = np.ascontiguousarray(tiles)
                        srow_all = pool.array_f32(_rec_part(r_obj, s, "s_row", f"{s}.s_row"))
                        srow = srow_all[half * moe_ff:(half + 1) * moe_ff]
                        svh_b = None
                        if h_svh:
                            svh_all = np.ascontiguousarray(
                                pool.array(_rec_part(r_obj, s, "out_signs", f"{s}.out_signs")), dtype="<u4",
                            )
                            w0 = half * (moe_ff // 32)
                            w1 = (half + 1) * (moe_ff // 32)
                            svh_b = np.ascontiguousarray(svh_all[w0:w1], dtype="<u4").tobytes()
                        return build_ftq2_slab(c_id, moe_ff, d_model, ri, ro, srow, tiles, suh_b, svh_b, None, flags=0)
                    return prod

                def mk_down(
                    r_obj: dict[str, Any] = dn_rec, s: str = dn_src, kd: str = dn_kd,
                    c_id: int = dn_cid, ws: int = dn_w, ri: int = dn_ri, ro: int = dn_ro,
                    s_key: str | None = dn_sk, h_svh: bool = dn_svh,
                ) -> Callable[[], bytes]:
                    def prod() -> bytes:
                        tiles, srow, suh_u32, svh_u32 = _load_fitq_parts(r_obj, s, kd, d_model, moe_ff, ws, s_key, h_svh)
                        return build_ftq2_slab(
                            c_id, d_model, moe_ff, ri, ro, srow, tiles,
                            suh_u32.tobytes() if suh_u32 is not None else None,
                            svh_u32.tobytes() if svh_u32 is not None else None,
                            None, flags=0,
                        )
                    return prod

                gate_prods.append(mk_half(half=0))
                up_prods.append(mk_half(half=1))
                down_prods.append(mk_down())

            for role, prods, szs, rn, ck in (
                ("gate", gate_prods, gate_szs, moe_ff, d_model),
                ("up", up_prods, up_szs, moe_ff, d_model),
                ("down", down_prods, down_szs, d_model, moe_ff),
            ):
                ggml_ty, env_bytes, offs = _plan_ftqg_size(szs, rn, ck)
                dst = f"blk.{l}.ffn_{role}_exps.weight"
                prov = {
                    "dst": dst,
                    "dims": [ck, rn, n_experts],
                    "ggml_type": ggml_ty,
                    "src": f"{p}.mlp.experts.0..{n_experts - 1}.{'gate_up' if role != 'down' else 'down'}",
                    "kind": "ftqg_v1",
                    "n_experts": n_experts,
                    "shape_nk": [rn, ck],
                    "total_slab_bytes": int(sum(szs)),
                    "ftqg_used_bytes": int(offs[-1]),
                    "env_bytes": int(env_bytes),
                }
                plans.append(
                    StreamingTensorPlan(
                        dst, [n_experts, rn, ck], ggml_ty, env_bytes,
                        lambda ps=prods, eb=env_bytes, o=offs: _build_ftqg_v1_from_producers(ps, eb, o),
                        provenance=prov, hash_key="ftqg_sha256", hash_len=offs[-1],
                    )
                )

        emb_src = "model.language_model.embed_tokens.weight"
        if emb_src not in records:
            raise KeyError(f"Missing embedding record {emb_src!r}")
        emb_kind = records[emb_src]["kind"]
        if emb_kind == "int8row":
            add_int8row_as_q8_0(emb_src, "token_embd.weight")
        elif emb_kind == "exact":
            add_f32(emb_src, "token_embd.weight")
        else:
            raise ValueError(f"Unsupported embedding kind={emb_kind!r}")

        add_f32("model.language_model.norm.weight", "output_norm.weight", transform="plus_one")
        if "lm_head.weight" in records:
            lm_kind = records["lm_head.weight"]["kind"]
            if lm_kind == "int8row":
                add_int8row_as_q8_0("lm_head.weight", "output.weight")
            elif lm_kind in ("packed", "plain8"):
                add_fitq("lm_head.weight", "output.weight")
            else:
                raise ValueError(f"Unsupported lm_head kind={lm_kind!r}")

        for l in range(n_layers):
            p = f"model.language_model.layers.{l}"
            add_f32(f"{p}.input_layernorm.weight", f"blk.{l}.attn_norm.weight", transform="plus_one")
            add_f32(f"{p}.post_attention_layernorm.weight", f"blk.{l}.post_attention_norm.weight", transform="plus_one")
            if layer_types[l] == "linear_attention":
                add_fitq(
                    f"{p}.linear_attn.in_proj_qkv.weight",
                    f"blk.{l}.attn_qkv.weight",
                    perm_out_offset=2 * nk * dk if v_perm is not None else None,
                )
                add_fitq(
                    f"{p}.linear_attn.in_proj_z.weight",
                    f"blk.{l}.attn_gate.weight",
                    perm_out_offset=0 if v_perm is not None else None,
                )
                add_fitq(
                    f"{p}.linear_attn.out_proj.weight",
                    f"blk.{l}.ssm_out.weight",
                    perm_in=v_perm is not None,
                )
                add_f32(f"{p}.linear_attn.in_proj_b.weight", f"blk.{l}.ssm_beta.weight", transform="perm_v_rows")
                add_f32(f"{p}.linear_attn.in_proj_a.weight", f"blk.{l}.ssm_alpha.weight", transform="perm_v_rows")
                add_f32(
                    f"{p}.linear_attn.conv1d.weight",
                    f"blk.{l}.ssm_conv1d.weight",
                    transform="squeeze_conv1d_perm_v" if v_perm is not None else "squeeze_conv1d",
                )
                add_f32(f"{p}.linear_attn.dt_bias", f"blk.{l}.ssm_dt.bias", transform="perm_v_rows")
                add_f32(f"{p}.linear_attn.A_log", f"blk.{l}.ssm_a", transform="neg_exp")
                add_f32(f"{p}.linear_attn.norm.weight", f"blk.{l}.ssm_norm.weight")
            elif layer_types[l] == "full_attention":
                add_fitq(f"{p}.self_attn.q_proj.weight", f"blk.{l}.attn_q.weight")
                add_fitq(f"{p}.self_attn.k_proj.weight", f"blk.{l}.attn_k.weight")
                add_fitq(f"{p}.self_attn.v_proj.weight", f"blk.{l}.attn_v.weight")
                add_fitq(f"{p}.self_attn.o_proj.weight", f"blk.{l}.attn_output.weight")
                add_f32(f"{p}.self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight", transform="plus_one")
                add_f32(f"{p}.self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight", transform="plus_one")
            else:
                raise ValueError(f"Unknown layer_type={layer_types[l]!r}")
            if is_moe:
                add_f32(f"{p}.mlp.gate.weight", f"blk.{l}.ffn_gate_inp.weight")
                if shared_ff > 0:
                    add_fitq(f"{p}.mlp.shared_expert.gate_proj.weight", f"blk.{l}.ffn_gate_shexp.weight")
                    add_fitq(f"{p}.mlp.shared_expert.up_proj.weight", f"blk.{l}.ffn_up_shexp.weight")
                    add_fitq(f"{p}.mlp.shared_expert.down_proj.weight", f"blk.{l}.ffn_down_shexp.weight")
                    if f"{p}.mlp.shared_expert_gate.weight" in records:
                        add_f32(f"{p}.mlp.shared_expert_gate.weight", f"blk.{l}.ffn_gate_inp_shexp.weight")
                add_moe_experts_layer(l, p)
            else:
                add_fitq(f"{p}.mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight")
                add_fitq(f"{p}.mlp.up_proj.weight", f"blk.{l}.ffn_up.weight")
                add_fitq(f"{p}.mlp.down_proj.weight", f"blk.{l}.ffn_down.weight")

        # Account for every unused source record (signs, vision, mtp) before writing
        excluded: dict[str, list[str]] = {"signs": [], "vision": [], "mtp": [], "other": []}
        for name, rec in records.items():
            if name in used:
                continue
            if rec.get("kind") == "signs":
                excluded["signs"].append(name)
            elif name.startswith("model.visual.") or name.startswith("vision_tower."):
                excluded["vision"].append(name)
            elif name.startswith("mtp.") or name.startswith("language_model.mtp."):
                excluded["mtp"].append(name)
            else:
                excluded["other"].append(name)
        if excluded["other"]:
            raise RuntimeError(f"Unaccounted source records in FITQ2 manifest: {excluded['other'][:10]}")

        tok_json = json.loads((pack_dir / "tokenizer.json").read_text(encoding="utf-8"))
        tok_cfg = json.loads((pack_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        added = {int(t["id"]): t for t in tok_json.get("added_tokens", [])}
        tokens = [""] * vocab_size
        token_types = [1] * vocab_size
        for s, idx in tok_json["model"]["vocab"].items():
            if 0 <= idx < vocab_size:
                tokens[idx] = s
        for idx, info in added.items():
            if 0 <= idx < vocab_size:
                tokens[idx] = info["content"]
                token_types[idx] = 3 if info.get("special", False) else 4
        merges = [" ".join(m) if isinstance(m, list) else str(m) for m in tok_json["model"].get("merges", [])]

        def _added_id(tok_val: Any, default: int | None) -> int | None:
            if isinstance(tok_val, dict):
                tok_val = tok_val.get("content")
            if tok_val is not None:
                for idx, info in added.items():
                    if info.get("content") == tok_val:
                        return idx
            return default

        eos_id = _added_id(tok_cfg.get("eos_token"), int(tcfg.get("eos_token_id", 248044)))
        pad_id = _added_id(tok_cfg.get("pad_token"), int(tcfg.get("pad_token_id", eos_id)))
        bos_id = _added_id(tok_cfg.get("bos_token"), tcfg.get("bos_token_id"))

        kv_entries = [
            kv_bytes("general.architecture", GGUF_STRING, arch),
            kv_bytes("general.name", GGUF_STRING, out_gguf.stem),
            kv_bytes("general.alignment", GGUF_UINT32, 32),
            kv_bytes(f"{arch}.block_count", GGUF_UINT32, n_layers),
            kv_bytes(f"{arch}.context_length", GGUF_UINT32, int(tcfg.get("max_position_embeddings", 262144))),
            kv_bytes(f"{arch}.embedding_length", GGUF_UINT32, d_model),
            kv_bytes(f"{arch}.feed_forward_length", GGUF_UINT32, d_ff),
            kv_bytes(f"{arch}.attention.head_count", GGUF_UINT32, n_head),
            kv_bytes(f"{arch}.attention.head_count_kv", GGUF_UINT32, n_head_kv),
            kv_bytes(f"{arch}.attention.key_length", GGUF_UINT32, head_dim),
            kv_bytes(f"{arch}.attention.value_length", GGUF_UINT32, head_dim),
            kv_bytes(f"{arch}.attention.layer_norm_rms_epsilon", GGUF_FLOAT32, rms_eps),
            kv_bytes(f"{arch}.rope.dimension_count", GGUF_UINT32, n_rot),
            kv_bytes(f"{arch}.rope.freq_base", GGUF_FLOAT32, rope_theta),
            kv_array(f"{arch}.rope.dimension_sections", GGUF_INT32, mrope_sec),
            kv_bytes(f"{arch}.full_attention_interval", GGUF_UINT32, full_attn_interval),
            kv_bytes(f"{arch}.ssm.conv_kernel", GGUF_UINT32, d_conv),
            kv_bytes(f"{arch}.ssm.state_size", GGUF_UINT32, dk),
            kv_bytes(f"{arch}.ssm.group_count", GGUF_UINT32, nk),
            kv_bytes(f"{arch}.ssm.time_step_rank", GGUF_UINT32, nv),
            kv_bytes(f"{arch}.ssm.inner_size", GGUF_UINT32, d_inner),
            kv_bytes("snap.fitq2.version", GGUF_UINT32, 2),
            kv_bytes("snap.fitq2.swizzle", GGUF_STRING, "oryon_nt_kt_v1"),
            kv_bytes("snap.fitq2.dense_native", GGUF_UINT32, 1),
            kv_bytes("snap.fitq2.code_histogram", GGUF_STRING, json.dumps(hist, separators=(",", ":"))),
            kv_bytes("tokenizer.ggml.model", GGUF_STRING, "gpt2"),
            kv_bytes("tokenizer.ggml.pre", GGUF_STRING, "qwen35"),
            kv_array("tokenizer.ggml.tokens", GGUF_STRING, tokens),
            kv_array("tokenizer.ggml.token_type", GGUF_INT32, token_types),
            kv_array("tokenizer.ggml.merges", GGUF_STRING, merges),
            kv_bytes("tokenizer.ggml.eos_token_id", GGUF_UINT32, int(eos_id)),
            kv_bytes("tokenizer.ggml.padding_token_id", GGUF_UINT32, int(pad_id)),
            kv_bytes("tokenizer.ggml.add_bos_token", GGUF_BOOL, False),
        ]
        if bos_id is not None:
            kv_entries.append(kv_bytes("tokenizer.ggml.bos_token_id", GGUF_UINT32, int(bos_id)))
        if is_moe:
            kv_entries.extend([
                kv_bytes(f"{arch}.expert_count", GGUF_UINT32, n_experts),
                kv_bytes(f"{arch}.expert_used_count", GGUF_UINT32, n_used),
                kv_bytes(f"{arch}.expert_feed_forward_length", GGUF_UINT32, moe_ff),
                kv_bytes(f"{arch}.expert_shared_count", GGUF_UINT32, 1 if shared_ff > 0 else 0),
                kv_bytes(f"{arch}.expert_weights_norm", GGUF_BOOL, bool(tcfg.get("norm_topk_prob", True))),
                kv_bytes(f"{arch}.expert_gating_func", GGUF_UINT32, 1),
            ])
        tmpl = pack_dir / "chat_template.jinja"
        if tmpl.is_file():
            kv_entries.append(kv_bytes("tokenizer.chat_template", GGUF_STRING, tmpl.read_text(encoding="utf-8")))

        out_bytes, out_sha256 = write_gguf_streaming(out_gguf, kv_entries, plans, alignment=32)
        receipt = {
            "format": "misfit-fitq2-import/1",
            "source_format": "manifest_v2",
            "arch": arch,
            "v_head_perm": "grouped->strided" if v_perm is not None else "identity",
            "weights_sha256": manifest.get("weights_sha256"),
            "out_gguf": str(out_gguf.name),
            "out_gguf_bytes": out_bytes,
            "out_gguf_sha256": out_sha256,
            "n_tensors": len(plans),
            "code_histogram": hist,
            "excluded_counts": {k: len(v) for k, v in excluded.items()},
            "excluded_scope_note": "Vision and MTP tensors remain intact in the canonical FITQ2 pack; text-only .torc derivative omits them.",
            "elapsed_s": round(time.time() - t0, 2),
            "tensors": [p.provenance for p in plans if p.provenance is not None],
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt
    finally:
        pool.close()


# Backwards-compatible alias for Qwen3.5 manifest_v2 callers
import_qwen35 = import_manifest_v2


def import_lfm3(pack_dir: pathlib.Path, out_gguf: pathlib.Path, receipt_path: pathlib.Path) -> dict[str, Any]:
    """Streaming importer for LFM3-1.7B canonical FITQ 2.0 packs (`fitq_manifest.json` v2)."""
    t0 = time.time()
    manifest_p = pack_dir / "fitq_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing {manifest_p}")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    fmt_raw = manifest.get("format")
    ver_raw = manifest.get("version")
    fmt = str(fmt_raw).lower() if fmt_raw is not None else ""
    ver = str(ver_raw) if ver_raw is not None else ""
    if not fmt.startswith("fitq"):
        raise ValueError(f"Unsupported manifest format: format={fmt_raw!r}")
    if ver not in ("2", "2.0"):
        raise ValueError(f"Unsupported manifest version: version={ver_raw!r}")
    tile_order = manifest.get("tile_order")
    if tile_order is not None and tile_order != "input_major":
        raise ValueError(f"Unsupported tile_order: {tile_order!r} (expected 'input_major')")

    raw_recs = manifest.get("tensors")
    if raw_recs is None:
        raw_recs = manifest.get("records")
    records: dict[str, dict[str, Any]] = {}
    if isinstance(raw_recs, list):
        for r in raw_recs:
            name = r["name"]
            if name in records:
                raise ValueError(f"Duplicate manifest record: {name}")
            records[name] = r
    elif isinstance(raw_recs, dict):
        records = raw_recs
    else:
        raise ValueError("Manifest missing 'tensors'/'records'")

    cfg = json.loads((pack_dir / "config.json").read_text(encoding="utf-8"))
    n_layers = int(cfg["num_hidden_layers"])
    d_model = int(cfg["hidden_size"])
    d_ff = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_head_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    vocab_size = int(cfg["vocab_size"])
    rms_eps = float(cfg.get("norm_eps", 1e-5))
    conv_l_cache = int(cfg["conv_L_cache"])
    sliding_window = int(cfg.get("sliding_window", 256))
    layer_types = list(cfg["layer_types"])
    if len(layer_types) != n_layers:
        raise ValueError(f"layer_types length {len(layer_types)} != num_hidden_layers {n_layers}")

    rope_params = cfg.get("rope_parameters", {})
    full_rope = rope_params.get("full_attention", {})
    swa_rope = rope_params.get("sliding_attention", {})
    rope_theta_full = float(full_rope.get("rope_theta", 1000000.0))
    n_rot_full = int(round(head_dim * float(full_rope.get("partial_rotary_factor", 0.5))))
    rope_theta_swa = float(swa_rope.get("rope_theta", 10000.0))
    n_rot_swa = int(round(head_dim * float(swa_rope.get("partial_rotary_factor", 1.0))))

    pool = ShardPool(pack_dir)
    try:
        plans: list[StreamingTensorPlan] = []
        used: set[str] = set()
        hist: dict[str, int] = {}

        def add_fitq(src: str, dst: str) -> None:
            if src not in records:
                raise KeyError(f"Expected FITQ2 record {src!r} for {dst!r}")
            if src in used:
                raise ValueError(f"Duplicate mapping of source record {src!r}")
            used.add(src)
            rec = records[src]
            kind = rec["kind"]
            n, k = int(rec["shape"][0]), int(rec["shape"][1])
            rot_in = int(rec.get("rot_in", 1))
            rot_out = int(rec.get("rot_out", 1))
            if kind == "packed":
                cname = rec["code"] if isinstance(rec["code"], str) else rec["code"]["code"]
                if cname not in CODE_BY_NAME:
                    raise ValueError(f"{src}: unknown FITQ2 code {cname!r}")
                cid, _kx4, words, _c, _u = CODE_BY_NAME[cname]
            elif kind == "plain8":
                cname = "plain8"
                cid, _kx4, words, _c, _u = CODE_BY_NAME["plain8"]
            else:
                raise ValueError(f"Unexpected kind={kind!r} for matrix {src!r}")
            sign_in_key = rec.get("signs_in") or rec.get("in_signs") or rec.get("sign_in")
            has_suh = rot_in > 1 and sign_in_key is not None
            has_svh = pool.has(f"{src}.out_signs")
            slab_len = ftq2_slab_size(n, k, words, has_suh, has_svh, False)
            ggml_ty, env_len = pick_envelope(n, k, slab_len, block_table=FTQ2_ENVELOPES)
            hist[str(cid)] = hist.get(str(cid), 0) + 1

            def make_prod(
                s_k: str = src, knd: str = kind, c_id: int = cid, rn: int = n, ck: int = k,
                ri: int = rot_in, ro: int = rot_out, sik: str | None = sign_in_key,
                h_svh: bool = has_svh, el: int = env_len,
            ) -> Callable[[], bytes]:
                def prod() -> bytes:
                    suh_b = None
                    if ri > 1 and sik is not None:
                        cand = f"{sik}.signs" if pool.has(f"{sik}.signs") else (sik if pool.has(sik) else f"signs.{sik}")
                        suh_b = np.ascontiguousarray(pool.array(cand), dtype="<u4").tobytes()
                    svh_b = np.ascontiguousarray(pool.array(f"{s_k}.out_signs"), dtype="<u4").tobytes() if h_svh else None
                    s_row = pool.array_f32(f"{s_k}.s_row")
                    if knd == "packed":
                        streams = np.ascontiguousarray(pool.array(f"{s_k}.streams"), dtype="<u4")
                        tiles = np.ascontiguousarray(streams.transpose(1, 0, 2))
                    else:
                        q_u8 = np.ascontiguousarray(pool.array(f"{s_k}.q"), dtype=np.uint8)
                        tiles = np.ascontiguousarray(
                            q_u8.reshape(rn // 16, 16, ck // 16, 16).transpose(0, 2, 1, 3)
                        ).view("<u4").reshape(rn // 16, ck // 16, 64)
                    slab = build_ftq2_slab(c_id, rn, ck, ri, ro, s_row, tiles, suh_b, svh_b, None, flags=0)
                    return slab + b"\x00" * (el - len(slab))
                return prod

            prov = {
                "dst": dst, "dims": [k, n], "ggml_type": ggml_ty, "src": src, "kind": kind,
                "code": cname, "code_id": cid, "shape_nk": [n, k], "rot_in": rot_in, "rot_out": rot_out,
                "slab_bytes": slab_len, "env_bytes": env_len,
            }
            plans.append(StreamingTensorPlan(dst, [n, k], ggml_ty, env_len, make_prod(), provenance=prov, hash_key="slab_sha256", hash_len=slab_len))

        def add_exact(src: str, dst: str, transform: str = "identity") -> None:
            if src not in records:
                raise KeyError(f"Expected exact record {src!r} for {dst!r}")
            if src in used:
                raise ValueError(f"Duplicate mapping of source record {src!r}")
            used.add(src)
            _dt, sh = pool.meta(src)
            out_sh = [sh[0], sh[2]] if (transform in ("squeeze_conv1d", "squeeze_conv1d_perm_v") and len(sh) == 3 and sh[1] == 1) else list(sh)
            nbytes = math.prod(out_sh) * 4

            def make_prod(s_k: str = src, tr: str = transform) -> Callable[[], bytes]:
                def prod() -> bytes:
                    arr = pool.array_f32(s_k)
                    if tr == "squeeze_conv1d" and arr.ndim == 3 and arr.shape[1] == 1:
                        arr = arr[:, 0, :]
                    elif tr != "identity":
                        raise ValueError(f"Unknown transform {tr!r}")
                    return np.ascontiguousarray(arr, dtype="<f4").tobytes()
                return prod

            prov = {
                "dst": dst, "dims": list(reversed(out_sh)), "ggml_type": GGML_TYPE_F32,
                "src": src, "kind": "exact", "transform": transform, "shape": out_sh, "bytes": nbytes,
            }
            plans.append(StreamingTensorPlan(dst, out_sh, GGML_TYPE_F32, nbytes, make_prod(), provenance=prov, hash_key="sha256"))

        # 1. Embeddings
        emb_src = "model.embed_tokens.weight"
        emb_rec = records[emb_src]
        if emb_rec["kind"] == "int8row":
            used.add(emb_src)
            nbytes = (vocab_size * d_model // 32) * 34
            def make_emb(s_k: str = emb_src) -> Callable[[], bytes]:
                def prod() -> bytes:
                    q_u8 = np.ascontiguousarray(pool.array(f"{s_k}.q"), dtype=np.uint8)
                    s_f16 = pool.array(f"{s_k}.scales")
                    if str(s_f16.dtype) != "float16":
                        s_f16 = s_f16.astype(np.float16)
                    return int8row_to_q8_0(q_u8, s_f16)
                return prod
            prov = {
                "dst": "token_embd.weight", "dims": [d_model, vocab_size], "ggml_type": GGML_TYPE_Q8_0,
                "src": emb_src, "kind": "int8row->Q8_0_lossless", "shape_nk": [vocab_size, d_model], "bytes": nbytes,
            }
            plans.append(StreamingTensorPlan("token_embd.weight", [vocab_size, d_model], GGML_TYPE_Q8_0, nbytes, make_emb(), provenance=prov, hash_key="sha256"))
        elif emb_rec["kind"] == "exact":
            add_exact(emb_src, "token_embd.weight")
        else:
            raise ValueError(f"Unsupported LFM3 embedding kind={emb_rec['kind']!r}")

        # 2. Final norm & optional untied head
        add_exact("model.embedding_norm.weight", "token_embd_norm.weight")
        if "lm_head.weight" in records:
            add_fitq("lm_head.weight", "output.weight")

        # 3. Layers
        kv_per_layer: list[int] = []
        sliding_per_layer: list[int] = []
        for l in range(n_layers):
            p = f"model.layers.{l}"
            lt = layer_types[l]
            add_exact(f"{p}.operator_norm.weight", f"blk.{l}.attn_norm.weight")
            add_exact(f"{p}.post_operator_norm.weight", f"blk.{l}.post_operator_norm.weight")
            add_exact(f"{p}.ffn_norm.weight", f"blk.{l}.ffn_norm.weight")
            add_exact(f"{p}.post_ffn_norm.weight", f"blk.{l}.post_ffn_norm.weight")
            if lt == "conv":
                kv_per_layer.append(0)
                sliding_per_layer.append(0)
                add_fitq(f"{p}.conv.in_proj.weight", f"blk.{l}.shortconv.in_proj.weight")
                add_fitq(f"{p}.conv.out_proj.weight", f"blk.{l}.shortconv.out_proj.weight")
                add_exact(f"{p}.conv.conv.weight", f"blk.{l}.shortconv.conv.weight", transform="squeeze_conv1d")
            elif lt in ("full_attention", "sliding_attention"):
                kv_per_layer.append(n_head_kv)
                sliding_per_layer.append(1 if lt == "sliding_attention" else 0)
                add_fitq(f"{p}.self_attn.q_proj.weight", f"blk.{l}.attn_q.weight")
                add_fitq(f"{p}.self_attn.k_proj.weight", f"blk.{l}.attn_k.weight")
                add_fitq(f"{p}.self_attn.v_proj.weight", f"blk.{l}.attn_v.weight")
                add_fitq(f"{p}.self_attn.o_proj.weight", f"blk.{l}.attn_output.weight")
                add_exact(f"{p}.self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight")
                add_exact(f"{p}.self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight")
                add_exact(f"{p}.self_attn.gate_proj.weight", f"blk.{l}.attn_head_gate.weight")
            else:
                raise ValueError(f"Unknown LFM3 layer_type={lt!r} at layer {l}")
            add_fitq(f"{p}.feed_forward.w1.weight", f"blk.{l}.ffn_gate.weight")
            add_fitq(f"{p}.feed_forward.w3.weight", f"blk.{l}.ffn_up.weight")
            add_fitq(f"{p}.feed_forward.w2.weight", f"blk.{l}.ffn_down.weight")

        excluded_other = [n for n, r in records.items() if n not in used and r.get("kind") != "signs"]
        if excluded_other:
            raise RuntimeError(f"Unaccounted LFM3 records in FITQ2 manifest: {excluded_other[:10]}")

        tok_json = json.loads((pack_dir / "tokenizer.json").read_text(encoding="utf-8"))
        tok_cfg = json.loads((pack_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        added = {int(t["id"]): t for t in tok_json.get("added_tokens", [])}
        tokens = [""] * vocab_size
        token_types = [1] * vocab_size
        for s, idx in tok_json["model"]["vocab"].items():
            if 0 <= idx < vocab_size:
                tokens[idx] = s
        for idx, info in added.items():
            if 0 <= idx < vocab_size:
                tokens[idx] = info["content"]
                token_types[idx] = 3 if info.get("special", False) else 4
        merges = [" ".join(m) if isinstance(m, list) else str(m) for m in tok_json["model"].get("merges", [])]

        def _added_id(tok_val: Any, default: int | None) -> int | None:
            if isinstance(tok_val, dict):
                tok_val = tok_val.get("content")
            if tok_val is not None:
                for idx, info in added.items():
                    if info.get("content") == tok_val:
                        return idx
            return default

        eos_id = _added_id(tok_cfg.get("eos_token"), 2)
        pad_id = _added_id(tok_cfg.get("pad_token"), eos_id)
        bos_id = _added_id(tok_cfg.get("bos_token"), None)

        kv_entries = [
            kv_bytes("general.architecture", GGUF_STRING, "lfm3"),
            kv_bytes("general.name", GGUF_STRING, out_gguf.stem),
            kv_bytes("general.alignment", GGUF_UINT32, 32),
            kv_bytes("lfm3.block_count", GGUF_UINT32, n_layers),
            kv_bytes("lfm3.context_length", GGUF_UINT32, int(cfg.get("max_position_embeddings", 262144))),
            kv_bytes("lfm3.embedding_length", GGUF_UINT32, d_model),
            kv_bytes("lfm3.feed_forward_length", GGUF_UINT32, d_ff),
            kv_bytes("lfm3.attention.head_count", GGUF_UINT32, n_head),
            kv_array("lfm3.attention.head_count_kv", GGUF_INT32, kv_per_layer),
            kv_array("lfm3.attention.sliding_layers", GGUF_INT32, sliding_per_layer),
            kv_bytes("lfm3.attention.sliding_window", GGUF_UINT32, sliding_window),
            kv_bytes("lfm3.attention.key_length", GGUF_UINT32, head_dim),
            kv_bytes("lfm3.attention.value_length", GGUF_UINT32, head_dim),
            kv_bytes("lfm3.attention.layer_norm_rms_epsilon", GGUF_FLOAT32, rms_eps),
            kv_bytes("lfm3.rope.dimension_count", GGUF_UINT32, n_rot_full),
            kv_bytes("lfm3.rope.freq_base", GGUF_FLOAT32, rope_theta_full),
            kv_bytes("lfm3.rope.dimension_count_swa", GGUF_UINT32, n_rot_swa),
            kv_bytes("lfm3.rope.freq_base_swa", GGUF_FLOAT32, rope_theta_swa),
            kv_bytes("lfm3.shortconv.l_cache", GGUF_UINT32, conv_l_cache),
            kv_bytes("snap.fitq2.version", GGUF_UINT32, 2),
            kv_bytes("snap.fitq2.swizzle", GGUF_STRING, "oryon_nt_kt_v1"),
            kv_bytes("snap.fitq2.dense_native", GGUF_UINT32, 1),
            kv_bytes("snap.fitq2.code_histogram", GGUF_STRING, json.dumps(hist, separators=(",", ":"))),
            kv_bytes("tokenizer.ggml.model", GGUF_STRING, "gpt2"),
            kv_bytes("tokenizer.ggml.pre", GGUF_STRING, "lfm2"),
            kv_array("tokenizer.ggml.tokens", GGUF_STRING, tokens),
            kv_array("tokenizer.ggml.token_type", GGUF_INT32, token_types),
            kv_array("tokenizer.ggml.merges", GGUF_STRING, merges),
            kv_bytes("tokenizer.ggml.eos_token_id", GGUF_UINT32, int(eos_id or 0)),
            kv_bytes("tokenizer.ggml.padding_token_id", GGUF_UINT32, int(pad_id or 0)),
            kv_bytes("tokenizer.ggml.add_bos_token", GGUF_BOOL, True),
        ]
        if bos_id is not None:
            kv_entries.append(kv_bytes("tokenizer.ggml.bos_token_id", GGUF_UINT32, int(bos_id)))
        tmpl = pack_dir / "chat_template.jinja"
        if tmpl.is_file():
            kv_entries.append(kv_bytes("tokenizer.chat_template", GGUF_STRING, tmpl.read_text(encoding="utf-8")))

        out_bytes, out_sha256 = write_gguf_streaming(out_gguf, kv_entries, plans, alignment=32)
        receipt = {
            "format": "misfit-fitq2-import/1",
            "source_format": "manifest_v2",
            "arch": "lfm3",
            "weights_sha256": manifest.get("weights_sha256"),
            "out_gguf": str(out_gguf.name),
            "out_gguf_bytes": out_bytes,
            "out_gguf_sha256": out_sha256,
            "n_tensors": len(plans),
            "code_histogram": hist,
            "elapsed_s": round(time.time() - t0, 2),
            "tensors": [p.provenance for p in plans if p.provenance is not None],
        }
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt
    finally:
        pool.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified streaming FITQ 2.0 importer for MISFIT")
    ap.add_argument("pack_dir", type=pathlib.Path, help="Input safetensors checkpoint directory")
    ap.add_argument("--format", choices=("auto", "exl3_fitq", "manifest_v2"), default="auto")
    ap.add_argument("--out-gguf", type=pathlib.Path, required=True, help="Output GGUF path")
    ap.add_argument("--out-torc", type=pathlib.Path, default=None, help="Optional output .torc path (runs misfit convert-gguf + check)")
    ap.add_argument("--misfit-bin", type=pathlib.Path, default=None, help="Path to misfit CLI binary")
    ap.add_argument("--receipt", type=pathlib.Path, required=True, help="Output JSON provenance receipt")
    ap.add_argument("--template-gguf", type=pathlib.Path, default=None, help="Optional GGUF template for verbatim metadata/tokenizer")
    ap.add_argument("--mtp-overlay", type=pathlib.Path, default=None, help="Optional BF16 s125 MTP overlay safetensors")
    ap.add_argument("--no-mtp", action="store_true", help="Exclude native blk.40 MTP tensors")
    ap.add_argument("--embed-bf16", type=pathlib.Path, default=None, help="Optional BF16 embedding override safetensors (e.g. Gemma 4 FLARE fitq2-embedding-bf16.safetensors)")
    ap.add_argument("--skip-overlay-sha256", action="store_true")
    ap.add_argument("--allow-sparse-experts", action="store_true", help="Allow incomplete experts (tests only)")
    args = ap.parse_args()

    fmt = args.format
    if fmt == "auto":
        if (args.pack_dir / "fitq_manifest.json").is_file():
            fmt = "manifest_v2"
        elif (args.pack_dir / "quantization_config.json").is_file():
            fmt = "exl3_fitq"
        else:
            raise SystemExit(f"Cannot auto-detect format in {args.pack_dir} (expected fitq_manifest.json or quantization_config.json)")

    if fmt == "exl3_fitq":
        receipt = import_exl3_fitq(
            args.pack_dir,
            args.out_gguf,
            args.receipt,
            template_gguf=args.template_gguf,
            include_mtp=not args.no_mtp,
            mtp_overlay=args.mtp_overlay,
            skip_overlay_sha256=args.skip_overlay_sha256,
            allow_sparse_experts=args.allow_sparse_experts,
            embed_bf16=args.embed_bf16,
        )
    else:
        cfg_p = args.pack_dir / "config.json"
        mtype = json.loads(cfg_p.read_text(encoding="utf-8")).get("model_type") if cfg_p.is_file() else None
        if mtype == "lfm3":
            receipt = import_lfm3(args.pack_dir, args.out_gguf, args.receipt)
        else:
            receipt = import_manifest_v2(args.pack_dir, args.out_gguf, args.receipt)

    print(
        f"Imported ({fmt}/{receipt.get('arch', 'unknown')}): {args.out_gguf.name} "
        f"({receipt['out_gguf_bytes'] / (1 << 20):.1f} MiB, {receipt['n_tensors']} tensors) in {receipt['elapsed_s']}s",
        flush=True,
    )

    if args.out_torc is not None:
        if args.misfit_bin is None:
            raise SystemExit("--misfit-bin is required when --out-torc is set")
        mb, gg, tc = str(args.misfit_bin), str(args.out_gguf), str(args.out_torc)
        for cmd in (
            [mb, "plan", gg],
            [mb, "convert-gguf", gg, tc, "--hash-source"],
            [mb, "check", tc],
            [mb, "check", tc, "--against", gg],
            [mb, "info", tc],
        ):
            print("+", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        receipt["out_torc"] = args.out_torc.name
        receipt["out_torc_bytes"] = args.out_torc.stat().st_size
        receipt["out_torc_sha256"] = sha256_file(args.out_torc)
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
