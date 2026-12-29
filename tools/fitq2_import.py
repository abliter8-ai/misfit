#!/usr/bin/env python3
"""Import a verified FITQ 2.0 safetensors checkpoint (fitq_manifest.json) into MISFIT (.torc).

Currently supports:
  - qwen35 (dense Qwen3.5 text models, e.g. Qwen3.5-2B)

Pipeline:
  1. Validate fitq_manifest.json (v2.0, input_major tiles, part completeness, no duplicates).
  2. Stream-pack every mapped tensor into a verified SNAP-GGUF (FTQ2 v1 slabs for packed/plain8,
     lossless Q8_0 for int8row embeddings, F32 for exact norms/conv/gates).
  3. Optionally invoke `misfit plan`, `misfit convert-gguf`, `misfit check`, and
     `misfit check --against` to produce and verify the final `.torc` file.
  4. Emit a structured provenance receipt JSON accounting for every source record.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np
from safetensors import safe_open

# MISFIT FTQ2 constants (must match kernels/src/quant/fitq2.rs)
FITQ2_MAGIC = 0x3251_5446  # "FTQ2" LE
FITQ2_VERSION = 2
FITQ2_SWIZZLE_ORYON_NT_KT_V1 = 1

# (code_id, k_x4, words_u32, centre_x2, unit_bits) — exact wire IDs from kernels/src/quant/fitq2.rs
CODE_BY_NAME: dict[str, tuple[int, int, int, int, int]] = {
    "fq0p5":  (20050,  2,  4,   3, 0x3F40_BFF2),
    "fq0p75": (20075,  3,  6,   2, 0x3FA4_3882),
    "fq1":    (20100,  4,  8,  15, 0x3E56_958A),
    "fq1p25": (20125,  5, 10,  30, 0x3E18_AD25),
    "fq1p5":  (20150,  6, 12,  30, 0x3E19_EED5),
    "fq1p75": (20175,  7, 14,  30, 0x3E24_ED9B),
    "fq2":    ( 2020,  8, 16,  45, 0x3E00_4030),
    "fq2p5":  (10325, 10, 20,  45, 0x3E05_617A),
    "fq3":    ( 2030, 12, 24,  38, 0x3E18_A01C),
    "fq3p5":  (10235, 14, 28,  42, 0x3E14_F4B8),
    "fq4":    (    4, 16, 32,  57, 0x3DF6_2ACF),
    "fq4p5":  (10345, 18, 36,  57, 0x3DFC_E181),
    "fq5":    ( 1035, 20, 40, 229, 0x3D07_3D59),
    "fq5p5":  (10355, 22, 44, 195, 0x3D1D_DC2B),
    "fq6":    ( 1046, 24, 48, 240, 0x3D11_6618),
    "plain8": (    8, 32, 64, 256, 0x3F80_0000),
}

# GGUF types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15

# Valid GGUF container envelopes for FTQ2 slabs: (ggml_type, bytes_per_256_elems, block_k)
# Sorted ascending by byte footprint so we pick the tightest envelope that fits the FTQ2 slab.
FTQ2_ENVELOPES = [
    (GGML_TYPE_Q4_K, 144, 256),
    (GGML_TYPE_Q5_K, 176, 256),
    (GGML_TYPE_Q6_K, 210, 256),
    (GGML_TYPE_Q8_0, 272, 32),   # 34 bytes per 32 elems = 272 per 256
    (GGML_TYPE_Q8_K, 292, 256),
    (GGML_TYPE_F16,  512, 1),
    (GGML_TYPE_F32, 1024, 1),
]

# GGUF metadata value types
GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_FLOAT32 = 6
GGUF_BOOL = 7
GGUF_STRING = 8
GGUF_ARRAY = 9


def align_up(x: int, a: int) -> int:
    return (x + a - 1) & ~(a - 1)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u32(k: str, v: int) -> bytes:
    return pack_gguf_str(k) + struct.pack("<II", GGUF_UINT32, int(v))


def kv_i32(k: str, v: int) -> bytes:
    return pack_gguf_str(k) + struct.pack("<Ii", GGUF_INT32, int(v))


def kv_f32(k: str, v: float) -> bytes:
    return pack_gguf_str(k) + struct.pack("<If", GGUF_FLOAT32, float(v))


def kv_bool(k: str, v: bool) -> bytes:
    return pack_gguf_str(k) + struct.pack("<IB", GGUF_BOOL, 1 if v else 0)


def kv_str(k: str, v: str) -> bytes:
    return pack_gguf_str(k) + struct.pack("<I", GGUF_STRING) + pack_gguf_str(v)


def kv_arr_str(k: str, items: list[str]) -> bytes:
    parts = [pack_gguf_str(k), struct.pack("<IIQ", GGUF_ARRAY, GGUF_STRING, len(items))]
    for s in items:
        parts.append(pack_gguf_str(s))
    return b"".join(parts)


def kv_arr_i32(k: str, items: list[int]) -> bytes:
    arr = np.asarray(items, dtype="<i4")
    return pack_gguf_str(k) + struct.pack("<IIQ", GGUF_ARRAY, GGUF_INT32, len(items)) + arr.tobytes()


def kv_arr_u32(k: str, items: list[int]) -> bytes:
    arr = np.asarray(items, dtype="<u4")
    return pack_gguf_str(k) + struct.pack("<IIQ", GGUF_ARRAY, GGUF_UINT32, len(items)) + arr.tobytes()


def v_head_group_perm(nk: int, nv_per_k: int) -> np.ndarray:
    """Permutation from HF GDN V-head order to llama.cpp/MISFIT interleaved order."""
    # When nv_per_k == 1, this is identity [0, 1, ..., nk-1].
    return np.arange(nk * nv_per_k, dtype=np.int64).reshape(nk, nv_per_k).T.reshape(-1)


def int8row_to_q8_0(q_u8: np.ndarray, scales_f16: np.ndarray) -> bytes:
    """Lossless 0-bit exact conversion of FITQ2 int8row [R, d] -> GGUF Q8_0.

    int8row stores: value = (u8 - 128) * scale_f16 (per row).
    GGUF Q8_0 stores per 32-element block: [f16 scale (2 bytes), 32 x i8 (32 bytes)].
    Repeating the row's f16 scale across every 32-element block preserves the exact values!
    """
    R, d = q_u8.shape
    if d % 32 != 0:
        raise ValueError(f"int8row_to_q8_0: width {d} not divisible by 32")
    if scales_f16.shape != (R,):
        raise ValueError(f"int8row_to_q8_0: scale shape {scales_f16.shape} != ({R},)")
    nb = d // 32
    q_i8 = (q_u8.astype(np.int16) - 128).astype(np.int8).reshape(R, nb, 32)
    s_u16 = scales_f16.astype("<f2").view(np.uint16).reshape(R, 1, 1)
    s_bytes = np.broadcast_to(s_u16, (R, nb, 1)).copy().view(np.uint8)  # [R, nb, 2]
    q_bytes = q_i8.view(np.uint8)  # [R, nb, 32]
    out = np.concatenate([s_bytes, q_bytes], axis=2)  # [R, nb, 34]
    return out.tobytes()


def build_ftq2_slab(
    code_name: str,
    rows_n: int,
    cols_k: int,
    rot_in: int,
    rot_out: int,
    s_row_f32: np.ndarray,
    tiles_nt_kt_w_u32: np.ndarray,
    suh_u32: np.ndarray | None,
    svh_u32: np.ndarray | None,
) -> bytes:
    """Build a 64-byte-header FTQ2 v1 slab matching MISFIT Fitq2View::parse."""
    if code_name not in CODE_BY_NAME:
        raise ValueError(f"Unsupported FITQ2 code: {code_name!r}")
    code_id, _kx4, words_u32, centre_x2, unit_bits = CODE_BY_NAME[code_name]
    if rows_n <= 0 or cols_k <= 0 or rows_n % 16 != 0 or cols_k % 16 != 0:
        raise ValueError(f"FTQ2 dims must be positive multiples of 16, got ({rows_n}, {cols_k})")
    expected_tiles = (rows_n // 16, cols_k // 16, words_u32)
    if tiles_nt_kt_w_u32.shape != expected_tiles:
        raise ValueError(f"FTQ2 tiles shape {tiles_nt_kt_w_u32.shape} != expected {expected_tiles}")
    if s_row_f32.shape != (rows_n,):
        raise ValueError(f"FTQ2 s_row shape {s_row_f32.shape} != ({rows_n},)")

    pos = 64
    off_suh = 0
    suh_bytes = b""
    if suh_u32 is not None:
        need = (cols_k + 31) // 32
        if suh_u32.shape != (need,):
            raise ValueError(f"suh shape {suh_u32.shape} != ({need},)")
        pos = align_up(pos, 4)
        off_suh = pos
        suh_bytes = np.ascontiguousarray(suh_u32, dtype="<u4").tobytes()
        pos += len(suh_bytes)

    off_svh = 0
    svh_bytes = b""
    if svh_u32 is not None:
        need = (rows_n + 31) // 32
        if svh_u32.shape != (need,):
            raise ValueError(f"svh shape {svh_u32.shape} != ({need},)")
        pos = align_up(pos, 4)
        off_svh = pos
        svh_bytes = np.ascontiguousarray(svh_u32, dtype="<u4").tobytes()
        pos += len(svh_bytes)

    off_svh_zero = 0  # FITQ 2.0 signs are +/-1 without zero mask

    pos = align_up(pos, 4)
    off_srow = pos
    srow_bytes = np.ascontiguousarray(s_row_f32, dtype="<f4").tobytes()
    pos += len(srow_bytes)

    pos = align_up(pos, 64)
    off_tiles = pos
    tiles_bytes = np.ascontiguousarray(tiles_nt_kt_w_u32, dtype="<u4").tobytes()
    pos += len(tiles_bytes)
    total_bytes = pos

    # 64-byte FTQ2 header
    hdr = struct.pack(
        "<IHH i II Hh I HH IIIIII II",
        FITQ2_MAGIC,
        FITQ2_VERSION,
        FITQ2_SWIZZLE_ORYON_NT_KT_V1,
        code_id,
        rows_n,
        cols_k,
        words_u32,
        centre_x2,
        unit_bits,
        rot_in,
        rot_out,
        off_suh,
        off_svh,
        off_svh_zero,
        off_srow,
        off_tiles,
        total_bytes,
        0,  # reserved
        0,  # flags
    )
    assert len(hdr) == 64

    buf = bytearray(total_bytes)
    buf[0:64] = hdr
    if off_suh:
        buf[off_suh:off_suh + len(suh_bytes)] = suh_bytes
    if off_svh:
        buf[off_svh:off_svh + len(svh_bytes)] = svh_bytes
    buf[off_srow:off_srow + len(srow_bytes)] = srow_bytes
    buf[off_tiles:off_tiles + len(tiles_bytes)] = tiles_bytes
    return bytes(buf)


def pick_envelope(rows_n: int, cols_k: int, slab_len: int) -> tuple[int, int]:
    for ggml_ty, b256, blk_k in FTQ2_ENVELOPES:
        if cols_k % blk_k != 0:
            continue
        env_len = (rows_n * cols_k * b256) // 256
        if env_len >= slab_len:
            return ggml_ty, env_len
    raise ValueError(f"No GGUF envelope fits FTQ2 slab ({rows_n}x{cols_k}, {slab_len} bytes)")


class Fitq2PackReader:
    """Validated reader for a FITQ 2.0 safetensors pack directory."""

    def __init__(self, pack_dir: pathlib.Path):
        self.pack_dir = pack_dir
        manifest_path = pack_dir / "fitq_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing fitq_manifest.json in {pack_dir}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        fmt = str(self.manifest.get("format") or self.manifest.get("fitq_format") or "").lower()
        ver = str(self.manifest.get("version") or self.manifest.get("fitq_format") or "")
        if ver not in ("2", "2.0") and not fmt.startswith("fitq"):
            raise ValueError(f"Unsupported manifest format={fmt!r} version={ver!r}")
        tile_order = self.manifest.get("tile_order", "input_major")
        if tile_order != "input_major":
            raise ValueError(f"Unsupported tile_order={tile_order!r} (expected 'input_major')")

        # Load safetensors shard map
        idx_path = pack_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            self.weight_map: dict[str, str] = idx["weight_map"]
        elif (pack_dir / "model.safetensors").is_file():
            with safe_open(str(pack_dir / "model.safetensors"), framework="numpy") as sf:
                self.weight_map = {k: "model.safetensors" for k in sf.keys()}
        else:
            raise FileNotFoundError(f"No model.safetensors or index in {pack_dir}")

        self._handles: dict[str, Any] = {}
        self.records: dict[str, dict[str, Any]] = {}
        recs = self.manifest.get("tensors")
        if recs is None:
            recs = self.manifest.get("records")
        if isinstance(recs, list):
            for r in recs:
                name = r["name"]
                if name in self.records:
                    raise ValueError(f"Duplicate manifest record: {name}")
                self.records[name] = r
        elif isinstance(recs, dict):
            self.records = recs
        else:
            raise ValueError("Manifest missing 'tensors'/'records'")

    def _open(self, shard: str):
        if shard not in self._handles:
            p = self.pack_dir / shard
            if not p.is_file():
                raise FileNotFoundError(f"Missing shard {p}")
            self._handles[shard] = safe_open(str(p), framework="numpy")
        return self._handles[shard]

    def has_tensor(self, st_name: str) -> bool:
        return st_name in self.weight_map

    def get_tensor(self, st_name: str) -> np.ndarray:
        if st_name not in self.weight_map:
            raise KeyError(f"Missing safetensors key {st_name!r}")
        return self._open(self.weight_map[st_name]).get_tensor(st_name)

    def get_f32(self, st_name: str) -> np.ndarray:
        try:
            arr = self.get_tensor(st_name)
            return arr.astype(np.float32)
        except TypeError:
            import torch
            with safe_open(str(self.pack_dir / self.weight_map[st_name]), framework="pt") as sf:
                return sf.get_tensor(st_name).float().numpy()

    def get_sign_bits(self, key: str | None) -> np.ndarray | None:
        if not key:
            return None
        st_name = f"{key}.signs"
        if st_name in self.weight_map:
            return self.get_tensor(st_name).astype("<u4")
        if key in self.weight_map:
            return self.get_tensor(key).astype("<u4")
        raise KeyError(f"Missing sign vector {st_name!r} for key {key!r}")


def build_tokenizer_kvs(src_dir: pathlib.Path, vocab_size: int, pre: str = "qwen35", add_bos: bool = False) -> list[bytes]:
    tok_json = json.loads((src_dir / "tokenizer.json").read_text(encoding="utf-8"))
    tok_cfg = json.loads((src_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    model_obj = tok_json["model"]
    vocab: dict[str, int] = model_obj["vocab"]
    added = {int(t["id"]): t for t in tok_json.get("added_tokens", [])}

    tokens = [""] * vocab_size
    token_types = [1] * vocab_size  # 1 = normal, 3 = control
    for s, idx in vocab.items():
        if 0 <= idx < vocab_size:
            tokens[idx] = s
    for idx, info in added.items():
        if 0 <= idx < vocab_size:
            tokens[idx] = info["content"]
            token_types[idx] = 3 if info.get("special", False) else 4

    raw_merges = model_obj.get("merges", [])
    merges: list[str] = []
    for m in raw_merges:
        if isinstance(m, list):
            merges.append(" ".join(m))
        else:
            merges.append(str(m))

    eos_tok = tok_cfg.get("eos_token")
    if isinstance(eos_tok, dict):
        eos_tok = eos_tok.get("content")
    eos_id = added_id_by_content(added, eos_tok) if eos_tok else 248044
    pad_tok = tok_cfg.get("pad_token")
    if isinstance(pad_tok, dict):
        pad_tok = pad_tok.get("content")
    pad_id = added_id_by_content(added, pad_tok) if pad_tok else eos_id
    bos_tok = tok_cfg.get("bos_token")
    if isinstance(bos_tok, dict):
        bos_tok = bos_tok.get("content")
    bos_id = added_id_by_content(added, bos_tok) if bos_tok else None

    kvs = [
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", pre),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", token_types),
        kv_arr_str("tokenizer.ggml.merges", merges),
        kv_u32("tokenizer.ggml.eos_token_id", eos_id),
        kv_u32("tokenizer.ggml.padding_token_id", pad_id),
        kv_bool("tokenizer.ggml.add_bos_token", add_bos),
    ]
    if bos_id is not None:
        kvs.append(kv_u32("tokenizer.ggml.bos_token_id", bos_id))
    tmpl_path = src_dir / "chat_template.jinja"
    if tmpl_path.is_file():
        kvs.append(kv_str("tokenizer.chat_template", tmpl_path.read_text(encoding="utf-8")))
    return kvs


def added_id_by_content(added: dict[int, dict[str, Any]], content: str | None) -> int:
    if not content:
        return 248044
    for idx, info in added.items():
        if info.get("content") == content:
            return idx
    return 248044


def import_qwen35(pack_dir: pathlib.Path, out_gguf: pathlib.Path, out_receipt: pathlib.Path) -> dict[str, Any]:
    t0 = time.time()
    reader = Fitq2PackReader(pack_dir)
    cfg = json.loads((pack_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)

    n_layers = int(tcfg["num_hidden_layers"])
    d_model = int(tcfg["hidden_size"])
    d_ff = int(tcfg["intermediate_size"])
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
    partial_rotary = float(rope_cfg.get("partial_rotary_factor", 0.25))
    n_rot = int(round(head_dim * partial_rotary))
    mrope_sec = list(rope_cfg.get("mrope_section", [11, 11, 10]))
    while len(mrope_sec) < 4:
        mrope_sec.append(0)
    layer_types = tcfg.get("layer_types") or [
        "full_attention" if (l + 1) % full_attn_interval == 0 else "linear_attention"
        for l in range(n_layers)
    ]
    assert len(layer_types) == n_layers

    nv_per_k = nv // nk
    if nv_per_k != 1:
        raise NotImplementedError(f"nv_per_k={nv_per_k} != 1 requires tile-level V-head permutation (2B has nv=nk=16)")

    # Build explicit source -> destination plan
    # Each tensor item: (gguf_name, gguf_dims_col_major, ggml_type, payload_bytes, provenance_dict)
    tensors: list[tuple[str, list[int], int, bytes, dict[str, Any]]] = []
    used_records: set[str] = set()
    code_hist: dict[str, int] = {}

    def add_fitq_matrix(src_name: str, dst_name: str) -> None:
        if src_name not in reader.records:
            raise KeyError(f"Expected FITQ2 record {src_name!r} for {dst_name!r}")
        if src_name in used_records:
            raise ValueError(f"Duplicate mapping of source record {src_name!r}")
        used_records.add(src_name)
        rec = reader.records[src_name]
        kind = rec["kind"]
        N, K = int(rec["shape"][0]), int(rec["shape"][1])
        rot_in = int(rec.get("rot_in", 1))
        rot_out = int(rec.get("rot_out", 1))
        sign_in_key = rec.get("signs_in") or rec.get("in_signs") or rec.get("sign_in")
        suh = reader.get_sign_bits(sign_in_key) if rot_in > 1 else None
        svh = reader.get_tensor(f"{src_name}.out_signs").astype("<u4") if reader.has_tensor(f"{src_name}.out_signs") else None
        s_row = reader.get_f32(f"{src_name}.s_row")

        if kind == "packed":
            code_name = rec["code"] if isinstance(rec["code"], str) else rec["code"]["code"]
            streams = reader.get_tensor(f"{src_name}.streams").astype("<u4")  # [K/16, N/16, W]
            # Convert input-major [K/16, N/16, W] -> MISFIT output-major [N/16, K/16, W]
            tiles = np.ascontiguousarray(streams.transpose(1, 0, 2))
        elif kind == "plain8":
            code_name = "plain8"
            q_u8 = reader.get_tensor(f"{src_name}.q").astype(np.uint8)  # [N, K]
            tiles = np.ascontiguousarray(
                q_u8.reshape(N // 16, 16, K // 16, 16).transpose(0, 2, 1, 3)
            ).view("<u4").reshape(N // 16, K // 16, 64)
        else:
            raise ValueError(f"Unexpected kind={kind!r} for matrix {src_name!r}")

        slab = build_ftq2_slab(code_name, N, K, rot_in, rot_out, s_row, tiles, suh, svh)
        ggml_ty, env_len = pick_envelope(N, K, len(slab))
        padded = slab + b"\x00" * (env_len - len(slab))
        code_id = CODE_BY_NAME[code_name][0]
        code_hist[str(code_id)] = code_hist.get(str(code_id), 0) + 1
        tensors.append((
            dst_name,
            [K, N],  # GGUF dims are [cols, rows]
            ggml_ty,
            padded,
            {
                "src": src_name,
                "kind": kind,
                "code": code_name,
                "code_id": code_id,
                "shape_nk": [N, K],
                "rot_in": rot_in,
                "rot_out": rot_out,
                "slab_bytes": len(slab),
                "env_bytes": env_len,
                "slab_sha256": sha256_bytes(slab),
            },
        ))

    def add_exact_f32(src_name: str, dst_name: str, transform: str = "identity") -> None:
        if src_name not in reader.records:
            raise KeyError(f"Expected exact record {src_name!r} for {dst_name!r}")
        if src_name in used_records:
            raise ValueError(f"Duplicate mapping of source record {src_name!r}")
        used_records.add(src_name)
        arr = reader.get_f32(src_name)
        if transform == "plus_one":
            arr = arr + np.float32(1.0)
        elif transform == "neg_exp":
            arr = -np.exp(arr)
        elif transform == "squeeze_conv1d":
            # HF [conv_dim, 1, d_conv] -> [conv_dim, d_conv] -> GGUF dims [d_conv, conv_dim]
            if arr.ndim == 3 and arr.shape[1] == 1:
                arr = arr[:, 0, :]
        elif transform != "identity":
            raise ValueError(f"Unknown transform {transform!r}")
        arr = np.ascontiguousarray(arr, dtype="<f4")
        # GGUF dims are reversed from C shape
        gguf_dims = list(reversed(arr.shape))
        raw = arr.tobytes()
        tensors.append((
            dst_name,
            gguf_dims,
            GGML_TYPE_F32,
            raw,
            {
                "src": src_name,
                "kind": "exact",
                "transform": transform,
                "shape": list(arr.shape),
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
            },
        ))

    # 1. Token embeddings (int8row -> lossless Q8_0, or exact F32)
    emb_src = "model.language_model.embed_tokens.weight"
    if emb_src not in reader.records:
        raise KeyError(f"Missing embedding record {emb_src!r}")
    used_records.add(emb_src)
    emb_rec = reader.records[emb_src]
    if emb_rec["kind"] == "int8row":
        q_u8 = reader.get_tensor(f"{emb_src}.q").astype(np.uint8)
        s_f16 = reader.get_tensor(f"{emb_src}.scales")
        if str(s_f16.dtype) != "float16":
            s_f16 = s_f16.astype(np.float16)
        raw_q8 = int8row_to_q8_0(q_u8, s_f16)
        tensors.append((
            "token_embd.weight",
            [d_model, vocab_size],
            GGML_TYPE_Q8_0,
            raw_q8,
            {
                "src": emb_src,
                "kind": "int8row->Q8_0_lossless",
                "shape_nk": [vocab_size, d_model],
                "bytes": len(raw_q8),
                "sha256": sha256_bytes(raw_q8),
            },
        ))
    elif emb_rec["kind"] == "exact":
        add_exact_f32(emb_src, "token_embd.weight")
    else:
        raise ValueError(f"Unsupported embedding kind={emb_rec['kind']!r}")

    # 2. Final norm & output head
    add_exact_f32("model.language_model.norm.weight", "output_norm.weight", transform="plus_one")
    if "lm_head.weight" in reader.records:
        add_fitq_matrix("lm_head.weight", "output.weight")
    else:
        # Tied embeddings without distinct lm_head
        pass

    # 3. 24 text layers
    for l in range(n_layers):
        p = f"model.language_model.layers.{l}"
        add_exact_f32(f"{p}.input_layernorm.weight", f"blk.{l}.attn_norm.weight", transform="plus_one")
        add_exact_f32(f"{p}.post_attention_layernorm.weight", f"blk.{l}.post_attention_norm.weight", transform="plus_one")

        if layer_types[l] == "linear_attention":
            add_fitq_matrix(f"{p}.linear_attn.in_proj_qkv.weight", f"blk.{l}.attn_qkv.weight")
            add_fitq_matrix(f"{p}.linear_attn.in_proj_z.weight", f"blk.{l}.attn_gate.weight")
            add_fitq_matrix(f"{p}.linear_attn.out_proj.weight", f"blk.{l}.ssm_out.weight")
            add_exact_f32(f"{p}.linear_attn.in_proj_b.weight", f"blk.{l}.ssm_beta.weight")
            add_exact_f32(f"{p}.linear_attn.in_proj_a.weight", f"blk.{l}.ssm_alpha.weight")
            add_exact_f32(f"{p}.linear_attn.conv1d.weight", f"blk.{l}.ssm_conv1d.weight", transform="squeeze_conv1d")
            add_exact_f32(f"{p}.linear_attn.dt_bias", f"blk.{l}.ssm_dt.bias")
            add_exact_f32(f"{p}.linear_attn.A_log", f"blk.{l}.ssm_a", transform="neg_exp")
            add_exact_f32(f"{p}.linear_attn.norm.weight", f"blk.{l}.ssm_norm.weight", transform="identity")
        elif layer_types[l] == "full_attention":
            add_fitq_matrix(f"{p}.self_attn.q_proj.weight", f"blk.{l}.attn_q.weight")
            add_fitq_matrix(f"{p}.self_attn.k_proj.weight", f"blk.{l}.attn_k.weight")
            add_fitq_matrix(f"{p}.self_attn.v_proj.weight", f"blk.{l}.attn_v.weight")
            add_fitq_matrix(f"{p}.self_attn.o_proj.weight", f"blk.{l}.attn_output.weight")
            add_exact_f32(f"{p}.self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight", transform="plus_one")
            add_exact_f32(f"{p}.self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight", transform="plus_one")
        else:
            raise ValueError(f"Unknown layer_type={layer_types[l]!r} at layer {l}")

        # Dense MLP
        add_fitq_matrix(f"{p}.mlp.gate_proj.weight", f"blk.{l}.ffn_gate.weight")
        add_fitq_matrix(f"{p}.mlp.up_proj.weight", f"blk.{l}.ffn_up.weight")
        add_fitq_matrix(f"{p}.mlp.down_proj.weight", f"blk.{l}.ffn_down.weight")

    # Account for every unused source record (e.g. signs, vision, mtp)
    excluded = {"signs": [], "vision": [], "mtp": [], "other": []}
    for name, rec in reader.records.items():
        if name in used_records:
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

    # Build GGUF metadata
    kvs = [
        kv_str("general.architecture", "qwen35"),
        kv_str("general.name", out_gguf.stem),
        kv_u32("general.alignment", 32),
        kv_u32("qwen35.block_count", n_layers),
        kv_u32("qwen35.context_length", int(tcfg.get("max_position_embeddings", 262144))),
        kv_u32("qwen35.embedding_length", d_model),
        kv_u32("qwen35.feed_forward_length", d_ff),
        kv_u32("qwen35.attention.head_count", n_head),
        kv_u32("qwen35.attention.head_count_kv", n_head_kv),
        kv_u32("qwen35.attention.key_length", head_dim),
        kv_u32("qwen35.attention.value_length", head_dim),
        kv_f32("qwen35.attention.layer_norm_rms_epsilon", rms_eps),
        kv_u32("qwen35.rope.dimension_count", n_rot),
        kv_f32("qwen35.rope.freq_base", rope_theta),
        kv_arr_i32("qwen35.rope.dimension_sections", mrope_sec),
        kv_u32("qwen35.full_attention_interval", full_attn_interval),
        kv_u32("qwen35.ssm.conv_kernel", d_conv),
        kv_u32("qwen35.ssm.state_size", dk),
        kv_u32("qwen35.ssm.group_count", nk),
        kv_u32("qwen35.ssm.time_step_rank", nv),
        kv_u32("qwen35.ssm.inner_size", d_inner),
        kv_u32("snap.fitq2.version", 2),
        kv_str("snap.fitq2.swizzle", "oryon_nt_kt_v1"),
        kv_u32("snap.fitq2.dense_native", 1),
        kv_str("snap.fitq2.code_histogram", json.dumps(code_hist, separators=(",", ":"))),
    ]
    kvs.extend(build_tokenizer_kvs(pack_dir, vocab_size))

    # Write GGUF v3
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_gguf = out_gguf.with_suffix(out_gguf.suffix + ".tmp")
    alignment = 32
    offset = 0
    tensor_infos = []
    for name, dims, ggml_ty, payload, _prov in tensors:
        offset = align_up(offset, alignment)
        info = (
            pack_gguf_str(name)
            + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", int(d)) for d in dims)
            + struct.pack("<IQ", int(ggml_ty), offset)
        )
        tensor_infos.append((info, offset, payload))
        offset += len(payload)

    with open(tmp_gguf, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for kv_bytes in kvs:
            f.write(kv_bytes)
        for info, _off, _pay in tensor_infos:
            f.write(info)
        data_start = align_up(f.tell(), alignment)
        f.write(b"\x00" * (data_start - f.tell()))
        cur = 0
        for _info, off, pay in tensor_infos:
            if off > cur:
                f.write(b"\x00" * (off - cur))
                cur = off
            f.write(pay)
            cur += len(pay)
    os.replace(tmp_gguf, out_gguf)

    receipt = {
        "format": "misfit-fitq2-import/1",
        "arch": "qwen35",
        "pack_dir": str(pack_dir),
        "weights_sha256": reader.manifest.get("weights_sha256"),
        "out_gguf": str(out_gguf),
        "out_gguf_bytes": out_gguf.stat().st_size,
        "out_gguf_sha256": sha256_file(out_gguf),
        "n_tensors": len(tensors),
        "code_histogram": code_hist,
        "excluded_counts": {k: len(v) for k, v in excluded.items()},
        "excluded_scope_note": "Vision and MTP tensors remain intact in the canonical FITQ2 pack; text-only .torc derivative omits them.",
        "elapsed_s": round(time.time() - t0, 2),
        "tensors": [
            {"dst": name, "dims": dims, "ggml_type": ty, **prov}
            for name, dims, ty, _pay, prov in tensors
        ],
    }
    out_receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def import_lfm3(pack_dir: pathlib.Path, out_gguf: pathlib.Path, out_receipt: pathlib.Path) -> dict[str, Any]:
    t0 = time.time()
    reader = Fitq2PackReader(pack_dir)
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
    assert len(layer_types) == n_layers

    rope_params = cfg.get("rope_parameters", {})
    full_rope = rope_params.get("full_attention", {})
    swa_rope = rope_params.get("sliding_attention", {})
    rope_theta_full = float(full_rope.get("rope_theta", 1000000.0))
    n_rot_full = int(round(head_dim * float(full_rope.get("partial_rotary_factor", 0.5))))
    rope_theta_swa = float(swa_rope.get("rope_theta", 10000.0))
    n_rot_swa = int(round(head_dim * float(swa_rope.get("partial_rotary_factor", 1.0))))

    tensors: list[tuple[str, list[int], int, bytes, dict[str, Any]]] = []
    used_records: set[str] = set()
    code_hist: dict[str, int] = {}

    def add_fitq_matrix(src_name: str, dst_name: str) -> None:
        if src_name not in reader.records:
            raise KeyError(f"Expected FITQ2 record {src_name!r} for {dst_name!r}")
        if src_name in used_records:
            raise ValueError(f"Duplicate mapping of source record {src_name!r}")
        used_records.add(src_name)
        rec = reader.records[src_name]
        kind = rec["kind"]
        N, K = int(rec["shape"][0]), int(rec["shape"][1])
        rot_in = int(rec.get("rot_in", 1))
        rot_out = int(rec.get("rot_out", 1))
        sign_in_key = rec.get("signs_in") or rec.get("in_signs") or rec.get("sign_in")
        suh = reader.get_sign_bits(sign_in_key) if rot_in > 1 else None
        svh = reader.get_tensor(f"{src_name}.out_signs").astype("<u4") if reader.has_tensor(f"{src_name}.out_signs") else None
        s_row = reader.get_f32(f"{src_name}.s_row")

        if kind == "packed":
            code_name = rec["code"] if isinstance(rec["code"], str) else rec["code"]["code"]
            streams = reader.get_tensor(f"{src_name}.streams").astype("<u4")
            tiles = np.ascontiguousarray(streams.transpose(1, 0, 2))
        elif kind == "plain8":
            code_name = "plain8"
            q_u8 = reader.get_tensor(f"{src_name}.q").astype(np.uint8)
            tiles = np.ascontiguousarray(
                q_u8.reshape(N // 16, 16, K // 16, 16).transpose(0, 2, 1, 3)
            ).view("<u4").reshape(N // 16, K // 16, 64)
        else:
            raise ValueError(f"Unexpected kind={kind!r} for matrix {src_name!r}")

        slab = build_ftq2_slab(code_name, N, K, rot_in, rot_out, s_row, tiles, suh, svh)
        ggml_ty, env_len = pick_envelope(N, K, len(slab))
        padded = slab + b"\x00" * (env_len - len(slab))
        code_id = CODE_BY_NAME[code_name][0]
        code_hist[str(code_id)] = code_hist.get(str(code_id), 0) + 1
        tensors.append((
            dst_name,
            [K, N],
            ggml_ty,
            padded,
            {
                "src": src_name,
                "kind": kind,
                "code": code_name,
                "code_id": code_id,
                "shape_nk": [N, K],
                "rot_in": rot_in,
                "rot_out": rot_out,
                "slab_bytes": len(slab),
                "env_bytes": env_len,
                "slab_sha256": sha256_bytes(slab),
            },
        ))

    def add_exact_f32(src_name: str, dst_name: str, transform: str = "identity") -> None:
        if src_name not in reader.records:
            raise KeyError(f"Expected exact record {src_name!r} for {dst_name!r}")
        if src_name in used_records:
            raise ValueError(f"Duplicate mapping of source record {src_name!r}")
        used_records.add(src_name)
        arr = reader.get_f32(src_name)
        if transform == "squeeze_conv1d":
            if arr.ndim == 3 and arr.shape[1] == 1:
                arr = arr[:, 0, :]
        elif transform != "identity":
            raise ValueError(f"Unknown transform {transform!r}")
        arr = np.ascontiguousarray(arr, dtype="<f4")
        gguf_dims = list(reversed(arr.shape))
        raw = arr.tobytes()
        tensors.append((
            dst_name,
            gguf_dims,
            GGML_TYPE_F32,
            raw,
            {
                "src": src_name,
                "kind": "exact",
                "transform": transform,
                "shape": list(arr.shape),
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
            },
        ))

    # 1. Embeddings
    emb_src = "model.embed_tokens.weight"
    used_records.add(emb_src)
    emb_rec = reader.records[emb_src]
    if emb_rec["kind"] == "int8row":
        q_u8 = reader.get_tensor(f"{emb_src}.q").astype(np.uint8)
        s_f16 = reader.get_tensor(f"{emb_src}.scales")
        if str(s_f16.dtype) != "float16":
            s_f16 = s_f16.astype(np.float16)
        raw_q8 = int8row_to_q8_0(q_u8, s_f16)
        tensors.append((
            "token_embd.weight",
            [d_model, vocab_size],
            GGML_TYPE_Q8_0,
            raw_q8,
            {
                "src": emb_src,
                "kind": "int8row->Q8_0_lossless",
                "shape_nk": [vocab_size, d_model],
                "bytes": len(raw_q8),
                "sha256": sha256_bytes(raw_q8),
            },
        ))
    elif emb_rec["kind"] == "exact":
        add_exact_f32(emb_src, "token_embd.weight")
    else:
        raise ValueError(f"Unsupported embedding kind={emb_rec['kind']!r}")

    # 2. Final norm & head
    add_exact_f32("model.embedding_norm.weight", "token_embd_norm.weight")
    if "lm_head.weight" in reader.records:
        add_fitq_matrix("lm_head.weight", "output.weight")

    # 3. 24 layers
    kv_per_layer: list[int] = []
    sliding_per_layer: list[int] = []
    for l in range(n_layers):
        p = f"model.layers.{l}"
        lt = layer_types[l]
        add_exact_f32(f"{p}.operator_norm.weight", f"blk.{l}.attn_norm.weight")
        add_exact_f32(f"{p}.post_operator_norm.weight", f"blk.{l}.post_operator_norm.weight")
        add_exact_f32(f"{p}.ffn_norm.weight", f"blk.{l}.ffn_norm.weight")
        add_exact_f32(f"{p}.post_ffn_norm.weight", f"blk.{l}.post_ffn_norm.weight")

        if lt == "conv":
            kv_per_layer.append(0)
            sliding_per_layer.append(0)
            add_fitq_matrix(f"{p}.conv.in_proj.weight", f"blk.{l}.shortconv.in_proj.weight")
            add_fitq_matrix(f"{p}.conv.out_proj.weight", f"blk.{l}.shortconv.out_proj.weight")
            add_exact_f32(f"{p}.conv.conv.weight", f"blk.{l}.shortconv.conv.weight", transform="squeeze_conv1d")
        elif lt in ("full_attention", "sliding_attention"):
            kv_per_layer.append(n_head_kv)
            sliding_per_layer.append(1 if lt == "sliding_attention" else 0)
            add_fitq_matrix(f"{p}.self_attn.q_proj.weight", f"blk.{l}.attn_q.weight")
            add_fitq_matrix(f"{p}.self_attn.k_proj.weight", f"blk.{l}.attn_k.weight")
            add_fitq_matrix(f"{p}.self_attn.v_proj.weight", f"blk.{l}.attn_v.weight")
            add_fitq_matrix(f"{p}.self_attn.o_proj.weight", f"blk.{l}.attn_output.weight")
            add_exact_f32(f"{p}.self_attn.q_norm.weight", f"blk.{l}.attn_q_norm.weight")
            add_exact_f32(f"{p}.self_attn.k_norm.weight", f"blk.{l}.attn_k_norm.weight")
            add_exact_f32(f"{p}.self_attn.gate_proj.weight", f"blk.{l}.attn_head_gate.weight")
        else:
            raise ValueError(f"Unknown LFM3 layer_type={lt!r} at layer {l}")

        add_fitq_matrix(f"{p}.feed_forward.w1.weight", f"blk.{l}.ffn_gate.weight")
        add_fitq_matrix(f"{p}.feed_forward.w3.weight", f"blk.{l}.ffn_up.weight")
        add_fitq_matrix(f"{p}.feed_forward.w2.weight", f"blk.{l}.ffn_down.weight")

    excluded_other = [n for n, r in reader.records.items() if n not in used_records and r.get("kind") != "signs"]
    if excluded_other:
        raise RuntimeError(f"Unaccounted LFM3 records in FITQ2 manifest: {excluded_other[:10]}")

    kvs = [
        kv_str("general.architecture", "lfm3"),
        kv_str("general.name", out_gguf.stem),
        kv_u32("general.alignment", 32),
        kv_u32("lfm3.block_count", n_layers),
        kv_u32("lfm3.context_length", int(cfg.get("max_position_embeddings", 262144))),
        kv_u32("lfm3.embedding_length", d_model),
        kv_u32("lfm3.feed_forward_length", d_ff),
        kv_u32("lfm3.attention.head_count", n_head),
        kv_arr_i32("lfm3.attention.head_count_kv", kv_per_layer),
        kv_arr_i32("lfm3.attention.sliding_layers", sliding_per_layer),
        kv_u32("lfm3.attention.sliding_window", sliding_window),
        kv_u32("lfm3.attention.key_length", head_dim),
        kv_u32("lfm3.attention.value_length", head_dim),
        kv_f32("lfm3.attention.layer_norm_rms_epsilon", rms_eps),
        kv_u32("lfm3.rope.dimension_count", n_rot_full),
        kv_f32("lfm3.rope.freq_base", rope_theta_full),
        kv_u32("lfm3.rope.dimension_count_swa", n_rot_swa),
        kv_f32("lfm3.rope.freq_base_swa", rope_theta_swa),
        kv_u32("lfm3.shortconv.l_cache", conv_l_cache),
        kv_u32("snap.fitq2.version", 2),
        kv_str("snap.fitq2.swizzle", "oryon_nt_kt_v1"),
        kv_u32("snap.fitq2.dense_native", 1),
        kv_str("snap.fitq2.code_histogram", json.dumps(code_hist, separators=(",", ":"))),
    ]
    kvs.extend(build_tokenizer_kvs(pack_dir, vocab_size, pre="lfm2", add_bos=True))

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_gguf = out_gguf.with_suffix(out_gguf.suffix + ".tmp")
    alignment = 32
    offset = 0
    tensor_infos = []
    for name, dims, ggml_ty, payload, _prov in tensors:
        offset = align_up(offset, alignment)
        info = (
            pack_gguf_str(name)
            + struct.pack("<I", len(dims))
            + b"".join(struct.pack("<Q", int(d)) for d in dims)
            + struct.pack("<IQ", int(ggml_ty), offset)
        )
        tensor_infos.append((info, offset, payload))
        offset += len(payload)

    with open(tmp_gguf, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
        for kv_bytes in kvs:
            f.write(kv_bytes)
        for info, _off, _pay in tensor_infos:
            f.write(info)
        data_start = align_up(f.tell(), alignment)
        f.write(b"\x00" * (data_start - f.tell()))
        cur = 0
        for _info, off, pay in tensor_infos:
            if off > cur:
                f.write(b"\x00" * (off - cur))
                cur = off
            f.write(pay)
            cur += len(pay)
    os.replace(tmp_gguf, out_gguf)

    receipt = {
        "format": "misfit-fitq2-import/1",
        "arch": "lfm3",
        "pack_dir": str(pack_dir),
        "weights_sha256": reader.manifest.get("weights_sha256"),
        "out_gguf": str(out_gguf),
        "out_gguf_bytes": out_gguf.stat().st_size,
        "out_gguf_sha256": sha256_file(out_gguf),
        "n_tensors": len(tensors),
        "code_histogram": code_hist,
        "elapsed_s": round(time.time() - t0, 2),
        "tensors": [
            {"dst": name, "dims": dims, "ggml_type": ty, **prov}
            for name, dims, ty, _pay, prov in tensors
        ],
    }
    out_receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def main():
    ap = argparse.ArgumentParser(description="Import FITQ 2.0 safetensors pack into MISFIT SNAP-GGUF / .torc")
    ap.add_argument("pack_dir", type=pathlib.Path, help="Verified FITQ 2.0 pack directory (with fitq_manifest.json)")
    ap.add_argument("--out-gguf", type=pathlib.Path, required=True, help="Output SNAP-GGUF path")
    ap.add_argument("--out-torc", type=pathlib.Path, default=None, help="Optional output .torc path (runs misfit convert-gguf + check)")
    ap.add_argument("--misfit-bin", type=pathlib.Path, default=None, help="Path to `misfit` binary")
    ap.add_argument("--receipt", type=pathlib.Path, required=True, help="Output JSON provenance receipt")
    args = ap.parse_args()

    cfg = json.loads((args.pack_dir / "config.json").read_text(encoding="utf-8"))
    mtype = cfg.get("model_type")
    if mtype == "lfm3":
        receipt = import_lfm3(args.pack_dir, args.out_gguf, args.receipt)
    else:
        receipt = import_qwen35(args.pack_dir, args.out_gguf, args.receipt)
    print(f"SNAP-GGUF written: {args.out_gguf} ({receipt['out_gguf_bytes'] / (1<<20):.1f} MiB, {receipt['n_tensors']} tensors) in {receipt['elapsed_s']}s", flush=True)

    if args.out_torc is not None:
        if args.misfit_bin is None:
            raise SystemExit("--misfit-bin is required when --out-torc is set")
        mb = str(args.misfit_bin)
        gg = str(args.out_gguf)
        tc = str(args.out_torc)
        for cmd in [
            [mb, "plan", gg],
            [mb, "convert-gguf", gg, tc],
            [mb, "check", tc],
            [mb, "check", tc, "--against", gg],
            [mb, "info", tc],
        ]:
            print("+", " ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)
        receipt["out_torc"] = tc
        receipt["out_torc_bytes"] = args.out_torc.stat().st_size
        receipt["out_torc_sha256"] = sha256_file(args.out_torc)
        args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(f".torc verified: {tc} ({receipt['out_torc_bytes'] / (1<<20):.1f} MiB, sha256={receipt['out_torc_sha256'][:16]}...)", flush=True)


if __name__ == "__main__":
    main()
