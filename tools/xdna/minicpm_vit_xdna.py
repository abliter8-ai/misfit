#!/usr/bin/env python3
"""Standalone MiniCPM-o 5.5 BF16 vision + merger + resampler candidate on AMD XDNA 2 (npu2 / AIE2P).

Uses the isolated AMD FastFlow SDK / IRON toolchain (`aie.iron`, `iron.operators`, `libhrx.so.0`)
with zero dependency on `faf` services, binaries, or libraries. Reads `vision.faf` directly as an
immutable BF16 tensor pack and validates all 5 reference checkpoints against frozen
`golden_vision_ref.safetensors`.

Unsupported / host-side ops are tracked explicitly and timed separately from NPU execution.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ml_dtypes import bfloat16


def _load_cpu_helper() -> Any | None:
    so = Path(__file__).with_name("libvit_cpu_ops.so")
    if not so.is_file():
        return None
    lib = ctypes.CDLL(str(so))
    u16p = ctypes.POINTER(ctypes.c_uint16)
    f32p = ctypes.POINTER(ctypes.c_float)
    lib.vit_f32_to_bf16.argtypes = [f32p, u16p, ctypes.c_int64]
    lib.vit_layernorm_f32_bf16.argtypes = [f32p, u16p, u16p, f32p, u16p, ctypes.c_int, ctypes.c_int, ctypes.c_float]
    lib.vit_gelu_tanh_f32.argtypes = [f32p, f32p, ctypes.c_int64]
    lib.vit_gelu_exact_f32.argtypes = [f32p, f32p, ctypes.c_int64]
    lib.vit_softmax_rows_f32_to_bf16.argtypes = [f32p, u16p, ctypes.c_int, ctypes.c_int]
    lib.vit_attn_f32.argtypes = [f32p, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.vit_set_threads.argtypes = [ctypes.c_int]
    return lib


_CPU_LIB = _load_cpu_helper()


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _u16_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


def _to_bf16(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == bfloat16:
        return arr
    if _CPU_LIB is not None and arr.dtype == np.float32:
        c = np.ascontiguousarray(arr)
        out = np.empty(c.shape, dtype=bfloat16)
        _CPU_LIB.vit_f32_to_bf16(_f32_ptr(c), _u16_ptr(out), c.size)
        return out
    return arr.astype(bfloat16)

import aie.iron as iron
from iron.common import Precision
from iron.operators.gemm import GEMM, GEMMPlacement
from iron.operators.gelu import GELU
from iron.operators.layer_norm import LayerNorm
from iron.operators.softmax import Softmax


# ---------------------------------------------------------------------------
# Narrow read-only .faf v7 BF16 pack & .safetensors fixture readers
# ---------------------------------------------------------------------------

def load_faf_vision(path: str) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    data = Path(path).read_bytes()
    if len(data) < 128 or data[:8] != b"FASTASFK":
        raise ValueError(f"{path}: unrecognised magic (expected FASTASFK)")
    ver, hdr_sz, _align, _meta_off, meta_len, data_off, file_size, _crc = struct.unpack_from("<IIIIQQQQ", data, 8)
    if ver != 7:
        raise ValueError(f"{path}: unsupported .faf version {ver} (expected 7)")
    if file_size != len(data):
        raise ValueError(f"{path}: declared file_size {file_size} != actual {len(data)}")
    mb = data[hdr_sz : hdr_sz + meta_len]
    o = 0
    (n_kv,) = struct.unpack_from("<I", mb, o)
    o += 4
    kv: dict[str, str] = {}
    for _ in range(n_kv):
        (kl,) = struct.unpack_from("<H", mb, o)
        o += 2
        k = mb[o : o + kl].decode("utf-8")
        o += kl
        (vl,) = struct.unpack_from("<I", mb, o)
        o += 4
        v = mb[o : o + vl].decode("utf-8")
        o += vl
        kv[k] = v
    if kv.get("kind") != "vision" or kv.get("vision_family") != "minicpm_siglip" or kv.get("layout") != "bf16":
        raise ValueError(
            f"{path}: unrecognised layout kind={kv.get('kind')!r} "
            f"vision_family={kv.get('vision_family')!r} layout={kv.get('layout')!r}"
        )
    (n_tensors,) = struct.unpack_from("<I", mb, o)
    o += 4
    tensors: dict[str, np.ndarray] = {}
    for _ in range(n_tensors):
        (nl,) = struct.unpack_from("<H", mb, o)
        o += 2
        name = mb[o : o + nl].decode("utf-8")
        o += nl
        dt, ndim = struct.unpack_from("<BB", mb, o)
        o += 2
        if dt != 3:
            raise ValueError(f"{path}: tensor {name} unsupported dtype {dt} (expected BF16=3)")
        dims = struct.unpack_from(f"<{ndim}Q", mb, o)
        o += 8 * ndim
        g1, g2, flags, off, byte_len, _tcrc = struct.unpack_from("<QQIQQQ", mb, o)
        o += 44
        if g1 != 0 or g2 != 0 or flags != 0x10000:
            raise ValueError(f"{path}: tensor {name} unexpected metadata g=({g1},{g2}) flags={flags:#x}")
        expect_len = int(np.prod(dims)) * 2
        if byte_len != expect_len or off < data_off or off + byte_len > file_size:
            raise ValueError(f"{path}: tensor {name} invalid bounds")
        arr = np.frombuffer(data, dtype=bfloat16, count=expect_len // 2, offset=off).reshape(dims).copy()
        tensors[name] = arr
    if o != len(mb):
        raise ValueError(f"{path}: trailing metadata bytes {o} != {len(mb)}")
    return kv, tensors


def load_safetensors(path: str) -> dict[str, np.ndarray]:
    data = Path(path).read_bytes()
    (hdr_len,) = struct.unpack_from("<Q", data, 0)
    hdr = json.loads(data[8 : 8 + hdr_len].decode("utf-8"))
    base = 8 + hdr_len
    out: dict[str, np.ndarray] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        dt = info["dtype"]
        shape = tuple(info["shape"])
        s, e = info["data_offsets"]
        if dt == "BF16":
            out[k] = np.frombuffer(data, dtype=bfloat16, count=(e - s) // 2, offset=base + s).reshape(shape).copy()
        elif dt == "I32":
            out[k] = np.frombuffer(data, dtype=np.int32, count=(e - s) // 4, offset=base + s).reshape(shape).copy()
        else:
            raise ValueError(f"{path}: unsupported dtype {dt} for {k}")
    return out


# ---------------------------------------------------------------------------
# Helpers matching transformers.vision_utils exactly
# ---------------------------------------------------------------------------

def nearest_position_ids(h: int, w: int, side: int = 70) -> np.ndarray:
    inv = np.float32(1.0 / side)
    boundaries = np.array(
        [np.float32(k) * inv for k in range(1, side) if np.float32(k) * inv < np.float32(1.0)],
        dtype=np.float32,
    )
    h_coords = np.arange(h, dtype=np.float32) / np.float32(h)
    w_coords = np.arange(w, dtype=np.float32) / np.float32(w)
    bh = np.minimum(np.searchsorted(boundaries, h_coords, side="right"), side - 1)
    bw = np.minimum(np.searchsorted(boundaries, w_coords, side="right"), side - 1)
    return (bh[:, None] * side + bw[None, :]).reshape(-1)


def window_index_2x2(h: int, w: int) -> np.ndarray:
    assert h % 2 == 0 and w % 2 == 0
    idx = np.arange(h * w, dtype=np.int32).reshape(h // 2, 2, w // 2, 2)
    return idx.transpose(0, 2, 1, 3).reshape(-1)


def unpack_patches(pixel_values_bf16: np.ndarray, n_patches: int, p: int = 14) -> np.ndarray:
    pv = pixel_values_bf16.reshape(3, p, n_patches, p)
    return pv.transpose(2, 0, 1, 3).reshape(n_patches, 3 * p * p).copy()


def pad_to(x: int, mult: int) -> int:
    return ((x + mult - 1) // mult) * mult


def gelu_tanh_np(x: np.ndarray) -> np.ndarray:
    xf = np.ascontiguousarray(x, dtype=np.float32)
    if _CPU_LIB is not None:
        out = np.empty_like(xf)
        _CPU_LIB.vit_gelu_tanh_f32(_f32_ptr(xf), _f32_ptr(out), xf.size)
        return out
    return (0.5 * xf * (1.0 + np.tanh(np.float32(0.7978845608) * (xf + np.float32(0.044715) * xf * xf * xf)))).astype(np.float32)


def gelu_exact_np(x: np.ndarray) -> np.ndarray:
    xf = np.ascontiguousarray(x, dtype=np.float32)
    if _CPU_LIB is not None:
        out = np.empty_like(xf)
        _CPU_LIB.vit_gelu_exact_f32(_f32_ptr(xf), _f32_ptr(out), xf.size)
        return out
    sign = np.where(xf < 0, -1.0, 1.0)
    ax = np.abs(xf) * 0.7071067811865476
    t = 1.0 / (1.0 + 0.3275911 * ax)
    erf = sign * (1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * np.exp(-ax * ax))
    return (0.5 * xf * (1.0 + erf)).astype(np.float32)


def layernorm_cpu_f32(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = np.ascontiguousarray(x, dtype=np.float32)
    if _CPU_LIB is not None and w.dtype == bfloat16 and b.dtype == bfloat16:
        out = np.empty_like(xf)
        _CPU_LIB.vit_layernorm_f32_bf16(
            _f32_ptr(xf), _u16_ptr(w), _u16_ptr(b), _f32_ptr(out), None,
            xf.shape[0], xf.shape[1], ctypes.c_float(eps),
        )
        return out
    mean = xf.mean(axis=-1, keepdims=True)
    var = ((xf - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((xf - mean) / np.sqrt(var + eps)) * w.astype(np.float32) + b.astype(np.float32)


def layernorm_cpu_bf16(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    xf = np.ascontiguousarray(x, dtype=np.float32)
    if _CPU_LIB is not None and w.dtype == bfloat16 and b.dtype == bfloat16:
        out = np.empty(xf.shape, dtype=bfloat16)
        _CPU_LIB.vit_layernorm_f32_bf16(
            _f32_ptr(xf), _u16_ptr(w), _u16_ptr(b), None, _u16_ptr(out),
            xf.shape[0], xf.shape[1], ctypes.c_float(eps),
        )
        return out
    return layernorm_cpu_f32(xf, w, b, eps).astype(bfloat16)


def attn_cpu_f32(qkv: np.ndarray, n_win: int, seq: int, nh: int = 16, hd: int = 72) -> np.ndarray:
    d = nh * hd
    if _CPU_LIB is not None:
        qc = np.ascontiguousarray(qkv, dtype=np.float32)
        out = np.empty((n_win * seq, d), dtype=np.float32)
        _CPU_LIB.vit_attn_f32(_f32_ptr(qc), _f32_ptr(out), n_win, seq, nh, hd)
        return out
    x = qkv.astype(np.float32).reshape(n_win, seq, 3, nh, hd)
    q = x[:, :, 0].transpose(0, 2, 1, 3)
    k = x[:, :, 1].transpose(0, 2, 1, 3)
    v = x[:, :, 2].transpose(0, 2, 1, 3)
    sc = (q @ k.transpose(0, 1, 3, 2)) * np.float32(hd ** -0.5)
    sc -= sc.max(axis=-1, keepdims=True)
    p = np.exp(sc)
    p /= p.sum(axis=-1, keepdims=True)
    out = p @ v
    return out.transpose(0, 2, 1, 3).reshape(n_win * seq, d)


def compare(name: str, cand: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
    cf = cand.astype(np.float32).ravel()
    rf = ref.astype(np.float32).ravel()
    assert cf.shape == rf.shape, f"{name}: {cf.shape} != {rf.shape}"
    nf = int(np.sum(~np.isfinite(cf)) + np.sum(~np.isfinite(rf)))
    c64 = cf.astype(np.float64)
    r64 = rf.astype(np.float64)
    dot = float(np.dot(c64, r64))
    nc = float(np.linalg.norm(c64))
    nr = float(np.linalg.norm(r64))
    cos = dot / (nc * nr) if nc > 0 and nr > 0 else 0.0
    rel_l2 = float(np.linalg.norm(c64 - r64) / nr) if nr > 0 else float(np.linalg.norm(c64 - r64))
    max_abs = float(np.max(np.abs(c64 - r64)))
    h = hashlib.blake2b(cf.tobytes(), digest_size=32).hexdigest()
    ok = nf == 0
    if name == "vpm.embed_out":
        ok = ok and cos >= 0.9999
    elif name == "resampler_out":
        ok = ok and cos >= 0.9995 and rel_l2 < 0.025
    else:
        ok = ok and cos >= 0.9995
    return {
        "name": name,
        "len": int(cf.size),
        "cosine": cos,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "non_finite": nf,
        "digest": h,
        "pass": ok,
    }


def _write_buf(buf: Any, src: np.ndarray, zero_rest: bool = True) -> None:
    view = buf.numpy()
    if src.ndim == 2:
        r, c = src.shape
        view[:r, :c] = src
        if zero_rest:
            if r < view.shape[0]:
                view[r:, :] = 0
            if c < view.shape[1]:
                view[:r, c:] = 0
    else:
        view[: src.size] = src
    if hasattr(buf, "_sync_to_device"):
        buf._sync_to_device()


# ---------------------------------------------------------------------------
# Persistent XDNA 2 AIE2P operator & weight cache
# ---------------------------------------------------------------------------

class XdnaGemmRunner:
    """Caches compiled NPU2 GEMM kernels (FP32 or BF16 output) and NPU-resident BF16 weights."""

    def __init__(self, precision: Precision, num_cols: int = 8):
        self.precision = precision
        self.num_cols = num_cols
        self.ops: dict[tuple[int, int, int, int, int, Any, str], GEMM] = {}
        self.bufs_a: dict[tuple[int, int], Any] = {}
        self.bufs_c: dict[tuple[int, int, Any], Any] = {}
        self.weights: dict[str, tuple[list[Any], int, int, int]] = {}
        self.compile_ms = 0.0
        self.npu_gemm_ms = 0.0
        self.npu_gemm_calls = 0
        self.copy_in_ms = 0.0
        self.copy_out_ms = 0.0

    def get_op(
        self,
        mp: int,
        kp: int,
        np_: int,
        tile_m: int,
        num_cols: int | None = None,
        out_dt: Any = np.float32,
        placement: GEMMPlacement = GEMMPlacement.SHIMS,
    ) -> GEMM:
        nc = self.num_cols if num_cols is None else num_cols
        key = (mp, kp, np_, tile_m, nc, out_dt, placement.name)
        if key not in self.ops:
            t0 = time.monotonic()
            op = GEMM(
                M=mp, K=kp, N=np_,
                num_aie_columns=nc,
                tile_m=tile_m, tile_k=64, tile_n=64,
                b_col_maj=True, c_col_maj=False,
                placement=placement,
                precision=self.precision, accumulate_f32=True,
                output_dtype=out_dt,
            )
            a = self.get_a(mp, kp)
            b = iron.zeros((np_, kp), dtype=bfloat16, device="npu")
            c = self.get_c(mp, np_, out_dt)
            op(a, b, c)
            self.ops[key] = op
            self.compile_ms += (time.monotonic() - t0) * 1e3
        return self.ops[key]

    def get_a(self, mp: int, kp: int):
        k = (mp, kp)
        if k not in self.bufs_a:
            self.bufs_a[k] = iron.zeros((mp, kp), dtype=bfloat16, device="npu")
        return self.bufs_a[k]

    def get_c(self, mp: int, np_: int, out_dt: Any):
        k = (mp, np_, out_dt)
        if k not in self.bufs_c:
            self.bufs_c[k] = iron.zeros((mp, np_), dtype=out_dt, device="npu")
        return self.bufs_c[k]

    def register_weight(self, key: str, w_bf16: np.ndarray, kp: int, n_split: int = 1, chunk_n: int | None = None) -> None:
        n_real, k_real = w_bf16.shape
        n_mult = self.num_cols * 64
        chunk_max = chunk_n if chunk_n is not None else pad_to((n_real + n_split - 1) // n_split, n_mult)
        chunks = []
        for s in range(n_split):
            n0 = s * chunk_max
            n1 = min(n_real, n0 + chunk_max)
            buf = np.zeros((chunk_max, kp), dtype=bfloat16)
            if n1 > n0:
                buf[: n1 - n0, :k_real] = w_bf16[n0:n1, :]
            chunks.append(iron.tensor(buf, dtype=bfloat16, device="npu"))
        self.weights[key] = (chunks, n_real, kp, chunk_max)

    def matmul(
        self,
        a_bf16: np.ndarray,
        w_key: str,
        bias_f32: np.ndarray | None,
        mp: int,
        tile_m: int,
        out_dt: Any = np.float32,
        placement: GEMMPlacement = GEMMPlacement.SHIMS,
        ret_dt: Any = np.float32,
        on_dispatch: Any = None,
    ) -> np.ndarray:
        m_real, _k_real = a_bf16.shape
        chunks, n_real, kp, chunk_max = self.weights[w_key]
        op = self.get_op(mp, kp, chunk_max, tile_m, out_dt=out_dt, placement=placement)
        op_key = ("gemm", mp, kp, chunk_max, tile_m, self.num_cols, getattr(out_dt, "__name__", str(out_dt)), placement.name)

        tc0 = time.monotonic()
        a_buf = self.get_a(mp, kp)
        _write_buf(a_buf, a_bf16, zero_rest=True)
        self.copy_in_ms += (time.monotonic() - tc0) * 1e3

        c_buf = self.get_c(mp, chunk_max, out_dt)
        out = np.empty((m_real, n_real), dtype=ret_dt)
        for si, b_chunk in enumerate(chunks):
            if on_dispatch is not None:
                on_dispatch(op_key)
            tg0 = time.monotonic()
            op(a_buf, b_chunk, c_buf)
            self.npu_gemm_ms += (time.monotonic() - tg0) * 1e3
            self.npu_gemm_calls += 1

            td0 = time.monotonic()
            c_host = np.asarray(c_buf.numpy())
            n0 = si * chunk_max
            n1 = min(n_real, n0 + chunk_max)
            out[:, n0:n1] = c_host[:m_real, : n1 - n0]
            self.copy_out_ms += (time.monotonic() - td0) * 1e3

        if bias_f32 is not None:
            if ret_dt == np.float32:
                out += bias_f32[None, :]
            else:
                out = (out.astype(np.float32) + bias_f32[None, :]).astype(ret_dt)
        return out


class MiniCpmXdnaVision:
    def __init__(
        self,
        pack_path: str,
        precision_name: str = "highest",
        insert_after: int = 6,
        npu_attn: str = "gemm_only",
        npu_ln: bool = False,
        npu_gelu: bool = True,
        placement_name: str = "shims",
        qkt_bf16: bool = False,
    ):
        t0 = time.monotonic()
        self.kv, self.t = load_faf_vision(pack_path)
        self.depth = int(self.kv["depth"])
        self.d = int(self.kv["hidden_size"])
        self.ff = int(self.kv["intermediate_size"])
        self.nh = int(self.kv["num_heads"])
        self.hd = self.d // self.nh
        self.patch = int(self.kv["patch_size"])
        self.side = int(self.kv["image_size"]) // self.patch
        self.eps = float(self.kv["layer_norm_eps"])
        self.insert_after = insert_after
        self.precision_name = precision_name
        self.precision = {
            "medium": Precision.MEDIUM,
            "high": Precision.HIGH,
            "highest": Precision.HIGHEST,
        }[precision_name]
        self.npu_attn = npu_attn
        self.use_npu_ln = npu_ln
        self.use_npu_gelu = npu_gelu
        self.placement = GEMMPlacement.TILES if placement_name == "tiles" else GEMMPlacement.SHIMS
        self.qkt_bf16 = qkt_bf16 and (npu_attn == "full")

        pe_w = self.t["vpm.embeddings.patch_embedding.weight"]
        if pe_w.shape[1] > 588 and np.any(pe_w[:, 588:].view(np.uint16) != 0):
            raise ValueError("patch_embedding.weight has non-zero padding past col 588")
        self.patch_w = pe_w[:, :588].copy()
        self.patch_b = self.t["vpm.embeddings.patch_embedding.bias"].astype(np.float32)
        self.pos_emb = self.t["vpm.embeddings.position_embedding.weight"]

        self.gemm = XdnaGemmRunner(self.precision, num_cols=8)
        self.load_ms = (time.monotonic() - t0) * 1e3

        tu0 = time.monotonic()
        for li in range(self.depth):
            p = f"vpm.encoder.layers.{li}"
            self.gemm.register_weight(f"l{li}.qkv", self.t[f"{p}.self_attn.qkv.weight"], 1152)
            self.gemm.register_weight(f"l{li}.out", self.t[f"{p}.self_attn.out_proj.weight"], 1152)
            self.gemm.register_weight(f"l{li}.fc1", self.t[f"{p}.mlp.fc1.weight"], 1152)
            self.gemm.register_weight(f"l{li}.fc2", self.t[f"{p}.mlp.fc2.weight"], 4352)
        self.gemm.register_weight("m.qkv", self.t["vpm.vit_merger.self_attn.qkv.weight"], 1152)
        self.gemm.register_weight("m.out", self.t["vpm.vit_merger.self_attn.out_proj.weight"], 1152)
        # Merger linear_1 [17216, 4608]: 4 chunks of 4608 run at M=256 (tile_m=64) + 8 tail rows in M=128 (tile_m=32) -> 1.03x pad!
        self.gemm.register_weight("m.l1", self.t["vpm.vit_merger.linear_1.weight"], 4608, n_split=4, chunk_n=4608)
        self.merger_l2_w = self.t["vpm.vit_merger.linear_2.weight"]
        self.merger_l2_b = self.t["vpm.vit_merger.linear_2.bias"].astype(np.float32)
        self.gemm.register_weight("m.l2_a", self.merger_l2_w[:, :8640], 8640)
        self.gemm.register_weight("m.l2_b", self.merger_l2_w[:, 8640:], 8640)
        self.gemm.register_weight("r.l1", self.t["resampler.mlp.0.linear_1.weight"], 4608)
        self.gemm.register_weight("r.l2", self.t["resampler.mlp.0.linear_2.weight"], 4608)
        self.upload_ms = (time.monotonic() - tu0) * 1e3

        # Pre-compile all unique shapes cleanly before timing (uniform placement avoids fabric reset overhead).
        tc0 = time.monotonic()
        pl = self.placement
        for mp, kp, np_ in [
            (1152, 1152, 3584), (1152, 1152, 1536), (1152, 1152, 4608), (1152, 4352, 1536),
            (384,  1152, 3584), (384,  1152, 1536), (384,  1152, 4608), (384,  4352, 1536),
            (128,  4608, 4608), (128,  4608, 2048),
        ]:
            self.gemm.get_op(mp, kp, np_, 32, out_dt=np.float32, placement=pl)
        # Merger linear_1 (M=256 tm=64 BF16 out) + linear_2 (M=512 tm=64 BF16 out)
        self.gemm.get_op(256, 4608, 4608, 64, out_dt=bfloat16, placement=GEMMPlacement.SHIMS)
        self.gemm.get_op(512, 8640, 1536, 64, out_dt=bfloat16, placement=GEMMPlacement.SHIMS)
        # Pre-cache FP32 biases once at load time
        self.bias_f32: dict[str, np.ndarray] = {}
        for li in range(self.depth):
            p = f"vpm.encoder.layers.{li}"
            self.bias_f32[f"l{li}.qkv"] = self.t[f"{p}.self_attn.qkv.bias"].astype(np.float32)
            self.bias_f32[f"l{li}.out"] = self.t[f"{p}.self_attn.out_proj.bias"].astype(np.float32)
            self.bias_f32[f"l{li}.fc1"] = self.t[f"{p}.mlp.fc1.bias"].astype(np.float32)
            self.bias_f32[f"l{li}.fc2"] = self.t[f"{p}.mlp.fc2.bias"].astype(np.float32)
        self.bias_f32["m.qkv"] = self.t["vpm.vit_merger.self_attn.qkv.bias"].astype(np.float32)
        self.bias_f32["m.out"] = self.t["vpm.vit_merger.self_attn.out_proj.bias"].astype(np.float32)
        self.bias_f32["m.l1"] = self.t["vpm.vit_merger.linear_1.bias"].astype(np.float32)
        self.bias_f32["m.zero"] = np.zeros((self.d,), dtype=np.float32)
        self.bias_f32["r.l1"] = self.t["resampler.mlp.0.linear_1.bias"].astype(np.float32)
        self.bias_f32["r.l2"] = self.t["resampler.mlp.0.linear_2.bias"].astype(np.float32)

        # Pre-merger attention NPU operators (uniform placement)
        self.attn_qkt_op = None
        self.attn_pv_op = None
        self.attn_sm_op = None
        self.qkt_out_dt = bfloat16 if self.qkt_bf16 else np.float32
        if self.npu_attn in ("gemm_only", "full"):
            self.attn_qkt_op = self.gemm.get_op(1152, 128, 1536, 32, num_cols=8, out_dt=self.qkt_out_dt, placement=pl)
            self.attn_pv_op = self.gemm.get_op(1152, 1088, 128, 32, num_cols=2, out_dt=np.float32, placement=pl)
            self.aq_buf = self.gemm.get_a(1152, 128)
            self.ak_buf = iron.zeros((1536, 128), dtype=bfloat16, device="npu")
            self.as_buf = self.gemm.get_c(1152, 1536, self.qkt_out_dt)
            self.ap_buf = self.gemm.get_a(1152, 1088)
            self.av_buf = iron.zeros((128, 1088), dtype=bfloat16, device="npu")
            self.ao_buf = self.gemm.get_c(1152, 128, np.float32)
            if self.npu_attn == "full":
                self.attn_sm_op = Softmax(rows=1056, cols=1088)
                self.sm_x = iron.zeros((1056, 1088), dtype=bfloat16, device="npu")
                self.sm_y = iron.zeros((1056, 1088), dtype=bfloat16, device="npu")
                self.attn_sm_op(self.sm_x, self.sm_y)

        # Optional NPU GELU (tanh)
        self.gelu_pre_sz = 1056 * 4304
        self.gelu_post_sz = 264 * 4304
        if self.use_npu_gelu:
            self.gelu_pre = GELU(size=self.gelu_pre_sz, approximate="tanh")
            self.gelu_pre_x = iron.zeros((self.gelu_pre_sz,), dtype=bfloat16, device="npu")
            self.gelu_pre_y = iron.zeros((self.gelu_pre_sz,), dtype=bfloat16, device="npu")
            self.gelu_pre(self.gelu_pre_x, self.gelu_pre_y)
            self.gelu_post = GELU(size=self.gelu_post_sz, approximate="tanh")
            self.gelu_post_x = iron.zeros((self.gelu_post_sz,), dtype=bfloat16, device="npu")
            self.gelu_post_y = iron.zeros((self.gelu_post_sz,), dtype=bfloat16, device="npu")
            self.gelu_post(self.gelu_post_x, self.gelu_post_y)

        # Optional NPU LayerNorm (gamma on NPU + beta bias add on host)
        self.ln_weights_npu: dict[str, Any] = {}
        if self.use_npu_ln:
            self.ln_npu_pre = LayerNorm(rows=1056, tile_size=1152, weighted=True, epsilon=self.eps)
            self.ln_pre_x = iron.zeros((1056, 1152), dtype=bfloat16, device="npu")
            self.ln_pre_y = iron.zeros((1056, 1152), dtype=bfloat16, device="npu")
            self.ln_pre_w = iron.ones((1152,), dtype=bfloat16, device="npu")
            self.ln_npu_pre(self.ln_pre_x, self.ln_pre_w, self.ln_pre_y)
            for li in range(self.insert_after + 1):
                p = f"vpm.encoder.layers.{li}"
                self.ln_weights_npu[f"{p}.ln1"] = iron.tensor(self.t[f"{p}.layer_norm1.weight"].copy(), dtype=bfloat16, device="npu")
                self.ln_weights_npu[f"{p}.ln2"] = iron.tensor(self.t[f"{p}.layer_norm2.weight"].copy(), dtype=bfloat16, device="npu")
            self.ln_weights_npu["m.ln1"] = iron.tensor(self.t["vpm.vit_merger.layer_norm1.weight"].copy(), dtype=bfloat16, device="npu")

        self.precompile_ms = (time.monotonic() - tc0) * 1e3
        self.gelu_ms = 0.0
        self.gelu_calls = 0
        self._last_op_key: tuple[Any, ...] | None = None

    def _record_npu_op(self, bucket: str, op_key: tuple[Any, ...], stats: dict[str, Any]) -> None:
        stats[bucket] += 1
        if self._last_op_key is not None and self._last_op_key != op_key:
            stats["program_switches"] += 1
        self._last_op_key = op_key
        trace = stats.get("_op_trace")
        if trace is not None:
            trace.append({"bucket": bucket, "op_key": str(op_key)})

    def _run_gelu(self, x_in: np.ndarray, is_pre: bool, stats: dict[str, Any]) -> np.ndarray:
        if self.use_npu_gelu:
            xb = _to_bf16(x_in).ravel()
            if is_pre and xb.size == self.gelu_pre_sz:
                t0 = time.monotonic()
                _write_buf(self.gelu_pre_x, xb, zero_rest=False)
                self._record_npu_op("npu_gelu_calls", ("gelu", self.gelu_pre_sz, "tanh"), stats)
                self.gelu_pre(self.gelu_pre_x, self.gelu_pre_y)
                if hasattr(self.gelu_pre_y, "_sync_from_device"):
                    self.gelu_pre_y._sync_from_device()
                out = np.asarray(self.gelu_pre_y.numpy()).reshape(x_in.shape).copy()
                self.gelu_ms += (time.monotonic() - t0) * 1e3
                self.gelu_calls += 1
                return out
            if (not is_pre) and xb.size == self.gelu_post_sz:
                t0 = time.monotonic()
                _write_buf(self.gelu_post_x, xb, zero_rest=False)
                self._record_npu_op("npu_gelu_calls", ("gelu", self.gelu_post_sz, "tanh"), stats)
                self.gelu_post(self.gelu_post_x, self.gelu_post_y)
                if hasattr(self.gelu_post_y, "_sync_from_device"):
                    self.gelu_post_y._sync_from_device()
                out = np.asarray(self.gelu_post_y.numpy()).reshape(x_in.shape).copy()
                self.gelu_ms += (time.monotonic() - t0) * 1e3
                self.gelu_calls += 1
                return out
        t0 = time.monotonic()
        y = gelu_tanh_np(x_in)
        stats["cpu_gelu_ms"] += (time.monotonic() - t0) * 1e3
        stats["cpu_ops"] += 1
        return y

    def _run_ln(self, x_f32: np.ndarray, w_bf16: np.ndarray, b_bf16: np.ndarray, w_key: str | None, stats: dict[str, Any], out_bf16: bool = False) -> np.ndarray:
        if self.use_npu_ln and w_key is not None and x_f32.shape == (1056, 1152) and w_key in self.ln_weights_npu:
            t0 = time.monotonic()
            _write_buf(self.ln_pre_x, _to_bf16(x_f32), zero_rest=False)
            self._record_npu_op("npu_ln_calls", ("ln", 1056, 1152), stats)
            self.ln_npu_pre(self.ln_pre_x, self.ln_weights_npu[w_key], self.ln_pre_y)
            if hasattr(self.ln_pre_y, "_sync_from_device"):
                self.ln_pre_y._sync_from_device()
            y = np.asarray(self.ln_pre_y.numpy()).astype(np.float32) + b_bf16.astype(np.float32)[None, :]
            stats["npu_misc_ms"] += (time.monotonic() - t0) * 1e3
            return _to_bf16(y) if out_bf16 else y
        t0 = time.monotonic()
        y = layernorm_cpu_bf16(x_f32, w_bf16, b_bf16, self.eps) if out_bf16 else layernorm_cpu_f32(x_f32, w_bf16, b_bf16, self.eps)
        stats["cpu_ln_ms"] += (time.monotonic() - t0) * 1e3
        stats["cpu_ops"] += 1
        return y

    def _run_pre_attn(self, qkv: np.ndarray, n: int, stats: dict[str, Any]) -> np.ndarray:
        if self.npu_attn == "none":
            ta = time.monotonic()
            out = attn_cpu_f32(qkv, 1, n, self.nh, self.hd)
            stats["cpu_attn_ms"] += (time.monotonic() - ta) * 1e3
            stats["cpu_ops"] += 1
            return out

        # Batched 3-pass NPU2 attention across all 16 heads (336 -> 21 xclbin switches).
        # For npu_attn=="full": pre-scale Q in BF16 and run QK^T directly to BF16 (TILES tm=32),
        # eliminating the 125M-element FP32->BF16 astype and halving score DMA bandwidth.
        scale = np.float32(self.hd ** -0.5)
        x = qkv.reshape(n, 3, self.nh, self.hd)
        if self.qkt_bf16:
            q_all = (x[:, 0, :, :].astype(np.float32) * scale).astype(bfloat16)
            scores_all = np.empty((self.nh, n, n), dtype=bfloat16)
        else:
            q_all = x[:, 0, :, :].astype(bfloat16)
            scores_all = np.empty((self.nh, n, n), dtype=np.float32)
        k_all = x[:, 1, :, :].astype(bfloat16)
        v_all = x[:, 2, :, :].astype(bfloat16)
        probs_all = np.empty((self.nh, n, n), dtype=bfloat16)
        out = np.empty((n, self.nh, self.hd), dtype=np.float32)

        aq_view = self.aq_buf.numpy()
        ak_view = self.ak_buf.numpy()
        as_view = self.as_buf.numpy()
        aq_view[n:, :] = 0
        aq_view[:n, self.hd:] = 0
        ak_view[n:, :] = 0
        ak_view[:n, self.hd:] = 0

        t_qkt = 0.0
        for h in range(self.nh):
            tc = time.monotonic()
            aq_view[:n, :self.hd] = q_all[:, h, :]
            ak_view[:n, :self.hd] = k_all[:, h, :]
            if hasattr(self.aq_buf, "_sync_to_device"):
                self.aq_buf._sync_to_device()
            if hasattr(self.ak_buf, "_sync_to_device"):
                self.ak_buf._sync_to_device()
            self.gemm.copy_in_ms += (time.monotonic() - tc) * 1e3

            self._record_npu_op("attn_qkt_calls", ("gemm", 1152, 128, 1536, 32, 8, getattr(self.qkt_out_dt, "__name__", str(self.qkt_out_dt)), self.placement.name), stats)
            tg = time.monotonic()
            self.attn_qkt_op(self.aq_buf, self.ak_buf, self.as_buf)
            dt = (time.monotonic() - tg) * 1e3
            self.gemm.npu_gemm_ms += dt
            t_qkt += dt
            self.gemm.npu_gemm_calls += 1

            td = time.monotonic()
            if hasattr(self.as_buf, "_sync_from_device"):
                self.as_buf._sync_from_device()
            if self.qkt_bf16:
                scores_all[h] = as_view[:n, :n]
            else:
                np.multiply(as_view[:n, :n], scale, out=scores_all[h])
            self.gemm.copy_out_ms += (time.monotonic() - td) * 1e3
        stats["qkt_ms"] = stats.get("qkt_ms", 0.0) + t_qkt

        if self.npu_attn == "full":
            sm_in = self.sm_x.numpy()
            sm_out = self.sm_y.numpy()
            sm_in[:, n:] = bfloat16(-1e4)
            ts0 = time.monotonic()
            for h in range(self.nh):
                sm_in[:, :n] = scores_all[h] if self.qkt_bf16 else _to_bf16(scores_all[h])
                if hasattr(self.sm_x, "_sync_to_device"):
                    self.sm_x._sync_to_device()
                self._record_npu_op("attn_sm_calls", ("softmax", 1056, 1088), stats)
                self.attn_sm_op(self.sm_x, self.sm_y)
                if hasattr(self.sm_y, "_sync_from_device"):
                    self.sm_y._sync_from_device()
                probs_all[h] = sm_out[:, :n]
            dt = (time.monotonic() - ts0) * 1e3
            stats["npu_misc_ms"] += dt
            stats["sm_ms"] = stats.get("sm_ms", 0.0) + dt
        else:
            ts0 = time.monotonic()
            for h in range(self.nh):
                if _CPU_LIB is not None and scores_all[h].dtype == np.float32:
                    _CPU_LIB.vit_softmax_rows_f32_to_bf16(_f32_ptr(scores_all[h]), _u16_ptr(probs_all[h]), n, n)
                else:
                    sc = scores_all[h]
                    sc -= sc.max(axis=-1, keepdims=True)
                    np.exp(sc, out=sc)
                    sc /= sc.sum(axis=-1, keepdims=True)
                    probs_all[h] = sc.astype(bfloat16)
                stats["cpu_ops"] += 1
            dt = (time.monotonic() - ts0) * 1e3
            stats["cpu_attn_ms"] += dt
            stats["sm_ms"] = stats.get("sm_ms", 0.0) + dt

        ap_view = self.ap_buf.numpy()
        av_view = self.av_buf.numpy()
        ao_view = self.ao_buf.numpy()
        ap_view[n:, :] = 0
        ap_view[:n, n:] = 0
        av_view[self.hd:, :] = 0
        av_view[:self.hd, n:] = 0

        t_pv = 0.0
        for h in range(self.nh):
            tc = time.monotonic()
            ap_view[:n, :n] = probs_all[h]
            av_view[:self.hd, :n] = v_all[:, h, :].T
            if hasattr(self.ap_buf, "_sync_to_device"):
                self.ap_buf._sync_to_device()
            if hasattr(self.av_buf, "_sync_to_device"):
                self.av_buf._sync_to_device()
            self.gemm.copy_in_ms += (time.monotonic() - tc) * 1e3

            self._record_npu_op("attn_pv_calls", ("gemm", 1152, 1088, 128, 32, 2, "float32", self.placement.name), stats)
            tg = time.monotonic()
            self.attn_pv_op(self.ap_buf, self.av_buf, self.ao_buf)
            dt = (time.monotonic() - tg) * 1e3
            self.gemm.npu_gemm_ms += dt
            t_pv += dt
            self.gemm.npu_gemm_calls += 1

            td = time.monotonic()
            if hasattr(self.ao_buf, "_sync_from_device"):
                self.ao_buf._sync_from_device()
            out[:, h, :] = ao_view[:n, :self.hd]
            self.gemm.copy_out_ms += (time.monotonic() - td) * 1e3
        stats["pv_ms"] = stats.get("pv_ms", 0.0) + t_pv

        return out.reshape(n, self.d)

    def _encoder_layer(self, x: np.ndarray, li: int, mp: int, is_pre: bool, stats: dict[str, Any]) -> np.ndarray:
        p = f"vpm.encoder.layers.{li}"
        pl = self.placement
        on_disp = lambda ok: self._record_npu_op("enc_gemm_calls", ok, stats)
        ln1_b = self._run_ln(x, self.t[f"{p}.layer_norm1.weight"], self.t[f"{p}.layer_norm1.bias"], f"{p}.ln1" if is_pre else None, stats, out_bf16=True)
        qkv = self.gemm.matmul(ln1_b, f"l{li}.qkv", self.bias_f32[f"l{li}.qkv"], mp, 32, out_dt=np.float32, placement=pl, on_dispatch=on_disp)
        if is_pre:
            attn = self._run_pre_attn(qkv, x.shape[0], stats)
        else:
            ta = time.monotonic()
            attn = attn_cpu_f32(qkv, 1, x.shape[0], self.nh, self.hd)
            stats["cpu_attn_ms"] += (time.monotonic() - ta) * 1e3
            stats["cpu_ops"] += 1
        out_p = self.gemm.matmul(_to_bf16(attn), f"l{li}.out", self.bias_f32[f"l{li}.out"], mp, 32, out_dt=np.float32, placement=pl, on_dispatch=on_disp)
        x = x + out_p
        ln2_b = self._run_ln(x, self.t[f"{p}.layer_norm2.weight"], self.t[f"{p}.layer_norm2.bias"], f"{p}.ln2" if is_pre else None, stats, out_bf16=True)
        h = self.gemm.matmul(ln2_b, f"l{li}.fc1", self.bias_f32[f"l{li}.fc1"], mp, 32, out_dt=np.float32, placement=pl, on_dispatch=on_disp)
        h = self._run_gelu(h, is_pre=is_pre, stats=stats)
        ff_out = self.gemm.matmul(_to_bf16(h), f"l{li}.fc2", self.bias_f32[f"l{li}.fc2"], mp, 32, out_dt=np.float32, placement=pl, on_dispatch=on_disp)
        return x + ff_out

    def forward(
        self,
        pixel_values_bf16: np.ndarray,
        tgt_h: int,
        tgt_w: int,
        on_yield: Any = None,
        record_trace: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        n = tgt_h * tgt_w
        m_tokens = n // 4
        r_tokens = m_tokens // 4
        self.gemm.npu_gemm_ms = 0.0
        self.gemm.npu_gemm_calls = 0
        self.gemm.copy_in_ms = 0.0
        self.gemm.copy_out_ms = 0.0
        self.gelu_ms = 0.0
        self.gelu_calls = 0
        self._last_op_key = None
        stats: dict[str, Any] = {
            "cpu_embed_ms": 0.0,
            "cpu_attn_ms": 0.0,
            "cpu_ln_ms": 0.0,
            "cpu_gelu_ms": 0.0,
            "npu_misc_ms": 0.0,
            "enc_gemm_calls": 0,
            "attn_qkt_calls": 0,
            "attn_pv_calls": 0,
            "attn_sm_calls": 0,
            "npu_gelu_calls": 0,
            "npu_ln_calls": 0,
            "program_switches": 0,
            "npu_ops": 0,
            "cpu_ops": 0,
            "yield_calls": 0,
            "max_yield_gap_ms": 0.0,
            "npu_attn_mode": self.npu_attn,
        }
        if record_trace:
            stats["_op_trace"] = []
        on_disp = lambda ok: self._record_npu_op("enc_gemm_calls", ok, stats)
        t_all = time.monotonic()
        last_yield_t = t_all

        def _do_yield() -> None:
            nonlocal last_yield_t
            now_y = time.monotonic()
            gap_ms = (now_y - last_yield_t) * 1e3
            if gap_ms > stats["max_yield_gap_ms"]:
                stats["max_yield_gap_ms"] = gap_ms
            if on_yield is not None:
                stats["yield_calls"] += 1
                on_yield()
            last_yield_t = time.monotonic()

        # 1. Patch embedding + pos emb (CPU fallback: 588-col patch conv)
        t0 = time.monotonic()
        patches = unpack_patches(pixel_values_bf16, n, self.patch).astype(np.float32)
        x = patches @ self.patch_w.astype(np.float32).T + self.patch_b[None, :]
        pids = nearest_position_ids(tgt_h, tgt_w, self.side)
        x = x + self.pos_emb[pids].astype(np.float32)
        embed_out = x.copy()
        stats["cpu_embed_ms"] = (time.monotonic() - t0) * 1e3
        stats["cpu_ops"] += 1

        # 2. Pre-merger encoder layers 0..=insert_after
        t1 = time.monotonic()
        layer5_out = None
        for li in range(self.insert_after + 1):
            _do_yield()
            x = self._encoder_layer(x, li, 1152, True, stats)
            if li == 5:
                layer5_out = x.copy()
        pre_ms = (time.monotonic() - t1) * 1e3

        # 3. vit_merger (M=264 -> first 256 rows on NPU 256x4608x4608 tm=64, 8 tail rows on M=128 tm=32)
        _do_yield()
        t2 = time.monotonic()
        widx1 = window_index_2x2(tgt_h, tgt_w)
        ln1 = self._run_ln(x, self.t["vpm.vit_merger.layer_norm1.weight"], self.t["vpm.vit_merger.layer_norm1.bias"], "m.ln1", stats)
        ln_w = ln1[widx1]
        res_w = x[widx1]
        qkv_m = self.gemm.matmul(ln_w.astype(bfloat16), "m.qkv", self.bias_f32["m.qkv"], 1152, 32, out_dt=np.float32, placement=self.placement, on_dispatch=on_disp)
        ta = time.monotonic()
        att_m = attn_cpu_f32(qkv_m, m_tokens, 4, self.nh, self.hd)
        stats["cpu_attn_ms"] += (time.monotonic() - ta) * 1e3
        stats["cpu_ops"] += 1
        out_m = self.gemm.matmul(att_m.astype(bfloat16), "m.out", self.bias_f32["m.out"], 1152, 32, out_dt=np.float32, placement=self.placement, on_dispatch=on_disp)
        hw = res_w + out_m
        patch_res = hw.reshape(m_tokens, 4, self.d).mean(axis=1)
        flat = hw.reshape(m_tokens, 4 * self.d)
        pre_m = self._run_ln(flat, self.t["vpm.vit_merger.pre_norm.weight"], self.t["vpm.vit_merger.pre_norm.bias"], None, stats)
        pre_m_b = pre_m.astype(bfloat16)
        m_bias1 = self.t["vpm.vit_merger.linear_1.bias"].astype(np.float32)
        h1_head = self.gemm.matmul(pre_m_b[:256], "m.l1", m_bias1, 256, 64, out_dt=bfloat16, on_dispatch=on_disp)
        h1_tail = self.gemm.matmul(pre_m_b[256:], "m.l1", m_bias1, 128, 32, out_dt=np.float32, on_dispatch=on_disp)
        h1 = np.concatenate([h1_head, h1_tail], axis=0)
        tg = time.monotonic()
        h1 = gelu_tanh_np(h1)
        stats["cpu_gelu_ms"] += (time.monotonic() - tg) * 1e3
        stats["cpu_ops"] += 1
        h1_b = h1.astype(bfloat16)
        zero_b = np.zeros((self.d,), dtype=np.float32)
        m_a = self.gemm.matmul(h1_b[:, :8640], "m.l2_a", zero_b, 512, 64, out_dt=bfloat16, on_dispatch=on_disp)
        m_b = self.gemm.matmul(h1_b[:, 8640:], "m.l2_b", self.merger_l2_b, 512, 64, out_dt=bfloat16, on_dispatch=on_disp)
        merger_out = m_a + m_b + patch_res
        x = merger_out
        merger_ms = (time.monotonic() - t2) * 1e3

        # 4. Post-merger encoder layers
        t3 = time.monotonic()
        for li in range(self.insert_after + 1, self.depth):
            _do_yield()
            x = self._encoder_layer(x, li, 384, False, stats)
        post_ms = (time.monotonic() - t3) * 1e3

        # 5. post_layernorm
        _do_yield()
        t4 = time.monotonic()
        post_ln_out = layernorm_cpu_f32(x, self.t["vpm.post_layernorm.weight"], self.t["vpm.post_layernorm.bias"], self.eps)
        post_ln_ms = (time.monotonic() - t4) * 1e3
        stats["cpu_ln_ms"] += post_ln_ms
        stats["cpu_ops"] += 1

        # 6. resampler.mlp.0
        t5 = time.monotonic()
        widx2 = window_index_2x2(tgt_h // 2, tgt_w // 2)
        r_flat = post_ln_out[widx2].reshape(r_tokens, 4 * self.d)
        r_pre = self._run_ln(r_flat, self.t["resampler.mlp.0.pre_norm.weight"], self.t["resampler.mlp.0.pre_norm.bias"], None, stats)
        r_h = self.gemm.matmul(r_pre.astype(bfloat16), "r.l1", self.t["resampler.mlp.0.linear_1.bias"], 128, 32, out_dt=np.float32, on_dispatch=on_disp)
        tg = time.monotonic()
        r_h = gelu_exact_np(r_h)
        stats["cpu_gelu_ms"] += (time.monotonic() - tg) * 1e3
        stats["cpu_ops"] += 1
        resampler_out = self.gemm.matmul(r_h.astype(bfloat16), "r.l2", self.t["resampler.mlp.0.linear_2.bias"], 128, 32, out_dt=np.float32, on_dispatch=on_disp)
        resamp_ms = (time.monotonic() - t5) * 1e3
        t_end = time.monotonic()
        end_gap = (t_end - last_yield_t) * 1e3
        if end_gap > stats["max_yield_gap_ms"]:
            stats["max_yield_gap_ms"] = end_gap
        total_ms = (t_end - t_all) * 1e3

        # Reconciled, non-double-counted NPU op total!
        stats["npu_ops"] = (
            stats["enc_gemm_calls"]
            + stats["attn_qkt_calls"]
            + stats["attn_pv_calls"]
            + stats["attn_sm_calls"]
            + stats["npu_gelu_calls"]
            + stats["npu_ln_calls"]
        )
        assert stats["enc_gemm_calls"] + stats["attn_qkt_calls"] + stats["attn_pv_calls"] == self.gemm.npu_gemm_calls, (
            f"GEMM count mismatch: {stats['enc_gemm_calls']}+{stats['attn_qkt_calls']}+{stats['attn_pv_calls']} != {self.gemm.npu_gemm_calls}"
        )
        if record_trace:
            stats["op_trace_len"] = len(stats["_op_trace"])
            assert stats["op_trace_len"] == stats["npu_ops"], f"trace len {stats['op_trace_len']} != npu_ops {stats['npu_ops']}"
        stats.update({
            "embed_ms": stats["cpu_embed_ms"],
            "pre_ms": pre_ms,
            "merger_ms": merger_ms,
            "post_ms": post_ms,
            "post_ln_ms": post_ln_ms,
            "resampler_ms": resamp_ms,
            "total_ms": total_ms,
            "npu_gemm_ms": self.gemm.npu_gemm_ms,
            "npu_gemm_calls": self.gemm.npu_gemm_calls,
            "npu_gelu_ms": self.gelu_ms,
            "npu_gelu_calls": self.gelu_calls,
            "copy_in_ms": self.gemm.copy_in_ms,
            "copy_out_ms": self.gemm.copy_out_ms,
        })
        return {
            "vpm.embed_out": embed_out,
            "vpm.layer5_out": layer5_out,
            "vpm.merger_out": merger_out,
            "vpm.post_ln_out": post_ln_out,
            "resampler_out": resampler_out,
        }, stats


def make_input_variants(pv_bf16: np.ndarray, tgt_h: int, tgt_w: int, patch: int = 14, enabled: bool = False) -> list[np.ndarray]:
    if not enabled:
        return [pv_bf16]
    # v0: exact golden input; v1: patch-column flip; v2: 0.96x; v3: 1.04x (golden parity always uses v0).
    n = tgt_h * tgt_w
    p4 = pv_bf16.reshape(3, patch, tgt_h, tgt_w, patch)
    v1 = np.ascontiguousarray(p4[:, :, :, ::-1, :].reshape(pv_bf16.shape))
    pf = pv_bf16.astype(np.float32)
    v2 = np.ascontiguousarray((pf * np.float32(0.96)).astype(bfloat16))
    v3 = np.ascontiguousarray((pf * np.float32(1.04)).astype(bfloat16))
    return [pv_bf16, v1, v2, v3]


def wait_start_file(path: str, run_id: str, timeout_s: float = 240.0) -> float:
    p = Path(path)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if p.is_file():
            parts = p.read_text().strip().split()
            if len(parts) == 2 and parts[0] == run_id:
                return float(parts[1])
        time.sleep(0.005)
    raise RuntimeError(f"start_file_timeout:{path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--precision", choices=["highest", "high", "medium"], default="highest")
    ap.add_argument("--insert-after", type=int, default=6)
    ap.add_argument("--npu-attn", choices=["none", "gemm_only", "full"], default="gemm_only")
    ap.add_argument("--placement", choices=["shims", "tiles"], default="shims")
    ap.add_argument("--qkt-bf16", action="store_true")
    ap.add_argument("--npu-ln", action="store_true")
    ap.add_argument("--no-npu-gelu", action="store_true")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--fps", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--run-id", default="standalone")
    ap.add_argument("--start-file", default="")
    ap.add_argument("--alternate-inputs", action="store_true")
    ap.add_argument("--record-trace", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()
    if _CPU_LIB is not None:
        _CPU_LIB.vit_set_threads(args.cpu_threads)

    refs = load_safetensors(args.ref)
    tgt_h, tgt_w = int(refs["tgt_sizes"][0, 0]), int(refs["tgt_sizes"][0, 1])
    pv = refs["pixel_values"]

    eng = MiniCpmXdnaVision(
        args.pack,
        precision_name=args.precision,
        insert_after=args.insert_after,
        npu_attn=args.npu_attn,
        npu_ln=args.npu_ln,
        npu_gelu=not args.no_npu_gelu,
        placement_name=args.placement,
        qkt_bf16=args.qkt_bf16,
    )
    print(
        f"minicpm-xdna: loaded={eng.load_ms:.1f}ms upload={eng.upload_ms:.1f}ms "
        f"precompile={eng.precompile_ms:.1f}ms precision={args.precision} npu_attn={args.npu_attn} "
        f"placement={args.placement} qkt_bf16={args.qkt_bf16} cpu_helper={'on' if _CPU_LIB is not None else 'off'}({args.cpu_threads}T) "
        f"npu_ln={args.npu_ln} npu_gelu={not args.no_npu_gelu} tgt_sizes=({tgt_h},{tgt_w}) alt_inputs={args.alternate_inputs}"
    )

    digests = []
    run_stats = []
    last_out = None
    for r in range(args.repeat):
        outs, st = eng.forward(pv, tgt_h, tgt_w, record_trace=(args.record_trace and r == args.repeat - 1))
        if "_op_trace" in st:
            st["op_trace_summary"] = {
                "enc_gemm_calls": st["enc_gemm_calls"],
                "attn_qkt_calls": st["attn_qkt_calls"],
                "attn_pv_calls": st["attn_pv_calls"],
                "attn_sm_calls": st["attn_sm_calls"],
                "npu_gelu_calls": st["npu_gelu_calls"],
                "npu_ln_calls": st["npu_ln_calls"],
                "npu_ops_reconciled": st["npu_ops"],
                "program_switches": st["program_switches"],
                "trace_entries": len(st["_op_trace"]),
            }
            del st["_op_trace"]
        h = hashlib.blake2b(outs["resampler_out"].astype(np.float32).tobytes(), digest_size=32).hexdigest()
        digests.append(h)
        run_stats.append(st)
        last_out = outs
        print(
            f"run {r+1}/{args.repeat}: total={st['total_ms']:.2f}ms "
            f"[emb={st['embed_ms']:.1f} pre={st['pre_ms']:.1f} mrg={st['merger_ms']:.1f} "
            f"post={st['post_ms']:.1f} pln={st['post_ln_ms']:.1f} res={st['resampler_ms']:.1f}] "
            f"(npu_gemm={st['npu_gemm_ms']:.2f} [qkt={st.get('qkt_ms',0):.1f} pv={st.get('pv_ms',0):.1f}] "
            f"npu_gelu={st['npu_gelu_ms']:.2f} npu_misc={st['npu_misc_ms']:.2f} "
            f"sm={st.get('sm_ms',0):.1f} copy_in={st['copy_in_ms']:.2f} copy_out={st['copy_out_ms']:.2f} "
            f"cpu_attn={st['cpu_attn_ms']:.2f} cpu_ln={st['cpu_ln_ms']:.2f} cpu_gelu={st['cpu_gelu_ms']:.2f}) "
            f"npu_ops={st['npu_ops']} [gemm={st['enc_gemm_calls']} qkt={st['attn_qkt_calls']} pv={st['attn_pv_calls']} sm={st['attn_sm_calls']} gelu={st['npu_gelu_calls']} ln={st['npu_ln_calls']}] "
            f"sw={st['program_switches']} cpu_ops={st['cpu_ops']} b2={h[:16]}"
        )

    checks = []
    all_pass = True
    for k in ["vpm.embed_out", "vpm.layer5_out", "vpm.merger_out", "vpm.post_ln_out", "resampler_out"]:
        ref_arr = refs[k]
        if ref_arr.ndim == 3 and ref_arr.shape[0] == 1:
            ref_arr = ref_arr[0]
        s = compare(k, last_out[k], ref_arr)
        if not s["pass"]:
            all_pass = False
        checks.append(s)
        print(
            f"  [{'PASS' if s['pass'] else 'FAIL'}] {k:16s} len={s['len']:7d} "
            f"cos={s['cosine']:.6f} rel_l2={s['rel_l2']:.6f} max_abs={s['max_abs']:.6f} "
            f"non_finite={s['non_finite']} b2={s['digest'][:16]}"
        )
    repeatable = len(set(digests)) == 1
    print(f"repeatability: {'EXACT' if repeatable else 'DIFF'} ({args.repeat} run(s))")

    stream_doc = None
    t_start_abs = 0.0
    if args.fps > 0 and args.seconds > 0:
        variants = make_input_variants(pv, tgt_h, tgt_w, eng.patch, enabled=args.alternate_inputs)
        period_s = 1.0 / args.fps
        n_frames = int(round(args.seconds * args.fps))
        print(f"READY run_id={args.run_id} mono={time.monotonic():.6f}", flush=True)
        t_start_abs = wait_start_file(args.start_file, args.run_id) if args.start_file else time.monotonic()
        print(f"pacing stream: {n_frames} frames @ {args.fps:.2f} fps ({args.seconds:.1f} s) policy=newest_pending...", flush=True)
        records = []
        late = 0
        next_fi = 0
        pending: tuple[int, float] | None = None

        def enqueue(now_abs: float) -> None:
            nonlocal next_fi, pending, late
            while next_fi < n_frames:
                due_abs = t_start_abs + next_fi * period_s
                if due_abs <= now_abs:
                    if pending is not None:
                        old_fi, old_due = pending
                        late += 1
                        records.append({
                            "frame": old_fi,
                            "due_ms": (old_due - t_start_abs) * 1e3,
                            "abs_release_mono": old_due,
                            "abs_start_mono": None,
                            "abs_done_mono": None,
                            "start_ms": None,
                            "done_ms": None,
                            "exec_ms": None,
                            "e2e_from_due_ms": None,
                            "late_or_dropped": True,
                            "status": "dropped_replaced",
                        })
                    pending = (next_fi, due_abs)
                    next_fi += 1
                else:
                    break

        while next_fi < n_frames or pending is not None:
            enqueue(time.monotonic())
            if pending is not None:
                fi, due_abs = pending
                pending = None
                arrive_abs = time.monotonic()
                vi = fi % len(variants)
                outs, st = eng.forward(variants[vi], tgt_h, tgt_w)
                done_abs = time.monotonic()
                fin_ok = bool(np.all(np.isfinite(outs["resampler_out"])))
                e2e_ms = (done_abs - due_abs) * 1e3
                is_late = (not fin_ok) or (e2e_ms > period_s * 1e3)
                if is_late:
                    late += 1
                records.append({
                    "frame": fi,
                    "variant_id": vi,
                    "due_ms": (due_abs - t_start_abs) * 1e3,
                    "arrive_ms": (arrive_abs - t_start_abs) * 1e3,
                    "start_ms": (arrive_abs - t_start_abs) * 1e3,
                    "done_ms": (done_abs - t_start_abs) * 1e3,
                    "abs_release_mono": due_abs,
                    "abs_start_mono": arrive_abs,
                    "abs_done_mono": done_abs,
                    "exec_ms": (done_abs - arrive_abs) * 1e3,
                    "e2e_from_due_ms": e2e_ms,
                    "late_or_dropped": is_late,
                    "status": "failed" if not fin_ok else ("late" if is_late else "on_time"),
                    "npu_ops": st["npu_ops"],
                    "program_switches": st["program_switches"],
                    "npu_gemm_ms": st["npu_gemm_ms"],
                    "npu_gelu_ms": st["npu_gelu_ms"],
                    "npu_misc_ms": st["npu_misc_ms"],
                    "copy_in_ms": st["copy_in_ms"],
                    "copy_out_ms": st["copy_out_ms"],
                    "cpu_attn_ms": st["cpu_attn_ms"],
                    "cpu_ln_ms": st["cpu_ln_ms"],
                    "cpu_gelu_ms": st["cpu_gelu_ms"],
                    "digest_16": hashlib.blake2b(outs["resampler_out"].astype(np.float32).tobytes(), digest_size=32).hexdigest()[:16],
                })
                continue
            rem = (t_start_abs + next_fi * period_s) - time.monotonic()
            if rem > 0:
                time.sleep(min(0.01, rem))

        records.sort(key=lambda r: r["frame"])
        e2es = sorted(r["e2e_from_due_ms"] for r in records if r["e2e_from_due_ms"] is not None)
        stream_doc = {
            "policy": "newest_pending",
            "fps": args.fps,
            "seconds": args.seconds,
            "total_frames": n_frames,
            "late_or_dropped": late,
            "e2e_p50_ms": e2es[len(e2es) // 2] if e2es else None,
            "e2e_p95_ms": e2es[min(len(e2es) - 1, int(len(e2es) * 0.95))] if e2es else None,
            "e2e_max_ms": e2es[-1] if e2es else None,
            "frames": records,
        }
        print(
            f"stream done: {n_frames} frames, late_or_dropped={late}, "
            f"e2e p50={stream_doc['e2e_p50_ms']} p95={stream_doc['e2e_p95_ms']} max={stream_doc['e2e_max_ms']}"
        )

    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "run_id": args.run_id,
            "t_start_abs": t_start_abs,
            "backend": f"xdna2-aie2p-hybrid-{args.precision}-attn_{args.npu_attn}",
            "precision": args.precision,
            "npu_attn": args.npu_attn,
            "placement": args.placement,
            "qkt_bf16": args.qkt_bf16,
            "alternate_inputs": args.alternate_inputs,
            "cpu_helper": _CPU_LIB is not None,
            "cpu_threads": args.cpu_threads,
            "npu_ln": args.npu_ln,
            "npu_gelu": not args.no_npu_gelu,
            "insert_after": args.insert_after,
            "load_ms": eng.load_ms,
            "upload_ms": eng.upload_ms,
            "precompile_ms": eng.precompile_ms,
            "all_pass": all_pass,
            "repeatable": repeatable,
            "runs": run_stats,
            "checkpoints": checks,
            "stream": stream_doc,
        }, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
