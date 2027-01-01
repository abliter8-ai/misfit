#!/usr/bin/env python3
"""Standalone streaming MiniCPM-o 5.5 audio encoder on AMD XDNA 2 (npu2 / AIE2P).

Offloads all 24-layer Whisper BF16 matmuls (fused QKV [3072,1024], Out [1024,1024],
FC1 [4096,1024], FC2 [1024,4096]) and projector matmuls ([2048,1024], [2048,2048]) to
XDNA 2 via the isolated FastFlow SDK (`iron.operators.GEMM`), while keeping mel, conv1/2,
LayerNorm, GELU, and variable-length cached attention on the host (explicitly timed and
counted). Zero faf/faf-live dependencies, strict cache-maintenance (`_sync_to_device` /
`_sync_from_device`), and exact per-session state separation.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ml_dtypes import bfloat16

import aie.iron as iron
from iron.common import Precision
from iron.operators.gemm import GEMM, GEMMPlacement

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minicpm_audio_runner import (
    D_MODEL, N_LAYERS, OUT_DIM, SR, SafetensorsMmap, compare, load_audio_lib,
)

AUD_FFN = 4096
AUD_NH = 16
AUD_HD = 64
AUD_MAX_CTX = 1500
AUD_LN_EPS = 1e-5
AUD_POOL = 5


def _write_buf(buf: Any, src: np.ndarray, zero_rest: bool = True) -> None:
    view = buf.numpy()
    r, c = src.shape
    view[:r, :c] = src
    if zero_rest:
        if r < view.shape[0]:
            view[r:, :] = 0
        if c < view.shape[1]:
            view[:r, c:] = 0
    if hasattr(buf, "_sync_to_device"):
        buf._sync_to_device()


def _load_c_gelu():
    so = Path(__file__).with_name("libminicpm_audio_cpu.so")
    if not so.is_file():
        return None
    lib = ctypes.CDLL(str(so))
    lib.audio_gelu_exact_f32.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_int]
    return lib.audio_gelu_exact_f32


_C_GELU = _load_c_gelu()


def gelu_exact_np(x: np.ndarray) -> np.ndarray:
    xf = np.ascontiguousarray(x, dtype=np.float32)
    if _C_GELU is not None:
        _C_GELU(xf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), xf.size)
        return xf
    sign = np.where(xf < 0, -1.0, 1.0)
    ax = np.abs(xf) * 0.7071067811865476
    t = 1.0 / (1.0 + 0.3275911 * ax)
    erf = sign * (1.0 - (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) * np.exp(-ax * ax))
    return (0.5 * xf * (1.0 + erf)).astype(np.float32)


def layernorm_np(x: np.ndarray, w_f32: np.ndarray, b_f32: np.ndarray, eps: float = AUD_LN_EPS) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * w_f32 + b_f32


class XdnaAudioEncoder:
    def __init__(self, weights_path: str, kv_f16: bool = True, precision_name: str = "highest", num_cols: int = 8):
        t0 = time.monotonic()
        self.st = SafetensorsMmap(weights_path)
        self.kv_f16 = kv_f16
        self.num_cols = num_cols
        self.precision = {
            "highest": Precision.HIGHEST,
            "high": Precision.HIGH,
            "medium": Precision.MEDIUM,
        }[precision_name]

        # Host copies of tiny conv/pos/norm/bias tensors (BF16->F32 once for norms/biases/conv).
        self.conv1_w = self.st.array("apm.conv1.weight").astype(np.float32)
        self.conv1_b = self.st.array("apm.conv1.bias").astype(np.float32)
        self.conv2_w = self.st.array("apm.conv2.weight").astype(np.float32)
        self.conv2_b = self.st.array("apm.conv2.bias").astype(np.float32)
        self.pos_emb = self.st.array("apm.embed_positions.weight").astype(np.float32)
        self.fln_w = self.st.array("apm.layer_norm.weight").astype(np.float32)
        self.fln_b = self.st.array("apm.layer_norm.bias").astype(np.float32)
        self.p1_b = self.st.array("audio_projection_layer.linear1.bias").astype(np.float32)
        self.p2_b = self.st.array("audio_projection_layer.linear2.bias").astype(np.float32)

        self.ln_params = []
        self.biases = []
        self.load_ms = (time.monotonic() - t0) * 1e3

        # Upload BF16 weights directly to NPU (fuse Q;K;V -> [3072, 1024] to halve launches).
        tu0 = time.monotonic()
        self.w_npu: dict[str, Any] = {}
        zero_k = np.zeros((D_MODEL,), dtype=np.float32)
        for l in range(N_LAYERS):
            px = f"apm.layers.{l}"
            self.ln_params.append((
                self.st.array(f"{px}.self_attn_layer_norm.weight").astype(np.float32),
                self.st.array(f"{px}.self_attn_layer_norm.bias").astype(np.float32),
                self.st.array(f"{px}.final_layer_norm.weight").astype(np.float32),
                self.st.array(f"{px}.final_layer_norm.bias").astype(np.float32),
            ))
            qb = self.st.array(f"{px}.self_attn.q_proj.bias").astype(np.float32)
            vb = self.st.array(f"{px}.self_attn.v_proj.bias").astype(np.float32)
            self.biases.append((
                np.concatenate([qb, zero_k, vb], axis=0),
                self.st.array(f"{px}.self_attn.out_proj.bias").astype(np.float32),
                self.st.array(f"{px}.fc1.bias").astype(np.float32),
                self.st.array(f"{px}.fc2.bias").astype(np.float32),
            ))
            q_w = self.st.array(f"{px}.self_attn.q_proj.weight")
            k_w = self.st.array(f"{px}.self_attn.k_proj.weight")
            v_w = self.st.array(f"{px}.self_attn.v_proj.weight")
            qkv = np.concatenate([q_w, k_w, v_w], axis=0)  # [3072, 1024] BF16
            self.w_npu[f"l{l}.qkv"] = iron.tensor(qkv, dtype=bfloat16, device="npu")
            self.w_npu[f"l{l}.o"] = iron.tensor(self.st.array(f"{px}.self_attn.out_proj.weight").copy(), dtype=bfloat16, device="npu")
            self.w_npu[f"l{l}.fc1"] = iron.tensor(self.st.array(f"{px}.fc1.weight").copy(), dtype=bfloat16, device="npu")
            self.w_npu[f"l{l}.fc2"] = iron.tensor(self.st.array(f"{px}.fc2.weight").copy(), dtype=bfloat16, device="npu")
        self.w_npu["p1"] = iron.tensor(self.st.array("audio_projection_layer.linear1.weight").copy(), dtype=bfloat16, device="npu")
        self.w_npu["p2"] = iron.tensor(self.st.array("audio_projection_layer.linear2.weight").copy(), dtype=bfloat16, device="npu")
        self.upload_ms = (time.monotonic() - tu0) * 1e3

        # Precompile the 5 unique GEMM shapes (M=64, exact multiples of 64/512 -> 0% column waste).
        tc0 = time.monotonic()
        self.ops: dict[tuple[int, int, int], GEMM] = {}
        self.buf_a: dict[int, Any] = {}
        self.buf_c: dict[int, Any] = {}
        for mp, kp, np_ in [
            (64, 1024, 3072),
            (64, 1024, 1024),
            (64, 1024, 4096),
            (64, 4096, 1024),
            (64, 1024, 2048),
            (64, 2048, 2048),
        ]:
            if kp not in self.buf_a:
                self.buf_a[kp] = iron.zeros((mp, kp), dtype=bfloat16, device="npu")
            if np_ not in self.buf_c:
                self.buf_c[np_] = iron.zeros((mp, np_), dtype=np.float32, device="npu")
            op = GEMM(
                M=mp, K=kp, N=np_,
                num_aie_columns=self.num_cols,
                tile_m=32, tile_k=64, tile_n=64,
                b_col_maj=True, c_col_maj=False,
                placement=GEMMPlacement.SHIMS,
                precision=self.precision, accumulate_f32=True,
                output_dtype=np.float32,
            )
            op(self.buf_a[kp], iron.zeros((np_, kp), dtype=bfloat16, device="npu"), self.buf_c[np_])
            self.ops[(mp, kp, np_)] = op
        self.precompile_ms = (time.monotonic() - tc0) * 1e3

        # Per-session KV cache storage (explicit reset). Keeps exact FP16-rounded values when
        # kv_f16=True without re-casting all 1,500 historical rows from FP16->FP32 every chunk.
        self.kv_iter = 0
        self.kv_len = 0
        self.k_cache = [np.zeros((AUD_MAX_CTX, D_MODEL), dtype=np.float32) for _ in range(N_LAYERS)]
        self.v_cache = [np.zeros((AUD_MAX_CTX, D_MODEL), dtype=np.float32) for _ in range(N_LAYERS)]

    def clear_kv(self) -> None:
        self.kv_iter = 0
        self.kv_len = 0

    def _npu_gemm(self, a_f32: np.ndarray, w_key: str, bias_f32: np.ndarray, kp: int, np_: int, tim: dict[str, float]) -> np.ndarray:
        m_real = a_f32.shape[0]
        tc = time.monotonic()
        ab = self.buf_a[kp]
        _write_buf(ab, a_f32.astype(bfloat16), zero_rest=True)
        tim["copy_in_ms"] += (time.monotonic() - tc) * 1e3

        cb = self.buf_c[np_]
        tg = time.monotonic()
        self.ops[(64, kp, np_)](ab, self.w_npu[w_key], cb)
        tim["npu_gemm_ms"] += (time.monotonic() - tg) * 1e3
        tim["npu_ops"] += 1

        td = time.monotonic()
        if hasattr(cb, "_sync_from_device"):
            cb._sync_from_device()
        out = np.array(cb.numpy()[:m_real, :np_], dtype=np.float32, copy=True)
        tim["copy_out_ms"] += (time.monotonic() - td) * 1e3
        out += bias_f32[None, :]
        return out

    def _conv1d_gelu(self, x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int) -> np.ndarray:
        # x: [cin, len], w: [cout, cin, 3]
        cin, length = x.shape
        cout = w.shape[0]
        padded = np.pad(x, ((0, 0), (1, 1)), mode="constant")
        out_len = (length + 2 - 3) // stride + 1
        cols = np.empty((cin * 3, out_len), dtype=np.float32)
        for k in range(3):
            cols[k * cin : (k + 1) * cin, :] = padded[:, k : k + out_len * stride : stride]
        w2 = w.transpose(0, 2, 1).reshape(cout, cin * 3)
        y = (w2 @ cols) + b[:, None]
        return gelu_exact_np(y)

    def encode_mel(self, mel_f32: np.ndarray, trim_pre: int = 0, trim_suf: int = 0) -> tuple[np.ndarray, dict[str, Any]]:
        t_all = time.monotonic()
        tim: dict[str, float] = {
            "host_conv_ms": 0.0, "host_ln_ms": 0.0, "host_attn_ms": 0.0, "host_gelu_ms": 0.0,
            "copy_in_ms": 0.0, "copy_out_ms": 0.0, "npu_gemm_ms": 0.0, "npu_ops": 0, "cpu_ops": 0,
        }
        mel_len = mel_f32.shape[1]
        n_conv = (mel_len - 1) // 2 + 1
        n_tok = n_conv - trim_pre - trim_suf
        if self.kv_len + n_conv >= AUD_MAX_CTX:
            self.clear_kv()
        pos_off = self.kv_iter * n_tok
        if pos_off + n_tok > AUD_MAX_CTX:
            self.clear_kv()
            pos_off = 0
        n_cached = self.kv_len
        total_kv = n_cached + n_tok

        t0 = time.monotonic()
        c1 = self._conv1d_gelu(mel_f32, self.conv1_w, self.conv1_b, stride=1)
        c2 = self._conv1d_gelu(c1, self.conv2_w, self.conv2_b, stride=2)
        x = c2[:, trim_pre : n_conv - trim_suf].T.copy()  # [n_tok, 1024]
        conv2_trim = x.copy()
        x += self.pos_emb[pos_off : pos_off + n_tok]
        tim["host_conv_ms"] = (time.monotonic() - t0) * 1e3
        tim["cpu_ops"] += 2

        scale = np.float32(AUD_HD ** -0.5)
        for l in range(N_LAYERS):
            ln1w, ln1b, ln2w, ln2b = self.ln_params[l]
            qkvb, ob, f1b, f2b = self.biases[l]

            tl = time.monotonic()
            h = layernorm_np(x, ln1w, ln1b)
            tim["host_ln_ms"] += (time.monotonic() - tl) * 1e3
            tim["cpu_ops"] += 1

            qkv = self._npu_gemm(h, f"l{l}.qkv", qkvb, 1024, 3072, tim)
            q = qkv[:, :D_MODEL]
            k = qkv[:, D_MODEL : 2 * D_MODEL]
            v = qkv[:, 2 * D_MODEL :]

            ta = time.monotonic()
            if self.kv_f16:
                self.k_cache[l][n_cached:total_kv] = k.astype(np.float16).astype(np.float32)
                self.v_cache[l][n_cached:total_kv] = v.astype(np.float16).astype(np.float32)
            else:
                self.k_cache[l][n_cached:total_kv] = k
                self.v_cache[l][n_cached:total_kv] = v
            qh = q.reshape(n_tok, AUD_NH, AUD_HD).transpose(1, 0, 2)
            kh = self.k_cache[l][:total_kv].reshape(total_kv, AUD_NH, AUD_HD).transpose(1, 0, 2)
            vh = self.v_cache[l][:total_kv].reshape(total_kv, AUD_NH, AUD_HD).transpose(1, 0, 2)
            sc = (qh @ kh.transpose(0, 2, 1)) * scale
            sc -= sc.max(axis=-1, keepdims=True)
            p = np.exp(sc)
            p /= p.sum(axis=-1, keepdims=True)
            att = (p @ vh).transpose(1, 0, 2).reshape(n_tok, D_MODEL)
            tim["host_attn_ms"] += (time.monotonic() - ta) * 1e3
            tim["cpu_ops"] += 1

            x = x + self._npu_gemm(att, f"l{l}.o", ob, 1024, 1024, tim)

            tl = time.monotonic()
            h2 = layernorm_np(x, ln2w, ln2b)
            tim["host_ln_ms"] += (time.monotonic() - tl) * 1e3
            tim["cpu_ops"] += 1

            ff = self._npu_gemm(h2, f"l{l}.fc1", f1b, 1024, 4096, tim)
            tg = time.monotonic()
            ff = gelu_exact_np(ff)
            tim["host_gelu_ms"] += (time.monotonic() - tg) * 1e3
            tim["cpu_ops"] += 1
            x = x + self._npu_gemm(ff, f"l{l}.fc2", f2b, 4096, 1024, tim)

        self.kv_iter += 1
        self.kv_len = total_kv

        tl = time.monotonic()
        fln = layernorm_np(x, self.fln_w, self.fln_b)
        tim["host_ln_ms"] += (time.monotonic() - tl) * 1e3
        p1 = np.maximum(self._npu_gemm(fln, "p1", self.p1_b, 1024, 2048, tim), 0.0)
        p2 = self._npu_gemm(p1, "p2", self.p2_b, 2048, 2048, tim)
        n_out = (n_tok - AUD_POOL) // AUD_POOL + 1
        pooled = p2[: n_out * AUD_POOL].reshape(n_out, AUD_POOL, OUT_DIM).mean(axis=1)
        tim["total_ms"] = (time.monotonic() - t_all) * 1e3
        tim["conv2_trim"] = conv2_trim
        tim["fln"] = fln
        return pooled, tim


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--precision", choices=["highest", "high", "medium"], default="highest")
    ap.add_argument("--kv-f16", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    eng = XdnaAudioEncoder(args.weights, kv_f16=bool(args.kv_f16), precision_name=args.precision)
    print(f"audio-xdna: loaded={eng.load_ms:.1f}ms upload={eng.upload_ms:.1f}ms precompile={eng.precompile_ms:.1f}ms precision={args.precision} kv_f16={args.kv_f16}")
    g = SafetensorsMmap(args.golden)
    mel0 = np.ascontiguousarray(g.array("mel0").astype(np.float32))
    mel1 = np.ascontiguousarray(g.array("mel1").astype(np.float32))

    digests = []
    run_stats = []
    last_checks = []
    for r in range(args.repeat):
        eng.clear_kv()
        o0, t0 = eng.encode_mel(mel0, 0, 0)
        o1, t1 = eng.encode_mel(mel1, 0, 0)
        dig = hashlib.blake2b(o0.tobytes() + o1.tobytes(), digest_size=32).hexdigest()
        digests.append(dig)
        s0 = {k: v for k, v in t0.items() if k not in ("conv2_trim", "fln")}
        s1 = {k: v for k, v in t1.items() if k not in ("conv2_trim", "fln")}
        run_stats.append({"c0": s0, "c1": s1})
        print(
            f"run {r+1}/{args.repeat}: c0={s0['total_ms']:.2f}ms (npu={s0['npu_gemm_ms']:.1f} cin={s0['copy_in_ms']:.1f} cout={s0['copy_out_ms']:.1f} conv={s0['host_conv_ms']:.1f} attn={s0['host_attn_ms']:.1f} ln={s0['host_ln_ms']:.1f} gelu={s0['host_gelu_ms']:.1f}) "
            f"c1={s1['total_ms']:.2f}ms npu_ops={s0['npu_ops']} cpu_ops={s0['cpu_ops']} b2={dig[:12]}"
        )
        if r == args.repeat - 1:
            last_checks = [
                compare("conv2_out0", t0["conv2_trim"], g.array("conv2_out0")),
                compare("apm_out0", t0["fln"], g.array("apm_out0")),
                compare("audio_out0", o0, g.array("audio_out0")),
                compare("apm_out1", t1["fln"], g.array("apm_out1")),
                compare("audio_out1", o1, g.array("audio_out1")),
            ]
    g.close()
    for c in last_checks:
        print(f"  [CK] {c['name']:12s} cos={c['cosine']:.6f} rel_l2={c['rel_l2']:.6f} max_abs={c['max_abs']:.6f} nf={c['non_finite']} b2={c['digest'][:16]}")
    rep = len(set(digests)) == 1
    print(f"repeatability: {'EXACT' if rep else 'DIFF'} ({args.repeat} run(s))")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "backend": f"xdna2-aie2p-audio-{args.precision}",
            "load_ms": eng.load_ms, "upload_ms": eng.upload_ms, "precompile_ms": eng.precompile_ms,
            "repeatable": rep, "runs": run_stats, "checkpoints": last_checks,
        }, indent=2))


if __name__ == "__main__":
    main()
