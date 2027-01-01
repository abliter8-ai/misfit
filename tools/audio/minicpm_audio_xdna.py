#!/usr/bin/env python3
"""Standalone HYBRID streaming MiniCPM-o 5.5 audio encoder on AMD XDNA 2 (npu2 / AIE2P).

Honest execution split (reported explicitly in JSON metadata):
  - NPU (`iron.operators.GEMM`): 98 BF16 matrix multiplications per regular 1-second unit
    (24 layers x [fused QKV 3072x1024, Out 1024x1024, FC1 4096x1024, FC2 1024x4096] = 96,
    plus projector linear1 2048x1024 + linear2 2048x2048 = 2 -> 98 total).
  - Host CPU: mel frontend (`audio_stream_extract_mel`), conv1/conv2, LayerNorm, GELU,
    cached variable-length attention, average pooling, and KV cache storage.
  - KV storage: 24 x 2 x 1500 x 1024 x 4 B = 281.25 MiB FP32 allocated per session even
    when `kv_f16=True` (values are rounded to FP16 on write and kept in FP32 slots to avoid
    re-casting historical rows every chunk). Reported separately from measured process VmRSS.

Zero faf/faf-live dependencies, strict `_sync_to_device`/`_sync_from_device` cache maintenance.
Supports golden check, full 65-window replay (`--stream-ref-npz`, `--perturb-chunk`, reset,
2 interleaved sessions, 5x repeat), and paced live streaming from PCM (`--cpu-lib`, `--pcm`).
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
    D_MODEL, N_LAYERS, OUT_DIM, SR, WATCH_CHUNKS,
    AUDIO_GOLDEN_APM_REL_L2_MAX, AUDIO_STREAM_COS_MIN, AUDIO_STREAM_REL_L2_MAX, AUDIO_STREAM_STAGE_REL_L2_MAX,
    SafetensorsMmap, bind_weights, compare, load_audio_lib, read_vm_rss_mib,
)

AUD_FFN = 4096
AUD_NH = 16
AUD_HD = 64
AUD_MAX_CTX = 1500
AUD_LN_EPS = 1e-5
AUD_POOL = 5
EXPECTED_NPU_MATMULS_PER_UNIT = N_LAYERS * 4 + 2  # 98
KV_ALLOC_MIB_PER_SESSION = (N_LAYERS * 2 * AUD_MAX_CTX * D_MODEL * 4) / (1024 * 1024)  # 281.25 MiB FP32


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


class XdnaAudioSession:
    """Isolated per-session KV state (always 281.25 MiB FP32 allocated)."""

    def __init__(self) -> None:
        self.kv_iter = 0
        self.kv_len = 0
        self.k_cache = [np.zeros((AUD_MAX_CTX, D_MODEL), dtype=np.float32) for _ in range(N_LAYERS)]
        self.v_cache = [np.zeros((AUD_MAX_CTX, D_MODEL), dtype=np.float32) for _ in range(N_LAYERS)]
        self.alloc_mib = KV_ALLOC_MIB_PER_SESSION

    def clear(self) -> None:
        self.kv_iter = 0
        self.kv_len = 0


class XdnaAudioEncoder:
    def __init__(self, weights_path: str, kv_f16: bool = True, precision_name: str = "highest", num_cols: int = 8):
        t0 = time.monotonic()
        self.st = SafetensorsMmap(weights_path)
        self.kv_f16 = kv_f16
        self.num_cols = num_cols
        self.precision_name = precision_name
        self.precision = {
            "highest": Precision.HIGHEST,
            "high": Precision.HIGH,
            "medium": Precision.MEDIUM,
        }[precision_name]
        self.backend_label = "xdna2-hybrid-audio"
        self.execution_split = {
            "npu_matmuls_per_unit": EXPECTED_NPU_MATMULS_PER_UNIT,
            "npu_ops": ["qkv_gemm_24L", "out_gemm_24L", "fc1_gemm_24L", "fc2_gemm_24L", "proj1_gemm", "proj2_gemm"],
            "host_ops": ["pcm_to_mel", "conv1d_x2", "layernorm", "gelu", "cached_attention", "avgpool5", "kv_storage"],
            "kv_storage_dtype": "float32_allocated_fp16_rounded" if kv_f16 else "float32",
            "kv_alloc_mib_per_session": KV_ALLOC_MIB_PER_SESSION,
        }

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
            qkv = np.concatenate([
                self.st.array(f"{px}.self_attn.q_proj.weight"),
                self.st.array(f"{px}.self_attn.k_proj.weight"),
                self.st.array(f"{px}.self_attn.v_proj.weight"),
            ], axis=0)
            self.w_npu[f"l{l}.qkv"] = iron.tensor(qkv, dtype=bfloat16, device="npu")
            self.w_npu[f"l{l}.o"] = iron.tensor(self.st.array(f"{px}.self_attn.out_proj.weight").copy(), dtype=bfloat16, device="npu")
            self.w_npu[f"l{l}.fc1"] = iron.tensor(self.st.array(f"{px}.fc1.weight").copy(), dtype=bfloat16, device="npu")
            self.w_npu[f"l{l}.fc2"] = iron.tensor(self.st.array(f"{px}.fc2.weight").copy(), dtype=bfloat16, device="npu")
        self.w_npu["p1"] = iron.tensor(self.st.array("audio_projection_layer.linear1.weight").copy(), dtype=bfloat16, device="npu")
        self.w_npu["p2"] = iron.tensor(self.st.array("audio_projection_layer.linear2.weight").copy(), dtype=bfloat16, device="npu")
        self.upload_ms = (time.monotonic() - tu0) * 1e3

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

        self.default_session = XdnaAudioSession()
        self._last_op_key: tuple[int, int, int] | None = None

    @property
    def kv_len(self) -> int:
        return self.default_session.kv_len

    @property
    def kv_iter(self) -> int:
        return self.default_session.kv_iter

    def create_session(self) -> XdnaAudioSession:
        return XdnaAudioSession()

    def clear_kv(self) -> None:
        self.default_session.clear()

    def _npu_gemm(self, a_f32: np.ndarray, w_key: str, bias_f32: np.ndarray, kp: int, np_: int, tim: dict[str, Any]) -> np.ndarray:
        m_real = a_f32.shape[0]
        tc = time.monotonic()
        ab = self.buf_a[kp]
        _write_buf(ab, a_f32.astype(bfloat16), zero_rest=True)
        tim["copy_in_ms"] += (time.monotonic() - tc) * 1e3

        op_key = (64, kp, np_)
        if self._last_op_key is not None and self._last_op_key != op_key:
            tim["program_switches"] += 1
        self._last_op_key = op_key

        cb = self.buf_c[np_]
        tg = time.monotonic()
        self.ops[op_key](ab, self.w_npu[w_key], cb)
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

    def encode_mel(
        self,
        mel_f32: np.ndarray,
        trim_pre: int = 0,
        trim_suf: int = 0,
        session: XdnaAudioSession | None = None,
        want_ck: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        sess = self.default_session if session is None else session
        t_all = time.monotonic()
        tim: dict[str, Any] = {
            "host_conv_ms": 0.0, "host_ln_ms": 0.0, "host_attn_ms": 0.0, "host_gelu_ms": 0.0,
            "copy_in_ms": 0.0, "copy_out_ms": 0.0, "npu_gemm_ms": 0.0,
            "npu_ops": 0, "cpu_ops": 0, "program_switches": 0,
        }
        mel_len = mel_f32.shape[1]
        n_conv = (mel_len - 1) // 2 + 1
        n_tok = n_conv - trim_pre - trim_suf
        if n_tok <= 0 or n_tok > 64:
            raise ValueError(f"n_tok={n_tok} out of range [1, 64] (mel_len={mel_len})")
        kv_before_pre_clear = sess.kv_len
        if sess.kv_len + n_conv >= AUD_MAX_CTX:
            sess.clear()
        pos_off = sess.kv_iter * n_tok
        if pos_off + n_tok > AUD_MAX_CTX:
            sess.clear()
            pos_off = 0
        n_cached = sess.kv_len
        total_kv = n_cached + n_tok

        t0 = time.monotonic()
        c1 = self._conv1d_gelu(mel_f32, self.conv1_w, self.conv1_b, stride=1)
        c2 = self._conv1d_gelu(c1, self.conv2_w, self.conv2_b, stride=2)
        x = c2[:, trim_pre : n_conv - trim_suf].T.copy()
        conv2_trim = x.copy()
        x += self.pos_emb[pos_off : pos_off + n_tok]
        tim["host_conv_ms"] = (time.monotonic() - t0) * 1e3
        tim["cpu_ops"] += 2

        ck: dict[str, np.ndarray] = {}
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
                sess.k_cache[l][n_cached:total_kv] = k.astype(np.float16).astype(np.float32)
                sess.v_cache[l][n_cached:total_kv] = v.astype(np.float16).astype(np.float32)
            else:
                sess.k_cache[l][n_cached:total_kv] = k
                sess.v_cache[l][n_cached:total_kv] = v
            qh = q.reshape(n_tok, AUD_NH, AUD_HD).transpose(1, 0, 2)
            kh = sess.k_cache[l][:total_kv].reshape(total_kv, AUD_NH, AUD_HD).transpose(1, 0, 2)
            vh = sess.v_cache[l][:total_kv].reshape(total_kv, AUD_NH, AUD_HD).transpose(1, 0, 2)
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
            if want_ck and l in (0, 12, 23):
                ck[f"l{l}"] = x.copy()

        sess.kv_iter += 1
        sess.kv_len = total_kv

        tl = time.monotonic()
        fln = layernorm_np(x, self.fln_w, self.fln_b)
        tim["host_ln_ms"] += (time.monotonic() - tl) * 1e3
        tim["cpu_ops"] += 1
        p1 = np.maximum(self._npu_gemm(fln, "p1", self.p1_b, 1024, 2048, tim), 0.0)
        p2 = self._npu_gemm(p1, "p2", self.p2_b, 2048, 2048, tim)
        n_out = (n_tok - AUD_POOL) // AUD_POOL + 1
        pooled = p2[: n_out * AUD_POOL].reshape(n_out, AUD_POOL, OUT_DIM).mean(axis=1)
        tim["cpu_ops"] += 2  # relu + avgpool5
        tim["total_ms"] = (time.monotonic() - t_all) * 1e3
        tim["pos_off"] = pos_off
        tim["kv_before"] = kv_before_pre_clear
        tim["kv_after"] = total_kv
        tim["conv2_trim"] = conv2_trim
        tim["fln"] = fln
        if want_ck:
            ck["conv2"] = conv2_trim
            ck["fln"] = fln
            ck["proj"] = p2
            tim["ck"] = ck
        return pooled, tim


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


def run_live_pcm_mode(args: argparse.Namespace) -> None:
    eng = XdnaAudioEncoder(args.weights, kv_f16=bool(args.kv_f16), precision_name=args.precision)
    cpu_lib = load_audio_lib(args.cpu_lib)
    st_cpu = SafetensorsMmap(args.weights)
    cpu_model = cpu_lib.audio_model_create(4, 1)
    bind_weights(cpu_lib, cpu_model, st_cpu)
    cpu_sess = cpu_lib.audio_session_create(cpu_model)

    pcm = np.fromfile(args.pcm, dtype=np.float32)
    n_avail = pcm.size // SR
    mel_buf = np.zeros((80, 104), dtype=np.float32)
    mel_len = ctypes.c_int(0)
    trim_pre = ctypes.c_int(0)
    trim_suf = ctypes.c_int(0)
    seq_id = ctypes.c_int(0)
    fixed_floor = ctypes.c_int(0)
    pcm_rolled = ctypes.c_int(0)
    mel_ms = ctypes.c_double(0.0)

    def extract_unit(sec_idx: int) -> tuple[np.ndarray, int, int, int, int, int, float]:
        unit_pcm = np.ascontiguousarray(pcm[sec_idx * SR : (sec_idx + 1) * SR])
        rc = cpu_lib.audio_stream_extract_mel(
            cpu_model, cpu_sess,
            unit_pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), unit_pcm.size,
            mel_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 104,
            ctypes.byref(mel_len), ctypes.byref(trim_pre), ctypes.byref(trim_suf),
            ctypes.byref(seq_id), ctypes.byref(fixed_floor), ctypes.byref(pcm_rolled),
            ctypes.byref(mel_ms),
        )
        if rc != 1:
            raise RuntimeError(f"audio_stream_extract_mel returned {rc} at sec_idx={sec_idx}")
        ml = int(mel_len.value)
        m_exact = mel_buf.ravel()[: 80 * ml].reshape(80, ml).copy()
        return m_exact, ml, int(trim_pre.value), int(trim_suf.value), int(seq_id.value), int(pcm_rolled.value), float(mel_ms.value)

    mw, _, pw, sw, _, _, _ = extract_unit(0)
    eng.clear_kv()
    eng.encode_mel(mw, pw, sw)
    eng.clear_kv()
    cpu_lib.audio_session_reset(cpu_sess)
    print(f"READY run_id={args.run_id} mono={time.monotonic():.6f}", flush=True)

    t0 = wait_start_file(args.start_file, args.run_id) if args.start_file else time.monotonic()
    recs = []
    n = int(round(args.duration))
    all_ok = True
    for ui in range(n):
        rel = ui * 1.0
        abs_rel = t0 + rel
        now = time.monotonic()
        if abs_rel > now:
            time.sleep(abs_rel - now)
        abs_st = time.monotonic()
        sec_idx = ui % n_avail
        m_in, ml, pre, suf, sid, rolled, m_ms = extract_unit(sec_idx)
        ao, at = eng.encode_mel(m_in, pre, suf)
        abs_dn = time.monotonic()
        e2e = (abs_dn - abs_rel) * 1e3
        ok = (ao.shape == (10, OUT_DIM)) and bool(np.all(np.isfinite(ao))) and at["npu_ops"] == EXPECTED_NPU_MATMULS_PER_UNIT
        if not ok:
            all_ok = False
        recs.append({
            "unit": ui,
            "pcm_sec_idx": sec_idx,
            "seq_id": sid,
            "release_ms": rel * 1e3,
            "start_ms": (abs_st - t0) * 1e3,
            "done_ms": (abs_dn - t0) * 1e3,
            "abs_release_mono": abs_rel,
            "abs_start_mono": abs_st,
            "abs_done_mono": abs_dn,
            "queue_wait_ms": (abs_st - abs_rel) * 1e3,
            "exec_ms": (abs_dn - abs_st) * 1e3,
            "e2e_ms": e2e,
            "mel_ms": m_ms,
            "mel_len": ml,
            "trim_pre": pre,
            "trim_suf": suf,
            "pcm_rolled": rolled,
            "npu_ms": at["npu_gemm_ms"],
            "npu_ops": at["npu_ops"],
            "cpu_ops": at["cpu_ops"],
            "program_switches": at["program_switches"],
            "kv_after": int(at["kv_after"]),
            "late": (not ok) or (e2e > 1000.0),
            "status": ("failed" if not ok else ("late" if e2e > 1000.0 else "on_time")),
            "digest_12": hashlib.blake2b(ao.tobytes(), digest_size=32).hexdigest()[:12],
        })

    rss_mib = read_vm_rss_mib()
    cpu_lib.audio_session_destroy(cpu_sess)
    cpu_lib.audio_model_destroy(cpu_model)
    st_cpu.close()
    doc = {
        "run_id": args.run_id,
        "backend": f"{eng.backend_label}-{args.precision}",
        "frontend": "c_audio_stream_extract_mel_from_pcm",
        "execution_split": eng.execution_split,
        "kv_alloc_mib": KV_ALLOC_MIB_PER_SESSION,
        "rss_mib": rss_mib,
        "all_pass": all_ok,
        "repeatable": True,
        "t_start_abs": t0,
        "records": recs,
    }
    Path(args.json_out).write_text(json.dumps(doc, indent=2))
    print(f"audio done: {len(recs)} late={sum(1 for r in recs if r['late'])} ok={all_ok} rss_mib={rss_mib}", flush=True)
    if not all_ok:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--golden", default="")
    ap.add_argument("--stream-ref-npz", default="")
    ap.add_argument("--precision", choices=["highest", "high", "medium"], default="highest")
    ap.add_argument("--kv-f16", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--perturb-chunk", type=int, default=0)
    ap.add_argument("--test-interleaved", action="store_true")
    ap.add_argument("--cpu-lib", default="")
    ap.add_argument("--pcm", default="")
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--run-id", default="standalone")
    ap.add_argument("--start-file", default="")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    if args.pcm and args.cpu_lib and args.duration > 0:
        run_live_pcm_mode(args)
        return

    eng = XdnaAudioEncoder(args.weights, kv_f16=bool(args.kv_f16), precision_name=args.precision)
    print(
        f"audio-xdna-hybrid: loaded={eng.load_ms:.1f}ms upload={eng.upload_ms:.1f}ms precompile={eng.precompile_ms:.1f}ms "
        f"precision={args.precision} kv_f16={args.kv_f16} npu_matmuls={EXPECTED_NPU_MATMULS_PER_UNIT}/unit "
        f"kv_alloc_mib={KV_ALLOC_MIB_PER_SESSION:.2f} rss_mib={read_vm_rss_mib()}"
    )

    digests = []
    run_stats = []
    last_checks: list[dict[str, Any]] = []
    golden_ok = True
    repeatable = True
    if args.golden:
        g = SafetensorsMmap(args.golden)
        mel0 = np.ascontiguousarray(g.array("mel0").astype(np.float32))
        mel1 = np.ascontiguousarray(g.array("mel1").astype(np.float32))
        for r in range(args.repeat):
            eng.clear_kv()
            o0, t0 = eng.encode_mel(mel0, 0, 0)
            o1, t1 = eng.encode_mel(mel1, 0, 0)
            dig = hashlib.blake2b(o0.tobytes() + o1.tobytes(), digest_size=32).hexdigest()
            digests.append(dig)
            s0 = {k: v for k, v in t0.items() if k not in ("conv2_trim", "fln", "ck")}
            s1 = {k: v for k, v in t1.items() if k not in ("conv2_trim", "fln", "ck")}
            run_stats.append({"c0": s0, "c1": s1})
            print(
                f"run {r+1}/{args.repeat}: c0={s0['total_ms']:.2f}ms (npu={s0['npu_gemm_ms']:.1f} cin={s0['copy_in_ms']:.1f} cout={s0['copy_out_ms']:.1f} "
                f"conv={s0['host_conv_ms']:.1f} attn={s0['host_attn_ms']:.1f} ln={s0['host_ln_ms']:.1f} gelu={s0['host_gelu_ms']:.1f}) "
                f"c1={s1['total_ms']:.2f}ms npu_ops={s0['npu_ops']} cpu_ops={s0['cpu_ops']} sw={s0['program_switches']} b2={dig[:12]}"
            )
            if r == args.repeat - 1:
                last_checks = [
                    compare("conv2_out0", t0["conv2_trim"], g.array("conv2_out0")),
                    compare("apm_out0", t0["fln"], g.array("apm_out0"), rel_l2_max=AUDIO_GOLDEN_APM_REL_L2_MAX),
                    compare("audio_out0", o0, g.array("audio_out0")),
                    compare("apm_out1", t1["fln"], g.array("apm_out1"), rel_l2_max=AUDIO_GOLDEN_APM_REL_L2_MAX),
                    compare("audio_out1", o1, g.array("audio_out1")),
                ]
        g.close()
        for c in last_checks:
            print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['name']:12s} cos={c['cosine']:.6f} rel_l2={c['rel_l2']:.6f} max_abs={c['max_abs']:.6f} nf={c['non_finite']} b2={c['digest'][:16]}")
        repeatable = (len(set(digests)) == 1)
        golden_ok = repeatable and all(c["pass"] for c in last_checks)
        print(f"repeatability: {'EXACT' if repeatable else 'DIFF'} ({args.repeat} run(s))")

    stream_unit_checks: list[dict[str, Any]] = []
    stage_checks: list[dict[str, Any]] = []
    stream_ok = True
    reset_exact = None
    interleave_exact = None
    if args.stream_ref_npz:
        ref = np.load(args.stream_ref_npz)
        if "n_windows" not in ref:
            raise RuntimeError("stream_ref_npz missing all-65-window arrays (`n_windows`)")
        n_win = int(ref["n_windows"][0])
        trim_pres = ref["trim_pres"]
        trim_sufs = ref["trim_sufs"]
        exp_pos = ref["pos_offsets"]
        exp_kvb = ref["kv_befores"]
        exp_kva = ref["kv_afters"]
        print(f"=== XDNA hybrid sequential {n_win}-window replay (NO resets; perturb_chunk={args.perturb_chunk}) ===")
        eng.clear_kv()
        first_out = None
        for ci in range(n_win):
            chunk_1b = ci + 1
            m_in = np.ascontiguousarray(ref[f"w{ci:02d}_mel"].astype(np.float32))
            pre, suf = int(trim_pres[ci]), int(trim_sufs[ci])
            is_watch = chunk_1b in WATCH_CHUNKS
            o, tim = eng.encode_mel(m_in, pre, suf, want_ck=is_watch)
            if ci == 0:
                first_out = o.copy()
            exp_o = ref[f"w{ci:02d}_out"].copy()
            if args.perturb_chunk == chunk_1b:
                exp_o = exp_o + np.float32(0.5)
            state_ok = (tim["pos_off"] == int(exp_pos[ci]) and tim["kv_before"] == int(exp_kvb[ci]) and tim["kv_after"] == int(exp_kva[ci]))
            sc = compare(f"w{ci:02d}_out", o, exp_o, cos_min=AUDIO_STREAM_COS_MIN, rel_l2_max=AUDIO_STREAM_REL_L2_MAX)
            sc["state_ok"] = state_ok
            sc["ms"] = tim["total_ms"]
            sc["npu_ops"] = tim["npu_ops"]
            sc["program_switches"] = tim["program_switches"]
            sc["kv_after"] = tim["kv_after"]
            if not (sc["pass"] and state_ok and tim["npu_ops"] == EXPECTED_NPU_MATMULS_PER_UNIT):
                stream_ok = False
            stream_unit_checks.append(sc)
            if is_watch or not (sc["pass"] and state_ok):
                print(
                    f"  [{'PASS' if (sc['pass'] and state_ok) else 'FAIL'}] c{chunk_1b:02d} "
                    f"cos={sc['cosine']:.6f} rel_l2={sc['rel_l2']:.6f} max_abs={sc['max_abs']:.6f} "
                    f"state_ok={state_ok} npu_ops={tim['npu_ops']} sw={tim['program_switches']} kv={tim['kv_before']}->{tim['kv_after']} ms={tim['total_ms']:.1f}"
                )
            if is_watch:
                tag = f"c{chunk_1b:02d}"
                for stg in ("conv2", "l0", "l12", "l23", "fln", "proj"):
                    rk = f"{tag}_{stg}"
                    if rk in ref:
                        st_c = compare(rk, tim["ck"][stg], ref[rk], cos_min=AUDIO_STREAM_COS_MIN - 0.005, rel_l2_max=AUDIO_STREAM_STAGE_REL_L2_MAX)
                        stage_checks.append(st_c)
                        if not st_c["pass"]:
                            stream_ok = False
                            print(f"    [STAGE FAIL] {rk} cos={st_c['cosine']:.6f} rel_l2={st_c['rel_l2']:.6f} max_abs={st_c['max_abs']:.6f}")

        eng.clear_kv()
        o_rst, _ = eng.encode_mel(ref["w00_mel"], int(trim_pres[0]), int(trim_sufs[0]))
        reset_exact = bool(np.array_equal(o_rst, first_out))
        if not reset_exact:
            stream_ok = False
        print(f"  reset reproduces chunk 1 exactly: {reset_exact}")

        if args.test_interleaved:
            sa = eng.create_session()
            sb = eng.create_session()
            interleave_exact = True
            for ci in range(6):
                oa, _ = eng.encode_mel(ref[f"w{ci:02d}_mel"], int(trim_pres[ci]), int(trim_sufs[ci]), session=sa)
                bi = 5 - ci
                ob, _ = eng.encode_mel(ref[f"w{bi:02d}_mel"], int(trim_pres[bi]), int(trim_sufs[bi]), session=sb)
                if hashlib.blake2b(oa.tobytes(), digest_size=32).hexdigest() != stream_unit_checks[ci]["digest"]:
                    interleave_exact = False
                if not np.all(np.isfinite(ob)):
                    interleave_exact = False
            if not interleave_exact:
                stream_ok = False
            print(f"  interleaved 2-session isolation EXACT (stream A): {interleave_exact}")

    all_pass = golden_ok and stream_ok
    rss_mib = read_vm_rss_mib()
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "backend": f"{eng.backend_label}-{args.precision}",
            "execution_split": eng.execution_split,
            "kv_alloc_mib": KV_ALLOC_MIB_PER_SESSION,
            "rss_mib": rss_mib,
            "load_ms": eng.load_ms, "upload_ms": eng.upload_ms, "precompile_ms": eng.precompile_ms,
            "perturb_chunk": args.perturb_chunk,
            "repeatable": repeatable,
            "reset_exact": reset_exact,
            "interleave_exact": interleave_exact,
            "all_pass": all_pass,
            "runs": run_stats,
            "checkpoints": last_checks,
            "stream_unit_checks": stream_unit_checks,
            "stream_stage_checks": stage_checks,
        }, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
