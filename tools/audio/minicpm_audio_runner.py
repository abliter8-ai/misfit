#!/usr/bin/env python3
"""Standalone streaming MiniCPM-o 5.5 audio runner, verifier, and 65-window fixture generator.

Loads `audio_hf_bf16.safetensors` (or any BF16 pack with `apm.*` + `audio_projection_layer.*`),
keeps weights BF16 resident via mmap/ndarray, and drives `libminicpm_audio_cpu.so`.
Also validates packet-split buffering equivalence (empty, short, 50x320, 2x8000, 1x16000)
and exports ALL 65 streaming windows (mel, output, trim counts, sequence IDs, KV metadata)
plus intermediate checkpoints at chunks 1, 2, 4, 5, 29-31, 60-61, 64-65.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import mmap
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from ml_dtypes import bfloat16

SR = 16000
N_LAYERS = 24
D_MODEL = 1024
OUT_DIM = 2048
WATCH_CHUNKS = {1, 2, 4, 5, 29, 30, 31, 60, 61, 64, 65}
AUDIO_COS_MIN = 0.9995
AUDIO_REL_L2_MAX = 0.025
AUDIO_GOLDEN_APM_REL_L2_MAX = 0.035  # frozen from CPU-BF16 vs OpenBMB golden (0.0272 / 0.0251)
AUDIO_STREAM_COS_MIN = 0.9990        # frozen from c30 Layer-12 281.4 outlier (HIP 0.99967, XDNA 0.99901)
AUDIO_STREAM_REL_L2_MAX = 0.055      # HIP 0.03063, XDNA 0.04789; perturb30 gives 0.996
AUDIO_STREAM_STAGE_REL_L2_MAX = 0.10
AUDIO_NEAR_ZERO_NORM = 1e-4
AUDIO_NEAR_ZERO_MAX_ABS = 1e-2


class SafetensorsMmap:
    def __init__(self, path: str):
        self.path = path
        self.f = open(path, "rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        (hl,) = struct.unpack_from("<Q", self.mm, 0)
        self.hdr = json.loads(self.mm[8 : 8 + hl].decode("utf-8"))
        self.base = 8 + hl

    def meta(self) -> dict[str, Any]:
        return self.hdr.get("__metadata__", {})

    def ptr_u16(self, name: str) -> ctypes.POINTER(ctypes.c_uint16):
        info = self.hdr[name]
        if info["dtype"] != "BF16":
            raise ValueError(f"{name}: expected BF16, got {info['dtype']}")
        s0 = self.base + info["data_offsets"][0]
        arr = np.frombuffer(self.mm, dtype=np.uint16, count=(info["data_offsets"][1] - info["data_offsets"][0]) // 2, offset=s0)
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))

    def array(self, name: str) -> np.ndarray:
        info = self.hdr[name]
        s0, s1 = info["data_offsets"]
        dt = {"BF16": bfloat16, "F32": np.float32, "F16": np.float16, "I32": np.int32}[info["dtype"]]
        isz = np.dtype(dt).itemsize
        return np.frombuffer(self.mm, dtype=dt, count=(s1 - s0) // isz, offset=self.base + s0).reshape(tuple(info["shape"]))

    def close(self) -> None:
        self.mm.close()
        self.f.close()


def load_audio_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int)
    f64p = ctypes.POINTER(ctypes.c_double)
    vp = ctypes.c_void_p

    lib.audio_model_create.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.audio_model_create.restype = vp
    lib.audio_model_destroy.argtypes = [vp]
    lib.audio_model_set_threads.argtypes = [vp, ctypes.c_int]
    lib.audio_model_set_global_weights.argtypes = [vp] + [u16p] * 11
    lib.audio_model_set_layer_weights.argtypes = [vp, ctypes.c_int] + [u16p] * 15

    lib.audio_session_create.argtypes = [vp]
    lib.audio_session_create.restype = vp
    lib.audio_session_reset.argtypes = [vp]
    lib.audio_session_clear_kv.argtypes = [vp]
    lib.audio_session_destroy.argtypes = [vp]
    lib.audio_session_get_trace.argtypes = [vp, i32p]

    lib.audio_encode_mel.argtypes = [vp, vp, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, f32p] + [f32p] * 6 + [f64p]
    lib.audio_encode_mel.restype = ctypes.c_int

    lib.audio_stream_extract_mel.argtypes = [
        vp, vp, f32p, ctypes.c_size_t, f32p, ctypes.c_int,
        i32p, i32p, i32p, i32p, i32p, i32p, f64p,
    ]
    lib.audio_stream_extract_mel.restype = ctypes.c_int

    lib.audio_stream_encode.argtypes = [
        vp, vp, f32p, ctypes.c_size_t, f32p,
        f32p, i32p, f32p, f32p, f32p, f32p, f32p, f32p, f64p,
    ]
    lib.audio_stream_encode.restype = ctypes.c_int
    return lib


def read_vm_rss_mib() -> float | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return None


def bind_weights(lib, model, st: SafetensorsMmap) -> None:
    p = st.ptr_u16
    lib.audio_model_set_global_weights(
        model,
        p("apm.conv1.weight"), p("apm.conv1.bias"),
        p("apm.conv2.weight"), p("apm.conv2.bias"),
        p("apm.embed_positions.weight"),
        p("apm.layer_norm.weight"), p("apm.layer_norm.bias"),
        p("audio_projection_layer.linear1.weight"), p("audio_projection_layer.linear1.bias"),
        p("audio_projection_layer.linear2.weight"), p("audio_projection_layer.linear2.bias"),
    )
    for l in range(N_LAYERS):
        px = f"apm.layers.{l}"
        lib.audio_model_set_layer_weights(
            model, l,
            p(f"{px}.self_attn_layer_norm.weight"), p(f"{px}.self_attn_layer_norm.bias"),
            p(f"{px}.self_attn.q_proj.weight"), p(f"{px}.self_attn.q_proj.bias"),
            p(f"{px}.self_attn.k_proj.weight"),
            p(f"{px}.self_attn.v_proj.weight"), p(f"{px}.self_attn.v_proj.bias"),
            p(f"{px}.self_attn.out_proj.weight"), p(f"{px}.self_attn.out_proj.bias"),
            p(f"{px}.final_layer_norm.weight"), p(f"{px}.final_layer_norm.bias"),
            p(f"{px}.fc1.weight"), p(f"{px}.fc1.bias"),
            p(f"{px}.fc2.weight"), p(f"{px}.fc2.bias"),
        )


def compare(name: str, cand: np.ndarray, ref: np.ndarray, cos_min: float = AUDIO_COS_MIN, rel_l2_max: float = AUDIO_REL_L2_MAX) -> dict[str, Any]:
    cf = np.asarray(cand, dtype=np.float32).ravel()
    rf = np.asarray(ref, dtype=np.float32).ravel()
    shape_ok = (tuple(cand.shape) == tuple(ref.shape))
    nf = int(np.sum(~np.isfinite(cf)) + np.sum(~np.isfinite(rf)))
    c64 = cf.astype(np.float64)
    r64 = rf.astype(np.float64)
    nc = float(np.linalg.norm(c64))
    nr = float(np.linalg.norm(r64))
    cos = float(np.dot(c64, r64) / (nc * nr)) if nc > 0 and nr > 0 else (1.0 if nc == nr == 0 else 0.0)
    rel_l2 = float(np.linalg.norm(c64 - r64) / nr) if nr > 0 else float(np.linalg.norm(c64 - r64))
    max_abs = float(np.max(np.abs(c64 - r64))) if cf.size == rf.size and cf.size > 0 else float("inf")
    dig = hashlib.blake2b(cf.tobytes(), digest_size=32).hexdigest()
    if nr < AUDIO_NEAR_ZERO_NORM:
        passed = shape_ok and nf == 0 and max_abs < AUDIO_NEAR_ZERO_MAX_ABS
    else:
        passed = shape_ok and nf == 0 and cos >= cos_min and rel_l2 < rel_l2_max
    return {
        "name": name,
        "shape": list(cand.shape),
        "ref_shape": list(ref.shape),
        "shape_ok": shape_ok,
        "cosine": cos,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "non_finite": nf,
        "pass": bool(passed),
        "digest": dig,
    }


def _f32p(a: np.ndarray | None):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if a is not None else None


def verify_golden(lib, model, golden_path: str) -> dict[str, Any]:
    g = SafetensorsMmap(golden_path)
    sess = lib.audio_session_create(model)
    results = []
    for idx in (0, 1):
        mel = np.ascontiguousarray(g.array(f"mel{idx}").astype(np.float32))
        out_p = np.zeros((10, OUT_DIM), dtype=np.float32)
        ck_conv = np.zeros((50, D_MODEL), dtype=np.float32)
        ck_fln = np.zeros((50, D_MODEL), dtype=np.float32)
        ms = (ctypes.c_double * 6)()
        t0 = time.monotonic()
        n_out = lib.audio_encode_mel(
            model, sess, _f32p(mel), mel.shape[1], 0, 0,
            _f32p(out_p), _f32p(ck_conv), None, None, None, _f32p(ck_fln), None, ms,
        )
        wall = (time.monotonic() - t0) * 1e3
        assert n_out == 10, f"expected 10 pooled rows, got {n_out}"
        if idx == 0:
            results.append(compare("conv2_out0", ck_conv, g.array("conv2_out0")))
        results.append(compare(f"apm_out{idx}", ck_fln, g.array(f"apm_out{idx}"), rel_l2_max=AUDIO_GOLDEN_APM_REL_L2_MAX))
        results.append(compare(f"audio_out{idx}", out_p, g.array(f"audio_out{idx}")))
        print(f"  golden chunk {idx}: wall={wall:.2f}ms [conv={ms[0]:.1f} qkvo={ms[1]:.1f} attn={ms[2]:.1f} ffn={ms[3]:.1f} ln={ms[4]:.1f} proj={ms[5]:.1f}]")
    lib.audio_session_destroy(sess)
    g.close()
    for r in results:
        print(f"  [{'PASS' if r['pass'] else 'FAIL'}] {r['name']:12s} shape={r['shape']} cos={r['cosine']:.6f} rel_l2={r['rel_l2']:.6f} max_abs={r['max_abs']:.6f} nf={r['non_finite']} b2={r['digest'][:16]}")
    return {"all_pass": all(r["pass"] for r in results), "checks": results}


def test_packet_splits(lib, model, pcm_first_sec: np.ndarray) -> dict[str, Any]:
    """Verify buffering equivalence: empty, short, 50x320, 2x8000, and 1x16000."""
    first = np.ascontiguousarray(pcm_first_sec[:SR], dtype=np.float32)
    ms = (ctypes.c_double * 7)()

    # 1. Empty initial call must return 0 and leave sentinel + state untouched.
    s0 = lib.audio_session_create(model)
    tr_before = (ctypes.c_int * 14)()
    tr_after = (ctypes.c_int * 14)()
    lib.audio_session_get_trace(s0, tr_before)
    sent = np.full((10, OUT_DIM), -999.0, dtype=np.float32)
    rc_empty = lib.audio_stream_encode(model, s0, None, 0, _f32p(sent), None, None, None, None, None, None, None, None, ms)
    lib.audio_session_get_trace(s0, tr_after)
    empty_ok = (rc_empty == 0) and bool(np.all(sent == -999.0)) and (list(tr_before) == list(tr_after))
    lib.audio_session_destroy(s0)

    # 2. Short initial call (320 samples) must return 0 and leave sentinel + buffer/kv untouched.
    s1 = lib.audio_session_create(model)
    sent1 = np.full((10, OUT_DIM), -999.0, dtype=np.float32)
    pkt_s = np.ascontiguousarray(first[:320])
    rc_short = lib.audio_stream_encode(model, s1, _f32p(pkt_s), pkt_s.size, _f32p(sent1), None, None, None, None, None, None, None, None, ms)
    lib.audio_session_get_trace(s1, tr_after)
    short_ok = (rc_short == 0) and bool(np.all(sent1 == -999.0)) and tr_after[0] == 0 and tr_after[1] == 320 and tr_after[2] == 0 and tr_after[10] == 0
    lib.audio_session_destroy(s1)

    # 3. Packet-split equivalence: 50x320 vs 2x8000 vs 1x16000
    split_results: dict[str, Any] = {}
    ref_out = None
    ref_tr = None
    all_eq = True
    for name, pkt_sz in [("1x16000", 16000), ("2x8000", 8000), ("50x320", 320)]:
        sx = lib.audio_session_create(model)
        emitted = 0
        early_sentinel_ok = True
        final_out = np.full((10, OUT_DIM), -999.0, dtype=np.float32)
        for off in range(0, SR, pkt_sz):
            pkt = np.ascontiguousarray(first[off : off + pkt_sz])
            rc = lib.audio_stream_encode(model, sx, _f32p(pkt), pkt.size, _f32p(final_out), None, None, None, None, None, None, None, None, ms)
            if off + pkt_sz < SR:
                if rc != 0 or not bool(np.all(final_out == -999.0)):
                    early_sentinel_ok = False
            else:
                emitted = rc
        tr = (ctypes.c_int * 14)()
        lib.audio_session_get_trace(sx, tr)
        tr_list = list(tr)
        lib.audio_session_destroy(sx)
        if ref_out is None:
            ref_out = final_out.copy()
            ref_tr = tr_list
        exact_out = bool(np.array_equal(final_out, ref_out))
        exact_tr = (tr_list == ref_tr)
        pending_ok = (tr_list[1] == 80)
        ok = (emitted == 10) and early_sentinel_ok and exact_out and exact_tr and pending_ok
        if not ok:
            all_eq = False
        split_results[name] = {
            "emitted": emitted, "pending_after": tr_list[1], "buffer_len": tr_list[2],
            "early_sentinel_ok": early_sentinel_ok, "exact_output": exact_out,
            "exact_state": exact_tr, "ok": ok,
            "digest_16": hashlib.blake2b(final_out.tobytes(), digest_size=32).hexdigest()[:16],
        }
        print(f"  [PKT {name:7s}] ok={ok} emitted={emitted} pending={tr_list[1]} buf={tr_list[2]} exact_out={exact_out} exact_state={exact_tr} early_sent={early_sentinel_ok}")

    overall = empty_ok and short_ok and all_eq
    print(f"  packet-split check: empty_ok={empty_ok} short_ok={short_ok} all_splits_identical={all_eq} PASS={overall}")
    return {"pass": overall, "empty_ok": empty_ok, "short_ok": short_ok, "splits": split_results}


def run_stream_suite(lib, model, pcm_a_path: str, pcm_b_path: str, dump_npz: str = "", test_splits: bool = True) -> dict[str, Any]:
    pcm_a = np.fromfile(pcm_a_path, dtype=np.float32)
    pcm_b = np.fromfile(pcm_b_path, dtype=np.float32)
    n_full_a = pcm_a.size // SR
    partial_a = pcm_a[n_full_a * SR :]

    pkt_res = test_packet_splits(lib, model, pcm_a) if test_splits else {"pass": True}

    sess_a = lib.audio_session_create(model)
    trace_rows = []
    outs_a: list[np.ndarray] = []
    ck_dump: dict[str, np.ndarray] = {}
    mel_lens = np.zeros((n_full_a,), dtype=np.int32)
    trim_pres = np.zeros((n_full_a,), dtype=np.int32)
    trim_sufs = np.zeros((n_full_a,), dtype=np.int32)
    seq_ids = np.zeros((n_full_a,), dtype=np.int32)
    fixed_floors = np.zeros((n_full_a,), dtype=np.int32)
    pcm_rolled_arr = np.zeros((n_full_a,), dtype=np.int32)
    kv_cleared_arr = np.zeros((n_full_a,), dtype=np.int32)
    pos_offsets = np.zeros((n_full_a,), dtype=np.int32)
    kv_befores = np.zeros((n_full_a,), dtype=np.int32)
    kv_afters = np.zeros((n_full_a,), dtype=np.int32)

    tr = (ctypes.c_int * 14)()
    ms = (ctypes.c_double * 7)()
    mel_len_out = ctypes.c_int(0)

    for ci in range(n_full_a):
        chunk_1b = ci + 1
        unit = np.ascontiguousarray(pcm_a[ci * SR : (ci + 1) * SR])
        out_p = np.full((10, OUT_DIM), np.nan, dtype=np.float32)
        ck_m = np.zeros((80, 104), dtype=np.float32)
        is_watch = chunk_1b in WATCH_CHUNKS
        ck_c = np.zeros((50, D_MODEL), dtype=np.float32) if is_watch else None
        ck_l0 = np.zeros((50, D_MODEL), dtype=np.float32) if is_watch else None
        ck_l12 = np.zeros((50, D_MODEL), dtype=np.float32) if is_watch else None
        ck_l23 = np.zeros((50, D_MODEL), dtype=np.float32) if is_watch else None
        ck_fl = np.zeros((50, D_MODEL), dtype=np.float32) if is_watch else None
        ck_pr = np.zeros((50, OUT_DIM), dtype=np.float32) if is_watch else None

        t0 = time.monotonic()
        n_out = lib.audio_stream_encode(
            model, sess_a, _f32p(unit), unit.size, _f32p(out_p),
            _f32p(ck_m), ctypes.byref(mel_len_out),
            _f32p(ck_c), _f32p(ck_l0), _f32p(ck_l12), _f32p(ck_l23),
            _f32p(ck_fl), _f32p(ck_pr), ms,
        )
        wall = (time.monotonic() - t0) * 1e3
        lib.audio_session_get_trace(sess_a, tr)
        assert n_out == 10 and np.all(np.isfinite(out_p)), f"chunk {chunk_1b}: invalid n_out={n_out}"
        dig = hashlib.blake2b(out_p.tobytes(), digest_size=32).hexdigest()
        outs_a.append(out_p.copy())
        ml = int(mel_len_out.value)
        mel_exact = ck_m.ravel()[: 80 * ml].reshape(80, ml).copy()
        # Save EVERY window (0..64) in compact form!
        ck_dump[f"w{ci:02d}_mel"] = mel_exact
        ck_dump[f"w{ci:02d}_out"] = out_p.copy()
        mel_lens[ci] = ml
        trim_pres[ci] = tr[6]
        trim_sufs[ci] = tr[7]
        seq_ids[ci] = ci
        fixed_floors[ci] = tr[11]
        pcm_rolled_arr[ci] = tr[12]
        kv_cleared_arr[ci] = tr[13]
        pos_offsets[ci] = tr[8]
        kv_befores[ci] = tr[9]
        kv_afters[ci] = tr[10]

        row = {
            "chunk_1b": chunk_1b,
            "n_out": n_out,
            "wall_ms": wall,
            "mel_ms": ms[0], "conv_ms": ms[1], "qkvo_ms": ms[2], "attn_ms": ms[3],
            "ffn_ms": ms[4], "ln_ms": ms[5], "proj_ms": ms[6],
            "pending_after": tr[1], "buffer_len": tr[2], "base_T": tr[3],
            "mel_len": tr[4], "n_conv": tr[5], "trim_pre": tr[6], "trim_suf": tr[7],
            "pos_offset": tr[8], "kv_before": tr[9], "kv_after": tr[10],
            "fixed_floor": tr[11], "pcm_rolled": tr[12], "kv_cleared": tr[13],
            "digest_16": dig[:16],
        }
        trace_rows.append(row)
        if is_watch:
            print(
                f"  c{chunk_1b:02d}: wall={wall:5.1f}ms pend={tr[1]} buf={tr[2]} baseT={tr[3]} "
                f"mel={tr[4]} conv={tr[5]} trim=({tr[6]},{tr[7]}) pos={tr[8]} kv={tr[9]}->{tr[10]} "
                f"ff={tr[11]} roll={tr[12]} kvc={tr[13]} b2={dig[:12]}"
            )
            ck_dump[f"c{chunk_1b:02d}_mel"] = mel_exact
            ck_dump[f"c{chunk_1b:02d}_conv2"] = ck_c.copy()
            ck_dump[f"c{chunk_1b:02d}_l0"] = ck_l0.copy()
            ck_dump[f"c{chunk_1b:02d}_l12"] = ck_l12.copy()
            ck_dump[f"c{chunk_1b:02d}_l23"] = ck_l23.copy()
            ck_dump[f"c{chunk_1b:02d}_fln"] = ck_fl.copy()
            ck_dump[f"c{chunk_1b:02d}_proj"] = ck_pr.copy()
            ck_dump[f"c{chunk_1b:02d}_out"] = out_p.copy()

    ck_dump["n_windows"] = np.array([n_full_a], dtype=np.int32)
    ck_dump["mel_lens"] = mel_lens
    ck_dump["trim_pres"] = trim_pres
    ck_dump["trim_sufs"] = trim_sufs
    ck_dump["seq_ids"] = seq_ids
    ck_dump["fixed_floors"] = fixed_floors
    ck_dump["pcm_rolled"] = pcm_rolled_arr
    ck_dump["kv_cleared"] = kv_cleared_arr
    ck_dump["pos_offsets"] = pos_offsets
    ck_dump["kv_befores"] = kv_befores
    ck_dump["kv_afters"] = kv_afters

    # Partial trailing unit: MUST return 0 and NOT touch sentinel buffer!
    sentinel = np.full((10, OUT_DIM), -999.0, dtype=np.float32)
    n_part = lib.audio_stream_encode(
        model, sess_a, _f32p(np.ascontiguousarray(partial_a)), partial_a.size,
        _f32p(sentinel), None, None, None, None, None, None, None, None, ms,
    )
    partial_ok = (n_part == 0) and bool(np.all(sentinel == -999.0))
    print(f"  partial ({partial_a.size} samples): n_out={n_part} sentinel_intact={partial_ok}")

    # Reset/restart MUST reproduce chunk 1 bit-identically!
    lib.audio_session_reset(sess_a)
    out_reset = np.zeros((10, OUT_DIM), dtype=np.float32)
    lib.audio_stream_encode(model, sess_a, _f32p(np.ascontiguousarray(pcm_a[:SR])), SR, _f32p(out_reset), None, None, None, None, None, None, None, None, ms)
    reset_exact = bool(np.array_equal(out_reset, outs_a[0]))
    print(f"  reset reproduces chunk 1 exactly: {reset_exact}")

    # Interleaved dual-session isolation test (A vs B over 6 chunks)
    sess_b_alone = lib.audio_session_create(model)
    outs_b_alone = []
    for ci in range(6):
        ob = np.zeros((10, OUT_DIM), dtype=np.float32)
        lib.audio_stream_encode(model, sess_b_alone, _f32p(np.ascontiguousarray(pcm_b[ci*SR:(ci+1)*SR])), SR, _f32p(ob), None, None, None, None, None, None, None, None, ms)
        outs_b_alone.append(ob)
    lib.audio_session_destroy(sess_b_alone)

    sa = lib.audio_session_create(model)
    sb = lib.audio_session_create(model)
    interleave_exact = True
    for ci in range(6):
        oa = np.zeros((10, OUT_DIM), dtype=np.float32)
        ob = np.zeros((10, OUT_DIM), dtype=np.float32)
        lib.audio_stream_encode(model, sa, _f32p(np.ascontiguousarray(pcm_a[ci*SR:(ci+1)*SR])), SR, _f32p(oa), None, None, None, None, None, None, None, None, ms)
        lib.audio_stream_encode(model, sb, _f32p(np.ascontiguousarray(pcm_b[ci*SR:(ci+1)*SR])), SR, _f32p(ob), None, None, None, None, None, None, None, None, ms)
        if not (np.array_equal(oa, outs_a[ci]) and np.array_equal(ob, outs_b_alone[ci])):
            interleave_exact = False
    lib.audio_session_destroy(sa)
    lib.audio_session_destroy(sb)
    lib.audio_session_destroy(sess_a)
    print(f"  interleaved 2-session isolation EXACT: {interleave_exact}")

    # 5x repeat determinism from identical initial state on chunk 1
    rep_digs = []
    for _ in range(5):
        sr_s = lib.audio_session_create(model)
        or_o = np.zeros((10, OUT_DIM), dtype=np.float32)
        lib.audio_stream_encode(model, sr_s, _f32p(np.ascontiguousarray(pcm_a[:SR])), SR, _f32p(or_o), None, None, None, None, None, None, None, None, ms)
        rep_digs.append(hashlib.blake2b(or_o.tobytes(), digest_size=32).hexdigest())
        lib.audio_session_destroy(sr_s)
    rep_exact = len(set(rep_digs)) == 1
    print(f"  5x repeat determinism EXACT: {rep_exact}")

    if dump_npz:
        np.savez(dump_npz, **ck_dump)
        print(f"  saved ALL {n_full_a} streaming windows + watch checkpoints -> {dump_npz} ({len(ck_dump)} arrays)")

    walls = sorted(r["wall_ms"] for r in trace_rows)
    return {
        "n_chunks": len(trace_rows),
        "wall_p50_ms": walls[len(walls) // 2],
        "wall_p95_ms": walls[min(len(walls) - 1, int(len(walls) * 0.95))],
        "wall_max_ms": walls[-1],
        "wall_mean_ms": sum(walls) / len(walls),
        "packet_splits": pkt_res,
        "partial_ok": partial_ok,
        "reset_exact": reset_exact,
        "interleave_exact": interleave_exact,
        "repeat_5x_exact": rep_exact,
        "all_pass": bool(pkt_res["pass"] and partial_ok and reset_exact and interleave_exact and rep_exact),
        "pcm_rollovers": [r["chunk_1b"] for r in trace_rows if r["pcm_rolled"]],
        "kv_clears": [r["chunk_1b"] for r in trace_rows if r["kv_cleared"]],
        "trace": trace_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--golden", default="")
    ap.add_argument("--pcm-a", default="")
    ap.add_argument("--pcm-b", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--kv-f16", type=int, default=1)
    ap.add_argument("--dump-npz", default="")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    t0 = time.monotonic()
    st = SafetensorsMmap(args.weights)
    lib = load_audio_lib(args.lib)
    model = lib.audio_model_create(args.threads, args.kv_f16)
    bind_weights(lib, model, st)
    load_ms = (time.monotonic() - t0) * 1e3
    print(f"audio-cpu: loaded {args.weights} in {load_ms:.1f}ms threads={args.threads} kv_f16={args.kv_f16}")

    out: dict[str, Any] = {"load_ms": load_ms, "threads": args.threads, "kv_f16": args.kv_f16, "rss_mib": read_vm_rss_mib()}
    ok = True
    if args.golden:
        print("=== GOLDEN CHECK (frozen mel0/mel1, trim=0,0) ===")
        out["golden"] = verify_golden(lib, model, args.golden)
        ok = ok and out["golden"]["all_pass"]
    if args.pcm_a and args.pcm_b:
        print("=== 65.5s STREAMING SUITE + PACKET SPLITS ===")
        out["stream"] = run_stream_suite(lib, model, args.pcm_a, args.pcm_b, args.dump_npz, test_splits=True)
        ok = ok and out["stream"]["all_pass"]
        s = out["stream"]
        print(f"  summary: mean={s['wall_mean_ms']:.2f}ms p50={s['wall_p50_ms']:.2f}ms p95={s['wall_p95_ms']:.2f}ms max={s['wall_max_ms']:.2f}ms rollovers={s['pcm_rollovers']} kv_clears={s['kv_clears']}")

    out["all_pass"] = ok
    lib.audio_model_destroy(model)
    st.close()
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2))
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
