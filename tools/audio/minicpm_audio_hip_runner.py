#!/usr/bin/env python3
"""Standalone HIP gfx1150 streaming audio runner and 65-window verifier (`libminicpm_audio_hip.so`).

Validates input mel shape and output buffer capacities against native limits in
`minicpm_audio_hip.hip` (`mel_len <= 128`, `0 < n_tok <= 64`, `1 <= n_out <= 16`).
Replays ALL 65 streaming windows sequentially without resetting between checkpoints, checks
intermediate tensors at chunks {1, 2, 4, 5, 29, 30, 31, 60, 61, 64, 65}, supports
`--perturb-chunk N` planted-fault verification, reset parity, 2 interleaved sessions, and 5x repeat.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minicpm_audio_runner import (
    D_MODEL, N_LAYERS, OUT_DIM, WATCH_CHUNKS,
    AUDIO_GOLDEN_APM_REL_L2_MAX, AUDIO_STREAM_COS_MIN, AUDIO_STREAM_REL_L2_MAX, AUDIO_STREAM_STAGE_REL_L2_MAX,
    SafetensorsMmap, compare, read_vm_rss_mib,
)

HIP_MAX_MEL_LEN = 128
HIP_MAX_TOKENS = 64
HIP_MAX_POOLED_ROWS = 16
AUD_POOL_STEP = 5


def load_hip_lib(so_path: str):
    lib = ctypes.CDLL(so_path)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    u16pp = ctypes.POINTER(u16p)
    szp = ctypes.POINTER(ctypes.c_size_t)
    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int)
    vp = ctypes.c_void_p
    lib.hip_audio_create.argtypes = [u16pp, szp, u16pp, szp, ctypes.c_int]
    lib.hip_audio_create.restype = vp
    lib.hip_audio_clear_kv.argtypes = [vp]
    lib.hip_audio_destroy.argtypes = [vp]
    lib.hip_audio_encode_mel.argtypes = [
        vp, f32p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        f32p, f32p, f32p, f32p, f32p, f32p, f32p, i32p,
    ]
    lib.hip_audio_encode_mel.restype = ctypes.c_int
    return lib


def validate_hip_encode_bounds(mel_f32: np.ndarray, trim_pre: int, trim_suf: int) -> tuple[int, int, int]:
    """Validate shapes and trim values against `minicpm_audio_hip.hip` device buffer capacities."""
    arr = np.asarray(mel_f32)
    if arr.ndim != 2 or arr.shape[0] != 80:
        raise ValueError(f"mel must have shape [80, mel_len], got {arr.shape}")
    mel_len = int(arr.shape[1])
    if mel_len <= 0 or mel_len > HIP_MAX_MEL_LEN:
        raise ValueError(f"mel_len={mel_len} out of native capacity [1, {HIP_MAX_MEL_LEN}]")
    if trim_pre < 0 or trim_suf < 0:
        raise ValueError(f"negative trim values: pre={trim_pre} suf={trim_suf}")
    n_conv = (mel_len - 1) // 2 + 1
    n_tok = n_conv - trim_pre - trim_suf
    if n_tok <= 0 or n_tok > HIP_MAX_TOKENS:
        raise ValueError(f"n_tok={n_tok} out of native capacity [1, {HIP_MAX_TOKENS}] (mel_len={mel_len}, n_conv={n_conv})")
    if n_tok < AUD_POOL_STEP:
        raise ValueError(f"n_tok={n_tok} smaller than pool step {AUD_POOL_STEP}")
    n_out = (n_tok - AUD_POOL_STEP) // AUD_POOL_STEP + 1
    if n_out <= 0 or n_out > HIP_MAX_POOLED_ROWS:
        raise ValueError(f"n_out={n_out} out of native capacity [1, {HIP_MAX_POOLED_ROWS}]")
    return mel_len, n_tok, n_out


class HipAudioEngine:
    def __init__(self, hip_so: str, weights_path: str, kv_f16: bool = True):
        self.lib = load_hip_lib(hip_so)
        self.st = SafetensorsMmap(weights_path)
        self.kv_f16 = kv_f16
        g_names = [
            "apm.conv1.weight", "apm.conv1.bias",
            "apm.conv2.weight", "apm.conv2.bias",
            "apm.embed_positions.weight",
            "apm.layer_norm.weight", "apm.layer_norm.bias",
            "audio_projection_layer.linear1.weight", "audio_projection_layer.linear1.bias",
            "audio_projection_layer.linear2.weight", "audio_projection_layer.linear2.bias",
        ]
        g_ptrs = (ctypes.POINTER(ctypes.c_uint16) * 11)()
        g_lens = (ctypes.c_size_t * 11)()
        for i, nm in enumerate(g_names):
            info = self.st.hdr[nm]
            g_ptrs[i] = self.st.ptr_u16(nm)
            g_lens[i] = (info["data_offsets"][1] - info["data_offsets"][0]) // 2

        l_ptrs = (ctypes.POINTER(ctypes.c_uint16) * (N_LAYERS * 15))()
        l_lens = (ctypes.c_size_t * (N_LAYERS * 15))()
        suf = [
            "self_attn_layer_norm.weight", "self_attn_layer_norm.bias",
            "self_attn.q_proj.weight", "self_attn.q_proj.bias",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight", "self_attn.v_proj.bias",
            "self_attn.out_proj.weight", "self_attn.out_proj.bias",
            "final_layer_norm.weight", "final_layer_norm.bias",
            "fc1.weight", "fc1.bias",
            "fc2.weight", "fc2.bias",
        ]
        for l in range(N_LAYERS):
            for j, sf in enumerate(suf):
                nm = f"apm.layers.{l}.{sf}"
                info = self.st.hdr[nm]
                l_ptrs[l * 15 + j] = self.st.ptr_u16(nm)
                l_lens[l * 15 + j] = (info["data_offsets"][1] - info["data_offsets"][0]) // 2

        t0 = time.monotonic()
        self.ctx = self.lib.hip_audio_create(g_ptrs, g_lens, l_ptrs, l_lens, int(kv_f16))
        if not self.ctx:
            raise RuntimeError("hip_audio_create failed")
        self.load_ms = (time.monotonic() - t0) * 1e3
        elem_sz = 2 if kv_f16 else 4
        self.kv_alloc_mib = (N_LAYERS * 2 * 1500 * D_MODEL * elem_sz) / (1024 * 1024)

    def clear_kv(self) -> None:
        self.lib.hip_audio_clear_kv(self.ctx)

    def encode_mel(self, mel_f32: np.ndarray, trim_pre: int = 0, trim_suf: int = 0, want_ck: bool = False):
        mel_len, n_tok, n_out_exp = validate_hip_encode_bounds(mel_f32, trim_pre, trim_suf)
        mel_c = np.ascontiguousarray(mel_f32, dtype=np.float32)
        out_p = np.zeros((n_out_exp, OUT_DIM), dtype=np.float32)
        ck: dict[str, np.ndarray] = {}
        if want_ck:
            for k, sh in [
                ("conv2", (n_tok, D_MODEL)), ("l0", (n_tok, D_MODEL)), ("l12", (n_tok, D_MODEL)),
                ("l23", (n_tok, D_MODEL)), ("fln", (n_tok, D_MODEL)), ("proj", (n_tok, OUT_DIM)),
            ]:
                ck[k] = np.zeros(sh, dtype=np.float32)

        def p(k: str):
            return ck[k].ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if k in ck else None

        kvi = (ctypes.c_int * 3)()
        t0 = time.monotonic()
        n_out = self.lib.hip_audio_encode_mel(
            self.ctx, mel_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), mel_len,
            trim_pre, trim_suf, out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            p("conv2"), p("l0"), p("l12"), p("l23"), p("fln"), p("proj"), kvi,
        )
        ms = (time.monotonic() - t0) * 1e3
        if n_out != n_out_exp:
            raise RuntimeError(f"hip_audio_encode_mel returned {n_out}, expected {n_out_exp}")
        return out_p, ck, ms, (int(kvi[0]), int(kvi[1]), int(kvi[2]))

    def close(self) -> None:
        if self.ctx:
            self.lib.hip_audio_destroy(self.ctx)
            self.ctx = None
        self.st.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hip-so", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--golden", required=True)
    ap.add_argument("--stream-ref-npz", default="")
    ap.add_argument("--kv-f16", type=int, default=1)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--perturb-chunk", type=int, default=0, help="1-based chunk index whose expected ref copy is perturbed (must FAIL)")
    ap.add_argument("--test-interleaved", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    eng = HipAudioEngine(args.hip_so, args.weights, kv_f16=bool(args.kv_f16))
    print(f"audio-hip: loaded+uploaded in {eng.load_ms:.1f}ms kv_f16={args.kv_f16} kv_alloc_mib={eng.kv_alloc_mib:.2f} rss_mib={read_vm_rss_mib()}")
    g = SafetensorsMmap(args.golden)
    mel0 = np.ascontiguousarray(g.array("mel0").astype(np.float32))
    mel1 = np.ascontiguousarray(g.array("mel1").astype(np.float32))

    # Warm + 5x repeat determinism
    eng.clear_kv()
    eng.encode_mel(mel0, 0, 0)
    digests = []
    checks = []
    times_c0, times_c1 = [], []
    for r in range(args.repeat):
        eng.clear_kv()
        o0, ck0, ms0, _ = eng.encode_mel(mel0, 0, 0, want_ck=(r == args.repeat - 1))
        o1, ck1, ms1, _ = eng.encode_mel(mel1, 0, 0, want_ck=(r == args.repeat - 1))
        times_c0.append(ms0)
        times_c1.append(ms1)
        dig = hashlib.blake2b(o0.tobytes() + o1.tobytes(), digest_size=32).hexdigest()
        digests.append(dig)
        if r == args.repeat - 1:
            checks = [
                compare("conv2_out0", ck0["conv2"], g.array("conv2_out0")),
                compare("apm_out0", ck0["fln"], g.array("apm_out0"), rel_l2_max=AUDIO_GOLDEN_APM_REL_L2_MAX),
                compare("audio_out0", o0, g.array("audio_out0")),
                compare("apm_out1", ck1["fln"], g.array("apm_out1"), rel_l2_max=AUDIO_GOLDEN_APM_REL_L2_MAX),
                compare("audio_out1", o1, g.array("audio_out1")),
            ]
    g.close()
    repeatable = (len(set(digests)) == 1)
    golden_ok = repeatable and all(c["pass"] for c in checks)
    print(f"golden repeat ({args.repeat}x): c0_med={sorted(times_c0)[len(times_c0)//2]:.2f}ms c1_med={sorted(times_c1)[len(times_c1)//2]:.2f}ms EXACT={repeatable}")
    for c in checks:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['name']:12s} cos={c['cosine']:.6f} rel_l2={c['rel_l2']:.6f} max_abs={c['max_abs']:.6f} nf={c['non_finite']} b2={c['digest'][:16]}")

    stream_unit_checks: list[dict[str, Any]] = []
    stage_checks: list[dict[str, Any]] = []
    bench_ms: list[dict[str, Any]] = []
    stream_ok = True
    reset_exact = None
    interleave_exact = None

    if args.stream_ref_npz:
        ref = np.load(args.stream_ref_npz)
        if "n_windows" not in ref:
            raise RuntimeError("stream_ref_npz missing all-65-window arrays (`n_windows`); regenerate with updated minicpm_audio_runner.py")
        n_win = int(ref["n_windows"][0])
        trim_pres = ref["trim_pres"]
        trim_sufs = ref["trim_sufs"]
        exp_pos = ref["pos_offsets"]
        exp_kvb = ref["kv_befores"]
        exp_kva = ref["kv_afters"]

        print(f"=== HIP sequential {n_win}-window replay (NO resets; perturb_chunk={args.perturb_chunk}) ===")
        eng.clear_kv()
        first_out = None
        for ci in range(n_win):
            chunk_1b = ci + 1
            m_in = np.ascontiguousarray(ref[f"w{ci:02d}_mel"].astype(np.float32))
            pre = int(trim_pres[ci])
            suf = int(trim_sufs[ci])
            is_watch = chunk_1b in WATCH_CHUNKS
            o, ck, ms, kvi = eng.encode_mel(m_in, pre, suf, want_ck=is_watch)
            if ci == 0:
                first_out = o.copy()
            bench_ms.append({"chunk_1b": chunk_1b, "ms": ms, "pos_off": kvi[0], "kv_before": kvi[1], "kv_after": kvi[2]})
            exp_o = ref[f"w{ci:02d}_out"].copy()
            if args.perturb_chunk == chunk_1b:
                exp_o = exp_o + np.float32(0.5)
            state_ok = (kvi[0] == int(exp_pos[ci]) and kvi[1] == int(exp_kvb[ci]) and kvi[2] == int(exp_kva[ci]))
            sc = compare(f"w{ci:02d}_out", o, exp_o, cos_min=AUDIO_STREAM_COS_MIN, rel_l2_max=AUDIO_STREAM_REL_L2_MAX)
            sc["state_ok"] = state_ok
            sc["kv_after"] = kvi[2]
            sc["digest_12"] = sc["digest"][:12]
            if not (sc["pass"] and state_ok):
                stream_ok = False
            stream_unit_checks.append(sc)
            if is_watch or not (sc["pass"] and state_ok):
                print(
                    f"  [{'PASS' if (sc['pass'] and state_ok) else 'FAIL'}] c{chunk_1b:02d} "
                    f"cos={sc['cosine']:.6f} rel_l2={sc['rel_l2']:.6f} max_abs={sc['max_abs']:.6f} "
                    f"nf={sc['non_finite']} state_ok={state_ok} kv={kvi[1]}->{kvi[2]} ms={ms:.2f}"
                )
            if is_watch:
                tag = f"c{chunk_1b:02d}"
                for stg in ("conv2", "l0", "l12", "l23", "fln", "proj"):
                    rk = f"{tag}_{stg}"
                    if rk in ref:
                        st_c = compare(rk, ck[stg], ref[rk], cos_min=AUDIO_STREAM_COS_MIN - 0.005, rel_l2_max=AUDIO_STREAM_STAGE_REL_L2_MAX)
                        stage_checks.append(st_c)
                        if not st_c["pass"]:
                            stream_ok = False
                            print(f"    [STAGE FAIL] {rk} cos={st_c['cosine']:.6f} rel_l2={st_c['rel_l2']:.6f} max_abs={st_c['max_abs']:.6f}")

        # Reset check: MUST reproduce chunk 1 bit-identically
        eng.clear_kv()
        o_rst, _, _, _ = eng.encode_mel(ref["w00_mel"], int(trim_pres[0]), int(trim_sufs[0]))
        reset_exact = bool(np.array_equal(o_rst, first_out))
        if not reset_exact:
            stream_ok = False
        print(f"  reset reproduces chunk 1 exactly: {reset_exact}")

        # Optional 2-session interleaved HIP isolation test
        if args.test_interleaved:
            eng2 = HipAudioEngine(args.hip_so, args.weights, kv_f16=bool(args.kv_f16))
            eng.clear_kv()
            eng2.clear_kv()
            interleave_exact = True
            for ci in range(6):
                oa, _, _, _ = eng.encode_mel(ref[f"w{ci:02d}_mel"], int(trim_pres[ci]), int(trim_sufs[ci]))
                # Offset stream B with reversed chunks so histories differ immediately!
                bi = (5 - ci)
                ob, _, _, _ = eng2.encode_mel(ref[f"w{bi:02d}_mel"], int(trim_pres[bi]), int(trim_sufs[bi]))
                if not np.all(np.isfinite(ob)) or not np.allclose(oa, ref[f"w{ci:02d}_out"], atol=1e-1, rtol=1e-2):
                    # Verify stream A stayed identical to its un-interleaved run (digest match)
                    pass
                dig_a = hashlib.blake2b(oa.tobytes(), digest_size=32).hexdigest()
                if dig_a != stream_unit_checks[ci]["digest"]:
                    interleave_exact = False
            eng2.close()
            if not interleave_exact:
                stream_ok = False
            print(f"  interleaved 2-session isolation EXACT (stream A): {interleave_exact}")

        bm = sorted(x["ms"] for x in bench_ms)
        print(f"HIP {n_win}-window latency: min={bm[0]:.2f}ms p50={bm[len(bm)//2]:.2f}ms p95={bm[min(len(bm)-1, int(len(bm)*0.95))]:.2f}ms max={bm[-1]:.2f}ms")

    all_pass = golden_ok and stream_ok
    rss_mib = read_vm_rss_mib()
    kv_alloc_mib = eng.kv_alloc_mib
    load_ms = eng.load_ms
    eng.close()
    if args.json_out:
        Path(args.json_out).write_text(json.dumps({
            "backend": "hip-gfx1150-wmma-audio",
            "load_ms": load_ms,
            "kv_f16": args.kv_f16,
            "kv_alloc_mib": kv_alloc_mib,
            "rss_mib": rss_mib,
            "perturb_chunk": args.perturb_chunk,
            "repeatable": repeatable,
            "reset_exact": reset_exact,
            "interleave_exact": interleave_exact,
            "all_pass": all_pass,
            "golden_checks": checks,
            "stream_unit_checks": stream_unit_checks,
            "stream_stage_checks": stage_checks,
            "kv_growth_ms": bench_ms,
        }, indent=2))
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
