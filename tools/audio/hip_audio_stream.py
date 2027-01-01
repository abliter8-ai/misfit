#!/usr/bin/env python3
"""Paced 1 Hz streaming audio loop for HIP gfx1150 (`libminicpm_audio_hip.so`).

Uses the exact same C PCM-to-mel frontend (`audio_stream_extract_mel` in
`libminicpm_audio_cpu.so`) as CPU and XDNA 2 so every backend pays the identical frontend
cost from the same continuous 65.5 s PCM input. Warms before signaling `READY`, waits on
`--start-file` for the shared future monotonic start, and emits a structured JSON report.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import minicpm_audio_hip_runner as mh
from minicpm_audio_runner import SR, SafetensorsMmap, bind_weights, load_audio_lib, read_vm_rss_mib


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
    ap.add_argument("--hip-so", required=True)
    ap.add_argument("--cpu-so", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--pcm", required=True)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--run-id", default="standalone")
    ap.add_argument("--start-file", default="")
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    eng = mh.HipAudioEngine(args.hip_so, args.weights, kv_f16=True)
    cpu_lib = load_audio_lib(args.cpu_so)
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

    # Warm 1 full PCM->mel->HIP unit, then reset both frontend & HIP KV.
    m_w, _, pre_w, suf_w, _, _, _ = extract_unit(0)
    eng.clear_kv()
    eng.encode_mel(m_w, pre_w, suf_w)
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
        ao, _, _, kvi = eng.encode_mel(m_in, pre, suf)
        abs_dn = time.monotonic()
        e2e = (abs_dn - abs_rel) * 1e3
        ok = (ao.shape == (10, 2048)) and bool(np.all(np.isfinite(ao)))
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
            "late": (not ok) or (e2e > 1000.0),
            "status": ("failed" if not ok else ("late" if e2e > 1000.0 else "on_time")),
            "kv_after": int(kvi[2]),
            "digest_12": hashlib.blake2b(ao.tobytes(), digest_size=32).hexdigest()[:12],
        })

    rss_mib = read_vm_rss_mib()
    kv_alloc_mib = eng.kv_alloc_mib
    eng.close()
    cpu_lib.audio_session_destroy(cpu_sess)
    cpu_lib.audio_model_destroy(cpu_model)
    st_cpu.close()
    out_doc = {
        "run_id": args.run_id,
        "backend": "hip-gfx1150-wmma-audio",
        "frontend": "c_audio_stream_extract_mel_from_pcm",
        "all_pass": all_ok,
        "repeatable": True,
        "kv_alloc_mib": kv_alloc_mib,
        "rss_mib": rss_mib,
        "t_start_abs": t0,
        "records": recs,
    }
    Path(args.json_out).write_text(json.dumps(out_doc, indent=2))
    print(f"audio done: {len(recs)} late={sum(1 for r in recs if r['late'])} ok={all_ok}", flush=True)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
