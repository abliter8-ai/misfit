#!/usr/bin/env python3
"""Paced 1 Hz streaming audio loop for HIP gfx1150 (`libminicpm_audio_hip.so`)."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import minicpm_audio_hip_runner as mh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hip-so", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--stream-npz", required=True)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    eng = mh.HipAudioEngine(args.hip_so, args.weights, kv_f16=True)
    ref = np.load(args.stream_npz)
    m0 = np.ascontiguousarray(ref["c01_mel"].astype(np.float32))
    m1 = np.ascontiguousarray(ref["c02_mel"].astype(np.float32))
    eng.clear_kv()
    eng.encode_mel(m0, 0, 1)
    eng.clear_kv()
    print("audio ready:", flush=True)

    t0 = time.monotonic()
    recs = []
    n = int(round(args.duration))
    for ui in range(n):
        rel = ui * 1.0
        now = time.monotonic() - t0
        if rel > now:
            time.sleep(rel - now)
        st_s = time.monotonic() - t0
        ao, _, _, kvi = eng.encode_mel(m0 if ui % 30 == 0 else m1, 0 if ui % 30 == 0 else 1, 1)
        dn_s = time.monotonic() - t0
        e2e = (dn_s - rel) * 1e3
        recs.append({
            "unit": ui,
            "release_ms": rel * 1e3,
            "start_ms": st_s * 1e3,
            "done_ms": dn_s * 1e3,
            "queue_wait_ms": (st_s - rel) * 1e3,
            "exec_ms": (dn_s - st_s) * 1e3,
            "e2e_ms": e2e,
            "late": e2e > 1000.0,
            "status": "late" if e2e > 1000.0 else "on_time",
            "kv_after": int(kvi[2]),
            "digest_12": hashlib.blake2b(ao.tobytes(), digest_size=32).hexdigest()[:12],
        })
    eng.close()
    Path(args.json_out).write_text(json.dumps(recs, indent=2))
    print(f"audio done: {len(recs)} late={sum(1 for r in recs if r['late'])}", flush=True)


if __name__ == "__main__":
    main()
