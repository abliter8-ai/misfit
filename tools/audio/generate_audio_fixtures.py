#!/usr/bin/env python3
"""Generate deterministic, non-private synthetic streaming audio test fixtures (16 kHz mono f32).

Covers every Section 2 scenario without live microphone capture or private recordings:
  - Session A (65.5 s = 65 full 1-second units + 1 final partial 0.5 s unit):
      * 0-2 s:   speech-like harmonic formant bursts (matches chunks 0 & 1 inspection)
      * 2-4 s:   quiet noise floor -> digital silence (3-4 s)
      * 4-6 s:   dynamic volume ramp (crosses 5 s fixed_floor -> dynamic mmax-8.0 switch!)
      * 6-10 s:  richer multi-formant harmonic speech proxy with pauses
      * 10-28 s: varied harmonic chirps & amplitude modulation
      * 28-33 s: continuous tone + formant crossing chunks 29, 30, 31 (PCM 30 s rollover & KV clear!)
      * 33-59 s: continued varied speech-like modulation
      * 59-63 s: second rollover window (chunks 59-62)
      * 63-65 s: distinct tone crossing chunk boundary 63->64
      * 65-65.5 s: partial final unit (8,000 samples — must buffer, NEVER replay previous embedding)
  - Session B (6.0 s): completely distinct frequencies/amplitude for interleaved session isolation test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SR = 16000


def formant_burst(t: np.ndarray, f0: float, f1: float, f2: float, amp: float) -> np.ndarray:
    carrier = (
        0.50 * np.sin(2 * np.pi * f0 * t)
        + 0.25 * np.sin(2 * np.pi * 2 * f0 * t + 0.3)
        + 0.15 * np.sin(2 * np.pi * f1 * t + 0.7)
        + 0.10 * np.sin(2 * np.pi * f2 * t + 1.1)
    )
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 3.2 * t)
    return (amp * carrier * env).astype(np.float32)


def build_session_a() -> np.ndarray:
    rng = np.random.default_rng(20270101)
    total = int(65.5 * SR)
    t = np.arange(total, dtype=np.float64) / SR
    x = np.zeros(total, dtype=np.float32)

    # 0-2 s: harmonic speech proxy (chunks 0, 1)
    s0 = slice(0, 2 * SR)
    x[s0] = formant_burst(t[s0], 165.0, 520.0, 1480.0, 0.35)

    # 2-3 s: quiet low-level hum; 3-4 s: exact silence
    s2 = slice(2 * SR, 3 * SR)
    x[s2] = (0.01 * np.sin(2 * np.pi * 220.0 * t[s2])).astype(np.float32)
    # 3-4 s left exact zero (silence)

    # 4-6 s: strong volume ramp crossing 5 s fixed_floor -> dynamic floor transition
    s4 = slice(4 * SR, 6 * SR)
    ramp = np.linspace(0.02, 0.85, 2 * SR, dtype=np.float32)
    x[s4] = formant_burst(t[s4], 190.0, 680.0, 1920.0, 1.0) * ramp

    # 6-28 s: varied multi-formant segments with occasional short pauses
    for sec in range(6, 28):
        sl = slice(sec * SR, (sec + 1) * SR)
        if sec % 7 == 0:
            x[sl] = (rng.normal(0.0, 0.002, SR)).astype(np.float32)
        else:
            f0 = 130.0 + (sec % 9) * 18.0
            f1 = 420.0 + (sec % 5) * 130.0
            f2 = 1200.0 + (sec % 6) * 210.0
            amp = 0.15 + 0.10 * (sec % 4)
            x[sl] = formant_burst(t[sl], f0, f1, f2, amp)

    # 28-33 s: continuous glide crossing chunks 29, 30, 31 (rollover & KV cache clear)
    s28 = slice(28 * SR, 33 * SR)
    dt = t[s28] - 28.0
    freq = 320.0 + 90.0 * dt
    phase = 2 * np.pi * (320.0 * dt + 45.0 * dt * dt)
    x[s28] = (0.30 * np.sin(phase) + 0.12 * np.sin(2.5 * phase)).astype(np.float32)

    # 33-63 s: continued varied segments across second rollover window (59-62)
    for sec in range(33, 63):
        sl = slice(sec * SR, (sec + 1) * SR)
        f0 = 145.0 + (sec % 11) * 14.0
        f1 = 490.0 + (sec % 4) * 160.0
        f2 = 1350.0 + (sec % 5) * 185.0
        amp = 0.12 + 0.12 * ((sec + 1) % 4)
        x[sl] = formant_burst(t[sl], f0, f1, f2, amp)

    # 63-65 s: continuous tone crossing boundary 63->64
    s63 = slice(63 * SR, 65 * SR)
    x[s63] = (0.42 * np.sin(2 * np.pi * 440.0 * t[s63]) + 0.10 * np.sin(2 * np.pi * 1100.0 * t[s63])).astype(np.float32)

    # 65-65.5 s: partial trailing unit (8,000 samples)
    sp = slice(65 * SR, total)
    x[sp] = formant_burst(t[sp], 260.0, 800.0, 2100.0, 0.28)
    return x


def build_session_b() -> np.ndarray:
    total = 6 * SR
    t = np.arange(total, dtype=np.float64) / SR
    return formant_burst(t, 295.0, 910.0, 2450.0, 0.50)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    a = build_session_a()
    b = build_session_b()
    pa = out / "session_a_65p5s_16k_f32.pcm"
    pb = out / "session_b_6s_16k_f32.pcm"
    pa.write_bytes(a.tobytes())
    pb.write_bytes(b.tobytes())
    meta = {
        "sample_rate": SR,
        "dtype": "float32le",
        "channels": 1,
        "synthetic_non_private": True,
        "session_a": {"file": pa.name, "samples": int(a.size), "seconds": float(a.size / SR), "sha256": hashlib.sha256(pa.read_bytes()).hexdigest()},
        "session_b": {"file": pb.name, "samples": int(b.size), "seconds": float(b.size / SR), "sha256": hashlib.sha256(pb.read_bytes()).hexdigest()},
    }
    (out / "audio_fixtures_manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
