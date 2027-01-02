#!/usr/bin/env python3
"""Offline multimodal embedding replay & sensitivity harness for MiniCPM-o 5.5 on MISFIT.

Drives `misfit-run ... serve-units` with verified BF16->FP32 audio (10x2048) and vision
(e.g. 66x2048 for 24x44 golden frame) embeddings extracted directly from local golden assets.
Checks:
  1. Exact repeatability (5 identical runs, bit-identical BLAKE3 logits & hidden hashes).
  2. Modality sensitivity: changing audio (image fixed), changing image (audio fixed),
     and muted+blank control must shift logits/hidden hashes and control-token logits.
  3. Streaming multi-unit cadence (encoders stopped, advancing KV/DeltaNet state, no reset).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# MiniCPM-o 5.5 special token IDs (verified from model tokenizer.json)
TOK_ENDOFTEXT = 248044
TOK_IM_START = 248045
TOK_IM_END = 248046
TOK_IMAGE_PAD = 248056
TOK_AUDIO_START = 248070
TOK_AUDIO_END = 248071
TOK_AUDIO_PAD = 248076
TOK_IMAGE_START = 248078
TOK_IMAGE_END = 248079
TOK_UNIT_START = 248094
TOK_UNIT_END = 248095
TOK_LISTEN = 248102
TOK_SPEAK = 248103

PROBE_TOKENS = [TOK_LISTEN, TOK_SPEAK, TOK_IM_END, TOK_ENDOFTEXT]


def read_safetensors_f32(path: Path, name: str) -> np.ndarray:
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        info = hdr[name]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        s0, s1 = info["data_offsets"]
        f.seek(8 + hdr_len + s0)
        raw = f.read(s1 - s0)
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        arr = u32.view(np.float32).reshape(shape)
    elif dtype == "F32":
        arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
    elif dtype == "F16":
        arr = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(shape)
    else:
        raise ValueError(f"unsupported dtype {dtype} for {name} in {path}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"non-finite values in {path}:{name}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def write_f32(path: Path, arr: np.ndarray) -> Path:
    arr = np.ascontiguousarray(arr, dtype="<f4")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"non-finite values writing {path}")
    path.write_bytes(arr.tobytes())
    return path


def build_unit_tokens(n_aud: int, n_vis: int, prefix_tokens: list[int] | None = None) -> tuple[list[int], int, int]:
    toks: list[int] = list(prefix_tokens or [])
    toks.append(TOK_UNIT_START)
    toks.append(TOK_AUDIO_START)
    aud_off = len(toks)
    toks.extend([TOK_AUDIO_PAD] * n_aud)
    toks.append(TOK_AUDIO_END)
    toks.append(TOK_IMAGE_START)
    vis_off = len(toks)
    toks.extend([TOK_IMAGE_PAD] * n_vis)
    toks.append(TOK_IMAGE_END)
    toks.append(TOK_UNIT_END)
    return toks, aud_off, vis_off


class UnitClient:
    def __init__(self, cmd: list[str], env: dict[str, str], timeout_s: float = 120.0):
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.timeout_s = timeout_s
        ready_line = self._readline()
        self.ready = json.loads(ready_line)
        if self.ready.get("event") != "ready":
            raise RuntimeError(f"unexpected ready payload: {self.ready}")

    def _readline(self) -> str:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            rc = self.proc.poll()
            raise RuntimeError(f"misfit-run exited early (rc={rc}): {err[-2000:]}")
        return line

    def reset(self) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write("RESET\n")
        self.proc.stdin.flush()
        resp = json.loads(self._readline())
        if resp.get("event") != "reset_ok":
            raise RuntimeError(f"reset failed: {resp}")

    def run_unit(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None
        t0 = time.monotonic_ns()
        self.proc.stdin.write("UNIT " + json.dumps(payload, separators=(",", ":")) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self._readline())
        t1 = time.monotonic_ns()
        if resp.get("event") != "unit_ok":
            raise RuntimeError(f"unit failed: {resp}")
        resp["wall_ipc_ms"] = (t1 - t0) / 1e6
        return resp

    def close(self) -> str:
        err = ""
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.kill()
        if self.proc.stderr:
            err = self.proc.stderr.read()
        return err


def probe_delta(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    pa = a["probes"]
    pb = b["probes"]
    return {k: float(pb[k]) - float(pa[k]) for k in pa}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="path to misfit-run binary")
    ap.add_argument("--model", required=True, help="path to .torc model file")
    ap.add_argument("--vision-ref", required=True, help="golden_vision_ref.safetensors")
    ap.add_argument("--audio-ref", required=True, help="golden_audio_ref.safetensors")
    ap.add_argument("--stream-npz", required=True, help="stream_audio_ref_65s_all.npz")
    ap.add_argument("--workdir", required=True, help="scratch directory for raw .f32 spans")
    ap.add_argument("--out", required=True, help="JSON report output path")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--stream-units", type=int, default=12)
    ap.add_argument("--gen-per-unit", type=int, default=0)
    ap.add_argument("--stream-gen", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    wd = Path(args.workdir)
    wd.mkdir(parents=True, exist_ok=True)

    vis_real = read_safetensors_f32(Path(args.vision_ref), "resampler_out")
    aud_ref0 = read_safetensors_f32(Path(args.audio_ref), "audio_out0")
    aud_ref1 = read_safetensors_f32(Path(args.audio_ref), "audio_out1")
    z = np.load(args.stream_npz, allow_pickle=False)
    aud_chunks = [np.ascontiguousarray(z[f"w{i:02d}_out"], dtype=np.float32) for i in range(65)]
    n_vis, d_vis = vis_real.shape
    n_aud, d_aud = aud_ref0.shape
    if d_vis != 2048 or d_aud != 2048:
        raise ValueError(f"unexpected dims: vis={vis_real.shape}, aud={aud_ref0.shape}")

    p_vis_real = write_f32(wd / "vis_real.f32", vis_real)
    p_vis_zero = write_f32(wd / "vis_zero.f32", np.zeros_like(vis_real))
    p_vis_neg = write_f32(wd / "vis_neg.f32", -vis_real)
    p_aud_ref0 = write_f32(wd / "aud_ref0.f32", aud_ref0)
    p_aud_ref1 = write_f32(wd / "aud_ref1.f32", aud_ref1)
    p_aud_zero = write_f32(wd / "aud_zero.f32", np.zeros_like(aud_ref0))
    p_aud_stream = [write_f32(wd / f"aud_w{i:02d}.f32", aud_chunks[i]) for i in range(min(65, max(20, args.stream_units)))]

    toks, aud_off, vis_off = build_unit_tokens(n_aud, n_vis)

    def make_cmd(aud_path: Path, vis_path: Path, uid: str, gen_n: int = 0) -> dict[str, Any]:
        return {
            "id": uid,
            "tokens": toks,
            "gen": gen_n,
            "top_k": 5,
            "probe_tokens": PROBE_TOKENS,
            "spans": [
                {"offset": aud_off, "path": str(aud_path), "n_rows": n_aud},
                {"offset": vis_off, "path": str(vis_path), "n_rows": n_vis},
            ],
        }

    env = os.environ.copy()
    for k in ("TORC_CACHE_MB", "TORC_TAIL_SKIP", "TORC_HIP_GRAPH", "TORC_PIN", "TORC_PROF"):
        env.pop(k, None)
    env["MISFIT_CACHE_MB"] = "0"
    env["MISFIT_TAIL_SKIP"] = "0"
    env["MISFIT_HIP_GRAPH"] = "0"
    env["MISFIT_PIN"] = "1"

    cmd = [args.bin, args.model, f"threads={args.threads}", f"ctx={args.ctx}", "serve-units"]
    client = UnitClient(cmd, env)
    report: dict[str, Any] = {
        "ready": client.ready,
        "threads": args.threads,
        "ctx": args.ctx,
        "n_aud_rows": n_aud,
        "n_vis_rows": n_vis,
        "unit_tokens": len(toks),
        "aud_offset": aud_off,
        "vis_offset": vis_off,
        "probe_tokens": {
            "listen": TOK_LISTEN,
            "speak": TOK_SPEAK,
            "im_end": TOK_IM_END,
            "endoftext": TOK_ENDOFTEXT,
        },
    }
    try:
        # Warmup once
        client.reset()
        _ = client.run_unit(make_cmd(p_aud_ref0, p_vis_real, "warmup"))

        # 1. Exact repeatability (N identical runs)
        repeats = []
        for r in range(args.repeats):
            client.reset()
            repeats.append(client.run_unit(make_cmd(p_aud_ref0, p_vis_real, f"rep_{r}")))
        ref = repeats[0]
        all_exact = all(
            r["logits_blake3"] == ref["logits_blake3"] and r["hidden_blake3"] == ref["hidden_blake3"]
            for r in repeats
        )
        report["repeatability"] = {
            "count": args.repeats,
            "bit_exact": all_exact,
            "logits_blake3": ref["logits_blake3"],
            "hidden_blake3": ref["hidden_blake3"],
            "prefill_ms": [round(r["prefill_ms"], 3) for r in repeats],
            "wall_ipc_ms": [round(r["wall_ipc_ms"], 3) for r in repeats],
        }

        # 2. Modality sensitivity (each from clean reset)
        cases = {
            "real_img_real_aud0": (p_aud_ref0, p_vis_real),
            "real_img_real_aud1": (p_aud_ref1, p_vis_real),
            "real_img_zero_aud": (p_aud_zero, p_vis_real),
            "zero_img_real_aud0": (p_aud_ref0, p_vis_zero),
            "neg_img_real_aud0": (p_aud_ref0, p_vis_neg),
            "zero_img_zero_aud": (p_aud_zero, p_vis_zero),
            "real_img_w02_aud": (p_aud_stream[2], p_vis_real),
            "real_img_w10_aud": (p_aud_stream[10], p_vis_real),
        }
        sens: dict[str, Any] = {}
        for name, (ap_p, vp_p) in cases.items():
            client.reset()
            sens[name] = client.run_unit(make_cmd(ap_p, vp_p, name, gen_n=args.gen_per_unit))
        base = sens["real_img_real_aud0"]
        report["sensitivity"] = {
            "cases": sens,
            "audio_changed_vs_base": {
                "logits_diff": sens["real_img_real_aud1"]["logits_blake3"] != base["logits_blake3"],
                "hidden_diff": sens["real_img_real_aud1"]["hidden_blake3"] != base["hidden_blake3"],
                "hidden_l2_delta": round(sens["real_img_real_aud1"]["hidden_l2"] - base["hidden_l2"], 6),
                "probe_delta": probe_delta(base, sens["real_img_real_aud1"]),
            },
            "audio_muted_vs_base": {
                "logits_diff": sens["real_img_zero_aud"]["logits_blake3"] != base["logits_blake3"],
                "hidden_diff": sens["real_img_zero_aud"]["hidden_blake3"] != base["hidden_blake3"],
                "hidden_l2_delta": round(sens["real_img_zero_aud"]["hidden_l2"] - base["hidden_l2"], 6),
                "probe_delta": probe_delta(base, sens["real_img_zero_aud"]),
            },
            "stream_w10_vs_w02": {
                "logits_diff": sens["real_img_w10_aud"]["logits_blake3"] != sens["real_img_w02_aud"]["logits_blake3"],
                "hidden_diff": sens["real_img_w10_aud"]["hidden_blake3"] != sens["real_img_w02_aud"]["hidden_blake3"],
                "hidden_l2_delta": round(
                    sens["real_img_w10_aud"]["hidden_l2"] - sens["real_img_w02_aud"]["hidden_l2"], 6
                ),
                "probe_delta": probe_delta(sens["real_img_w02_aud"], sens["real_img_w10_aud"]),
            },
            "vision_blank_vs_base": {
                "logits_diff": sens["zero_img_real_aud0"]["logits_blake3"] != base["logits_blake3"],
                "hidden_diff": sens["zero_img_real_aud0"]["hidden_blake3"] != base["hidden_blake3"],
                "hidden_l2_delta": round(sens["zero_img_real_aud0"]["hidden_l2"] - base["hidden_l2"], 6),
                "probe_delta": probe_delta(base, sens["zero_img_real_aud0"]),
            },
            "vision_neg_vs_base": {
                "logits_diff": sens["neg_img_real_aud0"]["logits_blake3"] != base["logits_blake3"],
                "hidden_diff": sens["neg_img_real_aud0"]["hidden_blake3"] != base["hidden_blake3"],
                "hidden_l2_delta": round(sens["neg_img_real_aud0"]["hidden_l2"] - base["hidden_l2"], 6),
                "probe_delta": probe_delta(base, sens["neg_img_real_aud0"]),
            },
            "both_blank_vs_base": {
                "logits_diff": sens["zero_img_zero_aud"]["logits_blake3"] != base["logits_blake3"],
                "hidden_diff": sens["zero_img_zero_aud"]["hidden_blake3"] != base["hidden_blake3"],
                "hidden_l2_delta": round(sens["zero_img_zero_aud"]["hidden_l2"] - base["hidden_l2"], 6),
                "probe_delta": probe_delta(base, sens["zero_img_zero_aud"]),
            },
        }

        # 3. Streaming multi-unit cadence (encoders stopped, advancing state across units, no reset)
        for label, g_n in [("stream_gen0", 0), (f"stream_gen{args.stream_gen}", args.stream_gen)]:
            client.reset()
            rows = []
            for u in range(args.stream_units):
                # Alternate real/zero frame only on none? Keep real frame fixed while speech advances.
                res = client.run_unit(make_cmd(p_aud_stream[u], p_vis_real, f"{label}_u{u:02d}", gen_n=g_n))
                rows.append(res)
            pfs = [r["prefill_ms"] for r in rows]
            tots = [r["total_ms"] for r in rows]
            decs = [r["decode_ms"] for r in rows]
            report[label] = {
                "units": args.stream_units,
                "gen_per_unit": g_n,
                "prefill_ms_p50": round(float(np.median(pfs)), 2),
                "prefill_ms_p95": round(float(np.percentile(pfs, 95)), 2),
                "prefill_ms_max": round(float(np.max(pfs)), 2),
                "decode_ms_p50": round(float(np.median(decs)), 2),
                "total_ms_p50": round(float(np.median(tots)), 2),
                "total_ms_p95": round(float(np.percentile(tots, 95)), 2),
                "total_ms_max": round(float(np.max(tots)), 2),
                "over_1000ms": sum(1 for v in tots if v > 1000.0),
                "records": rows,
            }
    finally:
        stderr = client.close()
        report["stderr_tail"] = stderr[-2000:]

    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    rep = report["repeatability"]
    print(f"REPEATABILITY: exact={rep['bit_exact']} ({rep['count']} runs) prefill_ms={rep['prefill_ms']}")
    for k in (
        "audio_changed_vs_base",
        "audio_muted_vs_base",
        "stream_w10_vs_w02",
        "vision_blank_vs_base",
        "vision_neg_vs_base",
        "both_blank_vs_base",
    ):
        d = report["sensitivity"][k]
        print(f"SENS {k}: logits_diff={d['logits_diff']} hidden_diff={d['hidden_diff']} l2_d={d['hidden_l2_delta']:+.4f} probes={d['probe_delta']}")
    for label in ("stream_gen0", f"stream_gen{args.stream_gen}"):
        s = report[label]
        print(
            f"{label}: n={s['units']} gen={s['gen_per_unit']} prefill p50/p95/max={s['prefill_ms_p50']}/{s['prefill_ms_p95']}/{s['prefill_ms_max']} ms "
            f"decode p50={s['decode_ms_p50']} ms total p50/p95/max={s['total_ms_p50']}/{s['total_ms_p95']}/{s['total_ms_max']} ms over_1s={s['over_1000ms']}"
        )
    all_sens_ok = all(
        report["sensitivity"][k]["logits_diff"] and report["sensitivity"][k]["hidden_diff"]
        for k in ("audio_changed_vs_base", "audio_muted_vs_base", "stream_w10_vs_w02", "vision_blank_vs_base", "both_blank_vs_base")
    )
    if not (rep["bit_exact"] and all_sens_ok):
        print("FAIL: repeatability or modality sensitivity check failed!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
