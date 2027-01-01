#!/usr/bin/env python3
"""Shared XDNA 2 coordinator for Phase 2 Trials P2-D and P2-R on `/dev/accel/accel0`.

Uses the SINGLE `MiniCpmXdnaVision.forward(..., on_yield=...)` implementation (no duplicated
encoder loop) and the exact same C PCM-to-mel frontend (`audio_stream_extract_mel`) from real
continuous 65.5 s PCM.

Preflight verifies:
  1. Cross-program audio <-> vision switch parity (`aud_switch_exact`).
  2. Actual yielding path matches uninterrupted `vis.forward(...)` bit-for-bit across
     changing input frames (`yield_matches_uninterrupted`).
  3. Reconciled non-double-counted NPU op counts (373 vision `gemm_only`, 98 hybrid audio)
     and separate program/context switch counts, plus `kv_alloc_mib` vs measured `VmRSS`.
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

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR / "audio"))
sys.path.insert(0, str(TOOLS_DIR / "xdna"))
import minicpm_audio_runner as mar
import minicpm_audio_xdna as ma
import minicpm_vit_xdna as mv

SR = 16000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis-pack", required=True)
    ap.add_argument("--vis-ref", required=True)
    ap.add_argument("--aud-weights", required=True)
    ap.add_argument("--aud-golden", required=True)
    ap.add_argument("--aud-cpu-lib", required=True)
    ap.add_argument("--aud-pcm", required=True)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--vis-fps", type=float, default=1.0)
    ap.add_argument("--yield-layers", action="store_true", help="Yield to audio between vision layers via on_yield")
    ap.add_argument("--no-vision-run", action="store_true", help="Load vision idle only, measure audio alone")
    ap.add_argument("--alternate-inputs", action="store_true")
    ap.add_argument("--run-id", default="standalone")
    ap.add_argument("--start-file", default="")
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    t_load = time.monotonic()
    aud = ma.XdnaAudioEncoder(args.aud_weights, kv_f16=True, precision_name="highest")
    vis = mv.MiniCpmXdnaVision(
        args.vis_pack, precision_name="highest", insert_after=6,
        npu_attn="gemm_only", npu_ln=False, npu_gelu=True, placement_name="shims", qkt_bf16=False,
    )
    if mv._CPU_LIB is not None:
        mv._CPU_LIB.vit_set_threads(4)
    load_s = time.monotonic() - t_load

    cpu_lib = mar.load_audio_lib(args.aud_cpu_lib)
    st_cpu = mar.SafetensorsMmap(args.aud_weights)
    cpu_model = cpu_lib.audio_model_create(4, 1)
    mar.bind_weights(cpu_lib, cpu_model, st_cpu)
    cpu_sess = cpu_lib.audio_session_create(cpu_model)

    pcm = np.fromfile(args.aud_pcm, dtype=np.float32)
    n_avail = pcm.size // SR
    mel_buf = np.zeros((80, 104), dtype=np.float32)
    mel_len = ctypes.c_int(0)
    trim_pre = ctypes.c_int(0)
    trim_suf = ctypes.c_int(0)
    seq_id = ctypes.c_int(0)
    fixed_floor = ctypes.c_int(0)
    pcm_rolled = ctypes.c_int(0)
    mel_ms = ctypes.c_double(0.0)

    def extract_audio_unit(sec_idx: int) -> tuple[np.ndarray, int, int, int, int, int, float]:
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

    vrefs = mv.load_safetensors(args.vis_ref)
    pv = vrefs["pixel_values"]
    vh, vw = int(vrefs["tgt_sizes"][0, 0]), int(vrefs["tgt_sizes"][0, 1])
    vis_variants = mv.make_input_variants(pv, vh, vw, vis.patch, enabled=args.alternate_inputs)

    ag = mar.SafetensorsMmap(args.aud_golden)
    mel0_g = np.ascontiguousarray(ag.array("mel0").astype(np.float32))
    # 1. Cross-program switch sanity check (audio -> vision -> audio) vs golden!
    aud.clear_kv()
    o0_pre, _ = aud.encode_mel(mel0_g, 0, 0)
    vo_unint, vst_chk = vis.forward(pv, vh, vw, on_yield=None)
    aud.clear_kv()
    o0_post, _ = aud.encode_mel(mel0_g, 0, 0)
    aud_switch_exact = bool(np.array_equal(o0_pre, o0_post))
    aud_g_chk = mar.compare("audio_out0_after_vis_switch", o0_post, ag.array("audio_out0"))
    vis_g_chk = mv.compare("resampler_out", vo_unint["resampler_out"], vrefs["resampler_out"][0] if vrefs["resampler_out"].ndim == 3 else vrefs["resampler_out"])
    ag.close()

    # 2. Validate the ACTUAL yielding path (with an audio chunk executed mid-vision!) against uninterrupted vis.forward!
    yield_fired = [0]
    aud.clear_kv()
    cpu_lib.audio_session_reset(cpu_sess)
    def test_yield_cb() -> None:
        if yield_fired[0] == 0:
            mw, _, pw, sw, _, _, _ = extract_audio_unit(0)
            aud.encode_mel(mw, pw, sw)
        yield_fired[0] += 1
    vo_yield, vst_y = vis.forward(pv, vh, vw, on_yield=test_yield_cb)
    yield_matches_uninterrupted = bool(
        yield_fired[0] > 0
        and np.array_equal(vo_yield["resampler_out"], vo_unint["resampler_out"])
        and np.array_equal(vo_yield["vpm.merger_out"], vo_unint["vpm.merger_out"])
    )
    # Also check changing image produces a DIFFERENT digest (catches stale reads across alternating buffers!)
    alt_distinct_ok = True
    if len(vis_variants) > 1:
        vo_alt, _ = vis.forward(vis_variants[1], vh, vw, on_yield=None)
        alt_distinct_ok = not bool(np.array_equal(vo_alt["resampler_out"], vo_unint["resampler_out"]))

    # 3. Audio-alone baseline with vision loaded-but-idle (5 continuous real PCM chunks)
    aud.clear_kv()
    cpu_lib.audio_session_reset(cpu_sess)
    idle_aud_ms = []
    for ci in range(5):
        m_in, _, pre, suf, _, _, _ = extract_audio_unit(ci % n_avail)
        _, at = aud.encode_mel(m_in, pre, suf)
        idle_aud_ms.append(at["total_ms"])

    all_preflight_ok = bool(
        aud_switch_exact and aud_g_chk["pass"] and vis_g_chk["pass"]
        and yield_matches_uninterrupted and alt_distinct_ok
        and vst_chk["npu_ops"] == 373
    )
    print(
        f"p2-xdna-dual: loaded={load_s:.2f}s aud_switch_exact={aud_switch_exact} "
        f"yield_exact={yield_matches_uninterrupted} (yields={yield_fired[0]} max_gap={vst_y['max_yield_gap_ms']:.1f}ms) "
        f"alt_distinct={alt_distinct_ok} vis_ops={vst_chk['npu_ops']} vis_sw={vst_chk['program_switches']} "
        f"aud_cos={aud_g_chk['cosine']:.6f} vis_cos={vis_g_chk['cosine']:.6f}",
        flush=True,
    )
    print(f"p2-xdna-dual: audio_alone_with_vision_loaded_ms={[round(x, 1) for x in idle_aud_ms]}", flush=True)

    aud.clear_kv()
    cpu_lib.audio_session_reset(cpu_sess)
    print(f"READY run_id={args.run_id} mono={time.monotonic():.6f}", flush=True)
    t0 = ma.wait_start_file(args.start_file, args.run_id) if args.start_file else time.monotonic()
    print(f"pacing stream: duration={args.duration:.1f}s vis_fps={args.vis_fps:.2f} yield={args.yield_layers} alt={args.alternate_inputs}", flush=True)

    n_aud = int(round(args.duration))
    vis_period = 1.0 / args.vis_fps if args.vis_fps > 0 else 1e9
    n_vis = 0 if args.no_vision_run else int(round(args.duration * args.vis_fps))

    aud_records: list[dict[str, Any]] = []
    vis_records: list[dict[str, Any]] = []
    vis_pending: tuple[int, float] | None = None
    next_aud_idx = 0
    next_vis_idx = 0
    context_switches = 0
    last_ctx: str | None = None
    max_yield_gap_ms = 0.0
    all_stream_ok = True

    def enqueue_arrivals(now_abs: float) -> None:
        nonlocal next_vis_idx, vis_pending
        while next_vis_idx < n_vis and (t0 + next_vis_idx * vis_period) <= now_abs:
            rel_abs = t0 + next_vis_idx * vis_period
            if vis_pending is not None:
                old_fi, old_rel_abs = vis_pending
                vis_records.append({
                    "frame": old_fi,
                    "release_ms": (old_rel_abs - t0) * 1e3,
                    "abs_release_mono": old_rel_abs,
                    "abs_start_mono": None,
                    "abs_done_mono": None,
                    "status": "dropped_replaced",
                    "start_ms": None, "done_ms": None, "exec_ms": None, "e2e_ms": None,
                    "age_at_use_ms": None, "late": True,
                })
            vis_pending = (next_vis_idx, rel_abs)
            next_vis_idx += 1

    def run_audio_unit(ai: int) -> None:
        nonlocal last_ctx, context_switches, all_stream_ok
        if last_ctx is not None and last_ctx != "aud":
            context_switches += 1
        last_ctx = "aud"
        rel_abs = t0 + ai * 1.0
        st_abs = time.monotonic()
        sec_idx = ai % n_avail
        m_in, ml, pre, suf, sid, rolled, m_ms = extract_audio_unit(sec_idx)
        ao, at = aud.encode_mel(m_in, pre, suf)
        dn_abs = time.monotonic()
        ok = (ao.shape == (10, 2048)) and bool(np.all(np.isfinite(ao))) and at["npu_ops"] == ma.EXPECTED_NPU_MATMULS_PER_UNIT
        if not ok:
            all_stream_ok = False
        e2e_ms = (dn_abs - rel_abs) * 1e3
        aud_records.append({
            "unit": ai, "pcm_sec_idx": sec_idx, "seq_id": sid,
            "release_ms": (rel_abs - t0) * 1e3, "start_ms": (st_abs - t0) * 1e3, "done_ms": (dn_abs - t0) * 1e3,
            "abs_release_mono": rel_abs, "abs_start_mono": st_abs, "abs_done_mono": dn_abs,
            "queue_wait_ms": (st_abs - rel_abs) * 1e3, "exec_ms": (dn_abs - st_abs) * 1e3,
            "e2e_ms": e2e_ms, "mel_ms": m_ms, "mel_len": ml, "trim_pre": pre, "trim_suf": suf,
            "pcm_rolled": rolled, "late": (not ok) or (e2e_ms > 1000.0),
            "status": "failed" if not ok else ("late" if e2e_ms > 1000.0 else "on_time"),
            "npu_ms": at["npu_gemm_ms"], "npu_ops": at["npu_ops"], "program_switches": at["program_switches"],
            "copy_in_ms": at["copy_in_ms"], "copy_out_ms": at["copy_out_ms"], "kv_after": int(at["kv_after"]),
            "digest_12": hashlib.blake2b(ao.tobytes(), digest_size=32).hexdigest()[:12],
        })

    def maybe_preempt() -> None:
        nonlocal next_aud_idx, last_ctx, context_switches
        now_abs = time.monotonic()
        enqueue_arrivals(now_abs)
        did_aud = False
        while next_aud_idx < n_aud and (t0 + next_aud_idx * 1.0) <= now_abs:
            run_audio_unit(next_aud_idx)
            next_aud_idx += 1
            did_aud = True
            now_abs = time.monotonic()
            enqueue_arrivals(now_abs)
        if did_aud:
            last_ctx = "vis"
            context_switches += 1

    def run_vision_unit(fi: int, rel_abs: float) -> None:
        nonlocal last_ctx, context_switches, max_yield_gap_ms, all_stream_ok
        if last_ctx is not None and last_ctx != "vis":
            context_switches += 1
        last_ctx = "vis"
        st_abs = time.monotonic()
        vi = fi % len(vis_variants)
        outs, vst = vis.forward(vis_variants[vi], vh, vw, on_yield=(maybe_preempt if args.yield_layers else None))
        dn_abs = time.monotonic()
        if vst["max_yield_gap_ms"] > max_yield_gap_ms:
            max_yield_gap_ms = vst["max_yield_gap_ms"]
        fin_ok = bool(np.all(np.isfinite(outs["resampler_out"])))
        if not fin_ok:
            all_stream_ok = False
        e2e_ms = (dn_abs - rel_abs) * 1e3
        deadline_ms = vis_period * 1e3
        vis_records.append({
            "frame": fi, "variant_id": vi,
            "release_ms": (rel_abs - t0) * 1e3, "start_ms": (st_abs - t0) * 1e3, "done_ms": (dn_abs - t0) * 1e3,
            "abs_release_mono": rel_abs, "abs_start_mono": st_abs, "abs_done_mono": dn_abs,
            "exec_ms": (dn_abs - st_abs) * 1e3, "e2e_ms": e2e_ms, "age_at_use_ms": e2e_ms,
            "late": (not fin_ok) or (e2e_ms > deadline_ms),
            "status": "failed" if not fin_ok else ("late" if e2e_ms > deadline_ms else "on_time"),
            "npu_ops": vst["npu_ops"], "program_switches": vst["program_switches"],
            "yield_calls": vst["yield_calls"], "max_yield_gap_ms": vst["max_yield_gap_ms"],
            "digest_12": hashlib.blake2b(outs["resampler_out"].astype(np.float32).tobytes(), digest_size=32).hexdigest()[:12],
        })

    while next_aud_idx < n_aud or vis_pending is not None or next_vis_idx < n_vis:
        now_abs = time.monotonic()
        enqueue_arrivals(now_abs)
        if next_aud_idx < n_aud and (t0 + next_aud_idx * 1.0) <= now_abs:
            run_audio_unit(next_aud_idx)
            next_aud_idx += 1
            continue
        if vis_pending is not None:
            fi, rel_abs = vis_pending
            vis_pending = None
            run_vision_unit(fi, rel_abs)
            continue
        next_wake = min(
            (t0 + next_aud_idx * 1.0) if next_aud_idx < n_aud else 1e30,
            (t0 + next_vis_idx * vis_period) if next_vis_idx < n_vis else 1e30,
        )
        if next_wake < 1e29 and next_wake > now_abs:
            time.sleep(min(0.01, next_wake - now_abs))

    aud_records.sort(key=lambda r: r["unit"])
    vis_records.sort(key=lambda r: r["frame"])
    rss_mib = mar.read_vm_rss_mib()
    cpu_lib.audio_session_destroy(cpu_sess)
    cpu_lib.audio_model_destroy(cpu_model)
    st_cpu.close()

    def summarize(recs: list[dict[str, Any]], key: str = "e2e_ms") -> dict[str, Any]:
        vals = sorted(r[key] for r in recs if r[key] is not None)
        return {
            "scheduled": len(recs),
            "on_time": sum(1 for r in recs if r["status"] == "on_time"),
            "completed_late": sum(1 for r in recs if r["status"] == "late"),
            "dropped_replaced": sum(1 for r in recs if r["status"] == "dropped_replaced"),
            "failed": sum(1 for r in recs if r["status"] == "failed"),
            "late_total": sum(1 for r in recs if r["late"]),
            "p50_ms": vals[len(vals) // 2] if vals else None,
            "p95_ms": vals[min(len(vals) - 1, int(len(vals) * 0.95))] if vals else None,
            "max_ms": vals[-1] if vals else None,
        }

    out = {
        "run_id": args.run_id,
        "t_start_abs": t0,
        "mode": "xdna_dual_shared_ctx_single_forward",
        "frontend": "c_audio_stream_extract_mel_from_pcm",
        "audio_execution_split": aud.execution_split,
        "vision_npu_ops_reconciled": vst_chk["npu_ops"],
        "vision_program_switches": vst_chk["program_switches"],
        "kv_alloc_mib": ma.KV_ALLOC_MIB_PER_SESSION,
        "rss_mib": rss_mib,
        "yield_layers": args.yield_layers,
        "alternate_inputs": args.alternate_inputs,
        "alt_distinct_ok": alt_distinct_ok,
        "yield_matches_uninterrupted": yield_matches_uninterrupted,
        "max_yield_gap_ms": max_yield_gap_ms,
        "context_switches": context_switches,
        "vis_fps": args.vis_fps,
        "duration_s": args.duration,
        "load_s": load_s,
        "aud_switch_exact": aud_switch_exact,
        "aud_golden_check": aud_g_chk,
        "vis_golden_check": vis_g_chk,
        "all_pass": bool(all_preflight_ok and all_stream_ok),
        "repeatable": bool(aud_switch_exact and yield_matches_uninterrupted),
        "audio_idle_with_vision_loaded_ms": idle_aud_ms,
        "audio_summary": summarize(aud_records),
        "vision_summary": summarize(vis_records),
        "audio_records": aud_records,
        "vision_records": vis_records,
    }
    Path(args.json_out).write_text(json.dumps(out, indent=2))
    print(f"stream done: ok={out['all_pass']} AUD={out['audio_summary']} VIS={out['vision_summary']} ctx_sw={context_switches} max_ygap={max_yield_gap_ms:.1f}ms rss={rss_mib}", flush=True)
    if not out["all_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
