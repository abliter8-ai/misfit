#!/usr/bin/env python3
"""Shared XDNA 2 coordinator for Phase 2 Trial P2-D (both audio + vision on `/dev/accel/accel0`).

Holds ONE `MiniCpmXdnaVision` (`gemm_only`) and ONE `XdnaAudioEncoder` in the same process so
actual scheduling, program switching, and priority are controlled explicitly instead of letting
two OS processes race on `/dev/accel/accel0`.

Modes:
  - serial_audio_prio: runs audio to completion whenever an audio unit is pending; vision runs
    in between audio units and can yield between encoder stages/layers (27 layers = ~30 ms granularity).
  - Measures audio-alone with vision loaded-but-idle first, then verifies a fresh audio+vision
    CPU-reference check immediately after switching between vision and audio programs!
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR / "audio"))
sys.path.insert(0, str(TOOLS_DIR / "xdna"))
import minicpm_audio_xdna as ma
import minicpm_audio_runner as mar
import minicpm_vit_xdna as mv

SR = 16000


def make_audio_mel(lib, sess, pcm_unit: np.ndarray) -> tuple[np.ndarray, int, int, int]:
    """Use the exact CPU frontend (tiny <1 ms C mel) to match streaming state identically."""
    # Replicate stream_encode's mel extraction by calling lib.audio_stream_encode with no encoding?
    # Simpler: reuse frozen stream_audio_ref_65s.npz mel arrays cycled identically across chunks,
    # keeping exact chunk-0/1/2+ trimming and KV progression!
    raise NotImplementedError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vis-pack", required=True)
    ap.add_argument("--vis-ref", required=True)
    ap.add_argument("--aud-weights", required=True)
    ap.add_argument("--aud-golden", required=True)
    ap.add_argument("--aud-stream-npz", required=True)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--vis-fps", type=float, default=1.0)
    ap.add_argument("--yield-layers", action="store_true", help="Yield to audio between vision encoder layers")
    ap.add_argument("--no-vision-run", action="store_true", help="Load vision idle only, measure audio alone")
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()

    # Load both contexts onto /dev/accel/accel0
    t_load = time.monotonic()
    aud = ma.XdnaAudioEncoder(args.aud_weights, kv_f16=True, precision_name="highest")
    vis = mv.MiniCpmXdnaVision(
        args.vis_pack, precision_name="highest", insert_after=6,
        npu_attn="gemm_only", npu_ln=False, npu_gelu=True, placement_name="shims", qkt_bf16=False,
    )
    if mv._CPU_LIB is not None:
        mv._CPU_LIB.vit_set_threads(4)
    load_s = time.monotonic() - t_load

    vrefs = mv.load_safetensors(args.vis_ref)
    pv = vrefs["pixel_values"]
    vh, vw = int(vrefs["tgt_sizes"][0, 0]), int(vrefs["tgt_sizes"][0, 1])

    ag = mar.SafetensorsMmap(args.aud_golden)
    mel0_g = np.ascontiguousarray(ag.array("mel0").astype(np.float32))
    mel1_g = np.ascontiguousarray(ag.array("mel1").astype(np.float32))
    st_npz = np.load(args.aud_stream_npz)
    mel_c01 = np.ascontiguousarray(st_npz["c01_mel"].astype(np.float32))
    mel_c02 = np.ascontiguousarray(st_npz["c02_mel"].astype(np.float32))

    # Cross-program switch sanity check (vision -> audio -> vision -> audio) vs golden!
    aud.clear_kv()
    o0_pre, _ = aud.encode_mel(mel0_g, 0, 0)
    vo_chk, _ = vis.forward(pv, vh, vw)
    aud.clear_kv()
    o0_post, _ = aud.encode_mel(mel0_g, 0, 0)
    aud_switch_exact = bool(np.array_equal(o0_pre, o0_post))
    aud_g_chk = mar.compare("audio_out0_after_vis_switch", o0_post, ag.array("audio_out0"))
    vis_g_chk = mv.compare("resampler_out", vo_chk["resampler_out"], vrefs["resampler_out"][0] if vrefs["resampler_out"].ndim == 3 else vrefs["resampler_out"])
    ag.close()
    print(f"p2-xdna-dual: loaded={load_s:.2f}s aud_switch_exact={aud_switch_exact} aud_cos={aud_g_chk['cosine']:.6f} vis_cos={vis_g_chk['cosine']:.6f}", flush=True)

    # Idle-vision audio-alone baseline (5 chunks)
    aud.clear_kv()
    idle_aud_ms = []
    for ci in range(5):
        m_in = mel_c01 if ci == 0 else mel_c02
        _, at = aud.encode_mel(m_in, 0 if ci == 0 else 1, 1)
        idle_aud_ms.append(at["total_ms"])
    print(f"p2-xdna-dual: audio_alone_with_vision_loaded_ms={[round(x,1) for x in idle_aud_ms]}", flush=True)
    print(f"pacing stream: duration={args.duration:.1f}s vis_fps={args.vis_fps:.2f} yield={args.yield_layers}", flush=True)

    # Fixed monotonic arrival schedule (never slows clock when behind!)
    n_aud = int(round(args.duration))
    vis_period = 1.0 / args.vis_fps if args.vis_fps > 0 else 1e9
    n_vis = 0 if args.no_vision_run else int(round(args.duration * args.vis_fps))

    aud.clear_kv()
    t0 = time.monotonic()
    aud_records: list[dict[str, Any]] = []
    vis_records: list[dict[str, Any]] = []
    vis_dropped_replaced = 0
    vis_pending: tuple[int, float] | None = None  # (frame_idx, release_t)
    next_aud_idx = 0
    next_vis_idx = 0

    def enqueue_arrivals(now_s: float) -> None:
        nonlocal next_vis_idx, vis_pending, vis_dropped_replaced
        while next_vis_idx < n_vis and next_vis_idx * vis_period <= now_s:
            rel = next_vis_idx * vis_period
            if vis_pending is not None:
                old_fi, old_rel = vis_pending
                vis_dropped_replaced += 1
                vis_records.append({
                    "frame": old_fi, "release_ms": old_rel * 1e3, "status": "dropped_replaced",
                    "start_ms": None, "done_ms": None, "exec_ms": None, "e2e_ms": None,
                    "age_at_use_ms": None, "late": True,
                })
            vis_pending = (next_vis_idx, rel)
            next_vis_idx += 1

    def run_audio_unit(ai: int) -> None:
        rel = ai * 1.0
        start_s = time.monotonic() - t0
        m_in = mel_c01 if ai % 30 == 0 else mel_c02
        pre = 0 if ai % 30 == 0 else 1
        ao, at = aud.encode_mel(m_in, pre, 1)
        done_s = time.monotonic() - t0
        e2e_ms = (done_s - rel) * 1e3
        aud_records.append({
            "unit": ai, "release_ms": rel * 1e3, "start_ms": start_s * 1e3, "done_ms": done_s * 1e3,
            "queue_wait_ms": (start_s - rel) * 1e3, "exec_ms": (done_s - start_s) * 1e3,
            "e2e_ms": e2e_ms, "late": e2e_ms > 1000.0, "status": "late" if e2e_ms > 1000.0 else "on_time",
            "npu_ms": at["npu_gemm_ms"], "copy_in_ms": at["copy_in_ms"], "copy_out_ms": at["copy_out_ms"],
            "digest_12": hashlib.blake2b(ao.tobytes(), digest_size=32).hexdigest()[:12],
        })

    def run_vision_with_yield(fi: int, rel: float) -> None:
        nonlocal next_aud_idx
        start_s = time.monotonic() - t0
        # Run vision stage-by-stage with optional audio-priority preemption between layers!
        if not args.yield_layers:
            outs, vst = vis.forward(pv, vh, vw)
            dig = hashlib.blake2b(outs["resampler_out"].astype(np.float32).tobytes(), digest_size=32).hexdigest()[:12]
        else:
            n = vh * vw
            m_tok = n // 4
            r_tok = m_tok // 4
            stats: dict[str, Any] = {"cpu_embed_ms": 0.0, "cpu_attn_ms": 0.0, "cpu_ln_ms": 0.0, "cpu_gelu_ms": 0.0, "npu_misc_ms": 0.0, "npu_ops": 0, "cpu_ops": 0}
            vis.gemm.npu_gemm_ms = 0.0; vis.gemm.npu_gemm_calls = 0; vis.gemm.copy_in_ms = 0.0; vis.gemm.copy_out_ms = 0.0
            vis.gelu_ms = 0.0; vis.gelu_calls = 0
            def maybe_preempt() -> None:
                nonlocal next_aud_idx
                now_s = time.monotonic() - t0
                enqueue_arrivals(now_s)
                while next_aud_idx < n_aud and next_aud_idx * 1.0 <= now_s:
                    run_audio_unit(next_aud_idx)
                    next_aud_idx += 1
                    now_s = time.monotonic() - t0
                    enqueue_arrivals(now_s)
            patches = mv.unpack_patches(pv, n, vis.patch).astype(np.float32)
            x = patches @ vis.patch_w.astype(np.float32).T + vis.patch_b[None, :]
            x = x + vis.pos_emb[mv.nearest_position_ids(vh, vw, vis.side)].astype(np.float32)
            for li in range(vis.insert_after + 1):
                maybe_preempt()
                x = vis._encoder_layer(x, li, 1152, True, stats)
            maybe_preempt()
            widx1 = mv.window_index_2x2(vh, vw)
            ln1 = vis._run_ln(x, vis.t["vpm.vit_merger.layer_norm1.weight"], vis.t["vpm.vit_merger.layer_norm1.bias"], "m.ln1", stats)
            qkv_m = vis.gemm.matmul(ln1[widx1].astype(mv.bfloat16), "m.qkv", vis.bias_f32["m.qkv"], 1152, 32, out_dt=np.float32, placement=vis.placement)
            att_m = mv.attn_cpu_f32(qkv_m, m_tok, 4, vis.nh, vis.hd)
            out_m = vis.gemm.matmul(att_m.astype(mv.bfloat16), "m.out", vis.bias_f32["m.out"], 1152, 32, out_dt=np.float32, placement=vis.placement)
            hw = x[widx1] + out_m
            patch_res = hw.reshape(m_tok, 4, vis.d).mean(axis=1)
            pre_m = vis._run_ln(hw.reshape(m_tok, 4 * vis.d), vis.t["vpm.vit_merger.pre_norm.weight"], vis.t["vpm.vit_merger.pre_norm.bias"], None, stats).astype(mv.bfloat16)
            mb1 = vis.bias_f32["m.l1"]
            h1 = np.concatenate([
                vis.gemm.matmul(pre_m[:256], "m.l1", mb1, 256, 64, out_dt=mv.bfloat16),
                vis.gemm.matmul(pre_m[256:], "m.l1", mb1, 128, 32, out_dt=np.float32),
            ], axis=0)
            h1b = mv.gelu_tanh_np(h1).astype(mv.bfloat16)
            x = (vis.gemm.matmul(h1b[:, :8640], "m.l2_a", vis.bias_f32["m.zero"], 512, 64, out_dt=mv.bfloat16)
                 + vis.gemm.matmul(h1b[:, 8640:], "m.l2_b", vis.merger_l2_b, 512, 64, out_dt=mv.bfloat16)
                 + patch_res)
            for li in range(vis.insert_after + 1, vis.depth):
                maybe_preempt()
                x = vis._encoder_layer(x, li, 384, False, stats)
            maybe_preempt()
            pln = mv.layernorm_cpu_f32(x, vis.t["vpm.post_layernorm.weight"], vis.t["vpm.post_layernorm.bias"], vis.eps)
            r_flat = pln[mv.window_index_2x2(vh // 2, vw // 2)].reshape(r_tok, 4 * vis.d)
            r_pre = vis._run_ln(r_flat, vis.t["resampler.mlp.0.pre_norm.weight"], vis.t["resampler.mlp.0.pre_norm.bias"], None, stats)
            r_h = mv.gelu_exact_np(vis.gemm.matmul(r_pre.astype(mv.bfloat16), "r.l1", vis.bias_f32["r.l1"], 128, 32, out_dt=np.float32))
            ro = vis.gemm.matmul(r_h.astype(mv.bfloat16), "r.l2", vis.bias_f32["r.l2"], 128, 32, out_dt=np.float32)
            dig = hashlib.blake2b(ro.astype(np.float32).tobytes(), digest_size=32).hexdigest()[:12]
        done_s = time.monotonic() - t0
        e2e_ms = (done_s - rel) * 1e3
        deadline_ms = vis_period * 1e3
        vis_records.append({
            "frame": fi, "release_ms": rel * 1e3, "start_ms": start_s * 1e3, "done_ms": done_s * 1e3,
            "exec_ms": (done_s - start_s) * 1e3, "e2e_ms": e2e_ms, "age_at_use_ms": e2e_ms,
            "late": e2e_ms > deadline_ms, "status": "late" if e2e_ms > deadline_ms else "on_time",
            "digest_12": dig,
        })

    while next_aud_idx < n_aud or vis_pending is not None or next_vis_idx < n_vis:
        now_s = time.monotonic() - t0
        enqueue_arrivals(now_s)
        # Strict audio priority!
        if next_aud_idx < n_aud and next_aud_idx * 1.0 <= now_s:
            run_audio_unit(next_aud_idx)
            next_aud_idx += 1
            continue
        if vis_pending is not None:
            fi, rel = vis_pending
            vis_pending = None
            run_vision_with_yield(fi, rel)
            continue
        next_wake = min(
            (next_aud_idx * 1.0) if next_aud_idx < n_aud else 1e9,
            (next_vis_idx * vis_period) if next_vis_idx < n_vis else 1e9,
        )
        if next_wake < 1e8 and next_wake > now_s:
            time.sleep(min(0.01, next_wake - now_s))

    def summarize(recs: list[dict[str, Any]], key: str = "e2e_ms") -> dict[str, Any]:
        vals = sorted(r[key] for r in recs if r[key] is not None)
        late = sum(1 for r in recs if r["late"])
        on_time = sum(1 for r in recs if r["status"] == "on_time")
        comp_late = sum(1 for r in recs if r["status"] == "late")
        rep = sum(1 for r in recs if r["status"] == "dropped_replaced")
        return {
            "scheduled": len(recs), "on_time": on_time, "completed_late": comp_late,
            "dropped_replaced": rep, "late_total": late,
            "p50_ms": vals[len(vals)//2] if vals else None,
            "p95_ms": vals[min(len(vals)-1, int(len(vals)*0.95))] if vals else None,
            "max_ms": vals[-1] if vals else None,
        }

    out = {
        "mode": "xdna_dual_shared_ctx",
        "yield_layers": args.yield_layers,
        "vis_fps": args.vis_fps,
        "duration_s": args.duration,
        "load_s": load_s,
        "aud_switch_exact": aud_switch_exact,
        "aud_golden_check": aud_g_chk,
        "vis_golden_check": vis_g_chk,
        "audio_idle_with_vision_loaded_ms": idle_aud_ms,
        "audio_summary": summarize(aud_records),
        "vision_summary": summarize(vis_records),
        "audio_records": aud_records,
        "vision_records": vis_records,
    }
    Path(args.json_out).write_text(json.dumps(out, indent=2))
    print(f"stream done: AUD={out['audio_summary']} VIS={out['vision_summary']}", flush=True)


if __name__ == "__main__":
    main()
