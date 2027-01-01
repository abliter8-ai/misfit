#!/usr/bin/env python3
"""Phase 2 pairing matrix orchestrator (HX 370 ONLY, separate dir, P2- prefixed trial IDs).

Screens and compares streaming audio + vision pairings concurrently with the CR-655 Qwen3.5-2B
HIP `misfit-server` on loopback port 18741:
  P2-L : Audio Off     + Vision Off               (LLM baseline bracket)
  P2-H : Audio CPU 4T  + Vision HIP 1 fps         (practical control)
  P2-V : Audio CPU 4T  + Vision XDNA gemm 1 fps   (host competition test)
  P2-A : Audio XDNA 2  + Vision HIP 1 fps         (protect audio; GPU shares vision+LLM)
  P2-D : Audio XDNA 2  + Vision XDNA gemm 1 fps   (shared NPU, audio-priority yield)
  P2-G : Audio HIP     + Vision HIP 1 fps         (both encoders on GPU)
  P2-R : Audio XDNA 2  + Vision XDNA gemm 0.5 fps (explicit reduced-cadence fallback; out of 1 fps rank)
  P2-RA: Audio XDNA 2  + Vision HIP 0.5 fps       (reduced-cadence GPU vision fallback)

Reuses the exact CR-655 prompt pair, SSE streaming ITL/TTFT tracker, and 2 Hz telemetry sampler
from `tools/bench/hx370_vision_contention.py`. Saves a machine-readable manifest and one trace
row per scheduled unit (including late/dropped/replaced).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hx370_vision_contention as p1

import os

TOOLS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS_DIR / "audio"))
SR = 16000
OUT_DIM = 2048

BASE = Path(os.environ.get("MISFIT_HX370_BASE", str(Path.cwd())))
BASE_STR = str(BASE)
AD = TOOLS_DIR / "audio"
AS = Path(os.environ.get("MISFIT_MINICPM_ASSETS", str(BASE / "assets/minicpm-o-55")))
PY_NPU = os.environ.get("MISFIT_NPU_PYTHON", str(BASE / "npu-venv/bin/python3"))
CONTAINER_WORK_ROOT = os.environ.get("MISFIT_CONTAINER_WORK_ROOT", "/work")
HIP_BIN = os.environ.get("MISFIT_MINICPM_VIT_HIP_BIN", f"{CONTAINER_WORK_ROOT}/build/hip/release/minicpm-vit")


def run_cpu_audio_worker(duration_s: float, threads: int, t_start: float, out_list: list[dict[str, Any]], stop_ev: threading.Event) -> None:
    import minicpm_audio_runner as mar
    st = mar.SafetensorsMmap(str(AS / "audio_hf_bf16.safetensors"))
    lib = mar.load_audio_lib(str(AD / "libminicpm_audio_cpu.so"))
    model = lib.audio_model_create(threads, 1)
    mar.bind_weights(lib, model, st)
    sess = lib.audio_session_create(model)
    pcm = np.fromfile(str(AS / "audio_fixtures/session_a_65p5s_16k_f32.pcm"), dtype=np.float32)
    n_avail = pcm.size // SR
    n_units = int(round(duration_s))
    ms = (ctypes.c_double * 7)()
    tr = (ctypes.c_int * 14)()

    for ui in range(n_units):
        if stop_ev.is_set():
            break
        rel = ui * 1.0
        now = time.monotonic() - t_start
        if rel > now:
            time.sleep(rel - now)
        start_s = time.monotonic() - t_start
        unit_pcm = np.ascontiguousarray(pcm[(ui % n_avail) * SR : ((ui % n_avail) + 1) * SR])
        out_p = np.zeros((10, OUT_DIM), dtype=np.float32)
        n_out = lib.audio_stream_encode(
            model, sess,
            unit_pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), unit_pcm.size,
            out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None, None, None, None, None, None, None, None, None, ms,
        )
        done_s = time.monotonic() - t_start
        lib.audio_session_get_trace(sess, tr)
        e2e_ms = (done_s - rel) * 1e3
        ok = (n_out == 10) and bool(np.all(np.isfinite(out_p)))
        out_list.append({
            "unit": ui, "release_ms": rel * 1e3, "start_ms": start_s * 1e3, "done_ms": done_s * 1e3,
            "queue_wait_ms": (start_s - rel) * 1e3, "exec_ms": (done_s - start_s) * 1e3,
            "e2e_ms": e2e_ms, "late": e2e_ms > 1000.0,
            "status": ("failed" if not ok else ("late" if e2e_ms > 1000.0 else "on_time")),
            "kv_after": int(tr[10]), "digest_12": hashlib.blake2b(out_p.tobytes(), digest_size=32).hexdigest()[:12],
        })
    lib.audio_session_destroy(sess)
    lib.audio_model_destroy(model)
    st.close()


def run_audio_subproc(backend: str, duration_s: float, out_json: Path) -> subprocess.Popen:
    if backend == "xdna":
        script = f"""
import ctypes, hashlib, json, sys, time, numpy as np
sys.path.insert(0, "{AD}")
import minicpm_audio_xdna as ma
eng = ma.XdnaAudioEncoder("{AS}/audio_hf_bf16.safetensors", kv_f16=True, precision_name="highest")
ref = np.load("{AS}/audio_fixtures/stream_audio_ref_65s.npz")
m0 = np.ascontiguousarray(ref["c01_mel"].astype(np.float32))
m1 = np.ascontiguousarray(ref["c02_mel"].astype(np.float32))
# warm
eng.clear_kv(); eng.encode_mel(m0, 0, 1)
eng.clear_kv()
print("audio ready:", flush=True)
t0 = time.monotonic()
recs = []
n = int(round({duration_s}))
for ui in range(n):
    rel = ui * 1.0
    now = time.monotonic() - t0
    if rel > now: time.sleep(rel - now)
    st_s = time.monotonic() - t0
    ao, at = eng.encode_mel(m0 if ui % 30 == 0 else m1, 0 if ui % 30 == 0 else 1, 1)
    dn_s = time.monotonic() - t0
    e2e = (dn_s - rel) * 1e3
    recs.append({{
        "unit": ui, "release_ms": rel*1e3, "start_ms": st_s*1e3, "done_ms": dn_s*1e3,
        "queue_wait_ms": (st_s-rel)*1e3, "exec_ms": (dn_s-st_s)*1e3, "e2e_ms": e2e,
        "late": e2e > 1000.0, "status": "late" if e2e > 1000.0 else "on_time",
        "npu_ms": at["npu_gemm_ms"], "kv_after": eng.kv_len,
        "digest_12": hashlib.blake2b(ao.tobytes(), digest_size=32).hexdigest()[:12],
    }})
open("{out_json}", "w").write(json.dumps(recs, indent=2))
print("audio done:", len(recs), "late=", sum(1 for r in recs if r["late"]), flush=True)
"""
        return subprocess.Popen(
            ["env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=4", "OMP_WAIT_POLICY=ACTIVE", PY_NPU, "-u", "-c", script],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
    elif backend == "hip":
        out_cont = str(out_json).replace(BASE_STR, CONTAINER_WORK_ROOT)
        ad_cont = str(AD).replace(BASE_STR, CONTAINER_WORK_ROOT)
        as_cont = str(AS).replace(BASE_STR, CONTAINER_WORK_ROOT)
        py_cont = os.environ.get("MISFIT_CONTAINER_PYTHON", "python3")
        site_cont = os.environ.get("MISFIT_CONTAINER_SITE_PACKAGES", "")
        pp_cmd = f'export PYTHONPATH="{site_cont}"; ' if site_cont else ""
        inner = (
            'export LD_LIBRARY_PATH="${RUST_LD:-}:${LD_LIBRARY_PATH:-}"; '
            f"{pp_cmd}"
            f'"{py_cont}" -u {ad_cont}/hip_audio_stream.py '
            f'--hip-so {ad_cont}/libminicpm_audio_hip.so '
            f'--weights {as_cont}/audio_hf_bf16.safetensors '
            f'--stream-npz {as_cont}/audio_fixtures/stream_audio_ref_65s.npz '
            f'--duration {duration_s:.1f} --json-out {out_cont}'
        )
        return subprocess.Popen(
            ["env", "CONT_MEM=6g", "CONT_CPUS=2", str(BASE / "run_hip_container.sh"), inner],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
    raise ValueError(backend)


def summarize_units(recs: list[dict[str, Any]], key: str = "e2e_ms") -> dict[str, Any]:
    if not recs:
        return {"scheduled": 0, "on_time": 0, "completed_late": 0, "dropped_replaced": 0, "failed": 0, "late_total": 0}
    vals = sorted(r[key] for r in recs if r.get(key) is not None)
    streak = 0; max_streak = 0
    for r in recs:
        if r.get("late"):
            streak += 1; max_streak = max(max_streak, streak)
        else:
            streak = 0
    return {
        "scheduled": len(recs),
        "on_time": sum(1 for r in recs if r.get("status") == "on_time"),
        "completed_late": sum(1 for r in recs if r.get("status") == "late"),
        "dropped_replaced": sum(1 for r in recs if r.get("status") == "dropped_replaced"),
        "failed": sum(1 for r in recs if r.get("status") == "failed"),
        "late_total": sum(1 for r in recs if r.get("late")),
        "max_late_streak": max_streak,
        "p50_ms": vals[len(vals) // 2] if vals else None,
        "p95_ms": vals[min(len(vals) - 1, int(len(vals) * 0.95))] if vals else None,
        "max_ms": vals[-1] if vals else None,
    }


def wait_ready(proc: subprocess.Popen, marker: str) -> None:
    assert proc.stdout is not None
    for line in proc.stdout:
        if marker in line:
            return
        if proc.poll() is not None:
            print(f"  [early exit] {line.strip()}", flush=True)
            return


def normalize_vis_frames(vis_json: Path, fps: float) -> list[dict[str, Any]]:
    if not vis_json.is_file():
        return []
    d = json.loads(vis_json.read_text())
    st = d.get("stream") or {}
    period_ms = 1000.0 / fps
    out = []
    for f in st.get("frames", []):
        e2e = float(f.get("e2e_from_due_ms", f.get("e2e_ms", 0.0)))
        late = bool(f.get("late_or_dropped", e2e > period_ms))
        out.append({
            "frame": f["frame"], "release_ms": f.get("due_ms", f.get("release_ms", 0.0)),
            "exec_ms": f["exec_ms"], "e2e_ms": e2e, "age_at_use_ms": e2e,
            "late": late, "status": "late" if late else "on_time",
            "digest_12": str(f.get("blake3_16", f.get("digest_16", "")))[:12],
        })
    return out


def compute_joined(aud_recs: list[dict[str, Any]], vis_recs: list[dict[str, Any]], vis_fps: float) -> dict[str, Any]:
    if not aud_recs or not vis_recs:
        return {}
    # For each 1-s audio unit u, pair with newest vision frame whose release <= u*1000 ms.
    vis_by_rel = sorted([v for v in vis_recs if v.get("e2e_ms") is not None], key=lambda x: x["release_ms"])
    joined = []
    for a in aud_recs:
        rel = a["release_ms"]
        cands = [v for v in vis_by_rel if v["release_ms"] <= rel + 1.0]
        if not cands:
            continue
        v = cands[-1]
        v_done = v["release_ms"] + v["e2e_ms"]
        a_done = rel + a["e2e_ms"]
        j_done = max(a_done, v_done)
        budget_left = (rel + 1000.0) - j_done
        joined.append({
            "unit": a["unit"], "aud_e2e_ms": a["e2e_ms"], "vis_e2e_ms": v["e2e_ms"],
            "vis_age_at_use_ms": j_done - v["release_ms"],
            "joined_ready_ms": j_done - rel, "budget_left_ms": budget_left,
        })
    if not joined:
        return {}
    jr = sorted(x["joined_ready_ms"] for x in joined)
    bl = sorted(x["budget_left_ms"] for x in joined)
    return {
        "units": len(joined),
        "joined_p50_ms": jr[len(jr) // 2], "joined_p95_ms": jr[min(len(jr) - 1, int(len(jr) * 0.95))], "joined_max_ms": jr[-1],
        "budget_left_p50_ms": bl[len(bl) // 2], "budget_left_min_ms": bl[0],
        "units_joined_over_1000ms": sum(1 for x in joined if x["joined_ready_ms"] > 1000.0),
    }


CONFIGS = {
    "P2-L":  {"aud": "off",  "vis": "off",       "fps": 0.0},
    "P2-H":  {"aud": "cpu",  "vis": "hip",       "fps": 1.0},
    "P2-V":  {"aud": "cpu",  "vis": "xdna_gemm", "fps": 1.0},
    "P2-A":  {"aud": "xdna", "vis": "hip",       "fps": 1.0},
    "P2-D":  {"aud": "xdna_dual", "vis": "xdna_dual", "fps": 1.0},
    "P2-G":  {"aud": "hip",  "vis": "hip",       "fps": 1.0},
    "P2-R":  {"aud": "xdna_dual", "vis": "xdna_dual", "fps": 0.5},
    "P2-RA": {"aud": "xdna", "vis": "hip",       "fps": 0.5},
}


def run_one_trial(label: str, port: int, duration_s: float, out_dir: Path, run_tag: str) -> dict[str, Any]:
    cfg = CONFIGS[label]
    print(f"\n=== {run_tag} ({label}: aud={cfg['aud']} vis={cfg['vis']} fps={cfg['fps']}) {duration_s:.0f}s ===", flush=True)
    short_msgs, prefill_msgs = p1.build_prompt_pair()
    sampler = p1.TelemetrySampler(0.5)
    sampler.start()

    aud_proc = None
    vis_proc = None
    cpu_th = None
    stop_ev = threading.Event()
    cpu_aud_recs: list[dict[str, Any]] = []
    aud_json = out_dir / f"{run_tag}_aud.json"
    vis_json = out_dir / f"{run_tag}_vis.json"

    if cfg["aud"] == "xdna_dual":
        cmd = [
            "env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=4", "OMP_WAIT_POLICY=ACTIVE",
            PY_NPU, "-u", str(TOOLS_DIR / "bench/p2_xdna_dual.py"),
            "--vis-pack", str(AS / "vision.faf"),
            "--vis-ref", str(AS / "golden_vision_ref.safetensors"),
            "--aud-weights", str(AS / "audio_hf_bf16.safetensors"),
            "--aud-golden", str(AS / "golden_audio_ref.safetensors"),
            "--aud-stream-npz", str(AS / "audio_fixtures/stream_audio_ref_65s.npz"),
            "--duration", f"{duration_s:.1f}",
            "--vis-fps", f"{cfg['fps']:.2f}",
            "--yield-layers",
            "--json-out", str(vis_json),
        ]
        vis_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        wait_ready(vis_proc, "pacing stream:")
    else:
        if cfg["vis"] == "hip":
            as_cont = str(AS).replace(BASE_STR, CONTAINER_WORK_ROOT)
            vj_cont = str(vis_json).replace(BASE_STR, CONTAINER_WORK_ROOT)
            cmd = [
                "env", "CONT_MEM=8g", "CONT_CPUS=4", str(BASE / "run_hip_container.sh"),
                f"stdbuf -oL {HIP_BIN} --pack {as_cont}/vision.faf "
                f"--ref {as_cont}/golden_vision_ref.safetensors --backend hip --insert-after 6 "
                f"--fps {cfg['fps']:.2f} --seconds {duration_s:.1f} --json-out {vj_cont}",
            ]
            vis_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            wait_ready(vis_proc, "pacing stream:")
        elif cfg["vis"] == "xdna_gemm":
            cmd = [
                "env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=4", "OMP_WAIT_POLICY=ACTIVE",
                PY_NPU, "-u", str(TOOLS_DIR / "xdna/minicpm_vit_xdna.py"),
                "--pack", str(AS / "vision.faf"), "--ref", str(AS / "golden_vision_ref.safetensors"),
                "--insert-after", "6", "--precision", "highest", "--npu-attn", "gemm_only",
                "--placement", "shims", "--cpu-threads", "4", "--repeat", "1",
                "--fps", f"{cfg['fps']:.2f}", "--seconds", f"{duration_s:.1f}", "--json-out", str(vis_json),
            ]
            vis_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            wait_ready(vis_proc, "pacing stream:")

        if cfg["aud"] in ("xdna", "hip"):
            aud_proc = run_audio_subproc(cfg["aud"], duration_s, aud_json)
            wait_ready(aud_proc, "audio ready:")
        elif cfg["aud"] == "cpu":
            t_aud_start = time.monotonic()
            cpu_th = threading.Thread(target=run_cpu_audio_worker, args=(duration_s, 4, t_aud_start, cpu_aud_recs, stop_ev))
            cpu_th.start()

    llm_reqs: list[dict[str, Any]] = []
    t_llm0 = time.monotonic()
    p1.run_llm_load(port, duration_s, short_msgs, prefill_msgs, llm_reqs)
    t_llm1 = time.monotonic()

    if cpu_th is not None:
        cpu_th.join(timeout=60)
    if aud_proc is not None:
        assert aud_proc.stdout is not None
        _ = aud_proc.stdout.read()
        aud_proc.wait(timeout=90)
    if vis_proc is not None:
        assert vis_proc.stdout is not None
        _ = vis_proc.stdout.read()
        vis_proc.wait(timeout=120)
    samples = sampler.stop()

    if cfg["aud"] == "xdna_dual" and vis_json.is_file():
        dd = json.loads(vis_json.read_text())
        aud_recs = dd["audio_records"]
        vis_recs = dd["vision_records"]
    else:
        aud_recs = cpu_aud_recs if cfg["aud"] == "cpu" else (json.loads(aud_json.read_text()) if aud_json.is_file() else [])
        vis_recs = normalize_vis_frames(vis_json, cfg["fps"]) if cfg["vis"] != "off" else []

    aud_sum = summarize_units(aud_recs)
    vis_sum = summarize_units(vis_recs)
    llm_sum = p1.summarize_llm(llm_reqs)
    sys_sum = p1.summarize_telemetry(samples)
    joined = compute_joined(aud_recs, vis_recs, cfg["fps"]) if cfg["aud"] != "off" and cfg["vis"] != "off" else {}

    res = {
        "run_tag": run_tag, "config_id": label, "config": cfg, "duration_s": duration_s,
        "overlap_start_mono": t_llm0, "overlap_end_mono": t_llm1,
        "llm": llm_sum, "sys": sys_sum, "audio": aud_sum, "vision": vis_sum, "joined": joined,
        "audio_records": aud_recs, "vision_records": vis_recs, "llm_requests": llm_reqs,
    }
    (out_dir / f"{run_tag}.json").write_text(json.dumps(res, indent=2))
    print(f"  LLM: agg={llm_sum['decode_agg_tps']:.2f} tg={llm_sum['server_tg_tps_median']:.2f} itl_p95={llm_sum['itl_p95_ms']:.1f}ms itl_max={llm_sum['itl_max_ms']:.1f}ms >100={llm_sum['itl_gt_100ms']} ttft_p={llm_sum['ttft_prefill_p50_ms']:.0f}ms", flush=True)
    print(f"  SYS: gpu={sys_sum.get('gpu_busy_mean',0):.1f}% gtt={sys_sum.get('gtt_max_mib',0):.0f}MiB avail_min={sys_sum.get('mem_avail_min_gib',0):.2f}GiB swap_d={sys_sum.get('swap_delta_mib',0):.1f}MiB Tgpu={sys_sum.get('gpu_temp_max_c')} Tcpu={sys_sum.get('cpu_temp_max_c')}", flush=True)
    if aud_recs:
        print(f"  AUD: on={aud_sum['on_time']}/{aud_sum['scheduled']} late={aud_sum['late_total']} p50={aud_sum['p50_ms']:.1f} p95={aud_sum['p95_ms']:.1f} max={aud_sum['max_ms']:.1f}ms", flush=True)
    if vis_recs:
        print(f"  VIS: on={vis_sum['on_time']}/{vis_sum['scheduled']} late={vis_sum['late_total']} drop={vis_sum['dropped_replaced']} p50={vis_sum['p50_ms']} p95={vis_sum['p95_ms']} max={vis_sum['max_ms']}ms", flush=True)
    if joined:
        print(f"  JOIN: p50={joined['joined_p50_ms']:.1f} p95={joined['joined_p95_ms']:.1f} max={joined['joined_max_ms']:.1f}ms >1s={joined['units_joined_over_1000ms']}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18741)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq", required=True, help="Comma-separated labels (e.g. P2-L,P2-H,P2-A,P2-G,P2-V,P2-D,P2-R,P2-L)")
    ap.add_argument("--tag-prefix", default="s")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    short_msgs, _ = p1.build_prompt_pair()
    print("warming LLM...", flush=True)
    p1.stream_chat_once(args.port, short_msgs, 32)

    summaries = []
    for idx, label in enumerate([x.strip() for x in args.seq.split(",") if x.strip()]):
        tag = f"{args.tag_prefix}{idx:02d}_{label}"
        r = run_one_trial(label, args.port, args.duration, out_dir, tag)
        summaries.append({k: r[k] for k in ("run_tag", "config_id", "llm", "sys", "audio", "vision", "joined")})
    (out_dir / f"{args.tag_prefix}_summary.json").write_text(json.dumps(summaries, indent=2))
    print("\n=== MATRIX DONE ===", flush=True)


if __name__ == "__main__":
    main()
