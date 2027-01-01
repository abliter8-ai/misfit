#!/usr/bin/env python3
"""Paired 60-second GPU-contention benchmark for MiniCPM-o 5.5 vision on HX 370 (Section 3).

Runs against the CR-655 Qwen3.5-2B HIP `misfit-server` on loopback (streaming SSE to capture
exact TTFT, per-token inter-token gaps, prefill/decode throughput, and overlap on a shared
monotonic timeline), sampling GPU busy %, GTT, VRAM, MemAvailable, SwapUsed, and CPU/GPU temps
at 2 Hz.

Order: warm both vision paths + LLM, then run A (LLM alone), then 3 counterbalanced paired
60 s trials alternating B (HIP vision 1 fps) and C (XDNA 2 vision 1 fps): B1, C1, C2, B2, B3, C3.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


def read_int(path: str) -> int | None:
    try:
        return int(Path(path).read_text().strip())
    except Exception:
        return None


def read_meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if parts[0] in ("MemAvailable:", "SwapTotal:", "SwapFree:", "MemTotal:"):
            out[parts[0].rstrip(":")] = int(parts[1]) * 1024
    if "SwapTotal" in out and "SwapFree" in out:
        out["SwapUsed"] = out["SwapTotal"] - out["SwapFree"]
    return out


def find_gpu_busy_path() -> str | None:
    for p in sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent")):
        return p
    return None


def find_hwmon_temps() -> dict[str, str]:
    found: dict[str, str] = {}
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        name_p = Path(d) / "name"
        if not name_p.is_file():
            continue
        nm = name_p.read_text().strip()
        if nm in ("amdgpu", "k10temp"):
            t1 = Path(d) / "temp1_input"
            if t1.is_file():
                found[nm] = str(t1)
    return found


class TelemetrySampler:
    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self.stop_ev = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self.busy_p = find_gpu_busy_path()
        self.temps = find_hwmon_temps()
        self.gtt_p = "/sys/class/drm/card0/device/mem_info_gtt_used"
        self.vram_p = "/sys/class/drm/card0/device/mem_info_vram_used"
        self._th = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._th.start()

    def stop(self) -> list[dict[str, Any]]:
        self.stop_ev.set()
        self._th.join(timeout=5)
        return self.samples

    def _run(self) -> None:
        while not self.stop_ev.is_set():
            t = time.monotonic()
            mi = read_meminfo()
            s: dict[str, Any] = {
                "t": t,
                "gpu_busy": read_int(self.busy_p) if self.busy_p else None,
                "gtt_used_mib": (read_int(self.gtt_p) or 0) / (1024 * 1024),
                "vram_used_mib": (read_int(self.vram_p) or 0) / (1024 * 1024),
                "mem_avail_gib": mi.get("MemAvailable", 0) / (1024 ** 3),
                "swap_used_mib": mi.get("SwapUsed", 0) / (1024 * 1024),
            }
            for nm, tp in self.temps.items():
                v = read_int(tp)
                s[f"{nm}_c"] = (v / 1000.0) if v is not None else None
            self.samples.append(s)
            self.stop_ev.wait(self.interval_s)


def build_prompt_pair() -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    short_msgs = [
        {
            "role": "user",
            "content": "Write a concise Python implementation of an LRU cache using OrderedDict with get, put, and clear methods, plus brief docstrings and one usage example.",
        }
    ]
    filler = [
        f"Log line {i:04d}: node=hx370 subsystem=vision status=ok latency_ms={(i * 17) % 97} queue_depth={i % 3}."
        for i in range(1, 105)
    ]
    prefill_msgs = [
        {
            "role": "user",
            "content": (
                "Summarize the key patterns across the following telemetry excerpt in 6 concise bullet points, "
                "focusing on queue depth and latency distribution:\n\n" + "\n".join(filler)
            ),
        }
    ]
    return short_msgs, prefill_msgs


def stream_chat_once(port: int, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = json.dumps({
        "model": "local",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    first_tok_t = None
    tok_times: list[float] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    chunks_text = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if "usage" in d and d["usage"]:
                usage = d["usage"]
            if "timings" in d and d["timings"]:
                timings = d["timings"]
            choices = d.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if txt:
                    now = time.monotonic()
                    if first_tok_t is None:
                        first_tok_t = now
                    tok_times.append(now)
                    chunks_text += 1
    t_end = time.monotonic()
    itls_ms = [(tok_times[i] - tok_times[i - 1]) * 1e3 for i in range(1, len(tok_times))]
    return {
        "start_t": t0,
        "first_tok_t": first_tok_t,
        "end_t": t_end,
        "wall_ms": (t_end - t0) * 1e3,
        "ttft_ms": ((first_tok_t - t0) * 1e3) if first_tok_t else None,
        "chunks": chunks_text,
        "itls_ms": itls_ms,
        "usage": usage,
        "timings": timings,
    }


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def summarize_llm(reqs: list[dict[str, Any]]) -> dict[str, Any]:
    all_itls: list[float] = []
    ttfts_short: list[float] = []
    ttfts_prefill: list[float] = []
    pp_tps: list[float] = []
    tg_tps: list[float] = []
    total_comp = 0
    total_decode_s = 0.0
    for r in reqs:
        all_itls.extend(r["itls_ms"])
        tm = r.get("timings") or {}
        if tm.get("prompt_per_second"):
            pp_tps.append(float(tm["prompt_per_second"]))
        if tm.get("predicted_per_second"):
            tg_tps.append(float(tm["predicted_per_second"]))
        u = r.get("usage") or {}
        ct = int(u.get("completion_tokens") or 0)
        total_comp += ct
        if r["first_tok_t"] is not None:
            total_decode_s += max(0.0, r["end_t"] - r["first_tok_t"])
        if r["kind"] == "short" and r["ttft_ms"] is not None:
            ttfts_short.append(r["ttft_ms"])
        elif r["kind"] == "prefill" and r["ttft_ms"] is not None:
            ttfts_prefill.append(r["ttft_ms"])
    return {
        "n_requests": len(reqs),
        "n_short": sum(1 for r in reqs if r["kind"] == "short"),
        "n_prefill": sum(1 for r in reqs if r["kind"] == "prefill"),
        "completion_tokens": total_comp,
        "decode_agg_tps": (total_comp / total_decode_s) if total_decode_s > 0 else 0.0,
        "server_tg_tps_median": pct(tg_tps, 0.5),
        "server_pp_tps_median": pct(pp_tps, 0.5),
        "ttft_short_p50_ms": pct(ttfts_short, 0.5),
        "ttft_short_max_ms": max(ttfts_short) if ttfts_short else None,
        "ttft_prefill_p50_ms": pct(ttfts_prefill, 0.5),
        "ttft_prefill_max_ms": max(ttfts_prefill) if ttfts_prefill else None,
        "itl_count": len(all_itls),
        "itl_p50_ms": pct(all_itls, 0.5),
        "itl_p95_ms": pct(all_itls, 0.95),
        "itl_p99_ms": pct(all_itls, 0.99),
        "itl_max_ms": max(all_itls) if all_itls else None,
        "itl_gt_100ms": sum(1 for x in all_itls if x > 100.0),
        "itl_gt_250ms": sum(1 for x in all_itls if x > 250.0),
        "itl_gt_500ms": sum(1 for x in all_itls if x > 500.0),
    }


def summarize_telemetry(samples: list[dict[str, Any]]) -> dict[str, Any]:
    if not samples:
        return {}
    swaps = [s["swap_used_mib"] for s in samples]
    busys = [s["gpu_busy"] for s in samples if s["gpu_busy"] is not None]
    gtts = [s["gtt_used_mib"] for s in samples]
    avails = [s["mem_avail_gib"] for s in samples]
    gpu_ts = [s["amdgpu_c"] for s in samples if s.get("amdgpu_c") is not None]
    cpu_ts = [s["k10temp_c"] for s in samples if s.get("k10temp_c") is not None]
    return {
        "n_samples": len(samples),
        "gpu_busy_mean": (sum(busys) / len(busys)) if busys else None,
        "gpu_busy_max": max(busys) if busys else None,
        "gtt_min_mib": min(gtts),
        "gtt_max_mib": max(gtts),
        "mem_avail_min_gib": min(avails),
        "swap_start_mib": swaps[0],
        "swap_max_mib": max(swaps),
        "swap_delta_mib": max(swaps) - swaps[0],
        "gpu_temp_max_c": max(gpu_ts) if gpu_ts else None,
        "cpu_temp_max_c": max(cpu_ts) if cpu_ts else None,
    }


def run_llm_load(port: int, duration_s: float, short_msgs: list[dict[str, str]], prefill_msgs: list[dict[str, str]], out_list: list[dict[str, Any]]) -> None:
    t_end = time.monotonic() + duration_s
    idx = 0
    while time.monotonic() < t_end:
        # Alternate 3 short decode-heavy requests with 1 ~2.2K prefill+decode request.
        is_prefill = (idx % 4 == 3)
        msgs = prefill_msgs if is_prefill else short_msgs
        max_toks = 96 if is_prefill else 192
        try:
            r = stream_chat_once(port, msgs, max_toks)
            r["kind"] = "prefill" if is_prefill else "short"
            r["idx"] = idx
            out_list.append(r)
        except Exception as e:
            out_list.append({"kind": "error", "idx": idx, "error": str(e), "start_t": time.monotonic(), "end_t": time.monotonic(), "first_tok_t": None, "itls_ms": [], "ttft_ms": None})
        idx += 1


def run_trial(label: str, port: int, duration_s: float, vision_cmd: list[str] | None, vision_json: str | None, out_dir: Path) -> dict[str, Any]:
    short_msgs, prefill_msgs = build_prompt_pair()
    print(f"\n=== TRIAL {label} ({duration_s:.0f}s) ===", flush=True)
    sampler = TelemetrySampler(0.5)
    sampler.start()
    llm_reqs: list[dict[str, Any]] = []
    t_trial_start = time.monotonic()
    v_proc = None
    v_start_t = None
    v_end_t = None
    if vision_cmd:
        v_start_t = time.monotonic()
        v_proc = subprocess.Popen(vision_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        # Wait until vision process finishes warmup and enters "pacing stream:" so overlap covers active 1-fps stream!
        assert v_proc.stdout is not None
        for line in v_proc.stdout:
            if "pacing stream:" in line:
                print(f"  [vision ready] {line.strip()}", flush=True)
                break
            if v_proc.poll() is not None:
                print(f"  [vision exited early] {line.strip()}", flush=True)
                break
    t_overlap_start = time.monotonic()
    run_llm_load(port, duration_s, short_msgs, prefill_msgs, llm_reqs)
    t_overlap_end = time.monotonic()
    v_log_tail = ""
    if v_proc is not None:
        assert v_proc.stdout is not None
        rest = v_proc.stdout.read()
        v_proc.wait(timeout=60)
        v_end_t = time.monotonic()
        v_log_tail = rest[-1000:]
    samples = sampler.stop()

    vision_data = None
    if vision_json and Path(vision_json).is_file():
        vision_data = json.loads(Path(vision_json).read_text())

    res = {
        "label": label,
        "duration_target_s": duration_s,
        "trial_start_mono": t_trial_start,
        "overlap_start_mono": t_overlap_start,
        "overlap_end_mono": t_overlap_end,
        "vision_start_mono": v_start_t,
        "vision_end_mono": v_end_t,
        "vision_rc": v_proc.returncode if v_proc else None,
        "vision_log_tail": v_log_tail,
        "llm_summary": summarize_llm(llm_reqs),
        "telemetry_summary": summarize_telemetry(samples),
        "vision_stream": vision_data.get("stream") if vision_data else None,
        "vision_checkpoints": vision_data.get("checkpoints") if vision_data else None,
        "llm_requests": llm_reqs,
        "telemetry_samples": samples,
    }
    (out_dir / f"trial_{label}.json").write_text(json.dumps(res, indent=2))
    ls = res["llm_summary"]
    ts = res["telemetry_summary"]
    vs = res["vision_stream"]
    print(
        f"  LLM: reqs={ls['n_requests']} decode_agg={ls['decode_agg_tps']:.2f} tg_med={ls['server_tg_tps_median']} "
        f"pp_med={ls['server_pp_tps_median']} ttft_s={ls['ttft_short_p50_ms']} ttft_p={ls['ttft_prefill_p50_ms']} "
        f"itl_p95={ls['itl_p95_ms']} itl_max={ls['itl_max_ms']} >100ms={ls['itl_gt_100ms']} >250ms={ls['itl_gt_250ms']}",
        flush=True,
    )
    print(
        f"  SYS: gpu_busy={ts.get('gpu_busy_mean'):.1f}% gtt_max={ts.get('gtt_max_mib'):.1f}MiB "
        f"avail_min={ts.get('mem_avail_min_gib'):.2f}GiB swap_d={ts.get('swap_delta_mib'):.1f}MiB "
        f"gpu_t={ts.get('gpu_temp_max_c')} cpu_t={ts.get('cpu_temp_max_c')}",
        flush=True,
    )
    if vs:
        print(
            f"  VIS: frames={vs['total_frames']} late={vs['late_or_dropped']} "
            f"p50={vs['e2e_p50_ms']:.1f}ms p95={vs['e2e_p95_ms']:.1f}ms max={vs['e2e_max_ms']:.1f}ms",
            flush=True,
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18741)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--xdna-script", required=True)
    ap.add_argument("--xdna-python", required=True)
    ap.add_argument("--xdna-args", default="--precision highest --npu-attn full")
    ap.add_argument("--hip-bin", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--container-runner", required=True, help="Path to ROCm HIP container runner script")
    ap.add_argument("--host-work-root", default=os.environ.get("MISFIT_HX370_BASE", ""), help="Host path bound to --container-work-root")
    ap.add_argument("--container-work-root", default=os.environ.get("MISFIT_CONTAINER_WORK_ROOT", "/work"))
    ap.add_argument("--only", default="A,B1,C1,C2,B2,B3,C3")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = [x.strip() for x in args.only.split(",") if x.strip()]

    # Warm LLM once
    short_msgs, _ = build_prompt_pair()
    print("warming LLM...", flush=True)
    stream_chat_once(args.port, short_msgs, 32)

    all_summaries = {}
    for label in plan:
        if label == "A":
            res = run_trial("A", args.port, args.duration, None, None, out_dir)
        elif label.startswith("B"):
            vj = str(out_dir / f"vis_{label}.json")
            def to_cont(p: str) -> str:
                return p.replace(args.host_work_root, args.container_work_root) if args.host_work_root else p
            cmd = [
                args.container_runner,
                f"stdbuf -oL {args.hip_bin} --pack {to_cont(args.pack)} "
                f"--ref {to_cont(args.ref)} "
                f"--backend hip --insert-after 6 --fps 1.0 --seconds {args.duration:.1f} "
                f"--json-out {to_cont(vj)}",
            ]
            env_prefix = ["env", "CONT_MEM=8g", "CONT_CPUS=4"]
            res = run_trial(label, args.port, args.duration, env_prefix + cmd, vj, out_dir)
        elif label.startswith("C"):
            vj = str(out_dir / f"vis_{label}.json")
            cmd = [
                "env",
                "OPENBLAS_NUM_THREADS=1",
                "OMP_NUM_THREADS=4",
                "OMP_WAIT_POLICY=ACTIVE",
                args.xdna_python,
                "-u",
                args.xdna_script,
                "--pack", args.pack,
                "--ref", args.ref,
                "--insert-after", "6",
                *args.xdna_args.split(),
                "--repeat", "1",
                "--fps", "1.0",
                "--seconds", f"{args.duration:.1f}",
                "--json-out", vj,
            ]
            res = run_trial(label, args.port, args.duration, cmd, vj, out_dir)
        else:
            raise ValueError(f"unknown label {label}")
        all_summaries[label] = {
            "llm": res["llm_summary"],
            "sys": res["telemetry_summary"],
            "vis": {k: v for k, v in (res["vision_stream"] or {}).items() if k != "frames"},
        }
    (out_dir / "summary.json").write_text(json.dumps(all_summaries, indent=2))
    print("\n=== ALL TRIALS DONE ===", flush=True)


if __name__ == "__main__":
    main()
