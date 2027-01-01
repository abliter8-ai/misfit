#!/usr/bin/env python3
"""Paired 60-second GPU-contention benchmark for MiniCPM-o 5.5 vision on HX 370 (Section 3).

Runs against the CR-655 Qwen3.5-2B HIP `misfit-server` on loopback (streaming SSE to capture
exact TTFT, SSE event gaps vs verified per-token inter-token gaps, prefill/decode throughput,
and overlap on a shared monotonic timeline), sampling GPU busy %, GTT, VRAM, MemAvailable,
SwapUsed, and CPU/GPU temps at 2 Hz strictly from the selected GPU PCI address.

Missing telemetry readings are recorded as `None` (never substituted with `0`).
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


def read_int(path: str | Path) -> int | None:
    try:
        return int(Path(path).read_text().strip())
    except Exception:
        return None


def read_meminfo() -> dict[str, int | None]:
    out: dict[str, int | None] = {
        "MemTotal": None,
        "MemAvailable": None,
        "SwapTotal": None,
        "SwapFree": None,
        "SwapUsed": None,
    }
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            parts = line.split()
            if parts and parts[0] in ("MemAvailable:", "SwapTotal:", "SwapFree:", "MemTotal:"):
                out[parts[0].rstrip(":")] = int(parts[1]) * 1024
        if out["SwapTotal"] is not None and out["SwapFree"] is not None:
            out["SwapUsed"] = out["SwapTotal"] - out["SwapFree"]
    except Exception:
        pass
    return out


def _drm_cards_under_pci(pci_dev_dir: Path) -> list[Path]:
    drm_dir = pci_dev_dir / "drm"
    if not drm_dir.is_dir():
        return []
    cards = []
    for entry in sorted(drm_dir.iterdir()):
        name = entry.name
        if name.startswith("card") and "-" not in name and entry.is_dir():
            cards.append(entry)
    return cards


def resolve_gpu_pci_device(gpu_pci: str | None = None, sys_root: str = "/sys") -> tuple[str | None, str | None]:
    """Bind telemetry strictly to one AMD GPU PCI address (e.g. `0000:c5:00.0`).

    Returns `(sysfs_pci_device_dir, pci_address)` or `(None, requested_or_none)` if unavailable
    or ambiguous. Never falls back blindly to `/sys/class/drm/card0`.
    """
    req = (gpu_pci or os.environ.get("MISFIT_GPU_PCI") or "").strip()
    pci_root = Path(sys_root) / "bus" / "pci" / "devices"
    if req:
        dev_dir = pci_root / req
        if dev_dir.is_dir() and _drm_cards_under_pci(dev_dir):
            return str(dev_dir), req
        return None, req

    if not pci_root.is_dir():
        return None, None
    matches: list[tuple[str, str]] = []
    for dev_dir in sorted(pci_root.iterdir()):
        vendor_p = dev_dir / "vendor"
        if not vendor_p.is_file():
            continue
        try:
            vendor = vendor_p.read_text().strip().lower()
        except Exception:
            continue
        if vendor != "0x1002":
            continue
        if _drm_cards_under_pci(dev_dir):
            matches.append((str(dev_dir), dev_dir.name))
    if len(matches) == 1:
        return matches[0]
    return None, None


def find_hwmon_temps(gpu_pci_dir: str | None = None, sys_root: str = "/sys") -> dict[str, str]:
    found: dict[str, str] = {}
    if gpu_pci_dir:
        for d in sorted(glob.glob(str(Path(gpu_pci_dir) / "hwmon" / "hwmon*"))):
            name_p = Path(d) / "name"
            t1 = Path(d) / "temp1_input"
            if name_p.is_file() and t1.is_file():
                try:
                    if name_p.read_text().strip() == "amdgpu":
                        found["amdgpu"] = str(t1)
                        break
                except Exception:
                    pass
    for d in sorted(glob.glob(str(Path(sys_root) / "class" / "hwmon" / "hwmon*"))):
        name_p = Path(d) / "name"
        t1 = Path(d) / "temp1_input"
        if not name_p.is_file() or not t1.is_file():
            continue
        try:
            nm = name_p.read_text().strip()
        except Exception:
            continue
        if nm == "k10temp" and "k10temp" not in found:
            found["k10temp"] = str(t1)
    return found


def sample_gpu_once(gpu_pci_dir: str | None, temps: dict[str, str], gpu_pci: str | None = None) -> dict[str, Any]:
    mi = read_meminfo()
    busy = read_int(Path(gpu_pci_dir) / "gpu_busy_percent") if gpu_pci_dir else None
    gtt_b = read_int(Path(gpu_pci_dir) / "mem_info_gtt_used") if gpu_pci_dir else None
    vram_b = read_int(Path(gpu_pci_dir) / "mem_info_vram_used") if gpu_pci_dir else None
    mem_avail = mi.get("MemAvailable")
    swap_used = mi.get("SwapUsed")
    s: dict[str, Any] = {
        "t": time.monotonic(),
        "gpu_pci": gpu_pci,
        "gpu_busy": busy,
        "gtt_used_mib": (gtt_b / (1024 * 1024)) if gtt_b is not None else None,
        "vram_used_mib": (vram_b / (1024 * 1024)) if vram_b is not None else None,
        "mem_avail_gib": (mem_avail / (1024 ** 3)) if mem_avail is not None else None,
        "swap_used_mib": (swap_used / (1024 * 1024)) if swap_used is not None else None,
        "amdgpu_c": None,
        "k10temp_c": None,
    }
    for nm, tp in temps.items():
        v = read_int(tp)
        s[f"{nm}_c"] = (v / 1000.0) if v is not None else None
    return s


class TelemetrySampler:
    def __init__(self, interval_s: float = 0.5, gpu_pci: str | None = None, sys_root: str = "/sys"):
        self.interval_s = interval_s
        self.stop_ev = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self.gpu_pci_dir, self.gpu_pci = resolve_gpu_pci_device(gpu_pci, sys_root=sys_root)
        self.temps = find_hwmon_temps(self.gpu_pci_dir, sys_root=sys_root)
        self._th = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._th.start()

    def stop(self) -> list[dict[str, Any]]:
        self.stop_ev.set()
        self._th.join(timeout=5)
        return self.samples

    def _run(self) -> None:
        while not self.stop_ev.is_set():
            self.samples.append(sample_gpu_once(self.gpu_pci_dir, self.temps, self.gpu_pci))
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
    sse_times: list[float] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    chunks_text = 0
    http_status = None
    with urllib.request.urlopen(req, timeout=300) as resp:
        http_status = getattr(resp, "status", 200)
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            d = json.loads(payload)
            if "error" in d and d["error"]:
                raise RuntimeError(f"LLM stream error payload: {d['error']}")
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
                    sse_times.append(now)
                    chunks_text += 1
    t_end = time.monotonic()
    sse_itls_ms = [(sse_times[i] - sse_times[i - 1]) * 1e3 for i in range(1, len(sse_times))]
    comp_tokens = int(usage.get("completion_tokens") or 0)
    one_tok_verified = (comp_tokens > 0 and comp_tokens == chunks_text)
    if comp_tokens <= 0 and chunks_text <= 0:
        raise RuntimeError("LLM stream returned empty completion")
    return {
        "ok": True,
        "http_status": http_status,
        "error": None,
        "start_t": t0,
        "first_tok_t": first_tok_t,
        "end_t": t_end,
        "wall_ms": (t_end - t0) * 1e3,
        "ttft_ms": ((first_tok_t - t0) * 1e3) if first_tok_t else None,
        "chunks": chunks_text,
        "completion_tokens": comp_tokens,
        "sse_event_times": sse_times,
        "sse_event_itls_ms": sse_itls_ms,
        "one_token_per_sse_verified": one_tok_verified,
        "token_itls_ms": sse_itls_ms if one_tok_verified else None,
        "usage": usage,
        "timings": timings,
    }


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def summarize_llm(
    reqs: list[dict[str, Any]],
    t_start_abs: float | None = None,
    t_end_abs: float | None = None,
) -> dict[str, Any]:
    in_win: list[dict[str, Any]] = []
    excluded_outside = 0
    in_flight_at_cutoff = 0
    for r in reqs:
        st = r.get("start_t")
        en = r.get("end_t")
        if t_start_abs is not None and t_end_abs is not None:
            if st is None or st < t_start_abs or st >= t_end_abs:
                excluded_outside += 1
                continue
            if en is not None and en > t_end_abs:
                in_flight_at_cutoff += 1
        in_win.append(r)

    ok_reqs: list[dict[str, Any]] = []
    err_reqs: list[dict[str, Any]] = []
    for r in in_win:
        u = r.get("usage") or {}
        ct = int(r.get("completion_tokens") if r.get("completion_tokens") is not None else (u.get("completion_tokens") or 0))
        is_ok = bool(r.get("ok", r.get("kind") != "error")) and ct > 0
        if is_ok:
            ok_reqs.append(r)
        else:
            err_reqs.append(r)

    all_sse_itls: list[float] = []
    all_tok_itls: list[float] = []
    ttfts_short: list[float] = []
    ttfts_prefill: list[float] = []
    pp_tps: list[float] = []
    tg_tps: list[float] = []
    total_comp = 0
    total_decode_s = 0.0
    one_tok_all = bool(ok_reqs)

    for r in ok_reqs:
        sse_times = r.get("sse_event_times")
        if sse_times and t_start_abs is not None and t_end_abs is not None:
            wt = [t for t in sse_times if t_start_abs <= t <= t_end_abs]
            sse_itls = [(wt[i] - wt[i - 1]) * 1e3 for i in range(1, len(wt))]
        else:
            sse_itls = list(r.get("sse_event_itls_ms") if r.get("sse_event_itls_ms") is not None else (r.get("itls_ms") or []))
        all_sse_itls.extend(sse_itls)

        verified = bool(r.get("one_token_per_sse_verified", False))
        if verified:
            all_tok_itls.extend(sse_itls)
        else:
            one_tok_all = False

        tm = r.get("timings") or {}
        if tm.get("prompt_per_second"):
            pp_tps.append(float(tm["prompt_per_second"]))
        if tm.get("predicted_per_second"):
            tg_tps.append(float(tm["predicted_per_second"]))
        u = r.get("usage") or {}
        ct = int(r.get("completion_tokens") if r.get("completion_tokens") is not None else (u.get("completion_tokens") or 0))
        total_comp += ct
        if r.get("first_tok_t") is not None and r.get("end_t") is not None:
            total_decode_s += max(0.0, r["end_t"] - r["first_tok_t"])
        if r.get("kind") == "short" and r.get("ttft_ms") is not None:
            ttfts_short.append(r["ttft_ms"])
        elif r.get("kind") == "prefill" and r.get("ttft_ms") is not None:
            ttfts_prefill.append(r["ttft_ms"])

    tok_src = all_tok_itls if one_tok_all else []
    has_valid_traffic = bool(ok_reqs) and total_comp > 0
    return {
        "n_requests": len(in_win),
        "n_ok": len(ok_reqs),
        "n_errors": len(err_reqs),
        "n_short": sum(1 for r in ok_reqs if r.get("kind") == "short"),
        "n_prefill": sum(1 for r in ok_reqs if r.get("kind") == "prefill"),
        "excluded_outside_window": excluded_outside,
        "in_flight_at_cutoff": in_flight_at_cutoff,
        "has_valid_traffic": has_valid_traffic,
        "completion_tokens": total_comp,
        "decode_agg_tps": (total_comp / total_decode_s) if (has_valid_traffic and total_decode_s > 0) else None,
        "server_tg_tps_median": pct(tg_tps, 0.5),
        "server_pp_tps_median": pct(pp_tps, 0.5),
        "ttft_short_p50_ms": pct(ttfts_short, 0.5),
        "ttft_short_max_ms": max(ttfts_short) if ttfts_short else None,
        "ttft_prefill_p50_ms": pct(ttfts_prefill, 0.5),
        "ttft_prefill_max_ms": max(ttfts_prefill) if ttfts_prefill else None,
        "one_token_per_sse_verified_all": one_tok_all,
        "gap_metric_kind": "token_itl" if one_tok_all else "sse_event_gap_only",
        "sse_itl_count": len(all_sse_itls),
        "sse_itl_p50_ms": pct(all_sse_itls, 0.5),
        "sse_itl_p95_ms": pct(all_sse_itls, 0.95),
        "sse_itl_p99_ms": pct(all_sse_itls, 0.99),
        "sse_itl_max_ms": max(all_sse_itls) if all_sse_itls else None,
        "sse_itl_gt_100ms": sum(1 for x in all_sse_itls if x > 100.0),
        "sse_itl_gt_250ms": sum(1 for x in all_sse_itls if x > 250.0),
        "sse_itl_gt_500ms": sum(1 for x in all_sse_itls if x > 500.0),
        "token_itl_count": len(tok_src) if one_tok_all else None,
        "token_itl_p50_ms": pct(tok_src, 0.5) if one_tok_all else None,
        "token_itl_p95_ms": pct(tok_src, 0.95) if one_tok_all else None,
        "token_itl_p99_ms": pct(tok_src, 0.99) if one_tok_all else None,
        "token_itl_max_ms": (max(tok_src) if tok_src else None) if one_tok_all else None,
        "token_itl_gt_100ms": sum(1 for x in tok_src if x > 100.0) if one_tok_all else None,
        "token_itl_gt_250ms": sum(1 for x in tok_src if x > 250.0) if one_tok_all else None,
        "token_itl_gt_500ms": sum(1 for x in tok_src if x > 500.0) if one_tok_all else None,
    }


def summarize_telemetry(
    samples: list[dict[str, Any]],
    t_start_abs: float | None = None,
    t_end_abs: float | None = None,
) -> dict[str, Any]:
    if not samples:
        return {"n_samples": 0, "n_samples_total": 0, "gpu_pci": None}
    in_win = [
        s for s in samples
        if (t_start_abs is None or s.get("t", -1.0) >= t_start_abs)
        and (t_end_abs is None or s.get("t", 1e30) <= t_end_abs)
    ]
    if not in_win:
        return {"n_samples": 0, "n_samples_total": len(samples), "gpu_pci": samples[0].get("gpu_pci")}

    def vals(key: str) -> list[float]:
        return [float(s[key]) for s in in_win if s.get(key) is not None]

    busys = vals("gpu_busy")
    gtts = vals("gtt_used_mib")
    vrams = vals("vram_used_mib")
    avails = vals("mem_avail_gib")
    swaps = vals("swap_used_mib")
    gpu_ts = vals("amdgpu_c")
    cpu_ts = vals("k10temp_c")
    unavail = {
        k: sum(1 for s in in_win if s.get(k) is None)
        for k in ("gpu_busy", "gtt_used_mib", "vram_used_mib", "mem_avail_gib", "swap_used_mib", "amdgpu_c", "k10temp_c")
    }
    return {
        "n_samples": len(in_win),
        "n_samples_total": len(samples),
        "gpu_pci": in_win[0].get("gpu_pci"),
        "gpu_busy_mean": (sum(busys) / len(busys)) if busys else None,
        "gpu_busy_max": max(busys) if busys else None,
        "gtt_min_mib": min(gtts) if gtts else None,
        "gtt_max_mib": max(gtts) if gtts else None,
        "vram_max_mib": max(vrams) if vrams else None,
        "mem_avail_min_gib": min(avails) if avails else None,
        "swap_start_mib": swaps[0] if swaps else None,
        "swap_max_mib": max(swaps) if swaps else None,
        "swap_delta_mib": (max(swaps) - swaps[0]) if swaps else None,
        "gpu_temp_max_c": max(gpu_ts) if gpu_ts else None,
        "cpu_temp_max_c": max(cpu_ts) if cpu_ts else None,
        "unavailable_counts": unavail,
    }


def fmt_opt(val: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return "unavailable"
    return f"{val:{fmt}}{suffix}"


def run_llm_load(
    port: int,
    duration_s: float,
    short_msgs: list[dict[str, str]],
    prefill_msgs: list[dict[str, str]],
    out_list: list[dict[str, Any]],
    t_start_abs: float | None = None,
    t_end_abs: float | None = None,
) -> None:
    if t_start_abs is not None:
        wait = t_start_abs - time.monotonic()
        if wait > 0:
            time.sleep(wait)
    start = t_start_abs if t_start_abs is not None else time.monotonic()
    deadline = t_end_abs if t_end_abs is not None else (start + duration_s)
    idx = 0
    while time.monotonic() < deadline:
        is_prefill = (idx % 4 == 3)
        msgs = prefill_msgs if is_prefill else short_msgs
        max_toks = 96 if is_prefill else 192
        try:
            r = stream_chat_once(port, msgs, max_toks)
            r["kind"] = "prefill" if is_prefill else "short"
            r["idx"] = idx
            out_list.append(r)
        except Exception as e:
            now = time.monotonic()
            out_list.append({
                "ok": False,
                "kind": "error",
                "idx": idx,
                "error": str(e),
                "start_t": now,
                "end_t": now,
                "first_tok_t": None,
                "completion_tokens": 0,
                "sse_event_times": [],
                "sse_event_itls_ms": [],
                "one_token_per_sse_verified": False,
                "token_itls_ms": None,
                "ttft_ms": None,
            })
        idx += 1


def run_trial(label: str, port: int, duration_s: float, vision_cmd: list[str] | None, vision_json: str | None, out_dir: Path, gpu_pci: str | None = None) -> dict[str, Any]:
    short_msgs, prefill_msgs = build_prompt_pair()
    print(f"\n=== TRIAL {label} ({duration_s:.0f}s) ===", flush=True)
    sampler = TelemetrySampler(0.5, gpu_pci=gpu_pci)
    sampler.start()
    llm_reqs: list[dict[str, Any]] = []
    t_trial_start = time.monotonic()
    v_proc = None
    v_start_t = None
    v_end_t = None
    if vision_cmd:
        v_start_t = time.monotonic()
        v_proc = subprocess.Popen(vision_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert v_proc.stdout is not None
        for line in v_proc.stdout:
            if "pacing stream:" in line:
                print(f"  [vision ready] {line.strip()}", flush=True)
                break
            if v_proc.poll() is not None:
                print(f"  [vision exited early] {line.strip()}", flush=True)
                break
    t_overlap_start = time.monotonic()
    t_overlap_end_target = t_overlap_start + duration_s
    run_llm_load(port, duration_s, short_msgs, prefill_msgs, llm_reqs, t_overlap_start, t_overlap_end_target)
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
        "llm_summary": summarize_llm(llm_reqs, t_overlap_start, t_overlap_end_target),
        "telemetry_summary": summarize_telemetry(samples, t_overlap_start, t_overlap_end_target),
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
        f"  LLM: ok={ls['n_ok']}/{ls['n_requests']} err={ls['n_errors']} decode_agg={fmt_opt(ls['decode_agg_tps'])} "
        f"tg_med={fmt_opt(ls['server_tg_tps_median'])} pp_med={fmt_opt(ls['server_pp_tps_median'])} "
        f"ttft_s={fmt_opt(ls['ttft_short_p50_ms'], '.1f')} ttft_p={fmt_opt(ls['ttft_prefill_p50_ms'], '.1f')} "
        f"sse_p95={fmt_opt(ls['sse_itl_p95_ms'], '.1f')} tok_p95={fmt_opt(ls['token_itl_p95_ms'], '.1f')} "
        f"gap_kind={ls['gap_metric_kind']}",
        flush=True,
    )
    print(
        f"  SYS({ts.get('gpu_pci') or 'unbound'}): gpu_busy={fmt_opt(ts.get('gpu_busy_mean'), '.1f', '%')} "
        f"gtt_max={fmt_opt(ts.get('gtt_max_mib'), '.1f', 'MiB')} avail_min={fmt_opt(ts.get('mem_avail_min_gib'), '.2f', 'GiB')} "
        f"swap_d={fmt_opt(ts.get('swap_delta_mib'), '.1f', 'MiB')} "
        f"gpu_t={fmt_opt(ts.get('gpu_temp_max_c'), '.1f', 'C')} cpu_t={fmt_opt(ts.get('cpu_temp_max_c'), '.1f', 'C')}",
        flush=True,
    )
    if vs:
        print(
            f"  VIS: frames={vs['total_frames']} late={vs['late_or_dropped']} "
            f"p50={fmt_opt(vs.get('e2e_p50_ms'), '.1f', 'ms')} p95={fmt_opt(vs.get('e2e_p95_ms'), '.1f', 'ms')} max={fmt_opt(vs.get('e2e_max_ms'), '.1f', 'ms')}",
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
    ap.add_argument("--gpu-pci", default=os.environ.get("MISFIT_GPU_PCI", ""), help="PCI address for telemetry (e.g. 0000:c5:00.0)")
    ap.add_argument("--only", default="A,B1,C1,C2,B2,B3,C3")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = [x.strip() for x in args.only.split(",") if x.strip()]

    short_msgs, _ = build_prompt_pair()
    print("warming LLM...", flush=True)
    stream_chat_once(args.port, short_msgs, 32)

    all_summaries = {}
    for label in plan:
        if label == "A":
            res = run_trial("A", args.port, args.duration, None, None, out_dir, gpu_pci=args.gpu_pci or None)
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
            res = run_trial(label, args.port, args.duration, env_prefix + cmd, vj, out_dir, gpu_pci=args.gpu_pci or None)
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
            res = run_trial(label, args.port, args.duration, cmd, vj, out_dir, gpu_pci=args.gpu_pci or None)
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
