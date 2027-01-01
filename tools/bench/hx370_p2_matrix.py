#!/usr/bin/env python3
"""Phase 2 pairing matrix orchestrator (HX 370 ONLY, corrected validation & shared clock).

Screens and compares streaming audio + vision pairings concurrently with the CR-655 Qwen3.5-2B
HIP `misfit-server` on loopback port 18741:
  P2-L : Audio Off     + Vision Off               (LLM baseline bracket)
  P2-H : Audio CPU 4T  + Vision HIP 1 fps         (practical control)
  P2-V : Audio CPU 4T  + Vision XDNA gemm 1 fps   (host competition test)
  P2-A : Audio XDNA 2  + Vision HIP 1 fps         (protect audio; GPU shares vision+LLM)
  P2-D : Audio XDNA 2  + Vision XDNA gemm 1 fps   (shared NPU, audio-priority yield)
  P2-G : Audio HIP     + Vision HIP 1 fps         (both encoders on GPU)
  P2-R : Audio XDNA 2  + Vision XDNA gemm 0.5 fps (planned reduced cadence; separate from 1 fps rank)
  P2-RA: Audio XDNA 2  + Vision HIP 0.5 fps       (planned reduced cadence; separate from 1 fps rank)

Key guarantees (enforced by offline unit tests in `test_hx370_p2_validation.py`):
- Fresh UUID `run_id` per trial; stale or mismatched JSON outputs are rejected.
- Vision JSONs with `all_pass != True` or `repeatable != True` preserve diagnostic timing
  and invalidate the trial so it cannot be ranked.
- Expected unit/frame IDs are generated from the schedule; missing, duplicate, unexpected,
  failed, dropped/replaced, and non-finite records stay in the denominator.
- At 1 fps, missing/dropped required frames never grant spare-time credit.
- Planned 0.5 fps reuse slots are labeled explicitly with source frame ID and age at use,
  and kept strictly separate from 1 fps ranking.
- Every worker (including CPU audio) warms up before a shared future monotonic `t_start`
  written atomically to a barrier file; host/container `CLOCK_MONOTONIC` probes are checked.
- Every backend processes the same 65.5 s PCM through `audio_stream_extract_mel` in C.
- Worker pipes are drained by daemon reader threads with bounded timeouts (no blocking `read()`).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hx370_vision_contention as p1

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
HOST_ARCH = os.environ.get("MISFIT_HIP_ARCH", "gfx1150")


class WorkerError(RuntimeError):
    """Explicit worker lifecycle or protocol failure."""


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def wait_for_start_file(start_file: str | Path, expected_run_id: str, timeout_s: float = 180.0) -> float:
    p = Path(start_file)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if p.is_file():
            try:
                txt = p.read_text().strip()
                parts = txt.split()
                if len(parts) == 2 and parts[0] == expected_run_id:
                    return float(parts[1])
            except Exception:
                pass
        time.sleep(0.005)
    raise WorkerError(f"start_file_timeout:{p}")


def write_start_file(start_file: Path, run_id: str, t_start_abs: float) -> None:
    tmp = start_file.with_suffix(".tmp")
    tmp.write_text(f"{run_id} {t_start_abs:.6f}\n")
    os.replace(tmp, start_file)


def parse_ready_line(line: str) -> dict[str, Any]:
    out: dict[str, Any] = {"raw": line.strip()}
    m_rid = re.search(r"run_id=([A-Za-z0-9_.:-]+)", line)
    if m_rid:
        out["run_id"] = m_rid.group(1)
    m_mono = re.search(r"mono=([0-9]+(?:\.[0-9]+)?)", line)
    if m_mono:
        out["mono"] = float(m_mono.group(1))
    return out


class ManagedWorker:
    """Subprocess wrapper with bounded line-queue reads (never calls unbounded `.read()`)."""

    def __init__(self, name: str, cmd: list[str]):
        self.name = name
        self.cmd = cmd
        self.t_spawn = time.monotonic()
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.tail: list[str] = []
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

    def _pump(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self.lines.put(line)
                self.tail.append(line.rstrip())
                if len(self.tail) > 80:
                    self.tail.pop(0)
        finally:
            try:
                self.proc.stdout.close()
            except Exception:
                pass
            self.lines.put(None)

    def wait_ready(self, marker: str, expected_run_id: str | None = None, timeout_s: float = 240.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.abort()
                raise WorkerError(f"{self.name}:worker_ready_timeout")
            try:
                item = self.lines.get(timeout=min(0.25, rem))
            except queue.Empty:
                rc = self.proc.poll()
                if rc is not None:
                    raise WorkerError(f"{self.name}:worker_early_exit_before_ready:rc={rc}")
                continue
            if item is None:
                rc = self.proc.wait(timeout=5)
                raise WorkerError(f"{self.name}:worker_early_exit_before_ready:rc={rc}")
            if marker in item:
                info = parse_ready_line(item)
                info["t_seen"] = time.monotonic()
                if expected_run_id and "run_id" in info and info["run_id"] != expected_run_id:
                    self.abort()
                    raise WorkerError(f"{self.name}:worker_run_id_mismatch")
                if "mono" in info:
                    if info["mono"] < self.t_spawn - 0.1 or info["mono"] > info["t_seen"] + 0.1:
                        self.abort()
                        raise WorkerError(
                            f"{self.name}:clock_origin_mismatch:"
                            f"worker={info['mono']:.3f},host=[{self.t_spawn:.3f},{info['t_seen']:.3f}]"
                        )
                return info

    def finish(self, timeout_s: float = 120.0) -> int:
        try:
            rc = self.proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self.abort(grace_s=30.0)
            raise WorkerError(f"{self.name}:worker_timeout_after_{timeout_s:.0f}s")
        self._reader.join(timeout=5.0)
        if rc != 0:
            tail_s = " | ".join(self.tail[-5:])
            raise WorkerError(f"{self.name}:worker_nonzero_exit:rc={rc}:{tail_s}")
        return rc

    def abort(self, grace_s: float = 20.0) -> None:
        if self.proc.poll() is not None:
            return
        try:
            self.proc.send_signal(signal.SIGTERM)
            self.proc.wait(timeout=grace_s)
        except Exception:
            pass
        self._reader.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Pure validation, normalisation, and scoring (zero device/model dependency)
# ---------------------------------------------------------------------------

def validate_vision_doc(doc: Any, expected_run_id: str | None = None) -> list[str]:
    reasons: list[str] = []
    if not isinstance(doc, dict):
        return ["vision_doc_invalid_type"]
    if expected_run_id is not None:
        if doc.get("run_id") != expected_run_id:
            reasons.append(f"vision_run_id_mismatch:{doc.get('run_id')!r}!={expected_run_id!r}")
    if doc.get("all_pass") is not True:
        reasons.append("vision_all_pass_false" if doc.get("all_pass") is False else "vision_all_pass_missing")
    if doc.get("repeatable") is not True:
        reasons.append("vision_repeatable_false" if doc.get("repeatable") is False else "vision_repeatable_missing")
    for ck in doc.get("checkpoints") or []:
        if not isinstance(ck, dict):
            reasons.append("vision_checkpoint_invalid")
            break
        if ck.get("pass") is not True or int(ck.get("non_finite") or 0) > 0:
            reasons.append(f"vision_checkpoint_failed:{ck.get('name', '?')}")
    return reasons


def normalize_vis_doc(
    doc: Any,
    fps: float,
    expected_run_id: str | None = None,
    expected_frames: int | None = None,
    cutoff_ms: float | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    reasons = validate_vision_doc(doc, expected_run_id=expected_run_id)
    if not isinstance(doc, dict):
        return [], reasons
    doc_valid = not any(
        r.startswith(("vision_all_pass", "vision_repeatable", "vision_checkpoint", "vision_run_id"))
        for r in reasons
    )
    st = doc.get("stream")
    if not isinstance(st, dict):
        reasons.append("vision_stream_missing")
        return [], reasons
    raw_frames = st.get("frames")
    if not isinstance(raw_frames, list):
        reasons.append("vision_frames_missing")
        return [], reasons

    period_ms = (1000.0 / fps) if fps > 0 else None
    out: list[dict[str, Any]] = []
    for f in raw_frames:
        if not isinstance(f, dict) or "frame" not in f:
            reasons.append("vision_frame_invalid_entry")
            continue
        fi = f["frame"]
        rel = f.get("due_ms", f.get("release_ms"))
        raw_status = f.get("status")
        e2e_raw = f.get("e2e_from_due_ms", f.get("e2e_ms"))
        exec_raw = f.get("exec_ms")
        done_raw = f.get("done_ms")
        start_raw = f.get("start_ms", f.get("arrive_ms"))

        is_dropped = (raw_status == "dropped_replaced") or (e2e_raw is None and raw_status != "failed")
        if is_dropped:
            out.append({
                "frame": fi,
                "release_ms": float(rel) if _is_finite_num(rel) else None,
                "start_ms": float(start_raw) if _is_finite_num(start_raw) else None,
                "done_ms": None,
                "exec_ms": None,
                "e2e_ms": None,
                "age_at_use_ms": None,
                "late": True,
                "status": "dropped_replaced",
                "outstanding_at_cutoff": False,
                "drained_after_cutoff": False,
                "doc_all_pass": doc.get("all_pass"),
                "doc_repeatable": doc.get("repeatable"),
                "doc_valid": doc_valid,
                "digest_12": str(f.get("blake3_16", f.get("digest_16", f.get("digest_12", ""))))[:12],
            })
            continue

        if raw_status == "failed" or not _is_finite_num(e2e_raw) or not _is_finite_num(exec_raw):
            reasons.append(f"vision_frame_invalid_or_failed:{fi}")
            out.append({
                "frame": fi,
                "release_ms": float(rel) if _is_finite_num(rel) else None,
                "start_ms": float(start_raw) if _is_finite_num(start_raw) else None,
                "done_ms": float(done_raw) if _is_finite_num(done_raw) else None,
                "exec_ms": float(exec_raw) if _is_finite_num(exec_raw) else None,
                "e2e_ms": float(e2e_raw) if _is_finite_num(e2e_raw) else None,
                "age_at_use_ms": None,
                "late": True,
                "status": "failed",
                "outstanding_at_cutoff": False,
                "drained_after_cutoff": False,
                "doc_all_pass": doc.get("all_pass"),
                "doc_repeatable": doc.get("repeatable"),
                "doc_valid": doc_valid,
                "digest_12": str(f.get("blake3_16", f.get("digest_16", f.get("digest_12", ""))))[:12],
            })
            continue

        e2e = float(e2e_raw)
        rel_f = float(rel) if _is_finite_num(rel) else None
        done_f = float(done_raw) if _is_finite_num(done_raw) else (rel_f + e2e if rel_f is not None else None)
        start_f = float(start_raw) if _is_finite_num(start_raw) else None
        late = bool(f.get("late_or_dropped", False)) or (period_ms is not None and e2e > period_ms)
        after_cutoff = (cutoff_ms is not None and done_f is not None and done_f > cutoff_ms)
        out.append({
            "frame": fi,
            "release_ms": rel_f,
            "start_ms": start_f,
            "done_ms": done_f,
            "exec_ms": float(exec_raw),
            "e2e_ms": e2e,
            "age_at_use_ms": e2e,
            "abs_release_mono": f.get("abs_release_mono"),
            "abs_start_mono": f.get("abs_start_mono"),
            "abs_done_mono": f.get("abs_done_mono"),
            "late": late,
            "status": "late" if late else "on_time",
            "outstanding_at_cutoff": after_cutoff and (start_f is None or start_f <= (cutoff_ms or 0.0)),
            "drained_after_cutoff": after_cutoff,
            "doc_all_pass": doc.get("all_pass"),
            "doc_repeatable": doc.get("repeatable"),
            "doc_valid": doc_valid,
            "digest_12": str(f.get("blake3_16", f.get("digest_16", f.get("digest_12", ""))))[:12],
        })

    reasons.extend(validate_unit_records(out, id_key="frame", expected_count=expected_frames, kind="vision"))
    return out, reasons


def normalize_vis_frames(
    vis_json: Path,
    fps: float,
    expected_run_id: str | None = None,
    expected_frames: int | None = None,
    cutoff_ms: float | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not vis_json.is_file():
        return [], ["vision_json_missing"]
    try:
        doc = json.loads(vis_json.read_text())
    except Exception as e:
        return [], [f"vision_json_corrupt:{e}"]
    return normalize_vis_doc(doc, fps, expected_run_id=expected_run_id, expected_frames=expected_frames, cutoff_ms=cutoff_ms)


def load_audio_json(
    aud_json: Path,
    expected_run_id: str | None = None,
    expected_units: int | None = None,
    cutoff_ms: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    reasons: list[str] = []
    if not aud_json.is_file():
        return [], {}, ["audio_json_missing"]
    try:
        doc = json.loads(aud_json.read_text())
    except Exception as e:
        return [], {}, [f"audio_json_corrupt:{e}"]
    if isinstance(doc, dict):
        if expected_run_id is not None and doc.get("run_id") != expected_run_id:
            reasons.append(f"audio_run_id_mismatch:{doc.get('run_id')!r}!={expected_run_id!r}")
        if doc.get("all_pass") is False:
            reasons.append("audio_all_pass_false")
        if doc.get("repeatable") is False:
            reasons.append("audio_repeatable_false")
        recs = doc.get("records") or []
        meta = {k: v for k, v in doc.items() if k != "records"}
    elif isinstance(doc, list):
        if expected_run_id is not None:
            reasons.append("audio_run_id_missing")
        recs = doc
        meta = {}
    else:
        return [], {}, ["audio_json_invalid_type"]

    for r in recs:
        if isinstance(r, dict) and cutoff_ms is not None and _is_finite_num(r.get("done_ms")):
            after = float(r["done_ms"]) > cutoff_ms
            r["drained_after_cutoff"] = after
            st = r.get("start_ms")
            r["outstanding_at_cutoff"] = after and (_is_finite_num(st) and float(st) <= cutoff_ms)
    reasons.extend(validate_unit_records(recs, id_key="unit", expected_count=expected_units, kind="audio"))
    return recs, meta, reasons


def validate_unit_records(
    recs: list[dict[str, Any]],
    id_key: str,
    expected_count: int | None,
    kind: str,
) -> list[str]:
    reasons: list[str] = []
    seen: dict[int, int] = {}
    non_finite = 0
    failed = 0
    for r in recs:
        uid = r.get(id_key)
        if not isinstance(uid, int) or isinstance(uid, bool):
            reasons.append(f"{kind}_invalid_id:{uid!r}")
            continue
        seen[uid] = seen.get(uid, 0) + 1
        if r.get("status") == "failed":
            failed += 1
        for k in ("e2e_ms", "exec_ms", "start_ms", "done_ms"):
            v = r.get(k)
            if v is not None and not _is_finite_num(v):
                non_finite += 1
    dups = sorted(k for k, c in seen.items() if c > 1)
    if dups:
        reasons.append(f"{kind}_duplicate_ids:{dups[:10]}")
    if expected_count is not None:
        exp = set(range(expected_count))
        missing = sorted(exp - set(seen.keys()))
        extra = sorted(set(seen.keys()) - exp)
        if missing:
            reasons.append(f"{kind}_missing_ids:{missing[:10]}")
        if extra:
            reasons.append(f"{kind}_unexpected_ids:{extra[:10]}")
    if non_finite:
        reasons.append(f"{kind}_non_finite_values:{non_finite}")
    if failed:
        reasons.append(f"{kind}_failed_units:{failed}")
    return reasons


def summarize_units(
    recs: list[dict[str, Any]],
    key: str = "e2e_ms",
    expected_count: int | None = None,
    id_key: str = "unit",
) -> dict[str, Any]:
    if not recs and not expected_count:
        return {
            "scheduled": 0, "recorded": 0, "on_time": 0, "completed_late": 0,
            "dropped_replaced": 0, "failed": 0, "late_total": 0,
            "missing_ids": [], "duplicate_ids": [], "unexpected_ids": [],
            "outstanding_at_cutoff": 0, "drained_after_cutoff": 0,
            "max_late_streak": 0, "p50_ms": None, "p95_ms": None, "max_ms": None,
            "finite_ok": True,
        }
    seen: dict[int, int] = {}
    for r in recs:
        uid = r.get(id_key)
        if isinstance(uid, int) and not isinstance(uid, bool):
            seen[uid] = seen.get(uid, 0) + 1
    dups = sorted(k for k, c in seen.items() if c > 1)
    if expected_count is not None:
        exp = set(range(expected_count))
        missing = sorted(exp - set(seen.keys()))
        extra = sorted(set(seen.keys()) - exp)
        scheduled = expected_count
    else:
        missing = []
        extra = []
        scheduled = len(seen) if seen else len(recs)

    finite_ok = True
    vals: list[float] = []
    for r in recs:
        v = r.get(key)
        if v is not None:
            if _is_finite_num(v):
                vals.append(float(v))
            else:
                finite_ok = False
    vals.sort()

    streak = 0
    max_streak = 0
    ordered = sorted(recs, key=lambda r: (r.get(id_key, 10**9) if isinstance(r.get(id_key), int) else 10**9))
    for r in ordered:
        if r.get("late") or r.get("status") in ("late", "dropped_replaced", "failed"):
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    return {
        "scheduled": scheduled,
        "recorded": len(recs),
        "on_time": sum(1 for r in recs if r.get("status") == "on_time"),
        "completed_late": sum(1 for r in recs if r.get("status") == "late"),
        "dropped_replaced": sum(1 for r in recs if r.get("status") == "dropped_replaced"),
        "failed": sum(1 for r in recs if r.get("status") == "failed"),
        "late_total": sum(1 for r in recs if r.get("late") or r.get("status") in ("dropped_replaced", "failed")),
        "missing_ids": missing,
        "duplicate_ids": dups,
        "unexpected_ids": extra,
        "outstanding_at_cutoff": sum(1 for r in recs if r.get("outstanding_at_cutoff")),
        "drained_after_cutoff": sum(1 for r in recs if r.get("drained_after_cutoff")),
        "max_late_streak": max_streak,
        "p50_ms": vals[len(vals) // 2] if vals else None,
        "p95_ms": vals[min(len(vals) - 1, int(len(vals) * 0.95))] if vals else None,
        "max_ms": vals[-1] if vals else None,
        "finite_ok": finite_ok,
    }


def _valid_completion(rec: dict[str, Any] | None) -> bool:
    if not rec:
        return False
    if rec.get("status") in ("dropped_replaced", "failed"):
        return False
    e2e = rec.get("e2e_ms")
    rel = rec.get("release_ms")
    return _is_finite_num(e2e) and _is_finite_num(rel)


def compute_joined(
    aud_recs: list[dict[str, Any]],
    vis_recs: list[dict[str, Any]],
    vis_fps: float,
    expected_aud_units: int | None = None,
    expected_vis_frames: int | None = None,
    allow_frame_reuse: bool | None = None,
) -> dict[str, Any]:
    if allow_frame_reuse is None:
        allow_frame_reuse = (0.0 < vis_fps < 1.0 - 1e-6)
    if not allow_frame_reuse and abs(vis_fps - 1.0) < 1e-6:
        cadence_mode = "1fps_required"
    elif allow_frame_reuse and abs(vis_fps - 0.5) < 1e-6:
        cadence_mode = "0.5fps_reuse"
    else:
        cadence_mode = f"{vis_fps:.3g}fps_{'reuse' if allow_frame_reuse else 'required'}"

    aud_by_id: dict[int, list[dict[str, Any]]] = {}
    for a in aud_recs:
        uid = a.get("unit")
        if isinstance(uid, int) and not isinstance(uid, bool):
            aud_by_id.setdefault(uid, []).append(a)
    vis_by_id: dict[int, list[dict[str, Any]]] = {}
    for v in vis_recs:
        fi = v.get("frame")
        if isinstance(fi, int) and not isinstance(fi, bool):
            vis_by_id.setdefault(fi, []).append(v)

    if expected_aud_units is not None:
        exp_aud_ids = list(range(expected_aud_units))
    else:
        exp_aud_ids = sorted(aud_by_id.keys())

    if not exp_aud_ids:
        return {}

    period_ms = (1000.0 / vis_fps) if vis_fps > 0 else 1e12
    pairs: list[dict[str, Any]] = []
    valid_jr: list[float] = []
    valid_bl: list[float] = []
    fresh_pairs = 0
    reused_pairs = 0
    missing_req_frame = 0
    missing_or_inv_aud = 0
    missing_prior_reuse = 0
    over_1s = 0

    for u in exp_aud_ids:
        rel = u * 1000.0
        a_list = aud_by_id.get(u, [])
        if len(a_list) != 1 or not _valid_completion(a_list[0]):
            missing_or_inv_aud += 1
            pairs.append({
                "unit": u, "frame": None, "status": "missing_or_invalid_audio",
                "reused": False, "reused_from_frame": None, "reuse_age_at_use_ms": None,
                "aud_e2e_ms": None, "vis_e2e_ms": None,
                "joined_ready_ms": None, "budget_left_ms": None, "spare_time_credit": False,
            })
            continue
        a = a_list[0]
        a_e2e = float(a["e2e_ms"])
        a_done = rel + a_e2e

        # Does the schedule demand a fresh frame at this 1-s boundary?
        frame_due_now = (not allow_frame_reuse) or (vis_fps > 0 and abs(rel - round(rel / period_ms) * period_ms) < 1e-3)
        if frame_due_now:
            f_req = u if abs(vis_fps - 1.0) < 1e-6 else int(round(rel / period_ms))
            v_list = vis_by_id.get(f_req, [])
            if len(v_list) != 1 or not _valid_completion(v_list[0]):
                missing_req_frame += 1
                pairs.append({
                    "unit": u, "frame": f_req, "status": "missing_required_frame",
                    "reused": False, "reused_from_frame": None, "reuse_age_at_use_ms": None,
                    "aud_e2e_ms": a_e2e, "vis_e2e_ms": None,
                    "joined_ready_ms": None, "budget_left_ms": None, "spare_time_credit": False,
                })
                continue
            v = v_list[0]
            v_e2e = float(v["e2e_ms"])
            v_rel = float(v["release_ms"])
            v_done = v_rel + v_e2e
            j_done = max(a_done, v_done)
            jr_ms = j_done - rel
            bl_ms = (rel + 1000.0) - j_done
            valid_jr.append(jr_ms)
            valid_bl.append(bl_ms)
            fresh_pairs += 1
            if jr_ms > 1000.0:
                over_1s += 1
            pairs.append({
                "unit": u, "frame": f_req,
                "status": "late" if jr_ms > 1000.0 else "on_time",
                "reused": False, "reused_from_frame": None, "reuse_age_at_use_ms": None,
                "aud_e2e_ms": a_e2e, "vis_e2e_ms": v_e2e,
                "vis_age_at_use_ms": j_done - v_rel,
                "joined_ready_ms": jr_ms, "budget_left_ms": bl_ms, "spare_time_credit": True,
            })
        else:
            # Planned reduced-cadence reuse slot (never rankable as 1 fps!).
            cands = [
                v for vs in vis_by_id.values() for v in vs
                if _valid_completion(v) and float(v["release_ms"]) <= rel + 1.0
            ]
            cands = [v for v in cands if len(vis_by_id.get(v["frame"], [])) == 1]
            cands.sort(key=lambda x: float(x["release_ms"]))
            if not cands:
                missing_prior_reuse += 1
                pairs.append({
                    "unit": u, "frame": None, "status": "missing_prior_frame_for_reuse",
                    "reused": True, "reused_from_frame": None, "reuse_age_at_use_ms": None,
                    "aud_e2e_ms": a_e2e, "vis_e2e_ms": None,
                    "joined_ready_ms": None, "budget_left_ms": None, "spare_time_credit": False,
                })
                continue
            v = cands[-1]
            v_e2e = float(v["e2e_ms"])
            v_rel = float(v["release_ms"])
            v_done = v_rel + v_e2e
            j_done = max(a_done, v_done)
            jr_ms = j_done - rel
            bl_ms = (rel + 1000.0) - j_done
            reuse_age = j_done - v_rel
            valid_jr.append(jr_ms)
            valid_bl.append(bl_ms)
            reused_pairs += 1
            if jr_ms > 1000.0:
                over_1s += 1
            pairs.append({
                "unit": u, "frame": v["frame"],
                "status": "late_reused_frame" if jr_ms > 1000.0 else "ok_reused_frame",
                "reused": True, "reused_from_frame": v["frame"], "reuse_age_at_use_ms": reuse_age,
                "aud_e2e_ms": a_e2e, "vis_e2e_ms": v_e2e,
                "vis_age_at_use_ms": reuse_age,
                "joined_ready_ms": jr_ms, "budget_left_ms": bl_ms, "spare_time_credit": True,
            })

    valid_jr.sort()
    valid_bl.sort()
    valid_pairs = fresh_pairs + reused_pairs
    complete = (valid_pairs == len(exp_aud_ids) and missing_req_frame == 0 and missing_or_inv_aud == 0 and missing_prior_reuse == 0)
    return {
        "cadence_mode": cadence_mode,
        "allow_frame_reuse": bool(allow_frame_reuse),
        "rankable_1fps_eligible": (cadence_mode == "1fps_required" and reused_pairs == 0),
        "scheduled": len(exp_aud_ids),
        "units": valid_pairs,  # legacy alias: count of valid pairs only
        "valid_pairs": valid_pairs,
        "fresh_pairs": fresh_pairs,
        "reused_pairs": reused_pairs,
        "missing_required_frame": missing_req_frame,
        "missing_or_invalid_audio": missing_or_inv_aud,
        "missing_prior_frame_for_reuse": missing_prior_reuse,
        "complete": complete,
        "joined_p50_ms": valid_jr[len(valid_jr) // 2] if valid_jr else None,
        "joined_p95_ms": valid_jr[min(len(valid_jr) - 1, int(len(valid_jr) * 0.95))] if valid_jr else None,
        "joined_max_ms": valid_jr[-1] if valid_jr else None,
        "budget_left_p50_ms": valid_bl[len(valid_bl) // 2] if valid_bl else None,
        "budget_left_min_ms": valid_bl[0] if (complete and valid_bl) else None,
        "budget_left_min_valid_only_ms": valid_bl[0] if valid_bl else None,
        "units_joined_over_1000ms": over_1s,
        "units_failed_or_missing": missing_req_frame + missing_or_inv_aud + missing_prior_reuse,
        "pairs": pairs,
    }


def validate_trial(
    cfg: dict[str, Any],
    llm_sum: dict[str, Any],
    aud_sum: dict[str, Any],
    vis_sum: dict[str, Any],
    joined: dict[str, Any],
    extra_reasons: list[str] | None = None,
) -> tuple[bool, bool, list[str]]:
    """Return `(trial_valid, rankable_1fps, rejection_reasons)`."""
    reasons = list(extra_reasons or [])
    if not llm_sum.get("has_valid_traffic") or int(llm_sum.get("n_ok") or 0) <= 0:
        reasons.append("llm_no_valid_traffic")
    if cfg.get("aud") != "off":
        if aud_sum.get("missing_ids"):
            reasons.append("audio_missing_ids")
        if aud_sum.get("duplicate_ids"):
            reasons.append("audio_duplicate_ids")
        if aud_sum.get("unexpected_ids"):
            reasons.append("audio_unexpected_ids")
        if int(aud_sum.get("failed") or 0) > 0:
            reasons.append("audio_failed_units")
        if aud_sum.get("finite_ok") is False:
            reasons.append("audio_non_finite")
    if cfg.get("vis") != "off":
        if vis_sum.get("missing_ids"):
            reasons.append("vision_missing_ids")
        if vis_sum.get("duplicate_ids"):
            reasons.append("vision_duplicate_ids")
        if vis_sum.get("unexpected_ids"):
            reasons.append("vision_unexpected_ids")
        if int(vis_sum.get("failed") or 0) > 0:
            reasons.append("vision_failed_units")
        if vis_sum.get("finite_ok") is False:
            reasons.append("vision_non_finite")

    # Deduplicate preserving order
    dedup = list(dict.fromkeys(reasons))
    trial_valid = len(dedup) == 0
    is_1fps = (cfg.get("aud") != "off" and cfg.get("vis") != "off" and abs(float(cfg.get("fps") or 0.0) - 1.0) < 1e-6)
    rankable_1fps = (
        trial_valid
        and is_1fps
        and bool(joined.get("rankable_1fps_eligible"))
        and bool(joined.get("complete"))
        and int(aud_sum.get("late_total") or 0) == 0
        and int(vis_sum.get("late_total") or 0) == 0
        and int(joined.get("units_joined_over_1000ms") or 0) == 0
    )
    return trial_valid, rankable_1fps, dedup


# ---------------------------------------------------------------------------
# Workers (all warmed, shared future monotonic start, identical PCM frontend)
# ---------------------------------------------------------------------------

def run_cpu_audio_worker(
    duration_s: float,
    threads: int,
    run_id: str,
    ready_ev: threading.Event,
    start_box: dict[str, float],
    start_ev: threading.Event,
    out_list: list[dict[str, Any]],
    meta_out: dict[str, Any],
    stop_ev: threading.Event,
) -> None:
    try:
        import numpy as np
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

        # Warm CPU audio before signaling READY (fixed 14-arg call — extra None bug removed!)
        warm_out = np.zeros((10, OUT_DIM), dtype=np.float32)
        n_warm = lib.audio_stream_encode(
            model, sess,
            np.ascontiguousarray(pcm[:SR]).ctypes.data_as(ctypes.POINTER(ctypes.c_float)), SR,
            warm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None, None, None, None, None, None, None, None, ms,
        )
        if n_warm != 10 or not bool(np.all(np.isfinite(warm_out))):
            raise RuntimeError(f"cpu_audio_warmup_failed:n_out={n_warm}")
        lib.audio_session_reset(sess)

        meta_out["ready_mono"] = time.monotonic()
        meta_out["backend"] = f"cpu-avx512-{threads}t"
        meta_out["frontend"] = "c_audio_stream_extract_mel_from_pcm"
        meta_out["run_id"] = run_id
        ready_ev.set()

        if not start_ev.wait(timeout=240.0):
            raise RuntimeError("cpu_audio_start_timeout")
        t_start = start_box["t_start_abs"]
        cutoff_abs = t_start + duration_s

        for ui in range(n_units):
            if stop_ev.is_set():
                break
            rel_s = ui * 1.0
            abs_rel = t_start + rel_s
            now = time.monotonic()
            if abs_rel > now:
                time.sleep(abs_rel - now)
            abs_start = time.monotonic()
            unit_pcm = np.ascontiguousarray(pcm[(ui % n_avail) * SR : ((ui % n_avail) + 1) * SR])
            out_p = np.zeros((10, OUT_DIM), dtype=np.float32)
            n_out = lib.audio_stream_encode(
                model, sess,
                unit_pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), unit_pcm.size,
                out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                None, None, None, None, None, None, None, None, ms,
            )
            abs_done = time.monotonic()
            lib.audio_session_get_trace(sess, tr)
            e2e_ms = (abs_done - abs_rel) * 1e3
            ok = (n_out == 10) and bool(np.all(np.isfinite(out_p)))
            out_list.append({
                "unit": ui,
                "pcm_sec_idx": int(ui % n_avail),
                "release_ms": rel_s * 1e3,
                "start_ms": (abs_start - t_start) * 1e3,
                "done_ms": (abs_done - t_start) * 1e3,
                "abs_release_mono": abs_rel,
                "abs_start_mono": abs_start,
                "abs_done_mono": abs_done,
                "queue_wait_ms": (abs_start - abs_rel) * 1e3,
                "exec_ms": (abs_done - abs_start) * 1e3,
                "e2e_ms": e2e_ms,
                "late": (not ok) or (e2e_ms > 1000.0),
                "status": ("failed" if not ok else ("late" if e2e_ms > 1000.0 else "on_time")),
                "outstanding_at_cutoff": (abs_start <= cutoff_abs < abs_done),
                "drained_after_cutoff": (abs_done > cutoff_abs),
                "mel_ms": float(ms[0]),
                "mel_len": int(tr[4]),
                "trim_pre": int(tr[6]),
                "trim_suf": int(tr[7]),
                "kv_after": int(tr[10]),
                "pcm_rolled": int(tr[12]),
                "kv_cleared": int(tr[13]),
                "digest_12": hashlib.blake2b(out_p.tobytes(), digest_size=32).hexdigest()[:12],
            })
        lib.audio_session_destroy(sess)
        lib.audio_model_destroy(model)
        st.close()
        meta_out["ok"] = True
    except Exception as e:
        meta_out["ok"] = False
        meta_out["error"] = str(e)
        ready_ev.set()


def spawn_audio_worker(backend: str, duration_s: float, out_json: Path, run_id: str, start_file: Path) -> ManagedWorker:
    pcm_path = AS / "audio_fixtures/session_a_65p5s_16k_f32.pcm"
    if backend == "xdna":
        cmd = [
            "env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=4", "OMP_WAIT_POLICY=ACTIVE",
            PY_NPU, "-u", str(AD / "minicpm_audio_xdna.py"),
            "--weights", str(AS / "audio_hf_bf16.safetensors"),
            "--cpu-lib", str(AD / "libminicpm_audio_cpu.so"),
            "--pcm", str(pcm_path),
            "--duration", f"{duration_s:.1f}",
            "--run-id", run_id,
            "--start-file", str(start_file),
            "--json-out", str(out_json),
        ]
        return ManagedWorker("aud_xdna", cmd)
    if backend == "hip":
        out_cont = str(out_json).replace(BASE_STR, CONTAINER_WORK_ROOT)
        ad_cont = str(AD).replace(BASE_STR, CONTAINER_WORK_ROOT)
        as_cont = str(AS).replace(BASE_STR, CONTAINER_WORK_ROOT)
        sf_cont = str(start_file).replace(BASE_STR, CONTAINER_WORK_ROOT)
        py_cont = os.environ.get("MISFIT_CONTAINER_PYTHON", "python3")
        site_cont = os.environ.get("MISFIT_CONTAINER_SITE_PACKAGES", "")
        pp_cmd = f'export PYTHONPATH="{site_cont}"; ' if site_cont else ""
        inner = (
            'export LD_LIBRARY_PATH="${RUST_LD:-}:${LD_LIBRARY_PATH:-}"; '
            f"{pp_cmd}"
            f'"{py_cont}" -u {ad_cont}/hip_audio_stream.py '
            f"--hip-so {ad_cont}/libminicpm_audio_hip.so "
            f"--cpu-so {ad_cont}/libminicpm_audio_cpu.so "
            f"--weights {as_cont}/audio_hf_bf16.safetensors "
            f"--pcm {as_cont}/audio_fixtures/session_a_65p5s_16k_f32.pcm "
            f"--duration {duration_s:.1f} "
            f"--run-id {run_id} --start-file {sf_cont} "
            f"--json-out {out_cont}"
        )
        return ManagedWorker("aud_hip", ["env", "CONT_MEM=6g", "CONT_CPUS=2", str(BASE / "run_hip_container.sh"), inner])
    raise ValueError(backend)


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


def run_one_trial(label: str, port: int, duration_s: float, out_dir: Path, run_tag: str, gpu_pci: str | None = None, alternate_inputs: bool = True) -> dict[str, Any]:
    cfg = CONFIGS[label]
    run_id = f"{run_tag}_{uuid.uuid4().hex[:12]}"
    print(f"\n=== {run_tag} ({label}: aud={cfg['aud']} vis={cfg['vis']} fps={cfg['fps']}) {duration_s:.0f}s run_id={run_id} ===", flush=True)
    short_msgs, prefill_msgs = p1.build_prompt_pair()
    sampler = p1.TelemetrySampler(0.5, gpu_pci=gpu_pci)
    sampler.start()

    aud_json = out_dir / f"{run_tag}_aud.json"
    vis_json = out_dir / f"{run_tag}_vis.json"
    start_file = out_dir / f"{run_tag}.start"
    for p in (aud_json, vis_json, start_file):
        if p.exists():
            p.unlink()

    aud_w: ManagedWorker | None = None
    vis_w: ManagedWorker | None = None
    cpu_th: threading.Thread | None = None
    cpu_ready_ev = threading.Event()
    cpu_start_ev = threading.Event()
    cpu_start_box: dict[str, float] = {}
    cpu_meta: dict[str, Any] = {}
    cpu_aud_recs: list[dict[str, Any]] = []
    stop_ev = threading.Event()
    reasons: list[str] = []
    extra_meta: dict[str, Any] = {"hip_arch_pinned": HOST_ARCH, "gpu_pci": gpu_pci or sampler.gpu_pci}
    ready_infos: dict[str, Any] = {}

    exp_aud = int(round(duration_s)) if cfg["aud"] != "off" else 0
    exp_vis = int(round(duration_s * cfg["fps"])) if cfg["vis"] != "off" else 0

    try:
        if cfg["aud"] == "xdna_dual":
            cmd = [
                "env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=4", "OMP_WAIT_POLICY=ACTIVE",
                PY_NPU, "-u", str(TOOLS_DIR / "bench/p2_xdna_dual.py"),
                "--vis-pack", str(AS / "vision.faf"),
                "--vis-ref", str(AS / "golden_vision_ref.safetensors"),
                "--aud-weights", str(AS / "audio_hf_bf16.safetensors"),
                "--aud-golden", str(AS / "golden_audio_ref.safetensors"),
                "--aud-cpu-lib", str(AD / "libminicpm_audio_cpu.so"),
                "--aud-pcm", str(AS / "audio_fixtures/session_a_65p5s_16k_f32.pcm"),
                "--duration", f"{duration_s:.1f}",
                "--vis-fps", f"{cfg['fps']:.2f}",
                "--yield-layers",
                "--run-id", run_id,
                "--start-file", str(start_file),
                "--json-out", str(vis_json),
            ]
            if alternate_inputs:
                cmd.append("--alternate-inputs")
            vis_w = ManagedWorker("xdna_dual", cmd)
            ready_infos["xdna_dual"] = vis_w.wait_ready("READY ", expected_run_id=run_id, timeout_s=300.0)
        else:
            if cfg["vis"] == "hip":
                as_cont = str(AS).replace(BASE_STR, CONTAINER_WORK_ROOT)
                vj_cont = str(vis_json).replace(BASE_STR, CONTAINER_WORK_ROOT)
                sf_cont = str(start_file).replace(BASE_STR, CONTAINER_WORK_ROOT)
                alt_flag = " --alternate-inputs" if alternate_inputs else ""
                cmd = [
                    "env", "CONT_MEM=8g", "CONT_CPUS=4", str(BASE / "run_hip_container.sh"),
                    f"stdbuf -oL {HIP_BIN} --pack {as_cont}/vision.faf "
                    f"--ref {as_cont}/golden_vision_ref.safetensors --backend hip --insert-after 6 "
                    f"--fps {cfg['fps']:.2f} --seconds {duration_s:.1f} "
                    f"--run-id {run_id} --start-file {sf_cont}{alt_flag} "
                    f"--json-out {vj_cont}",
                ]
                vis_w = ManagedWorker("vis_hip", cmd)
                ready_infos["vis_hip"] = vis_w.wait_ready("READY ", expected_run_id=run_id, timeout_s=180.0)
            elif cfg["vis"] == "xdna_gemm":
                cmd = [
                    "env", "OPENBLAS_NUM_THREADS=1", "OMP_NUM_THREADS=4", "OMP_WAIT_POLICY=ACTIVE",
                    PY_NPU, "-u", str(TOOLS_DIR / "xdna/minicpm_vit_xdna.py"),
                    "--pack", str(AS / "vision.faf"), "--ref", str(AS / "golden_vision_ref.safetensors"),
                    "--insert-after", "6", "--precision", "highest", "--npu-attn", "gemm_only",
                    "--placement", "shims", "--cpu-threads", "4", "--repeat", "1",
                    "--fps", f"{cfg['fps']:.2f}", "--seconds", f"{duration_s:.1f}",
                    "--run-id", run_id, "--start-file", str(start_file),
                    "--json-out", str(vis_json),
                ]
                if alternate_inputs:
                    cmd.append("--alternate-inputs")
                vis_w = ManagedWorker("vis_xdna", cmd)
                ready_infos["vis_xdna"] = vis_w.wait_ready("READY ", expected_run_id=run_id, timeout_s=300.0)

            if cfg["aud"] in ("xdna", "hip"):
                aud_w = spawn_audio_worker(cfg["aud"], duration_s, aud_json, run_id, start_file)
                ready_infos[f"aud_{cfg['aud']}"] = aud_w.wait_ready("READY ", expected_run_id=run_id, timeout_s=300.0)
            elif cfg["aud"] == "cpu":
                cpu_th = threading.Thread(
                    target=run_cpu_audio_worker,
                    args=(duration_s, 4, run_id, cpu_ready_ev, cpu_start_box, cpu_start_ev, cpu_aud_recs, cpu_meta, stop_ev),
                    daemon=True,
                )
                cpu_th.start()
                if not cpu_ready_ev.wait(timeout=120.0):
                    raise WorkerError("aud_cpu:worker_ready_timeout")
                if not cpu_meta.get("backend"):
                    raise WorkerError(f"aud_cpu:worker_early_exit_before_ready:{cpu_meta.get('error')}")
                ready_infos["aud_cpu"] = {"mono": cpu_meta["ready_mono"], "run_id": run_id}
    except WorkerError as e:
        reasons.append(str(e))
        stop_ev.set()
        if aud_w:
            aud_w.abort()
        if vis_w:
            vis_w.abort()
        if cpu_th:
            cpu_start_ev.set()
            cpu_th.join(timeout=15)
        samples = sampler.stop()
        if start_file.exists():
            start_file.unlink()
        res = {
            "run_tag": run_tag, "run_id": run_id, "config_id": label, "config": cfg,
            "duration_s": duration_s, "trial_valid": False, "rankable_1fps": False,
            "rejection_reasons": reasons, "meta": extra_meta, "ready_infos": ready_infos,
            "llm": p1.summarize_llm([]), "sys": p1.summarize_telemetry(samples),
            "audio": summarize_units([], expected_count=exp_aud, id_key="unit"),
            "vision": summarize_units([], expected_count=exp_vis, id_key="frame"),
            "joined": {}, "audio_records": [], "vision_records": [], "llm_requests": [],
        }
        (out_dir / f"{run_tag}.json").write_text(json.dumps(res, indent=2))
        print(f"  [INVALID] {reasons}", flush=True)
        return res

    # Single shared future monotonic start across host + all warmed workers/containers
    t_start_abs = time.monotonic() + 2.0
    t_end_abs = t_start_abs + duration_s
    cpu_start_box["t_start_abs"] = t_start_abs
    write_start_file(start_file, run_id, t_start_abs)
    cpu_start_ev.set()

    llm_reqs: list[dict[str, Any]] = []
    p1.run_llm_load(port, duration_s, short_msgs, prefill_msgs, llm_reqs, t_start_abs=t_start_abs, t_end_abs=t_end_abs)

    # Bounded drain/wait for every worker
    if cpu_th is not None:
        cpu_th.join(timeout=60.0)
        if cpu_th.is_alive():
            reasons.append("aud_cpu:worker_timeout")
        elif cpu_meta.get("ok") is not True:
            reasons.append(f"aud_cpu:worker_failed:{cpu_meta.get('error')}")
    for w in (aud_w, vis_w):
        if w is not None:
            try:
                w.finish(timeout_s=120.0)
            except WorkerError as e:
                reasons.append(str(e))
    samples = sampler.stop()
    if start_file.exists():
        start_file.unlink()

    cutoff_ms = duration_s * 1000.0
    aud_recs: list[dict[str, Any]] = []
    vis_recs: list[dict[str, Any]] = []
    if cfg["aud"] == "xdna_dual":
        if not vis_json.is_file():
            reasons.append("dual_json_missing")
        else:
            try:
                dd = json.loads(vis_json.read_text())
                if dd.get("run_id") != run_id:
                    reasons.append(f"dual_run_id_mismatch:{dd.get('run_id')!r}")
                if dd.get("all_pass") is not True:
                    reasons.append("dual_all_pass_false")
                if dd.get("aud_switch_exact") is not True:
                    reasons.append("switch_check_failed:aud")
                if dd.get("yield_matches_uninterrupted") is False:
                    reasons.append("yield_parity_failed")
                extra_meta["dual"] = {k: v for k, v in dd.items() if k not in ("audio_records", "vision_records")}
                aud_recs = dd.get("audio_records") or []
                vis_recs = dd.get("vision_records") or []
                for r in aud_recs:
                    if isinstance(r, dict) and _is_finite_num(r.get("done_ms")):
                        r["drained_after_cutoff"] = float(r["done_ms"]) > cutoff_ms
                        r["outstanding_at_cutoff"] = r["drained_after_cutoff"] and _is_finite_num(r.get("start_ms")) and float(r["start_ms"]) <= cutoff_ms
                for r in vis_recs:
                    if isinstance(r, dict) and _is_finite_num(r.get("done_ms")):
                        r["drained_after_cutoff"] = float(r["done_ms"]) > cutoff_ms
                        r["outstanding_at_cutoff"] = r["drained_after_cutoff"] and _is_finite_num(r.get("start_ms")) and float(r["start_ms"]) <= cutoff_ms
                reasons.extend(validate_unit_records(aud_recs, "unit", exp_aud, "audio"))
                reasons.extend(validate_unit_records(vis_recs, "frame", exp_vis, "vision"))
            except Exception as e:
                reasons.append(f"dual_json_corrupt:{e}")
    else:
        if cfg["aud"] == "cpu":
            aud_recs = cpu_aud_recs
            extra_meta["audio"] = cpu_meta
            reasons.extend(validate_unit_records(aud_recs, "unit", exp_aud, "audio"))
        elif cfg["aud"] in ("xdna", "hip"):
            aud_recs, ameta, areason = load_audio_json(aud_json, expected_run_id=run_id, expected_units=exp_aud, cutoff_ms=cutoff_ms)
            extra_meta["audio"] = ameta
            reasons.extend(areason)
        if cfg["vis"] != "off":
            vis_recs, vreasons = normalize_vis_frames(vis_json, cfg["fps"], expected_run_id=run_id, expected_frames=exp_vis, cutoff_ms=cutoff_ms)
            reasons.extend(vreasons)
            if vis_json.is_file():
                try:
                    vdoc = json.loads(vis_json.read_text())
                    extra_meta["vision"] = {k: v for k, v in vdoc.items() if k != "stream"}
                    if isinstance(vdoc.get("stream"), dict):
                        extra_meta["vision"]["stream_meta"] = {k: v for k, v in vdoc["stream"].items() if k != "frames"}
                except Exception:
                    pass

    aud_sum = summarize_units(aud_recs, expected_count=exp_aud, id_key="unit")
    vis_sum = summarize_units(vis_recs, expected_count=exp_vis, id_key="frame")
    llm_sum = p1.summarize_llm(llm_reqs, t_start_abs=t_start_abs, t_end_abs=t_end_abs)
    sys_sum = p1.summarize_telemetry(samples, t_start_abs=t_start_abs, t_end_abs=t_end_abs)
    joined = (
        compute_joined(aud_recs, vis_recs, cfg["fps"], expected_aud_units=exp_aud, expected_vis_frames=exp_vis)
        if cfg["aud"] != "off" and cfg["vis"] != "off"
        else {}
    )
    trial_valid, rankable_1fps, rejection_reasons = validate_trial(cfg, llm_sum, aud_sum, vis_sum, joined, reasons)

    res = {
        "run_tag": run_tag, "run_id": run_id, "config_id": label, "config": cfg,
        "duration_s": duration_s, "t_start_abs": t_start_abs, "t_end_abs": t_end_abs,
        "trial_valid": trial_valid, "rankable_1fps": rankable_1fps, "rejection_reasons": rejection_reasons,
        "ready_infos": ready_infos, "meta": extra_meta,
        "llm": llm_sum, "sys": sys_sum, "audio": aud_sum, "vision": vis_sum, "joined": joined,
        "audio_records": aud_recs, "vision_records": vis_recs, "llm_requests": llm_reqs,
    }
    (out_dir / f"{run_tag}.json").write_text(json.dumps(res, indent=2))
    print(f"  VALID={trial_valid} RANK1FPS={rankable_1fps} REASONS={rejection_reasons}", flush=True)
    print(
        f"  LLM: ok={llm_sum['n_ok']}/{llm_sum['n_requests']} agg={p1.fmt_opt(llm_sum['decode_agg_tps'])} "
        f"tg={p1.fmt_opt(llm_sum['server_tg_tps_median'])} sse_p95={p1.fmt_opt(llm_sum['sse_itl_p95_ms'], '.1f', 'ms')} "
        f"tok_p95={p1.fmt_opt(llm_sum['token_itl_p95_ms'], '.1f', 'ms')} >100sse={llm_sum['sse_itl_gt_100ms']} "
        f"ttft_p={p1.fmt_opt(llm_sum['ttft_prefill_p50_ms'], '.0f', 'ms')}",
        flush=True,
    )
    print(
        f"  SYS({sys_sum.get('gpu_pci') or 'unbound'}): gpu={p1.fmt_opt(sys_sum.get('gpu_busy_mean'), '.1f', '%')} "
        f"gtt={p1.fmt_opt(sys_sum.get('gtt_max_mib'), '.0f', 'MiB')} avail_min={p1.fmt_opt(sys_sum.get('mem_avail_min_gib'), '.2f', 'GiB')} "
        f"swap_d={p1.fmt_opt(sys_sum.get('swap_delta_mib'), '.1f', 'MiB')} Tgpu={p1.fmt_opt(sys_sum.get('gpu_temp_max_c'), '.1f')} "
        f"Tcpu={p1.fmt_opt(sys_sum.get('cpu_temp_max_c'), '.1f')}",
        flush=True,
    )
    if exp_aud:
        print(
            f"  AUD: on={aud_sum['on_time']}/{aud_sum['scheduled']} late={aud_sum['late_total']} fail={aud_sum['failed']} "
            f"miss={len(aud_sum['missing_ids'])} p50={p1.fmt_opt(aud_sum['p50_ms'], '.1f')} p95={p1.fmt_opt(aud_sum['p95_ms'], '.1f')} max={p1.fmt_opt(aud_sum['max_ms'], '.1f')}ms",
            flush=True,
        )
    if exp_vis:
        print(
            f"  VIS: on={vis_sum['on_time']}/{vis_sum['scheduled']} late={vis_sum['late_total']} drop={vis_sum['dropped_replaced']} "
            f"fail={vis_sum['failed']} miss={len(vis_sum['missing_ids'])} p50={p1.fmt_opt(vis_sum['p50_ms'], '.1f')} p95={p1.fmt_opt(vis_sum['p95_ms'], '.1f')} max={p1.fmt_opt(vis_sum['max_ms'], '.1f')}ms",
            flush=True,
        )
    if joined:
        print(
            f"  JOIN({joined['cadence_mode']}): valid={joined['valid_pairs']}/{joined['scheduled']} "
            f"miss_req={joined['missing_required_frame']} reused={joined['reused_pairs']} "
            f"p50={p1.fmt_opt(joined['joined_p50_ms'], '.1f')} p95={p1.fmt_opt(joined['joined_p95_ms'], '.1f')} "
            f"max={p1.fmt_opt(joined['joined_max_ms'], '.1f')}ms spare_min={p1.fmt_opt(joined['budget_left_min_ms'], '.1f')}ms",
            flush=True,
        )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18741)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--tag-prefix", default="s")
    ap.add_argument("--gpu-pci", default=os.environ.get("MISFIT_GPU_PCI", ""))
    ap.add_argument("--no-alternate-inputs", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    short_msgs, _ = p1.build_prompt_pair()
    print("warming LLM...", flush=True)
    p1.stream_chat_once(args.port, short_msgs, 32)

    summaries = []
    for idx, label in enumerate([x.strip() for x in args.seq.split(",") if x.strip()]):
        tag = f"{args.tag_prefix}{idx:02d}_{label}"
        r = run_one_trial(
            label, args.port, args.duration, out_dir, tag,
            gpu_pci=args.gpu_pci or None, alternate_inputs=not args.no_alternate_inputs,
        )
        summaries.append({
            k: r[k] for k in ("run_tag", "run_id", "config_id", "trial_valid", "rankable_1fps", "rejection_reasons", "llm", "sys", "audio", "vision", "joined")
        })
    (out_dir / f"{args.tag_prefix}_summary.json").write_text(json.dumps(summaries, indent=2))
    print("\n=== MATRIX DONE ===", flush=True)


if __name__ == "__main__":
    main()
