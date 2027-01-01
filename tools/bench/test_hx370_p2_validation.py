#!/usr/bin/env python3
"""Offline unit tests for HX 370 Phase 2 scoring, normalisation, lifecycle, and telemetry.

Runs with zero models, zero GPUs, and zero NPUs. Covers every regression case from the
review of commit `44f8511`.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hx370_p2_matrix as m
import hx370_vision_contention as p1


class TestPhase2Validation(unittest.TestCase):
    def test_row1_dropped_frame_1fps_no_spare_credit(self) -> None:
        """Two 1 Hz audio units (100 ms each), frame 0=400 ms, frame 1=null completion."""
        aud = [
            {"unit": 0, "release_ms": 0.0, "e2e_ms": 100.0, "status": "on_time", "late": False},
            {"unit": 1, "release_ms": 1000.0, "e2e_ms": 100.0, "status": "on_time", "late": False},
        ]
        vis = [
            {"frame": 0, "release_ms": 0.0, "e2e_ms": 400.0, "status": "on_time", "late": False},
            {"frame": 1, "release_ms": 1000.0, "e2e_ms": None, "status": "dropped_replaced", "late": True},
        ]
        j = m.compute_joined(aud, vis, vis_fps=1.0, expected_aud_units=2, expected_vis_frames=2)
        self.assertEqual(j["cadence_mode"], "1fps_required")
        self.assertEqual(j["scheduled"], 2)
        self.assertEqual(j["valid_pairs"], 1)
        self.assertEqual(j["missing_required_frame"], 1)
        self.assertFalse(j["complete"])
        self.assertIsNone(j["budget_left_min_ms"])
        u1 = next(p for p in j["pairs"] if p["unit"] == 1)
        self.assertEqual(u1["status"], "missing_required_frame")
        self.assertIsNone(u1["budget_left_ms"])
        self.assertFalse(u1["spare_time_credit"])

        cfg = {"aud": "cpu", "vis": "hip", "fps": 1.0}
        llm_ok = {"has_valid_traffic": True, "n_ok": 1}
        valid, rank1, _ = m.validate_trial(
            cfg, llm_ok,
            m.summarize_units(aud, expected_count=2, id_key="unit"),
            m.summarize_units(vis, expected_count=2, id_key="frame"),
            j,
        )
        self.assertTrue(valid)
        self.assertFalse(rank1)

    def test_row2_planned_half_fps_reuse_distinct(self) -> None:
        """Same valid frame 0 (400 ms) under planned 0.5 fps with no second frame due."""
        aud = [
            {"unit": 0, "release_ms": 0.0, "e2e_ms": 100.0, "status": "on_time", "late": False},
            {"unit": 1, "release_ms": 1000.0, "e2e_ms": 100.0, "status": "on_time", "late": False},
        ]
        vis = [
            {"frame": 0, "release_ms": 0.0, "e2e_ms": 400.0, "status": "on_time", "late": False},
        ]
        j = m.compute_joined(aud, vis, vis_fps=0.5, expected_aud_units=2, expected_vis_frames=1)
        self.assertEqual(j["cadence_mode"], "0.5fps_reuse")
        self.assertFalse(j["rankable_1fps_eligible"])
        self.assertEqual(j["scheduled"], 2)
        self.assertEqual(j["valid_pairs"], 2)
        self.assertEqual(j["fresh_pairs"], 1)
        self.assertEqual(j["reused_pairs"], 1)
        self.assertEqual(j["missing_required_frame"], 0)
        u1 = next(p for p in j["pairs"] if p["unit"] == 1)
        self.assertTrue(u1["reused"])
        self.assertEqual(u1["reused_from_frame"], 0)
        self.assertAlmostEqual(u1["reuse_age_at_use_ms"], 1100.0, places=3)
        self.assertEqual(u1["status"], "ok_reused_frame")

        cfg = {"aud": "cpu", "vis": "hip", "fps": 0.5}
        _, rank1, _ = m.validate_trial(
            cfg, {"has_valid_traffic": True, "n_ok": 1},
            m.summarize_units(aud, expected_count=2, id_key="unit"),
            m.summarize_units(vis, expected_count=1, id_key="frame"),
            j,
        )
        self.assertFalse(rank1)

    def test_row3_invalid_vision_doc_preserves_timing_rejects_trial(self) -> None:
        """300 ms frame under all_pass=false & repeatable=false must preserve timing and reject."""
        doc = {
            "run_id": "r1",
            "all_pass": False,
            "repeatable": False,
            "checkpoints": [{"name": "resampler_out", "pass": False, "non_finite": 0}],
            "stream": {
                "frames": [
                    {"frame": 0, "due_ms": 0.0, "exec_ms": 300.0, "e2e_from_due_ms": 300.0, "late_or_dropped": False},
                ]
            },
        }
        recs, reasons = m.normalize_vis_doc(doc, fps=1.0, expected_run_id="r1", expected_frames=1)
        self.assertEqual(len(recs), 1)
        self.assertAlmostEqual(recs[0]["e2e_ms"], 300.0, places=3)
        self.assertFalse(recs[0]["doc_valid"])
        self.assertIn("vision_all_pass_false", reasons)
        self.assertIn("vision_repeatable_false", reasons)
        valid, rank1, rr = m.validate_trial(
            {"aud": "off", "vis": "hip", "fps": 1.0},
            {"has_valid_traffic": True, "n_ok": 1},
            {},
            m.summarize_units(recs, expected_count=1, id_key="frame"),
            {},
            extra_reasons=reasons,
        )
        self.assertFalse(valid)
        self.assertFalse(rank1)
        self.assertIn("vision_all_pass_false", rr)

    def test_row4_worker_early_exit_nonzero_missing_dup_stale(self) -> None:
        """Early exit before READY, nonzero exit, omitted unit, duplicate ID, stale run_id."""
        w_early = m.ManagedWorker("early", [sys.executable, "-c", "import sys; print('boom'); sys.exit(0)"])
        with self.assertRaisesRegex(m.WorkerError, "worker_early_exit_before_ready"):
            w_early.wait_ready("READY ", timeout_s=5.0)

        w_nz = m.ManagedWorker("nz", [sys.executable, "-c", "import sys; print('READY run_id=x'); sys.exit(7)"])
        w_nz.wait_ready("READY ", expected_run_id="x", timeout_s=5.0)
        with self.assertRaisesRegex(m.WorkerError, "worker_nonzero_exit:rc=7"):
            w_nz.finish(timeout_s=5.0)

        # Missing & duplicate unit IDs
        bad_aud = [
            {"unit": 0, "release_ms": 0.0, "e2e_ms": 100.0, "status": "on_time"},
            {"unit": 0, "release_ms": 0.0, "e2e_ms": 100.0, "status": "on_time"},
        ]
        reasons = m.validate_unit_records(bad_aud, "unit", expected_count=2, kind="audio")
        self.assertTrue(any("duplicate_ids" in r for r in reasons))
        self.assertTrue(any("missing_ids" in r for r in reasons))

        # Stale JSON with old run_id
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vis.json"
            p.write_text(json.dumps({
                "run_id": "old_run",
                "all_pass": True,
                "repeatable": True,
                "stream": {"frames": [{"frame": 0, "due_ms": 0.0, "exec_ms": 100.0, "e2e_from_due_ms": 100.0}]},
            }))
            _, vr = m.normalize_vis_frames(p, fps=1.0, expected_run_id="new_run", expected_frames=1)
            self.assertTrue(any("vision_run_id_mismatch" in r for r in vr))

    def test_error_only_llm_rejected_and_sse_vs_token_separated(self) -> None:
        errs = [{"ok": False, "kind": "error", "start_t": 10.0, "end_t": 10.1, "completion_tokens": 0}]
        s_err = p1.summarize_llm(errs, t_start_abs=0.0, t_end_abs=60.0)
        self.assertFalse(s_err["has_valid_traffic"])
        valid, rank1, rr = m.validate_trial(
            {"aud": "off", "vis": "off", "fps": 0.0}, s_err, {}, {}, {},
        )
        self.assertFalse(valid)
        self.assertFalse(rank1)
        self.assertIn("llm_no_valid_traffic", rr)

        # Multi-token SSE chunk: must NOT populate token_itl_*
        multi_tok = [{
            "ok": True, "kind": "short", "start_t": 5.0, "first_tok_t": 5.1, "end_t": 6.0,
            "ttft_ms": 100.0, "completion_tokens": 20, "chunks": 10,
            "sse_event_times": [5.1 + i * 0.05 for i in range(10)],
            "sse_event_itls_ms": [50.0] * 9,
            "one_token_per_sse_verified": False,
        }]
        s_multi = p1.summarize_llm(multi_tok, t_start_abs=0.0, t_end_abs=60.0)
        self.assertTrue(s_multi["has_valid_traffic"])
        self.assertFalse(s_multi["one_token_per_sse_verified_all"])
        self.assertEqual(s_multi["gap_metric_kind"], "sse_event_gap_only")
        self.assertIsNotNone(s_multi["sse_itl_p95_ms"])
        self.assertIsNone(s_multi["token_itl_p95_ms"])

        # Verified 1-token-per-SSE: populates both
        one_tok = [{
            "ok": True, "kind": "short", "start_t": 5.0, "first_tok_t": 5.1, "end_t": 6.0,
            "ttft_ms": 100.0, "completion_tokens": 10, "chunks": 10,
            "sse_event_times": [5.1 + i * 0.05 for i in range(10)],
            "sse_event_itls_ms": [50.0] * 9,
            "one_token_per_sse_verified": True,
        }]
        s_one = p1.summarize_llm(one_tok, t_start_abs=0.0, t_end_abs=60.0)
        self.assertTrue(s_one["one_token_per_sse_verified_all"])
        self.assertEqual(s_one["gap_metric_kind"], "token_itl")
        self.assertAlmostEqual(s_one["token_itl_p95_ms"], 50.0, places=3)

    def test_pci_telemetry_binding_and_unavailable_not_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Missing requested PCI -> unavailable (None, never 0)
            dev_dir, pci = p1.resolve_gpu_pci_device("0000:ff:00.0", sys_root=td)
            self.assertIsNone(dev_dir)
            self.assertEqual(pci, "0000:ff:00.0")
            s = p1.sample_gpu_once(None, {}, gpu_pci="0000:ff:00.0")
            self.assertIsNone(s["gpu_busy"])
            self.assertIsNone(s["gtt_used_mib"])
            self.assertIsNone(s["vram_used_mib"])
            sm = p1.summarize_telemetry([s])
            self.assertIsNone(sm["gpu_busy_mean"])
            self.assertIsNone(sm["gtt_max_mib"])
            self.assertEqual(sm["unavailable_counts"]["gpu_busy"], 1)

            # Ambiguous two AMD devices without --gpu-pci -> returns None rather than guessing card0
            for addr, card in [("0000:01:00.0", "card0"), ("0000:02:00.0", "card1")]:
                d = Path(td) / "bus" / "pci" / "devices" / addr
                (d / "drm" / card).mkdir(parents=True)
                (d / "vendor").write_text("0x1002\n")
            d_amb, p_amb = p1.resolve_gpu_pci_device(None, sys_root=td)
            self.assertIsNone(d_amb)
            self.assertIsNone(p_amb)

            # Explicit PCI picks exact device
            (Path(td) / "bus" / "pci" / "devices" / "0000:02:00.0" / "gpu_busy_percent").write_text("42\n")
            d_ok, p_ok = p1.resolve_gpu_pci_device("0000:02:00.0", sys_root=td)
            self.assertEqual(p_ok, "0000:02:00.0")
            s2 = p1.sample_gpu_once(d_ok, {}, gpu_pci=p_ok)
            self.assertEqual(s2["gpu_busy"], 42)
            self.assertIsNone(s2["gtt_used_mib"])


if __name__ == "__main__":
    unittest.main()
