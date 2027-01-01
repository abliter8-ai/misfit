#!/usr/bin/env python3
"""Offline exact-parity checker for MISFIT HX 370 MoE scheduling traces.

Checks two JSONL diagnostic exports (`ref.jsonl` vs `trial.jsonl`) containing one JSON object
per token position in dense global fixture index order (`i = 0, 1, ..., expected_positions - 1`),
covering all 40 layers (or `--layers N`). Zero device dependencies.

Required per-position JSON schema:
  - `i`: dense integer starting at 0
  - `phase`: "prefill" or "decode"
  - `case_sha256`: lowercase 64-hex SHA-256 of common model/input/config manifest
  - `finite`: bool from actual finite-value checks (must be True)
  - `hidden`: lowercase 64-hex SHA-256 of full FP32 little-endian hidden row
  - `logits`: lowercase 64-hex SHA-256 of full FP32 little-endian logits row
  - `layers`: list of layer objects in layer order; each object has EXACTLY 5 keys:
      - `ids`: 8 ascending unique expert IDs in [0, 255]
      - `w`: 8 lowercase 8-hex IEEE-754 `to_bits()` strings (normalised FP32 weights)
      - `gate`: 1 lowercase 8-hex IEEE-754 `to_bits()` string (shared sigmoid gate)
      - `done`: actual completed contributions (all 8 routed IDs + sentinel 256; MAY be permuted)
      - `add`: actual combination order (8 routed IDs ascending + sentinel 256 LAST)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
HEX8_RE = re.compile(r"^[0-9a-f]{8}$")
LAYER_KEYS = frozenset({"ids", "w", "gate", "done", "add"})
ROW_KEYS = frozenset({"i", "phase", "case_sha256", "finite", "hidden", "logits", "layers"})
SHARED_SENTINEL = 256
EXPECTED_TOP_K = 8
DEFAULT_LAYERS = 40
NUM_EXPERTS = 256


def f32_to_hex(val: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', float(val)))[0]:08x}"


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln, line in enumerate(path.read_text().splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except Exception as e:
            raise ValueError(f"{path}:{ln}: invalid JSON: {e}") from e
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{ln}: expected JSON object")
        rows.append(obj)
    return rows


def validate_row(
    row: dict[str, Any],
    expected_i: int,
    n_layers: int,
    top_k: int,
    n_experts: int,
    label: str,
) -> list[str]:
    errs: list[str] = []
    if set(row.keys()) != ROW_KEYS:
        extra = sorted(set(row.keys()) - ROW_KEYS)
        missing = sorted(ROW_KEYS - set(row.keys()))
        errs.append(f"{label}[i={expected_i}]: schema mismatch missing={missing} extra={extra}")
        return errs
    if not _is_int(row["i"]) or row["i"] != expected_i:
        errs.append(f"{label}[i={expected_i}]: bad index {row['i']!r}")
    if row["phase"] not in ("prefill", "decode"):
        errs.append(f"{label}[i={expected_i}]: invalid phase {row['phase']!r}")
    if not isinstance(row["case_sha256"], str) or not HEX64_RE.match(row["case_sha256"]):
        errs.append(f"{label}[i={expected_i}]: invalid case_sha256")
    if row["finite"] is not True:
        errs.append(f"{label}[i={expected_i}]: finite must be True (got {row['finite']!r})")
    for hk in ("hidden", "logits"):
        if not isinstance(row[hk], str) or not HEX64_RE.match(row[hk]):
            errs.append(f"{label}[i={expected_i}]: invalid {hk} sha256")
    layers = row["layers"]
    if not isinstance(layers, list) or len(layers) != n_layers:
        errs.append(f"{label}[i={expected_i}]: expected {n_layers} layers, got {len(layers) if isinstance(layers, list) else type(layers).__name__}")
        return errs
    shared_id = n_experts
    for li, ly in enumerate(layers):
        tag = f"{label}[i={expected_i},L={li}]"
        if not isinstance(ly, dict) or set(ly.keys()) != LAYER_KEYS:
            errs.append(f"{tag}: layer keys mismatch (expected exact {sorted(LAYER_KEYS)})")
            continue
        ids = ly["ids"]
        w = ly["w"]
        gate = ly["gate"]
        done = ly["done"]
        add = ly["add"]
        if not isinstance(ids, list) or len(ids) != top_k or not all(_is_int(x) for x in ids):
            errs.append(f"{tag}: ids must be {top_k} ints")
            continue
        if ids != sorted(ids) or len(set(ids)) != top_k or any(x < 0 or x >= n_experts for x in ids):
            errs.append(f"{tag}: ids must be strictly ascending unique in [0,{n_experts - 1}] (got {ids})")
        if not isinstance(w, list) or len(w) != top_k or not all(isinstance(x, str) and HEX8_RE.match(x) for x in w):
            errs.append(f"{tag}: w must be {top_k} lowercase 8-hex f32 bitstrings")
        if not isinstance(gate, str) or not HEX8_RE.match(gate):
            errs.append(f"{tag}: gate must be lowercase 8-hex f32 bitstring (got {gate!r})")
        exp_set = set(ids) | {shared_id}
        if not isinstance(done, list) or not all(_is_int(x) for x in done) or len(done) != top_k + 1 or set(done) != exp_set:
            errs.append(f"{tag}: done must contain all {top_k} routed IDs plus shared sentinel {shared_id} (got {done})")
        exp_add = list(ids) + [shared_id]
        if add != exp_add:
            errs.append(f"{tag}: add order mismatch (expected {exp_add}, got {add})")
    return errs


def compare_traces(
    ref_rows: list[dict[str, Any]],
    trial_rows: list[dict[str, Any]],
    expected_positions: int,
    n_layers: int = DEFAULT_LAYERS,
    top_k: int = EXPECTED_TOP_K,
    n_experts: int = NUM_EXPERTS,
) -> dict[str, Any]:
    errors: list[str] = []
    if len(ref_rows) != expected_positions:
        errors.append(f"ref position count {len(ref_rows)} != expected {expected_positions}")
    if len(trial_rows) != expected_positions:
        errors.append(f"trial position count {len(trial_rows)} != expected {expected_positions}")

    n = min(len(ref_rows), len(trial_rows), expected_positions)
    first_div: dict[str, Any] | None = None
    permuted_done_count = 0
    for idx in range(n):
        rr = ref_rows[idx]
        tr = trial_rows[idx]
        re_errs = validate_row(rr, idx, n_layers, top_k, n_experts, "ref")
        tr_errs = validate_row(tr, idx, n_layers, top_k, n_experts, "trial")
        errors.extend(re_errs)
        errors.extend(tr_errs)
        if re_errs or tr_errs:
            if first_div is None:
                first_div = {"i": idx, "layer": None, "field": "validation"}
            continue
        for fld in ("phase", "case_sha256", "hidden", "logits"):
            if rr[fld] != tr[fld]:
                errors.append(f"mismatch[i={idx}]: {fld} ref={rr[fld]} trial={tr[fld]}")
                if first_div is None:
                    first_div = {"i": idx, "layer": None, "field": fld}
        for li in range(n_layers):
            rl = rr["layers"][li]
            tl = tr["layers"][li]
            for fld in ("ids", "w", "gate", "add"):
                if rl[fld] != tl[fld]:
                    errors.append(f"mismatch[i={idx},L={li}]: {fld} ref={rl[fld]} trial={tl[fld]}")
                    if first_div is None:
                        first_div = {"i": idx, "layer": li, "field": fld}
            if rl["done"] != tl["done"]:
                permuted_done_count += 1
    return {
        "pass": len(errors) == 0,
        "positions_checked": n,
        "expected_positions": expected_positions,
        "n_layers": n_layers,
        "permuted_done_layers": permuted_done_count,
        "first_divergence": first_div,
        "error_count": len(errors),
        "errors": errors[:50],
    }


def _make_synthetic_trace(n_pos: int = 2, n_layers: int = 40, permute_done: bool = False) -> list[dict[str, Any]]:
    case_sha = hashlib.sha256(b"synthetic-case-manifest-v1").hexdigest()
    rows = []
    for i in range(n_pos):
        h_sha = hashlib.sha256(f"hidden-{i}".encode()).hexdigest()
        l_sha = hashlib.sha256(f"logits-{i}".encode()).hexdigest()
        layers = []
        for li in range(n_layers):
            ids = [(li * 3 + k * 7) % NUM_EXPERTS for k in range(EXPECTED_TOP_K)]
            ids = sorted(set(ids))
            while len(ids) < EXPECTED_TOP_K:
                cand = (ids[-1] + 1) % NUM_EXPERTS
                if cand not in ids:
                    ids.append(cand)
            ids.sort()
            w = [f32_to_hex(1.0 / EXPECTED_TOP_K) for _ in range(EXPECTED_TOP_K)]
            gate = f32_to_hex(0.5)
            add = ids + [SHARED_SENTINEL]
            done = list(reversed(add)) if permute_done else list(add)
            layers.append({"ids": ids, "w": w, "gate": gate, "done": done, "add": add})
        rows.append({
            "i": i,
            "phase": "prefill" if i == 0 else "decode",
            "case_sha256": case_sha,
            "finite": True,
            "hidden": h_sha,
            "logits": l_sha,
            "layers": layers,
        })
    return rows


def run_self_test() -> int:
    # 1. Exact match passes
    ref = _make_synthetic_trace(2, 40, permute_done=False)
    r_ok = compare_traces(ref, _make_synthetic_trace(2, 40, permute_done=False), 2, 40)
    assert r_ok["pass"] and r_ok["permuted_done_layers"] == 0, f"exact failed: {r_ok}"

    # 2. Permuted `done` only MUST pass (and be counted)
    r_perm = compare_traces(ref, _make_synthetic_trace(2, 40, permute_done=True), 2, 40)
    assert r_perm["pass"] and r_perm["permuted_done_layers"] == 80, f"permuted done failed: {r_perm}"

    # 3. Every planted fault MUST fail
    faults: list[tuple[str, Any]] = []
    def add_fault(name: str, mutate_fn):
        t = _make_synthetic_trace(2, 40, permute_done=False)
        mutate_fn(t)
        res = compare_traces(ref, t, 2, 40)
        assert not res["pass"], f"planted fault {name} unexpectedly PASSED"
        faults.append((name, res["first_divergence"]))

    add_fault("wrong_pos_count", lambda t: t.pop())
    add_fault("non_dense_index", lambda t: t[1].__setitem__("i", 2))
    add_fault("case_sha_mismatch", lambda t: t[0].__setitem__("case_sha256", "0" * 64))
    add_fault("non_finite", lambda t: t[0].__setitem__("finite", False))
    add_fault("hidden_digest_flip", lambda t: t[0].__setitem__("hidden", "f" * 64))
    add_fault("logits_digest_flip", lambda t: t[1].__setitem__("logits", "a" * 64))
    add_fault("weight_1bit_flip", lambda t: t[0]["layers"][7]["w"].__setitem__(0, "3e000001"))
    add_fault("gate_1bit_flip", lambda t: t[0]["layers"][7].__setitem__("gate", "3f000001"))
    add_fault("missing_shared_in_done", lambda t: t[0]["layers"][0]["done"].remove(256))
    add_fault("missing_shared_in_add", lambda t: t[0]["layers"][0]["add"].remove(256))
    add_fault("permuted_add_order", lambda t: t[0]["layers"][0]["add"].reverse())
    add_fault("unsorted_ids", lambda t: t[0]["layers"][0]["ids"].reverse())
    add_fault("extra_layer_field", lambda t: t[0]["layers"][0].__setitem__("extra", 1))
    add_fault("wrong_layer_count", lambda t: t[0]["layers"].pop())

    # 4. End-to-end JSONL file CLI check
    with tempfile.TemporaryDirectory() as td:
        rp = Path(td) / "ref.jsonl"
        tp = Path(td) / "trial.jsonl"
        rp.write_text("\n".join(json.dumps(r) for r in ref) + "\n")
        tp.write_text("\n".join(json.dumps(r) for r in _make_synthetic_trace(2, 40, permute_done=True)) + "\n")
        cli_res = compare_traces(load_jsonl(rp), load_jsonl(tp), 2, 40)
        assert cli_res["pass"], f"jsonl roundtrip failed: {cli_res}"

    print(f"hx370_moe_parity self-test PASS: exact=ok, permuted_done=ok ({r_perm['permuted_done_layers']} layers), faults_caught={len(faults)}/{len(faults)}")
    for nm, div in faults:
        print(f"  [CAUGHT] {nm:24s} first_div={div}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("ref_jsonl", nargs="?")
    ap.add_argument("trial_jsonl", nargs="?")
    ap.add_argument("--positions", type=int, default=0)
    ap.add_argument("--layers", type=int, default=DEFAULT_LAYERS)
    ap.add_argument("--top-k", type=int, default=EXPECTED_TOP_K)
    ap.add_argument("--n-experts", type=int, default=NUM_EXPERTS)
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.ref_jsonl or not args.trial_jsonl or args.positions <= 0:
        ap.error("provide ref.jsonl trial.jsonl --positions N (or --self-test)")
    ref_rows = load_jsonl(Path(args.ref_jsonl))
    trial_rows = load_jsonl(Path(args.trial_jsonl))
    res = compare_traces(ref_rows, trial_rows, args.positions, n_layers=args.layers, top_k=args.top_k, n_experts=args.n_experts)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
