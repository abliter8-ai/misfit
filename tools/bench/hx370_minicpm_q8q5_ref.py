#!/usr/bin/env python3
"""Read-only `.faf` v7 inspector + synthetic-fixture Q5g64/Q8g64 & R0-R3 MoE contract harness.

Scope honesty:
  - `inspect_faf_v7(path)` strictly validates real `FASTASFK` v7 headers, KV metadata, and
    tensor offset/byte bounds (rejects unknown versions/layouts/dtypes without relabeling).
    Verified against the real local `vision.faf` on HX 370.
  - Because `weights_t1_q8d_q5g64.faf` (25.25 GB) is NOT staged on HX 370 local disk yet (and
    Strix Halo access is forbidden in this phase), the `Q5g64`/`Q8g64` scalar unpacker and
    40-layer R0/R1/R2/R3 scheduler tests below run against SYNTHETIC FIXTURES labeled
    accordingly — they do NOT claim parity against the uninspected on-disk 35B weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hx370_moe_parity as mp

FAF_MAGIC = b"FASTASFK"
FAF_VERSION = 7
FAF_DTYPE_NAMES = {
    0: "F32",
    1: "F16",
    3: "BF16",
}


# ---------------------------------------------------------------------------
# 1. Strict read-only `.faf` v7 header/bounds inspector (never modifies file)
# ---------------------------------------------------------------------------

def inspect_faf_v7(path: str | Path, allow_unknown_dtypes: bool = False) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    file_size = p.stat().st_size
    with p.open("rb") as f:
        hdr = f.read(128)
        if len(hdr) < 128 or hdr[:8] != FAF_MAGIC:
            raise ValueError(f"{p}: unrecognised magic (expected FASTASFK)")
        ver, hdr_sz, align, meta_off, meta_len, data_off, declared_size, hdr_crc = struct.unpack_from("<IIIIQQQQ", hdr, 8)
        if ver != FAF_VERSION:
            raise ValueError(f"{p}: unsupported .faf version {ver} (expected {FAF_VERSION})")
        if declared_size != file_size:
            raise ValueError(f"{p}: declared file_size {declared_size} != actual {file_size}")
        if hdr_sz < 128 or hdr_sz + meta_len > file_size or data_off < hdr_sz + meta_len:
            raise ValueError(f"{p}: invalid header bounds hdr_sz={hdr_sz} meta_len={meta_len} data_off={data_off}")
        f.seek(hdr_sz)
        mb = f.read(meta_len)
        if len(mb) != meta_len:
            raise ValueError(f"{p}: truncated metadata block")

    o = 0
    if o + 4 > len(mb):
        raise ValueError(f"{p}: truncated n_kv")
    (n_kv,) = struct.unpack_from("<I", mb, o)
    o += 4
    kv: dict[str, str] = {}
    for _ in range(n_kv):
        if o + 2 > len(mb):
            raise ValueError(f"{p}: truncated kv key len")
        (kl,) = struct.unpack_from("<H", mb, o)
        o += 2
        if o + kl > len(mb):
            raise ValueError(f"{p}: truncated kv key")
        k = mb[o : o + kl].decode("utf-8")
        o += kl
        if o + 4 > len(mb):
            raise ValueError(f"{p}: truncated kv val len")
        (vl,) = struct.unpack_from("<I", mb, o)
        o += 4
        if o + vl > len(mb):
            raise ValueError(f"{p}: truncated kv val")
        v = mb[o : o + vl].decode("utf-8")
        o += vl
        kv[k] = v

    if o + 4 > len(mb):
        raise ValueError(f"{p}: truncated n_tensors")
    (n_tensors,) = struct.unpack_from("<I", mb, o)
    o += 4
    tensors: list[dict[str, Any]] = []
    dtype_counts: dict[str, int] = {}
    unknown_dtypes: set[int] = set()
    for _ in range(n_tensors):
        if o + 2 > len(mb):
            raise ValueError(f"{p}: truncated tensor name len")
        (nl,) = struct.unpack_from("<H", mb, o)
        o += 2
        if o + nl + 2 > len(mb):
            raise ValueError(f"{p}: truncated tensor header")
        name = mb[o : o + nl].decode("utf-8")
        o += nl
        dt, ndim = struct.unpack_from("<BB", mb, o)
        o += 2
        if o + 8 * ndim + 44 > len(mb):
            raise ValueError(f"{p}: truncated tensor dims/span for {name}")
        dims = list(struct.unpack_from(f"<{ndim}Q", mb, o))
        o += 8 * ndim
        g1, g2, flags, off, byte_len, tcrc = struct.unpack_from("<QQIQQQ", mb, o)
        o += 44
        if off < data_off or off + byte_len > file_size:
            raise ValueError(f"{p}: tensor {name} out of file bounds off={off} len={byte_len} file_size={file_size}")
        if dt not in FAF_DTYPE_NAMES:
            unknown_dtypes.add(dt)
            if not allow_unknown_dtypes:
                raise ValueError(f"{p}: tensor {name} unsupported dtype code {dt} (refusing to relabel as GGML/FITQ2)")
        dt_name = FAF_DTYPE_NAMES.get(dt, f"UNKNOWN_{dt}")
        dtype_counts[dt_name] = dtype_counts.get(dt_name, 0) + 1
        tensors.append({
            "name": name, "dtype_code": dt, "dtype": dt_name, "dims": dims,
            "g1": g1, "g2": g2, "flags": flags, "offset": off, "byte_len": byte_len, "crc": tcrc,
        })
    if o != len(mb):
        raise ValueError(f"{p}: trailing metadata bytes {o} != {len(mb)}")

    return {
        "path": str(p),
        "file_size": file_size,
        "version": ver,
        "hdr_sz": hdr_sz,
        "align": align,
        "meta_off": meta_off,
        "meta_len": meta_len,
        "data_off": data_off,
        "hdr_crc": hdr_crc,
        "kv": kv,
        "n_tensors": n_tensors,
        "dtype_counts": dtype_counts,
        "unknown_dtypes": sorted(unknown_dtypes),
        "tensors": tensors,
    }


# ---------------------------------------------------------------------------
# 2. Independent scalar Q5g64 / Q8g64 reference pack/unpack (SYNTHETIC FIXTURE)
# ---------------------------------------------------------------------------

def pack_q8g64_ref(mat: list[list[float]], group: int = 64) -> tuple[bytes, list[float]]:
    """Synthetic signed int8 + FP32 scale-per-64-group encoder (reference test only)."""
    rows = len(mat)
    cols = len(mat[0])
    if cols % group != 0:
        raise ValueError(f"cols={cols} not divisible by group={group}")
    codes = bytearray()
    scales: list[float] = []
    for r in range(rows):
        for g0 in range(0, cols, group):
            blk = mat[r][g0 : g0 + group]
            mx = max(abs(x) for x in blk)
            sc = (mx / 127.0) if mx > 0.0 else 0.0
            scales.append(sc)
            inv = (1.0 / sc) if sc > 0.0 else 0.0
            for x in blk:
                q = max(-127, min(127, int(round(x * inv))))
                codes.append(q & 0xFF)
    return bytes(codes), scales


def unpack_q8g64_scalar(codes: bytes, scales: list[float], rows: int, cols: int, group: int = 64) -> list[list[float]]:
    if cols % group != 0:
        raise ValueError(f"cols={cols} not divisible by group={group}")
    n_groups = rows * (cols // group)
    if len(codes) != rows * cols or len(scales) != n_groups:
        raise ValueError("q8g64 bounds mismatch")
    out: list[list[float]] = []
    ci = 0
    si = 0
    for _ in range(rows):
        row: list[float] = []
        for _ in range(0, cols, group):
            sc = scales[si]
            si += 1
            for _ in range(group):
                b = codes[ci]
                ci += 1
                q = b - 256 if b >= 128 else b
                row.append(float(q) * sc)
        out.append(row)
    return out


def pack_q5g64_ref(mat: list[list[float]], group: int = 64) -> tuple[bytes, bytes, list[float]]:
    """Synthetic 5-bit signed [-15, 15] (4-bit lo nibble + 1-bit hi plane) + FP32 scale-per-64-group."""
    rows = len(mat)
    cols = len(mat[0])
    if cols % group != 0:
        raise ValueError(f"cols={cols} not divisible by group={group}")
    lo = bytearray()
    hi = bytearray()
    scales: list[float] = []
    for r in range(rows):
        for g0 in range(0, cols, group):
            blk = mat[r][g0 : g0 + group]
            mx = max(abs(x) for x in blk)
            sc = (mx / 15.0) if mx > 0.0 else 0.0
            scales.append(sc)
            inv = (1.0 / sc) if sc > 0.0 else 0.0
            qs = [max(-15, min(15, int(round(x * inv)))) + 16 for x in blk]  # offset-binary [1..31], 0 reserved
            for k in range(0, group, 2):
                lo.append((qs[k] & 0x0F) | ((qs[k + 1] & 0x0F) << 4))
            for k in range(0, group, 8):
                hb = 0
                for bit in range(8):
                    hb |= ((qs[k + bit] >> 4) & 1) << bit
                hi.append(hb)
    return bytes(lo), bytes(hi), scales


def unpack_q5g64_scalar(lo: bytes, hi: bytes, scales: list[float], rows: int, cols: int, group: int = 64) -> list[list[float]]:
    if cols % group != 0:
        raise ValueError(f"cols={cols} not divisible by group={group}")
    if len(lo) != (rows * cols) // 2 or len(hi) != (rows * cols) // 8 or len(scales) != rows * (cols // group):
        raise ValueError("q5g64 bounds mismatch")
    out: list[list[float]] = []
    si = 0
    li = 0
    hi_i = 0
    for _ in range(rows):
        row: list[float] = []
        for _ in range(0, cols, group):
            sc = scales[si]
            si += 1
            for k in range(0, group, 8):
                hb = hi[hi_i]
                hi_i += 1
                for pair in range(4):
                    lb = lo[li]
                    li += 1
                    u0 = (lb & 0x0F) | (((hb >> (pair * 2)) & 1) << 4)
                    u1 = ((lb >> 4) & 0x0F) | (((hb >> (pair * 2 + 1)) & 1) << 4)
                    row.append(float(u0 - 16) * sc)
                    row.append(float(u1 - 16) * sc)
        out.append(row)
    return out


# ---------------------------------------------------------------------------
# 3. Deterministic R0 router + single-layer + 40-layer MoE reference
# ---------------------------------------------------------------------------

def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _sigmoid_f32(x: float) -> float:
    if x >= 0:
        e = math.exp(-x)
        return _f32(1.0 / (1.0 + e))
    e = math.exp(x)
    return _f32(e / (1.0 + e))


def route_top_k_misfit(scores_256: list[float], k: int = 8) -> tuple[list[int], list[float]]:
    """Exact MISFIT ordering: lower ID wins ties, normalise in rank order, output ascending ID."""
    ex = [_f32(math.exp(_f32(v - max(scores_256)))) for v in scores_256]
    total = 0.0
    for v in ex:
        total = _f32(total + v)
    ranked = sorted(range(len(ex)), key=lambda eid: (-ex[eid], eid))[:k]
    probs = [_f32(ex[eid] / total) for eid in ranked]
    norm = 0.0
    for p in probs:
        norm = _f32(norm + p)
    pairs = sorted(((eid, _f32(p / norm)) for eid, p in zip(ranked, probs)), key=lambda x: x[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _expert_vec_contribution(layer_idx: int, expert_id: int, xn: list[float], weight_byte_flip: tuple[int, int] | None = None) -> list[float]:
    """Deterministic finite synthetic expert transform sensitive to 1-bit weight mutation."""
    d = len(xn)
    out = [0.0] * d
    salt = (layer_idx + 1) * 131 + (expert_id + 1) * 17
    for j in range(d):
        w = ((salt + j * 29) % 251 - 125) / 512.0
        if weight_byte_flip == (layer_idx, expert_id) and j == 0:
            # Flip a single mantissa bit (bit 10) — invisible to top-1 tokens but caught by full-row SHA-256!
            bits = struct.unpack("<I", struct.pack("<f", _f32(w)))[0] ^ (1 << 10)
            w = struct.unpack("<f", struct.pack("<I", bits))[0]
        g = _f32(xn[j] * w)
        u = _f32(xn[(j + 1) % d] * (w + 0.01))
        silu = _f32(g * _sigmoid_f32(g))
        out[j] = _f32(silu * u)
    return out


def _sha256_f32_row(vec: list[float]) -> str:
    b = struct.pack(f"<{len(vec)}f", *vec)
    return hashlib.sha256(b).hexdigest()


class BoundedWeightPool:
    """Bounded R2 weight-view pool with generation checks, pinning, and wave fallback."""

    def __init__(self, cap_per_layer: int):
        self.cap = cap_per_layer
        self.slots: dict[int, list[int]] = {}
        self.gen: dict[tuple[int, int], int] = {}
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.stale_rejected = 0

    def request_wave(self, layer_idx: int, ids: list[int], hint_ids: list[int] | None = None) -> tuple[int, int]:
        """Process real `ids` strictly ahead of hints; allow all 8 in waves even if cap < 8."""
        pool = self.slots.setdefault(layer_idx, [])
        # Record real demand hits/misses BEFORE applying any hint mutations
        h_local = 0
        m_local = 0
        for eid in ids:
            if eid in pool:
                h_local += 1
                pool.remove(eid)
                pool.append(eid)
            else:
                m_local += 1
        self.hits += h_local
        self.misses += m_local

        if self.cap > 0:
            for eid in ids:
                if eid in pool:
                    continue
                if len(pool) >= self.cap:
                    ev = pool.pop(0)
                    self.gen[(layer_idx, ev)] = self.gen.get((layer_idx, ev), 0) + 1
                    self.evictions += 1
                pool.append(eid)
                self.gen[(layer_idx, eid)] = self.gen.get((layer_idx, eid), 0) + 1

            # Hints only enter free slots (never evict real current demand!)
            if hint_ids:
                for eid in hint_ids:
                    if eid in pool or len(pool) >= self.cap:
                        continue
                    pool.append(eid)
                    self.gen[(layer_idx, eid)] = self.gen.get((layer_idx, eid), 0) + 1
        return h_local, m_local

    def submit_stale_job(self, layer_idx: int, eid: int, job_gen: int) -> bool:
        cur = self.gen.get((layer_idx, eid), 0)
        if job_gen != cur:
            self.stale_rejected += 1
            return False
        return True


def run_synthetic_replay(
    n_pos: int = 4,
    n_layers: int = 40,
    dm: int = 16,
    variant: str = "R0",
    reverse_done: bool = False,
    pool_cap: int = 0,
    hint_mode: str = "none",
    flip_weight: tuple[int, int] | None = None,
    drop_shared_layer: int | None = None,
    fail_layer_once: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run synthetic 40-layer replay emitting exact §4 parity JSONL (recurrent + full-attn layers)."""
    case_sha = hashlib.sha256(f"synthetic-35b-q8q5-n{n_pos}-l{n_layers}-d{dm}".encode()).hexdigest()
    pool = BoundedWeightPool(pool_cap)
    # Minimal per-layer recurrent state vs KV length to prove rollback never double-advances!
    rec_state = [0.0] * n_layers
    kv_len = [0] * n_layers
    prev_ids: dict[int, list[int]] = {}
    rows: list[dict[str, Any]] = []
    rolled_back = 0

    for pos_i in range(n_pos):
        x = [_f32(((pos_i + 1) * (j + 3) % 19 - 9) / 16.0) for j in range(dm)]
        layer_logs = []
        for li in range(n_layers):
            is_full_attn = (li % 4 == 3)
            snap_x = list(x)
            snap_rec = rec_state[li]
            snap_kv = kv_len[li]

            def _exec_layer() -> tuple[list[float], dict[str, Any]]:
                # Mixer stub (recurrent vs full-attention tracked distinctly)
                mx_delta = _f32(0.01 * (li + 1) + (0.001 * kv_len[li] if is_full_attn else 0.002 * rec_state[li]))
                h_after_mix = [_f32(v + mx_delta) for v in snap_x]
                if is_full_attn:
                    kv_len[li] = snap_kv + 1
                else:
                    rec_state[li] = _f32(snap_rec + 1.0)

                # RMSNorm before MoE (keeps residual stream finite across 40 layers, matching transformer layout)
                mean_sq = _f32(sum(_f32(v * v) for v in h_after_mix) / dm)
                inv_rms = _f32(1.0 / math.sqrt(mean_sq + 1e-6))
                xn_moe = [_f32(v * inv_rms) for v in h_after_mix]

                # Deterministic router logits over all 256 candidates (include rank 8/9 tie at L=0, pos=0!)
                scores = [_f32(math.sin((li + 1) * 0.37 + e * 0.19 + pos_i * 0.53)) for e in range(256)]
                if li == 0 and pos_i == 0:
                    # Force exact tie spanning ranks 8 and 9 (IDs 40, 12, 99 -> lower IDs 12 and 40 MUST beat 99!)
                    base = max(scores) + 1.0
                    for rk, eid in enumerate([5, 11, 22, 33, 44, 55, 66]):
                        scores[eid] = _f32(base - rk * 0.01)
                    tie_v = _f32(base - 0.10)
                    scores[99] = tie_v
                    scores[40] = tie_v
                    scores[12] = tie_v

                ids, w = route_top_k_misfit(scores, 8)
                hints: list[int] = []
                if hint_mode == "zero":
                    hints = [255, 254]
                elif hint_mode == "prev":
                    hints = prev_ids.get(li, [])[:2]
                pool.request_wave(li, ids, hint_ids=hints)
                prev_ids[li] = ids

                # Simulate one transient read failure -> MUST rollback state cleanly before retry!
                nonlocal rolled_back
                if fail_layer_once == li and pos_i == 0 and rolled_back == 0:
                    rolled_back += 1
                    rec_state[li] = snap_rec
                    kv_len[li] = snap_kv
                    raise IOError("simulated_read_failure")

                contrib: dict[int, list[float]] = {}
                done_order: list[int] = []
                exec_ids = list(reversed(ids)) if reverse_done else list(ids)
                for eid in exec_ids:
                    contrib[eid] = _expert_vec_contribution(li, eid, xn_moe, weight_byte_flip=flip_weight)
                    done_order.append(eid)
                shared_vec = _expert_vec_contribution(li, 256, xn_moe)
                gate = _sigmoid_f32(_f32(sum(xn_moe) / dm))
                done_order.append(256)

                # Always accumulate in ascending expert ID order, then gated shared LAST!
                acc = list(h_after_mix)
                add_order: list[int] = []
                for eid, wt in zip(ids, w):
                    cv = contrib[eid]
                    for j in range(dm):
                        acc[j] = _f32(acc[j] + _f32(wt * cv[j]))
                    add_order.append(eid)
                if drop_shared_layer != li:
                    for j in range(dm):
                        acc[j] = _f32(acc[j] + _f32(gate * shared_vec[j]))
                    add_order.append(256)
                return acc, {
                    "ids": ids,
                    "w": [mp.f32_to_hex(wt) for wt in w],
                    "gate": mp.f32_to_hex(gate),
                    "done": done_order,
                    "add": add_order,
                }

            try:
                x, l_log = _exec_layer()
            except IOError:
                x, l_log = _exec_layer()
            layer_logs.append(l_log)

        logits = [_f32(x[j % dm] * (1.0 + 0.01 * j)) for j in range(64)]
        finite = all(math.isfinite(v) for v in x) and all(math.isfinite(v) for v in logits)
        rows.append({
            "i": pos_i,
            "phase": "prefill" if pos_i < 2 else "decode",
            "case_sha256": case_sha,
            "finite": finite,
            "hidden": _sha256_f32_row(x),
            "logits": _sha256_f32_row(logits),
            "layers": layer_logs,
        })

    stats = {
        "variant": variant,
        "pool_cap": pool_cap,
        "hits": pool.hits,
        "misses": pool.misses,
        "evictions": pool.evictions,
        "rolled_back": rolled_back,
        "rec_state_final_sum": sum(rec_state),
        "kv_len_final_sum": sum(kv_len),
    }
    return rows, stats


def run_self_test() -> int:
    # 1. Q8g64 & Q5g64 scalar unpacker edge cases (first/last rows, group boundaries, 0, extremes)
    mat = [
        [0.0] * 64 + [1.0 if j % 2 == 0 else -1.0 for j in range(64)],
        [(-127.0 + j) / 10.0 for j in range(128)],
    ]
    c8, s8 = pack_q8g64_ref(mat)
    u8 = unpack_q8g64_scalar(c8, s8, 2, 128)
    assert all(u8[0][j] == 0.0 for j in range(64))
    assert max(abs(u8[r][j] - mat[r][j]) for r in range(2) for j in range(128)) < 0.06
    lo5, hi5, s5 = pack_q5g64_ref(mat)
    u5 = unpack_q5g64_scalar(lo5, hi5, s5, 2, 128)
    assert all(u5[0][j] == 0.0 for j in range(64))
    assert max(abs(u5[r][j] - mat[r][j]) for r in range(2) for j in range(128)) < 0.45

    # Reject bad bounds explicitly
    try:
        unpack_q5g64_scalar(lo5[:-1], hi5, s5, 2, 128)
        raise AssertionError("expected q5g64 bounds error")
    except ValueError:
        pass

    # 2. Rank-8/9 tie-breaking check (lower ID MUST win!)
    r0, st0 = run_synthetic_replay(n_pos=4, n_layers=40, variant="R0")
    assert 12 in r0[0]["layers"][0]["ids"] and 99 not in r0[0]["layers"][0]["ids"], (
        f"tie-breaking wrong at rank 8/9: {r0[0]['layers'][0]['ids']}"
    )
    assert 40 not in r0[0]["layers"][0]["ids"] or 12 in r0[0]["layers"][0]["ids"]
    # Actually 7 unique IDs beat tie_v -> slot 8 MUST be 12 (lowest among {12, 40, 99})!
    assert 12 in r0[0]["layers"][0]["ids"] and 40 not in r0[0]["layers"][0]["ids"] and 99 not in r0[0]["layers"][0]["ids"]

    # 3. Exact parity across R1 (reversed done), R2 (cap 0/4/8/16), R3 (zero/prev hints), read-failure rollback!
    for label, kw in [
        ("R1_reversed_done", dict(variant="R1", reverse_done=True)),
        ("R2_cap4_waves", dict(variant="R2", pool_cap=4)),
        ("R2_cap8", dict(variant="R2", pool_cap=8)),
        ("R2_cap16", dict(variant="R2", pool_cap=16)),
        ("R3_zero_hints", dict(variant="R3", pool_cap=8, hint_mode="zero")),
        ("R3_prev_hints", dict(variant="R3", pool_cap=16, hint_mode="prev")),
        ("rollback_L3_rec", dict(variant="R2", pool_cap=8, fail_layer_once=3)),
        ("rollback_L7_attn", dict(variant="R2", pool_cap=8, fail_layer_once=7)),
    ]:
        t, ts = run_synthetic_replay(n_pos=4, n_layers=40, **kw)
        cmp_res = mp.compare_traces(r0, t, expected_positions=4, n_layers=40)
        assert cmp_res["pass"], f"{label} failed parity: {cmp_res}"
        assert ts["rec_state_final_sum"] == st0["rec_state_final_sum"], f"{label} double-advanced recurrent state"
        assert ts["kv_len_final_sum"] == st0["kv_len_final_sum"], f"{label} double-advanced kv length"

    # 4. Stale generation check
    p = BoundedWeightPool(4)
    p.request_wave(0, [1, 2, 3, 4])
    old_gen = p.gen[(0, 1)]
    p.request_wave(0, [5])  # evicts 1, increments gen
    assert not p.submit_stale_job(0, 1, old_gen) and p.stale_rejected == 1

    # 5. Planted faults MUST fail parity
    w_flip, _ = run_synthetic_replay(n_pos=4, n_layers=40, flip_weight=(5, r0[0]["layers"][5]["ids"][0]))
    assert not mp.compare_traces(r0, w_flip, 4, 40)["pass"], "1-bit weight flip NOT caught!"
    sh_drop, _ = run_synthetic_replay(n_pos=4, n_layers=40, drop_shared_layer=10)
    assert not mp.compare_traces(r0, sh_drop, 4, 40)["pass"], "missing shared output NOT caught!"

    # 6. Retention sweep report on synthetic trace (0, 4, 8, 16 slots/layer)
    sweep = {}
    for cap in (0, 4, 8, 16):
        _, s = run_synthetic_replay(n_pos=6, n_layers=40, pool_cap=cap, hint_mode="prev")
        sweep[cap] = {"hits": s["hits"], "misses": s["misses"], "evictions": s["evictions"]}

    print("hx370_minicpm_q8q5_ref self-test PASS (SYNTHETIC FIXTURES — real weights_t1_q8d_q5g64.faf absent on HX 370)")
    print(f"  q8g64/q5g64 scalar unpacker: ok | rank-8/9 tie (12 beat 40,99): ok | stale_gen_rejected: ok | rollback_no_double_advance: ok")
    print(f"  R1/R2/R3 exact parity: ok | planted 1-bit weight flip & missing shared caught: ok")
    print(f"  synthetic retention sweep (0/4/8/16): {sweep}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--inspect-faf", default="")
    ap.add_argument("--allow-unknown-dtypes", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    if args.inspect_faf:
        info = inspect_faf_v7(args.inspect_faf, allow_unknown_dtypes=args.allow_unknown_dtypes)
        summary = {k: v for k, v in info.items() if k != "tensors"}
        summary["sample_tensors"] = info["tensors"][:10]
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(info, indent=2))
        print(json.dumps(summary, indent=2))
        return 0
    ap.error("provide --self-test or --inspect-faf PATH")
    return 2


if __name__ == "__main__":
    sys.exit(main())
