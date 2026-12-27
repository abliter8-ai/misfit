#!/usr/bin/env python3
"""Check compiled ARM64 FITQ2 NEON kernels for inner-loop FP/NEON stack spills.

Disassembles every `neon_fitq2::{usdot_m1_code,usmmla_m2_code,usmmla_m4_code,usmmla_general_code}`
symbol in an ELF binary (e.g. `target/release/torc-server`) and checks every
innermost loop containing `usdot` or `usmmla` for `[sp` vector/FP loads/stores.

Exits 0 if inner-loop FP/NEON spills <= `--max-spills` (default 0), else 1.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

FAMILIES = ("usdot_m1_code", "usmmla_m2_code", "usmmla_m4_code", "usmmla_general_code")
MAC_MNEMONICS = frozenset(("usdot", "usmmla", "smmla", "ummla", "sdot", "udot"))
INSN_RE = re.compile(r"\s*([0-9a-f]+):\s+[0-9a-f]+\s+(.*)")
BRANCH_RE = re.compile(
    r"(?:b(?:\.\w+)?\s+|(?:cbz|cbnz)\s+\w+,\s+|(?:tbz|tbnz)\s+\w+,\s+#?\w+,\s+)(?:0x)?([0-9a-f]+)\b"
)
VEC_SP_RE = re.compile(r"\b(str|ldr|stp|ldp)\s+[qds]\d+,.*\[sp")


def _objdump_sym_flag() -> str:
    ver = subprocess.check_output(["objdump", "--version"], text=True, stderr=subprocess.STDOUT)
    return "--disassemble-symbols" if "LLVM" in ver or "Apple" in ver else "--disassemble"


def audit_binary(bin_path: str, max_loop_insns: int = 240) -> tuple[int, int, list[tuple[str, list[tuple[int, str]]]]]:
    nm_out = subprocess.check_output(["nm", bin_path], text=True)
    targets: list[str] = []
    for line in nm_out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] in ("T", "t") and "neon_fitq2" in parts[2]:
            if any(fam in parts[2] for fam in FAMILIES):
                targets.append(parts[2])

    sym_flag = _objdump_sym_flag()
    offenders: list[tuple[str, list[tuple[int, str]]]] = []
    total_spills = 0
    for sym in targets:
        asm = subprocess.check_output(["objdump", "-d", f"{sym_flag}={sym}", bin_path], text=True)
        addr_idx: dict[int, int] = {}
        insns: list[tuple[int, str]] = []
        for line in asm.splitlines():
            m = INSN_RE.match(line)
            if m:
                addr = int(m.group(1), 16)
                addr_idx[addr] = len(insns)
                insns.append((addr, m.group(2).strip()))

        # Collect all backward-branch loop ranges `[lo, hi]`
        loops: list[tuple[int, int]] = []
        for idx, (_addr, op) in enumerate(insns):
            mb = BRANCH_RE.match(op)
            if not mb:
                continue
            tgt = int(mb.group(1), 16)
            if tgt in addr_idx and addr_idx[tgt] < idx:
                loops.append((addr_idx[tgt], idx))

        # Keep ONLY innermost compute loops whose instruction mnemonics include `usdot`/`usmmla`
        compute_loops = [
            (lo, hi)
            for (lo, hi) in loops
            if (hi - lo + 1) <= max_loop_insns
            and any((b[1].split(None, 1)[0] in MAC_MNEMONICS) for b in insns[lo : hi + 1])
        ]
        innermost = [
            (lo, hi)
            for (lo, hi) in compute_loops
            if not any((o_lo >= lo and o_hi <= hi and (o_lo, o_hi) != (lo, hi)) for (o_lo, o_hi) in compute_loops)
        ]

        seen_addrs: set[int] = set()
        spills: list[tuple[int, str]] = []
        for lo, hi in innermost:
            for baddr, bop in insns[lo : hi + 1]:
                if baddr not in seen_addrs and VEC_SP_RE.search(bop):
                    seen_addrs.add(baddr)
                    spills.append((baddr, bop))

        if spills:
            total_spills += len(spills)
            offenders.append((sym, spills))

    return len(targets), total_spills, offenders


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit ARM64 FITQ2 NEON kernels for inner-loop vector spills.")
    ap.add_argument("binary", help="Path to compiled ARM64 ELF binary (e.g. target/release/torc-server)")
    ap.add_argument("--max-spills", type=int, default=0, help="Maximum allowed total inner-loop FP/NEON spills (default: 0)")
    args = ap.parse_args()

    n_syms, total_spills, offenders = audit_binary(args.binary)
    if n_syms == 0:
        print(f"ERROR: no neon_fitq2 kernel symbols found in {args.binary}", file=sys.stderr)
        return 2

    print(f"Audited {n_syms} ARM64 FITQ2 kernel symbols in {args.binary}: {total_spills} inner-loop FP/NEON spills")
    for sym, spills in offenders:
        print(f"  {sym}: {len(spills)} spills")
        for addr, op in spills[:6]:
            print(f"    {addr:x}: {op}")

    if total_spills > args.max_spills:
        print(f"FAIL: {total_spills} > --max-spills {args.max_spills}", file=sys.stderr)
        return 1
    print("PASS: zero-spill gate satisfied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
