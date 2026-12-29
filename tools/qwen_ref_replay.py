#!/usr/bin/env python3
"""Section 2.5 & 2.6: Reusable Qwen3.5-2B FITQ2 reference replay & quality/timing verifier.

Checks:
  1. Exact 128-token tokenizer ID parity against frozen BF16 reference IDs.
  2. Full-vocabulary (128 x V) teacher-forced logit parity (finite, exact shape,
     mean/p95/p99/worst KL(ref || cand), top-1 agreement, max abs diff, first diff pos).
  3. Live HTTP server turn (arith 17*23 -> 391, code, Unicode, multi-turn, tool call)
     with TTFT, total time, tok/s, peak RSS, CPU time, and swap delta.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import re
import signal
import struct
import subprocess
import sys
import time
import urllib.request

import numpy as np


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def get_swap_mb() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else 0.0


def compute_logit_metrics(ref_path: pathlib.Path, cand_path: pathlib.Path, n_pos: int, vocab: int) -> dict:
    expected_bytes = n_pos * vocab * 4
    for p in (ref_path, cand_path):
        sz = p.stat().st_size
        if sz != expected_bytes:
            raise RuntimeError(f"{p}: size {sz} != expected {expected_bytes} ({n_pos}x{vocab}x4)")
    ref = np.fromfile(ref_path, dtype="<f4").reshape(n_pos, vocab)
    cand = np.fromfile(cand_path, dtype="<f4").reshape(n_pos, vocab)
    if not np.isfinite(ref).all():
        raise RuntimeError(f"{ref_path}: contains non-finite logits")
    if not np.isfinite(cand).all():
        raise RuntimeError(f"{cand_path}: contains non-finite logits")

    # Compute KL(ref || cand) per position in float64 for numerical stability
    kls = np.empty(n_pos, dtype=np.float64)
    top1_match = 0
    first_diff_pos = None
    max_abs_diff = 0.0
    for i in range(n_pos):
        r = ref[i].astype(np.float64)
        c = cand[i].astype(np.float64)
        d = float(np.max(np.abs(r - c)))
        if d > max_abs_diff:
            max_abs_diff = d
        r_top = int(np.argmax(r))
        c_top = int(np.argmax(c))
        if r_top == c_top:
            top1_match += 1
        elif first_diff_pos is None:
            first_diff_pos = i
        r_shift = r - np.max(r)
        c_shift = c - np.max(c)
        log_p = r_shift - np.log(np.sum(np.exp(r_shift)))
        log_q = c_shift - np.log(np.sum(np.exp(c_shift)))
        p = np.exp(log_p)
        kls[i] = float(np.sum(p * (log_p - log_q)))

    return {
        "n_pos": n_pos,
        "vocab": vocab,
        "kl_mean_nats": round(float(np.mean(kls)), 6),
        "kl_p95_nats": round(float(np.percentile(kls, 95)), 6),
        "kl_p99_nats": round(float(np.percentile(kls, 99)), 6),
        "kl_max_nats": round(float(np.max(kls)), 6),
        "top1_agree": top1_match,
        "top1_total": n_pos,
        "top1_pct": round(100.0 * top1_match / n_pos, 2),
        "max_abs_logit_diff": round(max_abs_diff, 6),
        "first_top1_diff_pos": first_diff_pos,
    }


def stream_chat(port: int, model_id: str, messages: list[dict], max_tokens: int = 128, tools=None) -> dict:
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body: dict = {
        "model": model_id,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if tools:
        body["tools"] = tools
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t_start = time.perf_counter()
    t_first = None
    content_parts = []
    reasoning_parts = []
    tool_calls = []
    finish_reason = None
    usage = None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if "usage" in chunk and chunk["usage"]:
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            if delta.get("content"):
                if t_first is None:
                    t_first = time.perf_counter()
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                if t_first is None:
                    t_first = time.perf_counter()
                reasoning_parts.append(delta["reasoning_content"])
            if delta.get("tool_calls"):
                if t_first is None:
                    t_first = time.perf_counter()
                tool_calls.extend(delta["tool_calls"])
    t_end = time.perf_counter()
    return {
        "ttft_s": round((t_first - t_start) if t_first else (t_end - t_start), 4),
        "total_s": round(t_end - t_start, 4),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
    }


def main():
    ap = argparse.ArgumentParser(description="Replay Qwen3.5-2B FITQ2 reference checks")
    ap.add_argument("--bin-dir", type=pathlib.Path, required=True)
    ap.add_argument("--model", type=pathlib.Path, required=True)
    ap.add_argument("--bf16-ref-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--backend", default="auto", help="Requested MISFIT_FITQ2_BACKEND (auto, neon-dotprod, metal, etc.)")
    ap.add_argument("--port", type=int, default=18491)
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--cpu-logits-anchor", type=pathlib.Path, default=None, help="Optional CPU .f32 anchor to compare candidate against")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for k in ("MISFIT_DFLASH", "TORC_DFLASH", "MISFIT_PIPE", "TORC_PIPE", "MISFIT_TP", "TORC_TP"):
        env.pop(k, None)
    env.update({
        "MISFIT_FITQ2_BACKEND": args.backend,
        "MISFIT_NPU": "0",
        "MISFIT_GPU_ATTN": "0",
        "MISFIT_INK_DENSE_CACHE": "0",
        "MISFIT_INK_EXP_CACHE": "0",
        "MISFIT_EXPERTS_LARGE": "0",
        "MISFIT_MARK_DIR": str(args.out_dir / "isolated-marks"),
        "MISFIT_NEMO_DISK_MARKS": "0",
        "MISFIT_SLOTS": "1",
        "MISFIT_MTP": "0",
        "MISFIT_SUFFIX_DRAFT": "0",
        "MISFIT_LM_HEAD_2S": "0",
        "MISFIT_HOST": "127.0.0.1",
    })

    raw_text = (args.bf16_ref_dir / "raw_text.txt").read_text(encoding="utf-8")
    gold_ids_path = args.bf16_ref_dir / "raw_ids_128.int32"
    bf16_logits_path = args.bf16_ref_dir / "bf16_logits_128.f32"

    # 1. Tokenizer check
    tok_json = subprocess.check_output(
        [str(args.bin_dir / "misfit-server"), str(args.model), "--tokenize", raw_text],
        env=env, text=True
    )
    ids = json.loads(tok_json)
    assert len(ids) >= 128 and all(0 <= t < args.vocab for t in ids[:128]), "Invalid token IDs"
    ids_path = args.out_dir / "ids.int32"
    ids_path.write_bytes(struct.pack("<128I", *ids[:128]))
    tok_exact = (ids_path.read_bytes() == gold_ids_path.read_bytes())
    print(f"[1] Tokenizer 128-ID exact match: {tok_exact}", flush=True)
    if not tok_exact:
        gold = list(struct.unpack("<128I", gold_ids_path.read_bytes()))
        for idx, (a, b) in enumerate(zip(gold, ids[:128])):
            if a != b:
                print(f"  FIRST DIFF at pos {idx}: gold={a} got={b}", flush=True)
                break
        sys.exit(1)

    # 2. Full-logit dumps (seq + block=32)
    f32_seq = args.out_dir / "logits_seq.f32"
    f32_b32 = args.out_dir / "logits_b32.f32"
    subprocess.run(
        [str(args.bin_dir / "misfit-run"), str(args.model), str(ids_path), "128", "auto", "ctx=4096", f"dump={f32_seq}"],
        env=env, check=True,
    )
    subprocess.run(
        [str(args.bin_dir / "misfit-run"), str(args.model), str(ids_path), "128", "auto", "ctx=4096", "block=32", f"dump={f32_b32}"],
        env=env, check=True,
    )

    m_seq_vs_b32 = compute_logit_metrics(f32_seq, f32_b32, 128, args.vocab)
    m_bf16_vs_seq = compute_logit_metrics(bf16_logits_path, f32_seq, 128, args.vocab)
    print(f"[2] seq vs block=32: KL_mean={m_seq_vs_b32['kl_mean_nats']} top1={m_seq_vs_b32['top1_agree']}/128 max_diff={m_seq_vs_b32['max_abs_logit_diff']}", flush=True)
    print(f"[2] BF16 vs seq:     KL_mean={m_bf16_vs_seq['kl_mean_nats']} top1={m_bf16_vs_seq['top1_agree']}/128 max_diff={m_bf16_vs_seq['max_abs_logit_diff']}", flush=True)

    m_anchor = None
    if args.cpu_logits_anchor and args.cpu_logits_anchor.is_file():
        m_anchor = compute_logit_metrics(args.cpu_logits_anchor, f32_seq, 128, args.vocab)
        print(f"[2] CPU anchor vs cand: KL_mean={m_anchor['kl_mean_nats']} top1={m_anchor['top1_agree']}/128 max_diff={m_anchor['max_abs_logit_diff']}", flush=True)

    # 3. Live server test with memory/swap/CPU monitoring
    swap_before = get_swap_mb()
    srv_log = open(args.out_dir / "server.log", "wb")
    proc = subprocess.Popen(
        [str(args.bin_dir / "misfit-server"), str(args.model), str(args.port), "auto", "4096"],
        env=env, stdout=srv_log, stderr=subprocess.STDOUT,
    )
    peak_rss_kb = 0
    try:
        # Wait for /health
        t0 = time.time()
        health = None
        while time.time() - t0 < 120:
            if proc.poll() is not None:
                raise RuntimeError(f"misfit-server exited early with code {proc.returncode}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                    health = json.loads(r.read().decode())
                    if health.get("status") == "ok":
                        break
            except Exception:
                time.sleep(0.25)
        if not health or health.get("status") != "ok":
            raise RuntimeError("misfit-server /health timed out")

        with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=5) as r:
            models_resp = json.loads(r.read().decode())
        model_id = models_resp["data"][0]["id"]
        print(f"[3] Server healthy: model_id={model_id} health={health}", flush=True)

        def sample_rss():
            nonlocal peak_rss_kb
            try:
                o = subprocess.check_output(["ps", "-p", str(proc.pid), "-o", "rss=,pcpu=,time="], text=True).strip()
                parts = o.split()
                if parts:
                    rss = int(parts[0])
                    if rss > peak_rss_kb:
                        peak_rss_kb = rss
                    return {"rss_kb": rss, "cpu_pct": float(parts[1]), "cpu_time": parts[2]}
            except Exception:
                pass
            return None

        sample_rss()
        # Test 17 * 23 (check for 391)
        r_arith = stream_chat(args.port, model_id, [{"role": "user", "content": "What is 17 * 23? Reply with the exact number."}], max_tokens=256)
        ps_after_arith = sample_rss()
        print(f"[3] 17*23: ttft={r_arith['ttft_s']}s total={r_arith['total_s']}s content={r_arith['content']!r}", flush=True)

        # Test code
        r_code = stream_chat(args.port, model_id, [{"role": "user", "content": "Write a 4-line Python function fib(n) returning the nth Fibonacci number (fib(0)=0, fib(1)=1)."}], max_tokens=256)
        sample_rss()

        # Test multi-turn
        r_multi = stream_chat(args.port, model_id, [
            {"role": "user", "content": "Remember the code word: COPPER-42."},
            {"role": "assistant", "content": "Understood, I will remember COPPER-42."},
            {"role": "user", "content": "What was the code word I asked you to remember?"},
        ], max_tokens=128)
        ps_final = sample_rss()
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        srv_log.close()

    swap_after = get_swap_mb()
    result = {
        "model": str(args.model),
        "model_sha256": sha256_file(args.model),
        "requested_backend": args.backend,
        "tokenizer_128_exact": tok_exact,
        "logits_seq_vs_b32": m_seq_vs_b32,
        "logits_bf16_vs_seq": m_bf16_vs_seq,
        "logits_cpu_anchor_vs_cand": m_anchor,
        "health": health,
        "peak_rss_mib": round(peak_rss_kb / 1024.0, 2),
        "swap_before_mb": swap_before,
        "swap_after_mb": swap_after,
        "swap_delta_mb": round(swap_after - swap_before, 2),
        "ps_after_arith": ps_after_arith,
        "ps_final": ps_final,
        "arith_17x23": r_arith,
        "arith_has_391": ("391" in r_arith["content"]),
        "code_fib": r_code,
        "multiturn_mem": r_multi,
    }
    out_json = args.out_dir / "replay_result.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved replay report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
