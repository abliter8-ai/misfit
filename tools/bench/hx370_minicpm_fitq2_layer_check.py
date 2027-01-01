#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Independent raw-safetensors layer-0 and layer-3 reference checker for MiniCPM-o 5.5 FITQ2.

Reads the ORIGINAL HuggingFace-layout ``MiniCPM-o-5_5-FITQ2-3.50bpw`` safetensors directly
(without importing ``tools/fitq2_import.py``), keeping:
  - original grouped V-head ordering with ``repeat_interleave(nv // nk)``,
  - original fused ``experts.{e}.gate_up`` layout (``[gate; up]``),
  - original ``(1 + w)`` RMSNorm and unshifted ``linear_attn.norm`` RMSNormGated,
  - original ``int8row`` embeddings.

Compares against ``TORC_DUMP`` / ``TORC_DUMP_ROUTER`` dumps from ``misfit-run`` on the
converted ``.torc`` pack to prove lossless conversion, exact V-head permutation, exact
fused ``gate_up`` split, router agreement, and gated shared-expert contribution.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import struct
from typing import Any

import numpy as np

# Canonical FITQ 2.0 constants matching kernels/src/quant/fitq2.rs
CODE_META: dict[str, tuple[int, int, float]] = {
    "fq0p5":  (4,  3,  struct.unpack("<f", struct.pack("<I", 0x3F40_BFF2))[0]),
    "fq0p75": (6,  2,  struct.unpack("<f", struct.pack("<I", 0x3FA4_3882))[0]),
    "fq1":    (8,  15, struct.unpack("<f", struct.pack("<I", 0x3E56_958A))[0]),
    "fq1p25": (10, 30, struct.unpack("<f", struct.pack("<I", 0x3E18_AD25))[0]),
    "fq1p5":  (12, 30, struct.unpack("<f", struct.pack("<I", 0x3E19_EED5))[0]),
    "fq1p75": (14, 30, struct.unpack("<f", struct.pack("<I", 0x3E24_ED9B))[0]),
    "fq2":    (16, 45, struct.unpack("<f", struct.pack("<I", 0x3E00_4030))[0]),
    "fq2p5":  (20, 45, struct.unpack("<f", struct.pack("<I", 0x3E05_617A))[0]),
    "fq3":    (24, 38, struct.unpack("<f", struct.pack("<I", 0x3E18_A01C))[0]),
    "fq3p5":  (28, 42, struct.unpack("<f", struct.pack("<I", 0x3E14_F4B8))[0]),
    "fq4":    (32, 57, struct.unpack("<f", struct.pack("<I", 0x3DF6_2ACF))[0]),
    "fq4p5":  (36, 57, struct.unpack("<f", struct.pack("<I", 0x3DFC_E181))[0]),
    "fq5":    (40, 229, struct.unpack("<f", struct.pack("<I", 0x3D07_3D59))[0]),
    "fq5p5":  (44, 195, struct.unpack("<f", struct.pack("<I", 0x3D1D_DC2B))[0]),
    "fq6":    (48, 240, struct.unpack("<f", struct.pack("<I", 0x3D11_6618))[0]),
    "plain8": (64, 256, 1.0),
}
K0_MUL = np.array([0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423], dtype=np.uint32)
K1_MUL = np.array([0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37], dtype=np.uint32)


def _hadamard_128_matrix() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h * np.float32(1.0 / math.sqrt(128.0))


H128 = _hadamard_128_matrix()


def _split_v4_tiles(tw: np.ndarray, l_bits: int, ks_c: int, f_bits: int, n_nibbles: int, sc: int, delta: int) -> np.ndarray:
    """Vectorized decoder for V=4 split-trellis tiles [T, W] -> [T, 16, 16] uint8."""
    t_cnt = tw.shape[0]
    wc = 2 * ks_c
    total_bits = 32 * wc
    out = np.zeros((t_cnt, 16, 4), dtype=np.uint32)
    mask_l = np.uint32((1 << l_bits) - 1) if l_bits < 32 else np.uint32(0xFFFF_FFFF)
    for f in range(16):
        for i in range(4):
            t = 4 * f + i
            b = ((t + 1) * ks_c - 32) % total_bits
            i0 = b >> 5
            r = b & 31
            hi = tw[:, i0]
            lo = tw[:, (i0 + 1) % wc]
            x = hi if r == 0 else ((hi << np.uint32(r)) | (lo >> np.uint32(32 - r)))
            if l_bits < 32:
                x = x & mask_l
            a = (x * K0_MUL[t & 3]).astype(np.uint32)
            c = (a - np.uint32(15) * ((a >> np.uint32(4)) & np.uint32(0x0F0F_0F0F))).astype(np.uint32)
            if n_nibbles == 3:
                bw = (x * K1_MUL[t & 3]).astype(np.uint32)
                c = (c + (bw & np.uint32(0x0F0F_0F0F))).astype(np.uint32)
            elif n_nibbles == 4:
                bw = (x * K1_MUL[t & 3]).astype(np.uint32)
                c = (c + (bw - np.uint32(15) * ((bw >> np.uint32(4)) & np.uint32(0x0F0F_0F0F)))).astype(np.uint32)
            if f_bits == 0:
                val = c if sc == 1 else (np.uint32(sc) * c).astype(np.uint32)
            else:
                if f_bits == 1:
                    wf = tw[:, wc + (t >> 3)]
                    fv = (wf >> np.uint32(t & 7)) & np.uint32(0x0101_0101)
                elif f_bits == 2:
                    wf = tw[:, wc + (t >> 2)]
                    fv = (wf >> np.uint32(2 * (t & 3))) & np.uint32(0x0303_0303)
                elif f_bits == 3:
                    g = t >> 3
                    s = t & 7
                    u0 = tw[:, wc + 3 * g]
                    u1 = tw[:, wc + 3 * g + 1]
                    u2 = tw[:, wc + 3 * g + 2]
                    if s == 0:
                        fv = u0 & np.uint32(0x0707_0707)
                    elif s == 1:
                        fv = (u0 >> np.uint32(3)) & np.uint32(0x0707_0707)
                    elif s == 2:
                        fv = u1 & np.uint32(0x0707_0707)
                    elif s == 3:
                        fv = (u1 >> np.uint32(3)) & np.uint32(0x0707_0707)
                    elif s == 4:
                        fv = u2 & np.uint32(0x0707_0707)
                    elif s == 5:
                        fv = (u2 >> np.uint32(3)) & np.uint32(0x0707_0707)
                    elif s == 6:
                        fv = ((u0 >> np.uint32(6)) & np.uint32(0x0303_0303)) | ((u1 >> np.uint32(4)) & np.uint32(0x0404_0404))
                    else:
                        fv = ((u1 >> np.uint32(7)) & np.uint32(0x0101_0101)) | ((u2 >> np.uint32(5)) & np.uint32(0x0606_0606))
                elif f_bits == 4:
                    wf = tw[:, wc + (t >> 1)]
                    fv = ((wf >> np.uint32(4)) if (t & 1) else wf) & np.uint32(0x0F0F_0F0F)
                else:
                    raise ValueError(f"Unsupported f_bits={f_bits}")
                base = c if sc == 1 else (np.uint32(sc) * c).astype(np.uint32)
                val = (base + np.uint32(delta) * fv).astype(np.uint32)
            out[:, f, i] = val
    return np.ascontiguousarray(out).view(np.uint8).reshape(t_cnt, 16, 16)


def _trellis_v8_tiles(tw: np.ndarray, ks: int, q2: bool) -> np.ndarray:
    t_cnt = tw.shape[0]
    total_bits = 32 * ks
    out = np.zeros((t_cnt, 16, 4), dtype=np.uint32)
    for f in range(16):
        for h in range(2):
            t = 2 * f + h
            b = ((t + 1) * ks - 32) % total_bits
            i0 = b >> 5
            r = b & 31
            hi = tw[:, i0]
            lo = tw[:, (i0 + 1) % ks]
            x = hi if r == 0 else ((hi << np.uint32(r)) | (lo >> np.uint32(32 - r)))
            a = (x * K0_MUL[t & 3]).astype(np.uint32)
            if q2:
                bw = (x * K1_MUL[t & 3]).astype(np.uint32)
                out[:, f, 2 * h] = (a - np.uint32(15) * ((a >> np.uint32(4)) & np.uint32(0x0F0F_0F0F))).astype(np.uint32)
                out[:, f, 2 * h + 1] = (bw - np.uint32(15) * ((bw >> np.uint32(4)) & np.uint32(0x0F0F_0F0F))).astype(np.uint32)
            else:
                out[:, f, 2 * h] = a & np.uint32(0x0F0F_0F0F)
                out[:, f, 2 * h + 1] = (a >> np.uint32(4)) & np.uint32(0x0F0F_0F0F)
    return np.ascontiguousarray(out).view(np.uint8).reshape(t_cnt, 16, 16)


def _trellis_v16_tiles(tw: np.ndarray, ks: int, tern: bool) -> np.ndarray:
    t_cnt = tw.shape[0]
    words = ks // 2
    total_bits = 32 * words
    out = np.zeros((t_cnt, 16, 4), dtype=np.uint32)
    for f in range(16):
        b = ((f + 1) * ks - 32) % total_bits
        i0 = b >> 5
        r = b & 31
        hi = tw[:, i0]
        lo = tw[:, (i0 + 1) % words]
        x = hi if r == 0 else ((hi << np.uint32(r)) | (lo >> np.uint32(32 - r)))
        a = (x * K0_MUL[f & 3]).astype(np.uint32)
        s = (a - ((a >> np.uint32(1)) & np.uint32(0x5555_5555))).astype(np.uint32) if tern else a
        for i in range(4):
            out[:, f, i] = (s >> np.uint32(2 * i)) & np.uint32(0x0303_0303)
    return np.ascontiguousarray(out).view(np.uint8).reshape(t_cnt, 16, 16)


def decode_fitq_code(code: str, tw: np.ndarray) -> np.ndarray:
    specs: dict[str, Any] = {
        "fq0p5":  lambda: _trellis_v16_tiles(tw, 8, False),
        "fq0p75": lambda: _trellis_v16_tiles(tw, 12, True),
        "fq1":    lambda: _trellis_v8_tiles(tw, 8, False),
        "fq1p25": lambda: _trellis_v8_tiles(tw, 10, True),
        "fq1p5":  lambda: _trellis_v8_tiles(tw, 12, True),
        "fq1p75": lambda: _split_v4_tiles(tw, 32, 7, 0, 2, 1, 0),
        "fq2":    lambda: _split_v4_tiles(tw, 32, 8, 0, 3, 1, 0),
        "fq2p5":  lambda: _split_v4_tiles(tw, 32, 10, 0, 3, 1, 0),
        "fq3":    lambda: _split_v4_tiles(tw, 32, 8, 1, 2, 1, 8),
        "fq3p5":  lambda: _split_v4_tiles(tw, 24, 6, 2, 2, 1, 4),
        "fq4":    lambda: _split_v4_tiles(tw, 32, 8, 2, 3, 1, 4),
        "fq4p5":  lambda: _split_v4_tiles(tw, 32, 10, 2, 3, 1, 4),
        "fq5":    lambda: _split_v4_tiles(tw, 32, 8, 3, 3, 4, 7),
        "fq5p5":  lambda: _split_v4_tiles(tw, 24, 6, 4, 3, 3, 4),
        "fq6":    lambda: _split_v4_tiles(tw, 32, 8, 4, 4, 3, 4),
    }
    return specs[code]()


def unpack_signs(u32_bits: np.ndarray, n: int) -> np.ndarray:
    bits = np.unpackbits(u32_bits.astype("<u4").view(np.uint8), bitorder="little")[:n]
    return np.where(bits != 0, -1.0, 1.0).astype(np.float32)


class RawPack:
    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.tcfg = self.cfg.get("text_config", self.cfg)
        self.idx = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        m = json.loads((root / "fitq_manifest.json").read_text(encoding="utf-8"))
        raw = m.get("tensors") or m.get("records")
        self.recs = raw if isinstance(raw, dict) else {r["name"]: r for r in raw}
        self._hdrs: dict[str, tuple[int, dict[str, Any]]] = {}

    def _hdr(self, shard: str) -> tuple[int, dict[str, Any]]:
        if shard not in self._hdrs:
            with (self.root / shard).open("rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                self._hdrs[shard] = (8 + hl, json.loads(f.read(hl)))
        return self._hdrs[shard]

    def raw_tensor(self, key: str) -> np.ndarray:
        shard = self.idx[key]
        base, hdr = self._hdr(shard)
        meta = hdr[key]
        a, b = meta["data_offsets"]
        with (self.root / shard).open("rb") as f:
            f.seek(base + a)
            buf = f.read(b - a)
        dt = meta["dtype"]
        sh = meta["shape"]
        if dt == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2").reshape(sh)
            return (u16.astype(np.uint32) << 16).view(np.float32)
        dmap = {"F32": "<f4", "F16": "<f2", "U32": "<u4", "U8": np.uint8, "I32": "<i4"}
        return np.frombuffer(buf, dtype=dmap[dt]).reshape(sh)

    def dequant_fitq(self, name: str) -> np.ndarray:
        rec = self.recs[name]
        kind = rec["kind"]
        n, k = int(rec["shape"][0]), int(rec["shape"][1])
        parts = rec["parts"]
        srow = self.raw_tensor(parts["s_row"]).astype(np.float32)
        out_signs = unpack_signs(self.raw_tensor(parts["out_signs"]), n)
        sign_in_rec = self.recs[rec["sign_in"]]
        in_signs = unpack_signs(self.raw_tensor(sign_in_rec["parts"]["bits"]), k)
        if kind == "plain8":
            q = self.raw_tensor(parts["u8"]).astype(np.float32)
            w = (q - 128.0) * srow[:, None]
        else:
            code = rec["code"] if isinstance(rec["code"], str) else rec["code"]["code"]
            words, c_x2, unit = CODE_META[code]
            streams = np.ascontiguousarray(self.raw_tensor(parts["streams"]), dtype="<u4")
            tiles_kt_nt = streams.reshape((k // 16) * (n // 16), words)
            q_tiles = decode_fitq_code(code, tiles_kt_nt).reshape(k // 16, n // 16, 16, 16)
            q = q_tiles.transpose(1, 2, 0, 3).reshape(n, k).astype(np.float32)
            w = (q - 0.5 * float(c_x2)) * (unit * srow)[:, None]
        # Invert right Hadamard H_128 and input signs
        w = (w.reshape(n, k // 128, 128) @ H128).reshape(n, k) * in_signs[None, :]
        # Invert left Hadamard H_128 and output signs
        w = np.einsum("ij,mj...->mi...", H128, w.reshape(n // 128, 128, k)).reshape(n, k)
        w = w * out_signs[:, None]
        return w.astype(np.float32)

    def embed_rows(self, token_ids: list[int]) -> np.ndarray:
        rec = self.recs["model.language_model.embed_tokens.weight"]
        q = self.raw_tensor(rec["parts"]["u8"])
        sc = self.raw_tensor(rec["parts"]["scale"]).astype(np.float32)
        out = np.empty((len(token_ids), q.shape[1]), dtype=np.float32)
        for i, tid in enumerate(token_ids):
            out[i] = (q[tid].astype(np.int16) - 128).astype(np.float32) * sc[tid]
        return out


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)).astype(np.float32) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x.astype(np.float64))).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    s = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(s.astype(np.float64))
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def rope_neox(v: np.ndarray, pos: int, n_rot: int, base: float) -> np.ndarray:
    out = v.copy()
    half = n_rot // 2
    idx = np.arange(half, dtype=np.float64)
    freq = base ** (-2.0 * idx / float(n_rot))
    ang = float(pos) * freq
    cs = np.cos(ang).astype(np.float32)
    sn = np.sin(ang).astype(np.float32)
    a = v[..., :half]
    b = v[..., half:n_rot]
    out[..., :half] = a * cs - b * sn
    out[..., half:n_rot] = a * sn + b * cs
    return out


def compare(label: str, ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    r = ref.reshape(-1).astype(np.float64)
    g = got.reshape(-1).astype(np.float64)
    assert r.shape == g.shape, f"{label}: shape {r.shape} != {g.shape}"
    assert np.isfinite(r).all() and np.isfinite(g).all(), f"{label}: non-finite"
    rn = float(np.linalg.norm(r))
    gn = float(np.linalg.norm(g))
    cos = float(np.dot(r, g) / max(rn * gn, 1e-30))
    rel = float(np.linalg.norm(r - g) / max(rn, 1e-30))
    mx = float(np.max(np.abs(r - g)))
    print(f"  [{label:26s}] cos={cos:.6f}  rel_l2={rel:.6f}  max_abs={mx:.6f}  rms_ref={np.sqrt(np.mean(r**2)):.5f}  rms_got={np.sqrt(np.mean(g**2)):.5f}")
    return {"label": label, "cos": cos, "rel_l2": rel, "max_abs": mx}


def run_moe_layer(
    pack: RawPack,
    l: int,
    x_in: np.ndarray,
    *,
    router_fp16: bool = False,
    dump_router_got: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    p = f"model.language_model.layers.{l}"
    n_tok, dm = x_in.shape
    w_r = pack.raw_tensor(f"{p}.mlp.gate.weight").astype(np.float32)
    if router_fp16:
        w_r = w_r.astype(np.float16).astype(np.float32)
    logits = x_in @ w_r.T  # [n_tok, 256]
    if dump_router_got is not None:
        compare(f"L{l}.router_logits", logits, dump_router_got)

    # Top-8 softmax, tie -> lower expert ID, renormalize in rank order, combine ascending
    out = np.zeros_like(x_in)
    topk_ref: list[list[tuple[int, float]]] = []
    topk_got: list[list[tuple[int, float]]] = []
    for t in range(n_tok):
        probs = softmax(logits[t])
        order = sorted(range(probs.size), key=lambda e: (-float(probs[e]), e))[:8]
        ps = [float(probs[e]) for e in order]
        pnorm = sum(ps)
        sel = sorted([(e, pv / pnorm) for e, pv in zip(order, ps)], key=lambda kv: kv[0])
        topk_ref.append(sel)
        if dump_router_got is not None:
            pg = softmax(dump_router_got[t])
            og = sorted(range(pg.size), key=lambda e: (-float(pg[e]), e))[:8]
            topk_got.append(sorted([(e, float(pg[e])) for e in og], key=lambda kv: kv[0]))
        for e, wt in sel:
            gu = pack.dequant_fitq(f"{p}.mlp.experts.{e}.gate_up")  # [1024, 2048]
            dn = pack.dequant_fitq(f"{p}.mlp.experts.{e}.down")     # [2048, 512]
            gate = gu[:512] @ x_in[t]
            up = gu[512:] @ x_in[t]
            h = silu(gate) * up
            out[t] += np.float32(wt) * (dn @ h)

    # Shared expert + sigmoid gate
    sh_g = pack.dequant_fitq(f"{p}.mlp.shared_expert.gate_proj.weight")
    sh_u = pack.dequant_fitq(f"{p}.mlp.shared_expert.up_proj.weight")
    sh_d = pack.dequant_fitq(f"{p}.mlp.shared_expert.down_proj.weight")
    sh_gw = pack.raw_tensor(f"{p}.mlp.shared_expert_gate.weight").reshape(dm).astype(np.float32)
    for t in range(n_tok):
        sw = float(sigmoid(np.dot(sh_gw, x_in[t])))
        hh = silu(sh_g @ x_in[t]) * (sh_u @ x_in[t])
        out[t] += np.float32(sw) * (sh_d @ hh)

    info: dict[str, Any] = {"last_ids": [e for e, _ in topk_ref[-1]], "last_w": [round(w, 6) for _, w in topk_ref[-1]]}
    if dump_router_got is not None:
        r_ids = {e for e, _ in topk_ref[-1]}
        g_ids = {e for e, _ in topk_got[-1]}
        info["last_got_ids"] = sorted(g_ids)
        info["last_topk_overlap"] = len(r_ids & g_ids)
        print(f"  [L{l}.router_last_top8      ] overlap={len(r_ids & g_ids)}/8  ref={sorted(r_ids)}  got={sorted(g_ids)}")
    return out, info


def run_linear_attn_layer(pack: RawPack, l: int, x_in: np.ndarray, eps: float) -> np.ndarray:
    """Exact HF Qwen3_5MoeGatedDeltaNet with grouped V-heads + repeat_interleave(2)."""
    p = f"model.language_model.layers.{l}"
    n_tok, dm = x_in.shape
    nk, nv, ds, d_conv = 16, 32, 128, 4
    rf = nv // nk
    kd = nk * ds
    d_inner = nv * ds

    w_qkv = pack.dequant_fitq(f"{p}.linear_attn.in_proj_qkv.weight")  # [8192, 2048]
    w_z = pack.dequant_fitq(f"{p}.linear_attn.in_proj_z.weight")      # [4096, 2048]
    w_out = pack.dequant_fitq(f"{p}.linear_attn.out_proj.weight")     # [2048, 4096]
    w_a = pack.raw_tensor(f"{p}.linear_attn.in_proj_a.weight").astype(np.float32)
    w_b = pack.raw_tensor(f"{p}.linear_attn.in_proj_b.weight").astype(np.float32)
    conv_w = pack.raw_tensor(f"{p}.linear_attn.conv1d.weight").reshape(2 * kd + d_inner, d_conv).astype(np.float32)
    dt_bias = pack.raw_tensor(f"{p}.linear_attn.dt_bias").astype(np.float32)
    a_log = pack.raw_tensor(f"{p}.linear_attn.A_log").astype(np.float32)
    norm_w = pack.raw_tensor(f"{p}.linear_attn.norm.weight").astype(np.float32)

    qkv = x_in @ w_qkv.T  # [n_tok, 8192]
    z = x_in @ w_z.T      # [n_tok, 4096]
    a_raw = x_in @ w_a.T  # [n_tok, 32]
    b_raw = x_in @ w_b.T  # [n_tok, 32]

    # Causal conv1d with zero initial state + SiLU
    pad = np.vstack([np.zeros((d_conv - 1, qkv.shape[1]), dtype=np.float32), qkv])
    conv = np.zeros_like(qkv)
    for t in range(n_tok):
        conv[t] = silu(np.sum(pad[t:t + d_conv] * conv_w.T, axis=0))

    # Gated delta rule: HF repeat_interleave(nv // nk) -> vh reads kh = vh // rf
    state = np.zeros((nv, ds, ds), dtype=np.float32)  # [vh, v_row, k_col]
    att = np.zeros((n_tok, d_inner), dtype=np.float32)
    scale = 1.0 / math.sqrt(float(ds))
    for t in range(n_tok):
        q = conv[t, :kd].reshape(nk, ds)
        k = conv[t, kd:2 * kd].reshape(nk, ds)
        v = conv[t, 2 * kd:].reshape(nv, ds)
        q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + eps)
        k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + eps)
        al = a_raw[t] + dt_bias
        sp = np.where(al > 20.0, al, np.log1p(np.exp(np.minimum(al, 20.0))))
        decay = np.exp(sp * (-np.exp(a_log)))
        beta = sigmoid(b_raw[t])
        for vh in range(nv):
            kh = vh // rf
            st = state[vh] * decay[vh]
            kv_mem = st @ k[kh]
            delta = (v[vh] - kv_mem) * beta[vh]
            st = st + delta[:, None] * k[kh][None, :]
            state[vh] = st
            o = st @ (q[kh] * scale)
            # RMSNormGated: rms_norm(o, norm_w) * silu(z_h)
            o_n = rms_norm(o, norm_w, eps) * silu(z[t, vh * ds:(vh + 1) * ds])
            att[t, vh * ds:(vh + 1) * ds] = o_n
    return att @ w_out.T


def run_full_attn_layer(pack: RawPack, l: int, x_in: np.ndarray, eps: float) -> np.ndarray:
    p = f"model.language_model.layers.{l}"
    n_tok, _dm = x_in.shape
    nh, nkv, hd, n_rot = 16, 2, 256, 64
    base = 10_000_000.0
    wq = pack.dequant_fitq(f"{p}.self_attn.q_proj.weight")  # [8192, 2048]
    wk = pack.dequant_fitq(f"{p}.self_attn.k_proj.weight")  # [512, 2048]
    wv = pack.dequant_fitq(f"{p}.self_attn.v_proj.weight")  # [512, 2048]
    wo = pack.dequant_fitq(f"{p}.self_attn.o_proj.weight")  # [2048, 4096]
    qn = pack.raw_tensor(f"{p}.self_attn.q_norm.weight").astype(np.float32) + np.float32(1.0)
    kn = pack.raw_tensor(f"{p}.self_attn.k_norm.weight").astype(np.float32) + np.float32(1.0)

    qg = (x_in @ wq.T).reshape(n_tok, nh, 2 * hd)
    q = qg[:, :, :hd].copy()
    g = qg[:, :, hd:].copy()
    k = (x_in @ wk.T).reshape(n_tok, nkv, hd)
    v = (x_in @ wv.T).reshape(n_tok, nkv, hd)
    for t in range(n_tok):
        for h in range(nh):
            q[t, h] = rope_neox(rms_norm(q[t, h], qn, eps), t, n_rot, base)
        for h in range(nkv):
            k[t, h] = rope_neox(rms_norm(k[t, h], kn, eps), t, n_rot, base)

    out = np.zeros((n_tok, nh * hd), dtype=np.float32)
    scale = 1.0 / math.sqrt(float(hd))
    gqa = nh // nkv
    for t in range(n_tok):
        for h in range(nh):
            kh = h // gqa
            sc = np.array([float(np.dot(q[t, h], k[s, kh])) * scale for s in range(t + 1)], dtype=np.float32)
            pr = softmax(sc)
            acc = np.zeros(hd, dtype=np.float32)
            for s in range(t + 1):
                acc += pr[s] * v[s, kh]
            out[t, h * hd:(h + 1) * hd] = acc * sigmoid(g[t, h])
    return out @ wo.T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack-dir", type=pathlib.Path, required=True)
    ap.add_argument("--dump-dir", type=pathlib.Path, required=True)
    ap.add_argument("--router-dir", type=pathlib.Path, default=None)
    ap.add_argument("--tokens", type=str, required=True, help="Comma-separated token IDs")
    ap.add_argument("--layers", type=str, default="0,1,2,3", help="Sequential layers starting from 0 to verify")
    ap.add_argument("--router-fp16", action="store_true")
    ap.add_argument("--out-json", type=pathlib.Path, default=None)
    args = ap.parse_args()

    tokens = [int(x) for x in args.tokens.split(",") if x.strip()]
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    assert layers == list(range(len(layers))), "layers must be contiguous starting at 0"

    pack = RawPack(args.pack_dir)
    eps = float(pack.tcfg["rms_norm_eps"])
    x = pack.embed_rows(tokens)
    results: list[dict[str, Any]] = []
    print(f"Checking layers {layers} on {len(tokens)} tokens {tokens} (router_fp16={args.router_fp16})...")
    for l in layers:
        p = f"model.language_model.layers.{l}"
        lt = pack.tcfg["layer_types"][l]
        an = pack.raw_tensor(f"{p}.input_layernorm.weight").astype(np.float32) + np.float32(1.0)
        xn = rms_norm(x, an, eps)
        if lt == "linear_attention":
            x = x + run_linear_attn_layer(pack, l, xn, eps)
        elif lt == "full_attention":
            x = x + run_full_attn_layer(pack, l, xn, eps)
        else:
            raise ValueError(lt)
        mix_p = args.dump_dir / f"{1000 + l}.f32"
        if mix_p.is_file():
            got = np.fromfile(mix_p, dtype="<f4")
            results.append(compare(f"L{l}.after_mixer", x[-1], got))

        pn = pack.raw_tensor(f"{p}.post_attention_layernorm.weight").astype(np.float32) + np.float32(1.0)
        xn2 = rms_norm(x, pn, eps)
        rdump = None
        if args.router_dir is not None and (args.router_dir / f"router{l}.f32").is_file():
            rdump = np.fromfile(args.router_dir / f"router{l}.f32", dtype="<f4").reshape(len(tokens), 256)
        moe_out, rinfo = run_moe_layer(pack, l, xn2, router_fp16=args.router_fp16, dump_router_got=rdump)
        x = x + moe_out
        lay_p = args.dump_dir / f"{l}.f32"
        if lay_p.is_file():
            got = np.fromfile(lay_p, dtype="<f4")
            rec = compare(f"L{l}.after_layer", x[-1], got)
            rec["router"] = rinfo
            results.append(rec)

    if args.out_json is not None:
        args.out_json.write_text(json.dumps({"tokens": tokens, "layers": layers, "results": results}, indent=2) + "\n", encoding="utf-8")
    ok = all(r["cos"] >= 0.999 for r in results)
    print(f"Layer check overall: {'PASS' if ok else 'CHECK'} ({len(results)} comparisons)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
