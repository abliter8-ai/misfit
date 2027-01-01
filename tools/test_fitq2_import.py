#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Unit and format-validation tests for tools/fitq2_import.py.

Covers:
  - Canonical MISFIT wire code IDs (all 16 codes; plain8 == 8, table index 15).
  - Exact FTQ2 v2 64-byte header layout and output-tile-major transpose.
  - plain8 2D U8 [N, K] and 3D packed [K/16, N/16, W] tiles.
  - Asymmetric shapes, dead-row svh == 0 (off_svh_zero != 0), DeltaNet 24x3 flag.
  - Lossless int8row -> Q8_0 conversion.
  - Negative pre-allocation checks: bad shapes, non-128 dims, truncated shard,
    unknown codebook ID, invalid sign values, non-finite scales, missing tensors.
  - End-to-end synthetic exl3_fitq sparse-fixture import round-trip.
"""
from __future__ import annotations

import json
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fitq2_import as imp  # noqa: E402


def write_safetensors(path: pathlib.Path, tensors: dict[str, np.ndarray]) -> None:
    hdr: dict[str, object] = {}
    blobs: list[bytes] = []
    pos = 0
    dt_map = {
        np.dtype("float32"): "F32",
        np.dtype("float16"): "F16",
        np.dtype("int32"): "I32",
        np.dtype("uint32"): "U32",
        np.dtype("int16"): "I16",
        np.dtype("uint16"): "U16",
        np.dtype("int8"): "I8",
        np.dtype("uint8"): "U8",
    }
    for k, arr in tensors.items():
        a = np.ascontiguousarray(arr)
        raw = a.tobytes()
        hdr[k] = {"dtype": dt_map[a.dtype], "shape": list(a.shape), "data_offsets": [pos, pos + len(raw)]}
        blobs.append(raw)
        pos += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for b in blobs:
            f.write(b)


def parse_ftq2_header(slab: bytes) -> dict[str, int]:
    vals = struct.unpack_from("<IHH iIIHhIHHIIIIIIII", slab, 0)
    keys = (
        "magic", "version", "swizzle", "code_id", "rows_n", "cols_k",
        "words_u32", "centre_x2", "unit_bits", "rot_in", "rot_out",
        "off_suh", "off_svh", "off_svh_zero", "off_srow", "off_tiles",
        "total_bytes", "reserved", "flags",
    )
    return dict(zip(keys, vals))


class Fitq2ImportTests(unittest.TestCase):
    def test_canonical_wire_code_table(self) -> None:
        self.assertEqual(len(imp.CODE_TABLE), 16)
        self.assertEqual(imp.CODE_TABLE[15][0], 8)
        self.assertEqual(imp.CODE_TABLE[15][1], "plain8")
        expected_ids = {20050, 20075, 20100, 20125, 20150, 20175, 2020, 10325, 2030, 10235, 4, 10345, 1035, 10355, 1046, 8}
        self.assertEqual(set(imp.CODE_BY_ID), expected_ids)
        # Ensure table index != wire code confusion is impossible
        self.assertEqual(imp.CODE_BY_NAME["fq4"][0], 4)
        self.assertEqual(imp.CODE_BY_NAME["fq0p5"][0], 20050)
        self.assertEqual(imp.CODE_BY_NAME["plain8"][0], 8)

    def test_all_16_codes_ftq2_slab_roundtrip_and_transpose(self) -> None:
        rng = np.random.default_rng(42)
        n, k = 128, 256  # asymmetric
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            tensors: dict[str, np.ndarray] = {}
            wm: dict[str, str] = {}
            for cid, name, _kx4, words, centre, unit in imp.CODE_TABLE:
                pfx = f"model.language_model.test_{name}"
                suh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(k,))
                svh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(n,))
                srow = (rng.random(n, dtype=np.float32) + 0.1).astype(np.float32)
                if cid == 8:
                    trel = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
                else:
                    trel = rng.integers(-32768, 32768, size=(k // 16, n // 16, words * 2), dtype=np.int16)
                tensors[f"{pfx}.fitq"] = np.array(cid, dtype=np.int32)
                tensors[f"{pfx}.suh"] = suh
                tensors[f"{pfx}.svh"] = svh
                tensors[f"{pfx}.fitq_srow"] = srow
                tensors[f"{pfx}.trellis"] = trel
                for sfx in ("fitq", "suh", "svh", "fitq_srow", "trellis"):
                    wm[f"{pfx}.{sfx}"] = "model.safetensors"
            write_safetensors(root / "model.safetensors", tensors)
            pool = imp.ShardPool(root)
            try:
                for cid, name, _kx4, words, centre, unit in imp.CODE_TABLE:
                    pfx = f"model.language_model.test_{name}"
                    got_cid, gn, gk, gw, hz = imp._inspect_exl3_fitq_meta(pool, pfx)
                    self.assertEqual((got_cid, gn, gk, gw, hz), (cid, n, k, words, False))
                    blob, bcid, bn, bk = imp._pack_exl3_fitq_blob(pool, pfx, flags=0)
                    self.assertEqual((bcid, bn, bk), (cid, n, k))
                    hdr = parse_ftq2_header(blob)
                    self.assertEqual(hdr["magic"], imp.FITQ2_MAGIC)
                    self.assertEqual(hdr["version"], 2)
                    self.assertEqual(hdr["swizzle"], 1)
                    self.assertEqual(hdr["code_id"], cid)
                    self.assertEqual(hdr["words_u32"], words)
                    self.assertEqual(hdr["centre_x2"], centre)
                    self.assertEqual(hdr["unit_bits"], unit)
                    self.assertEqual(hdr["off_svh_zero"], 0)
                    self.assertEqual(hdr["off_tiles"] % 64, 0)
                    self.assertEqual(hdr["total_bytes"], len(blob))
                    # Verify output-tile-major transpose matches source input-major bytes
                    t_out = np.frombuffer(blob, dtype="<u4", count=(n // 16) * (k // 16) * words, offset=hdr["off_tiles"]).reshape(n // 16, k // 16, words)
                    if cid == 8:
                        src = tensors[f"{pfx}.trellis"]
                        for nt in range(n // 16):
                            for kt in range(k // 16):
                                tile = src[nt * 16:(nt + 1) * 16, kt * 16:(kt + 1) * 16]
                                np.testing.assert_array_equal(t_out[nt, kt].view(np.uint8), tile.reshape(-1))
                    else:
                        src_u32 = tensors[f"{pfx}.trellis"].view("<u4").reshape(k // 16, n // 16, words)
                        np.testing.assert_array_equal(t_out[3, 7], src_u32[7, 3])
            finally:
                pool.close()

    def test_dead_rows_and_deltanet_reorder_flag(self) -> None:
        n, k = 128, 128
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            svh = np.ones(n, dtype=np.float16)
            svh[17] = 0.0
            svh[99] = 0.0
            write_safetensors(root / "model.safetensors", {
                "p.fitq": np.array(4, dtype=np.int32),
                "p.suh": np.ones(k, dtype=np.float16),
                "p.svh": svh,
                "p.fitq_srow": np.ones(n, dtype=np.float32),
                "p.trellis": np.zeros((k // 16, n // 16, 64), dtype=np.int16),
            })
            pool = imp.ShardPool(root)
            try:
                _c, _n, _k, _w, has_zero = imp._inspect_exl3_fitq_meta(pool, "p")
                self.assertTrue(has_zero)
                blob, *_ = imp._pack_exl3_fitq_blob(pool, "p", flags=imp.FITQ2_FLAG_REORDER_DELTANET_24X3)
                hdr = parse_ftq2_header(blob)
                self.assertEqual(hdr["flags"], 1)
                self.assertNotEqual(hdr["off_svh_zero"], 0)
                zbytes = blob[hdr["off_svh_zero"]:hdr["off_srow"]]
                bits = np.unpackbits(np.frombuffer(zbytes, dtype=np.uint8), bitorder="little")
                self.assertEqual(bits[17], 1)
                self.assertEqual(bits[99], 1)
                self.assertEqual(bits[0], 0)
            finally:
                pool.close()

    def test_int8row_to_q8_0_lossless(self) -> None:
        rng = np.random.default_rng(7)
        q_u8 = rng.integers(0, 256, size=(4, 64), dtype=np.uint8)
        scales = np.array([0.01, 0.25, 1.5, 0.0], dtype=np.float16)
        raw = imp.int8row_to_q8_0(q_u8, scales)
        self.assertEqual(len(raw), 4 * 2 * 34)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(4, 2, 34)
        for r in range(4):
            for b in range(2):
                s = np.frombuffer(arr[r, b, :2].tobytes(), dtype="<f2")[0]
                qs = arr[r, b, 2:].view(np.int8).astype(np.float32)
                want = (q_u8[r, b * 32:(b + 1) * 32].astype(np.int16) - 128).astype(np.float32) * float(scales[r])
                np.testing.assert_allclose(qs * float(s), want, rtol=0, atol=0)

    def test_rejects_bad_inputs_before_allocation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # 1. Truncated shard
            bad_trunc = root / "trunc.safetensors"
            write_safetensors(bad_trunc, {"x": np.zeros((16, 16), dtype=np.float32)})
            bad_trunc.write_bytes(bad_trunc.read_bytes()[:-4])
            with self.assertRaises(ValueError):
                imp.SafetensorsShard(bad_trunc)

            # 2. Unknown codebook ID
            write_safetensors(root / "model.safetensors", {
                "p.fitq": np.array(99999, dtype=np.int32),
                "p.suh": np.ones(128, dtype=np.float16),
                "p.svh": np.ones(128, dtype=np.float16),
                "p.fitq_srow": np.ones(128, dtype=np.float32),
                "p.trellis": np.zeros((8, 8, 64), dtype=np.int16),
            })
            pool = imp.ShardPool(root)
            with self.assertRaises(ValueError):
                imp._inspect_exl3_fitq_meta(pool, "p")
            pool.close()

            # 3. Non-128 aligned shape
            write_safetensors(root / "model.safetensors", {
                "p.fitq": np.array(4, dtype=np.int32),
                "p.suh": np.ones(64, dtype=np.float16),
                "p.svh": np.ones(128, dtype=np.float16),
                "p.fitq_srow": np.ones(128, dtype=np.float32),
                "p.trellis": np.zeros((4, 8, 64), dtype=np.int16),
            })
            pool = imp.ShardPool(root)
            with self.assertRaises(ValueError):
                imp._inspect_exl3_fitq_meta(pool, "p")
            pool.close()

            # 4. Missing fitq_srow
            write_safetensors(root / "model.safetensors", {
                "p.fitq": np.array(4, dtype=np.int32),
                "p.suh": np.ones(128, dtype=np.float16),
                "p.svh": np.ones(128, dtype=np.float16),
                "p.trellis": np.zeros((8, 8, 64), dtype=np.int16),
            })
            pool = imp.ShardPool(root)
            with self.assertRaises(KeyError):
                imp._inspect_exl3_fitq_meta(pool, "p")
            pool.close()

            # 5. Non-finite srow
            bad_sr = np.ones(128, dtype=np.float32)
            bad_sr[5] = np.nan
            write_safetensors(root / "model.safetensors", {
                "p.fitq": np.array(4, dtype=np.int32),
                "p.suh": np.ones(128, dtype=np.float16),
                "p.svh": np.ones(128, dtype=np.float16),
                "p.fitq_srow": bad_sr,
                "p.trellis": np.zeros((8, 8, 64), dtype=np.int16),
            })
            pool = imp.ShardPool(root)
            with self.assertRaises(ValueError):
                imp._pack_exl3_fitq_blob(pool, "p")
            pool.close()

            # 6. Wrong shape for trellis
            write_safetensors(root / "model.safetensors", {
                "p.fitq": np.array(4, dtype=np.int32),
                "p.suh": np.ones(128, dtype=np.float16),
                "p.svh": np.ones(128, dtype=np.float16),
                "p.fitq_srow": np.ones(128, dtype=np.float32),
                "p.trellis": np.zeros((8, 8, 12), dtype=np.int16),
            })
            pool = imp.ShardPool(root)
            with self.assertRaises(ValueError):
                imp._inspect_exl3_fitq_meta(pool, "p")
            pool.close()

            # 7. Invalid suh sign value
            bad_su = np.ones(128, dtype=np.float16)
            bad_su[0] = 2.0
            write_safetensors(root / "model.safetensors", {
                "p.fitq": np.array(4, dtype=np.int32),
                "p.suh": bad_su,
                "p.svh": np.ones(128, dtype=np.float16),
                "p.fitq_srow": np.ones(128, dtype=np.float32),
                "p.trellis": np.zeros((8, 8, 64), dtype=np.int16),
            })
            pool = imp.ShardPool(root)
            with self.assertRaises(ValueError):
                imp._pack_exl3_fitq_blob(pool, "p")
            pool.close()

    # ── Preserved Agent C test suite + manifest_v2 end-to-end coverage ────────

    def test_agentc_int8row_to_q8_0_bit_exact(self) -> None:
        rng = np.random.default_rng(42)
        r_rows, d_cols = 17, 128
        q_u8 = rng.integers(1, 256, size=(r_rows, d_cols), dtype=np.uint8)
        scales_f16 = rng.uniform(0.001, 0.5, size=(r_rows,)).astype(np.float16)
        raw = imp.int8row_to_q8_0(q_u8, scales_f16)
        nb = d_cols // 32
        self.assertEqual(len(raw), r_rows * nb * 34)
        recon = np.empty((r_rows, d_cols), dtype=np.float32)
        off = 0
        for r in range(r_rows):
            for b in range(nb):
                s_val = np.frombuffer(raw[off:off + 2], dtype="<f2")[0].astype(np.float32)
                qs = np.frombuffer(raw[off + 2:off + 34], dtype=np.int8).astype(np.float32)
                recon[r, b * 32:(b + 1) * 32] = qs * s_val
                off += 34
        ref = (q_u8.astype(np.int32) - 128).astype(np.float32) * scales_f16.astype(np.float32)[:, None]
        self.assertTrue(np.array_equal(recon, ref))

    def test_agentc_ftq2_slab_all_16_codes_by_name(self) -> None:
        n_rows, k_cols = 32, 64
        for cname, (cid, _kx4, w, cx2, ubits) in imp.CODE_BY_NAME.items():
            s_row = np.ones((n_rows,), dtype=np.float32) * 0.25
            tiles = np.arange((n_rows // 16) * (k_cols // 16) * w, dtype="<u4").reshape(n_rows // 16, k_cols // 16, w)
            suh = np.array([0xA5A5A5A5, 0x5A5A5A5A], dtype="<u4")
            svh = np.array([0xDEADBEEF], dtype="<u4")
            slab = imp.build_ftq2_slab(cname, n_rows, k_cols, 16, 16, s_row, tiles, suh, svh)
            hdr = parse_ftq2_header(slab)
            self.assertEqual(hdr["magic"], imp.FITQ2_MAGIC)
            self.assertEqual(hdr["version"], 2)
            self.assertEqual(hdr["swizzle"], 1)
            self.assertEqual(hdr["code_id"], cid)
            self.assertEqual((hdr["rows_n"], hdr["cols_k"], hdr["words_u32"]), (n_rows, k_cols, w))
            self.assertEqual((hdr["centre_x2"], hdr["unit_bits"]), (cx2, ubits))
            self.assertEqual((hdr["rot_in"], hdr["rot_out"]), (16, 16))
            self.assertEqual(hdr["off_tiles"] % 64, 0)
            self.assertEqual(hdr["total_bytes"], len(slab))
            self.assertEqual((hdr["off_svh_zero"], hdr["reserved"], hdr["flags"]), (0, 0, 0))
            got_tiles = np.frombuffer(slab[hdr["off_tiles"]:hdr["off_tiles"] + tiles.nbytes], dtype="<u4").reshape(tiles.shape)
            self.assertTrue(np.array_equal(got_tiles, tiles))
            _ty, env_len = imp.pick_envelope(n_rows, k_cols, len(slab), block_table=imp.FTQ2_ENVELOPES)
            self.assertGreaterEqual(env_len, len(slab))

    def test_agentc_reject_bad_dims_and_v_head_perm(self) -> None:
        with self.assertRaises(ValueError):
            imp.build_ftq2_slab("fq4", 15, 64, 1, 1, np.ones(15, np.float32), np.zeros((1, 4, 32), "<u4"), None, None)
        np.testing.assert_array_equal(imp.v_head_group_perm(4, 1), np.array([0, 1, 2, 3]))
        np.testing.assert_array_equal(imp.v_head_group_perm(2, 3), np.array([0, 3, 1, 4, 2, 5]))

    def test_manifest_v2_streaming_roundtrip_and_unaccounted_rejection(self) -> None:
        rng = np.random.default_rng(99)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pack = root / "qwen_synth"
            pack.mkdir()
            d, d_ff, vocab = 256, 256, 64
            (pack / "config.json").write_text(json.dumps({
                "text_config": {
                    "num_hidden_layers": 2,
                    "hidden_size": d,
                    "intermediate_size": d_ff,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "vocab_size": vocab,
                    "rms_norm_eps": 1e-6,
                    "full_attention_interval": 2,
                    "linear_num_key_heads": 4,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 64,
                    "linear_value_head_dim": 64,
                    "linear_conv_kernel_dim": 4,
                    "layer_types": ["linear_attention", "full_attention"],
                }
            }), encoding="utf-8")
            (pack / "tokenizer.json").write_text(json.dumps({
                "model": {"vocab": {f"t{i}": i for i in range(vocab - 1)}, "merges": []},
                "added_tokens": [{"id": vocab - 1, "content": "<|im_end|>", "special": True}],
            }), encoding="utf-8")
            (pack / "tokenizer_config.json").write_text(json.dumps({
                "eos_token": "<|im_end|>",
                "pad_token": "<|im_end|>",
            }), encoding="utf-8")

            tensors: dict[str, np.ndarray] = {}
            recs: list[dict[str, object]] = []
            tensors["sign_in.signs"] = np.full((d // 32,), 0x55AA55AA, dtype="<u4")
            recs.append({"name": "sign_in", "kind": "signs"})
            recs.append({"name": "model.visual.dummy", "kind": "exact"})
            recs.append({"name": "mtp.dummy", "kind": "exact"})

            def add_pack_mat(name: str, n: int, k: int, kind: str = "packed", code: str = "fq4") -> None:
                recs.append({
                    "name": name, "kind": kind, "shape": [n, k],
                    "rot_in": 128, "rot_out": 1, "signs_in": "sign_in",
                    **({"code": code} if kind == "packed" else {}),
                })
                tensors[f"{name}.s_row"] = np.ones((n,), dtype=np.float32) * 0.5
                if kind == "packed":
                    w = imp.CODE_BY_NAME[code][2]
                    tensors[f"{name}.streams"] = rng.integers(0, 1 << 30, size=(k // 16, n // 16, w), dtype="<u4")
                else:
                    tensors[f"{name}.q"] = rng.integers(0, 256, size=(n, k), dtype=np.uint8)

            def add_ex(name: str, arr: np.ndarray) -> None:
                recs.append({"name": name, "kind": "exact", "shape": list(arr.shape)})
                tensors[name] = arr.astype(np.float32)

            recs.append({"name": "model.language_model.embed_tokens.weight", "kind": "int8row", "shape": [vocab, d]})
            tensors["model.language_model.embed_tokens.weight.q"] = rng.integers(1, 255, size=(vocab, d), dtype=np.uint8)
            tensors["model.language_model.embed_tokens.weight.scales"] = np.ones((vocab,), dtype=np.float16) * np.float16(0.1)
            add_ex("model.language_model.norm.weight", np.zeros((d,), dtype=np.float32))
            add_pack_mat("lm_head.weight", vocab, d, kind="plain8")

            # Layer 0: linear_attention
            p0 = "model.language_model.layers.0"
            add_ex(f"{p0}.input_layernorm.weight", np.ones((d,), dtype=np.float32))
            add_ex(f"{p0}.post_attention_layernorm.weight", np.ones((d,), dtype=np.float32))
            add_pack_mat(f"{p0}.linear_attn.in_proj_qkv.weight", 3 * d, d, code="fq4p5")
            add_pack_mat(f"{p0}.linear_attn.in_proj_z.weight", d, d, code="fq5")
            add_pack_mat(f"{p0}.linear_attn.out_proj.weight", d, d, code="fq5p5")
            add_ex(f"{p0}.linear_attn.in_proj_b.weight", np.ones((4, d), dtype=np.float32))
            add_ex(f"{p0}.linear_attn.in_proj_a.weight", np.ones((4, d), dtype=np.float32))
            add_ex(f"{p0}.linear_attn.conv1d.weight", np.ones((3 * d, 1, 4), dtype=np.float32))
            add_ex(f"{p0}.linear_attn.dt_bias", np.ones((4,), dtype=np.float32))
            add_ex(f"{p0}.linear_attn.A_log", np.zeros((4,), dtype=np.float32))
            add_ex(f"{p0}.linear_attn.norm.weight", np.ones((64,), dtype=np.float32))
            for role in ("gate", "up", "down"):
                add_pack_mat(f"{p0}.mlp.{role}_proj.weight", d_ff, d, code="fq4")

            # Layer 1: full_attention
            p1 = "model.language_model.layers.1"
            add_ex(f"{p1}.input_layernorm.weight", np.ones((d,), dtype=np.float32))
            add_ex(f"{p1}.post_attention_layernorm.weight", np.ones((d,), dtype=np.float32))
            for role in ("q", "k", "v", "o"):
                add_pack_mat(f"{p1}.self_attn.{role}_proj.weight", d, d, code="fq6")
            add_ex(f"{p1}.self_attn.q_norm.weight", np.ones((64,), dtype=np.float32))
            add_ex(f"{p1}.self_attn.k_norm.weight", np.ones((64,), dtype=np.float32))
            for role in ("gate", "up", "down"):
                add_pack_mat(f"{p1}.mlp.{role}_proj.weight", d_ff, d, code="fq4")

            write_safetensors(pack / "model.safetensors", tensors)
            (pack / "fitq_manifest.json").write_text(json.dumps({
                "format": "fitq2", "version": "2.0", "tile_order": "input_major", "tensors": recs,
            }), encoding="utf-8")

            out_gguf = root / "qwen_synth.gguf"
            receipt_p = root / "receipt.json"
            rec = imp.import_manifest_v2(pack, out_gguf, receipt_p)
            self.assertEqual(rec["source_format"], "manifest_v2")
            self.assertEqual(rec["excluded_counts"], {"signs": 1, "vision": 1, "mtp": 1, "other": 0})
            self.assertEqual(len(rec["tensors"]), rec["n_tensors"])
            self.assertTrue(all(("slab_sha256" in t or "sha256" in t) for t in rec["tensors"]))
            self.assertTrue(out_gguf.is_file())

            # Unaccounted record must fail before writing
            recs.append({"name": "unexpected.stray.tensor", "kind": "exact"})
            (pack / "fitq_manifest.json").write_text(json.dumps({
                "format": "fitq2", "version": "2.0", "tile_order": "input_major", "tensors": recs,
            }), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                imp.import_manifest_v2(pack, root / "should_fail.gguf", root / "fail.json")

    def test_manifest_v2_independent_format_and_version_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            cases = [
                # Valid format, unsupported version -> must reject
                {"format": "fitq2", "version": "3.0", "tile_order": "input_major", "tensors": []},
                {"format": "FITQ", "version": 1, "tile_order": "input_major", "tensors": []},
                {"format": "fitq2", "tile_order": "input_major", "tensors": []},
                # Unknown/missing format, valid version -> must reject
                {"format": "gguf", "version": "2.0", "tile_order": "input_major", "tensors": []},
                {"format": "", "version": 2, "tile_order": "input_major", "tensors": []},
                {"version": "2.0", "tile_order": "input_major", "tensors": []},
                # Unsupported tile_order -> must reject
                {"format": "fitq2", "version": "2.0", "tile_order": "output_major", "tensors": []},
                # Duplicate record names -> must reject
                {
                    "format": "fitq2",
                    "version": "2.0",
                    "tile_order": "input_major",
                    "tensors": [{"name": "dup.w", "kind": "exact"}, {"name": "dup.w", "kind": "exact"}],
                },
            ]
            for idx, bad_manifest in enumerate(cases):
                pdir = root / f"bad_{idx}"
                pdir.mkdir()
                (pdir / "fitq_manifest.json").write_text(json.dumps(bad_manifest), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"case {idx} should fail: {bad_manifest}"):
                    imp.import_manifest_v2(pdir, root / f"out_{idx}.gguf", root / f"rec_{idx}.json")

    def test_manifest_v2_lfm3_streaming_roundtrip(self) -> None:
        rng = np.random.default_rng(77)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pack = root / "lfm3_pack"
            pack.mkdir()
            d = 128
            d_ff = 128
            vocab = 128
            head_dim = 64
            (pack / "config.json").write_text(json.dumps({
                "model_type": "lfm3",
                "hidden_size": d,
                "intermediate_size": d_ff,
                "num_hidden_layers": 3,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": head_dim,
                "vocab_size": vocab,
                "rms_norm_eps": 1e-5,
                "conv_L_cache": 3,
                "sliding_window": 512,
                "layer_types": ["conv", "sliding_attention", "full_attention"],
            }), encoding="utf-8")
            (pack / "tokenizer.json").write_text(json.dumps({
                "model": {"vocab": {f"t{i}": i for i in range(vocab - 1)}, "merges": []},
                "added_tokens": [{"id": vocab - 1, "content": "<|endoftext|>", "special": True}],
            }), encoding="utf-8")
            (pack / "tokenizer_config.json").write_text(json.dumps({
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
            }), encoding="utf-8")

            tensors: dict[str, np.ndarray] = {}
            recs: list[dict[str, object]] = []
            tensors["signs.s0"] = np.full((d // 32,), 0x55AA55AA, dtype="<u4")
            recs.append({"name": "signs.s0", "kind": "signs"})

            def add_pack_mat(name: str, n: int, k: int, kind: str = "packed", code: str = "fq4") -> None:
                recs.append({
                    "name": name, "kind": kind, "shape": [n, k],
                    "rot_in": 128, "rot_out": 1, "signs_in": "s0",
                    **({"code": code} if kind == "packed" else {}),
                })
                tensors[f"{name}.s_row"] = np.ones((n,), dtype=np.float32) * 0.5
                if kind == "packed":
                    w = imp.CODE_BY_NAME[code][2]
                    tensors[f"{name}.streams"] = rng.integers(0, 1 << 30, size=(k // 16, n // 16, w), dtype="<u4")
                else:
                    tensors[f"{name}.q"] = rng.integers(0, 256, size=(n, k), dtype=np.uint8)

            def add_ex(name: str, arr: np.ndarray) -> None:
                recs.append({"name": name, "kind": "exact", "shape": list(arr.shape)})
                tensors[name] = arr.astype(np.float32)

            recs.append({"name": "model.embed_tokens.weight", "kind": "int8row", "shape": [vocab, d]})
            tensors["model.embed_tokens.weight.q"] = rng.integers(1, 255, size=(vocab, d), dtype=np.uint8)
            tensors["model.embed_tokens.weight.scales"] = np.ones((vocab,), dtype=np.float16) * np.float16(0.1)
            add_ex("model.embedding_norm.weight", np.ones((d,), dtype=np.float32))
            add_pack_mat("lm_head.weight", vocab, d, kind="plain8")

            for l, lt in enumerate(["conv", "sliding_attention", "full_attention"]):
                p = f"model.layers.{l}"
                add_ex(f"{p}.operator_norm.weight", np.ones((d,), dtype=np.float32))
                add_ex(f"{p}.post_operator_norm.weight", np.ones((d,), dtype=np.float32))
                add_ex(f"{p}.ffn_norm.weight", np.ones((d,), dtype=np.float32))
                add_ex(f"{p}.post_ffn_norm.weight", np.ones((d,), dtype=np.float32))
                if lt == "conv":
                    add_pack_mat(f"{p}.conv.in_proj.weight", 3 * d, d, code="fq4p5")
                    add_pack_mat(f"{p}.conv.out_proj.weight", d, d, code="fq5")
                    add_ex(f"{p}.conv.conv.weight", np.ones((d, 1, 3), dtype=np.float32))
                else:
                    for role in ("q", "k", "v", "o"):
                        add_pack_mat(f"{p}.self_attn.{role}_proj.weight", d, d, code="fq4")
                    add_ex(f"{p}.self_attn.q_norm.weight", np.ones((head_dim,), dtype=np.float32))
                    add_ex(f"{p}.self_attn.k_norm.weight", np.ones((head_dim,), dtype=np.float32))
                    add_ex(f"{p}.self_attn.gate_proj.weight", np.ones((2, d), dtype=np.float32))
                for role in ("w1", "w3", "w2"):
                    add_pack_mat(f"{p}.feed_forward.{role}.weight", d_ff, d, code="fq4")

            write_safetensors(pack / "model.safetensors", tensors)
            (pack / "fitq_manifest.json").write_text(json.dumps({
                "format": "fitq2", "version": "2.0", "tile_order": "input_major", "tensors": recs,
            }), encoding="utf-8")

            out_gguf = root / "lfm3_synth.gguf"
            receipt_p = root / "lfm3_receipt.json"
            rec = imp.import_lfm3(pack, out_gguf, receipt_p)
            self.assertEqual(rec["arch"], "lfm3")
            self.assertEqual(rec["source_format"], "manifest_v2")
            self.assertEqual(len(rec["tensors"]), rec["n_tensors"])
            conv_t = [t for t in rec["tensors"] if t["dst"] == "blk.0.shortconv.conv.weight"]
            self.assertEqual(len(conv_t), 1)
            self.assertEqual(conv_t[0]["shape"], [d, 3])
            self.assertTrue(out_gguf.is_file())

            # Unaccounted record must fail
            recs.append({"name": "model.stray.weight", "kind": "exact"})
            (pack / "fitq_manifest.json").write_text(json.dumps({
                "format": "fitq2", "version": "2.0", "tile_order": "input_major", "tensors": recs,
            }), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                imp.import_lfm3(pack, root / "lfm3_fail.gguf", root / "lfm3_fail.json")

    def test_exl3_mul1_embed_ring_round_trip(self) -> None:
        # Pack deterministic K=8 rings for 3 rows x 2 groups (hidden_size=384, truncated tail check)
        rng = np.random.default_rng(7)
        rows, groups, k_bits = 3, 2, 8
        dim = 256
        w_per_g = 1 + (dim * k_bits) // 16
        cb = imp._exl3_mul1_codebook()
        self.assertEqual(cb.shape, (65536,))
        self.assertTrue(np.isfinite(cb).all())

        # Construct states directly from symbols (K=8 -> 2 symbols fill a 16-bit state)
        syms = rng.integers(0, 256, size=(rows * groups, dim), dtype=np.int64)
        scales_f16 = rng.uniform(0.01, 0.2, size=(rows * groups,)).astype(np.float16)
        packed = np.zeros((rows * groups, w_per_g), dtype=np.int16)
        packed[:, 0] = scales_f16.view(np.int16)
        # K=8 means each symbol is 1 byte, packed little-endian into uint16 words
        packed[:, 1:] = syms.astype(np.uint8).reshape(rows * groups, dim // 2, 2).view("<i2").reshape(rows * groups, -1)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(groups, dim)).astype(np.float16)

        got = imp._decode_exl3_embed_chunk(packed.reshape(rows, groups * w_per_g), signs.astype(np.float32), cb, 384)
        self.assertEqual(got.shape, (rows, 384))
        self.assertTrue(np.isfinite(got).all())

        # Independent reference for row 0, group 0
        s0 = syms[0]
        states0 = (s0 | (np.roll(s0, 1) << 8)) & 0xFFFF
        ref0 = cb[states0] * float(scales_f16[0])
        ref0 = imp._exl3_hadamard_256(ref0)[0] * signs[0].astype(np.float32)
        np.testing.assert_allclose(got[0, :256], ref0, rtol=1e-6, atol=1e-6)

    def test_exl3_fitq_gemma4_dense_import(self) -> None:
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pack = root / "gemma4_12b_syn"
            pack.mkdir()
            dm, ff, nv, nh = 256, 256, 16, 4
            hd_swa, hd_full = 64, 128
            kv_swa, kv_full = 2, 1
            cfg = {
                "model_type": "gemma4_unified",
                "text_config": {
                    "model_type": "gemma4_unified_text",
                    "enable_moe_block": False,
                    "num_hidden_layers": 2,
                    "hidden_size": dm,
                    "intermediate_size": ff,
                    "num_attention_heads": nh,
                    "num_key_value_heads": kv_swa,
                    "num_global_key_value_heads": kv_full,
                    "head_dim": hd_swa,
                    "global_head_dim": hd_full,
                    "layer_types": ["sliding_attention", "full_attention"],
                    "sliding_window": 1024,
                    "rms_norm_eps": 1e-6,
                    "final_logit_softcapping": 30.0,
                    "vocab_size": nv,
                    "num_kv_shared_layers": 0,
                    "hidden_size_per_layer_input": 0,
                    "bos_token_id": 2,
                    "eos_token_id": 1,
                    "pad_token_id": 0,
                    "rope_parameters": {
                        "full_attention": {
                            "rope_type": "proportional",
                            "partial_rotary_factor": 0.25,
                            "rope_theta": 1000000.0,
                        },
                        "sliding_attention": {
                            "rope_type": "default",
                            "rope_theta": 10000.0,
                        },
                    },
                },
            }
            (pack / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            (pack / "quantization_config.json").write_text(json.dumps({"quant_method": "exl3", "codebook": "fitq"}), encoding="utf-8")
            tok = {
                "model": {
                    "type": "BPE",
                    "vocab": {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<mask>": 4, **{f"t{i}": i for i in range(5, nv)}},
                    "merges": ["t5 t6"],
                },
                "added_tokens": [{"id": i, "content": s, "special": True} for i, s in ((0, "<pad>"), (1, "<eos>"), (2, "<bos>"), (3, "<unk>"), (4, "<mask>"))],
            }
            (pack / "tokenizer.json").write_text(json.dumps(tok), encoding="utf-8")

            def make_fitq(tensors: dict[str, np.ndarray], pfx: str, n: int, k: int) -> None:
                tensors[f"{pfx}.fitq"] = np.array(8, dtype=np.int32)  # PLAIN8 (128-aligned shapes)
                tensors[f"{pfx}.trellis"] = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
                tensors[f"{pfx}.suh"] = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(k // 128, 128))
                tensors[f"{pfx}.svh"] = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(n // 128, 128))
                tensors[f"{pfx}.fitq_srow"] = np.full((n,), 0.01, dtype=np.float32)

            tensors: dict[str, np.ndarray] = {}
            tensors["model.language_model.embed_tokens.signs"] = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(1, 256))
            emb_trel = rng.integers(-1000, 1000, size=(nv, 129), dtype=np.int16)
            emb_trel[:, 0] = np.full((nv,), 0.05, dtype=np.float16).view(np.int16)
            tensors["model.language_model.embed_tokens.trellis"] = emb_trel
            tensors["model.language_model.norm.weight"] = np.ones((dm,), dtype=np.float32)
            # Untied lm_head (128-aligned dims)
            make_fitq(tensors, "lm_head", 128, dm)
            # Vision tensor must be skipped cleanly
            tensors["model.vision_embedder.patch_ln1.weight"] = np.ones((8,), dtype=np.float32)

            for l, is_swa in ((0, True), (1, False)):
                pfx = f"model.language_model.layers.{l}"
                hd = hd_swa if is_swa else hd_full
                nkv = kv_swa if is_swa else kv_full
                tensors[f"{pfx}.input_layernorm.weight"] = np.ones((dm,), dtype=np.float32)
                tensors[f"{pfx}.post_attention_layernorm.weight"] = np.ones((dm,), dtype=np.float32)
                tensors[f"{pfx}.pre_feedforward_layernorm.weight"] = np.ones((dm,), dtype=np.float32)
                tensors[f"{pfx}.post_feedforward_layernorm.weight"] = np.ones((dm,), dtype=np.float32)
                tensors[f"{pfx}.layer_scalar"] = np.array([1.0], dtype=np.float32)
                tensors[f"{pfx}.self_attn.q_norm.weight"] = np.ones((hd,), dtype=np.float32)
                tensors[f"{pfx}.self_attn.k_norm.weight"] = np.ones((hd,), dtype=np.float32)
                make_fitq(tensors, f"{pfx}.self_attn.q_proj", nh * hd, dm)
                make_fitq(tensors, f"{pfx}.self_attn.k_proj", nkv * hd, dm)
                if is_swa:
                    make_fitq(tensors, f"{pfx}.self_attn.v_proj", nkv * hd, dm)
                make_fitq(tensors, f"{pfx}.self_attn.o_proj", dm, nh * hd)
                make_fitq(tensors, f"{pfx}.mlp.gate_proj", ff, dm)
                make_fitq(tensors, f"{pfx}.mlp.up_proj", ff, dm)
                make_fitq(tensors, f"{pfx}.mlp.down_proj", dm, ff)

            write_safetensors(pack / "model.safetensors", tensors)
            out_gguf = root / "gemma4_dense.gguf"
            receipt_p = root / "receipt.json"
            receipt = imp.import_exl3_fitq(pack, out_gguf, receipt_p)
            self.assertEqual(receipt["arch"], "gemma4")
            self.assertEqual(receipt["embed_source"], "exl3_mul1_trellis")
            self.assertTrue(out_gguf.is_file())

            # Inspect generated GGUF header metadata & tensor names
            raw = out_gguf.read_bytes()
            self.assertEqual(raw[:4], b"GGUF")
            ver, nt, nkv_cnt = struct.unpack_from("<IQQ", raw, 4)
            self.assertEqual(ver, 3)
            self.assertGreater(nkv_cnt, 15)
            off = 24
            kvs: dict[str, object] = {}
            def rstr() -> str:
                nonlocal off
                ln = struct.unpack_from("<Q", raw, off)[0]; off += 8
                s = raw[off:off + ln].decode("utf-8"); off += ln
                return s
            def rval(t: int):
                nonlocal off
                if t == 7: v = bool(raw[off]); off += 1; return v
                if t == 4: v = struct.unpack_from("<I", raw, off)[0]; off += 4; return v
                if t == 5: v = struct.unpack_from("<i", raw, off)[0]; off += 4; return v
                if t == 6: v = struct.unpack_from("<f", raw, off)[0]; off += 4; return v
                if t == 8: return rstr()
                if t == 9:
                    et, ln = struct.unpack_from("<IQ", raw, off); off += 12
                    return [rval(et) for _ in range(ln)]
                raise AssertionError(f"unexpected type {t}")
            for _ in range(nkv_cnt):
                k = rstr(); t = struct.unpack_from("<I", raw, off)[0]; off += 4
                kvs[k] = rval(t)
            names = []
            for _ in range(nt):
                nm = rstr(); nd = struct.unpack_from("<I", raw, off)[0]; off += 4
                off += 8 * nd + 4 + 8
                names.append(nm)
            self.assertEqual(kvs["general.architecture"], "gemma4")
            self.assertEqual(kvs["gemma4.attention.sliding_window_pattern"], [True, False])
            self.assertEqual(kvs["gemma4.attention.head_count_kv"], [2, 1])
            self.assertEqual(kvs["tokenizer.ggml.model"], "gemma4")
            self.assertIn("token_embd.weight", names)
            self.assertIn("output.weight", names)
            self.assertIn("rope_freqs.weight", names)
            self.assertIn("blk.0.attn_v.weight", names)
            self.assertNotIn("blk.1.attn_v.weight", names)
            self.assertIn("blk.1.ffn_down.weight", names)
            self.assertEqual(len([n for n in names if "vision" in n]), 0)

    def test_manifest_v2_qwen35moe_fused_experts_and_vperm(self) -> None:
        rng = np.random.default_rng(2027)
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pack = root / "q35moe_pack"
            pack.mkdir()
            d = 256
            moe_ff = 128
            shared_ff = 128
            n_exp = 4
            n_used = 2
            nk, nv, dk, dv = 2, 4, 128, 128
            qkv_n = 2 * nk * dk + nv * dv  # 256 + 256 + 512 = 1024
            z_n = nv * dv  # 512
            vocab = 128
            (pack / "config.json").write_text(json.dumps({
                "model_type": "qwen3_5_moe",
                "hidden_size": d,
                "intermediate_size": moe_ff,
                "moe_intermediate_size": moe_ff,
                "shared_expert_intermediate_size": shared_ff,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "num_experts": n_exp,
                "num_experts_per_tok": n_used,
                "norm_topk_prob": True,
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": dk,
                "linear_num_key_heads": nk,
                "linear_num_value_heads": nv,
                "linear_value_head_dim": dv,
                "vocab_size": vocab,
                "bos_token_id": 125,
                "eos_token_id": 126,
                "pad_token_id": 124,
                "rms_norm_eps": 1e-6,
                "layer_types": ["linear_attention", "full_attention"],
                "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25, "mrope_section": [11, 5, 0]},
            }), encoding="utf-8")
            (pack / "tokenizer.json").write_text(json.dumps({
                "model": {"vocab": {f"t{i}": i for i in range(124)}, "merges": []},
                "added_tokens": [
                    {"id": 124, "content": "<|endoftext|>", "special": True},
                    {"id": 125, "content": "<|im_start|>", "special": True},
                    {"id": 126, "content": "<|im_end|>", "special": True},
                    {"id": 127, "content": "<|extra|>", "special": True},
                ],
            }), encoding="utf-8")
            (pack / "tokenizer_config.json").write_text(json.dumps({
                "bos_token": "<|im_start|>", "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
            }), encoding="utf-8")

            tensors: dict[str, np.ndarray] = {}
            recs: dict[str, dict[str, object]] = {}

            def add_signs(name: str, elems: int) -> str:
                key = f"{name}.signs"
                tensors[key] = rng.integers(1, 1 << 30, size=(elems // 32,), dtype="<u4")
                recs[name] = {"kind": "signs", "shape": [elems], "parts": {"bits": key}}
                return name

            def add_fitq(name: str, n: int, k: int, sign_in: str, *, kind: str = "packed", code: str = "fq4", with_weight_sfx: bool = True) -> None:
                s_row_k = f"{name}.s_row"
                os_k = f"{name}.out_signs"
                tensors[s_row_k] = (np.arange(n, dtype=np.float32) + 1.0) * 0.001
                tensors[os_k] = rng.integers(1, 1 << 30, size=(n // 32,), dtype="<u4")
                if kind == "packed":
                    st_k = f"{name}.streams"
                    w = imp.CODE_BY_NAME[code][2]
                    tensors[st_k] = rng.integers(0, 1 << 30, size=(k // 16, n // 16, w), dtype="<u4")
                    recs[name] = {
                        "kind": "packed", "code": code, "shape": [n, k], "rot_in": 128, "rot_out": 128,
                        "sign_in": sign_in, "parts": {"streams": st_k, "s_row": s_row_k, "out_signs": os_k},
                    }
                else:
                    q_k = f"{name}.q"
                    tensors[q_k] = rng.integers(0, 256, size=(n, k), dtype=np.uint8)
                    recs[name] = {
                        "kind": "plain8", "shape": [n, k], "rot_in": 128, "rot_out": 128,
                        "sign_in": sign_in, "parts": {"u8": q_k, "s_row": s_row_k, "out_signs": os_k},
                    }

            def add_ex(name: str, arr: np.ndarray) -> None:
                tensors[name] = arr.astype(np.float32)
                recs[name] = {"kind": "exact", "shape": list(arr.shape), "parts": {"data": name}}

            # int8row embedding + int8row lm_head
            for src in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
                tensors[f"{src}.q"] = rng.integers(1, 255, size=(vocab, d), dtype=np.uint8)
                tensors[f"{src}.scales"] = np.full((vocab,), 0.05, dtype=np.float16)
                recs[src] = {"kind": "int8row", "shape": [vocab, d], "parts": {"u8": f"{src}.q", "scale": f"{src}.scales"}}
            add_ex("model.language_model.norm.weight", np.zeros((d,), dtype=np.float32))

            # Layer 0: linear_attention + MoE
            p0 = "model.language_model.layers.0"
            s_qkv = add_signs("L0.in.linear_attn.in_proj_qkv", d)
            s_out = add_signs("L0.in.linear_attn.out_proj", z_n)
            s_gu = add_signs("L0.in.mlp.experts.gate_up", d)
            s_sd = add_signs("L0.in.mlp.shared_expert.down_proj", shared_ff)
            add_ex(f"{p0}.input_layernorm.weight", np.zeros((d,), dtype=np.float32))
            add_ex(f"{p0}.post_attention_layernorm.weight", np.zeros((d,), dtype=np.float32))
            add_fitq(f"{p0}.linear_attn.in_proj_qkv.weight", qkv_n, d, s_qkv, code="fq5p5")
            add_fitq(f"{p0}.linear_attn.in_proj_z.weight", z_n, d, s_qkv, code="fq5p5")
            add_fitq(f"{p0}.linear_attn.out_proj.weight", d, z_n, s_out, kind="plain8")
            add_ex(f"{p0}.linear_attn.in_proj_b.weight", np.arange(nv * d, dtype=np.float32).reshape(nv, d))
            add_ex(f"{p0}.linear_attn.in_proj_a.weight", np.arange(nv * d, dtype=np.float32).reshape(nv, d) + 100.0)
            add_ex(f"{p0}.linear_attn.conv1d.weight", np.arange(qkv_n * 4, dtype=np.float32).reshape(qkv_n, 1, 4))
            add_ex(f"{p0}.linear_attn.dt_bias", np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32))
            add_ex(f"{p0}.linear_attn.A_log", np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32))
            add_ex(f"{p0}.linear_attn.norm.weight", np.ones((dv,), dtype=np.float32) * 0.9)
            add_ex(f"{p0}.mlp.gate.weight", rng.normal(size=(n_exp, d)).astype(np.float32))
            add_ex(f"{p0}.mlp.shared_expert_gate.weight", rng.normal(size=(1, d)).astype(np.float32))
            add_fitq(f"{p0}.mlp.shared_expert.gate_proj.weight", shared_ff, d, s_gu, code="fq6")
            add_fitq(f"{p0}.mlp.shared_expert.up_proj.weight", shared_ff, d, s_gu, code="fq6")
            add_fitq(f"{p0}.mlp.shared_expert.down_proj.weight", d, shared_ff, s_sd, code="fq6")
            for e in range(n_exp):
                s_dn = add_signs(f"L0.in.mlp.experts.{e}.down", moe_ff)
                add_fitq(f"{p0}.mlp.experts.{e}.gate_up", 2 * moe_ff, d, s_gu, code="fq3" if e % 2 == 0 else "fq4")
                add_fitq(f"{p0}.mlp.experts.{e}.down", d, moe_ff, s_dn, code="fq3p5")

            # Layer 1: full_attention + MoE
            p1 = "model.language_model.layers.1"
            s_q = add_signs("L1.in.self_attn.q_proj", d)
            s_o = add_signs("L1.in.self_attn.o_proj", 512)
            s_gu1 = add_signs("L1.in.mlp.experts.gate_up", d)
            s_sd1 = add_signs("L1.in.mlp.shared_expert.down_proj", shared_ff)
            add_ex(f"{p1}.input_layernorm.weight", np.zeros((d,), dtype=np.float32))
            add_ex(f"{p1}.post_attention_layernorm.weight", np.zeros((d,), dtype=np.float32))
            add_fitq(f"{p1}.self_attn.q_proj.weight", 1024, d, s_q, code="fq6")
            add_fitq(f"{p1}.self_attn.k_proj.weight", 256, d, s_q, code="fq6")
            add_fitq(f"{p1}.self_attn.v_proj.weight", 256, d, s_q, code="fq6")
            add_fitq(f"{p1}.self_attn.o_proj.weight", d, 512, s_o, code="fq6")
            add_ex(f"{p1}.self_attn.q_norm.weight", np.zeros((128,), dtype=np.float32))
            add_ex(f"{p1}.self_attn.k_norm.weight", np.zeros((128,), dtype=np.float32))
            add_ex(f"{p1}.mlp.gate.weight", rng.normal(size=(n_exp, d)).astype(np.float32))
            add_ex(f"{p1}.mlp.shared_expert_gate.weight", rng.normal(size=(1, d)).astype(np.float32))
            add_fitq(f"{p1}.mlp.shared_expert.gate_proj.weight", shared_ff, d, s_gu1, code="fq6")
            add_fitq(f"{p1}.mlp.shared_expert.up_proj.weight", shared_ff, d, s_gu1, code="fq6")
            add_fitq(f"{p1}.mlp.shared_expert.down_proj.weight", d, shared_ff, s_sd1, code="fq6")
            for e in range(n_exp):
                s_dn = add_signs(f"L1.in.mlp.experts.{e}.down", moe_ff)
                add_fitq(f"{p1}.mlp.experts.{e}.gate_up", 2 * moe_ff, d, s_gu1, code="fq4")
                add_fitq(f"{p1}.mlp.experts.{e}.down", d, moe_ff, s_dn, code="fq4")

            write_safetensors(pack / "model.safetensors", tensors)
            (pack / "fitq_manifest.json").write_text(json.dumps({
                "format": "FITQ", "version": "2.0", "tile_order": "input_major", "tensors": recs,
            }), encoding="utf-8")

            out_gguf = root / "q35moe.gguf"
            receipt_p = root / "receipt.json"
            rec = imp.import_manifest_v2(pack, out_gguf, receipt_p)
            self.assertEqual(rec["arch"], "qwen35moe")
            self.assertEqual(rec["v_head_perm"], "grouped->strided")
            self.assertEqual(rec["excluded_counts"]["other"], 0)

            # Parse GGUF header and verify exact tensor contents for v_perm=[0,2,1,3] & fused gate_up splits
            raw = out_gguf.read_bytes()
            ver, nt, nkv_cnt = struct.unpack_from("<IQQ", raw, 4)
            self.assertEqual(ver, 3)
            off = 24
            def rstr() -> str:
                nonlocal off
                ln = struct.unpack_from("<Q", raw, off)[0]; off += 8
                s = raw[off:off + ln].decode("utf-8"); off += ln
                return s
            def rval(t: int):
                nonlocal off
                if t == 7: v = bool(raw[off]); off += 1; return v
                if t == 4: v = struct.unpack_from("<I", raw, off)[0]; off += 4; return v
                if t == 5: v = struct.unpack_from("<i", raw, off)[0]; off += 4; return v
                if t == 6: v = struct.unpack_from("<f", raw, off)[0]; off += 4; return v
                if t == 8: return rstr()
                if t == 9:
                    et, ln = struct.unpack_from("<IQ", raw, off); off += 12
                    return [rval(et) for _ in range(ln)]
                raise AssertionError(f"unexpected type {t}")
            kvs: dict[str, object] = {}
            for _ in range(nkv_cnt):
                k = rstr(); t = struct.unpack_from("<I", raw, off)[0]; off += 4
                kvs[k] = rval(t)
            tinfo: dict[str, tuple[list[int], int, int]] = {}
            for _ in range(nt):
                nm = rstr(); nd = struct.unpack_from("<I", raw, off)[0]; off += 4
                dims = list(struct.unpack_from(f"<{nd}Q", raw, off)); off += 8 * nd
                gty, toff = struct.unpack_from("<IQ", raw, off); off += 12
                tinfo[nm] = (dims, gty, toff)
            data_base = imp.align_up(off, 32)
            self.assertEqual(kvs["general.architecture"], "qwen35moe")
            self.assertEqual(kvs["qwen35moe.expert_count"], n_exp)
            self.assertEqual(kvs["qwen35moe.expert_used_count"], n_used)
            self.assertEqual(kvs["tokenizer.ggml.bos_token_id"], 125)
            self.assertEqual(kvs["tokenizer.ggml.eos_token_id"], 126)
            self.assertEqual(kvs["tokenizer.ggml.padding_token_id"], 124)
            self.assertEqual(kvs["tokenizer.ggml.add_bos_token"], False)

            perm = np.array([0, 2, 1, 3], dtype=np.int64)
            def get_bytes(nm: str, sz: int) -> bytes:
                base = data_base + tinfo[nm][2]
                return raw[base:base + sz]

            # Check dt_bias & ssm_a permuted by [0, 2, 1, 3]
            dt_got = np.frombuffer(get_bytes("blk.0.ssm_dt.bias", 16), dtype="<f4")
            np.testing.assert_array_equal(dt_got, np.array([10.0, 30.0, 20.0, 40.0], dtype=np.float32))
            sa_got = np.frombuffer(get_bytes("blk.0.ssm_a", 16), dtype="<f4")
            np.testing.assert_allclose(sa_got, -np.exp(np.array([0.0, 2.0, 1.0, 3.0], dtype=np.float32)))

            # Check conv1d V-slice permuted, Q/K untouched
            conv_got = np.frombuffer(get_bytes("blk.0.ssm_conv1d.weight", qkv_n * 4 * 4), dtype="<f4").reshape(qkv_n, 4)
            conv_src = tensors[f"{p0}.linear_attn.conv1d.weight"][:, 0, :]
            np.testing.assert_array_equal(conv_got[:512], conv_src[:512])
            np.testing.assert_array_equal(conv_got[512:], conv_src[512:].reshape(4, 128, 4)[perm].reshape(512, 4))

            # Check in_proj_qkv V-slice s_row & tiles permuted, Q/K untouched
            qkv_slab = get_bytes("blk.0.attn_qkv.weight", imp.ftq2_slab_size(qkv_n, d, 44, True, True, False))
            qh = parse_ftq2_header(qkv_slab)
            q_sr = np.frombuffer(qkv_slab, dtype="<f4", count=qkv_n, offset=qh["off_srow"])
            src_sr = tensors[f"{p0}.linear_attn.in_proj_qkv.weight.s_row"]
            np.testing.assert_array_equal(q_sr[:512], src_sr[:512])
            np.testing.assert_array_equal(q_sr[512:], src_sr[512:].reshape(4, 128)[perm].reshape(512))

            # Check plain8 out_proj matches permuting q_u8 columns BEFORE tiling, plus suh input signs permuted
            op_slab = get_bytes("blk.0.ssm_out.weight", imp.ftq2_slab_size(d, z_n, 64, True, True, False))
            oh = parse_ftq2_header(op_slab)
            op_suh = np.frombuffer(op_slab, dtype="<u4", count=z_n // 32, offset=oh["off_suh"])
            np.testing.assert_array_equal(op_suh, tensors["L0.in.linear_attn.out_proj.signs"].reshape(4, 4)[perm].reshape(16))
            op_tiles = np.frombuffer(op_slab, dtype="<u4", count=(d // 16) * (z_n // 16) * 64, offset=oh["off_tiles"]).reshape(d // 16, z_n // 16, 64)
            q_perm = tensors[f"{p0}.linear_attn.out_proj.weight.q"].reshape(d, 4, 128)[:, perm, :].reshape(d, z_n)
            ref_tiles = np.ascontiguousarray(q_perm.reshape(d // 16, 16, z_n // 16, 16).transpose(0, 2, 1, 3)).view("<u4").reshape(d // 16, z_n // 16, 64)
            np.testing.assert_array_equal(op_tiles, ref_tiles)

            # Check FTQG v1 split of fused gate_up for expert 0 (fq3) and expert 1 (fq4)
            for role, half in (("gate", 0), ("up", 1)):
                nm = f"blk.0.ffn_{role}_exps.weight"
                base = data_base + tinfo[nm][2]
                magic, fver, cnt = struct.unpack_from("<4sII", raw, base)
                self.assertEqual((magic, fver, cnt), (b"FTQG", 1, n_exp))
                offs = struct.unpack_from(f"<{n_exp + 1}I", raw, base + 12)
                for e, code in ((0, "fq3"), (1, "fq4")):
                    w = imp.CODE_BY_NAME[code][2]
                    eslab = raw[base + offs[e]:base + offs[e] + imp.ftq2_slab_size(moe_ff, d, w, True, True, False)]
                    eh = parse_ftq2_header(eslab)
                    self.assertEqual((eh["code_id"], eh["rows_n"], eh["cols_k"]), (imp.CODE_BY_NAME[code][0], moe_ff, d))
                    esr = np.frombuffer(eslab, dtype="<f4", count=moe_ff, offset=eh["off_srow"])
                    src_gu_sr = tensors[f"{p0}.mlp.experts.{e}.gate_up.s_row"]
                    np.testing.assert_array_equal(esr, src_gu_sr[half * moe_ff:(half + 1) * moe_ff])
                    etiles = np.frombuffer(eslab, dtype="<u4", count=(moe_ff // 16) * (d // 16) * w, offset=eh["off_tiles"]).reshape(moe_ff // 16, d // 16, w)
                    src_st = tensors[f"{p0}.mlp.experts.{e}.gate_up.streams"]
                    np.testing.assert_array_equal(etiles, src_st[:, half * (moe_ff // 16):(half + 1) * (moe_ff // 16), :].transpose(1, 0, 2))
                    esvh = np.frombuffer(eslab, dtype="<u4", count=moe_ff // 32, offset=eh["off_svh"])
                    np.testing.assert_array_equal(esvh, tensors[f"{p0}.mlp.experts.{e}.gate_up.out_signs"][half * (moe_ff // 32):(half + 1) * (moe_ff // 32)])

            # Unaccounted stray record must fail before writing
            recs["stray.unknown"] = {"kind": "exact"}
            (pack / "fitq_manifest.json").write_text(json.dumps({
                "format": "FITQ", "version": "2.0", "tile_order": "input_major", "tensors": recs,
            }), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                imp.import_manifest_v2(pack, root / "bad.gguf", root / "bad.json")


if __name__ == "__main__":
    unittest.main()
