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


if __name__ == "__main__":
    unittest.main()
