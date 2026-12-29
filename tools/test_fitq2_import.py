#!/usr/bin/env python3
"""Unit tests for tools/fitq2_import.py (lossless int8row->Q8_0, FTQ2 slab layout, rejection checks)."""
import struct
import sys
import pathlib
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fitq2_import as imp


def test_int8row_to_q8_0_bit_exact():
    rng = np.random.default_rng(42)
    R, d = 17, 128
    q_u8 = rng.integers(1, 256, size=(R, d), dtype=np.uint8)
    scales_f16 = rng.uniform(0.001, 0.5, size=(R,)).astype(np.float16)
    raw = imp.int8row_to_q8_0(q_u8, scales_f16)
    nb = d // 32
    assert len(raw) == R * nb * 34

    # Reconstruct from Q8_0 bytes and verify 0-bit exact match with (u8 - 128) * s_f16
    recon = np.empty((R, d), dtype=np.float32)
    off = 0
    for r in range(R):
        for b in range(nb):
            s_val = np.frombuffer(raw[off:off + 2], dtype="<f2")[0].astype(np.float32)
            qs = np.frombuffer(raw[off + 2:off + 34], dtype=np.int8).astype(np.float32)
            recon[r, b * 32:(b + 1) * 32] = qs * s_val
            off += 34
    ref = (q_u8.astype(np.int32) - 128).astype(np.float32) * scales_f16.astype(np.float32)[:, None]
    assert np.array_equal(recon, ref), f"max diff = {np.max(np.abs(recon - ref))}"
    print("PASS test_int8row_to_q8_0_bit_exact")


def test_ftq2_slab_all_16_codes():
    N, K = 32, 64
    for cname, (cid, _kx4, w, cx2, ubits) in imp.CODE_BY_NAME.items():
        s_row = np.ones((N,), dtype=np.float32) * 0.25
        tiles = np.arange((N // 16) * (K // 16) * w, dtype="<u4").reshape(N // 16, K // 16, w)
        suh = np.array([0xA5A5A5A5, 0x5A5A5A5A], dtype="<u4")
        svh = np.array([0xDEADBEEF], dtype="<u4")
        slab = imp.build_ftq2_slab(cname, N, K, 16, 16, s_row, tiles, suh, svh)
        magic, ver, swiz, r_cid, r_n, r_k, r_w, r_cx2, r_ub, r_ri, r_ro, o_suh, o_svh, o_svz, o_sr, o_t, tot, res, flg = struct.unpack(
            "<IHH i II Hh I HH IIIIII II", slab[:64]
        )
        assert magic == imp.FITQ2_MAGIC
        assert ver == 2 and swiz == 1
        assert r_cid == cid and r_n == N and r_k == K and r_w == w and r_cx2 == cx2 and r_ub == ubits
        assert r_ri == 16 and r_ro == 16
        assert o_t % 64 == 0 and tot == len(slab)
        assert o_svz == 0 and res == 0 and flg == 0
        got_tiles = np.frombuffer(slab[o_t:o_t + tiles.nbytes], dtype="<u4").reshape(tiles.shape)
        assert np.array_equal(got_tiles, tiles)
        ty, env_len = imp.pick_envelope(N, K, len(slab))
        assert env_len >= len(slab)
    print(f"PASS test_ftq2_slab_all_16_codes ({len(imp.CODE_BY_NAME)} codes)")


def test_reject_bad_dims():
    try:
        imp.build_ftq2_slab("fq4", 15, 64, 1, 1, np.ones(15, np.float32), np.zeros((1, 4, 32), "<u4"), None, None)
        raise AssertionError("Should have rejected non-multiple-of-16 rows")
    except ValueError:
        pass
    print("PASS test_reject_bad_dims")


if __name__ == "__main__":
    test_int8row_to_q8_0_bit_exact()
    test_ftq2_slab_all_16_codes()
    test_reject_bad_dims()
    print("ALL FITQ2 IMPORT UNIT TESTS PASSED")
