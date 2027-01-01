#!/usr/bin/env python3
"""Fetch only the BF16 MiniCPM-o 5.5 audio encoder + projector tensors from public Hugging Face.

Uses HTTP Range requests against the pinned OpenBMB checkpoint revision so only the 627 MB of
`apm.*` and `audio_projection_layer.*` BF16 tensors are downloaded (no full 8.5 GB shard pull,
no Halo access, no faf dependency). Writes an immutable local `.safetensors` pack + SHA-256 sidecar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import urllib.request
from pathlib import Path

REV = "360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be"
REPO = "openbmb/MiniCPM-o-5_5"
SHARDS = ["model-00015-of-00016.safetensors", "model-00016-of-00016.safetensors"]


def fetch_range(url: str, start: int, end_incl: int, dst_f) -> int:
    # Chunked 32 MiB requests for resumable progress and clean error recovery.
    step = 32 * 1024 * 1024
    pos = start
    written = 0
    while pos <= end_incl:
        hi = min(end_incl, pos + step - 1)
        req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{hi}"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            if status not in (200, 206):
                raise RuntimeError(f"HTTP {status} for {url} [{pos}-{hi}]")
            while True:
                buf = resp.read(1024 * 1024)
                if not buf:
                    break
                dst_f.write(buf)
                written += len(buf)
        pos = hi + 1
    expect = end_incl - start + 1
    if written != expect:
        raise RuntimeError(f"Short read {written} != {expect} for {url}")
    return written


def read_header(url: str) -> tuple[int, dict]:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-65535"})
    with urllib.request.urlopen(req, timeout=30) as r:
        buf = r.read()
    (hl,) = struct.unpack_from("<Q", buf, 0)
    if len(buf) < 8 + hl:
        req = urllib.request.Request(url, headers={"Range": f"bytes=0-{8 + hl - 1}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            buf = r.read()
    return 8 + hl, json.loads(buf[8 : 8 + hl].decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.is_file() and out_p.with_suffix(".safetensors.json").is_file():
        print(f"already exists: {out_p}")
        return

    out_meta: dict[str, dict] = {}
    ranges: list[tuple[str, int, int]] = []
    cur_off = 0
    for shard in SHARDS:
        url = f"https://huggingface.co/{REPO}/resolve/{REV}/{shard}"
        data_base, hdr = read_header(url)
        entries = sorted(
            [(k, v) for k, v in hdr.items() if k != "__metadata__" and k.startswith(("apm.", "audio_"))],
            key=lambda kv: kv[1]["data_offsets"][0],
        )
        mn = entries[0][1]["data_offsets"][0]
        mx = entries[-1][1]["data_offsets"][1]
        total_b = sum(v["data_offsets"][1] - v["data_offsets"][0] for _, v in entries)
        if mx - mn != total_b:
            raise RuntimeError(f"{shard}: non-contiguous audio range ({mx - mn} != {total_b})")
        for k, v in entries:
            if v["dtype"] != "BF16":
                raise RuntimeError(f"{shard}:{k}: expected BF16, got {v['dtype']}")
            s0, s1 = v["data_offsets"]
            out_meta[k] = {
                "dtype": "BF16",
                "shape": v["shape"],
                "data_offsets": [cur_off + (s0 - mn), cur_off + (s1 - mn)],
            }
        ranges.append((url, data_base + mn, data_base + mx - 1))
        cur_off += total_b
        print(f"plan {shard}: {len(entries)} tensors, {total_b} bytes, remote [{data_base+mn}..{data_base+mx-1}]")

    out_meta["__metadata__"] = {
        "source_repo": REPO,
        "source_revision": REV,
        "format": "bf16_audio_subset",
        "shards": ",".join(SHARDS),
    }
    hdr_bytes = json.dumps(out_meta, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad

    tmp_p = out_p.with_suffix(".safetensors.tmp")
    h = hashlib.sha256()
    with open(tmp_p, "wb") as f:
        lb = struct.pack("<Q", len(hdr_bytes))
        f.write(lb); h.update(lb)
        f.write(hdr_bytes); h.update(hdr_bytes)
        for url, s0, s1 in ranges:
            print(f"downloading {s1 - s0 + 1} bytes from {url.rsplit('/', 1)[-1]}...", flush=True)
            pos = s0
            step = 32 * 1024 * 1024
            while pos <= s1:
                hi = min(s1, pos + step - 1)
                req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{hi}"})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    got = 0
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        f.write(buf)
                        h.update(buf)
                        got += len(buf)
                    if got != hi - pos + 1:
                        raise RuntimeError(f"short chunk {got} != {hi - pos + 1}")
                pos = hi + 1
    tmp_p.rename(out_p)
    sha = h.hexdigest()
    manifest = {
        "path": str(out_p),
        "size": out_p.stat().st_size,
        "sha256": sha,
        "source_repo": REPO,
        "source_revision": REV,
        "tensor_count": len(out_meta) - 1,
        "total_data_bytes": cur_off,
    }
    out_p.with_suffix(".safetensors.json").write_text(json.dumps(manifest, indent=2))
    print(f"done: {out_p} size={manifest['size']} sha256={sha}")


if __name__ == "__main__":
    main()
