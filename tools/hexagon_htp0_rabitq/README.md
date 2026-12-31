# Hexagon v73 NPU (`HTP0`-Only) Split-RaBitQ Harness

Standalone C++ verification harness for the 7th hardware execution path in the Split-RaBitQ arXiv paper (*From Vector Search to Token Generation: Cross-Architecture Evaluation of Subspace-Deflated Split-RaBitQ for Fail-Closed LLM Vocabulary Screening*).

Licensed **`MIT OR Apache-2.0`** matching the root repository. Zero AGPL code is included.

## Files

| File | SHA-256 | Purpose |
| --- | --- | --- |
| `npu_qwen35_rabitq.cpp` | `d14942d15b8acccb644b256ea7ca4e096cfc00bb48a6cf64b9740d91b930f238` | `v2/v3` pure `HTP0`-only `Qwen3.5-2B-pure-Q4_0.gguf` inference + Subspace-Deflated Split-RaBitQ (`Q1_0` nested 1-bit + 2nd-bit delta, `Q8_0` `p_q8`, Kronecker `H_32 × H_64` WHT, fail-closed exact fallback, live full-head audit) |
| `probe_bw.cpp` | `4a438193b199d8414edb197fc2327e98ba336bc6b4f65e1fb8373f85ebfa5116` | Chained `K=1` vs `K=9` `HTP0` matmul microbenchmark isolating DSP sustained bandwidth from synchronous FastRPC round-trip overhead |

## Isolation & Link Contract

- Links **only** `libggml-hexagon.so.1` and `libggml-base.so.1` (with `libggml-htp-v73.so` CDSP skeleton via FastRPC); **zero** `libggml-cpu`, `libggml`, or `libllama`.
- Hardware: Qualcomm Snapdragon X (`X1-26-100`) Hexagon v73 NPU (`HTP0`, `6` threads, `4` HVX, `1` HMX, `8 MB` VTCM, burst power mode).
- `ggml-hexagon` build provenance (`npu-iq`): base commit `cc063c92ce1f190ae0613dc6128f3bfe85f20e5f` + `apply_hex_w8a8_min.py` + `hex-iq-native.patch` (`sha256` prefix `8badd6514d8973c8`); `libggml-htp-v73.so` (`7e6d33ca672f3349`), `libggml-hexagon.so.1.2.0` (`ac41147700858a11`).

## Build

Compile on Linux/ARM64 against the `ggml` headers and the `npu-iq` `libggml-hexagon` / `libggml-base` shared libraries:

```sh
g++ -O3 -std=c++17 -I<GGML_INCLUDE_DIR> npu_qwen35_rabitq.cpp \
  -L<HEXAGON_LIB_DIR> -lggml-hexagon -lggml-base -Wl,-rpath,<HEXAGON_LIB_DIR> \
  -o npu_qwen35_rabitq_v2

g++ -O3 -std=c++17 -I<GGML_INCLUDE_DIR> probe_bw.cpp \
  -L<HEXAGON_LIB_DIR> -lggml-hexagon -lggml-base -Wl,-rpath,<HEXAGON_LIB_DIR> \
  -o probe_bw
```

Set `ADSP_LIBRARY_PATH=<HEXAGON_LIB_DIR>` when running so FastRPC locates `libggml-htp-v73.so`.

## Reference Artifact SHA-256 Hashes

- Compiled `npu_qwen35_rabitq_v2`: `6291483f3cf05d5a8b63964338999a9db7ffa851c2e9fe772a6f589970b9a4ac`
- Compiled `probe_bw`: `c3c2f7f1dd3ca4ea712829800d53f5961e1a581636c8db400e43f8486769b862`
- Model `Qwen3.5-2B-pure-Q4_0.gguf`: `77c6c501a7be53e846017c39663d70f8673d9e3a3ec0ca6fcf185900ea7eabcc`
- `v1/v2` basis `qwen35_2b_q40_actpca_r128.f32`: `358138187a67d50da66cbc468b2a144fc2065250428e14a7251c737c56f25e63`
- `v3` expanded basis `qwen35_2b_q40_actpca_v3_r128.f32`: `d30751fda96f9a91d716dc67d39cf8da7e27f089ae5d87d3940c1c5f9c0a0091`
- Generated-text SHA-256 across all 5 `v2/v3` runs: `1feaa2c2a9debb8d7f7fad0452cde973c4cd955247599df208efc2b96a8fd15e`

## Measured `HTP0` Sustained Bandwidth (`probe_bw`)

Buffers are filled with constant byte `0x3c` (`32.21–272.81 MiB`, all well above the `8 MB` VTCM), chained with sequential `y[0:D]` dependency (`3` warmup + `15` timed iterations at `K=1` and `K=9`).

| Tensor Type | Shape | Size | `K=1` (`ms`) | `K=9` (`ms`) | DSP / op (`ms`) | FastRPC ovh (`ms`) | Sustained BW (`GB/s`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q1_0` | `248,320 × 2,048` | `68.20 MiB` | `15.027` | `47.317` | `4.036` | `10.990` | **`17.72`** |
| `Q2_K` | `248,320 × 2,048` | `159.14 MiB` | `16.273` | `60.051` | `5.472` | `10.801` | **`30.49`** |
| `Q4_0` | `248,320 × 2,048` | `272.81 MiB` | `16.643` | `57.356` | `5.089` | `11.554` | **`56.21`** |
| `Q8_0_R` | `248,320 × 128` | `32.21 MiB` | `11.435` | `15.563` | `0.516` | `10.919` | **`65.45`** |

Each unbatched synchronous graph call pays `~10.8–11.6 ms` of FastRPC round-trip overhead. Combined with `Q1_0`'s lower HVX/HMX throughput (`17.72 GB/s` vs `56.21 GB/s` for `Q4_0`), Stage 1 alone (`~18.55 ms`) ties the full `Q4_0` head (`~18.38 ms`) before Stage 2, Stage 3, or fail-closed fallbacks run.
