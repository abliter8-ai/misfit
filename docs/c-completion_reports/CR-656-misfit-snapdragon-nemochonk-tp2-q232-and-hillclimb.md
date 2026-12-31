# CR-656 — Snapdragon X NemoChonk-Nano 95B `TP=2`: `Q2_32` 32-Weight-Group Kernel, Lossless `Q2_32` MTP Drafting, Code-Matched `mixed` Experts, and `128K` Qualification

- **Date:** 2026-12-31
- **Status:** Complete (new `Q2_32` ARMv8.6 `SDOT` + `SMMLA` `KLAY` kernel with `0-ULP` parity, `TORC_FITQ2_EXP_CACHE=q2k_lay|mixed`, `Q2_K` `vld4q_u8` second-pass rewrite, lossless `Q2_32` `blk.40` MTP drafting, `NPU_HOT_MB=680` / `NPU_MAX_MB=1950` qualification, `Split-RaBitQ` A/B rejection on sharded TP=2 heads, `16K`/`28K` recall at `128K` context, and non-ECC RAM bitflip diagnosis)
- **Hardware:** 2× Snapdragon X (`X1-26-100`, 8-core Oryon, 32 GiB LPDDR5X, Hexagon v73 NPU, dual-rail USB4 RDMA `usb4_rdma0` + `usb4_rdma1`, Ubuntu ARM64)
- **Model:** `nemochonk-fitq2-1p9-s125.torc` (layout-3 `.torc`, `30.53 GiB`, `40` trunk layers + `blk.40` MTP, `28` MoE layers × `512` experts / `10` used, `14,336` half-width routed experts per rank)
- **Verification Gate:** Oryon release build (`RUSTFLAGS="-C target-cpu=oryon-1"`) audited at **82/82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills**; `q2k_lay_matches_dequant_nv1_to_5` PASS; `q232_lay_matches_ref_and_gemm_nv1_to_16` PASS (**0-ULP bit-identical** `SDOT` vs `SMMLA` across `nv = 1, 2, 3, 4, 5, 16`); `GET /health` `"npu": "on"` before and after every qualified run; **100% needle recall** at `16K` and `28K`; **0 kB process swap**; clean `SIGTERM` FastRPC release (`signal-wait threads joined 1, not joined 0`, `/dev/fastrpc*` empty).

## 1. Executive Summary

Following [CR-631](./CR-631-torc-snapdragon-prefill-decode-remediation-and-hillclimb.md) (`275.9–281.3 tok/s` `22K–46K` cold prefill, `105.08 s` `28K` TTFT, `6.94–8.18 ms/pass` draft, `66–94 ms/pass` verify), we optimised 2-box USB4 RDMA `TP=2` NemoChonk-Nano 95B across expert layout, kernel design, NPU hot-expert residency, MTP drafting, and quality gates:

- **Recommended `128K` Full-Quality Configuration (`w6a`: `Q4_K` 10 GiB hot + `Q3_K` cold tail + lossless `Q2_32` MTP draft `blk.40` + `NPU_HOT_MB=680` / `NPU_MAX_MB=1950` + `MTP=3` + `PREFILL=q4`, `0 kB` swap, `1.17 / 1.33 GiB` free):**
  - `16K` prefill: **`369.50 tok/s`** (`36.77 s` TTFT, **`+33.9%`** vs `CR-631` `275.9`)
  - `28K` prefill: **`365.47 tok/s`** (`65.06 s` TTFT, **`-40.02 s` / `+32.5%`** vs `CR-631` `105.08 s`)
  - `MTP=3` decode: **`41.21`** math (`391`, exact baseline hash), **`44.84`** code (`68.4%` accept, clean Rust), **`39.67`** JSON (`55.6%` accept, valid `DotProd`), **`31.29`** prose (exact hash)
  - Quality: **100% pass** on math/prose/code/JSON and `16K` + `28K` needle recall at full `128K` context.
- **High-Headroom `128K` Configuration (`w6b`: uniform `Q3_K` trunk + lossless `Q2_32` draft + `NPU_HOT_MB=680` + `MTP=3`):**
  - `16K` / `28K` prefill: **`366.64 / 364.43 tok/s`**, **`3.11 / 3.72 GiB` free RAM**, `0 kB` swap, `100%` recall.
- **Peak-Speed / Low-RAM Experimental `Q2_32` Trunk (`w4a`/`w4b`: all `14,336` experts in `13.78 GiB`, `8.2–9.2 GiB` free RAM):**
  - `16K` prefill: **`375.11 tok/s`** (`36.22 s` TTFT, **`+36.0%`** vs `CR-631`)
  - Plain decode: **`34.85`** code (`+16.7%`), **`34.81`** JSON (`+17.8%`), **`37.35`** `16K` (`experts` down `5.74 → 3.93–4.23 ms/tok`, **`-26.3%`**)
  - `MTP=3` decode: **`48.67`** math (`65.1%`), **`47.12`** code (`60.9%`), **`41.89`** JSON (`56.0%`), **`37.96`** prose (`50.0%`); **bit-identical SHA-256** between plain and `MTP=3` on all four prompts.
  - **Documented caveat:** Uniform 2-bit trunk degraded formatting on `code`/`json` (reasoning leaked into `content`). Therefore keep `Q2_32` **opt-in for the trunk**, and use it **by default for the mathematically lossless `blk.40` MTP draft layer** (`1,008 MiB` vs `1,776 MiB` `Q4_K`, draft pass `6.9–8.2 ms → 4.1–6.1 ms`, **`-25%` to `-41%`**).

## 2. Exact `FITQ2` Code Histogram (`nemochonk-fitq2-1p9-s125.torc`)

Inspecting all `28,672` half-width routed expert matrices (`14,336` experts × `up`/`dn`) showed **100% are `<= 2.5 bpw`**:

| Code ID | Format | Nominal bpw | Matrices | Share |
| --- | --- | ---: | ---: | ---: |
| `c4` | `fq1p5` | 1.50 | `9,748` | `34.0%` |
| `c5` | `fq1p75` | 1.75 | `9,176` | `32.0%` |
| `c6` | `fq2` | 2.00 | `7,168` | `25.0%` |
| `c7` | `fq2p5` | 2.50 | `2,580` | `9.0%` |

## 3. Root-Cause Kernel Discovery: `Q2_32` vs GGML `Q2_K` vs `Q3_K` vs `Q4_K`

Initial `Q2_K` (`q2k_lay4`) testing cut RAM by **7.3 GiB/box** and lifted plain `code` decode **+10.9%** (`29.85 → 33.10 tok/s`), yet `16K` expert prefill regressed (`18.96 → 41.20 s`).

1. **First fix (`vld4q_u8` + `vmlal_s16` in `gemm_q2k_lay`):** The `dmin * bsums` subtraction loop re-read `mn` nibbles `nv` times with scalar loads. Rewriting it to chunk `nv` by 16 with a single `vld4q_u8` de-interleave dropped `16K` expert prefill **`41.20 → 26.32 s`** (`230.2 → 308.5 tok/s`).
2. **Real structural bottleneck (microbench on Oryon):** GGML `Q2_K` (`HALVES = true`, 16 groups/block) does **2× as many scale unpacks/multiplies** as `Q4_K` (`HALVES = false`, 8 groups/block).
3. **`Q2_32` in-RAM layout (`Q232_LAY_BYTES = 336`, exact same `2.625 bpw`):** Uses `Q4_K`'s `HALVES = false, MIN = true, KEEP = true` `SMMLA` fast path with 32-weight groups, **6-bit scales & mins** (4× finer than `Q2_K`'s 4-bit), half the weight loads per block, and **zero second pass** (`0-ULP` match with `q232_lay_matmul`):

| Shape | `m` | `Q2_32` `gemm+pk` (µs) | `Q2_K` `gemm+pk` (µs) | `Q3_K` `gemm+pk` (µs) | `Q4_K` `gemm+pk` (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1536×768` (`nb=3`) | `1` | **`27.4`** | `41.3` | `49.2` | `24.3` |
| `1536×768` (`nb=3`) | `4` | **`39.5`** | `61.7` | `62.9` | `38.3` |
| `1536×768` (`nb=3`) | `8` | **`67.4`** | `98.3` | `90.7` | `66.8` |
| `1536×768` (`nb=3`) | `16` | **`130.8`** | `183.0` | `157.1` | `129.7` |
| `1536×768` (`nb=3`) | `32` | **`258.1`** | `359.6` | `290.9` | `257.4` |
| `768×1536` (`nb=6`) | `16` | **`130.0`** | `181.5` | `156.9` | `130.5` |

`Q2_32` is **1.39–1.56× faster than `Q2_K`**, **1.13–1.80× faster than `Q3_K`**, and **tied with `Q4_K` even L1-hot** while using **43% less RAM and bandwidth**. Live `16K` expert prefill dropped **`26.32 → 18.40 s`** (`308.5 → 375.11 tok/s`) and decode dropped **`5.74 → 4.23 ms/tok`** (`3.93 ms/tok` at `16K`).

## 4. Full Sweep Table (`Node 0` + `Node 1`, `NPU` on with `MBUF=64,64`, `0 kB` swap)

| Run | Trunk Experts / MTP Draft | `NPU_HOT` / `MAX` | `MTP` | `16K` / `28K` `pp` (`tok/s`) | `math` / `code` / `prose` / `json` (`tg`) | Free RAM (`N0` / `N1`) | Quality |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `w0` (`NPU` fail N0) | `Q4_K` 15G + `Q3_K` tail | `0` / `1750` | off | `245.96` / — | `27.4 / 28.5 / 29.4 / 31.6` | `3.26 / 1.14 GiB` | Clean |
| `w0b` (baseline) | `Q4_K` 15G + `Q3_K` tail | `0` / `1750` | off | `353.62` / — | `27.2 / 29.9 / 29.5 / 29.6` | `1.85 / 1.12 GiB` | Clean (`UDOT`) |
| `w1a` (`Split-RaBitQ`) | all `Q3_K` + RaBitQ | `0` / `1750` | off | `362.65` / — | `25.1 / 27.5 / 27.9 / 27.5` | `3.54 / 3.31 GiB` | RaBitQ **rejected** (`+2.6 ms/tok`) |
| `w2b` | `Q4_K` 15G + `Q3_K` tail | `480` / `1750` | off | `370.70` / — | `27.3 / 30.1 / 29.3 / 29.5` | `1.30 / 0.39 GiB` | Clean |
| `w3a` (`Q2_K` vld4) | all `Q2_K` | `480` / `1750` | off | `308.47` / — | `30.0 / 34.7 / 27.0 / 31.2` | `9.36 / 8.14 GiB` | Soft (`code`/`json` leaked) |
| `w4a` (`Q2_32`) | all `Q2_32` | `480` / `1750` | off | **`375.11`** / — | `28.2 / 34.9 / 31.6 / 34.8` | **`9.25 / 8.34 GiB`** | Soft (`code`/`json` leaked) |
| `w4b` (`Q2_32`) | all `Q2_32` / `Q2_32` | `480` / `1750` | `3` | `374.16` / — | **`48.7 / 47.1 / 38.0 / 41.9`** | `8.19 / 8.33 GiB` | Soft (`code`/`json` leaked; exact MTP parity) |
| `w4c` (`BLOCK=2048`) | all `Q2_32` / `Q2_32` | `680` / `1950` | `4` | `373.21` / — | `41.0 / 45.5 / 34.4 / 41.3` | `7.74 / 7.92 GiB` | `MTP=4` slower than `MTP=3` |
| `w5a` | `Q4_K` 10G + `Q2_32` / `Q2_32` | `680` / `1950` | `3` | `373.59` / — | `41.1 / 35.1 / 29.6 / 45.4` | `4.14 / 4.24 GiB` | `json` 1 item instead of 4 |
| `w5b` | `Q4_K` 15G + `Q2_32` / `Q2_32` | `680` / `1950` | `3` | `373.76` / — | `46.2 / 41.1 / 33.9 / 40.6` | `2.02 / 2.33 GiB` | `prose`/`code` clean; `json` 1 item |
| `w5c` (`32K`) | `Q4_K` 15G + `Q3_K` / `Q2_32` | `680` / `1950` | `3` | `373.87` / **`368.04`** | `41.4 / 45.8 / 28.3 / 40.2` | `0.24 / 0.25 GiB` | Clean, **too tight RAM** |
| **`w6a` (`128K` Champ)** | **`Q4_K` 10G + `Q3_K` / `Q2_32`** | **`680` / `1950`** | **`3`** | **`369.50` / `365.47`** | **`41.2 / 44.8 / 31.3 / 39.7`** | **`1.17 / 1.33 GiB`** | **Clean (`391`, Rust, `DotProd`, 100% recall)** |
| `w6b` (`128K` High-RAM) | all `Q3_K` / `Q2_32` | `680` / `1950` | `3` | `366.64` / `364.43` | `42.4 / 43.5 / 31.5 / 32.6` | **`3.11 / 3.72 GiB`** | Clean (`UUDPVMA` on JSON, 100% recall) |

## 5. Rejected Experiments & Reliability Catch

- **`Split-RaBitQ` on TP=2 sharded head (`w1a`):** Doubled `embed+hc+head` (`2.52 → 5.10–5.32 ms/tok`) because each rank only owns a `131,072`-row `Q4_K` half-head; screening cost exceeds reading the half-head directly. Keep **off** on NemoChonk `TP=2`.
- **`GGML_HEXAGON_MBUF` unset on NemoChonk (`w0`):** Tripped `fastrpc_mmap failed` on `Node 0` (`428` dense products). Keep `GGML_HEXAGON_MBUF=64,64` for NemoChonk.
- **`MTP=4` vs `MTP=3` (`w4c` vs `w4b`):** `MTP=3` beat `MTP=4` across all four prompts (up to `+18.8%` on math) because draft (`4.1–5.5` vs `5.6–7.1 ms`) and verify (`48.7–61.3` vs `53.3–65.9 ms`) stayed tighter.
- **Uniform 2-bit trunk (`Q2_K` / `Q2_32`) for production:** Degraded `code`/`json` formatting relative to `Q4_K`+`Q3_K` because `FITQ2`'s rotated non-uniform codebooks retain higher SNR than uniform 2-bit levels. Retain `Q2_32` as the **default lossless `blk.40` MTP draft layout** and opt-in for trunk experiments.
- **Non-ECC LPDDR5X page-cache bitflip catch:** MISFIT's BLAKE3 resident hash caught a live single-page corruption on `Node 1` at offset `1664–1728 MiB` (`O_DIRECT` matched `Node 0` byte-for-byte; `posix_fadvise(POSIX_FADV_DONTNEED)` immediately restored the clean hash).
