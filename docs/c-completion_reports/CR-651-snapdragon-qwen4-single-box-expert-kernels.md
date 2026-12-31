---
id: CR-651
title: "MISFIT Snapdragon X Single-Box: Qwen4-35B-A3B Hybrid IQ2/IQ3 Nibble Kernels, DeltaNet Band Fusion, Zero-Alloc N-gram, and Q8 Sparse Score Hoisting"
date: 2026-12-31
status: complete
slug: snapdragon-qwen4-single-box-expert-kernels
repos:
  - abliter8-ai/misfit
---

# CR-651 · MISFIT Snapdragon X Single-Box: `Qwen4-35B-A3B` Expert Kernels (`IP-651`)

- **Status:** Complete (`WS1` hybrid `IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` nibble `lay4` kernels, `WS2` DeltaNet 4-row L1D band fusion, `WS3` zero-alloc `Ngram::apply` + `q8_scores::<1>` register hoisting, `WS4` `1K–32K` benchmark, live `Split-RaBitQ R=64` audit, and `1K–32K` needle recall)
- **Date:** 2026-12-31
- **Platform:** `1 ×` 32 GB Snapdragon X `X1-26-100` Linux ARM64 (8× Oryon @ 2.96 GHz, Hexagon v73 NPU, Adreno X1-45 iGPU idle)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` layout-3 `.torc` (`52.62 GiB` incl. `40 GB` BF16 n-gram table streamed from NVMe + `blk.40` built-in MTP, `931` tensors, model ID `c63d53be69f1d12fdcd696702478af452e97bbc9da9bd792b595c9e94cf8a752`)
- **Verification Gate:** Oryon ThinLTO release builds (`RUSTFLAGS="-C target-cpu=oryon-1"`) audited at **82/82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills**; `torc-kernels` `lay_matches` **8/8 PASS** (bit-exact vs `iqg_matmul`, `*_matmul_scalar`, and `gemm_iqg` for `nv=1..64`); `torc-model` `switches` **1/1**, `rec_band_fusion_bit_exact` **1/1**, `fattn::tests::q8_*` **3/3**, `rabitq_head` **2/2 PASS**; live `Split-RaBitQ R=64` audit **`579 / 579` (`0` misses, `max_diff=0.00000`, `topk0=100.0%`; `2,071 / 2,071` cumulative with `CR-652`)**; **`5 / 5` needle recall (`1K–32K`)**; `GET /health` `"npu": "on"`; clean `SIGTERM` FastRPC release (`signal-wait threads joined 1, not joined 0`, empty `/dev/fastrpc*`).
- **Attributions:** Subspace-Deflated Split-RaBitQ and the MTP smart vocab-filter draft-head concept originated with **Cheblan (`fastasfuck` / FAF)** and were implemented independently in MISFIT with zero AGPL code reused.

---

## 1. Executive Summary

Forensic directory parsing of the mixed-quant `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` expert pack (`40` main layers × `{gate, up, down}` = `120` matrices) revealed that:
- `IQ3_S`: `66 / 120` (`55.0%`), `IQ2_S`: `22 / 120` (`18.3%`), `IQ2_XXS`: `11 / 120` (`9.2%`), `IQ3_XXS`: `10 / 120` (`8.3%`), `IQ2_XS`: `9 / 120` (`7.5%`), `IQ1_M`: `2 / 120` (`1.7%`).
- Every entry in `IQ2XXS_GRID`, `IQ2XS_GRID`, and `IQ2S_GRID` uses the exact same **3 non-zero magnitudes `{8, 25, 43}`** (6 signed levels + 0).

Release microbenchmarking (`bench_iq_grid` on Oryon) then exposed a sharp **`nv` crossover** between direct nibble decode and `Kept`/`Quad`:
- For **`nv = 1..8`** (decode & speculative verify), direct nibble decode (`gemm_iq_lay_direct`, no `Quad` buffer) beats `gemm_iqg` by **`+15%` to `+305%`**.
- For **`nv > 8`** (prefill), `gemm_rows` `Kept`/`Quad` beats direct nibble decode by **`+3%` to `+17%`** because it decodes `tbl` once across all `np` passes.

Implementing **hybrid `nv` dispatch** (`nv <= 8` direct, `nv > 8` `Kept`/`Quad`), **`IQ2_XXS` (`134 B`) + `IQ2_XS`/`IQ2_S` (`138 B`) nibble layouts** (lifting coverage to **`118 / 120 = 98.3%`**, only `L1` `gate+up` `IQ1_M` remaining), **4-row (`2 KiB` L1D-resident) DeltaNet band fusion**, **zero-alloc `Ngram::apply`**, and **`q8_scores::<1>` query-register hoisting** produced:

- **Single-core kernel throughput (`bench_iq_grid`, `512 × 2048`):** all three single-scale nibble types (`IQ3_S`, `IQ3_XXS`, `IQ2_XXS`) hit **`155.9–156.1 GMAC/s` at `nv=64`** (`82.8%` of Oryon's `188.4 GMAC/s/core` peak, matching/beating `IQ4_XS` `155.0 GMAC/s`), and **`34.1–34.4 GMAC/s` at `nv=1`** (**`2.1–4.05×`** over raw grid kernels). `IQ2_XS`/`IQ2_S` jumped **`11.7–12.2 → 26.1 GMAC/s` (`nv=1`, `2.15–2.23×`)**, **`25.5–33.0 → 53.5–53.7` (`nv=2`)**, **`45.5–58.5 → 82.0–82.1` (`nv=4`)**, and **`124.9–129.2 → 136.3–136.4` (`nv=64`)**.
- **End-to-end single-box `1K–32K` (`PROF=0`, `MISFIT_KLAY_IQ2=1, MISFIT_KLAY_IQ2H=0`):**
  - `fill_1000`: `255.9 t/s` pp / **`40.40 t/s` tg** (`58.7 ms/pass`, **`+17.8%`** vs pre-`WS2/WS3` `34.31 t/s`)
  - `fill_4000`: **`333.0 t/s` pp** / **`36.63 t/s` tg** (`56.4 ms/pass`, **`+4.4%`** vs `35.10 t/s`)
  - `fill_8000`: **`332.6 t/s` pp** / **`35.95 t/s` tg** (`55.6 ms/pass`)
  - `fill_16000`: **`338.6 t/s` pp** / **`37.92 t/s` tg** (`64.9 ms/pass`, **`+5.0%`** vs `36.10 t/s`; `38.30 t/s` with `KLAY_IQ2=0`)
  - `fill_32000`: **`308.5 t/s` pp** / **`34.48 t/s` tg** (`62.9 ms/pass`, `9.30 GiB` `MemAvailable`, `340 MB` `VmSwap`)
- **`32 GB` memory trade-off (`TORC_KLAY_IQ2H=1`):** laying out `39/40` main layers (`+6.03 GiB` heap alongside mmap) dropped short-prompt single-token planner latency from `31.2–34.9 ms` to **`28.6–29.7 ms`** (`-12%`), but triggered `1.15 GB` swap at `32K` (`4.70 GiB` `MemAvailable`). Therefore **`TORC_KLAY_IQ2H` stays opt-in** for `64 GB+` hosts (or future on-disk `.torc` `lay4` replacement without duplicate mmap copies), while **`TORC_KLAY_IQ2=1` is recommended on 32 GB**.

---

## 2. Changes Shipped (`9` files, `+877 / -90` lines)

| File | Summary |
|---|---|
| `kernels/src/quant/lay.rs` | Added `IQ2XXS_LAY_LEVELS`, `iq2xxs_lay4` (`134 B`), `IQ2H_LAY_BLOCK` (`138 B`), `iq2xs_lay4`, `iq2s_lay4` (all exact). |
| `kernels/src/platform/cpu/neon.rs` | Added `iq2xxs_lay_matmul`, `iq2xs_lay_matmul`, `iq2s_lay_matmul`, `iq2h_lay_matmul`, `gemm_iq_lay_direct`, `gemm_iq2xxs_lay`, `gemm_iq2xs_lay`, `gemm_iq2s_lay`, `IQ2*_LAID` (`Kept`/`Quad`), hybrid `nv <= 8` / `nv > 8` dispatch, and reduced `iq3s_lay_dotv` live `w0/w1` burst from `16` to `2` Q-regs. |
| `kernels/tests/parity.rs` | Added bit-exact tests `iq2xxs_lay_matches_iqg`, `iq2xs_lay_matches_iqg`, `iq2s_lay_matches_iqg`, and added types `16, 17, 22` to `bench_iq_grid`. |
| `model/src/runtime/repack.rs` | Registered `16` (`TORC_KLAY_IQ2`) and `17`/`22` (`TORC_KLAY_IQ2H`), both opt-in and off by default. |
| `model/src/layers/moe.rs` | Dispatched `ty` `16, 17, 22` in single-vector `klay_matmul`, `dot_multi_rows`, and multi-vector `klay_matmul`. |
| `model/src/layers/rec.rs` | Added 4-row (`2 KiB` L1D-resident) token-fused band loop for `f32` DeltaNet `n >= 2` verify passes plus `rec_band_fusion_bit_exact`. |
| `model/src/models/qwen/hc.rs` | Replaced per-token `Vec` allocations in `Ngram::apply` with `thread_local!` `kn`/`qn` buffers and stack `[Option<&[f32]>; 8]` taps. |
| `model/src/layers/fattn.rs` | Added bit-exact `NS == 1 && nb == 8` fast path in `q8_scores` hoisting all `16` query `i8` regs and `2` scale regs out of the key loop (`vfmaq_f32(0.0, ...)`). |
| `SWITCHES.md` | Documented `TORC_KLAY_IQ2` and `TORC_KLAY_IQ2H`. |

---

## 3. Single-Core Microbenchmark (`bench_iq_grid`, `512 × 2048`, GMAC/s)

| Quant | Model Share | `nv=1` (before → after) | `nv=2` | `nv=4` | `nv=8` | `nv=16` | `nv=64` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `IQ3_S` (`21`) | `55.0%` | `8.49 →` **`34.36`** (`4.05×`) | `19.30 →` **`64.85`** (`3.36×`) | `35.76 →` **`99.82`** (`2.79×`) | `61.26 →` **`122.25`** (`2.00×`) | `86.76 →` **`146.61`** (`1.69×`) | `131.56 →` **`156.09`** (`1.19×`) |
| `IQ2_S` (`22`) | `18.3%` | `11.71 →` **`26.13`** (`2.23×`) | `25.45 →` **`53.53`** (`2.10×`) | `45.47 →` **`82.04`** (`1.80×`) | `70.47 →` **`107.28`** (`1.52×`) | `93.74 →` **`122.74`** (`1.31×`) | `124.87 →` **`136.36`** (`1.09×`) |
| `IQ2_XXS` (`16`) | `9.2%` | `16.23 →` **`34.13`** (`2.10×`) | `39.49 →` **`60.84`** (`1.54×`) | `67.42 →` **`95.74`** (`1.42×`) | `105.32 →` **`121.02`** (`1.15×`) | `124.99 →` **`146.64`** (`1.17×`) | `148.65 →` **`155.88`** (`1.05×`) |
| `IQ3_XXS` (`18`) | `8.3%` | `11.63 →` **`34.26`** (`2.95×`) | `27.15 →` **`63.50`** (`2.34×`) | `47.36 →` **`98.92`** (`2.09×`) | `81.76 →` **`123.36`** (`1.51×`) | `105.18 →` **`146.59`** (`1.39×`) | `140.37 →` **`155.95`** (`1.11×`) |
| `IQ2_XS` (`17`) | `7.5%` | `12.17 →` **`26.12`** (`2.15×`) | `32.95 →` **`53.66`** (`1.63×`) | `58.52 →` **`82.13`** (`1.40×`) | `85.35 →` **`107.26`** (`1.26×`) | `102.82 →` **`122.80`** (`1.19×`) | `129.20 →` **`136.28`** (`1.05×`) |
| `IQ4_XS` (`23`) *(ref)* | — | `26.60` | `60.99` | `98.41` | `137.37` | `143.13` | `155.03` |

*(4K `misfit-run` 7-table prefill profile pre-`IQ2H`: `moe` `2.084 ms/tok` [`gate/up 1.488`, `down 0.551` = `1,218 GMAC/s`], `npu pipe`: `att front 0.628`, `wait 0.517`, `start 0.473`, `other experts 2.057`; `deltanet gdn+norm 0.466`; `mixers`: `ngram 0.362`, `inject 0.136`; `attention`: `indexer 0.213`, `q/k/v 0.155`.)*

---

## 4. End-to-End Single-Box Results (`B=2048, LONG=4096,8192, SHARE=0, ATT_SPAN=24576, FAST=1, MTP_TAIL=2048, MTP_DRAFT_V=65536, Split-RaBitQ R=64`)

| Run | `PROF` | `KLAY_IQ2` / `IQ2H` | `1K` pp / tg (`ms/pass`) | `4K` pp / tg (`ms/pass`) | `8K` pp / tg (`ms/pass`) | `16K` pp / tg (`ms/pass`) | `32K` pp / tg (`ms/pass`) | `32K` Avail / Swap |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `ws1_iq2_off` | `0` | `0 / 0` | `268.0 / 34.31` | `335.2 / 35.10` | `335.6 / 37.96` | `338.4 / 36.10` | `310.9 / 35.09` | `10.64 GiB` / — |
| `ws1_iq2h_on` | `1` | `1 / 1` | `251.1 / 30.97` | `334.7 / 31.99` | `334.4 / 33.37` | `339.2 / 35.51` | `298.8 / 24.26` | `4.70 GiB` / `1,154 MB` |
| `ws3_iq2_off` | `0` | `0 / 0` | `261.8 / 38.34` (`59.6`) | `330.8 / 36.69` (`62.3`) | `332.8 / 35.35` (`56.6`) | `334.7 / 38.30` (`65.5`) | `301.1 / 30.56` (`65.4`) | `10.54 GiB` / `724 MB` |
| **`ws3_iq2_on`** | `0` | **`1 / 0`** | `255.9 /` **`40.40`** (**`58.7`**) | **`333.0`** `/` **`36.63`** (**`56.4`**) | **`332.6`** `/` **`35.95`** (**`55.6`**) | **`338.6`** `/` **`37.92`** (**`64.9`**) | **`308.5`** `/` **`34.48`** (**`62.9`**) | **`9.30 GiB`** / `340 MB` |

---

## 5. Quality, Live Audit & FastRPC Survival

- **`Split-RaBitQ R=64` live audit (`ws4_ws3_audit_needle`, `AUDIT=1`, `KLAY_IQ2=1`):** **`579 / 579` audited decisions, `0` misses, `max_diff = 0.00000`, `topk0 = 100.0%`, `fb = 0 (0.0%)` after warmup** (cumulative with `CR-652`: **`2,071 / 2,071`, `0` misses**).
- **Needle recall (`1K–32K`, `5 / 5 PASS`):** exact passphrase and record number recovered at `1K` (`0013`), `4K` (`0054`), `8K` (`0108`), `16K` (`0216`), and `32K` (`0432`), with `needle_16000` producing identical `sha12` (`c4c45b162bd4`) as `CR-652`.
- **FastRPC exit:** clean `SIGTERM`, `signal-wait threads joined 1, not joined 0`, zero lingering processes, empty `/dev/fastrpc*`.

---

## 6. Next Highest-ROI Opportunity

Because `klay` currently duplicates laid-out nibble buffers beside the read-only `.torc` file mapping (`+6.03 GiB` for full `IQ2`+`IQ2H`), **on-disk layout-4 `.torc` packing** (storing `iq2*_lay4`/`iq3*_lay4` directly in the expert region without keeping raw grid copies in RAM) would unlock full `98.3%` coverage on 32 GB machines with lower peak RSS than baseline and near-instant load times (skipping the `24–83 s` startup repack).
