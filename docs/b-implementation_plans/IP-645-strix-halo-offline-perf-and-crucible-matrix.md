---
id: IP-645
title: "MISFIT Stage 04A Offline Engineering: Unified FITQ2 Importer, Multi-Slot GPU GDP Batching, Dense M=2..8 Fusion, and Standalone Suffix Drafting"
date: 2026-12-29
status: ready-for-hw-validation
slug: strix-halo-offline-perf-and-crucible-matrix
branch: feat/fitq2-consolidation
repos:
  - abliter8-ai/misfit
---

# IP-645 — Offline Consolidation & Strix Halo `gfx1151` Performance Plan (Hardware Validation Pending)

> **Hardware status:** Prepared 100% offline while Strix Halo hosts are reserved for external verification. All Python importer tests, frozen Qwen 4.5 bpw byte-exact reproduction, and unit test logic are verified locally; ROCm `gfx1151` compilation, ISA zero-spill audit, KL parity, and live throughput measurements are explicitly **PENDING** host release.

## 1. Unified FITQ 2.0 Importer Consolidation (`aea6ad2`)

Merged `perf/halo3-fitq2` (Agent B) and `agent-c/apple-fitq2` (Agent C) onto isolated integration branch `feat/fitq2-consolidation` (without touching `main`), resolving all 4 conflicts (`kernels/build.rs`, `kernels/src/quant/fitq2.rs`, `tools/fitq2_import.py`, `tools/test_fitq2_import.py`):

- Preserved Agent B's two-pass `mmap` streaming writer (`SafetensorsShard`, `ShardPool`, `StreamingTensorPlan`, `write_gguf_streaming`), EXL3-layout (`exl3_fitq`), `FTQG` routed expert groups, DeltaNet `24x3` reorder flag, `off_svh_zero` dead-row masks, and SHA-256-verified BF16 `blk.40` MTP overlay.
- Incorporated Agent C's `manifest_v2` compatibility (`tensors`/`records`, `version` `"2"`/`"2.0"`, `FTQ2_ENVELOPES`, `v_head_group_perm`, `int8row_to_q8_0`, `plus_one`/`neg_exp`/`squeeze_conv1d`, `import_qwen35` alias, unaccounted-record guard, and streaming Pass-2 per-tensor `slab_sha256`/`sha256` provenance).
- Preserved both test suites (`9/9 OK` in `0.196s`) and reproduced Agent C's frozen Qwen3.5-2B 4.5 bpw reference **byte-for-byte** (`1,877,300,064` bytes, exact GGUF SHA-256 `883736d43ebe06033a5d166adc7aeb66cc8a3ecd603791ccd07d1bc82797bccc`, `321/321` per-tensor SHA-256 match).

## 2. `CR-644` Gap Analysis vs Eventual Strix Halo Targets

Targets (subject to unchanged quality): **1,500+ pp**, **48+ plain decode**, **70+ speculative decode**, **140+ agg at `c=4`**.

| Gap in `CR-644` | Measured Root Cause | Offline Fix Landed | Pending Next-Wave Work (Post-Validation) |
| --- | --- | --- | --- |
| `c=4` agg `42.9` tok/s (`1.2×` scaling instead of `3.5–4×`) | `run_gdp_batch_slots` ran 6 separate `mm_group` kernels + `hipStreamSynchronize`, then looped `for b in 0..n` calling single-slot `hip_gdp_scan` (**`128` sequential syncs/step at `c=4`**, `256` at `c=8`), then `attn_output` (`32` more syncs). | **`gdp_scan_batch_slots_kernel`** (`grid=(ng, n_slots)`, `GdpBatchSlotsMeta` by value) + **`misfit_dense_hip_gdp_batch_slots`** + `MISFIT_HIP_GDP_BATCH` (default `1`). Cuts `192 -> 32` syncs/step at `c=4` and removes all intermediate Q/K/V/Gate/Beta/Alpha/rec_out host round-trips. | Batch `run_mqa_batch_slots` across all `n` slots in one launch (currently loops `for b in 0..n` × 8 layers = `32` syncs at `c=4`) and keep inter-layer residual streams resident on device (Apache-2.0 Crucible `batch_forward.h` pattern). |
| `M=2..8` dense projection launch overhead (affects `c=2/4/8` & `MTP=2..4` verify) | `dense_hip.hip` only ran batched multi-job GEMV for `m == 1`; `m = 2..8` fell back to 6 separate launches per GDP layer and 4–5 per MQA layer. | **`q6_k_gemv_batch_m_contig_kernel<2|4|8>`** + **`q8_0_gemv_batch_m_kernel<2|4|8>`** wired into `misfit_dense_hip_mm_group` and `misfit_dense_hip_gdp_batch_slots`. Cuts `~152` kernel launches/step. | Profile `Q6_K` vs dense FITQ2 on CRUCIBLE 3.15; evaluate device-resident residual stream (`hc_read`/`hc_write` on GPU) to remove the remaining `~2.8 ms/tok` host sync overhead toward `48+` plain decode. |
| Standalone suffix drafting blocked when `MISFIT_MTP=0` | `serve.rs` nested `self.suffix_draft` inside `if mtp_on`, preventing zero-cost copy-from-context drafting on Nano 1.90 SNAP and standalone suffix A/B tests. | Decoupled `sfx_on` from `mtp_on` in `serve.rs`, extracted unit-tested `find_suffix_draft`, skipped `verify_begin`/`verify_commit` on misses, skipped `mtp_prefill_kv` when `!mtp_on`. | Run paired `MTP=0..4` × `SUFFIX_DRAFT=0/1` sweeps on CRUCIBLE 1.90 & 3.15 via `tools/bench/crucible_matrix_halo.sh` with 100% greedy `output_sha256` parity toward `70+` spec decode. |
| Prefill `737–769` tok/s vs `1,500+` target | `q6_k_wmma_tile64_kernel` unpacks `Q6_K` to FP16 in LDS (`17,408 B`) + `2× __syncthreads()` per 256-K block; CRUCIBLE 3.15 shifts dense projections from `Q6_K` to native FITQ2 A16 WMMA (`0` weight LDS, `0` barriers). | Dense FITQ2 A16 dispatch + load-time prewarm (`9e88463`) + `crucible_matrix_halo.sh` benchmark driver ready. | Measure CRUCIBLE 3.15 prefill rate; if `Q6_K` prefill remains bottleneck on 1.90 SNAP, evaluate double-buffered LDS / `v_dot` or `K=256` register unpack inspired by Apache-2.0 Crucible kernels. |

## 3. Licence Boundaries

- All code added in `gdp_hip.hip`, `dense_hip.hip`, `hip/mod.rs`, `nemochonk.rs`, `serve.rs`, `tools/fitq2_import.py`, and `tools/bench/crucible_matrix_halo.sh` is original `MIT OR Apache-2.0` MISFIT code.
- Engineering comparisons consulted only compatible `Apache-2.0` repositories (`crucible-strix-halo`, `warpgrid`, `nemochonk-engine-fitq2`, `StrixFoldQ`) and `MIT` repositories (`RDNA-Engine-Lab`, `basalt`). Zero `AGPL` code was imported or translated.

## 4. Hardware Validation Checklist (Pending Strix Halo Release)

1. Build `cpu` + `hip` release binaries on ROCm 7.2.4 (`gfx1151`, `rustc 1.101.0`).
2. Run `cargo test --locked --release -p torc-kernels --features hip --lib fitq2`, `hip_dense_gdp_batch_slots_parity`, and `cargo test --locked --release -p torc-model --features hip --test switches`.
3. Audit `gfx1151` ISA across `fitq2_hip.hip`, `dense_hip.hip`, `gdp_hip.hip`, and `mqa_hip.hip` (**0 scratch spills, Wave32 only**).
4. Run `tools/bench/crucible_matrix_halo.sh` with continuous 1-Hz CPU/RAM/GPU telemetry (`avail_min >= 8 GiB`, `0` swap), paired KL (`b1`/`b128`), `16K 4×10`, and `OOD-8K`.
