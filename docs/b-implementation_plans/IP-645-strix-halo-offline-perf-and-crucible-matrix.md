---
id: IP-645
title: "MISFIT Stage 04A Offline Engineering: Unified FITQ2 Importer, Native FITQ2 Fused GDP, GPU Verify/Rollback, Batched MQA, and Hardened CRUCIBLE Matrix"
date: 2026-12-29
status: ready-for-hw-validation
slug: strix-halo-offline-perf-and-crucible-matrix
branch: feat/fitq2-consolidation
repos:
  - abliter8-ai/misfit
---

# IP-645 — Offline Consolidation & Strix Halo `gfx1151` Performance Plan (Hardware Validation Pending)

> **Hardware status:** Prepared 100% offline while all three Strix Halo hosts are reserved for external verification. All Python importer tests (`10/10 OK`), frozen Qwen 4.5 bpw byte-exact reproduction, and CPU kernel tests are verified locally; ROCm `gfx1151` compilation, ISA zero-spill audit, KL parity, and live throughput measurements are explicitly **PENDING** host release. All new unverified HIP optimisations are strictly **opt-in (`default = 0`)** until hardware-qualified on `gfx1151`.

## 1. Unified FITQ 2.0 Importer Consolidation & Agent C Sync

Merged `perf/halo3-fitq2` (Agent B) and `agent-c/apple-fitq2` (Agent C, through `4cba4ee` bringing Metal parity `04d0a66`, lossless `plain8`/NEON `186f606`, and GPU-resident Qwen3.5 decode graph `4cba4ee`) onto isolated integration branch `feat/fitq2-consolidation` (without touching `main`):

- Preserved Agent B's two-pass `mmap` streaming writer (`SafetensorsShard`, `ShardPool`, `StreamingTensorPlan`, `write_gguf_streaming`), EXL3-layout (`exl3_fitq`), `FTQG` routed expert groups, DeltaNet `24x3` reorder flag, `off_svh_zero` dead-row masks, and SHA-256-verified BF16 `blk.40` MTP overlay.
- Incorporated Agent C's `manifest_v2` compatibility (`tensors`/`records`, `version` `"2"`/`"2.0"`, `FTQ2_ENVELOPES`, `v_head_group_perm`, `int8row_to_q8_0`, `plus_one`/`neg_exp`/`squeeze_conv1d`, `import_qwen35` alias, unaccounted-record guard, and streaming Pass-2 per-tensor `slab_sha256`/`sha256` provenance).
- Hardened `manifest_v2` validation so unsupported `version` values and unknown/missing `format` values are **independently rejected** (plus `tile_order != "input_major"`), with negative tests in `test_manifest_v2_independent_format_and_version_rejection` (`10/10 OK`).
- Reproduced Agent C's frozen Qwen3.5-2B 4.5 bpw reference **byte-for-byte** (`1,877,300,064` bytes, exact GGUF SHA-256 `883736d43ebe06033a5d166adc7aeb66cc8a3ecd603791ccd07d1bc82797bccc`, `321/321` per-tensor SHA-256 match).

## 2. `CR-644` Gap Analysis vs Eventual Strix Halo Targets

Targets (subject to unchanged quality): **1,500+ pp**, **48+ plain decode**, **70+ speculative decode**, **140+ agg at `c=4`**.

| Gap in `CR-644` | Measured Root Cause | Offline Fix Landed (Opt-In `default = 0` Until Qualified) | Next-Wave Work (Post-Validation) |
| --- | --- | --- | --- |
| `c=4` agg `42.9` tok/s (`1.2×` scaling) | `run_gdp_batch_slots` ran `192` syncs/step at `c=4` (`6` dense + `4×32` sequential `hip_gdp_scan` + `32` `attn_output`), and `run_mqa_batch_slots` ran `32` sequential per-slot syncs across 8 MQA layers. | **`MISFIT_HIP_GDP_BATCH=1`**: `gdp_scan_batch_slots_kernel` + `misfit_dense_hip_gdp_batch_slots` (`192 -> 32` syncs/step). **`MISFIT_HIP_MQA_BATCH=1`**: `misfit_mqa_hip_forward_batch_slots` (`32 -> 8` syncs/step, 1 sync/MQA layer). | Measure combined `c=4` scaling on SNAP 1.90, CRUCIBLE 1.90, and CRUCIBLE 3.15; promote passing switches only after paired A/B + KL proof. |
| Native `TY_FITQ2` CRUCIBLE 3.15 bypassing fused GPU GDP | `run_gdp_local_with_overlap` and `run_gdp_batch_slots` required all 7 GDP projections to be `Q8_0 (8)` or `Q6_K (14)`, bypassing fused GPU GDP on native `TY_FITQ2 (40)` CRUCIBLE 3.15 tensors (including DeltaNet `24x3`/`12x3` reordered K/V). | Added `fitq2_deltanet_reorder_kernel`, `misfit_fitq2_hip_launch_matmul_f32_dev`, and unified `DenseGdpProjRaw` in `run_dense_gdp_common` supporting mixed `Q8_0`/`Q6_K`/`TY_FITQ2` in both single-slot and multi-slot fused GDP (`hip_dense_gdp_fitq2_mixed_parity`). | Run CRUCIBLE 3.15 paired KL & throughput verification; confirm `gdp_fitq2 > 0` and `fallbacks=[none]` in `MISFIT_HIP_PROF=1`. |
| Speculative verify bypassing fused GPU GDP | `verify_begin_local` downloaded all 32 GPU GDP states to host and set `verifying = true`, forcing `run_gdp_local_with_overlap` off GPU GDP, and `verify_commit_local` marked states `gpu_stale = true` (forcing re-upload on the next step). | **`MISFIT_HIP_GDP_VERIFY=1`**: `misfit_gdp_hip_copy_state` (`D2D` ~192 KiB snapshot/restore) + `hip_verify_base`/`hip_verify_x` keeps speculative verification and partial `0..kept` rollback 100% on GPU with zero host state round-trips. | Run paired `MTP=2..4` + `SUFFIX_DRAFT=1` A/B with `MISFIT_HIP_GDP_VERIFY=0` vs `=1`, enforcing 100% exact greedy `output_sha256` parity. |
| `M=2..8` dense projection launch overhead | `dense_hip.hip` only batched `m == 1`; `m = 2..8` launched separate kernels per projection. | **`MISFIT_HIP_DENSE_BATCH_M=1`**: independent opt-in switch gating `q6_k_gemv_batch_m_contig_kernel<2|4|8>` and `q8_0_gemv_batch_m_kernel<2|4|8>` in `mm_group` and `gdp_batch_slots`. | Measure isolated `MISFIT_HIP_DENSE_BATCH_M=0` vs `=1` on `M=2,4,8` decode & verify steps. |
| Standalone suffix drafting blocked when `MISFIT_MTP=0` | `serve.rs` nested `self.suffix_draft` inside `if mtp_on`. | Decoupled `sfx_on` from `mtp_on` in `serve.rs` with unit-tested `find_suffix_draft`. | Verify zero-overhead suffix drafting on SNAP 1.90 and CRUCIBLE 1.90/3.15. |
| Remaining host-GPU syncs across 40 layers (device-resident residual stream) | Each layer currently syncs back to host for mHC residual mix (`hc_read` / `hc_write`, 4 streams × `d_model`) and RMSNorm between GDP/MQA and MoE (~`120` syncs/token). | **Design scoped below (§3)** — deferred until `GDP_BATCH`, `MQA_BATCH`, `GDP_VERIFY`, and native `TY_FITQ2` GDP are hardware-qualified on `gfx1151`. | Implement opt-in `MISFIT_HIP_RESIDUAL=1` device-resident 4-stream `d_h[4, m, dm]` + fused `hc_read`/`rms_norm` and `hc_write` kernels (`120 -> 1` sync/token in decode, matching Agent C's `4cba4ee` Qwen3.5 GPU decode graph pattern). |

## 3. Device-Resident Inter-Layer Residual Stream Design (Next Wave)

To close the remaining single-token decode gap toward `48+` plain tok/s and `70+` speculative tok/s without touching CPU fallback paths:

1. **Device state:** Keep the 4-stream mHC hidden state `d_h[4 * m * d_model]` (`64 KiB` at `m=1`, `256 KiB` at `m=4`) resident on the single HIP compute stream across all 40 layers (using the same single-stream ownership model already proven in `dense_hip.hip` and Agent C's `4cba4ee` Qwen3.5 Metal decode graph).
2. **Two tiny fused HIP kernels (0 LDS, Wave32):**
   - `mhc_read_rmsnorm_kernel`: computes `x_in = sum_s h_pre[s] * d_h[s]` followed by `rms_norm(x_in, norm_w, eps)` directly into `d_x`.
   - `mhc_write_mix_kernel`: applies `d_h_next[s] = sum_j h_res[s, j] * d_h[j] + h_post[s] * y_sublayer` in-place via double-buffered `d_h[0..1]`.
3. **Sync reduction:** Collapses `~120` host-GPU syncs/token (3 per layer × 40 layers) down to `1` sync at the LM head (`logits` D2H), saving `~2.5–3.5 ms/token` of host wake-up latency. Kept out of this commit until the current opt-in HIP kernels are hardware-verified on `gfx1151`.

## 4. HIP Instrumentation (`MISFIT_HIP_PROF=1` / `=2`)

`HipProf` in `kernels/src/platform/hip/mod.rs` now reports:
- Kernel dispatch counts: `gemv`, `wmma`, `moe_m1`, `moe_batch`, `q6k`, `q8_0`, `mqa`, `mqa_batch`, `gdp`, `gdp_batch`, `gdp_fitq2`, `gdp_verify`, `gdp_rollback`, `dense_batch_m`.
- Synchronisations & transfers: `syncs`, `h2d_mb`, `d2h_mb`, `hits`/`miss`/`allocs`/`evict`, `cached_mb`, `wall_ms`, `gpu_ms` (`=2`).
- Explicit fallback reasons: `fallbacks=[...]` (`gdp_batch_opt_in_off`, `gdp_batch_unsupported_ty`, `gdp_single_verifying_cpu`, `gdp_verify_opt_in_off`, `mqa_batch_opt_in_off`, `mqa_batch_ineligible`, etc.).

## 5. Licence Boundaries

- All code added in `fitq2_hip.hip`, `gdp_hip.hip`, `dense_hip.hip`, `mqa_hip.hip`, `hip/mod.rs`, `nemochonk.rs`, `serve.rs`, `tools/fitq2_import.py`, and `tools/bench/crucible_matrix_halo.sh` is original `MIT OR Apache-2.0` MISFIT code.
- Engineering comparisons consulted only compatible `Apache-2.0` repositories (`crucible-strix-halo`, `warpgrid`, `nemochonk-engine-fitq2`, `StrixFoldQ`) and `MIT` repositories (`RDNA-Engine-Lab`, `basalt`). Zero `AGPL` code was imported or translated.

## 6. Hardware Validation Checklist (Pending Strix Halo Release)

`tools/bench/crucible_matrix_halo.sh` is hardened to fail loudly on any missing pack/workload/telemetry/KL parity evidence, inactive `gfx1151` backend, missing MTP head, swap activity, headroom `< 8 GiB`, or greedy `output_sha256` mismatch, and executes:
1. Unit + switches + importer + `gfx1151` 0-spill ISA gates (`fitq2`, `hip_dense_gdp_batch_slots_parity`, `hip_dense_gdp_fitq2_mixed_parity`, `hip_mqa_batch_slots_parity`, `switches`, `test_fitq2_import.py`, `llvm-objdump` scratch check).
2. Frozen SNAP 1.90 control (`plain`, `suffix`, `>= 3` interleaved paired `c=4` A/B repeats).
3. CRUCIBLE 1.90 & CRUCIBLE 3.15 (`import` -> KL parity -> `plain`/`suffix`/`MTP=2..4` hash-locked -> `>= 3` interleaved paired A/B repeats for `GDP_VERIFY` and `c=4` batching).
