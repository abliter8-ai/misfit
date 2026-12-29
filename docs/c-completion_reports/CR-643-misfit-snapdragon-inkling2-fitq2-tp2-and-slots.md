---
id: CR-643
title: "MISFIT Snapdragon X Inkling 2 Mini FITQ2 3.5 bpw: KLAY caches, multi-slot batching, and 2-box USB4 RDMA TP=2"
date: 2026-12-29
status: complete
slug: misfit-snapdragon-inkling2-fitq2-tp2-and-slots
repos:
  - abliter8-ai/misfit
hosts:
  - "Node 0 (Snapdragon X Purwa X1-26-100, 32 GB LPDDR5X, Ubuntu ARM64 7.3.6-omarchy-usb4 — USB4 RDMA rank 0)"
  - "Node 1 (Snapdragon X Purwa X1-26-100, 32 GB LPDDR5X, Ubuntu ARM64 7.3.6-omarchy-usb4 — USB4 RDMA rank 1)"
commit: a2c6afae27dc9c54bbd52d04556431025532a8f7
---

# CR-643 — MISFIT Snapdragon X Inkling 2 Mini FITQ2 3.5 bpw: KLAY caches, multi-slot batching, and 2-box USB4 RDMA TP=2

> **Note:** Public, PII-scrubbed copy. Private hostnames, internal IPs, local paths, and personal identifiers have been removed or normalized.

> **Verdict:** **COMPLETE (`abliter8-ai/misfit@a2c6afae27dc9c54bbd52d04556431025532a8f7`)** — Shipped `Q5_K`/`Q4_K` KLAY caches with shadow/raw page reclaim, Linux `msm` DRM hangcheck hardening for Adreno X1-45, continuous multi-slot batching (`MISFIT_SLOTS=4`), 2-box native 2-rail USB4 RDMA `TP=2` with dual Hexagon v73 NPUs (`724` hot experts total), and two RDMA `send_cmd` safety fixes. Every build, 0-spill audit (82 ARM64 FITQ2 symbols), debug unit test suite, and parity gate passed. Temporary test units were stopped cleanly with `SIGTERM` and `/dev/fastrpc*` was clear on both nodes.

## 1. Maturity Status

| Surface | Status | Boundary |
| --- | --- | --- |
| Single-box (`Q5_K`/`Q4_K` KLAY + Hexagon v73 NPU + DFlash2 + Adreno full-attn + `SLOTS=4`) | **Qualified (speed, parity, stability)** | Verified across `1K–27K` prefill, DFlash2 decode (`28.94 tok/s` @ 1K, `23.58 tok/s` @ 4K), and `c=1/2/4` batching (`508/508` exact `c=2` parity). Frozen `4×10` quality suite not yet run. |
| 2-box USB4 RDMA `TP=2` (`2× NPU`, `Q4`/`Q8` wire, DFlash2 `K=7`, `SLOTS=4`) | **Qualified (speed, logit/slot parity, 0 swap)** | Verified across `1K–27K` (`173.0–183.6 / 168.3–175.3 / 157.2–158.8 tok/s` prefill; `25.96–27.35 tok/s` DFlash2 decode @ 16K; `508/508` exact `c=2` parity with `2× NPU`; `VmSwap=0` across 4 × `32K` slots). Frozen `4×10` quality suite not yet run. |
| Deployment cutover | **Pending maintainer selection** | Temporary test units stopped cleanly with `SIGTERM`, `/dev/fastrpc*` clear. |

## 2. Delivered (`abliter8-ai/misfit`, commit `a2c6afa`)

Commit [`a2c6afa`](https://github.com/abliter8-ai/misfit/commit/a2c6afae27dc9c54bbd52d04556431025532a8f7) (11 files, `+2952 / -334`) on `abliter8-ai/misfit` `main`:

- **`model/src/models/inkling/inkling.rs`:** `Q5_K`/`Q4_K` KLAY dense and routed-expert caches (`MISFIT_INK_DENSE_CACHE`, `MISFIT_INK_EXP_CACHE`) with large-page arena allocation (`MISFIT_KLAY_LARGE=1`) and shadow/raw mmap page reclaim (`407.9 MiB` dense shadow + `13,572.1 MiB` expert shadow + `8,644.0 MiB` raw mmap pages reclaimed on single-box `3B_q4k`); full-attention-only Adreno gating preserving the compact SWA ring (`-6.0 GiB` RSS vs `3A3_adreno_slice`, `18.90 GiB` vs `25.06 GiB`); batched multi-slot decode path; 2-box `TP=2` sharding with `2× NPU` support.
- **`model/src/models/inkling/serve.rs`:** Continuous multi-slot batching (`InkBatchHub`, `SlotEngine`), `TP=2` server integration, DFlash2 `verify_argmax_with_snaps`, and `TpComm::prof_summary_and_reset()`.
- **`model/src/models/nemochonk/nemochonk.rs`:** Extracted shared `unpack_fitq2_to_ggml_padded` and `release_shadow_pages` helpers.
- **`model/src/runtime/weights.rs`:** Added `stop_warm` and `pub(crate) fn mapped`.
- **`model/src/tiers/gpu.rs`:** Set Linux `SLICE_S = 0.12` for `msm` DRM hangcheck safety (0 new hangchecks across `3B_q4k_tri_s08`, `3B_q4k_tri_s10`, and `3D_tp2_tri_s10`).
- **`model/src/tiers/npu.rs`:** Added `load_with_dense` and `exp_filter` for `TP=2` NPU hot-expert sharding (`362` hot experts + `120` dense products = `1,713 MiB` per box; `724` hot experts total across `2×` Hexagon v73 NPUs).
- **`model/src/runtime/rdma_shim.c` & `model/src/runtime/tp.rs`:**
  - Added `torc_rdma_drain_tx(ctx, all_rails)` called before (`all_rails=1`) and after (`all_rails=0`) `send_cmd` when `mode != TpMode::Pipe`, fixing TX-buffer DMA aliasing where back-to-back `send_cmd` → `all_reduce_sum` could overwrite `tx_buf[slot]` before HCA DMA completion.
  - Added `n > max_n` header bounds check in `recv_cmd`.
  - Added `cmd_needs_ack()` synchronous 4-byte `exchange_u32` ACK on state-control ops (`OP_RESET`, `OP_MARK_SAVE`, `OP_MARK_LOAD`, `OP_SLOT_SWAP`, `OP_VERIFY_*`, `OP_DISK_MARK_*`), fixing the 2-slot RX-buffer wrap race caught under `3D_tune_B` (`seq=1962 slot=0`), while keeping `OP_FWD`, `OP_BATCH_FWD`, and `OP_SHUTDOWN` zero-overhead.
  - Expanded `tcp_loopback_all_reduce_and_cmd` unit test to cover back-to-back control ops.
- **`model/src/bin/torc-run.rs`, `model/src/bin/torc-server.rs`, `SWITCHES.md`:** Added `serve-tp` for Inkling, permanent `threads=` CLI option, multi-slot and `TP=2` server wiring, and switch documentation. Temporary `TORC_INK_PROBE` and `ink-logits=` diagnostics were removed before final builds.

## 3. Model & Hardware Tested

- **Model:** `<model-dir>/inkling2-fitq2-3p5.torc` (`ToRc layout 3`, `inkling2_loop`, **9.93 GiB**, `model_id`: `1fe21b9e88cf52d9fade3e3d3e95963f...`), 24 unique layers / 48 passes (`L06..L17` looped `3×`), `n_head=24`, `n_head_kv=8`, `head_dim=128`, `sliding_window=1024` (40 SWA + 8 full-attn passes), `d_model=2304`, `128` experts (`8` used), `d_ff=1152`, `vocab=201024` (`200058` unpadded).
  - Quant map: 120 dense attention projections (`FITQ2`), 3,072 routed experts (`FITQ2`, 9.06 GB), `token_embd`/`output` (`Q8_0`, 492 MB each), `attn_rel`/`attn_sink_proj`/`attn_*_conv_proj` (`Q8_0`), router/`loop_*` (`F32`).
- **DFlash2 drafters (`misfit check` OK on all 4 files; `block_size=8`, max `K=7`):**
  - `inkling2-mini-dflash2-incoai-q8.torc` (`0.50 GiB`, 5L `Q8_0`, win 2048, taps `[5, 23, 41, 48]`) — **winner**.
  - `inkling2-mini-dflash2-incoai.torc` (`0.28 GiB`, 5L `Q4_K_M`, win 2048, taps `[5, 23, 41, 48]`) — trailed `q8` (`18.60` @ 1K, `14.35` @ 4K).
  - `inkling2-mini-dflash2-redhatai.torc` (`0.22 GiB`, 3L `Q4_K_M`, win 1024, taps `[0, 41, 42, 47, 48]`) — **rejected** (`7.7–8.3%` acceptance, `6.47–6.52 tok/s`).
- **Hardware & interconnect:** Node 0 (rank 0) and Node 1 (rank 1), Qualcomm Snapdragon X Purwa (`X1-26-100`, 8 Oryon cores @ `performance` governor, 32 GB LPDDR5X each, Ubuntu ARM64 `7.3.6-omarchy-usb4`), connected over **2-rail native USB4 RDMA** (`usb4_rdma0`, `usb4_rdma1`, `350 MHz` USB4 clocks, zero Wi-Fi on inference path). Both hosts hold local copies of the model and all three drafters.

## 4. Build, Spill Audit & Verification Evidence

### 4.1 Build, Unit Tests & Zero-Spill Gate (Node 0, `rustc 1.101.0`)

- `cargo check --workspace`: **PASS** (0 warnings).
- Release builds (`RUSTFLAGS="-C target-cpu=oryon-1"`, ThinLTO, 0 warnings): built all 4 binaries (`target/release/{misfit-server,misfit-run}`, `target-gpu/release/{misfit-server,misfit-run}`) and synced both `misfit-run` binaries to Node 1.
- ARM64 spill audit (`python3 scripts/check-fitq2-spills.py`): **82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills — PASS** on both CPU+NPU and GPU `misfit-server` binaries.
- Debug unit tests on Node 0 (all PASS, 0 warnings):
  - `runtime::tp::tests`: **5/5**
  - `lm_head_2s_exact_matches_full_argmax`: **1/1**
  - `tests/switches.rs`: **1/1**
  - `models::inkling::inkling::tests`: **5/5** (including `tp_collectives_and_vocab_mask_parity`)

### 4.2 Correctness & Parity Gates

| Gate | Setup | Result |
| --- | --- | --- |
| CPU-only DFlash2 (`3A4`) | `MISFIT_NPU=0 MISFIT_ATTN_FAST=0`, `d=1024`, `max_tokens=128`, `K=7/4`, `CONF=0.0/0.25` | **488/488 exact** across all three drafted runs (`23.01 / 23.16 / 23.87 tok/s` vs `15.31` plain). Confirmed Phase 2 `E1b/c` diffs were benign NPU + `M=5/8` float tie-breaks, not a `serve.rs` bug. |
| Single-box `SLOTS=4` parity (`3C_parity`) | `df-fixed-d1024`, `max_tokens=128`, `temperature=0`, `c=2` vs `c=1` | **`match_c2=[True, True]`**, **508/508 exact** (`c1`: `159.13 / 22.03`; `c2`: `191.0–191.3 / 22.57`). |
| `sb vs tp` logit parity (`ink-logits=`) | `ctx=4096`, `threads=7`, `NPU=0`, `WIRE=f32`, step 1 `n=8` → step 2 `n=1`, `nv=200058` | Raw: `cos=0.99999 / 0.99992`, `top1=True`, `top5=5/5`, `max_abs=0.263 / 0.623`. `Q5_K/Q4_K`: `cos=0.99997 / 0.99984`, `top1=True`, `top5=5/5`, `max_abs=0.491 / 0.948` (tighter than `sb_raw vs sb_ink_q4k`: `0.99985 / 0.99968`, `top5=5/5 & 4/5`). Per-pass `TORC_INK_PROBE=1` showed pass 0 `xin/q/k/v/att/out_ar/out_cv` and router top-8 exact to 5 decimals (`moe_ar` `5e-5` FP32 summation order only), with zero anomalies at `s=5` (full-attn) or `s=24` (loop pass). RDMA vs TCP, `DUAL=0`, and `threads=7 vs 1` all gave `0.000000` diff. |
| `TP=2` plain vs DFlash2 (`3D_parity_f32_*`) | `WIRE=f32`, `NPU=0` | **637/637 exact** character match. |
| `TP=2` `SLOTS=4` parity (`3D_s4_parity`) | `2× NPU` on, `Q4` wire, `d=1024`, `max_tokens=128`, `c=2` vs `c=1` | **`match_c2=[True, True]`**, **508/508 exact** (`c1`: `179.22 / 13.45`; `c2`: `189.23, 184.25 / 13.53, 13.56`). |

### 4.3 Measured End-to-End Single-Stream Progression (`ctx=32768`)

Winning `TP=2` base env: `TP_THREADS=8`, `MISFIT_DECODE_THREADS=7`, `MISFIT_PIN=1`, `MISFIT_SPIN_US=100`, `MISFIT_RDMA_RAILS=2`, `MISFIT_RDMA_CHUNK=262144`, `MISFIT_TP_WIRE=bf16`, `MISFIT_INK_DENSE_CACHE=q5_k`, `MISFIT_INK_EXP_CACHE=q4_k`, `MISFIT_KLAY_LARGE=1`, `MISFIT_ATTN_FAST=1`, `MISFIT_ATTN_TILE=1`, `MISFIT_SMMLA_MIN=16`, `MISFIT_KMM_MIN=4`, `MISFIT_NPU=1`, `MISFIT_NPU_FITQ2_DENSE_TY=q4_0`, `MISFIT_NPU_MAX_MB=1800`, `MISFIT_NPU_BUF_MB=128`, `MISFIT_NPU_HOT=64`, `MISFIT_NPU_HOT_MB=1550`, `MISFIT_NPU_HOT_MIN=16`, `GGML_HEXAGON_POWER_MODE=burst` (`GGML_HEXAGON_MBUF` unset). Both hosts confirmed `"npu": "on"`, `362` hot experts + `120` dense products (`1,713 MiB`) per box (`724` hot experts total).

| Config | 1K pre (tok/s) | 4K pre (tok/s) | 16K pre (tok/s) | 27K pre (tok/s) | Decode (1K / 4K / 16K / 27K) | Peak RSS / `VmSwap` (per box) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Phase 2 `A_cpu_b512` (1-box raw FITQ2 CPU) | 108.8 | 99.7 | 87.6 | 78.2 | 14.8 / 14.6 / 12.7 / 11.5 | 21.1 GiB / 0 |
| Phase 2 `B2c` (1-box raw + NPU `q4_0`, 343 exp) | 137.3 | 124.9 | 107.4 | 94.1 | 15.1 / 14.4 / 12.9 / 12.1 | 23.1 GiB / 0 |
| Phase 3A.1 `3A1_attn_fast` (+`ATTN_FAST TILE SMMLA_MIN=16`) | 148.27 | 136.85 | 121.34 | 111.61 | 15.42 / 12.24 / 13.48 / 12.94 | 22.6 GiB / 0 |
| Phase 3A.2 `3A2_hotmb_m16` (+`HOT=64 HOT_MB=1380 HOT_MIN=16`) | — | 146.39 | 127.39 | — | — / 14.64 / 13.45 / — | 22.1 GiB / 0 |
| Phase 3B `3B_q4k_mat` (1-box `Q5_K/Q4_K` KLAY + NPU) | 148.13 | 161.18 | 137.83 | 123.55 | 22.76 / 22.12 / 19.52 / 17.67 | 18.9 GiB / 16 kB* |
| Phase 3B `3B_q4k_tri_s10` (1-box + Adreno full-attn `s=0.10`) | — | 131.39 | 136.51 | 125.72 | — / 22.22 / 19.22 / 17.49 | 18.2 GiB / 52 kB* |
| Phase 3C `3C0_kmm4_df7` (1-box + `KMM_MIN=4` + DFlash2 `K=7`) | 139.31 | 163.02 | — | — | **28.94** / 23.58 / — / — | 18.9 GiB / 0 |
| Phase 3D `3D_tp2_npu_q8` (2-box `TP=2` `Q8` wire, `b=512`) | 134.68 | 144.51 | 140.23 | 133.63 | 13.82 / 13.44 / 12.87 / 12.22 | **12.88 GiB / 0** |
| **Phase 3D `3D_tp2_npu_q4`** (2-box `TP=2` `Q4` wire, `b=512`) | **173.04** | **183.61** | **168.33** | **157.19** | 13.65 / 13.41 / 12.73 / 12.20 | **12.88 GiB / 0** |
| Phase 3D `3D_tp2_npu_q4_b1024` (2-box `TP=2` `Q4`, `b=1024`) | — | 177.43 | **175.25** | **158.82** | — / 13.53 / 12.70 / 10.01 | **12.88 GiB / 0** |
| **Phase 3D `3D_tp2_df_k7`** (2-box `TP=2` `Q4` + DFlash2 `K=7`) | 165.77 | 180.21 | 166.89 | 156.16 | 17.74 / 23.35 / **25.96** / **25.51** | **12.88 GiB / 0** |
| Phase 3D `3D_tp2_df_k4`† (repeat `K=7` sweep) | 161.79 | 175.04 | 166.25 | 155.67 | 14.68 / 22.70 / **27.35** / 23.68 | **12.88 GiB / 0** |
| Phase 3D `3D_tp2_tri_s10` (2-box `TP=2` `Q4` + Adreno `s=0.10`) | — | — | 159.02 | 152.62 | — / — / 12.94 / 12.41 | **12.88 GiB / 0** |

*\*`MISFIT_KLAY_LARGE=1` triggers minor transient THP compaction swap during single-box load (16–79 MB), settling to 0–284 kB post-load; `3B_q4k_df` and `3B_q4k_df_k4` stayed `VmSwap=0` end-to-end.*  
*†`MISFIT_DFLASH_MAX=4` was ignored on Inkling's server path, so both `df_k7` and `df_k4` ran 7 drafts/pass (147–294 drafts over 21–42 passes). Verified acceptance: **38.8%** (1K, 95/245), **61.7%** (4K, 108/175), **70.1%** (16K, 108/154), **74.1%** (27K, 109/147); `draft=23.44–28.32 ms`, `verify=181.98–210.86 ms`, `inject=0.77–1.90 ms`.*

### 4.4 Multi-Slot Continuous Batching (`MISFIT_SLOTS=4`)

- Single-box (`3C`): `slot_ctx=20480`, `VmHWM=23.4 GiB`, `VmSwap=45.3 MB` (`0.14%` of RAM).
- 2-box `TP=2` (`3D_tp2_slots4`): `slot_ctx=32768`, `Q4` wire, `2× NPU`, Node 0 `VmHWM=13.12 GiB`, Node 1 `VmHWM=12.83 GiB`, **`VmSwap=0 kB` on both boxes**.

| Run | `c` | Depth / `max_tok` | `wall_all` | `agg_over_wall` | `last_ttft` | `tail_s` | Est. tail agg decode |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `3C_sat_c1` (1-box `SLOTS=4`) | 1 | `618 / 256` | 14.57 s | 17.58 tok/s | 3.16 s | 11.40 s | 22.4 tok/s |
| `3C_sat_c2` (1-box `SLOTS=4`) | 2 | `618 / 256` | 25.17 s | 20.34 tok/s | 6.37 s | 18.80 s | 27.2 tok/s |
| `3C_sat_c4` (1-box `SLOTS=4`) | 4 | `618 / 256` | 37.96 s | **26.98 tok/s** | 13.17 s | 24.79 s | **41.3 tok/s** |
| `3D_s4_d512_c1` (2-box `TP=2`) | 1 | `512 / 256` | 22.20 s | 11.53 tok/s | 3.43 s | 18.78 s | 13.63 tok/s |
| `3D_s4_d512_c2` (2-box `TP=2`) | 2 | `512 / 256` | 34.24 s | 14.95 tok/s | 7.14 s | 27.10 s | 18.89 tok/s |
| `3D_s4_d512_c4` (2-box `TP=2`) | 4 | `512 / 256` | 45.58 s | 22.47 tok/s | 13.80 s | 31.78 s | 32.22 tok/s |
| Phase 2 `F1_plain_c2` (1-box serial) | 2 | `4K / 128` | 81.15 s | 3.16 tok/s | — | — | ~14.6 tok/s |
| `3C_c2_4k` (1-box `SLOTS=4`) | 2 | `4K / 128` | 65.05 s | 3.94 tok/s | 54.89 s | 10.16 s | 25.2 tok/s |
| **`3D_s4_d4k_c2`** (2-box `TP=2`) | 2 | `4K / 128` | **64.45 s** | **3.97 tok/s** | **50.62 s** | 13.83 s | 18.52 tok/s |
| Phase 2 `F2_plain_c4` (1-box serial) | 4 | `4K / 128` | 162.20 s | 3.16 tok/s | — | — | ~14.6 tok/s |
| `3C_c4_4k` (1-box `SLOTS=4`) | 4 | `4K / 128` | 119.68 s | 4.28 tok/s | 105.77 s | 13.91 s | 36.8 tok/s |
| **`3D_s4_d4k_c4`** (2-box `TP=2`) | 4 | `4K / 128` | **116.09 s** | **4.41 tok/s (+39.6% vs P2)** | **99.45 s** | 16.65 s | 30.76 tok/s |
| `3C_c2_16k` (1-box `SLOTS=4`) | 2 | `16K / 128` | 253.17 s | 1.01 tok/s | 241.68 s | 11.49 s | 22.3 tok/s |
| **`3D_s4_d16k_c2`** (2-box `TP=2`) | 2 | `16K / 128` | **227.64 s** | **1.12 tok/s (-10.1% wall)** | **213.94 s** | 13.71 s | 18.67 tok/s |
| `3C_c4_16k` (1-box `SLOTS=4`) | 4 | `16K / 128` | 497.77 s | 1.03 tok/s | 482.91 s | 14.86 s | 34.5 tok/s |
| **`3D_s4_d16k_c4`** (2-box `TP=2`) | 4 | `16K / 128` | **443.21 s** | **1.16 tok/s (-11.0% wall)** | **425.37 s** | 17.84 s | 28.70 tok/s |

### 4.5 USB4 RDMA Characterization & Tuning (`d=1024`, `n=937`, `NPU=0`, `Q5_K/Q4_K`)

- Raw `ib_write_bw -b 256K`: single-rail **`6.60–6.83 Gb/s`** (`~415 MB/s` each way); dual-rail simultaneous **`3.99 + 3.93 = 7.92 Gb/s`** (`~495 MB/s` each way); `ib_send_bw -b -t 3`: `6.04 Gb/s`.
- Raw `ib_write_lat` (single-rail): `4608 B = 244 µs`, `256 KiB = 1.11 ms`, `512 KiB = 2.01 ms`.
- `thunderbolt_ibverbs` disables zero-copy raw streaming for retryable RC (`!ctx->retryable`), leaving blocking `all_reduce_sum` framed-copy limited (`~88–90 MB/s` effective). At 16K `Q8` (`3D_tp2_npu_q8_prof16k`, `13,441` tok, `93.53 s`), `tp` accounted for **`34.78 s` (`37.2%` of wall)** across `2,593` syncs / `3,189.61 MiB`.
- Tuning comparison: `3D_rdma_q4` (**`158.87` pre / `13.87` dec**, `111.18 MB` wire, `1543.8 ms` wait) beat `3D_rdma_t8d7` (`Q8`, `143.66 / 13.84`, `2511.8 ms`), `3D_tune_A` (`T=7 Q8`, `135.18 / 13.96`), `3D_rdma_1rail` (`128.39 / 13.19`), `3D_rdma_chunk2m` (`130.44 / 13.90`, shifted `~1.2 s` of synchronous `ibv_post_send` from `wait` to `post`), and TCP control `3D_rdma_tcp` (`14.10 / 1.49`, `61,867.5 ms` wait — **`~10×` slower** than USB4 RDMA).
- Transport & GPU health: **0 new `data_tx_credit_stalls`**, **0 RX overflows**, and **0 new `msm` DRM hangchecks** across all Phase 3B–3D runs.

## 5. Known Caveats, Abandoned Approaches & Open Follow-Ups

- **`MISFIT_DFLASH_MAX=4` ignored:** Inkling's server path ignored `MISFIT_DFLASH_MAX=4`, running 7 drafts/pass on both `3D_tp2_df_k7` and `3D_tp2_df_k4`.
- **Pre-existing macOS toolchain gate:** macOS test host default `rustc 1.97.1` hits `stdarch_neon_dotprod` in untouched `model/src/models/nemochonk/nemochonk.rs:544`. Full workspace check, debug tests, and all 4 release binaries passed with 0 warnings on Node 0 (`rustc 1.101.0`).
- **`PP=2` TCP not tested:** Node 0's wired NIC (`enP5p1s0`) was `DOWN` (Wi-Fi is excluded from `TP`/`PP` traffic).
- **Quality & deployment cutover:** Frozen `16K` `4×10` quality suite has not yet been run on Inkling 2 Mini. Both temporary test units were stopped cleanly with `SIGTERM`.
- **Abandoned approaches (do not repeat):** `MISFIT_RDMA_CHUNK=2097152`, `MISFIT_RDMA_RAILS=1`, Adreno on SWA layers or under `TP=2`, `redhatai` 3L drafter (`7.7%` acc), `Q6_K/Q5_K` KLAY (`3B_q5k`, slower and `+2.0–2.2 GiB`), `MISFIT_DECODE_THREADS=7` on single-box (`-11–12%` plain decode).
- **Highest-value future levers:**
  1. Overlap `all_reduce_start`/`finish` in `inkling.rs` (or add a zero-copy/pipelined `thunderbolt_ibverbs` mode) to reclaim the `37.2%` prefill RDMA wait (`34.8 s` @ 16K `Q8`).
  2. Wire `MISFIT_DFLASH_MAX` clamping into Inkling's server path so `K=4` can be tuned under `TP=2`.
  3. Cable Node 0's wired 1GbE NIC to benchmark `PP=2` with 1 carry sync per block.
