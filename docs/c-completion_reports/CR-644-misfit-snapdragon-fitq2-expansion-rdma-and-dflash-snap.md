# CR-644 · MISFIT Snapdragon X: Oryon FITQ2 Kernels, Lossless `plain8` Expansion, USB4 RDMA Wire Sweep, Replicas vs `TP=2`, and `DFlash2` Prefix Reuse

- **Status:** Complete (draft recipes; deployment selection deferred to operator)
- **Date:** 2026-12-29
- **Platform:** 2× 32 GiB Snapdragon X1-26-100 (Oryon ARMv8.6 + Hexagon v73 NPU + dual-rail USB4 RDMA), Linux ARM64
- **Branch / Commits:** `perf/snap-inkling` (`9c1a885`, `e83d336`, `eaa6e38`)
- **Models Verified:**
  - `Inkling-2-Mini` FITQ2 3.5 bpw (`inkling2-fitq2-3p5.torc`, 9.93 GiB, model ID prefix `1fe21b9e88cf52d9fade3e3d3e95963f`) + `DFlash2` Q8 drafter (`inkling2-mini-dflash2-incoai-q8.torc`, 5 layers, block 8, window 2048, taps `[5, 23, 41, 48]`)
  - Frozen `Qwen3.5-2B` 4.5 bpw FITQ2 (`c8d5e4aa29a31a731af552dea3b11e5c162119e77a06de4494a2cacacb2b8b1a`), `Q4_0` (`bada7d2b545f5b9613b7b68e873ad2c10eb4d4d0ab6d3a0d41932168e691bbcb`), and `Q8_0` (`c9b809a10bc53d91af540b7a95135b3b042a148a05dc8ab5eac9d0fa82fd7d5c`)
  - `Inkling-2-Mini` IQ3_XS (`inkling2-iq3xs.torc`, non-FITQ2 control for upstream `ToRc v0.1.19` NPU teardown reproduction)

---

## 1. Summary of Changes

1. **Linux FastRPC NPU Retention Fix (`9c1a885`):** Replaced `_exit(0)` on `SIGTERM` in `stop.rs` with bounded `std::process::exit(0)` (3 s watchdog) so `libcdsprpc` `atexit` destructors run cleanly. Verified `0.00 MiB` `dma_buf` retention across 10/10 `misfit-server` + `misfit-run` restarts (down from `+9.21 MiB/cycle`), `CmaFree` delta `+0 kB`, and `libcdsprpc: exit: signal-wait threads joined 1, not joined 0` in `0.09 s`.
2. **Oryon `FEAT_I8MM` `usdot` `M=1` Kernel + Zero-Copy `plain8` Path (`eaa6e38`):** Replaced half-zeroed `usmmla` and row-pair zipping on `M=1` decode with direct `usdot` (`WPlain` for compressed codes; direct zero-copy `tw_u8` loads for `CODE_IDX == 15` `plain8`). Passed all 5/5 `torc-kernels::quant::fitq2` unit tests and audited **82 ARM64 FITQ2 symbols with 0 inner-loop FP/NEON spills**. Confirmed `usmmla_general_code` (`M >= 5`) already tiles weight decode across `TORC_FITQ2_MTILE=128` token-pairs (256 tokens in L1D, 0 spills).
3. **Lock-Free Lossless FITQ2-to-`plain8` Expansion (`eaa6e38`):** Ported lock-free budgeted expansion (`MISFIT_FITQ2_EXPAND_MB`) and tiled `FEAT_DotProd` prefill GEMM (`dotprod_gemm_code`) from `186f6068`, plus local-only parallel load-time preload modes for Inkling (`MISFIT_FITQ2_EXPAND_PRELOAD=dense|hot:<N>|all`). Bit-identical across all 15 compressed codes (`KL = 0.000e0 nats`, `128/128` top-1).
4. **Native FITQ2 Memory Fix (`eaa6e38`):** Stopped Linux ARM64 from auto-forcing `TORC_EXPERTS_LARGE=1` when `MISFIT_INK_EXP_CACHE=none`, saving `+8.65 GiB` RAM on single-box native FITQ2 and eliminating swap at `4×32K` slots (`18.2 GiB` free, `0` swap).
5. **`DFlash2` Sliding-Window KV Mark-Snapshot (`eaa6e38`):** Added `DflashSnap` (`snapshot`/`restore`) in `dflash.rs` and `df_marks` in `inkling/serve.rs` so multi-turn continuations (where assistant reasoning is stripped) rewind both Inkling and `DFlash2` to exact synced state. Warm 16K Turn 2 dropped from `133.79 s` to **`6.30 s` (`21.2×` faster)** while maintaining full speculative decode (`22.36 tok/s` vs `21.64 tok/s` cold).
6. **Standalone USB4 RDMA Transport Benchmark (`e83d336`):** Added `misfit-tpbench` to separate sync latency, payload throughput, chunk size, wire format, and artificial rank skew from model compute.

---

## 2. Key Measurements

### 2.1 Frozen `Qwen3.5-2B` 4-Way CPU Comparison (Single Snapdragon X, 8 Oryon Cores, `NPU=0`)

| Arm | `misfit-run` Steady Decode (96 tok) | `misfit-server` Warm `1K` (`pp / tg`) | `misfit-server` Warm `4K` (`pp / tg`) | Peak RSS (`HWM`) | Full-Vocab KL vs BF16 (`128` pos) | KL vs Packed FITQ2 |
|---|---:|---:|---:|---:|---:|---:|
| **`fitq2_packed` (4.5 bpw)** | `39.36 tok/s` (`25.4 ms`) | `448.4 / 26.89` | `425.1 / 38.69` | `2,081 MiB` | `9.460e-3` (`117/128`, `+1.22%` ppl) | `0.000e0` (`128/128`) |
| **`fitq2_plain8` (lossless)** | **`45.22 tok/s` (`+14.9%`)** | **`469.9 / 47.07` (`+75%` tg)** | **`439.9 / 45.65` (`+18%` tg)** | `3,860 MiB` | **`9.460e-3` (`117/128`, `+1.22%` ppl)** | **`0.000e0` (`128/128`)** |
| **`q4_0` (pure Q4_0)** | `85.08 tok/s` (`11.8 ms`) | `495.9 / 106.71`* | `455.8 / 143.17`* | `1,728 MiB` | `7.264e-2` (`112/128`, `+6.94%` ppl) | — |
| **`q8_0` (Q8_0)** | `50.24 tok/s` (`19.9 ms`) | `534.7 / 50.38` | `502.0 / 49.01` | `2,360 MiB` | `1.427e-3` (`120/128`, `+0.19%` ppl) | — |

*\*`Qwen3.5-2B-pure-Q4_0` server runs used its bundled MTP drafter; `misfit-run` steady decode is plain 1-token-at-a-time.*
- Lossless `plain8` reaches **90–93% of native `Q8_0` decode speed** on Oryon while keeping the compact `4.5 bpw` FITQ2 disk footprint and **7.7× lower KL** than `Q4_0`.
- **Qwen TP Extension Cost Estimate:** `model/src/models/qwen/` currently implements pipeline parallelism (`pipe.rs`) only; adding `TP=2` requires sharding GDN DeltaNet + GQA attention heads, dense FFN/MoE weights across `forward.rs` and `hc.rs`, inserting `all_reduce` per block, and adding a `serve_tp` worker path (~600–900 LOC + parity tests).

### 2.2 Inkling 2 Mini FITQ2 3.5 bpw — Lossless Expansion vs Selective KLAY (`NPU=1`, `KL=0`, `0` Swap)

**Two-Box `TP=2` (`WIRE=bf16/q4`, `BLOCK=1024`, `SLOTS=1`):**

| Arm | Load | `MemAvail` (r0 / r1) | `1K` (`pp / tg`) | `4K` (`pp / tg`) | `16K` Cold (`pp / tg / wall`) | `16K` Warm (`wall / tg`) | Fidelity |
|---|---:|---:|---:|---:|---:|---:|---|
| `tp2_native_packed` | `23.4 s` | `24.0 / 24.4 GiB` | `188.4 / 11.56` | `181.8 / 11.46` | `162.5 / 10.97 / 124.1 s` | `6.31 s / 10.71` | **0-bit exact** |
| `tp2_expand_dense` (`+278 MiB`, `0.25 s`) | `24.2 s` | `23.7 / 24.2 GiB` | `183.2 / 12.03` | `182.3 / 11.95` | `162.5 / 11.40 / 123.9 s` | `5.99 s / 11.32` | **0-bit exact** |
| `tp2_expand_hot32` (`+6.1 GiB`, `4.36 s`) | `28.2 s` | `18.2 / 18.4 GiB` | `188.1 / 12.11` | `182.7 / 11.74` | `163.1 / 11.41 / 123.4 s` | `6.08 s / 11.11` | **0-bit exact** |
| `tp2_expand_bounded4g` (lazy `4 GiB`) | `24.6 s` | `21.4 / 21.8 GiB` | `183.3 / 12.09` | `178.8 / 11.94` | `159.7 / 11.08 / 126.1 s` | `5.94 s / 11.39` | **0-bit exact** |
| `tp2_expand_full_local` (`+11.9 GiB`, `8.33 s`) | `32.1 s` | `12.4 / 12.7 GiB` | `187.8 / 12.12` | `184.4 / 11.58` | `162.8 / 11.38 / 123.7 s` | `6.05 s / 11.17` | **0-bit exact** |
| `tp2_klay_ctrl` (`Q5_K` + `Q4_K`) | `45.8 s` | `13.1 / 11.9 GiB` | **`202.5 / 13.83`** | **`197.1 / 13.61`** | **`176.2 / 12.84 / 114.1 s`** | **`5.24 s / 12.89`** | Lossy (`KL 2.94e-3`) |

**Single-Box (`NPU=1`, `KL=0`, `SLOTS=1`, `0` Swap):**

| Arm | Load | `MemAvail` | `1K` (`pp / tg`) | `4K` (`pp / tg`) | Fidelity |
|---|---:|---:|---:|---:|---|
| `sb_native_packed` | `22.0 s` | `24.41 GiB` | `154.6 / 16.32` | `144.6 / 15.88` | **0-bit exact** |
| `sb_expand_dense` (`+440 MiB`) | `22.5 s` | `23.98 GiB` | `156.8 / 17.12` (`+4.9%`) | `143.3 / 16.43` (`+3.5%`) | **0-bit exact** |
| `sb_expand_hot32` (`+6.2 GiB`) | `26.0 s` | `18.25 GiB` | `158.7 / 17.15` | `145.4 / 15.53` | **0-bit exact** |
| `sb_dense_klay_nat` (`Q5_K` dense + native experts) | `23.5 s` | `24.41 GiB` | **`155.5 / 18.78` (`+15.1%`)** | **`144.1 / 18.19` (`+14.5%`)** | `KL 1.15e-3` (`2/512`) |

**Verdict on `plain8` Expansion:** Two-box `TP=2` provides ample headroom (`12.4/12.7 GiB` free at full local expansion), and dense-only `plain8` expansion is a clean, cheap (`+278–440 MiB`, `0.25 s`) **0-bit exact** decode win (`+4.0–4.9%`). However, expanding `3.5 bpw` MoE experts to `8 bpw` multiplies expert DRAM traffic by `2.28×`, saturating Oryon's LPDDR5X bus with no further decode gain. Selective `Q5_K` dense KLAY + native packed FITQ2 experts (`sb_dense_klay_nat`) is the best memory/speed/fidelity sweet spot on single-box (`18.78 tok/s`, `24.4 GiB` free, `KL 1.15e-3`).

### 2.3 Independent USB4 RDMA Wire Sweep (`misfit-tpbench` + Live `TP=2`)

**Standalone `misfit-tpbench` (Dual-Rail USB4 RDMA):**

| Payload / Wire | Chunk | Mean Latency | `p50` / `p95` | Uni / Bidir Throughput | `pack + unpack` | Link `wait` |
|---|---:|---:|---:|---:|---:|---:|
| Decode `2,304` `f32` (`9.0 KiB`) | `256 KiB` | `0.511 ms` | `0.553 / 1.129 ms` | `17.2 / 34.4 MiB/s` | `0.5 ms` / 1k | `391.5 ms` |
| Decode `2,304` `bf16` (`4.5 KiB`) | `256 KiB` | `0.409 ms` | `0.381 / 0.924 ms` | `10.7 / 21.5 MiB/s` | `0.6 ms` / 1k | `348.7 ms` |
| **Decode `2,304` `q8` (`2.53 KiB`)** | `256 KiB` | **`0.324 ms` (`-20.8%`)** | `0.357 / 0.908 ms` | `7.6 / 15.2 MiB/s` | `0.8 ms` / 1k | `292.4 ms` |
| Decode `2,304` `q4` (`1.27 KiB`) | `256 KiB` | `0.344 ms` | `0.363 / 0.868 ms` | `3.6 / 7.2 MiB/s` | `0.9 ms` / 1k | `312.8 ms` |
| Prefill `M=1024` `f32` (`9.0 MiB`) | `256 KiB` | `153.1 ms` | `152.4 / 157.5 ms` | `58.7 / 117.4 MiB/s` | `15.1 ms` / 30 | `4,573.9 ms` |
| Prefill `M=1024` `bf16` (`4.5 MiB`) | `256 KiB` | `50.3 ms` | `78.7 / 83.1 ms` | `89.1 / 178.1 MiB/s` | `40.2 ms` / 30 | `1,469.4 ms` |
| Prefill `M=1024` `q8` (`2.53 MiB`) | `64 KiB` | `26.4 ms` | `42.5 / 46.0 ms` | **`95.2 / 190.5 MiB/s`** | `34.8 ms` / 30 | `756.0 ms` |
| **Prefill `M=1024` `q4` (`1.27 MiB`)** | **`64 KiB`** | **`14.5 ms`** | `20.9 / 22.6 ms` | `86.1 / 172.2 MiB/s` | `31.7 ms` / 30 | `403.0 ms` |

**Live `TP=2` Inference (`NPU=1`, `KL=0`, `SLOTS=1`, `Q5_K`/`Q4_K` KLAY):**

| Live Wire Arm | `1K` (`pp / tg`) | `4K` (`pp / tg`) | `16K` (`pp / tg / wall`) | Full-Logit KL vs KLAY CPU (`512` pos) |
|---|---:|---:|---:|---|
| `wire_f32_ctrl` (`f32`/`f32`, `256 KiB`) | `105.6 / 11.89` | `71.7 / 11.33` | `69.2 / 10.91 / 283.66 s` | Control |
| `wire_bf16_q4_256k` (`bf16`/`q4`, `256 KiB`) | `200.7 / 13.14` | `184.0 / 13.41` | `170.3 / 12.56 / 117.93 s` | `BF16`: `1.216e-3` (`5/512`) |
| `wire_q8_q8_64k` (`q8`/`q8`, `64 KiB`) | `162.5 / 14.93` | `152.2 / 13.91` | `141.2 / 12.49 / 141.23 s` | `Q8`: **`1.062e-3` (`4/512`)** |
| **`wire_q8_q4_64k` (`q8`/`q4`, `64 KiB`)** | `187.4 / 14.44` (**`+9.9%`**) | `184.1 / 14.85` (**`+10.7%`**) | **`171.3 / 13.96` (`+11.1%`) / `116.76 s`** | `Q4`: `2.052e-3` (`9/512`) |

- **Driver Defect Reported (Separate from MISFIT):** Dual-rail USB4 RDMA scales only `1.00–1.03×` over single-rail at large payloads (`81.9` vs `82.0 MiB/s` at `256 KiB`; `85.4` vs `88.0 MiB/s` at `64 KiB`) with bimodal latency and `data_rx_ack_match_over_10ms` spikes (`0` retransmits), pointing to host/driver serialization in `thunderbolt_ibverbs`. No driver or kit files were modified.

### 2.4 Replicas vs `TP=2` & `DFlash2` Multi-Turn Prefix Reuse

- **2× Independent Replicas beat 1× `TP=2` by `1.56–2.86×` on every `c >= 2` workload** (e.g., `c=4 1K:512` `38.69 tok/s` vs `22.66 tok/s`; warm 4/4 `16K` prefix `12.06 s` / `42.45 tok/s` — `21.4×` faster than cold).
- **1× `TP=2` wins only `c=1` cold `16K` prefill** (`101.5 s` vs `129.5 s` on 1 box) and full-KLAY memory headroom (`8–10 GiB` free at `4×32K` vs `1.24 GiB` tight on `2×32K` single-box full KLAY).
- **Single-box `sb_dense_klay_nat` + `DFlash2 K=3` + `DflashSnap`:** `24.4 GiB` free, `0` swap, `21.64 tok/s` cold `16K` decode, and **`6.30 s` (`22.36 tok/s`) warm `16K` multi-turn Hermes continuation** (`21.2×` speedup over cold Turn 1).
- **Single-box `4×32K` multi-slot (`sb_dense_klay_nat`):** `17.9 GiB` free, `0` swap, `19.80 tok/s` aggregate at `c=4 1K:512` (`87%` of 2-box `TP=2` on one machine).

### 2.5 Upstream `ToRc v0.1.19` (`006fb69`) NPU Shutdown Evidence (For Agent D)

- Tested 3 consecutive `SIGTERM` cycles on Snapdragon X Linux with `inkling2-iq3xs.torc` (`NPU=1`, `NPU_HOT=0`):
  - **Stock `ToRc v0.1.19` (`006fb69`):** 3/3 cycles timed out NPU warmup (`weights warmed in 30.01 s`, `not used: no answer in 30 s`) and exited `rc=101`/`rc=1` because stock lacks the Linux `GGML_HEXAGON_MBUF=256,256` default and uses `_exit(0)` in `stop.rs`.
  - **MISFIT Patched (`9c1a885`+`eaa6e38`):** 3/3 cycles `npu=on`, clean `SIGTERM` stop in `0.09 s`, `rc=0`, `CmaFree` delta `+0 kB`, `fuser=False`, `libcdsprpc: exit: signal-wait threads joined 1, not joined 0`.

### 2.6 Model File Size vs Purported `bpw × params` Audit

Verified directly against `.torc` headers, tensor dimensions, and on-disk byte counts:

| Model (`.torc`) | File Size | Unique Params | Purported `bpw` | Actual File `bpw` | Body `bpw` (excl. embed/head) | Experts / FFN `bpw` | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Inkling-2-Mini FITQ2 3.5** | `10.67 GB` (`9.93 GiB`) | `26.07B` | `3.50` | `3.27` | `3.08` | `2.96` | Tighter than claimed (source GGUF `11.43 GB` = `3.51 bpw`); embed + head `Q8_0` (`984 MB`). |
| **Qwen3.5-2B FITQ2 4.5** | `1.72 GB` (`1.60 GiB`) | `2.39B` (`1.88B` tied) | `4.50` | `5.74` (`7.30` on `1.88B`) | `4.62` | `4.27` | Body matches; total file inflated by untied `Q8_0` `token_embd` (`540 MB`) + `6.0 bpw` FITQ2 `output.weight` (`382 MB`) = `923 MB` (54% of file). |
| **Qwen3.5-2B pure `Q4_0`** | `1.11 GB` (`1.03 GiB`) | `1.94B` (incl. MTP) | `4.50` | `4.55` | `4.57` | `4.46` | Exact match (`Q4_0` = `4.50 bpw`); tied embeddings (`286 MB`). |
| **Qwen3.5-2B `Q8_0`** | `2.02 GB` (`1.88 GiB`) | `1.88B` | `8.50` | `8.57` | `8.59` | `8.53` | Exact match (`Q8_0` = `8.50 bpw`); tied embeddings (`540 MB`). |
| **NemoChonk-Nano 95B 1.9** | `32.78 GB` (`30.53 GiB`) | `98.49B` (incl. MTP) | `1.90` | `2.66` | `2.59` | `2.51` | Source GGUF `26.69 GB` (`2.17 bpw` overall); `.torc` adds `+6.08 GB` (`+22.8%`) from layout-3 per-expert 4 KiB alignment padding across `14,848` experts. |

---

## 3. Failed / Reverted Experiments (Retained Measurements)

- **Fused in-callback `usdot`:** Caused 71 inner-loop register spills across 7 codes and ran slower (`8.14 ms` vs `8.00 ms` 0-spill `WPlain` `usdot`). Reverted.
- **2-half row-chunked `TP=2` overlap:** Doubled RDMA syncs (`1,633 -> 3,265`) and NPU calls (`+816`), losing `-0.6%` to `-3.5%` wall time. Reverted.
- **Full expert `plain8` expansion on 3.5 bpw Inkling:** Added `2.28×` DRAM traffic per expert with `0%` further decode gain over dense-only expansion. Retained opt-in via `MISFIT_FITQ2_EXPAND_MB` / `MISFIT_FITQ2_EXPAND_PRELOAD`.

---

## 4. Recommended Draft Recipes (By Workload)

| Workload | Topology | Key Settings (Draft) | Expected Behaviour |
|---|---|---|---|
| **Interactive / Hermes Multi-Turn (Single Host or 2× Replicas)** | 1× or 2× independent `misfit-server` | `MISFIT_INK_DENSE_CACHE=q5_k`, `MISFIT_INK_EXP_CACHE=none`, `MISFIT_KLAY_LARGE=0`, `MISFIT_NPU=1`, `MISFIT_DFLASH=<q8>`, `MISFIT_DFLASH_K=3`, `MISFIT_SLOTS=1` | `24 GiB` free, `0` swap, `21.6–22.4 tok/s` at `16K`, **`6.3 s` warm 16K turn** (`DflashSnap`) |
| **Zero-Requantisation Interactive (0-bit Exact FITQ2)** | 1× `misfit-server` | `MISFIT_INK_DENSE_CACHE=none`, `MISFIT_INK_EXP_CACHE=none`, `MISFIT_FITQ2_EXPAND_MB=1024`, `MISFIT_FITQ2_EXPAND_PRELOAD=dense`, `MISFIT_NPU=1` | `24.0 GiB` free, `0` swap, `0.000` KL, `+4.9%` over raw packed |
| **Concurrent Agents (`c=2–4` at `32K`)** | 2× independent replicas (`SLOTS=2` each) or 1× box (`SLOTS=4`) | `MISFIT_INK_DENSE_CACHE=q5_k`, `MISFIT_INK_EXP_CACHE=none`, `MISFIT_KLAY_LARGE=0`, `MISFIT_NPU=1`, `MISFIT_SLOT_CTX=32768` | `17.9 GiB` free/box, `0` swap, `1.6–2.9×` faster than `TP=2` at `c >= 2` |
| **Single-User Cold `16K+` Latency (`TP=2`)** | 2-box `TP=2` (`rank 0` + `rank 1`) | `MISFIT_TP_RDMA=1`, `MISFIT_RDMA_RAILS=2`, `MISFIT_RDMA_CHUNK=65536`, `MISFIT_TP_WIRE=q8`, `MISFIT_TP_WIRE_PREFILL=q4`, `MISFIT_INK_DENSE_CACHE=q5_k`, `MISFIT_INK_EXP_CACHE=q4_k`, `MISFIT_NPU=1`, `MISFIT_DFLASH_K=7` | `171 tok/s` `16K` prefill, **`13.96 tok/s` plain / `~28 tok/s` drafted** decode (`+11.1%` over `bf16` wire), `12+ GiB` free/host |

- **Rollback:** Revert `perf/snap-inkling` to `67e2601` or unset `MISFIT_FITQ2_EXPAND_MB`, `MISFIT_FITQ2_EXPAND_PRELOAD`, `MISFIT_TP_WIRE=q8`, and set `MISFIT_DFLASH_REWIND=0` / `MISFIT_FITQ2_M1_LEGACY=1`.
