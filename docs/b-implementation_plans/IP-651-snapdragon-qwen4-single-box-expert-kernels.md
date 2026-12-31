---
id: IP-651
title: "MISFIT Snapdragon X Single-Box Qwen4-35B-A3B: Expert Kernel Plan (`iq2xxs_lay4`, DeltaNet Multi-Token Verify, `q8_scores`, `hc_mix` / `ngram`)"
date: 2026-12-31
status: proposed
slug: snapdragon-qwen4-single-box-expert-kernels
branch: perf/snap3-qwen4
repos:
  - abliter8-ai/misfit
---

# IP-651 — Single-Box Snapdragon X `Qwen4-35B-A3B` Expert Kernels

> **Status:** Proposed — awaiting approval before touching `kernels/src/platform/cpu/neon.rs`, `model/src/layers/rec.rs`, `model/src/layers/fattn.rs`, or `model/src/layers/moe.rs`. All baseline, `SmartDraftHead`, `ATT_SPAN`, `BLOCK_LONG`, and `DFlash2` measurements below were collected live on a single 32 GB Snapdragon X (`X1-26-100`, 8× Oryon @ 2.96 GHz, Hexagon v73 NPU, Linux ARM64). Shared-file edits (`moe.rs`, `fattn.rs`, `SWITCHES.md`) will be kept minimal and coordinated cleanly with parallel Inkling work.

## 1. Problem Statement & Measured Ceiling

On single-box 32 GB Snapdragon X running `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`41` layers, `256` experts choose `8`, `40 GB` BF16 n-gram lookup table streamed from NVMe, built-in `blk.40` MTP), the `perf/snap3-qwen4` hill-climb already achieved:

- **Prefill (Hexagon v73 NPU `NPU_PIPE=1`, `B=2048`, `LONG=4096,8192`, `SHARE=0`, `ATT_SPAN=24576`, `FAST=1`):** `257.5` (1K) / `337.8` (4K) / `335.2` (8K) / **`340.0`** (16K) / **`304.5`** (32K, `+24.7%` vs initial `244.1` baseline where the `388 MiB` `NPU_SHARE=1` arena tripped `fastrpc_mmap` at `span 27648`).
- **Decode (`blk.40` MTP + `SmartDraftHead` `Q4_K` + `Split-RaBitQ R=64`):** `41.5–45.8` (short/1K, `50.0` peak on tool JSON at `dv=131072`) / `35.1–38.3` (4K) / `33.0–37.5` (16K) / `32.7` (32K) tok/s (`qwen4-dflash2-q8.torc` was decisively slower: `195–198` tok/s prefill due to disabling `hc_layers_pipe`, `16.2–28.5` tok/s decode).

Live profiled breakdown (`MISFIT_PROF=1`, `base_npu_prof`, `16,031`-token prompt + `128`-token reply) isolates every remaining bottleneck:

| Phase | Prefill (`ms/row`, `16K`) | Share of Prefill | Decode (`ms/tok`, `16K`) | Share of Decode |
|---|---:|---:|---:|---:|
| **`moe` (CPU routed experts)** | **`3.065`** | **`~86–90%`** | **`8.868`** | **`36.8%`** |
| **`deltanet` (30 layers on CPU)** | `0.001` *(NPU overlapped)* | `<0.1%` | **`5.522`** | **`22.9%`** |
| **`norms` (`hc_mix` + `ngram`)** | `0.001` *(NPU overlapped)* | `<0.1%` | **`4.506`** | **`18.7%`** |
| **`attention` (`q8_flat`, `q/k/v`, `indexer`)** | `0.459` *(CPU front: `0.159 q/k/v + 0.300 indexer`)* | `~10–14%` | **`3.859`** *(`core 1.896`, `q/k/v 1.096`, `idx 0.529`, `out 0.397`)* | **`16.0%`** |
| **`output` (`Split-RaBitQ R=64`)** | `0.000` | `0%` | `1.366` | `5.7%` |

## 2. Workstreams (Ranked by Measured ROI)

### WS1 · `iq2xxs_lay4` Nibble/3-Bit Layout & `SMMLA`/`SDOT` Kernels (**Highest ROI: ~85–90% prefill, ~37% decode**)

**Confirmed root cause:** In `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`, `ffn_gate_exps` and `ffn_up_exps` are **`IQ2_XXS` (type 16)** — ~55% of all routed expert bytes — while only `ffn_down_exps` is `IQ3_S` (type 21). `IQ3_S` already has `iq3s_lay4` (`vqtbl1q_s8` + `SMMLA`), whereas `IQ2_XXS` (`kernels/src/platform/cpu/neon.rs:3114`) executes **4 scalar `IQ2XXS_GRID` lookups + 4 scalar `KSIGNS64` lookups + shifts + `vcreate_u8`/`vcombine_u8` + 2 `vmulq_s8` per 32 weights** on every single prefill block and decode/verify pass.

**Key structural property verified directly from `kernels/src/quant/iq2xxs_grid.rs`:**
- Across all `256` entries of `IQ2XXS_GRID`, there are only **3 unique magnitudes `{8, 25, 43}`** — i.e. only **6 signed levels `{-43, -25, -8, +8, +25, +43}`** in the entire format!

**Design:**
1. **Format (`IQ2XXS_LAID`, opt-in behind `TORC_KLAY_IQ2=1`, auto-checked against free RAM):**
   - Pack 4 rows per group (matching `iq3s_lay4`/`iq3xxs_lay4` streaming order) with a 16-entry signed LUT `[-43, -25, -8, 8, 25, 43, ...]` in **4-bit nibbles** (`134 B/block`: `2 B` fp16 `d` + `4 B` scales + `128 B` nibble weights — `2.03×` raw `66 B`, adding `~5.4–5.6 GiB` across `gate`+`up`; fits inside the `10.7–14.3 GiB` free RAM on 32 GB Snapdragon X with `>= 5 GiB` headroom for n-gram page cache).
   - *Alternative low-RAM variant to benchmark if page-cache pressure moves `swap > 0`:* 3-bit packed indices (`102 B/block`, `1.55×`, only `+2.9 GiB`).
   - Reclaim original mapped `IQ2_XXS` pages via `MADV_DONTNEED` after layout conversion on Linux (matching `klay_group`).
2. **ARM64 inner loops (`kernels/src/platform/cpu/neon.rs`):**
   - **Prefill (`gemm_iqg` path, `M >= 4`):** replace the 8 scalar table lookups per 32 weights with **1 `vld1q_u8` + 2 `vqtbl1q_s8` + `smmla`** (reusing the exact `IQ3S_LAID` arm of `iqg_group_regs`!). Zero FP/NEON inner-loop spills enforced by `scripts/check-fitq2-spills.py`.
   - **Decode / speculative verify (`M = 1..6`):** add `iq2xxs_lay_matmul` (matching `iq3s_lay_matmul`) using `SDOT` with weights loaded once across `NV` tokens in the verify pass (preserving bit-exact parity with `gemm_iqg` / `iq2xxs_matmul_scalar`).
3. **Minimal `moe.rs` / `weights.rs` plumbing:**
   - Gate behind `TORC_KLAY_IQ2` (`0` default until verified swap-free across `1K–32K` on 32 GB).
   - Add a targeted `check-fitq2-spills.py` entry (or separate spill check) covering the new `iq2xxs_lay*` symbols.
4. **Expected impact:** **+20–40% prefill** (`340 → ~410–475 tok/s` @ 16K, `305 → ~365–420` @ 32K) and **+10–18% decode** (`moe` `8.87 → ~6.0–7.0 ms/tok`).

### WS2 · DeltaNet Multi-Token Verify State Fusion (**~23% of decode: `5.52 ms/tok`**)

**Root cause:** All 30 DeltaNet layers run on CPU during decode and speculative verify (`M = 2..8`). Today, `rec_core` / `rec_token` loops over tokens while writing/reading the recurrent SSM state and convolution ring.

**Design (`model/src/layers/rec.rs`):**
1. Profile `REC_NS` phases (`qkv+gate+betas`, `conv`, `gdn+norm`, `quant`, `ssm_out`) on `fill_4000` and `fill_16000` decode/verify passes first.
2. Ensure `M = 2..8` verify passes execute `qkv+gate+betas` and `ssm_out` in **one weight-amortized pass** and fuse the DeltaNet state update across the `M` verified tokens inside L1/L2 cache per head (`h_tile` stays in registers/L1 across all `M` tokens before flushing once back to `st.ssm` / `lg.ssm`).
3. Guard revertible speculative logging (`lg.active`) so rollback on partial acceptance `0..kept` remains bit-exact.
4. **Expected impact:** **-1.0 to -1.8 ms/tok** on decode/verify (`+4–8%` end-to-end tok/s).

### WS3 · `hc_mix` / `ngram` Prefetch & `q8_scores` Multi-Key `SDOT` (**~35% of decode combined**)

1. **`norms` / `hc_mix` + `ngram` (`4.51 ms/tok`, `18.7%` of decode):**
   - Split `HC_NS` timing inside `model/src/models/qwen/hc.rs` to separate `hc_mix` compute from `per_layer_token_embd.weight` NVMe/page-cache faults.
   - If `ngram` gather faults dominate: issue `table_ahead` prefetch for the next `NG_CHUNK` / verify step's rows before entering layer `ng.layer`.
   - If `hc_mix` dominates: check `TORC_HC_SWEEP=1` + `TORC_MIX_PLANES=1` register pressure and fuse the final `combine` + `rms_norm` across `M=2..8` verify rows.
2. **CPU sparse attention `q8_scores` & prefill `indexer` (`3.86 ms/tok` decode; `0.30 ms/row` prefill):**
   - In `model/src/layers/fattn.rs` (`q8_scores`), process **4 key rows per outer loop** (or transpose small `u8`/`i8` key tiles on `q8_flat`) so query vectors `qi` stay in registers and key DRAM latency is hidden behind `SDOT` throughput.
   - *Note:* `HC3` `exp2_cubic4` inside `q8_weights_exp2` was already tested (`-2.6%` on `core` @ 16K) and did not move the `ATT_SPAN=8192` crossover past NPU attention; keep it gated behind `MISFIT_ATTN_FAST >= 1` while focusing on `q8_scores` and `qsa_prepare` `ix8_dots`.
   - In `model/src/layers/attn.rs` (`qsa_prepare` / `ix8_dots`), audit `0.300 ms/row` prefill cost — verify `ix8_dots` processes 4 pooled keys at a time and isn't stalling on unaligned/scalar tail loads.

### WS4 · Single-Box Memory & Block-Scheduling Polish

1. Keep **`MISFIT_BLOCK=2048` + `MISFIT_BLOCK_LONG=4096,8192` + `MISFIT_NPU_SHARE=0` + `MISFIT_NPU_ATT_SPAN=24576`** as the single-box 32 GB baseline recipe (avoids `3.35 GB` swap spike seen with `NPU_SHARE=1` at 32K and hits `340.0` @ 16K / `304.5` @ 32K).
2. Test `B=4096` with `WS1`'s `iq2xxs_lay4` **only after** verifying `VmSwap` stays `0` (or `< 200 MiB`) and `MemAvailable >= 2 GiB` across `1K–32K` — if `iq2xxs_lay4` shrinks free RAM from `11–14 GiB` to `5–8 GiB`, **`B=2048`** may win on page-cache retention for the 40 GB BF16 n-gram table!
3. Evaluate `MISFIT_MTP_DRAFT_V` (`32768` vs `65536` vs `90112` smart `Q4_K`) jointly with `WS1` (since `iq2xxs_lay4` speeds up `blk.40` MTP's 256 experts too!).

## 3. Shared-File Coordination Plan

| File | Shared with Inkling? | Minimal Touch |
|---|---|---|
| `kernels/src/platform/cpu/neon.rs` | No | Add `IQ2XXS_LAID`, `iq2xxs_lay4`, `iq2xxs_lay_matmul`, `gemm_iqg` arm |
| `model/src/layers/rec.rs` | No | WS2 DeltaNet multi-token verify L1 fusion |
| `model/src/models/qwen/hc.rs` | No | WS3 `HC_NS` split + `ngram` prefetch |
| `model/src/layers/moe.rs` | **Yes** | Tiny dispatch arm for `IQ2XXS_LAID` (`~15` lines, isolated patch) |
| `model/src/layers/fattn.rs` | **Yes** | WS3 `q8_scores` 4-key unroll (`~30` lines, isolated patch) |
| `model/src/runtime/weights.rs` | No | `TORC_KLAY_IQ2` load-time layout conversion + `MADV_DONTNEED` |
| `SWITCHES.md` | **Yes** | Single row entry for `TORC_KLAY_IQ2` (merged last) |

## 4. Verification & Acceptance Gates (Required Before Any Claim or Merge)

1. **Exactness first:**
   - Debug parity unit tests comparing `iq2xxs_lay4` + `iq2xxs_lay_matmul` + `gemm_iqg::<IQ2XXS_LAID>` **bit-for-bit** against `iq2xxs_matmul_scalar` and `gemm_iqg::<16>` (including tails, multi-vector `M = 1..8`, and `M >= 64`).
   - Debug DeltaNet verify rollback parity test (`M = 1..8` fused vs sequential `rec_token` across `0..kept` commits).
   - `Split-RaBitQ` `AUDIT=1` live run (`>= 1,000` tokens across code/JSON/math/1K–32K needles): **`0` misses**, `max_diff = 0.00000`.
2. **Compiler & zero-spill gate:**
   - Oryon-native ThinLTO build (`RUSTFLAGS="-C target-cpu=oryon-1"`).
   - `python3 scripts/check-fitq2-spills.py` passes with **0 inner-loop FP/NEON spills** (plus explicit spill check for new `iq2xxs_lay*` and `q8_scores` symbols).
3. **Hardware & FastRPC survival:**
   - Unprivileged user in group `fastrpc`, `GGML_HEXAGON_MBUF` unset (`256,256`), `MISFIT_NPU_MAX_MB=1800`, `GGML_HEXAGON_POWER_MODE=burst`.
   - `GET /health` `"npu": "on"` after `32K` prompt, clean `SIGTERM` release (`signal-wait threads joined 1, not joined 0`), empty `/dev/fastrpc*`.
4. **Memory & A/B discipline:**
   - Alternating `A B B A` runs on identical fixed prompts (`1K / 4K / 8K / 16K / 32K`, `code / math / tool`, `128 / 256 / 512` tok).
   - Verify `MemAvailable >= 2 GiB`, `VmSwap` delta `== 0` during inference, and separate prompt vs decode rates alongside `VmHWM` and `Cached`.
5. **Kill / revert rule:**
   - Any kernel that regresses wall time, triggers steady swap-out on 32 GB, or breaks exact parity vs its scalar oracle is reverted or left off by default.

## 5. Rollout Order & Targets

1. **Phase A (WS1):** `iq2xxs_lay4` + `TORC_KLAY_IQ2=1` → unit parity → spill audit → `1K–32K` A/B vs `340.0 / 304.5` pp and `35–46` tg. **Target: `400+` pp @ 16K, `350+` pp @ 32K, `42–55` tg.**
2. **Phase B (WS2):** DeltaNet multi-token verify fusion (after `REC_NS` profiling). **Target: `-1.0 to -1.8 ms/tok` decode.**
3. **Phase C (WS3):** `ngram` prefetch / `hc_mix` fusion + `q8_scores` 4-key `SDOT` + `ix8_dots` prefill audit. **Target: `~450+` pp @ 16K, `45–55+` tg.**
4. **Phase D (WS4):** Re-tune `BLOCK` / `BLOCK_LONG` / `MTP_DRAFT_V` / `SLOTS=2` on the winning kernel stack and write the companion `CR-651`.
