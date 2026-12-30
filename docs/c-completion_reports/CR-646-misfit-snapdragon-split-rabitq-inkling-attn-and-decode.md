# CR-646: MISFIT Snapdragon X — LmHead2S Fidelity Resolution, Independent Split-RaBitQ, Dedicated Inkling Attention, and Decode Optimisation

- **Date:** 2026-12-30
- **Branch / Commits:** `perf/snap-inkling` — `a689315` (`LmHead2S` fidelity + audit), `d68c11b` (clean-room Split-RaBitQ, single-pass Inkling `i8mm` attention, `plain6_mm`, dense FITQ2 FFN fusion, single-sweep native FITQ2 experts), `c2fa5d1` (Split-RaBitQ L1 prefetch)
- **Hardware:** Single Snapdragon X1-26-100 (8× Oryon cores, 32 GiB LPDDR5X @ 115.2 GB/s measured, Hexagon v73 NPU)
- **Verification gates:**
  - `cargo test --locked -p torc-kernels --lib quant::fitq2` (6/6 passed, including `plain6` `M=1,2,3,4,6` bit-exactness across all 12 codes `fq0p5..=fq4p5`)
  - `cargo test --locked -p torc-model --lib lm_head_2s_exact_matches_full_argmax` (passed)
  - `cargo test --locked -p torc-model --lib rabitq_head` (2/2 passed: exact orthogonal rotation for `D=256, 2048, 2304` + scalar/NEON `Q8_0` argmax parity)
  - `cargo test --locked -p torc-model --lib inkling_i8_fast_matches_exact_full_and_ring` (passed: `max_err < 2e-4` across full attention & sliding-window ring wrap-around for `n=1` [3 slots] and `n=4` [12 slots])
  - `scripts/check-fitq2-spills.py`: **82/82 ARM64 FITQ2 kernel symbols — 0 inner-loop FP/NEON spills (PASS)**

---

## 1. Executive Summary

| Model / Workload (512 tok decode) | CR-645 Baseline | CR-646 Result | Delta | Fidelity / Audit |
| --- | ---: | ---: | ---: | --- |
| **Qwen3.5-2B FITQ2 4.5 bpw** (packed baseline) | `38.96 tok/s` (`25.67 ms`) | — | — | Reference |
| **Qwen3.5-2B** lossless `plain6` + dense FITQ2 FFN fusion | `50.74 tok/s` (`19.71 ms`) | **`56.32 tok/s`** (`17.76 ms`) | **`+11.0%`** (`+44.6%` vs packed) | **0-bit exact** (`sha=326cee53a8f1`) |
| **Qwen3.5-2B** `plain6` + FFN fusion + **Split-RaBitQ** (`R=128`, Act-PCA, `z=8.5`, `k0=16`) | `58.13 tok/s` (`faf`, approx) | **`68.18 tok/s`** (`14.67 ms` code) / `67.25` Hermes / `65.98` prose | **`+75.0%`** vs packed | **100% byte-identical** (`sha=326cee53a8f1`, **640/640 audit, 0 misses**) |
| **Inkling-2-Mini 3.5 bpw** at `16K–17K` plain (`Q5_K/Q4_K` KLAY, NPU on) | `19.16–20.16 tok/s` (`49.6–52.2 ms`) | **`22.76 tok/s`** (`43.93 ms` at `17.1K`) | **`+13.0–18.8%`** | `attn`: `10.87 → 6.91–7.39 ms` (`-32%` to `-36%`); `head`: `4.23 → 1.29 ms` (`-70%`); **768/768 audit, 0 misses** |
| **Inkling-2-Mini 3.5 bpw** native FITQ2 experts (no `Q4_K` requant) | `28.65 ms/tok` experts | **`26.38 ms/tok`** experts | **`-2.27 ms/tok`** (`-7.9%`) | Single-sweep 1-barrier `run_ejobs_fitq2_f32`; still compute-bound vs `17.6 ms` `Q4_K` |
| **Inkling-2-Mini 3.5 bpw** at `17.1K` drafted (`DFlash2 K=3`, 12-slot attn) | — | **`20.13 tok/s`** (`49.68 ms/tok`) | `50.2%` acc (`2.50 tok/pass`) | Bottlenecked by `~22–25` unique experts per 4-token verify (`18.17 ms/tok`) + `13.56 ms` draft |

---

## 2. `LmHead2S` Fidelity Gap Resolved (`a689315`)

### Root Causes Identified & Fixed
1. **Qwen activation preparation mismatch:** Qwen's ordinary full head (`Mat::apply(xq.view())`) passes `Q8_0` blocks into `Fitq2A8::prepare_from_q8g`, whereas `LmHead2S::eval_mat_argmax` previously called `Fitq2A8::prepare_from_f32` directly on raw FP32 `xn`. Reconciled `eval_mat_argmax` to accept `xq_opt: Option<Q8s>` from both Qwen and Inkling so candidate rescoring, fallback, and audit execute the **exact same** activation preparation as the ordinary full vocabulary head.
2. **Missing audit wiring:** `self.audit` (`MISFIT_LM_HEAD_2S_AUDIT=1`) was previously unimplemented in `eval_mat_argmax` and summary logging was absent in `qwen/serve.rs` and `inkling/serve.rs`. Both are now wired and always reported when active.
3. **Activation-quantization certificate slack:** Added exact per-row `w_norm` (`||w_i||_2`) and conservative activation quantization error slack (`err_act`) to the deterministic Cauchy-Schwarz upper bound.
4. **Approximate `faf` mode remains disabled by default** (opt-in only via `MISFIT_LM_HEAD_2S_MODE=faf`).

### Live Audit Results (`a689315`, 64 greedy tokens)
| Case | Mode | `audit` | Mismatches | Fallback | `perp_ratio` | Output SHA vs Full Head |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Qwen3.5-2B (`TY_FITQ2`) | `exact` (default) | `64/64` | **0** | `64/64 (100.0%)` | `0.910` | **Exact match** (`e64dcdadfc98`) |
| Qwen3.5-2B (`TY_FITQ2`) | `faf` (experimental) | `63/64` | **1** (`call=53`, `diff=0.6316`) | `46/64 (71.9%)` | `0.910` | Diverged (`0aa748323c8e`) |
| Inkling-2-Mini (`Q8_0`) | `exact` (default) | `64/64` | **0** | `64/64 (100.0%)` | `0.869` | **Exact match** (`ed4f48c0ed32`) |

Pure Cauchy-Schwarz (`exact` mode) with a generic weight-SVD basis has `perp_ratio = 0.87–0.91` (80%+ of hidden-state energy outside the subspace), forcing 100% fallback. This motivated an independent Subspace-Deflated Split-RaBitQ implementation.

---

## 3. Clean-Room Subspace-Deflated Split-RaBitQ (`d68c11b`, `c2fa5d1`)

Implemented from scratch in `model/src/layers/rabitq_head.rs` (MIT/Apache-2.0, zero AGPL code) on top of the RaBitQ (arXiv:2405.12497) and Extended RaBitQ (arXiv:2409.09913) papers, following the Subspace-Deflated Split-RaBitQ architecture originated and named by Cheblan in `fastasfuck` (`docs/SPLIT_RABITQ.md`).

### Architecture & Backend Contract
- **`RabitqHeadIndex`** exposes hardware-agnostic packed tables (`u`, `p_q8`, `rot_s1`, `rot_s2`, `rot_perm`, `code1`, `code2_mag`, `popcnt1`, `scale1`, `sigma1`, `scale2`, `sigma2`, `norm_perp`, `w_norm`) so Agents B (HIP) and C (Metal) can implement GPU screening backends without duplicating calibration.
- **Orthogonal rotation `P`:** Power-of-two `D` (`2048` on Qwen) uses a full signed Walsh-Hadamard transform; non-power-of-two `D` (`2304 = 9×256` on Inkling) uses two rounds of signed 256-pt WHT separated by a deterministic Fisher-Yates permutation (verified norm-preserving to `< 1e-3`).
- **Progressive Split-RaBitQ screening:**
  - Stage 1 streams compact `Q8_0` subspace projections (`p_q8`, NEON `sdot`) + 1-bit sign codes (`code1`, NEON 4-bit query bit-plane `vcntq_u8` popcount, `256–288 B/row`) with L1 prefetch.
  - Stage 2 touches 2-bit magnitude refinement codes (`code2_mag`, `{-3, -1, +1, +3}`) **only on Stage 1 survivors**.
  - Stage 3 rescores exact `output.weight` (`Q8_0` or `TY_FITQ2`) with deterministic lowest-ID tie-breaking and automatic full-head fallback above `max_check`.
- **Clear mode distinction (opt-in, disabled by default):** `MISFIT_LM_HEAD_RABITQ=1` enables probabilistic screening at `z = 8.5` (`MISFIT_LM_HEAD_RABITQ_Z`); `MISFIT_LM_HEAD_RABITQ_EXACT=1` (or `z <= 0`) enforces deterministic Cauchy-Schwarz exactness.

### Multi-Domain Audit Results (`z = 8.50`, `R = 128`, 5 Domains + 16K Long Context)
| Model (`output.weight`) | Basis | Domains / Context | Decisions (Vocab Comps) | `perp_ratio` | `s1_avg` | `s2_avg` | `exact_avg` | Fallbacks | Missed Winners | Top-`k0` Coverage |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5-2B** (`TY_FITQ2`, `248,320`) | Weight-SVD | 5 domains (`code`, `prose`, `multilingual`, `hermes_tools`, `adversarial`) | `320` (`79.5M`) | `0.951` | `145–2176` | `0.4–29.3` | `32.4–61.3` (`k0=32`) | `0 (0.0%)` | **0** | **100.0%** |
| **Qwen3.5-2B** (`TY_FITQ2`, `248,320`) | **Act-PCA** | 5 domains | `320` (`79.5M`) | **`0.300`** | **`0.1–9.8`** | **`0.0–0.6`** | **`16.0–16.6`** (`k0=16`) | `0 (0.0%)` | **0** | **100.0%** |
| **Inkling-2-Mini** (`Q8_0`, `201,024`) | Weight-SVD | 5 domains | `320` (`64.3M`) | `0.895` | `0.4–96.8` | **`0.0`** | `32.0` (`k0=32`) | `0 (0.0%)` | **0** | **100.0%** |
| **Inkling-2-Mini** (`Q8_0`, `201,024`) | **Act-PCA** | 5 domains | `320` (`64.3M`) | **`0.316`** | **`0.0`** | **`0.0`** | **`16.0`** (`k0=16`) | `0 (0.0%)` | **0** | **100.0%** |
| **Inkling-2-Mini** (`Q8_0`, `201,024`) | **Act-PCA** | **16K Hermes tools** (`pt=16,382`) | `128` (`25.7M`) | `0.665` | **`1.2`** | **`0.0`** | **`16.0`** (`k0=16`) | `0 (0.0%)` | **0** | **100.0%** |
| **Combined Total** | — | — | **`1,408` (`313.3M`)** | — | — | — | **99.99% pruned** | **`0 (0.0%)`** | **`0`** | **`100.0%`** |

---

## 4. Reconciled Inkling Attention Geometry & Bandwidth Ceilings

Verified directly from `inkling2-fitq2-3p5.torc` metadata (`misfit meta`):
- `block_count = 24`, `loop.start = 6`, `loop.end = 18`, `loop.count = 3` → **`n_pass = 48`**
- `attention.sliding_window = 1024`, `attention.relative_extent = 1024`
- `attention.sliding_window_pattern`: 5 SWA + 1 Full per 6-layer block (full layers `5, 11, 17, 23`). Across 48 executed passes, layers `11` and `17` run 3× each → **8 full-attention passes + 40 SWA (`window = 1024`) passes** (correcting CR-645's earlier `12 full + 36 SWA×512` estimate).
- **Recalculated Q8 KV cache DRAM traffic at `16,384` tokens (`n_head_kv = 8`, `head_dim = 128`, `~2,112 B/pos`):**
  - 8 full-attention passes × 16,384 pos = `276.8 MB`
  - 40 SWA passes × 1,024 pos = `86.5 MB`
  - **Total KV read/token at 16K = `363.3 MB` → `3.15 ms/tok` absolute DRAM ceiling at `115.2 GB/s`.**
- **Total 1-box Inkling DRAM traffic per token at 16K (with Split-RaBitQ `81 MB` head):**
  - `Q4_K` KLAY experts (`1,720 MB`) + `Q5_K` dense (`840 MB`) + Q8 KV (`363 MB`) + Split-RaBitQ Stage 1 (`81 MB`) = **`3,004 MB/tok` → `26.08 ms/tok` (`38.3 tok/s`) absolute DRAM ceiling**.
  - Native packed FITQ2 experts (`1,133 MB`) reduce total DRAM to **`2,417 MB/tok` → `20.98 ms/tok` (`47.7 tok/s`) ceiling**.

---

## 5. Dedicated Inkling Attention, Native FITQ2 Experts, and Rejected Experiments

### Kept Improvements
1. **Dedicated single-pass Inkling `i8mm`/`dotprod` attention (`model/src/layers/fattn.rs` — `run_block_inkling_i8`):**
   - 1 KV head per Oryon core (`n_head_kv = 8` on 8 cores), eliminating 2-stage split-K `Partials`, barriers, and `combine()`.
   - Shares K and V reads across all `n × 3` slots (`3` slots for `n=1`, `12` slots for `DFlash2 K=3`), with 16-bit exact query dot products (`256*SDOT + USDOT`), relative bias (`Extras::add_biases`), per-token sinks, sliding-window ring wrap-around, and a register-tiled 12-accumulator NEON Value pass.
   - **Measured impact at `16.4K–17.1K`:** `attention` dropped from **`10.87 ms/tok` → `6.91–7.39 ms/tok` (`-32%` to `-36%`)**.
2. **Dense 1-job FITQ2 FFN parallel fusion (`model/src/layers/moe.rs`):**
   - Deduplicates `gate`/`up` `Fitq2A8` preparation and fuses parallel `glu(gate, up)` + Hadamard-128 + `Fitq2A8` across all 8 cores, eliminating the 7-core `OnceLock` spin-wait.
   - **Measured impact on Qwen3.5-2B:** lossless `plain6` jumped **`50.74 → 56.32 tok/s` (`+11.0%`)**, lifting Split-RaBitQ end-to-end speed to **`68.18 tok/s` (`14.67 ms/tok`)**.
3. **Single-sweep `run_ejobs_fitq2_f32` (`model/src/layers/moe.rs`):**
   - Runs each of Inkling's 8 active native FITQ2 experts (`gate → up → SITU → down`) on one core in a single `par_for_token(8)` sweep (5 barriers → 1 barrier/pass, 0 heap allocs).
   - **Measured impact:** native FITQ2 experts dropped **`28.65 → 26.38 ms/tok` (`-7.9%`)**.
4. **Multi-row lossless `plain6_mm` (`neon_fitq2.rs`, `fitq2.rs`):**
   - Extends lossless `plain6` to `M >= 2` via register-resident `usmmla` (`M=2..=4`) and L1-tiled `usmmla` (`M >= 5`), 0-bit exact across all 12 codes `fq0p5..=fq4p5` with 0 inner-loop spills.
5. **Inkling persistent scratch & `par_for_token` (`inkling.rs`):** Replaced per-call `vec!` in `control()` with `crate::scratch::buf` and switched small `each(n <= 16)` sweeps to `par_for_token`.

### Rejected Experiments (Measured & Documented)
1. **Direct fused `usdot` inside `decode_tile_pairs_neon` (`usdot_m1_code`):**
   - Spilled on `fq1/fq1p25/fq1p5/fq2/fq3/fq3p5` (64 total spills). When restricted to zero-spill codes (`fq0p5/fq1p75/fq2p5/fq4/fq4p5`), packed Qwen3.5-2B **regressed `-3.4%`** (`38.96 → 37.62 tok/s`) because holding 16 `acc` Q-regs live during tile decode choked Oryon out-of-order renaming. **Reverted.**
2. **Selective lossless `plain6` on Inkling `fq3p5`/`fq4` experts (`MISFIT_FITQ2_EXPAND_MIN_CODE=9`):**
   - Expanding `fq4` (`128 B/tile`) to `plain6` (`192 B/tile`) added `+50%` DRAM traffic on `down` while leaving `fq2`/`fq3` compute-bound, measuring **`28.09 ms/tok`** experts (slower than `26.38 ms/tok` packed). Kept the opt-in env switch for diagnostics; **not recommended for Inkling experts.**

---

## 6. Remaining Gaps to Targets & Next Bottlenecks

- **Qwen3.5-2B (`68.18 tok/s` vs `70–80 tok/s` target — `0.38 ms/tok` to `70 tok/s`):**
  - `deltanet = 4.74 ms/tok` (`~76 GB/s` on `plain6+plain8`) is the single largest remaining gap; fusing DeltaNet `q/k/v/z/b/a` activation prep and tightening `rec_token` will recover `~1.0–1.5 ms/tok` (`→ 73–76 tok/s`).
- **Inkling-2-Mini at 16K (`22.76 tok/s` plain vs `30+ tok/s` target; `20.13 tok/s` drafted vs `35–45 tok/s` target):**
  1. **Experts (`17.62 ms/tok` `Q4_K`, `26.38 ms/tok` native FITQ2):** `Q4_K` KLAY is already at `98.4 GB/s` (85% DRAM ceiling). Breaking below `12–14 ms/tok` without `Q4_K` requantisation requires a dedicated compact `3.5 bpw` Oryon assembly/SWAR kernel (cutting `fq2`/`fq3`/`fq4` unpack from `~53` to `~20` cycles/tile) or `Q3_K` expert caching (`~1,280 MB/tok` → `~12.5 ms/tok`).
  2. **Attention (`6.91–7.39 ms/tok` vs `3.15 ms/tok` DRAM ceiling):** Converting the 16-bit `256*SDOT + USDOT` score pass to opt-in 8-bit `SDOT` (halving score instructions) + 2-row K/V unrolling can recover another `~2.5 ms/tok`.
  3. **Dense projections (`10.35 ms/tok` `Q5_K`) & per-layer glue (`6.89 ms/tok`):** Fusing `mix + control + rms_norm + quant` across the 48 passes and testing `Q4_K` dense caches (`-1.5 ms/tok`, subject to KL gate) can recover `~3–4 ms/tok`.
  4. **DFlash2 `K=3` (`20.13 tok/s` at 17K):** At 50.2% acceptance (`2.50 tok/pass`), `m=4` verification touches ~2.8× more unique experts (`18.17 ms/tok`) than `m=1` (`17.62 ms/tok`), offsetting dense/attention amortization. Reaching `35–45 tok/s` drafted requires both faster expert execution and higher acceptance (`>65%`) or NPU-assisted `m=4` expert offload.

---

## 7. Reproduction Commands

```bash
# Build & zero-spill audit (Snapdragon X1-26-100)
export RUSTFLAGS="-C target-cpu=oryon-1"
cargo build --locked --release -p torc-model --bin misfit-server --bin misfit-run
python3 scripts/check-fitq2-spills.py target/release/misfit-server

# Qwen3.5-2B FITQ2 4.5 bpw (68.18 tok/s, 512 tok, byte-identical to lossless control)
MISFIT_FITQ2_EXPAND_MB=4096 MISFIT_NPU=0 \
MISFIT_LM_HEAD_RABITQ=1 MISFIT_LM_HEAD_RABITQ_RANK=128 \
MISFIT_LM_HEAD_RABITQ_BASIS=<qwen_pca128.f32> MISFIT_LM_HEAD_RABITQ_Z=8.5 MISFIT_LM_HEAD_RABITQ_K0=16 \
misfit-server <qwen35-2b-fitq2-4.5.torc> 8080 8 4096

# Inkling-2-Mini 3.5 bpw at 16K plain (22.76 tok/s, 512 tok, NPU on)
MISFIT_NPU=1 MISFIT_NPU_MAX_MB=1800 MISFIT_INK_DENSE_CACHE=q5_k MISFIT_INK_EXP_CACHE=q4_k \
MISFIT_INK_ATTN_FAST=1 MISFIT_LM_HEAD_RABITQ=1 MISFIT_LM_HEAD_RABITQ_RANK=128 \
MISFIT_LM_HEAD_RABITQ_BASIS=<ink_pca128.f32> MISFIT_LM_HEAD_RABITQ_Z=8.5 MISFIT_LM_HEAD_RABITQ_K0=16 \
misfit-server <inkling2-fitq2-3p5.torc> 8080 8 20480
```
