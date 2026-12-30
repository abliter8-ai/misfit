# CR-645 · MISFIT Snapdragon X: Decode Performance Engineering, Hardware Roofline, `plain6`, `LmHead2S`, and 3-Head `fattn`

- **Status:** Complete (Phase 1 decode campaign; further gains mapped to remaining bottlenecks)
- **Date:** 2026-12-30
- **Platform:** 2× 32 GiB Snapdragon X1-26-100 (8-core Oryon ARMv8.6 + Hexagon v73 NPU + dual-rail USB4 RDMA), Linux ARM64
- **Branch:** `perf/snap-inkling`
- **Verification Gate:** 6/6 `torc-kernels::quant::fitq2` tests (incl. `expand_to_plain6_all_12_codes_bit_exact`), `lm_head_2s_exact_matches_full_argmax`, `switches`, 82 ARM64 FITQ2 kernel symbols audited with **0 inner-loop spills**, matched 512-token generation workloads.

---

## 1. Measured Snapdragon X1-26-100 Hardware Ceilings

Measured directly on 8 Oryon cores (`oryon_roofline.c`, `gcc -O3 -march=armv8.6-a+i8mm+dotprod`):

| Metric | Measured Ceiling | Notes |
|---|---:|---|
| **LPDDR5X DRAM read (256–512 MiB, 8 cores)** | **`115.2 – 115.4 GB/s`** | `1` core `74.2 GB/s`, `4` cores `85.5`, `6` cores `103.7`, `7` cores `110.7`, `8` cores `115.2` |
| **L2 cache read (4–16 MiB, 8 cores)** | **`328.7 – 345.1 GB/s`** | Fits dense activations / small working sets |
| **SLC / L3 read (32–64 MiB, 8 cores)** | **`131.9 – 179.6 GB/s`** | `LmHead2S` `Q4_K` preview (`28–36 MiB`) sits near SLC boundary |
| **`usdot` peak compute (8 cores, L1)** | **`1,975.5 GOPS`** | ~2.0 TOPS int8 `M=1` |
| **`usmmla` peak compute (8 cores, L1)** | **`2,995.4 GOPS`** | ~3.0 TOPS int8 `M >= 2` |

---

## 2. `Qwen3.5-2B` FITQ2 4.5 bpw — Roofline, Bottlenecks, and Gains

### 2.1 Theoretical Ceiling vs Actual
- **Packed bytes read/token:** `1,182.4 MB` (`258.1` DeltaNet + `58.9` Attn + `483.0` FFN + `382.4` untied FITQ2 `output.weight`).
  - Hardware DRAM ceiling @ `115.2 GB/s`: **`10.26 ms/tok` (`97.4 tok/s`)**.
- **`plain6+plain8` body bytes read/token (excl. head):** `~1,090 MB` (`680 MB` `plain6` FFN + `~410 MB` `plain6/plain8` DeltaNet+Attn).
  - Hardware DRAM ceiling @ `115.2 GB/s`: **`9.46 ms/tok`** (`~12.0 ms/tok` = `83 tok/s` including `~2.5 ms` non-DRAM work).

### 2.2 Root Cause Diagnosed via Hardware `perf`
- **Packed FITQ2 (`38.96 tok/s`, `25.7 ms/tok`) was compute/instruction-bound at `4.22 IPC`** (`332.4B` instructions over 128 tokens = `~354` instructions per 16×16 tile): `77.0%` of cycles were in `usdot_m1_code` (`fq4p5` `27.8%`, `fq6` `19.1%`, `fq4` `16.4%`, `fq5` `9.3%`, `fq5p5` `4.5%`).
- **All codes `fq0p5..=fq4p5` (`CODE_IDX 0..=11`) have decoded values `<= 57`**, fitting 100% losslessly in **6 bits (`plain6`, `192 B/tile`, `25%` less DRAM than `plain8`)** with a direct zero-stack `usdot` kernel (`0` spills, `~80` instructions/tile).

### 2.3 Matched 512-Token Generation Progression (`misfit-server`, 8 Oryon Cores, `NPU=0`)

| Configuration | `dn=512` Decode | `ms/tok` | Peak RSS (`HWM`) | Fidelity / Parity |
|---|---:|---:|---:|---|
| Packed FITQ2 baseline (`usdot` M=1) | `38.96 tok/s` | `25.67 ms` | `1,926 MiB` | Control (`sha=71fdcbc42bf8`) |
| Lossless `plain8` (`MISFIT_FITQ2_EXPAND_PLAIN8=1`) | `46.36–48.07 tok/s` | `20.80 ms` | `3,860 MiB` | **0-bit exact** (`KL 0.000e0`) |
| **Lossless `plain6+plain8` (`MISFIT_FITQ2_EXPAND_MB=4096`)** | **`50.74 tok/s`** (`+30.2%`) | `19.71 ms` | `3,398 MiB` (`-462 MiB`) | **0-bit exact** (`KL 0.000e0`, `sha=71fdcbc42bf8` byte-identical!) |
| `plain6` + `LmHead2S` (`R=256`, `faf`, `k0=64`) 1st pass | `56.11 tok/s` (`+44.0%`) | `17.82 ms` | `3,488 MiB` | Approximate `faf` (1st diff at char 78) |
| **`plain6` + parallel top-K `LmHead2S` + 4-line prefetch + persistent scratch** | **`58.13 tok/s`** (**`+49.2%`**) | **`17.20 ms`** | `3,488 MiB` | Beats native `Q8_0` (`50.24 tok/s`) by `+15.7%` |

- **Rejected experiment:** Coarser FITQ2 `M=1` thread-pool chunking (`16` static chunks instead of `128`-row dynamic tasks) lost `-0.6 ms/tok` due to worse load-balancing across cores -> reverted.
- **Remaining gap to `70–80 tok/s` (`12.5–14.3 ms/tok` vs `17.20 ms/tok` = `~3.5 ms/tok`):**
  1. `LmHead2S` still costs `~1.98 ms/tok` (`x_par` `256×2048` f32 projection is single-threaded + `faf` fallback rate + scattered 128-row FITQ2 group evals). Parallelising `x_par` + a learned basis file can cut another `~1.2 ms/tok`.
  2. `plain6+plain8` transformer body runs at `~81 GB/s` vs `107.6 GB/s` achieved by `Q8_0` (`~2.2 ms/tok` gap — `pool` spin-wait `~1.5 ms`, `Fitq2A8` `0.5 ms`, `apply_output_epilogue` `0.5 ms`).
  3. Opt-in `Q4_K`/`Q5_K` KLAY repacking for Qwen3.5-2B (shrinking `1,090 MB -> ~793 MB`) would reach `~80+ tok/s` at `~1–3e-3` KL if lossy repacking is desired.

---

## 3. `Inkling-2-Mini` FITQ2 3.5 bpw at `16K` — Every Millisecond Accounted For

### 3.1 Bytes Read Per Token & Hardware Ceiling at `16K` (`16,030` tokens)
- `Q4_K` KLAY experts (`48 × 8 × 4.55 MB`): **`1,747 MB`** (`1,133 MB` native packed `3.5 bpw`)
- `Q5_K` KLAY dense (`48 × 17.5 MB`): **`840 MB`**
- `Q8` KV cache (`12` full-attn passes × `16K` + `36` SWA passes × `512`): **`432 MB`**
- `output.weight` (`Q8_0` full): **`492 MB`** -> with `LmHead2S` (`R=256`): **`28 MB`**
- **Total DRAM bytes/token (`Q4_K` KLAY + `LmHead2S`):** **`3,047 MB`** -> **Hardware DRAM ceiling @ `115.2 GB/s`: `26.45 ms/tok` (`37.8 tok/s`)** with zero non-DRAM overhead.

### 3.2 Key Root Causes Found & Fixed
1. **3-Head `fattn.rs` Bandwidth Bug (`-26.3%` to `-35%` 16K attention, 0-bit exact):** Inkling has `group = 3` (`24` Q heads / `8` KV heads), while `fattn.rs` `BATCHES` was `[8, 4, 2, 1]` (no `3`). Every single-token decode pass executed `step = 2` + `step = 1`, reading the entire `432 MB` 16K KV cache **twice per token (`864 MB`)**. Adding native `step = 3` (`scores_c::<3>`, `values_c::<3>`) cut `16K` decode attention from **`12.53 -> 9.23 ms/tok`** (`-3.30 ms/tok`, byte-identical output!).
2. **Exact 2-Stage `LmHead2S` on `Q8_0` Head (`-60.6%` head time):** Cut `embed, mixes and head` from **`4.36 -> 1.72 ms/tok`** (`1.34 ms/tok` at `23.1K`). Guarded to `m == 1` so `DFlash2` multi-token verification stays batched.
3. **Why `DFlash2` did not reach `35+ tok/s` on open-ended essay / 23K code summary:**
   - On `M = 4` (`K=3`) and `M = 8` (`K=7`), multiple draft tokens route to `~20–24` distinct experts per pass (increasing expert DRAM traffic per emitted token by `+25%` when acceptance is `~2.0` tokens/pass), and `slot_count = 12` (`4 × 3`) still splits into `8 + 4` in `fattn.rs` (2× KV reads).
   - On `TP=2` `DFlash2 K=7`, USB4 RDMA `all_reduce` consumed **`38.22 ms/tok`** (`output 25.13 ms` + `expert sums 13.09 ms`) due to the `thunderbolt_ibverbs` `~0.32 ms` sync floor and `88 MiB/s` multi-rail serialization ceiling.

### 3.3 Matched `16K` 512-Token Generation Summary (`pn=16,030`, `dn=512`, `NPU=1`, `0` Swap)

| Configuration (Single Box) | `dn=512` Decode | `ms/tok` | `embed/head` | `attention` | `experts` | `qkv+out` | `in+rtr+conv+sum` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Native FITQ2 experts + `Q5_K` dense | `15.95 tok/s` | `62.71 ms` | `4.28 ms` | `12.48 ms` | `28.65 ms` | `10.35 ms` | `6.52 ms` |
| `Q4_K` KLAY experts + `Q5_K` dense (baseline) | `19.16 tok/s` | `52.19 ms` | `4.36 ms` | `12.53 ms` | `17.71 ms` | `10.53 ms` | `6.65 ms` |
| **`Q4_K` KLAY + 3-head `fattn` + `LmHead2S`** | **`21.65 tok/s`** (**`+13.0%`**) | **`46.19 ms`** | **`1.72 ms`** | **`9.23 ms`** | `17.76 ms` | `10.44 ms` | `6.63 ms` |

- Also verified at **`23,145` prompt tokens** (realistic Rust code context): **`20.66 tok/s`** plain (`embed/head 1.34 ms`, `attention 11.82 ms`).
- **Next largest bottlenecks on Inkling 16K (to close `21.65 -> 35+ tok/s`):**
  1. **`experts` (`17.76 ms/tok`, `98.4 GB/s`):** Already at 85% of single-box DRAM ceiling on `Q4_K`; beating `17.76 ms` on 1 box requires either native `3.5 bpw` / `Q3_K` expert kernels running near `100 GB/s` (`1,133 MB -> ~11.3 ms/tok`, saving `6.4 ms/tok`) or higher-acceptance `DFlash2` on structured/coding prompts.
  2. **`attention` (`9.23 ms/tok` vs `3.75 ms` DRAM ceiling):** Still paying `504` page-partial `item()` calls + `combine()` reduction per pass (`fattn.rs`); a single-pass flat `sdot` int8 attention kernel supporting Inkling `Extras` (relative bias + sink) without page partials can recover another `~4–5 ms/tok`.
  3. **`inputs + router + conv` (`6.63 ms/tok`):** 48 passes of per-layer norm/mix/router barriers; fusing norms+quant and persistent scratch across `inkling.rs` can recover `~2–3 ms/tok`.
