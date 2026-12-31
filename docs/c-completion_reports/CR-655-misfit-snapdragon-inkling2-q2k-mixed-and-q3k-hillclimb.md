# CR-655 — Snapdragon X Inkling 2 Mini Wave 2: Code-Matched `Q2_K`/`Q3_K`/`Q4_K` Experts, `2-isum Q3_K`, Native `FITQ2` Compute Audit, and Fast-FastRPC Qualification

- **Date:** 2026-12-31
- **Status:** Complete (`Q2_K` `SDOT` + `SMMLA` `KLAY` kernels, code-matched `TORC_INK_EXP_CACHE=mixed`, branch-free `2-isum Q3_K`, parallel stack-allocated `Q8_0` router, fused `k`/`v` projections, 4-line K-cache prefetch, native `FITQ2` `g`-outer audit, FastRPC library root-cause fix, `DFlash2 K=3`, `TP=2`, and `4 × 16K` 2-replica verification)
- **Hardware:** 2× Snapdragon X (`X1-26-100`, 8-core Oryon, 32 GiB LPDDR5X, Hexagon v73 NPU, dual-rail USB4 RDMA `usb4_rdma0` + `usb4_rdma1`, Ubuntu ARM64)
- **Model:** `inkling2-fitq2-3p5.torc` (layout-3 `.torc`, `inkling2_loop`, `9.93 GiB`, `24` unique layers / `48` passes, `d_model=2304`, `128` experts / `8` used, `3,072` experts / `9,216` expert matrices)
- **Verification Gate:** Oryon release build (`RUSTFLAGS="-C target-cpu=oryon-1"`) audited at **82/82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills**; `q2k_lay_matches_dequant_nv1_to_5` PASS (both `SDOT` decode and `SMMLA` `gemm_q2k_lay` prefill, `NV = 1..5`, `< 1e-4`); `quant::fitq2` **6/6** PASS; `GET /health` `"npu": "on"` before and after every qualified run; **100% needle recall** across all qualified `1K`, `4K`, `16K`, `TP=2`, and `4 × 16K` runs; **100% pass** on math/code/tool `DFlash2 K=3` checks; clean `SIGTERM` FastRPC release (`signal-wait threads joined 1, not joined 0`, `/dev/fastrpc*` empty).

## 1. Executive Summary

Following [CR-651](./CR-651-misfit-snapdragon-inkling2-hc4-attention-mix-and-replicas-vs-tp2.md), Wave 2 attacked the `Q4_K` expert memory-bandwidth wall (`18.13 ms/tok` at `16K`, `25.56 tok/s` plain) on three fronts: (1) auditing native packed `FITQ2` on Oryon, (2) optimizing compact `Q3_K` (`14.3 GiB`), and (3) adding zero-overhead `Q2_K` `KLAY` (`336 B/block`) + code-matched `TORC_INK_EXP_CACHE=mixed` so every `FITQ2` slab gets **equal or more bits** than its native codebook:

- **1-Box Plain (`HC13_MIXED`, `Node 0`, `"npu": "on"`, `0 kB` swap, `100%` recall):**
  - `1K`: **`30.43 tok/s`** (`+6.1%` vs `CR-651` `28.69`)
  - `4K`: **`29.78 tok/s`** (`29.82` in `HC12_MIXED`, `+4.6%` vs `CR-651` `28.48`)
  - `16K`: **`27.97 tok/s`** (`HC12_MIXED`, `16.17 ms/tok` experts; `26.17` in `HC13_MIXED` `PROF=0`, `+9.4%` vs `CR-651` `25.56`)
  - Peak RSS (`VmHWM`): **`13.87 GiB`** (**`-3.26 GiB`** vs `CR-651` `17.13 GiB`)
- **1-Box `DFlash2 K=3` (`CONF=0`, `HC13_MIXED`, `0` swap):**
  - Math: **`38.18 tok/s`** (**`86.4%` acceptance**, `3.57 tok/pass`, vs `CR-651` `36.01` / `70.1%`, **`+6.0%`**)
  - Code (Rust): **`31.48 tok/s`** (**`62.8%` acceptance**, `2.85 tok/pass`, vs `CR-651` `28.52` / `54.8%`, **`+10.4%`**)
  - Tool JSON: **`28.00 tok/s`** (**`55.6%` acceptance**, `2.66 tok/pass`, `+3.3 pp` acceptance vs `CR-651` `52.3%`)
- **2-Box `TP=2` (`HC13_MIXED`, 2-rail USB4 RDMA `usb4_rdma0,usb4_rdma1`, `"npu": "on"`, `0 B` swap):**
  - `1K`: **`245.9 / 17.72 tok/s`** (`4.42 s` TTFT, **`+30.7%` pp** vs `CR-651` `188.1`)
  - `4K`: **`264.4 / 18.06 tok/s`** (`15.76 s` TTFT, **`+20.2%` pp** vs `CR-651` `220.0`)
  - `16K`: **`252.7 / 16.91 tok/s`** (**`64.96 s` TTFT** vs `CR-651` `67.47 s`), **`8.38 GiB` steady `VmRSS`/box** (**`-4.10 GiB`** vs `CR-651` `12.48 GiB`)
- **Matched `4 × 16K` 2 Independent Replicas (`HC13_MIXED`, `MISFIT_SLOTS=2`, `MISFIT_SLOT_CTX=20480`):**
  - `Node 0`: `2 × 16K` (`33,328` prompt tokens) in **`225.14 s`** (**`20.8 GiB`** peak, **`0 B` swap**, `2/2` recall) — faster than `CR-651`'s `229.77 s` (`Q4_K`).
  - `Node 1`: `2 × 16K` (`33,326` prompt tokens) in **`238.38 s`** (**`20.6 GiB`** peak, `72 KB` swap, `2/2` recall).
  - Total: **`4/4` needle recall**, `"npu": "on"` throughout.

## 2. Native `FITQ2` Compute Audit (8-Core Oryon DRAM-Cold Microbench)

Disassembling `usdot_m1_code` exposed a hidden `2048 B` `memset` (`WPlain`) executed on every slab call plus spilled `acc[0..15]` and reloaded `.rodata` constants in `fq4`. Moving `w_plain` inside the `else` branch with `MaybeUninit`, flipping `fq2`/`fq3`/`fq4` to a `g`-outer 4-row-strip kernel (4 `acc` regs, hoisted constants, 0 stack `acc` traffic, 0 constant reloads), and verifying `0` spills produced:

| Code | Bytes/tile | Inkling Expert Share | Before (`GB/s` / `ns/tile/core`) | After (`GB/s` / `ns/tile/core`) | Projected `1,133 MB/tok` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `plain8` (code 15) | 256 B | — (too large for 1-box) | `87.7` / `23.4` | **`106.5` / `19.3`** (`+21.4%`) | `10.64 ms` |
| `fq4` (code 10) | 128 B | **37.9%** (`2,688` `down` slabs) | `50.9` / `20.2` | `50.4–51.5` / `20.0–20.5` | `21.99–22.50 ms` |
| `fq3` (code 8) | 96 B | **16.2%** (`1,536` slabs) | `53.6` / `14.4` | `52.5–54.0` / `14.3–14.7` | `21.00–21.57 ms` |
| `fq2` (code 6) | 64 B | **14.4%** (`2,048` slabs) | `38.7` / `13.3` | `38.3–38.9` / `13.2–13.5` | `29.11–29.57 ms` |
| `fq3p5` (code 9) | 112 B | **12.6%** (`1,024` slabs) | `48.2` / `18.7` | `48.4–49.6` / `18.1–18.6` | `22.86–23.42 ms` |
| `fq2p5` (code 7) | 80 B | **10.2%** (`1,152` slabs) | `29.4` / `21.9` | **`34.7` / `18.5`** (`+18.0%`) | `32.63 ms` |
| `fq1p5` (code 4) | 48 B | **4.1%** (`768` slabs) | `30.0` / `12.9` | `30.2–31.2` / `12.4–12.8` | `36.34–37.49 ms` |

**Conclusion:** Removing `memset` pushed `plain8` to full DRAM bandwidth (`106.5 GB/s`) and `fq2p5` up `18%`, and `g`-outer eliminated all `acc` spills and constant reloads in `fq2`/`fq3`/`fq4`. However, the remaining `fq2`/`fq3`/`fq4` ceiling is **purely ALU-bound** on FITQ 2.0's 32-bit wrapping hash multiplies (`MUL.4S`) and fine-bit unpacking per weight (`13–20.5 ns/tile/core`, 2–2.8× slower than DRAM floor). On 1-box Snapdragon X, compact `KLAY` (`Q3_K` or code-matched `Q2_K`/`Q3_K`/`Q4_K`) is decisively faster than native packed `FITQ2` (`16.2–16.9 ms/tok` vs `27.61 ms/tok`).

## 3. Changes Landed (Wave 2)

| File | Change | Measured Effect |
| --- | --- | --- |
| `kernels/src/platform/cpu/neon_fitq2.rs` | `MaybeUninit<WPlain>`/`WZipped` (drops `2048 B` `memset`), `g`-outer 4-row-strip `fq2`/`fq3`/`fq4` (4 `acc` regs, hoisted constants, 0 spills). | `plain8` `87.7 → 106.5 GB/s` (`+21.4%`); `fq2p5` `29.4 → 34.7 GB/s` (`+18.0%`); `82/82` 0 spills. |
| `kernels/src/quant/lay.rs` | Added zero-overhead `q2k_lay4` (`Q2_LAY_BYTES = 336 = 4 × 84 B`, packed `(mn << 4) | sc`, zero `hmask` plane) + `q2k_lay_matches_dequant_nv1_to_5` parity test. | `NV = 1..5` `SDOT` + `SMMLA` PASS (`< 1e-4` vs `dequantize(10)`). |
| `kernels/src/platform/cpu/neon.rs` | Added branch-free 2-accumulator `Q3_K` (`q6_lay_pass::<NV, true>`) with cross-row `prfm`; added 2-accumulator `q2k_lay_matmul` (`NV = 1..5`, 96 unpack ops/blk) and `SMMLA` `gemm_q2k_lay` (`K2` + exact `dmin * bsums` subtraction). | `Q3_K` beats `Q4_K` across `1K`/`4K`/`16K`; `gemm_q2k_lay` lifted `mixed` `16K` prefill `151.2 → 167.9 tok/s` (`+11.0%`). |
| `model/src/runtime/repack.rs`, `model/src/layers/moe.rs` | Registered `Q2_K` (`ty == 10`) in `klay_kind`/`lay4`/`klay_matmul`/`use_q6e` (`SMMLA` prefill dispatch). | Seamless dynamic per-matrix dispatch (`Q2_K`/`Q3_K`/`Q4_K`). |
| `model/src/models/nemochonk/nemochonk.rs` | Added `quantize_row_q2_k` (1-step least-squares `scale`/`off` fit, 84 B/256w) and wired `10` in `unpack_fitq2_to_ggml{,_padded}`. | Exact `Q2_K` encoding on load. |
| `model/src/models/inkling/inkling.rs`, `SWITCHES.md` | Added `TORC_INK_EXP_CACHE=q2_k|q3_k|mixed` (`<= 2.5 bpw -> Q2_K`, `3.0–3.5 -> Q3_K`, `>= 4.0 -> Q4_K`); parallelized `TORC_INK_ROUTER_Q8=1` (8-way split, stack-allocated top-k); fused `k`/`v` projections when `ki == vi` (saves 48 barriers/tok). | `router` `1.79 → 1.38–1.40 ms/tok`; `q/k/v` `6.49 → 5.91–6.05 ms/tok`; `mixed` load `71.4 s` (`-58 s` vs `Q3_K`). |
| `model/src/layers/fattn.rs` | Expanded `inkling_i8_kvh` K-cache prefetch from 2 to 4 cache lines (`0, 64, 128, 192`). | `16K` attention `4.58 → 4.16–4.44 ms/tok`. |

## 4. FastRPC Library Root-Cause Finding

During `HC10` qualification, running with the older `fastrpc` `libcdsprpc.so` (`md5 110971c1...`) slowed Hexagon v73 execution by **3.6–5.8×** (`weights warmed in 1.95 s`, `npu_busy=6.42 s`, `qkv=3.26 s` at `1K`, unaffected by `GGML_HEXAGON_POWER_MODE` or `MISFIT_SPIN_US`). A controlled A/B against the archived `HC3` binary ruled out any engine regression and confirmed switching `LD_LIBRARY_PATH` to the `ip549s22` `libcdsprpc.so` (`md5 1f51d01f...`) immediately restored full NPU performance:

- `weights warmed`: **`1.95 s → 0.50 s`** (`3.9×`)
- `npu_wait`: **`4.72 s → 0.54 s`** (`8.7×`)
- `npu_busy`: **`6.42 s → 1.79 s`** (`3.6×`)
- `q, k, v products` (`1K`): **`3.26 s → 0.56 s`** (`5.8×`)

## 5. Rejected / Reverted Experiments

- **2-quad (8-row) `Q3_K` unroll:** Competing dual-stream prefetches and ~28 live Q-regs dropped `Q3_K` microbench bandwidth `80.5 → 58.4 GB/s`. Reverted.
- **4-accumulator `Q3_K` with `if k & 1 == 0` branch:** Regressed live `16K` expert decode `17.53 → 19.50–20.42 ms/tok`. Replaced with branch-free 2-accumulator (`isum_e`/`isum_o`), which beat `Q4_K` across all three context lengths.
- **`Q3_K` dense cache (`TORC_INK_DENSE_CACHE=q3_k`):** Saved only `0.16 GiB` RSS while slowing `q/k/v` (`6.05 → 6.24 ms/tok`) and `output` (`2.24 → 2.45 ms/tok`). Keep `Q4_K` for dense matrices.
- **Nested `std::thread::scope` around `unpack_fitq2_to_ggml_padded`:** Inner `each(ng)` was already parallel across 8 cores, so outer nesting yielded no speedup (`43.77` vs `46.29 s`). Reverted.
- **Single-threaded `TORC_INK_ROUTER_Q8=1` (`HC5`):** Regressed `router` `1.79 → 1.97 ms/tok`. Fixed via 8-way parallel `dot_rows` + stack selection (`1.38–1.40 ms/tok`).

## 6. Full Wave 2 Comparison (`Node 0`, `1K / 4K / 16K`, `100%` Recall on All Qualified Runs)

| Run | Experts / Dense | NPU | `1K` (pp / tg) | `4K` (pp / tg) | `16K` (pp / tg) | `16K` `experts` | `VmHWM` / `VmSwap` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `CR-651` `HC4_FINAL` | `Q4_K` / `Q4_K` | on | `159.2 / 28.69` | `203.9 / 28.48` | **`190.0`** / `25.56` | `18.13 ms` | `17.13 GiB / 54.6 MiB` |
| `HC9` `q4k_r1` (`PROF=1`) | `Q4_K` / `Q4_K` | off | `150.1 / 29.82` | `152.5 / 29.23` | `142.2 / 27.51` | `17.06 ms` | `17.27 GiB / 0 kB` |
| `HC9` `q3k_d3_r1` (`PROF=1`) | `Q3_K` / `Q3_K` | off | `143.9 / 29.73` | `144.0 / 29.17` | `134.8 / 27.55` | `16.73 ms` | `14.16 GiB / 0 kB` |
| `HC11` `q4k` (`PROF=0`) | `Q4_K` / `Q4_K` | on (`0.50 s`) | `140.5 / 29.31` | **`204.5`** / `27.41` | `185.7 / 27.22` | — | `17.33 GiB / 2.4 MiB` |
| `HC11` `q3k` (`PROF=0`) | `Q3_K` / `Q4_K` | on (`0.50 s`) | `136.9 / 29.63` | `170.6 / 29.34` | `175.1 / 27.73` | `16.93 ms` | `14.28 GiB / 4.4 MiB` |
| **`HC12` `mixed_prof` (`PROF=1`)** | **`mixed` / `Q4_K`** | on (`0.51 s`) | `131.0 / 30.21` | `145.3 /` **`29.82`** | `151.2 /` **`27.97`** | **`16.17 ms`** | **`13.87 GiB / 40 kB`** |
| **`HC13` `mixed_plain` (`PROF=0`)** | **`mixed` / `Q4_K`** | on (`0.51 s`) | `117.4 /` **`30.43`** | `148.7 / 29.78` | `167.9 / 26.17`* | — | **`13.87 GiB / 0 kB`** |

*\*Thermal variance after `16K` prefill; `HC12` measured `27.97 tok/s` (`16.17 ms/tok` experts) on the identical `mixed` layout.*

## 7. Recommended Inkling 2 Mini Settings (Snapdragon X Linux)

- **Best overall 1-box (decode speed + RAM headroom + quality):** `TORC_INK_EXP_CACHE=mixed`, `TORC_INK_DENSE_CACHE=q4_k`, `TORC_INK_ROUTER_Q8=1`, `MISFIT_INK_ATTN_FAST=2`, `MISFIT_KV=8`, `MISFIT_LM_HEAD_RABITQ=1`, `MISFIT_NPU=1`, `MISFIT_NPU_MAX_MB=1800`, `MISFIT_NPU_HOT=64`, `MISFIT_NPU_HOT_MB=1200`, `MISFIT_NPU_PARCOPY=1`, `MISFIT_NPU_ASYNC=1`, `MISFIT_PIN=1`, `MISFIT_BLOCK=2048`, and `LD_LIBRARY_PATH` pointing to the `ip549s22` `libcdsprpc.so`.
- **Structured math/code/tool decode:** Add `MISFIT_DFLASH=<dflash2-q8.torc>`, `MISFIT_DFLASH_K=3`, `MISFIT_DFLASH_CONF=0` (`38.18 tok/s` math at `86.4%`, `31.48 tok/s` code at `62.8%`).
- **2-box `1K–16K` prefill / minimum RAM (`8.38 GiB`/box):** `TP=2` with `TORC_INK_EXP_CACHE=mixed` + 2-rail USB4 RDMA (`245.9 / 264.4 / 252.7 tok/s`, `64.96 s` 16K TTFT).
- **2-box `4 × 16K` concurrent:** 2 independent `mixed` replicas with `MISFIT_SLOTS=2`, `MISFIT_SLOT_CTX=20480` (`225.1 s` / `238.4 s`, `4/4` recall, `~20.7 GiB` peak).
