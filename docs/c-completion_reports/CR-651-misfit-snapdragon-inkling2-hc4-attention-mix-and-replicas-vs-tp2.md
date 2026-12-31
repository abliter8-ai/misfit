# CR-651 · MISFIT Snapdragon X: `Inkling 2 Mini` (`FITQ2 3.5 bpw`) Attention, Depth-Mix, `DFlash2`, and `TP=2` vs 2-Replica Showdown

- **Status:** Complete (register-zipped `i8mm` attention, zero-`Partials` single-pass prefill, parallel decode router, single-sweep MoE, fused zero-`st` NEON depth-mix, `DFlash2 K=3` structured evaluation, dual-rail USB4 RDMA `TP=2`, and matched `4 × 16K` 2-replica vs `TP=2` comparison)
- **Date:** 2026-12-31
- **Platform:** `1–2 ×` 32 GB Snapdragon X `X1-26-100` Linux ARM64 (`Node 0` and `Node 1`, 8× Oryon @ 2.96 GHz, Hexagon v73 NPU, Ubuntu ARM64 `7.3.6-omarchy-usb4`, dual-rail native USB4 RDMA `usb4_rdma0,usb4_rdma1`)
- **Model:** `inkling2-fitq2-3p5.torc` (layout-3 `.torc`, `inkling2_loop`, `9.93 GiB`, `24` unique layers / `48` passes, `d_model=2304`, `128` experts / `8` used, `n_head=24`, `n_head_kv=8`, `head_dim=128`, `sliding_window=1024`, `vocab=201024` / `200058` unpadded)
- **Drafter:** `inkling2-mini-dflash2-incoai-q8.torc` (`0.50 GiB`, 5 layers `Q8_0`, block `8`, `win=2048`, taps `[5, 23, 41, 48]`)
- **Verification Gate:** Oryon release build (`RUSTFLAGS="-C target-cpu=oryon-1"`) audited at **82/82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills**; ARM64 unit tests (`inkling_i8_fast_matches_exact_full_and_ring`, `inkling_prefill_i8_matches_exact_full_and_ring`, `models::inkling::inkling::tests` 5/5) PASS; local `tests/switches.rs` PASS; `GET /health` `"npu": "on"`; **100% needle recall** across all `HC1`–`HC4`, `TP=2`, and 2-replica runs; zero RDMA traffic on Wi-Fi; clean `SIGTERM` FastRPC release on both nodes.

---

## 1. Executive Summary

Following up on [CR-643](./CR-643-misfit-snapdragon-inkling2-fitq2-tp2-and-slots.md) and [CR-646](./CR-646-misfit-snapdragon-split-rabitq-inkling-attn-and-decode.md), four focused kernel changes (`HC1`–`HC4`) pushed **1-box Inkling 2 Mini** past **`203.9 tok/s` prefill at 4K** and **`28.69 tok/s` plain decode** (or **`36.22 tok/s` `DFlash2 K=3` math**), pushed **2-box `TP=2` prefill** to **`252.4 tok/s` at 16K (`67.47 s` TTFT, `12.48 GiB`/box, `0` swap)**, and settled the **2-box `4 × 16K` serving topology** cleanly:

- **1-box `HC4_FINAL` (`Q4_K` dense, `B=2048`, `MISFIT_INK_ATTN_FAST=2`, `MISFIT_NPU=1`, `MISFIT_LM_HEAD_RABITQ=1`):**
  - `1K`: **`159.2 / 28.69 tok/s`** (`6.50 s` TTFT, **`+22.8%` pp / `+44.1%` tg** vs baseline `129.6 / 19.91`)
  - `4K`: **`203.9 / 28.48 tok/s`** (`20.52 s` TTFT, **`+43.1%` pp / `+32.7%` tg** vs baseline `142.5 / 21.46`)
  - `16K`: **`190.0 / 25.56 tok/s`** (**`89.63 s` TTFT**, **`+60.5%` pp / `+30.5%` tg** vs baseline `118.4 / 19.59`, **`-54.17 s` TTFT**)
  - Note: a single 1-box `HC4_FINAL` run already **beats historical [CR-643](./CR-643-misfit-snapdragon-inkling2-fitq2-tp2-and-slots.md) 2-box `TP=2`** (`175.3 / 12.70`) at `4K` and `16K` prefill with **2× the plain decode rate**.
- **1-box `DFlash2 K=3` (`CONF=0`, `HC4_FINAL`):**
  - `Q4_K` dense: Math **`36.01 tok/s`** (`70.1%`, `3.10 tok/pass`) · Code **`28.52 tok/s`** (`54.8%`, `2.63 tok/pass`) · Tool JSON **`28.61 tok/s`** (`52.3%`, `2.57 tok/pass`)
  - `Q5_K` dense: Math **`36.22 tok/s`** (`73.9%`, `3.19 tok/pass`) · Code **`28.56 tok/s`** (`57.4%`, `2.72 tok/pass`) · Tool JSON **`28.36 tok/s`** (`54.0%`, `2.60 tok/pass`)
- **2-box `TP=2` (`HC3_INK Q4_K`, `B=1024`, dual-rail USB4 RDMA + dual Hexagon v73 NPUs, `0 kB` swap):**
  - `1K`: **`188.1 / 18.80 tok/s`** (`5.50 s` TTFT, `+37.7%` tg vs `CR-643` `13.65`)
  - `4K`: **`220.0 / 18.65 tok/s`** (`19.02 s` TTFT, `+19.8%` pp / `+39.1%` tg vs `CR-643` `183.6 / 13.41`)
  - `16K`: **`252.4 / 18.08 tok/s`** (**`67.47 s` TTFT**, **`+44.0%` pp / `+42.4%` tg** vs `CR-643` `175.3 / 12.70`, **`12.48 GiB`/box**, `0` swap)
- **Matched `4 × 16K` concurrent (`71,622` prompt tokens, `128-tok` budget, `4/4` needle recall):**
  - Historical baseline: `443.21 s`
  - **`TP=2` `HC3_INK Q4_K` (`SLOTS=4`):** **`299.41 s`** (`-32.4%`, `12.48 GiB`/box, `0 kB` swap, `agg_tg=26.38 tok/s`)
  - **2 independent replicas `HC3_INK Q4_K` (`SLOTS=2` each, `B=2048`):** **`229.77 s`** (**`-48.2%`, `1.30×` faster than `TP=2`**, `18.69 GiB`/box, `196 kB` swap, `agg_tg=31.21 tok/s`, worst-case TTFT `220.69 s` vs `286.51 s`)

### Topology Decision Matrix

| Workload | Winner | Why |
| --- | --- | --- |
| Single-user plain decode | **1-box `HC4_FINAL` (`Q4_K`)** | `28.69` / `28.48` / `25.56 tok/s` (`1.4–1.5×` faster than `TP=2`). |
| Single-user `16K+` prefill or tight RAM | **2-box `TP=2` (`Q4_K`)** | **`252.4 tok/s`** (`67.47 s` TTFT), **`12.48 GiB`/box** (`0` swap), headroom for `4 × 32K`. |
| Multi-user `4 × 16K` across 2 boxes | **2 independent replicas** | **`229.77 s` (`1.30×` faster than `TP=2`)**, `-65.8 s` worst-case TTFT, `31.21` vs `26.38 agg_tg`. |
| Structured math/code/tool (single user) | **1-box `Q5_K` or `Q4_K` + `DFlash2 K=3`** | Tied on speed (`36.0–36.2` math, `28.4–28.6` code/tool); `Q5_K` raises draft acceptance `+1.7–3.8%`. |

---

## 2. Engineering Changes

| Step | Files | What Changed |
| --- | --- | --- |
| **`HC1_INK`** | `model/src/layers/fattn.rs`, `SWITCHES.md` | Added `TORC_INK_ATTN_FAST=0\|1\|2`. Upgraded `inkling_i8_kvh<NS, Q8>` from scalar-`vaddvq` `SDOT+USDOT` + scalar `expf()` + 8-pass FP32 `V` widening to register-zipped `smmla`/`usmmla` with NEON `exp2_quartic4` (`=1`, exact 16-bit Q, `3.49e-6` max rel err) and `exp2_cubic4` + `-18.0`-nat block skip + single-pass `pack_v8_sparse` (`=2`, opt-in 8-bit Q). |
| **`HC2_INK`** | `model/src/layers/fattn.rs` | Added zero-`Partials` single-pass prefill kernel `flash_prefill_inkling_tile<Q8>` / `run_prefill_inkling_i8_impl` (`G=3`, `HD=128`, `n >= 16`, full & `1024`-window ring wrap-around, biases + sinks, `TILE_K=128`, `BT=4`, `Q_STRIDE=1024`). Cut `16K` prefill attention **`63.25 s → 21.68 s` (`2.92×`)**. |
| **`HC3_INK`** | `model/src/models/inkling/inkling.rs` | Parallelized `sgemm_nt_f32` across output columns (`NT=16`, `par_for_token`) when `m == 1 && n >= 32` (fixes single-threaded `128 × 2304` decode router across 48 passes); collapsed `n == 1` `exp_cache` MoE to a single-sweep 1-barrier loop keeping `g`/`u`/`row`/`hq` L1-hot per expert; hoisted `vnorm_tmp` to stack and skipped `each(n)` barrier for `n == 1` sigmoid gating. |
| **`HC4_INK`** | `model/src/models/inkling/inkling.rs` | Replaced `mix()`'s normalized intermediate buffer (`st`, up to `450 KiB`/thread) and scalar `f64` `rms()` loop with single-pass NEON `sq_and_dots_1` / `sq_and_dots_3` (`float64x2_t` `vfmaq_f64` + `float32x4_t` `vfmaq_f32`), direct weighted accumulation over `blocks`/`cur` (single sweep for `nq=3`), and single-thread fast path for `n == 1`. Cut `inputs` **`3.32 → 2.95 ms/tok` (`-11.1%`)** and **`7.71 → 7.00 s` (`-9.2%`)** at `16K` (plus `router` `2.28 → 1.90 ms/tok` in the `PROF=1` run). |

*Note on `fattn.rs` sync catch:* The initial `HC4` build ran against a stale remote `fattn.rs` checkout, immediately exposing `attn` regressing `21.09 s → 61.61 s` while `inputs` still dropped `-11.1%`. Syncing `fattn.rs` and `SWITCHES.md` restored the `21 s` prefill path and produced the `HC4_FINAL` numbers below.

---

## 3. Full Progression (`1-Box` and `2-Box`, `1K / 4K / 16K`)

Base 1-box settings: `MISFIT_NPU=1`, `MISFIT_NPU_MAX_MB=1800` (`120` dense + `273` hot experts = `1,797 MiB`), `MISFIT_NPU_HOT=64`, `MISFIT_NPU_HOT_MB=1200`, `MISFIT_NPU_PARCOPY=1`, `MISFIT_NPU_ASYNC=1`, `GGML_HEXAGON_POWER_MODE=burst` (`GGML_HEXAGON_MBUF` unset), `MISFIT_KV=8`, `MISFIT_LM_HEAD_RABITQ=1` (`w-svd R=128`, `0` fallbacks), `MISFIT_PIN=1`, `enable_thinking=false`, greedy `temperature=0`, `max_tokens=200`. Every `HC1`–`HC4_FINAL` run passed **100% needle recall**.

| Configuration | 1K (pp / tg) | 4K (pp / tg) | 16K (pp / tg) | 16K TTFT | Peak RSS (`VmHWM`) | `VmSwap` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native FITQ2 (no `Q4_K` exp cache) | 114.7 / 22.45 | 132.0 / 21.56 | 110.2 / 18.34 | 154.6 s | — | — |
| `BASE_KLAY` (`Q5_K/Q4_K`, `B=1024`) | 129.6 / 19.91 | 142.5 / 21.46 | 118.4 / 19.59 | 143.80 s | 17.61 GiB | 1.62 MB |
| `HC1_INK` `FAST=1` (`Q5_K/Q4_K`, exact 16-bit Q) | 125.1 / 20.90 | 114.9 / 21.41 | 109.0 / 19.25 | — | — | — |
| `HC1_INK` `FAST=2` (`Q5_K/Q4_K`, 8-bit `smmla`) | 118.8 / 21.46 | 127.4 / 24.27 | 115.0 / 22.33 | — | — | 0 kB |
| `HC2_INK` `Q5_K` (`+` zero-`Partials` prefill, `B=1024`) | 131.1 / 23.76 | 185.7 / 23.07 | 163.3 / 23.14 | 104.27 s | — | — |
| `HC2_INK` `Q4_K` (`Q4_K` dense, `B=1024`) | 144.8 / 24.71 | 168.8 / 24.30 | 171.5 / 24.66 | 99.32 s | 16.37 GiB | — |
| `HC3_INK` `Q5_K` (`+` 8c router + 1-sweep MoE, `B=1024`) | 136.1 / 27.32 | 192.4 / 24.35 | 184.4 / 24.04 | 92.36 s | — | — |
| `HC3_INK` `Q4_K` (`B=2048`) | 137.3 / 28.65 | 194.5 / 28.16 | 188.1 / 25.09 | 90.53 s | 17.19 GiB | 0 kB |
| `HC3_INK` `Q4_K` Tri-Engine (Adreno autotune off) | — | — | 185.1 / 24.82 | — | — | — |
| **`HC4_FINAL` `Q4_K` (`+` fused NEON `mix()`, `B=2048`)** | **159.2 / 28.69** | **203.9 / 28.48** | **190.0 / 25.56** | **89.63 s** | 17.13 GiB | 54.6 MiB* |
| **`TP=2` `HC3_INK` `Q4_K` (`B=1024`, 2-rail RDMA + 2× NPU)** | **188.1 / 18.80** | **220.0 / 18.65** | **252.4 / 18.08** | **67.47 s** | **12.47 / 12.42 GiB** | **0 kB** |

*\*Minor transient THP/page reclaim (`55,948 kB`, `0.17%` of 32 GiB RAM) during `Q4_K` cache load; `HC3_INK` `Q4_K` and both `TP=2` ranks measured `0 kB` swap.*

### `HC3_INK` vs `HC4` `16K` Profile Note

- `HC3_INK` `Q4_K` (`B=2048`, `90.53 s` prefill, `39.86 ms/tok` decode):
  - Prefill: `experts=38.23 s`, `attn=21.09 s`, `inputs=7.71 s`, `qkv=7.25 s`, `conv=5.21 s`, `router=4.26 s`, `out=2.91 s`, `sum=2.37 s` (`npu_wait=6.45 s`, `npu_busy=21.50 s`).
  - Decode (`39.86 ms/tok`): `experts=18.13`, `q/k/v=6.49`, `attn=4.58`, `inputs=3.32`, `output=2.39`, `router=2.28`, `embed/mix/head=1.10`, `conv/clips=0.93`, `sum=0.22`.
- `HC4` `mix()` fusion delta (measured before syncing `fattn.rs`, hence `attn` excluded): `inputs` dropped **`7.71 → 7.00 s` (`-9.2%`)** prefill and **`3.32 → 2.95 ms/tok` (`-11.1%`)** decode; `router` dropped **`4.26 → 3.54 s`** and **`2.28 → 1.90 ms/tok`**.

---

## 4. `DFlash2 K=3` Evaluation (`CONF=0`, `inkling2-mini-dflash2-incoai-q8.torc`)

| Build / Dense Cache | Workload | `pn / np` | `pp` (tok/s) | `tg` (tok/s) | Acceptance | `tok/pass` | `draft / verify` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `HC2_INK` `Q5_K` | `1K / 4K / 16K` prose | — | 142.1 / 160.8 / 167.2 | 24.02 / 23.90 / 22.63 | 51.3 / 54.0 / 55.4% | — | `14.49 / 101.92` (`16K`) |
| `HC2_INK` `Q4_K` | `1K / 4K / 16K` prose | — | 141.2 / 174.5 / 160.7 | 24.35 / 24.43 / 18.53 | 46.2 / 48.5 / 49.4% | — | `— / 115.06` (`16K`) |
| **`HC4_FINAL` `Q4_K`** | Math | `69 / 240` | 97.4 | **36.01** | 70.1% (`162/231`) | 3.10 | `10.25 / 75.60` |
| **`HC4_FINAL` `Q4_K`** | Code (Rust) | `72 / 240` | 102.8 | **28.52** | 54.8% (`148/270`) | 2.63 | `10.35 / 81.38` |
| **`HC4_FINAL` `Q4_K`** | Tool JSON | `87 / 240` | 116.8 | **28.61** | 52.3% (`146/279`) | 2.57 | `10.31 / 79.16` |
| **`HC4_FINAL` `Q5_K`** | Math | `69 / 240` | 96.4 | **36.22** | **73.9%** (`164/222`) | **3.19** | `10.00 / 77.65` |
| **`HC4_FINAL` `Q5_K`** | Code (Rust) | `72 / 240` | 102.3 | **28.56** | **57.4%** (`151/263`) | **2.72** | `10.41 / 84.32` |
| **`HC4_FINAL` `Q5_K`** | Tool JSON | `87 / 240` | 116.0 | **28.36** | **54.0%** (`147/272`) | **2.60** | `10.04 / 81.24` |

`Q5_K` dense yields `+1.7–3.8%` higher `DFlash2` draft acceptance on structured outputs, offsetting its slightly heavier verify pass so `Q4_K` and `Q5_K` tie on drafted speed. For plain single-stream prose, `Q4_K` dense wins.

---

## 5. Matched `4 × 16K` Showdown: `TP=2` vs 2 Independent Replicas

Identical 4-request workload (`pn=[17906, 17905, 17905, 17906]`, `71,622` total prompt tokens, `max_tokens=128`, `enable_thinking=false`, `temperature=0`). All 8 completed requests achieved **100% needle recall**.

| Topology | `wall` | `ttft` (4 reqs, s) | `tg` (4 reqs, tok/s) | `agg_tg` | Peak RSS / box | `VmSwap` / box |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| Historical `CR-643` | `443.21 s` | — | — | — | — | — |
| `TP=2` `HC3_INK Q4_K` (`SLOTS=4`, `SLOT_CTX=20480`, `B=1024`) | `299.41 s` (`-32.4%`) | `[76.18, 284.17, 281.82, 286.51]` | `[0.57, 8.47, 7.32, 10.02]` | `26.38 tok/s` | **`12.48 / 12.43 GiB`** | **`0 kB`** |
| **2 Replicas `HC3_INK Q4_K` (`SLOTS=2` each, `SLOT_CTX=20480`, `B=2048`)** | **`229.77 s` (`-48.2%`)** | **`[202.33, 101.25, 109.41, 220.69]`** | `[14.57, 1.17, 1.07, 14.40]` | **`31.21 tok/s`** | `18.69 GiB` | `196 kB` (`0.001%`) |

- **Why 2 replicas won by `69.64 s` (`1.30×`):** Each replica prefills 2 requests in parallel (`101–109 s` first wave, `202–221 s` second wave), while `TP=2` serializes all 4 prefills through one shared engine (`~76 s × 4`).
- **Transport hygiene:** Wi-Fi delta over the entire `8m47s` `TP=2` run was `1.29 MB RX / 0.67 MB TX` (SSH/background only — zero RDMA data on Wi-Fi).
- **Operational note (`Node 1` `systemd` linger):** `Node 1` had `Linger=no`, which caused `systemd --user` to stop Rank 1 (`SIGTERM`) ~10 s after non-interactive SSH disconnected (producing clean `fastrpc_apps_user_deinit done` logs immediately after `dspqueue_create`). Holding the SSH session open with `systemd-run --user --wait` (or enabling `loginctl enable-linger` on persistent deployments) resolves this completely. Note also `pgrep -x misfit-server-hc3` fails on Linux because process names truncate at 15 characters; use `pgrep -f` when inspecting renamed binaries.

---

## 6. Rejected / Deferred Findings

- **Adreno X1-45 Tri-Engine on Inkling `16K`:** Autotune kept Adreno disabled (`share 0: measured too slow for this model and layout earlier`, `185.1 / 24.82` vs `188.1 / 25.09` CPU+NPU). Keep Adreno off for Inkling on X1-45.
- **`HC2_INK` `Q4_K` + `DFlash2` on `16K` prose:** Dropped to `18.53 tok/s` (`49.4%` acceptance, `115.06 ms` verify) vs `24.66 tok/s` plain. Keep `DFlash2 K=3` opt-in for structured math/code/tool workloads, not generic long prose.
- **Unprivileged `ulimit -l` under non-interactive SSH:** Fails with `Operation not permitted` (defaults to `8192 KiB`), breaking `ibv_reg_mr` with `ENOMEM`. Always launch RDMA ranks with `systemd-run --user -p LimitMEMLOCK=infinity -p KillSignal=SIGTERM -p SendSIGKILL=no -p TimeoutStopSec=45`.

---

## 7. Recommended Launch Recipes

All Snapdragon Linux runs must use an unprivileged user in group `fastrpc`, leave `GGML_HEXAGON_MBUF` unset (Linux default `256,256`), verify `fuser -v /dev/fastrpc*` is empty before launch, and stop with `SIGTERM` only.

- **1-Box Plain (`Q4_K` dense, `28.7 / 28.5 / 25.6 tok/s`):**
  ```sh
  systemd-run --user --unit=misfit-ink -p LimitMEMLOCK=infinity -p KillSignal=SIGTERM -p SendSIGKILL=no -p TimeoutStopSec=45 \
    -E LD_LIBRARY_PATH=<fastrpc-lib>:<npu-lib-dir> \
    -E MISFIT_NPU=1 -E MISFIT_NPU_DIR=<npu-lib-dir> -E MISFIT_NPU_MAX_MB=1800 -E GGML_HEXAGON_POWER_MODE=burst \
    -E MISFIT_NPU_HOT=64 -E MISFIT_NPU_HOT_MB=1200 -E MISFIT_NPU_PARCOPY=1 -E MISFIT_NPU_ASYNC=1 \
    -E MISFIT_BLOCK=2048 -E MISFIT_DECODE_THREADS=8 -E MISFIT_KV=8 -E MISFIT_INK_ATTN_FAST=2 \
    -E MISFIT_INK_DENSE_CACHE=q4_k -E MISFIT_INK_EXP_CACHE=q4_k -E MISFIT_LM_HEAD_RABITQ=1 -E MISFIT_PIN=1 -E MISFIT_WARM=wait \
    misfit-server <model-dir>/inkling2-fitq2-3p5.torc 8080 8 24576
  ```
- **1-Box Structured Drafting (`Q5_K` dense + `DFlash2 K=3`, `36.2` math / `28.6` code / `28.4` tool):** Add `-E MISFIT_INK_DENSE_CACHE=q5_k -E MISFIT_DFLASH=<model-dir>/inkling2-mini-dflash2-incoai-q8.torc -E MISFIT_DFLASH_K=3 -E MISFIT_DFLASH_CONF=0`.
- **2-Box `TP=2` (`252.4 tok/s` 16K prefill, `12.5 GiB`/box, `0` swap):** Run Rank 0 (`misfit-server`) and Rank 1 (`misfit-run <model> serve-tp ctx=24576 threads=8`) with `MISFIT_TP_RDMA=1`, `MISFIT_RDMA_RAILS=2`, `MISFIT_RDMA_CHUNK=262144`, `MISFIT_RDMA_IP=<link-ip>`, `MISFIT_TP_ADDR=<ctrl-ip>:50055`, `MISFIT_TP_WORLD=2`, `MISFIT_TP_WIRE=bf16`, `MISFIT_TP_WIRE_PREFILL=q4`, `MISFIT_BLOCK=1024`, `MISFIT_DECODE_THREADS=7`, `MISFIT_SPIN_US=2000`, `MISFIT_NPU_MAX_MB=1750`, and `--wait` (or `enable-linger`) on Rank 1.
- **2-Box Multi-User (`4 × 16K` in `229.8 s`):** Run the 1-box recipe independently on each host with `-E MISFIT_SLOTS=2 -E MISFIT_SLOT_CTX=20480`.
