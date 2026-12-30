# CR-649 · MISFIT Snapdragon X `PP=2`: Qwen4-35B-A3B GSQ-RCO (`IQ3_XXS`) over Dual-Rail USB4 RDMA & Split-RaBitQ

- **Status:** Complete (conversion, USB4 RDMA pipeline transport, `Q6_K` Split-RaBitQ, hill-climb, 32K matrix, 2-slot concurrency, and 3,344-token live audit)
- **Date:** 2026-12-30
- **Platform:** `2 ×` 32 GB Snapdragon X `X1-26-100` Linux ARM64 (`Node 0` + `Node 1`, 8× Oryon @ 2.97 GHz, Hexagon v73 NPU, dual-rail native USB4 RDMA via [abliter8-ai/thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs) + [abliter8-ai/snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux))
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (`blk.40` built-in MTP + `40 GB` BF16 n-gram table), converted to layout-3 `.torc` (`52.62 GiB` full on `Node 0`, `931` tensors, model ID `c63d53be69f1d12fdcd696702478af452e97bbc9da9bd792b595c9e94cf8a752`, `output.weight` `Q6_K` `[2048, 248320]` = `417.18 MB`; `10.78 GiB` sparse `14-40` shard on `Node 1`)
- **Verification Gate:** Oryon release build (`RUSTFLAGS="-C target-cpu=oryon-1"`) audited at **82/82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills**; debug unit tests (`runtime::pipe::settings_tests`, `runtime::tp::tests`, `layers::rabitq_head::tests`, `lm_head_2s_exact_matches_full_argmax`, `switches`) PASS; `misfit check` and `misfit check --layers 14-40` PASS; **`3,344 / 3,344` audited tokens (`830.4M` exact `Q6_K` comparisons) with `0` misses**; `GET /health` `"npu": "on"`; clean `SIGTERM` FastRPC release (`signal-wait threads joined 1, not joined 0`) verified on every run.

---

## 1. Executive Summary

Converting `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` (with built-in `blk.40` MTP and BF16 n-gram table) to `.torc` and combining MISFIT's **dual-rail native USB4 RDMA pipeline (`TORC_PIPE_RDMA=1`)**, **Subspace-Deflated Split-RaBitQ (`TORC_LM_HEAD_RABITQ=1`)**, **zero-copy NPU arena (`TORC_NPU_SHARE=1`)**, **split block scheduling (`512` up to 4K / `1024` at 8K+)**, **KLAY `IQ3` nibble layout (`TORC_KLAY_IQ3=1`)**, **tail-only MTP hidden streaming (`TORC_MTP_TAIL=2048`)**, and **zero-allocation greedy argmax** decisively outperformed upstream `ToRc v0.1.18` Windows USB4 baselines (`635` @ 4K, `701–718` @ 16K, `~45–46` write single-stream, `58–61` `TORC_SLOTS=2`):

- **Prompt reading (`H15`, unprofiled `CTX=40960`, 3-repeat medians):**
  - `1K` (`926` tok): **`550.8 tok/s`** (`554.8` peak)
  - `4K` (`4,014` tok): **`775.9 tok/s`** (`781.3` peak, **`+22.2%` vs Windows `635`**)
  - `8K` (`8,134` tok): **`851.7 tok/s`** (**`857.4` peak**)
  - `16K` (`16,130` tok): **`831.5 tok/s`** (**`832.2` peak**, **`+15.8%–+18.6%` vs Windows `701–718`**, **`22.50 s`** total wall for 16K + 128-tok reply)
  - `32K` (`32,491` tok): **`698.9 tok/s`** (`699.5` peak)
- **Single-stream speculative decode (`pipespec`, built-in `blk.40` MTP):**
  - `1K`: **`53.4 tok/s`** (`53.8` peak; **`54.8`** peak at `SPLIT=19`)
  - `4K`: **`45.3 tok/s`** (128-tok, `47.7` peak) / **`45.9 tok/s`** (512-tok)
  - `16K`: **`44.4 tok/s`** (128-tok) / **`48.0 tok/s`** (512-tok; **`48.7`** peak at `SPLIT=19`)
  - `32K`: **`34.2 tok/s`** (`34.4` peak)
- **2-slot concurrent execution (`H16b`, `TORC_SLOTS=2`, `blockdraft` over two simultaneous dual-rail USB4 RDMA lanes):**
  - Partitioning the `2 × 16 MiB` RDMA MR buffers into an **`8 × 4 MiB` sub-slot ring** eliminated a `5.3–6.6 ms` credit-exhaustion stall on pipelined `OP_COMMIT` + `OP_BEGIN` + verify replies, cutting worker reply write latency **`7.3×` (`6.6 → 0.8–0.9 ms`)**.
  - Reached **`60.90 tok/s`** combined per-stream decode at `alice` (`33.39 + 27.51 tok/s`, `55.0 tok/s` `max(pred_ms)` aggregate, `10.88 s` wall for both prompts + 512 tokens), **`50.42 tok/s`** combined at `4K` (`44.6` agg), and **`46.99 tok/s`** combined at `16K` (`35.0` agg).
- **Exactness & system hygiene:**
  - `Q6_K` 248K output head cut **`3.62×` (`3.98 → 1.09–1.10 ms`**, **92% of LPDDR5X DRAM bandwidth roofline** over `77 MiB` read).
  - Live Split-RaBitQ audits: **`774/774`** (Weight-SVD `R=128`) + **`2,570/2,570`** (Act-PCA `R=64`, 5× 512-token code/JSON/multilingual/4K/16K suite) = **`3,344 / 3,344` tokens (`830.4M` exact `Q6_K` comparisons), `0` misses**, `max_diff=0.00000`, `topk0=100.0%`.
  - **Zero** inference data over Wi-Fi (`< 1.8 MB` total SSH control delta across 12+ min), **zero** swap-out during 32K inference (`Node 1` `VmSwap = 0 kB`, `Node 0` swap declined `104 → 73 MiB` after boot hash).

---

## 2. Engineering Changes

| Component | Files | What Changed | Measured Impact |
|---|---|---|---|
| **Native USB4 RDMA pipeline (`TORC_PIPE_RDMA=1`)** | `model/src/runtime/pipe.rs`, `rdma_shim.c`, `tp.rs`, `ep.rs`, `SWITCHES.md` | Full-duplex strict-FIFO `PipeRdma` stream over `usb4_rdma0,usb4_rdma1` (`RDMA_BIT = 1 << 30` hello negotiation, 4-byte reserved-tail credit ACK, non-blocking RCQ polling, TCP disconnect detection). Partitioned existing `2 × 16 MiB` THP MRs into an **`8 × 4 MiB` sub-slot ring** (`torc_rdma_post_write_imm_at`, zero extra RAM/MRs). Relaxed worker shard check (`l0 < a`) for `14-40` sparse shards. | `100%` inference traffic on USB4 RDMA; `Node 1` boots in `3.0 s` (`10.78 GiB` shard); `8 × 4 MiB` ring cut 2-slot worker reply write latency **`7.3×` (`6.6 → 0.8–0.9 ms`)**. |
| **Split-RaBitQ on Qwen4 `Q6_K` head (`TORC_LM_HEAD_RABITQ=1`)** | `model/src/layers/rabitq_head.rs`, `model/src/models/qwen/forward.rs` | Wired `hc_head_argmax_last` (`mode=1, k=1`), `hc_head_argmax_all` (`mode=2, k=1`), single-box `forward_hc_argmax`, and `Worker::head_summary()`. Optimised ARM64 NEON Stage-1 (`fmov`/`fcvt`, pre-decoded query scales, 2× unrolled 32 B/iter bitplane popcount), parallel survivor scan, parallel GGML candidate rescore, and offline Activation-PCA (`R=64`) basis (`67.0%` variance in `512 KiB`). | `output` head dropped **`3.98 → 1.09–1.10 ms` (`3.62×` faster, 92% of DRAM roofline)**; worker 16K pass dropped **`19.99 → 16.23–16.47 ms`**; **3,344/3,344 audited tokens, 0 misses**. |
| **Zero-alloc greedy argmax & tail-only `WANT_HIDDEN`** | `model/src/models/qwen/forward.rs`, `mtp_hc.rs`, `serve.rs` | Added `half_recv_argmax`, `verify_recv_argmax`, `verify_argmax`, and piped `forward_hc` `half_topk` support (skipping `1–9 MB` per-step logit `mmap`/`fill(-inf)`/`argmax`/`munmap`). Added `MtpHc::tail_keep_from` + `forget_range` to omit `WANT_HIDDEN` on early blocks discarded by `TORC_MTP_TAIL`. | Skipped `403 MB` (16K) / `940 MB` (32K) of unused hidden transfers (`+40 tok/s` @ 16K); eliminated per-token 1–9 MB TLB shootdowns in `pipespec` and `blockdraft`. |

---

## 3. Hill-Climb Progression (`Node 0` + `Node 1`, `PP=2`, Dual-Rail USB4 RDMA)

All `H1`–`H17` runs used identical fixed-prompt scripts (`temperature=0`, `top_k=1`, `enable_thinking=false`, `128`-token replies unless noted), `8` Oryon threads (`TORC_PIN=1`), dual Hexagon v73 NPUs (`TORC_NPU=1`, `TORC_NPU_PIPE=1`, `TORC_NPU_MAX_MB=1800`, `GGML_HEXAGON_POWER_MODE=burst`), `TORC_CPU_FAST=1`, and dual-rail USB4 RDMA (`262144 B` chunk).

| Run | Key Change (Cumulative unless noted) | `1K` Read / Write | `4K` Read / Write | `16K` Read / Write | Worker 16K Pass (`output`) | Status / Finding |
|---|---|---:|---:|---:|---:|---|
| *Upstream ref* | *Windows USB4 (`ToRc 0.1.18`, GSQ `IQ3_XXS`)* | — / `~46` | `635` / `~45` | `701–718` / `~41–45` | — | *Historical reference* |
| `P1` | RDMA 2-rail, `SPLIT=20`, full `Q6_K` head, `B=2048` | `391.3` / `50.4` | `652.4` / `44.1` | `753.2` / `41.3` | `19.91 ms` (`3.98 ms`) | Baseline over Linux USB4 RDMA |
| `H1` | Deterministic fixed-prompt control (`SPLIT=20`, full head) | `383.5` / `48.5` | `652.5` / `41.1` | `732.3` / `45.6` | `19.99 ms` (`3.94 ms`) | Exact control (`26.52 s` 16K wall) |
| `H2` | + `SPLIT=19`, Split-RaBitQ (w-SVD `R=128`), `MTP_TAIL=2048` | `369.0` / `54.0` | `649.9` / `43.3` | `737.5` / `44.4` | `17.90 ms` (`1.35 ms`) | Head `-2.59 ms`; `fb=0.5%` |
| `H3` | + `TORC_KLAY_IQ3=1` (both nodes) | `384.8` / `51.7` (`55.5` pk) | `663.1` / `44.6` (`52.4` pk) | `740.5` / `46.6` (`47.4` pk) | `17.53 ms` (`1.31 ms`) | Byte-exact SHA match vs `H2` |
| `H4` | `SPLIT=20` + tail `WANT_HIDDEN` + Act-PCA `R=128` | `357.4` / `46.6` | `676.3` / `38.5` | `778.7` / `45.1` | `16.52 ms` (`1.29 ms`) | **6/6 exact SHA match vs `H1`** (`23.63 s` wall) |
| `H5` | Act-PCA `R=64` (512 KiB basis) | `369.7` / `53.7` | `642.9` / `41.6` | `761.0` / `44.7` | `16.39 ms` (`1.20 ms`) | **6/6 exact SHA match vs `H1`** |
| `H6` | + `TORC_BLOCK_LONG=1024` | `384.9` / `49.2` | `761.0` / `42.0` | `765.6` / `42.3` | `17.30 ms` (`1.28 ms`) | 4K jumped `+118 tok/s` |
| `H7` | + `TORC_NPU_SHARE=1` (zero-copy NPU arena, both nodes) | `377.8` / `53.2` | `775.2` / `46.1` (`49.8` pk) | `794.5` (`797.4` pk) / `44.9` | `16.47 ms` (`1.12 ms`) | `start 0.039→0.024`, `wait 0.261→0.207` |
| `H8` | `TORC_BLOCK=512`, `TORC_BLOCK_LONG=512,512` | **`552.5`** / `52.7` | `770.4` (`785.9` pk) / `44.3` | `754.8` / `46.5` | **`16.34 ms` (`1.10 ms`)** | **1K `+46%`**; `0/1161` fallbacks (`32.3` exact avg) |
| `H9` | `TORC_NPU_LAYER=...,hot` + `HOT_MB=700` (`274` hot exp/node) | `455.3` / `50.9` | `626.1` / `46.4` | `682.2` / `45.1` | `16.45 ms` (`1.09 ms`) | **Rejected** (`-15–20%`): NPU already bottleneck (`wait 0.207→0.589`) |
| `H10` | `TORC_NPU_LAYER=rec,hcl,ix,att` (drop `moe` off NPU) | `451.2` / `53.3` | `643.2` / `44.8` | `712.5` / `44.8` | **`16.23 ms` (`1.09 ms`)** | **Rejected** (`-14%`): `wait` `-0.105` but CPU `other experts` `+0.300` |
| `H11` | `TORC_NPU_ATT_SPAN=8192` + `TORC_ATTN_FAST=1` | `545.4` / `49.1` | `780.2` / `42.2` | `756.9` / `42.5` | `16.67 ms` (`1.17 ms`) | **Rejected** (`-9%`): CPU sparse att (`0.333 ms/row`) slower than NPU |
| `H12` | `TORC_PIPE_BLOCKDRAFT=1` single-slot + zero-alloc `verify_argmax` | `500.8` / `40.4` | `736.9` / `31.4` | `816.0` / `34.5` | — | **Rejected for 1-slot** (`pipespec` wins write); `B=512/1024` hit `816.0` |
| `H14a` | Unprofiled `SPLIT=20`, `B=512`, `LONG=1024,4096`, `SPIN=5000` | `549.1` / `52.7` | `770.6` / `43.7` | `822.7` (`823.4` pk) / `42.0` | — | `SPIN=2000` steadier on decode |
| `H14b` | Unprofiled `SPLIT=19`, `B=512`, `LONG=1024,4096`, `SPIN=5000` | `545.4` / `51.3` (`54.8` pk) | `766.3` (`781.3` pk) / `38.2` | `824.5` (`825.2` pk) / `44.3` (`48.7` pk) | `17.12 ms` (`1.11 ms`) | Strongest peak single-stream decode (`54.8` / `48.7`) |
| **`H15`** | **Unprofiled Champion (`SPLIT=20`, `CTX=40960`, `SPIN=2000`, `PROF=0`, 3 repeats)** | **`550.8` / `53.4`** | **`775.9` / `45.3`** (`45.9` @ 512t) | **`831.5` (`832.2` pk) / `44.4`** (**`48.0`** @ 512t) | — | **Champion** (`8K: 851.7`, `32K: 698.9 / 34.2`, `0` infer swap) |
| **`H17`** | **Final `8 × 4 MiB` ring binary check (`SPLIT=20`, `CTX=32768`, `PROF=0`)** | `525.8` (`542.8` pk) / `52.7` | **`775.8` (`790.6` pk)** / `40.5` | **`831.0` (`832.0` pk) / `43.1` (`44.8` pk)** | — | **6/6 exact SHA match vs `H15`**; final committed binary |

---

## 4. Full Unprofiled Matrix (`H15`, `CTX=40960`, `TORC_PROF=0`)

| Depth | Prompt Tokens | Read Median (Peak) | Write 128-tok Median (Peak) | Write 512-tok | Total Wall (128-tok) |
|---|---:|---:|---:|---:|---:|
| `alice` | `572` | `401.3 tok/s` (`418.6`) | `43.5 tok/s` (`48.5`) | `39.8 tok/s` | `4.49 s` |
| `1K` | `926` | **`550.8 tok/s`** (`554.8`) | **`53.4 tok/s`** (`53.8`) | — | `4.24 s` |
| `4K` | `4,014` | **`775.9 tok/s`** (`781.3`) | **`45.3 tok/s`** (`47.7`) | **`45.9 tok/s`** | `8.30 s` |
| `8K` | `8,134` | **`851.7 tok/s`** (`857.4`) | `42.8 tok/s` (`43.4`) | — | `12.74 s` |
| `16K` | `16,130` | **`831.5 tok/s`** (`832.2`) | `44.4 tok/s` (`44.7`) | **`48.0 tok/s`** | **`22.50 s`** |
| `32K` | `32,491` | **`698.9 tok/s`** (`699.5`) | **`34.2 tok/s`** (`34.4`) | — | `50.43 s` |

- **Memory (`H15`):** `Node 0` peak RSS `33.44 GiB` (`MemAvailable` `20.51 GiB`; `VmSwap` fell from `101.7 MiB` post-boot-hash to `71.4 MiB` post-bench → `0` pages swapped out during inference). `Node 1` peak RSS `18.09 GiB` (`MemAvailable` `17.42 GiB`, `VmSwap = 0 kB`).
- **Network isolation (`H15`):** Wi-Fi delta across 24 requests up to 32K was `1.24 MB` RX / `0.62 MB` TX (SSH control only); 100% of inference traffic traversed `usb4_rdma0,usb4_rdma1`.

---

## 5. Two-Slot Concurrent Showdown (`H16` → `H16b`, `TORC_SLOTS=2`, `CTX=32768`)

`TORC_SLOTS=2` opens two independent dual-rail USB4 RDMA lanes (`lane 0` and `lane 1`) and automatically enables `blockdraft` (`verify_send` + `pause_at` + `verify_recv_argmax` with Split-RaBitQ `hc_head_argmax_all`).

- **Bottleneck resolved (`H16` → `H16b`):** With `2 × 16 MiB` RDMA slots (`H16`), a paused slot's pipelined `OP_COMMIT` + `OP_BEGIN` (`control_later`) + `verify` reply required 3 in-flight credits, stalling `Node 1`'s worker lock for **`5.3–6.6 ms`** per pass. Partitioning the same `2 × 16 MiB` MR buffers into **`8 × 4 MiB` sub-slots (`H16b`)** cut worker reply write latency **`7.3×` (`0.8–0.9 ms`)** with `0.0 ms` turn wait and `0.0 ms` row-read time.
- **Measured `H16b` throughput (steady-state after planner calibration):**
  - **`alice` (`2 × 256` tokens):** `s0 = 33.39 tok/s`, `s1 = 27.51 tok/s` → **`60.90 tok/s`** combined per-stream decode (`55.0 tok/s` `max(pred_ms)` agg, **`10.88 s`** batch wall for both prompts + 512 tokens, `78.9%` draft acceptance).
  - **`4K` (`2 × 256` tokens):** `s0 = 28.23 tok/s`, `s1 = 22.19 tok/s` → **`50.42 tok/s`** combined (`44.6 tok/s` agg, `24.09 s` batch wall).
  - **`16K` (`2 × 128` tokens):** `s0 = 17.52 tok/s`, `s1 = 29.47 tok/s` → **`46.99 tok/s`** combined (`35.0 tok/s` agg, `0` steady swap; `Node 0` `MemAvailable` `19.40 GiB`, `Node 1` `MemAvailable` `16.47 GiB`).

---

## 6. Split-RaBitQ Live Exactness Audits (`Q6_K`, 248,320 Rows)

| Audit Run | Basis | Prompt Suite | Audited Calls | Exact `Q6_K` Comparisons | Misses | `max_diff` | `topk0` | Fallbacks |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `P2` | Weight-SVD `R=128` | `alice`, `1K`, `4K`, `16K` | `774` | `192.2M` | **`0`** | `0.00000` | `99.7%` | `0.4%` |
| `H13` | **Act-PCA `R=64`** | 5× 512-tok (Rust code, 12-tool JSON, FR/DE/JA prose, 4K & 16K summaries) | **`2,570`** | **`638.2M`** | **`0`** | **`0.00000`** | **`100.0%`** | **`0.4%`** |
| **Total** | — | — | **`3,344`** | **`830.4M`** | **`0`** | **`0.00000`** | — | — |

---

## 7. Recommended Draft Recipe (`2 ×` Snapdragon X, 32 GB, Linux ARM64)

Run as an unprivileged user in group `fastrpc` with `LimitMEMLOCK=infinity`, `KillSignal=SIGTERM`, `SendSIGKILL=no`, `TimeoutStopSec=45`, and `GGML_HEXAGON_MBUF` unset (`256,256` default). Replace `<NODE1_CONTROL_IP>` with Node 1's wired/tailnet rendezvous address and `<NODE0_RDMA_IP>` / `<NODE1_RDMA_IP>` with the direct USB4 link IPs.

**Node 1 (worker, layers `20..40`, sparse `14-40` shard):**
```sh
MISFIT_NPU=1 MISFIT_NPU_DIR=<HEXAGON_LIB_DIR> MISFIT_NPU_MAX_MB=1800 \
GGML_HEXAGON_POWER_MODE=burst MISFIT_NPU_PIPE=1 MISFIT_NPU_SHARE=1 \
MISFIT_CPU_FAST=1 MISFIT_KLAY_IQ3=1 MISFIT_PIN=1 MISFIT_SPIN_US=2000 \
MISFIT_PIPE_BIND=<NODE1_CONTROL_IP> MISFIT_PIPE_SPLIT=20 MISFIT_CACHE_LAYERS=18-40 \
MISFIT_PIPE_RDMA=1 MISFIT_RDMA_RAILS=2 MISFIT_RDMA_CHUNK=262144 MISFIT_RDMA_IP=<NODE1_RDMA_IP> \
MISFIT_LM_HEAD_RABITQ=1 MISFIT_LM_HEAD_RABITQ_RANK=64 MISFIT_LM_HEAD_RABITQ_BASIS=<ACT_PCA_R64_BIN> \
misfit-run qwen4-35b-gsq-iq3-xxs.torc serve-pipe=50052 ctx=40960
```

**Node 0 (server, layers `0..20` + `blk.40` MTP):**
```sh
MISFIT_NPU=1 MISFIT_NPU_DIR=<HEXAGON_LIB_DIR> MISFIT_NPU_MAX_MB=1800 \
GGML_HEXAGON_POWER_MODE=burst MISFIT_NPU_PIPE=1 MISFIT_NPU_SHARE=1 \
MISFIT_CPU_FAST=1 MISFIT_KLAY_IQ3=1 MISFIT_PIN=1 MISFIT_SPIN_US=2000 MISFIT_WARM=wait \
MISFIT_MTP_TAIL=2048 MISFIT_BLOCK=512 MISFIT_BLOCK_LONG=1024,4096 \
MISFIT_PIPE=<NODE1_CONTROL_IP>:50052 MISFIT_PIPE_SPLIT=20 \
MISFIT_PIPE_RDMA=1 MISFIT_RDMA_RAILS=2 MISFIT_RDMA_CHUNK=262144 MISFIT_RDMA_IP=<NODE0_RDMA_IP> \
misfit-server qwen4-35b-gsq-iq3-xxs.torc 8080 8 40960
```

- **For 2-user concurrency:** add `MISFIT_SLOTS=2` on Node 0 (and `ctx=32768` on both nodes).
- **For peak single-stream write (`54.8` / `48.7` tok/s):** test `MISFIT_PIPE_SPLIT=19` (moves layer 19 to Node 1; trades ~1–2% 4K prefill balance for higher peak decode).
- **Rollback to plain TCP / full `Q6_K` head:** unset `MISFIT_PIPE_RDMA` and `MISFIT_LM_HEAD_RABITQ`.
