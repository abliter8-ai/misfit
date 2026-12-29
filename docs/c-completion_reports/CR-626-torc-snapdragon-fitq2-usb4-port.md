---
id: CR-626
title: "ToRC Snapdragon FITQ 2.0, Native USB4 RDMA TP=2 (NemoChonk-Nano 95B) & Qwen4-35B-A3B Evaluation"
date: 2026-12-27
status: complete
slug: torc-snapdragon-fitq2-usb4-port
repos:
  - abliter8-ai/misfit (pre-rename abliter8-ai/torc; commits 2498154, 8f53f91, 35f889d, 94497d5, f0fd423)
hosts:
  - "Node 0 (Snapdragon X Purwa 32 GB — 7.3.6-omarchy-usb4 + patched thunderbolt.ko + thunderbolt_ibverbs, USB4 RDMA rank 0)"
  - "Node 1 (Snapdragon X Purwa 32 GB — 7.3.6-omarchy-usb4 + patched thunderbolt.ko + thunderbolt_ibverbs, USB4 RDMA rank 1)"
  - "Node 2 (Snapdragon X Purwa 32 GB — 7.3.6-omarchy-usb4, Qwen4-35B FITQ 2.0 4bpw & IQ3_XXS benchmarks)"
---

# CR-626 — Snapdragon FITQ 2.0, Native USB4 RDMA TP=2 & Qwen4-35B Evaluation

> **Note:** Public, PII-scrubbed historical completion report (pre-rename ToRc measurements). Private hostnames, IPs, paths, and internal orchestration details have been removed or normalized.

> **Verdict:** **PASS — Waves 1–8 Complete & Pushed (`94497d5`)** — Ported full FITQ 2.0 (`16`-code NEON `i8mm`/`dotprod` with **0 inner-loop register spills across all 98 compiled kernels**), native `NemoChonk-Nano-95B-A7B`, reusable 2-box USB4 RDMA TP=2, dual Hexagon v73 NPU acceleration, and persistent NVMe prefix caching (`0` gitleaks findings). On Wave 8 (`94497d5`: **full `128K` context (`131,072`)**, `Q8` prefill RDMA wire compression, `MBUF=64,64`, `BLOCK=1024`, async NPU queue + 2-group overlap, `8,706` prewarmed `Q4_K+KLAY` experts, USB4 IRQ→CPU7 pinning, `TORC_KV=8`, `MTP=3` + suffix drafting, `TORC_NEMO_DISK_MARKS=1`), **2-box NemoChonk-Nano 95B FITQ 2.0 `1.90bpw`** achieved: **262.7–267.6 tok/s** cold 20–23K prefill, **257.4 tok/s** cold 46K NIAH prefill, **480.1 ms** median NVMe profile restore (`0.72 s` cold disk after `POSIX_FADV_DONTNEED`, cutting 22K median TTFT `81.13 s -> 11.42 s` [`9.70×` median, `15.94×` on ~1K suffixes, `4.92×` on ~4K suffixes] across 10/10 pairs with zero bleed), **36.1 prose / 45.5 code / 47.5 JSON / 66.7–76.9 22K-task / 60.0 46K tok/s** drafted decode (`28.0–28.4 tok/s` plain = `52.0%` of live `120.0 GB/s` `hwscan` roof on Rank 0; `88.15 agg tok/s` at `B=8`), leaving `4.1–5.4 GiB` free RAM per box at full `128K` context (`VmSwap=0`). On **Node 2 Qwen4-35B-A3B**: `IQ3_XXS` in ToRC hit `441.62 tok/s` 13K prefill (`+64%` vs `ik_llama.cpp`), while `FITQ 2.0 4bpw` hit `218.6/237.5 tok/s` 4K/13K prefill and `19.5–22.6 tok/s` MTP=6 decode.

---

## 1. Engine & Kernel Deliverables

### 1.1 Engine Commits (`2498154`, `8f53f91`)
- **NemoChonk-Nano 95B native architecture** (`model/src/models/nemochonk/{mod,chat,nemochonk,pipe,serve}.rs`): 3-stream HC, 32 rank-3 Householder GDP layers (with multithreaded `FITQ2_FLAG_REORDER_MASK` fix), 8 NoPE MQA + Lightning Indexer layers, 4 dense clamped-ReLU² FFN layers, 28 latent-768 MoE layers, `sm125` MTP (`blk.40` cached in rank-0 RAM, `684 MiB`), DFlash2 (`&cur` post-`attn_norm` tap verified against upstream `TensorFold`).
- **Reusable 2-rank USB4 RDMA TP=2 runtime** (`model/src/runtime/tp.rs`, `rdma_shim.c`): `libibverbs` FFI, BF16 wire compression, `256 KiB` chunking below the `thunderbolt_ibverbs` cliff, `OP_FWD` 8-byte greedy `forward_argmax` (16,384× smaller than full logit gather), `Drop` `OP_SHUTDOWN` clean teardown, `Full` and `MoeOnly` (29 latent-768 syncs/tok) modes.
- **ARM64 FITQ 2.0 & Speculative Decoding optimizations**:
  - 8-core parallel `Mat::apply_chunk` for `TY_FITQ2` (`model/src/layers/moe.rs`) — lifted Qwen4 FITQ 2.0 plain decode `+41%` (`12.8 -> 18.1 tok/s`).
  - 32K + dynamic noted-token `Q8_0` MTP draft head for Qwen4 `TY_FITQ2` (`model/src/models/qwen/mtp_hc.rs`, `68 MiB` built in `0.11 s`) — resolved `moe.rs:1392` slab-slicing panic and cut draft head latency `~8×`.
  - 32K + dynamic noted-token `Q4_0` MTP draft head for NemoChonk `TY_FITQ2` (`model/src/models/nemochonk/nemochonk.rs`, `54 MiB` built in `0.15 s`) — cut `d=2` draft latency `3.3×` (`22.7 -> 6.6 ms/pass`).
  - Fixed rank-0 unsharded MTP attention head count under `TpMode::Full` (`fattn_full`) and added Qwen4 `hc_layers` DFlash2 feature capture.
- **Verification:** `cargo test -p torc-format` (`19/19` PASS), `cargo test -p torc-kernels fitq2` (`2/2` PASS), `cargo test -p torc-model tp::tests` PASS, `cargo test -p torc-model --lib nemochonk::nemochonk::tests` (`6/6` PASS on both macOS ARM64 and Node 0 ARMv8.6 `i8mm`), `gitleaks protect --staged -v` (`0` leaks).

### 1.1b Waves 4–6 Breakthrough (commit `35f889d`)
- **`TpMode::Smart` + 2-Rail USB4 RDMA (`model/src/runtime/tp.rs`):** 57 syncs/pass with 0 blocking layer syncs over dual USB4 RDMA rails (`usb4_rdma0,usb4_rdma1`, BF16 wire, `256 KiB` chunks).
- **Dense & Routed-Expert `Q4_K`/`Q5_K` SMMLA Cache + Boot Pre-Warming (`model/src/models/nemochonk/nemochonk.rs`):**
  - Unpacks dense weights to `Q4_K`/`Q5_K` (`repack::register_many_klay`, `1,656 MiB`) and deduplicates raw-FITQ2 MQA `attn_k/v` NPU uploads (`444 -> 428` NPU products, `1,521 MiB` uploaded in `0.25 s`, warmed in `0.73 s`).
  - Dynamic + profile-guided boot pre-warming of routed MoE experts (`TORC_FITQ2_EXP_CACHE=q4_k`, `TORC_FITQ2_EXP_MAX_MB` gross budget + `malloc_trim(0)`, runtime `has_i8mm()` guard, 4-row streaming repacker, unified 8-core mixed tile-split decode and `SMMLA` prefill). Using empirical expert traffic (`public_expert_counts.tsv`, all 14,336 MoE experts), pre-warming the top `6,964` experts (`12,078 MiB` gross, `79.2%+` traffic) takes `28.8 s` at boot (`44.8 s` total load) and eliminates the cold-prompt repacking penalty (`85.1 -> 211.2 tok/s`).
- **Hexagon NPU Stability, `par_copy` & 2-Group Async Overlap (`kernels/src/platform/npu/ggml.rs`, `model/src/tiers/npu.rs`, `nemochonk.rs`, `serve.rs`):**
  - Defaults Linux `GGML_HEXAGON_POWER_MODE=burst` (fixes Purwa CDSP `sleep_statsi.c:537` SSR crash on close; `0` NPU crashes across all Wave 5 & Wave 6 arms).
  - Enables `npu.set_par(par_copy)` by default, adds multi-group `apply_begin_groups` overlapping `[attn_gate] + [ffn_gate_inp, ffn_latent_down]` behind CPU `gdp_conv+rec` (and `[ffn_gate_inp, ffn_latent_down]` behind `mqa_attn+idx`), router bucketing behind `pending_mix` RDMA, and shared experts behind MoE/RDMA; logs `npu_cp(b,in,out)` in `torc-prof`.
- **ARMv8.6 NEON & Memory Discipline (`nemochonk.rs`, `neon_fitq2.rs`):** 8-core half-head balanced `run_gdp_rec` (`24×32`-row L1d-resident tasks, `0.0` diff vs full), NEON `clamped_relu2`, NEON `l2_norm`, inline `vdotq_s32` `4×128` indexer, reusable hugepage `thread_local!` scratch buffers (`GdpScratch`, `MoeScratch`, `MqaScratch`), and removal of eager register arrays in `fq1p25..fq4p5`.

### 1.2 Native USB4 RDMA Kernel Stack (Node 0 + Node 1)
- **Kernel & Patched Module:** Both boxes boot `7.3.6-omarchy-usb4` by default, loading `/lib/modules/7.3.6-omarchy-usb4/updates/ip-rdma/thunderbolt.ko` (patches `0002`, `0004-nhi-clear-pending-before-unmask`, `0005`, `0007`, `0008`, `0009`, `0010`; `clx=0 dma_priority=7 dma_weight=15`; stock module untouched).
- **Persistent Service:** `snap-usb4-rdma.service` (`After=snap-usb4.service`, `ExecStop=/usr/sbin/rmmod thunderbolt_ibverbs`, `compact_memory` before `modprobe`, static `dummy0` `<rdma-cidr>` RoCEv2 GID, `thunderbolt_net` no-op blacklisted).
- **RDMA Perftest (`usb4_rdma0`):**
  - `lanes=1 native_e2e=0`: `3 KiB` lat `170.6 us` min / `268.4 us` typ; `64 KiB` BW `2.18 Gb/s`; `78,500/78,500` TX completed (`0%` drops, `0` credit stalls).
  - `lanes=2 native_e2e=1`: `3 KiB` lat **`94.5 us` min / `228.5 us` typ**; `256 KiB` BW **`2.23 Gb/s`**; `53,000/53,000` TX completed (`0%` drops, `0` credit stalls).
  - `lanes=2 native_e2e=0`: `3 KiB` lat **`68.3 us` min** / `266.6 us` typ; `64 KiB` BW `2.18 Gb/s`.

---

## 2. Measured Benchmark Results

### 2.1 NemoChonk-Nano 95B-A7B FITQ 2.0 `1.90bpw` — 2-Box USB4 RDMA TP=2 (Node 0 + Node 1)

| Arm / Configuration | 4K Prefill | 16K Prefill | Math Decode | Prose Decode | Code Decode | JSON Decode | 4K Decode | Acceptance / Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1-Box Baseline (Node 1 paged, ref) | ~25 | — | — | 4.11 | — | — | — | Severe NVMe paging |
| W1 `armA_full_f32_cpu` (CPU only) | 61.69 | — | — | 12.54 | 11.57 | 12.52 | 12.96 | 0 paging; 15 GiB free/box |
| W2 `w2_full_bf16_2npu_b512` (CPU, 8-core opts) | 111.01 | — | 12.21 | 13.12 | 12.87 | 12.97 | 13.29 | +80% CPU prefill speedup |
| W2 `w2_moe_bf16_2npu_df2_k6_c04` (DFlash2 `&cur`) | 84.83* | — | — | 15.31 | 16.01 | 16.47 | 10.57 | 53.6–57.7% acc (fixed tap) |
| W2 `w2_moe_bf16_2npu_mtp_d2` (Full 262K vocab) | 85.15* | — | 18.34 | 15.17 | 17.15 | **19.38** | 17.99 | 51–80% acc; 22.5 ms draft |
| **W3 `w3_moe_2npu_q4dense_b512` (Plain, 2× NPU)** | **169.80** | **159.97** | 14.20 | 14.02 | 13.90 | 13.86 | 13.71 | 16K decode **13.37**; 312 mats/NPU |
| W3 `w3_full_2npu_q4dense_b512` (Full TP=2, 2× NPU) | 149.10 | 142.58 | 13.80 | 13.14 | 13.00 | 12.16 | 13.31 | 18 ms/tok RDMA wait (73 syncs) |
| **W3 `w3_moe_2npu_mtp_d2_q4head` (MTP d=2, 32K Q4)** | **167.40** | — | **21.64** | **17.69** | 17.78 | 17.91 | **19.97** | **6.6 ms draft**, 52–73% acc |
| **W3 `w3_moe_2npu_mtp_d3_q4head` (MTP d=3, 32K Q4)** | 110.01† | — | 20.37 | 16.90 | **20.13** | 16.60 | 19.27 | **10.0 ms draft**, 38–61% acc |
| W3 `w3_moe_2npu_mtp_d4_q4head` (MTP d=4, 32K Q4) | 109.88† | — | 21.02 | 14.12 | 19.01 | 13.65 | 16.87 | 13.2 ms draft, 30–53% acc |

*\*W2 pointed at an older Hexagon runtime build (39 dense mats); W3 switched to the newer Hexagon v73 IQ runtime (all 312 dense mats in `0.28 s`). †Rank 1 NPU hit FastRPC mmap limit on arm 4/5 after rapid back-to-back restarts (`fastrpc_mmap failed`), leaving only Rank 0 NPU active for prefill on those two arms.*

### 2.1b NemoChonk-Nano 95B FITQ 2.0 `1.90bpw` — Waves 4–6 (`35f889d`: `TpMode::Smart`, 2-Rail RDMA, `Q4_K` Dense & Profile-Prewarmed Expert Cache, 2-Group NPU Overlap)

| Wave / Arm | Cold 4–5K PP | Warm 4–5.7K PP | 16–18K PP | Prose Decode | Code Decode | JSON Decode | 4–5.7K Decode | 16–18K Decode | Notes / Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| W3 Baseline (`8f53f91` `moe` + NPU, MTP d=2/3) | — | 169.80 | 159.97 | 14.0 / 17.7 | 13.9 / 20.1 | 13.9 / 17.9 | 13.7 / 20.0 | 13.4 / — | Old baseline (`~15 GiB` free) |
| W3b `smart_q4k_plain` (dense `Q4_K`, no exp-cache) | — | 142.32 | — | 25.68 | 23.97 | 25.07 | 24.17 | — | CPU-only dense `Q4_K`, `Smart` TP=2 |
| W3b `smart_q4k_mtp3` (dense `Q4_K`, MTP d=3) | — | 141.59 | — | 33.37 | 35.21 | 35.75 | 40.51 | — | `+100%` MTP decode vs old W3 |
| W5 `b512_exp12g_mtp3` (live dyn exp-cache, d=3) | 81.69 | 207.64 | — | **41.01** | 32.68 | 36.52 | 42.74 | — | Cold 4K repacks live (`81.7`) |
| W5 `b1024_exp12g_plain` (live dyn exp-cache, plain) | 83.00 | 205.18 | 195.76 | 22.46 | 25.71 | 23.85 | 23.88 | 23.14 | 15,925-tok prompt; 0 NPU crashes |
| W5 `b1024_exp12g_mtp3` (live dyn exp-cache, d=3) | 85.08 | 200.51 | 193.33 | 38.39 | 36.73 | 35.17 | 42.56 | 30.62 | 4K cold tg `49.98` |
| W5 `b1024_exp12g_mtp4` (MTP `d=4, conf=0.25`) | 86.27 | 202.87 | — | 36.38 | 38.11 | 36.22 | **50.11–51.83** | — | `76.9%` acceptance on 4K |
| W5 `b1024_q4khq_mtp3` (`Q5_K` shared/head, d=3) | 83.78 | 203.61 | — | 36.32 | 32.07 | **41.28** | 42.12 | — | `60.0%` acc on JSON |
| **W6 `b512_pw12g_plain` (6,964 prewarm, plain)** | — | **210.24** | **207.40** | **26.60** | 23.66 | **25.61** | 23.29 | 22.93 | **18,015-tok** prompt; `5.9/6.4 GiB` free |
| **W6 `b512_pw12g_mtp3` (6,964 prewarm, MTP d=3)** | **211.22** | **210.05** | **206.82** | 36.59 | 35.71 | 32.80 | 38.60 | **41.37** | **Cold penalty gone**; `68.3%` acc @ 18K; `5.6/6.4 GiB` free |
| **W6 `b512_pw12g_mtp4` (6,964 prewarm, d=4 c=0.25)** | — | **211.23** | *(running)* | 36.19 | **39.37** | 30.43 | 37.14 | *(running)* | Intermediate Wave 6 checkpoint |

#### Wave 6 Live Profiling Findings (18,015-tok Prompt, `87.11 s` Wall)
- **NPU overlap & copy breakdown:** `npu_calls=7,888`, `npu_busy=15.06 s`, `npu_wait=8.83 s` (**`6.23 s` of NPU execution hidden behind CPU**), `npu_cp(b=0.12 s, in=1.27 s, out=2.20 s)`.
- **Primary prefill bottleneck (~19.8 s unaccounted in `gdp_proj` + `mqa_proj` + `dense_ffn` + `moe_router+lat+sh`):** `40.12 s` total across NPU-using phases vs `20.28 s` (`npu_wait + npu_cp + tp_wait`) leaves `~19.8 s` (`~2.5 ms/call × 7,888 calls`) spent synchronously queuing `ggml_backend_graph_compute_async` on the main CPU thread.
- **USB4 RDMA IRQ bottleneck:** On Node 0, `IRQ 256` (`15600000.usb4`) had 100% of interrupts (`843,514`) pinned exclusively to CPU 0 alongside the main inference thread.
- **First-request (`math`) warmup skew:** Unprewarmed `blk.40` MTP experts + ~115 leftover trunk promotions during request #1 caused `909.5 ms` cross-rank skew wait; suppressing sync promotion on tiny batches (`n < 8`) when prewarmed removes it.

### 2.2 Qwen4-35B-A3B — Single-Box Node 2 Comparison (ToRC FITQ 2.0 4bpw vs ToRC `IQ3_XXS` vs `ik_llama.cpp`)

| Engine + Quant | 4K Prefill | 13K Prefill | Plain Decode | Spec Decode (Code / JSON / 4K / 13K) | RAM / Disk Notes |
|---|---:|---:|---:|---|---|
| **`ik_llama.cpp` `IQ3_XXS`** (2× `npud` + MTP=6) | ~260 | 268.7–278.3 | ~28–34 | **34.1 prose / 45.3 code / 53.2 JSON** (`13.0–17.6` at 100K–300K) | 22.1 GiB RSS; 300K ctx w/ NVMe spill |
| **ToRC `IQ3_XXS`** (`q4_snap3_iq3xxs_wave1`, NPU + MTP=6) | — | **441.62** (+64%) | — | 22.0 prose / 19.5 code / 21.8 JSON | Fastest single-box prefill |
| **ToRC `FITQ 2.0 4bpw`** (`q4_snap3_fitq2_w3`, 8-core + NPU 612 dense) | **218.63** | **237.49** | **16.7–18.1** | **MTP=6:** 19.6 code / 21.3 JSON / 21.5 4K / **22.6 13K** (73–88% acc)<br>**DFlash2 k=4:** 11.4 code / 13.0 JSON (19–25% acc) | 56.78 GiB `.torc` (4bpw + BF16 n-gram); warms after 2 short requests |

---

## 3. Waves 7–8 Optimization, Persistent Prefix Caching & Verification (commit `94497d5`)

1. **Zero-Spill ARM64 FITQ 2.0 Kernels & Spill Audit (`scripts/check-fitq2-spills.py`):** Split the `h0`/`h1` inner passes in `usmmla_general_code` (`kernels/src/platform/cpu/neon_fitq2.rs`) so LLVM stops coalescing 6 simultaneous activation registers across 24 accumulators (which previously spilled `q14`), achieving **0 inner-loop FP/NEON register spills across all 98 compiled `neon_fitq2` symbols**. All `48/48` `torc-kernels` unit tests, `9/9` `nemochonk` tests, `3/3` `tp::tests`, `3/3` `markfile::tests`, and `model/tests/switches` pass.
2. **Async NPU + 2-Group Overlap + IOVA Budget Stability:** Added `TORC_NPU_ASYNC_QUEUE=1`, `TORC_NPU_OVERLAP_LUP=1`, `TORC_BLOCK=1024`, default `TORC_NPU_CPU_SPLIT=0.0`, Half-Block GDP pipelining, deferred `attn_output` overlap across MoE experts, and USB4 IRQ 256→CPU 7 affinity. Resolved Node 1 CDSP `fastrpc_mmap` 2 GiB 32-bit IOVA exhaustion via `GGML_HEXAGON_MBUF=64,64` (`8/8` clean boots with all `428` NPU products = `1,521 MiB`; later superseded in 3-box `PP=3` by the default `256,256` for 1024-token warmup graphs — see [CR-631](./CR-631-torc-snapdragon-prefill-decode-remediation-and-hillclimb.md)).
3. **Q8 Prefill RDMA Wire (`TORC_TP_WIRE_PREFILL=q8`) & GPU A/B (Waves 8B + 8):** Compresses prefill wire payloads `>= 32,768` floats to `36 B / 32 floats`, cutting 20K wire traffic `4,121.5 -> 2,318.9 MB` (wait `16.50 -> 4.77 s`) and lifting prefill `+18.3%` at 20K (`222.1 -> 262.8 tok/s`) and `+16.5%` at 46K (`219.7 -> 255.9–260.9 tok/s`) with 3/3 exact cold parity. Adreno `TORC_GPU_ATTN=1` at 46K (`249.7 pp / 25.7 tg`) is slower than CPU+int8 MQA (`257.4 / 60.0`); kept OFF.
4. **Live `hwscan` Roofline & Phase `% of Roof` (Node 0):** Live `hwscan 0.1.18` measured **120.0 GB/s** RAM read ceiling at 4 threads (**114.8 GB/s** 8T, 2.94–2.95 GHz sustained). On `Arm 2` plain decode (`28.0 tok/s`, `35.55 ms/tok` phases, `2,218.2 MB/tok` read on Rank 0): `dense_ffn` reaches **`105.5 GB/s` (`87.9%` of roof)**, `moe_experts` **`81.2 GB/s` (`67.7%` of roof)**, `gdp_proj` `79.2 GB/s` (`66.0%`), `embed+hc+head` `68.4 GB/s` (`57.0%`), and overall Rank-0 plain decode reaches **`62.4 GB/s` (`52.0%` of roof; `82.3 GB/s` / `68.6%` net of `8.60 ms/tok` cross-box RDMA wait)**.
5. **Ablation Findings (`Arms 2–7`):**
   - **Plain vs `MTP=3 + Suffix` (`Arm 2`):** `11/17` bit-exact greedy parity (`pilot0_cold`, `pilot0_restore`, `48K NIAH`, `math`, `json`, `q01–04`, `q06` tool call, `q08` SQL; 6 unconstrained prompts differ only on minor lexical ties matching Wave 7C's `11/16`). `think=off` plain/drafted: `27.6–33.3 tok/s`.
   - **Native FITQ2 (`EXP_CACHE=off`, `Arm 5`):** `252.6` (5.7K) prefill and `31.3–39.8` tok/s decode (`MTILE=128` beats `64`/`256` on cache residency, still `-14%..27%` behind prewarmed `Q4_K+KLAY`).
   - **Two-Stage Output Head (`LmHead2S`, `Arm 6`):** `R=512` Act-PCA `exact` achieved `5/5` parity (`22.1–100%` fallback across prompts), while `faf` hit `100%` fast path (`128/131,072` rows, `324/327 = 99.1%` audit exact, `4/5` parity) with nearly flat `tg` (`25.0–30.4` vs `25.2–27.0`), so full `head_half` stays default.
   - **Concurrent Batch Scaling (`Arm 7`):** `B=1/2/4/8` scaled `27.73 -> 46.43 -> 68.85 -> 88.15 agg tok/s` (`3.18×` prewarmed `Q4KLay`; `26.65 -> 80.27` unprewarmed FITQ2; coherent multi-stream completions verified via decoded spot-check).
6. **Persistent NVMe Prefix Caching (`128K` ctx, Phases 0–3):**
   - **Prompt-layout finding:** Agent profiles emitting `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` ahead of `[AVAILABLE_TOOLS]` and `[INST]` achieve `100%` reuse within a session (~19K–23K), while a volatile timestamp line near the end of the system prompt breaks cross-session tool-block sharing unless moved after `[AVAILABLE_TOOLS]` or into the user message.
   - **10 Paired Pilot Runs (`Arm 1`, `5 × ~1K` + `5 × ~4K` suffixes across NVMe `pinned/` marks `126.6 MiB/rank`):** Cold TTFT **`81.13 s` median (`74.21–88.00 s`, `265.3 tok/s`)** → NVMe restore **`480.06 ms` median (`461.9–561.5 ms`)**, restored TTFT **`11.42 s` median (`4.66 s` on ~1K suffix = `15.94×`, `17.71 s` on ~4K suffix = `4.92×`, `9.70×` overall)**, `71.43 tok/s` decode, **`10/10` exact markers, `0` bleed, `200 OK`**.
   - **Restart, Fault Matrix & 48K Multi-Turn:** Clean restart warm restore **`672.57 ms`**, cold NVMe read (`POSIX_FADV_DONTNEED`) **`717.05 ms`**. Negative same-length mutated system prompt: `cached=0`. Corrupt Node 0 mark and missing Node 1 mark cleanly fall back to cold prefill (`0` hangs). 48K NIAH Turn 1 (`45,870` tok): `257.4 pp / 60.0 tg`, Turn 2 (`98.2%` cached): `3.68 s` TTFT (`52.4 tg`), exact `'CRITICAL-MARKER-42 VERIFIED'`. Peak RSS `24.18 / 24.61 GiB` (`VmSwap=0`, `4.1–5.4 GiB` free at `128K`).
   - **HorizonKV Verdict:** Eager restore wins through `128K` context (`0.48–0.72 s` restore with `4+ GiB` headroom and zero SSD contention against ~12% cold FITQ2 expert reads); disk-backed scattered KV paging is only justified above `~128K–256K` or under multi-session concurrent residency pressure.

---

## 4. Clean Peer-Disconnect, CDSP Teardown & Service Persistence (commit `f0fd423`)

1. **Clean TP Peer-Disconnect & CDSP Teardown (`735118f`, `f0fd423`):** Fixed `torc-server` exit (`stop.rs` calls `tp::close_all()`) and `torc-run serve-tp` worker stall (`rdma_shim.c` `torc_rdma_wait_imm_tcp()` checks `poll` + `recv(MSG_PEEK|MSG_DONTWAIT)` during backoff and returns `-44` on disconnect; `tp.rs` enables TCP keepalive; `torc-run.rs` drops the model and invokes public `npu::close()` before exit). Rebuilt both `--features gpu` release binaries with `0` inner-loop FP/NEON spills across `98` FITQ2 symbols and deployed byte-identical binaries to Node 0 and Node 1 (`torc-server` `1a092179...`, `torc-run` `3071ef82...`).
2. **Coordinated Restart & Post-Restart Cache Verification:** On a `1,069`-token system+tools prompt, restarting only the rank-0 service on Node 0 caused Node 1 (`torc-run`) to log `tp: peer disconnected`, cleanly close CDSP (`domain_deinit done`), auto-restart (`RestartSec=5`), rejoin over 2-rail USB4 RDMA, reach `/health` `{"status":"ok","npu":"on"}` in `73.2 s`, and restore **`1,055 / 1,069` cached tokens** from NVMe `pinned/` in **`123.25 ms`** (TTFT `6,215.3 ms -> 445.8 ms`, `13.9×`).
3. **Deployment notes:** Persistent systemd services and gateway routing were verified live in the private deployment environment (later superseded by the 3-box `PP=3` topology in [CR-631](./CR-631-torc-snapdragon-prefill-decode-remediation-and-hillclimb.md)).
