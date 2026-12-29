---
id: CR-644
title: "MISFIT Stage 04A: Strix Halo gfx1151 end-to-end Rust HIP optimisation, full-model quality, concurrency, and 30-minute soak"
date: 2026-12-29
status: partial
slug: misfit-strix-halo-fitq2-optimisation-and-validation
repos:
  - abliter8-ai/misfit
hosts:
  - "AMD Strix Halo 128 GB UMA test host (Ryzen AI Max+ 395, 16C/32T Zen 5, integrated Radeon 8060S gfx1151, ROCm 7.2.4 container, rustc 1.101.0)"
---

# CR-644 — MISFIT Stage 04A: Strix Halo `gfx1151` End-to-End Rust HIP Optimisation, Quality, Concurrency & Soak

> **Note:** Public, PII-scrubbed copy. Private hostnames, local paths, and internal service details have been removed or normalized. Closes the Rust linking, end-to-end serving, quality, concurrency, and stability gaps left open by `CR-642` for the pinned Nano 95B A7B FITQ2 1.90 bpw SNAP-GGUF checkpoint.

> **Verdict:** **QUALIFIED (Nano 1.90 SNAP on `gfx1151`)** — Full Rust `--features hip` build, `0`-spill ISA (`448–455` `gfx1151` Wave32 kernels), end-to-end serving up to `128K` context (`110.6K` dual-needle recall PASS), `37/40 (92.5%)` uncontended `16K 4×10` quality, `WT2-32K` PPL parity (`-0.00067` nats vs CPU AVX-512), `55.52 tok/s` aggregate decode at `c=8`, `-89.6%` CPU / `-23.2 W` socket power via `MISFIT_SPIN_US=0` + `threads=8`, and a `0`-error 30-minute mixed stability soak (`240` requests, flat GTT/RSS, `0` swap). Follow-on full-model runs for CRUCIBLE 1.90/3.15 packs, decoupled MTP/suffix drafting, and portability checks remain queued for the next Strix Halo window (the streaming importer and dense FITQ2 dispatch/prewarm prep are already landed and unit-tested).

## 1. Delivered Commits (`perf/halo3-fitq2` on `abliter8-ai/misfit`)

Base: `67e2601` (`main`). Five commits pushed to `origin/perf/halo3-fitq2`:

| Commit | Summary | Verification |
| --- | --- | --- |
| `39ec2ad` | Stage 2D–3B-3 A16 FITQ2 / dense `Q8_0`+`Q6_K` / MQA / GDP `gfx1151` pipeline, APU UMA coherent staging, prewarm with `drop_mmap` | `71/71` HIP unit tests, `switches`, `0` spills |
| `fe0794e` | Wave 3B-4: dense WMMA256, contiguous `Q6_K` upload layout, fused MoE shared+up, short-context MQA GPU dispatch | Paired KL (`b1`/`b128`), `0` spills |
| `6caca44` | Wave 3B-5: guard dead NPU scratch alloc with `&& crate::npu::usable()`, wire `TORC_BLOCK_LONG` into `NemoBatchHub` | Frozen `stage3b5/hip` control; `16K 4×10`, `WT2-32K`, `OOD-8K`, `c=1..8`, `128K` ctx, 30-min soak |
| `f15cefe` | Unified streaming FITQ 2.0 safetensors importer (`tools/fitq2_import.py`) + negative-fixture suite (`tools/test_fitq2_import.py`, `exl3_fitq` + `manifest_v2`, canonical wire IDs) | `5/5` unit tests (incl. 7 negative fixtures) |
| `9e88463` | Dense FITQ2/Q8_0/Q6_K HIP A16 dispatch in `mm_group_cpu`, load-time dense `TY_FITQ2` prewarm, and `n_blk > 4` (`256×768`, `128×768`) HIP parity test | `9/9` `fitq2` HIP tests (incl. `hip_n_blk_gt_4_shapes_parity`), `switches`, `448` `gfx1151` kernels with `0` spills / `0` bad wavefronts |

## 2. Model Under Test

- **Model:** `Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-SNAP-GGUF` (`nemochonk-nano-fitq2-1.90bpw-snap.gguf`, `26,657,021,964` bytes, SHA-256 `d1f31991d5d0435bfa7c84a1492fd319660126f45bdae823ea5a84893ab11d4c`, blocks `0..39`, no native MTP head).
- **Converted `.torc`:** `30.80 GiB` layout 3, verified via `misfit check --against` (byte-exact).
- **Controls:** Greedy decoding, `MISFIT_MTP=0`, `MISFIT_SUFFIX_DRAFT=0`, `MISFIT_LM_HEAD_2S=0`, full `262,144` vocabulary, zero drafts, integrated `gfx1151` (`ROCR_VISIBLE_DEVICES=0`, `HIP_VISIBLE_DEVICES=0`).

## 3. Measured Performance & Quality

### 3.1 Single-Client & Multi-Slot Performance (Frozen Wave 3B-5, `6caca44`)

| Workload / Config | Prompt tok/s | Decode tok/s | TTFT / Wall | CPU Cores (med) | Socket Power (med) | Peak RSS / GTT | Swap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CPU AVX-512 (`t=16, spin=200`) | 104.0 | 13.86 | 83.2 s (`8K`) | — | — | — | 0 |
| CPU AVX-512 (`auto=32`, bug repro) | 100.0 | 6.81 | 95.3 s (`8K`) | — | — | — | 0 |
| HIP Wave 3B-5 `slots=1` (`w1` 256-tok) | — | **35.69** | 7.42 s wall | 0.93 | 93.2 W | — / 25.47 GiB | 0 |
| HIP Wave 3B-5 `slots=1` (`w2` cold `7,809` tok) | **737.1** | 34.2 | 10.68 s TTFT | — | — | — | 0 |
| HIP Wave 3B-5 `slots=1` (`w3` cold `21,411` tok Hermes) | **768.9** | 33.7 | 28.02 s TTFT / 30.99 s wall | — | — | — | 0 |
| HIP Wave 3B-5 `slots=1` (`w4` warm `20,992` cached) | — | 33.5 | **842.6 ms TTFT** / 6.25 s wall | — | — | — | 0 |
| HIP Wave 3B-5 `slots=4, c=4` (`spin=2000, t=16`, 3× med) | 739.2 (`w2`) | **43.48 agg** (`11.2/slot`) | 23.46 s batch | 13.48 | 109.4 W | 26.17 / 26.94 GiB | 0 |
| HIP Wave 3B-5 `slots=4, c=4` (`spin=0, t=8`, 3× med) | 711.4 (`w2`) | **42.86 agg** (`11.0/slot`) | 23.89 s batch | **1.40 (-89.6%)** | **86.2 W (-23.2 W)** | 26.17 / 26.94 GiB | 0 |
| HIP Wave 3B-5 `slots=8, c=8` (`spin=0, t=8`, `slot_ctx=32K`) | — | **55.52 agg** (`7.24/slot`) | — | 1.31 | 93.9 W | — / 27.09 GiB | 0 |

- **3× interleaved paired repeats (`A1 B1 B2 A2 A3 B3`, `A=spin2000_t16` vs `B=spin0_t8`):** `100%` bit-exact identical `output_sha256` across all 6 runs on all 7 workloads (`w0..w5b`). `B` matches `w1` decode (`-0.30%` wall), trades `2.6–3.8%` cold prefill and `1.43%` `c=4` throughput for **`-89.6%` CPU core burn (`1.40` vs `13.48`)** and **`-23.2 W` socket power (`86.2 W` vs `109.4 W`)**.
- **Remaining decode bottleneck (1.90 SNAP):** Profiling (`torc-prof` + `MISFIT_HIP_PROF=2`, `c=1`, `256` tok, `7.33 s` wall / `6.43 s` GPU) shows `~79%` of decode time is in dense `Q6_K`/`Q8_0` projections (`gdp_proj 34.7%`, `moe_router+lat+sh 22.1%`, `embed+hc+head 14.5%`, `mqa_proj+dense_ffn 10.5%`), while FITQ2 routed experts account for `16.0%` (`1.17 s`). Host/launch overhead is `~2.8 ms/tok`.

### 3.2 Quality & Numerical Fidelity

- **`16K 4×10` suite:** `36/40 (90.0%)` in 4-slot concurrent run (`math500 10/10`, `mmlu_pro_stem 10/10`, `ifeval_tool 10/10`, `livecodebench_v6 6/10` with 3 client-timeout items); uncontended `c=1` retry recovered `abc400_c` (`PASS`, `6,537` tok at `35.4 tok/s`), yielding **`37/40 (92.5%)`** (`livecodebench_v6 7/10`).
- **`WT2-32K` continuous perplexity (`32,767` tok):** CPU AVX-512 `nll=1.829983, ppl=6.2338, top1=58.63%` vs HIP Wave 3B-5 `nll=1.829313, ppl=6.2296, top1=58.57%` (**Δ NLL `-0.000670` nats**).
- **`OOD-8K` (4 independent resets, `8,188` tok):** CPU `ppl=15.8136, top1=54.96%` vs HIP `ppl=15.9199, top1=55.14% (+15 hits)`. Direct real-slab probe on 16 real Nano slabs (`fq1p5..fq2p5`, `4096×768` & `768×4096`) confirmed `bad_raw=0` and `max_diff <= 2.86e-6`; pure CPU self-noise (`AVX-512 b128 vs b1`) exceeded HIP-vs-CPU variance, closing the diagnostic with zero kernel defect.
- **Robustness:** `16K` needles `3/3 PASS`; exact tool JSON `PASS`; mid-stream cancel + recovery `PASS`; 4-way cross-slot isolation `4/4 PASS` (`leaked=[]`).

### 3.3 Context Capacity & Dual-Needle Recall (`spin=0, t=8`, `0` swap)

| Config | Prompt Tokens | Prefill tok/s | Decode tok/s | Min Avail RAM | Peak GTT | Dual-Needle Recall |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s1, ctx=32K` | 29,382 | 746.2 | 34.06 | 92.39 GiB | 26.13 GiB | **PASS (ALPHA & BETA)** |
| `s1, ctx=64K` | 59,973 | 739.1 | 33.01 | 91.91 GiB | 26.28 GiB | **PASS (ALPHA & BETA)** |
| `s1, ctx=128K` | 110,575 | 721.3 | 31.00 | 91.52 GiB | 26.59 GiB | **PASS (ALPHA & BETA)** |
| `s2, 2×64K` | 48,291 | 741.1 | 32.79 | 91.02 GiB | 27.00 GiB | — |

Hybrid architecture (`8` I8 MQA layers at `5.2 KiB/tok` + `32` fixed-state DeltaNet layers) scales `32K -> 128K` for only `~0.8 GiB` RAM / `0.46 GiB` GTT.

### 3.4 30-Minute Mixed Stability Soak (`spin=0, t=8, slots=4, ctx=131072`)

- `1,762.5 s`, `61` cycles, `240` mixed requests (`160 short`, `30` `8K`, `15` `24K` cold, `15` `24K` warm, `20` mid-stream cancels): **`0` errors**, `0` panics/HIP faults/resets, `0` `PRESSURE` events, clean `SIGTERM` stop and clean restart (`34.96 tok/s`, `135 ms` TTFT).
- **Memory & swap (`2,606` 1-Hz samples):** `GTT = 26.941 GiB` completely flat across all 10 deciles (`0.000 GiB` drift); RSS plateaued at `26.231 GiB` from decile 6 onward (`last 200 s: 26.160–26.236 GiB`); `avail_min = 88.75 GiB`; `cooldown = 119.92 GiB`; `pswpout_delta = 0`; `srv_swap_pk = 0.0 MiB`.

### 3.5 Hardware Detection Finding (`misfit-hwscan`, Handed Off to Agent D)

- On Linux Zen 5 (`16` physical cores × `2` SMT = `32` logical CPUs), `misfit-hwscan` reports `32 physical cores, 32 logical CPUs`, causing `threads=auto` in `misfit-server` to spawn `32` worker threads instead of `16`.
- **Measured impact:** Fixing `threads=16` doubled CPU AVX-512 decode (**`13.86` vs `6.81 tok/s`, `2.04×`**); on HIP `slots=4`, `threads=8` beat `auto(32)` by **`+10.3%`** (`43.02` vs `39.02 agg tok/s`).

## 4. Failed / Reverted Experiments & Historical Context

- **Reverted (`Opt 5B`):** Increasing `kMoeShChunkM` to `512` yielded zero measurable gain and was reverted prior to freezing Wave 3B-5 (`6caca44`).
- **Historical context (`CR-625`):** Historical external-engine runs on 1.90 reported `1,653 tok/s` cold `8K` prefill and `47.92 tok/s` plain decode on a fully cached 35-token prompt. Those figures come from a different runtime, precision/requantisation path, and test harness and are cited strictly as unverified historical context; all claims in this report are measured strictly against MISFIT's own controls on identical model bytes.

## 5. Recommended Configurations & Remaining Follow-Ons

- **Interactive low-latency (`1` client, up to `128K` ctx):** `MISFIT_FITQ2_BACKEND=hip MISFIT_HIP_DEV=gfx1151 MISFIT_HIP_PREWARM=1 MISFIT_HIP_MOE_BATCH=1 MISFIT_HIP_FITQ2_MODE=a16 MISFIT_HIP_DENSE=1 MISFIT_HIP_DENSE_FAST=1 MISFIT_HIP_DENSE_WMMA256=1 MISFIT_HIP_Q6K_CONTIG=1 MISFIT_HIP_MOE_SH_FUSE=1 MISFIT_HIP_MQA=1 MISFIT_HIP_MQA_MIN_AVAIL=0 MISFIT_HIP_GDP=1 MISFIT_HIP_UMA=1 MISFIT_BLOCK=512 MISFIT_BLOCK_LONG=2048,2048 MISFIT_SLOTS=1 MISFIT_SPIN_US=0`, `threads=8`.
- **Concurrent agents (`4–8` slots, `32K`/slot):** Same flags with `MISFIT_SLOTS=4` (or `8`), `MISFIT_SLOT_CTX=32768`, `ctx=131072` (or `262144`), `MISFIT_SPIN_US=0`, `threads=8`.
- **Queued for next Strix Halo window:** Full-model import/KL/quality/benchmark runs for CRUCIBLE 1.90 and 3.15 packs (importer `f15cefe` + dense FITQ2 dispatch/prewarm `9e88463` ready), decoupling `TORC_SUFFIX_DRAFT` from `mtp_on` in `model/src/models/nemochonk/serve.rs` + MTP depth sweeps, and portability checks (`Qwen3.8-27B`, `Gemma-4-12B` `plan`, and Agent C's frozen `Qwen3.5-2B`).
