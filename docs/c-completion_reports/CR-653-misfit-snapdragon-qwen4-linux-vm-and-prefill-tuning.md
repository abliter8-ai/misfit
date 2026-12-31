---
id: CR-653
title: "MISFIT Snapdragon X Single-Box: Linux VM Hooks, Hexagon NPU Async Queueing, N-gram Batching, and Overlapped QSA Prefill"
date: 2026-12-31
status: complete
slug: misfit-snapdragon-qwen4-linux-vm-and-prefill-tuning
repos:
  - abliter8-ai/misfit
---

# CR-653 · MISFIT Snapdragon X Single-Box: Linux VM Hooks, Async Queueing, N-gram Batching & Overlapped QSA Prefill

- **Status:** Complete (all 6 source changes verified with zero spills, debug unit tests green, live `Split-RaBitQ R=64` audit `584/584` `0` misses, `5/5` needle recall `1K–32K`, clean FastRPC shutdown)
- **Date:** 2026-12-31
- **Platform:** `1 ×` 32 GB Snapdragon X `X1-26-100` Linux ARM64 (8× Oryon @ 2.96 GHz, Hexagon v73 NPU, Adreno X1-45 iGPU idle)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` layout-3 `.torc` (`52.62 GiB` incl. `40 GB` BF16 n-gram table streamed from NVMe + `blk.40` built-in MTP, `931` tensors)
- **Verification Gate:** Oryon ThinLTO release builds (`RUSTFLAGS="-C target-cpu=oryon-1"`) audited at **82/82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills** on both `misfit-server` and `misfit-run`; debug unit tests (`rabitq_head` `2/2`, `lm_head_2s_exact_matches_full_argmax` `1/1`, `rec_band_fusion_bit_exact` `1/1`, `q8_*` `7/7`, `switches` `1/1`) **12/12 PASS**; live `Split-RaBitQ R=64` audit **`584 / 584` (`0` misses, `max_diff=0.00000`, `topk0=100.0%`; `2,655 / 2,655` cumulative with `CR-652` and `CR-651`)**; **`5 / 5` needle recall (`1K–32K`)**; `GET /health` `"npu": "on"`; clean `SIGTERM` FastRPC release (`signal-wait threads joined 1, not joined 0`, empty `/dev/fastrpc*`).
- **Attributions:** Subspace-Deflated Split-RaBitQ and the MTP smart vocab-filter draft-head concept originated with **Cheblan (`fastasfuck` / FAF)** and were implemented independently in MISFIT with zero AGPL code reused.

---

## 1. Executive Summary

Following `CR-651`, single-box Linux `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` beat upstream Windows `ToRc v0.1.18` on decode across `1K–32K` but trailed substantially on prompt processing and short-prompt latency while peaking at `37.23 GB` `VmHWM` on a 32 GB box.

Profiling and systematic one-knob A/B sweeps isolated six high-impact fixes across **6 scoped files** (`+496 / -180`, zero edits to shared `fattn.rs`/`moe.rs` files):

1. **Linux VM hooks (`model/src/runtime/weights.rs`):** `drop_pages()` and `table_ahead()` were Linux no-ops. Implemented `madvise(MADV_DONTNEED)`, post-`klay` `posix_fadvise(POSIX_FADV_DONTNEED)`, and sorted/coalesced parallel `madvise(MADV_WILLNEED)` in `table_ahead()`, cutting peak `VmHWM` from **`37.23 → 28.58 GB` (`-8.65 GiB`)** and reducing `32K` swap delta to **`0`** (`9.01–9.14 GiB` `MemAvailable` at `32K`).
2. **Hexagon runtime tuning (env-controlled):**
   - `GGML_HEXAGON_OPPOLL=0`: stops spinning an Oryon core during NPU waits (`other experts` `1.27 → 1.16 ms/tok`, `-9%`).
   - `MISFIT_NPU_LAYER=rec,hcl,att,moe` (dropping `ix` off NPU): CPU BF16 indexer projections are `2.6×` faster than NPU round-trips (`indexer` `0.21 → 0.08 ms/tok`, `-62%`; `att front` `0.61 → 0.47 ms/tok`, `-23%`).
   - `MISFIT_NPU_HOT=0`: prevents explicit `MISFIT_NPU_LAYER` from disabling `overlap_default()`'s hot-expert suppression and keeps NPU mappings at `1,608 MiB` (`0` hot experts) safely below Purwa's `~2 GiB` SMMU ceiling.
   - `MISFIT_NPU_MIN_N=128`: skips `~401` tiny synchronous NPU round-trips on prompts `< 128` tokens (`hc_layers` path), cutting short-prompt TTFT by **`2.7×–4.2×`**.
3. **Async graph queueing & fused parallel SSM scaling (`kernels/src/platform/npu/split/rec.rs`, `split/att.rs`):** Extended `MISFIT_NPU_ASYNC_QUEUE=1` to `rec_begin` (plus retry) and `att_begin` (`queued` **`575.0 → 3.1 ms`, `-99.5%`**), and replaced single-threaded `2 MiB` `mmap`/`munmap` `ssm * LIFT` / `ssm / LIFT` copies with zero-allocation parallel fused `scale_copy_f32` directly to/from graph tensor buffers (`inputs copied` `67.9 → 42.6–51.9 ms`).
4. **Parallel zero-alloc QSA indexer (`model/src/layers/attn.rs`):** Parallelized `i8_row` quantization across `n` rows and moved `dots` / `ord` scratch vectors to `thread_local!` buffers inside `par_for` (exact same math, zero per-chunk/per-token heap allocations).
5. **Overlapped NPU `q/k/v` + CPU QSA indexer (`model/src/layers/attn.rs`, `model/src/models/qwen/forward.rs`):** Added `attn_front_overlapped` using `npu::apply_begin` / `finish` with a drop guard so the CPU runs `qsa_prepare` (`0.10 ms/tok`) **in parallel** with NPU `q/k/v` (`0.17 ms/tok`) whenever `ix` runs on CPU.
6. **N-gram outer batching & coalesced prefetch (`model/src/models/qwen/hc.rs`):** Decoupled table prefetch + dequant + NPU `ple_key`/`ple_value` projections from `NG_CHUNK=64` using `NG_BATCH=2048` (`8 → 2` round-trips per `4K`, `64 → 16` per `32K`) and one full-block coalesced `table_ahead` call, skipped redundant `to_bf16` rounding on `ty==30` (`BF16`) tables, and added a zero-alloc stack path for single-token decode (`n == 1`). `hist`/conv remain strictly inside `NG_CHUNK=64` so `NG_RING=128` never wraps.

---

## 2. Controlled `misfit-run` Sweeps (`4,096` Tokens, `block=2048`, `reads=2`, `PROF=1`)

| Case | Key Change | `4K` Wall / tok/s | `moe` (`hc_layers_pipe`) | `start` | `other experts` | `wait` | `att front` | `indexer` | `ngram` | `npu waited` / graphs | `last` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mm2_op1` | `MM_SELECT=2`, `OPPOLL=1` | `14.7 s / 278.4` | `2.80 ms/t` | `0.33` | `1.27` | `0.52` | `0.61` | `0.21` | `0.26` | `11,073 ms` / `976` | `3669 (8.7666)` |
| `mm2_op0` | `OPPOLL=0` | `14.2 s / 287.9` | `2.73 ms/t` | `0.32` | `1.16` | `0.55` | `0.61` | `0.21` | `0.26` | `11,173 ms` / `976` | `3669 (8.7666)` |
| `mm0_op0` | `MM_SELECT=0` (rejected: `0/12` types) | `32.9 s / 124.3` | `7.35 ms/t` | `0.38` | `1.21` | `0.00` | `0.04` | `0.11` | `0.21` | `0 ms` / `0` | `3669 (9.0908)` |
| `mm1_op0` | `MM_SELECT=1` (rejected) | `83.5 s / 49.0` | `19.67 ms/t` | `0.67` | `1.14` | `14.88` | `2.88` | `0.40` | `0.62` | `81,694 ms` / `976` | `3669 (8.6037)` |
| `mm2_op0_noix` | `LAYER=rec,hcl,att,moe` (no `ix`) | `13.6 s / 300.8` | `2.58 ms/t` | `0.33` | `1.14` | `0.56` | `0.47` | **`0.08`** | `0.27` | `10,372 ms` / `896` | `3669 (8.8457)` |
| `fus_dma` | `OPFUSION=1, DMA64=1` (rejected) | `13.8 s / 296.7` | `2.63 ms/t` | `0.32` | `1.17` | `0.55` | `0.50` | `0.09` | `0.26` | `10,301 ms` / `896` | `3669 (8.8457)` |
| `batch_fus` | `OPBATCH=1` (rejected) | `71.7 s / 57.2` | `16.70 ms/t` | `14.23` | `1.22` | `0.04` | `1.12` | `0.10` | `0.26` | `8,169 ms` / `896` | `3669 (8.8457)` |
| `gdn0` | `GDN_SELECT=0` (rejected: unsupported) | `32.9 s / 124.5` | `4.50 ms/t` | `0.21` | `0.62` | `0.03` | `0.05` | `0.11` | `0.23` | `7,177 ms` / `661` | `3669 (8.9681)` |
| `gdn1` | `GDN_SELECT=1` (rejected) | `25.7 s / 159.4` | `5.53 ms/t` | `0.31` | `1.13` | `3.52` | `0.49` | `0.08` | `0.26` | `22,954 ms` / `896` | `3669 (8.7872)` |
| `gdn2` | `GDN_SELECT=2` | `13.3 s / 307.7` | `2.59 ms/t` | `0.32` | `1.17` | `0.54` | `0.47` | `0.09` | `0.26` | `10,275 ms` / `896` | `3669 (8.8457)` |
| `fa0` | `FA_SELECT=0` (rejected: unsupported) | `17.0 s / 240.8` | `3.40 ms/t` | `0.42` | `0.93` | `0.46` | `0.04` | `0.10` | `0.26` | `10,692 ms` / `924` | `3669 (8.7703)` |
| `npu_w8a8_ok` | `W8A8_MIN=0` w/ `MM_SELECT=2` (flat) | `13.5 s / 302.7` | `2.57 ms/t` | `0.31` | `1.14` | `0.56` | `0.47` | `0.08` | `0.26` | `10,380 ms` / `896` | `3669 (8.8457)` |
| `v2_async` | `ASYNC_QUEUE=1` + fused `ssm` + `qsa` | `14.0 s / 293.4` | `2.64 ms/t` | `0.31` | `1.20` | `0.53` | `0.51` | `0.09` | `0.26` | `10,788 ms` / `896` | `3669 (8.8457)` |
| `v2_nomoe` | `LAYER=rec,hcl,att` (rejected) | `14.1 s / 289.5` | `2.71 ms/t` | `0.31` | `1.62` | `0.17` | `0.52` | `0.10` | `0.26` | `9,367 ms` / `904` | `13 (8.9043)` |
| `v3_prof_4k` | `+ NG_BATCH=512` + coalesced prefetch | `13.8 s / 297.1` | `2.57 ms/t` | `0.25` | `1.30` | `0.47` | `0.46` | `0.09` | `0.20` | `9,940 ms` / `840` | `3669 (8.8457)` |
| **`v4_prof_4k`** | **`+ NG_BATCH=2048` + `attn_front_overlapped`** | **`12.6 s / 324.8`** | **`2.36 ms/t` (`423.7 t/s`)** | **`0.16`** | **`1.15`** | `0.57` | **`0.39`** | `0.10` (hidden) | **`0.11`** | **`9,879 ms` / `834`** | **`3669 (8.8457)`** |

- `queued` dropped from **`575.0 ms` → `3.1 ms` (`-99.5%`)** with `MISFIT_NPU_ASYNC_QUEUE=1`.
- `v3_prof_n65` explained the `~2.7 s` short-prompt cliff: `65` tokens triggered `803` graphs (`~401`/read) through `hc_layers` because `hc_layers_pipe` starts at `n >= 128`. Setting `MISFIT_NPU_MIN_N=128` eliminates those synchronous round-trips.

---

## 3. End-to-End `misfit-server` Progression (`PROF=0`, `1K–32K`, `temperature=0`, `enable_thinking=false`)

Settings for final `v4`: `MISFIT_NPU=1`, `MISFIT_NPU_MAX_MB=1800`, `GGML_HEXAGON_POWER_MODE=burst`, `GGML_HEXAGON_MM_SELECT=2`, `GGML_HEXAGON_OPPOLL=0`, `MISFIT_NPU_MIN_N=128`, `MISFIT_NPU_HOT=0`, `MISFIT_NPU_LAYER=rec,hcl,att,moe`, `MISFIT_NPU_ASYNC_QUEUE=1`, `MISFIT_NPU_PIPE=1`, `MISFIT_NPU_PIPE_ATT=1`, `MISFIT_NPU_SHARE=1`, `MISFIT_NPU_ATT_SPAN=24576`, `MISFIT_BLOCK=2048`, `MISFIT_BLOCK_LONG=2048,2048`, `MISFIT_CPU_FAST=1`, `MISFIT_KLAY_IQ3=1`, `MISFIT_KLAY_IQ2=1`, `MISFIT_KLAY_IQ2H=0`, `MISFIT_LM_HEAD_RABITQ=1` (`Act-PCA R=64`), `MISFIT_PIN=1`, `MISFIT_SPIN_US=2000`.

| Prompt | Pre-`CR-653` (`lvm`) | `v2` (`HOT=0, OPPOLL=0, noix, async`) | `v3` (`+ NG_BATCH=512`) | **`v4` (`+ MIN_N=128, NG_BATCH=2048, overlap`)** | Upstream `ToRc v0.1.18` (Windows) | `v4` vs Upstream (pp / tg) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `code` (65 tok) | `2,959 ms` / `32.18` | `2,807 ms` / `30.69` | `2,713 ms` / `35.91` | **`1,084 ms` / `38.31`** (`2.73×` TTFT) | — | — |
| `math` (107 tok) | `2,854 ms` / `46.27` | `2,736 ms` / `41.98` | `2,715 ms` / **`52.19`** | **`925 ms` / `45.09`** (`3.09×` TTFT) | — | — |
| `tool` (77 tok) | `2,796 ms` / `45.16` | `2,639 ms` / `43.15` | `2,672 ms` / `43.98` | **`670 ms` / `45.71`** (`4.17×` TTFT) | — | — |
| `fill_1000` (1,046) | `262.8 / 37.15` | `293.8 / 32.98` | `310.3 / 40.19` | **`314.0 / 36.83`** (`3,331 ms`) | `436 / 33.8` | `-28.0%` / **`+9.0%`** |
| `fill_4000` (4,043) | `350.0 / 32.47` | `363.8 / 30.44` | **`398.5` / `40.76`** | **`398.2 / 37.80`** (`10,153 ms`) | `485 / 32.4` | `-17.9%` / **`+16.7%`** |
| `fill_8000` (8,039) | `345.4 / 35.53` | `355.3 / 37.06` | `385.6 / 39.31` | **`391.5 / 35.77`** (`20,536 ms`) | `462 / 29.7` | `-15.3%` / **`+20.4%`** |
| `fill_16000` (16,031) | `320.1 / 34.45` | `327.6 / 40.49` | `351.0 / 37.94` | **`361.8 / 37.90`** (`44,313 ms`) | `420 / 33.1` | `-13.9%` / **`+14.5%`** |
| `fill_32000` (32,015) | `290.4 / 34.36` | `292.7 / 38.86` | `311.2 / 33.77` | **`318.3 / 29.92`** (`100,596 ms`) | `344 / 26.9` | **`-7.5%`** / **`+11.2%`** |

### Rejected Configurations (32 GB Linux SMMU / Swappiness Limits)
- `MISFIT_BLOCK=512, BLOCK_LONG=1024,4096`: `168.6–260.9 tok/s` (cuts tokens/expert into slower `nv=8` regime).
- `MISFIT_BLOCK_LONG=4096,8192` + `NPU_SHARE=1` + `ATT_SPAN=24576` (or `16384`): trips Purwa's `~2 GiB` SMMU IOVA pool (`fastrpc_mmap failed`) at `fill_16000`.
- `MISFIT_KLAY_IQ2H=1` alongside `vm.swappiness=60` and `MADV_WILLNEED`: swapped `2.8 GB` at `32K` despite `6.25 GiB` `MemAvailable`. Keeping `IQ2H=0` keeps `VmSwap` flat (`0` swap delta across `1K–32K`).

---

## 4. Verification Gates (`v4`)

- **Spill audit (`scripts/check-fitq2-spills.py`):** `82/82` ARM64 FITQ2 symbols, **0 inner-loop FP/NEON spills** on both `misfit-server` and `misfit-run`.
- **Debug unit tests:** `rabitq_head` (`2/2`), `lm_head_2s_exact_matches_full_argmax` (`1/1`), `rec_band_fusion_bit_exact` (`1/1`), `q8_*` (`7/7`), `switches` (`1/1`) — **12/12 PASS**.
- **Live `Split-RaBitQ R=64` audit (`v4_audit_needle`, `AUDIT=1`):** **`584 / 584` (`0` misses, `max_diff=0.00000`, `topk0=100.0%`; `2,655 / 2,655` cumulative across `CR-652`, `CR-651`, and `CR-653`)**.
- **Needle recall (`1K–32K`):** **`5 / 5 PASS`**:
  - `1K` (`302.5 / 45.12`): `COBALT-7492`, Record `0013`
  - `4K` (`398.3 / 39.19`): `AMBER-3185`, Record `0054`
  - `8K` (`392.7 / 21.63`): `ONYX-5621`, Record `0108`
  - `16K` (`363.1 / 37.71`): `QUARTZ-9047`, Record `0216` (`sha12=c4c45b162bd4`, identical to `CR-651`)
  - `32K` (`318.6 / 37.03`): `JADE-4813`, Record `0432`
- **Memory & FastRPC:** `VmHWM=28.58 GB` (`v4_audit_needle`), `VmSwap=100.3 → 100.1 MB` (`0` swap delta), `MemAvailable=9.14 GiB` at `32K`, `GET /health` `"npu": "on"`, zero layer retries, clean `SIGTERM` (`signal-wait threads joined 1, not joined 0`), empty `/dev/fastrpc*`.

---

## 5. Remaining Gap to Upstream `ToRc v0.1.18` Windows Prefill

`v4` beats upstream decode across every context (`+9%` to `+20%`) and closed the prefill gap to **`-7.5%` at `32K`** (`318.3` vs `344`) and **`-14%` to `-18%` at `4K–16K`** (`398.2` vs `485`). The remaining `~0.35–0.45 ms/tok` at `4K` sits in:
1. `att front` `mix_open` (`inject 0.13 ms/tok`) + `q/k/v` (`0.17 ms/tok`) submitted as two separate NPU graphs across `10` attention layers (`40` round-trips per `4K` read).
2. `ngram` (`0.11 ms/tok` remaining): prefetching `per_layer_token_embd` at `hc_layers_pipe` entry (before layer `0`) when `ng.layer > 0` could overlap NVMe latency behind layers `0..ng.layer`.
3. Windows vs Linux `libggml-htp-v73.so` HMX/DMA dispatch difference (`npu waited` floor `9.88 s` across `4K × 2` reads).
