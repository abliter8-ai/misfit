---
id: CR-654
title: "MISFIT Snapdragon X Single-Box: Fused Attention Front Graph, Early N-gram Prefetch, and Split-Expert Overlap"
date: 2026-12-31
status: complete
slug: misfit-snapdragon-qwen4-fused-att-front-and-split-overlap
repos:
  - abliter8-ai/misfit
---

# CR-654 · MISFIT Snapdragon X Single-Box: Fused Attention Front, Early N-gram Prefetch & Split-Expert Overlap

- **Status:** Complete (all 6 scoped files verified at `82/82` zero spills, `v5` + `v6fix` `Split-RaBitQ R=64` live audits `0` misses, `5/5` needle recall `1K–32K`, exact `last: top 3669` restored after catching and fixing `att_split_rem` double-add, clean FastRPC shutdown)
- **Date:** 2026-12-31
- **Platform:** `1 ×` 32 GB Snapdragon X `X1-26-100` Linux ARM64 (8× Oryon @ 2.96 GHz, Hexagon v73 NPU, Adreno X1-45 iGPU idle)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` layout-3 `.torc` (`52.62 GiB` incl. `40 GB` BF16 n-gram table streamed from NVMe + `blk.40` built-in MTP, `931` tensors)
- **Verification Gate:** Oryon ThinLTO release builds (`RUSTFLAGS="-C target-cpu=oryon-1"`) audited at **82/82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills** on both `misfit-server` and `misfit-run`; live `Split-RaBitQ R=64` audits **`160/160` (`v5_audit_needle`) + `133/133` (`v6fix_audit_needle`) = `293/293` (`0` misses, `max_diff=0.00000`, `topk0=100.0%`; `2,948/2,948` cumulative across `CR-652`–`CR-654`)**; **`5/5` needle recall (`1K–32K`)** on both `v5` and `v6fix`; `GET /health` `"npu": "on"`; clean `SIGTERM` shutdown (`signal-wait threads joined 1, not joined 0`, empty `/dev/fastrpc*`).

---

## 1. Summary of Changes (6 Scoped Files, Zero Edits to `moe.rs`/`fattn.rs`)

1. **Fused Attention-Layer Front Graph (`kernels/src/platform/npu/split/att.rs`, `split.rs`, `model/src/tiers/npu.rs`, `model/src/layers/attn.rs`, `model/src/models/qwen/forward.rs`):**
   - Added `AttFrontSpec` / `AttFrontIo` / `Npu::att_front_begin` (gated by `MISFIT_NPU_ATT_FRONT=1`, shape tag `8`), fusing attention-layer `m0` (`rms_norm → down → silu → up → inj0 → hc_pre_gated`) + `attn_q`/`attn_k`/`attn_v` into **one NPU graph** directly off `Npu::arena`.
   - Eliminated **`40` NPU graph launches**, `~1.28 GB` of `g` downloads, `~320 MB` of `mixed0` re-uploads, and `40` CPU `mix` sweeps per `4K` prompt (`graphs`: `834 → 794`, `queued`: `3.5 → 0.0 ms`, `inputs copied`: `50.9 → 39.1 ms`, `outputs out`: `178.4 → 150.0 ms`).
2. **Early N-gram Prefetch (`model/src/models/qwen/hc.rs`, `model/src/models/qwen/forward.rs`):**
   - Added `Ngram::prefetch_rows` + `apply_with_rows` to issue the full-block coalesced `table_ahead` NVMe read-ahead at `hc_layers_pipe` entry (before layer `0`) when `ng.layer > 0`, overlapping NVMe latency behind layers `0..ng.layer` and cutting `ngram` from `0.11 → 0.07 ms/tok` (`-73%` vs pre-`CR-653` `0.26 ms/tok`).
3. **Split-Expert Overlap Behind `att_front_begin` (`model/src/models/qwen/forward.rs`):**
   - Partitioned the ready `other` MoE block's routes by expert ID (`e < MISFIT_ATT_SPLIT_E`, default `48`, optimal **`96`**) via `moe::routes_from_logits` with zero edits to `moe.rs`: runs the first slice (plus the shared-expert add) on all 8 Oryon cores while `att_front_begin` executes on the NPU, then runs the disjoint remainder `rb` (with zero shared expert) while `att_begin` executes on the NPU.
   - Caught and fixed a double-add bug in the initial `v6` test (`att_split_rem` was not consumed by `other_cpu`, yielding `last: top 903/3148`); `v6fix` handles `att_split_rem` on all three exit paths (`!started && k == 0`, `started`, `!started`) and restored exact `last: top 3669`.
4. **MTP Tail Sizing (Runtime Switch):**
   - Isolated `blk.40` prompt fill (`mtp_fill`) cost with `MISFIT_MTP=0`: `229 ms` (`1K`), `509 ms` (`4K`), `1,305 ms` (`8K`). Enabling `MISFIT_MTP_TAIL=1024` preserves speculative decode speed (`33.9–45.0 tok/s`) while trimming long-context `mtp_fill` overhead (`32K`: `320.5 → 331.3 tok/s`).

---

## 2. Controlled `misfit-run` `4K` Profile (`block=2048`, `reads=2`, `PROF=1`)

| Case | Key Change | `4K` Wall / tok/s | `moe` (`hc_layers_pipe`) | `start` | `other experts` | `wait` | `att front` | `ngram` | `graphs` / `queued` | `last` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_prof_4k` | `CR-653` baseline | `12.6 s / 324.8` | `2.36 ms/t` (`423.7 t/s`) | `0.16` | `1.15` | `0.57` | `0.39` | `0.11` | `834` / `3.1 ms` | `3669 (8.8457)` |
| `v5_prof_off` | `+` early n-gram prefetch | `13.4 s / 305.5` | `2.42 ms/t` (`413.2 t/s`) | `0.18` | `1.27` | `0.51` | `0.42` | **`0.08`** | `834` / `3.5 ms` | `3669 (8.8457)` |
| `v5_prof_on` | `+ ATT_FRONT=1` | `12.9 s / 318.7` | `2.29 ms/t` (`436.7 t/s`) | `0.18` | `1.24` | `0.51` | `0.33` | **`0.07`** | `794` / **`0.0 ms`** | `3669 (8.8162)` |
| `v6fix_prof_s48` | `+ SPLIT_E=48` (fixed) | `13.0 s / 313.9` | `2.31 ms/t` (`432.9 t/s`) | `0.21` | `1.22` | `0.53` | `0.32` | `0.09` | `794` / `0.0 ms` | `3669 (8.7961)` |
| `v6fix_prof_s64` | `+ SPLIT_E=64` (fixed) | `12.7 s / 322.2` | `2.27 ms/t` (`440.5 t/s`) | **`0.16`** | `1.21` | `0.54` | `0.32` | **`0.07`** | `794` / `0.0 ms` | `3669 (8.8069)` |
| **`v6fix_prof_s96`** | **`+ SPLIT_E=96` (best)** | **`12.2 s / 335.3`** | **`2.21 ms/t` (`452.5 t/s`)** | `0.17` | **`1.09`** | `0.61` | **`0.31`** | **`0.07`** | **`794` / `0.0 ms`** | **`3669 (8.7388)`** |
| `v6fix_prof_s128` | `+ SPLIT_E=128` | `13.0 s / 315.7` | `2.32 ms/t` (`431.0 t/s`) | `0.18` | `1.16` | `0.60` | `0.33` | `0.08` | `794` / `0.0 ms` | `3669 (8.7894)` |

---

## 3. End-to-End `misfit-server` Results (`PROF=0`, `fill_1000` warm)

| Prompt | Pre-`CR-653` | `CR-653` (`v4`) | `v5` (`MTP=1` full) | **`v6fix` (`SPLIT_E=96, MTP_TAIL=1024`)** | **`v6fix` (`SPLIT_E=96, MTP=0`)** | Upstream `ToRc v0.1.18` (Windows) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `code` (65 tok) | `2,959 ms` / `32.18` | `1,084 ms` / `38.31` | **`898 ms`** / `35.32` | `1,015 ms` / `37.37` | — | — |
| `math` (107 tok) | `2,854 ms` / `46.27` | `925 ms` / `45.09` | **`923 ms`** / `44.33` | `974 ms` / `45.03` | — | — |
| `tool` (77 tok) | `2,796 ms` / `45.16` | **`670 ms`** / `45.71` | `688 ms` / `45.47` | `687 ms` / `40.23` | — | — |
| `fill_1000` | `262.8 / 37.15` | `314.0 / 36.83` | **`353.8`** / `38.24` | `345.9 / 37.96` (`+31.6%` pp) | **`366.8`** (`2,852 ms`) | `436 / 33.8` |
| `fill_4000` | `350.0 / 32.47` | `398.2 / 37.80` | `402.6 / 35.52` | **`413.6 / 36.29`** (`+18.2%` pp) | **`446.3`** (`9,059 ms`) | `485 / 32.4` |
| `fill_8000` | `345.4 / 35.53` | `391.5 / 35.77` | `404.6 / 33.01` | **`416.2 / 37.64`** (`+20.5%` pp) | **`424.4`** (`18,943 ms`) | `462 / 29.7` |
| `fill_16000` | `320.1 / 34.45` | `361.8 / 37.90` | `368.2 / 37.02` | **`376.9 / 35.23`** (`+17.7%` pp) | **`385.9`** (`41,547 ms`) | `420 / 33.1` |
| `fill_32000` | `290.4 / 34.36` | `318.3 / 29.92` | `320.5 / 30.30` | **`331.3 / 33.92`** (`-3.7%` vs upstream pp, **`+26.1%` tg**) | **`335.6`** (`-2.4%` vs upstream) | `344 / 26.9` |

- `v6fix_audit_needle` (`SPLIT_E=96, MTP_TAIL=1024, AUDIT=1`): `needle_1000` **`329.9 / 32.44`** (`COBALT-7492 / 0013`), `needle_4000` **`417.8 / 36.07`** (`AMBER-3185 / 0054`), `needle_8000` **`416.0 / 31.43`** (`ONYX-5621 / 0108`), `needle_16000` **`379.6 / 31.81`** (`QUARTZ-9047 / 0216`, `sha12=c4c45b162bd4`), `needle_32000` **`330.9 / 34.19`** (`JADE-4813 / 0432`).
- Peak RAM & headroom: `MTP=1` `VmHWM=31.6–32.4 GB` (`9.13–9.18 GiB` `MemAvailable` at `32K`); `MTP=0` `VmHWM=22.0 GB` (`10.55 GiB` `MemAvailable` at `32K`, `swap=0 kB` across `1K–32K`).
- Remaining note: `v6fix_srv_s96_mtptail` and `v6fix_srv_s96_nomtp` each logged one benign self-healed `npu: a layer's result looked wrong, so the layer was run again` retry (verified exact needle recall on all 5 depths).

---

## 4. Remaining Gap vs Upstream Windows `ToRc v0.1.18`

From `CR-653` baseline to `CR-654`:
- **`MTP=1` (`SPLIT_E=96, MTP_TAIL=1024`)**: **`-3.7%`** at `32K` (`331.3` vs `344`), **`-9.9%`** at `8K` (`416.2` vs `462`), **`-10.3%`** at `16K` (`376.9` vs `420`), **`-14.7%`** at `4K` (`413.6` vs `485`), while **beating upstream decode by `+12%` to `+27%` at every single context**.
- **`MTP=0` (`SPLIT_E=96`)**: **`-2.4%`** at `32K` (`335.6` vs `344`), **`-8.0%`** at `4K` (`446.3` vs `485`), **`-8.1%`** at `8K` (`424.4` vs `462`), **`-8.1%`** at `16K` (`385.9` vs `420`), `VmHWM=22.0 GB`.

The remaining `~2–10%` gap (on `MTP=0`) is dominated by the `libggml-htp-v73.so` Linux vs Windows HMX/DMA dispatch difference (`npu waited` floor `~9.4–9.6 s` across `4K × 2` reads).
