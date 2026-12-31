---
id: CR-652
title: "MISFIT Snapdragon X Single-Box: Qwen4-35B-A3B GSQ-RCO (IQ3_XXS) Hill-Climb, Smart Vocab MTP, DFlash2 Showdown, and 32K NPU Survival"
date: 2026-12-31
status: complete
slug: misfit-snapdragon-qwen4-single-box-hillclimb
branch: qwen4-single-box
repos:
  - abliter8-ai/misfit
---

# CR-652 · MISFIT Snapdragon X Single-Box: `Qwen4-35B-A3B` (`GSQ-RCO IQ3_XXS`) Hill-Climb

- **Status:** Complete (single-box baseline, `BLOCK`/`NPU_SHARE` sweep, `ATT_SPAN` FastRPC arena fix, `blk.40` MTP `SmartDraftHead`, `qwen4-dflash2-q8.torc` comparison, `HC3` base-2 `exp2_cubic4` evaluation, `1,492`-token Split-RaBitQ live audit, `1K–32K` needle recall, `MTP_TAIL` A/B, and `MISFIT_SLOTS=2` concurrency check)
- **Date:** 2026-12-31
- **Platform:** `1 ×` 32 GB Snapdragon X `X1-26-100` Linux ARM64 (8× Oryon @ 2.96 GHz, Hexagon v73 NPU, Adreno X1-45 iGPU idle)
- **Model:** `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` layout-3 `.torc` (`52.62 GiB` full file incl. `40 GB` BF16 n-gram table streamed from NVMe + `blk.40` built-in MTP, `931` tensors, model ID `c63d53be69f1d12fdcd696702478af452e97bbc9da9bd792b595c9e94cf8a752`, `output.weight` `Q6_K` `[2048, 248320]` = `417.18 MB`, `ffn_gate_exps`/`ffn_up_exps` `IQ2_XXS` type 16, `ffn_down_exps` `IQ3_S` type 21)
- **Draft & Basis Artifacts:** `qwen4-dflash2-q8.torc` (`0.39 GiB`, 5-layer `Q8_0` DFlash2, model ID `90dfa63aeb6499558168b2cc3ceb0120ccf399b33c48ff7da2f5b1f69a951805`), `qwen4_35b_act_pca_r64.bin` (`512 KiB`, Act-PCA `R=64`), `qwen4_35b_act_pca_r128.bin` (`1.0 MiB`)
- **Verification Gate:** Oryon release builds (`RUSTFLAGS="-C target-cpu=oryon-1"`) audited at **82/82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills** on baseline, `SmartDraftHead`, and `HC3` binaries; debug unit tests (`rabitq_head` 2/2, `lm_head_2s_exact_matches_full_argmax` 1/1, `switches` 1/1, `dflash::tests` 2/2, `fattn::tests::q8_*` 3/3) PASS; `misfit check` PASS (`931 tensors, 10496 packs`); **`1,492 / 1,492` audited Split-RaBitQ tokens (`370.5M` exact `Q6_K` comparisons), `0` misses, `max_diff = 0.00000`, `topk0 = 100.0%`**; **`5 / 5` needle recall (`1K–32K`)**; `GET /health` `"npu": "on"`; clean `SIGTERM` release (`signal-wait threads joined 1, not joined 0`, empty `/dev/fastrpc*`) on every run.
- **Attributions:** Both **Subspace-Deflated Split-RaBitQ** and the **MTP smart vocab-filter** draft-head concept originated with **Cheblan (`fastasfuck` / FAF)** and were implemented independently in MISFIT under MIT/Apache-2.0 with **zero AGPL code reused**.

---

## 1. Executive Summary

On a single 32 GB Snapdragon X (`X1-26-100`), combining Hexagon v73 NPU whole-layer overlap (`MISFIT_NPU_PIPE=1`), **`MISFIT_BLOCK=2048` + `MISFIT_BLOCK_LONG=4096,8192` + `MISFIT_NPU_SHARE=0`**, **`MISFIT_NPU_ATT_SPAN=24576`** (with a hoisted arena-sizing fix eliminating the `388 MiB` `fastrpc_mmap` overflow at `span 27648`), **shared `SmartDraftHead` (`Q4_K`) on Qwen4's built-in `blk.40` MTP**, and **Act-PCA `R=64` Split-RaBitQ** produced:

- **Prefill (single-box `1K–32K`, NPU alive across all 41 layers):**
  - `1K`: `257.5–270.5 tok/s` (`3.87–4.06 s`)
  - `4K`: **`337.8–359.9 tok/s`** (`11.23–11.97 s`, **`+15–23%`** vs historical FITQ2 4.0 bpw `292.8`)
  - `8K`: **`335.2–346.5 tok/s`** (`23.20–23.98 s`)
  - `16K`: **`340.0–343.4 tok/s`** (`46.68–47.15 s`)
  - `32K`: **`304.5–307.2 tok/s`** (`104.27–105.15 s`, **`+24.7–25.8%`** vs initial `244.1` baseline where NPU died at `span 27648`)
- **Decode (`blk.40` MTP + `SmartDraftHead` `Q4_K` + `Split-RaBitQ R=64`):**
  - Short `code` / `math` / `tool` (`256` tok, greedy): **`41.96–42.21`** (`code`), **`45.77`** (`math`), **`50.00`** (`tool`, `92.7%` acc at `dv=131072`) — **`+28–71%`** vs full 248K MTP head (`21.4–32.9` tok/s) and **`1.6–2.2×`** faster than `qwen4-dflash2-q8.torc` (`16.2–28.5` tok/s).
  - Long-context decode: **`41.47`** (`1K`), **`35.09–38.31`** (`4K`), **`32.96–37.45`** (`16K`), **`32.69`** (`32K`) tok/s (`+39–76%` vs historical `23.56`).
- **Two-slot concurrency (`MISFIT_SLOTS=2`, `ctx=32768`, `0` steady swap-out):**
  - `2 × 4K`: `156.7 + 155.0` pp, `23.62` comb tg (`22.78` agg), `12.43 GiB` `MemAvailable`.
  - `2 × 16K`: `169.0 + 168.5` pp, **`36.35` comb tg (`33.10` agg)**, `10.26 GiB` `MemAvailable`, `VmSwap` fell `280 → 254 MB`.

---

## 2. Engineering Changes (Qwen4 single-box branch, 4 files, `+183 / -38` lines)

| File | Change | Measured Impact |
|---|---|---|
| `model/src/models/qwen/dflash.rs` | Exported `pub(crate) SmartDraftHead`, `select_smart_draft_ids`, and `build_smart_draft_head` with bucket telemetry (`special/head/tail`, `ascii<=5`, `ascii>5`, `latin/math`, `other`). | Reused cleanly by `mtp_hc.rs`; `0.07–0.12 s` build on 8 Oryon cores; `dflash::tests` 2/2 PASS. |
| `model/src/models/qwen/mtp_hc.rs` | Wired `SmartDraftHead` (`MISFIT_MTP_DRAFT_V`, `MISFIT_MTP_SMART_VOCAB`) into Qwen4's built-in `blk.40` MTP with `in_draft` deduplication and `Q4_K` quantization for dynamically `noted` rows. *(Note: legacy default already uses `0..32768` `Q6_K` + noted, not full 248K.)* | `dv=32768` `Q4_K` (`36 MiB`) cut draft chain `1.37 → 1.16–1.19 ms` (`45.77` math); `dv=65536/90112/131072` lifted acceptance to `88–92.7%` (`42.21` code, `35.09` 4K, `50.00` tool). |
| `model/src/models/qwen/forward.rs` | Hoisted `ATT_SPAN` above `npu::arena` sizing in `hc_layers_pipe` so `NPU_SHARE=1` honors `MISFIT_NPU_ATT_SPAN` instead of hardcoding `32768`. | Eliminated the `388 MiB` `fastrpc_mmap` crash at `span 27648`, keeping NPU alive through `32K`. |
| `model/src/layers/fattn.rs` | Added isolated `exp2_cubic4_q8` + `q8_weights_exp2` inside `mod neon`, invoked by `q8_flat` when `MISFIT_ATTN_FAST >= 1` (`q8_scores` pre-scaled by `LOG2_E`; exact `q8_weights` untouched). | Shaved `16K` CPU sparse `core` `0.271 → 0.264 ms/row` (`-2.6%`) and `32K` `0.444 → 0.436 ms/row` (`-1.8%`); `fattn::tests::q8_*` 3/3 PASS. |

*(Zero edits to `moe.rs`, `SWITCHES.md`, `README.md`, or `docs/c-completion_reports/README.md` to avoid conflicts with parallel Inkling work.)*

---

## 3. Single-Box `BLOCK × NPU_SHARE` Sweep (Hexagon v73 NPU, `1K–32K`)

| Config | `1K` pp / tg | `4K` pp / tg | `8K` pp / tg | `16K` pp / tg | `32K` pp / tg | `32K` NPU / Swap Note |
|---|---:|---:|---:|---:|---:|---|
| CPU-only (pre-`LD_LIBRARY_PATH` fix) | `111.7 / 34.19` | `136.9 / 35.11` | `140.1 / 26.42` | `138.7 / 37.78` | — | Reference (`1.3K–21K` needles) |
| `B=512 LONG=1024,4096 SH=0` | `177.1 / 35.55` | `174.4 / 34.57` | `254.2 / 33.32` | `239.3 / 36.82` | `212.8 / 30.31` | Alive (`253 MB` swap) |
| `B=512 LONG=1024,4096 SH=1` | `171.1 / 36.63` | `179.3 / 36.56` | `261.3 / 32.83` | `244.7 / 32.72` | — | Too slow on single-box |
| `B=1024 SH=1` | `244.1 / 35.26` | `271.3 / 39.84` | `262.1 / 28.76` | `245.0 / 29.45` | — | MoE re-read overhead |
| `B=2048 SH=1` *(default, pre-fix)* | `268.1 / 34.71` | **`348.2`** / `29.72` | `345.6 / 36.99` | `321.6 / 37.45` | `244.1 / 31.96` | **Died @ `span 27648` (`fastrpc_mmap`)** |
| `B=2048 SH=1 MAX_MB=1550` | — | `278.3 / 26.37` | — | `288.3 / 37.43` | `258.5 / 33.87` | Layers 37–39 fell back |
| `B=2048 SH=0` | `264.8 / 35.01` | `335.3 / 34.91` | `334.8 / 36.04` | `311.5 / 35.78` | `264.7 / 35.59` | Alive (`102 MB` swap) |
| `B=4096 SH=0` | — | `304.8 / 32.98` | **`346.5`** / `32.65` | **`341.1`** / `36.46` | `288.5 / 29.29` | Alive (`1.13 GB` swap spike) |
| `B=2048 SH=1 ATT_SPAN=24576 FAST=1` | **`270.5 / 41.11`** | `342.3 / 38.31` | `346.0 / 31.51` | `321.9 / 36.69` | `273.1 / 29.88` | Alive (**`3.35 GB` swap spike**) |
| **`B=2048 LONG=4096,8192 SH=0 ATT_SPAN=24576 FAST=1`** | `257.5 /` **`41.47`** | `337.8 / 37.32` | `335.2 / 33.34` | **`340.0`** `/ 32.96` | **`304.5 / 32.69`** | **Champion** (`190 MB` swap, `10.7 GiB` avail) |

**Why single-box diverges from `PP=2`:** In `PP=2` (`CR-649`), each host owns ~20 layers and benefits from `B=512/1024` to reduce pipeline bubble latency. On single-box (all 41 layers, zero pipeline bubble), `B=512/1024` re-stream the ~10.2 GB of MoE experts `2–4×` per 2K tokens, whereas `B=2048` / `LONG=4096,8192` amortizes MoE reads and eliminates the `NPU_SHARE=1` `3.35 GB` swap spike at 32K.

---

## 4. `SmartDraftHead` (`blk.40` MTP) vs `qwen4-dflash2-q8.torc` (`256` tok, greedy)

| Drafter / Head | Head Size | Chain / Draft ms | `code` tg (acc) | `math` tg (acc) | `tool` tg (acc) | `fill_4000` pp / tg (acc) |
|---|---:|---:|---:|---:|---:|---:|
| `dv=0` (legacy `0..32768` `Q6_K` + noted) | `52.5 MiB` | `1.36–1.69 ms` | `40.45` (`83.3%`) | `44.54` (`85.1%`) | `45.60` (`77.7%`) | `341.0 / 34.08` (`71.3%`) |
| **`dv=32768` (`Q4_K` smart + noted)** | `36.0 MiB` | **`1.16–1.47 ms`** | `41.96` (`81.0%`) | **`45.77`** (`79.1%`) | `46.67` (`81.5%`) | `341.6 / 31.60` (`70.2%`) |
| `dv=49152` (`Q4_K` smart + noted) | `54.0 MiB` | `1.39–1.79 ms` | `37.43` (`77.4%`) | `37.71` (`86.5%`) | `41.87` (`84.1%`) | `327.2 / 29.87` (`—`) |
| **`dv=65536` (`Q4_K` smart + noted)** | `72.0 MiB` | `~1.5 ms` | **`42.21`** (**`88.4%`**) | `44.08` (**`88.5%`**) | `44.91` (`80.9%`) | `335.2 / 32.86` (`70.6%`) |
| **`dv=90112` (`Q4_K` smart + noted)** | `99.0 MiB` | `~1.8 ms` | `40.83` (`85.4%`) | `42.46` (`88.1%`) | `47.25` (**`87.6%`**) | `337.1 /` **`35.09`** (**`77.3%`**) |
| **`dv=131072` (`Q4_K` smart + noted)** | `144.0 MiB` | `2.31–2.81 ms` | `37.24` (`87.4%`) | `39.30` (`84.9%`) | **`50.00`** (**`92.7%`**) | **`343.3`** `/ 33.19` (`72.8%`) |
| `full` (`248,320` `Q6_K`) | `397.9 MiB` | `4.94–6.00 ms` | `32.90` (`73.6%`) | `21.44` *(2.4G swap)* | `29.30` *(1.0G swap)* | `338.9 / 26.20` (`70.3%`) |
| `DFlash2` (`K=7, CONF=0`) | `398 MiB × 7` | `20.8–25.5 ms` | `12.56` (`15.2%`) | `18.16` (`25.7%`) | `13.40` (`15.7%`) | `195.3 / 10.19` (`10.5%`) |
| `DFlash2` (`K=7, CONF=0.5`) | `398 MiB × 7` | `19.7–27.4 ms` | `23.54` (`45.2%`) | `28.54` (`56.0%`) | `23.10` (`41.8%`) | `197.6 / 16.21` (`43.4%`) |

**Why `DFlash2` lost decisively:** (1) `self.dcap.is_some()` in `forward.rs` disables `hc_layers_pipe`, cutting `4K` prefill **`-42.6%`** (`341 → 195–198 tok/s`); (2) `dflash2` scores the full `248,320`-row `Q6_K` head × 7 rows + 5 layers + dynamic convs, making each draft pass **`19.7–27.4 ms`** (`~16×` slower than `blk.40` MTP's `1.16–1.47 ms`).

---

## 5. `HC3` `exp2_cubic4`, `MTP_TAIL`, Audit, Recall & Quality

- **`HC3` `exp2_cubic4` (`ATT_SPAN=8192`, profiled `FAST=0` vs `FAST=1`):**
  - `16K` prompt `attention core`: `0.271 → 0.264 ms/row` (`-2.6%`, `290.6 → 306.9 tok/s`).
  - `32K` prompt `attention core`: `0.444 → 0.436 ms/row` (`-1.8%`, `292.6 → 293.7 tok/s`).
  - **Honest verdict:** does **not** move the `ATT_SPAN=8192` crossover past NPU attention (`321.9–340.0` @ 16K), because INT8 score dot products and DRAM bandwidth dominate sparse QSA.
- **`MTP_TAIL` A/B (`16K`):** `tail=0` (`312.3 / 34.33`, `157 MB` swap) · `tail=1024` (`292.5 / 29.67`, `830 MB` swap) · `tail=2048` (**`340.0 / 32.96`**, `4.9 MB` swap) · `tail=4096` (`309.4 / 33.81`, `144 MB` swap).
- **Live `Split-RaBitQ R=64` audit (`Q6_K`, 248,320 rows, 11 replies across code/math/tool/1K–32K needles/4K+16K fills):**
  - **`1,492 / 1,492` audited decisions (`370.5M` exact `Q6_K` comparisons), `0` misses, `max_diff = 0.00000`, `topk0 = 100.0%`, `fb = 6` (`0.40%`).**
- **Needle recall (`1K–32K`):** **`5 / 5 PASS (100%)`** with exact passphrase and exact record number (`0013`, `0054`, `0108`, `0216`, `0432`), plus **`100%` identical `sha12`** (`c4c45b162bd4`) on `needle_16000` between `FAST=1` (`exp2_cubic4`) and `FAST=0` (`exp4`).
- **Peak `audit_r64_suite` rates:** `fill_4000` **`359.9 tok/s`**, `needle_32000` **`307.2 tok/s`** (`104.27 s`).

---

## 6. Recommended Single-Box Recipe (`32 GB` Snapdragon X, Linux ARM64)

Run as an unprivileged user in group `fastrpc` with `LimitMEMLOCK=infinity`, `KillSignal=SIGTERM`, `SendSIGKILL=no`, `TimeoutStopSec=45`, `GGML_HEXAGON_MBUF` unset (`256,256` default), `LD_LIBRARY_PATH` including `libcdsprpc.so`, and `ADSP_LIBRARY_PATH` pointing to the Hexagon library dir:

```sh
MISFIT_NPU=1 MISFIT_NPU_DIR=<HEXAGON_LIB_DIR> MISFIT_NPU_MAX_MB=1800 \
GGML_HEXAGON_POWER_MODE=burst MISFIT_NPU_PIPE=1 MISFIT_NPU_SHARE=0 \
MISFIT_NPU_ATT_SPAN=24576 MISFIT_CPU_FAST=1 MISFIT_ATTN_FAST=1 MISFIT_KLAY_IQ3=1 \
MISFIT_BLOCK=2048 MISFIT_BLOCK_LONG=4096,8192 MISFIT_MTP_TAIL=2048 \
MISFIT_MTP_DRAFT_V=65536 MISFIT_MTP_SMART_VOCAB=1 \
MISFIT_LM_HEAD_RABITQ=1 MISFIT_LM_HEAD_RABITQ_RANK=64 MISFIT_LM_HEAD_RABITQ_BASIS=<ACT_PCA_R64_BIN> \
MISFIT_PIN=1 MISFIT_SPIN_US=2000 MISFIT_WARM=wait \
misfit-server qwen4-35b-gsq-iq3-xxs.torc 8080 8 40960
```

*For peak short-prompt decode chain speed (`1.16 ms`), set `MISFIT_MTP_DRAFT_V=32768`; for tool JSON (`50.0 tok/s`, `92.7%` acc) or 4K prose (`35.1 tok/s`), set `90112`–`131072`. For 2-slot concurrency, add `MISFIT_SLOTS=2` with `ctx=32768`.*

**Next bottleneck (proposed in `IP-651`):** With NPU overlap hiding `deltanet`/`attention`/`norms`/`output`, **`moe` is ~86–90% of prefill (`3.07 ms/row`) and 36.8% of decode (`8.87 ms/tok`)**, and `gate`+`up` are **`IQ2_XXS` (type 16)** — which has **only 3 unique magnitudes `{8, 25, 43}` (6 signed levels)** across all 256 grid entries, yet currently executes 8 scalar table lookups per 32 weights. Adding `iq2xxs_lay4` (`vqtbl1q_s8` + `SMMLA`/`SDOT`) is the single highest-ROI follow-up.
