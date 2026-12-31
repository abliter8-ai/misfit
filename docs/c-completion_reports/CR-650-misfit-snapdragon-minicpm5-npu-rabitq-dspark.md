# CR-650 · MISFIT Snapdragon X: `MiniCPM5-15B-A2.5B` (`Q4_K_M`) with Hexagon v73 NPU, Split-RaBitQ, DSpark, and Zero-`Partials` Base-2 FlashAttention

- **Status:** Complete (architecture support, conversion, Split-RaBitQ live audit, Hexagon NPU offload, Adreno X1-45 `gqa16` Tri-Engine, zero-`Partials` base-2 FlashAttention hill-climb, DSpark + smart vocab-filter A/B, and `2×32K` concurrency)
- **Date:** 2026-12-31
- **Platform:** `1 ×` 32 GB Snapdragon X `X1-26-100` Linux ARM64 (`Node 0`, 8× Oryon @ 2.96 GHz, Hexagon v73 NPU, Adreno X1-45 iGPU / Mesa Turnip 26.0, `f16=false`, `lds=32KB`)
- **Model:** `openbmb/MiniCPM5-15B-A2.5B` (`Q4_K_M`, Apache-2.0), converted to layout-3 `.torc` (`8.49 GiB`, `334` resident tensors `0.81 GiB` + `28` MoE/dense records `7.67 GiB`, model ID `119ad3f31de886f9223e17ad2836fb8b9e67e11812daaaa3426ba3cdebc9d6b6`, file SHA-256 `f0425d8de01962140b2fbaee5425e5cedd6ed63eea4243efe2b693650cc41a43`, `output.weight` `Q6_K` `130,560` rows)
- **Drafter & Basis Artifacts:**
  - `minicpm5-15b-a2p5b-dspark-q4.torc` (`277 MiB`, `Q4_0`, SHA-256 `8d636072cbb2e55aee5c55a67db27554d524b6d59386ed5f7fb09372aec052aa`)
  - `minicpm5-15b-a2p5b-dspark-q8.torc` (`440 MiB`, `Q8_0`, SHA-256 `b42f6cb2813756f39198937f44505ffd54b303c0532b655cb138438ed01d1c52`)
  - `minicpm5-15b-a2p5b-dspark-bf16.torc` (`823 MiB`, `BF16`, SHA-256 `156e59f6f4895fb5d4e47f1a85b072680f8724efe2ae6e357a68fc8e63a3a5f9`)
  - `minicpm5-15b-a2p5b-actpca-r128.f32` (`1.0 MiB`, Mixed Act-PCA `R=128`, SHA-256 `1624660119a12fd320f21a7795584b69dd669e4a26a0c548650972b5c7e31bc1`)
- **Verification Gate:** Oryon release builds (`RUSTFLAGS="-C target-cpu=oryon-1"`, both CPU+NPU and `--features gpu`) audited at **82/82 ARM64 FITQ2 symbols, 0 inner-loop FP/NEON spills**; ARM64 unit tests (`switches`, `minicpm5_words`, `minicpm5_xml_calls_and_cdata_parse`, `values_packed_matches_f32`, `scores_packed_i8_matches_f32`, `token_gqa_i8_matches_exact`, `flash_prefill_gqa_i8_matches_exact`) PASS; **`3,463 / 3,463` Split-RaBitQ live audit (`452.1M` comparisons), `0` misses, `0.0%` OOS fallbacks**; `GET /health` `"npu": "on"`; **`VmSwap = 0 kB`** across all single- and dual-slot runs; clean `SIGTERM` FastRPC release (`signal-wait threads joined 1, not joined 0`).

---

## 1. Executive Summary

Adding `minicpm5_moe` architecture support (`openbmb/MiniCPM5-15B-A2.5B`, `Q4_K_M`, 8.49 GiB) and hill-climbing MISFIT's ARM64 `GQA-16` attention + Adreno X1-45 Vulkan shader + DSpark speculative drafter pushed a single 32 GB Snapdragon X (`X1-26-100`) past **`300 tok/s` at 16K prefill** and **`92.95 tok/s` drafted math decode**, while fitting **`2 × 34,244`-token (`68.5K` total) concurrent contexts** at **`20.27 GiB` peak RSS and `0` swap**:

- **Prompt reading (`1K–32K`, 100% needle recall, `VmSwap = 0 kB`):**
  - `1K` (`979` tok): **`622.2 tok/s`** (`1.57 s` TTFT, CPU+NPU `HC3`)
  - `4K` (`3,950` tok): **`540.4 tok/s`** (`7.31 s` TTFT, CPU+NPU `HC3`, **`+85.5%`** vs exact `FAST=0` `291.4 tok/s`)
  - `8K` (`7,975` tok): **`422.5 tok/s`** CPU+NPU / **`419.9 tok/s`** Tri-Engine (`18.88–18.99 s` TTFT)
  - `16K` (`16,061` tok): **`294.5 tok/s`** CPU+NPU / **`303.1 tok/s`** Tri-Engine (`52.98 s` TTFT, **`+61.9%`** vs pre-Stage-1 `187.2 tok/s`, **`+27.5%`** vs old paged Tri-Engine `237.7 tok/s`)
  - `32K` (`32,066` tok): **`183.4 tok/s`** CPU+NPU / **`191.4–191.6 tok/s`** Tri-Engine (`167.35–167.56 s` TTFT, **`+32.3%`** vs old paged Tri-Engine `144.7 tok/s`)
- **Single-stream plain decode (`MISFIT_KV=8`, `R=128` Split-RaBitQ, `HC3`):**
  - `1K`: **`64.76 tok/s`** · `8K`: **`56.11 tok/s`** · `16K`: **`48.10 tok/s`** · `32K`: **`37.34 tok/s`**
- **DSpark `Q4_0` + smart vocab-filter (`K=3`, `HC3`, 100% byte-exact SHA match across `dv=0 / 65536 / 90112`):**
  - Math (thinking): **`92.95 tok/s`** (`dv=90112`, `+5.4%` vs `88.19` full vocab)
  - Tool JSON (thinking): **`72.36 tok/s`** (`dv=65536`, `+5.8%` vs `68.37`)
  - Code (thinking): **`57.64 tok/s`** (`dv=65536`, `+5.0%` vs `54.88`)
  - 4K needle: **`42.61 tok/s`** (`dv=90112`)
- **2-slot concurrency (`MISFIT_SLOTS=2`, `MISFIT_SLOT_CTX=32768`, `0` swap):**
  - `2 × 4K`: **`256.3 + 256.0 tok/s`** prefill (`16.75 s` TTFT), **`62.94 tok/s`** agg decode (`2/2` recall)
  - `2 × 16K`: **`139.5 + 139.6 tok/s`** prefill (`125.4 s` TTFT, **`-16.8 s`** vs pre-FlashAttention), **`47.42 tok/s`** agg decode (**`+10.4%`**), **`20.15 GiB`** peak RSS (**`-4.53 GiB`** vs old `24.68 GiB`)
  - `2 × 32K` (`68,488` total tokens): **`87.1 + 87.2 tok/s`** prefill (`392.9 s` TTFT), **`34.99 tok/s`** agg decode (`2/2` recall), **`20.27 GiB`** peak RSS, **`0` swap**
- **Memory savings:** Eliminating `Fattn::run_block_ex`'s multi-GiB `Partials::acc` buffer cut `32K` single-slot peak RSS from **`23.17 GiB` → `18.61–18.68 GiB`** (`-4.49 GiB`).
- **Attributions & Clean-Room Boundary:** Both the **Subspace-Deflated Split-RaBitQ** vocabulary-screening architecture and the **MTP smart vocab-filter** draft-head concept originated with **Cheblan (`fastasfuck` / FAF)** and were implemented independently in MISFIT under MIT/Apache-2.0 with **zero AGPL code reused**.

---

## 2. Architecture & Engineering Changes

| Component | Files | What Changed |
|---|---|---|
| **`minicpm5_moe` model support** | `format/src/convert.rs`, `model/src/models/{mod.rs, minicpm5/{mod.rs, chat.rs}}`, `model/src/models/qwen/{hparams.rs, forward.rs, serve.rs}`, `model/src/layers/attn.rs`, `model/src/chat/tok.rs`, `model/src/bin/torc-run.rs` | Registered `minicpm5_moe` (`dense_as_expert` for `blk.0` dense FFN), `split_minicpm5` pre-tokenizer, ChatML + XML `<function>` / `<![CDATA[...]]>` tool parsing, separate `blk.{l}.attn_gate.weight` (`sep_gate`), `w_scale=3.66`, sigmoid gating, and default `kv16=true` (overridable via `MISFIT_KV=8`). |
| **Hybrid dense-layer NPU cold preload** | `model/src/tiers/npu.rs` | Automatically preloads `n_expert == 1` dense FFN records (e.g. MiniCPM5 `blk.0`) on cold start alongside hot MoE experts (`221` dense products + `700` hot experts = `1,725 MiB` within `MISFIT_NPU_MAX_MB=1800`). |
| **DSpark & smart vocab-filtered draft head** | `model/src/models/qwen/dflash.rs`, `SWITCHES.md` | Added DSpark anchor drafting (`is_dspark`, `DsparkHead`, top-256 `markov_w2` shortlist) and lazy-built `Q4_K` **`SmartDraftHead`** (`MISFIT_MTP_DRAFT_V`, `MISFIT_MTP_SMART_VOCAB`). Retains IDs `< 1024`, last `1024` IDs (preserving MiniCPM5's late `\n\n`=130063 & `<|im_end|>`=130073), and `token_type` `3|4`, then prioritizes short ASCII, long ASCII, Latin/math, and remaining tokens. |
| **Zero-`Partials` base-2 FlashAttention (`MISFIT_ATTN_FAST=2`)** | `model/src/layers/fattn.rs`, `SWITCHES.md` | Added `flash_prefill_tile` (`TILE_K=128`, pre-packed L2-resident K/V tiles, `BT=4`/`2`), flat split-T decode `token_gqa_chunk`, pure-NEON `values_mm8u_u8_add8`, BOS+diagonal tile reorder, base-2 `LOG2_E` pre-scaled `q_step`, **cubic minimax `exp2_cubic4`** (`9.97e-5` max rel error, 40× tighter than `u8` quant), `Q·K`-epilogue `m_blk` tracking, and saturating `quant_w_u8_known_max`. Eliminated `Partials::acc` (`2.15 GiB` @ 16K, `4.29 GiB` @ 32K). |
| **Adreno X1-45 Vulkan `gqa16` Tri-Engine** | `model/src/tiers/gpu.rs`, `model/src/tiers/gpu_attn_gqa16.wgsl`, `model/src/tiers/gpu_attn_gqa16_f16.wgsl` | Added `Kern::Gqa16` (`plain && hd == 128 && g == 16 && !k16`), `has_f16` detection (`f16=false, lds=32KB` on Turnip Mesa 26.0), verified **FP32** `gqa16` WGSL kernel (`6.7e-6`–`2.4e-5` max diff vs exact CPU), and tuned default zero-wait share **`0.06`** (down from `0.08` after `HC3` accelerated CPU by `15.4%`). |

---

## 3. Hardware Ceiling & Bottleneck Analysis (`X1-26-100`)

Measured directly on `Node 0` (`2.957 GHz` sustained Oryon clock):

| Probe | Measured Throughput | % of Raw Peak | Implication |
|---|---:|---:|---|
| 1-core register `SMMLA` ceiling | `5.89 G-smmla/s` (`188.4 GMAC/s`) | `100.0%` (**2.00 `smmla`/cycle/core**) | **8-core ceiling = `1,507 GMAC/s`** |
| 8-core `Q·K + P·V` (no softmax, 16K L2) | **`1,338.8 GMAC/s`** | **`88.8%`** (`8.00×` scaling) | `1.404 ms/row` equiv @ 16K — already near peak |
| 8-core `Q·K + old exp4/4-pass quant + P·V` | `818.6 GMAC/s` | `54.3%` | Softmax + `u8` quant alone cost **`0.880 ms/row` (38.8% of `core`)** |
| **HC3 `16K` real `core`** (`2.090 ms/row`) | **`881 GMAC/s`** | **`58.5%`** | Cut `core` **`-35.1%`** vs Stage 1 (`3.219 → 2.090 ms/row`) |

That roofline probe isolated softmax + `u8` quantization (not `SMMLA` or memory bandwidth) as the dominant remaining cost in prefill and long-context decode. Absorbing `log2(e)` into `q_step`, switching to `exp2_cubic4`, folding `m_blk` into the `Q·K` epilogue, and eliminating the `wmax` scan/clamp recovered **`-15.2%` to `-15.4%`** on `core` (`16K` and `32K`) and **`-11.4%` to `-11.6%`** on `1-token core` in a single pass.

---

## 4. Optimization Progression (`1 ×` Snapdragon X, 32 GB)

All runs used `MISFIT_NPU=1`, `MISFIT_NPU_NATIVE=1`, `MISFIT_NPU_MAX_MB=1800` (`221` dense + `700` hot experts = `1,725 MiB`), `GGML_HEXAGON_POWER_MODE=burst`, `MISFIT_KV=8`, `MISFIT_LM_HEAD_RABITQ=1` (Mixed Act-PCA `R=128`), `MISFIT_PIN=1`, `MISFIT_BLOCK=2048`, `8` Oryon threads, `temperature=0`, `VmSwap = 0 kB`, and **100% needle recall** (where completed).

| Stage / Run | Configuration | `1K` pp / tg | `4K` pp / tg | `8K` pp / tg | `16K` pp / tg (`core`) | `32K` pp / tg (`core`) | 32K Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| Exact control | `MISFIT_ATTN_FAST=0` (CPU+NPU) | — | `291.4 / 52.25` | — | — | — | — |
| Pre-Stage-1 | `FAST=1`, paged `Partials` | `530.7 / 59.81` | `401.9 / 58.06` | `292.1 / 50.24` | `187.2 / 39.53` | *>300s timeout* | — |
| Stage 1 | `FAST=2`, paged `Partials` | — | `417.3 / 59.94` | `334.1 / 54.98` | `221.4 / 44.92` (`3.219`) | — | `21.12 GiB` *(16K)* |
| Recipe A Tri-Engine | `FAST=2` paged + Adreno `sh=0.10` | `558.7 / 61.67` | `448.9 / 61.07` | `344.3 / 55.15` | `237.7 / 44.63` | `144.7 / 34.97` | `23.17 GiB` |
| HC1 Zero-`Partials` | FlashAttn `exp4`, `-20.0` skip | `618.2 / 64.79` | `508.7 / 60.49` | `391.8 / 54.69` | `264.9 / 46.70` (`2.469`) | `161.1 / 35.65` (`4.909`) | `18.61 GiB` |
| HC2 Zero-`Partials` | + NEON epilogue, BOS+diag, `-14.0` | `569.5 / 64.14` | `514.5 / 60.93` | `392.0 / 48.26` | `265.4 / 46.32` (`2.466`) | `161.0 / 35.45` (`4.912`) | `18.61 GiB` |
| HC2 Tri-Engine | + Adreno `gqa16` `sh=0.075` | — | — | `391.4 / 47.16` | `275.8 / 45.99` | `170.7 / 32.76` | `18.71 GiB` |
| **HC3 CPU+NPU** | **+ base-2 `exp2_cubic4`, `Q·K` `vmax`, known-max `u8`** | **`622.2 / 64.76`** | **`540.4 / 53.14`** | **`422.5 / 56.11`** | **`294.5 / 47.96` (`2.090`)** | **`183.4 / 37.33` (`4.154`)** | **`18.61 GiB`** |
| **HC3 Tri-Engine (`sh=0.075`)** | + Adreno `gqa16` (`3.11–4.31 s` wait) | — | — | `409.1 / 56.03` | `296.0 / 47.96` | **`191.6 / 37.34`** | `18.70 GiB` |
| **HC3 Tri-Engine (`sh=0.062`)** | **+ zero-wait share (`0.35–0.56 s` wait)** | — | — | **`419.9 / 55.96`** | **`303.1 / 48.10`** | **`191.4 / 34.07`** | **`18.68 GiB`** |

*Note:* Decode `1-token core` dropped from **`6.996 → 6.185 ms`** at `16K` (`-11.6%`) and **`13.558 → 12.018 ms`** at `32K` (`-11.4%`). `4K` `HC3` decode `53.14` reflected a transient `moe=11.280` blip vs `60.41` in the unprofiled `FAST=2` parity run (`529.2 / 60.41`).

---

## 5. DSpark `Q4_0` & Smart Vocab-Filter A/B (`HC3`, `K=3`, `CONF=0`)

Apples-to-apples comparison on the `HC3` binary with `MISFIT_MTP_SMART_VOCAB=1` (`277 MiB` `Q4_0` drafter; verifier uses exact 130.6K `Q6_K` Split-RaBitQ head):

| Workload | `dv=0` (full 130.6K) | `dv=90112` (69.0%) | `dv=65536` (50.2%) | Output SHA-256 |
|---|---:|---:|---:|---|
| Math (256 tok, thinking) | `88.19 tok/s` | **`92.95 tok/s` (`+5.4%`)** | `91.02 tok/s` (`+3.2%`) | `01e3c170d64f` (3/3 identical) |
| Code (256 tok, thinking) | `54.88 tok/s` | `57.33 tok/s` (`+4.5%`) | **`57.64 tok/s` (`+5.0%`)** | `d3fd68709567` (3/3 identical) |
| Tool JSON (93 tok, thinking) | `68.37 tok/s` | `71.12 tok/s` (`+4.0%`) | **`72.36 tok/s` (`+5.8%`)** | `f05bf48d0c8e` (3/3 identical) |
| 4K needle (140 tok) | `42.22 tok/s` | **`42.61 tok/s` (`+0.9%`)** | `41.79 tok/s` (`-1.0%`) | `18f1d76bd9eb` (3/3 identical) |

*Historical `K=7` (`CONF=0.60`, pre-HC3):* `dv=0` hit `87.69` math (`83.6%`), `59.09` code (`69.3%`), `55.05` tool (`52.5%`), `54.73` ring (`72.4%`), with `14.4–15.5 ms` draft cost; `dv=90112` lowered draft to `12.0–12.8 ms` (`65.27` code, `57.00` tool, `58.21` ring). `K=3` + `dv=90112` (or `65536`) is the strongest overall single-user setting on `HC3`.

---

## 6. Split-RaBitQ Live Audit & Rejected Experiments

- **Split-RaBitQ (`Q6_K`, 130,560 rows, Mixed Act-PCA `R=128`):** **`3,463 / 3,463` audited tokens (`452.1M` exact comparisons), `0` misses, `max_diff = 0.00000`**, including **`1,283 / 1,283` unseen OOS tokens** with **`0.0%` fallbacks** (`32.0–36.3` rows rescored on average).
- **Rejected experiments:**
  1. **`TP=2` on MiniCPM5:** `28` layers × `2` = `56` RDMA syncs/token × `~0.28 ms` ≈ `15.7 ms` pure link overhead, exceeding the entire `~15.0 ms` single-box token time. Independent replicas outperform `TP=2` here.
  2. **Global-seed sparse V-skip in decode (`seed_max_kvh` + `par_for_dynamic`):** Regressed `16K` `1-token core` by `+0.58 ms` (`6.93 → 7.56 ms`) due to scan + dynamic-barrier overhead. Reverted.
  3. **`pack2x16float` Q-preloaded `gpu_attn_gqa16.wgsl`:** Validated (`1.8e-2`–`3.4e-2` max diff) but **~8–9% slower** on Mesa Turnip (`566–576 s` vs `525 s`) than the FP32 `gqa16` kernel (`6.7e-6`–`2.4e-5` max diff). Reverted to FP32.
  4. **Naive prefix `0..dv` draft-head pruning:** MiniCPM5 spreads `89,681` ASCII tokens across `0..130559` and puts `\n\n` (`130063`) and `<|im_end|>` (`130073`) near the end of the vocabulary; replaced by `SmartDraftHead` preserving first/last `1,024` IDs and `token_type` `3|4`.

---

## 7. Recommended Draft Recipe (`1 ×` Snapdragon X, 32 GB, Linux ARM64)

Run as an unprivileged user in group `fastrpc` with `LimitMEMLOCK=infinity`, `KillSignal=SIGTERM`, `SendSIGKILL=no`, `TimeoutStopSec=45`, and `GGML_HEXAGON_MBUF` unset (`256,256` default). Build with `RUSTFLAGS="-C target-cpu=oryon-1" cargo build --locked --release -p torc-model --features gpu --bin misfit-server` and audit with `python3 scripts/check-fitq2-spills.py`.

```sh
MISFIT_NPU=1 MISFIT_NPU_DIR=<HEXAGON_LIB_DIR> MISFIT_NPU_NATIVE=1 MISFIT_NPU_MAX_MB=1800 \
GGML_HEXAGON_POWER_MODE=burst MISFIT_NPU_HOT=64 MISFIT_NPU_HOT_MB=1250 \
MISFIT_NPU_PARCOPY=1 MISFIT_NPU_ASYNC=1 MISFIT_BLOCK=2048 MISFIT_KV=8 \
MISFIT_ATTN_Q8=1 MISFIT_ATTN_TILE=1 MISFIT_ATTN_FAST=2 MISFIT_ATTN_SMMLA_MIN=16 \
MISFIT_GPU_ATTN=1 MISFIT_GPU_FROM=6144 MISFIT_GPU_SHARE=0.062 \
MISFIT_LM_HEAD_RABITQ=1 MISFIT_LM_HEAD_RABITQ_RANK=128 MISFIT_LM_HEAD_RABITQ_BASIS=<ACTPCA_R128_F32> \
MISFIT_DFLASH=<DSPARK_Q4_TORC> MISFIT_DFLASH_K=3 MISFIT_DFLASH_CONF=0 MISFIT_MTP_DRAFT_V=90112 \
MISFIT_PIN=1 MISFIT_WARM=wait \
misfit-server <MINICM5_Q4KM_TORC> 8080 8 36864
```

*For 2-slot concurrent serving (`2×4K`, `2×16K`, or `2×32K`), unset `MISFIT_DFLASH*` and `MISFIT_GPU_ATTN` and set `MISFIT_SLOTS=2 MISFIT_SLOT_CTX=32768`.*

**What was left on the table:** `FAST=2` with `exp2_cubic4` trades exact FP32 score parity for `+81.6%` prompt speed (`291.4 → 529.2 tok/s` @ 4K) and `+15.6%` decode speed (`52.25 → 60.41 tok/s` @ 4K) while preserving 100% needle recall; exact mode remains available via `MISFIT_ATTN_FAST=0`. On Turnip Mesa 26.0, `f16=false` limits the Adreno X1-45 `gqa16` kernel to FP32 (`~6.2%` zero-wait share); enabling `SHADER_F16` in a future driver would allow testing `gpu_attn_gqa16_f16.wgsl`.
