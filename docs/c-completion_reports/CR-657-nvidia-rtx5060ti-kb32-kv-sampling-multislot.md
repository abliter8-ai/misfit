# CR-657 — NVIDIA RTX 5060 Ti: `kb32` Block-32 KV Cache, Sampling/Loop Fix, Multi-Slot Continuous Batching & Split-RaBitQ Overflow Fallback

**Status:** Verified on hardware (`sm_120`, RTX 5060 Ti 16 GiB GDDR7)  
**Base commit:** `e160c16` (`CR-656`)  
**Model:** Gemma 4 12B-it FITQ2 `4.5 bpw` + `gemma4-12b-assistant` (`Q4_0` head, `n=7`, `65,536` vocab map)

---

## Summary

Four targeted improvements landed and were verified live on the RTX 5060 Ti (`16,311 MiB` GDDR7):

1. **Hybrid block-32 `Q8_0` KV cache (`MISFIT_CUDA_KV=kb32`, new default)** — `K` uses block-32 `__half` scales while `V` keeps per-head `float` scales (`1.92×` smaller than FP16). Cuts the raw-text WikiText-2 `Q8` KLD penalty by **71%** (`0.4135 → 0.3088`, vs `0.2659` FP16), beats FP16/legacy `q8h`/`q8` on chat-4dom PPL (`22.39`) and max KLD (`11.28`), and passes live HTTP needle recall at `2K` (`4,011 tok/s`) and `16K` (`3,046 tok/s`).
2. **Sampling / repetition-penalty crash fix (`serve.rs`)** — fixed a panic when `temperature > 0` or penalties were passed with the CUDA assistant drafter active. On the 3 previously failing IP-615 items, all 3 tested sampling configs (`official_t1_p95_k64`, `greedy_pp02`, `t06_p95_k64_pp01`) broke the `math500:test/geometry/229` repetition loop and passed (`exact_norm`), lifting the subset to **38/40 (95.0%)**.
3. **Multi-slot continuous batching for CUDA Gemma 4 (`MISFIT_SLOTS=N`)** — shared GPU weights (`7.44 GiB`) with per-slot KV caches, per-slot captured CUDA Graphs (including per-slot assistant draft CUDA Graphs!), coalesced `m=c` batched decode (reading weights once for all active slots), mixed greedy + sampled support in the same batch, and automatic `c==1` speculative decoding (`n7_v65536`). On `4 slots × 4,096 ctx` (`16,384` total tokens, `12,493 MiB` peak VRAM), `c=4` hits **`180.8–183.9 tok/s`** aggregate (**+13.9% to +16.0%** over 1-slot queued `158.6 tok/s`) with **`TTFT_max = 0.165 s`** (**14.8× faster** than queued `2.439 s`) and zero cross-talk.
4. **Exact full-head fallback on Split-RaBitQ survivor overflow (`gemma_cuda.cu`)** — diagnosed the `5/7` (`c08`, `c05`) divergence reported at both `z=4.5` and `z=8.5`: the root cause was **silent truncation past `RQ_MAX_SURV = 256` groups** with no full-head fallback, not a `z=4.5` Gaussian tail miss. Adding an exact full-head fallback on overflow restores **7/7 exact parity** against full-head `kb32` for both `z=4.5` (`59.9 tok/s`, **+6.4%** vs `56.3 tok/s`) and `z=8.5` (`57.8 tok/s`, **+2.7%** vs `56.3 tok/s`).

---

## 1. KV Cache Quantisation (`MISFIT_CUDA_KV=kb32|q8|q8h|fp16`)

Added selectable KV modes in `kernels/src/platform/cuda/gemma_fa_i8.cuh` and `kernels/src/platform/cuda/gemma_cuda.cu`, flipping the default from legacy per-head `q8h` to **`kb32`**:

- `kb32` (default): `K` block-32 `__half` scales + `V` per-head `float` scale (`1.92×` smaller than FP16). Fits `HD=512, W=4, BC=32` inside `sm_120`'s `101,376 B` shared memory (`100,608 B`) with 1 `P` quant per tile.
- `q8`: full `K+V` block-32 `Q8_0` (`1.88×` smaller than FP16). Requires `HD=512, W=2, BC=32` (`86,016 B < 101,376 B`) with explicit `cudaGetLastError()` guard; slower at 16K prefill due to `P` requantisation overhead.
- `q8h`: legacy per-head `Q8` (`1.98×` smaller than FP16).
- `fp16`: full FP16 KV (`1.00×`).

| KV Mode | Size vs FP16 | `2K / 4K / 8K / 16K` Prefill (`pp=2048`) | Raw `10×512` (2,550 pos) KLD / Top-1 | Raw PPL / Median / p90 / Max | Chat-4dom `4×512` PPL / KLD / Max / Top-1 |
|---|---:|---:|---:|---:|---:|
| `fp16` | 1.00× | — | `0.2659` / `81.10%` | — | `25.11` / `0.2510` / `11.45` / `88.63%` |
| **`kb32` (default)** | **1.92× smaller** | **`4,068 / 3,924 / 3,619 / 3,115 tok/s`** | **`0.3088` / `79.02%`** | `711.19` / `0.1034` / `0.6665` / `16.60` | **`22.39` / `0.2734` / `11.28` / `87.65%`** |
| `q8` (`K+V` b32) | 1.88× smaller | `3,521 / 3,138 / 2,563 / 1,872 tok/s` | `0.2951` / `79.49%` | `724.24` / `0.0961` / `0.6226` / `14.82` | `23.04` / `0.3056` / `18.53` / `86.67%` |
| `q8h` (legacy) | 1.98× smaller | `4,420 / 4,431 / 4,166 / 3,694 tok/s` | `0.4135` / `76.04%` | — | `24.85` / `0.2702` / `16.51` / `88.53%` |

`K` outliers entering softmax accounted for ~90% of the raw-text `Q8` penalty. Raw `10×512` baseline PPL was `540.04` (`ln` ratio `0.2753` for `kb32`, `0.2935` for `q8`).

**Live HTTP needle recall (`kb32`, `ctx=20480`, `n7_v65536`):**
- `2K` (`1,957` prompt tokens): **PASS** (`AZURE-7419`), `4,011.2 tok/s` prefill
- `16K` (`15,398` prompt tokens): **PASS** (`COBALT-9182`), `3,046.3 tok/s` prefill

---

## 2. Sampling & Repetition Loop Fix (`model/src/models/gemma/serve.rs`)

When `temperature > 0` or penalties were set while the CUDA assistant drafter was active, `serve.rs` previously fell through into the CPU `self.draft` path and panicked slicing empty `self.m.hid`. Guarded the CPU draft loop, planner record, and hidden-state slice with `!self.cuda_draft`.

Re-tested the 3 failed IP-615 items (`4.5 bpw`, `kb32`, `max_tokens=8192`, `MISFIT_CUDA_RABITQ=0`):

| Config | `livecodebench_v6:arc195_e` | `math500:test/geometry/465` | `math500:test/geometry/229` | IP-615 Implied |
|---|---:|---:|---:|---:|
| `greedy_kb32` (`temp=0.0`) | FAIL (8,192t, 47.7 s) | FAIL `150` vs `120` (1,156t, 6.7 s) | FAIL (8,192t, 36.6 s) | 37/40 (92.5%) |
| `official_t1_p95_k64` (`t=1.0, p=0.95, k=64, seed=42`) | FAIL (6,183t, 136.3 s) | FAIL `150` vs `120` (911t, 19.6 s) | **PASS `exact_norm` (1,299t, 27.8 s)** | **38/40 (95.0%)** |
| **`greedy_pp02` (`t=0.0, presence_penalty=0.2`)** | FAIL (5,180t, 114.3 s) | FAIL `150` vs `120` (1,082t, 23.0 s) | **PASS `exact_norm` (1,151t, 24.2 s)** | **38/40 (95.0%)** |
| `t06_p95_k64_pp01` (`t=0.6, p=0.95, k=64, pp=0.1, seed=42`) | FAIL (8,192t, 182.4 s) | FAIL `150` vs `120` (1,612t, 34.5 s) | **PASS `exact_norm` (1,508t, 32.1 s)** | **38/40 (95.0%)** |

Non-greedy / penalised requests currently execute plain `m=1` decode (~46 tok/s) without speculative drafting. `greedy_pp02` broke the `geometry/229` loop deterministically with the shortest outputs on both `arc195_e` and `geometry/229`.

---

## 3. Multi-Slot Continuous Batching (`MISFIT_SLOTS=N`)

Implemented across:
- `kernels/src/platform/cuda/gemma_cuda.cu`: `LayerGpu::SlotKv`, device pointer tables, `gemma_qkv_prep_kv_batch_kernel<MODE>`, `gemma_flash_decode_split_batch_kernel<HD, MODE>`, `SlotGraphs` (per-slot `argmax`, `logits`, `verify[0..9]`, and **per-slot `draft_graph_step` / `draft_exec_step`**), `misfit_gemma_cuda_alloc_slots`, `misfit_gemma_cuda_bind_slot`, `misfit_gemma_cuda_sync_draft_hid`, `misfit_gemma_cuda_forward_batch_slots`.
- `kernels/src/platform/cuda/gemma_mod.rs` & `model/src/models/gemma/gemma.rs`: safe Rust wrappers.
- `model/src/models/gemma/serve.rs`: `GemmaBatchHub` + `SlotEngine` + `open_slots` (single active greedy slot takes the zero-delay `cuda_spec_round` fast path; `c>=2` or non-greedy coalesces into `cuda_forward_batch_slots`, using the 4 B/slot argmax path when all slots are greedy and per-slot CPU softcap/sampling when any slot needs logits).
- `model/src/bin/torc-server.rs`: enabled `"gemma4"` multi-slot dispatch with clean single-slot fallback when CUDA is inactive.

**Bug caught during verification:** the initial run shared a single `draft.exec_step` CUDA Graph across slots, so slot 2 replayed slot 1's target KV addresses and dropped from normal acceptance to `1.15 tok/round` (`45.7 tok/s`). Moving `draft.graph_step` / `draft.exec_step` / `draft.graph_with_p` into `GemmaCuda::SlotGraphs` immediately restored `c=1` speculative decode to `3.11–3.61 tok/round` (`121.3–139.8 tok/s` on prose), including after transitioning back from `c=4 → c=1`.

**Live HTTP results (`4.5 bpw`, `kb32`, `MISFIT_SLOTS=4`, `MISFIT_SLOT_CTX=4096`, total `16,384` tokens, `3.2 s` load, `12,493 MiB / 16,311 MiB` peak VRAM):**

- **Zero cross-talk (`c=4` distinct simultaneous):** 4/4 exact (`capital_japan`: Tokyo/Sumida River, `prime_sum`: `28`, `python_rev`: valid Python, `planet_rings`: Saturn).
- **Mixed batch (`2 greedy + 2 temp=1.0, top_p=0.95, top_k=64`):** `112.8 tok/s` aggregate (`231` tokens in `2.049 s`); both greedy slots returned identical answers while both sampled slots returned distinct creative outputs.

| Concurrency | Mode | Aggregate tok/s | Mean user tok/s | `TTFT_max` (s) | `lat_max` (s) |
|---:|---|---:|---:|---:|---:|
| `c=1` (128t) | Queued 1-slot (`CR-656`, `q8h`) | `152.2` | `152.8` | `0.040` | `0.838` |
| `c=1` (128t) | **Multi-slot `c1_spec` (`kb32`)** | **`130.4`** | **`130.4`** | **`0.053`** | **`0.981`** |
| `c=1` (256t) | **Multi-slot `c1_spec` (`kb32`)** | **`139.8`** | **`139.8`** | **`0.050`** | **`1.832`** |
| `c=1` (256t, post-`c=4`) | **Multi-slot `c1_spec` (`kb32`)** | **`121.3`** | **`121.3`** | **`0.048`** | **`2.110`** |
| `c=2` (128t) | Queued 1-slot (`CR-656`, `q8h`) | `174.5` | `144.4` | `0.674` | `1.466` |
| `c=2` (128t) | Multi-slot batched `m=2` (`kb32`) | `95.1` | `47.6` | **`0.094`** (7.2× faster) | `2.692` |
| `c=4` (128t) | Queued 1-slot (`CR-656`, `q8h`) | `158.6` | `82.9` | `2.439` | `3.227` |
| `c=4` (128t) | **Multi-slot batched `m=4` (`kb32`)** | **`180.8` (+14.0%)** | `45.2` | **`0.165`** (14.8× faster) | **`2.831`** |
| `c=4` (256t) | **Multi-slot batched `m=4` (`kb32`)** | **`183.9` (+16.0%)** | `46.0` | **`0.168`** | **`5.567`** |

At `c=4`, batch step time is `21.7–21.8 ms` (`7.99 GB / 21.8 ms ≈ 367 GB/s` effective weight streaming plus KV/norm/epilogue overhead), matching the `m=8` verify latency on the RTX 5060 Ti.

---

## 4. Split-RaBitQ `z = 4.5` vs `z = 8.5` & Survivor Overflow Fallback

Tested exact greedy parity across the 7 diagnostic prompts (`c08`, `c03`, `c05`, `i05`, `code`, `math`, `needle`) on `4.5 bpw`, `kb32`, `nodraft`, `ctx=8192`:

| Configuration | Exact vs `kb32_full` | Mean `tg` (tok/s) | Notes |
|---|---:|---:|---|
| `kb32_full` (`RABITQ=0`) | 7/7 (baseline) | `56.3` | Exact full `w_head` |
| `kb32_rq_z45` (no fallback) | 5/7 | `60.2` | `c08` (`if token in "+0-2*":`) & `c05` diverged |
| `kb32_rq_z85` (no fallback) | 5/7 | `59.8` | Identical 7/7 output to `z45` (same `c08` & `c05` diff) |
| **`kb32_rq_z45_fb` (with fallback)** | **7/7** | **`59.9` (+6.4%)** | Overflows caught starting at `pos=69` |
| **`kb32_rq_z85_fb` (with fallback)** | **7/7** | **`57.8` (+2.7%)** | Overflows caught starting at `pos=16` |

**Finding:** `rabitq_reduce_seeds_collect_surv_kernel` sets `*overflow = 1` when more than `RQ_MAX_SURV = 256` groups (12.5% of 2,048) exceed the seed lower bound `L`, but `misfit_gemma_cuda_forward_argmax` previously ignored `d_overflow` and silently dropped groups past 256. Adding exact full-head fallback inside `misfit_gemma_cuda_forward_argmax` (using the still-valid `d_xn` row) immediately restored **7/7 exact parity** for both `z=4.5` and `z=8.5`. Raising `z` from `4.5` to `8.5` widens the upper bound `grp_ub`, triggering `>256` overflows earlier (`pos=16` vs `pos=69`) and costing `2.1 tok/s` until `RQ_MAX_SURV` is raised.

---

## Verification & Hygiene

- Built cleanly with `cargo +1.101.0 build --release --features cuda --bin misfit-server` (`sm_120`, zero errors).
- GPU left idle after `SIGTERM` shutdown (`442 MiB` used; secondary GPU untouched at `245 MiB`).
- Changed files: `kernels/src/platform/cuda/{gemma_fa_i8.cuh,gemma_cuda.cu,gemma_mod.rs}`, `model/src/models/gemma/{gemma.rs,serve.rs}`, `model/src/bin/torc-server.rs`, `docs/c-completion_reports/CR-657-nvidia-rtx5060ti-kb32-kv-sampling-multislot.md`.
- Public-repo hygiene scan verified clean (no private hostnames, usernames, local paths, GPU UUIDs, IPs, raw prompts, or secrets).
