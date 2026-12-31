# CR-656: NVIDIA RTX 5060 Ti (`sm_120`) Phase 2 — Tensor Core Prefill, GPU-Resident Speculative Decoding, and Gemma 4 12B `4.5 bpw` Qualification

- **Status:** Completed & Verified (dense Gemma 4 12B FITQ2 `2.5`, `3.5`, and `4.5 bpw` live HTTP serving on RTX 5060 Ti `sm_120`)
- **Date:** 2026-12-31
- **Hardware:** NVIDIA GeForce RTX 5060 Ti (`16,311 MiB` GDDR7, `36 SMs`, `128-bit` bus, `448.0 GB/s` theoretical / `427.1 GB/s` measured sustained read, `32 MiB` L2, `sm_120`, `CUDA 13.3`)
- **Starting Baseline:** `16565e0` (`CR-654`) — `1,671.6 tok/s` prefill (`2.5 bpw` 1K), `83.9 tok/s` live HTTP code decode (`2.5 bpw` Split-RaBitQ, no speculative decoding)
- **External Attributions:**
  - `gemma_fa_i8.cuh` INT8 Tensor Core FlashAttention-2 tiling adapted from Infernix (Apache-2.0) and Basalt (MIT).
  - Dense Gemma 4 reference graph and teacher-forced KL-divergence scoring formula match `llama.cpp` (`src/models/gemma4.cpp`, `tools/perplexity/perplexity.cpp`, MIT).

## Summary of Changes

1. **Prefill Pipeline (`kernels/src/platform/cuda/fitq2_prefill_cu.cuh`, `gemma_fa_i8.cuh`, `gemma_cuda.cu`):**
   - Runtime `dlopen` `cublasLt` INT8 IMMA (`s8xs8→s32`, zero link-time CUDA library dependency; `MISFIT_CUDA_CUBLASLT=0|1`, engaged for `m >= 64` with stacked `wk+wv`).
   - Coalesced `fitq2_deq_s8_coal_kernel`, `fitq2_prep_a8_row_h128_kernel`, strided `fitq2_c32_epi_h128_kernel`, and `__nv_bfloat16` 512-thread `fitq2_c32_geglu_prep_a8_row_kernel`.
   - **Register-resident fused epilogue (`MISFIT_CUDA_LT_FUSE=1`, default on):** `fitq2_rmsnorm_prep_a8_row_reg_kernel` and `fitq2_c32_epi_post_add_next_norm_prep_a8_row_kernel` (`+287 tok/s` at 2K, `+204 tok/s` at 16K).
   - **INT8 Tensor Core FlashAttention-2 (`gemma_fa_i8.cuh`, `MISFIT_CUDA_FA_I8=1`, default on):** `HD=256 W=4 BC=64` and `HD=512 W=4 BC=32` directly over `Q8_0` KV cache (`FA_SPLITS=32` decode).
2. **GPU-Resident Speculative Decoding (`kernels/src/platform/cuda/gemma_draft_cuda.cuh`, `model/src/models/gemma/{gemma.rs,gemma_mtp.rs,serve.rs}`):**
   - Direct `.gguf` loader for Google's `gemma-4-12B-it-assistant` 4-layer drafter (`Q4_0` default head), sharing the target's `Q8_0` KV caches entirely in VRAM with CUDA Graph capture.
   - Zero-smem warp-level `mma.sync.aligned.m16n8k32.u8.s8` verification kernels (`m = 2..8`, captured into `exec_verify[2..8]`) plus deterministic Split-K (`MISFIT_CUDA_M8_SK=1`, `SK=2/4`, zero `cudaMemsetAsync`/atomics, summed in registers by the next fused norm).
   - **Ranked draft vocabulary filter (`MISFIT_CUDA_DRAFT_VOCAB=<path.i32>`, `MISFIT_CUDA_DRAFT_TOPV=<N>`):** Gemma 4 places all single-character ASCII digits (`0–9`), uppercase letters (`A–Z`), and punctuation around token IDs `236,700–237,000`. Ranking `id < 1024` plus 1–2 char ASCII (`3,614` tokens) ahead of the remaining vocabulary allows `top_v = 65,536 / 262,144`, cutting draft latency from **`6.1 ms → 3.3 ms`** (`N=7`) with zero observed loss on code, needle, or long-context recall.
3. **FQ6/FQ3 Kernel Investigation — Measured Wins Retained Only (`fitq2_decode.cuh`, `fitq2_prefill_cu.cuh`, `gemma_cuda.cu`):**
   - **Attached `split_ks8_row` (`ks8_exp`) patch:** `fitq2_decode.cuh` already included 2-word `KS_C==8` coarse reuse (`split_v4_ksc8_row_fast`). Cold-weight microbench showed mixed results (`FQ3 down SK=2`: `0.1006 → 0.0767 ms`, `+31.2%`; `FQ6 down SK=1`: `0.2871 → 0.2304 ms`, `+24.6%`; regressed `FQ6 gate/up SK=1` `-9.0%`, `FQ6 down SK=2` `-3.6%`, `FQ3 gate/up SK=1` `-3.5%`). **Not enabled globally.**
   - **Lossless 0-extra-byte TC weight repacking (`MISFIT_CUDA_REPACK_TC`):** Microbench improved (`FQ6 down SK=4`: `0.1235 ms / 358.1 GB/s`, `FQ3 down SK=2`: `0.0642 ms / 344.7 GB/s`, `FQ6 gate/up WPB=2 SK=2`: `0.1165 ms / 379.6 GB/s`, `FQ3` regs `56 → 40`), and prefill rose `+44 tok/s` (`4,659 → 4,703 tok/s` at 2K). **However, end-to-end live HTTP `repack_tc=1` slightly lost to `repack_tc=0`** (`spec` verify `21.7 → 22.3 ms`, code `229.2 → 223.9 tok/s`, needle `260.2 → 256.8 tok/s`, `i05` `108.9 → 96.2 tok/s`; `m=1` base `54.2 → 51.1 tok/s`). **Default set to `0` (opt-in only)** to retain only measured end-to-end wins.
4. **Automatic BOS Alignment & p90 Reporting in `misfit-kld` (`model/src/bin/dev/torc-kld.rs`):**
   - Upstream `llama-perplexity` writes raw token IDs to `.kld` files while replacing `tokens[chunk_start]` with `BOS` during evaluation when `add_bos` is enabled (`tools/perplexity/perplexity.cpp` lines 390–392, 567–569).
   - `misfit-kld tokens` now replaces position 0 automatically (preserving chunk length and tokens `1..`), with explicit `--bos <id>`, `--model <path.torc>` (reading `tokenizer.ggml.add_bos_token` / `bos_token_id`), and `--no-bos` overrides plus loud stderr reporting.
   - Added `90.0%   KLD:` (p90) output and 4 permanent regression tests (`cargo +1.101.0 test -p torc-model --bin torc-kld`: **4/4 passed**).

## 1. Prefill Throughput vs Basalt Target (`misfit-gemma`, `LT_FUSE=1`)

| Model / Setting | 2K (tok/s) | 4K (tok/s) | 8K (tok/s) | 16K (tok/s) | 32K (tok/s) |
|---|---:|---:|---:|---:|---:|
| Basalt target (RTX 5060 Ti) | 4,943 | — | — | 3,376 | — |
| `2.5 bpw`, `MAX_M=2048`, `LT_FUSE=0` | 4,488.9 | — | — | ~3,552 | — |
| `2.5 bpw`, `MAX_M=2048`, `LT_FUSE=1` | **4,775.6** | 4,580.0 | 4,269.1 | **3,756.4** | 3,035.9 |
| `2.5 bpw`, `MAX_M=4096`, `pp=4096` (`so.13`) | — | **4,777.1** | **4,463.4** | **3,924.6** (+549 / +16.2%) | — |
| `4.5 bpw`, `MAX_M=2048`, `LT_FUSE=1` (`REPACK_TC=0`) | **4,658.7** | **4,467.9** | — | **3,685.4** (+309 vs Basalt) | — |
| `4.5 bpw`, `MAX_M=2048`, `LT_FUSE=1` (`REPACK_TC=1`) | 4,703.0 | 4,510.3 | — | 3,699.0 | — |

## 2. Gemma 4 12B `4.5 bpw` Speculative Decoding Hill-Climb (Live HTTP, `ctx=16384`, `12,555 MiB` VRAM)

| Config | Math (tok/s) | Code (tok/s) | Needle-2K (tok/s) | Long-3K (tok/s) |
|---|---:|---:|---:|---:|
| `nodraft` (Split-RaBitQ `z=4.5`) | 67.9 | 57.9 | 61.0 | 56.1 |
| `n3_p0` (full 262K draft vocab) | 157.3 | 154.4 | 155.0 | 128.8 |
| `n4_p0` | 142.4 | 183.7 | 147.4 | 122.2 |
| `n5_p0` | 136.4 | 197.8 | 138.5 | 143.0 |
| `n6_p0` | 132.2 | 197.6 | 260.3 | 135.0 |
| `n7_p0` | 127.4 | 216.6 | 249.5 | 128.9 |
| `n7_p0.7` / `n7_p0.9` | 125.2 / 138.1 | 199.6 / 186.1 | 249.4 / 248.4 | 136.3 / 140.4 |
| `n6_v16384` (ranked vocab) | 144.7 | 196.3 | 279.7 | 64.1 *(regressed)* |
| `n6_v32768` (ranked vocab) | 141.1 | 206.3 | 278.2 | 114.8 |
| `n6_v65536` (ranked vocab, `SK=2`) | 140.9 | 210.5 | 274.8 | **142.2** |
| `n6_v65536_sk0` (`SK=0`, 4/4 exact vs `nodraft`) | 125.8 | 189.1 | 251.4 | 130.1 |
| **`n7_v65536` (`N=7, P=0.0, top_v=65536, SK=2, REPACK_TC=0`)** | **138.3** | **232.6 (4.02×)** | **266.4** | **136.7** |

## 3. Live HTTP Long-Context Scaling (`4.5 bpw`, `n7_v65536`, `ctx=20480`, `13,245 MiB` VRAM)

| Target Context | Actual Prompt Tok | PP (tok/s) | Needle TG (tok/s) | TTFT (s) | Needle | 128t Sustained TG (tok/s) |
|---:|---:|---:|---:|---:|---|---:|
| 1K | 1,153 | 4,375.7 | 267.4 | 0.266 | PASS (`AMBER-1042`) | 120.0 |
| 2K | 2,330 | 4,031.8 | 290.0 | 0.577 | PASS (`COBALT-2088`) | 87.6 |
| 4K | 4,583 | 4,202.9 | 240.2 | 1.095 | PASS (`CEDAR-4091`) | 80.1 |
| 8K | 9,275 | 4,015.4 | 208.3 | 2.325 | PASS (`INDIGO-8127`) | 78.6 |
| 16K | 18,949 | 3,509.0 | 83.1 | 5.440 | PASS (`ONYX-1635`) | 58.7 |

*(On `2.5` and `3.5 bpw` `nodraft` at `ctx=33280`: 100% needle pass through `32,699` tokens, `pp=4,587 → 3,030` and `4,517 → 3,001 tok/s`, `12,649` and `13,953 MiB` VRAM.)*

## 4. Concurrency Sweep (`c=1, 2, 4`, `n7_v65536`, `128` output tokens/user)

*Note: `torc-server.rs` currently serializes Gemma 4 to **1 slot**, so `c=2` and `c=4` measure honest queued HTTP latency and throughput (not continuous batching).*

| Model | `c` | Wall (s) | Agg Gen (tok/s) | Mean Srv TG (tok/s) | TTFT Mean / Max (s) | Max Lat (s) | VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2.5 bpw` (`ctx=8192`) | 1 | 0.624 | 205.2 | 218.5 | 0.035 / 0.035 | 0.621 | 8,569 |
| `2.5 bpw` (`ctx=8192`) | 2 | 1.199 | 213.5 | 229.1 | 0.363 / 0.689 | 1.197 | 8,573 |
| `2.5 bpw` (`ctx=8192`) | 4 | 2.756 | 185.8 | 203.8 | 0.919 / 1.876 | 2.754 | 8,575 |
| `3.5 bpw` (`ctx=8192`) | 1 | 0.789 | 162.2 | 171.0 | 0.038 / 0.038 | 0.787 | 9,871 |
| `3.5 bpw` (`ctx=8192`) | 2 | 1.371 | 186.7 | 207.2 | 0.311 / 0.583 | 1.370 | 9,871 |
| `3.5 bpw` (`ctx=8192`) | 4 | 3.200 | 160.0 | 170.9 | 1.255 / 2.563 | 3.198 | 9,877 |
| `4.5 bpw` (`ctx=20480`) | 1 | 0.841 | 152.2 | 160.5 | 0.040 / 0.040 | 0.838 | 13,245 |
| `4.5 bpw` (`ctx=20480`) | 2 | 1.467 | 174.5 | 188.5 | 0.357 / 0.674 | 1.466 | 13,245 |
| `4.5 bpw` (`ctx=20480`) | 4 | 3.229 | 158.6 | 169.3 | 1.223 / 2.439 | 3.227 | 13,245 |

## 5. Quality Evaluation — Reported Separately

### A. Frozen IP-615 `frozen_manifest.json` 40-Task Suite (`MISFIT 4.5 bpw`, `n7_v65536`, `REPACK_TC=0`, `temp=0.0`, `max_tokens=16384`)

Manifest SHA-256: `2d4400654132678cdad5738e5568951b82ab7a8b0b644417b10ed8a01caa793d`.

| Benchmark | Historical BF16* | MISFIT `4.5 bpw` | Output Tok | HTTP Req Time (s) | HTTP E2E (tok/s) |
|---|---:|---:|---:|---:|---:|
| `livecodebench_v6` (Seatbelt sandbox) | 7/10 | **9/10 (90.0%)** | 28,050 | 177.44 | 158.1 |
| `math500` (stratified L1–5) | 9/10 | **8/10 (80.0%)** | 22,323 | 113.63 | 196.5 |
| `mmlu_pro_stem` (10-choice A–J) | 10/10 | **10/10 (100.0%)** | 4,379 | 24.03 | 182.2 |
| `ifeval_tool` (6 IFEval + 4 tool) | 7/10 | **10/10 (100.0%)** | 554 | 4.03 | 137.4 |
| **Overall** | 33/40 (82.5%) | **37/40 (92.5%)** | **55,306** | **319.13** | **173.3** |

*\*Historical BF16 used different execution conditions; included for context, not as a controlled comparison.*

- **Reconciled throughput (`stalls = 0`):**
  - **165.1 tok/s** true process wall-clock (`55,306 / 335 s`, including startup, orchestration, and Seatbelt sandbox grading).
  - **173.3 tok/s** sum of per-request HTTP latencies (`55,306 / 319.13 s`, excluding grading overhead).
  - **176.2 tok/s** inner speculative decode loop across `9,526` rounds (`45,811 / 66,682 = 68.7%` acceptance, **`5.81 tok/round`**, mean draft `4.46 ms`, mean verify `28.52 ms`).
- **Two greedy repetition loops drove 59.2% of tokens:** `arc195_e` (hard, `16,384 tok`, `code_chars=31,307`, `max_8gram=15`, `105.0 s`, `finish=length`) and `math500:test/geometry/229` (level 5, `16,384 tok`, `max_8gram=169`, `83.0 s`, `finish=length`) together consumed **32,768 / 55,306 tokens (59.2%)** and **188.0 / 319.1 s (58.9%)**. The other 38 tasks finished in **131.1 s**. `math500:test/geometry/465` (`1,286 tok`, `max_8gram=7`) got `150` vs `120`. Three passing `livecodebench_v6` items (`abc393_a`, `3786`, `abc388_d`) had benign `max_8gram` 4–7.

### B. Separate Ad-Hoc `suite_40.py` Run (NOT IP-615!)

| Model / Config | Total | Math | MMLU-STEM (A–D) | IFEval + Tool | Python Code | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|
| `2.5 bpw`, `n7_v65536` | 23/40 (57.5%) | 6/10 | 9/10 | 5/10 (0/4 tools) | 3/10 | 13.77 |
| `3.5 bpw`, `n7_v65536` | 29/40 (72.5%) | 6/10 | 8/10 | 9/10 (4/4 tools) | 6/10 | 20.84 |
| `4.5 bpw`, `nodraft` (RaBitQ `z=4.5`) | 35/40 (87.5%) | 8/10 | 9/10 | 9/10 (4/4 tools) | 9/10 | 41.88 |
| `4.5 bpw`, `n7_v65536` | **36/40 (90.0%)** | 8/10 | 9/10 | 9/10 (4/4 tools) | **10/10** | **13.05** |

### C. Root Cause of `35/40` vs `36/40` (`c08` `eval_rpn`, forced `temperature=0.0`)

- `diag_spec_fullv_sk0` (`N=7`, full 262K vocab, `SK=0`): **0/7 diffs** vs `diag_base_full` (`m=1`, full 262K, `RaBitQ=0`).
- `diag_spec_sk0` (`N=7`, ranked 65K vocab, `RaBitQ=1, SK=0`): **0/7 diffs** vs `diag_base_full` (**zero divergence from speculative verify or ranked vocab filtering**).
- **`diag_base_rq` (`nodraft`, `RaBitQ=1, z=4.5`):** **2/7 diffs**, including **`c08@char94`**: `'en in "+-*/":'` → `'en in "+0123456789":'` (the exact `35/40` failure) and `c05@char89`. Because `Split-RaBitQ` only runs on `m=1` decode while speculative `m=2..8` verify evaluates the exact full 262K `lm_head`, speculative decoding matched `base_full`.
- `diag3_spec_sk1_rep0` (`SK=2`, default) showed 3 minor 1-ULP FP32 summation-order shifts (`c08@char583`, `i05@char13`, `code@char260`). `diag3_base_rep1` matched `diag3_base_rep0` (`0/7 diffs`) but dropped `m=1` speed `54.2 → 51.1 tok/s`.

## 6. Teacher-Forced KLD / PPL Fidelity vs BF16 & Mainstream GGUFs

Verified line-by-line that `misfit-kld` (`model/src/bin/dev/torc-kld.rs`) and `llama.cpp/tools/perplexity/perplexity.cpp` use the **identical** formula (same `p_log_base > -16.0` cutoff, `expf` / `double` accumulation, `n_ctx/2..n_ctx-2` window, and `same_top` tie-breaking). All MISFIT runs disabled speculative decoding and Split-RaBitQ (`MISFIT_CUDA_RABITQ=0`, full 262K logits) and executed on full-GPU CUDA (`all = false`).

**BOS parity proof (`c1` of `bf16_10x512.kld`, replacing `pos 0` — never prepending):**
- `c1` raw `pos 0 = 691`: `mean KLD = 4.7056`, `median = 4.2898`, `same top-1 = 31.76%`
- `c1` replaced `pos 0 = 2`: **`mean KLD = 0.3128`**, **`median = 0.1120`**, **`same top-1 = 80.39%`** (**15× lower KLD**)

**CPU (`x86-avx2`) vs CUDA post-layer residual trace (`c0`, `pos 0..2`, `4.5 bpw`, `fp16` KV):**
- `pos 0`: max `0.07%` RMS drift across layers 0–46 (final logits `cos = 0.999966`).
- `pos 1`: max `0.16%` RMS drift across layers 0–46 (final logits `cos = 0.999962`).
- `pos 2`: `0.01%–0.06%` RMS drift through layer 4, gradually drifting from `A8` (128-block) vs `Q8_K` (256-block) activation quantization (`1.09%` at layer 27, `2.01%` at layer 28, `5.74%` at layer 30, peaking at `13.36%` at layer 41) — no single-layer bug in `gemma_cuda.cu`.

### A. Raw WikiText-2 `10×512` (2,550 scored positions, BOS-matched; BF16 base PPL = `540.04`)

- `wikitext2_test.txt` SHA-256: `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`
- `bf16_10x512.kld` SHA-256: `82015a352dc5b6304a30dbfff5a42ef9a6f541e0d7230f85038d56939331e5c9`
- `gemma4-12b-4.5.torc` SHA-256: `5648a6ed7f2f0d71e41e813ed2d7a475b54abb158f4f20119be5a45a6687660a`

| Model / Engine | File Size | `PPL(Q)` | **Mean KLD** | Median KLD | **p90 KLD** | p99 KLD | Max KLD | RMS Δp | **Same top-1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MISFIT 4.5 bpw` (`fp16` KV)** | **7.44 GiB** | 740.93 | **`0.2659 ± 0.0145`** | **`0.0879`** | **`0.5489`** | **`3.18`** | **`13.24`** | **`10.63%`** | **`81.10%`** |
| **`MISFIT 4.5 bpw` (`q8` KV)** | **7.44 GiB** | 704.69 | **`0.4135 ± 0.0208`** | **`0.1197`** | **`0.9549`** | **`5.04`** | `15.68` | **`12.31%`** | **`76.04%`** |
| Unsloth `Q5_K_M` (`llama.cpp`) | 7.83 GiB | 673.58 | `0.5606 ± 0.0262` | `0.1017` | `1.5145` | `6.44` | `13.72` | `12.54%` | `76.04%` |
| Unsloth `Q4_K_M` (`llama.cpp`) | 6.63 GiB | 631.36 | `0.6124 ± 0.0270` | `0.1897` | `1.4826` | `6.87` | `17.25` | `14.51%` | `72.00%` |
| Bartowski `Q4_K_M` (`llama.cpp`) | 7.13 GiB | 805.22 | `0.6551 ± 0.0298` | `0.1708` | `1.6109` | `8.22` | `17.87` | `14.62%` | `71.41%` |
| `MISFIT 3.5 bpw` (`q8` KV) | 6.2 GiB | 1,197.72 | `0.9302 ± 0.0280` | `0.4660` | `2.2972` | `7.27` | `13.70` | `19.61%` | `63.41%` |
| `MISFIT 2.5 bpw` (`q8` KV) | 5.0 GiB | 1,273.37 | `1.4059 ± 0.0380` | `0.7593` | `3.5339` | `8.83` | `21.23` | `22.65%` | `54.35%` |

### B. Raw WikiText-2 `1×2048` (1,023 scored positions, BOS-clean; BF16 base PPL = `440.06`)

| Model / Engine | `PPL(Q)` | **Mean KLD** | Median KLD | p90 KLD | p99 KLD | Max KLD | RMS Δp | **Same top-1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`MISFIT 4.5 bpw` (`fp16` KV)** | 613.88 | **`0.3971 ± 0.0339`** | **`0.1096`** | **`0.7771`** | **`5.51`** | **`12.84`** | **`14.19%`** | **`76.44%`** |
| **`MISFIT 4.5 bpw` (`q8` KV)** | 573.23 | **`0.4640 ± 0.0381`** | **`0.1433`** | **`0.9416`** | **`5.70`** | `14.91` | **`14.24%`** | **`75.07%`** |
| Bartowski `Q4_K_M` (`llama.cpp`) | 448.49 | `0.7830 ± 0.0516` | `0.2314` | — | `9.00` | `16.11` | `16.26%` | `69.70%` |
| Unsloth `Q4_K_M` (`llama.cpp`) | 461.54 | `0.8025 ± 0.0485` | `0.2375` | — | `7.63` | `15.57` | `16.34%` | `67.55%` |
| Unsloth `Q5_K_M` (`llama.cpp`) | 451.60 | `1.2233 ± 0.0620` | `0.4747` | — | `9.54` | `22.32` | `18.39%` | `61.19%` |

*(Note: `unsloth-q5km` behaved anomalously on raw WikiText-2 chunk 1 / `1×1024` / `1×2048` — verified unchanged with `-fa off`: `1.030` vs `1.050` KLD — while leading normally on the chat-formatted 4-domain corpus below.)*

### C. Held-Out Chat-Formatted 4-Domain Corpus (`chat_eval_4dom.txt`, `4×512` = 1,020 scored positions; BF16 base PPL = `19.01`)

Covers prose, Python/Rust code, mathematics, and tool calls (kept strictly separate from raw WikiText-2). Per-position CSVs archived locally under `internal-only/logs/cuda-5060ti-phase2-2026-12-31/kld/chat/`.

- `chat_eval_4dom.txt` SHA-256: `01651e1d91c2ca9d877c276104f2f838cb300c1ebdcbc856fe0f928003302bea`
- `bf16_chat.kld` SHA-256: `7d4829bb02a4e5cff9bf5566e5839ad53a08ec686f4a7fe34f345278d1c1d5e2`

| Model / Engine | File Size | `PPL(Q)` | **Mean KLD** | Median KLD | **p90 KLD** | p99 KLD | Max KLD | RMS Δp | **Same top-1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unsloth `Q5_K_M` (`llama.cpp`) | 7.83 GiB | 25.13 | **`0.1548 ± 0.0219`** | **`0.0049`** | **`0.2502`** | **`3.55`** | **`10.45`** | **`12.63%`** | **`91.37%`** |
| **`MISFIT 4.5 bpw` (`fp16` KV)** | **7.44 GiB** | 25.11 | **`0.2510 ± 0.0278`** | `0.0109` | **`0.5349`** | **`4.54`** | **`11.45`** | **`15.59%`** | **`88.63%`** |
| **`MISFIT 4.5 bpw` (`q8` KV)** | **7.44 GiB** | **24.85** | **`0.2702 ± 0.0315`** | `0.0119` | **`0.5817`** | **`4.39`** | `16.51` | `15.59%` | **`88.53%`** |
| Unsloth `Q4_K_M` (`llama.cpp`) | 6.63 GiB | 24.42 | `0.2890 ± 0.0339` | `0.0108` | `0.5905` | `4.28` | `18.18` | `16.14%` | `86.96%` |
| Bartowski `Q4_K_M` (`llama.cpp`) | 7.13 GiB | **23.32** | `0.3549 ± 0.0454` | `0.0107` | `0.5956` | `6.02` | `29.01` | `17.97%` | `87.55%` |
| `MISFIT 3.5 bpw` (`q8` KV) | 6.2 GiB | 35.47 | `0.7705 ± 0.0480` | `0.1122` | `2.2114` | `8.03` | `11.73` | `27.14%` | `75.10%` |
| `MISFIT 2.5 bpw` (`q8` KV) | 5.0 GiB | 43.29 | `1.2990 ± 0.0700` | `0.2784` | `3.8092` | `10.55` | `18.72` | `33.48%` | `66.96%` |

### D. Quality Cost of `Q8` KV Compression vs `FP16` KV (`MISFIT 4.5 bpw`)

| Benchmark | `FP16` KLD | `Q8` KLD | Δ Mean KLD | `FP16` → `Q8` Top-1 | Finding |
|---|---:|---:|---:|---:|---|
| Chat 4-domain (`1,020` pos) | 0.2510 | 0.2702 | **`+0.0192`** | `88.63% → 88.53%` (**`-0.10 pp`**) | **`median ΔKLD = 0.0000`!** One outlier (`c=0 p=342`: `0.220 → 16.515`) drove `+0.0160` (83%) of the mean delta. |
| Raw WikiText-2 `1×2048` (`1,023` pos) | 0.3971 | 0.4640 | `+0.0669` | `76.44% → 75.07%` (`-1.37 pp`) | Still beats all 3 GGUF baselines (`0.783–1.223`). |
| Raw WikiText-2 `10×512` (`2,550` pos) | 0.2659 | 0.4135 | `+0.1476` | `81.10% → 76.04%` (`-5.06 pp`) | Concentrated in chunk 3 (`0.261 → 0.506` cumulative). |

**Root cause & follow-up:** `gemma_qkv_prep_kv_q8_kernel` currently uses **one FP32 scale across the entire 256- or 512-dim head** instead of true 32-element block `Q8_0` scaling. On high-entropy raw tokens, a single moderate outlier reduces effective precision for the rest of the vector. Upgrading KV quantization to block-32 `Q8_0` (~4.7% extra metadata, still `1.88×` smaller than `FP16` KV) is the top fidelity follow-up alongside Gemma 4 multi-slot concurrency and testing non-greedy sampling to eliminate the two IP-615 repetition loops.

## Verification

- `cargo +1.101.0 build --release --features cuda --bin misfit-server --bin misfit-gemma --bin misfit-kld`: passed (`sm_120`, `MISFIT_CUDA_REPACK_TC=0` default).
- `cargo +1.101.0 test -p torc-model --bin torc-kld`: **4/4 passed** (BOS replacement without shift, auto-detection matching `llama-perplexity`, CLI parsing, exact `mean`/`median`/`p90` KLD & top-1).
- `misfit-kld tokens bf16_10x512.kld`: both auto-detection and `--model gemma4-12b-4.5.torc` reported `bos: 2; replaced position 0 in 9/10 chunks (preserving length 512)`.
- Remote CUDA parity (`cuda_all_16_codes_raw_mac_and_matmul_parity`) and local macOS checks (`quant::fitq2` 6/6, `switches` 1/1) passed.
- Public-repo hygiene grep clean (0 hits across all staged code files and this report); all raw logs, SHA-256 manifests, and per-position CSVs archived locally under `internal-only/logs/cuda-5060ti-phase2-2026-12-31/`.
