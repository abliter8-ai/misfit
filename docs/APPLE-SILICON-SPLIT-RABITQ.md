# Apple Silicon Split-RaBitQ — Implementation & Performance Reference

Reference notes from implementing and auditing native Metal **Subspace-Deflated Split-RaBitQ** vocabulary screening in MISFIT (`IP-652` / `CR-652`) across a **64 GB Apple M1 Max (400 GB/s)** and a **16 GB base Apple M4 mini (120 GB/s)**.

> **Attribution:** Subspace-Deflated Split-RaBitQ was originated by Cheblan in `fastasfuck` (`docs/SPLIT_RABITQ.md`), building on RaBitQ (Gao & Long, SIGMOD 2024, `arXiv:2405.12497`) and Extended RaBitQ (Gao et al., `arXiv:2409.09913`). MISFIT's CPU and Metal implementations are independently authored under MIT/Apache-2.0 with zero AGPL code reused.

---

## 1. Where Split-RaBitQ Helps on Apple Silicon

Split-RaBitQ replaces reading the full vocabulary output head (`output.weight`) on greedy decode steps with a compact two-stage coarse-to-fine screen:

- **Stage 1:** Streams a low-rank subspace projection (`p_q8`) plus 1-bit rotated sign codes (`code1`). On Qwen3.5-2B (248,320 rows × 2,048 dim), this cuts head reads from **508.6 MB** (full expanded `lm_head`) down to **102.3 MB** (`R=128`) or **85.4 MB** (`R=64`) — a **5–6× reduction**.
- **Stage 2:** Touches 2nd-bit magnitude refinement codes (`code2_mag`) **only** for rows whose Stage-1 upper bound exceeds the exact seed lower bound `L`.
- **Exact Rescore:** Evaluates original `lm_head` weights only on `K0` seed groups plus the handful of Stage-2 surviving groups, with automatic full-head fallback on queue overflow, non-finite inputs, or uncertain bounds.

### Observed impact by chip & workload

| Hardware / Bandwidth | Workload | Full-Head Control | With Split-RaBitQ (`Z=8.5`, `K0=16`) | Takeaway |
| --- | --- | --- | --- | --- |
| **16 GB M4 mini (120 GB/s)** | Qwen3.5-2B FITQ2 4.5, Metal packed (`4k` / `8k` / `16k`) | `25.2` / `24.4` / `21.4` tok/s | **`31.3` / `27.0` / `25.3` tok/s** (+11% to +24% vs Control B; +62% vs `e50ed93` 16K baseline) | **Biggest GPU win.** At 120 GB/s, saving ~400 MB/token dominates multi-stage kernel overhead. |
| **64 GB M1 Max (400 GB/s)** | Qwen3.5-2B FITQ2 4.5, Metal expanded (`alice` / `4k` / `8k` / `16k`) | `109.7` / `105.9` / `102.4` / `82.3` tok/s | **`111.3` / `109.9` / `104.9` / `84.9` tok/s** (+2% to +4%) | **Modest GPU win.** At 400 GB/s, the full 508 MB head takes ~1.7 ms; serial command-encoder barriers across Split-RaBitQ's micro-stages absorb most of the DRAM savings. |
| **64 GB M1 Max (CPU)** | Qwen3.5-2B FITQ2 4.5, `neon-dotprod` (`16k`) | `25.1` tok/s | **`27.4` tok/s** (+9%) | Consistent CPU decode lift across all context lengths. |
| **64 GB M1 Max (CPU head)** | Inkling 2 Mini FITQ2 3.5 (201K tied `Q8_0` head) | 201,024 rows/tok | **0.8–1.5 Stage-2 survivors** (`~17 / 201,024` exact rows, 0% fallback) | Near-total head elimination; end-to-end gain awaits a single-CB Metal trunk for `qwen4exp`. |
| **64 GB M1 Max (single-host)** | NemoChonk Nano 95B FITQ2 1.90 (262K `Q8_0` head) | Full `Q8_0` head | Wired via `local_rabitq_head` (`R=128`, 226 MiB index) | Single-host screening now active alongside the existing `TP=2` sharded path. |

---

## 2. Accuracy, Audit & Basis Calibration

Live GPU auditing (`MISFIT_LM_HEAD_RABITQ_AUDIT=1`) runs the ordinary full Metal head on the exact same post-norm hidden state `xn_buf` and compares `(best_id, best_score)` on every decode step.

### Held-out audit results (Qwen3.5-2B FITQ2 4.5, Metal, math + 128-tok code + 128-tok prose)

| Basis & Mode | Stage-1 Bytes | Code `s1_avg` / `s2_avg` | Prose `s1_avg` / `s2_avg` | Fallback % | Audited Match |
| --- | ---: | ---: | ---: | ---: | --- |
| `w-svd`, `R=128`, `Z=8.5` | 102.3 MB | 523.8 / 6.1 | 2,325.5 / 29.8 | 0.0% | **262 / 262 (0 misses)** |
| **`act-pca`, `R=128`, `Z=8.5`** | 102.3 MB | **243.1 / 3.1** | **1,227.5 / 16.6** | **0.0%** | **262 / 262 (0 misses)** |
| **`act-pca`, `R=64`, `Z=8.5`** | **85.4 MB** | **430.1 / 4.9** | **1,868.1 / 21.7** | **0.0%** | **262 / 262 (0 misses)** |
| `act-pca`, `R=128`, `EXACT=1` | 102.3 MB | 248,069 / 248,069 | 248,066 / 248,066 | 100.0% | Safe full-head fallback |

### Key findings on calibration and modes

1. **Activation-PCA cuts survivors in half:** Fitting an uncentered SVD basis on ~1,567 real normalized Metal head inputs (`MISFIT_RABITQ_DUMP_X`) from disjoint calibration prompts reduced the orthogonal residual ratio from `0.958` (`w-svd`) to `0.547` (`R=128`, 70.1% energy captured) and `0.654` (`R=64`, 57.2% energy captured). That roughly halved both Stage-1 and Stage-2 survivors with 0 misses and 0% fallback.
2. **`R=64` with `act-pca` is a sweet spot:** Compared to uncalibrated `w-svd` at `R=128`, calibrated `act-pca` at `R=64` uses half the subspace storage (`16.1 MiB` vs `32.2 MiB`), reduces Stage-1 traffic to `85.4 MB`, and still produces fewer survivors (`4.9` code / `21.7` prose vs `6.1` / `29.8`).
3. **Why probabilistic `Z=8.5` is required:** Deterministic Cauchy-Schwarz (`EXACT=1`) conservatively fell back on 100% of tokens on Qwen3.5-2B, confirming that sub-Gaussian statistical bounds (`Z=8.5`, opt-in) are what make two-stage pruning practical.

---

## 3. Metal GPU Engineering Lessons

Building Split-RaBitQ natively inside MISFIT's single-command-buffer `MetalQwenGraph` (`kernels/src/platform/metal/fitq2_metal.metal` and `fitq2_metal.mm`) surfaced four concrete Apple Silicon GPU lessons:

1. **Avoid large LUTs in threadgroup memory — use hardware `popcount` bit-planes:**
   An initial 4-bit nibble lookup table (`sh_lut[8192]` = 16 KB + `sh_xpar` = 17 KB per threadgroup) limited Apple Silicon GPU occupancy to 1 threadgroup per core, causing Stage 1 to run slower than the full head. Replacing it with **4-bit query bit-planes** (`sh_qp[4][128]` = 2 KB, total **3 KB** threadgroup memory) and hardware `popcount(b & sh_qp[p][w])` restored full occupancy and matched the CPU NEON bit-plane math (`rabitq_head.rs::dot_b1_bitplanes`).
2. **Repack unaligned 34-byte `Q8_0` subspace blocks at load time:**
   GGML `Q8_0` blocks are 34 bytes (2-byte `half` scale + 32 `int8` quants), forcing unaligned byte-by-byte loads on GPU. Repacking `p_q8` once at `attach_rabitq()` into 4-byte-aligned `char4` quants (`p_qs`) plus separate `half` scales (`p_ds`) lets all 8 threads per row execute coalesced `char4` vector loads with zero extra memory footprint.
3. **Never run Stage 2 across the full vocabulary grid — compact and dispatch indirectly:**
   Launching Stage 2 over all 248,320 threads with a `while (m2 != 0)` loop caused severe SIMT warp divergence on prose (one surviving thread stalling 31 idle lanes in the SIMD group, dropping throughput from ~95 to ~65 tok/s). Splitting Stage 2 into a fast survivor-compaction pass (`rabitq_s1_collect_f32`) followed by an **indirect dispatch** (`dispatchThreadgroupsWithIndirectBuffer`) using the same 4-bit `popcount` bit-planes eliminated the prose cliff immediately (+46%).
4. **Watch serial memory barriers & single-thread reducers:**
   - Single-thread GPU reductions over 3,880 per-TG seed candidates or 485 bitset words add measurable latency on a 1.3 GHz GPU ALU; parallelizing `rabitq_select_seeds_f32` and `rabitq_compact_surv_f32` across 256 threads removed those stalls.
   - Always pass `write_xn=true` to `encode_rmsnorm_a8` before `rabitq_prep_query_f32` so `xn_buf` holds the exact unrotated post-norm hidden state while `a8_f32`/`a8_sx`/`a8_sum` simultaneously holds the rotated `lm_head` activation for sparse-group exact rescoring and zero-recompute fallback.
   - On high-bandwidth chips (M1 Max 400 GB/s), the remaining gap between theoretical Stage-1 time (~0.35 ms) and realized GPU head time (~1.4–1.5 ms) is primarily the ~10–12 serial `memoryBarrierWithScope:MTLBarrierScopeBuffers` flushes across the multi-stage pipeline.

---

## 4. Where the Code Lives & How to Run It

- **Hardware-agnostic index & CPU NEON path:** `model/src/layers/rabitq_head.rs`
- **Metal kernels:** `kernels/src/platform/metal/fitq2_metal.metal` (`rabitq_prep_query_f32`, `rabitq_stage1_screen_f32`, `rabitq_select_seeds_f32`, `rabitq_eval_groups_{exp,pk}_m1*`, `rabitq_epilogue_groups_f32`, `rabitq_reduce_best_f32`, `rabitq_s1_collect_f32`, `rabitq_prep_s2_ind_f32`, `rabitq_stage2_filter_f32`, `rabitq_compact_surv_f32`)
- **Metal graph integration & audit:** `kernels/src/platform/metal/fitq2_metal.mm` (`misfit_qwen_metal_attach_rabitq`, `misfit_qwen_metal_rabitq_stats`, `misfit_qwen_metal_step`)
- **Model wiring:** `model/src/models/qwen/forward.rs` and `model/src/models/nemochonk/{nemochonk.rs,serve.rs}`

### Enabling & Auditing (opt-in, off by default)

```bash
# Capture normalized Metal head inputs for activation-PCA calibration
MISFIT_FITQ2_BACKEND=metal MISFIT_METAL_GRAPH=1 MISFIT_RABITQ_DUMP_X=head_x.f32 \
  ./target/release/misfit-server model.torc 18090 auto 24576

# Run with Native Metal Split-RaBitQ + calibrated basis (add MISFIT_LM_HEAD_RABITQ_AUDIT=1 to verify 0 misses)
MISFIT_FITQ2_BACKEND=metal MISFIT_METAL_GRAPH=1 \
MISFIT_LM_HEAD_RABITQ=1 MISFIT_LM_HEAD_RABITQ_RANK=64 \
MISFIT_LM_HEAD_RABITQ_K0=16 MISFIT_LM_HEAD_RABITQ_Z=8.5 \
MISFIT_LM_HEAD_RABITQ_BASIS=act-pca-r64.f32 \
  ./target/release/misfit-server model.torc 18090 auto 24576
```
