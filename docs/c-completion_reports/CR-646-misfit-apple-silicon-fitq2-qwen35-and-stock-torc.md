# CR-646 · Apple Silicon FITQ 2.0 Reference (`Qwen3.5-2B`) & Stock ToRc `v0.1.19` Cross-Mac Baseline

- **Date:** 2026-12-29
- **Branch:** `agent-c/apple-fitq2`
- **Scope:** Orders 1–2 (`Qwen/Qwen3.5-2B` pinned at `15852e8c16360a2fea060d615a32b45270f8a8fc` across `4.5`, `3.5`, and `2.5 bpw` on Apple M1 Max 64 GB and Apple M4 16 GB), native Apple Silicon Metal FITQ 2.0 backend + Section 3 A/B/C comparison, and Agent D stock ToRc `v0.1.19` (`006fb69`) `Qwen3.5-2B-pure-Q4_0` cross-Mac benchmark.

---

## 1. Summary of Verified Outcomes

1. **End-to-end FITQ 2.0 safetensors → MISFIT `.torc` pipeline (`tools/fitq2_import.py`):**
   - Validates `fitq_manifest.json` (`format="FITQ"`, `version=2`, `input_major` tiles), maps all 16 MISFIT wire code IDs (`kernels/src/quant/fitq2.rs`), converts `int8row` embeddings losslessly to `Q8_0`, applies Qwen3.5 `+1.0` RMSNorm and `-exp(A_log)` `ssm_a` transforms, and verifies every `.torc` byte-for-byte via `misfit plan`, `convert-gguf`, `check`, and `check --against`.
2. **Cross-chip bit-exact CPU parity:**
   - Apple M1 Max (`FEAT_DotProd=1`, `FEAT_I8MM=0`, `neon-dotprod`) and Apple M4 (`FEAT_DotProd=1`, `FEAT_I8MM=1`, `neon-i8mm`) produce **bit-exact identical 128-token logits** (`KL = 0.000e0`, `128/128` top-1, `+0.0000%` perplexity) on the identical frozen `4.5 bpw` `.torc` (`sha256: c8d5e4aa29a31a73...`).
   - `seq` (`M=1`) vs. `block=32` prefill is **bit-exact** (`KL = 0.0`, `128/128` top-1) on CPU on both chips.
3. **Native Apple Silicon Metal FITQ 2.0 backend (`--features metal`, opt-in via `MISFIT_FITQ2_BACKEND=metal`):**
   - Passes all 16 codebooks with 0-bit exact raw `int32` MAC parity against the scalar reference and 0-bit identical logits between direct packed (Experiment A) and exact lossless byte-expanded (Experiment B) paths.
   - Beats 10-core M1 Max CPU on batched prefill (`block=32`: **50.1 vs. 37.7 tok/s**, +33%) and `lm_head` (`M=1`: **4.65 ms / 82.2 GB/s** byte-expanded vs. **5.46 ms / 70.0 GB/s** CPU).
   - On `M=1` decode, per-layer synchronous Metal command-buffer dispatch hits a ~0.95 ms/CB floor on M1 Max (~0.68 ms/CB on M4), leaving CPU ahead on `M=1` decode until a resident single-CB GPU forward pass is built.
   - **Small Metal-vs-CPU logit delta (`0.00084` nats KL, `125/128` top-1):** Consistent across M1 Max and M4 (both produce identical Metal logits to 4 decimal places); remains open for first-layer root-cause isolation.
4. **Chip-specific recommendations (`Qwen3.5-2B` FITQ 2.0):**
   - **Apple M4 (16 GB, `FEAT_I8MM=1`):** Use **`neon-i8mm` CPU** for both decode (**33.3 tok/s**) and prefill (**173.8 tok/s** at `block=32`), with **4.5 bpw** as the quality baseline (`17 × 23 = 391` in **0.261 s** over HTTP, `1.79 GiB` RSS, **0.0 MB** swap delta).
   - **Apple M1 Max (64 GB, `FEAT_I8MM=0`):** Use **CPU (`neon-dotprod`)** for `M=1` decode (**19.8 tok/s** at 4.5 bpw) and **Metal** for batched prefill (**50.1 tok/s** at `block=32`, +33%). **4.5 bpw** is the recommended baseline; `3.5 bpw` and `2.5 bpw` degrade non-thinking arithmetic on this 2B model.

---

## 2. `Qwen3.5-2B` FITQ 2.0 Bitrate & Cross-Mac Matrix

Pinned source: `Qwen/Qwen3.5-2B` (`15852e8c16360a2fea060d615a32b45270f8a8fc`), quantised with `Morrowmake/fitq` (`d80d8ee94f7fbd4813824ce56d3904a7a16ea355`, `--vision exact --drafter exact --seed 0`).

### 2.1 Held-out `fitq eval` (8 rows × 512 tok, 2,420 scored tokens)

| Bitrate | `.torc` Size | `.torc` SHA-256 (prefix) | A16 Pooled KL | A8 Pooled KL | HC Flips (`p≥0.9`) | A8 PPL (orig `7.646`) |
| --- | --- | --- | --- | --- | --- | --- |
| **4.5 bpw** | `1.60 GiB` | `c8d5e4aa29a31a73` | `0.011844` | `0.011869` | `0 / 853` (`0.00%`) | `7.694` (`+0.62%`) |
| **3.5 bpw** | `1.44 GiB` | `6d85f960c909de9d` | `0.046914` | `0.047216` | `1 / 853` (`0.12%`) | `7.825` (`+2.33%`) |
| **2.5 bpw** | `1.28 GiB` | `4419f5c75e651ac2` | `0.220455` | `0.219560` | `8 / 853` (`0.94%`) | `8.913` (`+16.57%`) |

### 2.2 MISFIT Inference Results (M1 Max & M4)

| Model / Bitrate | Host & Backend | Decode (`M=1`) | Prefill (`block=32`) | 128-tok KL vs BF16 | `17 × 23` (HTTP) | Peak RSS / Swap Δ |
| --- | --- | --- | --- | --- | --- | --- |
| `4.5 bpw` | M1 Max · CPU (`neon-dotprod`, 10T) | `19.8 tok/s` | `37.7 tok/s` | `0.00889` (`122/128`) | `391` (`0.72 s`) | `1.85 GiB` / `0.0 MB` |
| `4.5 bpw` | M1 Max · Metal Packed (batched CB) | `7.1–10.1 tok/s` | `45.7–46.1 tok/s` | `0.00952` (`119/128`) | `391` (`1.14 s`) | `2.97 GiB` / `0.0 MB` |
| `4.5 bpw` | M1 Max · Metal Expanded (batched CB) | `10.3 tok/s` | **`50.1 tok/s`** | `0.00952` (`119/128`) | `391` (`1.26 s`) | `2.97 GiB` / `0.0 MB` |
| `4.5 bpw` | **M4 · CPU (`neon-i8mm`, 10T)** | **`33.3 tok/s`** | **`173.8 tok/s`** | **`0.00889`** (bit-exact w/ M1) | **`391` (`0.26 s`)** | `1.79 GiB` / `0.0 MB` |
| `4.5 bpw` | M4 · Metal Packed (batched CB) | `15.1 tok/s` | `58.2 tok/s` | `0.00952` (exact w/ M1 Metal) | — | — / `0.0 MB` |
| `3.5 bpw` | M1 Max · CPU (`neon-dotprod`, 10T) | `24.3 tok/s` | `42.6 tok/s` | `0.03005` (`120/128`) | `511` (`0.84 s`) | — / `0.0 MB` |
| `3.5 bpw` | M1 Max · Metal Packed | `7.8 tok/s` | `47.4 tok/s` | `0.02987` (`119/128`) | `511` (`1.07 s`) | — / `0.0 MB` |
| `2.5 bpw` | M1 Max · CPU (`neon-dotprod`, 10T) | `25.4 tok/s` | `44.6 tok/s` | `0.11806` (`110/128`) | `371` (`0.58 s`) | — / `0.0 MB` |
| `2.5 bpw` | M1 Max · Metal Packed | `8.1 tok/s` | `46.8 tok/s` | `0.11544` (`112/128`) | `311` (`0.98 s`) | — / `0.0 MB` |

---

## 3. Section 3 A/B/C Standalone Projection Microbenchmark (Idle GPU)

Shape: `qwen35_gate_fq4p5` (`6144 × 2048`, `fq4p5`, `6.75 MiB` packed / `12.00 MiB` expanded):

| Batch `M` | M1 Max CPU 1T | M1 Max Metal A (Packed) | M1 Max Metal B (Expanded) | M1 Max Metal C (FP16) | M4 CPU 1T | M4 Metal A | M4 Metal B | M4 Metal C |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1` | `1.176 ms` | `0.334 ms` | `0.298 ms` | `0.334 ms` | `0.878 ms` | `0.389 ms` | `0.399 ms` | `0.361 ms` |
| `8` | `9.120 ms` | `0.916 ms` | `0.807 ms` | `0.929 ms` | `7.094 ms` | `1.042 ms` | `0.967 ms` | `1.186 ms` |
| `32` | `36.599 ms` | `2.898 ms` | `2.113 ms` | `3.035 ms` | `28.689 ms` | `3.159 ms` | `2.741 ms` | `3.779 ms` |
| `128` | `147.336 ms` | `9.016 ms` | `7.692 ms` | `11.433 ms` | `115.084 ms` | `10.924 ms` | `9.850 ms` | `14.093 ms` |

- One-time GPU byte expansion cost is `~1.0–1.2 ms` per `6144 × 2048` slab.
- Lossless byte expansion (B) beats direct packed (A) by **12–27%** on `M ≥ 16` prefill on both chips while staying **0-bit identical** to A.

---

## 4. Agent D Handoff · Stock ToRc `v0.1.19` (`Qwen3.5-2B-pure-Q4_0`)

- **Engine:** Upstream `Rendeverance/ToRc` `v0.1.19` (`006fb69c82381e3a8687c21063e56a6226626ed6`), built natively with Rust on each Mac.
- **Artifact:** `Qwen3.5-2B-pure-Q4_0.gguf` (`sha256: 77c6c501a7be53e846017c39663d70f8673d9e3a3ec0ca6fcf185900ea7eabcc`) → `Qwen3.5-2B-pure-Q4_0.torc` (`1.03 GiB`, `260` tensors, `25` packs including `Mtp: 1`, `sha256: bada7d2b545f5b9613b7b68e873ad2c10eb4d4d0ab6d3a0d41932168e691bbcb`, verified with `torc check --against`).
- **Command:** `torc-server <model.torc> 18090 auto 20480` + `node tools/bench/torc-bench.js 18090` (warmed, 2 runs per prompt size, default MTP enabled).

| Prompt | M1 Max Read (run 1 / run 2) | M1 Max Write (run 1 / run 2) | M4 Mini Read (run 1 / run 2) | M4 Mini Write (run 1 / run 2) |
| --- | --- | --- | --- | --- |
| `alice` | `89.5` / `109.4` tok/s | `7.2` / `18.7` tok/s | **`378.4` / `376.9`** tok/s | **`97.8` / `92.5`** tok/s |
| `1k` | `202.0` / `203.4` tok/s | `45.9` / `52.3` tok/s | **`351.8` / `346.5`** tok/s | **`119.5` / `118.3`** tok/s |
| `4k` | `201.1` / `200.8` tok/s | `65.1` / `42.9` tok/s | **`281.2` / `266.3`** tok/s | **`85.6` / `78.2`** tok/s |
| `8k` | **`174.5` / `162.2`** tok/s | `11.4` / `38.1` tok/s | `139.8` / `132.7` tok/s | `28.9` / `24.7` tok/s |
| `16k` | **`168.8` / `171.6`** tok/s | **`53.2` / `61.0`** tok/s | `119.0` / `119.8` tok/s | `22.5` / `22.0` tok/s |

- **Footprint & stability:** M1 Max peak RSS `2.38 GiB` (`0.0 MB` swap delta); M4 mini peak RSS `2.44 GiB` (`0.0 MB` swap delta).
- **Compatibility findings for Agent D:**
  1. Stock `torc-bench.js` prints `hwscan not found` on macOS (expected — `torc-hwscan` is Windows-only) and always appends to `torc-bench.csv` in the current working directory (ignores `--csv`).
  2. On short/medium prompts (`alice`–`4k`), M4's `FEAT_I8MM` gives **1.7–3.5× higher prefill** and **~2.3× higher decode** than M1 Max (`119 tok/s` vs `49 tok/s` at `1k`). At `8k`–`16k`, M1 Max's wider memory bandwidth (`400` vs `120 GB/s`) overtakes M4 on both read (`170` vs `119 tok/s`) and write (`57` vs `22 tok/s`).

---

## 5. Upstream `Morrowmake/fitq` MPS Fix Package

- Packaged separately as a clean 12-commit branch (`agent-c/mps-upstream-pr`) + exported patch series with 7 passing MPS/macOS regression tests covering FP64 CPU isolation (`trellis`, `hadamard`, `cholesky`, `rounding`, `twosided`, `ends`, `quantizers`), MPS device placement, and macOS disk-bounded `H_out` chunking.
- Quantisation performance note: `Morrowmake/fitq` currently lacks a fused shared-memory Metal Viterbi encoder and performs synchronous per-wavefront status checks on MPS (~19 min/layer on M1 Max vs. ~23–28 s/layer on RTX 5070 Ti CUDA).
