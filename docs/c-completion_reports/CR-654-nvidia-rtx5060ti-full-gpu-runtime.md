# CR-654: NVIDIA RTX 5060 Ti (`sm_120`) Full-GPU-Resident Runtime, Tensor Core Prefill & Split-RaBitQ `lm_head`

- **Status:** Completed & Verified (dense Gemma 4 12B FITQ2 2.5 & 3.5 bpw live HTTP serving; multi-model extension to Qwen/LFM3/Inkling/NemoChonk queued as follow-up)
- **Date:** 2026-12-31
- **Hardware:** NVIDIA GeForce RTX 5060 Ti (`16 GiB` GDDR7, `36 SMs`, `128-bit` bus, `14,001 MHz`, `448.0 GB/s` theoretical, **`427.1 GB/s` measured sustained read**, `32 MiB` L2, `sm_120`, `CUDA 13.3`)
- **Starting Baseline:** `ff7f2f2` (`CR-653`) — `37.3 ms/tok` (`26.8 tok/s` `misfit-gemma`, `25.6 tok/s` live HTTP 160-token code, `56.7 tok/s` 198-token prompt)

## Summary of Changes

1. **Shared zero-LUT FITQ2 CUDA header (`kernels/src/platform/cuda/fitq2_decode.cuh`):**
   - Consolidated all 16 canonical FITQ2 codebooks (`fq0p5..fq6` + `plain8`), `dp4a.u32.s32`, warp-only orthonormal `H_128` Walsh-Hadamard transform (`wht128_warp_inplace`, zero shared memory / zero `__syncthreads()`), warp reductions, and `gelu_tanh_f32`.
   - Fixed `code_words_per_tile` mapping for `code_idx` 8..14 (`24, 28, 32, 36, 40, 44, 48`) and exact `CODE_IDX -> W_WORDS` dispatch in `launch_fitq2_mat`.
2. **Full-GPU-resident dense Gemma 4 CUDA runtime (`kernels/src/platform/cuda/gemma_cuda.cu`, `gemma_mod.rs`):**
   - Entire model (`token_embd` Q8_0, all 48–60 layers FITQ2 + norms + scalars, double-precision precomputed `d_inv_freq_full`/`d_inv_freq_swa`, `output_norm`, `lm_head` FTQ2) and FP16 KV caches stay resident in VRAM.
   - **Zero per-layer CPU↔GPU round trips:** `m == 1` decode captures the full forward pass into a single CUDA Graph reading `(token_id, pos)` from device memory (`MISFIT_CUDA_GRAPH=1`, default on).
   - **Register-resident fused decode kernels (`m == 1`):**
     - `gemma_rmsnorm_prep_a8_reg_kernel` and `gemma_post_add_next_norm_prep_reg_kernel` keep all 3,840 elements in registers across 30 warps (collapsing `post_norm_add + next_norm + suh + H_128 + A8_quant` from 3 launches to 1; `norm` dropped `3.15 ms → 0.55 ms`, **5.7×**).
     - `gemma_fitq2_multi3_gemv_kernel` + `fitq2_multi3_epilogue_warp_h128_kernel` fuse `Q+K(+V)` (`48/48` layers share `suh`) and `Gate+Up` (`48/48` layers share `suh`), eliminating wave-tail under-utilisation (`qkv`: `3.43 → 2.00 ms`).
     - **`u2`/`u3` software-unrolled FITQ2 GEMV** (selected from cold-DRAM microbench: `down_fq2` `274 → 337 GB/s`, `down_fq3` `301 → 381 GB/s`, `down_fq3p5` `354 → 389 GB/s`, `head_fq6` `414 GB/s` = **97.0% of sustained peak**).
   - **Dynamic Split-KV Flash-Decoding (`FA_SPLITS = 16`, `__half2` loads, zero barriers in KV loop):**
     - Eliminated sequential single-block attention bottleneck at long context: 1,024-token decode dropped from `34.5 ms/tok (29.0 tok/s)` to **`17.4 ms/tok (57.6 tok/s)`**; `m=2` at `pos=512` dropped from `53.38 ms` to **`2.94 ms` (18.2×)**.
   - **Self-contained `sm_120` INT8 Tensor Core Prefill (`mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`, zero cuBLAS dependency):**
     - 0-bit exact `s32` MAC parity verified against `dp4a` reference (`tail_check 73×256×384`: 0/18,688 mismatches; `exact_128 128×512×512`: 0/65,536 mismatches).
     - Added 1-line XOR shared-memory swizzle (`mma_swz` / `mma_swz_u4`) to eliminate 32-way bank conflicts, jumping microbench throughput from `35.9 TOP/s` to **`63.8 TOP/s` (+78%)** on `gate_fq2` (`60.4 TOP/s` on `down_fq2`, `59.9 TOP/s` on `q_fq2`).
   - **Shared-memory Tiled Online FlashAttention Prefill (`gemma_flash_attn_tiled_kernel`):**
     - `BQ=16` queries share FP16 KV tiles in shared memory (`attn(m=512)` dropped `136.4 ms → 38.0 ms`, **3.6×**).
3. **Native CUDA Split-RaBitQ `lm_head` (`kernels/src/platform/cuda/rabitq_cuda.cuh`):**
   - Reuses MISFIT's portable `RabitqHeadIndex` (`model/src/layers/rabitq_head.rs`) with zero duplicated calibration math.
   - Transposes `code1` on upload to coalesced SoA `[n_grp, n_words, 128]` (`137.0 MiB` total with `p_q8`), runs 4-bit `QueryBitPlanes` `__popc` Stage-1 screening (4× unrolled) across all 2,048 128-row groups, evaluates top-4 seed groups for exact lower bound `L`, and evaluates exact `fq6` + `H_128` + `svh`/`svh_zero` ONLY on surviving groups (100% GPU-resident, zero host sync, CUDA Graph capturable; opt-in via `MISFIT_CUDA_RABITQ=1`).
   - Cut `lm_head` latency from **`1.86 ms` → `0.63–0.73 ms`** (`surv_groups=1–2, overflow=0` at `z=4.5`).
4. **4-byte GPU-resident greedy fast path & switch normalization:**
   - Wired `Gemma::forward_argmax` in `model/src/models/gemma/serve.rs` (transfers **4 bytes** instead of 1 MiB logits and skips softcap when greedy without penalties; also guards empty `self.hid` when no drafter is loaded).
   - Fixed `kernels/src/switches.rs` so `get`/`given`/`is`/`num` normalize `MISFIT_*` → `TORC_*` consistently with `set()`.

## Measured Results (RTX 5060 Ti, `sm_120`, Live `misfit-server` HTTP)

### Gemma 4 12B FITQ2 Progression (`misfit-gemma` & live HTTP)

| Stage | Decode `m=1` (`2.5 bpw`) | Prefill (`1K`, `2.5 bpw`) | Decode `m=1` (`3.5 bpw`) | Prefill (`1K`, `3.5 bpw`) |
|---|---:|---:|---:|---:|
| CPU `x86-avx2` (8t) | 1,847.6 ms (**0.54 tok/s**) | ~45.5 tok/s | — | — |
| `CR-653` CUDA matmul v3 | 37.3 ms (**26.8 tok/s**) | 56.7 tok/s (198t) | 40.3 ms (24.8 tok/s) | — |
| Full-GPU v1 (CUDA Graph) | 18.1 ms (55.3 tok/s) | 202.3 tok/s (`dp4a`) | — | — |
| Wave 1 (Fused + Split-KV) | 15.0 ms (66.5 tok/s) | 202.3 tok/s | — | — |
| Wave 1.5+2 (`u2`/`u3` + MMA) | 13.4 ms (74.8 tok/s) | 923.5 tok/s | — | — |
| Wave 3 (Tiled FA + exact RoPE) | 13.4 ms (74.9 tok/s) | 1,146.2 tok/s | 16.5 ms (60.5 tok/s) | 1,100.7 tok/s |
| Wave 3.5 (XOR-swizzled MMA) | 13.3 ms (**74.9 tok/s**) | **1,671.6 tok/s** | — | **1,531.5 tok/s** |
| Wave 4 (+ Split-RaBitQ `z=4.5`) | **11.99 ms (83.4 tok/s)** | **1,671.6 tok/s** | **15.13 ms (66.1 tok/s)** | **1,531.5 tok/s** |

### Live HTTP `misfit-server` (`ctx=4096`, `temperature=0.0`)

| Configuration | VRAM (MiB) | Load | Short PP | `1,957t` PP | `3,025t` PP | Math TG | `160t` Code TG | `1,957t` TG | `3,025t` TG | Needle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2.5 bpw, Full `lm_head` | 7,379 | 0.91 s | 749.5 tok/s | 1,461.2 tok/s | 1,348.7 tok/s | 85.2 tok/s | **76.5 tok/s** | 62.3 tok/s | 56.2 tok/s | `AZURE-7419.` |
| 2.5 bpw, Split-RaBitQ (`z=4.5`) | 7,521 | 8.62 s | 751.0 tok/s | **1,462.0 tok/s** | **1,346.9 tok/s** | **93.9 tok/s** | **83.9 tok/s** | **66.5 tok/s** | **59.8 tok/s** | `AZURE-7419.` |
| 3.5 bpw, Full `lm_head` | 8,683 | 1.13 s | 649.6 tok/s | 1,345.7 tok/s | 1,249.7 tok/s | 63.3 tok/s | **61.9 tok/s** | 54.0 tok/s | 48.3 tok/s | `AZURE-7419` |
| 3.5 bpw, Split-RaBitQ (`z=4.5`) | 8,827 | 8.76 s | 649.1 tok/s | **1,344.5 tok/s** | **1,248.1 tok/s** | **68.4 tok/s** | **66.6 tok/s** | **57.1 tok/s** | **51.0 tok/s** | `AZURE-7419` |

*(All Split-RaBitQ HTTP outputs matched full `lm_head` outputs verbatim across math, code, needle recall, and summarization.)*

## Roofline & Remaining Physical Limiters

Sustained read bandwidth measured via 2 GiB `__ldg uint4` sweep on this RTX 5060 Ti: **`427.1 GB/s`** (95.3% of `448.0 GB/s` theoretical peak). Gemma 4 12B 2.5 bpw text FITQ weights total **`4.181 GB`** (`3.424 GB` body + `0.757 GB` `lm_head`).

- **Full `lm_head` decode ceiling:** `9.79 ms/tok` (**`102.2 tok/s`**). Achieved: **`13.07 ms` (`76.5 tok/s`, 74.9%)** on 160t code, **`11.74 ms` (`85.2 tok/s`, 83.4%)** on short math.
- **Split-RaBitQ decode ceiling (`~3.568 GB`):** `8.35 ms/tok` (**`119.7 tok/s`**). Achieved: **`11.92 ms` (`83.9 tok/s`, 70.1%)** on 160t code, **`10.65 ms` (`93.9 tok/s`, 78.4%)** on short math.
- **Per-phase `m=1` non-graph breakdown (`2.5 bpw`, `PROF`):** `gate+up=5.18 ms (329 GB/s)`, `down=3.09 ms (285 GB/s)`, `qkv=2.00 ms (258 GB/s)`, `wo=1.47 ms (218 GB/s)`, `head=1.84 ms full (411 GB/s = 96.3%) / 0.63–0.73 ms Split-RaBitQ`, `attn=0.74 ms (short)`, `qkvp=0.60 ms`, `norm=0.58 ms`.
- **Remaining physical gaps to close next:**
  1. **Long-context KV decode bandwidth:** At `pos=3,025`, reading `0.386 GB` FP16 KV (40 SWA×1024 + 8 full×3025) adds `4.8 ms` (`~80 GB/s`) vs `0.90 ms` roofline. Moving to cooperative `FA_SPLITS=32` and **Q8_0 KV cache** halves KV bytes and closes most of this gap.
  2. **Decode `fq2` SWAR + small-`N` wave tails:** `fq6` `lm_head` already hits 96–97% of sustained peak, whereas `fq2` (`38.3%` of bytes) sits at 60–77% due to higher instructions/byte and smaller `N`.
  3. **Split-RaBitQ `prep_query` + exact seed/survivor eval:** `~0.30 ms` overhead above the `0.34 ms` raw `code1+p_q8` streaming floor.
  4. **Prefill Tensor Core + Attention:** XOR-swizzled `mma.sync.m16n8k32` hit **`63.8 TOP/s`** (~34% of `sm_120` peak) and tiled FP16 FlashAttention takes `38 ms` at `m=512`; next step is double-buffered `cp.async` larger tiles + FlashAttention-2 `mma` prefill.
  5. **Speculative decoding (`gemma4-12b-assistant-bf16.gguf`) & multi-model extension:** Extend shared `fitq2_decode.cuh` / `rabitq_cuda.cuh` / XOR-swizzled MMA primitives to Qwen3.8, LFM3, Inkling 2 Mini, and NemoChonk (including `self.hid` copy-back when drafter is active).

## Verification

- `cargo +1.101.0 test --locked --release -p torc-kernels --features cuda --lib cuda_all_16_codes_raw_mac_and_matmul_parity`: 16/16 codebook exact `s32` MAC parity on RTX 5060 Ti.
- `test_mma`: 0-bit exact `s32` MAC parity (`0/18,688` tail, `0/65,536` exact).
- `cargo +1.101.0 test --locked -p torc-kernels --lib quant::fitq2`, `torc-kernels --lib switches`, `torc-model --test switches`: passed.
- Numerical check: `CR-653` CUDA matmul vs CPU `scalar` bit-identical (`0.0000e+00`, 8/8); full-GPU FP16-KV vs `CR-653` `cos=0.99997` (`mae=0.031`) at `pos 0..3`, clean PPL (`8.162` chunk 1), and verbatim matching answers on all 4 live HTTP benchmarks.
- GPU 1 left completely untouched throughout; temporary files removed and GPU 0 returned idle.
