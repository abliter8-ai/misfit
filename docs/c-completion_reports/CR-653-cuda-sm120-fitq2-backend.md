# CR-653 — Native CUDA (`sm_120`) FITQ 2.0 Backend (RTX 5060 Ti)

- **Plan:** [IP-653-cuda-sm120-fitq2-backend.md](../b-implementation_plans/IP-653-cuda-sm120-fitq2-backend.md)
- **Date:** 2026-12-31
- **Status:** Complete (all 16 FITQ 2.0 codebooks verified bit-exact on RTX 5060 Ti `sm_120`; Gemma 4 12B 2.5 bpw and 3.5 bpw verified end-to-end)

## Summary

MISFIT now ships an opt-in native NVIDIA CUDA FITQ 2.0 backend (`--features cuda`, `cfg(fitq2_cuda)`), tested and benchmarked on an **NVIDIA GeForce RTX 5060 Ti (16 GiB, `sm_120`, CUDA 13.3, driver 595.91.07)**:

1. **Build & backend wiring:**
   - Added `cuda` feature in `kernels/Cargo.toml` and `model/Cargo.toml` (`torc-kernels/cuda`), keeping CPU, HIP, and Metal builds unaffected.
   - Added `build_cuda()` in `kernels/build.rs`: discovers `nvcc` (`NVCC` → `CUDA_PATH`/`CUDA_HOME` → `/usr/local/cuda/bin/nvcc` → `PATH`), compiles `fitq2_cuda.cu` for `MISFIT_CUDA_ARCH` (default `sm_120`), links `cudart`, and enables `cfg(fitq2_cuda)`.
   - Added `Fitq2Backend::Cuda` (`"cuda"`) in `kernels/src/quant/fitq2.rs`, with `MISFIT_CUDA_DEVICE` (device selection), `MISFIT_CUDA_CACHE_MB` (VRAM LRU budget), and `MISFIT_CUDA_MIN_M` (optional CPU hybrid threshold).
2. **Native CUDA kernels (`kernels/src/platform/cuda/fitq2_cuda.cu` & `mod.rs`):**
   - Zero-LUT register decoding for all 16 canonical FITQ 2.0 codebooks (`fq0p5`..`fq6` + `plain8`) directly from output-tile-major `[N/16, K/16, W]` `u32` slabs using PTX `dp4a.u32.s32` (exact `u8 × s8 → i32`) and `__funnelshift_l`.
   - Zero-barrier 4×8 warp-shuffle GEMV (`m == 1`, 4 warps/tile, 4 rows × 8 K-lanes/warp, 3 `__shfl_down_sync` ops, zero shared memory, zero `__syncthreads()`, straight-line `a8_block == 128` fast path).
   - Zero-barrier batched 4×8 warp-shuffle GEMM (`m > 1`, `BM = 4 / 8 / 16` activation reuse per weight tile decode).
   - On-device `H_128` Walsh-Hadamard + `svh`/`svh_zero` epilogue kernel for 128-row-aligned ranges (with host fallback for non-128 `rot_out` or DeltaNet row reorder).
   - Persistent VRAM slab cache (LRU eviction) and reused device staging buffers, plus a single-stream multi-matrix batch launcher.

## Verification Evidence

All CUDA tests ran on **NVIDIA GeForce RTX 5060 Ti (16,311 MiB, `sm_120`, driver 595.91.07, CUDA 13.3, `rustc 1.101.0`, Linux x86-64)** pinned exclusively to GPU 0.

### Kernel parity & regression checks

| Check | Result |
| --- | --- |
| `cuda_all_16_codes_raw_mac_and_matmul_parity` (release, RTX 5060 Ti) | **Passed (0.17 s)** — exact 0-bit `s32` MAC match across all 16 codebooks (`m = 1, 4, 17`), end-to-end `matmul_range` diff `< 1e-4`, non-zero `nt_begin` slice, dead rows (`svh_zero`), stride padding preserved, `K = 768` multi-block, multi-matrix batch parity. |
| CPU regression (`torc-kernels --lib quant::fitq2`) | **6/6 passed** |
| Switch consistency (`torc-model --test switches`) | **1/1 passed** |

### Kernel iteration A/B (Gemma 4 12B `N=15360, K=3840` `fq2` & end-to-end 2.5 bpw decode)

| Kernel version | `m=1` microbench | `m=128` microbench | `m=256` microbench | Gemma 4 12B decode (`misfit-gemma`) | Logit parity vs `x86-avx2` |
| --- | --- | --- | --- | --- | --- |
| CPU (`x86-avx2`, 8t) | — | — | — | `1847.6 ms/tok` (**0.5 tok/s**) | baseline |
| CUDA v1 (`kp=8`, shared mem, 2× `__syncthreads()`) | `0.097 ms` (152.7 GB/s) | `6.611 ms` (2.28 TOP/s) | `13.172 ms` (2.29 TOP/s) | `40.4 ms/tok` (**24.8 tok/s**) | **all 8 positions bit-identical** |
| CUDA v2 (`kp=2`, 1 warp/tile, 0 barriers) | `0.078 ms` (189.9 GB/s) | `6.742 ms` (2.24 TOP/s) | `13.480 ms` (2.24 TOP/s) | `53.9 ms/tok` (**18.5 tok/s**) | **all 8 positions bit-identical** |
| **CUDA v3 (`kp=8`, 4×8 warp-shuffle, 0 barriers)** | **`0.079 ms` (186.4 GB/s)** | `7.626 ms` (1.98 TOP/s) | `15.199 ms` (1.99 TOP/s) | **`37.3 ms/tok` (26.8 tok/s, 49.5× vs CPU)** | **all 8 positions bit-identical** |

v2 improved `N=15360` by +24.4% but starved SM occupancy on smaller-`N`/larger-`K` projections (`attn_k`, `attn_v`, `attn_q`, `attn_o`, `ffn_down`). v3 preserves full `kp=8` occupancy while eliminating shared memory and barriers, delivering the fastest real-model decode (`37.3 ms/tok`).

### End-to-end real-model serving (RTX 5060 Ti, CUDA v3)

| Model | File / VRAM | Load | Prompt tok/s | Decode tok/s | Verification |
| --- | --- | --- | --- | --- | --- |
| **Gemma 4 12B FITQ2 2.5 bpw** (`misfit-server`, `ctx=4096`) | 4.90 GiB `.torc` · **4,895 MiB** used / 16,311 MiB (11.4 GiB free) | 2.0 s | 48.1 (22 tok) · 54.1 (42 tok) · **56.7** (198 tok) | **25.6** (160 tok code, 39.2 ms/tok) · **28.0** (18 tok math, 37.7 ms/tok) · **30.8** (5 tok) | Exact factual, code (`is_prime`), math (`80 km/h`), and 198-token needle recall (`The fox jumped.`). All 8 × 262,144 raw logits bit-identical to `x86-avx2` CPU. |
| **Gemma 4 12B FITQ2 3.5 bpw** (`misfit-gemma`, `ctx=512`) | 6.17 GiB `.torc` | 0.6 s | — | **24.8** (40.3 ms/tok) | `plan` / `convert-gguf` / `check` OK; clean greedy answer (`The capital of France is Paris.`). |

## Known Limitations & Next Steps

- **Host-round-tripped graph ops:** Currently CUDA accelerates `fitq2_matmul_range` and `fitq2_matmul_batch` (with per-call H2D/D2H staging of activations/outputs and CPU-side norms/RoPE/attention/Q8_K quantisation). Keeping full-layer activations resident on GPU (plus fused RMSNorm/RoPE/attention/GeGLU and CUDA Graph capture for decode) is the major lever to push Gemma 4 12B from **25–31 tok/s** toward the RTX 5060 Ti's GDDR7 bandwidth ceiling.
- **Prefill tensor cores:** `m > 1` currently uses `dp4a.u32.s32` (~2.0–2.3 TOP/s). Adding an `mma.sync` / WMMA int8/fp16 prefill path will substantially raise long-prompt tok/s.
- **Multi-architecture validation:** Qualified on Gemma 4 12B (2.5 & 3.5 bpw); testing other model families (Inkling 2 Mini, Qwen3.8 27B 2.5 bpw, LFM3-1.7B) on CUDA remains pending.
