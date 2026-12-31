# IP-653 — Native CUDA (`sm_120`) FITQ 2.0 Backend for NVIDIA RTX GPUs

## Goal

Deliver, verify, and benchmark MISFIT's first native NVIDIA CUDA FITQ 2.0 backend targeting Blackwell (`sm_120`), qualified on the **RTX 5060 Ti (16 GiB)** with a real FITQ2 model that fits comfortably inside VRAM.

## Scope & Architecture

Follow the exact backend contract established by `hip` (`cfg(fitq2_hip)`) and `metal` (`cfg(fitq2_metal)`):

1. **Cargo & build (`kernels/Cargo.toml`, `model/Cargo.toml`, `kernels/build.rs`, `kernels/src/lib.rs`, `kernels/src/platform/mod.rs`):**
   - Add opt-in feature `cuda` (`kernels/cuda`, `model/cuda = ["torc-kernels/cuda"]`).
   - Add `build_cuda()` in `kernels/build.rs`: locate `nvcc` (`NVCC` → `CUDA_PATH/bin/nvcc` → `/usr/local/cuda/bin/nvcc` → `PATH`), compile `src/platform/cuda/fitq2_cuda.cu` with `-O3 --std=c++17 -Xcompiler -fPIC` and `-arch=<MISFIT_CUDA_ARCH>` (default `sm_120`), archive `libtorc_fitq2_cuda.a`, link `cudart` and `stdc++`, and emit `cargo:rustc-cfg=fitq2_cuda`.
   - Zero impact on non-CUDA builds (CPU, HIP, Metal).

2. **Native CUDA FITQ 2.0 kernels (`kernels/src/platform/cuda/fitq2_cuda.cu`):**
   - All 16 canonical FITQ 2.0 codebooks (`fq0p5`..`fq6` + `plain8`) decoded on-the-fly in registers directly from MISFIT's output-tile-major `[N/16, K/16, W]` `u32` slabs — zero lookup tables, using hardware PTX **`dp4a.u32.s32`** (exact `u8 × s8 → i32` for all 16 codes including `plain8`!) and **`__funnelshift_l`**.
   - **Resident immutable slab cache** in VRAM (`cudaMalloc`), keyed by `(tiles_ptr, tiles_len, srow_ptr, code_id, rows_n, cols_k, fingerprint)`, with LRU eviction under optional `MISFIT_CUDA_CACHE_MB` (default: fit available VRAM with headroom) and explicit `clear_weight_cache()`.
   - **Exact raw MAC oracle kernel (`fitq2_cuda_raw_mac_s32`)**: bit-exact `s32` parity check across all 16 codebooks vs `fitq2_raw_mac_s32`.
   - **Optimized warp-cooperative GEMV/GEMM kernel (`fitq2_cuda_matmul_a8`)**:
     - Decode (`m == 1` / small `m`): 4 warps per 16-row tile (`f = 0..15`), coalesced `u32` tile loads, shared-memory activation cache, hardware `dp4a.u32.s32`, warp-shuffle reduction, exact per-block A8 zero-point correction (`(2 * raw - centre_x2 * sum_a) * sx`), and fused `0.5 * unit * srow[r]` scale.
     - Prefill (`m > 1`): batched activation tiling across `m` so each weight tile is decoded once and multiplied against multiple activation rows in registers!
     - Reused persistent device staging buffers for activations/outputs (no per-call `cudaMalloc`/`cudaFree`), single stream, explicit error checking on every CUDA call.
   - **Device output epilogue (`fitq2_cuda_epilogue_h128`)** for `rot_out == 128` + `svh`/`svh_zero` (with host `apply_output_epilogue` fallback for any non-128 `rot_out` or DeltaNet row reorder).
   - **Multi-matrix batch entry (`fitq2_cuda_matmul_batch`)** for launching multiple whole-matrix jobs back-to-back on the same CUDA stream with a single sync.

3. **Safe Rust wrapper (`kernels/src/platform/cuda/mod.rs`):**
   - Device selection via `MISFIT_CUDA_DEVICE` / `TORC_CUDA_DEVICE` (defaults to device `0` respecting `CUDA_VISIBLE_DEVICES`, so on multi-GPU hosts we can pin a specific GPU UUID/index without touching sibling GPUs).
   - Mirrors `hip`/`metal` API: `device_info()`, `stats()`, `clear_weight_cache()`, `fitq2_cuda_raw_mac_s32()`, `fitq2_cuda_matmul_range()`, `fitq2_cuda_matmul_batch()`.

4. **Backend dispatch (`kernels/src/quant/fitq2.rs`):**
   - Add `Fitq2Backend::Cuda` (`"cuda"`).
   - Support `MISFIT_FITQ2_BACKEND=cuda` (and `auto` when `MISFIT_CUDA=1` / `TORC_CUDA=1`), optional `MISFIT_CUDA_MIN_M` hybrid threshold, and `prefers_whole_matrix_dispatch_for_m(m)`.
   - Dispatch inside `try_fitq2_matmul_range()` and `fitq2_matmul_batch()`.
   - Preserve all existing backend names/behavior and update `SWITCHES.md` if needed so `switches` test passes.

5. **Device & model verification plan (on RTX 5060 Ti `sm_120`, 16 GiB):**
   - Stop `comfyui-qwen-aux.service` on GPU 0 (already done; GPU 1 RTX 5070 Ti remains untouched).
   - Pin all runs to GPU 0 (`CUDA_VISIBLE_DEVICES=<RTX-5060-Ti-UUID>`).
   - Run full `#[cfg(fitq2_cuda)]` unit parity tests:
     1. All 16 codebooks: **0-bit exact `s32` MAC match** against scalar oracle.
     2. All 16 codebooks: end-to-end `fitq2_matmul_range` parity with `rot_in=128`, `rot_out=128`, `suh`/`svh`, `svh_zero` dead rows, `y_stride > n`, `nt_begin..nt_end` slices, `m = 1, 2, 4, 8, 17, 64, 128`, `K = 256, 768, 3840`.
     3. Multi-matrix batch parity + concurrency safety test.
     4. Real-shape microbenchmark (`m = 1` decode & `m = 128/256` prefill bandwidth GB/s).
   - End-to-end real-model serving & CPU-vs-CUDA parity check on **Gemma 4 12B FITQ2 2.5 bpw** (4.90 GiB `.torc` — fits completely inside 16 GiB VRAM!) AND **LFM3-1.7B FITQ2 4.5 bpw** (if time/value warrants, fast sanity check).
     - Measure load time, VRAM used (`nvidia-smi`), host RSS, swap, CPU vs CUDA prompt tok/s, decode tok/s, logit parity (`cos` + top-1 agreement), and live HTTP `/v1/chat/completions` coherence.
