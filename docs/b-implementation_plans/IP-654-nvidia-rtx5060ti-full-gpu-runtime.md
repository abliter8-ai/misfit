# IP-654 — Full-GPU-Resident CUDA Runtime, Tensor Core Prefill & Split-RaBitQ (RTX 5060 Ti `sm_120`)

## Goal

Drive **Gemma 4 12B FITQ2 (2.5 & 3.5 bpw)** on the **RTX 5060 Ti (16 GiB, `sm_120`)** from CR-653's host-round-tripped baseline (**26.8 tok/s decode, 56.7 tok/s prefill**) toward the card's measured GDDR7 physical ceiling (**427.1 GB/s sustained read-only, 95.3% of 448.0 GB/s theoretical peak**):

- **Decode physical roofline (2.5 bpw):**
  - Full `lm_head` (`4.181 GB` text FITQ): `9.79 ms/tok` (**102.2 tok/s** ideal)
  - With Split-RaBitQ `lm_head` (`~3.52 GB` effective): `8.24 ms/tok` (**121.3 tok/s** ideal)
- **Prefill compute roofline:**
  - `sm_120` INT8 Tensor Cores (`mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`, ~190 TOP/s) — **exact `i32` accumulation**, zero FP16 weight materialisation.

## Milestones (each verified, benchmarked A/B, and logged)

1. **M1 — Shared decode header + Full-GPU-Resident dense Gemma 4 graph (`gemma_cuda.cu` + `cuda_gemma.rs`):**
   - Extract `kernels/src/platform/cuda/fitq2_decode.cuh` (all 16 codebooks, `dp4a.u32.s32`, `__funnelshift_l`).
   - Keep **all** weights (`token_embd` Q8_0, 48 layers of FITQ2 + norms + scalars, `rope_freqs`, `output_norm`, `output.weight` FTQ2) and **KV caches** (FP16 / optional Q8) resident in VRAM.
   - Fuse GPU-side ops: embed lookup, `rms_norm` + `H_128` + `suh` + `q8` quant, `q_norm`/`k_norm`/`norm_plain(V)` + proportional RoPE + KV write (`k_eq_v` on full layers), GPU Flash-Decoding attention (sliding window 1024 + full causal, unscaled, `hd=256/512`), `post_attention_norm` + residual, `GeGLU` + `H_128` + `suh` + `q8` quant, `post_ffw_norm` + residual + `layer_output_scale`, final norm + `lm_head` + softcap + optional GPU argmax.
   - Eliminate all per-matrix CPU↔GPU round trips.
2. **M2 — Decode Kernel Hill-Climb (target >340–390 GB/s on RTX 5060 Ti):**
   - Codebook-specialized template kernels (no runtime `switch(code_idx)` inside hot loops).
   - Fused `Q/K/V` and `Gate/Up` activation preparation (read input once, rotate/quant once per unique `suh`, fuse `GeGLU` right after `gate`+`up`).
   - Hill-climb threads/warps/unroll per `(N, K, code_idx)` shape against the 427.1 GB/s STREAM ceiling.
3. **M3 — CUDA Graph Capture for Decode:**
   - Capture the full 48-layer decode forward pass into a single `cudaGraphExec_t` reading `(token_id, pos)` from device memory; execute each token with one `cudaGraphLaunch`.
4. **M4 — Tensor Core Prefill (`mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32`):**
   - Native Blackwell INT8 Tensor Core GEMM decoding FITQ2 tiles directly into shared memory (`u8`) × activation tiles (`s8`) → exact `s32` accumulation, paired with GPU tiled FlashAttention prefill (sliding window + full causal).
   - Zero external library dependency (no cuBLAS/cuBLASLt version coupling).
5. **M5 — Native CUDA Split-RaBitQ `lm_head`:**
   - Upload MISFIT's portable `RabitqHeadIndex` (`u`, `p_q8`, `e_pq`, `rot_s1`/`s2`/`perm`, `code1`, `code2_mag`, `popcnt1`, `scale1/2`, `sigma1/2`, `norm_perp`) to VRAM.
   - Run Stage-1 1-bit + Stage-2 magnitude screening on GPU using `__popcll` + ballot/compaction, then exact FITQ2 evaluation on survivors only. Verify 0-miss exact/audit parity.
6. **M6 — KV Cache Quantisation (FP16 vs Q8) & Multi-Model Extension:**
   - Benchmark FP16 vs Q8 KV cache at 4K/8K/16K/32K.
   - Test speculative decoding (`gemma-4-12B-it-assistant`) and extend reusable kernels/CUDA backend to LFM3-1.7B, Inkling 2 Mini 3.5 bpw, and verify Qwen/NemoChonk readiness.

## Verification Bar

- Every milestone checks numerical parity vs CPU reference (cosine, max abs diff, top-1 agreement) and exact raw MAC / Split-RaBitQ audit gates before trusting speed numbers.
- Live `misfit-server` HTTP benchmarks (warmup + repeated prompts at short, 1K, 4K, and 16K where supported) recording TTFT, prompt tok/s, decode tok/s, peak VRAM, RSS, and swap.
