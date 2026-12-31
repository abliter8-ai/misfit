// SPDX-License-Identifier: MIT OR Apache-2.0
// Full-GPU-resident dense Gemma 4 CUDA runtime for MISFIT (Blackwell sm_120 and sm_61+).
// Eliminates all per-layer CPU<->GPU round trips:
//   - All weights (token_embd Q8_0, 48-60 layers FITQ2 + norms + scalars, rope_freqs, output_norm, lm_head FTQ2)
//     and KV caches (FP16) stay resident in VRAM.
//   - Decode (m == 1) captures the entire forward pass + argmax into a single CUDA Graph reading (token_id, pos)
//     from device memory.
//   - Prefill (m > 1) executes 100% on GPU (with batched FITQ2 GEMM and causal/SWA FlashAttention).

#include "fitq2_decode.cuh"
#include "fitq2_prefill_cu.cuh"
#include "gemma_draft_cuda.cuh"
#include "gemma_fa_i8.cuh"
#include "rabitq_cuda.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace fitq2_cu;

namespace {

// ─── Fused GPU Helper Structures ────────────────────────────────────────────

struct Fitq2MatGpu {
    uint32_t* d_tiles = nullptr;
    float* d_srow = nullptr;
    uint32_t* d_suh_bits = nullptr;
    uint32_t* d_svh_bits = nullptr;
    uint32_t* d_svh_zero = nullptr;
    int code_idx = 0;
    int rows_n = 0;
    int cols_k = 0;
    int w_words = 0;
    int centre_x2 = 0;
    float unit = 1.0f;
    int rot_in = 128;
    int rot_out = 128;
    uint32_t flags = 0;
    int repacked_tc = 0; // 1 = lossless 0-extra-byte TC-coalesced repack for FQ6(14)/FQ3(8)
};

struct LayerGpu {
    int swa = 1;
    int has_v = 1;
    int kv_cap = 0;
    int qk_share_suh = 0;
    int qv_share_suh = 0;
    int gu_share_suh = 0;
    float layer_scale = 1.0f;
    float* d_attn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    float* d_post_attn = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_post_ffw = nullptr;
    Fitq2MatGpu wq, wk, wv, wo;
    Fitq2MatGpu wg, wu, wd;
    // KV cache: [n_head_kv, n_ctx, head_dim] in FP16 OR Q8_0 (int8 + float/half scales)
    __half* d_k_cache = nullptr;
    __half* d_v_cache = nullptr;
    int8_t* d_k_cache_q8 = nullptr;
    int8_t* d_v_cache_q8 = nullptr;
    float* d_k_scale = nullptr;       // legacy per-head scale (MISFIT_CUDA_KV=q8h|kb32 V)
    float* d_v_scale = nullptr;
    __half* d_k_scale_b32 = nullptr;  // block-32 Q8_0 scale (MISFIT_CUDA_KV=q8|kb32 K)
    __half* d_v_scale_b32 = nullptr;
    // Multi-slot KV table (slot 0 aliases the active pointers above when n_slots >= 1)
    struct SlotKv {
        __half* k_f16 = nullptr;
        __half* v_f16 = nullptr;
        int8_t* k_q8 = nullptr;
        int8_t* v_q8 = nullptr;
        float* k_sf = nullptr;
        float* v_sf = nullptr;
        __half* k_sb = nullptr;
        __half* v_sb = nullptr;
    };
    std::vector<SlotKv> slot_kv;
    __half** d_k_ptrs_f16 = nullptr;
    __half** d_v_ptrs_f16 = nullptr;
    int8_t** d_k_ptrs_q8 = nullptr;
    int8_t** d_v_ptrs_q8 = nullptr;
    float** d_ks_ptrs_f32 = nullptr;
    float** d_vs_ptrs_f32 = nullptr;
    __half** d_ks_ptrs_b32 = nullptr;
    __half** d_vs_ptrs_b32 = nullptr;
};

constexpr int FA_SPLITS = 32;

struct GemmaCuda {
    int n_layer = 0;
    int d_model = 0;
    int n_ff = 0;
    int n_head = 0;
    int n_vocab = 0;
    int n_ctx = 0;
    int window = 1024;
    float eps = 1e-6f;
    float softcap = 30.0f;
    int kv_full = 0, hd_full = 0, n_rot_full = 0;
    float base_full = 1000000.0f;
    int kv_swa = 0, hd_swa = 0, n_rot_swa = 0;
    float base_swa = 10000.0f;
    int max_m = 0;
    int a8_block = 128;
    int max_qd = 0;
    int max_kvd = 0;

    // Resident global weights
    uint8_t* d_embd_q8 = nullptr; // [n_vocab, (d_model/32)*34]
    float* d_rope_freqs = nullptr; // [n_rot_full/2] or null
    float* d_inv_freq_full = nullptr; // precomputed in double: base^(-2i/n_rot) / rope_freqs[i]
    float* d_inv_freq_swa = nullptr;  // precomputed in double: base^(-2i/n_rot)
    float* d_out_norm = nullptr;   // [d_model]
    int has_output = 0;
    Fitq2MatGpu w_head;

    std::vector<LayerGpu> layers;

    // Device control scalars (for CUDA Graph capture)
    uint32_t* d_tok_in = nullptr;
    int32_t* d_pos_in = nullptr;
    uint32_t* d_tok_arr = nullptr;
    int32_t* d_argmax_out = nullptr;
    float* d_argmax_val = nullptr;
    int32_t* d_argmax_batch = nullptr; // [8] for batched speculative verify
    float* d_argmax_val_batch = nullptr; // [8]
    int32_t* d_block_argmax_idx = nullptr;
    float* d_block_argmax_val = nullptr;
    int argmax_blocks = 256;

    // Reusable activation scratch buffers (allocated once for max_m)
    float* d_x = nullptr;       // [max_m, d_model]
    float* d_xn = nullptr;      // [max_m, d_model]
    float* d_q = nullptr;       // [max_m, max_qd]
    float* d_k = nullptr;       // [max_m, max_kvd]
    float* d_v = nullptr;       // [max_m, max_kvd]
    float* d_att = nullptr;     // [max_m, max_qd]
    float* d_out = nullptr;     // [max_m, d_model]
    float* d_gate = nullptr;    // [max_m, n_ff]
    float* d_up = nullptr;      // [max_m, n_ff]
    float* d_dall = nullptr;    // [max_m, d_model]
    float* d_sk1 = nullptr;     // [3, 8, d_model] deterministic Split-K=2/4 partial buffers for m=2..8
    float* d_logits = nullptr;  // [max_logits_rows, n_vocab]
    int max_logits_rows = 8;

    // A8 activation staging (reused for every FITQ2 matmul)
    int8_t* d_a8 = nullptr;     // [max_m, max(d_model, max_qd, n_ff)]
    float* d_sx = nullptr;      // [max_m, max_k / a8_block]
    int32_t* d_sum_a = nullptr; // [max_m, max_k / a8_block]
    float* d_attn_part = nullptr; // [max_m_fa, n_head, FA_SPLITS, max_hd + 2] for Split-KV Flash-Decoding
    int max_hd = 0;
    int max_k = 0;
    int debug_no_fuse = 0;
    int use_q8_kv = 1; // MISFIT_CUDA_KV=kb32|q8|q8h|fp16 (default kb32: K block-32 + V per-head; q8=K+V b32; q8h=per-head; fp16=FP16)
    int q8_b32 = 2;    // 0=per-head (q8h), 1=K+V block-32 (q8), 2=K block-32 + V per-head (kb32)
    int use_fa_i8 = 1; // MISFIT_CUDA_FA_I8=0|1 (default 1: INT8 Tensor Core FlashAttention-2 prefill)
    int use_lt_fuse = 1; // MISFIT_CUDA_LT_FUSE=0|1 (default 1: fuse c32_epi + post_add + next_norm + prep_a8)
    int use_m8_sk2 = 1; // MISFIT_CUDA_M8_SK=0|1 (default 1: deterministic Split-K=2/4 on down/wo for m=2..8)
    int use_repack_tc = 0; // MISFIT_CUDA_REPACK_TC=0|1 (default 0: opt-in; +44 tok/s prefill, slight spec verify regression)
    int use_rabitq = 0;
    rabitq_cu::RabitqHeadGpu rabitq;
    gemma_draft_cu::GemmaDraftGpu draft;

    // Prefill cublasLt INT8 IMMA state (zero link-time dep; runtime dlopen)
    fitq2_prefill_cu::CublasLtCtx lt_ctx;
    int8_t* d_w_s8 = nullptr;     // [max(n_ff*d_model, max_qd*d_model)]
    int32_t* d_c32_a = nullptr;   // [max_m, max_n_lt]
    int32_t* d_c32_b = nullptr;   // [max_m, n_ff]
    float* d_sx_row = nullptr;    // [max_m]
    int32_t* d_sa_row = nullptr;  // [max_m]
    size_t w_s8_bytes = 0;
    int max_n_lt = 0;
    int lt_geglu_smem_set = 0;
    int lt_prep_smem_max = 48 * 1024;

    // Single stream + captured CUDA Graphs for m == 1 decode
    cudaStream_t stream = nullptr;
    cudaGraph_t graph_argmax = nullptr;
    cudaGraphExec_t exec_argmax = nullptr;
    cudaGraph_t graph_logits = nullptr;
    cudaGraphExec_t exec_logits = nullptr;
    int graph_cap_logits_flag = -1;
    // Captured CUDA Graphs for batched m = 2..8 speculative verify!
    cudaGraph_t graph_verify[9] = {};
    cudaGraphExec_t exec_verify[9] = {};
    int use_graphs = 1;
    // Multi-slot state (shared weights, per-slot KV + per-slot captured graphs)
    struct SlotGraphs {
        cudaGraph_t graph_argmax = nullptr;
        cudaGraphExec_t exec_argmax = nullptr;
        cudaGraph_t graph_logits = nullptr;
        cudaGraphExec_t exec_logits = nullptr;
        int graph_cap_logits_flag = -1;
        cudaGraph_t graph_verify[9] = {};
        cudaGraphExec_t exec_verify[9] = {};
        cudaGraph_t draft_graph_step = nullptr;
        cudaGraphExec_t draft_exec_step = nullptr;
        int draft_graph_with_p = -1;
    };
    int n_slots = 1;
    int active_slot = 0;
    std::vector<SlotGraphs> slot_graphs;
    int32_t* d_slot_arr = nullptr;
    int32_t* d_pos_arr = nullptr;
};

// ─── Small Utility Kernels ──────────────────────────────────────────────────

// Embed lookup from Q8_0 rows: d_x[t, c] = dequant(embd[tok[t], c]) * sqrt(d_model)
// grid = (d_model / 32, m, 1), block = (32, 1, 1)
__global__ void gemma_embed_q8_kernel(
    const uint8_t* __restrict__ embd_q8,
    const uint32_t* __restrict__ tok_ptr,
    float* __restrict__ out_x,
    int d_model,
    float scale
) {
    const int mi = blockIdx.y;
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const uint32_t tok = __ldg(&tok_ptr[mi]);
    const int row_bytes = (d_model >> 5) * 34;
    const uint8_t* bp = embd_q8 + size_t(tok) * size_t(row_bytes) + size_t(blk) * 34;
    __half d_h;
    reinterpret_cast<uint16_t*>(&d_h)[0] = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
    const float d = __half2float(d_h) * scale;
    const int8_t q = reinterpret_cast<const int8_t*>(bp)[2 + lane];
    out_x[size_t(mi) * size_t(d_model) + size_t(blk * 32 + lane)] = float(q) * d;
}

// Plain RMSNorm (FP32 float4 vectorized): out[t, :] = x[t, :] * rsqrt(mean(x^2) + eps) * w[:]
// grid = (m, 1, 1), block = (256, 1, 1)
__global__ void gemma_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    float eps
) {
    const int mi = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + size_t(mi) * size_t(dim);
    float* orow = out + size_t(mi) * size_t(dim);

    float ss = 0.0f;
    const int d4 = dim >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 v = __ldg(&xr4[i]);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = warp_sum_f32(ss);
    __shared__ float sh[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sh[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(dim) + eps);
    }
    __syncthreads();
    const float sc = sh[0];
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* o4 = reinterpret_cast<float4*>(orow);
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 v = __ldg(&xr4[i]);
        const float4 wf = __ldg(&w4[i]);
        o4[i] = make_float4(v.x * sc * wf.x, v.y * sc * wf.y, v.z * sc * wf.z, v.w * sc * wf.w);
    }
}

// Fused post_attention_norm + residual add (FP32 float4 vectorized): x += rms_norm(out, w, eps)
// grid = (m, 1, 1), block = (256, 1, 1)
__global__ void gemma_rmsnorm_add_kernel(
    float* __restrict__ x,
    const float* __restrict__ out,
    const float* __restrict__ w,
    int dim,
    float eps
) {
    const int mi = blockIdx.x;
    const int tid = threadIdx.x;
    float* xr = x + size_t(mi) * size_t(dim);
    const float* orow = out + size_t(mi) * size_t(dim);

    float ss = 0.0f;
    const int d4 = dim >> 2;
    const float4* o4 = reinterpret_cast<const float4*>(orow);
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 v = __ldg(&o4[i]);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = warp_sum_f32(ss);
    __shared__ float sh[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sh[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(dim) + eps);
    }
    __syncthreads();
    const float sc = sh[0];
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* x4 = reinterpret_cast<float4*>(xr);
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 xv = x4[i];
        const float4 ov = __ldg(&o4[i]);
        const float4 wf = __ldg(&w4[i]);
        x4[i] = make_float4(xv.x + ov.x * sc * wf.x, xv.y + ov.y * sc * wf.y, xv.z + ov.z * sc * wf.z, xv.w + ov.w * sc * wf.w);
    }
}

// Fused post_ffw_norm + residual add + layer_output_scale (FP32 float4 vectorized):
//   x = (x + rms_norm(dall, w, eps)) * layer_scale
// grid = (m, 1, 1), block = (256, 1, 1)
__global__ void gemma_rmsnorm_add_scale_kernel(
    float* __restrict__ x,
    const float* __restrict__ dall,
    const float* __restrict__ w,
    int dim,
    float eps,
    float layer_scale
) {
    const int mi = blockIdx.x;
    const int tid = threadIdx.x;
    float* xr = x + size_t(mi) * size_t(dim);
    const float* dr = dall + size_t(mi) * size_t(dim);

    float ss = 0.0f;
    const int d4 = dim >> 2;
    const float4* d4p = reinterpret_cast<const float4*>(dr);
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 v = __ldg(&d4p[i]);
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = warp_sum_f32(ss);
    __shared__ float sh[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sh[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(dim) + eps);
    }
    __syncthreads();
    const float sc = sh[0];
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* x4 = reinterpret_cast<float4*>(xr);
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 xv = x4[i];
        const float4 dv = __ldg(&d4p[i]);
        const float4 wf = __ldg(&w4[i]);
        x4[i] = make_float4(
            (xv.x + dv.x * sc * wf.x) * layer_scale,
            (xv.y + dv.y * sc * wf.y) * layer_scale,
            (xv.z + dv.z * sc * wf.z) * layer_scale,
            (xv.w + dv.w * sc * wf.w) * layer_scale
        );
    }
}

// Pure warp-level suh sign-flip + H_128 WHT + int8 A8 quantization (ZERO shared mem, ZERO __syncthreads!).
// 1 warp = 128 elements (32 lanes x 4 floats). Processes 4 blocks per CTA (128 threads).
// grid = ((k/128 + 3) / 4, m, 1), block = (128, 1, 1)
__global__ void fitq2_prep_a8_h128_kernel(
    const float* __restrict__ src,
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ q8_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sa_out,
    int k,
    int rot_in,
    int n_blocks
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + wid;
    if (blk >= n_blocks) return;
    const int mi = blockIdx.y;
    const int c0 = blk * 128 + lane * 4;
    const float4 xf = __ldg(reinterpret_cast<const float4*>(src + size_t(mi) * size_t(k) + size_t(c0)));
    float v[4] = { xf.x, xf.y, xf.z, xf.w };
    if (suh_bits != nullptr) {
        const uint32_t mask = (__ldg(&suh_bits[c0 >> 5]) >> uint32_t(c0 & 31)) & 0xFu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((mask & (1u << i)) != 0u) v[i] = -v[i];
        }
    }
    if (rot_in == 128) {
        wht128_warp_inplace(v, lane);
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = warp_max_f32(amax);
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t q[4];
    int32_t sa = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t qi = __float2int_rn(v[i] * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q[i] = int8_t(qi);
        sa += qi;
    }
    sa = warp_sum_i32(sa);
    const uint32_t packed = uint32_t(uint8_t(q[0]))
                          | (uint32_t(uint8_t(q[1])) << 8)
                          | (uint32_t(uint8_t(q[2])) << 16)
                          | (uint32_t(uint8_t(q[3])) << 24);
    *reinterpret_cast<uint32_t*>(q8_out + size_t(mi) * size_t(k) + size_t(c0)) = packed;
    if (lane == 0) {
        sx_out[size_t(mi) * size_t(n_blocks) + size_t(blk)] = d;
        sa_out[size_t(mi) * size_t(n_blocks) + size_t(blk)] = sa;
    }
}

// Fused gate/up H_128+svh/svh_zero epilogue + GeGLU + suh + H_128 WHT + int8 A8 quantization!
// Eliminates 48 standalone gate+up epilogue launches AND 5.76 MB L2 round-trip per token.
__global__ void gemma_geglu_epi_prep_a8_h128_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const uint32_t* __restrict__ g_svh_bits,
    const uint32_t* __restrict__ g_svh_zero,
    int g_rot_out,
    const uint32_t* __restrict__ u_svh_bits,
    const uint32_t* __restrict__ u_svh_zero,
    int u_rot_out,
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ q8_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sa_out,
    int n_ff,
    int rot_in,
    int n_blocks
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + wid;
    if (blk >= n_blocks) return;
    const int mi = blockIdx.y;
    const int c0 = blk * 128 + lane * 4;
    const size_t off = size_t(mi) * size_t(n_ff) + size_t(c0);
    const float4 gf = __ldg(reinterpret_cast<const float4*>(gate + off));
    const float4 uf = __ldg(reinterpret_cast<const float4*>(up + off));
    float gv[4] = { gf.x, gf.y, gf.z, gf.w };
    float uv[4] = { uf.x, uf.y, uf.z, uf.w };
    if (g_rot_out == 128) wht128_warp_inplace(gv, lane);
    if (u_rot_out == 128) wht128_warp_inplace(uv, lane);
    const uint32_t shift = uint32_t(c0 & 31);
    const uint32_t gz = g_svh_zero ? ((__ldg(&g_svh_zero[c0 >> 5]) >> shift) & 0xFu) : 0u;
    const uint32_t gs = g_svh_bits ? ((__ldg(&g_svh_bits[c0 >> 5]) >> shift) & 0xFu) : 0u;
    const uint32_t uz = u_svh_zero ? ((__ldg(&u_svh_zero[c0 >> 5]) >> shift) & 0xFu) : 0u;
    const uint32_t us = u_svh_bits ? ((__ldg(&u_svh_bits[c0 >> 5]) >> shift) & 0xFu) : 0u;
    float v[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((gz & (1u << i)) != 0u) gv[i] = 0.0f; else if ((gs & (1u << i)) != 0u) gv[i] = -gv[i];
        if ((uz & (1u << i)) != 0u) uv[i] = 0.0f; else if ((us & (1u << i)) != 0u) uv[i] = -uv[i];
        v[i] = gelu_tanh_f32(gv[i]) * uv[i];
    }
    if (suh_bits != nullptr) {
        const uint32_t mask = (__ldg(&suh_bits[c0 >> 5]) >> shift) & 0xFu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) if ((mask & (1u << i)) != 0u) v[i] = -v[i];
    }
    if (rot_in == 128) wht128_warp_inplace(v, lane);
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = warp_max_f32(amax);
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t q[4];
    int32_t sa = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t qi = __float2int_rn(v[i] * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q[i] = int8_t(qi);
        sa += qi;
    }
    sa = warp_sum_i32(sa);
    const uint32_t packed = uint32_t(uint8_t(q[0]))
                          | (uint32_t(uint8_t(q[1])) << 8)
                          | (uint32_t(uint8_t(q[2])) << 16)
                          | (uint32_t(uint8_t(q[3])) << 24);
    *reinterpret_cast<uint32_t*>(q8_out + off) = packed;
    if (lane == 0) {
        sx_out[size_t(mi) * size_t(n_blocks) + size_t(blk)] = d;
        sa_out[size_t(mi) * size_t(n_blocks) + size_t(blk)] = sa;
    }
}

// Fused GeGLU(gate, up) + suh sign-flip + H_128 WHT + int8 A8 quantization (zero intermediate H write!).
// grid = ((n_ff/128 + 3) / 4, m, 1), block = (128, 1, 1)
__global__ void gemma_geglu_prep_a8_h128_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ q8_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sa_out,
    int n_ff,
    int rot_in,
    int n_blocks
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = blockIdx.x * 4 + wid;
    if (blk >= n_blocks) return;
    const int mi = blockIdx.y;
    const int c0 = blk * 128 + lane * 4;
    const size_t off = size_t(mi) * size_t(n_ff) + size_t(c0);
    const float4 gf = __ldg(reinterpret_cast<const float4*>(gate + off));
    const float4 uf = __ldg(reinterpret_cast<const float4*>(up + off));
    float v[4] = {
        gelu_tanh_f32(gf.x) * uf.x,
        gelu_tanh_f32(gf.y) * uf.y,
        gelu_tanh_f32(gf.z) * uf.z,
        gelu_tanh_f32(gf.w) * uf.w
    };
    if (suh_bits != nullptr) {
        const uint32_t mask = (__ldg(&suh_bits[c0 >> 5]) >> uint32_t(c0 & 31)) & 0xFu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((mask & (1u << i)) != 0u) v[i] = -v[i];
        }
    }
    if (rot_in == 128) {
        wht128_warp_inplace(v, lane);
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = warp_max_f32(amax);
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t q[4];
    int32_t sa = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t qi = __float2int_rn(v[i] * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q[i] = int8_t(qi);
        sa += qi;
    }
    sa = warp_sum_i32(sa);
    const uint32_t packed = uint32_t(uint8_t(q[0]))
                          | (uint32_t(uint8_t(q[1])) << 8)
                          | (uint32_t(uint8_t(q[2])) << 16)
                          | (uint32_t(uint8_t(q[3])) << 24);
    *reinterpret_cast<uint32_t*>(q8_out + off) = packed;
    if (lane == 0) {
        sx_out[size_t(mi) * size_t(n_blocks) + size_t(blk)] = d;
        sa_out[size_t(mi) * size_t(n_blocks) + size_t(blk)] = sa;
    }
}

// Pure warp-level H_128 + svh/svh_zero output epilogue (ZERO shared mem, ZERO __syncthreads!).
// grid = ((rows_n/128 + 3) / 4, m, 1), block = (128, 1, 1)
__global__ void fitq2_epilogue_warp_h128_kernel(
    float* __restrict__ dst,
    const uint32_t* __restrict__ svh_bits,
    const uint32_t* __restrict__ svh_zero,
    int rows_n,
    int rot_out
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_grp = rows_n >> 7;
    const int grp = blockIdx.x * 4 + wid;
    if (grp >= n_grp) return;
    const int mi = blockIdx.y;
    const int c0 = grp * 128 + lane * 4;
    float* ptr = dst + size_t(mi) * size_t(rows_n) + size_t(c0);
    const float4 yf = *reinterpret_cast<const float4*>(ptr);
    float v[4] = { yf.x, yf.y, yf.z, yf.w };
    if (rot_out == 128) {
        wht128_warp_inplace(v, lane);
    }
    const uint32_t shift = uint32_t(c0 & 31);
    const uint32_t zmask = (svh_zero != nullptr) ? ((__ldg(&svh_zero[c0 >> 5]) >> shift) & 0xFu) : 0u;
    const uint32_t smask = (svh_bits != nullptr) ? ((__ldg(&svh_bits[c0 >> 5]) >> shift) & 0xFu) : 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((zmask & (1u << i)) != 0u) v[i] = 0.0f;
        else if ((smask & (1u << i)) != 0u) v[i] = -v[i];
    }
    *reinterpret_cast<float4*>(ptr) = make_float4(v[0], v[1], v[2], v[3]);
}

// ─── Codebook-Specialized FITQ2 GEMV (m == 1, zero-barrier 4x8 warp-shuffle) ─

template <int CODE_IDX, int W_WORDS, int U = 2>
__global__ void gemma_fitq2_gemv_t_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint4* __restrict__ a8_u4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int cols_k,
    int centre_x2,
    float half_unit
) {
    const int nt = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int f = (warp_id << 2) | (lane & 3);
    const int kp = lane >> 2;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7; // a8_block == 128
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);

    float facc = 0.0f;
    int kb = 0;
    for (; kb + U - 1 < n_blocks; kb += U) {
        uint32_t q[U][4];
        int32_t r[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kt = ((kb + u) << 3) + kp;
            decode_row_u32_t<CODE_IDX>(tiles + (tile_row_base + size_t(kt)) * size_t(W_WORDS), f, q[u]);
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const int kt = ((kb + u) << 3) + kp;
            r[u] = dot16_dp4a(q[u], __ldg(&a8_u4[kt]), 0);
        }
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            r[u] += __shfl_down_sync(0xFFFFFFFFu, r[u], 16);
            r[u] += __shfl_down_sync(0xFFFFFFFFu, r[u], 8);
            r[u] += __shfl_down_sync(0xFFFFFFFFu, r[u], 4);
        }
        if (kp == 0) {
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                facc = fmaf(float(2 * r[u] - centre_x2 * __ldg(&sum_a[kb + u])), __ldg(&sx[kb + u]), facc);
            }
        }
    }
    for (; kb < n_blocks; ++kb) {
        const int kt = (kb << 3) + kp;
        uint32_t q[4];
        decode_row_u32_t<CODE_IDX>(tiles + (tile_row_base + size_t(kt)) * size_t(W_WORDS), f, q);
        int32_t raw = dot16_dp4a(q, __ldg(&a8_u4[kt]), 0);
        raw += __shfl_down_sync(0xFFFFFFFFu, raw, 16);
        raw += __shfl_down_sync(0xFFFFFFFFu, raw, 8);
        raw += __shfl_down_sync(0xFFFFFFFFu, raw, 4);
        if (kp == 0) {
            facc = fmaf(float(2 * raw - centre_x2 * __ldg(&sum_a[kb])), __ldg(&sx[kb]), facc);
        }
    }
    if (kp == 0) {
        const int r = nt * 16 + f;
        dst[r] = facc * (half_unit * __ldg(&srow[r]));
    }
}

// ─── Native sm_120 INT8 Tensor Core FITQ2 GEMM (m >= 16 prefill) ────────────
// Uses PTX `mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32` (0-bit exact i32 MAC parity vs dp4a).
// Tile: BN=64 (4 nt tiles) x BM=64 tokens (8 n8 tiles) x BK=128 (8 kt tiles = 4 mma steps), 256 threads (8 warps).
__device__ __forceinline__ void mma_m16n8k32_u8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ int mma_swz(int row, int col) { return col ^ ((row & 7) << 2); }
__device__ __forceinline__ int mma_swz_u4(int row, int u4_col) { return u4_col ^ (row & 7); }

template <int CODE_IDX, int W_WORDS>
__global__ void gemma_fitq2_mma_t_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint4* __restrict__ a8_u4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int m,
    int rows_n,
    int cols_k,
    int centre_x2,
    float half_unit
) {
    // XOR-swizzled 64x64x128 tile (0 bank conflicts -> 63.8 TOP/s on sm_120, +78% vs unswizzled!).
    const int nt0 = blockIdx.x * 4;
    const int m0  = blockIdx.y * 64;
    const int nt_total = rows_n >> 4;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int w_nt = wid >> 1;      // 0..3
    const int w_mt = wid & 1;       // 0..1
    const int gid = lane >> 2;      // 0..7
    const int lt  = lane & 3;       // 0..3

    __shared__ uint32_t sm_w[64][32];
    __shared__ uint32_t sm_a[64][32];
    __shared__ float    sm_sx[64];
    __shared__ int32_t  sm_sa[64];

    float facc[4][4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) facc[s][i] = 0.0f;
    }

    const int d_nt = tid >> 6;
    const int d_kt = (tid >> 3) & 7;
    const int d_f  = tid & 7;

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int kt_base = kb << 3;
        if (nt0 + d_nt < nt_total) {
            const uint32_t* tw = tiles + (size_t(nt0 + d_nt) * size_t(kt_total) + size_t(kt_base + d_kt)) * size_t(W_WORDS);
            uint32_t q0[4], q1[4];
            decode_row_u32_t<CODE_IDX>(tw, d_f, q0);
            decode_row_u32_t<CODE_IDX>(tw, d_f + 8, q1);
            const int r0 = d_nt * 16 + d_f;
            const int r1 = r0 + 8;
            *reinterpret_cast<uint4*>(&sm_w[r0][mma_swz_u4(r0, d_kt) * 4]) = make_uint4(q0[0], q0[1], q0[2], q0[3]);
            *reinterpret_cast<uint4*>(&sm_w[r1][mma_swz_u4(r1, d_kt) * 4]) = make_uint4(q1[0], q1[1], q1[2], q1[3]);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int tok = idx >> 3;
            const int kt_s = idx & 7;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (m0 + tok < m) v = __ldg(&a8_u4[size_t(m0 + tok) * size_t(kt_total) + size_t(kt_base + kt_s)]);
            *reinterpret_cast<uint4*>(&sm_a[tok][mma_swz_u4(tok, kt_s) * 4]) = v;
        }
        if (tid < 64) {
            if (m0 + tid < m) {
                sm_sx[tid] = __ldg(&sx[size_t(m0 + tid) * size_t(n_blocks) + size_t(kb)]);
                sm_sa[tid] = __ldg(&sum_a[size_t(m0 + tid) * size_t(n_blocks) + size_t(kb)]);
            } else {
                sm_sx[tid] = 0.0f;
                sm_sa[tid] = 0;
            }
        }
        __syncthreads();

        int32_t d[4][4] = { {0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0} };
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c0 = ks * 8 + lt;
            const int c1 = c0 + 4;
            const int r0 = w_nt * 16 + gid;
            const int r1 = r0 + 8;
            const uint32_t a0 = sm_w[r0][mma_swz(r0, c0)];
            const uint32_t a1 = sm_w[r1][mma_swz(r1, c0)];
            const uint32_t a2 = sm_w[r0][mma_swz(r0, c1)];
            const uint32_t a3 = sm_w[r1][mma_swz(r1, c1)];
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int tok = w_mt * 32 + ns * 8 + gid;
                mma_m16n8k32_u8_s8(d[ns][0], d[ns][1], d[ns][2], d[ns][3], a0, a1, a2, a3,
                                   sm_a[tok][mma_swz(tok, c0)], sm_a[tok][mma_swz(tok, c1)]);
            }
        }

        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            const int t0 = w_mt * 32 + ns * 8 + 2 * lt;
            const int t1 = t0 + 1;
            const float sx0 = sm_sx[t0], sx1 = sm_sx[t1];
            const int32_t csa0 = centre_x2 * sm_sa[t0];
            const int32_t csa1 = centre_x2 * sm_sa[t1];
            facc[ns][0] = fmaf(float(2 * d[ns][0] - csa0), sx0, facc[ns][0]);
            facc[ns][1] = fmaf(float(2 * d[ns][1] - csa1), sx1, facc[ns][1]);
            facc[ns][2] = fmaf(float(2 * d[ns][2] - csa0), sx0, facc[ns][2]);
            facc[ns][3] = fmaf(float(2 * d[ns][3] - csa1), sx1, facc[ns][3]);
        }
        __syncthreads();
    }

    const int nt = nt0 + w_nt;
    if (nt >= nt_total) return;
    const int r0 = nt * 16 + gid;
    const int r1 = r0 + 8;
    const float sc0 = half_unit * __ldg(&srow[r0]);
    const float sc1 = half_unit * __ldg(&srow[r1]);
    #pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
        const int t0 = m0 + w_mt * 32 + ns * 8 + 2 * lt;
        const int t1 = t0 + 1;
        if (t0 < m) { dst[size_t(t0) * size_t(rows_n) + size_t(r0)] = facc[ns][0] * sc0; dst[size_t(t0) * size_t(rows_n) + size_t(r1)] = facc[ns][2] * sc1; }
        if (t1 < m) { dst[size_t(t1) * size_t(rows_n) + size_t(r0)] = facc[ns][1] * sc0; dst[size_t(t1) * size_t(rows_n) + size_t(r1)] = facc[ns][3] * sc1; }
    }
}

__global__ void gemma_fitq2_gemv_gen_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint4* __restrict__ a8_u4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int code_idx,
    int cols_k,
    int w_words,
    int centre_x2,
    float half_unit
) {
    const int nt = blockIdx.x;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int f = (warp_id << 2) | (lane & 3);
    const int kp = lane >> 2;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);

    float facc = 0.0f;
    for (int kb = 0; kb < n_blocks; ++kb) {
        const int kt = (kb << 3) + kp;
        const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
        uint32_t q[4];
        decode_row_u32(code_idx, tw, f, q);
        int32_t raw = dot16_dp4a(q, __ldg(&a8_u4[kt]), 0);
        raw += __shfl_down_sync(0xFFFFFFFFu, raw, 16);
        raw += __shfl_down_sync(0xFFFFFFFFu, raw, 8);
        raw += __shfl_down_sync(0xFFFFFFFFu, raw, 4);
        if (kp == 0) {
            const int32_t sa = __ldg(&sum_a[kb]);
            const float sxb = __ldg(&sx[kb]);
            facc = fmaf(float(2 * raw - centre_x2 * sa), sxb, facc);
        }
    }
    if (kp == 0) {
        const int r = nt * 16 + f;
        dst[r] = facc * (half_unit * __ldg(&srow[r]));
    }
}

// Batched FITQ2 GEMM (m > 1, zero-barrier 4x8 warp-shuffle, BM rows reuse each weight decode).
template <int CODE_IDX, int W_WORDS, int BM>
__global__ void gemma_fitq2_gemm_t_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint4* __restrict__ a8_u4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int m,
    int rows_n,
    int cols_k,
    int centre_x2,
    float half_unit
) {
    const int nt = blockIdx.x;
    const int m0 = blockIdx.y * BM;
    const int mc = min(BM, m - m0);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int f = (warp_id << 2) | (lane & 3);
    const int kp = lane >> 2;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);

    float facc[BM];
    #pragma unroll
    for (int bi = 0; bi < BM; ++bi) facc[bi] = 0.0f;

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int kt = (kb << 3) + kp;
        const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(W_WORDS);
        uint32_t q[4];
        decode_row_u32_t<CODE_IDX>(tw, f, q);
        #pragma unroll
        for (int bi = 0; bi < BM; ++bi) {
            int32_t raw = 0;
            if (bi < mc) {
                raw = dot16_dp4a(q, __ldg(&a8_u4[size_t(m0 + bi) * size_t(kt_total) + size_t(kt)]), 0);
            }
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 16);
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 8);
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 4);
            if (kp == 0 && bi < mc) {
                const int blk_idx = (m0 + bi) * n_blocks + kb;
                const int32_t sa = __ldg(&sum_a[blk_idx]);
                const float sxb = __ldg(&sx[blk_idx]);
                facc[bi] = fmaf(float(2 * raw - centre_x2 * sa), sxb, facc[bi]);
            }
        }
    }
    if (kp == 0) {
        const int r = nt * 16 + f;
        const float sc = half_unit * __ldg(&srow[r]);
        #pragma unroll
        for (int bi = 0; bi < BM; ++bi) {
            if (bi < mc) {
                dst[size_t(m0 + bi) * size_t(rows_n) + size_t(r)] = facc[bi] * sc;
            }
        }
    }
}

__global__ void gemma_fitq2_gemm_gen_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint4* __restrict__ a8_u4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int code_idx,
    int m,
    int rows_n,
    int cols_k,
    int w_words,
    int centre_x2,
    float half_unit
) {
    const int nt = blockIdx.x;
    const int m0 = blockIdx.y * 8;
    const int mc = min(8, m - m0);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int f = (warp_id << 2) | (lane & 3);
    const int kp = lane >> 2;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);

    float facc[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) facc[bi] = 0.0f;

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int kt = (kb << 3) + kp;
        const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
        uint32_t q[4];
        decode_row_u32(code_idx, tw, f, q);
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            int32_t raw = 0;
            if (bi < mc) {
                raw = dot16_dp4a(q, __ldg(&a8_u4[size_t(m0 + bi) * size_t(kt_total) + size_t(kt)]), 0);
            }
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 16);
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 8);
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 4);
            if (kp == 0 && bi < mc) {
                const int blk_idx = (m0 + bi) * n_blocks + kb;
                const int32_t sa = __ldg(&sum_a[blk_idx]);
                const float sxb = __ldg(&sx[blk_idx]);
                facc[bi] = fmaf(float(2 * raw - centre_x2 * sa), sxb, facc[bi]);
            }
        }
    }
    if (kp == 0) {
        const int r = nt * 16 + f;
        const float sc = half_unit * __ldg(&srow[r]);
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < mc) {
                dst[size_t(m0 + bi) * size_t(rows_n) + size_t(r)] = facc[bi] * sc;
            }
        }
    }
}

// Zero-smem warp-level mma.sync.m16n8k32.u8.s8 for m = 2..8 (speculative verify & c=2..8 batch decode!).
// Reads weights ONCE at ~400-447 GB/s (3.8-4.2x faster than dp4a BM=8, ZERO shared memory, ZERO barriers!).
template <int CODE_IDX, int W_WORDS>
__device__ __forceinline__ void warp_dec_a_k32_t(const uint32_t* t0, const uint32_t* t1, int lane, uint32_t a[4]) {
    const int t = lane & 3, g = lane >> 2;
    const int row = g + ((t & 1) << 3);
    uint32_t r4[4];
    decode_row_u32_t<CODE_IDX>((t & 2) ? t1 : t0, row, r4);
    uint32_t x0 = (t & 1) ? r4[0] : r4[1];
    uint32_t x1 = (t & 1) ? r4[2] : r4[3];
    x0 = __shfl_xor_sync(0xFFFFFFFFu, x0, 1);
    x1 = __shfl_xor_sync(0xFFFFFFFFu, x1, 1);
    const uint32_t s0 = (t & 1) ? x0 : r4[0], s1 = (t & 1) ? r4[1] : x0;
    const uint32_t s2 = (t & 1) ? x1 : r4[2], s3 = (t & 1) ? r4[3] : x1;
    uint32_t y0 = (t & 2) ? s0 : s2, y1 = (t & 2) ? s1 : s3;
    y0 = __shfl_xor_sync(0xFFFFFFFFu, y0, 2);
    y1 = __shfl_xor_sync(0xFFFFFFFFu, y1, 2);
    a[0] = (t & 2) ? y0 : s0; a[1] = (t & 2) ? y1 : s1;
    a[2] = (t & 2) ? s2 : y0; a[3] = (t & 2) ? s3 : y1;
}

template <int CODE_IDX, int W_WORDS, int WPB>
__global__ void gemma_fitq2_mma_m8_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint32_t* __restrict__ a8_u32,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int m,
    int rows_n,
    int cols_k,
    int centre_x2,
    float half_unit
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x * WPB + wid;
    if (nt >= (rows_n >> 4)) return;
    const int g = lane >> 2, t = lane & 3;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7;
    const size_t trb = size_t(nt) * size_t(kt_total);
    const bool tok_ok = g < m;
    const uint32_t* a_row = a8_u32 + size_t(tok_ok ? g : 0) * size_t(cols_k >> 2);

    float facc[4] = { 0.f, 0.f, 0.f, 0.f };
    for (int kb = 0; kb < n_blocks; ++kb) {
        int32_t d[4] = { 0, 0, 0, 0 };
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kt0 = kb * 8 + step * 2;
            uint32_t a[4];
            warp_dec_a_k32_t<CODE_IDX, W_WORDS>(
                tiles + (trb + size_t(kt0)) * size_t(W_WORDS),
                tiles + (trb + size_t(kt0 + 1)) * size_t(W_WORDS),
                lane, a);
            const uint32_t b0 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + t]) : 0u;
            const uint32_t b1 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + 4 + t]) : 0u;
            mma_m16n8k32_u8_s8(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
        }
        const int t0 = 2 * t, t1 = t0 + 1;
        if (t0 < m) {
            const float s0 = __ldg(&sx[t0 * n_blocks + kb]);
            const int32_t c0 = centre_x2 * __ldg(&sum_a[t0 * n_blocks + kb]);
            facc[0] = fmaf(float(2 * d[0] - c0), s0, facc[0]);
            facc[2] = fmaf(float(2 * d[2] - c0), s0, facc[2]);
        }
        if (t1 < m) {
            const float s1 = __ldg(&sx[t1 * n_blocks + kb]);
            const int32_t c1 = centre_x2 * __ldg(&sum_a[t1 * n_blocks + kb]);
            facc[1] = fmaf(float(2 * d[1] - c1), s1, facc[1]);
            facc[3] = fmaf(float(2 * d[3] - c1), s1, facc[3]);
        }
    }
    const int r0 = nt * 16 + g, r1 = r0 + 8;
    const float sc0 = half_unit * __ldg(&srow[r0]);
    const float sc1 = half_unit * __ldg(&srow[r1]);
    const int t0 = 2 * t, t1 = t0 + 1;
    if (t0 < m) { dst[size_t(t0) * size_t(rows_n) + size_t(r0)] = facc[0] * sc0; dst[size_t(t0) * size_t(rows_n) + size_t(r1)] = facc[2] * sc1; }
    if (t1 < m) { dst[size_t(t1) * size_t(rows_n) + size_t(r0)] = facc[1] * sc0; dst[size_t(t1) * size_t(rows_n) + size_t(r1)] = facc[3] * sc1; }
}

// Deterministic Split-K=2 zero-smem warp-level MMA for m = 2..8 on narrow-N projections (down/wo: N=3840).
// Split 0 writes to dst, Split 1 writes to dst_sk1; fused post_add_next_norm_prep sums them in registers
// (zero cudaMemsetAsync, zero atomicAdd, 100% deterministic, CUDA Graph safe! +30.4% on down 3840x15360).
template <int CODE_IDX, int W_WORDS>
__global__ void gemma_fitq2_mma_m8_sk2_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint32_t* __restrict__ a8_u32,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    float* __restrict__ dst_sk1,
    int m,
    int rows_n,
    int cols_k,
    int centre_x2,
    float half_unit
) {
    const int lane = threadIdx.x;
    const int nt = blockIdx.x;
    if (nt >= (rows_n >> 4)) return;
    const int g = lane >> 2, t = lane & 3;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7;
    const size_t trb = size_t(nt) * size_t(kt_total);
    const bool tok_ok = g < m;
    const uint32_t* a_row = a8_u32 + size_t(tok_ok ? g : 0) * size_t(cols_k >> 2);
    const int sk = blockIdx.y;
    const int kb_mid = n_blocks >> 1;
    const int kb0 = (sk == 0) ? 0 : kb_mid;
    const int kb1 = (sk == 0) ? kb_mid : n_blocks;

    float facc[4] = { 0.f, 0.f, 0.f, 0.f };
    for (int kb = kb0; kb < kb1; ++kb) {
        int32_t d[4] = { 0, 0, 0, 0 };
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int kt0 = kb * 8 + step * 2;
            uint32_t a[4];
            warp_dec_a_k32_t<CODE_IDX, W_WORDS>(
                tiles + (trb + size_t(kt0)) * size_t(W_WORDS),
                tiles + (trb + size_t(kt0 + 1)) * size_t(W_WORDS),
                lane, a);
            const uint32_t b0 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + t]) : 0u;
            const uint32_t b1 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + 4 + t]) : 0u;
            mma_m16n8k32_u8_s8(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
        }
        const int t0 = 2 * t, t1 = t0 + 1;
        if (t0 < m) {
            const float s0 = __ldg(&sx[t0 * n_blocks + kb]);
            const int32_t c0 = centre_x2 * __ldg(&sum_a[t0 * n_blocks + kb]);
            facc[0] = fmaf(float(2 * d[0] - c0), s0, facc[0]);
            facc[2] = fmaf(float(2 * d[2] - c0), s0, facc[2]);
        }
        if (t1 < m) {
            const float s1 = __ldg(&sx[t1 * n_blocks + kb]);
            const int32_t c1 = centre_x2 * __ldg(&sum_a[t1 * n_blocks + kb]);
            facc[1] = fmaf(float(2 * d[1] - c1), s1, facc[1]);
            facc[3] = fmaf(float(2 * d[3] - c1), s1, facc[3]);
        }
    }
    const int r0 = nt * 16 + g, r1 = r0 + 8;
    const float sc0 = half_unit * __ldg(&srow[r0]);
    const float sc1 = half_unit * __ldg(&srow[r1]);
    float* out_ptr = (sk == 0) ? dst : dst_sk1;
    const int t0 = 2 * t, t1 = t0 + 1;
    if (t0 < m) { out_ptr[size_t(t0) * size_t(rows_n) + size_t(r0)] = facc[0] * sc0; out_ptr[size_t(t0) * size_t(rows_n) + size_t(r1)] = facc[2] * sc1; }
    if (t1 < m) { out_ptr[size_t(t1) * size_t(rows_n) + size_t(r0)] = facc[1] * sc0; out_ptr[size_t(t1) * size_t(rows_n) + size_t(r1)] = facc[3] * sc1; }
}

// Lossless Tensor-Core-native coalesced FQ6/FQ3 Split-K=2/4 kernel (m = 2..8).
// Split 0 -> dst; Split s>0 -> dst_sk + (s-1) * 8 * rows_n (fused into post_add_next_norm_prep_reg!).
// Achieves 358.1 GB/s (83.8%) on FQ6 down (SK=4) and 344.7 GB/s (80.7%) on FQ3 down (SK=2)!
__device__ __forceinline__ void shfl_r4_to_mma_a(const uint32_t r4[4], int t, uint32_t a[4]) {
    uint32_t x0 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? r4[0] : r4[1], 1);
    uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? r4[2] : r4[3], 1);
    const uint32_t s0 = (t & 1) ? x0 : r4[0], s1 = (t & 1) ? r4[1] : x0;
    const uint32_t s2 = (t & 1) ? x1 : r4[2], s3 = (t & 1) ? r4[3] : x1;
    uint32_t y0 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? s0 : s2, 2);
    uint32_t y1 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? s1 : s3, 2);
    a[0] = (t & 2) ? y0 : s0; a[1] = (t & 2) ? y1 : s1;
    a[2] = (t & 2) ? s2 : y0; a[3] = (t & 2) ? s3 : y1;
}

template <bool FQ6, int SK>
__global__ void gemma_fitq2_mma_m8_tc_sk_kernel(
    const uint32_t* __restrict__ tiles_tc,
    const float* __restrict__ srow,
    const uint32_t* __restrict__ a8_u32,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    float* __restrict__ dst_sk,
    int m,
    int rows_n,
    int cols_k,
    int centre_x2,
    float half_unit
) {
    constexpr int PAIR_W = FQ6 ? 96 : 48;
    const int lane = threadIdx.x;
    const int nt = blockIdx.x;
    if (nt >= (rows_n >> 4)) return;
    const int g = lane >> 2, t = lane & 3;
    const int kp_total = cols_k >> 5;
    const int n_blocks = cols_k >> 7;
    const size_t trb_p = size_t(nt) * size_t(kp_total);
    const bool tok_ok = g < m;
    const uint32_t* a_row = a8_u32 + size_t(tok_ok ? g : 0) * size_t(cols_k >> 2);
    const int sk = blockIdx.y;
    const int kb0 = (n_blocks * sk) / SK;
    const int kb1 = (n_blocks * (sk + 1)) / SK;
    const int t0 = 2 * t, t1 = t0 + 1;

    float facc[4] = { 0.f, 0.f, 0.f, 0.f };
    for (int kb = kb0; kb < kb1; ++kb) {
        int32_t d[4] = { 0, 0, 0, 0 };
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            uint32_t r4[4], a[4];
            fitq2_prefill_cu::decode_row_repacked_tc<FQ6>(
                tiles_tc + (trb_p + size_t(kb * 4 + step)) * size_t(PAIR_W), lane, r4);
            shfl_r4_to_mma_a(r4, t, a);
            const uint32_t b0 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + t]) : 0u;
            const uint32_t b1 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + 4 + t]) : 0u;
            mma_m16n8k32_u8_s8(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
        }
        if (t0 < m) {
            const float s0 = __ldg(&sx[t0 * n_blocks + kb]);
            const int32_t c0 = centre_x2 * __ldg(&sum_a[t0 * n_blocks + kb]);
            facc[0] = fmaf(float(2 * d[0] - c0), s0, facc[0]);
            facc[2] = fmaf(float(2 * d[2] - c0), s0, facc[2]);
        }
        if (t1 < m) {
            const float s1 = __ldg(&sx[t1 * n_blocks + kb]);
            const int32_t c1 = centre_x2 * __ldg(&sum_a[t1 * n_blocks + kb]);
            facc[1] = fmaf(float(2 * d[1] - c1), s1, facc[1]);
            facc[3] = fmaf(float(2 * d[3] - c1), s1, facc[3]);
        }
    }
    const int r0 = nt * 16 + g, r1 = r0 + 8;
    const float sc0 = half_unit * __ldg(&srow[r0]);
    const float sc1 = half_unit * __ldg(&srow[r1]);
    float* op = (sk == 0) ? dst : (dst_sk + size_t(sk - 1) * size_t(8 * rows_n));
    if (t0 < m) { op[size_t(t0) * size_t(rows_n) + size_t(r0)] = facc[0] * sc0; op[size_t(t0) * size_t(rows_n) + size_t(r1)] = facc[2] * sc1; }
    if (t1 < m) { op[size_t(t1) * size_t(rows_n) + size_t(r0)] = facc[1] * sc0; op[size_t(t1) * size_t(rows_n) + size_t(r1)] = facc[3] * sc1; }
}

// m=1 GEMV reading losslessly TC-repacked FQ6/FQ3 weights (0 extra VRAM, coalesced loads!).
template <bool FQ6>
__global__ void gemma_fitq2_gemv_tc_kernel(
    const uint32_t* __restrict__ tiles_tc,
    const float* __restrict__ srow,
    const uint4* __restrict__ a8_u4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int rows_n,
    int cols_k,
    int centre_x2,
    float half_unit
) {
    constexpr int PAIR_W = FQ6 ? 96 : 48;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.x;
    if (nt >= (rows_n >> 4)) return;
    const int t = lane & 3, g = lane >> 2;
    const int row = g + ((t & 1) << 3);
    const int sub = t >> 1;
    const int kp_total = cols_k >> 5;
    const int n_blocks = cols_k >> 7;
    const size_t trb_p = size_t(nt) * size_t(kp_total);
    float facc = 0.0f;
    for (int kb = 0; kb < n_blocks; ++kb) {
        int32_t raw = 0;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            uint32_t q[4];
            fitq2_prefill_cu::decode_row_repacked_tc<FQ6>(
                tiles_tc + (trb_p + size_t(kb * 4 + step)) * size_t(PAIR_W), lane, q);
            const uint4 av = __ldg(&a8_u4[kb * 8 + step * 2 + sub]);
            raw = dot16_dp4a(q, av, raw);
        }
        raw += __shfl_xor_sync(0xFFFFFFFFu, raw, 2);
        const int32_t sa = __ldg(&sum_a[kb]);
        const float sxb = __ldg(&sx[kb]);
        facc = fmaf(float(2 * raw - centre_x2 * sa), sxb, facc);
    }
    if (sub == 0) {
        const int r = nt * 16 + row;
        dst[r] = facc * (half_unit * __ldg(&srow[r]));
    }
}

void launch_fitq2_mat(const GemmaCuda& g, const Fitq2MatGpu& mat, const float* d_in, float* d_out, int m, bool is_geglu, const float* d_up_opt) {
    const int n_blocks = mat.cols_k >> 7;
    dim3 pgrid((n_blocks + 3) >> 2, m, 1);
    dim3 pblock(128, 1, 1);
    if (is_geglu) {
        gemma_geglu_prep_a8_h128_kernel<<<pgrid, pblock, 0, g.stream>>>(
            d_in, d_up_opt, mat.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a, mat.cols_k, mat.rot_in, n_blocks);
    } else {
        fitq2_prep_a8_h128_kernel<<<pgrid, pblock, 0, g.stream>>>(
            d_in, mat.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a, mat.cols_k, mat.rot_in, n_blocks);
    }
    const int nt_count = mat.rows_n >> 4;
    const float hu = 0.5f * mat.unit;
    if (mat.repacked_tc && (mat.code_idx == 8 || mat.code_idx == 14)) {
        if (m == 1) {
            const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
            dim3 ggrid(nt_count, 1, 1);
            if (mat.code_idx == 14) gemma_fitq2_gemv_tc_kernel<true><<<ggrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
            else gemma_fitq2_gemv_tc_kernel<false><<<ggrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
        } else {
            for (int m0 = 0; m0 < m; m0 += 8) {
                const int mc = min(8, m - m0);
                const auto* a8u = reinterpret_cast<const uint32_t*>(g.d_a8 + size_t(m0) * size_t(mat.cols_k));
                const float* sxp = g.d_sx + size_t(m0) * size_t(n_blocks);
                const int32_t* sap = g.d_sum_a + size_t(m0) * size_t(n_blocks);
                float* op = d_out + size_t(m0) * size_t(mat.rows_n);
                if (mat.code_idx == 14) gemma_fitq2_mma_m8_tc_sk_kernel<true, 1><<<dim3(nt_count, 1, 1), 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, sxp, sap, op, nullptr, mc, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
                else gemma_fitq2_mma_m8_tc_sk_kernel<false, 1><<<dim3(nt_count, 1, 1), 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, sxp, sap, op, nullptr, mc, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
            }
        }
        if (mat.rot_out == 128 || mat.d_svh_bits != nullptr || mat.d_svh_zero != nullptr) {
            dim3 egrid(((mat.rows_n >> 7) + 3) >> 2, m, 1);
            fitq2_epilogue_warp_h128_kernel<<<egrid, 128, 0, g.stream>>>(d_out, mat.d_svh_bits, mat.d_svh_zero, mat.rows_n, mat.rot_out);
        }
        return;
    }
    if (m == 1) {
        dim3 mgrid(nt_count, 1, 1);
        dim3 mblock(128, 1, 1);
        const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
        switch (mat.code_idx) {
            case 6:  gemma_fitq2_gemv_t_kernel<6, 16, 4><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            case 7:  gemma_fitq2_gemv_t_kernel<7, 20, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            case 8:  gemma_fitq2_gemv_t_kernel<8, 24, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            case 9:  gemma_fitq2_gemv_t_kernel<9, 28, 3><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            case 10: gemma_fitq2_gemv_t_kernel<10, 32, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            case 11: gemma_fitq2_gemv_t_kernel<11, 36, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            case 12: gemma_fitq2_gemv_t_kernel<12, 40, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            case 13: gemma_fitq2_gemv_t_kernel<13, 44, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            case 14: gemma_fitq2_gemv_t_kernel<14, 48, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            case 15: gemma_fitq2_gemv_t_kernel<15, 64, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
            default: gemma_fitq2_gemv_gen_kernel<<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.code_idx, mat.cols_k, mat.w_words, mat.centre_x2, hu); break;
        }
    } else if (m >= 16) {
        // Native sm_120 INT8 Tensor Core GEMM (mma.sync.m16n8k32.u8.s8.s32): 17-18x faster than dp4a!
        dim3 mgrid((nt_count + 3) >> 2, (m + 63) >> 6, 1);
        dim3 mblock(256, 1, 1);
        const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
        switch (mat.code_idx) {
            case 6:  gemma_fitq2_mma_t_kernel<6, 16><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 7:  gemma_fitq2_mma_t_kernel<7, 20><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 8:  gemma_fitq2_mma_t_kernel<8, 24><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 9:  gemma_fitq2_mma_t_kernel<9, 28><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 10: gemma_fitq2_mma_t_kernel<10, 32><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 11: gemma_fitq2_mma_t_kernel<11, 36><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 12: gemma_fitq2_mma_t_kernel<12, 40><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 13: gemma_fitq2_mma_t_kernel<13, 44><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 14: gemma_fitq2_mma_t_kernel<14, 48><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 15: gemma_fitq2_mma_t_kernel<15, 64><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            default: {
                dim3 dgrid(nt_count, (m + 7) >> 3, 1);
                gemma_fitq2_gemm_gen_kernel<<<dgrid, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.code_idx, m, mat.rows_n, mat.cols_k, mat.w_words, mat.centre_x2, hu);
                break;
            }
        }
    } else if (m >= 2 && m <= 8) {
        // Zero-smem warp-level Tensor Core GEMM (~400-447 GB/s, 3.8-4.2x faster than dp4a BM=8!)
        dim3 mgrid((nt_count + 1) >> 1, 1, 1);
        dim3 mblock(64, 1, 1);
        const auto* a8u = reinterpret_cast<const uint32_t*>(g.d_a8);
        switch (mat.code_idx) {
            case 6:  gemma_fitq2_mma_m8_kernel<6, 16, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 7:  gemma_fitq2_mma_m8_kernel<7, 20, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 8:  gemma_fitq2_mma_m8_kernel<8, 24, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 9:  gemma_fitq2_mma_m8_kernel<9, 28, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 10: gemma_fitq2_mma_m8_kernel<10, 32, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 11: gemma_fitq2_mma_m8_kernel<11, 36, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 12: gemma_fitq2_mma_m8_kernel<12, 40, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 13: gemma_fitq2_mma_m8_kernel<13, 44, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 14: gemma_fitq2_mma_m8_kernel<14, 48, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 15: gemma_fitq2_mma_m8_kernel<15, 64, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            default: {
                dim3 dgrid(nt_count, (m + 7) >> 3, 1);
                gemma_fitq2_gemm_gen_kernel<<<dgrid, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, reinterpret_cast<const uint4*>(g.d_a8), g.d_sx, g.d_sum_a, d_out, mat.code_idx, m, mat.rows_n, mat.cols_k, mat.w_words, mat.centre_x2, hu);
                break;
            }
        }
    } else {
        dim3 mgrid(nt_count, (m + 7) >> 3, 1);
        dim3 mblock(128, 1, 1);
        const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
        switch (mat.code_idx) {
            case 6:  gemma_fitq2_gemm_t_kernel<6, 16, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 7:  gemma_fitq2_gemm_t_kernel<7, 20, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 8:  gemma_fitq2_gemm_t_kernel<8, 24, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 9:  gemma_fitq2_gemm_t_kernel<9, 28, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 10: gemma_fitq2_gemm_t_kernel<10, 32, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 11: gemma_fitq2_gemm_t_kernel<11, 36, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 12: gemma_fitq2_gemm_t_kernel<12, 40, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 13: gemma_fitq2_gemm_t_kernel<13, 44, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 14: gemma_fitq2_gemm_t_kernel<14, 48, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            case 15: gemma_fitq2_gemm_t_kernel<15, 64, 8><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
            default: gemma_fitq2_gemm_gen_kernel<<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.code_idx, m, mat.rows_n, mat.cols_k, mat.w_words, mat.centre_x2, hu); break;
        }
    }
    if (mat.rot_out == 128 || mat.d_svh_bits != nullptr || mat.d_svh_zero != nullptr) {
        dim3 egrid(((mat.rows_n >> 7) + 3) >> 2, m, 1);
        dim3 eblock(128, 1, 1);
        fitq2_epilogue_warp_h128_kernel<<<egrid, eblock, 0, g.stream>>>(
            d_out, mat.d_svh_bits, mat.d_svh_zero, mat.rows_n, mat.rot_out);
    }
}

// Fast hybrid K-b32 + V-per-head prep/decode: isolates softmax K outliers while keeping 1 P quant in prefill!
__global__ void gemma_qkv_prep_kv_q8_kb32_kernel(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v_opt,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    __half* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int hd,
    int n_rot,
    int n_ctx,
    float eps
) {
    const int hidx = blockIdx.x;
    const int ti = blockIdx.y;
    const int pos = __ldg(d_pos0) + ti;
    const int tid = threadIdx.x;
    const int half = n_rot >> 1;
    __shared__ float sh[8];
    __shared__ float sm_max[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    extern __shared__ float smem_f[];

    if (hidx < n_head) {
        float* qh = q + (size_t(ti) * size_t(n_head) + size_t(hidx)) * size_t(hd);
        float ss = 0.0f;
        for (int i = tid; i < hd; i += blockDim.x) { const float val = qh[i]; ss = fmaf(val, val, ss); }
        ss = warp_sum_f32(ss);
        if (lane == 0) sh[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
            sh[0] = rsqrtf(tot / float(hd) + eps);
        }
        __syncthreads();
        const float sc = sh[0];
        for (int i = tid; i < hd; i += blockDim.x) smem_f[i] = qh[i] * sc * __ldg(&q_norm[i]);
        __syncthreads();
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c; sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            qh[i] = a * c - b * s;
            qh[i + half] = a * s + b * c;
        }
        for (int i = n_rot + tid; i < hd; i += blockDim.x) qh[i] = smem_f[i];
    } else {
        const int g = hidx - n_head;
        const float* kh = k + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        const float* vh = (v_opt != nullptr ? v_opt : k) + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        const int pslot = (pos >= n_ctx) ? (pos % n_ctx) : pos;
        const size_t slot = size_t(g) * size_t(n_ctx) + size_t(pslot);
        const int n_blk = hd >> 5;
        int8_t* kc = k_cache + slot * size_t(hd);
        int8_t* vc = v_cache + slot * size_t(hd);
        __half* ks = k_scale + slot * size_t(n_blk);

        float ssk = 0.0f, ssv = 0.0f;
        for (int i = tid; i < hd; i += blockDim.x) {
            const float vk = kh[i], vv = vh[i];
            ssk = fmaf(vk, vk, ssk); ssv = fmaf(vv, vv, ssv);
        }
        ssk = warp_sum_f32(ssk);
        ssv = warp_sum_f32(ssv);
        if (lane == 0) { sh[wid] = ssk; sh[wid + 4] = ssv; }
        __syncthreads();
        if (tid == 0) {
            float tk = 0.0f, tv = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) { tk += sh[i]; tv += sh[i + 4]; }
            sh[0] = rsqrtf(tk / float(hd) + eps);
            sh[1] = rsqrtf(tv / float(hd) + eps);
        }
        __syncthreads();
        const float sck = sh[0], scv = sh[1];
        for (int i = tid; i < hd; i += blockDim.x) smem_f[i] = kh[i] * sck * __ldg(&k_norm[i]);
        __syncthreads();
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c; sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            smem_f[i] = a * c - b * s;
            smem_f[i + half] = a * s + b * c;
        }
        float amax_v = 0.0f;
        for (int i = tid; i < hd; i += blockDim.x) amax_v = fmaxf(amax_v, fabsf(vh[i] * scv));
        amax_v = warp_max_f32(amax_v);
        if (lane == 0) sm_max[wid] = amax_v;
        __syncthreads();
        if (tid == 0) {
            float mv = 0.0f;
            for (int i = 0; i < 4; ++i) mv = fmaxf(mv, sm_max[i]);
            sm_max[0] = (mv > 0.0f) ? (127.0f / mv) : 0.0f;
            v_scale[slot] = mv * (1.0f / 127.0f);
        }
        __syncthreads();
        const float idv = sm_max[0];
        for (int i = tid; i < hd; i += blockDim.x) {
            vc[i] = int8_t(max(-127, min(127, __float2int_rn(vh[i] * scv * idv))));
        }
        for (int blk = wid; blk < n_blk; blk += 4) {
            const int d = blk * 32 + lane;
            const float vk = smem_f[d];
            const float mk = warp_max_f32(fabsf(vk));
            const float idk = (mk > 0.0f) ? (127.0f / mk) : 0.0f;
            kc[d] = int8_t(max(-127, min(127, __float2int_rn(vk * idk))));
            if (lane == 0) ks[blk] = __float2half_rn(mk * (1.0f / 127.0f));
        }
    }
}

template <int HD>
__global__ void gemma_flash_decode_split_q8_kb32_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ part,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int max_hd,
    int n_ctx,
    int window
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int ti = blockIdx.z;
    const int lane = threadIdx.x;
    const int pos = __ldg(d_pos0) + ti;
    const int p0 = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const int len = pos + 1 - p0;
    const int chunk = (len + FA_SPLITS - 1) / FA_SPLITS;
    const int ps = p0 + s * chunk;
    const int pe = min(pos + 1, ps + chunk);
    const int stride = max_hd + 4;
    float* dst = part + size_t((ti * n_head + h) * FA_SPLITS + s) * size_t(stride);
    if (ps >= pe) {
        if (lane == 0) { dst[0] = -1e30f; dst[1] = 0.0f; }
        return;
    }

    const int g = h / (n_head / n_kv);
    constexpr int HD4 = HD / 4;
    constexpr int NB = HD / 32;
    constexpr int N_IT = HD4 / 32;
    const int blk_lane = lane >> 3;
    const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD));
    const char4* kg4 = reinterpret_cast<const char4*>(k_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const char4* vg4 = reinterpret_cast<const char4*>(v_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const __half* ks_g = k_scale + size_t(g) * size_t(n_ctx) * size_t(NB);
    const float* vs_g = v_scale + size_t(g) * size_t(n_ctx);

    float4 q_reg[N_IT];
    float4 o_reg[N_IT];
    #pragma unroll
    for (int e = 0; e < N_IT; ++e) {
        q_reg[e] = qh4[lane + e * 32];
        o_reg[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_run = -1e30f;
    float l_run = 0.0f;
    for (int p = ps; p < pe; ++p) {
        const int ps_i = (p >= n_ctx) ? (p % n_ctx) : p;
        const char4* kp4 = kg4 + size_t(ps_i) * size_t(HD4);
        const char4* vp4 = vg4 + size_t(ps_i) * size_t(HD4);
        const __half* ksp = ks_g + size_t(ps_i) * size_t(NB);
        float part_dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) {
            const char4 kc = __ldg(&kp4[lane + e * 32]);
            const float ks = __half2float(__ldg(&ksp[e * 4 + blk_lane]));
            const float d = fmaf(q_reg[e].x, float(kc.x),
                            fmaf(q_reg[e].y, float(kc.y),
                            fmaf(q_reg[e].z, float(kc.z), q_reg[e].w * float(kc.w))));
            part_dot = fmaf(d, ks, part_dot);
        }
        const float score = warp_sum_f32(part_dot);
        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float w = __expf(score - m_new);
        const float wv = w * __ldg(&vs_g[ps_i]);
        l_run = l_run * alpha + w;
        m_run = m_new;
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) {
            const char4 vc = __ldg(&vp4[lane + e * 32]);
            o_reg[e].x = fmaf(wv, float(vc.x), o_reg[e].x * alpha);
            o_reg[e].y = fmaf(wv, float(vc.y), o_reg[e].y * alpha);
            o_reg[e].z = fmaf(wv, float(vc.z), o_reg[e].z * alpha);
            o_reg[e].w = fmaf(wv, float(vc.w), o_reg[e].w * alpha);
        }
    }
    if (lane == 0) { dst[0] = m_run; dst[1] = l_run; }
    float4* dst_o4 = reinterpret_cast<float4*>(dst + 4);
    #pragma unroll
    for (int e = 0; e < N_IT; ++e) dst_o4[lane + e * 32] = o_reg[e];
}

// Block-32 Q8_0 KV prep + decode + tiled prefill (exact 32-element blocks with __half scale).
__global__ void gemma_qkv_prep_kv_q8_b32_kernel(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v_opt,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int hd,
    int n_rot,
    int n_ctx,
    float eps
) {
    const int hidx = blockIdx.x;
    const int ti = blockIdx.y;
    const int pos = __ldg(d_pos0) + ti;
    const int tid = threadIdx.x;
    const int half = n_rot >> 1;
    __shared__ float sh[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    extern __shared__ float smem_f[];

    if (hidx < n_head) {
        float* qh = q + (size_t(ti) * size_t(n_head) + size_t(hidx)) * size_t(hd);
        float ss = 0.0f;
        for (int i = tid; i < hd; i += blockDim.x) { const float val = qh[i]; ss = fmaf(val, val, ss); }
        ss = warp_sum_f32(ss);
        if (lane == 0) sh[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
            sh[0] = rsqrtf(tot / float(hd) + eps);
        }
        __syncthreads();
        const float sc = sh[0];
        for (int i = tid; i < hd; i += blockDim.x) smem_f[i] = qh[i] * sc * __ldg(&q_norm[i]);
        __syncthreads();
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c; sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            qh[i] = a * c - b * s;
            qh[i + half] = a * s + b * c;
        }
        for (int i = n_rot + tid; i < hd; i += blockDim.x) qh[i] = smem_f[i];
    } else {
        const int g = hidx - n_head;
        const float* kh = k + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        const float* vh = (v_opt != nullptr ? v_opt : k) + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        const int pslot = (pos >= n_ctx) ? (pos % n_ctx) : pos;
        const size_t slot = size_t(g) * size_t(n_ctx) + size_t(pslot);
        const int n_blk = hd >> 5;
        int8_t* kc = k_cache + slot * size_t(hd);
        int8_t* vc = v_cache + slot * size_t(hd);
        __half* ks = k_scale + slot * size_t(n_blk);
        __half* vs = v_scale + slot * size_t(n_blk);

        float ssk = 0.0f, ssv = 0.0f;
        for (int i = tid; i < hd; i += blockDim.x) {
            const float vk = kh[i], vv = vh[i];
            ssk = fmaf(vk, vk, ssk); ssv = fmaf(vv, vv, ssv);
        }
        ssk = warp_sum_f32(ssk);
        ssv = warp_sum_f32(ssv);
        if (lane == 0) { sh[wid] = ssk; sh[wid + 4] = ssv; }
        __syncthreads();
        if (tid == 0) {
            float tk = 0.0f, tv = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) { tk += sh[i]; tv += sh[i + 4]; }
            sh[0] = rsqrtf(tk / float(hd) + eps);
            sh[1] = rsqrtf(tv / float(hd) + eps);
        }
        __syncthreads();
        const float sck = sh[0], scv = sh[1];
        for (int i = tid; i < hd; i += blockDim.x) smem_f[i] = kh[i] * sck * __ldg(&k_norm[i]);
        __syncthreads();
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c; sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            smem_f[i] = a * c - b * s;
            smem_f[i + half] = a * s + b * c;
        }
        __syncthreads();
        // 1 warp per 32-element block (zero extra barriers!)
        for (int blk = wid; blk < n_blk; blk += 4) {
            const int d = blk * 32 + lane;
            const float vk = smem_f[d];
            const float vv = vh[d] * scv;
            const float mk = warp_max_f32(fabsf(vk));
            const float mv = warp_max_f32(fabsf(vv));
            const float dk = mk * (1.0f / 127.0f);
            const float dv = mv * (1.0f / 127.0f);
            const float idk = (mk > 0.0f) ? (127.0f / mk) : 0.0f;
            const float idv = (mv > 0.0f) ? (127.0f / mv) : 0.0f;
            kc[d] = int8_t(max(-127, min(127, __float2int_rn(vk * idk))));
            vc[d] = int8_t(max(-127, min(127, __float2int_rn(vv * idv))));
            if (lane == 0) {
                ks[blk] = __float2half_rn(dk);
                vs[blk] = __float2half_rn(dv);
            }
        }
    }
}

template <int HD>
__global__ void gemma_flash_decode_split_q8_b32_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    float* __restrict__ part,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int max_hd,
    int n_ctx,
    int window
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int ti = blockIdx.z;
    const int lane = threadIdx.x;
    const int pos = __ldg(d_pos0) + ti;
    const int p0 = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const int len = pos + 1 - p0;
    const int chunk = (len + FA_SPLITS - 1) / FA_SPLITS;
    const int ps = p0 + s * chunk;
    const int pe = min(pos + 1, ps + chunk);
    const int stride = max_hd + 4;
    float* dst = part + size_t((ti * n_head + h) * FA_SPLITS + s) * size_t(stride);
    if (ps >= pe) {
        if (lane == 0) { dst[0] = -1e30f; dst[1] = 0.0f; }
        return;
    }

    const int g = h / (n_head / n_kv);
    constexpr int HD4 = HD / 4;
    constexpr int NB = HD / 32;
    constexpr int N_IT = HD4 / 32;
    const int blk_lane = lane >> 3;
    const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD));
    const char4* kg4 = reinterpret_cast<const char4*>(k_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const char4* vg4 = reinterpret_cast<const char4*>(v_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const __half* ks_g = k_scale + size_t(g) * size_t(n_ctx) * size_t(NB);
    const __half* vs_g = v_scale + size_t(g) * size_t(n_ctx) * size_t(NB);

    float4 q_reg[N_IT];
    float4 o_reg[N_IT];
    #pragma unroll
    for (int e = 0; e < N_IT; ++e) {
        q_reg[e] = qh4[lane + e * 32];
        o_reg[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_run = -1e30f;
    float l_run = 0.0f;
    for (int p = ps; p < pe; ++p) {
        const char4* kp4 = kg4 + size_t(p) * size_t(HD4);
        const char4* vp4 = vg4 + size_t(p) * size_t(HD4);
        const __half* ksp = ks_g + size_t(p) * size_t(NB);
        const __half* vsp = vs_g + size_t(p) * size_t(NB);
        float part_dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) {
            const char4 kc = __ldg(&kp4[lane + e * 32]);
            const float ks = __half2float(__ldg(&ksp[e * 4 + blk_lane]));
            const float d = fmaf(q_reg[e].x, float(kc.x),
                            fmaf(q_reg[e].y, float(kc.y),
                            fmaf(q_reg[e].z, float(kc.z), q_reg[e].w * float(kc.w))));
            part_dot = fmaf(d, ks, part_dot);
        }
        const float score = warp_sum_f32(part_dot);
        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float w = __expf(score - m_new);
        l_run = l_run * alpha + w;
        m_run = m_new;
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) {
            const char4 vc = __ldg(&vp4[lane + e * 32]);
            const float wv = w * __half2float(__ldg(&vsp[e * 4 + blk_lane]));
            o_reg[e].x = fmaf(wv, float(vc.x), o_reg[e].x * alpha);
            o_reg[e].y = fmaf(wv, float(vc.y), o_reg[e].y * alpha);
            o_reg[e].z = fmaf(wv, float(vc.z), o_reg[e].z * alpha);
            o_reg[e].w = fmaf(wv, float(vc.w), o_reg[e].w * alpha);
        }
    }
    if (lane == 0) { dst[0] = m_run; dst[1] = l_run; }
    float4* dst_o4 = reinterpret_cast<float4*>(dst + 4);
    #pragma unroll
    for (int e = 0; e < N_IT; ++e) dst_o4[lane + e * 32] = o_reg[e];
}

template <int HD, int BQ, int BK>
__global__ void gemma_flash_attn_tiled_q8_b32_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    float* __restrict__ att,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int n_ctx,
    int window,
    int m
) {
    const int h = blockIdx.x;
    const int q0 = blockIdx.y * BQ;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ti = q0 + wid;
    const bool valid_q = ti < m;
    const int pos0 = __ldg(d_pos0);
    const int pos = pos0 + ti;
    const int q_max_pos = pos0 + min(q0 + BQ, m) - 1;
    const int g = h / (n_head / n_kv);
    const int p_start_blk = (window > 0 && (pos0 + q0 + 1) > window) ? (pos0 + q0 + 1 - window) : 0;
    const int p_win_lo = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    constexpr int HD4 = HD / 4;
    constexpr int NB = HD / 32;
    constexpr int N_IT = HD4 / 32;
    const int blk_lane = lane >> 3;

    const char4* kg4 = reinterpret_cast<const char4*>(k_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const char4* vg4 = reinterpret_cast<const char4*>(v_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const __half* ks_g = k_scale + size_t(g) * size_t(n_ctx) * size_t(NB);
    const __half* vs_g = v_scale + size_t(g) * size_t(n_ctx) * size_t(NB);

    __shared__ char4 sm_k[BK][HD4];
    __shared__ char4 sm_v[BK][HD4];
    __shared__ __half sm_ks[BK][NB];
    __shared__ __half sm_vs[BK][NB];

    float4 q_reg[N_IT];
    float4 o_reg[N_IT];
    #pragma unroll
    for (int e = 0; e < N_IT; ++e) {
        if (valid_q) q_reg[e] = reinterpret_cast<const float4*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD))[lane + e * 32];
        else q_reg[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o_reg[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int pb = p_start_blk; pb <= q_max_pos; pb += BK) {
        const int tile_len = min(BK, q_max_pos + 1 - pb);
        for (int idx = tid; idx < tile_len * HD4; idx += blockDim.x) {
            const int r = idx / HD4;
            const int c = idx - r * HD4;
            const size_t src = size_t(pb + r) * size_t(HD4) + size_t(c);
            sm_k[r][c] = __ldg(&kg4[src]);
            sm_v[r][c] = __ldg(&vg4[src]);
        }
        for (int idx = tid; idx < tile_len * NB; idx += blockDim.x) {
            const int r = idx / NB;
            const int b = idx - r * NB;
            const size_t src = size_t(pb + r) * size_t(NB) + size_t(b);
            sm_ks[r][b] = __ldg(&ks_g[src]);
            sm_vs[r][b] = __ldg(&vs_g[src]);
        }
        __syncthreads();
        if (valid_q) {
            const int r_lo = max(0, p_win_lo - pb);
            const int r_hi = min(tile_len - 1, pos - pb);
            for (int r = r_lo; r <= r_hi; ++r) {
                float part = 0.0f;
                #pragma unroll
                for (int e = 0; e < N_IT; ++e) {
                    const char4 kc = sm_k[r][lane + e * 32];
                    const float ks = __half2float(sm_ks[r][e * 4 + blk_lane]);
                    const float d = fmaf(q_reg[e].x, float(kc.x),
                                    fmaf(q_reg[e].y, float(kc.y),
                                    fmaf(q_reg[e].z, float(kc.z), q_reg[e].w * float(kc.w))));
                    part = fmaf(d, ks, part);
                }
                const float score = warp_sum_f32(part);
                const float m_new = fmaxf(m_run, score);
                const float alpha = __expf(m_run - m_new);
                const float w = __expf(score - m_new);
                l_run = l_run * alpha + w;
                m_run = m_new;
                #pragma unroll
                for (int e = 0; e < N_IT; ++e) {
                    const char4 vc = sm_v[r][lane + e * 32];
                    const float wv = w * __half2float(sm_vs[r][e * 4 + blk_lane]);
                    o_reg[e].x = fmaf(wv, float(vc.x), o_reg[e].x * alpha);
                    o_reg[e].y = fmaf(wv, float(vc.y), o_reg[e].y * alpha);
                    o_reg[e].z = fmaf(wv, float(vc.z), o_reg[e].z * alpha);
                    o_reg[e].w = fmaf(wv, float(vc.w), o_reg[e].w * alpha);
                }
            }
        }
        __syncthreads();
    }
    if (valid_q) {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float4* oh4 = reinterpret_cast<float4*>(att + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD));
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) {
            oh4[lane + e * 32] = make_float4(o_reg[e].x * inv_l, o_reg[e].y * inv_l, o_reg[e].z * inv_l, o_reg[e].w * inv_l);
        }
    }
}

// ─── Q8_0 KV Cache Prep + Split-KV Flash-Decoding + Tiled Q8 Prefill ──────

__global__ void gemma_qkv_prep_kv_q8_kernel(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v_opt,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    int8_t* __restrict__ k_cache,
    int8_t* __restrict__ v_cache,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int hd,
    int n_rot,
    int n_ctx,
    float eps
) {
    const int hidx = blockIdx.x;
    const int ti = blockIdx.y;
    const int pos = __ldg(d_pos0) + ti;
    const int tid = threadIdx.x;
    const int half = n_rot >> 1;
    __shared__ float sh[8];
    __shared__ float sm_max[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    extern __shared__ float smem_f[];

    if (hidx < n_head) {
        float* qh = q + (size_t(ti) * size_t(n_head) + size_t(hidx)) * size_t(hd);
        float ss = 0.0f;
        for (int i = tid; i < hd; i += blockDim.x) { const float val = qh[i]; ss = fmaf(val, val, ss); }
        ss = warp_sum_f32(ss);
        if (lane == 0) sh[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
            sh[0] = rsqrtf(tot / float(hd) + eps);
        }
        __syncthreads();
        const float sc = sh[0];
        for (int i = tid; i < hd; i += blockDim.x) smem_f[i] = qh[i] * sc * __ldg(&q_norm[i]);
        __syncthreads();
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c; sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            qh[i] = a * c - b * s;
            qh[i + half] = a * s + b * c;
        }
        for (int i = n_rot + tid; i < hd; i += blockDim.x) qh[i] = smem_f[i];
    } else {
        const int g = hidx - n_head;
        const float* kh = k + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        const float* vh = (v_opt != nullptr ? v_opt : k) + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        const size_t slot = size_t(g) * size_t(n_ctx) + size_t(pos);
        int8_t* kc = k_cache + slot * size_t(hd);
        int8_t* vc = v_cache + slot * size_t(hd);

        float ssk = 0.0f, ssv = 0.0f;
        for (int i = tid; i < hd; i += blockDim.x) {
            const float vk = kh[i], vv = vh[i];
            ssk = fmaf(vk, vk, ssk); ssv = fmaf(vv, vv, ssv);
        }
        ssk = warp_sum_f32(ssk);
        ssv = warp_sum_f32(ssv);
        if (lane == 0) { sh[wid] = ssk; sh[wid + 4] = ssv; }
        __syncthreads();
        if (tid == 0) {
            float tk = 0.0f, tv = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) { tk += sh[i]; tv += sh[i + 4]; }
            sh[0] = rsqrtf(tk / float(hd) + eps);
            sh[1] = rsqrtf(tv / float(hd) + eps);
        }
        __syncthreads();
        const float sck = sh[0], scv = sh[1];
        for (int i = tid; i < hd; i += blockDim.x) smem_f[i] = kh[i] * sck * __ldg(&k_norm[i]);
        __syncthreads();
        float amax_k = 0.0f, amax_v = 0.0f;
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c; sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            const float r0 = a * c - b * s, r1 = a * s + b * c;
            smem_f[i] = r0; smem_f[i + half] = r1;
            amax_k = fmaxf(amax_k, fmaxf(fabsf(r0), fabsf(r1)));
        }
        for (int i = n_rot + tid; i < hd; i += blockDim.x) amax_k = fmaxf(amax_k, fabsf(smem_f[i]));
        for (int i = tid; i < hd; i += blockDim.x) amax_v = fmaxf(amax_v, fabsf(vh[i] * scv));
        amax_k = warp_max_f32(amax_k);
        amax_v = warp_max_f32(amax_v);
        if (lane == 0) { sm_max[wid] = amax_k; sm_max[wid + 4] = amax_v; }
        __syncthreads();
        if (tid == 0) {
            float mk = 0.0f, mv = 0.0f;
            for (int i = 0; i < 4; ++i) { mk = fmaxf(mk, sm_max[i]); mv = fmaxf(mv, sm_max[i + 4]); }
            sm_max[0] = mk * (1.0f / 127.0f);
            sm_max[1] = (mk > 0.0f) ? (127.0f / mk) : 0.0f;
            sm_max[2] = mv * (1.0f / 127.0f);
            sm_max[3] = (mv > 0.0f) ? (127.0f / mv) : 0.0f;
            k_scale[slot] = sm_max[0];
            v_scale[slot] = sm_max[2];
        }
        __syncthreads();
        const float idk = sm_max[1], idv = sm_max[3];
        for (int i = tid; i < hd; i += blockDim.x) {
            int32_t qk = __float2int_rn(smem_f[i] * idk);
            int32_t qv = __float2int_rn(vh[i] * scv * idv);
            kc[i] = int8_t(max(-127, min(127, qk)));
            vc[i] = int8_t(max(-127, min(127, qv)));
        }
    }
}

template <int HD>
__global__ void gemma_flash_decode_split_q8_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ part,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int max_hd,
    int n_ctx,
    int window
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int ti = blockIdx.z;
    const int lane = threadIdx.x;
    const int pos = __ldg(d_pos0) + ti;
    const int p0 = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const int len = pos + 1 - p0;
    const int chunk = (len + FA_SPLITS - 1) / FA_SPLITS;
    const int ps = p0 + s * chunk;
    const int pe = min(pos + 1, ps + chunk);
    const int stride = max_hd + 4;
    float* dst = part + size_t((ti * n_head + h) * FA_SPLITS + s) * size_t(stride);
    if (ps >= pe) {
        if (lane == 0) { dst[0] = -1e30f; dst[1] = 0.0f; }
        return;
    }

    const int g = h / (n_head / n_kv);
    constexpr int HD4 = HD / 4;
    constexpr int N_IT = HD4 / 32;
    const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD));
    const char4* kg4 = reinterpret_cast<const char4*>(k_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const char4* vg4 = reinterpret_cast<const char4*>(v_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const float* ks_g = k_scale + size_t(g) * size_t(n_ctx);
    const float* vs_g = v_scale + size_t(g) * size_t(n_ctx);

    float4 q_reg[N_IT];
    float4 o_reg[N_IT];
    #pragma unroll
    for (int e = 0; e < N_IT; ++e) {
        q_reg[e] = qh4[lane + e * 32];
        o_reg[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_run = -1e30f;
    float l_run = 0.0f;
    for (int p = ps; p < pe; ++p) {
        const char4* kp4 = kg4 + size_t(p) * size_t(HD4);
        const char4* vp4 = vg4 + size_t(p) * size_t(HD4);
        float part_dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) {
            const char4 kc = __ldg(&kp4[lane + e * 32]);
            part_dot = fmaf(q_reg[e].x, float(kc.x), part_dot);
            part_dot = fmaf(q_reg[e].y, float(kc.y), part_dot);
            part_dot = fmaf(q_reg[e].z, float(kc.z), part_dot);
            part_dot = fmaf(q_reg[e].w, float(kc.w), part_dot);
        }
        const float score = warp_sum_f32(part_dot) * __ldg(&ks_g[p]);
        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float w = __expf(score - m_new);
        const float wv = w * __ldg(&vs_g[p]);
        l_run = l_run * alpha + w;
        m_run = m_new;
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) {
            const char4 vc = __ldg(&vp4[lane + e * 32]);
            o_reg[e].x = fmaf(wv, float(vc.x), o_reg[e].x * alpha);
            o_reg[e].y = fmaf(wv, float(vc.y), o_reg[e].y * alpha);
            o_reg[e].z = fmaf(wv, float(vc.z), o_reg[e].z * alpha);
            o_reg[e].w = fmaf(wv, float(vc.w), o_reg[e].w * alpha);
        }
    }
    if (lane == 0) { dst[0] = m_run; dst[1] = l_run; }
    float4* dst_o4 = reinterpret_cast<float4*>(dst + 4);
    #pragma unroll
    for (int e = 0; e < N_IT; ++e) dst_o4[lane + e * 32] = o_reg[e];
}

template <int HD, int BQ, int BK>
__global__ void gemma_flash_attn_tiled_q8_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ att,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int n_ctx,
    int window,
    int m
) {
    const int h = blockIdx.x;
    const int q0 = blockIdx.y * BQ;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ti = q0 + wid;
    const bool valid_q = ti < m;
    const int pos0 = __ldg(d_pos0);
    const int pos = pos0 + ti;
    const int q_max_pos = pos0 + min(q0 + BQ, m) - 1;
    const int g = h / (n_head / n_kv);
    const int p_start_blk = (window > 0 && (pos0 + q0 + 1) > window) ? (pos0 + q0 + 1 - window) : 0;
    const int p_win_lo = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    constexpr int HD4 = HD / 4;
    constexpr int N_IT = HD4 / 32;

    const char4* kg4 = reinterpret_cast<const char4*>(k_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const char4* vg4 = reinterpret_cast<const char4*>(v_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const float* ks_g = k_scale + size_t(g) * size_t(n_ctx);
    const float* vs_g = v_scale + size_t(g) * size_t(n_ctx);

    __shared__ char4 sm_k[BK][HD4];
    __shared__ char4 sm_v[BK][HD4];
    __shared__ float sm_ks[BK];
    __shared__ float sm_vs[BK];

    float4 q_reg[N_IT];
    float4 o_reg[N_IT];
    #pragma unroll
    for (int e = 0; e < N_IT; ++e) {
        if (valid_q) q_reg[e] = reinterpret_cast<const float4*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD))[lane + e * 32];
        else q_reg[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        o_reg[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int pb = p_start_blk; pb <= q_max_pos; pb += BK) {
        const int tile_len = min(BK, q_max_pos + 1 - pb);
        for (int idx = tid; idx < tile_len * HD4; idx += blockDim.x) {
            const int r = idx / HD4;
            const int c = idx - r * HD4;
            const size_t src = size_t(pb + r) * size_t(HD4) + size_t(c);
            sm_k[r][c] = __ldg(&kg4[src]);
            sm_v[r][c] = __ldg(&vg4[src]);
        }
        if (tid < tile_len) {
            sm_ks[tid] = __ldg(&ks_g[pb + tid]);
            sm_vs[tid] = __ldg(&vs_g[pb + tid]);
        }
        __syncthreads();
        if (valid_q) {
            const int r_lo = max(0, p_win_lo - pb);
            const int r_hi = min(tile_len - 1, pos - pb);
            for (int r = r_lo; r <= r_hi; ++r) {
                float part = 0.0f;
                #pragma unroll
                for (int e = 0; e < N_IT; ++e) {
                    const char4 kc = sm_k[r][lane + e * 32];
                    part = fmaf(q_reg[e].x, float(kc.x), part);
                    part = fmaf(q_reg[e].y, float(kc.y), part);
                    part = fmaf(q_reg[e].z, float(kc.z), part);
                    part = fmaf(q_reg[e].w, float(kc.w), part);
                }
                const float score = warp_sum_f32(part) * sm_ks[r];
                const float m_new = fmaxf(m_run, score);
                const float alpha = __expf(m_run - m_new);
                const float w = __expf(score - m_new);
                const float wv = w * sm_vs[r];
                l_run = l_run * alpha + w;
                m_run = m_new;
                #pragma unroll
                for (int e = 0; e < N_IT; ++e) {
                    const char4 vc = sm_v[r][lane + e * 32];
                    o_reg[e].x = fmaf(wv, float(vc.x), o_reg[e].x * alpha);
                    o_reg[e].y = fmaf(wv, float(vc.y), o_reg[e].y * alpha);
                    o_reg[e].z = fmaf(wv, float(vc.z), o_reg[e].z * alpha);
                    o_reg[e].w = fmaf(wv, float(vc.w), o_reg[e].w * alpha);
                }
            }
        }
        __syncthreads();
    }
    if (valid_q) {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float4* oh4 = reinterpret_cast<float4*>(att + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD));
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) {
            oh4[lane + e * 32] = make_float4(o_reg[e].x * inv_l, o_reg[e].y * inv_l, o_reg[e].z * inv_l, o_reg[e].w * inv_l);
        }
    }
}

// ─── Q/K/V Norm + Proportional NeoX RoPE + FP16 KV Cache Write ─────────────

// One block per (head, token). Q heads: 0..n_head; K/V heads: n_head..n_head+n_kv.
// Reads *d_pos_in dynamically so CUDA Graph capture works for EVERY decode position!
__global__ void gemma_qkv_prep_kv_kernel(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v_opt, // null when k_eq_v (use k as v)
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq, // precomputed in double on host!
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int hd,
    int n_rot,
    int n_ctx,
    float eps
) {
    const int hidx = blockIdx.x;
    const int ti = blockIdx.y;
    const int pos = __ldg(d_pos0) + ti;
    const int tid = threadIdx.x;
    const int half = n_rot >> 1;

    __shared__ double sh[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (hidx < n_head) {
        // Query head: q_norm + NeoX RoPE
        float* qh = q + (size_t(ti) * size_t(n_head) + size_t(hidx)) * size_t(hd);
        double ss = 0.0;
        for (int i = tid; i < hd; i += blockDim.x) {
            const double val = double(qh[i]);
            ss += val * val;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
        if (lane == 0) sh[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
            sh[0] = rsqrt(tot / double(hd) + double(eps));
        }
        __syncthreads();
        const float sc = float(sh[0]);
        // Load normed values to apply NeoX pairs (i, i + half) cleanly
        extern __shared__ float smem_f[];
        for (int i = tid; i < hd; i += blockDim.x) smem_f[i] = qh[i] * sc * __ldg(&q_norm[i]);
        __syncthreads();
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c;
            sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            qh[i] = a * c - b * s;
            qh[i + half] = a * s + b * c;
        }
        for (int i = n_rot + tid; i < hd; i += blockDim.x) qh[i] = smem_f[i];
    } else {
        // KV head: K gets k_norm + RoPE; V (from v_opt or raw k) gets weightless RMSNorm.
        const int g = hidx - n_head;
        const float* kh = k + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        const float* vh = (v_opt != nullptr ? v_opt : k) + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        __half* kc = k_cache + (size_t(g) * size_t(n_ctx) + size_t(pos)) * size_t(hd);
        __half* vc = v_cache + (size_t(g) * size_t(n_ctx) + size_t(pos)) * size_t(hd);

        extern __shared__ float smem_f[];
        // K norm + RoPE
        double ssk = 0.0, ssv = 0.0;
        for (int i = tid; i < hd; i += blockDim.x) {
            const double vk = double(kh[i]);
            const double vv = double(vh[i]);
            ssk += vk * vk;
            ssv += vv * vv;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            ssk += __shfl_xor_sync(0xFFFFFFFFu, ssk, o);
            ssv += __shfl_xor_sync(0xFFFFFFFFu, ssv, o);
        }
        if (lane == 0) { sh[wid] = ssk; sh[wid + 4] = ssv; }
        __syncthreads();
        if (tid == 0) {
            double tk = 0.0, tv = 0.0;
            for (int i = 0; i < (blockDim.x >> 5); ++i) { tk += sh[i]; tv += sh[i + 4]; }
            sh[0] = rsqrt(tk / double(hd) + double(eps));
            sh[1] = rsqrt(tv / double(hd) + double(eps));
        }
        __syncthreads();
        const float sck = float(sh[0]);
        const float scv = float(sh[1]);
        for (int i = tid; i < hd; i += blockDim.x) {
            smem_f[i] = kh[i] * sck * __ldg(&k_norm[i]);
            vc[i] = __float2half_rn(vh[i] * scv);
        }
        __syncthreads();
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c;
            sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            kc[i] = __float2half_rn(a * c - b * s);
            kc[i + half] = __float2half_rn(a * s + b * c);
        }
        for (int i = n_rot + tid; i < hd; i += blockDim.x) kc[i] = __float2half_rn(smem_f[i]);
    }
}

// ─── Flash Attention (unscaled, causal + optional sliding window, FP16 KV) ─

// Tiled Online FlashAttention Prefill (m > 8): 1 block of 16 warps (512 threads) handles BQ=16 query tokens
// for 1 head, sharing every FP16 KV tile loaded into shared memory across ALL 16 queries (16x KV traffic cut!).
// grid = (n_head, (m + 15) / 16, 1), block = (256, 1, 1) -> 8 warps x 2 queries/warp OR block = (512, 1, 1) -> 1 warp/query.
// Using block = (256, 1, 1) = 8 warps (BQ=8 queries/CTA, 8x KV reuse, tiny smem, zero register spill for hd=512!).
// Wait: BQ=16 with 16 warps (512t) -> 1 warp/query, smem KV tile = 8 rows x hd (8*512*2*2 = 16 KiB!).
template <int HD, int BQ, int BK>
__global__ void gemma_flash_attn_tiled_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ att,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int n_ctx,
    int window,
    int m
) {
    const int h = blockIdx.x;
    const int q0 = blockIdx.y * BQ;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ti = q0 + wid;
    const bool valid_q = ti < m;
    const int pos0 = __ldg(d_pos0);
    const int pos = pos0 + ti;
    const int q_max_pos = pos0 + min(q0 + BQ, m) - 1;
    const int g = h / (n_head / n_kv);
    const int p_start_blk = (window > 0 && (pos0 + q0 + 1) > window) ? (pos0 + q0 + 1 - window) : 0;
    const int p_win_lo = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    constexpr int HD2 = HD / 2;
    constexpr int N_IT = HD2 / 32; // 4 for hd=256, 8 for hd=512

    const __half2* kg2 = reinterpret_cast<const __half2*>(k_cache + size_t(g) * size_t(n_ctx) * size_t(HD));
    const __half2* vg2 = reinterpret_cast<const __half2*>(v_cache + size_t(g) * size_t(n_ctx) * size_t(HD));

    __shared__ __half2 sm_k[BK][HD2];
    __shared__ __half2 sm_v[BK][HD2];

    float2 q_reg[N_IT];
    float2 o_reg[N_IT];
    #pragma unroll
    for (int e = 0; e < N_IT; ++e) {
        if (valid_q) {
            q_reg[e] = reinterpret_cast<const float2*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD))[lane + e * 32];
        } else {
            q_reg[e] = make_float2(0.0f, 0.0f);
        }
        o_reg[e] = make_float2(0.0f, 0.0f);
    }

    float m_run = -1e30f;
    float l_run = 0.0f;
    const int total_h2 = BK * HD2;

    for (int pb = p_start_blk; pb <= q_max_pos; pb += BK) {
        const int tile_len = min(BK, q_max_pos + 1 - pb);
        for (int idx = tid; idx < tile_len * HD2; idx += blockDim.x) {
            const int r = idx / HD2;
            const int c = idx - r * HD2;
            const size_t src = size_t(pb + r) * size_t(HD2) + size_t(c);
            sm_k[r][c] = __ldg(&kg2[src]);
            sm_v[r][c] = __ldg(&vg2[src]);
        }
        __syncthreads();
        if (valid_q) {
            const int r_lo = max(0, p_win_lo - pb);
            const int r_hi = min(tile_len - 1, pos - pb);
            for (int r = r_lo; r <= r_hi; ++r) {
                float part = 0.0f;
                #pragma unroll
                for (int e = 0; e < N_IT; ++e) {
                    const float2 kv = __half22float2(sm_k[r][lane + e * 32]);
                    part = fmaf(q_reg[e].x, kv.x, part);
                    part = fmaf(q_reg[e].y, kv.y, part);
                }
                const float score = warp_sum_f32(part);
                const float m_new = fmaxf(m_run, score);
                const float alpha = __expf(m_run - m_new);
                const float w = __expf(score - m_new);
                l_run = l_run * alpha + w;
                m_run = m_new;
                #pragma unroll
                for (int e = 0; e < N_IT; ++e) {
                    const float2 vv = __half22float2(sm_v[r][lane + e * 32]);
                    o_reg[e].x = fmaf(w, vv.x, o_reg[e].x * alpha);
                    o_reg[e].y = fmaf(w, vv.y, o_reg[e].y * alpha);
                }
            }
        }
        __syncthreads();
    }
    if (valid_q) {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        float2* oh2 = reinterpret_cast<float2*>(att + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD));
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) {
            oh2[lane + e * 32] = make_float2(o_reg[e].x * inv_l, o_reg[e].y * inv_l);
        }
    }
    (void)total_h2;
}

// 1 warp per (query_head, token_idx), ZERO __syncthreads(), vectorized __half2 loads!
// grid = (n_head, (m + 3) / 4, 1), block = (128, 1, 1) -> 4 warps/CTA, massive occupancy for prefill!
__global__ void gemma_flash_attn_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ att,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int hd,
    int n_ctx,
    int window,
    int m
) {
    const int h = blockIdx.x;
    const int ti = blockIdx.y * 4 + (threadIdx.x >> 5);
    if (ti >= m) return;
    const int lane = threadIdx.x & 31;
    const int pos = __ldg(d_pos0) + ti;
    const int g = h / (n_head / n_kv);
    const int p0 = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const int hd2 = hd >> 1;
    const int n_it = hd2 >> 5; // 4 for hd=256, 8 for hd=512

    const float2* qh2 = reinterpret_cast<const float2*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(hd));
    float2* oh2 = reinterpret_cast<float2*>(att + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(hd));
    const __half2* kg2 = reinterpret_cast<const __half2*>(k_cache + size_t(g) * size_t(n_ctx) * size_t(hd));
    const __half2* vg2 = reinterpret_cast<const __half2*>(v_cache + size_t(g) * size_t(n_ctx) * size_t(hd));

    float2 q_reg[8];
    float2 o_reg[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < n_it) {
            q_reg[e] = qh2[lane + e * 32];
            o_reg[e] = make_float2(0.0f, 0.0f);
        }
    }

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int p = p0; p <= pos; ++p) {
        const __half2* kp2 = kg2 + size_t(p) * size_t(hd2);
        const __half2* vp2 = vg2 + size_t(p) * size_t(hd2);
        float part = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < n_it) {
                const float2 kv = __half22float2(__ldg(&kp2[lane + e * 32]));
                part = fmaf(q_reg[e].x, kv.x, part);
                part = fmaf(q_reg[e].y, kv.y, part);
            }
        }
        const float score = warp_sum_f32(part);
        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float w = __expf(score - m_new);
        l_run = l_run * alpha + w;
        m_run = m_new;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < n_it) {
                const float2 vv = __half22float2(__ldg(&vp2[lane + e * 32]));
                o_reg[e].x = fmaf(w, vv.x, o_reg[e].x * alpha);
                o_reg[e].y = fmaf(w, vv.y, o_reg[e].y * alpha);
            }
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < n_it) oh2[lane + e * 32] = make_float2(o_reg[e].x * inv_l, o_reg[e].y * inv_l);
    }
}

// ─── Softcap & GPU Argmax ───────────────────────────────────────────────────

__global__ void gemma_softcap_kernel(float* __restrict__ logits, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(logits[i] / cap);
}

__global__ void gemma_argmax_stage1_kernel(
    const float* __restrict__ logits,
    int n,
    int32_t* __restrict__ blk_idx,
    float* __restrict__ blk_val
) {
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = __ldg(&logits[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = sv[0]; int32_t bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
    }
}

__global__ void gemma_argmax_stage2_kernel(
    const int32_t* __restrict__ blk_idx,
    const float* __restrict__ blk_val,
    int n_blk,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_val
) {
    float bv = -1e38f;
    int32_t bi = 0;
    for (int i = threadIdx.x; i < n_blk; i += blockDim.x) {
        const float v = blk_val[i];
        const int32_t id = blk_idx[i];
        if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (threadIdx.x == 0) { *out_idx = bi; *out_val = bv; }
}

// ─── Wave 1 Fused Kernels (m == 1 decode) ───────────────────────────────────

// Helper: quantize 1 warp's 128-element register slice (v[0..4]) with optional suh + H_128 WHT into A8.
__device__ __forceinline__ void warp_prep_a8_h128(
    float (&v)[4],
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ q8_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sa_out,
    int blk,
    int lane,
    int rot_in
) {
    const int c0 = blk * 128 + lane * 4;
    if (suh_bits != nullptr) {
        const uint32_t mask = (__ldg(&suh_bits[c0 >> 5]) >> uint32_t(c0 & 31)) & 0xFu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((mask & (1u << i)) != 0u) v[i] = -v[i];
        }
    }
    if (rot_in == 128) {
        wht128_warp_inplace(v, lane);
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = warp_max_f32(amax);
    const float d = amax * (1.0f / 127.0f);
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t q[4];
    int32_t sa = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t qi = __float2int_rn(v[i] * id);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        q[i] = int8_t(qi);
        sa += qi;
    }
    sa = warp_sum_i32(sa);
    const uint32_t packed = uint32_t(uint8_t(q[0]))
                          | (uint32_t(uint8_t(q[1])) << 8)
                          | (uint32_t(uint8_t(q[2])) << 16)
                          | (uint32_t(uint8_t(q[3])) << 24);
    *reinterpret_cast<uint32_t*>(q8_out + size_t(c0)) = packed;
    if (lane == 0) {
        sx_out[blk] = d;
        sa_out[blk] = sa;
    }
}

// Single-block (1024 threads = 32 warps) fused RMSNorm + optional suh + H_128 WHT + A8 prep.
// Fast path for dim <= 4096 (e.g. Gemma 4 12B d_model=3840): keeps ALL 3840 floats in registers across 30 warps!
__global__ void gemma_rmsnorm_prep_a8_reg_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ xn_out,       // nullable (written if !skip_xn)
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ q8_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sa_out,
    int n_blocks,                     // dm / 128 <= 32
    int dm,
    float eps,
    int rot_in
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int mi = blockIdx.x;
    const size_t x_off = size_t(mi) * size_t(dm);
    const size_t b_off = size_t(mi) * size_t(n_blocks);
    const bool active = wid < n_blocks;
    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float ss = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float4 xf = __ldg(reinterpret_cast<const float4*>(x + x_off + c0));
        v[0] = xf.x; v[1] = xf.y; v[2] = xf.z; v[3] = xf.w;
        ss = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    ss = warp_sum_f32(ss);
    __shared__ float sh[32];
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = sh[lane];
        t = warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(dm) + eps);
    }
    __syncthreads();
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float sc = sh[0];
        const float4 wf = __ldg(reinterpret_cast<const float4*>(w + c0));
        v[0] *= sc * wf.x; v[1] *= sc * wf.y; v[2] *= sc * wf.z; v[3] *= sc * wf.w;
        if (xn_out != nullptr) {
            *reinterpret_cast<float4*>(xn_out + x_off + c0) = make_float4(v[0], v[1], v[2], v[3]);
        }
        warp_prep_a8_h128(v, suh_bits, q8_out + x_off, sx_out + b_off, sa_out + b_off, wid, lane, rot_in);
    }
}

// Fused delta H_128+svh/svh_zero epilogue + post_norm + residual add (+ optional layer_scale) + NEXT RMSNorm + suh + H_128 + A8 prep!
// Eliminates 96 standalone wo/down epilogue launches + 96 global memory round trips per token!
__global__ void gemma_post_add_next_norm_prep_reg_kernel(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ delta_sk, // nullable: deterministic Split-K=2/4 extra slices
    int extra_sk,
    const uint32_t* __restrict__ d_svh_bits,
    const uint32_t* __restrict__ d_svh_zero,
    int d_rot_out,
    const float* __restrict__ post_w,
    float layer_scale,
    const float* __restrict__ next_w,
    float* __restrict__ xn_out,       // nullable
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ q8_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sa_out,
    int n_blocks,
    int dm,
    float eps,
    int rot_in
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int mi = blockIdx.x;
    const size_t x_off = size_t(mi) * size_t(dm);
    const size_t b_off = size_t(mi) * size_t(n_blocks);
    const bool active = wid < n_blocks;
    float xv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float dv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float ssd = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float4 xf = *reinterpret_cast<const float4*>(x + x_off + c0);
        const float4 df = *reinterpret_cast<const float4*>(delta + x_off + c0);
        xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
        dv[0] = df.x; dv[1] = df.y; dv[2] = df.z; dv[3] = df.w;
        if (delta_sk != nullptr && extra_sk > 0) {
            const size_t sk_stride = size_t(8) * size_t(dm);
            for (int s = 0; s < extra_sk; ++s) {
                const float4 ds = *reinterpret_cast<const float4*>(delta_sk + size_t(s) * sk_stride + x_off + c0);
                dv[0] += ds.x; dv[1] += ds.y; dv[2] += ds.z; dv[3] += ds.w;
            }
        }
        if (d_rot_out == 128) wht128_warp_inplace(dv, lane);
        const uint32_t shift = uint32_t(c0 & 31);
        const uint32_t zm = d_svh_zero ? ((__ldg(&d_svh_zero[c0 >> 5]) >> shift) & 0xFu) : 0u;
        const uint32_t sm = d_svh_bits ? ((__ldg(&d_svh_bits[c0 >> 5]) >> shift) & 0xFu) : 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((zm & (1u << i)) != 0u) dv[i] = 0.0f;
            else if ((sm & (1u << i)) != 0u) dv[i] = -dv[i];
        }
        ssd = dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2] + dv[3]*dv[3];
    }
    ssd = warp_sum_f32(ssd);
    __shared__ float sh[32];
    if (lane == 0) sh[wid] = ssd;
    __syncthreads();
    if (wid == 0) {
        float t = sh[lane];
        t = warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(dm) + eps);
    }
    __syncthreads();

    float ssx = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float scd = sh[0];
        const float4 pw = __ldg(reinterpret_cast<const float4*>(post_w + c0));
        xv[0] = (xv[0] + dv[0] * scd * pw.x) * layer_scale;
        xv[1] = (xv[1] + dv[1] * scd * pw.y) * layer_scale;
        xv[2] = (xv[2] + dv[2] * scd * pw.z) * layer_scale;
        xv[3] = (xv[3] + dv[3] * scd * pw.w) * layer_scale;
        *reinterpret_cast<float4*>(x + x_off + c0) = make_float4(xv[0], xv[1], xv[2], xv[3]);
        ssx = xv[0]*xv[0] + xv[1]*xv[1] + xv[2]*xv[2] + xv[3]*xv[3];
    }
    ssx = warp_sum_f32(ssx);
    if (lane == 0) sh[wid] = ssx;
    __syncthreads();
    if (wid == 0) {
        float t = sh[lane];
        t = warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(dm) + eps);
    }
    __syncthreads();
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float scx = sh[0];
        const float4 nw = __ldg(reinterpret_cast<const float4*>(next_w + c0));
        float v[4] = { xv[0]*scx*nw.x, xv[1]*scx*nw.y, xv[2]*scx*nw.z, xv[3]*scx*nw.w };
        if (xn_out != nullptr) {
            *reinterpret_cast<float4*>(xn_out + x_off + c0) = make_float4(v[0], v[1], v[2], v[3]);
        }
        warp_prep_a8_h128(v, suh_bits, q8_out + x_off, sx_out + b_off, sa_out + b_off, wid, lane, rot_in);
    }
}

// Generic fused RMSNorm -> A8 prep fallback for dim > 4096 (e.g. Gemma 4 31B d_model=5376).
__global__ void gemma_rmsnorm_prep_a8_gen_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ xn_out,
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ q8_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sa_out,
    int n_blocks,
    int dm,
    float eps,
    int rot_in
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    float ss = 0.0f;
    for (int blk = wid; blk < n_blocks; blk += n_warps) {
        const int c0 = blk * 128 + lane * 4;
        const float4 xf = __ldg(reinterpret_cast<const float4*>(x + c0));
        ss += xf.x*xf.x + xf.y*xf.y + xf.z*xf.z + xf.w*xf.w;
    }
    ss = warp_sum_f32(ss);
    __shared__ float sh[32];
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < n_warps) ? sh[lane] : 0.0f;
        t = warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(dm) + eps);
    }
    __syncthreads();
    const float sc = sh[0];
    for (int blk = wid; blk < n_blocks; blk += n_warps) {
        const int c0 = blk * 128 + lane * 4;
        const float4 xf = __ldg(reinterpret_cast<const float4*>(x + c0));
        const float4 wf = __ldg(reinterpret_cast<const float4*>(w + c0));
        float v[4] = { xf.x*sc*wf.x, xf.y*sc*wf.y, xf.z*sc*wf.z, xf.w*sc*wf.w };
        if (xn_out != nullptr) *reinterpret_cast<float4*>(xn_out + c0) = make_float4(v[0], v[1], v[2], v[3]);
        warp_prep_a8_h128(v, suh_bits, q8_out, sx_out, sa_out, blk, lane, rot_in);
    }
}

// Multi-matrix fused GEMV for m==1 (launches Q+K(+V) or Gate+Up in a SINGLE grid, eliminating launch overhead
// and keeping all 36 SMs saturated on small N projections!).
struct MultiMatJob {
    const uint32_t* tiles;
    const float* srow;
    float* dst;
    int nt_end;     // cumulative exclusive tile index
    int nt_start;   // starting tile index in grid
    int code_idx;
    int w_words;
    int centre_x2;
    float half_unit;
    int repacked_tc;
};

__global__ void gemma_fitq2_multi3_gemv_kernel(
    MultiMatJob j0,
    MultiMatJob j1,
    MultiMatJob j2,
    int has_j2,
    const uint4* __restrict__ a8_u4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    int cols_k
) {
    const int gnt = blockIdx.x;
    MultiMatJob j = (gnt < j0.nt_end) ? j0 : ((gnt < j1.nt_end || !has_j2) ? j1 : j2);
    const int nt = gnt - j.nt_start;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int f = (warp_id << 2) | (lane & 3);
    const int kp = lane >> 2;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);
    const uint32_t* tiles = j.tiles;
    const int w_words = j.w_words;
    const int code_idx = j.code_idx;
    const int cx2 = j.centre_x2;

    float facc = 0.0f;
    #define RUN_MULTI_CODE_U2(CID, WW) { \
        int kb = 0; \
        for (; kb + 1 < n_blocks; kb += 2) { \
            const int kt0 = (kb << 3) + kp; \
            const int kt1 = kt0 + 8; \
            uint32_t q0[4], q1[4]; \
            decode_row_u32_t<CID>(tiles + (tile_row_base + size_t(kt0)) * size_t(WW), f, q0); \
            decode_row_u32_t<CID>(tiles + (tile_row_base + size_t(kt1)) * size_t(WW), f, q1); \
            int32_t r0 = dot16_dp4a(q0, __ldg(&a8_u4[kt0]), 0); \
            int32_t r1 = dot16_dp4a(q1, __ldg(&a8_u4[kt1]), 0); \
            r0 += __shfl_down_sync(0xFFFFFFFFu, r0, 16); r1 += __shfl_down_sync(0xFFFFFFFFu, r1, 16); \
            r0 += __shfl_down_sync(0xFFFFFFFFu, r0, 8);  r1 += __shfl_down_sync(0xFFFFFFFFu, r1, 8); \
            r0 += __shfl_down_sync(0xFFFFFFFFu, r0, 4);  r1 += __shfl_down_sync(0xFFFFFFFFu, r1, 4); \
            if (kp == 0) { \
                facc = fmaf(float(2 * r0 - cx2 * __ldg(&sum_a[kb])), __ldg(&sx[kb]), facc); \
                facc = fmaf(float(2 * r1 - cx2 * __ldg(&sum_a[kb + 1])), __ldg(&sx[kb + 1]), facc); \
            } \
        } \
        if (kb < n_blocks) { \
            const int kt = (kb << 3) + kp; \
            uint32_t q[4]; \
            decode_row_u32_t<CID>(tiles + (tile_row_base + size_t(kt)) * size_t(WW), f, q); \
            int32_t raw = dot16_dp4a(q, __ldg(&a8_u4[kt]), 0); \
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 16); \
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 8); \
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 4); \
            if (kp == 0) facc = fmaf(float(2 * raw - cx2 * __ldg(&sum_a[kb])), __ldg(&sx[kb]), facc); \
        } \
    }
    #define RUN_MULTI_CODE_U4(CID, WW) { \
        int kb = 0; \
        for (; kb + 3 < n_blocks; kb += 4) { \
            uint32_t q[4][4]; int32_t r[4]; \
            _Pragma("unroll") \
            for (int u = 0; u < 4; ++u) decode_row_u32_t<CID>(tiles + (tile_row_base + size_t(((kb + u) << 3) + kp)) * size_t(WW), f, q[u]); \
            _Pragma("unroll") \
            for (int u = 0; u < 4; ++u) r[u] = dot16_dp4a(q[u], __ldg(&a8_u4[((kb + u) << 3) + kp]), 0); \
            _Pragma("unroll") \
            for (int u = 0; u < 4; ++u) { \
                r[u] += __shfl_down_sync(0xFFFFFFFFu, r[u], 16); \
                r[u] += __shfl_down_sync(0xFFFFFFFFu, r[u], 8); \
                r[u] += __shfl_down_sync(0xFFFFFFFFu, r[u], 4); \
            } \
            if (kp == 0) { \
                _Pragma("unroll") \
                for (int u = 0; u < 4; ++u) facc = fmaf(float(2 * r[u] - cx2 * __ldg(&sum_a[kb + u])), __ldg(&sx[kb + u]), facc); \
            } \
        } \
        for (; kb < n_blocks; ++kb) { \
            const int kt = (kb << 3) + kp; \
            uint32_t q[4]; \
            decode_row_u32_t<CID>(tiles + (tile_row_base + size_t(kt)) * size_t(WW), f, q); \
            int32_t raw = dot16_dp4a(q, __ldg(&a8_u4[kt]), 0); \
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 16); \
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 8); \
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 4); \
            if (kp == 0) facc = fmaf(float(2 * raw - cx2 * __ldg(&sum_a[kb])), __ldg(&sx[kb]), facc); \
        } \
    }
    switch (code_idx) {
        case 6:  RUN_MULTI_CODE_U4(6, 16); break;
        case 7:  RUN_MULTI_CODE_U2(7, 20); break;
        case 8:
            if (j.repacked_tc) {
                const int kp_total = cols_k >> 5;
                const size_t trb_p = size_t(nt) * size_t(kp_total);
                const int t = lane & 3, g = lane >> 2, row = g + ((t & 1) << 3), sub = t >> 1;
                for (int kb = 0; kb < n_blocks; ++kb) {
                    int32_t raw = 0;
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        uint32_t q[4];
                        fitq2_prefill_cu::decode_row_repacked_tc<false>(tiles + (trb_p + size_t(kb * 4 + step)) * 48ull, lane, q);
                        raw = dot16_dp4a(q, __ldg(&a8_u4[kb * 8 + step * 2 + sub]), raw);
                    }
                    raw += __shfl_xor_sync(0xFFFFFFFFu, raw, 2);
                    facc = fmaf(float(2 * raw - cx2 * __ldg(&sum_a[kb])), __ldg(&sx[kb]), facc);
                }
                if (sub == 0) { const int r = nt * 16 + row; j.dst[r] = facc * (j.half_unit * __ldg(&j.srow[r])); }
                return;
            }
            RUN_MULTI_CODE_U2(8, 24); break;
        case 9:  RUN_MULTI_CODE_U2(9, 28); break;
        case 10: RUN_MULTI_CODE_U2(10, 32); break;
        case 12: RUN_MULTI_CODE_U2(12, 40); break;
        case 13: RUN_MULTI_CODE_U2(13, 44); break;
        case 14:
            if (j.repacked_tc) {
                const int kp_total = cols_k >> 5;
                const size_t trb_p = size_t(nt) * size_t(kp_total);
                const int t = lane & 3, g = lane >> 2, row = g + ((t & 1) << 3), sub = t >> 1;
                for (int kb = 0; kb < n_blocks; ++kb) {
                    int32_t raw = 0;
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        uint32_t q[4];
                        fitq2_prefill_cu::decode_row_repacked_tc<true>(tiles + (trb_p + size_t(kb * 4 + step)) * 96ull, lane, q);
                        raw = dot16_dp4a(q, __ldg(&a8_u4[kb * 8 + step * 2 + sub]), raw);
                    }
                    raw += __shfl_xor_sync(0xFFFFFFFFu, raw, 2);
                    facc = fmaf(float(2 * raw - cx2 * __ldg(&sum_a[kb])), __ldg(&sx[kb]), facc);
                }
                if (sub == 0) { const int r = nt * 16 + row; j.dst[r] = facc * (j.half_unit * __ldg(&j.srow[r])); }
                return;
            }
            RUN_MULTI_CODE_U2(14, 48); break;
        default:
            for (int kb = 0; kb < n_blocks; ++kb) {
                const int kt = (kb << 3) + kp;
                const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
                uint32_t q[4];
                decode_row_u32(code_idx, tw, f, q);
                int32_t raw = dot16_dp4a(q, __ldg(&a8_u4[kt]), 0);
                raw += __shfl_down_sync(0xFFFFFFFFu, raw, 16);
                raw += __shfl_down_sync(0xFFFFFFFFu, raw, 8);
                raw += __shfl_down_sync(0xFFFFFFFFu, raw, 4);
                if (kp == 0) {
                    facc = fmaf(float(2 * raw - cx2 * __ldg(&sum_a[kb])), __ldg(&sx[kb]), facc);
                }
            }
            break;
    }
    #undef RUN_MULTI_CODE_U4
    #undef RUN_MULTI_CODE_U2
    if (kp == 0) {
        const int r = nt * 16 + f;
        j.dst[r] = facc * (j.half_unit * __ldg(&j.srow[r]));
    }
}

// Multi-matrix batched epilogue (runs H_128 + svh/svh_zero for Q+K(+V) or Gate+Up in 1 launch).
struct MultiEpiJob {
    float* dst;
    const uint32_t* svh_bits;
    const uint32_t* svh_zero;
    int grp_start;
    int grp_end;
    int rot_out;
};

__global__ void fitq2_multi3_epilogue_warp_h128_kernel(MultiEpiJob e0, MultiEpiJob e1, MultiEpiJob e2, int has_e2) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ggrp = blockIdx.x * 4 + wid;
    if (ggrp >= (has_e2 ? e2.grp_end : e1.grp_end)) return;
    MultiEpiJob e = (ggrp < e0.grp_end) ? e0 : ((ggrp < e1.grp_end || !has_e2) ? e1 : e2);
    const int grp = ggrp - e.grp_start;
    const int mi = blockIdx.y;
    const int rows_n = (e.grp_end - e.grp_start) << 7;
    const int c0 = grp * 128 + lane * 4;
    float* ptr = e.dst + size_t(mi) * size_t(rows_n) + size_t(c0);
    const float4 yf = *reinterpret_cast<const float4*>(ptr);
    float v[4] = { yf.x, yf.y, yf.z, yf.w };
    if (e.rot_out == 128) wht128_warp_inplace(v, lane);
    const uint32_t shift = uint32_t(c0 & 31);
    const uint32_t zmask = (e.svh_zero != nullptr) ? ((__ldg(&e.svh_zero[c0 >> 5]) >> shift) & 0xFu) : 0u;
    const uint32_t smask = (e.svh_bits != nullptr) ? ((__ldg(&e.svh_bits[c0 >> 5]) >> shift) & 0xFu) : 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((zmask & (1u << i)) != 0u) v[i] = 0.0f;
        else if ((smask & (1u << i)) != 0u) v[i] = -v[i];
    }
    *reinterpret_cast<float4*>(ptr) = make_float4(v[0], v[1], v[2], v[3]);
}

// Multi-matrix fused zero-smem warp-level MMA for m = 2..8 (Q+K(+V) or Gate+Up in 1 launch!).
__global__ void gemma_fitq2_multi3_mma_m8_kernel(
    MultiMatJob j0,
    MultiMatJob j1,
    MultiMatJob j2,
    int has_j2,
    const uint32_t* __restrict__ a8_u32,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    int m,
    int cols_k
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gnt = blockIdx.x * 2 + wid;
    const int total_nt = has_j2 ? j2.nt_end : j1.nt_end;
    if (gnt >= total_nt) return;
    MultiMatJob j = (gnt < j0.nt_end) ? j0 : ((gnt < j1.nt_end || !has_j2) ? j1 : j2);
    const int nt = gnt - j.nt_start;
    const int rows_n = (j.nt_end - j.nt_start) << 4;
    const int g = lane >> 2, t = lane & 3;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7;
    const size_t trb = size_t(nt) * size_t(kt_total);
    const bool tok_ok = g < m;
    const uint32_t* a_row = a8_u32 + size_t(tok_ok ? g : 0) * size_t(cols_k >> 2);
    const uint32_t* tiles = j.tiles;
    const int ww = j.w_words;
    const int cid = j.code_idx;
    const int cx2 = j.centre_x2;
    const int t0 = 2 * t, t1 = t0 + 1;

    float facc[4] = { 0.f, 0.f, 0.f, 0.f };
    #define RUN_MM8(CID, WW) { \
        for (int kb = 0; kb < n_blocks; ++kb) { \
            int32_t d[4] = { 0, 0, 0, 0 }; \
            _Pragma("unroll") \
            for (int step = 0; step < 4; ++step) { \
                const int kt0 = kb * 8 + step * 2; \
                uint32_t a[4]; \
                warp_dec_a_k32_t<CID, WW>(tiles + (trb + size_t(kt0)) * size_t(WW), tiles + (trb + size_t(kt0 + 1)) * size_t(WW), lane, a); \
                const uint32_t b0 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + t]) : 0u; \
                const uint32_t b1 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + 4 + t]) : 0u; \
                mma_m16n8k32_u8_s8(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1); \
            } \
            if (t0 < m) { \
                const float s0 = __ldg(&sx[t0 * n_blocks + kb]); \
                const int32_t c0 = cx2 * __ldg(&sum_a[t0 * n_blocks + kb]); \
                facc[0] = fmaf(float(2 * d[0] - c0), s0, facc[0]); \
                facc[2] = fmaf(float(2 * d[2] - c0), s0, facc[2]); \
            } \
            if (t1 < m) { \
                const float s1 = __ldg(&sx[t1 * n_blocks + kb]); \
                const int32_t c1 = cx2 * __ldg(&sum_a[t1 * n_blocks + kb]); \
                facc[1] = fmaf(float(2 * d[1] - c1), s1, facc[1]); \
                facc[3] = fmaf(float(2 * d[3] - c1), s1, facc[3]); \
            } \
        } \
    }
    switch (cid) {
        case 6:  RUN_MM8(6, 16); break;
        case 7:  RUN_MM8(7, 20); break;
        case 8:
            if (j.repacked_tc) {
                const size_t trb_p = size_t(nt) * size_t(cols_k >> 5);
                for (int kb = 0; kb < n_blocks; ++kb) {
                    int32_t d[4] = { 0, 0, 0, 0 };
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        uint32_t r4[4], a[4];
                        fitq2_prefill_cu::decode_row_repacked_tc<false>(tiles + (trb_p + size_t(kb * 4 + step)) * 48ull, lane, r4);
                        shfl_r4_to_mma_a(r4, t, a);
                        const uint32_t b0 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + t]) : 0u;
                        const uint32_t b1 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + 4 + t]) : 0u;
                        mma_m16n8k32_u8_s8(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
                    }
                    if (t0 < m) { const float s0 = __ldg(&sx[t0 * n_blocks + kb]); const int32_t c0 = cx2 * __ldg(&sum_a[t0 * n_blocks + kb]); facc[0] = fmaf(float(2 * d[0] - c0), s0, facc[0]); facc[2] = fmaf(float(2 * d[2] - c0), s0, facc[2]); }
                    if (t1 < m) { const float s1 = __ldg(&sx[t1 * n_blocks + kb]); const int32_t c1 = cx2 * __ldg(&sum_a[t1 * n_blocks + kb]); facc[1] = fmaf(float(2 * d[1] - c1), s1, facc[1]); facc[3] = fmaf(float(2 * d[3] - c1), s1, facc[3]); }
                }
                break;
            }
            RUN_MM8(8, 24); break;
        case 9:  RUN_MM8(9, 28); break;
        case 10: RUN_MM8(10, 32); break;
        case 12: RUN_MM8(12, 40); break;
        case 13: RUN_MM8(13, 44); break;
        case 14:
            if (j.repacked_tc) {
                const size_t trb_p = size_t(nt) * size_t(cols_k >> 5);
                for (int kb = 0; kb < n_blocks; ++kb) {
                    int32_t d[4] = { 0, 0, 0, 0 };
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        uint32_t r4[4], a[4];
                        fitq2_prefill_cu::decode_row_repacked_tc<true>(tiles + (trb_p + size_t(kb * 4 + step)) * 96ull, lane, r4);
                        shfl_r4_to_mma_a(r4, t, a);
                        const uint32_t b0 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + t]) : 0u;
                        const uint32_t b1 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + 4 + t]) : 0u;
                        mma_m16n8k32_u8_s8(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
                    }
                    if (t0 < m) { const float s0 = __ldg(&sx[t0 * n_blocks + kb]); const int32_t c0 = cx2 * __ldg(&sum_a[t0 * n_blocks + kb]); facc[0] = fmaf(float(2 * d[0] - c0), s0, facc[0]); facc[2] = fmaf(float(2 * d[2] - c0), s0, facc[2]); }
                    if (t1 < m) { const float s1 = __ldg(&sx[t1 * n_blocks + kb]); const int32_t c1 = cx2 * __ldg(&sum_a[t1 * n_blocks + kb]); facc[1] = fmaf(float(2 * d[1] - c1), s1, facc[1]); facc[3] = fmaf(float(2 * d[3] - c1), s1, facc[3]); }
                }
                break;
            }
            RUN_MM8(14, 48); break;
        default: {
            for (int kb = 0; kb < n_blocks; ++kb) {
                int32_t d[4] = { 0, 0, 0, 0 };
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const int kt0 = kb * 8 + step * 2;
                    const int row = g + ((t & 1) << 3);
                    uint32_t r4[4];
                    decode_row_u32(cid, tiles + (trb + size_t(kt0 + (t >> 1))) * size_t(ww), row, r4);
                    uint32_t x0 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? r4[0] : r4[1], 1);
                    uint32_t x1 = __shfl_xor_sync(0xFFFFFFFFu, (t & 1) ? r4[2] : r4[3], 1);
                    const uint32_t s0 = (t & 1) ? x0 : r4[0], s1 = (t & 1) ? r4[1] : x0;
                    const uint32_t s2 = (t & 1) ? x1 : r4[2], s3 = (t & 1) ? r4[3] : x1;
                    uint32_t y0 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? s0 : s2, 2);
                    uint32_t y1 = __shfl_xor_sync(0xFFFFFFFFu, (t & 2) ? s1 : s3, 2);
                    const uint32_t a0 = (t & 2) ? y0 : s0, a1 = (t & 2) ? y1 : s1;
                    const uint32_t a2 = (t & 2) ? s2 : y0, a3 = (t & 2) ? s3 : y1;
                    const uint32_t b0 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + t]) : 0u;
                    const uint32_t b1 = tok_ok ? __ldg(&a_row[kb * 32 + step * 8 + 4 + t]) : 0u;
                    mma_m16n8k32_u8_s8(d[0], d[1], d[2], d[3], a0, a1, a2, a3, b0, b1);
                }
                if (t0 < m) {
                    const float s0 = __ldg(&sx[t0 * n_blocks + kb]);
                    const int32_t c0 = cx2 * __ldg(&sum_a[t0 * n_blocks + kb]);
                    facc[0] = fmaf(float(2 * d[0] - c0), s0, facc[0]);
                    facc[2] = fmaf(float(2 * d[2] - c0), s0, facc[2]);
                }
                if (t1 < m) {
                    const float s1 = __ldg(&sx[t1 * n_blocks + kb]);
                    const int32_t c1 = cx2 * __ldg(&sum_a[t1 * n_blocks + kb]);
                    facc[1] = fmaf(float(2 * d[1] - c1), s1, facc[1]);
                    facc[3] = fmaf(float(2 * d[3] - c1), s1, facc[3]);
                }
            }
            break;
        }
    }
    #undef RUN_MM8
    const int r0 = nt * 16 + g, r1 = r0 + 8;
    const float sc0 = j.half_unit * __ldg(&j.srow[r0]);
    const float sc1 = j.half_unit * __ldg(&j.srow[r1]);
    if (t0 < m) { j.dst[size_t(t0) * size_t(rows_n) + size_t(r0)] = facc[0] * sc0; j.dst[size_t(t0) * size_t(rows_n) + size_t(r1)] = facc[2] * sc1; }
    if (t1 < m) { j.dst[size_t(t1) * size_t(rows_n) + size_t(r0)] = facc[1] * sc0; j.dst[size_t(t1) * size_t(rows_n) + size_t(r1)] = facc[3] * sc1; }
}

// ─── Split-KV Flash-Decoding (m == 1, dynamic *d_pos0, CUDA Graph safe!) ────

// grid = (n_head, FA_SPLITS, 1), block = (32, 1, 1) -> 1 warp per (head, split), ZERO __syncthreads()!
// Vectorized __half2 KV loads: hd=256 -> 128 half2 (4/lane), hd=512 -> 256 half2 (8/lane).
// Writes [m_s, l_s, o_s[0..hd]] to d_attn_part[(h * FA_SPLITS + s) * (max_hd + 2)].
__global__ void gemma_flash_decode_split_kernel(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int hd,
    int max_hd,
    int n_ctx,
    int window
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int ti = blockIdx.z;
    const int lane = threadIdx.x;
    const int pos = __ldg(d_pos0) + ti;
    const int p0 = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const int len = pos + 1 - p0;
    const int chunk = (len + FA_SPLITS - 1) / FA_SPLITS;
    const int ps = p0 + s * chunk;
    const int pe = min(pos + 1, ps + chunk);
    const int stride = max_hd + 4;
    float* dst = part + size_t((ti * n_head + h) * FA_SPLITS + s) * size_t(stride);
    if (ps >= pe) {
        if (lane == 0) { dst[0] = -1e30f; dst[1] = 0.0f; }
        return;
    }

    const int g = h / (n_head / n_kv);
    const float2* qh2 = reinterpret_cast<const float2*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(hd));
    const __half2* kg2 = reinterpret_cast<const __half2*>(k_cache + size_t(g) * size_t(n_ctx) * size_t(hd));
    const __half2* vg2 = reinterpret_cast<const __half2*>(v_cache + size_t(g) * size_t(n_ctx) * size_t(hd));
    const int hd2 = hd >> 1;

    float2 q_reg[8];
    float2 o_reg[8];
    const int n_it = hd2 >> 5; // 4 for hd=256, 8 for hd=512
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < n_it) {
            q_reg[e] = qh2[lane + e * 32];
            o_reg[e] = make_float2(0.0f, 0.0f);
        }
    }

    float m_run = -1e30f;
    float l_run = 0.0f;
    for (int p = ps; p < pe; ++p) {
        const __half2* kp2 = kg2 + size_t(p) * size_t(hd2);
        const __half2* vp2 = vg2 + size_t(p) * size_t(hd2);
        float part_dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < n_it) {
                const float2 kv = __half22float2(__ldg(&kp2[lane + e * 32]));
                part_dot = fmaf(q_reg[e].x, kv.x, part_dot);
                part_dot = fmaf(q_reg[e].y, kv.y, part_dot);
            }
        }
        const float score = warp_sum_f32(part_dot);
        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float w = __expf(score - m_new);
        l_run = l_run * alpha + w;
        m_run = m_new;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (e < n_it) {
                const float2 vv = __half22float2(__ldg(&vp2[lane + e * 32]));
                o_reg[e].x = fmaf(w, vv.x, o_reg[e].x * alpha);
                o_reg[e].y = fmaf(w, vv.y, o_reg[e].y * alpha);
            }
        }
    }
    if (lane == 0) {
        dst[0] = m_run;
        dst[1] = l_run;
    }
    float2* dst_o2 = reinterpret_cast<float2*>(dst + 4);
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        if (e < n_it) dst_o2[lane + e * 32] = o_reg[e];
    }
}

// grid = (n_head, 1, 1), block = (128, 1, 1)
__global__ void gemma_flash_decode_combine_kernel(
    const float* __restrict__ part,
    float* __restrict__ att,
    int hd,
    int max_hd
) {
    const int h = blockIdx.x;
    const int ti = blockIdx.y;
    const int tid = threadIdx.x;
    const int stride = max_hd + 4;
    const float* base = part + size_t((ti * gridDim.x + h) * FA_SPLITS) * size_t(stride);
    __shared__ float sm[FA_SPLITS];
    __shared__ float sl[FA_SPLITS];
    __shared__ float sw[FA_SPLITS];
    __shared__ float inv_l;
    if (tid < FA_SPLITS) {
        sm[tid] = base[tid * stride];
        sl[tid] = base[tid * stride + 1];
    }
    __syncthreads();
    if (tid == 0) {
        float mg = -1e30f;
        for (int s = 0; s < FA_SPLITS; ++s) {
            if (sl[s] > 0.0f) mg = fmaxf(mg, sm[s]);
        }
        float lg = 0.0f;
        for (int s = 0; s < FA_SPLITS; ++s) {
            const float w = (sl[s] > 0.0f) ? __expf(sm[s] - mg) : 0.0f;
            sw[s] = w;
            lg += w * sl[s];
        }
        inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    }
    __syncthreads();
    float* oh = att + (size_t(ti) * size_t(gridDim.x) + size_t(h)) * size_t(hd);
    const float inv = inv_l;
    for (int i = tid; i < hd; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < FA_SPLITS; ++s) {
            if (sw[s] > 0.0f) acc = fmaf(sw[s], base[s * stride + 4 + i], acc);
        }
        oh[i] = acc * inv;
    }
}

void launch_rmsnorm_prep_m(const GemmaCuda& g, const float* x, const float* w, float* xn_out, const Fitq2MatGpu& mat, int m) {
    const int nb = g.d_model >> 7;
    if (nb <= 32) {
        gemma_rmsnorm_prep_a8_reg_kernel<<<m, 1024, 0, g.stream>>>(
            x, w, xn_out, mat.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a, nb, g.d_model, g.eps, mat.rot_in);
    } else {
        float* tmp_xn = xn_out ? xn_out : g.d_xn;
        gemma_rmsnorm_kernel<<<m, 256, 0, g.stream>>>(x, w, tmp_xn, g.d_model, g.eps);
        fitq2_prep_a8_h128_kernel<<<dim3((nb + 3) >> 2, m, 1), 128, 0, g.stream>>>(
            tmp_xn, mat.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a, g.d_model, mat.rot_in, nb);
    }
}

void launch_post_add_next_norm_prep_m(
    const GemmaCuda& g, float* x, float* delta, const float* delta_sk, int extra_sk, const Fitq2MatGpu* delta_mat,
    const float* post_w, float layer_scale,
    const float* next_w, float* xn_out, const Fitq2MatGpu& mat, int m
) {
    const int nb = g.d_model >> 7;
    const uint32_t* svh_b = delta_mat ? delta_mat->d_svh_bits : nullptr;
    const uint32_t* svh_z = delta_mat ? delta_mat->d_svh_zero : nullptr;
    const int rot_o = delta_mat ? delta_mat->rot_out : 0;
    if (nb <= 32) {
        gemma_post_add_next_norm_prep_reg_kernel<<<m, 1024, 0, g.stream>>>(
            x, delta, delta_sk, extra_sk, svh_b, svh_z, rot_o, post_w, layer_scale, next_w, xn_out,
            mat.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a,
            nb, g.d_model, g.eps, mat.rot_in);
    } else {
        if (delta_mat && (rot_o == 128 || svh_b || svh_z)) {
            fitq2_epilogue_warp_h128_kernel<<<dim3(((g.d_model >> 7) + 3) >> 2, m, 1), 128, 0, g.stream>>>(
                delta, svh_b, svh_z, g.d_model, rot_o);
        }
        if (layer_scale == 1.0f) gemma_rmsnorm_add_kernel<<<m, 256, 0, g.stream>>>(x, delta, post_w, g.d_model, g.eps);
        else gemma_rmsnorm_add_scale_kernel<<<m, 256, 0, g.stream>>>(x, delta, post_w, g.d_model, g.eps, layer_scale);
        launch_rmsnorm_prep_m(g, x, next_w, xn_out, mat, m);
    }
}

void launch_rmsnorm_prep(const GemmaCuda& g, const float* x, const float* w, float* xn_out, const Fitq2MatGpu& mat) {
    launch_rmsnorm_prep_m(g, x, w, xn_out, mat, 1);
}

void launch_post_add_next_norm_prep(
    const GemmaCuda& g, float* x, float* delta, const Fitq2MatGpu* delta_mat,
    const float* post_w, float layer_scale,
    const float* next_w, float* xn_out, const Fitq2MatGpu& mat
) {
    launch_post_add_next_norm_prep_m(g, x, delta, nullptr, 0, delta_mat, post_w, layer_scale, next_w, xn_out, mat, 1);
}

// ─── Multi-Slot Batched QKV Prep + Split-KV Decode (m = 1..8 concurrent slots) ──
// MODE: 0=fp16, 1=q8(K+V b32), 2=kb32(K b32 + V per-head), 3=q8h(per-head)
template <int MODE>
__global__ void gemma_qkv_prep_kv_batch_kernel(
    float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v_opt,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ inv_freq,
    __half* const* __restrict__ k_ptrs_f16,
    __half* const* __restrict__ v_ptrs_f16,
    int8_t* const* __restrict__ k_ptrs_q8,
    int8_t* const* __restrict__ v_ptrs_q8,
    __half* const* __restrict__ ks_ptrs_b32,
    __half* const* __restrict__ vs_ptrs_b32,
    float* const* __restrict__ ks_ptrs_f32,
    float* const* __restrict__ vs_ptrs_f32,
    const int32_t* __restrict__ d_slot_arr,
    const int32_t* __restrict__ d_pos_arr,
    int n_head,
    int n_kv,
    int hd,
    int n_rot,
    int n_ctx,
    float eps
) {
    const int hidx = blockIdx.x;
    const int ti = blockIdx.y;
    const int sidx = __ldg(&d_slot_arr[ti]);
    const int pos = __ldg(&d_pos_arr[ti]);
    const int tid = threadIdx.x;
    const int half = n_rot >> 1;
    __shared__ float sh[8];
    __shared__ float sm_max[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    extern __shared__ float smem_f[];

    if (hidx < n_head) {
        float* qh = q + (size_t(ti) * size_t(n_head) + size_t(hidx)) * size_t(hd);
        float ss = 0.0f;
        for (int i = tid; i < hd; i += blockDim.x) { const float val = qh[i]; ss = fmaf(val, val, ss); }
        ss = warp_sum_f32(ss);
        if (lane == 0) sh[wid] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];
            sh[0] = rsqrtf(tot / float(hd) + eps);
        }
        __syncthreads();
        const float sc = sh[0];
        for (int i = tid; i < hd; i += blockDim.x) smem_f[i] = qh[i] * sc * __ldg(&q_norm[i]);
        __syncthreads();
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c; sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            qh[i] = a * c - b * s;
            qh[i + half] = a * s + b * c;
        }
        for (int i = n_rot + tid; i < hd; i += blockDim.x) qh[i] = smem_f[i];
    } else {
        const int g = hidx - n_head;
        const float* kh = k + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        const float* vh = (v_opt != nullptr ? v_opt : k) + (size_t(ti) * size_t(n_kv) + size_t(g)) * size_t(hd);
        const int pslot = (pos >= n_ctx) ? (pos % n_ctx) : pos;
        const size_t slot = size_t(g) * size_t(n_ctx) + size_t(pslot);
        float ssk = 0.0f, ssv = 0.0f;
        for (int i = tid; i < hd; i += blockDim.x) {
            const float vk = kh[i], vv = vh[i];
            ssk = fmaf(vk, vk, ssk); ssv = fmaf(vv, vv, ssv);
        }
        ssk = warp_sum_f32(ssk);
        ssv = warp_sum_f32(ssv);
        if (lane == 0) { sh[wid] = ssk; sh[wid + 4] = ssv; }
        __syncthreads();
        if (tid == 0) {
            float tk = 0.0f, tv = 0.0f;
            for (int i = 0; i < (blockDim.x >> 5); ++i) { tk += sh[i]; tv += sh[i + 4]; }
            sh[0] = rsqrtf(tk / float(hd) + eps);
            sh[1] = rsqrtf(tv / float(hd) + eps);
        }
        __syncthreads();
        const float sck = sh[0], scv = sh[1];
        for (int i = tid; i < hd; i += blockDim.x) smem_f[i] = kh[i] * sck * __ldg(&k_norm[i]);
        __syncthreads();
        for (int i = tid; i < half; i += blockDim.x) {
            const float ang = float(pos) * __ldg(&inv_freq[i]);
            float s, c; sincosf(ang, &s, &c);
            const float a = smem_f[i], b = smem_f[i + half];
            smem_f[i] = a * c - b * s;
            smem_f[i + half] = a * s + b * c;
        }
        __syncthreads();
        if constexpr (MODE == 0) {
            __half* kc = k_ptrs_f16[sidx] + slot * size_t(hd);
            __half* vc = v_ptrs_f16[sidx] + slot * size_t(hd);
            for (int i = tid; i < hd; i += blockDim.x) {
                kc[i] = __float2half_rn(smem_f[i]);
                vc[i] = __float2half_rn(vh[i] * scv);
            }
        } else {
            const int n_blk = hd >> 5;
            int8_t* kc = k_ptrs_q8[sidx] + slot * size_t(hd);
            int8_t* vc = v_ptrs_q8[sidx] + slot * size_t(hd);
            if constexpr (MODE == 1) {
                __half* ks = ks_ptrs_b32[sidx] + slot * size_t(n_blk);
                __half* vs = vs_ptrs_b32[sidx] + slot * size_t(n_blk);
                for (int blk = wid; blk < n_blk; blk += 4) {
                    const int d = blk * 32 + lane;
                    const float vk = smem_f[d], vv = vh[d] * scv;
                    const float mk = warp_max_f32(fabsf(vk)), mv = warp_max_f32(fabsf(vv));
                    kc[d] = int8_t(max(-127, min(127, __float2int_rn(vk * (mk > 0.f ? 127.f / mk : 0.f)))));
                    vc[d] = int8_t(max(-127, min(127, __float2int_rn(vv * (mv > 0.f ? 127.f / mv : 0.f)))));
                    if (lane == 0) { ks[blk] = __float2half_rn(mk * (1.f / 127.f)); vs[blk] = __float2half_rn(mv * (1.f / 127.f)); }
                }
            } else if constexpr (MODE == 2) {
                __half* ks = ks_ptrs_b32[sidx] + slot * size_t(n_blk);
                float* vs = vs_ptrs_f32[sidx];
                float amax_v = 0.0f;
                for (int i = tid; i < hd; i += blockDim.x) amax_v = fmaxf(amax_v, fabsf(vh[i] * scv));
                amax_v = warp_max_f32(amax_v);
                if (lane == 0) sm_max[wid] = amax_v;
                __syncthreads();
                if (tid == 0) {
                    float mv = 0.0f;
                    for (int i = 0; i < 4; ++i) mv = fmaxf(mv, sm_max[i]);
                    sm_max[0] = (mv > 0.f) ? (127.f / mv) : 0.f;
                    vs[slot] = mv * (1.f / 127.f);
                }
                __syncthreads();
                const float idv = sm_max[0];
                for (int i = tid; i < hd; i += blockDim.x) vc[i] = int8_t(max(-127, min(127, __float2int_rn(vh[i] * scv * idv))));
                for (int blk = wid; blk < n_blk; blk += 4) {
                    const int d = blk * 32 + lane;
                    const float vk = smem_f[d], mk = warp_max_f32(fabsf(vk));
                    kc[d] = int8_t(max(-127, min(127, __float2int_rn(vk * (mk > 0.f ? 127.f / mk : 0.f)))));
                    if (lane == 0) ks[blk] = __float2half_rn(mk * (1.f / 127.f));
                }
            } else {
                float* ks = ks_ptrs_f32[sidx];
                float* vs = vs_ptrs_f32[sidx];
                float amax_k = 0.0f, amax_v = 0.0f;
                for (int i = tid; i < hd; i += blockDim.x) {
                    amax_k = fmaxf(amax_k, fabsf(smem_f[i]));
                    amax_v = fmaxf(amax_v, fabsf(vh[i] * scv));
                }
                amax_k = warp_max_f32(amax_k); amax_v = warp_max_f32(amax_v);
                if (lane == 0) { sm_max[wid] = amax_k; sm_max[wid + 4] = amax_v; }
                __syncthreads();
                if (tid == 0) {
                    float mk = 0.f, mv = 0.f;
                    for (int i = 0; i < 4; ++i) { mk = fmaxf(mk, sm_max[i]); mv = fmaxf(mv, sm_max[i + 4]); }
                    sm_max[0] = (mk > 0.f) ? (127.f / mk) : 0.f;
                    sm_max[1] = (mv > 0.f) ? (127.f / mv) : 0.f;
                    ks[slot] = mk * (1.f / 127.f);
                    vs[slot] = mv * (1.f / 127.f);
                }
                __syncthreads();
                const float idk = sm_max[0], idv = sm_max[1];
                for (int i = tid; i < hd; i += blockDim.x) {
                    kc[i] = int8_t(max(-127, min(127, __float2int_rn(smem_f[i] * idk))));
                    vc[i] = int8_t(max(-127, min(127, __float2int_rn(vh[i] * scv * idv))));
                }
            }
        }
    }
}

template <int HD, int MODE>
__global__ void gemma_flash_decode_split_batch_kernel(
    const float* __restrict__ q,
    __half* const* __restrict__ k_ptrs_f16,
    __half* const* __restrict__ v_ptrs_f16,
    int8_t* const* __restrict__ k_ptrs_q8,
    int8_t* const* __restrict__ v_ptrs_q8,
    __half* const* __restrict__ ks_ptrs_b32,
    __half* const* __restrict__ vs_ptrs_b32,
    float* const* __restrict__ ks_ptrs_f32,
    float* const* __restrict__ vs_ptrs_f32,
    float* __restrict__ part,
    const int32_t* __restrict__ d_slot_arr,
    const int32_t* __restrict__ d_pos_arr,
    int n_head,
    int n_kv,
    int max_hd,
    int n_ctx,
    int window
) {
    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int ti = blockIdx.z;
    const int lane = threadIdx.x;
    const int sidx = __ldg(&d_slot_arr[ti]);
    const int pos = __ldg(&d_pos_arr[ti]);
    const int p0 = (window > 0 && pos + 1 > window) ? (pos + 1 - window) : 0;
    const int len = pos + 1 - p0;
    const int chunk = (len + FA_SPLITS - 1) / FA_SPLITS;
    const int ps = p0 + s * chunk;
    const int pe = min(pos + 1, ps + chunk);
    const int stride = max_hd + 4;
    float* dst = part + size_t((ti * n_head + h) * FA_SPLITS + s) * size_t(stride);
    if (ps >= pe) {
        if (lane == 0) { dst[0] = -1e30f; dst[1] = 0.0f; }
        return;
    }

    const int g = h / (n_head / n_kv);
    float m_run = -1e30f, l_run = 0.0f;
    if constexpr (MODE == 0) {
        constexpr int HD2 = HD / 2;
        constexpr int N_IT = HD2 / 32;
        const float2* qh2 = reinterpret_cast<const float2*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD));
        const __half2* kg2 = reinterpret_cast<const __half2*>(k_ptrs_f16[sidx] + size_t(g) * size_t(n_ctx) * size_t(HD));
        const __half2* vg2 = reinterpret_cast<const __half2*>(v_ptrs_f16[sidx] + size_t(g) * size_t(n_ctx) * size_t(HD));
        float2 q_reg[N_IT], o_reg[N_IT];
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) { q_reg[e] = qh2[lane + e * 32]; o_reg[e] = make_float2(0.f, 0.f); }
        for (int p = ps; p < pe; ++p) {
            const __half2* kp2 = kg2 + size_t(p) * size_t(HD2);
            const __half2* vp2 = vg2 + size_t(p) * size_t(HD2);
            float part_dot = 0.f;
            #pragma unroll
            for (int e = 0; e < N_IT; ++e) {
                const float2 kv = __half22float2(__ldg(&kp2[lane + e * 32]));
                part_dot = fmaf(q_reg[e].x, kv.x, fmaf(q_reg[e].y, kv.y, part_dot));
            }
            const float score = warp_sum_f32(part_dot);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new), w = __expf(score - m_new);
            l_run = l_run * alpha + w; m_run = m_new;
            #pragma unroll
            for (int e = 0; e < N_IT; ++e) {
                const float2 vv = __half22float2(__ldg(&vp2[lane + e * 32]));
                o_reg[e].x = fmaf(w, vv.x, o_reg[e].x * alpha);
                o_reg[e].y = fmaf(w, vv.y, o_reg[e].y * alpha);
            }
        }
        if (lane == 0) { dst[0] = m_run; dst[1] = l_run; }
        float2* dst_o2 = reinterpret_cast<float2*>(dst + 4);
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) dst_o2[lane + e * 32] = o_reg[e];
    } else {
        constexpr int HD4 = HD / 4;
        constexpr int NB = HD / 32;
        constexpr int N_IT = HD4 / 32;
        const int blk_lane = lane >> 3;
        const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t(ti) * size_t(n_head) + size_t(h)) * size_t(HD));
        const char4* kg4 = reinterpret_cast<const char4*>(k_ptrs_q8[sidx] + size_t(g) * size_t(n_ctx) * size_t(HD));
        const char4* vg4 = reinterpret_cast<const char4*>(v_ptrs_q8[sidx] + size_t(g) * size_t(n_ctx) * size_t(HD));
        const __half* ksb_g = (MODE == 1 || MODE == 2) ? (ks_ptrs_b32[sidx] + size_t(g) * size_t(n_ctx) * size_t(NB)) : nullptr;
        const __half* vsb_g = (MODE == 1) ? (vs_ptrs_b32[sidx] + size_t(g) * size_t(n_ctx) * size_t(NB)) : nullptr;
        const float* ksf_g = (MODE == 3) ? (ks_ptrs_f32[sidx] + size_t(g) * size_t(n_ctx)) : nullptr;
        const float* vsf_g = (MODE == 2 || MODE == 3) ? (vs_ptrs_f32[sidx] + size_t(g) * size_t(n_ctx)) : nullptr;
        float4 q_reg[N_IT], o_reg[N_IT];
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) { q_reg[e] = qh4[lane + e * 32]; o_reg[e] = make_float4(0.f, 0.f, 0.f, 0.f); }
        for (int p = ps; p < pe; ++p) {
            const int ps_i = (p >= n_ctx) ? (p % n_ctx) : p;
            const char4* kp4 = kg4 + size_t(ps_i) * size_t(HD4);
            const char4* vp4 = vg4 + size_t(ps_i) * size_t(HD4);
            float part_dot = 0.f;
            #pragma unroll
            for (int e = 0; e < N_IT; ++e) {
                const char4 kc = __ldg(&kp4[lane + e * 32]);
                const float d = fmaf(q_reg[e].x, float(kc.x),
                                fmaf(q_reg[e].y, float(kc.y),
                                fmaf(q_reg[e].z, float(kc.z), q_reg[e].w * float(kc.w))));
                if constexpr (MODE == 1 || MODE == 2) {
                    part_dot = fmaf(d, __half2float(__ldg(&ksb_g[size_t(ps_i) * size_t(NB) + e * 4 + blk_lane])), part_dot);
                } else {
                    part_dot += d;
                }
            }
            const float score = (MODE == 3) ? (warp_sum_f32(part_dot) * __ldg(&ksf_g[ps_i])) : warp_sum_f32(part_dot);
            const float m_new = fmaxf(m_run, score);
            const float alpha = __expf(m_run - m_new), w = __expf(score - m_new);
            l_run = l_run * alpha + w; m_run = m_new;
            const float wvf = (MODE == 2 || MODE == 3) ? (w * __ldg(&vsf_g[ps_i])) : w;
            #pragma unroll
            for (int e = 0; e < N_IT; ++e) {
                const char4 vc = __ldg(&vp4[lane + e * 32]);
                const float wv = (MODE == 1) ? (w * __half2float(__ldg(&vsb_g[size_t(ps_i) * size_t(NB) + e * 4 + blk_lane]))) : wvf;
                o_reg[e].x = fmaf(wv, float(vc.x), o_reg[e].x * alpha);
                o_reg[e].y = fmaf(wv, float(vc.y), o_reg[e].y * alpha);
                o_reg[e].z = fmaf(wv, float(vc.z), o_reg[e].z * alpha);
                o_reg[e].w = fmaf(wv, float(vc.w), o_reg[e].w * alpha);
            }
        }
        if (lane == 0) { dst[0] = m_run; dst[1] = l_run; }
        float4* dst_o4 = reinterpret_cast<float4*>(dst + 4);
        #pragma unroll
        for (int e = 0; e < N_IT; ++e) dst_o4[lane + e * 32] = o_reg[e];
    }
}

// ─── Full Forward Graph Emission ────────────────────────────────────────────

void emit_forward_ops(GemmaCuda& g, const uint32_t* d_tokens, int m, int logit_m, bool apply_softcap, bool do_argmax, bool batch_slots = false) {
    const int dm = g.d_model;
    const float emb_scale = std::sqrt(float(dm));
    const bool prof = (std::getenv("MISFIT_CUDA_PROF") != nullptr && std::getenv("MISFIT_CUDA_PROF")[0] == '1') && !(m == 1 && g.use_graphs);
    cudaEvent_t ev[10];
    float t_emb = 0, t_norm = 0, t_qkv = 0, t_qkvp = 0, t_attn = 0, t_wo = 0, t_gu = 0, t_wd = 0, t_head = 0, t_misc = 0;
    auto mark = [&](int idx) { if (prof) cudaEventRecord(ev[idx], g.stream); };
    auto acc = [&](int a, int b, float& dst) {
        if (!prof) return;
        cudaEventSynchronize(ev[b]);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev[a], ev[b]);
        dst += ms;
    };
    if (prof) { for (int i = 0; i < 10; ++i) cudaEventCreate(&ev[i]); }

    mark(0);
    gemma_embed_q8_kernel<<<dim3(dm >> 5, m, 1), dim3(32, 1, 1), 0, g.stream>>>(
        g.d_embd_q8, d_tokens, g.d_x, dm, emb_scale);
    mark(1); acc(0, 1, t_emb);

    if (m >= 1 && m <= 8 && !g.debug_no_fuse && (m == 1 || logit_m == m || logit_m == 1)) {
        // Fused m=1..8 decode/speculative-verify path:
        //   - Collapses ~1,100 launches down to ~290 (single CUDA Graph per m!)
        //   - m=1 uses u4 2-word dp4a GEMV; m=2..8 uses zero-smem warp-level mma.m16n8k32 (~400-447 GB/s!)
        auto mk_job = [&](const Fitq2MatGpu& mat, float* dst, int start) -> MultiMatJob {
            int nts = mat.rows_n >> 4;
            return MultiMatJob{ mat.d_tiles, mat.d_srow, dst, start + nts, start, mat.code_idx, mat.w_words, mat.centre_x2, 0.5f * mat.unit, mat.repacked_tc };
        };
        auto mk_epi = [&](const Fitq2MatGpu& mat, float* dst, int start) -> MultiEpiJob {
            int ng = mat.rows_n >> 7;
            return MultiEpiJob{ dst, mat.d_svh_bits, mat.d_svh_zero, start, start + ng, mat.rot_out };
        };
        auto run_gemv_no_epi_sk = [&](const Fitq2MatGpu& mat, float* dst, float* dst_sk) -> int {
            const int nt_count = mat.rows_n >> 4;
            const float hu = 0.5f * mat.unit;
            if (m == 1) {
                const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
                if (mat.repacked_tc && (mat.code_idx == 8 || mat.code_idx == 14)) {
                    dim3 ggrid(nt_count, 1, 1);
                    if (mat.code_idx == 14) gemma_fitq2_gemv_tc_kernel<true><<<ggrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
                    else gemma_fitq2_gemv_tc_kernel<false><<<ggrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
                    return 0;
                }
                switch (mat.code_idx) {
                    case 6:  gemma_fitq2_gemv_t_kernel<6, 16, 4><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    case 7:  gemma_fitq2_gemv_t_kernel<7, 20, 2><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    case 8:  gemma_fitq2_gemv_t_kernel<8, 24, 2><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    case 9:  gemma_fitq2_gemv_t_kernel<9, 28, 3><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    case 10: gemma_fitq2_gemv_t_kernel<10, 32, 2><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    case 11: gemma_fitq2_gemv_t_kernel<11, 36, 2><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    case 12: gemma_fitq2_gemv_t_kernel<12, 40, 2><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    case 13: gemma_fitq2_gemv_t_kernel<13, 44, 2><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    case 14: gemma_fitq2_gemv_t_kernel<14, 48, 2><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    case 15: gemma_fitq2_gemv_t_kernel<15, 64, 2><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
                    default: gemma_fitq2_gemv_gen_kernel<<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.code_idx, mat.cols_k, mat.w_words, mat.centre_x2, hu); break;
                }
                return 0;
            }
            const auto* a8u = reinterpret_cast<const uint32_t*>(g.d_a8);
            if (mat.repacked_tc && (mat.code_idx == 8 || mat.code_idx == 14)) {
                const bool can_sk = (dst_sk != nullptr) && g.use_m8_sk2 && (g.d_model <= 4096) && (mat.rows_n <= 4096) && (mat.cols_k >= 4096);
                if (can_sk && mat.code_idx == 14 && (mat.cols_k >> 7) >= 4) {
                    gemma_fitq2_mma_m8_tc_sk_kernel<true, 4><<<dim3(nt_count, 4, 1), 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
                    return 3;
                } else if (can_sk && (mat.cols_k >> 7) >= 2) {
                    if (mat.code_idx == 14) gemma_fitq2_mma_m8_tc_sk_kernel<true, 2><<<dim3(nt_count, 2, 1), 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
                    else gemma_fitq2_mma_m8_tc_sk_kernel<false, 2><<<dim3(nt_count, 2, 1), 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
                    return 1;
                }
                if (mat.code_idx == 14) gemma_fitq2_mma_m8_tc_sk_kernel<true, 1><<<dim3(nt_count, 1, 1), 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, nullptr, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
                else gemma_fitq2_mma_m8_tc_sk_kernel<false, 1><<<dim3(nt_count, 1, 1), 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, nullptr, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu);
                return 0;
            }
            const bool do_sk2 = (dst_sk != nullptr) && g.use_m8_sk2 && (g.d_model <= 4096) &&
                                (mat.rows_n <= 4096) && (mat.cols_k >= 4096) && ((mat.cols_k >> 7) >= 2) &&
                                (mat.code_idx >= 6 && mat.code_idx <= 15);
            if (do_sk2) {
                dim3 sgrid(nt_count, 2, 1);
                switch (mat.code_idx) {
                    case 6:  gemma_fitq2_mma_m8_sk2_kernel<6, 16><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    case 7:  gemma_fitq2_mma_m8_sk2_kernel<7, 20><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    case 8:  gemma_fitq2_mma_m8_sk2_kernel<8, 24><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    case 9:  gemma_fitq2_mma_m8_sk2_kernel<9, 28><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    case 10: gemma_fitq2_mma_m8_sk2_kernel<10, 32><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    case 11: gemma_fitq2_mma_m8_sk2_kernel<11, 36><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    case 12: gemma_fitq2_mma_m8_sk2_kernel<12, 40><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    case 13: gemma_fitq2_mma_m8_sk2_kernel<13, 44><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    case 14: gemma_fitq2_mma_m8_sk2_kernel<14, 48><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    case 15: gemma_fitq2_mma_m8_sk2_kernel<15, 64><<<sgrid, 32, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, dst_sk, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                    default: break;
                }
                return 1;
            }
            dim3 mgrid((nt_count + 1) >> 1, 1, 1);
            switch (mat.code_idx) {
                case 6:  gemma_fitq2_mma_m8_kernel<6, 16, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                case 7:  gemma_fitq2_mma_m8_kernel<7, 20, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                case 8:  gemma_fitq2_mma_m8_kernel<8, 24, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                case 9:  gemma_fitq2_mma_m8_kernel<9, 28, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                case 10: gemma_fitq2_mma_m8_kernel<10, 32, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                case 11: gemma_fitq2_mma_m8_kernel<11, 36, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                case 12: gemma_fitq2_mma_m8_kernel<12, 40, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                case 13: gemma_fitq2_mma_m8_kernel<13, 44, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                case 14: gemma_fitq2_mma_m8_kernel<14, 48, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                case 15: gemma_fitq2_mma_m8_kernel<15, 64, 2><<<mgrid, 64, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8u, g.d_sx, g.d_sum_a, dst, m, mat.rows_n, mat.cols_k, mat.centre_x2, hu); break;
                default: gemma_fitq2_gemm_gen_kernel<<<dim3(nt_count, (m + 7) >> 3, 1), 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, reinterpret_cast<const uint4*>(g.d_a8), g.d_sx, g.d_sum_a, dst, mat.code_idx, m, mat.rows_n, mat.cols_k, mat.w_words, mat.centre_x2, hu); break;
            }
            return 0;
        };
        auto run_gemv_no_epi = [&](const Fitq2MatGpu& mat, float* dst) {
            (void)run_gemv_no_epi_sk(mat, dst, nullptr);
        };
        auto run_gemv_only = [&](const Fitq2MatGpu& mat, float* dst) {
            run_gemv_no_epi(mat, dst);
            if (mat.rot_out == 128 || mat.d_svh_bits != nullptr || mat.d_svh_zero != nullptr) {
                fitq2_epilogue_warp_h128_kernel<<<dim3(((mat.rows_n >> 7) + 3) >> 2, m, 1), 128, 0, g.stream>>>(
                    dst, mat.d_svh_bits, mat.d_svh_zero, mat.rows_n, mat.rot_out);
            }
        };

        int prev_wd_extra_sk = 0;
        for (int l = 0; l < g.n_layer; ++l) {
            const LayerGpu& ly = g.layers[l];
            const int hd = ly.swa ? g.hd_swa : g.hd_full;
            const int nkv = ly.swa ? g.kv_swa : g.kv_full;
            const int n_rot = ly.swa ? g.n_rot_swa : g.n_rot_full;
            const int window = ly.swa ? g.window : 0;
            const bool need_qkv_xn = !(ly.qk_share_suh && (!ly.has_v || ly.qv_share_suh));
            const bool need_gu_xn = !ly.gu_share_suh;

            // Layer 0: rmsnorm + prep_a8; Layer l>0: already fused into previous layer's post_ffw_add_scale!
            mark(0);
            if (l == 0) {
                launch_rmsnorm_prep_m(g, g.d_x, ly.d_attn_norm, need_qkv_xn ? g.d_xn : nullptr, ly.wq, m);
            } else {
                const LayerGpu& prev = g.layers[l - 1];
                launch_post_add_next_norm_prep_m(g, g.d_x, g.d_dall, prev_wd_extra_sk ? g.d_sk1 : nullptr, prev_wd_extra_sk, &prev.wd, prev.d_post_ffw, prev.layer_scale,
                    ly.d_attn_norm, need_qkv_xn ? g.d_xn : nullptr, ly.wq, m);
            }
            mark(1); acc(0, 1, t_norm);

            // Q + K (+ V) fused multi-matrix launch when sharing suh!
            if (!need_qkv_xn) {
                MultiMatJob jq = mk_job(ly.wq, g.d_q, 0);
                MultiMatJob jk = mk_job(ly.wk, g.d_k, jq.nt_end);
                MultiMatJob jv = ly.has_v ? mk_job(ly.wv, g.d_v, jk.nt_end) : jk;
                const int total_nt = ly.has_v ? jv.nt_end : jk.nt_end;
                if (m == 1) {
                    const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
                    gemma_fitq2_multi3_gemv_kernel<<<total_nt, 128, 0, g.stream>>>(jq, jk, jv, ly.has_v, a8, g.d_sx, g.d_sum_a, dm);
                } else {
                    const auto* a8u = reinterpret_cast<const uint32_t*>(g.d_a8);
                    gemma_fitq2_multi3_mma_m8_kernel<<<(total_nt + 1) >> 1, 64, 0, g.stream>>>(jq, jk, jv, ly.has_v, a8u, g.d_sx, g.d_sum_a, m, dm);
                }
                MultiEpiJob eq = mk_epi(ly.wq, g.d_q, 0);
                MultiEpiJob ek = mk_epi(ly.wk, g.d_k, eq.grp_end);
                MultiEpiJob evj = ly.has_v ? mk_epi(ly.wv, g.d_v, ek.grp_end) : ek;
                const int total_grp = ly.has_v ? evj.grp_end : ek.grp_end;
                fitq2_multi3_epilogue_warp_h128_kernel<<<dim3((total_grp + 3) >> 2, m, 1), 128, 0, g.stream>>>(eq, ek, evj, ly.has_v);
            } else {
                run_gemv_only(ly.wq, g.d_q);
                launch_fitq2_mat(g, ly.wk, g.d_xn, g.d_k, m, false, nullptr);
                if (ly.has_v) launch_fitq2_mat(g, ly.wv, g.d_xn, g.d_v, m, false, nullptr);
            }
            mark(2); acc(1, 2, t_qkv);

            if (batch_slots) {
                const size_t qsm = size_t(hd) * sizeof(float);
                const dim3 pg(g.n_head + nkv, m, 1);
                const dim3 sg(g.n_head, FA_SPLITS, m);
                if (!g.use_q8_kv) {
                    gemma_qkv_prep_kv_batch_kernel<0><<<pg, 128, qsm, g.stream>>>(
                        g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                        ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                        ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
                    if (hd == 256) gemma_flash_decode_split_batch_kernel<256, 0><<<sg, 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_attn_part, g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                    else gemma_flash_decode_split_batch_kernel<512, 0><<<sg, 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_attn_part, g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                } else if (g.q8_b32 == 2) {
                    gemma_qkv_prep_kv_batch_kernel<2><<<pg, 128, qsm, g.stream>>>(
                        g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                        ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                        ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, hd, n_rot, ly.kv_cap, g.eps);
                    if (hd == 256) gemma_flash_decode_split_batch_kernel<256, 2><<<sg, 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_attn_part, g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, g.max_hd, ly.kv_cap, window);
                    else gemma_flash_decode_split_batch_kernel<512, 2><<<sg, 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_attn_part, g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, g.max_hd, ly.kv_cap, window);
                } else if (g.q8_b32 == 1) {
                    gemma_qkv_prep_kv_batch_kernel<1><<<pg, 128, qsm, g.stream>>>(
                        g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                        ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                        ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
                    if (hd == 256) gemma_flash_decode_split_batch_kernel<256, 1><<<sg, 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_attn_part, g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                    else gemma_flash_decode_split_batch_kernel<512, 1><<<sg, 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_attn_part, g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                } else {
                    gemma_qkv_prep_kv_batch_kernel<3><<<pg, 128, qsm, g.stream>>>(
                        g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                        ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                        ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
                    if (hd == 256) gemma_flash_decode_split_batch_kernel<256, 3><<<sg, 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_attn_part, g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                    else gemma_flash_decode_split_batch_kernel<512, 3><<<sg, 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_ptrs_f16, ly.d_v_ptrs_f16, ly.d_k_ptrs_q8, ly.d_v_ptrs_q8,
                        ly.d_ks_ptrs_b32, ly.d_vs_ptrs_b32, ly.d_ks_ptrs_f32, ly.d_vs_ptrs_f32,
                        g.d_attn_part, g.d_slot_arr, g.d_pos_arr, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                }
            } else if (g.use_q8_kv && g.q8_b32 == 2) {
                gemma_qkv_prep_kv_q8_kb32_kernel<<<dim3(g.n_head + nkv, m, 1), 128, size_t(hd) * sizeof(float), g.stream>>>(
                    g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                    ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                    ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale,
                    g.d_pos_in, g.n_head, nkv, hd, n_rot, ly.kv_cap, g.eps);
                mark(3); acc(2, 3, t_qkvp);
                if (hd == 256) {
                    gemma_flash_decode_split_q8_kb32_kernel<256><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale,
                        g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, ly.kv_cap, window);
                } else {
                    gemma_flash_decode_split_q8_kb32_kernel<512><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale,
                        g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, ly.kv_cap, window);
                }
            } else if (g.use_q8_kv && g.q8_b32 == 1) {
                gemma_qkv_prep_kv_q8_b32_kernel<<<dim3(g.n_head + nkv, m, 1), 128, size_t(hd) * sizeof(float), g.stream>>>(
                    g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                    ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                    ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale_b32,
                    g.d_pos_in, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
                mark(3); acc(2, 3, t_qkvp);
                if (hd == 256) {
                    gemma_flash_decode_split_q8_b32_kernel<256><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale_b32,
                        g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                } else {
                    gemma_flash_decode_split_q8_b32_kernel<512><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale_b32,
                        g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                }
            } else if (g.use_q8_kv) {
                gemma_qkv_prep_kv_q8_kernel<<<dim3(g.n_head + nkv, m, 1), 128, size_t(hd) * sizeof(float), g.stream>>>(
                    g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                    ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                    ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale, ly.d_v_scale,
                    g.d_pos_in, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
                mark(3); acc(2, 3, t_qkvp);
                if (hd == 256) {
                    gemma_flash_decode_split_q8_kernel<256><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale, ly.d_v_scale,
                        g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                } else {
                    gemma_flash_decode_split_q8_kernel<512><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale, ly.d_v_scale,
                        g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                }
            } else {
                gemma_qkv_prep_kv_kernel<<<dim3(g.n_head + nkv, m, 1), 128, size_t(hd) * sizeof(float), g.stream>>>(
                    g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                    ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                    ly.d_k_cache, ly.d_v_cache, g.d_pos_in, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
                mark(3); acc(2, 3, t_qkvp);
                gemma_flash_decode_split_kernel<<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                    g.d_q, ly.d_k_cache, ly.d_v_cache, g.d_attn_part, g.d_pos_in,
                    g.n_head, nkv, hd, g.max_hd, g.n_ctx, window);
            }
            gemma_flash_decode_combine_kernel<<<dim3(g.n_head, m, 1), 128, 0, g.stream>>>(
                g.d_attn_part, g.d_att, hd, g.max_hd);
            mark(4); acc(3, 4, t_attn);

            // WO: prep_a8 + GEMV/MMA (epilogue fused into next post_add_next_norm_prep_m!)
            int wo_extra_sk = 0;
            {
                const int nb_wo = ly.wo.cols_k >> 7;
                fitq2_prep_a8_h128_kernel<<<dim3((nb_wo + 3) >> 2, m, 1), 128, 0, g.stream>>>(
                    g.d_att, ly.wo.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a, ly.wo.cols_k, ly.wo.rot_in, nb_wo);
                wo_extra_sk = run_gemv_no_epi_sk(ly.wo, g.d_out, g.d_sk1);
            }
            mark(5); acc(4, 5, t_wo);

            // Fused wo_epilogue + post_attn_norm_add + ffn_norm + prep_a8!
            mark(6);
            launch_post_add_next_norm_prep_m(g, g.d_x, g.d_out, wo_extra_sk ? g.d_sk1 : nullptr, wo_extra_sk, &ly.wo, ly.d_post_attn, 1.0f,
                ly.d_ffn_norm, need_gu_xn ? g.d_xn : nullptr, ly.wg, m);
            mark(7); acc(6, 7, t_norm);

            // Gate + Up fused multi-matrix launch (epilogue fused directly into GeGLU+prep_a8 below!)
            if (!need_gu_xn) {
                MultiMatJob jg = mk_job(ly.wg, g.d_gate, 0);
                MultiMatJob ju = mk_job(ly.wu, g.d_up, jg.nt_end);
                if (m == 1) {
                    const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
                    gemma_fitq2_multi3_gemv_kernel<<<ju.nt_end, 128, 0, g.stream>>>(jg, ju, ju, 0, a8, g.d_sx, g.d_sum_a, dm);
                } else {
                    const auto* a8u = reinterpret_cast<const uint32_t*>(g.d_a8);
                    gemma_fitq2_multi3_mma_m8_kernel<<<(ju.nt_end + 1) >> 1, 64, 0, g.stream>>>(jg, ju, ju, 0, a8u, g.d_sx, g.d_sum_a, m, dm);
                }
            } else {
                run_gemv_no_epi(ly.wg, g.d_gate);
                const int nb_u = ly.wu.cols_k >> 7;
                fitq2_prep_a8_h128_kernel<<<dim3((nb_u + 3) >> 2, m, 1), 128, 0, g.stream>>>(
                    g.d_xn, ly.wu.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a, ly.wu.cols_k, ly.wu.rot_in, nb_u);
                run_gemv_no_epi(ly.wu, g.d_up);
            }
            mark(8); acc(7, 8, t_gu);

            // Down: fused gate/up epilogue + GeGLU + suh + H128 + A8 prep -> Down GEMV/MMA (epilogue fused into next norm!)
            {
                const int nb_wd = ly.wd.cols_k >> 7;
                gemma_geglu_epi_prep_a8_h128_kernel<<<dim3((nb_wd + 3) >> 2, m, 1), 128, 0, g.stream>>>(
                    g.d_gate, g.d_up,
                    ly.wg.d_svh_bits, ly.wg.d_svh_zero, ly.wg.rot_out,
                    ly.wu.d_svh_bits, ly.wu.d_svh_zero, ly.wu.rot_out,
                    ly.wd.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a, ly.wd.cols_k, ly.wd.rot_in, nb_wd);
                prev_wd_extra_sk = run_gemv_no_epi_sk(ly.wd, g.d_dall, g.d_sk1);
            }
            mark(9); acc(8, 9, t_wd);
        }

        // Final layer fused down_epilogue + post_ffw_norm_add_scale + out_norm + head prep_a8!
        const LayerGpu& last_ly = g.layers[g.n_layer - 1];
        const bool rq_on = !batch_slots && m == 1 && do_argmax && g.use_rabitq && g.rabitq.d_code1_soa != nullptr;
        mark(0);
        launch_post_add_next_norm_prep_m(g, g.d_x, g.d_dall, prev_wd_extra_sk ? g.d_sk1 : nullptr, prev_wd_extra_sk, &last_ly.wd, last_ly.d_post_ffw, last_ly.layer_scale,
            g.d_out_norm, (rq_on || g.draft.loaded) ? g.d_xn : nullptr, g.w_head, m);
        mark(1); acc(0, 1, t_norm);
        if (rq_on) {
            using namespace rabitq_cu;
            const auto& rq = g.rabitq;
            const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
            const float hu = 0.5f * g.w_head.unit;
            const size_t prep_sm = size_t(2 * rq.dm + rq.rank) * sizeof(float);
            rabitq_prep_query_kernel<<<1, 256, prep_sm, g.stream>>>(
                g.d_xn, rq.d_u, rq.d_rot_s1, rq.d_rot_s2, rq.d_rot_perm,
                rq.d_q_xpar, rq.d_q_scalars, rq.d_q_planes, rq.dm, rq.rank);
            const size_t s1_sm = size_t(4 * rq.n_words) * sizeof(uint32_t) + size_t(rq.rank) * sizeof(float);
            rabitq_stage1_soa_kernel<<<rq.n_grp, RQ_GRP, s1_sm, g.stream>>>(
                rq.d_code1_soa, rq.d_p_q8, rq.d_e_pq, rq.d_popcnt1, rq.d_scale1, rq.d_sigma1, rq.d_norm_perp,
                rq.d_q_xpar, rq.d_q_scalars, rq.d_q_planes, rq.d_grp_est, rq.d_grp_ub,
                rq.dm, rq.rank, rq.n_words, rq.p_rb, rq.z_thresh, rq.exact_mode);
            rabitq_select_seeds_kernel<<<1, 256, 0, g.stream>>>(rq.d_grp_est, rq.n_grp, rq.d_seed_grp);
            auto eval_grps = [&](const int32_t* ids, const int32_t* cnt_opt, int max_g, float* ov, int32_t* ot) {
                switch (g.w_head.code_idx) {
                    case 6:  rabitq_eval_exact_groups_kernel<6, 16><<<max_g, 128, 0, g.stream>>>(ids, cnt_opt, max_g, g.w_head.d_tiles, g.w_head.d_srow, g.w_head.d_svh_bits, g.w_head.d_svh_zero, a8, g.d_sx, g.d_sum_a, g.w_head.cols_k, g.w_head.centre_x2, hu, g.w_head.rot_out, ov, ot); break;
                    case 8:  rabitq_eval_exact_groups_kernel<8, 24><<<max_g, 128, 0, g.stream>>>(ids, cnt_opt, max_g, g.w_head.d_tiles, g.w_head.d_srow, g.w_head.d_svh_bits, g.w_head.d_svh_zero, a8, g.d_sx, g.d_sum_a, g.w_head.cols_k, g.w_head.centre_x2, hu, g.w_head.rot_out, ov, ot); break;
                    case 10: rabitq_eval_exact_groups_kernel<10, 32><<<max_g, 128, 0, g.stream>>>(ids, cnt_opt, max_g, g.w_head.d_tiles, g.w_head.d_srow, g.w_head.d_svh_bits, g.w_head.d_svh_zero, a8, g.d_sx, g.d_sum_a, g.w_head.cols_k, g.w_head.centre_x2, hu, g.w_head.rot_out, ov, ot); break;
                    case 12: rabitq_eval_exact_groups_kernel<12, 40><<<max_g, 128, 0, g.stream>>>(ids, cnt_opt, max_g, g.w_head.d_tiles, g.w_head.d_srow, g.w_head.d_svh_bits, g.w_head.d_svh_zero, a8, g.d_sx, g.d_sum_a, g.w_head.cols_k, g.w_head.centre_x2, hu, g.w_head.rot_out, ov, ot); break;
                    case 14: rabitq_eval_exact_groups_kernel<14, 48><<<max_g, 128, 0, g.stream>>>(ids, cnt_opt, max_g, g.w_head.d_tiles, g.w_head.d_srow, g.w_head.d_svh_bits, g.w_head.d_svh_zero, a8, g.d_sx, g.d_sum_a, g.w_head.cols_k, g.w_head.centre_x2, hu, g.w_head.rot_out, ov, ot); break;
                    default: rabitq_eval_exact_groups_kernel<14, 48><<<max_g, 128, 0, g.stream>>>(ids, cnt_opt, max_g, g.w_head.d_tiles, g.w_head.d_srow, g.w_head.d_svh_bits, g.w_head.d_svh_zero, a8, g.d_sx, g.d_sum_a, g.w_head.cols_k, g.w_head.centre_x2, hu, g.w_head.rot_out, ov, ot); break;
                }
            };
            eval_grps(rq.d_seed_grp, nullptr, RQ_SEEDS, rq.d_seed_val, rq.d_seed_tok);
            rabitq_reduce_seeds_collect_surv_kernel<<<1, 256, 0, g.stream>>>(
                rq.d_seed_val, rq.d_seed_tok, rq.d_seed_grp, rq.d_grp_ub, rq.n_grp,
                rq.d_L_val, rq.d_L_tok, rq.d_surv_grp, rq.d_surv_cnt, rq.d_overflow);
            eval_grps(rq.d_surv_grp, rq.d_surv_cnt, RQ_MAX_SURV, rq.d_surv_val, rq.d_surv_tok);
            rabitq_final_reduce_kernel<<<1, 32, 0, g.stream>>>(
                rq.d_L_val, rq.d_L_tok, rq.d_surv_val, rq.d_surv_tok, rq.d_surv_cnt, g.d_argmax_out, g.d_argmax_val);
            mark(2); acc(1, 2, t_head);
            mark(3); acc(2, 3, t_misc);
            if (prof) {
                const float tot = t_emb + t_norm + t_qkv + t_qkvp + t_attn + t_wo + t_gu + t_wd + t_head + t_misc;
                std::fprintf(stderr,
                    "PROF(m=1,RABITQ): total=%.2fms | emb=%.2f norm=%.2f qkv=%.2f qkvp=%.2f attn=%.2f wo=%.2f gate+up=%.2f down=%.2f head=%.2f misc=%.2f\n",
                    tot, t_emb, t_norm, t_qkv, t_qkvp, t_attn, t_wo, t_gu, t_wd, t_head, t_misc);
                for (int i = 0; i < 10; ++i) cudaEventDestroy(ev[i]);
            }
            return;
        }
        // Head GEMV + epilogue (already prepped!)
        run_gemv_only(g.w_head, g.d_logits);
        mark(2); acc(1, 2, t_head);
    } else {
        const bool use_lt = g.lt_ctx.available && g.d_w_s8 != nullptr && g.d_c32_a != nullptr && m >= 64 &&
                            g.d_model <= 12288 && g.max_qd <= 16384 && g.n_ff <= 24576;
        auto lt_prep_a8 = [&](const float* d_in, const Fitq2MatGpu& mat) {
            const int sm = mat.cols_k * int(sizeof(float));
            if (sm > g.lt_prep_smem_max) {
                cudaFuncSetAttribute(fitq2_prefill_cu::fitq2_prep_a8_row_h128_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
                g.lt_prep_smem_max = sm;
            }
            fitq2_prefill_cu::fitq2_prep_a8_row_h128_kernel<<<m, 256, size_t(sm), g.stream>>>(
                d_in, mat.d_suh_bits, g.d_a8, g.d_sx_row, g.d_sa_row, mat.cols_k, mat.rot_in);
        };
        auto lt_mat_c32 = [&](const Fitq2MatGpu& mat, int32_t* d_c32) {
            if (mat.repacked_tc) {
                fitq2_prefill_cu::launch_deq_s8_tc(mat.d_tiles, g.d_w_s8, mat.code_idx,
                                                   mat.rows_n, mat.cols_k, g.stream);
            } else {
                fitq2_prefill_cu::launch_deq_s8(mat.d_tiles, g.d_w_s8, mat.code_idx, mat.w_words,
                                                mat.rows_n, mat.cols_k, g.stream);
            }
            const bool ok_lt = g.lt_ctx.gemm_s8(g.d_w_s8, g.d_a8, d_c32, m, mat.rows_n, mat.cols_k, g.stream);
            if (!ok_lt) {
                std::fprintf(stderr, "gemma-cuda: cublasLt failed on (%d,%d,%d)\n", m, mat.rows_n, mat.cols_k);
            }
        };
        auto lt_epi_s = [&](const Fitq2MatGpu& mat, const int32_t* d_c32, int ld_c32, int col_off, float* d_out) {
            dim3 egrid(((mat.rows_n >> 7) + 3) >> 2, m, 1);
            fitq2_prefill_cu::fitq2_c32_epi_h128_kernel<<<egrid, 128, 0, g.stream>>>(
                d_c32, mat.d_srow, g.d_sx_row, g.d_sa_row,
                mat.d_svh_bits, mat.d_svh_zero, d_out,
                mat.rows_n, ld_c32, col_off, 256 - mat.centre_x2, 0.5f * mat.unit, mat.rot_out);
        };
        auto lt_epi = [&](const Fitq2MatGpu& mat, const int32_t* d_c32, float* d_out) {
            lt_epi_s(mat, d_c32, mat.rows_n, 0, d_out);
        };
        auto lt_mat_full = [&](const Fitq2MatGpu& mat, const float* d_in, float* d_out, bool skip_prep) {
            if (!skip_prep) lt_prep_a8(d_in, mat);
            lt_mat_c32(mat, g.d_c32_a);
            lt_epi(mat, g.d_c32_a, d_out);
        };

        const bool use_lt_fuse = use_lt && g.use_lt_fuse && ((dm & 127) == 0) && ((dm >> 7) <= 32);
        bool lt_a8_ready = false;

        for (int l = 0; l < g.n_layer; ++l) {
            const LayerGpu& ly = g.layers[l];
            const int hd = ly.swa ? g.hd_swa : g.hd_full;
            const int nkv = ly.swa ? g.kv_swa : g.kv_full;
            const int n_rot = ly.swa ? g.n_rot_swa : g.n_rot_full;
            const int window = ly.swa ? g.window : 0;

            // 1. Attention
            mark(0);
            if (!lt_a8_ready) {
                if (use_lt_fuse) {
                    const bool share_qk = ly.qk_share_suh != 0;
                    const bool share_qv = (!ly.has_v) || (ly.qv_share_suh != 0);
                    const bool need_qkv_xn = !(share_qk && share_qv);
                    fitq2_prefill_cu::fitq2_rmsnorm_prep_a8_row_reg_kernel<<<m, 1024, 0, g.stream>>>(
                        g.d_x, ly.d_attn_norm, need_qkv_xn ? g.d_xn : nullptr,
                        ly.wq.d_suh_bits, g.d_a8, g.d_sx_row, g.d_sa_row, dm >> 7, dm, g.eps, ly.wq.rot_in);
                    lt_a8_ready = true;
                } else {
                    gemma_rmsnorm_kernel<<<m, 256, 0, g.stream>>>(g.d_x, ly.d_attn_norm, g.d_xn, dm, g.eps);
                }
            }
            mark(1); acc(0, 1, t_norm);
            if (use_lt) {
                const bool share_qk = ly.qk_share_suh != 0;
                const bool share_qv = (!ly.has_v) || (ly.qv_share_suh != 0);
                // Stack wk + wv into one 4096x3840 cublasLt call (171 TOP/s vs 96 TOP/s separately!)
                const bool stack_kv = ly.has_v && share_qk && share_qv &&
                    ly.wk.cols_k == ly.wv.cols_k &&
                    size_t(ly.wk.rows_n + ly.wv.rows_n) * size_t(ly.wk.cols_k) <= g.w_s8_bytes &&
                    (ly.wk.rows_n + ly.wv.rows_n) <= g.max_n_lt;
                lt_mat_full(ly.wq, g.d_xn, g.d_q, lt_a8_ready);
                lt_a8_ready = false;
                if (stack_kv) {
                    const int nk = ly.wk.rows_n, nv = ly.wv.rows_n, k = ly.wk.cols_k;
                    if (ly.wk.repacked_tc) fitq2_prefill_cu::launch_deq_s8_tc(ly.wk.d_tiles, g.d_w_s8, ly.wk.code_idx, nk, k, g.stream);
                    else fitq2_prefill_cu::launch_deq_s8(ly.wk.d_tiles, g.d_w_s8, ly.wk.code_idx, ly.wk.w_words, nk, k, g.stream);
                    if (ly.wv.repacked_tc) fitq2_prefill_cu::launch_deq_s8_tc(ly.wv.d_tiles, g.d_w_s8 + size_t(nk) * size_t(k), ly.wv.code_idx, nv, k, g.stream);
                    else fitq2_prefill_cu::launch_deq_s8(ly.wv.d_tiles, g.d_w_s8 + size_t(nk) * size_t(k), ly.wv.code_idx, ly.wv.w_words, nv, k, g.stream);
                    g.lt_ctx.gemm_s8(g.d_w_s8, g.d_a8, g.d_c32_a, m, nk + nv, k, g.stream);
                    lt_epi_s(ly.wk, g.d_c32_a, nk + nv, 0, g.d_k);
                    lt_epi_s(ly.wv, g.d_c32_a, nk + nv, nk, g.d_v);
                } else {
                    lt_mat_full(ly.wk, g.d_xn, g.d_k, share_qk);
                    if (ly.has_v) lt_mat_full(ly.wv, g.d_xn, g.d_v, share_qk && share_qv);
                }
            } else {
                launch_fitq2_mat(g, ly.wq, g.d_xn, g.d_q, m, false, nullptr);
                launch_fitq2_mat(g, ly.wk, g.d_xn, g.d_k, m, false, nullptr);
                if (ly.has_v) {
                    launch_fitq2_mat(g, ly.wv, g.d_xn, g.d_v, m, false, nullptr);
                }
            }
            mark(2); acc(1, 2, t_qkv);
            if (g.use_q8_kv && g.q8_b32 == 2) {
                gemma_qkv_prep_kv_q8_kb32_kernel<<<dim3(g.n_head + nkv, m, 1), 128, size_t(hd) * sizeof(float), g.stream>>>(
                    g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                    ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                    ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale,
                    g.d_pos_in, g.n_head, nkv, hd, n_rot, ly.kv_cap, g.eps);
                mark(3); acc(2, 3, t_qkvp);
                if (m <= 8) {
                    if (hd == 256) {
                        gemma_flash_decode_split_q8_kb32_kernel<256><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                            g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale,
                            g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, ly.kv_cap, window);
                    } else {
                        gemma_flash_decode_split_q8_kb32_kernel<512><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                            g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale,
                            g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, ly.kv_cap, window);
                    }
                    gemma_flash_decode_combine_kernel<<<dim3(g.n_head, m, 1), 128, 0, g.stream>>>(
                        g.d_attn_part, g.d_att, hd, g.max_hd);
                } else {
                    gemma_fa_i8::launch_fa_i8_kb32(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale,
                        g.d_att, g.d_pos_in, g.n_head, nkv, hd, ly.kv_cap, window, m, g.stream);
                }
            } else if (g.use_q8_kv && g.q8_b32 == 1) {
                gemma_qkv_prep_kv_q8_b32_kernel<<<dim3(g.n_head + nkv, m, 1), 128, size_t(hd) * sizeof(float), g.stream>>>(
                    g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                    ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                    ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale_b32,
                    g.d_pos_in, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
                mark(3); acc(2, 3, t_qkvp);
                if (m <= 8) {
                    if (hd == 256) {
                        gemma_flash_decode_split_q8_b32_kernel<256><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                            g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale_b32,
                            g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                    } else {
                        gemma_flash_decode_split_q8_b32_kernel<512><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                            g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale_b32,
                            g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                    }
                    gemma_flash_decode_combine_kernel<<<dim3(g.n_head, m, 1), 128, 0, g.stream>>>(
                        g.d_attn_part, g.d_att, hd, g.max_hd);
                } else if (g.use_fa_i8 && (hd == 256 || hd == 512)) {
                    gemma_fa_i8::launch_fa_i8_b32(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale_b32,
                        g.d_att, g.d_pos_in, g.n_head, nkv, hd, g.n_ctx, window, m, g.stream);
                } else if (hd == 256) {
                    gemma_flash_attn_tiled_q8_b32_kernel<256, 16, 32><<<dim3(g.n_head, (m + 15) >> 4, 1), 512, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale_b32,
                        g.d_att, g.d_pos_in, g.n_head, nkv, g.n_ctx, window, m);
                } else {
                    gemma_flash_attn_tiled_q8_b32_kernel<512, 16, 16><<<dim3(g.n_head, (m + 15) >> 4, 1), 512, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale_b32, ly.d_v_scale_b32,
                        g.d_att, g.d_pos_in, g.n_head, nkv, g.n_ctx, window, m);
                }
            } else if (g.use_q8_kv) {
                gemma_qkv_prep_kv_q8_kernel<<<dim3(g.n_head + nkv, m, 1), 128, size_t(hd) * sizeof(float), g.stream>>>(
                    g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                    ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                    ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale, ly.d_v_scale,
                    g.d_pos_in, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
                mark(3); acc(2, 3, t_qkvp);
                if (m <= 8) {
                    if (hd == 256) {
                        gemma_flash_decode_split_q8_kernel<256><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                            g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale, ly.d_v_scale,
                            g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                    } else {
                        gemma_flash_decode_split_q8_kernel<512><<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                            g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale, ly.d_v_scale,
                            g.d_attn_part, g.d_pos_in, g.n_head, nkv, g.max_hd, g.n_ctx, window);
                    }
                    gemma_flash_decode_combine_kernel<<<dim3(g.n_head, m, 1), 128, 0, g.stream>>>(
                        g.d_attn_part, g.d_att, hd, g.max_hd);
                } else if (g.use_fa_i8 && (hd == 256 || hd == 512)) {
                    gemma_fa_i8::launch_fa_i8(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale, ly.d_v_scale,
                        g.d_att, g.d_pos_in, g.n_head, nkv, hd, g.n_ctx, window, m, g.stream);
                } else if (hd == 256) {
                    gemma_flash_attn_tiled_q8_kernel<256, 16, 32><<<dim3(g.n_head, (m + 15) >> 4, 1), 512, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale, ly.d_v_scale,
                        g.d_att, g.d_pos_in, g.n_head, nkv, g.n_ctx, window, m);
                } else {
                    gemma_flash_attn_tiled_q8_kernel<512, 16, 16><<<dim3(g.n_head, (m + 15) >> 4, 1), 512, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache_q8, ly.d_v_cache_q8, ly.d_k_scale, ly.d_v_scale,
                        g.d_att, g.d_pos_in, g.n_head, nkv, g.n_ctx, window, m);
                }
            } else {
                gemma_qkv_prep_kv_kernel<<<dim3(g.n_head + nkv, m, 1), 128, size_t(hd) * sizeof(float), g.stream>>>(
                    g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                    ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                    ly.d_k_cache, ly.d_v_cache, g.d_pos_in, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
                mark(3); acc(2, 3, t_qkvp);
                if (m <= 8) {
                    gemma_flash_decode_split_kernel<<<dim3(g.n_head, FA_SPLITS, m), 32, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache, ly.d_v_cache, g.d_attn_part, g.d_pos_in,
                        g.n_head, nkv, hd, g.max_hd, g.n_ctx, window);
                    gemma_flash_decode_combine_kernel<<<dim3(g.n_head, m, 1), 128, 0, g.stream>>>(
                        g.d_attn_part, g.d_att, hd, g.max_hd);
                } else if (hd == 256) {
                    gemma_flash_attn_tiled_kernel<256, 16, 16><<<dim3(g.n_head, (m + 15) >> 4, 1), 512, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache, ly.d_v_cache, g.d_att, g.d_pos_in, g.n_head, nkv, g.n_ctx, window, m);
                } else if (hd == 512) {
                    gemma_flash_attn_tiled_kernel<512, 16, 8><<<dim3(g.n_head, (m + 15) >> 4, 1), 512, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache, ly.d_v_cache, g.d_att, g.d_pos_in, g.n_head, nkv, g.n_ctx, window, m);
                } else {
                    gemma_flash_attn_kernel<<<dim3(g.n_head, (m + 3) >> 2, 1), 128, 0, g.stream>>>(
                        g.d_q, ly.d_k_cache, ly.d_v_cache, g.d_att, g.d_pos_in, g.n_head, nkv, hd, g.n_ctx, window, m);
                }
            }
            mark(4); acc(3, 4, t_attn);
            if (use_lt_fuse && g.d_c32_b != nullptr && ly.gu_share_suh != 0) {
                lt_prep_a8(g.d_att, ly.wo);
                lt_mat_c32(ly.wo, g.d_c32_a);
                mark(5); acc(4, 5, t_wo);
                // Fuse wo c32_epi + post_attn_norm_add + ffn_norm + wg/wu per-row A8 prep (1 kernel vs 4!)
                fitq2_prefill_cu::fitq2_c32_epi_post_add_next_norm_prep_a8_row_kernel<<<m, 1024, 0, g.stream>>>(
                    g.d_c32_a, ly.wo.d_srow, g.d_sx_row, g.d_sa_row,
                    ly.wo.d_svh_bits, ly.wo.d_svh_zero, 256 - ly.wo.centre_x2, 0.5f * ly.wo.unit, ly.wo.rot_out,
                    g.d_x, ly.d_post_attn, 1.0f, ly.d_ffn_norm, nullptr,
                    ly.wg.d_suh_bits, g.d_a8, g.d_sx_row, g.d_sa_row, dm >> 7, dm, g.eps, ly.wg.rot_in);
                mark(6); acc(5, 6, t_norm);
                mark(7); acc(6, 7, t_norm);
                lt_mat_c32(ly.wg, g.d_c32_a);
                lt_mat_c32(ly.wu, g.d_c32_b);
                mark(8); acc(7, 8, t_gu);
                const int sm = g.n_ff * int(sizeof(__nv_bfloat16));
                if (!g.lt_geglu_smem_set) {
                    if (sm > 48 * 1024) {
                        cudaFuncSetAttribute(fitq2_prefill_cu::fitq2_c32_geglu_prep_a8_row_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
                    }
                    g.lt_geglu_smem_set = 1;
                }
                fitq2_prefill_cu::fitq2_c32_geglu_prep_a8_row_kernel<<<m, 512, size_t(sm), g.stream>>>(
                    g.d_c32_a, g.d_c32_b, ly.wg.d_srow, ly.wu.d_srow, g.d_sx_row, g.d_sa_row,
                    ly.wg.d_svh_bits, ly.wg.d_svh_zero, ly.wg.rot_out, 256 - ly.wg.centre_x2, 0.5f * ly.wg.unit,
                    ly.wu.d_svh_bits, ly.wu.d_svh_zero, ly.wu.rot_out, 256 - ly.wu.centre_x2, 0.5f * ly.wu.unit,
                    ly.wd.d_suh_bits, ly.wd.rot_in, g.d_a8, g.d_sx_row, g.d_sa_row, g.n_ff);
                lt_mat_c32(ly.wd, g.d_c32_a);
                if (l + 1 < g.n_layer) {
                    const LayerGpu& next_ly = g.layers[l + 1];
                    const bool n_need_xn = !(next_ly.qk_share_suh && (!next_ly.has_v || next_ly.qv_share_suh));
                    // Fuse wd c32_epi + post_ffw_norm_add_scale + next attn_norm + next wq per-row A8 prep!
                    fitq2_prefill_cu::fitq2_c32_epi_post_add_next_norm_prep_a8_row_kernel<<<m, 1024, 0, g.stream>>>(
                        g.d_c32_a, ly.wd.d_srow, g.d_sx_row, g.d_sa_row,
                        ly.wd.d_svh_bits, ly.wd.d_svh_zero, 256 - ly.wd.centre_x2, 0.5f * ly.wd.unit, ly.wd.rot_out,
                        g.d_x, ly.d_post_ffw, ly.layer_scale, next_ly.d_attn_norm, n_need_xn ? g.d_xn : nullptr,
                        next_ly.wq.d_suh_bits, g.d_a8, g.d_sx_row, g.d_sa_row, dm >> 7, dm, g.eps, next_ly.wq.rot_in);
                    lt_a8_ready = true;
                    mark(9); acc(8, 9, t_wd);
                    mark(0); acc(9, 0, t_norm);
                } else {
                    lt_epi(ly.wd, g.d_c32_a, g.d_dall);
                    mark(9); acc(8, 9, t_wd);
                    gemma_rmsnorm_add_scale_kernel<<<m, 256, 0, g.stream>>>(
                        g.d_x, g.d_dall, ly.d_post_ffw, dm, g.eps, ly.layer_scale);
                    mark(0); acc(9, 0, t_norm);
                }
            } else {
                if (use_lt) {
                    lt_mat_full(ly.wo, g.d_att, g.d_out, false);
                } else {
                    launch_fitq2_mat(g, ly.wo, g.d_att, g.d_out, m, false, nullptr);
                }
                mark(5); acc(4, 5, t_wo);
                gemma_rmsnorm_add_kernel<<<m, 256, 0, g.stream>>>(g.d_x, g.d_out, ly.d_post_attn, dm, g.eps);
                mark(6); acc(5, 6, t_norm);

                // 2. Dense GeGLU FFN
                gemma_rmsnorm_kernel<<<m, 256, 0, g.stream>>>(g.d_x, ly.d_ffn_norm, g.d_xn, dm, g.eps);
                mark(7); acc(6, 7, t_norm);
                if (use_lt && g.d_c32_b != nullptr && ly.gu_share_suh != 0) {
                    lt_prep_a8(g.d_xn, ly.wg);
                    lt_mat_c32(ly.wg, g.d_c32_a);
                    lt_mat_c32(ly.wu, g.d_c32_b);
                    mark(8); acc(7, 8, t_gu);
                    const int sm = g.n_ff * int(sizeof(__nv_bfloat16));
                    if (!g.lt_geglu_smem_set) {
                        if (sm > 48 * 1024) {
                            cudaFuncSetAttribute(fitq2_prefill_cu::fitq2_c32_geglu_prep_a8_row_kernel,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
                        }
                        g.lt_geglu_smem_set = 1;
                    }
                    fitq2_prefill_cu::fitq2_c32_geglu_prep_a8_row_kernel<<<m, 512, size_t(sm), g.stream>>>(
                        g.d_c32_a, g.d_c32_b, ly.wg.d_srow, ly.wu.d_srow, g.d_sx_row, g.d_sa_row,
                        ly.wg.d_svh_bits, ly.wg.d_svh_zero, ly.wg.rot_out, 256 - ly.wg.centre_x2, 0.5f * ly.wg.unit,
                        ly.wu.d_svh_bits, ly.wu.d_svh_zero, ly.wu.rot_out, 256 - ly.wu.centre_x2, 0.5f * ly.wu.unit,
                        ly.wd.d_suh_bits, ly.wd.rot_in, g.d_a8, g.d_sx_row, g.d_sa_row, g.n_ff);
                    lt_mat_c32(ly.wd, g.d_c32_a);
                    lt_epi(ly.wd, g.d_c32_a, g.d_dall);
                } else {
                    launch_fitq2_mat(g, ly.wg, g.d_xn, g.d_gate, m, false, nullptr);
                    launch_fitq2_mat(g, ly.wu, g.d_xn, g.d_up, m, false, nullptr);
                    mark(8); acc(7, 8, t_gu);
                    launch_fitq2_mat(g, ly.wd, g.d_gate, g.d_dall, m, true, g.d_up);
                }
                mark(9); acc(8, 9, t_wd);
                gemma_rmsnorm_add_scale_kernel<<<m, 256, 0, g.stream>>>(
                    g.d_x, g.d_dall, ly.d_post_ffw, dm, g.eps, ly.layer_scale);
                mark(0); acc(9, 0, t_norm);
            }
        }

        // 3. Final norm + lm_head (on last token if logit_m == 1, else all m tokens)
        const int first = (logit_m == 1) ? (m - 1) : 0;
        const float* x_head_in = g.d_x + size_t(first) * size_t(dm);
        mark(0);
        gemma_rmsnorm_kernel<<<logit_m, 256, 0, g.stream>>>(x_head_in, g.d_out_norm, g.d_xn, dm, g.eps);
        mark(1); acc(0, 1, t_norm);
        launch_fitq2_mat(g, g.w_head, g.d_xn, g.d_logits, logit_m, false, nullptr);
        mark(2); acc(1, 2, t_head);
    }

    if (do_argmax) {
        if (logit_m == 1) {
            gemma_argmax_stage1_kernel<<<g.argmax_blocks, 256, 0, g.stream>>>(
                g.d_logits, g.n_vocab, g.d_block_argmax_idx, g.d_block_argmax_val);
            gemma_argmax_stage2_kernel<<<1, 32, 0, g.stream>>>(
                g.d_block_argmax_idx, g.d_block_argmax_val, g.argmax_blocks, g.d_argmax_out, g.d_argmax_val);
        } else {
            for (int j = 0; j < logit_m; ++j) {
                gemma_argmax_stage1_kernel<<<g.argmax_blocks, 256, 0, g.stream>>>(
                    g.d_logits + size_t(j) * size_t(g.n_vocab), g.n_vocab, g.d_block_argmax_idx, g.d_block_argmax_val);
                gemma_argmax_stage2_kernel<<<1, 32, 0, g.stream>>>(
                    g.d_block_argmax_idx, g.d_block_argmax_val, g.argmax_blocks,
                    g.d_argmax_batch + j, g.d_argmax_val_batch + j);
            }
        }
    } else if (apply_softcap && g.softcap > 0.0f) {
        const int tot = logit_m * g.n_vocab;
        gemma_softcap_kernel<<<(tot + 255) / 256, 256, 0, g.stream>>>(g.d_logits, tot, g.softcap);
    }
    mark(3); acc(2, 3, t_misc);
    if (prof) {
        const float tot = t_emb + t_norm + t_qkv + t_qkvp + t_attn + t_wo + t_gu + t_wd + t_head + t_misc;
        std::fprintf(stderr,
            "PROF(m=%d): total=%.2fms | emb=%.2f norm=%.2f qkv=%.2f qkvp=%.2f attn=%.2f wo=%.2f gate+up=%.2f down=%.2f head=%.2f misc=%.2f\n",
            m, tot, t_emb, t_norm, t_qkv, t_qkvp, t_attn, t_wo, t_gu, t_wd, t_head, t_misc);
        for (int i = 0; i < 10; ++i) cudaEventDestroy(ev[i]);
    }
}

void set_err(char* buf, int cap, const char* msg) {
    if (buf && cap > 0) std::snprintf(buf, cap, "%s", msg);
}

void set_ce(char* buf, int cap, const char* what, cudaError_t e) {
    if (buf && cap > 0) std::snprintf(buf, cap, "%s: %s", what, cudaGetErrorString(e));
}

template <typename T>
bool upload_vec(T** dst, const T* src, size_t count, char* err, int ecap) {
    if (count == 0 || !src) { *dst = nullptr; return true; }
    const size_t bytes = count * sizeof(T);
    cudaError_t e = cudaMalloc(dst, bytes);
    if (e != cudaSuccess) { set_ce(err, ecap, "cudaMalloc", e); return false; }
    e = cudaMemcpy(*dst, src, bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { cudaFree(*dst); *dst = nullptr; set_ce(err, ecap, "cudaMemcpy", e); return false; }
    return true;
}

void free_mat(Fitq2MatGpu& m) {
    if (m.d_tiles) cudaFree(m.d_tiles);
    if (m.d_srow) cudaFree(m.d_srow);
    if (m.d_suh_bits) cudaFree(m.d_suh_bits);
    if (m.d_svh_bits) cudaFree(m.d_svh_bits);
    if (m.d_svh_zero) cudaFree(m.d_svh_zero);
    m = Fitq2MatGpu{};
}

template <bool FQ6>
static void repack_host_tc(const uint32_t* src, size_t n_words, std::vector<uint32_t>& dst, int rows_n, int cols_k) {
    constexpr int WW = FQ6 ? 48 : 24;
    constexpr int PAIR_W = 2 * WW;
    const int nts = rows_n >> 4;
    const int kt_total = cols_k >> 4;
    dst.assign(n_words, 0u);
    for (int nt = 0; nt < nts; ++nt) {
        for (int kp = 0; kp < kt_total / 2; ++kp) {
            const size_t base = size_t(nt) * size_t(kt_total) + size_t(kp * 2);
            const uint32_t* t0 = src + base * WW;
            const uint32_t* t1 = t0 + WW;
            uint32_t* pp = dst.data() + (base / 2) * PAIR_W;
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 2, t = lane & 3;
                const int row = g + ((t & 1) << 3);
                const int sub = t >> 1;
                const uint32_t* tw = sub ? t1 : t0;
                pp[lane] = tw[row];
                if constexpr (FQ6) {
                    pp[32 + 2 * lane + 0] = tw[16 + 2 * row + 0];
                    pp[32 + 2 * lane + 1] = tw[16 + 2 * row + 1];
                }
            }
            if constexpr (!FQ6) {
                for (int r = 0; r < 8; ++r) {
                    pp[32 + r] = t0[16 + r];
                    pp[32 + 8 + r] = t1[16 + r];
                }
            }
        }
    }
}

} // namespace

// ─── C ABI (called from kernels/src/platform/cuda/gemma_mod.rs) ────────────

extern "C" {

struct CudaFitq2Desc {
    const uint32_t* tiles;
    size_t tiles_bytes;
    const float* srow;
    const uint32_t* suh_bits;
    size_t suh_words;
    const uint32_t* svh_bits;
    const uint32_t* svh_zero;
    size_t svh_words;
    int32_t code_idx;
    int32_t rows_n;
    int32_t cols_k;
    int32_t words_per_tile;
    int32_t centre_x2;
    float unit;
    int32_t rot_in;
    int32_t rot_out;
    uint32_t flags;
};

static bool upload_fitq2_mat(Fitq2MatGpu& dst, const CudaFitq2Desc& d, char* err, int ecap, int allow_repack = 0) {
    dst.code_idx = d.code_idx;
    dst.rows_n = d.rows_n;
    dst.cols_k = d.cols_k;
    dst.w_words = d.words_per_tile;
    dst.centre_x2 = d.centre_x2;
    dst.unit = d.unit;
    dst.rot_in = d.rot_in;
    dst.rot_out = d.rot_out;
    dst.flags = d.flags;
    dst.repacked_tc = 0;
    const size_t n_words = d.tiles_bytes / sizeof(uint32_t);
    if (allow_repack && (d.code_idx == 8 || d.code_idx == 14) && (d.rows_n % 16) == 0 && (d.cols_k % 32) == 0) {
        std::vector<uint32_t> rep;
        if (d.code_idx == 14) repack_host_tc<true>(d.tiles, n_words, rep, d.rows_n, d.cols_k);
        else repack_host_tc<false>(d.tiles, n_words, rep, d.rows_n, d.cols_k);
        if (!upload_vec(&dst.d_tiles, rep.data(), n_words, err, ecap)) return false;
        dst.repacked_tc = 1;
    } else {
        if (!upload_vec(&dst.d_tiles, d.tiles, n_words, err, ecap)) return false;
    }
    if (!upload_vec(&dst.d_srow, d.srow, size_t(d.rows_n), err, ecap)) return false;
    if (!upload_vec(&dst.d_suh_bits, d.suh_bits, d.suh_words, err, ecap)) return false;
    if (!upload_vec(&dst.d_svh_bits, d.svh_bits, d.svh_words, err, ecap)) return false;
    if (!upload_vec(&dst.d_svh_zero, d.svh_zero, d.svh_words, err, ecap)) return false;
    return true;
}

int misfit_gemma_cuda_create(
    int32_t n_layer,
    int32_t d_model,
    int32_t n_ff,
    int32_t n_head,
    int32_t n_vocab,
    int32_t n_ctx,
    int32_t window,
    float eps,
    float softcap,
    int32_t kv_full, int32_t hd_full, int32_t n_rot_full, float base_full,
    int32_t kv_swa, int32_t hd_swa, int32_t n_rot_swa, float base_swa,
    int32_t max_m,
    int32_t use_graphs,
    const uint8_t* embd_q8,
    size_t embd_q8_bytes,
    const float* rope_freqs,
    size_t rope_freqs_len,
    const float* out_norm,
    const CudaFitq2Desc* head_desc,
    void** out_handle,
    char* err_buf,
    int err_cap
) {
    auto* g = new GemmaCuda();
    g->n_layer = n_layer;
    g->d_model = d_model;
    g->n_ff = n_ff;
    g->n_head = n_head;
    g->n_vocab = n_vocab;
    g->n_ctx = n_ctx;
    g->window = window;
    g->eps = eps;
    g->softcap = softcap;
    g->kv_full = kv_full; g->hd_full = hd_full; g->n_rot_full = n_rot_full; g->base_full = base_full;
    g->kv_swa = kv_swa; g->hd_swa = hd_swa; g->n_rot_swa = n_rot_swa; g->base_swa = base_swa;
    g->max_m = max_m;
    g->max_hd = std::max(hd_full, hd_swa);
    g->max_qd = n_head * g->max_hd;
    g->max_kvd = std::max(kv_full * hd_full, kv_swa * hd_swa);
    g->max_k = std::max({ d_model, g->max_qd, n_ff });
    g->use_graphs = use_graphs;
    g->debug_no_fuse = (std::getenv("MISFIT_CUDA_NO_FUSE") != nullptr && std::getenv("MISFIT_CUDA_NO_FUSE")[0] == '1') ? 1 : 0;
    {
        const char* kv_env = std::getenv("MISFIT_CUDA_KV");
        if (kv_env != nullptr && std::strcmp(kv_env, "fp16") == 0) {
            g->use_q8_kv = 0; g->q8_b32 = 0;
        } else if (kv_env != nullptr && std::strcmp(kv_env, "q8h") == 0) {
            g->use_q8_kv = 1; g->q8_b32 = 0;
        } else if (kv_env != nullptr && std::strcmp(kv_env, "q8") == 0) {
            g->use_q8_kv = 1; g->q8_b32 = 1;
        } else {
            g->use_q8_kv = 1; g->q8_b32 = 2;
        }
        const char* fai8_env = std::getenv("MISFIT_CUDA_FA_I8");
        g->use_fa_i8 = (fai8_env != nullptr && fai8_env[0] == '0') ? 0 : 1;
        const char* ltf_env = std::getenv("MISFIT_CUDA_LT_FUSE");
        g->use_lt_fuse = (ltf_env != nullptr && ltf_env[0] == '0') ? 0 : 1;
        const char* sk_env = std::getenv("MISFIT_CUDA_M8_SK");
        g->use_m8_sk2 = (sk_env != nullptr && sk_env[0] == '0') ? 0 : 1;
        const char* rep_env = std::getenv("MISFIT_CUDA_REPACK_TC");
        g->use_repack_tc = (rep_env != nullptr && rep_env[0] == '1') ? 1 : 0;
    }
    g->layers.resize(n_layer);

    cudaError_t e = cudaStreamCreateWithFlags(&g->stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaStreamCreate", e); delete g; return -1; }

    if (!upload_vec(&g->d_embd_q8, embd_q8, embd_q8_bytes, err_buf, err_cap)) { delete g; return -1; }
    if (!upload_vec(&g->d_rope_freqs, rope_freqs, rope_freqs_len, err_buf, err_cap)) { delete g; return -1; }
    {
        const int hf = n_rot_full >> 1;
        const int hs = n_rot_swa >> 1;
        std::vector<float> if_full(hf), if_swa(hs);
        for (int i = 0; i < hf; ++i) {
            double sp = std::pow(double(base_full), -2.0 * double(i) / double(n_rot_full));
            if (rope_freqs && i < int(rope_freqs_len)) sp /= double(rope_freqs[i]);
            if_full[i] = float(sp);
        }
        for (int i = 0; i < hs; ++i) {
            if_swa[i] = float(std::pow(double(base_swa), -2.0 * double(i) / double(n_rot_swa)));
        }
        if (!upload_vec(&g->d_inv_freq_full, if_full.data(), if_full.size(), err_buf, err_cap)) { delete g; return -1; }
        if (!upload_vec(&g->d_inv_freq_swa, if_swa.data(), if_swa.size(), err_buf, err_cap)) { delete g; return -1; }
    }
    if (!upload_vec(&g->d_out_norm, out_norm, size_t(d_model), err_buf, err_cap)) { delete g; return -1; }
    if (!upload_fitq2_mat(g->w_head, *head_desc, err_buf, err_cap)) { delete g; return -1; }

    // Scratch buffers
    bool ok = true;
    ok &= (cudaMalloc(&g->d_tok_in, sizeof(uint32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_pos_in, sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_tok_arr, size_t(max_m) * sizeof(uint32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_argmax_out, sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_argmax_val, sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_argmax_batch, 8 * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_argmax_val_batch, 8 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_block_argmax_idx, size_t(g->argmax_blocks) * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_block_argmax_val, size_t(g->argmax_blocks) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_x, size_t(max_m) * size_t(d_model) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_xn, size_t(max_m) * size_t(d_model) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_q, size_t(max_m) * size_t(g->max_qd) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_k, size_t(max_m) * size_t(g->max_kvd) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_v, size_t(max_m) * size_t(g->max_kvd) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_att, size_t(max_m) * size_t(g->max_qd) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_out, size_t(max_m) * size_t(d_model) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_gate, size_t(max_m) * size_t(n_ff) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_up, size_t(max_m) * size_t(n_ff) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_dall, size_t(max_m) * size_t(d_model) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_sk1, size_t(3) * size_t(8) * size_t(d_model) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_logits, size_t(g->max_logits_rows) * size_t(n_vocab) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_a8, size_t(max_m) * size_t(g->max_k)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_sx, size_t(max_m) * size_t(g->max_k >> 7) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_sum_a, size_t(max_m) * size_t(g->max_k >> 7) * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_attn_part, size_t(8) * size_t(n_head) * size_t(FA_SPLITS) * size_t(g->max_hd + 4) * sizeof(float)) == cudaSuccess);
    if (!ok) {
        set_err(err_buf, err_cap, "cudaMalloc failed for GemmaCuda scratch buffers");
        delete g;
        return -1;
    }
    if (max_m >= 64 && g->lt_ctx.init()) {
        g->max_n_lt = std::max({ n_ff, g->max_qd, d_model });
        g->w_s8_bytes = std::max(size_t(n_ff) * size_t(d_model), size_t(g->max_qd) * size_t(d_model));
        bool ltok = true;
        ltok &= (cudaMalloc(&g->d_w_s8, g->w_s8_bytes) == cudaSuccess);
        ltok &= (cudaMalloc(&g->d_c32_a, size_t(max_m) * size_t(g->max_n_lt) * sizeof(int32_t)) == cudaSuccess);
        ltok &= (cudaMalloc(&g->d_c32_b, size_t(max_m) * size_t(n_ff) * sizeof(int32_t)) == cudaSuccess);
        ltok &= (cudaMalloc(&g->d_sx_row, size_t(max_m) * sizeof(float)) == cudaSuccess);
        ltok &= (cudaMalloc(&g->d_sa_row, size_t(max_m) * sizeof(int32_t)) == cudaSuccess);
        if (!ltok) {
            if (g->d_w_s8) { cudaFree(g->d_w_s8); g->d_w_s8 = nullptr; }
            if (g->d_c32_a) { cudaFree(g->d_c32_a); g->d_c32_a = nullptr; }
            if (g->d_c32_b) { cudaFree(g->d_c32_b); g->d_c32_b = nullptr; }
            if (g->d_sx_row) { cudaFree(g->d_sx_row); g->d_sx_row = nullptr; }
            if (g->d_sa_row) { cudaFree(g->d_sa_row); g->d_sa_row = nullptr; }
            g->lt_ctx.destroy();
            std::fprintf(stderr, "gemma-cuda: cublasLt scratch alloc failed; falling back to custom MMA\n");
        }
    }
    *out_handle = g;
    return 0;
}

int misfit_gemma_cuda_add_layer(
    void* handle,
    int32_t layer_idx,
    int32_t swa,
    int32_t has_v,
    float layer_scale,
    const float* attn_norm,
    const float* q_norm,
    const float* k_norm,
    const float* post_attn,
    const float* ffn_norm,
    const float* post_ffw,
    const CudaFitq2Desc* wq,
    const CudaFitq2Desc* wk,
    const CudaFitq2Desc* wv,
    const CudaFitq2Desc* wo,
    const CudaFitq2Desc* wg,
    const CudaFitq2Desc* wu,
    const CudaFitq2Desc* wd,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<GemmaCuda*>(handle);
    if (layer_idx < 0 || layer_idx >= g->n_layer) {
        set_err(err_buf, err_cap, "layer_idx out of range");
        return -1;
    }
    LayerGpu& ly = g->layers[layer_idx];
    ly.swa = swa;
    ly.has_v = has_v;
    ly.layer_scale = layer_scale;
    const int hd = swa ? g->hd_swa : g->hd_full;
    const int nkv = swa ? g->kv_swa : g->kv_full;
    const int dm = g->d_model;

    if (!upload_vec(&ly.d_attn_norm, attn_norm, dm, err_buf, err_cap)) return -1;
    if (!upload_vec(&ly.d_q_norm, q_norm, hd, err_buf, err_cap)) return -1;
    if (!upload_vec(&ly.d_k_norm, k_norm, hd, err_buf, err_cap)) return -1;
    if (!upload_vec(&ly.d_post_attn, post_attn, dm, err_buf, err_cap)) return -1;
    if (!upload_vec(&ly.d_ffn_norm, ffn_norm, dm, err_buf, err_cap)) return -1;
    if (!upload_vec(&ly.d_post_ffw, post_ffw, dm, err_buf, err_cap)) return -1;
    auto same_suh = [](const CudaFitq2Desc& a, const CudaFitq2Desc& b) -> int {
        if (a.rot_in != b.rot_in || a.cols_k != b.cols_k || a.suh_words != b.suh_words) return 0;
        if (a.suh_words == 0) return 1;
        if (!a.suh_bits || !b.suh_bits) return 0;
        return std::memcmp(a.suh_bits, b.suh_bits, a.suh_words * sizeof(uint32_t)) == 0 ? 1 : 0;
    };
    ly.qk_share_suh = same_suh(*wq, *wk);
    ly.qv_share_suh = (has_v && wv != nullptr) ? same_suh(*wq, *wv) : 1;
    ly.gu_share_suh = same_suh(*wg, *wu);
    // Only repack narrow-N/large-K projections (wo, wd) where coalesced TC repack + SK=2/4 beats stock by +25-57%.
    // Leave wide-N projections (wq, wk, wv, wg, wu) in stock layout where dp4a/MMA already hit 84-93% of ceiling!
    const int rp = g->use_repack_tc;
    if (!upload_fitq2_mat(ly.wq, *wq, err_buf, err_cap, 0)) return -1;
    if (!upload_fitq2_mat(ly.wk, *wk, err_buf, err_cap, 0)) return -1;
    if (has_v && wv != nullptr) {
        if (!upload_fitq2_mat(ly.wv, *wv, err_buf, err_cap, 0)) return -1;
    }
    if (!upload_fitq2_mat(ly.wo, *wo, err_buf, err_cap, (rp && wo->rows_n <= 4096 && wo->cols_k >= 4096) ? 1 : 0)) return -1;
    if (!upload_fitq2_mat(ly.wg, *wg, err_buf, err_cap, 0)) return -1;
    if (!upload_fitq2_mat(ly.wu, *wu, err_buf, err_cap, 0)) return -1;
    if (!upload_fitq2_mat(ly.wd, *wd, err_buf, err_cap, (rp && wd->rows_n <= 4096 && wd->cols_k >= 4096) ? 1 : 0)) return -1;

    const int kv_cap = (g->use_q8_kv && g->q8_b32 == 2 && swa && g->window > 0 && g->n_ctx > (g->window + g->max_m))
        ? (g->window + g->max_m)
        : g->n_ctx;
    ly.kv_cap = kv_cap;
    const size_t kv_elems = size_t(nkv) * size_t(kv_cap) * size_t(hd);
    const size_t kv_rows = size_t(nkv) * size_t(kv_cap);
    cudaError_t e;
    if (g->use_q8_kv) {
        e = cudaMalloc(&ly.d_k_cache_q8, kv_elems * sizeof(int8_t));
        if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(k_cache_q8)", e); return -1; }
        e = cudaMalloc(&ly.d_v_cache_q8, kv_elems * sizeof(int8_t));
        if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(v_cache_q8)", e); return -1; }
        if (g->q8_b32 == 2) {
            const size_t sc_elems = kv_rows * size_t(hd >> 5);
            e = cudaMalloc(&ly.d_k_scale_b32, sc_elems * sizeof(__half));
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(k_scale_b32)", e); return -1; }
            e = cudaMalloc(&ly.d_v_scale, kv_rows * sizeof(float));
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(v_scale)", e); return -1; }
        } else if (g->q8_b32 == 1) {
            const size_t sc_elems = kv_rows * size_t(hd >> 5);
            e = cudaMalloc(&ly.d_k_scale_b32, sc_elems * sizeof(__half));
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(k_scale_b32)", e); return -1; }
            e = cudaMalloc(&ly.d_v_scale_b32, sc_elems * sizeof(__half));
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(v_scale_b32)", e); return -1; }
        } else {
            e = cudaMalloc(&ly.d_k_scale, kv_rows * sizeof(float));
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(k_scale)", e); return -1; }
            e = cudaMalloc(&ly.d_v_scale, kv_rows * sizeof(float));
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(v_scale)", e); return -1; }
        }
    } else {
        e = cudaMalloc(&ly.d_k_cache, kv_elems * sizeof(__half));
        if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(k_cache)", e); return -1; }
        e = cudaMalloc(&ly.d_v_cache, kv_elems * sizeof(__half));
        if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(v_cache)", e); return -1; }
    }
    if (layer_idx == g->n_layer - 1) {
        int sqkv = 0, sgu = 0;
        for (int i = 0; i < g->n_layer; ++i) {
            if (g->layers[i].qk_share_suh && (!g->layers[i].has_v || g->layers[i].qv_share_suh)) ++sqkv;
            if (g->layers[i].gu_share_suh) ++sgu;
        }
        std::fprintf(stderr, "gemma-cuda: shared suh qkv=%d/%d gu=%d/%d kv=%s fa_i8=%d splits=%d (no_fuse=%d)\n",
            sqkv, g->n_layer, sgu, g->n_layer, !g->use_q8_kv ? "fp16" : (g->q8_b32 == 2 ? "q8_kb32" : (g->q8_b32 == 1 ? "q8_0(b32)" : "q8h")), g->use_fa_i8, FA_SPLITS, g->debug_no_fuse);
    }
    return 0;
}

int misfit_gemma_cuda_forward(
    void* handle,
    const uint32_t* h_tokens,
    int32_t n_tok,
    int32_t pos0,
    int32_t apply_softcap,
    float* h_logits,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<GemmaCuda*>(handle);
    if (n_tok <= 0 || n_tok > g->max_m) {
        set_err(err_buf, err_cap, "n_tok out of range");
        return -1;
    }
    const uint32_t tok0 = h_tokens[0];
    if (n_tok == 1 && g->use_graphs) {
        if (!g->exec_logits || g->graph_cap_logits_flag != apply_softcap) {
            if (g->exec_logits) { cudaGraphExecDestroy(g->exec_logits); g->exec_logits = nullptr; }
            if (g->graph_logits) { cudaGraphDestroy(g->graph_logits); g->graph_logits = nullptr; }
            cudaError_t e = cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeGlobal);
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "BeginCapture(logits)", e); return -1; }
            emit_forward_ops(*g, g->d_tok_in, 1, 1, apply_softcap != 0, false);
            e = cudaStreamEndCapture(g->stream, &g->graph_logits);
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "EndCapture(logits)", e); return -1; }
            e = cudaGraphInstantiate(&g->exec_logits, g->graph_logits, nullptr, nullptr, 0);
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "GraphInstantiate(logits)", e); return -1; }
            g->graph_cap_logits_flag = apply_softcap;
        }
        cudaMemcpyAsync(g->d_tok_in, &tok0, sizeof(uint32_t), cudaMemcpyHostToDevice, g->stream);
        cudaMemcpyAsync(g->d_pos_in, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
        cudaError_t e = cudaGraphLaunch(g->exec_logits, g->stream);
        if (e != cudaSuccess) { set_ce(err_buf, err_cap, "GraphLaunch(logits)", e); return -1; }
    } else {
        cudaMemcpyAsync(g->d_tok_arr, h_tokens, size_t(n_tok) * sizeof(uint32_t), cudaMemcpyHostToDevice, g->stream);
        cudaMemcpyAsync(g->d_pos_in, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
        emit_forward_ops(*g, g->d_tok_arr, n_tok, 1, apply_softcap != 0, false);
    }
    if (g->draft.loaded) {
        cudaMemcpyAsync(g->draft.d_h, g->d_xn, size_t(g->d_model) * sizeof(float), cudaMemcpyDeviceToDevice, g->stream);
    }
    cudaError_t e = cudaMemcpyAsync(h_logits, g->d_logits, size_t(g->n_vocab) * sizeof(float), cudaMemcpyDeviceToHost, g->stream);
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMemcpyAsync(logits)", e); return -1; }
    e = cudaStreamSynchronize(g->stream);
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaStreamSynchronize", e); return -1; }
    return 0;
}

int misfit_gemma_cuda_set_rabitq(
    void* handle,
    int32_t rows,
    int32_t dm,
    int32_t rank,
    float z_thresh,
    int32_t exact_mode,
    const float* u,
    const uint8_t* p_q8,
    const float* e_pq,
    const uint32_t* rot_s1,
    const uint32_t* rot_s2,
    const uint32_t* rot_perm,
    const uint8_t* code1,
    const uint16_t* popcnt1,
    const float* scale1,
    const float* sigma1,
    const float* norm_perp,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<GemmaCuda*>(handle);
    if (rows <= 0 || (rows % 128) != 0 || dm != g->d_model || (dm % 256) != 0 || rank <= 0 || (rank % 32) != 0) {
        set_err(err_buf, err_cap, "rabitq shape mismatch");
        return -1;
    }
    auto& rq = g->rabitq;
    rq.free_all();
    rq.rows = rows;
    rq.n_grp = rows / 128;
    rq.dm = dm;
    rq.rank = rank;
    rq.n_bytes = dm / 8;
    rq.n_words = dm / 32;
    rq.p_rb = (rank / 32) * 34;
    rq.z_thresh = z_thresh;
    rq.exact_mode = exact_mode;

    bool ok = true;
    ok &= upload_vec(&rq.d_u, u, size_t(rank) * size_t(dm), err_buf, err_cap);
    ok &= upload_vec(&rq.d_p_q8, p_q8, size_t(rows) * size_t(rq.p_rb), err_buf, err_cap);
    ok &= upload_vec(&rq.d_e_pq, e_pq, size_t(rows), err_buf, err_cap);
    ok &= upload_vec(&rq.d_rot_s1, rot_s1, size_t(rq.n_words), err_buf, err_cap);
    ok &= upload_vec(&rq.d_rot_s2, rot_s2, size_t(rq.n_words), err_buf, err_cap);
    ok &= upload_vec(&rq.d_rot_perm, rot_perm, size_t(dm), err_buf, err_cap);
    ok &= upload_vec(&rq.d_popcnt1, popcnt1, size_t(rows), err_buf, err_cap);
    ok &= upload_vec(&rq.d_scale1, scale1, size_t(rows), err_buf, err_cap);
    ok &= upload_vec(&rq.d_sigma1, sigma1, size_t(rows), err_buf, err_cap);
    ok &= upload_vec(&rq.d_norm_perp, norm_perp, size_t(rows), err_buf, err_cap);
    if (!ok) { rq.free_all(); return -1; }

    // Transpose code1 [rows, n_bytes] -> SoA [n_grp, n_words, 128] u32 for 100% coalesced GPU reads!
    std::vector<uint32_t> soa(size_t(rq.n_grp) * size_t(rq.n_words) * 128);
    for (int grp = 0; grp < rq.n_grp; ++grp) {
        for (int t = 0; t < 128; ++t) {
            const uint8_t* src = code1 + size_t(grp * 128 + t) * size_t(rq.n_bytes);
            for (int w = 0; w < rq.n_words; ++w) {
                uint32_t v;
                std::memcpy(&v, src + size_t(w) * 4, 4);
                soa[(size_t(grp) * size_t(rq.n_words) + size_t(w)) * 128 + size_t(t)] = v;
            }
        }
    }
    if (!upload_vec(&rq.d_code1_soa, soa.data(), soa.size(), err_buf, err_cap)) { rq.free_all(); return -1; }

    ok &= (cudaMalloc(&rq.d_q_xpar, size_t(rank) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_q_scalars, 8 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_q_planes, size_t(4 * rq.n_words) * sizeof(uint32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_grp_est, size_t(rq.n_grp) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_grp_ub, size_t(rq.n_grp) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_seed_grp, rabitq_cu::RQ_SEEDS * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_seed_val, rabitq_cu::RQ_SEEDS * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_seed_tok, rabitq_cu::RQ_SEEDS * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_L_val, sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_L_tok, sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_surv_grp, rabitq_cu::RQ_MAX_SURV * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_surv_cnt, sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_overflow, sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_surv_val, rabitq_cu::RQ_MAX_SURV * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&rq.d_surv_tok, rabitq_cu::RQ_MAX_SURV * sizeof(int32_t)) == cudaSuccess);
    if (!ok) { rq.free_all(); set_err(err_buf, err_cap, "cudaMalloc failed for rabitq scratch"); return -1; }

    g->use_rabitq = 1;
    // Invalidate cached argmax CUDA Graph so next launch captures Split-RaBitQ!
    if (g->exec_argmax) { cudaGraphExecDestroy(g->exec_argmax); g->exec_argmax = nullptr; }
    if (g->graph_argmax) { cudaGraphDestroy(g->graph_argmax); g->graph_argmax = nullptr; }
    std::fprintf(stderr, "gemma-cuda: Split-RaBitQ lm_head enabled (rows=%d dm=%d rank=%d z=%.2f exact=%d, %.1f MiB SoA)\n",
        rows, dm, rank, z_thresh, exact_mode, double(soa.size() * 4 + size_t(rows) * size_t(rq.p_rb)) / (1024.0 * 1024.0));
    return 0;
}

int misfit_gemma_cuda_rabitq_last_stats(void* handle, int32_t* out_surv, int32_t* out_overflow) {
    auto* g = static_cast<GemmaCuda*>(handle);
    if (!g->use_rabitq) { *out_surv = 0; *out_overflow = 0; return 0; }
    cudaMemcpy(out_surv, g->rabitq.d_surv_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_overflow, g->rabitq.d_overflow, sizeof(int32_t), cudaMemcpyDeviceToHost);
    return 0;
}

int misfit_gemma_cuda_forward_argmax(
    void* handle,
    uint32_t tok_id,
    int32_t pos0,
    int32_t* out_tok,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<GemmaCuda*>(handle);
    if (g->use_graphs) {
        if (!g->exec_argmax) {
            cudaError_t e = cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeGlobal);
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "BeginCapture(argmax)", e); return -1; }
            emit_forward_ops(*g, g->d_tok_in, 1, 1, false, true);
            e = cudaStreamEndCapture(g->stream, &g->graph_argmax);
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "EndCapture(argmax)", e); return -1; }
            e = cudaGraphInstantiate(&g->exec_argmax, g->graph_argmax, nullptr, nullptr, 0);
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "GraphInstantiate(argmax)", e); return -1; }
        }
        cudaMemcpyAsync(g->d_tok_in, &tok_id, sizeof(uint32_t), cudaMemcpyHostToDevice, g->stream);
        cudaMemcpyAsync(g->d_pos_in, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
        cudaError_t e = cudaGraphLaunch(g->exec_argmax, g->stream);
        if (e != cudaSuccess) { set_ce(err_buf, err_cap, "GraphLaunch(argmax)", e); return -1; }
    } else {
        cudaMemcpyAsync(g->d_tok_in, &tok_id, sizeof(uint32_t), cudaMemcpyHostToDevice, g->stream);
        cudaMemcpyAsync(g->d_pos_in, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
        emit_forward_ops(*g, g->d_tok_in, 1, 1, false, true);
    }
    int32_t ov = 0;
    int32_t surv = 0;
    cudaError_t e = cudaMemcpyAsync(out_tok, g->d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, g->stream);
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMemcpyAsync(argmax)", e); return -1; }
    if (g->use_rabitq && g->rabitq.d_overflow && g->rabitq.d_surv_cnt) {
        cudaMemcpyAsync(&ov, g->rabitq.d_overflow, sizeof(int32_t), cudaMemcpyDeviceToHost, g->stream);
        cudaMemcpyAsync(&surv, g->rabitq.d_surv_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, g->stream);
    }
    e = cudaStreamSynchronize(g->stream);
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaStreamSynchronize", e); return -1; }
    if (g->use_rabitq && ov != 0) {
        static int ov_logs = 0;
        if (ov_logs < 5) {
            std::fprintf(stderr, "gemma-cuda: Split-RaBitQ survivor overflow (pos=%d surv=%d>%d), running exact full head\n",
                         pos0, surv, rabitq_cu::RQ_MAX_SURV);
            ++ov_logs;
        }
        launch_fitq2_mat(*g, g->w_head, g->d_xn, g->d_logits, 1, false, nullptr);
        gemma_argmax_stage1_kernel<<<g->argmax_blocks, 256, 0, g->stream>>>(
            g->d_logits, g->n_vocab, g->d_block_argmax_idx, g->d_block_argmax_val);
        gemma_argmax_stage2_kernel<<<1, 32, 0, g->stream>>>(
            g->d_block_argmax_idx, g->d_block_argmax_val, g->argmax_blocks, g->d_argmax_out, g->d_argmax_val);
        e = cudaMemcpyAsync(out_tok, g->d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, g->stream);
        if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMemcpyAsync(argmax fallback)", e); return -1; }
        e = cudaStreamSynchronize(g->stream);
        if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaStreamSynchronize(fallback)", e); return -1; }
    }
    return 0;
}

// ─── GPU-Resident Assistant Speculative Drafter (gemma4-assistant) ──────────

struct CudaDraftMatDesc {
    const uint8_t* data;
    size_t bytes;
    int32_t ty;   // 8 = Q8_0, 2 = Q4_0
    int32_t rows;
    int32_t cols;
};

static bool upload_draft_mat(gemma_draft_cu::DraftMatGpu& dst, const CudaDraftMatDesc& d, char* err, int ecap) {
    if (d.ty != 8 && d.ty != 2) {
        set_err(err, ecap, "draft mat must be Q8_0 (ty=8) or Q4_0 (ty=2)");
        return false;
    }
    dst.ty = d.ty;
    dst.rows = d.rows;
    dst.cols = d.cols;
    return upload_vec(&dst.d_data, d.data, d.bytes, err, ecap);
}

static void emit_draft_step(GemmaCuda& g, bool with_p) {
    using namespace gemma_draft_cu;
    auto& dr = g.draft;
    const int dm = dr.dm;
    const int dt = dr.dt;
    const float emb_scale = std::sqrt(float(dt));
    // 1. [embed(tok) * sqrt(dt); h] -> pre_proj -> d_x
    draft_build_cat_q8_kernel<<<(2 * dt) >> 5, 32, 0, g.stream>>>(
        g.d_embd_q8, dr.d_tok, dr.d_h, dr.d_xq, dr.d_xsc, dr.d_xsa, dt, emb_scale);
    launch_gemv(dr.pre, dr.d_xq, dr.d_xsc, dr.d_xsa, dr.d_x, nullptr, dr.pre.rows, g.stream);
    // 2. 4 layers (zero own KV cache: reads target layer n_layer-2 SWA & n_layer-1 Full!)
    for (size_t i = 0; i < dr.layers.size(); ++i) {
        const auto& ly = dr.layers[i];
        const int tl = ly.swa ? (g.n_layer - 2) : (g.n_layer - 1);
        const LayerGpu& tly = g.layers[tl];
        const int nkv = ly.swa ? g.kv_swa : g.kv_full;
        const int window = ly.swa ? g.window : 0;
        const int hd = ly.hd;
        draft_rmsnorm_q8_kernel<<<1, 256, 0, g.stream>>>(
            dr.d_x, ly.d_attn_norm, dr.d_xq, dr.d_xsc, dr.d_xsa, dm, dr.eps);
        launch_gemv(ly.wq, dr.d_xq, dr.d_xsc, dr.d_xsa, dr.d_q, nullptr, ly.wq.rows, g.stream);
        draft_q_prep_kernel<<<dr.n_head, 128, size_t(hd) * sizeof(float), g.stream>>>(
            dr.d_q, ly.d_q_norm, ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
            dr.d_pos, hd, ly.n_rot, dr.eps);
        if (g.q8_b32 == 2) {
            if (hd == 256) {
                gemma_flash_decode_split_q8_kb32_kernel<256><<<dim3(dr.n_head, FA_SPLITS, 1), 32, 0, g.stream>>>(
                    dr.d_q, tly.d_k_cache_q8, tly.d_v_cache_q8, tly.d_k_scale_b32, tly.d_v_scale,
                    g.d_attn_part, dr.d_pos_m1, dr.n_head, nkv, g.max_hd, tly.kv_cap, window);
            } else {
                gemma_flash_decode_split_q8_kb32_kernel<512><<<dim3(dr.n_head, FA_SPLITS, 1), 32, 0, g.stream>>>(
                    dr.d_q, tly.d_k_cache_q8, tly.d_v_cache_q8, tly.d_k_scale_b32, tly.d_v_scale,
                    g.d_attn_part, dr.d_pos_m1, dr.n_head, nkv, g.max_hd, tly.kv_cap, window);
            }
        } else if (g.q8_b32 == 1) {
            if (hd == 256) {
                gemma_flash_decode_split_q8_b32_kernel<256><<<dim3(dr.n_head, FA_SPLITS, 1), 32, 0, g.stream>>>(
                    dr.d_q, tly.d_k_cache_q8, tly.d_v_cache_q8, tly.d_k_scale_b32, tly.d_v_scale_b32,
                    g.d_attn_part, dr.d_pos_m1, dr.n_head, nkv, g.max_hd, g.n_ctx, window);
            } else {
                gemma_flash_decode_split_q8_b32_kernel<512><<<dim3(dr.n_head, FA_SPLITS, 1), 32, 0, g.stream>>>(
                    dr.d_q, tly.d_k_cache_q8, tly.d_v_cache_q8, tly.d_k_scale_b32, tly.d_v_scale_b32,
                    g.d_attn_part, dr.d_pos_m1, dr.n_head, nkv, g.max_hd, g.n_ctx, window);
            }
        } else if (hd == 256) {
            gemma_flash_decode_split_q8_kernel<256><<<dim3(dr.n_head, FA_SPLITS, 1), 32, 0, g.stream>>>(
                dr.d_q, tly.d_k_cache_q8, tly.d_v_cache_q8, tly.d_k_scale, tly.d_v_scale,
                g.d_attn_part, dr.d_pos_m1, dr.n_head, nkv, g.max_hd, g.n_ctx, window);
        } else {
            gemma_flash_decode_split_q8_kernel<512><<<dim3(dr.n_head, FA_SPLITS, 1), 32, 0, g.stream>>>(
                dr.d_q, tly.d_k_cache_q8, tly.d_v_cache_q8, tly.d_k_scale, tly.d_v_scale,
                g.d_attn_part, dr.d_pos_m1, dr.n_head, nkv, g.max_hd, g.n_ctx, window);
        }
        gemma_flash_decode_combine_kernel<<<dim3(dr.n_head, 1, 1), 128, 0, g.stream>>>(
            g.d_attn_part, dr.d_att, hd, g.max_hd);
        draft_quant_q8_kernel<<<(dr.n_head * hd) >> 5, 32, 0, g.stream>>>(
            dr.d_att, dr.d_xq, dr.d_xsc, dr.d_xsa);
        launch_gemv(ly.wo, dr.d_xq, dr.d_xsc, dr.d_xsa, dr.d_o, nullptr, ly.wo.rows, g.stream);
        draft_post_add_scale_kernel<<<1, 256, 0, g.stream>>>(
            dr.d_x, dr.d_o, ly.d_post_attn, dm, dr.eps, 1.0f);
        // Dense GeGLU FFN
        draft_rmsnorm_q8_kernel<<<1, 256, 0, g.stream>>>(
            dr.d_x, ly.d_ffn_norm, dr.d_xq, dr.d_xsc, dr.d_xsa, dm, dr.eps);
        launch_gemv_dual(ly.wg, dr.d_gate, ly.wu, dr.d_up, dr.d_xq, dr.d_xsc, dr.d_xsa, g.stream);
        draft_geglu_q8_kernel<<<dr.n_ff >> 5, 32, 0, g.stream>>>(
            dr.d_gate, dr.d_up, dr.d_xq, dr.d_xsc, dr.d_xsa);
        launch_gemv(ly.wd, dr.d_xq, dr.d_xsc, dr.d_xsa, dr.d_y, nullptr, ly.wd.rows, g.stream);
        draft_post_add_scale_kernel<<<1, 256, 0, g.stream>>>(
            dr.d_x, dr.d_y, ly.d_post_ffw, dm, dr.eps, ly.layer_scale);
    }
    // 3. Final norm + post_proj (next h) + tied head (logits)
    draft_rmsnorm_q8_kernel<<<1, 256, 0, g.stream>>>(
        dr.d_x, dr.d_out_norm, dr.d_xq, dr.d_xsc, dr.d_xsa, dm, dr.eps);
    launch_gemv(dr.post, dr.d_xq, dr.d_xsc, dr.d_xsa, dr.d_h, nullptr, dr.post.rows, g.stream);
    launch_gemv(dr.head, dr.d_xq, dr.d_xsc, dr.d_xsa, dr.d_logits, dr.d_vocab_map, dr.n_eval, g.stream);
    // 4. GPU-resident argmax (+ optional softmax prob)
    draft_argmax_s1_kernel<<<256, 256, 0, g.stream>>>(
        dr.d_logits, dr.d_vocab_map, dr.n_eval, dr.d_blk_idx, dr.d_blk_val);
    draft_argmax_s2_kernel<<<1, 32, 0, g.stream>>>(
        dr.d_blk_idx, dr.d_blk_val, 256, dr.d_out_tok, dr.d_max_val);
    if (with_p) {
        draft_softsum_s1_kernel<<<256, 256, 0, g.stream>>>(
            dr.d_logits, dr.d_max_val, dr.n_eval, dr.d_soft_part);
        draft_softsum_s2_kernel<<<1, 32, 0, g.stream>>>(
            dr.d_soft_part, 256, dr.d_out_p);
    }
}

int misfit_gemma_cuda_draft_init(
    void* handle,
    int32_t n_layer,
    int32_t dm,
    int32_t dt,
    int32_t n_ff,
    int32_t n_head,
    int32_t nv,
    float eps,
    const CudaDraftMatDesc* pre,
    const CudaDraftMatDesc* post,
    const CudaDraftMatDesc* head,
    const float* out_norm,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<GemmaCuda*>(handle);
    if (!g->use_q8_kv) {
        set_err(err_buf, err_cap, "CUDA draft requires Q8_0 KV cache (MISFIT_CUDA_KV=q8)");
        return -1;
    }
    if (dt != g->d_model || n_head != g->n_head || nv != g->n_vocab || g->n_layer < 2 ||
        !g->layers[g->n_layer - 2].swa || g->layers[g->n_layer - 1].swa) {
        set_err(err_buf, err_cap, "CUDA draft incompatible with target geometry");
        return -1;
    }
    auto& dr = g->draft;
    dr.free_all();
    dr.dm = dm;
    dr.dt = dt;
    dr.n_ff = n_ff;
    dr.n_head = n_head;
    dr.nv = nv;
    dr.n_eval = nv;
    dr.eps = eps;
    dr.layers.resize(n_layer);

    if (!upload_draft_mat(dr.pre, *pre, err_buf, err_cap) ||
        !upload_draft_mat(dr.post, *post, err_buf, err_cap) ||
        !upload_draft_mat(dr.head, *head, err_buf, err_cap) ||
        !upload_vec(&dr.d_out_norm, out_norm, size_t(dm), err_buf, err_cap)) {
        dr.free_all();
        return -1;
    }
    const int max_qd = n_head * g->max_hd;
    const int max_k = std::max({ 2 * dt, max_qd, n_ff });
    bool ok = true;
    ok &= (cudaMalloc(&dr.d_h, size_t(dt) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_x, size_t(dm) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_q, size_t(max_qd) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_att, size_t(max_qd) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_o, size_t(dm) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_gate, size_t(n_ff) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_up, size_t(n_ff) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_y, size_t(dm) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_logits, size_t(nv) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_xq, size_t(max_k)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_xsc, size_t(max_k >> 5) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_xsa, size_t(max_k >> 5) * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_tok, sizeof(uint32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_pos_m1, sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_pos, sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_blk_idx, 256 * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_blk_val, 256 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_max_val, sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_soft_part, 256 * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_out_p, sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&dr.d_out_tok, sizeof(uint32_t)) == cudaSuccess);
    if (!ok) {
        dr.free_all();
        set_err(err_buf, err_cap, "cudaMalloc failed for draft scratch");
        return -1;
    }
    dr.loaded = 1;
    // Invalidate target m=1 argmax graph so it populates g.d_xn for subsequent draft steps
    if (g->exec_argmax) { cudaGraphExecDestroy(g->exec_argmax); g->exec_argmax = nullptr; }
    if (g->graph_argmax) { cudaGraphDestroy(g->graph_argmax); g->graph_argmax = nullptr; }
    std::fprintf(stderr, "gemma-cuda: GPU-resident assistant drafter initialized (%d layers, dm=%d, ff=%d, head_ty=%d)\n",
        n_layer, dm, n_ff, head->ty);
    return 0;
}

int misfit_gemma_cuda_draft_add_layer(
    void* handle,
    int32_t l,
    int32_t swa,
    int32_t hd,
    int32_t n_rot,
    float layer_scale,
    const float* attn_norm,
    const float* q_norm,
    const float* post_attn,
    const float* ffn_norm,
    const float* post_ffw,
    const CudaDraftMatDesc* wq,
    const CudaDraftMatDesc* wo,
    const CudaDraftMatDesc* wg,
    const CudaDraftMatDesc* wu,
    const CudaDraftMatDesc* wd,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<GemmaCuda*>(handle);
    auto& dr = g->draft;
    if (l < 0 || size_t(l) >= dr.layers.size()) {
        set_err(err_buf, err_cap, "draft layer index out of range");
        return -1;
    }
    auto& ly = dr.layers[l];
    ly.swa = swa;
    ly.hd = hd;
    ly.n_rot = n_rot;
    ly.layer_scale = layer_scale;
    const int dm = dr.dm;
    if (!upload_vec(&ly.d_attn_norm, attn_norm, dm, err_buf, err_cap) ||
        !upload_vec(&ly.d_q_norm, q_norm, hd, err_buf, err_cap) ||
        !upload_vec(&ly.d_post_attn, post_attn, dm, err_buf, err_cap) ||
        !upload_vec(&ly.d_ffn_norm, ffn_norm, dm, err_buf, err_cap) ||
        !upload_vec(&ly.d_post_ffw, post_ffw, dm, err_buf, err_cap) ||
        !upload_draft_mat(ly.wq, *wq, err_buf, err_cap) ||
        !upload_draft_mat(ly.wo, *wo, err_buf, err_cap) ||
        !upload_draft_mat(ly.wg, *wg, err_buf, err_cap) ||
        !upload_draft_mat(ly.wu, *wu, err_buf, err_cap) ||
        !upload_draft_mat(ly.wd, *wd, err_buf, err_cap)) {
        return -1;
    }
    return 0;
}

int misfit_gemma_cuda_draft_set_vocab_map(
    void* handle,
    const int32_t* ids,
    int32_t len,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<GemmaCuda*>(handle);
    auto& dr = g->draft;
    if (dr.d_vocab_map) { cudaFree(dr.d_vocab_map); dr.d_vocab_map = nullptr; }
    if (dr.exec_step) { cudaGraphExecDestroy(dr.exec_step); dr.exec_step = nullptr; }
    if (dr.graph_step) { cudaGraphDestroy(dr.graph_step); dr.graph_step = nullptr; }
    if (len > 0 && len < dr.nv && ids != nullptr) {
        if (!upload_vec(&dr.d_vocab_map, ids, size_t(len), err_buf, err_cap)) return -1;
        dr.n_eval = len;
    } else {
        dr.n_eval = dr.nv;
    }
    return 0;
}

int misfit_gemma_cuda_spec_round(
    void* handle,
    uint32_t tok0,
    int32_t pos0,
    int32_t n_draft_req,
    float p_min,
    uint32_t* out_acc_toks,
    int32_t* out_n_acc,
    uint32_t* out_next_tok,
    int32_t* out_n_drafted,
    float* out_draft_ms,
    float* out_verify_ms,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<GemmaCuda*>(handle);
    auto& dr = g->draft;
    if (!dr.loaded) { set_err(err_buf, err_cap, "draft not loaded"); return -1; }
    int n_draft = std::min(n_draft_req, std::min(7, g->n_ctx - pos0 - 1));
    if (pos0 <= 0) n_draft = 0;

    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    cudaEventRecord(ev0, g->stream);

    uint32_t block[8];
    block[0] = tok0;
    int nd = 0;
    if (n_draft > 0) {
        const bool with_p = (p_min > 0.0f);
        if (g->use_graphs && (!dr.exec_step || dr.graph_with_p != (with_p ? 1 : 0))) {
            if (dr.exec_step) { cudaGraphExecDestroy(dr.exec_step); dr.exec_step = nullptr; }
            if (dr.graph_step) { cudaGraphDestroy(dr.graph_step); dr.graph_step = nullptr; }
            cudaError_t e = cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeGlobal);
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "BeginCapture(draft)", e); return -1; }
            emit_draft_step(*g, with_p);
            e = cudaStreamEndCapture(g->stream, &dr.graph_step);
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "EndCapture(draft)", e); return -1; }
            e = cudaGraphInstantiate(&dr.exec_step, dr.graph_step, nullptr, nullptr, 0);
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "GraphInstantiate(draft)", e); return -1; }
            dr.graph_with_p = with_p ? 1 : 0;
        }
        const int32_t pos_m1 = pos0 - 1;
        cudaMemcpyAsync(dr.d_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
        cudaMemcpyAsync(dr.d_pos_m1, &pos_m1, sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
        uint32_t cur = tok0;
        for (int d = 0; d < n_draft; ++d) {
            cudaMemcpyAsync(dr.d_tok, &cur, sizeof(uint32_t), cudaMemcpyHostToDevice, g->stream);
            if (g->use_graphs) cudaGraphLaunch(dr.exec_step, g->stream);
            else emit_draft_step(*g, with_p);
            uint32_t dtok = 0;
            float dp = 1.0f;
            cudaMemcpyAsync(&dtok, dr.d_out_tok, sizeof(uint32_t), cudaMemcpyDeviceToHost, g->stream);
            if (with_p) cudaMemcpyAsync(&dp, dr.d_out_p, sizeof(float), cudaMemcpyDeviceToHost, g->stream);
            cudaStreamSynchronize(g->stream);
            if (with_p && dp < p_min) break;
            block[1 + nd] = dtok;
            ++nd;
            cur = dtok;
        }
    }
    cudaEventRecord(ev1, g->stream);

    if (nd == 0) {
        int32_t nxt = 0;
        if (misfit_gemma_cuda_forward_argmax(handle, tok0, pos0, &nxt, err_buf, err_cap) != 0) {
            cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
            return -1;
        }
        cudaMemcpyAsync(dr.d_h, g->d_xn, size_t(g->d_model) * sizeof(float), cudaMemcpyDeviceToDevice, g->stream);
        cudaEventRecord(ev2, g->stream);
        cudaEventSynchronize(ev2);
        *out_n_acc = 0;
        *out_next_tok = uint32_t(nxt);
        *out_n_drafted = 0;
    } else {
        const int nb = 1 + nd;
        cudaMemcpyAsync(g->d_tok_arr, block, size_t(nb) * sizeof(uint32_t), cudaMemcpyHostToDevice, g->stream);
        cudaMemcpyAsync(g->d_pos_in, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
        if (g->use_graphs && nb >= 2 && nb <= 8) {
            if (!g->exec_verify[nb]) {
                cudaError_t e = cudaStreamBeginCapture(g->stream, cudaStreamCaptureModeGlobal);
                if (e != cudaSuccess) { set_ce(err_buf, err_cap, "BeginCapture(verify)", e); return -1; }
                emit_forward_ops(*g, g->d_tok_arr, nb, nb, false, true);
                e = cudaStreamEndCapture(g->stream, &g->graph_verify[nb]);
                if (e != cudaSuccess) { set_ce(err_buf, err_cap, "EndCapture(verify)", e); return -1; }
                e = cudaGraphInstantiate(&g->exec_verify[nb], g->graph_verify[nb], nullptr, nullptr, 0);
                if (e != cudaSuccess) { set_ce(err_buf, err_cap, "GraphInstantiate(verify)", e); return -1; }
            }
            cudaGraphLaunch(g->exec_verify[nb], g->stream);
        } else {
            emit_forward_ops(*g, g->d_tok_arr, nb, nb, false, true);
        }
        int32_t preds[8] = {};
        cudaMemcpyAsync(preds, g->d_argmax_batch, size_t(nb) * sizeof(int32_t), cudaMemcpyDeviceToHost, g->stream);
        cudaEventRecord(ev2, g->stream);
        cudaEventSynchronize(ev2);
        int j_acc = 0;
        while (j_acc + 1 < nb && preds[j_acc] == int32_t(block[j_acc + 1])) {
            out_acc_toks[j_acc] = block[j_acc + 1];
            ++j_acc;
        }
        // Keep target's post-out_norm hidden state at j_acc directly in VRAM for next round!
        cudaMemcpyAsync(dr.d_h, g->d_xn + size_t(j_acc) * size_t(g->d_model),
                        size_t(g->d_model) * sizeof(float), cudaMemcpyDeviceToDevice, g->stream);
        cudaStreamSynchronize(g->stream);
        *out_n_acc = j_acc;
        *out_next_tok = uint32_t(preds[j_acc]);
        *out_n_drafted = nd;
    }
    float dm_ms = 0.0f, vm_ms = 0.0f;
    cudaEventElapsedTime(&dm_ms, ev0, ev1);
    cudaEventElapsedTime(&vm_ms, ev1, ev2);
    *out_draft_ms = dm_ms;
    *out_verify_ms = vm_ms;
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    return 0;
}

static void sync_active_slot_pointers(GemmaCuda* g, int slot_id) {
    if (g->slot_graphs.empty() || slot_id < 0 || slot_id >= int(g->slot_graphs.size())) return;
    if (slot_id == g->active_slot) return;
    // Save current active graph handles back into slot_graphs[active_slot]
    auto& prev_sg = g->slot_graphs[g->active_slot];
    prev_sg.graph_argmax = g->graph_argmax;
    prev_sg.exec_argmax = g->exec_argmax;
    prev_sg.graph_logits = g->graph_logits;
    prev_sg.exec_logits = g->exec_logits;
    prev_sg.graph_cap_logits_flag = g->graph_cap_logits_flag;
    for (int i = 0; i < 9; ++i) {
        prev_sg.graph_verify[i] = g->graph_verify[i];
        prev_sg.exec_verify[i] = g->exec_verify[i];
    }
    prev_sg.draft_graph_step = g->draft.graph_step;
    prev_sg.draft_exec_step = g->draft.exec_step;
    prev_sg.draft_graph_with_p = g->draft.graph_with_p;
    // Load target slot's graph handles & KV pointers
    auto& next_sg = g->slot_graphs[slot_id];
    g->graph_argmax = next_sg.graph_argmax;
    g->exec_argmax = next_sg.exec_argmax;
    g->graph_logits = next_sg.graph_logits;
    g->exec_logits = next_sg.exec_logits;
    g->graph_cap_logits_flag = next_sg.graph_cap_logits_flag;
    for (int i = 0; i < 9; ++i) {
        g->graph_verify[i] = next_sg.graph_verify[i];
        g->exec_verify[i] = next_sg.exec_verify[i];
    }
    g->draft.graph_step = next_sg.draft_graph_step;
    g->draft.exec_step = next_sg.draft_exec_step;
    g->draft.graph_with_p = next_sg.draft_graph_with_p;
    for (auto& ly : g->layers) {
        const auto& sk = ly.slot_kv[slot_id];
        ly.d_k_cache = sk.k_f16;
        ly.d_v_cache = sk.v_f16;
        ly.d_k_cache_q8 = sk.k_q8;
        ly.d_v_cache_q8 = sk.v_q8;
        ly.d_k_scale = sk.k_sf;
        ly.d_v_scale = sk.v_sf;
        ly.d_k_scale_b32 = sk.k_sb;
        ly.d_v_scale_b32 = sk.v_sb;
    }
    g->active_slot = slot_id;
}

int misfit_gemma_cuda_alloc_slots(void* handle, int32_t n_slots, char* err_buf, int err_cap) {
    auto* g = static_cast<GemmaCuda*>(handle);
    if (n_slots < 2 || n_slots > 8) {
        set_err(err_buf, err_cap, "alloc_slots requires 2..=8 slots");
        return -1;
    }
    if (g->n_slots >= n_slots) return 0;
    if (!g->d_slot_arr) {
        if (cudaMalloc(&g->d_slot_arr, 8 * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&g->d_pos_arr, 8 * sizeof(int32_t)) != cudaSuccess) {
            set_err(err_buf, err_cap, "cudaMalloc(slot/pos_arr) failed");
            return -1;
        }
    }
    g->slot_graphs.resize(n_slots);
    g->slot_graphs[0].graph_argmax = g->graph_argmax;
    g->slot_graphs[0].exec_argmax = g->exec_argmax;
    g->slot_graphs[0].graph_logits = g->graph_logits;
    g->slot_graphs[0].exec_logits = g->exec_logits;
    g->slot_graphs[0].graph_cap_logits_flag = g->graph_cap_logits_flag;
    for (int i = 0; i < 9; ++i) {
        g->slot_graphs[0].graph_verify[i] = g->graph_verify[i];
        g->slot_graphs[0].exec_verify[i] = g->exec_verify[i];
    }
    g->slot_graphs[0].draft_graph_step = g->draft.graph_step;
    g->slot_graphs[0].draft_exec_step = g->draft.exec_step;
    g->slot_graphs[0].draft_graph_with_p = g->draft.graph_with_p;
    for (auto& ly : g->layers) {
        const int hd = ly.swa ? g->hd_swa : g->hd_full;
        const int nkv = ly.swa ? g->kv_swa : g->kv_full;
        const size_t kv_elems = size_t(nkv) * size_t(ly.kv_cap) * size_t(hd);
        const size_t kv_rows = size_t(nkv) * size_t(ly.kv_cap);
        const size_t sc_elems = kv_rows * size_t(hd >> 5);
        ly.slot_kv.resize(n_slots);
        ly.slot_kv[0] = { ly.d_k_cache, ly.d_v_cache, ly.d_k_cache_q8, ly.d_v_cache_q8,
                          ly.d_k_scale, ly.d_v_scale, ly.d_k_scale_b32, ly.d_v_scale_b32 };
        for (int s = 1; s < n_slots; ++s) {
            auto& sk = ly.slot_kv[s];
            cudaError_t e = cudaSuccess;
            if (g->use_q8_kv) {
                e = cudaMalloc(&sk.k_q8, kv_elems * sizeof(int8_t));
                if (e == cudaSuccess) e = cudaMalloc(&sk.v_q8, kv_elems * sizeof(int8_t));
                if (e == cudaSuccess && g->q8_b32 == 2) {
                    e = cudaMalloc(&sk.k_sb, sc_elems * sizeof(__half));
                    if (e == cudaSuccess) e = cudaMalloc(&sk.v_sf, kv_rows * sizeof(float));
                } else if (e == cudaSuccess && g->q8_b32 == 1) {
                    e = cudaMalloc(&sk.k_sb, sc_elems * sizeof(__half));
                    if (e == cudaSuccess) e = cudaMalloc(&sk.v_sb, sc_elems * sizeof(__half));
                } else if (e == cudaSuccess) {
                    e = cudaMalloc(&sk.k_sf, kv_rows * sizeof(float));
                    if (e == cudaSuccess) e = cudaMalloc(&sk.v_sf, kv_rows * sizeof(float));
                }
            } else {
                e = cudaMalloc(&sk.k_f16, kv_elems * sizeof(__half));
                if (e == cudaSuccess) e = cudaMalloc(&sk.v_f16, kv_elems * sizeof(__half));
            }
            if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(slot_kv)", e); return -1; }
        }
        std::vector<__half*> kf(n_slots), vf(n_slots), ksb(n_slots), vsb(n_slots);
        std::vector<int8_t*> kq(n_slots), vq(n_slots);
        std::vector<float*> ksf(n_slots), vsf(n_slots);
        for (int s = 0; s < n_slots; ++s) {
            const auto& sk = ly.slot_kv[s];
            kf[s] = sk.k_f16; vf[s] = sk.v_f16; kq[s] = sk.k_q8; vq[s] = sk.v_q8;
            ksb[s] = sk.k_sb; vsb[s] = sk.v_sb; ksf[s] = sk.k_sf; vsf[s] = sk.v_sf;
        }
        if (!upload_vec(&ly.d_k_ptrs_f16, kf.data(), n_slots, err_buf, err_cap) ||
            !upload_vec(&ly.d_v_ptrs_f16, vf.data(), n_slots, err_buf, err_cap) ||
            !upload_vec(&ly.d_k_ptrs_q8, kq.data(), n_slots, err_buf, err_cap) ||
            !upload_vec(&ly.d_v_ptrs_q8, vq.data(), n_slots, err_buf, err_cap) ||
            !upload_vec(&ly.d_ks_ptrs_b32, ksb.data(), n_slots, err_buf, err_cap) ||
            !upload_vec(&ly.d_vs_ptrs_b32, vsb.data(), n_slots, err_buf, err_cap) ||
            !upload_vec(&ly.d_ks_ptrs_f32, ksf.data(), n_slots, err_buf, err_cap) ||
            !upload_vec(&ly.d_vs_ptrs_f32, vsf.data(), n_slots, err_buf, err_cap)) {
            return -1;
        }
    }
    g->n_slots = n_slots;
    g->active_slot = 0;
    return 0;
}

void misfit_gemma_cuda_bind_slot(void* handle, int32_t slot_id) {
    if (!handle) return;
    sync_active_slot_pointers(static_cast<GemmaCuda*>(handle), slot_id);
}

void misfit_gemma_cuda_sync_draft_hid(void* handle) {
    if (!handle) return;
    auto* g = static_cast<GemmaCuda*>(handle);
    if (g->draft.loaded && g->draft.d_h && g->d_xn) {
        cudaMemcpyAsync(g->draft.d_h, g->d_xn, size_t(g->d_model) * sizeof(float),
                        cudaMemcpyDeviceToDevice, g->stream);
    }
}

int misfit_gemma_cuda_forward_batch_slots(
    void* handle,
    const int32_t* h_slots,
    const uint32_t* h_tokens,
    const int32_t* h_positions,
    int32_t m,
    int32_t apply_softcap,
    float* h_logits_out,
    int32_t* h_argmax_out,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<GemmaCuda*>(handle);
    if (m <= 0 || m > 8) { set_err(err_buf, err_cap, "batch_slots requires 1..=8 tokens"); return -1; }
    if (g->n_slots < 2 || !g->d_slot_arr || !g->d_pos_arr) {
        set_err(err_buf, err_cap, "batch_slots requires alloc_slots >= 2");
        return -1;
    }
    for (int i = 0; i < m; ++i) {
        if (h_slots[i] < 0 || h_slots[i] >= g->n_slots || h_positions[i] < 0 || h_positions[i] >= g->n_ctx) {
            set_err(err_buf, err_cap, "batch_slots slot/pos out of bounds");
            return -1;
        }
    }
    const bool do_argmax = (h_logits_out == nullptr);
    cudaMemcpyAsync(g->d_slot_arr, h_slots, size_t(m) * sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
    cudaMemcpyAsync(g->d_tok_arr, h_tokens, size_t(m) * sizeof(uint32_t), cudaMemcpyHostToDevice, g->stream);
    cudaMemcpyAsync(g->d_pos_arr, h_positions, size_t(m) * sizeof(int32_t), cudaMemcpyHostToDevice, g->stream);
    emit_forward_ops(*g, g->d_tok_arr, m, m, apply_softcap != 0, do_argmax, true);
    if (do_argmax) {
        cudaMemcpyAsync(h_argmax_out, g->d_argmax_batch, size_t(m) * sizeof(int32_t), cudaMemcpyDeviceToHost, g->stream);
    } else {
        cudaMemcpyAsync(h_logits_out, g->d_logits, size_t(m) * size_t(g->n_vocab) * sizeof(float), cudaMemcpyDeviceToHost, g->stream);
    }
    cudaError_t e = cudaStreamSynchronize(g->stream);
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "batch_slots sync", e); return -1; }
    return 0;
}

void misfit_gemma_cuda_destroy(void* handle) {
    if (!handle) return;
    auto* g = static_cast<GemmaCuda*>(handle);
    if (g->stream) cudaStreamSynchronize(g->stream);
    if (!g->slot_graphs.empty()) {
        sync_active_slot_pointers(g, 0);
        for (size_t s = 0; s < g->slot_graphs.size(); ++s) {
            auto& sg = g->slot_graphs[s];
            if (sg.exec_argmax) cudaGraphExecDestroy(sg.exec_argmax);
            if (sg.graph_argmax) cudaGraphDestroy(sg.graph_argmax);
            if (sg.exec_logits) cudaGraphExecDestroy(sg.exec_logits);
            if (sg.graph_logits) cudaGraphDestroy(sg.graph_logits);
            for (int i = 0; i < 9; ++i) {
                if (sg.exec_verify[i]) cudaGraphExecDestroy(sg.exec_verify[i]);
                if (sg.graph_verify[i]) cudaGraphDestroy(sg.graph_verify[i]);
            }
            if (sg.draft_exec_step) cudaGraphExecDestroy(sg.draft_exec_step);
            if (sg.draft_graph_step) cudaGraphDestroy(sg.draft_graph_step);
        }
        g->exec_argmax = nullptr; g->graph_argmax = nullptr;
        g->exec_logits = nullptr; g->graph_logits = nullptr;
        for (int i = 0; i < 9; ++i) { g->exec_verify[i] = nullptr; g->graph_verify[i] = nullptr; }
        g->draft.exec_step = nullptr; g->draft.graph_step = nullptr;
    } else {
        if (g->exec_argmax) cudaGraphExecDestroy(g->exec_argmax);
        if (g->graph_argmax) cudaGraphDestroy(g->graph_argmax);
        if (g->exec_logits) cudaGraphExecDestroy(g->exec_logits);
        if (g->graph_logits) cudaGraphDestroy(g->graph_logits);
        for (int i = 0; i < 9; ++i) {
            if (g->exec_verify[i]) cudaGraphExecDestroy(g->exec_verify[i]);
            if (g->graph_verify[i]) cudaGraphDestroy(g->graph_verify[i]);
        }
    }
    g->draft.free_all();
    g->rabitq.free_all();
    if (g->d_slot_arr) cudaFree(g->d_slot_arr);
    if (g->d_pos_arr) cudaFree(g->d_pos_arr);
    for (auto& ly : g->layers) {
        if (ly.d_attn_norm) cudaFree(ly.d_attn_norm);
        if (ly.d_q_norm) cudaFree(ly.d_q_norm);
        if (ly.d_k_norm) cudaFree(ly.d_k_norm);
        if (ly.d_post_attn) cudaFree(ly.d_post_attn);
        if (ly.d_ffn_norm) cudaFree(ly.d_ffn_norm);
        if (ly.d_post_ffw) cudaFree(ly.d_post_ffw);
        free_mat(ly.wq); free_mat(ly.wk); free_mat(ly.wv); free_mat(ly.wo);
        free_mat(ly.wg); free_mat(ly.wu); free_mat(ly.wd);
        if (!ly.slot_kv.empty()) {
            for (auto& sk : ly.slot_kv) {
                if (sk.k_f16) cudaFree(sk.k_f16);
                if (sk.v_f16) cudaFree(sk.v_f16);
                if (sk.k_q8) cudaFree(sk.k_q8);
                if (sk.v_q8) cudaFree(sk.v_q8);
                if (sk.k_sf) cudaFree(sk.k_sf);
                if (sk.v_sf) cudaFree(sk.v_sf);
                if (sk.k_sb) cudaFree(sk.k_sb);
                if (sk.v_sb) cudaFree(sk.v_sb);
            }
            if (ly.d_k_ptrs_f16) cudaFree(ly.d_k_ptrs_f16);
            if (ly.d_v_ptrs_f16) cudaFree(ly.d_v_ptrs_f16);
            if (ly.d_k_ptrs_q8) cudaFree(ly.d_k_ptrs_q8);
            if (ly.d_v_ptrs_q8) cudaFree(ly.d_v_ptrs_q8);
            if (ly.d_ks_ptrs_b32) cudaFree(ly.d_ks_ptrs_b32);
            if (ly.d_vs_ptrs_b32) cudaFree(ly.d_vs_ptrs_b32);
            if (ly.d_ks_ptrs_f32) cudaFree(ly.d_ks_ptrs_f32);
            if (ly.d_vs_ptrs_f32) cudaFree(ly.d_vs_ptrs_f32);
        } else {
            if (ly.d_k_cache) cudaFree(ly.d_k_cache);
            if (ly.d_v_cache) cudaFree(ly.d_v_cache);
            if (ly.d_k_cache_q8) cudaFree(ly.d_k_cache_q8);
            if (ly.d_v_cache_q8) cudaFree(ly.d_v_cache_q8);
            if (ly.d_k_scale) cudaFree(ly.d_k_scale);
            if (ly.d_v_scale) cudaFree(ly.d_v_scale);
            if (ly.d_k_scale_b32) cudaFree(ly.d_k_scale_b32);
            if (ly.d_v_scale_b32) cudaFree(ly.d_v_scale_b32);
        }
    }
    free_mat(g->w_head);
    if (g->d_embd_q8) cudaFree(g->d_embd_q8);
    if (g->d_rope_freqs) cudaFree(g->d_rope_freqs);
    if (g->d_inv_freq_full) cudaFree(g->d_inv_freq_full);
    if (g->d_inv_freq_swa) cudaFree(g->d_inv_freq_swa);
    if (g->d_out_norm) cudaFree(g->d_out_norm);
    if (g->d_tok_in) cudaFree(g->d_tok_in);
    if (g->d_pos_in) cudaFree(g->d_pos_in);
    if (g->d_tok_arr) cudaFree(g->d_tok_arr);
    if (g->d_argmax_out) cudaFree(g->d_argmax_out);
    if (g->d_argmax_val) cudaFree(g->d_argmax_val);
    if (g->d_argmax_batch) cudaFree(g->d_argmax_batch);
    if (g->d_argmax_val_batch) cudaFree(g->d_argmax_val_batch);
    if (g->d_block_argmax_idx) cudaFree(g->d_block_argmax_idx);
    if (g->d_block_argmax_val) cudaFree(g->d_block_argmax_val);
    if (g->d_x) cudaFree(g->d_x);
    if (g->d_xn) cudaFree(g->d_xn);
    if (g->d_q) cudaFree(g->d_q);
    if (g->d_k) cudaFree(g->d_k);
    if (g->d_v) cudaFree(g->d_v);
    if (g->d_att) cudaFree(g->d_att);
    if (g->d_out) cudaFree(g->d_out);
    if (g->d_gate) cudaFree(g->d_gate);
    if (g->d_up) cudaFree(g->d_up);
    if (g->d_dall) cudaFree(g->d_dall);
    if (g->d_sk1) cudaFree(g->d_sk1);
    if (g->d_logits) cudaFree(g->d_logits);
    if (g->d_a8) cudaFree(g->d_a8);
    if (g->d_sx) cudaFree(g->d_sx);
    if (g->d_sum_a) cudaFree(g->d_sum_a);
    if (g->d_attn_part) cudaFree(g->d_attn_part);
    if (g->d_w_s8) cudaFree(g->d_w_s8);
    if (g->d_c32_a) cudaFree(g->d_c32_a);
    if (g->d_c32_b) cudaFree(g->d_c32_b);
    if (g->d_sx_row) cudaFree(g->d_sx_row);
    if (g->d_sa_row) cudaFree(g->d_sa_row);
    g->lt_ctx.destroy();
    if (g->stream) cudaStreamDestroy(g->stream);
    delete g;
}

} // extern "C"
