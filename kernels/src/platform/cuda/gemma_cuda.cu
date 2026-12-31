// SPDX-License-Identifier: MIT OR Apache-2.0
// Full-GPU-resident dense Gemma 4 CUDA runtime for MISFIT (Blackwell sm_120 and sm_61+).
// Eliminates all per-layer CPU<->GPU round trips:
//   - All weights (token_embd Q8_0, 48-60 layers FITQ2 + norms + scalars, rope_freqs, output_norm, lm_head FTQ2)
//     and KV caches (FP16) stay resident in VRAM.
//   - Decode (m == 1) captures the entire forward pass + argmax into a single CUDA Graph reading (token_id, pos)
//     from device memory.
//   - Prefill (m > 1) executes 100% on GPU (with batched FITQ2 GEMM and causal/SWA FlashAttention).

#include "fitq2_decode.cuh"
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
};

struct LayerGpu {
    int swa = 1;
    int has_v = 1;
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
    // KV cache: [n_head_kv, n_ctx, head_dim] in FP16
    __half* d_k_cache = nullptr;
    __half* d_v_cache = nullptr;
};

constexpr int FA_SPLITS = 16;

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
    float* d_logits = nullptr;  // [max_logits_rows, n_vocab]
    int max_logits_rows = 1;

    // A8 activation staging (reused for every FITQ2 matmul)
    int8_t* d_a8 = nullptr;     // [max_m, max(d_model, max_qd, n_ff)]
    float* d_sx = nullptr;      // [max_m, max_k / a8_block]
    int32_t* d_sum_a = nullptr; // [max_m, max_k / a8_block]
    float* d_attn_part = nullptr; // [max_m_fa, n_head, FA_SPLITS, max_hd + 2] for Split-KV Flash-Decoding
    int max_hd = 0;
    int max_k = 0;
    int debug_no_fuse = 0;
    int use_rabitq = 0;
    rabitq_cu::RabitqHeadGpu rabitq;

    // Single stream + captured CUDA Graphs for m == 1 decode
    cudaStream_t stream = nullptr;
    cudaGraph_t graph_argmax = nullptr;
    cudaGraphExec_t exec_argmax = nullptr;
    cudaGraph_t graph_logits = nullptr;
    cudaGraphExec_t exec_logits = nullptr;
    int graph_cap_logits_flag = -1;
    int use_graphs = 1;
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

// Plain RMSNorm: out[t, :] = x[t, :] * rsqrt(mean(x^2) + eps) * w[:]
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

    double ss = 0.0;
    for (int i = tid; i < dim; i += blockDim.x) {
        const double v = double(xr[i]);
        ss += v * v;
    }
    // Block reduce double using shared memory
    __shared__ double sh[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 8; ++i) tot += sh[i];
        sh[0] = rsqrt(tot / double(dim) + double(eps));
    }
    __syncthreads();
    const float sc = float(sh[0]);
    for (int i = tid; i < dim; i += blockDim.x) {
        orow[i] = xr[i] * sc * __ldg(&w[i]);
    }
}

// Fused post_attention_norm + residual add: x += rms_norm(out, w, eps)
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

    double ss = 0.0;
    for (int i = tid; i < dim; i += blockDim.x) {
        const double v = double(orow[i]);
        ss += v * v;
    }
    __shared__ double sh[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 8; ++i) tot += sh[i];
        sh[0] = rsqrt(tot / double(dim) + double(eps));
    }
    __syncthreads();
    const float sc = float(sh[0]);
    for (int i = tid; i < dim; i += blockDim.x) {
        xr[i] += orow[i] * sc * __ldg(&w[i]);
    }
}

// Fused post_ffw_norm + residual add + layer_output_scale:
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

    double ss = 0.0;
    for (int i = tid; i < dim; i += blockDim.x) {
        const double v = double(dr[i]);
        ss += v * v;
    }
    __shared__ double sh[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 8; ++i) tot += sh[i];
        sh[0] = rsqrt(tot / double(dim) + double(eps));
    }
    __syncthreads();
    const float sc = float(sh[0]);
    for (int i = tid; i < dim; i += blockDim.x) {
        xr[i] = (xr[i] + dr[i] * sc * __ldg(&w[i])) * layer_scale;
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
    if (m == 1) {
        dim3 mgrid(nt_count, 1, 1);
        dim3 mblock(128, 1, 1);
        const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
        switch (mat.code_idx) {
            case 6:  gemma_fitq2_gemv_t_kernel<6, 16, 2><<<mgrid, mblock, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, d_out, mat.cols_k, mat.centre_x2, hu); break;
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
    const bool active = wid < n_blocks;
    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float ss = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float4 xf = __ldg(reinterpret_cast<const float4*>(x + c0));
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
            *reinterpret_cast<float4*>(xn_out + c0) = make_float4(v[0], v[1], v[2], v[3]);
        }
        warp_prep_a8_h128(v, suh_bits, q8_out, sx_out, sa_out, wid, lane, rot_in);
    }
}

// Fused post_norm + residual add (+ optional layer_scale) + NEXT RMSNorm + suh + H_128 WHT + A8 prep!
// Replaces 3 separate kernel launches (norm_add + norm + prep_a8) with 1 register-resident launch!
__global__ void gemma_post_add_next_norm_prep_reg_kernel(
    float* __restrict__ x,
    const float* __restrict__ delta,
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
    const bool active = wid < n_blocks;
    float xv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float dv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float ssd = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float4 xf = *reinterpret_cast<const float4*>(x + c0);
        const float4 df = *reinterpret_cast<const float4*>(delta + c0);
        xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
        dv[0] = df.x; dv[1] = df.y; dv[2] = df.z; dv[3] = df.w;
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
        *reinterpret_cast<float4*>(x + c0) = make_float4(xv[0], xv[1], xv[2], xv[3]);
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
            *reinterpret_cast<float4*>(xn_out + c0) = make_float4(v[0], v[1], v[2], v[3]);
        }
        warp_prep_a8_h128(v, suh_bits, q8_out, sx_out, sa_out, wid, lane, rot_in);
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
    switch (code_idx) {
        case 6:  RUN_MULTI_CODE_U2(6, 16); break;
        case 7:  RUN_MULTI_CODE_U2(7, 20); break;
        case 8:  RUN_MULTI_CODE_U2(8, 24); break;
        case 9:  RUN_MULTI_CODE_U2(9, 28); break;
        case 10: RUN_MULTI_CODE_U2(10, 32); break;
        case 12: RUN_MULTI_CODE_U2(12, 40); break;
        case 13: RUN_MULTI_CODE_U2(13, 44); break;
        case 14: RUN_MULTI_CODE_U2(14, 48); break;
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
    const int c0 = grp * 128 + lane * 4;
    float* ptr = e.dst + size_t(c0);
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
    const int stride = max_hd + 2;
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
    float2* dst_o2 = reinterpret_cast<float2*>(dst + 2);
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
    const int stride = max_hd + 2;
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
            if (sw[s] > 0.0f) acc = fmaf(sw[s], base[s * stride + 2 + i], acc);
        }
        oh[i] = acc * inv;
    }
}

void launch_rmsnorm_prep(const GemmaCuda& g, const float* x, const float* w, float* xn_out, const Fitq2MatGpu& mat) {
    const int nb = g.d_model >> 7;
    if (nb <= 32) {
        gemma_rmsnorm_prep_a8_reg_kernel<<<1, 1024, 0, g.stream>>>(
            x, w, xn_out, mat.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a, nb, g.d_model, g.eps, mat.rot_in);
    } else {
        gemma_rmsnorm_prep_a8_gen_kernel<<<1, 512, 0, g.stream>>>(
            x, w, xn_out, mat.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a, nb, g.d_model, g.eps, mat.rot_in);
    }
}

void launch_post_add_next_norm_prep(
    const GemmaCuda& g, float* x, const float* delta, const float* post_w, float layer_scale,
    const float* next_w, float* xn_out, const Fitq2MatGpu& mat
) {
    const int nb = g.d_model >> 7;
    if (nb <= 32) {
        gemma_post_add_next_norm_prep_reg_kernel<<<1, 1024, 0, g.stream>>>(
            x, delta, post_w, layer_scale, next_w, xn_out, mat.d_suh_bits, g.d_a8, g.d_sx, g.d_sum_a,
            nb, g.d_model, g.eps, mat.rot_in);
    } else {
        if (layer_scale == 1.0f) gemma_rmsnorm_add_kernel<<<1, 256, 0, g.stream>>>(x, delta, post_w, g.d_model, g.eps);
        else gemma_rmsnorm_add_scale_kernel<<<1, 256, 0, g.stream>>>(x, delta, post_w, g.d_model, g.eps, layer_scale);
        launch_rmsnorm_prep(g, x, next_w, xn_out, mat);
    }
}

// ─── Full Forward Graph Emission ────────────────────────────────────────────

void emit_forward_ops(GemmaCuda& g, const uint32_t* d_tokens, int m, int logit_m, bool apply_softcap, bool do_argmax) {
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

    if (m == 1 && !g.debug_no_fuse) {
        // Fused m==1 decode path: collapses ~1,100 launches down to ~290 and adds Split-KV Flash-Decoding!
        auto mk_job = [&](const Fitq2MatGpu& mat, float* dst, int start) -> MultiMatJob {
            int nts = mat.rows_n >> 4;
            return MultiMatJob{ mat.d_tiles, mat.d_srow, dst, start + nts, start, mat.code_idx, mat.w_words, mat.centre_x2, 0.5f * mat.unit };
        };
        auto mk_epi = [&](const Fitq2MatGpu& mat, float* dst, int start) -> MultiEpiJob {
            int ng = mat.rows_n >> 7;
            return MultiEpiJob{ dst, mat.d_svh_bits, mat.d_svh_zero, start, start + ng, mat.rot_out };
        };
        auto run_gemv_only = [&](const Fitq2MatGpu& mat, float* dst) {
            const int nt_count = mat.rows_n >> 4;
            const float hu = 0.5f * mat.unit;
            const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
            switch (mat.code_idx) {
                case 6:  gemma_fitq2_gemv_t_kernel<6, 16, 2><<<nt_count, 128, 0, g.stream>>>(mat.d_tiles, mat.d_srow, a8, g.d_sx, g.d_sum_a, dst, mat.cols_k, mat.centre_x2, hu); break;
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
            if (mat.rot_out == 128 || mat.d_svh_bits != nullptr || mat.d_svh_zero != nullptr) {
                fitq2_epilogue_warp_h128_kernel<<<((mat.rows_n >> 7) + 3) >> 2, 128, 0, g.stream>>>(
                    dst, mat.d_svh_bits, mat.d_svh_zero, mat.rows_n, mat.rot_out);
            }
        };

        for (int l = 0; l < g.n_layer; ++l) {
            const LayerGpu& ly = g.layers[l];
            const int hd = ly.swa ? g.hd_swa : g.hd_full;
            const int nkv = ly.swa ? g.kv_swa : g.kv_full;
            const int n_rot = ly.swa ? g.n_rot_swa : g.n_rot_full;
            const float base = ly.swa ? g.base_swa : g.base_full;
            const int window = ly.swa ? g.window : 0;
            const float* rf = ly.swa ? nullptr : g.d_rope_freqs;
            const bool need_qkv_xn = !(ly.qk_share_suh && (!ly.has_v || ly.qv_share_suh));
            const bool need_gu_xn = !ly.gu_share_suh;

            // Layer 0: rmsnorm + prep_a8; Layer l>0: already fused into previous layer's post_ffw_add_scale!
            mark(0);
            if (l == 0) {
                launch_rmsnorm_prep(g, g.d_x, ly.d_attn_norm, need_qkv_xn ? g.d_xn : nullptr, ly.wq);
            } else {
                const LayerGpu& prev = g.layers[l - 1];
                launch_post_add_next_norm_prep(g, g.d_x, g.d_dall, prev.d_post_ffw, prev.layer_scale,
                    ly.d_attn_norm, need_qkv_xn ? g.d_xn : nullptr, ly.wq);
            }
            mark(1); acc(0, 1, t_norm);

            // Q + K (+ V) fused multi-matrix GEMV when sharing suh!
            if (!need_qkv_xn) {
                const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
                MultiMatJob jq = mk_job(ly.wq, g.d_q, 0);
                MultiMatJob jk = mk_job(ly.wk, g.d_k, jq.nt_end);
                MultiMatJob jv = ly.has_v ? mk_job(ly.wv, g.d_v, jk.nt_end) : jk;
                const int total_nt = ly.has_v ? jv.nt_end : jk.nt_end;
                gemma_fitq2_multi3_gemv_kernel<<<total_nt, 128, 0, g.stream>>>(jq, jk, jv, ly.has_v, a8, g.d_sx, g.d_sum_a, dm);
                MultiEpiJob eq = mk_epi(ly.wq, g.d_q, 0);
                MultiEpiJob ek = mk_epi(ly.wk, g.d_k, eq.grp_end);
                MultiEpiJob evj = ly.has_v ? mk_epi(ly.wv, g.d_v, ek.grp_end) : ek;
                const int total_grp = ly.has_v ? evj.grp_end : ek.grp_end;
                fitq2_multi3_epilogue_warp_h128_kernel<<<(total_grp + 3) >> 2, 128, 0, g.stream>>>(eq, ek, evj, ly.has_v);
            } else {
                run_gemv_only(ly.wq, g.d_q);
                launch_fitq2_mat(g, ly.wk, g.d_xn, g.d_k, 1, false, nullptr);
                if (ly.has_v) launch_fitq2_mat(g, ly.wv, g.d_xn, g.d_v, 1, false, nullptr);
            }
            mark(2); acc(1, 2, t_qkv);

            gemma_qkv_prep_kv_kernel<<<dim3(g.n_head + nkv, 1, 1), 128, size_t(hd) * sizeof(float), g.stream>>>(
                g.d_q, g.d_k, ly.has_v ? g.d_v : nullptr, ly.d_q_norm, ly.d_k_norm,
                ly.swa ? g.d_inv_freq_swa : g.d_inv_freq_full,
                ly.d_k_cache, ly.d_v_cache, g.d_pos_in, g.n_head, nkv, hd, n_rot, g.n_ctx, g.eps);
            mark(3); acc(2, 3, t_qkvp);

            // Split-KV Flash-Decoding (256 warps across 36 SMs, __half2 loads, 0 barriers in KV loop!)
            gemma_flash_decode_split_kernel<<<dim3(g.n_head, FA_SPLITS, 1), 32, 0, g.stream>>>(
                g.d_q, ly.d_k_cache, ly.d_v_cache, g.d_attn_part, g.d_pos_in,
                g.n_head, nkv, hd, g.max_hd, g.n_ctx, window);
            gemma_flash_decode_combine_kernel<<<dim3(g.n_head, 1, 1), 128, 0, g.stream>>>(
                g.d_attn_part, g.d_att, hd, g.max_hd);
            mark(4); acc(3, 4, t_attn);

            launch_fitq2_mat(g, ly.wo, g.d_att, g.d_out, 1, false, nullptr);
            mark(5); acc(4, 5, t_wo);

            // Fused post_attn_norm_add + ffn_norm + prep_a8
            mark(6);
            launch_post_add_next_norm_prep(g, g.d_x, g.d_out, ly.d_post_attn, 1.0f,
                ly.d_ffn_norm, need_gu_xn ? g.d_xn : nullptr, ly.wg);
            mark(7); acc(6, 7, t_norm);

            // Gate + Up fused multi-matrix GEMV when sharing suh!
            if (!need_gu_xn) {
                const auto* a8 = reinterpret_cast<const uint4*>(g.d_a8);
                MultiMatJob jg = mk_job(ly.wg, g.d_gate, 0);
                MultiMatJob ju = mk_job(ly.wu, g.d_up, jg.nt_end);
                gemma_fitq2_multi3_gemv_kernel<<<ju.nt_end, 128, 0, g.stream>>>(jg, ju, ju, 0, a8, g.d_sx, g.d_sum_a, dm);
                MultiEpiJob eg = mk_epi(ly.wg, g.d_gate, 0);
                MultiEpiJob eu = mk_epi(ly.wu, g.d_up, eg.grp_end);
                fitq2_multi3_epilogue_warp_h128_kernel<<<(eu.grp_end + 3) >> 2, 128, 0, g.stream>>>(eg, eu, eu, 0);
            } else {
                run_gemv_only(ly.wg, g.d_gate);
                launch_fitq2_mat(g, ly.wu, g.d_xn, g.d_up, 1, false, nullptr);
            }
            mark(8); acc(7, 8, t_gu);

            launch_fitq2_mat(g, ly.wd, g.d_gate, g.d_dall, 1, true, g.d_up);
            mark(9); acc(8, 9, t_wd);
        }

        // Final layer post_ffw_norm_add_scale + out_norm + head prep_a8!
        const LayerGpu& last_ly = g.layers[g.n_layer - 1];
        const bool rq_on = do_argmax && g.use_rabitq && g.rabitq.d_code1_soa != nullptr;
        mark(0);
        launch_post_add_next_norm_prep(g, g.d_x, g.d_dall, last_ly.d_post_ffw, last_ly.layer_scale,
            g.d_out_norm, rq_on ? g.d_xn : nullptr, g.w_head);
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
        for (int l = 0; l < g.n_layer; ++l) {
            const LayerGpu& ly = g.layers[l];
            const int hd = ly.swa ? g.hd_swa : g.hd_full;
            const int nkv = ly.swa ? g.kv_swa : g.kv_full;
            const int n_rot = ly.swa ? g.n_rot_swa : g.n_rot_full;
            const float base = ly.swa ? g.base_swa : g.base_full;
            const int window = ly.swa ? g.window : 0;
            const float* rf = ly.swa ? nullptr : g.d_rope_freqs;

            // 1. Attention
            mark(0);
            gemma_rmsnorm_kernel<<<m, 256, 0, g.stream>>>(g.d_x, ly.d_attn_norm, g.d_xn, dm, g.eps);
            mark(1); acc(0, 1, t_norm);
            launch_fitq2_mat(g, ly.wq, g.d_xn, g.d_q, m, false, nullptr);
            launch_fitq2_mat(g, ly.wk, g.d_xn, g.d_k, m, false, nullptr);
            if (ly.has_v) {
                launch_fitq2_mat(g, ly.wv, g.d_xn, g.d_v, m, false, nullptr);
            }
            mark(2); acc(1, 2, t_qkv);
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
            mark(4); acc(3, 4, t_attn);
            launch_fitq2_mat(g, ly.wo, g.d_att, g.d_out, m, false, nullptr);
            mark(5); acc(4, 5, t_wo);
            gemma_rmsnorm_add_kernel<<<m, 256, 0, g.stream>>>(g.d_x, g.d_out, ly.d_post_attn, dm, g.eps);
            mark(6); acc(5, 6, t_norm);

            // 2. Dense GeGLU FFN
            gemma_rmsnorm_kernel<<<m, 256, 0, g.stream>>>(g.d_x, ly.d_ffn_norm, g.d_xn, dm, g.eps);
            mark(7); acc(6, 7, t_norm);
            launch_fitq2_mat(g, ly.wg, g.d_xn, g.d_gate, m, false, nullptr);
            launch_fitq2_mat(g, ly.wu, g.d_xn, g.d_up, m, false, nullptr);
            mark(8); acc(7, 8, t_gu);
            launch_fitq2_mat(g, ly.wd, g.d_gate, g.d_dall, m, true, g.d_up);
            mark(9); acc(8, 9, t_wd);
            gemma_rmsnorm_add_scale_kernel<<<m, 256, 0, g.stream>>>(
                g.d_x, g.d_dall, ly.d_post_ffw, dm, g.eps, ly.layer_scale);
            mark(0); acc(9, 0, t_norm);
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
        gemma_argmax_stage1_kernel<<<g.argmax_blocks, 256, 0, g.stream>>>(
            g.d_logits, g.n_vocab, g.d_block_argmax_idx, g.d_block_argmax_val);
        gemma_argmax_stage2_kernel<<<1, 32, 0, g.stream>>>(
            g.d_block_argmax_idx, g.d_block_argmax_val, g.argmax_blocks, g.d_argmax_out, g.d_argmax_val);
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

static bool upload_fitq2_mat(Fitq2MatGpu& dst, const CudaFitq2Desc& d, char* err, int ecap) {
    dst.code_idx = d.code_idx;
    dst.rows_n = d.rows_n;
    dst.cols_k = d.cols_k;
    dst.w_words = d.words_per_tile;
    dst.centre_x2 = d.centre_x2;
    dst.unit = d.unit;
    dst.rot_in = d.rot_in;
    dst.rot_out = d.rot_out;
    dst.flags = d.flags;
    if (!upload_vec(&dst.d_tiles, d.tiles, d.tiles_bytes / sizeof(uint32_t), err, ecap)) return false;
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
    ok &= (cudaMalloc(&g->d_logits, size_t(g->max_logits_rows) * size_t(n_vocab) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_a8, size_t(max_m) * size_t(g->max_k)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_sx, size_t(max_m) * size_t(g->max_k >> 7) * sizeof(float)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_sum_a, size_t(max_m) * size_t(g->max_k >> 7) * sizeof(int32_t)) == cudaSuccess);
    ok &= (cudaMalloc(&g->d_attn_part, size_t(8) * size_t(n_head) * size_t(FA_SPLITS) * size_t(g->max_hd + 2) * sizeof(float)) == cudaSuccess);
    if (!ok) {
        set_err(err_buf, err_cap, "cudaMalloc failed for GemmaCuda scratch buffers");
        delete g;
        return -1;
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
    if (!upload_fitq2_mat(ly.wq, *wq, err_buf, err_cap)) return -1;
    if (!upload_fitq2_mat(ly.wk, *wk, err_buf, err_cap)) return -1;
    if (has_v && wv != nullptr) {
        if (!upload_fitq2_mat(ly.wv, *wv, err_buf, err_cap)) return -1;
    }
    if (!upload_fitq2_mat(ly.wo, *wo, err_buf, err_cap)) return -1;
    if (!upload_fitq2_mat(ly.wg, *wg, err_buf, err_cap)) return -1;
    if (!upload_fitq2_mat(ly.wu, *wu, err_buf, err_cap)) return -1;
    if (!upload_fitq2_mat(ly.wd, *wd, err_buf, err_cap)) return -1;

    const size_t kv_elems = size_t(nkv) * size_t(g->n_ctx) * size_t(hd);
    cudaError_t e = cudaMalloc(&ly.d_k_cache, kv_elems * sizeof(__half));
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(k_cache)", e); return -1; }
    e = cudaMalloc(&ly.d_v_cache, kv_elems * sizeof(__half));
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMalloc(v_cache)", e); return -1; }
    if (layer_idx == g->n_layer - 1) {
        int sqkv = 0, sgu = 0;
        for (int i = 0; i < g->n_layer; ++i) {
            if (g->layers[i].qk_share_suh && (!g->layers[i].has_v || g->layers[i].qv_share_suh)) ++sqkv;
            if (g->layers[i].gu_share_suh) ++sgu;
        }
        std::fprintf(stderr, "gemma-cuda: shared suh qkv=%d/%d gu=%d/%d (no_fuse=%d)\n", sqkv, g->n_layer, sgu, g->n_layer, g->debug_no_fuse);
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
    cudaError_t e = cudaMemcpyAsync(out_tok, g->d_argmax_out, sizeof(int32_t), cudaMemcpyDeviceToHost, g->stream);
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaMemcpyAsync(argmax)", e); return -1; }
    e = cudaStreamSynchronize(g->stream);
    if (e != cudaSuccess) { set_ce(err_buf, err_cap, "cudaStreamSynchronize", e); return -1; }
    return 0;
}

void misfit_gemma_cuda_destroy(void* handle) {
    if (!handle) return;
    auto* g = static_cast<GemmaCuda*>(handle);
    if (g->stream) cudaStreamSynchronize(g->stream);
    if (g->exec_argmax) cudaGraphExecDestroy(g->exec_argmax);
    if (g->graph_argmax) cudaGraphDestroy(g->graph_argmax);
    g->rabitq.free_all();
    if (g->exec_logits) cudaGraphExecDestroy(g->exec_logits);
    if (g->graph_logits) cudaGraphDestroy(g->graph_logits);
    for (auto& ly : g->layers) {
        if (ly.d_attn_norm) cudaFree(ly.d_attn_norm);
        if (ly.d_q_norm) cudaFree(ly.d_q_norm);
        if (ly.d_k_norm) cudaFree(ly.d_k_norm);
        if (ly.d_post_attn) cudaFree(ly.d_post_attn);
        if (ly.d_ffn_norm) cudaFree(ly.d_ffn_norm);
        if (ly.d_post_ffw) cudaFree(ly.d_post_ffw);
        free_mat(ly.wq); free_mat(ly.wk); free_mat(ly.wv); free_mat(ly.wo);
        free_mat(ly.wg); free_mat(ly.wu); free_mat(ly.wd);
        if (ly.d_k_cache) cudaFree(ly.d_k_cache);
        if (ly.d_v_cache) cudaFree(ly.d_v_cache);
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
    if (g->d_logits) cudaFree(g->d_logits);
    if (g->d_a8) cudaFree(g->d_a8);
    if (g->d_sx) cudaFree(g->d_sx);
    if (g->d_sum_a) cudaFree(g->d_sum_a);
    if (g->d_attn_part) cudaFree(g->d_attn_part);
    if (g->stream) cudaStreamDestroy(g->stream);
    delete g;
}

} // extern "C"
