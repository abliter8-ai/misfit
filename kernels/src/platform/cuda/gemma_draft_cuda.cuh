// gemma_draft_cuda.cuh — Full-GPU-resident Gemma 4 12B assistant (gemma4-assistant) speculative drafter.
// Zero KV cache of its own: attends directly over target's layer n_layer-2 (SWA) and n_layer-1 (Full)
// Q8_0 KV caches in VRAM. Supports Q8_0 (ty=8) and Q4_0 (ty=2) weights, optional CUDA Graph capture,
// and optional draft vocabulary filtering (d_vocab_map).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "fitq2_decode.cuh"

namespace gemma_draft_cu {

struct DraftMatGpu {
    uint8_t* d_data = nullptr;
    int ty = 8; // 8 = Q8_0 (34B/32), 2 = Q4_0 (18B/32)
    int rows = 0;
    int cols = 0;
};

struct DraftLayerGpu {
    int swa = 1;
    int hd = 256;
    int n_rot = 256;
    float layer_scale = 1.0f;
    float* d_attn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_post_attn = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_post_ffw = nullptr;
    DraftMatGpu wq, wo, wg, wu, wd;
};

// ─── Quantized activation buffer (Q8 per 32-element block for dp4a) ────────

// Quantizes float x[0..n] -> int8 q8[0..n], float scale[0..n/32], int32 sum[0..n/32]
// grid = (n / 32, 1, 1), block = (32, 1, 1)
__global__ void draft_quant_q8_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ q8,
    float* __restrict__ sc,
    int32_t* __restrict__ sa
) {
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const float v = x[blk * 32 + lane];
    float amax = fitq2_cu::warp_max_f32(fabsf(v));
    const float s = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(v * inv)));
    q8[blk * 32 + lane] = int8_t(q);
    const int32_t sum = fitq2_cu::warp_sum_i32(q);
    if (lane == 0) {
        sc[blk] = s;
        sa[blk] = sum;
    }
}

// Builds [embd_q8[tok] * sqrt(dt); h] directly into d_cat and quantizes to Q8!
// grid = (2 * dt / 32, 1, 1), block = (32, 1, 1)
__global__ void draft_build_cat_q8_kernel(
    const uint8_t* __restrict__ embd_q8,
    const uint32_t* __restrict__ d_tok,
    const float* __restrict__ d_h,
    int8_t* __restrict__ cat_q8,
    float* __restrict__ cat_sc,
    int32_t* __restrict__ cat_sa,
    int dt,
    float emb_scale
) {
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const int dt_blk = dt >> 5;
    float v;
    if (blk < dt_blk) {
        const uint32_t tok = __ldg(d_tok);
        const uint8_t* row = embd_q8 + size_t(tok) * size_t(dt_blk) * 34ull;
        const uint8_t* bp = row + size_t(blk) * 34ull;
        __half dh;
        std::memcpy(&dh, bp, 2);
        v = __half2float(dh) * float(reinterpret_cast<const int8_t*>(bp + 2)[lane]) * emb_scale;
    } else {
        v = d_h[(blk - dt_blk) * 32 + lane];
    }
    float amax = fitq2_cu::warp_max_f32(fabsf(v));
    const float s = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(v * inv)));
    cat_q8[blk * 32 + lane] = int8_t(q);
    const int32_t sum = fitq2_cu::warp_sum_i32(q);
    if (lane == 0) {
        cat_sc[blk] = s;
        cat_sa[blk] = sum;
    }
}

// Fast RMSNorm -> Q8 directly (no intermediate float round-trip needed for layer norms!)
// block = (256, 1, 1), grid = (1, 1, 1), dim <= 1024
__global__ void draft_rmsnorm_q8_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    int8_t* __restrict__ q8,
    float* __restrict__ sc_out,
    int32_t* __restrict__ sa_out,
    int dim,
    float eps
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_blk = dim >> 5;
    __shared__ float sh[8];
    float ss = 0.0f;
    const int d4 = dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 v = x4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = fitq2_cu::warp_sum_f32(ss);
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sh[lane] : 0.0f;
        t = fitq2_cu::warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(dim) + eps);
    }
    __syncthreads();
    const float sc_n = sh[0];
    for (int blk = wid; blk < n_blk; blk += 8) {
        const int idx = blk * 32 + lane;
        const float v = x[idx] * sc_n * __ldg(&w[idx]);
        float amax = fitq2_cu::warp_max_f32(fabsf(v));
        const float s = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int32_t q = max(-127, min(127, __float2int_rn(v * inv)));
        q8[idx] = int8_t(q);
        const int32_t sum = fitq2_cu::warp_sum_i32(q);
        if (lane == 0) { sc_out[blk] = s; sa_out[blk] = sum; }
    }
}

// Fused GeGLU -> Q8 directly! grid = (n_ff / 32, 1, 1), block = (32, 1, 1)
__global__ void draft_geglu_q8_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    int8_t* __restrict__ q8,
    float* __restrict__ sc_out,
    int32_t* __restrict__ sa_out
) {
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const int idx = blk * 32 + lane;
    const float v = fitq2_cu::gelu_tanh_f32(gate[idx]) * up[idx];
    float amax = fitq2_cu::warp_max_f32(fabsf(v));
    const float s = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q = max(-127, min(127, __float2int_rn(v * inv)));
    q8[idx] = int8_t(q);
    const int32_t sum = fitq2_cu::warp_sum_i32(q);
    if (lane == 0) { sc_out[blk] = s; sa_out[blk] = sum; }
}

// Fused rms_norm(delta, post_w) + residual add + optional layer_scale
// grid = (1, 1, 1), block = (256, 1, 1)
__global__ void draft_post_add_scale_kernel(
    float* __restrict__ x,
    const float* __restrict__ delta,
    const float* __restrict__ post_w,
    int dim,
    float eps,
    float layer_scale
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sh[8];
    const int d4 = dim >> 2;
    const float4* d4p = reinterpret_cast<const float4*>(delta);
    float ss = 0.0f;
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 v = d4p[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = fitq2_cu::warp_sum_f32(ss);
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sh[lane] : 0.0f;
        t = fitq2_cu::warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(dim) + eps);
    }
    __syncthreads();
    const float sc = sh[0];
    float4* x4 = reinterpret_cast<float4*>(x);
    const float4* w4 = reinterpret_cast<const float4*>(post_w);
    for (int i = tid; i < d4; i += blockDim.x) {
        const float4 xv = x4[i];
        const float4 dv = d4p[i];
        const float4 wf = __ldg(&w4[i]);
        x4[i] = make_float4(
            (xv.x + dv.x * sc * wf.x) * layer_scale,
            (xv.y + dv.y * sc * wf.y) * layer_scale,
            (xv.z + dv.z * sc * wf.z) * layer_scale,
            (xv.w + dv.w * sc * wf.w) * layer_scale
        );
    }
}

// Per-head Q RMSNorm + NeoX RoPE at position *d_pos (matches gemma_mtp.rs!)
// grid = (n_head, 1, 1), block = (128, 1, 1)
__global__ void draft_q_prep_kernel(
    float* __restrict__ q,
    const float* __restrict__ q_norm,
    const float* __restrict__ inv_freq,
    const int32_t* __restrict__ d_pos,
    int hd,
    int n_rot,
    float eps
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int pos = __ldg(d_pos);
    const int half = n_rot >> 1;
    float* qh = q + size_t(h) * size_t(hd);
    extern __shared__ float sm[];
    __shared__ float sh[4];

    float ss = 0.0f;
    for (int i = tid; i < hd; i += blockDim.x) {
        const float v = qh[i];
        ss = fmaf(v, v, ss);
    }
    ss = fitq2_cu::warp_sum_f32(ss);
    if (lane == 0) sh[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 4) ? sh[lane] : 0.0f;
        t = fitq2_cu::warp_sum_f32(t);
        if (lane == 0) sh[0] = rsqrtf(t / float(hd) + eps);
    }
    __syncthreads();
    const float sc = sh[0];
    for (int i = tid; i < hd; i += blockDim.x) sm[i] = qh[i] * sc * __ldg(&q_norm[i]);
    __syncthreads();
    for (int i = tid; i < half; i += blockDim.x) {
        const float ang = float(pos) * __ldg(&inv_freq[i]);
        float s, c; sincosf(ang, &s, &c);
        const float a = sm[i], b = sm[i + half];
        qh[i] = a * c - b * s;
        qh[i + half] = a * s + b * c;
    }
    for (int i = n_rot + tid; i < hd; i += blockDim.x) qh[i] = sm[i];
}

// ─── High-bandwidth Q8_0 / Q4_0 dp4a GEMV (1 warp = 1 row, 4 warps/CTA) ────

__device__ __forceinline__ int32_t dp4a_s8(int32_t a, int32_t b, int32_t c) {
    int32_t d;
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float dot_q8_0_row(
    const uint8_t* __restrict__ w_row,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    int n_blk,
    int lane
) {
    float acc = 0.0f;
    for (int blk = lane; blk < n_blk; blk += 32) {
        const uint8_t* bp = w_row + size_t(blk) * 34ull;
        uint16_t dbits;
        std::memcpy(&dbits, bp, 2);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dbits));
        const int32_t* xp = reinterpret_cast<const int32_t*>(x_q8 + blk * 32);
        int32_t isum = 0;
        // 32 bytes unaligned (bp + 2 is 2-byte aligned, not 4-byte) -> byte/u32 safe pack
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t* p = bp + 2 + j * 4;
            const int32_t ww = int32_t(p[0]) | (int32_t(p[1]) << 8) | (int32_t(p[2]) << 16) | (int32_t(p[3]) << 24);
            isum = dp4a_s8(ww, __ldg(&xp[j]), isum);
        }
        acc = fmaf(float(isum), dw * __ldg(&x_sc[blk]), acc);
    }
    return fitq2_cu::warp_sum_f32(acc);
}

__device__ __forceinline__ float dot_q4_0_row(
    const uint8_t* __restrict__ w_row,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sa,
    int n_blk,
    int lane
) {
    float acc = 0.0f;
    for (int blk = lane; blk < n_blk; blk += 32) {
        const uint8_t* bp = w_row + size_t(blk) * 18ull;
        uint16_t dbits;
        std::memcpy(&dbits, bp, 2);
        const float dw = __half2float(*reinterpret_cast<const __half*>(&dbits));
        const int32_t* xp = reinterpret_cast<const int32_t*>(x_q8 + blk * 32);
        int32_t isum = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t* p = bp + 2 + j * 4;
            const uint32_t ww = uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
            const int32_t lo = int32_t(ww & 0x0F0F0F0Fu);
            const int32_t hi = int32_t((ww >> 4) & 0x0F0F0F0Fu);
            isum = dp4a_s8(lo, __ldg(&xp[j]), isum);
            isum = dp4a_s8(hi, __ldg(&xp[j + 4]), isum);
        }
        isum -= 8 * __ldg(&x_sa[blk]);
        acc = fmaf(float(isum), dw * __ldg(&x_sc[blk]), acc);
    }
    return fitq2_cu::warp_sum_f32(acc);
}

// Generic single-matrix GEMV (or optional vocab_map for filtered draft head!)
// grid = (ceil(rows / 4), 1, 1), block = (128, 1, 1)
template <int TY>
__global__ void draft_gemv_kernel(
    const uint8_t* __restrict__ w,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sa,
    float* __restrict__ dst,
    const int32_t* __restrict__ vocab_map, // nullable
    int rows,
    int cols
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_idx = blockIdx.x * 4 + wid;
    if (r_idx >= rows) return;
    const int r = vocab_map ? __ldg(&vocab_map[r_idx]) : r_idx;
    const int n_blk = cols >> 5;
    const size_t rb = size_t(n_blk) * (TY == 2 ? 18ull : 34ull);
    const uint8_t* wr = w + size_t(r) * rb;
    float s;
    if constexpr (TY == 2) s = dot_q4_0_row(wr, x_q8, x_sc, x_sa, n_blk, lane);
    else s = dot_q8_0_row(wr, x_q8, x_sc, n_blk, lane);
    if (lane == 0) dst[r_idx] = s;
}

// Dual-matrix GEMV (gate + up, or head + post) in 1 launch!
template <int TY>
__global__ void draft_gemv_dual_kernel(
    const uint8_t* __restrict__ w0, float* __restrict__ d0, int rows0,
    const uint8_t* __restrict__ w1, float* __restrict__ d1, int rows1,
    const int8_t* __restrict__ x_q8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sa,
    int cols
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gr = blockIdx.x * 4 + wid;
    if (gr >= rows0 + rows1) return;
    const bool is1 = gr >= rows0;
    const int r = is1 ? (gr - rows0) : gr;
    const uint8_t* w = is1 ? w1 : w0;
    float* dst = is1 ? d1 : d0;
    const int n_blk = cols >> 5;
    const size_t rb = size_t(n_blk) * (TY == 2 ? 18ull : 34ull);
    const uint8_t* wr = w + size_t(r) * rb;
    float s;
    if constexpr (TY == 2) s = dot_q4_0_row(wr, x_q8, x_sc, x_sa, n_blk, lane);
    else s = dot_q8_0_row(wr, x_q8, x_sc, n_blk, lane);
    if (lane == 0) dst[r] = s;
}

// Argmax + optional exact softmax probability of winning token (100% GPU-resident!)
// Stage 1: grid = (256, 1, 1), block = (256, 1, 1) -> writes block max & idx
__global__ void draft_argmax_s1_kernel(
    const float* __restrict__ logits,
    const int32_t* __restrict__ vocab_map,
    int n_eval,
    int32_t* __restrict__ blk_idx,
    float* __restrict__ blk_val
) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    float mv = -1e30f;
    int mi = 0;
    for (int i = bid * blockDim.x + tid; i < n_eval; i += gridDim.x * blockDim.x) {
        const float v = logits[i];
        if (v > mv) { mv = v; mi = vocab_map ? __ldg(&vocab_map[i]) : i; }
    }
    const int wid = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = mv; si[wid] = mi; }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? sv[lane] : -1e30f;
        int bi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { blk_val[bid] = bv; blk_idx[bid] = bi; }
    }
}

__global__ void draft_argmax_s2_kernel(
    const int32_t* __restrict__ blk_idx,
    const float* __restrict__ blk_val,
    int n_blk,
    uint32_t* __restrict__ out_tok,
    float* __restrict__ out_max
) {
    const int lane = threadIdx.x;
    float mv = -1e30f;
    int mi = 0;
    for (int i = lane; i < n_blk; i += 32) {
        const float v = blk_val[i];
        const int id = blk_idx[i];
        if (v > mv || (v == mv && id < mi)) { mv = v; mi = id; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, o);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (lane == 0) { *out_tok = uint32_t(mi); *out_max = mv; }
}

// Compute sum_i exp(logits[i] - max_v) into partial[bid], then 1/sum into out_p
__global__ void draft_softsum_s1_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ d_max,
    int n_eval,
    float* __restrict__ part
) {
    const float mx = __ldg(d_max);
    float s = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_eval; i += gridDim.x * blockDim.x) {
        s += __expf(logits[i] - mx);
    }
    s = fitq2_cu::warp_sum_f32(s);
    __shared__ float sh[8];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sh[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sh[lane] : 0.0f;
        t = fitq2_cu::warp_sum_f32(t);
        if (lane == 0) part[blockIdx.x] = t;
    }
}

__global__ void draft_softsum_s2_kernel(
    const float* __restrict__ part,
    int n_blk,
    float* __restrict__ out_p
) {
    const int lane = threadIdx.x;
    float s = 0.0f;
    for (int i = lane; i < n_blk; i += 32) s += part[i];
    s = fitq2_cu::warp_sum_f32(s);
    if (lane == 0) *out_p = (s > 0.0f) ? (1.0f / s) : 1.0f;
}

inline void launch_gemv(const DraftMatGpu& m, const int8_t* x_q8, const float* x_sc, const int32_t* x_sa,
                        float* dst, const int32_t* vmap, int rows_eval, cudaStream_t st) {
    const int blocks = (rows_eval + 3) >> 2;
    if (m.ty == 2) draft_gemv_kernel<2><<<blocks, 128, 0, st>>>(m.d_data, x_q8, x_sc, x_sa, dst, vmap, rows_eval, m.cols);
    else draft_gemv_kernel<8><<<blocks, 128, 0, st>>>(m.d_data, x_q8, x_sc, x_sa, dst, vmap, rows_eval, m.cols);
}

inline void launch_gemv_dual(const DraftMatGpu& m0, float* d0, const DraftMatGpu& m1, float* d1,
                             const int8_t* x_q8, const float* x_sc, const int32_t* x_sa, cudaStream_t st) {
    const int blocks = (m0.rows + m1.rows + 3) >> 2;
    if (m0.ty == m1.ty && m0.ty == 2) {
        draft_gemv_dual_kernel<2><<<blocks, 128, 0, st>>>(m0.d_data, d0, m0.rows, m1.d_data, d1, m1.rows, x_q8, x_sc, x_sa, m0.cols);
    } else if (m0.ty == m1.ty && m0.ty == 8) {
        draft_gemv_dual_kernel<8><<<blocks, 128, 0, st>>>(m0.d_data, d0, m0.rows, m1.d_data, d1, m1.rows, x_q8, x_sc, x_sa, m0.cols);
    } else {
        launch_gemv(m0, x_q8, x_sc, x_sa, d0, nullptr, m0.rows, st);
        launch_gemv(m1, x_q8, x_sc, x_sa, d1, nullptr, m1.rows, st);
    }
}

struct GemmaDraftGpu {
    int loaded = 0;
    int dm = 0;
    int dt = 0;
    int n_ff = 0;
    int n_head = 0;
    int nv = 0;
    int n_eval = 0; // nv, or vocab_map len if filtered
    float eps = 1e-6f;
    std::vector<DraftLayerGpu> layers;
    DraftMatGpu pre, post, head;
    float* d_out_norm = nullptr;
    int32_t* d_vocab_map = nullptr; // optional top-V filter

    // Scratch buffers
    float* d_h = nullptr;        // [dt]
    float* d_x = nullptr;        // [dm]
    float* d_q = nullptr;        // [max_qd]
    float* d_att = nullptr;      // [max_qd]
    float* d_o = nullptr;        // [dm]
    float* d_gate = nullptr;     // [n_ff]
    float* d_up = nullptr;       // [n_ff]
    float* d_y = nullptr;        // [dm]
    float* d_logits = nullptr;   // [nv]
    int8_t* d_xq = nullptr;      // [max(2*dt, max_qd, n_ff)]
    float* d_xsc = nullptr;      // [max_k/32]
    int32_t* d_xsa = nullptr;    // [max_k/32]
    uint32_t* d_tok = nullptr;   // [1] current input token
    int32_t* d_pos_m1 = nullptr; // [1] pos - 1 (for target KV read)
    int32_t* d_pos = nullptr;    // [1] pos (for RoPE)
    int32_t* d_blk_idx = nullptr;// [256]
    float* d_blk_val = nullptr;  // [256]
    float* d_max_val = nullptr;  // [1]
    float* d_soft_part = nullptr;// [256]
    float* d_out_p = nullptr;    // [1]
    uint32_t* d_out_tok = nullptr;// [1]

    cudaGraph_t graph_step = nullptr;
    cudaGraphExec_t exec_step = nullptr;
    int graph_with_p = -1;

    void free_mat(DraftMatGpu& m) {
        if (m.d_data) cudaFree(m.d_data);
        m = DraftMatGpu{};
    }

    void free_all() {
        if (exec_step) { cudaGraphExecDestroy(exec_step); exec_step = nullptr; }
        if (graph_step) { cudaGraphDestroy(graph_step); graph_step = nullptr; }
        for (auto& ly : layers) {
            if (ly.d_attn_norm) cudaFree(ly.d_attn_norm);
            if (ly.d_q_norm) cudaFree(ly.d_q_norm);
            if (ly.d_post_attn) cudaFree(ly.d_post_attn);
            if (ly.d_ffn_norm) cudaFree(ly.d_ffn_norm);
            if (ly.d_post_ffw) cudaFree(ly.d_post_ffw);
            free_mat(ly.wq); free_mat(ly.wo);
            free_mat(ly.wg); free_mat(ly.wu); free_mat(ly.wd);
        }
        layers.clear();
        free_mat(pre); free_mat(post); free_mat(head);
        auto cf = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        cf(d_out_norm); cf(d_vocab_map);
        cf(d_h); cf(d_x); cf(d_q); cf(d_att); cf(d_o); cf(d_gate); cf(d_up); cf(d_y); cf(d_logits);
        cf(d_xq); cf(d_xsc); cf(d_xsa);
        cf(d_tok); cf(d_pos_m1); cf(d_pos);
        cf(d_blk_idx); cf(d_blk_val); cf(d_max_val); cf(d_soft_part); cf(d_out_p); cf(d_out_tok);
        loaded = 0;
    }
};

} // namespace gemma_draft_cu
