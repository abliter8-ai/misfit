// SPDX-License-Identifier: MIT OR Apache-2.0
// GPU-resident single-stream HIP M=1 decode graph for dense Qwen3.5 / Qwen3.8 / LFM3 FITQ 2.0 models.
// Mirrors MetalQwenGraph on Wave32 RDNA 3.5 (gfx1150 / gfx1151) with zero mid-layer host syncs,
// shared A8 activation prep across sibling projections, and zero duplicate weight uploads.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "rabitq_hip.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" void misfit_fitq2_hip_slab_ptrs(
    void* slab_handle,
    const uint32_t** out_tiles,
    const float** out_srow,
    const uint32_t** out_svh,
    const uint32_t** out_svh_zero,
    const uint32_t** out_suh,
    size_t* out_alloc_bytes);

extern "C" int misfit_fitq2_hip_launch_gemv_m1_on_stream(
    void* stream_ptr,
    void* slab_handle,
    int32_t code_idx,
    int32_t rows_n,
    int32_t cols_k,
    int32_t words_per_tile,
    int32_t centre_x2,
    float unit,
    int32_t a8_block,
    const int8_t* d_a8,
    const float* d_sx,
    const int32_t* d_sum_a,
    float* d_y);

namespace {

static void set_err(char* buf, int cap, const char* msg) {
    if (!buf || cap <= 0) return;
    std::snprintf(buf, static_cast<size_t>(cap), "%s", msg ? msg : "unknown hip qwen graph error");
}

static bool hip_ok(hipError_t err, const char* what, char* err_buf, int err_cap) {
    if (err == hipSuccess) return true;
    char tmp[256];
    std::snprintf(tmp, sizeof(tmp), "%s: %s (%d)", what, hipGetErrorString(err), static_cast<int>(err));
    set_err(err_buf, err_cap, tmp);
    return false;
}

__device__ __forceinline__ bool read_bit_dev(const uint32_t* bits, int idx) {
    return ((bits[idx >> 5] >> static_cast<uint32_t>(idx & 31)) & 1u) != 0u;
}

__device__ __forceinline__ void hadamard_sh_128(float* sh, uint32_t tid, int rot) {
    if (rot <= 1) return;
    const uint32_t mask = static_cast<uint32_t>(rot - 1);
    const uint32_t base = tid & ~mask;
    const uint32_t local = tid & mask;
    for (int h = 1; h < rot; h <<= 1) {
        __syncthreads();
        const uint32_t partner = base + (local ^ static_cast<uint32_t>(h));
        const float a = sh[tid];
        const float b = sh[partner];
        const float v = ((local & static_cast<uint32_t>(h)) == 0u) ? (a + b) : (b - a);
        __syncthreads();
        sh[tid] = v;
    }
    __syncthreads();
    sh[tid] *= rsqrtf(static_cast<float>(rot));
}

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_sum_all(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_max_all(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ int32_t wave32_sum_i32_all(int32_t v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Pure Wave32 register orthonormal H_128 Walsh-Hadamard transform (32 lanes x 4 floats).
// ZERO shared memory, ZERO __syncthreads().
__device__ __forceinline__ void wht128_wave32_inplace(float (&v)[4], uint32_t lane) {
    {
        float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
    }
    {
        float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
        v[0] = a0 + b0; v[2] = a0 - b0;
        v[1] = a1 + b1; v[3] = a1 - b1;
    }
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const bool hi = (lane & static_cast<uint32_t>(s)) != 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor(v[i], s, 32);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
    constexpr float INV_SQRT128 = 0.08838834764831843f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= INV_SQRT128;
}

// grid = (1), block = (256)
__global__ void __launch_bounds__(256) qwen_hip_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t n,
    float eps
) {
    const int tid = static_cast<int>(threadIdx.x);
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = x[i];
        ss = fmaf(v, v, ss);
    }
    __shared__ float sh[256];
    sh[tid] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float scale = rsqrtf(sh[0] / static_cast<float>(n) + eps);
    for (int i = tid; i < n; i += 256) {
        out[i] = x[i] * scale * w[i];
    }
}

// Sandwich norm + residual add: x[i] += rmsnorm(delta, w, eps)[i]
// grid = (1), block = (256)
__global__ void __launch_bounds__(256) qwen_hip_rmsnorm_add_f32(
    const float* __restrict__ delta,
    const float* __restrict__ w,
    float* __restrict__ x,
    int32_t n,
    float eps
) {
    const int tid = static_cast<int>(threadIdx.x);
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) {
        const float v = delta[i];
        ss = fmaf(v, v, ss);
    }
    __shared__ float sh[256];
    sh[tid] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float sc = rsqrtf(sh[0] / static_cast<float>(n) + eps);
    for (int i = tid; i < n; i += 256) {
        x[i] += delta[i] * sc * w[i];
    }
}

// Pure Wave32 A8 prep (1 warp = 128 elems, 4 warps/CTA). Zero LDS & zero barriers when rot_in == 128 or 1!
// grid = ((cols_k/128 + 3) / 4), block = (128)
__global__ void __launch_bounds__(128) qwen_hip_a8_prep_f32(
    const float* __restrict__ x,
    const uint32_t* __restrict__ suh,
    int8_t* __restrict__ q8_lin,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sum_out,
    int32_t n_blocks,
    int32_t rot_in,
    int32_t has_suh
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int blk = static_cast<int>(blockIdx.x) * 4 + wid;
    if (blk >= n_blocks) return;
    const int c0 = blk * 128 + static_cast<int>(lane) * 4;
    const float4 xf = *reinterpret_cast<const float4*>(x + c0);
    float v[4] = { xf.x, xf.y, xf.z, xf.w };
    if (has_suh != 0) {
        const uint32_t mask = (suh[c0 >> 5] >> static_cast<uint32_t>(c0 & 31)) & 0xFu;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((mask & (1u << i)) != 0u) v[i] = -v[i];
        }
    }
    if (rot_in == 128) {
        wht128_wave32_inplace(v, lane);
    } else if (rot_in > 1) {
        // Fallback for non-128 power-of-two rotations via lane butterfly
        for (int h = 1; h < rot_in; h <<= 1) {
            if (h == 1) {
                float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
                v[0] = a0 + b0; v[1] = a0 - b0; v[2] = a1 + b1; v[3] = a1 - b1;
            } else if (h == 2) {
                float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
                v[0] = a0 + b0; v[2] = a0 - b0; v[1] = a1 + b1; v[3] = a1 - b1;
            } else {
                const int s = h >> 2;
                const bool hi = (lane & static_cast<uint32_t>(s)) != 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p = __shfl_xor(v[i], s, 32);
                    v[i] = hi ? (p - v[i]) : (v[i] + p);
                }
            }
        }
        const float inv = rsqrtf(static_cast<float>(rot_in));
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= inv;
    }
    float mx = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    mx = wave32_max_all(mx);
    const float sx = mx * (1.0f / 127.0f);
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int8_t q[4];
    int32_t sa = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int32_t qi = static_cast<int32_t>(rintf(v[i] * inv));
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        q[i] = static_cast<int8_t>(qi);
        sa += qi;
    }
    sa = wave32_sum_i32_all(sa);
    const uint32_t packed = static_cast<uint32_t>(static_cast<uint8_t>(q[0]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(q[1])) << 8)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(q[2])) << 16)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(q[3])) << 24);
    *reinterpret_cast<uint32_t*>(q8_lin + c0) = packed;
    if (lane == 0u) {
        sx_out[blk] = sx;
        sum_out[blk] = sa;
    }
}

// Pure Wave32 output epilogue (1 warp = 128 elems, 4 warps/CTA). Zero LDS & zero barriers!
// grid = ((rows_n/128 + 3) / 4), block = (128)
__global__ void __launch_bounds__(128) qwen_hip_epilogue_f32(
    float* __restrict__ y,
    float* __restrict__ residual,
    const uint32_t* __restrict__ svh,
    const uint32_t* __restrict__ svh_zero,
    int32_t n_groups,
    int32_t rot_out,
    int32_t has_svh,
    int32_t has_zero,
    int32_t add_residual
) {
    const int wid = static_cast<int>(threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    const int grp = static_cast<int>(blockIdx.x) * 4 + wid;
    if (grp >= n_groups) return;
    const int c0 = grp * 128 + static_cast<int>(lane) * 4;
    const float4 yf = *reinterpret_cast<const float4*>(y + c0);
    float v[4] = { yf.x, yf.y, yf.z, yf.w };
    if (rot_out == 128) {
        wht128_wave32_inplace(v, lane);
    } else if (rot_out > 1) {
        for (int h = 1; h < rot_out; h <<= 1) {
            if (h == 1) {
                float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
                v[0] = a0 + b0; v[1] = a0 - b0; v[2] = a1 + b1; v[3] = a1 - b1;
            } else if (h == 2) {
                float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
                v[0] = a0 + b0; v[2] = a0 - b0; v[1] = a1 + b1; v[3] = a1 - b1;
            } else {
                const int s = h >> 2;
                const bool hi = (lane & static_cast<uint32_t>(s)) != 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p = __shfl_xor(v[i], s, 32);
                    v[i] = hi ? (p - v[i]) : (v[i] + p);
                }
            }
        }
        const float inv = rsqrtf(static_cast<float>(rot_out));
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= inv;
    }
    const uint32_t shift = static_cast<uint32_t>(c0 & 31);
    const uint32_t zmask = (has_zero != 0) ? ((svh_zero[c0 >> 5] >> shift) & 0xFu) : 0u;
    const uint32_t smask = (has_svh != 0) ? ((svh[c0 >> 5] >> shift) & 0xFu) : 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((zmask & (1u << i)) != 0u) v[i] = 0.0f;
        else if ((smask & (1u << i)) != 0u) v[i] = -v[i];
    }
    if (add_residual != 0) {
        float4 rv = *reinterpret_cast<const float4*>(residual + c0);
        rv.x += v[0]; rv.y += v[1]; rv.z += v[2]; rv.w += v[3];
        *reinterpret_cast<float4*>(residual + c0) = rv;
    } else {
        *reinterpret_cast<float4*>(y + c0) = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// grid = (nv), block = (256)
__global__ void __launch_bounds__(256) qwen_hip_beta_alpha_f32(
    const float* __restrict__ xn,
    const float* __restrict__ beta_w,
    const float* __restrict__ alpha_w,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_vec,
    float* __restrict__ beta,
    float* __restrict__ alpha,
    int32_t dm
) {
    const int hh = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int base = hh * dm;
    float sb = 0.0f;
    float sa = 0.0f;
    for (int i = tid; i < dm; i += 256) {
        const float xv = xn[i];
        sb = fmaf(beta_w[base + i], xv, sb);
        sa = fmaf(alpha_w[base + i], xv, sa);
    }
    __shared__ float sh_b[256];
    __shared__ float sh_a[256];
    sh_b[tid] = sb;
    sh_a[tid] = sa;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sh_b[tid] += sh_b[tid + s];
            sh_a[tid] += sh_a[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const float b = sh_b[0];
        const float al = sh_a[0] + dt_bias[hh];
        const float sp = (al > 20.0f) ? al : logf(1.0f + expf(al));
        beta[hh] = 1.0f / (1.0f + expf(-b));
        alpha[hh] = expf(sp * a_vec[hh]);
    }
}

// grid = (nkh), block = (128)
__global__ void __launch_bounds__(128) qwen_hip_deltanet_conv_f32(
    const float* __restrict__ mixed,
    const float* __restrict__ conv_taps,
    float* __restrict__ conv_state,
    float* __restrict__ cv_out,
    int32_t ds,
    int32_t nkh,
    int32_t nv,
    int32_t dc,
    int32_t cc,
    float eps
) {
    const int g = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int kd = nkh * ds;
    __shared__ float sh[128];

    for (int part = 0; part < 2; ++part) {
        const int c = (part == 0 ? 0 : kd) + g * ds + tid;
        float acc = conv_state[c] * conv_taps[c];
        for (int i = 1; i < dc - 1; ++i) {
            acc = fmaf(conv_state[i * cc + c], conv_taps[i * cc + c], acc);
        }
        const float cur = mixed[c];
        acc = fmaf(cur, conv_taps[(dc - 1) * cc + c], acc);
        for (int r = 0; r < dc - 2; ++r) {
            conv_state[r * cc + c] = conv_state[(r + 1) * cc + c];
        }
        if (dc >= 2) {
            conv_state[(dc - 2) * cc + c] = cur;
        }
        const float val = acc / (1.0f + expf(-acc));
        sh[tid] = val * val;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) sh[tid] += sh[tid + s];
            __syncthreads();
        }
        cv_out[c] = val * rsqrtf(sh[0] + eps);
    }

    for (int vh = g; vh < nv; vh += nkh) {
        const int c = 2 * kd + vh * ds + tid;
        float acc = conv_state[c] * conv_taps[c];
        for (int i = 1; i < dc - 1; ++i) {
            acc = fmaf(conv_state[i * cc + c], conv_taps[i * cc + c], acc);
        }
        const float cur = mixed[c];
        acc = fmaf(cur, conv_taps[(dc - 1) * cc + c], acc);
        for (int r = 0; r < dc - 2; ++r) {
            conv_state[r * cc + c] = conv_state[(r + 1) * cc + c];
        }
        if (dc >= 2) {
            conv_state[(dc - 2) * cc + c] = cur;
        }
        cv_out[c] = acc / (1.0f + expf(-acc));
    }
}

// grid = (nv), block = (128)
__global__ void __launch_bounds__(128) qwen_hip_deltanet_gdn_norm_f32(
    const float* __restrict__ cv,
    const float* __restrict__ z,
    const float* __restrict__ beta,
    const float* __restrict__ alpha,
    const float* __restrict__ norm_w,
    __half* __restrict__ ssm_state,
    float* __restrict__ att_out,
    int32_t ds,
    int32_t nkh,
    float eps
) {
    const int vh = static_cast<int>(blockIdx.x);
    const int j = static_cast<int>(threadIdx.x);
    const int kd = nkh * ds;
    const int kh = vh % nkh;

    __shared__ float sh_q[128];
    __shared__ float sh_k[128];
    sh_q[j] = cv[kh * ds + j];
    sh_k[j] = cv[kd + kh * ds + j];
    __syncthreads();

    const float al = alpha[vh];
    const float bt = beta[vh];
    const float vj = cv[2 * kd + vh * ds + j];
    __half* row = ssm_state + static_cast<size_t>(vh * ds + j) * static_cast<size_t>(ds);

    float pred = 0.0f;
    for (int i = 0; i < ds; ++i) {
        const float ri = __half2float(row[i]) * al;
        pred = fmaf(ri, sh_k[i], pred);
    }
    const float d = (vj - pred) * bt;
    float oj = 0.0f;
    for (int i = 0; i < ds; ++i) {
        const float ri = fmaf(d, sh_k[i], __half2float(row[i]) * al);
        row[i] = __float2half(ri);
        oj = fmaf(ri, sh_q[i], oj);
    }
    oj *= rsqrtf(static_cast<float>(ds));

    __shared__ float sh_o[128];
    sh_o[j] = oj * oj;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (j < s) sh_o[j] += sh_o[j + s];
        __syncthreads();
    }
    const float sc = rsqrtf(sh_o[0] / static_cast<float>(ds) + eps);
    const float zi = z[vh * ds + j];
    att_out[vh * ds + j] = (oj * sc * norm_w[j]) * (zi / (1.0f + expf(-zi)));
}

// grid = (nh + nkv), block = (256)
__global__ void __launch_bounds__(256) qwen_hip_attn_prep_f32(
    const float* __restrict__ big,
    const float* __restrict__ kk,
    const float* __restrict__ vv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ cs,
    const float* __restrict__ sn,
    float* __restrict__ q_out,
    float* __restrict__ g_out,
    __half* __restrict__ kv_k,
    __half* __restrict__ kv_v,
    int32_t hd,
    int32_t nh,
    int32_t n_rot,
    int32_t gated,
    int32_t pos,
    int32_t cap,
    float eps
) {
    const int tgid = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int half_rot = n_rot >> 1;
    __shared__ float sh[256];
    __shared__ float sh_ss[256];

    const bool is_q = tgid < nh;
    const int h = is_q ? tgid : (tgid - nh);

    float val = 0.0f;
    if (tid < hd) {
        if (is_q) {
            const int qs = gated != 0 ? (2 * hd) : hd;
            val = big[h * qs + tid];
            if (gated != 0) {
                g_out[h * hd + tid] = big[h * qs + hd + tid];
            }
        } else {
            val = kk[h * hd + tid];
        }
    }
    sh_ss[tid] = val * val;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh_ss[tid] += sh_ss[tid + s];
        __syncthreads();
    }
    const float sc = rsqrtf(sh_ss[0] / static_cast<float>(hd) + eps);
    if (tid < hd) {
        const float w = is_q ? q_norm[tid] : k_norm[tid];
        sh[tid] = val * sc * w;
    }
    __syncthreads();

    if (tid < hd) {
        float out_v = sh[tid];
        if (tid < half_rot) {
            const float a = sh[tid];
            const float b = sh[tid + half_rot];
            out_v = a * cs[tid] - b * sn[tid];
        } else if (tid < n_rot) {
            const int i = tid - half_rot;
            const float a = sh[i];
            const float b = sh[tid];
            out_v = b * cs[i] + a * sn[i];
        }
        if (is_q) {
            q_out[h * hd + tid] = out_v;
        } else {
            const size_t at = static_cast<size_t>(h * cap + pos) * static_cast<size_t>(hd) + static_cast<size_t>(tid);
            kv_k[at] = __float2half(out_v);
            kv_v[at] = __float2half(vv[h * hd + tid]);
        }
    }
}

// Zero-barrier Wave32 Flash-Decoding for short spans (1 wave/head, __half2 loads, 0 LDS, 0 __syncthreads).
// grid = (nh), block = (32)
__global__ void __launch_bounds__(32) qwen_hip_attn_gqa_f32(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    float* __restrict__ att,
    int32_t hd,
    int32_t nh,
    int32_t nkv,
    int32_t gated,
    int32_t pos_end,
    int32_t start_pos,
    int32_t cap
) {
    const int h = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int kvh = h / (nh / nkv);
    const float scale = rsqrtf(static_cast<float>(hd));
    const int hd2 = hd >> 1;
    const int n_it = hd2 >> 5; // hd=128 -> 2, hd=256 -> 4 (half2 per lane)
    float q0[4] = {0.f, 0.f, 0.f, 0.f};
    float q1[4] = {0.f, 0.f, 0.f, 0.f};
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const float* qp = q + h * hd;
    for (int j = 0; j < n_it; ++j) {
        const int c = (j * 32 + lane) * 2;
        q0[j] = qp[c] * scale;
        q1[j] = qp[c + 1] * scale;
    }

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    const size_t kv_base2 = static_cast<size_t>(kvh * cap) * static_cast<size_t>(hd2);
    const __half2* kv_k2 = reinterpret_cast<const __half2*>(kv_k) + kv_base2;
    const __half2* kv_v2 = reinterpret_cast<const __half2*>(kv_v) + kv_base2;

    for (int pos = start_pos; pos <= pos_end; ++pos) {
        const __half2* kp = kv_k2 + static_cast<size_t>(pos) * static_cast<size_t>(hd2);
        const __half2* vp = kv_v2 + static_cast<size_t>(pos) * static_cast<size_t>(hd2);
        float dot_qk = 0.0f;
        for (int j = 0; j < n_it; ++j) {
            const float2 kf = __half22float2(__ldg(kp + j * 32 + lane));
            dot_qk = fmaf(q0[j], kf.x, dot_qk);
            dot_qk = fmaf(q1[j], kf.y, dot_qk);
        }
        const float score = wave32_sum_all(dot_qk);
        const float m_new = fmaxf(m_cur, score);
        const float e_old = expf(m_cur - m_new);
        const float e_new = expf(score - m_new);
        l_cur = l_cur * e_old + e_new;
        for (int j = 0; j < n_it; ++j) {
            const float2 vf = __half22float2(__ldg(vp + j * 32 + lane));
            acc0[j] = fmaf(acc0[j], e_old, e_new * vf.x);
            acc1[j] = fmaf(acc1[j], e_old, e_new * vf.y);
        }
        m_cur = m_new;
    }

    const float inv_l = 1.0f / l_cur;
    for (int j = 0; j < n_it; ++j) {
        const int c = (j * 32 + lane) * 2;
        float o0 = acc0[j] * inv_l;
        float o1 = acc1[j] * inv_l;
        if (gated != 0) {
            const float g0 = gate[h * hd + c];
            const float g1 = gate[h * hd + c + 1];
            o0 *= 1.0f / (1.0f + expf(-g0));
            o1 *= 1.0f / (1.0f + expf(-g1));
        }
        att[h * hd + c] = o0;
        att[h * hd + c + 1] = o1;
    }
}

// Zero-barrier Wave32 Flash-Decoding split-K pass 1: 1 Wave32 per (h, sp), __half2 loads, 0 LDS, 0 __syncthreads!
// grid = (nh, n_splits), block = (32)
__global__ void __launch_bounds__(32) qwen_hip_attn_gqa_split_f32(
    const float* __restrict__ q,
    const __half* __restrict__ kv_k,
    const __half* __restrict__ kv_v,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t hd,
    int32_t nh,
    int32_t nkv,
    int32_t pos_end,
    int32_t start_pos,
    int32_t cap,
    int32_t n_splits
) {
    const int h = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int total = pos_end + 1 - start_pos;
    const int chunk = (total + n_splits - 1) / n_splits;
    const int p0 = start_pos + sp * chunk;
    const int p1 = (pos_end + 1 < p0 + chunk) ? (pos_end + 1) : (p0 + chunk);
    const int slot = h * n_splits + sp;
    const int hd2 = hd >> 1;
    const int n_it = hd2 >> 5;

    if (p0 >= p1) {
        if (lane == 0) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        float* po = part_o + static_cast<size_t>(slot) * static_cast<size_t>(hd);
        for (int j = 0; j < n_it; ++j) {
            const int c = (j * 32 + lane) * 2;
            po[c] = 0.0f; po[c + 1] = 0.0f;
        }
        return;
    }

    const int kvh = h / (nh / nkv);
    const float scale = rsqrtf(static_cast<float>(hd));
    float q0[4] = {0.f, 0.f, 0.f, 0.f};
    float q1[4] = {0.f, 0.f, 0.f, 0.f};
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};
    const float* qp = q + h * hd;
    for (int j = 0; j < n_it; ++j) {
        const int c = (j * 32 + lane) * 2;
        q0[j] = qp[c] * scale;
        q1[j] = qp[c + 1] * scale;
    }

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    const size_t kv_base2 = static_cast<size_t>(kvh * cap) * static_cast<size_t>(hd2);
    const __half2* kv_k2 = reinterpret_cast<const __half2*>(kv_k) + kv_base2;
    const __half2* kv_v2 = reinterpret_cast<const __half2*>(kv_v) + kv_base2;

    for (int pos = p0; pos < p1; ++pos) {
        const __half2* kp = kv_k2 + static_cast<size_t>(pos) * static_cast<size_t>(hd2);
        const __half2* vp = kv_v2 + static_cast<size_t>(pos) * static_cast<size_t>(hd2);
        float dot_qk = 0.0f;
        for (int j = 0; j < n_it; ++j) {
            const float2 kf = __half22float2(__ldg(kp + j * 32 + lane));
            dot_qk = fmaf(q0[j], kf.x, dot_qk);
            dot_qk = fmaf(q1[j], kf.y, dot_qk);
        }
        const float score = wave32_sum_all(dot_qk);
        const float m_new = fmaxf(m_cur, score);
        const float e_old = expf(m_cur - m_new);
        const float e_new = expf(score - m_new);
        l_cur = l_cur * e_old + e_new;
        for (int j = 0; j < n_it; ++j) {
            const float2 vf = __half22float2(__ldg(vp + j * 32 + lane));
            acc0[j] = fmaf(acc0[j], e_old, e_new * vf.x);
            acc1[j] = fmaf(acc1[j], e_old, e_new * vf.y);
        }
        m_cur = m_new;
    }

    if (lane == 0) {
        part_m[slot] = m_cur;
        part_l[slot] = l_cur;
    }
    float* po = part_o + static_cast<size_t>(slot) * static_cast<size_t>(hd);
    for (int j = 0; j < n_it; ++j) {
        const int c = (j * 32 + lane) * 2;
        po[c] = acc0[j]; po[c + 1] = acc1[j];
    }
}

// Flash-Decoding split-K pass 2 (merge): grid = (nh), block = (256)
__global__ void __launch_bounds__(256) qwen_hip_attn_gqa_merge_f32(
    const float* __restrict__ gate,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ att,
    int32_t hd,
    int32_t gated,
    int32_t n_splits
) {
    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid >= hd) return;

    float m_max = -INFINITY;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_max = fmaxf(m_max, part_m[h * n_splits + sp]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const int slot = h * n_splits + sp;
        const float l_s = part_l[slot];
        if (l_s > 0.0f) {
            const float w = expf(part_m[slot] - m_max);
            l_tot += l_s * w;
            o_tot += part_o[static_cast<size_t>(slot) * static_cast<size_t>(hd) + static_cast<size_t>(tid)] * w;
        }
    }
    float out_v = o_tot / l_tot;
    if (gated != 0) {
        const float gv = gate[h * hd + tid];
        out_v *= 1.0f / (1.0f + expf(-gv));
    }
    att[h * hd + tid] = out_v;
}

// grid = ((n + 255) / 256), block = (256)
__global__ void __launch_bounds__(256) qwen_hip_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int32_t n
) {
    const int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (gid < n) {
        const float g = gate[gid];
        out[gid] = (g / (1.0f + expf(-g))) * up[gid];
    }
}

// LFM3 gated causal short convolution (M=1): grid = ((dm + 255) / 256), block = (256)
__global__ void __launch_bounds__(256) qwen_hip_lfm3_shortconv_f32(
    const float* __restrict__ bcx,
    const float* __restrict__ conv_taps,
    float* __restrict__ conv_state,
    float* __restrict__ att_out,
    int32_t dm,
    int32_t dc
) {
    const int ch = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (ch >= dm) return;
    const int keep = dc - 1;
    const float bx = bcx[ch] * bcx[2 * dm + ch];
    float acc = 0.0f;
    for (int k = 0; k < keep; ++k) {
        acc = fmaf(conv_taps[k * dm + ch], conv_state[k * dm + ch], acc);
    }
    acc = fmaf(conv_taps[keep * dm + ch], bx, acc);
    for (int k = 0; k + 1 < keep; ++k) {
        conv_state[k * dm + ch] = conv_state[(k + 1) * dm + ch];
    }
    if (keep > 0) {
        conv_state[(keep - 1) * dm + ch] = bx;
    }
    att_out[ch] = bcx[dm + ch] * acc;
}

// LFM3 per-head sigmoid attention output gate: grid = (nh), block = (256)
__global__ void __launch_bounds__(256) qwen_hip_lfm3_head_gate_f32(
    const float* __restrict__ xn,
    const float* __restrict__ gate_w,
    float* __restrict__ att,
    int32_t dm,
    int32_t hd
) {
    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float sh[256];
    const float* gw = gate_w + static_cast<size_t>(h) * static_cast<size_t>(dm);
    float acc = 0.0f;
    for (int i = tid; i < dm; i += 256) {
        acc = fmaf(gw[i], xn[i], acc);
    }
    sh[tid] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float g = 1.0f / (1.0f + expf(-sh[0]));
    if (tid < hd) {
        att[h * hd + tid] *= g;
    }
}

// ============================================================================
// C ABI descriptors matching Rust `HipQwenGraph`
// ============================================================================

struct HipFitq2MatDesc {
    void* slab_handle;
    int32_t code_idx;
    int32_t rows_n;
    int32_t cols_k;
    int32_t words_per_tile;
    int32_t centre_x2;
    float unit;
    int32_t rot_in;
    int32_t rot_out;
};

struct HipQwenLayerDesc {
    int32_t is_attn;
    int32_t is_short_conv;
    int32_t gated;
    int32_t sliding;
    const float* attn_norm_ptr;
    const float* post_attn_norm_ptr;
    const float* ffn_norm_ptr;
    const float* post_ffn_norm_ptr;
    // DeltaNet / ShortConv
    HipFitq2MatDesc attn_qkv;
    HipFitq2MatDesc attn_gate;
    HipFitq2MatDesc ssm_out;
    const float* conv_taps_ptr;
    const float* dt_bias_ptr;
    const float* a_ptr;
    const float* beta_w_ptr;
    const float* alpha_w_ptr;
    const float* norm_w_ptr;
    // Full / Sliding Attention
    HipFitq2MatDesc attn_q;
    HipFitq2MatDesc attn_k;
    HipFitq2MatDesc attn_v;
    HipFitq2MatDesc attn_out;
    const float* q_norm_ptr;
    const float* k_norm_ptr;
    const float* head_gate_w_ptr;
    // Dense FFN
    HipFitq2MatDesc ffn_gate;
    HipFitq2MatDesc ffn_up;
    HipFitq2MatDesc ffn_down;
};

struct HipQwenConfig {
    int32_t n_layers;
    int32_t dm;
    int32_t n_ff;
    int32_t vocab;
    int32_t cap;
    float eps;
    int32_t ds;
    int32_t nkh;
    int32_t nv;
    int32_t dc;
    int32_t cc;
    int32_t hd;
    int32_t nh;
    int32_t nkv;
    int32_t n_rot;
    int32_t short_conv;
    int32_t sliding_window;
    int32_t n_rot_swa;
    const float* out_norm_ptr;
    HipFitq2MatDesc lm_head;
};

struct GpuMat {
    void* slab_handle = nullptr;
    int32_t code_idx = 0;
    int32_t rows_n = 0;
    int32_t cols_k = 0;
    int32_t words_per_tile = 0;
    int32_t centre_x2 = 0;
    float unit = 0.0f;
    int32_t rot_in = 1;
    int32_t rot_out = 1;
    const uint32_t* d_suh = nullptr;
    const uint32_t* d_svh = nullptr;
    const uint32_t* d_svh_zero = nullptr;
};

struct GpuLayer {
    bool is_attn = false;
    bool is_short_conv = false;
    bool sliding = false;
    int32_t gated = 0;
    float* d_attn_norm = nullptr;
    float* d_post_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_post_ffn_norm = nullptr;
    GpuMat attn_qkv, attn_gate, ssm_out;
    float* d_conv_taps = nullptr;
    float* d_dt_bias = nullptr;
    float* d_a_vec = nullptr;
    float* d_beta_w = nullptr;
    float* d_alpha_w = nullptr;
    float* d_norm_w = nullptr;
    float* d_conv_state = nullptr;
    size_t conv_state_bytes = 0;
    __half* d_ssm_state = nullptr;
    size_t ssm_state_bytes = 0;
    GpuMat attn_q, attn_k, attn_v, attn_out;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    float* d_head_gate_w = nullptr;
    __half* d_kv_k = nullptr;
    __half* d_kv_v = nullptr;
    size_t kv_bytes = 0;
    GpuMat ffn_gate, ffn_up, ffn_down;
};

struct HipQwenGraphImpl {
    HipQwenConfig cfg{};
    hipStream_t stream = nullptr;
    std::vector<void*> owned_dev_ptrs;
    std::vector<void*> owned_host_ptrs;

    float* d_out_norm = nullptr;
    GpuMat lm_head;
    std::vector<GpuLayer> layers;

    // Persistent device scratch
    float* d_x = nullptr;
    float* d_xn = nullptr;
    int8_t* d_a8_lin = nullptr;
    float* d_a8_sx = nullptr;
    int32_t* d_a8_sum = nullptr;
    float* d_mixed = nullptr;
    float* d_z = nullptr;
    float* d_beta = nullptr;
    float* d_alpha = nullptr;
    float* d_cv = nullptr;
    float* d_att = nullptr;
    float* d_out_tmp = nullptr;
    float* d_big = nullptr;
    float* d_kk = nullptr;
    float* d_vv = nullptr;
    float* d_q = nullptr;
    float* d_gate = nullptr;
    float* d_cs = nullptr;
    float* d_sn = nullptr;
    float* d_cs_swa = nullptr;
    float* d_sn_swa = nullptr;
    float* d_ffn_gate = nullptr;
    float* d_ffn_up = nullptr;
    float* d_ffn_mid = nullptr;
    float* d_logits = nullptr;
    float* d_attn_part_m = nullptr;
    float* d_attn_part_l = nullptr;
    float* d_attn_part_o = nullptr;

    // Pinned host staging for 1-sync step()
    float* h_x = nullptr;
    float* h_cs = nullptr;
    float* h_sn = nullptr;
    float* h_cs_swa = nullptr;
    float* h_sn_swa = nullptr;
    float* h_logits = nullptr;

    // Optional native Wave32 GPU Split-RaBitQ lm_head
    rabitq_hip::RabitqHeadGpu rq{};
    bool has_rq = false;
    int32_t* d_full_tok = nullptr;
    int32_t* h_full_tok = nullptr;

    void* alloc_dev(size_t bytes, char* err_buf, int err_cap) {
        if (bytes < 64) bytes = 64;
        void* p = nullptr;
        if (!hip_ok(hipMalloc(&p, bytes), "hipMalloc", err_buf, err_cap)) return nullptr;
        owned_dev_ptrs.push_back(p);
        return p;
    }

    float* upload_f32(const float* src, size_t count, char* err_buf, int err_cap) {
        if (!src || count == 0) return nullptr;
        const size_t bytes = count * sizeof(float);
        float* p = static_cast<float*>(alloc_dev(bytes, err_buf, err_cap));
        if (!p) return nullptr;
        if (!hip_ok(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice), "hipMemcpy H2D", err_buf, err_cap)) {
            return nullptr;
        }
        return p;
    }

    float* alloc_host_f32(size_t count, char* err_buf, int err_cap) {
        if (count < 16) count = 16;
        void* p = nullptr;
        if (!hip_ok(hipHostMalloc(&p, count * sizeof(float), hipHostMallocDefault), "hipHostMalloc", err_buf, err_cap)) {
            return nullptr;
        }
        owned_host_ptrs.push_back(p);
        return static_cast<float*>(p);
    }

    ~HipQwenGraphImpl() {
        if (stream) {
            (void)hipStreamSynchronize(stream);
            (void)hipStreamDestroy(stream);
        }
        if (has_rq) {
            rq.free_all();
            has_rq = false;
        }
        for (void* p : owned_dev_ptrs) {
            if (p) (void)hipFree(p);
        }
        for (void* p : owned_host_ptrs) {
            if (p) (void)hipHostFree(p);
        }
    }
};

static GpuMat build_gpu_mat(const HipFitq2MatDesc& d) {
    GpuMat m{};
    m.slab_handle = d.slab_handle;
    m.code_idx = d.code_idx;
    m.rows_n = d.rows_n;
    m.cols_k = d.cols_k;
    m.words_per_tile = d.words_per_tile;
    m.centre_x2 = d.centre_x2;
    m.unit = d.unit;
    m.rot_in = d.rot_in;
    m.rot_out = d.rot_out;
    if (d.slab_handle) {
        misfit_fitq2_hip_slab_ptrs(d.slab_handle, nullptr, nullptr, &m.d_svh, &m.d_svh_zero, &m.d_suh, nullptr);
    }
    return m;
}

struct A8CacheState {
    const float* x_in = nullptr;
    int32_t cols_k = 0;
    int32_t rot_in = 0;
    const uint32_t* d_suh = nullptr;
};

static int launch_fitq2_proj(
    HipQwenGraphImpl* g,
    const GpuMat& mat,
    const float* d_x_in,
    float* d_y_out,
    float* d_residual,
    bool add_residual,
    A8CacheState& a8_cache
) {
    const bool has_suh = (mat.d_suh != nullptr);
    if (a8_cache.x_in != d_x_in || a8_cache.cols_k != mat.cols_k
        || a8_cache.rot_in != mat.rot_in || a8_cache.d_suh != mat.d_suh) {
        const int32_t n_blk = mat.cols_k / 128;
        qwen_hip_a8_prep_f32<<<dim3((n_blk + 3) / 4, 1, 1), dim3(128, 1, 1), 0, g->stream>>>(
            d_x_in, mat.d_suh, g->d_a8_lin, g->d_a8_sx, g->d_a8_sum, n_blk, mat.rot_in, has_suh ? 1 : 0);
        a8_cache.x_in = d_x_in;
        a8_cache.cols_k = mat.cols_k;
        a8_cache.rot_in = mat.rot_in;
        a8_cache.d_suh = mat.d_suh;
    }

    int rc = misfit_fitq2_hip_launch_gemv_m1_on_stream(
        g->stream, mat.slab_handle, mat.code_idx, mat.rows_n, mat.cols_k, mat.words_per_tile,
        mat.centre_x2, mat.unit, 128, g->d_a8_lin, g->d_a8_sx, g->d_a8_sum, d_y_out);
    if (rc != 0) return rc;

    const bool has_svh = (mat.d_svh != nullptr);
    const bool has_zero = (mat.d_svh_zero != nullptr);
    if (mat.rot_out > 1 || has_svh || has_zero || add_residual) {
        const int32_t n_grp = mat.rows_n / 128;
        qwen_hip_epilogue_f32<<<dim3((n_grp + 3) / 4, 1, 1), dim3(128, 1, 1), 0, g->stream>>>(
            d_y_out, d_residual, mat.d_svh, mat.d_svh_zero,
            n_grp, mat.rot_out, has_svh ? 1 : 0, has_zero ? 1 : 0, add_residual ? 1 : 0);
    }
    return 0;
}

} // namespace

extern "C" {

int misfit_qwen_hip_create(
    const HipQwenConfig* cfg,
    const HipQwenLayerDesc* layers,
    void** out_graph,
    char* err_buf,
    int err_cap
) {
    if (!cfg || !layers || !out_graph) {
        set_err(err_buf, err_cap, "null argument to misfit_qwen_hip_create");
        return -1;
    }
    auto* g = new HipQwenGraphImpl();
    g->cfg = *cfg;
    if (!hip_ok(hipStreamCreateWithFlags(&g->stream, hipStreamNonBlocking), "hipStreamCreateWithFlags", err_buf, err_cap)) {
        delete g;
        return -1;
    }

    const size_t dm = static_cast<size_t>(cfg->dm);
    const size_t n_ff = static_cast<size_t>(cfg->n_ff);
    const size_t ds = static_cast<size_t>(cfg->ds);
    const size_t nv = static_cast<size_t>(cfg->nv);
    const size_t dc = static_cast<size_t>(cfg->dc);
    const size_t cc = static_cast<size_t>(cfg->cc);
    const size_t hd = static_cast<size_t>(cfg->hd);
    const size_t nh = static_cast<size_t>(cfg->nh);
    const size_t nkv = static_cast<size_t>(cfg->nkv);
    const size_t cap = static_cast<size_t>(cfg->cap);

    g->d_out_norm = g->upload_f32(cfg->out_norm_ptr, dm, err_buf, err_cap);
    if (!g->d_out_norm) { delete g; return -1; }
    g->lm_head = build_gpu_mat(cfg->lm_head);
    g->layers.resize(static_cast<size_t>(cfg->n_layers));

    for (int32_t l = 0; l < cfg->n_layers; ++l) {
        const auto& ld = layers[l];
        auto& gl = g->layers[l];
        gl.is_attn = (ld.is_attn != 0);
        gl.is_short_conv = (ld.is_short_conv != 0);
        gl.sliding = (ld.sliding != 0);
        gl.gated = ld.gated;
        gl.d_attn_norm = g->upload_f32(ld.attn_norm_ptr, dm, err_buf, err_cap);
        gl.d_ffn_norm = g->upload_f32(ld.ffn_norm_ptr, dm, err_buf, err_cap);
        if (ld.post_attn_norm_ptr) gl.d_post_attn_norm = g->upload_f32(ld.post_attn_norm_ptr, dm, err_buf, err_cap);
        if (ld.post_ffn_norm_ptr) gl.d_post_ffn_norm = g->upload_f32(ld.post_ffn_norm_ptr, dm, err_buf, err_cap);
        if (!gl.d_attn_norm || !gl.d_ffn_norm) { delete g; return -1; }
        gl.ffn_gate = build_gpu_mat(ld.ffn_gate);
        gl.ffn_up = build_gpu_mat(ld.ffn_up);
        gl.ffn_down = build_gpu_mat(ld.ffn_down);

        if (!gl.is_attn && gl.is_short_conv) {
            const size_t sc = static_cast<size_t>(cfg->short_conv);
            gl.attn_qkv = build_gpu_mat(ld.attn_qkv);
            gl.ssm_out = build_gpu_mat(ld.ssm_out);
            gl.d_conv_taps = g->upload_f32(ld.conv_taps_ptr, sc * dm, err_buf, err_cap);
            gl.conv_state_bytes = std::max<size_t>(1, sc > 0 ? sc - 1 : 0) * dm * sizeof(float);
            gl.d_conv_state = static_cast<float*>(g->alloc_dev(gl.conv_state_bytes, err_buf, err_cap));
            if (!gl.d_conv_taps || !gl.d_conv_state) { delete g; return -1; }
            (void)hipMemset(gl.d_conv_state, 0, gl.conv_state_bytes);
        } else if (!gl.is_attn) {
            gl.attn_qkv = build_gpu_mat(ld.attn_qkv);
            gl.attn_gate = build_gpu_mat(ld.attn_gate);
            gl.ssm_out = build_gpu_mat(ld.ssm_out);
            gl.d_conv_taps = g->upload_f32(ld.conv_taps_ptr, dc * cc, err_buf, err_cap);
            gl.d_dt_bias = g->upload_f32(ld.dt_bias_ptr, nv, err_buf, err_cap);
            gl.d_a_vec = g->upload_f32(ld.a_ptr, nv, err_buf, err_cap);
            gl.d_beta_w = g->upload_f32(ld.beta_w_ptr, nv * dm, err_buf, err_cap);
            gl.d_alpha_w = g->upload_f32(ld.alpha_w_ptr, nv * dm, err_buf, err_cap);
            gl.d_norm_w = g->upload_f32(ld.norm_w_ptr, ds, err_buf, err_cap);
            gl.conv_state_bytes = std::max<size_t>(1, dc > 0 ? dc - 1 : 0) * cc * sizeof(float);
            gl.ssm_state_bytes = nv * ds * ds * sizeof(__half);
            gl.d_conv_state = static_cast<float*>(g->alloc_dev(gl.conv_state_bytes, err_buf, err_cap));
            gl.d_ssm_state = static_cast<__half*>(g->alloc_dev(gl.ssm_state_bytes, err_buf, err_cap));
            if (!gl.d_conv_taps || !gl.d_dt_bias || !gl.d_a_vec || !gl.d_beta_w || !gl.d_alpha_w
                || !gl.d_norm_w || !gl.d_conv_state || !gl.d_ssm_state) {
                delete g;
                return -1;
            }
            (void)hipMemset(gl.d_conv_state, 0, gl.conv_state_bytes);
            (void)hipMemset(gl.d_ssm_state, 0, gl.ssm_state_bytes);
        } else {
            gl.attn_q = build_gpu_mat(ld.attn_q);
            gl.attn_k = build_gpu_mat(ld.attn_k);
            gl.attn_v = build_gpu_mat(ld.attn_v);
            gl.attn_out = build_gpu_mat(ld.attn_out);
            gl.d_q_norm = g->upload_f32(ld.q_norm_ptr, hd, err_buf, err_cap);
            gl.d_k_norm = g->upload_f32(ld.k_norm_ptr, hd, err_buf, err_cap);
            if (ld.head_gate_w_ptr) gl.d_head_gate_w = g->upload_f32(ld.head_gate_w_ptr, nh * dm, err_buf, err_cap);
            gl.kv_bytes = nkv * cap * hd * sizeof(__half);
            gl.d_kv_k = static_cast<__half*>(g->alloc_dev(gl.kv_bytes, err_buf, err_cap));
            gl.d_kv_v = static_cast<__half*>(g->alloc_dev(gl.kv_bytes, err_buf, err_cap));
            if (!gl.d_q_norm || !gl.d_k_norm || !gl.d_kv_k || !gl.d_kv_v) { delete g; return -1; }
            (void)hipMemset(gl.d_kv_k, 0, gl.kv_bytes);
            (void)hipMemset(gl.d_kv_v, 0, gl.kv_bytes);
        }
    }

    const size_t max_k = std::max({dm, n_ff, nv * ds, nh * hd});
    auto dev_f32 = [&](size_t n) -> float* {
        return static_cast<float*>(g->alloc_dev(std::max<size_t>(n, 16) * sizeof(float), err_buf, err_cap));
    };
    g->d_x = dev_f32(dm);
    g->d_xn = dev_f32(dm);
    g->d_a8_lin = static_cast<int8_t*>(g->alloc_dev(std::max<size_t>(max_k, 128), err_buf, err_cap));
    g->d_a8_sx = dev_f32(max_k / 128 + 1);
    g->d_a8_sum = static_cast<int32_t*>(g->alloc_dev((max_k / 128 + 1) * sizeof(int32_t), err_buf, err_cap));
    g->d_mixed = dev_f32(std::max(cc, 3 * dm));
    g->d_z = dev_f32(nv * ds);
    g->d_beta = dev_f32(nv);
    g->d_alpha = dev_f32(nv);
    g->d_cv = dev_f32(cc);
    g->d_att = dev_f32(std::max({dm, nv * ds, nh * hd}));
    g->d_out_tmp = dev_f32(dm);
    g->d_big = dev_f32(nh * hd * 2);
    g->d_kk = dev_f32(nkv * hd);
    g->d_vv = dev_f32(nkv * hd);
    g->d_q = dev_f32(nh * hd);
    g->d_gate = dev_f32(nh * hd);
    g->d_cs = dev_f32(static_cast<size_t>(cfg->n_rot) + 4);
    g->d_sn = dev_f32(static_cast<size_t>(cfg->n_rot) + 4);
    g->d_cs_swa = dev_f32(static_cast<size_t>(std::max(cfg->n_rot_swa, 4)) + 4);
    g->d_sn_swa = dev_f32(static_cast<size_t>(std::max(cfg->n_rot_swa, 4)) + 4);
    g->d_ffn_gate = dev_f32(n_ff);
    g->d_ffn_up = dev_f32(n_ff);
    g->d_ffn_mid = dev_f32(n_ff);
    g->d_logits = dev_f32(static_cast<size_t>(cfg->vocab));
    constexpr size_t kMaxSplits = 32;
    g->d_attn_part_m = dev_f32(nh * kMaxSplits);
    g->d_attn_part_l = dev_f32(nh * kMaxSplits);
    g->d_attn_part_o = dev_f32(nh * kMaxSplits * hd);

    g->h_x = g->alloc_host_f32(dm, err_buf, err_cap);
    g->h_cs = g->alloc_host_f32(static_cast<size_t>(cfg->n_rot) + 4, err_buf, err_cap);
    g->h_sn = g->alloc_host_f32(static_cast<size_t>(cfg->n_rot) + 4, err_buf, err_cap);
    g->h_cs_swa = g->alloc_host_f32(static_cast<size_t>(std::max(cfg->n_rot_swa, 4)) + 4, err_buf, err_cap);
    g->h_sn_swa = g->alloc_host_f32(static_cast<size_t>(std::max(cfg->n_rot_swa, 4)) + 4, err_buf, err_cap);
    g->h_logits = g->alloc_host_f32(static_cast<size_t>(cfg->vocab), err_buf, err_cap);

    if (!g->d_x || !g->d_logits || !g->d_attn_part_o || !g->h_x || !g->h_logits) {
        delete g;
        return -1;
    }

    *out_graph = g;
    return 0;
}

void misfit_qwen_hip_destroy(void* graph) {
    delete static_cast<HipQwenGraphImpl*>(graph);
}

void misfit_qwen_hip_clear_state(void* graph) {
    auto* g = static_cast<HipQwenGraphImpl*>(graph);
    if (!g) return;
    for (auto& gl : g->layers) {
        if (!gl.is_attn) {
            if (gl.d_conv_state) (void)hipMemsetAsync(gl.d_conv_state, 0, gl.conv_state_bytes, g->stream);
            if (gl.d_ssm_state) (void)hipMemsetAsync(gl.d_ssm_state, 0, gl.ssm_state_bytes, g->stream);
        } else {
            if (gl.d_kv_k) (void)hipMemsetAsync(gl.d_kv_k, 0, gl.kv_bytes, g->stream);
            if (gl.d_kv_v) (void)hipMemsetAsync(gl.d_kv_v, 0, gl.kv_bytes, g->stream);
        }
    }
    (void)hipStreamSynchronize(g->stream);
}

void misfit_qwen_hip_sync_rec_to_gpu(
    void* graph, int32_t l, const float* conv, size_t conv_len, const uint16_t* ssm, size_t ssm_len
) {
    auto* g = static_cast<HipQwenGraphImpl*>(graph);
    if (!g) return;
    auto& gl = g->layers[l];
    if (conv && conv_len > 0 && gl.d_conv_state) {
        (void)hipMemcpyAsync(gl.d_conv_state, conv, conv_len * sizeof(float), hipMemcpyHostToDevice, g->stream);
    }
    if (ssm && ssm_len > 0 && gl.d_ssm_state) {
        (void)hipMemcpyAsync(gl.d_ssm_state, ssm, ssm_len * sizeof(uint16_t), hipMemcpyHostToDevice, g->stream);
    }
    (void)hipStreamSynchronize(g->stream);
}

void misfit_qwen_hip_sync_rec_to_cpu(
    void* graph, int32_t l, float* conv, size_t conv_len, uint16_t* ssm, size_t ssm_len
) {
    auto* g = static_cast<HipQwenGraphImpl*>(graph);
    if (!g) return;
    auto& gl = g->layers[l];
    if (conv && conv_len > 0 && gl.d_conv_state) {
        (void)hipMemcpyAsync(conv, gl.d_conv_state, conv_len * sizeof(float), hipMemcpyDeviceToHost, g->stream);
    }
    if (ssm && ssm_len > 0 && gl.d_ssm_state) {
        (void)hipMemcpyAsync(ssm, gl.d_ssm_state, ssm_len * sizeof(uint16_t), hipMemcpyDeviceToHost, g->stream);
    }
    (void)hipStreamSynchronize(g->stream);
}

void misfit_qwen_hip_sync_kv_bulk_to_gpu(
    void* graph, int32_t l, int32_t kvh, int32_t npos, const uint16_t* k_f16, const uint16_t* v_f16
) {
    auto* g = static_cast<HipQwenGraphImpl*>(graph);
    if (!g || npos <= 0) return;
    auto& gl = g->layers[l];
    const size_t hd = static_cast<size_t>(g->cfg.hd);
    const size_t off = static_cast<size_t>(kvh) * static_cast<size_t>(g->cfg.cap) * hd;
    const size_t bytes = static_cast<size_t>(npos) * hd * sizeof(uint16_t);
    (void)hipMemcpyAsync(gl.d_kv_k + off, k_f16, bytes, hipMemcpyHostToDevice, g->stream);
    (void)hipMemcpyAsync(gl.d_kv_v + off, v_f16, bytes, hipMemcpyHostToDevice, g->stream);
    (void)hipStreamSynchronize(g->stream);
}

void misfit_qwen_hip_sync_kv_bulk_to_cpu(
    void* graph, int32_t l, int32_t kvh, int32_t npos, uint16_t* k_f16, uint16_t* v_f16
) {
    auto* g = static_cast<HipQwenGraphImpl*>(graph);
    if (!g || npos <= 0) return;
    auto& gl = g->layers[l];
    const size_t hd = static_cast<size_t>(g->cfg.hd);
    const size_t off = static_cast<size_t>(kvh) * static_cast<size_t>(g->cfg.cap) * hd;
    const size_t bytes = static_cast<size_t>(npos) * hd * sizeof(uint16_t);
    (void)hipMemcpyAsync(k_f16, gl.d_kv_k + off, bytes, hipMemcpyDeviceToHost, g->stream);
    (void)hipMemcpyAsync(v_f16, gl.d_kv_v + off, bytes, hipMemcpyDeviceToHost, g->stream);
    (void)hipStreamSynchronize(g->stream);
}

static int run_qwen_hip_trunk_async(
    HipQwenGraphImpl* g,
    const float* x_in,
    int32_t pos,
    const float* cs,
    const float* sn,
    const float* cs_swa,
    const float* sn_swa,
    char* err_buf,
    int err_cap
) {
    if (!g || !x_in) {
        set_err(err_buf, err_cap, "null argument to misfit_qwen_hip_step");
        return -1;
    }
    const auto& c = g->cfg;
    const size_t dm_bytes = static_cast<size_t>(c.dm) * sizeof(float);
    std::memcpy(g->h_x, x_in, dm_bytes);
    (void)hipMemcpyAsync(g->d_x, g->h_x, dm_bytes, hipMemcpyHostToDevice, g->stream);

    if (cs && sn && c.n_rot > 0) {
        const size_t hb = static_cast<size_t>(c.n_rot / 2) * sizeof(float);
        std::memcpy(g->h_cs, cs, hb);
        std::memcpy(g->h_sn, sn, hb);
        (void)hipMemcpyAsync(g->d_cs, g->h_cs, hb, hipMemcpyHostToDevice, g->stream);
        (void)hipMemcpyAsync(g->d_sn, g->h_sn, hb, hipMemcpyHostToDevice, g->stream);
    }
    if (cs_swa && sn_swa && c.n_rot_swa > 0) {
        const size_t hb = static_cast<size_t>(c.n_rot_swa / 2) * sizeof(float);
        std::memcpy(g->h_cs_swa, cs_swa, hb);
        std::memcpy(g->h_sn_swa, sn_swa, hb);
        (void)hipMemcpyAsync(g->d_cs_swa, g->h_cs_swa, hb, hipMemcpyHostToDevice, g->stream);
        (void)hipMemcpyAsync(g->d_sn_swa, g->h_sn_swa, hb, hipMemcpyHostToDevice, g->stream);
    }

    for (int32_t l = 0; l < c.n_layers; ++l) {
        const auto& gl = g->layers[l];
        A8CacheState a8_cache{};
        qwen_hip_rmsnorm_f32<<<dim3(1), dim3(256), 0, g->stream>>>(g->d_x, gl.d_attn_norm, g->d_xn, c.dm, c.eps);

        if (!gl.is_attn && gl.is_short_conv) {
            if (launch_fitq2_proj(g, gl.attn_qkv, g->d_xn, g->d_mixed, nullptr, false, a8_cache) != 0) {
                set_err(err_buf, err_cap, "qwen_hip shortconv in_proj failed");
                return -1;
            }
            qwen_hip_lfm3_shortconv_f32<<<dim3((c.dm + 255) / 256), dim3(256), 0, g->stream>>>(
                g->d_mixed, gl.d_conv_taps, gl.d_conv_state, g->d_att, c.dm, c.short_conv);
            a8_cache = {};
            if (gl.d_post_attn_norm) {
                if (launch_fitq2_proj(g, gl.ssm_out, g->d_att, g->d_out_tmp, nullptr, false, a8_cache) != 0) return -1;
                qwen_hip_rmsnorm_add_f32<<<dim3(1), dim3(256), 0, g->stream>>>(
                    g->d_out_tmp, gl.d_post_attn_norm, g->d_x, c.dm, c.eps);
            } else {
                if (launch_fitq2_proj(g, gl.ssm_out, g->d_att, g->d_out_tmp, g->d_x, true, a8_cache) != 0) return -1;
            }
        } else if (!gl.is_attn) {
            // DeltaNet layer (shares A8 prep across attn_qkv & attn_gate when suh/rot_in match!)
            if (launch_fitq2_proj(g, gl.attn_qkv, g->d_xn, g->d_mixed, nullptr, false, a8_cache) != 0) return -1;
            if (launch_fitq2_proj(g, gl.attn_gate, g->d_xn, g->d_z, nullptr, false, a8_cache) != 0) return -1;

            qwen_hip_beta_alpha_f32<<<dim3(c.nv), dim3(256), 0, g->stream>>>(
                g->d_xn, gl.d_beta_w, gl.d_alpha_w, gl.d_dt_bias, gl.d_a_vec, g->d_beta, g->d_alpha, c.dm);
            qwen_hip_deltanet_conv_f32<<<dim3(c.nkh), dim3(128), 0, g->stream>>>(
                g->d_mixed, gl.d_conv_taps, gl.d_conv_state, g->d_cv, c.ds, c.nkh, c.nv, c.dc, c.cc, c.eps);
            qwen_hip_deltanet_gdn_norm_f32<<<dim3(c.nv), dim3(128), 0, g->stream>>>(
                g->d_cv, g->d_z, g->d_beta, g->d_alpha, gl.d_norm_w, gl.d_ssm_state, g->d_att, c.ds, c.nkh, c.eps);

            a8_cache = {};
            if (launch_fitq2_proj(g, gl.ssm_out, g->d_att, g->d_out_tmp, g->d_x, true, a8_cache) != 0) return -1;
        } else {
            // Full or Sliding Attention layer (shares A8 prep across Q, K, V!)
            if (launch_fitq2_proj(g, gl.attn_q, g->d_xn, g->d_big, nullptr, false, a8_cache) != 0) return -1;
            if (launch_fitq2_proj(g, gl.attn_k, g->d_xn, g->d_kk, nullptr, false, a8_cache) != 0) return -1;
            if (launch_fitq2_proj(g, gl.attn_v, g->d_xn, g->d_vv, nullptr, false, a8_cache) != 0) return -1;

            const int32_t layer_n_rot = (gl.sliding && c.n_rot_swa > 0) ? c.n_rot_swa : c.n_rot;
            const float* cs_p = (gl.sliding && c.n_rot_swa > 0) ? g->d_cs_swa : g->d_cs;
            const float* sn_p = (gl.sliding && c.n_rot_swa > 0) ? g->d_sn_swa : g->d_sn;
            const int32_t start_pos = (gl.sliding && c.sliding_window > 0 && pos + 1 > c.sliding_window)
                ? (pos + 1 - c.sliding_window) : 0;
            const int32_t span = pos + 1 - start_pos;

            qwen_hip_attn_prep_f32<<<dim3(c.nh + c.nkv), dim3(256), 0, g->stream>>>(
                g->d_big, g->d_kk, g->d_vv, gl.d_q_norm, gl.d_k_norm, cs_p, sn_p,
                g->d_q, g->d_gate, gl.d_kv_k, gl.d_kv_v,
                c.hd, c.nh, layer_n_rot, gl.gated, pos, c.cap, c.eps);

            if (span > 256) {
                const int32_t n_splits = (span >= 1024) ? 32 : 16;
                qwen_hip_attn_gqa_split_f32<<<dim3(c.nh, n_splits), dim3(32), 0, g->stream>>>(
                    g->d_q, gl.d_kv_k, gl.d_kv_v, g->d_attn_part_m, g->d_attn_part_l, g->d_attn_part_o,
                    c.hd, c.nh, c.nkv, pos, start_pos, c.cap, n_splits);
                qwen_hip_attn_gqa_merge_f32<<<dim3(c.nh), dim3(256), 0, g->stream>>>(
                    g->d_gate, g->d_attn_part_m, g->d_attn_part_l, g->d_attn_part_o, g->d_att,
                    c.hd, gl.gated, n_splits);
            } else {
                qwen_hip_attn_gqa_f32<<<dim3(c.nh), dim3(32), 0, g->stream>>>(
                    g->d_q, g->d_gate, gl.d_kv_k, gl.d_kv_v, g->d_att,
                    c.hd, c.nh, c.nkv, gl.gated, pos, start_pos, c.cap);
            }

            if (gl.d_head_gate_w) {
                qwen_hip_lfm3_head_gate_f32<<<dim3(c.nh), dim3(256), 0, g->stream>>>(
                    g->d_xn, gl.d_head_gate_w, g->d_att, c.dm, c.hd);
            }

            a8_cache = {};
            if (gl.d_post_attn_norm) {
                if (launch_fitq2_proj(g, gl.attn_out, g->d_att, g->d_out_tmp, nullptr, false, a8_cache) != 0) return -1;
                qwen_hip_rmsnorm_add_f32<<<dim3(1), dim3(256), 0, g->stream>>>(
                    g->d_out_tmp, gl.d_post_attn_norm, g->d_x, c.dm, c.eps);
            } else {
                if (launch_fitq2_proj(g, gl.attn_out, g->d_att, g->d_out_tmp, g->d_x, true, a8_cache) != 0) return -1;
            }
        }

        // Dense FFN (shares A8 prep across ffn_gate & ffn_up!)
        a8_cache = {};
        qwen_hip_rmsnorm_f32<<<dim3(1), dim3(256), 0, g->stream>>>(g->d_x, gl.d_ffn_norm, g->d_xn, c.dm, c.eps);
        if (launch_fitq2_proj(g, gl.ffn_gate, g->d_xn, g->d_ffn_gate, nullptr, false, a8_cache) != 0) return -1;
        if (launch_fitq2_proj(g, gl.ffn_up, g->d_xn, g->d_ffn_up, nullptr, false, a8_cache) != 0) return -1;
        qwen_hip_swiglu_f32<<<dim3((c.n_ff + 255) / 256), dim3(256), 0, g->stream>>>(
            g->d_ffn_gate, g->d_ffn_up, g->d_ffn_mid, c.n_ff);

        a8_cache = {};
        if (gl.d_post_ffn_norm) {
            if (launch_fitq2_proj(g, gl.ffn_down, g->d_ffn_mid, g->d_out_tmp, nullptr, false, a8_cache) != 0) return -1;
            qwen_hip_rmsnorm_add_f32<<<dim3(1), dim3(256), 0, g->stream>>>(
                g->d_out_tmp, gl.d_post_ffn_norm, g->d_x, c.dm, c.eps);
        } else {
            if (launch_fitq2_proj(g, gl.ffn_down, g->d_ffn_mid, g->d_out_tmp, g->d_x, true, a8_cache) != 0) return -1;
        }
    }

    return 0;
}

int misfit_qwen_hip_step(
    void* graph,
    const float* x_in,
    int32_t pos,
    const float* cs,
    const float* sn,
    const float* cs_swa,
    const float* sn_swa,
    float* logits_out,
    int32_t want_logits,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<HipQwenGraphImpl*>(graph);
    if (run_qwen_hip_trunk_async(g, x_in, pos, cs, sn, cs_swa, sn_swa, err_buf, err_cap) != 0) {
        return -1;
    }
    const auto& c = g->cfg;
    if (want_logits != 0) {
        A8CacheState a8_cache{};
        qwen_hip_rmsnorm_f32<<<dim3(1), dim3(256), 0, g->stream>>>(g->d_x, g->d_out_norm, g->d_xn, c.dm, c.eps);
        if (launch_fitq2_proj(g, g->lm_head, g->d_xn, g->d_logits, nullptr, false, a8_cache) != 0) return -1;
        if (logits_out != nullptr) {
            const size_t lb = static_cast<size_t>(c.vocab) * sizeof(float);
            (void)hipMemcpyAsync(g->h_logits, g->d_logits, lb, hipMemcpyDeviceToHost, g->stream);
        }
    }

    if (!hip_ok(hipGetLastError(), "qwen_hip_step launch", err_buf, err_cap)) return -1;
    if (!hip_ok(hipStreamSynchronize(g->stream), "qwen_hip_step sync", err_buf, err_cap)) return -1;

    if (want_logits != 0 && logits_out != nullptr) {
        std::memcpy(logits_out, g->h_logits, static_cast<size_t>(c.vocab) * sizeof(float));
    }
    return 0;
}

struct HipRabitqHeadDesc {
    int32_t rows;
    int32_t dm;
    int32_t rank;
    int32_t exact_mode;
    float z_thresh;
    const float* u;
    const uint8_t* p_q8;
    const float* e_pq;
    const uint32_t* rot_s1;
    const uint32_t* rot_s2;
    const uint32_t* rot_perm;
    const uint8_t* code1;
    const uint16_t* popcnt1;
    const float* scale1;
    const float* sigma1;
    const float* norm_perp;
};

static bool upload_rq_buf(void** dst, const void* src, size_t bytes, const char* what, char* err_buf, int err_cap) {
    if (bytes < 16) bytes = 16;
    if (!hip_ok(hipMalloc(dst, bytes), what, err_buf, err_cap)) return false;
    if (src) {
        if (!hip_ok(hipMemcpy(*dst, src, bytes, hipMemcpyHostToDevice), what, err_buf, err_cap)) return false;
    } else {
        (void)hipMemset(*dst, 0, bytes);
    }
    return true;
}

int misfit_qwen_hip_set_rabitq(
    void* graph,
    const HipRabitqHeadDesc* d,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<HipQwenGraphImpl*>(graph);
    if (!g || !d) {
        set_err(err_buf, err_cap, "null argument to misfit_qwen_hip_set_rabitq");
        return -1;
    }
    if (d->rows != g->cfg.vocab || d->dm != g->cfg.dm || (d->rows % 128) != 0
        || (d->dm % 128) != 0 || (d->rank % 32) != 0 || d->rank <= 0) {
        set_err(err_buf, err_cap, "incompatible Split-RaBitQ dimensions for HipQwenGraph");
        return -1;
    }
    const size_t prep_smem = static_cast<size_t>(2 * d->dm + d->rank) * sizeof(float);
    const size_t s1_smem = static_cast<size_t>(4 * (d->dm / 32) + d->rank) * sizeof(float);
    if (prep_smem > 49152 || s1_smem > 49152) {
        set_err(err_buf, err_cap, "Split-RaBitQ shared memory exceeds 48 KiB limit");
        return -1;
    }
    if (g->has_rq) {
        g->rq.free_all();
        g->has_rq = false;
    }
    auto& rq = g->rq;
    rq.rows = d->rows;
    rq.n_grp = d->rows / rabitq_hip::RQ_GRP;
    rq.dm = d->dm;
    rq.rank = d->rank;
    rq.n_bytes = d->dm / 8;
    rq.n_words = d->dm / 32;
    rq.p_rb = (d->rank / 32) * 34;
    rq.exact_mode = d->exact_mode;
    rq.z_thresh = d->z_thresh;

    // Transpose code1 [rows, n_bytes] -> coalesced SoA [n_grp, n_words, 128] uint32_t once at load.
    const size_t c1_words = static_cast<size_t>(rq.n_grp) * static_cast<size_t>(rq.n_words) * rabitq_hip::RQ_GRP;
    std::vector<uint32_t> code1_soa(c1_words, 0u);
    for (int grp = 0; grp < rq.n_grp; ++grp) {
        for (int tid = 0; tid < rabitq_hip::RQ_GRP; ++tid) {
            const int r = grp * rabitq_hip::RQ_GRP + tid;
            const uint8_t* src_row = d->code1 + static_cast<size_t>(r) * static_cast<size_t>(rq.n_bytes);
            for (int w = 0; w < rq.n_words; ++w) {
                uint32_t word = 0u;
                std::memcpy(&word, src_row + w * 4, 4);
                code1_soa[(static_cast<size_t>(grp) * rq.n_words + w) * rabitq_hip::RQ_GRP + tid] = word;
            }
        }
    }

    const size_t rsz = static_cast<size_t>(rq.rows);
    const size_t dsz = static_cast<size_t>(rq.dm);
    const size_t ksz = static_cast<size_t>(rq.rank);
    const size_t gsz = static_cast<size_t>(rq.n_grp);
    bool ok = upload_rq_buf(reinterpret_cast<void**>(&rq.d_u), d->u, ksz * dsz * 4, "rq.d_u", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_p_q8), d->p_q8, rsz * rq.p_rb, "rq.d_p_q8", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_e_pq), d->e_pq, rsz * 4, "rq.d_e_pq", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_rot_s1), d->rot_s1, static_cast<size_t>(rq.n_words) * 4, "rq.d_rot_s1", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_rot_s2), d->rot_s2, static_cast<size_t>(rq.n_words) * 4, "rq.d_rot_s2", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_rot_perm), d->rot_perm, dsz * 4, "rq.d_rot_perm", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_code1_soa), code1_soa.data(), c1_words * 4, "rq.d_code1_soa", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_popcnt1), d->popcnt1, rsz * 2, "rq.d_popcnt1", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_scale1), d->scale1, rsz * 4, "rq.d_scale1", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_sigma1), d->sigma1, rsz * 4, "rq.d_sigma1", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_norm_perp), d->norm_perp, rsz * 4, "rq.d_norm_perp", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_q_xpar), nullptr, ksz * 4, "rq.d_q_xpar", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_q_scalars), nullptr, 32, "rq.d_q_scalars", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_q_planes), nullptr, static_cast<size_t>(4 * rq.n_words) * 4, "rq.d_q_planes", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_grp_est), nullptr, gsz * 4, "rq.d_grp_est", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_grp_ub), nullptr, gsz * 4, "rq.d_grp_ub", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_seed_grp), nullptr, rabitq_hip::RQ_SEEDS * 4, "rq.d_seed_grp", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_seed_val), nullptr, rabitq_hip::RQ_SEEDS * 4, "rq.d_seed_val", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_seed_tok), nullptr, rabitq_hip::RQ_SEEDS * 4, "rq.d_seed_tok", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_L_val), nullptr, 16, "rq.d_L_val", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_L_tok), nullptr, 16, "rq.d_L_tok", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_surv_grp), nullptr, rabitq_hip::RQ_MAX_SURV * 4, "rq.d_surv_grp", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_surv_cnt), nullptr, 16, "rq.d_surv_cnt", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_overflow), nullptr, 16, "rq.d_overflow", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_surv_val), nullptr, rabitq_hip::RQ_MAX_SURV * 4, "rq.d_surv_val", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_surv_tok), nullptr, rabitq_hip::RQ_MAX_SURV * 4, "rq.d_surv_tok", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_out_tok), nullptr, 16, "rq.d_out_tok", err_buf, err_cap)
        && upload_rq_buf(reinterpret_cast<void**>(&rq.d_out_val), nullptr, 16, "rq.d_out_val", err_buf, err_cap)
        && hip_ok(hipHostMalloc(reinterpret_cast<void**>(&rq.h_out_tok), 16, hipHostMallocDefault), "rq.h_out_tok", err_buf, err_cap)
        && hip_ok(hipHostMalloc(reinterpret_cast<void**>(&rq.h_overflow), 16, hipHostMallocDefault), "rq.h_overflow", err_buf, err_cap);
    if (!ok) {
        rq.free_all();
        return -1;
    }
    g->has_rq = true;
    return 0;
}

int misfit_qwen_hip_step_argmax(
    void* graph,
    const float* x_in,
    int32_t pos,
    const float* cs,
    const float* sn,
    const float* cs_swa,
    const float* sn_swa,
    int32_t* out_tok,
    char* err_buf,
    int err_cap
) {
    auto* g = static_cast<HipQwenGraphImpl*>(graph);
    if (!g || !x_in || !out_tok) {
        set_err(err_buf, err_cap, "null argument to misfit_qwen_hip_step_argmax");
        return -1;
    }
    if (!g->d_full_tok) {
        g->d_full_tok = static_cast<int32_t*>(g->alloc_dev(16, err_buf, err_cap));
        g->h_full_tok = reinterpret_cast<int32_t*>(g->alloc_host_f32(16, err_buf, err_cap));
        if (!g->d_full_tok || !g->h_full_tok) return -1;
    }
    // 1. Run full transformer trunk asynchronously on device (single stream sync after head!)
    if (run_qwen_hip_trunk_async(g, x_in, pos, cs, sn, cs_swa, sn_swa, err_buf, err_cap) != 0) {
        return -1;
    }
    const auto& c = g->cfg;
    qwen_hip_rmsnorm_f32<<<dim3(1), dim3(256), 0, g->stream>>>(g->d_x, g->d_out_norm, g->d_xn, c.dm, c.eps);

    // 2. Fast GPU Wave32 Split-RaBitQ head (zero 1 MiB D2H logits copy, ~5x less DRAM than full plain8!)
    if (g->has_rq) {
        auto& rq = g->rq;
        const size_t prep_smem = static_cast<size_t>(2 * rq.dm + rq.rank) * sizeof(float);
        const size_t s1_smem = static_cast<size_t>(4 * rq.n_words + rq.rank) * sizeof(float);
        rabitq_hip::rabitq_hip_prep_query_kernel<<<dim3(1), dim3(256), prep_smem, g->stream>>>(
            g->d_xn, rq.d_u, rq.d_rot_s1, rq.d_rot_s2, rq.d_rot_perm,
            rq.d_q_xpar, rq.d_q_scalars, rq.d_q_planes, rq.dm, rq.rank);
        rabitq_hip::rabitq_hip_stage1_soa_kernel<<<dim3(rq.n_grp), dim3(rabitq_hip::RQ_GRP), s1_smem, g->stream>>>(
            rq.d_code1_soa, rq.d_p_q8, rq.d_e_pq, rq.d_popcnt1, rq.d_scale1, rq.d_sigma1, rq.d_norm_perp,
            rq.d_q_xpar, rq.d_q_scalars, rq.d_q_planes, rq.d_grp_est, rq.d_grp_ub,
            rq.dm, rq.rank, rq.n_words, rq.p_rb, rq.z_thresh, rq.exact_mode);
        rabitq_hip::rabitq_hip_select_seeds_kernel<<<dim3(1), dim3(256), 0, g->stream>>>(
            rq.d_grp_est, rq.n_grp, rq.d_seed_grp);

        const auto& lm = g->lm_head;
        const int32_t n_blk = lm.cols_k / 128;
        qwen_hip_a8_prep_f32<<<dim3((n_blk + 3) / 4), dim3(128), 0, g->stream>>>(
            g->d_xn, lm.d_suh, g->d_a8_lin, g->d_a8_sx, g->d_a8_sum, n_blk, lm.rot_in, lm.d_suh ? 1 : 0);

        if (misfit_fitq2_hip_eval_exact_groups_m1_on_stream(
                g->stream, lm.slab_handle, lm.code_idx, lm.cols_k, lm.words_per_tile,
                lm.centre_x2, lm.unit, lm.rot_out, 128,
                rq.d_seed_grp, nullptr, rabitq_hip::RQ_SEEDS,
                g->d_a8_lin, g->d_a8_sx, g->d_a8_sum, rq.d_seed_val, rq.d_seed_tok) != 0) {
            set_err(err_buf, err_cap, "Split-RaBitQ seed eval failed");
            return -1;
        }
        rabitq_hip::rabitq_hip_reduce_seeds_collect_surv_kernel<<<dim3(1), dim3(256), 0, g->stream>>>(
            rq.d_seed_val, rq.d_seed_tok, rq.d_seed_grp, rq.d_grp_ub, rq.n_grp,
            rq.d_L_val, rq.d_L_tok, rq.d_surv_grp, rq.d_surv_cnt, rq.d_overflow);
        if (misfit_fitq2_hip_eval_exact_groups_m1_on_stream(
                g->stream, lm.slab_handle, lm.code_idx, lm.cols_k, lm.words_per_tile,
                lm.centre_x2, lm.unit, lm.rot_out, 128,
                rq.d_surv_grp, rq.d_surv_cnt, rabitq_hip::RQ_MAX_SURV,
                g->d_a8_lin, g->d_a8_sx, g->d_a8_sum, rq.d_surv_val, rq.d_surv_tok) != 0) {
            set_err(err_buf, err_cap, "Split-RaBitQ survivor eval failed");
            return -1;
        }
        rabitq_hip::rabitq_hip_final_reduce_kernel<<<dim3(1), dim3(32), 0, g->stream>>>(
            rq.d_L_val, rq.d_L_tok, rq.d_surv_val, rq.d_surv_tok, rq.d_surv_cnt,
            rq.d_out_tok, rq.d_out_val);
        (void)hipMemcpyAsync(rq.h_out_tok, rq.d_out_tok, sizeof(int32_t), hipMemcpyDeviceToHost, g->stream);
        (void)hipMemcpyAsync(rq.h_overflow, rq.d_overflow, sizeof(int32_t), hipMemcpyDeviceToHost, g->stream);
        if (!hip_ok(hipGetLastError(), "qwen_hip_step_argmax rq launch", err_buf, err_cap)) return -1;
        if (!hip_ok(hipStreamSynchronize(g->stream), "qwen_hip_step_argmax rq sync", err_buf, err_cap)) return -1;
        if (*rq.h_overflow == 0) {
            *out_tok = *rq.h_out_tok;
            return 0;
        }
        // Rare overflow fallback: run full lm_head + GPU argmax on device (100% exact).
    }

    A8CacheState a8_cache{};
    if (launch_fitq2_proj(g, g->lm_head, g->d_xn, g->d_logits, nullptr, false, a8_cache) != 0) return -1;
    rabitq_hip::rabitq_hip_full_argmax_kernel<<<dim3(1), dim3(256), 0, g->stream>>>(
        g->d_logits, c.vocab, g->d_full_tok);
    (void)hipMemcpyAsync(g->h_full_tok, g->d_full_tok, sizeof(int32_t), hipMemcpyDeviceToHost, g->stream);
    if (!hip_ok(hipGetLastError(), "qwen_hip_step_argmax full launch", err_buf, err_cap)) return -1;
    if (!hip_ok(hipStreamSynchronize(g->stream), "qwen_hip_step_argmax full sync", err_buf, err_cap)) return -1;
    *out_tok = *g->h_full_tok;
    return 0;
}

} // extern "C"
