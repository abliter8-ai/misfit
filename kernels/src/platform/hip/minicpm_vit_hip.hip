// minicpm_vit_hip.hip - native Wave32 ROCm HIP kernels for MiniCPM-o 5.5 BF16 SigLIP vision tower,
// 2x2 window-attention merger (`vit_merger`), and 2x2 downsample MLP (`resampler.mlp.0`).
// Built only when `--features hip` is enabled; targets RDNA 3.5 Wave32 (`gfx1150` / `gfx1151`) with
// hardware `v_wmma_f32_16x16x16_bf16_w32` and zero VGPR spills.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne_bits(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t exp = (bits >> 23) & 0xffu;
    if (exp == 0xffu) {
        uint16_t top = static_cast<uint16_t>(bits >> 16);
        return (bits & 0x007fffffu) ? static_cast<uint16_t>(top | 0x0040u) : top;
    }
    uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

__device__ __forceinline__ float gelu_tanh_dev(float x) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608f;
    constexpr float K = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * (x + K * x * x * x)));
}

__device__ __forceinline__ float gelu_exact_dev(float x) {
    constexpr float INV_SQRT2 = 0.7071067811865476f;
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2));
}

// Wave32 tiled BF16->FP32 WMMA GEMM:
//   C[M, N] = act(A[M, K] * B[N, K]^T + bias[N]) (+ residual[M, N])
// CTA tile: BM=64, BN=64, BK=32, 4 waves (2x2), each wave computes 32x32 (2x2 WMMA 16x16 tiles).
// act_mode: 0=none, 1=gelu_tanh, 2=gelu_exact.
// write_mode: 0=f32 only, 1=f32 + bf16 (optional), 2=bf16 only.
__global__ __launch_bounds__(128, 2)
void vit_bf16_gemm_wmma_kernel(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const float* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ C_f32,
    uint16_t* __restrict__ C_bf16,
    int M, int N, int K,
    int act_mode,
    int round_bf16_out)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int PAD = 8; // 32 + 8 = 40 u16 (80 bytes) avoids bank conflicts

    __shared__ uint16_t sA[BM][BK + PAD];
    __shared__ uint16_t sB[BN][BK + PAD];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32; // 0 or 32
    const int wn = (wave & 1) * 32;  // 0 or 32

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    f32x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += BK) {
        // 128 threads cooperatively load 64x32 = 2048 elements = 16 elements/thread for sA and sB.
        #pragma unroll
        for (int idx = tid; idx < BM * BK; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            int gm = m0 + r;
            int gk = k0 + c;
            sA[r][c] = (gm < M && gk < K) ? A[static_cast<size_t>(gm) * K + gk] : static_cast<uint16_t>(0);
        }
        #pragma unroll
        for (int idx = tid; idx < BN * BK; idx += 128) {
            int r = idx >> 5;
            int c = idx & 31;
            int gn = n0 + r;
            int gk = k0 + c;
            sB[r][c] = (gn < N && gk < K) ? B[static_cast<size_t>(gn) * K + gk] : static_cast<uint16_t>(0);
        }
        __syncthreads();

        const int lrow = lane & 15;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            bf16x16 a_frag[2];
            bf16x16 b_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint16_t* ap = &sA[wm + mi * 16 + lrow][kk];
                #pragma unroll
                for (int e = 0; e < 16; ++e) {
                    uint16_t v = ap[e];
                    a_frag[mi][e] = *reinterpret_cast<const __bf16*>(&v);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint16_t* bp = &sB[wn + ni * 16 + lrow][kk];
                #pragma unroll
                for (int e = 0; e < 16; ++e) {
                    uint16_t v = bp[e];
                    b_frag[ni][e] = *reinterpret_cast<const __bf16*>(&v);
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag[mi], b_frag[ni], acc[mi][ni]);
                }
            }
        }
        __syncthreads();
    }

    const int lcol = lane & 15;
    const int r_half = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int gn = n0 + wn + ni * 16 + lcol;
            if (gn < N) {
                float b = bias ? bias[gn] : 0.0f;
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int gm = m0 + wm + mi * 16 + r_half + e * 2;
                    if (gm < M) {
                        float v = acc[mi][ni][e] + b;
                        if (act_mode == 1) v = gelu_tanh_dev(v);
                        else if (act_mode == 2) v = gelu_exact_dev(v);
                        size_t off = static_cast<size_t>(gm) * N + gn;
                        if (residual) v += residual[off];
                        if (round_bf16_out) {
                            uint16_t qb = f32_to_bf16_rne_bits(v);
                            v = bf16_bits_to_f32(qb);
                            if (C_bf16) C_bf16[off] = qb;
                        } else if (C_bf16) {
                            C_bf16[off] = f32_to_bf16_rne_bits(v);
                        }
                        if (C_f32) C_f32[off] = v;
                    }
                }
            }
        }
    }
}

__global__ void vit_f32_to_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rne_bits(src[i]);
}

__global__ void vit_add_pos_emb_kernel(
    float* __restrict__ x,
    uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ pos_emb,
    const int32_t* __restrict__ pos_ids,
    int n_tokens, int dim, int round_bf16)
{
    int tok = blockIdx.x;
    if (tok >= n_tokens) return;
    int pid = pos_ids[tok];
    const uint16_t* pe = pos_emb + static_cast<size_t>(pid) * dim;
    size_t base = static_cast<size_t>(tok) * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = x[base + j] + bf16_bits_to_f32(pe[j]);
        uint16_t qb = f32_to_bf16_rne_bits(v);
        if (round_bf16) v = bf16_bits_to_f32(qb);
        x[base + j] = v;
        if (x_bf16) x_bf16[base + j] = qb;
    }
}

__global__ void vit_layernorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int n_rows, int dim, float eps, int round_bf16)
{
    int row = blockIdx.x;
    if (row >= n_rows) return;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* orow = out_f32 + static_cast<size_t>(row) * dim;
    uint16_t* ob = out_bf16 ? (out_bf16 + static_cast<size_t>(row) * dim) : nullptr;

    __shared__ float s_sum[8];
    __shared__ float s_var[8];
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wave = tid >> 5;

    float lsum = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) lsum += xr[j];
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
    if (lane == 0) s_sum[wave] = lsum;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) t += s_sum[i];
        s_sum[0] = t / static_cast<float>(dim);
    }
    __syncthreads();
    float mean = s_sum[0];

    float lvar = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        float d = xr[j] - mean;
        lvar += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) lvar += __shfl_xor(lvar, off, 32);
    if (lane == 0) s_var[wave] = lvar;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) t += s_var[i];
        s_var[0] = rsqrtf(t / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv = s_var[0];

    for (int j = tid; j < dim; j += blockDim.x) {
        float v = (xr[j] - mean) * inv * w[j] + b[j];
        uint16_t qb = f32_to_bf16_rne_bits(v);
        if (round_bf16) v = bf16_bits_to_f32(qb);
        orow[j] = v;
        if (ob) ob[j] = qb;
    }
}

// Bidirectional multi-head online-softmax FlashAttention for fixed head_dim=72 (padded to 96 in registers: 3 floats/lane).
// Grid: (n_win * seq, nh), 1 Wave32 per (query, head)! Simple, exact, zero LDS spills, fast for both seq=1056/264 and seq=4.
__global__ void vit_attn_hd72_kernel(
    const float* __restrict__ qkv,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int n_win, int seq, int nh, float scale, int round_bf16)
{
    const int d = nh * 72;
    const int s3 = 3 * d;
    const int h = blockIdx.y;
    const int gq = blockIdx.x;
    const int wi = gq / seq;
    const int qi = gq % seq;
    const int lane = threadIdx.x; // 0..32

    if (wi >= n_win || h >= nh) return;

    const float* qr = qkv + static_cast<size_t>(wi * seq + qi) * s3 + h * 72;
    // Each lane owns up to 3 dims: lane, lane+32, lane+64 (valid if < 72).
    float q0 = qr[lane];
    float q1 = qr[lane + 32];
    float q2 = (lane < 8) ? qr[lane + 64] : 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;

    const int base_tok = wi * seq;
    for (int ki = 0; ki < seq; ++ki) {
        const float* kr = qkv + static_cast<size_t>(base_tok + ki) * s3 + d + h * 72;
        float dot = q0 * kr[lane] + q1 * kr[lane + 32];
        if (lane < 8) dot += q2 * kr[lane + 64];
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        float sc = dot * scale;

        float new_max = fmaxf(m_max, sc);
        float alpha = expf(m_max - new_max);
        float p = expf(sc - new_max);
        if (round_bf16) {
            // Match exact attention order closely (note: online softmax uses fp32 scaling; checked vs golden).
        }
        m_max = new_max;
        l_sum = l_sum * alpha + p;

        const float* vr = kr + d;
        o0 = o0 * alpha + p * vr[lane];
        o1 = o1 * alpha + p * vr[lane + 32];
        if (lane < 8) o2 = o2 * alpha + p * vr[lane + 64];
    }

    float inv = 1.0f / l_sum;
    float v0 = o0 * inv;
    float v1 = o1 * inv;
    float v2 = o2 * inv;
    size_t obase = static_cast<size_t>(base_tok + qi) * d + h * 72;
    if (round_bf16) {
        uint16_t b0 = f32_to_bf16_rne_bits(v0);
        uint16_t b1 = f32_to_bf16_rne_bits(v1);
        out_f32[obase + lane] = bf16_bits_to_f32(b0);
        out_f32[obase + lane + 32] = bf16_bits_to_f32(b1);
        if (out_bf16) { out_bf16[obase + lane] = b0; out_bf16[obase + lane + 32] = b1; }
        if (lane < 8) {
            uint16_t b2 = f32_to_bf16_rne_bits(v2);
            out_f32[obase + lane + 64] = bf16_bits_to_f32(b2);
            if (out_bf16) out_bf16[obase + lane + 64] = b2;
        }
    } else {
        out_f32[obase + lane] = v0;
        out_f32[obase + lane + 32] = v1;
        if (out_bf16) {
            out_bf16[obase + lane] = f32_to_bf16_rne_bits(v0);
            out_bf16[obase + lane + 32] = f32_to_bf16_rne_bits(v1);
        }
        if (lane < 8) {
            out_f32[obase + lane + 64] = v2;
            if (out_bf16) out_bf16[obase + lane + 64] = f32_to_bf16_rne_bits(v2);
        }
    }
}

__global__ void vit_gather_rows_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ idx,
    float* __restrict__ dst_f32,
    uint16_t* __restrict__ dst_bf16,
    int n_rows, int dim)
{
    int r = blockIdx.x;
    if (r >= n_rows) return;
    const float* s = src + static_cast<size_t>(idx[r]) * dim;
    float* df = dst_f32 + static_cast<size_t>(r) * dim;
    uint16_t* db = dst_bf16 ? (dst_bf16 + static_cast<size_t>(r) * dim) : nullptr;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float v = s[j];
        df[j] = v;
        if (db) db[j] = f32_to_bf16_rne_bits(v);
    }
}

__global__ void vit_window_mean4_kernel(
    const float* __restrict__ hw,
    float* __restrict__ mean_out,
    int m_tokens, int dim)
{
    int wi = blockIdx.x;
    if (wi >= m_tokens) return;
    const float* b = hw + static_cast<size_t>(wi) * 4 * dim;
    float* o = mean_out + static_cast<size_t>(wi) * dim;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        o[j] = 0.25f * (b[j] + b[dim + j] + b[2 * dim + j] + b[3 * dim + j]);
    }
}

__global__ void vit_add_inplace_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n, int round_bf16)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = dst[i] + src[i];
        if (round_bf16) v = bf16_bits_to_f32(f32_to_bf16_rne_bits(v));
        dst[i] = v;
    }
}

struct VitLinDev {
    uint16_t* w = nullptr;
    float* b = nullptr;
    int rows = 0;
    int cols = 0;
};

struct VitLnDev {
    float* w = nullptr;
    float* b = nullptr;
    int dim = 0;
};

struct VitLayerDev {
    VitLnDev ln1, ln2;
    VitLinDev qkv, out_proj, fc1, fc2;
};

struct VitContext {
    int hidden_size = 0;
    int intermediate_size = 0;
    int merger_ffn_size = 0;
    int num_heads = 0;
    int head_dim = 0;
    int depth = 0;
    int patch_in_cols = 0;
    int num_positions = 0;
    int out_hidden_size = 0;
    float eps = 1e-6f;
    int max_tokens = 0;

    uint16_t* patch_w = nullptr;
    float* patch_b = nullptr;
    uint16_t* pos_emb = nullptr;
    std::vector<VitLayerDev> layers;

    VitLnDev m_ln1, m_pre;
    VitLinDev m_qkv, m_out, m_l1, m_l2;
    VitLnDev post_ln;
    VitLnDev r_pre;
    VitLinDev r_l1, r_l2;

    // Single contiguous slabs for all weights (eliminates fragmentation)
    uint16_t* w_slab = nullptr;
    float* f_slab = nullptr;

    // Reusable device workspace (allocated once per max_tokens)
    float *ws_x = nullptr, *ws_tmp = nullptr, *ws_qkv = nullptr, *ws_attn = nullptr, *ws_ff = nullptr, *ws_res = nullptr;
    uint16_t *ws_x_bf16 = nullptr, *ws_tmp_bf16 = nullptr, *ws_attn_bf16 = nullptr, *ws_ff_bf16 = nullptr;
    int32_t *ws_pos = nullptr, *ws_win = nullptr;
    hipStream_t stream = nullptr;
};

static void destroy_ctx_inner(VitContext* ctx) {
    if (!ctx) return;
    if (ctx->stream) { hipStreamDestroy(ctx->stream); ctx->stream = nullptr; }
    if (ctx->w_slab) { hipFree(ctx->w_slab); ctx->w_slab = nullptr; }
    if (ctx->f_slab) { hipFree(ctx->f_slab); ctx->f_slab = nullptr; }
    if (ctx->ws_x) { hipFree(ctx->ws_x); ctx->ws_x = nullptr; }
    if (ctx->ws_tmp) { hipFree(ctx->ws_tmp); ctx->ws_tmp = nullptr; }
    if (ctx->ws_qkv) { hipFree(ctx->ws_qkv); ctx->ws_qkv = nullptr; }
    if (ctx->ws_attn) { hipFree(ctx->ws_attn); ctx->ws_attn = nullptr; }
    if (ctx->ws_ff) { hipFree(ctx->ws_ff); ctx->ws_ff = nullptr; }
    if (ctx->ws_res) { hipFree(ctx->ws_res); ctx->ws_res = nullptr; }
    if (ctx->ws_x_bf16) { hipFree(ctx->ws_x_bf16); ctx->ws_x_bf16 = nullptr; }
    if (ctx->ws_tmp_bf16) { hipFree(ctx->ws_tmp_bf16); ctx->ws_tmp_bf16 = nullptr; }
    if (ctx->ws_attn_bf16) { hipFree(ctx->ws_attn_bf16); ctx->ws_attn_bf16 = nullptr; }
    if (ctx->ws_ff_bf16) { hipFree(ctx->ws_ff_bf16); ctx->ws_ff_bf16 = nullptr; }
    if (ctx->ws_pos) { hipFree(ctx->ws_pos); ctx->ws_pos = nullptr; }
    if (ctx->ws_win) { hipFree(ctx->ws_win); ctx->ws_win = nullptr; }
    delete ctx;
}

static inline hipError_t record_hip_err(hipError_t e, const char* what, int line) {
    if (e != hipSuccess) {
        fprintf(stderr, "minicpm_vit_hip error at line %d (%s): %s\n", line, what, hipGetErrorString(e));
    }
    return e;
}

#define VIT_HIP_TRY_PTR(expr, ctx_ptr) do { \
    hipError_t _e = record_hip_err((expr), #expr, __LINE__); \
    if (_e != hipSuccess) { destroy_ctx_inner(ctx_ptr); return nullptr; } \
} while (0)

#define VIT_HIP_TRY_RC(expr, err_rc) do { \
    hipError_t _e = record_hip_err((expr), #expr, __LINE__); \
    if (_e != hipSuccess) { rc = (err_rc); goto cleanup; } \
} while (0)

static inline hipError_t launch_gemm(
    const uint16_t* A, const VitLinDev& lin, const float* residual,
    float* C_f32, uint16_t* C_bf16, int M, int act_mode, int round_bf16, hipStream_t stream)
{
    dim3 block(128);
    dim3 grid((lin.rows + 63) / 64, (M + 63) / 64);
    vit_bf16_gemm_wmma_kernel<<<grid, block, 0, stream>>>(
        A, lin.w, lin.b, residual, C_f32, C_bf16, M, lin.rows, lin.cols, act_mode, round_bf16);
    return hipGetLastError();
}

static inline hipError_t launch_ln(
    const float* x, const VitLnDev& ln, float* out_f32, uint16_t* out_bf16,
    int n_rows, float eps, int round_bf16, hipStream_t stream)
{
    vit_layernorm_kernel<<<n_rows, 256, 0, stream>>>(
        x, ln.w, ln.b, out_f32, out_bf16, n_rows, ln.dim, eps, round_bf16);
    return hipGetLastError();
}

static hipError_t run_encoder_layer(
    VitContext* ctx, int li, int n, int round_bf16, hipStream_t stream)
{
    const auto& ly = ctx->layers[li];
    float scale = 1.0f / sqrtf(static_cast<float>(ctx->head_dim));
    hipError_t e;
    if ((e = launch_ln(ctx->ws_x, ly.ln1, ctx->ws_tmp, ctx->ws_tmp_bf16, n, ctx->eps, round_bf16, stream)) != hipSuccess) return e;
    if ((e = launch_gemm(ctx->ws_tmp_bf16, ly.qkv, nullptr, ctx->ws_qkv, nullptr, n, 0, round_bf16, stream)) != hipSuccess) return e;
    dim3 agrid(n, ctx->num_heads);
    vit_attn_hd72_kernel<<<agrid, 32, 0, stream>>>(
        ctx->ws_qkv, ctx->ws_attn, ctx->ws_attn_bf16, 1, n, ctx->num_heads, scale, round_bf16);
    if ((e = hipGetLastError()) != hipSuccess) return e;
    if ((e = launch_gemm(ctx->ws_attn_bf16, ly.out_proj, ctx->ws_x, ctx->ws_x, nullptr, n, 0, round_bf16, stream)) != hipSuccess) return e;
    if ((e = launch_ln(ctx->ws_x, ly.ln2, ctx->ws_tmp, ctx->ws_tmp_bf16, n, ctx->eps, round_bf16, stream)) != hipSuccess) return e;
    if ((e = launch_gemm(ctx->ws_tmp_bf16, ly.fc1, nullptr, ctx->ws_ff, ctx->ws_ff_bf16, n, 1, round_bf16, stream)) != hipSuccess) return e;
    if ((e = launch_gemm(ctx->ws_ff_bf16, ly.fc2, ctx->ws_x, ctx->ws_x, nullptr, n, 0, round_bf16, stream)) != hipSuccess) return e;
    return hipSuccess;
}

} // namespace

extern "C" {

// Weight descriptor passed from Rust.
struct HipVitLinDesc {
    const uint16_t* w;
    const float* b;
    int rows;
    int cols;
};

struct HipVitLnDesc {
    const float* w;
    const float* b;
    int dim;
};

struct HipVitLayerDesc {
    HipVitLnDesc ln1;
    HipVitLinDesc qkv;
    HipVitLinDesc out_proj;
    HipVitLnDesc ln2;
    HipVitLinDesc fc1;
    HipVitLinDesc fc2;
};

struct HipVitCreateDesc {
    int hidden_size;
    int intermediate_size;
    int merger_ffn_size;
    int num_heads;
    int head_dim;
    int depth;
    int patch_in_cols;
    int num_positions;
    int out_hidden_size;
    float eps;
    int max_tokens;
    const uint16_t* patch_w;
    const float* patch_b;
    const uint16_t* pos_emb;
    const HipVitLayerDesc* layers;
    HipVitLnDesc m_ln1;
    HipVitLinDesc m_qkv;
    HipVitLinDesc m_out;
    HipVitLnDesc m_pre;
    HipVitLinDesc m_l1;
    HipVitLinDesc m_l2;
    HipVitLnDesc post_ln;
    HipVitLnDesc r_pre;
    HipVitLinDesc r_l1;
    HipVitLinDesc r_l2;
};

void* misfit_minicpm_vit_hip_create(const HipVitCreateDesc* d) {
    if (!d || d->head_dim != 72 || d->max_tokens <= 0 || (d->max_tokens % 16) != 0 ||
        d->depth <= 0 || d->hidden_size <= 0 || d->num_heads <= 0 ||
        d->num_heads * d->head_dim != d->hidden_size ||
        d->patch_in_cols <= 0 || d->num_positions <= 0 || d->out_hidden_size <= 0 ||
        !d->patch_w || !d->patch_b || !d->pos_emb || !d->layers) {
        return nullptr;
    }
    auto* ctx = new VitContext();
    ctx->hidden_size = d->hidden_size;
    ctx->intermediate_size = d->intermediate_size;
    ctx->merger_ffn_size = d->merger_ffn_size;
    ctx->num_heads = d->num_heads;
    ctx->head_dim = d->head_dim;
    ctx->depth = d->depth;
    ctx->patch_in_cols = d->patch_in_cols;
    ctx->num_positions = d->num_positions;
    ctx->out_hidden_size = d->out_hidden_size;
    ctx->eps = d->eps;
    ctx->max_tokens = d->max_tokens;

    // Count total BF16 and F32 elements for two contiguous GTT slabs.
    size_t n_bf16 = static_cast<size_t>(d->hidden_size) * d->patch_in_cols
                  + static_cast<size_t>(d->num_positions) * d->hidden_size;
    size_t n_f32 = static_cast<size_t>(d->hidden_size);
    auto count_lin = [&](const HipVitLinDesc& l) {
        n_bf16 = (n_bf16 + 127) & ~static_cast<size_t>(127);
        n_bf16 += static_cast<size_t>(l.rows) * l.cols;
        n_f32 = (n_f32 + 63) & ~static_cast<size_t>(63);
        n_f32 += static_cast<size_t>(l.rows);
    };
    auto count_ln = [&](const HipVitLnDesc& l) {
        n_f32 = (n_f32 + 63) & ~static_cast<size_t>(63);
        n_f32 += static_cast<size_t>(l.dim);
        n_f32 = (n_f32 + 63) & ~static_cast<size_t>(63);
        n_f32 += static_cast<size_t>(l.dim);
    };
    for (int i = 0; i < d->depth; ++i) {
        count_ln(d->layers[i].ln1); count_ln(d->layers[i].ln2);
        count_lin(d->layers[i].qkv); count_lin(d->layers[i].out_proj);
        count_lin(d->layers[i].fc1); count_lin(d->layers[i].fc2);
    }
    count_ln(d->m_ln1); count_lin(d->m_qkv); count_lin(d->m_out);
    count_ln(d->m_pre); count_lin(d->m_l1); count_lin(d->m_l2);
    count_ln(d->post_ln);
    count_ln(d->r_pre); count_lin(d->r_l1); count_lin(d->r_l2);
    n_bf16 = (n_bf16 + 127) & ~static_cast<size_t>(127);
    n_f32 = (n_f32 + 63) & ~static_cast<size_t>(63);

    VIT_HIP_TRY_PTR(hipMalloc(&ctx->w_slab, n_bf16 * sizeof(uint16_t)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->f_slab, n_f32 * sizeof(float)), ctx);
    std::vector<uint16_t> h_bf16(n_bf16, 0);
    std::vector<float> h_f32(n_f32, 0.0f);
    size_t ob = 0, of = 0;
    auto push_b = [&](const uint16_t* src, size_t cnt) -> uint16_t* {
        ob = (ob + 127) & ~static_cast<size_t>(127);
        std::memcpy(h_bf16.data() + ob, src, cnt * sizeof(uint16_t));
        uint16_t* ptr = ctx->w_slab + ob;
        ob += cnt;
        return ptr;
    };
    auto push_f = [&](const float* src, size_t cnt) -> float* {
        of = (of + 63) & ~static_cast<size_t>(63);
        std::memcpy(h_f32.data() + of, src, cnt * sizeof(float));
        float* ptr = ctx->f_slab + of;
        of += cnt;
        return ptr;
    };
    auto up_lin = [&](const HipVitLinDesc& l) -> VitLinDev {
        return {push_b(l.w, static_cast<size_t>(l.rows) * l.cols), push_f(l.b, l.rows), l.rows, l.cols};
    };
    auto up_ln = [&](const HipVitLnDesc& l) -> VitLnDev {
        return {push_f(l.w, l.dim), push_f(l.b, l.dim), l.dim};
    };

    ctx->patch_w = push_b(d->patch_w, static_cast<size_t>(d->hidden_size) * d->patch_in_cols);
    ctx->patch_b = push_f(d->patch_b, d->hidden_size);
    ctx->pos_emb = push_b(d->pos_emb, static_cast<size_t>(d->num_positions) * d->hidden_size);
    ctx->layers.resize(d->depth);
    for (int i = 0; i < d->depth; ++i) {
        ctx->layers[i].ln1 = up_ln(d->layers[i].ln1);
        ctx->layers[i].qkv = up_lin(d->layers[i].qkv);
        ctx->layers[i].out_proj = up_lin(d->layers[i].out_proj);
        ctx->layers[i].ln2 = up_ln(d->layers[i].ln2);
        ctx->layers[i].fc1 = up_lin(d->layers[i].fc1);
        ctx->layers[i].fc2 = up_lin(d->layers[i].fc2);
    }
    ctx->m_ln1 = up_ln(d->m_ln1);
    ctx->m_qkv = up_lin(d->m_qkv);
    ctx->m_out = up_lin(d->m_out);
    ctx->m_pre = up_ln(d->m_pre);
    ctx->m_l1 = up_lin(d->m_l1);
    ctx->m_l2 = up_lin(d->m_l2);
    ctx->post_ln = up_ln(d->post_ln);
    ctx->r_pre = up_ln(d->r_pre);
    ctx->r_l1 = up_lin(d->r_l1);
    ctx->r_l2 = up_lin(d->r_l2);

    VIT_HIP_TRY_PTR(hipMemcpy(ctx->w_slab, h_bf16.data(), n_bf16 * sizeof(uint16_t), hipMemcpyHostToDevice), ctx);
    VIT_HIP_TRY_PTR(hipMemcpy(ctx->f_slab, h_f32.data(), n_f32 * sizeof(float), hipMemcpyHostToDevice), ctx);

    size_t mt = static_cast<size_t>(d->max_tokens);
    size_t hd = static_cast<size_t>(d->hidden_size);
    size_t ff_max = static_cast<size_t>(d->intermediate_size);
    size_t m_ff = static_cast<size_t>(d->merger_ffn_size);
    size_t ff_buf_elems = mt * ff_max;
    size_t m_ff_elems = (mt / 4 + 1) * m_ff;
    if (m_ff_elems > ff_buf_elems) ff_buf_elems = m_ff_elems;
    size_t tmp_elems = mt * hd;
    size_t r_elems = (mt / 4 + 1) * (4 * hd);
    if (r_elems > tmp_elems) tmp_elems = r_elems;
    size_t patch_elems = mt * static_cast<size_t>(d->patch_in_cols);
    if (patch_elems > tmp_elems) tmp_elems = patch_elems;

    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_x, mt * hd * sizeof(float)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_tmp, tmp_elems * sizeof(float)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_qkv, mt * 3 * hd * sizeof(float)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_attn, mt * hd * sizeof(float)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_ff, ff_buf_elems * sizeof(float)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_res, (mt / 4 + 1) * hd * sizeof(float)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_x_bf16, mt * hd * sizeof(uint16_t)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_tmp_bf16, tmp_elems * sizeof(uint16_t)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_attn_bf16, mt * hd * sizeof(uint16_t)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_ff_bf16, ff_buf_elems * sizeof(uint16_t)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_pos, mt * sizeof(int32_t)), ctx);
    VIT_HIP_TRY_PTR(hipMalloc(&ctx->ws_win, mt * sizeof(int32_t)), ctx);
    VIT_HIP_TRY_PTR(hipStreamCreate(&ctx->stream), ctx);
    return ctx;
}

void misfit_minicpm_vit_hip_destroy(void* handle) {
    destroy_ctx_inner(static_cast<VitContext*>(handle));
}

// Run full vision + merger + resampler on packed patch matrix `patches_bf16` [n_tokens, patch_in_cols].
// Outputs all 5 checkpoints + stage timing in ms (via HIP events).
// Returns 0 on success, negative error code on any validation, allocation, launch, copy, or sync failure.
int misfit_minicpm_vit_hip_forward(
    void* handle,
    const uint16_t* patches_bf16,
    const int32_t* pos_ids,
    const int32_t* win_idx1,
    const int32_t* win_idx2,
    int n_tokens,
    int insert_after_layer,
    int round_bf16,
    float* out_embed,
    float* out_layer5,
    float* out_merger,
    float* out_post_ln,
    float* out_resampler,
    double* out_stage_ms)
{
    auto* ctx = static_cast<VitContext*>(handle);
    if (!ctx || !patches_bf16 || !pos_ids || !win_idx1 || !win_idx2) return -1;
    if (n_tokens <= 0 || n_tokens > ctx->max_tokens || (n_tokens % 16) != 0) return -2;
    if (insert_after_layer < 0 || insert_after_layer >= ctx->depth) return -3;

    int d = ctx->hidden_size;
    int m_tokens = n_tokens / 4;
    int r_tokens = m_tokens / 4;
    hipStream_t s = ctx->stream;
    int rc = 0;

    hipEvent_t ev[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    for (int i = 0; i < 7; ++i) {
        VIT_HIP_TRY_RC(hipEventCreate(&ev[i]), -10);
    }

    VIT_HIP_TRY_RC(hipEventRecord(ev[0], s), -11);
    VIT_HIP_TRY_RC(hipMemcpyAsync(ctx->ws_tmp_bf16, patches_bf16,
        static_cast<size_t>(n_tokens) * ctx->patch_in_cols * sizeof(uint16_t), hipMemcpyHostToDevice, s), -12);
    VIT_HIP_TRY_RC(hipMemcpyAsync(ctx->ws_pos, pos_ids, n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, s), -13);
    VIT_HIP_TRY_RC(hipMemcpyAsync(ctx->ws_win, win_idx1, n_tokens * sizeof(int32_t), hipMemcpyHostToDevice, s), -14);

    // Patch GEMM + bias -> ws_x
    {
        VitLinDev patch_lin{ctx->patch_w, ctx->patch_b, d, ctx->patch_in_cols};
        VIT_HIP_TRY_RC(launch_gemm(ctx->ws_tmp_bf16, patch_lin, nullptr, ctx->ws_x, nullptr, n_tokens, 0, 0, s), -15);
    }
    vit_add_pos_emb_kernel<<<n_tokens, 256, 0, s>>>(
        ctx->ws_x, ctx->ws_x_bf16, ctx->pos_emb, ctx->ws_pos, n_tokens, d, round_bf16);
    VIT_HIP_TRY_RC(hipGetLastError(), -16);
    if (out_embed) {
        VIT_HIP_TRY_RC(hipMemcpyAsync(out_embed, ctx->ws_x, static_cast<size_t>(n_tokens) * d * sizeof(float), hipMemcpyDeviceToHost, s), -17);
    }
    VIT_HIP_TRY_RC(hipEventRecord(ev[1], s), -18);

    // Encoder layers 0..=insert_after_layer
    for (int li = 0; li <= insert_after_layer; ++li) {
        VIT_HIP_TRY_RC(run_encoder_layer(ctx, li, n_tokens, round_bf16, s), -20);
        if (li == 5 && out_layer5) {
            VIT_HIP_TRY_RC(hipMemcpyAsync(out_layer5, ctx->ws_x, static_cast<size_t>(n_tokens) * d * sizeof(float), hipMemcpyDeviceToHost, s), -21);
        }
    }
    VIT_HIP_TRY_RC(hipEventRecord(ev[2], s), -22);

    // Inserted vit_merger
    VIT_HIP_TRY_RC(launch_ln(ctx->ws_x, ctx->m_ln1, ctx->ws_tmp, nullptr, n_tokens, ctx->eps, round_bf16, s), -30);
    vit_gather_rows_kernel<<<n_tokens, 256, 0, s>>>(ctx->ws_tmp, ctx->ws_win, ctx->ws_attn, ctx->ws_attn_bf16, n_tokens, d);
    VIT_HIP_TRY_RC(hipGetLastError(), -31);
    vit_gather_rows_kernel<<<n_tokens, 256, 0, s>>>(ctx->ws_x, ctx->ws_win, ctx->ws_ff, nullptr, n_tokens, d);
    VIT_HIP_TRY_RC(hipGetLastError(), -32);
    VIT_HIP_TRY_RC(launch_gemm(ctx->ws_attn_bf16, ctx->m_qkv, nullptr, ctx->ws_qkv, nullptr, n_tokens, 0, round_bf16, s), -33);
    {
        dim3 wgrid(n_tokens, ctx->num_heads);
        float scale = 1.0f / sqrtf(static_cast<float>(ctx->head_dim));
        vit_attn_hd72_kernel<<<wgrid, 32, 0, s>>>(
            ctx->ws_qkv, ctx->ws_attn, ctx->ws_attn_bf16, m_tokens, 4, ctx->num_heads, scale, round_bf16);
        VIT_HIP_TRY_RC(hipGetLastError(), -34);
    }
    VIT_HIP_TRY_RC(launch_gemm(ctx->ws_attn_bf16, ctx->m_out, ctx->ws_ff, ctx->ws_qkv, nullptr, n_tokens, 0, round_bf16, s), -35);
    vit_window_mean4_kernel<<<m_tokens, 256, 0, s>>>(ctx->ws_qkv, ctx->ws_res, m_tokens, d);
    VIT_HIP_TRY_RC(hipGetLastError(), -36);
    VIT_HIP_TRY_RC(launch_ln(ctx->ws_qkv, ctx->m_pre, ctx->ws_tmp, ctx->ws_tmp_bf16, m_tokens, ctx->eps, round_bf16, s), -37);
    VIT_HIP_TRY_RC(launch_gemm(ctx->ws_tmp_bf16, ctx->m_l1, nullptr, ctx->ws_ff, ctx->ws_ff_bf16, m_tokens, 1, round_bf16, s), -38);
    VIT_HIP_TRY_RC(launch_gemm(ctx->ws_ff_bf16, ctx->m_l2, ctx->ws_res, ctx->ws_x, nullptr, m_tokens, 0, round_bf16, s), -39);
    if (out_merger) {
        VIT_HIP_TRY_RC(hipMemcpyAsync(out_merger, ctx->ws_x, static_cast<size_t>(m_tokens) * d * sizeof(float), hipMemcpyDeviceToHost, s), -40);
    }
    VIT_HIP_TRY_RC(hipEventRecord(ev[3], s), -41);

    // Encoder layers (insert_after_layer + 1)..depth
    for (int li = insert_after_layer + 1; li < ctx->depth; ++li) {
        VIT_HIP_TRY_RC(run_encoder_layer(ctx, li, m_tokens, round_bf16, s), -50);
    }
    VIT_HIP_TRY_RC(hipEventRecord(ev[4], s), -51);

    // Post-LayerNorm -> ws_attn
    VIT_HIP_TRY_RC(launch_ln(ctx->ws_x, ctx->post_ln, ctx->ws_attn, nullptr, m_tokens, ctx->eps, round_bf16, s), -60);
    if (out_post_ln) {
        VIT_HIP_TRY_RC(hipMemcpyAsync(out_post_ln, ctx->ws_attn, static_cast<size_t>(m_tokens) * d * sizeof(float), hipMemcpyDeviceToHost, s), -61);
    }
    VIT_HIP_TRY_RC(hipEventRecord(ev[5], s), -62);

    // Resampler: gather 2x2 using win_idx2 -> pre_norm -> linear_1 + exact GELU -> linear_2
    VIT_HIP_TRY_RC(hipMemcpyAsync(ctx->ws_win, win_idx2, m_tokens * sizeof(int32_t), hipMemcpyHostToDevice, s), -70);
    vit_gather_rows_kernel<<<m_tokens, 256, 0, s>>>(ctx->ws_attn, ctx->ws_win, ctx->ws_qkv, nullptr, m_tokens, d);
    VIT_HIP_TRY_RC(hipGetLastError(), -71);
    VIT_HIP_TRY_RC(launch_ln(ctx->ws_qkv, ctx->r_pre, ctx->ws_tmp, ctx->ws_tmp_bf16, r_tokens, ctx->eps, round_bf16, s), -72);
    VIT_HIP_TRY_RC(launch_gemm(ctx->ws_tmp_bf16, ctx->r_l1, nullptr, ctx->ws_ff, ctx->ws_ff_bf16, r_tokens, 2, round_bf16, s), -73);
    VIT_HIP_TRY_RC(launch_gemm(ctx->ws_ff_bf16, ctx->r_l2, nullptr, ctx->ws_x, nullptr, r_tokens, 0, round_bf16, s), -74);
    if (out_resampler) {
        VIT_HIP_TRY_RC(hipMemcpyAsync(out_resampler, ctx->ws_x,
            static_cast<size_t>(r_tokens) * ctx->out_hidden_size * sizeof(float), hipMemcpyDeviceToHost, s), -75);
    }
    VIT_HIP_TRY_RC(hipEventRecord(ev[6], s), -76);
    VIT_HIP_TRY_RC(hipStreamSynchronize(s), -77);

    if (out_stage_ms) {
        float ms = 0.0f;
        for (int i = 0; i < 6; ++i) {
            VIT_HIP_TRY_RC(hipEventElapsedTime(&ms, ev[i], ev[i + 1]), -78);
            out_stage_ms[i] = static_cast<double>(ms);
        }
        VIT_HIP_TRY_RC(hipEventElapsedTime(&ms, ev[0], ev[6]), -79);
        out_stage_ms[6] = static_cast<double>(ms);
    }

cleanup:
    for (int i = 0; i < 7; ++i) {
        if (ev[i]) hipEventDestroy(ev[i]);
    }
    return rc;
}

} // extern "C"
