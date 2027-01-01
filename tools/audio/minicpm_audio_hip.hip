// minicpm_audio_hip.hip - standalone Wave32 ROCm HIP streaming audio encoder for MiniCPM-o 5.5
// on Radeon 890M (`gfx1150`) / RDNA 3.5. Uses hardware `v_wmma_f32_16x16x16_bf16_w32`, keeps all
// 627 MB BF16 weights + per-session KV cache (F16 or F32) resident on device, and reuses the
// Wave32 BF16 GEMM kernel pattern from kernels/src/platform/hip/minicpm_vit_hip.hip.
//
// Zero faf/faf-live dependency. Compile inside ROCm container:
//   hipcc -O3 --offload-arch=gfx1150 -shared -fPIC minicpm_audio_hip.hip -o libminicpm_audio_hip.so
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define AUD_D_MODEL 1024
#define AUD_N_LAYERS 24
#define AUD_N_HEADS 16
#define AUD_HEAD_DIM 64
#define AUD_FFN_DIM 4096
#define AUD_OUT_DIM 2048
#define AUD_MAX_CTX 1500
#define AUD_POOL_STEP 5
#define AUD_LN_EPS 1e-5f
#define AUD_N_MEL 80

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

#define HIP_CHK(expr) do { \
    hipError_t _e = (expr); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__, #expr); \
        return -1; \
    } \
} while (0)

__device__ __forceinline__ float bf16_to_f32_d(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne_d(float x) {
    uint32_t bits = __float_as_uint(x);
    if (((bits >> 23) & 0xffu) == 0xffu) {
        uint16_t top = static_cast<uint16_t>(bits >> 16);
        return (bits & 0x007fffffu) ? static_cast<uint16_t>(top | 0x0040u) : top;
    }
    return static_cast<uint16_t>((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float gelu_exact_d(float x) {
    constexpr float INV_SQRT2 = 0.7071067811865476f;
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2));
}

// Wave32 BF16 WMMA GEMM: C[M, N] = act(A[M, K] * B[N, K]^T + bias[N]) (+ res[M, N])
// act: 0=none, 1=gelu_exact, 2=relu
__global__ __launch_bounds__(128, 2)
void aud_bf16_gemm_wmma_kernel(
    const uint16_t* __restrict__ A,
    const uint16_t* __restrict__ B,
    const uint16_t* __restrict__ bias_bf16,
    const float* __restrict__ residual,
    float* __restrict__ C_f32,
    uint16_t* __restrict__ C_bf16,
    int M, int N, int K,
    int act_mode)
{
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    __shared__ uint16_t sA[BM][BK + PAD];
    __shared__ uint16_t sB[BN][BK + PAD];

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wm = (wave >> 1) * 32;
    const int wn = (wave & 1) * 32;
    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;

    f32x8 acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += BK) {
        #pragma unroll
        for (int idx = tid; idx < BM * BK; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            int gm = m0 + r, gk = k0 + c;
            sA[r][c] = (gm < M && gk < K) ? A[static_cast<size_t>(gm) * K + gk] : static_cast<uint16_t>(0);
        }
        #pragma unroll
        for (int idx = tid; idx < BN * BK; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            int gn = n0 + r, gk = k0 + c;
            sB[r][c] = (gn < N && gk < K) ? B[static_cast<size_t>(gn) * K + gk] : static_cast<uint16_t>(0);
        }
        __syncthreads();

        const int lrow = lane & 15;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            bf16x16 af[2], bf[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const uint16_t* ap = &sA[wm + mi * 16 + lrow][kk];
                #pragma unroll
                for (int e = 0; e < 16; ++e) {
                    uint16_t v = ap[e];
                    af[mi][e] = *reinterpret_cast<const __bf16*>(&v);
                }
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const uint16_t* bp = &sB[wn + ni * 16 + lrow][kk];
                #pragma unroll
                for (int e = 0; e < 16; ++e) {
                    uint16_t v = bp[e];
                    bf[ni][e] = *reinterpret_cast<const __bf16*>(&v);
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af[mi], bf[ni], acc[mi][ni]);
        }
        __syncthreads();
    }

    const int lane_col = lane & 15;
    const int lane_half = lane >> 4;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int gn = n0 + wn + ni * 16 + lane_col;
            if (gn >= N) continue;
            const float bv = bias_bf16 ? bf16_to_f32_d(bias_bf16[gn]) : 0.0f;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int gm = m0 + wm + mi * 16 + e * 2 + lane_half;
                if (gm >= M) continue;
                float val = acc[mi][ni][e] + bv;
                if (act_mode == 1) val = gelu_exact_d(val);
                else if (act_mode == 2) val = val > 0.0f ? val : 0.0f;
                const size_t oi = static_cast<size_t>(gm) * N + gn;
                if (residual) val += residual[oi];
                if (C_f32) C_f32[oi] = val;
                if (C_bf16) C_bf16[oi] = f32_to_bf16_rne_d(val);
            }
        }
    }
}

__global__ void aud_layernorm_kernel(
    const float* __restrict__ X,
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ B,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_bf16,
    int cols, float eps)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = X + static_cast<size_t>(row) * cols;
    __shared__ float sm[8];
    float s = 0.0f;
    for (int c = tid; c < cols; c += 256) s += xr[c];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down(s, off, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) { float t = 0.f; for (int i = 0; i < 8; ++i) t += sm[i]; sm[0] = t / cols; }
    __syncthreads();
    float mean = sm[0];
    float vs = 0.0f;
    for (int c = tid; c < cols; c += 256) { float d = xr[c] - mean; vs += d * d; }
    for (int off = 16; off > 0; off >>= 1) vs += __shfl_down(vs, off, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = vs;
    __syncthreads();
    if (tid == 0) { float t = 0.f; for (int i = 0; i < 8; ++i) t += sm[i]; sm[0] = rsqrtf(t / cols + eps); }
    __syncthreads();
    float inv = sm[0];
    float* of = out_f32 ? out_f32 + static_cast<size_t>(row) * cols : nullptr;
    uint16_t* ob = out_bf16 ? out_bf16 + static_cast<size_t>(row) * cols : nullptr;
    for (int c = tid; c < cols; c += 256) {
        float v = (xr[c] - mean) * inv * bf16_to_f32_d(W[c]) + bf16_to_f32_d(B[c]);
        if (of) of[c] = v;
        if (ob) ob[c] = f32_to_bf16_rne_d(v);
    }
}

__global__ void aud_conv1d_gelu_kernel(
    const float* __restrict__ X, int cin, int len,
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ B,
    int cout, int stride, float* __restrict__ out, int out_len)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int oc = blockIdx.y;
    if (t >= out_len || oc >= cout) return;
    float acc = bf16_to_f32_d(B[oc]);
    const uint16_t* wo = W + static_cast<size_t>(oc) * cin * 3;
    int base = t * stride - 1;
    for (int k = 0; k < 3; ++k) {
        int pos = base + k;
        if (pos < 0 || pos >= len) continue;
        for (int ic = 0; ic < cin; ++ic) {
            acc += X[static_cast<size_t>(ic) * len + pos] * bf16_to_f32_d(wo[ic * 3 + k]);
        }
    }
    out[static_cast<size_t>(oc) * out_len + t] = gelu_exact_d(acc);
}

__global__ void aud_trim_pos_kernel(
    const float* __restrict__ conv2, int n_conv, int trim_pre, int n_tok,
    const uint16_t* __restrict__ pos_emb, int pos_off,
    float* __restrict__ ck_conv2, float* __restrict__ X)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= n_tok || d >= AUD_D_MODEL) return;
    float v = conv2[static_cast<size_t>(d) * n_conv + (t + trim_pre)];
    if (ck_conv2) ck_conv2[static_cast<size_t>(t) * AUD_D_MODEL + d] = v;
    X[static_cast<size_t>(t) * AUD_D_MODEL + d] = v + bf16_to_f32_d(pos_emb[static_cast<size_t>(pos_off + t) * AUD_D_MODEL + d]);
}

__global__ void aud_kv_store_kernel(
    const float* __restrict__ K_cur, const float* __restrict__ V_cur,
    __half* __restrict__ K_f16, __half* __restrict__ V_f16,
    float* __restrict__ K_f32, float* __restrict__ V_f32,
    int n_cached, int n_tok, int kv_f16)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_tok * AUD_D_MODEL;
    if (idx >= total) return;
    int dst = n_cached * AUD_D_MODEL + idx;
    if (kv_f16) {
        K_f16[dst] = __float2half(K_cur[idx]);
        V_f16[dst] = __float2half(V_cur[idx]);
    } else {
        K_f32[dst] = K_cur[idx];
        V_f32[dst] = V_cur[idx];
    }
}

// One wave (32 threads) per (head, query_row): head_dim=64 -> 2 elems/lane, exact online softmax!
__global__ __launch_bounds__(64)
void aud_attn_hd64_kernel(
    const float* __restrict__ Q,
    const __half* __restrict__ K_f16, const __half* __restrict__ V_f16,
    const float* __restrict__ K_f32, const float* __restrict__ V_f32,
    uint16_t* __restrict__ out_bf16,
    int total_kv, int kv_f16)
{
    const int qi = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (lane >= 32) return;
    const int ho = h * AUD_HEAD_DIM;
    const float scale = 0.125f; // 64^-0.5
    const float q0 = Q[static_cast<size_t>(qi) * AUD_D_MODEL + ho + lane] * scale;
    const float q1 = Q[static_cast<size_t>(qi) * AUD_D_MODEL + ho + lane + 32] * scale;

    float m = -1e30f, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int ki = 0; ki < total_kv; ++ki) {
        const size_t base = static_cast<size_t>(ki) * AUD_D_MODEL + ho;
        float k0, k1, v0, v1;
        if (kv_f16) {
            k0 = __half2float(K_f16[base + lane]);
            k1 = __half2float(K_f16[base + lane + 32]);
            v0 = __half2float(V_f16[base + lane]);
            v1 = __half2float(V_f16[base + lane + 32]);
        } else {
            k0 = K_f32[base + lane];
            k1 = K_f32[base + lane + 32];
            v0 = V_f32[base + lane];
            v1 = V_f32[base + lane + 32];
        }
        float dot = q0 * k0 + q1 * k1;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off, 32);
        dot = __shfl(dot, 0, 32);
        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        l = l * alpha + p;
        o0 = o0 * alpha + p * v0;
        o1 = o1 * alpha + p * v1;
        m = m_new;
    }
    float inv = 1.0f / l;
    const size_t ob = static_cast<size_t>(qi) * AUD_D_MODEL + ho;
    out_bf16[ob + lane] = f32_to_bf16_rne_d(o0 * inv);
    out_bf16[ob + lane + 32] = f32_to_bf16_rne_d(o1 * inv);
}

__global__ void aud_avgpool5_kernel(
    const float* __restrict__ proj, float* __restrict__ out, int n_out)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int o = blockIdx.y;
    if (o >= n_out || d >= AUD_OUT_DIM) return;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < AUD_POOL_STEP; ++k) {
        s += proj[static_cast<size_t>(o * AUD_POOL_STEP + k) * AUD_OUT_DIM + d];
    }
    out[static_cast<size_t>(o) * AUD_OUT_DIM + d] = s * 0.2f;
}

struct HipAudioLayerPtrs {
    const uint16_t *ln1_w, *ln1_b;
    const uint16_t *q_w, *q_b, *k_w, *v_w, *v_b, *o_w, *o_b;
    const uint16_t *ln2_w, *ln2_b;
    const uint16_t *fc1_w, *fc1_b, *fc2_w, *fc2_b;
};

struct HipAudioCtx {
    hipStream_t stream = nullptr;
    uint16_t* w_slab = nullptr;
    size_t w_slab_bytes = 0;
    const uint16_t *conv1_w, *conv1_b, *conv2_w, *conv2_b, *pos_emb;
    const uint16_t *fln_w, *fln_b, *p1_w, *p1_b, *p2_w, *p2_b;
    HipAudioLayerPtrs ly[AUD_N_LAYERS];

    // Device scratch for max mel_len=104, n_tok=50
    float *d_mel = nullptr, *d_c1 = nullptr, *d_c2 = nullptr;
    float *d_x = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_ln_f = nullptr, *d_p2 = nullptr, *d_out = nullptr;
    float *d_ck_conv2 = nullptr;
    uint16_t *d_ln_b = nullptr, *d_att_b = nullptr, *d_ff_b = nullptr, *d_p1_b = nullptr;

    // KV cache (device-resident, single session per ctx; call clear/swap for multi-session)
    int kv_f16 = 1;
    int kv_iter = 0;
    int kv_len = 0;
    uint8_t* kv_slab = nullptr;
    size_t kv_layer_stride = 0;
};

static size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

} // namespace

extern "C" {

void* hip_audio_create(
    const uint16_t** ptrs_global_11, /* conv1 w/b, conv2 w/b, pos_emb, fln w/b, p1 w/b, p2 w/b */
    const size_t* lens_global_11,
    const uint16_t** ptrs_layers_24x15,
    const size_t* lens_layers_24x15,
    int kv_f16)
{
    auto* ctx = new HipAudioCtx();
    ctx->kv_f16 = kv_f16 ? 1 : 0;
    if (hipStreamCreate(&ctx->stream) != hipSuccess) { delete ctx; return nullptr; }

    size_t total_u16 = 0;
    for (int i = 0; i < 11; ++i) total_u16 = align256(total_u16) + lens_global_11[i];
    for (int i = 0; i < AUD_N_LAYERS * 15; ++i) total_u16 = align256(total_u16) + lens_layers_24x15[i];
    ctx->w_slab_bytes = total_u16 * 2;
    if (hipMalloc(&ctx->w_slab, ctx->w_slab_bytes) != hipSuccess) { delete ctx; return nullptr; }

    size_t off = 0;
    auto push = [&](const uint16_t* src, size_t n) -> const uint16_t* {
        off = align256(off);
        uint16_t* dst = ctx->w_slab + off;
        hipMemcpyAsync(dst, src, n * 2, hipMemcpyHostToDevice, ctx->stream);
        off += n;
        return dst;
    };
    const uint16_t* g[11];
    for (int i = 0; i < 11; ++i) g[i] = push(ptrs_global_11[i], lens_global_11[i]);
    ctx->conv1_w = g[0]; ctx->conv1_b = g[1];
    ctx->conv2_w = g[2]; ctx->conv2_b = g[3];
    ctx->pos_emb = g[4];
    ctx->fln_w = g[5]; ctx->fln_b = g[6];
    ctx->p1_w = g[7]; ctx->p1_b = g[8];
    ctx->p2_w = g[9]; ctx->p2_b = g[10];

    for (int l = 0; l < AUD_N_LAYERS; ++l) {
        const uint16_t* lp[15];
        for (int j = 0; j < 15; ++j) lp[j] = push(ptrs_layers_24x15[l * 15 + j], lens_layers_24x15[l * 15 + j]);
        ctx->ly[l] = {lp[0], lp[1], lp[2], lp[3], lp[4], lp[5], lp[6], lp[7], lp[8], lp[9], lp[10], lp[11], lp[12], lp[13], lp[14]};
    }

    hipMalloc(&ctx->d_mel, AUD_N_MEL * 128 * 4);
    hipMalloc(&ctx->d_c1, AUD_D_MODEL * 128 * 4);
    hipMalloc(&ctx->d_c2, AUD_D_MODEL * 64 * 4);
    hipMalloc(&ctx->d_x, 64 * AUD_D_MODEL * 4);
    hipMalloc(&ctx->d_ck_conv2, 64 * AUD_D_MODEL * 4);
    hipMalloc(&ctx->d_q, 64 * AUD_D_MODEL * 4);
    hipMalloc(&ctx->d_k, 64 * AUD_D_MODEL * 4);
    hipMalloc(&ctx->d_v, 64 * AUD_D_MODEL * 4);
    hipMalloc(&ctx->d_ln_f, 64 * AUD_D_MODEL * 4);
    hipMalloc(&ctx->d_p2, 64 * AUD_OUT_DIM * 4);
    hipMalloc(&ctx->d_out, 16 * AUD_OUT_DIM * 4);
    hipMalloc(&ctx->d_ln_b, 64 * AUD_D_MODEL * 2);
    hipMalloc(&ctx->d_att_b, 64 * AUD_D_MODEL * 2);
    hipMalloc(&ctx->d_ff_b, 64 * AUD_FFN_DIM * 2);
    hipMalloc(&ctx->d_p1_b, 64 * AUD_OUT_DIM * 2);

    size_t elem_sz = ctx->kv_f16 ? 2 : 4;
    ctx->kv_layer_stride = size_t(AUD_MAX_CTX) * AUD_D_MODEL * elem_sz;
    hipMalloc(&ctx->kv_slab, ctx->kv_layer_stride * AUD_N_LAYERS * 2);
    hipStreamSynchronize(ctx->stream);
    return ctx;
}

void hip_audio_clear_kv(void* h) {
    auto* ctx = static_cast<HipAudioCtx*>(h);
    ctx->kv_iter = 0;
    ctx->kv_len = 0;
}

int hip_audio_encode_mel(
    void* h,
    const float* mel_host, int mel_len,
    int trim_pre, int trim_suf,
    float* out_pooled_host,
    float* ck_conv2_host,
    float* ck_l0_host,
    float* ck_l12_host,
    float* ck_l23_host,
    float* ck_fln_host,
    float* ck_proj_host,
    int* kv_info_out /* [3]: pos_off, kv_before, kv_after */)
{
    auto* ctx = static_cast<HipAudioCtx*>(h);
    int n_conv = (mel_len - 1) / 2 + 1;
    int n_tok = n_conv - trim_pre - trim_suf;
    if (n_tok <= 0 || n_tok > 64 || mel_len > 128) return -1;

    int kv_before_pre_clear = ctx->kv_len;
    if (ctx->kv_len + n_conv >= AUD_MAX_CTX) hip_audio_clear_kv(ctx);
    int pos_off = ctx->kv_iter * n_tok;
    if (pos_off + n_tok > AUD_MAX_CTX) { hip_audio_clear_kv(ctx); pos_off = 0; }
    int n_cached = ctx->kv_len;
    int total_kv = n_cached + n_tok;

    HIP_CHK(hipMemcpyAsync(ctx->d_mel, mel_host, size_t(AUD_N_MEL) * mel_len * 4, hipMemcpyHostToDevice, ctx->stream));
    hipLaunchKernelGGL(aud_conv1d_gelu_kernel, dim3((mel_len + 63) / 64, AUD_D_MODEL), dim3(64), 0, ctx->stream,
                       ctx->d_mel, AUD_N_MEL, mel_len, ctx->conv1_w, ctx->conv1_b, AUD_D_MODEL, 1, ctx->d_c1, mel_len);
    hipLaunchKernelGGL(aud_conv1d_gelu_kernel, dim3((n_conv + 63) / 64, AUD_D_MODEL), dim3(64), 0, ctx->stream,
                       ctx->d_c1, AUD_D_MODEL, mel_len, ctx->conv2_w, ctx->conv2_b, AUD_D_MODEL, 2, ctx->d_c2, n_conv);
    hipLaunchKernelGGL(aud_trim_pos_kernel, dim3(AUD_D_MODEL / 128, n_tok), dim3(128), 0, ctx->stream,
                       ctx->d_c2, n_conv, trim_pre, n_tok, ctx->pos_emb, pos_off, ck_conv2_host ? ctx->d_ck_conv2 : nullptr, ctx->d_x);
    if (ck_conv2_host) HIP_CHK(hipMemcpyAsync(ck_conv2_host, ctx->d_ck_conv2, size_t(n_tok) * AUD_D_MODEL * 4, hipMemcpyDeviceToHost, ctx->stream));

    auto gdim = [&](int N) { return dim3((N + 63) / 64, (n_tok + 63) / 64); };
    for (int l = 0; l < AUD_N_LAYERS; ++l) {
        const auto& ly = ctx->ly[l];
        hipLaunchKernelGGL(aud_layernorm_kernel, dim3(n_tok), dim3(256), 0, ctx->stream,
                           ctx->d_x, ly.ln1_w, ly.ln1_b, nullptr, ctx->d_ln_b, AUD_D_MODEL, AUD_LN_EPS);
        hipLaunchKernelGGL(aud_bf16_gemm_wmma_kernel, gdim(AUD_D_MODEL), dim3(128), 0, ctx->stream,
                           ctx->d_ln_b, ly.q_w, ly.q_b, nullptr, ctx->d_q, nullptr, n_tok, AUD_D_MODEL, AUD_D_MODEL, 0);
        hipLaunchKernelGGL(aud_bf16_gemm_wmma_kernel, gdim(AUD_D_MODEL), dim3(128), 0, ctx->stream,
                           ctx->d_ln_b, ly.k_w, nullptr, nullptr, ctx->d_k, nullptr, n_tok, AUD_D_MODEL, AUD_D_MODEL, 0);
        hipLaunchKernelGGL(aud_bf16_gemm_wmma_kernel, gdim(AUD_D_MODEL), dim3(128), 0, ctx->stream,
                           ctx->d_ln_b, ly.v_w, ly.v_b, nullptr, ctx->d_v, nullptr, n_tok, AUD_D_MODEL, AUD_D_MODEL, 0);

        uint8_t* kp = ctx->kv_slab + size_t(l) * 2 * ctx->kv_layer_stride;
        uint8_t* vp = kp + ctx->kv_layer_stride;
        hipLaunchKernelGGL(aud_kv_store_kernel, dim3((n_tok * AUD_D_MODEL + 255) / 256), dim3(256), 0, ctx->stream,
                           ctx->d_k, ctx->d_v,
                           ctx->kv_f16 ? reinterpret_cast<__half*>(kp) : nullptr,
                           ctx->kv_f16 ? reinterpret_cast<__half*>(vp) : nullptr,
                           ctx->kv_f16 ? nullptr : reinterpret_cast<float*>(kp),
                           ctx->kv_f16 ? nullptr : reinterpret_cast<float*>(vp),
                           n_cached, n_tok, ctx->kv_f16);
        hipLaunchKernelGGL(aud_attn_hd64_kernel, dim3(n_tok, AUD_N_HEADS), dim3(64), 0, ctx->stream,
                           ctx->d_q,
                           ctx->kv_f16 ? reinterpret_cast<__half*>(kp) : nullptr,
                           ctx->kv_f16 ? reinterpret_cast<__half*>(vp) : nullptr,
                           ctx->kv_f16 ? nullptr : reinterpret_cast<float*>(kp),
                           ctx->kv_f16 ? nullptr : reinterpret_cast<float*>(vp),
                           ctx->d_att_b, total_kv, ctx->kv_f16);
        hipLaunchKernelGGL(aud_bf16_gemm_wmma_kernel, gdim(AUD_D_MODEL), dim3(128), 0, ctx->stream,
                           ctx->d_att_b, ly.o_w, ly.o_b, ctx->d_x, ctx->d_x, nullptr, n_tok, AUD_D_MODEL, AUD_D_MODEL, 0);

        hipLaunchKernelGGL(aud_layernorm_kernel, dim3(n_tok), dim3(256), 0, ctx->stream,
                           ctx->d_x, ly.ln2_w, ly.ln2_b, nullptr, ctx->d_ln_b, AUD_D_MODEL, AUD_LN_EPS);
        hipLaunchKernelGGL(aud_bf16_gemm_wmma_kernel, gdim(AUD_FFN_DIM), dim3(128), 0, ctx->stream,
                           ctx->d_ln_b, ly.fc1_w, ly.fc1_b, nullptr, nullptr, ctx->d_ff_b, n_tok, AUD_FFN_DIM, AUD_D_MODEL, 1);
        hipLaunchKernelGGL(aud_bf16_gemm_wmma_kernel, gdim(AUD_D_MODEL), dim3(128), 0, ctx->stream,
                           ctx->d_ff_b, ly.fc2_w, ly.fc2_b, ctx->d_x, ctx->d_x, nullptr, n_tok, AUD_D_MODEL, AUD_FFN_DIM, 0);

        if (l == 0 && ck_l0_host) HIP_CHK(hipMemcpyAsync(ck_l0_host, ctx->d_x, size_t(n_tok) * AUD_D_MODEL * 4, hipMemcpyDeviceToHost, ctx->stream));
        if (l == 12 && ck_l12_host) HIP_CHK(hipMemcpyAsync(ck_l12_host, ctx->d_x, size_t(n_tok) * AUD_D_MODEL * 4, hipMemcpyDeviceToHost, ctx->stream));
        if (l == 23 && ck_l23_host) HIP_CHK(hipMemcpyAsync(ck_l23_host, ctx->d_x, size_t(n_tok) * AUD_D_MODEL * 4, hipMemcpyDeviceToHost, ctx->stream));
    }

    ctx->kv_iter += 1;
    ctx->kv_len = total_kv;

    hipLaunchKernelGGL(aud_layernorm_kernel, dim3(n_tok), dim3(256), 0, ctx->stream,
                       ctx->d_x, ctx->fln_w, ctx->fln_b, ck_fln_host ? ctx->d_ln_f : nullptr, ctx->d_ln_b, AUD_D_MODEL, AUD_LN_EPS);
    if (ck_fln_host) HIP_CHK(hipMemcpyAsync(ck_fln_host, ctx->d_ln_f, size_t(n_tok) * AUD_D_MODEL * 4, hipMemcpyDeviceToHost, ctx->stream));
    hipLaunchKernelGGL(aud_bf16_gemm_wmma_kernel, gdim(AUD_OUT_DIM), dim3(128), 0, ctx->stream,
                       ctx->d_ln_b, ctx->p1_w, ctx->p1_b, nullptr, nullptr, ctx->d_p1_b, n_tok, AUD_OUT_DIM, AUD_D_MODEL, 2);
    hipLaunchKernelGGL(aud_bf16_gemm_wmma_kernel, gdim(AUD_OUT_DIM), dim3(128), 0, ctx->stream,
                       ctx->d_p1_b, ctx->p2_w, ctx->p2_b, nullptr, ctx->d_p2, nullptr, n_tok, AUD_OUT_DIM, AUD_OUT_DIM, 0);
    if (ck_proj_host) HIP_CHK(hipMemcpyAsync(ck_proj_host, ctx->d_p2, size_t(n_tok) * AUD_OUT_DIM * 4, hipMemcpyDeviceToHost, ctx->stream));

    int n_out = (n_tok - AUD_POOL_STEP) / AUD_POOL_STEP + 1;
    hipLaunchKernelGGL(aud_avgpool5_kernel, dim3(AUD_OUT_DIM / 128, n_out), dim3(128), 0, ctx->stream,
                       ctx->d_p2, ctx->d_out, n_out);
    HIP_CHK(hipMemcpyAsync(out_pooled_host, ctx->d_out, size_t(n_out) * AUD_OUT_DIM * 4, hipMemcpyDeviceToHost, ctx->stream));
    HIP_CHK(hipStreamSynchronize(ctx->stream));

    if (kv_info_out) {
        kv_info_out[0] = pos_off;
        kv_info_out[1] = kv_before_pre_clear;
        kv_info_out[2] = total_kv;
    }
    return n_out;
}

void hip_audio_destroy(void* h) {
    auto* ctx = static_cast<HipAudioCtx*>(h);
    if (!ctx) return;
    hipFree(ctx->w_slab); hipFree(ctx->kv_slab);
    hipFree(ctx->d_mel); hipFree(ctx->d_c1); hipFree(ctx->d_c2);
    hipFree(ctx->d_x); hipFree(ctx->d_ck_conv2);
    hipFree(ctx->d_q); hipFree(ctx->d_k); hipFree(ctx->d_v);
    hipFree(ctx->d_ln_f); hipFree(ctx->d_p2); hipFree(ctx->d_out);
    hipFree(ctx->d_ln_b); hipFree(ctx->d_att_b); hipFree(ctx->d_ff_b); hipFree(ctx->d_p1_b);
    hipStreamDestroy(ctx->stream);
    delete ctx;
}

} // extern "C"
