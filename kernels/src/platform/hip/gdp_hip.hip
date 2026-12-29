// SPDX-License-Identifier: MIT OR Apache-2.0
// Native ROCm HIP Rank-3 Householder Gated Delta Product (GDP) scan for AMD RDNA 3.5 (gfx1151, Wave32, 0 spills).
// Preserves MISFIT's exact F32 arithmetic (no BF16 rounding) and exact [r=3, ng, d] / [r=3, ng, v] / [r=3, ng]
// channel ordering across conv1d+SiLU, L2 norm, 3-step rank-1 Householder updates, and gated per-head RMS norm.
// Wave32 VGPR-resident per-head scan structure adapted from Apache-2.0 Crucible (6e01f7e6); see THIRD-PARTY-NOTICES.md.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

extern "C" int misfit_fitq2_hip_get_dev_id();

namespace {

constexpr int kGdpD = 128;
constexpr int kGdpV = 64;
constexpr int kGdpR = 3;
constexpr size_t kGdpMaxPinnedBytes = 128u * 1024u * 1024u;

struct GdpHipState {
    int32_t ch = 0;
    int32_t ng = 0;
    int32_t v_dim = 0;
    int32_t d_state = 0;
    size_t alloc_bytes = 0;
    float* d_blob = nullptr;
    float* d_conv = nullptr; // [3, ch]
    float* d_ssm = nullptr;  // [ng, v_dim, d_state]
};

struct GdpHipWeights {
    int32_t ch = 0;
    int32_t ng = 0;
    int32_t v_dim = 0;
    size_t alloc_bytes = 0;
    float* d_blob = nullptr;
    float* d_conv1d = nullptr;   // [ch, 4]
    float* d_a = nullptr;        // [ng]
    float* d_dt_bias = nullptr;  // [ng]
    float* d_ssm_norm = nullptr; // [ng, v_dim]
};

struct GdpHipScratch {
    std::mutex mu;
    hipStream_t stream = nullptr;
    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_stop = nullptr;
    int uma_checked = 0;
    bool use_uma = false;

    float* h_in = nullptr;
    float* h_in_dev = nullptr;
    size_t h_in_cap = 0;
    float* d_in = nullptr;
    size_t d_in_cap = 0;

    float* h_out = nullptr;
    float* h_out_dev = nullptr;
    size_t h_out_cap = 0;
    float* d_out = nullptr;
    size_t d_out_cap = 0;
};

GdpHipScratch g_gdp;

inline void g_set_dev() {
    const int dev = misfit_fitq2_hip_get_dev_id();
    if (dev >= 0) (void)hipSetDevice(dev);
}

void g_write_err(char* buf, int cap, const char* msg) {
    if (buf && cap > 0) std::snprintf(buf, static_cast<size_t>(cap), "%s", msg ? msg : "unknown GDP HIP error");
}

void g_write_hip_err(char* buf, int cap, const char* prefix, hipError_t st) {
    if (buf && cap > 0) std::snprintf(buf, static_cast<size_t>(cap), "%s: %s (%d)", prefix, hipGetErrorString(st), static_cast<int>(st));
}

bool g_ensure_stream(char* err_buf, int err_cap) {
    if (g_gdp.stream) return true;
    hipError_t st = hipStreamCreateWithFlags(&g_gdp.stream, hipStreamNonBlocking);
    if (st != hipSuccess) { g_write_hip_err(err_buf, err_cap, "gdp hipStreamCreate failed", st); return false; }
    return true;
}

bool g_ensure_events() {
    if (g_gdp.ev_start && g_gdp.ev_stop) return true;
    if (!g_gdp.ev_start && hipEventCreate(&g_gdp.ev_start) != hipSuccess) { g_gdp.ev_start = nullptr; return false; }
    if (!g_gdp.ev_stop && hipEventCreate(&g_gdp.ev_stop) != hipSuccess) { g_gdp.ev_stop = nullptr; return false; }
    return true;
}

bool g_uma_enabled() {
    if (g_gdp.uma_checked) return g_gdp.use_uma;
    g_gdp.uma_checked = 1;
    const char* env_m = std::getenv("MISFIT_HIP_UMA");
    const char* env_t = std::getenv("TORC_HIP_UMA");
    if ((env_m && env_m[0] == '0') || (env_t && env_t[0] == '0')) {
        g_gdp.use_uma = false;
        return false;
    }
    const int dev = misfit_fitq2_hip_get_dev_id();
    int is_apu = 0;
    if (dev >= 0 && hipDeviceGetAttribute(&is_apu, hipDeviceAttributeIntegrated, dev) == hipSuccess) {
        g_gdp.use_uma = (is_apu != 0);
    } else {
        g_gdp.use_uma = false;
    }
    return g_gdp.use_uma;
}

template <typename T>
bool g_ensure_buf(T** ptr, size_t* cap, size_t need, char* err_buf, int err_cap) {
    if (need <= *cap) return true;
    if (*ptr) { (void)hipFree(*ptr); *ptr = nullptr; *cap = 0; }
    const size_t alloc_n = (need < 1024) ? 1024 : (need + need / 2);
    hipError_t st = hipMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T));
    if (st != hipSuccess) { g_write_hip_err(err_buf, err_cap, "gdp hipMalloc failed", st); return false; }
    *cap = alloc_n;
    return true;
}

template <typename T>
bool g_ensure_pinned(T** ptr, T** dev_ptr, size_t* cap, size_t need, bool want_mapped) {
    if (need * sizeof(T) > kGdpMaxPinnedBytes) return false;
    if (need <= *cap && (!want_mapped || *dev_ptr != nullptr)) return true;
    if (*ptr) { (void)hipHostFree(*ptr); *ptr = nullptr; *dev_ptr = nullptr; *cap = 0; }
    size_t alloc_n = (need < 1024) ? 1024 : (need + need / 2);
    if (alloc_n * sizeof(T) > kGdpMaxPinnedBytes) alloc_n = kGdpMaxPinnedBytes / sizeof(T);
    if (alloc_n < need) return false;
    hipError_t st = hipErrorUnknown;
    if (want_mapped) {
        st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocMapped | hipHostMallocNonCoherent);
        if (st != hipSuccess) st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocNonCoherent);
        if (st != hipSuccess) st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocMapped);
        if (st == hipSuccess) {
            if (hipHostGetDevicePointer(reinterpret_cast<void**>(dev_ptr), *ptr, 0) != hipSuccess) {
                (void)hipHostFree(*ptr);
                *ptr = nullptr;
                *dev_ptr = nullptr;
                return false;
            }
        }
    } else {
        st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocDefault);
    }
    if (st != hipSuccess) {
        *ptr = nullptr; *dev_ptr = nullptr; *cap = 0;
        return false;
    }
    *cap = alloc_n;
    return true;
}

__device__ __forceinline__ float gdp_wave_sum(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        x += __shfl_xor(x, d, 32);
    }
    return x;
}

__device__ __forceinline__ float gdp_wave_dot4(const float (&a)[4], const float (&b)[4]) {
    float s = fmaf(a[0], b[0], fmaf(a[1], b[1], fmaf(a[2], b[2], a[3] * b[3])));
    return gdp_wave_sum(s);
}

__device__ __forceinline__ float gdp_silu(float x) {
    return x / (1.0f + expf(-x));
}

// 1 workgroup per head (ng blocks), 32 waves x 32 lanes (1024 threads).
// Exact F32 arithmetic, VGPR-resident state[2][4] across the entire prefill block.
// MISFIT channel order:
//   d_k:    [r=3, ng, 128] -> (p * ng + h) * 128 + col
//   d_v:    [r=3, ng, 64]  -> (p * ng + h) * 64 + vr
//   d_beta: [r=3, ng]      -> p * ng + h
__global__ void __launch_bounds__(1024) gdp_scan_kernel(
    const float* __restrict__ d_q,
    const float* __restrict__ d_k,
    const float* __restrict__ d_v,
    const float* __restrict__ d_gate,
    const float* __restrict__ d_beta,
    const float* __restrict__ d_alpha,
    const float* __restrict__ d_conv1d,
    const float* __restrict__ d_a,
    const float* __restrict__ d_dt_bias,
    const float* __restrict__ d_ssm_norm,
    float* __restrict__ d_conv,
    float* __restrict__ d_ssm,
    float* __restrict__ d_rec_out,
    int n,
    int ng,
    float decay_min,
    float rms_eps) {
    __shared__ float s_qk[4][kGdpD];
    __shared__ float s_v[kGdpR][kGdpV];
    __shared__ float s_gate[kGdpV];
    __shared__ float s_norm[kGdpV];
    __shared__ float s_readout[kGdpV];
    __shared__ float s_beta[kGdpR];
    __shared__ float s_alpha;

    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int dim_q = ng * kGdpD;
    const int dim_k = kGdpR * ng * kGdpD;
    const int dim_v = kGdpR * ng * kGdpV;
    const int ch = dim_q + dim_k + dim_v;
    const int dim_g = ng * kGdpV;
    constexpr float q_scale = 0.08838834764831844f; // 1 / sqrt(128)

    // Load SSM state [64, 128] into VGPRs: wave owns rows `wave` and `wave + 32`, lane owns cols `lane + 32*i`.
    float state[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t row_off = (static_cast<size_t>(h) * kGdpV + static_cast<size_t>(r * 32 + wave)) * kGdpD;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            state[r][i] = d_ssm[row_off + lane + i * 32];
        }
    }

    // Pre-loop conv1d history & filter weight setup (keep weights loaded from global or cached cleanly to avoid spills).
    float qk_h0[4], qk_h1[4], qk_h2[4];
    int qk_ch[4];
    if (tid < 128) {
        const int p = wave - 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * 32;
            const int c = (wave == 0) ? (h * kGdpD + col) : (dim_q + (p * ng + h) * kGdpD + col);
            qk_ch[i] = c;
            qk_h0[i] = d_conv[c];
            qk_h1[i] = d_conv[ch + c];
            qk_h2[i] = d_conv[2 * ch + c];
        }
    }

    float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f;
    float4 vw = {0.0f, 0.0f, 0.0f, 0.0f};
    int v_ch = 0;
    int vp = 0, vr = 0;
    if (tid >= 128 && tid < 320) {
        const int vi = tid - 128;
        vp = vi >> 6;
        vr = vi & 63;
        v_ch = dim_q + dim_k + (vp * ng + h) * kGdpV + vr;
        vh0 = d_conv[v_ch];
        vh1 = d_conv[ch + v_ch];
        vh2 = d_conv[2 * ch + v_ch];
        vw = *reinterpret_cast<const float4*>(d_conv1d + static_cast<size_t>(v_ch) * 4);
    }

    if (tid >= 320 && tid < 384) {
        const int gr = tid - 320;
        s_norm[gr] = d_ssm_norm[static_cast<size_t>(h) * kGdpV + gr];
    }
    float a_h = 0.0f;
    float dt_bias_h = 0.0f;
    if (tid == 387) {
        a_h = d_a[h];
        dt_bias_h = d_dt_bias[h];
    }

    for (int t = 0; t < n; ++t) {
        // 1. Conv1d + SiLU + L2-norm(Q,K) + gate SiLU + beta sigmoid + alpha decay
        if (tid < 128) {
            float vec[4];
            float ss = 0.0f;
            const int p = wave - 1;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = lane + i * 32;
                const float raw = (wave == 0)
                    ? d_q[static_cast<size_t>(t) * dim_q + h * kGdpD + col]
                    : d_k[static_cast<size_t>(t) * dim_k + (p * ng + h) * kGdpD + col];
                const float4 w = *reinterpret_cast<const float4*>(d_conv1d + static_cast<size_t>(qk_ch[i]) * 4);
                const float y = fmaf(raw, w.w, fmaf(qk_h2[i], w.z, fmaf(qk_h1[i], w.y, qk_h0[i] * w.x)));
                qk_h0[i] = qk_h1[i];
                qk_h1[i] = qk_h2[i];
                qk_h2[i] = raw;
                const float sv = gdp_silu(y);
                vec[i] = sv;
                ss = fmaf(sv, sv, ss);
            }
            ss = gdp_wave_sum(ss);
            const float inv = 1.0f / sqrtf(ss + 1e-6f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_qk[wave][lane + i * 32] = vec[i] * inv;
            }
        } else if (tid < 320) {
            const float raw = d_v[static_cast<size_t>(t) * dim_v + (vp * ng + h) * kGdpV + vr];
            const float y = fmaf(raw, vw.w, fmaf(vh2, vw.z, fmaf(vh1, vw.y, vh0 * vw.x)));
            vh0 = vh1;
            vh1 = vh2;
            vh2 = raw;
            s_v[vp][vr] = gdp_silu(y);
        } else if (tid < 384) {
            const int gr = tid - 320;
            const float g = d_gate[static_cast<size_t>(t) * dim_g + h * kGdpV + gr];
            s_gate[gr] = gdp_silu(g);
        } else if (tid < 387) {
            const int bp = tid - 384;
            const float raw_b = d_beta[static_cast<size_t>(t) * (kGdpR * ng) + bp * ng + h];
            s_beta[bp] = 1.0f / (1.0f + expf(-raw_b));
        } else if (tid == 387) {
            const float xa = d_alpha[static_cast<size_t>(t) * ng + h] + dt_bias_h;
            const float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
            float gv = sp * a_h;
            if (decay_min < 0.0f) gv = fminf(fmaxf(gv, decay_min), 0.0f);
            s_alpha = expf(gv);
        }
        __syncthreads();

        // 2. Decay + 3 ordered Householder updates + readout (all 32 waves)
        const float alpha = s_alpha;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
#pragma unroll
            for (int i = 0; i < 4; ++i) state[r][i] *= alpha;
        }
#pragma unroll
        for (int p = 0; p < kGdpR; ++p) {
            const float key[4] = {
                s_qk[1 + p][lane], s_qk[1 + p][lane + 32],
                s_qk[1 + p][lane + 64], s_qk[1 + p][lane + 96]
            };
            const float bp = s_beta[p];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float pred = gdp_wave_dot4(state[r], key);
                const float delta = (s_v[p][r * 32 + wave] - pred) * bp;
#pragma unroll
                for (int i = 0; i < 4; ++i) state[r][i] = fmaf(delta, key[i], state[r][i]);
            }
        }
        const float qry[4] = {
            s_qk[0][lane], s_qk[0][lane + 32],
            s_qk[0][lane + 64], s_qk[0][lane + 96]
        };
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float ro = gdp_wave_dot4(state[r], qry) * q_scale;
            if (lane == 0) s_readout[r * 32 + wave] = ro;
        }
        __syncthreads();

        // 3. Gated per-head RMS norm (wave 0)
        if (wave == 0) {
            const float y0 = s_readout[lane] * s_gate[lane];
            const float y1 = s_readout[lane + 32] * s_gate[lane + 32];
            const float ss = gdp_wave_sum(fmaf(y1, y1, y0 * y0));
            const float inv_rms = 1.0f / sqrtf(ss / static_cast<float>(kGdpV) + rms_eps);
            float* dst = d_rec_out + static_cast<size_t>(t) * dim_g + h * kGdpV;
            dst[lane] = y0 * inv_rms * s_norm[lane];
            dst[lane + 32] = y1 * inv_rms * s_norm[lane + 32];
        }
        __syncthreads();
    }

    // Write back SSM state and conv1d history once per block.
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t row_off = (static_cast<size_t>(h) * kGdpV + static_cast<size_t>(r * 32 + wave)) * kGdpD;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            d_ssm[row_off + lane + i * 32] = state[r][i];
        }
    }
    if (tid < 128) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = qk_ch[i];
            d_conv[c] = qk_h0[i];
            d_conv[ch + c] = qk_h1[i];
            d_conv[2 * ch + c] = qk_h2[i];
        }
    } else if (tid < 320) {
        d_conv[v_ch] = vh0;
        d_conv[ch + v_ch] = vh1;
        d_conv[2 * ch + v_ch] = vh2;
    }
}

constexpr int kGdpMaxBatchSlots = 16;

struct GdpBatchSlotsMeta {
    float* d_conv[kGdpMaxBatchSlots];
    float* d_ssm[kGdpMaxBatchSlots];
};

// Parallel multi-slot 1-token-per-slot GDP scan: grid=(ng, n_slots, 1), block=(1024, 1, 1).
// Eliminates per-slot host round-trips and stream syncs during multi-client batched decode.
__global__ void __launch_bounds__(1024) gdp_scan_batch_slots_kernel(
    const float* __restrict__ d_q,
    const float* __restrict__ d_k,
    const float* __restrict__ d_v,
    const float* __restrict__ d_gate,
    const float* __restrict__ d_beta,
    const float* __restrict__ d_alpha,
    const float* __restrict__ d_conv1d,
    const float* __restrict__ d_a,
    const float* __restrict__ d_dt_bias,
    const float* __restrict__ d_ssm_norm,
    GdpBatchSlotsMeta meta,
    float* __restrict__ d_rec_out,
    int ng,
    float decay_min,
    float rms_eps) {
    __shared__ float s_qk[4][kGdpD];
    __shared__ float s_v[kGdpR][kGdpV];
    __shared__ float s_gate[kGdpV];
    __shared__ float s_norm[kGdpV];
    __shared__ float s_readout[kGdpV];
    __shared__ float s_beta[kGdpR];
    __shared__ float s_alpha;

    const int h = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    float* d_conv = meta.d_conv[b];
    float* d_ssm = meta.d_ssm[b];

    const int dim_q = ng * kGdpD;
    const int dim_k = kGdpR * ng * kGdpD;
    const int dim_v = kGdpR * ng * kGdpV;
    const int ch = dim_q + dim_k + dim_v;
    const int dim_g = ng * kGdpV;
    constexpr float q_scale = 0.08838834764831844f; // 1 / sqrt(128)

    float state[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t row_off = (static_cast<size_t>(h) * kGdpV + static_cast<size_t>(r * 32 + wave)) * kGdpD;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            state[r][i] = d_ssm[row_off + lane + i * 32];
        }
    }

    if (tid < 128) {
        float vec[4];
        float ss = 0.0f;
        const int p = wave - 1;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = lane + i * 32;
            const int c = (wave == 0) ? (h * kGdpD + col) : (dim_q + (p * ng + h) * kGdpD + col);
            const float h0 = d_conv[c];
            const float h1 = d_conv[ch + c];
            const float h2 = d_conv[2 * ch + c];
            const float raw = (wave == 0)
                ? d_q[static_cast<size_t>(b) * dim_q + h * kGdpD + col]
                : d_k[static_cast<size_t>(b) * dim_k + (p * ng + h) * kGdpD + col];
            const float4 w = *reinterpret_cast<const float4*>(d_conv1d + static_cast<size_t>(c) * 4);
            const float y = fmaf(raw, w.w, fmaf(h2, w.z, fmaf(h1, w.y, h0 * w.x)));
            d_conv[c] = h1;
            d_conv[ch + c] = h2;
            d_conv[2 * ch + c] = raw;
            const float sv = gdp_silu(y);
            vec[i] = sv;
            ss = fmaf(sv, sv, ss);
        }
        ss = gdp_wave_sum(ss);
        const float inv = 1.0f / sqrtf(ss + 1e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_qk[wave][lane + i * 32] = vec[i] * inv;
        }
    } else if (tid < 320) {
        const int vi = tid - 128;
        const int vp = vi >> 6;
        const int vr = vi & 63;
        const int v_ch = dim_q + dim_k + (vp * ng + h) * kGdpV + vr;
        const float h0 = d_conv[v_ch];
        const float h1 = d_conv[ch + v_ch];
        const float h2 = d_conv[2 * ch + v_ch];
        const float4 vw = *reinterpret_cast<const float4*>(d_conv1d + static_cast<size_t>(v_ch) * 4);
        const float raw = d_v[static_cast<size_t>(b) * dim_v + (vp * ng + h) * kGdpV + vr];
        const float y = fmaf(raw, vw.w, fmaf(h2, vw.z, fmaf(h1, vw.y, h0 * vw.x)));
        d_conv[v_ch] = h1;
        d_conv[ch + v_ch] = h2;
        d_conv[2 * ch + v_ch] = raw;
        s_v[vp][vr] = gdp_silu(y);
    } else if (tid < 384) {
        const int gr = tid - 320;
        s_norm[gr] = d_ssm_norm[static_cast<size_t>(h) * kGdpV + gr];
        const float g = d_gate[static_cast<size_t>(b) * dim_g + h * kGdpV + gr];
        s_gate[gr] = gdp_silu(g);
    } else if (tid < 387) {
        const int bp = tid - 384;
        const float raw_b = d_beta[static_cast<size_t>(b) * (kGdpR * ng) + bp * ng + h];
        s_beta[bp] = 1.0f / (1.0f + expf(-raw_b));
    } else if (tid == 387) {
        const float xa = d_alpha[static_cast<size_t>(b) * ng + h] + d_dt_bias[h];
        const float sp = (xa > 20.0f) ? xa : log1pf(expf(xa));
        float gv = sp * d_a[h];
        if (decay_min < 0.0f) gv = fminf(fmaxf(gv, decay_min), 0.0f);
        s_alpha = expf(gv);
    }
    __syncthreads();

    const float alpha = s_alpha;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) state[r][i] *= alpha;
    }
#pragma unroll
    for (int p = 0; p < kGdpR; ++p) {
        const float key[4] = {
            s_qk[1 + p][lane], s_qk[1 + p][lane + 32],
            s_qk[1 + p][lane + 64], s_qk[1 + p][lane + 96]
        };
        const float bp = s_beta[p];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float pred = gdp_wave_dot4(state[r], key);
            const float delta = (s_v[p][r * 32 + wave] - pred) * bp;
#pragma unroll
            for (int i = 0; i < 4; ++i) state[r][i] = fmaf(delta, key[i], state[r][i]);
        }
    }
    const float qry[4] = {
        s_qk[0][lane], s_qk[0][lane + 32],
        s_qk[0][lane + 64], s_qk[0][lane + 96]
    };
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float ro = gdp_wave_dot4(state[r], qry) * q_scale;
        if (lane == 0) s_readout[r * 32 + wave] = ro;
    }
    __syncthreads();

    if (wave == 0) {
        const float y0 = s_readout[lane] * s_gate[lane];
        const float y1 = s_readout[lane + 32] * s_gate[lane + 32];
        const float ss = gdp_wave_sum(fmaf(y1, y1, y0 * y0));
        const float inv_rms = 1.0f / sqrtf(ss / static_cast<float>(kGdpV) + rms_eps);
        float* dst = d_rec_out + static_cast<size_t>(b) * dim_g + h * kGdpV;
        dst[lane] = y0 * inv_rms * s_norm[lane];
        dst[lane + 32] = y1 * inv_rms * s_norm[lane + 32];
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const size_t row_off = (static_cast<size_t>(h) * kGdpV + static_cast<size_t>(r * 32 + wave)) * kGdpD;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            d_ssm[row_off + lane + i * 32] = state[r][i];
        }
    }
}

} // namespace

extern "C" {

int misfit_gdp_hip_alloc_state(
    int32_t ng,
    void** out_handle,
    size_t* out_bytes,
    char* err_buf,
    int err_cap) {
    if (!out_handle || (ng != 12 && ng != 24)) {
        g_write_err(err_buf, err_cap, "invalid GDP state alloc args (expected ng=12 or 24)");
        return -1;
    }
    g_set_dev();
    const int32_t ch = ng * (kGdpD + kGdpR * kGdpD + kGdpR * kGdpV);
    const size_t conv_elems = 3u * static_cast<size_t>(ch);
    const size_t ssm_elems = static_cast<size_t>(ng) * kGdpV * kGdpD;
    const size_t total_bytes = (conv_elems + ssm_elems) * sizeof(float);
    auto* st_obj = new GdpHipState();
    st_obj->ch = ch;
    st_obj->ng = ng;
    st_obj->v_dim = kGdpV;
    st_obj->d_state = kGdpD;
    st_obj->alloc_bytes = total_bytes;
    hipError_t st = hipMalloc(reinterpret_cast<void**>(&st_obj->d_blob), total_bytes);
    if (st == hipSuccess) st = hipMemset(st_obj->d_blob, 0, total_bytes);
    if (st != hipSuccess) {
        if (st_obj->d_blob) (void)hipFree(st_obj->d_blob);
        delete st_obj;
        g_write_hip_err(err_buf, err_cap, "gdp state hipMalloc failed", st);
        return -2;
    }
    st_obj->d_conv = st_obj->d_blob;
    st_obj->d_ssm = st_obj->d_blob + conv_elems;
    *out_handle = st_obj;
    if (out_bytes) *out_bytes = total_bytes;
    return 0;
}

void misfit_gdp_hip_free_state(void* handle) {
    if (!handle) return;
    g_set_dev();
    auto* s = static_cast<GdpHipState*>(handle);
    if (s->d_blob) (void)hipFree(s->d_blob);
    delete s;
}

int misfit_gdp_hip_upload_state(
    void* handle,
    const float* h_conv,
    const float* h_ssm,
    char* err_buf,
    int err_cap) {
    if (!handle || !h_conv || !h_ssm) {
        g_write_err(err_buf, err_cap, "null arg in misfit_gdp_hip_upload_state");
        return -1;
    }
    g_set_dev();
    auto* s = static_cast<GdpHipState*>(handle);
    const size_t conv_bytes = 3u * static_cast<size_t>(s->ch) * sizeof(float);
    const size_t ssm_bytes = static_cast<size_t>(s->ng) * s->v_dim * s->d_state * sizeof(float);
    hipError_t st = hipMemcpy(s->d_conv, h_conv, conv_bytes, hipMemcpyHostToDevice);
    if (st == hipSuccess) st = hipMemcpy(s->d_ssm, h_ssm, ssm_bytes, hipMemcpyHostToDevice);
    if (st != hipSuccess) {
        g_write_hip_err(err_buf, err_cap, "gdp upload state failed", st);
        return -2;
    }
    return 0;
}

int misfit_gdp_hip_download_state(
    void* handle,
    float* h_conv,
    float* h_ssm,
    char* err_buf,
    int err_cap) {
    if (!handle || !h_conv || !h_ssm) {
        g_write_err(err_buf, err_cap, "null arg in misfit_gdp_hip_download_state");
        return -1;
    }
    g_set_dev();
    auto* s = static_cast<GdpHipState*>(handle);
    const size_t conv_bytes = 3u * static_cast<size_t>(s->ch) * sizeof(float);
    const size_t ssm_bytes = static_cast<size_t>(s->ng) * s->v_dim * s->d_state * sizeof(float);
    hipError_t st = hipMemcpy(h_conv, s->d_conv, conv_bytes, hipMemcpyDeviceToHost);
    if (st == hipSuccess) st = hipMemcpy(h_ssm, s->d_ssm, ssm_bytes, hipMemcpyDeviceToHost);
    if (st != hipSuccess) {
        g_write_hip_err(err_buf, err_cap, "gdp download state failed", st);
        return -2;
    }
    return 0;
}

int misfit_gdp_hip_copy_state(
    void* dst_handle,
    void* src_handle,
    char* err_buf,
    int err_cap) {
    if (!dst_handle || !src_handle) {
        g_write_err(err_buf, err_cap, "null handle in misfit_gdp_hip_copy_state");
        return -1;
    }
    auto* dst = static_cast<GdpHipState*>(dst_handle);
    auto* src = static_cast<GdpHipState*>(src_handle);
    if (dst->alloc_bytes != src->alloc_bytes || dst->ng != src->ng) {
        g_write_err(err_buf, err_cap, "gdp copy_state size/ng mismatch");
        return -1;
    }
    g_set_dev();
    hipError_t st = hipMemcpy(dst->d_blob, src->d_blob, src->alloc_bytes, hipMemcpyDeviceToDevice);
    if (st != hipSuccess) {
        g_write_hip_err(err_buf, err_cap, "gdp copy_state D2D failed", st);
        return -2;
    }
    return 0;
}

int misfit_gdp_hip_upload_weights(
    int32_t ng,
    const float* h_conv1d,
    const float* h_a,
    const float* h_dt_bias,
    const float* h_ssm_norm,
    void** out_handle,
    size_t* out_bytes,
    char* err_buf,
    int err_cap) {
    if (!out_handle || !h_conv1d || !h_a || !h_dt_bias || !h_ssm_norm || (ng != 12 && ng != 24)) {
        g_write_err(err_buf, err_cap, "invalid GDP weights upload args");
        return -1;
    }
    g_set_dev();
    const int32_t ch = ng * (kGdpD + kGdpR * kGdpD + kGdpR * kGdpV);
    const size_t c_el = static_cast<size_t>(ch) * 4u;
    const size_t a_el = static_cast<size_t>(ng);
    const size_t b_el = static_cast<size_t>(ng);
    const size_t n_el = static_cast<size_t>(ng) * kGdpV;
    const size_t total_bytes = (c_el + a_el + b_el + n_el) * sizeof(float);

    auto* w = new GdpHipWeights();
    w->ch = ch;
    w->ng = ng;
    w->v_dim = kGdpV;
    w->alloc_bytes = total_bytes;
    hipError_t st = hipMalloc(reinterpret_cast<void**>(&w->d_blob), total_bytes);
    if (st == hipSuccess) {
        w->d_conv1d = w->d_blob;
        w->d_a = w->d_conv1d + c_el;
        w->d_dt_bias = w->d_a + a_el;
        w->d_ssm_norm = w->d_dt_bias + b_el;
        st = hipMemcpy(w->d_conv1d, h_conv1d, c_el * sizeof(float), hipMemcpyHostToDevice);
        if (st == hipSuccess) st = hipMemcpy(w->d_a, h_a, a_el * sizeof(float), hipMemcpyHostToDevice);
        if (st == hipSuccess) st = hipMemcpy(w->d_dt_bias, h_dt_bias, b_el * sizeof(float), hipMemcpyHostToDevice);
        if (st == hipSuccess) st = hipMemcpy(w->d_ssm_norm, h_ssm_norm, n_el * sizeof(float), hipMemcpyHostToDevice);
    }
    if (st != hipSuccess) {
        if (w->d_blob) (void)hipFree(w->d_blob);
        delete w;
        g_write_hip_err(err_buf, err_cap, "gdp weights upload failed", st);
        return -2;
    }
    *out_handle = w;
    if (out_bytes) *out_bytes = total_bytes;
    return 0;
}

void misfit_gdp_hip_free_weights(void* handle) {
    if (!handle) return;
    g_set_dev();
    auto* w = static_cast<GdpHipWeights*>(handle);
    if (w->d_blob) (void)hipFree(w->d_blob);
    delete w;
}

int misfit_gdp_hip_launch_scan(
    void* state_handle,
    void* weights_handle,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_gate,
    const float* d_beta,
    const float* d_alpha,
    float* d_rec_out,
    int32_t n,
    int32_t ng,
    float decay_min,
    float rms_eps,
    void* stream_ptr,
    char* err_buf,
    int err_cap) {
    if (!state_handle || !weights_handle || !d_q || !d_k || !d_v || !d_gate || !d_beta || !d_alpha || !d_rec_out || n <= 0) {
        g_write_err(err_buf, err_cap, "invalid args in misfit_gdp_hip_launch_scan");
        return -1;
    }
    auto* s = static_cast<GdpHipState*>(state_handle);
    auto* w = static_cast<GdpHipWeights*>(weights_handle);
    if (s->ng != ng || w->ng != ng) {
        g_write_err(err_buf, err_cap, "gdp ng mismatch between state/weights/launch");
        return -1;
    }
    hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
    gdp_scan_kernel<<<dim3(ng, 1, 1), dim3(1024, 1, 1), 0, stream>>>(
        d_q, d_k, d_v, d_gate, d_beta, d_alpha,
        w->d_conv1d, w->d_a, w->d_dt_bias, w->d_ssm_norm,
        s->d_conv, s->d_ssm, d_rec_out,
        n, ng, decay_min, rms_eps);
    hipError_t st = hipGetLastError();
    if (st != hipSuccess) {
        g_write_hip_err(err_buf, err_cap, "gdp_scan_kernel launch failed", st);
        return -2;
    }
    return 0;
}

int misfit_gdp_hip_launch_scan_batch_slots(
    void* const* state_handles,
    int32_t n_slots,
    void* weights_handle,
    const float* d_q,
    const float* d_k,
    const float* d_v,
    const float* d_gate,
    const float* d_beta,
    const float* d_alpha,
    float* d_rec_out,
    int32_t ng,
    float decay_min,
    float rms_eps,
    void* stream_ptr,
    char* err_buf,
    int err_cap) {
    if (!state_handles || n_slots <= 0 || n_slots > kGdpMaxBatchSlots || !weights_handle ||
        !d_q || !d_k || !d_v || !d_gate || !d_beta || !d_alpha || !d_rec_out) {
        g_write_err(err_buf, err_cap, "invalid args in misfit_gdp_hip_launch_scan_batch_slots");
        return -1;
    }
    auto* w = static_cast<GdpHipWeights*>(weights_handle);
    if (w->ng != ng) {
        g_write_err(err_buf, err_cap, "gdp batch_slots weights ng mismatch");
        return -1;
    }
    GdpBatchSlotsMeta meta{};
    for (int32_t b = 0; b < n_slots; ++b) {
        if (!state_handles[b]) {
            g_write_err(err_buf, err_cap, "null state handle in misfit_gdp_hip_launch_scan_batch_slots");
            return -1;
        }
        auto* s = static_cast<GdpHipState*>(state_handles[b]);
        if (s->ng != ng) {
            g_write_err(err_buf, err_cap, "gdp batch_slots state ng mismatch");
            return -1;
        }
        meta.d_conv[b] = s->d_conv;
        meta.d_ssm[b] = s->d_ssm;
    }
    hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
    gdp_scan_batch_slots_kernel<<<dim3(ng, n_slots, 1), dim3(1024, 1, 1), 0, stream>>>(
        d_q, d_k, d_v, d_gate, d_beta, d_alpha,
        w->d_conv1d, w->d_a, w->d_dt_bias, w->d_ssm_norm,
        meta, d_rec_out, ng, decay_min, rms_eps);
    hipError_t st = hipGetLastError();
    if (st != hipSuccess) {
        g_write_hip_err(err_buf, err_cap, "gdp_scan_batch_slots_kernel launch failed", st);
        return -2;
    }
    return 0;
}

int misfit_gdp_hip_scan(
    void* state_handle,
    void* weights_handle,
    const float* h_q,
    const float* h_k,
    const float* h_v,
    const float* h_gate,
    const float* h_beta,
    const float* h_alpha,
    int32_t n,
    int32_t ng,
    float decay_min,
    float rms_eps,
    float* h_rec_out,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!state_handle || !weights_handle || !h_q || !h_k || !h_v || !h_gate || !h_beta || !h_alpha || !h_rec_out || n <= 0) {
        g_write_err(err_buf, err_cap, "invalid args in misfit_gdp_hip_scan");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_gdp.mu);
    g_set_dev();
    if (!g_ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && g_ensure_events();
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_gdp.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        g_write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const size_t q_el = static_cast<size_t>(n) * ng * kGdpD;
    const size_t k_el = static_cast<size_t>(n) * kGdpR * ng * kGdpD;
    const size_t v_el = static_cast<size_t>(n) * kGdpR * ng * kGdpV;
    const size_t g_el = static_cast<size_t>(n) * ng * kGdpV;
    const size_t b_el = static_cast<size_t>(n) * kGdpR * ng;
    const size_t a_el = static_cast<size_t>(n) * ng;
    const size_t in_total = q_el + k_el + v_el + g_el + b_el + a_el;

    const bool want_uma = g_uma_enabled();
    const bool uma_in = want_uma && g_ensure_pinned(&g_gdp.h_in, &g_gdp.h_in_dev, &g_gdp.h_in_cap, in_total, true);
    const bool uma_out = want_uma && g_ensure_pinned(&g_gdp.h_out, &g_gdp.h_out_dev, &g_gdp.h_out_cap, g_el, true);
    if (!uma_in && !g_ensure_buf(&g_gdp.d_in, &g_gdp.d_in_cap, in_total, err_buf, err_cap)) return -3;
    if (!uma_out && !g_ensure_buf(&g_gdp.d_out, &g_gdp.d_out_cap, g_el, err_buf, err_cap)) return -3;

    const bool pin_in = !uma_in && g_ensure_pinned(&g_gdp.h_in, &g_gdp.h_in_dev, &g_gdp.h_in_cap, in_total, false);
    float* stage_in = (uma_in || pin_in) ? g_gdp.h_in : nullptr;
    const size_t oq = 0, ok = oq + q_el, ov = ok + k_el, og = ov + v_el, ob = og + g_el, oa = ob + b_el;

    hipError_t st = hipSuccess;
    const float* din_base = nullptr;
    if (stage_in) {
        std::memcpy(stage_in + oq, h_q, q_el * sizeof(float));
        std::memcpy(stage_in + ok, h_k, k_el * sizeof(float));
        std::memcpy(stage_in + ov, h_v, v_el * sizeof(float));
        std::memcpy(stage_in + og, h_gate, g_el * sizeof(float));
        std::memcpy(stage_in + ob, h_beta, b_el * sizeof(float));
        std::memcpy(stage_in + oa, h_alpha, a_el * sizeof(float));
        if (uma_in) {
            din_base = g_gdp.h_in_dev;
        } else {
            st = hipMemcpyAsync(g_gdp.d_in, stage_in, in_total * sizeof(float), hipMemcpyHostToDevice, stream);
            if (st != hipSuccess) return fail_sync("gdp H2D in failed", st, -4);
            din_base = g_gdp.d_in;
        }
    } else {
        st = hipMemcpyAsync(g_gdp.d_in + oq, h_q, q_el * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(g_gdp.d_in + ok, h_k, k_el * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(g_gdp.d_in + ov, h_v, v_el * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(g_gdp.d_in + og, h_gate, g_el * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(g_gdp.d_in + ob, h_beta, b_el * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(g_gdp.d_in + oa, h_alpha, a_el * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("gdp H2D in failed", st, -4);
        din_base = g_gdp.d_in;
    }

    float* dout_ptr = uma_out ? g_gdp.h_out_dev : g_gdp.d_out;
    if (want_events) (void)hipEventRecord(g_gdp.ev_start, stream);
    int rc = misfit_gdp_hip_launch_scan(
        state_handle, weights_handle,
        din_base + oq, din_base + ok, din_base + ov, din_base + og, din_base + ob, din_base + oa,
        dout_ptr, n, ng, decay_min, rms_eps, stream, err_buf, err_cap);
    if (rc != 0) {
        (void)hipStreamSynchronize(stream);
        return rc;
    }
    if (want_events) (void)hipEventRecord(g_gdp.ev_stop, stream);

    const bool pin_out = !uma_out && g_ensure_pinned(&g_gdp.h_out, &g_gdp.h_out_dev, &g_gdp.h_out_cap, g_el, false);
    if (!uma_out) {
        st = hipMemcpyAsync(pin_out ? g_gdp.h_out : h_rec_out, g_gdp.d_out, g_el * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) return fail_sync("gdp D2H out failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("gdp stream sync failed", st, -7);
    if (uma_out || pin_out) {
        std::memcpy(h_rec_out, g_gdp.h_out, g_el * sizeof(float));
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_gdp.ev_start, g_gdp.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

void misfit_gdp_hip_reset_scratch() {
    std::lock_guard<std::mutex> lk(g_gdp.mu);
    g_set_dev();
    if (g_gdp.stream) (void)hipStreamSynchronize(g_gdp.stream);
    if (g_gdp.h_in) { (void)hipHostFree(g_gdp.h_in); g_gdp.h_in = nullptr; g_gdp.h_in_dev = nullptr; g_gdp.h_in_cap = 0; }
    if (g_gdp.d_in) { (void)hipFree(g_gdp.d_in); g_gdp.d_in = nullptr; g_gdp.d_in_cap = 0; }
    if (g_gdp.h_out) { (void)hipHostFree(g_gdp.h_out); g_gdp.h_out = nullptr; g_gdp.h_out_dev = nullptr; g_gdp.h_out_cap = 0; }
    if (g_gdp.d_out) { (void)hipFree(g_gdp.d_out); g_gdp.d_out = nullptr; g_gdp.d_out_cap = 0; }
    g_gdp.uma_checked = 0;
    g_gdp.use_uma = false;
    if (g_gdp.ev_start) { (void)hipEventDestroy(g_gdp.ev_start); g_gdp.ev_start = nullptr; }
    if (g_gdp.ev_stop) { (void)hipEventDestroy(g_gdp.ev_stop); g_gdp.ev_stop = nullptr; }
    if (g_gdp.stream) { (void)hipStreamDestroy(g_gdp.stream); g_gdp.stream = nullptr; }
}

} // extern "C"
