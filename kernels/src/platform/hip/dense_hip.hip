// SPDX-License-Identifier: MIT OR Apache-2.0
// Native ROCm HIP dense Q8_0 (type 8) and Q6_K (type 14) backend for AMD RDNA 3.5 (gfx1151, Wave32, 0 spills).
// - Lossless upload-time SoA repacking keeps exact ggml quant values in 16-byte-aligned buffers for slc dlc reads.
// - Decode GEMV (M = 1..8): 0 bytes LDS, 4 waves/WG (4 rows/WG), coalesced slc dlc loads; Wave 3B-1 adds
//   4-wave split-K narrow-N m=1 and batched multi-job m=1 kernels.
// - Prefill WMMA (M >= 9): 16x256 FP16 LDS staging (Stage 2D wmma<4> M=9..64, wmma<8> M>64).
// - Batched mm_group + device-resident fused FFN ReLU^2 (TORC_HIP_DENSE_FAST=1 default; 0 keeps Stage 2D path).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

extern "C" int misfit_fitq2_hip_get_dev_id();
extern "C" int misfit_gdp_hip_launch_scan(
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
    int err_cap);
extern "C" int misfit_gdp_hip_launch_scan_batch_slots(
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
    int err_cap);

namespace {

constexpr int kDenseBufWord3 = 0x31004000;
constexpr int kDenseCacheSlcDlc = 4;
constexpr size_t kDenseMaxPinnedBytes = 128u * 1024u * 1024u;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
using DAmgF16x16 = _Float16 __attribute__((ext_vector_type(16)));
using DAmgF32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ __amdgpu_buffer_rsrc_t d_make_buf_rsrc(const void* base, uint32_t nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(base), static_cast<short>(0), static_cast<int>(nbytes), kDenseBufWord3);
}
__device__ __forceinline__ uint32_t d_load_slc_b32(__amdgpu_buffer_rsrc_t r, uint32_t voff) {
    return static_cast<uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(
        r, static_cast<int>(voff), 0, kDenseCacheSlcDlc));
}
__device__ __forceinline__ uint32_t d_nt_load_u32(const uint32_t* p) {
    return __builtin_nontemporal_load(p);
}
__device__ __forceinline__ uint16_t d_nt_load_u16(const uint16_t* p) {
    return __builtin_nontemporal_load(p);
}
__device__ __forceinline__ uint8_t d_nt_load_u8(const uint8_t* p) {
    return __builtin_nontemporal_load(p);
}
__device__ __forceinline__ int8_t d_nt_load_i8(const int8_t* p) {
    return __builtin_nontemporal_load(p);
}
#else
__device__ __forceinline__ uint32_t d_nt_load_u32(const uint32_t* p) { return *p; }
__device__ __forceinline__ uint16_t d_nt_load_u16(const uint16_t* p) { return *p; }
__device__ __forceinline__ uint8_t d_nt_load_u8(const uint8_t* p) { return *p; }
__device__ __forceinline__ int8_t d_nt_load_i8(const int8_t* p) { return *p; }
#endif

__host__ __device__ __forceinline__ int d_choose_x_pitch(int cols_k) {
    return (cols_k >= 1024 && (cols_k & 1023) == 0) ? (cols_k + 16) : cols_k;
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__host__ static inline float host_fp16_to_f32_unused(uint16_t) { return 0.0f; }

__global__ void __launch_bounds__(256) dense_f32_to_f16_kernel(
    const float* __restrict__ x,
    uint16_t* __restrict__ x_f16,
    int m_cnt,
    int cols_k,
    int x_pitch) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (c >= cols_k || r >= m_cnt) return;
    x_f16[static_cast<size_t>(r) * static_cast<size_t>(x_pitch) + static_cast<size_t>(c)] =
        __half_as_ushort(__float2half_rn(x[static_cast<size_t>(r) * static_cast<size_t>(cols_k) + static_cast<size_t>(c)]));
}

__global__ void __launch_bounds__(256) dense_clamped_relu2_f32_kernel(
    float* __restrict__ mid,
    int total,
    float limit,
    float inv_limit) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total) return;
    const float v = mid[i];
    if (v <= 0.0f || limit <= 0.0f) {
        mid[i] = 0.0f;
    } else {
        const float t = limit * tanhf(v * inv_limit);
        mid[i] = t * t;
    }
}

__global__ void __launch_bounds__(256) dense_clamped_relu2_to_f16_kernel(
    const float* __restrict__ mid,
    uint16_t* __restrict__ x_f16,
    int m_cnt,
    int hidden_n,
    int x_pitch,
    float limit,
    float inv_limit) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (c >= hidden_n || r >= m_cnt) return;
    const float v = mid[static_cast<size_t>(r) * static_cast<size_t>(hidden_n) + static_cast<size_t>(c)];
    float out_v = 0.0f;
    if (v > 0.0f && limit > 0.0f) {
        const float t = limit * tanhf(v * inv_limit);
        out_v = t * t;
    }
    x_f16[static_cast<size_t>(r) * static_cast<size_t>(x_pitch) + static_cast<size_t>(c)] =
        __half_as_ushort(__float2half_rn(out_v));
}

// =================================================================================================
// Q8_0 (type 8): SoA scales[rows_n, nb] (fp16) + qs[rows_n, cols_k] (i8)
// =================================================================================================

template <int MAX_M, int WAVES_PER_WG>
__global__ void __launch_bounds__(WAVES_PER_WG * 32) q8_0_gemv_kernel(
    const int8_t* __restrict__ qs,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int m_cnt,
    int rows_n,
    int cols_k) {
    const int wave = (WAVES_PER_WG == 1) ? 0 : (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * WAVES_PER_WG + wave;
    if (row >= rows_n) return;

    const int nb = cols_k >> 5; // blocks of 32
    const int m_lim = (MAX_M == 1) ? 1 : m_cnt;
    const int8_t* row_qs = qs + static_cast<size_t>(row) * static_cast<size_t>(cols_k);
    const uint16_t* row_sc = scales + static_cast<size_t>(row) * static_cast<size_t>(nb);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const auto qs_rs = d_make_buf_rsrc(row_qs, static_cast<uint32_t>(cols_k));
#endif
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    // 32 lanes * 4 bytes/lane = 128 weights (4 Q8_0 blocks) per coalesced iteration!
    // Apply block scale once per 4-weight vector instead of 4x.
    const int full_groups = nb >> 2;
    const int blk_in_grp = lane >> 3;      // 0..3
    const int sub4 = (lane & 7) << 2;      // 0, 4, ..., 28
    for (int g = 0; g < full_groups; ++g) {
        const int b0 = g << 2;
        const uint32_t byte_off = static_cast<uint32_t>((b0 << 5) + (lane << 2));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        const uint32_t w4 = d_load_slc_b32(qs_rs, byte_off);
#else
        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(row_qs + byte_off);
#endif
        const float d = fp16_bits_to_f32(row_sc[b0 + blk_in_grp]);
        const float wf0 = static_cast<float>(static_cast<int8_t>(w4 & 0xFFu));
        const float wf1 = static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu));
        const float wf2 = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu));
        const float wf3 = static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu));
        const int c_off = ((b0 + blk_in_grp) << 5) + sub4;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_lim) {
                const float4 xv = *reinterpret_cast<const float4*>(x + static_cast<size_t>(m) * cols_k + c_off);
                const float dot_m = fmaf(wf0, xv.x, fmaf(wf1, xv.y, fmaf(wf2, xv.z, wf3 * xv.w)));
                acc[m] = fmaf(d, dot_m, acc[m]);
            }
        }
    }
    for (int b = full_groups << 2; b < nb; ++b) {
        const float d = fp16_bits_to_f32(row_sc[b]);
        const int c_off = (b << 5) + lane;
        const float wf = static_cast<float>(d_nt_load_i8(row_qs + c_off)) * d;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_lim) {
                acc[m] = fmaf(wf, x[static_cast<size_t>(m) * cols_k + c_off], acc[m]);
            }
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] += __shfl_xor(acc[m], mask, 32);
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_lim) y[static_cast<size_t>(m) * rows_n + row] = acc[m];
        }
    }
}

template <int RM>
__global__ void __launch_bounds__(128) q8_0_wmma_kernel(
    const int8_t* __restrict__ qs,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ x_f16,
    int x_pitch,
    float* __restrict__ y,
    int m_cnt,
    int rows_n,
    int cols_k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    alignas(16) __shared__ uint16_t s_w[16][256]; // 8 KiB
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int parity = lane >> 4;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int m0 = static_cast<int>(blockIdx.y) * (16 * RM);
    if (row0 >= rows_n || m0 >= m_cnt) return;

    const int nb = cols_k >> 5;
    const int k_groups = cols_k >> 8; // 256-elem tiles (8 Q8_0 blocks)
    constexpr int W_RM = (RM + 3) / 4;
    DAmgF32x8 acc[W_RM]{};

    for (int kg = 0; kg < k_groups; ++kg) {
        const int b_base = kg << 3;
        // 128 threads = 16 rows * 8 Q8_0 blocks; each thread unpacks 1 full 32-weight block into s_w!
        const int r_loc = tid >> 3;
        const int b_loc = tid & 7;
        const int g_row = row0 + r_loc;
        if (g_row < rows_n) {
            const float d = fp16_bits_to_f32(scales[static_cast<size_t>(g_row) * nb + b_base + b_loc]);
            const int8_t* bp = qs + static_cast<size_t>(g_row) * cols_k + ((b_base + b_loc) << 5);
            uint16_t* dst_s = &s_w[r_loc][b_loc << 5];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t q4 = d_nt_load_u32(reinterpret_cast<const uint32_t*>(bp + w * 4));
                dst_s[w * 4 + 0] = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * d));
                dst_s[w * 4 + 1] = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * d));
                dst_s[w * 4 + 2] = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * d));
                dst_s[w * 4 + 3] = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * d));
            }
        } else {
            uint16_t* dst_s = &s_w[r_loc][b_loc << 5];
            #pragma unroll
            for (int w = 0; w < 8; ++w) *reinterpret_cast<uint2*>(dst_s + w * 4) = make_uint2(0u, 0u);
        }
        __syncthreads();

        // 4 waves split the 16 k-subtiles (each wave handles 4 k-subtiles), OR each wave owns 16 token rows!
        // With 4 waves handling RM*16 token rows? Simpler & zero extra reduction: each wave handles distinct rm_wave!
        // Here RM == 4 => each wave handles 16 token rows (64 tokens/WG); RM == 8 => 2 * 16 token rows (128 tokens/WG).
        #pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            const uint32_t* b_src = reinterpret_cast<const uint32_t*>(&s_w[lane16][kt << 4]);
            const uint32_t b_raw[8] = {b_src[0], b_src[1], b_src[2], b_src[3], b_src[4], b_src[5], b_src[6], b_src[7]};
            const DAmgF16x16 bf = __builtin_bit_cast(DAmgF16x16, b_raw);
            #pragma unroll
            for (int r = 0; r < W_RM; ++r) {
                const int rm = wave * W_RM + r;
                if (rm >= RM) break;
                const int m_row = m0 + 16 * rm + lane16;
                DAmgF16x16 af{};
                if (m_row < m_cnt) {
                    const uint32_t* a_src = reinterpret_cast<const uint32_t*>(
                        x_f16 + static_cast<size_t>(m_row) * x_pitch + (kg << 8) + (kt << 4));
                    const uint32_t a_raw[8] = {a_src[0], a_src[1], a_src[2], a_src[3], a_src[4], a_src[5], a_src[6], a_src[7]};
                    af = __builtin_bit_cast(DAmgF16x16, a_raw);
                }
                acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[r]);
            }
        }
        __syncthreads();
    }

    const int col = row0 + lane16;
    if (col >= rows_n) return;
    #pragma unroll
    for (int r = 0; r < W_RM; ++r) {
        const int rm = wave * W_RM + r;
        if (rm >= RM) break;
        #pragma unroll
        for (int z = 0; z < 8; ++z) {
            const int mr = m0 + 16 * rm + 2 * z + parity;
            if (mr < m_cnt) y[static_cast<size_t>(mr) * rows_n + col] = acc[r][z];
        }
    }
#else
    (void)qs; (void)scales; (void)x_f16; (void)x_pitch; (void)y; (void)m_cnt; (void)rows_n; (void)cols_k;
#endif
}

// =================================================================================================
// Q6_K (type 14): lossless coalesced SoA ql32[rows_n, nb*32] (u32), qh16[rows_n, nb*32] (u16),
//                 sc[rows_n, nb*16] (i8), d[rows_n, nb] (fp16) — exact 210 B/block.
// =================================================================================================

template <int MAX_M, int WAVES_PER_WG>
__global__ void __launch_bounds__(WAVES_PER_WG * 32) q6_k_gemv_kernel(
    const uint32_t* __restrict__ ql32,
    const uint16_t* __restrict__ qh16,
    const int8_t* __restrict__ sc,
    const uint16_t* __restrict__ d_fp16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int m_cnt,
    int rows_n,
    int cols_k) {
    const int wave = (WAVES_PER_WG == 1) ? 0 : (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * WAVES_PER_WG + wave;
    if (row >= rows_n) return;

    const int nb = cols_k >> 8; // blocks of 256
    const int m_lim = (MAX_M == 1) ? 1 : m_cnt;
    const int is = lane >> 4;
    const uint32_t* r_ql32 = ql32 + static_cast<size_t>(row) * static_cast<size_t>(nb) * 32u;
    const uint16_t* r_qh16 = qh16 + static_cast<size_t>(row) * static_cast<size_t>(nb) * 32u;
    const int8_t* r_sc = sc + static_cast<size_t>(row) * static_cast<size_t>(nb) * 16u;
    const uint16_t* r_d = d_fp16 + static_cast<size_t>(row) * static_cast<size_t>(nb);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const auto ql_rs = d_make_buf_rsrc(r_ql32, static_cast<uint32_t>(nb * 128));
#endif

    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const float d = fp16_bits_to_f32(r_d[b]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        const uint32_t ql4 = d_load_slc_b32(ql_rs, static_cast<uint32_t>(b * 128 + lane * 4));
#else
        const uint32_t ql4 = r_ql32[b * 32 + lane];
#endif
        const uint16_t qh2 = d_nt_load_u16(r_qh16 + b * 32 + lane);
        const int8_t* scb = r_sc + b * 16;
        float bsum[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) bsum[m] = 0.0f;

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t ql0 = (ql4 >> (16 * n)) & 0xFFu;
            const uint32_t ql1 = (ql4 >> (16 * n + 8)) & 0xFFu;
            const uint32_t qhv = (uint32_t(qh2) >> (8 * n)) & 0xFFu;
            const float q1 = static_cast<float>(static_cast<int>((ql0 & 15u) | ((qhv & 3u) << 4)) - 32);
            const float q2 = static_cast<float>(static_cast<int>((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32);
            const float q3 = static_cast<float>(static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32);
            const float q4 = static_cast<float>(static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32);
            const int sb = 8 * n + is;
            const float w1 = q1 * static_cast<float>(scb[sb + 0]);
            const float w2 = q2 * static_cast<float>(scb[sb + 2]);
            const float w3 = q3 * static_cast<float>(scb[sb + 4]);
            const float w4 = q4 * static_cast<float>(scb[sb + 6]);
            const int xbase = b * 256 + 128 * n + lane;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_lim) {
                    const float* xm = x + static_cast<size_t>(m) * cols_k + xbase;
                    bsum[m] = fmaf(w1, xm[0], fmaf(w2, xm[32], fmaf(w3, xm[64], fmaf(w4, xm[96], bsum[m]))));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_lim) acc[m] = fmaf(d, bsum[m], acc[m]);
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] += __shfl_xor(acc[m], mask, 32);
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_lim) y[static_cast<size_t>(m) * rows_n + row] = acc[m];
        }
    }
}

// =================================================================================================
// Wave 3B-4 Opt A1: Bank-conflict-free 128M x 64N x K128 / 64M x 64N x K128 WMMA prefill tiling.
// Uses s_w[64][136] (17 KiB LDS, stride 272 B = 68 banks => 4 mod 32, eliminating the 16-way bank
// conflict of s_w[16][256]) and acc[2][2] (32 VGPRs) to keep occupancy high with zero spills.
// =================================================================================================

struct alignas(16) Q6KBlock224 {
    uint32_t ql32[32];  // 128 B (offset 0)
    uint16_t qh16[32];  //  64 B (offset 128)
    int8_t sc[16];      //  16 B (offset 192)
    uint16_t d;         //   2 B (offset 208)
    uint8_t pad[14];    //  14 B (offset 210)
};
static_assert(sizeof(Q6KBlock224) == 224, "Q6KBlock224 must be 224 bytes");

template <int WAVES>
__global__ void __launch_bounds__(WAVES * 32) q8_0_wmma_tile64_kernel(
    const int8_t* __restrict__ qs,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ x_f16,
    int x_pitch,
    float* __restrict__ y,
    int m_cnt,
    int rows_n,
    int cols_k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    static_assert(WAVES == 4 || WAVES == 8, "WAVES must be 4 or 8");
    alignas(16) __shared__ uint16_t s_w[64][136]; // 17,408 B
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int parity = lane >> 4;
    const int w_m = wave >> 1; // 0..3 (8w) or 0..1 (4w)
    const int w_n = wave & 1;  // 0..1 (each owns 32 N cols)
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * (WAVES * 16);
    if (row0 >= rows_n || m0 >= m_cnt) return;

    const int nb = cols_k >> 5;
    const int k_groups = cols_k >> 7; // 128-elem tiles (4 Q8_0 blocks)
    const int b_loc = tid & 3;
    constexpr int R_ITERS = (WAVES == 8) ? 1 : 2;
    DAmgF32x8 acc[2][2]{};

    for (int kg = 0; kg < k_groups; ++kg) {
        const int b_base = kg << 2;
        #pragma unroll
        for (int r_it = 0; r_it < R_ITERS; ++r_it) {
            const int r_loc = (tid >> 2) + r_it * 32;
            const int g_row = row0 + r_loc;
            uint16_t* dst_s = &s_w[r_loc][b_loc << 5];
            if (g_row < rows_n) {
                const float d = fp16_bits_to_f32(scales[static_cast<size_t>(g_row) * nb + b_base + b_loc]);
                const int8_t* bp = qs + static_cast<size_t>(g_row) * cols_k + ((b_base + b_loc) << 5);
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const uint32_t q4 = d_nt_load_u32(reinterpret_cast<const uint32_t*>(bp + w * 4));
                    dst_s[w * 4 + 0] = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)) * d));
                    dst_s[w * 4 + 1] = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu)) * d));
                    dst_s[w * 4 + 2] = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)) * d));
                    dst_s[w * 4 + 3] = __half_as_ushort(__float2half_rn(static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu)) * d));
                }
            } else {
                #pragma unroll
                for (int w = 0; w < 8; ++w) *reinterpret_cast<uint2*>(dst_s + w * 4) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const uint32_t* b0_src = reinterpret_cast<const uint32_t*>(&s_w[w_n * 32 + lane16][kt << 4]);
            const uint32_t b0_raw[8] = {b0_src[0], b0_src[1], b0_src[2], b0_src[3], b0_src[4], b0_src[5], b0_src[6], b0_src[7]};
            const DAmgF16x16 bf0 = __builtin_bit_cast(DAmgF16x16, b0_raw);
            const uint32_t* b1_src = reinterpret_cast<const uint32_t*>(&s_w[w_n * 32 + 16 + lane16][kt << 4]);
            const uint32_t b1_raw[8] = {b1_src[0], b1_src[1], b1_src[2], b1_src[3], b1_src[4], b1_src[5], b1_src[6], b1_src[7]};
            const DAmgF16x16 bf1 = __builtin_bit_cast(DAmgF16x16, b1_raw);
            #pragma unroll
            for (int rm = 0; rm < 2; ++rm) {
                const int m_row = m0 + (w_m * 2 + rm) * 16 + lane16;
                DAmgF16x16 af{};
                if (m_row < m_cnt) {
                    const uint32_t* a_src = reinterpret_cast<const uint32_t*>(
                        x_f16 + static_cast<size_t>(m_row) * x_pitch + (kg << 7) + (kt << 4));
                    const uint32_t a_raw[8] = {a_src[0], a_src[1], a_src[2], a_src[3], a_src[4], a_src[5], a_src[6], a_src[7]};
                    af = __builtin_bit_cast(DAmgF16x16, a_raw);
                }
                acc[rm][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rm][0]);
                acc[rm][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rm][1]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int cn = 0; cn < 2; ++cn) {
        const int col = row0 + w_n * 32 + cn * 16 + lane16;
        if (col >= rows_n) continue;
        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                const int mr = m0 + (w_m * 2 + rm) * 16 + 2 * z + parity;
                if (mr < m_cnt) y[static_cast<size_t>(mr) * rows_n + col] = acc[rm][cn][z];
            }
        }
    }
#else
    (void)qs; (void)scales; (void)x_f16; (void)x_pitch; (void)y; (void)m_cnt; (void)rows_n; (void)cols_k;
#endif
}

template <int WAVES, bool CONTIG>
__global__ void __launch_bounds__(WAVES * 32) q6_k_wmma_tile64_kernel(
    const Q6KBlock224* __restrict__ q6_blk,
    const uint32_t* __restrict__ ql32,
    const uint16_t* __restrict__ qh16,
    const int8_t* __restrict__ sc,
    const uint16_t* __restrict__ d_fp16,
    const uint16_t* __restrict__ x_f16,
    int x_pitch,
    float* __restrict__ y,
    int m_cnt,
    int rows_n,
    int cols_k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    static_assert(WAVES == 4 || WAVES == 8, "WAVES must be 4 or 8");
    alignas(16) __shared__ uint16_t s_w[64][136]; // 17,408 B
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int parity = lane >> 4;
    const int is = lane >> 4;
    const int sc_sh = is * 8;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int row0 = static_cast<int>(blockIdx.x) * 64;
    const int m0 = static_cast<int>(blockIdx.y) * (WAVES * 16);
    if (row0 >= rows_n || m0 >= m_cnt) return;

    const int nb = cols_k >> 8;
    constexpr int ROWS_PER_WAVE = 64 / WAVES;
    DAmgF32x8 acc[2][2]{};

    for (int b = 0; b < nb; ++b) {
        uint32_t q_hi_pack[ROWS_PER_WAVE];
        #pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            #pragma unroll
            for (int r_it = 0; r_it < ROWS_PER_WAVE; ++r_it) {
                const int r_loc = wave * ROWS_PER_WAVE + r_it;
                const int g_row = row0 + r_loc;
                uint16_t* dst = &s_w[r_loc][lane];
                if (g_row < rows_n) {
                    const size_t blk_idx = static_cast<size_t>(g_row) * nb + b;
                    float d;
                    uint32_t ql0, ql1, qhv;
                    uint2 sc_pair;
                    if constexpr (CONTIG) {
                        const Q6KBlock224* blk = q6_blk + blk_idx;
                        d = fp16_bits_to_f32(blk->d);
                        sc_pair = *reinterpret_cast<const uint2*>(blk->sc + hn * 8);
                        if (hn == 0) {
                            const uint32_t ql4 = d_nt_load_u32(blk->ql32 + lane);
                            const uint16_t qh2 = d_nt_load_u16(blk->qh16 + lane);
                            q_hi_pack[r_it] = (ql4 >> 16) | ((uint32_t(qh2) & 0xFF00u) << 8);
                            ql0 = ql4 & 0xFFu;
                            ql1 = (ql4 >> 8) & 0xFFu;
                            qhv = uint32_t(qh2) & 0xFFu;
                        } else {
                            const uint32_t p = q_hi_pack[r_it];
                            ql0 = p & 0xFFu;
                            ql1 = (p >> 8) & 0xFFu;
                            qhv = (p >> 16) & 0xFFu;
                        }
                    } else {
                        d = fp16_bits_to_f32(d_fp16[blk_idx]);
                        sc_pair = *reinterpret_cast<const uint2*>(sc + blk_idx * 16u + hn * 8);
                        if (hn == 0) {
                            const uint32_t ql4 = d_nt_load_u32(ql32 + blk_idx * 32u + lane);
                            const uint16_t qh2 = d_nt_load_u16(qh16 + blk_idx * 32u + lane);
                            q_hi_pack[r_it] = (ql4 >> 16) | ((uint32_t(qh2) & 0xFF00u) << 8);
                            ql0 = ql4 & 0xFFu;
                            ql1 = (ql4 >> 8) & 0xFFu;
                            qhv = uint32_t(qh2) & 0xFFu;
                        } else {
                            const uint32_t p = q_hi_pack[r_it];
                            ql0 = p & 0xFFu;
                            ql1 = (p >> 8) & 0xFFu;
                            qhv = (p >> 16) & 0xFFu;
                        }
                    }
                    const float s0 = static_cast<float>(static_cast<int8_t>((sc_pair.x >> sc_sh) & 0xFFu));
                    const float s2 = static_cast<float>(static_cast<int8_t>((sc_pair.x >> (sc_sh + 16)) & 0xFFu));
                    const float s4 = static_cast<float>(static_cast<int8_t>((sc_pair.y >> sc_sh) & 0xFFu));
                    const float s6 = static_cast<float>(static_cast<int8_t>((sc_pair.y >> (sc_sh + 16)) & 0xFFu));
                    const float q1 = static_cast<float>(static_cast<int>((ql0 & 15u) | ((qhv & 3u) << 4)) - 32);
                    const float q2 = static_cast<float>(static_cast<int>((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32);
                    const float q3 = static_cast<float>(static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32);
                    const float q4 = static_cast<float>(static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32);
                    dst[0]  = __half_as_ushort(__float2half_rn(d * s0 * q1));
                    dst[32] = __half_as_ushort(__float2half_rn(d * s2 * q2));
                    dst[64] = __half_as_ushort(__float2half_rn(d * s4 * q3));
                    dst[96] = __half_as_ushort(__float2half_rn(d * s6 * q4));
                } else {
                    dst[0] = dst[32] = dst[64] = dst[96] = 0u;
                }
            }
            __syncthreads();

            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint32_t* b0_src = reinterpret_cast<const uint32_t*>(&s_w[w_n * 32 + lane16][kt << 4]);
                const uint32_t b0_raw[8] = {b0_src[0], b0_src[1], b0_src[2], b0_src[3], b0_src[4], b0_src[5], b0_src[6], b0_src[7]};
                const DAmgF16x16 bf0 = __builtin_bit_cast(DAmgF16x16, b0_raw);
                const uint32_t* b1_src = reinterpret_cast<const uint32_t*>(&s_w[w_n * 32 + 16 + lane16][kt << 4]);
                const uint32_t b1_raw[8] = {b1_src[0], b1_src[1], b1_src[2], b1_src[3], b1_src[4], b1_src[5], b1_src[6], b1_src[7]};
                const DAmgF16x16 bf1 = __builtin_bit_cast(DAmgF16x16, b1_raw);
                #pragma unroll
                for (int rm = 0; rm < 2; ++rm) {
                    const int m_row = m0 + (w_m * 2 + rm) * 16 + lane16;
                    DAmgF16x16 af{};
                    if (m_row < m_cnt) {
                        const uint32_t* a_src = reinterpret_cast<const uint32_t*>(
                            x_f16 + static_cast<size_t>(m_row) * x_pitch + (b << 8) + (hn << 7) + (kt << 4));
                        const uint32_t a_raw[8] = {a_src[0], a_src[1], a_src[2], a_src[3], a_src[4], a_src[5], a_src[6], a_src[7]};
                        af = __builtin_bit_cast(DAmgF16x16, a_raw);
                    }
                    acc[rm][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc[rm][0]);
                    acc[rm][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc[rm][1]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int cn = 0; cn < 2; ++cn) {
        const int col = row0 + w_n * 32 + cn * 16 + lane16;
        if (col >= rows_n) continue;
        #pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                const int mr = m0 + (w_m * 2 + rm) * 16 + 2 * z + parity;
                if (mr < m_cnt) y[static_cast<size_t>(mr) * rows_n + col] = acc[rm][cn][z];
            }
        }
    }
#else
    (void)q6_blk; (void)ql32; (void)qh16; (void)sc; (void)d_fp16;
    (void)x_f16; (void)x_pitch; (void)y; (void)m_cnt; (void)rows_n; (void)cols_k;
#endif
}

template <int RM, bool CONTIG = false>
__global__ void __launch_bounds__(128) q6_k_wmma_kernel(
    const Q6KBlock224* __restrict__ q6_blk,
    const uint32_t* __restrict__ ql32,
    const uint16_t* __restrict__ qh16,
    const int8_t* __restrict__ sc,
    const uint16_t* __restrict__ d_fp16,
    const uint16_t* __restrict__ x_f16,
    int x_pitch,
    float* __restrict__ y,
    int m_cnt,
    int rows_n,
    int cols_k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    alignas(16) __shared__ uint16_t s_w[16][256]; // 8 KiB
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int parity = lane >> 4;
    const int is = lane >> 4;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int m0 = static_cast<int>(blockIdx.y) * (16 * RM);
    if (row0 >= rows_n || m0 >= m_cnt) return;

    const int nb = cols_k >> 8;
    constexpr int W_RM = (RM + 3) / 4;
    DAmgF32x8 acc[W_RM]{};

    for (int b = 0; b < nb; ++b) {
        // Each of the 4 waves decodes 4 of the 16 rows cooperatively using coalesced 32-lane Q6_K u32/u16 reads.
        #pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int r_loc = wave * 4 + r_it;
            const int g_row = row0 + r_loc;
            if (g_row < rows_n) {
                const size_t blk_idx = static_cast<size_t>(g_row) * nb + b;
                float d;
                uint32_t ql4;
                uint16_t qh2;
                const int8_t* scb;
                if constexpr (CONTIG) {
                    const Q6KBlock224* blk = q6_blk + blk_idx;
                    d = fp16_bits_to_f32(blk->d);
                    ql4 = d_nt_load_u32(blk->ql32 + lane);
                    qh2 = d_nt_load_u16(blk->qh16 + lane);
                    scb = blk->sc;
                } else {
                    d = fp16_bits_to_f32(d_fp16[blk_idx]);
                    ql4 = d_nt_load_u32(ql32 + blk_idx * 32u + lane);
                    qh2 = d_nt_load_u16(qh16 + blk_idx * 32u + lane);
                    scb = sc + blk_idx * 16u;
                }
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const uint32_t ql0 = (ql4 >> (16 * n)) & 0xFFu;
                    const uint32_t ql1 = (ql4 >> (16 * n + 8)) & 0xFFu;
                    const uint32_t qhv = (uint32_t(qh2) >> (8 * n)) & 0xFFu;
                    const int sb = 8 * n + is;
                    const float q1 = static_cast<float>(static_cast<int>((ql0 & 15u) | ((qhv & 3u) << 4)) - 32);
                    const float q2 = static_cast<float>(static_cast<int>((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32);
                    const float q3 = static_cast<float>(static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32);
                    const float q4 = static_cast<float>(static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32);
                    uint16_t* dst = &s_w[r_loc][128 * n + lane];
                    dst[0]  = __half_as_ushort(__float2half_rn(d * static_cast<float>(scb[sb + 0]) * q1));
                    dst[32] = __half_as_ushort(__float2half_rn(d * static_cast<float>(scb[sb + 2]) * q2));
                    dst[64] = __half_as_ushort(__float2half_rn(d * static_cast<float>(scb[sb + 4]) * q3));
                    dst[96] = __half_as_ushort(__float2half_rn(d * static_cast<float>(scb[sb + 6]) * q4));
                }
            } else {
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    uint16_t* dst = &s_w[r_loc][128 * n + lane];
                    dst[0] = dst[32] = dst[64] = dst[96] = 0u;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            const uint32_t* b_src = reinterpret_cast<const uint32_t*>(&s_w[lane16][kt << 4]);
            const uint32_t b_raw[8] = {b_src[0], b_src[1], b_src[2], b_src[3], b_src[4], b_src[5], b_src[6], b_src[7]};
            const DAmgF16x16 bf = __builtin_bit_cast(DAmgF16x16, b_raw);
            #pragma unroll
            for (int r = 0; r < W_RM; ++r) {
                const int rm = wave * W_RM + r;
                if (rm >= RM) break;
                const int m_row = m0 + 16 * rm + lane16;
                DAmgF16x16 af{};
                if (m_row < m_cnt) {
                    const uint32_t* a_src = reinterpret_cast<const uint32_t*>(
                        x_f16 + static_cast<size_t>(m_row) * x_pitch + (b << 8) + (kt << 4));
                    const uint32_t a_raw[8] = {a_src[0], a_src[1], a_src[2], a_src[3], a_src[4], a_src[5], a_src[6], a_src[7]};
                    af = __builtin_bit_cast(DAmgF16x16, a_raw);
                }
                acc[r] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[r]);
            }
        }
        __syncthreads();
    }

    const int col = row0 + lane16;
    if (col >= rows_n) return;
    #pragma unroll
    for (int r = 0; r < W_RM; ++r) {
        const int rm = wave * W_RM + r;
        if (rm >= RM) break;
        #pragma unroll
        for (int z = 0; z < 8; ++z) {
            const int mr = m0 + 16 * rm + 2 * z + parity;
            if (mr < m_cnt) y[static_cast<size_t>(mr) * rows_n + col] = acc[r][z];
        }
    }
#else
    (void)q6_blk; (void)ql32; (void)qh16; (void)sc; (void)d_fp16;
    (void)x_f16; (void)x_pitch; (void)y; (void)m_cnt; (void)rows_n; (void)cols_k;
#endif
}

struct DenseQ6BatchM1Contig {
    const Q6KBlock224* blks[6];
    int32_t row_off[7];
    int32_t y_off[6];
    int32_t n_jobs;
    int32_t cols_k;
};

__device__ __forceinline__ float q6_k_row_dot_m1_contig_strided(
    const Q6KBlock224* __restrict__ row_blks,
    const float* __restrict__ x,
    int cols_k,
    int lane,
    int b_start,
    int b_stride) {
    const int nb = cols_k >> 8;
    if (b_start >= nb) return 0.0f;
    const int is = lane >> 4;
    const int sc_sh = is * 8;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const auto blk_rs = d_make_buf_rsrc(row_blks, static_cast<uint32_t>(nb) * 224u);
    uint32_t cur_ql = d_load_slc_b32(blk_rs, static_cast<uint32_t>(b_start * 224 + lane * 4));
#else
    uint32_t cur_ql = row_blks[b_start].ql32[lane];
#endif
    uint16_t cur_qh = d_nt_load_u16(row_blks[b_start].qh16 + lane);
    uint4 cur_sc = *reinterpret_cast<const uint4*>(row_blks[b_start].sc);
    float cur_d = fp16_bits_to_f32(row_blks[b_start].d);
    float acc = 0.0f;

    for (int b = b_start; b < nb; b += b_stride) {
        const int b_next = b + b_stride;
        uint32_t nxt_ql = 0;
        uint16_t nxt_qh = 0;
        uint4 nxt_sc{};
        float nxt_d = 0.0f;
        if (b_next < nb) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
            nxt_ql = d_load_slc_b32(blk_rs, static_cast<uint32_t>(b_next * 224 + lane * 4));
#else
            nxt_ql = row_blks[b_next].ql32[lane];
#endif
            nxt_qh = d_nt_load_u16(row_blks[b_next].qh16 + lane);
            nxt_sc = *reinterpret_cast<const uint4*>(row_blks[b_next].sc);
            nxt_d = fp16_bits_to_f32(row_blks[b_next].d);
        }
        float bsum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t ql0 = (cur_ql >> (16 * n)) & 0xFFu;
            const uint32_t ql1 = (cur_ql >> (16 * n + 8)) & 0xFFu;
            const uint32_t qhv = (uint32_t(cur_qh) >> (8 * n)) & 0xFFu;
            const uint32_t sx0 = (n == 0) ? cur_sc.x : cur_sc.z;
            const uint32_t sx1 = (n == 0) ? cur_sc.y : cur_sc.w;
            const float s0 = static_cast<float>(static_cast<int8_t>((sx0 >> sc_sh) & 0xFFu));
            const float s2 = static_cast<float>(static_cast<int8_t>((sx0 >> (sc_sh + 16)) & 0xFFu));
            const float s4 = static_cast<float>(static_cast<int8_t>((sx1 >> sc_sh) & 0xFFu));
            const float s6 = static_cast<float>(static_cast<int8_t>((sx1 >> (sc_sh + 16)) & 0xFFu));
            const float q1 = static_cast<float>(static_cast<int>((ql0 & 15u) | ((qhv & 3u) << 4)) - 32);
            const float q2 = static_cast<float>(static_cast<int>((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32);
            const float q3 = static_cast<float>(static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32);
            const float q4 = static_cast<float>(static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32);
            const float* xm = x + (b * 256 + 128 * n + lane);
            bsum = fmaf(q1 * s0, xm[0], fmaf(q2 * s2, xm[32], fmaf(q3 * s4, xm[64], fmaf(q4 * s6, xm[96], bsum))));
        }
        acc = fmaf(cur_d, bsum, acc);
        cur_ql = nxt_ql;
        cur_qh = nxt_qh;
        cur_sc = nxt_sc;
        cur_d = nxt_d;
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) acc += __shfl_xor(acc, mask, 32);
    return acc;
}

template <int MAX_M, int WAVES_PER_WG>
__global__ void __launch_bounds__(WAVES_PER_WG * 32) q6_k_gemv_contig_kernel(
    const Q6KBlock224* __restrict__ q6_blk,
    const float* __restrict__ x,
    float* __restrict__ y,
    int m_cnt,
    int rows_n,
    int cols_k) {
    const int wave = (WAVES_PER_WG == 1) ? 0 : (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * WAVES_PER_WG + wave;
    if (row >= rows_n) return;
    const int nb = cols_k >> 8;
    const int m_lim = (MAX_M == 1) ? 1 : m_cnt;
    const int is = lane >> 4;
    const int sc_sh = is * 8;
    const Q6KBlock224* row_blks = q6_blk + static_cast<size_t>(row) * static_cast<size_t>(nb);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const auto blk_rs = d_make_buf_rsrc(row_blks, static_cast<uint32_t>(nb) * 224u);
#endif
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int b = 0; b < nb; ++b) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        const uint32_t ql4 = d_load_slc_b32(blk_rs, static_cast<uint32_t>(b * 224 + lane * 4));
#else
        const uint32_t ql4 = row_blks[b].ql32[lane];
#endif
        const uint16_t qh2 = d_nt_load_u16(row_blks[b].qh16 + lane);
        const uint4 sc4 = *reinterpret_cast<const uint4*>(row_blks[b].sc);
        const float d = fp16_bits_to_f32(row_blks[b].d);
        float bsum[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) bsum[m] = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t ql0 = (ql4 >> (16 * n)) & 0xFFu;
            const uint32_t ql1 = (ql4 >> (16 * n + 8)) & 0xFFu;
            const uint32_t qhv = (uint32_t(qh2) >> (8 * n)) & 0xFFu;
            const uint32_t sx0 = (n == 0) ? sc4.x : sc4.z;
            const uint32_t sx1 = (n == 0) ? sc4.y : sc4.w;
            const float w1 = static_cast<float>(static_cast<int>((ql0 & 15u) | ((qhv & 3u) << 4)) - 32)
                           * static_cast<float>(static_cast<int8_t>((sx0 >> sc_sh) & 0xFFu));
            const float w2 = static_cast<float>(static_cast<int>((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32)
                           * static_cast<float>(static_cast<int8_t>((sx0 >> (sc_sh + 16)) & 0xFFu));
            const float w3 = static_cast<float>(static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32)
                           * static_cast<float>(static_cast<int8_t>((sx1 >> sc_sh) & 0xFFu));
            const float w4 = static_cast<float>(static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32)
                           * static_cast<float>(static_cast<int8_t>((sx1 >> (sc_sh + 16)) & 0xFFu));
            const int xbase = b * 256 + 128 * n + lane;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_lim) {
                    const float* xm = x + static_cast<size_t>(m) * cols_k + xbase;
                    bsum[m] = fmaf(w1, xm[0], fmaf(w2, xm[32], fmaf(w3, xm[64], fmaf(w4, xm[96], bsum[m]))));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_lim) acc[m] = fmaf(d, bsum[m], acc[m]);
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] += __shfl_xor(acc[m], mask, 32);
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_lim) y[static_cast<size_t>(m) * rows_n + row] = acc[m];
        }
    }
}

__global__ void __launch_bounds__(128) q6_k_gemv_m1_contig_kg4_kernel(
    const Q6KBlock224* __restrict__ q6_blk,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows_n,
    int cols_k) {
    __shared__ float ws[4];
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows_n) return;
    const int nb = cols_k >> 8;
    const float part = q6_k_row_dot_m1_contig_strided(
        q6_blk + static_cast<size_t>(row) * nb, x, cols_k, lane, wave, 4);
    if (lane == 0) ws[wave] = part;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = (ws[0] + ws[1]) + (ws[2] + ws[3]);
}

__global__ void __launch_bounds__(128) q6_k_gemv_batch_m1_contig_kernel(
    DenseQ6BatchM1Contig b,
    const float* __restrict__ x,
    float* __restrict__ y_base) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (g_row >= b.row_off[b.n_jobs]) return;
    int j = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        if (k + 1 < b.n_jobs && g_row >= b.row_off[k + 1]) j = k + 1;
    }
    const int row = g_row - b.row_off[j];
    const int nb = b.cols_k >> 8;
    const float acc = q6_k_row_dot_m1_contig_strided(
        b.blks[j] + static_cast<size_t>(row) * nb, x, b.cols_k, lane, 0, 1);
    if (lane == 0) y_base[b.y_off[j] + row] = acc;
}

__global__ void __launch_bounds__(128) q6_k_gemv_batch_m1_contig_kg4_kernel(
    DenseQ6BatchM1Contig b,
    const float* __restrict__ x,
    float* __restrict__ y_base) {
    __shared__ float ws[4];
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x);
    if (g_row >= b.row_off[b.n_jobs]) return;
    int j = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        if (k + 1 < b.n_jobs && g_row >= b.row_off[k + 1]) j = k + 1;
    }
    const int row = g_row - b.row_off[j];
    const int nb = b.cols_k >> 8;
    const float part = q6_k_row_dot_m1_contig_strided(
        b.blks[j] + static_cast<size_t>(row) * nb, x, b.cols_k, lane, wave, 4);
    if (lane == 0) ws[wave] = part;
    __syncthreads();
    if (threadIdx.x == 0) y_base[b.y_off[j] + row] = (ws[0] + ws[1]) + (ws[2] + ws[3]);
}

// Multi-row (M=2..8) batched multi-job contiguous Q6_K GEMV: shares weight loads across M rows AND fuses up to 6 projections into 1 launch.
template <int MAX_M>
__global__ void __launch_bounds__(128) q6_k_gemv_batch_m_contig_kernel(
    DenseQ6BatchM1Contig b,
    const float* __restrict__ x,
    float* __restrict__ y_base,
    int m_cnt) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (g_row >= b.row_off[b.n_jobs]) return;
    int j = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        if (k + 1 < b.n_jobs && g_row >= b.row_off[k + 1]) j = k + 1;
    }
    const int row = g_row - b.row_off[j];
    const int rows_n = b.row_off[j + 1] - b.row_off[j];
    const int cols_k = b.cols_k;
    const int nb = cols_k >> 8;
    const int is = lane >> 4;
    const int sc_sh = is * 8;
    const Q6KBlock224* row_blks = b.blks[j] + static_cast<size_t>(row) * static_cast<size_t>(nb);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const auto blk_rs = d_make_buf_rsrc(row_blks, static_cast<uint32_t>(nb) * 224u);
#endif
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int bi = 0; bi < nb; ++bi) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        const uint32_t ql4 = d_load_slc_b32(blk_rs, static_cast<uint32_t>(bi * 224 + lane * 4));
#else
        const uint32_t ql4 = row_blks[bi].ql32[lane];
#endif
        const uint16_t qh2 = d_nt_load_u16(row_blks[bi].qh16 + lane);
        const uint4 sc4 = *reinterpret_cast<const uint4*>(row_blks[bi].sc);
        const float d = fp16_bits_to_f32(row_blks[bi].d);
        float bsum[MAX_M];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) bsum[m] = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t ql0 = (ql4 >> (16 * n)) & 0xFFu;
            const uint32_t ql1 = (ql4 >> (16 * n + 8)) & 0xFFu;
            const uint32_t qhv = (uint32_t(qh2) >> (8 * n)) & 0xFFu;
            const uint32_t sx0 = (n == 0) ? sc4.x : sc4.z;
            const uint32_t sx1 = (n == 0) ? sc4.y : sc4.w;
            const float w1 = static_cast<float>(static_cast<int>((ql0 & 15u) | ((qhv & 3u) << 4)) - 32)
                           * static_cast<float>(static_cast<int8_t>((sx0 >> sc_sh) & 0xFFu));
            const float w2 = static_cast<float>(static_cast<int>((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32)
                           * static_cast<float>(static_cast<int8_t>((sx0 >> (sc_sh + 16)) & 0xFFu));
            const float w3 = static_cast<float>(static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32)
                           * static_cast<float>(static_cast<int8_t>((sx1 >> sc_sh) & 0xFFu));
            const float w4 = static_cast<float>(static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32)
                           * static_cast<float>(static_cast<int8_t>((sx1 >> (sc_sh + 16)) & 0xFFu));
            const int xbase = bi * 256 + 128 * n + lane;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_cnt) {
                    const float* xm = x + static_cast<size_t>(m) * cols_k + xbase;
                    bsum[m] = fmaf(w1, xm[0], fmaf(w2, xm[32], fmaf(w3, xm[64], fmaf(w4, xm[96], bsum[m]))));
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) acc[m] = fmaf(d, bsum[m], acc[m]);
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] += __shfl_xor(acc[m], mask, 32);
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) y_base[static_cast<size_t>(b.y_off[j]) + static_cast<size_t>(m) * rows_n + row] = acc[m];
        }
    }
}

// Multi-row (M=2..8) batched multi-job Q8_0 GEMV.
template <int MAX_M>
__global__ void __launch_bounds__(128) q8_0_gemv_batch_m_kernel(
    DenseQ8BatchM1 b,
    const float* __restrict__ x,
    float* __restrict__ y_base,
    int m_cnt) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (g_row >= b.row_off[b.n_jobs]) return;
    int j = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        if (k + 1 < b.n_jobs && g_row >= b.row_off[k + 1]) j = k + 1;
    }
    const int row = g_row - b.row_off[j];
    const int rows_n = b.row_off[j + 1] - b.row_off[j];
    const int cols_k = b.cols_k;
    const int nb = cols_k >> 5;
    const int8_t* row_qs = b.qs[j] + static_cast<size_t>(row) * static_cast<size_t>(cols_k);
    const uint16_t* row_sc = b.sc16[j] + static_cast<size_t>(row) * static_cast<size_t>(nb);
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;
    for (int bi = 0; bi < nb; ++bi) {
        const float w = static_cast<float>(row_qs[static_cast<size_t>(bi) * 32 + lane]) * fp16_bits_to_f32(row_sc[bi]);
        const int xoff = bi * 32 + lane;
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) acc[m] = fmaf(w, x[static_cast<size_t>(m) * cols_k + xoff], acc[m]);
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[m] += __shfl_xor(acc[m], mask, 32);
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_cnt) y_base[static_cast<size_t>(b.y_off[j]) + static_cast<size_t>(m) * rows_n + row] = acc[m];
        }
    }
}

__global__ void __launch_bounds__(256) dense_rms_norm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int m_cnt,
    int dim,
    float eps) {
    __shared__ float s_sum[8];
    __shared__ float s_inv;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m_cnt) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* xp = x + static_cast<size_t>(row) * dim;
    float* op = out + static_cast<size_t>(row) * dim;
    float ss = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        const float v = xp[c];
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) ss += __shfl_xor(ss, mask, 32);
    if (lane == 0) s_sum[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) t += __shfl_xor(t, mask, 32);
        if (lane == 0) s_inv = rsqrtf(t / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int c = tid; c < dim; c += 256) {
        op[c] = xp[c] * inv * w[c];
    }
}

__global__ void __launch_bounds__(256) dense_rms_norm_to_f16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint16_t* __restrict__ out_f16,
    int m_cnt,
    int dim,
    int pitch,
    float eps) {
    __shared__ float s_sum[8];
    __shared__ float s_inv;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= m_cnt) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const float* xp = x + static_cast<size_t>(row) * dim;
    uint16_t* op = out_f16 + static_cast<size_t>(row) * pitch;
    float ss = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        const float v = xp[c];
        ss = fmaf(v, v, ss);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) ss += __shfl_xor(ss, mask, 32);
    if (lane == 0) s_sum[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) t += __shfl_xor(t, mask, 32);
        if (lane == 0) s_inv = rsqrtf(t / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv = s_inv;
    for (int c = tid; c < dim; c += 256) {
        op[c] = __half_as_ushort(__float2half_rn(xp[c] * inv * w[c]));
    }
}

__global__ void __launch_bounds__(256) dense_add_two_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int total) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i < total) out[i] = a[i] + b[i];
}

struct DenseQ8BatchM1 {
    const int8_t* qs[6];
    const uint16_t* sc16[6];
    int32_t row_off[7];
    int32_t y_off[6];
    int32_t n_jobs;
    int32_t cols_k;
};

struct DenseQ6BatchM1 {
    const uint32_t* ql32[6];
    const uint16_t* qh16[6];
    const int8_t* sc8[6];
    const uint16_t* d16[6];
    int32_t row_off[7];
    int32_t y_off[6];
    int32_t n_jobs;
    int32_t cols_k;
};

__device__ __forceinline__ float q8_0_row_dot_m1_strided(
    const int8_t* __restrict__ row_qs,
    const uint16_t* __restrict__ row_sc,
    const float* __restrict__ x,
    int cols_k,
    int lane,
    int g_start,
    int g_stride) {
    const int nb = cols_k >> 5;
    const int full_groups = nb >> 2;
    const int blk_in_grp = lane >> 3;
    const int sub4 = (lane & 7) << 2;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const auto qs_rs = d_make_buf_rsrc(row_qs, static_cast<uint32_t>(cols_k));
#endif
    float acc = 0.0f;
    for (int g = g_start; g < full_groups; g += g_stride) {
        const int b0 = g << 2;
        const uint32_t byte_off = static_cast<uint32_t>((b0 << 5) + (lane << 2));
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        const uint32_t w4 = d_load_slc_b32(qs_rs, byte_off);
#else
        const uint32_t w4 = *reinterpret_cast<const uint32_t*>(row_qs + byte_off);
#endif
        const float d = fp16_bits_to_f32(row_sc[b0 + blk_in_grp]);
        const float wf0 = static_cast<float>(static_cast<int8_t>(w4 & 0xFFu));
        const float wf1 = static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu));
        const float wf2 = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu));
        const float wf3 = static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu));
        const int c_off = ((b0 + blk_in_grp) << 5) + sub4;
        const float4 xv = *reinterpret_cast<const float4*>(x + c_off);
        const float dot_m = fmaf(wf0, xv.x, fmaf(wf1, xv.y, fmaf(wf2, xv.z, wf3 * xv.w)));
        acc = fmaf(d, dot_m, acc);
    }
    if (g_start == 0) {
        for (int b = full_groups << 2; b < nb; ++b) {
            const float d = fp16_bits_to_f32(row_sc[b]);
            const int c_off = (b << 5) + lane;
            const float wf = static_cast<float>(d_nt_load_i8(row_qs + c_off)) * d;
            acc = fmaf(wf, x[c_off], acc);
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) acc += __shfl_xor(acc, mask, 32);
    return acc;
}

__global__ void __launch_bounds__(128) q8_0_gemv_m1_kg4_kernel(
    const int8_t* __restrict__ qs,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows_n,
    int cols_k) {
    __shared__ float ws[4];
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows_n) return;
    const int nb = cols_k >> 5;
    const float part = q8_0_row_dot_m1_strided(
        qs + static_cast<size_t>(row) * cols_k,
        scales + static_cast<size_t>(row) * nb,
        x, cols_k, lane, wave, 4);
    if (lane == 0) ws[wave] = part;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = (ws[0] + ws[1]) + (ws[2] + ws[3]);
}

__global__ void __launch_bounds__(128) q8_0_gemv_batch_m1_kernel(
    DenseQ8BatchM1 b,
    const float* __restrict__ x,
    float* __restrict__ y_base) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (g_row >= b.row_off[b.n_jobs]) return;
    int j = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        if (k + 1 < b.n_jobs && g_row >= b.row_off[k + 1]) j = k + 1;
    }
    const int row = g_row - b.row_off[j];
    const int nb = b.cols_k >> 5;
    const float acc = q8_0_row_dot_m1_strided(
        b.qs[j] + static_cast<size_t>(row) * b.cols_k,
        b.sc16[j] + static_cast<size_t>(row) * nb,
        x, b.cols_k, lane, 0, 1);
    if (lane == 0) y_base[b.y_off[j] + row] = acc;
}

__global__ void __launch_bounds__(128) q8_0_gemv_batch_m1_kg4_kernel(
    DenseQ8BatchM1 b,
    const float* __restrict__ x,
    float* __restrict__ y_base) {
    __shared__ float ws[4];
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x);
    if (g_row >= b.row_off[b.n_jobs]) return;
    int j = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        if (k + 1 < b.n_jobs && g_row >= b.row_off[k + 1]) j = k + 1;
    }
    const int row = g_row - b.row_off[j];
    const int nb = b.cols_k >> 5;
    const float part = q8_0_row_dot_m1_strided(
        b.qs[j] + static_cast<size_t>(row) * b.cols_k,
        b.sc16[j] + static_cast<size_t>(row) * nb,
        x, b.cols_k, lane, wave, 4);
    if (lane == 0) ws[wave] = part;
    __syncthreads();
    if (threadIdx.x == 0) y_base[b.y_off[j] + row] = (ws[0] + ws[1]) + (ws[2] + ws[3]);
}

__device__ __forceinline__ float q6_k_row_dot_m1_strided(
    const uint32_t* __restrict__ r_ql32,
    const uint16_t* __restrict__ r_qh16,
    const int8_t* __restrict__ r_sc,
    const uint16_t* __restrict__ r_d,
    const float* __restrict__ x,
    int cols_k,
    int lane,
    int b_start,
    int b_stride) {
    const int nb = cols_k >> 8;
    const int is = lane >> 4;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const auto ql_rs = d_make_buf_rsrc(r_ql32, static_cast<uint32_t>(nb * 128));
#endif
    float acc = 0.0f;
    #pragma unroll 2
    for (int b = b_start; b < nb; b += b_stride) {
        const float d = fp16_bits_to_f32(r_d[b]);
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        const uint32_t ql4 = d_load_slc_b32(ql_rs, static_cast<uint32_t>(b * 128 + lane * 4));
#else
        const uint32_t ql4 = r_ql32[b * 32 + lane];
#endif
        const uint16_t qh2 = d_nt_load_u16(r_qh16 + b * 32 + lane);
        const int8_t* scb = r_sc + b * 16;
        float bsum = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const uint32_t ql0 = (ql4 >> (16 * n)) & 0xFFu;
            const uint32_t ql1 = (ql4 >> (16 * n + 8)) & 0xFFu;
            const uint32_t qhv = (uint32_t(qh2) >> (8 * n)) & 0xFFu;
            const float q1 = static_cast<float>(static_cast<int>((ql0 & 15u) | ((qhv & 3u) << 4)) - 32);
            const float q2 = static_cast<float>(static_cast<int>((ql1 & 15u) | (((qhv >> 2) & 3u) << 4)) - 32);
            const float q3 = static_cast<float>(static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32);
            const float q4 = static_cast<float>(static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32);
            const int sb = 8 * n + is;
            const float w1 = q1 * static_cast<float>(scb[sb + 0]);
            const float w2 = q2 * static_cast<float>(scb[sb + 2]);
            const float w3 = q3 * static_cast<float>(scb[sb + 4]);
            const float w4 = q4 * static_cast<float>(scb[sb + 6]);
            const float* xm = x + (b * 256 + 128 * n + lane);
            bsum = fmaf(w1, xm[0], fmaf(w2, xm[32], fmaf(w3, xm[64], fmaf(w4, xm[96], bsum))));
        }
        acc = fmaf(d, bsum, acc);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) acc += __shfl_xor(acc, mask, 32);
    return acc;
}

__global__ void __launch_bounds__(128) q6_k_gemv_m1_kg4_kernel(
    const uint32_t* __restrict__ ql32,
    const uint16_t* __restrict__ qh16,
    const int8_t* __restrict__ sc,
    const uint16_t* __restrict__ d_fp16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows_n,
    int cols_k) {
    __shared__ float ws[4];
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows_n) return;
    const int nb = cols_k >> 8;
    const float part = q6_k_row_dot_m1_strided(
        ql32 + static_cast<size_t>(row) * nb * 32u,
        qh16 + static_cast<size_t>(row) * nb * 32u,
        sc + static_cast<size_t>(row) * nb * 16u,
        d_fp16 + static_cast<size_t>(row) * nb,
        x, cols_k, lane, wave, 4);
    if (lane == 0) ws[wave] = part;
    __syncthreads();
    if (threadIdx.x == 0) y[row] = (ws[0] + ws[1]) + (ws[2] + ws[3]);
}

__global__ void __launch_bounds__(128) q6_k_gemv_batch_m1_kernel(
    DenseQ6BatchM1 b,
    const float* __restrict__ x,
    float* __restrict__ y_base) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (g_row >= b.row_off[b.n_jobs]) return;
    int j = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        if (k + 1 < b.n_jobs && g_row >= b.row_off[k + 1]) j = k + 1;
    }
    const int row = g_row - b.row_off[j];
    const int nb = b.cols_k >> 8;
    const float acc = q6_k_row_dot_m1_strided(
        b.ql32[j] + static_cast<size_t>(row) * nb * 32u,
        b.qh16[j] + static_cast<size_t>(row) * nb * 32u,
        b.sc8[j] + static_cast<size_t>(row) * nb * 16u,
        b.d16[j] + static_cast<size_t>(row) * nb,
        x, b.cols_k, lane, 0, 1);
    if (lane == 0) y_base[b.y_off[j] + row] = acc;
}

__global__ void __launch_bounds__(128) q6_k_gemv_batch_m1_kg4_kernel(
    DenseQ6BatchM1 b,
    const float* __restrict__ x,
    float* __restrict__ y_base) {
    __shared__ float ws[4];
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g_row = static_cast<int>(blockIdx.x);
    if (g_row >= b.row_off[b.n_jobs]) return;
    int j = 0;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        if (k + 1 < b.n_jobs && g_row >= b.row_off[k + 1]) j = k + 1;
    }
    const int row = g_row - b.row_off[j];
    const int nb = b.cols_k >> 8;
    const float part = q6_k_row_dot_m1_strided(
        b.ql32[j] + static_cast<size_t>(row) * nb * 32u,
        b.qh16[j] + static_cast<size_t>(row) * nb * 32u,
        b.sc8[j] + static_cast<size_t>(row) * nb * 16u,
        b.d16[j] + static_cast<size_t>(row) * nb,
        x, b.cols_k, lane, wave, 4);
    if (lane == 0) ws[wave] = part;
    __syncthreads();
    if (threadIdx.x == 0) y_base[b.y_off[j] + row] = (ws[0] + ws[1]) + (ws[2] + ws[3]);
}

struct DenseHipSlab {
    uint32_t ty = 0;
    size_t rows_n = 0;
    size_t cols_k = 0;
    size_t alloc_bytes = 0;
    uint8_t* d_blob = nullptr;
    // Q8_0
    int8_t* d_qs = nullptr;
    uint16_t* d_sc16 = nullptr;
    // Q6_K (coalesced lossless SoA or contiguous 224B row-block Q6KBlock224 inside single d_blob)
    bool is_contig = false;
    Q6KBlock224* d_q6_blk = nullptr;
    uint32_t* d_ql32 = nullptr;
    uint16_t* d_qh16 = nullptr;
    int8_t* d_sc8 = nullptr;
    uint16_t* d_d16 = nullptr;
};

struct DenseJobRaw {
    void* slab;
    uint32_t ty;
    int32_t rows_n;
    float* dst;
};

struct DenseScratch {
    std::mutex mu;
    hipStream_t stream = nullptr;
    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_stop = nullptr;
    int uma_checked = 0;
    bool use_uma = false;
    int fast_checked = 0;
    bool use_fast = true;
    int wmma256_checked = 0;
    bool use_wmma256 = true;
    int q6k_contig_checked = 0;
    bool use_q6k_contig = true;
    float* d_x = nullptr;
    size_t x_cap = 0;
    uint16_t* d_x_f16 = nullptr;
    size_t x_f16_cap = 0;
    float* d_ffn_mid = nullptr;
    size_t ffn_mid_cap = 0;
    float* d_y = nullptr;
    size_t y_cap = 0;
    float* d_gdp_out = nullptr;
    size_t gdp_out_cap = 0;
    float* h_x = nullptr;
    float* h_x_dev = nullptr;
    size_t h_x_cap = 0;
    float* h_y = nullptr;
    float* h_y_dev = nullptr;
    size_t h_y_cap = 0;
};

DenseScratch g_dense;

inline void d_set_dev() {
    const int dev = misfit_fitq2_hip_get_dev_id();
    if (dev >= 0) (void)hipSetDevice(dev);
}

void d_write_err(char* buf, int cap, const char* msg) {
    if (buf && cap > 0) std::snprintf(buf, static_cast<size_t>(cap), "%s", msg ? msg : "unknown dense HIP error");
}

void d_write_hip_err(char* buf, int cap, const char* prefix, hipError_t st) {
    if (buf && cap > 0) std::snprintf(buf, static_cast<size_t>(cap), "%s: %s (%d)", prefix, hipGetErrorString(st), static_cast<int>(st));
}

bool d_ensure_stream(char* err_buf, int err_cap) {
    if (g_dense.stream) return true;
    hipError_t st = hipStreamCreateWithFlags(&g_dense.stream, hipStreamNonBlocking);
    if (st != hipSuccess) { d_write_hip_err(err_buf, err_cap, "dense hipStreamCreate failed", st); return false; }
    return true;
}

bool d_ensure_events(char* err_buf, int err_cap) {
    if (g_dense.ev_start && g_dense.ev_stop) return true;
    if (!g_dense.ev_start && hipEventCreate(&g_dense.ev_start) != hipSuccess) { g_dense.ev_start = nullptr; return false; }
    if (!g_dense.ev_stop && hipEventCreate(&g_dense.ev_stop) != hipSuccess) { g_dense.ev_stop = nullptr; return false; }
    (void)err_buf; (void)err_cap;
    return true;
}

template <typename T>
bool d_ensure_buf(T** ptr, size_t* cap, size_t need, char* err_buf, int err_cap) {
    if (need <= *cap) return true;
    if (*ptr) { (void)hipFree(*ptr); *ptr = nullptr; *cap = 0; }
    const size_t alloc_n = (need < 1024) ? 1024 : (need + need / 2);
    hipError_t st = hipMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T));
    if (st != hipSuccess) { d_write_hip_err(err_buf, err_cap, "dense hipMalloc failed", st); return false; }
    *cap = alloc_n;
    return true;
}

bool d_fast_enabled() {
    if (g_dense.fast_checked) return g_dense.use_fast;
    g_dense.fast_checked = 1;
    const char* env_m = std::getenv("MISFIT_HIP_DENSE_FAST");
    const char* env_t = std::getenv("TORC_HIP_DENSE_FAST");
    g_dense.use_fast = !((env_m && env_m[0] == '0') || (env_t && env_t[0] == '0'));
    return g_dense.use_fast;
}

bool d_wmma256_enabled() {
    if (g_dense.wmma256_checked) return g_dense.use_wmma256;
    g_dense.wmma256_checked = 1;
    const char* env_m = std::getenv("MISFIT_HIP_DENSE_WMMA256");
    const char* env_t = std::getenv("TORC_HIP_DENSE_WMMA256");
    g_dense.use_wmma256 = !((env_m && env_m[0] == '0') || (env_t && env_t[0] == '0'));
    return g_dense.use_wmma256;
}

bool d_q6k_contig_enabled() {
    if (g_dense.q6k_contig_checked) return g_dense.use_q6k_contig;
    g_dense.q6k_contig_checked = 1;
    const char* env_m = std::getenv("MISFIT_HIP_Q6K_CONTIG");
    const char* env_t = std::getenv("TORC_HIP_Q6K_CONTIG");
    g_dense.use_q6k_contig = !((env_m && env_m[0] == '0') || (env_t && env_t[0] == '0'));
    return g_dense.use_q6k_contig;
}

bool d_uma_enabled() {
    if (g_dense.uma_checked) return g_dense.use_uma;
    g_dense.uma_checked = 1;
    const char* env_m = std::getenv("MISFIT_HIP_UMA");
    const char* env_t = std::getenv("TORC_HIP_UMA");
    if ((env_m && env_m[0] == '0') || (env_t && env_t[0] == '0')) {
        g_dense.use_uma = false;
        return false;
    }
    const int dev = misfit_fitq2_hip_get_dev_id();
    int is_apu = 0;
    if (dev >= 0 && hipDeviceGetAttribute(&is_apu, hipDeviceAttributeIntegrated, dev) == hipSuccess) {
        g_dense.use_uma = (is_apu != 0);
    } else {
        g_dense.use_uma = false;
    }
    return g_dense.use_uma;
}

template <typename T>
bool d_ensure_pinned(T** ptr, T** dev_ptr, size_t* cap, size_t need, bool want_mapped) {
    if (need * sizeof(T) > kDenseMaxPinnedBytes) return false;
    if (need <= *cap && (!want_mapped || *dev_ptr != nullptr)) return true;
    if (*ptr) { (void)hipHostFree(*ptr); *ptr = nullptr; *dev_ptr = nullptr; *cap = 0; }
    size_t alloc_n = (need < 1024) ? 1024 : (need + need / 2);
    if (alloc_n * sizeof(T) > kDenseMaxPinnedBytes) alloc_n = kDenseMaxPinnedBytes / sizeof(T);
    hipError_t st = hipErrorUnknown;
    if (want_mapped) {
        st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocMapped | hipHostMallocNonCoherent);
        if (st != hipSuccess) {
            st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocNonCoherent);
        }
        if (st != hipSuccess) {
            st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocMapped);
        }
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
        *ptr = nullptr; *dev_ptr = nullptr; *cap = 0; return false;
    }
    *cap = alloc_n;
    return true;
}

void launch_q8_0(const DenseHipSlab* s, const float* d_x, const uint16_t* d_x_f16, int x_pitch, float* d_y, int m, int rows_n, int cols_k, hipStream_t stream) {
    const bool fast = d_fast_enabled();
    if (m <= 8) {
        if (fast && m == 1 && rows_n <= 768 && (cols_k >> 5) >= 16) {
            q8_0_gemv_m1_kg4_kernel<<<dim3(rows_n, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x, d_y, rows_n, cols_k);
        } else if (rows_n <= 128) {
            if (m == 1) q8_0_gemv_kernel<1, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x, d_y, 1, rows_n, cols_k);
            else if (m == 2) q8_0_gemv_kernel<2, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x, d_y, 2, rows_n, cols_k);
            else if (m <= 4) q8_0_gemv_kernel<4, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x, d_y, m, rows_n, cols_k);
            else q8_0_gemv_kernel<8, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x, d_y, m, rows_n, cols_k);
        } else {
            const int gx = (rows_n + 3) / 4;
            if (m == 1) q8_0_gemv_kernel<1, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x, d_y, 1, rows_n, cols_k);
            else if (m == 2) q8_0_gemv_kernel<2, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x, d_y, 2, rows_n, cols_k);
            else if (m <= 4) q8_0_gemv_kernel<4, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x, d_y, m, rows_n, cols_k);
            else q8_0_gemv_kernel<8, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x, d_y, m, rows_n, cols_k);
        }
    } else if (d_wmma256_enabled() && (cols_k & 127) == 0) {
        const int gx = (rows_n + 63) / 64;
        if (m <= 64) {
            q8_0_wmma_tile64_kernel<4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
        } else {
            const int gy = (m + 127) / 128;
            q8_0_wmma_tile64_kernel<8><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
        }
    } else if (m <= 64) {
        const int gx = (rows_n + 15) / 16;
        q8_0_wmma_kernel<4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
    } else {
        const int gx = (rows_n + 15) / 16;
        const int gy = (m + 127) / 128;
        q8_0_wmma_kernel<8><<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, stream>>>(s->d_qs, s->d_sc16, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
    }
}

void launch_q6_k(const DenseHipSlab* s, const float* d_x, const uint16_t* d_x_f16, int x_pitch, float* d_y, int m, int rows_n, int cols_k, hipStream_t stream) {
    const bool fast = d_fast_enabled();
    if (m <= 8) {
        if (s->is_contig) {
            if (fast && m == 1 && rows_n <= 768 && (cols_k >> 8) >= 4) {
                q6_k_gemv_m1_contig_kg4_kernel<<<dim3(rows_n, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_q6_blk, d_x, d_y, rows_n, cols_k);
            } else if (rows_n <= 128) {
                if (m == 1) q6_k_gemv_contig_kernel<1, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_q6_blk, d_x, d_y, 1, rows_n, cols_k);
                else if (m == 2) q6_k_gemv_contig_kernel<2, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_q6_blk, d_x, d_y, 2, rows_n, cols_k);
                else if (m <= 4) q6_k_gemv_contig_kernel<4, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_q6_blk, d_x, d_y, m, rows_n, cols_k);
                else q6_k_gemv_contig_kernel<8, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_q6_blk, d_x, d_y, m, rows_n, cols_k);
            } else {
                const int gx = (rows_n + 3) / 4;
                if (m == 1) q6_k_gemv_contig_kernel<1, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_q6_blk, d_x, d_y, 1, rows_n, cols_k);
                else if (m == 2) q6_k_gemv_contig_kernel<2, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_q6_blk, d_x, d_y, 2, rows_n, cols_k);
                else if (m <= 4) q6_k_gemv_contig_kernel<4, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_q6_blk, d_x, d_y, m, rows_n, cols_k);
                else q6_k_gemv_contig_kernel<8, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_q6_blk, d_x, d_y, m, rows_n, cols_k);
            }
        } else if (fast && m == 1 && rows_n <= 768 && (cols_k >> 8) >= 4) {
            q6_k_gemv_m1_kg4_kernel<<<dim3(rows_n, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x, d_y, rows_n, cols_k);
        } else if (rows_n <= 128) {
            if (m == 1) q6_k_gemv_kernel<1, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x, d_y, 1, rows_n, cols_k);
            else if (m == 2) q6_k_gemv_kernel<2, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x, d_y, 2, rows_n, cols_k);
            else if (m <= 4) q6_k_gemv_kernel<4, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x, d_y, m, rows_n, cols_k);
            else q6_k_gemv_kernel<8, 1><<<dim3(rows_n, 1, 1), dim3(32, 1, 1), 0, stream>>>(s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x, d_y, m, rows_n, cols_k);
        } else {
            const int gx = (rows_n + 3) / 4;
            if (m == 1) q6_k_gemv_kernel<1, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x, d_y, 1, rows_n, cols_k);
            else if (m == 2) q6_k_gemv_kernel<2, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x, d_y, 2, rows_n, cols_k);
            else if (m <= 4) q6_k_gemv_kernel<4, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x, d_y, m, rows_n, cols_k);
            else q6_k_gemv_kernel<8, 4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x, d_y, m, rows_n, cols_k);
        }
    } else if (d_wmma256_enabled()) {
        const int gx = (rows_n + 63) / 64;
        if (m <= 64) {
            if (s->is_contig) {
                q6_k_wmma_tile64_kernel<4, true><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_q6_blk, nullptr, nullptr, nullptr, nullptr, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
            } else {
                q6_k_wmma_tile64_kernel<4, false><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(nullptr, s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
            }
        } else {
            const int gy = (m + 127) / 128;
            if (s->is_contig) {
                q6_k_wmma_tile64_kernel<8, true><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, stream>>>(s->d_q6_blk, nullptr, nullptr, nullptr, nullptr, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
            } else {
                q6_k_wmma_tile64_kernel<8, false><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, stream>>>(nullptr, s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
            }
        }
    } else if (m <= 64) {
        const int gx = (rows_n + 15) / 16;
        if (s->is_contig) {
            q6_k_wmma_kernel<4, true><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(s->d_q6_blk, nullptr, nullptr, nullptr, nullptr, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
        } else {
            q6_k_wmma_kernel<4, false><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(nullptr, s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
        }
    } else {
        const int gx = (rows_n + 15) / 16;
        const int gy = (m + 127) / 128;
        if (s->is_contig) {
            q6_k_wmma_kernel<8, true><<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, stream>>>(s->d_q6_blk, nullptr, nullptr, nullptr, nullptr, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
        } else {
            q6_k_wmma_kernel<8, false><<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, stream>>>(nullptr, s->d_ql32, s->d_qh16, s->d_sc8, s->d_d16, d_x_f16, x_pitch, d_y, m, rows_n, cols_k);
        }
    }
}

void free_slab_fields(DenseHipSlab* s) {
    if (!s) return;
    if (s->d_blob) {
        (void)hipFree(s->d_blob);
    } else {
        if (s->d_qs) (void)hipFree(s->d_qs);
        if (s->d_sc16) (void)hipFree(s->d_sc16);
        if (s->d_ql32) (void)hipFree(s->d_ql32);
        if (s->d_qh16) (void)hipFree(s->d_qh16);
        if (s->d_sc8) (void)hipFree(s->d_sc8);
        if (s->d_d16) (void)hipFree(s->d_d16);
    }
    delete s;
}

} // namespace

extern "C" {

int misfit_dense_hip_upload_slab(
    uint32_t ty,
    const uint8_t* raw,
    size_t raw_bytes,
    size_t rows_n,
    size_t cols_k,
    void** out_handle,
    size_t* out_bytes,
    char* err_buf,
    int err_cap) {
    if (!raw || !out_handle || rows_n == 0 || cols_k == 0) {
        d_write_err(err_buf, err_cap, "invalid dense upload arguments");
        return -1;
    }
    d_set_dev();
    auto* s = new DenseHipSlab();
    s->ty = ty;
    s->rows_n = rows_n;
    s->cols_k = cols_k;

    if (ty == 8) {
        if ((cols_k % 32) != 0) { delete s; d_write_err(err_buf, err_cap, "Q8_0 cols_k % 32 != 0"); return -2; }
        const size_t nb = cols_k / 32;
        const size_t need = rows_n * nb * 34;
        if (raw_bytes < need) { delete s; d_write_err(err_buf, err_cap, "Q8_0 raw buffer truncated"); return -2; }
        const size_t qs_bytes = rows_n * cols_k;
        const size_t sc_bytes = rows_n * nb * 2;
        int8_t* h_qs = static_cast<int8_t*>(std::malloc(qs_bytes));
        uint16_t* h_sc = static_cast<uint16_t*>(std::malloc(sc_bytes));
        if (!h_qs || !h_sc) { std::free(h_qs); std::free(h_sc); delete s; d_write_err(err_buf, err_cap, "Q8_0 host malloc failed"); return -3; }
        for (size_t r = 0; r < rows_n; ++r) {
            const uint8_t* src_row = raw + r * nb * 34;
            int8_t* dst_qs = h_qs + r * cols_k;
            uint16_t* dst_sc = h_sc + r * nb;
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t* blk = src_row + b * 34;
                std::memcpy(&dst_sc[b], blk, 2);
                std::memcpy(dst_qs + b * 32, blk + 2, 32);
            }
        }
        hipError_t st = hipMalloc(reinterpret_cast<void**>(&s->d_qs), qs_bytes);
        if (st == hipSuccess) st = hipMemcpy(s->d_qs, h_qs, qs_bytes, hipMemcpyHostToDevice);
        if (st == hipSuccess) st = hipMalloc(reinterpret_cast<void**>(&s->d_sc16), sc_bytes);
        if (st == hipSuccess) st = hipMemcpy(s->d_sc16, h_sc, sc_bytes, hipMemcpyHostToDevice);
        std::free(h_qs);
        std::free(h_sc);
        if (st != hipSuccess) { d_write_hip_err(err_buf, err_cap, "Q8_0 upload failed", st); free_slab_fields(s); return -4; }
        s->alloc_bytes = qs_bytes + sc_bytes;
    } else if (ty == 14) {
        if ((cols_k % 256) != 0) { delete s; d_write_err(err_buf, err_cap, "Q6_K cols_k % 256 != 0"); return -2; }
        const size_t nb = cols_k / 256;
        const size_t need = rows_n * nb * 210;
        if (raw_bytes < need) { delete s; d_write_err(err_buf, err_cap, "Q6_K raw buffer truncated"); return -2; }
        if (d_q6k_contig_enabled()) {
            const size_t blob_bytes = rows_n * nb * sizeof(Q6KBlock224);
            auto* h_blks = static_cast<Q6KBlock224*>(std::calloc(rows_n * nb, sizeof(Q6KBlock224)));
            if (!h_blks) {
                delete s;
                d_write_err(err_buf, err_cap, "Q6_K contig host calloc failed");
                return -3;
            }
            for (size_t r = 0; r < rows_n; ++r) {
                for (size_t b = 0; b < nb; ++b) {
                    const size_t idx = r * nb + b;
                    const uint8_t* blk = raw + idx * 210;
                    Q6KBlock224& dst = h_blks[idx];
                    for (size_t lane = 0; lane < 32; ++lane) {
                        dst.ql32[lane] = uint32_t(blk[lane])
                            | (uint32_t(blk[lane + 32]) << 8)
                            | (uint32_t(blk[lane + 64]) << 16)
                            | (uint32_t(blk[lane + 96]) << 24);
                        dst.qh16[lane] = uint16_t(blk[128 + lane])
                            | (uint16_t(blk[128 + 32 + lane]) << 8);
                    }
                    std::memcpy(dst.sc, blk + 192, 16);
                    std::memcpy(&dst.d, blk + 208, 2);
                }
            }
            hipError_t st = hipMalloc(reinterpret_cast<void**>(&s->d_blob), blob_bytes);
            if (st == hipSuccess) st = hipMemcpy(s->d_blob, h_blks, blob_bytes, hipMemcpyHostToDevice);
            std::free(h_blks);
            if (st != hipSuccess) { d_write_hip_err(err_buf, err_cap, "Q6_K contig upload failed", st); free_slab_fields(s); return -4; }
            s->is_contig = true;
            s->d_q6_blk = reinterpret_cast<Q6KBlock224*>(s->d_blob);
            s->alloc_bytes = blob_bytes;
        } else {
            const size_t ql_bytes = rows_n * nb * 128;
            const size_t qh_bytes = rows_n * nb * 64;
            const size_t sc_bytes = rows_n * nb * 16;
            const size_t d_bytes = rows_n * nb * 2;
            auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
            const size_t off_qh = align256(ql_bytes);
            const size_t off_sc = off_qh + align256(qh_bytes);
            const size_t off_d = off_sc + align256(sc_bytes);
            const size_t blob_bytes = off_d + align256(d_bytes);
            uint8_t* h_blob = static_cast<uint8_t*>(std::calloc(1, blob_bytes));
            if (!h_blob) {
                delete s;
                d_write_err(err_buf, err_cap, "Q6_K host calloc failed");
                return -3;
            }
            uint32_t* h_ql32 = reinterpret_cast<uint32_t*>(h_blob);
            uint16_t* h_qh16 = reinterpret_cast<uint16_t*>(h_blob + off_qh);
            int8_t* h_sc = reinterpret_cast<int8_t*>(h_blob + off_sc);
            uint16_t* h_d = reinterpret_cast<uint16_t*>(h_blob + off_d);
            for (size_t r = 0; r < rows_n; ++r) {
                for (size_t b = 0; b < nb; ++b) {
                    const uint8_t* blk = raw + (r * nb + b) * 210;
                    const size_t idx = r * nb + b;
                    uint32_t* dst_ql = h_ql32 + idx * 32;
                    uint16_t* dst_qh = h_qh16 + idx * 32;
                    for (size_t lane = 0; lane < 32; ++lane) {
                        dst_ql[lane] = uint32_t(blk[lane])
                            | (uint32_t(blk[lane + 32]) << 8)
                            | (uint32_t(blk[lane + 64]) << 16)
                            | (uint32_t(blk[lane + 96]) << 24);
                        dst_qh[lane] = uint16_t(blk[128 + lane])
                            | (uint16_t(blk[128 + 32 + lane]) << 8);
                    }
                    std::memcpy(h_sc + idx * 16, blk + 192, 16);
                    std::memcpy(&h_d[idx], blk + 208, 2);
                }
            }
            hipError_t st = hipMalloc(reinterpret_cast<void**>(&s->d_blob), blob_bytes);
            if (st == hipSuccess) st = hipMemcpy(s->d_blob, h_blob, blob_bytes, hipMemcpyHostToDevice);
            std::free(h_blob);
            if (st != hipSuccess) { d_write_hip_err(err_buf, err_cap, "Q6_K upload failed", st); free_slab_fields(s); return -4; }
            s->is_contig = false;
            s->d_ql32 = reinterpret_cast<uint32_t*>(s->d_blob);
            s->d_qh16 = reinterpret_cast<uint16_t*>(s->d_blob + off_qh);
            s->d_sc8 = reinterpret_cast<int8_t*>(s->d_blob + off_sc);
            s->d_d16 = reinterpret_cast<uint16_t*>(s->d_blob + off_d);
            s->alloc_bytes = blob_bytes;
        }
    } else {
        delete s;
        d_write_err(err_buf, err_cap, "unsupported dense HIP quant type (expected 8 or 14)");
        return -2;
    }
    *out_handle = s;
    if (out_bytes) *out_bytes = s->alloc_bytes;
    return 0;
}

void misfit_dense_hip_free_slab(void* handle) {
    if (!handle) return;
    d_set_dev();
    free_slab_fields(static_cast<DenseHipSlab*>(handle));
}

int misfit_dense_hip_mm_group(
    const float* x_f32,
    int32_t m,
    int32_t cols_k,
    const DenseJobRaw* jobs,
    int32_t n_jobs,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!x_f32 || !jobs || n_jobs <= 0 || m <= 0 || cols_k <= 0) {
        d_write_err(err_buf, err_cap, "invalid dense mm_group arguments");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_dense.mu);
    d_set_dev();
    if (!d_ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && d_ensure_events(err_buf, err_cap);
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_dense.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        d_write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const size_t x_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    size_t y_total = 0;
    for (int i = 0; i < n_jobs; ++i) {
        if (!jobs[i].slab || !jobs[i].dst || jobs[i].rows_n <= 0) {
            d_write_err(err_buf, err_cap, "invalid dense job entry");
            return -1;
        }
        y_total += static_cast<size_t>(m) * static_cast<size_t>(jobs[i].rows_n);
    }
    const int x_pitch = d_choose_x_pitch(cols_k);
    const bool want_uma = d_uma_enabled();
    const bool uma_x = want_uma && d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, x_n, true);
    const bool uma_y = want_uma && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, true);

    if (!uma_x && !d_ensure_buf(&g_dense.d_x, &g_dense.x_cap, x_n, err_buf, err_cap)) return -3;
    if (m >= 9 && !d_ensure_buf(&g_dense.d_x_f16, &g_dense.x_f16_cap, static_cast<size_t>(m) * x_pitch, err_buf, err_cap)) return -3;
    if (!uma_y && !d_ensure_buf(&g_dense.d_y, &g_dense.y_cap, y_total, err_buf, err_cap)) return -3;

    const float* dx_ptr = g_dense.d_x;
    hipError_t st = hipSuccess;
    if (uma_x) {
        std::memcpy(g_dense.h_x, x_f32, x_n * sizeof(float));
        dx_ptr = g_dense.h_x_dev;
    } else {
        const void* src_x = x_f32;
        if (d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, x_n, false)) {
            std::memcpy(g_dense.h_x, x_f32, x_n * sizeof(float));
            src_x = g_dense.h_x;
        }
        st = hipMemcpyAsync(g_dense.d_x, src_x, x_n * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("dense H2D x failed", st, -4);
    }
    float* dy_base = uma_y ? g_dense.h_y_dev : g_dense.d_y;

    if (want_events) (void)hipEventRecord(g_dense.ev_start, stream);
    if (m >= 9) {
        dense_f32_to_f16_kernel<<<dim3((cols_k + 255) / 256, m, 1), dim3(256, 1, 1), 0, stream>>>(
            dx_ptr, g_dense.d_x_f16, m, cols_k, x_pitch);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("dense f32_to_f16 launch failed", st, -5);
    }

    if (d_fast_enabled() && m >= 2 && m <= 8 && n_jobs > 1) {
        DenseQ6BatchM1Contig q6bc{};
        DenseQ8BatchM1 q8b{};
        q6bc.cols_k = cols_k;
        q8b.cols_k = cols_k;
        auto flush_q6c_m = [&]() {
            if (q6bc.n_jobs == 0) return;
            const int tot = q6bc.row_off[q6bc.n_jobs];
            const int gx = (tot + 3) / 4;
            if (m == 2) q6_k_gemv_batch_m_contig_kernel<2><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, dy_base, 2);
            else if (m <= 4) q6_k_gemv_batch_m_contig_kernel<4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, dy_base, m);
            else q6_k_gemv_batch_m_contig_kernel<8><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, dy_base, m);
            q6bc = DenseQ6BatchM1Contig{};
            q6bc.cols_k = cols_k;
        };
        auto flush_q8_m = [&]() {
            if (q8b.n_jobs == 0) return;
            const int tot = q8b.row_off[q8b.n_jobs];
            const int gx = (tot + 3) / 4;
            if (m == 2) q8_0_gemv_batch_m_kernel<2><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, dy_base, 2);
            else if (m <= 4) q8_0_gemv_batch_m_kernel<4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, dy_base, m);
            else q8_0_gemv_batch_m_kernel<8><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, dy_base, m);
            q8b = DenseQ8BatchM1{};
            q8b.cols_k = cols_k;
        };
        size_t y_off = 0;
        for (int i = 0; i < n_jobs; ++i) {
            const auto* s = static_cast<const DenseHipSlab*>(jobs[i].slab);
            if (jobs[i].ty == 14 && s->is_contig) {
                const int k = q6bc.n_jobs;
                q6bc.blks[k] = s->d_q6_blk;
                q6bc.y_off[k] = static_cast<int32_t>(y_off);
                q6bc.row_off[k + 1] = q6bc.row_off[k] + jobs[i].rows_n;
                q6bc.n_jobs = k + 1;
                if (q6bc.n_jobs == 6) flush_q6c_m();
            } else if (jobs[i].ty == 8) {
                const int k = q8b.n_jobs;
                q8b.qs[k] = s->d_qs;
                q8b.sc16[k] = s->d_sc16;
                q8b.y_off[k] = static_cast<int32_t>(y_off);
                q8b.row_off[k + 1] = q8b.row_off[k] + jobs[i].rows_n;
                q8b.n_jobs = k + 1;
                if (q8b.n_jobs == 6) flush_q8_m();
            } else if (jobs[i].ty == 14) {
                launch_q6_k(s, dx_ptr, g_dense.d_x_f16, x_pitch, dy_base + y_off, m, jobs[i].rows_n, cols_k, stream);
            } else {
                return fail_sync("unsupported dense job ty", hipErrorInvalidValue, -5);
            }
            y_off += static_cast<size_t>(m) * static_cast<size_t>(jobs[i].rows_n);
        }
        flush_q6c_m();
        flush_q8_m();
    } else if (d_fast_enabled() && m == 1 && n_jobs > 1) {
        DenseQ6BatchM1 q6b{};
        DenseQ6BatchM1Contig q6bc{};
        DenseQ8BatchM1 q8b{};
        q6b.cols_k = cols_k;
        q6bc.cols_k = cols_k;
        q8b.cols_k = cols_k;
        auto flush_q6c = [&]() {
            if (q6bc.n_jobs == 0) return;
            const int tot = q6bc.row_off[q6bc.n_jobs];
            if (q6bc.n_jobs == 1) {
                const DenseHipSlab* s0 = nullptr;
                for (int k = 0; k < n_jobs; ++k) {
                    if (jobs[k].ty == 14) {
                        const auto* cand = static_cast<const DenseHipSlab*>(jobs[k].slab);
                        if (cand->is_contig && cand->d_q6_blk == q6bc.blks[0]) { s0 = cand; break; }
                    }
                }
                if (s0) launch_q6_k(s0, dx_ptr, g_dense.d_x_f16, x_pitch, dy_base + q6bc.y_off[0], 1, tot, cols_k, stream);
            } else if (tot <= 768 && (cols_k >> 8) >= 4) {
                q6_k_gemv_batch_m1_contig_kg4_kernel<<<dim3(tot, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, dy_base);
            } else {
                q6_k_gemv_batch_m1_contig_kernel<<<dim3((tot + 3) / 4, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, dy_base);
            }
            q6bc = DenseQ6BatchM1Contig{};
            q6bc.cols_k = cols_k;
        };
        auto flush_q6 = [&]() {
            if (q6b.n_jobs == 0) return;
            const int tot = q6b.row_off[q6b.n_jobs];
            if (q6b.n_jobs == 1) {
                const DenseHipSlab* s0 = nullptr;
                for (int k = 0; k < n_jobs; ++k) {
                    if (jobs[k].ty == 14) {
                        const auto* cand = static_cast<const DenseHipSlab*>(jobs[k].slab);
                        if (!cand->is_contig && cand->d_ql32 == q6b.ql32[0]) { s0 = cand; break; }
                    }
                }
                if (s0) launch_q6_k(s0, dx_ptr, g_dense.d_x_f16, x_pitch, dy_base + q6b.y_off[0], 1, tot, cols_k, stream);
            } else if (tot <= 768 && (cols_k >> 8) >= 4) {
                q6_k_gemv_batch_m1_kg4_kernel<<<dim3(tot, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6b, dx_ptr, dy_base);
            } else {
                q6_k_gemv_batch_m1_kernel<<<dim3((tot + 3) / 4, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6b, dx_ptr, dy_base);
            }
            q6b = DenseQ6BatchM1{};
            q6b.cols_k = cols_k;
        };
        auto flush_q8 = [&]() {
            if (q8b.n_jobs == 0) return;
            const int tot = q8b.row_off[q8b.n_jobs];
            if (q8b.n_jobs == 1) {
                const DenseHipSlab* s0 = nullptr;
                for (int k = 0; k < n_jobs; ++k) {
                    if (jobs[k].ty == 8) {
                        const auto* cand = static_cast<const DenseHipSlab*>(jobs[k].slab);
                        if (cand->d_qs == q8b.qs[0]) { s0 = cand; break; }
                    }
                }
                if (s0) launch_q8_0(s0, dx_ptr, g_dense.d_x_f16, x_pitch, dy_base + q8b.y_off[0], 1, tot, cols_k, stream);
            } else if (tot <= 768 && (cols_k >> 5) >= 16) {
                q8_0_gemv_batch_m1_kg4_kernel<<<dim3(tot, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, dy_base);
            } else {
                q8_0_gemv_batch_m1_kernel<<<dim3((tot + 3) / 4, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, dy_base);
            }
            q8b = DenseQ8BatchM1{};
            q8b.cols_k = cols_k;
        };
        size_t y_off = 0;
        for (int i = 0; i < n_jobs; ++i) {
            const auto* s = static_cast<const DenseHipSlab*>(jobs[i].slab);
            if (jobs[i].ty == 14 && s->is_contig) {
                const int k = q6bc.n_jobs;
                q6bc.blks[k] = s->d_q6_blk;
                q6bc.y_off[k] = static_cast<int32_t>(y_off);
                q6bc.row_off[k + 1] = q6bc.row_off[k] + jobs[i].rows_n;
                q6bc.n_jobs = k + 1;
                if (q6bc.n_jobs == 6) flush_q6c();
            } else if (jobs[i].ty == 14) {
                const int k = q6b.n_jobs;
                q6b.ql32[k] = s->d_ql32;
                q6b.qh16[k] = s->d_qh16;
                q6b.sc8[k] = s->d_sc8;
                q6b.d16[k] = s->d_d16;
                q6b.y_off[k] = static_cast<int32_t>(y_off);
                q6b.row_off[k + 1] = q6b.row_off[k] + jobs[i].rows_n;
                q6b.n_jobs = k + 1;
                if (q6b.n_jobs == 6) flush_q6();
            } else if (jobs[i].ty == 8) {
                const int k = q8b.n_jobs;
                q8b.qs[k] = s->d_qs;
                q8b.sc16[k] = s->d_sc16;
                q8b.y_off[k] = static_cast<int32_t>(y_off);
                q8b.row_off[k + 1] = q8b.row_off[k] + jobs[i].rows_n;
                q8b.n_jobs = k + 1;
                if (q8b.n_jobs == 6) flush_q8();
            } else {
                return fail_sync("unsupported dense job ty", hipErrorInvalidValue, -5);
            }
            y_off += static_cast<size_t>(jobs[i].rows_n);
        }
        flush_q6c();
        flush_q6();
        flush_q8();
    } else {
        size_t y_off = 0;
        for (int i = 0; i < n_jobs; ++i) {
            const auto* s = static_cast<const DenseHipSlab*>(jobs[i].slab);
            float* dy = dy_base + y_off;
            if (jobs[i].ty == 8) {
                launch_q8_0(s, dx_ptr, g_dense.d_x_f16, x_pitch, dy, m, jobs[i].rows_n, cols_k, stream);
            } else if (jobs[i].ty == 14) {
                launch_q6_k(s, dx_ptr, g_dense.d_x_f16, x_pitch, dy, m, jobs[i].rows_n, cols_k, stream);
            } else {
                return fail_sync("unsupported dense job ty", hipErrorInvalidValue, -5);
            }
            y_off += static_cast<size_t>(m) * static_cast<size_t>(jobs[i].rows_n);
        }
    }
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("dense kernel launch failed", st, -5);
    if (want_events) (void)hipEventRecord(g_dense.ev_stop, stream);

    const bool use_pin_y = !uma_y && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, false);
    if (!uma_y) {
        if (use_pin_y) {
            st = hipMemcpyAsync(g_dense.h_y, g_dense.d_y, y_total * sizeof(float), hipMemcpyDeviceToHost, stream);
        } else {
            size_t off = 0;
            for (int i = 0; i < n_jobs && st == hipSuccess; ++i) {
                const size_t n_el = static_cast<size_t>(m) * static_cast<size_t>(jobs[i].rows_n);
                st = hipMemcpyAsync(jobs[i].dst, g_dense.d_y + off, n_el * sizeof(float), hipMemcpyDeviceToHost, stream);
                off += n_el;
            }
        }
        if (st != hipSuccess) return fail_sync("dense D2H failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("dense stream sync failed", st, -7);

    if (uma_y || use_pin_y) {
        size_t off = 0;
        for (int i = 0; i < n_jobs; ++i) {
            const size_t n_el = static_cast<size_t>(m) * static_cast<size_t>(jobs[i].rows_n);
            std::memcpy(jobs[i].dst, g_dense.h_y + off, n_el * sizeof(float));
            off += n_el;
        }
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_dense.ev_start, g_dense.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

int misfit_dense_hip_ffn_relu2(
    const float* x_f32,
    int32_t m,
    int32_t cols_k,
    void* up_slab,
    uint32_t up_ty,
    int32_t hidden_n,
    void* down_slab,
    uint32_t down_ty,
    int32_t rows_out,
    float relu_clamp,
    float* y_out,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!x_f32 || !up_slab || !down_slab || !y_out || m <= 0 || cols_k <= 0 || hidden_n <= 0 || rows_out <= 0) {
        d_write_err(err_buf, err_cap, "invalid dense ffn_relu2 arguments");
        return -1;
    }
    if ((up_ty != 8 && up_ty != 14) || (down_ty != 8 && down_ty != 14)) {
        d_write_err(err_buf, err_cap, "unsupported dense ffn_relu2 quant ty");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_dense.mu);
    d_set_dev();
    if (!d_ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && d_ensure_events(err_buf, err_cap);
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_dense.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        d_write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const size_t x_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    const size_t mid_n = static_cast<size_t>(m) * static_cast<size_t>(hidden_n);
    const size_t y_total = static_cast<size_t>(m) * static_cast<size_t>(rows_out);
    const int x_pitch = d_choose_x_pitch(cols_k);
    const int h_pitch = d_choose_x_pitch(hidden_n);
    const bool want_uma = d_uma_enabled();
    const bool uma_x = want_uma && d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, x_n, true);
    const bool uma_y = want_uma && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, true);

    if (!uma_x && !d_ensure_buf(&g_dense.d_x, &g_dense.x_cap, x_n, err_buf, err_cap)) return -3;
    if (!d_ensure_buf(&g_dense.d_ffn_mid, &g_dense.ffn_mid_cap, mid_n, err_buf, err_cap)) return -3;
    if (m >= 9) {
        const size_t f16_need = std::max(static_cast<size_t>(m) * x_pitch, static_cast<size_t>(m) * h_pitch);
        if (!d_ensure_buf(&g_dense.d_x_f16, &g_dense.x_f16_cap, f16_need, err_buf, err_cap)) return -3;
    }
    if (!uma_y && !d_ensure_buf(&g_dense.d_y, &g_dense.y_cap, y_total, err_buf, err_cap)) return -3;

    const float* dx_ptr = g_dense.d_x;
    hipError_t st = hipSuccess;
    if (uma_x) {
        std::memcpy(g_dense.h_x, x_f32, x_n * sizeof(float));
        dx_ptr = g_dense.h_x_dev;
    } else {
        const void* src_x = x_f32;
        if (d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, x_n, false)) {
            std::memcpy(g_dense.h_x, x_f32, x_n * sizeof(float));
            src_x = g_dense.h_x;
        }
        st = hipMemcpyAsync(g_dense.d_x, src_x, x_n * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("dense ffn H2D x failed", st, -4);
    }
    float* dy_base = uma_y ? g_dense.h_y_dev : g_dense.d_y;
    const auto* up_s = static_cast<const DenseHipSlab*>(up_slab);
    const auto* dn_s = static_cast<const DenseHipSlab*>(down_slab);
    const float inv_lim = (relu_clamp > 0.0f) ? (1.0f / relu_clamp) : 0.0f;

    if (want_events) (void)hipEventRecord(g_dense.ev_start, stream);
    if (m >= 9) {
        dense_f32_to_f16_kernel<<<dim3((cols_k + 255) / 256, m, 1), dim3(256, 1, 1), 0, stream>>>(
            dx_ptr, g_dense.d_x_f16, m, cols_k, x_pitch);
    }
    if (up_ty == 8) {
        launch_q8_0(up_s, dx_ptr, g_dense.d_x_f16, x_pitch, g_dense.d_ffn_mid, m, hidden_n, cols_k, stream);
    } else {
        launch_q6_k(up_s, dx_ptr, g_dense.d_x_f16, x_pitch, g_dense.d_ffn_mid, m, hidden_n, cols_k, stream);
    }
    if (m >= 9) {
        dense_clamped_relu2_to_f16_kernel<<<dim3((hidden_n + 255) / 256, m, 1), dim3(256, 1, 1), 0, stream>>>(
            g_dense.d_ffn_mid, g_dense.d_x_f16, m, hidden_n, h_pitch, relu_clamp, inv_lim);
    } else {
        dense_clamped_relu2_f32_kernel<<<dim3((static_cast<int>(mid_n) + 255) / 256, 1, 1), dim3(256, 1, 1), 0, stream>>>(
            g_dense.d_ffn_mid, static_cast<int>(mid_n), relu_clamp, inv_lim);
    }
    if (down_ty == 8) {
        launch_q8_0(dn_s, g_dense.d_ffn_mid, g_dense.d_x_f16, h_pitch, dy_base, m, rows_out, hidden_n, stream);
    } else {
        launch_q6_k(dn_s, g_dense.d_ffn_mid, g_dense.d_x_f16, h_pitch, dy_base, m, rows_out, hidden_n, stream);
    }
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("dense ffn_relu2 launch failed", st, -5);
    if (want_events) (void)hipEventRecord(g_dense.ev_stop, stream);

    const bool use_pin_y = !uma_y && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, false);
    if (!uma_y) {
        st = hipMemcpyAsync(use_pin_y ? g_dense.h_y : y_out, g_dense.d_y, y_total * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) return fail_sync("dense ffn D2H failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("dense ffn sync failed", st, -7);
    if (uma_y || use_pin_y) {
        std::memcpy(y_out, g_dense.h_y, y_total * sizeof(float));
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_dense.ev_start, g_dense.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

int misfit_dense_hip_gdp_layer(
    const float* x_f32,
    int32_t m,
    int32_t cols_k,
    const DenseJobRaw* in_jobs,
    void* gdp_state,
    void* gdp_weights,
    int32_t ng,
    float decay_min,
    float rms_eps,
    void* out_slab,
    uint32_t out_ty,
    int32_t rows_out,
    float* y_out,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!x_f32 || !in_jobs || !gdp_state || !gdp_weights || !out_slab || !y_out ||
        m <= 0 || cols_k <= 0 || rows_out <= 0 || (ng != 12 && ng != 24)) {
        d_write_err(err_buf, err_cap, "invalid dense gdp_layer arguments");
        return -1;
    }
    for (int i = 0; i < 6; ++i) {
        if (!in_jobs[i].slab || in_jobs[i].rows_n <= 0 || (in_jobs[i].ty != 8 && in_jobs[i].ty != 14)) {
            d_write_err(err_buf, err_cap, "invalid dense gdp_layer input job");
            return -1;
        }
    }
    if (out_ty != 8 && out_ty != 14) {
        d_write_err(err_buf, err_cap, "unsupported dense gdp_layer out_ty");
        return -1;
    }
    const int d_q = ng * 128;
    const int d_k = 3 * ng * 128;
    const int d_v = 3 * ng * 64;
    const int d_g = ng * 64;
    const int d_beta = 3 * ng;
    const int d_alpha = ng;
    const int expected_rows[6] = {d_q, d_k, d_v, d_g, d_beta, d_alpha};
    for (int i = 0; i < 6; ++i) {
        if (in_jobs[i].rows_n != expected_rows[i]) {
            d_write_err(err_buf, err_cap, "dense gdp_layer projection row mismatch");
            return -1;
        }
    }

    std::lock_guard<std::mutex> lk(g_dense.mu);
    d_set_dev();
    if (!d_ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && d_ensure_events(err_buf, err_cap);
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_dense.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        d_write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const size_t x_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    const size_t oq = 0;
    const size_t ok = oq + static_cast<size_t>(m) * d_q;
    const size_t ov = ok + static_cast<size_t>(m) * d_k;
    const size_t og = ov + static_cast<size_t>(m) * d_v;
    const size_t ob = og + static_cast<size_t>(m) * d_g;
    const size_t oa = ob + static_cast<size_t>(m) * d_beta;
    const size_t in_total = oa + static_cast<size_t>(m) * d_alpha;
    const size_t mid_n = static_cast<size_t>(m) * d_g;
    const size_t y_total = static_cast<size_t>(m) * static_cast<size_t>(rows_out);

    const int x_pitch = d_choose_x_pitch(cols_k);
    const int g_pitch = d_choose_x_pitch(d_g);
    const bool want_uma = d_uma_enabled();
    const bool uma_x = want_uma && d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, x_n, true);
    const bool uma_y = want_uma && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, true);

    if (!uma_x && !d_ensure_buf(&g_dense.d_x, &g_dense.x_cap, x_n, err_buf, err_cap)) return -3;
    if (!d_ensure_buf(&g_dense.d_y, &g_dense.y_cap, in_total, err_buf, err_cap)) return -3;
    if (!d_ensure_buf(&g_dense.d_ffn_mid, &g_dense.ffn_mid_cap, mid_n, err_buf, err_cap)) return -3;
    if (m >= 9) {
        const size_t f16_need = std::max(static_cast<size_t>(m) * x_pitch, static_cast<size_t>(m) * g_pitch);
        if (!d_ensure_buf(&g_dense.d_x_f16, &g_dense.x_f16_cap, f16_need, err_buf, err_cap)) return -3;
    }
    if (!uma_y && !d_ensure_buf(&g_dense.d_gdp_out, &g_dense.gdp_out_cap, y_total, err_buf, err_cap)) return -3;

    const float* dx_ptr = g_dense.d_x;
    hipError_t st = hipSuccess;
    if (uma_x) {
        std::memcpy(g_dense.h_x, x_f32, x_n * sizeof(float));
        dx_ptr = g_dense.h_x_dev;
    } else {
        const void* src_x = x_f32;
        if (d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, x_n, false)) {
            std::memcpy(g_dense.h_x, x_f32, x_n * sizeof(float));
            src_x = g_dense.h_x;
        }
        st = hipMemcpyAsync(g_dense.d_x, src_x, x_n * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("dense gdp H2D x failed", st, -4);
    }
    float* dy_out = uma_y ? g_dense.h_y_dev : g_dense.d_gdp_out;
    const size_t offs[6] = {oq, ok, ov, og, ob, oa};

    if (want_events) (void)hipEventRecord(g_dense.ev_start, stream);
    if (m >= 9) {
        dense_f32_to_f16_kernel<<<dim3((cols_k + 255) / 256, m, 1), dim3(256, 1, 1), 0, stream>>>(
            dx_ptr, g_dense.d_x_f16, m, cols_k, x_pitch);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("dense gdp f32_to_f16 x failed", st, -5);
    }

    if (d_fast_enabled() && m == 1) {
        DenseQ6BatchM1 q6b{};
        DenseQ6BatchM1Contig q6bc{};
        DenseQ8BatchM1 q8b{};
        q6b.cols_k = cols_k;
        q6bc.cols_k = cols_k;
        q8b.cols_k = cols_k;
        for (int i = 0; i < 6; ++i) {
            const auto* s = static_cast<const DenseHipSlab*>(in_jobs[i].slab);
            if (in_jobs[i].ty == 14 && s->is_contig) {
                const int k = q6bc.n_jobs;
                q6bc.blks[k] = s->d_q6_blk;
                q6bc.y_off[k] = static_cast<int32_t>(offs[i]);
                q6bc.row_off[k + 1] = q6bc.row_off[k] + in_jobs[i].rows_n;
                q6bc.n_jobs = k + 1;
            } else if (in_jobs[i].ty == 14) {
                const int k = q6b.n_jobs;
                q6b.ql32[k] = s->d_ql32;
                q6b.qh16[k] = s->d_qh16;
                q6b.sc8[k] = s->d_sc8;
                q6b.d16[k] = s->d_d16;
                q6b.y_off[k] = static_cast<int32_t>(offs[i]);
                q6b.row_off[k + 1] = q6b.row_off[k] + in_jobs[i].rows_n;
                q6b.n_jobs = k + 1;
            } else {
                const int k = q8b.n_jobs;
                q8b.qs[k] = s->d_qs;
                q8b.sc16[k] = s->d_sc16;
                q8b.y_off[k] = static_cast<int32_t>(offs[i]);
                q8b.row_off[k + 1] = q8b.row_off[k] + in_jobs[i].rows_n;
                q8b.n_jobs = k + 1;
            }
        }
        if (q6bc.n_jobs > 0) {
            const int tot = q6bc.row_off[q6bc.n_jobs];
            if (tot <= 768 && (cols_k >> 8) >= 4) {
                q6_k_gemv_batch_m1_contig_kg4_kernel<<<dim3(tot, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, g_dense.d_y);
            } else {
                q6_k_gemv_batch_m1_contig_kernel<<<dim3((tot + 3) / 4, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, g_dense.d_y);
            }
        }
        if (q6b.n_jobs > 0) {
            const int tot = q6b.row_off[q6b.n_jobs];
            if (tot <= 768 && (cols_k >> 8) >= 4) {
                q6_k_gemv_batch_m1_kg4_kernel<<<dim3(tot, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6b, dx_ptr, g_dense.d_y);
            } else {
                q6_k_gemv_batch_m1_kernel<<<dim3((tot + 3) / 4, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6b, dx_ptr, g_dense.d_y);
            }
        }
        if (q8b.n_jobs > 0) {
            const int tot = q8b.row_off[q8b.n_jobs];
            if (tot <= 768 && (cols_k >> 5) >= 16) {
                q8_0_gemv_batch_m1_kg4_kernel<<<dim3(tot, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, g_dense.d_y);
            } else {
                q8_0_gemv_batch_m1_kernel<<<dim3((tot + 3) / 4, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, g_dense.d_y);
            }
        }
    } else {
        for (int i = 0; i < 6; ++i) {
            const auto* s = static_cast<const DenseHipSlab*>(in_jobs[i].slab);
            float* dst = g_dense.d_y + offs[i];
            if (in_jobs[i].ty == 8) {
                launch_q8_0(s, dx_ptr, g_dense.d_x_f16, x_pitch, dst, m, in_jobs[i].rows_n, cols_k, stream);
            } else {
                launch_q6_k(s, dx_ptr, g_dense.d_x_f16, x_pitch, dst, m, in_jobs[i].rows_n, cols_k, stream);
            }
        }
    }
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("dense gdp input projections launch failed", st, -5);

    int rc = misfit_gdp_hip_launch_scan(
        gdp_state, gdp_weights,
        g_dense.d_y + oq, g_dense.d_y + ok, g_dense.d_y + ov,
        g_dense.d_y + og, g_dense.d_y + ob, g_dense.d_y + oa,
        g_dense.d_ffn_mid, m, ng, decay_min, rms_eps, stream, err_buf, err_cap);
    if (rc != 0) {
        (void)hipStreamSynchronize(stream);
        return rc;
    }

    if (m >= 9) {
        dense_f32_to_f16_kernel<<<dim3((d_g + 255) / 256, m, 1), dim3(256, 1, 1), 0, stream>>>(
            g_dense.d_ffn_mid, g_dense.d_x_f16, m, d_g, g_pitch);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("dense gdp f32_to_f16 rec failed", st, -5);
    }
    const auto* out_s = static_cast<const DenseHipSlab*>(out_slab);
    if (out_ty == 8) {
        launch_q8_0(out_s, g_dense.d_ffn_mid, g_dense.d_x_f16, g_pitch, dy_out, m, rows_out, d_g, stream);
    } else {
        launch_q6_k(out_s, g_dense.d_ffn_mid, g_dense.d_x_f16, g_pitch, dy_out, m, rows_out, d_g, stream);
    }
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("dense gdp output projection launch failed", st, -5);
    if (want_events) (void)hipEventRecord(g_dense.ev_stop, stream);

    const bool use_pin_y = !uma_y && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, false);
    if (!uma_y) {
        st = hipMemcpyAsync(use_pin_y ? g_dense.h_y : y_out, g_dense.d_gdp_out, y_total * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) return fail_sync("dense gdp D2H out failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("dense gdp stream sync failed", st, -7);
    if (uma_y || use_pin_y) {
        std::memcpy(y_out, g_dense.h_y, y_total * sizeof(float));
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_dense.ev_start, g_dense.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

int misfit_dense_hip_gdp_batch_slots(
    const float* x_f32,
    int32_t n_slots,
    int32_t cols_k,
    const DenseJobRaw* in_jobs,
    void* const* gdp_states,
    void* gdp_weights,
    int32_t ng,
    float decay_min,
    float rms_eps,
    void* out_slab,
    uint32_t out_ty,
    int32_t rows_out,
    float* y_out,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!x_f32 || !in_jobs || !gdp_states || !gdp_weights || !out_slab || !y_out ||
        n_slots <= 0 || n_slots > 16 || cols_k <= 0 || rows_out <= 0 || (ng != 12 && ng != 24)) {
        d_write_err(err_buf, err_cap, "invalid dense gdp_batch_slots arguments");
        return -1;
    }
    for (int i = 0; i < 6; ++i) {
        if (!in_jobs[i].slab || in_jobs[i].rows_n <= 0 || (in_jobs[i].ty != 8 && in_jobs[i].ty != 14)) {
            d_write_err(err_buf, err_cap, "invalid dense gdp_batch_slots input job");
            return -1;
        }
    }
    if (out_ty != 8 && out_ty != 14) {
        d_write_err(err_buf, err_cap, "unsupported dense gdp_batch_slots out_ty");
        return -1;
    }
    const int d_q = ng * 128;
    const int d_k = 3 * ng * 128;
    const int d_v = 3 * ng * 64;
    const int d_g = ng * 64;
    const int d_beta = 3 * ng;
    const int d_alpha = ng;
    const int expected_rows[6] = {d_q, d_k, d_v, d_g, d_beta, d_alpha};
    for (int i = 0; i < 6; ++i) {
        if (in_jobs[i].rows_n != expected_rows[i]) {
            d_write_err(err_buf, err_cap, "dense gdp_batch_slots projection row mismatch");
            return -1;
        }
    }

    std::lock_guard<std::mutex> lk(g_dense.mu);
    d_set_dev();
    if (!d_ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && d_ensure_events(err_buf, err_cap);
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_dense.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        d_write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const int32_t m = n_slots;
    const size_t x_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    const size_t oq = 0;
    const size_t ok = oq + static_cast<size_t>(m) * d_q;
    const size_t ov = ok + static_cast<size_t>(m) * d_k;
    const size_t og = ov + static_cast<size_t>(m) * d_v;
    const size_t ob = og + static_cast<size_t>(m) * d_g;
    const size_t oa = ob + static_cast<size_t>(m) * d_beta;
    const size_t in_total = oa + static_cast<size_t>(m) * d_alpha;
    const size_t mid_n = static_cast<size_t>(m) * d_g;
    const size_t y_total = static_cast<size_t>(m) * static_cast<size_t>(rows_out);

    const int x_pitch = d_choose_x_pitch(cols_k);
    const int g_pitch = d_choose_x_pitch(d_g);
    const bool want_uma = d_uma_enabled();
    const bool uma_x = want_uma && d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, x_n, true);
    const bool uma_y = want_uma && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, true);

    if (!uma_x && !d_ensure_buf(&g_dense.d_x, &g_dense.x_cap, x_n, err_buf, err_cap)) return -3;
    if (!d_ensure_buf(&g_dense.d_y, &g_dense.y_cap, in_total, err_buf, err_cap)) return -3;
    if (!d_ensure_buf(&g_dense.d_ffn_mid, &g_dense.ffn_mid_cap, mid_n, err_buf, err_cap)) return -3;
    if (m >= 9) {
        const size_t f16_need = std::max(static_cast<size_t>(m) * x_pitch, static_cast<size_t>(m) * g_pitch);
        if (!d_ensure_buf(&g_dense.d_x_f16, &g_dense.x_f16_cap, f16_need, err_buf, err_cap)) return -3;
    }
    if (!uma_y && !d_ensure_buf(&g_dense.d_gdp_out, &g_dense.gdp_out_cap, y_total, err_buf, err_cap)) return -3;

    const float* dx_ptr = g_dense.d_x;
    hipError_t st = hipSuccess;
    if (uma_x) {
        std::memcpy(g_dense.h_x, x_f32, x_n * sizeof(float));
        dx_ptr = g_dense.h_x_dev;
    } else {
        const void* src_x = x_f32;
        if (d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, x_n, false)) {
            std::memcpy(g_dense.h_x, x_f32, x_n * sizeof(float));
            src_x = g_dense.h_x;
        }
        st = hipMemcpyAsync(g_dense.d_x, src_x, x_n * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("dense gdp_batch_slots H2D x failed", st, -4);
    }
    float* dy_out = uma_y ? g_dense.h_y_dev : g_dense.d_gdp_out;
    const size_t offs[6] = {oq, ok, ov, og, ob, oa};

    if (want_events) (void)hipEventRecord(g_dense.ev_start, stream);
    if (m >= 9) {
        dense_f32_to_f16_kernel<<<dim3((cols_k + 255) / 256, m, 1), dim3(256, 1, 1), 0, stream>>>(
            dx_ptr, g_dense.d_x_f16, m, cols_k, x_pitch);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("dense gdp_batch_slots f32_to_f16 x failed", st, -5);
    }

    if (d_fast_enabled() && m >= 2 && m <= 8) {
        DenseQ6BatchM1Contig q6bc{};
        DenseQ8BatchM1 q8b{};
        q6bc.cols_k = cols_k;
        q8b.cols_k = cols_k;
        for (int i = 0; i < 6; ++i) {
            const auto* s = static_cast<const DenseHipSlab*>(in_jobs[i].slab);
            if (in_jobs[i].ty == 14 && s->is_contig) {
                const int k = q6bc.n_jobs;
                q6bc.blks[k] = s->d_q6_blk;
                q6bc.y_off[k] = static_cast<int32_t>(offs[i]);
                q6bc.row_off[k + 1] = q6bc.row_off[k] + in_jobs[i].rows_n;
                q6bc.n_jobs = k + 1;
            } else if (in_jobs[i].ty == 8) {
                const int k = q8b.n_jobs;
                q8b.qs[k] = s->d_qs;
                q8b.sc16[k] = s->d_sc16;
                q8b.y_off[k] = static_cast<int32_t>(offs[i]);
                q8b.row_off[k + 1] = q8b.row_off[k] + in_jobs[i].rows_n;
                q8b.n_jobs = k + 1;
            } else {
                launch_q6_k(s, dx_ptr, g_dense.d_x_f16, x_pitch, g_dense.d_y + offs[i], m, in_jobs[i].rows_n, cols_k, stream);
            }
        }
        if (q6bc.n_jobs > 0) {
            const int gx = (q6bc.row_off[q6bc.n_jobs] + 3) / 4;
            if (m == 2) q6_k_gemv_batch_m_contig_kernel<2><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, g_dense.d_y, 2);
            else if (m <= 4) q6_k_gemv_batch_m_contig_kernel<4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, g_dense.d_y, m);
            else q6_k_gemv_batch_m_contig_kernel<8><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q6bc, dx_ptr, g_dense.d_y, m);
        }
        if (q8b.n_jobs > 0) {
            const int gx = (q8b.row_off[q8b.n_jobs] + 3) / 4;
            if (m == 2) q8_0_gemv_batch_m_kernel<2><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, g_dense.d_y, 2);
            else if (m <= 4) q8_0_gemv_batch_m_kernel<4><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, g_dense.d_y, m);
            else q8_0_gemv_batch_m_kernel<8><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(q8b, dx_ptr, g_dense.d_y, m);
        }
    } else {
        for (int i = 0; i < 6; ++i) {
            const auto* s = static_cast<const DenseHipSlab*>(in_jobs[i].slab);
            float* dst = g_dense.d_y + offs[i];
            if (in_jobs[i].ty == 8) {
                launch_q8_0(s, dx_ptr, g_dense.d_x_f16, x_pitch, dst, m, in_jobs[i].rows_n, cols_k, stream);
            } else {
                launch_q6_k(s, dx_ptr, g_dense.d_x_f16, x_pitch, dst, m, in_jobs[i].rows_n, cols_k, stream);
            }
        }
    }
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("dense gdp_batch_slots input projections launch failed", st, -5);

    int rc = misfit_gdp_hip_launch_scan_batch_slots(
        gdp_states, m, gdp_weights,
        g_dense.d_y + oq, g_dense.d_y + ok, g_dense.d_y + ov,
        g_dense.d_y + og, g_dense.d_y + ob, g_dense.d_y + oa,
        g_dense.d_ffn_mid, ng, decay_min, rms_eps, stream, err_buf, err_cap);
    if (rc != 0) {
        (void)hipStreamSynchronize(stream);
        return rc;
    }

    if (m >= 9) {
        dense_f32_to_f16_kernel<<<dim3((d_g + 255) / 256, m, 1), dim3(256, 1, 1), 0, stream>>>(
            g_dense.d_ffn_mid, g_dense.d_x_f16, m, d_g, g_pitch);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("dense gdp_batch_slots f32_to_f16 rec failed", st, -5);
    }
    const auto* out_s = static_cast<const DenseHipSlab*>(out_slab);
    if (out_ty == 8) {
        launch_q8_0(out_s, g_dense.d_ffn_mid, g_dense.d_x_f16, g_pitch, dy_out, m, rows_out, d_g, stream);
    } else {
        launch_q6_k(out_s, g_dense.d_ffn_mid, g_dense.d_x_f16, g_pitch, dy_out, m, rows_out, d_g, stream);
    }
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("dense gdp_batch_slots output projection launch failed", st, -5);
    if (want_events) (void)hipEventRecord(g_dense.ev_stop, stream);

    const bool use_pin_y = !uma_y && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, false);
    if (!uma_y) {
        st = hipMemcpyAsync(use_pin_y ? g_dense.h_y : y_out, g_dense.d_gdp_out, y_total * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) return fail_sync("dense gdp_batch_slots D2H out failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("dense gdp_batch_slots sync failed", st, -7);
    if (uma_y || use_pin_y) {
        std::memcpy(y_out, g_dense.h_y, y_total * sizeof(float));
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_dense.ev_start, g_dense.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

int misfit_dense_hip_moe_shared_and_up(
    const float* x_shared,
    const float* latent_out,
    const float* routed_norm,
    int32_t m,
    int32_t dm,
    int32_t lat,
    int32_t hidden_n,
    void* up_slab,
    uint32_t up_ty,
    void* down_slab,
    uint32_t down_ty,
    void* lup_slab,
    uint32_t lup_ty,
    float relu_clamp,
    float rms_eps,
    float* y_out,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!x_shared || !latent_out || !routed_norm || !up_slab || !down_slab || !lup_slab || !y_out ||
        m <= 0 || dm <= 0 || lat <= 0 || hidden_n <= 0) {
        d_write_err(err_buf, err_cap, "invalid dense moe_shared_and_up arguments");
        return -1;
    }
    if ((up_ty != 8 && up_ty != 14) || (down_ty != 8 && down_ty != 14) || (lup_ty != 8 && lup_ty != 14)) {
        d_write_err(err_buf, err_cap, "unsupported dense moe_shared_and_up quant ty");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_dense.mu);
    d_set_dev();
    if (!d_ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && d_ensure_events(err_buf, err_cap);
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_dense.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        d_write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const size_t xs_n = static_cast<size_t>(m) * static_cast<size_t>(dm);
    const size_t lo_n = static_cast<size_t>(m) * static_cast<size_t>(lat);
    const size_t rn_n = static_cast<size_t>(lat);
    const size_t o_xs = 0;
    const size_t o_lo = xs_n;
    const size_t o_rn = xs_n + lo_n;
    const size_t in_n = xs_n + lo_n + rn_n;
    const size_t mid_n = std::max(static_cast<size_t>(m) * static_cast<size_t>(hidden_n), lo_n);
    const size_t y_total = xs_n;

    const int dm_pitch = d_choose_x_pitch(dm);
    const int h_pitch = d_choose_x_pitch(hidden_n);
    const int lat_pitch = d_choose_x_pitch(lat);
    const bool want_uma = d_uma_enabled();
    const bool uma_x = want_uma && d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, in_n, true);
    const bool uma_y = want_uma && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, true);

    if (!uma_x && !d_ensure_buf(&g_dense.d_x, &g_dense.x_cap, in_n, err_buf, err_cap)) return -3;
    if (!d_ensure_buf(&g_dense.d_ffn_mid, &g_dense.ffn_mid_cap, mid_n, err_buf, err_cap)) return -3;
    if (!d_ensure_buf(&g_dense.d_gdp_out, &g_dense.gdp_out_cap, y_total, err_buf, err_cap)) return -3;
    if (!d_ensure_buf(&g_dense.d_y, &g_dense.y_cap, y_total, err_buf, err_cap)) return -3;
    if (m >= 9) {
        const size_t f16_need = std::max(
            static_cast<size_t>(m) * dm_pitch,
            std::max(static_cast<size_t>(m) * h_pitch, static_cast<size_t>(m) * lat_pitch));
        if (!d_ensure_buf(&g_dense.d_x_f16, &g_dense.x_f16_cap, f16_need, err_buf, err_cap)) return -3;
    }

    const float* dx_ptr = g_dense.d_x;
    hipError_t st = hipSuccess;
    if (uma_x) {
        std::memcpy(g_dense.h_x + o_xs, x_shared, xs_n * sizeof(float));
        std::memcpy(g_dense.h_x + o_lo, latent_out, lo_n * sizeof(float));
        std::memcpy(g_dense.h_x + o_rn, routed_norm, rn_n * sizeof(float));
        dx_ptr = g_dense.h_x_dev;
    } else {
        if (d_ensure_pinned(&g_dense.h_x, &g_dense.h_x_dev, &g_dense.h_x_cap, in_n, false)) {
            std::memcpy(g_dense.h_x + o_xs, x_shared, xs_n * sizeof(float));
            std::memcpy(g_dense.h_x + o_lo, latent_out, lo_n * sizeof(float));
            std::memcpy(g_dense.h_x + o_rn, routed_norm, rn_n * sizeof(float));
            st = hipMemcpyAsync(g_dense.d_x, g_dense.h_x, in_n * sizeof(float), hipMemcpyHostToDevice, stream);
        } else {
            st = hipMemcpyAsync(g_dense.d_x + o_xs, x_shared, xs_n * sizeof(float), hipMemcpyHostToDevice, stream);
            if (st == hipSuccess) st = hipMemcpyAsync(g_dense.d_x + o_lo, latent_out, lo_n * sizeof(float), hipMemcpyHostToDevice, stream);
            if (st == hipSuccess) st = hipMemcpyAsync(g_dense.d_x + o_rn, routed_norm, rn_n * sizeof(float), hipMemcpyHostToDevice, stream);
        }
        if (st != hipSuccess) return fail_sync("dense moe_sh H2D failed", st, -4);
    }

    const auto* up_s = static_cast<const DenseHipSlab*>(up_slab);
    const auto* dn_s = static_cast<const DenseHipSlab*>(down_slab);
    const auto* lup_s = static_cast<const DenseHipSlab*>(lup_slab);
    const float inv_lim = (relu_clamp > 0.0f) ? (1.0f / relu_clamp) : 0.0f;

    if (want_events) (void)hipEventRecord(g_dense.ev_start, stream);
    // 1. up_shexp(x_shared) -> d_ffn_mid [m, hidden_n]
    if (m >= 9) {
        dense_f32_to_f16_kernel<<<dim3((dm + 255) / 256, m, 1), dim3(256, 1, 1), 0, stream>>>(
            dx_ptr + o_xs, g_dense.d_x_f16, m, dm, dm_pitch);
    }
    if (up_ty == 8) {
        launch_q8_0(up_s, dx_ptr + o_xs, g_dense.d_x_f16, dm_pitch, g_dense.d_ffn_mid, m, hidden_n, dm, stream);
    } else {
        launch_q6_k(up_s, dx_ptr + o_xs, g_dense.d_x_f16, dm_pitch, g_dense.d_ffn_mid, m, hidden_n, dm, stream);
    }
    // 2. clamped_relu2
    const size_t h_total = static_cast<size_t>(m) * static_cast<size_t>(hidden_n);
    if (m >= 9) {
        dense_clamped_relu2_to_f16_kernel<<<dim3((hidden_n + 255) / 256, m, 1), dim3(256, 1, 1), 0, stream>>>(
            g_dense.d_ffn_mid, g_dense.d_x_f16, m, hidden_n, h_pitch, relu_clamp, inv_lim);
    } else {
        dense_clamped_relu2_f32_kernel<<<dim3((static_cast<int>(h_total) + 255) / 256, 1, 1), dim3(256, 1, 1), 0, stream>>>(
            g_dense.d_ffn_mid, static_cast<int>(h_total), relu_clamp, inv_lim);
    }
    // 3. down_shexp -> d_gdp_out [m, dm] (device VRAM only; never read back from non-coherent UMA!)
    if (down_ty == 8) {
        launch_q8_0(dn_s, g_dense.d_ffn_mid, g_dense.d_x_f16, h_pitch, g_dense.d_gdp_out, m, dm, hidden_n, stream);
    } else {
        launch_q6_k(dn_s, g_dense.d_ffn_mid, g_dense.d_x_f16, h_pitch, g_dense.d_gdp_out, m, dm, hidden_n, stream);
    }
    // 4. rms_norm(latent_out, routed_norm, rms_eps) -> d_x_f16 (m>=9) or d_ffn_mid (m<=8, reused after down_shexp)
    if (m >= 9) {
        dense_rms_norm_to_f16_kernel<<<dim3(m, 1, 1), dim3(256, 1, 1), 0, stream>>>(
            dx_ptr + o_lo, dx_ptr + o_rn, g_dense.d_x_f16, m, lat, lat_pitch, rms_eps);
    } else {
        dense_rms_norm_f32_kernel<<<dim3(m, 1, 1), dim3(256, 1, 1), 0, stream>>>(
            dx_ptr + o_lo, dx_ptr + o_rn, g_dense.d_ffn_mid, m, lat, rms_eps);
    }
    // 5. latent_up -> d_y [m, dm] (device VRAM only)
    if (lup_ty == 8) {
        launch_q8_0(lup_s, g_dense.d_ffn_mid, g_dense.d_x_f16, lat_pitch, g_dense.d_y, m, dm, lat, stream);
    } else {
        launch_q6_k(lup_s, g_dense.d_ffn_mid, g_dense.d_x_f16, lat_pitch, g_dense.d_y, m, dm, lat, stream);
    }
    // 6. Write-only residual add into final UMA output (or in-place into d_gdp_out for D2H)
    float* dy_out = uma_y ? g_dense.h_y_dev : g_dense.d_gdp_out;
    dense_add_two_kernel<<<dim3((static_cast<int>(y_total) + 255) / 256, 1, 1), dim3(256, 1, 1), 0, stream>>>(
        g_dense.d_gdp_out, g_dense.d_y, dy_out, static_cast<int>(y_total));
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("dense moe_sh launch failed", st, -5);
    if (want_events) (void)hipEventRecord(g_dense.ev_stop, stream);

    const bool use_pin_y = !uma_y && d_ensure_pinned(&g_dense.h_y, &g_dense.h_y_dev, &g_dense.h_y_cap, y_total, false);
    if (!uma_y) {
        st = hipMemcpyAsync(use_pin_y ? g_dense.h_y : y_out, g_dense.d_gdp_out, y_total * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) return fail_sync("dense moe_sh D2H failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("dense moe_sh sync failed", st, -7);
    if (uma_y || use_pin_y) {
        std::memcpy(y_out, g_dense.h_y, y_total * sizeof(float));
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_dense.ev_start, g_dense.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

void misfit_dense_hip_reset_scratch() {
    std::lock_guard<std::mutex> lk(g_dense.mu);
    d_set_dev();
    if (g_dense.stream) (void)hipStreamSynchronize(g_dense.stream);
    if (g_dense.d_x) { (void)hipFree(g_dense.d_x); g_dense.d_x = nullptr; g_dense.x_cap = 0; }
    if (g_dense.d_x_f16) { (void)hipFree(g_dense.d_x_f16); g_dense.d_x_f16 = nullptr; g_dense.x_f16_cap = 0; }
    if (g_dense.d_ffn_mid) { (void)hipFree(g_dense.d_ffn_mid); g_dense.d_ffn_mid = nullptr; g_dense.ffn_mid_cap = 0; }
    if (g_dense.d_y) { (void)hipFree(g_dense.d_y); g_dense.d_y = nullptr; g_dense.y_cap = 0; }
    if (g_dense.d_gdp_out) { (void)hipFree(g_dense.d_gdp_out); g_dense.d_gdp_out = nullptr; g_dense.gdp_out_cap = 0; }
    if (g_dense.h_x) { (void)hipHostFree(g_dense.h_x); g_dense.h_x = nullptr; g_dense.h_x_dev = nullptr; g_dense.h_x_cap = 0; }
    if (g_dense.h_y) { (void)hipHostFree(g_dense.h_y); g_dense.h_y = nullptr; g_dense.h_y_dev = nullptr; g_dense.h_y_cap = 0; }
    g_dense.uma_checked = 0;
    g_dense.use_uma = false;
    g_dense.fast_checked = 0;
    g_dense.use_fast = true;
    g_dense.wmma256_checked = 0;
    g_dense.use_wmma256 = true;
    g_dense.q6k_contig_checked = 0;
    g_dense.use_q6k_contig = true;
    if (g_dense.ev_start) { (void)hipEventDestroy(g_dense.ev_start); g_dense.ev_start = nullptr; }
    if (g_dense.ev_stop) { (void)hipEventDestroy(g_dense.ev_stop); g_dense.ev_stop = nullptr; }
    if (g_dense.stream) { (void)hipStreamDestroy(g_dense.stream); g_dense.stream = nullptr; }
}

} // extern "C"
