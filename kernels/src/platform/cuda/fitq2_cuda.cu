// SPDX-License-Identifier: MIT OR Apache-2.0
// Native NVIDIA CUDA FITQ 2.0 backend for MISFIT (Blackwell sm_120 and sm_61+).
// - All 16 canonical FITQ 2.0 codebooks (fq0p5..fq6 + plain8) decoded directly in registers
//   from MISFIT FTQ2 output-tile-major [N/16, K/16, W] u32 slabs (zero lookup tables).
// - Uses PTX dp4a.u32.s32 (exact u8 x s8 -> i32) and __funnelshift_l.
// - Provides:
//     * exact s32 raw MAC oracle (all 16 codebooks)
//     * warp-cooperative GEMV (m == 1 / small m) and batched BM-row prefill GEMM (m > 1)
//     * fused H_128 Walsh-Hadamard + svh/svh_zero output epilogue on device
//     * single-stream batch launcher + persistent device staging buffers

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace {

constexpr uint32_t FITQ2_FLAG_REORDER_DELTANET_24X3 = 1u << 0;
constexpr uint32_t FITQ2_FLAG_REORDER_DELTANET_12X3 = 1u << 1;
constexpr uint32_t FITQ2_FLAG_REORDER_MASK =
    FITQ2_FLAG_REORDER_DELTANET_24X3 | FITQ2_FLAG_REORDER_DELTANET_12X3;

__device__ __constant__ uint32_t K0_MUL[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
__device__ __constant__ uint32_t K1_MUL[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

__device__ __forceinline__ uint32_t fshl32(uint32_t hi, uint32_t lo, int r) {
    return (r == 0) ? hi : __funnelshift_l(lo, hi, r);
}

// Exact unsigned-byte x signed-byte -> int32 dot product (4 elements per instruction, sm_61+).
__device__ __forceinline__ int32_t dp4a_u8_s8(uint32_t u, uint32_t s, int32_t acc) {
    int32_t res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(u), "r"(s), "r"(acc));
    return res;
}

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA>
__device__ __forceinline__ void split_v4_row(const uint32_t* __restrict__ w, int f, uint32_t (&out)[4]) {
    constexpr int W_C = 2 * KS_C;
    constexpr int TOTAL_BITS = 32 * W_C;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 4 * f + i;
        int b = (t + 1) * KS_C - 32;
        if (b < 0) b += TOTAL_BITS;
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == W_C) ? 0 : (i0 + 1);
        const int r = b & 31;
        uint32_t x = fshl32(__ldg(&w[i0]), __ldg(&w[i1]), r);
        if constexpr (L_BITS < 32) {
            x &= ((1u << uint32_t(L_BITS)) - 1u);
        }
        const uint32_t a = x * K0_MUL[t & 3];
        uint32_t c = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
        if constexpr (N_NIBBLES == 3) {
            const uint32_t bw = x * K1_MUL[t & 3];
            c += (bw & 0x0F0F0F0Fu);
        } else if constexpr (N_NIBBLES == 4) {
            const uint32_t bw = x * K1_MUL[t & 3];
            c += bw - 15u * ((bw >> 4) & 0x0F0F0F0Fu);
        }
        if constexpr (F_BITS == 0) {
            out[i] = (SC == 1u) ? c : (SC * c);
        } else {
            uint32_t fv = 0u;
            if constexpr (F_BITS == 1) {
                const uint32_t wf = __ldg(&w[W_C + (t >> 3)]);
                fv = (wf >> uint32_t(t & 7)) & 0x01010101u;
            } else if constexpr (F_BITS == 2) {
                const uint32_t wf = __ldg(&w[W_C + (t >> 2)]);
                fv = (wf >> uint32_t(2 * (t & 3))) & 0x03030303u;
            } else if constexpr (F_BITS == 3) {
                const int g = t >> 3;
                const int s = t & 7;
                const uint32_t u0 = __ldg(&w[W_C + 3 * g]);
                const uint32_t u1 = __ldg(&w[W_C + 3 * g + 1]);
                const uint32_t u2 = __ldg(&w[W_C + 3 * g + 2]);
                if (s == 0) fv = u0 & 0x07070707u;
                else if (s == 1) fv = (u0 >> 3) & 0x07070707u;
                else if (s == 2) fv = u1 & 0x07070707u;
                else if (s == 3) fv = (u1 >> 3) & 0x07070707u;
                else if (s == 4) fv = u2 & 0x07070707u;
                else if (s == 5) fv = (u2 >> 3) & 0x07070707u;
                else if (s == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            } else {
                const uint32_t wf = __ldg(&w[W_C + (t >> 1)]);
                fv = (t & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
            }
            out[i] = (SC == 1u) ? (c + DELTA * fv) : (SC * c + DELTA * fv);
        }
    }
}

template <int KS, bool Q2>
__device__ __forceinline__ void trellis_v8_row(const uint32_t* __restrict__ w, int f, uint32_t (&out)[4]) {
    constexpr int TOTAL_BITS = 32 * KS;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int t = 2 * f + h;
        int b = (t + 1) * KS - 32;
        if (b < 0) b += TOTAL_BITS;
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == KS) ? 0 : (i0 + 1);
        const int r = b & 31;
        const uint32_t x = fshl32(__ldg(&w[i0]), __ldg(&w[i1]), r);
        const uint32_t a = x * K0_MUL[t & 3];
        if constexpr (Q2) {
            const uint32_t bw = x * K1_MUL[t & 3];
            out[2 * h]     = a  - 15u * ((a  >> 4) & 0x0F0F0F0Fu);
            out[2 * h + 1] = bw - 15u * ((bw >> 4) & 0x0F0F0F0Fu);
        } else {
            out[2 * h]     = a & 0x0F0F0F0Fu;
            out[2 * h + 1] = (a >> 4) & 0x0F0F0F0Fu;
        }
    }
}

template <int KS, bool TERN>
__device__ __forceinline__ void trellis_v16_row(const uint32_t* __restrict__ w, int f, uint32_t (&out)[4]) {
    constexpr int WORDS = KS / 2;
    constexpr int TOTAL_BITS = 32 * WORDS;
    int b = (f + 1) * KS - 32;
    if (b < 0) b += TOTAL_BITS;
    const int i0 = b >> 5;
    const int i1 = (i0 + 1 == WORDS) ? 0 : (i0 + 1);
    const int r = b & 31;
    const uint32_t x = fshl32(__ldg(&w[i0]), __ldg(&w[i1]), r);
    const uint32_t a = x * K0_MUL[f & 3];
    const uint32_t s = TERN ? (a - ((a >> 1) & 0x55555555u)) : a;
    out[0] = s & 0x03030303u;
    out[1] = (s >> 2) & 0x03030303u;
    out[2] = (s >> 4) & 0x03030303u;
    out[3] = (s >> 6) & 0x03030303u;
}

__device__ __forceinline__ void decode_row_u32(int code_idx, const uint32_t* __restrict__ tw, int f, uint32_t (&out)[4]) {
    switch (code_idx) {
        case 0:  trellis_v16_row<8, false>(tw, f, out); break;
        case 1:  trellis_v16_row<12, true>(tw, f, out); break;
        case 2:  trellis_v8_row<8, false>(tw, f, out); break;
        case 3:  trellis_v8_row<10, true>(tw, f, out); break;
        case 4:  trellis_v8_row<12, true>(tw, f, out); break;
        case 5:  split_v4_row<32, 7, 0, 2, 1u, 0u>(tw, f, out); break;
        case 6:  split_v4_row<32, 8, 0, 3, 1u, 0u>(tw, f, out); break;
        case 7:  split_v4_row<32, 10, 0, 3, 1u, 0u>(tw, f, out); break;
        case 8:  split_v4_row<32, 8, 1, 2, 1u, 8u>(tw, f, out); break;
        case 9:  split_v4_row<24, 6, 2, 2, 1u, 4u>(tw, f, out); break;
        case 10: split_v4_row<32, 8, 2, 3, 1u, 4u>(tw, f, out); break;
        case 11: split_v4_row<32, 10, 2, 3, 1u, 4u>(tw, f, out); break;
        case 12: split_v4_row<32, 8, 3, 3, 4u, 7u>(tw, f, out); break;
        case 13: split_v4_row<24, 6, 4, 3, 3u, 4u>(tw, f, out); break;
        case 14: split_v4_row<32, 8, 4, 4, 3u, 4u>(tw, f, out); break;
        case 15:
            out[0] = __ldg(&tw[4 * f]);
            out[1] = __ldg(&tw[4 * f + 1]);
            out[2] = __ldg(&tw[4 * f + 2]);
            out[3] = __ldg(&tw[4 * f + 3]);
            break;
        default:
            out[0] = out[1] = out[2] = out[3] = 0u;
            break;
    }
}

__device__ __forceinline__ int32_t dot16_dp4a(const uint32_t (&q)[4], uint4 a, int32_t acc) {
    acc = dp4a_u8_s8(q[0], a.x, acc);
    acc = dp4a_u8_s8(q[1], a.y, acc);
    acc = dp4a_u8_s8(q[2], a.z, acc);
    acc = dp4a_u8_s8(q[3], a.w, acc);
    return acc;
}

// Kernel 1: Exact integer raw MAC oracle.
// grid = (nt_end - nt_begin, m, 1), block = (128, 1, 1)
__global__ void fitq2_raw_mac_packed_kernel(
    const uint32_t* __restrict__ tiles,
    const uint4* __restrict__ a8_u4,
    int32_t* __restrict__ out_s32,
    int code_idx,
    int rows_n,
    int cols_k,
    int w_words,
    int nt_begin
) {
    const int nt = nt_begin + blockIdx.x;
    const int mi = blockIdx.y;
    const int f = threadIdx.x & 15;
    const int kp = threadIdx.x >> 4; // 0..7
    const int kt_total = cols_k >> 4;
    const int act_row_off = mi * kt_total;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);

    int32_t acc = 0;
    for (int kt = kp; kt < kt_total; kt += 8) {
        const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
        uint32_t q[4];
        decode_row_u32(code_idx, tw, f, q);
        acc = dot16_dp4a(q, __ldg(&a8_u4[act_row_off + kt]), acc);
    }

    __shared__ int32_t sh[8][16];
    sh[kp][f] = acc;
    __syncthreads();

    if (kp == 0) {
        int32_t tot = sh[0][f] + sh[1][f] + sh[2][f] + sh[3][f]
                    + sh[4][f] + sh[5][f] + sh[6][f] + sh[7][f];
        out_s32[size_t(mi) * size_t(rows_n) + size_t(nt * 16 + f)] = tot;
    }
}

// Kernel 2: Zero-barrier 4x8 warp-shuffle FITQ 2.0 GEMV (m == 1).
// 4 warps (128 threads) own one 16-row tile `nt`; each warp owns 4 rows x 8 K-lanes:
//   f  = (warp_id << 2) | (lane & 3)   (0..15 output rows)
//   kp = lane >> 2                     (0..7 K-tile lanes -> full SM occupancy even on small N!)
// Cross-lane reduction uses 3 __shfl_down_sync ops: ZERO shared memory, ZERO __syncthreads().
// grid = (nt_count, 1, 1), block = (128, 1, 1)
__global__ void fitq2_matmul_a8_gemv_4x8_kernel(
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
    float half_unit,
    int a8_block,
    int nt_begin
) {
    const int nt = nt_begin + blockIdx.x;
    const int warp_id = threadIdx.x >> 5;   // 0..3
    const int lane = threadIdx.x & 31;      // 0..31
    const int f = (warp_id << 2) | (lane & 3);
    const int kp = lane >> 2;               // 0..7
    const int kt_total = cols_k >> 4;
    const int kt_per_blk = a8_block >> 4;
    const int n_blocks = cols_k / a8_block;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);

    float facc = 0.0f;
    if (kt_per_blk == 8) {
        // Common A8 block=128 fast path: exactly 1 K-tile per lane per block (straight-line, zero inner loop).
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
    } else {
        for (int kb = 0; kb < n_blocks; ++kb) {
            const int kt0 = kb * kt_per_blk;
            const int kt1 = kt0 + kt_per_blk;
            int32_t raw = 0;
            for (int kt = kt0 + kp; kt < kt1; kt += 8) {
                const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
                uint32_t q[4];
                decode_row_u32(code_idx, tw, f, q);
                raw = dot16_dp4a(q, __ldg(&a8_u4[kt]), raw);
            }
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 16);
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 8);
            raw += __shfl_down_sync(0xFFFFFFFFu, raw, 4);
            if (kp == 0) {
                const int32_t sa = __ldg(&sum_a[kb]);
                const float sxb = __ldg(&sx[kb]);
                facc = fmaf(float(2 * raw - centre_x2 * sa), sxb, facc);
            }
        }
    }

    if (kp == 0) {
        const int r = nt * 16 + f;
        dst[r] = facc * (half_unit * __ldg(&srow[r]));
    }
}

// Kernel 3: Zero-barrier 4x8 warp-shuffle batched FITQ 2.0 GEMM (decodes each weight tile ONCE for up to BM rows).
// grid = (nt_count, (m + BM - 1) / BM, 1), block = (128, 1, 1)
template <int BM>
__global__ void fitq2_matmul_a8_batched_4x8_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint4* __restrict__ a8_u4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int code_idx,
    int m,
    int cols_k,
    int w_words,
    int centre_x2,
    float half_unit,
    int a8_block,
    int y_stride,
    int nt_begin
) {
    const int nt = nt_begin + blockIdx.x;
    const int m0 = blockIdx.y * BM;
    const int mc = min(BM, m - m0);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int f = (warp_id << 2) | (lane & 3);
    const int kp = lane >> 2; // 0..7
    const int kt_total = cols_k >> 4;
    const int kt_per_blk = a8_block >> 4;
    const int n_blocks = cols_k / a8_block;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);

    float facc[BM];
    #pragma unroll
    for (int bi = 0; bi < BM; ++bi) facc[bi] = 0.0f;

    for (int kb = 0; kb < n_blocks; ++kb) {
        const int kt0 = kb * kt_per_blk;
        const int kt1 = kt0 + kt_per_blk;
        int32_t raw[BM];
        #pragma unroll
        for (int bi = 0; bi < BM; ++bi) raw[bi] = 0;

        for (int kt = kt0 + kp; kt < kt1; kt += 8) {
            const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
            uint32_t q[4];
            decode_row_u32(code_idx, tw, f, q);
            #pragma unroll
            for (int bi = 0; bi < BM; ++bi) {
                if (bi < mc) {
                    const uint4 a = __ldg(&a8_u4[size_t(m0 + bi) * size_t(kt_total) + size_t(kt)]);
                    raw[bi] = dot16_dp4a(q, a, raw[bi]);
                }
            }
        }
        #pragma unroll
        for (int bi = 0; bi < BM; ++bi) {
            raw[bi] += __shfl_down_sync(0xFFFFFFFFu, raw[bi], 16);
            raw[bi] += __shfl_down_sync(0xFFFFFFFFu, raw[bi], 8);
            raw[bi] += __shfl_down_sync(0xFFFFFFFFu, raw[bi], 4);
            if (kp == 0 && bi < mc) {
                const int blk_idx = (m0 + bi) * n_blocks + kb;
                const int32_t sa = __ldg(&sum_a[blk_idx]);
                const float sxb = __ldg(&sx[blk_idx]);
                facc[bi] = fmaf(float(2 * raw[bi] - centre_x2 * sa), sxb, facc[bi]);
            }
        }
    }

    if (kp == 0) {
        const int r = nt * 16 + f;
        const float sc = half_unit * __ldg(&srow[r]);
        #pragma unroll
        for (int bi = 0; bi < BM; ++bi) {
            if (bi < mc) {
                dst[size_t(m0 + bi) * size_t(y_stride) + size_t(r)] = facc[bi] * sc;
            }
        }
    }
}

// Kernel 4: Exact H_128 Walsh-Hadamard + svh/svh_zero output epilogue.
// grid = (n_h128_blocks, m, 1), block = (128, 1, 1)
__global__ void fitq2_epilogue_h128_kernel(
    float* __restrict__ dst,
    const uint32_t* __restrict__ svh_bits,
    const uint32_t* __restrict__ svh_zero,
    int y_stride,
    int r0,
    int rot_out
) {
    const int mi = blockIdx.y;
    const int grp = blockIdx.x;
    const int tid = threadIdx.x;
    const int col = r0 + grp * 128 + tid;
    const size_t idx = size_t(mi) * size_t(y_stride) + size_t(col);

    __shared__ float s[128];
    s[tid] = dst[idx];
    __syncthreads();

    if (rot_out == 128) {
        for (int h = 1; h < 128; h <<= 1) {
            const int partner = tid ^ h;
            const float a = s[tid];
            const float b = s[partner];
            __syncthreads();
            s[tid] = (tid < partner) ? (a + b) : (b - a);
            __syncthreads();
        }
        const float inv = 0.08838834764831843f; // 1.0f / sqrtf(128.0f)
        s[tid] *= inv;
    }

    float v = s[tid];
    const int w_idx = col >> 5;
    const uint32_t bit = 1u << uint32_t(col & 31);
    if (svh_zero != nullptr && (__ldg(&svh_zero[w_idx]) & bit) != 0u) {
        v = 0.0f;
    } else if (svh_bits != nullptr && (__ldg(&svh_bits[w_idx]) & bit) != 0u) {
        v = -v;
    }
    dst[idx] = v;
}

struct CudaSlab {
    uint32_t* d_tiles = nullptr;
    float* d_srow = nullptr;
    uint32_t* d_svh_bits = nullptr;
    uint32_t* d_svh_zero = nullptr;
    size_t bytes = 0;
};

struct CudaBatchJob {
    void* handle;
    int32_t code_idx;
    int32_t rows_n;
    int32_t cols_k;
    int32_t words_per_tile;
    int32_t centre_x2;
    float unit;
    int32_t rot_out;
    uint32_t flags;
    int32_t m;
    int32_t a8_block;
    const int8_t* a8_linear;
    const float* sx;
    const int32_t* sum_a;
    float* dst;
    int32_t y_stride;
};

struct ScratchBuf {
    uint8_t* ptr = nullptr;
    size_t cap = 0;

    bool ensure(size_t need, char* err_buf, int err_cap) {
        if (need <= cap) return true;
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        cap = 0;
        const size_t alloc = std::max(need, size_t(1) << 20);
        cudaError_t e = cudaMalloc(&ptr, alloc);
        if (e != cudaSuccess) {
            if (err_buf && err_cap > 0) {
                std::snprintf(err_buf, err_cap, "cudaMalloc(%zu) failed: %s", alloc, cudaGetErrorString(e));
            }
            return false;
        }
        cap = alloc;
        return true;
    }
};

struct CudaCtx {
    std::mutex mu;
    bool inited = false;
    int dev_id = -1;
    cudaStream_t stream = nullptr;
    ScratchBuf d_a8;
    ScratchBuf d_sx;
    ScratchBuf d_sum_a;
    ScratchBuf d_dst;
    uint64_t launches = 0;
    uint64_t syncs = 0;
    uint64_t bytes_read = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
};

CudaCtx g_ctx;

void set_err(char* err_buf, int err_cap, const char* msg) {
    if (err_buf && err_cap > 0) {
        std::snprintf(err_buf, err_cap, "%s", msg);
    }
}

void set_cuda_err(char* err_buf, int err_cap, const char* what, cudaError_t e) {
    if (err_buf && err_cap > 0) {
        std::snprintf(err_buf, err_cap, "%s: %s", what, cudaGetErrorString(e));
    }
}

bool ensure_init_locked(int req_dev, char* err_buf, int err_cap) {
    if (g_ctx.inited) return true;
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess || count <= 0) {
        set_cuda_err(err_buf, err_cap, "cudaGetDeviceCount failed", e);
        return false;
    }
    int dev = (req_dev >= 0 && req_dev < count) ? req_dev : 0;
    e = cudaSetDevice(dev);
    if (e != cudaSuccess) {
        set_cuda_err(err_buf, err_cap, "cudaSetDevice failed", e);
        return false;
    }
    e = cudaStreamCreateWithFlags(&g_ctx.stream, cudaStreamNonBlocking);
    if (e != cudaSuccess) {
        set_cuda_err(err_buf, err_cap, "cudaStreamCreateWithFlags failed", e);
        return false;
    }
    g_ctx.dev_id = dev;
    g_ctx.inited = true;
    return true;
}

bool run_one_locked(
    const CudaSlab* slab,
    int code_idx,
    int rows_n,
    int cols_k,
    int w_words,
    int centre_x2,
    float unit,
    int rot_out,
    uint32_t flags,
    int m,
    int a8_block,
    const int8_t* h_a8,
    const float* h_sx,
    const int32_t* h_sum_a,
    float* h_dst,
    int y_stride,
    int nt_begin,
    int nt_end,
    int* out_did_epilogue,
    char* err_buf,
    int err_cap
) {
    const int nt_count = nt_end - nt_begin;
    const int n_blocks = cols_k / a8_block;
    const size_t a8_bytes = size_t(m) * size_t(cols_k);
    const size_t sx_bytes = size_t(m) * size_t(n_blocks) * sizeof(float);
    const size_t sa_bytes = size_t(m) * size_t(n_blocks) * sizeof(int32_t);
    const size_t dst_bytes = size_t(m) * size_t(y_stride) * sizeof(float);

    if (!g_ctx.d_a8.ensure(a8_bytes, err_buf, err_cap)) return false;
    if (!g_ctx.d_sx.ensure(sx_bytes, err_buf, err_cap)) return false;
    if (!g_ctx.d_sum_a.ensure(sa_bytes, err_buf, err_cap)) return false;
    if (!g_ctx.d_dst.ensure(dst_bytes, err_buf, err_cap)) return false;

    cudaError_t e = cudaMemcpyAsync(g_ctx.d_a8.ptr, h_a8, a8_bytes, cudaMemcpyHostToDevice, g_ctx.stream);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaMemcpyAsync(a8)", e); return false; }
    e = cudaMemcpyAsync(g_ctx.d_sx.ptr, h_sx, sx_bytes, cudaMemcpyHostToDevice, g_ctx.stream);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaMemcpyAsync(sx)", e); return false; }
    e = cudaMemcpyAsync(g_ctx.d_sum_a.ptr, h_sum_a, sa_bytes, cudaMemcpyHostToDevice, g_ctx.stream);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaMemcpyAsync(sum_a)", e); return false; }
    g_ctx.h2d_bytes += a8_bytes + sx_bytes + sa_bytes;

    const float half_unit = 0.5f * unit;
    if (m == 1) {
        dim3 grid(nt_count, 1, 1);
        dim3 block(128, 1, 1);
        fitq2_matmul_a8_gemv_4x8_kernel<<<grid, block, 0, g_ctx.stream>>>(
            slab->d_tiles,
            slab->d_srow,
            reinterpret_cast<const uint4*>(g_ctx.d_a8.ptr),
            reinterpret_cast<const float*>(g_ctx.d_sx.ptr),
            reinterpret_cast<const int32_t*>(g_ctx.d_sum_a.ptr),
            reinterpret_cast<float*>(g_ctx.d_dst.ptr),
            code_idx,
            cols_k,
            w_words,
            centre_x2,
            half_unit,
            a8_block,
            nt_begin
        );
    } else if (m <= 4) {
        dim3 grid(nt_count, (m + 3) / 4, 1);
        dim3 block(128, 1, 1);
        fitq2_matmul_a8_batched_4x8_kernel<4><<<grid, block, 0, g_ctx.stream>>>(
            slab->d_tiles,
            slab->d_srow,
            reinterpret_cast<const uint4*>(g_ctx.d_a8.ptr),
            reinterpret_cast<const float*>(g_ctx.d_sx.ptr),
            reinterpret_cast<const int32_t*>(g_ctx.d_sum_a.ptr),
            reinterpret_cast<float*>(g_ctx.d_dst.ptr),
            code_idx,
            m,
            cols_k,
            w_words,
            centre_x2,
            half_unit,
            a8_block,
            y_stride,
            nt_begin
        );
    } else if (m <= 8) {
        dim3 grid(nt_count, (m + 7) / 8, 1);
        dim3 block(128, 1, 1);
        fitq2_matmul_a8_batched_4x8_kernel<8><<<grid, block, 0, g_ctx.stream>>>(
            slab->d_tiles,
            slab->d_srow,
            reinterpret_cast<const uint4*>(g_ctx.d_a8.ptr),
            reinterpret_cast<const float*>(g_ctx.d_sx.ptr),
            reinterpret_cast<const int32_t*>(g_ctx.d_sum_a.ptr),
            reinterpret_cast<float*>(g_ctx.d_dst.ptr),
            code_idx,
            m,
            cols_k,
            w_words,
            centre_x2,
            half_unit,
            a8_block,
            y_stride,
            nt_begin
        );
    } else {
        dim3 grid(nt_count, (m + 15) / 16, 1);
        dim3 block(128, 1, 1);
        fitq2_matmul_a8_batched_4x8_kernel<16><<<grid, block, 0, g_ctx.stream>>>(
            slab->d_tiles,
            slab->d_srow,
            reinterpret_cast<const uint4*>(g_ctx.d_a8.ptr),
            reinterpret_cast<const float*>(g_ctx.d_sx.ptr),
            reinterpret_cast<const int32_t*>(g_ctx.d_sum_a.ptr),
            reinterpret_cast<float*>(g_ctx.d_dst.ptr),
            code_idx,
            m,
            cols_k,
            w_words,
            centre_x2,
            half_unit,
            a8_block,
            y_stride,
            nt_begin
        );
    }
    e = cudaGetLastError();
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "fitq2_matmul_a8 launch", e); return false; }
    g_ctx.launches += 1;
    g_ctx.bytes_read += size_t(nt_count) * size_t(cols_k >> 4) * size_t(w_words) * sizeof(uint32_t);

    const bool full_rows = (nt_begin == 0 && nt_end * 16 == rows_n);
    const bool aligned_128 = ((nt_begin & 7) == 0) && ((nt_count & 7) == 0);
    const bool can_gpu_epilogue =
        (rot_out == 128 && aligned_128) && !(full_rows && (flags & FITQ2_FLAG_REORDER_MASK) != 0);
    int did_epilogue = 0;
    if (can_gpu_epilogue) {
        dim3 egrid(nt_count >> 3, m, 1);
        dim3 eblock(128, 1, 1);
        fitq2_epilogue_h128_kernel<<<egrid, eblock, 0, g_ctx.stream>>>(
            reinterpret_cast<float*>(g_ctx.d_dst.ptr),
            slab->d_svh_bits,
            slab->d_svh_zero,
            y_stride,
            nt_begin * 16,
            rot_out
        );
        e = cudaGetLastError();
        if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "fitq2_epilogue_h128 launch", e); return false; }
        g_ctx.launches += 1;
        did_epilogue = 1;
    }

    // Copy only written rows [nt_begin*16 .. nt_end*16) back so we never clobber caller's sentinel/stride padding.
    const int r0 = nt_begin * 16;
    const size_t row_bytes = size_t(nt_count) * 16 * sizeof(float);
    const size_t pitch_bytes = size_t(y_stride) * sizeof(float);
    if (r0 == 0 && y_stride == nt_count * 16) {
        e = cudaMemcpyAsync(h_dst, g_ctx.d_dst.ptr, dst_bytes, cudaMemcpyDeviceToHost, g_ctx.stream);
    } else {
        e = cudaMemcpy2DAsync(
            h_dst + r0,
            pitch_bytes,
            reinterpret_cast<const float*>(g_ctx.d_dst.ptr) + r0,
            pitch_bytes,
            row_bytes,
            m,
            cudaMemcpyDeviceToHost,
            g_ctx.stream
        );
    }
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaMemcpyAsync(dst)", e); return false; }
    g_ctx.d2h_bytes += row_bytes * size_t(m);
    if (out_did_epilogue) *out_did_epilogue = did_epilogue;
    return true;
}

} // namespace

extern "C" {

int misfit_fitq2_cuda_init(
    int req_dev,
    int32_t* out_dev_id,
    char* out_name,
    int name_cap,
    int32_t* out_major,
    int32_t* out_minor,
    uint64_t* out_total_mem,
    uint64_t* out_free_mem,
    char* err_buf,
    int err_cap
) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    if (!ensure_init_locked(req_dev, err_buf, err_cap)) return -1;
    cudaDeviceProp prop{};
    cudaError_t e = cudaGetDeviceProperties(&prop, g_ctx.dev_id);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaGetDeviceProperties", e); return -1; }
    size_t free_b = 0, total_b = 0;
    e = cudaMemGetInfo(&free_b, &total_b);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaMemGetInfo", e); return -1; }
    if (out_dev_id) *out_dev_id = g_ctx.dev_id;
    if (out_name && name_cap > 0) std::snprintf(out_name, name_cap, "%s", prop.name);
    if (out_major) *out_major = prop.major;
    if (out_minor) *out_minor = prop.minor;
    if (out_total_mem) *out_total_mem = uint64_t(total_b);
    if (out_free_mem) *out_free_mem = uint64_t(free_b);
    return 0;
}

int misfit_fitq2_cuda_upload_slab(
    const uint32_t* tiles,
    size_t tiles_bytes,
    const float* srow,
    size_t rows_n,
    const uint32_t* svh_bits,
    const uint32_t* svh_zero,
    size_t svh_words,
    void** out_handle,
    char* err_buf,
    int err_cap
) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    if (!ensure_init_locked(-1, err_buf, err_cap)) return -1;
    if (!tiles || !srow || !out_handle) {
        set_err(err_buf, err_cap, "upload_slab: null argument");
        return -1;
    }
    auto* slab = new CudaSlab();
    const size_t srow_bytes = rows_n * sizeof(float);
    const size_t mask_bytes = svh_words * sizeof(uint32_t);
    cudaError_t e = cudaMalloc(&slab->d_tiles, tiles_bytes);
    if (e != cudaSuccess) { delete slab; set_cuda_err(err_buf, err_cap, "cudaMalloc(tiles)", e); return -1; }
    e = cudaMemcpy(slab->d_tiles, tiles, tiles_bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { cudaFree(slab->d_tiles); delete slab; set_cuda_err(err_buf, err_cap, "cudaMemcpy(tiles)", e); return -1; }
    slab->bytes += tiles_bytes;

    e = cudaMalloc(&slab->d_srow, srow_bytes);
    if (e != cudaSuccess) { cudaFree(slab->d_tiles); delete slab; set_cuda_err(err_buf, err_cap, "cudaMalloc(srow)", e); return -1; }
    e = cudaMemcpy(slab->d_srow, srow, srow_bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) { cudaFree(slab->d_srow); cudaFree(slab->d_tiles); delete slab; set_cuda_err(err_buf, err_cap, "cudaMemcpy(srow)", e); return -1; }
    slab->bytes += srow_bytes;

    if (svh_bits && svh_words > 0) {
        e = cudaMalloc(&slab->d_svh_bits, mask_bytes);
        if (e != cudaSuccess) { cudaFree(slab->d_srow); cudaFree(slab->d_tiles); delete slab; set_cuda_err(err_buf, err_cap, "cudaMalloc(svh_bits)", e); return -1; }
        e = cudaMemcpy(slab->d_svh_bits, svh_bits, mask_bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) { cudaFree(slab->d_svh_bits); cudaFree(slab->d_srow); cudaFree(slab->d_tiles); delete slab; set_cuda_err(err_buf, err_cap, "cudaMemcpy(svh_bits)", e); return -1; }
        slab->bytes += mask_bytes;
    }
    if (svh_zero && svh_words > 0) {
        e = cudaMalloc(&slab->d_svh_zero, mask_bytes);
        if (e != cudaSuccess) {
            if (slab->d_svh_bits) cudaFree(slab->d_svh_bits);
            cudaFree(slab->d_srow); cudaFree(slab->d_tiles); delete slab;
            set_cuda_err(err_buf, err_cap, "cudaMalloc(svh_zero)", e);
            return -1;
        }
        e = cudaMemcpy(slab->d_svh_zero, svh_zero, mask_bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            cudaFree(slab->d_svh_zero);
            if (slab->d_svh_bits) cudaFree(slab->d_svh_bits);
            cudaFree(slab->d_srow); cudaFree(slab->d_tiles); delete slab;
            set_cuda_err(err_buf, err_cap, "cudaMemcpy(svh_zero)", e);
            return -1;
        }
        slab->bytes += mask_bytes;
    }
    *out_handle = slab;
    return 0;
}

void misfit_fitq2_cuda_free_slab(void* handle) {
    if (!handle) return;
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    auto* slab = static_cast<CudaSlab*>(handle);
    if (g_ctx.inited) cudaStreamSynchronize(g_ctx.stream);
    if (slab->d_svh_zero) cudaFree(slab->d_svh_zero);
    if (slab->d_svh_bits) cudaFree(slab->d_svh_bits);
    if (slab->d_srow) cudaFree(slab->d_srow);
    if (slab->d_tiles) cudaFree(slab->d_tiles);
    delete slab;
}

int misfit_fitq2_cuda_raw_mac_s32(
    void* handle,
    int32_t code_idx,
    int32_t rows_n,
    int32_t cols_k,
    int32_t words_per_tile,
    int32_t m,
    const int8_t* a8_linear,
    int32_t* out_s32,
    char* err_buf,
    int err_cap
) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    if (!ensure_init_locked(-1, err_buf, err_cap)) return -1;
    auto* slab = static_cast<CudaSlab*>(handle);
    const size_t a8_bytes = size_t(m) * size_t(cols_k);
    const size_t out_bytes = size_t(m) * size_t(rows_n) * sizeof(int32_t);
    if (!g_ctx.d_a8.ensure(a8_bytes, err_buf, err_cap)) return -1;
    if (!g_ctx.d_dst.ensure(out_bytes, err_buf, err_cap)) return -1;

    cudaError_t e = cudaMemcpyAsync(g_ctx.d_a8.ptr, a8_linear, a8_bytes, cudaMemcpyHostToDevice, g_ctx.stream);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaMemcpyAsync(a8)", e); return -1; }

    dim3 grid(rows_n >> 4, m, 1);
    dim3 block(128, 1, 1);
    fitq2_raw_mac_packed_kernel<<<grid, block, 0, g_ctx.stream>>>(
        slab->d_tiles,
        reinterpret_cast<const uint4*>(g_ctx.d_a8.ptr),
        reinterpret_cast<int32_t*>(g_ctx.d_dst.ptr),
        code_idx,
        rows_n,
        cols_k,
        words_per_tile,
        0
    );
    e = cudaGetLastError();
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "raw_mac launch", e); return -1; }
    e = cudaMemcpyAsync(out_s32, g_ctx.d_dst.ptr, out_bytes, cudaMemcpyDeviceToHost, g_ctx.stream);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaMemcpyAsync(out_s32)", e); return -1; }
    e = cudaStreamSynchronize(g_ctx.stream);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaStreamSynchronize", e); return -1; }
    g_ctx.launches += 1;
    g_ctx.syncs += 1;
    return 0;
}

int misfit_fitq2_cuda_matmul_range(
    void* handle,
    int32_t code_idx,
    int32_t rows_n,
    int32_t cols_k,
    int32_t words_per_tile,
    int32_t centre_x2,
    float unit,
    int32_t rot_out,
    uint32_t flags,
    int32_t m,
    int32_t a8_block,
    const int8_t* a8_linear,
    const float* sx,
    const int32_t* sum_a,
    float* dst,
    int32_t y_stride,
    int32_t nt_begin,
    int32_t nt_end,
    int32_t* out_did_epilogue,
    char* err_buf,
    int err_cap
) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    if (!ensure_init_locked(-1, err_buf, err_cap)) return -1;
    if (!handle || !a8_linear || !sx || !sum_a || !dst) {
        set_err(err_buf, err_cap, "matmul_range: null argument");
        return -1;
    }
    auto* slab = static_cast<CudaSlab*>(handle);
    if (!run_one_locked(
            slab, code_idx, rows_n, cols_k, words_per_tile, centre_x2, unit, rot_out, flags,
            m, a8_block, a8_linear, sx, sum_a, dst, y_stride, nt_begin, nt_end, out_did_epilogue,
            err_buf, err_cap)) {
        return -1;
    }
    cudaError_t e = cudaStreamSynchronize(g_ctx.stream);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaStreamSynchronize", e); return -1; }
    g_ctx.syncs += 1;
    return 0;
}

int misfit_fitq2_cuda_matmul_batch(
    const CudaBatchJob* jobs,
    int32_t n_jobs,
    int32_t* out_did_epilogue,
    char* err_buf,
    int err_cap
) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    if (!ensure_init_locked(-1, err_buf, err_cap)) return -1;
    for (int32_t i = 0; i < n_jobs; ++i) {
        const auto& j = jobs[i];
        auto* slab = static_cast<CudaSlab*>(j.handle);
        int did = 0;
        if (!run_one_locked(
                slab, j.code_idx, j.rows_n, j.cols_k, j.words_per_tile, j.centre_x2, j.unit, j.rot_out, j.flags,
                j.m, j.a8_block, j.a8_linear, j.sx, j.sum_a, j.dst, j.y_stride, 0, j.rows_n >> 4, &did,
                err_buf, err_cap)) {
            return -1;
        }
        if (out_did_epilogue) out_did_epilogue[i] = did;
    }
    cudaError_t e = cudaStreamSynchronize(g_ctx.stream);
    if (e != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaStreamSynchronize(batch)", e); return -1; }
    g_ctx.syncs += 1;
    return 0;
}

void misfit_fitq2_cuda_stats(
    uint64_t* out_launches,
    uint64_t* out_syncs,
    uint64_t* out_bytes_read,
    uint64_t* out_h2d_bytes,
    uint64_t* out_d2h_bytes
) {
    std::lock_guard<std::mutex> lk(g_ctx.mu);
    if (out_launches) *out_launches = g_ctx.launches;
    if (out_syncs) *out_syncs = g_ctx.syncs;
    if (out_bytes_read) *out_bytes_read = g_ctx.bytes_read;
    if (out_h2d_bytes) *out_h2d_bytes = g_ctx.h2d_bytes;
    if (out_d2h_bytes) *out_d2h_bytes = g_ctx.d2h_bytes;
}

} // extern "C"
