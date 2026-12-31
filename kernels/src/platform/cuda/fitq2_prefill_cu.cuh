// fitq2_prefill_cu.cuh — High-throughput sm_120 prefill GEMM via FITQ2->int8 coalesced dequant
// + runtime-loaded cublasLt INT8 IMMA (s8xs8->s32, 170-186 TOP/s on RTX 5060 Ti) + fused H_128/GeGLU epilogues.
// Zero link-time dependency on libcublasLt: falls back cleanly to gemma_fitq2_mma_t_kernel if unavailable
// or disabled via MISFIT_CUDA_CUBLASLT=0.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unordered_map>

#include "fitq2_decode.cuh"

namespace fitq2_prefill_cu {

// ─── Minimal runtime-loaded cublasLt ABI (no headers/link lib needed) ──────

using cublasLtHandle_t = void*;
using cublasLtMatmulDesc_t = void*;
using cublasLtMatrixLayout_t = void*;
using cublasLtMatmulPreference_t = void*;

struct LtAlgo { uint64_t data[8]; };
struct LtHeurResult {
    LtAlgo algo;
    size_t workspaceSize;
    int state;
    float wavesCount;
    int reserved[4];
};

constexpr int LT_CUDA_R_8I = 3;
constexpr int LT_CUDA_R_32I = 10;
constexpr int LT_COMPUTE_32I = 72;
constexpr int LT_DESC_TRANSA = 3;
constexpr int LT_DESC_TRANSB = 4;
constexpr int LT_PREF_MAX_WS = 1;
constexpr int LT_OP_N = 0;
constexpr int LT_OP_T = 1;
constexpr size_t LT_WS_BYTES = 32ull * 1024ull * 1024ull;

struct ShapeKey {
    int m, n, k;
    bool operator==(const ShapeKey& o) const { return m == o.m && n == o.n && k == o.k; }
};
struct ShapeKeyHash {
    size_t operator()(const ShapeKey& s) const {
        return (size_t(s.m) * 1315423911u) ^ (size_t(s.n) * 2654435761u) ^ size_t(s.k);
    }
};

struct CublasLtCtx {
    void* lib = nullptr;
    cublasLtHandle_t handle = nullptr;
    void* d_ws = nullptr;
    bool available = false;

    int (*fnCreate)(cublasLtHandle_t*) = nullptr;
    int (*fnDestroy)(cublasLtHandle_t) = nullptr;
    int (*fnDescCreate)(cublasLtMatmulDesc_t*, int, int) = nullptr;
    int (*fnDescDestroy)(cublasLtMatmulDesc_t) = nullptr;
    int (*fnDescSet)(cublasLtMatmulDesc_t, int, const void*, size_t) = nullptr;
    int (*fnLayoutCreate)(cublasLtMatrixLayout_t*, int, uint64_t, uint64_t, int64_t) = nullptr;
    int (*fnLayoutDestroy)(cublasLtMatrixLayout_t) = nullptr;
    int (*fnPrefCreate)(cublasLtMatmulPreference_t*) = nullptr;
    int (*fnPrefDestroy)(cublasLtMatmulPreference_t) = nullptr;
    int (*fnPrefSet)(cublasLtMatmulPreference_t, int, const void*, size_t) = nullptr;
    int (*fnGetHeur)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t,
                     cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                     cublasLtMatmulPreference_t, int, LtHeurResult*, int*) = nullptr;
    int (*fnMatmul)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*,
                    cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*,
                    const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t,
                    const void*, void*, size_t, cudaStream_t) = nullptr;

    std::unordered_map<ShapeKey, LtHeurResult, ShapeKeyHash> algo_cache;

    bool init() {
        const char* env = std::getenv("MISFIT_CUDA_CUBLASLT");
        if (env && env[0] == '0') return false;
        const char* paths[] = {
            "libcublasLt.so.13",
            "libcublasLt.so.12",
            "libcublasLt.so",
            "/usr/local/cuda-12.9/lib64/libcublasLt.so.12",
            "/usr/local/cuda/lib64/libcublasLt.so",
            "/usr/lib/x86_64-linux-gnu/libcublasLt.so.12",
            "/usr/lib/aarch64-linux-gnu/libcublasLt.so.12",
        };
        const char* loaded_from = nullptr;
        for (const char* p : paths) {
            lib = dlopen(p, RTLD_LAZY);
            if (lib) { loaded_from = p; break; }
        }
        if (!lib) return false;
        fnCreate = reinterpret_cast<decltype(fnCreate)>(dlsym(lib, "cublasLtCreate"));
        fnDestroy = reinterpret_cast<decltype(fnDestroy)>(dlsym(lib, "cublasLtDestroy"));
        fnDescCreate = reinterpret_cast<decltype(fnDescCreate)>(dlsym(lib, "cublasLtMatmulDescCreate"));
        fnDescDestroy = reinterpret_cast<decltype(fnDescDestroy)>(dlsym(lib, "cublasLtMatmulDescDestroy"));
        fnDescSet = reinterpret_cast<decltype(fnDescSet)>(dlsym(lib, "cublasLtMatmulDescSetAttribute"));
        fnLayoutCreate = reinterpret_cast<decltype(fnLayoutCreate)>(dlsym(lib, "cublasLtMatrixLayoutCreate"));
        fnLayoutDestroy = reinterpret_cast<decltype(fnLayoutDestroy)>(dlsym(lib, "cublasLtMatrixLayoutDestroy"));
        fnPrefCreate = reinterpret_cast<decltype(fnPrefCreate)>(dlsym(lib, "cublasLtMatmulPreferenceCreate"));
        fnPrefDestroy = reinterpret_cast<decltype(fnPrefDestroy)>(dlsym(lib, "cublasLtMatmulPreferenceDestroy"));
        fnPrefSet = reinterpret_cast<decltype(fnPrefSet)>(dlsym(lib, "cublasLtMatmulPreferenceSetAttribute"));
        fnGetHeur = reinterpret_cast<decltype(fnGetHeur)>(dlsym(lib, "cublasLtMatmulAlgoGetHeuristic"));
        fnMatmul = reinterpret_cast<decltype(fnMatmul)>(dlsym(lib, "cublasLtMatmul"));
        if (!fnCreate || !fnDescCreate || !fnDescSet || !fnLayoutCreate || !fnPrefCreate ||
            !fnPrefSet || !fnGetHeur || !fnMatmul) {
            dlclose(lib); lib = nullptr; return false;
        }
        if (fnCreate(&handle) != 0 || !handle) {
            dlclose(lib); lib = nullptr; return false;
        }
        if (cudaMalloc(&d_ws, LT_WS_BYTES) != cudaSuccess) {
            d_ws = nullptr;
            if (fnDestroy) fnDestroy(handle);
            handle = nullptr;
            dlclose(lib); lib = nullptr;
            return false;
        }
        available = true;
        std::fprintf(stderr, "gemma-cuda: cublasLt INT8 IMMA enabled (%s)\n", loaded_from);
        return true;
    }

    void destroy() {
        algo_cache.clear();
        if (d_ws) { cudaFree(d_ws); d_ws = nullptr; }
        if (handle && fnDestroy) { fnDestroy(handle); handle = nullptr; }
        if (lib) { dlclose(lib); lib = nullptr; }
        available = false;
    }

    // Computes C_i32[m, n] (row-major) = W_s8[n, k] @ A_s8[m, k]^T
    bool gemm_s8(const int8_t* d_w_s8, const int8_t* d_a_s8, int32_t* d_c32,
                 int m, int n, int k, cudaStream_t stream) {
        if (!available) return false;
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        if (fnDescCreate(&desc, LT_COMPUTE_32I, LT_CUDA_R_32I) != 0) return false;
        int ta = LT_OP_T, tb = LT_OP_N;
        fnDescSet(desc, LT_DESC_TRANSA, &ta, sizeof(ta));
        fnDescSet(desc, LT_DESC_TRANSB, &tb, sizeof(tb));
        fnLayoutCreate(&lA, LT_CUDA_R_8I, uint64_t(k), uint64_t(n), int64_t(k));
        fnLayoutCreate(&lB, LT_CUDA_R_8I, uint64_t(k), uint64_t(m), int64_t(k));
        fnLayoutCreate(&lC, LT_CUDA_R_32I, uint64_t(n), uint64_t(m), int64_t(n));

        ShapeKey key{ m, n, k };
        auto it = algo_cache.find(key);
        if (it == algo_cache.end()) {
            cublasLtMatmulPreference_t pref = nullptr;
            fnPrefCreate(&pref);
            size_t ws = LT_WS_BYTES;
            fnPrefSet(pref, LT_PREF_MAX_WS, &ws, sizeof(ws));
            LtHeurResult h[8];
            int ret = 0;
            int st = fnGetHeur(handle, desc, lA, lB, lC, lC, pref, 8, h, &ret);
            fnPrefDestroy(pref);
            if (st != 0 || ret <= 0) {
                fnLayoutDestroy(lA); fnLayoutDestroy(lB); fnLayoutDestroy(lC);
                fnDescDestroy(desc);
                return false;
            }
            // Pick fastest working algo among returned candidates (cached once per shape!)
            int32_t alpha = 1, beta = 0;
            float best_ms = 1e30f;
            int best_i = -1;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            for (int i = 0; i < ret; ++i) {
                if (fnMatmul(handle, desc, &alpha, d_w_s8, lA, d_a_s8, lB, &beta,
                             d_c32, lC, d_c32, lC, &h[i].algo, d_ws, h[i].workspaceSize, stream) != 0) {
                    continue;
                }
                cudaEventRecord(e0, stream);
                fnMatmul(handle, desc, &alpha, d_w_s8, lA, d_a_s8, lB, &beta,
                         d_c32, lC, d_c32, lC, &h[i].algo, d_ws, h[i].workspaceSize, stream);
                cudaEventRecord(e1, stream);
                cudaEventSynchronize(e1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_i = i; }
            }
            cudaEventDestroy(e0); cudaEventDestroy(e1);
            if (best_i < 0) {
                fnLayoutDestroy(lA); fnLayoutDestroy(lB); fnLayoutDestroy(lC);
                fnDescDestroy(desc);
                return false;
            }
            it = algo_cache.emplace(key, h[best_i]).first;
        }
        int32_t alpha = 1, beta = 0;
        int st = fnMatmul(handle, desc, &alpha, d_w_s8, lA, d_a_s8, lB, &beta,
                          d_c32, lC, d_c32, lC, &it->second.algo, d_ws, it->second.workspaceSize, stream);
        fnLayoutDestroy(lA); fnLayoutDestroy(lB); fnLayoutDestroy(lC);
        fnDescDestroy(desc);
        return st == 0;
    }
};

// ─── Coalesced FITQ2 -> int8_t (W_u8 - 128 via XOR 0x80) dequantizer ──────

template <int CODE_IDX, int W_WORDS>
__global__ void fitq2_deq_s8_coal_kernel(
    const uint32_t* __restrict__ tiles,
    uint4* __restrict__ dst_u4,
    int rows_n,
    int kt_total
) {
    const int kt = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (kt >= kt_total || r >= rows_n) return;
    const int nt = r >> 4;
    const int f = r & 15;
    const uint32_t* tw = tiles + (size_t(nt) * size_t(kt_total) + size_t(kt)) * size_t(W_WORDS);
    uint32_t q[4];
    fitq2_cu::decode_row_u32_t<CODE_IDX>(tw, f, q);
    dst_u4[size_t(r) * size_t(kt_total) + size_t(kt)] = make_uint4(
        q[0] ^ 0x80808080u, q[1] ^ 0x80808080u, q[2] ^ 0x80808080u, q[3] ^ 0x80808080u
    );
}

__global__ void fitq2_deq_s8_gen_kernel(
    const uint32_t* __restrict__ tiles,
    uint4* __restrict__ dst_u4,
    int code_idx,
    int w_words,
    int rows_n,
    int kt_total
) {
    const int kt = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (kt >= kt_total || r >= rows_n) return;
    const int nt = r >> 4;
    const int f = r & 15;
    const uint32_t* tw = tiles + (size_t(nt) * size_t(kt_total) + size_t(kt)) * size_t(w_words);
    uint32_t q[4];
    fitq2_cu::decode_row_u32(code_idx, tw, f, q);
    dst_u4[size_t(r) * size_t(kt_total) + size_t(kt)] = make_uint4(
        q[0] ^ 0x80808080u, q[1] ^ 0x80808080u, q[2] ^ 0x80808080u, q[3] ^ 0x80808080u
    );
}

inline void launch_deq_s8(const uint32_t* d_tiles, int8_t* d_w_s8, int code_idx, int w_words,
                          int rows_n, int cols_k, cudaStream_t stream) {
    const int kt_total = cols_k >> 4;
    const dim3 block(64, 1, 1);
    const dim3 grid((kt_total + 63) >> 6, rows_n, 1);
    auto* dst = reinterpret_cast<uint4*>(d_w_s8);
    switch (code_idx) {
        case 6:  fitq2_deq_s8_coal_kernel<6, 16><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        case 7:  fitq2_deq_s8_coal_kernel<7, 20><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        case 8:  fitq2_deq_s8_coal_kernel<8, 24><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        case 9:  fitq2_deq_s8_coal_kernel<9, 28><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        case 10: fitq2_deq_s8_coal_kernel<10, 32><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        case 11: fitq2_deq_s8_coal_kernel<11, 36><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        case 12: fitq2_deq_s8_coal_kernel<12, 40><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        case 13: fitq2_deq_s8_coal_kernel<13, 44><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        case 14: fitq2_deq_s8_coal_kernel<14, 48><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        case 15: fitq2_deq_s8_coal_kernel<15, 64><<<grid, block, 0, stream>>>(d_tiles, dst, rows_n, kt_total); break;
        default: fitq2_deq_s8_gen_kernel<<<grid, block, 0, stream>>>(d_tiles, dst, code_idx, w_words, rows_n, kt_total); break;
    }
}

// Coalesced dequant for losslessly Tensor-Core-repacked FQ6/FQ3 [nt, kt_pair] weights!
__device__ __forceinline__ int tc_prev_src_lane(int lane) {
    const int g = lane >> 2, t = lane & 3;
    const int row = g + ((t & 1) << 3);
    const int pr = (row + 15) & 15;
    return ((pr & 7) << 2) | ((t & 2) | (pr >> 3));
}

template <bool FQ6>
__device__ __forceinline__ void decode_row_repacked_tc(const uint32_t* __restrict__ pair_ptr, int lane, uint32_t (&out)[4]) {
    const int t = lane & 3;
    const int g = lane >> 2;
    const int row = g + ((t & 1) << 3);
    const int sub = t >> 1;
    const uint32_t cur = __ldg(pair_ptr + lane);
    const uint32_t prev = __shfl_sync(0xFFFFFFFFu, cur, tc_prev_src_lane(lane));
    const uint32_t x[4] = {
        fitq2_cu::fshl32(prev, cur, 8),
        fitq2_cu::fshl32(prev, cur, 16),
        fitq2_cu::fshl32(prev, cur, 24),
        cur
    };
    uint32_t lo, hi;
    if constexpr (FQ6) {
        const uint2 f2 = __ldg(reinterpret_cast<const uint2*>(pair_ptr + 32) + lane);
        lo = f2.x; hi = f2.y;
    } else {
        lo = __ldg(pair_ptr + 32 + sub * 8 + (row >> 1)) >> (4 * (row & 1));
        hi = 0u;
    }
    constexpr uint32_t mask = 0x0F0F0F0Fu;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t a = x[i] * fitq2_cu::K0_MUL[i];
        const uint32_t c = a - 15u * ((a >> 4) & mask);
        if constexpr (FQ6) {
            const uint32_t b = x[i] * fitq2_cu::K1_MUL[i];
            const uint32_t d = b - 15u * ((b >> 4) & mask);
            const uint32_t fv = ((i < 2 ? lo : hi) >> (4 * (i & 1))) & mask;
            out[i] = 3u * (c + d) + 4u * fv;
        } else {
            out[i] = c + 8u * ((lo >> i) & 0x01010101u);
        }
    }
}

template <bool FQ6>
__global__ void fitq2_deq_s8_tc_kernel(
    const uint32_t* __restrict__ tiles_tc,
    uint4* __restrict__ dst_u4,
    int rows_n,
    int kt_total
) {
    constexpr int PAIR_W = FQ6 ? 96 : 48;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nt = blockIdx.y;
    const int kp = blockIdx.x * 4 + wid;
    if (kp >= (kt_total >> 1) || nt >= (rows_n >> 4)) return;
    const uint32_t* pp = tiles_tc + (size_t(nt) * size_t(kt_total >> 1) + size_t(kp)) * size_t(PAIR_W);
    uint32_t q[4];
    decode_row_repacked_tc<FQ6>(pp, lane, q);
    const int t = lane & 3, g = lane >> 2;
    const int row = g + ((t & 1) << 3);
    const int sub = t >> 1;
    const int r = nt * 16 + row;
    const int kt = kp * 2 + sub;
    dst_u4[size_t(r) * size_t(kt_total) + size_t(kt)] = make_uint4(
        q[0] ^ 0x80808080u, q[1] ^ 0x80808080u, q[2] ^ 0x80808080u, q[3] ^ 0x80808080u
    );
}

inline void launch_deq_s8_tc(const uint32_t* d_tiles_tc, int8_t* d_w_s8, int code_idx,
                             int rows_n, int cols_k, cudaStream_t stream) {
    const int kt_total = cols_k >> 4;
    const int kp_total = kt_total >> 1;
    const dim3 block(128, 1, 1);
    const dim3 grid((kp_total + 3) >> 2, rows_n >> 4, 1);
    auto* dst = reinterpret_cast<uint4*>(d_w_s8);
    if (code_idx == 14) fitq2_deq_s8_tc_kernel<true><<<grid, block, 0, stream>>>(d_tiles_tc, dst, rows_n, kt_total);
    else fitq2_deq_s8_tc_kernel<false><<<grid, block, 0, stream>>>(d_tiles_tc, dst, rows_n, kt_total);
}

// ─── Per-row H_128 + A8 quantizer (exact for full-K cublasLt s8xs8) ────────

// 1 block = 1 token row (256 threads = 8 warps), loops over K/128 blocks.
// Writes H_128-rotated floats to dynamic/temp smem? Wait: cols_k <= 16384 floats = 64 KiB,
// so keep rotated row in shared memory (float) or compute twice? Putting it in shared memory
// avoids recomputing H_128! 16384 * 4B = 64 KiB (for K=3840 it's only 15 KiB!).
__global__ void fitq2_prep_a8_row_h128_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ a8_out,
    float* __restrict__ sx_row,
    int32_t* __restrict__ sa_row,
    int cols_k,
    int rot_in
) {
    extern __shared__ float sm_row[];
    const int mi = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_blk = cols_k >> 7;
    const float* xr = x + size_t(mi) * size_t(cols_k);

    float amax = 0.0f;
    for (int blk = wid; blk < n_blk; blk += n_warps) {
        const int c0 = blk * 128 + lane * 4;
        const float4 xf = __ldg(reinterpret_cast<const float4*>(xr + c0));
        float v[4] = { xf.x, xf.y, xf.z, xf.w };
        if (suh_bits != nullptr) {
            const uint32_t sm = (__ldg(&suh_bits[c0 >> 5]) >> uint32_t(c0 & 31)) & 0xFu;
            #pragma unroll
            for (int i = 0; i < 4; ++i) if ((sm & (1u << i)) != 0u) v[i] = -v[i];
        }
        if (rot_in == 128) fitq2_cu::wht128_warp_inplace(v, lane);
        *reinterpret_cast<float4*>(sm_row + c0) = make_float4(v[0], v[1], v[2], v[3]);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    amax = fitq2_cu::warp_max_f32(amax);
    __shared__ float sh_max[8];
    __shared__ int32_t sh_sum[8];
    if (lane == 0) sh_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < n_warps) ? sh_max[lane] : 0.0f;
        m = fitq2_cu::warp_max_f32(m);
        if (lane == 0) {
            const float sx = m * (1.0f / 127.0f);
            sx_row[mi] = sx;
            sh_max[0] = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();
    const float inv = sh_max[0];
    int32_t sa = 0;
    int8_t* dst = a8_out + size_t(mi) * size_t(cols_k);
    for (int i = tid * 4; i < cols_k; i += blockDim.x * 4) {
        const float4 v = *reinterpret_cast<const float4*>(sm_row + i);
        int32_t q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
        int32_t q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
        int32_t q2 = max(-127, min(127, __float2int_rn(v.z * inv)));
        int32_t q3 = max(-127, min(127, __float2int_rn(v.w * inv)));
        *reinterpret_cast<char4*>(dst + i) = make_char4(int8_t(q0), int8_t(q1), int8_t(q2), int8_t(q3));
        sa += q0 + q1 + q2 + q3;
    }
    sa = fitq2_cu::warp_sum_i32(sa);
    if (lane == 0) sh_sum[wid] = sa;
    __syncthreads();
    if (wid == 0) {
        int32_t t = (lane < n_warps) ? sh_sum[lane] : 0;
        t = fitq2_cu::warp_sum_i32(t);
        if (lane == 0) sa_row[mi] = t;
    }
}

// Fused c32 -> float + centre_x2 bias + srow + sx_row + H_128 + svh/svh_zero!
// Supports strided ld_c32 and col_off for stacked multi-projection GEMMs (e.g. wk+wv -> 4096x3840!).
// Grid = (rows_n / 512, m), Block = 128 (4 warps x 128 elements = 512)
__global__ void fitq2_c32_epi_h128_kernel(
    const int32_t* __restrict__ c32,
    const float* __restrict__ srow,
    const float* __restrict__ sx_row,
    const int32_t* __restrict__ sa_row,
    const uint32_t* __restrict__ svh_bits,
    const uint32_t* __restrict__ svh_zero,
    float* __restrict__ dst,
    int rows_n,
    int ld_c32,
    int col_off,
    int bias_mult, // 256 - centre_x2
    float half_unit,
    int rot_out
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = blockIdx.x * 4 + wid;
    const int mi = blockIdx.y;
    if (grp >= (rows_n >> 7)) return;
    const int c0 = grp * 128 + lane * 4;
    const size_t src_off = size_t(mi) * size_t(ld_c32) + size_t(col_off + c0);
    const size_t dst_off = size_t(mi) * size_t(rows_n) + size_t(c0);
    const int4 cv = *reinterpret_cast<const int4*>(c32 + src_off);
    const float4 sr = __ldg(reinterpret_cast<const float4*>(srow + c0));
    const float sx = __ldg(&sx_row[mi]) * half_unit;
    const int64_t bterm = int64_t(bias_mult) * int64_t(__ldg(&sa_row[mi]));
    float v[4] = {
        float(2LL * int64_t(cv.x) + bterm) * sx * sr.x,
        float(2LL * int64_t(cv.y) + bterm) * sx * sr.y,
        float(2LL * int64_t(cv.z) + bterm) * sx * sr.z,
        float(2LL * int64_t(cv.w) + bterm) * sx * sr.w,
    };
    if (rot_out == 128) fitq2_cu::wht128_warp_inplace(v, lane);
    const uint32_t shift = uint32_t(c0 & 31);
    const uint32_t zm = svh_zero ? ((__ldg(&svh_zero[c0 >> 5]) >> shift) & 0xFu) : 0u;
    const uint32_t sm = svh_bits ? ((__ldg(&svh_bits[c0 >> 5]) >> shift) & 0xFu) : 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((zm & (1u << i)) != 0u) v[i] = 0.0f;
        else if ((sm & (1u << i)) != 0u) v[i] = -v[i];
    }
    *reinterpret_cast<float4*>(dst + dst_off) = make_float4(v[0], v[1], v[2], v[3]);
}

// Fused gate+up c32 -> H_128 + svh + GeGLU + wd.suh + H_128 + per-row A8!
// Uses __nv_bfloat16 sm_row (30 KiB for n_ff=15360 -> 2-3x CTAs/SM, full FP32 exponent range, 8-bit mantissa > int8!)
// and 512 threads (16 warps) for ~2x speedup over float/256t!
// Grid = (m), Block = 512 (16 warps), dynamic smem = n_ff * sizeof(__nv_bfloat16).
__global__ void fitq2_c32_geglu_prep_a8_row_kernel(
    const int32_t* __restrict__ c32_g,
    const int32_t* __restrict__ c32_u,
    const float* __restrict__ srow_g,
    const float* __restrict__ srow_u,
    const float* __restrict__ sx_row_in,
    const int32_t* __restrict__ sa_row_in,
    const uint32_t* __restrict__ svh_b_g, const uint32_t* __restrict__ svh_z_g, int rot_o_g, int bias_g, float hu_g,
    const uint32_t* __restrict__ svh_b_u, const uint32_t* __restrict__ svh_z_u, int rot_o_u, int bias_u, float hu_u,
    const uint32_t* __restrict__ suh_b_d, int rot_in_d,
    int8_t* __restrict__ a8_out,
    float* __restrict__ sx_row_out,
    int32_t* __restrict__ sa_row_out,
    int n_ff
) {
    extern __shared__ __nv_bfloat16 sm_bf[];
    const int mi = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_blk = n_ff >> 7;
    const float sx_in = __ldg(&sx_row_in[mi]);
    const int64_t sa_in = int64_t(__ldg(&sa_row_in[mi]));
    const float sxg = sx_in * hu_g, sxu = sx_in * hu_u;
    const int64_t btg = int64_t(bias_g) * sa_in, btu = int64_t(bias_u) * sa_in;
    const size_t row_off = size_t(mi) * size_t(n_ff);

    float amax = 0.0f;
    for (int blk = wid; blk < n_blk; blk += n_warps) {
        const int c0 = blk * 128 + lane * 4;
        const int4 cg = *reinterpret_cast<const int4*>(c32_g + row_off + size_t(c0));
        const int4 cu = *reinterpret_cast<const int4*>(c32_u + row_off + size_t(c0));
        const float4 sg = __ldg(reinterpret_cast<const float4*>(srow_g + c0));
        const float4 su = __ldg(reinterpret_cast<const float4*>(srow_u + c0));
        float vg[4] = {
            float(2LL * int64_t(cg.x) + btg) * sxg * sg.x,
            float(2LL * int64_t(cg.y) + btg) * sxg * sg.y,
            float(2LL * int64_t(cg.z) + btg) * sxg * sg.z,
            float(2LL * int64_t(cg.w) + btg) * sxg * sg.w,
        };
        float vu[4] = {
            float(2LL * int64_t(cu.x) + btu) * sxu * su.x,
            float(2LL * int64_t(cu.y) + btu) * sxu * su.y,
            float(2LL * int64_t(cu.z) + btu) * sxu * su.z,
            float(2LL * int64_t(cu.w) + btu) * sxu * su.w,
        };
        if (rot_o_g == 128) fitq2_cu::wht128_warp_inplace(vg, lane);
        if (rot_o_u == 128) fitq2_cu::wht128_warp_inplace(vu, lane);
        const uint32_t shift = uint32_t(c0 & 31);
        const uint32_t zmg = svh_z_g ? ((__ldg(&svh_z_g[c0 >> 5]) >> shift) & 0xFu) : 0u;
        const uint32_t smg = svh_b_g ? ((__ldg(&svh_b_g[c0 >> 5]) >> shift) & 0xFu) : 0u;
        const uint32_t zmu = svh_z_u ? ((__ldg(&svh_z_u[c0 >> 5]) >> shift) & 0xFu) : 0u;
        const uint32_t smu = svh_b_u ? ((__ldg(&svh_b_u[c0 >> 5]) >> shift) & 0xFu) : 0u;
        const uint32_t smd = suh_b_d ? ((__ldg(&suh_b_d[c0 >> 5]) >> shift) & 0xFu) : 0u;
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((zmg & (1u << i)) != 0u) vg[i] = 0.0f;
            else if ((smg & (1u << i)) != 0u) vg[i] = -vg[i];
            if ((zmu & (1u << i)) != 0u) vu[i] = 0.0f;
            else if ((smu & (1u << i)) != 0u) vu[i] = -vu[i];
            float act = fitq2_cu::gelu_tanh_f32(vg[i]) * vu[i];
            if ((smd & (1u << i)) != 0u) act = -act;
            v[i] = act;
        }
        if (rot_in_d == 128) fitq2_cu::wht128_warp_inplace(v, lane);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
        *reinterpret_cast<uint2*>(sm_bf + c0) = make_uint2(*reinterpret_cast<const uint32_t*>(&b0),
                                                           *reinterpret_cast<const uint32_t*>(&b1));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    amax = fitq2_cu::warp_max_f32(amax);
    __shared__ float sh_max[16];
    __shared__ int32_t sh_sum[16];
    if (lane == 0) sh_max[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = (lane < n_warps) ? sh_max[lane] : 0.0f;
        m = fitq2_cu::warp_max_f32(m);
        if (lane == 0) {
            sx_row_out[mi] = m * (1.0f / 127.0f);
            sh_max[0] = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();
    const float inv = sh_max[0];
    int32_t sa = 0;
    int8_t* dst = a8_out + row_off;
    for (int i = tid * 4; i < n_ff; i += blockDim.x * 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(sm_bf + i);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(hp[0]);
        const float2 f1 = __bfloat1622float2(hp[1]);
        int32_t q0 = max(-127, min(127, __float2int_rn(f0.x * inv)));
        int32_t q1 = max(-127, min(127, __float2int_rn(f0.y * inv)));
        int32_t q2 = max(-127, min(127, __float2int_rn(f1.x * inv)));
        int32_t q3 = max(-127, min(127, __float2int_rn(f1.y * inv)));
        *reinterpret_cast<char4*>(dst + i) = make_char4(int8_t(q0), int8_t(q1), int8_t(q2), int8_t(q3));
        sa += q0 + q1 + q2 + q3;
    }
    sa = fitq2_cu::warp_sum_i32(sa);
    if (lane == 0) sh_sum[wid] = sa;
    __syncthreads();
    if (wid == 0) {
        int32_t t = (lane < n_warps) ? sh_sum[lane] : 0;
        t = fitq2_cu::warp_sum_i32(t);
        if (lane == 0) sa_row_out[mi] = t;
    }
}

// Register-resident fused RMSNorm + optional suh + H_128 + per-row A8 prep (dm <= 4096, 1024 threads).
__global__ void fitq2_rmsnorm_prep_a8_row_reg_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ xn_out,       // nullable
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ a8_out,
    float* __restrict__ sx_row_out,
    int32_t* __restrict__ sa_row_out,
    int n_blocks,                     // dm / 128 <= 32
    int dm,
    float eps,
    int rot_in
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int mi = blockIdx.x;
    const size_t row_off = size_t(mi) * size_t(dm);
    const bool active = wid < n_blocks;
    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float ss = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float4 xf = __ldg(reinterpret_cast<const float4*>(x + row_off + c0));
        v[0] = xf.x; v[1] = xf.y; v[2] = xf.z; v[3] = xf.w;
        ss = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3];
    }
    ss = fitq2_cu::warp_sum_f32(ss);
    __shared__ float sh_f[32];
    __shared__ int32_t sh_i[32];
    if (lane == 0) sh_f[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = fitq2_cu::warp_sum_f32(sh_f[lane]);
        if (lane == 0) sh_f[0] = rsqrtf(t / float(dm) + eps);
    }
    __syncthreads();
    float amax = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float sc = sh_f[0];
        const float4 wf = __ldg(reinterpret_cast<const float4*>(w + c0));
        v[0] *= sc * wf.x; v[1] *= sc * wf.y; v[2] *= sc * wf.z; v[3] *= sc * wf.w;
        if (xn_out != nullptr) {
            *reinterpret_cast<float4*>(xn_out + row_off + c0) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (suh_bits != nullptr) {
            const uint32_t sm = (__ldg(&suh_bits[c0 >> 5]) >> uint32_t(c0 & 31)) & 0xFu;
            #pragma unroll
            for (int i = 0; i < 4; ++i) if ((sm & (1u << i)) != 0u) v[i] = -v[i];
        }
        if (rot_in == 128) fitq2_cu::wht128_warp_inplace(v, lane);
        amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fitq2_cu::warp_max_f32(amax);
    }
    if (lane == 0) sh_f[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = fitq2_cu::warp_max_f32(sh_f[lane]);
        if (lane == 0) {
            sx_row_out[mi] = m * (1.0f / 127.0f);
            sh_f[0] = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();
    int32_t sa = 0;
    if (active) {
        const float inv = sh_f[0];
        const int c0 = wid * 128 + lane * 4;
        int32_t q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
        int32_t q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
        int32_t q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
        int32_t q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
        *reinterpret_cast<char4*>(a8_out + row_off + c0) = make_char4(int8_t(q0), int8_t(q1), int8_t(q2), int8_t(q3));
        sa = fitq2_cu::warp_sum_i32(q0 + q1 + q2 + q3);
    }
    if (lane == 0) sh_i[wid] = sa;
    __syncthreads();
    if (wid == 0) {
        int32_t t = fitq2_cu::warp_sum_i32(sh_i[lane]);
        if (lane == 0) sa_row_out[mi] = t;
    }
}

// Register-resident fused c32 epilogue + post_norm + residual add (+ layer_scale)
// + next RMSNorm + optional suh + H_128 + per-row A8 prep (dm <= 4096, 1024 threads, 0 dynamic smem).
// Replaces 4 separate prefill kernels and eliminates 3 full [m, dm] global round trips!
// Safe to alias sx_row_out == sx_row_in and sa_row_out == sa_row_in.
__global__ void fitq2_c32_epi_post_add_next_norm_prep_a8_row_kernel(
    const int32_t* __restrict__ c32_in,
    const float* __restrict__ srow_d,
    const float* __restrict__ sx_row_in,
    const int32_t* __restrict__ sa_row_in,
    const uint32_t* __restrict__ svh_b_d,
    const uint32_t* __restrict__ svh_z_d,
    int bias_d,
    float hu_d,
    int rot_out_d,
    float* __restrict__ x,
    const float* __restrict__ post_w,
    float layer_scale,
    const float* __restrict__ next_w,
    float* __restrict__ xn_out,       // nullable
    const uint32_t* __restrict__ suh_b_next,
    int8_t* __restrict__ a8_out,
    float* __restrict__ sx_row_out,
    int32_t* __restrict__ sa_row_out,
    int n_blocks,                     // dm / 128 <= 32
    int dm,
    float eps,
    int rot_in_next
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int mi = blockIdx.x;
    const size_t row_off = size_t(mi) * size_t(dm);
    const bool active = wid < n_blocks;
    // Read input scales BEFORE any __syncthreads() so aliasing out==in is 100% race-free.
    const float sxd = __ldg(&sx_row_in[mi]) * hu_d;
    const int64_t bterm = int64_t(bias_d) * int64_t(__ldg(&sa_row_in[mi]));

    float xv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float dv[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float ssd = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const int4 cv = *reinterpret_cast<const int4*>(c32_in + row_off + c0);
        const float4 sr = __ldg(reinterpret_cast<const float4*>(srow_d + c0));
        dv[0] = float(2LL * int64_t(cv.x) + bterm) * sxd * sr.x;
        dv[1] = float(2LL * int64_t(cv.y) + bterm) * sxd * sr.y;
        dv[2] = float(2LL * int64_t(cv.z) + bterm) * sxd * sr.z;
        dv[3] = float(2LL * int64_t(cv.w) + bterm) * sxd * sr.w;
        if (rot_out_d == 128) fitq2_cu::wht128_warp_inplace(dv, lane);
        const uint32_t shift = uint32_t(c0 & 31);
        const uint32_t zm = svh_z_d ? ((__ldg(&svh_z_d[c0 >> 5]) >> shift) & 0xFu) : 0u;
        const uint32_t sm = svh_b_d ? ((__ldg(&svh_b_d[c0 >> 5]) >> shift) & 0xFu) : 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((zm & (1u << i)) != 0u) dv[i] = 0.0f;
            else if ((sm & (1u << i)) != 0u) dv[i] = -dv[i];
        }
        const float4 xf = *reinterpret_cast<const float4*>(x + row_off + c0);
        xv[0] = xf.x; xv[1] = xf.y; xv[2] = xf.z; xv[3] = xf.w;
        ssd = dv[0]*dv[0] + dv[1]*dv[1] + dv[2]*dv[2] + dv[3]*dv[3];
    }
    ssd = fitq2_cu::warp_sum_f32(ssd);
    __shared__ float sh_f[32];
    __shared__ int32_t sh_i[32];
    if (lane == 0) sh_f[wid] = ssd;
    __syncthreads();
    if (wid == 0) {
        float t = fitq2_cu::warp_sum_f32(sh_f[lane]);
        if (lane == 0) sh_f[0] = rsqrtf(t / float(dm) + eps);
    }
    __syncthreads();

    float ssx = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float scd = sh_f[0];
        const float4 pw = __ldg(reinterpret_cast<const float4*>(post_w + c0));
        xv[0] = (xv[0] + dv[0] * scd * pw.x) * layer_scale;
        xv[1] = (xv[1] + dv[1] * scd * pw.y) * layer_scale;
        xv[2] = (xv[2] + dv[2] * scd * pw.z) * layer_scale;
        xv[3] = (xv[3] + dv[3] * scd * pw.w) * layer_scale;
        *reinterpret_cast<float4*>(x + row_off + c0) = make_float4(xv[0], xv[1], xv[2], xv[3]);
        ssx = xv[0]*xv[0] + xv[1]*xv[1] + xv[2]*xv[2] + xv[3]*xv[3];
    }
    ssx = fitq2_cu::warp_sum_f32(ssx);
    if (lane == 0) sh_f[wid] = ssx;
    __syncthreads();
    if (wid == 0) {
        float t = fitq2_cu::warp_sum_f32(sh_f[lane]);
        if (lane == 0) sh_f[0] = rsqrtf(t / float(dm) + eps);
    }
    __syncthreads();

    float v[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float amax = 0.0f;
    if (active) {
        const int c0 = wid * 128 + lane * 4;
        const float scx = sh_f[0];
        const float4 nw = __ldg(reinterpret_cast<const float4*>(next_w + c0));
        v[0] = xv[0] * scx * nw.x;
        v[1] = xv[1] * scx * nw.y;
        v[2] = xv[2] * scx * nw.z;
        v[3] = xv[3] * scx * nw.w;
        if (xn_out != nullptr) {
            *reinterpret_cast<float4*>(xn_out + row_off + c0) = make_float4(v[0], v[1], v[2], v[3]);
        }
        if (suh_b_next != nullptr) {
            const uint32_t sm = (__ldg(&suh_b_next[c0 >> 5]) >> uint32_t(c0 & 31)) & 0xFu;
            #pragma unroll
            for (int i = 0; i < 4; ++i) if ((sm & (1u << i)) != 0u) v[i] = -v[i];
        }
        if (rot_in_next == 128) fitq2_cu::wht128_warp_inplace(v, lane);
        amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        amax = fitq2_cu::warp_max_f32(amax);
    }
    if (lane == 0) sh_f[wid] = amax;
    __syncthreads();
    if (wid == 0) {
        float m = fitq2_cu::warp_max_f32(sh_f[lane]);
        if (lane == 0) {
            sx_row_out[mi] = m * (1.0f / 127.0f);
            sh_f[0] = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    int32_t sa = 0;
    if (active) {
        const float inv = sh_f[0];
        const int c0 = wid * 128 + lane * 4;
        int32_t q0 = max(-127, min(127, __float2int_rn(v[0] * inv)));
        int32_t q1 = max(-127, min(127, __float2int_rn(v[1] * inv)));
        int32_t q2 = max(-127, min(127, __float2int_rn(v[2] * inv)));
        int32_t q3 = max(-127, min(127, __float2int_rn(v[3] * inv)));
        *reinterpret_cast<char4*>(a8_out + row_off + c0) = make_char4(int8_t(q0), int8_t(q1), int8_t(q2), int8_t(q3));
        sa = fitq2_cu::warp_sum_i32(q0 + q1 + q2 + q3);
    }
    if (lane == 0) sh_i[wid] = sa;
    __syncthreads();
    if (wid == 0) {
        int32_t t = fitq2_cu::warp_sum_i32(sh_i[lane]);
        if (lane == 0) sa_row_out[mi] = t;
    }
}

} // namespace fitq2_prefill_cu
