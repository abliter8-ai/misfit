// SPDX-License-Identifier: MIT OR Apache-2.0
// Native ROCm HIP FITQ 2.0 backend for AMD RDNA 3.5 (gfx1151, Wave32, 0 bytes LDS, 0 scratch spills).
// - All 16 FITQ 2.0 codes (fq0p5..fq6 + plain8) decoded directly from MISFIT FTQ2 output-tile-major u32 slabs.
// - Streaming weight loads use __builtin_nontemporal_load (slc dlc on gfx1151) to preserve 32 MiB MALL residency
//   for hot activations.
// - Wave32 GEMV (M = 1..4): native __builtin_amdgcn_sudot4 (v_dot4_i32_iu8).
// - Wave32 WMMA (M >= 5): native __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32.
// - On-device Wave32 butterfly WHT-128 + svh / svh_zero sign epilogue.

#include <hip/hip_runtime.h>

#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

constexpr float kHadNorm128 = 0.08838834764831844655f; // 1 / sqrt(128)
constexpr uint32_t kReorderMask = 3u;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
using AmgI32x4 = int __attribute__((ext_vector_type(4)));
using AmgI32x8 = int __attribute__((ext_vector_type(8)));
#endif

__device__ __forceinline__ uint32_t nt_load_u32(const uint32_t* p) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint32_t fshl32(uint32_t hi, uint32_t lo, int r) {
    if (r == 0) return hi;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return __builtin_amdgcn_alignbit(hi, lo, static_cast<unsigned>(32 - r));
#else
    return (hi << r) | (lo >> (32 - r));
#endif
}

__device__ __forceinline__ constexpr uint32_t k0_mul(int p) {
    return (p == 0) ? 0xA4B0A0D3u : (p == 1) ? 0x56A38BFBu : (p == 2) ? 0x67BC822Du : 0xED744423u;
}

__device__ __forceinline__ constexpr uint32_t k1_mul(int p) {
    return (p == 0) ? 0xCA260199u : (p == 1) ? 0xE0A3BAE7u : (p == 2) ? 0x30541CA5u : 0x6764AA37u;
}

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA>
__device__ __forceinline__ void split_v4_row(const uint32_t* w, int f, uint32_t (&out)[4]) {
    constexpr int W_C = 2 * KS_C;
    constexpr int TOTAL_BITS = 32 * W_C;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 4 * f + i;
        int b = ((t + 1) * KS_C - 32) % TOTAL_BITS;
        if (b < 0) b += TOTAL_BITS;
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == W_C) ? 0 : (i0 + 1);
        const int r = b & 31;
        uint32_t x = fshl32(nt_load_u32(w + i0), nt_load_u32(w + i1), r);
        if constexpr (L_BITS < 32) {
            x &= ((1u << L_BITS) - 1u);
        }
        const uint32_t a = x * k0_mul(t & 3);
        uint32_t c = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
        if constexpr (N_NIBBLES == 3) {
            const uint32_t bw = x * k1_mul(t & 3);
            c += (bw & 0x0F0F0F0Fu);
        } else if constexpr (N_NIBBLES == 4) {
            const uint32_t bw = x * k1_mul(t & 3);
            c += bw - 15u * ((bw >> 4) & 0x0F0F0F0Fu);
        }
        if constexpr (F_BITS == 0) {
            out[i] = (SC == 1u) ? c : (SC * c);
        } else {
            uint32_t fv = 0u;
            if constexpr (F_BITS == 1) {
                const uint32_t wf = nt_load_u32(w + W_C + (t >> 3));
                fv = (wf >> (t & 7)) & 0x01010101u;
            } else if constexpr (F_BITS == 2) {
                const uint32_t wf = nt_load_u32(w + W_C + (t >> 2));
                fv = (wf >> (2 * (t & 3))) & 0x03030303u;
            } else if constexpr (F_BITS == 3) {
                const int g = t >> 3;
                const int s = t & 7;
                const uint32_t u0 = nt_load_u32(w + W_C + 3 * g);
                const uint32_t u1 = nt_load_u32(w + W_C + 3 * g + 1);
                const uint32_t u2 = nt_load_u32(w + W_C + 3 * g + 2);
                if (s == 0) fv = u0 & 0x07070707u;
                else if (s == 1) fv = (u0 >> 3) & 0x07070707u;
                else if (s == 2) fv = u1 & 0x07070707u;
                else if (s == 3) fv = (u1 >> 3) & 0x07070707u;
                else if (s == 4) fv = u2 & 0x07070707u;
                else if (s == 5) fv = (u2 >> 3) & 0x07070707u;
                else if (s == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            } else {
                const uint32_t wf = nt_load_u32(w + W_C + (t >> 1));
                fv = (t & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
            }
            out[i] = (SC == 1u) ? (c + DELTA * fv) : (SC * c + DELTA * fv);
        }
    }
}

template <int KS, bool Q2>
__device__ __forceinline__ void trellis_v8_row(const uint32_t* w, int f, uint32_t (&out)[4]) {
    constexpr int TOTAL_BITS = 32 * KS;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int t = 2 * f + h;
        int b = ((t + 1) * KS - 32) % TOTAL_BITS;
        if (b < 0) b += TOTAL_BITS;
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == KS) ? 0 : (i0 + 1);
        const int r = b & 31;
        const uint32_t x = fshl32(nt_load_u32(w + i0), nt_load_u32(w + i1), r);
        const uint32_t a = x * k0_mul(t & 3);
        if constexpr (Q2) {
            const uint32_t bw = x * k1_mul(t & 3);
            out[2 * h] = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
            out[2 * h + 1] = bw - 15u * ((bw >> 4) & 0x0F0F0F0Fu);
        } else {
            out[2 * h] = a & 0x0F0F0F0Fu;
            out[2 * h + 1] = (a >> 4) & 0x0F0F0F0Fu;
        }
    }
}

template <int KS, bool TERN>
__device__ __forceinline__ void trellis_v16_row(const uint32_t* w, int f, uint32_t (&out)[4]) {
    constexpr int WORDS = KS / 2;
    constexpr int TOTAL_BITS = 32 * WORDS;
    int b = ((f + 1) * KS - 32) % TOTAL_BITS;
    if (b < 0) b += TOTAL_BITS;
    const int i0 = b >> 5;
    const int i1 = (i0 + 1 == WORDS) ? 0 : (i0 + 1);
    const int r = b & 31;
    const uint32_t x = fshl32(nt_load_u32(w + i0), nt_load_u32(w + i1), r);
    const uint32_t a = x * k0_mul(f & 3);
    const uint32_t s = TERN ? (a - ((a >> 1) & 0x55555555u)) : a;
    out[0] = s & 0x03030303u;
    out[1] = (s >> 2) & 0x03030303u;
    out[2] = (s >> 4) & 0x03030303u;
    out[3] = (s >> 6) & 0x03030303u;
}

template <int CODE_IDX>
__device__ __forceinline__ void decode_row_u32(const uint32_t* tw, int f, uint32_t (&out)[4]) {
    if constexpr (CODE_IDX == 0) trellis_v16_row<8, false>(tw, f, out);
    else if constexpr (CODE_IDX == 1) trellis_v16_row<12, true>(tw, f, out);
    else if constexpr (CODE_IDX == 2) trellis_v8_row<8, false>(tw, f, out);
    else if constexpr (CODE_IDX == 3) trellis_v8_row<10, true>(tw, f, out);
    else if constexpr (CODE_IDX == 4) trellis_v8_row<12, true>(tw, f, out);
    else if constexpr (CODE_IDX == 5) split_v4_row<32, 7, 0, 2, 1u, 0u>(tw, f, out);
    else if constexpr (CODE_IDX == 6) split_v4_row<32, 8, 0, 3, 1u, 0u>(tw, f, out);
    else if constexpr (CODE_IDX == 7) split_v4_row<32, 10, 0, 3, 1u, 0u>(tw, f, out);
    else if constexpr (CODE_IDX == 8) split_v4_row<32, 8, 1, 2, 1u, 8u>(tw, f, out);
    else if constexpr (CODE_IDX == 9) split_v4_row<24, 6, 2, 2, 1u, 4u>(tw, f, out);
    else if constexpr (CODE_IDX == 10) split_v4_row<32, 8, 2, 3, 1u, 4u>(tw, f, out);
    else if constexpr (CODE_IDX == 11) split_v4_row<32, 10, 2, 3, 1u, 4u>(tw, f, out);
    else if constexpr (CODE_IDX == 12) split_v4_row<32, 8, 3, 3, 4u, 7u>(tw, f, out);
    else if constexpr (CODE_IDX == 13) split_v4_row<24, 6, 4, 3, 3u, 4u>(tw, f, out);
    else if constexpr (CODE_IDX == 14) split_v4_row<32, 8, 4, 4, 3u, 4u>(tw, f, out);
    else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            out[i] = nt_load_u32(tw + 4 * f + i);
        }
    }
}

__device__ __forceinline__ int32_t sudot4_i8_u8(uint32_t a_i8x4, uint32_t w_u8x4, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return __builtin_amdgcn_sudot4(
        true, static_cast<int>(a_i8x4), false, static_cast<int>(w_u8x4), acc, false);
#else
    for (int i = 0; i < 4; ++i) {
        const int32_t ai = static_cast<int32_t>(static_cast<int8_t>((a_i8x4 >> (8 * i)) & 0xFFu));
        const int32_t wi = static_cast<int32_t>((w_u8x4 >> (8 * i)) & 0xFFu);
        acc += ai * wi;
    }
    return acc;
#endif
}

__device__ __forceinline__ void wmma_i32_16x16x16_iu8(
    const uint32_t (&a_i8x16)[4], const uint32_t (&b_u8x16)[4], int32_t (&acc)[8]) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    AmgI32x4 af, bf;
    AmgI32x8 cf;
    __builtin_memcpy(&af, a_i8x16, 16);
    __builtin_memcpy(&bf, b_u8x16, 16);
    __builtin_memcpy(&cf, acc, 32);
    cf = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, af, false, bf, cf, false);
    __builtin_memcpy(acc, &cf, 32);
#else
    (void)a_i8x16;
    (void)b_u8x16;
    (void)acc;
#endif
}

__device__ __forceinline__ void load_u32x4_cached(const int8_t* p, uint32_t (&dst)[4]) {
    __builtin_memcpy(dst, p, 16);
}

// =================================================================================================
// Wave32 GEMV (M = 1..4, 0 bytes LDS, native v_dot4_i32_iu8)
// =================================================================================================

template <int CODE_IDX, int MAX_M>
__global__ void __launch_bounds__(128) fitq2_gemv_a8_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const int8_t* __restrict__ a8_linear,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int m_cnt,
    int cols_k,
    int words_per_tile,
    int centre_x2,
    float unit,
    int a8_block,
    int nt_begin,
    int row_width) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int f_base = wave * 4;
    const int tn_local = static_cast<int>(blockIdx.x);
    const int tn = nt_begin + tn_local;
    const int kt_total = cols_k / 16;
    const int tiles_per_blk = a8_block / 16;
    const int n_blk = cols_k / a8_block;
    const int sub_mask = tiles_per_blk - 1;
    const int sub_shift = (tiles_per_blk == 8) ? 3 : (tiles_per_blk == 4) ? 2 : (tiles_per_blk == 2) ? 1 : 0;
    const int blks_per_iter = 32 / tiles_per_blk;
    const int m_lim = (MAX_M == 1) ? 1 : m_cnt;

    const uint32_t* nt_tiles = tiles + static_cast<size_t>(tn) * static_cast<size_t>(kt_total) * static_cast<size_t>(words_per_tile);
    float facc[4][MAX_M];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) facc[r][m] = 0.0f;
    }

    const int kb_lane = lane >> sub_shift;
    const int sub = lane & sub_mask;
    for (int kb_base = 0; kb_base < n_blk; kb_base += blks_per_iter) {
        const int kb = kb_base + kb_lane;
        const bool active = (kb < n_blk);
        const int kt = kb * tiles_per_blk + sub;
        int32_t raw[4][MAX_M];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) raw[r][m] = 0;
        }
        if (active) {
            const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * static_cast<size_t>(words_per_tile);
            uint32_t a_words[MAX_M][4];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_lim) {
                    load_u32x4_cached(a8_linear + static_cast<size_t>(m) * static_cast<size_t>(cols_k) + kt * 16, a_words[m]);
                } else {
                    a_words[m][0] = a_words[m][1] = a_words[m][2] = a_words[m][3] = 0u;
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t w[4];
                decode_row_u32<CODE_IDX>(tw, f_base + r, w);
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_lim) {
                        int32_t acc = 0;
                        acc = sudot4_i8_u8(a_words[m][0], w[0], acc);
                        acc = sudot4_i8_u8(a_words[m][1], w[1], acc);
                        acc = sudot4_i8_u8(a_words[m][2], w[2], acc);
                        acc = sudot4_i8_u8(a_words[m][3], w[3], acc);
                        raw[r][m] = acc;
                    }
                }
            }
        }
        // Exact integer reduction across `tiles_per_blk` lanes for each `kb` block.
        for (int mask = 1; mask < tiles_per_blk; mask <<= 1) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    raw[r][m] += __shfl_xor(raw[r][m], mask, 32);
                }
            }
        }
        if (active && sub == 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int m = 0; m < MAX_M; ++m) {
                    if (m < m_lim) {
                        const size_t b_idx = static_cast<size_t>(m) * static_cast<size_t>(n_blk) + static_cast<size_t>(kb);
                        const int32_t centered = 2 * raw[r][m] - centre_x2 * sum_a[b_idx];
                        facc[r][m] = fmaf(static_cast<float>(centered), sx[b_idx], facc[r][m]);
                    }
                }
            }
        }
    }

    // Zero non-leader lanes and sum the per-lane `kb` float accumulators across the wave.
    if (sub != 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) facc[r][m] = 0.0f;
        }
    }
    for (int mask = tiles_per_blk; mask < 32; mask <<= 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                facc[r][m] += __shfl_xor(facc[r][m], mask, 32);
            }
        }
    }
    if (lane == 0) {
        const float half_unit = 0.5f * unit;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int global_row = tn * 16 + f_base + r;
            const int local_col = tn_local * 16 + f_base + r;
            const float scale = half_unit * srow[global_row];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_lim) {
                    dst[static_cast<size_t>(m) * static_cast<size_t>(row_width) + static_cast<size_t>(local_col)] =
                        facc[r][m] * scale;
                }
            }
        }
    }
}

template <int CODE_IDX, int MAX_M>
__global__ void __launch_bounds__(128) fitq2_raw_mac_gemv_kernel(
    const uint32_t* __restrict__ tiles,
    const int8_t* __restrict__ a8_linear,
    int32_t* __restrict__ out_s32,
    int m_cnt,
    int rows_n,
    int cols_k,
    int words_per_tile) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int f_base = wave * 4;
    const int tn = static_cast<int>(blockIdx.x);
    const int kt_total = cols_k / 16;
    const int m_lim = (MAX_M == 1) ? 1 : m_cnt;
    const uint32_t* nt_tiles = tiles + static_cast<size_t>(tn) * static_cast<size_t>(kt_total) * static_cast<size_t>(words_per_tile);

    int32_t acc[4][MAX_M];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) acc[r][m] = 0;
    }

    for (int kt = lane; kt < kt_total; kt += 32) {
        const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * static_cast<size_t>(words_per_tile);
        uint32_t a_words[MAX_M][4];
        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < m_lim) {
                load_u32x4_cached(a8_linear + static_cast<size_t>(m) * static_cast<size_t>(cols_k) + kt * 16, a_words[m]);
            } else {
                a_words[m][0] = a_words[m][1] = a_words[m][2] = a_words[m][3] = 0u;
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t w[4];
            decode_row_u32<CODE_IDX>(tw, f_base + r, w);
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_lim) {
                    int32_t s = acc[r][m];
                    s = sudot4_i8_u8(a_words[m][0], w[0], s);
                    s = sudot4_i8_u8(a_words[m][1], w[1], s);
                    s = sudot4_i8_u8(a_words[m][2], w[2], s);
                    s = sudot4_i8_u8(a_words[m][3], w[3], s);
                    acc[r][m] = s;
                }
            }
        }
    }
    for (int mask = 1; mask < 32; mask <<= 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                acc[r][m] += __shfl_xor(acc[r][m], mask, 32);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = tn * 16 + f_base + r;
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) {
                if (m < m_lim) {
                    out_s32[static_cast<size_t>(m) * static_cast<size_t>(rows_n) + static_cast<size_t>(row)] = acc[r][m];
                }
            }
        }
    }
}

// =================================================================================================
// Wave32 IU8 WMMA (M >= 5, 0 bytes LDS, 0 scratch spills)
// =================================================================================================

template <int CODE_IDX, int RM>
__global__ void __launch_bounds__(128) fitq2_wmma_a8_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const int8_t* __restrict__ a8_linear,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int m_cnt,
    int cols_k,
    int words_per_tile,
    int centre_x2,
    float unit,
    int a8_block,
    int nt_begin,
    int nt_end,
    int row_width) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lane16 = lane & 15;
    const int parity = (lane >> 4) & 1;

    const int tn_local = static_cast<int>(blockIdx.x) * 4 + wave;
    const int tn = nt_begin + tn_local;
    if (tn >= nt_end) return;

    const int m0 = static_cast<int>(blockIdx.y) * (16 * RM);
    if (m0 >= m_cnt) return;

    const int kt_total = cols_k / 16;
    const int tiles_per_blk = a8_block / 16;
    const int n_blk = cols_k / a8_block;
    const uint32_t* nt_tiles = tiles + static_cast<size_t>(tn) * static_cast<size_t>(kt_total) * static_cast<size_t>(words_per_tile);

    float facc[RM][8];
    #pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) facc[rm][j] = 0.0f;
    }

    for (int kb = 0; kb < n_blk; ++kb) {
        int32_t iacc[RM][8];
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) iacc[rm][j] = 0;
        }
        const int kt_base = kb * tiles_per_blk;
        for (int sub = 0; sub < tiles_per_blk; ++sub) {
            const int kt = kt_base + sub;
            const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * static_cast<size_t>(words_per_tile);
            uint32_t b_u8x16[4];
            decode_row_u32<CODE_IDX>(tw, lane16, b_u8x16);

            #pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int m_row = m0 + 16 * rm + lane16;
                uint32_t a_i8x16[4] = {0u, 0u, 0u, 0u};
                if (m_row < m_cnt) {
                    load_u32x4_cached(a8_linear + static_cast<size_t>(m_row) * static_cast<size_t>(cols_k) + kt * 16, a_i8x16);
                }
                wmma_i32_16x16x16_iu8(a_i8x16, b_u8x16, iacc[rm]);
            }
        }
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int m_row = m0 + 16 * rm + 2 * j + parity;
                if (m_row < m_cnt) {
                    const size_t b_idx = static_cast<size_t>(m_row) * static_cast<size_t>(n_blk) + static_cast<size_t>(kb);
                    const int32_t centered = 2 * iacc[rm][j] - centre_x2 * sum_a[b_idx];
                    facc[rm][j] = fmaf(static_cast<float>(centered), sx[b_idx], facc[rm][j]);
                }
            }
        }
    }

    const int global_row = tn * 16 + lane16;
    const int local_col = tn_local * 16 + lane16;
    const float scale = (0.5f * unit) * srow[global_row];
    #pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int m_row = m0 + 16 * rm + 2 * j + parity;
            if (m_row < m_cnt) {
                dst[static_cast<size_t>(m_row) * static_cast<size_t>(row_width) + static_cast<size_t>(local_col)] =
                    facc[rm][j] * scale;
            }
        }
    }
}

template <int CODE_IDX, int RM>
__global__ void __launch_bounds__(128) fitq2_raw_mac_wmma_kernel(
    const uint32_t* __restrict__ tiles,
    const int8_t* __restrict__ a8_linear,
    int32_t* __restrict__ out_s32,
    int m_cnt,
    int rows_n,
    int cols_k,
    int words_per_tile) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lane16 = lane & 15;
    const int parity = (lane >> 4) & 1;

    const int tn_count = rows_n / 16;
    const int tn = static_cast<int>(blockIdx.x) * 4 + wave;
    if (tn >= tn_count) return;

    const int m0 = static_cast<int>(blockIdx.y) * (16 * RM);
    if (m0 >= m_cnt) return;

    const int kt_total = cols_k / 16;
    const uint32_t* nt_tiles = tiles + static_cast<size_t>(tn) * static_cast<size_t>(kt_total) * static_cast<size_t>(words_per_tile);

    int32_t iacc[RM][8];
    #pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) iacc[rm][j] = 0;
    }

    for (int kt = 0; kt < kt_total; ++kt) {
        const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * static_cast<size_t>(words_per_tile);
        uint32_t b_u8x16[4];
        decode_row_u32<CODE_IDX>(tw, lane16, b_u8x16);
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const int m_row = m0 + 16 * rm + lane16;
            uint32_t a_i8x16[4] = {0u, 0u, 0u, 0u};
            if (m_row < m_cnt) {
                load_u32x4_cached(a8_linear + static_cast<size_t>(m_row) * static_cast<size_t>(cols_k) + kt * 16, a_i8x16);
            }
            wmma_i32_16x16x16_iu8(a_i8x16, b_u8x16, iacc[rm]);
        }
    }

    const int col = tn * 16 + lane16;
    #pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int m_row = m0 + 16 * rm + 2 * j + parity;
            if (m_row < m_cnt) {
                out_s32[static_cast<size_t>(m_row) * static_cast<size_t>(rows_n) + static_cast<size_t>(col)] =
                    iacc[rm][j];
            }
        }
    }
}

// =================================================================================================
// On-Device Output Epilogue (Wave32 WHT-128 + svh/svh_zero signs, 0 bytes LDS)
// =================================================================================================

__device__ __forceinline__ bool read_bit(const uint32_t* bits, int idx) {
    if (bits == nullptr) return false;
    return ((bits[idx >> 5] >> (idx & 31)) & 1u) != 0u;
}

__global__ void __launch_bounds__(32) fitq2_epilogue_wht128_kernel(
    float* __restrict__ y,
    const uint32_t* __restrict__ svh_bits,
    const uint32_t* __restrict__ svh_zero,
    int r0,
    int row_width) {
    const int g = static_cast<int>(blockIdx.x);
    const int m = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int local_base = g * 128 + lane * 4;
    const int global_base = r0 + local_base;
    float* yp = y + static_cast<size_t>(m) * static_cast<size_t>(row_width) + static_cast<size_t>(local_base);

    float v[4];
    v[0] = yp[0];
    v[1] = yp[1];
    v[2] = yp[2];
    v[3] = yp[3];

    // Stage h = 1
    {
        float a = v[0], b = v[1];
        v[0] = a + b; v[1] = a - b;
        a = v[2]; b = v[3];
        v[2] = a + b; v[3] = a - b;
    }
    // Stage h = 2
    {
        float a = v[0], b = v[2];
        v[0] = a + b; v[2] = a - b;
        a = v[1]; b = v[3];
        v[1] = a + b; v[3] = a - b;
    }
    // Stages h = 4, 8, 16, 32, 64 across lanes
    for (int mask = 1; mask < 32; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float peer = __shfl_xor(v[j], mask, 32);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float val = v[j] * kHadNorm128;
        const int idx = global_base + j;
        if (read_bit(svh_zero, idx)) val = 0.0f;
        else if (read_bit(svh_bits, idx)) val = -val;
        yp[j] = val;
    }
}

__global__ void __launch_bounds__(256) fitq2_epilogue_signs_kernel(
    float* __restrict__ y,
    const uint32_t* __restrict__ svh_bits,
    const uint32_t* __restrict__ svh_zero,
    int r0,
    int row_width,
    int m_cnt) {
    const int total = m_cnt * row_width;
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= total) return;
    const int col = i % row_width;
    const int idx = r0 + col;
    if (read_bit(svh_zero, idx)) y[i] = 0.0f;
    else if (read_bit(svh_bits, idx)) y[i] = -y[i];
}

// =================================================================================================
// Host Runtime Helpers & Persistent Device Workspace
// =================================================================================================

struct HipSlab {
    uint32_t* d_tiles = nullptr;
    float* d_srow = nullptr;
    uint32_t* d_svh_bits = nullptr;
    uint32_t* d_svh_zero = nullptr;
};

struct Scratch {
    std::mutex mu;
    int dev_id = -1;
    int8_t* d_a8 = nullptr;
    size_t a8_cap = 0;
    float* d_sx = nullptr;
    size_t sx_cap = 0;
    int32_t* d_sum_a = nullptr;
    size_t sum_a_cap = 0;
    float* d_y = nullptr;
    size_t y_cap = 0;
    int32_t* d_out_s32 = nullptr;
    size_t out_s32_cap = 0;
};

Scratch g_scratch;

void write_err(char* buf, int cap, const char* msg) {
    if (!buf || cap <= 0) return;
    std::snprintf(buf, static_cast<size_t>(cap), "%s", msg ? msg : "unknown HIP error");
}

void write_hip_err(char* buf, int cap, const char* prefix, hipError_t st) {
    if (!buf || cap <= 0) return;
    std::snprintf(buf, static_cast<size_t>(cap), "%s: %s (%d)", prefix, hipGetErrorString(st), static_cast<int>(st));
}

bool contains_ci(const char* hay, const char* needle) {
    if (!hay || !needle || !*needle) return false;
    const size_t nlen = std::strlen(needle);
    for (const char* p = hay; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] &&
               std::tolower(static_cast<unsigned char>(p[i])) == std::tolower(static_cast<unsigned char>(needle[i]))) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

bool is_all_digits(const char* s) {
    if (!s || !*s) return false;
    for (const char* p = s; *p; ++p) {
        if (!std::isdigit(static_cast<unsigned char>(*p))) return false;
    }
    return true;
}

template <typename T>
bool ensure_buf(T** ptr, size_t* cap, size_t need, char* err_buf, int err_cap) {
    if (need <= *cap) return true;
    if (*ptr) {
        (void)hipFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    const size_t alloc_n = (need < 1024) ? 1024 : (need + need / 2);
    hipError_t st = hipMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T));
    if (st != hipSuccess) {
        write_hip_err(err_buf, err_cap, "hipMalloc scratch failed", st);
        return false;
    }
    *cap = alloc_n;
    return true;
}

template <int CODE_IDX>
void launch_matmul_code(
    const HipSlab* s,
    const int8_t* d_a8,
    const float* d_sx,
    const int32_t* d_sum_a,
    float* d_y,
    int m,
    int cols_k,
    int words_per_tile,
    int centre_x2,
    float unit,
    int a8_block,
    int nt_begin,
    int nt_end,
    int row_width) {
    const int n_tiles = nt_end - nt_begin;
    if (m <= 1) {
        fitq2_gemv_a8_kernel<CODE_IDX, 1><<<dim3(n_tiles, 1, 1), dim3(128, 1, 1)>>>(
            s->d_tiles, s->d_srow, d_a8, d_sx, d_sum_a, d_y, m, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, row_width);
    } else if (m <= 4) {
        fitq2_gemv_a8_kernel<CODE_IDX, 4><<<dim3(n_tiles, 1, 1), dim3(128, 1, 1)>>>(
            s->d_tiles, s->d_srow, d_a8, d_sx, d_sum_a, d_y, m, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, row_width);
    } else if (m <= 16) {
        const int gx = (n_tiles + 3) / 4;
        fitq2_wmma_a8_kernel<CODE_IDX, 1><<<dim3(gx, 1, 1), dim3(128, 1, 1)>>>(
            s->d_tiles, s->d_srow, d_a8, d_sx, d_sum_a, d_y, m, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, nt_end, row_width);
    } else {
        const int gx = (n_tiles + 3) / 4;
        const int gy = (m + 31) / 32;
        fitq2_wmma_a8_kernel<CODE_IDX, 2><<<dim3(gx, gy, 1), dim3(128, 1, 1)>>>(
            s->d_tiles, s->d_srow, d_a8, d_sx, d_sum_a, d_y, m, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, nt_end, row_width);
    }
}

template <int CODE_IDX>
void launch_raw_mac_code(
    const HipSlab* s,
    const int8_t* d_a8,
    int32_t* d_out,
    int m,
    int rows_n,
    int cols_k,
    int words_per_tile,
    int use_wmma) {
    const int nt_count = rows_n / 16;
    if (!use_wmma) {
        int m_off = 0;
        while (m_off < m) {
            const int take = (m - m_off >= 4) ? 4 : (m - m_off);
            if (take == 1) {
                fitq2_raw_mac_gemv_kernel<CODE_IDX, 1><<<dim3(nt_count, 1, 1), dim3(128, 1, 1)>>>(
                    s->d_tiles, d_a8 + static_cast<size_t>(m_off) * cols_k, d_out + static_cast<size_t>(m_off) * rows_n,
                    1, rows_n, cols_k, words_per_tile);
            } else {
                fitq2_raw_mac_gemv_kernel<CODE_IDX, 4><<<dim3(nt_count, 1, 1), dim3(128, 1, 1)>>>(
                    s->d_tiles, d_a8 + static_cast<size_t>(m_off) * cols_k, d_out + static_cast<size_t>(m_off) * rows_n,
                    take, rows_n, cols_k, words_per_tile);
            }
            m_off += take;
        }
    } else if (m <= 16) {
        const int gx = (nt_count + 3) / 4;
        fitq2_raw_mac_wmma_kernel<CODE_IDX, 1><<<dim3(gx, 1, 1), dim3(128, 1, 1)>>>(
            s->d_tiles, d_a8, d_out, m, rows_n, cols_k, words_per_tile);
    } else {
        const int gx = (nt_count + 3) / 4;
        const int gy = (m + 31) / 32;
        fitq2_raw_mac_wmma_kernel<CODE_IDX, 2><<<dim3(gx, gy, 1), dim3(128, 1, 1)>>>(
            s->d_tiles, d_a8, d_out, m, rows_n, cols_k, words_per_tile);
    }
}

#define DISPATCH_CODE_16(IDX, FN, ...) \
    switch (IDX) { \
        case 0: FN<0>(__VA_ARGS__); break; \
        case 1: FN<1>(__VA_ARGS__); break; \
        case 2: FN<2>(__VA_ARGS__); break; \
        case 3: FN<3>(__VA_ARGS__); break; \
        case 4: FN<4>(__VA_ARGS__); break; \
        case 5: FN<5>(__VA_ARGS__); break; \
        case 6: FN<6>(__VA_ARGS__); break; \
        case 7: FN<7>(__VA_ARGS__); break; \
        case 8: FN<8>(__VA_ARGS__); break; \
        case 9: FN<9>(__VA_ARGS__); break; \
        case 10: FN<10>(__VA_ARGS__); break; \
        case 11: FN<11>(__VA_ARGS__); break; \
        case 12: FN<12>(__VA_ARGS__); break; \
        case 13: FN<13>(__VA_ARGS__); break; \
        case 14: FN<14>(__VA_ARGS__); break; \
        case 15: FN<15>(__VA_ARGS__); break; \
        default: break; \
    }

} // namespace

extern "C" {

int misfit_fitq2_hip_init(
    const char* dev_spec,
    int* out_dev_id,
    char* out_name,
    int name_cap,
    char* out_arch,
    int arch_cap,
    int* out_integrated,
    int* out_warp_size,
    char* err_buf,
    int err_cap) {
    int count = 0;
    hipError_t st = hipGetDeviceCount(&count);
    if (st != hipSuccess || count <= 0) {
        write_hip_err(err_buf, err_cap, "no ROCm HIP devices found", st);
        return -1;
    }

    int chosen = -1;
    if (dev_spec && *dev_spec) {
        if (is_all_digits(dev_spec)) {
            const int idx = std::atoi(dev_spec);
            if (idx < 0 || idx >= count) {
                write_err(err_buf, err_cap, "requested HIP device ordinal out of range");
                return -2;
            }
            chosen = idx;
        } else {
            for (int i = 0; i < count; ++i) {
                hipDeviceProp_t prop{};
                if (hipGetDeviceProperties(&prop, i) == hipSuccess &&
                    (contains_ci(prop.gcnArchName, dev_spec) || contains_ci(prop.name, dev_spec))) {
                    chosen = i;
                    break;
                }
            }
            if (chosen < 0) {
                write_err(err_buf, err_cap, "no HIP device matched TORC_HIP_DEV substring");
                return -3;
            }
        }
    } else {
        // Prefer gfx1151 (Strix Halo iGPU) explicitly so an attached eGPU never contaminates baselines.
        for (int i = 0; i < count; ++i) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, i) == hipSuccess && contains_ci(prop.gcnArchName, "gfx1151")) {
                chosen = i;
                break;
            }
        }
        if (chosen < 0) {
            for (int i = 0; i < count; ++i) {
                hipDeviceProp_t prop{};
                if (hipGetDeviceProperties(&prop, i) == hipSuccess && prop.integrated != 0) {
                    chosen = i;
                    break;
                }
            }
        }
        if (chosen < 0) chosen = 0;
    }

    st = hipSetDevice(chosen);
    if (st != hipSuccess) {
        write_hip_err(err_buf, err_cap, "hipSetDevice failed", st);
        return -4;
    }
    hipDeviceProp_t prop{};
    st = hipGetDeviceProperties(&prop, chosen);
    if (st != hipSuccess) {
        write_hip_err(err_buf, err_cap, "hipGetDeviceProperties failed", st);
        return -5;
    }
    if (out_dev_id) *out_dev_id = chosen;
    if (out_name && name_cap > 0) std::snprintf(out_name, static_cast<size_t>(name_cap), "%s", prop.name);
    if (out_arch && arch_cap > 0) std::snprintf(out_arch, static_cast<size_t>(arch_cap), "%s", prop.gcnArchName);
    if (out_integrated) *out_integrated = prop.integrated;
    if (out_warp_size) *out_warp_size = prop.warpSize;
    g_scratch.dev_id = chosen;
    return 0;
}

int misfit_fitq2_hip_upload_slab(
    const uint32_t* tiles,
    size_t tiles_bytes,
    const float* srow,
    size_t rows_n,
    const uint32_t* svh_bits,
    const uint32_t* svh_zero,
    size_t svh_words,
    void** out_handle,
    char* err_buf,
    int err_cap) {
    if (!tiles || !srow || !out_handle || tiles_bytes == 0 || rows_n == 0) {
        write_err(err_buf, err_cap, "invalid upload_slab arguments");
        return -1;
    }
    auto* slab = new HipSlab();
    auto fail = [&](const char* prefix, hipError_t st) -> int {
        if (slab->d_tiles) (void)hipFree(slab->d_tiles);
        if (slab->d_srow) (void)hipFree(slab->d_srow);
        if (slab->d_svh_bits) (void)hipFree(slab->d_svh_bits);
        if (slab->d_svh_zero) (void)hipFree(slab->d_svh_zero);
        delete slab;
        write_hip_err(err_buf, err_cap, prefix, st);
        return -2;
    };
    hipError_t st = hipMalloc(reinterpret_cast<void**>(&slab->d_tiles), tiles_bytes);
    if (st != hipSuccess) return fail("hipMalloc d_tiles failed", st);
    st = hipMemcpy(slab->d_tiles, tiles, tiles_bytes, hipMemcpyHostToDevice);
    if (st != hipSuccess) return fail("hipMemcpy d_tiles failed", st);

    const size_t srow_bytes = rows_n * sizeof(float);
    st = hipMalloc(reinterpret_cast<void**>(&slab->d_srow), srow_bytes);
    if (st != hipSuccess) return fail("hipMalloc d_srow failed", st);
    st = hipMemcpy(slab->d_srow, srow, srow_bytes, hipMemcpyHostToDevice);
    if (st != hipSuccess) return fail("hipMemcpy d_srow failed", st);

    if (svh_bits && svh_words > 0) {
        const size_t sb = svh_words * sizeof(uint32_t);
        st = hipMalloc(reinterpret_cast<void**>(&slab->d_svh_bits), sb);
        if (st != hipSuccess) return fail("hipMalloc d_svh_bits failed", st);
        st = hipMemcpy(slab->d_svh_bits, svh_bits, sb, hipMemcpyHostToDevice);
        if (st != hipSuccess) return fail("hipMemcpy d_svh_bits failed", st);
    }
    if (svh_zero && svh_words > 0) {
        const size_t sb = svh_words * sizeof(uint32_t);
        st = hipMalloc(reinterpret_cast<void**>(&slab->d_svh_zero), sb);
        if (st != hipSuccess) return fail("hipMalloc d_svh_zero failed", st);
        st = hipMemcpy(slab->d_svh_zero, svh_zero, sb, hipMemcpyHostToDevice);
        if (st != hipSuccess) return fail("hipMemcpy d_svh_zero failed", st);
    }
    *out_handle = slab;
    return 0;
}

void misfit_fitq2_hip_free_slab(void* handle) {
    if (!handle) return;
    auto* slab = static_cast<HipSlab*>(handle);
    if (slab->d_tiles) (void)hipFree(slab->d_tiles);
    if (slab->d_srow) (void)hipFree(slab->d_srow);
    if (slab->d_svh_bits) (void)hipFree(slab->d_svh_bits);
    if (slab->d_svh_zero) (void)hipFree(slab->d_svh_zero);
    delete slab;
}

int misfit_fitq2_hip_matmul_range(
    void* slab_handle,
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
    int err_cap) {
    if (!slab_handle || code_idx < 0 || code_idx > 15 || nt_begin >= nt_end || m <= 0) {
        write_err(err_buf, err_cap, "invalid matmul_range arguments");
        return -1;
    }
    if (!(a8_block == 16 || a8_block == 32 || a8_block == 64 || a8_block == 128) || (cols_k % a8_block) != 0) {
        write_err(err_buf, err_cap, "unsupported a8_block size (expected 16, 32, 64, or 128 dividing K)");
        return -2;
    }
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    if (g_scratch.dev_id >= 0) {
        (void)hipSetDevice(g_scratch.dev_id);
    }
    auto* slab = static_cast<HipSlab*>(slab_handle);
    const int n_blk = cols_k / a8_block;
    const int row_width = (nt_end - nt_begin) * 16;
    const size_t a8_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    const size_t blk_n = static_cast<size_t>(m) * static_cast<size_t>(n_blk);
    const size_t y_n = static_cast<size_t>(m) * static_cast<size_t>(row_width);

    if (!ensure_buf(&g_scratch.d_a8, &g_scratch.a8_cap, a8_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_sx, &g_scratch.sx_cap, blk_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_sum_a, &g_scratch.sum_a_cap, blk_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_y, &g_scratch.y_cap, y_n, err_buf, err_cap)) return -3;

    hipError_t st = hipMemcpy(g_scratch.d_a8, a8_linear, a8_n * sizeof(int8_t), hipMemcpyHostToDevice);
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "hipMemcpy a8 failed", st); return -4; }
    st = hipMemcpy(g_scratch.d_sx, sx, blk_n * sizeof(float), hipMemcpyHostToDevice);
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "hipMemcpy sx failed", st); return -4; }
    st = hipMemcpy(g_scratch.d_sum_a, sum_a, blk_n * sizeof(int32_t), hipMemcpyHostToDevice);
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "hipMemcpy sum_a failed", st); return -4; }

    DISPATCH_CODE_16(
        code_idx, launch_matmul_code, slab, g_scratch.d_a8, g_scratch.d_sx, g_scratch.d_sum_a, g_scratch.d_y,
        m, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, nt_end, row_width);
    st = hipGetLastError();
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "FITQ2 HIP kernel launch failed", st); return -5; }

    int did_epilogue = 0;
    const int r0 = nt_begin * 16;
    const int r1 = nt_end * 16;
    const bool no_reorder = (flags & kReorderMask) == 0u || r0 != 0 || r1 != rows_n;
    const bool has_svh = (slab->d_svh_bits != nullptr || slab->d_svh_zero != nullptr);
    if (no_reorder && rot_out == 128 && (row_width % 128) == 0) {
        fitq2_epilogue_wht128_kernel<<<dim3(row_width / 128, m, 1), dim3(32, 1, 1)>>>(
            g_scratch.d_y, slab->d_svh_bits, slab->d_svh_zero, r0, row_width);
        st = hipGetLastError();
        if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "FITQ2 WHT128 epilogue launch failed", st); return -5; }
        did_epilogue = 1;
    } else if (no_reorder && rot_out <= 1) {
        if (has_svh) {
            const int total = m * row_width;
            fitq2_epilogue_signs_kernel<<<dim3((total + 255) / 256, 1, 1), dim3(256, 1, 1)>>>(
                g_scratch.d_y, slab->d_svh_bits, slab->d_svh_zero, r0, row_width, m);
            st = hipGetLastError();
            if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "FITQ2 sign epilogue launch failed", st); return -5; }
        }
        did_epilogue = 1;
    }

    if (y_stride == row_width && nt_begin == 0) {
        st = hipMemcpy(dst, g_scratch.d_y, y_n * sizeof(float), hipMemcpyDeviceToHost);
    } else {
        st = hipMemcpy2D(
            dst + nt_begin * 16, static_cast<size_t>(y_stride) * sizeof(float),
            g_scratch.d_y, static_cast<size_t>(row_width) * sizeof(float),
            static_cast<size_t>(row_width) * sizeof(float), static_cast<size_t>(m),
            hipMemcpyDeviceToHost);
    }
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "hipMemcpy dst failed", st); return -6; }
    if (out_did_epilogue) *out_did_epilogue = did_epilogue;
    return 0;
}

int misfit_fitq2_hip_raw_mac_s32(
    void* slab_handle,
    int32_t code_idx,
    int32_t rows_n,
    int32_t cols_k,
    int32_t words_per_tile,
    int32_t m,
    const int8_t* a8_linear,
    int32_t* out_s32,
    int32_t use_wmma,
    char* err_buf,
    int err_cap) {
    if (!slab_handle || code_idx < 0 || code_idx > 15 || m <= 0) {
        write_err(err_buf, err_cap, "invalid raw_mac arguments");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    if (g_scratch.dev_id >= 0) {
        (void)hipSetDevice(g_scratch.dev_id);
    }
    auto* slab = static_cast<HipSlab*>(slab_handle);
    const size_t a8_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    const size_t out_n = static_cast<size_t>(m) * static_cast<size_t>(rows_n);
    if (!ensure_buf(&g_scratch.d_a8, &g_scratch.a8_cap, a8_n, err_buf, err_cap)) return -2;
    if (!ensure_buf(&g_scratch.d_out_s32, &g_scratch.out_s32_cap, out_n, err_buf, err_cap)) return -2;
    hipError_t st = hipMemcpy(g_scratch.d_a8, a8_linear, a8_n * sizeof(int8_t), hipMemcpyHostToDevice);
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "hipMemcpy a8 raw_mac failed", st); return -3; }

    DISPATCH_CODE_16(
        code_idx, launch_raw_mac_code, slab, g_scratch.d_a8, g_scratch.d_out_s32,
        m, rows_n, cols_k, words_per_tile, use_wmma);
    st = hipGetLastError();
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "FITQ2 raw_mac launch failed", st); return -4; }
    st = hipMemcpy(out_s32, g_scratch.d_out_s32, out_n * sizeof(int32_t), hipMemcpyDeviceToHost);
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "hipMemcpy raw_mac dst failed", st); return -5; }
    return 0;
}

void misfit_fitq2_hip_reset_scratch() {
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    if (g_scratch.d_a8) { (void)hipFree(g_scratch.d_a8); g_scratch.d_a8 = nullptr; g_scratch.a8_cap = 0; }
    if (g_scratch.d_sx) { (void)hipFree(g_scratch.d_sx); g_scratch.d_sx = nullptr; g_scratch.sx_cap = 0; }
    if (g_scratch.d_sum_a) { (void)hipFree(g_scratch.d_sum_a); g_scratch.d_sum_a = nullptr; g_scratch.sum_a_cap = 0; }
    if (g_scratch.d_y) { (void)hipFree(g_scratch.d_y); g_scratch.d_y = nullptr; g_scratch.y_cap = 0; }
    if (g_scratch.d_out_s32) { (void)hipFree(g_scratch.d_out_s32); g_scratch.d_out_s32 = nullptr; g_scratch.out_s32_cap = 0; }
}

} // extern "C"
