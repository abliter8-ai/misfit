// SPDX-License-Identifier: MIT OR Apache-2.0
// Shared FITQ 2.0 device decode primitives for CUDA backends (sm_61+ / Blackwell sm_120).
// All 16 canonical codebooks (fq0p5..fq6 + plain8) decoded in registers with zero lookup tables.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace fitq2_cu {

constexpr uint32_t FLAG_REORDER_DELTANET_24X3 = 1u << 0;
constexpr uint32_t FLAG_REORDER_DELTANET_12X3 = 1u << 1;
constexpr uint32_t FLAG_REORDER_MASK = FLAG_REORDER_DELTANET_24X3 | FLAG_REORDER_DELTANET_12X3;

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

__device__ __forceinline__ int32_t dot16_dp4a(const uint32_t (&q)[4], uint4 a, int32_t acc) {
    acc = dp4a_u8_s8(q[0], a.x, acc);
    acc = dp4a_u8_s8(q[1], a.y, acc);
    acc = dp4a_u8_s8(q[2], a.z, acc);
    acc = dp4a_u8_s8(q[3], a.w, acc);
    return acc;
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

// Fast path for all KS_C == 8 split-v4 codebooks (fq2=6, fq3=8, fq4=10, fq5=12, fq6=14).
// Since (t + 1) * 8 - 32 = 32*f + 8*i - 24 (mod 512), ALL 4 coarse words of row f depend ONLY on
// two adjacent u32 words: w[(f-1)&15] and w[f] — cutting coarse global loads by 4x (8 -> 2 __ldg)!
template <int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA>
__device__ __forceinline__ void split_v4_ksc8_row_fast(const uint32_t* __restrict__ w, int f, uint32_t (&out)[4]) {
    const uint32_t wm1 = __ldg(&w[(f - 1) & 15]);
    const uint32_t wf0 = __ldg(&w[f]);
    const uint32_t xs[4] = {
        __funnelshift_l(wf0, wm1, 8),
        __funnelshift_l(wf0, wm1, 16),
        __funnelshift_l(wf0, wm1, 24),
        wf0
    };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t x = xs[i];
        const uint32_t a = x * K0_MUL[i];
        uint32_t c = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
        if constexpr (N_NIBBLES == 3) {
            c += (x * K1_MUL[i]) & 0x0F0F0F0Fu;
        } else if constexpr (N_NIBBLES == 4) {
            const uint32_t bw = x * K1_MUL[i];
            c += bw - 15u * ((bw >> 4) & 0x0F0F0F0Fu);
        }
        if constexpr (F_BITS == 0) {
            out[i] = (SC == 1u) ? c : (SC * c);
        } else {
            const int t = 4 * f + i;
            uint32_t fv = 0u;
            if constexpr (F_BITS == 1) {
                const uint32_t wf = __ldg(&w[16 + (t >> 3)]);
                fv = (wf >> uint32_t(t & 7)) & 0x01010101u;
            } else if constexpr (F_BITS == 2) {
                const uint32_t wf = __ldg(&w[16 + (t >> 2)]);
                fv = (wf >> uint32_t(2 * (t & 3))) & 0x03030303u;
            } else if constexpr (F_BITS == 3) {
                const int g = t >> 3;
                const int s = t & 7;
                const uint32_t u0 = __ldg(&w[16 + 3 * g]);
                const uint32_t u1 = __ldg(&w[16 + 3 * g + 1]);
                const uint32_t u2 = __ldg(&w[16 + 3 * g + 2]);
                if (s == 0) fv = u0 & 0x07070707u;
                else if (s == 1) fv = (u0 >> 3) & 0x07070707u;
                else if (s == 2) fv = u1 & 0x07070707u;
                else if (s == 3) fv = (u1 >> 3) & 0x07070707u;
                else if (s == 4) fv = u2 & 0x07070707u;
                else if (s == 5) fv = (u2 >> 3) & 0x07070707u;
                else if (s == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            } else {
                const uint32_t wf = __ldg(&w[16 + (t >> 1)]);
                fv = (t & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
            }
            out[i] = (SC == 1u) ? (c + DELTA * fv) : (SC * c + DELTA * fv);
        }
    }
}

// Compile-time specialized decoder (eliminates switch branch inside hot loops).
template <int CODE_IDX>
__device__ __forceinline__ void decode_row_u32_t(const uint32_t* __restrict__ tw, int f, uint32_t (&out)[4]) {
    if constexpr (CODE_IDX == 0) trellis_v16_row<8, false>(tw, f, out);
    else if constexpr (CODE_IDX == 1) trellis_v16_row<12, true>(tw, f, out);
    else if constexpr (CODE_IDX == 2) trellis_v8_row<8, false>(tw, f, out);
    else if constexpr (CODE_IDX == 3) trellis_v8_row<10, true>(tw, f, out);
    else if constexpr (CODE_IDX == 4) trellis_v8_row<12, true>(tw, f, out);
    else if constexpr (CODE_IDX == 5) split_v4_row<32, 7, 0, 2, 1u, 0u>(tw, f, out);
    else if constexpr (CODE_IDX == 6) split_v4_ksc8_row_fast<0, 3, 1u, 0u>(tw, f, out);
    else if constexpr (CODE_IDX == 7) split_v4_row<32, 10, 0, 3, 1u, 0u>(tw, f, out);
    else if constexpr (CODE_IDX == 8) split_v4_ksc8_row_fast<1, 2, 1u, 8u>(tw, f, out);
    else if constexpr (CODE_IDX == 9) split_v4_row<24, 6, 2, 2, 1u, 4u>(tw, f, out);
    else if constexpr (CODE_IDX == 10) split_v4_ksc8_row_fast<2, 3, 1u, 4u>(tw, f, out);
    else if constexpr (CODE_IDX == 11) split_v4_row<32, 10, 2, 3, 1u, 4u>(tw, f, out);
    else if constexpr (CODE_IDX == 12) split_v4_ksc8_row_fast<3, 3, 4u, 7u>(tw, f, out);
    else if constexpr (CODE_IDX == 13) split_v4_row<24, 6, 4, 3, 3u, 4u>(tw, f, out);
    else if constexpr (CODE_IDX == 14) split_v4_ksc8_row_fast<4, 4, 3u, 4u>(tw, f, out);
    else if constexpr (CODE_IDX == 15) {
        out[0] = __ldg(&tw[4 * f]);
        out[1] = __ldg(&tw[4 * f + 1]);
        out[2] = __ldg(&tw[4 * f + 2]);
        out[3] = __ldg(&tw[4 * f + 3]);
    } else {
        out[0] = out[1] = out[2] = out[3] = 0u;
    }
}

__device__ __forceinline__ void decode_row_u32(int code_idx, const uint32_t* __restrict__ tw, int f, uint32_t (&out)[4]) {
    switch (code_idx) {
        case 0:  decode_row_u32_t<0>(tw, f, out); break;
        case 1:  decode_row_u32_t<1>(tw, f, out); break;
        case 2:  decode_row_u32_t<2>(tw, f, out); break;
        case 3:  decode_row_u32_t<3>(tw, f, out); break;
        case 4:  decode_row_u32_t<4>(tw, f, out); break;
        case 5:  decode_row_u32_t<5>(tw, f, out); break;
        case 6:  decode_row_u32_t<6>(tw, f, out); break;
        case 7:  decode_row_u32_t<7>(tw, f, out); break;
        case 8:  decode_row_u32_t<8>(tw, f, out); break;
        case 9:  decode_row_u32_t<9>(tw, f, out); break;
        case 10: decode_row_u32_t<10>(tw, f, out); break;
        case 11: decode_row_u32_t<11>(tw, f, out); break;
        case 12: decode_row_u32_t<12>(tw, f, out); break;
        case 13: decode_row_u32_t<13>(tw, f, out); break;
        case 14: decode_row_u32_t<14>(tw, f, out); break;
        case 15: decode_row_u32_t<15>(tw, f, out); break;
        default: out[0] = out[1] = out[2] = out[3] = 0u; break;
    }
}

__device__ __forceinline__ int code_words_per_tile(int code_idx) {
    constexpr int W[16] = { 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 64 };
    return (code_idx >= 0 && code_idx < 16) ? W[code_idx] : 0;
}

// Warp-level orthonormal H_128 Walsh-Hadamard transform (32 lanes x 4 elems = 128).
// Butterfly stages 1..2 inside thread registers; stages 4..64 via __shfl_xor_sync.
// ZERO shared memory, ZERO __syncthreads().
__device__ __forceinline__ void wht128_warp_inplace(float (&v)[4], int lane) {
    // Stage h = 1 (pairs (0,1) and (2,3))
    {
        float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
    }
    // Stage h = 2 (pairs (0,2) and (1,3))
    {
        float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
        v[0] = a0 + b0; v[2] = a0 - b0;
        v[1] = a1 + b1; v[3] = a1 - b1;
    }
    // Stages h = 4, 8, 16, 32, 64 -> lane_xor = 1, 2, 4, 8, 16
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const bool hi = (lane & s) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[i], s);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
    constexpr float INV_SQRT128 = 0.08838834764831843f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= INV_SQRT128;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// Fast gelu_tanh matching MISFIT model/src/layers/act.rs
__device__ __forceinline__ float gelu_tanh_f32(float x) {
    const float k = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(k));
}

} // namespace fitq2_cu
