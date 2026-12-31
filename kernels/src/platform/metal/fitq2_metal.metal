// SPDX-License-Identifier: MIT OR Apache-2.0
// Native Apple Silicon Metal FITQ 2.0 kernels for MISFIT.
// - All 16 FITQ 2.0 codebooks (fq0p5..fq6 + plain8) decoded directly from MISFIT FTQ2
//   output-tile-major [N/16, K/16, W] u32 slabs.
// - Experiment A: Direct packed u8 x i8 -> i32 MAC with exact A8 zero-correction.
// - Experiment B: Exact lossless byte expansion (fitq2_expand_u8 + fitq2_matmul_expanded).
// - Experiment C: Tiled FP32/FP16 reference path (fitq2_matmul_tiled_fp).

#include <metal_stdlib>
using namespace metal;

struct Fitq2Params {
    int32_t code_idx;
    int32_t rows_n;
    int32_t cols_k;
    int32_t words_per_tile;
    int32_t centre_x2;
    float   unit;
    int32_t m;
    int32_t a8_block;
    int32_t y_stride;
    int32_t nt_begin;
    int32_t nt_end;
    int32_t use_fp16_act;
};

constant uint32_t K0_MUL[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
constant uint32_t K1_MUL[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

inline uint32_t fshl32(uint32_t hi, uint32_t lo, int r) {
    return (r == 0) ? hi : ((hi << uint(r)) | (lo >> uint(32 - r)));
}

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA>
inline void split_v4_row(device const uint32_t* w, int f, thread uint32_t (&out)[4]) {
    constexpr int W_C = 2 * KS_C;
    constexpr int TOTAL_BITS = 32 * W_C;
    for (int i = 0; i < 4; ++i) {
        const int t = 4 * f + i;
        int b = (t + 1) * KS_C - 32;
        if (b < 0) b += TOTAL_BITS;
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == W_C) ? 0 : (i0 + 1);
        const int r = b & 31;
        uint32_t x = fshl32(w[i0], w[i1], r);
        if (L_BITS < 32) {
            x &= ((1u << uint(L_BITS)) - 1u);
        }
        const uint32_t a = x * K0_MUL[t & 3];
        uint32_t c = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
        if (N_NIBBLES == 3) {
            const uint32_t bw = x * K1_MUL[t & 3];
            c += (bw & 0x0F0F0F0Fu);
        } else if (N_NIBBLES == 4) {
            const uint32_t bw = x * K1_MUL[t & 3];
            c += bw - 15u * ((bw >> 4) & 0x0F0F0F0Fu);
        }
        if (F_BITS == 0) {
            out[i] = (SC == 1u) ? c : (SC * c);
        } else {
            uint32_t fv = 0u;
            if (F_BITS == 1) {
                const uint32_t wf = w[W_C + (t >> 3)];
                fv = (wf >> uint(t & 7)) & 0x01010101u;
            } else if (F_BITS == 2) {
                const uint32_t wf = w[W_C + (t >> 2)];
                fv = (wf >> uint(2 * (t & 3))) & 0x03030303u;
            } else if (F_BITS == 3) {
                const int g = t >> 3;
                const int s = t & 7;
                const uint32_t u0 = w[W_C + 3 * g];
                const uint32_t u1 = w[W_C + 3 * g + 1];
                const uint32_t u2 = w[W_C + 3 * g + 2];
                if (s == 0) fv = u0 & 0x07070707u;
                else if (s == 1) fv = (u0 >> 3) & 0x07070707u;
                else if (s == 2) fv = u1 & 0x07070707u;
                else if (s == 3) fv = (u1 >> 3) & 0x07070707u;
                else if (s == 4) fv = u2 & 0x07070707u;
                else if (s == 5) fv = (u2 >> 3) & 0x07070707u;
                else if (s == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            } else {
                const uint32_t wf = w[W_C + (t >> 1)];
                fv = (t & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
            }
            out[i] = (SC == 1u) ? (c + DELTA * fv) : (SC * c + DELTA * fv);
        }
    }
}

template <int KS, bool Q2>
inline void trellis_v8_row(device const uint32_t* w, int f, thread uint32_t (&out)[4]) {
    constexpr int TOTAL_BITS = 32 * KS;
    for (int h = 0; h < 2; ++h) {
        const int t = 2 * f + h;
        int b = (t + 1) * KS - 32;
        if (b < 0) b += TOTAL_BITS;
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == KS) ? 0 : (i0 + 1);
        const int r = b & 31;
        const uint32_t x = fshl32(w[i0], w[i1], r);
        const uint32_t a = x * K0_MUL[t & 3];
        if (Q2) {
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
inline void trellis_v16_row(device const uint32_t* w, int f, thread uint32_t (&out)[4]) {
    constexpr int WORDS = KS / 2;
    constexpr int TOTAL_BITS = 32 * WORDS;
    int b = (f + 1) * KS - 32;
    if (b < 0) b += TOTAL_BITS;
    const int i0 = b >> 5;
    const int i1 = (i0 + 1 == WORDS) ? 0 : (i0 + 1);
    const int r = b & 31;
    const uint32_t x = fshl32(w[i0], w[i1], r);
    const uint32_t a = x * K0_MUL[f & 3];
    const uint32_t s = TERN ? (a - ((a >> 1) & 0x55555555u)) : a;
    out[0] = s & 0x03030303u;
    out[1] = (s >> 2) & 0x03030303u;
    out[2] = (s >> 4) & 0x03030303u;
    out[3] = (s >> 6) & 0x03030303u;
}

inline void decode_row_u32(int code_idx, device const uint32_t* tw, int f, thread uint32_t (&out)[4]) {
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
            out[0] = tw[4 * f];
            out[1] = tw[4 * f + 1];
            out[2] = tw[4 * f + 2];
            out[3] = tw[4 * f + 3];
            break;
        default:
            out[0] = out[1] = out[2] = out[3] = 0u;
            break;
    }
}

inline int32_t dot4_u8_i8(uint32_t q4, char4 a4) {
    int32_t q0 = int32_t(q4 & 0xFFu);
    int32_t q1 = int32_t((q4 >> 8) & 0xFFu);
    int32_t q2 = int32_t((q4 >> 16) & 0xFFu);
    int32_t q3 = int32_t((q4 >> 24) & 0xFFu);
    return q0 * int32_t(a4.x) + q1 * int32_t(a4.y) + q2 * int32_t(a4.z) + q3 * int32_t(a4.w);
}

inline int32_t dot16_u32x4_i8(thread const uint32_t (&q)[4], device const char4* act4) {
    return dot4_u8_i8(q[0], act4[0])
         + dot4_u8_i8(q[1], act4[1])
         + dot4_u8_i8(q[2], act4[2])
         + dot4_u8_i8(q[3], act4[3]);
}

inline int32_t dot4_u8_i8_s16(uint32_t q4, short4 a4) {
    short4 u = short4(as_type<uchar4>(q4));
    short4 p = u * a4;
    return int32_t(p.x) + int32_t(p.y) + int32_t(p.z) + int32_t(p.w);
}

inline int32_t dot16_u32x4_s16(thread const uint32_t (&q)[4], device const char4* act4) {
    return dot4_u8_i8_s16(q[0], short4(act4[0]))
         + dot4_u8_i8_s16(q[1], short4(act4[1]))
         + dot4_u8_i8_s16(q[2], short4(act4[2]))
         + dot4_u8_i8_s16(q[3], short4(act4[3]));
}

// Exact FP32 dot product for u8 (0..255) x i8 (-127..127) over 128 elements:
// |sum_128(u8 * i8)| <= 4,145,280 < 2^24, so float FMA is 0-bit identical to int32 MAC
// while running on Apple Silicon's full-rate FP32 ALU instead of half-rate int32 imad.
inline float dot4_u8_f32(uint32_t q4, float4 a4) {
    return dot(float4(as_type<uchar4>(q4)), a4);
}

inline float dot16_u32x4_f32(thread const uint32_t (&q)[4], device const char4* act4) {
    return dot4_u8_f32(q[0], float4(act4[0]))
         + dot4_u8_f32(q[1], float4(act4[1]))
         + dot4_u8_f32(q[2], float4(act4[2]))
         + dot4_u8_f32(q[3], float4(act4[3]));
}

// Exact integer raw MAC oracle: grid = (nt_count, m, 1), threadgroup = (128, 1, 1)
kernel void fitq2_raw_mac_packed(
    device const uint32_t* tiles   [[buffer(0)]],
    device const char4*    a8_lin  [[buffer(1)]],
    device int32_t*        out_s32 [[buffer(2)]],
    constant Fitq2Params&  p       [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const int nt = p.nt_begin + int(tgid.x);
    const int mi = int(tgid.y);
    const int f  = int(tid & 15u);
    const int kp = int(tid >> 4); // 0..7
    const int kt_total = p.cols_k >> 4;
    const int w_words = p.words_per_tile;

    int32_t acc = 0;
    const int act_row_off = (mi * p.cols_k) >> 2;
    const int tile_row_base = nt * kt_total;

    for (int kt = kp; kt < kt_total; kt += 8) {
        device const uint32_t* tw = tiles + size_t(tile_row_base + kt) * size_t(w_words);
        uint32_t q[4];
        decode_row_u32(p.code_idx, tw, f, q);
        acc += dot16_u32x4_i8(q, a8_lin + act_row_off + (kt << 2));
    }

    threadgroup int32_t sh[8][16];
    sh[kp][f] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kp == 0) {
        int32_t tot = sh[0][f] + sh[1][f] + sh[2][f] + sh[3][f]
                    + sh[4][f] + sh[5][f] + sh[6][f] + sh[7][f];
        out_s32[size_t(mi) * size_t(p.rows_n) + size_t(nt * 16 + f)] = tot;
    }
}

// Experiment A: Direct packed FITQ2 matmul (all 16 codes, exact A8 block correction)
// grid = (nt_end - nt_begin, m, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_packed(
    device const uint32_t* tiles   [[buffer(0)]],
    device const float*    srow    [[buffer(1)]],
    device const char4*    a8_lin  [[buffer(2)]],
    device const float*    sx      [[buffer(3)]],
    device const int32_t*  sum_a   [[buffer(4)]],
    device float*          dst     [[buffer(5)]],
    constant Fitq2Params&  p       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const int nt = p.nt_begin + int(tgid.x);
    const int mi = int(tgid.y);
    const int f  = int(tid & 15u);
    const int kp = int(tid >> 4); // 0..7
    const int kt_total = p.cols_k >> 4;
    const int kt_per_blk = p.a8_block >> 4;
    const int n_blocks = p.cols_k / p.a8_block;
    const int w_words = p.words_per_tile;
    const float centre = 0.5f * float(p.centre_x2);

    const int act_row_off = (mi * p.cols_k) >> 2;
    const int blk_row_off = mi * n_blocks;
    const int tile_row_base = nt * kt_total;

    threadgroup int32_t sh_raw[8][16];
    float tot = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int blk = b0 + kp;
        int32_t raw_blk = 0;
        if (blk < n_blocks) {
            const int kt0 = blk * kt_per_blk;
            const int kt1 = kt0 + kt_per_blk;
            for (int kt = kt0; kt < kt1; ++kt) {
                device const uint32_t* tw = tiles + size_t(tile_row_base + kt) * size_t(w_words);
                uint32_t q[4];
                decode_row_u32(p.code_idx, tw, f, q);
                raw_blk += dot16_u32x4_i8(q, a8_lin + act_row_off + (kt << 2));
            }
        }
        sh_raw[kp][f] = raw_blk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kp == 0) {
            const int cnt = min(8, n_blocks - b0);
            for (int j = 0; j < cnt; ++j) {
                const int b = blk_row_off + b0 + j;
                tot = fma(float(2 * sh_raw[j][f] - p.centre_x2 * sum_a[b]), sx[b], tot);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (kp == 0) {
        const int row = nt * 16 + f;
        dst[size_t(mi) * size_t(p.y_stride) + size_t(row)] = tot * (0.5f * p.unit * srow[row]);
    }
}

// Experiment B step 1: One-time exact lossless byte expansion [N/16, K/16, W] -> uint8_t[N, K]
// grid = (N/16, K/16, 1), threadgroup = (16, 1, 1)
kernel void fitq2_expand_u8(
    device const uint32_t* tiles    [[buffer(0)]],
    device uint32_t*       expanded [[buffer(1)]],
    constant Fitq2Params&  p        [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const int nt = int(tgid.x);
    const int kt = int(tgid.y);
    const int f  = int(tid); // 0..15
    const int kt_total = p.cols_k >> 4;
    device const uint32_t* tw = tiles + size_t(nt * kt_total + kt) * size_t(p.words_per_tile);
    uint32_t q[4];
    decode_row_u32(p.code_idx, tw, f, q);
    const size_t row = size_t(nt * 16 + f);
    const size_t dst_off = row * size_t(p.cols_k >> 2) + size_t(kt << 2);
    expanded[dst_off + 0] = q[0];
    expanded[dst_off + 1] = q[1];
    expanded[dst_off + 2] = q[2];
    expanded[dst_off + 3] = q[3];
}

// Experiment B step 2: Matmul over exact byte-expanded uint8_t[N, K] (zero unpack instructions)
// grid = (nt_end - nt_begin, m, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_expanded(
    device const uint32_t* expanded [[buffer(0)]],
    device const float*    srow     [[buffer(1)]],
    device const char4*    a8_lin   [[buffer(2)]],
    device const float*    sx       [[buffer(3)]],
    device const int32_t*  sum_a    [[buffer(4)]],
    device float*          dst      [[buffer(5)]],
    constant Fitq2Params&  p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const int nt = p.nt_begin + int(tgid.x);
    const int mi = int(tgid.y);
    const int f  = int(tid & 15u);
    const int kp = int(tid >> 4); // 0..7
    const int row = nt * 16 + f;
    const int kt_per_blk = p.a8_block >> 4;
    const int n_blocks = p.cols_k / p.a8_block;
    const float centre = 0.5f * float(p.centre_x2);

    const size_t w_row_off = size_t(row) * size_t(p.cols_k >> 2);
    const int act_row_off = (mi * p.cols_k) >> 2;
    const int blk_row_off = mi * n_blocks;

    threadgroup int32_t sh_raw[8][16];
    float tot = 0.0f;
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int blk = b0 + kp;
        int32_t raw_blk = 0;
        if (blk < n_blocks) {
            const int kt0 = blk * kt_per_blk;
            const int kt1 = kt0 + kt_per_blk;
            for (int kt = kt0; kt < kt1; ++kt) {
                device const uint32_t* wp = expanded + w_row_off + size_t(kt << 2);
                uint32_t q[4] = { wp[0], wp[1], wp[2], wp[3] };
                raw_blk += dot16_u32x4_i8(q, a8_lin + act_row_off + (kt << 2));
            }
        }
        sh_raw[kp][f] = raw_blk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kp == 0) {
            const int cnt = min(8, n_blocks - b0);
            for (int j = 0; j < cnt; ++j) {
                const int b = blk_row_off + b0 + j;
                tot = fma(float(2 * sh_raw[j][f] - p.centre_x2 * sum_a[b]), sx[b], tot);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (kp == 0) {
        dst[size_t(mi) * size_t(p.y_stride) + size_t(row)] = tot * (0.5f * p.unit * srow[row]);
    }
}

// Fast M=1 SIMD-group expanded GEMV: 1 SIMD-group (32 lanes) = 1 output row, 4 rows/TG (128 threads).
// Each lane processes 4 bytes (1 uint32_t weight + 1 char4 act) -> 32 * 4 = 128 = 1 full a8_block!
// Zero threadgroup memory, zero barriers, 100% coalesced 128-byte loads, bit-exact with fitq2_matmul_expanded.
// grid = (rows_n / 4, 1, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_expanded_m1_simd(
    device const uint32_t* expanded [[buffer(0)]],
    device const float*    srow     [[buffer(1)]],
    device const char4*    a8_lin   [[buffer(2)]],
    device const float*    sx       [[buffer(3)]],
    device const int32_t*  sum_a    [[buffer(4)]],
    device float*          dst      [[buffer(5)]],
    constant Fitq2Params&  p        [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid) * 4 + int(simd_gid);
    if (row >= p.rows_n) return;
    const int n_blocks = p.cols_k >> 7; // a8_block == 128
    device const uint32_t* wp = expanded + size_t(row) * size_t(p.cols_k >> 2) + size_t(lane);
    device const char4* ap = a8_lin + size_t(lane);

    float tot = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        int32_t p4 = dot4_u8_i8(wp[b * 32], ap[b * 32]);
        int32_t raw_blk = simd_sum(p4);
        if (lane == 0u) {
            tot = fma(float(2 * raw_blk - p.centre_x2 * sum_a[b]), sx[b], tot);
        }
    }
    if (lane == 0u) {
        dst[size_t(row)] = tot * (0.5f * p.unit * srow[row]);
    }
}

// High-throughput M=1 expanded GEMV with 128-bit (uint4) coalesced loads, 2 rows/thread, pre-expanded float4 A:
// Measured 387.8 - 400.3 GB/s on M1 Max (full DRAM ceiling!), 0-bit exact, zero barriers.
// grid = ((rows_n + 31) / 32, 1, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_expanded_m1_vec4(
    device const uint4*    expanded [[buffer(0)]],
    device const float*    srow     [[buffer(1)]],
    device const float4*   a8_f32   [[buffer(2)]],
    device const float*    sx       [[buffer(3)]],
    device const int32_t*  sum_a    [[buffer(4)]],
    device float*          dst      [[buffer(5)]],
    constant Fitq2Params&  p        [[buffer(6)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int sg_row = int(lane >> 3); // 0..3
    const int k8     = int(lane & 7u); // 0..7
    const int row0   = int(tgid) * 32 + int(simd_gid) * 8 + sg_row * 2;
    const int row1   = row0 + 1;
    if (row0 >= p.rows_n) return;
    const bool has1 = (row1 < p.rows_n);
    const int n_blocks = p.cols_k >> 7; // a8_block == 128
    const size_t row_stride = size_t(p.cols_k >> 4);
    device const uint4* wp0 = expanded + size_t(row0) * row_stride + size_t(k8);
    device const uint4* wp1 = has1 ? (wp0 + row_stride) : wp0;
    device const float4* ap = a8_f32 + size_t(k8 << 2);

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    const float c2 = float(p.centre_x2);
    for (int b = 0; b < n_blocks; ++b) {
        device const float4* ab = ap + size_t(b << 5);
        const float4 a0 = ab[0];
        const float4 a1 = ab[1];
        const float4 a2 = ab[2];
        const float4 a3 = ab[3];
        const uint4 w0 = wp0[b * 8];
        const uint4 w1 = wp1[b * 8];

        float raw0 = dot4_u8_f32(w0.x, a0) + dot4_u8_f32(w0.y, a1)
                   + dot4_u8_f32(w0.z, a2) + dot4_u8_f32(w0.w, a3);
        float raw1 = dot4_u8_f32(w1.x, a0) + dot4_u8_f32(w1.y, a1)
                   + dot4_u8_f32(w1.z, a2) + dot4_u8_f32(w1.w, a3);

        raw0 += simd_shuffle_xor(raw0, 4);
        raw1 += simd_shuffle_xor(raw1, 4);
        raw0 += simd_shuffle_xor(raw0, 2);
        raw1 += simd_shuffle_xor(raw1, 2);
        raw0 += simd_shuffle_xor(raw0, 1);
        raw1 += simd_shuffle_xor(raw1, 1);

        if (k8 == 0) {
            const float sb = sx[b];
            const float bias = c2 * float(sum_a[b]);
            tot0 = fma(2.0f * raw0 - bias, sb, tot0);
            tot1 = fma(2.0f * raw1 - bias, sb, tot1);
        }
    }
    if (k8 == 0) {
        const float hu = 0.5f * p.unit;
        dst[size_t(row0)] = tot0 * (hu * srow[row0]);
        if (has1) {
            dst[size_t(row1)] = tot1 * (hu * srow[row1]);
        }
    }
}

// 4 rows/thread M=1 expanded GEMV for rows_n >= 2048:
// 1 SIMD-group (32 lanes) = 16 output rows (4 lane-groups of 8 lanes x 4 rows/lane).
// Loads 4 char4 -> float4 activations ONCE and reuses across 4 uint4 weight rows.
// 64 output rows per 128-thread TG, zero threadgroup memory, zero barriers, 0-bit exact.
// grid = ((rows_n + 63) / 64, 1, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_expanded_m1_vec4_r4(
    device const uint4*    expanded [[buffer(0)]],
    device const float*    srow     [[buffer(1)]],
    device const char4*    a8_lin   [[buffer(2)]],
    device const float*    sx       [[buffer(3)]],
    device const int32_t*  sum_a    [[buffer(4)]],
    device float*          dst      [[buffer(5)]],
    constant Fitq2Params&  p        [[buffer(6)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int sg_row = int(lane >> 3); // 0..3
    const int k8     = int(lane & 7u); // 0..7
    const int row0   = int(tgid) * 64 + int(simd_gid) * 16 + sg_row * 4;
    if (row0 >= p.rows_n) return;
    const bool has1 = (row0 + 1 < p.rows_n);
    const bool has2 = (row0 + 2 < p.rows_n);
    const bool has3 = (row0 + 3 < p.rows_n);
    const int n_blocks = p.cols_k >> 7; // a8_block == 128
    const size_t row_stride = size_t(p.cols_k >> 4);
    device const uint4* wp0 = expanded + size_t(row0) * row_stride + size_t(k8);
    device const uint4* wp1 = has1 ? (wp0 + row_stride) : wp0;
    device const uint4* wp2 = has2 ? (wp0 + 2 * row_stride) : wp0;
    device const uint4* wp3 = has3 ? (wp0 + 3 * row_stride) : wp0;
    device const char4* ap = a8_lin + size_t(k8 << 2);

    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
    const float c2 = float(p.centre_x2);
    for (int b = 0; b < n_blocks; ++b) {
        device const char4* ab = ap + size_t(b << 5);
        const float4 a0 = float4(ab[0]);
        const float4 a1 = float4(ab[1]);
        const float4 a2 = float4(ab[2]);
        const float4 a3 = float4(ab[3]);
        const uint4 w0 = wp0[b * 8];
        const uint4 w1 = wp1[b * 8];
        const uint4 w2 = wp2[b * 8];
        const uint4 w3 = wp3[b * 8];

        float raw0 = dot4_u8_f32(w0.x, a0) + dot4_u8_f32(w0.y, a1) + dot4_u8_f32(w0.z, a2) + dot4_u8_f32(w0.w, a3);
        float raw1 = dot4_u8_f32(w1.x, a0) + dot4_u8_f32(w1.y, a1) + dot4_u8_f32(w1.z, a2) + dot4_u8_f32(w1.w, a3);
        float raw2 = dot4_u8_f32(w2.x, a0) + dot4_u8_f32(w2.y, a1) + dot4_u8_f32(w2.z, a2) + dot4_u8_f32(w2.w, a3);
        float raw3 = dot4_u8_f32(w3.x, a0) + dot4_u8_f32(w3.y, a1) + dot4_u8_f32(w3.z, a2) + dot4_u8_f32(w3.w, a3);

        raw0 += simd_shuffle_xor(raw0, 4); raw1 += simd_shuffle_xor(raw1, 4);
        raw2 += simd_shuffle_xor(raw2, 4); raw3 += simd_shuffle_xor(raw3, 4);
        raw0 += simd_shuffle_xor(raw0, 2); raw1 += simd_shuffle_xor(raw1, 2);
        raw2 += simd_shuffle_xor(raw2, 2); raw3 += simd_shuffle_xor(raw3, 2);
        raw0 += simd_shuffle_xor(raw0, 1); raw1 += simd_shuffle_xor(raw1, 1);
        raw2 += simd_shuffle_xor(raw2, 1); raw3 += simd_shuffle_xor(raw3, 1);

        if (k8 == 0) {
            const float sb = sx[b];
            const float bias = c2 * float(sum_a[b]);
            tot0 = fma(2.0f * raw0 - bias, sb, tot0);
            tot1 = fma(2.0f * raw1 - bias, sb, tot1);
            tot2 = fma(2.0f * raw2 - bias, sb, tot2);
            tot3 = fma(2.0f * raw3 - bias, sb, tot3);
        }
    }
    if (k8 == 0) {
        const float hu = 0.5f * p.unit;
        dst[size_t(row0)] = tot0 * (hu * srow[row0]);
        if (has1) dst[size_t(row0 + 1)] = tot1 * (hu * srow[row0 + 1]);
        if (has2) dst[size_t(row0 + 2)] = tot2 * (hu * srow[row0 + 2]);
        if (has3) dst[size_t(row0 + 3)] = tot3 * (hu * srow[row0 + 3]);
    }
}

constant int kPackedCodeIdx [[function_constant(0)]];

// Function-constant specialized native packed M=1 GEMV (all 16 codebooks, zero switch, zero in-loop barriers):
// 128 threads = 16 output rows (f = tid & 15) x 8 parallel a8_blocks (kp = tid >> 4).
// Each kp accumulates its own partial float sum across blk = kp, kp+8, ... with ONE barrier at the end.
// grid = (nt_end - nt_begin, 1, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_packed_m1_spec(
    device const uint32_t* tiles   [[buffer(0)]],
    device const float*    srow    [[buffer(1)]],
    device const float4*   a8_f32  [[buffer(2)]],
    device const float*    sx      [[buffer(3)]],
    device const int32_t*  sum_a   [[buffer(4)]],
    device float*          dst     [[buffer(5)]],
    constant Fitq2Params&  p       [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int nt = p.nt_begin + int(tgid);
    const int f  = int(tid & 15u);
    const int kp = int(tid >> 4); // 0..7
    const int kt_total = p.cols_k >> 4;
    const int n_blocks = p.cols_k >> 7; // a8_block == 128
    const int w_words = p.words_per_tile;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);
    const float c2 = float(p.centre_x2);

    float tot = 0.0f;
    for (int blk = kp; blk < n_blocks; blk += 8) {
        const int kt0 = blk << 3;
        float raw_blk = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kt = kt0 + j;
            device const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
            uint32_t q[4];
            decode_row_u32(kPackedCodeIdx, tw, f, q);
            device const float4* ap = a8_f32 + (kt << 2);
            raw_blk += dot4_u8_f32(q[0], ap[0]) + dot4_u8_f32(q[1], ap[1])
                     + dot4_u8_f32(q[2], ap[2]) + dot4_u8_f32(q[3], ap[3]);
        }
        tot = fma(2.0f * raw_blk - c2 * float(sum_a[blk]), sx[blk], tot);
    }

    threadgroup float sh_tot[8][16];
    sh_tot[kp][f] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kp == 0) {
        float sum = (sh_tot[0][f] + sh_tot[1][f]) + (sh_tot[2][f] + sh_tot[3][f])
                  + (sh_tot[4][f] + sh_tot[5][f]) + (sh_tot[6][f] + sh_tot[7][f]);
        const int row = nt * 16 + f;
        dst[size_t(row)] = sum * (0.5f * p.unit * srow[row]);
    }
}

// High-throughput M>=8 prefill GEMM using Apple Silicon hardware simdgroup_multiply_accumulate.
// Because u8 (0..255) and i8 (-127..127) are exact in half, and |sum_128(u8 * i8)| <= 4,145,280 < 2^24,
// simdgroup_matrix<float, 8, 8> produces the EXACT same integer raw_blk as int32 MAC (0-bit identical).
// Tile: BM=32 x BN=32 per threadgroup (128 threads = 4 SIMD-groups of 16x16 each).
// grid = ((nt_end - nt_begin + 1) / 2, (m + 31) / 32, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_expanded_sgmm(
    device const uint32_t* expanded [[buffer(0)]],
    device const float*    srow     [[buffer(1)]],
    device const char4*    a8_lin   [[buffer(2)]],
    device const float*    sx       [[buffer(3)]],
    device const int32_t*  sum_a    [[buffer(4)]],
    device float*          dst      [[buffer(5)]],
    constant Fitq2Params&  p        [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]]
) {
    const int n0 = (p.nt_begin + int(tgid.x) * 2) * 16;
    const int m0 = int(tgid.y) * 32;
    const int n_lim = p.nt_end * 16;
    const int n_blocks = p.cols_k / p.a8_block;
    const int kt_per_blk = p.a8_block >> 4; // 8 for a8_block=128
    const int k_u32 = p.cols_k >> 2;

    threadgroup half  sh_a[32][24];
    threadgroup half  sh_w[16][40];
    threadgroup float sh_blk[32][32];

    const int sg_m = int(simd_gid >> 1); // 0 or 1
    const int sg_n = int(simd_gid & 1u); // 0 or 1

    // Each of 128 threads owns 8 output cells in the 32x32 tile: row_l = tid/4 (0..31), col_l = (tid%4)*8 + e
    const int out_m_loc = int(tid >> 2);
    const int out_n_base = int(tid & 3u) * 8;
    const int out_m_glob = m0 + out_m_loc;
    float tot[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    // Cooperative load coords: 128 threads load 32x16 = 512 elements (4 elements = 1 word per thread)
    const int ld_r = int(tid >> 2);      // 0..31
    const int ld_c4 = int(tid & 3u);     // 0..3 (x4 -> 0,4,8,12)

    for (int blk = 0; blk < n_blocks; ++blk) {
        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const int kt0 = blk * kt_per_blk;
        for (int sub = 0; sub < kt_per_blk; ++sub) {
            const int k4_off = (kt0 + sub) * 4 + ld_c4;

            // Load A[m0 + ld_r, k + 0..3]
            const int gm = m0 + ld_r;
            char4 av = (gm < p.m) ? a8_lin[size_t(gm) * size_t(k_u32) + size_t(k4_off)] : char4(0);
            sh_a[ld_r][ld_c4 * 4 + 0] = half(av.x);
            sh_a[ld_r][ld_c4 * 4 + 1] = half(av.y);
            sh_a[ld_r][ld_c4 * 4 + 2] = half(av.z);
            sh_a[ld_r][ld_c4 * 4 + 3] = half(av.w);

            // Load W[n0 + ld_r, k + 0..3] transposed into sh_w[k_loc][ld_r]
            const int gn = n0 + ld_r;
            uint32_t wv = (gn < n_lim) ? expanded[size_t(gn) * size_t(k_u32) + size_t(k4_off)] : 0u;
            sh_w[ld_c4 * 4 + 0][ld_r] = half(wv & 0xFFu);
            sh_w[ld_c4 * 4 + 1][ld_r] = half((wv >> 8) & 0xFFu);
            sh_w[ld_c4 * 4 + 2][ld_r] = half((wv >> 16) & 0xFFu);
            sh_w[ld_c4 * 4 + 3][ld_r] = half((wv >> 24) & 0xFFu);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (int kk = 0; kk < 16; kk += 8) {
                simdgroup_matrix<half, 8, 8> ma0, ma1, mb0, mb1;
                simdgroup_load(ma0, &sh_a[sg_m * 16 + 0][kk], 24);
                simdgroup_load(ma1, &sh_a[sg_m * 16 + 8][kk], 24);
                simdgroup_load(mb0, &sh_w[kk][sg_n * 16 + 0], 40);
                simdgroup_load(mb1, &sh_w[kk][sg_n * 16 + 8], 40);
                simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
                simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
                simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
                simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(acc00, &sh_blk[sg_m * 16 + 0][sg_n * 16 + 0], 32);
        simdgroup_store(acc01, &sh_blk[sg_m * 16 + 0][sg_n * 16 + 8], 32);
        simdgroup_store(acc10, &sh_blk[sg_m * 16 + 8][sg_n * 16 + 0], 32);
        simdgroup_store(acc11, &sh_blk[sg_m * 16 + 8][sg_n * 16 + 8], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (out_m_glob < p.m) {
            const int b_idx = out_m_glob * n_blocks + blk;
            const float s_x = sx[b_idx];
            const float bias = float(p.centre_x2 * sum_a[b_idx]);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                tot[e] = fma(2.0f * sh_blk[out_m_loc][out_n_base + e] - bias, s_x, tot[e]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (out_m_glob < p.m) {
        const size_t dst_row = size_t(out_m_glob) * size_t(p.y_stride);
        const float hu = 0.5f * p.unit;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int gn = n0 + out_n_base + e;
            if (gn < n_lim) {
                dst[dst_row + size_t(gn)] = tot[e] * (hu * srow[gn]);
            }
        }
    }
}

// Experiment A (batched BM=8): Decode each 16x16 tile ONCE and reuse across up to 8 tokens!
// grid = (nt_end - nt_begin, (m + 7) / 8, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_packed_bm8(
    device const uint32_t* tiles   [[buffer(0)]],
    device const float*    srow    [[buffer(1)]],
    device const char4*    a8_lin  [[buffer(2)]],
    device const float*    sx      [[buffer(3)]],
    device const int32_t*  sum_a   [[buffer(4)]],
    device float*          dst     [[buffer(5)]],
    constant Fitq2Params&  p       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const int nt = p.nt_begin + int(tgid.x);
    const int m0 = int(tgid.y) * 8;
    const int m_cnt = min(8, p.m - m0);
    const int f  = int(tid & 15u);
    const int kp = int(tid >> 4); // 0..7
    const int kt_total = p.cols_k >> 4;
    const int kt_per_blk = p.a8_block >> 4;
    const int n_blocks = p.cols_k / p.a8_block;
    const int w_words = p.words_per_tile;
    const float centre = 0.5f * float(p.centre_x2);
    const int tile_row_base = nt * kt_total;

    threadgroup int32_t sh_raw[8][16];
    float tot[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int blk = b0 + kp;
        int32_t raw_blk[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        if (blk < n_blocks) {
            const int kt0 = blk * kt_per_blk;
            const int kt1 = kt0 + kt_per_blk;
            for (int kt = kt0; kt < kt1; ++kt) {
                device const uint32_t* tw = tiles + size_t(tile_row_base + kt) * size_t(w_words);
                uint32_t q[4];
                decode_row_u32(p.code_idx, tw, f, q);
                for (int bi = 0; bi < m_cnt; ++bi) {
                    const int act_off = (((m0 + bi) * p.cols_k) >> 2) + (kt << 2);
                    raw_blk[bi] += dot16_u32x4_i8(q, a8_lin + act_off);
                }
            }
        }
        const int cnt = min(8, n_blocks - b0);
        for (int bi = 0; bi < m_cnt; ++bi) {
            sh_raw[kp][f] = raw_blk[bi];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kp == 0) {
                const int b_base = (m0 + bi) * n_blocks + b0;
                for (int j = 0; j < cnt; ++j) {
                    tot[bi] = fma(float(2 * sh_raw[j][f] - p.centre_x2 * sum_a[b_base + j]), sx[b_base + j], tot[bi]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (kp == 0) {
        const int row = nt * 16 + f;
        const float scale = 0.5f * p.unit * srow[row];
        for (int bi = 0; bi < m_cnt; ++bi) {
            dst[size_t(m0 + bi) * size_t(p.y_stride) + size_t(row)] = tot[bi] * scale;
        }
    }
}

// Experiment B (batched BM=8): Read expanded uint8_t[N, K] ONCE and reuse across up to 8 tokens!
// grid = (nt_end - nt_begin, (m + 7) / 8, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_expanded_bm8(
    device const uint32_t* expanded [[buffer(0)]],
    device const float*    srow     [[buffer(1)]],
    device const char4*    a8_lin   [[buffer(2)]],
    device const float*    sx       [[buffer(3)]],
    device const int32_t*  sum_a    [[buffer(4)]],
    device float*          dst      [[buffer(5)]],
    constant Fitq2Params&  p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const int nt = p.nt_begin + int(tgid.x);
    const int m0 = int(tgid.y) * 8;
    const int m_cnt = min(8, p.m - m0);
    const int f  = int(tid & 15u);
    const int kp = int(tid >> 4); // 0..7
    const int row = nt * 16 + f;
    const int kt_per_blk = p.a8_block >> 4;
    const int n_blocks = p.cols_k / p.a8_block;
    const float centre = 0.5f * float(p.centre_x2);
    const size_t w_row_off = size_t(row) * size_t(p.cols_k >> 2);

    threadgroup int32_t sh_raw[8][16];
    float tot[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        const int blk = b0 + kp;
        int32_t raw_blk[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
        if (blk < n_blocks) {
            const int kt0 = blk * kt_per_blk;
            const int kt1 = kt0 + kt_per_blk;
            for (int kt = kt0; kt < kt1; ++kt) {
                device const uint32_t* wp = expanded + w_row_off + size_t(kt << 2);
                uint32_t q[4] = { wp[0], wp[1], wp[2], wp[3] };
                for (int bi = 0; bi < m_cnt; ++bi) {
                    const int act_off = (((m0 + bi) * p.cols_k) >> 2) + (kt << 2);
                    raw_blk[bi] += dot16_u32x4_i8(q, a8_lin + act_off);
                }
            }
        }
        const int cnt = min(8, n_blocks - b0);
        for (int bi = 0; bi < m_cnt; ++bi) {
            sh_raw[kp][f] = raw_blk[bi];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kp == 0) {
                const int b_base = (m0 + bi) * n_blocks + b0;
                for (int j = 0; j < cnt; ++j) {
                    tot[bi] = fma(float(2 * sh_raw[j][f] - p.centre_x2 * sum_a[b_base + j]), sx[b_base + j], tot[bi]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (kp == 0) {
        const float scale = 0.5f * p.unit * srow[row];
        for (int bi = 0; bi < m_cnt; ++bi) {
            dst[size_t(m0 + bi) * size_t(p.y_stride) + size_t(row)] = tot[bi] * scale;
        }
    }
}

// Experiment C: Tiled FP32 accumulation from packed tiles (with optional FP16 input rounding)
// grid = (nt_end - nt_begin, m, 1), threadgroup = (128, 1, 1)
kernel void fitq2_matmul_tiled_fp(
    device const uint32_t* tiles   [[buffer(0)]],
    device const float*    srow    [[buffer(1)]],
    device const float4*   x_f32   [[buffer(2)]],
    device float*          dst     [[buffer(3)]],
    constant Fitq2Params&  p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const int nt = p.nt_begin + int(tgid.x);
    const int mi = int(tgid.y);
    const int f  = int(tid & 15u);
    const int kp = int(tid >> 4); // 0..7
    const int kt_total = p.cols_k >> 4;
    const int w_words = p.words_per_tile;
    const float centre = 0.5f * float(p.centre_x2);

    const int x_row_off = (mi * p.cols_k) >> 2;
    const int tile_row_base = nt * kt_total;

    float acc = 0.0f;
    for (int kt = kp; kt < kt_total; kt += 8) {
        device const uint32_t* tw = tiles + size_t(tile_row_base + kt) * size_t(w_words);
        uint32_t q[4];
        decode_row_u32(p.code_idx, tw, f, q);
        device const float4* xp = x_f32 + x_row_off + (kt << 2);
        for (int i = 0; i < 4; ++i) {
            float4 xv = xp[i];
            if (p.use_fp16_act != 0) {
                xv = float4(half4(xv));
            }
            uint32_t q4 = q[i];
            float4 wv = float4(
                float(q4 & 0xFFu) - centre,
                float((q4 >> 8) & 0xFFu) - centre,
                float((q4 >> 16) & 0xFFu) - centre,
                float((q4 >> 24) & 0xFFu) - centre
            );
            acc += dot(wv, xv);
        }
    }

    threadgroup float sh[8][16];
    sh[kp][f] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (kp == 0) {
        float tot = (sh[0][f] + sh[1][f]) + (sh[2][f] + sh[3][f])
                  + (sh[4][f] + sh[5][f]) + (sh[6][f] + sh[7][f]);
        const int row = nt * 16 + f;
        dst[size_t(mi) * size_t(p.y_stride) + size_t(row)] = tot * p.unit * srow[row];
    }
}

// ============================================================================
// GPU-Resident Single-Command-Buffer Decode Kernels (Qwen3.5 M=1)
// ============================================================================

// Fast warp-shuffle Hadamard for 128 threads: stages 1..16 run inside SIMD-group (zero barriers!),
// only stages 32 and 64 touch threadgroup memory (2 barriers instead of 14).
inline void hadamard_tg_128(threadgroup float* sh, uint tid, int rot) {
    if (rot <= 1) return;
    float v = sh[tid];
    const uint local = tid & uint(rot - 1);
    if (rot >= 2)  { float p = simd_shuffle_xor(v, 1);  v = ((local & 1u) == 0u)  ? (v + p) : (p - v); }
    if (rot >= 4)  { float p = simd_shuffle_xor(v, 2);  v = ((local & 2u) == 0u)  ? (v + p) : (p - v); }
    if (rot >= 8)  { float p = simd_shuffle_xor(v, 4);  v = ((local & 4u) == 0u)  ? (v + p) : (p - v); }
    if (rot >= 16) { float p = simd_shuffle_xor(v, 8);  v = ((local & 8u) == 0u)  ? (v + p) : (p - v); }
    if (rot >= 32) { float p = simd_shuffle_xor(v, 16); v = ((local & 16u) == 0u) ? (v + p) : (p - v); }
    if (rot >= 64) {
        sh[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p = sh[tid ^ 32u];
        v = ((local & 32u) == 0u) ? (v + p) : (p - v);
    }
    if (rot >= 128) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float p = sh[tid ^ 64u];
        v = ((local & 64u) == 0u) ? (v + p) : (p - v);
    }
    sh[tid] = v * rsqrt(float(rot));
}

inline bool read_bit_dev(device const uint32_t* bits, int idx) {
    return ((bits[idx >> 5] >> uint(idx & 31)) & 1u) != 0u;
}

struct RmsNormParams {
    int32_t n;
    float   eps;
};

// grid = (1, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_rmsnorm_f32(
    device const float*      x   [[buffer(0)]],
    device const float*      w   [[buffer(1)]],
    device float*            out [[buffer(2)]],
    constant RmsNormParams&  p   [[buffer(3)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 256) {
        float v = x[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sh[8];
    float sg_s = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sh[0] + sh[1]) + (sh[2] + sh[3]) + (sh[4] + sh[5]) + (sh[6] + sh[7]);
    const float scale = rsqrt(tot / float(p.n) + p.eps);
    for (int i = int(tid); i < p.n; i += 256) {
        out[i] = x[i] * scale * w[i];
    }
}

struct A8PrepParams {
    int32_t cols_k;
    int32_t rot_in;
    int32_t has_suh;
};

// grid = (cols_k / 128, 1, 1), threadgroup = (128, 1, 1)
kernel void fitq2_a8_prep_f32(
    device const float*     x       [[buffer(0)]],
    device const uint32_t*  suh     [[buffer(1)]],
    device int8_t*          q8_lin  [[buffer(2)]],
    device float*           sx_out  [[buffer(3)]],
    device int32_t*         sum_out [[buffer(4)]],
    device float*           a8_f32  [[buffer(5)]],
    constant A8PrepParams&  p       [[buffer(6)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int blk = int(tgid);
    const int idx = blk * 128 + int(tid);
    float v = x[idx];
    if (p.has_suh != 0 && read_bit_dev(suh, idx)) {
        v = -v;
    }
    threadgroup float sh[128];
    sh[tid] = v;
    if (p.rot_in > 1) {
        hadamard_tg_128(sh, tid, p.rot_in);
    }
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv)), -127, 127);
    q8_lin[idx] = int8_t(q);
    a8_f32[idx] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[blk] = sx;
        sum_out[blk] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

struct EpilogueParams {
    int32_t rows_n;
    int32_t rot_out;
    int32_t has_svh;
    int32_t has_zero;
    int32_t add_residual;
};

// grid = (rows_n / 128, 1, 1), threadgroup = (128, 1, 1)
kernel void fitq2_epilogue_f32(
    device float*            y        [[buffer(0)]],
    device float*            residual [[buffer(1)]],
    device const uint32_t*   svh      [[buffer(2)]],
    device const uint32_t*   svh_zero [[buffer(3)]],
    constant EpilogueParams& p        [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int idx = int(tgid) * 128 + int(tid);
    threadgroup float sh[128];
    sh[tid] = y[idx];
    if (p.rot_out > 1) {
        hadamard_tg_128(sh, tid, p.rot_out);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float v = sh[tid];
    if (p.has_zero != 0 && read_bit_dev(svh_zero, idx)) {
        v = 0.0f;
    } else if (p.has_svh != 0 && read_bit_dev(svh, idx)) {
        v = -v;
    }
    if (p.add_residual != 0) {
        residual[idx] += v;
    } else {
        y[idx] = v;
    }
}

struct RmsNormA8Params {
    int32_t n;
    float   eps;
    int32_t rot_in;
    int32_t has_suh;
    int32_t write_xn;
};

// Parallel Fused RMSNorm + A8 prep (with a8_f32): grid = (n / 128, 1, 1), threadgroup = (128, 1, 1).
// Each TG computes inv_rms from L2-resident x (8 KB for dm=2048 -> 16 FMAs/thread!), then runs
// its own 128-element block of RMSNorm + suh + warp-shuffle Hadamard + A8 quantize in parallel!
// Eliminates 49 rmsnorm dispatches + 49 memory barriers per token on 24L models!
kernel void qwen_rmsnorm_a8_f32(
    device const float*       x       [[buffer(0)]],
    device const float*       w       [[buffer(1)]],
    device float*             xn_out  [[buffer(2)]],
    device const uint32_t*    suh     [[buffer(3)]],
    device int8_t*            q8_lin  [[buffer(4)]],
    device float*             sx_out  [[buffer(5)]],
    device int32_t*           sum_out [[buffer(6)]],
    device float*             a8_f32  [[buffer(7)]],
    constant RmsNormA8Params& p       [[buffer(8)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 128) {
        float v = x[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sh_ss[4];
    float sg_ss = simd_sum(ss);
    if (lane == 0u) sh_ss[simd_gid] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(((sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3])) / float(p.n) + p.eps);

    const int blk = int(tgid);
    const int idx = blk * 128 + int(tid);
    float v = x[idx] * inv * w[idx];
    if (p.write_xn != 0) xn_out[idx] = v;
    if (p.has_suh != 0 && read_bit_dev(suh, idx)) v = -v;

    threadgroup float sh[128];
    sh[tid] = v;
    if (p.rot_in > 1) {
        hadamard_tg_128(sh, tid, p.rot_in);
    }
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv_q = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv_q)), -127, 127);
    q8_lin[idx] = int8_t(q);
    a8_f32[idx] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[blk] = sx;
        sum_out[blk] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

struct EpiRmsNormAddParams {
    int32_t n;
    float   eps;
    int32_t rot_out;
    int32_t has_svh;
    int32_t has_zero;
};

// Fused FITQ2 output epilogue + post-RMSNorm + residual add (LFM3 sandwich norm).
// Eliminates 48 dispatches + 48 memory barriers per token!
// grid = (1, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_epi_rmsnorm_add_f32(
    device float*                y        [[buffer(0)]],
    device const float*          w        [[buffer(1)]],
    device float*                x        [[buffer(2)]],
    device const uint32_t*       svh      [[buffer(3)]],
    device const uint32_t*       svh_zero [[buffer(4)]],
    constant EpiRmsNormAddParams& p       [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int n_blks = p.n >> 7;
    const uint half_id = tid >> 7;
    const uint lane128 = tid & 127u;
    threadgroup float sh[2][128];

    float ss = 0.0f;
    for (int b0 = 0; b0 < n_blks; b0 += 2) {
        const int blk = b0 + int(half_id);
        const bool active = (blk < n_blks);
        const int idx = blk * 128 + int(lane128);
        sh[half_id][lane128] = active ? y[idx] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.rot_out > 1) {
            for (int len = 1; len < p.rot_out; len <<= 1) {
                const uint mask = uint(len);
                const uint partner = lane128 ^ mask;
                const float a = sh[half_id][lane128];
                const float b = sh[half_id][partner];
                const float nv = ((lane128 & mask) == 0u) ? (a + b) : (b - a);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                sh[half_id][lane128] = nv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            sh[half_id][lane128] *= rsqrt(float(p.rot_out));
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (active) {
            float v = sh[half_id][lane128];
            if (p.has_zero != 0 && read_bit_dev(svh_zero, idx)) v = 0.0f;
            else if (p.has_svh != 0 && read_bit_dev(svh, idx)) v = -v;
            y[idx] = v;
            ss = fma(v, v, ss);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sh_ss[256];
    sh_ss[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh_ss[tid] += sh_ss[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(sh_ss[0] / float(p.n) + p.eps);
    for (int i = int(tid); i < p.n; i += 256) {
        x[i] += y[i] * inv * w[i];
    }
}

struct FfnFusedParams {
    int32_t n_ff;
    int32_t g_rot_out;
    int32_t g_has_svh;
    int32_t g_has_zero;
    int32_t u_rot_out;
    int32_t u_has_svh;
    int32_t u_has_zero;
    int32_t d_rot_in;
    int32_t d_has_suh;
};

// Fused epilogue(gate) + epilogue(up) + SiLU(g)*u + a8_prep(ffn_down) in ONE dispatch!
// Eliminates 3 dispatches + 3 full global memory round-trips per layer (72 dispatches/token on 24L).
// grid = (n_ff / 128, 1, 1), threadgroup = (128, 1, 1)
kernel void qwen_ffn_epi_swiglu_a8_f32(
    device const float*     gate_raw [[buffer(0)]],
    device const float*     up_raw   [[buffer(1)]],
    device const uint32_t*  g_svh    [[buffer(2)]],
    device const uint32_t*  g_zero   [[buffer(3)]],
    device const uint32_t*  u_svh    [[buffer(4)]],
    device const uint32_t*  u_zero   [[buffer(5)]],
    device const uint32_t*  d_suh    [[buffer(6)]],
    device int8_t*          q8_lin   [[buffer(7)]],
    device float*           sx_out   [[buffer(8)]],
    device int32_t*         sum_out  [[buffer(9)]],
    device float*           a8_f32   [[buffer(10)]],
    constant FfnFusedParams& p       [[buffer(11)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int blk = int(tgid);
    const int idx = blk * 128 + int(tid);
    threadgroup float sh[128];

    // 1. Gate epilogue
    sh[tid] = gate_raw[idx];
    if (p.g_rot_out > 1) hadamard_tg_128(sh, tid, p.g_rot_out);
    float gv = sh[tid];
    if (p.g_has_zero != 0 && read_bit_dev(g_zero, idx)) gv = 0.0f;
    else if (p.g_has_svh != 0 && read_bit_dev(g_svh, idx)) gv = -gv;

    // 2. Up epilogue
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = up_raw[idx];
    if (p.u_rot_out > 1) hadamard_tg_128(sh, tid, p.u_rot_out);
    float uv = sh[tid];
    if (p.u_has_zero != 0 && read_bit_dev(u_zero, idx)) uv = 0.0f;
    else if (p.u_has_svh != 0 && read_bit_dev(u_svh, idx)) uv = -uv;

    // 3. SwiGLU + ffn_down suh + Hadamard + A8 quantize (also writes a8_f32)
    float hv = (gv / (1.0f + exp(-gv))) * uv;
    if (p.d_has_suh != 0 && read_bit_dev(d_suh, idx)) hv = -hv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = hv;
    if (p.d_rot_in > 1) hadamard_tg_128(sh, tid, p.d_rot_in);
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv)), -127, 127);
    q8_lin[idx] = int8_t(q);
    a8_f32[idx] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[blk] = sx;
        sum_out[blk] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

struct BetaAlphaParams {
    int32_t dm;
    int32_t nv;
};

// grid = (nv, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_beta_alpha_f32(
    device const float*       xn      [[buffer(0)]],
    device const float*       beta_w  [[buffer(1)]],
    device const float*       alpha_w [[buffer(2)]],
    device const float*       dt_bias [[buffer(3)]],
    device const float*       a_vec   [[buffer(4)]],
    device float*             beta    [[buffer(5)]],
    device float*             alpha   [[buffer(6)]],
    constant BetaAlphaParams& p       [[buffer(7)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int hh = int(tgid);
    const int base = hh * p.dm;
    float sb = 0.0f;
    float sa = 0.0f;
    for (int i = int(tid); i < p.dm; i += 256) {
        float xv = xn[i];
        sb = fma(beta_w[base + i], xv, sb);
        sa = fma(alpha_w[base + i], xv, sa);
    }
    threadgroup float sh_b[8];
    threadgroup float sh_a[8];
    float sg_b = simd_sum(sb);
    float sg_a = simd_sum(sa);
    if (lane == 0u) { sh_b[simd_gid] = sg_b; sh_a[simd_gid] = sg_a; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float b = (sh_b[0] + sh_b[1]) + (sh_b[2] + sh_b[3]) + (sh_b[4] + sh_b[5]) + (sh_b[6] + sh_b[7]);
        float al = ((sh_a[0] + sh_a[1]) + (sh_a[2] + sh_a[3]) + (sh_a[4] + sh_a[5]) + (sh_a[6] + sh_a[7])) + dt_bias[hh];
        float sp = (al > 20.0f) ? al : log(1.0f + exp(al));
        beta[hh] = 1.0f / (1.0f + exp(-b));
        alpha[hh] = exp(sp * a_vec[hh]);
    }
}

struct DeltaNetParams {
    int32_t ds;
    int32_t nkh;
    int32_t nv;
    int32_t dc;
    int32_t cc;
    float   eps;
    int32_t rot_in;
    int32_t has_suh;
};

// grid = (nkh, 1, 1), threadgroup = (128, 1, 1)
kernel void qwen_deltanet_conv_f32(
    device const float*      mixed      [[buffer(0)]],
    device const float*      conv_taps  [[buffer(1)]],
    device float*            conv_state [[buffer(2)]],
    device float*            cv_out     [[buffer(3)]],
    constant DeltaNetParams& p          [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int g = int(tgid);
    const int ds = p.ds;
    const int kd = p.nkh * ds;
    const int cc = p.cc;
    const int dc = p.dc;
    threadgroup float sh[128];

    // Helper lambda-style inline block for Q, K, and each mapped V head
    for (int part = 0; part < 2; ++part) {
        const int c = (part == 0 ? 0 : kd) + g * ds + int(tid);
        float acc = conv_state[c] * conv_taps[c];
        for (int i = 1; i < dc - 1; ++i) {
            acc = fma(conv_state[i * cc + c], conv_taps[i * cc + c], acc);
        }
        const float cur = mixed[c];
        acc = fma(cur, conv_taps[(dc - 1) * cc + c], acc);
        for (int r = 0; r < dc - 2; ++r) {
            conv_state[r * cc + c] = conv_state[(r + 1) * cc + c];
        }
        if (dc >= 2) {
            conv_state[(dc - 2) * cc + c] = cur;
        }
        float val = acc / (1.0f + exp(-acc));
        sh[tid] = val * val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 64u; s > 0u; s >>= 1) {
            if (tid < s) sh[tid] += sh[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cv_out[c] = val * rsqrt(sh[0] + p.eps);
    }

    for (int vh = g; vh < p.nv; vh += p.nkh) {
        const int c = 2 * kd + vh * ds + int(tid);
        float acc = conv_state[c] * conv_taps[c];
        for (int i = 1; i < dc - 1; ++i) {
            acc = fma(conv_state[i * cc + c], conv_taps[i * cc + c], acc);
        }
        const float cur = mixed[c];
        acc = fma(cur, conv_taps[(dc - 1) * cc + c], acc);
        for (int r = 0; r < dc - 2; ++r) {
            conv_state[r * cc + c] = conv_state[(r + 1) * cc + c];
        }
        if (dc >= 2) {
            conv_state[(dc - 2) * cc + c] = cur;
        }
        cv_out[c] = acc / (1.0f + exp(-acc));
    }
}

// grid = (nv, 1, 1), threadgroup = (128, 1, 1)
// Fused DeltaNet GDN update + RMSNorm + SiLU gate + ssm_out A8 prep (with a8_f32).
// Eliminates 18 a8_prep dispatches + 18 memory barriers per token on Qwen3.5-2B!
// grid = (nv, 1, 1), threadgroup = (128, 1, 1)
kernel void qwen_deltanet_gdn_norm_f32(
    device const float*      cv        [[buffer(0)]],
    device const float*      z         [[buffer(1)]],
    device const float*      beta      [[buffer(2)]],
    device const float*      alpha     [[buffer(3)]],
    device const float*      norm_w    [[buffer(4)]],
    device half*             ssm_state [[buffer(5)]],
    device float*            att_out   [[buffer(6)]],
    device const uint32_t*   suh       [[buffer(7)]],
    device int8_t*           q8_lin    [[buffer(8)]],
    device float*            sx_out    [[buffer(9)]],
    device int32_t*          sum_out   [[buffer(10)]],
    device float*            a8_f32    [[buffer(11)]],
    constant DeltaNetParams& p         [[buffer(12)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int vh = int(tgid);
    const int j = int(tid);
    const int ds = p.ds;
    const int kd = p.nkh * ds;
    const int kh = vh % p.nkh;

    threadgroup float sh_q[128];
    threadgroup float sh_k[128];
    sh_q[j] = cv[kh * ds + j];
    sh_k[j] = cv[kd + kh * ds + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float al = alpha[vh];
    const float bt = beta[vh];
    const float vj = cv[2 * kd + vh * ds + j];
    device half4* row4 = reinterpret_cast<device half4*>(ssm_state + size_t(vh * ds + j) * size_t(ds));
    const int ds4 = ds >> 2;

    float pred = 0.0f;
    for (int i = 0; i < ds4; ++i) {
        float4 r4 = float4(row4[i]) * al;
        float4 k4 = float4(sh_k[4 * i], sh_k[4 * i + 1], sh_k[4 * i + 2], sh_k[4 * i + 3]);
        pred += dot(r4, k4);
    }
    const float d = (vj - pred) * bt;
    float oj = 0.0f;
    for (int i = 0; i < ds4; ++i) {
        float4 k4 = float4(sh_k[4 * i], sh_k[4 * i + 1], sh_k[4 * i + 2], sh_k[4 * i + 3]);
        float4 q4 = float4(sh_q[4 * i], sh_q[4 * i + 1], sh_q[4 * i + 2], sh_q[4 * i + 3]);
        float4 r4 = fma(float4(d), k4, float4(row4[i]) * al);
        row4[i] = half4(r4);
        oj += dot(r4, q4);
    }
    oj *= rsqrt(float(ds));

    threadgroup float sh_o[4];
    float sg_o = simd_sum(oj * oj);
    if (lane == 0u) sh_o[simd_gid] = sg_o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = rsqrt(((sh_o[0] + sh_o[1]) + (sh_o[2] + sh_o[3])) / float(ds) + p.eps);
    const int idx = vh * ds + j;
    const float zi = z[idx];
    float v = (oj * sc * norm_w[j]) * (zi / (1.0f + exp(-zi)));
    att_out[idx] = v;

    if (p.has_suh != 0 && read_bit_dev(suh, idx)) v = -v;
    threadgroup float sh[128];
    sh[tid] = v;
    if (p.rot_in > 1) hadamard_tg_128(sh, tid, p.rot_in);
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv_q = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv_q)), -127, 127);
    q8_lin[idx] = int8_t(q);
    a8_f32[idx] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[vh] = sx;
        sum_out[vh] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

struct AttnStepParams {
    int32_t hd;
    int32_t nh;
    int32_t nkv;
    int32_t n_rot;
    int32_t gated;
    int32_t pos;
    int32_t start_pos;
    int32_t cap;
    float   eps;
};

// grid = (nh + nkv, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_attn_prep_f32(
    device const float*      big    [[buffer(0)]],
    device const float*      kk     [[buffer(1)]],
    device const float*      vv     [[buffer(2)]],
    device const float*      q_norm [[buffer(3)]],
    device const float*      k_norm [[buffer(4)]],
    device const float*      cs     [[buffer(5)]],
    device const float*      sn     [[buffer(6)]],
    device float*            q_out  [[buffer(7)]],
    device float*            g_out  [[buffer(8)]],
    device half*             kv_k   [[buffer(9)]],
    device half*             kv_v   [[buffer(10)]],
    constant AttnStepParams& p      [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int hd = p.hd;
    const int half_rot = p.n_rot >> 1;
    threadgroup float sh[256];
    threadgroup float sh_ss[256];

    const bool is_q = int(tgid) < p.nh;
    const int h = is_q ? int(tgid) : (int(tgid) - p.nh);

    float val = 0.0f;
    if (int(tid) < hd) {
        if (is_q) {
            const int qs = p.gated != 0 ? (2 * hd) : hd;
            val = big[h * qs + int(tid)];
            if (p.gated != 0) {
                g_out[h * hd + int(tid)] = big[h * qs + hd + int(tid)];
            }
        } else {
            val = kk[h * hd + int(tid)];
        }
    }
    sh_ss[tid] = val * val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh_ss[tid] += sh_ss[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sc = rsqrt(sh_ss[0] / float(hd) + p.eps);
    if (int(tid) < hd) {
        const float w = is_q ? q_norm[tid] : k_norm[tid];
        sh[tid] = val * sc * w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (int(tid) < hd) {
        float out_v = sh[tid];
        if (int(tid) < half_rot) {
            const float a = sh[tid];
            const float b = sh[tid + half_rot];
            out_v = a * cs[tid] - b * sn[tid];
        } else if (int(tid) < p.n_rot) {
            const int i = int(tid) - half_rot;
            const float a = sh[i];
            const float b = sh[tid];
            out_v = b * cs[i] + a * sn[i];
        }
        if (is_q) {
            q_out[h * hd + int(tid)] = out_v;
        } else {
            const size_t at = size_t(h * p.cap + p.pos) * size_t(hd) + size_t(tid);
            kv_k[at] = half(out_v);
            kv_v[at] = half(vv[h * hd + int(tid)]);
        }
    }
}

// grid = (nh, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_attn_gqa_f32(
    device const float*      q      [[buffer(0)]],
    device const float*      gate   [[buffer(1)]],
    device const half*       kv_k   [[buffer(2)]],
    device const half*       kv_v   [[buffer(3)]],
    device float*            att    [[buffer(4)]],
    constant AttnStepParams& p      [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const int h = int(tgid);
    const int hd = p.hd;
    const int kvh = h / (p.nh / p.nkv);
    const float scale = rsqrt(float(hd));
    const float qi = (int(tid) < hd) ? q[h * hd + int(tid)] : 0.0f;

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float acc = 0.0f;
    threadgroup float sh_sg[8];

    const size_t kv_base = size_t(kvh * p.cap) * size_t(hd);
    for (int pos = p.start_pos; pos <= p.pos; ++pos) {
        const size_t at = kv_base + size_t(pos) * size_t(hd);
        float prod = (int(tid) < hd) ? (qi * float(kv_k[at + size_t(tid)])) : 0.0f;
        float sg_sum = simd_sum(prod);
        if (lane == 0u) sh_sg[simd_gid] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot_qk = (sh_sg[0] + sh_sg[1]) + (sh_sg[2] + sh_sg[3])
                     + (sh_sg[4] + sh_sg[5]) + (sh_sg[6] + sh_sg[7]);
        const float score = dot_qk * scale;
        const float m_new = fmax(m_cur, score);
        const float e_old = exp(m_cur - m_new);
        const float e_new = exp(score - m_new);
        l_cur = l_cur * e_old + e_new;
        if (int(tid) < hd) {
            acc = acc * e_old + e_new * float(kv_v[at + size_t(tid)]);
        }
        m_cur = m_new;
    }

    if (int(tid) < hd) {
        float out_v = acc / l_cur;
        if (p.gated != 0) {
            const float gv = gate[h * hd + int(tid)];
            out_v *= 1.0f / (1.0f + exp(-gv));
        }
        att[h * hd + int(tid)] = out_v;
    }
}

struct AttnSplitParams {
    int32_t hd;
    int32_t nh;
    int32_t nkv;
    int32_t gated;
    int32_t pos;
    int32_t start_pos;
    int32_t cap;
    int32_t n_splits;
};

// Flash-Decoding split-K pass 1: grid = (nh, n_splits, 1), threadgroup = (256, 1, 1)
kernel void qwen_attn_gqa_split_f32(
    device const float*       q       [[buffer(0)]],
    device const half*        kv_k    [[buffer(1)]],
    device const half*        kv_v    [[buffer(2)]],
    device float*             part_m  [[buffer(3)]],
    device float*             part_l  [[buffer(4)]],
    device float*             part_o  [[buffer(5)]],
    constant AttnSplitParams& p       [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const int h = int(tgid.x);
    const int sp = int(tgid.y);
    const int hd = p.hd;
    const int total = p.pos + 1 - p.start_pos;
    const int chunk = (total + p.n_splits - 1) / p.n_splits;
    const int p0 = p.start_pos + sp * chunk;
    const int p1 = min(p.pos + 1, p0 + chunk);
    const int slot = h * p.n_splits + sp;

    if (p0 >= p1) {
        if (tid == 0u) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        if (int(tid) < hd) {
            part_o[size_t(slot) * size_t(hd) + size_t(tid)] = 0.0f;
        }
        return;
    }

    const int kvh = h / (p.nh / p.nkv);
    const float scale = rsqrt(float(hd));
    const float qi = (int(tid) < hd) ? q[h * hd + int(tid)] : 0.0f;

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float acc = 0.0f;
    threadgroup float sh_sg[8];

    const size_t kv_base = size_t(kvh * p.cap) * size_t(hd);
    for (int pos = p0; pos < p1; ++pos) {
        const size_t at = kv_base + size_t(pos) * size_t(hd);
        float prod = (int(tid) < hd) ? (qi * float(kv_k[at + size_t(tid)])) : 0.0f;
        float sg_sum = simd_sum(prod);
        if (lane == 0u) sh_sg[simd_gid] = sg_sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float dot_qk = (sh_sg[0] + sh_sg[1]) + (sh_sg[2] + sh_sg[3])
                     + (sh_sg[4] + sh_sg[5]) + (sh_sg[6] + sh_sg[7]);
        const float score = dot_qk * scale;
        const float m_new = fmax(m_cur, score);
        const float e_old = exp(m_cur - m_new);
        const float e_new = exp(score - m_new);
        l_cur = l_cur * e_old + e_new;
        if (int(tid) < hd) {
            acc = acc * e_old + e_new * float(kv_v[at + size_t(tid)]);
        }
        m_cur = m_new;
    }

    if (tid == 0u) {
        part_m[slot] = m_cur;
        part_l[slot] = l_cur;
    }
    if (int(tid) < hd) {
        part_o[size_t(slot) * size_t(hd) + size_t(tid)] = acc;
    }
}

// Grouped-KV zero-barrier Flash-Decoding for hd == 128 or hd == 256 (Qwen3.5 & LFM3):
// - 1 TG per (kvh, split) with gqa SIMD-groups (32 lanes/Q-head): all gqa Q heads share L1 KV loads!
// - Zero threadgroup barriers inside the KV loop (pure simd_sum + half4 vector loads + exp2).
// grid = (nkv, n_splits, 1), threadgroup = (gqa * 32, 1, 1)
kernel void qwen_attn_gqa_split_fast_f32(
    device const float*       q       [[buffer(0)]],
    device const half4*       kv_k4   [[buffer(1)]],
    device const half4*       kv_v4   [[buffer(2)]],
    device float*             part_m  [[buffer(3)]],
    device float*             part_l  [[buffer(4)]],
    device float*             part_o  [[buffer(5)]],
    constant AttnSplitParams& p       [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  lane     [[thread_index_in_simdgroup]]
) {
    const int kvh = int(tgid.x);
    const int sp = int(tgid.y);
    const int gqa = p.nh / p.nkv;
    const int h = kvh * gqa + int(simd_gid);
    const int hd = p.hd;
    const int hd4 = hd >> 2;
    const int total = p.pos + 1 - p.start_pos;
    const int chunk = (total + p.n_splits - 1) / p.n_splits;
    const int p0 = p.start_pos + sp * chunk;
    const int p1 = min(p.pos + 1, p0 + chunk);
    const int slot = h * p.n_splits + sp;

    if (p0 >= p1) {
        if (lane == 0u) {
            part_m[slot] = -INFINITY;
            part_l[slot] = 0.0f;
        }
        device float4* po4 = reinterpret_cast<device float4*>(part_o + size_t(slot) * size_t(hd));
        po4[lane] = float4(0.0f);
        if (hd == 256) po4[lane + 32] = float4(0.0f);
        return;
    }

    const float scale = rsqrt(float(hd));
    const float kLog2E = 1.4426950408889634f;
    device const float4* q4 = reinterpret_cast<device const float4*>(q + size_t(h) * size_t(hd));
    const float4 q0 = q4[lane] * scale;
    const float4 q1 = (hd == 256) ? (q4[lane + 32] * scale) : float4(0.0f);

    float m_cur = -INFINITY;
    float l_cur = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    const size_t kv_base4 = size_t(kvh * p.cap) * size_t(hd4);
    if (hd == 256) {
        for (int pos = p0; pos < p1; ++pos) {
            const size_t at4 = kv_base4 + size_t(pos) * 64u;
            const float4 k0 = float4(kv_k4[at4 + lane]);
            const float4 k1 = float4(kv_k4[at4 + lane + 32]);
            const float score = simd_sum(dot(q0, k0) + dot(q1, k1));
            const float m_new = fmax(m_cur, score);
            const float e_old = exp2((m_cur - m_new) * kLog2E);
            const float e_new = exp2((score - m_new) * kLog2E);
            l_cur = fma(l_cur, e_old, e_new);
            acc0 = fma(acc0, float4(e_old), float4(e_new) * float4(kv_v4[at4 + lane]));
            acc1 = fma(acc1, float4(e_old), float4(e_new) * float4(kv_v4[at4 + lane + 32]));
            m_cur = m_new;
        }
    } else {
        for (int pos = p0; pos < p1; ++pos) {
            const size_t at4 = kv_base4 + size_t(pos) * 32u;
            const float4 k0 = float4(kv_k4[at4 + lane]);
            const float score = simd_sum(dot(q0, k0));
            const float m_new = fmax(m_cur, score);
            const float e_old = exp2((m_cur - m_new) * kLog2E);
            const float e_new = exp2((score - m_new) * kLog2E);
            l_cur = fma(l_cur, e_old, e_new);
            acc0 = fma(acc0, float4(e_old), float4(e_new) * float4(kv_v4[at4 + lane]));
            m_cur = m_new;
        }
    }

    if (lane == 0u) {
        part_m[slot] = m_cur;
        part_l[slot] = l_cur;
    }
    device float4* po4 = reinterpret_cast<device float4*>(part_o + size_t(slot) * size_t(hd));
    po4[lane] = acc0;
    if (hd == 256) po4[lane + 32] = acc1;
}

// Flash-Decoding split-K pass 2 (merge): grid = (nh, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_attn_gqa_merge_f32(
    device const float*       gate    [[buffer(0)]],
    device const float*       part_m  [[buffer(1)]],
    device const float*       part_l  [[buffer(2)]],
    device const float*       part_o  [[buffer(3)]],
    device float*             att     [[buffer(4)]],
    constant AttnSplitParams& p       [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int h = int(tgid);
    const int hd = p.hd;
    if (int(tid) >= hd) return;

    float m_max = -INFINITY;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        m_max = fmax(m_max, part_m[h * p.n_splits + sp]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < p.n_splits; ++sp) {
        const int slot = h * p.n_splits + sp;
        const float l_s = part_l[slot];
        if (l_s > 0.0f) {
            const float w = exp(part_m[slot] - m_max);
            l_tot += l_s * w;
            o_tot += part_o[size_t(slot) * size_t(hd) + size_t(tid)] * w;
        }
    }
    float out_v = o_tot / l_tot;
    if (p.gated != 0) {
        const float gv = gate[h * hd + int(tid)];
        out_v *= 1.0f / (1.0f + exp(-gv));
    }
    att[h * hd + int(tid)] = out_v;
}

struct SwigluParams {
    int32_t n;
};

// grid = ((n + 255) / 256, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_swiglu_f32(
    device const float*     gate [[buffer(0)]],
    device const float*     up   [[buffer(1)]],
    device float*           out  [[buffer(2)]],
    constant SwigluParams&  p    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < p.n) {
        const float g = gate[gid];
        out[gid] = (g / (1.0f + exp(-g))) * up[gid];
    }
}

// Sandwich norm + residual add: x[i] += rmsnorm(delta, w, eps)[i]
// grid = (1, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_rmsnorm_add_f32(
    device const float*     delta [[buffer(0)]],
    device const float*     w     [[buffer(1)]],
    device float*           x     [[buffer(2)]],
    constant RmsNormParams& p     [[buffer(3)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 256) {
        const float v = delta[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sh[8];
    float sg_s = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sh[0] + sh[1]) + (sh[2] + sh[3]) + (sh[4] + sh[5]) + (sh[6] + sh[7]);
    const float sc = rsqrt(tot / float(p.n) + p.eps);
    for (int i = int(tid); i < p.n; i += 256) {
        x[i] += delta[i] * sc * w[i];
    }
}

struct ShortConvParams {
    int32_t dm;
    int32_t dc;
    int32_t rot_in;
    int32_t has_suh;
};

// Fused LFM3 gated causal short convolution + ssm_out A8 prep (with a8_f32).
// Eliminates 13 a8_prep dispatches + 13 memory barriers per token on LFM3-1.7B!
// grid = (dm / 128, 1, 1), tg = (128, 1, 1)
kernel void lfm3_shortconv_f32(
    device const float*       bcx        [[buffer(0)]],
    device const float*       conv_taps  [[buffer(1)]],
    device float*             conv_state [[buffer(2)]],
    device float*             att_out    [[buffer(3)]],
    device const uint32_t*    suh        [[buffer(4)]],
    device int8_t*            q8_lin     [[buffer(5)]],
    device float*             sx_out     [[buffer(6)]],
    device int32_t*           sum_out    [[buffer(7)]],
    device float*             a8_f32     [[buffer(8)]],
    constant ShortConvParams& p          [[buffer(9)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int blk = int(tgid);
    const int ch = blk * 128 + int(tid);
    const int dm = p.dm;
    const int dc = p.dc;
    const int keep = dc - 1;
    const float bx = bcx[ch] * bcx[2 * dm + ch];
    float acc = 0.0f;
    for (int k = 0; k < keep; ++k) {
        acc = fma(conv_taps[k * dm + ch], conv_state[k * dm + ch], acc);
    }
    acc = fma(conv_taps[keep * dm + ch], bx, acc);
    for (int k = 0; k + 1 < keep; ++k) {
        conv_state[k * dm + ch] = conv_state[(k + 1) * dm + ch];
    }
    if (keep > 0) {
        conv_state[(keep - 1) * dm + ch] = bx;
    }
    float v = bcx[dm + ch] * acc;
    att_out[ch] = v;

    if (p.has_suh != 0 && read_bit_dev(suh, ch)) v = -v;
    threadgroup float sh[128];
    sh[tid] = v;
    if (p.rot_in > 1) hadamard_tg_128(sh, tid, p.rot_in);
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv_q = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv_q)), -127, 127);
    q8_lin[ch] = int8_t(q);
    a8_f32[ch] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[blk] = sx;
        sum_out[blk] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

struct HeadGateParams {
    int32_t dm;
    int32_t nh;
    int32_t hd;
    int32_t rot_in;
    int32_t has_suh;
};

// Fused LFM3 per-head sigmoid attention output gate + attn_out A8 prep (when hd == 128).
// Eliminates 11 a8_prep dispatches + 11 memory barriers per token on LFM3-1.7B!
// grid = (nh, 1, 1), tg = (128, 1, 1)
kernel void lfm3_attn_head_gate_f32(
    device const float*      xn      [[buffer(0)]],
    device const float*      gate_w  [[buffer(1)]],
    device float*            att     [[buffer(2)]],
    device const uint32_t*   suh     [[buffer(3)]],
    device int8_t*           q8_lin  [[buffer(4)]],
    device float*            sx_out  [[buffer(5)]],
    device int32_t*          sum_out [[buffer(6)]],
    device float*            a8_f32  [[buffer(7)]],
    constant HeadGateParams& p       [[buffer(8)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int h = int(tgid);
    device const float* gw = gate_w + size_t(h) * size_t(p.dm);
    float acc = 0.0f;
    for (int i = int(tid); i < p.dm; i += 128) {
        acc = fma(gw[i], xn[i], acc);
    }
    threadgroup float sh_g[4];
    float sg_s = simd_sum(acc);
    if (lane == 0u) sh_g[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (sh_g[0] + sh_g[1]) + (sh_g[2] + sh_g[3]);
    const float g = 1.0f / (1.0f + exp(-tot));
    const int idx = h * 128 + int(tid);
    float v = att[idx] * g;
    att[idx] = v;

    if (p.has_suh != 0 && read_bit_dev(suh, idx)) v = -v;
    threadgroup float sh[128];
    sh[tid] = v;
    if (p.rot_in > 1) hadamard_tg_128(sh, tid, p.rot_in);
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv_q = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv_q)), -127, 127);
    q8_lin[idx] = int8_t(q);
    a8_f32[idx] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_sum = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[h] = sx;
        sum_out[h] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

struct MoeSituA8Params {
    int32_t d_ff;
    float   beta;
    float   inv_beta;
    float   lb;
    float   inv_lb;
    int32_t g_rot_out;
    int32_t g_has_svh;
    int32_t g_has_zero;
    int32_t u_rot_out;
    int32_t u_has_svh;
    int32_t u_has_zero;
    int32_t d_rot_in;
    int32_t d_has_suh;
};

// Fused MoE epilogue(gate) + epilogue(up) + SITU(beta, lb) + a8_prep(down) for Inkling.
// grid = (d_ff / 128, 1, 1), threadgroup = (128, 1, 1)
kernel void moe_situ_a8_f32(
    device const float*      gate_raw [[buffer(0)]],
    device const float*      up_raw   [[buffer(1)]],
    device const uint32_t*   g_svh    [[buffer(2)]],
    device const uint32_t*   g_zero   [[buffer(3)]],
    device const uint32_t*   u_svh    [[buffer(4)]],
    device const uint32_t*   u_zero   [[buffer(5)]],
    device const uint32_t*   d_suh    [[buffer(6)]],
    device float*            a8_f32   [[buffer(7)]],
    device float*            sx_out   [[buffer(8)]],
    device int32_t*          sum_out  [[buffer(9)]],
    constant MoeSituA8Params& p       [[buffer(10)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int blk = int(tgid);
    const int idx = blk * 128 + int(tid);
    threadgroup float sh[128];

    sh[tid] = gate_raw[idx];
    if (p.g_rot_out > 1) hadamard_tg_128(sh, tid, p.g_rot_out);
    float gv = sh[tid];
    if (p.g_has_zero != 0 && read_bit_dev(g_zero, idx)) gv = 0.0f;
    else if (p.g_has_svh != 0 && read_bit_dev(g_svh, idx)) gv = -gv;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = up_raw[idx];
    if (p.u_rot_out > 1) hadamard_tg_128(sh, tid, p.u_rot_out);
    float uv = sh[tid];
    if (p.u_has_zero != 0 && read_bit_dev(u_zero, idx)) uv = 0.0f;
    else if (p.u_has_svh != 0 && read_bit_dev(u_svh, idx)) uv = -uv;

    float act = p.beta * tanh(gv * p.inv_beta) * (1.0f / (1.0f + exp(-gv)));
    float hv = act * ((p.lb > 0.0f) ? (p.lb * tanh(uv * p.inv_lb)) : uv);
    if (p.d_has_suh != 0 && read_bit_dev(d_suh, idx)) hv = -hv;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = hv;
    if (p.d_rot_in > 1) hadamard_tg_128(sh, tid, p.d_rot_in);
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv)), -127, 127);
    a8_f32[idx] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[blk] = sx;
        sum_out[blk] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

struct MoeCsqrA8Params {
    int32_t d_ff;
    float   clamp_lim;
    float   inv_clamp;
    int32_t u_rot_out;
    int32_t u_has_svh;
    int32_t u_has_zero;
    int32_t d_rot_in;
    int32_t d_has_suh;
};

// Fused MoE epilogue(up) + ClampedSqReLU(limit) + a8_prep(down) for NemoChonk Nano.
// grid = (d_ff / 128, 1, 1), threadgroup = (128, 1, 1)
kernel void moe_csqr_a8_f32(
    device const float*      up_raw   [[buffer(0)]],
    device const uint32_t*   u_svh    [[buffer(1)]],
    device const uint32_t*   u_zero   [[buffer(2)]],
    device const uint32_t*   d_suh    [[buffer(3)]],
    device float*            a8_f32   [[buffer(4)]],
    device float*            sx_out   [[buffer(5)]],
    device int32_t*          sum_out  [[buffer(6)]],
    constant MoeCsqrA8Params& p       [[buffer(7)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int blk = int(tgid);
    const int idx = blk * 128 + int(tid);
    threadgroup float sh[128];

    sh[tid] = up_raw[idx];
    if (p.u_rot_out > 1) hadamard_tg_128(sh, tid, p.u_rot_out);
    float uv = sh[tid];
    if (p.u_has_zero != 0 && read_bit_dev(u_zero, idx)) uv = 0.0f;
    else if (p.u_has_svh != 0 && read_bit_dev(u_svh, idx)) uv = -uv;

    float hv = 0.0f;
    if (uv > 0.0f) {
        float t = p.clamp_lim * tanh(uv * p.inv_clamp);
        hv = t * t;
    }
    if (p.d_has_suh != 0 && read_bit_dev(d_suh, idx)) hv = -hv;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = hv;
    if (p.d_rot_in > 1) hadamard_tg_128(sh, tid, p.d_rot_in);
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv)), -127, 127);
    a8_f32[idx] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[blk] = sx;
        sum_out[blk] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

struct MoeSumParams {
    int32_t dm;
    int32_t n_act;
};

// Weighted sum across n_act expert down outputs (after their epilogues):
// out[i] = sum_{e=0..n_act-1} weights[e] * partials[e * dm + i]
// grid = ((dm + 255) / 256, 1, 1), threadgroup = (256, 1, 1)
kernel void moe_weighted_sum_f32(
    device const float*     partials [[buffer(0)]],
    device const float*     weights  [[buffer(1)]],
    device float*           out      [[buffer(2)]],
    constant MoeSumParams&  p        [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const int i = int(gid);
    if (i >= p.dm) return;
    float acc = 0.0f;
    for (int e = 0; e < p.n_act; ++e) {
        acc = fma(weights[e], partials[e * p.dm + i], acc);
    }
    out[i] = acc;
}

struct Q6kGemvParams {
    int32_t rows_n;
    int32_t cols_k;
};

// High-throughput M=1 Q6_K GEMV (210 bytes per 256 weights):
// 1 SIMD-group (32 lanes, l = lane) processes 2 output rows simultaneously, reusing x in registers.
// 8 output rows per 128-thread TG, zero threadgroup memory, zero barriers.
// grid = ((rows_n + 7) / 8, 1, 1), threadgroup = (128, 1, 1)
kernel void q6k_gemv_m1_f32(
    device const uint8_t*  w      [[buffer(0)]],
    device const float*    x      [[buffer(1)]],
    device float*          y      [[buffer(2)]],
    constant Q6kGemvParams& p     [[buffer(3)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int row0 = int(tgid) * 8 + int(simd_gid) * 2;
    const int row1 = row0 + 1;
    if (row0 >= p.rows_n) return;
    const bool has1 = (row1 < p.rows_n);
    const int nb = p.cols_k >> 8; // cols_k / 256
    const size_t row_bytes = size_t(nb) * 210u;
    device const uint8_t* r0 = w + size_t(row0) * row_bytes;
    device const uint8_t* r1 = has1 ? (r0 + row_bytes) : r0;
    const int l = int(lane);
    const int is = l >> 4; // 0 or 1

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int bi = 0; bi < nb; ++bi) {
        device const uint8_t* b0 = r0 + size_t(bi) * 210u;
        device const uint8_t* b1 = r1 + size_t(bi) * 210u;
        const float d0 = float(as_type<half>(ushort(uint(b0[208]) | (uint(b0[209]) << 8))));
        const float d1 = float(as_type<half>(ushort(uint(b1[208]) | (uint(b1[209]) << 8))));
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            device const float* xn = x + (bi << 8) + (n << 7);
            const float x0 = xn[l];
            const float x1 = xn[l + 32];
            const float x2 = xn[l + 64];
            const float x3 = xn[l + 96];

            // Row 0
            {
                const uint8_t ql0 = b0[64 * n + l];
                const uint8_t ql1 = b0[64 * n + l + 32];
                const uint8_t qh  = b0[128 + 32 * n + l];
                device const int8_t* sc = reinterpret_cast<device const int8_t*>(b0 + 192 + 8 * n);
                const float q1 = float(int((ql0 & 15u) | ((qh & 3u) << 4)) - 32);
                const float q2 = float(int((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32);
                const float q3 = float(int((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32);
                const float q4 = float(int((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32);
                sum0 = fma(float(sc[is])     * q1, x0, sum0);
                sum0 = fma(float(sc[is + 2]) * q2, x1, sum0);
                sum0 = fma(float(sc[is + 4]) * q3, x2, sum0);
                sum0 = fma(float(sc[is + 6]) * q4, x3, sum0);
            }
            // Row 1
            if (has1) {
                const uint8_t ql0 = b1[64 * n + l];
                const uint8_t ql1 = b1[64 * n + l + 32];
                const uint8_t qh  = b1[128 + 32 * n + l];
                device const int8_t* sc = reinterpret_cast<device const int8_t*>(b1 + 192 + 8 * n);
                const float q1 = float(int((ql0 & 15u) | ((qh & 3u) << 4)) - 32);
                const float q2 = float(int((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32);
                const float q3 = float(int((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32);
                const float q4 = float(int((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32);
                sum1 = fma(float(sc[is])     * q1, x0, sum1);
                sum1 = fma(float(sc[is + 2]) * q2, x1, sum1);
                sum1 = fma(float(sc[is + 4]) * q3, x2, sum1);
                sum1 = fma(float(sc[is + 6]) * q4, x3, sum1);
            }
        }
        acc0 = fma(d0, sum0, acc0);
        acc1 = fma(d1, sum1, acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0u) {
        y[row0] = acc0;
        if (has1) y[row1] = acc1;
    }
}

struct ArgmaxParams {
    int32_t n;
};

// Stage 1: reduce [n] logits -> [(n + 1023) / 1024] (val, idx) pairs.
// Exact lowest-global-ID tie rule: wins if (v > bv) || (v == bv && idx < bi); NaN is ignored.
// grid = ((n + 1023) / 1024, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_argmax_stage1_f32(
    device const float*   logits   [[buffer(0)]],
    device float*         part_val [[buffer(1)]],
    device uint32_t*      part_idx [[buffer(2)]],
    constant ArgmaxParams& p       [[buffer(3)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int base = int(tgid) * 1024 + int(tid);
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = base + k * 256;
        if (idx < p.n) {
            const float v = logits[idx];
            if (v > bv || (v == bv && uint32_t(idx) < bi)) {
                bv = v;
                bi = uint32_t(idx);
            }
        }
    }
    // Warp reduction (32 lanes)
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    threadgroup float sh_v[8];
    threadgroup uint32_t sh_i[8];
    if (lane == 0u) {
        sh_v[simd_gid] = bv;
        sh_i[simd_gid] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sh_v[0];
        uint32_t fi = sh_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sh_v[s] > fv || (sh_v[s] == fv && sh_i[s] < fi)) {
                fv = sh_v[s];
                fi = sh_i[s];
            }
        }
        part_val[tgid] = fv;
        part_idx[tgid] = fi;
    }
}

struct ArgmaxOut {
    uint32_t best_id;
    float    best_score;
};

// Stage 2: reduce [n_groups] partial (val, idx) -> single ArgmaxOut (8 bytes).
// grid = (1, 1, 1), threadgroup = (256, 1, 1)
kernel void qwen_argmax_stage2_f32(
    device const float*    part_val [[buffer(0)]],
    device const uint32_t* part_idx [[buffer(1)]],
    device ArgmaxOut*      out_res  [[buffer(2)]],
    constant ArgmaxParams& p        [[buffer(3)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (int i = int(tid); i < p.n; i += 256) {
        const float v = part_val[i];
        const uint32_t idx = part_idx[i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    for (uint off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_xor(bv, off);
        const uint32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    threadgroup float sh_v[8];
    threadgroup uint32_t sh_i[8];
    if (lane == 0u) {
        sh_v[simd_gid] = bv;
        sh_i[simd_gid] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sh_v[0];
        uint32_t fi = sh_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sh_v[s] > fv || (sh_v[s] == fv && sh_i[s] < fi)) {
                fv = sh_v[s];
                fi = sh_i[s];
            }
        }
        out_res[0].best_id = (fi == 0xFFFFFFFFu) ? 0u : fi;
        out_res[0].best_score = fv;
    }
}

struct BatchEpilogueParams {
    int32_t rows_n;
    int32_t y_stride;
    int32_t rot_out;
    int32_t has_svh;
    int32_t has_zero;
};

// Batched multi-token FITQ2 output epilogue (Hadamard-128 + svh/svh_zero) on GPU!
// Eliminates single-threaded CPU Hadamard bottleneck during prefill!
// grid = (rows_n / 128, m, 1), threadgroup = (128, 1, 1)
kernel void fitq2_epilogue_batch_f32(
    device float*                 y        [[buffer(0)]],
    device const uint32_t*        svh      [[buffer(1)]],
    device const uint32_t*        svh_zero [[buffer(2)]],
    constant BatchEpilogueParams& p        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const int r = int(tgid.x) * 128 + int(tid);
    const size_t off = size_t(tgid.y) * size_t(p.y_stride) + size_t(r);
    threadgroup float sh[128];
    sh[tid] = y[off];
    if (p.rot_out > 1) {
        hadamard_tg_128(sh, tid, p.rot_out);
    }
    float v = sh[tid];
    if (p.has_zero != 0 && read_bit_dev(svh_zero, r)) {
        v = 0.0f;
    } else if (p.has_svh != 0 && read_bit_dev(svh, r)) {
        v = -v;
    }
    y[off] = v;
}

// ============================================================================
// Native Metal Subspace-Deflated Split-RaBitQ (Control B -> C, IP-652)
// Independently implemented under MIT/Apache-2.0 over MISFIT's RabitqHeadIndex.
// ============================================================================

struct RabitqParams {
    int32_t rows;
    int32_t dm;
    int32_t rank;
    int32_t k0;
    int32_t max_check;
    int32_t max_groups;
    int32_t gr;            // physical FITQ2 output group size: max(rot_out, 16)
    int32_t n_total_groups;
    int32_t n_bit_words;
    int32_t n_s1_tgs;
    int32_t tgs_per_group; // expanded vec4: max(gr/32, 1); packed: gr/16
    int32_t exact_mode;
    float   z_thresh;
};

struct RabitqCtrl {
    atomic_uint s1_cnt;
    atomic_uint s2_cnt;
    atomic_uint n_seed_groups;
    atomic_uint n_surv_groups;
    atomic_uint fallback;
    uint32_t    best_id;
    float       best_val;
    uint32_t    s1_collected;
};

struct IndirectArgs {
    uint32_t x;
    uint32_t y;
    uint32_t z;
};

// Stage 0: Project xn -> (x_par, x_perp), apply orthogonal rotation -> y_rot + 4-bit bit-planes,
// and reset Split-RaBitQ per-token control & bitsets.
// grid = (1, 1, 1), threadgroup = (256, 1, 1)
kernel void rabitq_prep_query_f32(
    device const float*    xn              [[buffer(0)]],
    device const float*    u_mat           [[buffer(1)]],
    device const uint32_t* rot_s1          [[buffer(2)]],
    device const uint32_t* rot_s2          [[buffer(3)]],
    device const uint32_t* rot_perm        [[buffer(4)]],
    device float*          x_par           [[buffer(5)]],
    device float*          y_rot           [[buffer(6)]],
    device uint32_t*       qp_planes       [[buffer(7)]], // 4 * (dm/32) u32s
    device float*          qmeta           [[buffer(8)]], // [nx_par, nx_perp, err_act, sum_y_rot, y_min, y_step, sum_yq]
    device RabitqCtrl*     ctrl            [[buffer(9)]],
    device uint32_t*       seed_group_bits [[buffer(10)]],
    device uint32_t*       surv_group_bits [[buffer(11)]],
    constant RabitqParams& p               [[buffer(12)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int dm = p.dm;
    const int rank = p.rank;
    threadgroup float sh_v[4096];
    threadgroup float sh_par[256];
    threadgroup float sh_red[8];
    threadgroup float sh_red2[8];

    // Zero bitsets and reset control
    for (int w = int(tid); w < p.n_bit_words; w += 256) {
        seed_group_bits[w] = 0u;
        surv_group_bits[w] = 0u;
    }
    if (tid == 0u) {
        atomic_store_explicit(&ctrl->s1_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&ctrl->s2_cnt, 0u, memory_order_relaxed);
        atomic_store_explicit(&ctrl->n_seed_groups, 0u, memory_order_relaxed);
        atomic_store_explicit(&ctrl->n_surv_groups, 0u, memory_order_relaxed);
        atomic_store_explicit(&ctrl->fallback, 0u, memory_order_relaxed);
        ctrl->best_id = 0xFFFFFFFFu;
        ctrl->best_val = -INFINITY;
        ctrl->s1_collected = 0u;
    }

    // Load xn and compute ||xn||^2
    float nx2 = 0.0f;
    bool ok_fin = true;
    for (int i = int(tid); i < dm; i += 256) {
        float v = xn[i];
        if (!isfinite(v)) ok_fin = false;
        sh_v[i] = v;
        nx2 = fma(v, v, nx2);
    }
    nx2 = simd_sum(nx2);
    if (lane == 0u) sh_red[simd_gid] = nx2;
    if (!ok_fin) atomic_store_explicit(&ctrl->fallback, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_nx2 = 0.0f;
    for (int s = 0; s < 8; ++s) total_nx2 += sh_red[s];

    // x_par[r] = dot(U[r, :], xn) using float4 vector loads
    float np2 = 0.0f;
    const int dm4 = dm >> 2;
    threadgroup const float4* sh_v4 = reinterpret_cast<threadgroup const float4*>(sh_v);
    for (int r = int(tid); r < rank; r += 256) {
        device const float4* ur4 = reinterpret_cast<device const float4*>(u_mat + size_t(r) * size_t(dm));
        float acc = 0.0f;
        for (int j = 0; j < dm4; ++j) {
            acc += dot(ur4[j], sh_v4[j]);
        }
        sh_par[r] = acc;
        x_par[r] = acc;
        np2 = fma(acc, acc, np2);
    }
    np2 = simd_sum(np2);
    if (lane == 0u) sh_red[simd_gid] = np2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_np2 = 0.0f;
    for (int s = 0; s < 8; ++s) total_np2 += sh_red[s];

    // x_perp[j] = xn[j] - sum_r x_par[r] * U[r, j], plus s1 sign flip
    float nperp2 = 0.0f;
    for (int j = int(tid); j < dm; j += 256) {
        float v = sh_v[j];
        for (int r = 0; r < rank; ++r) {
            v = fma(-sh_par[r], u_mat[size_t(r) * size_t(dm) + size_t(j)], v);
        }
        nperp2 = fma(v, v, nperp2);
        if (((rot_s1[j >> 5] >> (j & 31)) & 1u) != 0u) {
            v = -v;
        }
        sh_v[j] = v;
    }
    nperp2 = simd_sum(nperp2);
    if (lane == 0u) sh_red[simd_gid] = nperp2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_nperp2 = 0.0f;
    for (int s = 0; s < 8; ++s) total_nperp2 += sh_red[s];

    // Orthogonal WHT rotation
    const bool is_pow2 = ((dm & (dm - 1)) == 0);
    if (is_pow2) {
        for (int h = 1; h < dm; h <<= 1) {
            const int step = h << 1;
            const int n_pairs = dm >> 1;
            for (int p_idx = int(tid); p_idx < n_pairs; p_idx += 256) {
                const int blk = p_idx / h;
                const int off = p_idx - blk * h;
                const int i0 = blk * step + off;
                const int i1 = i0 + h;
                float a = sh_v[i0];
                float b = sh_v[i1];
                sh_v[i0] = a + b;
                sh_v[i1] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_s = rsqrt(float(dm));
        for (int j = int(tid); j < dm; j += 256) {
            sh_v[j] *= inv_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        const float inv16 = 0.0625f;
        const int n_pairs = dm >> 1;
        for (int h = 1; h < 256; h <<= 1) {
            const int step = h << 1;
            for (int p_idx = int(tid); p_idx < n_pairs; p_idx += 256) {
                const int blk = p_idx / h;
                const int off = p_idx - blk * h;
                const int i0 = blk * step + off;
                const int i1 = i0 + h;
                float a = sh_v[i0];
                float b = sh_v[i1];
                sh_v[i0] = a + b;
                sh_v[i1] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int j = int(tid); j < dm; j += 256) {
            y_rot[j] = sh_v[j] * inv16;
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (int j = int(tid); j < dm; j += 256) {
            float v = y_rot[rot_perm[j]];
            if (((rot_s2[j >> 5] >> (j & 31)) & 1u) != 0u) v = -v;
            sh_v[j] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int h = 1; h < 256; h <<= 1) {
            const int step = h << 1;
            for (int p_idx = int(tid); p_idx < n_pairs; p_idx += 256) {
                const int blk = p_idx / h;
                const int off = p_idx - blk * h;
                const int i0 = blk * step + off;
                const int i1 = i0 + h;
                float a = sh_v[i0];
                float b = sh_v[i1];
                sh_v[i0] = a + b;
                sh_v[i1] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int j = int(tid); j < dm; j += 256) {
            sh_v[j] *= inv16;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write y_rot and compute min/max/sum for 4-bit query bit-planes
    float ymin = INFINITY, ymax = -INFINITY, sum_y = 0.0f;
    for (int j = int(tid); j < dm; j += 256) {
        float v = sh_v[j];
        y_rot[j] = v;
        ymin = min(ymin, v);
        ymax = max(ymax, v);
        sum_y += v;
    }
    ymin = simd_min(ymin);
    ymax = simd_max(ymax);
    if (lane == 0u) { sh_red[simd_gid] = ymin; sh_red2[simd_gid] = ymax; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g_min = sh_red[0], g_max = sh_red2[0];
    for (int s = 1; s < 8; ++s) { g_min = min(g_min, sh_red[s]); g_max = max(g_max, sh_red2[s]); }
    float y_step = (g_max > g_min) ? ((g_max - g_min) / 15.0f) : 0.0f;
    float inv_step = (y_step > 0.0f) ? (1.0f / y_step) : 0.0f;

    // Pack 4 bit-planes: qp_planes[plane * n_words + w]
    const int n_words = dm >> 5;
    uint32_t sum_yq_loc = 0u;
    for (int w = int(tid); w < n_words; w += 256) {
        uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
        const int base = w * 32;
        for (int b = 0; b < 32; ++b) {
            int q = int(rint((sh_v[base + b] - g_min) * inv_step));
            q = clamp(q, 0, 15);
            sum_yq_loc += uint32_t(q);
            uint32_t mask = 1u << uint32_t(b);
            if (q & 1) b0 |= mask;
            if (q & 2) b1 |= mask;
            if (q & 4) b2 |= mask;
            if (q & 8) b3 |= mask;
        }
        qp_planes[0 * n_words + w] = b0;
        qp_planes[1 * n_words + w] = b1;
        qp_planes[2 * n_words + w] = b2;
        qp_planes[3 * n_words + w] = b3;
    }
    float syq = float(simd_sum(sum_yq_loc));
    sum_y = simd_sum(sum_y);
    if (lane == 0u) { sh_red[simd_gid] = sum_y; sh_red2[simd_gid] = syq; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot_sum_y = 0.0f, tot_syq = 0.0f;
        for (int s = 0; s < 8; ++s) { tot_sum_y += sh_red[s]; tot_syq += sh_red2[s]; }
        float nx_par = sqrt(total_np2);
        float nx_perp = sqrt(total_nperp2);
        float err_act = 0.006f * sqrt(total_nx2) + 0.006f * nx_par;
        qmeta[0] = nx_par;
        qmeta[1] = nx_perp;
        qmeta[2] = err_act;
        qmeta[3] = tot_sum_y;
        qmeta[4] = g_min;
        qmeta[5] = y_step;
        qmeta[6] = tot_syq;
    }
}

// Stage 1: High-occupancy (3 KB TG mem!) 8-threads/row scan of aligned char4 p_qs + 1-bit code1 via 4-bit popcount!
// Processes 128 rows per TG (4 passes of 32 rows), writing s_par, d1, ub1 and TG top-2 seeds.
// grid = (ceil(rows / 128), 1, 1), threadgroup = (256, 1, 1)
kernel void rabitq_stage1_screen_f32(
    device const char4*    p_qs        [[buffer(0)]], // [rows, rank/4] aligned char4
    device const uint32_t* code1       [[buffer(1)]],
    device const float*    scale1      [[buffer(2)]],
    device const float*    sigma1      [[buffer(3)]],
    device const float*    e_pq        [[buffer(4)]],
    device const float*    norm_perp   [[buffer(5)]],
    device const float*    w_norm      [[buffer(6)]],
    device const float*    x_par       [[buffer(7)]],
    device const uint32_t* qp_planes   [[buffer(8)]],
    device const float*    qmeta       [[buffer(9)]],
    device float*          out_spar    [[buffer(10)]],
    device float*          out_d1      [[buffer(11)]],
    device float*          out_ub1     [[buffer(12)]],
    device float*          tg_top_val  [[buffer(13)]],
    device uint32_t*       tg_top_idx  [[buffer(14)]],
    constant RabitqParams& p           [[buffer(15)]],
    device const half*     p_ds        [[buffer(16)]], // [rows, rank/32] aligned half scales
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int dm = p.dm;
    const int rank = p.rank;
    const int rank4 = rank >> 2; // rank / 4 char4s per row (32 for rank=128)
    const int p_nb = rank >> 5;  // rank / 32 blocks per row (4 for rank=128)
    const int n_words = dm >> 5; // dm / 32 u32s per row (64 for dm=2048)

    // Tiny 3 KB threadgroup memory -> maximum GPU occupancy!
    threadgroup float    sh_xpar[256];
    threadgroup uint32_t sh_qp[4][128];

    for (int r = int(tid); r < rank; r += 256) {
        sh_xpar[r] = x_par[r];
    }
    const int total_qp = 4 * n_words;
    for (int i = int(tid); i < total_qp; i += 256) {
        int pl = i / n_words;
        int w  = i - pl * n_words;
        sh_qp[pl][w] = qp_planes[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float4* sh_xpar4 = reinterpret_cast<threadgroup const float4*>(sh_xpar);
    const float nx_par  = qmeta[0];
    const float nx_perp = qmeta[1];
    const float err_act = qmeta[2];
    const float y_min   = qmeta[4];
    const float y_step  = qmeta[5];
    const float sum_yq  = qmeta[6];

    const int row_in_pass = int(tid >> 3); // 0..31
    const int t_in_row = int(tid & 7u);    // 0..7

    float best1_v = -INFINITY, best2_v = -INFINITY;
    uint32_t best1_i = 0xFFFFFFFFu, best2_i = 0xFFFFFFFFu;

    const int row_base = int(tgid) * 128;
    for (int pass = 0; pass < 4; ++pass) {
        const int row = row_base + pass * 32 + row_in_pass;
        if (row < p.rows) {
            // 1) Subspace dot product s_par: ALL 8 threads active with coalesced char4 loads!
            float sp_acc = 0.0f;
            device const char4* q4 = p_qs + size_t(row) * size_t(rank4);
            device const half*  ds = p_ds + size_t(row) * size_t(p_nb);
            for (int k4 = t_in_row; k4 < rank4; k4 += 8) {
                float d = float(ds[k4 >> 3]); // 8 char4s per 32-elem Q8_0 block
                sp_acc = fma(d, dot(float4(q4[k4]), sh_xpar4[k4]), sp_acc);
            }

            // 2) 1-bit code1 dot product via 4-bit hardware popcount (5 insts / 32 dims!)
            uint32_t pc = 0u, c0 = 0u, c1_cnt = 0u, c2_cnt = 0u, c3_cnt = 0u;
            device const uint32_t* c1 = code1 + size_t(row) * size_t(n_words);
            for (int w = t_in_row; w < n_words; w += 8) {
                uint32_t b = c1[w];
                pc     += popcount(b);
                c0     += popcount(b & sh_qp[0][w]);
                c1_cnt += popcount(b & sh_qp[1][w]);
                c2_cnt += popcount(b & sh_qp[2][w]);
                c3_cnt += popcount(b & sh_qp[3][w]);
            }
            uint32_t dot_u_loc = c0 + (c1_cnt << 1) + (c2_cnt << 2) + (c3_cnt << 3);

            // Reduce across the 8 threads owning this row
            sp_acc += simd_shuffle_xor(sp_acc, 4);
            sp_acc += simd_shuffle_xor(sp_acc, 2);
            sp_acc += simd_shuffle_xor(sp_acc, 1);
            dot_u_loc += simd_shuffle_xor(dot_u_loc, 4);
            dot_u_loc += simd_shuffle_xor(dot_u_loc, 2);
            dot_u_loc += simd_shuffle_xor(dot_u_loc, 1);
            pc += simd_shuffle_xor(pc, 4);
            pc += simd_shuffle_xor(pc, 2);
            pc += simd_shuffle_xor(pc, 1);

            if (t_in_row == 0) {
                float d1_acc = y_step * (2.0f * float(dot_u_loc) - sum_yq)
                             + y_min * (2.0f * float(pc) - float(dm));
                float est = fma(d1_acc, scale1[row], sp_acc);
                float err_term = fma(e_pq[row], nx_par, w_norm[row] * err_act);
                float ub = (p.exact_mode != 0)
                    ? (sp_acc + fma(norm_perp[row], nx_perp, err_term) + 1e-3f)
                    : (est + fma(p.z_thresh * sigma1[row], nx_perp, err_term));
                out_spar[row] = sp_acc;
                out_d1[row] = d1_acc;
                out_ub1[row] = ub;

                uint32_t ur = uint32_t(row);
                if (est > best1_v || (est == best1_v && ur < best1_i)) {
                    best2_v = best1_v; best2_i = best1_i;
                    best1_v = est; best1_i = ur;
                } else if (est > best2_v || (est == best2_v && ur < best2_i)) {
                    best2_v = est; best2_i = ur;
                }
            }
        }
    }

    // Reduce top-2 across the 32 row-leader threads in this TG
    threadgroup float    sh_b1v[32], sh_b2v[32];
    threadgroup uint32_t sh_b1i[32], sh_b2i[32];
    if (t_in_row == 0) {
        sh_b1v[row_in_pass] = best1_v; sh_b1i[row_in_pass] = best1_i;
        sh_b2v[row_in_pass] = best2_v; sh_b2i[row_in_pass] = best2_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float g1v = -INFINITY, g2v = -INFINITY;
        uint32_t g1i = 0xFFFFFFFFu, g2i = 0xFFFFFFFFu;
        for (int s = 0; s < 32; ++s) {
            float v1 = sh_b1v[s]; uint32_t i1 = sh_b1i[s];
            if (i1 != 0xFFFFFFFFu) {
                if (v1 > g1v || (v1 == g1v && i1 < g1i)) {
                    g2v = g1v; g2i = g1i; g1v = v1; g1i = i1;
                } else if (v1 > g2v || (v1 == g2v && i1 < g2i)) {
                    g2v = v1; g2i = i1;
                }
            }
            float v2 = sh_b2v[s]; uint32_t i2 = sh_b2i[s];
            if (i2 != 0xFFFFFFFFu) {
                if (v2 > g1v || (v2 == g1v && i2 < g1i)) {
                    g2v = g1v; g2i = g1i; g1v = v2; g1i = i2;
                } else if (v2 > g2v || (v2 == g2v && i2 < g2i)) {
                    g2v = v2; g2i = i2;
                }
            }
        }
        tg_top_val[tgid * 2u + 0u] = g1v;
        tg_top_idx[tgid * 2u + 0u] = g1i;
        tg_top_val[tgid * 2u + 1u] = g2v;
        tg_top_idx[tgid * 2u + 1u] = g2i;
    }
}

// Select top-K0 seeds from tg_top_val/idx in parallel across 256 threads, deduplicate groups, write indirect args.
// grid = (1, 1, 1), threadgroup = (256, 1, 1)
kernel void rabitq_select_seeds_f32(
    device const float*    tg_top_val      [[buffer(0)]],
    device const uint32_t* tg_top_idx      [[buffer(1)]],
    device uint32_t*       seed_group_bits [[buffer(2)]],
    device uint32_t*       seed_groups     [[buffer(3)]],
    device IndirectArgs*   ind_mm          [[buffer(4)]],
    device IndirectArgs*   ind_epi         [[buffer(5)]],
    device RabitqCtrl*     ctrl            [[buffer(6)]],
    constant RabitqParams& p               [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const int k0 = min(p.k0, 64);
    const int n_cand = p.n_s1_tgs * 2;
    // Each of 256 threads finds its own top-2 from strided slice (only ~15 elems/thread!)
    float b1v = -INFINITY, b2v = -INFINITY;
    uint32_t b1i = 0xFFFFFFFFu, b2i = 0xFFFFFFFFu;
    for (int c = int(tid); c < n_cand; c += 256) {
        uint32_t id = tg_top_idx[c];
        if (id == 0xFFFFFFFFu) continue;
        float v = tg_top_val[c];
        if (v > b1v || (v == b1v && id < b1i)) {
            b2v = b1v; b2i = b1i; b1v = v; b1i = id;
        } else if (v > b2v || (v == b2v && id < b2i)) {
            b2v = v; b2i = id;
        }
    }
    threadgroup float    sh_v[512];
    threadgroup uint32_t sh_i[512];
    sh_v[tid * 2u + 0u] = b1v; sh_i[tid * 2u + 0u] = b1i;
    sh_v[tid * 2u + 1u] = b2v; sh_i[tid * 2u + 1u] = b2i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0u) return;

    float top_v[64];
    uint32_t top_i[64];
    for (int k = 0; k < k0; ++k) {
        top_v[k] = -INFINITY;
        top_i[k] = 0xFFFFFFFFu;
    }
    int min_pos = 0;
    float min_v = -INFINITY;
    for (int c = 0; c < 512; ++c) {
        uint32_t id = sh_i[c];
        if (id == 0xFFFFFFFFu) continue;
        float v = sh_v[c];
        if (v > min_v || (v == min_v && id < top_i[min_pos])) {
            top_v[min_pos] = v;
            top_i[min_pos] = id;
            min_pos = 0;
            min_v = top_v[0];
            for (int k = 1; k < k0; ++k) {
                if (top_v[k] < min_v || (top_v[k] == min_v && top_i[k] > top_i[min_pos])) {
                    min_v = top_v[k];
                    min_pos = k;
                }
            }
        }
    }
    uint32_t ng = 0u;
    for (int k = 0; k < k0; ++k) {
        if (top_i[k] == 0xFFFFFFFFu) continue;
        uint32_t g = top_i[k] / uint32_t(p.gr);
        uint32_t w = g >> 5;
        uint32_t mask = 1u << (g & 31u);
        if ((seed_group_bits[w] & mask) == 0u) {
            seed_group_bits[w] |= mask;
            seed_groups[ng++] = g;
        }
    }
    atomic_store_explicit(&ctrl->n_seed_groups, ng, memory_order_relaxed);
    ind_mm[0] = IndirectArgs{ ng * uint32_t(p.tgs_per_group), 1u, 1u };
    ind_epi[0] = IndirectArgs{ ng, 1u, 1u };
}

// Sparse-group expanded M=1 vec4 matmul: exact same arithmetic as fitq2_matmul_expanded_m1_vec4,
// restricted to active groups in group_list[0..ng].
// Indirect grid = (ng * tgs_per_group, 1, 1), threadgroup = (128, 1, 1)
kernel void rabitq_eval_groups_exp_m1_vec4(
    device const uint32_t* expanded    [[buffer(0)]],
    device const float*    srow        [[buffer(1)]],
    device const float*    x_f32       [[buffer(2)]],
    device const float*    sx          [[buffer(3)]],
    device const int32_t*  sum_a       [[buffer(4)]],
    device const uint32_t* group_list  [[buffer(5)]],
    device float*          group_tmp   [[buffer(6)]],
    constant Fitq2Params&  p           [[buffer(7)]],
    constant RabitqParams& rp          [[buffer(8)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int tpg = rp.tgs_per_group;
    const int g_slot = int(tgid) / tpg;
    const int sub = int(tgid) - g_slot * tpg;
    const int g = int(group_list[g_slot]);

    const int local_row = sub * 32 + int(simd_gid) * 8 + int(lane >> 2);
    if (local_row >= rp.gr) return;
    const int row = g * rp.gr + local_row;
    if (row >= p.nt_end * 16) return;

    const int k_u32 = p.cols_k >> 2;
    const int n_blocks = p.cols_k >> 7; // a8_block == 128
    const int t4 = int(lane & 3u);

    device const uint32_t* w_row = expanded + size_t(row) * size_t(k_u32);
    device const float4*   x4    = reinterpret_cast<device const float4*>(x_f32);

    float tot = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        const int b32 = blk * 32;
        float acc = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = b32 + s * 4 + t4;
            uint32_t wv = w_row[idx];
            float4 wf = float4(float(wv & 0xFFu),
                               float((wv >> 8) & 0xFFu),
                               float((wv >> 16) & 0xFFu),
                               float((wv >> 24) & 0xFFu));
            acc += dot(wf, x4[idx]);
        }
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (t4 == 0) {
            float raw_blk = 2.0f * acc - float(p.centre_x2 * sum_a[blk]);
            tot = fma(raw_blk, sx[blk], tot);
        }
    }
    if (t4 == 0) {
        group_tmp[size_t(g_slot) * size_t(rp.gr) + size_t(local_row)] = tot * (0.5f * p.unit * srow[row]);
    }
}

// Sparse-group packed M=1 matmul: exact same arithmetic as fitq2_matmul_packed_m1,
// restricted to active groups in group_list[0..ng].
// Indirect grid = (ng * (gr / 16), 1, 1), threadgroup = (128, 1, 1)
kernel void rabitq_eval_groups_pk_m1(
    device const uint32_t* tiles      [[buffer(0)]],
    device const float*    srow       [[buffer(1)]],
    device const float*    x_f32      [[buffer(2)]],
    device const float*    sx         [[buffer(3)]],
    device const int32_t*  sum_a      [[buffer(4)]],
    device const uint32_t* group_list [[buffer(5)]],
    device float*          group_tmp  [[buffer(6)]],
    constant Fitq2Params&  p          [[buffer(7)]],
    constant RabitqParams& rp         [[buffer(8)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int tpg = rp.gr >> 4;
    const int g_slot = int(tgid) / tpg;
    const int sub = int(tgid) - g_slot * tpg;
    const int g = int(group_list[g_slot]);
    const int nt = g * tpg + sub;
    if (nt >= p.nt_end) return;

    const int kt_total = p.cols_k >> 4;
    const int n_blocks = p.cols_k >> 7;
    const int r_in_tile = int(tid >> 3); // 0..15
    const int sub_kt = int(tid & 7u);    // 0..7 (each handles 1 of 8 16-elem tiles per 128-K block)
    const int row = nt * 16 + r_in_tile;

    device const uint32_t* tile_base = tiles + size_t(nt) * size_t(kt_total) * size_t(p.words_per_tile);
    device const float4*   x4 = reinterpret_cast<device const float4*>(x_f32);
    float tot = 0.0f;
    for (int blk = 0; blk < n_blocks; ++blk) {
        const int kt = blk * 8 + sub_kt;
        device const uint32_t* tp = tile_base + size_t(kt) * size_t(p.words_per_tile);
        uint32_t q[4];
        decode_row_u32(p.code_idx, tp, r_in_tile, q);
        const int k4 = kt * 4;
        float acc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t wv = q[u];
            float4 wf = float4(float(wv & 0xFFu),
                               float((wv >> 8) & 0xFFu),
                               float((wv >> 16) & 0xFFu),
                               float((wv >> 24) & 0xFFu));
            acc += dot(wf, x4[k4 + u]);
        }
        acc += simd_shuffle_xor(acc, 4);
        acc += simd_shuffle_xor(acc, 2);
        acc += simd_shuffle_xor(acc, 1);
        if (sub_kt == 0) {
            float raw_blk = 2.0f * acc - float(p.centre_x2 * sum_a[blk]);
            tot = fma(raw_blk, sx[blk], tot);
        }
    }
    if (sub_kt == 0) {
        group_tmp[size_t(g_slot) * size_t(rp.gr) + size_t(sub * 16 + r_in_tile)] = tot * (0.5f * p.unit * srow[row]);
    }
}

// Epilogue + per-group argmax for active Split-RaBitQ groups.
// Indirect grid = (ng, 1, 1), threadgroup = (128, 1, 1)
kernel void rabitq_epilogue_groups_f32(
    device const uint32_t* group_list     [[buffer(0)]],
    device float*          group_tmp      [[buffer(1)]],
    device const uint32_t* svh            [[buffer(2)]],
    device const uint32_t* svh_zero       [[buffer(3)]],
    device float*          group_best_val [[buffer(4)]],
    device uint32_t*       group_best_idx [[buffer(5)]],
    device RabitqCtrl*     ctrl           [[buffer(6)]],
    constant EpilogueParams& ep           [[buffer(7)]],
    constant RabitqParams&   rp           [[buffer(8)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int g_slot = int(tgid);
    const int g = int(group_list[g_slot]);
    const int gr = rp.gr;
    const int global_row = g * gr + int(tid);

    threadgroup float sh[128];
    float v = (int(tid) < gr) ? group_tmp[size_t(g_slot) * size_t(gr) + size_t(tid)] : -INFINITY;
    sh[tid] = v;
    if (ep.rot_out > 1) {
        hadamard_tg_128(sh, tid, ep.rot_out);
        v = sh[tid];
    }
    if (int(tid) < gr && global_row < rp.rows) {
        if (ep.has_zero != 0 && read_bit_dev(svh_zero, global_row)) {
            v = 0.0f;
        } else if (ep.has_svh != 0 && read_bit_dev(svh, global_row)) {
            v = -v;
        }
        if (!isfinite(v)) {
            atomic_store_explicit(&ctrl->fallback, 1u, memory_order_relaxed);
            v = -INFINITY;
        }
    } else {
        v = -INFINITY;
    }

    uint32_t bi = (int(tid) < gr && global_row < rp.rows && isfinite(v)) ? uint32_t(global_row) : 0xFFFFFFFFu;
    float bv = v;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        uint32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov; bi = oi;
        }
    }
    threadgroup float sh_v[4];
    threadgroup uint32_t sh_i[4];
    if (lane == 0u) {
        sh_v[simd_gid] = bv;
        sh_i[simd_gid] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sh_v[0];
        uint32_t fi = sh_i[0];
        for (int s = 1; s < 4; ++s) {
            if (sh_v[s] > fv || (sh_v[s] == fv && sh_i[s] < fi)) {
                fv = sh_v[s]; fi = sh_i[s];
            }
        }
        group_best_val[g_slot] = fv;
        group_best_idx[g_slot] = fi;
    }
}

// Merge group_best_val/idx[0..ng] into ctrl->best_val/best_id (deterministic lowest-ID tie rule).
// grid = (1, 1, 1), threadgroup = (256, 1, 1)
kernel void rabitq_reduce_best_f32(
    device const float*    group_best_val [[buffer(0)]],
    device const uint32_t* group_best_idx [[buffer(1)]],
    device RabitqCtrl*     ctrl           [[buffer(2)]],
    constant int32_t&      is_surv        [[buffer(3)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const uint32_t ng = (is_surv != 0)
        ? atomic_load_explicit(&ctrl->n_surv_groups, memory_order_relaxed)
        : atomic_load_explicit(&ctrl->n_seed_groups, memory_order_relaxed);
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < ng; i += 256u) {
        float v = group_best_val[i];
        uint32_t id = group_best_idx[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v; bi = id;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        uint32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov; bi = oi;
        }
    }
    threadgroup float sh_v[8];
    threadgroup uint32_t sh_i[8];
    if (lane == 0u) {
        sh_v[simd_gid] = bv;
        sh_i[simd_gid] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = ctrl->best_val;
        uint32_t fi = ctrl->best_id;
        for (int s = 0; s < 8; ++s) {
            if (sh_v[s] > fv || (sh_v[s] == fv && sh_i[s] < fi)) {
                fv = sh_v[s]; fi = sh_i[s];
            }
        }
        ctrl->best_val = fv;
        ctrl->best_id = fi;
    }
}

// Stage 2a: Compact Stage-1 survivor row IDs (ub1 > L) into s1_rows[] without warp divergence.
// grid = (ceil(rows / 256), 1, 1), threadgroup = (256, 1, 1)
kernel void rabitq_s1_collect_f32(
    device const float*    ub1_buf         [[buffer(0)]],
    device const uint32_t* seed_group_bits [[buffer(1)]],
    device uint32_t*       s1_rows         [[buffer(2)]],
    device atomic_uint*    surv_group_bits [[buffer(3)]],
    device RabitqCtrl*     ctrl            [[buffer(4)]],
    constant RabitqParams& p               [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const int row = int(gid);
    if (row >= p.rows) return;
    const float L = ctrl->best_val;
    if (!isfinite(L)) {
        if (row == 0) atomic_store_explicit(&ctrl->fallback, 1u, memory_order_relaxed);
        return;
    }
    if (ub1_buf[row] <= L) return;
    const uint32_t g = uint32_t(row) / uint32_t(p.gr);
    if ((seed_group_bits[g >> 5] & (1u << (g & 31u))) != 0u) return;

    uint32_t idx = atomic_fetch_add_explicit(&ctrl->s1_cnt, 1u, memory_order_relaxed);
    if (p.exact_mode != 0) {
        atomic_fetch_add_explicit(&ctrl->s2_cnt, 1u, memory_order_relaxed);
        atomic_fetch_or_explicit(&surv_group_bits[g >> 5], 1u << (g & 31u), memory_order_relaxed);
    } else if (idx < uint32_t(p.max_check * 8)) {
        s1_rows[idx] = uint32_t(row);
    }
}

// Prepare indirect dispatch for Stage 2b (only over compacted s1_rows[]).
// grid = (1, 1, 1), threadgroup = (1, 1, 1)
kernel void rabitq_prep_s2_ind_f32(
    device RabitqCtrl*     ctrl   [[buffer(0)]],
    device IndirectArgs*   ind_s2 [[buffer(1)]],
    constant RabitqParams& p      [[buffer(2)]]
) {
    uint32_t s1 = atomic_load_explicit(&ctrl->s1_cnt, memory_order_relaxed);
    if (p.exact_mode != 0 || s1 == 0u || !isfinite(ctrl->best_val)) {
        ctrl->s1_collected = 0u;
        ind_s2[0] = IndirectArgs{ 0u, 1u, 1u };
        return;
    }
    if (s1 > uint32_t(p.max_check * 8)) {
        atomic_store_explicit(&ctrl->fallback, 1u, memory_order_relaxed);
        ctrl->s1_collected = 0u;
        ind_s2[0] = IndirectArgs{ 0u, 1u, 1u };
        return;
    }
    ctrl->s1_collected = s1;
    // 32 rows per TG (8 threads per row, 256 threads/TG)
    ind_s2[0] = IndirectArgs{ (s1 + 31u) / 32u, 1u, 1u };
}

// Stage 2b: Zero-divergence 8-threads/row 4-bit popcount 2nd-bit refinement on compacted s1_rows[].
// Indirect grid = (ceil(s1_collected / 32), 1, 1), threadgroup = (256, 1, 1)
kernel void rabitq_stage2_filter_f32(
    device const uint32_t* s1_rows         [[buffer(0)]],
    device const float*    s_par           [[buffer(1)]],
    device const float*    d1_buf          [[buffer(2)]],
    device const uint32_t* code1           [[buffer(3)]],
    device const uint32_t* code2_mag       [[buffer(4)]],
    device const float*    scale2          [[buffer(5)]],
    device const float*    sigma2          [[buffer(6)]],
    device const float*    e_pq            [[buffer(7)]],
    device const float*    w_norm          [[buffer(8)]],
    device const uint32_t* qp_planes       [[buffer(9)]],
    device const float*    qmeta           [[buffer(10)]],
    device atomic_uint*    surv_group_bits [[buffer(11)]],
    device RabitqCtrl*     ctrl            [[buffer(12)]],
    constant RabitqParams& p               [[buffer(13)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int n_words = p.dm >> 5;
    threadgroup uint32_t sh_qp[4][128];
    const int total_qp = 4 * n_words;
    for (int i = int(tid); i < total_qp; i += 256) {
        int pl = i / n_words;
        int w  = i - pl * n_words;
        sh_qp[pl][w] = qp_planes[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint32_t s_idx = tgid * 32u + (tid >> 3);
    if (s_idx >= ctrl->s1_collected) return;
    const int t_in_row = int(tid & 7u);
    const int row = int(s1_rows[s_idx]);

    uint32_t p_cnt = 0u, n_cnt = 0u;
    uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
    uint32_t n0 = 0u, n1 = 0u, n2 = 0u, n3 = 0u;
    device const uint32_t* c1 = code1 + size_t(row) * size_t(n_words);
    device const uint32_t* c2 = code2_mag + size_t(row) * size_t(n_words);
    for (int w = t_in_row; w < n_words; w += 8) {
        uint32_t m = c2[w];
        uint32_t b1 = c1[w];
        uint32_t pos = b1 & m;
        uint32_t neg = (~b1) & m;
        p_cnt += popcount(pos);
        n_cnt += popcount(neg);
        p0 += popcount(pos & sh_qp[0][w]);
        p1 += popcount(pos & sh_qp[1][w]);
        p2 += popcount(pos & sh_qp[2][w]);
        p3 += popcount(pos & sh_qp[3][w]);
        n0 += popcount(neg & sh_qp[0][w]);
        n1 += popcount(neg & sh_qp[1][w]);
        n2 += popcount(neg & sh_qp[2][w]);
        n3 += popcount(neg & sh_qp[3][w]);
    }
    int32_t dot_diff = int32_t(p0 + (p1 << 1) + (p2 << 2) + (p3 << 3))
                     - int32_t(n0 + (n1 << 1) + (n2 << 2) + (n3 << 3));
    int32_t cnt_diff = int32_t(p_cnt) - int32_t(n_cnt);
    dot_diff += simd_shuffle_xor(dot_diff, 4);
    dot_diff += simd_shuffle_xor(dot_diff, 2);
    dot_diff += simd_shuffle_xor(dot_diff, 1);
    cnt_diff += simd_shuffle_xor(cnt_diff, 4);
    cnt_diff += simd_shuffle_xor(cnt_diff, 2);
    cnt_diff += simd_shuffle_xor(cnt_diff, 1);

    if (t_in_row == 0) {
        float y_min  = qmeta[4];
        float y_step = qmeta[5];
        float delta = y_step * float(dot_diff) + y_min * float(cnt_diff);
        float d2 = fma(2.0f, delta, d1_buf[row]);
        float est2 = fma(d2, scale2[row], s_par[row]);
        float nx_par  = qmeta[0];
        float nx_perp = qmeta[1];
        float err_act = qmeta[2];
        float ub2 = est2 + fma(p.z_thresh * sigma2[row], nx_perp, fma(e_pq[row], nx_par, w_norm[row] * err_act));
        if (ub2 > ctrl->best_val) {
            atomic_fetch_add_explicit(&ctrl->s2_cnt, 1u, memory_order_relaxed);
            uint32_t g = uint32_t(row) / uint32_t(p.gr);
            atomic_fetch_or_explicit(&surv_group_bits[g >> 5], 1u << (g & 31u), memory_order_relaxed);
        }
    }
}

// Compact surviving group bitset in parallel across 256 threads into surv_groups[0..ng].
// grid = (1, 1, 1), threadgroup = (256, 1, 1)
kernel void rabitq_compact_surv_f32(
    device const uint32_t* surv_group_bits [[buffer(0)]],
    device uint32_t*       surv_groups     [[buffer(1)]],
    device IndirectArgs*   ind_mm          [[buffer(2)]],
    device IndirectArgs*   ind_epi         [[buffer(3)]],
    device RabitqCtrl*     ctrl            [[buffer(4)]],
    constant RabitqParams& p               [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint32_t s2 = atomic_load_explicit(&ctrl->s2_cnt, memory_order_relaxed);
    const uint32_t fb = atomic_load_explicit(&ctrl->fallback, memory_order_relaxed);
    const bool bad = (fb != 0u || s2 > uint32_t(p.max_check) || !isfinite(ctrl->best_val));
    if (bad) {
        if (tid == 0u) {
            atomic_store_explicit(&ctrl->fallback, 1u, memory_order_relaxed);
            atomic_store_explicit(&ctrl->n_surv_groups, 0u, memory_order_relaxed);
            ind_mm[0] = IndirectArgs{ 0u, 1u, 1u };
            ind_epi[0] = IndirectArgs{ 0u, 1u, 1u };
        }
        return;
    }
    for (int w = int(tid); w < p.n_bit_words; w += 256) {
        uint32_t bits = surv_group_bits[w];
        while (bits != 0u) {
            uint32_t b = ctz(bits);
            uint32_t g = uint32_t(w) * 32u + b;
            if (int(g) < p.n_total_groups) {
                uint32_t slot = atomic_fetch_add_explicit(&ctrl->n_surv_groups, 1u, memory_order_relaxed);
                if (int(slot) < p.max_groups) {
                    surv_groups[slot] = g;
                } else {
                    atomic_store_explicit(&ctrl->fallback, 1u, memory_order_relaxed);
                }
            }
            bits &= (bits - 1u);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0u) {
        if (atomic_load_explicit(&ctrl->fallback, memory_order_relaxed) != 0u) {
            atomic_store_explicit(&ctrl->n_surv_groups, 0u, memory_order_relaxed);
            ind_mm[0] = IndirectArgs{ 0u, 1u, 1u };
            ind_epi[0] = IndirectArgs{ 0u, 1u, 1u };
        } else {
            uint32_t ng = atomic_load_explicit(&ctrl->n_surv_groups, memory_order_relaxed);
            ind_mm[0] = IndirectArgs{ ng * uint32_t(p.tgs_per_group), 1u, 1u };
            ind_epi[0] = IndirectArgs{ ng, 1u, 1u };
        }
    }
}

// ============================================================================
// GPU-Resident Batched Verification Kernels (M <= 8 in 1 CB, IP-652)
// ============================================================================

// Batched RMSNorm + A8 prep: grid = (n / 128, m, 1), threadgroup = (128, 1, 1)
kernel void qwen_rmsnorm_a8_batch_f32(
    device const float*       x       [[buffer(0)]],
    device const float*       w       [[buffer(1)]],
    device float*             xn_out  [[buffer(2)]],
    device const uint32_t*    suh     [[buffer(3)]],
    device int8_t*            q8_lin  [[buffer(4)]],
    device float*             sx_out  [[buffer(5)]],
    device int32_t*           sum_out [[buffer(6)]],
    constant RmsNormA8Params& p       [[buffer(7)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid.y);
    const size_t roff = size_t(row) * size_t(p.n);
    const int n_blks = p.n >> 7;
    device const float* xr = x + roff;

    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 128) {
        float v = xr[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sh_ss[4];
    float sg_ss = simd_sum(ss);
    if (lane == 0u) sh_ss[simd_gid] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(((sh_ss[0] + sh_ss[1]) + (sh_ss[2] + sh_ss[3])) / float(p.n) + p.eps);

    const int blk = int(tgid.x);
    const int idx = blk * 128 + int(tid);
    float v = xr[idx] * inv * w[idx];
    if (p.write_xn != 0) xn_out[roff + size_t(idx)] = v;
    if (p.has_suh != 0 && read_bit_dev(suh, idx)) v = -v;

    threadgroup float sh[128];
    sh[tid] = v;
    if (p.rot_in > 1) {
        hadamard_tg_128(sh, tid, p.rot_in);
    }
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv_q = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv_q)), -127, 127);
    q8_lin[roff + size_t(idx)] = int8_t(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const int boff = row * n_blks + blk;
        sx_out[boff] = sx;
        sum_out[boff] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

// Batched A8 prep (without RMSNorm): grid = (cols_k / 128, m, 1), threadgroup = (128, 1, 1)
kernel void fitq2_a8_prep_batch_f32(
    device const float*    x_in    [[buffer(0)]],
    device const uint32_t* suh     [[buffer(1)]],
    device int8_t*         q8_lin  [[buffer(2)]],
    device float*          sx_out  [[buffer(3)]],
    device int32_t*        sum_out [[buffer(4)]],
    constant A8PrepParams& p       [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid.y);
    const int blk = int(tgid.x);
    const int n_blks = p.cols_k >> 7;
    const int idx = blk * 128 + int(tid);
    const size_t off = size_t(row) * size_t(p.cols_k) + size_t(idx);

    float v = x_in[off];
    if (p.has_suh != 0 && read_bit_dev(suh, idx)) v = -v;
    threadgroup float sh[128];
    sh[tid] = v;
    if (p.rot_in > 1) {
        hadamard_tg_128(sh, tid, p.rot_in);
    }
    const float val = sh[tid];
    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv_q = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv_q)), -127, 127);
    q8_lin[off] = int8_t(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const int boff = row * n_blks + blk;
        sx_out[boff] = sx;
        sum_out[boff] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

// Batched fused FFN epilogue + SwiGLU + A8 prep: grid = (n_ff / 128, m, 1), threadgroup = (128, 1, 1)
kernel void qwen_ffn_epi_swiglu_a8_batch_f32(
    device const float*    gate_in   [[buffer(0)]],
    device const float*    up_in     [[buffer(1)]],
    device const uint32_t* gate_svh  [[buffer(2)]],
    device const uint32_t* gate_zero [[buffer(3)]],
    device const uint32_t* up_svh    [[buffer(4)]],
    device const uint32_t* up_zero   [[buffer(5)]],
    device const uint32_t* down_suh  [[buffer(6)]],
    device int8_t*         q8_lin    [[buffer(7)]],
    device float*          sx_out    [[buffer(8)]],
    device int32_t*        sum_out   [[buffer(9)]],
    constant FfnFusedParams& p       [[buffer(10)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid.y);
    const int blk = int(tgid.x);
    const int n_blks = p.n_ff >> 7;
    const int idx = blk * 128 + int(tid);
    const size_t off = size_t(row) * size_t(p.n_ff) + size_t(idx);

    threadgroup float sh_g[128];
    threadgroup float sh_u[128];
    sh_g[tid] = gate_in[off];
    sh_u[tid] = up_in[off];
    if (p.g_rot_out > 1) hadamard_tg_128(sh_g, tid, p.g_rot_out);
    if (p.u_rot_out > 1) hadamard_tg_128(sh_u, tid, p.u_rot_out);
    if (p.g_rot_out <= 1 && p.u_rot_out <= 1) threadgroup_barrier(mem_flags::mem_threadgroup);

    float gv = sh_g[tid];
    if (p.g_has_zero != 0 && read_bit_dev(gate_zero, idx)) gv = 0.0f;
    else if (p.g_has_svh != 0 && read_bit_dev(gate_svh, idx)) gv = -gv;

    float uv = sh_u[tid];
    if (p.u_has_zero != 0 && read_bit_dev(up_zero, idx)) uv = 0.0f;
    else if (p.u_has_svh != 0 && read_bit_dev(up_svh, idx)) uv = -uv;

    float v = (gv / (1.0f + exp(-gv))) * uv;
    if (p.d_has_suh != 0 && read_bit_dev(down_suh, idx)) v = -v;
    sh_g[tid] = v;
    if (p.d_rot_in > 1) {
        hadamard_tg_128(sh_g, tid, p.d_rot_in);
    }
    const float val = sh_g[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv_q = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv_q)), -127, 127);
    q8_lin[off] = int8_t(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        const int boff = row * n_blks + blk;
        sx_out[boff] = sx;
        sum_out[boff] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

// Batched epilogue with optional residual add: grid = (rows_n / 128, m, 1), threadgroup = (128, 1, 1)
kernel void fitq2_epilogue_add_batch_f32(
    device float*           y        [[buffer(0)]],
    device float*           residual [[buffer(1)]],
    device const uint32_t*  svh      [[buffer(2)]],
    device const uint32_t*  svh_zero [[buffer(3)]],
    constant EpilogueParams& p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    const int row = int(tgid.y);
    const int r = int(tgid.x) * 128 + int(tid);
    const size_t off = size_t(row) * size_t(p.rows_n) + size_t(r);
    threadgroup float sh[128];
    sh[tid] = y[off];
    if (p.rot_out > 1) {
        hadamard_tg_128(sh, tid, p.rot_out);
    }
    float v = sh[tid];
    if (p.has_zero != 0 && read_bit_dev(svh_zero, r)) {
        v = 0.0f;
    } else if (p.has_svh != 0 && read_bit_dev(svh, r)) {
        v = -v;
    }
    if (p.add_residual != 0) {
        residual[off] += v;
    } else {
        y[off] = v;
    }
}

// Batched argmax stage 1: grid = (ceil(vocab / 1024), m, 1), threadgroup = (256, 1, 1)
kernel void qwen_argmax_batch_s1_f32(
    device const float*  logits   [[buffer(0)]],
    device float*        part_val [[buffer(1)]],
    device uint32_t*     part_idx [[buffer(2)]],
    constant ArgmaxParams& p      [[buffer(3)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid.y);
    const int n_groups = (p.n + 1023) / 1024;
    device const float* lg = logits + size_t(row) * size_t(p.n);
    const int base = int(tgid.x) * 1024 + int(tid);
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (int k = 0; k < 4; ++k) {
        int i = base + k * 256;
        if (i < p.n) {
            float v = lg[i];
            if (!isnan(v) && (v > bv || (v == bv && uint32_t(i) < bi))) {
                bv = v; bi = uint32_t(i);
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        uint32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sh_v[8];
    threadgroup uint32_t sh_i[8];
    if (lane == 0u) { sh_v[simd_gid] = bv; sh_i[simd_gid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sh_v[0]; uint32_t fi = sh_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sh_v[s] > fv || (sh_v[s] == fv && sh_i[s] < fi)) { fv = sh_v[s]; fi = sh_i[s]; }
        }
        const int po = row * n_groups + int(tgid.x);
        part_val[po] = fv;
        part_idx[po] = fi;
    }
}

// Batched argmax stage 2: grid = (1, m, 1), threadgroup = (256, 1, 1)
kernel void qwen_argmax_batch_s2_f32(
    device const float*    part_val [[buffer(0)]],
    device const uint32_t* part_idx [[buffer(1)]],
    device ArgmaxOut*      out_res  [[buffer(2)]],
    constant ArgmaxParams& p        [[buffer(3)]], // p.n = n_groups
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid.y);
    const int base = row * p.n;
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (int i = int(tid); i < p.n; i += 256) {
        float v = part_val[base + i];
        uint32_t idx = part_idx[base + i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_xor(bv, off);
        uint32_t oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sh_v[8];
    threadgroup uint32_t sh_i[8];
    if (lane == 0u) { sh_v[simd_gid] = bv; sh_i[simd_gid] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sh_v[0]; uint32_t fi = sh_i[0];
        for (int s = 1; s < 8; ++s) {
            if (sh_v[s] > fv || (sh_v[s] == fv && sh_i[s] < fi)) { fv = sh_v[s]; fi = sh_i[s]; }
        }
        out_res[row].best_id = (fi == 0xFFFFFFFFu) ? 0u : fi;
        out_res[row].best_score = fv;
    }
}

// Fast in-encoder u32 buffer copy for GPU-side recurrent state snapshots during verify_batch.
kernel void copy_u32_buf(
    device const uint32_t* src [[buffer(0)]],
    device uint32_t*       dst [[buffer(1)]],
    constant uint32_t&     n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] = src[gid];
}

// Zero-spill compile-time-M coalesced expanded vec4 GEMM (reads each weight word ONCE for all M tokens!).
// Compile-time M guarantees acc[0..M-1] and tot[0..M-1] stay 100% in hardware registers (zero thread-stack spills!).
template<int M>
inline void fitq2_expanded_bm_vec4_impl(
    device const uint32_t* expanded,
    device const float*    srow,
    device const char4*    a8_lin,
    device const float*    sx,
    device const int32_t*  sum_a,
    device float*          dst,
    constant Fitq2Params&  p,
    uint tgid, uint simd_gid, uint lane
) {
    const int row = int(tgid) * 32 + int(simd_gid) * 8 + int(lane >> 2);
    if (row >= p.rows_n) return;
    const int k_u32 = p.cols_k >> 2;
    const int n_blocks = p.cols_k >> 7;
    const int t4 = int(lane & 3u);

    device const uint32_t* w_row = expanded + size_t(row) * size_t(k_u32);
    float tot[M];
    #pragma unroll
    for (int bi = 0; bi < M; ++bi) tot[bi] = 0.0f;

    for (int blk = 0; blk < n_blocks; ++blk) {
        const int b32 = blk * 32;
        float acc[M];
        #pragma unroll
        for (int bi = 0; bi < M; ++bi) acc[bi] = 0.0f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int idx = b32 + s * 4 + t4;
            uint32_t wv = w_row[idx];
            float4 wf = float4(float(wv & 0xFFu),
                               float((wv >> 8) & 0xFFu),
                               float((wv >> 16) & 0xFFu),
                               float((wv >> 24) & 0xFFu));
            #pragma unroll
            for (int bi = 0; bi < M; ++bi) {
                char4 av = a8_lin[size_t(bi) * size_t(k_u32) + size_t(idx)];
                acc[bi] += dot(wf, float4(float(av.x), float(av.y), float(av.z), float(av.w)));
            }
        }
        #pragma unroll
        for (int bi = 0; bi < M; ++bi) {
            float a = acc[bi];
            a += simd_shuffle_xor(a, 2);
            a += simd_shuffle_xor(a, 1);
            if (t4 == 0) {
                const int boff = bi * n_blocks + blk;
                float raw_blk = 2.0f * a - float(p.centre_x2 * sum_a[boff]);
                tot[bi] = fma(raw_blk, sx[boff], tot[bi]);
            }
        }
    }
    if (t4 == 0) {
        const float sc = 0.5f * p.unit * srow[row];
        #pragma unroll
        for (int bi = 0; bi < M; ++bi) {
            dst[size_t(bi) * size_t(p.y_stride) + size_t(row)] = tot[bi] * sc;
        }
    }
}

#define DEFINE_BM_VEC4(M_VAL) \
kernel void fitq2_matmul_expanded_m##M_VAL##_v4( \
    device const uint32_t* expanded [[buffer(0)]], \
    device const float*    srow     [[buffer(1)]], \
    device const char4*    a8_lin   [[buffer(2)]], \
    device const float*    sx       [[buffer(3)]], \
    device const int32_t*  sum_a    [[buffer(4)]], \
    device float*          dst      [[buffer(5)]], \
    constant Fitq2Params&  p        [[buffer(6)]], \
    uint tgid     [[threadgroup_position_in_grid]], \
    uint simd_gid [[simdgroup_index_in_threadgroup]], \
    uint lane     [[thread_index_in_simdgroup]] \
) { fitq2_expanded_bm_vec4_impl<M_VAL>(expanded, srow, a8_lin, sx, sum_a, dst, p, tgid, simd_gid, lane); }

DEFINE_BM_VEC4(1)
DEFINE_BM_VEC4(2)
DEFINE_BM_VEC4(3)
DEFINE_BM_VEC4(4)
DEFINE_BM_VEC4(5)
#undef DEFINE_BM_VEC4

// ============================================================================
// GPU-Resident Single-Command-Buffer Decode Kernels (Inkling 2 Mini M=1)
// ============================================================================

struct InkMatRef {
    uint64_t tiles_off;
    uint64_t srow_off;
    uint64_t suh_off;
    uint64_t svh_off;
    uint64_t zero_off;
    int32_t  code_idx;
    int32_t  words_per_tile;
    int32_t  centre_x2;
    int32_t  rot_in;
    int32_t  rot_out;
    int32_t  flags;
    float    unit;
    int32_t  _pad;
};

struct InkExpertDesc {
    InkMatRef gate;
    InkMatRef up;
    InkMatRef down;
};

struct InkMixParams {
    int32_t dm;
    int32_t n_blocks;
    int32_t nq;
};

// grid = (1, 1, 1), tg = (256, 1, 1)
// Mixes [blocks[0..n_blocks], cur] with queries[0..nq] (nq <= 4, k = n_blocks + 1 <= 8).
kernel void ink_mix_f32(
    device const float*   blocks [[buffer(0)]],
    device const float*   cur    [[buffer(1)]],
    device const float*   query  [[buffer(2)]],
    device float*         out    [[buffer(3)]],
    constant InkMixParams& p     [[buffer(4)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int k = p.n_blocks + 1;
    const float scale = rsqrt(float(p.dm));
    const float inv_dm = 1.0f / float(p.dm);
    threadgroup float sh_red[8];
    threadgroup float sh_w[4][8];
    threadgroup float sh_inv[8];

    for (int i = 0; i < k; ++i) {
        device const float* row = (i < p.n_blocks) ? (blocks + size_t(i) * size_t(p.dm)) : cur;
        float ss = 0.0f;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int idx = int(tid); idx < p.dm; idx += 256) {
            float v = row[idx];
            ss = fma(v, v, ss);
            if (p.nq > 0) d0 = fma(v, query[idx], d0);
            if (p.nq > 1) d1 = fma(v, query[p.dm + idx], d1);
            if (p.nq > 2) d2 = fma(v, query[2 * p.dm + idx], d2);
            if (p.nq > 3) d3 = fma(v, query[3 * p.dm + idx], d3);
        }
        float sg_ss = simd_sum(ss);
        if (lane == 0u) sh_red[simd_gid] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_ss = ((sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]))
                         + ((sh_red[4] + sh_red[5]) + (sh_red[6] + sh_red[7]));
            sh_inv[i] = rsqrt(tot_ss * inv_dm + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_i = sh_inv[i];
        if (p.nq > 0) {
            float sg = simd_sum(d0);
            if (lane == 0u) sh_red[simd_gid] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float s = (((sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]))
                         + ((sh_red[4] + sh_red[5]) + (sh_red[6] + sh_red[7])));
                sh_w[0][i] = (s * inv_i) * scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.nq > 1) {
            float sg = simd_sum(d1);
            if (lane == 0u) sh_red[simd_gid] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float s = (((sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]))
                         + ((sh_red[4] + sh_red[5]) + (sh_red[6] + sh_red[7])));
                sh_w[1][i] = (s * inv_i) * scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.nq > 2) {
            float sg = simd_sum(d2);
            if (lane == 0u) sh_red[simd_gid] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float s = (((sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]))
                         + ((sh_red[4] + sh_red[5]) + (sh_red[6] + sh_red[7])));
                sh_w[2][i] = (s * inv_i) * scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (p.nq > 3) {
            float sg = simd_sum(d3);
            if (lane == 0u) sh_red[simd_gid] = sg;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float s = (((sh_red[0] + sh_red[1]) + (sh_red[2] + sh_red[3]))
                         + ((sh_red[4] + sh_red[5]) + (sh_red[6] + sh_red[7])));
                sh_w[3][i] = (s * inv_i) * scale;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid == 0u) {
        for (int j = 0; j < p.nq; ++j) {
            float mx = sh_w[j][0];
            for (int i = 1; i < k; ++i) mx = fmax(mx, sh_w[j][i]);
            float sum = 0.0f;
            for (int i = 0; i < k; ++i) {
                float e = exp(sh_w[j][i] - mx);
                sh_w[j][i] = e;
                sum += e;
            }
            float inv_sum = 1.0f / sum;
            for (int i = 0; i < k; ++i) {
                sh_w[j][i] = (sh_w[j][i] * inv_sum) * sh_inv[i];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < p.dm; idx += 256) {
        for (int j = 0; j < p.nq; ++j) {
            float acc = 0.0f;
            for (int i = 0; i < k; ++i) {
                device const float* row = (i < p.n_blocks) ? (blocks + size_t(i) * size_t(p.dm)) : cur;
                acc = fma(sh_w[j][i], row[idx], acc);
            }
            out[size_t(j) * size_t(p.dm) + size_t(idx)] = acc;
        }
    }
}

struct InkCopyParams {
    int32_t n;
};

// grid = ((n + 255) / 256, 1, 1), tg = (256, 1, 1)
kernel void ink_vec_copy_f32(
    device const float*   src [[buffer(0)]],
    device float*         dst [[buffer(1)]],
    constant InkCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (int(gid) < p.n) dst[gid] = src[gid];
}

struct InkCtrlPairParams {
    int32_t dm;
    int32_t msg_off;
};

// RMS-norm x[0..dm] and msg[msg_off..msg_off+dm] (eps=1e-6) into g[0..2*dm].
// grid = (1, 1, 1), tg = (256, 1, 1)
kernel void ink_ctrl_rms_pair_f32(
    device const float*      x   [[buffer(0)]],
    device const float*      msg [[buffer(1)]],
    device float*            g   [[buffer(2)]],
    constant InkCtrlPairParams& p [[buffer(3)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    float sx = 0.0f, sm = 0.0f;
    for (int i = int(tid); i < p.dm; i += 256) {
        float vx = x[i];
        float vm = msg[p.msg_off + i];
        sx = fma(vx, vx, sx);
        sm = fma(vm, vm, sm);
    }
    threadgroup float shx[8], shm[8];
    float sgx = simd_sum(sx);
    float sgm = simd_sum(sm);
    if (lane == 0u) { shx[simd_gid] = sgx; shm[simd_gid] = sgm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_x = rsqrt((((shx[0] + shx[1]) + (shx[2] + shx[3])) + ((shx[4] + shx[5]) + (shx[6] + shx[7]))) / float(p.dm) + 1e-6f);
    float inv_m = rsqrt((((shm[0] + shm[1]) + (shm[2] + shm[3])) + ((shm[4] + shm[5]) + (shm[6] + shm[7]))) / float(p.dm) + 1e-6f);
    for (int i = int(tid); i < p.dm; i += 256) {
        g[i] = x[i] * inv_x;
        g[p.dm + i] = msg[p.msg_off + i] * inv_m;
    }
}

struct InkF32GemvParams {
    int32_t rows;
    int32_t cols;
};

// Coalesced float4 GEMV (1 SIMD group per row, 4 rows per TG).
// grid = ((rows + 3) / 4, 1, 1), tg = (128, 1, 1)
kernel void ink_f32_gemv_f32(
    device const float4*      w   [[buffer(0)]],
    device const float4*      x   [[buffer(1)]],
    device float*             dst [[buffer(2)]],
    constant InkF32GemvParams& p  [[buffer(3)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid) * 4 + int(simd_gid);
    if (row >= p.rows) return;
    const int c4 = p.cols >> 2;
    device const float4* wr = w + size_t(row) * size_t(c4);
    float acc = 0.0f;
    for (int k = int(lane); k < c4; k += 32) {
        acc += dot(wr[k], x[k]);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) dst[row] = sum;
}

struct InkCtrlApplyParams {
    int32_t dm;
    int32_t rank;
    int32_t msg_off;
};

// grid = ((dm + 7) / 8, 1, 1), tg = (128, 1, 1) -> 16 lanes per output element (8 rows/TG).
kernel void ink_ctrl_apply_f32(
    device float*              x      [[buffer(0)]],
    device const float*        msg    [[buffer(1)]],
    device const float*        low    [[buffer(2)]],
    device const float4*       gain_w [[buffer(3)]],
    device const float4*       forg_w [[buffer(4)]],
    constant InkCtrlApplyParams& p    [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int sub_row = int(tid >> 4);      // 0..7
    const int lane16  = int(tid & 15u);     // 0..15
    const int row = int(tgid) * 8 + sub_row;
    if (row >= p.dm) return;
    const int r4 = p.rank >> 2; // 16 for rank=64
    device const float4* low4 = reinterpret_cast<device const float4*>(low);
    float gv = 0.0f, fv = 0.0f;
    for (int k = lane16; k < r4; k += 16) {
        float4 lv = low4[k];
        gv += dot(gain_w[size_t(row) * size_t(r4) + size_t(k)], lv);
        fv += dot(forg_w[size_t(row) * size_t(r4) + size_t(k)], lv);
    }
    // Reduce across 16 adjacent lanes within SIMD group
    gv += simd_shuffle_xor(gv, 8);
    gv += simd_shuffle_xor(gv, 4);
    gv += simd_shuffle_xor(gv, 2);
    gv += simd_shuffle_xor(gv, 1);
    fv += simd_shuffle_xor(fv, 8);
    fv += simd_shuffle_xor(fv, 4);
    fv += simd_shuffle_xor(fv, 2);
    fv += simd_shuffle_xor(fv, 1);
    if (lane16 == 0) {
        float g_a = tanh(gv);
        float f_a = tanh(fv);
        float xv = x[row];
        x[row] = (xv - f_a * xv) + g_a * msg[p.msg_off + row];
    }
}

struct InkQ8GemvParams {
    int32_t rows;
    int32_t cols;
    float   softcap;
};

// Direct 34-byte Q8_0 GEMV (zero extra RAM, zero copy).
// 1 SIMD group per row, 4 rows per TG: grid = ((rows + 3) / 4, 1, 1), tg = (128, 1, 1)
kernel void ink_q8_0_gemv_f32(
    device const uchar*       w   [[buffer(0)]],
    device const float*       x   [[buffer(1)]],
    device float*             dst [[buffer(2)]],
    constant InkQ8GemvParams& p   [[buffer(3)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid) * 4 + int(simd_gid);
    if (row >= p.rows) return;
    const int nblk = p.cols >> 5; // 32 elems per Q8_0 block
    const size_t row_bytes = size_t(nblk) * 34u;
    device const uchar* rp = w + size_t(row) * row_bytes;
    float acc = 0.0f;
    for (int b = int(lane); b < nblk; b += 32) {
        device const uchar* bp = rp + size_t(b) * 34u;
        ushort d_bits = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
        float d = float(as_type<half>(d_bits));
        device const char* qs = reinterpret_cast<device const char*>(bp + 2);
        device const float4* x4 = reinterpret_cast<device const float4*>(x + b * 32);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int o = j * 4;
            float4 qv = float4(float(qs[o]), float(qs[o + 1]), float(qs[o + 2]), float(qs[o + 3]));
            s += dot(qv, x4[j]);
        }
        acc = fma(s, d, acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (p.softcap != 0.0f) {
            sum = tanh(sum / p.softcap) * p.softcap;
        }
        dst[row] = sum;
    }
}

struct InkConvParams {
    int32_t c;
    int32_t heads;
    int32_t has_dyn;
    float   scale;
};

// grid = ((c + 127) / 128, 1, 1), tg = (128, 1, 1)
kernel void ink_conv_step_f32(
    device float*            x    [[buffer(0)]],
    device const float*      taps [[buffer(1)]],
    device const float*      dyn  [[buffer(2)]],
    device float*            hist [[buffer(3)]],
    constant InkConvParams&  p    [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const int i = int(gid);
    if (i >= p.c) return;
    float h0 = hist[i];
    float h1 = hist[p.c + i];
    float h2 = hist[2 * p.c + i];
    float cur = x[i];
    device const float* w = taps + size_t(i) * 4u;
    float out = (((h0 * w[0]) + (h1 * w[1])) + (h2 * w[2])) + (cur * w[3]);
    if (p.has_dyn != 0) {
        const int hh = i / (p.c / p.heads);
        device const float* t = dyn + size_t(hh) * 4u;
        out = (((out + cur * t[0]) + h2 * t[1]) + h1 * t[2]) + h0 * t[3];
    }
    x[i] = (cur + out) * p.scale;
    hist[i] = h1;
    hist[p.c + i] = h2;
    hist[2 * p.c + i] = cur;
}

struct InkAttnPrepParams {
    int32_t nh;
    int32_t nkv;
    int32_t hd;
    int32_t nr;
    int32_t cap;
    int32_t slot;
    float   qk_clip;
    float   rel_clip;
    float   tau;
    float   eps;
};

// Clips Q (+q_clip), rel (+rel_clip), scales by tau; clips K, RMS-norms V, stores FP16 K/V at `slot`.
// grid = (nh + nkv, 1, 1), tg = (128, 1, 1)
kernel void ink_attn_prep_f32(
    device float*               q       [[buffer(0)]],
    device float*               rel     [[buffer(1)]],
    device const float*         k       [[buffer(2)]],
    device const float*         v       [[buffer(3)]],
    device const float*         q_clip  [[buffer(4)]],
    device const float*         rel_clip [[buffer(5)]],
    device half*                k_cache [[buffer(6)]],
    device half*                v_cache [[buffer(7)]],
    constant InkAttnPrepParams& p       [[buffer(8)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[4];
    if (int(tgid) < p.nh) {
        const int hh = int(tgid);
        const int idx = hh * p.hd + int(tid);
        float qv = q[idx] * q_clip[idx];
        float sg = simd_sum(qv * qv);
        if (lane == 0u) sh[simd_gid] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nrm = sqrt((sh[0] + sh[1]) + (sh[2] + sh[3])) + 1e-6f;
        float fq = clamp(p.qk_clip / nrm, 0.0f, 1.0f) * p.tau;
        q[idx] = qv * fq;

        if (simd_gid == 0u) {
            float rv = 0.0f;
            if (int(lane) < p.nr) {
                rv = rel[hh * p.nr + int(lane)] * rel_clip[hh * p.nr + int(lane)];
            }
            float rnrm = sqrt(simd_sum(rv * rv)) + 1e-6f;
            float fr = clamp(p.rel_clip / rnrm, 0.0f, 1.0f) * p.tau;
            if (int(lane) < p.nr) {
                rel[hh * p.nr + int(lane)] = rv * fr;
            }
        }
    } else {
        const int g = int(tgid) - p.nh;
        const int idx = g * p.hd + int(tid);
        float kv = k[idx];
        float sg_k = simd_sum(kv * kv);
        if (lane == 0u) sh[simd_gid] = sg_k;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float knrm = sqrt((sh[0] + sh[1]) + (sh[2] + sh[3])) + 1e-6f;
        float fk = clamp(p.qk_clip / knrm, 0.0f, 1.0f);
        const size_t c_off = (size_t(g) * size_t(p.cap) + size_t(p.slot)) * size_t(p.hd) + size_t(tid);
        k_cache[c_off] = half(kv * fk);

        float vv = v[idx];
        float sg_v = simd_sum(vv * vv);
        if (lane == 0u) sh[simd_gid] = sg_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v_ss = (sh[0] + sh[1]) + (sh[2] + sh[3]);
        float v_inv = rsqrt(v_ss / float(p.hd) + p.eps);
        v_cache[c_off] = half(vv * v_inv);
    }
}

struct InkAttnParams {
    int32_t nh;
    int32_t nkv;
    int32_t hd;
    int32_t nr;
    int32_t ext;
    int32_t cap;
    int32_t pos;
    int32_t start;
    float   scale;
};

// Inkling causal attention (SWA or full) with relative distance bias + per-head sink + output gate.
// grid = (nh, 1, 1), tg = (128, 1, 1) -> 4 SIMD groups split keys; lane l holds 4 elems of hd=128.
kernel void ink_attn_swa_full_f32(
    device const float*    q       [[buffer(0)]],
    device const float*    rel     [[buffer(1)]],
    device const float*    rel_b   [[buffer(2)]],
    device const float*    sink    [[buffer(3)]],
    device const float*    gate    [[buffer(4)]],
    device const half*     k_cache [[buffer(5)]],
    device const half*     v_cache [[buffer(6)]],
    device float*          att     [[buffer(7)]],
    constant InkAttnParams& p      [[buffer(8)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int hh = int(tgid);
    const int kvh = hh / (p.nh / p.nkv);
    const size_t kv_base = size_t(kvh) * size_t(p.cap) * size_t(p.hd);
    device const float4* q4p = reinterpret_cast<device const float4*>(q + size_t(hh) * size_t(p.hd));
    const float4 qv = q4p[lane] * p.scale;

    threadgroup float sh_rel[16];
    if (tid < uint(p.nr)) sh_rel[tid] = rel[size_t(hh) * size_t(p.nr) + size_t(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_s = -INFINITY;
    float l_s = 0.0f;
    float4 acc = float4(0.0f);

    for (int kp = p.start + int(simd_gid); kp <= p.pos; kp += 4) {
        const int slot = (kp >= p.cap) ? (kp % p.cap) : kp;
        const size_t row_off = kv_base + size_t(slot) * size_t(p.hd);
        device const half4* k4p = reinterpret_cast<device const half4*>(k_cache + row_off);
        device const half4* v4p = reinterpret_cast<device const half4*>(v_cache + row_off);
        float4 kv = float4(k4p[lane]);
        float s = simd_sum(dot(qv, kv));
        const int d = p.pos - kp;
        if (d < p.ext) {
            float rb = 0.0f;
            if (lane < uint(p.nr)) {
                rb = sh_rel[lane] * rel_b[size_t(d) * size_t(p.nr) + size_t(lane)];
            }
            s += simd_sum(rb);
        }
        float4 vv = float4(v4p[lane]);
        if (s > m_s) {
            float alpha = (m_s == -INFINITY) ? 0.0f : exp(m_s - s);
            m_s = s;
            l_s = fma(l_s, alpha, 1.0f);
            acc = fma(acc, alpha, vv);
        } else {
            float w = exp(s - m_s);
            l_s += w;
            acc = fma(vv, w, acc);
        }
    }

    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float4 sh_acc[4][32];
    if (lane == 0u) { sh_m[simd_gid] = m_s; sh_l[simd_gid] = l_s; }
    sh_acc[simd_gid][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_gid == 0u) {
        float sk = sink[hh];
        float top = sk;
        for (int s = 0; s < 4; ++s) top = fmax(top, sh_m[s]);
        float tot_l = (top == -INFINITY) ? 0.0f : exp(sk - top);
        float4 tot_acc = float4(0.0f);
        for (int s = 0; s < 4; ++s) {
            if (sh_m[s] != -INFINITY) {
                float e = exp(sh_m[s] - top);
                tot_l = fma(e, sh_l[s], tot_l);
                tot_acc = fma(sh_acc[s][lane], e, tot_acc);
            }
        }
        float4 out4 = (tot_l > 0.0f) ? (tot_acc * (1.0f / tot_l)) : float4(0.0f);
        device const float4* g4p = reinterpret_cast<device const float4*>(gate + size_t(hh) * size_t(p.hd));
        float4 gv = g4p[lane];
        float4 sig = 1.0f / (1.0f + exp(-gv));
        device float4* ap = reinterpret_cast<device float4*>(att + size_t(hh) * size_t(p.hd));
        ap[lane] = out4 * sig;
    }
}

struct InkPostAttnParams {
    int32_t dm;
    int32_t rot_out;
    int32_t has_svh;
    int32_t has_zero;
    int32_t push_block;
    int32_t block_slot;
    float   conv_scale;
};

// Fuses attn_out epilogue + attn_conv + (blocks[slot]=x; x=out) or (x+=out).
// grid = (dm / 128, 1, 1), tg = (128, 1, 1)
kernel void ink_post_attn_conv_add_f32(
    device const float*       raw_out [[buffer(0)]],
    device const uint32_t*    svh     [[buffer(1)]],
    device const uint32_t*    zero    [[buffer(2)]],
    device const float*       taps    [[buffer(3)]],
    device float*             hist    [[buffer(4)]],
    device float*             x       [[buffer(5)]],
    device float*             blocks  [[buffer(6)]],
    constant InkPostAttnParams& p     [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int idx = int(tgid) * 128 + int(tid);
    threadgroup float sh[128];
    sh[tid] = raw_out[idx];
    if (p.rot_out > 1) hadamard_tg_128(sh, tid, p.rot_out);
    float cur = sh[tid];
    if (p.has_zero != 0 && read_bit_dev(zero, idx)) cur = 0.0f;
    else if (p.has_svh != 0 && read_bit_dev(svh, idx)) cur = -cur;

    float h0 = hist[idx];
    float h1 = hist[p.dm + idx];
    float h2 = hist[2 * p.dm + idx];
    device const float* w = taps + size_t(idx) * 4u;
    float cv = (((h0 * w[0]) + (h1 * w[1])) + (h2 * w[2])) + (cur * w[3]);
    float val = (cur + cv) * p.conv_scale;
    hist[idx] = h1;
    hist[p.dm + idx] = h2;
    hist[2 * p.dm + idx] = cur;

    float xv = x[idx];
    if (p.push_block != 0) {
        blocks[size_t(p.block_slot) * size_t(p.dm) + size_t(idx)] = xv;
        x[idx] = val;
    } else {
        x[idx] = xv + val;
    }
}

struct InkRouterTopkParams {
    int32_t n_expert;
    int32_t n_used;
    float   w_scale;
};

// grid = (1, 1, 1), tg = (128, 1, 1) (n_expert <= 256)
kernel void ink_router_topk_f32(
    device const float*          logits    [[buffer(0)]],
    device const float*          pick_bias [[buffer(1)]],
    device uint32_t*             sel_ids   [[buffer(2)]],
    device float*                sel_w     [[buffer(3)]],
    constant InkRouterTopkParams& p        [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_p[256];
    threadgroup float sh_s[256];
    for (int e = int(tid); e < p.n_expert; e += 128) {
        float prob = 1.0f / (1.0f + exp(-logits[e]));
        sh_p[e] = prob;
        sh_s[e] = prob + pick_bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float sum_p = 0.0f;
        for (int k = 0; k < p.n_used; ++k) {
            int best_e = 0;
            float best_s = -INFINITY;
            for (int e = 0; e < p.n_expert; ++e) {
                float s = sh_s[e];
                if (s > best_s) { best_s = s; best_e = e; }
            }
            sel_ids[k] = uint32_t(best_e);
            float bp = sh_p[best_e];
            sel_w[k] = bp;
            sum_p += bp;
            sh_s[best_e] = -INFINITY;
        }
        float inv = p.w_scale / (sum_p + 1e-20f);
        for (int k = 0; k < p.n_used; ++k) {
            sel_w[k] *= inv;
        }
    }
}

struct InkMoeA8Params {
    int32_t dm;
};

// Prepares input A8 for all 8 chosen experts' gate (even tg.y) and up (odd tg.y).
// grid = (dm / 128, 2 * n_used, 1), tg = (128, 1, 1)
kernel void ink_moe_a8_prep_f32(
    device const float*          xn       [[buffer(0)]],
    device const uchar*          exp_base [[buffer(1)]],
    device const InkExpertDesc*  descs    [[buffer(2)]],
    device const uint32_t*       sel_ids  [[buffer(3)]],
    device float*                a8_f32   [[buffer(4)]],
    device float*                sx_out   [[buffer(5)]],
    device int32_t*              sum_out  [[buffer(6)]],
    constant InkMoeA8Params&     p        [[buffer(7)]],
    uint2 tgid    [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int blk = int(tgid.x);
    const int slot = int(tgid.y);
    const uint32_t eid = sel_ids[slot >> 1];
    const InkMatRef m = ((slot & 1) == 0) ? descs[eid].gate : descs[eid].up;
    const int idx = blk * 128 + int(tid);
    const int n_blk = p.dm >> 7;
    float v = xn[idx];
    if ((m.flags & 1) != 0) {
        device const uint32_t* suh = reinterpret_cast<device const uint32_t*>(exp_base + m.suh_off);
        if (read_bit_dev(suh, idx)) v = -v;
    }
    threadgroup float sh[128];
    sh[tid] = v;
    if (m.rot_in > 1) hadamard_tg_128(sh, tid, m.rot_in);
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv)), -127, 127);
    a8_f32[size_t(slot) * size_t(p.dm) + size_t(idx)] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[size_t(slot) * size_t(n_blk) + size_t(blk)] = sx;
        sum_out[size_t(slot) * size_t(n_blk) + size_t(blk)] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

struct InkMoeMatmulParams {
    int32_t rows_n;
    int32_t cols_k;
};

// All 8 experts' gate+up (even=gate, odd=up) packed M=1 GEMV in ONE dispatch!
// Every threadgroup processes a single expert matrix (zero code_idx divergence).
// grid = (d_ff / 16, 2 * n_used, 1), tg = (128, 1, 1)
kernel void ink_moe_gu_packed_m1(
    device const uchar*          exp_base [[buffer(0)]],
    device const InkExpertDesc*  descs    [[buffer(1)]],
    device const uint32_t*       sel_ids  [[buffer(2)]],
    device const float4*         a8_f32   [[buffer(3)]],
    device const float*          sx       [[buffer(4)]],
    device const int32_t*        sum_a    [[buffer(5)]],
    device float*                dst      [[buffer(6)]],
    constant InkMoeMatmulParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    const int nt = int(tgid.x);
    const int slot = int(tgid.y);
    const uint32_t eid = sel_ids[slot >> 1];
    const InkMatRef m = ((slot & 1) == 0) ? descs[eid].gate : descs[eid].up;
    const int f = int(tid & 15u);
    const int kp = int(tid >> 4);
    const int kt_total = p.cols_k >> 4;
    const int n_blocks = p.cols_k >> 7;
    const int w_words = m.words_per_tile;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);
    const float c2 = float(m.centre_x2);

    device const uint32_t* tiles = reinterpret_cast<device const uint32_t*>(exp_base + m.tiles_off);
    device const float*    srow  = reinterpret_cast<device const float*>(exp_base + m.srow_off);
    device const float4*   ap_b  = a8_f32 + size_t(slot) * size_t(p.cols_k >> 2);
    device const float*    sx_b  = sx + size_t(slot) * size_t(n_blocks);
    device const int32_t*  sm_b  = sum_a + size_t(slot) * size_t(n_blocks);

    float tot = 0.0f;
    for (int blk = kp; blk < n_blocks; blk += 8) {
        const int kt0 = blk << 3;
        float raw_blk = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kt = kt0 + j;
            device const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
            uint32_t q[4];
            decode_row_u32(m.code_idx, tw, f, q);
            device const float4* ap = ap_b + (kt << 2);
            raw_blk += dot4_u8_f32(q[0], ap[0]) + dot4_u8_f32(q[1], ap[1])
                     + dot4_u8_f32(q[2], ap[2]) + dot4_u8_f32(q[3], ap[3]);
        }
        tot = fma(2.0f * raw_blk - c2 * float(sm_b[blk]), sx_b[blk], tot);
    }

    threadgroup float sh_tot[8][16];
    sh_tot[kp][f] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kp == 0) {
        float sum = (sh_tot[0][f] + sh_tot[1][f]) + (sh_tot[2][f] + sh_tot[3][f])
                  + (sh_tot[4][f] + sh_tot[5][f]) + (sh_tot[6][f] + sh_tot[7][f]);
        const int row = nt * 16 + f;
        dst[size_t(slot) * size_t(p.rows_n) + size_t(row)] = sum * (0.5f * m.unit * srow[row]);
    }
}

struct InkMoeSituParams {
    int32_t d_ff;
    float   beta;
    float   inv_beta;
    float   lb;
    float   inv_lb;
};

// All 8 experts' fused gate_epi + up_epi + SITU + down_a8_prep in ONE dispatch.
// grid = (d_ff / 128, n_used, 1), tg = (128, 1, 1)
kernel void ink_moe_situ_a8_f32(
    device const float*         gu       [[buffer(0)]],
    device const uchar*         exp_base [[buffer(1)]],
    device const InkExpertDesc* descs    [[buffer(2)]],
    device const uint32_t*      sel_ids  [[buffer(3)]],
    device float*               a8_f32   [[buffer(4)]],
    device float*               sx_out   [[buffer(5)]],
    device int32_t*             sum_out  [[buffer(6)]],
    constant InkMoeSituParams&  p        [[buffer(7)]],
    uint2 tgid    [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int blk = int(tgid.x);
    const int e = int(tgid.y);
    const uint32_t eid = sel_ids[e];
    const InkMatRef gm = descs[eid].gate;
    const InkMatRef um = descs[eid].up;
    const InkMatRef dm_m = descs[eid].down;
    const int idx = blk * 128 + int(tid);
    const int n_blk = p.d_ff >> 7;
    threadgroup float sh[128];

    sh[tid] = gu[size_t(2 * e) * size_t(p.d_ff) + size_t(idx)];
    if (gm.rot_out > 1) hadamard_tg_128(sh, tid, gm.rot_out);
    float gv = sh[tid];
    if ((gm.flags & 4) != 0 && read_bit_dev(reinterpret_cast<device const uint32_t*>(exp_base + gm.zero_off), idx)) gv = 0.0f;
    else if ((gm.flags & 2) != 0 && read_bit_dev(reinterpret_cast<device const uint32_t*>(exp_base + gm.svh_off), idx)) gv = -gv;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = gu[size_t(2 * e + 1) * size_t(p.d_ff) + size_t(idx)];
    if (um.rot_out > 1) hadamard_tg_128(sh, tid, um.rot_out);
    float uv = sh[tid];
    if ((um.flags & 4) != 0 && read_bit_dev(reinterpret_cast<device const uint32_t*>(exp_base + um.zero_off), idx)) uv = 0.0f;
    else if ((um.flags & 2) != 0 && read_bit_dev(reinterpret_cast<device const uint32_t*>(exp_base + um.svh_off), idx)) uv = -uv;

    float act = p.beta * tanh(gv * p.inv_beta) * (1.0f / (1.0f + exp(-gv)));
    float hv = act * ((p.lb > 0.0f) ? (p.lb * tanh(uv * p.inv_lb)) : uv);
    if ((dm_m.flags & 1) != 0 && read_bit_dev(reinterpret_cast<device const uint32_t*>(exp_base + dm_m.suh_off), idx)) hv = -hv;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] = hv;
    if (dm_m.rot_in > 1) hadamard_tg_128(sh, tid, dm_m.rot_in);
    const float val = sh[tid];

    threadgroup float sh_max[4];
    float sg_m = simd_max(fabs(val));
    if (lane == 0u) sh_max[simd_gid] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = fmax(fmax(sh_max[0], sh_max[1]), fmax(sh_max[2], sh_max[3]));
    const float sx = mx / 127.0f;
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = clamp(int32_t(rint(val * inv)), -127, 127);
    a8_f32[size_t(e) * size_t(p.d_ff) + size_t(idx)] = float(q);

    threadgroup int32_t sh_sum[4];
    int32_t sg_s = simd_sum(q);
    if (lane == 0u) sh_sum[simd_gid] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sx_out[size_t(e) * size_t(n_blk) + size_t(blk)] = sx;
        sum_out[size_t(e) * size_t(n_blk) + size_t(blk)] = sh_sum[0] + sh_sum[1] + sh_sum[2] + sh_sum[3];
    }
}

// All 8 experts' down packed M=1 GEMV in ONE dispatch!
// grid = (dm / 16, n_used, 1), tg = (128, 1, 1)
kernel void ink_moe_down_packed_m1(
    device const uchar*          exp_base [[buffer(0)]],
    device const InkExpertDesc*  descs    [[buffer(1)]],
    device const uint32_t*       sel_ids  [[buffer(2)]],
    device const float4*         a8_f32   [[buffer(3)]],
    device const float*          sx       [[buffer(4)]],
    device const int32_t*        sum_a    [[buffer(5)]],
    device float*                dst      [[buffer(6)]],
    constant InkMoeMatmulParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    const int nt = int(tgid.x);
    const int e = int(tgid.y);
    const uint32_t eid = sel_ids[e];
    const InkMatRef m = descs[eid].down;
    const int f = int(tid & 15u);
    const int kp = int(tid >> 4);
    const int kt_total = p.cols_k >> 4;
    const int n_blocks = p.cols_k >> 7;
    const int w_words = m.words_per_tile;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);
    const float c2 = float(m.centre_x2);

    device const uint32_t* tiles = reinterpret_cast<device const uint32_t*>(exp_base + m.tiles_off);
    device const float*    srow  = reinterpret_cast<device const float*>(exp_base + m.srow_off);
    device const float4*   ap_b  = a8_f32 + size_t(e) * size_t(p.cols_k >> 2);
    device const float*    sx_b  = sx + size_t(e) * size_t(n_blocks);
    device const int32_t*  sm_b  = sum_a + size_t(e) * size_t(n_blocks);

    float tot = 0.0f;
    for (int blk = kp; blk < n_blocks; blk += 8) {
        const int kt0 = blk << 3;
        float raw_blk = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kt = kt0 + j;
            device const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
            uint32_t q[4];
            decode_row_u32(m.code_idx, tw, f, q);
            device const float4* ap = ap_b + (kt << 2);
            raw_blk += dot4_u8_f32(q[0], ap[0]) + dot4_u8_f32(q[1], ap[1])
                     + dot4_u8_f32(q[2], ap[2]) + dot4_u8_f32(q[3], ap[3]);
        }
        tot = fma(2.0f * raw_blk - c2 * float(sm_b[blk]), sx_b[blk], tot);
    }

    threadgroup float sh_tot[8][16];
    sh_tot[kp][f] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kp == 0) {
        float sum = (sh_tot[0][f] + sh_tot[1][f]) + (sh_tot[2][f] + sh_tot[3][f])
                  + (sh_tot[4][f] + sh_tot[5][f]) + (sh_tot[6][f] + sh_tot[7][f]);
        const int row = nt * 16 + f;
        dst[size_t(e) * size_t(p.rows_n) + size_t(row)] = sum * (0.5f * m.unit * srow[row]);
    }
}

struct InkMoeSumConvParams {
    int32_t dm;
    int32_t n_used;
    float   conv_scale;
};

// Fuses down epilogue (all 8 experts) + weighted sum + ffn_conv + residual add to x.
// grid = (dm / 128, 1, 1), tg = (128, 1, 1)
kernel void ink_moe_down_sum_conv_add_f32(
    device const float*          parts    [[buffer(0)]],
    device const uchar*          exp_base [[buffer(1)]],
    device const InkExpertDesc*  descs    [[buffer(2)]],
    device const uint32_t*       sel_ids  [[buffer(3)]],
    device const float*          sel_w    [[buffer(4)]],
    device const float*          taps     [[buffer(5)]],
    device float*                hist     [[buffer(6)]],
    device float*                x        [[buffer(7)]],
    constant InkMoeSumConvParams& p       [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int idx = int(tgid) * 128 + int(tid);
    threadgroup float sh[128];
    float cur = 0.0f;
    for (int e = 0; e < p.n_used; ++e) {
        const uint32_t eid = sel_ids[e];
        const InkMatRef m = descs[eid].down;
        sh[tid] = parts[size_t(e) * size_t(p.dm) + size_t(idx)];
        if (m.rot_out > 1) hadamard_tg_128(sh, tid, m.rot_out);
        float v = sh[tid];
        if ((m.flags & 4) != 0 && read_bit_dev(reinterpret_cast<device const uint32_t*>(exp_base + m.zero_off), idx)) v = 0.0f;
        else if ((m.flags & 2) != 0 && read_bit_dev(reinterpret_cast<device const uint32_t*>(exp_base + m.svh_off), idx)) v = -v;
        cur = fma(sel_w[e], v, cur);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float h0 = hist[idx];
    float h1 = hist[p.dm + idx];
    float h2 = hist[2 * p.dm + idx];
    device const float* w = taps + size_t(idx) * 4u;
    float cv = (((h0 * w[0]) + (h1 * w[1])) + (h2 * w[2])) + (cur * w[3]);
    float val = (cur + cv) * p.conv_scale;
    hist[idx] = h1;
    hist[p.dm + idx] = h2;
    hist[2 * p.dm + idx] = cur;
    x[idx] += val;
}

// ============================================================================
// Inkling Wave 1 Optimised Kernels (aligned Q8_0, FP16 router/ctrl, zero-switch MoE)
// ============================================================================

// Coalesced float4 ink_mix_f32 v2: 1 TG (256 threads), vectorized loads, 1 barrier per row.
// (Replaces 30 barriers with 1 + k barriers!)
kernel void ink_mix_v2_f32(
    device const float4*   blocks [[buffer(0)]],
    device const float4*   cur    [[buffer(1)]],
    device const float4*   query  [[buffer(2)]],
    device float4*         out    [[buffer(3)]],
    constant InkMixParams& p      [[buffer(4)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int k = p.n_blocks + 1;
    const int d4 = p.dm >> 2;
    const float scale = rsqrt(float(p.dm));
    const float inv_dm = 1.0f / float(p.dm);
    threadgroup float sh_ss[8];
    threadgroup float sh_d0[8], sh_d1[8], sh_d2[8], sh_d3[8];
    threadgroup float sh_w[4][8];
    threadgroup float sh_inv[8];

    for (int i = 0; i < k; ++i) {
        device const float4* row = (i < p.n_blocks) ? (blocks + size_t(i) * size_t(d4)) : cur;
        float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int idx = int(tid); idx < d4; idx += 256) {
            float4 v = row[idx];
            ss += dot(v, v);
            if (p.nq > 0) d0 += dot(v, query[idx]);
            if (p.nq > 1) d1 += dot(v, query[d4 + idx]);
            if (p.nq > 2) d2 += dot(v, query[2 * d4 + idx]);
            if (p.nq > 3) d3 += dot(v, query[3 * d4 + idx]);
        }
        float s0 = simd_sum(ss);
        float a0 = simd_sum(d0);
        float a1 = simd_sum(d1);
        float a2 = simd_sum(d2);
        float a3 = simd_sum(d3);
        if (lane == 0u) {
            sh_ss[simd_gid] = s0;
            sh_d0[simd_gid] = a0;
            sh_d1[simd_gid] = a1;
            sh_d2[simd_gid] = a2;
            sh_d3[simd_gid] = a3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_ss = ((sh_ss[0]+sh_ss[1])+(sh_ss[2]+sh_ss[3]))+((sh_ss[4]+sh_ss[5])+(sh_ss[6]+sh_ss[7]));
            float inv_i = rsqrt(tot_ss * inv_dm + 1e-6f);
            sh_inv[i] = inv_i;
            if (p.nq > 0) sh_w[0][i] = ((((sh_d0[0]+sh_d0[1])+(sh_d0[2]+sh_d0[3]))+((sh_d0[4]+sh_d0[5])+(sh_d0[6]+sh_d0[7]))) * inv_i) * scale;
            if (p.nq > 1) sh_w[1][i] = ((((sh_d1[0]+sh_d1[1])+(sh_d1[2]+sh_d1[3]))+((sh_d1[4]+sh_d1[5])+(sh_d1[6]+sh_d1[7]))) * inv_i) * scale;
            if (p.nq > 2) sh_w[2][i] = ((((sh_d2[0]+sh_d2[1])+(sh_d2[2]+sh_d2[3]))+((sh_d2[4]+sh_d2[5])+(sh_d2[6]+sh_d2[7]))) * inv_i) * scale;
            if (p.nq > 3) sh_w[3][i] = ((((sh_d3[0]+sh_d3[1])+(sh_d3[2]+sh_d3[3]))+((sh_d3[4]+sh_d3[5])+(sh_d3[6]+sh_d3[7]))) * inv_i) * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        for (int j = 0; j < p.nq; ++j) {
            float mx = sh_w[j][0];
            for (int i = 1; i < k; ++i) mx = fmax(mx, sh_w[j][i]);
            float sum = 0.0f;
            for (int i = 0; i < k; ++i) { float e = exp(sh_w[j][i] - mx); sh_w[j][i] = e; sum += e; }
            float inv_s = 1.0f / sum;
            for (int i = 0; i < k; ++i) sh_w[j][i] = (sh_w[j][i] * inv_s) * sh_inv[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = int(tid); idx < d4; idx += 256) {
        float4 r0 = float4(0.0f), r1 = float4(0.0f), r2 = float4(0.0f), r3 = float4(0.0f);
        for (int i = 0; i < k; ++i) {
            device const float4* row = (i < p.n_blocks) ? (blocks + size_t(i) * size_t(d4)) : cur;
            float4 rv = row[idx];
            if (p.nq > 0) r0 = fma(rv, sh_w[0][i], r0);
            if (p.nq > 1) r1 = fma(rv, sh_w[1][i], r1);
            if (p.nq > 2) r2 = fma(rv, sh_w[2][i], r2);
            if (p.nq > 3) r3 = fma(rv, sh_w[3][i], r3);
        }
        if (p.nq > 0) out[idx] = r0;
        if (p.nq > 1) out[d4 + idx] = r1;
        if (p.nq > 2) out[2 * d4 + idx] = r2;
        if (p.nq > 3) out[3 * d4 + idx] = r3;
    }
}

// High-occupancy FP16 GEMV: 1 TG (128 threads = 4 SIMD groups) per row!
// grid = (rows, 1, 1), tg = (128, 1, 1) -> 4x more TGs & full DRAM latency hiding on M1 Max.
kernel void ink_f16_gemv_1tg_f32(
    device const half4*        w   [[buffer(0)]],
    device const float4*       x   [[buffer(1)]],
    device float*              dst [[buffer(2)]],
    constant InkF32GemvParams& p   [[buffer(3)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid);
    const int c4 = p.cols >> 2;
    device const half4* wr = w + size_t(row) * size_t(c4);
    float acc = 0.0f;
    for (int k = int(tid); k < c4; k += 128) {
        acc += dot(float4(wr[k]), x[k]);
    }
    threadgroup float sh[4];
    float sg = simd_sum(acc);
    if (lane == 0u) sh[simd_gid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) dst[row] = (sh[0] + sh[1]) + (sh[2] + sh[3]);
}

// High-occupancy FP16 ctrl_apply: 16 lanes per output element (8 rows/TG), half4 weights!
// grid = ((dm + 7) / 8, 1, 1), tg = (128, 1, 1)
kernel void ink_ctrl_apply_f16_f32(
    device float*                x      [[buffer(0)]],
    device const float*          msg    [[buffer(1)]],
    device const float*          low    [[buffer(2)]],
    device const half4*          gain_w [[buffer(3)]],
    device const half4*          forg_w [[buffer(4)]],
    constant InkCtrlApplyParams& p      [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int sub_row = int(tid >> 4);
    const int lane16  = int(tid & 15u);
    const int row = int(tgid) * 8 + sub_row;
    if (row >= p.dm) return;
    const int r4 = p.rank >> 2;
    device const float4* low4 = reinterpret_cast<device const float4*>(low);
    float gv = 0.0f, fv = 0.0f;
    for (int k = lane16; k < r4; k += 16) {
        float4 lv = low4[k];
        gv += dot(float4(gain_w[size_t(row) * size_t(r4) + size_t(k)]), lv);
        fv += dot(float4(forg_w[size_t(row) * size_t(r4) + size_t(k)]), lv);
    }
    gv += simd_shuffle_xor(gv, 8);
    gv += simd_shuffle_xor(gv, 4);
    gv += simd_shuffle_xor(gv, 2);
    gv += simd_shuffle_xor(gv, 1);
    fv += simd_shuffle_xor(fv, 8);
    fv += simd_shuffle_xor(fv, 4);
    fv += simd_shuffle_xor(fv, 2);
    fv += simd_shuffle_xor(fv, 1);
    if (lane16 == 0) {
        float xv = x[row];
        x[row] = (xv - tanh(fv) * xv) + tanh(gv) * msg[p.msg_off + row];
    }
}

// High-bandwidth aligned char4 + half Q8_0 GEMV (measured ~310+ GB/s on M1 Max!).
// Layout: qs is [rows * cols/4] char4, ds is [rows * cols/32] half.
// 1 SIMD group per row, 4 rows per TG: grid = ((rows + 3) / 4, 1, 1), tg = (128, 1, 1)
kernel void ink_q8_aligned_gemv_f32(
    device const char4*       qs  [[buffer(0)]],
    device const half*        ds  [[buffer(1)]],
    device const float4*      x   [[buffer(2)]],
    device float*             dst [[buffer(3)]],
    constant InkQ8GemvParams& p   [[buffer(4)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid) * 4 + int(simd_gid);
    if (row >= p.rows) return;
    const int c4 = p.cols >> 2;
    const int nblk = p.cols >> 5;
    device const char4* qr = qs + size_t(row) * size_t(c4);
    device const half*  dr = ds + size_t(row) * size_t(nblk);
    float acc = 0.0f;
    for (int k4 = int(lane); k4 < c4; k4 += 32) {
        float d = float(dr[k4 >> 3]);
        acc = fma(dot(float4(qr[k4]), x[k4]), d, acc);
    }
    float sum = simd_sum(acc);
    if (lane == 0u) {
        if (p.softcap != 0.0f) sum = tanh(sum / p.softcap) * p.softcap;
        dst[row] = sum;
    }
}

// Switch-OUTSIDE-loop templated MoE packed GEMV — eliminates per-tile jump table & cuts registers drastically!
template <int CODE>
inline float ink_moe_eval_code(
    device const uint32_t* tiles,
    device const float4*   ap_b,
    device const float*    sx_b,
    device const int32_t*  sm_b,
    int f,
    int kp,
    int kt_total,
    int n_blocks,
    int w_words,
    int nt,
    float c2
) {
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);
    float tot = 0.0f;
    for (int blk = kp; blk < n_blocks; blk += 8) {
        const int kt0 = blk << 3;
        float raw_blk = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kt = kt0 + j;
            device const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
            uint32_t q[4];
            decode_row_u32(CODE, tw, f, q);
            device const float4* ap = ap_b + (kt << 2);
            raw_blk += dot4_u8_f32(q[0], ap[0]) + dot4_u8_f32(q[1], ap[1])
                     + dot4_u8_f32(q[2], ap[2]) + dot4_u8_f32(q[3], ap[3]);
        }
        tot = fma(2.0f * raw_blk - c2 * float(sm_b[blk]), sx_b[blk], tot);
    }
    return tot;
}

template <bool IS_DOWN>
inline void ink_moe_packed_fast_impl(
    device const uchar*          exp_base,
    device const InkExpertDesc*  descs,
    device const uint32_t*       sel_ids,
    device const float4*         a8_f32,
    device const float*          sx,
    device const int32_t*        sum_a,
    device float*                dst,
    constant InkMoeMatmulParams& p,
    threadgroup float            (&sh_tot)[8][16],
    uint2 tgid,
    uint tid
) {
    const int nt = int(tgid.x);
    const int slot = int(tgid.y);
    const uint32_t eid = IS_DOWN ? sel_ids[slot] : sel_ids[slot >> 1];
    const InkMatRef m = IS_DOWN ? descs[eid].down : (((slot & 1) == 0) ? descs[eid].gate : descs[eid].up);
    const int f = int(tid & 15u);
    const int kp = int(tid >> 4);
    const int kt_total = p.cols_k >> 4;
    const int n_blocks = p.cols_k >> 7;
    const int w_words = m.words_per_tile;
    const float c2 = float(m.centre_x2);

    device const uint32_t* tiles = reinterpret_cast<device const uint32_t*>(exp_base + m.tiles_off);
    device const float*    srow  = reinterpret_cast<device const float*>(exp_base + m.srow_off);
    device const float4*   ap_b  = a8_f32 + size_t(slot) * size_t(p.cols_k >> 2);
    device const float*    sx_b  = sx + size_t(slot) * size_t(n_blocks);
    device const int32_t*  sm_b  = sum_a + size_t(slot) * size_t(n_blocks);

    float tot = 0.0f;
    switch (m.code_idx) {
        case 4:  tot = ink_moe_eval_code<4>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 5:  tot = ink_moe_eval_code<5>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 6:  tot = ink_moe_eval_code<6>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 7:  tot = ink_moe_eval_code<7>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 8:  tot = ink_moe_eval_code<8>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 9:  tot = ink_moe_eval_code<9>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 10: tot = ink_moe_eval_code<10>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 11: tot = ink_moe_eval_code<11>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 12: tot = ink_moe_eval_code<12>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 13: tot = ink_moe_eval_code<13>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 14: tot = ink_moe_eval_code<14>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        case 15: tot = ink_moe_eval_code<15>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
        default: tot = ink_moe_eval_code<0>(tiles, ap_b, sx_b, sm_b, f, kp, kt_total, n_blocks, w_words, nt, c2); break;
    }

    sh_tot[kp][f] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kp == 0) {
        float sum = (sh_tot[0][f] + sh_tot[1][f]) + (sh_tot[2][f] + sh_tot[3][f])
                  + (sh_tot[4][f] + sh_tot[5][f]) + (sh_tot[6][f] + sh_tot[7][f]);
        const int row = nt * 16 + f;
        dst[size_t(slot) * size_t(p.rows_n) + size_t(row)] = sum * (0.5f * m.unit * srow[row]);
    }
}

kernel void ink_moe_gu_packed_fast(
    device const uchar*          exp_base [[buffer(0)]],
    device const InkExpertDesc*  descs    [[buffer(1)]],
    device const uint32_t*       sel_ids  [[buffer(2)]],
    device const float4*         a8_f32   [[buffer(3)]],
    device const float*          sx       [[buffer(4)]],
    device const int32_t*        sum_a    [[buffer(5)]],
    device float*                dst      [[buffer(6)]],
    constant InkMoeMatmulParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_tot[8][16];
    ink_moe_packed_fast_impl<false>(exp_base, descs, sel_ids, a8_f32, sx, sum_a, dst, p, sh_tot, tgid, tid);
}

kernel void ink_moe_down_packed_fast(
    device const uchar*          exp_base [[buffer(0)]],
    device const InkExpertDesc*  descs    [[buffer(1)]],
    device const uint32_t*       sel_ids  [[buffer(2)]],
    device const float4*         a8_f32   [[buffer(3)]],
    device const float*          sx       [[buffer(4)]],
    device const int32_t*        sum_a    [[buffer(5)]],
    device float*                dst      [[buffer(6)]],
    constant InkMoeMatmulParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup float sh_tot[8][16];
    ink_moe_packed_fast_impl<true>(exp_base, descs, sel_ids, a8_f32, sx, sum_a, dst, p, sh_tot, tgid, tid);
}

// Function-constant specialized packed MoE GEMV (ZERO switch in entire kernel!) + dynamic-code fast dispatch.
// Wait: we can also specialize down with 128 threads = 16 rows x 8 blocks, AND gu with 128 threads.
// Even better: warp-per-row char4-based aligned kernel for expanded experts (optional test!).
kernel void ink_moe_gu_expanded_vec4(
    device const uint4*          exp_buf  [[buffer(0)]], // unused placeholder
    device const uint4*          srow_buf [[buffer(1)]],
    device const uint64_t*       exp_ptrs [[buffer(2)]],
    device const uint32_t*       sel_ids  [[buffer(3)]],
    device const float4*         a8_f32   [[buffer(4)]],
    device const float*          sx       [[buffer(5)]],
    device const int32_t*        sum_a    [[buffer(6)]],
    device float*                dst      [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    (void)exp_buf; (void)srow_buf; (void)exp_ptrs; (void)sel_ids; (void)a8_f32;
    (void)sx; (void)sum_a; (void)dst; (void)tgid;
}

// Fused high-occupancy router scores + FP16 weights + optional direct dispatch!
// Also: parallel rmsnorm directly into out_buf, and 4x split-K aligned Q8_0 for small-row aux (sink/ktap/vtap).
// Balanced 16-thread-per-row aligned Q8_0 GEMV for output head (128 threads = 8 rows/TG -> double warps/byte!)
kernel void ink_q8_aligned_gemv_16t_f32(
    device const char4*       qs  [[buffer(0)]],
    device const half*        ds  [[buffer(1)]],
    device const float4*      x   [[buffer(2)]],
    device float*             dst [[buffer(3)]],
    constant InkQ8GemvParams& p   [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int sub_row = int(tid >> 4);
    const int lane16  = int(tid & 15u);
    const int row = int(tgid) * 8 + sub_row;
    if (row >= p.rows) return;
    const int c4 = p.cols >> 2;
    const int nblk = p.cols >> 5;
    device const char4* qr = qs + size_t(row) * size_t(c4);
    device const half*  dr = ds + size_t(row) * size_t(nblk);
    float acc = 0.0f;
    for (int k4 = lane16; k4 < c4; k4 += 16) {
        acc = fma(dot(float4(qr[k4]), x[k4]), float(dr[k4 >> 3]), acc);
    }
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lane16 == 0) {
        if (p.softcap != 0.0f) acc = tanh(acc / p.softcap) * p.softcap;
        dst[row] = acc;
    }
}

// Balanced 128-thread-per-row aligned Q8_0 head GEMV (grid = (rows, 1, 1)) — NO, too many TGs for 201K!
// 1-thread-per-group 4-rows-per-thread aligned Q8_0 GEMV for 201K output head:
// Reuses x[k4] across 4 output rows -> 4x less L1 activation reads!
// 1 SIMD group (32 threads) computes 4 rows: grid = ((rows + 15) / 16, 1, 1), tg = (128, 1, 1)
kernel void ink_q8_aligned_gemv_r4_f32(
    device const char4*       qs  [[buffer(0)]],
    device const half*        ds  [[buffer(1)]],
    device const float4*      x   [[buffer(2)]],
    device float*             dst [[buffer(3)]],
    constant InkQ8GemvParams& p   [[buffer(4)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int r0 = int(tgid) * 16 + int(simd_gid) * 4;
    if (r0 >= p.rows) return;
    const int c4 = p.cols >> 2;
    const int nblk = p.cols >> 5;
    const bool h1 = (r0 + 1) < p.rows;
    const bool h2 = (r0 + 2) < p.rows;
    const bool h3 = (r0 + 3) < p.rows;
    device const char4* q0 = qs + size_t(r0) * size_t(c4);
    device const char4* q1 = h1 ? (q0 + c4) : q0;
    device const char4* q2 = h2 ? (q1 + c4) : q0;
    device const char4* q3 = h3 ? (q2 + c4) : q0;
    device const half*  d0 = ds + size_t(r0) * size_t(nblk);
    device const half*  d1 = h1 ? (d0 + nblk) : d0;
    device const half*  d2 = h2 ? (d1 + nblk) : d0;
    device const half*  d3 = h3 ? (d2 + nblk) : d0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int k4 = int(lane); k4 < c4; k4 += 32) {
        float4 xv = x[k4];
        int bi = k4 >> 3;
        a0 = fma(dot(float4(q0[k4]), xv), float(d0[bi]), a0);
        if (h1) a1 = fma(dot(float4(q1[k4]), xv), float(d1[bi]), a1);
        if (h2) a2 = fma(dot(float4(q2[k4]), xv), float(d2[bi]), a2);
        if (h3) a3 = fma(dot(float4(q3[k4]), xv), float(d3[bi]), a3);
    }
    float s0 = simd_sum(a0);
    float s1 = simd_sum(a1);
    float s2 = simd_sum(a2);
    float s3 = simd_sum(a3);
    if (lane == 0u) {
        if (p.softcap != 0.0f) {
            s0 = tanh(s0 / p.softcap) * p.softcap;
            s1 = tanh(s1 / p.softcap) * p.softcap;
            s2 = tanh(s2 / p.softcap) * p.softcap;
            s3 = tanh(s3 / p.softcap) * p.softcap;
        }
        dst[r0] = s0;
        if (h1) dst[r0 + 1] = s1;
        if (h2) dst[r0 + 2] = s2;
        if (h3) dst[r0 + 3] = s3;
    }
}

// Balanced FP16 1-row-per-TG? No, already have ink_f16_gemv_1tg_f32!
// Also add high-occupancy F32 GEMV (1 TG per row) for exact F32 control comparison!
kernel void ink_f32_gemv_1tg_f32(
    device const float4*       w   [[buffer(0)]],
    device const float4*       x   [[buffer(1)]],
    device float*              dst [[buffer(2)]],
    constant InkF32GemvParams& p   [[buffer(3)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int row = int(tgid);
    const int c4 = p.cols >> 2;
    device const float4* wr = w + size_t(row) * size_t(c4);
    float acc = 0.0f;
    for (int k = int(tid); k < c4; k += 128) {
        acc += dot(wr[k], x[k]);
    }
    threadgroup float sh[4];
    float sg = simd_sum(acc);
    if (lane == 0u) sh[simd_gid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) dst[row] = (sh[0] + sh[1]) + (sh[2] + sh[3]);
}

// ============================================================================
// Inkling Wave 2 Mega-Fusion & Zero-Switch Balanced MoE Kernels
// ============================================================================

// Function-constant specialized packed MoE GEMV (ZERO switch, 100% balanced across kt_total/8 tiles!).
// Notice: for d_ff=1152 (kt_total=72 -> 9/warp) and dm=2304 (kt_total=144 -> 18/warp),
// EVERY warp does the exact same number of tiles (fixes 33% idle on gu and 50% idle on down!).
template <bool IS_DOWN>
inline void ink_moe_spec_impl(
    device const uchar*          exp_base,
    device const InkExpertDesc*  descs,
    device const uint32_t*       sel_ids,
    device const float4*         a8_f32,
    device const float*          sx,
    device const int32_t*        sum_a,
    device float*                dst,
    constant InkMoeMatmulParams& p,
    threadgroup uint32_t         (&sw)[8][12],
    threadgroup float            (&sh_tot)[8][16],
    uint2 tgid,
    uint tid
) {
    const int nt = int(tgid.x);
    const int slot = int(tgid.y);
    const uint32_t eid = IS_DOWN ? sel_ids[slot] : sel_ids[slot >> 1];
    const InkMatRef m = IS_DOWN ? descs[eid].down : (((slot & 1) == 0) ? descs[eid].gate : descs[eid].up);
    if (m.code_idx != kPackedCodeIdx) return;

    const int f = int(tid & 15u);
    const int kp = int(tid >> 4); // 0..7
    const int kt_total = p.cols_k >> 4;
    const int n_blocks = p.cols_k >> 7;
    const int w_words = m.words_per_tile;
    const size_t tile_row_base = size_t(nt) * size_t(kt_total);
    const float c2 = float(m.centre_x2);

    device const uint32_t* tiles = reinterpret_cast<device const uint32_t*>(exp_base + m.tiles_off);
    device const float*    srow  = reinterpret_cast<device const float*>(exp_base + m.srow_off);
    device const float4*   ap_b  = a8_f32 + size_t(slot) * size_t(p.cols_k >> 2);
    device const float*    sx_b  = sx + size_t(slot) * size_t(n_blocks);
    device const int32_t*  sm_b  = sum_a + size_t(slot) * size_t(n_blocks);

    float tot = 0.0f;
    if (kPackedCodeIdx == 4) {
        for (int kt = kp; kt < kt_total; kt += 8) {
            device const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * 12u;
            if (f < 12) sw[kp][f] = tw[f];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const uint32_t* w = sw[kp];
            uint32_t q[4];
            for (int h = 0; h < 2; ++h) {
                const int idx = 2 * f + h;
                int b = (idx + 1) * 12 - 32;
                if (b < 0) b += 384;
                const int i0 = b >> 5;
                const int i1 = (i0 + 1 == 12) ? 0 : (i0 + 1);
                const uint32_t x = fshl32(w[i0], w[i1], b & 31);
                const uint32_t a = x * K0_MUL[idx & 3];
                const uint32_t bw = x * K1_MUL[idx & 3];
                q[2 * h]     = a  - 15u * ((a  >> 4) & 0x0F0F0F0Fu);
                q[2 * h + 1] = bw - 15u * ((bw >> 4) & 0x0F0F0F0Fu);
            }
            device const float4* ap = ap_b + (kt << 2);
            const float raw = dot4_u8_f32(q[0], ap[0]) + dot4_u8_f32(q[1], ap[1])
                            + dot4_u8_f32(q[2], ap[2]) + dot4_u8_f32(q[3], ap[3]);
            const int blk = kt >> 3;
            const float sb = sx_b[blk];
            const float bias = ((kt & 7) == 0) ? (c2 * float(sm_b[blk])) : 0.0f;
            tot = fma(2.0f * raw - bias, sb, tot);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (kPackedCodeIdx == 7) {
        for (int kt = kp; kt < kt_total; kt += 8) {
            device const uint32_t* w = tiles + (tile_row_base + size_t(kt)) * 20u;
            device const float4* ap = ap_b + (kt << 2);
            float raw = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = 4 * f + i;
                int b = (idx + 1) * 10 - 32;
                if (b < 0) b += 640;
                const int i0 = b >> 5;
                const int i1 = (i0 + 1 == 20) ? 0 : (i0 + 1);
                const uint32_t x = fshl32(w[i0], w[i1], b & 31);
                const uint32_t av = x * K0_MUL[i];
                const uint32_t bw = x * K1_MUL[i];
                const uint32_t qi = (av & 0x0F0F0F0Fu) + ((av >> 4) & 0x0F0F0F0Fu) + (bw & 0x0F0F0F0Fu);
                raw += dot4_u8_f32(qi, ap[i]);
            }
            const int blk = kt >> 3;
            const float sb = sx_b[blk];
            const float bias = ((kt & 7) == 0) ? (c2 * float(sm_b[blk])) : 0.0f;
            tot = fma(2.0f * raw - bias, sb, tot);
        }
    } else if (kPackedCodeIdx == 10) {
        for (int kt = kp; kt < kt_total; kt += 8) {
            device const uint32_t* w = tiles + (tile_row_base + size_t(kt)) * 32u;
            device const float4* ap = ap_b + (kt << 2);
            const uint32_t wf = w[16 + f];
            float raw = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = 4 * f + i;
                int b = (idx + 1) * 8 - 32;
                if (b < 0) b += 512;
                const int i0 = b >> 5;
                const int i1 = (i0 + 1 == 16) ? 0 : (i0 + 1);
                const uint32_t x = fshl32(w[i0], w[i1], b & 31);
                const uint32_t av = x * K0_MUL[i];
                const uint32_t bw = x * K1_MUL[i];
                const uint32_t fv = (wf >> uint(2 * i)) & 0x03030303u;
                const uint32_t qi = (av & 0x0F0F0F0Fu) + ((av >> 4) & 0x0F0F0F0Fu) + (bw & 0x0F0F0F0Fu) + 4u * fv;
                raw += dot4_u8_f32(qi, ap[i]);
            }
            const int blk = kt >> 3;
            const float sb = sx_b[blk];
            const float bias = ((kt & 7) == 0) ? (c2 * float(sm_b[blk])) : 0.0f;
            tot = fma(2.0f * raw - bias, sb, tot);
        }
    } else {
        for (int kt = kp; kt < kt_total; kt += 8) {
            device const uint32_t* tw = tiles + (tile_row_base + size_t(kt)) * size_t(w_words);
            uint32_t q[4];
            decode_row_u32(kPackedCodeIdx, tw, f, q);
            device const float4* ap = ap_b + (kt << 2);
            const float raw = dot4_u8_f32(q[0], ap[0]) + dot4_u8_f32(q[1], ap[1])
                            + dot4_u8_f32(q[2], ap[2]) + dot4_u8_f32(q[3], ap[3]);
            const int blk = kt >> 3;
            const float sb = sx_b[blk];
            const float bias = ((kt & 7) == 0) ? (c2 * float(sm_b[blk])) : 0.0f;
            tot = fma(2.0f * raw - bias, sb, tot);
        }
    }

    sh_tot[kp][f] = tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (kp == 0) {
        float sum = (sh_tot[0][f] + sh_tot[1][f]) + (sh_tot[2][f] + sh_tot[3][f])
                  + (sh_tot[4][f] + sh_tot[5][f]) + (sh_tot[6][f] + sh_tot[7][f]);
        const int row = nt * 16 + f;
        dst[size_t(slot) * size_t(p.rows_n) + size_t(row)] = sum * (0.5f * m.unit * srow[row]);
    }
}

kernel void ink_moe_gu_spec(
    device const uchar*          exp_base [[buffer(0)]],
    device const InkExpertDesc*  descs    [[buffer(1)]],
    device const uint32_t*       sel_ids  [[buffer(2)]],
    device const float4*         a8_f32   [[buffer(3)]],
    device const float*          sx       [[buffer(4)]],
    device const int32_t*        sum_a    [[buffer(5)]],
    device float*                dst      [[buffer(6)]],
    constant InkMoeMatmulParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t sw[8][12];
    threadgroup float sh_tot[8][16];
    ink_moe_spec_impl<false>(exp_base, descs, sel_ids, a8_f32, sx, sum_a, dst, p, sw, sh_tot, tgid, tid);
}

kernel void ink_moe_down_spec(
    device const uchar*          exp_base [[buffer(0)]],
    device const InkExpertDesc*  descs    [[buffer(1)]],
    device const uint32_t*       sel_ids  [[buffer(2)]],
    device const float4*         a8_f32   [[buffer(3)]],
    device const float*          sx       [[buffer(4)]],
    device const int32_t*        sum_a    [[buffer(5)]],
    device float*                dst      [[buffer(6)]],
    constant InkMoeMatmulParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    threadgroup uint32_t sw[8][12];
    threadgroup float sh_tot[8][16];
    ink_moe_spec_impl<true>(exp_base, descs, sel_ids, a8_f32, sx, sum_a, dst, p, sw, sh_tot, tgid, tid);
}

// Fused K/V conv + Q/rel/K/V clip/norm + FP16 KV cache write in ONE single dispatch!
// grid = (nh + 2 * nkv, 1, 1), tg = (128, 1, 1)
struct InkFusedAttnPrepParams {
    int32_t nh;
    int32_t nkv;
    int32_t hd;
    int32_t nr;
    int32_t cap;
    int32_t slot;
    int32_t has_dyn;
    float   conv_scale;
    float   qk_clip;
    float   rel_clip;
    float   tau;
    float   eps;
};

kernel void ink_kv_conv_attn_prep_f32(
    device float*                    q        [[buffer(0)]],
    device float*                    rel      [[buffer(1)]],
    device const float*              k        [[buffer(2)]],
    device const float*              v        [[buffer(3)]],
    device const float*              q_clip   [[buffer(4)]],
    device const float*              rel_clip [[buffer(5)]],
    device const float*              k_conv   [[buffer(6)]],
    device const float*              v_conv   [[buffer(7)]],
    device const float*              ktap     [[buffer(8)]],
    device const float*              vtap     [[buffer(9)]],
    device float*                    hist_k   [[buffer(10)]],
    device float*                    hist_v   [[buffer(11)]],
    device half*                     k_cache  [[buffer(12)]],
    device half*                     v_cache  [[buffer(13)]],
    constant InkFusedAttnPrepParams& p        [[buffer(14)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    threadgroup float sh[4];
    const int kvd = p.nkv * p.hd;
    if (int(tgid) < p.nh) {
        const int hh = int(tgid);
        const int idx = hh * p.hd + int(tid);
        float qv = q[idx] * q_clip[idx];
        float sg = simd_sum(qv * qv);
        if (lane == 0u) sh[simd_gid] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float nrm = sqrt((sh[0] + sh[1]) + (sh[2] + sh[3])) + 1e-6f;
        q[idx] = qv * (clamp(p.qk_clip / nrm, 0.0f, 1.0f) * p.tau);
        if (simd_gid == 0u) {
            float rv = (int(lane) < p.nr) ? (rel[hh * p.nr + int(lane)] * rel_clip[hh * p.nr + int(lane)]) : 0.0f;
            float rnrm = sqrt(simd_sum(rv * rv)) + 1e-6f;
            if (int(lane) < p.nr) {
                rel[hh * p.nr + int(lane)] = rv * (clamp(p.rel_clip / rnrm, 0.0f, 1.0f) * p.tau);
            }
        }
    } else if (int(tgid) < p.nh + p.nkv) {
        const int g = int(tgid) - p.nh;
        const int i = g * p.hd + int(tid);
        float h0 = hist_k[i], h1 = hist_k[kvd + i], h2 = hist_k[2 * kvd + i];
        float cur = k[i];
        device const float* w = k_conv + size_t(i) * 4u;
        float out = (((h0 * w[0]) + (h1 * w[1])) + (h2 * w[2])) + (cur * w[3]);
        if (p.has_dyn != 0) {
            device const float* t = ktap + size_t(g) * 4u;
            out = (((out + cur * t[0]) + h2 * t[1]) + h1 * t[2]) + h0 * t[3];
        }
        float kv = (cur + out) * p.conv_scale;
        hist_k[i] = h1; hist_k[kvd + i] = h2; hist_k[2 * kvd + i] = cur;
        float sg = simd_sum(kv * kv);
        if (lane == 0u) sh[simd_gid] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float knrm = sqrt((sh[0] + sh[1]) + (sh[2] + sh[3])) + 1e-6f;
        const size_t c_off = (size_t(g) * size_t(p.cap) + size_t(p.slot)) * size_t(p.hd) + size_t(tid);
        k_cache[c_off] = half(kv * clamp(p.qk_clip / knrm, 0.0f, 1.0f));
    } else {
        const int g = int(tgid) - (p.nh + p.nkv);
        const int i = g * p.hd + int(tid);
        float h0 = hist_v[i], h1 = hist_v[kvd + i], h2 = hist_v[2 * kvd + i];
        float cur = v[i];
        device const float* w = v_conv + size_t(i) * 4u;
        float out = (((h0 * w[0]) + (h1 * w[1])) + (h2 * w[2])) + (cur * w[3]);
        if (p.has_dyn != 0) {
            device const float* t = vtap + size_t(g) * 4u;
            out = (((out + cur * t[0]) + h2 * t[1]) + h1 * t[2]) + h0 * t[3];
        }
        float vv = (cur + out) * p.conv_scale;
        hist_v[i] = h1; hist_v[kvd + i] = h2; hist_v[2 * kvd + i] = cur;
        float sg = simd_sum(vv * vv);
        if (lane == 0u) sh[simd_gid] = sg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float v_ss = (sh[0] + sh[1]) + (sh[2] + sh[3]);
        const size_t c_off = (size_t(g) * size_t(p.cap) + size_t(p.slot)) * size_t(p.hd) + size_t(tid);
        v_cache[c_off] = half(vv * rsqrt(v_ss / float(p.hd) + p.eps));
    }
}

// Fused mix + RMSNorm (no redundant copy!).
// grid = (1, 1, 1), tg = (256, 1, 1)
struct InkMixNormParams {
    int32_t dm;
    int32_t n_blocks;
    float   eps;
};

kernel void ink_mix_norm_f32(
    device const float4*      blocks [[buffer(0)]],
    device const float4*      cur    [[buffer(1)]],
    device const float4*      query  [[buffer(2)]],
    device const float4*      wn     [[buffer(3)]],
    device float4*            out    [[buffer(4)]],
    constant InkMixNormParams& p     [[buffer(5)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int k = p.n_blocks + 1;
    const int d4 = p.dm >> 2;
    const float scale = rsqrt(float(p.dm));
    const float inv_dm = 1.0f / float(p.dm);
    threadgroup float sh_ss[8], sh_d0[8], sh_w[8], sh_inv[8];
    for (int i = 0; i < k; ++i) {
        device const float4* row = (i < p.n_blocks) ? (blocks + size_t(i) * size_t(d4)) : cur;
        float ss = 0.0f, d0 = 0.0f;
        for (int idx = int(tid); idx < d4; idx += 256) {
            float4 v = row[idx];
            ss += dot(v, v);
            d0 += dot(v, query[idx]);
        }
        float s0 = simd_sum(ss);
        float a0 = simd_sum(d0);
        if (lane == 0u) { sh_ss[simd_gid] = s0; sh_d0[simd_gid] = a0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot_ss = ((sh_ss[0]+sh_ss[1])+(sh_ss[2]+sh_ss[3]))+((sh_ss[4]+sh_ss[5])+(sh_ss[6]+sh_ss[7]));
            float inv_i = rsqrt(tot_ss * inv_dm + 1e-6f);
            sh_inv[i] = inv_i;
            sh_w[i] = ((((sh_d0[0]+sh_d0[1])+(sh_d0[2]+sh_d0[3]))+((sh_d0[4]+sh_d0[5])+(sh_d0[6]+sh_d0[7]))) * inv_i) * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float mx = sh_w[0];
        for (int i = 1; i < k; ++i) mx = fmax(mx, sh_w[i]);
        float sum = 0.0f;
        for (int i = 0; i < k; ++i) { float e = exp(sh_w[i] - mx); sh_w[i] = e; sum += e; }
        float inv_s = 1.0f / sum;
        for (int i = 0; i < k; ++i) sh_w[i] = (sh_w[i] * inv_s) * sh_inv[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Compute mixed + sum-of-squares for RMSNorm
    float my_ss = 0.0f;
    for (int idx = int(tid); idx < d4; idx += 256) {
        float4 r = float4(0.0f);
        for (int i = 0; i < k; ++i) {
            device const float4* row = (i < p.n_blocks) ? (blocks + size_t(i) * size_t(d4)) : cur;
            r = fma(row[idx], sh_w[i], r);
        }
        out[idx] = r;
        my_ss += dot(r, r);
    }
    float sg = simd_sum(my_ss);
    if (lane == 0u) sh_ss[simd_gid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_n = rsqrt((((sh_ss[0]+sh_ss[1])+(sh_ss[2]+sh_ss[3]))+((sh_ss[4]+sh_ss[5])+(sh_ss[6]+sh_ss[7]))) * inv_dm + p.eps);
    for (int idx = int(tid); idx < d4; idx += 256) {
        out[idx] = (out[idx] * inv_n) * wn[idx];
    }
}

// Fused control_apply + RMSNorm directly into dst (eliminates 4x separate rmsnorm + 4x copy per looped pass!).
// Actually computes into tmp (or x_in) then 1 pass norm into dst? Even simpler:
// ink_ctrl_apply_3_f16 runs all 3 controls j=0,1,2 in PARALLEL (grid = ((dm+7)/8, 3, 1))!
// Cuts 3 dispatches + 3 barriers -> 1 dispatch + 1 barrier!
struct InkCtrlApplyAllParams {
    int32_t dm;
    int32_t rank;
};

kernel void ink_ctrl_apply_3_f16(
    device float*                  ins0   [[buffer(0)]],
    device float*                  ins1   [[buffer(1)]],
    device float*                  ins2   [[buffer(2)]],
    device const float*            msg    [[buffer(3)]],
    device const float*            low3   [[buffer(4)]],
    device const half4*            g0     [[buffer(5)]],
    device const half4*            f0     [[buffer(6)]],
    device const half4*            g1     [[buffer(7)]],
    device const half4*            f1     [[buffer(8)]],
    device const half4*            g2     [[buffer(9)]],
    device const half4*            f2     [[buffer(10)]],
    constant InkCtrlApplyAllParams& p     [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    const int j = int(tgid.y);
    const int sub_row = int(tid >> 4);
    const int lane16  = int(tid & 15u);
    const int row = int(tgid.x) * 8 + sub_row;
    if (row >= p.dm) return;
    const int r4 = p.rank >> 2;
    device float* x = (j == 0) ? ins0 : ((j == 1) ? ins1 : ins2);
    device const half4* gw = (j == 0) ? g0 : ((j == 1) ? g1 : g2);
    device const half4* fw = (j == 0) ? f0 : ((j == 1) ? f1 : f2);
    device const float4* low4 = reinterpret_cast<device const float4*>(low3 + size_t(j) * size_t(p.rank));
    float gv = 0.0f, fv = 0.0f;
    for (int k = lane16; k < r4; k += 16) {
        float4 lv = low4[k];
        gv += dot(float4(gw[size_t(row) * size_t(r4) + size_t(k)]), lv);
        fv += dot(float4(fw[size_t(row) * size_t(r4) + size_t(k)]), lv);
    }
    gv += simd_shuffle_xor(gv, 8); gv += simd_shuffle_xor(gv, 4); gv += simd_shuffle_xor(gv, 2); gv += simd_shuffle_xor(gv, 1);
    fv += simd_shuffle_xor(fv, 8); fv += simd_shuffle_xor(fv, 4); fv += simd_shuffle_xor(fv, 2); fv += simd_shuffle_xor(fv, 1);
    if (lane16 == 0) {
        float xv = x[row];
        x[row] = (xv - tanh(fv) * xv) + tanh(gv) * msg[size_t(j) * size_t(p.dm) + size_t(row)];
    }
}

// Parallel 3-way control down GEMV (j=0,1,2 in ONE dispatch: grid = (rank, 3, 1), tg = (128, 1, 1))!
kernel void ink_ctrl_down_3_f16(
    device const half4*        d0   [[buffer(0)]],
    device const half4*        d1   [[buffer(1)]],
    device const half4*        d2   [[buffer(2)]],
    device const float4*       g3   [[buffer(3)]],
    device float*              low3 [[buffer(4)]],
    constant InkF32GemvParams& p    [[buffer(5)]],
    uint2 tgid    [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int j = int(tgid.y);
    const int row = int(tgid.x);
    const int c4 = p.cols >> 2;
    device const half4* w = (j == 0) ? d0 : ((j == 1) ? d1 : d2);
    device const half4* wr = w + size_t(row) * size_t(c4);
    device const float4* x = g3 + size_t(j) * size_t(c4);
    float acc = 0.0f;
    for (int k = int(tid); k < c4; k += 128) {
        acc += dot(float4(wr[k]), x[k]);
    }
    threadgroup float sh[4];
    float sg = simd_sum(acc);
    if (lane == 0u) sh[simd_gid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) low3[size_t(j) * size_t(p.rows) + size_t(row)] = (sh[0] + sh[1]) + (sh[2] + sh[3]);
}

// Parallel 3-way RMS pair (ins[0..3] + msg[0..3] -> ctrl_g[0..3]) in ONE dispatch! grid=(3, 1, 1), tg=(256, 1, 1)
kernel void ink_ctrl_rms_pair_3_f32(
    device const float*      ins0 [[buffer(0)]],
    device const float*      ins1 [[buffer(1)]],
    device const float*      ins2 [[buffer(2)]],
    device const float*      msg  [[buffer(3)]],
    device float*            g3   [[buffer(4)]],
    constant InkCopyParams&  p    [[buffer(5)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int j = int(tgid);
    const int dm = p.n;
    device const float* x = (j == 0) ? ins0 : ((j == 1) ? ins1 : ins2);
    device const float* m = msg + size_t(j) * size_t(dm);
    device float* g = g3 + size_t(j) * size_t(2 * dm);
    float sx = 0.0f, sm = 0.0f;
    for (int i = int(tid); i < dm; i += 256) {
        float vx = x[i], vm = m[i];
        sx = fma(vx, vx, sx);
        sm = fma(vm, vm, sm);
    }
    threadgroup float shx[8], shm[8];
    float sgx = simd_sum(sx), sgm = simd_sum(sm);
    if (lane == 0u) { shx[simd_gid] = sgx; shm[simd_gid] = sgm; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_x = rsqrt((((shx[0]+shx[1])+(shx[2]+shx[3]))+((shx[4]+shx[5])+(shx[6]+shx[7]))) / float(dm) + 1e-6f);
    float inv_m = rsqrt((((shm[0]+shm[1])+(shm[2]+shm[3]))+((shm[4]+shm[5])+(shm[6]+shm[7]))) / float(dm) + 1e-6f);
    for (int i = int(tid); i < dm; i += 256) {
        g[i] = x[i] * inv_x;
        g[dm + i] = m[i] * inv_m;
    }
}

// Parallel 3-way in-place RMSNorm: grid=(3, 1, 1), tg=(256, 1, 1) (replaces 3 rmsnorms + 3 copies + 6 barriers!)
kernel void ink_rmsnorm_inplace_3_f32(
    device float*           ins0 [[buffer(0)]],
    device float*           ins1 [[buffer(1)]],
    device float*           ins2 [[buffer(2)]],
    device const float*     w0   [[buffer(3)]],
    device const float*     w1   [[buffer(4)]],
    device const float*     w2   [[buffer(5)]],
    constant RmsNormParams& p    [[buffer(6)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int j = int(tgid);
    device float* x = (j == 0) ? ins0 : ((j == 1) ? ins1 : ins2);
    device const float* w = (j == 0) ? w0 : ((j == 1) ? w1 : w2);
    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 256) {
        float v = x[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sh[8];
    float sg = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((((sh[0]+sh[1])+(sh[2]+sh[3]))+((sh[4]+sh[5])+(sh[6]+sh[7]))) / float(p.n) + p.eps);
    for (int i = int(tid); i < p.n; i += 256) {
        x[i] = x[i] * inv * w[i];
    }
}

// Single-TG in-place RMSNorm: grid=(1, 1, 1), tg=(256, 1, 1) (saves 1 copy + 1 barrier every time!)
kernel void ink_rmsnorm_inplace_f32(
    device float*           x [[buffer(0)]],
    device const float*     w [[buffer(1)]],
    constant RmsNormParams& p [[buffer(2)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 256) {
        float v = x[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sh[8];
    float sg = simd_sum(ss);
    if (lane == 0u) sh[simd_gid] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((((sh[0]+sh[1])+(sh[2]+sh[3]))+((sh[4]+sh[5])+(sh[6]+sh[7]))) / float(p.n) + p.eps);
    for (int i = int(tid); i < p.n; i += 256) {
        x[i] = x[i] * inv * w[i];
    }
}

// Fast parallel top-8 router using SIMD max reduction (no serial 1024-iteration thread-0 loop!).
kernel void ink_router_topk_fast_f32(
    device const float*           logits    [[buffer(0)]],
    device const float*           pick_bias [[buffer(1)]],
    device uint32_t*              sel_ids   [[buffer(2)]],
    device float*                 sel_w     [[buffer(3)]],
    constant InkRouterTopkParams& p         [[buffer(4)]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    float my_p = 0.0f;
    float my_s = -INFINITY;
    const int e = int(tid);
    if (e < p.n_expert) {
        my_p = 1.0f / (1.0f + exp(-logits[e]));
        my_s = my_p + pick_bias[e];
    }
    threadgroup float sh_v[4];
    threadgroup int   sh_i[4];
    float sum_p = 0.0f;
    for (int k = 0; k < p.n_used; ++k) {
        float best_v = my_s;
        int best_i = e;
        #pragma unroll
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            int oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0u) { sh_v[simd_gid] = best_v; sh_i[simd_gid] = best_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sh_v[0]; int gi = sh_i[0];
            for (int w = 1; w < 4; ++w) {
                if (sh_v[w] > gv || (sh_v[w] == gv && sh_i[w] < gi)) { gv = sh_v[w]; gi = sh_i[w]; }
            }
            sh_i[0] = gi;
            sel_ids[k] = uint32_t(gi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int winner = sh_i[0];
        if (e == winner) {
            sel_w[k] = my_p;
            my_s = -INFINITY;
        }
    }
    if (tid == 0u) {
        for (int k = 0; k < p.n_used; ++k) sum_p += sel_w[k];
        float inv = p.w_scale / (sum_p + 1e-20f);
        for (int k = 0; k < p.n_used; ++k) sel_w[k] *= inv;
    }
}

// Fast 1-warp-per-expert fused router scores + top-8? Keep ink_f16_gemv_1tg (128 TGs) -> topk_fast!
// Also add batched single-TG copy of prelude/bank (replaces 2 separate copies with 1 dispatch!).

// ============================================================================
// Inkling Wave 4: Grouped-KV Split-K Flash-Decoding (reads each KV head ONCE for all 3 Q heads!)
// ============================================================================

struct InkAttnSplitParams {
    int32_t nh;
    int32_t nkv;
    int32_t hd;
    int32_t nr;
    int32_t ext;
    int32_t cap;
    int32_t pos;
    int32_t start;
    int32_t n_splits;
    float   scale;
};

// grid = (nkv, n_splits, 1), tg = (128, 1, 1)
// Supports gqa = nh / nkv <= 4 (Inkling uses 24 / 8 = 3).
kernel void ink_attn_split_f32(
    device const float*           q       [[buffer(0)]],
    device const float*           rel     [[buffer(1)]],
    device const float*           rel_b   [[buffer(2)]],
    device const half*            k_cache [[buffer(3)]],
    device const half*            v_cache [[buffer(4)]],
    device float*                 part_m  [[buffer(5)]],
    device float*                 part_l  [[buffer(6)]],
    device float*                 part_o  [[buffer(7)]],
    constant InkAttnSplitParams&  p       [[buffer(8)]],
    uint2 tgid    [[threadgroup_position_in_grid]],
    uint tid      [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane     [[thread_index_in_simdgroup]]
) {
    const int kvh = int(tgid.x);
    const int sp = int(tgid.y);
    const int gqa = p.nh / p.nkv;
    const int h0 = kvh * gqa;
    const int total = p.pos - p.start + 1;
    const int per = (total + p.n_splits - 1) / p.n_splits;
    const int k_lo = p.start + sp * per;
    const int k_hi = min(p.pos + 1, k_lo + per);

    if (k_lo >= k_hi) {
        if (simd_gid == 0u && lane == 0u) {
            for (int g = 0; g < gqa; ++g) {
                const int idx = (h0 + g) * p.n_splits + sp;
                part_m[idx] = -INFINITY;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    float4 qv[4];
    threadgroup float sh_rel[4][16];
    for (int g = 0; g < gqa; ++g) {
        const int hh = h0 + g;
        device const float4* q4p = reinterpret_cast<device const float4*>(q + size_t(hh) * size_t(p.hd));
        qv[g] = q4p[lane] * p.scale;
        if (tid < uint(p.nr)) sh_rel[g][tid] = rel[size_t(hh) * size_t(p.nr) + size_t(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const size_t kv_base = size_t(kvh) * size_t(p.cap) * size_t(p.hd);
    float m_s[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
    float l_s[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float4 acc[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };

    for (int kp = k_lo + int(simd_gid); kp < k_hi; kp += 4) {
        const int slot = (kp >= p.cap) ? (kp % p.cap) : kp;
        const size_t row_off = kv_base + size_t(slot) * size_t(p.hd);
        device const half4* k4p = reinterpret_cast<device const half4*>(k_cache + row_off);
        device const half4* v4p = reinterpret_cast<device const half4*>(v_cache + row_off);
        const float4 kv = float4(k4p[lane]);
        const float4 vv = float4(v4p[lane]);
        const int d = p.pos - kp;
        const bool has_rb = (d < p.ext);
        const float rbw = (has_rb && lane < uint(p.nr)) ? rel_b[size_t(d) * size_t(p.nr) + size_t(lane)] : 0.0f;

        for (int g = 0; g < gqa; ++g) {
            float s = simd_sum(dot(qv[g], kv));
            if (has_rb) {
                float rb = (lane < uint(p.nr)) ? (sh_rel[g][lane] * rbw) : 0.0f;
                rb += simd_shuffle_xor(rb, 8);
                rb += simd_shuffle_xor(rb, 4);
                rb += simd_shuffle_xor(rb, 2);
                rb += simd_shuffle_xor(rb, 1);
                s += simd_broadcast(rb, ushort(0));
            }
            if (s > m_s[g]) {
                float alpha = (m_s[g] == -INFINITY) ? 0.0f : exp(m_s[g] - s);
                m_s[g] = s;
                l_s[g] = fma(l_s[g], alpha, 1.0f);
                acc[g] = fma(acc[g], alpha, vv);
            } else {
                float w = exp(s - m_s[g]);
                l_s[g] += w;
                acc[g] = fma(vv, w, acc[g]);
            }
        }
    }

    threadgroup float sh_m[4][4];
    threadgroup float sh_l[4][4];
    threadgroup float4 sh_acc[4][32];
    for (int g = 0; g < gqa; ++g) {
        if (lane == 0u) { sh_m[g][simd_gid] = m_s[g]; sh_l[g][simd_gid] = l_s[g]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Merge per query head cleanly reusing sh_acc
    for (int g = 0; g < gqa; ++g) {
        sh_acc[simd_gid][lane] = acc[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_gid == 0u) {
            float top = -INFINITY;
            for (int s = 0; s < 4; ++s) top = fmax(top, sh_m[g][s]);
            float tot_l = 0.0f;
            float4 tot_acc = float4(0.0f);
            for (int s = 0; s < 4; ++s) {
                if (sh_m[g][s] != -INFINITY) {
                    float e = exp(sh_m[g][s] - top);
                    tot_l = fma(e, sh_l[g][s], tot_l);
                    tot_acc = fma(sh_acc[s][lane], e, tot_acc);
                }
            }
            const int hh = h0 + g;
            const int midx = hh * p.n_splits + sp;
            if (lane == 0u) {
                part_m[midx] = top;
                part_l[midx] = tot_l;
            }
            device float4* op = reinterpret_cast<device float4*>(part_o + size_t(midx) * size_t(p.hd));
            op[lane] = tot_acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Merge splits + apply sink + output sigmoid(gate).
// grid = (nh, 1, 1), tg = (32, 1, 1) (lane l owns float4 d = l*4..l*4+3!)
kernel void ink_attn_merge_f32(
    device const float*          part_m [[buffer(0)]],
    device const float*          part_l [[buffer(1)]],
    device const float*          part_o [[buffer(2)]],
    device const float*          sink   [[buffer(3)]],
    device const float*          gate   [[buffer(4)]],
    device float*                att    [[buffer(5)]],
    constant InkAttnSplitParams& p      [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const int hh = int(tgid);
    const int base = hh * p.n_splits;
    const float sk = sink[hh];
    float top = sk;
    for (int s = 0; s < p.n_splits; ++s) top = fmax(top, part_m[base + s]);
    float tot_l = (top == -INFINITY) ? 0.0f : exp(sk - top);
    float4 tot_acc = float4(0.0f);
    for (int s = 0; s < p.n_splits; ++s) {
        float ms = part_m[base + s];
        if (ms != -INFINITY) {
            float e = exp(ms - top);
            tot_l = fma(e, part_l[base + s], tot_l);
            device const float4* op = reinterpret_cast<device const float4*>(part_o + size_t(base + s) * size_t(p.hd));
            tot_acc = fma(op[lane], e, tot_acc);
        }
    }
    float4 out4 = (tot_l > 0.0f) ? (tot_acc * (1.0f / tot_l)) : float4(0.0f);
    device const float4* g4p = reinterpret_cast<device const float4*>(gate + size_t(hh) * size_t(p.hd));
    float4 sig = 1.0f / (1.0f + exp(-g4p[lane]));
    device float4* ap = reinterpret_cast<device float4*>(att + size_t(hh) * size_t(p.hd));
    ap[lane] = out4 * sig;
}
