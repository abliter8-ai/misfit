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

    threadgroup half  sh_a[32][16];
    threadgroup half  sh_w[16][32];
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
                simdgroup_load(ma0, &sh_a[sg_m * 16 + 0][kk], 16);
                simdgroup_load(ma1, &sh_a[sg_m * 16 + 8][kk], 16);
                simdgroup_load(mb0, &sh_w[kk][sg_n * 16 + 0], 32);
                simdgroup_load(mb1, &sh_w[kk][sg_n * 16 + 8], 32);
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
