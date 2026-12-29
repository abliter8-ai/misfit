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
        int b = ((t + 1) * KS_C - 32) % TOTAL_BITS;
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
        int b = ((t + 1) * KS - 32) % TOTAL_BITS;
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
    int b = ((f + 1) * KS - 32) % TOTAL_BITS;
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
