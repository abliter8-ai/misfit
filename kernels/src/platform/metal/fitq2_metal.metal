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

inline void hadamard_tg_128(threadgroup float* sh, uint tid, int rot) {
    if (rot <= 1) return;
    const uint mask = uint(rot - 1);
    const uint base = tid & ~mask;
    const uint local = tid & mask;
    for (int h = 1; h < rot; h <<= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint partner = base + (local ^ uint(h));
        const float a = sh[tid];
        const float b = sh[partner];
        const float v = ((local & uint(h)) == 0u) ? (a + b) : (b - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh[tid] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sh[tid] *= rsqrt(float(rot));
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
    uint tid [[thread_index_in_threadgroup]]
) {
    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 256) {
        float v = x[i];
        ss = fma(v, v, ss);
    }
    threadgroup float sh[256];
    sh[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float scale = rsqrt(sh[0] / float(p.n) + p.eps);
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
    constant A8PrepParams&  p       [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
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
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float val = sh[tid];

    threadgroup float sh_max[128];
    sh_max[tid] = fabs(val);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) sh_max[tid] = fmax(sh_max[tid], sh_max[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mx = sh_max[0];
    const float sx = mx / 127.0f;
    const float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32_t q = int32_t(rint(val * inv));
    q = clamp(q, -127, 127);
    q8_lin[idx] = int8_t(q);

    threadgroup int32_t sh_sum[128];
    sh_sum[tid] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) sh_sum[tid] += sh_sum[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        sx_out[blk] = sx;
        sum_out[blk] = sh_sum[0];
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
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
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
    threadgroup float sh_b[256];
    threadgroup float sh_a[256];
    sh_b[tid] = sb;
    sh_a[tid] = sa;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            sh_b[tid] += sh_b[tid + s];
            sh_a[tid] += sh_a[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float b = sh_b[0];
        float al = sh_a[0] + dt_bias[hh];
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
kernel void qwen_deltanet_gdn_norm_f32(
    device const float*      cv        [[buffer(0)]],
    device const float*      z         [[buffer(1)]],
    device const float*      beta      [[buffer(2)]],
    device const float*      alpha     [[buffer(3)]],
    device const float*      norm_w    [[buffer(4)]],
    device half*             ssm_state [[buffer(5)]],
    device float*            att_out   [[buffer(6)]],
    constant DeltaNetParams& p         [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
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
    device half* row = ssm_state + size_t(vh * ds + j) * size_t(ds);

    float pred = 0.0f;
    for (int i = 0; i < ds; ++i) {
        float ri = float(row[i]) * al;
        pred = fma(ri, sh_k[i], pred);
    }
    const float d = (vj - pred) * bt;
    float oj = 0.0f;
    for (int i = 0; i < ds; ++i) {
        float ri = fma(d, sh_k[i], float(row[i]) * al);
        row[i] = half(ri);
        oj = fma(ri, sh_q[i], oj);
    }
    oj *= rsqrt(float(ds));

    threadgroup float sh_o[128];
    sh_o[j] = oj * oj;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (tid < s) sh_o[tid] += sh_o[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sc = rsqrt(sh_o[0] / float(ds) + p.eps);
    const float zi = z[vh * ds + j];
    att_out[vh * ds + j] = (oj * sc * norm_w[j]) * (zi / (1.0f + exp(-zi)));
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
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float sh[256];
    float ss = 0.0f;
    for (int i = int(tid); i < p.n; i += 256) {
        const float v = delta[i];
        ss = fma(v, v, ss);
    }
    sh[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sc = rsqrt(sh[0] / float(p.n) + p.eps);
    for (int i = int(tid); i < p.n; i += 256) {
        x[i] += delta[i] * sc * w[i];
    }
}

struct ShortConvParams {
    int32_t dm;
    int32_t dc;
};

// LFM3 gated causal short convolution (M=1): grid = ((dm + 255) / 256, 1, 1), tg = (256, 1, 1)
kernel void lfm3_shortconv_f32(
    device const float*       bcx        [[buffer(0)]],
    device const float*       conv_taps  [[buffer(1)]],
    device float*             conv_state [[buffer(2)]],
    device float*             att_out    [[buffer(3)]],
    constant ShortConvParams& p          [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const int ch = int(gid);
    if (ch >= p.dm) return;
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
    att_out[ch] = bcx[dm + ch] * acc;
}

struct HeadGateParams {
    int32_t dm;
    int32_t nh;
    int32_t hd;
};

// LFM3 per-head sigmoid attention output gate: grid = (nh, 1, 1), tg = (256, 1, 1)
kernel void lfm3_attn_head_gate_f32(
    device const float*      xn     [[buffer(0)]],
    device const float*      gate_w [[buffer(1)]],
    device float*            att    [[buffer(2)]],
    constant HeadGateParams& p      [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]]
) {
    const int h = int(tgid);
    threadgroup float sh[256];
    device const float* gw = gate_w + size_t(h) * size_t(p.dm);
    float acc = 0.0f;
    for (int i = int(tid); i < p.dm; i += 256) {
        acc = fma(gw[i], xn[i], acc);
    }
    sh[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float g = 1.0f / (1.0f + exp(-sh[0]));
    if (int(tid) < p.hd) {
        att[h * p.hd + int(tid)] *= g;
    }
}
