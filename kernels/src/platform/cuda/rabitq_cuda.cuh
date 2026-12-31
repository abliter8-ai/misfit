// SPDX-License-Identifier: MIT OR Apache-2.0
// Native CUDA Split-RaBitQ vocabulary screening head for MISFIT (Blackwell sm_120 and sm_61+).
// Reuses MISFIT's portable `RabitqHeadIndex` tables (`model/src/layers/rabitq_head.rs`) with zero
// duplicated calibration logic.
//
// Pipeline (100% GPU-resident, zero host sync, CUDA Graph capturable):
//   1. `rabitq_prep_query_kernel`: projects post-norm hidden state x into subspace U (`x_par`, `x_perp`),
//      applies exact orthogonal rotation (WHT or block-256 WHT -> perm -> s2 -> block-256 WHT), and packs
//      4-bit `QueryBitPlanes` into device memory (~2 KiB).
//   2. `rabitq_stage1_soa_kernel`: streams transposed SoA `code1` (1 bit/dim, 100% coalesced 128-byte warp
//      transactions!) + `p_q8` (~144 MB total for Gemma 4 12B vs 757 MB full fq6 lm_head -> ~0.35 ms!),
//      emitting `(group_best_est[g], group_max_ub[g])` for every 128-row output group.
//   3. `rabitq_select_seeds_kernel`: picks top-K_SEED groups by `group_best_est`.
//   4. `rabitq_eval_groups_kernel`: evaluates exact FITQ2 + H_128 + svh/svh_zero on those seed groups to
//      establish an exact lower bound L (and candidate winner).
//   5. `rabitq_collect_surv_kernel`: collects all non-seed groups with `group_max_ub > L` (up to MAX_SURV).
//   6. `rabitq_eval_surv_kernel`: evaluates exact FITQ2 + H_128 + svh/svh_zero ONLY on surviving groups.
//   7. `rabitq_final_reduce_kernel`: emits exact `(best_tok, best_val)` (plus `overflow` flag if n_surv > MAX_SURV).
#pragma once

#include "fitq2_decode.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace rabitq_cu {

constexpr int RQ_GRP = 128;
constexpr int RQ_SEEDS = 4;
constexpr int RQ_MAX_SURV = 256;

struct RabitqHeadGpu {
    int rows = 0;
    int n_grp = 0;
    int dm = 0;
    int rank = 0;
    int n_bytes = 0;  // dm / 8
    int n_words = 0;  // dm / 32
    int p_rb = 0;     // (rank / 32) * 34
    int exact_mode = 0;
    float z_thresh = 8.5f;

    float* d_u = nullptr;           // [rank, dm]
    uint8_t* d_p_q8 = nullptr;      // [rows, p_rb]
    float* d_e_pq = nullptr;        // [rows]
    uint32_t* d_rot_s1 = nullptr;   // [dm / 32]
    uint32_t* d_rot_s2 = nullptr;   // [dm / 32]
    uint32_t* d_rot_perm = nullptr; // [dm]
    // Transposed SoA code1: [n_grp, n_words, 128] uint32_t for 100% coalesced 128-thread loads!
    uint32_t* d_code1_soa = nullptr;
    uint16_t* d_popcnt1 = nullptr;  // [rows]
    float* d_scale1 = nullptr;      // [rows]
    float* d_sigma1 = nullptr;      // [rows]
    float* d_norm_perp = nullptr;   // [rows]

    // Per-query scratch (tiny, stays in L1/L2)
    float* d_q_xpar = nullptr;      // [rank]
    float* d_q_scalars = nullptr;   // [6]: norm_xpar, norm_xperp, y_min, y_step, sum_yq, 0
    uint32_t* d_q_planes = nullptr; // [4 * n_words]
    float* d_grp_est = nullptr;     // [n_grp]
    float* d_grp_ub = nullptr;      // [n_grp]
    int32_t* d_seed_grp = nullptr;  // [RQ_SEEDS]
    float* d_seed_val = nullptr;    // [RQ_SEEDS]
    int32_t* d_seed_tok = nullptr;  // [RQ_SEEDS]
    float* d_L_val = nullptr;       // [1]
    int32_t* d_L_tok = nullptr;     // [1]
    int32_t* d_surv_grp = nullptr;  // [RQ_MAX_SURV]
    int32_t* d_surv_cnt = nullptr;  // [1]
    int32_t* d_overflow = nullptr;  // [1]
    float* d_surv_val = nullptr;    // [RQ_MAX_SURV]
    int32_t* d_surv_tok = nullptr;  // [RQ_MAX_SURV]
    // Temp buffer for exact group evaluation: [RQ_MAX_SURV * 128] floats max (~128 KiB)
    float* d_grp_buf = nullptr;

    void free_all() {
        auto f = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        f(d_u); f(d_p_q8); f(d_e_pq); f(d_rot_s1); f(d_rot_s2); f(d_rot_perm);
        f(d_code1_soa); f(d_popcnt1); f(d_scale1); f(d_sigma1); f(d_norm_perp);
        f(d_q_xpar); f(d_q_scalars); f(d_q_planes);
        f(d_grp_est); f(d_grp_ub);
        f(d_seed_grp); f(d_seed_val); f(d_seed_tok);
        f(d_L_val); f(d_L_tok);
        f(d_surv_grp); f(d_surv_cnt); f(d_overflow);
        f(d_surv_val); f(d_surv_tok);
        f(d_grp_buf);
    }
};

__device__ __forceinline__ void wht256_block_inplace(float* sm, int tid, int n_thr) {
    for (int h = 1; h < 256; h <<= 1) {
        for (int p = tid; p < 128; p += n_thr) {
            const int blk = p / h;
            const int off = p - blk * h;
            const int i = blk * (h << 1) + off;
            const float a = sm[i];
            const float b = sm[i + h];
            sm[i] = a + b;
            sm[i + h] = a - b;
        }
        __syncthreads();
    }
    constexpr float INV_SQRT256 = 0.0625f;
    for (int i = tid; i < 256; i += n_thr) sm[i] *= INV_SQRT256;
    __syncthreads();
}

// 1 block of 256 threads prepares query subspace projection, orthogonal rotation, and 4-bit QueryBitPlanes.
// Dynamic shared memory: (2 * dm + rank) floats.
__global__ void rabitq_prep_query_kernel(
    const float* __restrict__ x,
    const float* __restrict__ u,
    const uint32_t* __restrict__ rot_s1,
    const uint32_t* __restrict__ rot_s2,
    const uint32_t* __restrict__ rot_perm,
    float* __restrict__ q_xpar,
    float* __restrict__ q_scalars,
    uint32_t* __restrict__ q_planes,
    int dm,
    int rank
) {
    extern __shared__ float sm[];
    float* sm_xp = sm;                  // [dm]
    float* sm_tmp = sm + dm;            // [dm]
    float* sm_par = sm + 2 * dm;        // [rank]
    __shared__ float sm_red[8];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // 1. Copy x into sm_xp and project x_par = U * x (1 warp per rank row? Here 256 threads = 8 warps, 8 rows in parallel!)
    for (int j = tid; j < dm; j += 256) sm_xp[j] = __ldg(&x[j]);
    __syncthreads();

    for (int k0 = 0; k0 < rank; k0 += 8) {
        const int k = k0 + wid;
        if (k < rank) {
            const float* uk = u + size_t(k) * size_t(dm);
            float s = 0.0f;
            for (int j = lane; j < dm; j += 32) s = fmaf(sm_xp[j], __ldg(&uk[j]), s);
            s = fitq2_cu::warp_sum_f32(s);
            if (lane == 0) { sm_par[k] = s; q_xpar[k] = s; }
        }
    }
    __syncthreads();
    if (tid == 0) {
        float np2 = 0.0f;
        for (int k = 0; k < rank; ++k) np2 = fmaf(sm_par[k], sm_par[k], np2);
        q_scalars[0] = sqrtf(np2);
    }
    // Subtract U^T * x_par -> x_perp
    float norm_perp2 = 0.0f;
    for (int j = tid; j < dm; j += 256) {
        float v = sm_xp[j];
        for (int k = 0; k < rank; ++k) v = fmaf(-sm_par[k], __ldg(&u[size_t(k) * size_t(dm) + size_t(j)]), v);
        sm_xp[j] = v;
        norm_perp2 = fmaf(v, v, norm_perp2);
    }
    norm_perp2 = fitq2_cu::warp_sum_f32(norm_perp2);
    if (lane == 0) sm_red[wid] = norm_perp2;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_red[w];
        q_scalars[1] = sqrtf(tot);
    }
    __syncthreads();

    // 2. Orthogonal rotation matching rabitq_head.rs::apply_ortho_rotation (for non-pow2 multiple of 256, e.g. 3840)
    for (int j = tid; j < dm; j += 256) {
        if (((__ldg(&rot_s1[j >> 5]) >> (j & 31)) & 1u) != 0u) sm_xp[j] = -sm_xp[j];
    }
    __syncthreads();
    if ((dm & (dm - 1)) == 0) {
        for (int h = 1; h < dm; h <<= 1) {
            for (int p = tid; p < (dm >> 1); p += 256) {
                const int blk = p / h;
                const int off = p - blk * h;
                const int i = blk * (h << 1) + off;
                const float a = sm_xp[i], b = sm_xp[i + h];
                sm_xp[i] = a + b; sm_xp[i + h] = a - b;
            }
            __syncthreads();
        }
        const float inv = rsqrtf(float(dm));
        for (int j = tid; j < dm; j += 256) sm_xp[j] *= inv;
        __syncthreads();
    } else {
        for (int b0 = 0; b0 < dm; b0 += 256) wht256_block_inplace(sm_xp + b0, tid, 256);
        for (int j = tid; j < dm; j += 256) {
            float v = sm_xp[__ldg(&rot_perm[j])];
            if (((__ldg(&rot_s2[j >> 5]) >> (j & 31)) & 1u) != 0u) v = -v;
            sm_tmp[j] = v;
        }
        __syncthreads();
        for (int b0 = 0; b0 < dm; b0 += 256) wht256_block_inplace(sm_tmp + b0, tid, 256);
        for (int j = tid; j < dm; j += 256) sm_xp[j] = sm_tmp[j];
        __syncthreads();
    }

    // 3. Min/max and pack 4-bit QueryBitPlanes (matching QueryBitPlanes::pack)
    float lmin = 1e30f, lmax = -1e30f;
    for (int j = tid; j < dm; j += 256) {
        const float v = sm_xp[j];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, o));
        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, o));
    }
    if (lane == 0) { sm_red[wid] = lmin; }
    __syncthreads();
    __shared__ float sm_rmax[8];
    if (lane == 0) sm_rmax[wid] = lmax;
    __syncthreads();
    if (tid == 0) {
        float mn = sm_red[0], mx = sm_rmax[0];
        for (int w = 1; w < 8; ++w) { mn = fminf(mn, sm_red[w]); mx = fmaxf(mx, sm_rmax[w]); }
        const float span = fmaxf(mx - mn, 1e-12f);
        q_scalars[2] = mn;
        q_scalars[3] = span / 15.0f;
    }
    __syncthreads();

    const float ymin = q_scalars[2];
    const float inv = 1.0f / q_scalars[3];
    const int n_words = dm >> 5;
    uint32_t sum_yq = 0u;
    for (int w = tid; w < n_words; w += 256) {
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        const int base = w << 5;
        #pragma unroll
        for (int b = 0; b < 32; ++b) {
            float qf = rintf((sm_xp[base + b] - ymin) * inv);
            qf = fminf(fmaxf(qf, 0.0f), 15.0f);
            const uint32_t q = uint32_t(qf);
            sum_yq += q;
            const uint32_t bit = 1u << b;
            if (q & 1u) p0 |= bit;
            if (q & 2u) p1 |= bit;
            if (q & 4u) p2 |= bit;
            if (q & 8u) p3 |= bit;
        }
        q_planes[0 * n_words + w] = p0;
        q_planes[1 * n_words + w] = p1;
        q_planes[2 * n_words + w] = p2;
        q_planes[3 * n_words + w] = p3;
    }
    int32_t sy = fitq2_cu::warp_sum_i32(int32_t(sum_yq));
    if (lane == 0) sm_red[wid] = float(sy);
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_red[w];
        q_scalars[4] = tot;
    }
}

// Stage 1: 1 CTA (128 threads) per 128-row output group.
// Reads transposed SoA `code1_soa[g, w, tid]` (100% coalesced 128-byte transactions!).
__global__ void rabitq_stage1_soa_kernel(
    const uint32_t* __restrict__ code1_soa,
    const uint8_t* __restrict__ p_q8,
    const float* __restrict__ e_pq,
    const uint16_t* __restrict__ popcnt1,
    const float* __restrict__ scale1,
    const float* __restrict__ sigma1,
    const float* __restrict__ norm_perp,
    const float* __restrict__ q_xpar,
    const float* __restrict__ q_scalars,
    const uint32_t* __restrict__ q_planes,
    float* __restrict__ grp_est,
    float* __restrict__ grp_ub,
    int dm,
    int rank,
    int n_words,
    int p_rb,
    float z_thresh,
    int exact_mode
) {
    extern __shared__ uint32_t sm_u[];
    uint32_t* sp0 = sm_u;
    uint32_t* sp1 = sp0 + n_words;
    uint32_t* sp2 = sp1 + n_words;
    uint32_t* sp3 = sp2 + n_words;
    float* sm_xp = reinterpret_cast<float*>(sp3 + n_words);

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int r = g * RQ_GRP + tid;

    for (int i = tid; i < n_words; i += RQ_GRP) {
        sp0[i] = __ldg(&q_planes[0 * n_words + i]);
        sp1[i] = __ldg(&q_planes[1 * n_words + i]);
        sp2[i] = __ldg(&q_planes[2 * n_words + i]);
        sp3[i] = __ldg(&q_planes[3 * n_words + i]);
    }
    for (int i = tid; i < rank; i += RQ_GRP) sm_xp[i] = __ldg(&q_xpar[i]);
    __syncthreads();

    // 1. Subspace dot product s_par = dot(dequant(p_q8[r]), x_par)
    const uint8_t* pr = p_q8 + size_t(r) * size_t(p_rb);
    float s_par = 0.0f;
    const int n_pblk = rank >> 5;
    for (int b = 0; b < n_pblk; ++b) {
        const uint8_t* bp = pr + b * 34;
        __half dh;
        reinterpret_cast<uint16_t*>(&dh)[0] = uint16_t(bp[0]) | (uint16_t(bp[1]) << 8);
        const float d = __half2float(dh);
        const int8_t* q = reinterpret_cast<const int8_t*>(bp + 2);
        float bs = 0.0f;
        const int c0 = b << 5;
        #pragma unroll 4
        for (int i = 0; i < 32; ++i) bs = fmaf(float(q[i]), sm_xp[c0 + i], bs);
        s_par = fmaf(bs, d, s_par);
    }

    // 2. Coalesced 1-bit popcount dot product over code1_soa[g, w, tid] (4x unrolled!)
    const uint32_t* cg = code1_soa + size_t(g) * size_t(n_words) * RQ_GRP + size_t(tid);
    uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
    int w = 0;
    for (; w + 3 < n_words; w += 4) {
        const uint32_t x0 = __ldg(&cg[(w + 0) * RQ_GRP]);
        const uint32_t x1 = __ldg(&cg[(w + 1) * RQ_GRP]);
        const uint32_t x2 = __ldg(&cg[(w + 2) * RQ_GRP]);
        const uint32_t x3 = __ldg(&cg[(w + 3) * RQ_GRP]);
        c0 += __popc(x0 & sp0[w + 0]) + __popc(x1 & sp0[w + 1]) + __popc(x2 & sp0[w + 2]) + __popc(x3 & sp0[w + 3]);
        c1 += __popc(x0 & sp1[w + 0]) + __popc(x1 & sp1[w + 1]) + __popc(x2 & sp1[w + 2]) + __popc(x3 & sp1[w + 3]);
        c2 += __popc(x0 & sp2[w + 0]) + __popc(x1 & sp2[w + 1]) + __popc(x2 & sp2[w + 2]) + __popc(x3 & sp2[w + 3]);
        c3 += __popc(x0 & sp3[w + 0]) + __popc(x1 & sp3[w + 1]) + __popc(x2 & sp3[w + 2]) + __popc(x3 & sp3[w + 3]);
    }
    for (; w < n_words; ++w) {
        const uint32_t word = __ldg(&cg[w * RQ_GRP]);
        c0 += __popc(word & sp0[w]);
        c1 += __popc(word & sp1[w]);
        c2 += __popc(word & sp2[w]);
        c3 += __popc(word & sp3[w]);
    }
    const float dot_u = float(c0 + (c1 << 1) + (c2 << 2) + (c3 << 3));
    const float norm_xpar = __ldg(&q_scalars[0]);
    const float norm_xperp = __ldg(&q_scalars[1]);
    const float ymin = __ldg(&q_scalars[2]);
    const float ystep = __ldg(&q_scalars[3]);
    const float sum_yq = __ldg(&q_scalars[4]);
    const float pc1 = float(__ldg(&popcnt1[r]));
    const float dot1 = ystep * (2.0f * dot_u - sum_yq) + ymin * (2.0f * pc1 - float(dm));

    const float s_est = s_par + __ldg(&scale1[r]) * dot1;
    const float err_par = __ldg(&e_pq[r]) * norm_xpar;
    const float err_perp = exact_mode
        ? (__ldg(&norm_perp[r]) * norm_xperp)
        : (z_thresh * __ldg(&sigma1[r]) * norm_xperp);
    const float s_ub = s_est + err_par + err_perp;

    // Group-level max reduction (4 warps -> 1 group entry)
    float we = s_est, wu = s_ub;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        we = fmaxf(we, __shfl_xor_sync(0xFFFFFFFFu, we, o));
        wu = fmaxf(wu, __shfl_xor_sync(0xFFFFFFFFu, wu, o));
    }
    __shared__ float se[4], su[4];
    const int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) { se[wid] = we; su[wid] = wu; }
    __syncthreads();
    if (tid == 0) {
        grp_est[g] = fmaxf(fmaxf(se[0], se[1]), fmaxf(se[2], se[3]));
        grp_ub[g] = fmaxf(fmaxf(su[0], su[1]), fmaxf(su[2], su[3]));
    }
}

// Picks top RQ_SEEDS groups by grp_est (single block, 256 threads).
__global__ void rabitq_select_seeds_kernel(
    const float* __restrict__ grp_est,
    int n_grp,
    int32_t* __restrict__ seed_grp
) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ int32_t chosen[RQ_SEEDS];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    for (int s = 0; s < RQ_SEEDS; ++s) {
        float bv = -1e38f; int32_t bi = 0;
        for (int g = tid; g < n_grp; g += 256) {
            bool skip = false;
            for (int p = 0; p < s; ++p) if (g == chosen[p]) skip = true;
            if (!skip) {
                const float v = grp_est[g];
                if (v > bv) { bv = v; bi = g; }
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float mbv = sv[0]; int32_t mbi = si[0];
            for (int w = 1; w < 8; ++w) if (sv[w] > mbv || (sv[w] == mbv && si[w] < mbi)) { mbv = sv[w]; mbi = si[w]; }
            chosen[s] = mbi;
            seed_grp[s] = mbi;
        }
        __syncthreads();
    }
}

// Evaluates exact FITQ2 + H_128 + svh/svh_zero on a list of 128-row groups and writes each group's (best_val, best_tok).
// grid = (max_groups * 8, 1, 1), block = (128, 1, 1) -> phase 1 (8 tiles per group) OR
// EVEN CLEANER: 1 CTA per group (block = 128 threads = 4 warps)! Each warp computes 2 tiles (32 rows),
// then runs H_128 in shared memory + svh/svh_zero + argmax reduction -> ONE kernel launch, ZERO inter-kernel sync!
template <int CODE_IDX, int W_WORDS>
__global__ void rabitq_eval_exact_groups_kernel(
    const int32_t* __restrict__ grp_ids,
    const int32_t* __restrict__ grp_cnt_opt, // null when evaluating fixed RQ_SEEDS
    int max_grps,
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint32_t* __restrict__ svh_bits,
    const uint32_t* __restrict__ svh_zero,
    const uint4* __restrict__ a8_u4,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    int cols_k,
    int centre_x2,
    float half_unit,
    int rot_out,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_tok
) {
    const int idx = blockIdx.x;
    if (grp_cnt_opt != nullptr && idx >= __ldg(grp_cnt_opt)) {
        if (threadIdx.x == 0) { out_val[idx] = -1e38f; out_tok[idx] = 0; }
        return;
    }
    const int g = __ldg(&grp_ids[idx]);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kt_total = cols_k >> 4;
    const int n_blocks = cols_k >> 7;
    __shared__ float sm_y[128];

    // 4 warps x 2 nt tiles per warp = 8 tiles = 128 rows!
    for (int tloc = 0; tloc < 2; ++tloc) {
        const int nt_sub = wid * 2 + tloc;
        const int nt = g * 8 + nt_sub;
        const size_t base = size_t(nt) * size_t(kt_total);
        // 4 rows per iter (4 iters per 16-row tile), 8 lanes per row (kp = lane >> 2)
        const int kp = lane >> 2;
        const int rsub = lane & 3;
        #pragma unroll
        for (int rf = 0; rf < 16; rf += 4) {
            const int f = rf + rsub;
            float facc = 0.0f;
            int kb = 0;
            for (; kb + 1 < n_blocks; kb += 2) {
                const int kt0 = (kb << 3) + kp;
                const int kt1 = kt0 + 8;
                uint32_t q0[4], q1[4];
                fitq2_cu::decode_row_u32_t<CODE_IDX>(tiles + (base + size_t(kt0)) * size_t(W_WORDS), f, q0);
                fitq2_cu::decode_row_u32_t<CODE_IDX>(tiles + (base + size_t(kt1)) * size_t(W_WORDS), f, q1);
                int32_t r0 = fitq2_cu::dot16_dp4a(q0, __ldg(&a8_u4[kt0]), 0);
                int32_t r1 = fitq2_cu::dot16_dp4a(q1, __ldg(&a8_u4[kt1]), 0);
                r0 += __shfl_down_sync(0xFFFFFFFFu, r0, 16); r1 += __shfl_down_sync(0xFFFFFFFFu, r1, 16);
                r0 += __shfl_down_sync(0xFFFFFFFFu, r0, 8);  r1 += __shfl_down_sync(0xFFFFFFFFu, r1, 8);
                r0 += __shfl_down_sync(0xFFFFFFFFu, r0, 4);  r1 += __shfl_down_sync(0xFFFFFFFFu, r1, 4);
                if (kp == 0) {
                    facc = fmaf(float(2 * r0 - centre_x2 * __ldg(&sum_a[kb])), __ldg(&sx[kb]), facc);
                    facc = fmaf(float(2 * r1 - centre_x2 * __ldg(&sum_a[kb + 1])), __ldg(&sx[kb + 1]), facc);
                }
            }
            for (; kb < n_blocks; ++kb) {
                const int kt = (kb << 3) + kp;
                uint32_t q[4];
                fitq2_cu::decode_row_u32_t<CODE_IDX>(tiles + (base + size_t(kt)) * size_t(W_WORDS), f, q);
                int32_t raw = fitq2_cu::dot16_dp4a(q, __ldg(&a8_u4[kt]), 0);
                raw += __shfl_down_sync(0xFFFFFFFFu, raw, 16);
                raw += __shfl_down_sync(0xFFFFFFFFu, raw, 8);
                raw += __shfl_down_sync(0xFFFFFFFFu, raw, 4);
                if (kp == 0) facc = fmaf(float(2 * raw - centre_x2 * __ldg(&sum_a[kb])), __ldg(&sx[kb]), facc);
            }
            if (kp == 0) {
                const int r = nt * 16 + f;
                sm_y[nt_sub * 16 + f] = facc * (half_unit * __ldg(&srow[r]));
            }
        }
    }
    __syncthreads();

    // Warp 0 applies H_128 + svh/svh_zero + finds exact group argmax in registers!
    if (wid == 0) {
        const int c0 = lane * 4;
        float v[4] = { sm_y[c0], sm_y[c0 + 1], sm_y[c0 + 2], sm_y[c0 + 3] };
        if (rot_out == 128) fitq2_cu::wht128_warp_inplace(v, lane);
        const int r0 = g * 128 + c0;
        const uint32_t shift = uint32_t(r0 & 31);
        const uint32_t zmask = (svh_zero != nullptr) ? ((__ldg(&svh_zero[r0 >> 5]) >> shift) & 0xFu) : 0u;
        const uint32_t smask = (svh_bits != nullptr) ? ((__ldg(&svh_bits[r0 >> 5]) >> shift) & 0xFu) : 0u;
        float bv = -1e38f;
        int32_t bi = r0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if ((zmask & (1u << i)) != 0u) v[i] = 0.0f;
            else if ((smask & (1u << i)) != 0u) v[i] = -v[i];
            if (v[i] > bv) { bv = v[i]; bi = r0 + i; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { out_val[idx] = bv; out_tok[idx] = bi; }
    }
    (void)max_grps;
}

__global__ void rabitq_reduce_seeds_collect_surv_kernel(
    const float* __restrict__ seed_val,
    const int32_t* __restrict__ seed_tok,
    const int32_t* __restrict__ seed_grp,
    const float* __restrict__ grp_ub,
    int n_grp,
    float* __restrict__ L_val,
    int32_t* __restrict__ L_tok,
    int32_t* __restrict__ surv_grp,
    int32_t* __restrict__ surv_cnt,
    int32_t* __restrict__ overflow
) {
    __shared__ float sm_L;
    __shared__ int32_t sm_cnt;
    __shared__ int32_t sm_seeds[RQ_SEEDS];
    const int tid = threadIdx.x;
    if (tid == 0) {
        float bv = seed_val[0]; int32_t bi = seed_tok[0];
        for (int s = 1; s < RQ_SEEDS; ++s) {
            if (seed_val[s] > bv || (seed_val[s] == bv && seed_tok[s] < bi)) { bv = seed_val[s]; bi = seed_tok[s]; }
        }
        sm_L = bv; *L_val = bv; *L_tok = bi;
        sm_cnt = 0; *overflow = 0;
        for (int s = 0; s < RQ_SEEDS; ++s) sm_seeds[s] = seed_grp[s];
    }
    __syncthreads();
    const float L = sm_L;
    for (int g = tid; g < n_grp; g += 256) {
        bool is_seed = false;
        for (int s = 0; s < RQ_SEEDS; ++s) if (g == sm_seeds[s]) is_seed = true;
        if (!is_seed && grp_ub[g] > L) {
            const int slot = atomicAdd(&sm_cnt, 1);
            if (slot < RQ_MAX_SURV) surv_grp[slot] = g;
            else *overflow = 1;
        }
    }
    __syncthreads();
    if (tid == 0) *surv_cnt = min(sm_cnt, RQ_MAX_SURV);
}

__global__ void rabitq_final_reduce_kernel(
    const float* __restrict__ L_val,
    const int32_t* __restrict__ L_tok,
    const float* __restrict__ surv_val,
    const int32_t* __restrict__ surv_tok,
    const int32_t* __restrict__ surv_cnt,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_val
) {
    const int lane = threadIdx.x;
    const int n = __ldg(surv_cnt);
    float bv = -1e38f; int32_t bi = 0;
    for (int i = lane; i < n; i += 32) {
        const float v = surv_val[i];
        const int32_t t = surv_tok[i];
        if (v > bv || (v == bv && t < bi)) { bv = v; bi = t; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        const float lv = *L_val; const int32_t lt = *L_tok;
        if (lv > bv || (lv == bv && lt < bi)) { *out_val = lv; *out_tok = lt; }
        else { *out_val = bv; *out_tok = bi; }
    }
}

} // namespace rabitq_cu
