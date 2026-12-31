// SPDX-License-Identifier: MIT OR Apache-2.0
// Native ROCm HIP Wave32 Split-RaBitQ vocabulary screening head for RDNA 3.5 (gfx1150 / gfx1151).
// Reuses MISFIT's hardware-agnostic `RabitqHeadIndex` tables (`model/src/layers/rabitq_head.rs`)
// with zero duplicated calibration logic and zero host sync between Stage 1 and exact survivor rescore.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

extern "C" int misfit_fitq2_hip_eval_exact_groups_m1_on_stream(
    void* stream_ptr,
    void* slab_handle,
    int32_t code_idx,
    int32_t cols_k,
    int32_t words_per_tile,
    int32_t centre_x2,
    float unit,
    int32_t rot_out,
    int32_t a8_block,
    const int32_t* d_grp_ids,
    const int32_t* d_grp_cnt_opt,
    int32_t max_grps,
    const int8_t* d_a8,
    const float* d_sx,
    const int32_t* d_sum_a,
    float* d_out_val,
    int32_t* d_out_tok);

namespace rabitq_hip {

constexpr int RQ_GRP = 128;
constexpr int RQ_SEEDS = 4;
constexpr int RQ_MAX_SURV = 256;

struct RabitqHeadGpu {
    int rows = 0;
    int n_grp = 0;
    int dm = 0;
    int rank = 0;
    int n_bytes = 0;
    int n_words = 0;
    int p_rb = 0;
    int exact_mode = 0;
    float z_thresh = 8.5f;

    float* d_u = nullptr;
    uint8_t* d_p_q8 = nullptr;
    float* d_e_pq = nullptr;
    uint32_t* d_rot_s1 = nullptr;
    uint32_t* d_rot_s2 = nullptr;
    uint32_t* d_rot_perm = nullptr;
    uint32_t* d_code1_soa = nullptr;
    uint16_t* d_popcnt1 = nullptr;
    float* d_scale1 = nullptr;
    float* d_sigma1 = nullptr;
    float* d_norm_perp = nullptr;

    float* d_q_xpar = nullptr;
    float* d_q_scalars = nullptr;
    uint32_t* d_q_planes = nullptr;
    float* d_grp_est = nullptr;
    float* d_grp_ub = nullptr;
    int32_t* d_seed_grp = nullptr;
    float* d_seed_val = nullptr;
    int32_t* d_seed_tok = nullptr;
    float* d_L_val = nullptr;
    int32_t* d_L_tok = nullptr;
    int32_t* d_surv_grp = nullptr;
    int32_t* d_surv_cnt = nullptr;
    int32_t* d_overflow = nullptr;
    float* d_surv_val = nullptr;
    int32_t* d_surv_tok = nullptr;
    int32_t* d_out_tok = nullptr;
    float* d_out_val = nullptr;

    int32_t* h_out_tok = nullptr;
    int32_t* h_overflow = nullptr;

    void free_all() {
        auto fd = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        fd(d_u); fd(d_p_q8); fd(d_e_pq); fd(d_rot_s1); fd(d_rot_s2); fd(d_rot_perm);
        fd(d_code1_soa); fd(d_popcnt1); fd(d_scale1); fd(d_sigma1); fd(d_norm_perp);
        fd(d_q_xpar); fd(d_q_scalars); fd(d_q_planes);
        fd(d_grp_est); fd(d_grp_ub);
        fd(d_seed_grp); fd(d_seed_val); fd(d_seed_tok);
        fd(d_L_val); fd(d_L_tok);
        fd(d_surv_grp); fd(d_surv_cnt); fd(d_overflow);
        fd(d_surv_val); fd(d_surv_tok);
        fd(d_out_tok); fd(d_out_val);
        if (h_out_tok) { (void)hipHostFree(h_out_tok); h_out_tok = nullptr; }
        if (h_overflow) { (void)hipHostFree(h_overflow); h_overflow = nullptr; }
    }
};

__device__ __forceinline__ float w32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ int32_t w32_sum_i32(int32_t v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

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
// Dynamic shared memory: (2 * dm + rank) * sizeof(float).
__global__ void __launch_bounds__(256) rabitq_hip_prep_query_kernel(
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
    float* sm_xp = sm;
    float* sm_tmp = sm + dm;
    float* sm_par = sm + 2 * dm;
    __shared__ float sm_red[8];
    __shared__ float sm_rmax[8];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int j = tid; j < dm; j += 256) sm_xp[j] = __ldg(&x[j]);
    __syncthreads();

    for (int k0 = 0; k0 < rank; k0 += 8) {
        const int k = k0 + wid;
        if (k < rank) {
            const float* uk = u + static_cast<size_t>(k) * static_cast<size_t>(dm);
            float s = 0.0f;
            for (int j = lane; j < dm; j += 32) s = fmaf(sm_xp[j], __ldg(&uk[j]), s);
            s = w32_sum(s);
            if (lane == 0) { sm_par[k] = s; q_xpar[k] = s; }
        }
    }
    __syncthreads();
    if (tid == 0) {
        float np2 = 0.0f;
        for (int k = 0; k < rank; ++k) np2 = fmaf(sm_par[k], sm_par[k], np2);
        q_scalars[0] = sqrtf(np2);
    }

    float norm_perp2 = 0.0f;
    for (int j = tid; j < dm; j += 256) {
        float v = sm_xp[j];
        for (int k = 0; k < rank; ++k) {
            v = fmaf(-sm_par[k], __ldg(&u[static_cast<size_t>(k) * static_cast<size_t>(dm) + static_cast<size_t>(j)]), v);
        }
        sm_xp[j] = v;
        norm_perp2 = fmaf(v, v, norm_perp2);
    }
    norm_perp2 = w32_sum(norm_perp2);
    if (lane == 0) sm_red[wid] = norm_perp2;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_red[w];
        q_scalars[1] = sqrtf(tot);
    }
    __syncthreads();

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
        const float inv = rsqrtf(static_cast<float>(dm));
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

    float lmin = 1e30f, lmax = -1e30f;
    for (int j = tid; j < dm; j += 256) {
        const float v = sm_xp[j];
        lmin = fminf(lmin, v);
        lmax = fmaxf(lmax, v);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lmin = fminf(lmin, __shfl_xor(lmin, o, 32));
        lmax = fmaxf(lmax, __shfl_xor(lmax, o, 32));
    }
    if (lane == 0) { sm_red[wid] = lmin; sm_rmax[wid] = lmax; }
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
            const uint32_t q = static_cast<uint32_t>(qf);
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
    int32_t sy = w32_sum_i32(static_cast<int32_t>(sum_yq));
    if (lane == 0) sm_red[wid] = static_cast<float>(sy);
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sm_red[w];
        q_scalars[4] = tot;
    }
}

// Stage 1: 1 CTA (128 threads) per 128-row output group.
// Transposed SoA `code1_soa[g, w, tid]` gives 100% coalesced 128-byte transactions across every wave!
__global__ void __launch_bounds__(128) rabitq_hip_stage1_soa_kernel(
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

    const int g = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int r = g * RQ_GRP + tid;

    for (int i = tid; i < n_words; i += RQ_GRP) {
        sp0[i] = __ldg(&q_planes[0 * n_words + i]);
        sp1[i] = __ldg(&q_planes[1 * n_words + i]);
        sp2[i] = __ldg(&q_planes[2 * n_words + i]);
        sp3[i] = __ldg(&q_planes[3 * n_words + i]);
    }
    for (int i = tid; i < rank; i += RQ_GRP) sm_xp[i] = __ldg(&q_xpar[i]);
    __syncthreads();

    const uint8_t* pr = p_q8 + static_cast<size_t>(r) * static_cast<size_t>(p_rb);
    float s_par = 0.0f;
    const int n_pblk = rank >> 5;
    for (int b = 0; b < n_pblk; ++b) {
        const uint8_t* bp = pr + b * 34;
        uint16_t dh_u = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
        __half dh;
        std::memcpy(&dh, &dh_u, 2);
        const float d = __half2float(dh);
        const int8_t* q = reinterpret_cast<const int8_t*>(bp + 2);
        float bs = 0.0f;
        const int c0 = b << 5;
        #pragma unroll 4
        for (int i = 0; i < 32; ++i) bs = fmaf(static_cast<float>(q[i]), sm_xp[c0 + i], bs);
        s_par = fmaf(bs, d, s_par);
    }

    const uint32_t* cg = code1_soa + static_cast<size_t>(g) * static_cast<size_t>(n_words) * RQ_GRP + static_cast<size_t>(tid);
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
    const float dot_u = static_cast<float>(c0 + (c1 << 1) + (c2 << 2) + (c3 << 3));
    const float norm_xpar = __ldg(&q_scalars[0]);
    const float norm_xperp = __ldg(&q_scalars[1]);
    const float ymin = __ldg(&q_scalars[2]);
    const float ystep = __ldg(&q_scalars[3]);
    const float sum_yq = __ldg(&q_scalars[4]);
    const float pc1 = static_cast<float>(__ldg(&popcnt1[r]));
    const float dot1 = ystep * (2.0f * dot_u - sum_yq) + ymin * (2.0f * pc1 - static_cast<float>(dm));

    const float s_est = s_par + __ldg(&scale1[r]) * dot1;
    const float err_par = __ldg(&e_pq[r]) * norm_xpar;
    const float err_perp = exact_mode
        ? (__ldg(&norm_perp[r]) * norm_xperp)
        : (z_thresh * __ldg(&sigma1[r]) * norm_xperp);
    const float s_ub = s_est + err_par + err_perp;

    float we = s_est, wu = s_ub;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        we = fmaxf(we, __shfl_xor(we, o, 32));
        wu = fmaxf(wu, __shfl_xor(wu, o, 32));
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

__global__ void __launch_bounds__(256) rabitq_hip_select_seeds_kernel(
    const float* __restrict__ grp_est,
    int n_grp,
    int32_t* __restrict__ seed_grp
) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ int32_t chosen[RQ_SEEDS];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;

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
            const float ov = __shfl_xor(bv, o, 32);
            const int32_t oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float mbv = sv[0]; int32_t mbi = si[0];
            for (int w = 1; w < 8; ++w) {
                if (sv[w] > mbv || (sv[w] == mbv && si[w] < mbi)) { mbv = sv[w]; mbi = si[w]; }
            }
            chosen[s] = mbi;
            seed_grp[s] = mbi;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) rabitq_hip_reduce_seeds_collect_surv_kernel(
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
    const int tid = static_cast<int>(threadIdx.x);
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
    if (tid == 0) *surv_cnt = (sm_cnt < RQ_MAX_SURV) ? sm_cnt : RQ_MAX_SURV;
}

__global__ void __launch_bounds__(32) rabitq_hip_final_reduce_kernel(
    const float* __restrict__ L_val,
    const int32_t* __restrict__ L_tok,
    const float* __restrict__ surv_val,
    const int32_t* __restrict__ surv_tok,
    const int32_t* __restrict__ surv_cnt,
    int32_t* __restrict__ out_tok,
    float* __restrict__ out_val
) {
    const int lane = static_cast<int>(threadIdx.x);
    const int n = __ldg(surv_cnt);
    float bv = -1e38f; int32_t bi = 0;
    for (int i = lane; i < n; i += 32) {
        const float v = surv_val[i];
        const int32_t t = surv_tok[i];
        if (v > bv || (v == bv && t < bi)) { bv = v; bi = t; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int32_t oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
        const float lv = *L_val; const int32_t lt = *L_tok;
        if (lv > bv || (lv == bv && lt < bi)) { *out_val = lv; *out_tok = lt; }
        else { *out_val = bv; *out_tok = bi; }
    }
}

__global__ void __launch_bounds__(256) rabitq_hip_full_argmax_kernel(
    const float* __restrict__ logits,
    int n,
    int32_t* __restrict__ out_tok
) {
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    const int tid = static_cast<int>(threadIdx.x), wid = tid >> 5, lane = tid & 31;
    float bv = -1e38f; int32_t bi = 0;
    for (int i = tid; i < n; i += 256) {
        const float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int32_t oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float mbv = sv[0]; int32_t mbi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > mbv || (sv[w] == mbv && si[w] < mbi)) { mbv = sv[w]; mbi = si[w]; }
        }
        *out_tok = mbi;
    }
}

} // namespace rabitq_hip
