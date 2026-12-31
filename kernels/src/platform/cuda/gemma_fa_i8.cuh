// gemma_fa_i8.cuh — INT8 Tensor Core FlashAttention-2 prefill over Q8_0 KV cache (sm_80..sm_120).
//
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0, via Basalt (MIT):
//   src/ops/softmax_attention/dense/causal_cache/int8/fast_tiled_mma.cuh
//   src/kernels/cuda/gqa_prompt_i8.cuh
// Modifications for MISFIT Gemma 4:
//   - Supports BOTH HD=256 (SWA, window=1024, G=2) and HD=512 (Full causal, G=16).
//   - Uses MISFIT's per-head-row float k_scale/v_scale layout [n_kv, n_ctx] (1 scale per row).
//   - Exact Gemma 4 attention scale = 1.0 (kScaleLog2 = log2(e), no 1/sqrt(HD)).
//   - Supports dynamic device pos0 (d_pos0) and causal + sliding-window masking.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace gemma_fa_i8 {

constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ void cp16(void* dst, const void* src, bool valid) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(src), "r"(n));
}

__device__ __forceinline__ void ldsm_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* src) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(s));
}

__device__ __forceinline__ void ldsm_x2(uint32_t& b0, uint32_t& b1, const void* src) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(s));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* src) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void mma16832_s8(int32_t c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16832_u8s8(int32_t c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float ex2_fast(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    return v;
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int HD, int W, int BC>
constexpr int fa_i8_smem_bytes() {
    constexpr int Br = W * 16;
    constexpr int tile = BC * HD;
    // Align scale region to 16B
    constexpr int stage = 2 * tile + 2 * BC * 4;
    return Br * HD + 2 * stage;
}

// HD=256, W=4 (Br=64), BC=64 -> 16384 + 2*(32768+512) = 82944 B (81.0 KiB)
// HD=512, W=2 (Br=32), BC=32 -> 16384 + 2*(32768+256) = 82432 B (80.5 KiB)
template <int HD, int W, int BC>
__global__ void __launch_bounds__(W * 32, 1) gemma_fa_i8_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int n_ctx,
    int window,
    int T
) {
    constexpr int Threads = W * 32;
    constexpr int Br = W * 16;
    constexpr int Tile = BC * HD;
    constexpr int Stage = 2 * Tile + 2 * BC * 4;
    constexpr int NT = BC / 8;        // score n8 tiles per key tile
    constexpr int KS = BC / 16;       // P V k16 steps per key tile
    constexpr int K32 = BC / 32;      // P V k32 steps per key tile
    constexpr int DB = HD / 16;       // 16-dim output blocks
    constexpr int CH16 = HD / 16;     // 16-byte chunks per row
    constexpr int Q_ELEMS_PER_LANE = HD / 32; // 8 for HD=256, 16 for HD=512

    static_assert((Tile / 16) % Threads == 0, "tile copy must divide threads");
    static_assert(BC == 32 || BC == 64, "BC must be 32 or 64");

    extern __shared__ __align__(16) unsigned char smem_raw[];
    int8_t* q_s = reinterpret_cast<int8_t*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int pos0 = __ldg(d_pos0);

    // Longest tiles first for better SM tail balancing
    const int linear = blockIdx.x + blockIdx.y * gridDim.x;
    const int head = linear % n_head;
    const int q0 = (int(gridDim.x) - 1 - linear / n_head) * Br;
    const int kvh = head / (n_head / n_kv);
    const int rows = min(Br, T - q0);
    if (rows <= 0) return;

    const int min_qabs_blk = pos0 + q0;
    const int max_qabs_blk = pos0 + q0 + rows - 1;
    const int p_win_min_blk = (window > 0 && (min_qabs_blk + 1) > window) ? (min_qabs_blk + 1 - window) : 0;
    const int kb_begin = p_win_min_blk / BC;
    const int kb_end = max_qabs_blk / BC + 1;

    const int8_t* kg = k_cache + size_t(kvh) * size_t(n_ctx) * size_t(HD);
    const int8_t* vg = v_cache + size_t(kvh) * size_t(n_ctx) * size_t(HD);
    const float* ksg = k_scale + size_t(kvh) * size_t(n_ctx);
    const float* vsg = v_scale + size_t(kvh) * size_t(n_ctx);

    // Quantize each warp's 16 query rows to int8 (1 scale per head-row, matches Q8_0 KV layout).
    float qsr[2] = { 0.0f, 0.0f };
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = warp * 16 + r;
        const bool valid = row < rows;
        const float* src = q + (size_t(q0 + row) * size_t(n_head) + size_t(head)) * size_t(HD);
        float x[Q_ELEMS_PER_LANE];
        float amax = 0.0f;
        #pragma unroll
        for (int k = 0; k < Q_ELEMS_PER_LANE; ++k) {
            const float v = valid ? __ldg(&src[lane + 32 * k]) : 0.0f;
            x[k] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = warp_max(amax);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        #pragma unroll
        for (int k = 0; k < Q_ELEMS_PER_LANE; ++k) {
            const int d = lane + 32 * k;
            const int c = max(-127, min(127, __float2int_rn(x[k] * inv)));
            q_s[row * HD + (((d >> 4) ^ (row & 7)) << 4) + (d & 15)] = int8_t(c);
        }
        if (g == (r & 7)) qsr[r >> 3] = amax * (1.0f / 127.0f);
    }

    auto issue_tile = [&](int kb) {
        unsigned char* base = smem_raw + Br * HD + (kb & 1) * Stage;
        int8_t* k_s = reinterpret_cast<int8_t*>(base);
        int8_t* v_s = k_s + Tile;
        float* ks_s = reinterpret_cast<float*>(v_s + Tile);
        float* vs_s = ks_s + BC;
        const int k0 = kb * BC;
        const int valid = min(BC, max_qabs_blk + 1 - k0);
        #pragma unroll
        for (int i = 0; i < (Tile / 16) / Threads; ++i) {
            const int chunk = tid + i * Threads;
            const int key = chunk / CH16;
            const int c = chunk - key * CH16;
            const bool ok = key < valid;
            const int cell = k0 + (ok ? key : 0);
            const int dst = key * HD + ((c ^ (key & 7)) << 4);
            cp16(k_s + dst, kg + size_t(cell) * size_t(HD) + c * 16, ok);
            cp16(v_s + dst, vg + size_t(cell) * size_t(HD) + c * 16, ok);
        }
        if (tid < BC) {
            const bool ok = tid < valid;
            ks_s[tid] = ok ? __ldg(&ksg[k0 + tid]) : 0.0f;
            vs_s[tid] = ok ? __ldg(&vsg[k0 + tid]) : 0.0f;
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int a_mat = lane >> 3;
    const int a_rin = lane & 7;
    const int a_row = warp * 16 + a_rin + ((a_mat & 1) << 3);
    const int a_chunk = a_mat >> 1;
    const int b_chunk = (lane >> 3) & 1;
    const int row0 = warp * 16 + g;
    const int row1 = row0 + 8;
    const bool warp_active = warp * 16 < rows;
    const int warp_min_qabs = pos0 + q0 + warp * 16;
    const int warp_max_qabs = pos0 + q0 + min(warp * 16 + 15, rows - 1);
    const int qabs0 = (row0 < rows) ? (pos0 + q0 + row0) : -1;
    const int qabs1 = (row1 < rows) ? (pos0 + q0 + row1) : -1;
    const int win_lo0 = (window > 0 && qabs0 + 1 > window) ? (qabs0 + 1 - window) : 0;
    const int win_lo1 = (window > 0 && qabs1 + 1 > window) ? (qabs1 + 1 - window) : 0;
    const int warp_win_max_lo = (window > 0 && warp_max_qabs + 1 > window) ? (warp_max_qabs + 1 - window) : 0;

    float acc[DB][2][4];
    #pragma unroll
    for (int b = 0; b < DB; ++b)
        #pragma unroll
        for (int p = 0; p < 2; ++p)
            acc[b][p][0] = acc[b][p][1] = acc[b][p][2] = acc[b][p][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    if (kb_begin < kb_end) issue_tile(kb_begin);
    #pragma unroll 1
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (kb + 1 < kb_end) issue_tile(kb + 1);
        const int k0 = kb * BC;
        if (!warp_active || k0 > warp_max_qabs || (window > 0 && k0 + BC - 1 < (warp_min_qabs + 1 - window))) continue;

        const unsigned char* base = smem_raw + Br * HD + (kb & 1) * Stage;
        const int8_t* k_s = reinterpret_cast<const int8_t*>(base);
        const int8_t* v_s = k_s + Tile;
        const float* ks_s = reinterpret_cast<const float*>(v_s + Tile);
        const float* vs_s = ks_s + BC;

        // S = Q K^T (exact integer sum over full HD, scaled once per key cell!)
        int32_t ci[NT][4];
        #pragma unroll
        for (int n = 0; n < NT; ++n) ci[n][0] = ci[n][1] = ci[n][2] = ci[n][3] = 0;
        #pragma unroll
        for (int k32 = 0; k32 < HD / 32; ++k32) {
            unsigned a0, a1, a2, a3;
            const int ch_a = k32 * 2 + a_chunk;
            ldsm_x4(a0, a1, a2, a3, q_s + a_row * HD + ((ch_a ^ (a_row & 7)) << 4));
            const int ch_b = k32 * 2 + b_chunk;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int key = n * 8 + a_rin;
                unsigned b0, b1;
                ldsm_x2(b0, b1, k_s + key * HD + ((ch_b ^ (key & 7)) << 4));
                mma16832_s8(ci[n], a0, a1, a2, a3, b0, b1);
            }
        }

        const bool full = (k0 + BC - 1 <= warp_min_qabs) && (window <= 0 || k0 >= warp_win_max_lo);
        float s[NT][4];
        float bm0 = -INFINITY, bm1 = -INFINITY;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int ca = n * 8 + 2 * tq;
            const float ks0 = ks_s[ca];
            const float ks1 = ks_s[ca + 1];
            s[n][0] = float(ci[n][0]) * qsr[0] * ks0;
            s[n][1] = float(ci[n][1]) * qsr[0] * ks1;
            s[n][2] = float(ci[n][2]) * qsr[1] * ks0;
            s[n][3] = float(ci[n][3]) * qsr[1] * ks1;
            if (!full) {
                const int g0 = k0 + ca;
                const int g1 = g0 + 1;
                s[n][0] = (g0 <= qabs0 && g0 >= win_lo0) ? s[n][0] : -INFINITY;
                s[n][1] = (g1 <= qabs0 && g1 >= win_lo0) ? s[n][1] : -INFINITY;
                s[n][2] = (g0 <= qabs1 && g0 >= win_lo1) ? s[n][2] : -INFINITY;
                s[n][3] = (g1 <= qabs1 && g1 >= win_lo1) ? s[n][3] : -INFINITY;
            }
            bm0 = fmaxf(bm0, fmaxf(s[n][0], s[n][1]));
            bm1 = fmaxf(bm1, fmaxf(s[n][2], s[n][3]));
        }

        const float nm0 = fmaxf(m0, quad_max(bm0));
        const float nm1 = fmaxf(m1, quad_max(bm1));
        const float ns0 = (nm0 == -INFINITY) ? 0.0f : (nm0 * kLog2e);
        const float ns1 = (nm1 == -INFINITY) ? 0.0f : (nm1 * kLog2e);
        const float al0 = (m0 == -INFINITY) ? 0.0f : ex2_fast(m0 * kLog2e - ns0);
        const float al1 = (m1 == -INFINITY) ? 0.0f : ex2_fast(m1 * kLog2e - ns1);
        m0 = nm0;
        m1 = nm1;

        float prod[KS][4];
        float mx0 = 0.0f, mx1 = 0.0f;
        float bl0 = 0.0f, bl1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            const float p00 = (s[n][0] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][0], kLog2e, -ns0));
            const float p01 = (s[n][1] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][1], kLog2e, -ns0));
            const float p10 = (s[n][2] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][2], kLog2e, -ns1));
            const float p11 = (s[n][3] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][3], kLog2e, -ns1));
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const int ca = n * 8 + 2 * tq;
            const float vs0 = vs_s[ca];
            const float vs1 = vs_s[ca + 1];
            const int j = n >> 1;
            const int off = (n & 1) * 2;
            const float q00 = p00 * vs0, q01 = p01 * vs1;
            const float q10 = p10 * vs0, q11 = p11 * vs1;
            // Pack as __half2 in the exact layout Infernix prompt-pv8 expects
            *reinterpret_cast<uint32_t*>(&prod[j][off]) = pack_h2(q00, q01);
            *reinterpret_cast<uint32_t*>(&prod[j][off + 1]) = pack_h2(q10, q11);
            mx0 = fmaxf(mx0, fmaxf(q00, q01));
            mx1 = fmaxf(mx1, fmaxf(q10, q11));
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);

        // Quantize weighted probabilities (p * v_scale) to u8 per row over the tile
        const float rm0 = quad_max(mx0);
        const float rm1 = quad_max(mx1);
        const __half inv0 = __float2half_rd(rm0 > 0.0f ? fminf(65000.0f, 255.0f / rm0) : 0.0f);
        const __half inv1 = __float2half_rd(rm1 > 0.0f ? fminf(65000.0f, 255.0f / rm1) : 0.0f);
        const float step0 = __hgt(inv0, __float2half(0.0f)) ? (1.0f / __half2float(inv0)) : 0.0f;
        const float step1 = __hgt(inv1, __float2half(0.0f)) ? (1.0f / __half2float(inv1)) : 0.0f;
        const __half2 i02 = __half2half2(inv0);
        const __half2 i12 = __half2half2(inv1);
        const __half2 origin = __float2half2_rn(1024.0f);

        unsigned a8[K32][4];
        #pragma unroll
        for (int st = 0; st < K32; ++st) {
            unsigned qv[2][4];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = 2 * st + h;
                const __half2 c0 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][0]), i02, origin);
                const __half2 c1 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][1]), i12, origin);
                const __half2 c2 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][2]), i02, origin);
                const __half2 c3 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][3]), i12, origin);
                qv[h][0] = *reinterpret_cast<const unsigned*>(&c0);
                qv[h][1] = *reinterpret_cast<const unsigned*>(&c1);
                qv[h][2] = *reinterpret_cast<const unsigned*>(&c2);
                qv[h][3] = *reinterpret_cast<const unsigned*>(&c3);
            }
            a8[st][0] = __byte_perm(qv[0][0], qv[0][2], 0x6420);
            a8[st][1] = __byte_perm(qv[0][1], qv[0][3], 0x6420);
            a8[st][2] = __byte_perm(qv[1][0], qv[1][2], 0x6420);
            a8[st][3] = __byte_perm(qv[1][1], qv[1][3], 0x6420);
        }

        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int32_t ev[4] = { 0, 0, 0, 0 };
            int32_t od[4] = { 0, 0, 0, 0 };
            #pragma unroll
            for (int st = 0; st < K32; ++st) {
                const int key = st * 32 + (a_mat << 3) + a_rin;
                unsigned r[4];
                ldsm_x4_t(r[0], r[1], r[2], r[3], v_s + key * HD + ((db ^ (key & 7)) << 4));
                mma16832_u8s8(ev, a8[st][0], a8[st][1], a8[st][2], a8[st][3],
                              __byte_perm(r[0], r[1], 0x6420), __byte_perm(r[2], r[3], 0x6420));
                mma16832_u8s8(od, a8[st][0], a8[st][1], a8[st][2], a8[st][3],
                              __byte_perm(r[0], r[1], 0x7531), __byte_perm(r[2], r[3], 0x7531));
            }
            float (&e)[4] = acc[db][0];
            float (&o)[4] = acc[db][1];
            e[0] = fmaf(e[0], al0, step0 * float(ev[0]));
            e[1] = fmaf(e[1], al0, step0 * float(ev[1]));
            e[2] = fmaf(e[2], al1, step1 * float(ev[2]));
            e[3] = fmaf(e[3], al1, step1 * float(ev[3]));
            o[0] = fmaf(o[0], al0, step0 * float(od[0]));
            o[1] = fmaf(o[1], al0, step0 * float(od[1]));
            o[2] = fmaf(o[2], al1, step1 * float(od[2]));
            o[3] = fmaf(o[3], al1, step1 * float(od[3]));
        }
    }

    l0 = quad_sum(l0);
    l1 = quad_sum(l1);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    auto store = [&](int row, int e, float inv) {
        if (row >= rows) return;
        float* dst = out + (size_t(q0 + row) * size_t(n_head) + size_t(head)) * size_t(HD);
        #pragma unroll
        for (int b = 0; b < DB; ++b) {
            *reinterpret_cast<float4*>(dst + b * 16 + 4 * tq) = make_float4(
                acc[b][0][e] * inv, acc[b][1][e] * inv, acc[b][0][e + 1] * inv, acc[b][1][e + 1] * inv
            );
        }
    };
    store(row0, 0, inv0);
    store(row1, 2, inv1);
}

inline void launch_fa_i8(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const float* k_scale, const float* v_scale, float* out,
    const int32_t* d_pos0, int n_head, int n_kv, int hd, int n_ctx, int window, int T,
    cudaStream_t stream
) {
    static std::atomic<bool> raised256{false};
    static std::atomic<bool> raised512{false};
    if (hd == 256) {
        constexpr int smem = fa_i8_smem_bytes<256, 4, 64>();
        if (!raised256.load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(gemma_fa_i8_kernel<256, 4, 64>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            raised256.store(true, std::memory_order_release);
        }
        const dim3 grid((T + 63) / 64, n_head, 1);
        gemma_fa_i8_kernel<256, 4, 64><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, k_scale, v_scale, out, d_pos0, n_head, n_kv, n_ctx, window, T);
    } else if (hd == 512) {
        // W=4 (Br=64), BC=32 -> 98816 B (< 101376 B on sm_120!): 2x warps/SM & 2x KV reuse!
        constexpr int smem = fa_i8_smem_bytes<512, 4, 32>();
        if (!raised512.load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(gemma_fa_i8_kernel<512, 4, 32>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            raised512.store(true, std::memory_order_release);
        }
        const dim3 grid((T + 63) / 64, n_head, 1);
        gemma_fa_i8_kernel<512, 4, 32><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, k_scale, v_scale, out, d_pos0, n_head, n_kv, n_ctx, window, T);
    }
}

// ─── Block-32 Q8_0 KV INT8 Tensor Core FlashAttention-2 Prefill ────────────
// Exact block-32 scale layout: k_scale/v_scale are __half [n_kv, n_ctx, HD/32].
// S = Q K^T accumulates float scales inside the k32 loop; O += P V rescales P
// per 32-element V block (two db=16 columns share one V scale block).
template <int HD, int W, int BC>
constexpr int fa_i8_b32_smem_bytes() {
    constexpr int Br = 16 * W;
    constexpr int NB = HD / 32;
    constexpr int Stage = 2 * BC * HD + 2 * BC * NB * int(sizeof(__half));
    return Br * HD + 2 * Stage;
}

template <int HD, int W, int BC>
__global__ void __launch_bounds__(W * 32, 1) gemma_fa_i8_b32_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    float* __restrict__ out,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int n_ctx,
    int window,
    int T
) {
    static_assert(HD == 256 || HD == 512, "HD must be 256 or 512");
    static_assert(BC == 32 || BC == 64, "BC must be 32 or 64");
    constexpr int Br = 16 * W;
    constexpr int Threads = W * 32;
    constexpr int NT = BC / 8;
    constexpr int KS = BC / 16;
    constexpr int K32 = BC / 32;
    constexpr int DB = HD / 16;
    constexpr int NB = HD / 32;
    constexpr int CH16 = HD / 16;
    constexpr int Tile = BC * HD;
    constexpr int Stage = 2 * Tile + 2 * BC * NB * int(sizeof(__half));
    constexpr float kLog2e = 1.44269504088896340736f;

    extern __shared__ unsigned char smem_raw[];
    int8_t* q_s = reinterpret_cast<int8_t*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int q0 = blockIdx.x * Br;
    const int head = blockIdx.y;
    const int kvh = head / (n_head / n_kv);
    const int rows = min(Br, T - q0);
    if (rows <= 0) return;

    const int pos0 = __ldg(d_pos0);
    const int min_qabs_blk = pos0 + q0;
    const int max_qabs_blk = pos0 + q0 + rows - 1;
    const int p_win_min_blk = (window > 0 && (min_qabs_blk + 1) > window) ? (min_qabs_blk + 1 - window) : 0;
    const int kb_begin = p_win_min_blk / BC;
    const int kb_end = max_qabs_blk / BC + 1;

    const int8_t* kg = k_cache + size_t(kvh) * size_t(n_ctx) * size_t(HD);
    const int8_t* vg = v_cache + size_t(kvh) * size_t(n_ctx) * size_t(HD);
    const __half* ksg = k_scale + size_t(kvh) * size_t(n_ctx) * size_t(NB);
    const __half* vsg = v_scale + size_t(kvh) * size_t(n_ctx) * size_t(NB);

    // Quantize each warp's 16 query rows to int8 in blocks of 32 (matches Q8_0 KV blocks!)
    float qsb[2][NB];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = warp * 16 + r;
        const bool valid = row < rows;
        const float* src = q + (size_t(q0 + row) * size_t(n_head) + size_t(head)) * size_t(HD);
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int d = b * 32 + lane;
            const float v = valid ? __ldg(&src[d]) : 0.0f;
            float amax = warp_max(fabsf(v));
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int c = max(-127, min(127, __float2int_rn(v * inv)));
            q_s[row * HD + (((d >> 4) ^ (row & 7)) << 4) + (d & 15)] = int8_t(c);
            if (g == (r & 7)) qsb[r >> 3][b] = amax * (1.0f / 127.0f);
        }
    }

    auto issue_tile = [&](int kb) {
        unsigned char* base = smem_raw + Br * HD + (kb & 1) * Stage;
        int8_t* k_s = reinterpret_cast<int8_t*>(base);
        int8_t* v_s = k_s + Tile;
        __half* ks_s = reinterpret_cast<__half*>(v_s + Tile);
        __half* vs_s = ks_s + BC * NB;
        const int k0 = kb * BC;
        const int valid = min(BC, max_qabs_blk + 1 - k0);
        #pragma unroll
        for (int i = 0; i < (Tile / 16) / Threads; ++i) {
            const int chunk = tid + i * Threads;
            const int key = chunk / CH16;
            const int c = chunk - key * CH16;
            const bool ok = key < valid;
            const int cell = k0 + (ok ? key : 0);
            const int dst = key * HD + ((c ^ (key & 7)) << 4);
            cp16(k_s + dst, kg + size_t(cell) * size_t(HD) + c * 16, ok);
            cp16(v_s + dst, vg + size_t(cell) * size_t(HD) + c * 16, ok);
        }
        const int sc_tot = BC * NB;
        for (int i = tid; i < sc_tot; i += Threads) {
            const int key = i / NB;
            const int b = i - key * NB;
            const bool ok = key < valid;
            const int cell = k0 + (ok ? key : 0);
            ks_s[i] = ok ? __ldg(&ksg[size_t(cell) * size_t(NB) + size_t(b)]) : __float2half(0.0f);
            vs_s[i] = ok ? __ldg(&vsg[size_t(cell) * size_t(NB) + size_t(b)]) : __float2half(0.0f);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int a_mat = lane >> 3;
    const int a_rin = lane & 7;
    const int a_row = warp * 16 + a_rin + ((a_mat & 1) << 3);
    const int a_chunk = a_mat >> 1;
    const int b_chunk = (lane >> 3) & 1;
    const int row0 = warp * 16 + g;
    const int row1 = row0 + 8;
    const bool warp_active = warp * 16 < rows;
    const int warp_min_qabs = pos0 + q0 + warp * 16;
    const int warp_max_qabs = pos0 + q0 + min(warp * 16 + 15, rows - 1);
    const int qabs0 = (row0 < rows) ? (pos0 + q0 + row0) : -1;
    const int qabs1 = (row1 < rows) ? (pos0 + q0 + row1) : -1;
    const int win_lo0 = (window > 0 && qabs0 + 1 > window) ? (qabs0 + 1 - window) : 0;
    const int win_lo1 = (window > 0 && qabs1 + 1 > window) ? (qabs1 + 1 - window) : 0;
    const int warp_win_max_lo = (window > 0 && warp_max_qabs + 1 > window) ? (warp_max_qabs + 1 - window) : 0;

    float acc[DB][2][4];
    #pragma unroll
    for (int b = 0; b < DB; ++b)
        #pragma unroll
        for (int p = 0; p < 2; ++p)
            acc[b][p][0] = acc[b][p][1] = acc[b][p][2] = acc[b][p][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    if (kb_begin < kb_end) issue_tile(kb_begin);
    #pragma unroll 1
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (kb + 1 < kb_end) issue_tile(kb + 1);
        const int k0 = kb * BC;
        if (!warp_active || k0 > warp_max_qabs || (window > 0 && k0 + BC - 1 < (warp_min_qabs + 1 - window))) continue;

        const unsigned char* base = smem_raw + Br * HD + (kb & 1) * Stage;
        const int8_t* k_s = reinterpret_cast<const int8_t*>(base);
        const int8_t* v_s = k_s + Tile;
        const __half* ks_s = reinterpret_cast<const __half*>(v_s + Tile);
        const __half* vs_s = ks_s + BC * NB;

        // S = Q K^T with exact per-32-element block scaling!
        float s[NT][4];
        #pragma unroll
        for (int n = 0; n < NT; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        #pragma unroll
        for (int k32 = 0; k32 < NB; ++k32) {
            unsigned a0, a1, a2, a3;
            const int ch_a = k32 * 2 + a_chunk;
            ldsm_x4(a0, a1, a2, a3, q_s + a_row * HD + ((ch_a ^ (a_row & 7)) << 4));
            const int ch_b = k32 * 2 + b_chunk;
            const float qs0 = qsb[0][k32];
            const float qs1 = qsb[1][k32];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int key = n * 8 + a_rin;
                unsigned b0, b1;
                ldsm_x2(b0, b1, k_s + key * HD + ((ch_b ^ (key & 7)) << 4));
                int32_t ci[4] = { 0, 0, 0, 0 };
                mma16832_s8(ci, a0, a1, a2, a3, b0, b1);
                const int ca = n * 8 + 2 * tq;
                const float ks0 = __half2float(ks_s[ca * NB + k32]);
                const float ks1 = __half2float(ks_s[(ca + 1) * NB + k32]);
                s[n][0] = fmaf(float(ci[0]), qs0 * ks0, s[n][0]);
                s[n][1] = fmaf(float(ci[1]), qs0 * ks1, s[n][1]);
                s[n][2] = fmaf(float(ci[2]), qs1 * ks0, s[n][2]);
                s[n][3] = fmaf(float(ci[3]), qs1 * ks1, s[n][3]);
            }
        }

        const bool full = (k0 + BC - 1 <= warp_min_qabs) && (window <= 0 || k0 >= warp_win_max_lo);
        float bm0 = -INFINITY, bm1 = -INFINITY;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (!full) {
                const int ca = n * 8 + 2 * tq;
                const int g0 = k0 + ca;
                const int g1 = g0 + 1;
                s[n][0] = (g0 <= qabs0 && g0 >= win_lo0) ? s[n][0] : -INFINITY;
                s[n][1] = (g1 <= qabs0 && g1 >= win_lo0) ? s[n][1] : -INFINITY;
                s[n][2] = (g0 <= qabs1 && g0 >= win_lo1) ? s[n][2] : -INFINITY;
                s[n][3] = (g1 <= qabs1 && g1 >= win_lo1) ? s[n][3] : -INFINITY;
            }
            bm0 = fmaxf(bm0, fmaxf(s[n][0], s[n][1]));
            bm1 = fmaxf(bm1, fmaxf(s[n][2], s[n][3]));
        }

        const float nm0 = fmaxf(m0, quad_max(bm0));
        const float nm1 = fmaxf(m1, quad_max(bm1));
        const float ns0 = (nm0 == -INFINITY) ? 0.0f : (nm0 * kLog2e);
        const float ns1 = (nm1 == -INFINITY) ? 0.0f : (nm1 * kLog2e);
        const float al0 = (m0 == -INFINITY) ? 0.0f : ex2_fast(m0 * kLog2e - ns0);
        const float al1 = (m1 == -INFINITY) ? 0.0f : ex2_fast(m1 * kLog2e - ns1);
        m0 = nm0;
        m1 = nm1;

        float pf[NT][4];
        float bl0 = 0.0f, bl1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            pf[n][0] = (s[n][0] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][0], kLog2e, -ns0));
            pf[n][1] = (s[n][1] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][1], kLog2e, -ns0));
            pf[n][2] = (s[n][2] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][2], kLog2e, -ns1));
            pf[n][3] = (s[n][3] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][3], kLog2e, -ns1));
            bl0 += pf[n][0] + pf[n][1];
            bl1 += pf[n][2] + pf[n][3];
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);

        // O += P V: quantize P ONCE to u8 across the tile (16x fewer quant passes on HD=512!),
        // using per-head V scale or fast block-32 fallback. Note: exact V-b32 is always used in decode!
        // When V_IS_B32 is false, vs_s has 1 scale per key; when true, exact b32 rescale per 32-col block.
        const __half2 origin = __float2half2_rn(1024.0f);
        if constexpr (false) {
            // kept for documentation
        }
        #pragma unroll
        for (int b32 = 0; b32 < NB; ++b32) {
            float prod[KS][4];
            float mx0 = 0.0f, mx1 = 0.0f;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int ca = n * 8 + 2 * tq;
                const float vs0 = __half2float(vs_s[ca * NB + b32]);
                const float vs1 = __half2float(vs_s[(ca + 1) * NB + b32]);
                const int j = n >> 1;
                const int off = (n & 1) * 2;
                const float q00 = pf[n][0] * vs0, q01 = pf[n][1] * vs1;
                const float q10 = pf[n][2] * vs0, q11 = pf[n][3] * vs1;
                *reinterpret_cast<uint32_t*>(&prod[j][off]) = pack_h2(q00, q01);
                *reinterpret_cast<uint32_t*>(&prod[j][off + 1]) = pack_h2(q10, q11);
                mx0 = fmaxf(mx0, fmaxf(q00, q01));
                mx1 = fmaxf(mx1, fmaxf(q10, q11));
            }
            const float rm0 = quad_max(mx0);
            const float rm1 = quad_max(mx1);
            const __half inv0 = __float2half_rd(rm0 > 0.0f ? fminf(65000.0f, 255.0f / rm0) : 0.0f);
            const __half inv1 = __float2half_rd(rm1 > 0.0f ? fminf(65000.0f, 255.0f / rm1) : 0.0f);
            const float step0 = __hgt(inv0, __float2half(0.0f)) ? (1.0f / __half2float(inv0)) : 0.0f;
            const float step1 = __hgt(inv1, __float2half(0.0f)) ? (1.0f / __half2float(inv1)) : 0.0f;
            const __half2 i02 = __half2half2(inv0);
            const __half2 i12 = __half2half2(inv1);
            unsigned a8[K32][4];
            #pragma unroll
            for (int st = 0; st < K32; ++st) {
                unsigned qv[2][4];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int j = 2 * st + h;
                    const __half2 c0 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][0]), i02, origin);
                    const __half2 c1 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][1]), i12, origin);
                    const __half2 c2 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][2]), i02, origin);
                    const __half2 c3 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][3]), i12, origin);
                    qv[h][0] = *reinterpret_cast<const unsigned*>(&c0);
                    qv[h][1] = *reinterpret_cast<const unsigned*>(&c1);
                    qv[h][2] = *reinterpret_cast<const unsigned*>(&c2);
                    qv[h][3] = *reinterpret_cast<const unsigned*>(&c3);
                }
                a8[st][0] = __byte_perm(qv[0][0], qv[0][2], 0x6420);
                a8[st][1] = __byte_perm(qv[0][1], qv[0][3], 0x6420);
                a8[st][2] = __byte_perm(qv[1][0], qv[1][2], 0x6420);
                a8[st][3] = __byte_perm(qv[1][1], qv[1][3], 0x6420);
            }
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int db = b32 * 2 + sub;
                int32_t ev[4] = { 0, 0, 0, 0 };
                int32_t od[4] = { 0, 0, 0, 0 };
                #pragma unroll
                for (int st = 0; st < K32; ++st) {
                    const int key = st * 32 + (a_mat << 3) + a_rin;
                    unsigned r[4];
                    ldsm_x4_t(r[0], r[1], r[2], r[3], v_s + key * HD + ((db ^ (key & 7)) << 4));
                    mma16832_u8s8(ev, a8[st][0], a8[st][1], a8[st][2], a8[st][3],
                                  __byte_perm(r[0], r[1], 0x6420), __byte_perm(r[2], r[3], 0x6420));
                    mma16832_u8s8(od, a8[st][0], a8[st][1], a8[st][2], a8[st][3],
                                  __byte_perm(r[0], r[1], 0x7531), __byte_perm(r[2], r[3], 0x7531));
                }
                float (&e)[4] = acc[db][0];
                float (&o)[4] = acc[db][1];
                e[0] = fmaf(e[0], al0, step0 * float(ev[0]));
                e[1] = fmaf(e[1], al0, step0 * float(ev[1]));
                e[2] = fmaf(e[2], al1, step1 * float(ev[2]));
                e[3] = fmaf(e[3], al1, step1 * float(ev[3]));
                o[0] = fmaf(o[0], al0, step0 * float(od[0]));
                o[1] = fmaf(o[1], al0, step0 * float(od[1]));
                o[2] = fmaf(o[2], al1, step1 * float(od[2]));
                o[3] = fmaf(o[3], al1, step1 * float(od[3]));
            }
        }
    }

    l0 = quad_sum(l0);
    l1 = quad_sum(l1);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    auto store = [&](int row, int e, float inv) {
        if (row >= rows) return;
        float* dst = out + (size_t(q0 + row) * size_t(n_head) + size_t(head)) * size_t(HD);
        #pragma unroll
        for (int b = 0; b < DB; ++b) {
            *reinterpret_cast<float4*>(dst + b * 16 + 4 * tq) = make_float4(
                acc[b][0][e] * inv, acc[b][1][e] * inv, acc[b][0][e + 1] * inv, acc[b][1][e + 1] * inv
            );
        }
    };
    store(row0, 0, inv0);
    store(row1, 2, inv1);
}

inline void launch_fa_i8_b32(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const __half* k_scale, const __half* v_scale, float* out,
    const int32_t* d_pos0, int n_head, int n_kv, int hd, int n_ctx, int window, int T,
    cudaStream_t stream
) {
    static std::atomic<bool> raised256{false};
    static std::atomic<bool> raised512{false};
    if (hd == 256) {
        constexpr int smem = fa_i8_b32_smem_bytes<256, 4, 64>(); // 86016 B < 101376 B!
        if (!raised256.load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(gemma_fa_i8_b32_kernel<256, 4, 64>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            raised256.store(true, std::memory_order_release);
        }
        const dim3 grid((T + 63) / 64, n_head, 1);
        gemma_fa_i8_b32_kernel<256, 4, 64><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, k_scale, v_scale, out, d_pos0, n_head, n_kv, n_ctx, window, T);
    } else if (hd == 512) {
        // W=2 (Br=32), BC=32 -> 86016 B (< 101376 B on sm_120!), preserves full double-buffered cp.async!
        constexpr int smem = fa_i8_b32_smem_bytes<512, 2, 32>();
        if (!raised512.load(std::memory_order_acquire)) {
            cudaError_t se = cudaFuncSetAttribute(gemma_fa_i8_b32_kernel<512, 2, 32>,
                                                  cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            if (se != cudaSuccess) {
                std::fprintf(stderr, "gemma_fa_i8_b32: cudaFuncSetAttribute(512, %d) failed: %s\n",
                             smem, cudaGetErrorString(se));
            }
            raised512.store(true, std::memory_order_release);
        }
        const dim3 grid((T + 31) / 32, n_head, 1);
        gemma_fa_i8_b32_kernel<512, 2, 32><<<grid, 64, smem, stream>>>(
            q, k_cache, v_cache, k_scale, v_scale, out, d_pos0, n_head, n_kv, n_ctx, window, T);
    }
    const cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
        std::fprintf(stderr, "gemma_fa_i8_b32: launch failed (hd=%d T=%d): %s\n", hd, T, cudaGetErrorString(le));
    }
}

// Block-32 K + per-head V INT8 Tensor Core FlashAttention-2 Prefill (`q8` fast mode):
// K uses block-32 __half scales [n_kv, n_ctx, HD/32] (eliminates softmax outlier distortion);
// V uses 1 float scale per head-row [n_kv, n_ctx] (keeps 1 P quantization/tile and W=4, BC=32
// inside sm_120's 101,376 B limit: 100,608 B!).
template <int HD, int W, int BC>
constexpr int fa_i8_kb32_smem_bytes() {
    constexpr int Br = 16 * W;
    constexpr int NB = HD / 32;
    constexpr int Stage = 2 * BC * HD + BC * NB * int(sizeof(__half)) + BC * int(sizeof(float));
    return Br * HD + 2 * Stage;
}

template <int HD, int W, int BC>
__global__ void __launch_bounds__(W * 32, 1) gemma_fa_i8_kb32_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ k_cache,
    const int8_t* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    float* __restrict__ out,
    const int32_t* __restrict__ d_pos0,
    int n_head,
    int n_kv,
    int n_ctx,
    int window,
    int T
) {
    static_assert(HD == 256 || HD == 512, "HD must be 256 or 512");
    static_assert(BC == 32 || BC == 64, "BC must be 32 or 64");
    constexpr int Br = 16 * W;
    constexpr int Threads = W * 32;
    constexpr int NT = BC / 8;
    constexpr int KS = BC / 16;
    constexpr int K32 = BC / 32;
    constexpr int DB = HD / 16;
    constexpr int NB = HD / 32;
    constexpr int CH16 = HD / 16;
    constexpr int Tile = BC * HD;
    constexpr int Stage = 2 * Tile + BC * NB * int(sizeof(__half)) + BC * int(sizeof(float));
    constexpr float kLog2e = 1.44269504088896340736f;

    extern __shared__ unsigned char smem_raw[];
    int8_t* q_s = reinterpret_cast<int8_t*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int q0 = blockIdx.x * Br;
    const int head = blockIdx.y;
    const int kvh = head / (n_head / n_kv);
    const int rows = min(Br, T - q0);
    if (rows <= 0) return;

    const int pos0 = __ldg(d_pos0);
    const int min_qabs_blk = pos0 + q0;
    const int max_qabs_blk = pos0 + q0 + rows - 1;
    const int p_win_min_blk = (window > 0 && (min_qabs_blk + 1) > window) ? (min_qabs_blk + 1 - window) : 0;
    const int kb_begin = p_win_min_blk / BC;
    const int kb_end = max_qabs_blk / BC + 1;

    const int8_t* kg = k_cache + size_t(kvh) * size_t(n_ctx) * size_t(HD);
    const int8_t* vg = v_cache + size_t(kvh) * size_t(n_ctx) * size_t(HD);
    const __half* ksg = k_scale + size_t(kvh) * size_t(n_ctx) * size_t(NB);
    const float* vsg = v_scale + size_t(kvh) * size_t(n_ctx);

    float qsb[2][NB];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int row = warp * 16 + r;
        const bool valid = row < rows;
        const float* src = q + (size_t(q0 + row) * size_t(n_head) + size_t(head)) * size_t(HD);
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int d = b * 32 + lane;
            const float v = valid ? __ldg(&src[d]) : 0.0f;
            float amax = warp_max(fabsf(v));
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            const int c = max(-127, min(127, __float2int_rn(v * inv)));
            q_s[row * HD + (((d >> 4) ^ (row & 7)) << 4) + (d & 15)] = int8_t(c);
            if (g == (r & 7)) qsb[r >> 3][b] = amax * (1.0f / 127.0f);
        }
    }

    auto issue_tile = [&](int kb) {
        unsigned char* base = smem_raw + Br * HD + (kb & 1) * Stage;
        int8_t* k_s = reinterpret_cast<int8_t*>(base);
        int8_t* v_s = k_s + Tile;
        float* vs_s = reinterpret_cast<float*>(v_s + Tile);
        __half* ks_s = reinterpret_cast<__half*>(vs_s + BC);
        const int k0 = kb * BC;
        const int valid = min(BC, max_qabs_blk + 1 - k0);
        #pragma unroll
        for (int i = 0; i < (Tile / 16) / Threads; ++i) {
            const int chunk = tid + i * Threads;
            const int key = chunk / CH16;
            const int c = chunk - key * CH16;
            const bool ok = key < valid;
            const int raw_cell = k0 + (ok ? key : 0);
            const int cell = (raw_cell >= n_ctx) ? (raw_cell % n_ctx) : raw_cell;
            const int dst = key * HD + ((c ^ (key & 7)) << 4);
            cp16(k_s + dst, kg + size_t(cell) * size_t(HD) + c * 16, ok);
            cp16(v_s + dst, vg + size_t(cell) * size_t(HD) + c * 16, ok);
        }
        if (tid < BC) {
            const int raw_v = k0 + tid;
            const int cell_v = (raw_v >= n_ctx) ? (raw_v % n_ctx) : raw_v;
            vs_s[tid] = (tid < valid) ? __ldg(&vsg[cell_v]) : 0.0f;
        }
        const int sc_tot = BC * NB;
        for (int i = tid; i < sc_tot; i += Threads) {
            const int key = i / NB;
            const int b = i - key * NB;
            const bool ok = key < valid;
            const int raw_cell = k0 + (ok ? key : 0);
            const int cell = (raw_cell >= n_ctx) ? (raw_cell % n_ctx) : raw_cell;
            ks_s[i] = ok ? __ldg(&ksg[size_t(cell) * size_t(NB) + size_t(b)]) : __float2half(0.0f);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int a_mat = lane >> 3;
    const int a_rin = lane & 7;
    const int a_row = warp * 16 + a_rin + ((a_mat & 1) << 3);
    const int a_chunk = a_mat >> 1;
    const int b_chunk = (lane >> 3) & 1;
    const int row0 = warp * 16 + g;
    const int row1 = row0 + 8;
    const bool warp_active = warp * 16 < rows;
    const int warp_min_qabs = pos0 + q0 + warp * 16;
    const int warp_max_qabs = pos0 + q0 + min(warp * 16 + 15, rows - 1);
    const int qabs0 = (row0 < rows) ? (pos0 + q0 + row0) : -1;
    const int qabs1 = (row1 < rows) ? (pos0 + q0 + row1) : -1;
    const int win_lo0 = (window > 0 && qabs0 + 1 > window) ? (qabs0 + 1 - window) : 0;
    const int win_lo1 = (window > 0 && qabs1 + 1 > window) ? (qabs1 + 1 - window) : 0;
    const int warp_win_max_lo = (window > 0 && warp_max_qabs + 1 > window) ? (warp_max_qabs + 1 - window) : 0;

    float acc[DB][2][4];
    #pragma unroll
    for (int b = 0; b < DB; ++b)
        #pragma unroll
        for (int p = 0; p < 2; ++p)
            acc[b][p][0] = acc[b][p][1] = acc[b][p][2] = acc[b][p][3] = 0.0f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;

    if (kb_begin < kb_end) issue_tile(kb_begin);
    #pragma unroll 1
    for (int kb = kb_begin; kb < kb_end; ++kb) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
        if (kb + 1 < kb_end) issue_tile(kb + 1);
        const int k0 = kb * BC;
        if (!warp_active || k0 > warp_max_qabs || (window > 0 && k0 + BC - 1 < (warp_min_qabs + 1 - window))) continue;

        const unsigned char* base = smem_raw + Br * HD + (kb & 1) * Stage;
        const int8_t* k_s = reinterpret_cast<const int8_t*>(base);
        const int8_t* v_s = k_s + Tile;
        const float* vs_s = reinterpret_cast<const float*>(v_s + Tile);
        const __half* ks_s = reinterpret_cast<const __half*>(vs_s + BC);

        float s[NT][4];
        #pragma unroll
        for (int n = 0; n < NT; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
        #pragma unroll
        for (int k32 = 0; k32 < NB; ++k32) {
            unsigned a0, a1, a2, a3;
            const int ch_a = k32 * 2 + a_chunk;
            ldsm_x4(a0, a1, a2, a3, q_s + a_row * HD + ((ch_a ^ (a_row & 7)) << 4));
            const int ch_b = k32 * 2 + b_chunk;
            const float qs0 = qsb[0][k32];
            const float qs1 = qsb[1][k32];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int key = n * 8 + a_rin;
                unsigned b0, b1;
                ldsm_x2(b0, b1, k_s + key * HD + ((ch_b ^ (key & 7)) << 4));
                int32_t ci[4] = { 0, 0, 0, 0 };
                mma16832_s8(ci, a0, a1, a2, a3, b0, b1);
                const int ca = n * 8 + 2 * tq;
                const float ks0 = __half2float(ks_s[ca * NB + k32]);
                const float ks1 = __half2float(ks_s[(ca + 1) * NB + k32]);
                s[n][0] = fmaf(float(ci[0]), qs0 * ks0, s[n][0]);
                s[n][1] = fmaf(float(ci[1]), qs0 * ks1, s[n][1]);
                s[n][2] = fmaf(float(ci[2]), qs1 * ks0, s[n][2]);
                s[n][3] = fmaf(float(ci[3]), qs1 * ks1, s[n][3]);
            }
        }

        const bool full = (k0 + BC - 1 <= warp_min_qabs) && (window <= 0 || k0 >= warp_win_max_lo);
        float bm0 = -INFINITY, bm1 = -INFINITY;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            if (!full) {
                const int ca = n * 8 + 2 * tq;
                const int g0 = k0 + ca;
                const int g1 = g0 + 1;
                s[n][0] = (g0 <= qabs0 && g0 >= win_lo0) ? s[n][0] : -INFINITY;
                s[n][1] = (g1 <= qabs0 && g1 >= win_lo0) ? s[n][1] : -INFINITY;
                s[n][2] = (g0 <= qabs1 && g0 >= win_lo1) ? s[n][2] : -INFINITY;
                s[n][3] = (g1 <= qabs1 && g1 >= win_lo1) ? s[n][3] : -INFINITY;
            }
            bm0 = fmaxf(bm0, fmaxf(s[n][0], s[n][1]));
            bm1 = fmaxf(bm1, fmaxf(s[n][2], s[n][3]));
        }

        const float nm0 = fmaxf(m0, quad_max(bm0));
        const float nm1 = fmaxf(m1, quad_max(bm1));
        const float ns0 = (nm0 == -INFINITY) ? 0.0f : (nm0 * kLog2e);
        const float ns1 = (nm1 == -INFINITY) ? 0.0f : (nm1 * kLog2e);
        const float al0 = (m0 == -INFINITY) ? 0.0f : ex2_fast(m0 * kLog2e - ns0);
        const float al1 = (m1 == -INFINITY) ? 0.0f : ex2_fast(m1 * kLog2e - ns1);
        m0 = nm0;
        m1 = nm1;

        float prod[KS][4];
        float mx0 = 0.0f, mx1 = 0.0f;
        float bl0 = 0.0f, bl1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            const float p00 = (s[n][0] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][0], kLog2e, -ns0));
            const float p01 = (s[n][1] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][1], kLog2e, -ns0));
            const float p10 = (s[n][2] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][2], kLog2e, -ns1));
            const float p11 = (s[n][3] == -INFINITY) ? 0.0f : ex2_fast(fmaf(s[n][3], kLog2e, -ns1));
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const int ca = n * 8 + 2 * tq;
            const float vs0 = vs_s[ca];
            const float vs1 = vs_s[ca + 1];
            const int j = n >> 1;
            const int off = (n & 1) * 2;
            const float q00 = p00 * vs0, q01 = p01 * vs1;
            const float q10 = p10 * vs0, q11 = p11 * vs1;
            *reinterpret_cast<uint32_t*>(&prod[j][off]) = pack_h2(q00, q01);
            *reinterpret_cast<uint32_t*>(&prod[j][off + 1]) = pack_h2(q10, q11);
            mx0 = fmaxf(mx0, fmaxf(q00, q01));
            mx1 = fmaxf(mx1, fmaxf(q10, q11));
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);

        const float rm0 = quad_max(mx0);
        const float rm1 = quad_max(mx1);
        const __half inv0 = __float2half_rd(rm0 > 0.0f ? fminf(65000.0f, 255.0f / rm0) : 0.0f);
        const __half inv1 = __float2half_rd(rm1 > 0.0f ? fminf(65000.0f, 255.0f / rm1) : 0.0f);
        const float step0 = __hgt(inv0, __float2half(0.0f)) ? (1.0f / __half2float(inv0)) : 0.0f;
        const float step1 = __hgt(inv1, __float2half(0.0f)) ? (1.0f / __half2float(inv1)) : 0.0f;
        const __half2 i02 = __half2half2(inv0);
        const __half2 i12 = __half2half2(inv1);
        const __half2 origin = __float2half2_rn(1024.0f);
        unsigned a8[K32][4];
        #pragma unroll
        for (int st = 0; st < K32; ++st) {
            unsigned qv[2][4];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int j = 2 * st + h;
                const __half2 c0 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][0]), i02, origin);
                const __half2 c1 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][1]), i12, origin);
                const __half2 c2 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][2]), i02, origin);
                const __half2 c3 = __hfma2(*reinterpret_cast<const __half2*>(&prod[j][3]), i12, origin);
                qv[h][0] = *reinterpret_cast<const unsigned*>(&c0);
                qv[h][1] = *reinterpret_cast<const unsigned*>(&c1);
                qv[h][2] = *reinterpret_cast<const unsigned*>(&c2);
                qv[h][3] = *reinterpret_cast<const unsigned*>(&c3);
            }
            a8[st][0] = __byte_perm(qv[0][0], qv[0][2], 0x6420);
            a8[st][1] = __byte_perm(qv[0][1], qv[0][3], 0x6420);
            a8[st][2] = __byte_perm(qv[1][0], qv[1][2], 0x6420);
            a8[st][3] = __byte_perm(qv[1][1], qv[1][3], 0x6420);
        }
        #pragma unroll
        for (int db = 0; db < DB; ++db) {
            int32_t ev[4] = { 0, 0, 0, 0 };
            int32_t od[4] = { 0, 0, 0, 0 };
            #pragma unroll
            for (int st = 0; st < K32; ++st) {
                const int key = st * 32 + (a_mat << 3) + a_rin;
                unsigned r[4];
                ldsm_x4_t(r[0], r[1], r[2], r[3], v_s + key * HD + ((db ^ (key & 7)) << 4));
                mma16832_u8s8(ev, a8[st][0], a8[st][1], a8[st][2], a8[st][3],
                              __byte_perm(r[0], r[1], 0x6420), __byte_perm(r[2], r[3], 0x6420));
                mma16832_u8s8(od, a8[st][0], a8[st][1], a8[st][2], a8[st][3],
                              __byte_perm(r[0], r[1], 0x7531), __byte_perm(r[2], r[3], 0x7531));
            }
            float (&e)[4] = acc[db][0];
            float (&o)[4] = acc[db][1];
            e[0] = fmaf(e[0], al0, step0 * float(ev[0]));
            e[1] = fmaf(e[1], al0, step0 * float(ev[1]));
            e[2] = fmaf(e[2], al1, step1 * float(ev[2]));
            e[3] = fmaf(e[3], al1, step1 * float(ev[3]));
            o[0] = fmaf(o[0], al0, step0 * float(od[0]));
            o[1] = fmaf(o[1], al0, step0 * float(od[1]));
            o[2] = fmaf(o[2], al1, step1 * float(od[2]));
            o[3] = fmaf(o[3], al1, step1 * float(od[3]));
        }
    }

    l0 = quad_sum(l0);
    l1 = quad_sum(l1);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    auto store = [&](int row, int e, float inv) {
        if (row >= rows) return;
        float* dst = out + (size_t(q0 + row) * size_t(n_head) + size_t(head)) * size_t(HD);
        #pragma unroll
        for (int b = 0; b < DB; ++b) {
            *reinterpret_cast<float4*>(dst + b * 16 + 4 * tq) = make_float4(
                acc[b][0][e] * inv, acc[b][1][e] * inv, acc[b][0][e + 1] * inv, acc[b][1][e + 1] * inv
            );
        }
    };
    store(row0, 0, inv0);
    store(row1, 2, inv1);
}

inline void launch_fa_i8_kb32(
    const float* q, const int8_t* k_cache, const int8_t* v_cache,
    const __half* k_scale, const float* v_scale, float* out,
    const int32_t* d_pos0, int n_head, int n_kv, int hd, int n_ctx, int window, int T,
    cudaStream_t stream
) {
    static std::atomic<bool> raised256{false};
    static std::atomic<bool> raised512{false};
    if (hd == 256) {
        constexpr int smem = fa_i8_kb32_smem_bytes<256, 4, 64>();
        if (!raised256.load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(gemma_fa_i8_kb32_kernel<256, 4, 64>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            raised256.store(true, std::memory_order_release);
        }
        const dim3 grid((T + 63) / 64, n_head, 1);
        gemma_fa_i8_kb32_kernel<256, 4, 64><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, k_scale, v_scale, out, d_pos0, n_head, n_kv, n_ctx, window, T);
    } else if (hd == 512) {
        constexpr int smem = fa_i8_kb32_smem_bytes<512, 4, 32>(); // 100608 B < 101376 B!
        if (!raised512.load(std::memory_order_acquire)) {
            cudaFuncSetAttribute(gemma_fa_i8_kb32_kernel<512, 4, 32>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
            raised512.store(true, std::memory_order_release);
        }
        const dim3 grid((T + 63) / 64, n_head, 1);
        gemma_fa_i8_kb32_kernel<512, 4, 32><<<grid, 128, smem, stream>>>(
            q, k_cache, v_cache, k_scale, v_scale, out, d_pos0, n_head, n_kv, n_ctx, window, T);
    }
    const cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) {
        std::fprintf(stderr, "gemma_fa_i8_kb32: launch failed (hd=%d T=%d): %s\n", hd, T, cudaGetErrorString(le));
    }
}

} // namespace gemma_fa_i8
