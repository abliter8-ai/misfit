// SPDX-License-Identifier: MIT OR Apache-2.0
// Native ROCm HIP sparse NoPE MQA + exact int8 Lightning Indexer for AMD RDNA 3.5 (gfx1151, Wave32, 0 spills).
// Preserves MISFIT's KvFmt::I8 KV/indexer cache layout, exact i32 indexer dot products, IEEE total_cmp +
// chronological top-k tie-breaking, and CPU-owned NMST0001 mark/rollback semantics via incremental device mirrors.
// Radix top-k selection and interleaved INT8 WMMA query layout ideas adapted from Apache-2.0 Crucible (6e01f7e6);
// see THIRD-PARTY-NOTICES.md.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

extern "C" int misfit_fitq2_hip_get_dev_id();

namespace {

constexpr int kMqaHeadDim = 256;
constexpr int kMqaIdxDim = 128;
constexpr int kMqaIdxHeads = 4;
constexpr int kMqaMaxHeads = 16;
constexpr int kMqaMaxSplits = 64;
constexpr size_t kMqaMaxScoreFloats = 16u * 1024u * 1024u; // 64 MiB cap via query chunking
constexpr size_t kMqaMaxPinnedBytes = 128u * 1024u * 1024u;
constexpr int kMqaMaxStageRows = 2048;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
using MqaI32x4 = int32_t __attribute__((ext_vector_type(4)));
using MqaI32x8 = int32_t __attribute__((ext_vector_type(8)));
#endif

struct alignas(16) MqaKvRowRaw {
    int8_t k[kMqaHeadDim];
    int8_t v[kMqaHeadDim];
    int8_t ik[kMqaIdxDim];
    float ks;
    float vs;
    float iks;
    uint32_t pad;
};
static_assert(sizeof(MqaKvRowRaw) == 656, "MqaKvRowRaw size mismatch");

struct MqaHipCache {
    int32_t cap = 0;
    size_t alloc_bytes = 0;
    uint8_t* d_blob = nullptr;
    int8_t* d_k = nullptr;
    int8_t* d_v = nullptr;
    float* d_ks = nullptr;
    float* d_vs = nullptr;
    int8_t* d_ik = nullptr;
    float* d_iks = nullptr;
};

struct MqaHipScratch {
    std::mutex mu;
    hipStream_t stream = nullptr;
    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_stop = nullptr;
    int uma_checked = 0;
    bool use_uma = false;

    MqaKvRowRaw* h_kv = nullptr;
    MqaKvRowRaw* h_kv_dev = nullptr;
    size_t h_kv_cap = 0;
    MqaKvRowRaw* d_kv = nullptr;
    size_t d_kv_cap = 0;

    float* h_q = nullptr;
    float* h_q_dev = nullptr;
    size_t h_q_cap = 0;
    float* d_q = nullptr;
    size_t d_q_cap = 0;

    int8_t* h_qi8 = nullptr;
    int8_t* h_qi8_dev = nullptr;
    size_t h_qi8_cap = 0;
    int8_t* d_qi8 = nullptr;
    size_t d_qi8_cap = 0;

    float* h_qwt = nullptr;
    float* h_qwt_dev = nullptr;
    size_t h_qwt_cap = 0;
    float* d_qwt = nullptr;
    size_t d_qwt_cap = 0;

    float* h_att = nullptr;
    float* h_att_dev = nullptr;
    size_t h_att_cap = 0;
    float* d_att = nullptr;
    size_t d_att_cap = 0;

    float* d_scores = nullptr;
    size_t scores_cap = 0;
    int32_t* d_sel_ids = nullptr;
    size_t sel_ids_cap = 0;
    float* d_part_acc = nullptr;
    size_t part_acc_cap = 0;
    float* d_part_ms = nullptr;
    size_t part_ms_cap = 0;
};

MqaHipScratch g_mqa;

inline void m_set_dev() {
    const int dev = misfit_fitq2_hip_get_dev_id();
    if (dev >= 0) (void)hipSetDevice(dev);
}

void m_write_err(char* buf, int cap, const char* msg) {
    if (buf && cap > 0) std::snprintf(buf, static_cast<size_t>(cap), "%s", msg ? msg : "unknown MQA HIP error");
}

void m_write_hip_err(char* buf, int cap, const char* prefix, hipError_t st) {
    if (buf && cap > 0) std::snprintf(buf, static_cast<size_t>(cap), "%s: %s (%d)", prefix, hipGetErrorString(st), static_cast<int>(st));
}

bool m_ensure_stream(char* err_buf, int err_cap) {
    if (g_mqa.stream) return true;
    hipError_t st = hipStreamCreateWithFlags(&g_mqa.stream, hipStreamNonBlocking);
    if (st != hipSuccess) { m_write_hip_err(err_buf, err_cap, "mqa hipStreamCreate failed", st); return false; }
    return true;
}

bool m_ensure_events() {
    if (g_mqa.ev_start && g_mqa.ev_stop) return true;
    if (!g_mqa.ev_start && hipEventCreate(&g_mqa.ev_start) != hipSuccess) { g_mqa.ev_start = nullptr; return false; }
    if (!g_mqa.ev_stop && hipEventCreate(&g_mqa.ev_stop) != hipSuccess) { g_mqa.ev_stop = nullptr; return false; }
    return true;
}

bool m_uma_enabled() {
    if (g_mqa.uma_checked) return g_mqa.use_uma;
    g_mqa.uma_checked = 1;
    const char* env_m = std::getenv("MISFIT_HIP_UMA");
    const char* env_t = std::getenv("TORC_HIP_UMA");
    if ((env_m && env_m[0] == '0') || (env_t && env_t[0] == '0')) {
        g_mqa.use_uma = false;
        return false;
    }
    const int dev = misfit_fitq2_hip_get_dev_id();
    int is_apu = 0;
    if (dev >= 0 && hipDeviceGetAttribute(&is_apu, hipDeviceAttributeIntegrated, dev) == hipSuccess) {
        g_mqa.use_uma = (is_apu != 0);
    } else {
        g_mqa.use_uma = false;
    }
    return g_mqa.use_uma;
}

template <typename T>
bool m_ensure_buf(T** ptr, size_t* cap, size_t need, char* err_buf, int err_cap) {
    if (need <= *cap) return true;
    if (*ptr) { (void)hipFree(*ptr); *ptr = nullptr; *cap = 0; }
    const size_t alloc_n = (need < 1024) ? 1024 : (need + need / 2);
    hipError_t st = hipMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T));
    if (st != hipSuccess) { m_write_hip_err(err_buf, err_cap, "mqa hipMalloc failed", st); return false; }
    *cap = alloc_n;
    return true;
}

template <typename T>
bool m_ensure_pinned(T** ptr, T** dev_ptr, size_t* cap, size_t need, bool want_mapped) {
    if (need * sizeof(T) > kMqaMaxPinnedBytes) return false;
    if (need <= *cap && (!want_mapped || *dev_ptr != nullptr)) return true;
    if (*ptr) { (void)hipHostFree(*ptr); *ptr = nullptr; *dev_ptr = nullptr; *cap = 0; }
    size_t alloc_n = (need < 1024) ? 1024 : (need + need / 2);
    if (alloc_n * sizeof(T) > kMqaMaxPinnedBytes) alloc_n = kMqaMaxPinnedBytes / sizeof(T);
    if (alloc_n < need) return false;
    hipError_t st = hipErrorUnknown;
    if (want_mapped) {
        st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocMapped | hipHostMallocNonCoherent);
        if (st != hipSuccess) {
            st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocNonCoherent);
        }
        if (st != hipSuccess) {
            st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocMapped);
        }
        if (st == hipSuccess) {
            if (hipHostGetDevicePointer(reinterpret_cast<void**>(dev_ptr), *ptr, 0) != hipSuccess) {
                (void)hipHostFree(*ptr);
                *ptr = nullptr;
                *dev_ptr = nullptr;
                return false;
            }
        }
    } else {
        st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocDefault);
    }
    if (st != hipSuccess) {
        *ptr = nullptr; *dev_ptr = nullptr; *cap = 0;
        return false;
    }
    *cap = alloc_n;
    return true;
}

__device__ __forceinline__ float mqa_wave_max(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        x = fmaxf(x, __shfl_xor(x, d, 32));
    }
    return x;
}

__device__ __forceinline__ float mqa_wave_sum(float x) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        x += __shfl_xor(x, d, 32);
    }
    return x;
}

// IEEE f32::total_cmp ascending unsigned key (+0.0 > -0.0, NaN -> 0 excluded).
__device__ __forceinline__ uint32_t mqa_score_key(float score) {
    const uint32_t bits = __float_as_uint(score);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0u;
    const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return (ord == 0u) ? 1u : ord;
}

__device__ __forceinline__ unsigned mqa_exclusive_scan(unsigned x, unsigned* tails, unsigned& total) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wave = threadIdx.x >> 5;
    unsigned prefix = x;
#pragma unroll
    for (unsigned d = 1u; d < 32u; d <<= 1) {
        const unsigned v = __shfl_up(prefix, d, 32);
        if (lane >= d) prefix += v;
    }
    if (lane == 31u) tails[wave] = prefix;
    __syncthreads();
    total = 0u;
#pragma unroll
    for (unsigned w = 0u; w < 8u; ++w) {
        if (w < wave) prefix += tails[w];
        total += tails[w];
    }
    __syncthreads();
    return prefix - x;
}

// Scatter staged incremental KV + indexer rows into the device mirror in one launch.
__global__ void __launch_bounds__(256) mqa_upload_kv_kernel(
    const MqaKvRowRaw* __restrict__ stage,
    int8_t* __restrict__ d_k,
    int8_t* __restrict__ d_v,
    float* __restrict__ d_ks,
    float* __restrict__ d_vs,
    int8_t* __restrict__ d_ik,
    float* __restrict__ d_iks,
    int sync_lo) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    const size_t pos = static_cast<size_t>(sync_lo + b);
    const MqaKvRowRaw& row = stage[b];
    if (t < 64) {
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(row.k + t * 4);
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(row.v + t * 4);
        *reinterpret_cast<uint32_t*>(d_k + pos * kMqaHeadDim + t * 4) = kw;
        *reinterpret_cast<uint32_t*>(d_v + pos * kMqaHeadDim + t * 4) = vw;
    } else if (t < 96) {
        const int i = t - 64;
        const uint32_t ikw = *reinterpret_cast<const uint32_t*>(row.ik + i * 4);
        *reinterpret_cast<uint32_t*>(d_ik + pos * kMqaIdxDim + i * 4) = ikw;
    } else if (t == 96) {
        d_ks[pos] = row.ks;
        d_vs[pos] = row.vs;
        d_iks[pos] = row.iks;
    }
}

// Exact signed i8x16 Lightning Indexer using Wave32 wmma_i32_16x16x16_iu8 (0 LDS).
// 4 waves (2x2): 16 queries x 64 keys per workgroup.
__global__ void __launch_bounds__(128) mqa_idx_score_wmma_kernel(
    const int8_t* __restrict__ d_ik,
    const float* __restrict__ d_iks,
    const int8_t* __restrict__ d_qi8,
    const float* __restrict__ d_qwt,
    float* __restrict__ d_scores,
    int pos0,
    int q_off,
    int cur_n,
    int kv_start,
    int max_pos,
    int span) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    const int q0 = static_cast<int>(blockIdx.y) * 16;
    const int k0 = kv_start + static_cast<int>(blockIdx.x) * 64;
    const int last_lq = min(q0 + 15, cur_n - 1);
    if (k0 > pos0 + q_off + last_lq) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int wave_m = wave >> 1;
    const int wave_n = wave & 1;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int parity = lane >> 4;
    const int q_in_grp = ((lane16 >> 3) << 1) | (lane16 & 1);
    const int q_head = (lane16 >> 1) & 3;

    MqaI32x8 acc[2][2]{};
    const int k_base_w = k0 + wave_n * 32;
    const int q_base_w = q0 + wave_m * 8;

    for (int kt = 0; kt < 8; ++kt) {
        MqaI32x4 bf[2];
        MqaI32x4 af[2];
#pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            const int k_pos = k_base_w + rn * 16 + lane16;
            if (k_pos < max_pos) {
                __builtin_memcpy(&bf[rn], d_ik + static_cast<size_t>(k_pos) * kMqaIdxDim + kt * 16, 16);
            } else {
                bf[rn] = MqaI32x4{0, 0, 0, 0};
            }
        }
#pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
            const int lq = q_base_w + rm * 4 + q_in_grp;
            if (lq < cur_n) {
                const size_t q_idx = static_cast<size_t>(q_off + lq);
                __builtin_memcpy(&af[rm], d_qi8 + (q_idx * kMqaIdxHeads + q_head) * kMqaIdxDim + kt * 16, 16);
            } else {
                af[rm] = MqaI32x4{0, 0, 0, 0};
            }
        }
#pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
#pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                acc[rm][rn] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, af[rm], true, bf[rn], acc[rm][rn], false);
            }
        }
    }

    const float neg_inf = -__builtin_inff();
#pragma unroll
    for (int rn = 0; rn < 2; ++rn) {
        const int k_pos = k_base_w + rn * 16 + lane16;
        if (k_pos >= max_pos) continue;
        const float ks = d_iks[k_pos];
        const int k_off = k_pos - kv_start;
#pragma unroll
        for (int rm = 0; rm < 2; ++rm) {
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int lq = q_base_w + rm * 4 + pair * 2 + parity;
                if (lq >= cur_n) continue;
                const int q_idx = q_off + lq;
                const int abs_q_pos = pos0 + q_idx;
                if (k_pos <= abs_q_pos) {
                    const float* qw = d_qwt + static_cast<size_t>(q_idx) * kMqaIdxHeads;
                    float sc = 0.0f;
#pragma unroll
                    for (int h = 0; h < kMqaIdxHeads; ++h) {
                        const int32_t d = acc[rm][rn][pair * 4 + h];
                        if (d > 0) {
                            sc = __fadd_rn(sc, __fmul_rn(__fmul_rn(static_cast<float>(d), qw[h]), ks));
                        }
                    }
                    d_scores[static_cast<size_t>(lq) * static_cast<size_t>(span) + static_cast<size_t>(k_off)] = sc;
                } else {
                    d_scores[static_cast<size_t>(lq) * static_cast<size_t>(span) + static_cast<size_t>(k_off)] = neg_inf;
                }
            }
        }
    }
#else
    (void)d_ik; (void)d_iks; (void)d_qi8; (void)d_qwt; (void)d_scores;
    (void)pos0; (void)q_off; (void)cur_n; (void)kv_start; (void)max_pos; (void)span;
#endif
}

// Small-batch exact signed i8 Lightning Indexer using sudot4 (8 lanes/key, 32 keys/WG, 0 LDS).
__global__ void __launch_bounds__(256) mqa_idx_score_small_kernel(
    const int8_t* __restrict__ d_ik,
    const float* __restrict__ d_iks,
    const int8_t* __restrict__ d_qi8,
    const float* __restrict__ d_qwt,
    float* __restrict__ d_scores,
    int pos0,
    int q_off,
    int kv_start,
    int span) {
    const int lq = static_cast<int>(blockIdx.y);
    const int q_idx = q_off + lq;
    const int k_off = static_cast<int>(blockIdx.x) * 32 + (static_cast<int>(threadIdx.x) >> 3);
    const int l8 = static_cast<int>(threadIdx.x) & 7;
    if (k_off >= span) return;
    const int k_pos = kv_start + k_off;
    const int abs_q_pos = pos0 + q_idx;
    if (k_pos > abs_q_pos) {
        if (l8 == 0) {
            d_scores[static_cast<size_t>(lq) * static_cast<size_t>(span) + static_cast<size_t>(k_off)] = -INFINITY;
        }
        return;
    }

    uint32_t kw[4];
    __builtin_memcpy(kw, d_ik + static_cast<size_t>(k_pos) * kMqaIdxDim + l8 * 16, 16);
    int32_t dot[kMqaIdxHeads] = {0, 0, 0, 0};
#pragma unroll
    for (int h = 0; h < kMqaIdxHeads; ++h) {
        uint32_t qw[4];
        __builtin_memcpy(qw, d_qi8 + (static_cast<size_t>(q_idx) * kMqaIdxHeads + h) * kMqaIdxDim + l8 * 16, 16);
        int32_t d = 0;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            d = __builtin_amdgcn_sudot4(true, static_cast<int>(kw[i]), true, static_cast<int>(qw[i]), d, false);
        }
#else
        for (int i = 0; i < 4; ++i) {
            for (int b = 0; b < 4; ++b) {
                d += static_cast<int32_t>(static_cast<int8_t>((kw[i] >> (8 * b)) & 0xFFu))
                   * static_cast<int32_t>(static_cast<int8_t>((qw[i] >> (8 * b)) & 0xFFu));
            }
        }
#endif
        dot[h] = d;
    }

#pragma unroll
    for (int h = 0; h < kMqaIdxHeads; ++h) {
        dot[h] += __shfl_xor(dot[h], 4, 8);
        dot[h] += __shfl_xor(dot[h], 2, 8);
        dot[h] += __shfl_xor(dot[h], 1, 8);
    }
    if (l8 == 0) {
        const float ks = d_iks[k_pos];
        const float* qw = d_qwt + static_cast<size_t>(q_idx) * kMqaIdxHeads;
        float sc = 0.0f;
#pragma unroll
        for (int h = 0; h < kMqaIdxHeads; ++h) {
            if (dot[h] > 0) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
                sc = __fadd_rn(sc, __fmul_rn(__fmul_rn(static_cast<float>(dot[h]), qw[h]), ks));
#else
                sc += (static_cast<float>(dot[h]) * qw[h]) * ks;
#endif
            }
        }
        d_scores[static_cast<size_t>(lq) * static_cast<size_t>(span) + static_cast<size_t>(k_off)] = sc;
    }
}

// 4-pass MSB 8-bit radix top-k selection with exact f32::total_cmp + chronological tie-break.
__global__ void __launch_bounds__(256) mqa_select_topk_kernel(
    const float* __restrict__ d_scores,
    int32_t* __restrict__ d_sel_ids,
    int pos0,
    int q_off,
    int kv_start,
    int span,
    int top_k) {
    __shared__ unsigned bins[256];
    __shared__ unsigned tails[8];
    __shared__ unsigned s_cutoff;
    __shared__ unsigned s_ties;

    const int lq = static_cast<int>(blockIdx.x);
    const int q_idx = q_off + lq;
    const int avail = (pos0 + q_idx + 1) - kv_start;
    if (avail <= top_k) return;

    const int tid = static_cast<int>(threadIdx.x);
    const float* scores_row = d_scores + static_cast<size_t>(lq) * static_cast<size_t>(span);
    int32_t* out_ids = d_sel_ids + static_cast<size_t>(q_idx) * static_cast<size_t>(top_k);

    unsigned pivot = 0u;
    unsigned mask = 0u;
    unsigned need = static_cast<unsigned>(top_k);

    for (int shift = 24; shift >= 0 && need > 0u; shift -= 8) {
        bins[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < avail; i += 256) {
            const uint32_t key = mqa_score_key(scores_row[i]);
            if (key != 0u && (key & mask) == pivot) {
                atomicAdd(&bins[255u - ((key >> shift) & 255u)], 1u);
            }
        }
        __syncthreads();
        const unsigned count = bins[tid];
        unsigned total = 0u;
        const unsigned prior = mqa_exclusive_scan(count, tails, total);
        if (total < need) {
            pivot = 0u;
            need = static_cast<unsigned>(top_k);
            break;
        }
        if (prior < need && prior + count >= need) {
            s_cutoff = pivot | (static_cast<unsigned>(255 - tid) << shift);
            s_ties = need - prior;
        }
        __syncthreads();
        pivot = s_cutoff;
        need = s_ties;
        mask |= (255u << shift);
    }

    unsigned greater = 0u;
    unsigned equal = 0u;
    const unsigned top_u = static_cast<unsigned>(top_k);
    for (int base = 0; base < avail; base += 256) {
        const int p = base + tid;
        const uint32_t key = (p < avail) ? mqa_score_key(scores_row[p]) : 0u;
        const unsigned is_gt = (key > pivot) ? 1u : 0u;
        const unsigned is_eq = (key != 0u && key == pivot) ? 1u : 0u;
        const unsigned flags = is_gt | (is_eq << 16);
        unsigned total = 0u;
        const unsigned prior = mqa_exclusive_scan(flags, tails, total);
        const unsigned eq = equal + (prior >> 16);
        if (is_gt || (is_eq && eq < need)) {
            const unsigned out_idx = greater + (prior & 0xffffu) + (eq < need ? eq : need);
            if (out_idx < top_u) {
                out_ids[out_idx] = kv_start + p;
            }
        }
        greater += (total & 0xffffu);
        equal += (total >> 16);
        if (greater + (equal < need ? equal : need) >= top_u) break;
    }
    // Defensive fill if fewer than top_k finite scores existed (e.g., corrupted NaN input).
    const unsigned filled = greater + (equal < need ? equal : need);
    for (unsigned i = filled + static_cast<unsigned>(tid); i < top_u; i += 256u) {
        out_ids[i] = -1;
    }
}

// Bank-conflict-free Wave32 split-K Flash MQA over KvFmt::I8 (head_dim=256, n_head<=16, n_head_kv=1).
// All 16 waves collaborate to load 8 K rows (waves 0..7) and 8 V rows (waves 8..15); waves 0..nh-1 compute attention.
__global__ void __launch_bounds__(512) mqa_attn_i8_kernel(
    const float* __restrict__ d_q,
    const int8_t* __restrict__ d_k,
    const int8_t* __restrict__ d_v,
    const float* __restrict__ d_ks,
    const float* __restrict__ d_vs,
    const int32_t* __restrict__ d_sel_ids,
    float* __restrict__ d_att,
    float* __restrict__ d_part_acc,
    float* __restrict__ d_part_ms,
    int pos0,
    int n,
    int nh,
    int kv_start,
    int top_k,
    float attn_scale,
    int splits) {
    __shared__ float s_k[8][8][32];
    __shared__ float s_v[8][8][32];
    __shared__ int s_valid[8];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int part = wave >> 3; // 0 = K, 1 = V
    const int slot = wave & 7;
    const int split = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int avail = (pos0 + t + 1) - kv_start;
    const bool is_sparse = (avail > top_k);
    const int count = is_sparse ? top_k : avail;

    float q[8];
    float acc[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) { q[e] = 0.0f; acc[e] = 0.0f; }
    if (wave < nh) {
        const float* qp = d_q + (static_cast<size_t>(t) * nh + wave) * kMqaHeadDim + lane * 8;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
        q[0] = q0.x; q[1] = q0.y; q[2] = q0.z; q[3] = q0.w;
        q[4] = q1.x; q[5] = q1.y; q[6] = q1.z; q[7] = q1.w;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    const int8_t* src_kv = (part == 0) ? d_k : d_v;
    const float* src_sc = (part == 0) ? d_ks : d_vs;

    for (int base = split * 8; base < count; base += splits * 8) {
        const int idx = base + slot;
        int id = -1;
        int valid = 0;
        if (idx < count) {
            id = is_sparse ? d_sel_ids[static_cast<size_t>(t) * static_cast<size_t>(top_k) + idx] : (kv_start + idx);
            valid = (id >= 0) ? 1 : 0;
        }
        if (part == 0 && lane == 0) s_valid[slot] = valid;
        if (valid) {
            uint2 raw;
            __builtin_memcpy(&raw, src_kv + static_cast<size_t>(id) * kMqaHeadDim + lane * 8, 8);
            const float sc = (part == 0) ? (src_sc[id] * attn_scale) : src_sc[id];
            float (*dst)[8][32] = (part == 0) ? s_k : s_v;
            const uint32_t w0 = raw.x;
            const uint32_t w1 = raw.y;
            dst[slot][0][lane] = static_cast<float>(static_cast<int8_t>(w0 & 0xFFu)) * sc;
            dst[slot][1][lane] = static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFFu)) * sc;
            dst[slot][2][lane] = static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFFu)) * sc;
            dst[slot][3][lane] = static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFFu)) * sc;
            dst[slot][4][lane] = static_cast<float>(static_cast<int8_t>(w1 & 0xFFu)) * sc;
            dst[slot][5][lane] = static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFFu)) * sc;
            dst[slot][6][lane] = static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFFu)) * sc;
            dst[slot][7][lane] = static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFFu)) * sc;
        } else {
            float (*dst)[8][32] = (part == 0) ? s_k : s_v;
#pragma unroll
            for (int e = 0; e < 8; ++e) dst[slot][e][lane] = 0.0f;
        }
        __syncthreads();

        if (wave < nh) {
            float logit[8];
            float m_new = m_run;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float dot = 0.0f;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dot = fmaf(q[e], s_k[i][e][lane], dot);
                }
                dot = mqa_wave_sum(dot);
                const float li = s_valid[i] ? dot : -INFINITY;
                logit[i] = li;
                m_new = fmaxf(m_new, li);
            }
            const float origin = (m_new == -INFINITY) ? 0.0f : m_new;
            const float rescale = (m_run == -INFINITY) ? 0.0f : expf(m_run - origin);
            l_run *= rescale;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] *= rescale;
            m_run = m_new;

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (s_valid[i]) {
                    const float p = expf(logit[i] - origin);
                    l_run += p;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        acc[e] = fmaf(p, s_v[i][e][lane], acc[e]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wave < nh) {
        if (splits == 1) {
            const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
            float* outp = d_att + (static_cast<size_t>(t) * nh + wave) * kMqaHeadDim + lane * 8;
            float4 o0{acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l};
            float4 o1{acc[4] * inv_l, acc[5] * inv_l, acc[6] * inv_l, acc[7] * inv_l};
            *reinterpret_cast<float4*>(outp) = o0;
            *reinterpret_cast<float4*>(outp + 4) = o1;
        } else {
            const size_t idx = (static_cast<size_t>(t) * nh + wave) * static_cast<size_t>(splits) + static_cast<size_t>(split);
            float* pa = d_part_acc + idx * kMqaHeadDim + lane * 8;
            float4 o0{acc[0], acc[1], acc[2], acc[3]};
            float4 o1{acc[4], acc[5], acc[6], acc[7]};
            *reinterpret_cast<float4*>(pa) = o0;
            *reinterpret_cast<float4*>(pa + 4) = o1;
            if (lane == 0) {
                d_part_ms[idx * 2 + 0] = m_run;
                d_part_ms[idx * 2 + 1] = l_run;
            }
        }
    }
}

__global__ void __launch_bounds__(256) mqa_merge_splits_kernel(
    const float* __restrict__ d_part_acc,
    const float* __restrict__ d_part_ms,
    float* __restrict__ d_att,
    int splits) {
    __shared__ float s_w[kMqaMaxSplits];
    __shared__ float s_inv_l;

    const int bh = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(threadIdx.x);
    const size_t base = static_cast<size_t>(bh) * static_cast<size_t>(splits);

    if (d < 32) {
        float m_max = -INFINITY;
        for (int s = d; s < splits; s += 32) {
            m_max = fmaxf(m_max, d_part_ms[(base + s) * 2 + 0]);
        }
        m_max = mqa_wave_max(m_max);
        const float origin = (m_max == -INFINITY) ? 0.0f : m_max;
        float l_sum = 0.0f;
        for (int s = d; s < splits; s += 32) {
            const float ms = d_part_ms[(base + s) * 2 + 0];
            const float ls = d_part_ms[(base + s) * 2 + 1];
            const float w = (ms == -INFINITY) ? 0.0f : expf(ms - origin);
            s_w[s] = w;
            l_sum += ls * w;
        }
        l_sum = mqa_wave_sum(l_sum);
        if (d == 0) s_inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    }
    __syncthreads();

    float num = 0.0f;
    for (int s = 0; s < splits; ++s) {
        num = fmaf(s_w[s], d_part_acc[(base + s) * kMqaHeadDim + d], num);
    }
    d_att[static_cast<size_t>(bh) * kMqaHeadDim + d] = num * s_inv_l;
}

} // namespace

extern "C" {

int misfit_mqa_hip_alloc_cache(
    int32_t cap,
    void** out_handle,
    size_t* out_bytes,
    char* err_buf,
    int err_cap) {
    if (!out_handle || cap <= 0) {
        m_write_err(err_buf, err_cap, "invalid MQA cache alloc args");
        return -1;
    }
    m_set_dev();
    auto align256 = [](size_t v) { return (v + 255u) & ~size_t(255u); };
    const size_t c = static_cast<size_t>(cap);
    const size_t k_bytes = align256(c * kMqaHeadDim);
    const size_t v_bytes = align256(c * kMqaHeadDim);
    const size_t ks_bytes = align256(c * sizeof(float));
    const size_t vs_bytes = align256(c * sizeof(float));
    const size_t ik_bytes = align256(c * kMqaIdxDim);
    const size_t iks_bytes = align256(c * sizeof(float));
    const size_t total = k_bytes + v_bytes + ks_bytes + vs_bytes + ik_bytes + iks_bytes;

    auto* mc = new MqaHipCache();
    mc->cap = cap;
    hipError_t st = hipMalloc(reinterpret_cast<void**>(&mc->d_blob), total);
    if (st != hipSuccess) {
        delete mc;
        m_write_hip_err(err_buf, err_cap, "mqa cache hipMalloc failed", st);
        return -2;
    }
    size_t off = 0;
    mc->d_k = reinterpret_cast<int8_t*>(mc->d_blob + off); off += k_bytes;
    mc->d_v = reinterpret_cast<int8_t*>(mc->d_blob + off); off += v_bytes;
    mc->d_ks = reinterpret_cast<float*>(mc->d_blob + off); off += ks_bytes;
    mc->d_vs = reinterpret_cast<float*>(mc->d_blob + off); off += vs_bytes;
    mc->d_ik = reinterpret_cast<int8_t*>(mc->d_blob + off); off += ik_bytes;
    mc->d_iks = reinterpret_cast<float*>(mc->d_blob + off);
    mc->alloc_bytes = total;
    *out_handle = mc;
    if (out_bytes) *out_bytes = total;
    return 0;
}

void misfit_mqa_hip_free_cache(void* handle) {
    if (!handle) return;
    m_set_dev();
    auto* mc = static_cast<MqaHipCache*>(handle);
    if (mc->d_blob) (void)hipFree(mc->d_blob);
    delete mc;
}

int misfit_mqa_hip_forward(
    void* cache_handle,
    const int8_t* h_k,
    const int8_t* h_v,
    const float* h_ks,
    const float* h_vs,
    const int8_t* h_ik,
    const float* h_iks,
    int32_t sync_lo,
    int32_t sync_hi,
    const float* h_q,
    const int8_t* h_qi8,
    const float* h_qwt,
    int32_t pos0,
    int32_t n,
    int32_t nh,
    int32_t kv_start,
    int32_t top_k,
    float attn_scale,
    float* h_att_out,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!cache_handle || !h_k || !h_v || !h_ks || !h_vs || !h_ik || !h_iks || !h_q || !h_att_out) {
        m_write_err(err_buf, err_cap, "null argument in misfit_mqa_hip_forward");
        return -1;
    }
    auto* mc = static_cast<MqaHipCache*>(cache_handle);
    if (n <= 0 || nh <= 0 || nh > kMqaMaxHeads || top_k <= 0 || pos0 < 0 || kv_start < 0 ||
        pos0 + n > mc->cap || sync_lo < 0 || sync_hi < sync_lo || sync_hi > mc->cap) {
        m_write_err(err_buf, err_cap, "invalid dimensions in misfit_mqa_hip_forward");
        return -1;
    }
    const int max_pos = pos0 + n;
    const int span = max_pos - kv_start;
    if (span <= 0) {
        std::memset(h_att_out, 0, static_cast<size_t>(n) * static_cast<size_t>(nh) * kMqaHeadDim * sizeof(float));
        if (out_gpu_ns) *out_gpu_ns = 0;
        return 0;
    }
    const bool need_sparse = (span > top_k);
    if (need_sparse && (!h_qi8 || !h_qwt)) {
        m_write_err(err_buf, err_cap, "missing qi8/qwt for sparse MQA");
        return -1;
    }

    std::lock_guard<std::mutex> lk(g_mqa.mu);
    m_set_dev();
    if (!m_ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && m_ensure_events();
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_mqa.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        m_write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const bool want_uma = m_uma_enabled();
    const size_t q_elems = static_cast<size_t>(n) * static_cast<size_t>(nh) * kMqaHeadDim;
    const bool uma_q = want_uma && m_ensure_pinned(&g_mqa.h_q, &g_mqa.h_q_dev, &g_mqa.h_q_cap, q_elems, true);
    const bool uma_att = want_uma && m_ensure_pinned(&g_mqa.h_att, &g_mqa.h_att_dev, &g_mqa.h_att_cap, q_elems, true);
    if (!uma_q && !m_ensure_buf(&g_mqa.d_q, &g_mqa.d_q_cap, q_elems, err_buf, err_cap)) return -3;
    if (!uma_att && !m_ensure_buf(&g_mqa.d_att, &g_mqa.d_att_cap, q_elems, err_buf, err_cap)) return -3;

    const float* dq_ptr = g_mqa.d_q;
    hipError_t st = hipSuccess;
    if (uma_q) {
        std::memcpy(g_mqa.h_q, h_q, q_elems * sizeof(float));
        dq_ptr = g_mqa.h_q_dev;
    } else {
        const void* src_q = h_q;
        if (m_ensure_pinned(&g_mqa.h_q, &g_mqa.h_q_dev, &g_mqa.h_q_cap, q_elems, false)) {
            std::memcpy(g_mqa.h_q, h_q, q_elems * sizeof(float));
            src_q = g_mqa.h_q;
        }
        st = hipMemcpyAsync(g_mqa.d_q, src_q, q_elems * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("mqa H2D q failed", st, -4);
    }

    const int sync_n = sync_hi - sync_lo;
    bool use_kv_kernel = false;
    const MqaKvRowRaw* d_kv_stage_ptr = nullptr;
    if (sync_n > 0 && sync_n <= kMqaMaxStageRows) {
        const size_t sn = static_cast<size_t>(sync_n);
        const bool uma_kv = want_uma && m_ensure_pinned(&g_mqa.h_kv, &g_mqa.h_kv_dev, &g_mqa.h_kv_cap, sn, true);
        if (uma_kv || m_ensure_pinned(&g_mqa.h_kv, &g_mqa.h_kv_dev, &g_mqa.h_kv_cap, sn, false)) {
            for (int i = 0; i < sync_n; ++i) {
                const size_t p = static_cast<size_t>(sync_lo + i);
                MqaKvRowRaw& dst = g_mqa.h_kv[i];
                std::memcpy(dst.k, h_k + p * kMqaHeadDim, kMqaHeadDim);
                std::memcpy(dst.v, h_v + p * kMqaHeadDim, kMqaHeadDim);
                std::memcpy(dst.ik, h_ik + p * kMqaIdxDim, kMqaIdxDim);
                dst.ks = h_ks[p];
                dst.vs = h_vs[p];
                dst.iks = h_iks[p];
                dst.pad = 0u;
            }
            if (uma_kv) {
                d_kv_stage_ptr = g_mqa.h_kv_dev;
                use_kv_kernel = true;
            } else if (m_ensure_buf(&g_mqa.d_kv, &g_mqa.d_kv_cap, sn, err_buf, err_cap)) {
                st = hipMemcpyAsync(g_mqa.d_kv, g_mqa.h_kv, sn * sizeof(MqaKvRowRaw), hipMemcpyHostToDevice, stream);
                if (st != hipSuccess) return fail_sync("mqa H2D kv stage failed", st, -4);
                d_kv_stage_ptr = g_mqa.d_kv;
                use_kv_kernel = true;
            }
        }
    }
    if (!use_kv_kernel && sync_n > 0) {
        const size_t lo = static_cast<size_t>(sync_lo);
        const size_t sn = static_cast<size_t>(sync_n);
        if (st == hipSuccess) st = hipMemcpyAsync(mc->d_k + lo * kMqaHeadDim, h_k + lo * kMqaHeadDim, sn * kMqaHeadDim, hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(mc->d_v + lo * kMqaHeadDim, h_v + lo * kMqaHeadDim, sn * kMqaHeadDim, hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(mc->d_ks + lo, h_ks + lo, sn * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(mc->d_vs + lo, h_vs + lo, sn * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(mc->d_ik + lo * kMqaIdxDim, h_ik + lo * kMqaIdxDim, sn * kMqaIdxDim, hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(mc->d_iks + lo, h_iks + lo, sn * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("mqa bulk H2D kv failed", st, -4);
    }

    const int8_t* dqi8_ptr = nullptr;
    const float* dqwt_ptr = nullptr;
    int q_chunk = n;
    if (need_sparse) {
        const size_t qi8_bytes = static_cast<size_t>(n) * kMqaIdxHeads * kMqaIdxDim;
        const size_t qwt_elems = static_cast<size_t>(n) * kMqaIdxHeads;
        const bool uma_qi8 = want_uma && m_ensure_pinned(&g_mqa.h_qi8, &g_mqa.h_qi8_dev, &g_mqa.h_qi8_cap, qi8_bytes, true);
        const bool uma_qwt = want_uma && m_ensure_pinned(&g_mqa.h_qwt, &g_mqa.h_qwt_dev, &g_mqa.h_qwt_cap, qwt_elems, true);
        if (!uma_qi8 && !m_ensure_buf(&g_mqa.d_qi8, &g_mqa.d_qi8_cap, qi8_bytes, err_buf, err_cap)) return -3;
        if (!uma_qwt && !m_ensure_buf(&g_mqa.d_qwt, &g_mqa.d_qwt_cap, qwt_elems, err_buf, err_cap)) return -3;

        if (uma_qi8) {
            std::memcpy(g_mqa.h_qi8, h_qi8, qi8_bytes);
            dqi8_ptr = g_mqa.h_qi8_dev;
        } else {
            const void* src = h_qi8;
            if (m_ensure_pinned(&g_mqa.h_qi8, &g_mqa.h_qi8_dev, &g_mqa.h_qi8_cap, qi8_bytes, false)) {
                std::memcpy(g_mqa.h_qi8, h_qi8, qi8_bytes);
                src = g_mqa.h_qi8;
            }
            st = hipMemcpyAsync(g_mqa.d_qi8, src, qi8_bytes, hipMemcpyHostToDevice, stream);
            if (st != hipSuccess) return fail_sync("mqa H2D qi8 failed", st, -4);
            dqi8_ptr = g_mqa.d_qi8;
        }
        if (uma_qwt) {
            std::memcpy(g_mqa.h_qwt, h_qwt, qwt_elems * sizeof(float));
            dqwt_ptr = g_mqa.h_qwt_dev;
        } else {
            const void* src = h_qwt;
            if (m_ensure_pinned(&g_mqa.h_qwt, &g_mqa.h_qwt_dev, &g_mqa.h_qwt_cap, qwt_elems, false)) {
                std::memcpy(g_mqa.h_qwt, h_qwt, qwt_elems * sizeof(float));
                src = g_mqa.h_qwt;
            }
            st = hipMemcpyAsync(g_mqa.d_qwt, src, qwt_elems * sizeof(float), hipMemcpyHostToDevice, stream);
            if (st != hipSuccess) return fail_sync("mqa H2D qwt failed", st, -4);
            dqwt_ptr = g_mqa.d_qwt;
        }

        q_chunk = std::clamp<int>(static_cast<int>(kMqaMaxScoreFloats / static_cast<size_t>(span)), 1, n);
        const size_t score_need = static_cast<size_t>(q_chunk) * static_cast<size_t>(span);
        const size_t sel_need = static_cast<size_t>(n) * static_cast<size_t>(top_k);
        if (!m_ensure_buf(&g_mqa.d_scores, &g_mqa.scores_cap, score_need, err_buf, err_cap)) return -3;
        if (!m_ensure_buf(&g_mqa.d_sel_ids, &g_mqa.sel_ids_cap, sel_need, err_buf, err_cap)) return -3;
    }

    const int eff_count = std::min(span, top_k);
    int splits = 1;
    if (n == 1 && eff_count >= 256) splits = std::min(32, (eff_count + 63) / 64);
    else if (n == 2 && eff_count >= 256) splits = std::min(16, (eff_count + 63) / 64);
    else if (n <= 4 && eff_count >= 256) splits = std::min(8, (eff_count + 63) / 64);
    else if (n <= 16 && eff_count >= 512) splits = std::min(4, (eff_count + 63) / 64);
    splits = std::min(splits, kMqaMaxSplits);

    if (splits > 1) {
        const size_t p_ms_cnt = static_cast<size_t>(n) * static_cast<size_t>(nh) * static_cast<size_t>(splits);
        if (!m_ensure_buf(&g_mqa.d_part_acc, &g_mqa.part_acc_cap, p_ms_cnt * kMqaHeadDim, err_buf, err_cap)) return -3;
        if (!m_ensure_buf(&g_mqa.d_part_ms, &g_mqa.part_ms_cap, p_ms_cnt * 2u, err_buf, err_cap)) return -3;
    }

    float* datt_ptr = uma_att ? g_mqa.h_att_dev : g_mqa.d_att;

    if (want_events) (void)hipEventRecord(g_mqa.ev_start, stream);
    if (use_kv_kernel) {
        mqa_upload_kv_kernel<<<dim3(sync_n, 1, 1), dim3(256, 1, 1), 0, stream>>>(
            d_kv_stage_ptr, mc->d_k, mc->d_v, mc->d_ks, mc->d_vs, mc->d_ik, mc->d_iks, sync_lo);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("mqa_upload_kv_kernel launch failed", st, -5);
    }

    if (need_sparse) {
        for (int q_off = 0; q_off < n; q_off += q_chunk) {
            const int cur_n = std::min(q_chunk, n - q_off);
            if (cur_n >= 4) {
                const int gx = (span + 63) / 64;
                const int gy = (cur_n + 15) / 16;
                mqa_idx_score_wmma_kernel<<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, stream>>>(
                    mc->d_ik, mc->d_iks, dqi8_ptr, dqwt_ptr, g_mqa.d_scores,
                    pos0, q_off, cur_n, kv_start, max_pos, span);
            } else {
                const int gx = (span + 31) / 32;
                mqa_idx_score_small_kernel<<<dim3(gx, cur_n, 1), dim3(256, 1, 1), 0, stream>>>(
                    mc->d_ik, mc->d_iks, dqi8_ptr, dqwt_ptr, g_mqa.d_scores,
                    pos0, q_off, kv_start, span);
            }
            st = hipGetLastError();
            if (st != hipSuccess) return fail_sync("mqa idx score launch failed", st, -5);
            mqa_select_topk_kernel<<<dim3(cur_n, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                g_mqa.d_scores, g_mqa.d_sel_ids, pos0, q_off, kv_start, span, top_k);
            st = hipGetLastError();
            if (st != hipSuccess) return fail_sync("mqa select topk launch failed", st, -5);
        }
    }

    mqa_attn_i8_kernel<<<dim3(splits, n, 1), dim3(512, 1, 1), 0, stream>>>(
        dq_ptr, mc->d_k, mc->d_v, mc->d_ks, mc->d_vs, g_mqa.d_sel_ids, datt_ptr,
        g_mqa.d_part_acc, g_mqa.d_part_ms, pos0, n, nh, kv_start, top_k, attn_scale, splits);
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("mqa_attn_i8_kernel launch failed", st, -5);
    if (splits > 1) {
        mqa_merge_splits_kernel<<<dim3(n * nh, 1, 1), dim3(256, 1, 1), 0, stream>>>(
            g_mqa.d_part_acc, g_mqa.d_part_ms, datt_ptr, splits);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("mqa_merge_splits_kernel launch failed", st, -5);
    }
    if (want_events) (void)hipEventRecord(g_mqa.ev_stop, stream);

    const bool use_pin_att = !uma_att && m_ensure_pinned(&g_mqa.h_att, &g_mqa.h_att_dev, &g_mqa.h_att_cap, q_elems, false);
    if (!uma_att) {
        st = hipMemcpyAsync(use_pin_att ? g_mqa.h_att : h_att_out, g_mqa.d_att, q_elems * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) return fail_sync("mqa D2H att failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("mqa stream sync failed", st, -7);

    if (uma_att || use_pin_att) {
        std::memcpy(h_att_out, g_mqa.h_att, q_elems * sizeof(float));
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_mqa.ev_start, g_mqa.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

struct MqaSlotReqRaw {
    void* cache_handle;
    const int8_t* h_k;
    const int8_t* h_v;
    const float* h_ks;
    const float* h_vs;
    const int8_t* h_ik;
    const float* h_iks;
    int32_t sync_lo;
    int32_t sync_hi;
    const float* h_q;
    const int8_t* h_qi8;
    const float* h_qwt;
    int32_t pos0;
    int32_t n;
    int32_t kv_start;
    float* h_att_out;
};

// Multi-slot batched MQA forward: stages KV/Q/indexer inputs for all `n_slots` on one HIP stream,
// launches per-slot KV upload + optional Lightning Indexer + sparse/dense MQA kernels in FIFO order,
// and performs ONE single `hipStreamSynchronize` across the whole batch.
int misfit_mqa_hip_forward_batch_slots(
    const MqaSlotReqRaw* reqs,
    int32_t n_slots,
    int32_t nh,
    int32_t top_k,
    float attn_scale,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!reqs || n_slots <= 0 || n_slots > 16 || nh <= 0 || nh > kMqaMaxHeads || top_k <= 0) {
        m_write_err(err_buf, err_cap, "invalid arguments in misfit_mqa_hip_forward_batch_slots");
        return -1;
    }

    size_t total_q_elems = 0;
    size_t total_kv_stage = 0;
    size_t total_qi8_bytes = 0;
    size_t total_qwt_elems = 0;
    size_t max_score_need = 0;
    size_t max_sel_need = 0;
    size_t max_part_ms_cnt = 0;

    size_t q_off[16]{};
    size_t kv_off[16]{};
    size_t qi8_off[16]{};
    size_t qwt_off[16]{};
    int slot_splits[16]{};
    int slot_q_chunk[16]{};
    bool slot_need_sparse[16]{};
    bool slot_use_kv_stage[16]{};

    for (int s = 0; s < n_slots; ++s) {
        const MqaSlotReqRaw& r = reqs[s];
        if (!r.cache_handle || !r.h_k || !r.h_v || !r.h_ks || !r.h_vs || !r.h_ik || !r.h_iks || !r.h_q || !r.h_att_out) {
            m_write_err(err_buf, err_cap, "null pointer in misfit_mqa_hip_forward_batch_slots");
            return -1;
        }
        auto* mc = static_cast<MqaHipCache*>(r.cache_handle);
        if (r.n <= 0 || r.pos0 < 0 || r.kv_start < 0 || r.pos0 + r.n > mc->cap ||
            r.sync_lo < 0 || r.sync_hi < r.sync_lo || r.sync_hi > mc->cap) {
            m_write_err(err_buf, err_cap, "invalid slot dimensions in misfit_mqa_hip_forward_batch_slots");
            return -1;
        }
        const int max_pos = r.pos0 + r.n;
        const int span = max_pos - r.kv_start;
        if (span <= 0) {
            std::memset(r.h_att_out, 0, static_cast<size_t>(r.n) * static_cast<size_t>(nh) * kMqaHeadDim * sizeof(float));
            slot_splits[s] = 0;
            continue;
        }
        const bool need_sparse = (span > top_k);
        if (need_sparse && (!r.h_qi8 || !r.h_qwt)) {
            m_write_err(err_buf, err_cap, "missing qi8/qwt for sparse slot in misfit_mqa_hip_forward_batch_slots");
            return -1;
        }
        slot_need_sparse[s] = need_sparse;
        q_off[s] = total_q_elems;
        total_q_elems += static_cast<size_t>(r.n) * static_cast<size_t>(nh) * kMqaHeadDim;

        const int sync_n = r.sync_hi - r.sync_lo;
        if (sync_n > 0 && total_kv_stage + static_cast<size_t>(sync_n) <= static_cast<size_t>(kMqaMaxStageRows)) {
            slot_use_kv_stage[s] = true;
            kv_off[s] = total_kv_stage;
            total_kv_stage += static_cast<size_t>(sync_n);
        }
        if (need_sparse) {
            qi8_off[s] = total_qi8_bytes;
            qwt_off[s] = total_qwt_elems;
            total_qi8_bytes += static_cast<size_t>(r.n) * kMqaIdxHeads * kMqaIdxDim;
            total_qwt_elems += static_cast<size_t>(r.n) * kMqaIdxHeads;
            const int q_chunk = std::clamp<int>(static_cast<int>(kMqaMaxScoreFloats / static_cast<size_t>(span)), 1, r.n);
            slot_q_chunk[s] = q_chunk;
            max_score_need = std::max(max_score_need, static_cast<size_t>(q_chunk) * static_cast<size_t>(span));
            max_sel_need = std::max(max_sel_need, static_cast<size_t>(r.n) * static_cast<size_t>(top_k));
        }
        const int eff_count = std::min(span, top_k);
        int splits = 1;
        if (r.n == 1 && eff_count >= 256) splits = std::min(32, (eff_count + 63) / 64);
        else if (r.n == 2 && eff_count >= 256) splits = std::min(16, (eff_count + 63) / 64);
        else if (r.n <= 4 && eff_count >= 256) splits = std::min(8, (eff_count + 63) / 64);
        else if (r.n <= 16 && eff_count >= 512) splits = std::min(4, (eff_count + 63) / 64);
        splits = std::min(splits, kMqaMaxSplits);
        slot_splits[s] = splits;
        if (splits > 1) {
            max_part_ms_cnt = std::max(
                max_part_ms_cnt,
                static_cast<size_t>(r.n) * static_cast<size_t>(nh) * static_cast<size_t>(splits));
        }
    }

    if (total_q_elems == 0) {
        if (out_gpu_ns) *out_gpu_ns = 0;
        return 0;
    }

    std::lock_guard<std::mutex> lk(g_mqa.mu);
    m_set_dev();
    if (!m_ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && m_ensure_events();
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_mqa.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        m_write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const bool want_uma = m_uma_enabled();
    const bool uma_q = want_uma && m_ensure_pinned(&g_mqa.h_q, &g_mqa.h_q_dev, &g_mqa.h_q_cap, total_q_elems, true);
    const bool uma_att = want_uma && m_ensure_pinned(&g_mqa.h_att, &g_mqa.h_att_dev, &g_mqa.h_att_cap, total_q_elems, true);
    if (!uma_q) {
        if (!m_ensure_pinned(&g_mqa.h_q, &g_mqa.h_q_dev, &g_mqa.h_q_cap, total_q_elems, false)) return -3;
        if (!m_ensure_buf(&g_mqa.d_q, &g_mqa.d_q_cap, total_q_elems, err_buf, err_cap)) return -3;
    }
    if (!uma_att) {
        if (!m_ensure_pinned(&g_mqa.h_att, &g_mqa.h_att_dev, &g_mqa.h_att_cap, total_q_elems, false)) return -3;
        if (!m_ensure_buf(&g_mqa.d_att, &g_mqa.d_att_cap, total_q_elems, err_buf, err_cap)) return -3;
    }

    for (int s = 0; s < n_slots; ++s) {
        if (slot_splits[s] == 0) continue;
        const size_t qn = static_cast<size_t>(reqs[s].n) * static_cast<size_t>(nh) * kMqaHeadDim;
        std::memcpy(g_mqa.h_q + q_off[s], reqs[s].h_q, qn * sizeof(float));
    }
    hipError_t st = hipSuccess;
    const float* dq_base = uma_q ? g_mqa.h_q_dev : g_mqa.d_q;
    if (!uma_q) {
        st = hipMemcpyAsync(g_mqa.d_q, g_mqa.h_q, total_q_elems * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("mqa_batch H2D q failed", st, -4);
    }

    const MqaKvRowRaw* d_kv_stage_base = nullptr;
    if (total_kv_stage > 0) {
        const bool uma_kv = want_uma && m_ensure_pinned(&g_mqa.h_kv, &g_mqa.h_kv_dev, &g_mqa.h_kv_cap, total_kv_stage, true);
        if (uma_kv || m_ensure_pinned(&g_mqa.h_kv, &g_mqa.h_kv_dev, &g_mqa.h_kv_cap, total_kv_stage, false)) {
            for (int s = 0; s < n_slots; ++s) {
                if (!slot_use_kv_stage[s]) continue;
                const MqaSlotReqRaw& r = reqs[s];
                const int sync_n = r.sync_hi - r.sync_lo;
                for (int i = 0; i < sync_n; ++i) {
                    const size_t p = static_cast<size_t>(r.sync_lo + i);
                    MqaKvRowRaw& dst = g_mqa.h_kv[kv_off[s] + static_cast<size_t>(i)];
                    std::memcpy(dst.k, r.h_k + p * kMqaHeadDim, kMqaHeadDim);
                    std::memcpy(dst.v, r.h_v + p * kMqaHeadDim, kMqaHeadDim);
                    std::memcpy(dst.ik, r.h_ik + p * kMqaIdxDim, kMqaIdxDim);
                    dst.ks = r.h_ks[p];
                    dst.vs = r.h_vs[p];
                    dst.iks = r.h_iks[p];
                    dst.pad = 0u;
                }
            }
            if (uma_kv) {
                d_kv_stage_base = g_mqa.h_kv_dev;
            } else if (m_ensure_buf(&g_mqa.d_kv, &g_mqa.d_kv_cap, total_kv_stage, err_buf, err_cap)) {
                st = hipMemcpyAsync(g_mqa.d_kv, g_mqa.h_kv, total_kv_stage * sizeof(MqaKvRowRaw), hipMemcpyHostToDevice, stream);
                if (st != hipSuccess) return fail_sync("mqa_batch H2D kv stage failed", st, -4);
                d_kv_stage_base = g_mqa.d_kv;
            }
        }
    }
    for (int s = 0; s < n_slots; ++s) {
        if (slot_splits[s] == 0) continue;
        const MqaSlotReqRaw& r = reqs[s];
        const int sync_n = r.sync_hi - r.sync_lo;
        if (sync_n > 0 && (!slot_use_kv_stage[s] || !d_kv_stage_base)) {
            auto* mc = static_cast<MqaHipCache*>(r.cache_handle);
            const size_t lo = static_cast<size_t>(r.sync_lo);
            const size_t sn = static_cast<size_t>(sync_n);
            if (st == hipSuccess) st = hipMemcpyAsync(mc->d_k + lo * kMqaHeadDim, r.h_k + lo * kMqaHeadDim, sn * kMqaHeadDim, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess) st = hipMemcpyAsync(mc->d_v + lo * kMqaHeadDim, r.h_v + lo * kMqaHeadDim, sn * kMqaHeadDim, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess) st = hipMemcpyAsync(mc->d_ks + lo, r.h_ks + lo, sn * sizeof(float), hipMemcpyHostToDevice, stream);
            if (st == hipSuccess) st = hipMemcpyAsync(mc->d_vs + lo, r.h_vs + lo, sn * sizeof(float), hipMemcpyHostToDevice, stream);
            if (st == hipSuccess) st = hipMemcpyAsync(mc->d_ik + lo * kMqaIdxDim, r.h_ik + lo * kMqaIdxDim, sn * kMqaIdxDim, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess) st = hipMemcpyAsync(mc->d_iks + lo, r.h_iks + lo, sn * sizeof(float), hipMemcpyHostToDevice, stream);
            if (st != hipSuccess) return fail_sync("mqa_batch bulk H2D kv failed", st, -4);
        }
    }

    const int8_t* dqi8_base = nullptr;
    const float* dqwt_base = nullptr;
    if (total_qi8_bytes > 0) {
        const bool uma_qi8 = want_uma && m_ensure_pinned(&g_mqa.h_qi8, &g_mqa.h_qi8_dev, &g_mqa.h_qi8_cap, total_qi8_bytes, true);
        const bool uma_qwt = want_uma && m_ensure_pinned(&g_mqa.h_qwt, &g_mqa.h_qwt_dev, &g_mqa.h_qwt_cap, total_qwt_elems, true);
        if (!uma_qi8) {
            if (!m_ensure_pinned(&g_mqa.h_qi8, &g_mqa.h_qi8_dev, &g_mqa.h_qi8_cap, total_qi8_bytes, false)) return -3;
            if (!m_ensure_buf(&g_mqa.d_qi8, &g_mqa.d_qi8_cap, total_qi8_bytes, err_buf, err_cap)) return -3;
        }
        if (!uma_qwt) {
            if (!m_ensure_pinned(&g_mqa.h_qwt, &g_mqa.h_qwt_dev, &g_mqa.h_qwt_cap, total_qwt_elems, false)) return -3;
            if (!m_ensure_buf(&g_mqa.d_qwt, &g_mqa.d_qwt_cap, total_qwt_elems, err_buf, err_cap)) return -3;
        }
        for (int s = 0; s < n_slots; ++s) {
            if (!slot_need_sparse[s]) continue;
            const size_t qb = static_cast<size_t>(reqs[s].n) * kMqaIdxHeads * kMqaIdxDim;
            const size_t qe = static_cast<size_t>(reqs[s].n) * kMqaIdxHeads;
            std::memcpy(g_mqa.h_qi8 + qi8_off[s], reqs[s].h_qi8, qb);
            std::memcpy(g_mqa.h_qwt + qwt_off[s], reqs[s].h_qwt, qe * sizeof(float));
        }
        if (uma_qi8) {
            dqi8_base = g_mqa.h_qi8_dev;
        } else {
            st = hipMemcpyAsync(g_mqa.d_qi8, g_mqa.h_qi8, total_qi8_bytes, hipMemcpyHostToDevice, stream);
            if (st != hipSuccess) return fail_sync("mqa_batch H2D qi8 failed", st, -4);
            dqi8_base = g_mqa.d_qi8;
        }
        if (uma_qwt) {
            dqwt_base = g_mqa.h_qwt_dev;
        } else {
            st = hipMemcpyAsync(g_mqa.d_qwt, g_mqa.h_qwt, total_qwt_elems * sizeof(float), hipMemcpyHostToDevice, stream);
            if (st != hipSuccess) return fail_sync("mqa_batch H2D qwt failed", st, -4);
            dqwt_base = g_mqa.d_qwt;
        }
        if (!m_ensure_buf(&g_mqa.d_scores, &g_mqa.scores_cap, max_score_need, err_buf, err_cap)) return -3;
        if (!m_ensure_buf(&g_mqa.d_sel_ids, &g_mqa.sel_ids_cap, max_sel_need, err_buf, err_cap)) return -3;
    }

    if (max_part_ms_cnt > 0) {
        if (!m_ensure_buf(&g_mqa.d_part_acc, &g_mqa.part_acc_cap, max_part_ms_cnt * kMqaHeadDim, err_buf, err_cap)) return -3;
        if (!m_ensure_buf(&g_mqa.d_part_ms, &g_mqa.part_ms_cap, max_part_ms_cnt * 2u, err_buf, err_cap)) return -3;
    }

    float* datt_base = uma_att ? g_mqa.h_att_dev : g_mqa.d_att;
    if (want_events) (void)hipEventRecord(g_mqa.ev_start, stream);

    for (int s = 0; s < n_slots; ++s) {
        if (slot_splits[s] == 0) continue;
        const MqaSlotReqRaw& r = reqs[s];
        auto* mc = static_cast<MqaHipCache*>(r.cache_handle);
        const int sync_n = r.sync_hi - r.sync_lo;
        if (sync_n > 0 && slot_use_kv_stage[s] && d_kv_stage_base) {
            mqa_upload_kv_kernel<<<dim3(sync_n, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                d_kv_stage_base + kv_off[s], mc->d_k, mc->d_v, mc->d_ks, mc->d_vs, mc->d_ik, mc->d_iks, r.sync_lo);
            st = hipGetLastError();
            if (st != hipSuccess) return fail_sync("mqa_batch upload_kv launch failed", st, -5);
        }
        const int max_pos = r.pos0 + r.n;
        const int span = max_pos - r.kv_start;
        if (slot_need_sparse[s]) {
            const int q_chunk = slot_q_chunk[s];
            const int8_t* dqi8_ptr = dqi8_base + qi8_off[s];
            const float* dqwt_ptr = dqwt_base + qwt_off[s];
            for (int q_off_i = 0; q_off_i < r.n; q_off_i += q_chunk) {
                const int cur_n = std::min(q_chunk, r.n - q_off_i);
                if (cur_n >= 4) {
                    const int gx = (span + 63) / 64;
                    const int gy = (cur_n + 15) / 16;
                    mqa_idx_score_wmma_kernel<<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, stream>>>(
                        mc->d_ik, mc->d_iks, dqi8_ptr, dqwt_ptr, g_mqa.d_scores,
                        r.pos0, q_off_i, cur_n, r.kv_start, max_pos, span);
                } else {
                    const int gx = (span + 31) / 32;
                    mqa_idx_score_small_kernel<<<dim3(gx, cur_n, 1), dim3(256, 1, 1), 0, stream>>>(
                        mc->d_ik, mc->d_iks, dqi8_ptr, dqwt_ptr, g_mqa.d_scores,
                        r.pos0, q_off_i, r.kv_start, span);
                }
                st = hipGetLastError();
                if (st != hipSuccess) return fail_sync("mqa_batch idx score launch failed", st, -5);
                mqa_select_topk_kernel<<<dim3(cur_n, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                    g_mqa.d_scores, g_mqa.d_sel_ids, r.pos0, q_off_i, r.kv_start, span, top_k);
                st = hipGetLastError();
                if (st != hipSuccess) return fail_sync("mqa_batch select topk launch failed", st, -5);
            }
        }
        const int splits = slot_splits[s];
        mqa_attn_i8_kernel<<<dim3(splits, r.n, 1), dim3(512, 1, 1), 0, stream>>>(
            dq_base + q_off[s], mc->d_k, mc->d_v, mc->d_ks, mc->d_vs, g_mqa.d_sel_ids, datt_base + q_off[s],
            g_mqa.d_part_acc, g_mqa.d_part_ms, r.pos0, r.n, nh, r.kv_start, top_k, attn_scale, splits);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("mqa_batch attn_i8 launch failed", st, -5);
        if (splits > 1) {
            mqa_merge_splits_kernel<<<dim3(r.n * nh, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                g_mqa.d_part_acc, g_mqa.d_part_ms, datt_base + q_off[s], splits);
            st = hipGetLastError();
            if (st != hipSuccess) return fail_sync("mqa_batch merge_splits launch failed", st, -5);
        }
    }

    if (want_events) (void)hipEventRecord(g_mqa.ev_stop, stream);
    if (!uma_att) {
        st = hipMemcpyAsync(g_mqa.h_att, g_mqa.d_att, total_q_elems * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) return fail_sync("mqa_batch D2H att failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("mqa_batch stream sync failed", st, -7);

    for (int s = 0; s < n_slots; ++s) {
        if (slot_splits[s] == 0) continue;
        const size_t qn = static_cast<size_t>(reqs[s].n) * static_cast<size_t>(nh) * kMqaHeadDim;
        std::memcpy(reqs[s].h_att_out, g_mqa.h_att + q_off[s], qn * sizeof(float));
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_mqa.ev_start, g_mqa.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

void misfit_mqa_hip_reset_scratch() {
    std::lock_guard<std::mutex> lk(g_mqa.mu);
    m_set_dev();
    if (g_mqa.stream) (void)hipStreamSynchronize(g_mqa.stream);
    auto free_dev = [](auto** p, size_t* c) { if (*p) { (void)hipFree(*p); *p = nullptr; *c = 0; } };
    auto free_pin = [](auto** p, auto** dp, size_t* c) { if (*p) { (void)hipHostFree(*p); *p = nullptr; *dp = nullptr; *c = 0; } };
    free_pin(&g_mqa.h_kv, &g_mqa.h_kv_dev, &g_mqa.h_kv_cap);
    free_dev(&g_mqa.d_kv, &g_mqa.d_kv_cap);
    free_pin(&g_mqa.h_q, &g_mqa.h_q_dev, &g_mqa.h_q_cap);
    free_dev(&g_mqa.d_q, &g_mqa.d_q_cap);
    free_pin(&g_mqa.h_qi8, &g_mqa.h_qi8_dev, &g_mqa.h_qi8_cap);
    free_dev(&g_mqa.d_qi8, &g_mqa.d_qi8_cap);
    free_pin(&g_mqa.h_qwt, &g_mqa.h_qwt_dev, &g_mqa.h_qwt_cap);
    free_dev(&g_mqa.d_qwt, &g_mqa.d_qwt_cap);
    free_pin(&g_mqa.h_att, &g_mqa.h_att_dev, &g_mqa.h_att_cap);
    free_dev(&g_mqa.d_att, &g_mqa.d_att_cap);
    free_dev(&g_mqa.d_scores, &g_mqa.scores_cap);
    free_dev(&g_mqa.d_sel_ids, &g_mqa.sel_ids_cap);
    free_dev(&g_mqa.d_part_acc, &g_mqa.part_acc_cap);
    free_dev(&g_mqa.d_part_ms, &g_mqa.part_ms_cap);
    g_mqa.uma_checked = 0;
    g_mqa.use_uma = false;
    if (g_mqa.ev_start) { (void)hipEventDestroy(g_mqa.ev_start); g_mqa.ev_start = nullptr; }
    if (g_mqa.ev_stop) { (void)hipEventDestroy(g_mqa.ev_stop); g_mqa.ev_stop = nullptr; }
    if (g_mqa.stream) { (void)hipStreamDestroy(g_mqa.stream); g_mqa.stream = nullptr; }
}

} // extern "C"
