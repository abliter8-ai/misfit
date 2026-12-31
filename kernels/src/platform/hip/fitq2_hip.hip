// SPDX-License-Identifier: MIT OR Apache-2.0
// Native ROCm HIP FITQ 2.0 backend for AMD RDNA 3.5 (gfx1151, Wave32, 0 scratch spills).
// - All 16 FITQ 2.0 codes (fq0p5..fq6 + plain8) decoded directly from MISFIT FTQ2 output-tile-major u32 slabs.
// - Streaming weight loads use raw_buffer_load / __builtin_nontemporal_load (slc dlc on gfx1151) to preserve
//   32 MiB MALL residency for hot activations.
// - A8 path: half-wave decode_half + v_permlanex16_b32, Wave32 v_dot4_i32_iu8 GEMV & wmma_iu8.
// - A16 path (adapted from Apache-2.0 Crucible 6e01f7e6): single-add 0x60006000 FP16 unpack in (0,2,1,3) order,
//   coalesced double-buffered raw_buffer_load_b128 A16 GEMV (v_dot2acc_f32_f16), register-only
//   Fitq2TileReader (0 weight LDS, 0 barriers), 8-wave/4-wave shared-weight dense WMMA (+32 B x_pitch),
//   and 1-wave register-only grouped MoE WMMA (v_wmma_f32_16x16x16_f16_w32).
// - Stage 2D kernel-reuse adaptations: zero-LDS KGROUPS=4 split-K GEMV for narrow N (BeebroxAI 0c01f3aa /
//   RDNA-Engine-Lab e61fffe0), wave-uniform mixed-code MoE M=1 dispatch (WarpGrid 85b1c4df / StrixFoldQ
//   7f9504f3; mapped by MISFIT semantic code ID, NOT foreign ordinals), data-driven GEMV/WMMA crossover,
//   and APU UMA coherent zero-copy staging.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr float kHadNorm128 = 0.08838834764831844655f; // 1 / sqrt(128)
constexpr uint32_t kReorderMask = 3u;
constexpr int kBufWord3 = 0x31004000;
constexpr int kCacheMallKeep = 0;  // keep hot activations in 32 MiB MALL
constexpr int kCacheSlcDlc = 4;    // SLC streaming policy for weight slabs

struct U32x2Pod { uint32_t x, y; };
struct U32x4Pod { uint32_t x, y, z, w; };

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
using AmgU32x2 = uint32_t __attribute__((ext_vector_type(2)));
using AmgU32x4 = uint32_t __attribute__((ext_vector_type(4)));
using AmgI32x4 = int __attribute__((ext_vector_type(4)));
using AmgI32x8 = int __attribute__((ext_vector_type(8)));
using AmgF16x2 = _Float16 __attribute__((ext_vector_type(2)));
using AmgF16x16 = _Float16 __attribute__((ext_vector_type(16)));
using AmgF32x8 = float __attribute__((ext_vector_type(8)));
#endif

template <int CODE_IDX>
struct CodeMetaHip;
template <> struct CodeMetaHip<0>  { static constexpr int kWords = 4,  kCentreX2 = 3,   kFam = 16, kKs = 8,  kT = 0, kL = 0,  kF = 0, kN = 0, kSc = 1, kDelta = 0; static constexpr uint32_t kUnit = 0x3F40BFF2u; }; // fq0p5
template <> struct CodeMetaHip<1>  { static constexpr int kWords = 6,  kCentreX2 = 2,   kFam = 16, kKs = 12, kT = 1, kL = 0,  kF = 0, kN = 0, kSc = 1, kDelta = 0; static constexpr uint32_t kUnit = 0x3FA43882u; }; // fq0p75
template <> struct CodeMetaHip<2>  { static constexpr int kWords = 8,  kCentreX2 = 15,  kFam = 8,  kKs = 8,  kT = 0, kL = 0,  kF = 0, kN = 0, kSc = 1, kDelta = 0; static constexpr uint32_t kUnit = 0x3E56958Au; }; // fq1
template <> struct CodeMetaHip<3>  { static constexpr int kWords = 10, kCentreX2 = 30,  kFam = 8,  kKs = 10, kT = 1, kL = 0,  kF = 0, kN = 0, kSc = 1, kDelta = 0; static constexpr uint32_t kUnit = 0x3E18AD25u; }; // fq1p25
template <> struct CodeMetaHip<4>  { static constexpr int kWords = 12, kCentreX2 = 30,  kFam = 8,  kKs = 12, kT = 1, kL = 0,  kF = 0, kN = 0, kSc = 1, kDelta = 0; static constexpr uint32_t kUnit = 0x3E19EED5u; }; // fq1p5
template <> struct CodeMetaHip<5>  { static constexpr int kWords = 14, kCentreX2 = 30,  kFam = 4,  kKs = 7,  kT = 0, kL = 32, kF = 0, kN = 2, kSc = 1, kDelta = 0; static constexpr uint32_t kUnit = 0x3E24ED9Bu; }; // fq1p75
template <> struct CodeMetaHip<6>  { static constexpr int kWords = 16, kCentreX2 = 45,  kFam = 4,  kKs = 8,  kT = 0, kL = 32, kF = 0, kN = 3, kSc = 1, kDelta = 0; static constexpr uint32_t kUnit = 0x3E004030u; }; // fq2
template <> struct CodeMetaHip<7>  { static constexpr int kWords = 20, kCentreX2 = 45,  kFam = 4,  kKs = 10, kT = 0, kL = 32, kF = 0, kN = 3, kSc = 1, kDelta = 0; static constexpr uint32_t kUnit = 0x3E05617Au; }; // fq2p5
template <> struct CodeMetaHip<8>  { static constexpr int kWords = 24, kCentreX2 = 38,  kFam = 4,  kKs = 8,  kT = 0, kL = 32, kF = 1, kN = 2, kSc = 1, kDelta = 8; static constexpr uint32_t kUnit = 0x3E18A01Cu; }; // fq3
template <> struct CodeMetaHip<9>  { static constexpr int kWords = 28, kCentreX2 = 42,  kFam = 4,  kKs = 6,  kT = 0, kL = 24, kF = 2, kN = 2, kSc = 1, kDelta = 4; static constexpr uint32_t kUnit = 0x3E14F4B8u; }; // fq3p5
template <> struct CodeMetaHip<10> { static constexpr int kWords = 32, kCentreX2 = 57,  kFam = 4,  kKs = 8,  kT = 0, kL = 32, kF = 2, kN = 3, kSc = 1, kDelta = 4; static constexpr uint32_t kUnit = 0x3DF62ACFu; }; // fq4
template <> struct CodeMetaHip<11> { static constexpr int kWords = 36, kCentreX2 = 57,  kFam = 4,  kKs = 10, kT = 0, kL = 32, kF = 2, kN = 3, kSc = 1, kDelta = 4; static constexpr uint32_t kUnit = 0x3DFCE181u; }; // fq4p5
template <> struct CodeMetaHip<12> { static constexpr int kWords = 40, kCentreX2 = 229, kFam = 4,  kKs = 8,  kT = 0, kL = 32, kF = 3, kN = 3, kSc = 4, kDelta = 7; static constexpr uint32_t kUnit = 0x3D073D59u; }; // fq5
template <> struct CodeMetaHip<13> { static constexpr int kWords = 44, kCentreX2 = 195, kFam = 4,  kKs = 6,  kT = 0, kL = 24, kF = 4, kN = 3, kSc = 3, kDelta = 4; static constexpr uint32_t kUnit = 0x3D1DDC2Bu; }; // fq5p5
template <> struct CodeMetaHip<14> { static constexpr int kWords = 48, kCentreX2 = 240, kFam = 4,  kKs = 8,  kT = 0, kL = 32, kF = 4, kN = 4, kSc = 3, kDelta = 4; static constexpr uint32_t kUnit = 0x3D116618u; }; // fq6
template <> struct CodeMetaHip<15> { static constexpr int kWords = 64, kCentreX2 = 256, kFam = 0,  kKs = 0,  kT = 0, kL = 0,  kF = 0, kN = 0, kSc = 1, kDelta = 0; static constexpr uint32_t kUnit = 0x3F800000u; }; // plain8

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_buf_rsrc(const void* base, uint32_t nbytes) {
    return __builtin_amdgcn_make_buffer_rsrc(
        const_cast<void*>(base), static_cast<short>(0), static_cast<int>(nbytes), kBufWord3);
}
__device__ __forceinline__ U32x4Pod load_slc_b128(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0) {
    const AmgU32x4 v = (AmgU32x4)__builtin_amdgcn_raw_buffer_load_b128(
        r, static_cast<int>(voff), static_cast<int>(soff), kCacheSlcDlc);
    return {v.x, v.y, v.z, v.w};
}
__device__ __forceinline__ U32x2Pod load_slc_b64(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0) {
    const AmgU32x2 v = (AmgU32x2)__builtin_amdgcn_raw_buffer_load_b64(
        r, static_cast<int>(voff), static_cast<int>(soff), kCacheSlcDlc);
    return {v.x, v.y};
}
__device__ __forceinline__ uint32_t load_slc_b32(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0) {
    return static_cast<uint32_t>(__builtin_amdgcn_raw_buffer_load_b32(
        r, static_cast<int>(voff), static_cast<int>(soff), kCacheSlcDlc));
}
__device__ __forceinline__ U32x4Pod load_mall_b128(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff = 0) {
    const AmgU32x4 v = (AmgU32x4)__builtin_amdgcn_raw_buffer_load_b128(
        r, static_cast<int>(voff), static_cast<int>(soff), kCacheMallKeep);
    return {v.x, v.y, v.z, v.w};
}
__device__ __forceinline__ uint32_t swap_wave_halves(uint32_t v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true, true);
}
__device__ __forceinline__ void wave_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
__device__ __forceinline__ void group_sync() {
    __syncthreads();
}
template <typename T>
__device__ __forceinline__ T read_at_v(const void* base, uint32_t bytes) {
    asm("" : "+v"(bytes));
    return *reinterpret_cast<const T*>(static_cast<const char*>(base) + static_cast<size_t>(bytes));
}
__device__ __forceinline__ uint2 to_fp16_0213(uint32_t c, AmgF16x2 shift) {
    const AmgF16x2 even = __builtin_bit_cast(AmgF16x2, ((c << 1u) & 0x01FE01FEu) | 0x60006000u) + shift;
    const AmgF16x2 odd  = __builtin_bit_cast(AmgF16x2, ((c >> 7u) & 0x01FE01FEu) | 0x60006000u) + shift;
    return make_uint2(__builtin_bit_cast(uint32_t, even), __builtin_bit_cast(uint32_t, odd));
}
__device__ __forceinline__ float dot2_f16(uint32_t a_bits, uint32_t b_bits, float acc) {
    return __builtin_amdgcn_fdot2(
        __builtin_bit_cast(AmgF16x2, a_bits), __builtin_bit_cast(AmgF16x2, b_bits), acc, false);
}
#endif

__host__ __device__ __forceinline__ int choose_x_pitch(int cols_k) {
    // +32 B (16 half) stride pad for multiples of 1024 prevents 16-way L1 cache-set thrashing on gfx1151.
    return (cols_k >= 1024 && (cols_k & 1023) == 0) ? (cols_k + 16) : cols_k;
}

__device__ __forceinline__ bool read_bit(const uint32_t* bits, int idx) {
    if (bits == nullptr) return false;
    return ((bits[idx >> 5] >> (idx & 31)) & 1u) != 0u;
}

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
        // t in 0..63 => (t + 1) * KS_C - 32 is strictly in [-32, TOTAL_BITS - 32].
        int b = (t + 1) * KS_C - 32;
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
        // t in 0..31 => (t + 1) * KS - 32 is strictly in [-32, TOTAL_BITS - 32].
        int b = (t + 1) * KS - 32;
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
    // f in 0..15 => (f + 1) * KS - 32 is strictly in [-32, TOTAL_BITS - 32].
    int b = (f + 1) * KS - 32;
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

template <int CODE_IDX>
__device__ __forceinline__ void decode_row_u32_ldg(const uint32_t* __restrict__ tw, int f, uint32_t (&out)[4]) {
    if constexpr (CODE_IDX == 15) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(tw + 4 * f));
        out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
    } else if constexpr (CODE_IDX == 0 || CODE_IDX == 1) {
        constexpr int KS = (CODE_IDX == 0) ? 8 : 12;
        constexpr bool TERN = (CODE_IDX == 1);
        constexpr int WORDS = KS / 2;
        constexpr int TOTAL_BITS = 32 * WORDS;
        int b = (f + 1) * KS - 32;
        if (b < 0) b += TOTAL_BITS;
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == WORDS) ? 0 : (i0 + 1);
        const int r = b & 31;
        const uint32_t x = fshl32(__ldg(tw + i0), __ldg(tw + i1), r);
        const uint32_t a = x * k0_mul(f & 3);
        const uint32_t s = TERN ? (a - ((a >> 1) & 0x55555555u)) : a;
        out[0] = s & 0x03030303u;
        out[1] = (s >> 2) & 0x03030303u;
        out[2] = (s >> 4) & 0x03030303u;
        out[3] = (s >> 6) & 0x03030303u;
    } else if constexpr (CODE_IDX >= 2 && CODE_IDX <= 4) {
        constexpr int KS = (CODE_IDX == 2) ? 8 : (CODE_IDX == 3) ? 10 : 12;
        constexpr bool Q2 = (CODE_IDX != 2);
        constexpr int TOTAL_BITS = 32 * KS;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int t = 2 * f + h;
            int b = (t + 1) * KS - 32;
            if (b < 0) b += TOTAL_BITS;
            const int i0 = b >> 5;
            const int i1 = (i0 + 1 == KS) ? 0 : (i0 + 1);
            const int r = b & 31;
            const uint32_t x = fshl32(__ldg(tw + i0), __ldg(tw + i1), r);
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
    } else {
        using M = CodeMetaHip<CODE_IDX>;
        constexpr int W_C = 2 * M::kKs;
        constexpr int TOTAL_BITS = 32 * W_C;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int t = 4 * f + i;
            int b = (t + 1) * M::kKs - 32;
            if (b < 0) b += TOTAL_BITS;
            const int i0 = b >> 5;
            const int i1 = (i0 + 1 == W_C) ? 0 : (i0 + 1);
            const int r = b & 31;
            uint32_t x = fshl32(__ldg(tw + i0), __ldg(tw + i1), r);
            if constexpr (M::kL < 32) x &= ((1u << M::kL) - 1u);
            const uint32_t a = x * k0_mul(t & 3);
            uint32_t c = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
            if constexpr (M::kN == 3) {
                const uint32_t bw = x * k1_mul(t & 3);
                c += (bw & 0x0F0F0F0Fu);
            } else if constexpr (M::kN == 4) {
                const uint32_t bw = x * k1_mul(t & 3);
                c += bw - 15u * ((bw >> 4) & 0x0F0F0F0Fu);
            }
            if constexpr (M::kF == 0) {
                out[i] = (M::kSc == 1) ? c : (static_cast<uint32_t>(M::kSc) * c);
            } else {
                uint32_t fv = 0u;
                if constexpr (M::kF == 1) {
                    const uint32_t wf = __ldg(tw + W_C + (t >> 3));
                    fv = (wf >> (t & 7)) & 0x01010101u;
                } else if constexpr (M::kF == 2) {
                    const uint32_t wf = __ldg(tw + W_C + (t >> 2));
                    fv = (wf >> (2 * (t & 3))) & 0x03030303u;
                } else if constexpr (M::kF == 3) {
                    const int g = t >> 3;
                    const int s = t & 7;
                    const uint32_t u0 = __ldg(tw + W_C + 3 * g);
                    const uint32_t u1 = __ldg(tw + W_C + 3 * g + 1);
                    const uint32_t u2 = __ldg(tw + W_C + 3 * g + 2);
                    if (s == 0) fv = u0 & 0x07070707u;
                    else if (s == 1) fv = (u0 >> 3) & 0x07070707u;
                    else if (s == 2) fv = u1 & 0x07070707u;
                    else if (s == 3) fv = (u1 >> 3) & 0x07070707u;
                    else if (s == 4) fv = u2 & 0x07070707u;
                    else if (s == 5) fv = (u2 >> 3) & 0x07070707u;
                    else if (s == 6) fv = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                    else fv = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
                } else {
                    const uint32_t wf = __ldg(tw + W_C + (t >> 1));
                    fv = (t & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
                }
                out[i] = (M::kSc == 1)
                    ? (c + static_cast<uint32_t>(M::kDelta) * fv)
                    : (static_cast<uint32_t>(M::kSc) * c + static_cast<uint32_t>(M::kDelta) * fv);
            }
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

// High-bandwidth Wave32 M=1 GEMV (16 rows x 2 kt tiles per wave, 4 waves/CTA = 64 rows, 0 LDS, 0 barriers).
// Measured 65.8-70.6 GB/s (92-99% of DDR5-4800 peak) on Radeon 890M gfx1150 vs ~12 GB/s for old nt_load GEMV.
template <int CODE_IDX>
__global__ void __launch_bounds__(128) fitq2_gemv_a8_16x2_m1_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const int8_t* __restrict__ a8_linear,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    float* __restrict__ dst,
    int cols_k,
    int words_per_tile,
    int centre_x2,
    float unit,
    int a8_block,
    int nt_begin,
    int n_tiles_total,
    int row_width) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int tn_local = static_cast<int>(blockIdx.x) * 4 + wave;
    if (tn_local >= n_tiles_total) return;
    const int tn = nt_begin + tn_local;
    const int f = lane & 15;
    const int k_sub = lane >> 4;
    const int kt_total = cols_k >> 4;
    const int tiles_per_blk = a8_block >> 4;
    const int n_blk = cols_k / a8_block;
    const uint32_t* nt_tiles = tiles + static_cast<size_t>(tn) * static_cast<size_t>(kt_total) * static_cast<size_t>(words_per_tile);
    float facc = 0.0f;
    for (int kb = 0; kb < n_blk; ++kb) {
        int32_t raw = 0;
        const int kt_base = kb * tiles_per_blk;
        for (int s = k_sub; s < tiles_per_blk; s += 2) {
            const int kt = kt_base + s;
            const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * static_cast<size_t>(words_per_tile);
            uint32_t w[4];
            decode_row_u32_ldg<CODE_IDX>(tw, f, w);
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(a8_linear + kt * 16));
            raw = sudot4_i8_u8(av.x, w[0], raw);
            raw = sudot4_i8_u8(av.y, w[1], raw);
            raw = sudot4_i8_u8(av.z, w[2], raw);
            raw = sudot4_i8_u8(av.w, w[3], raw);
        }
        raw += __shfl_xor(raw, 16, 32);
        if (k_sub == 0) {
            const int32_t centered = 2 * raw - centre_x2 * __ldg(sum_a + kb);
            facc = fmaf(static_cast<float>(centered), __ldg(sx + kb), facc);
        }
    }
    if (k_sub == 0) {
        const int r = tn * 16 + f;
        if (r < row_width) {
            dst[r] = facc * (0.5f * unit * __ldg(srow + r));
        }
    }
}

__device__ __forceinline__ void wht128_wave32_inplace_hip(float (&v)[4], uint32_t lane) {
    {
        float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
    }
    {
        float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
        v[0] = a0 + b0; v[2] = a0 - b0;
        v[1] = a1 + b1; v[3] = a1 - b1;
    }
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const bool hi = (lane & static_cast<uint32_t>(s)) != 0u;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor(v[i], s, 32);
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
    constexpr float INV_SQRT128 = 0.08838834764831843f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= INV_SQRT128;
}

// Evaluates exact FITQ2 + H_128 + svh/svh_zero on a list of 128-row output groups (8 warps = 1 full group/CTA).
// Used by Wave32 GPU Split-RaBitQ lm_head with zero inter-kernel syncs.
template <int CODE_IDX>
__global__ void __launch_bounds__(256) fitq2_eval_exact_groups_m1_kernel(
    const int32_t* __restrict__ grp_ids,
    const int32_t* __restrict__ grp_cnt_opt,
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint32_t* __restrict__ svh_bits,
    const uint32_t* __restrict__ svh_zero,
    const int8_t* __restrict__ a8_linear,
    const float* __restrict__ sx,
    const int32_t* __restrict__ sum_a,
    int cols_k,
    int words_per_tile,
    int centre_x2,
    float half_unit,
    int rot_out,
    int a8_block,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_tok
) {
    const int idx = static_cast<int>(blockIdx.x);
    if (grp_cnt_opt != nullptr && idx >= __ldg(grp_cnt_opt)) {
        if (threadIdx.x == 0) { out_val[idx] = -1e38f; out_tok[idx] = 0; }
        return;
    }
    const int g = __ldg(&grp_ids[idx]);
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const int f = static_cast<int>(lane & 15u);
    const int k_sub = static_cast<int>(lane >> 4u);
    const int tn = g * 8 + wave;
    const int kt_total = cols_k >> 4;
    const int tiles_per_blk = a8_block >> 4;
    const int n_blk = cols_k / a8_block;
    const uint32_t* nt_tiles = tiles + static_cast<size_t>(tn) * static_cast<size_t>(kt_total) * static_cast<size_t>(words_per_tile);
    __shared__ float sm_y[128];

    float facc = 0.0f;
    for (int kb = 0; kb < n_blk; ++kb) {
        int32_t raw = 0;
        const int kt_base = kb * tiles_per_blk;
        for (int s = k_sub; s < tiles_per_blk; s += 2) {
            const int kt = kt_base + s;
            const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * static_cast<size_t>(words_per_tile);
            uint32_t w[4];
            decode_row_u32_ldg<CODE_IDX>(tw, f, w);
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(a8_linear + kt * 16));
            raw = sudot4_i8_u8(av.x, w[0], raw);
            raw = sudot4_i8_u8(av.y, w[1], raw);
            raw = sudot4_i8_u8(av.z, w[2], raw);
            raw = sudot4_i8_u8(av.w, w[3], raw);
        }
        raw += __shfl_xor(raw, 16, 32);
        if (k_sub == 0) {
            const int32_t centered = 2 * raw - centre_x2 * __ldg(sum_a + kb);
            facc = fmaf(static_cast<float>(centered), __ldg(sx + kb), facc);
        }
    }
    if (k_sub == 0) {
        const int r = tn * 16 + f;
        sm_y[wave * 16 + f] = facc * (half_unit * __ldg(srow + r));
    }
    __syncthreads();

    if (wave == 0) {
        const int c0 = static_cast<int>(lane) * 4;
        float v[4] = { sm_y[c0], sm_y[c0 + 1], sm_y[c0 + 2], sm_y[c0 + 3] };
        if (rot_out == 128) wht128_wave32_inplace_hip(v, lane);
        const int r0 = g * 128 + c0;
        const uint32_t shift = static_cast<uint32_t>(r0 & 31);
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
            const float ov = __shfl_xor(bv, o, 32);
            const int32_t oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { out_val[idx] = bv; out_tok[idx] = bi; }
    }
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

// =================================================================================================
// 16-code half-wave decoder + single-add 0x60006000 FP16 unpack + Fitq2TileReader (Apache-2.0 Crucible)
// =================================================================================================

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA>
__device__ __forceinline__ uint32_t split_v4_t_nt(const uint32_t* w, int t) {
    constexpr int W_C = 2 * KS_C;
    constexpr int TOTAL_BITS = 32 * W_C;
    int b = (t + 1) * KS_C - 32;
    if (b < 0) b += TOTAL_BITS;
    const int i0 = b >> 5;
    const int i1 = (i0 + 1 == W_C) ? 0 : (i0 + 1);
    const int r = b & 31;
    uint32_t x = fshl32(nt_load_u32(w + i0), nt_load_u32(w + i1), r);
    if constexpr (L_BITS < 32) x &= ((1u << L_BITS) - 1u);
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
        return (SC == 1u) ? c : (SC * c);
    } else {
        uint32_t fv = 0u;
        if constexpr (F_BITS == 1) {
            fv = (nt_load_u32(w + W_C + (t >> 3)) >> (t & 7)) & 0x01010101u;
        } else if constexpr (F_BITS == 2) {
            fv = (nt_load_u32(w + W_C + (t >> 2)) >> (2 * (t & 3))) & 0x03030303u;
        } else if constexpr (F_BITS == 3) {
            const int g = t >> 3, s = t & 7;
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
        return (SC == 1u) ? (c + DELTA * fv) : (SC * c + DELTA * fv);
    }
}

template <int L_BITS, int KS_C, int F_BITS, int N_NIBBLES, uint32_t SC, uint32_t DELTA>
__device__ __forceinline__ uint32_t split_v4_t_lds(const uint32_t* w, int t) {
    constexpr int W_C = 2 * KS_C;
    constexpr int TOTAL_BITS = 32 * W_C;
    int b = (t + 1) * KS_C - 32;
    if (b < 0) b += TOTAL_BITS;
    const int i0 = b >> 5;
    const int i1 = (i0 + 1 == W_C) ? 0 : (i0 + 1);
    const int r = b & 31;
    uint32_t x = fshl32(w[i0], w[i1], r);
    if constexpr (L_BITS < 32) x &= ((1u << L_BITS) - 1u);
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
        return (SC == 1u) ? c : (SC * c);
    } else {
        uint32_t fv = 0u;
        if constexpr (F_BITS == 1) {
            fv = (w[W_C + (t >> 3)] >> (t & 7)) & 0x01010101u;
        } else if constexpr (F_BITS == 2) {
            fv = (w[W_C + (t >> 2)] >> (2 * (t & 3))) & 0x03030303u;
        } else if constexpr (F_BITS == 3) {
            const int g = t >> 3, s = t & 7;
            const uint32_t u0 = w[W_C + 3 * g], u1 = w[W_C + 3 * g + 1], u2 = w[W_C + 3 * g + 2];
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
        return (SC == 1u) ? (c + DELTA * fv) : (SC * c + DELTA * fv);
    }
}

template <int CODE_IDX, bool USE_LDS>
__device__ __forceinline__ void decode_half_u32(const uint32_t* w, int f, int half, uint32_t& a0, uint32_t& a1) {
    auto rd = [&](int idx) -> uint32_t {
        if constexpr (USE_LDS) return w[idx];
        else return nt_load_u32(w + idx);
    };
    using M = CodeMetaHip<CODE_IDX>;
    if constexpr (M::kFam == 16) {
        constexpr int WORDS = M::kKs / 2;
        constexpr int TOTAL_BITS = 32 * WORDS;
        int b = (f + 1) * M::kKs - 32;
        if (b < 0) b += TOTAL_BITS;
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == WORDS) ? 0 : (i0 + 1);
        const uint32_t x = fshl32(rd(i0), rd(i1), b & 31);
        const uint32_t a = x * k0_mul(f & 3);
        const uint32_t s = M::kT ? (a - ((a >> 1) & 0x55555555u)) : a;
        const int sh = half ? 4 : 0;
        a0 = (s >> sh) & 0x03030303u;
        a1 = (s >> (sh + 2)) & 0x03030303u;
    } else if constexpr (M::kFam == 8) {
        constexpr int WORDS = M::kKs;
        constexpr int TOTAL_BITS = 32 * WORDS;
        const int t = 2 * f + half;
        int b = (t + 1) * M::kKs - 32;
        if (b < 0) b += TOTAL_BITS;
        const int i0 = b >> 5;
        const int i1 = (i0 + 1 == WORDS) ? 0 : (i0 + 1);
        const uint32_t x = fshl32(rd(i0), rd(i1), b & 31);
        const uint32_t a = x * k0_mul(t & 3);
        if constexpr (M::kT) {
            const uint32_t bw = x * k1_mul(t & 3);
            a0 = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
            a1 = bw - 15u * ((bw >> 4) & 0x0F0F0F0Fu);
        } else {
            a0 = a & 0x0F0F0F0Fu;
            a1 = (a >> 4) & 0x0F0F0F0Fu;
        }
    } else if constexpr (M::kFam == 4) {
        const int t0 = 4 * f + (half ? 2 : 0);
        if constexpr (USE_LDS) {
            a0 = split_v4_t_lds<M::kL, M::kKs, M::kF, M::kN, M::kSc, M::kDelta>(w, t0);
            a1 = split_v4_t_lds<M::kL, M::kKs, M::kF, M::kN, M::kSc, M::kDelta>(w, t0 + 1);
        } else {
            a0 = split_v4_t_nt<M::kL, M::kKs, M::kF, M::kN, M::kSc, M::kDelta>(w, t0);
            a1 = split_v4_t_nt<M::kL, M::kKs, M::kF, M::kN, M::kSc, M::kDelta>(w, t0 + 1);
        }
    } else {
        const int base = 4 * f + (half ? 2 : 0);
        a0 = rd(base);
        a1 = rd(base + 1);
    }
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
template <int CODE_IDX>
__device__ __forceinline__ void decode_wmma_b_u8_halfwave(const uint32_t* tw, int lane16, int parity, uint32_t (&bw)[4]) {
    uint32_t a0, a1;
    decode_half_u32<CODE_IDX, false>(tw, lane16, parity, a0, a1);
    const uint32_t o0 = swap_wave_halves(a0);
    const uint32_t o1 = swap_wave_halves(a1);
    bw[0] = parity ? o0 : a0;
    bw[1] = parity ? o1 : a1;
    bw[2] = parity ? a0 : o0;
    bw[3] = parity ? a1 : o1;
}
#endif

// Register-only 16-code tile reader (0 weight LDS, 0 wave barriers; Apache-2.0 Crucible Fitq2TileReader).
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
struct Fitq2StepState {
    uint32_t w_prev, w_cur, sh, k0, k1;
    uint32_t f_idx0, f_sh0, f_m0, f_idx1, f_sh1, f_m1;
};

template <int CODE_IDX>
__device__ __forceinline__ Fitq2StepState fitq2_prepare_step_v4(uint32_t t) {
    using M = CodeMetaHip<CODE_IDX>;
    constexpr uint32_t Wc = 2u * M::kKs;
    const uint32_t end = uint32_t(M::kKs) * (t + 1u);
    const uint32_t w = (end - 1u) >> 5u;
    const uint32_t w_prev = (w > 0u) ? (w - 1u) : (Wc - 1u);
    const uint32_t sh = ((w + 1u) << 5u) - end;
    const uint32_t k0 = k0_mul(int(t & 3u));
    const uint32_t k1 = k1_mul(int(t & 3u));
    uint32_t idx0 = Wc, sh0 = 0u, m0 = 0u, idx1 = Wc, sh1 = 0u, m1 = 0u;
    if constexpr (M::kF == 1) {
        idx0 = Wc + (t >> 3u);
        sh0 = t & 7u;
        m0 = 0x01010101u;
    } else if constexpr (M::kF == 2) {
        idx0 = Wc + (t >> 2u);
        sh0 = (t & 3u) << 1u;
        m0 = 0x03030303u;
    } else if constexpr (M::kF == 3) {
        const uint32_t base = Wc + 3u * (t >> 3u);
        const uint32_t s = t & 7u;
        if (s < 6u) { idx0 = base + (s >> 1u); sh0 = (s & 1u) ? 3u : 0u; m0 = 0x07070707u; }
        else if (s == 6u) { idx0 = base; sh0 = 6u; m0 = 0x03030303u; idx1 = base + 1u; sh1 = 4u; m1 = 0x04040404u; }
        else { idx0 = base + 1u; sh0 = 7u; m0 = 0x01010101u; idx1 = base + 2u; sh1 = 5u; m1 = 0x06060606u; }
    } else if constexpr (M::kF == 4) {
        idx0 = Wc + (t >> 1u);
        sh0 = (t & 1u) << 2u;
        m0 = 0x0F0F0F0Fu;
    }
    return {w_prev, w, sh, k0, k1, idx0, sh0, m0, idx1, sh1, m1};
}

template <int CODE_IDX>
__device__ __forceinline__ uint32_t fitq2_decode4_step_v4(uint32_t x, uint32_t fine, const Fitq2StepState& st) {
    using M = CodeMetaHip<CODE_IDX>;
    if constexpr (M::kL < 32) x &= (0xFFFFFFFFu >> (32u - uint32_t(M::kL)));
    const uint32_t p = x * st.k0;
    uint32_t c = (p & 0x0F0F0F0Fu) + ((p >> 4u) & 0x0F0F0F0Fu);
    if constexpr (M::kN >= 3) {
        const uint32_t q = x * st.k1;
        c += q & 0x0F0F0F0Fu;
        if constexpr (M::kN == 4) c += (q >> 4u) & 0x0F0F0F0Fu;
    }
    if constexpr (M::kF == 0) return c;
    return uint32_t(M::kSc) * c + uint32_t(M::kDelta) * fine;
}

template <int CODE_IDX, int kCols, int FAM = CodeMetaHip<CODE_IDX>::kFam>
struct Fitq2TileReader;

// SplitV4 family (fq1p75..fq6)
template <int CODE_IDX, int kCols>
struct Fitq2TileReader<CODE_IDX, kCols, 4> {
    using M = CodeMetaHip<CODE_IDX>;
    static constexpr uint32_t kFineWords = (M::kF == 0) ? 0u : ((M::kF == 3) ? 3u : 1u);
    static constexpr uint32_t kLoadWords = 3u + kFineWords;
    struct Words { uint32_t v[kLoadWords]; };
    Fitq2StepState step0, step1;
    uint32_t at[kLoadWords];
    Words cur[kCols]{};
    const uint32_t* col_ptr[kCols];
    size_t tk_stride;
    uint32_t left;
    AmgF16x2 shift;
    bool same_word, split;

    __device__ __forceinline__ Fitq2TileReader(const uint32_t* const (&ptrs)[kCols], size_t stride_u32, uint32_t tiles)
        : step0(fitq2_prepare_step_v4<CODE_IDX>((threadIdx.x & 15u) * 4u + ((threadIdx.x >> 4u) & 1u) * 2u)),
          step1(fitq2_prepare_step_v4<CODE_IDX>((threadIdx.x & 15u) * 4u + ((threadIdx.x >> 4u) & 1u) * 2u + 1u)),
          tk_stride(stride_u32), left(tiles) {
        #pragma unroll
        for (int j = 0; j < kCols; ++j) col_ptr[j] = ptrs[j];
        const _Float16 s = static_cast<_Float16>(-512.0f - 0.5f * float(M::kCentreX2));
        shift = AmgF16x2{s, s};
        same_word = (step0.w_cur == step1.w_cur);
        split = (step0.f_m1 != 0u);
        at[0] = 4u * (same_word ? step1.w_prev : step0.w_prev);
        at[1] = 4u * step1.w_prev;
        at[2] = 4u * step1.w_cur;
        if constexpr (kFineWords > 0u) at[3] = 4u * step0.f_idx0;
        if constexpr (kFineWords == 3u) {
            at[4] = 4u * (split ? step0.f_idx1 : step0.f_idx0);
            at[5] = 4u * (step1.f_m1 != 0u ? step1.f_idx1 : step1.f_idx0);
        }
        if (left > 0u) load_all(cur);
    }
    __device__ __forceinline__ void load_all(Words (&words)[kCols]) const {
        #pragma unroll
        for (int j = 0; j < kCols; ++j)
            #pragma unroll
            for (uint32_t i = 0u; i < kLoadWords; ++i)
                words[j].v[i] = read_at_v<uint32_t>(col_ptr[j], at[i]);
    }
    __device__ __forceinline__ void next_half(uint4 (&out)[kCols]) {
        Words ahead[kCols]{};
        #pragma unroll
        for (int j = 0; j < kCols; ++j) col_ptr[j] += tk_stride;
        if (--left > 0u) load_all(ahead);
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            const uint32_t* w = cur[j].v;
            uint32_t f0 = 0u, f1 = 0u;
            if constexpr (kFineWords == 1u) {
                f0 = (w[3] >> step0.f_sh0) & step0.f_m0;
                f1 = (w[3] >> step1.f_sh0) & step1.f_m0;
            } else if constexpr (kFineWords == 3u) {
                f0 = ((w[3] >> step0.f_sh0) & step0.f_m0) | ((w[4] >> step0.f_sh1) & step0.f_m1);
                f1 = (((split ? w[4] : w[3]) >> step1.f_sh0) & step1.f_m0) | ((w[5] >> step1.f_sh1) & step1.f_m1);
            }
            const uint32_t x0 = __builtin_amdgcn_alignbit(w[0], same_word ? w[2] : w[1], step0.sh);
            const uint32_t x1 = __builtin_amdgcn_alignbit(w[1], w[2], step1.sh);
            const uint2 a = to_fp16_0213(fitq2_decode4_step_v4<CODE_IDX>(x0, f0, step0), shift);
            const uint2 b = to_fp16_0213(fitq2_decode4_step_v4<CODE_IDX>(x1, f1, step1), shift);
            out[j] = make_uint4(a.x, a.y, b.x, b.y);
            cur[j] = ahead[j];
        }
    }
    __device__ __forceinline__ void next_full(AmgF16x16 (&out)[kCols]) {
        const bool upper = (threadIdx.x & 16u) != 0u;
        uint4 own[kCols];
        next_half(own);
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            const uint32_t v[4] = {own[j].x, own[j].y, own[j].z, own[j].w};
            uint32_t bw[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t other = swap_wave_halves(v[i]);
                bw[i] = upper ? other : v[i];
                bw[i + 4] = upper ? v[i] : other;
            }
            out[j] = __builtin_bit_cast(AmgF16x16, bw);
        }
    }
};

// TrellisV8 family (fq1, fq1p25, fq1p5)
template <int CODE_IDX, int kCols>
struct Fitq2TileReader<CODE_IDX, kCols, 8> {
    using M = CodeMetaHip<CODE_IDX>;
    static constexpr uint32_t Wc = uint32_t(M::kKs);
    uint32_t at0, at1, sh, km0, km1;
    uint2 cur[kCols]{};
    const uint32_t* col_ptr[kCols];
    size_t tk_stride;
    uint32_t left;
    AmgF16x2 shift;

    __device__ __forceinline__ Fitq2TileReader(const uint32_t* const (&ptrs)[kCols], size_t stride_u32, uint32_t tiles)
        : tk_stride(stride_u32), left(tiles) {
        const uint32_t t = (threadIdx.x & 15u) * 2u + ((threadIdx.x >> 4u) & 1u);
        const uint32_t end = Wc * (t + 1u);
        const uint32_t w = (end - 1u) >> 5u;
        const uint32_t wp = (w > 0u) ? (w - 1u) : (Wc - 1u);
        at0 = 4u * wp;
        at1 = 4u * w;
        sh = ((w + 1u) << 5u) - end;
        km0 = k0_mul(int(t & 3u));
        km1 = k1_mul(int(t & 3u));
        const _Float16 s = static_cast<_Float16>(-512.0f - 0.5f * float(M::kCentreX2));
        shift = AmgF16x2{s, s};
        #pragma unroll
        for (int j = 0; j < kCols; ++j) col_ptr[j] = ptrs[j];
        if (left > 0u) load_all(cur);
    }
    __device__ __forceinline__ void load_all(uint2 (&words)[kCols]) const {
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            words[j].x = read_at_v<uint32_t>(col_ptr[j], at0);
            words[j].y = read_at_v<uint32_t>(col_ptr[j], at1);
        }
    }
    __device__ __forceinline__ void next_half(uint4 (&out)[kCols]) {
        uint2 ahead[kCols]{};
        #pragma unroll
        for (int j = 0; j < kCols; ++j) col_ptr[j] += tk_stride;
        if (--left > 0u) load_all(ahead);
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            const uint32_t x = __builtin_amdgcn_alignbit(cur[j].x, cur[j].y, sh);
            const uint32_t a = x * km0;
            uint32_t c0, c1;
            if constexpr (M::kT) {
                const uint32_t bw = x * km1;
                c0 = a - 15u * ((a >> 4u) & 0x0F0F0F0Fu);
                c1 = bw - 15u * ((bw >> 4u) & 0x0F0F0F0Fu);
            } else {
                c0 = a & 0x0F0F0F0Fu;
                c1 = (a >> 4u) & 0x0F0F0F0Fu;
            }
            const uint2 p0 = to_fp16_0213(c0, shift);
            const uint2 p1 = to_fp16_0213(c1, shift);
            out[j] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            cur[j] = ahead[j];
        }
    }
    __device__ __forceinline__ void next_full(AmgF16x16 (&out)[kCols]) {
        const bool upper = (threadIdx.x & 16u) != 0u;
        uint4 own[kCols];
        next_half(own);
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            const uint32_t v[4] = {own[j].x, own[j].y, own[j].z, own[j].w};
            uint32_t bw[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t other = swap_wave_halves(v[i]);
                bw[i] = upper ? other : v[i];
                bw[i + 4] = upper ? v[i] : other;
            }
            out[j] = __builtin_bit_cast(AmgF16x16, bw);
        }
    }
};

// TrellisV16 family (fq0p5, fq0p75)
template <int CODE_IDX, int kCols>
struct Fitq2TileReader<CODE_IDX, kCols, 16> {
    using M = CodeMetaHip<CODE_IDX>;
    static constexpr uint32_t Wc = uint32_t(M::kKs / 2);
    uint32_t at0, at1, sh, km0, rsh;
    uint2 cur[kCols]{};
    const uint32_t* col_ptr[kCols];
    size_t tk_stride;
    uint32_t left;
    AmgF16x2 shift;

    __device__ __forceinline__ Fitq2TileReader(const uint32_t* const (&ptrs)[kCols], size_t stride_u32, uint32_t tiles)
        : tk_stride(stride_u32), left(tiles) {
        const uint32_t f = threadIdx.x & 15u;
        const uint32_t end = uint32_t(M::kKs) * (f + 1u);
        const uint32_t w = (end - 1u) >> 5u;
        const uint32_t wp = (w > 0u) ? (w - 1u) : (Wc - 1u);
        at0 = 4u * wp;
        at1 = 4u * w;
        sh = ((w + 1u) << 5u) - end;
        km0 = k0_mul(int(f & 3u));
        rsh = ((threadIdx.x >> 4u) & 1u) ? 4u : 0u;
        const _Float16 s = static_cast<_Float16>(-512.0f - 0.5f * float(M::kCentreX2));
        shift = AmgF16x2{s, s};
        #pragma unroll
        for (int j = 0; j < kCols; ++j) col_ptr[j] = ptrs[j];
        if (left > 0u) load_all(cur);
    }
    __device__ __forceinline__ void load_all(uint2 (&words)[kCols]) const {
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            words[j].x = read_at_v<uint32_t>(col_ptr[j], at0);
            words[j].y = read_at_v<uint32_t>(col_ptr[j], at1);
        }
    }
    __device__ __forceinline__ void next_half(uint4 (&out)[kCols]) {
        uint2 ahead[kCols]{};
        #pragma unroll
        for (int j = 0; j < kCols; ++j) col_ptr[j] += tk_stride;
        if (--left > 0u) load_all(ahead);
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            const uint32_t x = __builtin_amdgcn_alignbit(cur[j].x, cur[j].y, sh);
            const uint32_t a = x * km0;
            const uint32_t s = M::kT ? (a - ((a >> 1u) & 0x55555555u)) : a;
            const uint2 p0 = to_fp16_0213((s >> rsh) & 0x03030303u, shift);
            const uint2 p1 = to_fp16_0213((s >> (rsh + 2u)) & 0x03030303u, shift);
            out[j] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            cur[j] = ahead[j];
        }
    }
    __device__ __forceinline__ void next_full(AmgF16x16 (&out)[kCols]) {
        const bool upper = (threadIdx.x & 16u) != 0u;
        uint4 own[kCols];
        next_half(own);
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            const uint32_t v[4] = {own[j].x, own[j].y, own[j].z, own[j].w};
            uint32_t bw[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t other = swap_wave_halves(v[i]);
                bw[i] = upper ? other : v[i];
                bw[i + 4] = upper ? v[i] : other;
            }
            out[j] = __builtin_bit_cast(AmgF16x16, bw);
        }
    }
};

// plain8 family (CODE_IDX == 15)
template <int CODE_IDX, int kCols>
struct Fitq2TileReader<CODE_IDX, kCols, 0> {
    uint32_t at0;
    uint2 cur[kCols]{};
    const uint32_t* col_ptr[kCols];
    size_t tk_stride;
    uint32_t left;
    AmgF16x2 shift;

    __device__ __forceinline__ Fitq2TileReader(const uint32_t* const (&ptrs)[kCols], size_t stride_u32, uint32_t tiles)
        : tk_stride(stride_u32), left(tiles) {
        const uint32_t f = threadIdx.x & 15u;
        const uint32_t half = (threadIdx.x >> 4u) & 1u;
        at0 = 4u * (4u * f + 2u * half);
        const _Float16 s = static_cast<_Float16>(-512.0f - 128.0f);
        shift = AmgF16x2{s, s};
        #pragma unroll
        for (int j = 0; j < kCols; ++j) col_ptr[j] = ptrs[j];
        if (left > 0u) load_all(cur);
    }
    __device__ __forceinline__ void load_all(uint2 (&words)[kCols]) const {
        #pragma unroll
        for (int j = 0; j < kCols; ++j)
            words[j] = read_at_v<uint2>(col_ptr[j], at0);
    }
    __device__ __forceinline__ void next_half(uint4 (&out)[kCols]) {
        uint2 ahead[kCols]{};
        #pragma unroll
        for (int j = 0; j < kCols; ++j) col_ptr[j] += tk_stride;
        if (--left > 0u) load_all(ahead);
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            const uint2 p0 = to_fp16_0213(cur[j].x, shift);
            const uint2 p1 = to_fp16_0213(cur[j].y, shift);
            out[j] = make_uint4(p0.x, p0.y, p1.x, p1.y);
            cur[j] = ahead[j];
        }
    }
    __device__ __forceinline__ void next_full(AmgF16x16 (&out)[kCols]) {
        const bool upper = (threadIdx.x & 16u) != 0u;
        uint4 own[kCols];
        next_half(own);
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            const uint32_t v[4] = {own[j].x, own[j].y, own[j].z, own[j].w};
            uint32_t bw[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t other = swap_wave_halves(v[i]);
                bw[i] = upper ? other : v[i];
                bw[i + 4] = upper ? v[i] : other;
            }
            out[j] = __builtin_bit_cast(AmgF16x16, bw);
        }
    }
};

// 8 adjacent output-major FITQ 2.0 tiles (128 K elements), handling ALL 16 codes incl. 64 B tails
// for fq0p75 (WORDS=6), fq1p25 (WORDS=10), and fq1p75 (WORDS=14).
template <int CODE_IDX>
struct Fitq2Chunk128 {
    static constexpr int kTileWords = CodeMetaHip<CODE_IDX>::kWords;
    static constexpr int kWords = 8 * kTileWords;
    static constexpr int kBytes = kWords * 4;
    static constexpr int kFull128 = kBytes / 512;
    static constexpr int kRem = kBytes % 512;
    static constexpr bool kHas64 = kRem >= 256;
    static constexpr bool kHas32 = (kRem % 256) >= 128;
    static constexpr bool kHas16 = (kRem % 128) == 64;

    U32x4Pod full[kFull128 > 0 ? kFull128 : 1];
    U32x2Pod tail64;
    uint32_t tail32;
    uint32_t tail16;

    __device__ __forceinline__ void load(__amdgpu_buffer_rsrc_t rs, int lane, int step) {
        const uint32_t base = uint32_t(step) * kBytes;
        #pragma unroll
        for (int i = 0; i < kFull128; ++i)
            full[i] = load_slc_b128(rs, base + uint32_t(lane * 16 + i * 512), 0u);
        uint32_t off = base + uint32_t(kFull128 * 512);
        if constexpr (kHas64) {
            tail64 = load_slc_b64(rs, off + uint32_t(lane * 8), 0u);
            off += 256u;
        }
        if constexpr (kHas32) {
            tail32 = load_slc_b32(rs, off + uint32_t(lane * 4), 0u);
            off += 128u;
        }
        if constexpr (kHas16) {
            tail16 = (lane < 16) ? load_slc_b32(rs, off + uint32_t(lane * 4), 0u) : 0u;
        }
    }
    __device__ __forceinline__ void store(uint32_t* dst, int lane) const {
        #pragma unroll
        for (int i = 0; i < kFull128; ++i)
            reinterpret_cast<uint4*>(dst)[i * 32 + lane] = make_uint4(full[i].x, full[i].y, full[i].z, full[i].w);
        int woff = kFull128 * 128;
        if constexpr (kHas64) {
            reinterpret_cast<uint2*>(dst + woff)[lane] = make_uint2(tail64.x, tail64.y);
            woff += 64;
        }
        if constexpr (kHas32) {
            dst[woff + lane] = tail32;
            woff += 32;
        }
        if constexpr (kHas16) {
            if (lane < 16) dst[woff + lane] = tail16;
        }
    }
};
#endif

// A16 activation prep: sign flip + optional WHT-128 + FP16 (0,2,1,3) layout with x_pitch L1 stride pad.
__global__ void __launch_bounds__(32) fitq2_prepare_f16_0213_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ suh_bits,
    uint16_t* __restrict__ x_f16,
    int cols_k,
    int x_pitch,
    int rot_in) {
    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c0 = blk * 128 + lane * 4;
    const float* xp = x + static_cast<size_t>(row) * static_cast<size_t>(cols_k) + c0;
    float v[4] = {xp[0], xp[1], xp[2], xp[3]};
    if (suh_bits != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (read_bit(suh_bits, c0 + j)) v[j] = -v[j];
        }
    }
    if (rot_in == 128) {
        // Inline Wave32 WHT-128 (0 bytes LDS)
        { float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b; }
        { float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b; }
        for (int mask = 1; mask < 32; mask <<= 1) {
            const bool hi = (lane & mask) != 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float peer = __shfl_xor(v[j], mask, 32);
                v[j] = hi ? (peer - v[j]) : (v[j] + peer);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] *= kHadNorm128;
    }
    uint16_t h[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] = __half_as_ushort(__float2half_rn(v[j]));
    }
    uint16_t* dst = x_f16 + static_cast<size_t>(row) * static_cast<size_t>(x_pitch) + c0;
    *reinterpret_cast<uint2*>(dst) = make_uint2(
        uint32_t(h[0]) | (uint32_t(h[2]) << 16),
        uint32_t(h[1]) | (uint32_t(h[3]) << 16));
}

// A16 coalesced double-buffered Wave32 GEMV (R in {1, 2, 4, 8}; 0 spills).
template <int CODE_IDX, int R>
__device__ __forceinline__ void fitq2_gemv_a16_dot(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint16_t* __restrict__ xh,
    int x_pitch,
    float* __restrict__ dst,
    int row_width,
    int m_valid,
    int cols_k,
    int tn_local,
    int nt_begin,
    int nt_end,
    uint32_t* wt,
    uint32_t* xs) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using M = CodeMetaHip<CODE_IDX>;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
    const int f = lane & 15;
    const int half = lane >> 4;
    const int n_tiles_total = nt_end - nt_begin;
    const int b = nt_begin + tn_local;
    const int b_safe = (tn_local < n_tiles_total) ? b : nt_begin;
    const int span = cols_k >> 7;
    const _Float16 sh = static_cast<_Float16>(-512.0f - 0.5f * float(M::kCentreX2));
    const AmgF16x2 shift{sh, sh};
    float acc[R]{};

    constexpr bool local = (R == 1);
    const int loader = local ? 0 : wave;
    if constexpr (local) xs += wave * 64;
    const int load_r = (loader < m_valid) ? loader : 0;
    const uint2* input = reinterpret_cast<const uint2*>(xh + static_cast<size_t>(load_r) * static_cast<size_t>(x_pitch));
    uint2 activation{};
    if (loader < R) activation = input[lane];

    Fitq2Chunk128<CODE_IDX> chunk, next;
    const uint32_t* tile_base = tiles + static_cast<size_t>(b_safe) * static_cast<size_t>(span) * static_cast<size_t>(chunk.kWords);
    const auto rs = make_buf_rsrc(tile_base, uint32_t(span * chunk.kWords * sizeof(uint32_t)));
    chunk.load(rs, lane, 0);
    if (span > 1) {
        __builtin_amdgcn_sched_barrier(0);
        next.load(rs, lane, 1);
        __builtin_amdgcn_sched_barrier(0);
    }

    for (int step = 0; step < span; ++step) {
        chunk.store(wt, lane);
        if (loader < R) reinterpret_cast<uint2*>(xs)[loader * 32 + lane] = activation;
        if constexpr (local) wave_sync();
        else group_sync();

        if (step + 1 < span && loader < R) activation = input[(step + 1) * 32 + lane];
        chunk = next;
        if (step + 2 < span) {
            next.load(rs, lane, step + 2);
            __builtin_amdgcn_sched_barrier(0);
        }

        #pragma clang loop unroll_count(2)
        for (int t = 0; t < 8; ++t) {
            uint32_t a0, a1;
            decode_half_u32<CODE_IDX, true>(wt + t * M::kWords, f, half, a0, a1);
            const uint2 p0 = to_fp16_0213(a0, shift);
            const uint2 p1 = to_fp16_0213(a1, shift);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint4 x4 = *reinterpret_cast<const uint4*>(xs + r * 64 + t * 8 + half * 4);
                acc[r] = dot2_f16(p0.x, x4.x, acc[r]);
                acc[r] = dot2_f16(p0.y, x4.y, acc[r]);
                acc[r] = dot2_f16(p1.x, x4.z, acc[r]);
                acc[r] = dot2_f16(p1.y, x4.w, acc[r]);
            }
        }
        if constexpr (local) wave_sync();
        else group_sync();
    }

    constexpr float unit = __builtin_bit_cast(float, M::kUnit);
    const int global_col = 16 * b_safe + f;
    const int local_col = 16 * tn_local + f;
    const float sc = (!half && tn_local < n_tiles_total) ? (unit * srow[global_col]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = acc[r] + __shfl_xor(acc[r], 16, 32);
        if (!half && r < m_valid && tn_local < n_tiles_total) {
            dst[static_cast<size_t>(r) * static_cast<size_t>(row_width) + static_cast<size_t>(local_col)] = v * sc;
        }
    }
#else
    (void)tiles; (void)srow; (void)xh; (void)x_pitch; (void)dst; (void)row_width;
    (void)m_valid; (void)cols_k; (void)tn_local; (void)nt_begin; (void)nt_end; (void)wt; (void)xs;
#endif
}

template <int CODE_IDX, int R>
__global__ void __launch_bounds__(256) fitq2_gemv_a16_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint16_t* __restrict__ xh,
    int x_pitch,
    float* __restrict__ dst,
    int row_width,
    int m_cnt,
    int cols_k,
    int nt_begin,
    int nt_end) {
    alignas(16) __shared__ uint32_t weights[8][8 * CodeMetaHip<CODE_IDX>::kWords];
    alignas(16) __shared__ uint32_t xs[8 * 64];
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int tn_local = static_cast<int>(blockIdx.x) * 8 + wave;
    const int m0 = static_cast<int>(blockIdx.y) * R;
    const int valid = (m_cnt - m0 < R) ? (m_cnt - m0) : R;
    if (valid <= 0) return;
    fitq2_gemv_a16_dot<CODE_IDX, R>(
        tiles, srow,
        xh + static_cast<size_t>(m0) * static_cast<size_t>(x_pitch),
        x_pitch,
        dst + static_cast<size_t>(m0) * static_cast<size_t>(row_width),
        row_width, valid, cols_k, tn_local, nt_begin, nt_end, weights[wave], xs);
}

// 1-wave register-only A16 WMMA for small M (1..64, 0 bytes LDS, 0 barriers, 0 spills).
template <int CODE_IDX, int kBlocks, int kCols>
__global__ void __launch_bounds__(32) fitq2_wmma_a16_1w_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint16_t* __restrict__ xh,
    int x_pitch,
    float* __restrict__ dst,
    int row_width,
    int m_cnt,
    int cols_k,
    int nt_begin,
    int nt_end) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using M = CodeMetaHip<CODE_IDX>;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = lane & 15;
    const int half = lane >> 4;
    const int k_tiles = cols_k >> 4;
    const int tn0_local = static_cast<int>(blockIdx.x) * kCols;
    const int tn0 = nt_begin + tn0_local;
    const int m0 = static_cast<int>(blockIdx.y) * (16 * kBlocks);
    if (tn0 >= nt_end || m0 >= m_cnt) return;

    const uint32_t* ptrs[kCols];
    #pragma unroll
    for (int j = 0; j < kCols; ++j) {
        const int tn = (tn0 + j < nt_end) ? (tn0 + j) : (nt_end - 1);
        ptrs[j] = tiles + static_cast<size_t>(tn) * static_cast<size_t>(k_tiles) * static_cast<size_t>(M::kWords);
    }
    Fitq2TileReader<CODE_IDX, kCols> reader(ptrs, M::kWords, uint32_t(k_tiles));

    const uint16_t* xbase = xh + static_cast<size_t>(m0) * static_cast<size_t>(x_pitch);
    uint32_t xo[kBlocks];
    #pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int r = (m0 + 16 * b + row < m_cnt) ? (16 * b + row) : (m_cnt - m0 - 1);
        xo[b] = uint32_t(r) * uint32_t(x_pitch) * 2u;
    }
    const int live_blocks = (m_cnt - m0 + 15) >> 4;

    AmgF32x8 acc[kBlocks][kCols]{};
    for (int tk = 0; tk < k_tiles; ++tk) {
        AmgF16x16 w[kCols];
        reader.next_full(w);
        const uint16_t* xtk = xbase + static_cast<size_t>(tk) * 16u;
        AmgF16x16 xb = read_at_v<AmgF16x16>(xtk, xo[0]);
        #pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            if (b >= live_blocks) break;
            const AmgF16x16 xb_next = (b + 1 < kBlocks && b + 1 < live_blocks)
                ? read_at_v<AmgF16x16>(xtk, xo[b + 1])
                : AmgF16x16{};
            #pragma unroll
            for (int c = 0; c < kCols; ++c)
                acc[b][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xb, w[c], acc[b][c]);
            xb = xb_next;
        }
    }

    constexpr float unit = __builtin_bit_cast(float, M::kUnit);
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int tn = tn0 + c;
        if (tn >= nt_end) continue;
        const int global_col = 16 * tn + row;
        const int local_col = 16 * (tn0_local + c) + row;
        const float sc = unit * srow[global_col];
        #pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            if (b >= live_blocks) break;
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                const int mr = m0 + 16 * b + 2 * z + half;
                if (mr < m_cnt) {
                    dst[static_cast<size_t>(mr) * static_cast<size_t>(row_width) + static_cast<size_t>(local_col)] =
                        acc[b][c][z] * sc;
                }
            }
        }
    }
#else
    (void)tiles; (void)srow; (void)xh; (void)x_pitch; (void)dst; (void)row_width;
    (void)m_cnt; (void)cols_k; (void)nt_begin; (void)nt_end;
#endif
}

// Cooperative 4/8-wave shared-weight A16 Prefill WMMA (Apache-2.0 Crucible Round 10, 0 weight LDS, 0 spills).
template <int CODE_IDX, int kWaves, int kCols>
__global__ void __launch_bounds__(kWaves * 32) fitq2_wmma_a16_shared_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint16_t* __restrict__ xh,
    int x_pitch,
    float* __restrict__ dst,
    int row_width,
    int m_cnt,
    int cols_k,
    int nt_begin,
    int nt_end) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using M = CodeMetaHip<CODE_IDX>;
    constexpr int kBlocks = 2;
    alignas(16) __shared__ uint4 s_w[2][kWaves][kCols][16][2];

    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = lane & 15;
    const int half = lane >> 4;
    const int k_tiles = cols_k >> 4;
    const int tn0_local = static_cast<int>(blockIdx.x) * kCols;
    const int tn0 = nt_begin + tn0_local;
    const int m0 = (static_cast<int>(blockIdx.y) * kWaves + wave) * (16 * kBlocks);
    const int phases = (k_tiles + kWaves - 1) / kWaves;
    if (tn0 >= nt_end) return;

    const uint32_t* ptrs[kCols];
    #pragma unroll
    for (int j = 0; j < kCols; ++j) {
        const int tn = (tn0 + j < nt_end) ? (tn0 + j) : (nt_end - 1);
        ptrs[j] = tiles + (static_cast<size_t>(tn) * static_cast<size_t>(k_tiles) + static_cast<size_t>(wave)) * static_cast<size_t>(M::kWords);
    }
    const uint32_t my_tiles = (k_tiles > wave) ? uint32_t((k_tiles - wave + kWaves - 1) / kWaves) : 0u;
    Fitq2TileReader<CODE_IDX, kCols> reader(ptrs, static_cast<size_t>(kWaves) * static_cast<size_t>(M::kWords), my_tiles);

    auto decode_phase = [&](int phase) {
        if (phase * kWaves + wave >= k_tiles) return;
        uint4 out[kCols];
        reader.next_half(out);
        #pragma unroll
        for (int j = 0; j < kCols; ++j) s_w[phase & 1][wave][j][row][half] = out[j];
    };

    const int blk_m0 = static_cast<int>(blockIdx.y) * kWaves * 16 * kBlocks;
    const uint16_t* xbase = xh + static_cast<size_t>(blk_m0) * static_cast<size_t>(x_pitch);
    uint32_t xo[kBlocks];
    #pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int r = (m0 + 16 * b + row < m_cnt) ? (m0 + 16 * b + row) : (m_cnt - 1);
        xo[b] = uint32_t(r - blk_m0) * uint32_t(x_pitch) * 2u;
    }

    AmgF32x8 acc[kBlocks][kCols]{};
    decode_phase(0);
    for (int phase = 0; phase < phases; ++phase) {
        group_sync();
        if (phase + 1 < phases) decode_phase(phase + 1);
        if (m0 < m_cnt) {
            const bool full_phase = (phase + 1 < phases) || ((k_tiles & (kWaves - 1)) == 0);
            const int s_end = full_phase ? kWaves : (k_tiles - phase * kWaves);
            AmgF16x16 xs[kBlocks];
            #pragma unroll
            for (int b = 0; b < kBlocks; ++b)
                xs[b] = read_at_v<AmgF16x16>(xbase + static_cast<size_t>(phase * kWaves) * 16u, xo[b]);
            for (int s = 0; s < s_end; ++s) {
                AmgF16x16 xs_next[kBlocks];
                if (s + 1 < s_end) {
                    #pragma unroll
                    for (int b = 0; b < kBlocks; ++b)
                        xs_next[b] = read_at_v<AmgF16x16>(xbase + static_cast<size_t>(phase * kWaves + s + 1) * 16u, xo[b]);
                }
                AmgF16x16 bw[kCols];
                #pragma unroll
                for (int j = 0; j < kCols; ++j) {
                    const uint4 lo = s_w[phase & 1][s][j][row][0];
                    const uint4 hi = s_w[phase & 1][s][j][row][1];
                    const uint32_t raw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    bw[j] = __builtin_bit_cast(AmgF16x16, raw);
                }
                #pragma unroll
                for (int b = 0; b < kBlocks; ++b) {
                    #pragma unroll
                    for (int j = 0; j < kCols; ++j)
                        acc[b][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xs[b], bw[j], acc[b][j]);
                }
                #pragma unroll
                for (int b = 0; b < kBlocks; ++b) xs[b] = xs_next[b];
            }
        }
    }

    if (m0 >= m_cnt) return;
    constexpr float unit = __builtin_bit_cast(float, M::kUnit);
    #pragma unroll
    for (int j = 0; j < kCols; ++j) {
        const int tn = tn0 + j;
        if (tn >= nt_end) continue;
        const int global_col = 16 * tn + row;
        const int local_col = 16 * (tn0_local + j) + row;
        const float sc = unit * srow[global_col];
        #pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            if (m0 + 16 * b >= m_cnt) break;
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                const int r = m0 + 16 * b + 2 * z + half;
                if (r < m_cnt) {
                    dst[static_cast<size_t>(r) * static_cast<size_t>(row_width) + static_cast<size_t>(local_col)] =
                        acc[b][j][z] * sc;
                }
            }
        }
    }
#else
    (void)tiles; (void)srow; (void)xh; (void)x_pitch; (void)dst; (void)row_width;
    (void)m_cnt; (void)cols_k; (void)nt_begin; (void)nt_end;
#endif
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
            decode_wmma_b_u8_halfwave<CODE_IDX>(tw, lane16, parity, b_u8x16);
#else
            decode_row_u32<CODE_IDX>(tw, lane16, b_u8x16);
#endif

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

// Cooperative 8-wave double-buffered shared-weight Wave32 IU8 WMMA prefill kernel (0-bit exact vs scalar).
// When kWaves == 8 and a8_block == 128, each double-buffered phase is exactly one kb block (8 x 16 = 128 K).
// With kWaves=8, kCols=2, RM=2: 256 tokens x 32 output rows per CTA, 16 KiB LDS, 8x fewer weight decodes.
template <int CODE_IDX, int kWaves, int kCols, int RM>
__global__ void __launch_bounds__(kWaves * 32) fitq2_wmma_a8_shared_kernel(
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
    alignas(16) __shared__ uint4 s_w[2][kWaves][kCols][32];

    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int lane16 = lane & 15;
    const int parity = (lane >> 4) & 1;

    const int tn0_local = static_cast<int>(blockIdx.x) * kCols;
    const int tn0 = nt_begin + tn0_local;
    if (tn0 >= nt_end) return;

    const int m0 = (static_cast<int>(blockIdx.y) * kWaves + wave) * (16 * RM);
    const int kt_total = cols_k >> 4;
    const int n_blk = cols_k / a8_block;

    float facc[RM][kCols][8];
    #pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        #pragma unroll
        for (int j = 0; j < kCols; ++j) {
            #pragma unroll
            for (int z = 0; z < 8; ++z) facc[rm][j][z] = 0.0f;
        }
    }

    auto decode_kb = [&](int kb_idx) {
        const int kt = kb_idx * kWaves + wave;
        if (kt < kt_total) {
            #pragma unroll
            for (int j = 0; j < kCols; ++j) {
                const int tn = (tn0 + j < nt_end) ? (tn0 + j) : (nt_end - 1);
                const uint32_t* tw = tiles
                    + (static_cast<size_t>(tn) * static_cast<size_t>(kt_total) + static_cast<size_t>(kt))
                        * static_cast<size_t>(words_per_tile);
                uint32_t bw[4];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
                decode_wmma_b_u8_halfwave<CODE_IDX>(tw, lane16, parity, bw);
#else
                decode_row_u32<CODE_IDX>(tw, lane16, bw);
#endif
                s_w[kb_idx & 1][wave][j][lane] = make_uint4(bw[0], bw[1], bw[2], bw[3]);
            }
        }
    };

    if (n_blk > 0) decode_kb(0);
    for (int kb = 0; kb < n_blk; ++kb) {
        __syncthreads();
        if (kb + 1 < n_blk) decode_kb(kb + 1);
        if (m0 < m_cnt) {
            int32_t iacc[RM][kCols][8];
            #pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                #pragma unroll
                for (int j = 0; j < kCols; ++j) {
                    #pragma unroll
                    for (int z = 0; z < 8; ++z) iacc[rm][j][z] = 0;
                }
            }
            #pragma unroll
            for (int s = 0; s < kWaves; ++s) {
                const int kt = kb * kWaves + s;
                uint32_t bw[kCols][4];
                #pragma unroll
                for (int j = 0; j < kCols; ++j) {
                    const uint4 v = s_w[kb & 1][s][j][lane];
                    bw[j][0] = v.x;
                    bw[j][1] = v.y;
                    bw[j][2] = v.z;
                    bw[j][3] = v.w;
                }
                #pragma unroll
                for (int rm = 0; rm < RM; ++rm) {
                    const int m_row = m0 + 16 * rm + lane16;
                    uint32_t a_i8x16[4] = {0u, 0u, 0u, 0u};
                    if (m_row < m_cnt) {
                        load_u32x4_cached(
                            a8_linear + static_cast<size_t>(m_row) * static_cast<size_t>(cols_k) + kt * 16,
                            a_i8x16);
                    }
                    #pragma unroll
                    for (int j = 0; j < kCols; ++j) {
                        wmma_i32_16x16x16_iu8(a_i8x16, bw[j], iacc[rm][j]);
                    }
                }
            }
            #pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                #pragma unroll
                for (int z = 0; z < 8; ++z) {
                    const int m_row = m0 + 16 * rm + 2 * z + parity;
                    if (m_row < m_cnt) {
                        const size_t b_idx =
                            static_cast<size_t>(m_row) * static_cast<size_t>(n_blk) + static_cast<size_t>(kb);
                        const float sx_v = sx[b_idx];
                        const int32_t c_sa = centre_x2 * sum_a[b_idx];
                        #pragma unroll
                        for (int j = 0; j < kCols; ++j) {
                            const int32_t centered = 2 * iacc[rm][j][z] - c_sa;
                            facc[rm][j][z] = fmaf(static_cast<float>(centered), sx_v, facc[rm][j][z]);
                        }
                    }
                }
            }
        }
    }

    if (m0 >= m_cnt) return;
    const float half_unit = 0.5f * unit;
    #pragma unroll
    for (int j = 0; j < kCols; ++j) {
        const int tn = tn0 + j;
        if (tn >= nt_end) continue;
        const int global_row = tn * 16 + lane16;
        const int local_col = (tn0_local + j) * 16 + lane16;
        const float scale = half_unit * srow[global_row];
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                const int m_row = m0 + 16 * rm + 2 * z + parity;
                if (m_row < m_cnt) {
                    dst[static_cast<size_t>(m_row) * static_cast<size_t>(row_width) + static_cast<size_t>(local_col)] =
                        facc[rm][j][z] * scale;
                }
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        decode_wmma_b_u8_halfwave<CODE_IDX>(tw, lane16, parity, b_u8x16);
#else
        decode_row_u32<CODE_IDX>(tw, lane16, b_u8x16);
#endif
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

// Out-of-place DeltaNet 24x3 / 12x3 row-chunk reorder on device (matches apply_deltanet_reorder).
__global__ void __launch_bounds__(256) fitq2_deltanet_reorder_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int m_cnt,
    int rows_n,
    int ng) {
    const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int total = m_cnt * rows_n;
    if (idx >= total) return;
    const int m = idx / rows_n;
    const int r_in = idx - m * rows_n;
    const int total_chunks = ng * 3;
    const int block = rows_n / total_chunks;
    const int c_in = r_in / block;
    const int off = r_in - c_in * block;
    const int c_out = (c_in % 3) * ng + (c_in / 3);
    dst[static_cast<size_t>(m) * rows_n + static_cast<size_t>(c_out) * block + off] = src[idx];
}

// =================================================================================================
// On-Device Batched FITQ 2.0 MoE Pipeline (0 bytes LDS, 0 scratch spills, Wave32)
// =================================================================================================

struct MoeExpertDesc {
    const uint32_t* tiles;
    const float* srow;
    const uint32_t* svh_bits;
    const uint32_t* svh_zero;
    const uint32_t* suh_bits;
    int32_t words_per_tile;
    int32_t centre_x2;
    float unit;
    float wt;
    int32_t slot_idx;
    int32_t code_idx;
};

struct MoeExpertRaw {
    void* up_slab;
    void* dn_slab;
    int32_t up_code_idx;
    int32_t dn_code_idx;
    int32_t up_words_per_tile;
    int32_t dn_words_per_tile;
    int32_t up_centre_x2;
    int32_t dn_centre_x2;
    float up_unit;
    float dn_unit;
    int32_t row_off;
    int32_t m_rows;
    float m1_wt;
};

__device__ __forceinline__ void wave32_wht128(float (&v)[4], int lane) {
    {
        float a = v[0], b = v[1];
        v[0] = a + b; v[1] = a - b;
        a = v[2]; b = v[3];
        v[2] = a + b; v[3] = a - b;
    }
    {
        float a = v[0], b = v[2];
        v[0] = a + b; v[2] = a - b;
        a = v[1]; b = v[3];
        v[1] = a + b; v[3] = a - b;
    }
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
        v[j] *= kHadNorm128;
    }
}

__device__ __forceinline__ void wave32_quantize_a8_128(
    const float (&v)[4], int lane, int8_t* q8_dst, float* sx_dst, int32_t* sum_dst) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    for (int mask = 1; mask < 32; mask <<= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, mask, 32));
    }
    if (amax == 0.0f) {
        *reinterpret_cast<uint32_t*>(q8_dst + lane * 4) = 0u;
        if (lane == 0) {
            *sx_dst = 0.0f;
            *sum_dst = 0;
        }
        return;
    }
    const float sx = amax / 127.0f;
    const float inv = 127.0f / amax;
    int32_t sum = 0;
    uint32_t packed = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int32_t qi = __float2int_rn(v[j] * inv);
        if (qi < -127) qi = -127;
        if (qi > 127) qi = 127;
        sum += qi;
        packed |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi))) << (8 * j));
    }
    *reinterpret_cast<uint32_t*>(q8_dst + lane * 4) = packed;
    for (int mask = 1; mask < 32; mask <<= 1) {
        sum += __shfl_xor(sum, mask, 32);
    }
    if (lane == 0) {
        *sx_dst = sx;
        *sum_dst = sum;
    }
}

__global__ void __launch_bounds__(32) fitq2_prepare_a8_128_kernel(
    const float* __restrict__ x,
    const uint32_t* __restrict__ suh_bits,
    int8_t* __restrict__ q8_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sum_out,
    int cols_k) {
    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c0 = blk * 128 + lane * 4;
    const float* xp = x + static_cast<size_t>(row) * static_cast<size_t>(cols_k) + c0;
    float v[4] = {xp[0], xp[1], xp[2], xp[3]};
    if (suh_bits != nullptr) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (read_bit(suh_bits, c0 + j)) v[j] = -v[j];
        }
    }
    wave32_wht128(v, lane);
    const int n_blk = cols_k / 128;
    const size_t b_idx = static_cast<size_t>(row) * static_cast<size_t>(n_blk) + static_cast<size_t>(blk);
    wave32_quantize_a8_128(
        v, lane,
        q8_out + static_cast<size_t>(row) * static_cast<size_t>(cols_k) + blk * 128,
        sx_out + b_idx,
        sum_out + b_idx);
}

__global__ void __launch_bounds__(128) fitq2_gather_a8_kernel(
    const int8_t* __restrict__ src_q8,
    const float* __restrict__ src_sx,
    const int32_t* __restrict__ src_sum,
    const int32_t* __restrict__ tok_idx,
    int8_t* __restrict__ dst_q8,
    float* __restrict__ dst_sx,
    int32_t* __restrict__ dst_sum,
    int n_rows,
    int cols_k) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int tok = tok_idx[row];
    const int vec4 = cols_k / 4;
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src_q8 + static_cast<size_t>(tok) * static_cast<size_t>(cols_k));
    uint32_t* d = reinterpret_cast<uint32_t*>(dst_q8 + static_cast<size_t>(row) * static_cast<size_t>(cols_k));
    for (int i = static_cast<int>(threadIdx.x); i < vec4; i += 128) {
        d[i] = s[i];
    }
    const int n_blk = cols_k / 128;
    for (int i = static_cast<int>(threadIdx.x); i < n_blk; i += 128) {
        dst_sx[static_cast<size_t>(row) * n_blk + i] = src_sx[static_cast<size_t>(tok) * n_blk + i];
        dst_sum[static_cast<size_t>(row) * n_blk + i] = src_sum[static_cast<size_t>(tok) * n_blk + i];
    }
}

__global__ void __launch_bounds__(128) fitq2_gather_f32_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    float* __restrict__ dst,
    int n_rows,
    int cols_k) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int tok = tok_idx[row];
    const float* s = src + static_cast<size_t>(tok) * static_cast<size_t>(cols_k);
    float* d = dst + static_cast<size_t>(row) * static_cast<size_t>(cols_k);
    for (int i = static_cast<int>(threadIdx.x); i < cols_k; i += 128) {
        d[i] = s[i];
    }
}

__global__ void __launch_bounds__(32) fitq2_up_epilogue_relu2_a8_128_kernel(
    const float* __restrict__ h_in,
    const uint32_t* const* __restrict__ up_svh_bits,
    const uint32_t* const* __restrict__ up_svh_zero,
    const uint32_t* const* __restrict__ dn_suh_bits,
    const int32_t* __restrict__ row_to_exp,
    int8_t* __restrict__ q8_out,
    float* __restrict__ sx_out,
    int32_t* __restrict__ sum_out,
    int d_ff,
    float clamp_limit,
    float inv_clamp) {
    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ei = row_to_exp[row];
    const int c0 = blk * 128 + lane * 4;
    const float* hp = h_in + static_cast<size_t>(row) * static_cast<size_t>(d_ff) + c0;
    float v[4] = {hp[0], hp[1], hp[2], hp[3]};
    wave32_wht128(v, lane);
    const uint32_t* svh_b = up_svh_bits[ei];
    const uint32_t* svh_z = up_svh_zero[ei];
    const uint32_t* suh_d = dn_suh_bits[ei];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = c0 + j;
        float val = v[j];
        if (read_bit(svh_z, idx)) val = 0.0f;
        else if (read_bit(svh_b, idx)) val = -val;
        if (val <= 0.0f) {
            val = 0.0f;
        } else {
            const float t = clamp_limit * tanhf(val * inv_clamp);
            val = t * t;
        }
        if (read_bit(suh_d, idx)) val = -val;
        v[j] = val;
    }
    wave32_wht128(v, lane);
    const int n_blk = d_ff / 128;
    const size_t b_idx = static_cast<size_t>(row) * static_cast<size_t>(n_blk) + static_cast<size_t>(blk);
    wave32_quantize_a8_128(
        v, lane,
        q8_out + static_cast<size_t>(row) * static_cast<size_t>(d_ff) + blk * 128,
        sx_out + b_idx,
        sum_out + b_idx);
}

__global__ void __launch_bounds__(32) fitq2_down_epilogue_wht128_batch_kernel(
    float* __restrict__ y,
    const uint32_t* const* __restrict__ dn_svh_bits,
    const uint32_t* const* __restrict__ dn_svh_zero,
    const int32_t* __restrict__ row_to_exp,
    int lat) {
    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ei = row_to_exp[row];
    const int c0 = blk * 128 + lane * 4;
    float* yp = y + static_cast<size_t>(row) * static_cast<size_t>(lat) + c0;
    float v[4] = {yp[0], yp[1], yp[2], yp[3]};
    wave32_wht128(v, lane);
    const uint32_t* svh_b = dn_svh_bits[ei];
    const uint32_t* svh_z = dn_svh_zero[ei];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = c0 + j;
        float val = v[j];
        if (read_bit(svh_z, idx)) val = 0.0f;
        else if (read_bit(svh_b, idx)) val = -val;
        yp[j] = val;
    }
}

template <int CODE_IDX>
__global__ void __launch_bounds__(128) fitq2_moe_gemv_m1_batched(
    const MoeExpertDesc* __restrict__ descs,
    const int8_t* __restrict__ a8_base,
    const float* __restrict__ sx_base,
    const int32_t* __restrict__ sum_a_base,
    float* __restrict__ y_base,
    int rows_n,
    int cols_k,
    int per_expert_a8) {
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int f_base = wave * 4;
    const int tn = static_cast<int>(blockIdx.x);
    const MoeExpertDesc d = descs[static_cast<int>(blockIdx.y)];
    const int kt_total = cols_k / 16;
    const int n_blk = cols_k / 128;
    const int kb_lane = lane >> 3;
    const int sub = lane & 7;

    const int8_t* a8 = a8_base + (per_expert_a8 ? static_cast<size_t>(d.slot_idx) * static_cast<size_t>(cols_k) : 0u);
    const float* sx = sx_base + (per_expert_a8 ? static_cast<size_t>(d.slot_idx) * static_cast<size_t>(n_blk) : 0u);
    const int32_t* sum_a = sum_a_base + (per_expert_a8 ? static_cast<size_t>(d.slot_idx) * static_cast<size_t>(n_blk) : 0u);
    float* dst = y_base + static_cast<size_t>(d.slot_idx) * static_cast<size_t>(rows_n);

    const uint32_t* nt_tiles = d.tiles + static_cast<size_t>(tn) * static_cast<size_t>(kt_total) * static_cast<size_t>(d.words_per_tile);
    float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int c2 = d.centre_x2;

    for (int kb_base = 0; kb_base < n_blk; kb_base += 4) {
        const int kb = kb_base + kb_lane;
        const bool active = (kb < n_blk);
        const int kt = kb * 8 + sub;
        int32_t raw[4] = {0, 0, 0, 0};
        if (active) {
            const uint32_t* tw = nt_tiles + static_cast<size_t>(kt) * static_cast<size_t>(d.words_per_tile);
            uint32_t a_words[4];
            load_u32x4_cached(a8 + kt * 16, a_words);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                uint32_t w[4];
                decode_row_u32<CODE_IDX>(tw, f_base + r, w);
                int32_t acc = 0;
                acc = sudot4_i8_u8(a_words[0], w[0], acc);
                acc = sudot4_i8_u8(a_words[1], w[1], acc);
                acc = sudot4_i8_u8(a_words[2], w[2], acc);
                acc = sudot4_i8_u8(a_words[3], w[3], acc);
                raw[r] = acc;
            }
        }
        #pragma unroll
        for (int mask = 1; mask < 8; mask <<= 1) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                raw[r] += __shfl_xor(raw[r], mask, 32);
            }
        }
        if (active && sub == 0) {
            const int32_t sa = sum_a[kb];
            const float sxb = sx[kb];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int32_t centered = 2 * raw[r] - c2 * sa;
                facc[r] = fmaf(static_cast<float>(centered), sxb, facc[r]);
            }
        }
    }
    if (sub != 0) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) facc[r] = 0.0f;
    }
    #pragma unroll
    for (int mask = 8; mask < 32; mask <<= 1) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            facc[r] += __shfl_xor(facc[r], mask, 32);
        }
    }
    if (lane == 0) {
        const float half_unit = 0.5f * d.unit;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int row = tn * 16 + f_base + r;
            dst[row] = facc[r] * (half_unit * d.srow[row]);
        }
    }
}

__global__ void __launch_bounds__(32) fitq2_moe_down_epilogue_reduce_m1(
    const float* __restrict__ partials,
    const uint32_t* const* __restrict__ dn_svh_bits,
    const uint32_t* const* __restrict__ dn_svh_zero,
    const float* __restrict__ weights,
    float* __restrict__ latent_out,
    int n_act,
    int lat) {
    const int blk = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int c0 = blk * 128 + lane * 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ai = 0; ai < n_act; ++ai) {
        const float* sp = partials + static_cast<size_t>(ai) * static_cast<size_t>(lat) + c0;
        float v[4] = {sp[0], sp[1], sp[2], sp[3]};
        wave32_wht128(v, lane);
        const uint32_t* svh_b = dn_svh_bits[ai];
        const uint32_t* svh_z = dn_svh_zero[ai];
        const float wt = weights[ai];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = c0 + j;
            float val = v[j];
            if (read_bit(svh_z, idx)) val = 0.0f;
            else if (read_bit(svh_b, idx)) val = -val;
            acc[j] = fmaf(val, wt, acc[j]);
        }
    }
    float* dp = latent_out + c0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) dp[j] = acc[j];
}

__global__ void __launch_bounds__(32) fitq2_moe_scatter_reduce_kernel(
    const float* __restrict__ exp_out,
    const int32_t* __restrict__ tok_offs,
    const int32_t* __restrict__ tok_src,
    const float* __restrict__ tok_wt,
    float* __restrict__ latent_out,
    int lat) {
    const int c = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    if (c >= lat) return;
    const int t = static_cast<int>(blockIdx.y);
    const int b = tok_offs[t];
    const int e = tok_offs[t + 1];
    float acc = 0.0f;
    for (int i = b; i < e; ++i) {
        acc = fmaf(tok_wt[i], exp_out[static_cast<size_t>(tok_src[i]) * static_cast<size_t>(lat) + c], acc);
    }
    latent_out[static_cast<size_t>(t) * static_cast<size_t>(lat) + c] = acc;
}

// =================================================================================================
// A16 Batched MoE Kernels (coalesced double-buffered GEMV M=1 + 1-wave register-only WMMA prefill)
// =================================================================================================

__global__ void __launch_bounds__(128) fitq2_gather_f16_kernel(
    const uint16_t* __restrict__ src_f16,
    const int32_t* __restrict__ tok_idx,
    uint16_t* __restrict__ dst_f16,
    int n_rows,
    int x_pitch) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_rows) return;
    const int tok = tok_idx[row];
    const int vec4 = x_pitch / 4;
    const uint2* s = reinterpret_cast<const uint2*>(src_f16 + static_cast<size_t>(tok) * static_cast<size_t>(x_pitch));
    uint2* d = reinterpret_cast<uint2*>(dst_f16 + static_cast<size_t>(row) * static_cast<size_t>(x_pitch));
    for (int i = static_cast<int>(threadIdx.x); i < vec4; i += 128) d[i] = s[i];
}

__global__ void __launch_bounds__(32) fitq2_up_epilogue_relu2_f16_0213_kernel(
    const float* __restrict__ h_in,
    const uint32_t* const* __restrict__ up_svh_bits,
    const uint32_t* const* __restrict__ up_svh_zero,
    const uint32_t* const* __restrict__ dn_suh_bits,
    const int32_t* __restrict__ row_to_exp,
    uint16_t* __restrict__ h_f16_out,
    int d_ff,
    int h_pitch,
    float clamp_limit,
    float inv_clamp) {
    const int blk = static_cast<int>(blockIdx.x);
    const int row = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int ei = row_to_exp[row];
    const int c0 = blk * 128 + lane * 4;
    const float* hp = h_in + static_cast<size_t>(row) * static_cast<size_t>(d_ff) + c0;
    float v[4] = {hp[0], hp[1], hp[2], hp[3]};
    wave32_wht128(v, lane);
    const uint32_t* svh_b = up_svh_bits[ei];
    const uint32_t* svh_z = up_svh_zero[ei];
    const uint32_t* suh_d = dn_suh_bits[ei];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = c0 + j;
        float val = v[j];
        if (read_bit(svh_z, idx)) val = 0.0f;
        else if (read_bit(svh_b, idx)) val = -val;
        if (val <= 0.0f) {
            val = 0.0f;
        } else {
            const float t = clamp_limit * tanhf(val * inv_clamp);
            val = t * t;
        }
        if (read_bit(suh_d, idx)) val = -val;
        v[j] = val;
    }
    wave32_wht128(v, lane);
    uint16_t h[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __half_as_ushort(__float2half_rn(v[j]));
    uint16_t* dst = h_f16_out + static_cast<size_t>(row) * static_cast<size_t>(h_pitch) + c0;
    *reinterpret_cast<uint2*>(dst) = make_uint2(
        uint32_t(h[0]) | (uint32_t(h[2]) << 16),
        uint32_t(h[1]) | (uint32_t(h[3]) << 16));
}

struct MoePrefillTile {
    const uint32_t* tiles;
    const float* srow;
    int32_t src_off;
    int32_t dst_off;
    int32_t count;
};

// 4-wave K-split A16 M=1 GEMV for narrow N (< 128 tiles, e.g., 768x4096): 4x more waves across 40 CUs,
// zero atomics, deterministic LDS sum (256 B reduction).
template <int CODE_IDX>
__global__ void __launch_bounds__(128) fitq2_gemv_a16_m1_kg4_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint16_t* __restrict__ xh,
    int x_pitch,
    float* __restrict__ dst,
    int row_width,
    int cols_k,
    int nt_begin,
    int nt_end) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using M = CodeMetaHip<CODE_IDX>;
    alignas(16) __shared__ uint32_t wt_all[4][8 * M::kWords];
    alignas(16) __shared__ uint32_t xs_all[4][64];
    __shared__ float s_red[4][16];
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int f = lane & 15;
    const int half = lane >> 4;
    const int tn_local = static_cast<int>(blockIdx.x);
    const int n_tiles_total = nt_end - nt_begin;
    if (tn_local >= n_tiles_total) return;
    const int b = nt_begin + tn_local;
    const int span = cols_k >> 7;
    const _Float16 sh = static_cast<_Float16>(-512.0f - 0.5f * float(M::kCentreX2));
    const AmgF16x2 shift{sh, sh};
    uint32_t* wt = wt_all[wave];
    uint32_t* xs = xs_all[wave];
    const uint2* input = reinterpret_cast<const uint2*>(xh);
    Fitq2Chunk128<CODE_IDX> chunk, next;
    const uint32_t* tile_base = tiles + static_cast<size_t>(b) * static_cast<size_t>(span) * static_cast<size_t>(M::kWords);
    const auto rs = make_buf_rsrc(tile_base, uint32_t(span * M::kWords * sizeof(uint32_t)));
    float acc = 0.0f;
    if (wave < span) {
        chunk.load(rs, lane, wave);
        uint2 activation = input[wave * 32 + lane];
        if (wave + 4 < span) {
            __builtin_amdgcn_sched_barrier(0);
            next.load(rs, lane, wave + 4);
            __builtin_amdgcn_sched_barrier(0);
        }
        for (int step = wave; step < span; step += 4) {
            chunk.store(wt, lane);
            reinterpret_cast<uint2*>(xs)[lane] = activation;
            wave_sync();
            if (step + 4 < span) activation = input[(step + 4) * 32 + lane];
            chunk = next;
            if (step + 8 < span) {
                next.load(rs, lane, step + 8);
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma clang loop unroll_count(2)
            for (int t = 0; t < 8; ++t) {
                uint32_t a0, a1;
                decode_half_u32<CODE_IDX, true>(wt + t * M::kWords, f, half, a0, a1);
                const uint2 p0 = to_fp16_0213(a0, shift);
                const uint2 p1 = to_fp16_0213(a1, shift);
                const uint4 x4 = *reinterpret_cast<const uint4*>(xs + t * 8 + half * 4);
                acc = dot2_f16(p0.x, x4.x, acc);
                acc = dot2_f16(p0.y, x4.y, acc);
                acc = dot2_f16(p1.x, x4.z, acc);
                acc = dot2_f16(p1.y, x4.w, acc);
            }
            wave_sync();
        }
    }
    const float v = acc + __shfl_xor(acc, 16, 32);
    if (!half) s_red[wave][f] = v;
    __syncthreads();
    if (wave == 0 && !half) {
        constexpr float unit = __builtin_bit_cast(float, M::kUnit);
        const int global_col = 16 * b + f;
        const int local_col = 16 * tn_local + f;
        const float sum = s_red[0][f] + s_red[1][f] + s_red[2][f] + s_red[3][f];
        dst[static_cast<size_t>(local_col)] = sum * (unit * srow[global_col]);
    }
#else
    (void)tiles; (void)srow; (void)xh; (void)x_pitch; (void)dst; (void)row_width; (void)cols_k; (void)nt_begin; (void)nt_end;
#endif
}

// 1-wave/WG A16 M=1 GEMV (wave-private LDS only, 0 group_sync, 100% CU fill on N=768 & N=4096).
template <int CODE_IDX>
__global__ void __launch_bounds__(32) fitq2_gemv_a16_m1_1w_kernel(
    const uint32_t* __restrict__ tiles,
    const float* __restrict__ srow,
    const uint16_t* __restrict__ xh,
    int x_pitch,
    float* __restrict__ dst,
    int row_width,
    int cols_k,
    int nt_begin,
    int nt_end) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    alignas(16) __shared__ uint32_t wt[8 * CodeMetaHip<CODE_IDX>::kWords];
    alignas(16) __shared__ uint32_t xs[64];
    const int tn_local = static_cast<int>(blockIdx.x);
    fitq2_gemv_a16_dot<CODE_IDX, 1>(
        tiles, srow, xh, x_pitch, dst, row_width, 1, cols_k, tn_local, nt_begin, nt_end, wt, xs);
#else
    (void)tiles; (void)srow; (void)xh; (void)x_pitch; (void)dst; (void)row_width; (void)cols_k; (void)nt_begin; (void)nt_end;
#endif
}

// Single-launch wave-uniform mixed-code MoE A16 M=1 GEMV covering Nano 1.90 codes {fq1p5(4), fq1p75(5), fq2(6), fq2p5(7)}.
__global__ void __launch_bounds__(32) fitq2_moe_gemv_a16_m1_mixed_nano_kernel(
    const MoeExpertDesc* __restrict__ descs,
    const uint16_t* __restrict__ xh_base,
    int x_pitch,
    float* __restrict__ y_base,
    int rows_n,
    int cols_k,
    int per_expert_x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    alignas(16) __shared__ uint32_t wt[8 * 20]; // max kWords across codes 4..7 is 20 (fq2p5)
    alignas(16) __shared__ uint32_t xs[64];
    const int tn = static_cast<int>(blockIdx.x);
    const MoeExpertDesc d = descs[static_cast<int>(blockIdx.y)];
    const int c = __builtin_amdgcn_readfirstlane(d.code_idx);
    const int n_tiles = rows_n >> 4;
    const uint16_t* xh = xh_base + (per_expert_x ? static_cast<size_t>(d.slot_idx) * static_cast<size_t>(x_pitch) : 0u);
    float* dst = y_base + static_cast<size_t>(d.slot_idx) * static_cast<size_t>(rows_n);
    switch (c) {
        case 4: fitq2_gemv_a16_dot<4, 1>(d.tiles, d.srow, xh, x_pitch, dst, rows_n, 1, cols_k, tn, 0, n_tiles, wt, xs); break;
        case 5: fitq2_gemv_a16_dot<5, 1>(d.tiles, d.srow, xh, x_pitch, dst, rows_n, 1, cols_k, tn, 0, n_tiles, wt, xs); break;
        case 6: fitq2_gemv_a16_dot<6, 1>(d.tiles, d.srow, xh, x_pitch, dst, rows_n, 1, cols_k, tn, 0, n_tiles, wt, xs); break;
        case 7: fitq2_gemv_a16_dot<7, 1>(d.tiles, d.srow, xh, x_pitch, dst, rows_n, 1, cols_k, tn, 0, n_tiles, wt, xs); break;
        default: break;
    }
#else
    (void)descs; (void)xh_base; (void)x_pitch; (void)y_base; (void)rows_n; (void)cols_k; (void)per_expert_x;
#endif
}

template <int CODE_IDX>
__global__ void __launch_bounds__(32) fitq2_moe_gemv_a16_m1_batched(
    const MoeExpertDesc* __restrict__ descs,
    const uint16_t* __restrict__ xh_base,
    int x_pitch,
    float* __restrict__ y_base,
    int rows_n,
    int cols_k,
    int per_expert_x) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    alignas(16) __shared__ uint32_t wt[8 * CodeMetaHip<CODE_IDX>::kWords];
    alignas(16) __shared__ uint32_t xs[64];
    const int tn = static_cast<int>(blockIdx.x);
    const MoeExpertDesc d = descs[static_cast<int>(blockIdx.y)];
    const int n_tiles = rows_n >> 4;
    const uint16_t* xh = xh_base + (per_expert_x ? static_cast<size_t>(d.slot_idx) * static_cast<size_t>(x_pitch) : 0u);
    float* dst = y_base + static_cast<size_t>(d.slot_idx) * static_cast<size_t>(rows_n);
    fitq2_gemv_a16_dot<CODE_IDX, 1>(
        d.tiles, d.srow, xh, x_pitch, dst, rows_n, 1, cols_k, tn, 0, n_tiles, wt, xs);
#else
    (void)descs; (void)xh_base; (void)x_pitch; (void)y_base; (void)rows_n; (void)cols_k; (void)per_expert_x;
#endif
}

// 1-wave register-only code-grouped A16 MoE Prefill WMMA (0 LDS, 0 barriers, <= 112 VGPRs).
template <int CODE_IDX, int kBlocks, int kCols>
__global__ void __launch_bounds__(32) fitq2_moe_prefill_a16_grouped_kernel(
    const MoePrefillTile* __restrict__ tile_descs,
    const uint16_t* __restrict__ xh,
    int x_pitch,
    float* __restrict__ dst,
    int rows_n,
    int cols_k) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    using M = CodeMetaHip<CODE_IDX>;
    const MoePrefillTile td = tile_descs[static_cast<int>(blockIdx.y)];
    if (td.count <= 0) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = lane & 15;
    const int half = lane >> 4;
    const int n_tiles = rows_n >> 4;
    const int k_tiles = cols_k >> 4;
    const int tn0 = static_cast<int>(blockIdx.x) * kCols;
    if (tn0 >= n_tiles) return;

    const uint32_t* ptrs[kCols];
    #pragma unroll
    for (int j = 0; j < kCols; ++j) {
        const int tn = (tn0 + j < n_tiles) ? (tn0 + j) : (n_tiles - 1);
        ptrs[j] = td.tiles + static_cast<size_t>(tn) * static_cast<size_t>(k_tiles) * static_cast<size_t>(M::kWords);
    }
    Fitq2TileReader<CODE_IDX, kCols> reader(ptrs, M::kWords, uint32_t(k_tiles));

    const uint16_t* xbase = xh + static_cast<size_t>(td.src_off) * static_cast<size_t>(x_pitch);
    uint32_t xo[kBlocks];
    #pragma unroll
    for (int b = 0; b < kBlocks; ++b) {
        const int r = (16 * b + row < td.count) ? (16 * b + row) : (td.count - 1);
        xo[b] = uint32_t(r) * uint32_t(x_pitch) * 2u;
    }
    const int live_blocks = (td.count + 15) >> 4;

    AmgF32x8 acc[kBlocks][kCols]{};
    for (int tk = 0; tk < k_tiles; ++tk) {
        AmgF16x16 w[kCols];
        reader.next_full(w);
        const uint16_t* xtk = xbase + static_cast<size_t>(tk) * 16u;
        AmgF16x16 xb = read_at_v<AmgF16x16>(xtk, xo[0]);
        #pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            if (b >= live_blocks) break;
            const AmgF16x16 xb_next = (b + 1 < kBlocks && b + 1 < live_blocks)
                ? read_at_v<AmgF16x16>(xtk, xo[b + 1])
                : AmgF16x16{};
            #pragma unroll
            for (int c = 0; c < kCols; ++c)
                acc[b][c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(xb, w[c], acc[b][c]);
            xb = xb_next;
        }
    }

    constexpr float unit = __builtin_bit_cast(float, M::kUnit);
    #pragma unroll
    for (int c = 0; c < kCols; ++c) {
        const int tn = tn0 + c;
        if (tn >= n_tiles) continue;
        const int col = 16 * tn + row;
        const float sc = unit * td.srow[col];
        #pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            if (b >= live_blocks) break;
            #pragma unroll
            for (int z = 0; z < 8; ++z) {
                const int mr = 16 * b + 2 * z + half;
                if (mr < td.count) {
                    dst[static_cast<size_t>(td.dst_off + mr) * static_cast<size_t>(rows_n) + static_cast<size_t>(col)] =
                        acc[b][c][z] * sc;
                }
            }
        }
    }
#else
    (void)tile_descs; (void)xh; (void)x_pitch; (void)dst; (void)rows_n; (void)cols_k;
#endif
}

template <int CODE_IDX>
void launch_moe_prefill_a16_grouped_code(
    const MoePrefillTile* d_tiles,
    int count,
    const uint16_t* d_xh,
    int x_pitch,
    float* d_dst,
    int rows_n,
    int cols_k,
    hipStream_t stream) {
    const int n_tiles = rows_n / 16;
    const int gx = (n_tiles + 1) / 2;
    fitq2_moe_prefill_a16_grouped_kernel<CODE_IDX, 1, 2><<<dim3(gx, count, 1), dim3(32, 1, 1), 0, stream>>>(
        d_tiles, d_xh, x_pitch, d_dst, rows_n, cols_k);
}

template <int CODE_IDX>
void launch_moe_prefill_a16_grouped_b2_code(
    const MoePrefillTile* d_tiles,
    int count,
    const uint16_t* d_xh,
    int x_pitch,
    float* d_dst,
    int rows_n,
    int cols_k,
    hipStream_t stream) {
    const int n_tiles = rows_n / 16;
    const int gx = (n_tiles + 1) / 2;
    fitq2_moe_prefill_a16_grouped_kernel<CODE_IDX, 2, 2><<<dim3(gx, count, 1), dim3(32, 1, 1), 0, stream>>>(
        d_tiles, d_xh, x_pitch, d_dst, rows_n, cols_k);
}

template <int CODE_IDX>
void launch_moe_gemv_a16_m1_code(
    const MoeExpertDesc* d_descs,
    int count,
    const uint16_t* d_xh_base,
    int x_pitch,
    float* d_y_base,
    int rows_n,
    int cols_k,
    int per_expert_x,
    hipStream_t stream) {
    const int n_tiles = rows_n / 16;
    fitq2_moe_gemv_a16_m1_batched<CODE_IDX><<<dim3(n_tiles, count, 1), dim3(32, 1, 1), 0, stream>>>(
        d_descs, d_xh_base, x_pitch, d_y_base, rows_n, cols_k, per_expert_x);
}

struct HipSlab;

template <int CODE_IDX>
void launch_matmul_a16_code(
    const HipSlab* s,
    const uint16_t* d_xh,
    int x_pitch,
    float* d_y,
    int m,
    int cols_k,
    int nt_begin,
    int nt_end,
    int row_width,
    int force_kind, // 0=auto, 1=gemv, 2=wmma
    hipStream_t stream,
    int* out_is_wmma);

template <int CODE_IDX>
void launch_moe_gemv_m1_code(
    const MoeExpertDesc* d_descs,
    int count,
    const int8_t* d_a8_base,
    const float* d_sx_base,
    const int32_t* d_sa_base,
    float* d_y_base,
    int rows_n,
    int cols_k,
    int per_expert_a8,
    hipStream_t stream) {
    fitq2_moe_gemv_m1_batched<CODE_IDX><<<dim3(rows_n / 16, count, 1), dim3(128, 1, 1), 0, stream>>>(
        d_descs, d_a8_base, d_sx_base, d_sa_base, d_y_base, rows_n, cols_k, per_expert_a8);
}

// =================================================================================================
// Host Runtime Helpers & Persistent Device Workspace
// =================================================================================================

struct SlabPoolChunk {
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t used = 0;
    size_t live_refs = 0;
};

struct SlabPool {
    std::mutex mu;
    SlabPoolChunk* active = nullptr;
};

static SlabPool g_slab_pool;

static size_t slab_pool_chunk_bytes() {
    static int checked = 0;
    static size_t bytes = 64u * 1024u * 1024u;
    if (!checked) {
        const char* v = std::getenv("MISFIT_HIP_SLAB_POOL_MB");
        if (!v || !*v) v = std::getenv("TORC_HIP_SLAB_POOL_MB");
        if (v && *v) {
            long mb = std::strtol(v, nullptr, 10);
            if (mb <= 0) bytes = 0;
            else bytes = static_cast<size_t>(mb) * 1024u * 1024u;
        }
        checked = 1;
    }
    return bytes;
}

struct HipSlab {
    uint8_t* d_blob = nullptr;
    SlabPoolChunk* pool_chunk = nullptr;
    uint32_t* d_tiles = nullptr;
    float* d_srow = nullptr;
    uint32_t* d_svh_bits = nullptr;
    uint32_t* d_svh_zero = nullptr;
    uint32_t* d_suh_bits = nullptr;
    size_t alloc_bytes = 0;
};

template <int CODE_IDX>
void launch_matmul_a16_code(
    const HipSlab* s,
    const uint16_t* d_xh,
    int x_pitch,
    float* d_y,
    int m,
    int cols_k,
    int nt_begin,
    int nt_end,
    int row_width,
    int force_kind,
    hipStream_t stream,
    int* out_is_wmma) {
    const int n_tiles = nt_end - nt_begin;
    // Data-driven Trial 1 crossover (2,184 rows on gfx1151):
    // - tall wide shapes (rows_n >= 9216, >= fq3p5): WMMA wins starting at M >= 3
    // - narrow N (rows_n <= 3072): GEMV wins through M <= 16
    // - standard shapes: GEMV wins through M <= 8
    const bool tall_wide = (n_tiles >= 576 && CODE_IDX >= 9);
    const bool narrow_n = (n_tiles <= 192);
    const int gemv_max_m = tall_wide ? 2 : (narrow_n ? 16 : 8);
    const bool use_gemv = (force_kind == 1) || (force_kind == 0 && m <= gemv_max_m);
    if (use_gemv) {
        if (out_is_wmma) *out_is_wmma = 0;
        const int gx = (n_tiles + 7) / 8;
        if (m == 1 && n_tiles < 128 && (cols_k >> 7) >= 8) {
            fitq2_gemv_a16_m1_kg4_kernel<CODE_IDX><<<dim3(n_tiles, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, cols_k, nt_begin, nt_end);
        } else if (m == 1 && n_tiles < 128) {
            fitq2_gemv_a16_m1_1w_kernel<CODE_IDX><<<dim3(n_tiles, 1, 1), dim3(32, 1, 1), 0, stream>>>(
                s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, cols_k, nt_begin, nt_end);
        } else if (m == 1) {
            fitq2_gemv_a16_kernel<CODE_IDX, 1><<<dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, m, cols_k, nt_begin, nt_end);
        } else if (m == 2) {
            fitq2_gemv_a16_kernel<CODE_IDX, 2><<<dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, m, cols_k, nt_begin, nt_end);
        } else if (m <= 4) {
            fitq2_gemv_a16_kernel<CODE_IDX, 4><<<dim3(gx, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, m, cols_k, nt_begin, nt_end);
        } else {
            const int gy = (m + 7) / 8;
            fitq2_gemv_a16_kernel<CODE_IDX, 8><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, stream>>>(
                s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, m, cols_k, nt_begin, nt_end);
        }
    } else if (m <= 16) {
        if (out_is_wmma) *out_is_wmma = 1;
        const int gx = (n_tiles + 3) / 4;
        fitq2_wmma_a16_1w_kernel<CODE_IDX, 1, 4><<<dim3(gx, 1, 1), dim3(32, 1, 1), 0, stream>>>(
            s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, m, cols_k, nt_begin, nt_end);
    } else if (m <= 32) {
        if (out_is_wmma) *out_is_wmma = 1;
        const int gx = (n_tiles + 3) / 4;
        fitq2_wmma_a16_1w_kernel<CODE_IDX, 2, 4><<<dim3(gx, 1, 1), dim3(32, 1, 1), 0, stream>>>(
            s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, m, cols_k, nt_begin, nt_end);
    } else if (m <= 128) {
        if (out_is_wmma) *out_is_wmma = 1;
        const int gx = (n_tiles + 3) / 4;
        const int gy = (m + 127) / 128;
        fitq2_wmma_a16_shared_kernel<CODE_IDX, 4, 4><<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, stream>>>(
            s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, m, cols_k, nt_begin, nt_end);
    } else {
        if (out_is_wmma) *out_is_wmma = 1;
        const int gx = (n_tiles + 3) / 4;
        const int gy = (m + 255) / 256;
        fitq2_wmma_a16_shared_kernel<CODE_IDX, 8, 4><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, stream>>>(
            s->d_tiles, s->d_srow, d_xh, x_pitch, d_y, row_width, m, cols_k, nt_begin, nt_end);
    }
}

struct Scratch {
    std::mutex mu;
    hipStream_t stream = nullptr;
    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_stop = nullptr;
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
    // Pinned host staging buffers (zero pageable bounce inside hipMemcpyAsync).
    int8_t* h_a8 = nullptr;
    size_t h_a8_cap = 0;
    float* h_sx = nullptr;
    size_t h_sx_cap = 0;
    int32_t* h_sum_a = nullptr;
    size_t h_sum_a_cap = 0;
    float* h_y = nullptr;
    size_t h_y_cap = 0;
    float* h_uma_y = nullptr;
    float* h_uma_y_dev = nullptr;
    size_t h_uma_y_cap = 0;
    float* h_x_f32 = nullptr;
    float* h_x_f32_dev = nullptr;
    size_t h_x_f32_cap = 0;
    uint8_t* h_moe_meta = nullptr;
    uint8_t* h_moe_meta_dev = nullptr;
    size_t h_moe_meta_cap = 0;
    int uma_checked = 0;
    bool use_uma = false;
    int moe_fast_checked = 0;
    bool use_moe_fast = false;
    // Persistent host staging vectors for single-sync expert-aligned MoE prefill (zero per-call malloc/free).
    std::vector<const uint32_t*> h_vec_ptrs;
    std::vector<int32_t> h_vec_row_exp;
    std::vector<MoePrefillTile> h_vec_up_b1;
    std::vector<MoePrefillTile> h_vec_up_b2;
    std::vector<MoePrefillTile> h_vec_dn_b1;
    std::vector<MoePrefillTile> h_vec_dn_b2;
    struct MoeChunkPlan {
        int row_start;
        int row_end;
        int up_b1_off[16], up_b1_cnt[16];
        int up_b2_off[16], up_b2_cnt[16];
        int dn_b1_off[16], dn_b1_cnt[16];
        int dn_b2_off[16], dn_b2_cnt[16];
    };
    std::vector<MoeChunkPlan> h_vec_chunks;
    // Batched A16 MoE & linear device workspace.
    uint16_t* d_x_f16 = nullptr;
    size_t x_f16_cap = 0;
    float* d_x_in = nullptr;
    size_t x_in_cap = 0;
    uint16_t* d_moe_x_f16_tok = nullptr;
    size_t moe_x_f16_tok_cap = 0;
    uint16_t* d_moe_h_f16 = nullptr;
    size_t moe_h_f16_cap = 0;
    float* d_moe_lat_in = nullptr;
    size_t moe_lat_in_cap = 0;
    float* d_moe_lat_out = nullptr;
    size_t moe_lat_out_cap = 0;
    float* d_moe_x_exp = nullptr;
    size_t moe_x_exp_cap = 0;
    int8_t* d_moe_a8_tok = nullptr;
    size_t moe_a8_tok_cap = 0;
    float* d_moe_sx_tok = nullptr;
    size_t moe_sx_tok_cap = 0;
    int32_t* d_moe_sa_tok = nullptr;
    size_t moe_sa_tok_cap = 0;
    float* d_moe_h = nullptr;
    size_t moe_h_cap = 0;
    int8_t* d_moe_h_q8 = nullptr;
    size_t moe_h_q8_cap = 0;
    float* d_moe_h_sx = nullptr;
    size_t moe_h_sx_cap = 0;
    int32_t* d_moe_h_sa = nullptr;
    size_t moe_h_sa_cap = 0;
    float* d_moe_exp_out = nullptr;
    size_t moe_exp_out_cap = 0;
    MoeExpertDesc* d_moe_descs = nullptr;
    size_t moe_descs_cap = 0;
    MoePrefillTile* d_moe_prefill_tiles = nullptr;
    size_t moe_prefill_tiles_cap = 0;
    const uint32_t** d_moe_ptrs = nullptr;
    size_t moe_ptrs_cap = 0;
    int32_t* d_moe_i32 = nullptr;
    size_t moe_i32_cap = 0;
    float* d_moe_wt = nullptr;
    size_t moe_wt_cap = 0;
};

std::atomic<int> g_dev_id{-1};
Scratch g_scratch;

constexpr size_t kMaxPinnedBytes = 128u * 1024u * 1024u;

void write_err(char* buf, int cap, const char* msg) {
    if (!buf || cap <= 0) return;
    std::snprintf(buf, static_cast<size_t>(cap), "%s", msg ? msg : "unknown HIP error");
}

void write_hip_err(char* buf, int cap, const char* prefix, hipError_t st) {
    if (!buf || cap <= 0) return;
    std::snprintf(buf, static_cast<size_t>(cap), "%s: %s (%d)", prefix, hipGetErrorString(st), static_cast<int>(st));
}

inline void set_dev_if_needed() {
    const int dev = g_dev_id.load(std::memory_order_acquire);
    if (dev >= 0) {
        (void)hipSetDevice(dev);
    }
}

bool ensure_stream(char* err_buf, int err_cap) {
    if (g_scratch.stream != nullptr) return true;
    hipError_t st = hipStreamCreateWithFlags(&g_scratch.stream, hipStreamNonBlocking);
    if (st != hipSuccess) {
        write_hip_err(err_buf, err_cap, "hipStreamCreateWithFlags failed", st);
        g_scratch.stream = nullptr;
        return false;
    }
    return true;
}

bool ensure_events(char* err_buf, int err_cap) {
    if (g_scratch.ev_start && g_scratch.ev_stop) return true;
    if (!g_scratch.ev_start) {
        hipError_t st = hipEventCreate(&g_scratch.ev_start);
        if (st != hipSuccess) {
            write_hip_err(err_buf, err_cap, "hipEventCreate start failed", st);
            g_scratch.ev_start = nullptr;
            return false;
        }
    }
    if (!g_scratch.ev_stop) {
        hipError_t st = hipEventCreate(&g_scratch.ev_stop);
        if (st != hipSuccess) {
            write_hip_err(err_buf, err_cap, "hipEventCreate stop failed", st);
            g_scratch.ev_stop = nullptr;
            return false;
        }
    }
    return true;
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

bool uma_enabled() {
    if (g_scratch.uma_checked) return g_scratch.use_uma;
    g_scratch.uma_checked = 1;
    const char* env_m = std::getenv("MISFIT_HIP_UMA");
    const char* env_t = std::getenv("TORC_HIP_UMA");
    if ((env_m && env_m[0] == '0') || (env_t && env_t[0] == '0')) {
        g_scratch.use_uma = false;
        return false;
    }
    const int dev = g_dev_id.load(std::memory_order_acquire);
    int is_apu = 0;
    if (dev >= 0 && hipDeviceGetAttribute(&is_apu, hipDeviceAttributeIntegrated, dev) == hipSuccess) {
        g_scratch.use_uma = (is_apu != 0);
    } else {
        g_scratch.use_uma = false;
    }
    return g_scratch.use_uma;
}

bool moe_fast_enabled() {
    if (g_scratch.moe_fast_checked) return g_scratch.use_moe_fast;
    g_scratch.moe_fast_checked = 1;
    const char* env_m = std::getenv("MISFIT_HIP_MOE_FAST");
    const char* env_t = std::getenv("TORC_HIP_MOE_FAST");
    if (env_m && env_m[0] != '\0') {
        g_scratch.use_moe_fast = (env_m[0] == '1');
    } else if (env_t && env_t[0] != '\0') {
        g_scratch.use_moe_fast = (env_t[0] == '1');
    } else {
        g_scratch.use_moe_fast = false;
    }
    return g_scratch.use_moe_fast;
}

template <typename T>
bool ensure_mapped(T** ptr, T** dev_ptr, size_t* cap, size_t need) {
    if (need * sizeof(T) > kMaxPinnedBytes) return false;
    if (need <= *cap && *dev_ptr != nullptr) return true;
    if (*ptr) {
        (void)hipHostFree(*ptr);
        *ptr = nullptr;
        *dev_ptr = nullptr;
        *cap = 0;
    }
    size_t alloc_n = (need < 1024) ? 1024 : (need + need / 2);
    if (alloc_n * sizeof(T) > kMaxPinnedBytes) alloc_n = kMaxPinnedBytes / sizeof(T);
    hipError_t st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocMapped | hipHostMallocNonCoherent);
    if (st != hipSuccess) {
        st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocNonCoherent);
    }
    if (st != hipSuccess) {
        st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocMapped);
    }
    if (st != hipSuccess) {
        *ptr = nullptr;
        *dev_ptr = nullptr;
        *cap = 0;
        return false;
    }
    if (hipHostGetDevicePointer(reinterpret_cast<void**>(dev_ptr), *ptr, 0) != hipSuccess) {
        (void)hipHostFree(*ptr);
        *ptr = nullptr;
        *dev_ptr = nullptr;
        *cap = 0;
        return false;
    }
    *cap = alloc_n;
    return true;
}

template <typename T>
bool ensure_pinned(T** ptr, size_t* cap, size_t need) {
    if (need * sizeof(T) > kMaxPinnedBytes) return false;
    if (need <= *cap) return true;
    if (*ptr) {
        (void)hipHostFree(*ptr);
        *ptr = nullptr;
        *cap = 0;
    }
    size_t alloc_n = (need < 1024) ? 1024 : (need + need / 2);
    if (alloc_n * sizeof(T) > kMaxPinnedBytes) alloc_n = kMaxPinnedBytes / sizeof(T);
    hipError_t st = hipHostMalloc(reinterpret_cast<void**>(ptr), alloc_n * sizeof(T), hipHostMallocDefault);
    if (st != hipSuccess) {
        *ptr = nullptr;
        *cap = 0;
        return false;
    }
    *cap = alloc_n;
    return true;
}

// mode: 0 = auto (tuned crossover), 1 = force GEMV, 2 = force WMMA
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
    int row_width,
    int mode,
    hipStream_t stream,
    int* out_is_wmma) {
    const int n_tiles = nt_end - nt_begin;
    const bool use_gemv = (mode == 1) || (mode == 0 && m <= 2);
    if (use_gemv) {
        if (out_is_wmma) *out_is_wmma = 0;
        int m_off = 0;
        while (m_off < m) {
            const int rem = m - m_off;
            const int take = (rem >= 4) ? 4 : rem;
            const int8_t* a_ptr = d_a8 + static_cast<size_t>(m_off) * static_cast<size_t>(cols_k);
            const int n_blk = cols_k / a8_block;
            const float* sx_ptr = d_sx + static_cast<size_t>(m_off) * static_cast<size_t>(n_blk);
            const int32_t* sa_ptr = d_sum_a + static_cast<size_t>(m_off) * static_cast<size_t>(n_blk);
            float* y_ptr = d_y + static_cast<size_t>(m_off) * static_cast<size_t>(row_width);
            if (take == 1) {
                if (n_tiles > 0) {
                    const int gx = (n_tiles + 3) / 4;
                    fitq2_gemv_a8_16x2_m1_kernel<CODE_IDX><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                        s->d_tiles, s->d_srow, a_ptr, sx_ptr, sa_ptr, y_ptr, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, n_tiles, row_width);
                }
            } else if (take == 2) {
                fitq2_gemv_a8_kernel<CODE_IDX, 2><<<dim3(n_tiles, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                    s->d_tiles, s->d_srow, a_ptr, sx_ptr, sa_ptr, y_ptr, 2, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, row_width);
            } else {
                fitq2_gemv_a8_kernel<CODE_IDX, 4><<<dim3(n_tiles, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                    s->d_tiles, s->d_srow, a_ptr, sx_ptr, sa_ptr, y_ptr, take, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, row_width);
            }
            m_off += take;
        }
    } else if (m <= 16) {
        if (out_is_wmma) *out_is_wmma = 1;
        const int gx = (n_tiles + 3) / 4;
        fitq2_wmma_a8_kernel<CODE_IDX, 1><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(
            s->d_tiles, s->d_srow, d_a8, d_sx, d_sum_a, d_y, m, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, nt_end, row_width);
    } else if (m >= 64 && a8_block == 128 && (cols_k % 128) == 0) {
        if (out_is_wmma) *out_is_wmma = 1;
        const int gx = (n_tiles + 1) / 2;
        const int gy = (m + 255) / 256;
        fitq2_wmma_a8_shared_kernel<CODE_IDX, 8, 2, 2><<<dim3(gx, gy, 1), dim3(256, 1, 1), 0, stream>>>(
            s->d_tiles, s->d_srow, d_a8, d_sx, d_sum_a, d_y, m, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, nt_end, row_width);
    } else {
        if (out_is_wmma) *out_is_wmma = 1;
        const int gx = (n_tiles + 3) / 4;
        const int gy = (m + 31) / 32;
        fitq2_wmma_a8_kernel<CODE_IDX, 2><<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, stream>>>(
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
    int use_wmma,
    hipStream_t stream) {
    const int nt_count = rows_n / 16;
    if (!use_wmma) {
        int m_off = 0;
        while (m_off < m) {
            const int take = (m - m_off >= 4) ? 4 : (m - m_off);
            if (take == 1) {
                fitq2_raw_mac_gemv_kernel<CODE_IDX, 1><<<dim3(nt_count, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                    s->d_tiles, d_a8 + static_cast<size_t>(m_off) * cols_k, d_out + static_cast<size_t>(m_off) * rows_n,
                    1, rows_n, cols_k, words_per_tile);
            } else if (take == 2) {
                fitq2_raw_mac_gemv_kernel<CODE_IDX, 2><<<dim3(nt_count, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                    s->d_tiles, d_a8 + static_cast<size_t>(m_off) * cols_k, d_out + static_cast<size_t>(m_off) * rows_n,
                    2, rows_n, cols_k, words_per_tile);
            } else {
                fitq2_raw_mac_gemv_kernel<CODE_IDX, 4><<<dim3(nt_count, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                    s->d_tiles, d_a8 + static_cast<size_t>(m_off) * cols_k, d_out + static_cast<size_t>(m_off) * rows_n,
                    take, rows_n, cols_k, words_per_tile);
            }
            m_off += take;
        }
    } else if (m <= 16) {
        const int gx = (nt_count + 3) / 4;
        fitq2_raw_mac_wmma_kernel<CODE_IDX, 1><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>(
            s->d_tiles, d_a8, d_out, m, rows_n, cols_k, words_per_tile);
    } else {
        const int gx = (nt_count + 3) / 4;
        const int gy = (m + 31) / 32;
        fitq2_raw_mac_wmma_kernel<CODE_IDX, 2><<<dim3(gx, gy, 1), dim3(128, 1, 1), 0, stream>>>(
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
    g_dev_id.store(chosen, std::memory_order_release);
    return 0;
}

void misfit_fitq2_hip_free_slab(void* handle);

int misfit_fitq2_hip_upload_slab(
    const uint32_t* tiles,
    size_t tiles_bytes,
    const float* srow,
    size_t rows_n,
    const uint32_t* svh_bits,
    const uint32_t* svh_zero,
    size_t svh_words,
    const uint32_t* suh_bits,
    size_t suh_words,
    void** out_handle,
    char* err_buf,
    int err_cap) {
    if (!tiles || !srow || !out_handle || tiles_bytes == 0 || rows_n == 0) {
        write_err(err_buf, err_cap, "invalid upload_slab arguments");
        return -1;
    }
    set_dev_if_needed();
    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    const size_t srow_bytes = rows_n * sizeof(float);
    const size_t svh_b = (svh_bits && svh_words > 0) ? svh_words * sizeof(uint32_t) : 0;
    const size_t svz_b = (svh_zero && svh_words > 0) ? svh_words * sizeof(uint32_t) : 0;
    const size_t suh_b = (suh_bits && suh_words > 0) ? suh_words * sizeof(uint32_t) : 0;

    const size_t off_tiles = 0;
    const size_t off_srow = align256(off_tiles + tiles_bytes);
    const size_t off_svh = align256(off_srow + srow_bytes);
    const size_t off_svz = align256(off_svh + svh_b);
    const size_t off_suh = align256(off_svz + svz_b);
    const size_t total_bytes = align256(off_suh + suh_b);

    // Pack all 5 slab sub-buffers into one contiguous 256B-aligned host buffer for a single H2D copy.
    uint8_t* h_packed = static_cast<uint8_t*>(std::malloc(total_bytes));
    if (!h_packed) {
        write_err(err_buf, err_cap, "host malloc failed for packed FITQ2 slab");
        return -2;
    }
    std::memcpy(h_packed + off_tiles, tiles, tiles_bytes);
    std::memcpy(h_packed + off_srow, srow, srow_bytes);
    if (svh_b > 0) std::memcpy(h_packed + off_svh, svh_bits, svh_b);
    if (svz_b > 0) std::memcpy(h_packed + off_svz, svh_zero, svz_b);
    if (suh_b > 0) std::memcpy(h_packed + off_suh, suh_bits, suh_b);

    auto* slab = new HipSlab();
    const size_t chunk_sz = slab_pool_chunk_bytes();
    hipError_t st = hipSuccess;
    if (chunk_sz > 0 && total_bytes <= chunk_sz) {
        std::lock_guard<std::mutex> lk(g_slab_pool.mu);
        if (!g_slab_pool.active || g_slab_pool.active->used + total_bytes > g_slab_pool.active->cap) {
            auto* nc = new SlabPoolChunk();
            st = hipMalloc(reinterpret_cast<void**>(&nc->base), chunk_sz);
            if (st != hipSuccess) {
                delete nc;
                delete slab;
                std::free(h_packed);
                write_hip_err(err_buf, err_cap, "hipMalloc slab pool chunk failed", st);
                return -2;
            }
            nc->cap = chunk_sz;
            nc->used = 0;
            nc->live_refs = 0;
            g_slab_pool.active = nc;
        }
        slab->pool_chunk = g_slab_pool.active;
        slab->d_blob = g_slab_pool.active->base + g_slab_pool.active->used;
        g_slab_pool.active->used += total_bytes;
        g_slab_pool.active->live_refs += 1;
    } else {
        st = hipMalloc(reinterpret_cast<void**>(&slab->d_blob), total_bytes);
        if (st != hipSuccess) {
            delete slab;
            std::free(h_packed);
            write_hip_err(err_buf, err_cap, "hipMalloc packed FITQ2 slab failed", st);
            return -2;
        }
    }

    st = hipMemcpy(slab->d_blob, h_packed, total_bytes, hipMemcpyHostToDevice);
    std::free(h_packed);
    if (st != hipSuccess) {
        misfit_fitq2_hip_free_slab(slab);
        write_hip_err(err_buf, err_cap, "hipMemcpy packed FITQ2 slab failed", st);
        return -2;
    }

    slab->d_tiles = reinterpret_cast<uint32_t*>(slab->d_blob + off_tiles);
    slab->d_srow = reinterpret_cast<float*>(slab->d_blob + off_srow);
    slab->d_svh_bits = svh_b > 0 ? reinterpret_cast<uint32_t*>(slab->d_blob + off_svh) : nullptr;
    slab->d_svh_zero = svz_b > 0 ? reinterpret_cast<uint32_t*>(slab->d_blob + off_svz) : nullptr;
    slab->d_suh_bits = suh_b > 0 ? reinterpret_cast<uint32_t*>(slab->d_blob + off_suh) : nullptr;
    slab->alloc_bytes = total_bytes;
    *out_handle = slab;
    return 0;
}

void misfit_fitq2_hip_free_slab(void* handle) {
    if (!handle) return;
    set_dev_if_needed();
    auto* slab = static_cast<HipSlab*>(handle);
    if (slab->pool_chunk) {
        std::lock_guard<std::mutex> lk(g_slab_pool.mu);
        SlabPoolChunk* c = slab->pool_chunk;
        if (c->live_refs > 0) c->live_refs -= 1;
        if (c->live_refs == 0) {
            if (g_slab_pool.active == c) g_slab_pool.active = nullptr;
            if (c->base) (void)hipFree(c->base);
            delete c;
        }
    } else if (slab->d_blob) {
        (void)hipFree(slab->d_blob);
    }
    delete slab;
}

extern "C" void misfit_fitq2_hip_slab_ptrs(
    void* slab_handle,
    const uint32_t** out_tiles,
    const float** out_srow,
    const uint32_t** out_svh,
    const uint32_t** out_svh_zero,
    const uint32_t** out_suh,
    size_t* out_alloc_bytes) {
    if (!slab_handle) return;
    const auto* s = static_cast<const HipSlab*>(slab_handle);
    if (out_tiles) *out_tiles = s->d_tiles;
    if (out_srow) *out_srow = s->d_srow;
    if (out_svh) *out_svh = s->d_svh_bits;
    if (out_svh_zero) *out_svh_zero = s->d_svh_zero;
    if (out_suh) *out_suh = s->d_suh_bits;
    if (out_alloc_bytes) *out_alloc_bytes = s->alloc_bytes;
}

extern "C" int misfit_fitq2_hip_launch_gemv_m1_on_stream(
    void* stream_ptr,
    void* slab_handle,
    int32_t code_idx,
    int32_t rows_n,
    int32_t cols_k,
    int32_t words_per_tile,
    int32_t centre_x2,
    float unit,
    int32_t a8_block,
    const int8_t* d_a8,
    const float* d_sx,
    const int32_t* d_sum_a,
    float* d_y) {
    if (!slab_handle || rows_n <= 0 || cols_k <= 0) return -1;
    const auto* s = static_cast<const HipSlab*>(slab_handle);
    hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
    const int n_tiles = rows_n / 16;
    const int gx = (n_tiles + 3) / 4;
    switch (code_idx) {
#define CASE_GEMV1(C) \
    case C: \
        fitq2_gemv_a8_16x2_m1_kernel<C><<<dim3(gx, 1, 1), dim3(128, 1, 1), 0, stream>>>( \
            s->d_tiles, s->d_srow, d_a8, d_sx, d_sum_a, d_y, cols_k, words_per_tile, centre_x2, unit, a8_block, 0, n_tiles, rows_n); \
        return 0;
        CASE_GEMV1(0)  CASE_GEMV1(1)  CASE_GEMV1(2)  CASE_GEMV1(3)
        CASE_GEMV1(4)  CASE_GEMV1(5)  CASE_GEMV1(6)  CASE_GEMV1(7)
        CASE_GEMV1(8)  CASE_GEMV1(9)  CASE_GEMV1(10) CASE_GEMV1(11)
        CASE_GEMV1(12) CASE_GEMV1(13) CASE_GEMV1(14) CASE_GEMV1(15)
#undef CASE_GEMV1
    default:
        return -2;
    }
}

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
    int32_t* d_out_tok) {
    if (!slab_handle || max_grps <= 0 || cols_k <= 0) return -1;
    const auto* s = static_cast<const HipSlab*>(slab_handle);
    hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
    const float half_unit = 0.5f * unit;
    switch (code_idx) {
#define CASE_EXG(C) \
    case C: \
        fitq2_eval_exact_groups_m1_kernel<C><<<dim3(max_grps, 1, 1), dim3(256, 1, 1), 0, stream>>>( \
            d_grp_ids, d_grp_cnt_opt, s->d_tiles, s->d_srow, s->d_svh_bits, s->d_svh_zero, \
            d_a8, d_sx, d_sum_a, cols_k, words_per_tile, centre_x2, half_unit, rot_out, a8_block, d_out_val, d_out_tok); \
        return 0;
        CASE_EXG(0)  CASE_EXG(1)  CASE_EXG(2)  CASE_EXG(3)
        CASE_EXG(4)  CASE_EXG(5)  CASE_EXG(6)  CASE_EXG(7)
        CASE_EXG(8)  CASE_EXG(9)  CASE_EXG(10) CASE_EXG(11)
        CASE_EXG(12) CASE_EXG(13) CASE_EXG(14) CASE_EXG(15)
#undef CASE_EXG
    default:
        return -2;
    }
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
    int32_t mode,
    int32_t* out_did_epilogue,
    int32_t* out_is_wmma,
    uint64_t* out_gpu_ns,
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
    set_dev_if_needed();
    if (!ensure_stream(err_buf, err_cap)) return -3;
    const bool want_events = (out_gpu_ns != nullptr) && ensure_events(err_buf, err_cap);
    if (out_gpu_ns) *out_gpu_ns = 0;

    hipStream_t stream = g_scratch.stream;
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

    const void* src_a8 = a8_linear;
    const void* src_sx = sx;
    const void* src_sum = sum_a;
    if (ensure_pinned(&g_scratch.h_a8, &g_scratch.h_a8_cap, a8_n)) {
        std::memcpy(g_scratch.h_a8, a8_linear, a8_n * sizeof(int8_t));
        src_a8 = g_scratch.h_a8;
    }
    if (ensure_pinned(&g_scratch.h_sx, &g_scratch.h_sx_cap, blk_n)) {
        std::memcpy(g_scratch.h_sx, sx, blk_n * sizeof(float));
        src_sx = g_scratch.h_sx;
    }
    if (ensure_pinned(&g_scratch.h_sum_a, &g_scratch.h_sum_a_cap, blk_n)) {
        std::memcpy(g_scratch.h_sum_a, sum_a, blk_n * sizeof(int32_t));
        src_sum = g_scratch.h_sum_a;
    }

    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    hipError_t st = hipMemcpyAsync(g_scratch.d_a8, src_a8, a8_n * sizeof(int8_t), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) return fail_sync("hipMemcpyAsync a8 failed", st, -4);
    st = hipMemcpyAsync(g_scratch.d_sx, src_sx, blk_n * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) return fail_sync("hipMemcpyAsync sx failed", st, -4);
    st = hipMemcpyAsync(g_scratch.d_sum_a, src_sum, blk_n * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) return fail_sync("hipMemcpyAsync sum_a failed", st, -4);

    if (want_events) (void)hipEventRecord(g_scratch.ev_start, stream);
    DISPATCH_CODE_16(
        code_idx, launch_matmul_code, slab, g_scratch.d_a8, g_scratch.d_sx, g_scratch.d_sum_a, g_scratch.d_y,
        m, cols_k, words_per_tile, centre_x2, unit, a8_block, nt_begin, nt_end, row_width, mode, stream, out_is_wmma);
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("FITQ2 HIP kernel launch failed", st, -5);

    int did_epilogue = 0;
    const int r0 = nt_begin * 16;
    const int r1 = nt_end * 16;
    const bool no_reorder = (flags & kReorderMask) == 0u || r0 != 0 || r1 != rows_n;
    const bool has_svh = (slab->d_svh_bits != nullptr || slab->d_svh_zero != nullptr);
    if (no_reorder && rot_out == 128 && (row_width % 128) == 0) {
        fitq2_epilogue_wht128_kernel<<<dim3(row_width / 128, m, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_y, slab->d_svh_bits, slab->d_svh_zero, r0, row_width);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("FITQ2 WHT128 epilogue launch failed", st, -5);
        did_epilogue = 1;
    } else if (no_reorder && rot_out <= 1) {
        if (has_svh) {
            const int total = m * row_width;
            fitq2_epilogue_signs_kernel<<<dim3((total + 255) / 256, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                g_scratch.d_y, slab->d_svh_bits, slab->d_svh_zero, r0, row_width, m);
            st = hipGetLastError();
            if (st != hipSuccess) return fail_sync("FITQ2 sign epilogue launch failed", st, -5);
        }
        did_epilogue = 1;
    }
    if (want_events) (void)hipEventRecord(g_scratch.ev_stop, stream);

    const bool use_pinned_y = ensure_pinned(&g_scratch.h_y, &g_scratch.h_y_cap, y_n);
    if (use_pinned_y) {
        st = hipMemcpyAsync(g_scratch.h_y, g_scratch.d_y, y_n * sizeof(float), hipMemcpyDeviceToHost, stream);
    } else if (y_stride == row_width && nt_begin == 0) {
        st = hipMemcpyAsync(dst, g_scratch.d_y, y_n * sizeof(float), hipMemcpyDeviceToHost, stream);
    } else {
        st = hipMemcpy2DAsync(
            dst + nt_begin * 16, static_cast<size_t>(y_stride) * sizeof(float),
            g_scratch.d_y, static_cast<size_t>(row_width) * sizeof(float),
            static_cast<size_t>(row_width) * sizeof(float), static_cast<size_t>(m),
            hipMemcpyDeviceToHost, stream);
    }
    if (st != hipSuccess) return fail_sync("hipMemcpyAsync dst failed", st, -6);
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("hipStreamSynchronize matmul failed", st, -7);

    if (use_pinned_y) {
        if (y_stride == row_width && nt_begin == 0) {
            std::memcpy(dst, g_scratch.h_y, y_n * sizeof(float));
        } else {
            for (int mi = 0; mi < m; ++mi) {
                std::memcpy(
                    dst + static_cast<size_t>(mi) * static_cast<size_t>(y_stride) + nt_begin * 16,
                    g_scratch.h_y + static_cast<size_t>(mi) * static_cast<size_t>(row_width),
                    static_cast<size_t>(row_width) * sizeof(float));
            }
        }
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    if (out_did_epilogue) *out_did_epilogue = did_epilogue;
    return 0;
}

int misfit_fitq2_hip_matmul_f32(
    void* slab_handle,
    int32_t code_idx,
    int32_t rows_n,
    int32_t cols_k,
    int32_t words_per_tile,
    int32_t centre_x2,
    float unit,
    int32_t rot_in,
    int32_t rot_out,
    uint32_t flags,
    int32_t m,
    const float* x_f32,
    int32_t x_stride,
    float* dst,
    int32_t y_stride,
    int32_t nt_begin,
    int32_t nt_end,
    int32_t mode, // 0=auto(a16), 1=a16_gemv, 2=a16_wmma
    int32_t* out_did_epilogue,
    int32_t* out_is_wmma,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    (void)words_per_tile;
    (void)centre_x2;
    (void)unit;
    if (!slab_handle || !x_f32 || !dst || code_idx < 0 || code_idx > 15 || nt_begin >= nt_end || m <= 0) {
        write_err(err_buf, err_cap, "invalid matmul_f32 arguments");
        return -1;
    }
    if ((cols_k % 128) != 0 || x_stride != cols_k) {
        write_err(err_buf, err_cap, "matmul_f32 requires cols_k % 128 == 0 and contiguous x_stride == cols_k");
        return -2;
    }
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    set_dev_if_needed();
    if (!ensure_stream(err_buf, err_cap)) return -3;
    const bool want_events = (out_gpu_ns != nullptr) && ensure_events(err_buf, err_cap);
    if (out_gpu_ns) *out_gpu_ns = 0;

    hipStream_t stream = g_scratch.stream;
    auto* slab = static_cast<HipSlab*>(slab_handle);
    const int x_pitch = choose_x_pitch(cols_k);
    const int row_width = (nt_end - nt_begin) * 16;
    const size_t x_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    const size_t xf_n = static_cast<size_t>(m) * static_cast<size_t>(x_pitch);
    const size_t y_n = static_cast<size_t>(m) * static_cast<size_t>(row_width);

    const bool want_uma = uma_enabled();
    const bool uma_x = want_uma && ensure_mapped(&g_scratch.h_x_f32, &g_scratch.h_x_f32_dev, &g_scratch.h_x_f32_cap, x_n);
    const bool uma_y = want_uma && ensure_mapped(&g_scratch.h_uma_y, &g_scratch.h_uma_y_dev, &g_scratch.h_uma_y_cap, y_n);

    if (!uma_x && !ensure_buf(&g_scratch.d_x_in, &g_scratch.x_in_cap, x_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_x_f16, &g_scratch.x_f16_cap, xf_n, err_buf, err_cap)) return -3;
    if (!uma_y && !ensure_buf(&g_scratch.d_y, &g_scratch.y_cap, y_n, err_buf, err_cap)) return -3;

    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const float* dx_in = g_scratch.d_x_in;
    hipError_t st = hipSuccess;
    if (uma_x) {
        std::memcpy(g_scratch.h_x_f32, x_f32, x_n * sizeof(float));
        dx_in = g_scratch.h_x_f32_dev;
    } else {
        const void* src_x = x_f32;
        if (!want_uma && ensure_pinned(&g_scratch.h_y, &g_scratch.h_y_cap, x_n)) {
            std::memcpy(g_scratch.h_y, x_f32, x_n * sizeof(float));
            src_x = g_scratch.h_y;
        }
        st = hipMemcpyAsync(g_scratch.d_x_in, src_x, x_n * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("hipMemcpyAsync x_f32 failed", st, -4);
    }
    float* dy_ptr = uma_y ? g_scratch.h_uma_y_dev : g_scratch.d_y;

    if (want_events) (void)hipEventRecord(g_scratch.ev_start, stream);
    fitq2_prepare_f16_0213_kernel<<<dim3(cols_k / 128, m, 1), dim3(32, 1, 1), 0, stream>>>(
        dx_in, slab->d_suh_bits, g_scratch.d_x_f16, cols_k, x_pitch, rot_in);
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("FITQ2 A16 prepare launch failed", st, -5);

    DISPATCH_CODE_16(
        code_idx, launch_matmul_a16_code, slab, g_scratch.d_x_f16, x_pitch, dy_ptr,
        m, cols_k, nt_begin, nt_end, row_width, mode, stream, out_is_wmma);
    st = hipGetLastError();
    if (st != hipSuccess) return fail_sync("FITQ2 A16 matmul launch failed", st, -5);

    int did_epilogue = 0;
    const int r0 = nt_begin * 16;
    const int r1 = nt_end * 16;
    const bool no_reorder = (flags & kReorderMask) == 0u || r0 != 0 || r1 != rows_n;
    const bool has_svh = (slab->d_svh_bits != nullptr || slab->d_svh_zero != nullptr);
    if (no_reorder && rot_out == 128 && (row_width % 128) == 0) {
        fitq2_epilogue_wht128_kernel<<<dim3(row_width / 128, m, 1), dim3(32, 1, 1), 0, stream>>>(
            dy_ptr, slab->d_svh_bits, slab->d_svh_zero, r0, row_width);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("FITQ2 A16 WHT128 epilogue launch failed", st, -5);
        did_epilogue = 1;
    } else if (no_reorder && rot_out <= 1) {
        if (has_svh) {
            const int total = m * row_width;
            fitq2_epilogue_signs_kernel<<<dim3((total + 255) / 256, 1, 1), dim3(256, 1, 1), 0, stream>>>(
                dy_ptr, slab->d_svh_bits, slab->d_svh_zero, r0, row_width, m);
            st = hipGetLastError();
            if (st != hipSuccess) return fail_sync("FITQ2 A16 sign epilogue launch failed", st, -5);
        }
        did_epilogue = 1;
    }
    if (want_events) (void)hipEventRecord(g_scratch.ev_stop, stream);

    const bool use_pinned_y = !uma_y && !want_uma && ensure_pinned(&g_scratch.h_y, &g_scratch.h_y_cap, y_n);
    if (!uma_y) {
        if (use_pinned_y) {
            st = hipMemcpyAsync(g_scratch.h_y, g_scratch.d_y, y_n * sizeof(float), hipMemcpyDeviceToHost, stream);
        } else if (y_stride == row_width && nt_begin == 0) {
            st = hipMemcpyAsync(dst, g_scratch.d_y, y_n * sizeof(float), hipMemcpyDeviceToHost, stream);
        } else {
            st = hipMemcpy2DAsync(
                dst + nt_begin * 16, static_cast<size_t>(y_stride) * sizeof(float),
                g_scratch.d_y, static_cast<size_t>(row_width) * sizeof(float),
                static_cast<size_t>(row_width) * sizeof(float), static_cast<size_t>(m),
                hipMemcpyDeviceToHost, stream);
        }
        if (st != hipSuccess) return fail_sync("hipMemcpyAsync dst a16 failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) return fail_sync("hipStreamSynchronize matmul_f32 failed", st, -7);

    if (uma_y || use_pinned_y) {
        const float* src_y = uma_y ? g_scratch.h_uma_y : g_scratch.h_y;
        if (y_stride == row_width && nt_begin == 0) {
            std::memcpy(dst, src_y, y_n * sizeof(float));
        } else {
            for (int mi = 0; mi < m; ++mi) {
                std::memcpy(
                    dst + static_cast<size_t>(mi) * static_cast<size_t>(y_stride) + nt_begin * 16,
                    src_y + static_cast<size_t>(mi) * static_cast<size_t>(row_width),
                    static_cast<size_t>(row_width) * sizeof(float));
            }
        }
    }
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    if (out_did_epilogue) *out_did_epilogue = did_epilogue;
    return 0;
}

// Device-resident A16 FITQ 2.0 matmul launch on a caller-provided stream with zero host sync.
// Supports WHT-128 / sign epilogues and DeltaNet 24x3 / 12x3 reorder (via d_reorder_tmp).
int misfit_fitq2_hip_launch_matmul_f32_dev(
    void* slab_handle,
    int32_t code_idx,
    int32_t rows_n,
    int32_t cols_k,
    int32_t rot_in,
    int32_t rot_out,
    uint32_t flags,
    int32_t m,
    const float* d_x_f32,
    uint16_t* d_x_f16,
    int32_t x_pitch,
    float* d_y_out,
    float* d_reorder_tmp,
    int32_t mode,
    void* stream_ptr,
    int32_t* out_is_wmma,
    char* err_buf,
    int err_cap) {
    if (!slab_handle || !d_x_f32 || !d_x_f16 || !d_y_out || code_idx < 0 || code_idx >= 16 ||
        rows_n <= 0 || cols_k <= 0 || (rows_n & 15) != 0 || (cols_k & 127) != 0 || m <= 0) {
        write_err(err_buf, err_cap, "invalid arguments in misfit_fitq2_hip_launch_matmul_f32_dev");
        return -1;
    }
    int reorder_ng = 0;
    if ((flags & 1u) != 0u && (rows_n % 72) == 0) reorder_ng = 24;
    else if ((flags & 2u) != 0u && (rows_n % 36) == 0) reorder_ng = 12;
    if (reorder_ng > 0 && !d_reorder_tmp) {
        write_err(err_buf, err_cap, "missing d_reorder_tmp for DeltaNet FITQ2 reorder");
        return -1;
    }
    if (rot_out > 1 && rot_out != 128) {
        write_err(err_buf, err_cap, "unsupported rot_out in dev FITQ2 launch (expected 1 or 128)");
        return -1;
    }
    auto* slab = static_cast<HipSlab*>(slab_handle);
    hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
    float* dy_work = (reorder_ng > 0) ? d_reorder_tmp : d_y_out;

    fitq2_prepare_f16_0213_kernel<<<dim3(cols_k / 128, m, 1), dim3(32, 1, 1), 0, stream>>>(
        d_x_f32, slab->d_suh_bits, d_x_f16, cols_k, x_pitch, rot_in);
    hipError_t st = hipGetLastError();
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "FITQ2 dev prepare launch failed", st); return -5; }

    DISPATCH_CODE_16(
        code_idx, launch_matmul_a16_code, slab, d_x_f16, x_pitch, dy_work,
        m, cols_k, 0, rows_n / 16, rows_n, mode, stream, out_is_wmma);
    st = hipGetLastError();
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "FITQ2 dev matmul launch failed", st); return -5; }

    const bool has_svh = (slab->d_svh_bits != nullptr || slab->d_svh_zero != nullptr);
    if (rot_out == 128 && (rows_n % 128) == 0) {
        fitq2_epilogue_wht128_kernel<<<dim3(rows_n / 128, m, 1), dim3(32, 1, 1), 0, stream>>>(
            dy_work, slab->d_svh_bits, slab->d_svh_zero, 0, rows_n);
        st = hipGetLastError();
        if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "FITQ2 dev WHT128 epilogue failed", st); return -5; }
    } else if (rot_out <= 1 && has_svh) {
        const int total = m * rows_n;
        fitq2_epilogue_signs_kernel<<<dim3((total + 255) / 256, 1, 1), dim3(256, 1, 1), 0, stream>>>(
            dy_work, slab->d_svh_bits, slab->d_svh_zero, 0, rows_n, m);
        st = hipGetLastError();
        if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "FITQ2 dev sign epilogue failed", st); return -5; }
    }
    if (reorder_ng > 0) {
        const int total = m * rows_n;
        fitq2_deltanet_reorder_kernel<<<dim3((total + 255) / 256, 1, 1), dim3(256, 1, 1), 0, stream>>>(
            dy_work, d_y_out, m, rows_n, reorder_ng);
        st = hipGetLastError();
        if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "FITQ2 dev deltanet reorder failed", st); return -5; }
    }
    return 0;
}

int misfit_fitq2_hip_matmul_f32_resident(
    void* slab_handle,
    int32_t code_idx,
    int32_t rows_n,
    int32_t cols_k,
    int32_t rot_in,
    int32_t rot_out,
    int32_t m,
    const float* x_f32,
    float* dst,
    int32_t mode, // 0=auto(a16), 1=a16_gemv, 2=a16_wmma
    int32_t iters,
    uint64_t* out_gpu_ns_per_iter,
    char* err_buf,
    int err_cap) {
    (void)rows_n;
    if (!slab_handle || !x_f32 || !dst || code_idx < 0 || code_idx > 15 || m <= 0 || iters <= 0 || (cols_k % 128) != 0) {
        write_err(err_buf, err_cap, "invalid matmul_f32_resident arguments");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    set_dev_if_needed();
    if (!ensure_stream(err_buf, err_cap) || !ensure_events(err_buf, err_cap)) return -2;
    hipStream_t stream = g_scratch.stream;
    auto* slab = static_cast<HipSlab*>(slab_handle);
    const int x_pitch = choose_x_pitch(cols_k);
    const int row_width = rows_n;
    const size_t x_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    const size_t xf_n = static_cast<size_t>(m) * static_cast<size_t>(x_pitch);
    const size_t y_n = static_cast<size_t>(m) * static_cast<size_t>(row_width);
    if (!ensure_buf(&g_scratch.d_x_in, &g_scratch.x_in_cap, x_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_x_f16, &g_scratch.x_f16_cap, xf_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_y, &g_scratch.y_cap, y_n, err_buf, err_cap)) return -3;
    hipError_t st = hipMemcpyAsync(g_scratch.d_x_in, x_f32, x_n * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "resident H2D failed", st); return -4; }
    fitq2_prepare_f16_0213_kernel<<<dim3(cols_k / 128, m, 1), dim3(32, 1, 1), 0, stream>>>(
        g_scratch.d_x_in, slab->d_suh_bits, g_scratch.d_x_f16, cols_k, x_pitch, rot_in);
    // Warmup one launch before timing
    DISPATCH_CODE_16(code_idx, launch_matmul_a16_code, slab, g_scratch.d_x_f16, x_pitch, g_scratch.d_y,
                     m, cols_k, 0, rows_n / 16, row_width, mode, stream, nullptr);
    (void)hipStreamSynchronize(stream);
    (void)hipEventRecord(g_scratch.ev_start, stream);
    for (int it = 0; it < iters; ++it) {
        DISPATCH_CODE_16(code_idx, launch_matmul_a16_code, slab, g_scratch.d_x_f16, x_pitch, g_scratch.d_y,
                         m, cols_k, 0, rows_n / 16, row_width, mode, stream, nullptr);
    }
    if (rot_out == 128 && (row_width % 128) == 0) {
        fitq2_epilogue_wht128_kernel<<<dim3(row_width / 128, m, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_y, slab->d_svh_bits, slab->d_svh_zero, 0, row_width);
    }
    (void)hipEventRecord(g_scratch.ev_stop, stream);
    st = hipGetLastError();
    if (st != hipSuccess) { (void)hipStreamSynchronize(stream); write_hip_err(err_buf, err_cap, "resident launch failed", st); return -5; }
    st = hipMemcpyAsync(dst, g_scratch.d_y, y_n * sizeof(float), hipMemcpyDeviceToHost, stream);
    if (st != hipSuccess) { (void)hipStreamSynchronize(stream); write_hip_err(err_buf, err_cap, "resident D2H failed", st); return -6; }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "resident sync failed", st); return -7; }
    if (out_gpu_ns_per_iter) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns_per_iter = static_cast<uint64_t>((ms * 1e6f) / float(iters));
        } else {
            *out_gpu_ns_per_iter = 0;
        }
    }
    return 0;
}

int misfit_fitq2_hip_matmul_a8_resident(
    void* slab_handle,
    int32_t code_idx,
    int32_t rows_n,
    int32_t cols_k,
    int32_t words_per_tile,
    int32_t centre_x2,
    float unit,
    int32_t rot_out,
    int32_t m,
    int32_t a8_block,
    const int8_t* a8_linear,
    const float* sx,
    const int32_t* sum_a,
    float* dst,
    int32_t mode, // 0=auto, 1=gemv, 2=wmma
    int32_t iters,
    uint64_t* out_gpu_ns_per_iter,
    char* err_buf,
    int err_cap) {
    if (!slab_handle || !a8_linear || !sx || !sum_a || !dst || code_idx < 0 || code_idx > 15 || m <= 0 || iters <= 0) {
        write_err(err_buf, err_cap, "invalid matmul_a8_resident arguments");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    set_dev_if_needed();
    if (!ensure_stream(err_buf, err_cap) || !ensure_events(err_buf, err_cap)) return -2;
    hipStream_t stream = g_scratch.stream;
    auto* slab = static_cast<HipSlab*>(slab_handle);
    const int n_blk = cols_k / a8_block;
    const size_t a8_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    const size_t blk_n = static_cast<size_t>(m) * static_cast<size_t>(n_blk);
    const size_t y_n = static_cast<size_t>(m) * static_cast<size_t>(rows_n);
    if (!ensure_buf(&g_scratch.d_a8, &g_scratch.a8_cap, a8_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_sx, &g_scratch.sx_cap, blk_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_sum_a, &g_scratch.sum_a_cap, blk_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_y, &g_scratch.y_cap, y_n, err_buf, err_cap)) return -3;
    hipError_t st = hipMemcpyAsync(g_scratch.d_a8, a8_linear, a8_n * sizeof(int8_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(g_scratch.d_sx, sx, blk_n * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(g_scratch.d_sum_a, sum_a, blk_n * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "a8 resident H2D failed", st); return -4; }
    DISPATCH_CODE_16(code_idx, launch_matmul_code, slab, g_scratch.d_a8, g_scratch.d_sx, g_scratch.d_sum_a, g_scratch.d_y,
                     m, cols_k, words_per_tile, centre_x2, unit, a8_block, 0, rows_n / 16, rows_n, mode, stream, nullptr);
    (void)hipStreamSynchronize(stream);
    (void)hipEventRecord(g_scratch.ev_start, stream);
    for (int it = 0; it < iters; ++it) {
        DISPATCH_CODE_16(code_idx, launch_matmul_code, slab, g_scratch.d_a8, g_scratch.d_sx, g_scratch.d_sum_a, g_scratch.d_y,
                         m, cols_k, words_per_tile, centre_x2, unit, a8_block, 0, rows_n / 16, rows_n, mode, stream, nullptr);
    }
    if (rot_out == 128 && (rows_n % 128) == 0) {
        fitq2_epilogue_wht128_kernel<<<dim3(rows_n / 128, m, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_y, slab->d_svh_bits, slab->d_svh_zero, 0, rows_n);
    }
    (void)hipEventRecord(g_scratch.ev_stop, stream);
    st = hipGetLastError();
    if (st != hipSuccess) { (void)hipStreamSynchronize(stream); write_hip_err(err_buf, err_cap, "a8 resident launch failed", st); return -5; }
    st = hipMemcpyAsync(dst, g_scratch.d_y, y_n * sizeof(float), hipMemcpyDeviceToHost, stream);
    if (st != hipSuccess) { (void)hipStreamSynchronize(stream); write_hip_err(err_buf, err_cap, "a8 resident D2H failed", st); return -6; }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) { write_hip_err(err_buf, err_cap, "a8 resident sync failed", st); return -7; }
    if (out_gpu_ns_per_iter) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns_per_iter = static_cast<uint64_t>((ms * 1e6f) / float(iters));
        } else {
            *out_gpu_ns_per_iter = 0;
        }
    }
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
    set_dev_if_needed();
    if (!ensure_stream(err_buf, err_cap)) return -2;
    hipStream_t stream = g_scratch.stream;
    auto* slab = static_cast<HipSlab*>(slab_handle);
    const size_t a8_n = static_cast<size_t>(m) * static_cast<size_t>(cols_k);
    const size_t out_n = static_cast<size_t>(m) * static_cast<size_t>(rows_n);
    if (!ensure_buf(&g_scratch.d_a8, &g_scratch.a8_cap, a8_n, err_buf, err_cap)) return -2;
    if (!ensure_buf(&g_scratch.d_out_s32, &g_scratch.out_s32_cap, out_n, err_buf, err_cap)) return -2;
    hipError_t st = hipMemcpyAsync(g_scratch.d_a8, a8_linear, a8_n * sizeof(int8_t), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        write_hip_err(err_buf, err_cap, "hipMemcpyAsync a8 raw_mac failed", st);
        return -3;
    }

    DISPATCH_CODE_16(
        code_idx, launch_raw_mac_code, slab, g_scratch.d_a8, g_scratch.d_out_s32,
        m, rows_n, cols_k, words_per_tile, use_wmma, stream);
    st = hipGetLastError();
    if (st != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        write_hip_err(err_buf, err_cap, "FITQ2 raw_mac launch failed", st);
        return -4;
    }
    st = hipMemcpyAsync(out_s32, g_scratch.d_out_s32, out_n * sizeof(int32_t), hipMemcpyDeviceToHost, stream);
    if (st != hipSuccess) {
        (void)hipStreamSynchronize(stream);
        write_hip_err(err_buf, err_cap, "hipMemcpyAsync raw_mac dst failed", st);
        return -5;
    }
    st = hipStreamSynchronize(stream);
    if (st != hipSuccess) {
        write_hip_err(err_buf, err_cap, "hipStreamSynchronize raw_mac failed", st);
        return -6;
    }
    return 0;
}

int misfit_fitq2_hip_moe_layer(
    const float* latent_in,
    int32_t lat,
    int32_t d_ff,
    int32_t n_tok,
    float relu_clamp,
    int32_t n_act,
    int32_t shared_up_suh,
    const MoeExpertRaw* experts,
    int32_t total_rows,
    const int32_t* tok_idx,
    const int32_t* tok_offs,
    const int32_t* tok_src,
    const float* tok_wt,
    float* latent_out,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!latent_in || !experts || !latent_out || n_tok <= 0 || n_act <= 0 || lat <= 0 || d_ff <= 0 ||
        (lat % 128) != 0 || (d_ff % 128) != 0) {
        write_err(err_buf, err_cap, "invalid moe_layer arguments");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    set_dev_if_needed();
    if (!ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && ensure_events(err_buf, err_cap);
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_scratch.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const float inv_clamp = 1.0f / relu_clamp;
    const int n_blk_in = lat / 128;
    const int n_blk_h = d_ff / 128;

    // Fast batched decode path (`n_tok == 1`, `n_act <= 64`)
    if (n_tok == 1 && n_act <= 64) {
        const size_t lat_n = static_cast<size_t>(lat);
        const size_t a8_in_n = static_cast<size_t>(shared_up_suh ? 1 : n_act) * static_cast<size_t>(lat);
        const size_t blk_in_n = static_cast<size_t>(shared_up_suh ? 1 : n_act) * static_cast<size_t>(n_blk_in);
        const size_t h_n = static_cast<size_t>(n_act) * static_cast<size_t>(d_ff);
        const size_t h_blk_n = static_cast<size_t>(n_act) * static_cast<size_t>(n_blk_h);
        const size_t exp_out_n = static_cast<size_t>(n_act) * static_cast<size_t>(lat);

        if (!ensure_buf(&g_scratch.d_moe_lat_in, &g_scratch.moe_lat_in_cap, lat_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_lat_out, &g_scratch.moe_lat_out_cap, lat_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_a8, &g_scratch.a8_cap, a8_in_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_sx, &g_scratch.sx_cap, blk_in_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_sum_a, &g_scratch.sum_a_cap, blk_in_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_h, &g_scratch.moe_h_cap, h_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_h_q8, &g_scratch.moe_h_q8_cap, h_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_h_sx, &g_scratch.moe_h_sx_cap, h_blk_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_h_sa, &g_scratch.moe_h_sa_cap, h_blk_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_exp_out, &g_scratch.moe_exp_out_cap, exp_out_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_descs, &g_scratch.moe_descs_cap, static_cast<size_t>(2 * n_act), err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_ptrs, &g_scratch.moe_ptrs_cap, static_cast<size_t>(5 * n_act), err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_i32, &g_scratch.moe_i32_cap, static_cast<size_t>(n_act), err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_wt, &g_scratch.moe_wt_cap, static_cast<size_t>(n_act), err_buf, err_cap)) return -3;

        // Pack descriptors grouped by code_idx so each launch is 100% template-specialized (0 spills).
        MoeExpertDesc up_descs[64];
        MoeExpertDesc dn_descs[64];
        int up_off[16], up_cnt[16] = {};
        int dn_off[16], dn_cnt[16] = {};
        const uint32_t* ptrs[64 * 5];
        int32_t row_exp[64];
        float wts[64];
        for (int i = 0; i < n_act; ++i) {
            ++up_cnt[experts[i].up_code_idx];
            ++dn_cnt[experts[i].dn_code_idx];
            auto* up_s = static_cast<HipSlab*>(experts[i].up_slab);
            auto* dn_s = static_cast<HipSlab*>(experts[i].dn_slab);
            ptrs[i] = up_s->d_svh_bits;
            ptrs[n_act + i] = up_s->d_svh_zero;
            ptrs[2 * n_act + i] = dn_s->d_suh_bits;
            ptrs[3 * n_act + i] = dn_s->d_svh_bits;
            ptrs[4 * n_act + i] = dn_s->d_svh_zero;
            row_exp[i] = i;
            wts[i] = experts[i].m1_wt;
        }
        int cur_u = 0, cur_d = 0;
        for (int c = 0; c < 16; ++c) {
            up_off[c] = cur_u; cur_u += up_cnt[c];
            dn_off[c] = cur_d; cur_d += dn_cnt[c];
        }
        int up_pos[16], dn_pos[16];
        std::memcpy(up_pos, up_off, sizeof(up_off));
        std::memcpy(dn_pos, dn_off, sizeof(dn_off));
        for (int i = 0; i < n_act; ++i) {
            const auto& e = experts[i];
            auto* up_s = static_cast<HipSlab*>(e.up_slab);
            auto* dn_s = static_cast<HipSlab*>(e.dn_slab);
            up_descs[up_pos[e.up_code_idx]++] = MoeExpertDesc{
                up_s->d_tiles, up_s->d_srow, up_s->d_svh_bits, up_s->d_svh_zero, up_s->d_suh_bits,
                e.up_words_per_tile, e.up_centre_x2, e.up_unit, e.m1_wt, i, e.up_code_idx
            };
            dn_descs[dn_pos[e.dn_code_idx]++] = MoeExpertDesc{
                dn_s->d_tiles, dn_s->d_srow, dn_s->d_svh_bits, dn_s->d_svh_zero, dn_s->d_suh_bits,
                e.dn_words_per_tile, e.dn_centre_x2, e.dn_unit, e.m1_wt, i, e.dn_code_idx
            };
        }

        const bool use_pin_in = ensure_pinned(&g_scratch.h_y, &g_scratch.h_y_cap, lat_n);
        if (use_pin_in) std::memcpy(g_scratch.h_y, latent_in, lat_n * sizeof(float));
        hipError_t st = hipMemcpyAsync(g_scratch.d_moe_lat_in, use_pin_in ? g_scratch.h_y : latent_in,
                                       lat_n * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("moe m1 H2D latent_in failed", st, -4);
        st = hipMemcpyAsync(g_scratch.d_moe_descs, up_descs, static_cast<size_t>(n_act) * sizeof(MoeExpertDesc), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("moe m1 H2D up_descs failed", st, -4);
        st = hipMemcpyAsync(g_scratch.d_moe_descs + n_act, dn_descs, static_cast<size_t>(n_act) * sizeof(MoeExpertDesc), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("moe m1 H2D dn_descs failed", st, -4);
        st = hipMemcpyAsync(g_scratch.d_moe_ptrs, ptrs, static_cast<size_t>(5 * n_act) * sizeof(uint32_t*), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("moe m1 H2D ptrs failed", st, -4);
        st = hipMemcpyAsync(g_scratch.d_moe_i32, row_exp, static_cast<size_t>(n_act) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("moe m1 H2D row_exp failed", st, -4);
        st = hipMemcpyAsync(g_scratch.d_moe_wt, wts, static_cast<size_t>(n_act) * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("moe m1 H2D wts failed", st, -4);

        if (want_events) (void)hipEventRecord(g_scratch.ev_start, stream);
        if (shared_up_suh) {
            auto* up0 = static_cast<HipSlab*>(experts[0].up_slab);
            fitq2_prepare_a8_128_kernel<<<dim3(n_blk_in, 1, 1), dim3(32, 1, 1), 0, stream>>>(
                g_scratch.d_moe_lat_in, up0->d_suh_bits, g_scratch.d_a8, g_scratch.d_sx, g_scratch.d_sum_a, lat);
        } else {
            for (int i = 0; i < n_act; ++i) {
                auto* up_s = static_cast<HipSlab*>(experts[i].up_slab);
                fitq2_prepare_a8_128_kernel<<<dim3(n_blk_in, 1, 1), dim3(32, 1, 1), 0, stream>>>(
                    g_scratch.d_moe_lat_in, up_s->d_suh_bits,
                    g_scratch.d_a8 + static_cast<size_t>(i) * lat,
                    g_scratch.d_sx + static_cast<size_t>(i) * n_blk_in,
                    g_scratch.d_sum_a + static_cast<size_t>(i) * n_blk_in,
                    lat);
            }
        }
        for (int c = 0; c < 16; ++c) {
            if (up_cnt[c] == 0) continue;
            DISPATCH_CODE_16(
                c, launch_moe_gemv_m1_code,
                g_scratch.d_moe_descs + up_off[c], up_cnt[c],
                g_scratch.d_a8, g_scratch.d_sx, g_scratch.d_sum_a,
                g_scratch.d_moe_h, d_ff, lat, shared_up_suh ? 0 : 1, stream);
        }
        fitq2_up_epilogue_relu2_a8_128_kernel<<<dim3(n_blk_h, n_act, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_h,
            g_scratch.d_moe_ptrs,
            g_scratch.d_moe_ptrs + n_act,
            g_scratch.d_moe_ptrs + 2 * n_act,
            g_scratch.d_moe_i32,
            g_scratch.d_moe_h_q8,
            g_scratch.d_moe_h_sx,
            g_scratch.d_moe_h_sa,
            d_ff, relu_clamp, inv_clamp);
        for (int c = 0; c < 16; ++c) {
            if (dn_cnt[c] == 0) continue;
            DISPATCH_CODE_16(
                c, launch_moe_gemv_m1_code,
                g_scratch.d_moe_descs + n_act + dn_off[c], dn_cnt[c],
                g_scratch.d_moe_h_q8, g_scratch.d_moe_h_sx, g_scratch.d_moe_h_sa,
                g_scratch.d_moe_exp_out, lat, d_ff, 1, stream);
        }
        fitq2_moe_down_epilogue_reduce_m1<<<dim3(n_blk_in, 1, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_exp_out,
            g_scratch.d_moe_ptrs + 3 * n_act,
            g_scratch.d_moe_ptrs + 4 * n_act,
            g_scratch.d_moe_wt,
            g_scratch.d_moe_lat_out,
            n_act, lat);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("moe m1 kernel launch failed", st, -5);
        if (want_events) (void)hipEventRecord(g_scratch.ev_stop, stream);

        st = hipMemcpyAsync(use_pin_in ? g_scratch.h_y : latent_out, g_scratch.d_moe_lat_out,
                            lat_n * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) return fail_sync("moe m1 D2H latent_out failed", st, -6);
        st = hipStreamSynchronize(stream);
        if (st != hipSuccess) return fail_sync("moe m1 sync failed", st, -7);
        if (use_pin_in) std::memcpy(latent_out, g_scratch.h_y, lat_n * sizeof(float));
        if (want_events) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
                *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
            }
        }
        return 0;
    }

    // Batched prefill path (`n_tok > 1`), MALL-sized chunks (<= 1024 rows => d_h <= 16 MiB)
    if (!tok_idx || !tok_offs || !tok_src || !tok_wt || total_rows <= 0) {
        write_err(err_buf, err_cap, "invalid moe_layer prefill index arguments");
        return -1;
    }
    constexpr int kChunkRows = 1024;
    const size_t lat_in_n = static_cast<size_t>(n_tok) * static_cast<size_t>(lat);
    const size_t chunk_in_n = static_cast<size_t>(kChunkRows) * static_cast<size_t>(lat);
    const size_t chunk_blk_in_n = static_cast<size_t>(kChunkRows) * static_cast<size_t>(n_blk_in);
    const size_t chunk_h_n = static_cast<size_t>(kChunkRows) * static_cast<size_t>(d_ff);
    const size_t chunk_blk_h_n = static_cast<size_t>(kChunkRows) * static_cast<size_t>(n_blk_h);
    const size_t exp_out_n = static_cast<size_t>(total_rows) * static_cast<size_t>(lat);
    const size_t i32_n = static_cast<size_t>(total_rows) * 3u + static_cast<size_t>(n_tok + 1);

    if (!ensure_buf(&g_scratch.d_moe_lat_in, &g_scratch.moe_lat_in_cap, lat_in_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_lat_out, &g_scratch.moe_lat_out_cap, lat_in_n, err_buf, err_cap)) return -3;
    if (shared_up_suh) {
        if (!ensure_buf(&g_scratch.d_moe_a8_tok, &g_scratch.moe_a8_tok_cap, lat_in_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_sx_tok, &g_scratch.moe_sx_tok_cap, static_cast<size_t>(n_tok) * n_blk_in, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_sa_tok, &g_scratch.moe_sa_tok_cap, static_cast<size_t>(n_tok) * n_blk_in, err_buf, err_cap)) return -3;
    } else {
        if (!ensure_buf(&g_scratch.d_moe_x_exp, &g_scratch.moe_x_exp_cap, chunk_in_n, err_buf, err_cap)) return -3;
    }
    if (!ensure_buf(&g_scratch.d_a8, &g_scratch.a8_cap, chunk_in_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_sx, &g_scratch.sx_cap, chunk_blk_in_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_sum_a, &g_scratch.sum_a_cap, chunk_blk_in_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_h, &g_scratch.moe_h_cap, chunk_h_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_h_q8, &g_scratch.moe_h_q8_cap, chunk_h_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_h_sx, &g_scratch.moe_h_sx_cap, chunk_blk_h_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_h_sa, &g_scratch.moe_h_sa_cap, chunk_blk_h_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_exp_out, &g_scratch.moe_exp_out_cap, exp_out_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_ptrs, &g_scratch.moe_ptrs_cap, static_cast<size_t>(5 * n_act), err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_i32, &g_scratch.moe_i32_cap, i32_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_wt, &g_scratch.moe_wt_cap, static_cast<size_t>(total_rows), err_buf, err_cap)) return -3;

    // Build pointer tables and row_to_exp once (zero H2D inside the chunk loop).
    const size_t ptr_n = static_cast<size_t>(5 * n_act);
    const uint32_t** h_ptrs = static_cast<const uint32_t**>(std::malloc(ptr_n * sizeof(uint32_t*)));
    int32_t* h_row_exp = static_cast<int32_t*>(std::malloc(static_cast<size_t>(total_rows) * sizeof(int32_t)));
    if (!h_ptrs || !h_row_exp) {
        std::free(h_ptrs);
        std::free(h_row_exp);
        write_err(err_buf, err_cap, "host malloc failed in moe_layer");
        return -3;
    }
    for (int i = 0; i < n_act; ++i) {
        auto* up_s = static_cast<HipSlab*>(experts[i].up_slab);
        auto* dn_s = static_cast<HipSlab*>(experts[i].dn_slab);
        h_ptrs[i] = up_s->d_svh_bits;
        h_ptrs[n_act + i] = up_s->d_svh_zero;
        h_ptrs[2 * n_act + i] = dn_s->d_suh_bits;
        h_ptrs[3 * n_act + i] = dn_s->d_svh_bits;
        h_ptrs[4 * n_act + i] = dn_s->d_svh_zero;
        for (int r = 0; r < experts[i].m_rows; ++r) {
            h_row_exp[experts[i].row_off + r] = i;
        }
    }

    int32_t* d_tok_idx = g_scratch.d_moe_i32;
    int32_t* d_row_exp = d_tok_idx + total_rows;
    int32_t* d_tok_src = d_row_exp + total_rows;
    int32_t* d_tok_offs = d_tok_src + total_rows;

    const bool use_pin_in = ensure_pinned(&g_scratch.h_y, &g_scratch.h_y_cap, lat_in_n);
    if (use_pin_in) std::memcpy(g_scratch.h_y, latent_in, lat_in_n * sizeof(float));
    hipError_t st = hipMemcpyAsync(g_scratch.d_moe_lat_in, use_pin_in ? g_scratch.h_y : latent_in,
                                   lat_in_n * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(g_scratch.d_moe_ptrs, h_ptrs, ptr_n * sizeof(uint32_t*), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(d_tok_idx, tok_idx, static_cast<size_t>(total_rows) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(d_row_exp, h_row_exp, static_cast<size_t>(total_rows) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(d_tok_src, tok_src, static_cast<size_t>(total_rows) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(d_tok_offs, tok_offs, static_cast<size_t>(n_tok + 1) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(g_scratch.d_moe_wt, tok_wt, static_cast<size_t>(total_rows) * sizeof(float), hipMemcpyHostToDevice, stream);
    // Sync only isn't needed before freeing h_ptrs/h_row_exp if we free after hipStreamSynchronize below!
    if (st != hipSuccess) {
        std::free(h_ptrs);
        std::free(h_row_exp);
        return fail_sync("moe prefill H2D failed", st, -4);
    }

    if (want_events) (void)hipEventRecord(g_scratch.ev_start, stream);
    if (shared_up_suh) {
        auto* up0 = static_cast<HipSlab*>(experts[0].up_slab);
        fitq2_prepare_a8_128_kernel<<<dim3(n_blk_in, n_tok, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_lat_in, up0->d_suh_bits, g_scratch.d_moe_a8_tok, g_scratch.d_moe_sx_tok, g_scratch.d_moe_sa_tok, lat);
    }

    // Stream expert slices in <= 1024-row MALL-resident chunks.
    int row_cur = 0;
    while (row_cur < total_rows) {
        const int chunk_rows = (total_rows - row_cur > kChunkRows) ? kChunkRows : (total_rows - row_cur);
        const int row_end = row_cur + chunk_rows;
        if (shared_up_suh) {
            fitq2_gather_a8_kernel<<<dim3(chunk_rows, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                g_scratch.d_moe_a8_tok, g_scratch.d_moe_sx_tok, g_scratch.d_moe_sa_tok,
                d_tok_idx + row_cur, g_scratch.d_a8, g_scratch.d_sx, g_scratch.d_sum_a, chunk_rows, lat);
        } else {
            fitq2_gather_f32_kernel<<<dim3(chunk_rows, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                g_scratch.d_moe_lat_in, d_tok_idx + row_cur, g_scratch.d_moe_x_exp, chunk_rows, lat);
        }

        // Launch all up projections for slices overlapping [row_cur, row_end)
        for (int i = 0; i < n_act; ++i) {
            const auto& e = experts[i];
            const int s0 = (e.row_off > row_cur) ? e.row_off : row_cur;
            const int s1 = (e.row_off + e.m_rows < row_end) ? (e.row_off + e.m_rows) : row_end;
            if (s0 >= s1) continue;
            const int local_off = s0 - row_cur;
            const int take = s1 - s0;
            auto* up_s = static_cast<HipSlab*>(e.up_slab);
            if (!shared_up_suh) {
                fitq2_prepare_a8_128_kernel<<<dim3(n_blk_in, take, 1), dim3(32, 1, 1), 0, stream>>>(
                    g_scratch.d_moe_x_exp + static_cast<size_t>(local_off) * lat,
                    up_s->d_suh_bits,
                    g_scratch.d_a8 + static_cast<size_t>(local_off) * lat,
                    g_scratch.d_sx + static_cast<size_t>(local_off) * n_blk_in,
                    g_scratch.d_sum_a + static_cast<size_t>(local_off) * n_blk_in,
                    lat);
            }
            DISPATCH_CODE_16(
                e.up_code_idx, launch_matmul_code, up_s,
                g_scratch.d_a8 + static_cast<size_t>(local_off) * lat,
                g_scratch.d_sx + static_cast<size_t>(local_off) * n_blk_in,
                g_scratch.d_sum_a + static_cast<size_t>(local_off) * n_blk_in,
                g_scratch.d_moe_h + static_cast<size_t>(local_off) * d_ff,
                take, lat, e.up_words_per_tile, e.up_centre_x2, e.up_unit, 128, 0, d_ff / 16, d_ff, 0, stream, nullptr);
        }

        // Single fused WHT-128 + up.svh + clamped_relu2 + dn.suh + WHT-128 + A8 across the entire chunk!
        fitq2_up_epilogue_relu2_a8_128_kernel<<<dim3(n_blk_h, chunk_rows, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_h,
            g_scratch.d_moe_ptrs,
            g_scratch.d_moe_ptrs + n_act,
            g_scratch.d_moe_ptrs + 2 * n_act,
            d_row_exp + row_cur,
            g_scratch.d_moe_h_q8,
            g_scratch.d_moe_h_sx,
            g_scratch.d_moe_h_sa,
            d_ff, relu_clamp, inv_clamp);

        // Launch all down projections for slices overlapping [row_cur, row_end)
        for (int i = 0; i < n_act; ++i) {
            const auto& e = experts[i];
            const int s0 = (e.row_off > row_cur) ? e.row_off : row_cur;
            const int s1 = (e.row_off + e.m_rows < row_end) ? (e.row_off + e.m_rows) : row_end;
            if (s0 >= s1) continue;
            const int local_off = s0 - row_cur;
            const int take = s1 - s0;
            auto* dn_s = static_cast<HipSlab*>(e.dn_slab);
            DISPATCH_CODE_16(
                e.dn_code_idx, launch_matmul_code, dn_s,
                g_scratch.d_moe_h_q8 + static_cast<size_t>(local_off) * d_ff,
                g_scratch.d_moe_h_sx + static_cast<size_t>(local_off) * n_blk_h,
                g_scratch.d_moe_h_sa + static_cast<size_t>(local_off) * n_blk_h,
                g_scratch.d_moe_exp_out + static_cast<size_t>(s0) * lat,
                take, d_ff, e.dn_words_per_tile, e.dn_centre_x2, e.dn_unit, 128, 0, lat / 16, lat, 0, stream, nullptr);
        }

        // Single batched down epilogue across the entire chunk!
        fitq2_down_epilogue_wht128_batch_kernel<<<dim3(n_blk_in, chunk_rows, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_exp_out + static_cast<size_t>(row_cur) * lat,
            g_scratch.d_moe_ptrs + 3 * n_act,
            g_scratch.d_moe_ptrs + 4 * n_act,
            d_row_exp + row_cur,
            lat);
        row_cur = row_end;
    }

    fitq2_moe_scatter_reduce_kernel<<<dim3((lat + 31) / 32, n_tok, 1), dim3(32, 1, 1), 0, stream>>>(
        g_scratch.d_moe_exp_out, d_tok_offs, d_tok_src, g_scratch.d_moe_wt, g_scratch.d_moe_lat_out, lat);
    st = hipGetLastError();
    if (st != hipSuccess) {
        std::free(h_ptrs);
        std::free(h_row_exp);
        return fail_sync("moe prefill kernel launch failed", st, -5);
    }
    if (want_events) (void)hipEventRecord(g_scratch.ev_stop, stream);

    st = hipMemcpyAsync(use_pin_in ? g_scratch.h_y : latent_out, g_scratch.d_moe_lat_out,
                        lat_in_n * sizeof(float), hipMemcpyDeviceToHost, stream);
    if (st != hipSuccess) {
        std::free(h_ptrs);
        std::free(h_row_exp);
        return fail_sync("moe prefill D2H failed", st, -6);
    }
    st = hipStreamSynchronize(stream);
    std::free(h_ptrs);
    std::free(h_row_exp);
    if (st != hipSuccess) return fail_sync("moe prefill sync failed", st, -7);
    if (use_pin_in) std::memcpy(latent_out, g_scratch.h_y, lat_in_n * sizeof(float));
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

int misfit_fitq2_hip_moe_layer_a16(
    const float* latent_in,
    int32_t lat,
    int32_t d_ff,
    int32_t n_tok,
    float relu_clamp,
    int32_t n_act,
    int32_t shared_up_suh,
    const MoeExpertRaw* experts,
    int32_t total_rows,
    const int32_t* tok_idx,
    const int32_t* tok_offs,
    const int32_t* tok_src,
    const float* tok_wt,
    float* latent_out,
    uint64_t* out_gpu_ns,
    char* err_buf,
    int err_cap) {
    if (!latent_in || !experts || !latent_out || n_tok <= 0 || n_act <= 0 || lat <= 0 || d_ff <= 0 ||
        (lat % 128) != 0 || (d_ff % 128) != 0) {
        write_err(err_buf, err_cap, "invalid moe_layer_a16 arguments");
        return -1;
    }
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    set_dev_if_needed();
    if (!ensure_stream(err_buf, err_cap)) return -2;
    const bool want_events = (out_gpu_ns != nullptr) && ensure_events(err_buf, err_cap);
    if (out_gpu_ns) *out_gpu_ns = 0;
    hipStream_t stream = g_scratch.stream;
    auto fail_sync = [&](const char* prefix, hipError_t st, int code) -> int {
        (void)hipStreamSynchronize(stream);
        write_hip_err(err_buf, err_cap, prefix, st);
        return code;
    };

    const float inv_clamp = 1.0f / relu_clamp;
    const int n_blk_in = lat / 128;
    const int n_blk_h = d_ff / 128;
    const int x_pitch = choose_x_pitch(lat);
    const int h_pitch = choose_x_pitch(d_ff);

    // Fast batched A16 decode path (`n_tok == 1`, `n_act <= 64`)
    if (n_tok == 1 && n_act <= 64) {
        const size_t lat_n = static_cast<size_t>(lat);
        const size_t xf_in_n = static_cast<size_t>(shared_up_suh ? 1 : n_act) * static_cast<size_t>(x_pitch);
        const size_t h_n = static_cast<size_t>(n_act) * static_cast<size_t>(d_ff);
        const size_t hf_n = static_cast<size_t>(n_act) * static_cast<size_t>(h_pitch);
        const size_t exp_out_n = static_cast<size_t>(n_act) * static_cast<size_t>(lat);

        const bool want_uma = uma_enabled();
        const bool uma_in = want_uma && ensure_mapped(&g_scratch.h_x_f32, &g_scratch.h_x_f32_dev, &g_scratch.h_x_f32_cap, lat_n);
        const bool uma_out = want_uma && ensure_mapped(&g_scratch.h_uma_y, &g_scratch.h_uma_y_dev, &g_scratch.h_uma_y_cap, lat_n);
        constexpr size_t kMetaBytes = 16u * 1024u;
        const bool uma_meta = want_uma && ensure_mapped(&g_scratch.h_moe_meta, &g_scratch.h_moe_meta_dev, &g_scratch.h_moe_meta_cap, kMetaBytes);

        if (!uma_in && !ensure_buf(&g_scratch.d_moe_lat_in, &g_scratch.moe_lat_in_cap, lat_n, err_buf, err_cap)) return -3;
        if (!uma_out && !ensure_buf(&g_scratch.d_moe_lat_out, &g_scratch.moe_lat_out_cap, lat_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_x_f16, &g_scratch.x_f16_cap, xf_in_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_h, &g_scratch.moe_h_cap, h_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_h_f16, &g_scratch.moe_h_f16_cap, hf_n, err_buf, err_cap)) return -3;
        if (!ensure_buf(&g_scratch.d_moe_exp_out, &g_scratch.moe_exp_out_cap, exp_out_n, err_buf, err_cap)) return -3;
        if (!uma_meta) {
            if (!ensure_buf(&g_scratch.d_moe_descs, &g_scratch.moe_descs_cap, static_cast<size_t>(2 * n_act), err_buf, err_cap)) return -3;
            if (!ensure_buf(&g_scratch.d_moe_ptrs, &g_scratch.moe_ptrs_cap, static_cast<size_t>(5 * n_act), err_buf, err_cap)) return -3;
            if (!ensure_buf(&g_scratch.d_moe_i32, &g_scratch.moe_i32_cap, static_cast<size_t>(n_act), err_buf, err_cap)) return -3;
            if (!ensure_buf(&g_scratch.d_moe_wt, &g_scratch.moe_wt_cap, static_cast<size_t>(n_act), err_buf, err_cap)) return -3;
        }

        MoeExpertDesc up_descs[64];
        MoeExpertDesc dn_descs[64];
        int up_off[16], up_cnt[16] = {};
        int dn_off[16], dn_cnt[16] = {};
        const uint32_t* ptrs[64 * 5];
        int32_t row_exp[64];
        float wts[64];
        bool all_up_nano = true;
        bool all_dn_nano = true;
        for (int i = 0; i < n_act; ++i) {
            const int uc = experts[i].up_code_idx;
            const int dc = experts[i].dn_code_idx;
            ++up_cnt[uc];
            ++dn_cnt[dc];
            if (uc < 4 || uc > 7) all_up_nano = false;
            if (dc < 4 || dc > 7) all_dn_nano = false;
            auto* up_s = static_cast<HipSlab*>(experts[i].up_slab);
            auto* dn_s = static_cast<HipSlab*>(experts[i].dn_slab);
            ptrs[i] = up_s->d_svh_bits;
            ptrs[n_act + i] = up_s->d_svh_zero;
            ptrs[2 * n_act + i] = dn_s->d_suh_bits;
            ptrs[3 * n_act + i] = dn_s->d_svh_bits;
            ptrs[4 * n_act + i] = dn_s->d_svh_zero;
            row_exp[i] = i;
            wts[i] = experts[i].m1_wt;
        }
        int cur_u = 0, cur_d = 0;
        for (int c = 0; c < 16; ++c) {
            up_off[c] = cur_u; cur_u += up_cnt[c];
            dn_off[c] = cur_d; cur_d += dn_cnt[c];
        }
        int up_pos[16], dn_pos[16];
        std::memcpy(up_pos, up_off, sizeof(up_off));
        std::memcpy(dn_pos, dn_off, sizeof(dn_off));
        for (int i = 0; i < n_act; ++i) {
            const auto& e = experts[i];
            auto* up_s = static_cast<HipSlab*>(e.up_slab);
            auto* dn_s = static_cast<HipSlab*>(e.dn_slab);
            up_descs[up_pos[e.up_code_idx]++] = MoeExpertDesc{
                up_s->d_tiles, up_s->d_srow, up_s->d_svh_bits, up_s->d_svh_zero, up_s->d_suh_bits,
                e.up_words_per_tile, e.up_centre_x2, e.up_unit, e.m1_wt, i, e.up_code_idx
            };
            dn_descs[dn_pos[e.dn_code_idx]++] = MoeExpertDesc{
                dn_s->d_tiles, dn_s->d_srow, dn_s->d_svh_bits, dn_s->d_svh_zero, dn_s->d_suh_bits,
                e.dn_words_per_tile, e.dn_centre_x2, e.dn_unit, e.m1_wt, i, e.dn_code_idx
            };
        }

        const float* d_lat_in = g_scratch.d_moe_lat_in;
        float* d_lat_out = g_scratch.d_moe_lat_out;
        hipError_t st = hipSuccess;
        if (uma_in) {
            std::memcpy(g_scratch.h_x_f32, latent_in, lat_n * sizeof(float));
            d_lat_in = g_scratch.h_x_f32_dev;
        } else {
            const bool use_pin_in = !want_uma && ensure_pinned(&g_scratch.h_y, &g_scratch.h_y_cap, lat_n);
            if (use_pin_in) std::memcpy(g_scratch.h_y, latent_in, lat_n * sizeof(float));
            st = hipMemcpyAsync(g_scratch.d_moe_lat_in, use_pin_in ? g_scratch.h_y : latent_in,
                                lat_n * sizeof(float), hipMemcpyHostToDevice, stream);
        }
        if (uma_out) d_lat_out = g_scratch.h_uma_y_dev;

        MoeExpertDesc* d_descs = g_scratch.d_moe_descs;
        const uint32_t** d_ptrs = g_scratch.d_moe_ptrs;
        int32_t* d_i32 = g_scratch.d_moe_i32;
        float* d_wt = g_scratch.d_moe_wt;
        if (uma_meta) {
            const size_t descs_b = static_cast<size_t>(n_act) * sizeof(MoeExpertDesc);
            const size_t ptrs_b = static_cast<size_t>(5 * n_act) * sizeof(uint32_t*);
            const size_t i32_b = static_cast<size_t>(n_act) * sizeof(int32_t);
            const size_t wt_b = static_cast<size_t>(n_act) * sizeof(float);
            size_t o_up = 0;
            size_t o_dn = (o_up + descs_b + 15u) & ~size_t(15u);
            size_t o_pt = (o_dn + descs_b + 15u) & ~size_t(15u);
            size_t o_i3 = (o_pt + ptrs_b + 15u) & ~size_t(15u);
            size_t o_wt = (o_i3 + i32_b + 15u) & ~size_t(15u);
            std::memcpy(g_scratch.h_moe_meta + o_up, up_descs, descs_b);
            std::memcpy(g_scratch.h_moe_meta + o_dn, dn_descs, descs_b);
            std::memcpy(g_scratch.h_moe_meta + o_pt, ptrs, ptrs_b);
            std::memcpy(g_scratch.h_moe_meta + o_i3, row_exp, i32_b);
            std::memcpy(g_scratch.h_moe_meta + o_wt, wts, wt_b);
            d_descs = reinterpret_cast<MoeExpertDesc*>(g_scratch.h_moe_meta_dev + o_up);
            MoeExpertDesc* d_descs_dn = reinterpret_cast<MoeExpertDesc*>(g_scratch.h_moe_meta_dev + o_dn);
            d_ptrs = reinterpret_cast<const uint32_t**>(g_scratch.h_moe_meta_dev + o_pt);
            d_i32 = reinterpret_cast<int32_t*>(g_scratch.h_moe_meta_dev + o_i3);
            d_wt = reinterpret_cast<float*>(g_scratch.h_moe_meta_dev + o_wt);
            if (st != hipSuccess) return fail_sync("moe a16 m1 H2D failed", st, -4);
            if (want_events) (void)hipEventRecord(g_scratch.ev_start, stream);
            if (shared_up_suh) {
                auto* up0 = static_cast<HipSlab*>(experts[0].up_slab);
                fitq2_prepare_f16_0213_kernel<<<dim3(n_blk_in, 1, 1), dim3(32, 1, 1), 0, stream>>>(
                    d_lat_in, up0->d_suh_bits, g_scratch.d_x_f16, lat, x_pitch, 128);
            } else {
                for (int i = 0; i < n_act; ++i) {
                    auto* up_s = static_cast<HipSlab*>(experts[i].up_slab);
                    fitq2_prepare_f16_0213_kernel<<<dim3(n_blk_in, 1, 1), dim3(32, 1, 1), 0, stream>>>(
                        d_lat_in, up_s->d_suh_bits,
                        g_scratch.d_x_f16 + static_cast<size_t>(i) * x_pitch, lat, x_pitch, 128);
                }
            }
            if (all_up_nano) {
                fitq2_moe_gemv_a16_m1_mixed_nano_kernel<<<dim3(d_ff / 16, n_act, 1), dim3(32, 1, 1), 0, stream>>>(
                    d_descs, g_scratch.d_x_f16, x_pitch, g_scratch.d_moe_h, d_ff, lat, shared_up_suh ? 0 : 1);
            } else {
                for (int c = 0; c < 16; ++c) {
                    if (up_cnt[c] == 0) continue;
                    DISPATCH_CODE_16(
                        c, launch_moe_gemv_a16_m1_code,
                        d_descs + up_off[c], up_cnt[c],
                        g_scratch.d_x_f16, x_pitch, g_scratch.d_moe_h, d_ff, lat, shared_up_suh ? 0 : 1, stream);
                }
            }
            fitq2_up_epilogue_relu2_f16_0213_kernel<<<dim3(n_blk_h, n_act, 1), dim3(32, 1, 1), 0, stream>>>(
                g_scratch.d_moe_h, d_ptrs, d_ptrs + n_act, d_ptrs + 2 * n_act, d_i32,
                g_scratch.d_moe_h_f16, d_ff, h_pitch, relu_clamp, inv_clamp);
            if (all_dn_nano) {
                fitq2_moe_gemv_a16_m1_mixed_nano_kernel<<<dim3(lat / 16, n_act, 1), dim3(32, 1, 1), 0, stream>>>(
                    d_descs_dn, g_scratch.d_moe_h_f16, h_pitch, g_scratch.d_moe_exp_out, lat, d_ff, 1);
            } else {
                for (int c = 0; c < 16; ++c) {
                    if (dn_cnt[c] == 0) continue;
                    DISPATCH_CODE_16(
                        c, launch_moe_gemv_a16_m1_code,
                        d_descs_dn + dn_off[c], dn_cnt[c],
                        g_scratch.d_moe_h_f16, h_pitch, g_scratch.d_moe_exp_out, lat, d_ff, 1, stream);
                }
            }
            fitq2_moe_down_epilogue_reduce_m1<<<dim3(n_blk_in, 1, 1), dim3(32, 1, 1), 0, stream>>>(
                g_scratch.d_moe_exp_out, d_ptrs + 3 * n_act, d_ptrs + 4 * n_act, d_wt, d_lat_out, n_act, lat);
            st = hipGetLastError();
            if (st != hipSuccess) return fail_sync("moe a16 m1 kernel launch failed", st, -5);
            if (want_events) (void)hipEventRecord(g_scratch.ev_stop, stream);
            if (!uma_out) {
                st = hipMemcpyAsync(latent_out, d_lat_out, lat_n * sizeof(float), hipMemcpyDeviceToHost, stream);
                if (st != hipSuccess) return fail_sync("moe a16 m1 D2H failed", st, -6);
            }
            st = hipStreamSynchronize(stream);
            if (st != hipSuccess) return fail_sync("moe a16 m1 sync failed", st, -7);
            if (uma_out) std::memcpy(latent_out, g_scratch.h_uma_y, lat_n * sizeof(float));
            if (want_events) {
                float ms = 0.0f;
                if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
                    *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
                }
            }
            return 0;
        }

        if (st == hipSuccess) st = hipMemcpyAsync(d_descs, up_descs, static_cast<size_t>(n_act) * sizeof(MoeExpertDesc), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(d_descs + n_act, dn_descs, static_cast<size_t>(n_act) * sizeof(MoeExpertDesc), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(d_ptrs, ptrs, static_cast<size_t>(5 * n_act) * sizeof(uint32_t*), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(d_i32, row_exp, static_cast<size_t>(n_act) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
        if (st == hipSuccess) st = hipMemcpyAsync(d_wt, wts, static_cast<size_t>(n_act) * sizeof(float), hipMemcpyHostToDevice, stream);
        if (st != hipSuccess) return fail_sync("moe a16 m1 H2D failed", st, -4);

        if (want_events) (void)hipEventRecord(g_scratch.ev_start, stream);
        if (shared_up_suh) {
            auto* up0 = static_cast<HipSlab*>(experts[0].up_slab);
            fitq2_prepare_f16_0213_kernel<<<dim3(n_blk_in, 1, 1), dim3(32, 1, 1), 0, stream>>>(
                d_lat_in, up0->d_suh_bits, g_scratch.d_x_f16, lat, x_pitch, 128);
        } else {
            for (int i = 0; i < n_act; ++i) {
                auto* up_s = static_cast<HipSlab*>(experts[i].up_slab);
                fitq2_prepare_f16_0213_kernel<<<dim3(n_blk_in, 1, 1), dim3(32, 1, 1), 0, stream>>>(
                    d_lat_in, up_s->d_suh_bits,
                    g_scratch.d_x_f16 + static_cast<size_t>(i) * x_pitch, lat, x_pitch, 128);
            }
        }
        if (all_up_nano) {
            fitq2_moe_gemv_a16_m1_mixed_nano_kernel<<<dim3(d_ff / 16, n_act, 1), dim3(32, 1, 1), 0, stream>>>(
                d_descs, g_scratch.d_x_f16, x_pitch, g_scratch.d_moe_h, d_ff, lat, shared_up_suh ? 0 : 1);
        } else {
            for (int c = 0; c < 16; ++c) {
                if (up_cnt[c] == 0) continue;
                DISPATCH_CODE_16(
                    c, launch_moe_gemv_a16_m1_code,
                    d_descs + up_off[c], up_cnt[c],
                    g_scratch.d_x_f16, x_pitch, g_scratch.d_moe_h, d_ff, lat, shared_up_suh ? 0 : 1, stream);
            }
        }
        fitq2_up_epilogue_relu2_f16_0213_kernel<<<dim3(n_blk_h, n_act, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_h,
            d_ptrs,
            d_ptrs + n_act,
            d_ptrs + 2 * n_act,
            d_i32,
            g_scratch.d_moe_h_f16,
            d_ff, h_pitch, relu_clamp, inv_clamp);
        if (all_dn_nano) {
            fitq2_moe_gemv_a16_m1_mixed_nano_kernel<<<dim3(lat / 16, n_act, 1), dim3(32, 1, 1), 0, stream>>>(
                d_descs + n_act, g_scratch.d_moe_h_f16, h_pitch, g_scratch.d_moe_exp_out, lat, d_ff, 1);
        } else {
            for (int c = 0; c < 16; ++c) {
                if (dn_cnt[c] == 0) continue;
                DISPATCH_CODE_16(
                    c, launch_moe_gemv_a16_m1_code,
                    d_descs + n_act + dn_off[c], dn_cnt[c],
                    g_scratch.d_moe_h_f16, h_pitch, g_scratch.d_moe_exp_out, lat, d_ff, 1, stream);
            }
        }
        fitq2_moe_down_epilogue_reduce_m1<<<dim3(n_blk_in, 1, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_exp_out,
            d_ptrs + 3 * n_act,
            d_ptrs + 4 * n_act,
            d_wt,
            d_lat_out,
            n_act, lat);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("moe a16 m1 kernel launch failed", st, -5);
        if (want_events) (void)hipEventRecord(g_scratch.ev_stop, stream);

        if (!uma_out) {
            st = hipMemcpyAsync(latent_out, d_lat_out, lat_n * sizeof(float), hipMemcpyDeviceToHost, stream);
            if (st != hipSuccess) return fail_sync("moe a16 m1 D2H failed", st, -6);
        }
        st = hipStreamSynchronize(stream);
        if (st != hipSuccess) return fail_sync("moe a16 m1 sync failed", st, -7);
        if (uma_out) std::memcpy(latent_out, g_scratch.h_uma_y, lat_n * sizeof(float));
        if (want_events) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
                *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
            }
        }
        return 0;
    }

    // Batched A16 prefill path (`n_tok > 1`), MALL-sized chunks (<= 1024 rows)
    if (!tok_idx || !tok_offs || !tok_src || !tok_wt || total_rows <= 0) {
        write_err(err_buf, err_cap, "invalid moe_layer_a16 prefill index arguments");
        return -1;
    }
    constexpr int kChunkRows = 1024;
    const size_t lat_in_n = static_cast<size_t>(n_tok) * static_cast<size_t>(lat);
    const size_t chunk_in_n = static_cast<size_t>(kChunkRows) * static_cast<size_t>(lat);
    const size_t chunk_xf_n = static_cast<size_t>(kChunkRows) * static_cast<size_t>(x_pitch);
    const size_t chunk_h_n = static_cast<size_t>(kChunkRows) * static_cast<size_t>(d_ff);
    const size_t chunk_hf_n = static_cast<size_t>(kChunkRows) * static_cast<size_t>(h_pitch);
    const size_t exp_out_n = static_cast<size_t>(total_rows) * static_cast<size_t>(lat);
    const size_t i32_n = static_cast<size_t>(total_rows) * 3u + static_cast<size_t>(n_tok + 1);

    const bool want_uma_p = uma_enabled();
    const bool uma_in_p = want_uma_p && ensure_mapped(&g_scratch.h_x_f32, &g_scratch.h_x_f32_dev, &g_scratch.h_x_f32_cap, lat_in_n);
    const bool uma_out_p = want_uma_p && ensure_mapped(&g_scratch.h_uma_y, &g_scratch.h_uma_y_dev, &g_scratch.h_uma_y_cap, lat_in_n);

    if (!uma_in_p && !ensure_buf(&g_scratch.d_moe_lat_in, &g_scratch.moe_lat_in_cap, lat_in_n, err_buf, err_cap)) return -3;
    if (!uma_out_p && !ensure_buf(&g_scratch.d_moe_lat_out, &g_scratch.moe_lat_out_cap, lat_in_n, err_buf, err_cap)) return -3;
    if (shared_up_suh) {
        if (!ensure_buf(&g_scratch.d_moe_x_f16_tok, &g_scratch.moe_x_f16_tok_cap, static_cast<size_t>(n_tok) * x_pitch, err_buf, err_cap)) return -3;
    } else {
        if (!ensure_buf(&g_scratch.d_moe_x_exp, &g_scratch.moe_x_exp_cap, chunk_in_n, err_buf, err_cap)) return -3;
    }
    if (!ensure_buf(&g_scratch.d_x_f16, &g_scratch.x_f16_cap, chunk_xf_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_h, &g_scratch.moe_h_cap, chunk_h_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_h_f16, &g_scratch.moe_h_f16_cap, chunk_hf_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_exp_out, &g_scratch.moe_exp_out_cap, exp_out_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_ptrs, &g_scratch.moe_ptrs_cap, static_cast<size_t>(5 * n_act), err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_i32, &g_scratch.moe_i32_cap, i32_n, err_buf, err_cap)) return -3;
    if (!ensure_buf(&g_scratch.d_moe_wt, &g_scratch.moe_wt_cap, static_cast<size_t>(total_rows), err_buf, err_cap)) return -3;

    // Optional single-sync expert-aligned prefill path (`TORC_HIP_MOE_FAST=1`, default `0`):
    // - Zero per-call malloc/free (persistent host vectors in g_scratch)
    // - Zero mid-loop hipStreamSynchronize
    // - Expert-aligned <= 1024-row chunks (never splits an expert unless m_rows > 1024)
    // - 32-row kBlocks=2 grouped WMMA for tiles with 17..32 rows, kBlocks=1 for 1..16 rows
    // - Persistent UMA-mapped metadata buffer covering ALL chunks in one shot
    if (moe_fast_enabled()) {
        const size_t ptr_n = static_cast<size_t>(5 * n_act);
        auto& h_ptrs = g_scratch.h_vec_ptrs;
        auto& h_row_exp = g_scratch.h_vec_row_exp;
        auto& h_up_b1 = g_scratch.h_vec_up_b1;
        auto& h_up_b2 = g_scratch.h_vec_up_b2;
        auto& h_dn_b1 = g_scratch.h_vec_dn_b1;
        auto& h_dn_b2 = g_scratch.h_vec_dn_b2;
        auto& chunks = g_scratch.h_vec_chunks;
        h_ptrs.resize(ptr_n);
        h_row_exp.resize(static_cast<size_t>(total_rows));
        h_up_b1.clear();
        h_up_b2.clear();
        h_dn_b1.clear();
        h_dn_b2.clear();
        chunks.clear();

        for (int i = 0; i < n_act; ++i) {
            auto* up_s = static_cast<HipSlab*>(experts[i].up_slab);
            auto* dn_s = static_cast<HipSlab*>(experts[i].dn_slab);
            h_ptrs[i] = up_s->d_svh_bits;
            h_ptrs[n_act + i] = up_s->d_svh_zero;
            h_ptrs[2 * n_act + i] = dn_s->d_suh_bits;
            h_ptrs[3 * n_act + i] = dn_s->d_svh_bits;
            h_ptrs[4 * n_act + i] = dn_s->d_svh_zero;
            for (int r = 0; r < experts[i].m_rows; ++r) {
                h_row_exp[experts[i].row_off + r] = i;
            }
        }

        // Partition experts into expert-aligned <= kChunkRows ranges (splitting only experts > kChunkRows at multiples of 32).
        int cur_s = 0;
        int cur_e = 0;
        auto push_chunk = [&](int cs, int ce) {
            if (cs >= ce) return;
            Scratch::MoeChunkPlan cp{};
            cp.row_start = cs;
            cp.row_end = ce;
            // Count per code for b1 (1..16) and b2 (17..32)
            for (int i = 0; i < n_act; ++i) {
                const auto& e = experts[i];
                const int s0 = (e.row_off > cs) ? e.row_off : cs;
                const int s1 = (e.row_off + e.m_rows < ce) ? (e.row_off + e.m_rows) : ce;
                if (s0 >= s1) continue;
                for (int r = s0; r < s1; r += 32) {
                    const int cnt = (s1 - r > 32) ? 32 : (s1 - r);
                    if (cnt <= 16) {
                        ++cp.up_b1_cnt[e.up_code_idx];
                        ++cp.dn_b1_cnt[e.dn_code_idx];
                    } else {
                        ++cp.up_b2_cnt[e.up_code_idx];
                        ++cp.dn_b2_cnt[e.dn_code_idx];
                    }
                }
            }
            int up1_base = static_cast<int>(h_up_b1.size());
            int up2_base = static_cast<int>(h_up_b2.size());
            int dn1_base = static_cast<int>(h_dn_b1.size());
            int dn2_base = static_cast<int>(h_dn_b2.size());
            int u1p[16], u2p[16], d1p[16], d2p[16];
            int u1t = 0, u2t = 0, d1t = 0, d2t = 0;
            for (int c = 0; c < 16; ++c) {
                cp.up_b1_off[c] = up1_base + u1t; u1p[c] = u1t; u1t += cp.up_b1_cnt[c];
                cp.up_b2_off[c] = up2_base + u2t; u2p[c] = u2t; u2t += cp.up_b2_cnt[c];
                cp.dn_b1_off[c] = dn1_base + d1t; d1p[c] = d1t; d1t += cp.dn_b1_cnt[c];
                cp.dn_b2_off[c] = dn2_base + d2t; d2p[c] = d2t; d2t += cp.dn_b2_cnt[c];
            }
            h_up_b1.resize(static_cast<size_t>(up1_base + u1t));
            h_up_b2.resize(static_cast<size_t>(up2_base + u2t));
            h_dn_b1.resize(static_cast<size_t>(dn1_base + d1t));
            h_dn_b2.resize(static_cast<size_t>(dn2_base + d2t));
            for (int i = 0; i < n_act; ++i) {
                const auto& e = experts[i];
                const int s0 = (e.row_off > cs) ? e.row_off : cs;
                const int s1 = (e.row_off + e.m_rows < ce) ? (e.row_off + e.m_rows) : ce;
                if (s0 >= s1) continue;
                auto* up_s = static_cast<HipSlab*>(e.up_slab);
                auto* dn_s = static_cast<HipSlab*>(e.dn_slab);
                for (int r = s0; r < s1; r += 32) {
                    const int cnt = (s1 - r > 32) ? 32 : (s1 - r);
                    const int local_off = r - cs;
                    if (cnt <= 16) {
                        h_up_b1[static_cast<size_t>(up1_base + u1p[e.up_code_idx]++)] = MoePrefillTile{up_s->d_tiles, up_s->d_srow, local_off, local_off, cnt};
                        h_dn_b1[static_cast<size_t>(dn1_base + d1p[e.dn_code_idx]++)] = MoePrefillTile{dn_s->d_tiles, dn_s->d_srow, local_off, r, cnt};
                    } else {
                        h_up_b2[static_cast<size_t>(up2_base + u2p[e.up_code_idx]++)] = MoePrefillTile{up_s->d_tiles, up_s->d_srow, local_off, local_off, cnt};
                        h_dn_b2[static_cast<size_t>(dn2_base + d2p[e.dn_code_idx]++)] = MoePrefillTile{dn_s->d_tiles, dn_s->d_srow, local_off, r, cnt};
                    }
                }
            }
            chunks.push_back(cp);
        };
        for (int i = 0; i < n_act; ++i) {
            const auto& e = experts[i];
            if (e.m_rows <= 0) continue;
            if (e.m_rows > kChunkRows) {
                if (cur_e > cur_s) push_chunk(cur_s, cur_e);
                for (int r = e.row_off; r < e.row_off + e.m_rows; r += kChunkRows) {
                    const int end = (e.row_off + e.m_rows - r > kChunkRows) ? (r + kChunkRows) : (e.row_off + e.m_rows);
                    push_chunk(r, end);
                }
                cur_s = cur_e = e.row_off + e.m_rows;
            } else {
                if (cur_e == cur_s) cur_s = e.row_off;
                if (e.row_off + e.m_rows - cur_s > kChunkRows) {
                    push_chunk(cur_s, cur_e);
                    cur_s = e.row_off;
                }
                cur_e = e.row_off + e.m_rows;
            }
        }
        if (cur_e > cur_s) push_chunk(cur_s, cur_e);

        auto align16 = [](size_t v) { return (v + 15u) & ~size_t(15u); };
        const size_t ptrs_b = ptr_n * sizeof(uint32_t*);
        const size_t idx_b = static_cast<size_t>(total_rows) * sizeof(int32_t);
        const size_t offs_b = static_cast<size_t>(n_tok + 1) * sizeof(int32_t);
        const size_t wt_b = static_cast<size_t>(total_rows) * sizeof(float);
        const size_t up1_b = h_up_b1.size() * sizeof(MoePrefillTile);
        const size_t up2_b = h_up_b2.size() * sizeof(MoePrefillTile);
        const size_t dn1_b = h_dn_b1.size() * sizeof(MoePrefillTile);
        const size_t dn2_b = h_dn_b2.size() * sizeof(MoePrefillTile);
        const size_t o_ptrs = 0;
        const size_t o_tidx = align16(o_ptrs + ptrs_b);
        const size_t o_rexp = align16(o_tidx + idx_b);
        const size_t o_tsrc = align16(o_rexp + idx_b);
        const size_t o_toff = align16(o_tsrc + idx_b);
        const size_t o_wt = align16(o_toff + offs_b);
        const size_t o_up1 = align16(o_wt + wt_b);
        const size_t o_up2 = align16(o_up1 + up1_b);
        const size_t o_dn1 = align16(o_up2 + up2_b);
        const size_t o_dn2 = align16(o_dn1 + dn1_b);
        const size_t meta_bytes = align16(o_dn2 + dn2_b);

        const float* d_lat_in_p = g_scratch.d_moe_lat_in;
        float* d_lat_out_p = g_scratch.d_moe_lat_out;
        hipError_t st = hipSuccess;
        bool use_pin_in = false;
        if (uma_in_p) {
            std::memcpy(g_scratch.h_x_f32, latent_in, lat_in_n * sizeof(float));
            d_lat_in_p = g_scratch.h_x_f32_dev;
        } else {
            use_pin_in = !want_uma_p && ensure_pinned(&g_scratch.h_y, &g_scratch.h_y_cap, lat_in_n);
            if (use_pin_in) std::memcpy(g_scratch.h_y, latent_in, lat_in_n * sizeof(float));
            st = hipMemcpyAsync(g_scratch.d_moe_lat_in, use_pin_in ? g_scratch.h_y : latent_in,
                                lat_in_n * sizeof(float), hipMemcpyHostToDevice, stream);
        }
        if (uma_out_p) d_lat_out_p = g_scratch.h_uma_y_dev;

        const bool uma_meta = want_uma_p && ensure_mapped(&g_scratch.h_moe_meta, &g_scratch.h_moe_meta_dev, &g_scratch.h_moe_meta_cap, meta_bytes);
        const uint32_t** d_ptrs = nullptr;
        int32_t* d_tok_idx = nullptr;
        int32_t* d_row_exp = nullptr;
        int32_t* d_tok_src = nullptr;
        int32_t* d_tok_offs = nullptr;
        float* d_wt = nullptr;
        MoePrefillTile* d_up1 = nullptr;
        MoePrefillTile* d_up2 = nullptr;
        MoePrefillTile* d_dn1 = nullptr;
        MoePrefillTile* d_dn2 = nullptr;

        if (uma_meta) {
            uint8_t* hm = g_scratch.h_moe_meta;
            uint8_t* dm = g_scratch.h_moe_meta_dev;
            if (ptrs_b) std::memcpy(hm + o_ptrs, h_ptrs.data(), ptrs_b);
            if (idx_b) std::memcpy(hm + o_tidx, tok_idx, idx_b);
            if (idx_b) std::memcpy(hm + o_rexp, h_row_exp.data(), idx_b);
            if (idx_b) std::memcpy(hm + o_tsrc, tok_src, idx_b);
            if (offs_b) std::memcpy(hm + o_toff, tok_offs, offs_b);
            if (wt_b) std::memcpy(hm + o_wt, tok_wt, wt_b);
            if (up1_b) std::memcpy(hm + o_up1, h_up_b1.data(), up1_b);
            if (up2_b) std::memcpy(hm + o_up2, h_up_b2.data(), up2_b);
            if (dn1_b) std::memcpy(hm + o_dn1, h_dn_b1.data(), dn1_b);
            if (dn2_b) std::memcpy(hm + o_dn2, h_dn_b2.data(), dn2_b);
            d_ptrs = reinterpret_cast<const uint32_t**>(dm + o_ptrs);
            d_tok_idx = reinterpret_cast<int32_t*>(dm + o_tidx);
            d_row_exp = reinterpret_cast<int32_t*>(dm + o_rexp);
            d_tok_src = reinterpret_cast<int32_t*>(dm + o_tsrc);
            d_tok_offs = reinterpret_cast<int32_t*>(dm + o_toff);
            d_wt = reinterpret_cast<float*>(dm + o_wt);
            d_up1 = reinterpret_cast<MoePrefillTile*>(dm + o_up1);
            d_up2 = reinterpret_cast<MoePrefillTile*>(dm + o_up2);
            d_dn1 = reinterpret_cast<MoePrefillTile*>(dm + o_dn1);
            d_dn2 = reinterpret_cast<MoePrefillTile*>(dm + o_dn2);
        } else {
            const size_t total_tiles = h_up_b1.size() + h_up_b2.size() + h_dn_b1.size() + h_dn_b2.size();
            if (!ensure_buf(&g_scratch.d_moe_prefill_tiles, &g_scratch.moe_prefill_tiles_cap, total_tiles > 0 ? total_tiles : 1, err_buf, err_cap)) {
                return -3;
            }
            d_ptrs = g_scratch.d_moe_ptrs;
            d_tok_idx = g_scratch.d_moe_i32;
            d_row_exp = d_tok_idx + total_rows;
            d_tok_src = d_row_exp + total_rows;
            d_tok_offs = d_tok_src + total_rows;
            d_wt = g_scratch.d_moe_wt;
            d_up1 = g_scratch.d_moe_prefill_tiles;
            d_up2 = d_up1 + h_up_b1.size();
            d_dn1 = d_up2 + h_up_b2.size();
            d_dn2 = d_dn1 + h_dn_b1.size();
            if (st == hipSuccess && ptrs_b) st = hipMemcpyAsync(d_ptrs, h_ptrs.data(), ptrs_b, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && idx_b) st = hipMemcpyAsync(d_tok_idx, tok_idx, idx_b, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && idx_b) st = hipMemcpyAsync(d_row_exp, h_row_exp.data(), idx_b, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && idx_b) st = hipMemcpyAsync(d_tok_src, tok_src, idx_b, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && offs_b) st = hipMemcpyAsync(d_tok_offs, tok_offs, offs_b, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && wt_b) st = hipMemcpyAsync(d_wt, tok_wt, wt_b, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && up1_b) st = hipMemcpyAsync(d_up1, h_up_b1.data(), up1_b, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && up2_b) st = hipMemcpyAsync(d_up2, h_up_b2.data(), up2_b, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && dn1_b) st = hipMemcpyAsync(d_dn1, h_dn_b1.data(), dn1_b, hipMemcpyHostToDevice, stream);
            if (st == hipSuccess && dn2_b) st = hipMemcpyAsync(d_dn2, h_dn_b2.data(), dn2_b, hipMemcpyHostToDevice, stream);
        }
        if (st != hipSuccess) return fail_sync("moe a16 fast prefill H2D failed", st, -4);

        if (want_events) (void)hipEventRecord(g_scratch.ev_start, stream);
        if (shared_up_suh) {
            auto* up0 = static_cast<HipSlab*>(experts[0].up_slab);
            fitq2_prepare_f16_0213_kernel<<<dim3(n_blk_in, n_tok, 1), dim3(32, 1, 1), 0, stream>>>(
                d_lat_in_p, up0->d_suh_bits, g_scratch.d_moe_x_f16_tok, lat, x_pitch, 128);
        }
        for (const auto& cp : chunks) {
            const int chunk_rows = cp.row_end - cp.row_start;
            if (shared_up_suh) {
                fitq2_gather_f16_kernel<<<dim3(chunk_rows, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                    g_scratch.d_moe_x_f16_tok, d_tok_idx + cp.row_start, g_scratch.d_x_f16, chunk_rows, x_pitch);
            } else {
                fitq2_gather_f32_kernel<<<dim3(chunk_rows, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                    d_lat_in_p, d_tok_idx + cp.row_start, g_scratch.d_moe_x_exp, chunk_rows, lat);
                for (int i = 0; i < n_act; ++i) {
                    const auto& e = experts[i];
                    const int s0 = (e.row_off > cp.row_start) ? e.row_off : cp.row_start;
                    const int s1 = (e.row_off + e.m_rows < cp.row_end) ? (e.row_off + e.m_rows) : cp.row_end;
                    if (s0 >= s1) continue;
                    const int local_off = s0 - cp.row_start;
                    auto* up_s = static_cast<HipSlab*>(e.up_slab);
                    fitq2_prepare_f16_0213_kernel<<<dim3(n_blk_in, s1 - s0, 1), dim3(32, 1, 1), 0, stream>>>(
                        g_scratch.d_moe_x_exp + static_cast<size_t>(local_off) * lat,
                        up_s->d_suh_bits,
                        g_scratch.d_x_f16 + static_cast<size_t>(local_off) * x_pitch, lat, x_pitch, 128);
                }
            }
            for (int c = 0; c < 16; ++c) {
                if (cp.up_b1_cnt[c] > 0) {
                    DISPATCH_CODE_16(c, launch_moe_prefill_a16_grouped_code,
                        d_up1 + cp.up_b1_off[c], cp.up_b1_cnt[c], g_scratch.d_x_f16, x_pitch, g_scratch.d_moe_h, d_ff, lat, stream);
                }
                if (cp.up_b2_cnt[c] > 0) {
                    DISPATCH_CODE_16(c, launch_moe_prefill_a16_grouped_b2_code,
                        d_up2 + cp.up_b2_off[c], cp.up_b2_cnt[c], g_scratch.d_x_f16, x_pitch, g_scratch.d_moe_h, d_ff, lat, stream);
                }
            }
            fitq2_up_epilogue_relu2_f16_0213_kernel<<<dim3(n_blk_h, chunk_rows, 1), dim3(32, 1, 1), 0, stream>>>(
                g_scratch.d_moe_h, d_ptrs, d_ptrs + n_act, d_ptrs + 2 * n_act, d_row_exp + cp.row_start,
                g_scratch.d_moe_h_f16, d_ff, h_pitch, relu_clamp, inv_clamp);
            for (int c = 0; c < 16; ++c) {
                if (cp.dn_b1_cnt[c] > 0) {
                    DISPATCH_CODE_16(c, launch_moe_prefill_a16_grouped_code,
                        d_dn1 + cp.dn_b1_off[c], cp.dn_b1_cnt[c], g_scratch.d_moe_h_f16, h_pitch, g_scratch.d_moe_exp_out, lat, d_ff, stream);
                }
                if (cp.dn_b2_cnt[c] > 0) {
                    DISPATCH_CODE_16(c, launch_moe_prefill_a16_grouped_b2_code,
                        d_dn2 + cp.dn_b2_off[c], cp.dn_b2_cnt[c], g_scratch.d_moe_h_f16, h_pitch, g_scratch.d_moe_exp_out, lat, d_ff, stream);
                }
            }
            fitq2_down_epilogue_wht128_batch_kernel<<<dim3(n_blk_in, chunk_rows, 1), dim3(32, 1, 1), 0, stream>>>(
                g_scratch.d_moe_exp_out + static_cast<size_t>(cp.row_start) * lat,
                d_ptrs + 3 * n_act, d_ptrs + 4 * n_act, d_row_exp + cp.row_start, lat);
        }
        fitq2_moe_scatter_reduce_kernel<<<dim3((lat + 31) / 32, n_tok, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_exp_out, d_tok_offs, d_tok_src, d_wt, d_lat_out_p, lat);
        st = hipGetLastError();
        if (st != hipSuccess) return fail_sync("moe a16 fast prefill launch failed", st, -5);
        if (want_events) (void)hipEventRecord(g_scratch.ev_stop, stream);
        if (!uma_out_p) {
            st = hipMemcpyAsync(use_pin_in ? g_scratch.h_y : latent_out, g_scratch.d_moe_lat_out,
                                lat_in_n * sizeof(float), hipMemcpyDeviceToHost, stream);
            if (st != hipSuccess) return fail_sync("moe a16 fast prefill D2H failed", st, -6);
        }
        st = hipStreamSynchronize(stream);
        if (st != hipSuccess) return fail_sync("moe a16 fast prefill sync failed", st, -7);
        if (uma_out_p || use_pin_in) std::memcpy(latent_out, uma_out_p ? g_scratch.h_uma_y : g_scratch.h_y, lat_in_n * sizeof(float));
        if (want_events) {
            float ms = 0.0f;
            if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
                *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
            }
        }
        return 0;
    }

    const size_t ptr_n = static_cast<size_t>(5 * n_act);
    const uint32_t** h_ptrs = static_cast<const uint32_t**>(std::malloc(ptr_n * sizeof(uint32_t*)));
    int32_t* h_row_exp = static_cast<int32_t*>(std::malloc(static_cast<size_t>(total_rows) * sizeof(int32_t)));
    if (!h_ptrs || !h_row_exp) {
        std::free(h_ptrs); std::free(h_row_exp);
        write_err(err_buf, err_cap, "host malloc failed in moe_layer_a16");
        return -3;
    }
    for (int i = 0; i < n_act; ++i) {
        auto* up_s = static_cast<HipSlab*>(experts[i].up_slab);
        auto* dn_s = static_cast<HipSlab*>(experts[i].dn_slab);
        h_ptrs[i] = up_s->d_svh_bits;
        h_ptrs[n_act + i] = up_s->d_svh_zero;
        h_ptrs[2 * n_act + i] = dn_s->d_suh_bits;
        h_ptrs[3 * n_act + i] = dn_s->d_svh_bits;
        h_ptrs[4 * n_act + i] = dn_s->d_svh_zero;
        for (int r = 0; r < experts[i].m_rows; ++r) h_row_exp[experts[i].row_off + r] = i;
    }

    int32_t* d_tok_idx = g_scratch.d_moe_i32;
    int32_t* d_row_exp = d_tok_idx + total_rows;
    int32_t* d_tok_src = d_row_exp + total_rows;
    int32_t* d_tok_offs = d_tok_src + total_rows;

    const float* d_lat_in_p = g_scratch.d_moe_lat_in;
    float* d_lat_out_p = g_scratch.d_moe_lat_out;
    hipError_t st = hipSuccess;
    bool use_pin_in = false;
    if (uma_in_p) {
        std::memcpy(g_scratch.h_x_f32, latent_in, lat_in_n * sizeof(float));
        d_lat_in_p = g_scratch.h_x_f32_dev;
    } else {
        use_pin_in = !want_uma_p && ensure_pinned(&g_scratch.h_y, &g_scratch.h_y_cap, lat_in_n);
        if (use_pin_in) std::memcpy(g_scratch.h_y, latent_in, lat_in_n * sizeof(float));
        st = hipMemcpyAsync(g_scratch.d_moe_lat_in, use_pin_in ? g_scratch.h_y : latent_in,
                            lat_in_n * sizeof(float), hipMemcpyHostToDevice, stream);
    }
    if (uma_out_p) d_lat_out_p = g_scratch.h_uma_y_dev;
    if (st == hipSuccess) st = hipMemcpyAsync(g_scratch.d_moe_ptrs, h_ptrs, ptr_n * sizeof(uint32_t*), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(d_tok_idx, tok_idx, static_cast<size_t>(total_rows) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(d_row_exp, h_row_exp, static_cast<size_t>(total_rows) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(d_tok_src, tok_src, static_cast<size_t>(total_rows) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(d_tok_offs, tok_offs, static_cast<size_t>(n_tok + 1) * sizeof(int32_t), hipMemcpyHostToDevice, stream);
    if (st == hipSuccess) st = hipMemcpyAsync(g_scratch.d_moe_wt, tok_wt, static_cast<size_t>(total_rows) * sizeof(float), hipMemcpyHostToDevice, stream);
    if (st != hipSuccess) {
        std::free(h_ptrs); std::free(h_row_exp);
        return fail_sync("moe a16 prefill H2D failed", st, -4);
    }

    if (want_events) (void)hipEventRecord(g_scratch.ev_start, stream);
    if (shared_up_suh) {
        auto* up0 = static_cast<HipSlab*>(experts[0].up_slab);
        fitq2_prepare_f16_0213_kernel<<<dim3(n_blk_in, n_tok, 1), dim3(32, 1, 1), 0, stream>>>(
            d_lat_in_p, up0->d_suh_bits, g_scratch.d_moe_x_f16_tok, lat, x_pitch, 128);
    }

    int row_cur = 0;
    const size_t max_tiles = static_cast<size_t>(kChunkRows) + static_cast<size_t>(n_act);
    if (!ensure_buf(&g_scratch.d_moe_prefill_tiles, &g_scratch.moe_prefill_tiles_cap, max_tiles * 2u, err_buf, err_cap)) {
        std::free(h_ptrs); std::free(h_row_exp);
        return -3;
    }
    MoePrefillTile* h_up_tiles = static_cast<MoePrefillTile*>(std::malloc(max_tiles * sizeof(MoePrefillTile)));
    MoePrefillTile* h_dn_tiles = static_cast<MoePrefillTile*>(std::malloc(max_tiles * sizeof(MoePrefillTile)));
    if (!h_up_tiles || !h_dn_tiles) {
        std::free(h_ptrs); std::free(h_row_exp); std::free(h_up_tiles); std::free(h_dn_tiles);
        write_err(err_buf, err_cap, "host malloc failed for MoePrefillTile");
        return -3;
    }
    while (row_cur < total_rows) {
        const int chunk_rows = (total_rows - row_cur > kChunkRows) ? kChunkRows : (total_rows - row_cur);
        const int row_end = row_cur + chunk_rows;
        if (shared_up_suh) {
            fitq2_gather_f16_kernel<<<dim3(chunk_rows, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                g_scratch.d_moe_x_f16_tok, d_tok_idx + row_cur, g_scratch.d_x_f16, chunk_rows, x_pitch);
        } else {
            fitq2_gather_f32_kernel<<<dim3(chunk_rows, 1, 1), dim3(128, 1, 1), 0, stream>>>(
                d_lat_in_p, d_tok_idx + row_cur, g_scratch.d_moe_x_exp, chunk_rows, lat);
        }

        // Group <= 16-row slices by code_idx: at most 1 launch per active code for up and 1 for down!
        int up_cnt[16] = {}, dn_cnt[16] = {};
        for (int i = 0; i < n_act; ++i) {
            const auto& e = experts[i];
            const int s0 = (e.row_off > row_cur) ? e.row_off : row_cur;
            const int s1 = (e.row_off + e.m_rows < row_end) ? (e.row_off + e.m_rows) : row_end;
            if (s0 >= s1) continue;
            const int take = s1 - s0;
            if (!shared_up_suh) {
                const int local_off = s0 - row_cur;
                auto* up_s = static_cast<HipSlab*>(e.up_slab);
                fitq2_prepare_f16_0213_kernel<<<dim3(n_blk_in, take, 1), dim3(32, 1, 1), 0, stream>>>(
                    g_scratch.d_moe_x_exp + static_cast<size_t>(local_off) * lat,
                    up_s->d_suh_bits,
                    g_scratch.d_x_f16 + static_cast<size_t>(local_off) * x_pitch, lat, x_pitch, 128);
            }
            const int n_t = (take + 15) / 16;
            up_cnt[e.up_code_idx] += n_t;
            dn_cnt[e.dn_code_idx] += n_t;
        }
        int up_off[16], dn_off[16], up_pos[16], dn_pos[16];
        int up_tot = 0, dn_tot = 0;
        for (int c = 0; c < 16; ++c) {
            up_off[c] = up_pos[c] = up_tot; up_tot += up_cnt[c];
            dn_off[c] = dn_pos[c] = dn_tot; dn_tot += dn_cnt[c];
        }
        for (int i = 0; i < n_act; ++i) {
            const auto& e = experts[i];
            const int s0 = (e.row_off > row_cur) ? e.row_off : row_cur;
            const int s1 = (e.row_off + e.m_rows < row_end) ? (e.row_off + e.m_rows) : row_end;
            if (s0 >= s1) continue;
            auto* up_s = static_cast<HipSlab*>(e.up_slab);
            auto* dn_s = static_cast<HipSlab*>(e.dn_slab);
            for (int r = s0; r < s1; r += 16) {
                const int cnt = (s1 - r > 16) ? 16 : (s1 - r);
                const int local_off = r - row_cur;
                h_up_tiles[up_pos[e.up_code_idx]++] = MoePrefillTile{up_s->d_tiles, up_s->d_srow, local_off, local_off, cnt};
                h_dn_tiles[dn_pos[e.dn_code_idx]++] = MoePrefillTile{dn_s->d_tiles, dn_s->d_srow, local_off, r, cnt};
            }
        }
        // Wait before overwriting host tile staging across multiple chunks
        if (row_cur > 0) {
            st = hipStreamSynchronize(stream);
            if (st != hipSuccess) {
                std::free(h_ptrs); std::free(h_row_exp); std::free(h_up_tiles); std::free(h_dn_tiles);
                return fail_sync("moe a16 chunk sync failed", st, -7);
            }
        }
        if (up_tot > 0) {
            st = hipMemcpyAsync(g_scratch.d_moe_prefill_tiles, h_up_tiles, static_cast<size_t>(up_tot) * sizeof(MoePrefillTile), hipMemcpyHostToDevice, stream);
            if (st == hipSuccess) st = hipMemcpyAsync(g_scratch.d_moe_prefill_tiles + max_tiles, h_dn_tiles, static_cast<size_t>(dn_tot) * sizeof(MoePrefillTile), hipMemcpyHostToDevice, stream);
            if (st != hipSuccess) {
                std::free(h_ptrs); std::free(h_row_exp); std::free(h_up_tiles); std::free(h_dn_tiles);
                return fail_sync("moe a16 tile desc H2D failed", st, -4);
            }
        }
        for (int c = 0; c < 16; ++c) {
            if (up_cnt[c] == 0) continue;
            DISPATCH_CODE_16(
                c, launch_moe_prefill_a16_grouped_code,
                g_scratch.d_moe_prefill_tiles + up_off[c], up_cnt[c],
                g_scratch.d_x_f16, x_pitch, g_scratch.d_moe_h, d_ff, lat, stream);
        }

        fitq2_up_epilogue_relu2_f16_0213_kernel<<<dim3(n_blk_h, chunk_rows, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_h,
            g_scratch.d_moe_ptrs,
            g_scratch.d_moe_ptrs + n_act,
            g_scratch.d_moe_ptrs + 2 * n_act,
            d_row_exp + row_cur,
            g_scratch.d_moe_h_f16,
            d_ff, h_pitch, relu_clamp, inv_clamp);

        for (int c = 0; c < 16; ++c) {
            if (dn_cnt[c] == 0) continue;
            DISPATCH_CODE_16(
                c, launch_moe_prefill_a16_grouped_code,
                g_scratch.d_moe_prefill_tiles + max_tiles + dn_off[c], dn_cnt[c],
                g_scratch.d_moe_h_f16, h_pitch, g_scratch.d_moe_exp_out, lat, d_ff, stream);
        }

        fitq2_down_epilogue_wht128_batch_kernel<<<dim3(n_blk_in, chunk_rows, 1), dim3(32, 1, 1), 0, stream>>>(
            g_scratch.d_moe_exp_out + static_cast<size_t>(row_cur) * lat,
            g_scratch.d_moe_ptrs + 3 * n_act,
            g_scratch.d_moe_ptrs + 4 * n_act,
            d_row_exp + row_cur,
            lat);
        row_cur = row_end;
    }

    fitq2_moe_scatter_reduce_kernel<<<dim3((lat + 31) / 32, n_tok, 1), dim3(32, 1, 1), 0, stream>>>(
        g_scratch.d_moe_exp_out, d_tok_offs, d_tok_src, g_scratch.d_moe_wt, d_lat_out_p, lat);
    st = hipGetLastError();
    if (st != hipSuccess) {
        std::free(h_ptrs); std::free(h_row_exp); std::free(h_up_tiles); std::free(h_dn_tiles);
        return fail_sync("moe a16 prefill kernel launch failed", st, -5);
    }
    if (want_events) (void)hipEventRecord(g_scratch.ev_stop, stream);

    if (!uma_out_p) {
        st = hipMemcpyAsync(use_pin_in ? g_scratch.h_y : latent_out, g_scratch.d_moe_lat_out,
                            lat_in_n * sizeof(float), hipMemcpyDeviceToHost, stream);
        if (st != hipSuccess) {
            std::free(h_ptrs); std::free(h_row_exp); std::free(h_up_tiles); std::free(h_dn_tiles);
            return fail_sync("moe a16 prefill D2H failed", st, -6);
        }
    }
    st = hipStreamSynchronize(stream);
    std::free(h_ptrs);
    std::free(h_row_exp);
    std::free(h_up_tiles);
    std::free(h_dn_tiles);
    if (st != hipSuccess) return fail_sync("moe a16 prefill sync failed", st, -7);
    if (uma_out_p || use_pin_in) std::memcpy(latent_out, uma_out_p ? g_scratch.h_uma_y : g_scratch.h_y, lat_in_n * sizeof(float));
    if (want_events) {
        float ms = 0.0f;
        if (hipEventElapsedTime(&ms, g_scratch.ev_start, g_scratch.ev_stop) == hipSuccess && ms >= 0.0f) {
            *out_gpu_ns = static_cast<uint64_t>(ms * 1e6f);
        }
    }
    return 0;
}

int misfit_fitq2_hip_get_dev_id() {
    return g_dev_id.load(std::memory_order_acquire);
}

void misfit_fitq2_hip_reset_scratch() {
    std::lock_guard<std::mutex> lk(g_scratch.mu);
    set_dev_if_needed();
    if (g_scratch.stream) {
        (void)hipStreamSynchronize(g_scratch.stream);
    }
    if (g_scratch.d_a8) { (void)hipFree(g_scratch.d_a8); g_scratch.d_a8 = nullptr; g_scratch.a8_cap = 0; }
    if (g_scratch.d_sx) { (void)hipFree(g_scratch.d_sx); g_scratch.d_sx = nullptr; g_scratch.sx_cap = 0; }
    if (g_scratch.d_sum_a) { (void)hipFree(g_scratch.d_sum_a); g_scratch.d_sum_a = nullptr; g_scratch.sum_a_cap = 0; }
    if (g_scratch.d_y) { (void)hipFree(g_scratch.d_y); g_scratch.d_y = nullptr; g_scratch.y_cap = 0; }
    if (g_scratch.d_out_s32) { (void)hipFree(g_scratch.d_out_s32); g_scratch.d_out_s32 = nullptr; g_scratch.out_s32_cap = 0; }
    if (g_scratch.d_x_in) { (void)hipFree(g_scratch.d_x_in); g_scratch.d_x_in = nullptr; g_scratch.x_in_cap = 0; }
    if (g_scratch.d_x_f16) { (void)hipFree(g_scratch.d_x_f16); g_scratch.d_x_f16 = nullptr; g_scratch.x_f16_cap = 0; }
    if (g_scratch.d_moe_x_f16_tok) { (void)hipFree(g_scratch.d_moe_x_f16_tok); g_scratch.d_moe_x_f16_tok = nullptr; g_scratch.moe_x_f16_tok_cap = 0; }
    if (g_scratch.d_moe_h_f16) { (void)hipFree(g_scratch.d_moe_h_f16); g_scratch.d_moe_h_f16 = nullptr; g_scratch.moe_h_f16_cap = 0; }
    if (g_scratch.d_moe_lat_in) { (void)hipFree(g_scratch.d_moe_lat_in); g_scratch.d_moe_lat_in = nullptr; g_scratch.moe_lat_in_cap = 0; }
    if (g_scratch.d_moe_lat_out) { (void)hipFree(g_scratch.d_moe_lat_out); g_scratch.d_moe_lat_out = nullptr; g_scratch.moe_lat_out_cap = 0; }
    if (g_scratch.d_moe_x_exp) { (void)hipFree(g_scratch.d_moe_x_exp); g_scratch.d_moe_x_exp = nullptr; g_scratch.moe_x_exp_cap = 0; }
    if (g_scratch.d_moe_a8_tok) { (void)hipFree(g_scratch.d_moe_a8_tok); g_scratch.d_moe_a8_tok = nullptr; g_scratch.moe_a8_tok_cap = 0; }
    if (g_scratch.d_moe_sx_tok) { (void)hipFree(g_scratch.d_moe_sx_tok); g_scratch.d_moe_sx_tok = nullptr; g_scratch.moe_sx_tok_cap = 0; }
    if (g_scratch.d_moe_sa_tok) { (void)hipFree(g_scratch.d_moe_sa_tok); g_scratch.d_moe_sa_tok = nullptr; g_scratch.moe_sa_tok_cap = 0; }
    if (g_scratch.d_moe_h) { (void)hipFree(g_scratch.d_moe_h); g_scratch.d_moe_h = nullptr; g_scratch.moe_h_cap = 0; }
    if (g_scratch.d_moe_h_q8) { (void)hipFree(g_scratch.d_moe_h_q8); g_scratch.d_moe_h_q8 = nullptr; g_scratch.moe_h_q8_cap = 0; }
    if (g_scratch.d_moe_h_sx) { (void)hipFree(g_scratch.d_moe_h_sx); g_scratch.d_moe_h_sx = nullptr; g_scratch.moe_h_sx_cap = 0; }
    if (g_scratch.d_moe_h_sa) { (void)hipFree(g_scratch.d_moe_h_sa); g_scratch.d_moe_h_sa = nullptr; g_scratch.moe_h_sa_cap = 0; }
    if (g_scratch.d_moe_exp_out) { (void)hipFree(g_scratch.d_moe_exp_out); g_scratch.d_moe_exp_out = nullptr; g_scratch.moe_exp_out_cap = 0; }
    if (g_scratch.d_moe_descs) { (void)hipFree(g_scratch.d_moe_descs); g_scratch.d_moe_descs = nullptr; g_scratch.moe_descs_cap = 0; }
    if (g_scratch.d_moe_prefill_tiles) { (void)hipFree(g_scratch.d_moe_prefill_tiles); g_scratch.d_moe_prefill_tiles = nullptr; g_scratch.moe_prefill_tiles_cap = 0; }
    if (g_scratch.d_moe_ptrs) { (void)hipFree(g_scratch.d_moe_ptrs); g_scratch.d_moe_ptrs = nullptr; g_scratch.moe_ptrs_cap = 0; }
    if (g_scratch.d_moe_i32) { (void)hipFree(g_scratch.d_moe_i32); g_scratch.d_moe_i32 = nullptr; g_scratch.moe_i32_cap = 0; }
    if (g_scratch.d_moe_wt) { (void)hipFree(g_scratch.d_moe_wt); g_scratch.d_moe_wt = nullptr; g_scratch.moe_wt_cap = 0; }
    if (g_scratch.h_a8) { (void)hipHostFree(g_scratch.h_a8); g_scratch.h_a8 = nullptr; g_scratch.h_a8_cap = 0; }
    if (g_scratch.h_sx) { (void)hipHostFree(g_scratch.h_sx); g_scratch.h_sx = nullptr; g_scratch.h_sx_cap = 0; }
    if (g_scratch.h_sum_a) { (void)hipHostFree(g_scratch.h_sum_a); g_scratch.h_sum_a = nullptr; g_scratch.h_sum_a_cap = 0; }
    if (g_scratch.h_y) { (void)hipHostFree(g_scratch.h_y); g_scratch.h_y = nullptr; g_scratch.h_y_cap = 0; }
    if (g_scratch.h_uma_y) { (void)hipHostFree(g_scratch.h_uma_y); g_scratch.h_uma_y = nullptr; g_scratch.h_uma_y_dev = nullptr; g_scratch.h_uma_y_cap = 0; }
    if (g_scratch.h_x_f32) { (void)hipHostFree(g_scratch.h_x_f32); g_scratch.h_x_f32 = nullptr; g_scratch.h_x_f32_dev = nullptr; g_scratch.h_x_f32_cap = 0; }
    if (g_scratch.h_moe_meta) { (void)hipHostFree(g_scratch.h_moe_meta); g_scratch.h_moe_meta = nullptr; g_scratch.h_moe_meta_dev = nullptr; g_scratch.h_moe_meta_cap = 0; }
    g_scratch.uma_checked = 0;
    g_scratch.use_uma = false;
    g_scratch.moe_fast_checked = 0;
    g_scratch.use_moe_fast = false;
    if (g_scratch.ev_start) { (void)hipEventDestroy(g_scratch.ev_start); g_scratch.ev_start = nullptr; }
    if (g_scratch.ev_stop) { (void)hipEventDestroy(g_scratch.ev_stop); g_scratch.ev_stop = nullptr; }
    if (g_scratch.stream) { (void)hipStreamDestroy(g_scratch.stream); g_scratch.stream = nullptr; }
}

} // extern "C"
