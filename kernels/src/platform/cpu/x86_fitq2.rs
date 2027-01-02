//! x86_fitq2.rs - Vectorized x86-64 FITQ 2.0 kernels with runtime CPUID dispatch:
//! - AVX-512 VNNI (`_mm512_dpbusd_epi32`, 4 rows/ZMM, BM=4 token panels, exact for all 16 codes)
//! - AVX-VNNI (`_mm256_dpbusd_avx_epi32`, 2 rows/YMM, BM=2 token panels, exact for all 16 codes)
//! - AVX2+FMA (`_mm256_maddubs_epi16` for codes 0..=11 where u8 <= 57; overflow-safe i16 widening
//!   `_mm256_cvtepu8_epi16` + `_mm256_madd_epi16` for wide-u8 codes 12..=15 where u8 reaches 255)
//! - AVX2+FMA Walsh-Hadamard butterfly (`hadamard_avx2_f32`) and symmetric A8 quantizer (`quantize_block_avx2_a8`).
//!
//! All paths decode `FTQ2` output-tile-major u32 slabs via compile-time `CODE_IDX` specialization
//! with zero lookup tables and preserve the exact per-`kb` float accumulation order of the scalar oracle.

use crate::fitq2::{Fitq2A8, Fitq2View, apply_output_epilogue, decode_row_u32_idx, hadamard_f32_scalar};
use core::arch::x86_64::*;

macro_rules! dispatch_code {
    ($code_idx:expr, $func:ident $(, $arg:expr)* $(,)?) => {
        match $code_idx {
            0 => $func::<0>($($arg),*),
            1 => $func::<1>($($arg),*),
            2 => $func::<2>($($arg),*),
            3 => $func::<3>($($arg),*),
            4 => $func::<4>($($arg),*),
            5 => $func::<5>($($arg),*),
            6 => $func::<6>($($arg),*),
            7 => $func::<7>($($arg),*),
            8 => $func::<8>($($arg),*),
            9 => $func::<9>($($arg),*),
            10 => $func::<10>($($arg),*),
            11 => $func::<11>($($arg),*),
            12 => $func::<12>($($arg),*),
            13 => $func::<13>($($arg),*),
            14 => $func::<14>($($arg),*),
            15 => $func::<15>($($arg),*),
            _ => unreachable!("invalid FITQ2 code_idx"),
        }
    };
}

#[inline(always)]
unsafe fn prefetch_tile_t0(tw: *const u32, kt: usize, kt_total: usize, words: usize) {
    if kt + 4 < kt_total {
        // SAFETY: prefetch is a non-faulting hint.
        unsafe {
            let pf = tw.add(4 * words).cast::<i8>();
            _mm_prefetch::<_MM_HINT_T0>(pf);
            if words * 4 > 64 {
                _mm_prefetch::<_MM_HINT_T0>(pf.add(64));
            }
            if words * 4 > 128 {
                _mm_prefetch::<_MM_HINT_T0>(pf.add(128));
            }
            if words * 4 > 192 {
                _mm_prefetch::<_MM_HINT_T0>(pf.add(192));
            }
        }
    }
}

/// Fast AVX2+FMA butterfly Walsh-Hadamard transform (power-of-two `block_size >= 8`).
///
/// # Safety
/// Caller guarantees AVX2 + FMA and `x.len() >= block_size`, `block_size` a power of two.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn hadamard_avx2_f32(x: &mut [f32], block_size: usize) {
    if block_size < 8 || !block_size.is_power_of_two() {
        hadamard_f32_scalar(x, block_size);
        return;
    }
    // SAFETY: AVX2+FMA guaranteed by caller; loop bounds stay within `block_size <= x.len()`.
    unsafe {
        let ptr = x.as_mut_ptr();
        let s1 = _mm256_setr_ps(1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0);
        let s2 = _mm256_setr_ps(1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0);
        let mut i = 0;
        while i < block_size {
            let v = _mm256_loadu_ps(ptr.add(i));
            // Stage h = 1
            let a1 = _mm256_permute_ps::<0b10_10_00_00>(v);
            let b1 = _mm256_permute_ps::<0b11_11_01_01>(v);
            let v1 = _mm256_fmadd_ps(b1, s1, a1);
            // Stage h = 2
            let a2 = _mm256_permute_ps::<0b01_00_01_00>(v1);
            let b2 = _mm256_permute_ps::<0b11_10_11_10>(v1);
            let v2 = _mm256_fmadd_ps(b2, s2, a2);
            // Stage h = 4
            let lo = _mm256_castps256_ps128(v2);
            let hi = _mm256_extractf128_ps::<1>(v2);
            let v4 = _mm256_set_m128(_mm_sub_ps(lo, hi), _mm_add_ps(lo, hi));
            _mm256_storeu_ps(ptr.add(i), v4);
            i += 8;
        }
        let mut h = 8;
        while h < block_size {
            let step = h << 1;
            let mut base = 0;
            while base < block_size {
                let mut j = base;
                while j < base + h {
                    let u = _mm256_loadu_ps(ptr.add(j));
                    let v = _mm256_loadu_ps(ptr.add(j + h));
                    _mm256_storeu_ps(ptr.add(j), _mm256_add_ps(u, v));
                    _mm256_storeu_ps(ptr.add(j + h), _mm256_sub_ps(u, v));
                    j += 8;
                }
                base += step;
            }
            h = step;
        }
        let vscale = _mm256_set1_ps(1.0f32 / (block_size as f32).sqrt());
        let mut i = 0;
        while i < block_size {
            _mm256_storeu_ps(ptr.add(i), _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i)), vscale));
            i += 8;
        }
    }
}

/// Quantizes one rotated block (`b % 16 == 0`) to symmetric `i8 [-127, 127]`, returning `(sx, sum_a)`.
///
/// # Safety
/// Caller guarantees AVX2 + FMA and `x_rot.len() == out_q8.len()`, multiple of 16.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn quantize_block_avx2_a8(x_rot: &[f32], out_q8: &mut [i8]) -> (f32, i32) {
    let b = x_rot.len();
    // SAFETY: AVX2+FMA guaranteed by caller; `b` is a multiple of 16.
    unsafe {
        let xp = x_rot.as_ptr();
        let qp = out_q8.as_mut_ptr();
        let abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFF));
        let mut vmax0 = _mm256_setzero_ps();
        let mut vmax1 = _mm256_setzero_ps();
        let mut i = 0;
        while i < b {
            let v0 = _mm256_and_ps(_mm256_loadu_ps(xp.add(i)), abs_mask);
            let v1 = _mm256_and_ps(_mm256_loadu_ps(xp.add(i + 8)), abs_mask);
            vmax0 = _mm256_max_ps(vmax0, v0);
            vmax1 = _mm256_max_ps(vmax1, v1);
            i += 16;
        }
        let m8 = _mm256_max_ps(vmax0, vmax1);
        let m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps::<1>(m8));
        let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        let amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2)));
        if amax == 0.0 {
            out_q8.fill(0);
            return (0.0, 0);
        }
        let sx = amax / 127.0;
        let vinv = _mm256_set1_ps(127.0 / amax);
        let vmin = _mm256_set1_epi32(-127);
        let vmax = _mm256_set1_epi32(127);
        let mut vsum = _mm256_setzero_si256();
        let mut i = 0;
        while i < b {
            let f0 = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
                _mm256_loadu_ps(xp.add(i)),
                vinv,
            ));
            let f1 = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
                _mm256_loadu_ps(xp.add(i + 8)),
                vinv,
            ));
            let i0 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f0), vmin), vmax);
            let i1 = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtps_epi32(f1), vmin), vmax);
            vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(i0, i1));
            let p16 = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(i0, i1));
            let bytes = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
            _mm_storeu_si128(qp.add(i).cast(), bytes);
            i += 16;
        }
        let s4 = _mm_add_epi32(_mm256_castsi256_si128(vsum), _mm256_extracti128_si256::<1>(vsum));
        let s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
        let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32::<1>(s2));
        (sx, _mm_cvtsi128_si32(s1))
    }
}

// =================================================================================================
// Tier A: AVX-512 VNNI (512-bit, 4 output rows per ZMM, BM=4 token panels, exact for all 16 codes)
// =================================================================================================

#[inline]
const fn split_v4_idx_r(f0: usize, ks_c: usize) -> ([i32; 16], [i32; 16], [i32; 16], [i32; 16]) {
    let wc = 2 * ks_c;
    let total_bits = 32 * wc;
    let mut i0 = [0i32; 16];
    let mut i1 = [0i32; 16];
    let mut r = [0i32; 16];
    let mut ri = [0i32; 16];
    let mut lane = 0;
    while lane < 16 {
        let t = 4 * f0 + lane;
        let b = (((t + 1) * ks_c) as isize - 32).rem_euclid(total_bits as isize) as usize;
        let w0 = b >> 5;
        let sh = b & 31;
        i0[lane] = w0 as i32;
        i1[lane] = ((w0 + 1) % wc) as i32;
        r[lane] = sh as i32;
        ri[lane] = (32 - sh) as i32;
        lane += 1;
    }
    (i0, i1, r, ri)
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn split_v4_4rows_zmm<
    const L_BITS: usize,
    const KS_C: usize,
    const F_BITS: usize,
    const N_NIBBLES: usize,
    const SC: u32,
    const DELTA: u32,
    const F0: usize,
>(
    tw: &[u32],
    tbl0: __m512i,
    tbl1: __m512i,
) -> __m512i {
    // SAFETY: AVX-512F guaranteed; callers load tbl0 (words 0..16) and tbl1 (words 16..20 if wc > 16).
    unsafe {
        let (i0_a, i1_a, r_a, ri_a) = const { split_v4_idx_r(F0, KS_C) };
        let idx0 = _mm512_loadu_si512(i0_a.as_ptr().cast());
        let idx1 = _mm512_loadu_si512(i1_a.as_ptr().cast());
        let rv = _mm512_loadu_si512(r_a.as_ptr().cast());
        let riv = _mm512_loadu_si512(ri_a.as_ptr().cast());
        let (hi, lo) = if 2 * KS_C <= 16 {
            (_mm512_permutexvar_epi32(idx0, tbl0), _mm512_permutexvar_epi32(idx1, tbl0))
        } else {
            (_mm512_permutex2var_epi32(tbl0, idx0, tbl1), _mm512_permutex2var_epi32(tbl0, idx1, tbl1))
        };
        // In AVX-512, shifting right by 32 yields 0, so r == 0 returns `hi` identically without masking.
        let mut x = _mm512_or_si512(_mm512_sllv_epi32(hi, rv), _mm512_srlv_epi32(lo, riv));
        if L_BITS < 32 {
            x = _mm512_and_si512(x, _mm512_set1_epi32(((1u32 << L_BITS) - 1) as i32));
        }
        let k0v = _mm512_setr_epi32(
            0xA4B0_A0D3u32 as i32, 0x56A3_8BFBu32 as i32, 0x67BC_822Du32 as i32, 0xED74_4423u32 as i32,
            0xA4B0_A0D3u32 as i32, 0x56A3_8BFBu32 as i32, 0x67BC_822Du32 as i32, 0xED74_4423u32 as i32,
            0xA4B0_A0D3u32 as i32, 0x56A3_8BFBu32 as i32, 0x67BC_822Du32 as i32, 0xED74_4423u32 as i32,
            0xA4B0_A0D3u32 as i32, 0x56A3_8BFBu32 as i32, 0x67BC_822Du32 as i32, 0xED74_4423u32 as i32,
        );
        let m0f = _mm512_set1_epi32(0x0F0F_0F0F);
        let a = _mm512_mullo_epi32(x, k0v);
        let ya = _mm512_and_si512(_mm512_srli_epi32::<4>(a), m0f);
        let mut c = _mm512_sub_epi32(a, _mm512_sub_epi32(_mm512_slli_epi32::<4>(ya), ya));
        if N_NIBBLES >= 3 {
            let k1v = _mm512_setr_epi32(
                0xCA26_0199u32 as i32, 0xE0A3_BAE7u32 as i32, 0x3054_1CA5u32 as i32, 0x6764_AA37u32 as i32,
                0xCA26_0199u32 as i32, 0xE0A3_BAE7u32 as i32, 0x3054_1CA5u32 as i32, 0x6764_AA37u32 as i32,
                0xCA26_0199u32 as i32, 0xE0A3_BAE7u32 as i32, 0x3054_1CA5u32 as i32, 0x6764_AA37u32 as i32,
                0xCA26_0199u32 as i32, 0xE0A3_BAE7u32 as i32, 0x3054_1CA5u32 as i32, 0x6764_AA37u32 as i32,
            );
            let bw = _mm512_mullo_epi32(x, k1v);
            if N_NIBBLES == 3 {
                c = _mm512_add_epi32(c, _mm512_and_si512(bw, m0f));
            } else {
                let yb = _mm512_and_si512(_mm512_srli_epi32::<4>(bw), m0f);
                c = _mm512_add_epi32(c, _mm512_sub_epi32(bw, _mm512_sub_epi32(_mm512_slli_epi32::<4>(yb), yb)));
            }
        }
        let base = match SC {
            1 => c,
            3 => _mm512_add_epi32(c, _mm512_slli_epi32::<1>(c)),
            4 => _mm512_slli_epi32::<2>(c),
            _ => _mm512_mullo_epi32(c, _mm512_set1_epi32(SC as i32)),
        };
        let wc = 2 * KS_C;
        let fv = match F_BITS {
            0 => return base,
            1 => {
                let g0 = wc + (F0 >> 1);
                let w2 = _mm512_castsi128_si512(_mm_loadl_epi64(tw.as_ptr().add(g0).cast()));
                let wp = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1), w2);
                let sh = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
                _mm512_and_si512(_mm512_srlv_epi32(wp, sh), _mm512_set1_epi32(0x0101_0101))
            }
            2 => {
                let g0 = wc + F0;
                let w4 = _mm512_castsi128_si512(_mm_loadu_si128(tw.as_ptr().add(g0).cast()));
                let wp = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), w4);
                let sh = _mm512_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6, 0, 2, 4, 6);
                _mm512_and_si512(_mm512_srlv_epi32(wp, sh), _mm512_set1_epi32(0x0303_0303))
            }
            4 => {
                let g0 = wc + 2 * F0;
                let w8 = _mm512_castsi256_si512(_mm256_loadu_si256(tw.as_ptr().add(g0).cast()));
                let wp = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7), w8);
                let sh = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
                _mm512_and_si512(_mm512_srlv_epi32(wp, sh), _mm512_set1_epi32(0x0F0F_0F0F))
            }
            _ => unreachable!(),
        };
        let scaled_fv = match DELTA {
            4 => _mm512_slli_epi32::<2>(fv),
            8 => _mm512_slli_epi32::<3>(fv),
            _ => _mm512_mullo_epi32(fv, _mm512_set1_epi32(DELTA as i32)),
        };
        _mm512_add_epi32(base, scaled_fv)
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn decode_tile_4x4_zmm<const CODE_IDX: usize>(tw: &[u32]) -> [__m512i; 4] {
    // SAFETY: AVX-512F guaranteed; tile word counts match CODE_TABLE.
    unsafe {
        if CODE_IDX == 15 {
            let p = tw.as_ptr();
            return [
                _mm512_loadu_si512(p.cast()),
                _mm512_loadu_si512(p.add(16).cast()),
                _mm512_loadu_si512(p.add(32).cast()),
                _mm512_loadu_si512(p.add(48).cast()),
            ];
        }
        if matches!(CODE_IDX, 6..=11 | 13..=14) {
            let tbl0 = _mm512_loadu_si512(tw.as_ptr().cast());
            let tbl1 = if CODE_IDX == 7 || CODE_IDX == 11 {
                _mm512_castsi128_si512(_mm_loadu_si128(tw.as_ptr().add(16).cast()))
            } else {
                _mm512_setzero_si512()
            };
            macro_rules! dec4 {
                ($l:expr, $k:expr, $f:expr, $n:expr, $s:expr, $d:expr) => {
                    [
                        split_v4_4rows_zmm::<$l, $k, $f, $n, $s, $d, 0>(tw, tbl0, tbl1),
                        split_v4_4rows_zmm::<$l, $k, $f, $n, $s, $d, 4>(tw, tbl0, tbl1),
                        split_v4_4rows_zmm::<$l, $k, $f, $n, $s, $d, 8>(tw, tbl0, tbl1),
                        split_v4_4rows_zmm::<$l, $k, $f, $n, $s, $d, 12>(tw, tbl0, tbl1),
                    ]
                };
            }
            return match CODE_IDX {
                6 => dec4!(32, 8, 0, 3, 1, 0),
                7 => dec4!(32, 10, 0, 3, 1, 0),
                8 => dec4!(32, 8, 1, 2, 1, 8),
                9 => dec4!(24, 6, 2, 2, 1, 4),
                10 => dec4!(32, 8, 2, 3, 1, 4),
                11 => dec4!(32, 10, 2, 3, 1, 4),
                13 => dec4!(24, 6, 4, 3, 3, 4),
                14 => dec4!(32, 8, 4, 4, 3, 4),
                _ => unreachable!(),
            };
        }
        [
            decode_4rows_zmm::<CODE_IDX>(tw, 0),
            decode_4rows_zmm::<CODE_IDX>(tw, 4),
            decode_4rows_zmm::<CODE_IDX>(tw, 8),
            decode_4rows_zmm::<CODE_IDX>(tw, 12),
        ]
    }
}

#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn decode_4rows_zmm<const CODE_IDX: usize>(tw: &[u32], f0: usize) -> __m512i {
    if CODE_IDX == 15 {
        debug_assert!(tw.len() >= 4 * f0 + 16);
        // SAFETY: `plain8` stores 16 contiguous u32 words (4 rows x 4 dwords) starting at `4 * f0`.
        return unsafe { _mm512_loadu_si512(tw.as_ptr().add(4 * f0).cast()) };
    }
    let r0 = decode_row_u32_idx::<CODE_IDX>(tw, f0);
    let r1 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 1);
    let r2 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 2);
    let r3 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 3);
    _mm512_setr_epi32(
        r0[0] as i32, r0[1] as i32, r0[2] as i32, r0[3] as i32,
        r1[0] as i32, r1[1] as i32, r1[2] as i32, r1[3] as i32,
        r2[0] as i32, r2[1] as i32, r2[2] as i32, r2[3] as i32,
        r3[0] as i32, r3[1] as i32, r3[2] as i32, r3[3] as i32,
    )
}

/// Reduces four ZMM accumulators (each holding 4 rows x 4 dword partial sums) into `[r0..r15]`.
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn reduce_16_zmm(a0: __m512i, a1: __m512i, a2: __m512i, a3: __m512i) -> __m512i {
    let s01 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
    let s23 = _mm512_add_epi32(_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
    let sum = _mm512_add_epi32(_mm512_unpacklo_epi64(s01, s23), _mm512_unpackhi_epi64(s01, s23));
    let perm = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    _mm512_permutexvar_epi32(perm, sum)
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn avx512_panel<const CODE_IDX: usize, const BM: usize, const INDEXED: bool>(
    view: &Fitq2View<'_>,
    act_base: *const i8,
    sx_ptr: *const f32,
    sa_ptr: *const i32,
    k: usize,
    a8_block: usize,
    n_blk: usize,
    row_idx: *const usize,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
    m0: usize,
) {
    let kt_total = k / 16;
    let tiles_per_blk = a8_block / 16;
    let w_words = view.words_per_tile;
    let c2 = view.centre_x2;
    let tiles = view.tiles_u32();
    // SAFETY: AVX-512 F/BW/VL/VNNI guaranteed; slice lengths validated by Fitq2View and caller.
    unsafe {
        let mut src_rows = [0usize; BM];
        for bm in 0..BM {
            src_rows[bm] = if INDEXED { *row_idx.add(m0 + bm) } else { m0 + bm };
        }
        let v_half_unit = _mm512_set1_ps(0.5f32 * view.unit);
        for nt in nt_begin..nt_end {
            let mut facc = [_mm512_setzero_ps(); BM];
            let nt_tiles = tiles.as_ptr().add(nt * kt_total * w_words);
            for kb in 0..n_blk {
                let mut acc = [[_mm512_setzero_si512(); 4]; BM];
                let kt_base = kb * tiles_per_blk;
                for sub in 0..tiles_per_blk {
                    let kt = kt_base + sub;
                    let tw_ptr = nt_tiles.add(kt * w_words);
                    prefetch_tile_t0(tw_ptr, kt, kt_total, w_words);
                    let tw = core::slice::from_raw_parts(tw_ptr, w_words);
                    let [w0, w1, w2, w3] = decode_tile_4x4_zmm::<CODE_IDX>(tw);
                    for bm in 0..BM {
                        let ap = act_base.add(src_rows[bm] * k + kt * 16);
                        let a_bcast = _mm512_broadcast_i32x4(_mm_loadu_si128(ap.cast()));
                        acc[bm][0] = _mm512_dpbusd_epi32(acc[bm][0], w0, a_bcast);
                        acc[bm][1] = _mm512_dpbusd_epi32(acc[bm][1], w1, a_bcast);
                        acc[bm][2] = _mm512_dpbusd_epi32(acc[bm][2], w2, a_bcast);
                        acc[bm][3] = _mm512_dpbusd_epi32(acc[bm][3], w3, a_bcast);
                    }
                }
                for bm in 0..BM {
                    let raw16 = reduce_16_zmm(acc[bm][0], acc[bm][1], acc[bm][2], acc[bm][3]);
                    let meta_idx = src_rows[bm] * n_blk + kb;
                    let sa = *sa_ptr.add(meta_idx);
                    let sx = *sx_ptr.add(meta_idx);
                    let centered = _mm512_sub_epi32(_mm512_slli_epi32::<1>(raw16), _mm512_set1_epi32(c2 * sa));
                    facc[bm] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(centered), _mm512_set1_ps(sx), facc[bm]);
                }
            }
            let srow = _mm512_loadu_ps(view.srow_f32.as_ptr().add(nt * 16));
            let scale = _mm512_mul_ps(v_half_unit, srow);
            for bm in 0..BM {
                let y_ptr = dst.as_mut_ptr().add((m0 + bm) * y_stride + nt * 16);
                _mm512_storeu_ps(y_ptr, _mm512_mul_ps(facc[bm], scale));
            }
        }
    }
}

/// Tile-outer strip panel for `m > 4`: decodes each 16x16 weight tile ONCE per strip of up to 32 tokens,
/// keeping L1D-resident accumulators (`<= 8 KiB`) and exact per-`kb` FP32 accumulation order.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn avx512_strip<const CODE_IDX: usize, const INDEXED: bool>(
    view: &Fitq2View<'_>,
    act_base: *const i8,
    sx_ptr: *const f32,
    sa_ptr: *const i32,
    k: usize,
    a8_block: usize,
    n_blk: usize,
    row_idx: *const usize,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
    m0: usize,
    mlen: usize,
) {
    debug_assert!(mlen > 0 && mlen <= 32);
    let kt_total = k / 16;
    let tiles_per_blk = a8_block / 16;
    let w_words = view.words_per_tile;
    let c2 = view.centre_x2;
    let tiles = view.tiles_u32();
    // SAFETY: AVX-512 F/BW/VL/VNNI guaranteed; `mlen <= 32` bounds all local arrays.
    unsafe {
        let mut src_rows = [0usize; 32];
        for bm in 0..mlen {
            src_rows[bm] = if INDEXED { *row_idx.add(m0 + bm) } else { m0 + bm };
        }
        let v_half_unit = _mm512_set1_ps(0.5f32 * view.unit);
        for nt in nt_begin..nt_end {
            let mut facc = [_mm512_setzero_ps(); 32];
            let nt_tiles = tiles.as_ptr().add(nt * kt_total * w_words);
            for kb in 0..n_blk {
                let mut acc = [[_mm512_setzero_si512(); 4]; 32];
                let kt_base = kb * tiles_per_blk;
                for sub in 0..tiles_per_blk {
                    let kt = kt_base + sub;
                    let tw_ptr = nt_tiles.add(kt * w_words);
                    prefetch_tile_t0(tw_ptr, kt, kt_total, w_words);
                    let tw = core::slice::from_raw_parts(tw_ptr, w_words);
                    let [w0, w1, w2, w3] = decode_tile_4x4_zmm::<CODE_IDX>(tw);
                    for bm in 0..mlen {
                        let ap = act_base.add(src_rows[bm] * k + kt * 16);
                        let a_bcast = _mm512_broadcast_i32x4(_mm_loadu_si128(ap.cast()));
                        acc[bm][0] = _mm512_dpbusd_epi32(acc[bm][0], w0, a_bcast);
                        acc[bm][1] = _mm512_dpbusd_epi32(acc[bm][1], w1, a_bcast);
                        acc[bm][2] = _mm512_dpbusd_epi32(acc[bm][2], w2, a_bcast);
                        acc[bm][3] = _mm512_dpbusd_epi32(acc[bm][3], w3, a_bcast);
                    }
                }
                for bm in 0..mlen {
                    let raw16 = reduce_16_zmm(acc[bm][0], acc[bm][1], acc[bm][2], acc[bm][3]);
                    let meta_idx = src_rows[bm] * n_blk + kb;
                    let sa = *sa_ptr.add(meta_idx);
                    let sx = *sx_ptr.add(meta_idx);
                    let centered = _mm512_sub_epi32(_mm512_slli_epi32::<1>(raw16), _mm512_set1_epi32(c2 * sa));
                    facc[bm] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(centered), _mm512_set1_ps(sx), facc[bm]);
                }
            }
            let srow = _mm512_loadu_ps(view.srow_f32.as_ptr().add(nt * 16));
            let scale = _mm512_mul_ps(v_half_unit, srow);
            for bm in 0..mlen {
                let y_ptr = dst.as_mut_ptr().add((m0 + bm) * y_stride + nt * 16);
                _mm512_storeu_ps(y_ptr, _mm512_mul_ps(facc[bm], scale));
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn avx512_range_code_impl<const CODE_IDX: usize, const INDEXED: bool>(
    view: &Fitq2View<'_>,
    act_base: *const i8,
    sx_ptr: *const f32,
    sa_ptr: *const i32,
    a8_block: usize,
    n_blk: usize,
    m: usize,
    row_idx: *const usize,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let k = view.cols_k;
    let mut m0 = 0;
    // SAFETY: caller guarantees AVX-512 F/BW/VL/VNNI.
    unsafe {
        if m == 1 {
            avx512_panel::<CODE_IDX, 1, INDEXED>(
                view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, 0,
            );
            return;
        }
        if CODE_IDX != 15 && m > 4 {
            while m0 < m {
                let mlen = (m - m0).min(32);
                match mlen {
                    1 => avx512_panel::<CODE_IDX, 1, INDEXED>(
                        view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, m0,
                    ),
                    2 => avx512_panel::<CODE_IDX, 2, INDEXED>(
                        view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, m0,
                    ),
                    3 => avx512_panel::<CODE_IDX, 3, INDEXED>(
                        view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, m0,
                    ),
                    4 => avx512_panel::<CODE_IDX, 4, INDEXED>(
                        view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, m0,
                    ),
                    _ => avx512_strip::<CODE_IDX, INDEXED>(
                        view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, m0, mlen,
                    ),
                }
                m0 += mlen;
            }
            return;
        }
        while m0 + 4 <= m {
            avx512_panel::<CODE_IDX, 4, INDEXED>(
                view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, m0,
            );
            m0 += 4;
        }
        match m - m0 {
            3 => avx512_panel::<CODE_IDX, 3, INDEXED>(
                view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, m0,
            ),
            2 => avx512_panel::<CODE_IDX, 2, INDEXED>(
                view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, m0,
            ),
            1 => avx512_panel::<CODE_IDX, 1, INDEXED>(
                view, act_base, sx_ptr, sa_ptr, k, a8_block, n_blk, row_idx, dst, y_stride, nt_begin, nt_end, m0,
            ),
            _ => {}
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn avx512_range_code<const CODE_IDX: usize>(
    view: &Fitq2View<'_>,
    q8_linear: *const i8,
    sx: *const f32,
    sa: *const i32,
    a8_block: usize,
    n_blk: usize,
    m: usize,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    // SAFETY: caller guarantees AVX-512 F/BW/VL/VNNI and valid slice bounds.
    unsafe {
        avx512_range_code_impl::<CODE_IDX, false>(
            view,
            q8_linear,
            sx,
            sa,
            a8_block,
            n_blk,
            m,
            core::ptr::null(),
            dst,
            y_stride,
            nt_begin,
            nt_end,
        );
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn avx512_range_code_indexed<const CODE_IDX: usize>(
    view: &Fitq2View<'_>,
    q8_linear: *const i8,
    sx: *const f32,
    sa: *const i32,
    a8_block: usize,
    n_blk: usize,
    m: usize,
    row_idx: *const usize,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    // SAFETY: caller guarantees AVX-512 F/BW/VL/VNNI and valid slice + row_idx bounds.
    unsafe {
        avx512_range_code_impl::<CODE_IDX, true>(
            view, q8_linear, sx, sa, a8_block, n_blk, m, row_idx, dst, y_stride, nt_begin, nt_end,
        );
    }
}

/// AVX-512 VNNI FITQ 2.0 matmul over tile range `nt_begin..nt_end`.
///
/// # Safety
/// Caller guarantees AVX-512 F/BW/VL/VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn fitq2_avx512vnni_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    // SAFETY: feature flags match target_feature attribute.
    unsafe {
        dispatch_code!(
            view.code_idx,
            avx512_range_code,
            view,
            a8.q8_linear.as_ptr(),
            a8.sx.as_ptr(),
            a8.sum_a.as_ptr(),
            a8.a8_block,
            a8.blocks_per_row,
            a8.m,
            dst,
            y_stride,
            nt_begin,
            nt_end
        );
    }
    apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
}

/// AVX-512 VNNI FITQ 2.0 matmul over borrowed A8 buffers, optionally gathering rows zero-copy via `row_idx`.
///
/// # Safety
/// Caller guarantees AVX-512 F/BW/VL/VNNI and that all indices in `row_idx` (or `0..m`) are in range of
/// `q8_linear`, `sx`, and `sum_a`.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn fitq2_avx512vnni_range_rows(
    view: &Fitq2View<'_>,
    q8_linear: &[i8],
    sx: &[f32],
    sum_a: &[i32],
    a8_block: usize,
    blocks_per_row: usize,
    m: usize,
    row_idx: Option<&[usize]>,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    // SAFETY: feature flags match target_feature attribute; caller guarantees bounds.
    unsafe {
        if let Some(rows) = row_idx {
            debug_assert_eq!(rows.len(), m);
            dispatch_code!(
                view.code_idx,
                avx512_range_code_indexed,
                view,
                q8_linear.as_ptr(),
                sx.as_ptr(),
                sum_a.as_ptr(),
                a8_block,
                blocks_per_row,
                m,
                rows.as_ptr(),
                dst,
                y_stride,
                nt_begin,
                nt_end
            );
        } else {
            dispatch_code!(
                view.code_idx,
                avx512_range_code,
                view,
                q8_linear.as_ptr(),
                sx.as_ptr(),
                sum_a.as_ptr(),
                a8_block,
                blocks_per_row,
                m,
                dst,
                y_stride,
                nt_begin,
                nt_end
            );
        }
    }
    apply_output_epilogue(view, m, dst, y_stride, nt_begin, nt_end);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn avx512_plain6_panel<const BM: usize>(
    view: &Fitq2View<'_>,
    plain6_tiles: &[u8],
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
    m0: usize,
) {
    let k = view.cols_k;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let c2 = view.centre_x2;
    let tiles_ptr = plain6_tiles.as_ptr();
    let act_base = a8.q8_linear.as_ptr();
    unsafe {
        let v_half_unit = _mm512_set1_ps(0.5f32 * view.unit);
        let sh_lo = _mm512_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4, 0, 0, 0, 0, 4, 4, 4, 4);
        let sh_hi = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6);
        let mask_lo = _mm512_set1_epi32(0x0F0F_0F0Fu32 as i32);
        let mask_hi = _mm512_set1_epi32(0x0303_0303u32 as i32);
        for nt in nt_begin..nt_end {
            let mut facc = [_mm512_setzero_ps(); BM];
            let nt_base = tiles_ptr.add(nt * kt_total * 192);
            for kb in 0..n_blk {
                let mut acc = [[_mm512_setzero_si512(); 4]; BM];
                let kt_base = kb * tiles_per_blk;
                for sub in 0..tiles_per_blk {
                    let kt = kt_base + sub;
                    let tp = nt_base.add(kt * 192);
                    if kt + 2 < kt_total {
                        let pf = nt_base.add((kt + 2) * 192).cast::<i8>();
                        _mm_prefetch(pf, _MM_HINT_T0);
                        _mm_prefetch(pf.add(64), _MM_HINT_T0);
                        _mm_prefetch(pf.add(128), _MM_HINT_T0);
                    }
                    let lo_a = _mm512_loadu_si512(tp.cast());
                    let lo_b = _mm512_loadu_si512(tp.add(64).cast());
                    let hi_all = _mm512_loadu_si512(tp.add(128).cast());
                    let mut a_b = [_mm512_setzero_si512(); BM];
                    for bm in 0..BM {
                        let ap = act_base.add((m0 + bm) * k + kt * 16);
                        a_b[bm] = _mm512_broadcast_i32x4(_mm_loadu_si128(ap.cast()));
                    }
                    macro_rules! step_quad {
                        ($q:expr, $lo_src:expr, $lo_imm:expr, $hi_imm:expr) => {{
                            let lo = _mm512_and_si512(
                                _mm512_srlv_epi32(_mm512_shuffle_i64x2::<$lo_imm>($lo_src, $lo_src), sh_lo),
                                mask_lo,
                            );
                            let hi = _mm512_and_si512(
                                _mm512_srlv_epi32(_mm512_shuffle_i64x2::<$hi_imm>(hi_all, hi_all), sh_hi),
                                mask_hi,
                            );
                            let w = _mm512_or_si512(lo, _mm512_slli_epi32::<4>(hi));
                            for bm in 0..BM {
                                acc[bm][$q] = _mm512_dpbusd_epi32(acc[bm][$q], w, a_b[bm]);
                            }
                        }};
                    }
                    step_quad!(0, lo_a, 0x50, 0x00);
                    step_quad!(1, lo_a, 0xFA, 0x55);
                    step_quad!(2, lo_b, 0x50, 0xAA);
                    step_quad!(3, lo_b, 0xFA, 0xFF);
                }
                for bm in 0..BM {
                    let raw16 = reduce_16_zmm(acc[bm][0], acc[bm][1], acc[bm][2], acc[bm][3]);
                    let sa = a8.sum_a[(m0 + bm) * n_blk + kb];
                    let sx = a8.sx[(m0 + bm) * n_blk + kb];
                    let centered = _mm512_sub_epi32(_mm512_slli_epi32::<1>(raw16), _mm512_set1_epi32(c2 * sa));
                    facc[bm] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(centered), _mm512_set1_ps(sx), facc[bm]);
                }
            }
            let srow = _mm512_loadu_ps(view.srow_f32.as_ptr().add(nt * 16));
            let scale = _mm512_mul_ps(v_half_unit, srow);
            for bm in 0..BM {
                let y_ptr = dst.as_mut_ptr().add((m0 + bm) * y_stride + nt * 16);
                _mm512_storeu_ps(y_ptr, _mm512_mul_ps(facc[bm], scale));
            }
        }
    }
}

/// Lossless 6-bit packed (`plain6`, 192 B/tile, 0-bit exact for codes `0..=11`) AVX-512 VNNI matmul.
///
/// # Safety
/// Caller guarantees AVX-512 F/BW/VL/VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn fitq2_avx512vnni_plain6_range(
    view: &Fitq2View<'_>,
    plain6_tiles: &[u8],
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let mut m0 = 0usize;
    unsafe {
        if a8.m == 1 {
            avx512_plain6_panel::<1>(view, plain6_tiles, a8, dst, y_stride, nt_begin, nt_end, 0);
        } else {
            while m0 + 4 <= a8.m {
                avx512_plain6_panel::<4>(view, plain6_tiles, a8, dst, y_stride, nt_begin, nt_end, m0);
                m0 += 4;
            }
            match a8.m - m0 {
                3 => avx512_plain6_panel::<3>(view, plain6_tiles, a8, dst, y_stride, nt_begin, nt_end, m0),
                2 => avx512_plain6_panel::<2>(view, plain6_tiles, a8, dst, y_stride, nt_begin, nt_end, m0),
                1 => avx512_plain6_panel::<1>(view, plain6_tiles, a8, dst, y_stride, nt_begin, nt_end, m0),
                _ => {}
            }
        }
    }
    apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
unsafe fn avx512_raw_mac_code<const CODE_IDX: usize>(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) {
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let w_words = view.words_per_tile;
    let tiles = view.tiles_u32();
    let act_base = a8.q8_linear.as_ptr();
    // SAFETY: bounds checked by Fitq2View and Fitq2A8.
    unsafe {
        for nt in 0..nt_total {
            let nt_tiles = tiles.as_ptr().add(nt * kt_total * w_words);
            for m in 0..a8.m {
                let mut a0 = _mm512_setzero_si512();
                let mut a1 = _mm512_setzero_si512();
                let mut a2 = _mm512_setzero_si512();
                let mut a3 = _mm512_setzero_si512();
                for kt in 0..kt_total {
                    let tw = core::slice::from_raw_parts(nt_tiles.add(kt * w_words), w_words);
                    let [w0, w1, w2, w3] = decode_tile_4x4_zmm::<CODE_IDX>(tw);
                    let a_bcast = _mm512_broadcast_i32x4(_mm_loadu_si128(act_base.add(m * k + kt * 16).cast()));
                    a0 = _mm512_dpbusd_epi32(a0, w0, a_bcast);
                    a1 = _mm512_dpbusd_epi32(a1, w1, a_bcast);
                    a2 = _mm512_dpbusd_epi32(a2, w2, a_bcast);
                    a3 = _mm512_dpbusd_epi32(a3, w3, a_bcast);
                }
                let raw16 = reduce_16_zmm(a0, a1, a2, a3);
                _mm512_storeu_si512(out_s32.as_mut_ptr().add(m * n + nt * 16).cast(), raw16);
            }
        }
    }
}

/// Exact integer `u8 * s8 -> s32` raw MAC using AVX-512 VNNI (for parity verification).
///
/// # Safety
/// Caller guarantees AVX-512 F/BW/VL/VNNI.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
pub unsafe fn fitq2_raw_mac_avx512vnni_s32(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) {
    // SAFETY: feature flags match target_feature attribute.
    unsafe {
        dispatch_code!(view.code_idx, avx512_raw_mac_code, view, a8, out_s32);
    }
}

// =================================================================================================
// Tier B & C helpers: 256-bit YMM decoding (2 rows/YMM) and 8-row reduction
// =================================================================================================

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn decode_2rows_ymm<const CODE_IDX: usize>(tw: &[u32], f0: usize) -> __m256i {
    if CODE_IDX == 15 {
        debug_assert!(tw.len() >= 4 * f0 + 8);
        // SAFETY: `plain8` stores 8 contiguous u32 words (2 rows x 4 dwords) starting at `4 * f0`.
        return unsafe { _mm256_loadu_si256(tw.as_ptr().add(4 * f0).cast()) };
    }
    let r0 = decode_row_u32_idx::<CODE_IDX>(tw, f0);
    let r1 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 1);
    _mm256_setr_epi32(
        r0[0] as i32, r0[1] as i32, r0[2] as i32, r0[3] as i32,
        r1[0] as i32, r1[1] as i32, r1[2] as i32, r1[3] as i32,
    )
}

/// Reduces four YMM accumulators (each holding 2 rows x 4 dword partial sums) into `[r0..r7]`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn reduce_8_ymm(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m256i {
    let h01 = _mm256_hadd_epi32(a0, a1);
    let h23 = _mm256_hadd_epi32(a2, a3);
    let h = _mm256_hadd_epi32(h01, h23);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    _mm256_permutevar8x32_epi32(h, perm)
}

/// Reduces four YMM accumulators (each holding 1 widened row x 8 i32 partial sums) into `[r0..r3]`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn reduce_4_ymm(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
    let h01 = _mm256_hadd_epi32(a0, a1);
    let h23 = _mm256_hadd_epi32(a2, a3);
    let h = _mm256_hadd_epi32(h01, h23);
    _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h))
}

// =================================================================================================
// Tier B: AVX-VNNI (256-bit, 2 rows/YMM, 8-row halves, BM=2 panels, exact for all 16 codes)
// =================================================================================================

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn avxvnni_panel<const CODE_IDX: usize, const BM: usize>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
    m0: usize,
) {
    let k = view.cols_k;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let w_words = view.words_per_tile;
    let c2 = view.centre_x2;
    let tiles = view.tiles_u32();
    let act_base = a8.q8_linear.as_ptr();
    // SAFETY: AVX2+FMA+AVX-VNNI guaranteed by caller; lengths validated.
    unsafe {
        let v_half_unit = _mm256_set1_ps(0.5f32 * view.unit);
        for nt in nt_begin..nt_end {
            let nt_tiles = tiles.as_ptr().add(nt * kt_total * w_words);
            for half in 0..2 {
                let f0 = half * 8;
                let mut facc = [_mm256_setzero_ps(); BM];
                for kb in 0..n_blk {
                    let mut acc = [[_mm256_setzero_si256(); 4]; BM];
                    let kt_base = kb * tiles_per_blk;
                    for sub in 0..tiles_per_blk {
                        let kt = kt_base + sub;
                        let tw_ptr = nt_tiles.add(kt * w_words);
                        if half == 0 {
                            prefetch_tile_t0(tw_ptr, kt, kt_total, w_words);
                        }
                        let tw = core::slice::from_raw_parts(tw_ptr, w_words);
                        let w0 = decode_2rows_ymm::<CODE_IDX>(tw, f0);
                        let w1 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 2);
                        let w2 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 4);
                        let w3 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 6);
                        for bm in 0..BM {
                            let ap = act_base.add((m0 + bm) * k + kt * 16);
                            let a_bcast = _mm256_broadcastsi128_si256(_mm_loadu_si128(ap.cast()));
                            acc[bm][0] = _mm256_dpbusd_avx_epi32(acc[bm][0], w0, a_bcast);
                            acc[bm][1] = _mm256_dpbusd_avx_epi32(acc[bm][1], w1, a_bcast);
                            acc[bm][2] = _mm256_dpbusd_avx_epi32(acc[bm][2], w2, a_bcast);
                            acc[bm][3] = _mm256_dpbusd_avx_epi32(acc[bm][3], w3, a_bcast);
                        }
                    }
                    for bm in 0..BM {
                        let raw8 = reduce_8_ymm(acc[bm][0], acc[bm][1], acc[bm][2], acc[bm][3]);
                        let sa = a8.sum_a[(m0 + bm) * n_blk + kb];
                        let sx = a8.sx[(m0 + bm) * n_blk + kb];
                        let centered = _mm256_sub_epi32(_mm256_slli_epi32::<1>(raw8), _mm256_set1_epi32(c2 * sa));
                        facc[bm] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(centered), _mm256_set1_ps(sx), facc[bm]);
                    }
                }
                let srow = _mm256_loadu_ps(view.srow_f32.as_ptr().add(nt * 16 + f0));
                let scale = _mm256_mul_ps(v_half_unit, srow);
                for bm in 0..BM {
                    let y_ptr = dst.as_mut_ptr().add((m0 + bm) * y_stride + nt * 16 + f0);
                    _mm256_storeu_ps(y_ptr, _mm256_mul_ps(facc[bm], scale));
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn avxvnni_range_code<const CODE_IDX: usize>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let mut m0 = 0;
    // SAFETY: caller guarantees AVX2+FMA+AVX-VNNI.
    unsafe {
        while m0 + 2 <= a8.m {
            avxvnni_panel::<CODE_IDX, 2>(view, a8, dst, y_stride, nt_begin, nt_end, m0);
            m0 += 2;
        }
        if m0 < a8.m {
            avxvnni_panel::<CODE_IDX, 1>(view, a8, dst, y_stride, nt_begin, nt_end, m0);
        }
    }
}

/// AVX-VNNI FITQ 2.0 matmul over tile range `nt_begin..nt_end`.
///
/// # Safety
/// Caller guarantees AVX2 + FMA + AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn fitq2_avxvnni_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    // SAFETY: feature flags match target_feature attribute.
    unsafe {
        dispatch_code!(view.code_idx, avxvnni_range_code, view, a8, dst, y_stride, nt_begin, nt_end);
    }
    apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
}

#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn avxvnni_raw_mac_code<const CODE_IDX: usize>(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) {
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let w_words = view.words_per_tile;
    let tiles = view.tiles_u32();
    let act_base = a8.q8_linear.as_ptr();
    // SAFETY: bounds checked by Fitq2View and Fitq2A8.
    unsafe {
        for nt in 0..nt_total {
            let nt_tiles = tiles.as_ptr().add(nt * kt_total * w_words);
            for half in 0..2 {
                let f0 = half * 8;
                for m in 0..a8.m {
                    let mut a0 = _mm256_setzero_si256();
                    let mut a1 = _mm256_setzero_si256();
                    let mut a2 = _mm256_setzero_si256();
                    let mut a3 = _mm256_setzero_si256();
                    for kt in 0..kt_total {
                        let tw = core::slice::from_raw_parts(nt_tiles.add(kt * w_words), w_words);
                        let w0 = decode_2rows_ymm::<CODE_IDX>(tw, f0);
                        let w1 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 2);
                        let w2 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 4);
                        let w3 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 6);
                        let a_bcast = _mm256_broadcastsi128_si256(_mm_loadu_si128(act_base.add(m * k + kt * 16).cast()));
                        a0 = _mm256_dpbusd_avx_epi32(a0, w0, a_bcast);
                        a1 = _mm256_dpbusd_avx_epi32(a1, w1, a_bcast);
                        a2 = _mm256_dpbusd_avx_epi32(a2, w2, a_bcast);
                        a3 = _mm256_dpbusd_avx_epi32(a3, w3, a_bcast);
                    }
                    let raw8 = reduce_8_ymm(a0, a1, a2, a3);
                    _mm256_storeu_si256(out_s32.as_mut_ptr().add(m * n + nt * 16 + f0).cast(), raw8);
                }
            }
        }
    }
}

/// Exact integer `u8 * s8 -> s32` raw MAC using AVX-VNNI (for parity verification).
///
/// # Safety
/// Caller guarantees AVX2 + FMA + AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn fitq2_raw_mac_avxvnni_s32(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) {
    // SAFETY: feature flags match target_feature attribute.
    unsafe {
        dispatch_code!(view.code_idx, avxvnni_raw_mac_code, view, a8, out_s32);
    }
}

// =================================================================================================
// Tier C: Pure AVX2+FMA
// - Codes 0..=11 (fq0p5..fq4p5, max u8 <= 57): maddubs_epi16 + madd_epi16(ones), zero saturation!
// - Codes 12..=15 (fq5..plain8, u8 up to 255): i16 widening cvtepu8/cvtepi8 + madd_epi16, zero saturation!
// =================================================================================================

#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_narrow_panel<const CODE_IDX: usize, const BM: usize>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
    m0: usize,
) {
    let k = view.cols_k;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let w_words = view.words_per_tile;
    let c2 = view.centre_x2;
    let tiles = view.tiles_u32();
    let act_base = a8.q8_linear.as_ptr();
    // SAFETY: AVX2+FMA guaranteed; CODE_IDX <= 11 guarantees u8 <= 57 so 2*57*128 = 14592 <= 32767.
    unsafe {
        let ones = _mm256_set1_epi16(1);
        let v_half_unit = _mm256_set1_ps(0.5f32 * view.unit);
        for nt in nt_begin..nt_end {
            let nt_tiles = tiles.as_ptr().add(nt * kt_total * w_words);
            for half in 0..2 {
                let f0 = half * 8;
                let mut facc = [_mm256_setzero_ps(); BM];
                for kb in 0..n_blk {
                    let mut acc = [[_mm256_setzero_si256(); 4]; BM];
                    let kt_base = kb * tiles_per_blk;
                    for sub in 0..tiles_per_blk {
                        let kt = kt_base + sub;
                        let tw_ptr = nt_tiles.add(kt * w_words);
                        if half == 0 {
                            prefetch_tile_t0(tw_ptr, kt, kt_total, w_words);
                        }
                        let tw = core::slice::from_raw_parts(tw_ptr, w_words);
                        let w0 = decode_2rows_ymm::<CODE_IDX>(tw, f0);
                        let w1 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 2);
                        let w2 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 4);
                        let w3 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 6);
                        for bm in 0..BM {
                            let ap = act_base.add((m0 + bm) * k + kt * 16);
                            let a_bcast = _mm256_broadcastsi128_si256(_mm_loadu_si128(ap.cast()));
                            acc[bm][0] = _mm256_add_epi32(
                                acc[bm][0],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(w0, a_bcast), ones),
                            );
                            acc[bm][1] = _mm256_add_epi32(
                                acc[bm][1],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(w1, a_bcast), ones),
                            );
                            acc[bm][2] = _mm256_add_epi32(
                                acc[bm][2],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(w2, a_bcast), ones),
                            );
                            acc[bm][3] = _mm256_add_epi32(
                                acc[bm][3],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(w3, a_bcast), ones),
                            );
                        }
                    }
                    for bm in 0..BM {
                        let raw8 = reduce_8_ymm(acc[bm][0], acc[bm][1], acc[bm][2], acc[bm][3]);
                        let sa = a8.sum_a[(m0 + bm) * n_blk + kb];
                        let sx = a8.sx[(m0 + bm) * n_blk + kb];
                        let centered = _mm256_sub_epi32(_mm256_slli_epi32::<1>(raw8), _mm256_set1_epi32(c2 * sa));
                        facc[bm] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(centered), _mm256_set1_ps(sx), facc[bm]);
                    }
                }
                let srow = _mm256_loadu_ps(view.srow_f32.as_ptr().add(nt * 16 + f0));
                let scale = _mm256_mul_ps(v_half_unit, srow);
                for bm in 0..BM {
                    let y_ptr = dst.as_mut_ptr().add((m0 + bm) * y_stride + nt * 16 + f0);
                    _mm256_storeu_ps(y_ptr, _mm256_mul_ps(facc[bm], scale));
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_wide_panel<const CODE_IDX: usize, const BM: usize>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
    m0: usize,
) {
    let k = view.cols_k;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let w_words = view.words_per_tile;
    let c2 = view.centre_x2;
    let tiles = view.tiles_u32();
    let act_base = a8.q8_linear.as_ptr();
    // SAFETY: AVX2+FMA guaranteed; widening u8->i16 and i8->i16 prevents all maddubs saturation up to u8=255, i8=-128.
    unsafe {
        let v_half_unit = _mm_set1_ps(0.5f32 * view.unit);
        for nt in nt_begin..nt_end {
            let nt_tiles = tiles.as_ptr().add(nt * kt_total * w_words);
            for f0 in (0..16).step_by(4) {
                let mut facc = [_mm_setzero_ps(); BM];
                for kb in 0..n_blk {
                    let mut acc = [[_mm256_setzero_si256(); 4]; BM];
                    let kt_base = kb * tiles_per_blk;
                    for sub in 0..tiles_per_blk {
                        let kt = kt_base + sub;
                        let tw_ptr = nt_tiles.add(kt * w_words);
                        if f0 == 0 {
                            prefetch_tile_t0(tw_ptr, kt, kt_total, w_words);
                        }
                        let tw = core::slice::from_raw_parts(tw_ptr, w_words);
                        let r0 = decode_row_u32_idx::<CODE_IDX>(tw, f0);
                        let r1 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 1);
                        let r2 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 2);
                        let r3 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 3);
                        let w0 = _mm256_cvtepu8_epi16(_mm_setr_epi32(r0[0] as i32, r0[1] as i32, r0[2] as i32, r0[3] as i32));
                        let w1 = _mm256_cvtepu8_epi16(_mm_setr_epi32(r1[0] as i32, r1[1] as i32, r1[2] as i32, r1[3] as i32));
                        let w2 = _mm256_cvtepu8_epi16(_mm_setr_epi32(r2[0] as i32, r2[1] as i32, r2[2] as i32, r2[3] as i32));
                        let w3 = _mm256_cvtepu8_epi16(_mm_setr_epi32(r3[0] as i32, r3[1] as i32, r3[2] as i32, r3[3] as i32));
                        for bm in 0..BM {
                            let ap = act_base.add((m0 + bm) * k + kt * 16);
                            let a16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.cast()));
                            acc[bm][0] = _mm256_add_epi32(acc[bm][0], _mm256_madd_epi16(w0, a16));
                            acc[bm][1] = _mm256_add_epi32(acc[bm][1], _mm256_madd_epi16(w1, a16));
                            acc[bm][2] = _mm256_add_epi32(acc[bm][2], _mm256_madd_epi16(w2, a16));
                            acc[bm][3] = _mm256_add_epi32(acc[bm][3], _mm256_madd_epi16(w3, a16));
                        }
                    }
                    for bm in 0..BM {
                        let raw4 = reduce_4_ymm(acc[bm][0], acc[bm][1], acc[bm][2], acc[bm][3]);
                        let sa = a8.sum_a[(m0 + bm) * n_blk + kb];
                        let sx = a8.sx[(m0 + bm) * n_blk + kb];
                        let centered = _mm_sub_epi32(_mm_slli_epi32::<1>(raw4), _mm_set1_epi32(c2 * sa));
                        facc[bm] = _mm_fmadd_ps(_mm_cvtepi32_ps(centered), _mm_set1_ps(sx), facc[bm]);
                    }
                }
                let srow = _mm_loadu_ps(view.srow_f32.as_ptr().add(nt * 16 + f0));
                let scale = _mm_mul_ps(v_half_unit, srow);
                for bm in 0..BM {
                    let y_ptr = dst.as_mut_ptr().add((m0 + bm) * y_stride + nt * 16 + f0);
                    _mm_storeu_ps(y_ptr, _mm_mul_ps(facc[bm], scale));
                }
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_range_code<const CODE_IDX: usize>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let mut m0 = 0;
    // SAFETY: caller guarantees AVX2+FMA.
    unsafe {
        if CODE_IDX >= 12 {
            while m0 + 2 <= a8.m {
                avx2_wide_panel::<CODE_IDX, 2>(view, a8, dst, y_stride, nt_begin, nt_end, m0);
                m0 += 2;
            }
            if m0 < a8.m {
                avx2_wide_panel::<CODE_IDX, 1>(view, a8, dst, y_stride, nt_begin, nt_end, m0);
            }
        } else {
            while m0 + 2 <= a8.m {
                avx2_narrow_panel::<CODE_IDX, 2>(view, a8, dst, y_stride, nt_begin, nt_end, m0);
                m0 += 2;
            }
            if m0 < a8.m {
                avx2_narrow_panel::<CODE_IDX, 1>(view, a8, dst, y_stride, nt_begin, nt_end, m0);
            }
        }
    }
}

/// Pure AVX2+FMA FITQ 2.0 matmul over tile range `nt_begin..nt_end` (overflow-safe across all 16 codes).
///
/// # Safety
/// Caller guarantees AVX2 + FMA.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fitq2_avx2_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    // SAFETY: feature flags match target_feature attribute.
    unsafe {
        dispatch_code!(view.code_idx, avx2_range_code, view, a8, dst, y_stride, nt_begin, nt_end);
    }
    apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
}

#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_raw_mac_code<const CODE_IDX: usize>(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) {
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let w_words = view.words_per_tile;
    let tiles = view.tiles_u32();
    let act_base = a8.q8_linear.as_ptr();
    // SAFETY: AVX2+FMA guaranteed; wide-u8 codes 12..=15 widen to i16 to avoid maddubs saturation.
    unsafe {
        if CODE_IDX >= 12 {
            for nt in 0..nt_total {
                let nt_tiles = tiles.as_ptr().add(nt * kt_total * w_words);
                for f0 in (0..16).step_by(4) {
                    for m in 0..a8.m {
                        let mut a0 = _mm256_setzero_si256();
                        let mut a1 = _mm256_setzero_si256();
                        let mut a2 = _mm256_setzero_si256();
                        let mut a3 = _mm256_setzero_si256();
                        for kt in 0..kt_total {
                            let tw = core::slice::from_raw_parts(nt_tiles.add(kt * w_words), w_words);
                            let r0 = decode_row_u32_idx::<CODE_IDX>(tw, f0);
                            let r1 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 1);
                            let r2 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 2);
                            let r3 = decode_row_u32_idx::<CODE_IDX>(tw, f0 + 3);
                            let w0 = _mm256_cvtepu8_epi16(_mm_setr_epi32(r0[0] as i32, r0[1] as i32, r0[2] as i32, r0[3] as i32));
                            let w1 = _mm256_cvtepu8_epi16(_mm_setr_epi32(r1[0] as i32, r1[1] as i32, r1[2] as i32, r1[3] as i32));
                            let w2 = _mm256_cvtepu8_epi16(_mm_setr_epi32(r2[0] as i32, r2[1] as i32, r2[2] as i32, r2[3] as i32));
                            let w3 = _mm256_cvtepu8_epi16(_mm_setr_epi32(r3[0] as i32, r3[1] as i32, r3[2] as i32, r3[3] as i32));
                            let a16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(act_base.add(m * k + kt * 16).cast()));
                            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(w0, a16));
                            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(w1, a16));
                            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(w2, a16));
                            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(w3, a16));
                        }
                        let raw4 = reduce_4_ymm(a0, a1, a2, a3);
                        _mm_storeu_si128(out_s32.as_mut_ptr().add(m * n + nt * 16 + f0).cast(), raw4);
                    }
                }
            }
        } else {
            let ones = _mm256_set1_epi16(1);
            for nt in 0..nt_total {
                let nt_tiles = tiles.as_ptr().add(nt * kt_total * w_words);
                for half in 0..2 {
                    let f0 = half * 8;
                    for m in 0..a8.m {
                        let mut a0 = _mm256_setzero_si256();
                        let mut a1 = _mm256_setzero_si256();
                        let mut a2 = _mm256_setzero_si256();
                        let mut a3 = _mm256_setzero_si256();
                        for kt in 0..kt_total {
                            let tw = core::slice::from_raw_parts(nt_tiles.add(kt * w_words), w_words);
                            let w0 = decode_2rows_ymm::<CODE_IDX>(tw, f0);
                            let w1 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 2);
                            let w2 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 4);
                            let w3 = decode_2rows_ymm::<CODE_IDX>(tw, f0 + 6);
                            let a_bcast = _mm256_broadcastsi128_si256(_mm_loadu_si128(act_base.add(m * k + kt * 16).cast()));
                            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, a_bcast), ones));
                            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, a_bcast), ones));
                            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(w2, a_bcast), ones));
                            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(w3, a_bcast), ones));
                        }
                        let raw8 = reduce_8_ymm(a0, a1, a2, a3);
                        _mm256_storeu_si256(out_s32.as_mut_ptr().add(m * n + nt * 16 + f0).cast(), raw8);
                    }
                }
            }
        }
    }
}

/// Exact integer `u8 * s8 -> s32` raw MAC using pure AVX2+FMA (zero saturation across all 16 codes).
///
/// # Safety
/// Caller guarantees AVX2 + FMA.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn fitq2_raw_mac_avx2_s32(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) {
    // SAFETY: feature flags match target_feature attribute.
    unsafe {
        dispatch_code!(view.code_idx, avx2_raw_mac_code, view, a8, out_s32);
    }
}
