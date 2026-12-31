//! neon_fitq2.rs - Vectorized ARMv8.6 FEAT_I8MM (`usmmla` M=1 8-acc zero-spill GEMV, M=2/4 register-only & M>=5 L1D
//! `w_zipped` 6-token x 16-row GEMM) and ARMv8.4 FEAT_DotProd (`sdot` exact fallback) kernels for FITQ 2.0 `FTQ2` slabs
//! across all 16 codes, using pure-NEON `vqtbl1q_u8` / `vqtbl2q_u8` SWAR decoders (zero GP-register crossings, zero
//! lookup tables).

use crate::fitq2::{Fitq2A8, Fitq2View, apply_output_epilogue};
use core::arch::aarch64::*;
use core::arch::asm;

#[inline]
#[target_feature(enable = "i8mm")]
unsafe fn usmmla(mut acc: int32x4_t, w: uint8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: Caller guarantees FEAT_I8MM.
    unsafe {
        asm!(
            "usmmla {acc:v}.4s, {w:v}.16b, {a:v}.16b",
            acc = inout(vreg) acc,
            w = in(vreg) w,
            a = in(vreg) a,
            options(pure, nomem, nostack)
        );
    }
    acc
}

#[inline]
#[target_feature(enable = "i8mm")]
unsafe fn usdot(mut acc: int32x4_t, w: uint8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: Caller guarantees FEAT_I8MM.
    unsafe {
        asm!(
            "usdot {acc:v}.4s, {w:v}.16b, {a:v}.16b",
            acc = inout(vreg) acc,
            w = in(vreg) w,
            a = in(vreg) a,
            options(pure, nomem, nostack)
        );
    }
    acc
}

#[inline]
fn m1_use_legacy_usmmla() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| {
        std::env::var("MISFIT_FITQ2_M1_LEGACY")
            .or_else(|_| std::env::var(concat!("TORC_", "FITQ2_M1_LEGACY")))
            .is_ok_and(|v| v != "0" && !v.is_empty())
    })
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: Caller guarantees FEAT_DotProd.
    unsafe {
        asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack)
        );
    }
    acc
}

#[inline(always)]
unsafe fn prfm_pldl1keep(p: *const u8) {
    // SAFETY: software prefetch is a non-faulting hint.
    unsafe {
        asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags));
    }
}

#[inline(always)]
unsafe fn prefetch_tile(tw: *const u32, kt: usize, kt_total: usize, words: usize) {
    if kt + 2 < kt_total {
        // SAFETY: hint only.
        unsafe {
            let pf = tw.add(2 * words) as *const u8;
            prfm_pldl1keep(pf);
            if words * 4 > 64 {
                prfm_pldl1keep(pf.add(64));
            }
            if words * 4 > 128 {
                prfm_pldl1keep(pf.add(128));
            }
            if words * 4 > 192 {
                prfm_pldl1keep(pf.add(192));
            }
        }
    }
}

/// Fast NEON butterfly Walsh-Hadamard transform (power-of-two `b >= 4`).
///
/// # Safety
/// Caller guarantees `dotprod` (standard ARM64 NEON) and `x.len() >= b`, `b` power of two `>= 4`.
#[target_feature(enable = "dotprod")]
pub unsafe fn hadamard_neon_f32(x: &mut [f32], b: usize) {
    // SAFETY: NEON intrinsics on checked slice.
    unsafe {
        let s1 = vld1q_f32([1.0f32, -1.0, 1.0, -1.0].as_ptr());
        let ptr = x.as_mut_ptr();
        let mut i = 0;
        while i < b {
            let v = vld1q_f32(ptr.add(i));
            let p0 = vtrn1q_f32(v, v);
            let p1 = vtrn2q_f32(v, v);
            let t1 = vfmaq_f32(p0, p1, s1);
            let lo = vget_low_f32(t1);
            let hi = vget_high_f32(t1);
            vst1q_f32(ptr.add(i), vcombine_f32(vadd_f32(lo, hi), vsub_f32(lo, hi)));
            i += 4;
        }
        let mut h = 4;
        while h < b {
            let step = h << 1;
            let mut base = 0;
            while base < b {
                let mut j = base;
                while j < base + h {
                    let u = vld1q_f32(ptr.add(j));
                    let v = vld1q_f32(ptr.add(j + h));
                    vst1q_f32(ptr.add(j), vaddq_f32(u, v));
                    vst1q_f32(ptr.add(j + h), vsubq_f32(u, v));
                    j += 4;
                }
                base += step;
            }
            h = step;
        }
        let vscale = vdupq_n_f32(1.0f32 / (b as f32).sqrt());
        let mut i = 0;
        while i < b {
            vst1q_f32(ptr.add(i), vmulq_f32(vld1q_f32(ptr.add(i)), vscale));
            i += 4;
        }
    }
}

/// Quantizes one rotated block (`b % 16 == 0`) to symmetric `i8 [-127, 127]` returning `(sx, sum_a)`.
///
/// # Safety
/// Caller guarantees NEON/`dotprod` and `x_rot.len() == out_q8.len()`, multiple of 16.
#[target_feature(enable = "dotprod")]
pub unsafe fn quantize_block_neon_a8(x_rot: &[f32], out_q8: &mut [i8]) -> (f32, i32) {
    let b = x_rot.len();
    // SAFETY: bounds checked by `b`.
    unsafe {
        let xp = x_rot.as_ptr();
        let qp = out_q8.as_mut_ptr();
        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i < b {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xp.add(i))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xp.add(i + 4))));
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(xp.add(i + 8))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(xp.add(i + 12))));
            i += 16;
        }
        let amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        if amax == 0.0 {
            out_q8.fill(0);
            return (0.0, 0);
        }
        let sx = amax / 127.0;
        let vinv = vdupq_n_f32(127.0 / amax);
        let vmin = vdupq_n_s32(-127);
        let vmax = vdupq_n_s32(127);
        let mut sum = 0i32;
        let mut i = 0;
        while i < b {
            let q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(i)), vinv)), vmin), vmax);
            let q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(i + 4)), vinv)), vmin), vmax);
            let q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(i + 8)), vinv)), vmin), vmax);
            let q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xp.add(i + 12)), vinv)), vmin), vmax);
            let b0123 = vcombine_s8(
                vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3))),
            );
            vst1q_s8(qp.add(i), b0123);
            sum += vaddlvq_s8(b0123) as i32;
            i += 16;
        }
        (sx, sum)
    }
}

/// Packs one `kb` block of linear `[m, k]` int8 activations into contiguous 2x8 USMMLA micro-tiles
/// `[n_blk, m_pairs, b/8, 16]` via NEON zip.
///
/// # Safety
/// Caller guarantees NEON/`dotprod`, `b % 16 == 0`, and slice dimensions match `m * k` / `m_pairs * b * 2`.
#[target_feature(enable = "dotprod")]
pub unsafe fn pack_mm2x8_block_neon(
    q8_linear: &[i8],
    dst_kb: &mut [i8],
    kb: usize,
    m: usize,
    k: usize,
    b: usize,
    m_pairs: usize,
) {
    let k8_per_blk = b / 8;
    let k_base = kb * b;
    // SAFETY: bounds checked by caller.
    unsafe {
        let src_base = q8_linear.as_ptr();
        let dst_base = dst_kb.as_mut_ptr();
        let zero = vdupq_n_s64(0);
        for mp in 0..m_pairs {
            let m0 = 2 * mp;
            let m1 = 2 * mp + 1;
            let row0 = src_base.add(m0 * k + k_base);
            let row1 = if m1 < m { src_base.add(m1 * k + k_base) } else { core::ptr::null() };
            let dst_mp = dst_base.add(mp * b * 2);
            let mut sub = 0;
            while sub < k8_per_blk {
                let k_off = sub * 8;
                let v0 = vreinterpretq_s64_s8(vld1q_s8(row0.add(k_off)));
                let v1 = if !row1.is_null() {
                    vreinterpretq_s64_s8(vld1q_s8(row1.add(k_off)))
                } else {
                    zero
                };
                vst1q_s8(dst_mp.add(sub * 16), vreinterpretq_s8_s64(vzip1q_s64(v0, v1)));
                vst1q_s8(dst_mp.add((sub + 1) * 16), vreinterpretq_s8_s64(vzip2q_s64(v0, v1)));
                sub += 2;
            }
        }
    }
}

/// Packs linear `[m, k]` int8 activations into contiguous 2x8 USMMLA micro-tiles `[n_blk, m_pairs, b/8, 16]` via NEON zip.
///
/// # Safety
/// Caller guarantees NEON/`dotprod`, `b % 16 == 0`, and slice dimensions match `m * k` / `n_blk * m_pairs * b * 2`.
#[target_feature(enable = "dotprod")]
pub unsafe fn pack_mm2x8_neon(
    q8_linear: &[i8],
    q8_mm2x8: &mut [i8],
    m: usize,
    k: usize,
    b: usize,
    n_blk: usize,
    m_pairs: usize,
) {
    let kb_bytes = m_pairs * b * 2;
    for kb in 0..n_blk {
        // SAFETY: disjoint contiguous `kb` slice of size `m_pairs * b * 2`.
        unsafe {
            pack_mm2x8_block_neon(q8_linear, &mut q8_mm2x8[kb * kb_bytes..(kb + 1) * kb_bytes], kb, m, k, b, m_pairs);
        }
    }
}

// =================================================================================================
// Compile-time NEON 128-bit SWAR shuffle/shift tables (all 16 codes, zero runtime init)
// =================================================================================================

#[repr(align(16))]
struct A16<T>(T);

#[repr(align(16))]
struct WZipped([[[[u8; 16]; 8]; 2]; 8]);

#[repr(align(16))]
struct WPlain([[[u8; 16]; 16]; 8]);

const K_FITQ_K0_MUL: A16<[u32; 4]> = A16([0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423]);
const K_FITQ_K1_MUL: A16<[u32; 4]> = A16([0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37]);

const K_FQ2_TBL0: A16<[u8; 16]> = A16([7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7]);
const K_FQ2_TBL4: A16<[u8; 16]> = A16([11, 4, 5, 6, 10, 11, 4, 5, 9, 10, 11, 4, 8, 9, 10, 11]);
const K_FQ2_TBL8: A16<[u8; 16]> = A16([15, 8, 9, 10, 14, 15, 8, 9, 13, 14, 15, 8, 12, 13, 14, 15]);

const K_SHL2460: A16<[i32; 4]> = A16([2, 4, 6, 0]);
const K_SHR2460: A16<[i32; 4]> = A16([-6, -4, -2, 0]);
const K_SHL4040: A16<[i32; 4]> = A16([4, 0, 4, 0]);
const K_SHR4040: A16<[i32; 4]> = A16([-4, 0, -4, 0]);
const K_SHL7654: A16<[i32; 4]> = A16([7, 6, 5, 4]);
const K_SHR7654: A16<[i32; 4]> = A16([-1, -2, -3, -4]);
const K_SHL3210: A16<[i32; 4]> = A16([3, 2, 1, 0]);
const K_SHR3210: A16<[i32; 4]> = A16([-5, -6, -7, 0]);

const K_FQ3_FINE_SHR0: A16<[i32; 4]> = A16([3, 2, 1, 0]);
const K_FQ3_FINE_SHR1: A16<[i32; 4]> = A16([-1, -2, -3, -4]);
const K_FQ5P5_SHR: A16<[i32; 4]> = A16([-2, -4, -6, -8]);
const K_FINE3_EV_SHR: A16<[i32; 4]> = A16([0, -3, 0, -3]);
const K_FINE3_ODD_SHR_A: A16<[i32; 4]> = A16([0, -3, -6, -7]);
const K_FINE3_ODD_MASK_A: A16<[u32; 4]> = A16([0x0707_0707, 0x0707_0707, 0x0303_0303, 0x0101_0101]);
const K_FINE3_ODD_SHR_B: A16<[i32; 4]> = A16([0, 0, -4, -5]);
const K_FINE3_ODD_MASK_B: A16<[u32; 4]> = A16([0x0000_0000, 0x0000_0000, 0x0404_0404, 0x0606_0606]);
const K_FQ5_EV_TBL_IDX: A16<[u8; 16]> = A16([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7]);
const K_FQ5_ODA_TBL_IDX: A16<[u8; 16]> = A16([8, 9, 10, 11, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6, 7]);
const K_FQ5_ODB_TBL_IDX: A16<[u8; 16]> =
    A16([0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 4, 5, 6, 7, 8, 9, 10, 11]);

const K_FQ1P25_WIN_BASE: [usize; 8] = [32, 0, 0, 4, 12, 16, 20, 24];
const K_FQ1P5_WIN_BASE: [usize; 8] = [40, 0, 4, 8, 16, 20, 28, 32];
const K_FQ1P75_WIN_BASE: [usize; 16] = [44, 0, 0, 0, 4, 8, 12, 12, 16, 20, 24, 28, 32, 36, 40, 40];
const K_FQ2P5_WIN_BASE: [usize; 16] = [76, 0, 0, 12, 16, 16, 24, 32, 32, 40, 40, 48, 56, 56, 64, 72];
const K_FQ3P5_WIN_BASE: [usize; 16] = [36, 0, 0, 0, 0, 4, 8, 12, 12, 16, 20, 24, 24, 28, 32, 36];

#[repr(align(16))]
struct SlidingWinTbls<const N: usize> {
    hi: [[u8; 16]; N],
    lo: [[u8; 16]; N],
}

const fn make_sliding_win_tbls<const WORDS: usize, const KS: usize, const N: usize>(
    bases: [usize; N],
) -> SlidingWinTbls<N> {
    let mut hi = [[0u8; 16]; N];
    let mut lo = [[0u8; 16]; N];
    let total_bits = 32 * WORDS;
    let n_bytes = 4 * WORDS;
    let mut g = 0;
    while g < N {
        let base = bases[g];
        let mut i = 0;
        while i < 4 {
            let t = 4 * g + i;
            let e = (t + 1) * KS;
            let b = (e + total_bits - 32) % total_bits;
            let i0 = b >> 5;
            let i1 = (i0 + 1) % WORDS;
            let r = b & 31;
            let rb = r >> 3;
            let rbit = r & 7;
            let bb = [
                4 * i0 + 3,
                4 * i0 + 2,
                4 * i0 + 1,
                4 * i0,
                4 * i1 + 3,
                4 * i1 + 2,
                4 * i1 + 1,
                4 * i1,
            ];
            let hi0 = (bb[rb + 3] + n_bytes - base) % n_bytes;
            let hi1 = (bb[rb + 2] + n_bytes - base) % n_bytes;
            let hi2 = (bb[rb + 1] + n_bytes - base) % n_bytes;
            let hi3 = (bb[rb] + n_bytes - base) % n_bytes;
            let lo0 = if rbit == 0 { 0xFF } else { (bb[rb + 4] + n_bytes - base) % n_bytes };
            assert!(hi0 < 16 && hi1 < 16 && hi2 < 16 && hi3 < 16 && (lo0 == 0xFF || lo0 < 16));
            hi[g][4 * i] = hi0 as u8;
            hi[g][4 * i + 1] = hi1 as u8;
            hi[g][4 * i + 2] = hi2 as u8;
            hi[g][4 * i + 3] = hi3 as u8;
            lo[g][4 * i] = lo0 as u8;
            lo[g][4 * i + 1] = 0xFF;
            lo[g][4 * i + 2] = 0xFF;
            lo[g][4 * i + 3] = 0xFF;
            i += 1;
        }
        g += 1;
    }
    SlidingWinTbls { hi, lo }
}

const fn make_byte_trellis_tbls<const WORDS: usize, const KS: usize, const N: usize>() -> [[u8; 16]; N] {
    let mut out = [[0u8; 16]; N];
    let total_bits = 32 * WORDS;
    let mut g = 0;
    while g < N {
        let mut i = 0;
        while i < 4 {
            let t = 4 * g + i;
            let e = (t + 1) * KS;
            let b = (e + total_bits - 32) % total_bits;
            let i0 = b >> 5;
            let i1 = (i0 + 1) % WORDS;
            let rb = (b & 31) >> 3;
            let bb = [
                (4 * i0 + 3) as u8,
                (4 * i0 + 2) as u8,
                (4 * i0 + 1) as u8,
                (4 * i0) as u8,
                (4 * i1 + 3) as u8,
                (4 * i1 + 2) as u8,
                (4 * i1 + 1) as u8,
                (4 * i1) as u8,
            ];
            out[g][4 * i] = bb[rb + 3];
            out[g][4 * i + 1] = bb[rb + 2];
            out[g][4 * i + 2] = bb[rb + 1];
            out[g][4 * i + 3] = bb[rb];
            i += 1;
        }
        g += 1;
    }
    out
}

#[repr(align(16))]
struct Fq0p75Tbls {
    hi: [[u8; 16]; 4],
    lo: [[u8; 16]; 4],
    shl: [[i32; 4]; 4],
    shr: [[i32; 4]; 4],
}

const fn make_fq0p75_tbls() -> Fq0p75Tbls {
    let mut hi = [[0u8; 16]; 4];
    let mut lo = [[0u8; 16]; 4];
    let mut shl = [[0i32; 4]; 4];
    let mut shr = [[0i32; 4]; 4];
    let mut g = 0;
    while g < 4 {
        let mut i = 0;
        while i < 4 {
            let f = 4 * g + i;
            let e = (f + 1) * 12;
            let b = (e + 192 - 32) % 192;
            let i0 = b >> 5;
            let i1 = (i0 + 1) % 6;
            let r = b & 31;
            let mut k = 0;
            while k < 4 {
                hi[g][4 * i + k] = (4 * i0 + k) as u8;
                lo[g][4 * i + k] = if r == 0 { 0xFF } else { (4 * i1 + k) as u8 };
                k += 1;
            }
            shl[g][i] = r as i32;
            shr[g][i] = if r == 0 { 0 } else { r as i32 - 32 };
            i += 1;
        }
        g += 1;
    }
    Fq0p75Tbls { hi, lo, shl, shr }
}

const fn make_fq3p5_win_tbls() -> [[u8; 16]; 16] {
    let mut out = [[0u8; 16]; 16];
    let n_bytes = 48usize;
    let mut f = 0;
    while f < 16 {
        let base = K_FQ3P5_WIN_BASE[f];
        let mut i = 0;
        while i < 4 {
            let t = 4 * f + i;
            let e = (t + 1) * 6;
            let b = (e + 384 - 32) % 384;
            let i0 = b >> 5;
            let i1 = (i0 + 1) % 12;
            let rb = (b & 31) >> 3;
            let bb = [
                4 * i0 + 3,
                4 * i0 + 2,
                4 * i0 + 1,
                4 * i0,
                4 * i1 + 3,
                4 * i1 + 2,
                4 * i1 + 1,
                4 * i1,
            ];
            let mut k = 0;
            while k < 4 {
                let rel = (bb[rb + 4 - k] + n_bytes - base) % n_bytes;
                assert!(rel < 16);
                out[f][4 * i + k] = rel as u8;
                k += 1;
            }
            i += 1;
        }
        f += 1;
    }
    out
}

const K_FQ0P5_TBL: A16<[[u8; 16]; 4]> = A16(make_byte_trellis_tbls::<4, 8, 4>());
const K_FQ0P75_TBLS: Fq0p75Tbls = make_fq0p75_tbls();
const K_FQ1_TBL: A16<[[u8; 16]; 8]> = A16(make_byte_trellis_tbls::<8, 8, 8>());
const K_FQ1P25_WIN: SlidingWinTbls<8> = make_sliding_win_tbls::<10, 10, 8>(K_FQ1P25_WIN_BASE);
const K_FQ1P5_WIN: SlidingWinTbls<8> = make_sliding_win_tbls::<12, 12, 8>(K_FQ1P5_WIN_BASE);
const K_FQ1P75_WIN: SlidingWinTbls<16> = make_sliding_win_tbls::<14, 7, 16>(K_FQ1P75_WIN_BASE);
const K_FQ2P5_WIN: SlidingWinTbls<16> = make_sliding_win_tbls::<20, 10, 16>(K_FQ2P5_WIN_BASE);
const K_FQ3P5_WIN: A16<[[u8; 16]; 16]> = A16(make_fq3p5_win_tbls());

const fn tile_words_of(code_idx: usize) -> usize {
    match code_idx {
        0 => 4,
        1 => 6,
        2 => 8,
        3 => 10,
        4 => 12,
        5 => 14,
        6 => 16,
        7 => 20,
        8 => 24,
        9 => 28,
        10 => 32,
        11 => 36,
        12 => 40,
        13 => 44,
        14 => 48,
        _ => 64,
    }
}

#[inline(always)]
const fn needs_tail_guard(code_idx: usize) -> bool {
    code_idx == 1
}

// =================================================================================================
// Pure-NEON SWAR tile decode primitives
// =================================================================================================

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn unpack_trellis_v16_4rows(s: uint32x4_t) -> (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) {
    let v03 = vdupq_n_u8(0x03);
    let s_u8 = vreinterpretq_u8_u32(s);
    let w0 = vreinterpretq_u32_u8(vandq_u8(s_u8, v03));
    let w1 = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8::<2>(s_u8), v03));
    let w2 = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8::<4>(s_u8), v03));
    let w3 = vreinterpretq_u32_u8(vshrq_n_u8::<6>(s_u8));

    let t01_lo = vreinterpretq_u64_u32(vtrn1q_u32(w0, w1));
    let t01_hi = vreinterpretq_u64_u32(vtrn2q_u32(w0, w1));
    let t23_lo = vreinterpretq_u64_u32(vtrn1q_u32(w2, w3));
    let t23_hi = vreinterpretq_u64_u32(vtrn2q_u32(w2, w3));

    (
        vreinterpretq_u8_u64(vzip1q_u64(t01_lo, t23_lo)),
        vreinterpretq_u8_u64(vzip1q_u64(t01_hi, t23_hi)),
        vreinterpretq_u8_u64(vzip2q_u64(t01_lo, t23_lo)),
        vreinterpretq_u8_u64(vzip2q_u64(t01_hi, t23_hi)),
    )
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_pair_v8_win(
    win: uint8x16_t,
    hi_tbl: &[u8; 16],
    lo_tbl: &[u8; 16],
    shl: int32x4_t,
    shr: int32x4_t,
    vk0: uint32x4_t,
    vk1: uint32x4_t,
    v0f: uint8x16_t,
) -> (uint8x16_t, uint8x16_t) {
    // SAFETY: 16-byte static tables.
    unsafe {
        let hi = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(hi_tbl.as_ptr())));
        let lo = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(lo_tbl.as_ptr())));
        let vx = vorrq_u32(vshlq_u32(hi, shl), vshlq_u32(lo, shr));
        let a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
        let b8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk1));
        let a_s = vreinterpretq_u32_u8(vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8::<4>(a8)));
        let b_s = vreinterpretq_u32_u8(vaddq_u8(vandq_u8(b8, v0f), vshrq_n_u8::<4>(b8)));
        (vreinterpretq_u8_u32(vzip1q_u32(a_s, b_s)), vreinterpretq_u8_u32(vzip2q_u32(a_s, b_s)))
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_row_fq1p75_win(
    win: uint8x16_t,
    f: usize,
    shl: int32x4_t,
    shr: int32x4_t,
    vk0: uint32x4_t,
    v0f: uint8x16_t,
) -> uint8x16_t {
    unsafe {
        let hi = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(K_FQ1P75_WIN.hi[f].as_ptr())));
        let lo = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(K_FQ1P75_WIN.lo[f].as_ptr())));
        let vx = vorrq_u32(vshlq_u32(hi, shl), vshlq_u32(lo, shr));
        let a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
        vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8::<4>(a8))
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_row_fq2p5_win(
    win: uint8x16_t,
    f: usize,
    shl: int32x4_t,
    shr: int32x4_t,
    vk0: uint32x4_t,
    vk1: uint32x4_t,
    v0f: uint8x16_t,
) -> uint8x16_t {
    unsafe {
        let hi = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(K_FQ2P5_WIN.hi[f].as_ptr())));
        let lo = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(K_FQ2P5_WIN.lo[f].as_ptr())));
        let vx = vorrq_u32(vshlq_u32(hi, shl), vshlq_u32(lo, shr));
        let a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
        let b8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk1));
        let c = vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8::<4>(a8));
        vaddq_u8(c, vandq_u8(b8, v0f))
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_coarse2(vx: uint32x4_t, vk0: uint32x4_t, v0f: uint8x16_t) -> uint8x16_t {
    let a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8::<4>(a8))
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_coarse3(vx: uint32x4_t, vk0: uint32x4_t, vk1: uint32x4_t, v0f: uint8x16_t) -> uint8x16_t {
    let a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    let b8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk1));
    vaddq_u8(vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8::<4>(a8)), vandq_u8(b8, v0f))
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_coarse4(vx: uint32x4_t, vk0: uint32x4_t, vk1: uint32x4_t, v0f: uint8x16_t) -> uint8x16_t {
    let a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
    let b8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk1));
    let ca = vaddq_u8(vandq_u8(a8, v0f), vshrq_n_u8::<4>(a8));
    let cb = vaddq_u8(vandq_u8(b8, v0f), vshrq_n_u8::<4>(b8));
    vaddq_u8(ca, cb)
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_fq2_pair01(c_ptr: *const u8, g: usize, c_prev: &mut uint8x16_t) -> (uint32x4_t, uint32x4_t) {
    unsafe {
        let c_curr = vld1q_u8(c_ptr.add(16 * g));
        if g == 0 {
            *c_prev = vld1q_u8(c_ptr.add(48));
        }
        let t0 = vld1q_u8(K_FQ2_TBL0.0.as_ptr());
        let vx0 = vreinterpretq_u32_u8(vqtbl1q_u8(vextq_u8::<12>(*c_prev, c_curr), t0));
        *c_prev = c_curr;
        let vx1 = vreinterpretq_u32_u8(vqtbl1q_u8(*c_prev, t0));
        (vx0, vx1)
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_fq2_pair23(c_curr: uint8x16_t) -> (uint32x4_t, uint32x4_t) {
    unsafe {
        (
            vreinterpretq_u32_u8(vqtbl1q_u8(c_curr, vld1q_u8(K_FQ2_TBL4.0.as_ptr()))),
            vreinterpretq_u32_u8(vqtbl1q_u8(c_curr, vld1q_u8(K_FQ2_TBL8.0.as_ptr()))),
        )
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_fine2_quad_x4(v_wf: uint8x16_t) -> [uint8x16_t; 4] {
    let v0c = vdupq_n_u8(0x0C);
    let p0 = vreinterpretq_u32_u8(vandq_u8(vshlq_n_u8::<2>(v_wf), v0c));
    let p1 = vreinterpretq_u32_u8(vandq_u8(v_wf, v0c));
    let p2 = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8::<2>(v_wf), v0c));
    let p3 = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8::<4>(v_wf), v0c));

    let t01_lo = vreinterpretq_u64_u32(vtrn1q_u32(p0, p1));
    let t01_hi = vreinterpretq_u64_u32(vtrn2q_u32(p0, p1));
    let t23_lo = vreinterpretq_u64_u32(vtrn1q_u32(p2, p3));
    let t23_hi = vreinterpretq_u64_u32(vtrn2q_u32(p2, p3));

    [
        vreinterpretq_u8_u64(vzip1q_u64(t01_lo, t23_lo)),
        vreinterpretq_u8_u64(vzip1q_u64(t01_hi, t23_hi)),
        vreinterpretq_u8_u64(vzip2q_u64(t01_lo, t23_lo)),
        vreinterpretq_u8_u64(vzip2q_u64(t01_hi, t23_hi)),
    ]
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_fine4_pair_x4(v_wf: uint8x16_t) -> (uint8x16_t, uint8x16_t) {
    let v3c = vdupq_n_u8(0x3C);
    let lo_x4 = vreinterpretq_u32_u8(vandq_u8(vshlq_n_u8::<2>(v_wf), v3c));
    let hi_x4 = vreinterpretq_u32_u8(vandq_u8(vshrq_n_u8::<2>(v_wf), v3c));
    (vreinterpretq_u8_u32(vzip1q_u32(lo_x4, hi_x4)), vreinterpretq_u8_u32(vzip2q_u32(lo_x4, hi_x4)))
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_fq5_fine_ev(u012: uint8x16_t, c0: uint8x16_t) -> uint8x16_t {
    unsafe {
        let ev_in = vreinterpretq_u32_u8(vqtbl1q_u8(u012, vld1q_u8(K_FQ5_EV_TBL_IDX.0.as_ptr())));
        let fv0 = vandq_u8(
            vreinterpretq_u8_u32(vshlq_u32(ev_in, vld1q_s32(K_FINE3_EV_SHR.0.as_ptr()))),
            vdupq_n_u8(0x07),
        );
        let fv0_x7 = vsubq_u8(vshlq_n_u8::<3>(fv0), fv0);
        vaddq_u8(vshlq_n_u8::<2>(c0), fv0_x7)
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_fq5_fine_od(u012: uint8x16_t, c1: uint8x16_t) -> uint8x16_t {
    unsafe {
        let od_a_in = vreinterpretq_u32_u8(vqtbl1q_u8(u012, vld1q_u8(K_FQ5_ODA_TBL_IDX.0.as_ptr())));
        let pa = vandq_u32(
            vshlq_u32(od_a_in, vld1q_s32(K_FINE3_ODD_SHR_A.0.as_ptr())),
            vld1q_u32(K_FINE3_ODD_MASK_A.0.as_ptr()),
        );
        let od_b_in = vreinterpretq_u32_u8(vqtbl1q_u8(u012, vld1q_u8(K_FQ5_ODB_TBL_IDX.0.as_ptr())));
        let pb = vandq_u32(
            vshlq_u32(od_b_in, vld1q_s32(K_FINE3_ODD_SHR_B.0.as_ptr())),
            vld1q_u32(K_FINE3_ODD_MASK_B.0.as_ptr()),
        );
        let fv1 = vreinterpretq_u8_u32(vorrq_u32(pa, pb));
        let fv1_x7 = vsubq_u8(vshlq_n_u8::<3>(fv1), fv1);
        vaddq_u8(vshlq_n_u8::<2>(c1), fv1_x7)
    }
}

#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn decode_tile_pairs_neon<const CODE_IDX: usize, const CHECK_LAST: bool>(
    tw: *const u32,
    vk0: uint32x4_t,
    vk1: uint32x4_t,
    v0f: uint8x16_t,
    mut f: impl FnMut(usize, uint8x16_t, uint8x16_t),
) {
    // SAFETY: Caller guarantees `tw` points to a full tile (and `CHECK_LAST` guards `fq0p75`'s final 24-byte tile).
    unsafe {
        let cp = tw as *const u8;
        match CODE_IDX {
            0 => {
                // fq0p5 (4 words = 16 B)
                let tile1 = vld1q_u8(cp);
                for g in 0..4 {
                    let vx = vreinterpretq_u32_u8(vqtbl1q_u8(tile1, vld1q_u8(K_FQ0P5_TBL.0[g].as_ptr())));
                    let (r0, r1, r2, r3) = unpack_trellis_v16_4rows(vmulq_u32(vx, vk0));
                    f(2 * g, r0, r1);
                    f(2 * g + 1, r2, r3);
                }
            }
            1 => {
                // fq0p75 (6 words = 24 B; stack-pad last tile to 32 B)
                let mut last32 = [0u8; 32];
                let safe_tp = if CHECK_LAST {
                    core::ptr::copy_nonoverlapping(cp, last32.as_mut_ptr(), 24);
                    last32.as_ptr()
                } else {
                    cp
                };
                let tile2 = uint8x16x2_t(vld1q_u8(safe_tp), vld1q_u8(safe_tp.add(16)));
                let v55 = vdupq_n_u32(0x5555_5555);
                for g in 0..4 {
                    let hi = vreinterpretq_u32_u8(vqtbl2q_u8(tile2, vld1q_u8(K_FQ0P75_TBLS.hi[g].as_ptr())));
                    let lo = vreinterpretq_u32_u8(vqtbl2q_u8(tile2, vld1q_u8(K_FQ0P75_TBLS.lo[g].as_ptr())));
                    let vx = vorrq_u32(
                        vshlq_u32(hi, vld1q_s32(K_FQ0P75_TBLS.shl[g].as_ptr())),
                        vshlq_u32(lo, vld1q_s32(K_FQ0P75_TBLS.shr[g].as_ptr())),
                    );
                    let a = vmulq_u32(vx, vk0);
                    let s = vsubq_u32(a, vandq_u32(vshrq_n_u32::<1>(a), v55));
                    let (r0, r1, r2, r3) = unpack_trellis_v16_4rows(s);
                    f(2 * g, r0, r1);
                    f(2 * g + 1, r2, r3);
                }
            }
            2 => {
                // fq1 (8 words = 32 B)
                let tile2 = uint8x16x2_t(vld1q_u8(cp), vld1q_u8(cp.add(16)));
                for rp in 0..8 {
                    let vx = vreinterpretq_u32_u8(vqtbl2q_u8(tile2, vld1q_u8(K_FQ1_TBL.0[rp].as_ptr())));
                    let a8 = vreinterpretq_u8_u32(vmulq_u32(vx, vk0));
                    let lo = vreinterpretq_u32_u8(vandq_u8(a8, v0f));
                    let hi = vreinterpretq_u32_u8(vshrq_n_u8::<4>(a8));
                    let t1 = vreinterpretq_u64_u32(vtrn1q_u32(lo, hi));
                    let t2 = vreinterpretq_u64_u32(vtrn2q_u32(lo, hi));
                    f(rp, vreinterpretq_u8_u64(vzip1q_u64(t1, t2)), vreinterpretq_u8_u64(vzip2q_u64(t1, t2)));
                }
            }
            3 => {
                // fq1p25 (10 words = 40 B) — load each 16B window on demand (zero register spill)
                let shl = vld1q_s32(K_SHL2460.0.as_ptr());
                let shr = vld1q_s32(K_SHR2460.0.as_ptr());
                let (r0, r1) = decode_pair_v8_win(
                    vextq_u8::<8>(vld1q_u8(cp.add(24)), vld1q_u8(cp)),
                    &K_FQ1P25_WIN.hi[0],
                    &K_FQ1P25_WIN.lo[0],
                    shl,
                    shr,
                    vk0,
                    vk1,
                    v0f,
                );
                f(0, r0, r1);
                for rp in 1..8 {
                    let (r0, r1) = decode_pair_v8_win(
                        vld1q_u8(cp.add(K_FQ1P25_WIN_BASE[rp])),
                        &K_FQ1P25_WIN.hi[rp],
                        &K_FQ1P25_WIN.lo[rp],
                        shl,
                        shr,
                        vk0,
                        vk1,
                        v0f,
                    );
                    f(rp, r0, r1);
                }
            }
            4 => {
                // fq1p5 (12 words = 48 B) — load each 16B window on demand (zero register spill)
                let shl = vld1q_s32(K_SHL4040.0.as_ptr());
                let shr = vld1q_s32(K_SHR4040.0.as_ptr());
                let (r0, r1) = decode_pair_v8_win(
                    vextq_u8::<8>(vld1q_u8(cp.add(32)), vld1q_u8(cp)),
                    &K_FQ1P5_WIN.hi[0],
                    &K_FQ1P5_WIN.lo[0],
                    shl,
                    shr,
                    vk0,
                    vk1,
                    v0f,
                );
                f(0, r0, r1);
                for rp in 1..8 {
                    let (r0, r1) = decode_pair_v8_win(
                        vld1q_u8(cp.add(K_FQ1P5_WIN_BASE[rp])),
                        &K_FQ1P5_WIN.hi[rp],
                        &K_FQ1P5_WIN.lo[rp],
                        shl,
                        shr,
                        vk0,
                        vk1,
                        v0f,
                    );
                    f(rp, r0, r1);
                }
            }
            5 => {
                // fq1p75 (14 words = 56 B) — load each 16B window on demand (frees 16 Q-regs vs ev_wins/od_wins!)
                let shl_ev = vld1q_s32(K_SHL7654.0.as_ptr());
                let shr_ev = vld1q_s32(K_SHR7654.0.as_ptr());
                let shl_od = vld1q_s32(K_SHL3210.0.as_ptr());
                let shr_od = vld1q_s32(K_SHR3210.0.as_ptr());
                let r0 = decode_row_fq1p75_win(
                    vextq_u8::<4>(vld1q_u8(cp.add(40)), vld1q_u8(cp)),
                    0,
                    shl_ev,
                    shr_ev,
                    vk0,
                    v0f,
                );
                let r1 = decode_row_fq1p75_win(vld1q_u8(cp), 1, shl_od, shr_od, vk0, v0f);
                f(0, r0, r1);
                for rp in 1..8 {
                    let r0 = decode_row_fq1p75_win(
                        vld1q_u8(cp.add(K_FQ1P75_WIN_BASE[2 * rp])),
                        2 * rp,
                        shl_ev,
                        shr_ev,
                        vk0,
                        v0f,
                    );
                    let r1 = decode_row_fq1p75_win(
                        vld1q_u8(cp.add(K_FQ1P75_WIN_BASE[2 * rp + 1])),
                        2 * rp + 1,
                        shl_od,
                        shr_od,
                        vk0,
                        v0f,
                    );
                    f(rp, r0, r1);
                }
            }
            6 => {
                // fq2 (16 words = 64 B)
                let mut c_prev = vdupq_n_u8(0);
                for g in 0..4 {
                    let (vx0, vx1) = decode_fq2_pair01(cp, g, &mut c_prev);
                    f(2 * g, decode_coarse3(vx0, vk0, vk1, v0f), decode_coarse3(vx1, vk0, vk1, v0f));
                    let (vx2, vx3) = decode_fq2_pair23(c_prev);
                    f(2 * g + 1, decode_coarse3(vx2, vk0, vk1, v0f), decode_coarse3(vx3, vk0, vk1, v0f));
                }
            }
            7 => {
                // fq2p5 (20 words = 80 B) — load each 16B window on demand (frees 6 Q-regs)
                let shl = vld1q_s32(K_SHL2460.0.as_ptr());
                let shr = vld1q_s32(K_SHR2460.0.as_ptr());
                f(
                    0,
                    decode_row_fq2p5_win(
                        vextq_u8::<12>(vld1q_u8(cp.add(64)), vld1q_u8(cp)),
                        0,
                        shl,
                        shr,
                        vk0,
                        vk1,
                        v0f,
                    ),
                    decode_row_fq2p5_win(vld1q_u8(cp), 1, shl, shr, vk0, vk1, v0f),
                );
                for rp in 1..7 {
                    f(
                        rp,
                        decode_row_fq2p5_win(
                            vld1q_u8(cp.add(K_FQ2P5_WIN_BASE[2 * rp])),
                            2 * rp,
                            shl,
                            shr,
                            vk0,
                            vk1,
                            v0f,
                        ),
                        decode_row_fq2p5_win(
                            vld1q_u8(cp.add(K_FQ2P5_WIN_BASE[2 * rp + 1])),
                            2 * rp + 1,
                            shl,
                            shr,
                            vk0,
                            vk1,
                            v0f,
                        ),
                    );
                }
                f(
                    7,
                    decode_row_fq2p5_win(vld1q_u8(cp.add(64)), 14, shl, shr, vk0, vk1, v0f),
                    decode_row_fq2p5_win(
                        vextq_u8::<8>(vld1q_u8(cp.add(64)), vld1q_u8(cp)),
                        15,
                        shl,
                        shr,
                        vk0,
                        vk1,
                        v0f,
                    ),
                );
            }
            8 => {
                // fq3 (24 words = 96 B)
                let v_shr0 = vld1q_s32(K_FQ3_FINE_SHR0.0.as_ptr());
                let v_shr1 = vld1q_s32(K_FQ3_FINE_SHR1.0.as_ptr());
                let v08 = vdupq_n_u8(0x08);
                let mut c_prev = vdupq_n_u8(0);
                for g in 0..4 {
                    let vf_vec = vld1q_u32(tw.add(16 + 4 * (g >> 1)));
                    let (vx0, vx1) = decode_fq2_pair01(cp, g, &mut c_prev);
                    let w0 = if g & 1 == 0 {
                        vdupq_laneq_u32::<0>(vf_vec)
                    } else {
                        vdupq_laneq_u32::<2>(vf_vec)
                    };
                    let f0 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(w0, v_shr0)), v08);
                    let f1 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(w0, v_shr1)), v08);
                    f(
                        2 * g,
                        vaddq_u8(decode_coarse2(vx0, vk0, v0f), f0),
                        vaddq_u8(decode_coarse2(vx1, vk0, v0f), f1),
                    );
                    let (vx2, vx3) = decode_fq2_pair23(c_prev);
                    let w1 = if g & 1 == 0 {
                        vdupq_laneq_u32::<1>(vf_vec)
                    } else {
                        vdupq_laneq_u32::<3>(vf_vec)
                    };
                    let f2 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(w1, v_shr0)), v08);
                    let f3 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(w1, v_shr1)), v08);
                    f(
                        2 * g + 1,
                        vaddq_u8(decode_coarse2(vx2, vk0, v0f), f2),
                        vaddq_u8(decode_coarse2(vx3, vk0, v0f), f3),
                    );
                }
            }
            9 => {
                // fq3p5 (28 words = 112 B)
                let v_shr = vld1q_s32(K_FQ5P5_SHR.0.as_ptr());
                let v00ff = vdupq_n_u32(0x00FF_FFFF);
                let c0 = vld1q_u8(cp);
                let c2 = vld1q_u8(cp.add(32));
                let dec_c2 = |fr: usize, win: uint8x16_t| -> uint8x16_t {
                    let u = vreinterpretq_u32_u8(vqtbl1q_u8(win, vld1q_u8(K_FQ3P5_WIN.0[fr].as_ptr())));
                    let vx = vandq_u32(vshlq_u32(u, v_shr), v00ff);
                    decode_coarse2(vx, vk0, v0f)
                };
                let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(48)));
                f(0, vaddq_u8(dec_c2(0, vextq_u8::<4>(c2, c0)), fv[0]), vaddq_u8(dec_c2(1, c0), fv[1]));
                f(1, vaddq_u8(dec_c2(2, c0), fv[2]), vaddq_u8(dec_c2(3, c0), fv[3]));
                let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(64)));
                f(2, vaddq_u8(dec_c2(4, c0), fv[0]), vaddq_u8(dec_c2(5, vld1q_u8(cp.add(4))), fv[1]));
                f(
                    3,
                    vaddq_u8(dec_c2(6, vld1q_u8(cp.add(8))), fv[2]),
                    vaddq_u8(dec_c2(7, vld1q_u8(cp.add(12))), fv[3]),
                );
                let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(80)));
                f(
                    4,
                    vaddq_u8(dec_c2(8, vld1q_u8(cp.add(12))), fv[0]),
                    vaddq_u8(dec_c2(9, vld1q_u8(cp.add(16))), fv[1]),
                );
                f(
                    5,
                    vaddq_u8(dec_c2(10, vld1q_u8(cp.add(20))), fv[2]),
                    vaddq_u8(dec_c2(11, vld1q_u8(cp.add(24))), fv[3]),
                );
                let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(96)));
                f(
                    6,
                    vaddq_u8(dec_c2(12, vld1q_u8(cp.add(24))), fv[0]),
                    vaddq_u8(dec_c2(13, vld1q_u8(cp.add(28))), fv[1]),
                );
                f(7, vaddq_u8(dec_c2(14, c2), fv[2]), vaddq_u8(dec_c2(15, vextq_u8::<4>(c2, c0)), fv[3]));
            }
            10 => {
                // fq4 (32 words = 128 B)
                let mut c_prev = vdupq_n_u8(0);
                for g in 0..4 {
                    let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(64 + 16 * g)));
                    let (vx0, vx1) = decode_fq2_pair01(cp, g, &mut c_prev);
                    f(
                        2 * g,
                        vaddq_u8(decode_coarse3(vx0, vk0, vk1, v0f), fv[0]),
                        vaddq_u8(decode_coarse3(vx1, vk0, vk1, v0f), fv[1]),
                    );
                    let (vx2, vx3) = decode_fq2_pair23(c_prev);
                    f(
                        2 * g + 1,
                        vaddq_u8(decode_coarse3(vx2, vk0, vk1, v0f), fv[2]),
                        vaddq_u8(decode_coarse3(vx3, vk0, vk1, v0f), fv[3]),
                    );
                }
            }
            11 => {
                // fq4p5 (36 words = 144 B) — load each 16B coarse window on demand (frees 6 Q-regs)
                let shl = vld1q_s32(K_SHL2460.0.as_ptr());
                let shr = vld1q_s32(K_SHR2460.0.as_ptr());
                let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(80)));
                f(
                    0,
                    vaddq_u8(
                        decode_row_fq2p5_win(
                            vextq_u8::<12>(vld1q_u8(cp.add(64)), vld1q_u8(cp)),
                            0,
                            shl,
                            shr,
                            vk0,
                            vk1,
                            v0f,
                        ),
                        fv[0],
                    ),
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp), 1, shl, shr, vk0, vk1, v0f), fv[1]),
                );
                f(
                    1,
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp), 2, shl, shr, vk0, vk1, v0f), fv[2]),
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(12)), 3, shl, shr, vk0, vk1, v0f), fv[3]),
                );
                let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(96)));
                f(
                    2,
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(16)), 4, shl, shr, vk0, vk1, v0f), fv[0]),
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(16)), 5, shl, shr, vk0, vk1, v0f), fv[1]),
                );
                f(
                    3,
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(24)), 6, shl, shr, vk0, vk1, v0f), fv[2]),
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(32)), 7, shl, shr, vk0, vk1, v0f), fv[3]),
                );
                let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(112)));
                f(
                    4,
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(32)), 8, shl, shr, vk0, vk1, v0f), fv[0]),
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(40)), 9, shl, shr, vk0, vk1, v0f), fv[1]),
                );
                f(
                    5,
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(40)), 10, shl, shr, vk0, vk1, v0f), fv[2]),
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(48)), 11, shl, shr, vk0, vk1, v0f), fv[3]),
                );
                let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(128)));
                f(
                    6,
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(56)), 12, shl, shr, vk0, vk1, v0f), fv[0]),
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(56)), 13, shl, shr, vk0, vk1, v0f), fv[1]),
                );
                f(
                    7,
                    vaddq_u8(decode_row_fq2p5_win(vld1q_u8(cp.add(64)), 14, shl, shr, vk0, vk1, v0f), fv[2]),
                    vaddq_u8(
                        decode_row_fq2p5_win(
                            vextq_u8::<8>(vld1q_u8(cp.add(64)), vld1q_u8(cp)),
                            15,
                            shl,
                            shr,
                            vk0,
                            vk1,
                            v0f,
                        ),
                        fv[3],
                    ),
                );
            }
            12 => {
                // fq5 (40 words = 160 B; fine section starts at byte 64, ends at byte 160)
                let fp = cp.add(64);
                let mut c_prev = vdupq_n_u8(0);
                for g in 0..4 {
                    let (vx0, vx1) = decode_fq2_pair01(cp, g, &mut c_prev);
                    let u_ev = vld1q_u8(fp.add(12 * (2 * g)));
                    let r0 = decode_fq5_fine_ev(u_ev, decode_coarse3(vx0, vk0, vk1, v0f));
                    let r1 = decode_fq5_fine_od(u_ev, decode_coarse3(vx1, vk0, vk1, v0f));
                    f(2 * g, r0, r1);
                    let (vx2, vx3) = decode_fq2_pair23(c_prev);
                    let u_od = if g == 3 {
                        let t = vld1q_u8(fp.add(80));
                        vextq_u8::<4>(t, t)
                    } else {
                        vld1q_u8(fp.add(12 * (2 * g + 1)))
                    };
                    let r2 = decode_fq5_fine_ev(u_od, decode_coarse3(vx2, vk0, vk1, v0f));
                    let r3 = decode_fq5_fine_od(u_od, decode_coarse3(vx3, vk0, vk1, v0f));
                    f(2 * g + 1, r2, r3);
                }
            }
            13 => {
                // fq5p5 (44 words = 176 B)
                let v_shr = vld1q_s32(K_FQ5P5_SHR.0.as_ptr());
                let v00ff = vdupq_n_u32(0x00FF_FFFF);
                let c0 = vld1q_u8(cp);
                let c2 = vld1q_u8(cp.add(32));
                let get_win = |fr: usize| -> uint8x16_t {
                    if fr == 0 || fr == 15 {
                        vextq_u8::<4>(c2, c0)
                    } else if (1..=4).contains(&fr) {
                        c0
                    } else if fr == 14 {
                        c2
                    } else {
                        vld1q_u8(cp.add(K_FQ3P5_WIN_BASE[fr]))
                    }
                };
                for rp in 0..8 {
                    let ua = vreinterpretq_u32_u8(vqtbl1q_u8(
                        get_win(2 * rp),
                        vld1q_u8(K_FQ3P5_WIN.0[2 * rp].as_ptr()),
                    ));
                    let ub = vreinterpretq_u32_u8(vqtbl1q_u8(
                        get_win(2 * rp + 1),
                        vld1q_u8(K_FQ3P5_WIN.0[2 * rp + 1].as_ptr()),
                    ));
                    let ca = decode_coarse3(vandq_u32(vshlq_u32(ua, v_shr), v00ff), vk0, vk1, v0f);
                    let cb = decode_coarse3(vandq_u32(vshlq_u32(ub, v_shr), v00ff), vk0, vk1, v0f);
                    let c30 = vaddq_u8(ca, vshlq_n_u8::<1>(ca));
                    let c31 = vaddq_u8(cb, vshlq_n_u8::<1>(cb));
                    let (fv0, fv1) = decode_fine4_pair_x4(vld1q_u8(cp.add(48 + 16 * rp)));
                    f(rp, vaddq_u8(c30, fv0), vaddq_u8(c31, fv1));
                }
            }
            14 => {
                // fq6 (48 words = 192 B)
                let mut c_prev = vdupq_n_u8(0);
                for g in 0..4 {
                    let (vx0, vx1) = decode_fq2_pair01(cp, g, &mut c_prev);
                    let c0 = decode_coarse4(vx0, vk0, vk1, v0f);
                    let c1 = decode_coarse4(vx1, vk0, vk1, v0f);
                    let (fv0, fv1) = decode_fine4_pair_x4(vld1q_u8(cp.add(64 + 16 * (2 * g))));
                    f(
                        2 * g,
                        vaddq_u8(vaddq_u8(c0, vshlq_n_u8::<1>(c0)), fv0),
                        vaddq_u8(vaddq_u8(c1, vshlq_n_u8::<1>(c1)), fv1),
                    );
                    let (vx2, vx3) = decode_fq2_pair23(c_prev);
                    let c2 = decode_coarse4(vx2, vk0, vk1, v0f);
                    let c3 = decode_coarse4(vx3, vk0, vk1, v0f);
                    let (fv2, fv3) = decode_fine4_pair_x4(vld1q_u8(cp.add(64 + 16 * (2 * g + 1))));
                    f(
                        2 * g + 1,
                        vaddq_u8(vaddq_u8(c2, vshlq_n_u8::<1>(c2)), fv2),
                        vaddq_u8(vaddq_u8(c3, vshlq_n_u8::<1>(c3)), fv3),
                    );
                }
            }
            _ => {
                // plain8 (64 words = 256 B)
                for rp in 0..8 {
                    let r0 = vld1q_u8(cp.add((2 * rp) * 16));
                    let r1 = vld1q_u8(cp.add((2 * rp + 1) * 16));
                    f(rp, r0, r1);
                }
            }
        }
    }
}

// =================================================================================================
// ARMv8.6 FEAT_I8MM Hardware Kernels (M=1 USDOT, M=2/4/8 register USMMLA, M>=9 L1D w_zipped USMMLA)
// =================================================================================================

#[inline(never)]
#[target_feature(enable = "i8mm,dotprod")]
unsafe fn usdot_m1_code<const CODE_IDX: usize, const RAW: bool>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst_f32: &mut [f32],
    dst_raw: &mut [i32],
    nt_begin: usize,
    nt_end: usize,
) {
    let w_words = tile_words_of(CODE_IDX);
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let c2 = view.centre_x2;
    let half_unit = 0.5f32 * view.unit;
    let tiles_ptr = view.tiles_u32().as_ptr();
    let a_ptr = a8.q8_linear.as_ptr();

    // SAFETY: bounds checked by Fitq2View::parse & Fitq2A8.
    unsafe {
        let vk0 = vld1q_u32(K_FITQ_K0_MUL.0.as_ptr());
        let vk1 = vld1q_u32(K_FITQ_K1_MUL.0.as_ptr());
        let v0f = vdupq_n_u8(0x0F);

        if m1_use_legacy_usmmla() {
            let mut w_zipped = core::mem::MaybeUninit::<WZipped>::uninit();
            let w_zipped = &mut *w_zipped.as_mut_ptr();
            for nt in nt_begin..nt_end {
                let nt_tiles = tiles_ptr.add(nt * kt_total * w_words);
                let is_last_nt = nt + 1 == nt_total;
                let mut facc_s = [0.0f32; 16];
                let mut raw_s = [0i32; 16];

                for kb in 0..n_blk {
                    let kt_base = kb * tiles_per_blk;
                    let hot_subs = if needs_tail_guard(CODE_IDX) && is_last_nt && kb + 1 == n_blk {
                        tiles_per_blk - 1
                    } else {
                        tiles_per_blk
                    };
                    for sub in 0..hot_subs {
                        let kt = kt_base + sub;
                        let tw = nt_tiles.add(kt * w_words);
                        prefetch_tile(tw, kt, kt_total, w_words);
                        decode_tile_pairs_neon::<CODE_IDX, false>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                            let q0 = vreinterpretq_u64_u8(r0);
                            let q1 = vreinterpretq_u64_u8(r1);
                            vst1q_u8(w_zipped.0[sub][0][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(q0, q1)));
                            vst1q_u8(w_zipped.0[sub][1][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(q0, q1)));
                        });
                    }
                    if needs_tail_guard(CODE_IDX) && hot_subs < tiles_per_blk {
                        let sub = tiles_per_blk - 1;
                        let tw = nt_tiles.add((kt_base + sub) * w_words);
                        decode_tile_pairs_neon::<CODE_IDX, true>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                            let q0 = vreinterpretq_u64_u8(r0);
                            let q1 = vreinterpretq_u64_u8(r1);
                            vst1q_u8(w_zipped.0[sub][0][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(q0, q1)));
                            vst1q_u8(w_zipped.0[sub][1][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(q0, q1)));
                        });
                    }
                    let mut acc = [vdupq_n_s32(0); 8];
                    let z8 = vdup_n_s8(0);
                    for sub in 0..tiles_per_blk {
                        let vx = vld1q_s8(a_ptr.add((kt_base + sub) * 16));
                        let vb_h0 = vcombine_s8(vget_low_s8(vx), z8);
                        for rp in 0..8 {
                            let va_h0 = vld1q_u8(w_zipped.0[sub][0][rp].as_ptr());
                            acc[rp] = usmmla(acc[rp], va_h0, vb_h0);
                        }
                        let vb_h1 = vcombine_s8(vget_high_s8(vx), z8);
                        for rp in 0..8 {
                            let va_h1 = vld1q_u8(w_zipped.0[sub][1][rp].as_ptr());
                            acc[rp] = usmmla(acc[rp], va_h1, vb_h1);
                        }
                    }

                    for g in 0..4 {
                        let sum_v = vuzp1q_s32(acc[2 * g], acc[2 * g + 1]);
                        if RAW {
                            let dstp = raw_s.as_mut_ptr().add(4 * g);
                            vst1q_s32(dstp, vaddq_s32(vld1q_s32(dstp), sum_v));
                        } else {
                            let vbias = vdupq_n_s32(c2 * a8.sum_a[kb]);
                            let vsx = vdupq_n_f32(a8.sx[kb]);
                            let diff = vsubq_s32(vshlq_n_s32::<1>(sum_v), vbias);
                            let fp = facc_s.as_mut_ptr().add(4 * g);
                            vst1q_f32(fp, vfmaq_f32(vld1q_f32(fp), vcvtq_f32_s32(diff), vsx));
                        }
                    }
                }

                if RAW {
                    dst_raw[nt * 16..(nt + 1) * 16].copy_from_slice(&raw_s);
                } else {
                    let vhu = vdupq_n_f32(half_unit);
                    let out_ptr = dst_f32.as_mut_ptr().add(nt * 16);
                    let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                    for g in 0..4 {
                        let vsr = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4 * g)));
                        vst1q_f32(out_ptr.add(4 * g), vmulq_f32(vld1q_f32(facc_s.as_ptr().add(4 * g)), vsr));
                    }
                }
            }
            return;
        }

        // Direct FEAT_I8MM `usdot` M=1 path: no row-pair zipping, no half-zeroed USMMLA, 0 inner-loop spills.
        // For `fq2` (6), `fq3` (8), `fq4` (10) (68.5% of Inkling bytes): `g`-outer 4-row-strip keeps ONLY 4 `acc` regs
        // + all `.rodata` constants hoisted in registers (0 stack `acc` traffic, 0 constant reloads, 0 `memset`).
        if CODE_IDX == 6 || CODE_IDX == 8 || CODE_IDX == 10 {
            let t0 = vld1q_u8(K_FQ2_TBL0.0.as_ptr());
            let t4 = vld1q_u8(K_FQ2_TBL4.0.as_ptr());
            let t8 = vld1q_u8(K_FQ2_TBL8.0.as_ptr());
            let v_shr0 = vld1q_s32(K_FQ3_FINE_SHR0.0.as_ptr());
            let v_shr1 = vld1q_s32(K_FQ3_FINE_SHR1.0.as_ptr());
            let v08 = vdupq_n_u8(0x08);
            let vhu = vdupq_n_f32(half_unit);
            for nt in nt_begin..nt_end {
                let nt_tiles = tiles_ptr.add(nt * kt_total * w_words);
                let out_ptr = dst_f32.as_mut_ptr().add(nt * 16);
                let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                for g in 0..4 {
                    let prev_off = ((g + 3) & 3) * 16;
                    let curr_off = g * 16;
                    let mut facc = vdupq_n_f32(0.0);
                    let mut raw_acc = vdupq_n_s32(0);
                    for kb in 0..n_blk {
                        let kt_base = kb * tiles_per_blk;
                        let mut a0 = vdupq_n_s32(0);
                        let mut a1 = vdupq_n_s32(0);
                        let mut a2 = vdupq_n_s32(0);
                        let mut a3 = vdupq_n_s32(0);
                        for sub in 0..tiles_per_blk {
                            let kt = kt_base + sub;
                            let tw = nt_tiles.add(kt * w_words);
                            if g == 0 {
                                prefetch_tile(tw, kt, kt_total, w_words);
                            }
                            let cp = tw as *const u8;
                            let vx = vld1q_s8(a_ptr.add(kt * 16));
                            let c_prev = vld1q_u8(cp.add(prev_off));
                            let c_curr = vld1q_u8(cp.add(curr_off));
                            let x0 = vreinterpretq_u32_u8(vqtbl1q_u8(vextq_u8::<12>(c_prev, c_curr), t0));
                            let x1 = vreinterpretq_u32_u8(vqtbl1q_u8(c_curr, t0));
                            let x2 = vreinterpretq_u32_u8(vqtbl1q_u8(c_curr, t4));
                            let x3 = vreinterpretq_u32_u8(vqtbl1q_u8(c_curr, t8));
                            if CODE_IDX == 6 {
                                a0 = usdot(a0, decode_coarse3(x0, vk0, vk1, v0f), vx);
                                a1 = usdot(a1, decode_coarse3(x1, vk0, vk1, v0f), vx);
                                a2 = usdot(a2, decode_coarse3(x2, vk0, vk1, v0f), vx);
                                a3 = usdot(a3, decode_coarse3(x3, vk0, vk1, v0f), vx);
                            } else if CODE_IDX == 8 {
                                let w0 = vdupq_n_u32(*tw.add(16 + 2 * g));
                                let w1 = vdupq_n_u32(*tw.add(17 + 2 * g));
                                let f0 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(w0, v_shr0)), v08);
                                let f1 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(w0, v_shr1)), v08);
                                let f2 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(w1, v_shr0)), v08);
                                let f3 = vandq_u8(vreinterpretq_u8_u32(vshlq_u32(w1, v_shr1)), v08);
                                a0 = usdot(a0, vaddq_u8(decode_coarse2(x0, vk0, v0f), f0), vx);
                                a1 = usdot(a1, vaddq_u8(decode_coarse2(x1, vk0, v0f), f1), vx);
                                a2 = usdot(a2, vaddq_u8(decode_coarse2(x2, vk0, v0f), f2), vx);
                                a3 = usdot(a3, vaddq_u8(decode_coarse2(x3, vk0, v0f), f3), vx);
                            } else {
                                let fv = decode_fine2_quad_x4(vld1q_u8(cp.add(64 + curr_off)));
                                a0 = usdot(a0, vaddq_u8(decode_coarse3(x0, vk0, vk1, v0f), fv[0]), vx);
                                a1 = usdot(a1, vaddq_u8(decode_coarse3(x1, vk0, vk1, v0f), fv[1]), vx);
                                a2 = usdot(a2, vaddq_u8(decode_coarse3(x2, vk0, vk1, v0f), fv[2]), vx);
                                a3 = usdot(a3, vaddq_u8(decode_coarse3(x3, vk0, vk1, v0f), fv[3]), vx);
                            }
                        }
                        let sum_v = vpaddq_s32(vpaddq_s32(a0, a1), vpaddq_s32(a2, a3));
                        if RAW {
                            raw_acc = vaddq_s32(raw_acc, sum_v);
                        } else {
                            let vbias = vdupq_n_s32(c2 * a8.sum_a[kb]);
                            let vsx = vdupq_n_f32(a8.sx[kb]);
                            let diff = vsubq_s32(vshlq_n_s32::<1>(sum_v), vbias);
                            facc = vfmaq_f32(facc, vcvtq_f32_s32(diff), vsx);
                        }
                    }
                    if RAW {
                        vst1q_s32(dst_raw.as_mut_ptr().add(nt * 16 + 4 * g), raw_acc);
                    } else {
                        let vsr = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4 * g)));
                        vst1q_f32(out_ptr.add(4 * g), vmulq_f32(facc, vsr));
                    }
                }
            }
            return;
        }

        // Direct plain8 zero-copy usdot: skip WPlain stack allocation/memset completely.
        if CODE_IDX == 15 {
            for nt in nt_begin..nt_end {
                let nt_tiles = tiles_ptr.add(nt * kt_total * w_words);
                let mut facc_s = [0.0f32; 16];
                let mut raw_s = [0i32; 16];
                for kb in 0..n_blk {
                    let kt_base = kb * tiles_per_blk;
                    let mut acc = [vdupq_n_s32(0); 16];
                    for sub in 0..tiles_per_blk {
                        let kt = kt_base + sub;
                        let tw = nt_tiles.add(kt * w_words);
                        if kt + 2 < kt_total {
                            let pf = nt_tiles.add((kt + 2) * w_words) as *const u8;
                            core::arch::asm!(
                                "prfm pldl1keep, [{p0}]",
                                "prfm pldl1keep, [{p0}, #64]",
                                "prfm pldl1keep, [{p0}, #128]",
                                "prfm pldl1keep, [{p0}, #192]",
                                p0 = in(reg) pf,
                                options(nostack, readonly, preserves_flags)
                            );
                        }
                        let tw_u8 = tw as *const u8;
                        let vx = vld1q_s8(a_ptr.add(kt * 16));
                        for r in 0..16 {
                            let vw = vld1q_u8(tw_u8.add(r * 16));
                            acc[r] = usdot(acc[r], vw, vx);
                        }
                    }
                    for g in 0..4 {
                        let p01 = vpaddq_s32(acc[4 * g], acc[4 * g + 1]);
                        let p23 = vpaddq_s32(acc[4 * g + 2], acc[4 * g + 3]);
                        let sum_v = vpaddq_s32(p01, p23);
                        if RAW {
                            let dstp = raw_s.as_mut_ptr().add(4 * g);
                            vst1q_s32(dstp, vaddq_s32(vld1q_s32(dstp), sum_v));
                        } else {
                            let vbias = vdupq_n_s32(c2 * a8.sum_a[kb]);
                            let vsx = vdupq_n_f32(a8.sx[kb]);
                            let diff = vsubq_s32(vshlq_n_s32::<1>(sum_v), vbias);
                            let fp = facc_s.as_mut_ptr().add(4 * g);
                            vst1q_f32(fp, vfmaq_f32(vld1q_f32(fp), vcvtq_f32_s32(diff), vsx));
                        }
                    }
                }
                if RAW {
                    dst_raw[nt * 16..(nt + 1) * 16].copy_from_slice(&raw_s);
                } else {
                    let vhu = vdupq_n_f32(half_unit);
                    let out_ptr = dst_f32.as_mut_ptr().add(nt * 16);
                    let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                    for g in 0..4 {
                        let vsr = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4 * g)));
                        vst1q_f32(out_ptr.add(4 * g), vmulq_f32(vld1q_f32(facc_s.as_ptr().add(4 * g)), vsr));
                    }
                }
            }
            return;
        }

        // 2-phase `WPlain` (keeps `acc` completely dead during decode) for all other compressed codes (0 spills).
        // Uses MaybeUninit to skip the 2 KiB memset on every slab call (every byte is overwritten before read).
        let mut w_plain = core::mem::MaybeUninit::<WPlain>::uninit();
        let w_plain = &mut *w_plain.as_mut_ptr();
        for nt in nt_begin..nt_end {
            let nt_tiles = tiles_ptr.add(nt * kt_total * w_words);
            let is_last_nt = nt + 1 == nt_total;
            let mut facc_s = [0.0f32; 16];
            let mut raw_s = [0i32; 16];

            for kb in 0..n_blk {
                let kt_base = kb * tiles_per_blk;
                let mut acc = [vdupq_n_s32(0); 16];
                {
                    let hot_subs = if needs_tail_guard(CODE_IDX) && is_last_nt && kb + 1 == n_blk {
                        tiles_per_blk - 1
                    } else {
                        tiles_per_blk
                    };
                    for sub in 0..hot_subs {
                        let kt = kt_base + sub;
                        let tw = nt_tiles.add(kt * w_words);
                        prefetch_tile(tw, kt, kt_total, w_words);
                        decode_tile_pairs_neon::<CODE_IDX, false>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                            vst1q_u8(w_plain.0[sub][2 * rp].as_mut_ptr(), r0);
                            vst1q_u8(w_plain.0[sub][2 * rp + 1].as_mut_ptr(), r1);
                        });
                    }
                    if needs_tail_guard(CODE_IDX) && hot_subs < tiles_per_blk {
                        let sub = tiles_per_blk - 1;
                        let tw = nt_tiles.add((kt_base + sub) * w_words);
                        decode_tile_pairs_neon::<CODE_IDX, true>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                            vst1q_u8(w_plain.0[sub][2 * rp].as_mut_ptr(), r0);
                            vst1q_u8(w_plain.0[sub][2 * rp + 1].as_mut_ptr(), r1);
                        });
                    }
                    for sub in 0..tiles_per_blk {
                        let vx = vld1q_s8(a_ptr.add((kt_base + sub) * 16));
                        for r in 0..16 {
                            let vw = vld1q_u8(w_plain.0[sub][r].as_ptr());
                            acc[r] = usdot(acc[r], vw, vx);
                        }
                    }
                }

                for g in 0..4 {
                    let p01 = vpaddq_s32(acc[4 * g], acc[4 * g + 1]);
                    let p23 = vpaddq_s32(acc[4 * g + 2], acc[4 * g + 3]);
                    let sum_v = vpaddq_s32(p01, p23);
                    if RAW {
                        let dstp = raw_s.as_mut_ptr().add(4 * g);
                        vst1q_s32(dstp, vaddq_s32(vld1q_s32(dstp), sum_v));
                    } else {
                        let vbias = vdupq_n_s32(c2 * a8.sum_a[kb]);
                        let vsx = vdupq_n_f32(a8.sx[kb]);
                        let diff = vsubq_s32(vshlq_n_s32::<1>(sum_v), vbias);
                        let fp = facc_s.as_mut_ptr().add(4 * g);
                        vst1q_f32(fp, vfmaq_f32(vld1q_f32(fp), vcvtq_f32_s32(diff), vsx));
                    }
                }
            }

            if RAW {
                dst_raw[nt * 16..(nt + 1) * 16].copy_from_slice(&raw_s);
            } else {
                let vhu = vdupq_n_f32(half_unit);
                let out_ptr = dst_f32.as_mut_ptr().add(nt * 16);
                let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                for g in 0..4 {
                    let vsr = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4 * g)));
                    vst1q_f32(out_ptr.add(4 * g), vmulq_f32(vld1q_f32(facc_s.as_ptr().add(4 * g)), vsr));
                }
            }
        }
    }
}

#[inline(never)]
#[target_feature(enable = "i8mm,dotprod")]
unsafe fn usmmla_m2_code<const CODE_IDX: usize, const RAW: bool>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst_f32: &mut [f32],
    y_stride: usize,
    dst_raw: &mut [i32],
    nt_begin: usize,
    nt_end: usize,
) {
    let w_words = tile_words_of(CODE_IDX);
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let c2 = view.centre_x2;
    let half_unit = 0.5f32 * view.unit;
    let blk_stride = a8.a8_block * 2;
    let tiles_ptr = view.tiles_u32().as_ptr();

    unsafe {
        let mut w_zipped = WZipped([[[[0u8; 16]; 8]; 2]; 8]);
        let vk0 = vld1q_u32(K_FITQ_K0_MUL.0.as_ptr());
        let vk1 = vld1q_u32(K_FITQ_K1_MUL.0.as_ptr());
        let v0f = vdupq_n_u8(0x0F);

        for nt in nt_begin..nt_end {
            let nt_tiles = tiles_ptr.add(nt * kt_total * w_words);
            let is_last_nt = nt + 1 == nt_total;
            let mut facc_a = [0.0f32; 16];
            let mut facc_b = [0.0f32; 16];
            let mut raw_a = [0i32; 16];
            let mut raw_b = [0i32; 16];

            for kb in 0..n_blk {
                let kt_base = kb * tiles_per_blk;
                let act0 = a8.q8_mm2x8.as_ptr().add(kb * blk_stride);
                let hot_subs = if needs_tail_guard(CODE_IDX) && is_last_nt && kb + 1 == n_blk {
                    tiles_per_blk - 1
                } else {
                    tiles_per_blk
                };
                // Phase 1: decode tiles into L1-hot zipped buffer with zero live accumulators.
                for sub in 0..hot_subs {
                    let kt = kt_base + sub;
                    let tw = nt_tiles.add(kt * w_words);
                    prefetch_tile(tw, kt, kt_total, w_words);
                    decode_tile_pairs_neon::<CODE_IDX, false>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                        let q0 = vreinterpretq_u64_u8(r0);
                        let q1 = vreinterpretq_u64_u8(r1);
                        vst1q_u8(w_zipped.0[sub][0][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(q0, q1)));
                        vst1q_u8(w_zipped.0[sub][1][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(q0, q1)));
                    });
                }
                if needs_tail_guard(CODE_IDX) && hot_subs < tiles_per_blk {
                    let sub = tiles_per_blk - 1;
                    let tw = nt_tiles.add((kt_base + sub) * w_words);
                    decode_tile_pairs_neon::<CODE_IDX, true>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                        let q0 = vreinterpretq_u64_u8(r0);
                        let q1 = vreinterpretq_u64_u8(r1);
                        vst1q_u8(w_zipped.0[sub][0][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(q0, q1)));
                        vst1q_u8(w_zipped.0[sub][1][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(q0, q1)));
                    });
                }
                // Phase 2: tight zero-spill USMMLA loop (11 vector regs live).
                let mut acc0 = [vdupq_n_s32(0); 8];
                for sub in 0..tiles_per_blk {
                    let vb_h0 = vld1q_s8(act0.add((2 * sub) * 16));
                    for rp in 0..8 {
                        let va_h0 = vld1q_u8(w_zipped.0[sub][0][rp].as_ptr());
                        acc0[rp] = usmmla(acc0[rp], va_h0, vb_h0);
                    }
                    let vb_h1 = vld1q_s8(act0.add((2 * sub + 1) * 16));
                    for rp in 0..8 {
                        let va_h1 = vld1q_u8(w_zipped.0[sub][1][rp].as_ptr());
                        acc0[rp] = usmmla(acc0[rp], va_h1, vb_h1);
                    }
                }

                if RAW {
                    for q in 0..4 {
                        let pa = raw_a.as_mut_ptr().add(4 * q);
                        let pb = raw_b.as_mut_ptr().add(4 * q);
                        vst1q_s32(pa, vaddq_s32(vld1q_s32(pa), vuzp1q_s32(acc0[2 * q], acc0[2 * q + 1])));
                        vst1q_s32(pb, vaddq_s32(vld1q_s32(pb), vuzp2q_s32(acc0[2 * q], acc0[2 * q + 1])));
                    }
                } else {
                    let vbias_a = vdupq_n_s32(c2 * a8.sum_a[kb]);
                    let vsx_a = vdupq_n_f32(a8.sx[kb]);
                    let vbias_b = vdupq_n_s32(c2 * a8.sum_a[n_blk + kb]);
                    let vsx_b = vdupq_n_f32(a8.sx[n_blk + kb]);
                    for q in 0..4 {
                        let va = vuzp1q_s32(acc0[2 * q], acc0[2 * q + 1]);
                        let vb = vuzp2q_s32(acc0[2 * q], acc0[2 * q + 1]);
                        let diff_a = vsubq_s32(vshlq_n_s32::<1>(va), vbias_a);
                        let diff_b = vsubq_s32(vshlq_n_s32::<1>(vb), vbias_b);
                        let pa = facc_a.as_mut_ptr().add(4 * q);
                        let pb = facc_b.as_mut_ptr().add(4 * q);
                        vst1q_f32(pa, vfmaq_f32(vld1q_f32(pa), vcvtq_f32_s32(diff_a), vsx_a));
                        vst1q_f32(pb, vfmaq_f32(vld1q_f32(pb), vcvtq_f32_s32(diff_b), vsx_b));
                    }
                }
            }

            if RAW {
                dst_raw[nt * 16..(nt + 1) * 16].copy_from_slice(&raw_a);
                dst_raw[n + nt * 16..n + (nt + 1) * 16].copy_from_slice(&raw_b);
            } else {
                let vhu = vdupq_n_f32(half_unit);
                let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                let out_a = dst_f32.as_mut_ptr().add(nt * 16);
                let out_b = dst_f32.as_mut_ptr().add(y_stride + nt * 16);
                for q in 0..4 {
                    let vsr = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4 * q)));
                    vst1q_f32(out_a.add(4 * q), vmulq_f32(vld1q_f32(facc_a.as_ptr().add(4 * q)), vsr));
                    vst1q_f32(out_b.add(4 * q), vmulq_f32(vld1q_f32(facc_b.as_ptr().add(4 * q)), vsr));
                }
            }
        }
    }
}

#[inline(never)]
#[target_feature(enable = "i8mm,dotprod")]
unsafe fn usmmla_m4_code<const CODE_IDX: usize, const RAW: bool>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst_f32: &mut [f32],
    y_stride: usize,
    dst_raw: &mut [i32],
    nt_begin: usize,
    nt_end: usize,
) {
    let w_words = tile_words_of(CODE_IDX);
    let m_cnt = a8.m; // 3 or 4
    let has_m3 = m_cnt == 4;
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let c2 = view.centre_x2;
    let half_unit = 0.5f32 * view.unit;
    let blk_stride = a8.a8_block * 2;
    let kb_stride = a8.m_pairs * blk_stride;
    let tiles_ptr = view.tiles_u32().as_ptr();

    unsafe {
        let mut w_zipped = WZipped([[[[0u8; 16]; 8]; 2]; 8]);
        let vk0 = vld1q_u32(K_FITQ_K0_MUL.0.as_ptr());
        let vk1 = vld1q_u32(K_FITQ_K1_MUL.0.as_ptr());
        let v0f = vdupq_n_u8(0x0F);

        for nt in nt_begin..nt_end {
            let nt_tiles = tiles_ptr.add(nt * kt_total * w_words);
            let is_last_nt = nt + 1 == nt_total;
            let mut facc = [[0.0f32; 16]; 4];
            let mut raw_tot = [[0i32; 16]; 4];

            for kb in 0..n_blk {
                let kt_base = kb * tiles_per_blk;
                let hot_subs = if needs_tail_guard(CODE_IDX) && is_last_nt && kb + 1 == n_blk {
                    tiles_per_blk - 1
                } else {
                    tiles_per_blk
                };
                for sub in 0..hot_subs {
                    let kt = kt_base + sub;
                    let tw = nt_tiles.add(kt * w_words);
                    prefetch_tile(tw, kt, kt_total, w_words);
                    decode_tile_pairs_neon::<CODE_IDX, false>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                        let q0 = vreinterpretq_u64_u8(r0);
                        let q1 = vreinterpretq_u64_u8(r1);
                        vst1q_u8(w_zipped.0[sub][0][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(q0, q1)));
                        vst1q_u8(w_zipped.0[sub][1][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(q0, q1)));
                    });
                }
                if needs_tail_guard(CODE_IDX) && hot_subs < tiles_per_blk {
                    let sub = tiles_per_blk - 1;
                    let kt = kt_base + sub;
                    let tw = nt_tiles.add(kt * w_words);
                    decode_tile_pairs_neon::<CODE_IDX, true>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                        let q0 = vreinterpretq_u64_u8(r0);
                        let q1 = vreinterpretq_u64_u8(r1);
                        vst1q_u8(w_zipped.0[sub][0][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(q0, q1)));
                        vst1q_u8(w_zipped.0[sub][1][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(q0, q1)));
                    });
                }

                let mut acc0 = [vdupq_n_s32(0); 8];
                let mut acc1 = [vdupq_n_s32(0); 8];
                let act0 = a8.q8_mm2x8.as_ptr().add(kb * kb_stride);
                let act1 = act0.add(blk_stride);
                for sub in 0..tiles_per_blk {
                    let vb0_h0 = vld1q_s8(act0.add((2 * sub) * 16));
                    let vb1_h0 = vld1q_s8(act1.add((2 * sub) * 16));
                    for rp in 0..8 {
                        let va_h0 = vld1q_u8(w_zipped.0[sub][0][rp].as_ptr());
                        acc0[rp] = usmmla(acc0[rp], va_h0, vb0_h0);
                        acc1[rp] = usmmla(acc1[rp], va_h0, vb1_h0);
                    }
                    let vb0_h1 = vld1q_s8(act0.add((2 * sub + 1) * 16));
                    let vb1_h1 = vld1q_s8(act1.add((2 * sub + 1) * 16));
                    for rp in 0..8 {
                        let va_h1 = vld1q_u8(w_zipped.0[sub][1][rp].as_ptr());
                        acc0[rp] = usmmla(acc0[rp], va_h1, vb0_h1);
                        acc1[rp] = usmmla(acc1[rp], va_h1, vb1_h1);
                    }
                }

                if RAW {
                    for q in 0..4 {
                        let p0 = raw_tot[0].as_mut_ptr().add(4 * q);
                        let p1 = raw_tot[1].as_mut_ptr().add(4 * q);
                        let p2 = raw_tot[2].as_mut_ptr().add(4 * q);
                        vst1q_s32(p0, vaddq_s32(vld1q_s32(p0), vuzp1q_s32(acc0[2 * q], acc0[2 * q + 1])));
                        vst1q_s32(p1, vaddq_s32(vld1q_s32(p1), vuzp2q_s32(acc0[2 * q], acc0[2 * q + 1])));
                        vst1q_s32(p2, vaddq_s32(vld1q_s32(p2), vuzp1q_s32(acc1[2 * q], acc1[2 * q + 1])));
                        if has_m3 {
                            let p3 = raw_tot[3].as_mut_ptr().add(4 * q);
                            vst1q_s32(p3, vaddq_s32(vld1q_s32(p3), vuzp2q_s32(acc1[2 * q], acc1[2 * q + 1])));
                        }
                    }
                } else {
                    let vb0 = vdupq_n_s32(c2 * a8.sum_a[kb]);
                    let sx0 = vdupq_n_f32(a8.sx[kb]);
                    let vb1 = vdupq_n_s32(c2 * a8.sum_a[n_blk + kb]);
                    let sx1 = vdupq_n_f32(a8.sx[n_blk + kb]);
                    let vb2 = vdupq_n_s32(c2 * a8.sum_a[2 * n_blk + kb]);
                    let sx2 = vdupq_n_f32(a8.sx[2 * n_blk + kb]);
                    let vb3 = if has_m3 { vdupq_n_s32(c2 * a8.sum_a[3 * n_blk + kb]) } else { vdupq_n_s32(0) };
                    let sx3 = if has_m3 { vdupq_n_f32(a8.sx[3 * n_blk + kb]) } else { vdupq_n_f32(0.0) };
                    for q in 0..4 {
                        let v0 = vuzp1q_s32(acc0[2 * q], acc0[2 * q + 1]);
                        let v1 = vuzp2q_s32(acc0[2 * q], acc0[2 * q + 1]);
                        let v2 = vuzp1q_s32(acc1[2 * q], acc1[2 * q + 1]);
                        let p0 = facc[0].as_mut_ptr().add(4 * q);
                        let p1 = facc[1].as_mut_ptr().add(4 * q);
                        let p2 = facc[2].as_mut_ptr().add(4 * q);
                        vst1q_f32(p0, vfmaq_f32(vld1q_f32(p0), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(v0), vb0)), sx0));
                        vst1q_f32(p1, vfmaq_f32(vld1q_f32(p1), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(v1), vb1)), sx1));
                        vst1q_f32(p2, vfmaq_f32(vld1q_f32(p2), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(v2), vb2)), sx2));
                        if has_m3 {
                            let v3 = vuzp2q_s32(acc1[2 * q], acc1[2 * q + 1]);
                            let p3 = facc[3].as_mut_ptr().add(4 * q);
                            vst1q_f32(
                                p3,
                                vfmaq_f32(vld1q_f32(p3), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(v3), vb3)), sx3),
                            );
                        }
                    }
                }
            }

            if RAW {
                for m in 0..m_cnt {
                    dst_raw[m * n + nt * 16..m * n + (nt + 1) * 16].copy_from_slice(&raw_tot[m]);
                }
            } else {
                let vhu = vdupq_n_f32(half_unit);
                let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                let s0 = vmulq_f32(vhu, vld1q_f32(sr_ptr));
                let s1 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4)));
                let s2 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(8)));
                let s3 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(12)));
                for m in 0..m_cnt {
                    let out_row = dst_f32.as_mut_ptr().add(m * y_stride + nt * 16);
                    vst1q_f32(out_row, vmulq_f32(vld1q_f32(facc[m].as_ptr()), s0));
                    vst1q_f32(out_row.add(4), vmulq_f32(vld1q_f32(facc[m].as_ptr().add(4)), s1));
                    vst1q_f32(out_row.add(8), vmulq_f32(vld1q_f32(facc[m].as_ptr().add(8)), s2));
                    vst1q_f32(out_row.add(12), vmulq_f32(vld1q_f32(facc[m].as_ptr().add(12)), s3));
                }
            }
        }
    }
}

/// Prefill USMMLA kernel (`M >= 5`): tiles `M` into `TORC_FITQ2_MTILE` token-pair panels (default `128` pairs =
/// `256` tokens -> ~50 KiB working set inside 64 KiB L1D), reads contiguous `[n_blk, m_pairs, b * 2]` activations,
/// decodes each weight tile ONCE per panel into L1-hot `w_zipped`, accumulates 3 token-pairs (6 tokens) per inner loop
/// with split h0/h1 passes (29 vector regs, zero spills), and writes `dst_f32` / `dst_raw` EXACTLY ONCE per tile.
#[inline(never)]
#[target_feature(enable = "i8mm,dotprod")]
unsafe fn usmmla_general_code<const CODE_IDX: usize, const RAW: bool>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst_f32: &mut [f32],
    y_stride: usize,
    dst_raw: &mut [i32],
    nt_begin: usize,
    nt_end: usize,
) {
    static MTILE_PAIRS: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num::<usize>("TORC_FITQ2_MTILE").unwrap_or(128).clamp(16, 512));
    let m_tile_pairs = *MTILE_PAIRS;
    let m_tile = m_tile_pairs * 2;
    let w_words = tile_words_of(CODE_IDX);
    let m_cnt = a8.m;
    let m_pairs = a8.m_pairs;
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    debug_assert!(tiles_per_blk <= 8);
    let n_blk = a8.blocks_per_row;
    let c2 = view.centre_x2;
    let half_unit = 0.5f32 * view.unit;
    let blk_stride = a8.a8_block * 2;
    let kb_stride = m_pairs * blk_stride;
    let tiles_ptr = view.tiles_u32().as_ptr();

    let mut w_zipped = WZipped([[[[0u8; 16]; 8]; 2]; 8]); // indexed [sub][h][rp] for sequential h0/h1 streaming

    thread_local! {
        static FACC_TLS: core::cell::RefCell<Vec<[f32; 16]>> = const { core::cell::RefCell::new(Vec::new()) };
        static RAW_TLS: core::cell::RefCell<Vec<[i32; 16]>> = const { core::cell::RefCell::new(Vec::new()) };
    }

    FACC_TLS.with(|fcell| {
        RAW_TLS.with(|rcell| {
            let mut facc_vec = fcell.borrow_mut();
            let mut raw_vec = rcell.borrow_mut();
            let panel_len = m_cnt.min(m_tile);
            if RAW {
                raw_vec.resize(panel_len, [0i32; 16]);
            } else {
                facc_vec.resize(panel_len, [0.0f32; 16]);
            }
            unsafe {
                let vk0 = vld1q_u32(K_FITQ_K0_MUL.0.as_ptr());
                let vk1 = vld1q_u32(K_FITQ_K1_MUL.0.as_ptr());
                let v0f = vdupq_n_u8(0x0F);

                for nt in nt_begin..nt_end {
                    let nt_tiles = tiles_ptr.add(nt * kt_total * w_words);
                    let is_last_nt = nt + 1 == nt_total;

                    let mut mp_blk = 0;
                    while mp_blk < m_pairs {
                        let mp_end = (mp_blk + m_tile_pairs).min(m_pairs);
                        let m_base = mp_blk * 2;
                        let m_len = (mp_end * 2).min(m_cnt) - m_base;
                        if RAW {
                            raw_vec[..m_len].fill([0i32; 16]);
                        } else {
                            facc_vec[..m_len].fill([0.0f32; 16]);
                        }

                        for kb in 0..n_blk {
                            let kt_base = kb * tiles_per_blk;
                            let hot_subs = if needs_tail_guard(CODE_IDX) && is_last_nt && kb + 1 == n_blk {
                                tiles_per_blk - 1
                            } else {
                                tiles_per_blk
                            };
                            for sub in 0..hot_subs {
                                let kt = kt_base + sub;
                                let tw = nt_tiles.add(kt * w_words);
                                prefetch_tile(tw, kt, kt_total, w_words);
                                decode_tile_pairs_neon::<CODE_IDX, false>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                                    let q0 = vreinterpretq_u64_u8(r0);
                                    let q1 = vreinterpretq_u64_u8(r1);
                                    vst1q_u8(w_zipped.0[sub][0][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(q0, q1)));
                                    vst1q_u8(w_zipped.0[sub][1][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(q0, q1)));
                                });
                            }
                            if needs_tail_guard(CODE_IDX) && hot_subs < tiles_per_blk {
                                let sub = tiles_per_blk - 1;
                                let kt = kt_base + sub;
                                let tw = nt_tiles.add(kt * w_words);
                                decode_tile_pairs_neon::<CODE_IDX, true>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                                    let q0 = vreinterpretq_u64_u8(r0);
                                    let q1 = vreinterpretq_u64_u8(r1);
                                    vst1q_u8(w_zipped.0[sub][0][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(q0, q1)));
                                    vst1q_u8(w_zipped.0[sub][1][rp].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(q0, q1)));
                                });
                            }

                            let act_kb = a8.q8_mm2x8.as_ptr().add(kb * kb_stride);
                            let mut mp0 = mp_blk;
                            while mp0 + 3 <= mp_end {
                                let mut acc0 = [vdupq_n_s32(0); 8];
                                let mut acc1 = [vdupq_n_s32(0); 8];
                                let mut acc2 = [vdupq_n_s32(0); 8];
                                let act0 = act_kb.add(mp0 * blk_stride);
                                let act1 = act0.add(blk_stride);
                                let act2 = act1.add(blk_stride);

                                // Split h0/h1 passes to avoid LLVM coalescing vb*_h0/h1 via `ldp` across all 24 accumulators (would spill q14).
                                for sub in 0..tiles_per_blk {
                                    let vb0_h0 = vld1q_s8(act0.add((2 * sub) * 16));
                                    let vb1_h0 = vld1q_s8(act1.add((2 * sub) * 16));
                                    let vb2_h0 = vld1q_s8(act2.add((2 * sub) * 16));
                                    for rp in 0..8 {
                                        let va_h0 = vld1q_u8(w_zipped.0[sub][0][rp].as_ptr());
                                        acc0[rp] = usmmla(acc0[rp], va_h0, vb0_h0);
                                        acc1[rp] = usmmla(acc1[rp], va_h0, vb1_h0);
                                        acc2[rp] = usmmla(acc2[rp], va_h0, vb2_h0);
                                    }
                                }
                                for sub in 0..tiles_per_blk {
                                    let vb0_h1 = vld1q_s8(act0.add((2 * sub + 1) * 16));
                                    let vb1_h1 = vld1q_s8(act1.add((2 * sub + 1) * 16));
                                    let vb2_h1 = vld1q_s8(act2.add((2 * sub + 1) * 16));
                                    for rp in 0..8 {
                                        let va_h1 = vld1q_u8(w_zipped.0[sub][1][rp].as_ptr());
                                        acc0[rp] = usmmla(acc0[rp], va_h1, vb0_h1);
                                        acc1[rp] = usmmla(acc1[rp], va_h1, vb1_h1);
                                        acc2[rp] = usmmla(acc2[rp], va_h1, vb2_h1);
                                    }
                                }

                                for pair_i in 0..3 {
                                    let mp = mp0 + pair_i;
                                    let m_a = 2 * mp;
                                    let m_b = 2 * mp + 1;
                                    let la = m_a - m_base;
                                    let lb = m_b - m_base;
                                    let p_acc = match pair_i {
                                        0 => &acc0,
                                        1 => &acc1,
                                        _ => &acc2,
                                    };
                                    let vbias_a = vdupq_n_s32(c2 * a8.sum_a[m_a * n_blk + kb]);
                                    let vsx_a = vdupq_n_f32(a8.sx[m_a * n_blk + kb]);
                                    let vbias_b = if m_b < m_cnt {
                                        vdupq_n_s32(c2 * a8.sum_a[m_b * n_blk + kb])
                                    } else {
                                        vdupq_n_s32(0)
                                    };
                                    let vsx_b = if m_b < m_cnt {
                                        vdupq_n_f32(a8.sx[m_b * n_blk + kb])
                                    } else {
                                        vdupq_n_f32(0.0)
                                    };
                                    for q in 0..4 {
                                        let va = vuzp1q_s32(p_acc[2 * q], p_acc[2 * q + 1]);
                                        if RAW {
                                            let dst_a = raw_vec[la].as_mut_ptr().add(4 * q);
                                            vst1q_s32(dst_a, vaddq_s32(vld1q_s32(dst_a), va));
                                            if m_b < m_cnt {
                                                let vb = vuzp2q_s32(p_acc[2 * q], p_acc[2 * q + 1]);
                                                let dst_b = raw_vec[lb].as_mut_ptr().add(4 * q);
                                                vst1q_s32(dst_b, vaddq_s32(vld1q_s32(dst_b), vb));
                                            }
                                        } else {
                                            let dst_a = facc_vec[la].as_mut_ptr().add(4 * q);
                                            let diff_a = vsubq_s32(vshlq_n_s32::<1>(va), vbias_a);
                                            vst1q_f32(dst_a, vfmaq_f32(vld1q_f32(dst_a), vcvtq_f32_s32(diff_a), vsx_a));
                                            if m_b < m_cnt {
                                                let vb = vuzp2q_s32(p_acc[2 * q], p_acc[2 * q + 1]);
                                                let dst_b = facc_vec[lb].as_mut_ptr().add(4 * q);
                                                let diff_b = vsubq_s32(vshlq_n_s32::<1>(vb), vbias_b);
                                                vst1q_f32(dst_b, vfmaq_f32(vld1q_f32(dst_b), vcvtq_f32_s32(diff_b), vsx_b));
                                            }
                                        }
                                    }
                                }
                                mp0 += 3;
                            }
                            while mp0 < mp_end {
                                let has_mp1 = mp0 + 1 < mp_end;
                                let mut acc0 = [vdupq_n_s32(0); 8];
                                let mut acc1 = [vdupq_n_s32(0); 8];
                                let act0 = act_kb.add(mp0 * blk_stride);
                                let act1 = if has_mp1 { act0.add(blk_stride) } else { act0 };

                                for sub in 0..tiles_per_blk {
                                    let vb0_h0 = vld1q_s8(act0.add((2 * sub) * 16));
                                    let vb1_h0 = if has_mp1 { vld1q_s8(act1.add((2 * sub) * 16)) } else { vdupq_n_s8(0) };
                                    for rp in 0..8 {
                                        let va_h0 = vld1q_u8(w_zipped.0[sub][0][rp].as_ptr());
                                        acc0[rp] = usmmla(acc0[rp], va_h0, vb0_h0);
                                        if has_mp1 {
                                            acc1[rp] = usmmla(acc1[rp], va_h0, vb1_h0);
                                        }
                                    }
                                    let vb0_h1 = vld1q_s8(act0.add((2 * sub + 1) * 16));
                                    let vb1_h1 = if has_mp1 { vld1q_s8(act1.add((2 * sub + 1) * 16)) } else { vdupq_n_s8(0) };
                                    for rp in 0..8 {
                                        let va_h1 = vld1q_u8(w_zipped.0[sub][1][rp].as_ptr());
                                        acc0[rp] = usmmla(acc0[rp], va_h1, vb0_h1);
                                        if has_mp1 {
                                            acc1[rp] = usmmla(acc1[rp], va_h1, vb1_h1);
                                        }
                                    }
                                }

                                let pairs_now = if has_mp1 { 2 } else { 1 };
                                for pair_i in 0..pairs_now {
                                    let mp = mp0 + pair_i;
                                    let m_a = 2 * mp;
                                    let m_b = 2 * mp + 1;
                                    let la = m_a - m_base;
                                    let lb = m_b - m_base;
                                    let p_acc = if pair_i == 0 { &acc0 } else { &acc1 };
                                    let vbias_a = vdupq_n_s32(c2 * a8.sum_a[m_a * n_blk + kb]);
                                    let vsx_a = vdupq_n_f32(a8.sx[m_a * n_blk + kb]);
                                    let vbias_b = if m_b < m_cnt {
                                        vdupq_n_s32(c2 * a8.sum_a[m_b * n_blk + kb])
                                    } else {
                                        vdupq_n_s32(0)
                                    };
                                    let vsx_b = if m_b < m_cnt {
                                        vdupq_n_f32(a8.sx[m_b * n_blk + kb])
                                    } else {
                                        vdupq_n_f32(0.0)
                                    };

                                    for q in 0..4 {
                                        let va = vuzp1q_s32(p_acc[2 * q], p_acc[2 * q + 1]);
                                        if RAW {
                                            let dst_a = raw_vec[la].as_mut_ptr().add(4 * q);
                                            vst1q_s32(dst_a, vaddq_s32(vld1q_s32(dst_a), va));
                                            if m_b < m_cnt {
                                                let vb = vuzp2q_s32(p_acc[2 * q], p_acc[2 * q + 1]);
                                                let dst_b = raw_vec[lb].as_mut_ptr().add(4 * q);
                                                vst1q_s32(dst_b, vaddq_s32(vld1q_s32(dst_b), vb));
                                            }
                                        } else {
                                            let dst_a = facc_vec[la].as_mut_ptr().add(4 * q);
                                            let diff_a = vsubq_s32(vshlq_n_s32::<1>(va), vbias_a);
                                            vst1q_f32(dst_a, vfmaq_f32(vld1q_f32(dst_a), vcvtq_f32_s32(diff_a), vsx_a));
                                            if m_b < m_cnt {
                                                let vb = vuzp2q_s32(p_acc[2 * q], p_acc[2 * q + 1]);
                                                let dst_b = facc_vec[lb].as_mut_ptr().add(4 * q);
                                                let diff_b = vsubq_s32(vshlq_n_s32::<1>(vb), vbias_b);
                                                vst1q_f32(dst_b, vfmaq_f32(vld1q_f32(dst_b), vcvtq_f32_s32(diff_b), vsx_b));
                                            }
                                        }
                                    }
                                }

                                mp0 += 2;
                            }
                        }

                        if RAW {
                            for lm in 0..m_len {
                                let m = m_base + lm;
                                dst_raw[m * n + nt * 16..m * n + (nt + 1) * 16].copy_from_slice(&raw_vec[lm]);
                            }
                        } else {
                            let vhu = vdupq_n_f32(half_unit);
                            let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                            let s0 = vmulq_f32(vhu, vld1q_f32(sr_ptr));
                            let s1 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4)));
                            let s2 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(8)));
                            let s3 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(12)));
                            for lm in 0..m_len {
                                let m = m_base + lm;
                                let out_row = dst_f32.as_mut_ptr().add(m * y_stride + nt * 16);
                                let fp = facc_vec[lm].as_ptr();
                                vst1q_f32(out_row, vmulq_f32(vld1q_f32(fp), s0));
                                vst1q_f32(out_row.add(4), vmulq_f32(vld1q_f32(fp.add(4)), s1));
                                vst1q_f32(out_row.add(8), vmulq_f32(vld1q_f32(fp.add(8)), s2));
                                vst1q_f32(out_row.add(12), vmulq_f32(vld1q_f32(fp.add(12)), s3));
                            }
                        }

                        mp_blk = mp_end;
                    }
                }
            }
        });
    });
}

#[inline]
#[target_feature(enable = "i8mm,dotprod")]
unsafe fn usmmla_code<const CODE_IDX: usize, const RAW: bool>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst_f32: &mut [f32],
    y_stride: usize,
    dst_raw: &mut [i32],
    nt_begin: usize,
    nt_end: usize,
) {
    // SAFETY: caller guarantees i8mm+dotprod.
    unsafe {
        match a8.m {
            2 => usmmla_m2_code::<CODE_IDX, RAW>(view, a8, dst_f32, y_stride, dst_raw, nt_begin, nt_end),
            3 | 4 => usmmla_m4_code::<CODE_IDX, RAW>(view, a8, dst_f32, y_stride, dst_raw, nt_begin, nt_end),
            _ => usmmla_general_code::<CODE_IDX, RAW>(view, a8, dst_f32, y_stride, dst_raw, nt_begin, nt_end),
        }
    }
}

// =================================================================================================
// ARMv8.4 FEAT_DotProd exact lowering (`sdot`: u8 = (u8 ^ 0x80 as i8) + 128, adding 128 * sum_a)
// =================================================================================================

#[inline(never)]
#[target_feature(enable = "dotprod")]
unsafe fn dotprod_code<const CODE_IDX: usize, const RAW: bool>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst_f32: &mut [f32],
    y_stride: usize,
    dst_raw: &mut [i32],
    nt_begin: usize,
    nt_end: usize,
) {
    let w_words = tile_words_of(CODE_IDX);
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let c2 = view.centre_x2;
    let half_unit = 0.5f32 * view.unit;
    let tiles_ptr = view.tiles_u32().as_ptr();

    // SAFETY: bounds checked by Fitq2View::parse & Fitq2A8.
    unsafe {
        let vk0 = vld1q_u32(K_FITQ_K0_MUL.0.as_ptr());
        let vk1 = vld1q_u32(K_FITQ_K1_MUL.0.as_ptr());
        let v0f = vdupq_n_u8(0x0F);
        let v80 = vdupq_n_u8(0x80);
        let vhu = vdupq_n_f32(half_unit);

        for nt in nt_begin..nt_end {
            let nt_tiles = tiles_ptr.add(nt * kt_total * w_words);
            let is_last_nt = nt + 1 == nt_total;
            for m in 0..a8.m {
                let mut facc = [0.0f32; 16];
                let mut raw_s = [0i32; 16];
                let a_ptr = a8.q8_linear.as_ptr().add(m * k);
                for kb in 0..n_blk {
                    let mut acc = [vdupq_n_s32(0); 16];
                    let kt_base = kb * tiles_per_blk;
                    let hot_subs = if needs_tail_guard(CODE_IDX) && is_last_nt && kb + 1 == n_blk {
                        tiles_per_blk - 1
                    } else {
                        tiles_per_blk
                    };
                    for sub in 0..hot_subs {
                        let kt = kt_base + sub;
                        let tw = nt_tiles.add(kt * w_words);
                        let vx = vld1q_s8(a_ptr.add(kt * 16));
                        decode_tile_pairs_neon::<CODE_IDX, false>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                            acc[2 * rp] = sdot(acc[2 * rp], vreinterpretq_s8_u8(veorq_u8(r0, v80)), vx);
                            acc[2 * rp + 1] = sdot(acc[2 * rp + 1], vreinterpretq_s8_u8(veorq_u8(r1, v80)), vx);
                        });
                    }
                    if needs_tail_guard(CODE_IDX) && hot_subs < tiles_per_blk {
                        let kt = kt_base + tiles_per_blk - 1;
                        let tw = nt_tiles.add(kt * w_words);
                        let vx = vld1q_s8(a_ptr.add(kt * 16));
                        decode_tile_pairs_neon::<CODE_IDX, true>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                            acc[2 * rp] = sdot(acc[2 * rp], vreinterpretq_s8_u8(veorq_u8(r0, v80)), vx);
                            acc[2 * rp + 1] = sdot(acc[2 * rp + 1], vreinterpretq_s8_u8(veorq_u8(r1, v80)), vx);
                        });
                    }
                    let sa = a8.sum_a[m * n_blk + kb];
                    let v128sa = vdupq_n_s32(128 * sa);
                    for g in 0..4 {
                        let p01 = vpaddq_s32(acc[4 * g], acc[4 * g + 1]);
                        let p23 = vpaddq_s32(acc[4 * g + 2], acc[4 * g + 3]);
                        let sum_v = vaddq_s32(vpaddq_s32(p01, p23), v128sa);
                        if RAW {
                            let p = raw_s.as_mut_ptr().add(4 * g);
                            vst1q_s32(p, vaddq_s32(vld1q_s32(p), sum_v));
                        } else {
                            let vbias = vdupq_n_s32(c2 * sa);
                            let vsx = vdupq_n_f32(a8.sx[m * n_blk + kb]);
                            let diff = vsubq_s32(vshlq_n_s32::<1>(sum_v), vbias);
                            let p = facc.as_mut_ptr().add(4 * g);
                            vst1q_f32(p, vfmaq_f32(vld1q_f32(p), vcvtq_f32_s32(diff), vsx));
                        }
                    }
                }
                if RAW {
                    dst_raw[m * n + nt * 16..m * n + (nt + 1) * 16].copy_from_slice(&raw_s);
                } else {
                    let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                    let out_p = dst_f32.as_mut_ptr().add(m * y_stride + nt * 16);
                    for g in 0..4 {
                        let vsr = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4 * g)));
                        vst1q_f32(out_p.add(4 * g), vmulq_f32(vld1q_f32(facc.as_ptr().add(4 * g)), vsr));
                    }
                }
            }
        }
    }
}

macro_rules! dispatch_code {
    ($idx:expr, $macro_fn:ident $(, $arg:expr)*) => {
        match $idx {
            0 => $macro_fn::<0, false>($($arg),*),
            1 => $macro_fn::<1, false>($($arg),*),
            2 => $macro_fn::<2, false>($($arg),*),
            3 => $macro_fn::<3, false>($($arg),*),
            4 => $macro_fn::<4, false>($($arg),*),
            5 => $macro_fn::<5, false>($($arg),*),
            6 => $macro_fn::<6, false>($($arg),*),
            7 => $macro_fn::<7, false>($($arg),*),
            8 => $macro_fn::<8, false>($($arg),*),
            9 => $macro_fn::<9, false>($($arg),*),
            10 => $macro_fn::<10, false>($($arg),*),
            11 => $macro_fn::<11, false>($($arg),*),
            12 => $macro_fn::<12, false>($($arg),*),
            13 => $macro_fn::<13, false>($($arg),*),
            14 => $macro_fn::<14, false>($($arg),*),
            15 => $macro_fn::<15, false>($($arg),*),
            _ => {}
        }
    };
    (RAW $idx:expr, $macro_fn:ident $(, $arg:expr)*) => {
        match $idx {
            0 => $macro_fn::<0, true>($($arg),*),
            1 => $macro_fn::<1, true>($($arg),*),
            2 => $macro_fn::<2, true>($($arg),*),
            3 => $macro_fn::<3, true>($($arg),*),
            4 => $macro_fn::<4, true>($($arg),*),
            5 => $macro_fn::<5, true>($($arg),*),
            6 => $macro_fn::<6, true>($($arg),*),
            7 => $macro_fn::<7, true>($($arg),*),
            8 => $macro_fn::<8, true>($($arg),*),
            9 => $macro_fn::<9, true>($($arg),*),
            10 => $macro_fn::<10, true>($($arg),*),
            11 => $macro_fn::<11, true>($($arg),*),
            12 => $macro_fn::<12, true>($($arg),*),
            13 => $macro_fn::<13, true>($($arg),*),
            14 => $macro_fn::<14, true>($($arg),*),
            15 => $macro_fn::<15, true>($($arg),*),
            _ => {}
        }
    };
}

/// Direct zero-stack FEAT_I8MM `usdot` M=1 kernel for lossless 6-bit packed `plain6` tiles (192 B/tile:
/// 128 B low nibbles + 64 B high 2-bit pairs). Unpacks 4 rows at a time directly into `usdot` with 0 stack copies
/// and 0 inner-loop spills; 0-bit identical to native packed FITQ2 for all codes `fq0p5..=fq4p5` (max <= 57).
#[inline(never)]
#[target_feature(enable = "i8mm,dotprod")]
pub unsafe fn fitq2_i8mm_plain6_m1_range(
    view: &Fitq2View<'_>,
    plain6_tiles: &[u8],
    a8: &Fitq2A8,
    dst_f32: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let k = view.cols_k;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let c2 = view.centre_x2;
    let half_unit = 0.5f32 * view.unit;
    let base_ptr = plain6_tiles.as_ptr();
    let a_ptr = a8.q8_linear.as_ptr();

    // SAFETY: bounds checked by Fitq2View::parse, expand_slab_to_plain6_tiles, and Fitq2A8.
    unsafe {
        let v0f = vdupq_n_u8(0x0F);
        let v30 = vdupq_n_u8(0x30);
        let vhu = vdupq_n_f32(half_unit);

        for nt in nt_begin..nt_end {
            let nt_base = base_ptr.add(nt * kt_total * 192);
            let mut facc_s = [0.0f32; 16];

            for kb in 0..n_blk {
                let kt_base = kb * tiles_per_blk;
                let mut acc = [vdupq_n_s32(0); 16];
                for sub in 0..tiles_per_blk {
                    let kt = kt_base + sub;
                    let tp = nt_base.add(kt * 192);
                    if kt + 2 < kt_total {
                        let pf = nt_base.add((kt + 2) * 192);
                        core::arch::asm!(
                            "prfm pldl1keep, [{p0}]",
                            "prfm pldl1keep, [{p0}, #64]",
                            "prfm pldl1keep, [{p0}, #128]",
                            p0 = in(reg) pf,
                            options(nostack, readonly, preserves_flags)
                        );
                    }
                    let vx = vld1q_s8(a_ptr.add(kt * 16));
                    for q in 0..4 {
                        let lo0 = vld1q_u8(tp.add((2 * q) * 16));
                        let lo1 = vld1q_u8(tp.add((2 * q + 1) * 16));
                        let hi = vld1q_u8(tp.add(128 + q * 16));
                        let r0 = vorrq_u8(vandq_u8(lo0, v0f), vandq_u8(vshlq_n_u8::<4>(hi), v30));
                        let r1 = vorrq_u8(vshrq_n_u8::<4>(lo0), vandq_u8(vshlq_n_u8::<2>(hi), v30));
                        let r2 = vorrq_u8(vandq_u8(lo1, v0f), vandq_u8(hi, v30));
                        let r3 = vorrq_u8(vshrq_n_u8::<4>(lo1), vandq_u8(vshrq_n_u8::<2>(hi), v30));
                        acc[4 * q] = usdot(acc[4 * q], r0, vx);
                        acc[4 * q + 1] = usdot(acc[4 * q + 1], r1, vx);
                        acc[4 * q + 2] = usdot(acc[4 * q + 2], r2, vx);
                        acc[4 * q + 3] = usdot(acc[4 * q + 3], r3, vx);
                    }
                }
                let vbias = vdupq_n_s32(c2 * a8.sum_a[kb]);
                let vsx = vdupq_n_f32(a8.sx[kb]);
                for g in 0..4 {
                    let p01 = vpaddq_s32(acc[4 * g], acc[4 * g + 1]);
                    let p23 = vpaddq_s32(acc[4 * g + 2], acc[4 * g + 3]);
                    let sum_v = vpaddq_s32(p01, p23);
                    let diff = vsubq_s32(vshlq_n_s32::<1>(sum_v), vbias);
                    let fp = facc_s.as_mut_ptr().add(4 * g);
                    vst1q_f32(fp, vfmaq_f32(vld1q_f32(fp), vcvtq_f32_s32(diff), vsx));
                }
            }

            let out_ptr = dst_f32.as_mut_ptr().add(nt * 16);
            let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
            for g in 0..4 {
                let vsr = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4 * g)));
                vst1q_f32(out_ptr.add(4 * g), vmulq_f32(vld1q_f32(facc_s.as_ptr().add(4 * g)), vsr));
            }
        }
    }
    apply_output_epilogue(view, a8.m, dst_f32, y_stride, nt_begin, nt_end);
}

/// Multi-row (`M >= 2`) FEAT_I8MM `usmmla` kernel for lossless 6-bit packed `plain6` tiles (192 B/tile).
/// Accelerates speculative verification (`M = 2..=8`) and short prompt blocks by unpacking each 192-byte tile ONCE
/// per `kb` and reusing it across token pairs via `usmmla` with 0 inner-loop spills; 0-bit exact vs scalar.
#[inline(never)]
#[target_feature(enable = "i8mm,dotprod")]
pub unsafe fn fitq2_i8mm_plain6_mm_range(
    view: &Fitq2View<'_>,
    plain6_tiles: &[u8],
    a8: &Fitq2A8,
    dst_f32: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let m_cnt = a8.m;
    let m_pairs = a8.m_pairs;
    let k = view.cols_k;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let c2 = view.centre_x2;
    let half_unit = 0.5f32 * view.unit;
    let blk_stride = a8.a8_block * 2;
    let kb_stride = m_pairs * blk_stride;
    let base_ptr = plain6_tiles.as_ptr();

    // SAFETY: bounds checked by Fitq2View::parse, expand_slab_to_plain6_tiles, and Fitq2A8.
    unsafe {
        let v0f = vdupq_n_u8(0x0F);
        let v30 = vdupq_n_u8(0x30);
        let vhu = vdupq_n_f32(half_unit);

        if m_cnt <= 4 {
            // Register-resident M=2..=4 fast path (zero WZipped stack copies!):
            // Unpacks 4 rows -> 2 row-pairs in registers, feeds directly into `usmmla` for 1 or 2 token pairs.
            let has_p1 = m_pairs >= 2;
            let has_m3 = m_cnt >= 4;
            for nt in nt_begin..nt_end {
                let nt_base = base_ptr.add(nt * kt_total * 192);
                let mut facc = [[0.0f32; 16]; 4];

                for kb in 0..n_blk {
                    let kt_base = kb * tiles_per_blk;
                    let act_kb = a8.q8_mm2x8.as_ptr().add(kb * kb_stride);
                    let act0 = act_kb;
                    let act1 = if has_p1 { act_kb.add(blk_stride) } else { act_kb };
                    let mut acc0 = [vdupq_n_s32(0); 8];
                    let mut acc1 = [vdupq_n_s32(0); 8];

                    for sub in 0..tiles_per_blk {
                        let kt = kt_base + sub;
                        let tp = nt_base.add(kt * 192);
                        if kt + 2 < kt_total {
                            let pf = nt_base.add((kt + 2) * 192);
                            core::arch::asm!(
                                "prfm pldl1keep, [{p0}]",
                                "prfm pldl1keep, [{p0}, #64]",
                                "prfm pldl1keep, [{p0}, #128]",
                                p0 = in(reg) pf,
                                options(nostack, readonly, preserves_flags)
                            );
                        }
                        let vb0_h0 = vld1q_s8(act0.add((2 * sub) * 16));
                        let vb0_h1 = vld1q_s8(act0.add((2 * sub + 1) * 16));
                        let vb1_h0 = if has_p1 { vld1q_s8(act1.add((2 * sub) * 16)) } else { vdupq_n_s8(0) };
                        let vb1_h1 = if has_p1 { vld1q_s8(act1.add((2 * sub + 1) * 16)) } else { vdupq_n_s8(0) };

                        for q in 0..4 {
                            let lo0 = vld1q_u8(tp.add((2 * q) * 16));
                            let lo1 = vld1q_u8(tp.add((2 * q + 1) * 16));
                            let hi = vld1q_u8(tp.add(128 + q * 16));
                            let r0 = vreinterpretq_u64_u8(vorrq_u8(vandq_u8(lo0, v0f), vandq_u8(vshlq_n_u8::<4>(hi), v30)));
                            let r1 = vreinterpretq_u64_u8(vorrq_u8(vshrq_n_u8::<4>(lo0), vandq_u8(vshlq_n_u8::<2>(hi), v30)));
                            let wa0 = vreinterpretq_u8_u64(vzip1q_u64(r0, r1));
                            let wa1 = vreinterpretq_u8_u64(vzip2q_u64(r0, r1));
                            acc0[2 * q] = usmmla(usmmla(acc0[2 * q], wa0, vb0_h0), wa1, vb0_h1);
                            if has_p1 {
                                acc1[2 * q] = usmmla(usmmla(acc1[2 * q], wa0, vb1_h0), wa1, vb1_h1);
                            }

                            let r2 = vreinterpretq_u64_u8(vorrq_u8(vandq_u8(lo1, v0f), vandq_u8(hi, v30)));
                            let r3 = vreinterpretq_u64_u8(vorrq_u8(vshrq_n_u8::<4>(lo1), vandq_u8(vshrq_n_u8::<2>(hi), v30)));
                            let wb0 = vreinterpretq_u8_u64(vzip1q_u64(r2, r3));
                            let wb1 = vreinterpretq_u8_u64(vzip2q_u64(r2, r3));
                            acc0[2 * q + 1] = usmmla(usmmla(acc0[2 * q + 1], wb0, vb0_h0), wb1, vb0_h1);
                            if has_p1 {
                                acc1[2 * q + 1] = usmmla(usmmla(acc1[2 * q + 1], wb0, vb1_h0), wb1, vb1_h1);
                            }
                        }
                    }

                    let vb0 = vdupq_n_s32(c2 * a8.sum_a[kb]);
                    let vb1 = vdupq_n_s32(c2 * a8.sum_a[n_blk + kb]);
                    let sx0 = vdupq_n_f32(a8.sx[kb]);
                    let sx1 = vdupq_n_f32(a8.sx[n_blk + kb]);
                    for g in 0..4 {
                        let v0 = vuzp1q_s32(acc0[2 * g], acc0[2 * g + 1]);
                        let v1 = vuzp2q_s32(acc0[2 * g], acc0[2 * g + 1]);
                        let p0 = facc[0].as_mut_ptr().add(4 * g);
                        let p1 = facc[1].as_mut_ptr().add(4 * g);
                        vst1q_f32(p0, vfmaq_f32(vld1q_f32(p0), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(v0), vb0)), sx0));
                        vst1q_f32(p1, vfmaq_f32(vld1q_f32(p1), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(v1), vb1)), sx1));
                    }
                    if has_p1 {
                        let vb2 = vdupq_n_s32(c2 * a8.sum_a[2 * n_blk + kb]);
                        let sx2 = vdupq_n_f32(a8.sx[2 * n_blk + kb]);
                        let vb3 = if has_m3 { vdupq_n_s32(c2 * a8.sum_a[3 * n_blk + kb]) } else { vdupq_n_s32(0) };
                        let sx3 = if has_m3 { vdupq_n_f32(a8.sx[3 * n_blk + kb]) } else { vdupq_n_f32(0.0) };
                        for g in 0..4 {
                            let v2 = vuzp1q_s32(acc1[2 * g], acc1[2 * g + 1]);
                            let p2 = facc[2].as_mut_ptr().add(4 * g);
                            vst1q_f32(p2, vfmaq_f32(vld1q_f32(p2), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(v2), vb2)), sx2));
                            if has_m3 {
                                let v3 = vuzp2q_s32(acc1[2 * g], acc1[2 * g + 1]);
                                let p3 = facc[3].as_mut_ptr().add(4 * g);
                                vst1q_f32(p3, vfmaq_f32(vld1q_f32(p3), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(v3), vb3)), sx3));
                            }
                        }
                    }
                }

                let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                let s0 = vmulq_f32(vhu, vld1q_f32(sr_ptr));
                let s1 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4)));
                let s2 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(8)));
                let s3 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(12)));
                for m in 0..m_cnt {
                    let out_row = dst_f32.as_mut_ptr().add(m * y_stride + nt * 16);
                    let fp = facc[m].as_ptr();
                    vst1q_f32(out_row, vmulq_f32(vld1q_f32(fp), s0));
                    vst1q_f32(out_row.add(4), vmulq_f32(vld1q_f32(fp.add(4)), s1));
                    vst1q_f32(out_row.add(8), vmulq_f32(vld1q_f32(fp.add(8)), s2));
                    vst1q_f32(out_row.add(12), vmulq_f32(vld1q_f32(fp.add(12)), s3));
                }
            }
        } else {
            // General M >= 5 plain6 USMMLA path: unpack each `kb` block once into L1 `w_zipped`, reuse across all `m_pairs`.
            let mut w_zipped = WZipped([[[[0u8; 16]; 8]; 2]; 8]);
            thread_local! {
                static P6_FACC_TLS: core::cell::RefCell<Vec<[f32; 16]>> = const { core::cell::RefCell::new(Vec::new()) };
            }
            P6_FACC_TLS.with(|fcell| {
                let mut facc_vec = fcell.borrow_mut();
                facc_vec.resize(m_cnt, [0.0f32; 16]);
                for nt in nt_begin..nt_end {
                    let nt_base = base_ptr.add(nt * kt_total * 192);
                    facc_vec[..m_cnt].fill([0.0f32; 16]);
                    for kb in 0..n_blk {
                        let kt_base = kb * tiles_per_blk;
                        for sub in 0..tiles_per_blk {
                            let kt = kt_base + sub;
                            let tp = nt_base.add(kt * 192);
                            for q in 0..4 {
                                let lo0 = vld1q_u8(tp.add((2 * q) * 16));
                                let lo1 = vld1q_u8(tp.add((2 * q + 1) * 16));
                                let hi = vld1q_u8(tp.add(128 + q * 16));
                                let r0 = vreinterpretq_u64_u8(vorrq_u8(vandq_u8(lo0, v0f), vandq_u8(vshlq_n_u8::<4>(hi), v30)));
                                let r1 = vreinterpretq_u64_u8(vorrq_u8(vshrq_n_u8::<4>(lo0), vandq_u8(vshlq_n_u8::<2>(hi), v30)));
                                vst1q_u8(w_zipped.0[sub][0][2 * q].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(r0, r1)));
                                vst1q_u8(w_zipped.0[sub][1][2 * q].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(r0, r1)));
                                let r2 = vreinterpretq_u64_u8(vorrq_u8(vandq_u8(lo1, v0f), vandq_u8(hi, v30)));
                                let r3 = vreinterpretq_u64_u8(vorrq_u8(vshrq_n_u8::<4>(lo1), vandq_u8(vshrq_n_u8::<2>(hi), v30)));
                                vst1q_u8(w_zipped.0[sub][0][2 * q + 1].as_mut_ptr(), vreinterpretq_u8_u64(vzip1q_u64(r2, r3)));
                                vst1q_u8(w_zipped.0[sub][1][2 * q + 1].as_mut_ptr(), vreinterpretq_u8_u64(vzip2q_u64(r2, r3)));
                            }
                        }
                        let act_kb = a8.q8_mm2x8.as_ptr().add(kb * kb_stride);
                        for mp in 0..m_pairs {
                            let mut acc = [vdupq_n_s32(0); 8];
                            let act0 = act_kb.add(mp * blk_stride);
                            for sub in 0..tiles_per_blk {
                                let vb_h0 = vld1q_s8(act0.add((2 * sub) * 16));
                                for rp in 0..8 {
                                    acc[rp] = usmmla(acc[rp], vld1q_u8(w_zipped.0[sub][0][rp].as_ptr()), vb_h0);
                                }
                                let vb_h1 = vld1q_s8(act0.add((2 * sub + 1) * 16));
                                for rp in 0..8 {
                                    acc[rp] = usmmla(acc[rp], vld1q_u8(w_zipped.0[sub][1][rp].as_ptr()), vb_h1);
                                }
                            }
                            let m_a = 2 * mp;
                            let m_b = 2 * mp + 1;
                            let vb_a = vdupq_n_s32(c2 * a8.sum_a[m_a * n_blk + kb]);
                            let sx_a = vdupq_n_f32(a8.sx[m_a * n_blk + kb]);
                            let vb_b = if m_b < m_cnt { vdupq_n_s32(c2 * a8.sum_a[m_b * n_blk + kb]) } else { vdupq_n_s32(0) };
                            let sx_b = if m_b < m_cnt { vdupq_n_f32(a8.sx[m_b * n_blk + kb]) } else { vdupq_n_f32(0.0) };
                            for g in 0..4 {
                                let va = vuzp1q_s32(acc[2 * g], acc[2 * g + 1]);
                                let pa = facc_vec[m_a].as_mut_ptr().add(4 * g);
                                vst1q_f32(pa, vfmaq_f32(vld1q_f32(pa), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(va), vb_a)), sx_a));
                                if m_b < m_cnt {
                                    let vb = vuzp2q_s32(acc[2 * g], acc[2 * g + 1]);
                                    let pb = facc_vec[m_b].as_mut_ptr().add(4 * g);
                                    vst1q_f32(pb, vfmaq_f32(vld1q_f32(pb), vcvtq_f32_s32(vsubq_s32(vshlq_n_s32::<1>(vb), vb_b)), sx_b));
                                }
                            }
                        }
                    }
                    let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                    let s0 = vmulq_f32(vhu, vld1q_f32(sr_ptr));
                    let s1 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4)));
                    let s2 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(8)));
                    let s3 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(12)));
                    for m in 0..m_cnt {
                        let out_row = dst_f32.as_mut_ptr().add(m * y_stride + nt * 16);
                        let fp = facc_vec[m].as_ptr();
                        vst1q_f32(out_row, vmulq_f32(vld1q_f32(fp), s0));
                        vst1q_f32(out_row.add(4), vmulq_f32(vld1q_f32(fp.add(4)), s1));
                        vst1q_f32(out_row.add(8), vmulq_f32(vld1q_f32(fp.add(8)), s2));
                        vst1q_f32(out_row.add(12), vmulq_f32(vld1q_f32(fp.add(12)), s3));
                    }
                }
            });
        }
    }
    apply_output_epilogue(view, a8.m, dst_f32, y_stride, nt_begin, nt_end);
}

/// # Safety
/// Caller guarantees FEAT_I8MM and FEAT_DotProd.
#[target_feature(enable = "i8mm,dotprod")]
pub unsafe fn fitq2_i8mm_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let mut dummy = [];
    // SAFETY: i8mm+dotprod guaranteed by caller.
    unsafe {
        if a8.m == 1 {
            dispatch_code!(view.code_idx, usdot_m1_code, view, a8, dst, &mut dummy, nt_begin, nt_end);
        } else if a8.q8_mm2x8.len() >= a8.m_pairs * a8.k * 2 {
            dispatch_code!(view.code_idx, usmmla_code, view, a8, dst, y_stride, &mut dummy, nt_begin, nt_end);
        } else {
            dispatch_code!(view.code_idx, dotprod_code, view, a8, dst, y_stride, &mut dummy, nt_begin, nt_end);
        }
    }
    apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
}

/// Tiled FEAT_DotProd (`sdot`) GEMM for `M >= 2`: decodes each weight tile ONCE per `kb` into a 2 KiB L1D buffer
/// `w_s8[sub][row][16]` (already XOR'd with `0x80`), then reuses it across all `m` tokens in the block.
/// Exact integer equivalence with `dotprod_code` (0-bit identical).
#[target_feature(enable = "dotprod")]
unsafe fn dotprod_gemm_code<const CODE_IDX: usize, const RAW: bool>(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst_f32: &mut [f32],
    y_stride: usize,
    dst_raw: &mut [i32],
    nt_begin: usize,
    nt_end: usize,
) {
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let w_words = view.words_per_tile;
    let b = a8.a8_block;
    let n_blk = a8.blocks_per_row;
    let tiles_per_blk = b / 16;
    let c2 = view.centre_x2;
    let half_unit = 0.5f32 * view.unit;
    let tiles_ptr = view.tiles_u32().as_ptr();
    let m_cnt = a8.m;

    #[repr(align(64))]
    struct AlignedW([[[i8; 16]; 16]; 8]);
    let mut w_buf = AlignedW([[[0i8; 16]; 16]; 8]);

    thread_local! {
        static DP_FACC_TLS: core::cell::RefCell<Vec<[f32; 16]>> = const { core::cell::RefCell::new(Vec::new()) };
        static DP_RAW_TLS: core::cell::RefCell<Vec<[i32; 16]>> = const { core::cell::RefCell::new(Vec::new()) };
    }

    DP_FACC_TLS.with(|fcell| {
        DP_RAW_TLS.with(|rcell| {
            let mut facc_vec = fcell.borrow_mut();
            let mut raw_vec = rcell.borrow_mut();
            if RAW {
                raw_vec.resize(m_cnt, [0i32; 16]);
            } else {
                facc_vec.resize(m_cnt, [0.0f32; 16]);
            }
            // SAFETY: bounds checked by Fitq2View::parse & Fitq2A8.
            unsafe {
                let vk0 = vld1q_u32(K_FITQ_K0_MUL.0.as_ptr());
                let vk1 = vld1q_u32(K_FITQ_K1_MUL.0.as_ptr());
                let v0f = vdupq_n_u8(0x0F);
                let v80 = vdupq_n_u8(0x80);
                let vhu = vdupq_n_f32(half_unit);

                for nt in nt_begin..nt_end {
                    let nt_tiles = tiles_ptr.add(nt * kt_total * w_words);
                    let is_last_nt = nt + 1 == nt_total;
                    if RAW {
                        raw_vec[..m_cnt].fill([0i32; 16]);
                    } else {
                        facc_vec[..m_cnt].fill([0.0f32; 16]);
                    }

                    for kb in 0..n_blk {
                        let kt_base = kb * tiles_per_blk;
                        let hot_subs = if needs_tail_guard(CODE_IDX) && is_last_nt && kb + 1 == n_blk {
                            tiles_per_blk - 1
                        } else {
                            tiles_per_blk
                        };
                        for sub in 0..hot_subs {
                            let kt = kt_base + sub;
                            let tw = nt_tiles.add(kt * w_words);
                            prefetch_tile(tw, kt, kt_total, w_words);
                            decode_tile_pairs_neon::<CODE_IDX, false>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                                vst1q_s8(w_buf.0[sub][2 * rp].as_mut_ptr(), vreinterpretq_s8_u8(veorq_u8(r0, v80)));
                                vst1q_s8(w_buf.0[sub][2 * rp + 1].as_mut_ptr(), vreinterpretq_s8_u8(veorq_u8(r1, v80)));
                            });
                        }
                        if needs_tail_guard(CODE_IDX) && hot_subs < tiles_per_blk {
                            let sub = tiles_per_blk - 1;
                            let kt = kt_base + sub;
                            let tw = nt_tiles.add(kt * w_words);
                            decode_tile_pairs_neon::<CODE_IDX, true>(tw, vk0, vk1, v0f, |rp, r0, r1| {
                                vst1q_s8(w_buf.0[sub][2 * rp].as_mut_ptr(), vreinterpretq_s8_u8(veorq_u8(r0, v80)));
                                vst1q_s8(w_buf.0[sub][2 * rp + 1].as_mut_ptr(), vreinterpretq_s8_u8(veorq_u8(r1, v80)));
                            });
                        }

                        for m in 0..m_cnt {
                            let a_ptr = a8.q8_linear.as_ptr().add(m * k + kt_base * 16);
                            let mut acc = [vdupq_n_s32(0); 16];
                            for sub in 0..tiles_per_blk {
                                let vx = vld1q_s8(a_ptr.add(sub * 16));
                                let wp = w_buf.0[sub].as_ptr();
                                for r in 0..16 {
                                    acc[r] = sdot(acc[r], vld1q_s8((*wp.add(r)).as_ptr()), vx);
                                }
                            }
                            let sa = a8.sum_a[m * n_blk + kb];
                            let v128sa = vdupq_n_s32(128 * sa);
                            let vbias = vdupq_n_s32(c2 * sa);
                            let vsx = vdupq_n_f32(a8.sx[m * n_blk + kb]);
                            for g in 0..4 {
                                let p01 = vpaddq_s32(acc[4 * g], acc[4 * g + 1]);
                                let p23 = vpaddq_s32(acc[4 * g + 2], acc[4 * g + 3]);
                                let sum_v = vaddq_s32(vpaddq_s32(p01, p23), v128sa);
                                if RAW {
                                    let p = raw_vec[m].as_mut_ptr().add(4 * g);
                                    vst1q_s32(p, vaddq_s32(vld1q_s32(p), sum_v));
                                } else {
                                    let diff = vsubq_s32(vshlq_n_s32::<1>(sum_v), vbias);
                                    let p = facc_vec[m].as_mut_ptr().add(4 * g);
                                    vst1q_f32(p, vfmaq_f32(vld1q_f32(p), vcvtq_f32_s32(diff), vsx));
                                }
                            }
                        }
                    }

                    if RAW {
                        for m in 0..m_cnt {
                            dst_raw[m * n + nt * 16..m * n + (nt + 1) * 16].copy_from_slice(&raw_vec[m]);
                        }
                    } else {
                        let sr_ptr = view.srow_f32.as_ptr().add(nt * 16);
                        let vsr0 = vmulq_f32(vhu, vld1q_f32(sr_ptr));
                        let vsr1 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(4)));
                        let vsr2 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(8)));
                        let vsr3 = vmulq_f32(vhu, vld1q_f32(sr_ptr.add(12)));
                        for m in 0..m_cnt {
                            let out_p = dst_f32.as_mut_ptr().add(m * y_stride + nt * 16);
                            let fp = facc_vec[m].as_ptr();
                            vst1q_f32(out_p, vmulq_f32(vld1q_f32(fp), vsr0));
                            vst1q_f32(out_p.add(4), vmulq_f32(vld1q_f32(fp.add(4)), vsr1));
                            vst1q_f32(out_p.add(8), vmulq_f32(vld1q_f32(fp.add(8)), vsr2));
                            vst1q_f32(out_p.add(12), vmulq_f32(vld1q_f32(fp.add(12)), vsr3));
                        }
                    }
                }
            }
        });
    });
}

/// # Safety
/// Caller guarantees FEAT_DotProd.
#[target_feature(enable = "dotprod")]
pub unsafe fn fitq2_dotprod_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let mut dummy = [];
    // SAFETY: dotprod guaranteed by caller.
    unsafe {
        if a8.m >= 2 && a8.a8_block / 16 <= 8 {
            dispatch_code!(view.code_idx, dotprod_gemm_code, view, a8, dst, y_stride, &mut dummy, nt_begin, nt_end);
        } else {
            dispatch_code!(view.code_idx, dotprod_code, view, a8, dst, y_stride, &mut dummy, nt_begin, nt_end);
        }
    }
    apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
}

/// Exact integer `u8 * s8 -> s32` parity entrypoint for FEAT_I8MM (`usdot` M=1 / `usmmla` M>=2).
///
/// # Safety
/// Caller guarantees FEAT_I8MM and FEAT_DotProd.
#[target_feature(enable = "i8mm,dotprod")]
pub unsafe fn fitq2_raw_mac_i8mm_s32(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) {
    let mut dummy = [];
    // SAFETY: i8mm+dotprod guaranteed by caller.
    unsafe {
        if a8.m == 1 {
            dispatch_code!(RAW view.code_idx, usdot_m1_code, view, a8, &mut dummy, out_s32, 0, view.rows_n / 16);
        } else if a8.q8_mm2x8.len() >= a8.m_pairs * a8.k * 2 {
            dispatch_code!(RAW view.code_idx, usmmla_code, view, a8, &mut dummy, view.rows_n, out_s32, 0, view.rows_n / 16);
        } else {
            dispatch_code!(RAW view.code_idx, dotprod_code, view, a8, &mut dummy, view.rows_n, out_s32, 0, view.rows_n / 16);
        }
    }
}

/// Exact integer `u8 * s8 -> s32` parity entrypoint for FEAT_DotProd (`sdot`).
///
/// # Safety
/// Caller guarantees FEAT_DotProd.
#[target_feature(enable = "dotprod")]
pub unsafe fn fitq2_raw_mac_dotprod_s32(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) {
    let mut dummy = [];
    // SAFETY: dotprod guaranteed by caller.
    unsafe {
        if a8.m >= 2 && a8.a8_block / 16 <= 8 {
            dispatch_code!(RAW view.code_idx, dotprod_gemm_code, view, a8, &mut dummy, view.rows_n, out_s32, 0, view.rows_n / 16);
        } else {
            dispatch_code!(RAW view.code_idx, dotprod_code, view, a8, &mut dummy, view.rows_n, out_s32, 0, view.rows_n / 16);
        }
    }
}
