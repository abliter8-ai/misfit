//! fitq2.rs - FITQ 2.0 SWAR 16-code tile decoder, Hadamard-128 activation packer, zero-copy FTQ2 slab parser,
//! scalar reference oracle, and FP32/FP64 dequantizers (for Hexagon NPU Q8_0 upload and parity verification).
//!
//! Layout matches Snapdragon `FTQ2` v2 (`[N/16, K/16, words_per_tile]` output-tile-major u32 stream) with zero
//! lookup tables. Runtime dispatch routes to ARMv8.6 `i8mm+dotprod` (`usdot`/`usmmla`), ARMv8.4 `dotprod` (`sdot`),
//! or portable scalar.

use crate::Groups32;

/// ToRc/internal type ID for FITQ 2.0 `FTQ2` matrix slabs (distinct from all ggml types 0..=42).
pub const TY_FITQ2: u32 = 100;
/// `"FTQ2"` little-endian magic at offset 0 of every matrix slab.
pub const FITQ2_MAGIC: u32 = 0x3251_5446;
/// `"FQ2P"` little-endian magic for paired expert slabs.
pub const FITQ2_PAIR_MAGIC: u32 = 0x5032_5146;
pub const FITQ2_VERSION: u16 = 2;
pub const FITQ2_SWIZZLE_ORYON_NT_KT_V1: u16 = 1;
/// Bit 0 in `flags`: permute `[24, 3, block]` -> `[3, 24, block]` on output rows.
pub const FITQ2_FLAG_REORDER_DELTANET_24X3: u32 = 1;
/// Bit 1 in `flags`: permute `[12, 3, block]` -> `[3, 12, block]` on output rows (TP=2 half of 24-head GDP).
pub const FITQ2_FLAG_REORDER_DELTANET_12X3: u32 = 2;
/// Mask of any DeltaNet `[heads, 3, block] -> [3, heads, block]` output row permutation flag.
pub const FITQ2_FLAG_REORDER_MASK: u32 = FITQ2_FLAG_REORDER_DELTANET_24X3 | FITQ2_FLAG_REORDER_DELTANET_12X3;

pub const CODE_FQ0P5: i32 = 20050;
pub const CODE_FQ0P75: i32 = 20075;
pub const CODE_FQ1: i32 = 20100;
pub const CODE_FQ1P25: i32 = 20125;
pub const CODE_FQ1P5: i32 = 20150;
pub const CODE_FQ1P75: i32 = 20175;
pub const CODE_FQ2: i32 = 2020;
pub const CODE_FQ2P5: i32 = 10325;
pub const CODE_FQ3: i32 = 2030;
pub const CODE_FQ3P5: i32 = 10235;
pub const CODE_FQ4: i32 = 4;
pub const CODE_FQ4P5: i32 = 10345;
pub const CODE_FQ5: i32 = 1035;
pub const CODE_FQ5P5: i32 = 10355;
pub const CODE_FQ6: i32 = 1046;
pub const CODE_PLAIN8: i32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeMeta {
    pub code_id: i32,
    pub k_x4: u16,
    pub words_u32: u16,
    pub centre_x2: i16,
    pub unit_bits: u32,
    pub name: &'static str,
}

pub const CODE_TABLE: [CodeMeta; 16] = [
    CodeMeta { code_id: CODE_FQ0P5, k_x4: 2, words_u32: 4, centre_x2: 3, unit_bits: 0x3F40_BFF2, name: "fq0p5" },
    CodeMeta { code_id: CODE_FQ0P75, k_x4: 3, words_u32: 6, centre_x2: 2, unit_bits: 0x3FA4_3882, name: "fq0p75" },
    CodeMeta { code_id: CODE_FQ1, k_x4: 4, words_u32: 8, centre_x2: 15, unit_bits: 0x3E56_958A, name: "fq1" },
    CodeMeta { code_id: CODE_FQ1P25, k_x4: 5, words_u32: 10, centre_x2: 30, unit_bits: 0x3E18_AD25, name: "fq1p25" },
    CodeMeta { code_id: CODE_FQ1P5, k_x4: 6, words_u32: 12, centre_x2: 30, unit_bits: 0x3E19_EED5, name: "fq1p5" },
    CodeMeta { code_id: CODE_FQ1P75, k_x4: 7, words_u32: 14, centre_x2: 30, unit_bits: 0x3E24_ED9B, name: "fq1p75" },
    CodeMeta { code_id: CODE_FQ2, k_x4: 8, words_u32: 16, centre_x2: 45, unit_bits: 0x3E00_4030, name: "fq2" },
    CodeMeta { code_id: CODE_FQ2P5, k_x4: 10, words_u32: 20, centre_x2: 45, unit_bits: 0x3E05_617A, name: "fq2p5" },
    CodeMeta { code_id: CODE_FQ3, k_x4: 12, words_u32: 24, centre_x2: 38, unit_bits: 0x3E18_A01C, name: "fq3" },
    CodeMeta { code_id: CODE_FQ3P5, k_x4: 14, words_u32: 28, centre_x2: 42, unit_bits: 0x3E14_F4B8, name: "fq3p5" },
    CodeMeta { code_id: CODE_FQ4, k_x4: 16, words_u32: 32, centre_x2: 57, unit_bits: 0x3DF6_2ACF, name: "fq4" },
    CodeMeta { code_id: CODE_FQ4P5, k_x4: 18, words_u32: 36, centre_x2: 57, unit_bits: 0x3DFC_E181, name: "fq4p5" },
    CodeMeta { code_id: CODE_FQ5, k_x4: 20, words_u32: 40, centre_x2: 229, unit_bits: 0x3D07_3D59, name: "fq5" },
    CodeMeta { code_id: CODE_FQ5P5, k_x4: 22, words_u32: 44, centre_x2: 195, unit_bits: 0x3D1D_DC2B, name: "fq5p5" },
    CodeMeta { code_id: CODE_FQ6, k_x4: 24, words_u32: 48, centre_x2: 240, unit_bits: 0x3D11_6618, name: "fq6" },
    CodeMeta { code_id: CODE_PLAIN8, k_x4: 32, words_u32: 64, centre_x2: 256, unit_bits: 0x3F80_0000, name: "plain8" },
];

#[inline(always)]
pub const fn code_index(code_id: i32) -> Option<usize> {
    Some(match code_id {
        CODE_FQ0P5 => 0,
        CODE_FQ0P75 => 1,
        CODE_FQ1 => 2,
        CODE_FQ1P25 => 3,
        CODE_FQ1P5 => 4,
        CODE_FQ1P75 => 5,
        CODE_FQ2 => 6,
        CODE_FQ2P5 => 7,
        CODE_FQ3 => 8,
        CODE_FQ3P5 => 9,
        CODE_FQ4 => 10,
        CODE_FQ4P5 => 11,
        CODE_FQ5 => 12,
        CODE_FQ5P5 => 13,
        CODE_FQ6 => 14,
        CODE_PLAIN8 => 15,
        _ => return None,
    })
}

pub const K0_MUL: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
pub const K1_MUL: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

#[inline(always)]
const fn fshl32(hi: u32, lo: u32, r: usize) -> u32 {
    if r == 0 { hi } else { (hi << r) | (lo >> (32 - r)) }
}

/// Decodes one output row `f` (0..16) of a V=4 split-trellis tile into 4 packed u32 words (16 u8 values).
#[inline(always)]
fn split_v4_row<
    const L_BITS: usize,
    const KS_C: usize,
    const F_BITS: usize,
    const N_NIBBLES: usize,
    const SC: u32,
    const DELTA: u32,
>(
    w: &[u32],
    f: usize,
) -> [u32; 4] {
    let wc = 2 * KS_C;
    let total_bits = 32 * wc;
    let mut out = [0u32; 4];
    for (i, dst) in out.iter_mut().enumerate() {
        let t = 4 * f + i;
        let b = (((t + 1) * KS_C) as isize - 32).rem_euclid(total_bits as isize) as usize;
        let i0 = b >> 5;
        let r = b & 31;
        let mut x = fshl32(w[i0], w[(i0 + 1) % wc], r);
        if L_BITS < 32 {
            x &= (1u32 << L_BITS) - 1;
        }
        let a = x.wrapping_mul(K0_MUL[t & 3]);
        let mut c = a.wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F));
        if N_NIBBLES == 3 {
            let b_w = x.wrapping_mul(K1_MUL[t & 3]);
            c = c.wrapping_add(b_w & 0x0F0F_0F0F);
        } else if N_NIBBLES == 4 {
            let b_w = x.wrapping_mul(K1_MUL[t & 3]);
            c = c.wrapping_add(b_w.wrapping_sub(15u32.wrapping_mul((b_w >> 4) & 0x0F0F_0F0F)));
        }
        if F_BITS == 0 {
            *dst = if SC == 1 { c } else { SC.wrapping_mul(c) };
        } else {
            let fv = match F_BITS {
                1 => {
                    let wf = w[wc + (t >> 3)];
                    (wf >> (t & 7)) & 0x0101_0101
                }
                2 => {
                    let wf = w[wc + (t >> 2)];
                    (wf >> (2 * (t & 3))) & 0x0303_0303
                }
                3 => {
                    let g = t >> 3;
                    let s = t & 7;
                    let u0 = w[wc + 3 * g];
                    let u1 = w[wc + 3 * g + 1];
                    let u2 = w[wc + 3 * g + 2];
                    match s {
                        0 => u0 & 0x0707_0707,
                        1 => (u0 >> 3) & 0x0707_0707,
                        2 => u1 & 0x0707_0707,
                        3 => (u1 >> 3) & 0x0707_0707,
                        4 => u2 & 0x0707_0707,
                        5 => (u2 >> 3) & 0x0707_0707,
                        6 => ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404),
                        _ => ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606),
                    }
                }
                4 => {
                    let wf = w[wc + (t >> 1)];
                    if (t & 1) != 0 { (wf >> 4) & 0x0F0F_0F0F } else { wf & 0x0F0F_0F0F }
                }
                _ => 0,
            };
            *dst = if SC == 1 {
                c.wrapping_add(DELTA.wrapping_mul(fv))
            } else {
                SC.wrapping_mul(c).wrapping_add(DELTA.wrapping_mul(fv))
            };
        }
    }
    out
}

#[inline(always)]
fn trellis_v8_row<const KS: usize, const Q2: bool>(w: &[u32], f: usize) -> [u32; 4] {
    let words = KS;
    let total_bits = 32 * words;
    let mut out = [0u32; 4];
    for h in 0..2 {
        let t = 2 * f + h;
        let b = (((t + 1) * KS) as isize - 32).rem_euclid(total_bits as isize) as usize;
        let i0 = b >> 5;
        let r = b & 31;
        let x = fshl32(w[i0], w[(i0 + 1) % words], r);
        let a = x.wrapping_mul(K0_MUL[t & 3]);
        if Q2 {
            let b_w = x.wrapping_mul(K1_MUL[t & 3]);
            out[2 * h] = a.wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F));
            out[2 * h + 1] = b_w.wrapping_sub(15u32.wrapping_mul((b_w >> 4) & 0x0F0F_0F0F));
        } else {
            out[2 * h] = a & 0x0F0F_0F0F;
            out[2 * h + 1] = (a >> 4) & 0x0F0F_0F0F;
        }
    }
    out
}

#[inline(always)]
fn trellis_v16_row<const KS: usize, const TERN: bool>(w: &[u32], f: usize) -> [u32; 4] {
    let words = KS / 2;
    let total_bits = 32 * words;
    let b = (((f + 1) * KS) as isize - 32).rem_euclid(total_bits as isize) as usize;
    let i0 = b >> 5;
    let r = b & 31;
    let x = fshl32(w[i0], w[(i0 + 1) % words], r);
    let a = x.wrapping_mul(K0_MUL[f & 3]);
    let s = if TERN { a.wrapping_sub((a >> 1) & 0x5555_5555) } else { a };
    [s & 0x0303_0303, (s >> 2) & 0x0303_0303, (s >> 4) & 0x0303_0303, (s >> 6) & 0x0303_0303]
}

/// Decodes one output row `f` (0..16) of a 16x16 FITQ 2.0 tile by `code_idx` (0..16).
#[inline(always)]
pub fn decode_row_u32_idx<const CODE_IDX: usize>(tw: &[u32], f: usize) -> [u32; 4] {
    match CODE_IDX {
        0 => trellis_v16_row::<8, false>(tw, f),
        1 => trellis_v16_row::<12, true>(tw, f),
        2 => trellis_v8_row::<8, false>(tw, f),
        3 => trellis_v8_row::<10, true>(tw, f),
        4 => trellis_v8_row::<12, true>(tw, f),
        5 => split_v4_row::<32, 7, 0, 2, 1, 0>(tw, f),
        6 => split_v4_row::<32, 8, 0, 3, 1, 0>(tw, f),
        7 => split_v4_row::<32, 10, 0, 3, 1, 0>(tw, f),
        8 => split_v4_row::<32, 8, 1, 2, 1, 8>(tw, f),
        9 => split_v4_row::<24, 6, 2, 2, 1, 4>(tw, f),
        10 => split_v4_row::<32, 8, 2, 3, 1, 4>(tw, f),
        11 => split_v4_row::<32, 10, 2, 3, 1, 4>(tw, f),
        12 => split_v4_row::<32, 8, 3, 3, 4, 7>(tw, f),
        13 => split_v4_row::<24, 6, 4, 3, 3, 4>(tw, f),
        14 => split_v4_row::<32, 8, 4, 4, 3, 4>(tw, f),
        15 => [tw[4 * f], tw[4 * f + 1], tw[4 * f + 2], tw[4 * f + 3]],
        _ => [0; 4],
    }
}

#[inline(always)]
pub fn decode_row_u32(code_idx: usize, tw: &[u32], f: usize) -> [u32; 4] {
    match code_idx {
        0 => decode_row_u32_idx::<0>(tw, f),
        1 => decode_row_u32_idx::<1>(tw, f),
        2 => decode_row_u32_idx::<2>(tw, f),
        3 => decode_row_u32_idx::<3>(tw, f),
        4 => decode_row_u32_idx::<4>(tw, f),
        5 => decode_row_u32_idx::<5>(tw, f),
        6 => decode_row_u32_idx::<6>(tw, f),
        7 => decode_row_u32_idx::<7>(tw, f),
        8 => decode_row_u32_idx::<8>(tw, f),
        9 => decode_row_u32_idx::<9>(tw, f),
        10 => decode_row_u32_idx::<10>(tw, f),
        11 => decode_row_u32_idx::<11>(tw, f),
        12 => decode_row_u32_idx::<12>(tw, f),
        13 => decode_row_u32_idx::<13>(tw, f),
        14 => decode_row_u32_idx::<14>(tw, f),
        15 => decode_row_u32_idx::<15>(tw, f),
        _ => [0; 4],
    }
}

/// Decodes a full 16x16 FITQ 2.0 tile into 256 u8 values in row-major `[16 out][16 in]` order.
pub fn decode_tile_u8(code_idx: usize, tw: &[u32], out: &mut [u8; 256]) {
    for f in 0..16 {
        let a = decode_row_u32(code_idx, tw, f);
        for (i, &v) in a.iter().enumerate() {
            out[16 * f + 4 * i..16 * f + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// Validated zero-copy view over an `FTQ2` matrix slab.
#[derive(Clone, Copy)]
pub struct Fitq2View<'a> {
    pub code_id: i32,
    pub code_idx: usize,
    pub rows_n: usize,
    pub cols_k: usize,
    pub words_per_tile: usize,
    pub centre_x2: i32,
    pub unit: f32,
    pub rot_in: usize,
    pub rot_out: usize,
    pub flags: u32,
    pub suh_bits: Option<&'a [u32]>,
    pub svh_bits: Option<&'a [u32]>,
    pub svh_zero: Option<&'a [u32]>,
    pub srow_f32: &'a [f32],
    pub tiles_bytes: &'a [u8],
}

#[inline(always)]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline(always)]
fn rd_i16(b: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([b[off], b[off + 1]])
}
#[inline(always)]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}
#[inline(always)]
fn rd_i32(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline(always)]
pub fn read_bit_u32(bits: Option<&[u32]>, idx: usize) -> bool {
    match bits {
        Some(s) => ((s[idx >> 5] >> (idx & 31)) & 1) != 0,
        None => false,
    }
}

/// SAFETY helper for unaligned/aligned byte slices read as LE `u32`/`f32` (slabs are 64-byte aligned when packed,
/// but we verify alignment before taking `&[u32]` / `&[f32]`).
fn slice_u32(b: &[u8], off: usize, count: usize) -> Option<&[u32]> {
    let bytes = count.checked_mul(4)?;
    let end = off.checked_add(bytes)?;
    let s = b.get(off..end)?;
    if !(s.as_ptr() as usize).is_multiple_of(4) {
        return None;
    }
    // SAFETY: length is count*4, pointer is 4-byte aligned, u32 accepts any bit pattern.
    Some(unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<u32>(), count) })
}

fn slice_f32(b: &[u8], off: usize, count: usize) -> Option<&[f32]> {
    let bytes = count.checked_mul(4)?;
    let end = off.checked_add(bytes)?;
    let s = b.get(off..end)?;
    if !(s.as_ptr() as usize).is_multiple_of(4) {
        return None;
    }
    // SAFETY: length is count*4, pointer is 4-byte aligned, f32 accepts any bit pattern.
    Some(unsafe { core::slice::from_raw_parts(s.as_ptr().cast::<f32>(), count) })
}

impl<'a> Fitq2View<'a> {
    /// Validates a 64-byte `FTQ2` header and returns a zero-copy view into `slab`.
    pub fn parse(slab: &'a [u8]) -> Option<Self> {
        if slab.len() < 64 {
            return None;
        }
        let magic = rd_u32(slab, 0);
        let version = rd_u16(slab, 4);
        let swizzle = rd_u16(slab, 6);
        if magic != FITQ2_MAGIC || version != FITQ2_VERSION || swizzle != FITQ2_SWIZZLE_ORYON_NT_KT_V1 {
            return None;
        }
        let code_id = rd_i32(slab, 8);
        let code_idx = code_index(code_id)?;
        let meta = CODE_TABLE[code_idx];
        let rows_n = rd_u32(slab, 12) as usize;
        let cols_k = rd_u32(slab, 16) as usize;
        let words_per_tile = rd_u16(slab, 20) as usize;
        let centre_x2 = rd_i16(slab, 22) as i32;
        let unit = f32::from_bits(rd_u32(slab, 24));
        let rot_in = rd_u16(slab, 28) as usize;
        let rot_out = rd_u16(slab, 30) as usize;
        let off_suh = rd_u32(slab, 32) as usize;
        let off_svh = rd_u32(slab, 36) as usize;
        let off_svh_zero = rd_u32(slab, 40) as usize;
        let off_srow = rd_u32(slab, 44) as usize;
        let off_tiles = rd_u32(slab, 48) as usize;
        let total_bytes = rd_u32(slab, 52) as usize;
        let flags = rd_u32(slab, 60);

        if rows_n == 0 || cols_k == 0 || !rows_n.is_multiple_of(16) || !cols_k.is_multiple_of(16) {
            return None;
        }
        if words_per_tile != meta.words_u32 as usize || total_bytes > slab.len() || total_bytes < 64 {
            return None;
        }
        let bound = &slab[..total_bytes];
        let suh_words = cols_k.div_ceil(32);
        let svh_words = rows_n.div_ceil(32);
        let suh_bits = if off_suh != 0 { Some(slice_u32(bound, off_suh, suh_words)?) } else { None };
        let svh_bits = if off_svh != 0 { Some(slice_u32(bound, off_svh, svh_words)?) } else { None };
        let svh_zero = if off_svh_zero != 0 { Some(slice_u32(bound, off_svh_zero, svh_words)?) } else { None };
        let srow_f32 = slice_f32(bound, off_srow, rows_n)?;
        let tile_u32_len = (rows_n / 16).checked_mul(cols_k / 16)?.checked_mul(words_per_tile)?;
        let tile_byte_len = tile_u32_len.checked_mul(4)?;
        let tiles_end = off_tiles.checked_add(tile_byte_len)?;
        let tiles_bytes = bound.get(off_tiles..tiles_end)?;
        if !(tiles_bytes.as_ptr() as usize).is_multiple_of(4) {
            return None;
        }
        Some(Fitq2View {
            code_id,
            code_idx,
            rows_n,
            cols_k,
            words_per_tile,
            centre_x2,
            unit,
            rot_in,
            rot_out,
            flags,
            suh_bits,
            svh_bits,
            svh_zero,
            srow_f32,
            tiles_bytes,
        })
    }

    #[inline(always)]
    pub fn tiles_u32(&self) -> &'a [u32] {
        // SAFETY: parse() verified 4-byte alignment and length is a multiple of 4.
        unsafe { core::slice::from_raw_parts(self.tiles_bytes.as_ptr().cast::<u32>(), self.tiles_bytes.len() / 4) }
    }
}

/// Returns the block size used for dynamic A8 activation quantization (matches `choose_a8_block`).
#[inline]
pub fn choose_a8_block(k: usize, rot_in: usize) -> usize {
    if (16..=128).contains(&rot_in) && k.is_multiple_of(rot_in) {
        return rot_in;
    }
    if k.is_multiple_of(128) {
        128
    } else if k.is_multiple_of(64) {
        64
    } else if k.is_multiple_of(32) {
        32
    } else {
        16
    }
}

/// Normalized Sylvester Walsh-Hadamard transform in-place (`1 / sqrt(block_size)`).
pub fn hadamard_f32_scalar(x: &mut [f32], block_size: usize) {
    if block_size <= 1 {
        return;
    }
    let mut h = 1;
    while h < block_size {
        let step = h << 1;
        let mut i = 0;
        while i < block_size {
            for j in i..i + h {
                let u = x[j];
                let v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    let inv_sqrt = 1.0f32 / (block_size as f32).sqrt();
    for v in &mut x[..block_size] {
        *v *= inv_sqrt;
    }
}

/// Selected FITQ 2.0 execution backend (resolved once outside hot loops).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fitq2Backend {
    Scalar,
    NeonDotProd,
    NeonI8mm,
    X86Avx2,
    X86AvxVnni,
    X86Avx512Vnni,
    Hip,
    Metal,
    Cuda,
}

impl Fitq2Backend {
    pub const fn name(self) -> &'static str {
        match self {
            Fitq2Backend::Scalar => "scalar",
            Fitq2Backend::NeonDotProd => "neon-dotprod",
            Fitq2Backend::NeonI8mm => "neon-i8mm",
            Fitq2Backend::X86Avx2 => "x86-avx2",
            Fitq2Backend::X86AvxVnni => "x86-avx-vnni",
            Fitq2Backend::X86Avx512Vnni => "x86-avx512-vnni",
            Fitq2Backend::Hip => "hip",
            Fitq2Backend::Metal => "metal",
            Fitq2Backend::Cuda => "cuda",
        }
    }
}

/// Resolved backend capabilities and fallback provenance for FITQ 2.0 execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fitq2BackendInfo {
    pub selected: Fitq2Backend,
    pub compiled_hip: bool,
    pub hip_available: bool,
    pub hip_device_name: Option<String>,
    pub hip_arch: Option<String>,
    pub fallback_reason: Option<String>,
}

fn best_cpu_backend() -> Fitq2Backend {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod") {
            return Fitq2Backend::NeonI8mm;
        }
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return Fitq2Backend::NeonDotProd;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        let vnni_allowed = !crate::switches::is("TORC_VNNI", "0");
        // Zen 5 exposes both avxvnni and avx512vnni; prefer 512-bit AVX-512 VNNI over 256-bit AVX-VNNI.
        if vnni_allowed
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return Fitq2Backend::X86Avx512Vnni;
        }
        if vnni_allowed
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("avxvnni")
        {
            return Fitq2Backend::X86AvxVnni;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return Fitq2Backend::X86Avx2;
        }
    }
    Fitq2Backend::Scalar
}

fn probe_hip() -> (bool, Option<String>, Option<String>, Option<String>) {
    #[cfg(fitq2_hip)]
    {
        match crate::hip::device_info() {
            Ok(info) => (true, Some(info.name), Some(info.arch), None),
            Err(e) => (false, None, None, Some(e)),
        }
    }
    #[cfg(not(fitq2_hip))]
    {
        (false, None, None, Some("binary compiled without --features hip".to_string()))
    }
}

/// Resolves a FITQ 2.0 backend explicitly or from `TORC_FITQ2_BACKEND` (`MISFIT_FITQ2_BACKEND`).
///
/// Explicit backend requests never fall back silently: if a requested backend is not compiled or
/// not supported on the current hardware, this returns `Err(diagnostic)`.
pub fn resolve_backend(requested: Option<&str>) -> Result<Fitq2BackendInfo, String> {
    let env_req;
    let raw = match requested {
        Some(s) => s,
        None => {
            env_req = crate::switches::get("TORC_FITQ2_BACKEND");
            env_req.as_deref().unwrap_or("auto")
        }
    };
    let req = raw.trim().to_ascii_lowercase();
    let compiled_hip = cfg!(fitq2_hip);

    if req.is_empty() || req == "auto" {
        if crate::switches::on("TORC_HIP") {
            let (hip_ok, hip_name, hip_arch, hip_err) = probe_hip();
            if hip_ok {
                return Ok(Fitq2BackendInfo {
                    selected: Fitq2Backend::Hip,
                    compiled_hip,
                    hip_available: true,
                    hip_device_name: hip_name,
                    hip_arch,
                    fallback_reason: None,
                });
            }
            return Ok(Fitq2BackendInfo {
                selected: best_cpu_backend(),
                compiled_hip,
                hip_available: false,
                hip_device_name: None,
                hip_arch: None,
                fallback_reason: hip_err,
            });
        }
        return Ok(Fitq2BackendInfo {
            selected: best_cpu_backend(),
            compiled_hip,
            hip_available: false,
            hip_device_name: None,
            hip_arch: None,
            fallback_reason: None,
        });
    }

    let cpu_info = |selected: Fitq2Backend| Fitq2BackendInfo {
        selected,
        compiled_hip,
        hip_available: false,
        hip_device_name: None,
        hip_arch: None,
        fallback_reason: None,
    };

    match req.as_str() {
        "scalar" => Ok(cpu_info(Fitq2Backend::Scalar)),
        "neon-dotprod" => {
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return Ok(cpu_info(Fitq2Backend::NeonDotProd));
            }
            Err("requested FITQ2 backend 'neon-dotprod' is not supported on this CPU".to_string())
        }
        "neon-i8mm" => {
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod") {
                return Ok(cpu_info(Fitq2Backend::NeonI8mm));
            }
            Err("requested FITQ2 backend 'neon-i8mm' requires aarch64 FEAT_I8MM + FEAT_DotProd".to_string())
        }
        "avx2" | "x86-avx2" => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                return Ok(cpu_info(Fitq2Backend::X86Avx2));
            }
            Err("requested FITQ2 backend 'x86-avx2' requires x86_64 AVX2 + FMA".to_string())
        }
        "avx-vnni" | "avxvnni" | "x86-avx-vnni" => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("avxvnni")
            {
                return Ok(cpu_info(Fitq2Backend::X86AvxVnni));
            }
            Err("requested FITQ2 backend 'x86-avx-vnni' requires x86_64 AVX2 + FMA + AVX-VNNI".to_string())
        }
        "avx512" | "avx512vnni" | "avx512-vnni" | "x86-avx512-vnni" => {
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                return Ok(cpu_info(Fitq2Backend::X86Avx512Vnni));
            }
            Err(
                "requested FITQ2 backend 'x86-avx512-vnni' requires x86_64 AVX-512 F/BW/VL/VNNI"
                    .to_string(),
            )
        }
        "hip" => {
            #[cfg(fitq2_hip)]
            {
                let info = crate::hip::device_info()?;
                Ok(Fitq2BackendInfo {
                    selected: Fitq2Backend::Hip,
                    compiled_hip: true,
                    hip_available: true,
                    hip_device_name: Some(info.name),
                    hip_arch: Some(info.arch),
                    fallback_reason: None,
                })
            }
            #[cfg(not(fitq2_hip))]
            {
                Err("requested FITQ2 backend 'hip' is unavailable: binary was built without --features hip".to_string())
            }
        }
        "metal" => {
            #[cfg(fitq2_metal)]
            {
                let info = crate::metal::device_info()?;
                Ok(Fitq2BackendInfo {
                    selected: Fitq2Backend::Metal,
                    compiled_hip,
                    hip_available: false,
                    hip_device_name: Some(info.name),
                    hip_arch: Some("apple-metal".to_string()),
                    fallback_reason: None,
                })
            }
            #[cfg(not(fitq2_metal))]
            {
                Err("requested FITQ2 backend 'metal' is unavailable: binary was built without --features metal".to_string())
            }
        }
        "cuda" => {
            #[cfg(fitq2_cuda)]
            {
                let info = crate::cuda::device_info()?;
                let arch = info.arch_string();
                Ok(Fitq2BackendInfo {
                    selected: Fitq2Backend::Cuda,
                    compiled_hip,
                    hip_available: false,
                    hip_device_name: Some(info.name),
                    hip_arch: Some(arch),
                    fallback_reason: None,
                })
            }
            #[cfg(not(fitq2_cuda))]
            {
                Err("requested FITQ2 backend 'cuda' is unavailable: binary was built without --features cuda".to_string())
            }
        }
        _ => Err(format!(
            "unknown FITQ2 backend '{raw}'; expected auto, scalar, neon-dotprod, neon-i8mm, x86-avx2, x86-avx-vnni, x86-avx512-vnni, hip, metal, or cuda"
        )),
    }
}

fn cached_backend() -> &'static Result<Fitq2BackendInfo, String> {
    static BACKEND: std::sync::OnceLock<Result<Fitq2BackendInfo, String>> = std::sync::OnceLock::new();
    BACKEND.get_or_init(|| resolve_backend(None))
}

/// Returns the cached FITQ 2.0 backend resolution result (preserving explicit forced-backend errors).
pub fn backend_status() -> Result<Fitq2BackendInfo, String> {
    cached_backend().clone()
}

/// Returns cached FITQ 2.0 backend metadata; if an explicit backend failed to resolve, surfaces the error in `fallback_reason`.
pub fn backend_info() -> Fitq2BackendInfo {
    match cached_backend() {
        Ok(info) => info.clone(),
        Err(msg) => Fitq2BackendInfo {
            selected: Fitq2Backend::Scalar,
            compiled_hip: cfg!(fitq2_hip),
            hip_available: false,
            hip_device_name: None,
            hip_arch: None,
            fallback_reason: Some(msg.clone()),
        },
    }
}

/// Returns the active FITQ 2.0 backend selected at startup.
pub fn active_backend() -> Fitq2Backend {
    match cached_backend() {
        Ok(info) => info.selected,
        Err(msg) => panic!("FITQ2 backend configuration error: {msg}"),
    }
}

/// Returns the effective FITQ 2.0 backend for a call with batch size `m` rows.
/// When `MISFIT_FITQ2_BACKEND=hip` and `MISFIT_HIP_MIN_M` is set, calls with `m < min_m`
/// resolve to the best CPU backend so callers partition row tiles across CPU threads instead
/// of serialising whole-matrix CPU execution.
#[inline]
pub fn effective_backend_for_m(m: usize) -> Fitq2Backend {
    let backend = active_backend();
    #[cfg(fitq2_hip)]
    if backend == Fitq2Backend::Hip {
        let min_m = crate::switches::num::<usize>("TORC_HIP_MIN_M").unwrap_or(0);
        if min_m > 0 && m < min_m {
            return best_cpu_backend();
        }
    }
    #[cfg(fitq2_cuda)]
    if backend == Fitq2Backend::Cuda {
        let min_m = crate::switches::num::<usize>("MISFIT_CUDA_MIN_M").unwrap_or(0);
        if min_m > 0 && m < min_m {
            return best_cpu_backend();
        }
    }
    let _ = m;
    backend
}

/// Returns `true` when callers should dispatch full matrices in one call for batch size `m`
/// rather than splitting row tiles across CPU threads.
#[inline]
pub fn prefers_whole_matrix_dispatch_for_m(m: usize) -> bool {
    matches!(effective_backend_for_m(m), Fitq2Backend::Hip | Fitq2Backend::Metal | Fitq2Backend::Cuda)
}

/// Returns `true` when callers should dispatch full matrices in one call rather than splitting row tiles across CPU threads.
#[inline]
pub fn prefers_whole_matrix_dispatch() -> bool {
    prefers_whole_matrix_dispatch_for_m(usize::MAX)
}

#[inline]
pub fn hadamard_f32(x: &mut [f32], block_size: usize) {
    #[cfg(target_arch = "aarch64")]
    if block_size >= 4
        && block_size.is_power_of_two()
        && !matches!(cached_backend(), Ok(info) if info.selected == Fitq2Backend::Scalar)
        && std::arch::is_aarch64_feature_detected!("dotprod")
    {
        // SAFETY: dotprod implies standard NEON; block_size is a power of two >= 4.
        unsafe { crate::neon_fitq2::hadamard_neon_f32(x, block_size) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if block_size >= 8
        && block_size.is_power_of_two()
        && !matches!(cached_backend(), Ok(info) if info.selected == Fitq2Backend::Scalar)
        && std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("fma")
    {
        // SAFETY: avx2 and fma were just detected; block_size is a power of two >= 8.
        unsafe { crate::x86_fitq2::hadamard_avx2_f32(x, block_size) };
        return;
    }
    hadamard_f32_scalar(x, block_size);
}

pub fn hadamard_f64_inplace(x: &mut [f64], block_size: usize) {
    if block_size <= 1 {
        return;
    }
    let mut h = 1;
    while h < block_size {
        let step = h << 1;
        let mut i = 0;
        while i < block_size {
            for j in i..i + h {
                let u = x[j];
                let v = x[j + h];
                x[j] = u + v;
                x[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    let inv_sqrt = 1.0f64 / (block_size as f64).sqrt();
    for v in &mut x[..block_size] {
        *v *= inv_sqrt;
    }
}

fn quantize_block_a8_scalar(x_rot: &[f32], out_q8: &mut [i8]) -> (f32, i32) {
    let mut amax = 0.0f32;
    for &v in x_rot {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    if amax == 0.0 {
        out_q8.fill(0);
        return (0.0, 0);
    }
    let sx = amax / 127.0;
    let inv_sx = 127.0 / amax;
    let mut sum = 0i32;
    for (&v, q) in x_rot.iter().zip(out_q8.iter_mut()) {
        let qi = (v * inv_sx).round_ties_even().clamp(-127.0, 127.0) as i32;
        *q = qi as i8;
        sum += qi;
    }
    (sx, sum)
}

/// Pre-rotated, block-quantized A8 activation buffer for FITQ 2.0 `USDOT` (`M=1`) and `USMMLA` (`M>=2`).
#[derive(Clone, Debug, Default)]
pub struct Fitq2A8 {
    pub m: usize,
    pub k: usize,
    pub a8_block: usize,
    pub blocks_per_row: usize,
    pub m_pairs: usize,
    pub q8_linear: Vec<i8>,
    pub q8_mm2x8: Vec<i8>,
    pub sx: Vec<f32>,
    pub sum_a: Vec<i32>,
    pub tmp_row: Vec<f32>,
}

impl Fitq2A8 {
    #[inline]
    pub fn needs_mm2x8() -> bool {
        cfg!(target_arch = "aarch64")
    }

    #[inline]
    pub fn layout(k: usize, rot_in: usize) -> (usize, usize) {
        let b = choose_a8_block(k, rot_in);
        (b, k / b)
    }

    pub fn prepare_space(&mut self, m: usize, k: usize, rot_in: usize, build_mm2x8: bool) {
        let build_mm2x8 = build_mm2x8 && Self::needs_mm2x8();
        let (b, n_blk) = Self::layout(k, rot_in);
        let m_pairs = m.div_ceil(2);
        self.m = m;
        self.k = k;
        self.a8_block = b;
        self.blocks_per_row = n_blk;
        self.m_pairs = m_pairs;
        self.q8_linear.resize(m * k, 0);
        self.sx.resize(m * n_blk, 0.0);
        self.sum_a.resize(m * n_blk, 0);
        if build_mm2x8 {
            self.q8_mm2x8.resize(m_pairs * k * 2, 0);
        } else {
            self.q8_mm2x8.clear();
        }
    }

    /// Stateless per-`kb` block 2x8 USMMLA packing helper (`[n_blk, m_pairs, b * 2]` contiguous layout).
    pub fn pack_mm2x8_block(
        q8_linear: &[i8],
        dst_kb: &mut [i8],
        kb: usize,
        m: usize,
        k: usize,
        b: usize,
        m_pairs: usize,
    ) {
        let k_base = kb * b;
        let k8_per_blk = b / 8;
        #[cfg(target_arch = "aarch64")]
        if k8_per_blk.is_multiple_of(2) && std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: dotprod implies NEON, k8_per_blk is even, dst_kb holds m_pairs * b * 2 bytes.
            unsafe {
                crate::neon_fitq2::pack_mm2x8_block_neon(q8_linear, dst_kb, kb, m, k, b, m_pairs);
            }
            return;
        }
        for mp in 0..m_pairs {
            let m0 = 2 * mp;
            let m1 = 2 * mp + 1;
            let dst_blk = &mut dst_kb[mp * b * 2..(mp + 1) * b * 2];
            for sub in 0..k8_per_blk {
                let ko = k_base + sub * 8;
                dst_blk[sub * 16..sub * 16 + 8].copy_from_slice(&q8_linear[m0 * k + ko..m0 * k + ko + 8]);
                if m1 < m {
                    dst_blk[sub * 16 + 8..sub * 16 + 16].copy_from_slice(&q8_linear[m1 * k + ko..m1 * k + ko + 8]);
                } else {
                    dst_blk[sub * 16 + 8..sub * 16 + 16].fill(0);
                }
            }
        }
    }

    /// Stateless per-row `suh` sign-flip + `H_{rot_in}` + A8 quantization (safe to run across threads).
    pub fn finish_row_slice(
        tmp_row: &mut [f32],
        q8_out: &mut [i8],
        sx_out: &mut [f32],
        sum_out: &mut [i32],
        rot_in: usize,
        a8_block: usize,
        suh_bits: Option<&[u32]>,
    ) {
        let k = q8_out.len();
        if let Some(suh) = suh_bits {
            for c in 0..k {
                if ((suh[c >> 5] >> (c & 31)) & 1) != 0 {
                    tmp_row[c] = -tmp_row[c];
                }
            }
        }
        if rot_in > 1 && rot_in <= k && k.is_multiple_of(rot_in) {
            for c0 in (0..k).step_by(rot_in) {
                hadamard_f32(&mut tmp_row[c0..c0 + rot_in], rot_in);
            }
        }
        let n_blk = k / a8_block;
        for blk in 0..n_blk {
            let src = &tmp_row[blk * a8_block..(blk + 1) * a8_block];
            let dst = &mut q8_out[blk * a8_block..(blk + 1) * a8_block];
            let (sx, sa) = {
                #[cfg(target_arch = "aarch64")]
                {
                    if a8_block.is_multiple_of(16) && std::arch::is_aarch64_feature_detected!("dotprod") {
                        // SAFETY: dotprod implies NEON; a8_block is a multiple of 16.
                        unsafe { crate::neon_fitq2::quantize_block_neon_a8(src, dst) }
                    } else {
                        quantize_block_a8_scalar(src, dst)
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    #[cfg(target_arch = "x86_64")]
                    {
                        if a8_block.is_multiple_of(16)
                            && !matches!(cached_backend(), Ok(info) if info.selected == Fitq2Backend::Scalar)
                            && std::arch::is_x86_feature_detected!("avx2")
                            && std::arch::is_x86_feature_detected!("fma")
                        {
                            // SAFETY: avx2 and fma were just detected; a8_block is a multiple of 16.
                            unsafe { crate::x86_fitq2::quantize_block_avx2_a8(src, dst) }
                        } else {
                            quantize_block_a8_scalar(src, dst)
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        quantize_block_a8_scalar(src, dst)
                    }
                }
            };
            sx_out[blk] = sx;
            sum_out[blk] = sa;
        }
    }

    /// Reconstructs one row of FP32 activations from ToRc's `Groups32` slices.
    pub fn unpack_q8g_row(vg: &[Groups32], k: usize, out_row: &mut [f32]) {
        for (bi, blk) in vg.iter().enumerate() {
            let base = bi * 256;
            if base >= k {
                break;
            }
            for sub in 0..8 {
                let s0 = base + sub * 32;
                if s0 >= k {
                    break;
                }
                let d = blk.d[sub];
                let take = (k - s0).min(32);
                for j in 0..take {
                    out_row[s0 + j] = d * blk.qs[sub * 32 + j] as f32;
                }
            }
        }
    }

    pub fn pack_mm2x8(&mut self) {
        let b = self.a8_block;
        let k = self.k;
        let m = self.m;
        let n_blk = self.blocks_per_row;
        #[cfg(target_arch = "aarch64")]
        let k8_per_blk = b / 8;
        #[cfg(target_arch = "aarch64")]
        if k8_per_blk.is_multiple_of(2) && std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: dotprod implies NEON and k8_per_blk is even.
            unsafe {
                crate::neon_fitq2::pack_mm2x8_neon(
                    &self.q8_linear,
                    &mut self.q8_mm2x8,
                    m,
                    k,
                    b,
                    n_blk,
                    self.m_pairs,
                );
            }
            return;
        }
        let blk_bytes = self.m_pairs * b * 2;
        for kb in 0..n_blk {
            let dst_kb = &mut self.q8_mm2x8[kb * blk_bytes..(kb + 1) * blk_bytes];
            Self::pack_mm2x8_block(&self.q8_linear, dst_kb, kb, m, k, b, self.m_pairs);
        }
    }

    fn finish_row(&mut self, row_idx: usize, rot_in: usize, suh_bits: Option<&[u32]>) {
        let k = self.k;
        let b = self.a8_block;
        let n_blk = self.blocks_per_row;
        Self::finish_row_slice(
            &mut self.tmp_row[..k],
            &mut self.q8_linear[row_idx * k..(row_idx + 1) * k],
            &mut self.sx[row_idx * n_blk..(row_idx + 1) * n_blk],
            &mut self.sum_a[row_idx * n_blk..(row_idx + 1) * n_blk],
            rot_in,
            b,
            suh_bits,
        );
    }

    pub fn prepare_from_f32(
        &mut self,
        x: &[f32],
        x_stride: usize,
        m: usize,
        k: usize,
        rot_in: usize,
        suh_bits: Option<&[u32]>,
        build_mm2x8: bool,
    ) {
        let build_mm2x8 = build_mm2x8 && Self::needs_mm2x8();
        self.prepare_space(m, k, rot_in, build_mm2x8);
        if self.tmp_row.len() < k {
            self.tmp_row.resize(k, 0.0);
        }
        for row_idx in 0..m {
            self.tmp_row[..k].copy_from_slice(&x[row_idx * x_stride..row_idx * x_stride + k]);
            self.finish_row(row_idx, rot_in, suh_bits);
        }
        if build_mm2x8 {
            self.pack_mm2x8();
        }
    }

    /// Reconstructs FP32 activations from ToRc's `Groups32` slices, then applies `suh`, `H_{rot_in}`, and A8 packing.
    pub fn prepare_from_q8g(
        &mut self,
        g: &[Groups32],
        nv: usize,
        nb: usize,
        k: usize,
        rot_in: usize,
        suh_bits: Option<&[u32]>,
        build_mm2x8: bool,
    ) {
        debug_assert!(k <= nb * 256);
        let build_mm2x8 = build_mm2x8 && Self::needs_mm2x8();
        self.prepare_space(nv, k, rot_in, build_mm2x8);
        if self.tmp_row.len() < k {
            self.tmp_row.resize(k, 0.0);
        }
        for v in 0..nv {
            Self::unpack_q8g_row(&g[v * nb..(v + 1) * nb], k, &mut self.tmp_row[..k]);
            self.finish_row(v, rot_in, suh_bits);
        }
        if build_mm2x8 {
            self.pack_mm2x8();
        }
    }

    /// Packs already-quantized signed int8 activations (for exact integer MAC parity tests).
    pub fn from_raw_int8(a_s8: &[i8], m: usize, k: usize, a8_block: usize) -> Self {
        let n_blk = k / a8_block;
        let mut out = Fitq2A8 {
            m,
            k,
            a8_block,
            blocks_per_row: n_blk,
            m_pairs: m.div_ceil(2),
            q8_linear: a_s8[..m * k].to_vec(),
            q8_mm2x8: vec![0; m.div_ceil(2) * k * 2],
            sx: vec![1.0; m * n_blk],
            sum_a: vec![0; m * n_blk],
            tmp_row: Vec::new(),
        };
        for row in 0..m {
            for blk in 0..n_blk {
                let s: i32 = a_s8[row * k + blk * a8_block..row * k + (blk + 1) * a8_block]
                    .iter()
                    .map(|&v| v as i32)
                    .sum();
                out.sum_a[row * n_blk + blk] = s;
            }
        }
        out.pack_mm2x8();
        out
    }
}

/// Applies `[24, 3, block] -> [3, 24, block]` or `[12, 3, block] -> [3, 12, block]` row permutation across whole rows.
pub fn apply_deltanet_reorder(flags: u32, rows_n: usize, m_cnt: usize, dst: &mut [f32], y_stride: usize) {
    let ng = if (flags & FITQ2_FLAG_REORDER_DELTANET_24X3) != 0 && rows_n.is_multiple_of(72) {
        24usize
    } else if (flags & FITQ2_FLAG_REORDER_DELTANET_12X3) != 0 && rows_n.is_multiple_of(36) {
        12usize
    } else {
        return;
    };
    let total_chunks = ng * 3;
    let block = rows_n / total_chunks;
    let mut scratch = vec![0.0f32; rows_n];
    for m in 0..m_cnt {
        let row = &mut dst[m * y_stride..m * y_stride + rows_n];
        scratch.copy_from_slice(row);
        for c_in in 0..total_chunks {
            let c_out = (c_in % 3) * ng + (c_in / 3);
            row[c_out * block..(c_out + 1) * block].copy_from_slice(&scratch[c_in * block..(c_in + 1) * block]);
        }
    }
}

/// Applies output Hadamard (`H_{rot_out}`), `svh`/`svh_zero` signs, and (for full-matrix calls) DeltaNet reorder.
pub fn apply_output_epilogue(
    view: &Fitq2View<'_>,
    m_cnt: usize,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let r0 = nt_begin * 16;
    let r1 = nt_end * 16;
    let rot_out = view.rot_out;
    let has_rot = rot_out > 1 && (r1 - r0).is_multiple_of(rot_out);
    let has_svh = view.svh_bits.is_some() || view.svh_zero.is_some();
    if has_rot || has_svh {
        for m in 0..m_cnt {
            let row = &mut dst[m * y_stride..m * y_stride + view.rows_n];
            if has_rot {
                for g in (r0..r1).step_by(rot_out) {
                    hadamard_f32(&mut row[g..g + rot_out], rot_out);
                }
            }
            if has_svh {
                for (r, v) in row[r0..r1].iter_mut().enumerate() {
                    let idx = r0 + r;
                    if read_bit_u32(view.svh_zero, idx) {
                        *v = 0.0;
                    } else if read_bit_u32(view.svh_bits, idx) {
                        *v = -*v;
                    }
                }
            }
        }
    }
    if r0 == 0 && r1 == view.rows_n && (view.flags & FITQ2_FLAG_REORDER_MASK) != 0 {
        apply_deltanet_reorder(view.flags, view.rows_n, m_cnt, dst, y_stride);
    }
}

/// Exact integer `u8 * s8 -> s32` raw MAC oracle (all 16 codes).
pub fn fitq2_raw_mac_scalar_s32(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) {
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let w_words = view.words_per_tile;
    let tiles = view.tiles_u32();
    let mut q256 = [0u8; 256];
    out_s32[..a8.m * n].fill(0);
    for nt in 0..nt_total {
        for kt in 0..kt_total {
            let tw = &tiles[(nt * kt_total + kt) * w_words..(nt * kt_total + kt + 1) * w_words];
            decode_tile_u8(view.code_idx, tw, &mut q256);
            for m in 0..a8.m {
                let act = &a8.q8_linear[m * k + kt * 16..m * k + (kt + 1) * 16];
                for f in 0..16 {
                    let mut s = 0i32;
                    for j in 0..16 {
                        s += q256[16 * f + j] as i32 * act[j] as i32;
                    }
                    out_s32[m * n + nt * 16 + f] += s;
                }
            }
        }
    }
}

/// Portable scalar FITQ 2.0 matmul over tile range `nt_begin..nt_end` (writes unrotated or rotated+signed output).
pub fn fitq2_matmul_range_scalar(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    let k = view.cols_k;
    let kt_total = k / 16;
    let tiles_per_blk = a8.a8_block / 16;
    let n_blk = a8.blocks_per_row;
    let w_words = view.words_per_tile;
    let c2 = view.centre_x2;
    let half_unit = 0.5f32 * view.unit;
    let tiles = view.tiles_u32();
    let mut q256 = [0u8; 256];

    for nt in nt_begin..nt_end {
        for m in 0..a8.m {
            let mut facc = [0.0f32; 16];
            for kb in 0..n_blk {
                let mut raw = [0i32; 16];
                let kt_base = kb * tiles_per_blk;
                for sub in 0..tiles_per_blk {
                    let kt = kt_base + sub;
                    let tw = &tiles[(nt * kt_total + kt) * w_words..(nt * kt_total + kt + 1) * w_words];
                    decode_tile_u8(view.code_idx, tw, &mut q256);
                    let act = &a8.q8_linear[m * k + kt * 16..m * k + (kt + 1) * 16];
                    for f in 0..16 {
                        let mut s = 0i32;
                        for j in 0..16 {
                            s += q256[16 * f + j] as i32 * act[j] as i32;
                        }
                        raw[f] += s;
                    }
                }
                let sa = a8.sum_a[m * n_blk + kb];
                let sx = a8.sx[m * n_blk + kb];
                for f in 0..16 {
                    facc[f] = ((2 * raw[f] - c2 * sa) as f32).mul_add(sx, facc[f]);
                }
            }
            let out_row = &mut dst[m * y_stride + nt * 16..m * y_stride + (nt + 1) * 16];
            for f in 0..16 {
                out_row[f] = facc[f] * (half_unit * view.srow_f32[nt * 16 + f]);
            }
        }
    }
    apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct ExpandKey {
    tiles_ptr: usize,
    tiles_len: usize,
    code_id: i32,
    rows_n: usize,
    cols_k: usize,
}

#[derive(Clone, Copy)]
pub enum ExpandedTiles {
    Plain8(&'static [u8]),
    Plain6(&'static [u8]),
}

impl ExpandedTiles {
    #[inline]
    pub fn byte_len(self) -> usize {
        match self {
            ExpandedTiles::Plain8(b) | ExpandedTiles::Plain6(b) => b.len(),
        }
    }
}

struct ExpandCache {
    budget_bytes: usize,
    used_bytes: usize,
    expand_us: u64,
    entries: std::collections::HashMap<ExpandKey, Option<ExpandedTiles>>,
}

static EXPAND_LOCKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn expand_force_plain8() -> bool {
    static FORCE8: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE8.get_or_init(|| crate::switches::on(concat!("TORC_", "FITQ2_EXPAND_PLAIN8")))
}

/// Returns `true` when `code_idx` has maximum decoded integer value `<= 63` (codes `fq0p5..=fq4p5`, indices `0..=11`),
/// allowing 0-bit-exact lossless 6-bit packed (`plain6`, 192 B/tile) expansion instead of 8-bit (`plain8`, 256 B/tile).
#[inline]
pub const fn supports_plain6(code_idx: usize) -> bool {
    code_idx <= 11
}

/// Decodes every 16x16 FITQ 2.0 tile in `view` once into a `[N/16, K/16, 192]` lossless `plain6` buffer.
/// Layout per 192-byte tile:
/// - bytes `0..128`: 8 row-pairs `p=0..8`, 16 bytes each: `lo[p*16 + c] = (v[2p][c] & 0xF) | ((v[2p+1][c] & 0xF) << 4)`
/// - bytes `128..192`: 4 row-quads `q=0..4`, 16 bytes each:
///   `hi[q*16 + c] = ((v[4q][c]>>4)&3) | (((v[4q+1][c]>>4)&3)<<2) | (((v[4q+2][c]>>4)&3)<<4) | (((v[4q+3][c]>>4)&3)<<6)`.
pub fn expand_slab_to_plain6_tiles(view: &Fitq2View<'_>) -> Vec<u8> {
    debug_assert!(supports_plain6(view.code_idx));
    let n_tiles = (view.rows_n / 16) * (view.cols_k / 16);
    let w_words = view.words_per_tile;
    let tiles = view.tiles_u32();
    let mut out = vec![0u8; n_tiles * 192];
    let mut tmp = [0u8; 256];
    for t in 0..n_tiles {
        let tw = &tiles[t * w_words..(t + 1) * w_words];
        decode_tile_u8(view.code_idx, tw, &mut tmp);
        let dst = &mut out[t * 192..(t + 1) * 192];
        for p in 0..8 {
            let r0 = &tmp[(2 * p) * 16..(2 * p + 1) * 16];
            let r1 = &tmp[(2 * p + 1) * 16..(2 * p + 2) * 16];
            let lo = &mut dst[p * 16..(p + 1) * 16];
            for c in 0..16 {
                lo[c] = (r0[c] & 0x0F) | ((r1[c] & 0x0F) << 4);
            }
        }
        for q in 0..4 {
            let r0 = &tmp[(4 * q) * 16..(4 * q + 1) * 16];
            let r1 = &tmp[(4 * q + 1) * 16..(4 * q + 2) * 16];
            let r2 = &tmp[(4 * q + 2) * 16..(4 * q + 3) * 16];
            let r3 = &tmp[(4 * q + 3) * 16..(4 * q + 4) * 16];
            let hi = &mut dst[128 + q * 16..128 + (q + 1) * 16];
            for c in 0..16 {
                hi[c] = ((r0[c] >> 4) & 3)
                    | (((r1[c] >> 4) & 3) << 2)
                    | (((r2[c] >> 4) & 3) << 4)
                    | (((r3[c] >> 4) & 3) << 6);
            }
        }
    }
    out
}

/// Decodes a single 192-byte `plain6` tile back into `[16][16]` `u8` (used by scalar/fallback paths and tests).
#[inline(always)]
pub fn decode_plain6_tile_u8(src: &[u8], dst: &mut [u8; 256]) {
    for q in 0..4 {
        let lo0 = &src[(2 * q) * 16..(2 * q + 1) * 16];
        let lo1 = &src[(2 * q + 1) * 16..(2 * q + 2) * 16];
        let hi = &src[128 + q * 16..128 + (q + 1) * 16];
        let base = 4 * q * 16;
        for c in 0..16 {
            let b0 = lo0[c];
            let b1 = lo1[c];
            let h = hi[c];
            dst[base + c] = (b0 & 0x0F) | ((h & 0x03) << 4);
            dst[base + 16 + c] = (b0 >> 4) | (((h >> 2) & 0x03) << 4);
            dst[base + 32 + c] = (b1 & 0x0F) | (((h >> 4) & 0x03) << 4);
            dst[base + 48 + c] = (b1 >> 4) | (((h >> 6) & 0x03) << 4);
        }
    }
}

fn expand_slab_auto(view: &Fitq2View<'_>) -> ExpandedTiles {
    if supports_plain6(view.code_idx) && !expand_force_plain8() {
        ExpandedTiles::Plain6(Box::leak(expand_slab_to_plain6_tiles(view).into_boxed_slice()))
    } else {
        ExpandedTiles::Plain8(Box::leak(expand_slab_to_plain8_tiles(view).into_boxed_slice()))
    }
}

fn expanded_need_bytes(view: &Fitq2View<'_>) -> usize {
    let n_tiles = (view.rows_n / 16).saturating_mul(view.cols_k / 16);
    if supports_plain6(view.code_idx) && !expand_force_plain8() {
        n_tiles.saturating_mul(192)
    } else {
        n_tiles.saturating_mul(256)
    }
}

fn expand_budget_bytes() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        let mb = crate::switches::num::<usize>("TORC_FITQ2_EXPAND_MB").unwrap_or(0);
        mb.saturating_mul(1024 * 1024)
    })
}

fn expand_cache() -> &'static std::sync::RwLock<ExpandCache> {
    static CACHE: std::sync::OnceLock<std::sync::RwLock<ExpandCache>> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| {
        std::sync::RwLock::new(ExpandCache {
            budget_bytes: expand_budget_bytes(),
            used_bytes: 0,
            expand_us: 0,
            entries: std::collections::HashMap::new(),
        })
    })
}

/// Decodes every 16x16 FITQ 2.0 tile in `view` once into a `[N/16, K/16, 256]` `plain8` byte buffer.
/// Preserving `view.centre_x2`, `view.unit`, `view.srow_f32`, and rotations makes execution 0-bit identical.
pub fn expand_slab_to_plain8_tiles(view: &Fitq2View<'_>) -> Vec<u8> {
    let n_tiles = (view.rows_n / 16) * (view.cols_k / 16);
    let w_words = view.words_per_tile;
    let tiles = view.tiles_u32();
    let mut out = vec![0u8; n_tiles * 256];
    for t in 0..n_tiles {
        let tw = &tiles[t * w_words..(t + 1) * w_words];
        let dst: &mut [u8; 256] = (&mut out[t * 256..(t + 1) * 256]).try_into().unwrap();
        decode_tile_u8(view.code_idx, tw, dst);
    }
    out
}

/// Pre-expands a single FITQ 2.0 slab into the process-wide `plain8`/`plain6` cache if within `MISFIT_FITQ2_EXPAND_MB`.
/// Returns `true` if the slab is now cached as expanded tiles.
pub fn pre_expand_fitq2_slab(data: &[u8]) -> bool {
    let Some(view) = Fitq2View::parse(data) else {
        return false;
    };
    if view.code_id == CODE_PLAIN8 {
        return true;
    }
    let budget = expand_budget_bytes();
    if budget == 0 {
        return false;
    }
    let key = ExpandKey {
        tiles_ptr: view.tiles_bytes.as_ptr() as usize,
        tiles_len: view.tiles_bytes.len(),
        code_id: view.code_id,
        rows_n: view.rows_n,
        cols_k: view.cols_k,
    };
    {
        let r = expand_cache().read().unwrap();
        if let Some(&entry) = r.entries.get(&key) {
            return entry.is_some();
        }
    }
    let need = expanded_need_bytes(&view);
    // Reserve budget under the write lock before decoding so parallel preloaders do not serialize on decode.
    let reserved = {
        let mut w = expand_cache().write().unwrap();
        if let Some(&entry) = w.entries.get(&key) {
            return entry.is_some();
        }
        if w.used_bytes.saturating_add(need) > w.budget_bytes {
            w.entries.insert(key, None);
            false
        } else {
            w.used_bytes += need;
            true
        }
    };
    if !reserved {
        return false;
    }
    let t0 = std::time::Instant::now();
    let expanded = expand_slab_auto(&view);
    let us = t0.elapsed().as_micros() as u64;
    let mut w = expand_cache().write().unwrap();
    w.expand_us += us;
    w.entries.insert(key, Some(expanded));
    true
}

/// Prevents subsequent lazy first-use expansion of slabs not already pre-expanded (used by selective preload modes).
pub fn lock_fitq2_expand_cache() {
    EXPAND_LOCKED.store(true, std::sync::atomic::Ordering::Release);
}

fn maybe_get_expanded(view: &Fitq2View<'_>) -> Option<ExpandedTiles> {
    if view.code_id == CODE_PLAIN8 {
        return None;
    }
    static MIN_CODE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let min_code = *MIN_CODE.get_or_init(|| {
        std::env::var("MISFIT_FITQ2_EXPAND_MIN_CODE")
            .or_else(|_| std::env::var(concat!("TORC_", "FITQ2_EXPAND_MIN_CODE")))
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0)
    });
    if view.code_idx < min_code {
        return None;
    }
    let budget = expand_budget_bytes();
    if budget == 0 {
        return None;
    }
    let ptr = view.tiles_bytes.as_ptr() as usize;
    thread_local! {
        static TL_CACHE: std::cell::RefCell<std::collections::HashMap<usize, Option<ExpandedTiles>>> =
            std::cell::RefCell::new(std::collections::HashMap::with_capacity(256));
    }
    if let Some(hit) = TL_CACHE.with(|c| c.borrow().get(&ptr).copied()) {
        return hit;
    }
    let key = ExpandKey {
        tiles_ptr: ptr,
        tiles_len: view.tiles_bytes.len(),
        code_id: view.code_id,
        rows_n: view.rows_n,
        cols_k: view.cols_k,
    };
    let res = {
        let r = expand_cache().read().unwrap();
        r.entries.get(&key).copied()
    };
    let val = if let Some(v) = res {
        v
    } else if EXPAND_LOCKED.load(std::sync::atomic::Ordering::Acquire) {
        None
    } else {
        let need = expanded_need_bytes(view);
        let mut w = expand_cache().write().unwrap();
        if let Some(&entry) = w.entries.get(&key) {
            entry
        } else if w.used_bytes.saturating_add(need) > w.budget_bytes {
            w.entries.insert(key, None);
            None
        } else {
            let t0 = std::time::Instant::now();
            let expanded = expand_slab_auto(view);
            w.used_bytes += need;
            w.expand_us += t0.elapsed().as_micros() as u64;
            w.entries.insert(key, Some(expanded));
            Some(expanded)
        }
    };
    TL_CACHE.with(|c| {
        c.borrow_mut().insert(ptr, val);
    });
    val
}

/// Returns `(expanded_slab_count, expanded_bytes, total_expand_us)` for the CPU plain8 expansion cache.
pub fn fitq2_expand_stats() -> (usize, usize, u64) {
    let r = expand_cache().read().unwrap();
    let slabs = r.entries.values().filter(|v| v.is_some()).count();
    (slabs, r.used_bytes, r.expand_us)
}

/// Executes FITQ 2.0 matmul over tile range `nt_begin..nt_end` on the resolved backend, propagating errors.
pub fn try_fitq2_matmul_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) -> Result<(), String> {
    if nt_begin >= nt_end || a8.m == 0 {
        return Ok(());
    }
    let backend = match cached_backend() {
        Ok(info) => info.selected,
        Err(msg) => return Err(msg.clone()),
    };
    // Optional load-time / first-use lossless FITQ2 -> plain6 / plain8 CPU expansion (MISFIT_FITQ2_EXPAND_MB).
    // Codes 0..=11 (max <= 57) expand to 6-bit packed plain6 (192 B/tile, 25% less DRAM than plain8); codes 12..=14
    // expand to plain8 (256 B/tile). Both are 0-bit identical to native packed FITQ2.
    let backend = if backend == Fitq2Backend::Hip || backend == Fitq2Backend::Cuda {
        let eff = effective_backend_for_m(a8.m);
        #[cfg(fitq2_hip)]
        if backend == Fitq2Backend::Hip && eff != Fitq2Backend::Hip {
            crate::hip::record_fallback("fitq2_hip_min_m_cpu");
        }
        eff
    } else {
        backend
    };
    let expanded_view;
    let view = if backend != Fitq2Backend::Metal && backend != Fitq2Backend::Hip && backend != Fitq2Backend::Cuda {
        match maybe_get_expanded(view) {
            #[cfg(target_arch = "aarch64")]
            Some(ExpandedTiles::Plain6(buf)) if backend == Fitq2Backend::NeonI8mm && a8.m == 1 => {
                // SAFETY: resolve_backend verified FEAT_I8MM + FEAT_DotProd.
                unsafe {
                    crate::neon_fitq2::fitq2_i8mm_plain6_m1_range(view, buf, a8, dst, y_stride, nt_begin, nt_end);
                }
                return Ok(());
            }
            #[cfg(target_arch = "aarch64")]
            Some(ExpandedTiles::Plain6(buf))
                if backend == Fitq2Backend::NeonI8mm
                    && a8.m >= 2
                    && a8.q8_mm2x8.len() >= a8.m_pairs * a8.k * 2 =>
            {
                // SAFETY: resolve_backend verified FEAT_I8MM + FEAT_DotProd.
                unsafe {
                    crate::neon_fitq2::fitq2_i8mm_plain6_mm_range(view, buf, a8, dst, y_stride, nt_begin, nt_end);
                }
                return Ok(());
            }
            #[cfg(target_arch = "x86_64")]
            Some(ExpandedTiles::Plain6(buf)) if backend == Fitq2Backend::X86Avx512Vnni => {
                // SAFETY: resolve_backend verified AVX-512 F/BW/VL/VNNI.
                unsafe {
                    crate::x86_fitq2::fitq2_avx512vnni_plain6_range(view, buf, a8, dst, y_stride, nt_begin, nt_end);
                }
                return Ok(());
            }
            Some(ExpandedTiles::Plain8(buf)) => {
                expanded_view = Fitq2View {
                    code_id: CODE_PLAIN8,
                    code_idx: 15,
                    words_per_tile: 64,
                    tiles_bytes: buf,
                    ..*view
                };
                &expanded_view
            }
            _ => view,
        }
    } else {
        view
    };
    match backend {
        Fitq2Backend::Scalar => {
            fitq2_matmul_range_scalar(view, a8, dst, y_stride, nt_begin, nt_end);
            Ok(())
        }
        #[cfg(target_arch = "aarch64")]
        Fitq2Backend::NeonI8mm => {
            // SAFETY: resolve_backend verified FEAT_I8MM + FEAT_DotProd.
            unsafe {
                crate::neon_fitq2::fitq2_i8mm_range(view, a8, dst, y_stride, nt_begin, nt_end);
            }
            Ok(())
        }
        #[cfg(target_arch = "aarch64")]
        Fitq2Backend::NeonDotProd => {
            // SAFETY: resolve_backend verified FEAT_DotProd.
            unsafe {
                crate::neon_fitq2::fitq2_dotprod_range(view, a8, dst, y_stride, nt_begin, nt_end);
            }
            Ok(())
        }
        #[cfg(target_arch = "x86_64")]
        Fitq2Backend::X86Avx512Vnni => {
            // SAFETY: resolve_backend verified AVX-512 F/BW/VL/VNNI.
            unsafe {
                crate::x86_fitq2::fitq2_avx512vnni_range(view, a8, dst, y_stride, nt_begin, nt_end);
            }
            Ok(())
        }
        #[cfg(target_arch = "x86_64")]
        Fitq2Backend::X86AvxVnni => {
            // SAFETY: resolve_backend verified AVX2 + FMA + AVX-VNNI.
            unsafe {
                crate::x86_fitq2::fitq2_avxvnni_range(view, a8, dst, y_stride, nt_begin, nt_end);
            }
            Ok(())
        }
        #[cfg(target_arch = "x86_64")]
        Fitq2Backend::X86Avx2 => {
            // SAFETY: resolve_backend verified AVX2 + FMA.
            unsafe {
                crate::x86_fitq2::fitq2_avx2_range(view, a8, dst, y_stride, nt_begin, nt_end);
            }
            Ok(())
        }
        #[cfg(fitq2_hip)]
        Fitq2Backend::Hip => crate::hip::fitq2_hip_matmul_range(view, a8, dst, y_stride, nt_begin, nt_end),
        #[cfg(fitq2_cuda)]
        Fitq2Backend::Cuda => crate::cuda::fitq2_cuda_matmul_range(view, a8, dst, y_stride, nt_begin, nt_end),
        #[cfg(fitq2_metal)]
        Fitq2Backend::Metal => {
            crate::metal::matmul_range(view, a8, dst, y_stride, nt_begin, nt_end)?;
            if crate::switches::on("TORC_FITQ2_METAL_AUDIT") {
                let mut ref_dst = vec![0.0f32; a8.m * y_stride];
                fitq2_matmul_range_scalar(view, a8, &mut ref_dst, y_stride, nt_begin, nt_end);
                let mut max_d = 0.0f32;
                let mut max_at = (0usize, 0usize);
                for mi in 0..a8.m {
                    for r in nt_begin * 16..nt_end * 16 {
                        let d = (dst[mi * y_stride + r] - ref_dst[mi * y_stride + r]).abs();
                        if d > max_d {
                            max_d = d;
                            max_at = (mi, r);
                        }
                    }
                }
                if max_d > 1e-5 {
                    eprintln!(
                        "METAL_AUDIT range DIFF: code={} ({}x{}) m={} y_stride={} nt={}..{} rot=({},{}) flags={} max_diff={:.6} at={:?} got={:.6} ref={:.6}",
                        view.code_id, view.rows_n, view.cols_k, a8.m, y_stride, nt_begin, nt_end,
                        view.rot_in, view.rot_out, view.flags, max_d, max_at,
                        dst[max_at.0 * y_stride + max_at.1], ref_dst[max_at.0 * y_stride + max_at.1]
                    );
                }
            }
            Ok(())
        }
        #[allow(unreachable_patterns)]
        other => Err(format!("FITQ2 backend '{}' is not compiled for this target", other.name())),
    }
}

/// Registers a contiguous mmap'd `.torc` file region with the Metal backend for zero-copy weight access.
/// No-op on non-Metal builds or when Metal is not selected.
pub fn register_metal_mmap(ptr: *const u8, len: usize) {
    #[cfg(fitq2_metal)]
    if matches!(cached_backend(), Ok(info) if info.selected == Fitq2Backend::Metal) {
        if let Err(err) = crate::metal::register_mmap_region(ptr, len) {
            eprintln!("fitq2-metal: register_mmap_region warning: {err}");
        }
    }
    #[cfg(not(fitq2_metal))]
    let _ = (ptr, len);
}

/// Unregisters a previously registered `.torc` mmap region when the model is dropped.
pub fn unregister_metal_mmap(ptr: *const u8) {
    #[cfg(fitq2_metal)]
    crate::metal::unregister_mmap_region(ptr);
    #[cfg(not(fitq2_metal))]
    let _ = ptr;
}

/// Runs a single-CB concurrent GPU MoE layer (M=1) on Metal (`act_kind`: 0 = Inkling SITU, 1 = Nano ClampedSqReLU).
/// Returns `true` if handled on GPU, `false` if Metal is inactive or weights are not in a registered region.
pub fn fitq2_moe_m1_metal(
    x_in: &[f32],
    dm: usize,
    d_ff: usize,
    act_kind: i32,
    param0: f32,
    param1: f32,
    experts: &[(Option<&Fitq2View<'_>>, &Fitq2View<'_>, &Fitq2View<'_>, f32)],
    out_f32: &mut [f32],
) -> bool {
    #[cfg(fitq2_metal)]
    if matches!(cached_backend(), Ok(info) if info.selected == Fitq2Backend::Metal) {
        match crate::metal::moe_m1(x_in, dm, d_ff, act_kind, param0, param1, experts, out_f32) {
            Ok(done) => return done,
            Err(err) => panic!("FITQ2 Metal MoE failed: {err}"),
        }
    }
    #[cfg(not(fitq2_metal))]
    let _ = (x_in, dm, d_ff, act_kind, param0, param1, experts, out_f32);
    false
}

/// Runs a concurrent M=1 Q6_K GEMV batch on Metal when Metal is active. Returns `true` if handled.
pub fn q6k_gemv_batch_metal(x_in: &[f32], cols_k: usize, jobs: &mut [(&[u8], usize, &mut [f32])]) -> bool {
    #[cfg(fitq2_metal)]
    if matches!(cached_backend(), Ok(info) if info.selected == Fitq2Backend::Metal) {
        match crate::metal::q6k_gemv_batch(x_in, cols_k, jobs) {
            Ok(done) => return done,
            Err(err) => panic!("Metal Q6_K GEMV failed: {err}"),
        }
    }
    #[cfg(not(fitq2_metal))]
    let _ = (x_in, cols_k, jobs);
    false
}

/// Executes a batch of whole-matrix FITQ 2.0 matmuls. On Metal, submits all matrices in a single command buffer.
pub fn fitq2_matmul_batch(jobs: &mut [(&Fitq2View<'_>, &Fitq2A8, &mut [f32], usize)]) {
    if jobs.is_empty() {
        return;
    }
    #[cfg(fitq2_metal)]
    if matches!(cached_backend(), Ok(info) if info.selected == Fitq2Backend::Metal) {
        if let Err(err) = crate::metal::matmul_batch(jobs) {
            panic!("FITQ2 Metal batch failed: {err}");
        }
        if crate::switches::on("TORC_FITQ2_METAL_AUDIT") {
            for (ji, (view, a8, dst, y_stride)) in jobs.iter_mut().enumerate() {
                let mut ref_dst = vec![0.0f32; a8.m * *y_stride];
                fitq2_matmul_range_scalar(view, a8, &mut ref_dst, *y_stride, 0, view.rows_n / 16);
                let mut max_d = 0.0f32;
                let mut max_at = (0usize, 0usize);
                for mi in 0..a8.m {
                    for r in 0..view.rows_n {
                        let d = (dst[mi * *y_stride + r] - ref_dst[mi * *y_stride + r]).abs();
                        if d > max_d {
                            max_d = d;
                            max_at = (mi, r);
                        }
                    }
                }
                if max_d > 1e-5 {
                    eprintln!(
                        "METAL_AUDIT batch[{ji}] DIFF: code={} ({}x{}) m={} y_stride={} rot=({},{}) flags={} max_diff={:.6} at={:?} got={:.6} ref={:.6}",
                        view.code_id, view.rows_n, view.cols_k, a8.m, *y_stride,
                        view.rot_in, view.rot_out, view.flags, max_d, max_at,
                        dst[max_at.0 * *y_stride + max_at.1], ref_dst[max_at.0 * *y_stride + max_at.1]
                    );
                }
            }
        }
        return;
    }
    #[cfg(fitq2_cuda)]
    if matches!(cached_backend(), Ok(info) if info.selected == Fitq2Backend::Cuda) {
        if let Err(err) = crate::cuda::matmul_batch(jobs) {
            panic!("FITQ2 CUDA batch failed: {err}");
        }
        return;
    }
    for (view, a8, dst, y_stride) in jobs.iter_mut() {
        fitq2_matmul_range(view, a8, dst, *y_stride, 0, view.rows_n / 16);
    }
}

/// Returns `true` if `fitq2_matmul_range_view` has a zero-copy kernel active on this host.
#[inline]
pub fn supports_range_view() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        matches!(cached_backend(), Ok(info) if info.selected == Fitq2Backend::X86Avx512Vnni)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Zero-copy borrowed-buffer FITQ 2.0 matmul with optional `row_idx` gather (`X86Avx512Vnni`).
/// Returns `false` if this backend/layout does not support borrowed views (caller falls back to `Fitq2A8`).
#[allow(clippy::too_many_arguments)]
pub fn fitq2_matmul_range_view(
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
) -> bool {
    if m == 0 || nt_begin >= nt_end {
        return true;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let Ok(info) = cached_backend() else { return false };
        if info.selected != Fitq2Backend::X86Avx512Vnni {
            return false;
        }
        if view.cols_k == 0 || blocks_per_row == 0 || a8_block == 0 || view.cols_k != a8_block * blocks_per_row {
            return false;
        }
        if nt_end > view.rows_n / 16 {
            return false;
        }
        if let Some(rows) = row_idx {
            if rows.len() != m {
                return false;
            }
            for &r in rows {
                if (r + 1) * view.cols_k > q8_linear.len()
                    || (r + 1) * blocks_per_row > sx.len()
                    || (r + 1) * blocks_per_row > sum_a.len()
                {
                    return false;
                }
            }
        } else if m * view.cols_k > q8_linear.len()
            || m * blocks_per_row > sx.len()
            || m * blocks_per_row > sum_a.len()
        {
            return false;
        }
        let expanded_view;
        let view = match maybe_get_expanded(view) {
            Some(ExpandedTiles::Plain6(_)) => return false,
            Some(ExpandedTiles::Plain8(buf)) => {
                expanded_view = Fitq2View {
                    code_id: CODE_PLAIN8,
                    code_idx: 15,
                    words_per_tile: 64,
                    tiles_bytes: buf,
                    ..*view
                };
                &expanded_view
            }
            None => view,
        };
        // SAFETY: cached_backend verified AVX-512 F/BW/VL/VNNI and bounds were checked above.
        unsafe {
            crate::x86_fitq2::fitq2_avx512vnni_range_rows(
                view,
                q8_linear,
                sx,
                sum_a,
                a8_block,
                blocks_per_row,
                m,
                row_idx,
                dst,
                y_stride,
                nt_begin,
                nt_end,
            );
        }
        true
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (view, q8_linear, sx, sum_a, a8_block, blocks_per_row, m, row_idx, dst, y_stride, nt_begin, nt_end);
        false
    }
}

/// Runtime-dispatched FITQ 2.0 matmul over tile range `nt_begin..nt_end` (`rot_out / 16` aligned!).
pub fn fitq2_matmul_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    if let Err(e) = try_fitq2_matmul_range(view, a8, dst, y_stride, nt_begin, nt_end) {
        panic!("FITQ2 execution failed: {e}");
    }
}

/// Slices an `FTQ2` slab along output rows `[r0..r1]` (column-parallel TP shard).
/// `r0` and `r1` must be multiples of `rot_out.max(32)` (128 for standard FITQ 2.0) so Hadamard blocks & sign bitmasks
/// stay 100% exact without re-quantizing.
pub fn slice_fitq2_rows(slab: &[u8], r0: usize, r1: usize, new_flags: Option<u32>) -> Option<Vec<u8>> {
    let view = Fitq2View::parse(slab)?;
    let align_r = view.rot_out.max(32);
    if r0 >= r1 || r1 > view.rows_n || !r0.is_multiple_of(align_r) || !r1.is_multiple_of(align_r) {
        return None;
    }
    let n_new = r1 - r0;
    let k = view.cols_k;
    let w = view.words_per_tile;
    let kt_total = k / 16;
    let nt0 = r0 / 16;
    let nt1 = r1 / 16;

    let mut out = vec![0u8; 64];
    let put = |buf: &mut Vec<u8>, data: &[u8], a: usize| -> u32 {
        let pos = (buf.len() + a - 1) & !(a - 1);
        buf.resize(pos, 0);
        buf.extend_from_slice(data);
        pos as u32
    };
    let suh_bytes: &[u8] = match view.suh_bits {
        Some(u) => unsafe { core::slice::from_raw_parts(u.as_ptr().cast::<u8>(), u.len() * 4) },
        None => &[],
    };
    let off_suh = if !suh_bytes.is_empty() { put(&mut out, suh_bytes, 4) } else { 0 };
    let off_svh = match view.svh_bits {
        Some(u) => {
            let sl = &u[r0 / 32..r1 / 32];
            let b = unsafe { core::slice::from_raw_parts(sl.as_ptr().cast::<u8>(), sl.len() * 4) };
            put(&mut out, b, 4)
        }
        None => 0,
    };
    let off_zero = match view.svh_zero {
        Some(u) => {
            let sl = &u[r0 / 32..r1 / 32];
            let b = unsafe { core::slice::from_raw_parts(sl.as_ptr().cast::<u8>(), sl.len() * 4) };
            put(&mut out, b, 4)
        }
        None => 0,
    };
    let sr = &view.srow_f32[r0..r1];
    let sr_b = unsafe { core::slice::from_raw_parts(sr.as_ptr().cast::<u8>(), sr.len() * 4) };
    let off_srow = put(&mut out, sr_b, 4);

    let tiles = view.tiles_u32();
    let t_slice = &tiles[nt0 * kt_total * w..nt1 * kt_total * w];
    let t_bytes = unsafe { core::slice::from_raw_parts(t_slice.as_ptr().cast::<u8>(), t_slice.len() * 4) };
    let off_tiles = put(&mut out, t_bytes, 64);

    let total = out.len() as u32;
    let flags = new_flags.unwrap_or(view.flags);
    out[0..4].copy_from_slice(&FITQ2_MAGIC.to_le_bytes());
    out[4..6].copy_from_slice(&FITQ2_VERSION.to_le_bytes());
    out[6..8].copy_from_slice(&FITQ2_SWIZZLE_ORYON_NT_KT_V1.to_le_bytes());
    out[8..12].copy_from_slice(&view.code_id.to_le_bytes());
    out[12..16].copy_from_slice(&(n_new as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(k as u32).to_le_bytes());
    out[20..22].copy_from_slice(&(w as u16).to_le_bytes());
    out[22..24].copy_from_slice(&(view.centre_x2 as i16).to_le_bytes());
    out[24..28].copy_from_slice(&view.unit.to_bits().to_le_bytes());
    out[28..30].copy_from_slice(&(view.rot_in as u16).to_le_bytes());
    out[30..32].copy_from_slice(&(view.rot_out as u16).to_le_bytes());
    out[32..36].copy_from_slice(&off_suh.to_le_bytes());
    out[36..40].copy_from_slice(&off_svh.to_le_bytes());
    out[40..44].copy_from_slice(&off_zero.to_le_bytes());
    out[44..48].copy_from_slice(&off_srow.to_le_bytes());
    out[48..52].copy_from_slice(&off_tiles.to_le_bytes());
    out[52..56].copy_from_slice(&total.to_le_bytes());
    out[56..60].copy_from_slice(&0u32.to_le_bytes());
    out[60..64].copy_from_slice(&flags.to_le_bytes());
    Some(out)
}

/// Slices an `FTQ2` slab along input columns `[c0..c1]` (row-parallel TP shard).
/// `c0` and `c1` must be multiples of `rot_in.max(32)` (128 for standard FITQ 2.0). Because the output epilogue
/// (`svh * H_rot_out * srow`) is linear, summing the outputs of disjoint column shards equals the full matmul.
pub fn slice_fitq2_cols(slab: &[u8], c0: usize, c1: usize) -> Option<Vec<u8>> {
    let view = Fitq2View::parse(slab)?;
    let align_c = view.rot_in.max(32);
    if c0 >= c1 || c1 > view.cols_k || !c0.is_multiple_of(align_c) || !c1.is_multiple_of(align_c) {
        return None;
    }
    let n = view.rows_n;
    let k_new = c1 - c0;
    let w = view.words_per_tile;
    let nt_total = n / 16;
    let kt_old = view.cols_k / 16;
    let kt0 = c0 / 16;
    let kt_new = k_new / 16;

    let mut out = vec![0u8; 64];
    let put = |buf: &mut Vec<u8>, data: &[u8], a: usize| -> u32 {
        let pos = (buf.len() + a - 1) & !(a - 1);
        buf.resize(pos, 0);
        buf.extend_from_slice(data);
        pos as u32
    };
    let off_suh = match view.suh_bits {
        Some(u) => {
            let sl = &u[c0 / 32..c1 / 32];
            let b = unsafe { core::slice::from_raw_parts(sl.as_ptr().cast::<u8>(), sl.len() * 4) };
            put(&mut out, b, 4)
        }
        None => 0,
    };
    let off_svh = match view.svh_bits {
        Some(u) => {
            let b = unsafe { core::slice::from_raw_parts(u.as_ptr().cast::<u8>(), u.len() * 4) };
            put(&mut out, b, 4)
        }
        None => 0,
    };
    let off_zero = match view.svh_zero {
        Some(u) => {
            let b = unsafe { core::slice::from_raw_parts(u.as_ptr().cast::<u8>(), u.len() * 4) };
            put(&mut out, b, 4)
        }
        None => 0,
    };
    let sr_b = unsafe { core::slice::from_raw_parts(view.srow_f32.as_ptr().cast::<u8>(), view.srow_f32.len() * 4) };
    let off_srow = put(&mut out, sr_b, 4);

    let tiles_pos = (out.len() + 63) & !63;
    out.resize(tiles_pos, 0);
    let tiles = view.tiles_u32();
    let row_words = kt_new * w;
    out.reserve(nt_total * row_words * 4);
    for nt in 0..nt_total {
        let start = (nt * kt_old + kt0) * w;
        let sl = &tiles[start..start + row_words];
        let b = unsafe { core::slice::from_raw_parts(sl.as_ptr().cast::<u8>(), sl.len() * 4) };
        out.extend_from_slice(b);
    }
    let off_tiles = tiles_pos as u32;
    let total = out.len() as u32;

    out[0..4].copy_from_slice(&FITQ2_MAGIC.to_le_bytes());
    out[4..6].copy_from_slice(&FITQ2_VERSION.to_le_bytes());
    out[6..8].copy_from_slice(&FITQ2_SWIZZLE_ORYON_NT_KT_V1.to_le_bytes());
    out[8..12].copy_from_slice(&view.code_id.to_le_bytes());
    out[12..16].copy_from_slice(&(n as u32).to_le_bytes());
    out[16..20].copy_from_slice(&(k_new as u32).to_le_bytes());
    out[20..22].copy_from_slice(&(w as u16).to_le_bytes());
    out[22..24].copy_from_slice(&(view.centre_x2 as i16).to_le_bytes());
    out[24..28].copy_from_slice(&view.unit.to_bits().to_le_bytes());
    out[28..30].copy_from_slice(&(view.rot_in as u16).to_le_bytes());
    out[30..32].copy_from_slice(&(view.rot_out as u16).to_le_bytes());
    out[32..36].copy_from_slice(&off_suh.to_le_bytes());
    out[36..40].copy_from_slice(&off_svh.to_le_bytes());
    out[40..44].copy_from_slice(&off_zero.to_le_bytes());
    out[44..48].copy_from_slice(&off_srow.to_le_bytes());
    out[48..52].copy_from_slice(&off_tiles.to_le_bytes());
    out[52..56].copy_from_slice(&total.to_le_bytes());
    out[56..60].copy_from_slice(&0u32.to_le_bytes());
    out[60..64].copy_from_slice(&view.flags.to_le_bytes());
    Some(out)
}

/// End-to-end FP32 matrix multiply `y[M, N] = x[M, K] * W^T` over a validated `Fitq2View`.
pub fn fitq2_matmul_f32(view: &Fitq2View<'_>, x: &[f32], x_stride: usize, m: usize, dst: &mut [f32], y_stride: usize) {
    let mut a8 = Fitq2A8::default();
    a8.prepare_from_f32(x, x_stride, m, view.cols_k, view.rot_in, view.suh_bits, m >= 2);
    fitq2_matmul_range(view, &a8, dst, y_stride, 0, view.rows_n / 16);
}

/// Dequantizes one `128`-row output group (`rows [group128*128 .. +128]`) into unrotated row-major FP32 `[128, K]`.
pub fn fitq2_dequant_group128_f32(view: &Fitq2View<'_>, group128: usize, dst_128xk: &mut [f32]) -> bool {
    if !view.rows_n.is_multiple_of(128) || group128 >= view.rows_n / 128 {
        return false;
    }
    if view.rot_out > 128 || !128usize.is_multiple_of(view.rot_out.max(1)) {
        return false;
    }
    let k = view.cols_k;
    if dst_128xk.len() < 128 * k {
        return false;
    }
    let kt_total = k / 16;
    let w_words = view.words_per_tile;
    let r_base = group128 * 128;
    let nt_base = group128 * 8;
    let centre = 0.5f32 * view.centre_x2 as f32;
    let unit = view.unit;
    let tiles = view.tiles_u32();
    let mut q256 = [0u8; 256];
    let tmp = &mut dst_128xk[..128 * k];

    for ntl in 0..8 {
        let nt = nt_base + ntl;
        for kt in 0..kt_total {
            let tw = &tiles[(nt * kt_total + kt) * w_words..(nt * kt_total + kt + 1) * w_words];
            decode_tile_u8(view.code_idx, tw, &mut q256);
            for f in 0..16 {
                let rl = ntl * 16 + f;
                let r = r_base + rl;
                let row_scale = unit * view.srow_f32[r];
                let row_dst = &mut tmp[rl * k + kt * 16..rl * k + (kt + 1) * 16];
                for j in 0..16 {
                    row_dst[j] = (q256[16 * f + j] as f32 - centre) * row_scale;
                }
            }
        }
    }

    if view.rot_in > 1 || view.suh_bits.is_some() {
        for rl in 0..128 {
            let row = &mut tmp[rl * k..(rl + 1) * k];
            if view.rot_in > 1 {
                for c0 in (0..k).step_by(view.rot_in) {
                    hadamard_f32(&mut row[c0..c0 + view.rot_in], view.rot_in);
                }
            }
            if view.suh_bits.is_some() {
                for (c, v) in row.iter_mut().enumerate() {
                    if read_bit_u32(view.suh_bits, c) {
                        *v = -*v;
                    }
                }
            }
        }
    }

    let mut col = [0.0f32; 128];
    for c in 0..k {
        for rl in 0..128 {
            col[rl] = tmp[rl * k + c];
        }
        if view.rot_out > 1 {
            for r0 in (0..128).step_by(view.rot_out) {
                hadamard_f32(&mut col[r0..r0 + view.rot_out], view.rot_out);
            }
        }
        for rl in 0..128 {
            let r = r_base + rl;
            let mut v = col[rl];
            if read_bit_u32(view.svh_zero, r) {
                v = 0.0;
            } else if read_bit_u32(view.svh_bits, r) {
                v = -v;
            }
            tmp[rl * k + c] = v;
        }
    }
    true
}

/// Reference double-precision dequantizer (`[rows_n, cols_k]` unrotated).
pub fn fitq2_dequantize_f64(view: &Fitq2View<'_>, out_w_nk: &mut [f64]) {
    let n = view.rows_n;
    let k = view.cols_k;
    let nt_total = n / 16;
    let kt_total = k / 16;
    let w_words = view.words_per_tile;
    let centre = 0.5f64 * view.centre_x2 as f64;
    let unit = view.unit as f64;
    let tiles = view.tiles_u32();
    let mut q256 = [0u8; 256];

    for nt in 0..nt_total {
        for kt in 0..kt_total {
            let tw = &tiles[(nt * kt_total + kt) * w_words..(nt * kt_total + kt + 1) * w_words];
            decode_tile_u8(view.code_idx, tw, &mut q256);
            for f in 0..16 {
                let r = nt * 16 + f;
                let row_scale = unit * view.srow_f32[r] as f64;
                for j in 0..16 {
                    out_w_nk[r * k + kt * 16 + j] = (q256[16 * f + j] as f64 - centre) * row_scale;
                }
            }
        }
    }
    if view.rot_in > 1 || view.suh_bits.is_some() {
        for r in 0..n {
            let row = &mut out_w_nk[r * k..(r + 1) * k];
            if view.rot_in > 1 {
                for c0 in (0..k).step_by(view.rot_in) {
                    hadamard_f64_inplace(&mut row[c0..c0 + view.rot_in], view.rot_in);
                }
            }
            if view.suh_bits.is_some() {
                for (c, v) in row.iter_mut().enumerate() {
                    if read_bit_u32(view.suh_bits, c) {
                        *v = -*v;
                    }
                }
            }
        }
    }
    if view.rot_out > 1 || view.svh_bits.is_some() || view.svh_zero.is_some() {
        let mut col = vec![0.0f64; n];
        for c in 0..k {
            for r in 0..n {
                col[r] = out_w_nk[r * k + c];
            }
            if view.rot_out > 1 {
                for r0 in (0..n).step_by(view.rot_out) {
                    hadamard_f64_inplace(&mut col[r0..r0 + view.rot_out], view.rot_out);
                }
            }
            for r in 0..n {
                let mut v = col[r];
                if read_bit_u32(view.svh_zero, r) {
                    v = 0.0;
                } else if read_bit_u32(view.svh_bits, r) {
                    v = -v;
                }
                out_w_nk[r * k + c] = v;
            }
        }
    }
}

/// Builds a synthetic 64-byte-aligned `FTQ2` slab (used by unit tests in `torc-kernels` and `torc-format`).
pub fn build_test_slab(
    code_id: i32,
    rows_n: usize,
    cols_k: usize,
    rot_in: u16,
    rot_out: u16,
    seed: u64,
    with_dead_row: bool,
) -> Vec<u8> {
    let idx = code_index(code_id).expect("valid code_id");
    let meta = CODE_TABLE[idx];
    let suh_words = cols_k.div_ceil(32);
    let svh_words = rows_n.div_ceil(32);
    let off_suh = 64;
    let off_svh = off_suh + suh_words * 4;
    let off_zero = if with_dead_row { off_svh + svh_words * 4 } else { 0 };
    let off_srow = if with_dead_row { off_zero + svh_words * 4 } else { off_svh + svh_words * 4 };
    let off_tiles = (off_srow + rows_n * 4).div_ceil(64) * 64;
    let tile_words = (rows_n / 16) * (cols_k / 16) * meta.words_u32 as usize;
    let total = off_tiles + tile_words * 4;
    let mut buf = vec![0u8; total.div_ceil(64) * 64];

    buf[0..4].copy_from_slice(&FITQ2_MAGIC.to_le_bytes());
    buf[4..6].copy_from_slice(&FITQ2_VERSION.to_le_bytes());
    buf[6..8].copy_from_slice(&FITQ2_SWIZZLE_ORYON_NT_KT_V1.to_le_bytes());
    buf[8..12].copy_from_slice(&code_id.to_le_bytes());
    buf[12..16].copy_from_slice(&(rows_n as u32).to_le_bytes());
    buf[16..20].copy_from_slice(&(cols_k as u32).to_le_bytes());
    buf[20..22].copy_from_slice(&meta.words_u32.to_le_bytes());
    buf[22..24].copy_from_slice(&meta.centre_x2.to_le_bytes());
    buf[24..28].copy_from_slice(&meta.unit_bits.to_le_bytes());
    buf[28..30].copy_from_slice(&rot_in.to_le_bytes());
    buf[30..32].copy_from_slice(&rot_out.to_le_bytes());
    buf[32..36].copy_from_slice(&(off_suh as u32).to_le_bytes());
    buf[36..40].copy_from_slice(&(off_svh as u32).to_le_bytes());
    buf[40..44].copy_from_slice(&(off_zero as u32).to_le_bytes());
    buf[44..48].copy_from_slice(&(off_srow as u32).to_le_bytes());
    buf[48..52].copy_from_slice(&(off_tiles as u32).to_le_bytes());
    buf[52..56].copy_from_slice(&(total as u32).to_le_bytes());

    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for i in 0..suh_words {
        buf[off_suh + 4 * i..off_suh + 4 * i + 4].copy_from_slice(&(next() as u32).to_le_bytes());
    }
    for i in 0..svh_words {
        buf[off_svh + 4 * i..off_svh + 4 * i + 4].copy_from_slice(&(next() as u32).to_le_bytes());
    }
    if with_dead_row {
        buf[off_zero..off_zero + 4].copy_from_slice(&(1u32 << 3).to_le_bytes());
    }
    for i in 0..rows_n {
        let f = 0.02 + ((next() % 1000) as f32) * 0.0001;
        buf[off_srow + 4 * i..off_srow + 4 * i + 4].copy_from_slice(&f.to_le_bytes());
    }
    for i in 0..tile_words {
        let w = if code_id == CODE_PLAIN8 {
            // keep plain8 bytes inside [0..255] u8
            next() as u32
        } else {
            next() as u32
        };
        buf[off_tiles + 4 * i..off_tiles + 4 * i + 4].copy_from_slice(&w.to_le_bytes());
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    #[test]
    fn all_16_codes_raw_mac_and_fp64_parity() {
        let (n, k) = (128usize, 256usize);
        for (ci, meta) in CODE_TABLE.iter().enumerate() {
            let slab = build_test_slab(meta.code_id, n, k, 128, 128, 0x1234 + ci as u64 * 77, true);
            let view = Fitq2View::parse(&slab).expect("valid slab");
            let mut w_f64 = vec![0.0f64; n * k];
            fitq2_dequantize_f64(&view, &mut w_f64);

            // Check dequant_group128_f32 matches f64 oracle
            let mut g0 = vec![0.0f32; 128 * k];
            assert!(fitq2_dequant_group128_f32(&view, 0, &mut g0));
            let max_dg = g0
                .iter()
                .zip(w_f64.iter())
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0.0f64, f64::max);
            assert!(max_dg < 1e-4, "{}: group128 dequant diff {max_dg}", meta.name);

            let ms: &[usize] = if matches!(ci, 7 | 11) {
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 33, 65, 130, 257, 515]
            } else {
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 17, 33, 65, 130]
            };
            for &m in ms {
                // 1. Exact 0-error integer MAC parity
                let a_s8: Vec<i8> = (0..m * k).map(|i| (((i * 37 + ci * 13 + 7) % 251) as i32 - 125) as i8).collect();
                let a8_raw = Fitq2A8::from_raw_int8(&a_s8, m, k, 128);
                let mut ref_s32 = vec![0i32; m * n];
                fitq2_raw_mac_scalar_s32(&view, &a8_raw, &mut ref_s32);

                #[cfg(target_arch = "aarch64")]
                {
                    if std::arch::is_aarch64_feature_detected!("dotprod") {
                        let mut got = vec![0i32; m * n];
                        unsafe { crate::neon_fitq2::fitq2_raw_mac_dotprod_s32(&view, &a8_raw, &mut got) };
                        assert_eq!(got, ref_s32, "{}: dotprod raw MAC mismatch m={m}", meta.name);
                    }
                    if std::arch::is_aarch64_feature_detected!("i8mm")
                        && std::arch::is_aarch64_feature_detected!("dotprod")
                    {
                        let mut got = vec![0i32; m * n];
                        unsafe { crate::neon_fitq2::fitq2_raw_mac_i8mm_s32(&view, &a8_raw, &mut got) };
                        assert_eq!(got, ref_s32, "{}: i8mm raw MAC mismatch m={m}", meta.name);
                    }
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                        let mut got = vec![0i32; m * n];
                        unsafe { crate::x86_fitq2::fitq2_raw_mac_avx2_s32(&view, &a8_raw, &mut got) };
                        assert_eq!(got, ref_s32, "{}: avx2 raw MAC mismatch m={m}", meta.name);
                    }
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                        && std::arch::is_x86_feature_detected!("avxvnni")
                    {
                        let mut got = vec![0i32; m * n];
                        unsafe { crate::x86_fitq2::fitq2_raw_mac_avxvnni_s32(&view, &a8_raw, &mut got) };
                        assert_eq!(got, ref_s32, "{}: avxvnni raw MAC mismatch m={m}", meta.name);
                    }
                    if std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vl")
                        && std::arch::is_x86_feature_detected!("avx512vnni")
                    {
                        let mut got = vec![0i32; m * n];
                        unsafe { crate::x86_fitq2::fitq2_raw_mac_avx512vnni_s32(&view, &a8_raw, &mut got) };
                        assert_eq!(got, ref_s32, "{}: avx512vnni raw MAC mismatch m={m}", meta.name);
                    }
                }

                // 2. End-to-end FP32 vs FP64 reference (Hadamard-128 in/out + suh/svh/svh_zero)
                let x: Vec<f32> = (0..m * k)
                    .map(|i| (((i * 53 + ci * 19) % 1009) as f32 / 504.0) - 1.0)
                    .collect();
                let mut y_ref = vec![0.0f32; m * n];
                for mi in 0..m {
                    for r in 0..n {
                        let mut acc = 0.0f64;
                        for c in 0..k {
                            acc += w_f64[r * k + c] * x[mi * k + c] as f64;
                        }
                        y_ref[mi * n + r] = acc as f32;
                    }
                }
                // Dead row bit 3 must be exactly 0.0
                for mi in 0..m {
                    assert_eq!(y_ref[mi * n + 3], 0.0);
                }

                let mut a8 = Fitq2A8::default();
                a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, m >= 2);
                let mut y_sc = vec![0.0f32; m * n];
                fitq2_matmul_range_scalar(&view, &a8, &mut y_sc, n, 0, n / 16);
                let mut y_rt = vec![0.0f32; m * n];
                fitq2_matmul_range(&view, &a8, &mut y_rt, n, 0, n / 16);

                let cs = cosine(&y_sc, &y_ref);
                let cr = cosine(&y_rt, &y_ref);
                assert!(cs > 0.9995, "{}: scalar cosine {cs} m={m}", meta.name);
                assert!(cr > 0.9995, "{}: runtime cosine {cr} m={m}", meta.name);
                let max_sr = y_sc.iter().zip(y_rt.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_sr < 1e-4, "{}: scalar vs runtime diff {max_sr} m={m}", meta.name);

                #[cfg(target_arch = "x86_64")]
                {
                    let check_x86 = |label: &str, y_got: &[f32]| {
                        let c = cosine(y_got, &y_ref);
                        assert!(c > 0.9995, "{}: {label} cosine {c} m={m}", meta.name);
                        let d = y_sc.iter().zip(y_got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                        assert!(d < 1e-4, "{}: {label} vs scalar diff {d} m={m}", meta.name);
                    };
                    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                        let mut y_avx2 = vec![0.0f32; m * n];
                        unsafe { crate::x86_fitq2::fitq2_avx2_range(&view, &a8, &mut y_avx2, n, 0, n / 16) };
                        check_x86("avx2", &y_avx2);
                        if matches!(m, 1 | 4 | 8 | 17) {
                            let ys = n + 32;
                            let mut y_str = vec![-777.0f32; m * ys];
                            unsafe { crate::x86_fitq2::fitq2_avx2_range(&view, &a8, &mut y_str, ys, 0, n / 16) };
                            for mi in 0..m {
                                assert_eq!(&y_str[mi * ys..mi * ys + n], &y_avx2[mi * n..(mi + 1) * n]);
                                assert!(y_str[mi * ys + n..mi * ys + ys].iter().all(|&v| v == -777.0));
                            }
                        }
                    }
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                        && std::arch::is_x86_feature_detected!("avxvnni")
                    {
                        let mut y_vn = vec![0.0f32; m * n];
                        unsafe { crate::x86_fitq2::fitq2_avxvnni_range(&view, &a8, &mut y_vn, n, 0, n / 16) };
                        check_x86("avxvnni", &y_vn);
                    }
                    if std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vl")
                        && std::arch::is_x86_feature_detected!("avx512vnni")
                    {
                        let mut y_512 = vec![0.0f32; m * n];
                        unsafe { crate::x86_fitq2::fitq2_avx512vnni_range(&view, &a8, &mut y_512, n, 0, n / 16) };
                        check_x86("avx512vnni", &y_512);
                    }
                }

                // 3. Non-contiguous y_stride check on m = 1, 4, 8, 17
                if matches!(m, 1 | 4 | 8 | 17) {
                    let ys = n + 32;
                    let mut y_str = vec![-999.0f32; m * ys];
                    fitq2_matmul_range(&view, &a8, &mut y_str, ys, 0, n / 16);
                    for mi in 0..m {
                        assert_eq!(&y_str[mi * ys..mi * ys + n], &y_rt[mi * n..(mi + 1) * n], "{}: y_stride mismatch m={m}", meta.name);
                        assert!(y_str[mi * ys + n..mi * ys + ys].iter().all(|&v| v == -999.0), "{}: y_stride clobbered guard band m={m}", meta.name);
                    }
                }

                // 4. Bit-exact m-invariance vs m=1 on aarch64 and x86_64
                #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
                if matches!(ci, 0 | 5 | 7 | 11 | 15) && matches!(m, 2 | 3 | 4 | 5 | 6 | 9 | 17 | 65) {
                    for mi in 0..m {
                        let mut a1 = Fitq2A8::default();
                        a1.prepare_from_f32(&x[mi * k..(mi + 1) * k], k, 1, k, view.rot_in, view.suh_bits, false);
                        let mut y1 = vec![0.0f32; n];
                        fitq2_matmul_range(&view, &a1, &mut y1, n, 0, n / 16);
                        let row = &y_rt[mi * n..(mi + 1) * n];
                        assert!(
                            row.iter().zip(&y1).all(|(a, b)| a.to_bits() == b.to_bits()),
                            "{}: m-invariance bit mismatch m={m} row={mi}",
                            meta.name
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn tp_slice_rows_and_cols_exact() {
        let (n, k) = (256usize, 256usize);
        for &cid in &[CODE_FQ2, CODE_FQ4, CODE_PLAIN8] {
            let slab = build_test_slab(cid, n, k, 128, 128, 0x999 + cid as u64, true);
            let view = Fitq2View::parse(&slab).unwrap();
            let x: Vec<f32> = (0..3 * k).map(|i| (((i * 41 + 7) % 997) as f32 / 498.0) - 1.0).collect();
            let mut y_full = vec![0.0f32; 3 * n];
            fitq2_matmul_f32(&view, &x, k, 3, &mut y_full, n);

            // Row split (column-parallel)
            let s0 = slice_fitq2_rows(&slab, 0, n / 2, None).unwrap();
            let s1 = slice_fitq2_rows(&slab, n / 2, n, None).unwrap();
            let mut y0 = vec![0.0f32; 3 * (n / 2)];
            let mut y1 = vec![0.0f32; 3 * (n / 2)];
            fitq2_matmul_f32(&Fitq2View::parse(&s0).unwrap(), &x, k, 3, &mut y0, n / 2);
            fitq2_matmul_f32(&Fitq2View::parse(&s1).unwrap(), &x, k, 3, &mut y1, n / 2);
            for m in 0..3 {
                for r in 0..n / 2 {
                    assert!((y0[m * (n / 2) + r] - y_full[m * n + r]).abs() < 1e-4);
                    assert!((y1[m * (n / 2) + r] - y_full[m * n + n / 2 + r]).abs() < 1e-4);
                }
            }

            // Col split (row-parallel)
            let c0 = slice_fitq2_cols(&slab, 0, k / 2).unwrap();
            let c1 = slice_fitq2_cols(&slab, k / 2, k).unwrap();
            let mut p0 = vec![0.0f32; 3 * n];
            let mut p1 = vec![0.0f32; 3 * n];
            let x0: Vec<f32> = (0..3).flat_map(|m| x[m * k..m * k + k / 2].iter().copied()).collect();
            let x1: Vec<f32> = (0..3).flat_map(|m| x[m * k + k / 2..(m + 1) * k].iter().copied()).collect();
            fitq2_matmul_f32(&Fitq2View::parse(&c0).unwrap(), &x0, k / 2, 3, &mut p0, n);
            fitq2_matmul_f32(&Fitq2View::parse(&c1).unwrap(), &x1, k / 2, 3, &mut p1, n);
            for i in 0..3 * n {
                assert!(((p0[i] + p1[i]) - y_full[i]).abs() < 1e-4, "cid={cid} idx={i}: {} vs {}", p0[i] + p1[i], y_full[i]);
            }
        }
    }

    #[test]
    fn backend_resolution_and_forced_failure() {
        assert!(resolve_backend(Some("bogus-backend")).is_err());
        assert_eq!(resolve_backend(Some("scalar")).unwrap().selected, Fitq2Backend::Scalar);
        #[cfg(not(fitq2_hip))]
        {
            let err = resolve_backend(Some("hip")).expect_err("forced hip must fail without hip feature");
            assert!(err.contains("hip"), "unexpected error: {err}");
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                assert_eq!(
                    resolve_backend(Some("avx512vnni")).unwrap().selected,
                    Fitq2Backend::X86Avx512Vnni
                );
            }
        }
    }

    #[test]
    fn wide_u8_no_maddubs_saturation_all_backends() {
        #[cfg(fitq2_hip)]
        let _tg = crate::hip::test_lock();
        let (n, k) = (128usize, 256usize);
        for &cid in &[CODE_FQ5, CODE_FQ5P5, CODE_FQ6, CODE_PLAIN8] {
            let mut slab = build_test_slab(cid, n, k, 128, 128, 0xFACE + cid as u64, false);
            if cid == CODE_PLAIN8 {
                let v = Fitq2View::parse(&slab).unwrap();
                let off_tiles = rd_u32(&slab, 48) as usize;
                let tlen = v.tiles_bytes.len();
                slab[off_tiles..off_tiles + tlen].fill(0xFF);
            }
            let view = Fitq2View::parse(&slab).unwrap();
            for &m in &[1usize, 3, 5, 17] {
                let a_s8: Vec<i8> = (0..m * k).map(|i| if (i & 1) == 0 { -128i8 } else { 127i8 }).collect();
                let a8_raw = Fitq2A8::from_raw_int8(&a_s8, m, k, 128);
                let mut ref_s32 = vec![0i32; m * n];
                fitq2_raw_mac_scalar_s32(&view, &a8_raw, &mut ref_s32);

                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                        let mut got = vec![0i32; m * n];
                        unsafe { crate::x86_fitq2::fitq2_raw_mac_avx2_s32(&view, &a8_raw, &mut got) };
                        assert_eq!(got, ref_s32, "avx2 saturation cid={cid} m={m}");
                    }
                    if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                        && std::arch::is_x86_feature_detected!("avxvnni")
                    {
                        let mut got = vec![0i32; m * n];
                        unsafe { crate::x86_fitq2::fitq2_raw_mac_avxvnni_s32(&view, &a8_raw, &mut got) };
                        assert_eq!(got, ref_s32, "avxvnni saturation cid={cid} m={m}");
                    }
                    if std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vl")
                        && std::arch::is_x86_feature_detected!("avx512vnni")
                    {
                        let mut got = vec![0i32; m * n];
                        unsafe { crate::x86_fitq2::fitq2_raw_mac_avx512vnni_s32(&view, &a8_raw, &mut got) };
                        assert_eq!(got, ref_s32, "avx512vnni saturation cid={cid} m={m}");
                    }
                }
                #[cfg(fitq2_hip)]
                {
                    let mut got_g = vec![0i32; m * n];
                    crate::hip::fitq2_hip_raw_mac_s32(&view, &a8_raw, &mut got_g, false).unwrap();
                    assert_eq!(got_g, ref_s32, "hip gemv saturation cid={cid} m={m}");
                    let mut got_w = vec![0i32; m * n];
                    crate::hip::fitq2_hip_raw_mac_s32(&view, &a8_raw, &mut got_w, true).unwrap();
                    assert_eq!(got_w, ref_s32, "hip wmma saturation cid={cid} m={m}");
                }
            }
        }
        #[cfg(fitq2_hip)]
        crate::hip::clear_weight_cache();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn hadamard_and_quantize_x86_parity() {
        if !std::arch::is_x86_feature_detected!("avx2") || !std::arch::is_x86_feature_detected!("fma") {
            return;
        }
        for &b in &[16usize, 32, 64, 128] {
            let mut ref_h: Vec<f32> = (0..b).map(|i| (((i * 29 + 3) % 97) as f32 / 48.0) - 1.0).collect();
            let mut got_h = ref_h.clone();
            hadamard_f32_scalar(&mut ref_h, b);
            unsafe { crate::x86_fitq2::hadamard_avx2_f32(&mut got_h, b) };
            let max_d = ref_h.iter().zip(&got_h).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-5, "hadamard b={b} max_d={max_d}");

            let cases: [Vec<f32>; 4] = [
                vec![0.0f32; b],
                (0..b).map(|i| (i as f32 - (b as f32) * 0.5) * 1e-30).collect(),
                (0..b).map(|i| (i as f32 % 32.0) - 15.5).collect(),
                (0..b).map(|i| if i == 3 { 300.0 } else { (((i * 17) % 101) as f32 / 50.0) - 1.0 }).collect(),
            ];
            for (ci, x) in cases.iter().enumerate() {
                let mut q_ref = vec![0i8; b];
                let mut q_got = vec![0i8; b];
                let (sx_ref, sum_ref) = quantize_block_a8_scalar(x, &mut q_ref);
                let (sx_got, sum_got) = unsafe { crate::x86_fitq2::quantize_block_avx2_a8(x, &mut q_got) };
                assert!((sx_ref - sx_got).abs() <= 1e-6 * sx_ref.abs().max(1.0), "case={ci} b={b} sx");
                assert_eq!(sum_got, q_got.iter().map(|&v| v as i32).sum::<i32>(), "case={ci} b={b} sum integrity");
                let max_q = q_ref.iter().zip(&q_got).map(|(&a, &c)| (a as i32 - c as i32).abs()).max().unwrap();
                assert!(max_q <= 1, "case={ci} b={b} max_q={max_q} (sum_ref={sum_ref} sum_got={sum_got})");
            }
        }
    }

    #[cfg(fitq2_hip)]
    #[test]
    fn hip_all_16_codes_gemv_and_wmma_parity() {
        let _tg = crate::hip::test_lock();
        crate::hip::clear_weight_cache();
        let (n, k) = (128usize, 256usize);
        for (ci, meta) in CODE_TABLE.iter().enumerate() {
            let slab = build_test_slab(meta.code_id, n, k, 128, 128, 0x4242 + ci as u64 * 31, true);
            let view = Fitq2View::parse(&slab).expect("valid slab");
            let mut w_f64 = vec![0.0f64; n * k];
            fitq2_dequantize_f64(&view, &mut w_f64);

            for &m in &[1usize, 2, 3, 4, 5, 16, 17, 33, 65] {
                let a_s8: Vec<i8> = (0..m * k).map(|i| (((i * 37 + ci * 13 + 7) % 251) as i32 - 125) as i8).collect();
                let a8_raw = Fitq2A8::from_raw_int8(&a_s8, m, k, 128);
                let mut ref_s32 = vec![0i32; m * n];
                fitq2_raw_mac_scalar_s32(&view, &a8_raw, &mut ref_s32);

                let mut got_g = vec![0i32; m * n];
                crate::hip::fitq2_hip_raw_mac_s32(&view, &a8_raw, &mut got_g, false).unwrap();
                assert_eq!(got_g, ref_s32, "{}: hip gemv raw MAC mismatch m={m}", meta.name);

                let mut got_w = vec![0i32; m * n];
                crate::hip::fitq2_hip_raw_mac_s32(&view, &a8_raw, &mut got_w, true).unwrap();
                assert_eq!(got_w, ref_s32, "{}: hip wmma raw MAC mismatch m={m}", meta.name);

                let x: Vec<f32> = (0..m * k)
                    .map(|i| (((i * 53 + ci * 19) % 1009) as f32 / 504.0) - 1.0)
                    .collect();
                let mut y_ref = vec![0.0f32; m * n];
                for mi in 0..m {
                    for r in 0..n {
                        let mut acc = 0.0f64;
                        for c in 0..k {
                            acc += w_f64[r * k + c] * x[mi * k + c] as f64;
                        }
                        y_ref[mi * n + r] = acc as f32;
                    }
                }
                let mut a8 = Fitq2A8::default();
                a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, false);
                let ys = n + 32;
                let mut y_hip = vec![-555.0f32; m * ys];
                crate::hip::fitq2_hip_matmul_range(&view, &a8, &mut y_hip, ys, 0, n / 16).unwrap();
                let mut y_tight = vec![0.0f32; m * n];
                for mi in 0..m {
                    assert_eq!(y_hip[mi * ys + 3], 0.0, "{}: dead row nonzero m={m}", meta.name);
                    assert!(y_hip[mi * ys + n..mi * ys + ys].iter().all(|&v| v == -555.0));
                    y_tight[mi * n..(mi + 1) * n].copy_from_slice(&y_hip[mi * ys..mi * ys + n]);
                }
                let cs = cosine(&y_tight, &y_ref);
                assert!(cs > 0.9995, "{}: hip cosine {cs} m={m}", meta.name);
            }
        }
        // DeltaNet row-reorder flag check (144 divisible by 72 and 36)
        let mut slab_r = build_test_slab(CODE_FQ3P5, 144, 256, 128, 1, 0x7777, false);
        slab_r[60..64].copy_from_slice(&FITQ2_FLAG_REORDER_DELTANET_24X3.to_le_bytes());
        let vr = Fitq2View::parse(&slab_r).unwrap();
        let x: Vec<f32> = (0..3 * 256).map(|i| (((i * 23) % 97) as f32 / 48.0) - 1.0).collect();
        let mut a8 = Fitq2A8::default();
        a8.prepare_from_f32(&x, 256, 3, 256, vr.rot_in, vr.suh_bits, false);
        let mut y_sc = vec![0.0f32; 3 * 144];
        let mut y_hp = vec![0.0f32; 3 * 144];
        fitq2_matmul_range_scalar(&vr, &a8, &mut y_sc, 144, 0, 144 / 16);
        crate::hip::fitq2_hip_matmul_range(&vr, &a8, &mut y_hp, 144, 0, 144 / 16).unwrap();
        let diff = y_sc.iter().zip(&y_hp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 1e-4, "hip deltanet reorder diff={diff}");
        crate::hip::clear_weight_cache();
    }

    #[cfg(fitq2_hip)]
    #[test]
    fn hip_moe_layer_matches_scalar_cpu() {
        let _tg = crate::hip::test_lock();
        crate::hip::clear_weight_cache();
        let (lat, d_ff, clamp) = (256usize, 512usize, 16.0f32);
        let codes = [CODE_FQ1P5, CODE_FQ1P75, CODE_FQ2, CODE_FQ2P5];

        let run_case = |n_tok: usize, n_act: usize, distinct_suh: bool, seed_base: u64| {
            let mut up_slabs = Vec::with_capacity(n_act);
            let mut dn_slabs = Vec::with_capacity(n_act);
            for ei in 0..n_act {
                let cu = codes[ei % codes.len()];
                let cd = codes[(ei + 1) % codes.len()];
                let mut u = build_test_slab(cu, d_ff, lat, 128, 128, seed_base + ei as u64 * 17, true);
                let d = build_test_slab(cd, lat, d_ff, 128, 128, seed_base + 1000 + ei as u64 * 19, true);
                // Force identical up.suh_bits when distinct_suh == false, and distinct patterns otherwise.
                let off_suh = rd_u32(&u, 32) as usize;
                let suh_words = lat.div_ceil(32);
                if off_suh != 0 {
                    for wi in 0..suh_words {
                        let pat = if distinct_suh {
                            (ei as u32 + 1).wrapping_mul(0x9E37_79B9) ^ wi as u32
                        } else {
                            0xA55A_33CCu32.wrapping_add(wi as u32 * 0x1111_0001)
                        };
                        u[off_suh + wi * 4..off_suh + wi * 4 + 4].copy_from_slice(&pat.to_le_bytes());
                    }
                }
                up_slabs.push(u);
                dn_slabs.push(d);
            }
            let x_in: Vec<f32> = (0..n_tok * lat)
                .map(|i| (((i * 41 + 13) % 1009) as f32 / 504.0) - 1.0)
                .collect();
            let items_vec: Vec<Vec<(usize, f32)>> = (0..n_act)
                .map(|ei| {
                    if n_tok == 1 {
                        vec![(0usize, 0.05 + (ei as f32) * 0.015)]
                    } else {
                        let cnt = 2 + (ei * 3) % 9;
                        (0..cnt)
                            .map(|j| ((ei * 7 + j * 5) % n_tok, 0.04 + ((ei + j) % 5) as f32 * 0.02))
                            .collect()
                    }
                })
                .collect();

            // Exact scalar reference (using the exact clamped_relu2 formula)
            let mut y_ref = vec![0.0f32; n_tok * lat];
            for ei in 0..n_act {
                let uv = Fitq2View::parse(&up_slabs[ei]).unwrap();
                let dv = Fitq2View::parse(&dn_slabs[ei]).unwrap();
                let items = &items_vec[ei];
                let m = items.len();
                let mut gx = vec![0.0f32; m * lat];
                for (j, &(tok, _)) in items.iter().enumerate() {
                    gx[j * lat..(j + 1) * lat].copy_from_slice(&x_in[tok * lat..(tok + 1) * lat]);
                }
                let mut a8_in = Fitq2A8::default();
                a8_in.prepare_from_f32(&gx, lat, m, lat, 128, uv.suh_bits, false);
                let mut h = vec![0.0f32; m * d_ff];
                fitq2_matmul_range_scalar(&uv, &a8_in, &mut h, d_ff, 0, d_ff / 16);
                let inv = 1.0 / clamp;
                for v in &mut h {
                    let a = *v;
                    *v = if a <= 0.0 {
                        0.0
                    } else {
                        let t = clamp * (a * inv).tanh();
                        t * t
                    };
                }
                let mut a8_h = Fitq2A8::default();
                a8_h.prepare_from_f32(&h, d_ff, m, d_ff, 128, dv.suh_bits, false);
                let mut out_e = vec![0.0f32; m * lat];
                fitq2_matmul_range_scalar(&dv, &a8_h, &mut out_e, lat, 0, lat / 16);
                for (j, &(tok, wt)) in items.iter().enumerate() {
                    for c in 0..lat {
                        y_ref[tok * lat + c] += wt * out_e[j * lat + c];
                    }
                }
            }

            let active: Vec<(Fitq2View<'_>, Fitq2View<'_>, &[(usize, f32)])> = (0..n_act)
                .map(|ei| {
                    (
                        Fitq2View::parse(&up_slabs[ei]).unwrap(),
                        Fitq2View::parse(&dn_slabs[ei]).unwrap(),
                        items_vec[ei].as_slice(),
                    )
                })
                .collect();
            let mut y_hip_a8 = vec![0.0f32; n_tok * lat];
            let ran_a8 = crate::hip::fitq2_hip_moe_layer_with_mode(false, &x_in, lat, d_ff, n_tok, clamp, &active, &mut y_hip_a8).unwrap();
            assert!(ran_a8, "expected fused HIP A8 MoE path to execute");
            let max_err_a8 = y_ref.iter().zip(&y_hip_a8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let cs_a8 = cosine(&y_hip_a8, &y_ref);
            assert!(
                cs_a8 > 0.9999 && max_err_a8 < 1e-3,
                "hip_moe_a8 n_tok={n_tok} n_act={n_act} distinct_suh={distinct_suh}: cs={cs_a8} max_err={max_err_a8}"
            );

            let mut y_hip_a16 = vec![0.0f32; n_tok * lat];
            let ran_a16 = crate::hip::fitq2_hip_moe_layer_with_mode(true, &x_in, lat, d_ff, n_tok, clamp, &active, &mut y_hip_a16).unwrap();
            assert!(ran_a16, "expected fused HIP A16 MoE path to execute");
            let cs_a16 = cosine(&y_hip_a16, &y_ref);
            // A16 compares against A8-quantized y_ref (plus independent scalar_f32 oracle tested below).
            assert!(
                cs_a16 > 0.9995,
                "hip_moe_a16 n_tok={n_tok} n_act={n_act} distinct_suh={distinct_suh}: cs={cs_a16}"
            );
        };

        run_case(1, 10, false, 0x2001);
        run_case(1, 10, true, 0x3001);
        run_case(37, 12, false, 0x4001);
        run_case(37, 12, true, 0x5001);
        crate::hip::clear_weight_cache();
    }

    /// Independent portable FP32 scalar reference (dequant + WHT-128 in/out + suh/svh/svh_zero signs).
    pub(crate) fn scalar_matmul_f32_ref(view: &Fitq2View<'_>, x: &[f32], m: usize, out: &mut [f32]) {
        let mut w_f64 = vec![0.0f64; view.rows_n * view.cols_k];
        fitq2_dequantize_f64(view, &mut w_f64);
        for mi in 0..m {
            for r in 0..view.rows_n {
                let mut acc = 0.0f64;
                for c in 0..view.cols_k {
                    acc += w_f64[r * view.cols_k + c] * x[mi * view.cols_k + c] as f64;
                }
                out[mi * view.rows_n + r] = acc as f32;
            }
        }
    }

    #[cfg(fitq2_hip)]
    #[test]
    fn hip_a16_all_16_codes_gemv_and_wmma_parity() {
        let _tg = crate::hip::test_lock();
        crate::hip::clear_weight_cache();
        let (n, k) = (128usize, 256usize);
        for (ci, meta) in CODE_TABLE.iter().enumerate() {
            for &rot_out in &[128u16, 1u16] {
                let slab = build_test_slab(meta.code_id, n, k, 128, rot_out, 0x7171 + ci as u64 * 43 + rot_out as u64, true);
                let view = Fitq2View::parse(&slab).expect("valid slab");
                for &m in &[1usize, 2, 3, 4, 5, 16, 17, 33, 65] {
                    let x: Vec<f32> = (0..m * k)
                        .map(|i| (((i * 53 + ci * 19 + 3) % 1009) as f32 / 504.0) - 1.0)
                        .collect();
                    let mut y_ref = vec![0.0f32; m * n];
                    scalar_matmul_f32_ref(&view, &x, m, &mut y_ref);
                    for &mode in &[1i32, 2i32] {
                        let ys = n + 32;
                        let mut y_hip = vec![-555.0f32; m * ys];
                        crate::hip::fitq2_hip_matmul_f32_mode(&view, &x, k, m, &mut y_hip, ys, 0, n / 16, mode)
                            .unwrap_or_else(|e| panic!("{} rot_out={rot_out} m={m} mode={mode}: {e}", meta.name));
                        let mut y_tight = vec![0.0f32; m * n];
                        for mi in 0..m {
                            assert_eq!(y_hip[mi * ys + 3], 0.0, "{}: dead row nonzero rot_out={rot_out} m={m} mode={mode}", meta.name);
                            assert!(y_hip[mi * ys + n..mi * ys + ys].iter().all(|&v| v == -555.0));
                            y_tight[mi * n..(mi + 1) * n].copy_from_slice(&y_hip[mi * ys..mi * ys + n]);
                        }
                        let cs = cosine(&y_tight, &y_ref);
                        assert!(
                            cs > 0.9999,
                            "{}: hip a16 cosine {cs} rot_out={rot_out} m={m} mode={mode}",
                            meta.name
                        );
                    }
                }
            }
        }
        // Check DeltaNet reorder + row slice [2..6]
        let slab_s = build_test_slab(CODE_FQ3P5, 128, 256, 128, 128, 0x8899, false);
        let vs = Fitq2View::parse(&slab_s).unwrap();
        let x: Vec<f32> = (0..5 * 256).map(|i| (((i * 17) % 97) as f32 / 48.0) - 1.0).collect();
        let mut y_full = vec![0.0f32; 5 * 128];
        let mut y_ref = vec![0.0f32; 5 * 128];
        scalar_matmul_f32_ref(&vs, &x, 5, &mut y_ref);
        crate::hip::fitq2_hip_matmul_f32_mode(&vs, &x, 256, 5, &mut y_full, 128, 0, 8, 2).unwrap();
        assert!(cosine(&y_full, &y_ref) > 0.9999);
        let mut y_slice = vec![0.0f32; 5 * 128];
        crate::hip::fitq2_hip_matmul_f32_mode(&vs, &x, 256, 5, &mut y_slice, 128, 2, 6, 2).unwrap();
        assert!(y_slice.iter().any(|&v| v != 0.0));
        // Also test shared-weight 4-wave (M=100) and 8-wave (M=260) dense prefill WMMA paths with K=1024 (+32B x_pitch pad!)
        let slab_p = build_test_slab(CODE_FQ2P5, 128, 1024, 128, 128, 0x99AA, true);
        let vp = Fitq2View::parse(&slab_p).unwrap();
        for &m in &[100usize, 260usize] {
            let xp: Vec<f32> = (0..m * 1024).map(|i| (((i * 37 + 11) % 997) as f32 / 498.0) - 1.0).collect();
            let mut yp_ref = vec![0.0f32; m * 128];
            let mut yp_hip = vec![0.0f32; m * 128];
            scalar_matmul_f32_ref(&vp, &xp, m, &mut yp_ref);
            crate::hip::fitq2_hip_matmul_f32_mode(&vp, &xp, 1024, m, &mut yp_hip, 128, 0, 8, 2).unwrap();
            let cs = cosine(&yp_hip, &yp_ref);
            assert!(cs > 0.9999, "shared prefill K=1024 M={m} cosine {cs}");
        }
        crate::hip::clear_weight_cache();
    }

    #[cfg(fitq2_hip)]
    #[test]
    fn hip_n_blk_gt_4_shapes_parity() {
        let _tg = crate::hip::test_lock();
        crate::hip::clear_weight_cache();
        // K=768 -> n_blk = 6 > 4 (exercises multi-iteration kb_base += blks_per_iter loops)
        let shapes: &[(usize, usize)] = &[(256, 768), (128, 768)];
        let codes: &[i32] = &[CODE_FQ1P5, CODE_FQ2P5, CODE_FQ3P5, CODE_FQ4, CODE_PLAIN8];
        let ms: &[usize] = &[1, 2, 3, 4, 5, 17, 33];
        for &(n, k) in shapes {
            for (ci, &cid) in codes.iter().enumerate() {
                let slab = build_test_slab(cid, n, k, 128, 128, 0xC100 + n as u64 * 17 + ci as u64 * 53, true);
                let view = Fitq2View::parse(&slab).expect("valid n_blk>4 slab");
                for &m in ms {
                    let x: Vec<f32> = (0..m * k)
                        .map(|i| (((i * 47 + ci * 29 + n) % 1009) as f32 / 504.0) - 1.0)
                        .collect();
                    let ys = n + 32;

                    // A8 path: fitq2_hip_matmul_range vs fitq2_matmul_range_scalar
                    let mut a8 = Fitq2A8::default();
                    a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, false);
                    let mut y_a8_sc = vec![0.0f32; m * n];
                    fitq2_matmul_range_scalar(&view, &a8, &mut y_a8_sc, n, 0, n / 16);
                    let mut y_a8_hip = vec![-666.0f32; m * ys];
                    crate::hip::fitq2_hip_matmul_range(&view, &a8, &mut y_a8_hip, ys, 0, n / 16)
                        .unwrap_or_else(|e| panic!("a8 {n}x{k} cid={cid} m={m}: {e}"));
                    let mut y_a8_tight = vec![0.0f32; m * n];
                    for mi in 0..m {
                        assert_eq!(y_a8_hip[mi * ys + 3], 0.0, "a8 dead row nonzero {n}x{k} cid={cid} m={m}");
                        assert!(y_a8_hip[mi * ys + n..mi * ys + ys].iter().all(|&v| v == -666.0));
                        y_a8_tight[mi * n..(mi + 1) * n].copy_from_slice(&y_a8_hip[mi * ys..mi * ys + n]);
                    }
                    let cs_a8 = cosine(&y_a8_tight, &y_a8_sc);
                    let max_a8 = y_a8_tight.iter().zip(&y_a8_sc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(
                        cs_a8 > 0.9999 && max_a8 < 1e-3,
                        "a8 {n}x{k} cid={cid} m={m}: cs={cs_a8} max_diff={max_a8}"
                    );

                    // A16 path: fitq2_hip_matmul_f32_mode (GEMV=1, WMMA=2) vs scalar_matmul_f32_ref
                    let mut y_f32_ref = vec![0.0f32; m * n];
                    scalar_matmul_f32_ref(&view, &x, m, &mut y_f32_ref);
                    for &mode in &[1i32, 2i32] {
                        let mut y_a16_hip = vec![-555.0f32; m * ys];
                        crate::hip::fitq2_hip_matmul_f32_mode(&view, &x, k, m, &mut y_a16_hip, ys, 0, n / 16, mode)
                            .unwrap_or_else(|e| panic!("a16 {n}x{k} cid={cid} m={m} mode={mode}: {e}"));
                        let mut y_a16_tight = vec![0.0f32; m * n];
                        for mi in 0..m {
                            assert_eq!(y_a16_hip[mi * ys + 3], 0.0, "a16 dead row nonzero {n}x{k} cid={cid} m={m} mode={mode}");
                            assert!(y_a16_hip[mi * ys + n..mi * ys + ys].iter().all(|&v| v == -555.0));
                            y_a16_tight[mi * n..(mi + 1) * n].copy_from_slice(&y_a16_hip[mi * ys..mi * ys + n]);
                        }
                        let cs_a16 = cosine(&y_a16_tight, &y_f32_ref);
                        assert!(
                            cs_a16 > 0.9999,
                            "a16 {n}x{k} cid={cid} m={m} mode={mode}: cs={cs_a16}"
                        );
                    }
                }
            }
        }
        crate::hip::clear_weight_cache();
    }

    #[cfg(fitq2_cuda)]
    #[test]
    fn cuda_all_16_codes_raw_mac_and_matmul_parity() {
        let _tg = crate::cuda::test_lock();
        crate::cuda::clear_weight_cache();
        let info = crate::cuda::device_info().expect("CUDA device init");
        assert!(!info.name.is_empty());
        eprintln!(
            "CUDA device: {} (dev={}, {}, total={:.1} MiB, free={:.1} MiB)",
            info.name,
            info.dev_id,
            info.arch_string(),
            info.total_mem_bytes as f64 / (1u64 << 20) as f64,
            info.free_mem_bytes as f64 / (1u64 << 20) as f64,
        );
        let before = crate::cuda::stats();
        let (n, k) = (128usize, 256usize);
        for (ci, meta) in CODE_TABLE.iter().enumerate() {
            let slab = build_test_slab(meta.code_id, n, k, 128, 128, 0x5151 + ci as u64 * 37, true);
            let view = Fitq2View::parse(&slab).expect("valid slab");
            for &m in &[1usize, 4usize, 17usize] {
                let a_s8: Vec<i8> = (0..m * k).map(|i| (((i * 37 + ci * 13 + 7) % 251) as i32 - 125) as i8).collect();
                let a8_raw = Fitq2A8::from_raw_int8(&a_s8, m, k, 128);
                let mut ref_s32 = vec![0i32; m * n];
                fitq2_raw_mac_scalar_s32(&view, &a8_raw, &mut ref_s32);

                let mut got_s32 = vec![0i32; m * n];
                crate::cuda::fitq2_cuda_raw_mac_s32(&view, &a8_raw.q8_linear, m, &mut got_s32).unwrap();
                assert_eq!(got_s32, ref_s32, "{}: cuda raw MAC mismatch m={m}", meta.name);

                let x: Vec<f32> = (0..m * k)
                    .map(|i| (((i * 53 + ci * 19) % 1009) as f32 / 504.0) - 1.0)
                    .collect();
                let mut a8 = Fitq2A8::default();
                a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, false);
                let ys = n + 32;
                let mut y_sc = vec![-555.0f32; m * ys];
                let mut y_cu = vec![-555.0f32; m * ys];
                fitq2_matmul_range_scalar(&view, &a8, &mut y_sc, ys, 0, n / 16);
                crate::cuda::fitq2_cuda_matmul_range(&view, &a8, &mut y_cu, ys, 0, n / 16).unwrap();

                for mi in 0..m {
                    assert!(
                        y_cu[mi * ys + n..mi * ys + ys].iter().all(|&v| v == -555.0),
                        "{}: cuda clobbered stride padding m={m}",
                        meta.name
                    );
                    let d = y_sc[mi * ys..mi * ys + n]
                        .iter()
                        .zip(&y_cu[mi * ys..mi * ys + n])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(d < 1e-4, "{}: cuda vs scalar diff={d} m={m}", meta.name);
                }
            }
        }
        // Test non-zero nt_begin slice, dead rows (svh_zero), and larger K=768 (multi-block) + batch launch
        let slab_l = build_test_slab(CODE_FQ2P5, 256, 768, 128, 128, 0x99AA, true);
        let view_l = Fitq2View::parse(&slab_l).expect("valid slab");
        for &m in &[1usize, 3usize, 8usize, 64usize] {
            let x: Vec<f32> = (0..m * 768).map(|i| (((i * 47 + 11) % 1009) as f32 / 504.0) - 1.0).collect();
            let mut a8 = Fitq2A8::default();
            a8.prepare_from_f32(&x, 768, m, 768, view_l.rot_in, view_l.suh_bits, false);
            let mut y_sc = vec![-777.0f32; m * 256];
            let mut y_cu = vec![-777.0f32; m * 256];
            fitq2_matmul_range_scalar(&view_l, &a8, &mut y_sc, 256, 8, 16);
            crate::cuda::fitq2_cuda_matmul_range(&view_l, &a8, &mut y_cu, 256, 8, 16).unwrap();
            for mi in 0..m {
                assert!(y_cu[mi * 256..mi * 256 + 128].iter().all(|&v| v == -777.0));
                let d = y_sc[mi * 256 + 128..mi * 256 + 256]
                    .iter()
                    .zip(&y_cu[mi * 256 + 128..mi * 256 + 256])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(d < 1e-4, "slice K=768 m={m} diff={d}");
            }
        }
        // Test multi-matrix batch launcher
        let slab_b = build_test_slab(CODE_FQ3, 128, 768, 128, 128, 0xBEEF, true);
        let view_b = Fitq2View::parse(&slab_b).expect("valid slab");
        let xb: Vec<f32> = (0..4 * 768).map(|i| (((i * 29 + 3) % 997) as f32 / 498.0) - 1.0).collect();
        let mut a8_b = Fitq2A8::default();
        a8_b.prepare_from_f32(&xb, 768, 4, 768, 128, view_l.suh_bits, false);
        let mut ya = vec![0.0f32; 4 * 256];
        let mut yb = vec![0.0f32; 4 * 128];
        let mut ra = vec![0.0f32; 4 * 256];
        let mut rb = vec![0.0f32; 4 * 128];
        fitq2_matmul_range_scalar(&view_l, &a8_b, &mut ra, 256, 0, 16);
        fitq2_matmul_range_scalar(&view_b, &a8_b, &mut rb, 128, 0, 8);
        crate::cuda::matmul_batch(&mut [
            (&view_l, &a8_b, &mut ya, 256),
            (&view_b, &a8_b, &mut yb, 128),
        ])
        .unwrap();
        let da = ra.iter().zip(&ya).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let db = rb.iter().zip(&yb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(da < 1e-4 && db < 1e-4, "batch parity failed da={da} db={db}");

        let after = crate::cuda::stats();
        assert!(after.launches > before.launches);
        crate::cuda::clear_weight_cache();
    }

    #[cfg(fitq2_cuda)]
    #[test]
    #[ignore]
    fn cuda_gemv_and_prefill_bench() {
        let _tg = crate::cuda::test_lock();
        crate::cuda::clear_weight_cache();
        let info = crate::cuda::device_info().expect("CUDA init");
        // Gemma 4 12B FFN gate shape: N=15360, K=3840 (fq2 = 2.0 bpw)
        let (n, k) = (15360usize, 3840usize);
        let slab = build_test_slab(CODE_FQ2, n, k, 128, 128, 0xCAFE, false);
        let view = Fitq2View::parse(&slab).expect("valid slab");
        let wbytes = view.tiles_bytes.len() as f64;
        for &m in &[1usize, 128usize, 256usize] {
            let x: Vec<f32> = (0..m * k).map(|i| (((i * 17) % 101) as f32 / 50.0) - 1.0).collect();
            let mut a8 = Fitq2A8::default();
            a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, false);
            let mut y = vec![0.0f32; m * n];
            // Warmup (uploads slab + allocates staging)
            crate::cuda::fitq2_cuda_matmul_range(&view, &a8, &mut y, n, 0, n / 16).unwrap();
            let reps = if m == 1 { 50 } else { 10 };
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                crate::cuda::fitq2_cuda_matmul_range(&view, &a8, &mut y, n, 0, n / 16).unwrap();
            }
            let dt = t0.elapsed().as_secs_f64() / reps as f64;
            let bw = (wbytes / 1e9) / dt;
            let tops = (2.0 * n as f64 * k as f64 * m as f64 / 1e12) / dt;
            eprintln!(
                "CUDA {} ({}) N={n} K={k} fq2 m={m:3}: {:.3} ms | eff_w_bw={bw:.1} GB/s | {tops:.2} TOP/s",
                info.name, info.arch_string(), dt * 1e3
            );
        }
        crate::cuda::clear_weight_cache();
    }

    #[cfg(fitq2_metal)]
    #[test]
    fn metal_all_16_codes_raw_mac_packed_and_expanded_parity() {
        let info = crate::metal::device_info().expect("Metal device init");
        assert!(!info.name.is_empty());
        let before = crate::metal::stats();
        let (n, k) = (128usize, 256usize);
        for (ci, meta) in CODE_TABLE.iter().enumerate() {
            let slab = build_test_slab(meta.code_id, n, k, 128, 128, 0x5151 + ci as u64 * 37, true);
            let view = Fitq2View::parse(&slab).expect("valid slab");
            for &m in &[1usize, 4usize, 17usize] {
                let a_s8: Vec<i8> = (0..m * k).map(|i| (((i * 37 + ci * 13 + 7) % 251) as i32 - 125) as i8).collect();
                let a8_raw = Fitq2A8::from_raw_int8(&a_s8, m, k, 128);
                let mut ref_s32 = vec![0i32; m * n];
                fitq2_raw_mac_scalar_s32(&view, &a8_raw, &mut ref_s32);

                let mut got_s32 = vec![0i32; m * n];
                crate::metal::raw_mac_s32(&view, &a8_raw, &mut got_s32).unwrap();
                assert_eq!(got_s32, ref_s32, "{}: metal raw MAC mismatch m={m}", meta.name);

                let x: Vec<f32> = (0..m * k)
                    .map(|i| (((i * 53 + ci * 19) % 1009) as f32 / 504.0) - 1.0)
                    .collect();
                let mut a8 = Fitq2A8::default();
                a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, false);
                let ys = n + 32;
                let mut y_sc = vec![-555.0f32; m * ys];
                let mut y_pk = vec![-555.0f32; m * ys];
                let mut y_ex = vec![-555.0f32; m * ys];
                fitq2_matmul_range_scalar(&view, &a8, &mut y_sc, ys, 0, n / 16);
                crate::metal::matmul_range_mode(&view, &a8, &mut y_pk, ys, 0, n / 16, false).unwrap();
                crate::metal::matmul_range_mode(&view, &a8, &mut y_ex, ys, 0, n / 16, true).unwrap();

                for mi in 0..m {
                    assert!(y_pk[mi * ys + n..mi * ys + ys].iter().all(|&v| v == -555.0));
                    assert!(y_ex[mi * ys + n..mi * ys + ys].iter().all(|&v| v == -555.0));
                    let d_pk = y_sc[mi * ys..mi * ys + n]
                        .iter()
                        .zip(&y_pk[mi * ys..mi * ys + n])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    let d_ex = y_pk[mi * ys..mi * ys + n]
                        .iter()
                        .zip(&y_ex[mi * ys..mi * ys + n])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    assert!(d_pk < 1e-4, "{}: metal packed vs scalar diff={d_pk} m={m}", meta.name);
                    assert_eq!(d_ex, 0.0, "{}: metal expanded vs packed not bit-exact diff={d_ex} m={m}", meta.name);
                }
            }
        }
        let after = crate::metal::stats();
        assert!(after.dispatches > before.dispatches);
        assert!(after.expand_dispatches >= 16);
    }

    #[test]
    fn expand_to_plain8_all_15_codes_bit_exact() {
        let (n, k) = (128usize, 256usize);
        for (ci, meta) in CODE_TABLE.iter().enumerate() {
            let slab = build_test_slab(meta.code_id, n, k, 128, 128, 0x7373 + ci as u64 * 41, true);
            let view = Fitq2View::parse(&slab).expect("valid slab");
            if meta.code_id == CODE_PLAIN8 {
                continue;
            }
            let expanded = expand_slab_to_plain8_tiles(&view);
            let exp_view = Fitq2View {
                code_id: CODE_PLAIN8,
                code_idx: 15,
                words_per_tile: 64,
                tiles_bytes: &expanded,
                ..view
            };

            for &m in &[1usize, 4usize] {
                let x: Vec<f32> = (0..m * k)
                    .map(|i| (((i * 61 + ci * 17) % 1009) as f32 / 504.0) - 1.0)
                    .collect();
                let mut a8 = Fitq2A8::default();
                a8.prepare_from_f32(&x, k, m, k, view.rot_in, view.suh_bits, false);
                let mut y_orig = vec![0.0f32; m * n];
                let mut y_exp = vec![0.0f32; m * n];
                fitq2_matmul_range_scalar(&view, &a8, &mut y_orig, n, 0, n / 16);
                fitq2_matmul_range_scalar(&exp_view, &a8, &mut y_exp, n, 0, n / 16);
                assert_eq!(
                    y_orig, y_exp,
                    "{}: expanded plain8 scalar mismatch m={m}",
                    meta.name
                );

                let mut y_cpu_orig = vec![0.0f32; m * n];
                let mut y_cpu_exp = vec![0.0f32; m * n];
                fitq2_matmul_range(&view, &a8, &mut y_cpu_orig, n, 0, n / 16);
                fitq2_matmul_range(&exp_view, &a8, &mut y_cpu_exp, n, 0, n / 16);
                assert_eq!(
                    y_cpu_orig, y_cpu_exp,
                    "{}: expanded plain8 dispatch mismatch m={m}",
                    meta.name
                );
            }
        }
    }
    #[test]
    fn expand_to_plain6_all_12_codes_bit_exact() {
        let (n, k) = (128usize, 256usize);
        for (ci, meta) in CODE_TABLE.iter().enumerate() {
            if !supports_plain6(ci) {
                continue;
            }
            let slab = build_test_slab(meta.code_id, n, k, 128, 128, 0x9191 + ci as u64 * 53, true);
            let view = Fitq2View::parse(&slab).expect("valid slab");
            let p6 = expand_slab_to_plain6_tiles(&view);
            // Roundtrip decode check
            let p8 = expand_slab_to_plain8_tiles(&view);
            let n_tiles = (n / 16) * (k / 16);
            for t in 0..n_tiles {
                let mut dec = [0u8; 256];
                decode_plain6_tile_u8(&p6[t * 192..(t + 1) * 192], &mut dec);
                assert_eq!(&dec[..], &p8[t * 256..(t + 1) * 256], "{}: plain6 tile {t} roundtrip mismatch", meta.name);
            }
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                for m_cnt in [1usize, 2, 3, 4, 6] {
                    let x: Vec<f32> = (0..m_cnt * k)
                        .map(|i| (((i * 71 + ci * 29 + m_cnt * 13) % 1009) as f32 / 504.0) - 1.0)
                        .collect();
                    let mut a8 = Fitq2A8::default();
                    a8.prepare_from_f32(&x, k, m_cnt, k, view.rot_in, view.suh_bits, m_cnt >= 2);
                    let mut y_ref = vec![0.0f32; m_cnt * n];
                    let mut y_p6 = vec![0.0f32; m_cnt * n];
                    fitq2_matmul_range_scalar(&view, &a8, &mut y_ref, n, 0, n / 16);
                    unsafe {
                        if m_cnt == 1 {
                            crate::neon_fitq2::fitq2_i8mm_plain6_m1_range(&view, &p6, &a8, &mut y_p6, n, 0, n / 16);
                        } else {
                            crate::neon_fitq2::fitq2_i8mm_plain6_mm_range(&view, &p6, &a8, &mut y_p6, n, 0, n / 16);
                        }
                    }
                    assert_eq!(y_ref, y_p6, "{}: plain6 i8mm M={m_cnt} mismatch vs scalar", meta.name);
                }
            }
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
            {
                for m_cnt in [1usize, 2, 3, 4, 7] {
                    let x: Vec<f32> = (0..m_cnt * k)
                        .map(|i| (((i * 71 + ci * 29 + m_cnt * 13) % 1009) as f32 / 504.0) - 1.0)
                        .collect();
                    let mut a8 = Fitq2A8::default();
                    a8.prepare_from_f32(&x, k, m_cnt, k, view.rot_in, view.suh_bits, false);
                    let mut y_ref = vec![0.0f32; m_cnt * n];
                    let mut y_p6 = vec![0.0f32; m_cnt * n];
                    fitq2_matmul_range_scalar(&view, &a8, &mut y_ref, n, 0, n / 16);
                    unsafe {
                        crate::x86_fitq2::fitq2_avx512vnni_plain6_range(&view, &p6, &a8, &mut y_p6, n, 0, n / 16);
                    }
                    assert_eq!(y_ref, y_p6, "{}: plain6 avx512vnni M={m_cnt} mismatch vs scalar", meta.name);
                }
            }
        }
    }
}
