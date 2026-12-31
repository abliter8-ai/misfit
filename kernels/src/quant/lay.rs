//! lay.rs - the experts' K-quant rows rearranged 4 at a time for the ARM SMMLA / SDOT kernels (neon.rs gemm_q45k_lay,
//! q45k_lay_matmul, gemm_q6_lay, q6_lay_matmul, gemm_q3_lay, q3k_lay_matmul). This is plain Rust, so a converter on any
//! machine can write laid-out files. The integers and scales are the source's, only rearranged.

const Q4K: usize = 144;
const Q5K: usize = 176;
const Q6K: usize = 210;

/// The bytes of one block of 4 Q4_K (five = false) or Q5_K rows laid out by q45k_lay4.
pub const fn q45k_lay_bytes(five: bool) -> usize {
    if five { 16 + 64 + 512 + 128 } else { 16 + 64 + 512 }
}

/// Weight n (0..32) of sub-block k of a Q4_K (FIVE = false) or Q5_K block: 0..15 or 0..31.
fn q45k_weight<const FIVE: bool>(blk: &[u8], k: usize, n: usize) -> u8 {
    let qs = if FIVE { 48 } else { 16 };
    let byte = blk[qs + 32 * (k / 2) + n];
    let nib = if k.is_multiple_of(2) { byte & 15 } else { byte >> 4 };
    if FIVE { nib | (((blk[16 + n] >> k) & 1) << 4) } else { nib }
}

/// Lays out 4 Q4_K (five = false) or Q5_K rows (nb blocks each, row_bytes apart) for gemm_q45k_lay, block after block
/// (q45k_lay_bytes each, about 3% more than the source). Each block holds the 4 fp16 d values and the 4 fp16 dmin
/// values; then, for each sub-block k, the 4 rows' 6-bit scales as bytes [s0 s1 s2 s3], and the mins the same way;
/// then, for each sub-block k and tile t (rows 2t and 2t + 1), two registers whose low and high nibbles are SMMLA's A
/// operands as they stand: register 1's low nibbles are [row i w0-7, row j w0-7] and its high ones [w8-15, w8-15], and
/// register 2 is the same for w16-23 and w24-31 (w being the sub-block's 32 weights). For Q5_K there is then one
/// register of fifth bits per k: bit n of byte m is that of tile 0's operand n, byte m, and bit 4 + n is tile 1's. The
/// integers and scales are the source's, only rearranged, so products over it have the source's bits. out holds nb *
/// q45k_lay_bytes(five).
pub fn q45k_lay4(five: bool, src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    if five { q45k_lay4_t::<true>(src, row_bytes, nb, out) } else { q45k_lay4_t::<false>(src, row_bytes, nb, out) }
}

fn q45k_lay4_t<const FIVE: bool>(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    let (bs, lb) = (if FIVE { Q5K } else { Q4K }, q45k_lay_bytes(FIVE));
    assert!(src.len() >= 3 * row_bytes + nb * bs && out.len() >= nb * lb);
    for b in 0..nb {
        let blk = |i: usize| &src[i * row_bytes + b * bs..i * row_bytes + (b + 1) * bs];
        let o = &mut out[b * lb..(b + 1) * lb];
        let scales: [([u8; 8], [u8; 8]); 4] =
            core::array::from_fn(|i| crate::q45k_scales(blk(i)[4..16].try_into().expect("12 scale bytes")));
        for i in 0..4 {
            o[2 * i..2 * i + 2].copy_from_slice(&blk(i)[..2]);
            o[8 + 2 * i..8 + 2 * i + 2].copy_from_slice(&blk(i)[2..4]);
        }
        if FIVE {
            // the fifth bits are ORed in, two tiles per byte
            o[592..720].fill(0);
        }
        for k in 0..8 {
            for i in 0..4 {
                o[16 + 4 * k + i] = scales[i].0[k];
                o[48 + 4 * k + i] = scales[i].1[k];
            }
            for t in 0..2 {
                let (ri, rj) = (blk(2 * t), blk(2 * t + 1));
                let w = |r: &[u8], n: usize| q45k_weight::<FIVE>(r, k, n);
                let base = 80 + (2 * k + t) * 32;
                for m in 0..8 {
                    o[base + m] = (w(ri, m) & 15) | ((w(ri, m + 8) & 15) << 4);
                    o[base + 8 + m] = (w(rj, m) & 15) | ((w(rj, m + 8) & 15) << 4);
                    o[base + 16 + m] = (w(ri, 16 + m) & 15) | ((w(ri, 24 + m) & 15) << 4);
                    o[base + 24 + m] = (w(rj, 16 + m) & 15) | ((w(rj, 24 + m) & 15) << 4);
                }
                if FIVE {
                    let hb = 592 + 16 * k;
                    for m in 0..16 {
                        let r = if m < 8 { ri } else { rj };
                        for n in 0..4 {
                            o[hb + m] |= (w(r, 8 * n + m % 8) >> 4) << (n + 4 * t);
                        }
                    }
                }
            }
        }
    }
}

/// The bytes of one block of 4 Q6_K rows laid out by q6_lay4: the source's 4 x 210, with nothing added.
pub const Q6_LAY_BYTES: usize = 8 + 64 + 512 + 256;

/// Weight n (0..256) of a Q6_K block as stored, 0..63 (q + 32), in q6k_unpack's order.
fn q6_weight(blk: &[u8], n: usize) -> u8 {
    let (c, l2) = (n / 128, n % 128);
    let (qd, l) = (l2 / 32, l2 % 32);
    let b = blk[64 * c + l + 32 * (qd & 1)];
    let lo = if qd < 2 { b & 15 } else { b >> 4 };
    lo | (((blk[128 + 32 * c + l] >> (2 * qd)) & 3) << 4)
}

/// Lays out 4 Q6_K rows (nb blocks each, row_bytes apart) for gemm_q6_lay / q6_lay_matmul, block after block
/// (Q6_LAY_BYTES each, the source's size). Each block holds the 4 fp16 d values; for each group g of 16 weights, the 4
/// rows' int8 scales [s0 s1 s2 s3]; for each group g and tile t (rows 2t and 2t + 1), one register whose low and high
/// nibbles are the low 4 bits of SMMLA's two A operands ([row i w0-7, row j w0-7] and [w8-15, w8-15] of the group); and
/// for each group one register of the high 2 bits, where byte m holds tile 0's operand 0 in bits 0-1, its operand 1 in
/// bits 2-3, and tile 1's in bits 4-5 and 6-7. The integers and scales are the source's, only rearranged, so products
/// over it have the source's bits. out holds nb * Q6_LAY_BYTES.
pub fn q6_lay4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    assert!(src.len() >= 3 * row_bytes + nb * Q6K && out.len() >= nb * Q6_LAY_BYTES);
    for b in 0..nb {
        let blk = |i: usize| &src[i * row_bytes + b * Q6K..i * row_bytes + (b + 1) * Q6K];
        let o = &mut out[b * Q6_LAY_BYTES..(b + 1) * Q6_LAY_BYTES];
        o[584..].fill(0);
        for i in 0..4 {
            o[2 * i..2 * i + 2].copy_from_slice(&blk(i)[208..210]);
        }
        for g in 0..16 {
            for i in 0..4 {
                o[8 + 4 * g + i] = blk(i)[192 + g];
            }
            for t in 0..2 {
                let (ri, rj) = (blk(2 * t), blk(2 * t + 1));
                for m in 0..16 {
                    let r = if m < 8 { ri } else { rj };
                    let (w0, w1) = (q6_weight(r, 16 * g + m % 8), q6_weight(r, 16 * g + 8 + m % 8));
                    o[72 + (2 * g + t) * 16 + m] = (w0 & 15) | ((w1 & 15) << 4);
                    o[584 + 16 * g + m] |= ((w0 >> 4) << (4 * t)) | ((w1 >> 4) << (4 * t + 2));
                }
            }
        }
    }
}

/// The bytes of one block of 4 Q3_K rows laid out by q3k_lay4: the source's 4 x 110, and 16 more.
pub const Q3_LAY_BYTES: usize = 8 + 64 + 256 + 128;

/// Weight n (0..256) of a Q3_K block as u = value + 4 (0..7), in q3k_dotv's order: group g = n / 16 = 8c + 2j + hh
/// takes bits 2j of qs[32c + 16hh ..] and bit j + 4c of hmask[16hh ..].
fn q3_weight(blk: &[u8], n: usize) -> u8 {
    let (g, l) = (n / 16, n % 16);
    let (c, j, hh) = (g / 8, g % 8 / 2, g % 2);
    let lo = (blk[32 + 32 * c + 16 * hh + l] >> (2 * j)) & 3;
    lo | (((blk[16 * hh + l] >> (j + 4 * c)) & 1) << 2)
}

/// Lays out 4 Q3_K rows (nb blocks each, row_bytes apart) for gemm_q3_lay / q3k_lay_matmul, block after block
/// (Q3_LAY_BYTES each, 1.036x the source). Each block holds the 4 fp16 d values and, for each group g of 16 weights,
/// the 4 rows' int8 scales [s0 s1 s2 s3] (unpacked, less 32), where q6_lay4 puts them, so the Q6_K kernels' bodies
/// read them. Then for each group one register of the low 2 bits of SMMLA's A operands ([row i w0-7, row j w0-7] and
/// [w8-15, w8-15] of tile t, rows 2t and 2t + 1): byte m holds tile 0's operand 0 in bits 0-1, its operand 1 in bits
/// 2-3, and tile 1's in bits 4-5 and 6-7. Then for each pair of groups one register of the bits that take 4 off:
/// byte m's bit 2t + o is that of tile t's operand o in the even group, and bit 4 + 2t + o in the odd one. A weight is
/// its low bits less 4 where that bit is set (where the source's high bit is clear). The integers and scales are the
/// source's, only rearranged, so products over it have the source's bits. out holds nb * Q3_LAY_BYTES.
pub fn q3k_lay4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    const Q3K: usize = 110;
    assert!(src.len() >= 3 * row_bytes + nb * Q3K && out.len() >= nb * Q3_LAY_BYTES);
    for b in 0..nb {
        let blk = |i: usize| &src[i * row_bytes + b * Q3K..i * row_bytes + (b + 1) * Q3K];
        let o = &mut out[b * Q3_LAY_BYTES..(b + 1) * Q3_LAY_BYTES];
        o[72..].fill(0);
        let sc: [[i8; 16]; 4] =
            core::array::from_fn(|i| crate::q3k_unpack_scales(blk(i)[96..108].try_into().expect("12 scale bytes")));
        for i in 0..4 {
            o[2 * i..2 * i + 2].copy_from_slice(&blk(i)[108..110]);
        }
        for g in 0..16 {
            for i in 0..4 {
                o[8 + 4 * g + i] = sc[i][g] as u8;
            }
            for t in 0..2 {
                let (ri, rj) = (blk(2 * t), blk(2 * t + 1));
                for m in 0..16 {
                    let r = if m < 8 { ri } else { rj };
                    let (w0, w1) = (q3_weight(r, 16 * g + m % 8), q3_weight(r, 16 * g + 8 + m % 8));
                    o[72 + 16 * g + m] |= ((w0 & 3) << (4 * t)) | ((w1 & 3) << (4 * t + 2));
                    let k = 4 * (g % 2) + 2 * t;
                    o[328 + 16 * (g / 2) + m] |= ((!w0 >> 2) & 1) << k | ((!w1 >> 2) & 1) << (k + 1);
                }
            }
        }
    }
}

/// The bytes of one block of 4 Q2_K rows laid out by q2k_lay4: exact 4 x 84 = 336 B (zero overhead).
pub const Q2_LAY_BYTES: usize = 8 + 8 + 64 + 256;

/// Lays out 4 Q2_K rows (nb blocks each, row_bytes apart) for q2k_lay_matmul, block after block (Q2_LAY_BYTES each).
/// Layout per block of 4 rows x 256 weights:
///   [0..8]:    4 fp16 d values (rows 0..3)
///   [8..16]:   4 fp16 dmin values (rows 0..3)
///   [16..80]:  16 groups x 4 bytes of packed (mn << 4) | sc (exact source scale byte per group/row)
///   [80..336]: 16 groups x 16 bytes of 2-bit codes in q3k_lay4's exact operand order (no hmask plane).
pub fn q2k_lay4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    const Q2K: usize = 84;
    assert!(src.len() >= 3 * row_bytes + nb * Q2K && out.len() >= nb * Q2_LAY_BYTES);
    for b in 0..nb {
        let blk = |i: usize| &src[i * row_bytes + b * Q2K..i * row_bytes + (b + 1) * Q2K];
        let o = &mut out[b * Q2_LAY_BYTES..(b + 1) * Q2_LAY_BYTES];
        o[80..].fill(0);
        for i in 0..4 {
            o[2 * i..2 * i + 2].copy_from_slice(&blk(i)[80..82]);
            o[8 + 2 * i..8 + 2 * i + 2].copy_from_slice(&blk(i)[82..84]);
        }
        for g in 0..16 {
            let (chunk, half, shift) = (32 * (g / 8), 16 * (g % 2), 2 * ((g % 8) / 2));
            for i in 0..4 {
                o[16 + 4 * g + i] = blk(i)[g];
            }
            for t in 0..2 {
                let (ri, rj) = (blk(2 * t), blk(2 * t + 1));
                for m in 0..16 {
                    let r = if m < 8 { ri } else { rj };
                    let l0 = m % 8;
                    let w0 = (r[16 + chunk + half + l0] >> shift) & 3;
                    let w1 = (r[16 + chunk + half + 8 + l0] >> shift) & 3;
                    o[80 + 16 * g + m] |= (w0 << (4 * t)) | (w1 << (4 * t + 2));
                }
            }
        }
    }
}

const Q80: usize = 34;

/// The bytes of one block position (32 weights) of 4 Q8_0 rows laid out by q8_0_lay4: the source's 4 x 34.
pub const Q8_LAY_GROUP: usize = 8 + 128;

/// Lays out 4 Q8_0 rows (nb * 8 blocks each, row_bytes apart) for neon::gemm_x4 / x4_matmul (Q8x4), block position
/// after block position (Q8_LAY_GROUP each, the source's size). Each holds the 4 fp16 scales, then, for each tile t
/// (rows 2t and 2t + 1), four registers that are SMMLA's A operands as they stand: [row i w0-7, row j w0-7], [w8-15,
/// w8-15], [w16-23, w16-23] and [w24-31, w24-31]. The integers and scales are the source's, only rearranged, so
/// products over it have the source's bits. out holds nb * 8 * Q8_LAY_GROUP.
pub fn q8_0_lay4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    assert!(src.len() >= 3 * row_bytes + nb * 8 * Q80 && out.len() >= nb * 8 * Q8_LAY_GROUP);
    for bk in 0..nb * 8 {
        let blk = |i: usize| &src[i * row_bytes + bk * Q80..i * row_bytes + (bk + 1) * Q80];
        let o = &mut out[bk * Q8_LAY_GROUP..(bk + 1) * Q8_LAY_GROUP];
        for i in 0..4 {
            o[2 * i..2 * i + 2].copy_from_slice(&blk(i)[..2]);
        }
        for t in 0..2 {
            for m in 0..4 {
                let base = 8 + 64 * t + 16 * m;
                o[base..base + 8].copy_from_slice(&blk(2 * t)[2 + 8 * m..10 + 8 * m]);
                o[base + 8..base + 16].copy_from_slice(&blk(2 * t + 1)[2 + 8 * m..10 + 8 * m]);
            }
        }
    }
}

/// The bytes of one laid-out IQ3_S block (256 weights): the source's fp16 d, its four scale bytes, then 128 bytes of
/// nibbles as IQ4_XS keeps them.
pub const IQ3S_LAY_BLOCK: usize = 2 + 4 + 128;

/// The 16 values a laid-out IQ3_S nibble n stands for: the level 2(n & 7) + 1, negative when bit 3 is set. IQ3_S's
/// grid holds only the odd levels 1 to 15, so with its sign every weight is one of these 16, and the nibble loses
/// nothing.
pub const IQ3S_LAY_LEVELS: [i8; 16] = [1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15];

/// Lays out 4 IQ3_S rows (nb blocks each, row_bytes apart) for neon::iq3s_lay_matmul: the rows one after another, each
/// as nb blocks of IQ3S_LAY_BLOCK bytes. Group g's 32 weights are bytes 6 + 16g .. 6 + 16g + 16, weights 32g..32g+15
/// in the low nibbles and 32g+16..32g+31 in the high ones (IQ4_XS's order), each the nibble of its signed level. The
/// integers, scales and d are the source's, so products over it have the source's bits. out holds 4 * nb *
/// IQ3S_LAY_BLOCK.
pub fn iq3s_lay4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    let bb = crate::IQ3_S_BLOCK;
    assert!(src.len() >= 3 * row_bytes + nb * bb && out.len() >= 4 * nb * IQ3S_LAY_BLOCK);
    for r in 0..4 {
        for b in 0..nb {
            let bs = &src[r * row_bytes + b * bb..r * row_bytes + (b + 1) * bb];
            let o = &mut out[(r * nb + b) * IQ3S_LAY_BLOCK..(r * nb + b + 1) * IQ3S_LAY_BLOCK];
            o[..2].copy_from_slice(&bs[..2]);
            o[2..6].copy_from_slice(&bs[106..110]);
            for g in 0..8 {
                let (l, s) = crate::iq3s_group(bs, g);
                let code = |e: usize| {
                    assert!(l[e] % 2 == 1 && l[e] <= 15, "IQ3_S level {} is not odd 1..15", l[e]);
                    ((l[e] - 1) / 2) | ((((s >> e) & 1) as u8) << 3)
                };
                for j in 0..16 {
                    o[6 + 16 * g + j] = code(j) | code(16 + j) << 4;
                }
            }
        }
    }
}

/// The 16 values a laid-out IQ3_XXS nibble n stands for: the grid's eight levels (4, 12, .. 52 and 62) by n & 7,
/// negative when bit 3 is set. IQ3_XXS's grid holds only these eight, so with its sign every weight is one of the 16,
/// and the nibble loses nothing.
pub const IQ3XXS_LAY_LEVELS: [i8; 16] = [4, 12, 20, 28, 36, 44, 52, 62, -4, -12, -20, -28, -36, -44, -52, -62];

/// Lays out 4 IQ3_XXS rows the way iq3s_lay4 lays out IQ3_S (the same block of IQ3S_LAY_BLOCK bytes: fp16 d, the
/// eight 4-bit scale exponents two to a byte, group g's in bits 4(g % 2) of byte 2 + g / 2, then the nibbles), for
/// neon::iq3xxs_lay_matmul. The integers, scales and d are the source's, so products over it have its bits.
pub fn iq3xxs_lay4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    let bb = crate::IQ3_XXS_BLOCK;
    assert!(src.len() >= 3 * row_bytes + nb * bb && out.len() >= 4 * nb * IQ3S_LAY_BLOCK);
    for r in 0..4 {
        for b in 0..nb {
            let bs = &src[r * row_bytes + b * bb..r * row_bytes + (b + 1) * bb];
            let o = &mut out[(r * nb + b) * IQ3S_LAY_BLOCK..(r * nb + b + 1) * IQ3S_LAY_BLOCK];
            o[..2].copy_from_slice(&bs[..2]);
            o[2..6].fill(0);
            for g in 0..8 {
                let aux = u32::from_le_bytes([bs[66 + 4 * g], bs[67 + 4 * g], bs[68 + 4 * g], bs[69 + 4 * g]]);
                o[2 + g / 2] |= ((aux >> 28) as u8) << (4 * (g % 2));
                let (l, s, _) = crate::iqg_group::<18>(bs, g);
                let code = |e: usize| {
                    let n = IQ3XXS_LAY_LEVELS[..8].iter().position(|&v| v as u8 == l[e]);
                    let n = n.unwrap_or_else(|| panic!("IQ3_XXS level {} is not one of the grid's eight", l[e]));
                    n as u8 | ((((s >> e) & 1) as u8) << 3)
                };
                for j in 0..16 {
                    o[6 + 16 * g + j] = code(j) | code(16 + j) << 4;
                }
            }
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod q2k_lay_tests {
    use super::*;

    #[test]
    fn q2k_lay_matches_dequant_nv1_to_5() {
        let rows = 8usize;
        let nb = 3usize;
        let row_bytes = nb * 84;
        let mut src = vec![0u8; rows * row_bytes];
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for r in 0..rows {
            for b in 0..nb {
                let blk = &mut src[r * row_bytes + b * 84..r * row_bytes + (b + 1) * 84];
                for x in &mut blk[..80] {
                    *x = (next() & 0xFF) as u8;
                }
                // small valid fp16 scales d, dmin
                blk[80..82].copy_from_slice(&0x2400u16.to_le_bytes()); // 0.015625
                blk[82..84].copy_from_slice(&0x2000u16.to_le_bytes()); // 0.0078125
            }
        }
        let mut lay = vec![0u8; (rows / 4) * nb * Q2_LAY_BYTES];
        for r0 in (0..rows).step_by(4) {
            q2k_lay4(
                &src[r0 * row_bytes..(r0 + 4) * row_bytes],
                row_bytes,
                nb,
                &mut lay[(r0 / 4) * nb * Q2_LAY_BYTES..(r0 / 4 + 1) * nb * Q2_LAY_BYTES],
            );
        }
        let cols = nb * 256;
        let mut w_f32 = vec![0.0f32; rows * cols];
        for r in 0..rows {
            assert!(crate::dequant::dequantize(10, &src[r * row_bytes..(r + 1) * row_bytes], &mut w_f32[r * cols..(r + 1) * cols]));
        }
        for nv in 1..=5 {
            let mut xk = Vec::with_capacity(nv * nb);
            let mut x_f32 = vec![0.0f32; nv * cols];
            for v in 0..nv {
                for b in 0..nb {
                    let mut qs = [0i8; 256];
                    let mut bsums = [0i16; 16];
                    let d = 0.01 * (v + 1) as f32;
                    for g in 0..16 {
                        let mut s = 0i16;
                        for l in 0..16 {
                            let q = ((next() % 127) as i8) - 63;
                            qs[16 * g + l] = q;
                            s += q as i16;
                            x_f32[v * cols + b * 256 + 16 * g + l] = d * q as f32;
                        }
                        bsums[g] = s;
                    }
                    xk.push(crate::BlockQ8K { d, qs, bsums });
                }
            }
            let mut y = vec![0.0f32; nv * rows];
            unsafe {
                crate::neon::q2k_lay_matmul(&lay, rows, &xk, nv, y.as_mut_ptr(), rows);
            }
            for v in 0..nv {
                for r in 0..rows {
                    let mut ref_s = 0.0f64;
                    for c in 0..cols {
                        ref_s += w_f32[r * cols + c] as f64 * x_f32[v * cols + c] as f64;
                    }
                    let got = y[v * rows + r] as f64;
                    let diff = (got - ref_s).abs();
                    assert!(diff < 1e-4, "nv={nv} v={v} r={r}: got={got} ref={ref_s} diff={diff}");
                }
            }
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                let mut pk = vec![crate::neon::PackedQ6::default(); crate::neon::pack_q6_len(nv, nb)];
                let mut yg = vec![0.0f32; nv * rows];
                unsafe {
                    crate::neon::pack_q6(&xk, nv, &mut pk);
                    crate::neon::gemm_q2k_lay(&lay, rows, &pk, &xk, nv, nb, yg.as_mut_ptr(), rows);
                }
                for i in 0..nv * rows {
                    let diff = (yg[i] - y[i]).abs();
                    assert!(diff < 1e-4, "gemm nv={nv} i={i}: yg={} y={} diff={diff}", yg[i], y[i]);
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q232_lay_matches_ref_and_gemm_nv1_to_16() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let rows = 8usize;
        let nb = 3usize;
        let cols = nb * 256;
        let lb = crate::neon::Q232_LAY_BYTES;
        let mut lay = vec![0u8; (rows / 4) * nb * lb];
        let mut w_f32 = vec![0.0f32; rows * cols];
        for r0 in (0..rows).step_by(4) {
            for b in 0..nb {
                let o = &mut lay[(r0 / 4) * nb * lb + b * lb..(r0 / 4) * nb * lb + (b + 1) * lb];
                let mut wq = [[0u8; 256]; 4];
                for r in 0..4 {
                    let dh = crate::q8k::f32_to_f16(0.005 * ((next() % 10) + 1) as f32);
                    let mh = crate::q8k::f32_to_f16(0.004 * ((next() % 10) + 1) as f32);
                    o[2 * r..2 * r + 2].copy_from_slice(&dh.to_le_bytes());
                    o[8 + 2 * r..8 + 2 * r + 2].copy_from_slice(&mh.to_le_bytes());
                    let d = crate::f16_to_f32(dh);
                    let dm = crate::f16_to_f32(mh);
                    for g in 0..8 {
                        let sc = (next() % 64) as u8;
                        let mn = (next() % 64) as u8;
                        o[16 + 4 * g + r] = sc;
                        o[48 + 4 * g + r] = mn;
                        for l in 0..32 {
                            let q = (next() % 4) as u8;
                            wq[r][32 * g + l] = q;
                            w_f32[(r0 + r) * cols + b * 256 + 32 * g + l] = d * sc as f32 * q as f32 - dm * mn as f32;
                        }
                    }
                }
                for g in 0..8 {
                    for t in 0..2 {
                        for j in 0..16 {
                            let r = 2 * t + (j / 8);
                            let w = 32 * g + (j % 8);
                            o[80 + (2 * g + t) * 16 + j] =
                                wq[r][w] | (wq[r][w + 8] << 2) | (wq[r][w + 16] << 4) | (wq[r][w + 24] << 6);
                        }
                    }
                }
            }
        }
        for &nv in &[1usize, 2, 3, 4, 5, 16] {
            let mut xk = Vec::with_capacity(nv * nb);
            let mut x_f32 = vec![0.0f32; nv * cols];
            for v in 0..nv {
                for b in 0..nb {
                    let mut qs = [0i8; 256];
                    let mut bsums = [0i16; 16];
                    let d = 0.01 * ((v % 5) + 1) as f32;
                    for g in 0..16 {
                        let mut sum = 0i16;
                        for l in 0..16 {
                            let q = ((next() % 127) as i8) - 63;
                            qs[16 * g + l] = q;
                            sum += q as i16;
                            x_f32[v * cols + b * 256 + 16 * g + l] = d * q as f32;
                        }
                        bsums[g] = sum;
                    }
                    xk.push(crate::BlockQ8K { d, qs, bsums });
                }
            }
            let mut y = vec![0.0f32; nv * rows];
            unsafe {
                crate::neon::q232_lay_matmul(&lay, rows, &xk, nv, y.as_mut_ptr(), rows);
            }
            for v in 0..nv {
                for r in 0..rows {
                    let mut ref_s = 0.0f64;
                    for c in 0..cols {
                        ref_s += w_f32[r * cols + c] as f64 * x_f32[v * cols + c] as f64;
                    }
                    let got = y[v * rows + r] as f64;
                    assert!((got - ref_s).abs() < 1e-3, "q232 nv={nv} v={v} r={r}: got={got} ref={ref_s}");
                }
            }
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                let mut pk = vec![crate::neon::PackedK::default(); crate::neon::pack_k_len(nv, nb)];
                let mut yg = vec![0.0f32; nv * rows];
                unsafe {
                    crate::neon::pack_k(&xk, nv, &mut pk);
                    crate::neon::gemm_q232_lay(&lay, rows, &pk, nv, nb, yg.as_mut_ptr(), rows);
                }
                for i in 0..nv * rows {
                    assert_eq!(yg[i].to_bits(), y[i].to_bits(), "q232 0-ULP mismatch nv={nv} i={i}: {} vs {}", yg[i], y[i]);
                }
            }
        }
    }
}

/// The 16 values a laid-out IQ2_XXS nibble n stands for: the grid's three magnitudes (8, 25, 43) by n & 7,
/// negative when bit 3 is set. Every entry of IQ2XXS_GRID holds only these three magnitudes, so the nibble loses
/// nothing and eliminates all scalar grid/sign table lookups in inner loops.
pub const IQ2XXS_LAY_LEVELS: [i8; 16] = [8, 25, 43, 0, 0, 0, 0, 0, -8, -25, -43, 0, 0, 0, 0, 0];

/// The bytes of one laid-out IQ2_XS or IQ2_S block (256 weights): fp16 d, 8 bytes of two 4-bit scale exponents per
/// 32-weight group (low nibble = first 16 weights, high nibble = second 16 weights), then 128 bytes of nibbles
/// indexing `IQ2XXS_LAY_LEVELS` (`{0, ±8, ±25, ±43}`).
pub const IQ2H_LAY_BLOCK: usize = 2 + 8 + 128;

/// Lays out 4 IQ2_XS (`T = 17`) or IQ2_S (`T = 22`) rows as `IQ2H_LAY_BLOCK`-byte nibble blocks reusing
/// `IQ2XXS_LAY_LEVELS`, preserving exact integer levels, half-group scales, and `d` so products match
/// `iqg_matmul` / `gemm_iqg` bit-for-bit.
fn iq2h_lay4<const T: u32>(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    let bb = crate::iqg_block_bytes(T);
    let sc_off = if T == 17 { 66 } else { 74 };
    assert!(src.len() >= 3 * row_bytes + nb * bb && out.len() >= 4 * nb * IQ2H_LAY_BLOCK);
    for r in 0..4 {
        for b in 0..nb {
            let bs = &src[r * row_bytes + b * bb..r * row_bytes + (b + 1) * bb];
            let o = &mut out[(r * nb + b) * IQ2H_LAY_BLOCK..(r * nb + b + 1) * IQ2H_LAY_BLOCK];
            o[..2].copy_from_slice(&bs[..2]);
            o[2..10].copy_from_slice(&bs[sc_off..sc_off + 8]);
            for g in 0..8 {
                let (l, s, _) = crate::iqg_group::<T>(bs, g);
                let code = |e: usize| {
                    let n = match l[e] {
                        8 => 0u8,
                        25 => 1u8,
                        43 => 2u8,
                        v => panic!("IQ2_{T} level {v} is not one of {{8, 25, 43}}"),
                    };
                    n | ((((s >> e) & 1) as u8) << 3)
                };
                for j in 0..16 {
                    o[10 + 16 * g + j] = code(j) | code(16 + j) << 4;
                }
            }
        }
    }
}

/// Lays out 4 IQ2_XS rows for `neon::iq2xs_lay_matmul` and `neon::gemm_iq2xs_lay`.
pub fn iq2xs_lay4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    iq2h_lay4::<17>(src, row_bytes, nb, out);
}

/// Lays out 4 IQ2_S rows for `neon::iq2s_lay_matmul` and `neon::gemm_iq2s_lay`.
pub fn iq2s_lay4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    iq2h_lay4::<22>(src, row_bytes, nb, out);
}

/// Lays out 4 IQ2_XXS rows the way iq3s_lay4 lays out IQ3_S (the same block of IQ3S_LAY_BLOCK bytes: fp16 d, the
/// eight 4-bit scale exponents two to a byte, group g's in bits 4(g % 2) of byte 2 + g / 2, then the nibbles), for
/// neon::iq2xxs_lay_matmul and neon::gemm_iq2xxs_lay. The integers, scales and d are the source's, so products over
/// it match iq2xxs_matmul_scalar / gemm_iqg bit-for-bit.
pub fn iq2xxs_lay4(src: &[u8], row_bytes: usize, nb: usize, out: &mut [u8]) {
    let bb = crate::IQ2_XXS_BLOCK;
    assert!(src.len() >= 3 * row_bytes + nb * bb && out.len() >= 4 * nb * IQ3S_LAY_BLOCK);
    for r in 0..4 {
        for b in 0..nb {
            let bs = &src[r * row_bytes + b * bb..r * row_bytes + (b + 1) * bb];
            let o = &mut out[(r * nb + b) * IQ3S_LAY_BLOCK..(r * nb + b + 1) * IQ3S_LAY_BLOCK];
            o[..2].copy_from_slice(&bs[..2]);
            o[2..6].fill(0);
            for g in 0..8 {
                let a1 = u32::from_le_bytes([bs[6 + 8 * g], bs[7 + 8 * g], bs[8 + 8 * g], bs[9 + 8 * g]]);
                o[2 + g / 2] |= ((a1 >> 28) as u8) << (4 * (g % 2));
                let (l, s, _) = crate::iqg_group::<16>(bs, g);
                let code = |e: usize| {
                    let n = match l[e] {
                        8 => 0u8,
                        25 => 1u8,
                        43 => 2u8,
                        v => panic!("IQ2_XXS level {v} is not one of {{8, 25, 43}}"),
                    };
                    n | ((((s >> e) & 1) as u8) << 3)
                };
                for j in 0..16 {
                    o[6 + 16 * g + j] = code(j) | code(16 + j) << 4;
                }
            }
        }
    }
}
