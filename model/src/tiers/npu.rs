//! npu.rs - the NPU tier: the dense products of big prompt blocks on the Hexagon NPU.
//!
//! A DeltaNet layer's attn_qkv, attn_gate and ssm_out, and an attention layer's attn_q/k/v/output, are uploaded once at
//! load (TORC_NPU=1, ARM64 Windows). [`apply`] then runs a set of products over the same f32 rows there, for blocks of
//! at least TORC_NPU_MIN_N tokens (default 32). The shared expert is started there by moe_tokens ([`begin_ffns`]) and
//! runs while the CPU computes the routed experts. With TORC_NPU_PROFILE (an expert-use profile), the TORC_NPU_HOT most
//! used routed experts of each layer are uploaded too, and moe_tokens starts their tokens there in the same graph as
//! the shared expert. qwen4exp's routers go to the NPU too (TORC_NPU_ROUTER=0 keeps them on the CPU, with the CPU
//! path's routing; the other models' stay there unless TORC_NPU_ROUTER=1). Everything else, and every
//! block below the minimum (decode, MTP verification), stays on the CPU path, which is unchanged: with the tier off,
//! the output is byte-identical to the CPU engine. With it on, the prompt's products are the NPU's (on f32 activations,
//! which are closer to an f64 product than the CPU's Q8 ones: see npucheck), so the result is checked by tolerance
//! against the CPU path rather than by bytes.

use crate::moe::Mat;

/// One SwiGLU expert for [`begin_ffns`]: its NPU ids (gate, up, down), n f32 input rows of the expert's cols at x, and
/// the outputs [n][rows of down] at y.
#[derive(Clone, Copy)]
pub struct Ffn {
    pub ids: [i32; 3],
    pub x: *const f32,
    pub n: usize,
    pub y: *mut f32,
}

#[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux")))]
mod imp {
    use super::{Ffn, Mat};
    use crate::weights::Weights;
    use kernels::npu::{Npu, NpuGroup, NpuMm, configure};
    use std::collections::HashMap;
    use std::mem::ManuallyDrop;
    use std::sync::{Mutex, OnceLock};

    struct Tier {
        /// dropped by close alone: the tier lives in a static
        npu: ManuallyDrop<Npu>,
        /// a weight's data address -> its NPU id
        ids: HashMap<usize, i32>,
        min_tokens: usize,
        /// for each layer, its hot experts in increasing id, with their NPU ids (gate, up, down)
        hot: Vec<Vec<(usize, [i32; 3])>>,
    }

    static TIER: OnceLock<Mutex<Tier>> = OnceLock::new();

    /// The products put on the NPU, per layer: the dense set, without the router (it is added for qwen4exp, see
    /// moe::npu_router; elsewhere the routing stays exactly the CPU path's). (gemma4: its dense branch, ffn_gate /
    /// ffn_up / ffn_down, applied one product at a time, with GELU on the CPU). qwen4exp's hyper-connection mixers:
    /// each mixer's down, up and inject products (hc.rs hc_mix asks for them on a prompt block)
    const DENSE: [&str; 23] = [
        // qwen4exp's n-gram layer projections (hc.rs Ngram::apply; one layer has them)
        "ple_key.weight",
        "ple_value.weight",
        "hc_attn_down.weight",
        "hc_attn_up.weight",
        "hc_ffn_down.weight",
        "hc_ffn_up.weight",
        // their injects: 4 rows on the down product's input, in its graph (hc.rs hc_mix)
        "hc_attn_inject.weight",
        "hc_ffn_inject.weight",
        "attn_qkv.weight",
        "attn_gate.weight",
        "ssm_out.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "ffn_latent_down.weight",
        "ffn_latent_up.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
    ];

    /// The types of NATIVE_EXT this runtime takes, one bit a ggml type: asked once the NPU is open (build), since an
    /// older runtime (GenieX v0.8.0's) refuses them and a newer one (v0.13.0's) takes them.
    static NATIVE: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

    /// Whether a weight of this type goes to the NPU as it is instead of as a Q8_0 copy (exact, and smaller): when
    /// the runtime says it takes the type (NATIVE). TORC_NPU_NATIVE=0 keeps the copies; =1 sends every type of
    /// NATIVE_EXT whatever the runtime said (as before 0.1.16, when this was off unless asked for).
    fn native_ext(ty: u32) -> bool {
        if !kernels::npu::NATIVE_EXT.contains(&(ty as i32)) {
            return false;
        }
        match crate::switches::get("TORC_NPU_NATIVE").as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => NATIVE.get().is_some_and(|m| (m >> ty) & 1 == 1),
        }
    }

    /// TORC_NPU_EXACT (default on; 0 turns it off): IQ3_XXS and IQ3_S experts go to the NPU as exact Q6_K copies
    /// ([`iq3_to_q6k`]) instead of lossy Q8_0 ones.
    fn exact_on() -> bool {
        static ON: std::sync::LazyLock<bool> =
            std::sync::LazyLock::new(|| crate::switches::get("TORC_NPU_EXACT").is_none_or(|v| v != "0"));
        *ON
    }

    /// Target ggml type for `TY_FITQ2` dense projections uploaded to the NPU (default `Q8_0` = 8; `TORC_NPU_FITQ2_DENSE_TY=q4_0`).
    fn fitq2_dense_ty() -> u32 {
        match crate::switches::get("TORC_NPU_FITQ2_DENSE_TY").as_deref() {
            Some("q4_0") | Some("2") => 2,
            _ => 8,
        }
    }

    /// Target ggml type for `TY_FITQ2` hot experts / FFNs uploaded to the NPU (default `Q4_0` = 2; `TORC_NPU_FITQ2_HOT_TY=q8_0`).
    fn fitq2_hot_ty() -> u32 {
        match crate::switches::get("TORC_NPU_FITQ2_HOT_TY").as_deref() {
            Some("q8_0") | Some("8") => 8,
            _ => 2,
        }
    }

    /// The type a matrix goes to the NPU in: its own when the NPU takes it (Q4_0, Q8_0, Q6_K, or TORC_NPU_NATIVE's)
    /// and no copy is forced, Q6_K for an IQ3 matrix that converts exactly, else Q8_0 (or `fitq2_hot_ty()` for FITQ2).
    fn up_ty(m: &Mat, copy: bool) -> u32 {
        if m.ty == kernels::TY_FITQ2 {
            return fitq2_hot_ty();
        }
        if (matches!(m.ty, 2 | 8 | 14) || native_ext(m.ty)) && !copy {
            m.ty
        } else if exact_on() && !copy && matches!(m.ty, 18 | 21) && m.cols.is_multiple_of(256) {
            14
        } else {
            8
        }
    }

    /// The bytes a matrix takes on the NPU in type ty.
    fn up_bytes(m: &Mat, ty: u32) -> usize {
        kernels::dequant::block_geometry(ty).map_or(m.data.len(), |(bs, qk)| m.rows * m.cols / qk * bs)
    }

    /// IQ3_XXS (18) or IQ3_S (21) rows as Q6_K, exactly. An IQ3_S weight is d (1 + 2s) k, with k an odd level up to 15
    /// and s the 4-bit scale of its 32; an IQ3_XXS weight is d (0.5 + s) 0.5 g, with g one of 4, 12, .., 52, 62, so
    /// (d / 2) (1 + 2s) (g / 2) with g / 2 at most 31. Q6_K holds d' sc q with q in -32..31 and an int8 scale per 16:
    /// d' = d (IQ3_S) or d / 2 (IQ3_XXS), sc = 1 + 2s, q = k or g / 2. Every product is exact in f32 both ways, so each
    /// value is checked to be equal to the IQ3 dequantiser's; None (the caller then makes a Q8_0 copy) if one is not.
    /// 0.82 bytes a weight against Q8_0's 1.06, and no rounding. (The idea of a smaller exact copy of IQ3_S experts is
    /// abliter8's Qwen4Snap35B, IP-549, which sends them as Q4_K; MIT.)
    fn iq3_to_q6k(m: &Mat) -> Option<Vec<u8>> {
        let bs = match m.ty {
            18 => 98,
            21 => 110,
            _ => return None,
        };
        let nb = m.cols / 256;
        if !m.cols.is_multiple_of(256) || m.data.len() != m.rows * nb * bs {
            return None;
        }
        let mut out = vec![0u8; m.rows * nb * 210];
        let mut f = [0f32; 256];
        let mut q = [0u8; 256];
        for (b, o) in m.data.chunks_exact(bs).zip(out.chunks_exact_mut(210)) {
            kernels::ops::dequantize(m.ty, b, &mut f);
            let dh = u16::from_le_bytes([b[0], b[1]]);
            // d' as fp16: d itself, or d / 2 by one less in the exponent (a d too small for that has no exact half)
            let dh6 = if m.ty == 21 {
                dh
            } else if (dh >> 10) & 31 > 1 && (dh >> 10) & 31 < 31 {
                dh - (1 << 10)
            } else if dh & 0x7fff == 0 {
                dh
            } else {
                return None;
            };
            let d6 = kernels::f16_to_f32(dh6);
            let mut sc = [0i32; 8];
            for (g, s) in sc.iter_mut().enumerate() {
                let s4 = if m.ty == 18 {
                    u32::from_le_bytes(b[66 + 4 * g..70 + 4 * g].try_into().unwrap()) >> 28
                } else {
                    ((b[106 + g / 2] >> (4 * (g % 2))) & 15) as u32
                };
                *s = 1 + 2 * s4 as i32;
            }
            for i in 0..256 {
                let s = d6 * sc[i / 32] as f32;
                let v = if s == 0.0 { 0.0 } else { (f[i] / s).round() };
                if !(-32.0..=31.0).contains(&v) || s * v != f[i] {
                    return None;
                }
                q[i] = (v as i32 + 32) as u8;
            }
            // ggml's block_q6_K: ql[128], qh[64], scales[16] (one per 16 weights), d; per half of 128 weights,
            // weight l, l + 32, l + 64 and l + 96 share ql[l] / ql[l + 32] (low nibbles) and qh[l] (high bits)
            let (ql, rest) = o.split_at_mut(128);
            let (qh, rest) = rest.split_at_mut(64);
            let (scales, dd) = rest.split_at_mut(16);
            for h in 0..2 {
                let y = &q[128 * h..128 * h + 128];
                for l in 0..32 {
                    let (a, b2, c, e) = (y[l], y[l + 32], y[l + 64], y[l + 96]);
                    ql[64 * h + l] = (a & 15) | (c & 15) << 4;
                    ql[64 * h + l + 32] = (b2 & 15) | (e & 15) << 4;
                    qh[32 * h + l] = (a >> 4) | (b2 >> 4) << 2 | (c >> 4) << 4 | (e >> 4) << 6;
                }
            }
            for (j, s) in scales.iter_mut().enumerate() {
                *s = sc[j / 2] as i8 as u8;
            }
            dd.copy_from_slice(&dh6.to_le_bytes());
        }
        Some(out)
    }

    /// A matrix's rows as Q8_0: dequantised, then per 32 weights d = amax / 127 (as fp16) and q = round-to-even(v / d).
    /// This is lossy, so it is only for a type the NPU does not take (the 35B's Q4_1 downs); IQ4_NL (Flash Next's
    /// experts) converts exactly instead.
    fn to_q8_0(m: &Mat) -> Vec<u8> {
        let ob = m.cols / 32 * 34;
        let mut out = vec![0u8; m.rows * ob];
        if m.ty == kernels::TY_FITQ2 {
            let Some(view) = kernels::fitq2::Fitq2View::parse(m.data) else {
                return out;
            };
            let quant_row = |v_row: &[f32], o_row: &mut [u8]| {
                for (b, o) in o_row.chunks_exact_mut(34).enumerate() {
                    let v = &v_row[b * 32..b * 32 + 32];
                    let amax = v.iter().fold(0f32, |a, &x| a.max(x.abs()));
                    let d = amax / 127.0;
                    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                    o[..2].copy_from_slice(&kernels::ops::fp32_to_fp16(d).to_le_bytes());
                    for i in 0..32 {
                        o[2 + i] = (v[i] * id).round_ties_even() as i32 as i8 as u8;
                    }
                }
            };
            if view.rows_n.is_multiple_of(128) && view.rot_out <= 128 && 128usize.is_multiple_of(view.rot_out.max(1)) {
                use rayon::prelude::*;
                let k = view.cols_k;
                out.par_chunks_mut(128 * ob).enumerate().for_each(|(g, chunk)| {
                    let mut gbuf = vec![0f32; 128 * k];
                    if kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
                        for rl in 0..128 {
                            quant_row(&gbuf[rl * k..(rl + 1) * k], &mut chunk[rl * ob..(rl + 1) * ob]);
                        }
                    }
                });
            } else {
                let mut wf64 = vec![0f64; view.rows_n * view.cols_k];
                kernels::fitq2::fitq2_dequantize_f64(&view, &mut wf64);
                let mut row_f = vec![0f32; view.cols_k];
                for r in 0..view.rows_n {
                    for c in 0..view.cols_k {
                        row_f[c] = wf64[r * view.cols_k + c] as f32;
                    }
                    quant_row(&row_f, &mut out[r * ob..(r + 1) * ob]);
                }
            }
            if (view.flags & kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_24X3) != 0 && view.rows_n.is_multiple_of(72) {
                reorder_rows_24x3(&mut out, view.rows_n, ob);
            } else if (view.flags & kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_12X3) != 0 && view.rows_n.is_multiple_of(36) {
                reorder_rows_12x3(&mut out, view.rows_n, ob);
            }
            return out;
        }
        let rb = m.data.len() / m.rows;
        if m.ty == kernels::mix::IQ4_NL {
            // exact: the block's fp16 scale as it is, and each code as its int8 value (the low nibble of qs[j] is
            // weight j and its high nibble weight j + 16, as ggml dequantises IQ4_NL)
            let kv = kernels::mix::KVALUES_IQ4NL;
            for r in 0..m.rows {
                let src = &m.data[r * rb..(r + 1) * rb];
                for (b, o) in out[r * ob..(r + 1) * ob].chunks_exact_mut(34).enumerate() {
                    let s = &src[b * 18..b * 18 + 18];
                    o[..2].copy_from_slice(&s[..2]);
                    for j in 0..16 {
                        o[2 + j] = kv[(s[2 + j] & 15) as usize] as u8;
                        o[2 + 16 + j] = kv[(s[2 + j] >> 4) as usize] as u8;
                    }
                }
            }
            return out;
        }
        if m.ty == 6 {
            // Q5_0, exact: the block's fp16 scale as it is, and each weight q - 16 (its five bits less 16) as an int8
            for r in 0..m.rows {
                let src = &m.data[r * rb..(r + 1) * rb];
                for (b, o) in out[r * ob..(r + 1) * ob].chunks_exact_mut(34).enumerate() {
                    let s = &src[b * 22..b * 22 + 22];
                    o[..2].copy_from_slice(&s[..2]);
                    let qh = u32::from_le_bytes([s[2], s[3], s[4], s[5]]);
                    for j in 0..16 {
                        let lo = (s[6 + j] & 15) | ((qh >> j) as u8 & 1) << 4;
                        let hi = (s[6 + j] >> 4) | ((qh >> (j + 16)) as u8 & 1) << 4;
                        o[2 + j] = (lo as i8 - 16) as u8;
                        o[2 + 16 + j] = (hi as i8 - 16) as u8;
                    }
                }
            }
            return out;
        }
        let mut f = vec![0f32; m.cols];
        for r in 0..m.rows {
            kernels::ops::dequantize(m.ty, &m.data[r * rb..(r + 1) * rb], &mut f);
            for (b, o) in out[r * ob..(r + 1) * ob].chunks_exact_mut(34).enumerate() {
                let v = &f[b * 32..b * 32 + 32];
                let amax = v.iter().fold(0f32, |a, &x| a.max(x.abs()));
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                o[..2].copy_from_slice(&kernels::ops::fp32_to_fp16(d).to_le_bytes());
                for i in 0..32 {
                    o[2 + i] = (v[i] * id).round_ties_even() as i32 as i8 as u8;
                }
            }
        }
        out
    }

    /// Permutes quantized matrix rows `[24, 3, block]` -> `[3, 24, block]` to match `FITQ2_FLAG_REORDER_DELTANET_24X3`.
    fn reorder_rows_24x3(buf: &mut [u8], rows_n: usize, row_bytes: usize) {
        let block = rows_n / 72;
        let block_bytes = block * row_bytes;
        let src = buf.to_vec();
        for c_in in 0..72 {
            let c_out = (c_in % 3) * 24 + (c_in / 3);
            buf[c_out * block_bytes..(c_out + 1) * block_bytes]
                .copy_from_slice(&src[c_in * block_bytes..(c_in + 1) * block_bytes]);
        }
    }

    /// Permutes quantized matrix rows `[12, 3, block]` -> `[3, 12, block]` to match `FITQ2_FLAG_REORDER_DELTANET_12X3`.
    fn reorder_rows_12x3(buf: &mut [u8], rows_n: usize, row_bytes: usize) {
        let block = rows_n / 36;
        let block_bytes = block * row_bytes;
        let src = buf.to_vec();
        for c_in in 0..36 {
            let c_out = (c_in % 3) * 12 + (c_in / 3);
            buf[c_out * block_bytes..(c_out + 1) * block_bytes]
                .copy_from_slice(&src[c_in * block_bytes..(c_in + 1) * block_bytes]);
        }
    }

    /// Converts a matrix's rows to `Q4_0` (`block_q4_0`: 2-byte fp16 `d` + 16 packed nibble bytes per 32 weights,
    /// matching `dequant.rs` and `ggml_quantize_row_q4_0_ref`). Used for `TY_FITQ2` NPU upload to fit 1.89x more
    /// hot experts/layers inside `TORC_NPU_MAX_MB` and halve HTP DDR bandwidth.
    fn to_q4_0(m: &Mat) -> Vec<u8> {
        let ob = m.cols / 32 * 18;
        let mut out = vec![0u8; m.rows * ob];
        let quant_row = |v_row: &[f32], o_row: &mut [u8]| {
            for (b, o) in o_row.chunks_exact_mut(18).enumerate() {
                let v = &v_row[b * 32..b * 32 + 32];
                let mut amax = 0.0f32;
                let mut max_s = 0.0f32;
                for &x in v {
                    let ax = x.abs();
                    if ax > amax {
                        amax = ax;
                        max_s = x;
                    }
                }
                let d = max_s / -8.0;
                let dh = kernels::ops::fp32_to_fp16(d);
                let dq = kernels::f16_to_f32(dh);
                let id = if dq != 0.0 { 1.0 / dq } else { 0.0 };
                o[..2].copy_from_slice(&dh.to_le_bytes());
                for j in 0..16 {
                    let xi0 = (v[j] * id + 8.5).clamp(0.0, 15.0) as u8;
                    let xi1 = (v[j + 16] * id + 8.5).clamp(0.0, 15.0) as u8;
                    o[2 + j] = xi0 | (xi1 << 4);
                }
            }
        };
        if m.ty == kernels::TY_FITQ2 {
            let Some(view) = kernels::fitq2::Fitq2View::parse(m.data) else {
                return out;
            };
            if view.rows_n.is_multiple_of(128) && view.rot_out <= 128 && 128usize.is_multiple_of(view.rot_out.max(1)) {
                use rayon::prelude::*;
                let k = view.cols_k;
                out.par_chunks_mut(128 * ob).enumerate().for_each(|(g, chunk)| {
                    let mut gbuf = vec![0f32; 128 * k];
                    if kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
                        for rl in 0..128 {
                            quant_row(&gbuf[rl * k..(rl + 1) * k], &mut chunk[rl * ob..(rl + 1) * ob]);
                        }
                    }
                });
            } else {
                let mut wf64 = vec![0f64; view.rows_n * view.cols_k];
                kernels::fitq2::fitq2_dequantize_f64(&view, &mut wf64);
                let mut row_f = vec![0f32; view.cols_k];
                for r in 0..view.rows_n {
                    for c in 0..view.cols_k {
                        row_f[c] = wf64[r * view.cols_k + c] as f32;
                    }
                    quant_row(&row_f, &mut out[r * ob..(r + 1) * ob]);
                }
            }
            if (view.flags & kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_24X3) != 0 && view.rows_n.is_multiple_of(72) {
                reorder_rows_24x3(&mut out, view.rows_n, ob);
            } else if (view.flags & kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_12X3) != 0 && view.rows_n.is_multiple_of(36) {
                reorder_rows_12x3(&mut out, view.rows_n, ob);
            }
            return out;
        }
        let rb = m.data.len() / m.rows;
        let mut f = vec![0f32; m.cols];
        for r in 0..m.rows {
            kernels::ops::dequantize(m.ty, &m.data[r * rb..(r + 1) * rb], &mut f);
            quant_row(&f, &mut out[r * ob..(r + 1) * ob]);
        }
        out
    }

    /// Reads a usage file (the expert cache's, or one from TORC_NPU_PROFILE_OUT; EXPERT-CACHE.md) as counts
    /// [n_layer][n_expert], whichever model file wrote it.
    fn read_profile(path: &str, n_layer: usize, ne: usize) -> Result<Vec<u32>, String> {
        let c = crate::ecache::usage_read(std::path::Path::new(path), None, n_layer as u32, ne as u32)
            .map_err(|e| format!("{e}; hot experts OFF"))?;
        Ok(c.into_iter().map(|v| v.min(u32::MAX as u64) as u32).collect())
    }

    /// This machine's layers on a pipeline (pipe::own_layers), else all of them.
    fn own_layers(n_layer: u32) -> std::ops::Range<u32> {
        crate::pipe::own_layers(n_layer as usize).map_or(0..n_layer, |(a, b)| a as u32..b as u32)
    }

    /// The device layer's parallel for (Npu::set_par): the pool's, unless this thread is already inside a pool job.
    fn par_copy(n: usize, f: &(dyn Fn(usize) + Sync)) {
        if crate::pool::in_job() {
            (0..n).for_each(f);
        } else {
            crate::pool::par_for(n, f);
        }
    }

    /// The hot experts of each layer (pick[l]) from the profile: the k most used of each layer, or, with a budget in
    /// MiB (TORC_NPU_HOT_MB), the most used per MiB of NPU memory across all layers, at most 64 a layer (one graph's
    /// worth), until the budget is spent. The budget form is abliter8's Qwen4Snap35B (IP540_HOT_MB, MIT): a layer whose
    /// experts are used more gets more of them. Only this machine's layers on a pipeline.
    /// Like `choose`, returning `(pick, order)` where `order` is the global upload order `(layer, expert)` sorted
    /// descending by priority (hits per MiB when `mb > 0`, raw hits across all layers when `mb == 0`) so `build()`
    /// never starves hotter looped layers when `TORC_NPU_MAX_MB` clips the tail.
    fn choose_ordered(
        w: &Weights,
        n_layer: u32,
        groups: &[u32],
        k: usize,
        profile: &[u32],
        mb: usize,
        exp_filter: Option<(usize, usize)>,
    ) -> (Vec<Vec<usize>>, Vec<(usize, usize)>) {
        let own = own_layers(n_layer);
        let mut pick: Vec<Vec<usize>> = vec![Vec::new(); groups.len()];
        let mut order: Vec<(usize, usize)> = Vec::new();
        if profile.is_empty() || k == 0 && mb == 0 {
            return (pick, order);
        }
        // a profile row is as wide as the widest layer: a model whose first layers are dense (one expert) has the
        // same row width in those layers as in the rest
        let width = profile.len() / groups.len().max(1);
        let layers = || groups.iter().enumerate().filter(|&(l, _)| own.contains(&(l as u32)));
        let keep_exp = |e: usize| exp_filter.is_none_or(|(r, world)| e % world == r);
        if mb == 0 {
            let mut global: Vec<(u32, usize, usize)> = Vec::new();
            for (l, &g) in layers() {
                let ne = w.layer_experts(g).n_expert as usize;
                let c = &profile[l * width..l * width + ne];
                let mut ord: Vec<usize> = (0..ne).filter(|&e| keep_exp(e)).collect();
                ord.sort_by_key(|&e| std::cmp::Reverse(c[e]));
                pick[l] = ord.into_iter().take(k).filter(|&e| c[e] > 0).collect();
                for &e in &pick[l] {
                    global.push((c[e], l, e));
                }
            }
            global.sort_by_key(|&(c, l, e)| (std::cmp::Reverse(c), l, e));
            order = global.into_iter().map(|(_, l, e)| (l, e)).collect();
            return (pick, order);
        }
        // (uses per byte, layer, expert, bytes); an expert's bytes are its layer's (one type per stack)
        let mut cand: Vec<(f64, usize, usize, usize)> = Vec::new();
        for (l, &g) in layers() {
            let ne = w.layer_experts(g).n_expert as usize;
            let Ok((slot, lay)) = w.expert(g, 0) else { continue };
            let [gm, um, dm] = crate::moe::mats_of(slot, lay);
            let bytes: usize = [&gm, &um, &dm].iter().map(|m| up_bytes(m, up_ty(m, false))).sum();
            for e in 0..ne {
                if !keep_exp(e) {
                    continue;
                }
                let c = profile[l * width + e];
                if c > 0 && bytes > 0 {
                    cand.push((c as f64 / bytes as f64, l, e, bytes));
                }
            }
        }
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut used = 0usize;
        for (_, l, e, bytes) in cand {
            if pick[l].len() < 64 && used + bytes <= mb << 20 {
                pick[l].push(e);
                order.push((l, e));
                used += bytes;
            }
        }
        (pick, order)
    }

    /// Builds the tier: the dense products and each layer's hot experts pick[l] (choose), uploaded in global priority order.
    /// On a pipeline only this machine's layers go up: the others' are never run here.
    fn build(
        w: &Weights,
        dense_override: Option<&[Mat<'_>]>,
        n_layer: u32,
        groups: &[u32],
        pick: &[Vec<usize>],
        order: &[(usize, usize)],
    ) -> Result<Tier, String> {
        let mut npu = match Npu::create() {
            Ok(Some(p)) => p,
            Ok(None) => return Err(String::new()),
            Err(e) => return Err(e),
        };
        // which of the wider types this runtime takes as they are (native_ext)
        let mask = kernels::npu::NATIVE_EXT.iter().filter(|&&ty| npu.takes(ty)).fold(0u64, |m, &ty| m | (1 << ty));
        if NATIVE.set(mask).is_ok() && !crate::switches::given("TORC_NPU_NATIVE") {
            eprintln!(
                "npu: the runtime takes {} of {} wider weight types as they are",
                mask.count_ones(),
                kernels::npu::NATIVE_EXT.len()
            );
        }
        // TORC_NPU_PARCOPY=1: the copies in and out of a big graph over the pool. Off by default: at 13K it
        // took the copies from 7.2 s to 6.0 s of a ~110 s prompt and the prompt no faster (the NPU's buffer is the
        // limit, not one thread). Not with TORC_NPU_ASYNC, whose helper thread starts graphs
        if crate::switches::on("TORC_NPU_PARCOPY") && !crate::switches::on("TORC_NPU_ASYNC") {
            npu.set_par(par_copy);
        }
        let own = own_layers(n_layer);
        let mut pending = Vec::new();
        // Q8_0 copies of matrices the NPU cannot take as they are, kept until the upload
        let mut conv: Vec<Vec<u8>> = Vec::new();
        let max_dense_bytes: usize = crate::switches::num::<usize>("TORC_NPU_MAX_MB")
            .filter(|&mb| mb > 0)
            .map_or(usize::MAX, |mb| mb.saturating_mul(1 << 20));
        let ffn_first = crate::switches::on("TORC_NPU_FFN_FIRST");
        if ffn_first {
            eprintln!("npu: TORC_NPU_FFN_FIRST=1: uploading hot experts / FFNs before dense attention/DeltaNet weights");
        }
        let mut queued_bytes: usize = 0;
        let mut hot: Vec<Vec<(usize, [i32; 3])>> = vec![Vec::new(); groups.len()];
        // an expert's input width and output rows (the same for every routed expert)
        let mut dims = (0, 0);
        for phase in if ffn_first { [1u8, 0] } else { [0u8, 1] } {
            if phase == 0 {
                if let Some(mats) = dense_override {
                    for m in mats {
                        let native = matches!(m.ty, 0 | 1 | 2 | 8 | 14) || native_ext(m.ty);
                        let copy_ok = !native
                            && m.cols.is_multiple_of(32)
                            && (m.ty == kernels::TY_FITQ2 || kernels::dequant::block_geometry(m.ty).is_some());
                        let target_ty = if m.ty == kernels::TY_FITQ2 { fitq2_dense_ty() } else { 8 };
                        let add_bytes = if copy_ok {
                            let bs = if target_ty == 2 { 18 } else { 34 };
                            m.rows * (m.cols / 32) * bs
                        } else {
                            m.data.len()
                        };
                        if queued_bytes.saturating_add(add_bytes) > max_dense_bytes {
                            continue;
                        }
                        queued_bytes += add_bytes;
                        let (ty, ptr) = if copy_ok {
                            let c = if target_ty == 2 { to_q4_0(m) } else { to_q8_0(m) };
                            conv.push(c);
                            (target_ty, conv.last().unwrap().as_ptr())
                        } else {
                            (m.ty, m.data.as_ptr())
                        };
                        // SAFETY: `m.data` and `conv`'s buffers outlive the upload below.
                        if let Some(id) = unsafe { npu.weight(ty, ptr, m.rows, m.cols) } {
                            pending.push((m.data.as_ptr() as usize, id, m.rows, m.cols));
                        }
                    }
                    continue;
                }
                for l in own.clone() {
                    // qwen4exp's routers go up with the dense set (moe.rs asks for a prompt block's logits; see
                    // moe::npu_router for TORC_NPU_ROUTER)
                    let router = crate::moe::npu_router(crate::tune::arch() == "qwen4exp").then_some("ffn_gate_inp.weight");
                    // TORC_NPU_LAYER=rec: the DeltaNet layers' beta and alpha products go up too (their whole layer is one
                    // graph)
                    let rec = super::layer_on("rec").then_some(["ssm_beta.weight", "ssm_alpha.weight"]).into_iter().flatten();
                    // TORC_NPU_LAYER=ix: the QSA indexer's key and query products too (BF16, so as Q8_0 copies)
                    let ix = super::layer_on("ix")
                        .then_some(["indexer.k_proj.weight", "indexer.q_proj.weight"])
                        .into_iter()
                        .flatten();
                    for name in DENSE.into_iter().chain(router).chain(rec).chain(ix) {
                        if let Some(t) = w.tensor(&format!("blk.{l}.{name}")) {
                            let (cols, rows) = t.shape();
                            // a type the NPU does not take goes up as a Q8_0 copy, still found by the mapped matrix's address:
                            // Q5_0 (a GGUF's shared experts) and IQ4_NL exactly, the K-quants, IQ4_XS and BF16 by requantising
                            // (as the hot experts already are). Before 0.1.16 only Q5_0 was copied, so a GSQ Qwen4's
                            // delta-net, ssm_out and attention products (Q4_K/Q5_K/IQ4_XS/BF16) never reached the NPU
                            let native = matches!(t.t.ty, 0 | 1 | 2 | 8 | 14) || native_ext(t.t.ty);
                            let copy_ok = !native
                                && cols.is_multiple_of(32)
                                && (t.t.ty == kernels::TY_FITQ2 || kernels::dequant::block_geometry(t.t.ty).is_some());
                            let target_ty = if t.t.ty == kernels::TY_FITQ2 { fitq2_dense_ty() } else { 8 };
                            let add_bytes = if copy_ok {
                                let bs = if target_ty == 2 { 18 } else { 34 };
                                rows * (cols / 32) * bs
                            } else {
                                t.data.len()
                            };
                            if queued_bytes.saturating_add(add_bytes) > max_dense_bytes {
                                continue;
                            }
                            queued_bytes += add_bytes;
                            let (ty, ptr) = if copy_ok {
                                let c = if target_ty == 2 {
                                    to_q4_0(&Mat { ty: t.t.ty, rows, cols, data: t.data })
                                } else {
                                    to_q8_0(&Mat { ty: t.t.ty, rows, cols, data: t.data })
                                };
                                conv.push(c);
                                (target_ty, conv.last().unwrap().as_ptr())
                            } else {
                                (t.t.ty, t.data.as_ptr())
                            };
                            // SAFETY: the mmap and conv's buffers (growing conv does not move them) outlive the upload below
                            if let Some(id) = unsafe { npu.weight(ty, ptr, rows, cols) } {
                                pending.push((t.data.as_ptr() as usize, id, rows, cols));
                            }
                        }
                    }
                }
            } else {
                // Roadmap: one copy of the hot experts instead of two. The NPU is handed its own, and the mmap keeps the CPU's
                // as well: about 1 GB on a 32 GB machine. the hot experts: gate and up go straight from the mmap, and down too
                // unless the NPU cannot take its type (then a Q8_0 copy, kept in conv until the upload)
                let fallback_order: Vec<(usize, usize)>;
                let upload_order: &[(usize, usize)] = if !order.is_empty() {
                    order
                } else {
                    fallback_order = groups
                        .iter()
                        .enumerate()
                        .filter(|&(l, _)| own.contains(&(l as u32)))
                        .flat_map(|(l, _)| pick.get(l).map_or(&[][..], |p| &p[..]).iter().map(move |&e| (l, e)))
                        .collect();
                    &fallback_order
                };
                for &(l, e) in upload_order {
                    if !own.contains(&(l as u32)) {
                        continue;
                    }
                    let Some(&g) = groups.get(l) else { continue };
                    let (slot, lay) = w.expert(g, e as u32).map_err(|e| e.to_string())?;
                    let [gm, um, mut dm] = crate::moe::mats_of(slot, lay);
                    let no_gate = gm.data.is_empty();
                    if !no_gate {
                        dims = (gm.cols, dm.rows);
                    }
                    let ref_rows = if no_gate { um.rows } else { gm.rows };
                    let narrowed = dm.cols != ref_rows;
                    if narrowed {
                        if dm.ty != kernels::mix::IQ4_NL || dm.cols < ref_rows || ref_rows % 32 != 0 {
                            return Err(format!("expert down {} x {} against a {}-wide hidden", dm.rows, dm.cols, ref_rows));
                        }
                        dm.cols = ref_rows;
                    }
                    let exp_bytes: usize = if no_gate {
                        [&um, &dm].iter().map(|mx| up_bytes(mx, up_ty(mx, narrowed && mx.data.as_ptr() == dm.data.as_ptr()))).sum()
                    } else {
                        [&gm, &um, &dm].iter().map(|mx| up_bytes(mx, up_ty(mx, narrowed && mx.data.as_ptr() == dm.data.as_ptr()))).sum()
                    };
                    if queued_bytes.saturating_add(exp_bytes) > max_dense_bytes {
                        continue;
                    }
                    queued_bytes += exp_bytes;
                    let mut put = |mx: &Mat, copy: bool| {
                        let t = up_ty(mx, copy);
                        if t == mx.ty {
                            return (mx.ty, mx.data.as_ptr());
                        }
                        let (t, c) = if t == 14 {
                            match iq3_to_q6k(mx) {
                                Some(c) => (14, c),
                                None => (8, to_q8_0(mx)),
                            }
                        } else if t == 2 {
                            (2, to_q4_0(mx))
                        } else {
                            (8, to_q8_0(mx))
                        };
                        conv.push(c);
                        (t, conv.last().unwrap().as_ptr())
                    };
                    if no_gate {
                        let ((uty, uptr), (dty, dptr)) = (put(&um, false), put(&dm, narrowed));
                        // SAFETY: the mmap and conv's buffers outlive the upload below
                        let (ub, db) = unsafe {
                            (npu.weight(uty, uptr, um.rows, um.cols), npu.weight(dty, dptr, dm.rows, dm.cols))
                        };
                        if let (Some(b), Some(c)) = (ub, db) {
                            pending.push((um.data.as_ptr() as usize, b, um.rows, um.cols));
                            pending.push((dm.data.as_ptr() as usize, c, dm.rows, dm.cols));
                            hot[l].push((e, [-1, b, c]));
                        }
                    } else {
                        let ((gty, gptr), (uty, uptr), (dty, dptr)) = (put(&gm, false), put(&um, false), put(&dm, narrowed));
                        // SAFETY: the mmap and conv's buffers (growing conv does not move them) outlive the upload below
                        let ids = unsafe {
                            [
                                npu.weight(gty, gptr, gm.rows, gm.cols),
                                npu.weight(uty, uptr, um.rows, um.cols),
                                npu.weight(dty, dptr, dm.rows, dm.cols),
                            ]
                        };
                        if let [Some(a), Some(b), Some(c)] = ids {
                            hot[l].push((e, [a, b, c]));
                        }
                    }
                }
                for hl in &mut hot {
                    hl.sort_by_key(|h| h.0);
                }
            }
        }
        let (bytes, secs) = npu.upload().map_err(|()| "upload failed".to_string())?;
        drop(conv);
        pending.retain(|&(_, id, ..)| npu.ok(id));
        let ids: HashMap<usize, i32> = pending.iter().map(|&(a, id, ..)| (a, id)).collect();
        for h in &mut hot {
            h.retain(|(_, i)| i.iter().all(|&id| id < 0 || npu.ok(id)));
        }
        let min_tokens = crate::switches::num::<usize>("TORC_NPU_MIN_N")
            .unwrap_or_else(|| npu.min_tokens())
            .max(1);
        let n_hot: usize = hot.iter().map(|h| h.len()).sum();
        eprintln!(
            "npu: {} dense products and {n_hot} hot experts on the NPU ({:.0} MiB in {:.2} s), blocks of {min_tokens}+ tokens",
            ids.len(),
            bytes as f64 / 1048576.0,
            secs
        );
        // every weight is used once here (64 zero rows; the dense products one per graph, and a layer's hot experts one
        // graph), so a prompt's first block does not pay for their first use. TORC_NPU_WARM=0 skips this
        if crate::switches::get("TORC_NPU_WARM").is_none_or(|v| v != "0") {
            let t = std::time::Instant::now();
            for &(_, id, rows, cols) in &pending {
                let x = vec![0f32; 64 * cols];
                let mut y = vec![0f32; 64 * rows];
                let mm = [NpuMm { w: id, y: y.as_mut_ptr(), y_stride: rows }];
                let g = [NpuGroup {
                    x: x.as_ptr(),
                    cols,
                    n: 64,
                    mm: mm.as_ptr(),
                    n_mm: 1,
                    ffn: [-1; 3],
                    ffn_y: std::ptr::null_mut(),
                }];
                // SAFETY: x and y hold the rows across the call
                if !unsafe { npu.run(&g) } {
                    eprintln!("npu: a warm-up graph failed");
                    break;
                }
            }
            let (cols, rows) = dims;
            if cols > 0 && rows > 0 {
                let x = vec![0f32; 64 * cols];
                let mut y = vec![0f32; 64 * 64 * rows];
                for h in hot.iter().filter(|h| h.iter().any(|(_, ids)| ids[0] >= 0)) {
                    let g: Vec<NpuGroup> = h
                        .iter()
                        .filter(|(_, ids)| ids[0] >= 0)
                        .take(64)
                        .enumerate()
                        .map(|(i, &(_, ids))| NpuGroup {
                            x: x.as_ptr(),
                            cols,
                            n: 64,
                            mm: std::ptr::null(),
                            n_mm: 0,
                            ffn: ids,
                            ffn_y: y[i * 64 * rows..].as_mut_ptr(),
                        })
                        .collect();
                    // SAFETY: x and y hold every group's rows across the call
                    if !unsafe { npu.run(&g) } {
                        eprintln!("npu: a warm-up graph failed");
                        break;
                    }
                }
            }
            eprintln!("npu: weights warmed in {:.2} s", t.elapsed().as_secs_f64());
        }
        // a warm-up graph that threw (the driver would not map a weight buffer: the NPU can only map so much at once)
        // leaves the session unusable; say so, so that load tries again with fewer hot experts
        // (an NPU that did not answer is another matter: load leaves it alone)
        if let Some(e) = npu.broken() {
            return Err(if kernels::npu::stopped() {
                e.to_string()
            } else {
                format!("the NPU could not take it all ({e})")
            });
        }
        Ok(Tier { npu: ManuallyDrop::new(npu), ids, min_tokens, hot })
    }

    /// Uploads an explicit slice of dense matrices (e.g. TP=2 sharded FITQ2 slabs) onto the Hexagon NPU.
    pub fn load_mats(mats: &[Mat<'_>]) {
        load_mats_with_hot(mats, &[], None)
    }

    /// Uploads dense matrices plus optional pre-quantized `Q4_0` hot sharded experts `(synthetic_key, q4_bytes, rows, cols)`
    /// onto the Hexagon NPU, enabling 2-matrix `clamped_relu2` fused FFN graphs when `relu2_clamp` is `Some`.
    /// Single-pass session creation (opening a second `ggml-hexagon` session after an IOVA fault aborts in `dspqueue_read`).
    pub fn load_mats_with_hot(
        mats: &[Mat<'_>],
        hot_q4: &[(usize, Vec<u8>, usize, usize)],
        relu2_clamp: Option<f32>,
    ) {
        if TIER.get().is_some() || !configure() || mats.is_empty() {
            return;
        }
        let max_mb = crate::switches::num::<usize>("TORC_NPU_MAX_MB").unwrap_or(usize::MAX);
        let limit_bytes = max_mb.saturating_mul(1024 * 1024);
        let hot_keep = hot_q4.len();
        let res: Result<Tier, String> = (|| -> Result<Tier, String> {
            let mut npu = match Npu::create() {
                Ok(Some(p)) => p,
                Ok(None) => return Err(String::new()),
                Err(e) => return Err(e),
            };
            let mask = kernels::npu::NATIVE_EXT.iter().filter(|&&ty| npu.takes(ty)).fold(0u64, |m, &ty| m | (1 << ty));
            let _ = NATIVE.set(mask);
            if crate::switches::get("TORC_NPU_PARCOPY").is_none_or(|v| v != "0") && !crate::switches::on("TORC_NPU_ASYNC") {
                npu.set_par(par_copy);
            }
            let mut relu2_ok = false;
            if let Some(clamp) = relu2_clamp {
                relu2_ok = npu.set_clamped_relu2(clamp);
            }
            let mut pending: Vec<(usize, i32, usize, usize)> = Vec::new();
            let mut conv: Vec<Vec<u8>> = Vec::new();
            let mut queued_bytes: usize = 0;
            for m in mats {
                let native = matches!(m.ty, 0 | 1 | 2 | 8 | 14) || native_ext(m.ty);
                let copy_ok = !native
                    && m.cols.is_multiple_of(32)
                    && (m.ty == kernels::TY_FITQ2 || kernels::dequant::block_geometry(m.ty).is_some());
                let target_ty = if m.ty == kernels::TY_FITQ2 || matches!(m.ty, 16..=18 | 21..=23 | 29) {
                    fitq2_dense_ty()
                } else {
                    8
                };
                let add_bytes = if copy_ok {
                    let bs = if target_ty == 2 { 18 } else { 34 };
                    m.rows * (m.cols / 32) * bs
                } else {
                    m.data.len()
                };
                if queued_bytes.saturating_add(add_bytes) > limit_bytes {
                    continue;
                }
                queued_bytes += add_bytes;
                let (ty, ptr) = if copy_ok {
                    let c = if target_ty == 2 { to_q4_0(m) } else { to_q8_0(m) };
                    conv.push(c);
                    (target_ty, conv.last().unwrap().as_ptr())
                } else {
                    (m.ty, m.data.as_ptr())
                };
                // SAFETY: `m.data` and `conv`'s Vec buffers live through `npu.upload()`.
                if let Some(id) = unsafe { npu.weight(ty, ptr, m.rows, m.cols) } {
                    pending.push((m.data.as_ptr() as usize, id, m.rows, m.cols));
                }
            }
            let dense_pending = pending.len();
            let mut hot_mats_queued = 0usize;
            if relu2_ok {
                let mut i = 0usize;
                while i + 1 < hot_keep {
                    let (k_up, ref b_up, r_up, c_up) = hot_q4[i];
                    let (k_dn, ref b_dn, r_dn, c_dn) = hot_q4[i + 1];
                    let pair_bytes = b_up.len() + b_dn.len();
                    if queued_bytes.saturating_add(pair_bytes) > limit_bytes {
                        break;
                    }
                    // SAFETY: `hot_q4` slices stay alive across `npu.upload()`.
                    let uid = unsafe { npu.weight(2, b_up.as_ptr(), r_up, c_up) };
                    let did = unsafe { npu.weight(2, b_dn.as_ptr(), r_dn, c_dn) };
                    if let (Some(u), Some(d)) = (uid, did) {
                        queued_bytes += pair_bytes;
                        pending.push((k_up, u, r_up, c_up));
                        pending.push((k_dn, d, r_dn, c_dn));
                        hot_mats_queued += 2;
                    }
                    i += 2;
                }
            }
            let (bytes, secs) = npu.upload().map_err(|()| format!("upload failed at {:.0} MiB", queued_bytes as f64 / 1048576.0))?;
            drop(conv);
            pending.retain(|&(_, id, ..)| npu.ok(id));
            let ids: HashMap<usize, i32> = pending.iter().map(|&(a, id, ..)| (a, id)).collect();
            let min_tokens = crate::switches::num::<usize>("TORC_NPU_MIN_N")
                .unwrap_or_else(|| npu.min_tokens())
                .max(1);
            eprintln!(
                "npu: {} sharded dense products + {} hot expert mats on the NPU ({:.0} MiB in {:.2} s, relu2_fuse={relu2_ok}), blocks of {min_tokens}+ tokens",
                ids.len().min(dense_pending),
                hot_mats_queued.min(ids.len().saturating_sub(dense_pending)),
                bytes as f64 / 1048576.0,
                secs
            );
            if crate::switches::get("TORC_NPU_WARM").is_none_or(|v| v != "0") {
                let t = std::time::Instant::now();
                for &(_, id, rows, cols) in &pending {
                    let x = vec![0f32; 64 * cols];
                    let mut y = vec![0f32; 64 * rows];
                    let mm = [NpuMm { w: id, y: y.as_mut_ptr(), y_stride: rows }];
                    let g = [NpuGroup {
                        x: x.as_ptr(),
                        cols,
                        n: 64,
                        mm: mm.as_ptr(),
                        n_mm: 1,
                        ffn: [-1; 3],
                        ffn_y: std::ptr::null_mut(),
                    }];
                    if !unsafe { npu.run(&g) } {
                        eprintln!("npu: a warm-up graph failed");
                        break;
                    }
                }
                eprintln!("npu: weights warmed in {:.2} s", t.elapsed().as_secs_f64());
            }
            if let Some(e) = npu.broken() {
                return Err(format!("the NPU could not take it all ({e})"));
            }
            Ok(Tier { npu: ManuallyDrop::new(npu), ids, min_tokens, hot: Vec::new() })
        })();
        match res {
            Ok(t) => {
                if TIER.set(Mutex::new(t)).is_ok() {
                    register_atexit_close();
                }
            }
            Err(e) if e.is_empty() => {}
            Err(e) => {
                eprintln!("npu: not used: {e}");
                let _ = FAILED.set(e);
            }
        }
    }

    pub fn load(w: &Weights, n_layer: u32, groups: &[u32]) {
        load_impl(w, None, n_layer, groups, None);
    }

    pub fn load_with_dense(
        w: &Weights,
        dense_mats: &[Mat<'_>],
        n_layer: u32,
        groups: &[u32],
        exp_filter: Option<(usize, usize)>,
    ) {
        load_impl(w, Some(dense_mats), n_layer, groups, exp_filter);
    }

    fn load_impl(
        w: &Weights,
        dense_override: Option<&[Mat<'_>]>,
        n_layer: u32,
        groups: &[u32],
        exp_filter: Option<(usize, usize)>,
    ) {
        if TIER.get().is_some() || !configure() {
            return;
        }
        // with own_usage (torc-server, and a pipeline's worker): a model with no expert cache has its routes counted
        // for the usage file, and the hot experts come from that file when no profile is named
        let own = super::OWN.load(std::sync::atomic::Ordering::Relaxed);
        super::OWN_COUNT.store(own && w.cache.is_none(), std::sync::atomic::Ordering::Relaxed);
        // hot experts: TORC_NPU_PROFILE=<counts file>, and TORC_NPU_HOT=k per layer, else the tuned or imported
        // "npu_hot", else the model's default (tune::npu_hot_default: 16 for most), at most 64. Anything above 16
        // that TORC_NPU_HOT did not ask for is only taken on one machine with the whole model in memory and 8 GB to
        // spare: each hot expert is a second copy, and a tuned or read-in count may come from a bigger machine
        let hot_set = crate::switches::given("TORC_NPU_HOT");
        let roomy = w.cache.is_none()
            && !crate::switches::given("TORC_PIPE")
            && crate::weights::total_phys().is_some_and(|m| m.saturating_sub(w.file.header.file_bytes) >= 8 << 30);
        let mut k = match crate::switches::num::<usize>("TORC_NPU_HOT") {
            // the overlap keeps the NPU on whole layers, so hot experts would be refused there and only cost memory
            Some(k) if k > 0 && super::overlap() && !super::layer_on("hot") => {
                eprintln!(
                    "npu: TORC_NPU_HOT={k} is not used: with Qwen4's overlap the NPU runs whole layers \
                     (TORC_NPU_PIPE=0 turns the overlap off)"
                );
                0
            }
            Some(k) => k,
            // the overlap reads fastest with none (overlap_default), whatever was tuned without it
            None if super::overlap_default() => 0,
            None => crate::tune::get("npu_hot")
                .map_or_else(crate::tune::npu_hot_default, |v| v as usize)
                .min(if roomy { 64 } else { 16 }),
        }
        .min(64);
        let mut profile = Vec::new();
        // a dense model (each FFN a one-expert pack, convert.rs dense_of): every token uses its layer's one expert,
        // so the FFNs go up as each layer's hot expert without a profile (TORC_NPU_HOT=0 keeps them on the CPU)
        let dense = !groups.is_empty() && groups.iter().all(|&g| w.layer_experts(g).n_expert == 1);
        // TORC_NPU_HOT without a profile: the expert cache's own usage file for this model on this machine, so a
        // config need not name a path that differs per user and machine (only if that file exists yet)
        let own_usage = || {
            crate::ecache::usage_path(&w.file.header.model_id)
                .filter(|p| p.exists())
                .map(|p| p.to_string_lossy().into_owned())
        };
        let chosen =
            crate::switches::get("TORC_NPU_PROFILE").or_else(|| if hot_set || own { own_usage() } else { None });
        let asked = k;
        match chosen.ok_or(()) {
            _ if dense && k > 0 => {
                k = 1;
                profile = vec![1; groups.len()];
            }
            Ok(p) if k > 0 => {
                let ne = groups.iter().map(|&g| w.layer_experts(g).n_expert as usize).max().unwrap_or(0);
                match read_profile(&p, groups.len(), ne) {
                    Ok(c) => profile = c,
                    Err(e) => {
                        eprintln!("npu: {e}; no hot experts");
                        k = 0;
                    }
                }
            }
            Err(()) if k > 0 && (hot_set || own) => {
                // say why there are none, or a first start reads as the NPU refusing them
                let at = crate::ecache::usage_path(&w.file.header.model_id)
                    .map_or_else(|| "no cache folder".to_string(), |p| p.display().to_string());
                eprintln!(
                    "npu: no hot experts: no usage of this model on this machine yet ({at}); they come at the next \
                     start after some replies, or from TORC_NPU_PROFILE"
                );
                k = 0;
            }
            _ => k = 0,
        }
        // the count asked for, which a profile passes on: not the 0 a first session (no usage file yet) or a refused
        // file leaves. A dense model asks for its one expert a layer
        HOT_ASKED.store(if dense { k } else { asked }, std::sync::atomic::Ordering::Relaxed);
        // TORC_NPU_HOT_MB: the hot experts by a budget of NPU memory across all layers instead of k a layer (choose)
        let mb = if dense || k == 0 { 0 } else { crate::switches::num::<usize>("TORC_NPU_HOT_MB").unwrap_or(0) };
        let (mut pick, mut order) = choose_ordered(w, n_layer, groups, k, &profile, mb, exp_filter);
        // Hybrid models with dense FFN layers packed as 1-expert records (e.g. MiniCPM5 blk.0, GLM, Moonlight)
        // execute that FFN on 100% of tokens; upload them even on a cold start before a usage profile exists.
        if asked > 0 {
            let own = own_layers(n_layer);
            let mut dense_layers = Vec::new();
            for (l, &g) in groups.iter().enumerate() {
                if own.contains(&(l as u32)) && w.layer_experts(g).n_expert == 1 && pick[l].is_empty() {
                    pick[l].push(0);
                    dense_layers.push((l, 0));
                }
            }
            if !dense_layers.is_empty() {
                dense_layers.extend(order);
                order = dense_layers;
            }
        }
        if mb > 0 {
            let n: usize = pick.iter().map(|p| p.len()).sum();
            let most = pick.iter().map(|p| p.len()).max().unwrap_or(0);
            eprintln!("npu: TORC_NPU_HOT_MB={mb}: {n} hot experts, up to {most} in a layer");
        }
        // when the NPU cannot take the hot experts (a buffer it will not map: on Linux's fastrpc, without 64-bit DMA,
        // a session maps far less than on Windows), step the budget down by 15% per attempt (keeping the hottest
        // experts per MiB globally when using TORC_NPU_HOT_MB) before falling back to the dense products alone.
        // Not when it stopped answering: a new session would go to the same DSP.
        // When `dense_override` is given (e.g. TP=2 sharded Linux session), run a single pass respecting
        // TORC_NPU_MAX_MB without attempting a second session after an IOVA fault.
        let single_pass = dense_override.is_some();
        let mut cur_mb = mb;
        let mut waited_unmap = false;
        let t = loop {
            match build(w, dense_override, n_layer, groups, &pick, &order) {
                Err(e)
                    if !single_pass
                        && !waited_unmap
                        && !kernels::npu::stopped()
                        && (e.contains("could not take it all")
                            || e.contains("upload failed")
                            || e.contains("fastrpc")
                            || e.contains("buffer")) =>
                {
                    waited_unmap = true;
                    eprintln!("npu: CDSP FastRPC mapping busy ({e}); waiting 1500 ms for async unmap before retry...");
                    std::thread::sleep(std::time::Duration::from_millis(1500));
                }
                Err(e)
                    if !single_pass
                        && pick.iter().any(|p| !p.is_empty())
                        && !kernels::npu::stopped()
                        && (e.contains("could not take it all")
                            || e.contains("upload failed")
                            || e.contains("fastrpc")
                            || e.contains("buffer")) => {
                    let before: usize = pick.iter().map(|p| p.len()).sum();
                    if cur_mb > 0 {
                        cur_mb = (cur_mb * 85) / 100;
                        if cur_mb < 100 {
                            cur_mb = 0;
                            for p in &mut pick {
                                p.clear();
                            }
                            order.clear();
                        } else {
                            let (p2, o2) = choose_ordered(w, n_layer, groups, k, &profile, cur_mb, exp_filter);
                            pick = p2;
                            order = o2;
                            let after: usize = pick.iter().map(|p| p.len()).sum();
                            if after >= before {
                                for p in &mut pick {
                                    p.truncate(p.len().saturating_sub(p.len().div_ceil(7)));
                                }
                                order.retain(|&(l, e)| pick.get(l).is_some_and(|v| v.contains(&e)));
                            }
                        }
                    } else {
                        for p in &mut pick {
                            p.truncate(p.len().saturating_sub(p.len().div_ceil(7)));
                        }
                        order.retain(|&(l, e)| pick.get(l).is_some_and(|v| v.contains(&e)));
                    }
                    let n: usize = pick.iter().map(|p| p.len()).sum();
                    if n == 0 {
                        eprintln!("npu: with {before} hot experts: {e}; trying the dense products alone");
                    } else {
                        eprintln!("npu: with {before} hot experts: {e}; trying {n}");
                    }
                }
                r => break r,
            }
        };
        match t {
            Ok(t) => {
                if TIER.set(Mutex::new(t)).is_ok() {
                    register_atexit_close();
                }
            }
            Err(e) if e.is_empty() => {}
            Err(e) => {
                eprintln!("npu: not used: {e}");
                let _ = FAILED.set(e);
            }
        }
    }

    static CLOSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    fn register_atexit_close() {
        #[cfg(unix)]
        {
            static REG: std::sync::Once = std::sync::Once::new();
            unsafe extern "C" {
                fn atexit(cb: extern "C" fn()) -> i32;
            }
            extern "C" fn on_exit_close() {
                close();
            }
            REG.call_once(|| unsafe {
                let _ = atexit(on_exit_close);
            });
        }
    }

    pub fn close() {
        let Some(t) = TIER.get() else { return };
        if CLOSED.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let mut t = t.lock().unwrap_or_else(|p| {
            eprintln!("npu: cleanup warning: tier lock poisoned during close");
            p.into_inner()
        });
        // the prompt being read may have its streams in there
        t.npu.leave_arena();
        // SAFETY: dropped once (`CLOSED` atomic guard above): the lock is never given back, so nothing gets at it again.
        unsafe { ManuallyDrop::drop(&mut t.npu) };
        std::mem::forget(t);
    }

    /// Why the tier did not come up although it was asked for (load).
    static FAILED: OnceLock<String> = OnceLock::new();

    pub fn state() -> (&'static str, String) {
        let Some(t) = TIER.get() else {
            return match FAILED.get() {
                Some(e) => ("failed", e.clone()),
                None if configure() => ("off", "this model has nothing the NPU runs".into()),
                None => ("off", "TORC_NPU is not 1".into()),
            };
        };
        // busy is working: the answer does not wait for the graph in hand
        let broken = t.try_lock().ok().and_then(|t| t.npu.broken().map(str::to_string));
        broken.map_or(("on", String::new()), |e| ("failed", e))
    }

    pub fn apply(jobs: &mut [(Mat, &mut [f32])], x: &[f32], n: usize) -> bool {
        let Some(t) = TIER.get() else { return false };
        let mut t = t.lock().unwrap();
        if n < t.min_tokens || jobs.is_empty() {
            return false;
        }
        let cols = jobs[0].0.cols;
        let mut mm = Vec::with_capacity(jobs.len());
        for (m, y) in jobs.iter_mut() {
            let Some(&id) = t.ids.get(&(m.data.as_ptr() as usize)) else { return false };
            if m.cols != cols || y.len() < n * m.rows || x.len() < n * cols {
                return false;
            }
            mm.push(NpuMm { w: id, y: y.as_mut_ptr(), y_stride: m.rows });
        }
        let g = [NpuGroup {
            x: x.as_ptr(),
            cols,
            n,
            mm: mm.as_ptr(),
            n_mm: mm.len(),
            ffn: [-1; 3],
            ffn_y: std::ptr::null_mut(),
        }];
        // SAFETY: x and every y live across the call (run waits), and each y holds n * rows
        unsafe { t.npu.run(&g) }
    }

    /// Starts `jobs` asynchronously on the NPU (`finish()` waits and writes outputs).
    ///
    /// # Safety
    /// Every output slice `y` in `jobs` must stay valid and untouched until [`finish`] returns.
    pub unsafe fn apply_begin(jobs: &mut [(Mat, &mut [f32])], x: &[f32], n: usize) -> bool {
        let Some(t) = TIER.get() else { return false };
        let mut t = t.lock().unwrap();
        if n < t.min_tokens || jobs.is_empty() {
            return false;
        }
        let cols = jobs[0].0.cols;
        let mut mm = Vec::with_capacity(jobs.len());
        for (m, y) in jobs.iter_mut() {
            let Some(&id) = t.ids.get(&(m.data.as_ptr() as usize)) else { return false };
            if m.cols != cols || y.len() < n * m.rows || x.len() < n * cols {
                return false;
            }
            mm.push(NpuMm { w: id, y: y.as_mut_ptr(), y_stride: m.rows });
        }
        let g = [NpuGroup {
            x: x.as_ptr(),
            cols,
            n,
            mm: mm.as_ptr(),
            n_mm: mm.len(),
            ffn: [-1; 3],
            ffn_y: std::ptr::null_mut(),
        }];
        // SAFETY: caller guarantees output pointers live until `finish()`.
        unsafe { t.npu.begin(&g) }
    }

    /// Starts multiple `(x, jobs)` matrix groups in ONE async NPU graph (`finish()` waits and writes all outputs).
    ///
    /// # Safety
    /// Every output slice `y` in every group must stay valid and untouched until [`finish`] returns.
    pub unsafe fn apply_begin_groups(groups: &mut [(&[f32], &mut [(Mat, &mut [f32])])], n: usize) -> bool {
        let Some(t) = TIER.get() else { return false };
        let mut t = t.lock().unwrap();
        if n < t.min_tokens || groups.is_empty() {
            return false;
        }
        let mut mm_vecs: Vec<Vec<NpuMm>> = Vec::with_capacity(groups.len());
        let mut x_meta: Vec<(*const f32, usize)> = Vec::with_capacity(groups.len());
        for (x, jobs) in groups.iter_mut() {
            if jobs.is_empty() {
                continue;
            }
            let cols = jobs[0].0.cols;
            if x.len() < n * cols {
                return false;
            }
            let mut mm = Vec::with_capacity(jobs.len());
            for (m, y) in jobs.iter_mut() {
                let Some(&id) = t.ids.get(&(m.data.as_ptr() as usize)) else { return false };
                if m.cols != cols || y.len() < n * m.rows {
                    return false;
                }
                mm.push(NpuMm { w: id, y: y.as_mut_ptr(), y_stride: m.rows });
            }
            mm_vecs.push(mm);
            x_meta.push((x.as_ptr(), cols));
        }
        if mm_vecs.is_empty() {
            return false;
        }
        let g: Vec<NpuGroup> = mm_vecs
            .iter()
            .zip(&x_meta)
            .map(|(mm, &(xp, cols))| NpuGroup {
                x: xp,
                cols,
                n,
                mm: mm.as_ptr(),
                n_mm: mm.len(),
                ffn: [-1; 3],
                ffn_y: std::ptr::null_mut(),
            })
            .collect();
        // SAFETY: `mm_vecs` lives across `begin(&g)`, and caller guarantees all output pointers live until `finish()`.
        unsafe { t.npu.begin(&g) }
    }

    /// One DeltaNet layer on the NPU as one graph (TORC_NPU_LAYER=rec; see kernels::npu rec_layer): the weights are
    /// found by their mapped addresses (q|k|v, z, beta, alpha, ssm_out), the tables by theirs.
    ///
    /// # Safety
    /// As kernels::npu::Npu::rec_layer; the tables in s live as long as the model.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rec_layer(
        mats: [usize; 5],
        r: super::RecSpec,
        x: &[f32],
        cols: usize,
        n: usize,
        y: &mut [f32],
        conv: &mut [f32],
        ssm: &mut [f32],
        start: bool,
        hcs: Option<super::HcArgs>,
    ) -> bool {
        let Some(t) = TIER.get() else { return false };
        let mut t = t.lock().unwrap();
        if n < t.min_tokens || (hcs.is_none() && x.len() < n * cols) {
            return false;
        }
        let mut ids = [0i32; 5];
        for (id, a) in ids.iter_mut().zip(mats) {
            let Some(&v) = t.ids.get(&a) else { return false };
            *id = v;
        }
        let s = kernels::npu::RecSpec {
            qkv: ids[0],
            gate: ids[1],
            beta: ids[2],
            alpha: ids[3],
            out: ids[4],
            conv_w: r.conv_w,
            dt: r.dt,
            a: r.a,
            norm: r.norm,
            taps: r.taps,
            channels: r.channels,
            ds: r.ds,
            nk: r.nk,
            nv: r.nv,
            eps: r.eps,
            cpu: r.cpu,
        };
        if conv.len() < (s.taps - 1) * s.channels || ssm.len() < s.nv * s.ds * s.ds {
            return false;
        }
        // SAFETY: the sizes were checked above (y by the caller: n x ssm_out's rows); the tables by the contract
        unsafe {
            if start {
                // the mixes' matrices by their mapped addresses, as the layer's own
                let hk = match hcs {
                    Some(a) => {
                        let mut ix = [0i32; 6];
                        for (id, adr) in ix.iter_mut().zip(a.m0.into_iter().chain(a.m1)) {
                            let Some(&v) = t.ids.get(&adr) else { return false };
                            *id = v;
                        }
                        let ms = |i: usize, norm: *const f32| kernels::npu::MixSpec {
                            down: ix[i],
                            up: ix[i + 1],
                            inj: ix[i + 2],
                            norm,
                        };
                        // an asked-for router or shared expert the NPU does not hold: no graph (the caller asks
                        // again without them)
                        let id = |adr: usize| if adr == 0 { -1 } else { t.ids.get(&adr).copied().unwrap_or(-2) };
                        let (shared, router) = (a.shared.map(id), id(a.router));
                        if router == -2 || shared.contains(&-2) || (shared.contains(&-1) && shared != [-1; 3]) {
                            return false;
                        }
                        Some(kernels::npu::HcSpec {
                            m0: ms(0, a.norm0),
                            m1: ms(3, a.norm1),
                            dm: a.dm,
                            hc: a.hc,
                            res: a.res,
                            res_out: a.res_out,
                            mixed1: a.mixed1,
                            inj1: a.inj1,
                            router,
                            logits: if router >= 0 { a.logits } else { std::ptr::null_mut() },
                            shared,
                            shared_y: if shared[0] >= 0 { a.shared_y } else { std::ptr::null_mut() },
                        })
                    }
                    None => None,
                };
                t.npu.rec_begin(
                    &s,
                    x.as_ptr(),
                    cols,
                    n,
                    y.as_mut_ptr(),
                    conv.as_mut_ptr(),
                    ssm.as_mut_ptr(),
                    hk.as_ref(),
                )
            } else {
                t.npu.rec_layer(&s, x.as_ptr(), cols, n, y.as_mut_ptr(), conv.as_mut_ptr(), ssm.as_mut_ptr())
            }
        }
    }

    pub fn rec_finish() -> bool {
        let Some(t) = TIER.get() else { return false };
        t.lock().unwrap().npu.rec_finish()
    }

    /// An attention layer's back half on the NPU (TORC_NPU_LAYER=att; kernels::npu att_begin), its matrices found by
    /// their mapped addresses.
    ///
    /// # Safety
    /// As kernels::npu::Npu::att_begin for the buffers in a.
    pub unsafe fn att_begin(a: &super::AttArgs) -> bool {
        let Some(t) = TIER.get() else { return false };
        let mut t = t.lock().unwrap();
        if a.n < t.min_tokens {
            return false;
        }
        let id = |adr: usize| if adr == 0 { -1 } else { t.ids.get(&adr).copied().unwrap_or(-2) };
        let (o, m1, router, shared) = (id(a.o), a.m1.map(id), id(a.router), a.shared.map(id));
        if o < 0
            || m1.iter().any(|&v| v < 0)
            || router == -2
            || shared.contains(&-2)
            || (shared.contains(&-1) && shared != [-1; 3])
        {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                eprintln!(
                    "npu: attention layer graph not run: ids o {o}, mix {m1:?}, router {router}, shared {shared:?}"
                );
            }
            return false;
        }
        let s = kernels::npu::AttSpec {
            o,
            hd: a.hd,
            nh: a.nh,
            nkv: a.nkv,
            m1: kernels::npu::MixSpec { down: m1[0], up: m1[1], inj: m1[2], norm: a.norm1 },
            dm: a.dm,
            hc: a.hc,
            eps: a.eps,
            router,
            shared,
        };
        let null = std::ptr::null_mut();
        let io = kernels::npu::AttIo {
            n: a.n,
            span: a.span,
            res: a.res,
            res_out: a.res_out,
            inj0: a.inj0,
            q: a.q,
            gate: a.gate,
            kf: a.kf,
            vf: a.vf,
            mask: a.mask,
            mixed1: a.mixed1,
            inj1: a.inj1,
            logits: if router >= 0 { a.logits } else { null },
            shared_y: if shared[0] >= 0 { a.shared_y } else { null },
        };
        // SAFETY: by this function's contract
        unsafe { t.npu.att_begin(&s, &io) }
    }
    pub unsafe fn att_front_begin(a: &super::AttFrontArgs) -> bool {
        let Some(t) = TIER.get() else { return false };
        let mut t = t.lock().unwrap();
        if a.n < t.min_tokens {
            return false;
        }
        let id = |adr: usize| if adr == 0 { -1 } else { t.ids.get(&adr).copied().unwrap_or(-2) };
        let (m0, q, k, v) = (a.m0.map(id), id(a.q), id(a.k), id(a.v));
        if m0.iter().any(|&x| x < 0) || q < 0 || k < 0 || v < 0 {
            return false;
        }
        let s = kernels::npu::AttFrontSpec {
            m0: kernels::npu::MixSpec { down: m0[0], up: m0[1], inj: m0[2], norm: a.norm0 },
            q,
            k,
            v,
            dm: a.dm,
            hc: a.hc,
            eps: a.eps,
        };
        let io = kernels::npu::AttFrontIo {
            n: a.n,
            res: a.res,
            mixed0: a.mixed0,
            inj0: a.inj0,
            q: a.q_out,
            k: a.k_out,
            v: a.v_out,
        };
        // SAFETY: by caller's contract
        unsafe { t.npu.att_front_begin(&s, &io) }
    }
    pub fn arena(bytes: usize) -> Option<*mut f32> {
        TIER.get()?.lock().unwrap().npu.arena(bytes)
    }

    pub fn mix_open(
        down: usize,
        up: usize,
        inj: Option<usize>,
        cols: usize,
        n: usize,
        inv: f32,
    ) -> Option<super::MixIo> {
        let mut t = TIER.get()?.lock().unwrap();
        if n < t.min_tokens {
            return None;
        }
        let id = |p: usize| t.ids.get(&p).copied();
        let (d, u) = (id(down)?, id(up)?);
        let i = match inj {
            Some(p) => id(p)?,
            None => -1,
        };
        // SAFETY: the caller's contract (super::mix_open)
        unsafe { t.npu.mix_open(d, u, i, cols, n, inv) }.map(|io| super::MixIo {
            x: io.x,
            g: io.g,
            inj: io.inj,
            inj_stride: io.inj_stride,
        })
    }

    pub use kernels::npu::agreed;

    pub fn mix_compute() -> bool {
        TIER.get().is_some_and(|t| t.lock().unwrap().npu.mix_compute())
    }

    pub fn mix_close() {
        if let Some(t) = TIER.get() {
            t.lock().unwrap().npu.mix_close();
        }
    }

    pub fn takes(at: &[usize], n: usize) -> bool {
        let Some(t) = TIER.get() else { return false };
        let t = t.lock().unwrap();
        n >= t.min_tokens && at.iter().all(|p| t.ids.contains_key(p))
    }

    pub fn stats() -> Option<(f64, u64)> {
        TIER.get().map(|t| t.lock().unwrap().npu.stats())
    }

    pub fn busy_s() -> Option<f64> {
        TIER.get().map(|_| kernels::npu::Npu::busy_s())
    }

    pub fn copy_stats() -> Option<(f64, f64, f64, f64)> {
        TIER.get().map(|t| t.lock().unwrap().npu.copy_stats())
    }

    pub fn up() -> bool {
        TIER.get().is_some()
    }

    pub fn usable() -> bool {
        TIER.get().is_some_and(|t| t.lock().unwrap().npu.broken().is_none())
    }

    /// The hot experts a layer the tier was asked for (load), whatever it ended up with.
    pub static HOT_ASKED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

    pub fn hot_asked() -> usize {
        HOT_ASKED.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn ffn_ids(m: &[Mat; 3], n: usize) -> Option<[i32; 3]> {
        let t = TIER.get()?.lock().unwrap();
        if n < t.min_tokens {
            return None;
        }
        let id = |m: &Mat| t.ids.get(&(m.data.as_ptr() as usize)).copied();
        Some([id(&m[0])?, id(&m[1])?, id(&m[2])?])
    }

    pub fn hot(layer: u32, n: usize) -> Vec<(usize, [i32; 3])> {
        let Some(t) = TIER.get() else { return Vec::new() };
        let t = t.lock().unwrap();
        if n < t.min_tokens {
            return Vec::new();
        }
        t.hot.get(layer as usize).cloned().unwrap_or_default()
    }

    pub unsafe fn begin_ffns(f: &[Ffn], cols: usize) -> bool {
        let Some(t) = TIER.get() else { return false };
        let g: Vec<NpuGroup> = f
            .iter()
            .map(|f| NpuGroup { x: f.x, cols, n: f.n, mm: std::ptr::null(), n_mm: 0, ffn: f.ids, ffn_y: f.y })
            .collect();
        // SAFETY: the caller's contract (super::begin_ffns)
        !g.is_empty() && unsafe { t.lock().unwrap().npu.begin(&g) }
    }

    pub fn finish() -> bool {
        TIER.get().is_some_and(|t| t.lock().unwrap().npu.finish())
    }

    pub unsafe fn stage_ffns(f: &[Ffn], cols: usize) -> bool {
        let Some(t) = TIER.get() else { return false };
        let g: Vec<NpuGroup> = f
            .iter()
            .map(|f| NpuGroup { x: f.x, cols, n: f.n, mm: std::ptr::null(), n_mm: 0, ffn: f.ids, ffn_y: f.y })
            .collect();
        // SAFETY: the caller's contract (super::stage_ffns)
        !g.is_empty() && unsafe { t.lock().unwrap().npu.stage_ffns(&g) }
    }

    pub fn unstage() {
        if let Some(t) = TIER.get() {
            t.lock().unwrap().npu.unstage();
        }
    }

    pub fn set_geglu() -> bool {
        TIER.get().is_some_and(|t| t.lock().unwrap().npu.set_geglu(true))
    }

    pub fn set_situ(beta: f32, lb: f32) -> bool {
        TIER.get().is_some_and(|t| t.lock().unwrap().npu.set_situ(beta, lb))
    }

    pub fn set_clamped_relu2(limit: f32) -> bool {
        TIER.get().is_some_and(|t| t.lock().unwrap().npu.set_clamped_relu2(limit))
    }

    pub fn nemo_hot_ids(layer: usize, expert: usize, n: usize) -> Option<(i32, i32)> {
        let t = TIER.get()?.lock().unwrap();
        if n < 8 {
            return None;
        }
        let ku = super::nemo_hot_key(layer, expert, false);
        let kd = super::nemo_hot_key(layer, expert, true);
        Some((*t.ids.get(&ku)?, *t.ids.get(&kd)?))
    }

    pub fn run_ffn2(up: Mat, down: Mat, x: &[f32], n: usize, y: &mut [f32]) -> bool {
        let Some(t) = TIER.get() else { return false };
        let mut t = t.lock().unwrap();
        if n < t.min_tokens || x.len() < n * up.cols || y.len() < n * down.rows || up.rows != down.cols {
            return false;
        }
        let (Some(&uid), Some(&did)) = (
            t.ids.get(&(up.data.as_ptr() as usize)),
            t.ids.get(&(down.data.as_ptr() as usize)),
        ) else {
            return false;
        };
        let g = [NpuGroup {
            x: x.as_ptr(),
            cols: up.cols,
            n,
            mm: std::ptr::null(),
            n_mm: 0,
            ffn: [-1, uid, did],
            ffn_y: y.as_mut_ptr(),
        }];
        // SAFETY: `x` and `y` live across synchronous `run(&g)`.
        unsafe { t.npu.run(&g) }
    }

    pub unsafe fn apply_begin_ffn2_multi(
        dense_shexp: Option<(Mat, Mat, *const f32, usize, *mut f32)>,
        hot_exps: &[(i32, i32, *const f32, usize, usize, *mut f32)],
    ) -> bool {
        let Some(t) = TIER.get() else { return false };
        let mut t = t.lock().unwrap();
        let mut g: Vec<NpuGroup> = Vec::with_capacity(usize::from(dense_shexp.is_some()) + hot_exps.len());
        if let Some((up, down, xp, n, yp)) = dense_shexp {
            if n < t.min_tokens || up.rows != down.cols {
                return false;
            }
            let (Some(&uid), Some(&did)) = (
                t.ids.get(&(up.data.as_ptr() as usize)),
                t.ids.get(&(down.data.as_ptr() as usize)),
            ) else {
                return false;
            };
            g.push(NpuGroup {
                x: xp,
                cols: up.cols,
                n,
                mm: std::ptr::null(),
                n_mm: 0,
                ffn: [-1, uid, did],
                ffn_y: yp,
            });
        }
        for &(uid, did, xp, cols, m, yp) in hot_exps {
            if m < 8 {
                return false;
            }
            g.push(NpuGroup {
                x: xp,
                cols,
                n: m,
                mm: std::ptr::null(),
                n_mm: 0,
                ffn: [-1, uid, did],
                ffn_y: yp,
            });
        }
        // SAFETY: caller guarantees all output pointers remain valid & untouched until `finish()`.
        !g.is_empty() && unsafe { t.npu.begin(&g) }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Random IQ3 rows (every byte pattern is a valid block; d set to a normal fp16) convert to Q6_K rows that
        /// dequantise to the same bits.
        #[test]
        fn iq3_to_q6k_is_exact() {
            let mut s = 0x2545_f491_4f6c_dd1du64;
            let mut rnd = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                s as u8
            };
            for (ty, bs) in [(18u32, 98usize), (21, 110)] {
                let (rows, cols) = (3, 512);
                let mut data = vec![0u8; rows * cols / 256 * bs];
                for (i, b) in data.chunks_exact_mut(bs).enumerate() {
                    b.iter_mut().for_each(|x| *x = rnd());
                    // d: a normal fp16 between about 1e-4 and 1e-2, and one block of zero
                    let d = if i == 1 { 0 } else { 0x0c00 + (rnd() as u16) * 16 };
                    b[..2].copy_from_slice(&d.to_le_bytes());
                }
                let m = Mat { ty, rows, cols, data: &data };
                let q6 = iq3_to_q6k(&m).expect("exact");
                let (mut a, mut b) = (vec![0f32; rows * cols], vec![0f32; rows * cols]);
                kernels::ops::dequantize(ty, &data, &mut a);
                kernels::ops::dequantize(14, &q6, &mut b);
                for (x, y) in a.iter().zip(&b) {
                    // (a zero block's -0 comes back as 0: the same number)
                    assert!(x == y && (*x == 0.0 || x.to_bits() == y.to_bits()), "type {ty}: {x} v {y}");
                }
                assert!(a.iter().any(|&x| x != 0.0));
            }
        }

        #[test]
        fn fitq2_to_q4_0_roundtrip() {
            let (rows, cols) = (128usize, 256usize);
            let slab = kernels::fitq2::build_test_slab(kernels::fitq2::CODE_FQ3P5, rows, cols, 128, 128, 0x55AA, true);
            let view = kernels::fitq2::Fitq2View::parse(&slab).expect("valid FTQ2 slab");
            let mut ref_f = vec![0f32; rows * cols];
            assert!(kernels::fitq2::fitq2_dequant_group128_f32(&view, 0, &mut ref_f));
            let m = Mat { ty: kernels::TY_FITQ2, rows, cols, data: &slab };
            let q4 = to_q4_0(&m);
            assert_eq!(q4.len(), rows * (cols / 32) * 18);
            let mut got = vec![0f32; rows * cols];
            kernels::ops::dequantize(2, &q4, &mut got);
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in ref_f.iter().zip(&got) {
                dot += x as f64 * y as f64;
                na += x as f64 * x as f64;
                nb += y as f64 * y as f64;
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
            assert!(cos > 0.995, "FITQ2 -> Q4_0 cosine too low: {cos}");
        }
    }
}

#[cfg(not(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux"))))]
mod imp {
    use super::{Ffn, Mat};
    pub fn load(_: &crate::weights::Weights, _: u32, _: &[u32]) {}
    pub fn load_with_dense(_: &crate::weights::Weights, _: &[Mat<'_>], _: u32, _: &[u32], _: Option<(usize, usize)>) {}
    pub fn state() -> (&'static str, String) {
        ("off", "this build has no NPU support".into())
    }
    pub fn close() {}
    pub fn apply(_: &mut [(Mat, &mut [f32])], _: &[f32], _: usize) -> bool {
        false
    }
    pub unsafe fn apply_begin(_: &mut [(Mat, &mut [f32])], _: &[f32], _: usize) -> bool {
        false
    }
    pub unsafe fn apply_begin_groups(_: &mut [(&[f32], &mut [(Mat, &mut [f32])])], _: usize) -> bool {
        false
    }
    pub fn takes(_: &[usize], _: usize) -> bool {
        false
    }
    pub fn arena(_: usize) -> Option<*mut f32> {
        None
    }
    pub fn mix_open(_: usize, _: usize, _: Option<usize>, _: usize, _: usize, _: f32) -> Option<super::MixIo> {
        None
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rec_layer(
        _: [usize; 5],
        _: super::RecSpec,
        _: &[f32],
        _: usize,
        _: usize,
        _: &mut [f32],
        _: &mut [f32],
        _: &mut [f32],
        _: bool,
        _: Option<super::HcArgs>,
    ) -> bool {
        false
    }
    pub fn rec_finish() -> bool {
        false
    }
    pub unsafe fn att_begin(_: &super::AttArgs) -> bool {
        false
    }
    pub unsafe fn att_front_begin(_: &super::AttFrontArgs) -> bool {
        false
    }
    pub fn mix_compute() -> bool {
        false
    }
    pub fn agreed(row: &[f32], cols: usize) -> &[f32] {
        &row[..cols]
    }
    pub fn mix_close() {}
    pub fn stats() -> Option<(f64, u64)> {
        None
    }
    pub fn busy_s() -> Option<f64> {
        None
    }
    pub fn copy_stats() -> Option<(f64, f64, f64, f64)> {
        None
    }
    pub fn up() -> bool {
        false
    }
    pub fn usable() -> bool {
        false
    }
    pub fn hot_asked() -> usize {
        0
    }
    pub fn ffn_ids(_: &[Mat; 3], _: usize) -> Option<[i32; 3]> {
        None
    }
    pub fn hot(_: u32, _: usize) -> Vec<(usize, [i32; 3])> {
        Vec::new()
    }
    pub unsafe fn begin_ffns(_: &[Ffn], _: usize) -> bool {
        false
    }
    pub unsafe fn stage_ffns(_: &[Ffn], _: usize) -> bool {
        false
    }
    pub fn unstage() {}
    pub fn finish() -> bool {
        false
    }
    pub fn load_mats(_: &[Mat<'_>]) {}
    pub fn load_mats_with_hot(_: &[Mat<'_>], _: &[(usize, Vec<u8>, usize, usize)], _: Option<f32>) {}
    pub fn set_geglu() -> bool {
        false
    }
    pub fn set_situ(_: f32, _: f32) -> bool {
        false
    }
    pub fn set_clamped_relu2(_: f32) -> bool {
        false
    }
    pub fn nemo_hot_ids(_: usize, _: usize, _: usize) -> Option<(i32, i32)> {
        None
    }
    pub fn run_ffn2(_: Mat, _: Mat, _: &[f32], _: usize, _: &mut [f32]) -> bool {
        false
    }
    pub unsafe fn apply_begin_ffn2_multi(
        _: Option<(Mat, Mat, *const f32, usize, *mut f32)>,
        _: &[(i32, i32, *const f32, usize, usize, *mut f32)],
    ) -> bool {
        false
    }
}

pub const NEMO_HOT_KEY_BIT: usize = 1usize << 62;

#[inline]
pub fn nemo_hot_key(layer: usize, expert: usize, is_down: bool) -> usize {
    NEMO_HOT_KEY_BIT | (layer << 16) | (expert << 1) | usize::from(is_down)
}

/// Uploads the dense products when TORC_NPU is set (ARM64 Windows/Linux), and, with TORC_NPU_PROFILE, the hot experts of each
/// layer (groups[l] is layer l's EXPERTS record); otherwise does nothing.
pub fn load(w: &crate::weights::Weights, n_layer: u32, groups: &[u32]) {
    imp::load(w, n_layer, groups)
}

/// Uploads explicit dense matrices (e.g. TP=2 sharded weights) plus filtered hot experts in one NPU session.
pub fn load_with_dense(
    w: &crate::weights::Weights,
    dense_mats: &[Mat<'_>],
    n_layer: u32,
    groups: &[u32],
    exp_filter: Option<(usize, usize)>,
) {
    imp::load_with_dense(w, dense_mats, n_layer, groups, exp_filter)
}

/// Uploads an explicit slice of dense matrices (e.g. TP=2 sharded FITQ2 slabs) onto the Hexagon NPU.
pub fn load_mats(mats: &[Mat<'_>]) {
    imp::load_mats(mats)
}

/// Uploads dense matrices plus optional `Q4_0` hot sharded experts onto the Hexagon NPU and enables `clamped_relu2` fusion.
pub fn load_mats_with_hot(
    mats: &[Mat<'_>],
    hot_q4: &[(usize, Vec<u8>, usize, usize)],
    relu2_clamp: Option<f32>,
) {
    imp::load_mats_with_hot(mats, hot_q4, relu2_clamp)
}

pub fn set_clamped_relu2(limit: f32) -> bool {
    imp::set_clamped_relu2(limit)
}

pub fn nemo_hot_ids(layer: usize, expert: usize, n: usize) -> Option<(i32, i32)> {
    imp::nemo_hot_ids(layer, expert, n)
}

pub fn run_ffn2(up: Mat, down: Mat, x: &[f32], n: usize, y: &mut [f32]) -> bool {
    imp::run_ffn2(up, down, x, n, y)
}

/// Launches optional fused 2-matrix `shexp` plus `0..K` hot sharded experts in one async Hexagon HTP graph.
///
/// # Safety
/// Every output pointer must remain valid and untouched until [`finish`] returns.
pub unsafe fn apply_begin_ffn2_multi(
    dense_shexp: Option<(Mat, Mat, *const f32, usize, *mut f32)>,
    hot_exps: &[(i32, i32, *const f32, usize, usize, *mut f32)],
) -> bool {
    unsafe { imp::apply_begin_ffn2_multi(dense_shexp, hot_exps) }
}

/// The products y_j = W_j x over n f32 rows x (n x cols, with y_j[t * rows_j + r], as in apply_group_multi), on the
/// NPU, when the tier is up, n is at least its min_tokens and every W_j was uploaded. Returns false, having written
/// nothing, otherwise, and the caller then runs its CPU path.
pub fn apply(jobs: &mut [(Mat, &mut [f32])], x: &[f32], n: usize) -> bool {
    imp::apply(jobs, x, n)
}

/// Asynchronous version of [`apply`]: starts `jobs` on the NPU so the CPU can overlap work until [`finish`].
///
/// # Safety
/// Every output slice `y` in `jobs` must stay valid and untouched until [`finish`] returns.
pub unsafe fn apply_begin(jobs: &mut [(Mat, &mut [f32])], x: &[f32], n: usize) -> bool {
    // SAFETY: caller's contract.
    unsafe { imp::apply_begin(jobs, x, n) }
}

/// Asynchronous multi-group NPU dispatch: submits multiple `(x, jobs)` groups in one graph until [`finish`].
///
/// # Safety
/// Every output slice `y` in every group must stay valid and untouched until [`finish`] returns.
pub unsafe fn apply_begin_groups(groups: &mut [(&[f32], &mut [(Mat, &mut [f32])])], n: usize) -> bool {
    // SAFETY: caller's contract.
    unsafe { imp::apply_begin_groups(groups, n) }
}

/// Whether this machine's NPU gets the Snapdragon X2 Elite's settings (kernels::ggml::x2; TORC_NPU_X2).
#[cfg(all(target_arch = "aarch64", any(windows, target_os = "linux")))]
pub fn x2() -> bool {
    kernels::ggml::x2()
}
#[cfg(not(all(target_arch = "aarch64", any(windows, target_os = "linux"))))]
pub fn x2() -> bool {
    false
}

/// Memory the engine and the layer graphs both use in place (kernels::npu's arena), handed out row block by row block
/// ([`Arena::rows`]). One at a time: a second model's blocks copy as before.
pub struct Arena {
    at: *mut u8,
    left: usize,
}

static ARENA_TAKEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The bytes rows of n elements take in an Arena.
pub fn arena_bytes<T>(n: usize) -> usize {
    (n * size_of::<T>()).next_multiple_of(128)
}

/// TORC_NPU_SHARE (`0` off, `1` on; by default on where x2()): `bytes` of memory shared with the NPU, or None. Grown in
/// steps of 64 MiB, since each time it moves.
pub fn arena(bytes: usize) -> Option<Arena> {
    use std::sync::atomic::Ordering::Relaxed;
    let on = match crate::switches::get("TORC_NPU_SHARE") {
        Some(v) => v != "0",
        None => x2(),
    };
    if !on || !usable() || ARENA_TAKEN.swap(true, Relaxed) {
        return None;
    }
    // (made before the call, so that a refusal gives the turn back)
    let mut a = Arena { at: std::ptr::null_mut(), left: 0 };
    let bytes = bytes.next_multiple_of(64 << 20);
    a.at = imp::arena(bytes)?.cast();
    a.left = bytes;
    Some(a)
}

impl Drop for Arena {
    fn drop(&mut self) {
        ARENA_TAKEN.store(false, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Arena {
    /// The next n elements of it. They hold what was left there. Use them only while the Arena lives.
    pub fn rows<T: Copy + Default>(&mut self, n: usize) -> Rows<T> {
        let b = arena_bytes::<T>(n);
        assert!(b <= self.left, "the shared memory is smaller than what is asked of it");
        let r = Rows { own: Vec::new(), at: self.at.cast(), len: n, cap: n };
        // SAFETY: inside the arena, by the check above
        self.at = unsafe { self.at.add(b) };
        self.left -= b;
        r
    }
}

/// Numbers in memory of their own or in an [`Arena`].
pub struct Rows<T> {
    own: Vec<T>,
    at: *mut T,
    len: usize,
    cap: usize,
}

impl<T: Copy + Default> Rows<T> {
    /// n zeros in memory of their own.
    pub fn own(n: usize) -> Rows<T> {
        let mut own = vec![T::default(); n];
        Rows { at: own.as_mut_ptr(), own, len: n, cap: n }
    }

    /// The n elements at `at`, another's.
    ///
    /// # Safety
    /// They stay valid, and are used through this only, for as long as it lives.
    pub unsafe fn of(at: *mut T, n: usize) -> Rows<T> {
        Rows { own: Vec::new(), at, len: n, cap: n }
    }

    /// Sets the length: what was there stays, and in memory of their own the rest is zero.
    pub fn resize(&mut self, n: usize) {
        if n > self.cap {
            let mut v = self.to_vec();
            v.resize(n, T::default());
            *self = Rows { at: v.as_mut_ptr(), own: v, len: n, cap: n };
        }
        self.len = n;
    }

    /// Moves them to memory of their own, if they are not there.
    pub fn detach(&mut self) {
        if self.own.is_empty() {
            let mut own = self.to_vec();
            *self = Rows { at: own.as_mut_ptr(), own, len: self.len, cap: self.len };
        }
    }
}

impl<T> std::ops::Deref for Rows<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: len elements at `at`, its own or valid by the contracts of `of` and Arena::rows
        unsafe { std::slice::from_raw_parts(self.at, self.len) }
    }
}

impl<T> std::ops::DerefMut for Rows<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as deref, and &mut self is the only use of them
        unsafe { std::slice::from_raw_parts_mut(self.at, self.len) }
    }
}

/// A mixer graph's tensors at their host addresses: the input to fill (n x cols) and, after mix_compute, g (n x cols)
/// and inj (n rows, inj_stride values apart, each with the inject's rows first; null without one), read in place until
/// mix_close.
#[derive(Clone, Copy)]
pub struct MixIo {
    pub x: *mut f32,
    pub g: *const f32,
    pub inj: *const f32,
    pub inj_stride: usize,
}

/// Opens a hyper-connection mixer on the NPU as one graph over the matrices mapped at these addresses (down, up and
/// an optional inject): g = up silu(inv down x) and inj = inject x, with x written and g read at the NPU's own
/// tensors, so nothing is copied in or out. None when the tier is not up, n is under its min_tokens, a matrix was not
/// uploaded or the graph cannot be made: the caller then uses apply or the CPU.
///
/// # Safety
/// The pointers are valid only until mix_close; the caller writes all n x cols of x before mix_compute, reads g and
/// inj only after it returned true, and calls mix_close before any other use of the tier.
pub unsafe fn mix_open(down: usize, up: usize, inj: Option<usize>, cols: usize, n: usize, inv: f32) -> Option<MixIo> {
    imp::mix_open(down, up, inj, cols, n, inv)
}

/// Computes the open mixer graph and waits for it; false when it could not be run.
pub fn mix_compute() -> bool {
    imp::mix_compute()
}

/// A row's first cols values, from a tile that another copy of it agrees with (kernels::npu::agreed).
pub fn agreed(row: &[f32], cols: usize) -> &[f32] {
    imp::agreed(row, cols)
}

/// Ends the open mixer graph, if any.
pub fn mix_close() {
    imp::mix_close()
}

/// A DeltaNet layer's shape and small tables, for rec_layer: the convolution's taps as the file holds them
/// ([channel][tap]), the dt bias and a per value head, and the gated norm's ds weights.
#[derive(Clone, Copy)]
pub struct RecSpec {
    pub conv_w: *const f32,
    pub dt: *const f32,
    pub a: *const f32,
    pub norm: *const f32,
    pub taps: usize,
    pub channels: usize,
    pub ds: usize,
    pub nk: usize,
    pub nv: usize,
    pub eps: f32,
    /// the CPU's q|k|v product, for the NPU's to be checked with
    #[cfg(all(any(target_arch = "aarch64", target_arch = "x86_64"), any(windows, target_os = "linux")))]
    pub cpu: Option<kernels::npu::CpuMul>,
}

/// Whether the overlap is this run's default: Qwen4 with the NPU, unless TORC_NPU_PIPE=0 turns it off or
/// TORC_NPU_LAYER names the parts itself. Whole layers go to the NPU as one graph each and a prompt block's two halves
/// overlap, the NPU on one half's layer while the CPU runs the other half's experts, with no hot experts on the NPU
/// (they would take its time from the layer graphs). Changes output, as the NPU tier does. Flash Next (512 experts a
/// layer, the same architecture) keeps it off, and TORC_NPU_PIPE=1 turns it on. Asked for only once the model is known
/// (tune::set_arch, set_experts).
pub fn overlap_default() -> bool {
    static D: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        crate::switches::on("TORC_NPU")
            && crate::tune::arch() == "qwen4exp"
            && !crate::switches::given("TORC_NPU_LAYER")
            && if crate::switches::given("TORC_NPU_PIPE") {
                crate::switches::on("TORC_NPU_PIPE")
            } else {
                crate::tune::experts() <= 256
            }
    });
    *D
}

/// Whether a prompt block's two halves overlap: by default (overlap_default), or TORC_NPU_PIPE=1 with
/// TORC_NPU_LAYER=rec.
pub fn overlap() -> bool {
    static P: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| overlap_default() || crate::switches::on("TORC_NPU_PIPE"));
    *P && layer_on("rec")
}

/// Which parts of a layer run on the NPU as one graph (TORC_NPU_LAYER, a comma list; "rec" = DeltaNet): the overlap's
/// parts when that is the default, else none. Changes output (the NPU's arithmetic), so a prompt's bits differ from
/// the CPU path's; checked by KL.
pub fn layer_on(kind: &str) -> bool {
    static L: std::sync::LazyLock<Vec<String>> = std::sync::LazyLock::new(|| {
        let own = overlap_default().then(|| "rec,hcl,moe,ix,att".to_string());
        own.or_else(|| crate::switches::get("TORC_NPU_LAYER"))
            .map_or(Vec::new(), |v| v.split(',').map(|s| s.trim().to_string()).collect())
    });
    L.iter().any(|s| s == kind || s == "all")
}

/// One DeltaNet layer for n rows of x (n x cols): y (n x ssm_out's rows) gets its output; conv ([taps - 1][channels])
/// and ssm ([nv][ds][ds], f32) are read and replaced by their values after the block. mats are the mapped addresses of
/// the q|k|v, z, beta, alpha and ssm_out matrices. False, with nothing written, when the NPU does not run it.
///
/// # Safety
/// y holds n x ssm_out's rows; the tables in s live as long as the model.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rec_layer(
    mats: [usize; 5],
    s: RecSpec,
    x: &[f32],
    cols: usize,
    n: usize,
    y: &mut [f32],
    conv: &mut [f32],
    ssm: &mut [f32],
) -> bool {
    // SAFETY: passed on
    unsafe { imp::rec_layer(mats, s, x, cols, n, y, conv, ssm, false, None) }
}

/// As rec_layer, but only started (TORC_NPU_PIPE): the NPU runs the layer while this thread carries on, and
/// rec_finish waits for it and writes y, conv and ssm. Until then the NPU takes no other work (its other calls say no,
/// so their callers use the CPU). False, with nothing started, when the NPU does not take it.
///
/// # Safety
/// As rec_layer, and y, conv and ssm stay valid and untouched until rec_finish returns.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rec_begin(
    mats: [usize; 5],
    s: RecSpec,
    x: &[f32],
    cols: usize,
    n: usize,
    y: &mut [f32],
    conv: &mut [f32],
    ssm: &mut [f32],
) -> bool {
    // SAFETY: passed on
    unsafe { imp::rec_layer(mats, s, x, cols, n, y, conv, ssm, true, None) }
}

/// The layer's mixes for hcl_begin: each mixer's down, up and inject matrices (mapped addresses) and norm weights
/// ([stream][d_model]), and where the streams (n x hc x dm, read and written), the experts' mix (n x dm) and its
/// inject product (n x hc) are.
#[derive(Clone, Copy)]
pub struct HcArgs {
    pub m0: [usize; 3],
    pub m1: [usize; 3],
    pub norm0: *const f32,
    pub norm1: *const f32,
    pub dm: usize,
    pub hc: usize,
    pub res: *mut f32,
    /// where the streams come out in the shared memory (arena); null for back into res
    pub res_out: *mut f32,
    pub mixed1: *mut f32,
    pub inj1: *mut f32,
    /// the router's and the shared expert's matrices (mapped addresses; 0 for none) and where their outputs go
    pub router: usize,
    pub logits: *mut f32,
    pub shared: [usize; 3],
    pub shared_y: *mut f32,
}

/// TORC_NPU_LAYER=hcl: as rec_begin, but the graph also holds the layer's two mixes: the streams go in, and the
/// streams after the mixer's part, the experts' mix and its inject product come out (at rec_finish). x and y are not
/// used (pass empty slices).
///
/// # Safety
/// As rec_begin; hc's buffers hold n rows each and stay valid and untouched until rec_finish returns; its norms live
/// as long as the model.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hcl_begin(mats: [usize; 5], s: RecSpec, hc: HcArgs, n: usize, conv: &mut [f32], ssm: &mut [f32]) -> bool {
    // SAFETY: passed on (x and y unused when the mixes are in the graph)
    unsafe { imp::rec_layer(mats, s, &[], hc.dm, n, &mut [], conv, ssm, true, Some(hc)) }
}

/// TORC_NPU_LAYER=att: an attention layer's back half for one block (kernels::npu att.rs): attention over cells
/// 0..span with the mask, the output gate, attn_output (o), the combine into the streams, the experts' mixer (m1) and,
/// when given (non-zero), the router and the shared expert. Matrices by mapped address. The block's buffers: res (n x
/// hc x dm, in and out), inj0 (n x hc), q (n x nh x hd), gate (n x nh hd), kf / vf (span x nkv x hd, f16 bits), mask
/// (n x span, f16 bits), mixed1 (n x dm), inj1 (n x hc), logits (n x experts), shared_y (n x dm).
#[derive(Clone, Copy)]
pub struct AttArgs {
    pub o: usize,
    pub m1: [usize; 3],
    pub norm1: *const f32,
    pub router: usize,
    pub shared: [usize; 3],
    pub hd: usize,
    pub nh: usize,
    pub nkv: usize,
    pub dm: usize,
    pub hc: usize,
    pub eps: f32,
    pub n: usize,
    pub span: usize,
    pub res: *mut f32,
    /// as HcArgs'
    pub res_out: *mut f32,
    pub inj0: *const f32,
    pub q: *const f32,
    pub gate: *const f32,
    pub kf: *const u16,
    pub vf: *const u16,
    pub mask: *const u16,
    pub mixed1: *mut f32,
    pub inj1: *mut f32,
    pub logits: *mut f32,
    pub shared_y: *mut f32,
}

/// Starts AttArgs' graph (see there); rec_finish waits for it and writes the outputs. False, with nothing started,
/// when the NPU does not take it.
///
/// # Safety
/// Every buffer in a holds its rows (AttArgs) and the outputs and res stay valid and untouched until rec_finish
/// returns; norm1 lives as long as the model.
pub unsafe fn att_begin(a: &AttArgs) -> bool {
    // SAFETY: passed on
    unsafe { imp::att_begin(a) }
}

/// Fused attention-layer front half (`m0` mixer + `attn_q`/`attn_k`/`attn_v` in one NPU graph).
#[derive(Clone, Copy)]
pub struct AttFrontArgs {
    pub m0: [usize; 3],
    pub norm0: *const f32,
    pub q: usize,
    pub k: usize,
    pub v: usize,
    pub dm: usize,
    pub hc: usize,
    pub eps: f32,
    pub n: usize,
    pub res: *const f32,
    pub mixed0: *mut f32,
    pub inj0: *mut f32,
    pub q_out: *mut f32,
    pub k_out: *mut f32,
    pub v_out: *mut f32,
}

/// Starts `AttFrontArgs`' fused graph; `rec_finish` collects `mixed0`, `inj0`, `q_out`, `k_out`, and `v_out`.
///
/// # Safety
/// Every buffer in `a` holds its rows and outputs remain valid until `rec_finish` returns.
pub unsafe fn att_front_begin(a: &AttFrontArgs) -> bool {
    // SAFETY: passed on
    unsafe { imp::att_front_begin(a) }
}

/// Waits for the layer rec_begin started and writes its outputs; false when none was in flight or it did not run
/// (then nothing was written).
pub fn rec_finish() -> bool {
    imp::rec_finish()
}

/// Whether apply would take a block of n tokens for the matrices mapped at these addresses: the tier is up, n is at
/// least its min_tokens and each was uploaded.
pub fn takes(at: &[usize], n: usize) -> bool {
    imp::takes(at, n)
}

/// The NPU ids of an expert held as resident tensors (the shared expert), for a block of n tokens; None unless the tier
/// is up, n >= min_tokens and all three were uploaded.
pub fn ffn_ids(m: &[Mat; 3], n: usize) -> Option<[i32; 3]> {
    imp::ffn_ids(m, n)
}

/// The hot experts a layer the NPU tier was asked for at load (TORC_NPU_HOT, the tune file or the model's default;
/// 0 when there was no usage file to take them from, 1 on a dense model), whatever the upload then managed.
pub fn hot_asked() -> usize {
    imp::hot_asked()
}

/// Layer `layer`'s hot experts (in increasing id, with their NPU ids) for a block of n tokens: empty unless the tier is
/// up with hot experts and n >= min_tokens.
pub fn hot(layer: u32, n: usize) -> Vec<(usize, [i32; 3])> {
    imp::hot(layer, n)
}

/// Starts the experts f in one graph (SwiGLU in f32 on the NPU), each over its own rows; their outputs are written when
/// [`finish`] returns. Returns false if nothing was started.
///
/// # Safety
/// Each x holds n x cols floats until this returns (they are copied in). Each y holds n x rows-of-down floats and must
/// stay valid, and untouched by anything else, until finish returns. After a true return the caller must call finish.
pub unsafe fn begin_ffns(f: &[Ffn], cols: usize) -> bool {
    // SAFETY: within this function's contract (its # Safety section above)
    unsafe { imp::begin_ffns(f, cols) }
}

/// TORC_NPU_LAYER=hot: stages hot experts' groups (as begin_ffns takes them) for the next layer graph (rec_begin /
/// att_begin), which computes them with its layer and writes their outputs at rec_finish. False when the tier is not
/// up or a group's experts are not on the NPU; then nothing is staged.
///
/// # Safety
/// Each group's x holds n x cols floats and y n x d_model floats, valid and untouched until rec_finish returns. Call
/// unstage after a begin that may not have taken them.
pub unsafe fn stage_ffns(f: &[Ffn], cols: usize) -> bool {
    // SAFETY: passed on
    unsafe { imp::stage_ffns(f, cols) }
}

/// Drops groups stage_ffns staged that no begin took.
pub fn unstage() {
    imp::unstage()
}

/// Waits for the work [`begin_ffns`] started and writes its outputs; returns false if it failed.
pub fn finish() -> bool {
    imp::finish()
}

/// A graph [`start_ffns`] started, or a layer's ([`layer_started`]), waited for when this is dropped: an error between
/// the start and the end then neither leaves the NPU busy for the rest of the process nor frees the outputs while they
/// are still to be written.
#[must_use = "dropped at once, it waits for the graph at once"]
pub struct Started(Option<fn() -> bool>);

impl Started {
    /// [`finish`] (a layer's: [`rec_finish`]), once: waits for the graph and writes its outputs; false if it failed.
    pub fn finish(mut self) -> bool {
        self.0.take().is_some_and(|end| end())
    }
}

impl Drop for Started {
    fn drop(&mut self) {
        if let Some(end) = self.0.take() {
            end();
        }
    }
}

/// [`begin_ffns`] with its finish in the caller's hands. None if nothing was started.
///
/// # Safety
/// As begin_ffns; and the outputs must outlive what is returned, so make them first.
pub unsafe fn start_ffns(f: &[Ffn], cols: usize) -> Option<Started> {
    // SAFETY: within this function's contract, and Started finishes on every path
    unsafe { begin_ffns(f, cols) }.then(|| Started(Some(finish)))
}

/// The layer graph that rec_begin, hcl_begin or att_begin has just started (it returned true), with its [`rec_finish`]
/// in the caller's hands. The buffers it writes must outlive what is returned, so make them first.
pub fn layer_started() -> Started {
    Started(Some(rec_finish))
}

static GEGLU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// gemma4: the feed-forwards the NPU runs (in begin_ffns: hot experts, and a model's own) use GEGLU, with its tanh
/// GELU, instead of SwiGLU for the whole run. Returns false, keeping SwiGLU, when the tier is down or the NPU cannot do
/// it.
pub fn set_geglu() -> bool {
    let ok = imp::set_geglu();
    GEGLU.store(ok, std::sync::atomic::Ordering::Relaxed);
    ok
}

/// Inkling: the feed-forwards the NPU runs use SITU with these constants for the whole run. Returns false, keeping
/// SwiGLU, when the tier is down or the NPU cannot do it (then no expert of Inkling's may go there).
pub fn set_situ(beta: f32, lb: f32) -> bool {
    imp::set_situ(beta, lb)
}

/// Whether [`set_geglu`] took effect.
pub fn geglu() -> bool {
    GEGLU.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the tier is up (loaded, with its dense products uploaded).
pub fn up() -> bool {
    imp::up()
}

/// Closes the tier's session for good, once the graph in hand has ended (stop.rs: the program is ending). Whatever asks
/// for the tier after that waits for ever. The session of Gemma's whole-NPU engine is not the tier's and stays open.
pub fn close() {
    imp::close()
}

/// Set once Gemma's whole-NPU engine (TORC_NPU=pure) has its own session open; a model that cannot open it does not
/// load.
pub static PURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The tier as /health gives it: "on", "off" or "failed" (it was asked for and did not come up, or has stopped since),
/// and why it is not on. Never waits for the NPU.
pub fn state() -> (&'static str, String) {
    if PURE.load(std::sync::atomic::Ordering::Relaxed) { ("on", String::new()) } else { imp::state() }
}

/// Whether the tier is up and its session still usable: a call into the NPU that threw at run time, or an NPU that
/// stopped answering, stops it for good (the CPU does the work from then on).
pub fn usable() -> bool {
    imp::usable()
}

/// The end of a pass's error after the NPU's part of it failed: what happens to the passes after it.
pub fn after_fail() -> &'static str {
    if usable() {
        "; the NPU is tried again on the next pass"
    } else {
        "; the CPU does the NPU's work from the next pass"
    }
}

/// (seconds waited for the NPU, graphs run), when the tier is up.
pub fn stats() -> Option<(f64, u64)> {
    imp::stats()
}

/// About the NPU's busy time on graphs so far, in seconds, when the tier is up (the helper thread's waits).
pub fn busy_s() -> Option<f64> {
    imp::busy_s()
}

/// (seconds building graphs, copying inputs in, copying outputs out), when the tier is up.
pub fn copy_stats() -> Option<(f64, f64, f64, f64)> {
    imp::copy_stats()
}

/// Expert use, counted by moe_tokens for the hot set. TORC_NPU_PROFILE_OUT=file writes the counts at exit
/// ([`write_profile`]) as a usage file with an all-zero model id (EXPERT-CACHE.md). TORC_ROUTES=file writes every
/// call's routes (u32 layer, u32 n, u32 k, then n x k u16 expert ids), for coverage studies. Neither changes any
/// product.
struct Use {
    /// [layer][expert], grown as layers appear
    counts: Vec<Vec<u32>>,
    /// the tokens counted, at the first layer this machine records (0 on one machine, its first layer on a
    /// pipeline's worker)
    tokens: u64,
    first: u32,
    routes: Vec<u8>,
}

static USE: std::sync::Mutex<Use> =
    std::sync::Mutex::new(Use { counts: Vec::new(), tokens: 0, first: u32::MAX, routes: Vec::new() });

fn counting() -> (bool, bool) {
    static ON: std::sync::LazyLock<(bool, bool)> = std::sync::LazyLock::new(|| {
        (crate::switches::given("TORC_NPU_PROFILE_OUT"), crate::switches::given("TORC_ROUTES"))
    });
    *ON
}

/// Counts one block's routes (each token's experts, from moe_tokens) when counting is on.
pub fn record(layer: u32, routes: &[Vec<(usize, f32)>]) {
    let (cnt, rts) = counting();
    let cnt = cnt || OWN_COUNT.load(std::sync::atomic::Ordering::Relaxed);
    if !cnt && !rts {
        return;
    }
    let mut u = USE.lock().unwrap();
    if cnt {
        let l = layer as usize;
        if u.counts.len() <= l {
            u.counts.resize(l + 1, Vec::new());
        }
        for r in routes {
            for &(e, _) in r {
                if u.counts[l].len() <= e {
                    u.counts[l].resize(e + 1, 0);
                }
                u.counts[l][e] += 1;
            }
        }
        if u.first == u32::MAX {
            u.first = layer;
        }
        if layer == u.first {
            u.tokens += routes.len() as u64;
        }
    }
    if rts {
        let k = routes.first().map_or(0, |r| r.len());
        for v in [layer, routes.len() as u32, k as u32] {
            u.routes.extend(v.to_le_bytes());
        }
        for r in routes {
            for &(e, _) in r {
                u.routes.extend((e as u16).to_le_bytes());
            }
        }
    }
}

/// own_usage(true), set by torc-server and by a pipeline's worker (torc-run serve-pipe): this machine's usage file is
/// then the hot experts' profile when none is named, and load() switches OWN_COUNT on for a model with no expert cache,
/// whose routes nothing else would count (with a cache, the cache keeps the usage file itself). On two machines each
/// counts and takes the hot experts of its own layers (load builds only those).
static OWN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static OWN_COUNT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See OWN. Call it before the model is loaded.
pub fn own_usage(on: bool) {
    OWN.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Adds the routes counted since the last call to this machine's usage file for the model (ecache.rs), so the next
/// load can choose its hot experts from it. A server calls it after each reply. Does nothing unless load() switched
/// the count on, and leaves the counts alone when TORC_NPU_PROFILE_OUT wants them at exit.
pub fn usage_flush(w: &crate::weights::Weights, n_layer: u32, n_expert: u32) {
    if !OWN_COUNT.load(std::sync::atomic::Ordering::Relaxed) || counting().0 {
        return;
    }
    let model = &w.file.header.model_id;
    let Some(path) = crate::ecache::usage_path(model) else { return };
    let mut u = USE.lock().unwrap();
    if u.tokens == 0 {
        return;
    }
    let (nl, ne) = (n_layer as usize, n_expert as usize);
    let mut total =
        crate::ecache::usage_read(&path, Some(model), n_layer, n_expert).unwrap_or_else(|_| vec![0; nl * ne]);
    if total.len() != nl * ne {
        total = vec![0; nl * ne];
    }
    for l in 0..nl {
        for e in 0..ne {
            total[l * ne + e] += u.counts.get(l).and_then(|c| c.get(e)).copied().unwrap_or(0) as u64;
        }
    }
    if crate::ecache::usage_write(&path, model, n_layer, n_expert, &total).is_ok() {
        u.counts.clear();
        u.tokens = 0;
    }
}

/// Writes the counts for layers 0..n_layer (TORC_NPU_PROFILE_OUT) and the routes (TORC_ROUTES), if they were asked for.
pub fn write_profile(n_layer: u32, n_expert: u32) {
    let u = USE.lock().unwrap();
    if let Some(p) = crate::switches::get("TORC_NPU_PROFILE_OUT") {
        let mut c = Vec::with_capacity(n_layer as usize * n_expert as usize);
        for l in 0..n_layer as usize {
            for e in 0..n_expert as usize {
                c.push(u.counts.get(l).and_then(|c| c.get(e)).copied().unwrap_or(0) as u64);
            }
        }
        match crate::ecache::usage_write(std::path::Path::new(&p), &[0; 32], n_layer, n_expert, &c) {
            Ok(()) => eprintln!("profile: {} tokens of expert use -> {}", u.tokens, p),
            Err(e) => eprintln!("profile: {p}: {e}"),
        }
    }
    if let Some(p) = crate::switches::get("TORC_ROUTES")
        && let Err(e) = std::fs::write(&p, &u.routes)
    {
        eprintln!("routes: {p}: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::Started;
    use std::cell::Cell;

    thread_local! {
        static ENDS: Cell<u32> = const { Cell::new(0) };
    }

    fn end() -> bool {
        ENDS.set(ENDS.get() + 1);
        true
    }

    #[test]
    fn a_started_graph_is_finished_once_on_every_path() {
        // the end reached
        assert!(Started(Some(end)).finish());
        assert_eq!(ENDS.get(), 1);
        // an error on the way there
        let pass = |fails: bool| -> Result<bool, ()> {
            let g = Started(Some(end));
            if fails {
                Err(())?;
            }
            Ok(g.finish())
        };
        assert_eq!((pass(true), ENDS.get()), (Err(()), 2));
        assert_eq!((pass(false), ENDS.get()), (Ok(true), 3));
        // and with nothing started there is nothing to finish
        drop(None::<Started>);
        assert_eq!(ENDS.get(), 3);
    }
}
