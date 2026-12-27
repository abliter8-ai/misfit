//! nemochonk.rs - NemoChonk-Nano 95B A7B (`general.architecture = "nemochonk"`).
//!
//! Architecture summary:
//! - 3-stream static hyper-connections (`hc_attn_{read,write,mix}`, `hc_ffn_{read,write,mix}`, `hc_moe_read`, `hc_head_read`)
//! - 32 rank-3 Householder Gated Delta Product (GDP) layers (`head_kv == 0`):
//!   `q/k/v` (16896 ch) -> causal conv1d(k=4) -> SiLU -> L2-norm(q,k) -> 3 Householder DeltaNet updates per token
//!   on rectangular state `S[24, 64, 128]` (32 KiB/head, L1-resident) -> `SiLU(wg @ x)` gate -> per-head RMS norm -> `wo`
//! - 8 NoPE MQA attention layers (`head_kv == 1`, `n_head=16`, `head_dim=256`, scale `1/16`) with Lightning Indexer (`top_k=2048`)
//! - 4 dense clamped-ReLU^2 FFN layers (`[0, 1, 38, 39]`), 28 latent-space MoE layers (`512` experts, `10` active, `1` shared,
//!   `latent=768`, `d_ff_exp=4096`, `up`+`down` only, `clamped_relu2(16.0)`), 8 token-mixer-only layers
//! - Native `sm125` MTP head (`blk.40.*`, when `nextn_predict_layers == 1`) + DFlash2 capture (`[1, 11, 20, 30, 40]`)
//! - Direct `TY_FITQ2` NEON `i8mm`/`dotprod` execution, Hexagon NPU dense offload, and 2-box USB4 pipeline support.

use crate::attn::{KvCache, KvFmt, quant8};
use crate::fattn::{Fattn, Sel, ix8_dots};
use crate::moe::{Mat, apply_group_multi, prepare_fitq2_a8_from_f32};
use crate::ops::{rms_norm, rms_norm_inplace, sigmoid};
use crate::pool::SyncPtr;
use crate::weights::{TensorRef, Weights};
use format::meta::Meta;
use format::{BlockKind, Result, err};
use kernels::{Q8, QK, ops as kops};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum tokens per forward block.
pub const BLOCK_MAX: usize = 2048;

/// Phase profiler counters (nanoseconds) for `TORC_PROF=1`.
pub const PHASES: [&str; 8] = [
    "embed+hc+head",
    "gdp_proj",
    "gdp_conv+rec",
    "mqa_proj",
    "mqa_attn+idx",
    "dense_ffn",
    "moe_router+lat+sh",
    "moe_experts",
];
pub static PROF: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub static MM_CPU_FB_CALLS: AtomicU64 = AtomicU64::new(0);
pub static MM_CPU_FB_NS: AtomicU64 = AtomicU64::new(0);

#[inline]
fn prof_add(idx: usize, t0: std::time::Instant) {
    PROF[idx].fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

fn each(n: usize, f: &(dyn Fn(usize) + Sync)) {
    if n < 2 || crate::pool::in_job() {
        for i in 0..n {
            f(i);
        }
    } else {
        crate::pool::par_for(n, f);
    }
}

#[derive(Clone, Debug)]
pub struct NemoHp {
    pub n_layer_all: usize,
    pub n_nextn: usize,
    pub n_layer: usize,
    pub d_model: usize,
    pub n_vocab: usize,
    pub n_stream: usize,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub n_head: usize,
    pub head_kv: Vec<usize>,
    pub head_dim: usize,
    pub idx_n_head: usize,
    pub idx_head_dim: usize,
    pub idx_top_k: usize,
    pub ssm_n_group: usize,
    pub ssm_d_state: usize,
    pub ssm_d_inner: usize,
    pub ssm_v_dim: usize,
    pub ssm_d_conv: usize,
    pub ssm_r: usize,
    pub ssm_decay_min: f32,
    pub ff_len: Vec<usize>,
    pub ff_exp_len: Vec<usize>,
    pub n_expert: usize,
    pub n_used: usize,
    pub moe_latent: usize,
    pub w_scale: f32,
    pub w_norm: bool,
    pub bias_on_logits: bool,
    pub relu_clamp: f32,
}

impl NemoHp {
    pub fn from_meta(metadata: &[u8]) -> Result<NemoHp> {
        let m = Meta::parse(metadata)?;
        let arch = m.str("general.architecture").unwrap_or("");
        if arch != "nemochonk" {
            return err(format!("not a nemochonk file ({arch})"));
        }
        let missing = |k: &str| format::Error(format!("missing {arch}.{k}"));
        let need = |k: &str| m.arch_u32(k).map(|v| v as usize).ok_or_else(|| missing(k));
        let needf = |k: &str| m.arch_f32(k).ok_or_else(|| missing(k));
        let n_layer_all = need("block_count")?;
        let n_nextn = m.arch_u32("nextn_predict_layers").unwrap_or(0) as usize;
        if n_nextn > 1 || n_layer_all <= n_nextn {
            return err(format!("nemochonk: invalid block_count={n_layer_all} nextn={n_nextn}"));
        }
        let n_layer = n_layer_all - n_nextn;
        let arr_or_val = |k: &str| -> Result<Vec<usize>> {
            if let Some(v) = m.ints(&m.arch_key(k)) {
                if v.len() == n_layer_all {
                    return Ok(v.into_iter().map(|x| x.max(0) as usize).collect());
                }
            }
            if let Some(v) = m.arch_u32(k) {
                return Ok(vec![v as usize; n_layer_all]);
            }
            Err(missing(k))
        };
        let d_model = need("embedding_length")?;
        let n_vocab = need("vocab_size")?;
        let n_stream = need("hyper_connection.count")?;
        let rms_eps = needf("attention.layer_norm_rms_epsilon")?;
        let ln_eps = needf("attention.layer_norm_epsilon")?;
        let n_head = need("attention.head_count")?;
        let head_kv = arr_or_val("attention.head_count_kv")?;
        let head_dim = need("attention.key_length")?;
        let idx_n_head = need("attention.indexer.head_count")?;
        let idx_head_dim = need("attention.indexer.key_length")?;
        let idx_top_k = need("attention.indexer.top_k")?;
        let ssm_n_group = need("ssm.group_count")?;
        let ssm_d_state = need("ssm.state_size")?;
        let ssm_d_inner = need("ssm.inner_size")?;
        let ssm_d_conv = need("ssm.conv_kernel")?;
        let ssm_decay_min = m.arch_f32("ssm.decay_min").unwrap_or(0.0);
        let ff_len = arr_or_val("feed_forward_length")?;
        let ff_exp_len = arr_or_val("expert_feed_forward_length")?;
        let n_expert = need("expert_count")?;
        let n_used = need("expert_used_count")?;
        let moe_latent = need("moe_latent_size")?;
        let w_scale = m.arch_f32("expert_weights_scale").unwrap_or(1.0);
        let w_norm = matches!(m.get(&m.arch_key("expert_weights_norm")), Some(format::meta::Value::Bool(true)));
        let bias_space = m.str(&m.arch_key("router_bias_space")).unwrap_or("score");
        let bias_on_logits = bias_space == "logit";
        if n_stream != 3 || ssm_d_conv != 4 || ssm_d_state != 128 || ssm_d_inner != 64 * ssm_n_group {
            return err("nemochonk: unsupported stream/SSM geometry");
        }
        Ok(NemoHp {
            n_layer_all,
            n_nextn,
            n_layer,
            d_model,
            n_vocab,
            n_stream,
            rms_eps,
            ln_eps,
            n_head,
            head_kv,
            head_dim,
            idx_n_head,
            idx_head_dim,
            idx_top_k,
            ssm_n_group,
            ssm_d_state,
            ssm_d_inner,
            ssm_v_dim: ssm_d_inner / ssm_n_group,
            ssm_d_conv,
            ssm_r: 3,
            ssm_decay_min,
            ff_len,
            ff_exp_len,
            n_expert,
            n_used,
            moe_latent,
            w_scale,
            w_norm,
            bias_on_logits,
            relu_clamp: 16.0,
        })
    }

    pub fn is_recr(&self, l: usize) -> bool {
        self.head_kv[l] == 0
    }

    pub fn conv_channels(&self) -> usize {
        self.ssm_n_group * (self.ssm_d_state + self.ssm_r * (self.ssm_d_state + self.ssm_v_dim))
    }
}

/// Fast NEON vectorized `clamped_relu2`: `if x <= 0 { 0 } else { (limit * tanh(x / limit))^2 }`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn clamped_relu2_slice_neon(sl: &mut [f32], limit: f32) {
    use core::arch::aarch64::*;
    let n = sl.len();
    let inv = 1.0 / limit;
    let p = sl.as_mut_ptr();
    let mut i = 0usize;
    // SAFETY: baseline NEON intrinsics; `i + 4 <= n`.
    unsafe {
        let vzero = vdupq_n_f32(0.0);
        let vone = vdupq_n_f32(1.0);
        let vlim = vdupq_n_f32(limit);
        let vinv = vdupq_n_f32(inv);
        let vmax_u = vdupq_n_f32(9.0);
        let vm2 = vdupq_n_f32(-2.0);
        while i + 4 <= n {
            let x = vld1q_f32(p.add(i));
            let pos = vcgtq_f32(x, vzero);
            let u = vminq_f32(vmaxq_f32(vmulq_f32(x, vinv), vzero), vmax_u);
            let e = vexpq_f32_fast(vmulq_f32(u, vm2));
            let th = vdivq_f32(vsubq_f32(vone, e), vaddq_f32(vone, e));
            let t = vmulq_f32(vlim, th);
            let out = vbslq_f32(pos, vmulq_f32(t, t), vzero);
            vst1q_f32(p.add(i), out);
            i += 4;
        }
    }
    for v in &mut sl[i..] {
        let a = *v;
        if a <= 0.0 {
            *v = 0.0;
        } else {
            let t = limit * (a * inv).tanh();
            *v = t * t;
        }
    }
}

/// Exact `ggml_compute_forward_clamped_relu2`: `if x <= 0 { 0 } else { (limit * tanh(x / limit))^2 }`.
#[inline]
fn clamped_relu2_inplace(x: &mut [f32], limit: f32) {
    #[cfg(not(target_arch = "aarch64"))]
    let inv = 1.0 / limit;
    if x.len() >= 16384 && !crate::pool::in_job() {
        let chunks = x.len().div_ceil(4096);
        let xp = SyncPtr::new(x);
        let len = x.len();
        crate::pool::par_for(chunks, &|ci| {
            let a = ci * 4096;
            let b = (a + 4096).min(len);
            // SAFETY: disjoint `[a..b]` slice per chunk.
            let sl = unsafe { xp.slice(a, b - a) };
            #[cfg(target_arch = "aarch64")]
            unsafe {
                clamped_relu2_slice_neon(sl, limit);
            }
            #[cfg(not(target_arch = "aarch64"))]
            for v in sl.iter_mut() {
                let val = *v;
                if val <= 0.0 {
                    *v = 0.0;
                } else {
                    let t = limit * (val * inv).tanh();
                    *v = t * t;
                }
            }
        });
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        clamped_relu2_slice_neon(x, limit);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for v in x.iter_mut() {
        let a = *v;
        if a <= 0.0 {
            *v = 0.0;
        } else {
            let t = limit * (a * inv).tanh();
            *v = t * t;
        }
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Fast NEON vectorized `expf` approximation for `x in [-87, 87]` (max rel err `< 2e-6`, exact sign/bounds).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn vexpq_f32_fast(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    // exp(x) = 2^(x * log2(e)) = 2^n * exp(r), |r| <= ln(2)/2
    // SAFETY: baseline NEON intrinsics.
    unsafe {
        let xc = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0)), vdupq_n_f32(-87.0));
        let log2e = vdupq_n_f32(1.4426950408889634f32);
        let ln2_hi = vdupq_n_f32(0.693359375f32);
        let ln2_lo = vdupq_n_f32(-2.12194440e-4f32);
        let kf = vrndnq_f32(vmulq_f32(xc, log2e));
        let ki = vcvtq_s32_f32(kf);
        let r = vfmsq_f32(vfmsq_f32(xc, kf, ln2_hi), kf, ln2_lo);
        // Minimax degree-5 polynomial for exp(r) on [-ln2/2, ln2/2]
        let c5 = vdupq_n_f32(1.3888889e-3f32);
        let c4 = vdupq_n_f32(8.333333e-3f32);
        let c3 = vdupq_n_f32(4.1666668e-2f32);
        let c2 = vdupq_n_f32(1.6666667e-1f32);
        let c1 = vdupq_n_f32(0.5f32);
        let one = vdupq_n_f32(1.0f32);
        let mut p = vfmaq_f32(c4, c5, r);
        p = vfmaq_f32(c3, p, r);
        p = vfmaq_f32(c2, p, r);
        p = vfmaq_f32(c1, p, r);
        p = vfmaq_f32(one, p, r);
        p = vfmaq_f32(one, p, r);
        let pow2n = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(ki, vdupq_n_s32(127))));
        vmulq_f32(p, pow2n)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn vsiluq_f32(x: core::arch::aarch64::float32x4_t) -> core::arch::aarch64::float32x4_t {
    use core::arch::aarch64::*;
    // SAFETY: baseline NEON intrinsics.
    unsafe {
        let e = vexpq_f32_fast(vnegq_f32(x));
        vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0), e))
    }
}

/// Fast `ro[i] *= silu(ga[i])` using NEON vectorized expf on aarch64.
#[inline]
fn mul_silu_inplace(ro: &mut [f32], ga: &[f32]) {
    let n = ro.len();
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let mut i = 0usize;
        // SAFETY: `i + 4 <= n` for both slices.
        unsafe {
            let rp = ro.as_mut_ptr();
            let gp = ga.as_ptr();
            while i + 4 <= n {
                let r = vld1q_f32(rp.add(i));
                let g = vld1q_f32(gp.add(i));
                vst1q_f32(rp.add(i), vmulq_f32(r, vsiluq_f32(g)));
                i += 4;
            }
        }
        for j in i..n {
            ro[j] *= silu(ga[j]);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        ro[i] *= silu(ga[i]);
    }
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Standard LayerNorm (`mean`, `var`, `(x - mean) / sqrt(var + eps) * w + b`).
fn layer_norm(out: &mut [f32], x: &[f32], w: &[f32], b: &[f32], eps: f32) {
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x {
        sum += v as f64;
    }
    let mean = (sum / n as f64) as f32;
    let mut var = 0.0f64;
    for &v in x {
        let d = (v - mean) as f64;
        var += d * d;
    }
    let inv = 1.0f32 / ((var / n as f64) as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// `build_gdn_l2_norm`: `x / sqrt(sum(x^2) + eps)` (NEON vectorized on aarch64).
#[inline]
fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    #[cfg(target_arch = "aarch64")]
    if x.len().is_multiple_of(8) {
        use core::arch::aarch64::*;
        let n = x.len();
        let p = x.as_mut_ptr();
        // SAFETY: baseline NEON intrinsics; `n % 8 == 0`.
        unsafe {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i < n {
                let v0 = vld1q_f32(p.add(i));
                let v1 = vld1q_f32(p.add(i + 4));
                a0 = vfmaq_f32(a0, v0, v0);
                a1 = vfmaq_f32(a1, v1, v1);
                i += 8;
            }
            let ss = vaddvq_f32(vaddq_f32(a0, a1));
            let vinv = vdupq_n_f32(1.0f32 / (ss + eps).sqrt());
            let mut i = 0usize;
            while i < n {
                vst1q_f32(p.add(i), vmulq_f32(vld1q_f32(p.add(i)), vinv));
                vst1q_f32(p.add(i + 4), vmulq_f32(vld1q_f32(p.add(i + 4)), vinv));
                i += 8;
            }
        }
        return;
    }
    let mut ss = 0.0f64;
    for &v in x.iter() {
        ss += (v * v) as f64;
    }
    let inv = 1.0f32 / ((ss as f32) + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Fast inline NEON `vdotq_s32` Lightning Indexer scoring for `inh == 4 && idim == 128`.
/// Computes `ks[j] * sum_{h=0..4} max(dot(idx_k[j], qi8[h]), 0) * ws[h]` directly into `scores`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn score_indexer_4x128_neon(
    idx_k: &[i8],
    idx_ks: &[f32],
    qi8: &[i8],
    ws: [f32; 4],
    avail: usize,
    scores: &mut Vec<(f32, usize)>,
) {
    use core::arch::aarch64::*;
    // SAFETY: `dotprod` enabled; caller verified `qi8.len() >= 512`, `idx_k.len() >= avail * 128`, `idx_ks.len() >= avail`.
    unsafe {
        let q0 = qi8.as_ptr();
        let q1 = q0.add(128);
        let q2 = q0.add(256);
        let q3 = q0.add(384);
        let vws = vld1q_f32(ws.as_ptr());
        let vzero = vdupq_n_s32(0);
        let kp = idx_k.as_ptr();
        let ks_p = idx_ks.as_ptr();
        let mut j = 0usize;
        while j + 2 <= avail {
            let kja = kp.add(j * 128);
            let kjb = kja.add(128);
            let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
            let (mut t0, mut t1, mut t2, mut t3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
            let mut c = 0usize;
            while c < 128 {
                let kva0 = vld1q_s8(kja.add(c));
                let kva1 = vld1q_s8(kja.add(c + 16));
                let kvb0 = vld1q_s8(kjb.add(c));
                let kvb1 = vld1q_s8(kjb.add(c + 16));
                let q0a = vld1q_s8(q0.add(c));
                let q0b = vld1q_s8(q0.add(c + 16));
                s0 = vdotq_s32(vdotq_s32(s0, kva0, q0a), kva1, q0b);
                t0 = vdotq_s32(vdotq_s32(t0, kvb0, q0a), kvb1, q0b);
                let q1a = vld1q_s8(q1.add(c));
                let q1b = vld1q_s8(q1.add(c + 16));
                s1 = vdotq_s32(vdotq_s32(s1, kva0, q1a), kva1, q1b);
                t1 = vdotq_s32(vdotq_s32(t1, kvb0, q1a), kvb1, q1b);
                let q2a = vld1q_s8(q2.add(c));
                let q2b = vld1q_s8(q2.add(c + 16));
                s2 = vdotq_s32(vdotq_s32(s2, kva0, q2a), kva1, q2b);
                t2 = vdotq_s32(vdotq_s32(t2, kvb0, q2a), kvb1, q2b);
                let q3a = vld1q_s8(q3.add(c));
                let q3b = vld1q_s8(q3.add(c + 16));
                s3 = vdotq_s32(vdotq_s32(s3, kva0, q3a), kva1, q3b);
                t3 = vdotq_s32(vdotq_s32(t3, kvb0, q3a), kvb1, q3b);
                c += 32;
            }
            let d4a = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            let d4b = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
            let sca = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4a, vzero)), vws)) * *ks_p.add(j);
            let scb = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4b, vzero)), vws)) * *ks_p.add(j + 1);
            scores.push((sca, j));
            scores.push((scb, j + 1));
            j += 2;
        }
        if j < avail {
            let kj = kp.add(j * 128);
            let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
            let mut c = 0usize;
            while c < 128 {
                let kv0 = vld1q_s8(kj.add(c));
                let kv1 = vld1q_s8(kj.add(c + 16));
                s0 = vdotq_s32(vdotq_s32(s0, kv0, vld1q_s8(q0.add(c))), kv1, vld1q_s8(q0.add(c + 16)));
                s1 = vdotq_s32(vdotq_s32(s1, kv0, vld1q_s8(q1.add(c))), kv1, vld1q_s8(q1.add(c + 16)));
                s2 = vdotq_s32(vdotq_s32(s2, kv0, vld1q_s8(q2.add(c))), kv1, vld1q_s8(q2.add(c + 16)));
                s3 = vdotq_s32(vdotq_s32(s3, kv0, vld1q_s8(q3.add(c))), kv1, vld1q_s8(q3.add(c + 16)));
                c += 32;
            }
            let d4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
            let sc = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4, vzero)), vws)) * *ks_p.add(j);
            scores.push((sc, j));
        }
    }
}

/// Ensures a reusable scratch buffer has at least `len` elements without shrinking/unmapping between layers.
#[inline]
fn ensure_f32(v: &mut Vec<f32>, len: usize) {
    if v.len() < len {
        v.resize(len, 0.0);
        advise_hugepage(unsafe {
            core::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * core::mem::size_of::<f32>())
        });
    }
}

#[derive(Default)]
struct GdpScratch {
    q_buf: Vec<f32>,
    k_buf: Vec<f32>,
    v_buf: Vec<f32>,
    gate_buf: Vec<f32>,
    beta: Vec<f32>,
    g_val: Vec<f32>,
    qkv: Vec<f32>,
    mixed: Vec<f32>,
    rec_out: Vec<f32>,
}

#[derive(Default)]
struct MoeScratch {
    r_logits: Vec<f32>,
    sh_h: Vec<f32>,
    routed_up: Vec<f32>,
    dense_h: Vec<f32>,
    exp_out: Vec<f32>,
    tok_srcs: Vec<(usize, f32)>,
    tok_cnt: Vec<usize>,
    /// Reusable `n=1` decode buffers (zero heap allocations across all 28 MoE layers!).
    dec_h_q8k: Vec<kernels::BlockQ8K>,
    dec_h_q8g: Vec<kernels::Groups32>,
    dec_h_fq8: Vec<i8>,
    dec_h_fsx: Vec<f32>,
    dec_h_fsum: Vec<i32>,
    dec_partials: Vec<f32>,
    dec_x_q8: Q8,
}

#[derive(Default)]
struct MqaScratch {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ik: Vec<f32>,
    iw: Vec<f32>,
    att: Vec<f32>,
    x_ln: Vec<f32>,
    iq: Vec<f32>,
    sel_rows: Vec<u8>,
    sel_nv: Vec<u32>,
}

thread_local! {
    static TL_GDP_SCRATCH: core::cell::RefCell<GdpScratch> = core::cell::RefCell::new(GdpScratch::default());
    static TL_MOE_SCRATCH: core::cell::RefCell<MoeScratch> = core::cell::RefCell::new(MoeScratch::default());
    static TL_MQA_SCRATCH: core::cell::RefCell<MqaScratch> = core::cell::RefCell::new(MqaScratch::default());
}

/// Matrix-vector / matrix-matrix helper: tries split NPU+CPU parallel execution (`TORC_NPU_CPU_SPLIT`, default `0.72`
/// on `n >= 256`), else full NPU (`n >= min_tokens`), else direct `TY_FITQ2` / `Q8_K` CPU.
fn mm_group(jobs: &mut [(Mat<'_>, &mut [f32])], x: &[f32], cols: usize, n: usize) {
    if jobs.is_empty() || n == 0 {
        return;
    }
    static NPU_CPU_SPLIT: std::sync::LazyLock<f32> = std::sync::LazyLock::new(|| {
        crate::switches::get("TORC_NPU_CPU_SPLIT")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0)
    });
    let split = *NPU_CPU_SPLIT;
    if split > 0.0 && split < 1.0 && n >= 256 && crate::npu::usable() {
        let n_npu = (((n as f32 * split) as usize) / 32 * 32).clamp(32, n - 32);
        let n_cpu = n - n_npu;
        let (x_npu, x_cpu) = x.split_at(n_npu * cols);
        let mut npu_jobs: Vec<(Mat<'_>, &mut [f32])> = Vec::with_capacity(jobs.len());
        let mut cpu_jobs: Vec<(Mat<'_>, &mut [f32])> = Vec::with_capacity(jobs.len());
        for (m, y) in jobs.iter_mut() {
            let (yn, yc) = y.split_at_mut(n_npu * m.rows);
            npu_jobs.push((*m, yn));
            cpu_jobs.push((*m, yc));
        }
        // SAFETY: `npu_jobs` output slices live until `npu::finish()` completes below; `cpu_jobs` writes disjoint rows.
        if unsafe { crate::npu::apply_begin(&mut npu_jobs, x_npu, n_npu) } {
            mm_group_cpu(&mut cpu_jobs, x_cpu, cols, n_cpu);
            if !crate::npu::finish() {
                mm_group_cpu(&mut npu_jobs, x_npu, cols, n_npu);
            }
            return;
        }
    }
    if crate::npu::apply(jobs, x, n) {
        return;
    }
    if n >= 32 {
        let tfb = std::time::Instant::now();
        mm_group_cpu(jobs, x, cols, n);
        MM_CPU_FB_CALLS.fetch_add(1, Ordering::Relaxed);
        MM_CPU_FB_NS.fetch_add(tfb.elapsed().as_nanos() as u64, Ordering::Relaxed);
    } else {
        mm_group_cpu(jobs, x, cols, n);
    }
}

/// CPU-only variant of `mm_group` (used to run small matrices on 8 CPU cores in parallel with an active async NPU graph).
fn mm_group_cpu(jobs: &mut [(Mat<'_>, &mut [f32])], x: &[f32], cols: usize, n: usize) {
    if jobs.is_empty() || n == 0 {
        return;
    }
    let all_fitq2 = jobs.iter().all(|(m, _)| m.ty == kernels::TY_FITQ2);
    if all_fitq2 {
        let Some(v0) = kernels::fitq2::Fitq2View::parse(jobs[0].0.data) else {
            panic!("invalid FTQ2 header in mm_group");
        };
        let same_rot = jobs.iter().all(|(m, _)| {
            kernels::fitq2::Fitq2View::parse(m.data)
                .is_some_and(|v| v.rot_in == v0.rot_in && v.suh_bits == v0.suh_bits && v.cols_k == v0.cols_k)
        });
        if same_rot {
            let a8 = prepare_fitq2_a8_from_f32(x, cols, n, &v0, n > 1);
            if jobs.len() == 1 || crate::pool::in_job() {
                for (m, y) in jobs.iter_mut() {
                    let view = kernels::fitq2::Fitq2View::parse(m.data).expect("FTQ2 view");
                    fitq2_mm_par(&view, &a8, y, m.rows, n);
                }
                return;
            }
            // Fuse all `(job_idx, output_group_idx)` work items across all matrices sharing `a8` into ONE pool sweep!
            let views: Vec<kernels::fitq2::Fitq2View<'_>> =
                jobs.iter().map(|(m, _)| kernels::fitq2::Fitq2View::parse(m.data).expect("FTQ2 view")).collect();
            let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
            for (ji, v) in views.iter().enumerate() {
                let n_tiles = v.rows_n / 16;
                let gt = (v.rot_out / 16).max(1);
                let ng = n_tiles / gt;
                for gi in 0..ng {
                    tasks.push((ji, gi * gt, (gi + 1) * gt));
                }
            }
            let y_ptrs: Vec<(usize, usize)> = jobs.iter_mut().map(|(m, y)| (y.as_mut_ptr() as usize, m.rows)).collect();
            let run = |ti: usize| {
                let (ji, nt0, nt1) = tasks[ti];
                let (ptr, rows) = y_ptrs[ji];
                // SAFETY: each task `(ji, nt0..nt1)` owns disjoint output rows `[nt0*16..nt1*16]` in `y_ptrs[ji]`.
                let ys = unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, n * rows) };
                kernels::fitq2::fitq2_matmul_range(&views[ji], &a8, ys, rows, nt0, nt1);
            };
            if n == 1 {
                crate::pool::par_for_token(tasks.len(), &run);
            } else {
                crate::pool::par_for(tasks.len(), &run);
            }
            for (ji, v) in views.iter().enumerate() {
                if (v.flags & kernels::fitq2::FITQ2_FLAG_REORDER_MASK) != 0 {
                    let rows = jobs[ji].0.rows;
                    kernels::fitq2::apply_deltanet_reorder(v.flags, v.rows_n, n, jobs[ji].1, rows);
                }
            }
            return;
        }
        for (m, y) in jobs.iter_mut() {
            let view = kernels::fitq2::Fitq2View::parse(m.data).expect("FTQ2 view");
            let a8 = prepare_fitq2_a8_from_f32(x, cols, n, &view, n > 1);
            fitq2_mm_par(&view, &a8, y, m.rows, n);
        }
        return;
    }
    // Check if any individual job is FITQ2 while others are standard ggml
    let any_fitq2 = jobs.iter().any(|(m, _)| m.ty == kernels::TY_FITQ2);
    if any_fitq2 {
        for (m, y) in jobs.iter_mut() {
            if m.ty == kernels::TY_FITQ2 {
                let view = kernels::fitq2::Fitq2View::parse(m.data).expect("FTQ2 view");
                let a8 = prepare_fitq2_a8_from_f32(x, cols, n, &view, n > 1);
                fitq2_mm_par(&view, &a8, y, m.rows, n);
            } else {
                let mut xq = Q8::new(n * (cols / QK));
                quant_f32_to_q8(x, cols, n, &mut xq);
                apply_group_multi(&mut [(*m, &mut y[..])], xq.view(), n);
            }
        }
        return;
    }
    let mut xq = Q8::new(n * (cols / QK));
    let need_g = jobs.iter().any(|(m, _)| matches!(m.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39));
    let need_k = jobs.iter().any(|(m, _)| matches!(m.ty, 10..=14 | 16..=18 | 21..=23 | 29));
    quant_f32_to_q8_mode(x, cols, n, &mut xq, need_k, need_g);
    apply_group_multi(jobs, xq.view(), n);
}

fn quant_f32_to_q8_mode(x: &[f32], cols: usize, n: usize, xq: &mut Q8, need_k: bool, need_g: bool) {
    let nb = cols / QK;
    let fill_both = (need_k && need_g) || (!need_k && !need_g);
    let want_groups = need_g && !need_k;
    if n < 8 || crate::pool::in_job() {
        for t in 0..n {
            let sub = xq.sub_mut(t * nb..(t + 1) * nb);
            if fill_both {
                kops::q8k_quantize(&x[t * cols..(t + 1) * cols], sub);
            } else {
                kops::q8k_quantize_one(false, want_groups, &x[t * cols..(t + 1) * cols], sub);
            }
        }
    } else {
        let v = xq.view_mut();
        let gp = SyncPtr::new(v.g);
        let bp = SyncPtr::new(v.k);
        crate::pool::par_for(n, &|t| {
            // SAFETY: each token `t` owns disjoint Q8 blocks `t*nb..(t+1)*nb`.
            let sub = unsafe { kernels::Q8m { g: gp.slice(t * nb, nb), k: bp.slice(t * nb, nb) } };
            if fill_both {
                kops::q8k_quantize(&x[t * cols..(t + 1) * cols], sub);
            } else {
                kops::q8k_quantize_one(false, want_groups, &x[t * cols..(t + 1) * cols], sub);
            }
        });
    }
}

fn quant_f32_to_q8(x: &[f32], cols: usize, n: usize, xq: &mut Q8) {
    quant_f32_to_q8_mode(x, cols, n, xq, true, true);
}

/// Parallel `fitq2_matmul_range` over output Hadamard groups (including parallelised DeltaNet reordered slabs).
fn fitq2_mm_par(view: &kernels::fitq2::Fitq2View<'_>, a8: &kernels::fitq2::Fitq2A8, y: &mut [f32], rows: usize, n: usize) {
    let n_tiles = view.rows_n / 16;
    let gt = (view.rot_out / 16).max(1);
    let ng = n_tiles / gt;
    if ng < 2 || crate::pool::in_job() || (n == 1 && view.rows_n * view.cols_k < 512 * 1024) {
        kernels::fitq2::fitq2_matmul_range(view, a8, y, rows, 0, n_tiles);
        return;
    }
    let yp = SyncPtr::new(y);
    let run = |gi: usize| {
        // SAFETY: each group `gi` writes disjoint rows `gi*gt*16..(gi+1)*gt*16` in every token row.
        let ys = unsafe { yp.slice(0, n * rows) };
        kernels::fitq2::fitq2_matmul_range(view, a8, ys, rows, gi * gt, (gi + 1) * gt);
    };
    if n == 1 {
        crate::pool::par_for_token(ng, &run);
    } else {
        crate::pool::par_for(ng, &run);
    }
    if (view.flags & kernels::fitq2::FITQ2_FLAG_REORDER_MASK) != 0 {
        kernels::fitq2::apply_deltanet_reorder(view.flags, view.rows_n, n, y, rows);
    }
}

/// Computes `y = W @ x` for a possibly-F32 or quantized/FITQ2 matrix (e.g. `ffn_gate_inp` or `indexer.proj`).
fn mm_any(t: &TensorRef<'_>, x: &[f32], y: &mut [f32], n: usize) {
    let (cols, rows) = t.shape();
    if t.t.ty == 0 {
        // Zero-copy aligned F32 matrix `[cols, rows]`, parallelized over rows for small `n`!
        let aligned = (t.data.as_ptr() as usize).is_multiple_of(4) && t.data.len() >= rows * cols * 4;
        let owned: Vec<f32>;
        let w: &[f32] = if aligned {
            // SAFETY: 4-byte aligned, little-endian f32 bytes of length `rows * cols`.
            unsafe { core::slice::from_raw_parts(t.data.as_ptr().cast::<f32>(), rows * cols) }
        } else {
            owned = t.f32s().expect("f32 tensor");
            &owned
        };
        let yp = SyncPtr::new(y);
        if n <= 4 && rows >= 32 && !crate::pool::in_job() {
            const RBLK: usize = 16;
            let nb = rows.div_ceil(RBLK);
            crate::pool::par_for_token(nb, &|bi| {
                let r0 = bi * RBLK;
                let r1 = (r0 + RBLK).min(rows);
                for ti in 0..n {
                    let xr = &x[ti * cols..(ti + 1) * cols];
                    // SAFETY: each block `bi` owns disjoint `[r0..r1]` within token row `ti`.
                    let yr = unsafe { yp.slice(ti * rows + r0, r1 - r0) };
                    for (j, r) in (r0..r1).enumerate() {
                        yr[j] = kops::dot_f32(xr, &w[r * cols..(r + 1) * cols]);
                    }
                }
            });
        } else {
            each(n, &|ti| {
                let xr = &x[ti * cols..(ti + 1) * cols];
                // SAFETY: each token `ti` owns `ti*rows..(ti+1)*rows`.
                let yr = unsafe { yp.slice(ti * rows, rows) };
                for r in 0..rows {
                    yr[r] = kops::dot_f32(xr, &w[r * cols..(r + 1) * cols]);
                }
            });
        }
    } else {
        mm_group(&mut [(Mat::of(t), y)], x, cols, n);
    }
}

/// Fused L1-strip 4-row NEON FMA rank-3 Householder Gated Delta Product step for one head (`S[v_dim][128]`).
/// Outer-loops over 4-row strips (`2 KiB`, 100% L1-resident across all 3 Householder updates), fuses `S *= alpha`
/// into step 0 and `dot(S, q)` into step 2 — cutting state memory sweeps from 8 down to 1 L1 load/store strip.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn gdp_head_step_neon(
    state: &mut [f32],
    q: &[f32],
    k_steps: [&[f32]; 3],
    v_steps: [&[f32]; 3],
    alpha: f32,
    betas: [f32; 3],
    q_scale: f32,
    out: &mut [f32],
    v_dim: usize,
    d: usize,
) {
    use core::arch::aarch64::*;
    debug_assert_eq!(d, 128);
    debug_assert_eq!(v_dim % 4, 0);
    // SAFETY: NEON is baseline on aarch64; `state` has `v_dim * 128` elements, `q` & `k_steps` have `128`,
    // `v_steps` & `out` have `v_dim`.
    unsafe {
        let sp = state.as_mut_ptr();
        let k0p = k_steps[0].as_ptr();
        let k1p = k_steps[1].as_ptr();
        let k2p = k_steps[2].as_ptr();
        let qp = q.as_ptr();
        let v0 = v_steps[0];
        let v1 = v_steps[1];
        let v2 = v_steps[2];
        let (b0s, b1s, b2s) = (betas[0], betas[1], betas[2]);
        let valpha = vdupq_n_f32(alpha);

        let mut r = 0usize;
        while r < v_dim {
            let s0 = sp.add(r * 128);
            let s1 = sp.add((r + 1) * 128);
            let s2 = sp.add((r + 2) * 128);
            let s3 = sp.add((r + 3) * 128);

            // Step 0: fused alpha decay + dot(S, k0) -> S = alpha * S + d0 * k0
            let (mut a0, mut a1, mut a2, mut a3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let (mut b0, mut b1, mut b2, mut b3) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut c = 0usize;
            while c < 128 {
                let kv0 = vld1q_f32(k0p.add(c));
                let kv1 = vld1q_f32(k0p.add(c + 4));
                a0 = vfmaq_f32(a0, vld1q_f32(s0.add(c)), kv0);
                b0 = vfmaq_f32(b0, vld1q_f32(s0.add(c + 4)), kv1);
                a1 = vfmaq_f32(a1, vld1q_f32(s1.add(c)), kv0);
                b1 = vfmaq_f32(b1, vld1q_f32(s1.add(c + 4)), kv1);
                a2 = vfmaq_f32(a2, vld1q_f32(s2.add(c)), kv0);
                b2 = vfmaq_f32(b2, vld1q_f32(s2.add(c + 4)), kv1);
                a3 = vfmaq_f32(a3, vld1q_f32(s3.add(c)), kv0);
                b3 = vfmaq_f32(b3, vld1q_f32(s3.add(c + 4)), kv1);
                c += 8;
            }
            let d0 = vdupq_n_f32((v0[r] - alpha * vaddvq_f32(vaddq_f32(a0, b0))) * b0s);
            let d1 = vdupq_n_f32((v0[r + 1] - alpha * vaddvq_f32(vaddq_f32(a1, b1))) * b0s);
            let d2 = vdupq_n_f32((v0[r + 2] - alpha * vaddvq_f32(vaddq_f32(a2, b2))) * b0s);
            let d3 = vdupq_n_f32((v0[r + 3] - alpha * vaddvq_f32(vaddq_f32(a3, b3))) * b0s);

            // Update S for step 0 AND immediately compute step 1's dot(S_new, k1) in the SAME loop!
            a0 = vdupq_n_f32(0.0);
            a1 = vdupq_n_f32(0.0);
            a2 = vdupq_n_f32(0.0);
            a3 = vdupq_n_f32(0.0);
            b0 = vdupq_n_f32(0.0);
            b1 = vdupq_n_f32(0.0);
            b2 = vdupq_n_f32(0.0);
            b3 = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c < 128 {
                let k0_0 = vld1q_f32(k0p.add(c));
                let k0_1 = vld1q_f32(k0p.add(c + 4));
                let k1_0 = vld1q_f32(k1p.add(c));
                let k1_1 = vld1q_f32(k1p.add(c + 4));

                let u0a = vfmaq_f32(vmulq_f32(vld1q_f32(s0.add(c)), valpha), k0_0, d0);
                let u0b = vfmaq_f32(vmulq_f32(vld1q_f32(s0.add(c + 4)), valpha), k0_1, d0);
                vst1q_f32(s0.add(c), u0a);
                vst1q_f32(s0.add(c + 4), u0b);
                a0 = vfmaq_f32(a0, u0a, k1_0);
                b0 = vfmaq_f32(b0, u0b, k1_1);

                let u1a = vfmaq_f32(vmulq_f32(vld1q_f32(s1.add(c)), valpha), k0_0, d1);
                let u1b = vfmaq_f32(vmulq_f32(vld1q_f32(s1.add(c + 4)), valpha), k0_1, d1);
                vst1q_f32(s1.add(c), u1a);
                vst1q_f32(s1.add(c + 4), u1b);
                a1 = vfmaq_f32(a1, u1a, k1_0);
                b1 = vfmaq_f32(b1, u1b, k1_1);

                let u2a = vfmaq_f32(vmulq_f32(vld1q_f32(s2.add(c)), valpha), k0_0, d2);
                let u2b = vfmaq_f32(vmulq_f32(vld1q_f32(s2.add(c + 4)), valpha), k0_1, d2);
                vst1q_f32(s2.add(c), u2a);
                vst1q_f32(s2.add(c + 4), u2b);
                a2 = vfmaq_f32(a2, u2a, k1_0);
                b2 = vfmaq_f32(b2, u2b, k1_1);

                let u3a = vfmaq_f32(vmulq_f32(vld1q_f32(s3.add(c)), valpha), k0_0, d3);
                let u3b = vfmaq_f32(vmulq_f32(vld1q_f32(s3.add(c + 4)), valpha), k0_1, d3);
                vst1q_f32(s3.add(c), u3a);
                vst1q_f32(s3.add(c + 4), u3b);
                a3 = vfmaq_f32(a3, u3a, k1_0);
                b3 = vfmaq_f32(b3, u3b, k1_1);
                c += 8;
            }
            let e0 = vdupq_n_f32((v1[r] - vaddvq_f32(vaddq_f32(a0, b0))) * b1s);
            let e1 = vdupq_n_f32((v1[r + 1] - vaddvq_f32(vaddq_f32(a1, b1))) * b1s);
            let e2 = vdupq_n_f32((v1[r + 2] - vaddvq_f32(vaddq_f32(a2, b2))) * b1s);
            let e3 = vdupq_n_f32((v1[r + 3] - vaddvq_f32(vaddq_f32(a3, b3))) * b1s);

            // Step 1 update fused with step 2's dot(S_new, k2)!
            a0 = vdupq_n_f32(0.0);
            a1 = vdupq_n_f32(0.0);
            a2 = vdupq_n_f32(0.0);
            a3 = vdupq_n_f32(0.0);
            b0 = vdupq_n_f32(0.0);
            b1 = vdupq_n_f32(0.0);
            b2 = vdupq_n_f32(0.0);
            b3 = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c < 128 {
                let k1_0 = vld1q_f32(k1p.add(c));
                let k1_1 = vld1q_f32(k1p.add(c + 4));
                let k2_0 = vld1q_f32(k2p.add(c));
                let k2_1 = vld1q_f32(k2p.add(c + 4));

                let u0a = vfmaq_f32(vld1q_f32(s0.add(c)), k1_0, e0);
                let u0b = vfmaq_f32(vld1q_f32(s0.add(c + 4)), k1_1, e0);
                vst1q_f32(s0.add(c), u0a);
                vst1q_f32(s0.add(c + 4), u0b);
                a0 = vfmaq_f32(a0, u0a, k2_0);
                b0 = vfmaq_f32(b0, u0b, k2_1);

                let u1a = vfmaq_f32(vld1q_f32(s1.add(c)), k1_0, e1);
                let u1b = vfmaq_f32(vld1q_f32(s1.add(c + 4)), k1_1, e1);
                vst1q_f32(s1.add(c), u1a);
                vst1q_f32(s1.add(c + 4), u1b);
                a1 = vfmaq_f32(a1, u1a, k2_0);
                b1 = vfmaq_f32(b1, u1b, k2_1);

                let u2a = vfmaq_f32(vld1q_f32(s2.add(c)), k1_0, e2);
                let u2b = vfmaq_f32(vld1q_f32(s2.add(c + 4)), k1_1, e2);
                vst1q_f32(s2.add(c), u2a);
                vst1q_f32(s2.add(c + 4), u2b);
                a2 = vfmaq_f32(a2, u2a, k2_0);
                b2 = vfmaq_f32(b2, u2b, k2_1);

                let u3a = vfmaq_f32(vld1q_f32(s3.add(c)), k1_0, e3);
                let u3b = vfmaq_f32(vld1q_f32(s3.add(c + 4)), k1_1, e3);
                vst1q_f32(s3.add(c), u3a);
                vst1q_f32(s3.add(c + 4), u3b);
                a3 = vfmaq_f32(a3, u3a, k2_0);
                b3 = vfmaq_f32(b3, u3b, k2_1);
                c += 8;
            }
            let f0 = vdupq_n_f32((v2[r] - vaddvq_f32(vaddq_f32(a0, b0))) * b2s);
            let f1 = vdupq_n_f32((v2[r + 1] - vaddvq_f32(vaddq_f32(a1, b1))) * b2s);
            let f2 = vdupq_n_f32((v2[r + 2] - vaddvq_f32(vaddq_f32(a2, b2))) * b2s);
            let f3 = vdupq_n_f32((v2[r + 3] - vaddvq_f32(vaddq_f32(a3, b3))) * b2s);

            // Step 2 update fused with output read `dot(S_final, q) * q_scale`!
            a0 = vdupq_n_f32(0.0);
            a1 = vdupq_n_f32(0.0);
            a2 = vdupq_n_f32(0.0);
            a3 = vdupq_n_f32(0.0);
            b0 = vdupq_n_f32(0.0);
            b1 = vdupq_n_f32(0.0);
            b2 = vdupq_n_f32(0.0);
            b3 = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c < 128 {
                let k2_0 = vld1q_f32(k2p.add(c));
                let k2_1 = vld1q_f32(k2p.add(c + 4));
                let qv0 = vld1q_f32(qp.add(c));
                let qv1 = vld1q_f32(qp.add(c + 4));

                let u0a = vfmaq_f32(vld1q_f32(s0.add(c)), k2_0, f0);
                let u0b = vfmaq_f32(vld1q_f32(s0.add(c + 4)), k2_1, f0);
                vst1q_f32(s0.add(c), u0a);
                vst1q_f32(s0.add(c + 4), u0b);
                a0 = vfmaq_f32(a0, u0a, qv0);
                b0 = vfmaq_f32(b0, u0b, qv1);

                let u1a = vfmaq_f32(vld1q_f32(s1.add(c)), k2_0, f1);
                let u1b = vfmaq_f32(vld1q_f32(s1.add(c + 4)), k2_1, f1);
                vst1q_f32(s1.add(c), u1a);
                vst1q_f32(s1.add(c + 4), u1b);
                a1 = vfmaq_f32(a1, u1a, qv0);
                b1 = vfmaq_f32(b1, u1b, qv1);

                let u2a = vfmaq_f32(vld1q_f32(s2.add(c)), k2_0, f2);
                let u2b = vfmaq_f32(vld1q_f32(s2.add(c + 4)), k2_1, f2);
                vst1q_f32(s2.add(c), u2a);
                vst1q_f32(s2.add(c + 4), u2b);
                a2 = vfmaq_f32(a2, u2a, qv0);
                b2 = vfmaq_f32(b2, u2b, qv1);

                let u3a = vfmaq_f32(vld1q_f32(s3.add(c)), k2_0, f3);
                let u3b = vfmaq_f32(vld1q_f32(s3.add(c + 4)), k2_1, f3);
                vst1q_f32(s3.add(c), u3a);
                vst1q_f32(s3.add(c + 4), u3b);
                a3 = vfmaq_f32(a3, u3a, qv0);
                b3 = vfmaq_f32(b3, u3b, qv1);
                c += 8;
            }
            out[r] = vaddvq_f32(vaddq_f32(a0, b0)) * q_scale;
            out[r + 1] = vaddvq_f32(vaddq_f32(a1, b1)) * q_scale;
            out[r + 2] = vaddvq_f32(vaddq_f32(a2, b2)) * q_scale;
            out[r + 3] = vaddvq_f32(vaddq_f32(a3, b3)) * q_scale;
            r += 4;
        }
    }
}

fn gdp_head_step(
    state: &mut [f32],
    q: &[f32],
    k_steps: [&[f32]; 3],
    v_steps: [&[f32]; 3],
    alpha: f32,
    betas: [f32; 3],
    q_scale: f32,
    out: &mut [f32],
    v_dim: usize,
    d: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if d == 128 && v_dim.is_multiple_of(4) {
        // SAFETY: `d == 128`, `v_dim % 4 == 0`, and buffer lengths match.
        unsafe {
            gdp_head_step_neon(state, q, k_steps, v_steps, alpha, betas, q_scale, out, v_dim, d);
        }
        return;
    }
    if alpha != 1.0 {
        for x in state.iter_mut() {
            *x *= alpha;
        }
    }
    for p in 0..3 {
        let kp = k_steps[p];
        let vp = v_steps[p];
        let beta = betas[p];
        for r in 0..v_dim {
            let row = &mut state[r * d..(r + 1) * d];
            let pred = kops::dot_f32(row, kp);
            let delta = (vp[r] - pred) * beta;
            for c in 0..d {
                row[c] += delta * kp[c];
            }
        }
    }
    for r in 0..v_dim {
        out[r] = kops::dot_f32(&state[r * d..(r + 1) * d], q) * q_scale;
    }
}

/// Recurrent state for one GDP layer (conv history + SSM matrix + revertible verify log).
struct GdpState {
    /// `[3, channels]` — last `d_conv - 1 = 3` pre-conv inputs (oldest first).
    conv: Vec<f32>,
    /// `[n_group, v_dim, d_state]` = `[24, 64, 128]`.
    ssm: Vec<f32>,
    /// Rollback base during speculative verification.
    verifying: bool,
    base_conv: Vec<f32>,
    base_ssm: Vec<f32>,
    /// Saved pre-conv inputs during a verify block so partial rollback replays only `0..kept`.
    log_n: usize,
    log_qkv: Vec<f32>,
    log_beta: Vec<f32>,
    log_g: Vec<f32>,
}

impl GdpState {
    fn new(channels: usize, n_group: usize, v_dim: usize, d_state: usize) -> Self {
        Self {
            conv: vec![0.0; 3 * channels],
            ssm: vec![0.0; n_group * v_dim * d_state],
            verifying: false,
            base_conv: Vec::new(),
            base_ssm: Vec::new(),
            log_n: 0,
            log_qkv: Vec::new(),
            log_beta: Vec::new(),
            log_g: Vec::new(),
        }
    }

    fn reset(&mut self) {
        self.conv.fill(0.0);
        self.ssm.fill(0.0);
        self.verifying = false;
        self.log_n = 0;
    }
}

/// Sparse MQA state for one attention layer (KV cache + quantized Lightning Indexer K cache).
struct MqaState {
    kv: KvCache,
    idx_k: Vec<i8>,
    idx_ks: Vec<f32>,
    idx_dim: usize,
}

impl MqaState {
    fn new(cap: usize, head_dim: usize, idx_dim: usize, kvf: KvFmt) -> Self {
        Self {
            kv: KvCache::with_fmt(1, head_dim, cap, kvf),
            idx_k: vec![0i8; cap * idx_dim],
            idx_ks: vec![0.0f32; cap],
            idx_dim,
        }
    }

    fn reset(&mut self) {
        self.kv.gpu_lo = 0;
        self.kv.q8.hi = 0;
        self.idx_ks.fill(0.0);
    }

    fn put_idx_k(&mut self, pos: usize, k: &[f32]) {
        let d = self.idx_dim;
        self.idx_ks[pos] = quant8(k, &mut self.idx_k[pos * d..(pos + 1) * d]);
    }
}

enum MixerWeights {
    Gdp {
        conv1d: Vec<f32>, // `[channels, 4]` transposed for fast inner loop `[c * 4 + tap]`
        a: Vec<f32>,
        dt_bias: Vec<f32>,
        ssm_norm: Vec<f32>,
    },
    Mqa {
        idx_q_norm: Vec<f32>,
        idx_q_norm_b: Vec<f32>,
        idx_k_norm: Vec<f32>,
        idx_k_norm_b: Vec<f32>,
    },
}

enum FfnWeights {
    None,
    Dense,
    Moe {
        hc_moe_read: [f32; 3],
        pre_exp_norm: Option<Vec<f32>>,
        exp_probs_b: Vec<f32>,
        routed_norm: Vec<f32>,
        group: u32,
    },
}

struct NLayer {
    #[allow(dead_code)]
    l: u32,
    attn_norm: Vec<f32>,
    hc_attn_read: [f32; 3],
    hc_attn_write: [f32; 3],
    hc_attn_mix: [f32; 9],
    mixer: MixerWeights,
    ffn_norm: Option<Vec<f32>>,
    hc_ffn_read: [f32; 3],
    hc_ffn_write: [f32; 3],
    hc_ffn_mix: [f32; 9],
    ffn: FfnWeights,
}

/// Native `sm125` MTP layer (`blk.40.*`).
struct MtpLayer {
    l: u32,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    shared_head_norm: Vec<f32>,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    pre_exp_norm: Option<Vec<f32>>,
    idx_q_norm: Vec<f32>,
    idx_q_norm_b: Vec<f32>,
    idx_k_norm: Vec<f32>,
    idx_k_norm_b: Vec<f32>,
    exp_probs_b: Vec<f32>,
    routed_norm: Vec<f32>,
    group: u32,
    mqa: MqaState,
    /// Optional cut draft vocabulary (subset of `output.weight` row indices for fast MTP logits).
    draft_vocab: Vec<u32>,
    /// Pre-dequantized Q4_0 rows `0..fitq2_draft_v` for fast MTP drafting when `output.weight` is `TY_FITQ2`.
    fitq2_draft_q4: Option<Vec<u8>>,
    fitq2_draft_v: usize,
    noted: Vec<u32>,
    noted_q4: Vec<u8>,
    is_noted: Vec<bool>,
}

#[inline(never)]
fn quantize_row_q4_0(v_row: &[f32], o_row: &mut [u8]) {
    for (b, o) in o_row.chunks_exact_mut(18).enumerate() {
        let v = &v_row[b * 32..b * 32 + 32];
        let mut amax = 0.0f32;
        let mut vmax = 0.0f32;
        for &x in v {
            let ax = x.abs();
            if ax > amax {
                amax = ax;
                vmax = x;
            }
        }
        let d = vmax / -8.0;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        o[..2].copy_from_slice(&kops::fp32_to_fp16(d).to_le_bytes());
        for j in 0..16 {
            let x0 = (v[j] * inv + 8.5).clamp(0.0, 15.0) as u8;
            let x1 = (v[16 + j] * inv + 8.5).clamp(0.0, 15.0) as u8;
            o[2 + j] = (x0 & 0x0F) | ((x1 & 0x0F) << 4);
        }
    }
}

#[inline(never)]
fn quantize_row_q5_0(v_row: &[f32], o_row: &mut [u8]) {
    for (b, o) in o_row.chunks_exact_mut(22).enumerate() {
        let v = &v_row[b * 32..b * 32 + 32];
        let mut amax = 0.0f32;
        let mut vmax = 0.0f32;
        for &x in v {
            let ax = x.abs();
            if ax > amax {
                amax = ax;
                vmax = x;
            }
        }
        let d = vmax / -16.0;
        let inv = if d != 0.0 { 1.0 / d } else { 0.0 };
        o[..2].copy_from_slice(&kops::fp32_to_fp16(d).to_le_bytes());
        let mut qh = 0u32;
        for j in 0..16 {
            let x0 = (v[j] * inv + 16.5).clamp(0.0, 31.0) as u8;
            let x1 = (v[16 + j] * inv + 16.5).clamp(0.0, 31.0) as u8;
            o[6 + j] = (x0 & 0x0F) | ((x1 & 0x0F) << 4);
            qh |= ((x0 as u32 >> 4) & 1) << j;
            qh |= ((x1 as u32 >> 4) & 1) << (j + 16);
        }
        o[2..6].copy_from_slice(&qh.to_le_bytes());
    }
}

#[inline(never)]
fn quantize_row_q8_0(v_row: &[f32], o_row: &mut [u8]) {
    for (b, o) in o_row.chunks_exact_mut(34).enumerate() {
        let v = &v_row[b * 32..b * 32 + 32];
        let amax = v.iter().fold(0.0f32, |a, &x| a.max(x.abs()));
        let d = amax / 127.0;
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        o[..2].copy_from_slice(&kops::fp32_to_fp16(d).to_le_bytes());
        for j in 0..32 {
            o[2 + j] = (v[j] * inv).round_ties_even().clamp(-127.0, 127.0) as i32 as i8 as u8;
        }
    }
}

#[inline(never)]
fn quantize_row_q6_k(v_row: &[f32], o_row: &mut [u8]) {
    for (b, o) in o_row.chunks_exact_mut(210).enumerate() {
        let v = &v_row[b * 256..b * 256 + 256];
        let mut sub_scales = [0.0f32; 16];
        let mut max_sc = 0.0f32;
        for ib in 0..16 {
            let mut amax = 0.0f32;
            for j in 0..16 {
                amax = amax.max(v[ib * 16 + j].abs());
            }
            let s = amax / 31.0;
            sub_scales[ib] = s;
            if s > max_sc {
                max_sc = s;
            }
        }
        let d_f32 = max_sc / 127.0;
        let d_h = kops::fp32_to_fp16(d_f32);
        let d_eff = kernels::f16_to_f32(d_h);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let mut sc_i8 = [0i8; 16];
        let mut q = [32u8; 256];
        for ib in 0..16 {
            let s = (sub_scales[ib] * inv_d).round().clamp(0.0, 127.0) as i8;
            sc_i8[ib] = s;
            let eff = d_eff * s as f32;
            let inv = if eff > 0.0 { 1.0 / eff } else { 0.0 };
            for j in 0..16 {
                let qi = (v[ib * 16 + j] * inv).round_ties_even().clamp(-32.0, 31.0) as i32;
                q[ib * 16 + j] = (qi + 32) as u8;
            }
        }
        let (ql, rest) = o.split_at_mut(128);
        let (qh, rest) = rest.split_at_mut(64);
        let (scales, dd) = rest.split_at_mut(16);
        for h in 0..2 {
            let y = &q[128 * h..128 * h + 128];
            for l in 0..32 {
                let (a, b2, c, e) = (y[l], y[l + 32], y[l + 64], y[l + 96]);
                ql[64 * h + l] = (a & 15) | ((c & 15) << 4);
                ql[64 * h + l + 32] = (b2 & 15) | ((e & 15) << 4);
                qh[32 * h + l] = (a >> 4) | ((b2 >> 4) << 2) | ((c >> 4) << 4) | ((e >> 4) << 6);
            }
        }
        for j in 0..16 {
            scales[j] = sc_i8[j] as u8;
        }
        dd.copy_from_slice(&d_h.to_le_bytes());
    }
}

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

#[inline(never)]
fn quantize_row_q4_k(v_row: &[f32], o_row: &mut [u8]) {
    for (b, o) in o_row.chunks_exact_mut(144).enumerate() {
        let v = &v_row[b * 256..b * 256 + 256];
        let mut s_sub = [0.0f32; 8];
        let mut m_sub = [0.0f32; 8];
        let (mut max_s, mut max_m) = (0.0f32, 0.0f32);
        for j in 0..8 {
            let (mut xmin, mut xmax) = (0.0f32, 0.0f32);
            for l in 0..32 {
                let x = v[32 * j + l];
                if x < xmin { xmin = x; }
                if x > xmax { xmax = x; }
            }
            let s = (xmax - xmin) / 15.0;
            let m = -xmin;
            s_sub[j] = s;
            m_sub[j] = m;
            if s > max_s { max_s = s; }
            if m > max_m { max_m = m; }
        }
        let dh = kops::fp32_to_fp16(max_s / 63.0);
        let dmh = kops::fp32_to_fp16(max_m / 63.0);
        let d_eff = kernels::f16_to_f32(dh);
        let dm_eff = kernels::f16_to_f32(dmh);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let inv_dm = if dm_eff > 0.0 { 1.0 / dm_eff } else { 0.0 };
        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for j in 0..8 {
            ls[j] = (s_sub[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            lm[j] = (m_sub[j] * inv_dm).round().clamp(0.0, 63.0) as u8;
        }
        o[0..2].copy_from_slice(&dh.to_le_bytes());
        o[2..4].copy_from_slice(&dmh.to_le_bytes());
        let sc = &mut o[4..16];
        for j in 0..4 {
            sc[j] = (ls[j] & 63) | ((ls[j + 4] >> 4) << 6);
            sc[j + 4] = (lm[j] & 63) | ((lm[j + 4] >> 4) << 6);
            sc[j + 8] = (ls[j + 4] & 0x0F) | ((lm[j + 4] & 0x0F) << 4);
        }
        let ql = &mut o[16..144];
        for g in 0..4 {
            let d1 = d_eff * ls[2 * g] as f32;
            let m1 = dm_eff * lm[2 * g] as f32;
            let d2 = d_eff * ls[2 * g + 1] as f32;
            let m2 = dm_eff * lm[2 * g + 1] as f32;
            let i1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let i2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
            for l in 0..32 {
                let q1 = ((v[64 * g + l] + m1) * i1).round_ties_even().clamp(0.0, 15.0) as u8;
                let q2 = ((v[64 * g + 32 + l] + m2) * i2).round_ties_even().clamp(0.0, 15.0) as u8;
                ql[32 * g + l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
            }
        }
    }
}

#[inline(never)]
fn quantize_row_q5_k(v_row: &[f32], o_row: &mut [u8]) {
    for (b, o) in o_row.chunks_exact_mut(176).enumerate() {
        let v = &v_row[b * 256..b * 256 + 256];
        let mut s_sub = [0.0f32; 8];
        let mut m_sub = [0.0f32; 8];
        let (mut max_s, mut max_m) = (0.0f32, 0.0f32);
        for j in 0..8 {
            let (mut xmin, mut xmax) = (0.0f32, 0.0f32);
            for l in 0..32 {
                let x = v[32 * j + l];
                if x < xmin { xmin = x; }
                if x > xmax { xmax = x; }
            }
            let s = (xmax - xmin) / 31.0;
            let m = -xmin;
            s_sub[j] = s;
            m_sub[j] = m;
            if s > max_s { max_s = s; }
            if m > max_m { max_m = m; }
        }
        let dh = kops::fp32_to_fp16(max_s / 63.0);
        let dmh = kops::fp32_to_fp16(max_m / 63.0);
        let d_eff = kernels::f16_to_f32(dh);
        let dm_eff = kernels::f16_to_f32(dmh);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let inv_dm = if dm_eff > 0.0 { 1.0 / dm_eff } else { 0.0 };
        let mut ls = [0u8; 8];
        let mut lm = [0u8; 8];
        for j in 0..8 {
            ls[j] = (s_sub[j] * inv_d).round().clamp(0.0, 63.0) as u8;
            lm[j] = (m_sub[j] * inv_dm).round().clamp(0.0, 63.0) as u8;
        }
        o[0..2].copy_from_slice(&dh.to_le_bytes());
        o[2..4].copy_from_slice(&dmh.to_le_bytes());
        let sc = &mut o[4..16];
        for j in 0..4 {
            sc[j] = (ls[j] & 63) | ((ls[j + 4] >> 4) << 6);
            sc[j + 4] = (lm[j] & 63) | ((lm[j + 4] >> 4) << 6);
            sc[j + 8] = (ls[j + 4] & 0x0F) | ((lm[j + 4] & 0x0F) << 4);
        }
        let (qh, ql) = o[16..176].split_at_mut(32);
        qh.fill(0);
        for g in 0..4 {
            let d1 = d_eff * ls[2 * g] as f32;
            let m1 = dm_eff * lm[2 * g] as f32;
            let d2 = d_eff * ls[2 * g + 1] as f32;
            let m2 = dm_eff * lm[2 * g + 1] as f32;
            let i1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
            let i2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
            let m_lo = 1u8 << (2 * g);
            let m_hi = 2u8 << (2 * g);
            for l in 0..32 {
                let q1 = ((v[64 * g + l] + m1) * i1).round_ties_even().clamp(0.0, 31.0) as u8;
                let q2 = ((v[64 * g + 32 + l] + m2) * i2).round_ties_even().clamp(0.0, 31.0) as u8;
                ql[32 * g + l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
                if q1 >= 16 { qh[l] |= m_lo; }
                if q2 >= 16 { qh[l] |= m_hi; }
            }
        }
    }
}

fn dense_cache_target_ty() -> Option<u32> {
    match crate::switches::get("TORC_FITQ2_DENSE_CACHE").as_deref() {
        Some("q6_k") | Some("q6k") | Some("14") => Some(14),
        Some("q5_k") | Some("q5k") | Some("13") => Some(13),
        Some("q4_k") | Some("q4k") | Some("q4k_hq") | Some("12") => Some(12),
        Some("q5_0") | Some("q5") | Some("6") => Some(6),
        Some("q4_0") | Some("q4") | Some("2") => Some(2),
        Some("q8_0") | Some("q8") | Some("8") => Some(8),
        _ => None,
    }
}

/// True when `TORC_FITQ2_DENSE_CACHE=q4k_hq` (uses Q5_K+KLAY on KL-sensitive shared experts & output head, Q4_K+KLAY elsewhere).
fn dense_cache_hq() -> bool {
    matches!(crate::switches::get("TORC_FITQ2_DENSE_CACHE").as_deref(), Some("q4k_hq"))
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn has_i8mm() -> bool {
    static HAS: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::arch::is_aarch64_feature_detected!("i8mm"));
    *HAS
}

/// Target laid-out format for in-RAM promoted FITQ2 routed experts (`TORC_FITQ2_EXP_CACHE=q4_k|q4_0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpFmt {
    Q4KLay,
    Q4X4,
}

#[derive(Clone, Copy, Debug)]
struct ExpCacheCfg {
    fmt: ExpFmt,
    /// Minimum cumulative token hits before promoting an expert (default 8; promotes hot experts, skips cold tail!).
    promote_hits: u32,
    /// Maximum GROSS promoted weight bytes per rank (default 8192 MiB = ~4,700 hottest experts = ~88% of traffic, zero OOM!).
    max_gross_bytes: usize,
    prewarm_n: usize,
    /// Minimum batch size `n` allowed to trigger live synchronous trunk promotion (default 8 when profile-prewarmed, else 1).
    promote_min_n: usize,
}

impl ExpCacheCfg {
    fn from_env() -> Option<Self> {
        let fmt = match crate::switches::get("TORC_FITQ2_EXP_CACHE").as_deref() {
            Some("q4_k") | Some("q4k") | Some("q4k_lay") | Some("12") => ExpFmt::Q4KLay,
            Some("q4_0") | Some("q4") | Some("q4x4") | Some("2") => ExpFmt::Q4X4,
            _ => return None,
        };
        let promote_hits = crate::switches::num::<u32>("TORC_FITQ2_EXP_HITS").unwrap_or(8).max(1);
        let max_mb = crate::switches::num::<usize>("TORC_FITQ2_EXP_MAX_MB").unwrap_or(8192);
        let prewarm_n = crate::switches::num::<usize>("TORC_FITQ2_EXP_PREWARM").unwrap_or(0);
        let has_profile = crate::switches::get("TORC_FITQ2_EXP_PROFILE").is_some_and(|s| !s.is_empty());
        let promote_min_n = crate::switches::num::<usize>("TORC_FITQ2_EXP_PROMOTE_MIN_N")
            .unwrap_or(if has_profile { 8 } else { 1 })
            .max(1);
        Some(Self { fmt, promote_hits, max_gross_bytes: max_mb << 20, prewarm_n, promote_min_n })
    }
}

/// One routed expert's weights: starts as compact `TY_FITQ2`, optionally promoted in-place to 4-row `KLAY`/`Q4X4`.
enum ExpWeights {
    Fitq2(OwnedMat, OwnedMat),
    #[cfg(target_arch = "aarch64")]
    Q4KLay {
        up: Vec<u8>,
        dn: Vec<u8>,
        d_ff: usize,
        lat: usize,
    },
    #[cfg(target_arch = "aarch64")]
    Q4X4 {
        up: Vec<u8>,
        dn: Vec<u8>,
        d_ff: usize,
        lat: usize,
    },
}

struct ExpSlot {
    hits: std::sync::atomic::AtomicU32,
    w: ExpWeights,
}

impl ExpSlot {
    #[inline]
    fn from_fitq2(up: OwnedMat, dn: OwnedMat) -> Self {
        Self { hits: std::sync::atomic::AtomicU32::new(0), w: ExpWeights::Fitq2(up, dn) }
    }
}

/// Directly streams a `TY_FITQ2` matrix (128-row groups) into 4-row laid-out `Q4_K+KLAY` or `Q4_0+Q4X4` bytes
/// with zero intermediate full-matrix allocation.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn promote_fitq2_mat_to_lay(m: &OwnedMat, fmt: ExpFmt) -> Option<Vec<u8>> {
    if m.ty != kernels::TY_FITQ2 {
        return None;
    }
    let view = kernels::fitq2::Fitq2View::parse(&m.data)?;
    if !view.rows_n.is_multiple_of(128)
        || !view.cols_k.is_multiple_of(256)
        || view.rot_out > 128
        || !128usize.is_multiple_of(view.rot_out.max(1))
        || (view.flags & kernels::fitq2::FITQ2_FLAG_REORDER_MASK) != 0
    {
        return None;
    }
    let k = view.cols_k;
    let nb = k / 256;
    let ng = view.rows_n / 128;
    let mut gbuf = vec![0.0f32; 128 * k];
    match fmt {
        ExpFmt::Q4KLay => {
            let rb_src = nb * 144;
            let quad = nb * kernels::neon::q45k_lay_bytes(false);
            let mut out = vec![0u8; (view.rows_n / 4) * quad];
            let mut tmp4 = vec![0u8; 4 * rb_src];
            for g in 0..ng {
                if !kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
                    return None;
                }
                for q4 in 0..32 {
                    for r in 0..4 {
                        let rl = q4 * 4 + r;
                        quantize_row_q4_k(&gbuf[rl * k..(rl + 1) * k], &mut tmp4[r * rb_src..(r + 1) * rb_src]);
                    }
                    let qi = g * 32 + q4;
                    kernels::neon::q45k_lay4(false, &tmp4, rb_src, nb, &mut out[qi * quad..(qi + 1) * quad]);
                }
            }
            advise_hugepage(&out);
            Some(out)
        }
        ExpFmt::Q4X4 => {
            let rb_src = nb * 8 * 18;
            let quad = nb * 8 * kernels::neon::Q4X4_GROUP;
            let mut out = vec![0u8; (view.rows_n / 4) * quad];
            let mut tmp4 = vec![0u8; 4 * rb_src];
            for g in 0..ng {
                if !kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
                    return None;
                }
                for q4 in 0..32 {
                    for r in 0..4 {
                        let rl = q4 * 4 + r;
                        quantize_row_q4_0(&gbuf[rl * k..(rl + 1) * k], &mut tmp4[r * rb_src..(r + 1) * rb_src]);
                    }
                    let qi = g * 32 + q4;
                    kernels::neon::q4_0_repack4(&tmp4, rb_src, nb, &mut out[qi * quad..(qi + 1) * quad]);
                }
            }
            advise_hugepage(&out);
            Some(out)
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn promote_one_expert(up: &OwnedMat, dn: &OwnedMat, fmt: ExpFmt) -> Option<(ExpWeights, usize)> {
    let up_l = promote_fitq2_mat_to_lay(up, fmt)?;
    let dn_l = promote_fitq2_mat_to_lay(dn, fmt)?;
    let gross_bytes = up_l.len() + dn_l.len();
    let w = match fmt {
        ExpFmt::Q4KLay => ExpWeights::Q4KLay { up: up_l, dn: dn_l, d_ff: up.rows, lat: dn.rows },
        ExpFmt::Q4X4 => ExpWeights::Q4X4 { up: up_l, dn: dn_l, d_ff: up.rows, lat: dn.rows },
    };
    Some((w, gross_bytes))
}

#[cfg(target_os = "linux")]
fn trim_allocator() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
    }
    // SAFETY: standard glibc hint to return freed FITQ2 pages to Linux immediately.
    unsafe {
        let _ = malloc_trim(0);
    }
}

#[cfg(not(target_os = "linux"))]
fn trim_allocator() {}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn promote_eligible_slots(
    slots: &mut [ExpSlot],
    active: &[(u32, Vec<(usize, f32)>)],
    cfg: ExpCacheCfg,
    gross_bytes: &mut usize,
    promoted_cnt: &mut usize,
) {
    if *gross_bytes >= cfg.max_gross_bytes {
        return;
    }
    // Sort eligible experts by cumulative hit count descending so hot experts always claim budget first!
    let mut todo: Vec<(u32, usize)> = Vec::new();
    for &(e, _) in active {
        let ei = e as usize;
        if ei < slots.len() && matches!(slots[ei].w, ExpWeights::Fitq2(..)) {
            let h = slots[ei].hits.load(Ordering::Relaxed);
            if h >= cfg.promote_hits {
                todo.push((h, ei));
            }
        }
    }
    if todo.is_empty() {
        return;
    }
    todo.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let est_gross = 1_850_000usize;
    let room = cfg.max_gross_bytes.saturating_sub(*gross_bytes) / est_gross;
    if room == 0 {
        return;
    }
    if todo.len() > room {
        todo.truncate(room);
    }
    let mut built: Vec<Option<(ExpWeights, usize)>> = (0..todo.len()).map(|_| None).collect();
    let bp = SyncPtr::new(&mut built);
    let slots_ref: &[ExpSlot] = slots;
    let todo_ref = &todo;
    let run = |ti: usize| {
        let ei = todo_ref[ti].1;
        if let ExpWeights::Fitq2(ref up, ref dn) = slots_ref[ei].w
            && let Some(res) = promote_one_expert(up, dn, cfg.fmt)
        {
            // SAFETY: each `ti` owns disjoint slot `built[ti]`.
            unsafe { *bp.at(ti) = Some(res) };
        }
    };
    if todo.len() == 1 || crate::pool::in_job() {
        for ti in 0..todo.len() {
            run(ti);
        }
    } else {
        crate::pool::par_for(todo.len(), &run);
    }
    let mut added = 0usize;
    for (ti, (_, ei)) in todo.into_iter().enumerate() {
        if let Some((new_w, gb)) = built[ti].take() {
            slots[ei].w = new_w; // drops old FITQ2 buffers immediately!
            *gross_bytes += gb;
            *promoted_cnt += 1;
            added += 1;
        }
    }
    if added >= 8 {
        trim_allocator();
    }
}

/// Pre-unpacks a `TY_FITQ2` dense matrix into a native ggml format (`Q4_0`/`Q5_0`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`), preserving
/// any DeltaNet `[heads, 3, block] -> [3, heads, block]` output row permutation so CPU/NPU run at DRAM speed.
#[inline(never)]
fn unpack_fitq2_to_ggml(m: &Mat<'_>, target_ty: u32) -> Option<OwnedMat> {
    if m.ty != kernels::TY_FITQ2 {
        return None;
    }
    let view = kernels::fitq2::Fitq2View::parse(m.data)?;
    let (bs, qk) = kernels::dequant::block_geometry(target_ty)?;
    if !view.rows_n.is_multiple_of(128)
        || !view.cols_k.is_multiple_of(qk)
        || view.rot_out > 128
        || !128usize.is_multiple_of(view.rot_out.max(1))
    {
        return None;
    }
    let ob = (view.cols_k / qk) * bs;
    let mut out = vec![0u8; view.rows_n * ob];
    let k = view.cols_k;
    let ng = view.rows_n / 128;
    let op = SyncPtr::new(&mut out);
    crate::pool::par_for(ng, &|g| {
        let mut gbuf = vec![0.0f32; 128 * k];
        if kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
            // SAFETY: each group `g` owns disjoint `128 * ob` bytes in `out`.
            let chunk = unsafe { op.slice(g * 128 * ob, 128 * ob) };
            for rl in 0..128 {
                let row = &gbuf[rl * k..(rl + 1) * k];
                let dst = &mut chunk[rl * ob..(rl + 1) * ob];
                match target_ty {
                    2 => quantize_row_q4_0(row, dst),
                    6 => quantize_row_q5_0(row, dst),
                    8 => quantize_row_q8_0(row, dst),
                    12 => quantize_row_q4_k(row, dst),
                    13 => quantize_row_q5_k(row, dst),
                    14 => quantize_row_q6_k(row, dst),
                    _ => {}
                }
            }
        }
    });
    if (view.flags & kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_24X3) != 0 && view.rows_n.is_multiple_of(72) {
        reorder_rows_24x3(&mut out, view.rows_n, ob);
    } else if (view.flags & kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_12X3) != 0 && view.rows_n.is_multiple_of(36) {
        reorder_rows_12x3(&mut out, view.rows_n, ob);
    }
    advise_hugepage(&out);
    Some(OwnedMat { ty: target_ty, rows: view.rows_n, cols: view.cols_k, data: out })
}

fn build_fitq2_draft_q4(data: &[u8], rows: usize, cols: usize) -> Option<Vec<u8>> {
    let view = kernels::fitq2::Fitq2View::parse(data)?;
    if !rows.is_multiple_of(128) || !cols.is_multiple_of(256) || view.rows_n < rows || view.cols_k != cols {
        return None;
    }
    let ob = (cols / 256) * 144;
    let mut out = vec![0u8; rows * ob];
    let ng = rows / 128;
    let op = SyncPtr::new(&mut out);
    crate::pool::par_for(ng, &|g| {
        let mut gbuf = vec![0f32; 128 * cols];
        if kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
            // SAFETY: each group g owns disjoint [g*128*ob .. (g+1)*128*ob] bytes.
            let dst = unsafe { op.slice(g * 128 * ob, 128 * ob) };
            for rl in 0..128 {
                quantize_row_q4_k(&gbuf[rl * cols..(rl + 1) * cols], &mut dst[rl * ob..(rl + 1) * ob]);
            }
        }
    });
    advise_hugepage(&out);
    Some(out)
}

/// Two-stage exact-certificate output head (`TORC_LM_HEAD_2S=256|512`):
/// Stage 1 projects `x_par = U @ x` and evaluates a compact `Q4_K+KLAY` preview (`18 MiB` at R=256).
/// Stage 2 evaluates exact `head_half` on top-`k0` candidates and exchanges the 8-byte global lower bound `L`.
/// Stage 3 proves every remaining row `s_i + e_perp[i]*||x_perp|| + e_q[i]*||x_par|| <= L` (exact Cauchy-Schwarz)
/// or evaluates only surviving rows (falling back to full `head_half` if survivors > `max_check`).
struct LmHead2S {
    rank: usize,
    dm: usize,
    rows: usize,
    /// Orthonormal basis rows `U[rank, dm]`.
    u: Vec<f32>,
    /// Compact `Q4_K` preview `[rows, (rank/256)*144]` (KLAY-registered on aarch64).
    p_q4k: Vec<u8>,
    /// Exact per-row orthogonal residual norm `||w_i - (w_i U^T) U||_2`.
    e_perp: Vec<f32>,
    /// Exact per-row preview quantization error norm `||p_i - dequant(p_q4k[i])||_2`.
    e_q: Vec<f32>,
    k0: usize,
    max_check: usize,
    mode_faf: bool,
    audit: bool,
    m0: f32,
    kappa: f32,
    calls: u64,
    fast: u64,
    partial: u64,
    fallback: u64,
    checked_rows: u64,
    audit_ok: u64,
    audit_mismatch: u64,
    sum_perp_ratio: f64,
}

fn mgs_orthonormalize(u: &mut [f32], rank: usize, dm: usize) -> usize {
    let mut kept = 0usize;
    for i in 0..rank {
        for pass in 0..2 {
            let _ = pass;
            for j in 0..kept {
                let mut dot = 0.0f64;
                let ri = i * dm;
                let rj = j * dm;
                for c in 0..dm {
                    dot += (u[ri + c] as f64) * (u[rj + c] as f64);
                }
                let d = dot as f32;
                for c in 0..dm {
                    u[ri + c] -= d * u[rj + c];
                }
            }
        }
        let ri = i * dm;
        let mut ss = 0.0f64;
        for c in 0..dm {
            let v = u[ri + c] as f64;
            ss += v * v;
        }
        let nrm = ss.sqrt();
        if nrm > 1e-6 {
            let inv = (1.0 / nrm) as f32;
            let rk = kept * dm;
            if kept != i {
                for c in 0..dm {
                    u[rk + c] = u[ri + c] * inv;
                }
            } else {
                for c in 0..dm {
                    u[ri + c] *= inv;
                }
            }
            kept += 1;
        }
    }
    kept
}

impl LmHead2S {
    fn build(head: &OwnedMat, rank: usize, basis_path: Option<&str>) -> Option<LmHead2S> {
        let rows = head.rows;
        let dm = head.cols;
        if rank == 0 || !rank.is_multiple_of(256) || rank > dm || !rows.is_multiple_of(4) {
            return None;
        }
        let (bs, qk) = kernels::dequant::block_geometry(head.ty)?;
        let rb = (dm / qk) * bs;
        if head.data.len() < rows * rb {
            return None;
        }
        let t0 = std::time::Instant::now();
        let mut u = vec![0.0f32; rank * dm];
        let mut loaded_basis = false;
        if let Some(path) = basis_path
            && let Ok(bytes) = std::fs::read(path)
            && bytes.len() >= rank * dm * 4
        {
            for i in 0..rank * dm {
                u[i] = f32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap());
            }
            if mgs_orthonormalize(&mut u, rank, dm) == rank {
                loaded_basis = true;
            }
        }
        if !loaded_basis {
            // Randomized 2-step subspace iteration on stride-sampled rows of `head` (~0.3s on 8 cores).
            let n_sub = rows.min(4096);
            let stride = (rows / n_sub).max(1);
            let mut w_sub = vec![0.0f32; n_sub * dm];
            let wsp = SyncPtr::new(&mut w_sub);
            let hdata = &head.data;
            let hty = head.ty;
            crate::pool::par_for(n_sub, &|si| {
                let r = si * stride;
                // SAFETY: disjoint row `si` in `w_sub`.
                let dst = unsafe { wsp.slice(si * dm, dm) };
                kops::dequantize(hty, &hdata[r * rb..(r + 1) * rb], dst);
            });
            // Deterministic Rademacher sketch Omega[rank, dm]
            let mut seed: u64 = 0x9E37_79B9_7F4A_7C15 ^ (rows as u64);
            let inv_s = 1.0f32 / (dm as f32).sqrt();
            for v in u.iter_mut() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *v = if (seed & 1) == 0 { inv_s } else { -inv_s };
            }
            let mut y = vec![0.0f32; n_sub * rank];
            for _step in 0..2 {
                let yp = SyncPtr::new(&mut y);
                let u_ro: &[f32] = &u;
                let w_ro: &[f32] = &w_sub;
                crate::pool::par_for(n_sub, &|si| {
                    let wr = &w_ro[si * dm..(si + 1) * dm];
                    let yr = unsafe { yp.slice(si * rank, rank) };
                    for k in 0..rank {
                        yr[k] = kops::dot_f32(wr, &u_ro[k * dm..(k + 1) * dm]);
                    }
                });
                let mut u_next = vec![0.0f32; rank * dm];
                let up = SyncPtr::new(&mut u_next);
                let y_ro: &[f32] = &y;
                crate::pool::par_for(rank, &|k| {
                    let dst = unsafe { up.slice(k * dm, dm) };
                    dst.fill(0.0);
                    for si in 0..n_sub {
                        let c = y_ro[si * rank + k];
                        let wr = &w_ro[si * dm..(si + 1) * dm];
                        for j in 0..dm {
                            dst[j] += c * wr[j];
                        }
                    }
                });
                let kept = mgs_orthonormalize(&mut u_next, rank, dm);
                if kept < rank {
                    return None;
                }
                u = u_next;
            }
        }

        // Project all `rows` of `head` onto `U` -> `Q4_K` preview + exact `(e_perp, e_q)` certificates.
        let p_rb = (rank / 256) * 144;
        let mut p_q4k = vec![0u8; rows * p_rb];
        let mut e_perp = vec![0.0f32; rows];
        let mut e_q = vec![0.0f32; rows];
        let pp = SyncPtr::new(&mut p_q4k);
        let epp = SyncPtr::new(&mut e_perp);
        let eqp = SyncPtr::new(&mut e_q);
        let hdata = &head.data;
        let hty = head.ty;
        let u_ro: &[f32] = &u;
        let chunk = 256usize;
        let n_chunks = rows.div_ceil(chunk);
        crate::pool::par_for(n_chunks, &|ci| {
            let r0 = ci * chunk;
            let r1 = (r0 + chunk).min(rows);
            let mut w_row = vec![0.0f32; dm];
            let mut p_row = vec![0.0f32; rank];
            let mut p_hat = vec![0.0f32; rank];
            for r in r0..r1 {
                kops::dequantize(hty, &hdata[r * rb..(r + 1) * rb], &mut w_row);
                let nw2 = kops::dot_f32(&w_row, &w_row) as f64;
                let mut np2 = 0.0f64;
                for k in 0..rank {
                    let v = kops::dot_f32(&w_row, &u_ro[k * dm..(k + 1) * dm]);
                    p_row[k] = v;
                    np2 += (v as f64) * (v as f64);
                }
                let ep = (nw2 - np2).max(0.0).sqrt() as f32;
                // SAFETY: disjoint row `r` across chunks.
                let pdst = unsafe { pp.slice(r * p_rb, p_rb) };
                quantize_row_q4_k(&p_row, pdst);
                kops::dequantize(12, pdst, &mut p_hat);
                let mut dq2 = 0.0f64;
                for k in 0..rank {
                    let d = (p_row[k] - p_hat[k]) as f64;
                    dq2 += d * d;
                }
                unsafe {
                    *epp.at(r) = ep;
                    *eqp.at(r) = dq2.sqrt() as f32;
                }
            }
        });
        advise_hugepage(&p_q4k);
        #[cfg(target_arch = "aarch64")]
        if crate::repack::klay_on() {
            let _ = crate::repack::register_many_klay(&[(&p_q4k, rows, rank, 12)]);
        }
        let mode_faf = crate::switches::get("TORC_LM_HEAD_2S_MODE").as_deref() == Some("faf");
        let audit = crate::switches::on("TORC_LM_HEAD_2S_AUDIT");
        let k0 = crate::switches::num::<usize>("TORC_LM_HEAD_2S_K0").unwrap_or(128).clamp(16, rows);
        let max_check = crate::switches::num::<usize>("TORC_LM_HEAD_2S_MAX_CHECK").unwrap_or(8192);
        let m0 = crate::switches::get("TORC_LM_HEAD_2S_M0").and_then(|v| v.parse().ok()).unwrap_or(0.5f32);
        let kappa = crate::switches::get("TORC_LM_HEAD_2S_KAPPA").and_then(|v| v.parse().ok()).unwrap_or(0.12f32);
        eprintln!(
            "nemochonk lm_head_2s: built R={rank} ({}, {:.1} MiB Q4_K+KLAY, mode={}, k0={k0}, max_check={max_check}) in {:.2} s",
            if loaded_basis { "basis-file" } else { "w-svd" },
            p_q4k.len() as f64 / 1048576.0,
            if mode_faf { "faf" } else { "exact" },
            t0.elapsed().as_secs_f64(),
        );
        Some(LmHead2S {
            rank,
            dm,
            rows,
            u,
            p_q4k,
            e_perp,
            e_q,
            k0,
            max_check,
            mode_faf,
            audit,
            m0,
            kappa,
            calls: 0,
            fast: 0,
            partial: 0,
            fallback: 0,
            checked_rows: 0,
            audit_ok: 0,
            audit_mismatch: 0,
            sum_perp_ratio: 0.0,
        })
    }

    /// Evaluates exact argmax for a single row (`x[dm]`) locally without TP communication (unit test helper).
    #[cfg(test)]
    fn eval_local_row(
        &mut self,
        x: &[f32],
        head: &OwnedMat,
        row_base: u32,
        global_lb: Option<f32>,
    ) -> ((u32, f32), f32, bool) {
        let dm = self.dm;
        let rank = self.rank;
        let rows = self.rows;
        let (bs, qk) = kernels::dequant::block_geometry(head.ty).unwrap();
        let rb = (dm / qk) * bs;

        let mut x_par = vec![0.0f32; rank];
        let nx2 = kops::dot_f32(x, x) as f64;
        let mut nxp2 = 0.0f64;
        for k in 0..rank {
            let v = kops::dot_f32(x, &self.u[k * dm..(k + 1) * dm]);
            x_par[k] = v;
            nxp2 += (v as f64) * (v as f64);
        }
        let nx_par = nxp2.sqrt() as f32;
        let nx_perp = (nx2 - nxp2).max(0.0).sqrt() as f32;
        let perp_ratio = if nx2 > 0.0 { (nx_perp as f64) / nx2.sqrt() } else { 0.0 };
        self.sum_perp_ratio += perp_ratio;

        // Stage 1: fast Q4_K+KLAY preview across all `rows`
        let mut scores = vec![0.0f32; rows];
        let p_mat = Mat { ty: 12, rows, cols: rank, data: &self.p_q4k };
        mm_group_cpu(&mut [(p_mat, &mut scores)], &x_par, rank, 1);

        // Stage 2: top-k0 exact rows from `head`
        let mut idx: Vec<(f32, usize)> = scores.iter().enumerate().map(|(i, &s)| (s, i)).collect();
        let k0 = self.k0.min(rows);
        idx.select_nth_unstable_by(k0 - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let thr = idx[k0 - 1].0;
        let mut top_ids: Vec<usize> = idx[..k0].iter().map(|&(_, i)| i).collect();
        top_ids.sort_unstable();

        let mut xq = Q8::new(dm / QK);
        let need_g = matches!(head.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39);
        let need_k = matches!(head.ty, 10..=14 | 16..=18 | 21..=23 | 29);
        quant_f32_to_q8_mode(x, dm, 1, &mut xq, need_k, need_g);
        let xqv = xq.view();

        let mut best_val = f32::NEG_INFINITY;
        let mut best_idx = 0usize;
        for &r in &top_ids {
            let mut one = [0.0f32; 1];
            crate::moe::dot_rows(head.ty, &head.data[r * rb..(r + 1) * rb], rb, xqv, &mut one);
            if one[0] > best_val || (one[0] == best_val && r < best_idx) {
                best_val = one[0];
                best_idx = r;
            }
        }
        let lb = global_lb.map_or(best_val, |g| g.max(best_val));
        self.calls += 1;

        if self.mode_faf {
            let ok = (lb - thr) > (self.m0 + self.kappa * nx_perp);
            if ok {
                self.fast += 1;
                self.checked_rows += k0 as u64;
                if self.audit {
                    let mut full_lg = vec![0.0f32; rows];
                    mm_group_cpu(&mut [(head.as_mat(), &mut full_lg)], x, dm, 1);
                    let bi = crate::ops::argmax(&full_lg) as usize;
                    if bi == best_idx {
                        self.audit_ok += 1;
                    } else {
                        self.audit_mismatch += 1;
                    }
                }
                return ((row_base + best_idx as u32, best_val), nx_perp, false);
            }
            self.fallback += 1;
            self.checked_rows += rows as u64;
            let mut full_lg = vec![0.0f32; rows];
            mm_group_cpu(&mut [(head.as_mat(), &mut full_lg)], x, dm, 1);
            let bi = crate::ops::argmax(&full_lg) as usize;
            return ((row_base + bi as u32, full_lg[bi]), nx_perp, true);
        }

        // Exact Cauchy-Schwarz certificate: collect every row outside `top_ids` whose exact UB > lb
        let mut survivors: Vec<usize> = Vec::new();
        for i in 0..rows {
            let ub = scores[i] + self.e_perp[i] * nx_perp + self.e_q[i] * nx_par + 1e-3;
            if ub > lb && top_ids.binary_search(&i).is_err() {
                survivors.push(i);
            }
        }
        if survivors.is_empty() {
            self.fast += 1;
            self.checked_rows += k0 as u64;
            return ((row_base + best_idx as u32, best_val), nx_perp, false);
        }
        if survivors.len() <= self.max_check {
            self.partial += 1;
            self.checked_rows += (k0 + survivors.len()) as u64;
            let n_surv = survivors.len();
            let mut vals = vec![0.0f32; n_surv];
            let vp = SyncPtr::new(&mut vals);
            let sref = &survivors;
            let hdata = &head.data;
            let hty = head.ty;
            let chunk = n_surv.div_ceil(16).max(32);
            crate::pool::par_for_token(n_surv.div_ceil(chunk), &|ci| {
                let a = ci * chunk;
                let b = (a + chunk).min(n_surv);
                let dst = unsafe { vp.slice(a, b - a) };
                for (j, &r) in sref[a..b].iter().enumerate() {
                    let mut one = [0.0f32; 1];
                    crate::moe::dot_rows(hty, &hdata[r * rb..(r + 1) * rb], rb, xqv, &mut one);
                    dst[j] = one[0];
                }
            });
            for (j, &r) in survivors.iter().enumerate() {
                let v = vals[j];
                if v > best_val || (v == best_val && r < best_idx) {
                    best_val = v;
                    best_idx = r;
                }
            }
            return ((row_base + best_idx as u32, best_val), nx_perp, false);
        }
        // Full exact fallback
        self.fallback += 1;
        self.checked_rows += rows as u64;
        let mut full_lg = vec![0.0f32; rows];
        mm_group_cpu(&mut [(head.as_mat(), &mut full_lg)], x, dm, 1);
        let bi = crate::ops::argmax(&full_lg) as usize;
        ((row_base + bi as u32, full_lg[bi]), nx_perp, true)
    }

    fn eval_tp_argmax(
        &mut self,
        x_head: &[f32],
        n_rows: usize,
        head: &OwnedMat,
        comm: &mut crate::tp::TpComm,
    ) -> Result<Vec<u32>> {
        let dm = self.dm;
        let row_base = (comm.cfg.rank * self.rows) as u32;
        // Pass 1: fast top-k0 shortlist across all `n_rows`, then 1 tiny 8B/row RDMA reduce to tighten global lower bound `L`!
        let rank = self.rank;
        let rows = self.rows;
        let (bs, qk) = kernels::dequant::block_geometry(head.ty).unwrap();
        let rb = (dm / qk) * bs;

        let mut x_par_all = vec![0.0f32; n_rows * rank];
        let mut nx_par_all = vec![0.0f32; n_rows];
        let mut nx_perp_all = vec![0.0f32; n_rows];
        for r in 0..n_rows {
            let xr = &x_head[r * dm..(r + 1) * dm];
            let nx2 = kops::dot_f32(xr, xr) as f64;
            let mut nxp2 = 0.0f64;
            for k in 0..rank {
                let v = kops::dot_f32(xr, &self.u[k * dm..(k + 1) * dm]);
                x_par_all[r * rank + k] = v;
                nxp2 += (v as f64) * (v as f64);
            }
            nx_par_all[r] = nxp2.sqrt() as f32;
            nx_perp_all[r] = (nx2 - nxp2).max(0.0).sqrt() as f32;
            if nx2 > 0.0 {
                self.sum_perp_ratio += (nx_perp_all[r] as f64) / nx2.sqrt();
            }
        }
        let mut scores_all = vec![0.0f32; n_rows * rows];
        let p_mat = Mat { ty: 12, rows, cols: rank, data: &self.p_q4k };
        mm_group_cpu(&mut [(p_mat, &mut scores_all)], &x_par_all, rank, n_rows);

        let k0 = self.k0.min(rows);
        let mut xq_all = Q8::new(n_rows * (dm / QK));
        let need_g = matches!(head.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39);
        let need_k = matches!(head.ty, 10..=14 | 16..=18 | 21..=23 | 29);
        quant_f32_to_q8_mode(x_head, dm, n_rows, &mut xq_all, need_k, need_g);

        let mut stage2_best = Vec::with_capacity(n_rows);
        let mut top_ids_all: Vec<Vec<usize>> = Vec::with_capacity(n_rows);
        let mut thr_all = Vec::with_capacity(n_rows);
        let nb = dm / QK;
        for r in 0..n_rows {
            let sl = &scores_all[r * rows..(r + 1) * rows];
            let mut idx: Vec<(f32, usize)> = sl.iter().enumerate().map(|(i, &s)| (s, i)).collect();
            idx.select_nth_unstable_by(k0 - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            thr_all.push(idx[k0 - 1].0);
            let mut top_ids: Vec<usize> = idx[..k0].iter().map(|&(_, i)| i).collect();
            top_ids.sort_unstable();
            let xqv = xq_all.view().sub(r * nb..(r + 1) * nb);
            let mut best_val = f32::NEG_INFINITY;
            let mut best_idx = 0usize;
            for &id in &top_ids {
                let mut one = [0.0f32; 1];
                crate::moe::dot_rows(head.ty, &head.data[id * rb..(id + 1) * rb], rb, xqv, &mut one);
                if one[0] > best_val || (one[0] == best_val && id < best_idx) {
                    best_val = one[0];
                    best_idx = id;
                }
            }
            stage2_best.push((row_base + best_idx as u32, best_val));
            top_ids_all.push(top_ids);
        }
        // Global lower bound `L_global[r]` across both TP ranks (only 8 bytes/row!)
        let global_stage2 = comm.reduce_argmax_rows(&stage2_best)?;

        // Stage 3: certify or check survivors independently on each rank
        let mut final_best = stage2_best;
        for r in 0..n_rows {
            self.calls += 1;
            let lb = global_stage2[r].1;
            let nx_perp = nx_perp_all[r];
            let nx_par = nx_par_all[r];
            let xr = &x_head[r * dm..(r + 1) * dm];
            let xqv = xq_all.view().sub(r * nb..(r + 1) * nb);
            if self.mode_faf {
                if (lb - thr_all[r]) > (self.m0 + self.kappa * nx_perp) {
                    self.fast += 1;
                    self.checked_rows += k0 as u64;
                    if self.audit {
                        let mut full_lg = vec![0.0f32; rows];
                        mm_group_cpu(&mut [(head.as_mat(), &mut full_lg)], xr, dm, 1);
                        let bi = crate::ops::argmax(&full_lg) as usize;
                        if row_base + bi as u32 == final_best[r].0 || full_lg[bi] <= lb {
                            self.audit_ok += 1;
                        } else {
                            self.audit_mismatch += 1;
                        }
                    }
                    continue;
                }
                self.fallback += 1;
                self.checked_rows += rows as u64;
                let mut full_lg = vec![0.0f32; rows];
                mm_group_cpu(&mut [(head.as_mat(), &mut full_lg)], xr, dm, 1);
                let bi = crate::ops::argmax(&full_lg) as usize;
                final_best[r] = (row_base + bi as u32, full_lg[bi]);
                continue;
            }
            let sl = &scores_all[r * rows..(r + 1) * rows];
            let top_ids = &top_ids_all[r];
            let mut survivors: Vec<usize> = Vec::new();
            for i in 0..rows {
                let ub = sl[i] + self.e_perp[i] * nx_perp + self.e_q[i] * nx_par + 1e-3;
                if ub > lb && top_ids.binary_search(&i).is_err() {
                    survivors.push(i);
                }
            }
            if survivors.is_empty() {
                self.fast += 1;
                self.checked_rows += k0 as u64;
            } else if survivors.len() <= self.max_check {
                self.partial += 1;
                self.checked_rows += (k0 + survivors.len()) as u64;
                let n_surv = survivors.len();
                let mut vals = vec![0.0f32; n_surv];
                let vp = SyncPtr::new(&mut vals);
                let sref = &survivors;
                let hdata = &head.data;
                let hty = head.ty;
                let chunk = n_surv.div_ceil(16).max(32);
                crate::pool::par_for_token(n_surv.div_ceil(chunk), &|ci| {
                    let a = ci * chunk;
                    let b = (a + chunk).min(n_surv);
                    let dst = unsafe { vp.slice(a, b - a) };
                    for (j, &id) in sref[a..b].iter().enumerate() {
                        let mut one = [0.0f32; 1];
                        crate::moe::dot_rows(hty, &hdata[id * rb..(id + 1) * rb], rb, xqv, &mut one);
                        dst[j] = one[0];
                    }
                });
                let (mut cur_id, mut cur_v) = final_best[r];
                for (j, &id) in survivors.iter().enumerate() {
                    let v = vals[j];
                    let gid = row_base + id as u32;
                    if v > cur_v || (v == cur_v && gid < cur_id) {
                        cur_v = v;
                        cur_id = gid;
                    }
                }
                final_best[r] = (cur_id, cur_v);
            } else {
                self.fallback += 1;
                self.checked_rows += rows as u64;
                let mut full_lg = vec![0.0f32; rows];
                mm_group_cpu(&mut [(head.as_mat(), &mut full_lg)], xr, dm, 1);
                let bi = crate::ops::argmax(&full_lg) as usize;
                final_best[r] = (row_base + bi as u32, full_lg[bi]);
            }
        }
        let merged = comm.reduce_argmax_rows(&final_best)?;
        Ok(merged.into_iter().map(|(id, _)| id).collect())
    }

    fn summary_and_reset(&mut self) -> Option<String> {
        if self.calls == 0 {
            return None;
        }
        let c = self.calls as f64;
        let avg_rows = self.checked_rows as f64 / c;
        let avg_pr = self.sum_perp_ratio / c;
        let aud = if self.audit {
            format!(" audit={}/{}", self.audit_ok, self.audit_ok + self.audit_mismatch)
        } else {
            String::new()
        };
        let s = format!(
            "lm_head_2s(R={},{}): calls={} fast={}({:.1}%) partial={} fallback={}({:.1}%) avg_rows={:.0}/{} perp_ratio={:.3}{aud}",
            self.rank,
            if self.mode_faf { "faf" } else { "exact" },
            self.calls,
            self.fast,
            100.0 * self.fast as f64 / c,
            self.partial,
            self.fallback,
            100.0 * self.fallback as f64 / c,
            avg_rows,
            self.rows,
            avg_pr,
        );
        self.calls = 0;
        self.fast = 0;
        self.partial = 0;
        self.fallback = 0;
        self.checked_rows = 0;
        self.audit_ok = 0;
        self.audit_mismatch = 0;
        self.sum_perp_ratio = 0.0;
        Some(s)
    }
}

#[cfg(target_os = "linux")]
fn release_shadow_pages(buf: &[u8]) -> usize {
    const MADV_DONTNEED: i32 = 4;
    let start = buf.as_ptr() as usize;
    let end = start + buf.len();
    let p0 = (start + 4095) & !4095usize;
    let p1 = end & !4095usize;
    if p1 > p0 {
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
        }
        // SAFETY: interior page-aligned slice of owned anonymous heap allocation; VA stays valid for `repack::find`.
        unsafe {
            if madvise(p0 as *mut core::ffi::c_void, p1 - p0, MADV_DONTNEED) == 0 {
                return p1 - p0;
            }
        }
    }
    0
}

#[cfg(not(target_os = "linux"))]
#[allow(dead_code)]
fn release_shadow_pages(_buf: &[u8]) -> usize {
    0
}

fn maybe_dump_head_x(x_head: &[f32], n_rows: usize, dm: usize, rank: usize) {
    if rank != 0 {
        return;
    }
    static PATH: std::sync::LazyLock<Option<String>> =
        std::sync::LazyLock::new(|| crate::switches::get("TORC_LM_HEAD_2S_DUMP_X").filter(|s| !s.is_empty()));
    static WRITTEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(ref path) = *PATH else { return };
    if WRITTEN.load(Ordering::Relaxed) >= 4096 {
        return;
    }
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let take = n_rows.min(4096usize.saturating_sub(WRITTEN.load(Ordering::Relaxed)));
        if take > 0 {
            let bytes = unsafe { core::slice::from_raw_parts(x_head.as_ptr().cast::<u8>(), take * dm * 4) };
            let _ = f.write_all(bytes);
            WRITTEN.fetch_add(take, Ordering::Relaxed);
        }
    }
}

/// DFlash2 layer-input feature capture buffer.
struct DflashCap {
    targets: Vec<u32>,
    cap: usize,
    rows: Vec<Vec<f32>>,
}

/// Pipeline carry between two machines at layer `split`: the 3 residual streams `[n * 3 * d_model]`.
pub struct Carry {
    pub streams: Vec<f32>,
}

/// Owned byte buffer for a TP-sharded weight (`Mat` view borrows from here).
struct OwnedMat {
    ty: u32,
    rows: usize,
    cols: usize,
    data: Vec<u8>,
}

impl OwnedMat {
    #[inline]
    fn as_mat(&self) -> Mat<'_> {
        Mat { ty: self.ty, rows: self.rows, cols: self.cols, data: &self.data }
    }
}

/// Per-layer TP-sharded dense weights (only populated for `TpMode::Full`).
#[derive(Default)]
struct TpLayerWeights {
    attn_q: Option<OwnedMat>,
    attn_k: Option<OwnedMat>,
    attn_v: Option<OwnedMat>,
    attn_gate: Option<OwnedMat>,
    attn_output: Option<OwnedMat>,
    ffn_up: Option<OwnedMat>,
    ffn_down: Option<OwnedMat>,
    ssm_beta: Option<OwnedMat>,
    ssm_alpha: Option<OwnedMat>,
}

/// Optional load-time pre-unpacked dense weights (`TORC_FITQ2_DENSE_CACHE=q6_k|q5_k|q4_k|q5_0|q4_0|q8_0`) for replicated
/// dense matrices (latent projections, shared experts, unsharded mixers/FFNs in `Smart`/`MoeOnly`, and `blk.40` MTP).
#[derive(Default)]
struct DenseLayerCache {
    attn_q: Option<OwnedMat>,
    attn_k: Option<OwnedMat>,
    attn_v: Option<OwnedMat>,
    attn_gate: Option<OwnedMat>,
    attn_output: Option<OwnedMat>,
    ffn_up: Option<OwnedMat>,
    ffn_down: Option<OwnedMat>,
    ffn_latent_down: Option<OwnedMat>,
    ffn_latent_up: Option<OwnedMat>,
    ffn_up_shexp: Option<OwnedMat>,
    ffn_down_shexp: Option<OwnedMat>,
    mqa_k: Option<OwnedMat>,
    mqa_v: Option<OwnedMat>,
    mtp_eh_proj: Option<OwnedMat>,
    mtp_q: Option<OwnedMat>,
    mtp_output: Option<OwnedMat>,
}

/// Active 2-rank Tensor Parallel state (RDMA primary + tuned TCP fallback).
struct TpState {
    comm: crate::tp::TpComm,
    /// Per-layer RAM-resident sharded routed experts (`experts[l][e]`, FITQ2 or promoted `Q4KLay`/`Q4X4`).
    experts: Vec<Vec<ExpSlot>>,
    /// Per-layer sharded dense weights (`n_layer` entries).
    layers: Vec<TpLayerWeights>,
    /// Vocab-parallel `output.weight` half (`nv / 2` rows).
    head_half: Option<OwnedMat>,
    /// Optional 2-stage exact-certificate output head (`TORC_LM_HEAD_2S`).
    head_2s: Option<LmHead2S>,
}

#[cfg(target_os = "linux")]
fn advise_hugepage(buf: &[u8]) {
    const MADV_HUGEPAGE: i32 = 14;
    unsafe extern "C" {
        fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
    }
    if buf.len() >= 256 * 1024 {
        let p = buf.as_ptr() as usize;
        let aligned = p & !4095usize;
        let len = (p + buf.len()) - aligned;
        // SAFETY: advisory hint only on owned heap buffer.
        unsafe {
            let _ = madvise(aligned as *mut core::ffi::c_void, len, MADV_HUGEPAGE);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_hugepage(_buf: &[u8]) {}

fn slice_fitq2_owned(t: &crate::weights::TensorRef<'_>, r0: usize, r1: usize, new_flags: Option<u32>) -> Result<OwnedMat> {
    if t.t.ty == kernels::TY_FITQ2 {
        let data = kernels::fitq2::slice_fitq2_rows(t.data, r0, r1, new_flags)
            .ok_or_else(|| format::Error(format!("nemochonk tp: failed row slice {} [{r0}..{r1}]", t.t.name)))?;
        Ok(OwnedMat { ty: kernels::TY_FITQ2, rows: r1 - r0, cols: t.shape().0, data })
    } else {
        let rb = t.row_bytes();
        let data = t.data[r0 * rb..r1 * rb].to_vec();
        Ok(OwnedMat { ty: t.t.ty, rows: r1 - r0, cols: t.shape().0, data })
    }
}

fn slice_fitq2_cols_owned(t: &crate::weights::TensorRef<'_>, c0: usize, c1: usize) -> Result<OwnedMat> {
    if t.t.ty == kernels::TY_FITQ2 {
        let data = kernels::fitq2::slice_fitq2_cols(t.data, c0, c1)
            .ok_or_else(|| format::Error(format!("nemochonk tp: failed col slice {} [{c0}..{c1}]", t.t.name)))?;
        Ok(OwnedMat { ty: kernels::TY_FITQ2, rows: t.shape().1, cols: c1 - c0, data })
    } else {
        err(format!("nemochonk tp: col slice requires TY_FITQ2 for {} (ty={})", t.t.name, t.t.ty))
    }
}

fn mm_owned_mat(m: &Mat<'_>, x: &[f32], y: &mut [f32], n: usize) {
    let cols = m.cols;
    let rows = m.rows;
    if m.ty == 0 {
        let w = unsafe { core::slice::from_raw_parts(m.data.as_ptr().cast::<f32>(), rows * cols) };
        let yp = SyncPtr::new(y);
        each(n, &|t| {
            let xr = &x[t * cols..(t + 1) * cols];
            // SAFETY: each token `t` owns disjoint `[t*rows..(t+1)*rows]`.
            let yr = unsafe { yp.slice(t * rows, rows) };
            for r in 0..rows {
                yr[r] = kops::dot_f32(xr, &w[r * cols..(r + 1) * cols]);
            }
        });
    } else {
        mm_group(&mut [(*m, y)], x, cols, n);
    }
}

/// Running NemoChonk model instance.
pub struct Nemo {
    pub h: NemoHp,
    pub w: Weights,
    pub n_ctx: u32,
    hc_head_read: [f32; 3],
    output_norm: Vec<f32>,
    layers: Vec<NLayer>,
    gdp: Vec<Option<GdpState>>,
    mqa: Vec<Option<MqaState>>,
    fattn: Fattn,
    /// Full unsharded head count attention runner (used by rank-0 MTP `blk.40` even under `TpMode::Full`).
    fattn_full: Fattn,
    mtp: Option<MtpLayer>,
    dcap: Option<DflashCap>,
    /// Last trunk final hidden state `out` (`[n * d_model]`) for native MTP seeding.
    pub last_hidden: Vec<f32>,
    /// Optional 2-rank Tensor Parallel runtime + sharded weights.
    tp: Option<TpState>,
    /// Optional load-time pre-unpacked dense weights (`n_layer_all` entries; layers `0..n_layer` + `blk.40` MTP).
    dense_cache: Vec<DenseLayerCache>,
    /// Rank-0 RAM-resident full experts for native MTP layer (`blk.40`) when TP=2 skips `ecache`.
    mtp_experts: Vec<ExpSlot>,
    /// Optional dynamic in-RAM routed-expert promotion config (`TORC_FITQ2_EXP_CACHE=q4_k|q4_0`) & live accounting.
    exp_cache: Option<ExpCacheCfg>,
    exp_promoted_net_bytes: usize,
    exp_promoted_count: usize,
    /// True after `verify_begin()` so the next `OP_FWD` piggybacks verify-save on flag bit 3 (zero extra RDMA RTT).
    verify_armed: bool,
    /// Synchronized multi-turn prompt marks (`OP_MARK_SAVE` / `OP_MARK_LOAD`) for instant Turn-2 restore in TP=2.
    tp_marks: Vec<Option<Vec<f32>>>,
    /// Independent concurrent chat slot states (`ensure_slots` + `forward_batch_slots`).
    slot_gdp: Vec<Vec<Option<GdpState>>>,
    slot_mqa: Vec<Vec<Option<MqaState>>>,
    slot_ctx: u32,
}

fn read3(w: &Weights, name: &str) -> Result<[f32; 3]> {
    let v = w.need(name)?.f32s()?;
    if v.len() != 3 {
        return err(format!("{name}: expected len 3, got {}", v.len()));
    }
    Ok([v[0], v[1], v[2]])
}

fn read9(w: &Weights, name: &str) -> Result<[f32; 9]> {
    let v = w.need(name)?.f32s()?;
    if v.len() != 9 {
        return err(format!("{name}: expected len 9, got {}", v.len()));
    }
    let mut a = [0.0f32; 9];
    a.copy_from_slice(&v);
    Ok(a)
}

impl Nemo {
    pub fn load(path: &str, n_ctx: u32) -> Result<Nemo> {
        // Always enable Q4X4 repacking before Weights::load_with initializes repack::on() (used by MTP draft_q4 & q4_0 cache).
        crate::repack::set_default(true);
        let tp_cfg = crate::tp::TpConfig::from_env();
        let w = if tp_cfg.is_some() {
            // TP=2 holds its own sharded RAM-resident experts (`~13.6 GiB/box` on 1.9bpw, `~18.5 GiB/box` on 3.15bpw),
            // so skip allocating the unsharded 20 GB expert cache!
            Weights::load_with(path, false)?
        } else {
            Weights::load(path)?
        };
        let h = NemoHp::from_meta(&w.file.metadata)?;
        let hc_head_read = read3(&w, "hc_head_read.weight")?;
        let output_norm = w.need("output_norm.weight")?.f32s()?;
        let kvf = crate::attn::kv_switch()?.unwrap_or(KvFmt::I8);
        let ch = h.conv_channels();

        let mut layers = Vec::with_capacity(h.n_layer);
        let mut gdp = Vec::with_capacity(h.n_layer);
        let mut mqa = Vec::with_capacity(h.n_layer);
        let mut moe_groups = Vec::new();

        for l in 0..h.n_layer {
            let lu = l as u32;
            let f = |s: &str| -> Result<Vec<f32>> { w.layer(lu, s)?.f32s() };
            let attn_norm = f("attn_norm.weight")?;
            let hc_attn_read = read3(&w, &format!("blk.{l}.hc_attn_read.weight"))?;
            let hc_attn_write = read3(&w, &format!("blk.{l}.hc_attn_write.weight"))?;
            let hc_attn_mix = read9(&w, &format!("blk.{l}.hc_attn_mix.weight"))?;
            let mixer = if h.is_recr(l) {
                let raw_conv = f("ssm_conv1d.weight")?;
                // GGUF dims `[4, channels]`: element `[tap, c]` is at `c * 4 + tap`
                if raw_conv.len() != 4 * ch {
                    return err(format!("blk.{l}.ssm_conv1d.weight: len {} != {}", raw_conv.len(), 4 * ch));
                }
                gdp.push(Some(GdpState::new(ch, h.ssm_n_group, h.ssm_v_dim, h.ssm_d_state)));
                mqa.push(None);
                MixerWeights::Gdp {
                    conv1d: raw_conv,
                    a: f("ssm_a.weight")?,
                    dt_bias: f("ssm_dt.bias")?,
                    ssm_norm: f("ssm_norm.weight")?,
                }
            } else {
                gdp.push(None);
                mqa.push(Some(MqaState::new(n_ctx as usize, h.head_dim, h.idx_head_dim, kvf)));
                MixerWeights::Mqa {
                    idx_q_norm: f("indexer.q_norm.weight")?,
                    idx_q_norm_b: f("indexer.q_norm.bias")?,
                    idx_k_norm: f("indexer.k_norm.weight")?,
                    idx_k_norm_b: f("indexer.k_norm.bias")?,
                }
            };
            let has_dense = h.ff_len[l] > 0;
            let has_moe = h.ff_exp_len[l] > 0;
            let (ffn_norm, hc_ffn_read, hc_ffn_write, hc_ffn_mix, ffn) = if !has_dense && !has_moe {
                (None, [0.0; 3], [0.0; 3], [0.0; 9], FfnWeights::None)
            } else {
                let fnm = f("ffn_norm.weight")?;
                let hr = read3(&w, &format!("blk.{l}.hc_ffn_read.weight"))?;
                let hw = read3(&w, &format!("blk.{l}.hc_ffn_write.weight"))?;
                let hm = read9(&w, &format!("blk.{l}.hc_ffn_mix.weight"))?;
                if has_moe {
                    let g = w
                        .file
                        .blocks
                        .iter()
                        .find(|b| b.layer == lu && b.kind == BlockKind::Moe && b.experts.is_some())
                        .and_then(|b| b.experts)
                        .ok_or_else(|| format::Error(format!("nemochonk layer {l}: missing MoE record")))?;
                    moe_groups.push(g);
                    let hc_mr = read3(&w, &format!("blk.{l}.hc_moe_read.weight"))?;
                    let pre_n = w.tensor(&format!("blk.{l}.ffn_pre_exp_norm.weight")).map(|t| t.f32s()).transpose()?;
                    (
                        Some(fnm),
                        hr,
                        hw,
                        hm,
                        FfnWeights::Moe {
                            hc_moe_read: hc_mr,
                            pre_exp_norm: pre_n,
                            exp_probs_b: f("exp_probs_b.bias")?,
                            routed_norm: f("ffn_routed_norm.weight")?,
                            group: g,
                        },
                    )
                } else {
                    (Some(fnm), hr, hw, hm, FfnWeights::Dense)
                }
            };
            layers.push(NLayer {
                l: lu,
                attn_norm,
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                mixer,
                ffn_norm,
                hc_ffn_read,
                hc_ffn_write,
                hc_ffn_mix,
                ffn,
            });
        }

        // Load optional native sm125 MTP head (`blk.40.*`)
        let mtp = if h.n_nextn == 1 && w.tensor(&format!("blk.{}.nextn.eh_proj.weight", h.n_layer)).is_some() {
            let lu = h.n_layer as u32;
            let f = |s: &str| -> Result<Vec<f32>> { w.layer(lu, s)?.f32s() };
            let g = w
                .file
                .blocks
                .iter()
                .find(|b| b.layer == lu && b.kind == BlockKind::Moe && b.experts.is_some())
                .and_then(|b| b.experts)
                .ok_or_else(|| format::Error(format!("nemochonk MTP layer {lu}: missing MoE record")))?;
            let draft_vocab = load_draft_vocab(h.n_vocab);
            let mtp_enabled = crate::switches::num::<usize>("TORC_MTP").unwrap_or(0) > 0;
            let is_rank0 = tp_cfg.as_ref().is_none_or(|c| c.rank == 0);
            let want_dv = crate::switches::num::<usize>("TORC_MTP_DRAFT_V").unwrap_or(32768);
            let head_t = w.head()?;
            let (fitq2_draft_q4, fitq2_draft_v) =
                if mtp_enabled && is_rank0 && want_dv > 0 && head_t.t.ty == kernels::TY_FITQ2 {
                    let dv = (want_dv.min(h.n_vocab) / 128) * 128;
                    let t0 = std::time::Instant::now();
                    if let Some(q4) = build_fitq2_draft_q4(head_t.data, dv, h.d_model) {
                        eprintln!(
                            "nemochonk mtp: built FITQ2 Q4_K draft head ({dv}x{}, {:.1} MiB in {:.2} s)",
                            h.d_model,
                            q4.len() as f64 / 1048576.0,
                            t0.elapsed().as_secs_f64()
                        );
                        (Some(q4), dv)
                    } else {
                        (None, 0)
                    }
                } else {
                    (None, 0)
                };
            Some(MtpLayer {
                l: lu,
                enorm: f("nextn.enorm.weight")?,
                hnorm: f("nextn.hnorm.weight")?,
                shared_head_norm: f("nextn.shared_head_norm.weight")?,
                attn_norm: f("attn_norm.weight")?,
                ffn_norm: f("ffn_norm.weight")?,
                pre_exp_norm: w.tensor(&format!("blk.{lu}.ffn_pre_exp_norm.weight")).map(|t| t.f32s()).transpose()?,
                idx_q_norm: f("indexer.q_norm.weight")?,
                idx_q_norm_b: f("indexer.q_norm.bias")?,
                idx_k_norm: f("indexer.k_norm.weight")?,
                idx_k_norm_b: f("indexer.k_norm.bias")?,
                exp_probs_b: f("exp_probs_b.bias")?,
                routed_norm: f("ffn_routed_norm.weight")?,
                group: g,
                mqa: MqaState::new(n_ctx as usize, h.head_dim, h.idx_head_dim, kvf),
                draft_vocab,
                fitq2_draft_q4,
                fitq2_draft_v,
                noted: Vec::new(),
                noted_q4: Vec::new(),
                is_noted: vec![false; h.n_vocab],
            })
        } else {
            None
        };

        let (tp, fattn, mtp_experts, dense_cache) = if let Some(cfg) = tp_cfg {
            let t_tp = std::time::Instant::now();
            let rank = cfg.rank;
            let world = cfg.world;
            if world != 2 || rank >= 2 {
                return err(format!("nemochonk tp: only world=2 supported (got rank={rank} world={world})"));
            }
            let full_tp = cfg.mode == crate::tp::TpMode::Full;
            let smart_tp = cfg.mode == crate::tp::TpMode::Smart;
            let comm = crate::tp::TpComm::connect(cfg)?;

            // 1. Shard all 28 MoE layers' routed experts into RAM-resident half-width slabs via pread (zero mmap bloat).
            let raw_file = std::fs::File::open(path)
                .map_err(|e| format::Error(format!("nemochonk tp open {path}: {e}")))?;
            let mut experts: Vec<Vec<ExpSlot>> = (0..h.n_layer).map(|_| Vec::new()).collect();
            let mut total_exp_bytes: usize = 0;
            for l in 0..h.n_layer {
                let FfnWeights::Moe { group, .. } = layers[l].ffn else { continue };
                let ff_full = h.ff_exp_len[l];
                let half_ff = ff_full / 2;
                let r0 = rank * half_ff;
                let r1 = r0 + half_ff;
                let le = w.layer_experts(group);
                let ne = le.n_expert as usize;
                let pb = le.pack.bytes as usize;
                let base_off = w.file.header.experts.offset + le.first;
                let shape = &le.pack;

                let mut slots_opt: Vec<Option<Result<ExpSlot>>> = (0..ne).map(|_| None).collect();
                let sp = SyncPtr::new(&mut slots_opt);
                let rf = &raw_file;
                #[cfg(not(unix))]
                let w_ro = &w;
                let lat = h.moe_latent;
                crate::pool::par_for(ne, &|e| {
                    let res = (|| -> Result<ExpSlot> {
                        let mut pack = vec![0u8; pb];
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::FileExt;
                            rf.read_exact_at(&mut pack, base_off + (e as u64) * (pb as u64))
                                .map_err(|er| format::Error(format!("tp pread l={l} e={e}: {er}")))?;
                        }
                        #[cfg(not(unix))]
                        {
                            let (p, _) = w_ro.expert(group, e as u32)?;
                            pack.copy_from_slice(p);
                        }
                        let up_raw = shape.up.of(&pack);
                        let dn_raw = shape.down.of(&pack);
                        let up_data = kernels::fitq2::slice_fitq2_rows(up_raw, r0, r1, None)
                            .ok_or_else(|| format::Error(format!("tp slice up l={l} e={e}")))?;
                        let dn_data = kernels::fitq2::slice_fitq2_cols(dn_raw, r0, r1)
                            .ok_or_else(|| format::Error(format!("tp slice dn l={l} e={e}")))?;
                        advise_hugepage(&up_data);
                        advise_hugepage(&dn_data);
                        Ok(ExpSlot::from_fitq2(
                            OwnedMat { ty: kernels::TY_FITQ2, rows: half_ff, cols: lat, data: up_data },
                            OwnedMat { ty: kernels::TY_FITQ2, rows: lat, cols: half_ff, data: dn_data },
                        ))
                    })();
                    // SAFETY: each expert index `e` owns disjoint slot `e`.
                    unsafe { *sp.at(e) = Some(res) };
                });
                let le_vec: Vec<ExpSlot> = slots_opt.into_iter().map(|o| o.unwrap()).collect::<Result<Vec<_>>>()?;
                for slot in &le_vec {
                    if let ExpWeights::Fitq2(ref u, ref d) = slot.w {
                        total_exp_bytes += u.data.len() + d.data.len();
                    }
                }
                experts[l] = le_vec;
            }
            // Release any Linux page cache from the file read so OS memory stays clean
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::io::AsRawFd;
                unsafe extern "C" {
                    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
                }
                unsafe {
                    let _ = posix_fadvise(raw_file.as_raw_fd(), 0, 0, 4 /* POSIX_FADV_DONTNEED */);
                }
            }

            // 2. Shard dense layers in Full TP=2 (all 40 layers) or Smart TP=2 (ONLY the 28 MoE layers' mixers -> ZERO blocking syncs!)
            let mut tp_layers: Vec<TpLayerWeights> = (0..h.n_layer).map(|_| TpLayerWeights::default()).collect();
            let mut total_dense_bytes: usize = 0;
            if full_tp || smart_tp {
                let ng_full = h.ssm_n_group;
                let ng_half = ng_full / 2;
                let h0 = rank * ng_half;
                let h1 = h0 + ng_half;
                let d_s = h.ssm_d_state;
                let v_s = h.ssm_v_dim;
                let r_s = h.ssm_r;
                let ch_half = ng_half * (d_s + d_s * r_s + v_s * r_s);

                for l in 0..h.n_layer {
                    let is_moe_l = matches!(layers[l].ffn, FfnWeights::Moe { .. });
                    if smart_tp && !is_moe_l {
                        continue;
                    }
                    let lu = l as u32;
                    let tl = &mut tp_layers[l];
                    if h.is_recr(l) {
                        let tq = w.layer(lu, "attn_q.weight")?;
                        let tk = w.layer(lu, "attn_k.weight")?;
                        let tv = w.layer(lu, "attn_v.weight")?;
                        let tg = w.layer(lu, "attn_gate.weight")?;
                        let to = w.layer(lu, "attn_output.weight")?;
                        let k_flags = kernels::fitq2::Fitq2View::parse(tk.data)
                            .filter(|v| (v.flags & kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_24X3) != 0)
                            .map(|_| kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_12X3);
                        let v_flags = kernels::fitq2::Fitq2View::parse(tv.data)
                            .filter(|v| (v.flags & kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_24X3) != 0)
                            .map(|_| kernels::fitq2::FITQ2_FLAG_REORDER_DELTANET_12X3);
                        tl.attn_q = Some(slice_fitq2_owned(&tq, h0 * d_s, h1 * d_s, None)?);
                        tl.attn_k = Some(slice_fitq2_owned(&tk, h0 * d_s * r_s, h1 * d_s * r_s, k_flags)?);
                        tl.attn_v = Some(slice_fitq2_owned(&tv, h0 * v_s * r_s, h1 * v_s * r_s, v_flags)?);
                        tl.attn_gate = Some(slice_fitq2_owned(&tg, h0 * v_s, h1 * v_s, None)?);
                        tl.attn_output = Some(slice_fitq2_cols_owned(&to, h0 * v_s, h1 * v_s)?);

                        // Slice tiny ssm_beta ([3*24, dm] -> [3*12, dm]) and ssm_alpha ([24, dm] -> [12, dm])
                        let tb = w.layer(lu, "ssm_beta.weight")?;
                        let rb = tb.row_bytes();
                        let mut b_bytes = Vec::with_capacity(r_s * ng_half * rb);
                        for u in 0..r_s {
                            let s0 = (u * ng_full + h0) * rb;
                            let s1 = (u * ng_full + h1) * rb;
                            b_bytes.extend_from_slice(&tb.data[s0..s1]);
                        }
                        tl.ssm_beta = Some(OwnedMat { ty: tb.t.ty, rows: r_s * ng_half, cols: tb.shape().0, data: b_bytes });
                        let ta = w.layer(lu, "ssm_alpha.weight")?;
                        tl.ssm_alpha = Some(slice_fitq2_owned(&ta, h0, h1, None)?);

                        // Slice conv1d ([4, ch_full] -> [4, ch_half]), a, dt_bias, ssm_norm, and resize GdpState
                        if let MixerWeights::Gdp { conv1d, a, dt_bias, ssm_norm } = &mut layers[l].mixer {
                            let mut c_new = Vec::with_capacity(4 * ch_half);
                            c_new.extend_from_slice(&conv1d[4 * (h0 * d_s)..4 * (h1 * d_s)]);
                            let k_base = ng_full * d_s;
                            for u in 0..r_s {
                                let off = k_base + u * ng_full * d_s;
                                c_new.extend_from_slice(&conv1d[4 * (off + h0 * d_s)..4 * (off + h1 * d_s)]);
                            }
                            let v_base = k_base + r_s * ng_full * d_s;
                            for u in 0..r_s {
                                let off = v_base + u * ng_full * v_s;
                                c_new.extend_from_slice(&conv1d[4 * (off + h0 * v_s)..4 * (off + h1 * v_s)]);
                            }
                            *conv1d = c_new;
                            *a = a[h0..h1].to_vec();
                            *dt_bias = dt_bias[h0..h1].to_vec();
                            *ssm_norm = ssm_norm[h0 * v_s..h1 * v_s].to_vec();
                        }
                        gdp[l] = Some(GdpState::new(ch_half, ng_half, v_s, d_s));
                    } else {
                        let q_half = (h.n_head / 2) * h.head_dim;
                        let qr0 = rank * q_half;
                        let qr1 = qr0 + q_half;
                        let tq = w.layer(lu, "attn_q.weight")?;
                        let to = w.layer(lu, "attn_output.weight")?;
                        tl.attn_q = Some(slice_fitq2_owned(&tq, qr0, qr1, None)?);
                        tl.attn_output = Some(slice_fitq2_cols_owned(&to, qr0, qr1)?);
                    }
                    if full_tp && matches!(layers[l].ffn, FfnWeights::Dense) {
                        let half_ff = h.ff_len[l] / 2;
                        let fr0 = rank * half_ff;
                        let fr1 = fr0 + half_ff;
                        let tu = w.layer(lu, "ffn_up.weight")?;
                        let td = w.layer(lu, "ffn_down.weight")?;
                        tl.ffn_up = Some(slice_fitq2_owned(&tu, fr0, fr1, None)?);
                        tl.ffn_down = Some(slice_fitq2_cols_owned(&td, fr0, fr1)?);
                    }
                    for opt in [
                        &tl.attn_q, &tl.attn_k, &tl.attn_v, &tl.attn_gate, &tl.attn_output,
                        &tl.ffn_up, &tl.ffn_down, &tl.ssm_beta, &tl.ssm_alpha,
                    ] {
                        if let Some(om) = opt {
                            total_dense_bytes += om.data.len();
                        }
                    }
                }
            }

            let head = w.head()?;
            let nv_half = head.shape().1 / 2;
            let mut head_half = Some(slice_fitq2_owned(&head, rank * nv_half, (rank + 1) * nv_half, None)?);
            eprintln!(
                "nemochonk tp: rank {rank}/2 sharded experts {:.1} MiB + dense {:.1} MiB in {:.2} s",
                total_exp_bytes as f64 / 1048576.0,
                total_dense_bytes as f64 / 1048576.0,
                t_tp.elapsed().as_secs_f64()
            );

            // Optional load-time dense FITQ2 -> ggml cache (`TORC_FITQ2_DENSE_CACHE=q6_k|q5_k|q4_k|q4k_hq|q5_0|q4_0|q8_0`)
            let mut dense_cache: Vec<DenseLayerCache> = (0..h.n_layer_all).map(|_| DenseLayerCache::default()).collect();
            if let Some(tty) = dense_cache_target_ty() {
                let hq = dense_cache_hq();
                let hq_ty = if hq { 13u32 } else { tty };
                let t_dc = std::time::Instant::now();
                let mut dc_bytes = 0usize;
                let mut conv = |om: &mut Option<OwnedMat>, target: u32| {
                    if let Some(ref cur) = *om
                        && let Some(new_m) = unpack_fitq2_to_ggml(&cur.as_mat(), target)
                    {
                        dc_bytes += new_m.data.len();
                        *om = Some(new_m);
                    }
                };
                for tl in &mut tp_layers {
                    conv(&mut tl.attn_q, tty);
                    conv(&mut tl.attn_k, tty);
                    conv(&mut tl.attn_v, tty);
                    conv(&mut tl.attn_gate, tty);
                    conv(&mut tl.attn_output, tty);
                    conv(&mut tl.ffn_up, tty);
                    conv(&mut tl.ffn_down, tty);
                }
                conv(&mut head_half, hq_ty);
                let conv_w = |name: &str, target: u32, bytes: &mut usize| -> Option<OwnedMat> {
                    let t = w.tensor(name)?;
                    let om = unpack_fitq2_to_ggml(&Mat::of(&t), target)?;
                    *bytes += om.data.len();
                    Some(om)
                };
                for l in 0..h.n_layer {
                    let lu = l as u32;
                    let dc = &mut dense_cache[l];
                    let sharded_mixer = tp_layers[l].attn_q.is_some();
                    if !sharded_mixer {
                        dc.attn_q = conv_w(&format!("blk.{lu}.attn_q.weight"), tty, &mut dc_bytes);
                        dc.attn_output = conv_w(&format!("blk.{lu}.attn_output.weight"), tty, &mut dc_bytes);
                        if h.is_recr(l) {
                            dc.attn_k = conv_w(&format!("blk.{lu}.attn_k.weight"), tty, &mut dc_bytes);
                            dc.attn_v = conv_w(&format!("blk.{lu}.attn_v.weight"), tty, &mut dc_bytes);
                            dc.attn_gate = conv_w(&format!("blk.{lu}.attn_gate.weight"), tty, &mut dc_bytes);
                        }
                    }
                    if matches!(layers[l].ffn, FfnWeights::Dense) && tp_layers[l].ffn_up.is_none() {
                        dc.ffn_up = conv_w(&format!("blk.{lu}.ffn_up.weight"), tty, &mut dc_bytes);
                        dc.ffn_down = conv_w(&format!("blk.{lu}.ffn_down.weight"), tty, &mut dc_bytes);
                    }
                    dc.ffn_latent_down = conv_w(&format!("blk.{lu}.ffn_latent_down.weight"), tty, &mut dc_bytes);
                    dc.ffn_latent_up = conv_w(&format!("blk.{lu}.ffn_latent_up.weight"), tty, &mut dc_bytes);
                    dc.ffn_up_shexp = conv_w(&format!("blk.{lu}.ffn_up_shexp.weight"), hq_ty, &mut dc_bytes);
                    dc.ffn_down_shexp = conv_w(&format!("blk.{lu}.ffn_down_shexp.weight"), hq_ty, &mut dc_bytes);
                    if !h.is_recr(l) {
                        dc.mqa_k = conv_w(&format!("blk.{lu}.attn_k.weight"), tty, &mut dc_bytes);
                        dc.mqa_v = conv_w(&format!("blk.{lu}.attn_v.weight"), tty, &mut dc_bytes);
                    }
                }
                if rank == 0 && mtp.is_some() {
                    let lu = h.n_layer as u32;
                    let dc = &mut dense_cache[h.n_layer];
                    dc.mtp_eh_proj = conv_w(&format!("blk.{lu}.nextn.eh_proj.weight"), tty, &mut dc_bytes);
                    dc.mtp_q = conv_w(&format!("blk.{lu}.attn_q.weight"), tty, &mut dc_bytes);
                    dc.mtp_output = conv_w(&format!("blk.{lu}.attn_output.weight"), tty, &mut dc_bytes);
                    dc.mqa_k = conv_w(&format!("blk.{lu}.attn_k.weight"), tty, &mut dc_bytes);
                    dc.mqa_v = conv_w(&format!("blk.{lu}.attn_v.weight"), tty, &mut dc_bytes);
                    dc.ffn_latent_down = conv_w(&format!("blk.{lu}.ffn_latent_down.weight"), tty, &mut dc_bytes);
                    dc.ffn_latent_up = conv_w(&format!("blk.{lu}.ffn_latent_up.weight"), tty, &mut dc_bytes);
                    dc.ffn_up_shexp = conv_w(&format!("blk.{lu}.ffn_up_shexp.weight"), hq_ty, &mut dc_bytes);
                    dc.ffn_down_shexp = conv_w(&format!("blk.{lu}.ffn_down_shexp.weight"), hq_ty, &mut dc_bytes);
                }
                #[cfg(target_arch = "aarch64")]
                {
                    let mut all_klay: Vec<(&[u8], usize, usize, u32)> = Vec::new();
                    let mut all_q4: Vec<(&[u8], usize, usize)> = Vec::new();
                    fn push_om<'a>(
                        all_klay: &mut Vec<(&'a [u8], usize, usize, u32)>,
                        all_q4: &mut Vec<(&'a [u8], usize, usize)>,
                        om: &'a Option<OwnedMat>,
                    ) {
                        if let Some(m) = om
                            && m.rows.is_multiple_of(4)
                        {
                            if matches!(m.ty, 12 | 13 | 14) {
                                all_klay.push((&m.data, m.rows, m.cols, m.ty));
                            } else if m.ty == 2 {
                                all_q4.push((&m.data, m.rows, m.cols));
                            }
                        }
                    }
                    for tl in &tp_layers {
                        push_om(&mut all_klay, &mut all_q4, &tl.attn_q);
                        push_om(&mut all_klay, &mut all_q4, &tl.attn_k);
                        push_om(&mut all_klay, &mut all_q4, &tl.attn_v);
                        push_om(&mut all_klay, &mut all_q4, &tl.attn_gate);
                        push_om(&mut all_klay, &mut all_q4, &tl.attn_output);
                        push_om(&mut all_klay, &mut all_q4, &tl.ffn_up);
                        push_om(&mut all_klay, &mut all_q4, &tl.ffn_down);
                    }
                    push_om(&mut all_klay, &mut all_q4, &head_half);
                    for dc in &dense_cache {
                        push_om(&mut all_klay, &mut all_q4, &dc.attn_q);
                        push_om(&mut all_klay, &mut all_q4, &dc.attn_k);
                        push_om(&mut all_klay, &mut all_q4, &dc.attn_v);
                        push_om(&mut all_klay, &mut all_q4, &dc.attn_gate);
                        push_om(&mut all_klay, &mut all_q4, &dc.attn_output);
                        push_om(&mut all_klay, &mut all_q4, &dc.ffn_up);
                        push_om(&mut all_klay, &mut all_q4, &dc.ffn_down);
                        push_om(&mut all_klay, &mut all_q4, &dc.ffn_latent_down);
                        push_om(&mut all_klay, &mut all_q4, &dc.ffn_latent_up);
                        push_om(&mut all_klay, &mut all_q4, &dc.ffn_up_shexp);
                        push_om(&mut all_klay, &mut all_q4, &dc.ffn_down_shexp);
                        push_om(&mut all_klay, &mut all_q4, &dc.mqa_k);
                        push_om(&mut all_klay, &mut all_q4, &dc.mqa_v);
                        push_om(&mut all_klay, &mut all_q4, &dc.mtp_eh_proj);
                        push_om(&mut all_klay, &mut all_q4, &dc.mtp_q);
                        push_om(&mut all_klay, &mut all_q4, &dc.mtp_output);
                    }
                    if let Some(ref mtp_l) = mtp
                        && let Some(ref dq4) = mtp_l.fitq2_draft_q4
                        && mtp_l.fitq2_draft_v.is_multiple_of(4)
                    {
                        all_klay.push((dq4.as_slice(), mtp_l.fitq2_draft_v, h.d_model, 12));
                    }
                    if !all_klay.is_empty() && crate::repack::klay_on() {
                        let kb = crate::repack::register_many_klay(&all_klay);
                        eprintln!("nemochonk dense-cache: klay ty={tty}{} repacked {:.1} MiB", if hq { "+q5k_hq" } else { "" }, kb as f64 / 1048576.0);
                    }
                    if !all_q4.is_empty() && crate::repack::on() {
                        let kb = crate::repack::register_many(&all_q4);
                        eprintln!("nemochonk dense-cache: Q4X4 repacked {:.1} MiB", kb as f64 / 1048576.0);
                    }
                }
                eprintln!(
                    "nemochonk dense-cache: unpacked ty={tty}{} ({:.1} MiB) in {:.2} s",
                    if hq { "+q5k_hq" } else { "" },
                    dc_bytes as f64 / 1048576.0,
                    t_dc.elapsed().as_secs_f64()
                );
            }

            let head_2s_rank = crate::switches::num::<usize>("TORC_LM_HEAD_2S").map(|v| if v == 1 { 256 } else { v }).unwrap_or(0);
            let head_2s_basis = crate::switches::get("TORC_LM_HEAD_2S_BASIS").filter(|s| !s.is_empty());
            let head_2s = if head_2s_rank > 0 {
                head_half.as_ref().and_then(|hh| LmHead2S::build(hh, head_2s_rank, head_2s_basis.as_deref()))
            } else {
                None
            };
            let tp_state = TpState { comm, experts, layers: tp_layers, head_half, head_2s };
            // Upload this rank's dense matrices (sharded + replicated from dense_cache/file) onto Hexagon NPU!
            {
                let mut npu_mats: Vec<Mat<'_>> = Vec::new();
                for l in 0..h.n_layer {
                    let tl = &tp_state.layers[l];
                    let dc = &dense_cache[l];
                    let lu = l as u32;
                    for (sh, cached, name) in [
                        (&tl.attn_q, &dc.attn_q, "attn_q.weight"),
                        (&tl.attn_output, &dc.attn_output, "attn_output.weight"),
                        (&tl.ffn_up, &dc.ffn_up, "ffn_up.weight"),
                        (&tl.ffn_down, &dc.ffn_down, "ffn_down.weight"),
                    ] {
                        if let Some(om) = sh {
                            npu_mats.push(om.as_mat());
                        } else if let Some(om) = cached {
                            npu_mats.push(om.as_mat());
                        } else if let Some(t) = w.tensor(&format!("blk.{lu}.{name}")) {
                            npu_mats.push(Mat::of(&t));
                        }
                    }
                    if h.is_recr(l) {
                        for (sh, cached, name) in [
                            (&tl.attn_k, &dc.attn_k, "attn_k.weight"),
                            (&tl.attn_v, &dc.attn_v, "attn_v.weight"),
                            (&tl.attn_gate, &dc.attn_gate, "attn_gate.weight"),
                        ] {
                            if let Some(om) = sh {
                                npu_mats.push(om.as_mat());
                            } else if let Some(om) = cached {
                                npu_mats.push(om.as_mat());
                            } else if let Some(t) = w.tensor(&format!("blk.{lu}.{name}")) {
                                npu_mats.push(Mat::of(&t));
                            }
                        }
                    }
                    for (cached, name) in [
                        (&dc.ffn_latent_down, "ffn_latent_down.weight"),
                        (&dc.ffn_latent_up, "ffn_latent_up.weight"),
                        (&dc.ffn_up_shexp, "ffn_up_shexp.weight"),
                        (&dc.ffn_down_shexp, "ffn_down_shexp.weight"),
                    ] {
                        if let Some(om) = cached {
                            npu_mats.push(om.as_mat());
                        } else if let Some(t) = w.tensor(&format!("blk.{lu}.{name}")) {
                            npu_mats.push(Mat::of(&t));
                        }
                    }
                    if h.is_recr(l) {
                        for (sh, name) in [(&tl.ssm_beta, "ssm_beta.weight"), (&tl.ssm_alpha, "ssm_alpha.weight")] {
                            if let Some(om) = sh {
                                npu_mats.push(om.as_mat());
                            } else if let Some(t) = w.tensor(&format!("blk.{lu}.{name}")) {
                                npu_mats.push(Mat::of(&t));
                            }
                        }
                    } else {
                        for (cached, name) in [(&dc.mqa_k, "attn_k.weight"), (&dc.mqa_v, "attn_v.weight")] {
                            if let Some(om) = cached {
                                npu_mats.push(om.as_mat());
                            } else if let Some(t) = w.tensor(&format!("blk.{lu}.{name}")) {
                                npu_mats.push(Mat::of(&t));
                            }
                        }
                        for name in ["indexer.attn_k.weight", "indexer.attn_q_b.weight", "indexer.proj.weight"] {
                            if let Some(t) = w.tensor(&format!("blk.{lu}.{name}")) {
                                npu_mats.push(Mat::of(&t));
                            }
                        }
                    }
                    if matches!(layers[l].ffn, FfnWeights::Moe { .. })
                        && let Some(t) = w.tensor(&format!("blk.{lu}.ffn_gate_inp.weight"))
                    {
                        npu_mats.push(Mat::of(&t));
                    }
                }
                crate::npu::load_mats(&npu_mats);
            }
            // Reclaim dead duplicate `Q4_K`/`Q5_K`/`Q6_K` dense source pages on Linux once NPU upload + KLAY repack finished!
            #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
            if crate::repack::klay_on()
                && crate::switches::get("TORC_FITQ2_DENSE_DROP_SRC").as_deref() != Some("0")
                && crate::switches::num::<usize>("TORC_RC").unwrap_or(64).is_multiple_of(4)
            {
                let mut reclaimed = 0usize;
                let mut drop_if_klay = |om: &Option<OwnedMat>| {
                    if let Some(m) = om
                        && matches!(m.ty, 12 | 13 | 14)
                        && m.rows.is_multiple_of(64)
                        && crate::repack::find(&m.data, m.rows).is_some()
                    {
                        reclaimed += release_shadow_pages(&m.data);
                    }
                };
                for tl in &tp_state.layers {
                    drop_if_klay(&tl.attn_q);
                    drop_if_klay(&tl.attn_k);
                    drop_if_klay(&tl.attn_v);
                    drop_if_klay(&tl.attn_gate);
                    drop_if_klay(&tl.attn_output);
                    drop_if_klay(&tl.ffn_up);
                    drop_if_klay(&tl.ffn_down);
                }
                for dc in &dense_cache {
                    drop_if_klay(&dc.attn_q);
                    drop_if_klay(&dc.attn_k);
                    drop_if_klay(&dc.attn_v);
                    drop_if_klay(&dc.attn_gate);
                    drop_if_klay(&dc.attn_output);
                    drop_if_klay(&dc.ffn_up);
                    drop_if_klay(&dc.ffn_down);
                    drop_if_klay(&dc.ffn_latent_down);
                    drop_if_klay(&dc.ffn_latent_up);
                    drop_if_klay(&dc.ffn_up_shexp);
                    drop_if_klay(&dc.ffn_down_shexp);
                    drop_if_klay(&dc.mqa_k);
                    drop_if_klay(&dc.mqa_v);
                    drop_if_klay(&dc.mtp_eh_proj);
                    drop_if_klay(&dc.mtp_q);
                    drop_if_klay(&dc.mtp_output);
                }
                if tp_state.head_2s.is_none() {
                    drop_if_klay(&tp_state.head_half);
                }
                if let Some(ref mtp_l) = mtp
                    && let Some(ref dq4) = mtp_l.fitq2_draft_q4
                    && mtp_l.fitq2_draft_v.is_multiple_of(64)
                    && crate::repack::find(dq4.as_slice(), mtp_l.fitq2_draft_v).is_some()
                {
                    reclaimed += release_shadow_pages(dq4.as_slice());
                }
                if reclaimed > 0 {
                    eprintln!("nemochonk dense-cache: reclaimed {:.1} MiB dead pre-KLAY source pages", reclaimed as f64 / 1048576.0);
                }
            }
            let nh_local = if full_tp || smart_tp { h.n_head / 2 } else { h.n_head };
            let fa = Fattn::new(nh_local, 1, h.head_dim, Some(1.0 / (h.head_dim as f32).sqrt()), 0);
            // Cache blk.40 (MTP) experts in RAM on rank 0 when TORC_MTP > 0 (~330 MiB) so drafting has zero NVMe reads.
            let mut mtp_exps: Vec<ExpSlot> = Vec::new();
            let want_mtp = crate::switches::get("TORC_MTP").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) > 0;
            if rank == 0 && want_mtp && let Some(ref mtp_l) = mtp {
                let le = w.layer_experts(mtp_l.group);
                let ne = le.n_expert as usize;
                let pb = le.pack.bytes as usize;
                let base_off = w.file.header.experts.offset + le.first;
                let shape = &le.pack;
                let mut slots_opt: Vec<Option<Result<ExpSlot>>> = (0..ne).map(|_| None).collect();
                let sp = SyncPtr::new(&mut slots_opt);
                let rf = &raw_file;
                #[cfg(not(unix))]
                let (w_ro, mtp_g) = (&w, mtp_l.group);
                crate::pool::par_for(ne, &|e| {
                    let res = (|| -> Result<ExpSlot> {
                        let mut pack = vec![0u8; pb];
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::FileExt;
                            rf.read_exact_at(&mut pack, base_off + (e as u64) * (pb as u64))
                                .map_err(|er| format::Error(format!("tp mtp pread e={e}: {er}")))?;
                        }
                        #[cfg(not(unix))]
                        {
                            let (p, _) = w_ro.expert(mtp_g, e as u32)?;
                            pack.copy_from_slice(p);
                        }
                        Ok(ExpSlot::from_fitq2(
                            OwnedMat { ty: shape.up.ty, rows: shape.up.rows as usize, cols: shape.up.cols as usize, data: shape.up.of(&pack).to_vec() },
                            OwnedMat { ty: shape.down.ty, rows: shape.down.rows as usize, cols: shape.down.cols as usize, data: shape.down.of(&pack).to_vec() },
                        ))
                    })();
                    // SAFETY: each expert index `e` owns disjoint slot `e`.
                    unsafe { *sp.at(e) = Some(res) };
                });
                mtp_exps = slots_opt.into_iter().map(|o| o.unwrap()).collect::<Result<Vec<_>>>()?;
                let mb: usize = mtp_exps.iter().map(|s| match &s.w { ExpWeights::Fitq2(u, d) => u.data.len() + d.data.len(), _ => 0 }).sum();
                eprintln!("nemochonk tp: rank 0 cached MTP blk.40 experts ({:.1} MiB in RAM)", mb as f64 / 1048576.0);
            }
            (Some(tp_state), fa, mtp_exps, dense_cache)
        } else {
            // 1-box / pipeline: upload full dense projections onto Hexagon NPU when TORC_NPU=1.
            crate::npu::load(&w, h.n_layer as u32, &[]);
            let fa = Fattn::new(h.n_head, 1, h.head_dim, Some(1.0 / (h.head_dim as f32).sqrt()), 0);
            let dense_cache: Vec<DenseLayerCache> = (0..h.n_layer_all).map(|_| DenseLayerCache::default()).collect();
            (None, fa, Vec::new(), dense_cache)
        };

        let exp_cache = ExpCacheCfg::from_env();
        let mut exp_promoted_net_bytes = 0usize;
        let mut exp_promoted_count = 0usize;
        #[cfg(target_arch = "aarch64")]
        let mut tp = tp;
        #[cfg(target_arch = "aarch64")]
        if let Some(cfg) = exp_cache {
            eprintln!(
                "nemochonk exp-cache: {:?}, promote_hits={}, max_gross={} MiB, prewarm={}",
                cfg.fmt,
                cfg.promote_hits,
                cfg.max_gross_bytes >> 20,
                cfg.prewarm_n
            );
            if let Some(prof_path) = crate::switches::get("TORC_FITQ2_EXP_PROFILE").filter(|s| !s.is_empty())
                && let Some(ref mut tps) = tp
            {
                let t_pw = std::time::Instant::now();
                let prewarm_mb = crate::switches::num::<usize>("TORC_FITQ2_EXP_PREWARM_MB")
                    .map(|mb| mb << 20)
                    .unwrap_or(cfg.max_gross_bytes);
                let budget = prewarm_mb.min(cfg.max_gross_bytes);
                let moe_layers: Vec<usize> = (0..tps.experts.len()).filter(|&l| !tps.experts[l].is_empty()).collect();
                match std::fs::read_to_string(&prof_path) {
                    Ok(txt) => {
                        let mut raw: Vec<(usize, usize, u64)> = Vec::new();
                        let mut max_l = 0usize;
                        for line in txt.lines() {
                            let mut it = line.split_whitespace();
                            let (Some(a), Some(b), Some(c)) = (it.next(), it.next(), it.next()) else { continue };
                            if let (Ok(li), Ok(ei), Ok(cnt)) = (a.parse::<usize>(), b.parse::<usize>(), c.parse::<u64>()) {
                                max_l = max_l.max(li);
                                raw.push((li, ei, cnt));
                            }
                        }
                        let is_ordinal = max_l < moe_layers.len();
                        let mut picks: Vec<(u64, usize, usize)> = raw
                            .into_iter()
                            .filter_map(|(li, ei, cnt)| {
                                let l = if is_ordinal { *moe_layers.get(li)? } else { li };
                                if l < tps.experts.len() && ei < tps.experts[l].len() {
                                    Some((cnt, l, ei))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        picks.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                        let est_gross = 1_850_000usize;
                        let max_cnt = budget / est_gross;
                        if picks.len() > max_cnt {
                            picks.truncate(max_cnt);
                        }
                        let mut by_layer: Vec<Vec<(u32, Vec<(usize, f32)>)>> = vec![Vec::new(); tps.experts.len()];
                        for &(_, l, ei) in &picks {
                            tps.experts[l][ei].hits.store(cfg.promote_hits, Ordering::Relaxed);
                            by_layer[l].push((ei as u32, Vec::new()));
                        }
                        let pw_cfg = ExpCacheCfg { max_gross_bytes: budget, ..cfg };
                        for (l, act) in by_layer.iter().enumerate() {
                            if !act.is_empty() && exp_promoted_net_bytes < budget {
                                promote_eligible_slots(
                                    &mut tps.experts[l],
                                    act,
                                    pw_cfg,
                                    &mut exp_promoted_net_bytes,
                                    &mut exp_promoted_count,
                                );
                            }
                        }
                        trim_allocator();
                        eprintln!(
                            "nemochonk exp-cache: profile-prewarmed {exp_promoted_count} experts ({:.1} MiB gross) from {prof_path} in {:.2} s",
                            exp_promoted_net_bytes as f64 / 1048576.0,
                            t_pw.elapsed().as_secs_f64()
                        );
                    }
                    Err(e) => eprintln!("nemochonk exp-cache: cannot read TORC_FITQ2_EXP_PROFILE={prof_path}: {e}"),
                }
            } else if cfg.prewarm_n > 0
                && let Some(ref mut tps) = tp
            {
                let t_pw = std::time::Instant::now();
                let mut left = cfg.prewarm_n;
                for l in 0..tps.experts.len() {
                    if left == 0 || exp_promoted_net_bytes >= cfg.max_gross_bytes {
                        break;
                    }
                    let ne = tps.experts[l].len();
                    if ne == 0 {
                        continue;
                    }
                    let take = ne.min(left);
                    let fake_act: Vec<(u32, Vec<(usize, f32)>)> = (0..take).map(|e| {
                        tps.experts[l][e].hits.store(cfg.promote_hits, Ordering::Relaxed);
                        (e as u32, Vec::new())
                    }).collect();
                    promote_eligible_slots(&mut tps.experts[l], &fake_act, cfg, &mut exp_promoted_net_bytes, &mut exp_promoted_count);
                    left = left.saturating_sub(take);
                }
                eprintln!(
                    "nemochonk exp-cache: prewarmed {exp_promoted_count} experts ({:.1} MiB gross) in {:.2} s",
                    exp_promoted_net_bytes as f64 / 1048576.0,
                    t_pw.elapsed().as_secs_f64()
                );
            }
        }

        let fattn_full = Fattn::new(h.n_head, 1, h.head_dim, Some(1.0 / (h.head_dim as f32).sqrt()), 0);
        Ok(Nemo {
            h,
            w,
            n_ctx,
            hc_head_read,
            output_norm,
            layers,
            gdp,
            mqa,
            fattn,
            fattn_full,
            mtp,
            dcap: None,
            last_hidden: Vec::new(),
            tp,
            dense_cache,
            mtp_experts,
            exp_cache,
            exp_promoted_net_bytes,
            exp_promoted_count,
            verify_armed: false,
            tp_marks: vec![None; 8],
            slot_gdp: Vec::new(),
            slot_mqa: Vec::new(),
            slot_ctx: 0,
        })
    }

    pub fn is_tp(&self) -> bool {
        self.tp.is_some()
    }

    pub fn tp_rank(&self) -> usize {
        self.tp.as_ref().map_or(0, |t| t.comm.cfg.rank)
    }

    /// True if layer `l`'s mixer (`GDP` or `MQA`) is TP-sharded (all layers in `Full`, MoE layers only in `Smart`).
    #[inline]
    fn tp_mixer_sharded(&self, l: usize) -> bool {
        self.tp.as_ref().is_some_and(|t| l < t.layers.len() && t.layers[l].attn_q.is_some())
    }

    /// True if layer `l`'s dense FFN is TP-sharded (`Full` mode only).
    #[inline]
    fn tp_dense_ffn_sharded(&self, l: usize) -> bool {
        self.tp.as_ref().is_some_and(|t| l < t.layers.len() && t.layers[l].ffn_up.is_some())
    }

    pub fn n_vocab(&self) -> usize {
        self.h.n_vocab
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn carry_len(&self, n: usize) -> usize {
        n * self.h.n_stream * self.h.d_model
    }

    pub fn reset(&mut self) {
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            let _ = tp.comm.send_cmd(&crate::tp::TpCmd { op: crate::tp::OP_RESET, pos0: 0, flags: 0, tokens: Vec::new() });
        }
        self.reset_local();
    }

    fn reset_local(&mut self) {
        for g in self.gdp.iter_mut().flatten() {
            g.reset();
        }
        for m in self.mqa.iter_mut().flatten() {
            m.reset();
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.mqa.reset();
            mtp.noted.clear();
            mtp.noted_q4.clear();
            mtp.is_noted.fill(false);
        }
        self.dflash_clear();
    }

    /// Saves current GDP recurrent state into synchronized mark slot `slot` (both ranks in TP=2).
    pub fn save_mark(&mut self, slot: usize) -> Result<()> {
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_MARK_SAVE,
                pos0: slot as u32,
                flags: 0,
                tokens: Vec::new(),
            })?;
        }
        self.save_mark_local(slot);
        Ok(())
    }

    fn save_mark_local(&mut self, slot: usize) {
        if slot >= self.tp_marks.len() {
            self.tp_marks.resize(slot + 1, None);
        }
        self.tp_marks[slot] = Some(self.rec_state());
    }

    /// Restores GDP recurrent state from synchronized mark slot `slot` (both ranks in TP=2).
    pub fn load_mark(&mut self, slot: usize) -> Result<()> {
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_MARK_LOAD,
                pos0: slot as u32,
                flags: 0,
                tokens: Vec::new(),
            })?;
        }
        self.load_mark_local(slot)
    }

    fn load_mark_local(&mut self, slot: usize) -> Result<()> {
        let Some(Some(state)) = self.tp_marks.get(slot) else {
            return err(format!("nemochonk: mark slot {slot} empty"));
        };
        let s = state.clone();
        self.set_rec_state(&s)
    }

    /// Serializes committed GDP, MQA (KV + indexer), and optional MTP draft state at `npos` (`NMST0001`).
    pub fn state_bytes(&self, npos: usize, include_mtp: bool) -> Vec<u8> {
        let dm = self.h.d_model;
        let has_mtp = include_mtp && self.mtp.is_some() && npos > 0 && self.last_hidden.len() >= dm;
        let rec = self.rec_state();
        let mtp_mqa = if has_mtp { self.mtp.as_ref().map(|m| &m.mqa) } else { None };
        let h_tail = if has_mtp { Some(&self.last_hidden[self.last_hidden.len() - dm..]) } else { None };
        encode_state_blob(self.h.head_dim, self.h.idx_head_dim, dm, npos, &rec, &self.mqa, mtp_mqa, h_tail)
    }

    /// Validates and restores a full snapshot produced by `state_bytes`; leaves state untouched on structural error.
    pub fn set_state_bytes(&mut self, npos: usize, b: &[u8]) -> Result<Option<Vec<f32>>> {
        if npos > self.n_ctx as usize {
            return err(format!("nemochonk state: npos={npos} exceeds n_ctx={}", self.n_ctx));
        }
        let expected_rec: usize = self.gdp.iter().flatten().map(|g| g.conv.len() + g.ssm.len()).sum();
        let hd = self.h.head_dim;
        let idim = self.h.idx_head_dim;
        let dm = self.h.d_model;
        let parsed = parse_state_blob(b, npos, hd, idim, dm, expected_rec, &self.mqa, self.mtp.as_ref().map(|m| &m.mqa))?;
        let rec_f32: Vec<f32> = parsed.rec_bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        self.set_rec_state(&rec_f32)?;
        for (slot, m) in self.mqa.iter_mut().flatten().zip(parsed.mqa_slices.iter()) {
            if let Err(e) = restore_mqa_slice(slot, hd, npos, m) {
                self.reset_local();
                return Err(e);
            }
        }
        if let Some(mtp) = self.mtp.as_mut() {
            mtp.mqa.reset();
            mtp.noted.clear();
            mtp.noted_q4.clear();
            mtp.is_noted.fill(false);
            if let Some(ref pm) = parsed.mtp_slice
                && let Err(e) = restore_mqa_slice(&mut mtp.mqa, hd, npos - 1, pm)
            {
                self.reset_local();
                return Err(e);
            }
        }
        let h_ret = parsed.last_h.map(|sl| {
            let v: Vec<f32> = sl.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            self.last_hidden = v.clone();
            v
        });
        self.dflash_clear();
        Ok(h_ret)
    }

    fn save_disk_mark_local(&self, key: u64, ident: u64, npos: usize, include_mtp: bool, pinned: bool) -> bool {
        let who = if self.tp_rank() == 1 { "r1" } else { "m" };
        let payload = self.state_bytes(npos, include_mtp);
        let l1 = self.h.n_layer as u32;
        let res = if pinned {
            crate::markfile::save_pinned(key, who, ident, 0, l1, npos as u32, &payload)
        } else {
            crate::markfile::save(key, who, ident, 0, l1, npos as u32, &payload)
        };
        if let Err(e) = &res {
            eprintln!("nemochonk disk-mark save err ({who}): {e}");
        }
        res.is_ok()
    }

    fn load_disk_mark_local(&mut self, key: u64, ident: u64, npos: usize, pinned: bool) -> Option<Option<Vec<f32>>> {
        let who = if self.tp_rank() == 1 { "r1" } else { "m" };
        let l1 = self.h.n_layer as u32;
        let (payload, _) = if pinned {
            crate::markfile::load_pinned(key, who, ident, 0, Some(l1), npos as u32)?
        } else {
            crate::markfile::load(key, who, ident, 0, Some(l1), npos as u32)?
        };
        match self.set_state_bytes(npos, &payload) {
            Ok(h) => Some(h),
            Err(e) => {
                eprintln!("nemochonk disk-mark restore err ({who}): {}", e.0);
                None
            }
        }
    }

    /// Saves full model prefix state to local NVMe on all TP ranks (coordinated barrier).
    pub fn save_disk_mark(&mut self, key: u64, ident: u64, npos: usize, include_mtp: bool, pinned: bool) -> Result<bool> {
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_DISK_MARK_SAVE,
                pos0: npos as u32,
                flags: u32::from(include_mtp) | (u32::from(pinned) << 1),
                tokens: vec![key as u32, (key >> 32) as u32, ident as u32, (ident >> 32) as u32],
            })?;
        }
        let ok_local = self.save_disk_mark_local(key, ident, npos, include_mtp, pinned);
        if let Some(tp) = self.tp.as_mut() {
            let peer_ok = tp.comm.exchange_u32(u32::from(ok_local))?;
            Ok(ok_local && peer_ok == 1)
        } else {
            Ok(ok_local)
        }
    }

    /// Restores full model prefix state from local NVMe on all TP ranks; resets both peers on any mismatch/corruption.
    pub fn load_disk_mark(&mut self, key: u64, ident: u64, npos: usize, pinned: bool) -> Result<Option<Option<Vec<f32>>>> {
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_DISK_MARK_LOAD,
                pos0: npos as u32,
                flags: u32::from(pinned) << 1,
                tokens: vec![key as u32, (key >> 32) as u32, ident as u32, (ident >> 32) as u32],
            })?;
        }
        let local_res = self.load_disk_mark_local(key, ident, npos, pinned);
        if let Some(tp) = self.tp.as_mut() {
            let peer_ok = tp.comm.exchange_u32(u32::from(local_res.is_some()))?;
            if local_res.is_some() && peer_ok == 1 {
                Ok(local_res)
            } else {
                self.reset_local();
                Ok(None)
            }
        } else if local_res.is_some() {
            Ok(local_res)
        } else {
            self.reset_local();
            Ok(None)
        }
    }

    /// Allocates `n_slots` independent per-chat recurrent + MQA KV states for true concurrent batched decode.
    pub fn ensure_slots(&mut self, n_slots: usize, slot_ctx: u32) {
        if self.slot_gdp.len() >= n_slots && self.slot_ctx >= slot_ctx {
            return;
        }
        let kvf = crate::attn::kv_switch().ok().flatten().unwrap_or(KvFmt::I8);
        let cap = slot_ctx as usize;
        self.slot_ctx = slot_ctx;
        while self.slot_gdp.len() < n_slots {
            let mut gvec = Vec::with_capacity(self.h.n_layer);
            let mut mvec = Vec::with_capacity(self.h.n_layer);
            for l in 0..self.h.n_layer {
                if self.h.is_recr(l) {
                    let ng = if self.tp_mixer_sharded(l) { self.h.ssm_n_group / 2 } else { self.h.ssm_n_group };
                    let ch = ng * (self.h.ssm_d_state + self.h.ssm_r * (self.h.ssm_d_state + self.h.ssm_v_dim));
                    gvec.push(Some(GdpState::new(ch, ng, self.h.ssm_v_dim, self.h.ssm_d_state)));
                    mvec.push(None);
                } else {
                    gvec.push(None);
                    mvec.push(Some(MqaState::new(cap, self.h.head_dim, self.h.idx_head_dim, kvf)));
                }
            }
            self.slot_gdp.push(gvec);
            self.slot_mqa.push(mvec);
        }
    }

    /// Resets one concurrent slot `s` (for a fresh chat).
    pub fn reset_slot(&mut self, s: usize) {
        if s < self.slot_gdp.len() {
            for g in self.slot_gdp[s].iter_mut().flatten() {
                g.reset();
            }
            for m in self.slot_mqa[s].iter_mut().flatten() {
                m.reset();
            }
        }
    }

    /// Returns and resets 2-stage output head statistics (`TORC_LM_HEAD_2S`) if active.
    pub fn lm_head_2s_summary_and_reset(&mut self) -> Option<String> {
        self.tp.as_mut().and_then(|t| t.head_2s.as_mut()).and_then(LmHead2S::summary_and_reset)
    }

    /// Snapshot of all GDP conv+SSM states (for prompt marks / rollback).
    pub fn rec_state(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for g in self.gdp.iter().flatten() {
            out.extend_from_slice(&g.conv);
            out.extend_from_slice(&g.ssm);
        }
        out
    }

    pub fn set_rec_state(&mut self, s: &[f32]) -> Result<()> {
        let mut at = 0usize;
        for g in self.gdp.iter_mut().flatten() {
            let cl = g.conv.len();
            let sl = g.ssm.len();
            if at + cl + sl > s.len() {
                return err("nemochonk: rec_state truncated");
            }
            g.conv.copy_from_slice(&s[at..at + cl]);
            at += cl;
            g.ssm.copy_from_slice(&s[at..at + sl]);
            at += sl;
            g.verifying = false;
            g.log_n = 0;
        }
        Ok(())
    }

    /// Snapshot of GDP states only for layers `l0..l1` (used by 2-box worker marks).
    pub fn rec_state_range(&self, l0: usize, l1: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for g in self.gdp[l0..l1].iter().flatten() {
            out.extend_from_slice(&g.conv);
            out.extend_from_slice(&g.ssm);
        }
        out
    }

    pub fn set_rec_state_range(&mut self, l0: usize, l1: usize, s: &[f32]) -> Result<()> {
        let mut at = 0usize;
        for g in self.gdp[l0..l1].iter_mut().flatten() {
            let cl = g.conv.len();
            let sl = g.ssm.len();
            if at + cl + sl > s.len() {
                return err("nemochonk: rec_state_range truncated");
            }
            g.conv.copy_from_slice(&s[at..at + cl]);
            at += cl;
            g.ssm.copy_from_slice(&s[at..at + sl]);
            at += sl;
            g.verifying = false;
            g.log_n = 0;
        }
        Ok(())
    }

    /// Enable DFlash2 feature capture for `targets` (ascending layer indices, `40` = final output norm).
    pub fn dflash_capture(&mut self, targets: &[u32], cap: usize) {
        self.dcap = Some(DflashCap {
            targets: targets.to_vec(),
            cap,
            rows: vec![Vec::new(); targets.len()],
        });
    }

    pub fn dflash_clear(&mut self) {
        if let Some(c) = self.dcap.as_mut() {
            for r in &mut c.rows {
                r.clear();
            }
        }
    }

    /// Drains captured DFlash2 features in `[layer_idx][row][dm]` layout.
    pub fn dflash_features(&mut self) -> Vec<f32> {
        let Some(c) = self.dcap.as_mut() else { return Vec::new() };
        let mut out = Vec::new();
        for r in &mut c.rows {
            out.extend_from_slice(r);
            r.clear();
        }
        out
    }

    fn cap_tap(&mut self, layer_id: u32, data: &[f32], n: usize) {
        let Some(c) = self.dcap.as_mut() else { return };
        let Some(slot) = c.targets.iter().position(|&t| t == layer_id) else { return };
        let dm = self.h.d_model;
        let dst = &mut c.rows[slot];
        dst.extend_from_slice(&data[..n * dm]);
        let max_f = c.cap * dm;
        if dst.len() > max_f {
            let drop = dst.len() - max_f;
            dst.drain(..drop);
        }
    }

    /// Begins a revertible verify block (piggybacks onto next `OP_FWD`; GDP state is snapshotted in 8-core parallel inside `run_gdp_rec`).
    pub fn verify_begin(&mut self) {
        self.verify_armed = true;
        self.verify_begin_local();
    }

    fn verify_begin_local(&mut self) {
        for g in self.gdp.iter_mut().flatten() {
            if g.base_conv.len() != g.conv.len() {
                g.base_conv = vec![0.0; g.conv.len()];
            }
            if g.base_ssm.len() != g.ssm.len() {
                g.base_ssm = vec![0.0; g.ssm.len()];
            }
            g.verifying = true;
            g.log_n = 0;
        }
    }

    fn clear_verifying_local(&mut self) {
        for g in self.gdp.iter_mut().flatten() {
            g.verifying = false;
            g.log_n = 0;
        }
    }

    /// Finishes a revertible verify block keeping the first `kept` tokens (`1 <= kept <= n_verify`).
    /// Skips RDMA completely when all verified tokens were accepted (`kept >= log_n`).
    pub fn verify_commit(&mut self, kept: usize) {
        self.verify_armed = false;
        let need_rollback = self.gdp.iter().flatten().any(|g| g.verifying && kept < g.log_n);
        if !need_rollback {
            self.clear_verifying_local();
            return;
        }
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            let _ = tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_VERIFY_COMMIT,
                pos0: kept as u32,
                flags: 0,
                tokens: Vec::new(),
            });
        }
        self.verify_commit_local(kept);
    }

    fn verify_commit_local(&mut self, kept: usize) {
        let d = self.h.ssm_d_state;
        let v = self.h.ssm_v_dim;
        let r = self.h.ssm_r;
        let ng_full = self.h.ssm_n_group;
        let q_scale = 1.0f32 / (d as f32).sqrt();
        // Roll back + replay all GDP layers in parallel across 8 cores (per-layer sharding for Full/Smart/MoeOnly).
        let todo: Vec<(usize, bool)> = self
            .gdp
            .iter()
            .enumerate()
            .filter_map(|(l, g)| g.as_ref().filter(|x| x.verifying && kept < x.log_n).map(|_| (l, self.tp_mixer_sharded(l))))
            .collect();
        if todo.is_empty() {
            self.clear_verifying_local();
            return;
        }
        let gdp_ptrs: Vec<usize> = self
            .gdp
            .iter_mut()
            .map(|g| g.as_mut().map_or(0, |x| (x as *mut GdpState) as usize))
            .collect();
        let layers_ref = &self.layers;
        crate::pool::par_for_token(todo.len(), &|ti| {
            let (l, sharded) = todo[ti];
            let ng = if sharded { ng_full / 2 } else { ng_full };
            let ch = ng * (d + d * r + v * r);
            // SAFETY: each `l` in `todo` is distinct so `&mut GdpState` is exclusive.
            let g = unsafe { &mut *(gdp_ptrs[l] as *mut GdpState) };
            g.verifying = false;
            g.conv.copy_from_slice(&g.base_conv);
            g.ssm.copy_from_slice(&g.base_ssm);
            if kept > 0 {
                let MixerWeights::Gdp { conv1d, .. } = &layers_ref[l].mixer else { unreachable!() };
                let mut mixed = vec![0.0f32; kept * ch];
                run_conv1d_silu(&mut g.conv, &g.log_qkv[..kept * ch], conv1d, ch, kept, &mut mixed);
                let mut dummy_out = vec![0.0f32; kept * ng * v];
                run_gdp_rec(
                    &mut g.ssm,
                    None,
                    &mut mixed,
                    &g.log_beta[..kept * ng * r],
                    &g.log_g[..kept * ng],
                    ng,
                    d,
                    v,
                    r,
                    ch,
                    kept,
                    q_scale,
                    &mut dummy_out,
                );
            }
            g.log_n = 0;
        });
        self.clear_verifying_local();
    }

    /// Rank 1 TP worker loop (`torc-run <model> serve-tp`).
    pub fn serve_tp_worker(&mut self) -> Result<()> {
        if self.tp.is_none() || self.tp_rank() != 1 {
            return err("serve_tp_worker requires TORC_TP_WORLD=2 TORC_TP_RANK=1");
        }
        eprintln!("torc-run: NemoChonk TP rank 1 worker ready");
        let nv = self.h.n_vocab;
        let mut dummy_logits: Vec<f32> = Vec::new();
        loop {
            let cmd = self.tp.as_mut().unwrap().comm.recv_cmd()?;
            match cmd.op {
                crate::tp::OP_FWD => {
                    let want_logits = (cmd.flags & 1) != 0;
                    let all_logits = (cmd.flags & 2) != 0;
                    let argmax_only = (cmd.flags & 4) != 0;
                    if (cmd.flags & 8) != 0 {
                        self.verify_begin_local();
                    } else {
                        self.clear_verifying_local();
                    }
                    if argmax_only {
                        let _ = self.forward_argmax_impl(&cmd.tokens, cmd.pos0, all_logits)?;
                    } else if want_logits {
                        let need = if all_logits { cmd.tokens.len() * nv } else { nv };
                        if dummy_logits.len() < need {
                            dummy_logits.resize(need, 0.0);
                        }
                        let _ = self.forward_range(
                            &cmd.tokens,
                            cmd.pos0,
                            None,
                            0,
                            self.h.n_layer,
                            Some((&mut dummy_logits[..need], all_logits)),
                        )?;
                    } else {
                        let _ = self.forward_range(&cmd.tokens, cmd.pos0, None, 0, self.h.n_layer, None)?;
                    }
                }
                crate::tp::OP_RESET => self.reset_local(),
                crate::tp::OP_VERIFY_BEGIN => self.verify_begin_local(),
                crate::tp::OP_VERIFY_COMMIT => self.verify_commit_local(cmd.pos0 as usize),
                crate::tp::OP_MARK_SAVE => self.save_mark_local(cmd.pos0 as usize),
                crate::tp::OP_MARK_LOAD => self.load_mark_local(cmd.pos0 as usize)?,
                crate::tp::OP_DISK_MARK_SAVE => {
                    if cmd.tokens.len() != 4 {
                        return err("nemochonk tp: OP_DISK_MARK_SAVE bad payload");
                    }
                    let key = (cmd.tokens[0] as u64) | ((cmd.tokens[1] as u64) << 32);
                    let ident = (cmd.tokens[2] as u64) | ((cmd.tokens[3] as u64) << 32);
                    let include_mtp = (cmd.flags & 1) != 0 && self.has_mtp();
                    let pinned = (cmd.flags & 2) != 0;
                    let ok_local = self.save_disk_mark_local(key, ident, cmd.pos0 as usize, include_mtp, pinned);
                    let _ = self.tp.as_mut().unwrap().comm.exchange_u32(u32::from(ok_local))?;
                }
                crate::tp::OP_DISK_MARK_LOAD => {
                    if cmd.tokens.len() != 4 {
                        return err("nemochonk tp: OP_DISK_MARK_LOAD bad payload");
                    }
                    let key = (cmd.tokens[0] as u64) | ((cmd.tokens[1] as u64) << 32);
                    let ident = (cmd.tokens[2] as u64) | ((cmd.tokens[3] as u64) << 32);
                    let pinned = (cmd.flags & 2) != 0;
                    let local_res = self.load_disk_mark_local(key, ident, cmd.pos0 as usize, pinned);
                    let peer_ok = self.tp.as_mut().unwrap().comm.exchange_u32(u32::from(local_res.is_some()))?;
                    if local_res.is_none() || peer_ok != 1 {
                        self.reset_local();
                    }
                }
                crate::tp::OP_BATCH_FWD => {
                    let b = cmd.pos0 as usize;
                    let slot_ctx = cmd.flags;
                    if cmd.tokens.len() == 3 * b {
                        let slot_ids: Vec<usize> = cmd.tokens[0..b].iter().map(|&x| x as usize).collect();
                        let positions = &cmd.tokens[b..2 * b];
                        let toks = &cmd.tokens[2 * b..3 * b];
                        let max_slot = slot_ids.iter().copied().max().unwrap_or(0) + 1;
                        self.ensure_slots(max_slot, slot_ctx.max(2048));
                        let _ = self.forward_batch_slots_impl(&slot_ids, toks, positions, slot_ctx)?;
                    }
                }
                crate::tp::OP_SHUTDOWN => break,
                other => return err(format!("nemochonk tp: unknown opcode {other}")),
            }
        }
        Ok(())
    }

    /// Full forward pass on one machine (or rank 0 of TP=2). If `all_logits`, writes `[n * n_vocab]` logits; else only the last token's `[n_vocab]`.
    pub fn forward(&mut self, tokens: &[u32], pos0: u32, logits: &mut [f32], all_logits: bool) -> Result<()> {
        let _ = self.forward_range(tokens, pos0, None, 0, self.h.n_layer, Some((logits, all_logits)))?;
        Ok(())
    }

    /// Fast greedy TP=2 forward pass returning only argmax token ID(s) (`8 B/row` RDMA exchange vs `131 KB/row` full logits!).
    pub fn forward_argmax(&mut self, tokens: &[u32], pos0: u32, all_rows: bool) -> Result<Vec<u32>> {
        self.forward_argmax_impl(tokens, pos0, all_rows)
    }

    /// True concurrent multi-slot batched decode (`B` independent chats in ONE forward pass!):
    /// shared dense projections, MoE routers/shared experts, head weights, and all 57 RDMA syncs execute ONCE
    /// across all `B` chats, while each slot `slot_ids[b]` updates its own independent GDP & MQA KV state at `positions[b]`.
    pub fn forward_batch_slots(&mut self, slot_ids: &[usize], tokens: &[u32], positions: &[u32], slot_ctx: u32) -> Result<Vec<u32>> {
        let b = tokens.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        if slot_ids.len() != b || positions.len() != b {
            return err("nemochonk: forward_batch_slots length mismatch");
        }
        let max_slot = slot_ids.iter().copied().max().unwrap_or(0) + 1;
        self.ensure_slots(max_slot, slot_ctx.max(2048));
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            let mut payload = Vec::with_capacity(3 * b);
            for &s in slot_ids {
                payload.push(s as u32);
            }
            payload.extend_from_slice(positions);
            payload.extend_from_slice(tokens);
            tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_BATCH_FWD,
                pos0: b as u32,
                flags: slot_ctx.max(2048),
                tokens: payload,
            })?;
        }
        self.forward_batch_slots_impl(slot_ids, tokens, positions, slot_ctx)
    }

    fn forward_batch_slots_impl(&mut self, slot_ids: &[usize], tokens: &[u32], positions: &[u32], _slot_ctx: u32) -> Result<Vec<u32>> {
        let n = tokens.len();
        for (b, &pos) in positions.iter().enumerate() {
            if pos == 0 {
                self.reset_slot(slot_ids[b]);
            }
        }
        let dm = self.h.d_model;
        let ns = self.h.n_stream;
        let t0 = std::time::Instant::now();
        let emb = self.w.need("token_embd.weight")?;
        let rb = emb.row_bytes();
        let raw = self.w.table_rows("token_embd.weight", tokens)?;
        let mut streams = vec![0.0f32; n * ns * dm];
        let mut row = vec![0.0f32; dm];
        for t in 0..n {
            kops::dequantize(emb.t.ty, &raw[t * rb..(t + 1) * rb], &mut row);
            for s in 0..ns {
                streams[(t * ns + s) * dm..(t * ns + s + 1) * dm].copy_from_slice(&row);
            }
        }
        prof_add(0, t0);

        let mut cur = vec![0.0f32; n * dm];
        let mut shortcut = vec![0.0f32; n * dm];
        let mut upd = vec![0.0f32; n * dm];
        let tp_ov = self.tp.as_ref().is_some_and(|t| t.comm.cfg.overlap);
        for l in 0..self.h.n_layer {
            let t_hc = std::time::Instant::now();
            hc_read(&streams, &self.layers[l].hc_attn_read, &self.layers[l].attn_norm, self.h.rms_eps, dm, n, &mut cur);
            let has_moe = matches!(self.layers[l].ffn, FfnWeights::Moe { .. });
            if let FfnWeights::Moe { hc_moe_read, pre_exp_norm, .. } = &self.layers[l].ffn {
                let norm = pre_exp_norm.as_deref().unwrap_or(&self.layers[l].attn_norm);
                hc_read(&streams, hc_moe_read, norm, self.h.rms_eps, dm, n, &mut shortcut);
            }
            prof_add(0, t_hc);
            if tp_ov && has_moe && self.tp_mixer_sharded(l) {
                let is_recr = self.h.is_recr(l);
                if is_recr {
                    self.run_gdp_batch_slots(l, slot_ids, &cur, &mut upd)?;
                } else {
                    self.run_mqa_batch_slots(l, slot_ids, positions, &cur, &mut upd)?;
                }
                let t_ar = std::time::Instant::now();
                let pending_mix = self.tp.as_mut().unwrap().comm.all_reduce_start(&upd)?;
                prof_add(if is_recr { 1 } else { 3 }, t_ar);
                let (group, exp_b, r_norm) = match &self.layers[l].ffn {
                    FfnWeights::Moe { group, exp_probs_b, routed_norm, .. } => (*group, exp_probs_b.clone(), routed_norm.clone()),
                    _ => unreachable!(),
                };
                let mut latent_out = self.run_moe_routed(l as u32, group, &shortcut, &exp_b, n)?;
                let t_arf = std::time::Instant::now();
                self.tp.as_mut().unwrap().comm.all_reduce_finish(pending_mix, &mut upd)?;
                prof_add(if is_recr { 1 } else { 3 }, t_arf);
                let t_hc2 = std::time::Instant::now();
                hc_write(&mut streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, &upd, dm, n);
                let ffn_norm = self.layers[l].ffn_norm.as_ref().unwrap();
                hc_read(&streams, &self.layers[l].hc_ffn_read, ffn_norm, self.h.rms_eps, dm, n, &mut cur);
                prof_add(0, t_hc2);
                self.run_moe_shared_and_up(l as u32, &cur, &mut latent_out, &r_norm, n, &mut upd)?;
                let t_hc4 = std::time::Instant::now();
                hc_write(&mut streams, &self.layers[l].hc_ffn_mix, &self.layers[l].hc_ffn_write, &upd, dm, n);
                prof_add(0, t_hc4);
            } else {
                if self.h.is_recr(l) {
                    self.run_gdp_batch_slots(l, slot_ids, &cur, &mut upd)?;
                    if self.tp_mixer_sharded(l) {
                        let t_ar = std::time::Instant::now();
                        self.tp.as_mut().unwrap().comm.all_reduce_sum(&mut upd)?;
                        prof_add(1, t_ar);
                    }
                } else {
                    self.run_mqa_batch_slots(l, slot_ids, positions, &cur, &mut upd)?;
                    if self.tp_mixer_sharded(l) {
                        let t_ar = std::time::Instant::now();
                        self.tp.as_mut().unwrap().comm.all_reduce_sum(&mut upd)?;
                        prof_add(3, t_ar);
                    }
                }
                let t_hc2 = std::time::Instant::now();
                hc_write(&mut streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, &upd, dm, n);
                prof_add(0, t_hc2);
                if let Some(ffn_norm) = &self.layers[l].ffn_norm {
                    let t_hc3 = std::time::Instant::now();
                    hc_read(&streams, &self.layers[l].hc_ffn_read, ffn_norm, self.h.rms_eps, dm, n, &mut cur);
                    prof_add(0, t_hc3);
                    if has_moe {
                        let (group, exp_b, r_norm) = match &self.layers[l].ffn {
                            FfnWeights::Moe { group, exp_probs_b, routed_norm, .. } => (*group, exp_probs_b.clone(), routed_norm.clone()),
                            _ => unreachable!(),
                        };
                        self.run_moe(l as u32, group, &cur, &shortcut, &exp_b, &r_norm, n, &mut upd)?;
                    } else {
                        self.run_dense_ffn(l as u32, &cur, n, &mut upd)?;
                    }
                    let t_hc4 = std::time::Instant::now();
                    hc_write(&mut streams, &self.layers[l].hc_ffn_mix, &self.layers[l].hc_ffn_write, &upd, dm, n);
                    prof_add(0, t_hc4);
                }
            }
        }
        let t_head = std::time::Instant::now();
        hc_read(&streams, &self.hc_head_read, &self.output_norm, self.h.rms_eps, dm, n, &mut cur);
        let picks = if let Some(tp) = self.tp.as_mut()
            && let Some(hh) = &tp.head_half
        {
            maybe_dump_head_x(&cur, n, dm, tp.comm.cfg.rank);
            if let Some(ref mut h2s) = tp.head_2s {
                h2s.eval_tp_argmax(&cur, n, hh, &mut tp.comm)?
            } else {
                let half = hh.rows;
                let row_base = (tp.comm.cfg.rank * half) as u32;
                let mut local_lg = vec![0.0f32; n * half];
                mm_group(&mut [(hh.as_mat(), &mut local_lg)], &cur, dm, n);
                let mut local_best = Vec::with_capacity(n);
                for r in 0..n {
                    let sl = &local_lg[r * half..(r + 1) * half];
                    let bi = crate::ops::argmax(sl) as usize;
                    local_best.push((row_base + bi as u32, sl[bi]));
                }
                let merged = tp.comm.reduce_argmax_rows(&local_best)?;
                merged.into_iter().map(|(id, _)| id).collect()
            }
        } else {
            let head = self.w.head()?;
            let nv = self.h.n_vocab;
            let mut lg = vec![0.0f32; n * nv];
            mm_group(&mut [(Mat::of(&head), &mut lg)], &cur, dm, n);
            (0..n).map(|r| crate::ops::argmax(&lg[r * nv..(r + 1) * nv]) as u32).collect()
        };
        prof_add(0, t_head);
        Ok(picks)
    }

    fn run_gdp_batch_slots(&mut self, l: usize, slot_ids: &[usize], x: &[f32], out: &mut [f32]) -> Result<()> {
        let n = slot_ids.len();
        let lu = l as u32;
        let sharded = self.tp_mixer_sharded(l);
        let dm = self.h.d_model;
        let ng = if sharded { self.h.ssm_n_group / 2 } else { self.h.ssm_n_group };
        let d = self.h.ssm_d_state;
        let v = self.h.ssm_v_dim;
        let r = self.h.ssm_r;
        let ch = ng * (d + d * r + v * r);
        let (d_q, d_k, d_v, d_g) = (ng * d, ng * d * r, ng * v * r, ng * v);
        TL_GDP_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            ensure_f32(&mut sc.q_buf, n * d_q);
            ensure_f32(&mut sc.k_buf, n * d_k);
            ensure_f32(&mut sc.v_buf, n * d_v);
            ensure_f32(&mut sc.gate_buf, n * d_g);
            ensure_f32(&mut sc.beta, n * ng * r);
            ensure_f32(&mut sc.g_val, n * ng);
            ensure_f32(&mut sc.qkv, n * ch);
            ensure_f32(&mut sc.mixed, n * ch);
            ensure_f32(&mut sc.rec_out, n * d_g);
            let GdpScratch { q_buf, k_buf, v_buf, gate_buf, beta, g_val, qkv, mixed, rec_out } = &mut *sc;
            let (q_buf, k_buf, v_buf, gate_buf) = (&mut q_buf[..n * d_q], &mut k_buf[..n * d_k], &mut v_buf[..n * d_v], &mut gate_buf[..n * d_g]);
            let (beta, g_val, qkv, mixed, rec_out) = (&mut beta[..n * ng * r], &mut g_val[..n * ng], &mut qkv[..n * ch], &mut mixed[..n * ch], &mut rec_out[..n * d_g]);

            let t0 = std::time::Instant::now();
            if sharded {
                let tl = &self.tp.as_ref().unwrap().layers[l];
                let mq = tl.attn_q.as_ref().unwrap().as_mat();
                let mk = tl.attn_k.as_ref().unwrap().as_mat();
                let mv = tl.attn_v.as_ref().unwrap().as_mat();
                let mg = tl.attn_gate.as_ref().unwrap().as_mat();
                let mb = tl.ssm_beta.as_ref().unwrap().as_mat();
                let ma = tl.ssm_alpha.as_ref().unwrap().as_mat();
                if mb.ty != 0 && ma.ty != 0 {
                    mm_group(&mut [(mq, q_buf), (mk, k_buf), (mv, v_buf), (mg, gate_buf), (mb, beta), (ma, g_val)], x, dm, n);
                } else {
                    mm_group(&mut [(mq, q_buf), (mk, k_buf), (mv, v_buf), (mg, gate_buf)], x, dm, n);
                    mm_owned_mat(&mb, x, beta, n);
                    mm_owned_mat(&ma, x, g_val, n);
                }
            } else {
                let dc = &self.dense_cache[l];
                let (tq_r, tk_r, tv_r, tg_r);
                let mq = if let Some(ref om) = dc.attn_q { om.as_mat() } else { tq_r = self.w.layer(lu, "attn_q.weight")?; Mat::of(&tq_r) };
                let mk = if let Some(ref om) = dc.attn_k { om.as_mat() } else { tk_r = self.w.layer(lu, "attn_k.weight")?; Mat::of(&tk_r) };
                let mv = if let Some(ref om) = dc.attn_v { om.as_mat() } else { tv_r = self.w.layer(lu, "attn_v.weight")?; Mat::of(&tv_r) };
                let mg = if let Some(ref om) = dc.attn_gate { om.as_mat() } else { tg_r = self.w.layer(lu, "attn_gate.weight")?; Mat::of(&tg_r) };
                let t_beta = self.w.layer(lu, "ssm_beta.weight")?;
                let t_alpha = self.w.layer(lu, "ssm_alpha.weight")?;
                if t_beta.t.ty != 0 && t_alpha.t.ty != 0 {
                    mm_group(&mut [(mq, q_buf), (mk, k_buf), (mv, v_buf), (mg, gate_buf), (Mat::of(&t_beta), beta), (Mat::of(&t_alpha), g_val)], x, dm, n);
                } else {
                    mm_group(&mut [(mq, q_buf), (mk, k_buf), (mv, v_buf), (mg, gate_buf)], x, dm, n);
                    mm_any(&t_beta, x, beta, n);
                    mm_any(&t_alpha, x, g_val, n);
                }
            }
            prof_add(1, t0);

            let t1 = std::time::Instant::now();
            for t in 0..n {
                let row = &mut qkv[t * ch..(t + 1) * ch];
                row[..d_q].copy_from_slice(&q_buf[t * d_q..(t + 1) * d_q]);
                row[d_q..d_q + d_k].copy_from_slice(&k_buf[t * d_k..(t + 1) * d_k]);
                row[d_q + d_k..].copy_from_slice(&v_buf[t * d_v..(t + 1) * d_v]);
            }
            for b in beta.iter_mut() {
                *b = sigmoid(*b);
            }
            let MixerWeights::Gdp { conv1d, a, dt_bias, ssm_norm } = &self.layers[l].mixer else { unreachable!() };
            let decay_min = self.h.ssm_decay_min;
            for t in 0..n {
                let gr = &mut g_val[t * ng..(t + 1) * ng];
                for hi in 0..ng {
                    let mut gv = softplus(gr[hi] + dt_bias[hi]) * a[hi];
                    if decay_min < 0.0 {
                        gv = gv.clamp(decay_min, 0.0);
                    }
                    gr[hi] = gv;
                }
            }
            let q_scale = 1.0f32 / (d as f32).sqrt();
            // Update each independent slot's conv1d + GDP state (each slot `b` has 1 token)
            for b in 0..n {
                let state = self.slot_gdp[slot_ids[b]][l].as_mut().expect("slot GDP state");
                run_conv1d_silu(&mut state.conv, &qkv[b * ch..(b + 1) * ch], conv1d, ch, 1, &mut mixed[b * ch..(b + 1) * ch]);
                run_gdp_rec(
                    &mut state.ssm,
                    None,
                    &mut mixed[b * ch..(b + 1) * ch],
                    &beta[b * ng * r..(b + 1) * ng * r],
                    &g_val[b * ng..(b + 1) * ng],
                    ng,
                    d,
                    v,
                    r,
                    ch,
                    1,
                    q_scale,
                    &mut rec_out[b * d_g..(b + 1) * d_g],
                );
            }
            let eps = self.h.rms_eps;
            let rp = SyncPtr::new(rec_out);
            let gb_ref = &*gate_buf;
            each(n, &|t| {
                let ro = unsafe { rp.slice(t * d_g, d_g) };
                let ga = &gb_ref[t * d_g..(t + 1) * d_g];
                mul_silu_inplace(ro, ga);
                for hi in 0..ng {
                    let hr = &mut ro[hi * v..(hi + 1) * v];
                    let mut ss = 0.0f64;
                    for &val in hr.iter() {
                        ss += (val * val) as f64;
                    }
                    let inv = 1.0f32 / ((ss / v as f64) as f32 + eps).sqrt();
                    let wn = &ssm_norm[hi * v..(hi + 1) * v];
                    for j in 0..v {
                        hr[j] = hr[j] * inv * wn[j];
                    }
                }
            });
            prof_add(2, t1);

            let t2 = std::time::Instant::now();
            if sharded {
                let to = self.tp.as_ref().unwrap().layers[l].attn_output.as_ref().unwrap().as_mat();
                mm_group(&mut [(to, out)], rec_out, d_g, n);
            } else if let Some(ref om) = self.dense_cache[l].attn_output {
                mm_group(&mut [(om.as_mat(), out)], rec_out, d_g, n);
            } else {
                let to = self.w.layer(lu, "attn_output.weight")?;
                mm_group(&mut [(Mat::of(&to), out)], rec_out, d_g, n);
            }
            prof_add(1, t2);
            Ok(())
        })
    }

    fn run_mqa_batch_slots(&mut self, l: usize, slot_ids: &[usize], positions: &[u32], x: &[f32], out: &mut [f32]) -> Result<()> {
        let n = slot_ids.len();
        let lu = l as u32;
        let use_tp_mqa = self.tp_mixer_sharded(l);
        let dm = self.h.d_model;
        let nh = if use_tp_mqa { self.h.n_head / 2 } else { self.h.n_head };
        let hd = self.h.head_dim;
        let qd = nh * hd;
        let idim = self.h.idx_head_dim;
        let inh = self.h.idx_n_head;
        let top_k = self.h.idx_top_k;
        let max_any = positions.iter().copied().max().unwrap_or(0) as usize + 1;
        let MixerWeights::Mqa { idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b } = &self.layers[l].mixer else {
            unreachable!()
        };
        let (iqn, iqnb, ikn, iknb) = (idx_q_norm.clone(), idx_q_norm_b.clone(), idx_k_norm.clone(), idx_k_norm_b.clone());

        TL_MQA_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            ensure_f32(&mut sc.q, n * qd);
            ensure_f32(&mut sc.k, n * hd);
            ensure_f32(&mut sc.v, n * hd);
            ensure_f32(&mut sc.ik, n * idim);
            if max_any > top_k {
                ensure_f32(&mut sc.iw, n * inh);
                ensure_f32(&mut sc.x_ln, n * dm);
                ensure_f32(&mut sc.iq, n * inh * idim);
            }
            ensure_f32(&mut sc.att, n * qd);
            let MqaScratch { q, k, v, ik, iw, att, x_ln, iq, .. } = &mut *sc;
            let (q, k, v, ik, att) = (&mut q[..n * qd], &mut k[..n * hd], &mut v[..n * hd], &mut ik[..n * idim], &mut att[..n * qd]);

            let t0 = std::time::Instant::now();
            let dc = &self.dense_cache[l];
            let (tk_ref, tv_ref, tq_r);
            let mk = if let Some(ref om) = dc.mqa_k { om.as_mat() } else { tk_ref = self.w.layer(lu, "attn_k.weight")?; Mat::of(&tk_ref) };
            let mv = if let Some(ref om) = dc.mqa_v { om.as_mat() } else { tv_ref = self.w.layer(lu, "attn_v.weight")?; Mat::of(&tv_ref) };
            let t_ik = self.w.layer(lu, "indexer.attn_k.weight")?;
            let t_ip = if max_any > top_k { Some(self.w.layer(lu, "indexer.proj.weight")?) } else { None };
            let mq = if use_tp_mqa {
                self.tp.as_ref().unwrap().layers[l].attn_q.as_ref().unwrap().as_mat()
            } else if let Some(ref om) = dc.attn_q {
                om.as_mat()
            } else {
                tq_r = self.w.layer(lu, "attn_q.weight")?;
                Mat::of(&tq_r)
            };
            let fuse_ik = t_ik.t.ty != 0;
            let fuse_ip = t_ip.as_ref().is_some_and(|t| t.t.ty != 0);
            if fuse_ik && fuse_ip {
                let mip = Mat::of(t_ip.as_ref().unwrap());
                mm_group(&mut [(mq, q), (mk, k), (mv, v), (Mat::of(&t_ik), ik), (mip, &mut iw[..n * inh])], x, dm, n);
            } else if fuse_ik {
                mm_group(&mut [(mq, q), (mk, k), (mv, v), (Mat::of(&t_ik), ik)], x, dm, n);
            } else {
                mm_group(&mut [(mq, q), (mk, k), (mv, v)], x, dm, n);
            }
            prof_add(3, t0);

            let t1 = std::time::Instant::now();
            if !fuse_ik {
                mm_any(&t_ik, x, ik, n);
            }
            let fa = if use_tp_mqa { &self.fattn } else { &self.fattn_full };
            let mut ik_n = [0.0f32; 256];
            for b in 0..n {
                let pos = positions[b] as usize;
                let mqa = self.slot_mqa[slot_ids[b]][l].as_mut().expect("slot MQA state");
                mqa.kv.put_row(0, pos, hd, &k[b * hd..(b + 1) * hd], &v[b * hd..(b + 1) * hd]);
                layer_norm(&mut ik_n[..idim], &ik[b * idim..(b + 1) * idim], &ikn, &iknb, self.h.ln_eps);
                mqa.put_idx_k(pos, &ik_n[..idim]);
                if pos + 1 <= top_k {
                    fa.run_block(&mqa.kv, &q[b * qd..(b + 1) * qd], qd, 1, positions[b], &mut att[b * qd..(b + 1) * qd], None);
                } else {
                    let xl = &mut x_ln[b * dm..(b + 1) * dm];
                    layer_norm(xl, &x[b * dm..(b + 1) * dm], &iqn, &iqnb, self.h.ln_eps);
                    let t_iq = self.w.layer(lu, "indexer.attn_q_b.weight")?;
                    let iqb = &mut iq[b * inh * idim..(b + 1) * inh * idim];
                    mm_any(&t_iq, xl, iqb, 1);
                    let iwb = &mut iw[b * inh..(b + 1) * inh];
                    if !fuse_ip {
                        mm_any(t_ip.as_ref().unwrap(), &x[b * dm..(b + 1) * dm], iwb, 1);
                    }
                    let w_scale = 1.0f32 / ((idim * inh) as f32).sqrt();
                    let avail = pos + 1;
                    let mut qi8 = [0i8; 8 * 128];
                    let mut qs = [0.0f32; 8];
                    for hi in 0..inh {
                        qs[hi] = quant8(&iqb[hi * idim..(hi + 1) * idim], &mut qi8[hi * idim..(hi + 1) * idim]);
                    }
                    let mut scores: Vec<(f32, usize)> = Vec::with_capacity(avail);
                    let mut dots = [0i32; 8];
                    for j in 0..avail {
                        ix8_dots(&mqa.idx_k[j * idim..(j + 1) * idim], &qi8[..inh * idim], idim, &mut dots[..inh]);
                        let ks = mqa.idx_ks[j];
                        let mut scv = 0.0f32;
                        for hi in 0..inh {
                            if dots[hi] > 0 {
                                scv += (dots[hi] as f32 * qs[hi] * iwb[hi] * w_scale) * ks;
                            }
                        }
                        scores.push((scv, j));
                    }
                    let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                    scores.select_nth_unstable_by(top_k - 1, cmp);
                    let mut sel_rows = vec![0u8; avail];
                    for &(_, p) in &scores[..top_k] {
                        sel_rows[p] = 1;
                    }
                    let sel_nv = [avail as u32];
                    let sel = Sel { rows: &sel_rows, nv: &sel_nv, stride: avail, kp: 1 };
                    fa.run_block(&mqa.kv, &q[b * qd..(b + 1) * qd], qd, 1, positions[b], &mut att[b * qd..(b + 1) * qd], Some(&sel));
                }
            }
            prof_add(4, t1);

            let t2 = std::time::Instant::now();
            if use_tp_mqa {
                let to = self.tp.as_ref().unwrap().layers[l].attn_output.as_ref().unwrap().as_mat();
                mm_group(&mut [(to, out)], att, qd, n);
            } else if let Some(ref om) = self.dense_cache[l].attn_output {
                mm_group(&mut [(om.as_mat(), out)], att, qd, n);
            } else {
                let to = self.w.layer(lu, "attn_output.weight")?;
                mm_group(&mut [(Mat::of(&to), out)], att, qd, n);
            }
            prof_add(3, t2);
            Ok(())
        })
    }

    fn forward_argmax_impl(&mut self, tokens: &[u32], pos0: u32, all_rows: bool) -> Result<Vec<u32>> {
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            let vbit = if self.verify_armed { 8u32 } else { 0u32 };
            self.verify_armed = false;
            let flags = 5u32 | if all_rows { 2 } else { 0 } | vbit;
            tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_FWD,
                pos0,
                flags,
                tokens: tokens.to_vec(),
            })?;
        }
        // Run all 40 layers without triggering a second OP_FWD broadcast, then compute 8-byte vocab argmax.
        let dm = self.h.d_model;
        let ns = self.h.n_stream;
        let t0 = std::time::Instant::now();
        let emb = self.w.need("token_embd.weight")?;
        let rb = emb.row_bytes();
        let raw = self.w.table_rows("token_embd.weight", tokens)?;
        let mut streams = vec![0.0f32; n * ns * dm];
        let mut row = vec![0.0f32; dm];
        for t in 0..n {
            kops::dequantize(emb.t.ty, &raw[t * rb..(t + 1) * rb], &mut row);
            for s in 0..ns {
                streams[(t * ns + s) * dm..(t * ns + s + 1) * dm].copy_from_slice(&row);
            }
        }
        prof_add(0, t0);

        let mut cur = vec![0.0f32; n * dm];
        let mut shortcut = vec![0.0f32; n * dm];
        let mut upd = vec![0.0f32; n * dm];
        let tp_ov = self.tp.as_ref().is_some_and(|t| t.comm.cfg.overlap);
        for l in 0..self.h.n_layer {
            let t_hc = std::time::Instant::now();
            hc_read(&streams, &self.layers[l].hc_attn_read, &self.layers[l].attn_norm, self.h.rms_eps, dm, n, &mut cur);
            if self.dcap.as_ref().is_some_and(|c| c.targets.contains(&(l as u32))) {
                self.cap_tap(l as u32, &cur, n);
            }
            let has_moe = matches!(self.layers[l].ffn, FfnWeights::Moe { .. });
            if let FfnWeights::Moe { hc_moe_read, pre_exp_norm, .. } = &self.layers[l].ffn {
                let norm = pre_exp_norm.as_deref().unwrap_or(&self.layers[l].attn_norm);
                hc_read(&streams, hc_moe_read, norm, self.h.rms_eps, dm, n, &mut shortcut);
            }
            prof_add(0, t_hc);
            if tp_ov && has_moe && self.tp_mixer_sharded(l) {
                if n >= 32 && crate::npu::usable() {
                    self.run_sharded_moe_layer_prefill(l, &mut cur, &shortcut, &mut streams, &mut upd, pos0, n)?;
                } else {
                    // Parallel MoE overlap on decode: start mixer all-reduce asynchronously, run routed MoE (`shortcut`) while it flies!
                    let is_recr = self.h.is_recr(l);
                    if is_recr {
                        self.run_gdp_local(l, &cur, n, &mut upd)?;
                    } else {
                        self.run_mqa_local(l, &cur, pos0, n, &mut upd)?;
                    }
                    let t_ar = std::time::Instant::now();
                    let pending_mix = self.tp.as_mut().unwrap().comm.all_reduce_start(&upd)?;
                    prof_add(if is_recr { 1 } else { 3 }, t_ar);
                    let (group, exp_b, r_norm) = match &self.layers[l].ffn {
                        FfnWeights::Moe { group, exp_probs_b, routed_norm, .. } => (*group, exp_probs_b.clone(), routed_norm.clone()),
                        _ => unreachable!(),
                    };
                    let mut latent_out = self.run_moe_routed(l as u32, group, &shortcut, &exp_b, n)?;
                    let t_arf = std::time::Instant::now();
                    self.tp.as_mut().unwrap().comm.all_reduce_finish(pending_mix, &mut upd)?;
                    prof_add(if is_recr { 1 } else { 3 }, t_arf);
                    let t_hc2 = std::time::Instant::now();
                    hc_write(&mut streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, &upd, dm, n);
                    let ffn_norm = self.layers[l].ffn_norm.as_ref().unwrap();
                    hc_read(&streams, &self.layers[l].hc_ffn_read, ffn_norm, self.h.rms_eps, dm, n, &mut cur);
                    prof_add(0, t_hc2);
                    self.run_moe_shared_and_up(l as u32, &cur, &mut latent_out, &r_norm, n, &mut upd)?;
                }
                let t_hc4 = std::time::Instant::now();
                hc_write(&mut streams, &self.layers[l].hc_ffn_mix, &self.layers[l].hc_ffn_write, &upd, dm, n);
                prof_add(0, t_hc4);
            } else {
                if self.h.is_recr(l) {
                    self.run_gdp(l, &cur, n, &mut upd)?;
                } else {
                    self.run_mqa(l, &cur, pos0, n, &mut upd)?;
                }
                let t_hc2 = std::time::Instant::now();
                hc_write(&mut streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, &upd, dm, n);
                prof_add(0, t_hc2);
                if let Some(ffn_norm) = &self.layers[l].ffn_norm {
                    let t_hc3 = std::time::Instant::now();
                    hc_read(&streams, &self.layers[l].hc_ffn_read, ffn_norm, self.h.rms_eps, dm, n, &mut cur);
                    prof_add(0, t_hc3);
                    if has_moe {
                        let (group, exp_b, r_norm) = match &self.layers[l].ffn {
                            FfnWeights::Moe { group, exp_probs_b, routed_norm, .. } => (*group, exp_probs_b.clone(), routed_norm.clone()),
                            _ => unreachable!(),
                        };
                        self.run_moe(l as u32, group, &cur, &shortcut, &exp_b, &r_norm, n, &mut upd)?;
                    } else {
                        self.run_dense_ffn(l as u32, &cur, n, &mut upd)?;
                    }
                    let t_hc4 = std::time::Instant::now();
                    hc_write(&mut streams, &self.layers[l].hc_ffn_mix, &self.layers[l].hc_ffn_write, &upd, dm, n);
                    prof_add(0, t_hc4);
                }
            }
        }
        let t_head = std::time::Instant::now();
        hc_read(&streams, &self.hc_head_read, &self.output_norm, self.h.rms_eps, dm, n, &mut cur);
        self.cap_tap(self.h.n_layer as u32, &cur, n);
        if self.mtp.is_some() {
            self.last_hidden.resize(n * dm, 0.0);
            self.last_hidden.copy_from_slice(&cur);
        }
        let n_rows = if all_rows { n } else { 1 };
        let x_head = if all_rows { &cur[..n * dm] } else { &cur[(n - 1) * dm..n * dm] };
        let picks = if let Some(tp) = self.tp.as_mut()
            && let Some(hh) = &tp.head_half
        {
            maybe_dump_head_x(x_head, n_rows, dm, tp.comm.cfg.rank);
            if let Some(ref mut h2s) = tp.head_2s {
                h2s.eval_tp_argmax(x_head, n_rows, hh, &mut tp.comm)?
            } else {
                let half = hh.rows;
                let row_base = (tp.comm.cfg.rank * half) as u32;
                let mut local_lg = vec![0.0f32; n_rows * half];
                mm_group(&mut [(hh.as_mat(), &mut local_lg)], x_head, dm, n_rows);
                let mut local_best = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let sl = &local_lg[r * half..(r + 1) * half];
                    let bi = crate::ops::argmax(sl) as usize;
                    local_best.push((row_base + bi as u32, sl[bi]));
                }
                let merged = tp.comm.reduce_argmax_rows(&local_best)?;
                merged.into_iter().map(|(id, _)| id).collect()
            }
        } else {
            let head = self.w.head()?;
            let nv = self.h.n_vocab;
            let mut lg = vec![0.0f32; n_rows * nv];
            mm_group(&mut [(Mat::of(&head), &mut lg)], x_head, dm, n_rows);
            (0..n_rows).map(|r| crate::ops::argmax(&lg[r * nv..(r + 1) * nv]) as u32).collect()
        };
        prof_add(0, t_head);
        Ok(picks)
    }

    /// Runs layers `l0..l1` (0..n_layer for full, 0..split for lead, split..n_layer for worker).
    /// Returns `Some(Carry)` when `l1 < n_layer`, or `None` when `l1 == n_layer` (writing logits if requested).
    pub fn forward_range(
        &mut self,
        tokens: &[u32],
        pos0: u32,
        carry_in: Option<Carry>,
        l0: usize,
        l1: usize,
        logits: Option<(&mut [f32], bool)>,
    ) -> Result<Option<Carry>> {
        let n = tokens.len();
        if n == 0 {
            return Ok(None);
        }
        // Rank 0 broadcasts this forward pass to rank 1 immediately before embedding!
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            let vbit = if self.verify_armed { 8u32 } else { 0u32 };
            self.verify_armed = false;
            let flags = match &logits {
                None => 0u32,
                Some((_, false)) => 1u32,
                Some((_, true)) => 3u32,
            } | vbit;
            tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_FWD,
                pos0,
                flags,
                tokens: tokens.to_vec(),
            })?;
        }
        let dm = self.h.d_model;
        let ns = self.h.n_stream;
        let t0 = std::time::Instant::now();
        let mut streams = match carry_in {
            Some(c) => {
                if c.streams.len() != n * ns * dm {
                    return err("nemochonk: carry length mismatch");
                }
                c.streams
            }
            None => {
                let emb = self.w.need("token_embd.weight")?;
                let rb = emb.row_bytes();
                let raw = self.w.table_rows("token_embd.weight", tokens)?;
                let mut st = vec![0.0f32; n * ns * dm];
                let mut row = vec![0.0f32; dm];
                for t in 0..n {
                    kops::dequantize(emb.t.ty, &raw[t * rb..(t + 1) * rb], &mut row);
                    for s in 0..ns {
                        st[(t * ns + s) * dm..(t * ns + s + 1) * dm].copy_from_slice(&row);
                    }
                }
                st
            }
        };
        prof_add(0, t0);

        let mut cur = vec![0.0f32; n * dm];
        let mut shortcut = vec![0.0f32; n * dm];
        let mut upd = vec![0.0f32; n * dm];
        let tp_ov = self.tp.as_ref().is_some_and(|t| t.comm.cfg.overlap);

        for l in l0..l1 {
            let t_hc = std::time::Instant::now();
            // DFlash2 target_layers [1, 11, 20, 30] match `modeling_nemochonk.py:859` (`streams[:, :, 0, :]`, un-normed!)
            hc_read(&streams, &self.layers[l].hc_attn_read, &self.layers[l].attn_norm, self.h.rms_eps, dm, n, &mut cur);
            if self.dcap.as_ref().is_some_and(|c| c.targets.contains(&(l as u32))) {
                self.cap_tap(l as u32, &cur, n);
            }
            let has_moe = matches!(self.layers[l].ffn, FfnWeights::Moe { .. });
            if let FfnWeights::Moe { hc_moe_read, pre_exp_norm, .. } = &self.layers[l].ffn {
                let norm = pre_exp_norm.as_deref().unwrap_or(&self.layers[l].attn_norm);
                hc_read(&streams, hc_moe_read, norm, self.h.rms_eps, dm, n, &mut shortcut);
            }
            prof_add(0, t_hc);

            if tp_ov && has_moe && self.tp_mixer_sharded(l) {
                if n >= 32 && crate::npu::usable() {
                    self.run_sharded_moe_layer_prefill(l, &mut cur, &shortcut, &mut streams, &mut upd, pos0, n)?;
                } else {
                    // Parallel MoE overlap on decode: start mixer all-reduce asynchronously, run routed MoE (`shortcut`) while it flies!
                    let is_recr = self.h.is_recr(l);
                    if is_recr {
                        self.run_gdp_local(l, &cur, n, &mut upd)?;
                    } else {
                        self.run_mqa_local(l, &cur, pos0, n, &mut upd)?;
                    }
                    let t_ar = std::time::Instant::now();
                    let pending_mix = self.tp.as_mut().unwrap().comm.all_reduce_start(&upd)?;
                    prof_add(if is_recr { 1 } else { 3 }, t_ar);

                    let (group, exp_b, r_norm) = match &self.layers[l].ffn {
                        FfnWeights::Moe { group, exp_probs_b, routed_norm, .. } => (*group, exp_probs_b.clone(), routed_norm.clone()),
                        _ => unreachable!(),
                    };
                    let mut latent_out = self.run_moe_routed(l as u32, group, &shortcut, &exp_b, n)?;

                    let t_arf = std::time::Instant::now();
                    self.tp.as_mut().unwrap().comm.all_reduce_finish(pending_mix, &mut upd)?;
                    prof_add(if is_recr { 1 } else { 3 }, t_arf);

                    let t_hc2 = std::time::Instant::now();
                    hc_write(&mut streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, &upd, dm, n);
                    let ffn_norm = self.layers[l].ffn_norm.as_ref().unwrap();
                    hc_read(&streams, &self.layers[l].hc_ffn_read, ffn_norm, self.h.rms_eps, dm, n, &mut cur);
                    prof_add(0, t_hc2);

                    self.run_moe_shared_and_up(l as u32, &cur, &mut latent_out, &r_norm, n, &mut upd)?;
                }

                let t_hc4 = std::time::Instant::now();
                hc_write(&mut streams, &self.layers[l].hc_ffn_mix, &self.layers[l].hc_ffn_write, &upd, dm, n);
                prof_add(0, t_hc4);
            } else {
                // Token mixer: GDP or Sparse MQA
                if self.h.is_recr(l) {
                    self.run_gdp(l, &cur, n, &mut upd)?;
                } else {
                    self.run_mqa(l, &cur, pos0, n, &mut upd)?;
                }

                let t_hc2 = std::time::Instant::now();
                hc_write(&mut streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, &upd, dm, n);
                prof_add(0, t_hc2);

                // Feed-forward: None, Dense, or Latent MoE
                if let Some(ffn_norm) = &self.layers[l].ffn_norm {
                    let t_hc3 = std::time::Instant::now();
                    hc_read(&streams, &self.layers[l].hc_ffn_read, ffn_norm, self.h.rms_eps, dm, n, &mut cur);
                    prof_add(0, t_hc3);

                    if has_moe {
                        let (group, exp_b, r_norm) = match &self.layers[l].ffn {
                            FfnWeights::Moe { group, exp_probs_b, routed_norm, .. } => (*group, exp_probs_b.clone(), routed_norm.clone()),
                            _ => unreachable!(),
                        };
                        self.run_moe(l as u32, group, &cur, &shortcut, &exp_b, &r_norm, n, &mut upd)?;
                    } else {
                        self.run_dense_ffn(l as u32, &cur, n, &mut upd)?;
                    }

                    let t_hc4 = std::time::Instant::now();
                    hc_write(&mut streams, &self.layers[l].hc_ffn_mix, &self.layers[l].hc_ffn_write, &upd, dm, n);
                    prof_add(0, t_hc4);
                }
            }
        }

        if l1 < self.h.n_layer {
            return Ok(Some(Carry { streams }));
        }

        let t_head = std::time::Instant::now();
        hc_read(&streams, &self.hc_head_read, &self.output_norm, self.h.rms_eps, dm, n, &mut cur);
        self.cap_tap(self.h.n_layer as u32, &cur, n);
        // Keep last hidden state(s) for native sm125 MTP head
        if self.mtp.is_some() {
            self.last_hidden.resize(n * dm, 0.0);
            self.last_hidden.copy_from_slice(&cur);
        }
        if let Some((out_logits, all_logits)) = logits {
            let nv = self.h.n_vocab;
            let n_rows = if all_logits { n } else { 1 };
            let x_head = if all_logits { &cur[..n * dm] } else { &cur[(n - 1) * dm..n * dm] };
            if let Some(tp) = self.tp.as_mut()
                && let Some(hh) = &tp.head_half
            {
                let half = hh.rows;
                let mut local_lg = vec![0.0f32; n_rows * half];
                mm_group(&mut [(hh.as_mat(), &mut local_lg)], x_head, dm, n_rows);
                tp.comm.gather_vocab_halves(&local_lg, &mut out_logits[..n_rows * nv], n_rows, nv)?;
            } else {
                let head = self.w.head()?;
                mm_group(&mut [(Mat::of(&head), &mut out_logits[..n_rows * nv])], x_head, dm, n_rows);
            }
        }
        prof_add(0, t_head);
        Ok(None)
    }

    /// Helper: runs top-k sigmoid/bias router selection & expert bucketing over `r_logits[n * ne]`.
    fn bucket_moe_routes(&self, r_logits: &[f32], exp_probs_b: &[f32], n: usize) -> Vec<(u32, Vec<(usize, f32)>)> {
        let ne = self.h.n_expert;
        let k_used = self.h.n_used;
        // Fast zero-overhead stack path for `n == 1` decode (eliminates 512 Vec allocs/layer = 14,336 allocs/tok!).
        if n == 1 && ne <= 512 {
            let mut scored = [(0.0f32, 0.0f32, 0u32); 512];
            for e in 0..ne {
                let p = sigmoid(r_logits[e]);
                let sel = (if self.h.bias_on_logits { r_logits[e] } else { p }) + exp_probs_b[e];
                scored[e] = (sel, p, e as u32);
            }
            let sl = &mut scored[..ne];
            let cmp = |a: &(f32, f32, u32), b: &(f32, f32, u32)| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2));
            sl.select_nth_unstable_by(k_used - 1, cmp);
            let top = &mut sl[..k_used];
            top.sort_by(cmp);
            let sum_p: f32 = if self.h.w_norm {
                top.iter().map(|x| x.1).sum::<f32>().max(1e-20)
            } else {
                1.0
            };
            let mut active = Vec::with_capacity(k_used);
            for &(_, p, e) in top.iter() {
                let wt = (p / sum_p) * self.h.w_scale;
                active.push((e, vec![(0usize, wt)]));
            }
            return active;
        }
        let mut by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        let mut scored: Vec<(f32, f32, usize)> = Vec::with_capacity(ne);
        for t in 0..n {
            let lr = &r_logits[t * ne..(t + 1) * ne];
            scored.clear();
            for e in 0..ne {
                let p = sigmoid(lr[e]);
                let sel = (if self.h.bias_on_logits { lr[e] } else { p }) + exp_probs_b[e];
                scored.push((sel, p, e));
            }
            let cmp = |a: &(f32, f32, usize), b: &(f32, f32, usize)| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2));
            scored.select_nth_unstable_by(k_used - 1, cmp);
            scored.truncate(k_used);
            scored.sort_by(cmp);
            let sum_p: f32 = if self.h.w_norm {
                scored.iter().map(|x| x.1).sum::<f32>().max(1e-20)
            } else {
                1.0
            };
            for &(_, p, e) in &scored {
                let wt = (p / sum_p) * self.h.w_scale;
                by_exp[e].push((t, wt));
            }
        }
        let mut active: Vec<(u32, Vec<(usize, f32)>)> = by_exp
            .into_iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .map(|(e, v)| (e as u32, v))
            .collect();
        active.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
        active
    }

    /// Runs a sharded MoE layer's overlapped prefill path (`n >= 32` + NPU):
    /// overlaps `[attn_gate] + [ffn_gate_inp, ffn_latent_down]` on NPU behind CPU `gdp_conv+rec` (or `mqa_attn+idx`),
    /// hides `pending_mix` RDMA behind router top-k bucketing, and overlaps `ffn_up_shexp` behind `moe_experts`!
    #[allow(clippy::too_many_arguments)]
    fn run_sharded_moe_layer_prefill(
        &mut self,
        l: usize,
        cur: &mut [f32],
        shortcut: &[f32],
        streams: &mut [f32],
        upd: &mut [f32],
        pos0: u32,
        n: usize,
    ) -> Result<()> {
        let dm = self.h.d_model;
        let lat = self.h.moe_latent;
        let ne = self.h.n_expert;
        let lu = l as u32;
        let is_recr = self.h.is_recr(l);
        let (group, exp_b, r_norm) = match &self.layers[l].ffn {
            FfnWeights::Moe { group, exp_probs_b, routed_norm, .. } => (*group, exp_probs_b.clone(), routed_norm.clone()),
            _ => unreachable!(),
        };
        let mut r_logits = vec![0.0f32; n * ne];
        let mut latent_in = vec![0.0f32; n * lat];
        let (prefetched, mut out_pending) = if is_recr {
            self.run_gdp_local_with_overlap(l, cur, n, upd, Some((shortcut, &mut r_logits, &mut latent_in)), true)?
        } else {
            self.run_mqa_local_with_overlap(l, cur, pos0, n, upd, Some((shortcut, &mut r_logits, &mut latent_in)), true)?
        };

        let mut active = if prefetched {
            let t_rk = std::time::Instant::now();
            let act = self.bucket_moe_routes(&r_logits, &exp_b, n);
            prof_add(6, t_rk);
            act
        } else {
            if out_pending {
                self.finish_deferred_attn_output(l, is_recr, n, upd)?;
                out_pending = false;
            }
            let (li, act) = self.run_moe_route_and_ldown(lu, shortcut, &exp_b, n)?;
            latent_in = li;
            act
        };

        // Hide NPU `attn_output` behind ~20% of routed experts, then finish `attn_output` and hide
        // the mixer RDMA `all_reduce` (`pending_mix`) behind the remaining ~80% of routed experts!
        let mut latent_out = if out_pending && active.len() >= 16 {
            let prep = self.prepare_moe_experts(lu, &latent_in, &mut active, n);
            let mut part_a = Vec::with_capacity(active.len().div_ceil(5));
            let mut part_b = Vec::with_capacity(active.len());
            for (i, item) in active.into_iter().enumerate() {
                if i % 5 == 0 {
                    part_a.push(item);
                } else {
                    part_b.push(item);
                }
            }
            let mut lo = vec![0.0f32; n * lat];
            self.run_moe_experts_slice(lu, group, &latent_in, &part_a, n, &prep, &mut lo);
            self.finish_deferred_attn_output(l, is_recr, n, upd)?;
            let t_ar = std::time::Instant::now();
            let pending_mix = self.tp.as_mut().unwrap().comm.all_reduce_start(upd)?;
            prof_add(if is_recr { 1 } else { 3 }, t_ar);
            self.run_moe_experts_slice(lu, group, &latent_in, &part_b, n, &prep, &mut lo);
            self.maybe_promote_experts(lu, &part_a, n);
            self.maybe_promote_experts(lu, &part_b, n);
            let t_arf = std::time::Instant::now();
            self.tp.as_mut().unwrap().comm.all_reduce_finish(pending_mix, upd)?;
            prof_add(if is_recr { 1 } else { 3 }, t_arf);
            lo
        } else {
            if out_pending {
                self.finish_deferred_attn_output(l, is_recr, n, upd)?;
            }
            let t_ar = std::time::Instant::now();
            let pending_mix = self.tp.as_mut().unwrap().comm.all_reduce_start(upd)?;
            prof_add(if is_recr { 1 } else { 3 }, t_ar);
            let lo = self.run_moe_experts_only(lu, group, &latent_in, active, n)?;
            let t_arf = std::time::Instant::now();
            self.tp.as_mut().unwrap().comm.all_reduce_finish(pending_mix, upd)?;
            prof_add(if is_recr { 1 } else { 3 }, t_arf);
            lo
        };

        // Immediately kick off the 1.5 MiB `latent_out` all-reduce asynchronously behind hc_write/hc_read + shared expert!
        let t_lat_s = std::time::Instant::now();
        let pending_lat = self.tp.as_mut().unwrap().comm.all_reduce_start(&latent_out)?;
        prof_add(6, t_lat_s);

        let t_hc2 = std::time::Instant::now();
        hc_write(streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, upd, dm, n);
        let ffn_norm = self.layers[l].ffn_norm.as_ref().unwrap();
        hc_read(streams, &self.layers[l].hc_ffn_read, ffn_norm, self.h.rms_eps, dm, n, cur);
        prof_add(0, t_hc2);

        let t_sh = std::time::Instant::now();
        let d_ff_exp_full = self.h.ff_exp_len[l];
        TL_MOE_SCRATCH.with(|cell| -> Result<()> {
            let mut sc = cell.borrow_mut();
            ensure_f32(&mut sc.sh_h, n * d_ff_exp_full);
            ensure_f32(&mut sc.routed_up, n * dm);
            let MoeScratch { sh_h, routed_up, .. } = &mut *sc;
            let sh_h = &mut sh_h[..n * d_ff_exp_full];
            let routed_up = &mut routed_up[..n * dm];

            // Shared expert up (overlapped with in-flight `pending_lat` RDMA + NPU/CPU split!)
            if let Some(ref om) = self.dense_cache[l].ffn_up_shexp {
                mm_group(&mut [(om.as_mat(), sh_h)], cur, dm, n);
            } else {
                let t_su = self.w.layer(lu, "ffn_up_shexp.weight")?;
                mm_group(&mut [(Mat::of(&t_su), sh_h)], cur, dm, n);
            }
            clamped_relu2_inplace(sh_h, self.h.relu_clamp);

            // Launch `ffn_down_shexp` asynchronously on NPU while finishing `pending_lat` + `rms_norm` + CPU `ffn_latent_up`!
            let dn_npu = if let Some(ref om) = self.dense_cache[l].ffn_down_shexp {
                // SAFETY: `sh_h` and `upd` stay alive until `npu::finish()` below.
                unsafe { crate::npu::apply_begin(&mut [(om.as_mat(), upd)], sh_h, n) }
            } else {
                let t_sd = self.w.layer(lu, "ffn_down_shexp.weight")?;
                unsafe { crate::npu::apply_begin(&mut [(Mat::of(&t_sd), upd)], sh_h, n) }
            };

            self.tp.as_mut().unwrap().comm.all_reduce_finish(pending_lat, &mut latent_out)?;
            let eps = self.h.rms_eps;
            if n >= 8 {
                let lp = SyncPtr::new(&mut latent_out);
                each(n, &|t| {
                    // SAFETY: disjoint `[t * lat .. (t + 1) * lat]`.
                    rms_norm_inplace(unsafe { lp.slice(t * lat, lat) }, &r_norm, eps);
                });
            } else {
                for t in 0..n {
                    rms_norm_inplace(&mut latent_out[t * lat..(t + 1) * lat], &r_norm, eps);
                }
            }

            let overlap_lup = dn_npu && crate::switches::get("TORC_NPU_OVERLAP_LUP").is_none_or(|v| v != "0");
            if overlap_lup {
                if let Some(ref om) = self.dense_cache[l].ffn_latent_up {
                    mm_group_cpu(&mut [(om.as_mat(), routed_up)], &latent_out, lat, n);
                } else {
                    let t_lup = self.w.layer(lu, "ffn_latent_up.weight")?;
                    mm_group_cpu(&mut [(Mat::of(&t_lup), routed_up)], &latent_out, lat, n);
                }
            }
            let dn_ok = if dn_npu { crate::npu::finish() } else { false };
            if !dn_ok {
                if let Some(ref om) = self.dense_cache[l].ffn_down_shexp {
                    mm_group(&mut [(om.as_mat(), upd)], sh_h, d_ff_exp_full, n);
                } else {
                    let t_sd = self.w.layer(lu, "ffn_down_shexp.weight")?;
                    mm_group(&mut [(Mat::of(&t_sd), upd)], sh_h, d_ff_exp_full, n);
                }
            }
            if !overlap_lup {
                if let Some(ref om) = self.dense_cache[l].ffn_latent_up {
                    mm_group(&mut [(om.as_mat(), routed_up)], &latent_out, lat, n);
                } else {
                    let t_lup = self.w.layer(lu, "ffn_latent_up.weight")?;
                    mm_group(&mut [(Mat::of(&t_lup), routed_up)], &latent_out, lat, n);
                }
            }
            let op = SyncPtr::new(upd);
            let rp = &*routed_up;
            each(n, &|t| {
                // SAFETY: disjoint `[t * dm .. (t + 1) * dm]`.
                let dst = unsafe { op.slice(t * dm, dm) };
                let src = &rp[t * dm..(t + 1) * dm];
                for i in 0..dm {
                    dst[i] += src[i];
                }
            });
            Ok(())
        })?;
        prof_add(6, t_sh);
        Ok(())
    }

    fn run_gdp(&mut self, l: usize, x: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
        self.run_gdp_local(l, x, n, out)?;
        if self.tp_mixer_sharded(l) {
            let t_ar = std::time::Instant::now();
            self.tp.as_mut().unwrap().comm.all_reduce_sum(out)?;
            prof_add(1, t_ar);
        }
        Ok(())
    }

    fn finish_deferred_attn_output(&mut self, l: usize, is_recr: bool, n: usize, upd: &mut [f32]) -> Result<()> {
        let lu = l as u32;
        let t_fin = std::time::Instant::now();
        let ok = crate::npu::finish();
        prof_add(if is_recr { 1 } else { 3 }, t_fin);
        if ok {
            return Ok(());
        }
        let t_fb = std::time::Instant::now();
        let sharded = self.tp_mixer_sharded(l);
        if is_recr {
            let ng = if sharded { self.h.ssm_n_group / 2 } else { self.h.ssm_n_group };
            let d_g = ng * self.h.ssm_v_dim;
            let mut rec_tmp = Vec::new();
            TL_GDP_SCRATCH.with(|cell| {
                let sc = cell.borrow();
                rec_tmp.extend_from_slice(&sc.rec_out[..n * d_g]);
            });
            if sharded {
                let to = self.tp.as_ref().unwrap().layers[l].attn_output.as_ref().unwrap().as_mat();
                mm_group(&mut [(to, upd)], &rec_tmp, d_g, n);
            } else if let Some(ref om) = self.dense_cache[l].attn_output {
                mm_group(&mut [(om.as_mat(), upd)], &rec_tmp, d_g, n);
            } else {
                let to = self.w.layer(lu, "attn_output.weight")?;
                mm_group(&mut [(Mat::of(&to), upd)], &rec_tmp, d_g, n);
            }
        } else {
            let nh = if sharded { self.h.n_head / 2 } else { self.h.n_head };
            let qd = nh * self.h.head_dim;
            let mut att_tmp = Vec::new();
            TL_MQA_SCRATCH.with(|cell| {
                let sc = cell.borrow();
                att_tmp.extend_from_slice(&sc.att[..n * qd]);
            });
            if sharded {
                let to = self.tp.as_ref().unwrap().layers[l].attn_output.as_ref().unwrap().as_mat();
                mm_group(&mut [(to, upd)], &att_tmp, qd, n);
            } else if let Some(ref om) = self.dense_cache[l].attn_output.as_ref().or(self.dense_cache[l].mtp_output.as_ref()) {
                mm_group(&mut [(om.as_mat(), upd)], &att_tmp, qd, n);
            } else {
                let to = self.w.layer(lu, "attn_output.weight")?;
                mm_group(&mut [(Mat::of(&to), upd)], &att_tmp, qd, n);
            }
        }
        prof_add(if is_recr { 1 } else { 3 }, t_fb);
        Ok(())
    }

    fn run_gdp_local(&mut self, l: usize, x: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
        let _ = self.run_gdp_local_with_overlap(l, x, n, out, None, false)?;
        Ok(())
    }

    /// GDP mixer pass using reusable hugepage scratch buffers.
    /// On prefill (`n >= 128` + NPU + `TORC_NPU_PIPE`), overlaps Half-Block B input projections behind
    /// Half-Block A `conv1d+rec`, then overlaps `[attn_gate]` (+ optional MoE `[ffn_gate_inp, ffn_latent_down]`)
    /// behind Half-Block B `conv1d+rec`, and optionally leaves `attn_output` in flight on NPU!
    fn run_gdp_local_with_overlap(
        &mut self,
        l: usize,
        x: &[f32],
        n: usize,
        out: &mut [f32],
        mut moe_overlap: Option<(&[f32], &mut [f32], &mut [f32])>,
        defer_out_finish: bool,
    ) -> Result<(bool, bool)> {
        let lu = l as u32;
        let sharded = self.tp_mixer_sharded(l);
        let dm = self.h.d_model;
        let ng = if sharded { self.h.ssm_n_group / 2 } else { self.h.ssm_n_group };
        let d = self.h.ssm_d_state;
        let v = self.h.ssm_v_dim;
        let r = self.h.ssm_r;
        let ch = ng * (d + d * r + v * r);
        let d_q = ng * d;
        let d_k = ng * d * r;
        let d_v = ng * v * r;
        let d_g = ng * v;

        TL_GDP_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            ensure_f32(&mut sc.q_buf, n * d_q);
            ensure_f32(&mut sc.k_buf, n * d_k);
            ensure_f32(&mut sc.v_buf, n * d_v);
            ensure_f32(&mut sc.gate_buf, n * d_g);
            ensure_f32(&mut sc.beta, n * ng * r);
            ensure_f32(&mut sc.g_val, n * ng);
            ensure_f32(&mut sc.qkv, n * ch);
            ensure_f32(&mut sc.mixed, n * ch);
            ensure_f32(&mut sc.rec_out, n * d_g);
            let GdpScratch { q_buf, k_buf, v_buf, gate_buf, beta, g_val, qkv, mixed, rec_out } = &mut *sc;
            let q_buf = &mut q_buf[..n * d_q];
            let k_buf = &mut k_buf[..n * d_k];
            let v_buf = &mut v_buf[..n * d_v];
            let gate_buf = &mut gate_buf[..n * d_g];
            let beta = &mut beta[..n * ng * r];
            let g_val = &mut g_val[..n * ng];
            let qkv = &mut qkv[..n * ch];
            let mixed = &mut mixed[..n * ch];
            let rec_out = &mut rec_out[..n * d_g];

            let npu_overlap = n >= 32 && crate::npu::usable();
            let verifying = self.gdp[l].as_ref().is_some_and(|s| s.verifying);
            let use_pipe = npu_overlap
                && !verifying
                && n >= 128
                && crate::switches::get("TORC_NPU_PIPE").is_none_or(|v| v != "0");

            let (mut tq_r, mut tk_r, mut tv_r, mut tg_r, mut tbeta_r, mut talpha_r) =
                (None, None, None, None, None, None);
            let (mq, mk, mv, mg, mb, ma, has_npu_ba) = if sharded {
                let tl = &self.tp.as_ref().unwrap().layers[l];
                let mb = tl.ssm_beta.as_ref().unwrap().as_mat();
                let ma = tl.ssm_alpha.as_ref().unwrap().as_mat();
                let ok = mb.ty != 0 && ma.ty != 0;
                (
                    tl.attn_q.as_ref().unwrap().as_mat(),
                    tl.attn_k.as_ref().unwrap().as_mat(),
                    tl.attn_v.as_ref().unwrap().as_mat(),
                    tl.attn_gate.as_ref().unwrap().as_mat(),
                    mb,
                    ma,
                    ok,
                )
            } else {
                let dc = &self.dense_cache[l];
                let mq = if let Some(ref om) = dc.attn_q { om.as_mat() } else { tq_r = Some(self.w.layer(lu, "attn_q.weight")?); Mat::of(tq_r.as_ref().unwrap()) };
                let mk = if let Some(ref om) = dc.attn_k { om.as_mat() } else { tk_r = Some(self.w.layer(lu, "attn_k.weight")?); Mat::of(tk_r.as_ref().unwrap()) };
                let mv = if let Some(ref om) = dc.attn_v { om.as_mat() } else { tv_r = Some(self.w.layer(lu, "attn_v.weight")?); Mat::of(tv_r.as_ref().unwrap()) };
                let mg = if let Some(ref om) = dc.attn_gate { om.as_mat() } else { tg_r = Some(self.w.layer(lu, "attn_gate.weight")?); Mat::of(tg_r.as_ref().unwrap()) };
                tbeta_r = Some(self.w.layer(lu, "ssm_beta.weight")?);
                talpha_r = Some(self.w.layer(lu, "ssm_alpha.weight")?);
                let tb = tbeta_r.as_ref().unwrap();
                let ta = talpha_r.as_ref().unwrap();
                let ok = tb.t.ty != 0 && ta.t.ty != 0;
                (mq, mk, mv, mg, Mat::of(tb), Mat::of(ta), ok)
            };

            let mut gate_pending = false;
            let mut moe_pending = false;
            let ssm_norm_vec;
            let ssm_norm: &[f32];
            let q_scale = 1.0f32 / (d as f32).sqrt();

            if use_pipe && has_npu_ba {
                let m = n / 2;
                let nm = n - m;
                let br = ng * r;
                let t0 = std::time::Instant::now();
                mm_group(
                    &mut [
                        (mq, &mut q_buf[..m * d_q]),
                        (mk, &mut k_buf[..m * d_k]),
                        (mv, &mut v_buf[..m * d_v]),
                        (mb, &mut beta[..m * br]),
                        (ma, &mut g_val[..m * ng]),
                    ],
                    &x[..m * dm],
                    dm,
                    m,
                );
                prof_add(1, t0);

                // Stage 2: Half-Block B input projections on NPU || Half-Block A pack+conv1d+rec on CPU.
                // SAFETY: Block B slices remain live & untouched until `npu::finish()`.
                let b_pending = unsafe {
                    crate::npu::apply_begin(
                        &mut [
                            (mq, &mut q_buf[m * d_q..]),
                            (mk, &mut k_buf[m * d_k..]),
                            (mv, &mut v_buf[m * d_v..]),
                            (mb, &mut beta[m * br..]),
                            (ma, &mut g_val[m * ng..]),
                        ],
                        &x[m * dm..],
                        nm,
                    )
                };
                let t1a = std::time::Instant::now();
                {
                    let MixerWeights::Gdp { conv1d, a, dt_bias, ssm_norm: sn } = &self.layers[l].mixer else { unreachable!() };
                    ssm_norm = sn;
                    let decay_min = self.h.ssm_decay_min;
                    prepare_gdp_range(
                        &q_buf[..m * d_q], &k_buf[..m * d_k], &v_buf[..m * d_v],
                        &mut qkv[..m * ch], &mut beta[..m * br], &mut g_val[..m * ng],
                        a, dt_bias, decay_min, d_q, d_k, d_v, ng, r, ch, m,
                    );
                    let state = self.gdp[l].as_mut().expect("GDP state");
                    run_conv1d_silu(&mut state.conv, &qkv[..m * ch], conv1d, ch, m, &mut mixed[..m * ch]);
                    run_gdp_rec(
                        &mut state.ssm, None, &mut mixed[..m * ch], &beta[..m * br], &g_val[..m * ng],
                        ng, d, v, r, ch, m, q_scale, &mut rec_out[..m * d_g],
                    );
                }
                let _ = ssm_norm;
                prof_add(2, t1a);

                let b_ok = if b_pending {
                    let tf = std::time::Instant::now();
                    let ok = crate::npu::finish();
                    prof_add(1, tf);
                    ok
                } else {
                    false
                };
                if !b_ok {
                    let tfb = std::time::Instant::now();
                    mm_group(
                        &mut [
                            (mq, &mut q_buf[m * d_q..]),
                            (mk, &mut k_buf[m * d_k..]),
                            (mv, &mut v_buf[m * d_v..]),
                            (mb, &mut beta[m * br..]),
                            (ma, &mut g_val[m * ng..]),
                        ],
                        &x[m * dm..],
                        dm,
                        nm,
                    );
                    prof_add(1, tfb);
                }

                // Stage 3: Full `[attn_gate]` (+ optional MoE router/ldown) on NPU || Half-Block B pack+conv1d+rec on CPU!
                if let Some((shortcut, ref mut r_logits, ref mut latent_in)) = moe_overlap {
                    let t_gate = self.w.layer(lu, "ffn_gate_inp.weight")?;
                    let t_ldown_r;
                    let m_ldown = if let Some(ref om) = self.dense_cache[l].ffn_latent_down {
                        om.as_mat()
                    } else {
                        t_ldown_r = self.w.layer(lu, "ffn_latent_down.weight")?;
                        Mat::of(&t_ldown_r)
                    };
                    if t_gate.t.ty != 0 {
                        let mut g0 = [(mg, &mut gate_buf[..])];
                        let mut g1 = [(Mat::of(&t_gate), &mut r_logits[..]), (m_ldown, &mut latent_in[..])];
                        // SAFETY: `gate_buf`, `r_logits`, `latent_in` stay live and untouched until `npu::finish()` below.
                        if unsafe { crate::npu::apply_begin_groups(&mut [(x, &mut g0), (shortcut, &mut g1)], n) } {
                            gate_pending = true;
                            moe_pending = true;
                        }
                    }
                }
                if !gate_pending
                    && unsafe { crate::npu::apply_begin(&mut [(mg, gate_buf)], x, n) }
                {
                    gate_pending = true;
                }

                let t1b_pipe = std::time::Instant::now();
                {
                    let MixerWeights::Gdp { conv1d, a, dt_bias, ssm_norm: sn } = &self.layers[l].mixer else { unreachable!() };
                    ssm_norm_vec = sn;
                    let decay_min = self.h.ssm_decay_min;
                    prepare_gdp_range(
                        &q_buf[m * d_q..], &k_buf[m * d_k..], &v_buf[m * d_v..],
                        &mut qkv[m * ch..], &mut beta[m * br..], &mut g_val[m * ng..],
                        a, dt_bias, decay_min, d_q, d_k, d_v, ng, r, ch, nm,
                    );
                    let state = self.gdp[l].as_mut().expect("GDP state");
                    run_conv1d_silu(&mut state.conv, &qkv[m * ch..], conv1d, ch, nm, &mut mixed[m * ch..]);
                    run_gdp_rec(
                        &mut state.ssm, None, &mut mixed[m * ch..], &beta[m * br..], &g_val[m * ng..],
                        ng, d, v, r, ch, nm, q_scale, &mut rec_out[m * d_g..],
                    );
                }
                prof_add(2, t1b_pipe);

                if !gate_pending {
                    let tfg = std::time::Instant::now();
                    mm_group(&mut [(mg, gate_buf)], x, dm, n);
                    prof_add(1, tfg);
                }
            } else {
                let t0 = std::time::Instant::now();
                if npu_overlap && has_npu_ba {
                    mm_group(&mut [(mq, q_buf), (mk, k_buf), (mv, v_buf), (mb, beta), (ma, g_val)], x, dm, n);
                    if let Some((shortcut, ref mut r_logits, ref mut latent_in)) = moe_overlap {
                        let t_gate = self.w.layer(lu, "ffn_gate_inp.weight")?;
                        let t_ldown_r;
                        let m_ldown = if let Some(ref om) = self.dense_cache[l].ffn_latent_down {
                            om.as_mat()
                        } else {
                            t_ldown_r = self.w.layer(lu, "ffn_latent_down.weight")?;
                            Mat::of(&t_ldown_r)
                        };
                        if t_gate.t.ty != 0 {
                            let mut g0 = [(mg, &mut gate_buf[..])];
                            let mut g1 = [(Mat::of(&t_gate), &mut r_logits[..]), (m_ldown, &mut latent_in[..])];
                            if unsafe { crate::npu::apply_begin_groups(&mut [(x, &mut g0), (shortcut, &mut g1)], n) } {
                                gate_pending = true;
                                moe_pending = true;
                            }
                        }
                    }
                    if !gate_pending {
                        if unsafe { crate::npu::apply_begin(&mut [(mg, gate_buf)], x, n) } {
                            gate_pending = true;
                        } else {
                            mm_group(&mut [(mg, gate_buf)], x, dm, n);
                        }
                    }
                } else if has_npu_ba {
                    mm_group(&mut [(mq, q_buf), (mk, k_buf), (mv, v_buf), (mg, gate_buf), (mb, beta), (ma, g_val)], x, dm, n);
                } else if sharded {
                    mm_group(&mut [(mq, q_buf), (mk, k_buf), (mv, v_buf), (mg, gate_buf)], x, dm, n);
                    mm_owned_mat(&mb, x, beta, n);
                    mm_owned_mat(&ma, x, g_val, n);
                } else {
                    mm_group(&mut [(mq, q_buf), (mk, k_buf), (mv, v_buf), (mg, gate_buf)], x, dm, n);
                    mm_any(tbeta_r.as_ref().unwrap(), x, beta, n);
                    mm_any(talpha_r.as_ref().unwrap(), x, g_val, n);
                }
                prof_add(1, t0);

                let t1 = std::time::Instant::now();
                let MixerWeights::Gdp { conv1d, a, dt_bias, ssm_norm: sn } = &self.layers[l].mixer else { unreachable!() };
                ssm_norm_vec = sn;
                let decay_min = self.h.ssm_decay_min;
                prepare_gdp_range(q_buf, k_buf, v_buf, qkv, beta, g_val, a, dt_bias, decay_min, d_q, d_k, d_v, ng, r, ch, n);
                let state = self.gdp[l].as_mut().expect("GDP state");
                let save_ssm = state.verifying;
                if save_ssm {
                    state.base_conv.copy_from_slice(&state.conv);
                    state.log_n = n;
                    state.log_qkv = qkv.to_vec();
                    state.log_beta = beta.to_vec();
                    state.log_g = g_val.to_vec();
                }
                run_conv1d_silu(&mut state.conv, qkv, conv1d, ch, n, mixed);
                run_gdp_rec(
                    &mut state.ssm,
                    if save_ssm { Some(&mut state.base_ssm) } else { None },
                    mixed,
                    beta,
                    g_val,
                    ng,
                    d,
                    v,
                    r,
                    ch,
                    n,
                    q_scale,
                    rec_out,
                );
                prof_add(2, t1);
            }

            let mut moe_done = false;
            if gate_pending {
                let t_fin = std::time::Instant::now();
                let ok = crate::npu::finish();
                prof_add(1, t_fin);
                if ok {
                    moe_done = moe_pending;
                } else {
                    let t_fb = std::time::Instant::now();
                    mm_group(&mut [(mg, gate_buf)], x, dm, n);
                    prof_add(1, t_fb);
                }
            }

            let t1b = std::time::Instant::now();
            // Gated RMS norm: `rec_out *= silu(gate_buf)`, per-head RMS norm (`v=64`), multiply by `ssm_norm`
            let eps = self.h.rms_eps;
            let rp = SyncPtr::new(rec_out);
            let gb_ref = &*gate_buf;
            each(n, &|t| {
                // SAFETY: disjoint `[t*d_g .. (t+1)*d_g]`
                let ro = unsafe { rp.slice(t * d_g, d_g) };
                let ga = &gb_ref[t * d_g..(t + 1) * d_g];
                mul_silu_inplace(ro, ga);
                for hi in 0..ng {
                    let hr = &mut ro[hi * v..(hi + 1) * v];
                    let mut ss = 0.0f64;
                    for &val in hr.iter() {
                        ss += (val * val) as f64;
                    }
                    let inv = 1.0f32 / ((ss / v as f64) as f32 + eps).sqrt();
                    let wn = &ssm_norm_vec[hi * v..(hi + 1) * v];
                    for j in 0..v {
                        hr[j] = hr[j] * inv * wn[j];
                    }
                }
            });
            prof_add(2, t1b);

            let to_r;
            let to = if sharded {
                self.tp.as_ref().unwrap().layers[l].attn_output.as_ref().unwrap().as_mat()
            } else if let Some(ref om) = self.dense_cache[l].attn_output {
                om.as_mat()
            } else {
                to_r = self.w.layer(lu, "attn_output.weight")?;
                Mat::of(&to_r)
            };
            let out_pending = if defer_out_finish && n >= 32 && crate::npu::usable() {
                // SAFETY: `rec_out` (`TL_GDP_SCRATCH`) and `out` remain live and untouched until `finish_deferred_attn_output()`.
                unsafe { crate::npu::apply_begin(&mut [(to, out)], rec_out, n) }
            } else {
                false
            };
            if !out_pending {
                let t2 = std::time::Instant::now();
                mm_group(&mut [(to, out)], rec_out, d_g, n);
                prof_add(1, t2);
            }
            Ok((moe_done, out_pending))
        })
    }

    fn run_mqa(&mut self, l: usize, x: &[f32], pos0: u32, n: usize, out: &mut [f32]) -> Result<()> {
        self.run_mqa_local(l, x, pos0, n, out)?;
        if self.tp_mixer_sharded(l) {
            let t_ar = std::time::Instant::now();
            self.tp.as_mut().unwrap().comm.all_reduce_sum(out)?;
            prof_add(3, t_ar);
        }
        Ok(())
    }

    fn run_mqa_local(&mut self, l: usize, x: &[f32], pos0: u32, n: usize, out: &mut [f32]) -> Result<()> {
        let _ = self.run_mqa_local_with_overlap(l, x, pos0, n, out, None, false)?;
        Ok(())
    }

    fn run_mqa_local_with_overlap(
        &mut self,
        l: usize,
        x: &[f32],
        pos0: u32,
        n: usize,
        out: &mut [f32],
        moe_overlap: Option<(&[f32], &mut [f32], &mut [f32])>,
        defer_out_finish: bool,
    ) -> Result<(bool, bool)> {
        let lu = l as u32;
        let MixerWeights::Mqa { idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b } = &self.layers[l].mixer else {
            unreachable!()
        };
        let (iqn, iqnb, ikn, iknb) = (idx_q_norm.clone(), idx_q_norm_b.clone(), idx_k_norm.clone(), idx_k_norm_b.clone());
        let mut mqa = self.mqa[l].take().expect("MQA state");
        let use_tp_mqa = self.tp_mixer_sharded(l);
        let res = self.run_mqa_impl(lu, x, pos0, n, &iqn, &iqnb, &ikn, &iknb, &mut mqa, out, use_tp_mqa, moe_overlap, defer_out_finish);
        self.mqa[l] = Some(mqa);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mqa_impl(
        &self,
        lu: u32,
        x: &[f32],
        pos0: u32,
        n: usize,
        idx_q_norm: &[f32],
        idx_q_norm_b: &[f32],
        idx_k_norm: &[f32],
        idx_k_norm_b: &[f32],
        mqa: &mut MqaState,
        out: &mut [f32],
        use_tp_mqa: bool,
        mut moe_overlap: Option<(&[f32], &mut [f32], &mut [f32])>,
        defer_out_finish: bool,
    ) -> Result<(bool, bool)> {
        let dm = self.h.d_model;
        let nh = if use_tp_mqa { self.h.n_head / 2 } else { self.h.n_head };
        let hd = self.h.head_dim;
        let qd = nh * hd;
        let idim = self.h.idx_head_dim;
        let inh = self.h.idx_n_head;
        let top_k = self.h.idx_top_k;
        let max_pos = pos0 as usize + n;

        TL_MQA_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            ensure_f32(&mut sc.q, n * qd);
            ensure_f32(&mut sc.k, n * hd);
            ensure_f32(&mut sc.v, n * hd);
            ensure_f32(&mut sc.ik, n * idim);
            if max_pos > top_k {
                ensure_f32(&mut sc.iw, n * inh);
                ensure_f32(&mut sc.x_ln, n * dm);
                ensure_f32(&mut sc.iq, n * inh * idim);
            }
            ensure_f32(&mut sc.att, n * qd);
            let MqaScratch { q, k, v, ik, iw, att, x_ln, iq, sel_rows, sel_nv } = &mut *sc;
            let q = &mut q[..n * qd];
            let k = &mut k[..n * hd];
            let v = &mut v[..n * hd];
            let ik = &mut ik[..n * idim];
            let att = &mut att[..n * qd];

            let t0 = std::time::Instant::now();
            let dc = &self.dense_cache[lu as usize];
            let tk_ref;
            let mk = if let Some(ref om) = dc.mqa_k {
                om.as_mat()
            } else {
                tk_ref = self.w.layer(lu, "attn_k.weight")?;
                Mat::of(&tk_ref)
            };
            let tv_ref;
            let mv = if let Some(ref om) = dc.mqa_v {
                om.as_mat()
            } else {
                tv_ref = self.w.layer(lu, "attn_v.weight")?;
                Mat::of(&tv_ref)
            };
            let t_ik = self.w.layer(lu, "indexer.attn_k.weight")?;
            let t_ip = if max_pos > top_k { Some(self.w.layer(lu, "indexer.proj.weight")?) } else { None };
            let tq_r;
            let mq = if use_tp_mqa {
                self.tp.as_ref().unwrap().layers[lu as usize].attn_q.as_ref().unwrap().as_mat()
            } else if let Some(ref om) = dc.attn_q.as_ref().or(dc.mtp_q.as_ref()) {
                om.as_mat()
            } else {
                tq_r = self.w.layer(lu, "attn_q.weight")?;
                Mat::of(&tq_r)
            };
            let fuse_ik = t_ik.t.ty != 0;
            let fuse_ip = t_ip.as_ref().is_some_and(|t| t.t.ty != 0);
            if fuse_ik && fuse_ip {
                let mip = Mat::of(t_ip.as_ref().unwrap());
                mm_group(
                    &mut [(mq, q), (mk, k), (mv, v), (Mat::of(&t_ik), ik), (mip, &mut iw[..n * inh])],
                    x,
                    dm,
                    n,
                );
            } else if fuse_ik {
                mm_group(&mut [(mq, q), (mk, k), (mv, v), (Mat::of(&t_ik), ik)], x, dm, n);
            } else {
                mm_group(&mut [(mq, q), (mk, k), (mv, v)], x, dm, n);
            }
            prof_add(3, t0);

            let t1 = std::time::Instant::now();
            // Write KV cache (NoPE — no rotary embedding)
            for t in 0..n {
                mqa.kv.put_row(0, pos0 as usize + t, hd, &k[t * hd..(t + 1) * hd], &v[t * hd..(t + 1) * hd]);
            }
            if !fuse_ik {
                mm_any(&t_ik, x, ik, n);
            }
            if n >= 16 {
                let ik_ref = &*ik;
                let ik_dst = SyncPtr::new(&mut mqa.idx_k);
                let iks_dst = SyncPtr::new(&mut mqa.idx_ks);
                let ln_eps = self.h.ln_eps;
                let p0 = pos0 as usize;
                each(n, &|t| {
                    let mut ik_n = [0.0f32; 256];
                    let sl = &mut ik_n[..idim];
                    layer_norm(sl, &ik_ref[t * idim..(t + 1) * idim], idx_k_norm, idx_k_norm_b, ln_eps);
                    let pos = p0 + t;
                    // SAFETY: each token `t` owns disjoint `pos * idim .. (pos + 1) * idim` and `idx_ks[pos]`.
                    let sc = quant8(sl, unsafe { ik_dst.slice(pos * idim, idim) });
                    unsafe { *iks_dst.at(pos) = sc };
                });
            } else {
                let mut ik_n = [0.0f32; 256];
                let sl = &mut ik_n[..idim];
                for t in 0..n {
                    layer_norm(sl, &ik[t * idim..(t + 1) * idim], idx_k_norm, idx_k_norm_b, self.h.ln_eps);
                    mqa.put_idx_k(pos0 as usize + t, sl);
                }
            }

            let fa = if use_tp_mqa { &self.fattn } else { &self.fattn_full };
            let mut moe_pending = false;
            if max_pos <= top_k {
                // Start async MoE `[ffn_gate_inp, ffn_latent_down]` on NPU while CPU runs dense causal MQA!
                if n >= 32
                    && crate::npu::usable()
                    && let Some((shortcut, ref mut r_logits, ref mut latent_in)) = moe_overlap
                {
                    let t_gate = self.w.layer(lu, "ffn_gate_inp.weight")?;
                    let t_ldown_r;
                    let m_ldown = if let Some(ref om) = self.dense_cache[lu as usize].ffn_latent_down {
                        om.as_mat()
                    } else {
                        t_ldown_r = self.w.layer(lu, "ffn_latent_down.weight")?;
                        Mat::of(&t_ldown_r)
                    };
                    if t_gate.t.ty != 0 {
                        moe_pending = unsafe {
                            crate::npu::apply_begin(
                                &mut [(Mat::of(&t_gate), &mut r_logits[..]), (m_ldown, &mut latent_in[..])],
                                shortcut,
                                n,
                            )
                        };
                    }
                }
                #[cfg(feature = "gpu")]
                let gpu_hi = {
                    mqa.kv.qsa = false;
                    crate::gpu::run_block(&mqa.kv, fa, q, qd, n, pos0 as usize, att)
                };
                #[cfg(not(feature = "gpu"))]
                let gpu_hi: Option<usize> = None;
                if let Some(hi) = gpu_hi {
                    mqa.kv.gpu_lo = hi;
                } else {
                    fa.run_block(&mqa.kv, q, qd, n, pos0, att, None);
                }
            } else {
                // Lightning Indexer: select top_k causal positions per token
                let x_ln = &mut x_ln[..n * dm];
                let iq = &mut iq[..n * inh * idim];
                let iw = &mut iw[..n * inh];
                let xlp = SyncPtr::new(x_ln);
                let ln_eps = self.h.ln_eps;
                each(n, &|t| {
                    // SAFETY: disjoint `[t*dm..(t+1)*dm]`
                    let dst = unsafe { xlp.slice(t * dm, dm) };
                    layer_norm(dst, &x[t * dm..(t + 1) * dm], idx_q_norm, idx_q_norm_b, ln_eps);
                });
                let t_iq = self.w.layer(lu, "indexer.attn_q_b.weight")?;
                mm_any(&t_iq, x_ln, iq, n);
                if !fuse_ip {
                    mm_any(t_ip.as_ref().unwrap(), x, iw, n);
                }
                let w_scale = 1.0f32 / ((idim * inh) as f32).sqrt();
                for v_w in iw.iter_mut() {
                    *v_w *= w_scale;
                }
                // Now launch async MoE `[ffn_gate_inp, ffn_latent_down]` on NPU while CPU scores Lightning Indexer + runs Flash MQA!
                if n >= 32
                    && crate::npu::usable()
                    && let Some((shortcut, ref mut r_logits, ref mut latent_in)) = moe_overlap
                {
                    let t_gate = self.w.layer(lu, "ffn_gate_inp.weight")?;
                    let t_ldown_r;
                    let m_ldown = if let Some(ref om) = self.dense_cache[lu as usize].ffn_latent_down {
                        om.as_mat()
                    } else {
                        t_ldown_r = self.w.layer(lu, "ffn_latent_down.weight")?;
                        Mat::of(&t_ldown_r)
                    };
                    if t_gate.t.ty != 0 {
                        moe_pending = unsafe {
                            crate::npu::apply_begin(
                                &mut [(Mat::of(&t_gate), &mut r_logits[..]), (m_ldown, &mut latent_in[..])],
                                shortcut,
                                n,
                            )
                        };
                    }
                }
                let stride = max_pos;
                let need_sel = n * stride;
                let grew = sel_rows.capacity() < need_sel;
                sel_rows.resize(need_sel, 0);
                sel_rows.fill(0);
                if grew {
                    advise_hugepage(sel_rows);
                }
                sel_nv.resize(n, u32::MAX);
                sel_nv.fill(u32::MAX);
                let srp = SyncPtr::new(sel_rows);
                let snp = SyncPtr::new(sel_nv);
                let idx_k = &mqa.idx_k;
                let idx_ks = &mqa.idx_ks;
                let iq_ref = &*iq;
                let iw_ref = &*iw;
                #[cfg(target_arch = "aarch64")]
                let fast_idx = inh == 4 && idim == 128 && std::arch::is_aarch64_feature_detected!("dotprod");
                thread_local! {
                    static TL_IDX_SCORES: core::cell::RefCell<Vec<(f32, usize)>> = const { core::cell::RefCell::new(Vec::new()) };
                }
                each(n, &|t| {
                    let avail = pos0 as usize + t + 1;
                    if avail <= top_k {
                        return;
                    }
                    let mut qi8 = [0i8; 8 * 128];
                    let mut qs = [0.0f32; 8];
                    for hi in 0..inh {
                        qs[hi] = quant8(
                            &iq_ref[(t * inh + hi) * idim..(t * inh + hi + 1) * idim],
                            &mut qi8[hi * idim..(hi + 1) * idim],
                        );
                    }
                    let wr = &iw_ref[t * inh..(t + 1) * inh];
                    TL_IDX_SCORES.with(|cell| {
                        let mut scores = cell.borrow_mut();
                        scores.clear();
                        let cap = scores.capacity();
                        if cap < avail {
                            scores.reserve(avail - cap);
                        }
                        #[cfg(target_arch = "aarch64")]
                        if fast_idx {
                            let ws = [qs[0] * wr[0], qs[1] * wr[1], qs[2] * wr[2], qs[3] * wr[3]];
                            // SAFETY: `dotprod` checked, `inh == 4 && idim == 128`, slices cover `avail`.
                            unsafe {
                                score_indexer_4x128_neon(idx_k, idx_ks, &qi8[..512], ws, avail, &mut scores);
                            }
                        } else {
                            let mut dots = [0i32; 8];
                            for j in 0..avail {
                                ix8_dots(&idx_k[j * idim..(j + 1) * idim], &qi8[..inh * idim], idim, &mut dots[..inh]);
                                let ks = idx_ks[j];
                                let mut sc = 0.0f32;
                                for hi in 0..inh {
                                    if dots[hi] > 0 {
                                        sc += (dots[hi] as f32 * qs[hi] * wr[hi]) * ks;
                                    }
                                }
                                scores.push((sc, j));
                            }
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            let mut dots = [0i32; 8];
                            for j in 0..avail {
                                ix8_dots(&idx_k[j * idim..(j + 1) * idim], &qi8[..inh * idim], idim, &mut dots[..inh]);
                                let ks = idx_ks[j];
                                let mut sc = 0.0f32;
                                for hi in 0..inh {
                                    if dots[hi] > 0 {
                                        sc += (dots[hi] as f32 * qs[hi] * wr[hi]) * ks;
                                    }
                                }
                                scores.push((sc, j));
                            }
                        }
                        let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                        scores.select_nth_unstable_by(top_k - 1, cmp);
                        // SAFETY: each token `t` owns row `t` in `sel_rows` and slot `t` in `sel_nv`
                        let row = unsafe { srp.slice(t * stride, stride) };
                        for &(_, pos) in &scores[..top_k] {
                            row[pos] = 1;
                        }
                    });
                    unsafe { *snp.at(t) = avail as u32 };
                });
                #[cfg(feature = "gpu")]
                let gpu_hi = {
                    mqa.kv.qsa = true;
                    mqa.kv.ix_npool = stride;
                    mqa.kv.ix_kp = 1;
                    core::mem::swap(&mut mqa.kv.sel, sel_rows);
                    core::mem::swap(&mut mqa.kv.nv, sel_nv);
                    let hi = crate::gpu::run_block(&mqa.kv, fa, q, qd, n, pos0 as usize, att);
                    if hi.is_none() {
                        let sel = Sel { rows: &mqa.kv.sel, nv: &mqa.kv.nv, stride, kp: 1 };
                        fa.run_block(&mqa.kv, q, qd, n, pos0, att, Some(&sel));
                    }
                    core::mem::swap(&mut mqa.kv.sel, sel_rows);
                    core::mem::swap(&mut mqa.kv.nv, sel_nv);
                    hi
                };
                #[cfg(not(feature = "gpu"))]
                let gpu_hi: Option<usize> = {
                    let sel = Sel { rows: sel_rows, nv: sel_nv, stride, kp: 1 };
                    fa.run_block(&mqa.kv, q, qd, n, pos0, att, Some(&sel));
                    None
                };
                if let Some(hi) = gpu_hi {
                    mqa.kv.gpu_lo = hi;
                }
            }
            prof_add(4, t1);

            let moe_done = if moe_pending {
                let t_fin = std::time::Instant::now();
                let ok = crate::npu::finish();
                prof_add(6, t_fin);
                ok
            } else {
                false
            };

            let to_r;
            let to = if use_tp_mqa {
                self.tp.as_ref().unwrap().layers[lu as usize].attn_output.as_ref().unwrap().as_mat()
            } else if let Some(ref om) = self.dense_cache[lu as usize].attn_output.as_ref().or(self.dense_cache[lu as usize].mtp_output.as_ref()) {
                om.as_mat()
            } else {
                to_r = self.w.layer(lu, "attn_output.weight")?;
                Mat::of(&to_r)
            };
            let out_pending = if defer_out_finish && n >= 32 && crate::npu::usable() {
                // SAFETY: `att` (`TL_MQA_SCRATCH`) and `out` remain live and untouched until `finish_deferred_attn_output()`.
                unsafe { crate::npu::apply_begin(&mut [(to, out)], att, n) }
            } else {
                false
            };
            if !out_pending {
                let t2 = std::time::Instant::now();
                mm_group(&mut [(to, out)], att, qd, n);
                prof_add(3, t2);
            }
            Ok((moe_done, out_pending))
        })
    }

    fn run_dense_ffn(&mut self, lu: u32, x: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
        let t0 = std::time::Instant::now();
        let dm = self.h.d_model;
        let l = lu as usize;
        TL_MOE_SCRATCH.with(|cell| -> Result<()> {
            let mut sc = cell.borrow_mut();
            if self.tp_dense_ffn_sharded(l) {
                let ff = self.h.ff_len[l] / 2;
                ensure_f32(&mut sc.dense_h, n * ff);
                let h = &mut sc.dense_h[..n * ff];
                let tp = self.tp.as_mut().unwrap();
                let tu = tp.layers[l].ffn_up.as_ref().unwrap().as_mat();
                let td = tp.layers[l].ffn_down.as_ref().unwrap().as_mat();
                mm_group(&mut [(tu, h)], x, dm, n);
                clamped_relu2_inplace(h, self.h.relu_clamp);
                mm_group(&mut [(td, out)], h, ff, n);
                tp.comm.all_reduce_sum(out)?;
            } else {
                let ff = self.h.ff_len[l];
                ensure_f32(&mut sc.dense_h, n * ff);
                let h = &mut sc.dense_h[..n * ff];
                if let Some(ref om) = self.dense_cache[l].ffn_up {
                    mm_group(&mut [(om.as_mat(), h)], x, dm, n);
                } else {
                    let tu = self.w.layer(lu, "ffn_up.weight")?;
                    mm_group(&mut [(Mat::of(&tu), h)], x, dm, n);
                }
                clamped_relu2_inplace(h, self.h.relu_clamp);
                if let Some(ref om) = self.dense_cache[l].ffn_down {
                    mm_group(&mut [(om.as_mat(), out)], h, ff, n);
                } else {
                    let td = self.w.layer(lu, "ffn_down.weight")?;
                    mm_group(&mut [(Mat::of(&td), out)], h, ff, n);
                }
            }
            Ok(())
        })?;
        prof_add(5, t0);
        Ok(())
    }

    /// Part 1a of Latent MoE: router + `latent_down` + expert bucketing (no routed expert compute yet).
    fn run_moe_route_and_ldown(
        &mut self,
        lu: u32,
        x_routed: &[f32],
        exp_probs_b: &[f32],
        n: usize,
    ) -> Result<(Vec<f32>, Vec<(u32, Vec<(usize, f32)>)>)> {
        let dm = self.h.d_model;
        let lat = self.h.moe_latent;
        let ne = self.h.n_expert;
        let t0 = std::time::Instant::now();
        let t_gate = self.w.layer(lu, "ffn_gate_inp.weight")?;
        let mut latent_in = vec![0.0f32; n * lat];
        let t_ldown_r;
        let m_ldown = if let Some(ref om) = self.dense_cache[lu as usize].ffn_latent_down {
            om.as_mat()
        } else {
            t_ldown_r = self.w.layer(lu, "ffn_latent_down.weight")?;
            Mat::of(&t_ldown_r)
        };
        let active = TL_MOE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            ensure_f32(&mut sc.r_logits, n * ne);
            let r_logits = &mut sc.r_logits[..n * ne];
            if t_gate.t.ty != 0 {
                mm_group(&mut [(Mat::of(&t_gate), r_logits), (m_ldown, &mut latent_in)], x_routed, dm, n);
            } else {
                mm_any(&t_gate, x_routed, r_logits, n);
                mm_group(&mut [(m_ldown, &mut latent_in)], x_routed, dm, n);
            }
            self.bucket_moe_routes(r_logits, exp_probs_b, n)
        });
        prof_add(6, t0);
        Ok((latent_in, active))
    }

    /// Promotes any active routed experts that crossed `TORC_FITQ2_EXP_HITS` from `TY_FITQ2` into `Q4_K+KLAY`/`Q4X4`.
    #[inline]
    fn maybe_promote_experts(&mut self, lu: u32, active: &[(u32, Vec<(usize, f32)>)], n: usize) {
        #[cfg(target_arch = "aarch64")]
        {
            let Some(cfg) = self.exp_cache else { return };
            if self.exp_promoted_net_bytes >= cfg.max_gross_bytes {
                return;
            }
            let prev = self.exp_promoted_count;
            let l = lu as usize;
            if let Some(ref mut tp) = self.tp
                && l < tp.experts.len()
                && !tp.experts[l].is_empty()
            {
                if n < cfg.promote_min_n {
                    return;
                }
                promote_eligible_slots(
                    &mut tp.experts[l],
                    active,
                    cfg,
                    &mut self.exp_promoted_net_bytes,
                    &mut self.exp_promoted_count,
                );
            } else if l == self.h.n_layer && !self.mtp_experts.is_empty() {
                // MTP blk.40 has only 512 experts on rank 0: promote at hits >= 2 so draft speed jumps immediately!
                let mtp_cfg = ExpCacheCfg { promote_hits: cfg.promote_hits.min(2), ..cfg };
                promote_eligible_slots(
                    &mut self.mtp_experts,
                    active,
                    mtp_cfg,
                    &mut self.exp_promoted_net_bytes,
                    &mut self.exp_promoted_count,
                );
            }
            if self.exp_promoted_count / 500 > prev / 500 {
                eprintln!(
                    "nemochonk exp-cache: {} experts promoted ({:.1} / {} MiB gross)",
                    self.exp_promoted_count,
                    self.exp_promoted_net_bytes as f64 / 1048576.0,
                    cfg.max_gross_bytes >> 20,
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = (lu, active, n);
    }

    /// Part 1b of Latent MoE: sort/quantize once, then run routed experts over one or more slices into `latent_out`.
    fn prepare_moe_experts(
        &self,
        lu: u32,
        latent_in: &[f32],
        active: &mut [(u32, Vec<(usize, f32)>)],
        n: usize,
    ) -> MoeBatchPrep {
        let lat = self.h.moe_latent;
        let is_tp_layer = self.tp.as_ref().is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty());
        let tp_exps: Option<&[ExpSlot]> = if is_tp_layer {
            Some(&self.tp.as_ref().unwrap().experts[lu as usize])
        } else if lu as usize == self.h.n_layer && !self.mtp_experts.is_empty() {
            Some(&self.mtp_experts)
        } else {
            None
        };
        if let Some(exps) = tp_exps
            && active.len() > 1
        {
            active.sort_unstable_by(|a, b| {
                let af = matches!(exps[a.0 as usize].w, ExpWeights::Fitq2(..));
                let bf = matches!(exps[b.0 as usize].w, ExpWeights::Fitq2(..));
                bf.cmp(&af).then(b.1.len().cmp(&a.1.len())).then(a.0.cmp(&b.0))
            });
        }
        let mut has_q4k = false;
        let mut has_q4x4 = false;
        let mut has_fitq2 = false;
        let mut first_fitq2: Option<usize> = None;
        if let Some(exps) = tp_exps {
            for &(e, ref items) in active.iter() {
                let slot = &exps[e as usize];
                slot.hits.fetch_add(items.len() as u32, Ordering::Relaxed);
                match &slot.w {
                    ExpWeights::Fitq2(..) => {
                        has_fitq2 = true;
                        if first_fitq2.is_none() {
                            first_fitq2 = Some(e as usize);
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    ExpWeights::Q4KLay { .. } => has_q4k = true,
                    #[cfg(target_arch = "aarch64")]
                    ExpWeights::Q4X4 { .. } => has_q4x4 = true,
                }
            }
        }
        let nb_in = lat / QK;
        let x_q8_all: Option<Q8> = if has_q4k || has_q4x4 {
            let mut xq = Q8::new(n * nb_in);
            let fill_both = has_q4k && has_q4x4;
            let want_groups = has_q4x4 && !has_q4k;
            if n < 8 || crate::pool::in_job() {
                for t in 0..n {
                    let sub = xq.sub_mut(t * nb_in..(t + 1) * nb_in);
                    if fill_both {
                        kops::q8k_quantize(&latent_in[t * lat..(t + 1) * lat], sub);
                    } else {
                        kops::q8k_quantize_one(false, want_groups, &latent_in[t * lat..(t + 1) * lat], sub);
                    }
                }
            } else {
                let v = xq.view_mut();
                let gp = SyncPtr::new(v.g);
                let bp = SyncPtr::new(v.k);
                crate::pool::par_for(n, &|t| {
                    // SAFETY: each token `t` owns disjoint blocks `t*nb_in..(t+1)*nb_in`.
                    let sub = unsafe { kernels::Q8m { g: gp.slice(t * nb_in, nb_in), k: bp.slice(t * nb_in, nb_in) } };
                    if fill_both {
                        kops::q8k_quantize(&latent_in[t * lat..(t + 1) * lat], sub);
                    } else {
                        kops::q8k_quantize_one(false, want_groups, &latent_in[t * lat..(t + 1) * lat], sub);
                    }
                });
            }
            Some(xq)
        } else {
            None
        };
        let fitq2_meta: Option<(usize, bool)> = if has_fitq2 {
            tp_exps.and_then(|exps| {
                let e0 = first_fitq2?;
                let ExpWeights::Fitq2(ref u0, _) = exps[e0].w else { return None };
                if u0.ty != kernels::TY_FITQ2 {
                    return None;
                }
                let v0 = kernels::fitq2::Fitq2View::parse(&u0.data)?;
                let mut same_up_suh = true;
                for &(e, _) in active.iter() {
                    let ExpWeights::Fitq2(ref u, ref d) = exps[e as usize].w else { continue };
                    if u.ty != kernels::TY_FITQ2 || d.ty != kernels::TY_FITQ2 {
                        return None;
                    }
                    let uv = kernels::fitq2::Fitq2View::parse(&u.data)?;
                    let dv = kernels::fitq2::Fitq2View::parse(&d.data)?;
                    if uv.rot_in != v0.rot_in || dv.rot_in != v0.rot_in {
                        return None;
                    }
                    if uv.suh_bits != v0.suh_bits {
                        same_up_suh = false;
                    }
                }
                Some((v0.rot_in, same_up_suh))
            })
        } else {
            None
        };
        let shared_a8_all = match (tp_exps, fitq2_meta, first_fitq2) {
            (Some(exps), Some((rot_in, true)), Some(e0)) => {
                let ExpWeights::Fitq2(ref u0, _) = exps[e0].w else { unreachable!() };
                let v0 = kernels::fitq2::Fitq2View::parse(&u0.data).expect("FTQ2 up");
                let mut a8 = kernels::fitq2::Fitq2A8::default();
                a8.prepare_from_f32(latent_in, lat, n, lat, rot_in, v0.suh_bits, false);
                Some(a8)
            }
            _ => None,
        };
        MoeBatchPrep { x_q8_all, shared_a8_all, is_fitq2: fitq2_meta.is_some() }
    }

    #[inline(never)]
    fn run_moe_experts_only(
        &mut self,
        lu: u32,
        group: u32,
        latent_in: &[f32],
        mut active: Vec<(u32, Vec<(usize, f32)>)>,
        n: usize,
    ) -> Result<Vec<f32>> {
        let lat = self.h.moe_latent;
        let prep = self.prepare_moe_experts(lu, latent_in, &mut active, n);
        let mut latent_out = vec![0.0f32; n * lat];
        self.run_moe_experts_slice(lu, group, latent_in, &active, n, &prep, &mut latent_out);
        self.maybe_promote_experts(lu, &active, n);
        Ok(latent_out)
    }

    #[inline(never)]
    fn run_moe_experts_slice(
        &self,
        lu: u32,
        group: u32,
        latent_in: &[f32],
        active: &[(u32, Vec<(usize, f32)>)],
        n: usize,
        prep: &MoeBatchPrep,
        latent_out: &mut [f32],
    ) {
        if active.is_empty() {
            return;
        }
        let lat = self.h.moe_latent;
        let is_tp_layer = self.tp.as_ref().is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty());
        let d_ff_exp_full = self.h.ff_exp_len[lu as usize];
        let d_ff_exp = if is_tp_layer { d_ff_exp_full / 2 } else { d_ff_exp_full };
        let t1 = std::time::Instant::now();
        let clamp = self.h.relu_clamp;
        let nb_in = lat / QK;
        let tp_exps: Option<&[ExpSlot]> = if is_tp_layer {
            Some(&self.tp.as_ref().unwrap().experts[lu as usize])
        } else if lu as usize == self.h.n_layer && !self.mtp_experts.is_empty() {
            Some(&self.mtp_experts)
        } else {
            None
        };
        // Single reusable flat hugepage buffer for all active expert outputs (kills ~450K heap allocs on 18K prefill!).
        let mut offs: Vec<usize> = Vec::with_capacity(active.len());
        let mut total_rows = 0usize;
        for (_, items) in active {
            offs.push(total_rows * lat);
            total_rows += items.len();
        }
        let w_ref = &self.w;
        let a8_all_ref = prep.shared_a8_all.as_ref();
        let xq_all_ref = prep.x_q8_all.as_ref();
        let is_fitq2 = prep.is_fitq2;
        let k_used = self.h.n_used;
        TL_MOE_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            ensure_f32(&mut sc.exp_out, total_rows * lat);
            let exp_base = sc.exp_out.as_mut_ptr() as usize;
            let offs_ref = &offs;
            crate::pool::par_for_dynamic(active.len(), &|ai| {
                let (e, ref items) = active[ai];
                let m = items.len();
                // SAFETY: each `ai` owns disjoint `[offs_ref[ai] .. offs_ref[ai] + m * lat]` in `sc.exp_out`.
                let dst = unsafe { std::slice::from_raw_parts_mut((exp_base as *mut f32).add(offs_ref[ai]), m * lat) };
                if let Some(exps) = tp_exps {
                    match &exps[e as usize].w {
                        #[cfg(target_arch = "aarch64")]
                        ExpWeights::Q4KLay { up, dn, d_ff, lat: e_lat } => {
                            let d_ff = *d_ff;
                            let e_lat = *e_lat;
                            let nb_h = d_ff / QK;
                            let xq_all = xq_all_ref.unwrap();
                            thread_local! {
                                static TL_Q8K_IN: core::cell::RefCell<Vec<kernels::BlockQ8K>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_Q8_H: core::cell::RefCell<Q8> = core::cell::RefCell::new(Q8::default());
                                static TL_PKK: core::cell::RefCell<Vec<kernels::neon::PackedK>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_HB_K: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                            }
                            TL_Q8K_IN.with(|c_in| {
                                TL_Q8_H.with(|c_hq| {
                                    TL_PKK.with(|c_pk| {
                                        TL_HB_K.with(|c_hb| {
                                            let mut q_in = c_in.borrow_mut();
                                            let mut hq = c_hq.borrow_mut();
                                            let mut pkk = c_pk.borrow_mut();
                                            let mut hb = c_hb.borrow_mut();
                                            if q_in.len() < m * nb_in {
                                                q_in.resize(m * nb_in, kernels::BlockQ8K::default());
                                            }
                                            for (j, &(tok, _)) in items.iter().enumerate() {
                                                q_in[j * nb_in..(j + 1) * nb_in]
                                                    .copy_from_slice(&xq_all.k[tok * nb_in..(tok + 1) * nb_in]);
                                            }
                                            if hb.len() < m * d_ff {
                                                hb.resize(m * d_ff, 0.0);
                                            }
                                            unsafe {
                                                if m >= 4 && has_i8mm() {
                                                    let plen = kernels::neon::pack_k_len(m, nb_in);
                                                    if pkk.len() < plen {
                                                        pkk.resize(plen, kernels::neon::PackedK::default());
                                                    }
                                                    kernels::neon::pack_k(&q_in[..m * nb_in], m, &mut pkk[..plen]);
                                                    kernels::neon::gemm_q45k_lay(false, up, d_ff, &pkk[..plen], m, nb_in, hb.as_mut_ptr(), d_ff);
                                                } else {
                                                    let mut off = 0usize;
                                                    while off < m {
                                                        let take = (m - off).min(3);
                                                        kernels::neon::q45k_lay_matmul(
                                                            false,
                                                            up,
                                                            d_ff,
                                                            &q_in[off * nb_in..(off + take) * nb_in],
                                                            take,
                                                            hb.as_mut_ptr().add(off * d_ff),
                                                            d_ff,
                                                        );
                                                        off += take;
                                                    }
                                                }
                                            }
                                            clamped_relu2_inplace(&mut hb[..m * d_ff], clamp);
                                            if hq.k.len() < m * nb_h {
                                                hq.k.resize(m * nb_h, kernels::BlockQ8K::default());
                                                hq.g.resize(m * nb_h, kernels::Groups32::default());
                                            }
                                            for j in 0..m {
                                                kops::q8k_quantize_one(
                                                    false,
                                                    false,
                                                    &hb[j * d_ff..(j + 1) * d_ff],
                                                    hq.sub_mut(j * nb_h..(j + 1) * nb_h),
                                                );
                                            }
                                            unsafe {
                                                if m >= 4 && has_i8mm() {
                                                    let plen = kernels::neon::pack_k_len(m, nb_h);
                                                    if pkk.len() < plen {
                                                        pkk.resize(plen, kernels::neon::PackedK::default());
                                                    }
                                                    kernels::neon::pack_k(&hq.k[..m * nb_h], m, &mut pkk[..plen]);
                                                    kernels::neon::gemm_q45k_lay(false, dn, e_lat, &pkk[..plen], m, nb_h, dst.as_mut_ptr(), e_lat);
                                                } else {
                                                    let mut off = 0usize;
                                                    while off < m {
                                                        let take = (m - off).min(3);
                                                        kernels::neon::q45k_lay_matmul(
                                                            false,
                                                            dn,
                                                            e_lat,
                                                            &hq.k[off * nb_h..(off + take) * nb_h],
                                                            take,
                                                            dst.as_mut_ptr().add(off * e_lat),
                                                            e_lat,
                                                        );
                                                        off += take;
                                                    }
                                                }
                                            }
                                        });
                                    });
                                });
                            });
                            return;
                        }
                        #[cfg(target_arch = "aarch64")]
                        ExpWeights::Q4X4 { up, dn, d_ff, lat: e_lat } => {
                            let d_ff = *d_ff;
                            let e_lat = *e_lat;
                            let nb_h = d_ff / QK;
                            let xq_all = xq_all_ref.unwrap();
                            thread_local! {
                                static TL_Q8G_IN: core::cell::RefCell<Vec<kernels::Groups32>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_Q8_HG: core::cell::RefCell<Q8> = core::cell::RefCell::new(Q8::default());
                                static TL_PK: core::cell::RefCell<Vec<kernels::neon::Packed>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_HB_G: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                            }
                            TL_Q8G_IN.with(|c_in| {
                                TL_Q8_HG.with(|c_hq| {
                                    TL_PK.with(|c_pk| {
                                        TL_HB_G.with(|c_hb| {
                                            let mut q_in = c_in.borrow_mut();
                                            let mut hq = c_hq.borrow_mut();
                                            let mut pk = c_pk.borrow_mut();
                                            let mut hb = c_hb.borrow_mut();
                                            if q_in.len() < m * nb_in {
                                                q_in.resize(m * nb_in, kernels::Groups32::default());
                                            }
                                            for (j, &(tok, _)) in items.iter().enumerate() {
                                                q_in[j * nb_in..(j + 1) * nb_in]
                                                    .copy_from_slice(&xq_all.g[tok * nb_in..(tok + 1) * nb_in]);
                                            }
                                            if hb.len() < m * d_ff {
                                                hb.resize(m * d_ff, 0.0);
                                            }
                                            unsafe {
                                                if m >= 4 && has_i8mm() {
                                                    let plen = kernels::neon::pack_len(m, nb_in);
                                                    if pk.len() < plen {
                                                        pk.resize(plen, kernels::neon::Packed::default());
                                                    }
                                                    kernels::neon::mmla_pack(&q_in[..m * nb_in], m, &mut pk[..plen]);
                                                    kernels::neon::gemm_q4x4(up, d_ff, &pk[..plen], m, nb_in, hb.as_mut_ptr(), d_ff);
                                                } else {
                                                    let mut off = 0usize;
                                                    while off < m {
                                                        let take = (m - off).min(3);
                                                        kernels::neon::q4x4_matmul(
                                                            up,
                                                            d_ff,
                                                            &q_in[off * nb_in..(off + take) * nb_in],
                                                            take,
                                                            hb.as_mut_ptr().add(off * d_ff),
                                                            d_ff,
                                                        );
                                                        off += take;
                                                    }
                                                }
                                            }
                                            clamped_relu2_inplace(&mut hb[..m * d_ff], clamp);
                                            if hq.g.len() < m * nb_h {
                                                hq.k.resize(m * nb_h, kernels::BlockQ8K::default());
                                                hq.g.resize(m * nb_h, kernels::Groups32::default());
                                            }
                                            for j in 0..m {
                                                kops::q8k_quantize_one(
                                                    false,
                                                    true,
                                                    &hb[j * d_ff..(j + 1) * d_ff],
                                                    hq.sub_mut(j * nb_h..(j + 1) * nb_h),
                                                );
                                            }
                                            unsafe {
                                                if m >= 4 && has_i8mm() {
                                                    let plen = kernels::neon::pack_len(m, nb_h);
                                                    if pk.len() < plen {
                                                        pk.resize(plen, kernels::neon::Packed::default());
                                                    }
                                                    kernels::neon::mmla_pack(&hq.g[..m * nb_h], m, &mut pk[..plen]);
                                                    kernels::neon::gemm_q4x4(dn, e_lat, &pk[..plen], m, nb_h, dst.as_mut_ptr(), e_lat);
                                                } else {
                                                    let mut off = 0usize;
                                                    while off < m {
                                                        let take = (m - off).min(3);
                                                        kernels::neon::q4x4_matmul(
                                                            dn,
                                                            e_lat,
                                                            &hq.g[off * nb_h..(off + take) * nb_h],
                                                            take,
                                                            dst.as_mut_ptr().add(off * e_lat),
                                                            e_lat,
                                                        );
                                                        off += take;
                                                    }
                                                }
                                            }
                                        });
                                    });
                                });
                            });
                            return;
                        }
                        ExpWeights::Fitq2(up_o, dn_o) if is_fitq2 => {
                            let uv = kernels::fitq2::Fitq2View::parse(&up_o.data).expect("FTQ2 up");
                            let dv = kernels::fitq2::Fitq2View::parse(&dn_o.data).expect("FTQ2 dn");
                            thread_local! {
                                static TL_GX2: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_A8_IN2: core::cell::RefCell<kernels::fitq2::Fitq2A8> =
                                    core::cell::RefCell::new(kernels::fitq2::Fitq2A8::default());
                                static TL_A8_H2: core::cell::RefCell<kernels::fitq2::Fitq2A8> =
                                    core::cell::RefCell::new(kernels::fitq2::Fitq2A8::default());
                                static TL_H2: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                            }
                            TL_GX2.with(|c_gx| {
                                TL_A8_IN2.with(|c_in| {
                                    TL_A8_H2.with(|c_h| {
                                        TL_H2.with(|c_hb| {
                                            let mut gx = c_gx.borrow_mut();
                                            let mut a8_in = c_in.borrow_mut();
                                            let mut a8_h = c_h.borrow_mut();
                                            let mut hb = c_hb.borrow_mut();
                                            if let Some(a8_all) = a8_all_ref {
                                                let n_blk = a8_all.blocks_per_row;
                                                a8_in.prepare_space(m, lat, uv.rot_in, m > 1);
                                                for (j, &(tok, _)) in items.iter().enumerate() {
                                                    a8_in.q8_linear[j * lat..(j + 1) * lat]
                                                        .copy_from_slice(&a8_all.q8_linear[tok * lat..(tok + 1) * lat]);
                                                    a8_in.sx[j * n_blk..(j + 1) * n_blk]
                                                        .copy_from_slice(&a8_all.sx[tok * n_blk..(tok + 1) * n_blk]);
                                                    a8_in.sum_a[j * n_blk..(j + 1) * n_blk]
                                                        .copy_from_slice(&a8_all.sum_a[tok * n_blk..(tok + 1) * n_blk]);
                                                }
                                                if m > 1 {
                                                    a8_in.pack_mm2x8();
                                                }
                                            } else {
                                                if gx.len() < m * lat {
                                                    gx.resize(m * lat, 0.0);
                                                }
                                                for (j, &(tok, _)) in items.iter().enumerate() {
                                                    gx[j * lat..(j + 1) * lat].copy_from_slice(&latent_in[tok * lat..(tok + 1) * lat]);
                                                }
                                                a8_in.prepare_from_f32(&gx[..m * lat], lat, m, uv.cols_k, uv.rot_in, uv.suh_bits, m > 1);
                                            }
                                            if hb.len() < m * d_ff_exp {
                                                hb.resize(m * d_ff_exp, 0.0);
                                            }
                                            kernels::fitq2::fitq2_matmul_range(&uv, &a8_in, &mut hb[..m * d_ff_exp], d_ff_exp, 0, uv.rows_n / 16);
                                            clamped_relu2_inplace(&mut hb[..m * d_ff_exp], clamp);
                                            a8_h.prepare_from_f32(&hb[..m * d_ff_exp], d_ff_exp, m, dv.cols_k, dv.rot_in, dv.suh_bits, m > 1);
                                            kernels::fitq2::fitq2_matmul_range(&dv, &a8_h, dst, lat, 0, dv.rows_n / 16);
                                        });
                                    });
                                });
                            });
                            return;
                        }
                        ExpWeights::Fitq2(up_o, dn_o) => {
                            let mut gx = vec![0.0f32; m * lat];
                            for (j, &(tok, _)) in items.iter().enumerate() {
                                gx[j * lat..(j + 1) * lat].copy_from_slice(&latent_in[tok * lat..(tok + 1) * lat]);
                            }
                            let mut h = vec![0.0f32; m * d_ff_exp];
                            run_expert_2mat(&up_o.as_mat(), &dn_o.as_mat(), &gx, lat, d_ff_exp, m, clamp, &mut h, dst);
                            return;
                        }
                    }
                }
                let mut gx = vec![0.0f32; m * lat];
                for (j, &(tok, _)) in items.iter().enumerate() {
                    gx[j * lat..(j + 1) * lat].copy_from_slice(&latent_in[tok * lat..(tok + 1) * lat]);
                }
                let mut h = vec![0.0f32; m * d_ff_exp];
                let (pack, shape) = w_ref.expert(group, e).expect("expert pack");
                let up_m = Mat { ty: shape.up.ty, rows: shape.up.rows as usize, cols: shape.up.cols as usize, data: shape.up.of(pack) };
                let dn_m = Mat { ty: shape.down.ty, rows: shape.down.rows as usize, cols: shape.down.cols as usize, data: shape.down.of(pack) };
                run_expert_2mat(&up_m, &dn_m, &gx, lat, d_ff_exp, m, clamp, &mut h, dst);
            });

            // Build per-token `(flat_offset, wt)` gather table, then accumulate in 8-core NEON parallel!
            if sc.tok_srcs.len() < n * k_used {
                sc.tok_srcs.resize(n * k_used, (0, 0.0));
            }
            if sc.tok_cnt.len() < n {
                sc.tok_cnt.resize(n, 0);
            }
            sc.tok_cnt[..n].fill(0);
            for (ai, (_, items)) in active.iter().enumerate() {
                let base = offs[ai];
                for (j, &(tok, wt)) in items.iter().enumerate() {
                    let c = sc.tok_cnt[tok];
                    if c < k_used {
                        sc.tok_srcs[tok * k_used + c] = (base + j * lat, wt);
                        sc.tok_cnt[tok] = c + 1;
                    }
                }
            }
            let exp_ro = &sc.exp_out;
            let srcs = &sc.tok_srcs;
            let cnts = &sc.tok_cnt;
            let lop = SyncPtr::new(latent_out);
            each(n, &|t| {
                // SAFETY: each token `t` owns disjoint `[t * lat .. (t + 1) * lat]` in `latent_out`.
                let dst = unsafe { lop.slice(t * lat, lat) };
                let cnt = cnts[t];
                let row = &srcs[t * k_used..t * k_used + cnt];
                #[cfg(target_arch = "aarch64")]
                if lat.is_multiple_of(8) {
                    use core::arch::aarch64::*;
                    let dp = dst.as_mut_ptr();
                    for &(off, wt) in row {
                        let sp = exp_ro[off..off + lat].as_ptr();
                        unsafe {
                            let vw = vdupq_n_f32(wt);
                            let mut c = 0usize;
                            while c < lat {
                                let d0 = vfmaq_f32(vld1q_f32(dp.add(c)), vld1q_f32(sp.add(c)), vw);
                                let d1 = vfmaq_f32(vld1q_f32(dp.add(c + 4)), vld1q_f32(sp.add(c + 4)), vw);
                                vst1q_f32(dp.add(c), d0);
                                vst1q_f32(dp.add(c + 4), d1);
                                c += 8;
                            }
                        }
                    }
                    return;
                }
                for &(off, wt) in row {
                    let src = &exp_ro[off..off + lat];
                    for c in 0..lat {
                        dst[c] += wt * src[c];
                    }
                }
            });
        });
        prof_add(7, t1);
    }

    /// Finishes an in-flight async NPU `ffn_up_shexp` overlapped with `latent_out` RDMA all-reduce,
    /// then triple-overlaps NPU `ffn_down_shexp` with `all_reduce_finish` + `rms_norm_inplace(latent_out)`.
    #[allow(clippy::too_many_arguments)]
    fn run_moe_finish_npu_shared(
        &mut self,
        lu: u32,
        x_shared: &[f32],
        sh_h: &mut [f32],
        latent_out: &mut [f32],
        routed_norm: &[f32],
        n: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let t2 = std::time::Instant::now();
        let d_ff_exp_full = self.h.ff_exp_len[lu as usize];
        let is_tp_layer = self.tp.as_ref().is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty());
        let overlap = is_tp_layer && self.tp.as_ref().unwrap().comm.cfg.overlap;
        let pending_ar = if is_tp_layer && overlap {
            Some(self.tp.as_mut().unwrap().comm.all_reduce_start(latent_out)?)
        } else {
            if is_tp_layer {
                self.tp.as_mut().unwrap().comm.all_reduce_sum(latent_out)?;
            }
            None
        };
        let ok = crate::npu::finish();
        if !ok {
            if let Some(ref om) = self.dense_cache[lu as usize].ffn_up_shexp {
                mm_group(&mut [(om.as_mat(), sh_h)], x_shared, self.h.d_model, n);
            } else {
                let t_su = self.w.layer(lu, "ffn_up_shexp.weight")?;
                mm_group(&mut [(Mat::of(&t_su), sh_h)], x_shared, self.h.d_model, n);
            }
        }
        clamped_relu2_inplace(sh_h, self.h.relu_clamp);
        let dn_npu = if let Some(ref om) = self.dense_cache[lu as usize].ffn_down_shexp {
            // SAFETY: `sh_h` and `out` stay alive until `npu::finish()` below.
            unsafe { crate::npu::apply_begin(&mut [(om.as_mat(), out)], sh_h, n) }
        } else {
            let t_sd = self.w.layer(lu, "ffn_down_shexp.weight")?;
            unsafe { crate::npu::apply_begin(&mut [(Mat::of(&t_sd), out)], sh_h, n) }
        };
        if let Some(p) = pending_ar {
            self.tp.as_mut().unwrap().comm.all_reduce_finish(p, latent_out)?;
        }
        let lat = self.h.moe_latent;
        let eps = self.h.rms_eps;
        if n >= 8 {
            let lp = SyncPtr::new(latent_out);
            each(n, &|t| {
                // SAFETY: disjoint `[t * lat .. (t + 1) * lat]`.
                rms_norm_inplace(unsafe { lp.slice(t * lat, lat) }, routed_norm, eps);
            });
        } else {
            for t in 0..n {
                rms_norm_inplace(&mut latent_out[t * lat..(t + 1) * lat], routed_norm, eps);
            }
        }
        let dm = self.h.d_model;
        let overlap_lup = dn_npu && crate::switches::get("TORC_NPU_OVERLAP_LUP").is_none_or(|v| v != "0");
        TL_MOE_SCRATCH.with(|cell| -> Result<()> {
            let mut sc = cell.borrow_mut();
            ensure_f32(&mut sc.routed_up, n * dm);
            let routed_up = &mut sc.routed_up[..n * dm];
            if overlap_lup {
                // Overlap CPU Q4_K SMMLA `ffn_latent_up` (1.2 MiB) directly behind in-flight NPU `ffn_down_shexp` (6.8 MiB)!
                if let Some(ref om) = self.dense_cache[lu as usize].ffn_latent_up {
                    mm_group_cpu(&mut [(om.as_mat(), routed_up)], latent_out, lat, n);
                } else {
                    let t_lup = self.w.layer(lu, "ffn_latent_up.weight")?;
                    mm_group_cpu(&mut [(Mat::of(&t_lup), routed_up)], latent_out, lat, n);
                }
            }
            let dn_ok = if dn_npu { crate::npu::finish() } else { false };
            if !dn_ok {
                if let Some(ref om) = self.dense_cache[lu as usize].ffn_down_shexp {
                    mm_group(&mut [(om.as_mat(), out)], sh_h, d_ff_exp_full, n);
                } else {
                    let t_sd = self.w.layer(lu, "ffn_down_shexp.weight")?;
                    mm_group(&mut [(Mat::of(&t_sd), out)], sh_h, d_ff_exp_full, n);
                }
            }
            if !overlap_lup {
                if let Some(ref om) = self.dense_cache[lu as usize].ffn_latent_up {
                    mm_group(&mut [(om.as_mat(), routed_up)], latent_out, lat, n);
                } else {
                    let t_lup = self.w.layer(lu, "ffn_latent_up.weight")?;
                    mm_group(&mut [(Mat::of(&t_lup), routed_up)], latent_out, lat, n);
                }
            }
            let op = SyncPtr::new(out);
            let rp = &*routed_up;
            if n >= 8 {
                each(n, &|t| {
                    // SAFETY: disjoint `[t*dm..(t+1)*dm]`.
                    let dst = unsafe { op.slice(t * dm, dm) };
                    let src = &rp[t * dm..(t + 1) * dm];
                    for i in 0..dm {
                        dst[i] += src[i];
                    }
                });
            } else {
                for i in 0..n * dm {
                    out[i] += rp[i];
                }
            }
            Ok(())
        })?;
        prof_add(6, t2);
        Ok(())
    }

    /// Part 1 of Latent MoE (depends ONLY on `x_routed = shortcut`): router + `latent_down` + routed experts.
    #[inline(never)]
    fn run_moe_routed(
        &mut self,
        lu: u32,
        group: u32,
        x_routed: &[f32],
        exp_probs_b: &[f32],
        n: usize,
    ) -> Result<Vec<f32>> {
        let (latent_in, active) = self.run_moe_route_and_ldown(lu, x_routed, exp_probs_b, n)?;
        if n > 1 {
            return self.run_moe_experts_only(lu, group, &latent_in, active, n);
        }
        let lat = self.h.moe_latent;
        let is_tp_layer = self.tp.as_ref().is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty());
        let d_ff_exp_full = self.h.ff_exp_len[lu as usize];
        let d_ff_exp = if is_tp_layer { d_ff_exp_full / 2 } else { d_ff_exp_full };
        let t1 = std::time::Instant::now();
        let mut latent_out = vec![0.0f32; lat];
        let clamp = self.h.relu_clamp;
        let tp_exps: Option<&[ExpSlot]> = if is_tp_layer {
            Some(&self.tp.as_ref().unwrap().experts[lu as usize])
        } else if lu as usize == self.h.n_layer && !self.mtp_experts.is_empty() {
            Some(&self.mtp_experts)
        } else {
            None
        };
        let n_act = active.len();
        #[cfg(target_arch = "aarch64")]
        let (mut all_q4k, mut all_q4x4, mut all_fitq2) = (tp_exps.is_some(), tp_exps.is_some(), tp_exps.is_some());
        #[cfg(not(target_arch = "aarch64"))]
        let mut all_fitq2 = tp_exps.is_some();
        if let Some(exps) = tp_exps {
            for &(e, ref items) in &active {
                let slot = &exps[e as usize];
                slot.hits.fetch_add(items.len() as u32, Ordering::Relaxed);
                match &slot.w {
                    ExpWeights::Fitq2(..) => {
                        #[cfg(target_arch = "aarch64")]
                        {
                            all_q4k = false;
                            all_q4x4 = false;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    ExpWeights::Q4KLay { .. } => {
                        all_q4x4 = false;
                        all_fitq2 = false;
                    }
                    #[cfg(target_arch = "aarch64")]
                    ExpWeights::Q4X4 { .. } => {
                        all_q4k = false;
                        all_fitq2 = false;
                    }
                }
            }
        }

        // Fast path A (ARM64): all active experts promoted to Q4_K+KLAY -> 40-task up + 40-task down across 8 cores, zero alloc!
        #[cfg(target_arch = "aarch64")]
        if let Some(exps) = tp_exps
            && all_q4k
            && d_ff_exp.is_multiple_of(512)
            && lat.is_multiple_of(192)
        {
            let nb_in = lat / QK;
            let nb_h = d_ff_exp / QK;
            let up_quad = nb_in * kernels::neon::q45k_lay_bytes(false);
            let dn_quad = nb_h * kernels::neon::q45k_lay_bytes(false);
            let up_chunks = d_ff_exp / 512;
            let dn_chunks = lat / 192;
            TL_MOE_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                if sc.dec_x_q8.k.len() < nb_in {
                    sc.dec_x_q8 = Q8::new(nb_in);
                }
                kops::q8k_quantize_one(false, false, &latent_in, sc.dec_x_q8.sub_mut(0..nb_in));
                if sc.dec_h_q8k.len() < n_act * nb_h {
                    sc.dec_h_q8k.resize(n_act * nb_h, kernels::BlockQ8K::default());
                }
                if sc.dec_partials.len() < n_act * lat {
                    sc.dec_partials.resize(n_act * lat, 0.0);
                }
                let hkp = SyncPtr::new(&mut sc.dec_h_q8k[..n_act * nb_h]);
                let xk_ref = &sc.dec_x_q8.k[..nb_in];
                crate::pool::par_for_token(n_act * up_chunks, &|ti| {
                    let ai = ti / up_chunks;
                    let ci = ti % up_chunks;
                    let (e, _) = active[ai];
                    let ExpWeights::Q4KLay { ref up, .. } = exps[e as usize].w else { unreachable!() };
                    let q0 = (ci * 512) / 4;
                    let q1 = ((ci + 1) * 512) / 4;
                    let mut hb = [0.0f32; 512];
                    unsafe {
                        kernels::neon::q45k_lay_matmul(false, &up[q0 * up_quad..q1 * up_quad], 512, xk_ref, 1, hb.as_mut_ptr(), 512);
                    }
                    clamped_relu2_inplace(&mut hb, clamp);
                    let mut dummy_g = [kernels::Groups32::default(); 2];
                    let k_dst = unsafe { hkp.slice(ai * nb_h + ci * 2, 2) };
                    kops::q8k_quantize_one(false, false, &hb, kernels::Q8m { k: k_dst, g: &mut dummy_g });
                });
                let pp = SyncPtr::new(&mut sc.dec_partials[..n_act * lat]);
                let hk_ref = &sc.dec_h_q8k[..n_act * nb_h];
                crate::pool::par_for_token(n_act * dn_chunks, &|ti| {
                    let ai = ti / dn_chunks;
                    let ci = ti % dn_chunks;
                    let (e, ref items) = active[ai];
                    let wt = items[0].1;
                    let ExpWeights::Q4KLay { ref dn, .. } = exps[e as usize].w else { unreachable!() };
                    let r0 = ci * 192;
                    let q0 = r0 / 4;
                    let q1 = (r0 + 192) / 4;
                    let dst = unsafe { pp.slice(ai * lat + r0, 192) };
                    unsafe {
                        kernels::neon::q45k_lay_matmul(
                            false,
                            &dn[q0 * dn_quad..q1 * dn_quad],
                            192,
                            &hk_ref[ai * nb_h..(ai + 1) * nb_h],
                            1,
                            dst.as_mut_ptr(),
                            192,
                        );
                    }
                    for v in dst.iter_mut() {
                        *v *= wt;
                    }
                });
                for ai in 0..n_act {
                    let src = &sc.dec_partials[ai * lat..(ai + 1) * lat];
                    for i in 0..lat {
                        latent_out[i] += src[i];
                    }
                }
            });
            prof_add(7, t1);
            return Ok(latent_out);
        }

        // Fast path B (ARM64): all active experts promoted to Q4X4 -> 40-task up + 40-task down across 8 cores!
        #[cfg(target_arch = "aarch64")]
        if let Some(exps) = tp_exps
            && all_q4x4
            && d_ff_exp.is_multiple_of(512)
            && lat.is_multiple_of(192)
        {
            let nb_in = lat / QK;
            let nb_h = d_ff_exp / QK;
            let mut x_q8 = Q8::new(nb_in);
            kops::q8k_quantize_one(false, true, &latent_in, x_q8.view_mut());
            let up_quad = nb_in * 8 * kernels::neon::Q4X4_GROUP;
            let dn_quad = nb_h * 8 * kernels::neon::Q4X4_GROUP;
            let up_chunks = d_ff_exp / 512;
            let dn_chunks = lat / 192;
            let mut h_q8g = vec![kernels::Groups32::default(); n_act * nb_h];
            let hgp = SyncPtr::new(&mut h_q8g);
            let xg_ref = &x_q8.g;
            crate::pool::par_for_token(n_act * up_chunks, &|ti| {
                let ai = ti / up_chunks;
                let ci = ti % up_chunks;
                let (e, _) = active[ai];
                let ExpWeights::Q4X4 { ref up, .. } = exps[e as usize].w else { unreachable!() };
                let q0 = (ci * 512) / 4;
                let q1 = ((ci + 1) * 512) / 4;
                let mut hb = [0.0f32; 512];
                unsafe {
                    kernels::neon::q4x4_matmul(&up[q0 * up_quad..q1 * up_quad], 512, xg_ref, 1, hb.as_mut_ptr(), 512);
                }
                clamped_relu2_inplace(&mut hb, clamp);
                let mut dummy_k = [kernels::BlockQ8K::default(); 2];
                let g_dst = unsafe { hgp.slice(ai * nb_h + ci * 2, 2) };
                kops::q8k_quantize_one(false, true, &hb, kernels::Q8m { k: &mut dummy_k, g: g_dst });
            });
            let mut partials = vec![0.0f32; n_act * lat];
            let pp = SyncPtr::new(&mut partials);
            let hg_ref = &h_q8g;
            crate::pool::par_for_token(n_act * dn_chunks, &|ti| {
                let ai = ti / dn_chunks;
                let ci = ti % dn_chunks;
                let (e, ref items) = active[ai];
                let wt = items[0].1;
                let ExpWeights::Q4X4 { ref dn, .. } = exps[e as usize].w else { unreachable!() };
                let r0 = ci * 192;
                let q0 = r0 / 4;
                let q1 = (r0 + 192) / 4;
                let dst = unsafe { pp.slice(ai * lat + r0, 192) };
                unsafe {
                    kernels::neon::q4x4_matmul(
                        &dn[q0 * dn_quad..q1 * dn_quad],
                        192,
                        &hg_ref[ai * nb_h..(ai + 1) * nb_h],
                        1,
                        dst.as_mut_ptr(),
                        192,
                    );
                }
                for v in dst.iter_mut() {
                    *v *= wt;
                }
            });
            for ai in 0..n_act {
                let src = &partials[ai * lat..(ai + 1) * lat];
                for i in 0..lat {
                    latent_out[i] += src[i];
                }
            }
            prof_add(7, t1);
            return Ok(latent_out);
        }

        let fitq2_meta: Option<(usize, bool)> = if all_fitq2 {
            tp_exps.and_then(|exps| {
                let ExpWeights::Fitq2(ref u0, _) = exps[active[0].0 as usize].w else { return None };
                if u0.ty != kernels::TY_FITQ2 {
                    return None;
                }
                let v0 = kernels::fitq2::Fitq2View::parse(&u0.data)?;
                let mut same_up_suh = true;
                for &(e, _) in &active {
                    let ExpWeights::Fitq2(ref u, ref d) = exps[e as usize].w else { return None };
                    if u.ty != kernels::TY_FITQ2 || d.ty != kernels::TY_FITQ2 {
                        return None;
                    }
                    let uv = kernels::fitq2::Fitq2View::parse(&u.data)?;
                    let dv = kernels::fitq2::Fitq2View::parse(&d.data)?;
                    if uv.rot_in != v0.rot_in || dv.rot_in != v0.rot_in {
                        return None;
                    }
                    if uv.suh_bits != v0.suh_bits {
                        same_up_suh = false;
                    }
                }
                Some((v0.rot_in, same_up_suh))
            })
        } else {
            None
        };

        if let (Some(exps), Some((rot_in, same_up_suh))) = (tp_exps, fitq2_meta)
            && d_ff_exp.is_multiple_of(512)
            && lat.is_multiple_of(128)
            && rot_in == 128
        {
            let a8_in_list: Vec<kernels::fitq2::Fitq2A8> = if same_up_suh {
                let ExpWeights::Fitq2(ref u0, _) = exps[active[0].0 as usize].w else { unreachable!() };
                let v0 = kernels::fitq2::Fitq2View::parse(&u0.data).expect("FTQ2 up");
                let mut a8 = kernels::fitq2::Fitq2A8::default();
                a8.prepare_from_f32(&latent_in, lat, 1, lat, rot_in, v0.suh_bits, false);
                vec![a8]
            } else {
                let mut list: Vec<kernels::fitq2::Fitq2A8> =
                    (0..n_act).map(|_| kernels::fitq2::Fitq2A8::default()).collect();
                for a8 in &mut list {
                    a8.prepare_space(1, lat, rot_in, false);
                }
                let lp = SyncPtr::new(&mut list);
                let li = &latent_in;
                crate::pool::par_for_token(n_act, &|ai| {
                    let (e, _) = active[ai];
                    let ExpWeights::Fitq2(ref u, _) = exps[e as usize].w else { unreachable!() };
                    let uv = kernels::fitq2::Fitq2View::parse(&u.data).expect("FTQ2 up");
                    let a8 = unsafe { &mut *lp.at(ai) };
                    a8.prepare_from_f32(li, lat, 1, lat, rot_in, uv.suh_bits, false);
                });
                list
            };
            let up_chunks = d_ff_exp / 512;
            let n_blk_h = d_ff_exp / 128;
            let mut h_q8 = vec![0i8; n_act * d_ff_exp];
            let mut h_sx = vec![0.0f32; n_act * n_blk_h];
            let mut h_sum = vec![0i32; n_act * n_blk_h];
            let hqp = SyncPtr::new(&mut h_q8);
            let hsp = SyncPtr::new(&mut h_sx);
            let hmp = SyncPtr::new(&mut h_sum);
            let a8_in_ref = &a8_in_list;
            crate::pool::par_for_token(n_act * up_chunks, &|ti| {
                let ai = ti / up_chunks;
                let ci = ti % up_chunks;
                let (e, _) = active[ai];
                let ExpWeights::Fitq2(ref u, ref d) = exps[e as usize].w else { unreachable!() };
                let uv = kernels::fitq2::Fitq2View::parse(&u.data).expect("FTQ2 up");
                let dv = kernels::fitq2::Fitq2View::parse(&d.data).expect("FTQ2 dn");
                let a8_in = &a8_in_ref[if same_up_suh { 0 } else { ai }];
                let r0 = ci * 512;
                let nt0 = r0 / 16;
                let nt1 = (r0 + 512) / 16;
                let dn_suh_chunk = dv.suh_bits.map(|sb| &sb[r0 / 32..(r0 + 512) / 32]);
                thread_local! {
                    static H_SCRATCH: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                }
                H_SCRATCH.with(|cell| {
                    let mut hb = cell.borrow_mut();
                    if hb.len() < d_ff_exp {
                        hb.resize(d_ff_exp, 0.0);
                    }
                    kernels::fitq2::fitq2_matmul_range(&uv, a8_in, &mut hb[..d_ff_exp], d_ff_exp, nt0, nt1);
                    let sub = &mut hb[r0..r0 + 512];
                    clamped_relu2_inplace(sub, clamp);
                    let q_dst = unsafe { hqp.slice(ai * d_ff_exp + r0, 512) };
                    let sx_dst = unsafe { hsp.slice(ai * n_blk_h + ci * 4, 4) };
                    let sum_dst = unsafe { hmp.slice(ai * n_blk_h + ci * 4, 4) };
                    kernels::fitq2::Fitq2A8::finish_row_slice(sub, q_dst, sx_dst, sum_dst, 128, 128, dn_suh_chunk);
                });
            });
            let dn_chunks = lat / 128;
            let mut partials = vec![0.0f32; n_act * lat];
            let pp = SyncPtr::new(&mut partials);
            let hq_ref = &h_q8;
            let hs_ref = &h_sx;
            let hm_ref = &h_sum;
            crate::pool::par_for_token(n_act * dn_chunks, &|ti| {
                let ai = ti / dn_chunks;
                let ci = ti % dn_chunks;
                let (e, ref items) = active[ai];
                let wt = items[0].1;
                let ExpWeights::Fitq2(_, ref d) = exps[e as usize].w else { unreachable!() };
                let dv = kernels::fitq2::Fitq2View::parse(&d.data).expect("FTQ2 dn");
                thread_local! {
                    static DN_A8_TL: core::cell::RefCell<kernels::fitq2::Fitq2A8> =
                        core::cell::RefCell::new(kernels::fitq2::Fitq2A8::default());
                }
                DN_A8_TL.with(|cell| {
                    let mut a8_h = cell.borrow_mut();
                    a8_h.prepare_space(1, d_ff_exp, 128, false);
                    a8_h.q8_linear.copy_from_slice(&hq_ref[ai * d_ff_exp..(ai + 1) * d_ff_exp]);
                    a8_h.sx.copy_from_slice(&hs_ref[ai * n_blk_h..(ai + 1) * n_blk_h]);
                    a8_h.sum_a.copy_from_slice(&hm_ref[ai * n_blk_h..(ai + 1) * n_blk_h]);
                    let r0 = ci * 128;
                    let nt0 = r0 / 16;
                    let nt1 = (r0 + 128) / 16;
                    let dst_full = unsafe { pp.slice(ai * lat, lat) };
                    kernels::fitq2::fitq2_matmul_range(&dv, &a8_h, dst_full, lat, nt0, nt1);
                    for v in &mut dst_full[r0..r0 + 128] {
                        *v *= wt;
                    }
                });
            });
            for ai in 0..n_act {
                let src = &partials[ai * lat..(ai + 1) * lat];
                for i in 0..lat {
                    latent_out[i] += src[i];
                }
            }
        } else {
            // Unified 8-core mixed tile-split path (Q4KLay + Q4X4 + FITQ2 in the same 40-up + 60-down wave -> ZERO straggler tail, zero alloc!)
            #[cfg(target_arch = "aarch64")]
            if let Some(exps) = tp_exps
                && d_ff_exp.is_multiple_of(512)
                && lat.is_multiple_of(128)
            {
                let nb_in = lat / QK;
                let nb_h = d_ff_exp / QK;
                let has_q4k_mix = active.iter().any(|&(e, _)| matches!(exps[e as usize].w, ExpWeights::Q4KLay { .. }));
                let has_q4x4_mix = active.iter().any(|&(e, _)| matches!(exps[e as usize].w, ExpWeights::Q4X4 { .. }));
                let up_chunks = d_ff_exp / 512;
                let dn_chunks = lat / 128;
                let n_blk_h128 = d_ff_exp / 128;
                // Pre-prepare Fitq2A8 only for the FITQ2 subset
                let mut a8_in_list: Vec<Option<kernels::fitq2::Fitq2A8>> = (0..n_act).map(|_| None).collect();
                for (ai, &(e, _)) in active.iter().enumerate() {
                    if let ExpWeights::Fitq2(ref u, _) = exps[e as usize].w
                        && let Some(uv) = kernels::fitq2::Fitq2View::parse(&u.data)
                    {
                        let mut a8 = kernels::fitq2::Fitq2A8::default();
                        a8.prepare_from_f32(&latent_in, lat, 1, lat, uv.rot_in, uv.suh_bits, false);
                        a8_in_list[ai] = Some(a8);
                    }
                }
                let a8_in_ref = &a8_in_list;
                let up_q4k_quad = nb_in * kernels::neon::q45k_lay_bytes(false);
                let dn_q4k_quad = nb_h * kernels::neon::q45k_lay_bytes(false);
                let up_q4x_quad = nb_in * 8 * kernels::neon::Q4X4_GROUP;
                let dn_q4x_quad = nb_h * 8 * kernels::neon::Q4X4_GROUP;
                TL_MOE_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    if sc.dec_x_q8.k.len() < nb_in {
                        sc.dec_x_q8 = Q8::new(nb_in);
                    }
                    if has_q4k_mix && has_q4x4_mix {
                        kops::q8k_quantize(&latent_in, sc.dec_x_q8.sub_mut(0..nb_in));
                    } else if has_q4k_mix {
                        kops::q8k_quantize_one(false, false, &latent_in, sc.dec_x_q8.sub_mut(0..nb_in));
                    } else if has_q4x4_mix {
                        kops::q8k_quantize_one(false, true, &latent_in, sc.dec_x_q8.sub_mut(0..nb_in));
                    }
                    if has_q4k_mix && sc.dec_h_q8k.len() < n_act * nb_h {
                        sc.dec_h_q8k.resize(n_act * nb_h, kernels::BlockQ8K::default());
                    }
                    if has_q4x4_mix && sc.dec_h_q8g.len() < n_act * nb_h {
                        sc.dec_h_q8g.resize(n_act * nb_h, kernels::Groups32::default());
                    }
                    if sc.dec_h_fq8.len() < n_act * d_ff_exp {
                        sc.dec_h_fq8.resize(n_act * d_ff_exp, 0);
                    }
                    if sc.dec_h_fsx.len() < n_act * n_blk_h128 {
                        sc.dec_h_fsx.resize(n_act * n_blk_h128, 0.0);
                    }
                    if sc.dec_h_fsum.len() < n_act * n_blk_h128 {
                        sc.dec_h_fsum.resize(n_act * n_blk_h128, 0);
                    }
                    if sc.dec_partials.len() < n_act * lat {
                        sc.dec_partials.resize(n_act * lat, 0.0);
                    }
                    let MoeScratch { dec_x_q8, dec_h_q8k, dec_h_q8g, dec_h_fq8, dec_h_fsx, dec_h_fsum, dec_partials, .. } = &mut *sc;
                    let xk_ref = &dec_x_q8.k[..nb_in];
                    let xg_ref = &dec_x_q8.g[..nb_in];
                    let hkp = SyncPtr::new(dec_h_q8k);
                    let hgp = SyncPtr::new(dec_h_q8g);
                    let hqp = SyncPtr::new(dec_h_fq8);
                    let hsp = SyncPtr::new(dec_h_fsx);
                    let hmp = SyncPtr::new(dec_h_fsum);
                    crate::pool::par_for_token(n_act * up_chunks, &|ti| {
                        let ai = ti / up_chunks;
                        let ci = ti % up_chunks;
                        let (e, _) = active[ai];
                        let r0 = ci * 512;
                        match &exps[e as usize].w {
                            ExpWeights::Q4KLay { up, .. } => {
                                let (q0, q1) = (r0 / 4, (r0 + 512) / 4);
                                let mut hb = [0.0f32; 512];
                                unsafe {
                                    kernels::neon::q45k_lay_matmul(false, &up[q0 * up_q4k_quad..q1 * up_q4k_quad], 512, xk_ref, 1, hb.as_mut_ptr(), 512);
                                }
                                clamped_relu2_inplace(&mut hb, clamp);
                                let mut dg = [kernels::Groups32::default(); 2];
                                let kd = unsafe { hkp.slice(ai * nb_h + ci * 2, 2) };
                                kops::q8k_quantize_one(false, false, &hb, kernels::Q8m { k: kd, g: &mut dg });
                            }
                            ExpWeights::Q4X4 { up, .. } => {
                                let (q0, q1) = (r0 / 4, (r0 + 512) / 4);
                                let mut hb = [0.0f32; 512];
                                unsafe {
                                    kernels::neon::q4x4_matmul(&up[q0 * up_q4x_quad..q1 * up_q4x_quad], 512, xg_ref, 1, hb.as_mut_ptr(), 512);
                                }
                                clamped_relu2_inplace(&mut hb, clamp);
                                let mut dk = [kernels::BlockQ8K::default(); 2];
                                let gd = unsafe { hgp.slice(ai * nb_h + ci * 2, 2) };
                                kops::q8k_quantize_one(false, true, &hb, kernels::Q8m { k: &mut dk, g: gd });
                            }
                            ExpWeights::Fitq2(u, d) => {
                                let uv = kernels::fitq2::Fitq2View::parse(&u.data).expect("FTQ2 up");
                                let dv = kernels::fitq2::Fitq2View::parse(&d.data).expect("FTQ2 dn");
                                let a8_in = a8_in_ref[ai].as_ref().unwrap();
                                let dn_suh_chunk = dv.suh_bits.map(|sb| &sb[r0 / 32..(r0 + 512) / 32]);
                                thread_local! {
                                    static MH_SCRATCH: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                                }
                                MH_SCRATCH.with(|cell| {
                                    let mut hb = cell.borrow_mut();
                                    if hb.len() < d_ff_exp {
                                        hb.resize(d_ff_exp, 0.0);
                                    }
                                    kernels::fitq2::fitq2_matmul_range(&uv, a8_in, &mut hb[..d_ff_exp], d_ff_exp, r0 / 16, (r0 + 512) / 16);
                                    let sub = &mut hb[r0..r0 + 512];
                                    clamped_relu2_inplace(sub, clamp);
                                    let q_dst = unsafe { hqp.slice(ai * d_ff_exp + r0, 512) };
                                    let sx_dst = unsafe { hsp.slice(ai * n_blk_h128 + ci * 4, 4) };
                                    let sum_dst = unsafe { hmp.slice(ai * n_blk_h128 + ci * 4, 4) };
                                    kernels::fitq2::Fitq2A8::finish_row_slice(sub, q_dst, sx_dst, sum_dst, 128, 128, dn_suh_chunk);
                                });
                            }
                        }
                    });
                    let pp = SyncPtr::new(&mut dec_partials[..n_act * lat]);
                    let (hk_ref, hg_ref, hq_ref, hs_ref, hm_ref) =
                        (&*dec_h_q8k, &*dec_h_q8g, &*dec_h_fq8, &*dec_h_fsx, &*dec_h_fsum);
                    crate::pool::par_for_token(n_act * dn_chunks, &|ti| {
                        let ai = ti / dn_chunks;
                        let ci = ti % dn_chunks;
                        let (e, ref items) = active[ai];
                        let wt = items[0].1;
                        let r0 = ci * 128;
                        match &exps[e as usize].w {
                            ExpWeights::Q4KLay { dn, .. } => {
                                let (q0, q1) = (r0 / 4, (r0 + 128) / 4);
                                let dst = unsafe { pp.slice(ai * lat + r0, 128) };
                                unsafe {
                                    kernels::neon::q45k_lay_matmul(false, &dn[q0 * dn_q4k_quad..q1 * dn_q4k_quad], 128, &hk_ref[ai * nb_h..(ai + 1) * nb_h], 1, dst.as_mut_ptr(), 128);
                                }
                                for v in dst.iter_mut() { *v *= wt; }
                            }
                            ExpWeights::Q4X4 { dn, .. } => {
                                let (q0, q1) = (r0 / 4, (r0 + 128) / 4);
                                let dst = unsafe { pp.slice(ai * lat + r0, 128) };
                                unsafe {
                                    kernels::neon::q4x4_matmul(&dn[q0 * dn_q4x_quad..q1 * dn_q4x_quad], 128, &hg_ref[ai * nb_h..(ai + 1) * nb_h], 1, dst.as_mut_ptr(), 128);
                                }
                                for v in dst.iter_mut() { *v *= wt; }
                            }
                            ExpWeights::Fitq2(_, d) => {
                                let dv = kernels::fitq2::Fitq2View::parse(&d.data).expect("FTQ2 dn");
                                thread_local! {
                                    static MDN_A8_TL: core::cell::RefCell<kernels::fitq2::Fitq2A8> =
                                        core::cell::RefCell::new(kernels::fitq2::Fitq2A8::default());
                                }
                                MDN_A8_TL.with(|cell| {
                                    let mut a8_h = cell.borrow_mut();
                                    a8_h.prepare_space(1, d_ff_exp, 128, false);
                                    a8_h.q8_linear.copy_from_slice(&hq_ref[ai * d_ff_exp..(ai + 1) * d_ff_exp]);
                                    a8_h.sx.copy_from_slice(&hs_ref[ai * n_blk_h128..(ai + 1) * n_blk_h128]);
                                    a8_h.sum_a.copy_from_slice(&hm_ref[ai * n_blk_h128..(ai + 1) * n_blk_h128]);
                                    let dst_full = unsafe { pp.slice(ai * lat, lat) };
                                    kernels::fitq2::fitq2_matmul_range(&dv, &a8_h, dst_full, lat, r0 / 16, (r0 + 128) / 16);
                                    for v in &mut dst_full[r0..r0 + 128] { *v *= wt; }
                                });
                            }
                        }
                    });
                    for ai in 0..n_act {
                        let src = &dec_partials[ai * lat..(ai + 1) * lat];
                        for i in 0..lat {
                            latent_out[i] += src[i];
                        }
                    }
                });
                prof_add(7, t1);
                self.maybe_promote_experts(lu, &active, n);
                return Ok(latent_out);
            }
            // Fallback non-TP / non-aarch64
            let mut partials = vec![0.0f32; n_act * lat];
            let pp = SyncPtr::new(&mut partials);
            let w_ref = &self.w;
            let li_ref = &latent_in;
            let run_one = |ai: usize| {
                let (e, ref items) = active[ai];
                let wt = items[0].1;
                let dst = unsafe { pp.slice(ai * lat, lat) };
                if let Some(exps) = tp_exps {
                    if let ExpWeights::Fitq2(ref up_o, ref dn_o) = exps[e as usize].w {
                        let mut h = vec![0.0f32; d_ff_exp];
                        run_expert_2mat(&up_o.as_mat(), &dn_o.as_mat(), li_ref, lat, d_ff_exp, 1, clamp, &mut h, dst);
                    }
                } else {
                    let mut h = vec![0.0f32; d_ff_exp];
                    let (pack, shape) = w_ref.expert(group, e).expect("expert pack");
                    let up_m = Mat { ty: shape.up.ty, rows: shape.up.rows as usize, cols: shape.up.cols as usize, data: shape.up.of(pack) };
                    let dn_m = Mat { ty: shape.down.ty, rows: shape.down.rows as usize, cols: shape.down.cols as usize, data: shape.down.of(pack) };
                    run_expert_2mat(&up_m, &dn_m, li_ref, lat, d_ff_exp, 1, clamp, &mut h, dst);
                }
                for v in dst.iter_mut() {
                    *v *= wt;
                }
            };
            crate::pool::par_for_token(n_act, &run_one);
            for ai in 0..n_act {
                let src = &partials[ai * lat..(ai + 1) * lat];
                for i in 0..lat {
                    latent_out[i] += src[i];
                }
            }
        }
        prof_add(7, t1);
        self.maybe_promote_experts(lu, &active, n);
        Ok(latent_out)
    }

    /// Part 2 of Latent MoE: overlaps `latent_out` RDMA all-reduce behind shared expert (`ffn_up/down_shexp`),
    /// then runs `rms_norm` + `ffn_latent_up` + residual add into `out`.
    fn run_moe_shared_and_up(
        &mut self,
        lu: u32,
        x_shared: &[f32],
        latent_out: &mut [f32],
        routed_norm: &[f32],
        n: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let dm = self.h.d_model;
        let lat = self.h.moe_latent;
        let d_ff_exp_full = self.h.ff_exp_len[lu as usize];
        let clamp = self.h.relu_clamp;
        let is_tp_layer = self.tp.as_ref().is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty());

        let t2 = std::time::Instant::now();
        let overlap = is_tp_layer && self.tp.as_ref().unwrap().comm.cfg.overlap;
        let pending_ar = if is_tp_layer && overlap {
            Some(self.tp.as_mut().unwrap().comm.all_reduce_start(latent_out)?)
        } else {
            if is_tp_layer {
                self.tp.as_mut().unwrap().comm.all_reduce_sum(latent_out)?;
            }
            None
        };

        TL_MOE_SCRATCH.with(|cell| -> Result<()> {
            let mut sc = cell.borrow_mut();
            ensure_f32(&mut sc.sh_h, n * d_ff_exp_full);
            ensure_f32(&mut sc.routed_up, n * dm);
            let MoeScratch { sh_h, routed_up, .. } = &mut *sc;
            let sh_h = &mut sh_h[..n * d_ff_exp_full];
            let routed_up = &mut routed_up[..n * dm];
            if let Some(ref om) = self.dense_cache[lu as usize].ffn_up_shexp {
                mm_group(&mut [(om.as_mat(), sh_h)], x_shared, dm, n);
            } else {
                let t_su = self.w.layer(lu, "ffn_up_shexp.weight")?;
                mm_group(&mut [(Mat::of(&t_su), sh_h)], x_shared, dm, n);
            }
            clamped_relu2_inplace(sh_h, clamp);
            if let Some(ref om) = self.dense_cache[lu as usize].ffn_down_shexp {
                mm_group(&mut [(om.as_mat(), out)], sh_h, d_ff_exp_full, n);
            } else {
                let t_sd = self.w.layer(lu, "ffn_down_shexp.weight")?;
                mm_group(&mut [(Mat::of(&t_sd), out)], sh_h, d_ff_exp_full, n);
            }

            if let Some(p) = pending_ar {
                self.tp.as_mut().unwrap().comm.all_reduce_finish(p, latent_out)?;
            }
            let eps = self.h.rms_eps;
            if n >= 8 {
                let lp = SyncPtr::new(latent_out);
                each(n, &|t| {
                    rms_norm_inplace(unsafe { lp.slice(t * lat, lat) }, routed_norm, eps);
                });
            } else {
                for t in 0..n {
                    rms_norm_inplace(&mut latent_out[t * lat..(t + 1) * lat], routed_norm, eps);
                }
            }
            if let Some(ref om) = self.dense_cache[lu as usize].ffn_latent_up {
                mm_group(&mut [(om.as_mat(), routed_up)], latent_out, lat, n);
            } else {
                let t_lup = self.w.layer(lu, "ffn_latent_up.weight")?;
                mm_group(&mut [(Mat::of(&t_lup), routed_up)], latent_out, lat, n);
            }
            for i in 0..n * dm {
                out[i] += routed_up[i];
            }
            Ok(())
        })?;
        prof_add(6, t2);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe(
        &mut self,
        lu: u32,
        group: u32,
        x_shared: &[f32],
        x_routed: &[f32],
        exp_probs_b: &[f32],
        routed_norm: &[f32],
        n: usize,
        out: &mut [f32],
    ) -> Result<()> {
        // On prefill (`n >= 32`) when `x_shared` is already ready (non-full-TP), overlap NPU `ffn_up_shexp` with CPU routed experts!
        let d_ff_exp_full = self.h.ff_exp_len[lu as usize];
        let mut sh_h: Vec<f32> = Vec::new();
        let npu_sh_started = if n >= 32 {
            sh_h.resize(n * d_ff_exp_full, 0.0);
            if let Some(ref om) = self.dense_cache[lu as usize].ffn_up_shexp {
                // SAFETY: `sh_h` lives until `npu::finish()` below.
                unsafe { crate::npu::apply_begin(&mut [(om.as_mat(), &mut sh_h)], x_shared, n) }
            } else {
                let t_su = self.w.layer(lu, "ffn_up_shexp.weight")?;
                // SAFETY: `sh_h` lives until `npu::finish()` below.
                unsafe { crate::npu::apply_begin(&mut [(Mat::of(&t_su), &mut sh_h)], x_shared, n) }
            }
        } else {
            false
        };
        if !npu_sh_started {
            let mut latent_out = self.run_moe_routed(lu, group, x_routed, exp_probs_b, n)?;
            return self.run_moe_shared_and_up(lu, x_shared, &mut latent_out, routed_norm, n, out);
        }
        let mut latent_out = self.run_moe_routed(lu, group, x_routed, exp_probs_b, n)?;
        self.run_moe_finish_npu_shared(lu, x_shared, &mut sh_h, &mut latent_out, routed_norm, n, out)
    }

    /// Runs one step of the native `sm125` MTP head (`blk.40.*`) at position `pos` given `(tok, h_in[dm])`.
    /// Returns `(best_token, confidence, h_out[dm])`.
    pub fn mtp_step(&mut self, tok: u32, h_in: &[f32], pos: u32) -> Result<(u32, f32, Vec<f32>)> {
        let mut mtp = self.mtp.take().ok_or_else(|| format::Error("nemochonk: no MTP head".into()))?;
        let res = self.mtp_step_impl(&mut mtp, tok, h_in, pos);
        self.mtp = Some(mtp);
        res
    }

    fn mtp_step_impl(&mut self, mtp: &mut MtpLayer, tok: u32, h_in: &[f32], pos: u32) -> Result<(u32, f32, Vec<f32>)> {
        let dm = self.h.d_model;
        let eps = self.h.rms_eps;
        let lu = mtp.l;
        // 1. Embed `tok`, RMS-norm e & h, concat `[e_n; h_n]`, project through `eh_proj` (`2*dm -> dm`)
        let emb = self.w.need("token_embd.weight")?;
        let rb = emb.row_bytes();
        let raw = self.w.table_rows("token_embd.weight", &[tok])?;
        let mut eh = vec![0.0f32; 2 * dm];
        kops::dequantize(emb.t.ty, &raw[..rb], &mut eh[..dm]);
        rms_norm_inplace(&mut eh[..dm], &mtp.enorm, eps);
        rms_norm(&mut eh[dm..2 * dm], h_in, &mtp.hnorm, eps);
        let mut x = vec![0.0f32; dm];
        if let Some(ref om) = self.dense_cache[lu as usize].mtp_eh_proj {
            mm_group(&mut [(om.as_mat(), &mut x)], &eh, 2 * dm, 1);
        } else {
            let t_eh = self.w.layer(lu, "nextn.eh_proj.weight")?;
            mm_group(&mut [(Mat::of(&t_eh), &mut x)], &eh, 2 * dm, 1);
        }

        // 2. Attention norm + MQA + residual
        let mut cur = vec![0.0f32; dm];
        rms_norm(&mut cur, &x, &mtp.attn_norm, eps);
        let mut attn_out = vec![0.0f32; dm];
        let _ = self.run_mqa_impl(
            lu,
            &cur,
            pos,
            1,
            &mtp.idx_q_norm,
            &mtp.idx_q_norm_b,
            &mtp.idx_k_norm,
            &mtp.idx_k_norm_b,
            &mut mtp.mqa,
            &mut attn_out,
            false,
            None,
            false,
        )?;
        let mut residual = vec![0.0f32; dm];
        for i in 0..dm {
            residual[i] = x[i] + attn_out[i];
        }

        // 3. FFN norm + Latent MoE + residual
        rms_norm(&mut cur, &residual, &mtp.ffn_norm, eps);
        let routed = if let Some(pn) = &mtp.pre_exp_norm {
            let mut r = vec![0.0f32; dm];
            rms_norm(&mut r, &x, pn, eps);
            r
        } else {
            cur.clone()
        };
        let mut moe_out = vec![0.0f32; dm];
        self.run_moe(lu, mtp.group, &cur, &routed, &mtp.exp_probs_b, &mtp.routed_norm, 1, &mut moe_out)?;
        let mut h_out = vec![0.0f32; dm];
        for i in 0..dm {
            cur[i] = residual[i] + moe_out[i];
        }
        rms_norm(&mut h_out, &cur, &mtp.shared_head_norm, eps);

        // 4. Head logits (fast Q4_K+KLAY FITQ2 draft head + dynamic noted tokens, cut draft vocab, or full vocab)
        let head = self.w.head()?;
        let (best_tok, conf) = if let Some(ref draft_q4) = mtp.fitq2_draft_q4 {
            let dv = mtp.fitq2_draft_v;
            let k_noted = mtp.noted.len();
            let mut xq = Q8::new(dm / QK);
            kops::q8k_quantize_one(false, false, &h_out, xq.view_mut());
            let mut scores = vec![0.0f32; dv + k_noted];
            let head_m = Mat { ty: 12, rows: dv, cols: dm, data: draft_q4 };
            if k_noted == 0 {
                crate::moe::apply_group_multi(&mut [(head_m, &mut scores[..])], xq.view(), 1);
            } else {
                let noted_m = Mat { ty: 12, rows: k_noted, cols: dm, data: &mtp.noted_q4 };
                let (lh, ln) = scores.split_at_mut(dv);
                crate::moe::apply_group_multi(&mut [(head_m, lh), (noted_m, ln)], xq.view(), 1);
            }
            let bi = crate::ops::argmax(&scores) as usize;
            let mx = scores[bi];
            let sum: f32 = scores.iter().map(|&v| (v - mx).exp()).sum();
            let tok_id = if bi < dv { bi as u32 } else { mtp.noted[bi - dv] };
            (tok_id, 1.0 / sum)
        } else if !mtp.draft_vocab.is_empty() && head.t.ty != kernels::TY_FITQ2 {
            // Fast subset dot-product over cut draft vocab rows
            let rb = head.row_bytes();
            let ty = head.t.ty;
            let mut xq = Q8::new(dm / QK);
            kops::q8k_quantize(&h_out, xq.view_mut());
            let mut scores = vec![0.0f32; mtp.draft_vocab.len()];
            let sp = SyncPtr::new(&mut scores);
            let ids = &mtp.draft_vocab;
            let hdata = head.data;
            let xqv = xq.view();
            let chunk = ids.len().div_ceil(32).max(64);
            crate::pool::par_for_token(ids.len().div_ceil(chunk), &|ci| {
                let a = ci * chunk;
                let b = (a + chunk).min(ids.len());
                // SAFETY: disjoint `[a..b]`
                let dst = unsafe { sp.slice(a, b - a) };
                for (j, &vid) in ids[a..b].iter().enumerate() {
                    let row = &hdata[vid as usize * rb..(vid as usize + 1) * rb];
                    let mut one = [0.0f32; 1];
                    crate::moe::dot_rows(ty, row, rb, xqv, &mut one);
                    dst[j] = one[0];
                }
            });
            let bi = crate::ops::argmax(&scores) as usize;
            let mx = scores[bi];
            let sum: f32 = scores.iter().map(|&v| (v - mx).exp()).sum();
            (ids[bi], 1.0 / sum)
        } else {
            let nv = head.shape().1;
            let mut lg = vec![0.0f32; nv];
            mm_group(&mut [(Mat::of(&head), &mut lg)], &h_out, dm, 1);
            let bi = crate::ops::argmax(&lg) as usize;
            let mx = lg[bi];
            let sum: f32 = lg.iter().map(|&v| (v - mx).exp()).sum();
            (bi as u32, 1.0 / sum)
        };
        Ok((best_tok, conf, h_out))
    }

    /// Records prompt/generated tokens into MTP's dynamic noted draft table without touching attention weights.
    pub fn mtp_note_tokens(&mut self, tokens: &[u32]) -> Result<()> {
        let Some(ref mut mtp) = self.mtp else { return Ok(()) };
        if mtp.fitq2_draft_q4.is_some() && !tokens.is_empty() {
            let head_t = self.w.head()?;
            if let Some(view) = kernels::fitq2::Fitq2View::parse(head_t.data) {
                let cols = view.cols_k;
                let ob = (cols / 256) * 144;
                let dv = mtp.fitq2_draft_v;
                let mut gbuf = Vec::new();
                let mut cached_g = usize::MAX;
                let mut row_q4 = vec![0u8; ob];
                for &t in tokens {
                    let t = t as usize;
                    if t < dv || t >= mtp.is_noted.len() || mtp.is_noted[t] || mtp.noted.len() >= 4096 {
                        continue;
                    }
                    let g = t / 128;
                    if g != cached_g {
                        gbuf.resize(128 * cols, 0.0);
                        if !kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
                            continue;
                        }
                        cached_g = g;
                    }
                    quantize_row_q4_k(&gbuf[(t % 128) * cols..(t % 128 + 1) * cols], &mut row_q4);
                    mtp.noted_q4.extend_from_slice(&row_q4);
                    mtp.noted.push(t as u32);
                    mtp.is_noted[t] = true;
                }
            }
        }
        Ok(())
    }

    /// Feeds committed prompt/accepted tokens into MTP's MQA cache (lightweight single-layer update).
    pub fn mtp_prefill_kv(&mut self, tokens: &[u32], h_rows: &[f32], pos0: u32) -> Result<()> {
        if tokens.is_empty() || self.mtp.is_none() {
            return Ok(());
        }
        self.mtp_note_tokens(tokens)?;
        let Some(mut mtp) = self.mtp.take() else { return Ok(()) };
        let res = (|| -> Result<()> {
            let n = tokens.len();
            let dm = self.h.d_model;
            let eps = self.h.rms_eps;
            let lu = mtp.l;
            let emb = self.w.need("token_embd.weight")?;
            let rb = emb.row_bytes();
            let raw = self.w.table_rows("token_embd.weight", tokens)?;
            let mut eh = vec![0.0f32; n * 2 * dm];
            for t in 0..n {
                kops::dequantize(emb.t.ty, &raw[t * rb..(t + 1) * rb], &mut eh[t * 2 * dm..t * 2 * dm + dm]);
                rms_norm_inplace(&mut eh[t * 2 * dm..t * 2 * dm + dm], &mtp.enorm, eps);
                rms_norm(&mut eh[t * 2 * dm + dm..(t + 1) * 2 * dm], &h_rows[t * dm..(t + 1) * dm], &mtp.hnorm, eps);
            }
            let mut x = vec![0.0f32; n * dm];
            if let Some(ref om) = self.dense_cache[lu as usize].mtp_eh_proj {
                mm_group(&mut [(om.as_mat(), &mut x)], &eh, 2 * dm, n);
            } else {
                let t_eh = self.w.layer(lu, "nextn.eh_proj.weight")?;
                mm_group(&mut [(Mat::of(&t_eh), &mut x)], &eh, 2 * dm, n);
            }
            let mut cur = vec![0.0f32; n * dm];
            for t in 0..n {
                rms_norm(&mut cur[t * dm..(t + 1) * dm], &x[t * dm..(t + 1) * dm], &mtp.attn_norm, eps);
            }
            let hd = self.h.head_dim;
            let dc = &self.dense_cache[lu as usize];
            let tk_ref;
            let mk = if let Some(ref om) = dc.mqa_k {
                om.as_mat()
            } else {
                tk_ref = self.w.layer(lu, "attn_k.weight")?;
                Mat::of(&tk_ref)
            };
            let tv_ref;
            let mv = if let Some(ref om) = dc.mqa_v {
                om.as_mat()
            } else {
                tv_ref = self.w.layer(lu, "attn_v.weight")?;
                Mat::of(&tv_ref)
            };
            let mut k = vec![0.0f32; n * hd];
            let mut v = vec![0.0f32; n * hd];
            mm_group(&mut [(mk, &mut k), (mv, &mut v)], &cur, dm, n);
            for t in 0..n {
                mtp.mqa.kv.put_row(0, pos0 as usize + t, hd, &k[t * hd..(t + 1) * hd], &v[t * hd..(t + 1) * hd]);
            }
            let idim = self.h.idx_head_dim;
            let t_ik = self.w.layer(lu, "indexer.attn_k.weight")?;
            let mut ik = vec![0.0f32; n * idim];
            mm_any(&t_ik, &cur, &mut ik, n);
            let mut ik_n = vec![0.0f32; idim];
            for t in 0..n {
                layer_norm(&mut ik_n, &ik[t * idim..(t + 1) * idim], &mtp.idx_k_norm, &mtp.idx_k_norm_b, self.h.ln_eps);
                mtp.mqa.put_idx_k(pos0 as usize + t, &ik_n);
            }
            Ok(())
        })();
        self.mtp = Some(mtp);
        res
    }
}

const NMST_MAGIC: &[u8; 8] = b"NMST0001";

struct ParsedMqaSlice<'a> {
    kv_bytes: &'a [u8],
    idx_k: &'a [u8],
    idx_ks: &'a [u8],
}

struct ParsedStateBlob<'a> {
    rec_bytes: &'a [u8],
    mqa_slices: Vec<ParsedMqaSlice<'a>>,
    mtp_slice: Option<ParsedMqaSlice<'a>>,
    last_h: Option<&'a [u8]>,
}

fn append_mqa_slice(m: &MqaState, hd: usize, npos: usize, out: &mut Vec<u8>) {
    let len_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    let data_start = out.len();
    m.kv.put_bytes(hd, npos, out);
    let kv_len = (out.len() - data_start) as u32;
    out[len_pos..data_start].copy_from_slice(&kv_len.to_le_bytes());
    let ik_n = npos * m.idx_dim;
    // SAFETY: `i8` and `u8` have identical size/alignment.
    let ik_u8 = unsafe { core::slice::from_raw_parts(m.idx_k.as_ptr().cast::<u8>(), ik_n) };
    out.extend_from_slice(ik_u8);
    // SAFETY: `f32` little-endian slice of length `npos`.
    let iks_u8 = unsafe { core::slice::from_raw_parts(m.idx_ks.as_ptr().cast::<u8>(), npos * 4) };
    out.extend_from_slice(iks_u8);
}

#[allow(clippy::too_many_arguments)]
fn encode_state_blob(
    hd: usize,
    idim: usize,
    dm: usize,
    npos: usize,
    rec: &[f32],
    mqa: &[Option<MqaState>],
    mtp_mqa: Option<&MqaState>,
    h_tail: Option<&[f32]>,
) -> Vec<u8> {
    let n_mqa = mqa.iter().flatten().count();
    let has_mtp = mtp_mqa.is_some() && npos > 0 && h_tail.is_some_and(|h| h.len() >= dm);
    let mut out = Vec::with_capacity(64 + rec.len() * 4 + n_mqa * (npos * (hd * 2 + idim + 8) + 64));
    out.extend_from_slice(NMST_MAGIC);
    out.extend_from_slice(&(npos as u32).to_le_bytes());
    out.extend_from_slice(&(hd as u32).to_le_bytes());
    out.extend_from_slice(&(idim as u32).to_le_bytes());
    out.extend_from_slice(&(dm as u32).to_le_bytes());
    out.extend_from_slice(&(n_mqa as u32).to_le_bytes());
    out.push(u8::from(has_mtp));
    out.extend_from_slice(&(rec.len() as u32).to_le_bytes());
    // SAFETY: `rec` is `&[f32]`, byte view has length `rec.len() * 4`.
    let rec_u8 = unsafe { core::slice::from_raw_parts(rec.as_ptr().cast::<u8>(), rec.len() * 4) };
    out.extend_from_slice(rec_u8);
    for m in mqa.iter().flatten() {
        append_mqa_slice(m, hd, npos, &mut out);
    }
    if has_mtp {
        let pm = mtp_mqa.unwrap();
        let ht = h_tail.unwrap();
        append_mqa_slice(pm, hd, npos - 1, &mut out);
        let h_u8 = unsafe { core::slice::from_raw_parts(ht[..dm].as_ptr().cast::<u8>(), dm * 4) };
        out.extend_from_slice(h_u8);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn parse_state_blob<'a>(
    b: &'a [u8],
    npos: usize,
    hd: usize,
    idim: usize,
    dm: usize,
    expected_rec: usize,
    mqa: &[Option<MqaState>],
    mtp_mqa: Option<&MqaState>,
) -> Result<ParsedStateBlob<'a>> {
    if b.len() < 33 || &b[..8] != NMST_MAGIC {
        return err("nemochonk state: bad magic or truncated header");
    }
    let u32_at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
    if u32_at(8) != npos || u32_at(12) != hd || u32_at(16) != idim || u32_at(20) != dm {
        return err("nemochonk state: geometry/npos mismatch");
    }
    let n_mqa = mqa.iter().flatten().count();
    if u32_at(24) != n_mqa {
        return err("nemochonk state: MQA layer count mismatch");
    }
    let has_mtp = b[28];
    if has_mtp > 1 || (has_mtp == 1 && (mtp_mqa.is_none() || npos == 0)) {
        return err("nemochonk state: MTP presence mismatch");
    }
    let rec_len = u32_at(29);
    if rec_len != expected_rec {
        return err("nemochonk state: recurrent length mismatch");
    }
    let mut cur = 33usize;
    let rec_end = cur.checked_add(rec_len * 4).ok_or_else(|| format::Error("nemochonk state overflow".into()))?;
    if rec_end > b.len() {
        return err("nemochonk state: truncated recurrent state");
    }
    let rec_bytes = &b[cur..rec_end];
    cur = rec_end;

    let take_mqa = |cap: usize, m_npos: usize, c: &mut usize| -> Result<ParsedMqaSlice<'a>> {
        if m_npos > cap {
            return err(format!("nemochonk state: npos={m_npos} exceeds MQA cap={cap}"));
        }
        if *c + 4 > b.len() {
            return err("nemochonk state: truncated MQA header");
        }
        let kv_len = u32::from_le_bytes(b[*c..*c + 4].try_into().unwrap()) as usize;
        *c += 4;
        let ik_len = m_npos * idim;
        let iks_len = m_npos * 4;
        let end = c
            .checked_add(kv_len)
            .and_then(|v| v.checked_add(ik_len))
            .and_then(|v| v.checked_add(iks_len))
            .ok_or_else(|| format::Error("nemochonk state overflow".into()))?;
        if end > b.len() {
            return err("nemochonk state: truncated MQA payload");
        }
        let kv_bytes = &b[*c..*c + kv_len];
        let idx_k = &b[*c + kv_len..*c + kv_len + ik_len];
        let idx_ks = &b[*c + kv_len + ik_len..end];
        *c = end;
        Ok(ParsedMqaSlice { kv_bytes, idx_k, idx_ks })
    };

    let mut mqa_slices = Vec::with_capacity(n_mqa);
    for m in mqa.iter().flatten() {
        mqa_slices.push(take_mqa(m.kv.cap, npos, &mut cur)?);
    }
    let (mtp_slice, last_h) = if has_mtp == 1 {
        let pm = mtp_mqa.unwrap();
        let ms = take_mqa(pm.kv.cap, npos - 1, &mut cur)?;
        let h_end = cur.checked_add(dm * 4).ok_or_else(|| format::Error("nemochonk state overflow".into()))?;
        if h_end > b.len() {
            return err("nemochonk state: truncated last_hidden");
        }
        let lh = &b[cur..h_end];
        cur = h_end;
        (Some(ms), Some(lh))
    } else {
        (None, None)
    };
    if cur != b.len() {
        return err("nemochonk state: trailing bytes in state blob");
    }
    Ok(ParsedStateBlob { rec_bytes, mqa_slices, mtp_slice, last_h })
}

fn restore_mqa_slice(m: &mut MqaState, hd: usize, npos: usize, sl: &ParsedMqaSlice<'_>) -> Result<()> {
    let mut off = 0usize;
    let mut take = |n: usize| -> Vec<u8> {
        let hi = (off + n).min(sl.kv_bytes.len());
        let out = sl.kv_bytes[off..hi].to_vec();
        off = hi;
        out
    };
    m.kv.set_bytes(hd, npos, &mut take)?;
    if off != sl.kv_bytes.len() {
        return err("nemochonk state: unconsumed KV bytes");
    }
    let ik_n = npos * m.idx_dim;
    for (d, &v) in m.idx_k[..ik_n].iter_mut().zip(sl.idx_k.iter()) {
        *d = v as i8;
    }
    for (d, c) in m.idx_ks[..npos].iter_mut().zip(sl.idx_ks.chunks_exact(4)) {
        *d = f32::from_le_bytes(c.try_into().unwrap());
    }
    m.kv.gpu_lo = 0;
    m.kv.q8.hi = 0;
    Ok(())
}

fn load_draft_vocab(n_vocab: usize) -> Vec<u32> {
    let Some(path) = crate::switches::get("TORC_DRAFT_VOCAB").filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    let Ok(txt) = std::fs::read_to_string(&path) else {
        eprintln!("nemochonk: TORC_DRAFT_VOCAB={path}: cannot read, using full vocab");
        return Vec::new();
    };
    let mut ids: Vec<u32> = txt
        .split_whitespace()
        .filter_map(|s| s.parse::<u32>().ok())
        .filter(|&id| (id as usize) < n_vocab)
        .collect();
    ids.sort_unstable();
    ids.dedup();
    eprintln!("nemochonk: MTP draft vocab loaded ({} tokens from {path})", ids.len());
    ids
}

/// Runs a single 2-matrix MoE expert (`up` -> `clamped_relu2` -> `down`) for `m` gathered tokens.
#[allow(clippy::too_many_arguments)]
fn run_expert_2mat(
    up: &Mat<'_>,
    down: &Mat<'_>,
    x: &[f32],
    d_in: usize,
    d_ff: usize,
    m: usize,
    clamp: f32,
    h: &mut [f32],
    out: &mut [f32],
) {
    if up.ty == kernels::TY_FITQ2 && down.ty == kernels::TY_FITQ2 {
        let uv = kernels::fitq2::Fitq2View::parse(up.data).expect("FTQ2 up");
        let dv = kernels::fitq2::Fitq2View::parse(down.data).expect("FTQ2 down");
        let mut a8_in = kernels::fitq2::Fitq2A8::default();
        a8_in.prepare_from_f32(x, d_in, m, uv.cols_k, uv.rot_in, uv.suh_bits, m > 1);
        kernels::fitq2::fitq2_matmul_range(&uv, &a8_in, h, d_ff, 0, uv.rows_n / 16);
        clamped_relu2_inplace(&mut h[..m * d_ff], clamp);
        let mut a8_h = kernels::fitq2::Fitq2A8::default();
        a8_h.prepare_from_f32(h, d_ff, m, dv.cols_k, dv.rot_in, dv.suh_bits, m > 1);
        kernels::fitq2::fitq2_matmul_range(&dv, &a8_h, out, d_in, 0, dv.rows_n / 16);
    } else {
        let mut xq = Q8::new(m * (d_in / QK));
        for t in 0..m {
            kops::q8k_quantize(&x[t * d_in..(t + 1) * d_in], xq.view_mut().sub(t * (d_in / QK)..(t + 1) * (d_in / QK)));
        }
        apply_group_multi(&mut [(*up, h)], xq.view(), m);
        clamped_relu2_inplace(&mut h[..m * d_ff], clamp);
        let mut hq = Q8::new(m * (d_ff / QK));
        for t in 0..m {
            kops::q8k_quantize(&h[t * d_ff..(t + 1) * d_ff], hq.view_mut().sub(t * (d_ff / QK)..(t + 1) * (d_ff / QK)));
        }
        apply_group_multi(&mut [(*down, out)], hq.view(), m);
    }
}

/// Static 3-stream HC read + RMS norm: `out[t] = rms_norm(sum_{s=0..3} w[s] * streams[t, s], norm, eps)`.
fn hc_read(streams: &[f32], w: &[f32; 3], norm: &[f32], eps: f32, dm: usize, n: usize, out: &mut [f32]) {
    let (w0, w1, w2) = (w[0], w[1], w[2]);
    let op = SyncPtr::new(out);
    each(n, &|t| {
        let s0 = &streams[(t * 3) * dm..(t * 3 + 1) * dm];
        let s1 = &streams[(t * 3 + 1) * dm..(t * 3 + 2) * dm];
        let s2 = &streams[(t * 3 + 2) * dm..(t * 3 + 3) * dm];
        // SAFETY: disjoint `[t*dm..(t+1)*dm]`
        let dst = unsafe { op.slice(t * dm, dm) };
        let mut ss = 0.0f64;
        for c in 0..dm {
            let v = w0 * s0[c] + w1 * s1[c] + w2 * s2[c];
            dst[c] = v;
            ss += (v * v) as f64;
        }
        let inv = 1.0f32 / ((ss / dm as f64) as f32 + eps).sqrt();
        for c in 0..dm {
            dst[c] = dst[c] * inv * norm[c];
        }
    });
}

/// Static 3-stream HC write: `new_s[s] = sum_k mix[s*3 + k] * old_s[k] + w[s] * upd`.
fn hc_write(streams: &mut [f32], mix: &[f32; 9], w: &[f32; 3], upd: &[f32], dm: usize, n: usize) {
    let sp = SyncPtr::new(streams);
    each(n, &|t| {
        // SAFETY: disjoint `[t*3*dm..(t+1)*3*dm]`
        let st = unsafe { sp.slice(t * 3 * dm, 3 * dm) };
        let u = &upd[t * dm..(t + 1) * dm];
        for c in 0..dm {
            let (a0, a1, a2) = (st[c], st[dm + c], st[2 * dm + c]);
            let uc = u[c];
            st[c] = mix[0] * a0 + mix[1] * a1 + mix[2] * a2 + w[0] * uc;
            st[dm + c] = mix[3] * a0 + mix[4] * a1 + mix[5] * a2 + w[1] * uc;
            st[2 * dm + c] = mix[6] * a0 + mix[7] * a1 + mix[8] * a2 + w[2] * uc;
        }
    });
}

/// Causal depthwise conv1d (`k = 4`) + `SiLU` over `n` tokens, updating `conv_hist[3 * ch]`.
/// Vectorized 4-channels-at-a-time on aarch64 using NEON `vsiluq_f32` (~5x faster on prefill!).
struct MoeBatchPrep {
    x_q8_all: Option<Q8>,
    shared_a8_all: Option<kernels::fitq2::Fitq2A8>,
    is_fitq2: bool,
}

#[allow(clippy::too_many_arguments)]
fn prepare_gdp_range(
    q_buf: &[f32],
    k_buf: &[f32],
    v_buf: &[f32],
    qkv: &mut [f32],
    beta: &mut [f32],
    g_val: &mut [f32],
    a: &[f32],
    dt_bias: &[f32],
    decay_min: f32,
    d_q: usize,
    d_k: usize,
    d_v: usize,
    ng: usize,
    r: usize,
    ch: usize,
    n: usize,
) {
    let qkv_p = SyncPtr::new(qkv);
    if n >= 8 {
        each(n, &|t| {
            // SAFETY: each token `t` owns disjoint `[t*ch .. (t+1)*ch]`.
            let row = unsafe { qkv_p.slice(t * ch, ch) };
            row[..d_q].copy_from_slice(&q_buf[t * d_q..(t + 1) * d_q]);
            row[d_q..d_q + d_k].copy_from_slice(&k_buf[t * d_k..(t + 1) * d_k]);
            row[d_q + d_k..].copy_from_slice(&v_buf[t * d_v..(t + 1) * d_v]);
        });
    } else {
        for t in 0..n {
            let row = &mut qkv[t * ch..(t + 1) * ch];
            row[..d_q].copy_from_slice(&q_buf[t * d_q..(t + 1) * d_q]);
            row[d_q..d_q + d_k].copy_from_slice(&k_buf[t * d_k..(t + 1) * d_k]);
            row[d_q + d_k..].copy_from_slice(&v_buf[t * d_v..(t + 1) * d_v]);
        }
    }
    if n >= 32 {
        let bp = SyncPtr::new(beta);
        let gp = SyncPtr::new(g_val);
        let br = ng * r;
        each(n, &|t| {
            // SAFETY: each token `t` owns disjoint beta & g_val slices.
            let bsl = unsafe { bp.slice(t * br, br) };
            for b in bsl.iter_mut() {
                *b = sigmoid(*b);
            }
            let gr = unsafe { gp.slice(t * ng, ng) };
            for hi in 0..ng {
                let mut gv = softplus(gr[hi] + dt_bias[hi]) * a[hi];
                if decay_min < 0.0 {
                    gv = gv.clamp(decay_min, 0.0);
                }
                gr[hi] = gv;
            }
        });
    } else {
        for b in beta.iter_mut() {
            *b = sigmoid(*b);
        }
        for t in 0..n {
            let gr = &mut g_val[t * ng..(t + 1) * ng];
            for hi in 0..ng {
                let mut gv = softplus(gr[hi] + dt_bias[hi]) * a[hi];
                if decay_min < 0.0 {
                    gv = gv.clamp(decay_min, 0.0);
                }
                gr[hi] = gv;
            }
        }
    }
}

fn run_conv1d_silu(conv_hist: &mut [f32], qkv: &[f32], w: &[f32], ch: usize, n: usize, out: &mut [f32]) {
    let hp = SyncPtr::new(conv_hist);
    let op = SyncPtr::new(out);
    const CHUNK: usize = 256;
    each(ch.div_ceil(CHUNK), &|ci| {
        let c0 = ci * CHUNK;
        let c1 = (c0 + CHUNK).min(ch);
        #[cfg(target_arch = "aarch64")]
        if (c1 - c0).is_multiple_of(4) {
            use core::arch::aarch64::*;
            let mut c = c0;
            while c < c1 {
                // SAFETY: each 4-channel group `c..c+4` is disjoint across chunks and within `ch`.
                unsafe {
                    let mut h0 = vld1q_f32(hp.at(c));
                    let mut h1 = vld1q_f32(hp.at(ch + c));
                    let mut h2 = vld1q_f32(hp.at(2 * ch + c));
                    let w0 = vld1q_f32([w[c * 4], w[(c + 1) * 4], w[(c + 2) * 4], w[(c + 3) * 4]].as_ptr());
                    let w1 = vld1q_f32([w[c * 4 + 1], w[(c + 1) * 4 + 1], w[(c + 2) * 4 + 1], w[(c + 3) * 4 + 1]].as_ptr());
                    let w2 = vld1q_f32([w[c * 4 + 2], w[(c + 1) * 4 + 2], w[(c + 2) * 4 + 2], w[(c + 3) * 4 + 2]].as_ptr());
                    let w3 = vld1q_f32([w[c * 4 + 3], w[(c + 1) * 4 + 3], w[(c + 2) * 4 + 3], w[(c + 3) * 4 + 3]].as_ptr());
                    let qp = qkv.as_ptr();
                    for t in 0..n {
                        let x = vld1q_f32(qp.add(t * ch + c));
                        let y = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(h0, w0), h1, w1), h2, w2), x, w3);
                        vst1q_f32(op.at(t * ch + c), vsiluq_f32(y));
                        h0 = h1;
                        h1 = h2;
                        h2 = x;
                    }
                    vst1q_f32(hp.at(c), h0);
                    vst1q_f32(hp.at(ch + c), h1);
                    vst1q_f32(hp.at(2 * ch + c), h2);
                }
                c += 4;
            }
            return;
        }
        for c in c0..c1 {
            // SAFETY: each channel `c` owns its disjoint indices across `conv_hist` and `out`.
            let (mut h0, mut h1, mut h2) = unsafe { (*hp.at(c), *hp.at(ch + c), *hp.at(2 * ch + c)) };
            let (w0, w1, w2, w3) = (w[c * 4], w[c * 4 + 1], w[c * 4 + 2], w[c * 4 + 3]);
            for t in 0..n {
                let x = qkv[t * ch + c];
                let y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
                unsafe { *op.at(t * ch + c) = silu(y) };
                h0 = h1;
                h1 = h2;
                h2 = x;
            }
            unsafe {
                *hp.at(c) = h0;
                *hp.at(ch + c) = h1;
                *hp.at(2 * ch + c) = h2;
            }
        }
    });
}

/// Runs rank-3 Householder GDP recurrence over `n` tokens across all `ng` heads in parallel.
/// If `base_ssm` is `Some`, snapshots each head's L1-hot 32 KiB state in parallel right before token 0.
#[allow(clippy::too_many_arguments)]
fn run_gdp_rec(
    ssm: &mut [f32],
    base_ssm: Option<&mut [f32]>,
    mixed: &mut [f32],
    beta: &[f32],
    g_val: &[f32],
    ng: usize,
    d: usize,
    v: usize,
    r: usize,
    ch: usize,
    n: usize,
    q_scale: f32,
    out: &mut [f32],
) {
    let d_q = ng * d;
    let d_k = ng * d * r;
    let state_stride = v * d;
    let sp = SyncPtr::new(ssm);
    let bp = base_ssm.map(SyncPtr::new);
    let mp = SyncPtr::new(mixed);
    let op = SyncPtr::new(out);
    // When sharded `ng == 12` on an 8-core CPU during prefill (`n >= 16`), 12 heads run as 8+4 (33% cores idle!).
    // Split each head's 64 independent state rows into 2x32-row halves (24 balanced tasks = 3 exact 8-core waves, 16 KiB L1d!).
    if ng == 12 && v == 64 && d == 128 && n >= 16 && !crate::pool::in_job() {
        each(ng, &|hi| {
            if let Some(ref b) = bp {
                let st = unsafe { sp.slice(hi * state_stride, state_stride) };
                let bst = unsafe { b.slice(hi * state_stride, state_stride) };
                bst.copy_from_slice(st);
            }
            for t in 0..n {
                let base = t * ch;
                // SAFETY: each head `hi` owns disjoint q/k slices across tokens.
                l2_norm_inplace(unsafe { mp.slice(base + hi * d, d) }, 1e-6);
                l2_norm_inplace(unsafe { mp.slice(base + d_q + hi * d, d) }, 1e-6);
                l2_norm_inplace(unsafe { mp.slice(base + d_q + (ng + hi) * d, d) }, 1e-6);
                l2_norm_inplace(unsafe { mp.slice(base + d_q + (2 * ng + hi) * d, d) }, 1e-6);
            }
        });
        let mixed_ro: &[f32] = mixed;
        each(ng * 2, &|ti| {
            let hi = ti / 2;
            let half = ti % 2;
            let r0 = half * 32;
            // SAFETY: each `(hi, half)` owns disjoint 32-row half of `ssm` and disjoint 32-elem half of `out`.
            let st_half = unsafe { sp.slice(hi * state_stride + r0 * d, 32 * d) };
            for t in 0..n {
                let base = t * ch;
                let q = &mixed_ro[base + hi * d..base + (hi + 1) * d];
                let k0 = &mixed_ro[base + d_q + hi * d..base + d_q + (hi + 1) * d];
                let k1 = &mixed_ro[base + d_q + (ng + hi) * d..base + d_q + (ng + hi + 1) * d];
                let k2 = &mixed_ro[base + d_q + (2 * ng + hi) * d..base + d_q + (2 * ng + hi + 1) * d];
                let v0 = &mixed_ro[base + d_q + d_k + hi * v + r0..base + d_q + d_k + hi * v + r0 + 32];
                let v1 = &mixed_ro[base + d_q + d_k + (ng + hi) * v + r0..base + d_q + d_k + (ng + hi) * v + r0 + 32];
                let v2 = &mixed_ro[base + d_q + d_k + (2 * ng + hi) * v + r0..base + d_q + d_k + (2 * ng + hi) * v + r0 + 32];
                let alpha = g_val[t * ng + hi].exp();
                let b0 = beta[t * ng * r + hi];
                let b1 = beta[t * ng * r + ng + hi];
                let b2 = beta[t * ng * r + 2 * ng + hi];
                let dst = unsafe { op.slice(t * ng * v + hi * v + r0, 32) };
                gdp_head_step(st_half, q, [k0, k1, k2], [v0, v1, v2], alpha, [b0, b1, b2], q_scale, dst, 32, d);
            }
        });
        return;
    }
    each(ng, &|hi| {
        // SAFETY: each head `hi` owns disjoint state `hi*state_stride..`, disjoint q/k slices in `mixed`, and disjoint output head `hi`.
        let st = unsafe { sp.slice(hi * state_stride, state_stride) };
        if let Some(ref b) = bp {
            // SAFETY: disjoint `hi*state_stride..` in `base_ssm`.
            let bst = unsafe { b.slice(hi * state_stride, state_stride) };
            bst.copy_from_slice(st);
        }
        for t in 0..n {
            let base = t * ch;
            // L2-norm q[hi] and k[p, hi] in place
            let q = unsafe { mp.slice(base + hi * d, d) };
            l2_norm_inplace(q, 1e-6);
            let k0 = unsafe { mp.slice(base + d_q + hi * d, d) };
            let k1 = unsafe { mp.slice(base + d_q + (ng + hi) * d, d) };
            let k2 = unsafe { mp.slice(base + d_q + (2 * ng + hi) * d, d) };
            l2_norm_inplace(k0, 1e-6);
            l2_norm_inplace(k1, 1e-6);
            l2_norm_inplace(k2, 1e-6);
            let v0 = unsafe { mp.slice(base + d_q + d_k + hi * v, v) };
            let v1 = unsafe { mp.slice(base + d_q + d_k + (ng + hi) * v, v) };
            let v2 = unsafe { mp.slice(base + d_q + d_k + (2 * ng + hi) * v, v) };
            let alpha = g_val[t * ng + hi].exp();
            let b0 = beta[t * ng * r + hi];
            let b1 = beta[t * ng * r + ng + hi];
            let b2 = beta[t * ng * r + 2 * ng + hi];
            let dst = unsafe { op.slice(t * ng * v + hi * v, v) };
            gdp_head_step(st, q, [k0, k1, k2], [v0, v1, v2], alpha, [b0, b1, b2], q_scale, dst, v, d);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdp_neon_matches_scalar() {
        let (v, d) = (64usize, 128usize);
        let mut s_neon: Vec<f32> = (0..v * d).map(|i| ((i * 17 + 3) % 97) as f32 * 0.01 - 0.5).collect();
        let mut s_ref = s_neon.clone();
        let q: Vec<f32> = (0..d).map(|i| (i as f32 * 0.03).sin()).collect();
        let k0: Vec<f32> = (0..d).map(|i| (i as f32 * 0.05).cos() * 0.1).collect();
        let k1: Vec<f32> = (0..d).map(|i| (i as f32 * 0.07).sin() * 0.1).collect();
        let k2: Vec<f32> = (0..d).map(|i| (i as f32 * 0.11).cos() * 0.1).collect();
        let v0: Vec<f32> = (0..v).map(|i| i as f32 * 0.02 - 0.5).collect();
        let v1: Vec<f32> = (0..v).map(|i| i as f32 * -0.015 + 0.3).collect();
        let v2: Vec<f32> = (0..v).map(|i| (i as f32 * 0.2).sin()).collect();
        let (alpha, betas, q_scale) = (0.87f32, [0.35f32, 0.52, 0.71], 1.0 / (d as f32).sqrt());
        let mut o_neon = vec![0.0f32; v];
        let mut o_ref = vec![0.0f32; v];
        gdp_head_step(&mut s_neon, &q, [&k0, &k1, &k2], [&v0, &v1, &v2], alpha, betas, q_scale, &mut o_neon, v, d);
        // Scalar reference
        for x in s_ref.iter_mut() {
            *x *= alpha;
        }
        for (kp, (vp, &b)) in [&k0, &k1, &k2].into_iter().zip([&v0, &v1, &v2].into_iter().zip(&betas)) {
            for r in 0..v {
                let row = &mut s_ref[r * d..(r + 1) * d];
                let pred: f32 = row.iter().zip(kp.iter()).map(|(a, b)| a * b).sum();
                let delta = (vp[r] - pred) * b;
                for c in 0..d {
                    row[c] += delta * kp[c];
                }
            }
        }
        for r in 0..v {
            let dot: f32 = s_ref[r * d..(r + 1) * d].iter().zip(q.iter()).map(|(a, b)| a * b).sum();
            o_ref[r] = dot * q_scale;
        }
        for i in 0..v {
            assert!((o_neon[i] - o_ref[i]).abs() < 1e-4, "out[{i}]: {} vs {}", o_neon[i], o_ref[i]);
        }
        for i in 0..v * d {
            assert!((s_neon[i] - s_ref[i]).abs() < 1e-4, "state[{i}]: {} vs {}", s_neon[i], s_ref[i]);
        }
    }

    #[test]
    fn clamped_relu2_exact() {
        let mut x = [-3.0f32, 0.0, 1.0, 16.0, 100.0, 0.25, 4.5, 12.0, 300.0, -0.001, 8.0, 64.0];
        let orig = x;
        clamped_relu2_inplace(&mut x, 16.0);
        for (i, (&a, &got)) in orig.iter().zip(x.iter()).enumerate() {
            let exp = if a <= 0.0 { 0.0 } else { (16.0f32 * (a / 16.0).tanh()).powi(2) };
            assert!((got - exp).abs() <= 1e-2 + exp * 1e-4, "idx {i} a={a}: got={got} exp={exp}");
        }
    }

    #[test]
    fn gdp_half_head_split_matches_full() {
        let _g = crate::pool::one_caller();
        let (ng, d, v, r, n) = (12usize, 128usize, 64usize, 3usize, 18usize);
        let ch = ng * (d + d * r + v * r);
        let q_scale = 1.0f32 / (d as f32).sqrt();
        let mut s_full: Vec<f32> = (0..ng * v * d).map(|i| ((i * 31 + 7) % 101) as f32 * 0.01 - 0.5).collect();
        let mut s_split = s_full.clone();
        let mut m_full: Vec<f32> = (0..n * ch).map(|i| ((i * 19 + 5) % 89) as f32 * 0.02 - 0.8).collect();
        let mut m_split = m_full.clone();
        let beta: Vec<f32> = (0..n * ng * r).map(|i| 0.2 + ((i * 13) % 50) as f32 * 0.01).collect();
        let g_val: Vec<f32> = (0..n * ng).map(|i| -0.05 - ((i * 7) % 20) as f32 * 0.02).collect();
        let mut o_split = vec![0.0f32; n * ng * v];
        run_gdp_rec(&mut s_split, None, &mut m_split, &beta, &g_val, ng, d, v, r, ch, n, q_scale, &mut o_split);
        // Full 64-row reference loop
        let mut o_full = vec![0.0f32; n * ng * v];
        let (d_q, d_k) = (ng * d, ng * d * r);
        for hi in 0..ng {
            let st = &mut s_full[hi * v * d..(hi + 1) * v * d];
            for t in 0..n {
                let base = t * ch;
                l2_norm_inplace(&mut m_full[base + hi * d..base + (hi + 1) * d], 1e-6);
                l2_norm_inplace(&mut m_full[base + d_q + hi * d..base + d_q + (hi + 1) * d], 1e-6);
                l2_norm_inplace(&mut m_full[base + d_q + (ng + hi) * d..base + d_q + (ng + hi + 1) * d], 1e-6);
                l2_norm_inplace(&mut m_full[base + d_q + (2 * ng + hi) * d..base + d_q + (2 * ng + hi + 1) * d], 1e-6);
                let q = &m_full[base + hi * d..base + (hi + 1) * d];
                let k0 = &m_full[base + d_q + hi * d..base + d_q + (hi + 1) * d];
                let k1 = &m_full[base + d_q + (ng + hi) * d..base + d_q + (ng + hi + 1) * d];
                let k2 = &m_full[base + d_q + (2 * ng + hi) * d..base + d_q + (2 * ng + hi + 1) * d];
                let v0 = &m_full[base + d_q + d_k + hi * v..base + d_q + d_k + (hi + 1) * v];
                let v1 = &m_full[base + d_q + d_k + (ng + hi) * v..base + d_q + d_k + (ng + hi + 1) * v];
                let v2 = &m_full[base + d_q + d_k + (2 * ng + hi) * v..base + d_q + d_k + (2 * ng + hi + 1) * v];
                let alpha = g_val[t * ng + hi].exp();
                let betas = [beta[t * ng * r + hi], beta[t * ng * r + ng + hi], beta[t * ng * r + 2 * ng + hi]];
                gdp_head_step(st, q, [k0, k1, k2], [v0, v1, v2], alpha, betas, q_scale, &mut o_full[t * ng * v + hi * v..t * ng * v + (hi + 1) * v], v, d);
            }
        }
        let max_o = o_split.iter().zip(&o_full).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_s = s_split.iter().zip(&s_full).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_o == 0.0 && max_s == 0.0, "half-head split diverged: max_o={max_o} max_s={max_s}");
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn indexer_neon_matches_scalar() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return;
        }
        let qi8: Vec<i8> = (0..4 * 128).map(|i| (((i * 17 + 3) % 239) as i32 - 119) as i8).collect();
        let qs = [0.02f32, 0.03, 0.015, 0.04];
        let wr = [0.7f32, -0.5, 1.2, -0.25];
        let ws = [qs[0] * wr[0], qs[1] * wr[1], qs[2] * wr[2], qs[3] * wr[3]];
        for avail in [17usize, 37, 64] {
            let idx_k: Vec<i8> = (0..avail * 128).map(|i| (((i * 29 + 11) % 251) as i32 - 125) as i8).collect();
            let idx_ks: Vec<f32> = (0..avail).map(|i| 0.01 + (i as f32) * 0.003).collect();
            let mut got = Vec::with_capacity(avail);
            unsafe { score_indexer_4x128_neon(&idx_k, &idx_ks, &qi8, ws, avail, &mut got) };
            assert_eq!(got.len(), avail);
            for j in 0..avail {
                let mut dots = [0i32; 4];
                ix8_dots(&idx_k[j * 128..(j + 1) * 128], &qi8, 128, &mut dots);
                let mut sc = 0.0f32;
                for hi in 0..4 {
                    let qk = dots[hi] as f32 * qs[hi] * idx_ks[j];
                    if qk > 0.0 {
                        sc += qk * wr[hi];
                    }
                }
                assert!((got[j].0 - sc).abs() < 1e-4 && got[j].1 == j, "avail={avail} j={j}: got={:?} exp={sc}", got[j]);
            }
        }
    }

    #[test]
    fn dense_quantizers_roundtrip() {
        let n = 512usize;
        let src: Vec<f32> = (0..n).map(|i| (i as f32 * 0.137).sin() * 0.7 + (i as f32 * 0.043).cos() * 0.3).collect();
        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb.sqrt())
        };
        let mut buf4 = vec![0u8; (n / 32) * 18];
        let mut out = vec![0.0f32; n];
        quantize_row_q4_0(&src, &mut buf4);
        kops::dequantize(2, &buf4, &mut out);
        assert!(cos(&src, &out) > 0.996, "q4_0 cos={}", cos(&src, &out));

        let mut buf5 = vec![0u8; (n / 32) * 22];
        quantize_row_q5_0(&src, &mut buf5);
        kops::dequantize(6, &buf5, &mut out);
        assert!(cos(&src, &out) > 0.9993, "q5_0 cos={}", cos(&src, &out));

        let mut buf8 = vec![0u8; (n / 32) * 34];
        quantize_row_q8_0(&src, &mut buf8);
        kops::dequantize(8, &buf8, &mut out);
        assert!(cos(&src, &out) > 0.99998, "q8_0 cos={}", cos(&src, &out));

        let mut buf6k = vec![0u8; (n / 256) * 210];
        quantize_row_q6_k(&src, &mut buf6k);
        kops::dequantize(14, &buf6k, &mut out);
        assert!(cos(&src, &out) > 0.99985, "q6_k cos={}", cos(&src, &out));

        let mut buf4k = vec![0u8; (n / 256) * 144];
        quantize_row_q4_k(&src, &mut buf4k);
        kops::dequantize(12, &buf4k, &mut out);
        assert!(cos(&src, &out) > 0.9985, "q4_k cos={}", cos(&src, &out));

        let mut buf5k = vec![0u8; (n / 256) * 176];
        quantize_row_q5_k(&src, &mut buf5k);
        kops::dequantize(13, &buf5k, &mut out);
        assert!(cos(&src, &out) > 0.9996, "q5_k cos={}", cos(&src, &out));
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn promoted_expert_q4k_and_q4x4_match_ref() {
        let (rows, cols) = (256usize, 768usize);
        let nb = cols / 256;
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32 * 0.073).sin() * 0.6 + (i as f32 * 0.019).cos() * 0.4) * 0.25)
            .collect();
        let nv = 4usize;
        let x_f32: Vec<f32> = (0..nv * cols)
            .map(|i| (i as f32 * 0.111).sin() * 0.8 - (i as f32 * 0.037).cos() * 0.3)
            .collect();
        let mut ref_y = vec![0.0f32; nv * rows];
        for v in 0..nv {
            for r in 0..rows {
                let mut s = 0.0f64;
                for c in 0..cols {
                    s += (w_f32[r * cols + c] as f64) * (x_f32[v * cols + c] as f64);
                }
                ref_y[v * rows + r] = s as f32;
            }
        }
        let cos = |a: &[f32], b: &[f32]| -> f64 {
            let (mut dot, mut na, mut nb2) = (0.0f64, 0.0f64, 0.0f64);
            for (&x, &y) in a.iter().zip(b.iter()) {
                dot += (x as f64) * (y as f64);
                na += (x as f64) * (x as f64);
                nb2 += (y as f64) * (y as f64);
            }
            dot / (na.sqrt() * nb2.sqrt())
        };
        // Quantize Q4_K + q45k_lay4 streaming layout
        let rb_4k = nb * 144;
        let quad_4k = nb * kernels::neon::q45k_lay_bytes(false);
        let mut lay_4k = vec![0u8; (rows / 4) * quad_4k];
        let mut tmp4k = vec![0u8; 4 * rb_4k];
        for qi in 0..rows / 4 {
            for r in 0..4 {
                quantize_row_q4_k(&w_f32[(qi * 4 + r) * cols..(qi * 4 + r + 1) * cols], &mut tmp4k[r * rb_4k..(r + 1) * rb_4k]);
            }
            kernels::neon::q45k_lay4(false, &tmp4k, rb_4k, nb, &mut lay_4k[qi * quad_4k..(qi + 1) * quad_4k]);
        }
        // Quantize Q4_0 + q4_0_repack4 streaming layout
        let rb_40 = nb * 8 * 18;
        let quad_40 = nb * 8 * kernels::neon::Q4X4_GROUP;
        let mut lay_40 = vec![0u8; (rows / 4) * quad_40];
        let mut tmp40 = vec![0u8; 4 * rb_40];
        for qi in 0..rows / 4 {
            for r in 0..4 {
                quantize_row_q4_0(&w_f32[(qi * 4 + r) * cols..(qi * 4 + r + 1) * cols], &mut tmp40[r * rb_40..(r + 1) * rb_40]);
            }
            kernels::neon::q4_0_repack4(&tmp40, rb_40, nb, &mut lay_40[qi * quad_40..(qi + 1) * quad_40]);
        }
        let mut xq = Q8::new(nv * nb);
        for v in 0..nv {
            kops::q8k_quantize(&x_f32[v * cols..(v + 1) * cols], xq.sub_mut(v * nb..(v + 1) * nb));
        }
        // Test nv=1, nv=3, and (when FEAT_I8MM present) nv=4 SMMLA for Q4KLay
        let mut y1 = vec![0.0f32; rows];
        let mut y3 = vec![0.0f32; 3 * rows];
        let mut y4 = vec![0.0f32; 4 * rows];
        unsafe {
            kernels::neon::q45k_lay_matmul(false, &lay_4k, rows, &xq.k[..nb], 1, y1.as_mut_ptr(), rows);
            kernels::neon::q45k_lay_matmul(false, &lay_4k, rows, &xq.k[..3 * nb], 3, y3.as_mut_ptr(), rows);
        }
        assert!(cos(&y1, &ref_y[..rows]) > 0.998, "q4k_lay nv=1 cos={}", cos(&y1, &ref_y[..rows]));
        assert!(cos(&y3, &ref_y[..3 * rows]) > 0.998, "q4k_lay nv=3 cos={}", cos(&y3, &ref_y[..3 * rows]));
        if has_i8mm() {
            let mut pkk = vec![kernels::neon::PackedK::default(); kernels::neon::pack_k_len(4, nb)];
            kernels::neon::pack_k(&xq.k, 4, &mut pkk);
            unsafe {
                kernels::neon::gemm_q45k_lay(false, &lay_4k, rows, &pkk, 4, nb, y4.as_mut_ptr(), rows);
            }
            assert!(cos(&y4, &ref_y) > 0.998, "q4k_lay nv=4 SMMLA cos={}", cos(&y4, &ref_y));
            assert!(cos(&y1, &y4[..rows]) > 0.999999, "q4k_lay nv=1 vs nv=4 mismatch");
        }

        // Test nv=1, nv=3, and (when FEAT_I8MM present) nv=4 SMMLA for Q4X4
        unsafe {
            kernels::neon::q4x4_matmul(&lay_40, rows, &xq.g[..nb], 1, y1.as_mut_ptr(), rows);
            kernels::neon::q4x4_matmul(&lay_40, rows, &xq.g[..3 * nb], 3, y3.as_mut_ptr(), rows);
        }
        assert!(cos(&y1, &ref_y[..rows]) > 0.995, "q4x4 nv=1 cos={}", cos(&y1, &ref_y[..rows]));
        assert!(cos(&y3, &ref_y[..3 * rows]) > 0.995, "q4x4 nv=3 cos={}", cos(&y3, &ref_y[..3 * rows]));
        if has_i8mm() {
            let mut pk = vec![kernels::neon::Packed::default(); kernels::neon::pack_len(4, nb)];
            kernels::neon::mmla_pack(&xq.g, 4, &mut pk);
            unsafe {
                kernels::neon::gemm_q4x4(&lay_40, rows, &pk, 4, nb, y4.as_mut_ptr(), rows);
            }
            assert!(cos(&y4, &ref_y) > 0.995, "q4x4 nv=4 SMMLA cos={}", cos(&y4, &ref_y));
            assert!(cos(&y1, &y4[..rows]) > 0.999999, "q4x4 nv=1 vs nv=4 mismatch");
        }
    }

    #[test]
    fn lm_head_2s_exact_matches_full_argmax() {
        let _g = crate::pool::one_caller();
        let (rows, dm, rank) = (1024usize, 512usize, 256usize);
        let rb = (dm / 256) * 144;
        let mut data = vec![0u8; rows * rb];
        // Build a structured + noisy matrix (`W`) quantized as Q4_K
        for r in 0..rows {
            let mut row = vec![0.0f32; dm];
            for c in 0..dm {
                let low = ((r as f32 * 0.017 + (c % 32) as f32 * 0.13).sin()) * 0.6;
                let hi = (((r * 31 + c * 17) % 97) as f32 / 97.0 - 0.5) * 0.15;
                row[c] = low + hi;
            }
            quantize_row_q4_k(&row, &mut data[r * rb..(r + 1) * rb]);
        }
        let head = OwnedMat { ty: 12, rows, cols: dm, data };
        let mut h2s = LmHead2S::build(&head, rank, None).expect("build LmHead2S");
        for q in 0..12usize {
            let mut x = vec![0.0f32; dm];
            for c in 0..dm {
                x[c] = ((q as f32 * 0.71 + (c % 32) as f32 * 0.13).sin()) * 1.1
                    + (((q * 19 + c * 7) % 53) as f32 / 53.0 - 0.5) * 0.25;
            }
            let mut full_lg = vec![0.0f32; rows];
            mm_group_cpu(&mut [(head.as_mat(), &mut full_lg)], &x, dm, 1);
            let want = crate::ops::argmax(&full_lg) as u32;
            let ((got, got_v), _nxp, _fb) = h2s.eval_local_row(&x, &head, 0, None);
            assert_eq!(got, want, "q={q}: got={got} ({got_v}) vs want={want} ({})", full_lg[want as usize]);
        }
        let s = h2s.summary_and_reset().unwrap();
        assert!(s.contains("calls=12"), "unexpected summary: {s}");
    }

    #[test]
    fn mqa_and_state_bytes_roundtrip_and_corrupt_rejection() {
        let (npos, hd, idim, dm, n_tok) = (16usize, 8usize, 4usize, 4usize, 5usize);
        let rec: Vec<f32> = (0..12).map(|i| (i as f32 + 1.0) * 0.25).collect();
        let mut mqa_src = vec![Some(MqaState::new(npos, hd, idim, KvFmt::I8))];
        let mut mtp_src = MqaState::new(npos, hd, idim, KvFmt::I8);
        for p in 0..n_tok {
            let k: Vec<f32> = (0..hd).map(|j| ((p * hd + j) as f32) * 0.1).collect();
            let v: Vec<f32> = (0..hd).map(|j| -((p * hd + j) as f32) * 0.05).collect();
            let ik: Vec<f32> = (0..idim).map(|j| (p + j + 1) as f32 * 0.2).collect();
            let ms = mqa_src[0].as_mut().unwrap();
            ms.kv.put_row(0, p, hd, &k, &v);
            ms.put_idx_k(p, &ik);
            if p + 1 < n_tok {
                mtp_src.kv.put_row(0, p, hd, &k, &v);
                mtp_src.put_idx_k(p, &ik);
            }
        }
        let h_tail = vec![1.5f32, -2.0, 0.25, 3.75];
        let blob = encode_state_blob(hd, idim, dm, n_tok, &rec, &mqa_src, Some(&mtp_src), Some(&h_tail));

        // Corrupt/truncated/wrong-npos blobs MUST fail parse BEFORE touching target state.
        let mut mqa_dst = vec![Some(MqaState::new(npos, hd, idim, KvFmt::I8))];
        let mut mtp_dst = MqaState::new(npos, hd, idim, KvFmt::I8);
        let trunc = &blob[..blob.len() - 3];
        assert!(parse_state_blob(trunc, n_tok, hd, idim, dm, rec.len(), &mqa_dst, Some(&mtp_dst)).is_err());
        assert!(parse_state_blob(&blob, n_tok + 1, hd, idim, dm, rec.len(), &mqa_dst, Some(&mtp_dst)).is_err());
        let mut bad_magic = blob.clone();
        bad_magic[0] ^= 0xFF;
        assert!(parse_state_blob(&bad_magic, n_tok, hd, idim, dm, rec.len(), &mqa_dst, Some(&mtp_dst)).is_err());
        assert_eq!(mqa_dst[0].as_ref().unwrap().idx_ks[0], 0.0);

        // Valid restore roundtrips identically and clears gpu_lo / q8.hi.
        mqa_dst[0].as_mut().unwrap().kv.gpu_lo = 99;
        let parsed = parse_state_blob(&blob, n_tok, hd, idim, dm, rec.len(), &mqa_dst, Some(&mtp_dst)).unwrap();
        restore_mqa_slice(mqa_dst[0].as_mut().unwrap(), hd, n_tok, &parsed.mqa_slices[0]).unwrap();
        restore_mqa_slice(&mut mtp_dst, hd, n_tok - 1, parsed.mtp_slice.as_ref().unwrap()).unwrap();
        assert_eq!(mqa_dst[0].as_ref().unwrap().kv.gpu_lo, 0);
        assert_eq!(
            mqa_dst[0].as_ref().unwrap().idx_ks[..n_tok],
            mqa_src[0].as_ref().unwrap().idx_ks[..n_tok]
        );
        assert_eq!(mtp_dst.idx_k[..(n_tok - 1) * idim], mtp_src.idx_k[..(n_tok - 1) * idim]);
        assert_eq!(
            parsed.last_h.unwrap().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<f32>>(),
            h_tail
        );
    }
}
