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

#[path = "three_stage.rs"]
mod three_stage;

/// Maximum tokens per forward block.
pub const BLOCK_MAX: usize = 4096;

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
pub static NPU_HOT_TOKS: AtomicU64 = AtomicU64::new(0);
pub static MOE_TOTAL_TOKS: AtomicU64 = AtomicU64::new(0);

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
        #[inline(always)]
        unsafe fn relu2_vec4(
            x: float32x4_t,
            pos: uint32x4_t,
            vzero: float32x4_t,
            vone: float32x4_t,
            vlim: float32x4_t,
            vinv: float32x4_t,
            vmax_u: float32x4_t,
            vm2: float32x4_t,
        ) -> float32x4_t {
            unsafe {
                let u = vminq_f32(vmaxq_f32(vmulq_f32(x, vinv), vzero), vmax_u);
                let e = vexpq_f32_fast(vmulq_f32(u, vm2));
                let den = vaddq_f32(vone, e);
                // 2-step pipelined Newton-Raphson reciprocal (< 1 ULP in F32, avoids 14-cycle blocking FDIV!).
                let r0 = vrecpeq_f32(den);
                let r1 = vmulq_f32(r0, vrecpsq_f32(den, r0));
                let r2 = vmulq_f32(r1, vrecpsq_f32(den, r1));
                let th = vmulq_f32(vsubq_f32(vone, e), r2);
                let t = vmulq_f32(vlim, th);
                vbslq_f32(pos, vmulq_f32(t, t), vzero)
            }
        }
        while i + 16 <= n {
            let x0 = vld1q_f32(p.add(i));
            let x1 = vld1q_f32(p.add(i + 4));
            let x2 = vld1q_f32(p.add(i + 8));
            let x3 = vld1q_f32(p.add(i + 12));
            let p0 = vcgtq_f32(x0, vzero);
            let p1 = vcgtq_f32(x1, vzero);
            let p2 = vcgtq_f32(x2, vzero);
            let p3 = vcgtq_f32(x3, vzero);
            if vmaxvq_u32(vorrq_u32(vorrq_u32(p0, p1), vorrq_u32(p2, p3))) == 0 {
                vst1q_f32(p.add(i), vzero);
                vst1q_f32(p.add(i + 4), vzero);
                vst1q_f32(p.add(i + 8), vzero);
                vst1q_f32(p.add(i + 12), vzero);
            } else {
                vst1q_f32(p.add(i), if vmaxvq_u32(p0) == 0 { vzero } else { relu2_vec4(x0, p0, vzero, vone, vlim, vinv, vmax_u, vm2) });
                vst1q_f32(p.add(i + 4), if vmaxvq_u32(p1) == 0 { vzero } else { relu2_vec4(x1, p1, vzero, vone, vlim, vinv, vmax_u, vm2) });
                vst1q_f32(p.add(i + 8), if vmaxvq_u32(p2) == 0 { vzero } else { relu2_vec4(x2, p2, vzero, vone, vlim, vinv, vmax_u, vm2) });
                vst1q_f32(p.add(i + 12), if vmaxvq_u32(p3) == 0 { vzero } else { relu2_vec4(x3, p3, vzero, vone, vlim, vinv, vmax_u, vm2) });
            }
            i += 16;
        }
        while i + 4 <= n {
            let x = vld1q_f32(p.add(i));
            let pos = vcgtq_f32(x, vzero);
            vst1q_f32(p.add(i), if vmaxvq_u32(pos) == 0 { vzero } else { relu2_vec4(x, pos, vzero, vone, vlim, vinv, vmax_u, vm2) });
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
    #[cfg(target_arch = "aarch64")]
    if n >= 16 && n.is_multiple_of(8) {
        use core::arch::aarch64::*;
        // SAFETY: baseline NEON; `n % 8 == 0` and all slices have length >= `n`.
        unsafe {
            let xp = x.as_ptr();
            let wp = w.as_ptr();
            let bp = b.as_ptr();
            let op = out.as_mut_ptr();
            let (mut s0, mut s1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut i = 0usize;
            while i < n {
                s0 = vaddq_f32(s0, vld1q_f32(xp.add(i)));
                s1 = vaddq_f32(s1, vld1q_f32(xp.add(i + 4)));
                i += 8;
            }
            let mean = vaddvq_f32(vaddq_f32(s0, s1)) / (n as f32);
            let vmean = vdupq_n_f32(mean);
            let (mut v0, mut v1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            let mut i = 0usize;
            while i < n {
                let d0 = vsubq_f32(vld1q_f32(xp.add(i)), vmean);
                let d1 = vsubq_f32(vld1q_f32(xp.add(i + 4)), vmean);
                v0 = vfmaq_f32(v0, d0, d0);
                v1 = vfmaq_f32(v1, d1, d1);
                i += 8;
            }
            let var = vaddvq_f32(vaddq_f32(v0, v1)) / (n as f32);
            let vinv = vdupq_n_f32(1.0f32 / (var + eps).sqrt());
            let mut i = 0usize;
            while i < n {
                let d0 = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i)), vmean), vinv);
                let d1 = vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i + 4)), vmean), vinv);
                vst1q_f32(op.add(i), vfmaq_f32(vld1q_f32(bp.add(i)), d0, vld1q_f32(wp.add(i))));
                vst1q_f32(op.add(i + 4), vfmaq_f32(vld1q_f32(bp.add(i + 4)), d1, vld1q_f32(wp.add(i + 4))));
                i += 8;
            }
        }
        return;
    }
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

/// Multi-query (`1..=8` queries) single-sweep `FEAT_DotProd` Lightning Indexer scorer over key range `j_start..j_end`.
/// Streams each 128-byte `idx_k[j]` row ONCE from cache/DRAM into NEON registers and scores all active queries against it,
/// cutting `idx_k` memory traffic up to `8x` while producing `0-ULP` bit-identical scores to `score_indexer_4x128_neon`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_indexer_multi_4x128_neon(
    idx_k: &[i8],
    idx_ks: &[f32],
    qi8_all: &[[i8; 512]],
    ws_all: &[[f32; 4]],
    avails: &[usize],
    j_start: usize,
    j_end: usize,
    scores_out: &mut [Vec<(f32, usize)>],
) {
    use core::arch::aarch64::*;
    let nq = qi8_all.len();
    debug_assert!(nq >= 1 && nq <= 8 && ws_all.len() == nq && avails.len() == nq && scores_out.len() == nq);
    // SAFETY: `dotprod` enabled; caller verified `idx_k.len() >= j_end * 128` and `idx_ks.len() >= j_end`.
    unsafe {
        let vzero = vdupq_n_s32(0);
        let kp = idx_k.as_ptr();
        let ks_p = idx_ks.as_ptr();
        let mut vws = [vdupq_n_f32(0.0); 8];
        for q in 0..nq {
            vws[q] = vld1q_f32(ws_all[q].as_ptr());
        }
        let mut j = j_start;
        while j + 2 <= j_end {
            let kja = kp.add(j * 128);
            let kjb = kja.add(128);
            let ksa = *ks_p.add(j);
            let ksb = *ks_p.add(j + 1);
            let kva = [
                [vld1q_s8(kja), vld1q_s8(kja.add(16))],
                [vld1q_s8(kja.add(32)), vld1q_s8(kja.add(48))],
                [vld1q_s8(kja.add(64)), vld1q_s8(kja.add(80))],
                [vld1q_s8(kja.add(96)), vld1q_s8(kja.add(112))],
            ];
            let kvb = [
                [vld1q_s8(kjb), vld1q_s8(kjb.add(16))],
                [vld1q_s8(kjb.add(32)), vld1q_s8(kjb.add(48))],
                [vld1q_s8(kjb.add(64)), vld1q_s8(kjb.add(80))],
                [vld1q_s8(kjb.add(96)), vld1q_s8(kjb.add(112))],
            ];
            for q in 0..nq {
                let av = avails[q];
                if j >= av {
                    continue;
                }
                let q0 = qi8_all[q].as_ptr();
                let q1 = q0.add(128);
                let q2 = q0.add(256);
                let q3 = q0.add(384);
                if j + 1 < av {
                    let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                    let (mut t0, mut t1, mut t2, mut t3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                    for blk in 0..4 {
                        let c = blk * 32;
                        let [ka0, ka1] = kva[blk];
                        let [kb0, kb1] = kvb[blk];
                        let (q0a, q0b) = (vld1q_s8(q0.add(c)), vld1q_s8(q0.add(c + 16)));
                        s0 = vdotq_s32(vdotq_s32(s0, ka0, q0a), ka1, q0b);
                        t0 = vdotq_s32(vdotq_s32(t0, kb0, q0a), kb1, q0b);
                        let (q1a, q1b) = (vld1q_s8(q1.add(c)), vld1q_s8(q1.add(c + 16)));
                        s1 = vdotq_s32(vdotq_s32(s1, ka0, q1a), ka1, q1b);
                        t1 = vdotq_s32(vdotq_s32(t1, kb0, q1a), kb1, q1b);
                        let (q2a, q2b) = (vld1q_s8(q2.add(c)), vld1q_s8(q2.add(c + 16)));
                        s2 = vdotq_s32(vdotq_s32(s2, ka0, q2a), ka1, q2b);
                        t2 = vdotq_s32(vdotq_s32(t2, kb0, q2a), kb1, q2b);
                        let (q3a, q3b) = (vld1q_s8(q3.add(c)), vld1q_s8(q3.add(c + 16)));
                        s3 = vdotq_s32(vdotq_s32(s3, ka0, q3a), ka1, q3b);
                        t3 = vdotq_s32(vdotq_s32(t3, kb0, q3a), kb1, q3b);
                    }
                    let d4a = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    let d4b = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                    let sca = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4a, vzero)), vws[q])) * ksa;
                    let scb = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4b, vzero)), vws[q])) * ksb;
                    scores_out[q].push((sca, j));
                    scores_out[q].push((scb, j + 1));
                } else {
                    let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                    for blk in 0..4 {
                        let c = blk * 32;
                        let [ka0, ka1] = kva[blk];
                        s0 = vdotq_s32(vdotq_s32(s0, ka0, vld1q_s8(q0.add(c))), ka1, vld1q_s8(q0.add(c + 16)));
                        s1 = vdotq_s32(vdotq_s32(s1, ka0, vld1q_s8(q1.add(c))), ka1, vld1q_s8(q1.add(c + 16)));
                        s2 = vdotq_s32(vdotq_s32(s2, ka0, vld1q_s8(q2.add(c))), ka1, vld1q_s8(q2.add(c + 16)));
                        s3 = vdotq_s32(vdotq_s32(s3, ka0, vld1q_s8(q3.add(c))), ka1, vld1q_s8(q3.add(c + 16)));
                    }
                    let d4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    let sc = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4, vzero)), vws[q])) * ksa;
                    scores_out[q].push((sc, j));
                }
            }
            j += 2;
        }
        if j < j_end {
            let kj = kp.add(j * 128);
            let ks = *ks_p.add(j);
            let kv = [
                [vld1q_s8(kj), vld1q_s8(kj.add(16))],
                [vld1q_s8(kj.add(32)), vld1q_s8(kj.add(48))],
                [vld1q_s8(kj.add(64)), vld1q_s8(kj.add(80))],
                [vld1q_s8(kj.add(96)), vld1q_s8(kj.add(112))],
            ];
            for q in 0..nq {
                if j >= avails[q] {
                    continue;
                }
                let q0 = qi8_all[q].as_ptr();
                let q1 = q0.add(128);
                let q2 = q0.add(256);
                let q3 = q0.add(384);
                let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                for blk in 0..4 {
                    let c = blk * 32;
                    let [k0, k1] = kv[blk];
                    s0 = vdotq_s32(vdotq_s32(s0, k0, vld1q_s8(q0.add(c))), k1, vld1q_s8(q0.add(c + 16)));
                    s1 = vdotq_s32(vdotq_s32(s1, k0, vld1q_s8(q1.add(c))), k1, vld1q_s8(q1.add(c + 16)));
                    s2 = vdotq_s32(vdotq_s32(s2, k0, vld1q_s8(q2.add(c))), k1, vld1q_s8(q2.add(c + 16)));
                    s3 = vdotq_s32(vdotq_s32(s3, k0, vld1q_s8(q3.add(c))), k1, vld1q_s8(q3.add(c + 16)));
                }
                let d4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                let sc = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4, vzero)), vws[q])) * ks;
                scores_out[q].push((sc, j));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "i8mm")]
unsafe fn smmla_s32(
    mut acc: core::arch::aarch64::int32x4_t,
    a: core::arch::aarch64::int8x16_t,
    b: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    unsafe {
        core::arch::asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
    }
    acc
}

/// ARMv8.6 `FEAT_I8MM` (`SMMLA`) 2-key x 4-head bounded-reservoir Lightning Indexer scorer.
/// Pre-packs each query's head pairs `(h0, h1)` and `(h2, h3)` into 8-byte `SMMLA` tiles once, then pairs every two
/// keys `(kja, kjb)` in registers so 32 `vmmlaq_s32` instructions replace 64 `vdotq_s32` + 6 `vpaddq_s32` with `0-ULP` integer parity.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_indexer_topk_multi_4x128_i8mm(
    idx_k: &[i8],
    idx_ks: &[f32],
    qi8_all: &[[i8; 512]],
    ws_all: &[[f32; 4]],
    avails: &[usize],
    max_av: usize,
    top_k: usize,
    scores_out: &mut [Vec<(f32, u32)>],
) {
    use core::arch::aarch64::*;
    let nq = qi8_all.len();
    debug_assert!(nq >= 1 && nq <= 32 && ws_all.len() == nq && avails.len() == nq && scores_out.len() == nq);
    let cap = (top_k * 2).max(64);
    let cmp = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let mut min_thr = [f32::NEG_INFINITY; 32];
    let mut has_thr = [false; 32];
    for buf in scores_out.iter_mut() {
        buf.clear();
        if buf.capacity() < cap {
            buf.reserve(cap - buf.len());
        }
    }
    #[inline(always)]
    fn push_cand(
        buf: &mut Vec<(f32, u32)>,
        thr: &mut f32,
        armed: &mut bool,
        sc: f32,
        pos: u32,
        top_k: usize,
        cap: usize,
        cmp: &impl Fn(&(f32, u32), &(f32, u32)) -> core::cmp::Ordering,
    ) {
        if *armed && !sc.total_cmp(thr).is_gt() {
            return;
        }
        buf.push((sc, pos));
        if buf.len() >= cap {
            buf.select_nth_unstable_by(top_k - 1, cmp);
            *thr = buf[top_k - 1].0;
            *armed = true;
            buf.truncate(top_k);
        }
    }

    // SAFETY: `i8mm` enabled; caller verified `idx_k.len() >= max_av * 128` and `idx_ks.len() >= max_av`.
    unsafe {
        let vzero = vdupq_n_s32(0);
        let kp = idx_k.as_ptr();
        let ks_p = idx_ks.as_ptr();
        let mut vws = [vdupq_n_f32(0.0); 32];
        let mut q01_pack = [[vdupq_n_s8(0); 16]; 32];
        let mut q23_pack = [[vdupq_n_s8(0); 16]; 32];
        for q in 0..nq {
            vws[q] = vld1q_f32(ws_all[q].as_ptr());
            if avails[q] <= top_k {
                continue;
            }
            let qp = qi8_all[q].as_ptr();
            let h0 = qp;
            let h1 = qp.add(128);
            let h2 = qp.add(256);
            let h3 = qp.add(384);
            for blk in 0..8 {
                let c = blk * 16;
                let a0 = vreinterpretq_s64_s8(vld1q_s8(h0.add(c)));
                let a1 = vreinterpretq_s64_s8(vld1q_s8(h1.add(c)));
                q01_pack[q][2 * blk] = vreinterpretq_s8_s64(vzip1q_s64(a0, a1));
                q01_pack[q][2 * blk + 1] = vreinterpretq_s8_s64(vzip2q_s64(a0, a1));
                let a2 = vreinterpretq_s64_s8(vld1q_s8(h2.add(c)));
                let a3 = vreinterpretq_s64_s8(vld1q_s8(h3.add(c)));
                q23_pack[q][2 * blk] = vreinterpretq_s8_s64(vzip1q_s64(a2, a3));
                q23_pack[q][2 * blk + 1] = vreinterpretq_s8_s64(vzip2q_s64(a2, a3));
            }
        }
        let mut j = 0usize;
        while j + 2 <= max_av {
            let kja = kp.add(j * 128);
            let kjb = kja.add(128);
            let ksa = *ks_p.add(j);
            let ksb = *ks_p.add(j + 1);
            let mut kv_mm = [vdupq_n_s8(0); 16];
            for blk in 0..8 {
                let c = blk * 16;
                let ka = vreinterpretq_s64_s8(vld1q_s8(kja.add(c)));
                let kb = vreinterpretq_s64_s8(vld1q_s8(kjb.add(c)));
                kv_mm[2 * blk] = vreinterpretq_s8_s64(vzip1q_s64(ka, kb));
                kv_mm[2 * blk + 1] = vreinterpretq_s8_s64(vzip2q_s64(ka, kb));
            }
            let ju = j as u32;
            for q in 0..nq {
                let av = avails[q];
                if j >= av || av <= top_k {
                    continue;
                }
                let q01 = &q01_pack[q];
                let q23 = &q23_pack[q];
                let mut acc01 = vdupq_n_s32(0);
                let mut acc23 = vdupq_n_s32(0);
                for g in 0..16 {
                    let kv = kv_mm[g];
                    acc01 = smmla_s32(acc01, q01[g], kv);
                    acc23 = smmla_s32(acc23, q23[g], kv);
                }
                let d4a = vuzp1q_s32(acc01, acc23);
                let sca = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4a, vzero)), vws[q])) * ksa;
                push_cand(&mut scores_out[q], &mut min_thr[q], &mut has_thr[q], sca, ju, top_k, cap, &cmp);
                if j + 1 < av {
                    let d4b = vuzp2q_s32(acc01, acc23);
                    let scb = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4b, vzero)), vws[q])) * ksb;
                    push_cand(&mut scores_out[q], &mut min_thr[q], &mut has_thr[q], scb, ju + 1, top_k, cap, &cmp);
                }
            }
            j += 2;
        }
        if j < max_av {
            let kj = kp.add(j * 128);
            let ks = *ks_p.add(j);
            let mut kv_mm = [vdupq_n_s8(0); 16];
            for blk in 0..8 {
                let c = blk * 16;
                let ka = vreinterpretq_s64_s8(vld1q_s8(kj.add(c)));
                kv_mm[2 * blk] = vreinterpretq_s8_s64(vzip1q_s64(ka, ka));
                kv_mm[2 * blk + 1] = vreinterpretq_s8_s64(vzip2q_s64(ka, ka));
            }
            let ju = j as u32;
            for q in 0..nq {
                if j >= avails[q] || avails[q] <= top_k {
                    continue;
                }
                let q01 = &q01_pack[q];
                let q23 = &q23_pack[q];
                let mut acc01 = vdupq_n_s32(0);
                let mut acc23 = vdupq_n_s32(0);
                for g in 0..16 {
                    let kv = kv_mm[g];
                    acc01 = smmla_s32(acc01, q01[g], kv);
                    acc23 = smmla_s32(acc23, q23[g], kv);
                }
                let d4a = vuzp1q_s32(acc01, acc23);
                let sc = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4a, vzero)), vws[q])) * ks;
                push_cand(&mut scores_out[q], &mut min_thr[q], &mut has_thr[q], sc, ju, top_k, cap, &cmp);
            }
        }
    }
    for q in 0..nq {
        if scores_out[q].len() > top_k {
            scores_out[q].select_nth_unstable_by(top_k - 1, &cmp);
            scores_out[q].truncate(top_k);
        }
    }
}

/// Multi-query (`1..=32` queries) bounded-reservoir `FEAT_DotProd` Lightning Indexer scorer for long-context prefill.
/// Keeps `qi8_all` (`<= 16 KiB`) and each query's `2 * top_k` (`32 KiB`) `(f32, u32)` reservoir inside L1/L2 cache while
/// streaming `idx_k` once per 32 queries, producing `0-ULP` bit-identical top-k position sets to full `O(avail)` sorting.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_indexer_topk_multi_4x128_neon(
    idx_k: &[i8],
    idx_ks: &[f32],
    qi8_all: &[[i8; 512]],
    ws_all: &[[f32; 4]],
    avails: &[usize],
    max_av: usize,
    top_k: usize,
    scores_out: &mut [Vec<(f32, u32)>],
) {
    use core::arch::aarch64::*;
    let nq = qi8_all.len();
    debug_assert!(nq >= 1 && nq <= 32 && ws_all.len() == nq && avails.len() == nq && scores_out.len() == nq);
    let cap = (top_k * 2).max(64);
    let cmp = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let mut min_thr = [f32::NEG_INFINITY; 32];
    let mut has_thr = [false; 32];
    for buf in scores_out.iter_mut() {
        buf.clear();
        if buf.capacity() < cap {
            buf.reserve(cap - buf.len());
        }
    }
    #[inline(always)]
    fn push_cand(
        buf: &mut Vec<(f32, u32)>,
        thr: &mut f32,
        armed: &mut bool,
        sc: f32,
        pos: u32,
        top_k: usize,
        cap: usize,
        cmp: &impl Fn(&(f32, u32), &(f32, u32)) -> core::cmp::Ordering,
    ) {
        if *armed && !sc.total_cmp(thr).is_gt() {
            return;
        }
        buf.push((sc, pos));
        if buf.len() >= cap {
            buf.select_nth_unstable_by(top_k - 1, cmp);
            *thr = buf[top_k - 1].0;
            *armed = true;
            buf.truncate(top_k);
        }
    }

    // SAFETY: `dotprod` enabled; caller verified `idx_k.len() >= max_av * 128` and `idx_ks.len() >= max_av`.
    unsafe {
        let vzero = vdupq_n_s32(0);
        let kp = idx_k.as_ptr();
        let ks_p = idx_ks.as_ptr();
        let mut vws = [vdupq_n_f32(0.0); 32];
        for q in 0..nq {
            vws[q] = vld1q_f32(ws_all[q].as_ptr());
        }
        let mut j = 0usize;
        while j + 2 <= max_av {
            let kja = kp.add(j * 128);
            let kjb = kja.add(128);
            let ksa = *ks_p.add(j);
            let ksb = *ks_p.add(j + 1);
            let kva = [
                [vld1q_s8(kja), vld1q_s8(kja.add(16))],
                [vld1q_s8(kja.add(32)), vld1q_s8(kja.add(48))],
                [vld1q_s8(kja.add(64)), vld1q_s8(kja.add(80))],
                [vld1q_s8(kja.add(96)), vld1q_s8(kja.add(112))],
            ];
            let kvb = [
                [vld1q_s8(kjb), vld1q_s8(kjb.add(16))],
                [vld1q_s8(kjb.add(32)), vld1q_s8(kjb.add(48))],
                [vld1q_s8(kjb.add(64)), vld1q_s8(kjb.add(80))],
                [vld1q_s8(kjb.add(96)), vld1q_s8(kjb.add(112))],
            ];
            let ju = j as u32;
            for q in 0..nq {
                let av = avails[q];
                if j >= av || av <= top_k {
                    continue;
                }
                let q0 = qi8_all[q].as_ptr();
                let q1 = q0.add(128);
                let q2 = q0.add(256);
                let q3 = q0.add(384);
                if j + 1 < av {
                    let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                    let (mut t0, mut t1, mut t2, mut t3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                    for blk in 0..4 {
                        let c = blk * 32;
                        let [ka0, ka1] = kva[blk];
                        let [kb0, kb1] = kvb[blk];
                        let (q0a, q0b) = (vld1q_s8(q0.add(c)), vld1q_s8(q0.add(c + 16)));
                        s0 = vdotq_s32(vdotq_s32(s0, ka0, q0a), ka1, q0b);
                        t0 = vdotq_s32(vdotq_s32(t0, kb0, q0a), kb1, q0b);
                        let (q1a, q1b) = (vld1q_s8(q1.add(c)), vld1q_s8(q1.add(c + 16)));
                        s1 = vdotq_s32(vdotq_s32(s1, ka0, q1a), ka1, q1b);
                        t1 = vdotq_s32(vdotq_s32(t1, kb0, q1a), kb1, q1b);
                        let (q2a, q2b) = (vld1q_s8(q2.add(c)), vld1q_s8(q2.add(c + 16)));
                        s2 = vdotq_s32(vdotq_s32(s2, ka0, q2a), ka1, q2b);
                        t2 = vdotq_s32(vdotq_s32(t2, kb0, q2a), kb1, q2b);
                        let (q3a, q3b) = (vld1q_s8(q3.add(c)), vld1q_s8(q3.add(c + 16)));
                        s3 = vdotq_s32(vdotq_s32(s3, ka0, q3a), ka1, q3b);
                        t3 = vdotq_s32(vdotq_s32(t3, kb0, q3a), kb1, q3b);
                    }
                    let d4a = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    let d4b = vpaddq_s32(vpaddq_s32(t0, t1), vpaddq_s32(t2, t3));
                    let sca = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4a, vzero)), vws[q])) * ksa;
                    let scb = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4b, vzero)), vws[q])) * ksb;
                    push_cand(&mut scores_out[q], &mut min_thr[q], &mut has_thr[q], sca, ju, top_k, cap, &cmp);
                    push_cand(&mut scores_out[q], &mut min_thr[q], &mut has_thr[q], scb, ju + 1, top_k, cap, &cmp);
                } else {
                    let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                    for blk in 0..4 {
                        let c = blk * 32;
                        let [ka0, ka1] = kva[blk];
                        s0 = vdotq_s32(vdotq_s32(s0, ka0, vld1q_s8(q0.add(c))), ka1, vld1q_s8(q0.add(c + 16)));
                        s1 = vdotq_s32(vdotq_s32(s1, ka0, vld1q_s8(q1.add(c))), ka1, vld1q_s8(q1.add(c + 16)));
                        s2 = vdotq_s32(vdotq_s32(s2, ka0, vld1q_s8(q2.add(c))), ka1, vld1q_s8(q2.add(c + 16)));
                        s3 = vdotq_s32(vdotq_s32(s3, ka0, vld1q_s8(q3.add(c))), ka1, vld1q_s8(q3.add(c + 16)));
                    }
                    let d4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    let sc = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4, vzero)), vws[q])) * ksa;
                    push_cand(&mut scores_out[q], &mut min_thr[q], &mut has_thr[q], sc, ju, top_k, cap, &cmp);
                }
            }
            j += 2;
        }
        if j < max_av {
            let kj = kp.add(j * 128);
            let ks = *ks_p.add(j);
            let kv = [
                [vld1q_s8(kj), vld1q_s8(kj.add(16))],
                [vld1q_s8(kj.add(32)), vld1q_s8(kj.add(48))],
                [vld1q_s8(kj.add(64)), vld1q_s8(kj.add(80))],
                [vld1q_s8(kj.add(96)), vld1q_s8(kj.add(112))],
            ];
            let ju = j as u32;
            for q in 0..nq {
                if j >= avails[q] || avails[q] <= top_k {
                    continue;
                }
                let q0 = qi8_all[q].as_ptr();
                let q1 = q0.add(128);
                let q2 = q0.add(256);
                let q3 = q0.add(384);
                let (mut s0, mut s1, mut s2, mut s3) = (vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0));
                for blk in 0..4 {
                    let c = blk * 32;
                    let [k0, k1] = kv[blk];
                    s0 = vdotq_s32(vdotq_s32(s0, k0, vld1q_s8(q0.add(c))), k1, vld1q_s8(q0.add(c + 16)));
                    s1 = vdotq_s32(vdotq_s32(s1, k0, vld1q_s8(q1.add(c))), k1, vld1q_s8(q1.add(c + 16)));
                    s2 = vdotq_s32(vdotq_s32(s2, k0, vld1q_s8(q2.add(c))), k1, vld1q_s8(q2.add(c + 16)));
                    s3 = vdotq_s32(vdotq_s32(s3, k0, vld1q_s8(q3.add(c))), k1, vld1q_s8(q3.add(c + 16)));
                }
                let d4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                let sc = vaddvq_f32(vmulq_f32(vcvtq_f32_s32(vmaxq_s32(d4, vzero)), vws[q])) * ks;
                push_cand(&mut scores_out[q], &mut min_thr[q], &mut has_thr[q], sc, ju, top_k, cap, &cmp);
            }
        }
    }
    for q in 0..nq {
        if scores_out[q].len() > top_k {
            scores_out[q].select_nth_unstable_by(top_k - 1, &cmp);
            scores_out[q].truncate(top_k);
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
    sel_dirty: Vec<usize>,
    sel_set_pos: Vec<u32>,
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
    if n >= nemo_npu_min_n() && crate::npu::apply(jobs, x, n) {
        return;
    }
    if n >= nemo_npu_min_n() {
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
        let mm2x8 = if fitq2_batch_exact() { n > 8 } else { n > 1 };
        #[cfg(feature = "hip")]
        if same_rot
            && cols.is_multiple_of(128)
            && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
            && kernels::hip::HipFitq2Mode::from_env().use_a16()
        {
            let mode = kernels::hip::HipFitq2Mode::from_env().kind_code();
            for (m, y) in jobs.iter_mut() {
                let view = kernels::fitq2::Fitq2View::parse(m.data).expect("FTQ2 view");
                if let Err(err) = kernels::hip::fitq2_hip_matmul_f32_mode(&view, x, cols, n, y, m.rows, 0, m.rows / 16, mode) {
                    panic!("HIP A16 FITQ2 matmul failed: {err}");
                }
            }
            return;
        }
        if same_rot {
            let a8 = prepare_fitq2_a8_from_f32(x, cols, n, &v0, mm2x8);
            if jobs.len() == 1 || crate::pool::in_job() || kernels::fitq2::prefers_whole_matrix_dispatch_for_m(n) {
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
            #[cfg(feature = "hip")]
            if cols.is_multiple_of(128)
                && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                && kernels::hip::HipFitq2Mode::from_env().use_a16()
            {
                let mode = kernels::hip::HipFitq2Mode::from_env().kind_code();
                if let Err(err) = kernels::hip::fitq2_hip_matmul_f32_mode(&view, x, cols, n, y, m.rows, 0, m.rows / 16, mode) {
                    panic!("HIP A16 FITQ2 matmul failed: {err}");
                }
                continue;
            }
            let a8 = prepare_fitq2_a8_from_f32(x, cols, n, &view, mm2x8);
            fitq2_mm_par(&view, &a8, y, m.rows, n);
        }
        return;
    }
    // Check if any individual job is FITQ2 while others are standard ggml
    let any_fitq2 = jobs.iter().any(|(m, _)| m.ty == kernels::TY_FITQ2);
    if any_fitq2 {
        let mm2x8 = if fitq2_batch_exact() { n > 8 } else { n > 1 };
        for (m, y) in jobs.iter_mut() {
            if m.ty == kernels::TY_FITQ2 {
                let view = kernels::fitq2::Fitq2View::parse(m.data).expect("FTQ2 view");
                #[cfg(feature = "hip")]
                if cols.is_multiple_of(128)
                    && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                    && kernels::hip::HipFitq2Mode::from_env().use_a16()
                {
                    let mode = kernels::hip::HipFitq2Mode::from_env().kind_code();
                    if let Err(err) = kernels::hip::fitq2_hip_matmul_f32_mode(&view, x, cols, n, y, m.rows, 0, m.rows / 16, mode) {
                        panic!("HIP A16 FITQ2 matmul failed: {err}");
                    }
                    continue;
                }
                let a8 = prepare_fitq2_a8_from_f32(x, cols, n, &view, mm2x8);
                fitq2_mm_par(&view, &a8, y, m.rows, n);
            } else {
                #[cfg(feature = "hip")]
                if kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                    && kernels::hip::hip_dense_enabled()
                    && ((m.ty == 8 && cols.is_multiple_of(32)) || (m.ty == 14 && cols.is_multiple_of(256)))
                {
                    let mut one = [(m.ty, m.data, m.rows, &mut y[..])];
                    if let Err(err) = kernels::hip::hip_dense_mm_group(x, n, cols, &mut one) {
                        panic!("HIP dense Q8_0/Q6_K matmul failed: {err}");
                    }
                    continue;
                }
                let mut xq = Q8::new(n * (cols / QK));
                quant_f32_to_q8(x, cols, n, &mut xq);
                apply_group_multi(&mut [(*m, &mut y[..])], xq.view(), n);
            }
        }
        return;
    }
    #[cfg(feature = "hip")]
    if kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip && kernels::hip::hip_dense_enabled() {
        let mut gpu_idx: Vec<usize> = Vec::new();
        let mut cpu_idx: Vec<usize> = Vec::new();
        for (i, (m, _)) in jobs.iter().enumerate() {
            let elig = (m.ty == 8 && cols.is_multiple_of(32)) || (m.ty == 14 && cols.is_multiple_of(256));
            if elig {
                gpu_idx.push(i);
            } else {
                cpu_idx.push(i);
            }
        }
        if !gpu_idx.is_empty() {
            // Execute GPU-eligible Q8_0 / Q6_K jobs in one HIP batch, leaving any tiny F32/other jobs on CPU.
            let mut gpu_jobs: Vec<(u32, &[u8], usize, &mut [f32])> = Vec::with_capacity(gpu_idx.len());
            let mut cpu_jobs: Vec<(Mat<'_>, &mut [f32])> = Vec::with_capacity(cpu_idx.len());
            for (m, y) in jobs.iter_mut() {
                let elig = (m.ty == 8 && cols.is_multiple_of(32)) || (m.ty == 14 && cols.is_multiple_of(256));
                if elig {
                    gpu_jobs.push((m.ty, m.data, m.rows, &mut y[..]));
                } else {
                    cpu_jobs.push((*m, &mut y[..]));
                }
            }
            if let Err(err) = kernels::hip::hip_dense_mm_group(x, n, cols, &mut gpu_jobs) {
                panic!("HIP dense Q8_0/Q6_K mm_group failed: {err}");
            }
            if !cpu_jobs.is_empty() {
                let mut xq = Q8::new(n * (cols / QK));
                let need_g = cpu_jobs.iter().any(|(m, _)| matches!(m.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39));
                let need_k = cpu_jobs.iter().any(|(m, _)| matches!(m.ty, 10..=14 | 16..=18 | 21..=23 | 29));
                quant_f32_to_q8_mode(x, cols, n, &mut xq, need_k, need_g);
                apply_group_multi(&mut cpu_jobs, xq.view(), n);
            }
            return;
        }
    }
    if n == 1
        && !jobs.is_empty()
        && cols.is_multiple_of(256)
        && kernels::fitq2::prefers_whole_matrix_dispatch_for_m(1)
        && jobs.iter().all(|(m, _)| m.ty == 14)
        && jobs.iter().map(|(m, _)| m.data.len()).sum::<usize>() >= 40_000_000
    {
        let mut q6_jobs: Vec<(&[u8], usize, &mut [f32])> = jobs
            .iter_mut()
            .map(|(m, y)| (m.data, m.rows, &mut y[..m.rows]))
            .collect();
        if kernels::fitq2::q6k_gemv_batch_metal(&x[..cols], cols, &mut q6_jobs) {
            return;
        }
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
    if n < 2 || crate::pool::in_job() {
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
        let run = |t: usize| {
            // SAFETY: each token `t` owns disjoint Q8 blocks `t*nb..(t+1)*nb`.
            let sub = unsafe { kernels::Q8m { g: gp.slice(t * nb, nb), k: bp.slice(t * nb, nb) } };
            if fill_both {
                kops::q8k_quantize(&x[t * cols..(t + 1) * cols], sub);
            } else {
                kops::q8k_quantize_one(false, want_groups, &x[t * cols..(t + 1) * cols], sub);
            }
        };
        if n <= 8 {
            crate::pool::par_for_token(n, &run);
        } else {
            crate::pool::par_for(n, &run);
        }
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
    if ng < 2
        || crate::pool::in_job()
        || kernels::fitq2::prefers_whole_matrix_dispatch_for_m(n)
        || (n == 1 && view.rows_n * view.cols_k < 512 * 1024)
    {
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn gdp_head_step_avx512(
    state: &mut [f32],
    q: &[f32],
    k_steps: [&[f32]; 3],
    v_steps: [&[f32]; 3],
    alpha: f32,
    betas: [f32; 3],
    q_scale: f32,
    out: &mut [f32],
    v_dim: usize,
) {
    use core::arch::x86_64::*;
    // SAFETY: caller guarantees `avx512f` is available and slices cover `128` (q/k) and `v_dim * 128` (state) floats.
    unsafe {
        let va = _mm512_set1_ps(alpha);
        let k0: [__m512; 8] = core::array::from_fn(|i| _mm512_loadu_ps(k_steps[0].as_ptr().add(i * 16)));
        let k1: [__m512; 8] = core::array::from_fn(|i| _mm512_loadu_ps(k_steps[1].as_ptr().add(i * 16)));
        let k2: [__m512; 8] = core::array::from_fn(|i| _mm512_loadu_ps(k_steps[2].as_ptr().add(i * 16)));
        let qv: [__m512; 8] = core::array::from_fn(|i| _mm512_loadu_ps(q.as_ptr().add(i * 16)));
        let do_alpha = alpha != 1.0;

        for r in 0..v_dim {
            let rp = state.as_mut_ptr().add(r * 128);
            let mut s0 = _mm512_loadu_ps(rp);
            let mut s1 = _mm512_loadu_ps(rp.add(16));
            let mut s2 = _mm512_loadu_ps(rp.add(32));
            let mut s3 = _mm512_loadu_ps(rp.add(48));
            let mut s4 = _mm512_loadu_ps(rp.add(64));
            let mut s5 = _mm512_loadu_ps(rp.add(80));
            let mut s6 = _mm512_loadu_ps(rp.add(96));
            let mut s7 = _mm512_loadu_ps(rp.add(112));
            if do_alpha {
                s0 = _mm512_mul_ps(s0, va); s1 = _mm512_mul_ps(s1, va);
                s2 = _mm512_mul_ps(s2, va); s3 = _mm512_mul_ps(s3, va);
                s4 = _mm512_mul_ps(s4, va); s5 = _mm512_mul_ps(s5, va);
                s6 = _mm512_mul_ps(s6, va); s7 = _mm512_mul_ps(s7, va);
            }
            macro_rules! step_k {
                ($k:ident, $p:expr) => {{
                    let mut d0 = _mm512_mul_ps(s0, $k[0]);
                    let mut d1 = _mm512_mul_ps(s1, $k[1]);
                    d0 = _mm512_fmadd_ps(s2, $k[2], d0);
                    d1 = _mm512_fmadd_ps(s3, $k[3], d1);
                    d0 = _mm512_fmadd_ps(s4, $k[4], d0);
                    d1 = _mm512_fmadd_ps(s5, $k[5], d1);
                    d0 = _mm512_fmadd_ps(s6, $k[6], d0);
                    d1 = _mm512_fmadd_ps(s7, $k[7], d1);
                    let pred = _mm512_reduce_add_ps(_mm512_add_ps(d0, d1));
                    let delta = _mm512_set1_ps((v_steps[$p][r] - pred) * betas[$p]);
                    s0 = _mm512_fmadd_ps(delta, $k[0], s0);
                    s1 = _mm512_fmadd_ps(delta, $k[1], s1);
                    s2 = _mm512_fmadd_ps(delta, $k[2], s2);
                    s3 = _mm512_fmadd_ps(delta, $k[3], s3);
                    s4 = _mm512_fmadd_ps(delta, $k[4], s4);
                    s5 = _mm512_fmadd_ps(delta, $k[5], s5);
                    s6 = _mm512_fmadd_ps(delta, $k[6], s6);
                    s7 = _mm512_fmadd_ps(delta, $k[7], s7);
                }};
            }
            step_k!(k0, 0);
            step_k!(k1, 1);
            step_k!(k2, 2);
            let mut o0 = _mm512_mul_ps(s0, qv[0]);
            let mut o1 = _mm512_mul_ps(s1, qv[1]);
            o0 = _mm512_fmadd_ps(s2, qv[2], o0);
            o1 = _mm512_fmadd_ps(s3, qv[3], o1);
            o0 = _mm512_fmadd_ps(s4, qv[4], o0);
            o1 = _mm512_fmadd_ps(s5, qv[5], o1);
            o0 = _mm512_fmadd_ps(s6, qv[6], o0);
            o1 = _mm512_fmadd_ps(s7, qv[7], o1);
            out[r] = _mm512_reduce_add_ps(_mm512_add_ps(o0, o1)) * q_scale;
            _mm512_storeu_ps(rp, s0);
            _mm512_storeu_ps(rp.add(16), s1);
            _mm512_storeu_ps(rp.add(32), s2);
            _mm512_storeu_ps(rp.add(48), s3);
            _mm512_storeu_ps(rp.add(64), s4);
            _mm512_storeu_ps(rp.add(80), s5);
            _mm512_storeu_ps(rp.add(96), s6);
            _mm512_storeu_ps(rp.add(112), s7);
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
    #[cfg(target_arch = "x86_64")]
    if d == 128 && std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: avx512f detected; d == 128 and slice lengths match caller contract.
        unsafe {
            gdp_head_step_avx512(state, q, k_steps, v_steps, alpha, betas, q_scale, out, v_dim);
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
    #[cfg(feature = "hip")]
    hip_state: Option<kernels::hip::HipGdpState>,
    #[cfg(feature = "hip")]
    hip_verify_base: Option<kernels::hip::HipGdpState>,
    #[cfg(feature = "hip")]
    hip_verify_active: bool,
    #[cfg(feature = "hip")]
    hip_verify_x: Vec<f32>,
    #[cfg(feature = "hip")]
    gpu_ahead: bool,
    #[cfg(feature = "hip")]
    gpu_stale: bool,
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
            #[cfg(feature = "hip")]
            hip_state: None,
            #[cfg(feature = "hip")]
            hip_verify_base: None,
            #[cfg(feature = "hip")]
            hip_verify_active: false,
            #[cfg(feature = "hip")]
            hip_verify_x: Vec::new(),
            #[cfg(feature = "hip")]
            gpu_ahead: false,
            #[cfg(feature = "hip")]
            gpu_stale: false,
        }
    }

    fn reset(&mut self) {
        self.conv.fill(0.0);
        self.ssm.fill(0.0);
        self.verifying = false;
        self.log_n = 0;
        #[cfg(feature = "hip")]
        {
            self.hip_verify_active = false;
            self.hip_verify_x.clear();
            self.gpu_ahead = false;
            self.gpu_stale = true;
        }
    }

    #[cfg(feature = "hip")]
    fn ensure_host_current(&mut self) -> Result<()> {
        if self.gpu_ahead {
            if let Some(ref hs) = self.hip_state
                && let Err(e) = hs.download(&mut self.conv, &mut self.ssm)
            {
                return err(format!("hip gdp download failed: {e}"));
            }
            self.gpu_ahead = false;
        }
        Ok(())
    }
}

/// Sparse MQA state for one attention layer (KV cache + quantized Lightning Indexer K cache).
struct MqaState {
    kv: KvCache,
    idx_k: Vec<i8>,
    idx_ks: Vec<f32>,
    idx_dim: usize,
    kv_start: usize,
    #[cfg(feature = "hip")]
    hip_cache: Option<kernels::hip::HipMqaCache>,
}

impl MqaState {
    fn new(cap: usize, head_dim: usize, idx_dim: usize, kvf: KvFmt) -> Self {
        Self {
            kv: KvCache::with_fmt(1, head_dim, cap, kvf),
            idx_k: vec![0i8; cap * idx_dim],
            idx_ks: vec![0.0f32; cap],
            idx_dim,
            kv_start: 0,
            #[cfg(feature = "hip")]
            hip_cache: None,
        }
    }

    fn reset(&mut self) {
        self.kv.gpu_lo = 0;
        self.kv.q8.hi = 0;
        self.idx_ks.fill(0.0);
        self.kv_start = 0;
    }

    fn put_idx_k(&mut self, pos: usize, k: &[f32]) {
        let d = self.idx_dim;
        self.idx_ks[pos] = quant8(k, &mut self.idx_k[pos * d..(pos + 1) * d]);
        self.kv.gpu_lo = self.kv.gpu_lo.min(pos);
    }
}

#[derive(Clone)]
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
    /// Pre-dequantized Q4_K+KLAY rows (`fitq2_draft_v` rows, mapped via `fitq2_draft_ids` when non-empty) for fast MTP drafting.
    fitq2_draft_q4: Option<Vec<u8>>,
    fitq2_draft_v: usize,
    fitq2_draft_ids: Vec<u32>,
    noted: Vec<u32>,
    noted_q4: Vec<u8>,
    is_noted: Vec<bool>,
}

impl MtpLayer {
    fn reset_context(&mut self) {
        self.mqa.reset();
        // The fixed draft rows also own bits in is_noted. Only the appended rows expire.
        for id in self.noted.drain(..) {
            self.is_noted[id as usize] = false;
        }
        self.noted_q4.clear();
    }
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
pub(crate) fn quantize_row_q8_0(v_row: &[f32], o_row: &mut [u8]) {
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

/// Quantizes one FP32 row (`cols % 256 == 0`) into GGML `Q3_K` (`110` bytes per 256 weights = `3.4375 bpw`),
/// matching `kernels::dequant` (`ty == 11`) bit-for-bit using 1-step least-squares 16-weight group scales.
#[inline(never)]
pub(crate) fn quantize_row_q2_k(v_row: &[f32], o_row: &mut [u8]) {
    for (b, o) in o_row.chunks_exact_mut(84).enumerate() {
        let v = &v_row[b * 256..b * 256 + 256];
        o.fill(0);
        let mut dl = [0.0f32; 16];
        let mut ml = [0.0f32; 16];
        let mut max_dl = 0.0f32;
        let mut max_ml = 0.0f32;
        for g in 0..16 {
            let sub = &v[16 * g..16 * (g + 1)];
            let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
            for &x in sub {
                if x < min_v { min_v = x; }
                if x > max_v { max_v = x; }
            }
            if max_v - min_v < 1e-12 {
                continue;
            }
            let min_c = if min_v < 0.0 { -min_v } else { 0.0 };
            let span = max_v + min_c;
            if span < 1e-12 {
                continue;
            }
            let mut scale = span / 3.0;
            let mut off = min_c;
            // 1-step least-squares fit of (scale, -off) to q in {0, 1, 2, 3}.
            let inv = 1.0 / scale;
            let (mut sq, mut sq2, mut sx, mut sqx) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for &x in sub {
                let q = ((x + off) * inv).round().clamp(0.0, 3.0);
                sq += q;
                sq2 += q * q;
                sx += x;
                sqx += q * x;
            }
            let det = 16.0 * sq2 - sq * sq;
            if det > 1e-6 {
                let s_new = (16.0 * sqx - sq * sx) / det;
                let b_new = (sq2 * sx - sq * sqx) / det;
                if s_new > 0.0 && b_new <= 0.0 {
                    scale = s_new;
                    off = -b_new;
                }
            }
            dl[g] = scale;
            ml[g] = off;
            if scale > max_dl { max_dl = scale; }
            if off > max_ml { max_ml = off; }
        }
        let dh = kops::fp32_to_fp16(max_dl / 15.0);
        let mh = kops::fp32_to_fp16(max_ml / 15.0);
        let d_eff = kernels::f16_to_f32(dh);
        let m_eff = kernels::f16_to_f32(mh);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let inv_m = if m_eff > 0.0 { 1.0 / m_eff } else { 0.0 };
        for g in 0..16 {
            let sc_i = (dl[g] * inv_d).round().clamp(0.0, 15.0) as u8;
            let mn_i = (ml[g] * inv_m).round().clamp(0.0, 15.0) as u8;
            o[g] = (sc_i & 0x0F) | ((mn_i & 0x0F) << 4);
            let sg = d_eff * sc_i as f32;
            let mg = m_eff * mn_i as f32;
            let inv_sg = if sg > 0.0 { 1.0 / sg } else { 0.0 };
            let (chunk, half, shift) = (32 * (g / 8), 16 * (g % 2), 2 * ((g % 8) / 2));
            for l in 0..16 {
                let q = if sg > 0.0 {
                    ((v[16 * g + l] + mg) * inv_sg).round().clamp(0.0, 3.0) as u8
                } else {
                    0
                };
                o[16 + chunk + half + l] |= (q & 3) << shift;
            }
        }
        o[80..82].copy_from_slice(&dh.to_le_bytes());
        o[82..84].copy_from_slice(&mh.to_le_bytes());
    }
}

pub(crate) fn quantize_row_q3_k(v_row: &[f32], o_row: &mut [u8]) {
    for (b, o) in o_row.chunks_exact_mut(110).enumerate() {
        let v = &v_row[b * 256..b * 256 + 256];
        o.fill(0);
        let mut g_scales = [0.0f32; 16];
        let mut max_as = 0.0f32;
        for g in 0..16 {
            let sub = &v[16 * g..16 * (g + 1)];
            let (mut min_v, mut max_v) = (0.0f32, 0.0f32);
            for &x in sub {
                if x < min_v { min_v = x; }
                if x > max_v { max_v = x; }
            }
            if max_v - min_v >= 1e-12 {
                let pos_isc = if max_v > 0.0 && -min_v <= (4.0 / 3.0) * max_v {
                    3.0 / max_v
                } else {
                    -4.0 / min_v
                };
                let neg_isc = if max_v > 0.0 && -min_v <= (3.0 / 4.0) * max_v {
                    -4.0 / max_v
                } else if min_v < 0.0 {
                    3.0 / min_v
                } else {
                    -4.0 / max_v
                };
                let mut best_err = f32::INFINITY;
                let mut best_sg = 0.0f32;
                for isc in [pos_isc, pos_isc * 1.12, neg_isc, neg_isc * 1.12] {
                    let (mut sum_lx, mut sum_l2) = (0.0f32, 0.0f32);
                    for &x in sub {
                        let l = (isc * x).round().clamp(-4.0, 3.0);
                        sum_lx += x * l;
                        sum_l2 += l * l;
                    }
                    if sum_l2 <= 0.0 { continue; }
                    let sg = sum_lx / sum_l2;
                    let inv = 1.0 / sg;
                    let mut err = 0.0f32;
                    for &x in sub {
                        let q = (x * inv).round().clamp(-4.0, 3.0);
                        let d = x - sg * q;
                        err += d * d;
                    }
                    if err < best_err {
                        best_err = err;
                        best_sg = sg;
                    }
                }
                g_scales[g] = best_sg;
                let a = best_sg.abs();
                if a > max_as { max_as = a; }
            }
        }
        let dh = kops::fp32_to_fp16(max_as / 31.5);
        let d_eff = kernels::f16_to_f32(dh);
        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        let mut sc_u = [32u8; 16];
        for g in 0..16 {
            let sc_i = (g_scales[g] * inv_d).round().clamp(-32.0, 31.0) as i8;
            sc_u[g] = (sc_i as i32 + 32) as u8;
            let sg_eff = d_eff * sc_i as f32;
            let inv_sg = if sg_eff != 0.0 { 1.0 / sg_eff } else { 0.0 };
            for ll in 0..16 {
                let e = 16 * g + ll;
                let lval = if sg_eff != 0.0 {
                    (v[e] * inv_sg).round().clamp(-4.0, 3.0) as i32
                } else {
                    0
                };
                let uq = (lval + 4) as u8;
                let (n, j, hh, l) = (e / 128, (e % 128) / 32, (e % 32) / 16, e % 16);
                o[32 + 32 * n + 16 * hh + l] |= (uq & 3) << (2 * j);
                if (uq & 4) != 0 {
                    o[16 * hh + l] |= 1u8 << (j + 4 * n);
                }
            }
        }
        let sc = &mut o[96..108];
        for g in 0..4 {
            sc[g] = (sc_u[g] & 0x0F) | ((sc_u[g + 8] & 0x0F) << 4);
            sc[g + 4] = (sc_u[g + 4] & 0x0F) | ((sc_u[g + 12] & 0x0F) << 4);
            sc[g + 8] = ((sc_u[g] >> 4) & 3)
                | (((sc_u[g + 4] >> 4) & 3) << 2)
                | (((sc_u[g + 8] >> 4) & 3) << 4)
                | (((sc_u[g + 12] >> 4) & 3) << 6);
        }
        o[108..110].copy_from_slice(&dh.to_le_bytes());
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

#[inline]
fn tp_shard_gdp() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::get("TORC_TP_SHARD_GDP").is_none_or(|v| v != "0"));
    *ON
}

#[inline]
fn nemo_gdp_wy() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::get("TORC_NEMO_GDP_WY").is_none_or(|v| v != "0"));
    *ON
}

#[inline]
fn nemo_shexp_fuse() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::get("TORC_NEMO_SHEXP_FUSE").is_none_or(|v| v != "0"));
    *ON
}

#[inline]
fn nemo_ffn_fuse() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::get("TORC_NEMO_FFN_FUSE").is_none_or(|v| v != "0"));
    *ON
}

#[inline]
fn nemo_npu_hot_mb() -> usize {
    static MB: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num::<usize>("TORC_NEMO_NPU_HOT_MB").unwrap_or(0));
    *MB
}

#[inline]
fn nemo_npu_hot_min_m() -> usize {
    static M: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num::<usize>("TORC_NEMO_NPU_HOT_MIN_M").unwrap_or(16).max(4));
    *M
}

#[inline]
fn nemo_npu_hot_k() -> usize {
    static K: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num::<usize>("TORC_NEMO_NPU_HOT_K").unwrap_or(16).clamp(1, 48));
    *K
}

#[inline]
fn nemo_npu_hot_m() -> usize {
    static M: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num::<usize>("TORC_NEMO_NPU_HOT_M").unwrap_or(80).clamp(16, 512));
    *M
}

#[inline]
fn nemo_flat_mqa() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::get("TORC_NEMO_FLAT_MQA").is_none_or(|v| v != "0"));
    *ON
}

/// Target laid-out format for in-RAM promoted FITQ2 routed experts (`TORC_FITQ2_EXP_CACHE=q4k_lay|q3k_lay|q2k_lay|mixed|q4x4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpFmt {
    Q4KLay,
    Q3KLay,
    Q2KLay,
    Mixed,
    Q4X4,
}

#[inline]
fn exp_tail_fmt(has_profile: bool) -> Option<ExpFmt> {
    match crate::switches::get("TORC_FITQ2_EXP_TAIL").as_deref() {
        Some("0") | Some("none") | Some("off") | Some("fitq2") => None,
        Some("mixed") | Some("mix") | Some("auto") => Some(ExpFmt::Mixed),
        Some("q2_k") | Some("q2k") | Some("q2k_lay") | Some("10") => Some(ExpFmt::Q2KLay),
        Some("q3_k") | Some("q3k") | Some("q3k_lay") | Some("11") => Some(ExpFmt::Q3KLay),
        Some("q4_k") | Some("q4k") | Some("q4k_lay") | Some("12") => Some(ExpFmt::Q4KLay),
        Some("q4_0") | Some("q4") | Some("q4x4") | Some("2") => Some(ExpFmt::Q4X4),
        None | Some("") if has_profile => Some(ExpFmt::Q3KLay),
        _ => None,
    }
}

#[inline]
fn mtp_exp_fmt(has_profile: bool) -> ExpFmt {
    match crate::switches::get("TORC_FITQ2_MTP_EXP").as_deref() {
        Some("q4_k") | Some("q4k") | Some("q4k_lay") | Some("12") => ExpFmt::Q4KLay,
        Some("q3_k") | Some("q3k") | Some("q3k_lay") | Some("11") => ExpFmt::Q3KLay,
        Some("q2_k") | Some("q2k") | Some("q2k_lay") | Some("10") => ExpFmt::Q2KLay,
        Some("mixed") | Some("mix") | Some("auto") => ExpFmt::Mixed,
        Some("q4_0") | Some("q4") | Some("q4x4") | Some("2") => ExpFmt::Q4X4,
        _ => exp_tail_fmt(has_profile).unwrap_or(ExpFmt::Q4KLay),
    }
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
            Some("mixed") | Some("mix") | Some("auto") => ExpFmt::Mixed,
            Some("q2_k") | Some("q2k") | Some("q2k_lay") | Some("10") => ExpFmt::Q2KLay,
            Some("q4_k") | Some("q4k") | Some("q4k_lay") | Some("12") => ExpFmt::Q4KLay,
            Some("q3_k") | Some("q3k") | Some("q3k_lay") | Some("11") => ExpFmt::Q3KLay,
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
    #[cfg(target_arch = "aarch64")]
    Q3KLay {
        up: Vec<u8>,
        dn: Vec<u8>,
        d_ff: usize,
        lat: usize,
    },
    #[cfg(target_arch = "aarch64")]
    Q2KLay {
        up: Vec<u8>,
        dn: Vec<u8>,
        d_ff: usize,
        lat: usize,
    },
    /// Per-matrix code-matched KLAY (`ty`: 10 = Q2_K, 11 = Q3_K, 12 = Q4_K) when `up` and `dn` use different codes.
    #[cfg(target_arch = "aarch64")]
    MixedLay {
        up: Vec<u8>,
        dn: Vec<u8>,
        up_ty: u8,
        dn_ty: u8,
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

/// Quantizes 4 contiguous FP32 rows (`rows4`, each `k` cols where `k = nb * 256`) directly into `q3k_lay4`'s
/// `nb * Q3_LAY_BYTES` (`456` bytes/block = `3.5625 bpw`) ARMv8.6 `SMMLA`/`SDOT` layout using 1-step least-squares
/// 16-weight group scales (`-32..31`) and signed 3-bit integers (`-4..3`), with zero intermediate 110-byte Q3_K buffers.
#[cfg(target_arch = "aarch64")]
fn quantize_quad_q3k_lay(rows4: &[f32], k: usize, out: &mut [u8]) {
    let nb = k / 256;
    let lb = kernels::neon::Q3_LAY_BYTES;
    debug_assert!(rows4.len() >= 4 * k && out.len() >= nb * lb);
    let mut sc = [[0i8; 16]; 4];
    let mut wq = [[4u8; 256]; 4];
    for b in 0..nb {
        let o = &mut out[b * lb..(b + 1) * lb];
        o.fill(0);
        for i in 0..4 {
            let rblk = &rows4[i * k + b * 256..i * k + (b + 1) * 256];
            let mut g_scales = [0.0f32; 16];
            let mut max_as = 0.0f32;
            for g in 0..16 {
                let v = &rblk[16 * g..16 * (g + 1)];
                let (mut min_v, mut max_v) = (0.0f32, 0.0f32);
                for &x in v {
                    if x < min_v {
                        min_v = x;
                    }
                    if x > max_v {
                        max_v = x;
                    }
                }
                if max_v - min_v >= 1e-12 {
                    let pos_isc = if max_v > 0.0 && -min_v <= (4.0 / 3.0) * max_v {
                        3.0 / max_v
                    } else {
                        -4.0 / min_v
                    };
                    let neg_isc = if max_v > 0.0 && -min_v <= (3.0 / 4.0) * max_v {
                        -4.0 / max_v
                    } else if min_v < 0.0 {
                        3.0 / min_v
                    } else {
                        -4.0 / max_v
                    };
                    let mut best_err = f32::INFINITY;
                    let mut best_sg = 0.0f32;
                    for isc in [pos_isc, pos_isc * 1.12, neg_isc, neg_isc * 1.12] {
                        let (mut sum_lx, mut sum_l2) = (0.0f32, 0.0f32);
                        for &x in v {
                            let l = (isc * x).round().clamp(-4.0, 3.0);
                            sum_lx += x * l;
                            sum_l2 += l * l;
                        }
                        if sum_l2 <= 0.0 {
                            continue;
                        }
                        let sg = sum_lx / sum_l2;
                        let inv = 1.0 / sg;
                        let mut err = 0.0f32;
                        for &x in v {
                            let q = (x * inv).round().clamp(-4.0, 3.0);
                            let d = x - sg * q;
                            err += d * d;
                        }
                        if err < best_err {
                            best_err = err;
                            best_sg = sg;
                        }
                    }
                    g_scales[g] = best_sg;
                    let a = best_sg.abs();
                    if a > max_as {
                        max_as = a;
                    }
                }
            }
            let dh = kops::fp32_to_fp16(max_as / 31.5);
            o[2 * i..2 * i + 2].copy_from_slice(&dh.to_le_bytes());
            let d_eff = kernels::f16_to_f32(dh);
            let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
            for g in 0..16 {
                let sc_i = (g_scales[g] * inv_d).round().clamp(-32.0, 31.0) as i8;
                sc[i][g] = sc_i;
                let step = d_eff * (sc_i as f32);
                let inv_step = if step.abs() > 0.0 { 1.0 / step } else { 0.0 };
                let v = &rblk[16 * g..16 * (g + 1)];
                for l in 0..16 {
                    let q = (v[l] * inv_step).round_ties_even().clamp(-4.0, 3.0) as i8;
                    wq[i][16 * g + l] = (q + 4) as u8;
                }
            }
        }
        for g in 0..16 {
            for i in 0..4 {
                o[8 + 4 * g + i] = sc[i][g] as u8;
            }
            for t in 0..2 {
                let (ri, rj) = (2 * t, 2 * t + 1);
                for m in 0..16 {
                    let r = if m < 8 { ri } else { rj };
                    let w0 = wq[r][16 * g + (m % 8)];
                    let w1 = wq[r][16 * g + 8 + (m % 8)];
                    o[72 + 16 * g + m] |= ((w0 & 3) << (4 * t)) | ((w1 & 3) << (4 * t + 2));
                    let kb = 4 * (g % 2) + 2 * t;
                    o[328 + 16 * (g / 2) + m] |= ((!w0 >> 2) & 1) << kb | ((!w1 >> 2) & 1) << (kb + 1);
                }
            }
        }
    }
}

/// Quantizes 4 contiguous FP32 rows (`rows4`, each `k` cols where `k = nb * 256`) directly into `Q2_32`
/// (`336 B/block = 2.625 bpw`, 32-weight groups, 6-bit scales & mins, zero intermediate row buffers).
#[cfg(target_arch = "aarch64")]
fn quantize_quad_q232_lay(rows4: &[f32], k: usize, out: &mut [u8]) {
    let nb = k / 256;
    let lb = kernels::neon::Q232_LAY_BYTES;
    debug_assert!(rows4.len() >= 4 * k && out.len() >= nb * lb);
    let mut wq = [[0u8; 256]; 4];
    for b in 0..nb {
        let o = &mut out[b * lb..(b + 1) * lb];
        o.fill(0);
        for r in 0..4 {
            let rblk = &rows4[r * k + b * 256..r * k + (b + 1) * 256];
            let mut dl = [0.0f32; 8];
            let mut ml = [0.0f32; 8];
            let mut max_dl = 0.0f32;
            let mut max_ml = 0.0f32;
            for g in 0..8 {
                let sub = &rblk[32 * g..32 * (g + 1)];
                let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
                for &x in sub {
                    if x < min_v { min_v = x; }
                    if x > max_v { max_v = x; }
                }
                if max_v - min_v < 1e-12 {
                    continue;
                }
                let min_c = if min_v < 0.0 { -min_v } else { 0.0 };
                let span = max_v + min_c;
                if span < 1e-12 {
                    continue;
                }
                let mut scale = span / 3.0;
                let mut off = min_c;
                // 1-step least-squares fit of (scale, -off) for q in {0, 1, 2, 3}.
                let inv = 1.0 / scale;
                let (mut sq, mut sq2, mut sx, mut sqx) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                for &x in sub {
                    let q = ((x + off) * inv).round().clamp(0.0, 3.0);
                    sq += q;
                    sq2 += q * q;
                    sx += x;
                    sqx += q * x;
                }
                let det = 32.0 * sq2 - sq * sq;
                if det > 1e-6 {
                    let s_new = (32.0 * sqx - sq * sx) / det;
                    let b_new = (sq2 * sx - sq * sqx) / det;
                    if s_new > 0.0 && b_new <= 0.0 {
                        scale = s_new;
                        off = -b_new;
                    }
                }
                dl[g] = scale;
                ml[g] = off;
                if scale > max_dl { max_dl = scale; }
                if off > max_ml { max_ml = off; }
            }
            let dh = kops::fp32_to_fp16(max_dl / 63.0);
            let mh = kops::fp32_to_fp16(max_ml / 63.0);
            o[2 * r..2 * r + 2].copy_from_slice(&dh.to_le_bytes());
            o[8 + 2 * r..8 + 2 * r + 2].copy_from_slice(&mh.to_le_bytes());
            let d_eff = kernels::f16_to_f32(dh);
            let m_eff = kernels::f16_to_f32(mh);
            let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
            let inv_m = if m_eff > 0.0 { 1.0 / m_eff } else { 0.0 };
            for g in 0..8 {
                let sc_i = (dl[g] * inv_d).round().clamp(0.0, 63.0) as u8;
                let mn_i = (ml[g] * inv_m).round().clamp(0.0, 63.0) as u8;
                o[16 + 4 * g + r] = sc_i;
                o[48 + 4 * g + r] = mn_i;
                let sg = d_eff * sc_i as f32;
                let mg = m_eff * mn_i as f32;
                let inv_sg = if sg > 0.0 { 1.0 / sg } else { 0.0 };
                for l in 0..32 {
                    wq[r][32 * g + l] = if sg > 0.0 {
                        ((rblk[32 * g + l] + mg) * inv_sg).round().clamp(0.0, 3.0) as u8
                    } else {
                        0
                    };
                }
            }
        }
        for g in 0..8 {
            for t in 0..2 {
                for j in 0..16 {
                    let r = 2 * t + (j / 8);
                    let w = 32 * g + (j % 8);
                    o[80 + (2 * g + t) * 16 + j] =
                        (wq[r][w] & 3) | ((wq[r][w + 8] & 3) << 2) | ((wq[r][w + 16] & 3) << 4) | ((wq[r][w + 24] & 3) << 6);
                }
            }
        }
    }
}

/// Directly streams a `TY_FITQ2` matrix (128-row groups) into 4-row laid-out `Q4_K+KLAY`, `Q3_K+KLAY`, or `Q4_0+Q4X4`
/// bytes with zero intermediate full-matrix allocation.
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
        ExpFmt::Q3KLay => {
            let quad = nb * kernels::neon::Q3_LAY_BYTES;
            let mut out = vec![0u8; (view.rows_n / 4) * quad];
            for g in 0..ng {
                if !kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
                    return None;
                }
                for q4 in 0..32 {
                    let r0 = q4 * 4 * k;
                    let qi = g * 32 + q4;
                    quantize_quad_q3k_lay(&gbuf[r0..r0 + 4 * k], k, &mut out[qi * quad..(qi + 1) * quad]);
                }
            }
            advise_hugepage(&out);
            Some(out)
        }
        ExpFmt::Q2KLay => {
            let quad = nb * kernels::neon::Q232_LAY_BYTES;
            let mut out = vec![0u8; (view.rows_n / 4) * quad];
            for g in 0..ng {
                if !kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
                    return None;
                }
                for q4 in 0..32 {
                    let r0 = q4 * 4 * k;
                    let qi = g * 32 + q4;
                    quantize_quad_q232_lay(&gbuf[r0..r0 + 4 * k], k, &mut out[qi * quad..(qi + 1) * quad]);
                }
            }
            advise_hugepage(&out);
            Some(out)
        }
        ExpFmt::Mixed => unreachable!("ExpFmt::Mixed resolves per matrix before calling promote_fitq2_mat_to_lay"),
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
static PROMOTE_MIX_COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(target_arch = "aarch64")]
static PROMOTE_CODE_COUNTS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];

#[cfg(target_arch = "aarch64")]
#[inline]
fn pick_mixed_exp_fmt(m: &OwnedMat) -> (ExpFmt, u8) {
    if let Some(v) = kernels::fitq2::Fitq2View::parse(&m.data)
        && let Some(idx) = kernels::fitq2::code_index(v.code_id)
    {
        if idx < 16 {
            PROMOTE_CODE_COUNTS[idx].fetch_add(1, Ordering::Relaxed);
        }
        let k_x4 = kernels::fitq2::CODE_TABLE[idx].k_x4;
        if k_x4 <= 10 {
            return (ExpFmt::Q2KLay, 10);
        } else if k_x4 <= 14 {
            return (ExpFmt::Q3KLay, 11);
        }
    }
    (ExpFmt::Q4KLay, 12)
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn klay_quad_bytes(ty: u8, nb: usize) -> usize {
    match ty {
        10 => nb * kernels::neon::Q232_LAY_BYTES,
        11 => nb * kernels::neon::Q3_LAY_BYTES,
        _ => nb * kernels::neon::q45k_lay_bytes(false),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn klay_matmul_ty(ty: u8, w: &[u8], rows: usize, x: &[kernels::BlockQ8K], nv: usize, y: *mut f32, y_stride: usize) {
    unsafe {
        match ty {
            10 => kernels::neon::q232_lay_matmul(w, rows, x, nv, y, y_stride),
            11 => kernels::neon::q3k_lay_matmul(w, rows, x, nv, y, y_stride),
            _ => kernels::neon::q45k_lay_matmul(false, w, rows, x, nv, y, y_stride),
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn klay_gemm_or_sdot_ty(
    ty: u8,
    w: &[u8],
    rows: usize,
    x: &[kernels::BlockQ8K],
    m: usize,
    nb: usize,
    y: *mut f32,
    y_stride: usize,
    pk6: &mut Vec<kernels::neon::PackedQ6>,
    pkk: &mut Vec<kernels::neon::PackedK>,
) {
    unsafe {
        if m >= 4 && has_i8mm() {
            match ty {
                10 => {
                    let plen = kernels::neon::pack_k_len(m, nb);
                    if pkk.len() < plen {
                        pkk.resize(plen, kernels::neon::PackedK::default());
                    }
                    kernels::neon::pack_k(x, m, &mut pkk[..plen]);
                    kernels::neon::gemm_q232_lay(w, rows, &pkk[..plen], m, nb, y, y_stride);
                }
                11 => {
                    let plen = kernels::neon::pack_q6_len(m, nb);
                    if pk6.len() < plen {
                        pk6.resize(plen, kernels::neon::PackedQ6::default());
                    }
                    kernels::neon::pack_q6(x, m, &mut pk6[..plen]);
                    kernels::neon::gemm_q3_lay(w, rows, &pk6[..plen], m, nb, y, y_stride);
                }
                _ => {
                    let plen = kernels::neon::pack_k_len(m, nb);
                    if pkk.len() < plen {
                        pkk.resize(plen, kernels::neon::PackedK::default());
                    }
                    kernels::neon::pack_k(x, m, &mut pkk[..plen]);
                    kernels::neon::gemm_q45k_lay(false, w, rows, &pkk[..plen], m, nb, y, y_stride);
                }
            }
        } else {
            klay_matmul_ty(ty, w, rows, x, m, y, y_stride);
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn promote_one_expert(up: &OwnedMat, dn: &OwnedMat, fmt: ExpFmt) -> Option<(ExpWeights, usize)> {
    let (up_fmt, up_ty, dn_fmt, dn_ty) = match fmt {
        ExpFmt::Mixed => {
            let (uf, ut) = pick_mixed_exp_fmt(up);
            let (df, dt) = pick_mixed_exp_fmt(dn);
            PROMOTE_MIX_COUNTS[(ut - 10) as usize].fetch_add(1, Ordering::Relaxed);
            PROMOTE_MIX_COUNTS[(dt - 10) as usize].fetch_add(1, Ordering::Relaxed);
            (uf, ut, df, dt)
        }
        ExpFmt::Q2KLay => (ExpFmt::Q2KLay, 10, ExpFmt::Q2KLay, 10),
        ExpFmt::Q3KLay => (ExpFmt::Q3KLay, 11, ExpFmt::Q3KLay, 11),
        ExpFmt::Q4KLay => (ExpFmt::Q4KLay, 12, ExpFmt::Q4KLay, 12),
        ExpFmt::Q4X4 => (ExpFmt::Q4X4, 2, ExpFmt::Q4X4, 2),
    };
    let up_l = promote_fitq2_mat_to_lay(up, up_fmt)?;
    let dn_l = promote_fitq2_mat_to_lay(dn, dn_fmt)?;
    let gross_bytes = up_l.len() + dn_l.len();
    let w = if up_ty != dn_ty {
        ExpWeights::MixedLay { up: up_l, dn: dn_l, up_ty, dn_ty, d_ff: up.rows, lat: dn.rows }
    } else {
        match up_fmt {
            ExpFmt::Q4KLay => ExpWeights::Q4KLay { up: up_l, dn: dn_l, d_ff: up.rows, lat: dn.rows },
            ExpFmt::Q3KLay => ExpWeights::Q3KLay { up: up_l, dn: dn_l, d_ff: up.rows, lat: dn.rows },
            ExpFmt::Q2KLay => ExpWeights::Q2KLay { up: up_l, dn: dn_l, d_ff: up.rows, lat: dn.rows },
            ExpFmt::Q4X4 => ExpWeights::Q4X4 { up: up_l, dn: dn_l, d_ff: up.rows, lat: dn.rows },
            ExpFmt::Mixed => unreachable!(),
        }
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
    let est_per_half = match cfg.fmt {
        ExpFmt::Q2KLay | ExpFmt::Mixed => 1_050_000usize,
        ExpFmt::Q3KLay => 1_400_000usize,
        _ => 1_850_000usize,
    };
    let est_gross = slots
        .get(todo[0].1)
        .and_then(|s| match &s.w {
            ExpWeights::Fitq2(up, _) => Some(if up.rows >= 3072 { est_per_half * 2 } else { est_per_half }),
            _ => None,
        })
        .unwrap_or(est_per_half);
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
    each(ng, &|g| {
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
                    10 => quantize_row_q2_k(row, dst),
                    11 => quantize_row_q3_k(row, dst),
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

/// Unpacks a `TY_FITQ2` slab into GGML `(Q4_0/Q5_0/Q8_0/Q4_K/Q5_K/Q6_K)` with optional trailing zero-padding
/// on input columns (`cols_pad >= view.cols_k`, multiple of `qk`).
pub(crate) fn unpack_fitq2_to_ggml_padded(
    m: &Mat<'_>,
    target_ty: u32,
    cols_pad: usize,
) -> Option<(u32, usize, usize, Vec<u8>)> {
    if m.ty != kernels::TY_FITQ2 {
        return None;
    }
    let view = kernels::fitq2::Fitq2View::parse(m.data)?;
    let (bs, qk) = kernels::dequant::block_geometry(target_ty)?;
    if !view.rows_n.is_multiple_of(128)
        || cols_pad < view.cols_k
        || !cols_pad.is_multiple_of(qk)
        || view.rot_out > 128
        || !128usize.is_multiple_of(view.rot_out.max(1))
    {
        return None;
    }
    let ob = (cols_pad / qk) * bs;
    let mut out = vec![0u8; view.rows_n * ob];
    let k = view.cols_k;
    let ng = view.rows_n / 128;
    let op = SyncPtr::new(&mut out);
    each(ng, &|g| {
        let mut gbuf = vec![0.0f32; 128 * k];
        if kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
            let mut pad_row = if cols_pad > k { vec![0.0f32; cols_pad] } else { Vec::new() };
            // SAFETY: each group `g` owns disjoint `128 * ob` bytes in `out`.
            let chunk = unsafe { op.slice(g * 128 * ob, 128 * ob) };
            for rl in 0..128 {
                let row = if cols_pad > k {
                    pad_row[..k].copy_from_slice(&gbuf[rl * k..(rl + 1) * k]);
                    &pad_row[..]
                } else {
                    &gbuf[rl * k..(rl + 1) * k]
                };
                let dst = &mut chunk[rl * ob..(rl + 1) * ob];
                match target_ty {
                    2 => quantize_row_q4_0(row, dst),
                    6 => quantize_row_q5_0(row, dst),
                    8 => quantize_row_q8_0(row, dst),
                    10 => quantize_row_q2_k(row, dst),
                    11 => quantize_row_q3_k(row, dst),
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
    Some((target_ty, view.rows_n, cols_pad, out))
}

struct Bf16OverrideEntry {
    rows: usize,
    cols: usize,
    data_off: u64,
}

/// Zero-dependency BF16 `.safetensors` sidecar reader (`TORC_OVERRIDE_FILE`) for direct load-time dense overrides
/// (e.g. BreadChonk v4.0 `attn_qkv`, `attn_wo`, `shared_w1`, `shared_w2`) without double-quantization or mmap bloat.
struct SafetensorsOverride {
    path: String,
    file: std::fs::File,
    tensors: std::collections::HashMap<String, Bf16OverrideEntry>,
}

impl SafetensorsOverride {
    fn open(path: &str) -> Result<Self> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)
            .map_err(|e| format::Error(format!("TORC_OVERRIDE_FILE open {path}: {e}")))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format::Error(format!("TORC_OVERRIDE_FILE header len {path}: {e}")))?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        if hdr_len == 0 || hdr_len > (64 << 20) {
            return err(format!("TORC_OVERRIDE_FILE invalid header_len={hdr_len} in {path}"));
        }
        let mut hdr_bytes = vec![0u8; hdr_len];
        file.read_exact(&mut hdr_bytes)
            .map_err(|e| format::Error(format!("TORC_OVERRIDE_FILE header read {path}: {e}")))?;
        let root: serde_json::Value = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| format::Error(format!("TORC_OVERRIDE_FILE JSON {path}: {e}")))?;
        let obj = root
            .as_object()
            .ok_or_else(|| format::Error(format!("TORC_OVERRIDE_FILE {path}: root not object")))?;
        let data_base = 8u64 + hdr_len as u64;
        let mut tensors = std::collections::HashMap::new();
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let Some(m) = v.as_object() else { continue };
            let dtype = m.get("dtype").and_then(|x| x.as_str()).unwrap_or("");
            if dtype != "BF16" {
                return err(format!("TORC_OVERRIDE_FILE {path}: tensor {k} dtype={dtype} (expected BF16)"));
            }
            let shape = m.get("shape").and_then(|x| x.as_array());
            let offs = m.get("data_offsets").and_then(|x| x.as_array());
            let (Some(sh), Some(of)) = (shape, offs) else {
                return err(format!("TORC_OVERRIDE_FILE {path}: tensor {k} missing shape/offsets"));
            };
            if sh.len() != 2 || of.len() != 2 {
                return err(format!("TORC_OVERRIDE_FILE {path}: tensor {k} must be 2D"));
            }
            let rows = sh[0].as_u64().unwrap_or(0) as usize;
            let cols = sh[1].as_u64().unwrap_or(0) as usize;
            let s0 = of[0].as_u64().unwrap_or(0);
            let s1 = of[1].as_u64().unwrap_or(0);
            if s1.saturating_sub(s0) != (rows * cols * 2) as u64 {
                return err(format!("TORC_OVERRIDE_FILE {path}: tensor {k} byte length mismatch"));
            }
            tensors.insert(k.clone(), Bf16OverrideEntry { rows, cols, data_off: data_base + s0 });
        }
        Ok(Self { path: path.to_string(), file, tensors })
    }

    fn quantize_rect(
        &self,
        name: &str,
        r0: usize,
        r1: usize,
        c0: usize,
        c1: usize,
        target_ty: u32,
    ) -> Option<OwnedMat> {
        let ent = self.tensors.get(name)?;
        if r1 <= r0 || r1 > ent.rows || c1 <= c0 || c1 > ent.cols {
            eprintln!(
                "nemochonk override: shape bounds mismatch on {name}: want [{r0}..{r1}, {c0}..{c1}] vs [{}, {}]",
                ent.rows, ent.cols
            );
            return None;
        }
        let out_rows = r1 - r0;
        let out_cols = c1 - c0;
        let (bs, qk) = kernels::dequant::block_geometry(target_ty)?;
        if !out_cols.is_multiple_of(qk) {
            return None;
        }
        let raw_off = ent.data_off + (r0 * ent.cols * 2) as u64;
        let mut bf16_bytes = vec![0u8; out_rows * ent.cols * 2];
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            if self.file.read_exact_at(&mut bf16_bytes, raw_off).is_err() {
                return None;
            }
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = self.file.try_clone().ok()?;
            f.seek(SeekFrom::Start(raw_off)).ok()?;
            f.read_exact(&mut bf16_bytes).ok()?;
        }
        let ob = (out_cols / qk) * bs;
        let mut out = vec![0u8; out_rows * ob];
        let op = SyncPtr::new(&mut out);
        let full_cols = ent.cols;
        let src_ref = &bf16_bytes;
        const RCHUNK: usize = 32;
        let n_chunks = out_rows.div_ceil(RCHUNK);
        each(n_chunks, &|ci| {
            let rr0 = ci * RCHUNK;
            let rr1 = (rr0 + RCHUNK).min(out_rows);
            let mut row_f = vec![0.0f32; out_cols];
            // SAFETY: each `ci` owns disjoint `[rr0*ob .. rr1*ob]` in `out`.
            let dst_chunk = unsafe { op.slice(rr0 * ob, (rr1 - rr0) * ob) };
            for r in rr0..rr1 {
                let s_base = (r * full_cols + c0) * 2;
                for c in 0..out_cols {
                    let u = u16::from_le_bytes([src_ref[s_base + 2 * c], src_ref[s_base + 2 * c + 1]]);
                    row_f[c] = f32::from_bits((u as u32) << 16);
                }
                let dst = &mut dst_chunk[(r - rr0) * ob..(r - rr0 + 1) * ob];
                match target_ty {
                    2 => quantize_row_q4_0(&row_f, dst),
                    6 => quantize_row_q5_0(&row_f, dst),
                    8 => quantize_row_q8_0(&row_f, dst),
                    12 => quantize_row_q4_k(&row_f, dst),
                    13 => quantize_row_q5_k(&row_f, dst),
                    14 => quantize_row_q6_k(&row_f, dst),
                    _ => {}
                }
            }
        });
        advise_hugepage(&out);
        Some(OwnedMat { ty: target_ty, rows: out_rows, cols: out_cols, data: out })
    }
}

impl Drop for SafetensorsOverride {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            unsafe extern "C" {
                fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
            }
            unsafe {
                let _ = posix_fadvise(self.file.as_raw_fd(), 0, 0, 4 /* POSIX_FADV_DONTNEED */);
            }
        }
    }
}

pub(crate) fn quantize_row_q4_k_pub(v_row: &[f32], o_row: &mut [u8]) {
    quantize_row_q4_k(v_row, o_row);
}

pub(crate) fn build_fitq2_draft_q4(data: &[u8], rows: usize, cols: usize) -> Option<Vec<u8>> {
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

/// Builds a compact `Q4_K` (+ `KLAY`) draft head over a sorted ascending slice of vocabulary token `ids`.
/// Each 128-row FITQ 2.0 group containing >=1 selected token is dequantized at most once in parallel.
fn build_fitq2_draft_q4_ids(data: &[u8], ids: &[u32], cols: usize) -> Option<Vec<u8>> {
    let view = kernels::fitq2::Fitq2View::parse(data)?;
    let n_ids = ids.len();
    if n_ids == 0 || !n_ids.is_multiple_of(4) || !cols.is_multiple_of(256) || view.cols_k != cols {
        return None;
    }
    if ids.last().is_some_and(|&mx| mx as usize >= view.rows_n) {
        return None;
    }
    let mut group_spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut i = 0usize;
    while i < n_ids {
        let g = (ids[i] as usize) / 128;
        let mut j = i + 1;
        while j < n_ids && (ids[j] as usize) / 128 == g {
            j += 1;
        }
        group_spans.push((g, i, j));
        i = j;
    }
    let ob = (cols / 256) * 144;
    let mut out = vec![0u8; n_ids * ob];
    let op = SyncPtr::new(&mut out);
    let spans_ref = &group_spans;
    crate::pool::par_for(spans_ref.len(), &|si| {
        let (g, a, b) = spans_ref[si];
        let mut gbuf = vec![0f32; 128 * cols];
        if kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
            // SAFETY: `spans_ref` partitions `0..n_ids` into strictly disjoint `[a..b]` ranges.
            let dst = unsafe { op.slice(a * ob, (b - a) * ob) };
            for (k, &tid) in ids[a..b].iter().enumerate() {
                let rl = (tid as usize) % 128;
                quantize_row_q4_k(&gbuf[rl * cols..(rl + 1) * cols], &mut dst[k * ob..(k + 1) * ob]);
            }
        }
    });
    advise_hugepage(&out);
    Some(out)
}

/// Selects `dv` (64-aligned) prioritized Tekken token IDs across `0..n_vocab` so all ASCII/code/JSON/English/punctuation
/// and common Latin/math tokens across the full 131K multilingual BPE table fit inside the compact `Q4_K+KLAY` draft head.
fn select_prioritized_draft_ids(meta_bytes: &[u8], n_vocab: usize, dv: usize) -> Vec<u32> {
    use format::meta::{Meta, Value};
    if dv == 0 || dv >= n_vocab {
        return Vec::new();
    }
    let Ok(m) = Meta::parse(meta_bytes) else { return Vec::new() };
    let Some(Value::Array(_, toks)) = m.get("tokenizer.ggml.tokens") else { return Vec::new() };
    if toks.len() < n_vocab {
        return Vec::new();
    }
    let mut char_to_b = [u16::MAX; 512];
    let mut extra = 0u32;
    for b in 0..256u32 {
        let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let ch = if keep { b } else { extra += 1; 255 + extra };
        if (ch as usize) < char_to_b.len() {
            char_to_b[ch as usize] = b as u16;
        }
    }
    let mut ranked: Vec<(u8, u32)> = Vec::with_capacity(n_vocab);
    let mut raw = Vec::with_capacity(64);
    for id in 0..n_vocab {
        if id < 1024 {
            ranked.push((0, id as u32));
            continue;
        }
        let Some(Value::Str(s)) = toks.get(id) else {
            ranked.push((3, id as u32));
            continue;
        };
        raw.clear();
        let mut ok_gpt2 = true;
        for ch in s.chars() {
            let cu = ch as usize;
            if cu < char_to_b.len() && char_to_b[cu] != u16::MAX {
                raw.push(char_to_b[cu] as u8);
            } else {
                ok_gpt2 = false;
                break;
            }
        }
        if !ok_gpt2 || raw.is_empty() {
            ranked.push((3, id as u32));
            continue;
        }
        let all_ascii = raw.iter().all(|&b| matches!(b, 0x09 | 0x0A | 0x0D | 0x20..=0x7E));
        if all_ascii {
            ranked.push((1, id as u32));
            continue;
        }
        if let Ok(utf8) = core::str::from_utf8(&raw)
            && utf8.chars().all(|c| c <= '\u{03FF}' || ('\u{2000}'..='\u{22FF}').contains(&c))
        {
            ranked.push((2, id as u32));
        } else {
            ranked.push((3, id as u32));
        }
    }
    ranked.sort_unstable();
    let mut ids: Vec<u32> = ranked.into_iter().take(dv).map(|(_, id)| id).collect();
    ids.sort_unstable();
    ids
}

/// Two-stage exact-certificate output head (`TORC_LM_HEAD_2S=256|512`):
/// Stage 1 projects `x_par = U @ x` and evaluates a compact `Q4_K+KLAY` preview (`18 MiB` at R=256).
/// Stage 2 evaluates exact `head_half` on top-`k0` candidates and exchanges the 8-byte global lower bound `L`.
/// Stage 3 proves every remaining row `s_i + e_perp[i]*||x_perp|| + e_q[i]*||x_par|| <= L` (exact Cauchy-Schwarz)
/// or evaluates only surviving rows (falling back to full `head_half` if survivors > `max_check`).
pub(crate) struct LmHead2S {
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
    /// Exact per-row weight norm `||w_i||_2` (bounds activation quantization error in exact certificate).
    w_norm: Vec<f32>,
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
    /// Builds a generic 2-stage exact argmax output head from any `Mat` (standard GGML types or `TY_FITQ2`).
    pub(crate) fn build_from_mat(head: Mat<'_>, rank: usize, basis_path: Option<&str>) -> Option<LmHead2S> {
        let rows = head.rows;
        let dm = head.cols;
        if rank == 0 || !rank.is_multiple_of(256) || rank > dm || !rows.is_multiple_of(4) {
            return None;
        }
        let is_fitq2 = head.ty == kernels::TY_FITQ2;
        let ftq_view = if is_fitq2 {
            let v = kernels::fitq2::Fitq2View::parse(head.data)?;
            if !v.rows_n.is_multiple_of(128) || v.cols_k != dm || v.rot_out > 128 {
                return None;
            }
            Some(v)
        } else {
            None
        };
        let rb = if is_fitq2 {
            0
        } else {
            let (bs, qk) = kernels::dequant::block_geometry(head.ty)?;
            let r = (dm / qk) * bs;
            if head.data.len() < rows * r {
                return None;
            }
            r
        };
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
            let n_sub = rows.min(4096);
            let mut w_sub = vec![0.0f32; n_sub * dm];
            let wsp = SyncPtr::new(&mut w_sub);
            if let Some(ref view) = ftq_view {
                let ng = view.rows_n / 128;
                let n_grp = (n_sub / 128).min(ng).max(1);
                let g_stride = (ng / n_grp).max(1);
                crate::pool::par_for(n_grp, &|gi| {
                    let g = (gi * g_stride).min(ng - 1);
                    let mut gbuf = vec![0.0f32; 128 * dm];
                    if kernels::fitq2::fitq2_dequant_group128_f32(view, g, &mut gbuf) {
                        let dst = unsafe { wsp.slice(gi * 128 * dm, 128 * dm) };
                        dst.copy_from_slice(&gbuf);
                    }
                });
            } else {
                let stride = (rows / n_sub).max(1);
                let hdata = head.data;
                let hty = head.ty;
                crate::pool::par_for(n_sub, &|si| {
                    let r = si * stride;
                    let dst = unsafe { wsp.slice(si * dm, dm) };
                    kops::dequantize(hty, &hdata[r * rb..(r + 1) * rb], dst);
                });
            }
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
                if mgs_orthonormalize(&mut u_next, rank, dm) < rank {
                    return None;
                }
                u = u_next;
            }
        }
        let p_rb = (rank / 256) * 144;
        let mut p_q4k = vec![0u8; rows * p_rb];
        let mut e_perp = vec![0.0f32; rows];
        let mut e_q = vec![0.0f32; rows];
        let mut w_norm = vec![0.0f32; rows];
        let pp = SyncPtr::new(&mut p_q4k);
        let epp = SyncPtr::new(&mut e_perp);
        let eqp = SyncPtr::new(&mut e_q);
        let wnp = SyncPtr::new(&mut w_norm);
        let u_ro: &[f32] = &u;
        if let Some(ref view) = ftq_view {
            let ng = rows / 128;
            crate::pool::par_for(ng, &|g| {
                let mut gbuf = vec![0.0f32; 128 * dm];
                let mut p_row = vec![0.0f32; rank];
                let mut p_hat = vec![0.0f32; rank];
                if !kernels::fitq2::fitq2_dequant_group128_f32(view, g, &mut gbuf) {
                    return;
                }
                for rl in 0..128 {
                    let r = g * 128 + rl;
                    let w_row = &gbuf[rl * dm..(rl + 1) * dm];
                    let nw2 = kops::dot_f32(w_row, w_row) as f64;
                    let mut np2 = 0.0f64;
                    for k in 0..rank {
                        let v = kops::dot_f32(w_row, &u_ro[k * dm..(k + 1) * dm]);
                        p_row[k] = v;
                        np2 += (v as f64) * (v as f64);
                    }
                    let ep = (nw2 - np2).max(0.0).sqrt() as f32;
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
                        *wnp.at(r) = nw2.sqrt() as f32;
                    }
                }
            });
        } else {
            let hdata = head.data;
            let hty = head.ty;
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
                        *wnp.at(r) = nw2.sqrt() as f32;
                    }
                }
            });
        }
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
            "lm_head_2s: built R={rank} ty={} ({}, {:.1} MiB Q4_K+KLAY, mode={}, k0={k0}, max_check={max_check}, audit={audit}) in {:.2} s",
            head.ty,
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
            w_norm,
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

    /// Evaluates exact argmax for a single row `x[dm]` against any `Mat` (GGML or `TY_FITQ2`), clamped to `n_vocab`.
    /// When `xq_opt` is `Some(xq)`, activation preparation matches the caller's ordinary full head (`Mat::apply(xq)`).
    pub(crate) fn eval_mat_argmax(
        &mut self,
        x: &[f32],
        xq_opt: Option<kernels::Q8s<'_>>,
        head: Mat<'_>,
        n_vocab: usize,
    ) -> (u32, f32) {
        let dm = self.dm;
        let rank = self.rank;
        let rows = self.rows;
        let nv = n_vocab.min(rows);
        let mut x_par = vec![0.0f32; rank];
        let nx2 = kops::dot_f32(x, x) as f64;
        if rank >= 64 && !crate::pool::in_job() {
            let xpp = SyncPtr::new(&mut x_par);
            let u_ro: &[f32] = &self.u;
            let n_parts = crate::pool::get().threads.max(1).min(rank);
            let chunk = rank.div_ceil(n_parts);
            crate::pool::par_for_token(n_parts, &|pi| {
                let k0 = pi * chunk;
                let k1 = (k0 + chunk).min(rank);
                for k in k0..k1 {
                    let v = kops::dot_f32(x, &u_ro[k * dm..(k + 1) * dm]);
                    unsafe { *xpp.at(k) = v; }
                }
            });
        } else {
            for k in 0..rank {
                x_par[k] = kops::dot_f32(x, &self.u[k * dm..(k + 1) * dm]);
            }
        }
        let nxp2 = kops::dot_f32(&x_par, &x_par) as f64;
        let nx_par = nxp2.sqrt() as f32;
        let nx_perp = (nx2 - nxp2).max(0.0).sqrt() as f32;
        self.sum_perp_ratio += if nx2 > 0.0 { (nx_perp as f64) / nx2.sqrt() } else { 0.0 };

        // Conservative activation quantization error slack for `Q8_0`/`Q8_K`/`Fitq2A8` (<= 0.5/127 per dim).
        // `||x - x_q||_2 <= 0.006 * ||x||_2` and `||x_par - x_par_q8k||_2 <= 0.006 * ||x_par||_2`.
        let err_act = 0.006 * (nx2.sqrt() as f32) + 0.006 * nx_par;

        thread_local! {
            static H2S_SCORES: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
            static H2S_TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        H2S_SCORES.with(|sc_cell| {
            let mut scores = sc_cell.borrow_mut();
            if scores.len() < rows {
                scores.resize(rows, 0.0);
            }
            let scores_sl = &mut scores[..rows];
            let p_mat = Mat { ty: 12, rows, cols: rank, data: &self.p_q4k };
            mm_group_cpu(&mut [(p_mat, scores_sl)], &x_par, rank, 1);

            // Parallel top-k0 selection (avoids single-threaded 4 MB Vec alloc + select_nth over 248K rows).
            let k0 = self.k0.min(nv);
            let n_parts = crate::pool::get().threads.max(1).min(16);
            let part_len = nv.div_ceil(n_parts);
            let mut part_tops: Vec<Vec<(f32, usize)>> = (0..n_parts).map(|_| Vec::new()).collect();
            let ptp = SyncPtr::new(&mut part_tops);
            let sc_ro: &[f32] = &scores_sl[..nv];
            crate::pool::par_for_token(n_parts, &|pi| {
                let a = pi * part_len;
                let b = (a + part_len).min(nv);
                if a >= b {
                    return;
                }
                let mut local: Vec<(f32, usize)> = Vec::with_capacity(k0 + 1);
                let mut min_v = f32::NEG_INFINITY;
                let mut min_pos = 0usize;
                for i in a..b {
                    let s = sc_ro[i];
                    if local.len() < k0 {
                        local.push((s, i));
                        if local.len() == k0 {
                            min_pos = 0;
                            min_v = local[0].0;
                            for (j, &(v, _)) in local.iter().enumerate().skip(1) {
                                if v < min_v {
                                    min_v = v;
                                    min_pos = j;
                                }
                            }
                        }
                    } else if s > min_v {
                        local[min_pos] = (s, i);
                        min_pos = 0;
                        min_v = local[0].0;
                        for (j, &(v, _)) in local.iter().enumerate().skip(1) {
                            if v < min_v {
                                min_v = v;
                                min_pos = j;
                            }
                        }
                    }
                }
                unsafe { *ptp.at(pi) = local; }
            });
            let mut merged: Vec<(f32, usize)> = Vec::with_capacity(n_parts * k0);
            for mut v in part_tops {
                merged.append(&mut v);
            }
            if merged.len() > k0 {
                merged.select_nth_unstable_by(k0 - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                merged.truncate(k0);
            }
            let thr = merged.iter().map(|&(s, _)| s).fold(f32::INFINITY, f32::min);
            let mut top_ids: Vec<usize> = merged.iter().map(|&(_, i)| i).collect();
            top_ids.sort_unstable();

            let is_fitq2 = head.ty == kernels::TY_FITQ2;
            let eval_full = || -> (usize, f32, Vec<f32>) {
                let mut full_lg = vec![0.0f32; rows];
                if let Some(xq) = xq_opt {
                    head.apply(xq, &mut full_lg);
                } else {
                    mm_group_cpu(&mut [(head, &mut full_lg)], x, dm, 1);
                }
                let bi = crate::ops::argmax(&full_lg[..nv]) as usize;
                let bv = full_lg[bi];
                (bi, bv, full_lg)
            };
            let eval_rows = |cand: &[usize]| -> (usize, f32) {
                if is_fitq2 {
                    let view = kernels::fitq2::Fitq2View::parse(head.data).expect("valid FTQ2 head");
                    let mut a8 = kernels::fitq2::Fitq2A8::default();
                    if let Some(xq) = xq_opt {
                        a8.prepare_from_q8g(xq.g, 1, xq.len(), view.cols_k, view.rot_in, view.suh_bits, false);
                    } else {
                        a8.prepare_from_f32(x, dm, 1, view.cols_k, view.rot_in, view.suh_bits, false);
                    }
                    let gr = view.rot_out.max(16);
                    let mut groups: Vec<usize> = cand.iter().map(|&r| r / gr).collect();
                    groups.sort_unstable();
                    groups.dedup();
                    let mut g_best = vec![(usize::MAX, f32::NEG_INFINITY); groups.len()];
                    H2S_TMP.with(|t_cell| {
                        let mut tmp = t_cell.borrow_mut();
                        if tmp.len() < view.rows_n {
                            tmp.resize(view.rows_n, 0.0);
                        }
                        let tp = SyncPtr::new(&mut tmp[..view.rows_n]);
                        let gbp = SyncPtr::new(&mut g_best);
                        let gref = &groups;
                        let a8ref = &a8;
                        crate::pool::par_for_token(gref.len(), &|gi| {
                            let g = gref[gi];
                            let r0 = g * gr;
                            let r1 = (r0 + gr).min(nv);
                            let ys = unsafe { tp.slice(0, view.rows_n) };
                            kernels::fitq2::fitq2_matmul_range(&view, a8ref, ys, view.rows_n, r0 / 16, (r0 + gr) / 16);
                            let mut bi = usize::MAX;
                            let mut bv = f32::NEG_INFINITY;
                            for r in r0..r1 {
                                let v = ys[r];
                                if v > bv || (v == bv && r < bi) {
                                    bv = v;
                                    bi = r;
                                }
                            }
                            unsafe { *gbp.at(gi) = (bi, bv); }
                        });
                    });
                    let mut bi = 0usize;
                    let mut bv = f32::NEG_INFINITY;
                    for (r, v) in g_best {
                        if v > bv || (v == bv && r < bi) {
                            bv = v;
                            bi = r;
                        }
                    }
                    (bi, bv)
                } else {
                    let (bs, qk) = kernels::dequant::block_geometry(head.ty).unwrap();
                    let rb = (dm / qk) * bs;
                    let mut xq_owned;
                    let xqv = if let Some(xq) = xq_opt {
                        xq
                    } else {
                        xq_owned = Q8::new(dm / QK);
                        let need_g = matches!(head.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39);
                        let need_k = matches!(head.ty, 10..=14 | 16..=18 | 21..=23 | 29);
                        quant_f32_to_q8_mode(x, dm, 1, &mut xq_owned, need_k, need_g);
                        xq_owned.view()
                    };
                    let mut bi = 0usize;
                    let mut bv = f32::NEG_INFINITY;
                    for &r in cand {
                        let mut one = [0.0f32; 1];
                        crate::moe::dot_rows(head.ty, &head.data[r * rb..(r + 1) * rb], rb, xqv, &mut one);
                        if one[0] > bv || (one[0] == bv && r < bi) {
                            bv = one[0];
                            bi = r;
                        }
                    }
                    (bi, bv)
                }
            };

            let (mut best_idx, mut best_val) = eval_rows(&top_ids);
            self.calls += 1;

            let (chosen_idx, chosen_val, surv_cnt, did_fallback) = if self.mode_faf {
                let ok = (best_val - thr) > (self.m0 + self.kappa * nx_perp);
                if ok {
                    self.fast += 1;
                    self.checked_rows += k0 as u64;
                    (best_idx, best_val, 0usize, false)
                } else {
                    self.fallback += 1;
                    self.checked_rows += nv as u64;
                    let (bi, bv, _) = eval_full();
                    (bi, bv, nv, true)
                }
            } else {
                let mut survivors: Vec<usize> = Vec::new();
                for i in 0..nv {
                    let ub = scores_sl[i]
                        + self.e_perp[i] * nx_perp
                        + self.e_q[i] * nx_par
                        + self.w_norm[i] * err_act
                        + 1e-3;
                    if ub > best_val && top_ids.binary_search(&i).is_err() {
                        survivors.push(i);
                    }
                }
                if survivors.is_empty() {
                    self.fast += 1;
                    self.checked_rows += k0 as u64;
                    (best_idx, best_val, 0usize, false)
                } else if survivors.len() <= self.max_check {
                    self.partial += 1;
                    self.checked_rows += (k0 + survivors.len()) as u64;
                    let (si, sv) = eval_rows(&survivors);
                    if sv > best_val || (sv == best_val && si < best_idx) {
                        best_idx = si;
                        best_val = sv;
                    }
                    (best_idx, best_val, survivors.len(), false)
                } else {
                    self.fallback += 1;
                    self.checked_rows += nv as u64;
                    let (bi, bv, _) = eval_full();
                    (bi, bv, survivors.len(), true)
                }
            };

            if self.audit && !did_fallback {
                let (fi, fv, full_lg) = eval_full();
                if fi == chosen_idx || full_lg[chosen_idx] >= fv {
                    self.audit_ok += 1;
                } else {
                    self.audit_mismatch += 1;
                    let ub_fi = scores_sl[fi]
                        + self.e_perp[fi] * nx_perp
                        + self.e_q[fi] * nx_par
                        + self.w_norm[fi] * err_act
                        + 1e-3;
                    eprintln!(
                        "lm_head_2s AUDIT MISMATCH call={} mode={} chosen=({chosen_idx},{chosen_val:.5},full={:.5}) full=({fi},{fv:.5}) diff={:.5} k0={k0} surv={surv_cnt} nx_perp={nx_perp:.4} score_fi={:.5} ub_fi={ub_fi:.5}",
                        self.calls,
                        if self.mode_faf { "faf" } else { "exact" },
                        full_lg[chosen_idx],
                        fv - full_lg[chosen_idx],
                        scores_sl[fi],
                    );
                }
            } else if self.audit && did_fallback {
                self.audit_ok += 1;
            }
            (chosen_idx as u32, chosen_val)
        })
    }

    pub(crate) fn from_env_mat(head: Mat<'_>) -> Option<LmHead2S> {
        let rank = crate::switches::num::<usize>("TORC_LM_HEAD_2S").unwrap_or(0);
        if rank == 0 {
            return None;
        }
        let basis_path = crate::switches::get("TORC_LM_HEAD_2S_BASIS");
        LmHead2S::build_from_mat(head, rank, basis_path.as_deref())
    }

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
        let mut w_norm = vec![0.0f32; rows];
        let pp = SyncPtr::new(&mut p_q4k);
        let epp = SyncPtr::new(&mut e_perp);
        let eqp = SyncPtr::new(&mut e_q);
        let wnp = SyncPtr::new(&mut w_norm);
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
                    *wnp.at(r) = nw2.sqrt() as f32;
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
            w_norm,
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

    /// Evaluates exact argmax for a single row (`x[dm]`) locally without TP communication.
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

    pub(crate) fn summary_and_reset(&mut self) -> Option<String> {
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

/// Top-K logit wire compression for PP=3 sampled decode (`TORC_PP_LOGITS_TOPK`, default `512`; `0` = full f32).
fn pp_logits_topk(nv: usize) -> usize {
    let k = crate::switches::num::<usize>("TORC_PP_LOGITS_TOPK").unwrap_or(512);
    if k == 0 || k >= nv { 0 } else { k }
}

fn pack_topk_logits(logits: &[f32], n_rows: usize, nv: usize, topk: usize) -> Vec<u32> {
    let mut out = vec![u32::MAX; n_rows * 2 * topk];
    let neg_inf_bits = f32::NEG_INFINITY.to_bits();
    for r in 0..n_rows {
        let row = &logits[r * nv..(r + 1) * nv];
        let mut max_v = f32::NEG_INFINITY;
        for &v in row {
            if v > max_v {
                max_v = v;
            }
        }
        let cutoff = max_v - 20.0;
        let mut cands: Vec<(u32, f32)> = Vec::with_capacity(topk.min(1024));
        for (i, &v) in row.iter().enumerate() {
            if v >= cutoff {
                cands.push((i as u32, v));
            }
        }
        if cands.len() > topk {
            cands.select_nth_unstable_by(topk - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            cands.truncate(topk);
        }
        let base = r * 2 * topk;
        for (j, &(id, v)) in cands.iter().enumerate() {
            out[base + 2 * j] = id;
            out[base + 2 * j + 1] = v.to_bits();
        }
        for j in cands.len()..topk {
            out[base + 2 * j] = u32::MAX;
            out[base + 2 * j + 1] = neg_inf_bits;
        }
    }
    out
}

fn unpack_topk_logits(packed: &[u32], out_logits: &mut [f32], n_rows: usize, nv: usize, topk: usize) {
    out_logits[..n_rows * nv].fill(f32::NEG_INFINITY);
    for r in 0..n_rows {
        let base = r * 2 * topk;
        let row = &mut out_logits[r * nv..(r + 1) * nv];
        for j in 0..topk {
            let id = packed[base + 2 * j] as usize;
            if id < nv {
                row[id] = f32::from_bits(packed[base + 2 * j + 1]);
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn release_shadow_pages(buf: &[u8]) -> usize {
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
pub(crate) fn release_shadow_pages(_buf: &[u8]) -> usize {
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
    ffn_up_shexp: Option<OwnedMat>,
    ffn_down_shexp: Option<OwnedMat>,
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

/// Active 2/3-rank Tensor/Pipeline Parallel state (RDMA primary + tuned/async TCP fallback).
struct TpState {
    comm: crate::tp::TpComm,
    /// Owned layer range `[stage_l0..stage_l1)` for `TpMode::Pipe` (`0..n_layer` for TP modes).
    stage_l0: usize,
    stage_l1: usize,
    /// Per-layer RAM-resident experts (`experts[l][e]`, half-width in TP or full-width for owned stage in Pipe).
    experts: Vec<Vec<ExpSlot>>,
    /// Per-layer sharded dense weights (`n_layer` entries).
    layers: Vec<TpLayerWeights>,
    /// Output head (`nv / 2` rows in TP, full `nv` rows on tail rank in Pipe).
    head_half: Option<OwnedMat>,
    /// Optional 2-stage exact-certificate output head (`TORC_LM_HEAD_2S`).
    head_2s: Option<LmHead2S>,
    /// Optional Subspace-Deflated Split-RaBitQ output head (`MISFIT_LM_HEAD_RABITQ=1`).
    rabitq_head: Option<crate::rabitq_head::RabitqHead>,
}

/// Optional load-time remote TCP byte-range reader (`TORC_EXPERT_ADDR=host:port`) so a low-disk tail node
/// holds only the dense prefix on NVMe and streams its stage's routed experts once at startup over LAN.
struct RemoteExpertReader {
    conns: Vec<std::sync::Mutex<std::net::TcpStream>>,
}

impl RemoteExpertReader {
    fn connect(addr: &str, n_conns: usize) -> Result<Self> {
        let mut conns = Vec::with_capacity(n_conns);
        for ci in 0..n_conns {
            let mut last_err = String::new();
            let mut stream = None;
            for _ in 0..300 {
                match std::net::TcpStream::connect(addr) {
                    Ok(s) => {
                        let _ = s.set_nodelay(true);
                        stream = Some(s);
                        break;
                    }
                    Err(e) => {
                        last_err = e.to_string();
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            }
            let s = stream.ok_or_else(|| format::Error(format!("TORC_EXPERT_ADDR connect {addr} (#{ci}): {last_err}")))?;
            conns.push(std::sync::Mutex::new(s));
        }
        eprintln!("nemochonk tp: connected {n_conns} remote expert streams to {addr}");
        Ok(Self { conns })
    }

    fn read_exact_at(&self, idx: usize, off: u64, dst: &mut [u8]) -> Result<()> {
        use std::io::{Read, Write};
        let mut hdr = [0u8; 12];
        hdr[..8].copy_from_slice(&off.to_le_bytes());
        hdr[8..12].copy_from_slice(&(dst.len() as u32).to_le_bytes());
        let mut s = self.conns[idx % self.conns.len()].lock().unwrap_or_else(|p| p.into_inner());
        s.write_all(&hdr).map_err(|e| format::Error(format!("remote expert hdr w: {e}")))?;
        s.read_exact(dst).map_err(|e| format::Error(format!("remote expert r: {e}")))?;
        Ok(())
    }
}

#[cfg(target_os = "linux")]
pub(crate) fn advise_hugepage(buf: &[u8]) {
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
pub(crate) fn advise_hugepage(_buf: &[u8]) {}

fn slice_ggml_rows(ty: u32, data: &[u8], cols: usize, r0: usize, r1: usize) -> Option<Vec<u8>> {
    let (bs, qk) = kernels::dequant::block_geometry(ty)?;
    if !cols.is_multiple_of(qk) || r0 > r1 {
        return None;
    }
    let rb = (cols / qk) * bs;
    if r1 * rb > data.len() {
        return None;
    }
    Some(data[r0 * rb..r1 * rb].to_vec())
}

fn slice_ggml_cols(ty: u32, data: &[u8], rows: usize, cols_full: usize, c0: usize, c1: usize) -> Option<Vec<u8>> {
    let (bs, qk) = kernels::dequant::block_geometry(ty)?;
    if !cols_full.is_multiple_of(qk) || !c0.is_multiple_of(qk) || !c1.is_multiple_of(qk) || c0 > c1 || c1 > cols_full {
        return None;
    }
    let rb_full = (cols_full / qk) * bs;
    if rows * rb_full > data.len() {
        return None;
    }
    let b0 = (c0 / qk) * bs;
    let b1 = (c1 / qk) * bs;
    let rb_out = b1 - b0;
    let mut out = vec![0u8; rows * rb_out];
    for r in 0..rows {
        out[r * rb_out..(r + 1) * rb_out].copy_from_slice(&data[r * rb_full + b0..r * rb_full + b1]);
    }
    Some(out)
}

fn build_ggml_draft_q4_ids(ty: u32, data: &[u8], rb: usize, ids: &[u32], cols: usize) -> Option<Vec<u8>> {
    if ty == kernels::TY_FITQ2 || ids.is_empty() || !cols.is_multiple_of(256) || rb == 0 {
        return None;
    }
    kernels::dequant::block_geometry(ty)?;
    let ob = (cols / 256) * 144;
    let mut out = vec![0u8; ids.len() * ob];
    let op = SyncPtr::new(&mut out);
    crate::pool::par_for(ids.len(), &|i| {
        let id = ids[i] as usize;
        let mut row_f = vec![0.0f32; cols];
        kernels::ops::dequantize(ty, &data[id * rb..(id + 1) * rb], &mut row_f);
        // SAFETY: each `i` owns disjoint `[i*ob..(i+1)*ob]`.
        let dst = unsafe { op.slice(i * ob, ob) };
        quantize_row_q4_k(&row_f, dst);
    });
    Some(out)
}

fn repack_mat_to_q4_0(m: &Mat<'_>) -> Option<OwnedMat> {
    if m.ty == kernels::TY_FITQ2 {
        return unpack_fitq2_to_ggml(m, 2);
    }
    if m.rows == 0 || m.cols == 0 || !m.cols.is_multiple_of(32) {
        return None;
    }
    if m.ty == 2 {
        return Some(OwnedMat { ty: 2, rows: m.rows, cols: m.cols, data: m.data.to_vec() });
    }
    kernels::dequant::block_geometry(m.ty)?;
    let rb = m.data.len() / m.rows;
    let ob = (m.cols / 32) * 18;
    let mut out = vec![0u8; m.rows * ob];
    let mut row_f = vec![0.0f32; m.cols];
    for r in 0..m.rows {
        kernels::ops::dequantize(m.ty, &m.data[r * rb..(r + 1) * rb], &mut row_f);
        let o_row = &mut out[r * ob..(r + 1) * ob];
        for (b, o) in o_row.chunks_exact_mut(18).enumerate() {
            let v = &row_f[b * 32..b * 32 + 32];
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
    }
    Some(OwnedMat { ty: 2, rows: m.rows, cols: m.cols, data: out })
}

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
        let data = slice_ggml_cols(t.t.ty, t.data, t.shape().1, t.shape().0, c0, c1)
            .ok_or_else(|| format::Error(format!("nemochonk tp: failed ggml col slice {} [{c0}..{c1}] (ty={})", t.t.name, t.t.ty)))?;
        Ok(OwnedMat { ty: t.t.ty, rows: t.shape().1, cols: c1 - c0, data })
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
    #[cfg(feature = "hip")]
    hip_gdp_weights: Vec<Option<kernels::hip::HipGdpWeights>>,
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
    /// Optional single-box Split-RaBitQ output head (`MISFIT_LM_HEAD_RABITQ=1`) when `tp` is `None`.
    local_rabitq_head: Option<crate::rabitq_head::RabitqHead>,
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
    /// True if the model file contains native `blk.40` MTP weights (even when owned by rank 1 in `TpMode::Pipe`).
    has_mtp_head: bool,
    /// Pending MTP prefill flag bits (`16` = fill KV, `32` = note only) for the next `OP_PP_STAGE` on rank 0.
    pp_mtp_flags: u32,
    /// Rank-1 local MTP prefill seam state in `TpMode::Pipe`.
    pp_prev_h: Option<Vec<f32>>,
    pp_mtp_skipped: bool,
    pp_mtp_restarted: bool,
    pp_h_last: Vec<f32>,
    /// Layers preceding the last pipeline stage keep their experts on their stage owner.
    hybrid_split: usize,
    phase: Option<three_stage::Layouts>,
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
        let pipe_tp = tp_cfg.as_ref().is_some_and(|c| c.mode == crate::tp::TpMode::Pipe);
        let three_stage = tp_cfg.as_ref().is_some_and(|c| c.mode == crate::tp::TpMode::HybridPpTp);
        if three_stage
            && (!cfg!(all(target_os = "linux", target_arch = "aarch64"))
                || tp_cfg.as_ref().unwrap().world != 3
                || h.n_layer != 40
                || n_ctx > 131072)
        {
            return err("pp3_tp2 requires three Linux ARM64 ranks, a 40-layer trunk and up to 131072 tokens");
        }
        let mut hybrid_split = 0usize;
        let (stage_l0, stage_l1) = if pipe_tp || three_stage {
            let cfg = tp_cfg.as_ref().unwrap();
            let raw_split = crate::switches::get("TORC_PIPE_SPLIT").unwrap_or_default();
            if cfg.world == 3 {
                let parts: Vec<usize> = raw_split
                    .split(',')
                    .filter_map(|p| p.trim().parse::<usize>().ok())
                    .collect();
                let (s1, s2) = if parts.len() >= 2 {
                    (parts[0], parts[1])
                } else if h.n_layer == 40 {
                    (14, 27)
                } else {
                    (h.n_layer / 3, (2 * h.n_layer) / 3)
                };
                if s1 == 0 || s1 >= s2 || s2 >= h.n_layer {
                    return err(format!(
                        "nemochonk pp=3: invalid TORC_PIPE_SPLIT={raw_split:?} -> ({s1},{s2}) for n_layer={}",
                        h.n_layer
                    ));
                }
                if three_stage {
                    hybrid_split = s2;
                }
                match cfg.rank {
                    0 => (0, s1),
                    1 => (s1, s2),
                    _ => (s2, h.n_layer),
                }
            } else {
                let s1 = raw_split
                    .trim()
                    .parse::<usize>()
                    .unwrap_or(h.n_layer / 2)
                    .clamp(1, h.n_layer - 1);
                if cfg.rank == 0 { (0, s1) } else { (s1, h.n_layer) }
            }
        } else {
            (0, h.n_layer)
        };
        let is_hybrid_r2 = three_stage && tp_cfg.as_ref().is_some_and(|c| c.rank == 2);
        let hc_head_read = read3(&w, "hc_head_read.weight")?;
        let output_norm = w.need("output_norm.weight")?.f32s()?;
        let kvf = crate::attn::kv_switch()?.unwrap_or(KvFmt::I8);
        if three_stage && !matches!(kvf, KvFmt::I8) {
            return err("pp3_tp2 needs the 8-bit KV layout on all ranks");
        }
        let ch = h.conv_channels();

        let mut layers = Vec::with_capacity(h.n_layer);
        let mut gdp = Vec::with_capacity(h.n_layer);
        let mut mqa = Vec::with_capacity(h.n_layer);
        let mut moe_groups = Vec::new();

        for l in 0..h.n_layer {
            let lu = l as u32;
            let owned_layer = if pipe_tp || is_hybrid_r2 { l >= stage_l0 && l < stage_l1 } else { true };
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
                gdp.push(owned_layer.then(|| GdpState::new(ch, h.ssm_n_group, h.ssm_v_dim, h.ssm_d_state)));
                mqa.push(None);
                MixerWeights::Gdp {
                    conv1d: raw_conv,
                    a: f("ssm_a.weight")?,
                    dt_bias: f("ssm_dt.bias")?,
                    ssm_norm: f("ssm_norm.weight")?,
                }
            } else {
                gdp.push(None);
                mqa.push(owned_layer.then(|| MqaState::new(n_ctx as usize, h.head_dim, h.idx_head_dim, kvf)));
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

        // Load optional native sm125 MTP head (`blk.40.*`): owned by rank 0 in TP and by tail rank (`world - 1`) in Pipe!
        let has_mtp_head = h.n_nextn == 1 && w.tensor(&format!("blk.{}.nextn.eh_proj.weight", h.n_layer)).is_some();
        let mtp_owner_rank = if pipe_tp { tp_cfg.as_ref().unwrap().world - 1 } else { 0usize };
        let is_mtp_owner = tp_cfg.as_ref().is_none_or(|c| c.rank == mtp_owner_rank);
        let mtp = if has_mtp_head && (!pipe_tp || is_mtp_owner) && !is_hybrid_r2 {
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
            let want_dv = crate::switches::num::<usize>("TORC_MTP_DRAFT_V").unwrap_or(49152);
            let smart_vocab = !crate::switches::is("TORC_MTP_SMART_VOCAB", "0");
            let head_t = w.head()?;
            let mut is_noted = vec![false; h.n_vocab];
            let head_can_draft = head_t.t.ty == kernels::TY_FITQ2 || kernels::dequant::block_geometry(head_t.t.ty).is_some();
            let build_draft_ids = |ids: &[u32]| -> Option<Vec<u8>> {
                if head_t.t.ty == kernels::TY_FITQ2 {
                    build_fitq2_draft_q4_ids(head_t.data, ids, h.d_model)
                } else {
                    build_ggml_draft_q4_ids(head_t.t.ty, head_t.data, head_t.row_bytes(), ids, h.d_model)
                }
            };
            let (fitq2_draft_q4, fitq2_draft_v, fitq2_draft_ids) =
                if mtp_enabled && is_mtp_owner && head_can_draft && (!draft_vocab.is_empty() || want_dv > 0) {
                    let t0 = std::time::Instant::now();
                    if !draft_vocab.is_empty() {
                        let mut ids = draft_vocab.clone();
                        let target = ids.len().next_multiple_of(64).min((h.n_vocab / 64) * 64);
                        for cand in 0..h.n_vocab as u32 {
                            if ids.len() >= target {
                                break;
                            }
                            if ids.binary_search(&cand).is_err() {
                                ids.push(cand);
                            }
                        }
                        ids.sort_unstable();
                        ids.truncate((ids.len() / 64) * 64);
                        if let Some(q4) = build_draft_ids(&ids) {
                            for &id in &ids {
                                is_noted[id as usize] = true;
                            }
                            let dv = ids.len();
                            eprintln!(
                                "nemochonk mtp: built custom Q4_K draft head ({dv}x{}, ty={}, {:.1} MiB in {:.2} s)",
                                h.d_model,
                                head_t.t.ty,
                                q4.len() as f64 / 1048576.0,
                                t0.elapsed().as_secs_f64()
                            );
                            (Some(q4), dv, ids)
                        } else {
                            (None, 0, Vec::new())
                        }
                    } else {
                        let dv = (want_dv.min(h.n_vocab) / 128) * 128;
                        let ids = if dv < h.n_vocab && smart_vocab {
                            select_prioritized_draft_ids(&w.file.metadata, h.n_vocab, dv)
                        } else {
                            Vec::new()
                        };
                        if ids.len() == dv {
                            if let Some(q4) = build_draft_ids(&ids) {
                                for &id in &ids {
                                    is_noted[id as usize] = true;
                                }
                                eprintln!(
                                    "nemochonk mtp: built Tekken-prioritized Q4_K draft head ({dv}x{}, ty={}, {:.1} MiB in {:.2} s)",
                                    h.d_model,
                                    head_t.t.ty,
                                    q4.len() as f64 / 1048576.0,
                                    t0.elapsed().as_secs_f64()
                                );
                                (Some(q4), dv, ids)
                            } else {
                                (None, 0, Vec::new())
                            }
                        } else {
                            let prefix_ids: Vec<u32> = (0..dv as u32).collect();
                            let q4_opt = if head_t.t.ty == kernels::TY_FITQ2 {
                                build_fitq2_draft_q4(head_t.data, dv, h.d_model)
                            } else {
                                build_ggml_draft_q4_ids(head_t.t.ty, head_t.data, head_t.row_bytes(), &prefix_ids, h.d_model)
                            };
                            if let Some(q4) = q4_opt {
                                is_noted[..dv].fill(true);
                                eprintln!(
                                    "nemochonk mtp: built Q4_K draft head ({dv}x{}, ty={}, {:.1} MiB in {:.2} s)",
                                    h.d_model,
                                    head_t.t.ty,
                                    q4.len() as f64 / 1048576.0,
                                    t0.elapsed().as_secs_f64()
                                );
                                (Some(q4), dv, Vec::new())
                            } else {
                                (None, 0, Vec::new())
                            }
                        }
                    }
                } else {
                    (None, 0, Vec::new())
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
                fitq2_draft_ids,
                noted: Vec::new(),
                noted_q4: Vec::new(),
                is_noted,
            })
        } else {
            None
        };

        let full_mixers = (three_stage && !is_hybrid_r2)
            .then(|| layers[stage_l0..stage_l1].iter().map(|l| l.mixer.clone()).collect::<Vec<_>>());
        let (tp, fattn, mtp_experts, dense_cache) = if let Some(cfg) = tp_cfg {
            let t_tp = std::time::Instant::now();
            let rank = cfg.rank;
            let world = cfg.world;
            if !((world == 2 && rank < 2) || ((pipe_tp || three_stage) && world == 3 && rank < 3)) {
                return err(format!("nemochonk tp: unsupported rank={rank} world={world} mode={:?}", cfg.mode));
            }
            let full_tp = cfg.mode == crate::tp::TpMode::Full;
            let smart_tp = cfg.mode == crate::tp::TpMode::Smart || (three_stage && rank < 2);
            let exp_full_width = pipe_tp || is_hybrid_r2;
            let (exp_l0, exp_l1) = if exp_full_width { (stage_l0, stage_l1) } else { (0, h.n_layer) };
            let comm = crate::tp::TpComm::connect(cfg)?;

            // The hybrid keeps full experts on their stage owner and splits only the tail experts.
            let remote_exp = match crate::switches::get("TORC_EXPERT_ADDR").filter(|s| !s.is_empty()) {
                Some(ref addr) => Some(RemoteExpertReader::connect(addr, 4)?),
                None => None,
            };
            let raw_file = std::fs::File::open(path)
                .map_err(|e| format::Error(format!("nemochonk tp open {path}: {e}")))?;
            let mut experts: Vec<Vec<ExpSlot>> = (0..h.n_layer).map(|_| Vec::new()).collect();
            let mut total_exp_bytes: usize = 0;
            for l in exp_l0..exp_l1 {
                let FfnWeights::Moe { group, .. } = layers[l].ffn else { continue };
                let local = three_stage && l < hybrid_split;
                if local && !(stage_l0..stage_l1).contains(&l) {
                    continue;
                }
                let exp_full_width = exp_full_width || local;
                let ff_full = h.ff_exp_len[l];
                let ff_local = if exp_full_width { ff_full } else { ff_full / 2 };
                let r0 = if exp_full_width { 0 } else { rank * ff_local };
                let r1 = r0 + ff_local;
                let le = w.layer_experts(group);
                let ne = le.n_expert as usize;
                let pb = le.pack.bytes as usize;
                let base_off = w.file.header.experts.offset + le.first;
                let shape = &le.pack;

                let mut slots_opt: Vec<Option<Result<ExpSlot>>> = (0..ne).map(|_| None).collect();
                let sp = SyncPtr::new(&mut slots_opt);
                let rf = &raw_file;
                let rem_ref = remote_exp.as_ref();
                #[cfg(not(unix))]
                let w_ro = &w;
                let lat = h.moe_latent;
                crate::pool::par_for(ne, &|e| {
                    let res = (|| -> Result<ExpSlot> {
                        let mut pack = vec![0u8; pb];
                        let off = base_off + (e as u64) * (pb as u64);
                        if let Some(rem) = rem_ref {
                            rem.read_exact_at(e, off, &mut pack)?;
                        } else {
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::FileExt;
                                rf.read_exact_at(&mut pack, off)
                                    .map_err(|er| format::Error(format!("tp pread l={l} e={e}: {er}")))?;
                            }
                            #[cfg(not(unix))]
                            {
                                let (p, _) = w_ro.expert(group, e as u32)?;
                                pack.copy_from_slice(p);
                            }
                        }
                        let up_raw = shape.up.of(&pack);
                        let dn_raw = shape.down.of(&pack);
                        let up_ty = shape.up.ty;
                        let dn_ty = shape.down.ty;
                        let (up_data, dn_data) = if exp_full_width {
                            (up_raw.to_vec(), dn_raw.to_vec())
                        } else if up_ty == kernels::TY_FITQ2 && dn_ty == kernels::TY_FITQ2 {
                            let u = kernels::fitq2::slice_fitq2_rows(up_raw, r0, r1, None)
                                .ok_or_else(|| format::Error(format!("tp slice up l={l} e={e}")))?;
                            let d = kernels::fitq2::slice_fitq2_cols(dn_raw, r0, r1)
                                .ok_or_else(|| format::Error(format!("tp slice dn l={l} e={e}")))?;
                            (u, d)
                        } else {
                            let u = slice_ggml_rows(up_ty, up_raw, lat, r0, r1)
                                .ok_or_else(|| format::Error(format!("tp ggml slice up l={l} e={e} ty={up_ty}")))?;
                            let d = slice_ggml_cols(dn_ty, dn_raw, lat, ff_full, r0, r1)
                                .ok_or_else(|| format::Error(format!("tp ggml slice dn l={l} e={e} ty={dn_ty}")))?;
                            (u, d)
                        };
                        advise_hugepage(&up_data);
                        advise_hugepage(&dn_data);
                        Ok(ExpSlot::from_fitq2(
                            OwnedMat { ty: up_ty, rows: ff_local, cols: lat, data: up_data },
                            OwnedMat { ty: dn_ty, rows: lat, cols: ff_local, data: dn_data },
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
                    let is_dense_ffn = matches!(layers[l].ffn, FfnWeights::Dense);
                    let adaptive_ffn = smart_tp && is_dense_ffn && tp_adaptive_ffn();
                    let shard_mixer = full_tp || (smart_tp && (is_moe_l || (h.is_recr(l) && tp_shard_gdp())));
                    let shard_ffn = (full_tp || adaptive_ffn) && is_dense_ffn;
                    if !shard_mixer && !shard_ffn {
                        continue;
                    }
                    let lu = l as u32;
                    let tl = &mut tp_layers[l];
                    if shard_mixer {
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
                    }
                    if shard_ffn {
                        let half_ff = h.ff_len[l] / 2;
                        let fr0 = rank * half_ff;
                        let fr1 = fr0 + half_ff;
                        let tu = w.layer(lu, "ffn_up.weight")?;
                        let td = w.layer(lu, "ffn_down.weight")?;
                        tl.ffn_up = Some(slice_fitq2_owned(&tu, fr0, fr1, None)?);
                        tl.ffn_down = Some(slice_fitq2_cols_owned(&td, fr0, fr1)?);
                    }
                    if tp_shard_shexp()
                        && !pipe_tp
                        && matches!(layers[l].ffn, FfnWeights::Moe { .. })
                        && h.ff_exp_len[l] >= 2
                        && h.ff_exp_len[l].is_multiple_of(2)
                    {
                        let half_sh = h.ff_exp_len[l] / 2;
                        let sr0 = rank * half_sh;
                        let sr1 = sr0 + half_sh;
                        let tu = w.layer(lu, "ffn_up_shexp.weight")?;
                        let td = w.layer(lu, "ffn_down_shexp.weight")?;
                        tl.ffn_up_shexp = Some(slice_fitq2_owned(&tu, sr0, sr1, None)?);
                        tl.ffn_down_shexp = Some(slice_fitq2_cols_owned(&td, sr0, sr1)?);
                    }
                    for opt in [
                        &tl.attn_q, &tl.attn_k, &tl.attn_v, &tl.attn_gate, &tl.attn_output,
                        &tl.ffn_up, &tl.ffn_down, &tl.ffn_up_shexp, &tl.ffn_down_shexp,
                        &tl.ssm_beta, &tl.ssm_alpha,
                    ] {
                        if let Some(om) = opt {
                            total_dense_bytes += om.data.len();
                        }
                    }
                }
            }

            let head = w.head()?;
            let mut head_half = if pipe_tp {
                if rank + 1 == world {
                    Some(slice_fitq2_owned(&head, 0, head.shape().1, None)?)
                } else {
                    None
                }
            } else if is_hybrid_r2 {
                None
            } else {
                let nv_half = head.shape().1 / 2;
                Some(slice_fitq2_owned(&head, rank * nv_half, (rank + 1) * nv_half, None)?)
            };
            eprintln!(
                "nemochonk tp: rank {rank}/{world} {} experts {:.1} MiB + dense {:.1} MiB (layers {stage_l0}..{stage_l1}) in {:.2} s",
                if pipe_tp { "pipe-stage" } else { "sharded" },
                total_exp_bytes as f64 / 1048576.0,
                total_dense_bytes as f64 / 1048576.0,
                t_tp.elapsed().as_secs_f64()
            );

            // Optional BF16 sidecar dense overrides (`TORC_OVERRIDE_FILE`, e.g. BreadChonk v4.0 72-tensor merged BF16)
            let ov_sidecar = match crate::switches::get("TORC_OVERRIDE_FILE").filter(|s| !s.is_empty()) {
                Some(ref p) => Some(SafetensorsOverride::open(p)?),
                None => None,
            };

            // Optional load-time dense FITQ2 -> ggml cache (`TORC_FITQ2_DENSE_CACHE=q6_k|q5_k|q4_k|q4k_hq|q5_0|q4_0|q8_0`)
            let mut dense_cache: Vec<DenseLayerCache> = (0..h.n_layer_all).map(|_| DenseLayerCache::default()).collect();
            if let Some(tty) = dense_cache_target_ty() {
                let hq = dense_cache_hq();
                let hq_ty = if hq { 13u32 } else { tty };
                let (ov_attn_ty, ov_sh_ty) = match crate::switches::get("TORC_OVERRIDE_HQ").as_deref() {
                    Some("1") | Some("true") | Some("q5_k") => (13u32, 13u32),
                    Some("q6_k") => (14u32, 14u32),
                    Some("q8_0") => (8u32, 8u32),
                    _ => (tty, hq_ty),
                };
                let t_dc = std::time::Instant::now();
                let mut dc_bytes = 0usize;
                let mut ov_sublayers = 0usize;
                let mut ov_bytes = 0usize;
                let conv = |om: &mut Option<OwnedMat>, target: u32, bytes: &mut usize| {
                    if let Some(ref cur) = *om
                        && let Some(new_m) = unpack_fitq2_to_ggml(&cur.as_mat(), target)
                    {
                        *bytes += new_m.data.len();
                        *om = Some(new_m);
                    }
                };
                let qd_full = h.n_head * h.head_dim;
                let q_half = qd_full / 2;
                let qr0 = rank * q_half;
                let qr1 = qr0 + q_half;
                for (l, tl) in tp_layers.iter_mut().enumerate() {
                    let lu = l as u32;
                    if !h.is_recr(l)
                        && tl.attn_q.is_some()
                        && let Some(ref ov) = ov_sidecar
                        && let (Some(oq), Some(oo)) = (
                            ov.quantize_rect(&format!("blk.{lu}.attn_qkv"), qr0, qr1, 0, h.d_model, ov_attn_ty),
                            ov.quantize_rect(&format!("blk.{lu}.attn_wo"), 0, h.d_model, qr0, qr1, ov_attn_ty),
                        )
                    {
                        ov_bytes += oq.data.len() + oo.data.len();
                        dc_bytes += oq.data.len() + oo.data.len();
                        ov_sublayers += 2;
                        tl.attn_q = Some(oq);
                        tl.attn_output = Some(oo);
                    } else {
                        conv(&mut tl.attn_q, tty, &mut dc_bytes);
                        conv(&mut tl.attn_output, tty, &mut dc_bytes);
                    }
                    conv(&mut tl.attn_k, tty, &mut dc_bytes);
                    conv(&mut tl.attn_v, tty, &mut dc_bytes);
                    conv(&mut tl.attn_gate, tty, &mut dc_bytes);
                    conv(&mut tl.ffn_up, tty, &mut dc_bytes);
                    conv(&mut tl.ffn_down, tty, &mut dc_bytes);
                    conv(&mut tl.ffn_up_shexp, hq_ty, &mut dc_bytes);
                    conv(&mut tl.ffn_down_shexp, hq_ty, &mut dc_bytes);
                }
                conv(&mut head_half, hq_ty, &mut dc_bytes);
                let conv_w = |name: &str, target: u32, bytes: &mut usize| -> Option<OwnedMat> {
                    let t = w.tensor(name)?;
                    let om = unpack_fitq2_to_ggml(&Mat::of(&t), target)?;
                    *bytes += om.data.len();
                    Some(om)
                };
                let adaptive_mqa = smart_tp && tp_adaptive_mqa();
                for l in exp_l0..exp_l1 {
                    let lu = l as u32;
                    let dc = &mut dense_cache[l];
                    let sharded_mixer =
                        tp_layers[l].attn_q.is_some() && !(three_stage && (stage_l0..stage_l1).contains(&l));
                    let want_dc_mqa = !h.is_recr(l) && (!sharded_mixer || adaptive_mqa);
                    if !sharded_mixer || want_dc_mqa {
                        if !h.is_recr(l)
                            && let Some(ref ov) = ov_sidecar
                            && let (Some(oq), Some(oo)) = (
                                ov.quantize_rect(&format!("blk.{lu}.attn_qkv"), 0, qd_full, 0, h.d_model, ov_attn_ty),
                                ov.quantize_rect(&format!("blk.{lu}.attn_wo"), 0, h.d_model, 0, qd_full, ov_attn_ty),
                            )
                        {
                            ov_bytes += oq.data.len() + oo.data.len();
                            dc_bytes += oq.data.len() + oo.data.len();
                            if !sharded_mixer {
                                ov_sublayers += 2;
                            }
                            dc.attn_q = Some(oq);
                            dc.attn_output = Some(oo);
                        } else {
                            dc.attn_q = conv_w(&format!("blk.{lu}.attn_q.weight"), tty, &mut dc_bytes);
                            dc.attn_output = conv_w(&format!("blk.{lu}.attn_output.weight"), tty, &mut dc_bytes);
                        }
                        if h.is_recr(l) && !sharded_mixer {
                            dc.attn_k = conv_w(&format!("blk.{lu}.attn_k.weight"), tty, &mut dc_bytes);
                            dc.attn_v = conv_w(&format!("blk.{lu}.attn_v.weight"), tty, &mut dc_bytes);
                            dc.attn_gate = conv_w(&format!("blk.{lu}.attn_gate.weight"), tty, &mut dc_bytes);
                        }
                    }
                    if matches!(layers[l].ffn, FfnWeights::Dense) && (smart_tp || tp_layers[l].ffn_up.is_none()) {
                        dc.ffn_up = conv_w(&format!("blk.{lu}.ffn_up.weight"), tty, &mut dc_bytes);
                        dc.ffn_down = conv_w(&format!("blk.{lu}.ffn_down.weight"), tty, &mut dc_bytes);
                    }
                    dc.ffn_latent_down = conv_w(&format!("blk.{lu}.ffn_latent_down.weight"), tty, &mut dc_bytes);
                    dc.ffn_latent_up = conv_w(&format!("blk.{lu}.ffn_latent_up.weight"), tty, &mut dc_bytes);
                    if let Some(ref ov) = ov_sidecar
                        && let (Some(su), Some(sd)) = (
                            ov.quantize_rect(&format!("blk.{lu}.shared_w1"), 0, h.ff_exp_len[l], 0, h.d_model, ov_sh_ty),
                            ov.quantize_rect(&format!("blk.{lu}.shared_w2"), 0, h.d_model, 0, h.ff_exp_len[l], ov_sh_ty),
                        )
                    {
                        ov_bytes += su.data.len() + sd.data.len();
                        dc_bytes += su.data.len() + sd.data.len();
                        ov_sublayers += 2;
                        dc.ffn_up_shexp = Some(su);
                        dc.ffn_down_shexp = Some(sd);
                    } else {
                        dc.ffn_up_shexp = conv_w(&format!("blk.{lu}.ffn_up_shexp.weight"), hq_ty, &mut dc_bytes);
                        dc.ffn_down_shexp = conv_w(&format!("blk.{lu}.ffn_down_shexp.weight"), hq_ty, &mut dc_bytes);
                    }
                    if !h.is_recr(l) {
                        let hd = h.head_dim;
                        if let Some(ref ov) = ov_sidecar
                            && let (Some(ok), Some(ovv)) = (
                                ov.quantize_rect(&format!("blk.{lu}.attn_qkv"), qd_full, qd_full + hd, 0, h.d_model, ov_attn_ty),
                                ov.quantize_rect(&format!("blk.{lu}.attn_qkv"), qd_full + hd, qd_full + 2 * hd, 0, h.d_model, ov_attn_ty),
                            )
                        {
                            ov_bytes += ok.data.len() + ovv.data.len();
                            dc_bytes += ok.data.len() + ovv.data.len();
                            ov_sublayers += 2;
                            dc.mqa_k = Some(ok);
                            dc.mqa_v = Some(ovv);
                        } else {
                            dc.mqa_k = conv_w(&format!("blk.{lu}.attn_k.weight"), tty, &mut dc_bytes);
                            dc.mqa_v = conv_w(&format!("blk.{lu}.attn_v.weight"), tty, &mut dc_bytes);
                        }
                    }
                }
                if let Some(ref ov) = ov_sidecar {
                    eprintln!(
                        "nemochonk override: transplanted {ov_sublayers} BF16 sublayers ({:.1} MiB quantized, attn_ty={ov_attn_ty}, sh_ty={ov_sh_ty}) from {}",
                        ov_bytes as f64 / 1048576.0,
                        ov.path
                    );
                }
                drop(ov_sidecar);
                if rank == mtp_owner_rank && mtp.is_some() {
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
                        push_om(&mut all_klay, &mut all_q4, &tl.ffn_up_shexp);
                        push_om(&mut all_klay, &mut all_q4, &tl.ffn_down_shexp);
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

            let rabitq_head = head_half.as_ref().and_then(|hh| crate::rabitq_head::RabitqHead::from_env_mat(hh.as_mat()));
            let head_2s_rank = crate::switches::num::<usize>("TORC_LM_HEAD_2S").map(|v| if v == 1 { 256 } else { v }).unwrap_or(0);
            let head_2s_basis = crate::switches::get("TORC_LM_HEAD_2S_BASIS").filter(|s| !s.is_empty());
            let head_2s = if rabitq_head.is_none() && head_2s_rank > 0 {
                head_half.as_ref().and_then(|hh| LmHead2S::build(hh, head_2s_rank, head_2s_basis.as_deref()))
            } else {
                None
            };
            let tp_state = TpState { comm, stage_l0, stage_l1, experts, layers: tp_layers, head_half, head_2s, rabitq_head };
            // Upload this rank's dense matrices (sharded + replicated from dense_cache/file, or unsharded stage in HybridPpTp) onto Hexagon NPU!
            {
                let mut npu_mats: Vec<Mat<'_>> = Vec::new();
                let local = TpLayerWeights::default();
                for l in stage_l0..stage_l1 {
                    let tl = if three_stage { &local } else { &tp_state.layers[l] };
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
                let want_mtp_npu = rank == mtp_owner_rank
                    && mtp.is_some()
                    && crate::switches::num::<usize>("TORC_MTP").unwrap_or(0) > 0
                    && !crate::switches::is("TORC_NPU_MTP_KV", "0");
                if want_mtp_npu {
                    let lu = h.n_layer as u32;
                    let dc = &dense_cache[h.n_layer];
                    for (cached, name) in [
                        (&dc.mtp_eh_proj, "nextn.eh_proj.weight"),
                        (&dc.mqa_k, "attn_k.weight"),
                        (&dc.mqa_v, "attn_v.weight"),
                    ] {
                        if let Some(om) = cached {
                            npu_mats.push(om.as_mat());
                        } else if let Some(t) = w.tensor(&format!("blk.{lu}.{name}")) {
                            npu_mats.push(Mat::of(&t));
                        }
                    }
                    if let Some(t) = w.tensor(&format!("blk.{lu}.indexer.attn_k.weight")) {
                        npu_mats.push(Mat::of(&t));
                    }
                }
                let mut hot_q4: Vec<(usize, Vec<u8>, usize, usize)> = Vec::new();
                let want_hot_mb = nemo_npu_hot_mb();
                if want_hot_mb > 0
                    && let Some(prof_path) = crate::switches::get("TORC_FITQ2_EXP_PROFILE").filter(|s| !s.is_empty())
                    && let Ok(txt) = std::fs::read_to_string(&prof_path)
                {
                    let moe_layers: Vec<usize> = (0..h.n_layer)
                        .filter(|&l| matches!(layers[l].ffn, FfnWeights::Moe { .. }))
                        .collect();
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
                    let mut by_layer_raw: Vec<Vec<(u64, usize)>> = vec![Vec::new(); h.n_layer];
                    for (li, ei, cnt) in raw {
                        let Some(l) = (if is_ordinal { moe_layers.get(li).copied() } else { Some(li) }) else { continue };
                        if l >= stage_l0 && l < stage_l1 && l < tp_state.experts.len() && ei < tp_state.experts[l].len() {
                            by_layer_raw[l].push((cnt, ei));
                        }
                    }
                    let exp_w = if pipe_tp || three_stage {
                        h.ff_exp_len.iter().copied().max().unwrap_or(4096)
                    } else {
                        h.ff_exp_len.iter().copied().max().unwrap_or(4096) / 2
                    };
                    let per_exp_bytes = exp_w * (h.moe_latent / 32) * 18 * 2;
                    let max_hot = ((want_hot_mb << 20) / per_exp_bytes.max(1)).max(1);
                    let active_layers: Vec<usize> = (stage_l0..stage_l1)
                        .filter(|&l| !by_layer_raw[l].is_empty())
                        .collect();
                    for &l in &active_layers {
                        by_layer_raw[l].sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                    }
                    // Balanced round-robin per owned MoE layer so every layer gets equal NPU hot-expert coverage!
                    let mut picks: Vec<(u64, usize, usize)> = Vec::with_capacity(max_hot);
                    let per_layer_base = if active_layers.is_empty() { 0 } else { max_hot / active_layers.len() };
                    for &l in &active_layers {
                        for &(cnt, ei) in by_layer_raw[l].iter().take(per_layer_base) {
                            picks.push((cnt, l, ei));
                        }
                    }
                    if picks.len() < max_hot {
                        let mut rem: Vec<(u64, usize, usize)> = Vec::new();
                        for &l in &active_layers {
                            for &(cnt, ei) in by_layer_raw[l].iter().skip(per_layer_base) {
                                rem.push((cnt, l, ei));
                            }
                        }
                        rem.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                        picks.extend(rem.into_iter().take(max_hot - picks.len()));
                    }
                    let mut pair_slots: Vec<Option<((usize, Vec<u8>, usize, usize), (usize, Vec<u8>, usize, usize))>> =
                        (0..picks.len()).map(|_| None).collect();
                    let pp = SyncPtr::new(&mut pair_slots);
                    let exps_ro = &tp_state.experts;
                    let picks_ro = &picks;
                    crate::pool::par_for(picks_ro.len(), &|pi| {
                        let (_, l, ei) = picks_ro[pi];
                        if let ExpWeights::Fitq2(ref up_o, ref dn_o) = exps_ro[l][ei].w
                            && let (Some(qu), Some(qd)) = (
                                repack_mat_to_q4_0(&up_o.as_mat()),
                                repack_mat_to_q4_0(&dn_o.as_mat()),
                            )
                        {
                            let ku = crate::npu::nemo_hot_key(l, ei, false);
                            let kd = crate::npu::nemo_hot_key(l, ei, true);
                            // SAFETY: each `pi` owns disjoint slot `pair_slots[pi]`.
                            unsafe {
                                *pp.at(pi) = Some(((ku, qu.data, qu.rows, qu.cols), (kd, qd.data, qd.rows, qd.cols)));
                            }
                        }
                    });
                    for pair in pair_slots.into_iter().flatten() {
                        hot_q4.push(pair.0);
                        hot_q4.push(pair.1);
                    }
                }
                crate::npu::load_mats_with_hot(&npu_mats, &hot_q4, Some(h.relu_clamp));
            }
            // Register native GGML dense, draft-head, and IQ3_S/IQ3_XXS/K-quant routed expert matrices in KLAY after NPU upload!
            #[cfg(target_arch = "aarch64")]
            if crate::repack::klay_on() {
                let mut ggml_klay: Vec<(&[u8], usize, usize, u32)> = Vec::new();
                let mut drop_exps: Vec<&[u8]> = Vec::new();
                let want_iq3s = crate::repack::iq3_nibbles() || crate::switches::is("TORC_KLAY_IQ3", "1");
                let want_iq3xxs = crate::repack::iq3xxs_nibbles();
                let is_klay_ty = |ty: u32| -> bool {
                    matches!(ty, 11 | 12 | 13 | 14) || (ty == 21 && want_iq3s) || (ty == 18 && want_iq3xxs)
                };
                if let Some(ref mtp_l) = mtp
                    && let Some(ref dq4) = mtp_l.fitq2_draft_q4
                    && mtp_l.fitq2_draft_v.is_multiple_of(4)
                    && crate::repack::find(dq4.as_slice(), mtp_l.fitq2_draft_v).is_none()
                {
                    ggml_klay.push((dq4.as_slice(), mtp_l.fitq2_draft_v, h.d_model, 12));
                }
                for l in exp_l0..exp_l1 {
                    let lu = l as u32;
                    for name in [
                        "attn_q.weight",
                        "attn_k.weight",
                        "attn_v.weight",
                        "attn_gate.weight",
                        "attn_output.weight",
                        "ffn_up.weight",
                        "ffn_down.weight",
                        "ffn_latent_down.weight",
                        "ffn_latent_up.weight",
                        "ffn_up_shexp.weight",
                        "ffn_down_shexp.weight",
                    ] {
                        if let Some(t) = w.tensor(&format!("blk.{lu}.{name}"))
                            && is_klay_ty(t.t.ty)
                            && t.shape().1.is_multiple_of(4)
                            && crate::repack::find(t.data, t.shape().1).is_none()
                        {
                            ggml_klay.push((t.data, t.shape().1, t.shape().0, t.t.ty));
                        }
                    }
                    for slot in &tp_state.experts[l] {
                        if let ExpWeights::Fitq2(ref u, ref d) = slot.w {
                            if is_klay_ty(u.ty) && u.rows.is_multiple_of(4) && crate::repack::find(&u.data, u.rows).is_none() {
                                ggml_klay.push((&u.data, u.rows, u.cols, u.ty));
                                drop_exps.push(&u.data);
                            }
                            if is_klay_ty(d.ty) && d.rows.is_multiple_of(4) && crate::repack::find(&d.data, d.rows).is_none() {
                                ggml_klay.push((&d.data, d.rows, d.cols, d.ty));
                                drop_exps.push(&d.data);
                            }
                        }
                    }
                }
                if !ggml_klay.is_empty() {
                    let t_gk = std::time::Instant::now();
                    let kb = crate::repack::register_many_klay(&ggml_klay);
                    #[cfg(target_os = "linux")]
                    let mut dropped = 0usize;
                    #[cfg(target_os = "linux")]
                    for buf in drop_exps {
                        dropped += release_shadow_pages(buf);
                    }
                    #[cfg(not(target_os = "linux"))]
                    let dropped = 0usize;
                    eprintln!(
                        "nemochonk ggml-klay: repacked {} matrices ({:.1} MiB, reclaimed {:.1} MiB shadow) in {:.2} s",
                        ggml_klay.len(),
                        kb as f64 / 1048576.0,
                        dropped as f64 / 1048576.0,
                        t_gk.elapsed().as_secs_f64()
                    );
                }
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
                    drop_if_klay(&tl.ffn_up_shexp);
                    drop_if_klay(&tl.ffn_down_shexp);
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
                if tp_state.head_2s.is_none() && tp_state.rabitq_head.is_none() {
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
            // Cache blk.40 (MTP) experts in RAM on MTP owner rank (rank 0 in TP, rank 1 in Pipe) when TORC_MTP > 0 (~330 MiB).
            let mut mtp_exps: Vec<ExpSlot> = Vec::new();
            let want_mtp = crate::switches::get("TORC_MTP").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) > 0;
            if rank == mtp_owner_rank && want_mtp && let Some(ref mtp_l) = mtp {
                let t_mtp_pw = std::time::Instant::now();
                let prewarm_mtp = !crate::switches::is("TORC_MTP_PREWARM", "0");
                let le = w.layer_experts(mtp_l.group);
                let ne = le.n_expert as usize;
                let pb = le.pack.bytes as usize;
                let base_off = w.file.header.experts.offset + le.first;
                let shape = &le.pack;
                let mut slots_opt: Vec<Option<Result<ExpSlot>>> = (0..ne).map(|_| None).collect();
                let sp = SyncPtr::new(&mut slots_opt);
                let rf = &raw_file;
                let rem_ref = remote_exp.as_ref();
                #[cfg(not(unix))]
                let (w_ro, mtp_g) = (&w, mtp_l.group);
                crate::pool::par_for(ne, &|e| {
                    let res = (|| -> Result<ExpSlot> {
                        let mut pack = vec![0u8; pb];
                        let off = base_off + (e as u64) * (pb as u64);
                        if let Some(rem) = rem_ref {
                            rem.read_exact_at(e, off, &mut pack)?;
                        } else {
                            #[cfg(unix)]
                            {
                                use std::os::unix::fs::FileExt;
                                rf.read_exact_at(&mut pack, off)
                                    .map_err(|er| format::Error(format!("tp mtp pread e={e}: {er}")))?;
                            }
                            #[cfg(not(unix))]
                            {
                                let (p, _) = w_ro.expert(mtp_g, e as u32)?;
                                pack.copy_from_slice(p);
                            }
                        }
                        let up_om = OwnedMat { ty: shape.up.ty, rows: shape.up.rows as usize, cols: shape.up.cols as usize, data: shape.up.of(&pack).to_vec() };
                        let dn_om = OwnedMat { ty: shape.down.ty, rows: shape.down.rows as usize, cols: shape.down.cols as usize, data: shape.down.of(&pack).to_vec() };
                        #[cfg(target_arch = "aarch64")]
                        if prewarm_mtp {
                            let m_fmt = mtp_exp_fmt(
                                crate::switches::get("TORC_FITQ2_EXP_PROFILE").is_some_and(|s| !s.is_empty()),
                            );
                            if let Some((pw, _)) = promote_one_expert(&up_om, &dn_om, m_fmt) {
                                return Ok(ExpSlot { w: pw, hits: std::sync::atomic::AtomicU32::new(0) });
                            }
                        }
                        let _ = prewarm_mtp;
                        Ok(ExpSlot::from_fitq2(up_om, dn_om))
                    })();
                    // SAFETY: each expert index `e` owns disjoint slot `e`.
                    unsafe { *sp.at(e) = Some(res) };
                });
                mtp_exps = slots_opt.into_iter().map(|o| o.unwrap()).collect::<Result<Vec<_>>>()?;
                trim_allocator();
                let mb: usize = mtp_exps
                    .iter()
                    .map(|s| match &s.w {
                        ExpWeights::Fitq2(u, d) => u.data.len() + d.data.len(),
                        #[cfg(target_arch = "aarch64")]
                        ExpWeights::Q4KLay { up, dn, .. }
                        | ExpWeights::Q3KLay { up, dn, .. }
                        | ExpWeights::Q2KLay { up, dn, .. }
                        | ExpWeights::MixedLay { up, dn, .. }
                        | ExpWeights::Q4X4 { up, dn, .. } => up.len() + dn.len(),
                    })
                    .sum();
                eprintln!(
                    "nemochonk tp: rank {rank} cached MTP blk.40 experts ({:.1} MiB in RAM, q4k_lay={}, {:.2} s)",
                    mb as f64 / 1048576.0,
                    prewarm_mtp,
                    t_mtp_pw.elapsed().as_secs_f64()
                );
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
                let moe_layers: Vec<usize> = (0..h.n_layer)
                    .filter(|&l| matches!(layers[l].ffn, FfnWeights::Moe { .. }))
                    .collect();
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
                        let (pw_l0, pw_l1) = if pipe_tp || three_stage { (stage_l0, stage_l1) } else { (0, h.n_layer) };
                        let mut picks: Vec<(u64, usize, usize)> = raw
                            .into_iter()
                            .filter_map(|(li, ei, cnt)| {
                                let l = if is_ordinal { *moe_layers.get(li)? } else { li };
                                if l >= pw_l0 && l < pw_l1 && l < tps.experts.len() && ei < tps.experts[l].len() {
                                    Some((cnt, l, ei))
                                } else {
                                    None
                                }
                            })
                            .collect();
                        picks.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
                        let est_per_half = match cfg.fmt {
                            ExpFmt::Q2KLay | ExpFmt::Mixed => 1_050_000usize,
                            ExpFmt::Q3KLay => 1_400_000usize,
                            _ => 1_850_000usize,
                        };
                        let est_gross = if pipe_tp || three_stage { est_per_half * 2 } else { est_per_half };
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
                        let mx = [
                            PROMOTE_MIX_COUNTS[0].load(Ordering::Relaxed),
                            PROMOTE_MIX_COUNTS[1].load(Ordering::Relaxed),
                            PROMOTE_MIX_COUNTS[2].load(Ordering::Relaxed),
                        ];
                        let codes_s: String = (0..16)
                            .filter_map(|c| {
                                let v = PROMOTE_CODE_COUNTS[c].load(Ordering::Relaxed);
                                (v > 0).then(|| format!("c{c}={v}"))
                            })
                            .collect::<Vec<_>>()
                            .join(",");
                        eprintln!(
                            "nemochonk exp-cache: profile-prewarmed {exp_promoted_count} experts ({:.1} MiB gross{}) from {prof_path} in {:.2} s",
                            exp_promoted_net_bytes as f64 / 1048576.0,
                            if mx[0] + mx[1] + mx[2] > 0 { format!(", q2={}/q3={}/q4+={} [{codes_s}]", mx[0], mx[1], mx[2]) } else { String::new() },
                            t_pw.elapsed().as_secs_f64()
                        );
                        if let Some(tail_fmt) = exp_tail_fmt(true) {
                            let t_tail = std::time::Instant::now();
                            let mut tail_cnt = 0usize;
                            let mut tail_bytes = 0usize;
                            let tail_cfg = ExpCacheCfg {
                                fmt: tail_fmt,
                                promote_hits: 1,
                                max_gross_bytes: usize::MAX / 2,
                                prewarm_n: 0,
                                promote_min_n: 1,
                            };
                            for l in 0..tps.experts.len() {
                                if tps.experts[l].is_empty() {
                                    continue;
                                }
                                let mut rem: Vec<(u32, Vec<(usize, f32)>)> = Vec::new();
                                for (ei, slot) in tps.experts[l].iter().enumerate() {
                                    if matches!(slot.w, ExpWeights::Fitq2(..)) {
                                        slot.hits.store(1, Ordering::Relaxed);
                                        rem.push((ei as u32, Vec::new()));
                                    }
                                }
                                if !rem.is_empty() {
                                    promote_eligible_slots(
                                        &mut tps.experts[l],
                                        &rem,
                                        tail_cfg,
                                        &mut tail_bytes,
                                        &mut tail_cnt,
                                    );
                                }
                            }
                            trim_allocator();
                            exp_promoted_net_bytes = cfg.max_gross_bytes;
                            exp_promoted_count += tail_cnt;
                            eprintln!(
                                "nemochonk exp-cache: tail-promoted {tail_cnt} remaining experts to {:?} ({:.1} MiB gross, 0 FITQ2 left) in {:.2} s",
                                tail_fmt,
                                tail_bytes as f64 / 1048576.0,
                                t_tail.elapsed().as_secs_f64()
                            );
                        }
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

        // Load-time prewarm of single-host FITQ 2.0 MoE expert slabs onto the selected ROCm HIP device.
        #[cfg(feature = "hip")]
        if tp.is_none()
            && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
            && !crate::switches::is("TORC_HIP_PREWARM", "0")
        {
            const MIN_AVAIL_BYTES: u64 = 12 * 1024 * 1024 * 1024;
            let drop_mmap = !crate::switches::is("TORC_HIP_DROP_MMAP", "0");
            let avail_before = crate::weights::avail_phys().unwrap_or(0);
            let t_pw = std::time::Instant::now();
            let mut uploaded_slabs = 0usize;
            let mut uploaded_bytes = 0usize;
            let mut stopped_low_mem = false;
            for &g in &moe_groups {
                let x = w.layer_experts(g);
                let avail_now = crate::weights::avail_phys();
                if let Some(av) = avail_now
                    && av < MIN_AVAIL_BYTES
                {
                    eprintln!(
                        "nemochonk hip prewarm: stopping before MoE group {g} (avail={:.2} GiB < 12.00 GiB reserve)",
                        av as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                    stopped_low_mem = true;
                    break;
                }
                for e in 0..x.n_expert {
                    let Ok((pack, shape)) = w.expert(g, e) else { continue };
                    let mut ok_pair = false;
                    if shape.up.ty == kernels::TY_FITQ2
                        && let Some(uv) = kernels::fitq2::Fitq2View::parse(shape.up.of(pack))
                    {
                        match kernels::hip::prewarm_fitq2_slab(&uv) {
                            Ok(b) => {
                                uploaded_slabs += 1;
                                uploaded_bytes += b;
                                ok_pair = true;
                            }
                            Err(err) => {
                                eprintln!("nemochonk hip prewarm: group {g} exp {e} up failed: {err}");
                                stopped_low_mem = true;
                                break;
                            }
                        }
                    }
                    if shape.down.ty == kernels::TY_FITQ2
                        && let Some(dv) = kernels::fitq2::Fitq2View::parse(shape.down.of(pack))
                    {
                        match kernels::hip::prewarm_fitq2_slab(&dv) {
                            Ok(b) => {
                                uploaded_slabs += 1;
                                uploaded_bytes += b;
                            }
                            Err(err) => {
                                eprintln!("nemochonk hip prewarm: group {g} exp {e} down failed: {err}");
                                stopped_low_mem = true;
                                break;
                            }
                        }
                    } else {
                        ok_pair = false;
                    }
                    if drop_mmap && ok_pair {
                        release_shadow_pages(pack);
                    }
                }
                if stopped_low_mem {
                    break;
                }
            }
            let avail_after = crate::weights::avail_phys().unwrap_or(0);
            eprintln!(
                "nemochonk hip prewarm: {uploaded_slabs} FITQ2 slabs ({:.2} GiB, drop_mmap={drop_mmap}) in {:.2}s (avail {:.2} -> {:.2} GiB)",
                uploaded_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                t_pw.elapsed().as_secs_f64(),
                avail_before as f64 / (1024.0 * 1024.0 * 1024.0),
                avail_after as f64 / (1024.0 * 1024.0 * 1024.0),
            );
            if (kernels::hip::hip_dense_enabled()
                || kernels::hip::HipFitq2Mode::from_env().use_a16())
                && !stopped_low_mem
            {
                let prewarm_q = kernels::hip::hip_dense_enabled();
                let prewarm_f = kernels::hip::HipFitq2Mode::from_env().use_a16();
                let t_dw = std::time::Instant::now();
                let mut d_slabs = 0usize;
                let mut d_bytes = 0usize;
                let mut df_slabs = 0usize;
                let mut df_bytes = 0usize;
                let names: Vec<String> = w
                    .file
                    .tensors
                    .iter()
                    .filter(|t| {
                        t.n_dims == 2
                            && t.name != "token_embd.weight"
                            && t.dims[1] >= 16
                            && ((prewarm_q && (t.ty == 8 || t.ty == 14))
                                || (prewarm_f
                                    && t.ty == kernels::TY_FITQ2
                                    && t.dims[0] >= 128
                                    && t.dims[0].is_multiple_of(128)))
                    })
                    .map(|t| t.name.clone())
                    .collect();
                for name in names {
                    if let Some(av) = crate::weights::avail_phys()
                        && av < MIN_AVAIL_BYTES
                    {
                        eprintln!("nemochonk hip dense prewarm: stopping at {name} (avail < 12.00 GiB)");
                        break;
                    }
                    let Some(tr) = w.tensor(&name) else { continue };
                    let (cols, rows) = tr.shape();
                    let res = if tr.t.ty == kernels::TY_FITQ2 {
                        let Some(view) = kernels::fitq2::Fitq2View::parse(tr.data) else {
                            continue;
                        };
                        if !view.cols_k.is_multiple_of(128) {
                            continue;
                        }
                        kernels::hip::prewarm_fitq2_slab(&view).map(|b| (true, b))
                    } else {
                        kernels::hip::prewarm_dense_slab(tr.t.ty, tr.data, rows, cols).map(|b| (false, b))
                    };
                    match res {
                        Ok((is_fitq2, b)) if b > 0 => {
                            if is_fitq2 {
                                df_slabs += 1;
                                df_bytes += b;
                            } else {
                                d_slabs += 1;
                                d_bytes += b;
                            }
                            if drop_mmap && w.is_mapped() {
                                let mr = w.mapped().as_ptr_range();
                                let p = tr.data.as_ptr() as usize;
                                if p >= mr.start as usize && p + tr.data.len() <= mr.end as usize {
                                    release_shadow_pages(tr.data);
                                }
                            }
                        }
                        Ok(_) => {}
                        Err(err) => {
                            eprintln!("nemochonk hip dense prewarm: {name} failed: {err}");
                            break;
                        }
                    }
                }
                let avail_dense = crate::weights::avail_phys().unwrap_or(0);
                eprintln!(
                    "nemochonk hip dense prewarm: {d_slabs} Q8_0/Q6_K slabs ({:.2} GiB) + {df_slabs} FITQ2 slabs ({:.2} GiB, drop_mmap={drop_mmap}) in {:.2}s (avail {:.2} -> {:.2} GiB)",
                    d_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    df_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    t_dw.elapsed().as_secs_f64(),
                    avail_after as f64 / (1024.0 * 1024.0 * 1024.0),
                    avail_dense as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
        }

        let phase = full_mixers.map(|mixers| three_stage::Layouts::new(h.n_layer, mixers));
        let fattn_full = Fattn::new(h.n_head, 1, h.head_dim, Some(1.0 / (h.head_dim as f32).sqrt()), 0);
        let local_rabitq_head = if tp.is_none() {
            w.head().ok().and_then(|hd| crate::rabitq_head::RabitqHead::from_env_mat(Mat::of(&hd)))
        } else {
            None
        };
        let n_layer_hip = h.n_layer;
        Ok(Nemo {
            h,
            w,
            n_ctx,
            hc_head_read,
            output_norm,
            layers,
            gdp,
            #[cfg(feature = "hip")]
            hip_gdp_weights: (0..n_layer_hip).map(|_| None).collect(),
            mqa,
            fattn,
            fattn_full,
            mtp,
            dcap: None,
            last_hidden: Vec::new(),
            tp,
            local_rabitq_head,
            dense_cache,
            mtp_experts,
            exp_cache: if three_stage && !is_hybrid_r2 { None } else { exp_cache },
            exp_promoted_net_bytes,
            exp_promoted_count,
            verify_armed: false,
            tp_marks: vec![None; 8],
            slot_gdp: Vec::new(),
            slot_mqa: Vec::new(),
            slot_ctx: 0,
            has_mtp_head,
            pp_mtp_flags: 0,
            pp_prev_h: None,
            pp_mtp_skipped: false,
            pp_mtp_restarted: false,
            pp_h_last: Vec::new(),
            hybrid_split,
            phase,
        })
    }

    pub fn is_tp(&self) -> bool {
        self.tp.is_some()
    }

    pub fn has_fast_argmax(&self) -> bool {
        self.tp.is_some() || self.local_rabitq_head.is_some()
    }

    #[inline]
    pub fn is_pp(&self) -> bool {
        self.tp.as_ref().is_some_and(|t| t.comm.cfg.mode == crate::tp::TpMode::Pipe)
    }

    #[inline]
    pub fn is_hybrid_pp_tp(&self) -> bool {
        self.tp.as_ref().is_some_and(|t| t.comm.cfg.mode == crate::tp::TpMode::HybridPpTp)
    }

    #[inline]
    fn single_owner(&self, l: usize) -> bool {
        l < self.hybrid_split && self.is_hybrid_pp_tp() && self.tp_rank() < 2
    }

    fn is_pp_exec(&self) -> bool {
        self.is_pp() || (self.is_hybrid_pp_tp() && self.tp_rank() == 2)
    }

    #[inline]
    pub fn pp_split(&self) -> usize {
        self.tp.as_ref().map_or(self.h.n_layer, |t| t.stage_l1)
    }

    #[inline]
    pub fn tp_world(&self) -> usize {
        self.tp.as_ref().map_or(1, |t| t.comm.cfg.world)
    }

    #[inline]
    fn is_pp_mid(&self) -> bool {
        self.is_pp() && self.tp_rank() > 0 && self.tp_rank() + 1 < self.tp_world()
    }

    #[inline]
    fn stage_range(&self) -> (usize, usize) {
        self.tp.as_ref().map_or((0, self.h.n_layer), |t| (t.stage_l0, t.stage_l1))
    }

    /// Sets MTP prefill control flags (`16` = fill KV on rank 1, `32` = note tokens only) for the next `OP_PP_STAGE`.
    pub fn set_pp_mtp_flags(&mut self, flags: u32) {
        self.pp_mtp_flags = flags & 48;
    }

    /// Drains any in-flight overlapped pipeline RDMA acks on rank 0 (`TpMode::Pipe`).
    pub fn pp_drain(&mut self) -> Result<()> {
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.mode == crate::tp::TpMode::Pipe
            && tp.comm.cfg.rank == 0
        {
            tp.comm.pp_drain_acks()?;
        }
        Ok(())
    }

    /// Rank 0 (`TpMode::Pipe`): asks rank 1 to run up to `dmax` local `blk.40` MTP draft steps.
    pub fn pp_mtp_draft(&mut self, cur_tok: u32, pos0: u32, dmax: usize, conf: f32) -> Result<Vec<u32>> {
        let Some(tp) = self.tp.as_mut() else {
            return Ok(Vec::new());
        };
        if tp.comm.cfg.mode != crate::tp::TpMode::Pipe || tp.comm.cfg.rank != 0 || dmax == 0 {
            return Ok(Vec::new());
        }
        tp.comm.send_cmd(&crate::tp::TpCmd {
            op: crate::tp::OP_PP_MTP_DRAFT,
            pos0,
            flags: dmax as u32,
            tokens: vec![cur_tok, conf.to_bits()],
        })?;
        let reply = tp.comm.pp_recv_u32s(1 + dmax)?;
        let k = (reply[0] as usize).min(dmax);
        Ok(reply[1..1 + k].to_vec())
    }

    /// Rank 0 (`TpMode::Pipe`): tells rank 1 to sync `pp_h_last` + MTP KV + noted tokens after verify commit.
    pub fn pp_mtp_sync(&mut self, cur_tok: u32, accepted_drafts: &[u32], bonus: u32, pos: u32, used_suffix: bool) -> Result<()> {
        let Some(tp) = self.tp.as_mut() else {
            return Ok(());
        };
        if tp.comm.cfg.mode != crate::tp::TpMode::Pipe || tp.comm.cfg.rank != 0 {
            return Ok(());
        }
        let mut payload = Vec::with_capacity(2 + accepted_drafts.len());
        payload.push(cur_tok);
        payload.push(bonus);
        payload.extend_from_slice(accepted_drafts);
        let flags = (accepted_drafts.len() as u32) | (u32::from(used_suffix) << 16);
        tp.comm.send_cmd(&crate::tp::TpCmd {
            op: crate::tp::OP_PP_MTP_FILL,
            pos0: pos,
            flags,
            tokens: payload,
        })
    }

    pub fn tp_rank(&self) -> usize {
        self.tp.as_ref().map_or(0, |t| t.comm.cfg.rank)
    }

    /// True if layer `l`'s mixer (`GDP` or `MQA`) is TP-sharded (all layers in `Full`, MoE layers only in `Smart`).
    #[inline]
    fn tp_mixer_sharded(&self, l: usize) -> bool {
        self.tp.as_ref().is_some_and(|t| l < t.layers.len() && t.layers[l].attn_q.is_some())
    }

    /// Mode-adaptive mixer sharding for batch width `n`: on MQA layers (`MqaState` replicated on both ranks),
    /// uses 2-NPU sharded MQA for `n >= nemo_npu_min_n()` prefill and replicated CPU `KLAY` MQA (`0` RDMA syncs) for `n < nemo_npu_min_n()`.
    #[inline]
    fn tp_mixer_sharded_for_n(&self, l: usize, n: usize) -> bool {
        if !self.tp_mixer_sharded(l) {
            return false;
        }
        if !self.h.is_recr(l)
            && n < nemo_npu_min_n()
            && tp_adaptive_mqa()
            && self.dense_cache[l].attn_q.is_some()
            && self.dense_cache[l].attn_output.is_some()
        {
            return false;
        }
        true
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
        self.mtp.is_some() || (self.is_pp() && self.tp_rank() == 0 && self.has_mtp_head)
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
            mtp.reset_context();
        }
        self.pp_prev_h = None;
        self.pp_mtp_skipped = false;
        self.pp_mtp_restarted = false;
        self.pp_h_last.clear();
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
            mtp.reset_context();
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
        let who = match self.tp_rank() {
            0 => "m",
            1 => "r1",
            2 => "r2",
            _ => "rx",
        };
        let payload = self.state_bytes(npos, include_mtp);
        let (sl0, sl1) = if self.is_pp() { self.stage_range() } else { (0, self.h.n_layer) };
        let (l0, l1) = (sl0 as u32, sl1 as u32);
        let res = if pinned {
            crate::markfile::save_pinned(key, who, ident, l0, l1, npos as u32, &payload)
        } else {
            crate::markfile::save(key, who, ident, l0, l1, npos as u32, &payload)
        };
        if let Err(e) = &res {
            eprintln!("nemochonk disk-mark save err ({who}): {e}");
        }
        res.is_ok()
    }

    fn load_disk_mark_local(&mut self, key: u64, ident: u64, npos: usize, pinned: bool) -> Option<Option<Vec<f32>>> {
        let who = match self.tp_rank() {
            0 => "m",
            1 => "r1",
            2 => "r2",
            _ => "rx",
        };
        let (sl0, sl1) = if self.is_pp() { self.stage_range() } else { (0, self.h.n_layer) };
        let (l0, l1) = (sl0 as u32, sl1 as u32);
        let (payload, _) = if pinned {
            crate::markfile::load_pinned(key, who, ident, l0, Some(l1), npos as u32)?
        } else {
            crate::markfile::load(key, who, ident, l0, Some(l1), npos as u32)?
        };
        match self.set_state_bytes(npos, &payload) {
            Ok(h) => {
                if let Some(ref hv) = h {
                    self.pp_prev_h = Some(hv.clone());
                    self.pp_h_last = hv.clone();
                } else {
                    self.pp_prev_h = None;
                    self.pp_h_last.clear();
                }
                self.pp_mtp_skipped = false;
                self.pp_mtp_restarted = false;
                Some(h)
            }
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
        let (sl0, sl1) = self.stage_range();
        while self.slot_gdp.len() < n_slots {
            let mut gvec = Vec::with_capacity(self.h.n_layer);
            let mut mvec = Vec::with_capacity(self.h.n_layer);
            for l in 0..self.h.n_layer {
                let owned = l >= sl0 && l < sl1;
                if self.h.is_recr(l) {
                    if owned {
                        let ng = if self.tp_mixer_sharded(l) { self.h.ssm_n_group / 2 } else { self.h.ssm_n_group };
                        let ch = ng * (self.h.ssm_d_state + self.h.ssm_r * (self.h.ssm_d_state + self.h.ssm_v_dim));
                        gvec.push(Some(GdpState::new(ch, ng, self.h.ssm_v_dim, self.h.ssm_d_state)));
                    } else {
                        gvec.push(None);
                    }
                    mvec.push(None);
                } else {
                    gvec.push(None);
                    mvec.push(owned.then(|| MqaState::new(cap, self.h.head_dim, self.h.idx_head_dim, kvf)));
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

    /// Swaps `self.gdp` / `self.mqa` with `self.slot_gdp[s]` / `self.slot_mqa[s]` across all TP ranks (`O(1)` pointer swap).
    pub fn swap_slot(&mut self, s: usize, slot_ctx: u32) -> Result<()> {
        let sc = slot_ctx.max(2048);
        self.ensure_slots(s + 1, sc);
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_SLOT_SWAP,
                pos0: s as u32,
                flags: sc,
                tokens: Vec::new(),
            })?;
        }
        self.swap_slot_local(s);
        Ok(())
    }

    fn swap_slot_local(&mut self, s: usize) {
        for l in 0..self.h.n_layer {
            core::mem::swap(&mut self.gdp[l], &mut self.slot_gdp[s][l]);
            core::mem::swap(&mut self.mqa[l], &mut self.slot_mqa[s][l]);
        }
    }

    /// Returns and resets 2-stage output head statistics (`TORC_LM_HEAD_2S`) if active.
    pub fn lm_head_2s_summary_and_reset(&mut self) -> Option<String> {
        if let Some(ref mut rq) = self.local_rabitq_head {
            return rq.summary_and_reset();
        }
        self.tp.as_mut().and_then(|t| {
            t.rabitq_head
                .as_mut()
                .and_then(crate::rabitq_head::RabitqHead::summary_and_reset)
                .or_else(|| t.head_2s.as_mut().and_then(LmHead2S::summary_and_reset))
        })
    }

    /// Snapshot of all GDP conv+SSM states (for prompt marks / rollback).
    pub fn rec_state(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for g in self.gdp.iter().flatten() {
            #[cfg(feature = "hip")]
            if g.gpu_ahead
                && let Some(ref hs) = g.hip_state
                && let Ok((c, s)) = hs.download_vecs()
            {
                out.extend_from_slice(&c);
                out.extend_from_slice(&s);
                continue;
            }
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
            #[cfg(feature = "hip")]
            {
                g.gpu_ahead = false;
                g.gpu_stale = true;
            }
        }
        Ok(())
    }

    /// Snapshot of GDP states only for layers `l0..l1` (used by 2-box worker marks).
    pub fn rec_state_range(&self, l0: usize, l1: usize) -> Vec<f32> {
        let mut out = Vec::new();
        for g in self.gdp[l0..l1].iter().flatten() {
            #[cfg(feature = "hip")]
            if g.gpu_ahead
                && let Some(ref hs) = g.hip_state
                && let Ok((c, s)) = hs.download_vecs()
            {
                out.extend_from_slice(&c);
                out.extend_from_slice(&s);
                continue;
            }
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
            #[cfg(feature = "hip")]
            {
                g.gpu_ahead = false;
                g.gpu_stale = true;
            }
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

    fn cap_layer_tap(&mut self, layer_id: u32, streams: &[f32], cur: &[f32], n: usize) {
        let Some(c) = self.dcap.as_mut() else { return };
        let Some(slot) = c.targets.iter().position(|&t| t == layer_id) else { return };
        let dm = self.h.d_model;
        let ns = self.h.n_stream;
        let dst = &mut c.rows[slot];
        if dflash_tap_cur() {
            dst.extend_from_slice(&cur[..n * dm]);
        } else {
            // Match `modeling_nemochonk.py:859`: un-normed stream 0 (`streams[:, :, 0, :]`) at layer entry!
            dst.reserve(n * dm);
            for t in 0..n {
                dst.extend_from_slice(&streams[(t * ns) * dm..(t * ns + 1) * dm]);
            }
        }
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
        #[cfg(feature = "hip")]
        let want_gpu_verify = kernels::hip::hip_gdp_verify_enabled()
            && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
            && self.tp.is_none();
        for g in self.gdp.iter_mut().flatten() {
            #[cfg(feature = "hip")]
            if want_gpu_verify && g.hip_state.is_some() && !g.gpu_stale {
                let ng = g.hip_state.as_ref().unwrap().ng();
                if g.hip_verify_base.is_none() {
                    if let Ok(base) = kernels::hip::HipGdpState::new(ng) {
                        g.hip_verify_base = Some(base);
                    }
                }
                if let (Some(hs), Some(base)) = (g.hip_state.as_ref(), g.hip_verify_base.as_ref())
                    && base.copy_from(hs).is_ok()
                {
                    g.hip_verify_active = true;
                    g.hip_verify_x.clear();
                    g.verifying = true;
                    g.log_n = 0;
                    continue;
                }
                kernels::hip::record_fallback("gdp_verify_d2d_copy_failed");
            } else if !want_gpu_verify && g.hip_state.is_some() {
                kernels::hip::record_fallback("gdp_verify_opt_in_off");
            }
            #[cfg(feature = "hip")]
            {
                g.hip_verify_active = false;
                let _ = g.ensure_host_current();
            }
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
        #[cfg(feature = "hip")]
        let had_gpu_verify = self.gdp.iter().flatten().any(|g| g.hip_verify_active);
        #[cfg(feature = "hip")]
        if had_gpu_verify {
            kernels::hip::record_gdp_verify(false);
        }
        for g in self.gdp.iter_mut().flatten() {
            g.verifying = false;
            g.log_n = 0;
            #[cfg(feature = "hip")]
            {
                g.hip_verify_active = false;
                g.hip_verify_x.clear();
            }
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

        // Opt-in GPU-resident speculative GDP rollback: D2D restore + GPU replay of `0..kept` tokens with zero host state download.
        #[cfg(feature = "hip")]
        {
            let dm = self.h.d_model;
            let gpu_todo: Vec<usize> = self
                .gdp
                .iter()
                .enumerate()
                .filter_map(|(l, g)| g.as_ref().filter(|x| x.hip_verify_active && x.verifying && kept < x.log_n).map(|_| l))
                .collect();
            if !gpu_todo.is_empty() {
                kernels::hip::record_gdp_verify(true);
                let mut dummy_out = vec![0.0f32; kept * dm];
                for l in gpu_todo {
                    let lu = l as u32;
                    let ng = ng_full;
                    let mut restored = false;
                    if let Some(g) = self.gdp[l].as_mut()
                        && let (Some(hs), Some(base)) = (g.hip_state.as_ref(), g.hip_verify_base.as_ref())
                        && hs.copy_from(base).is_ok()
                    {
                        if kept == 0 {
                            restored = true;
                        } else if g.hip_verify_x.len() >= kept * dm
                            && let Some(wg) = self.hip_gdp_weights[l].as_ref()
                        {
                            let dc = &self.dense_cache[l];
                            let load_ok = (|| -> Result<()> {
                                let (tq_r, tk_r, tv_r, tg_r, to_r);
                                let mq = if let Some(ref om) = dc.attn_q { om.as_mat() } else { tq_r = self.w.layer(lu, "attn_q.weight")?; Mat::of(&tq_r) };
                                let mk = if let Some(ref om) = dc.attn_k { om.as_mat() } else { tk_r = self.w.layer(lu, "attn_k.weight")?; Mat::of(&tk_r) };
                                let mv = if let Some(ref om) = dc.attn_v { om.as_mat() } else { tv_r = self.w.layer(lu, "attn_v.weight")?; Mat::of(&tv_r) };
                                let mg = if let Some(ref om) = dc.attn_gate { om.as_mat() } else { tg_r = self.w.layer(lu, "attn_gate.weight")?; Mat::of(&tg_r) };
                                let mo = if let Some(ref om) = dc.attn_output { om.as_mat() } else { to_r = self.w.layer(lu, "attn_output.weight")?; Mat::of(&to_r) };
                                let tb = self.w.layer(lu, "ssm_beta.weight")?;
                                let ta = self.w.layer(lu, "ssm_alpha.weight")?;
                                let in_mats = [
                                    (mq.ty, mq.data, mq.rows),
                                    (mk.ty, mk.data, mk.rows),
                                    (mv.ty, mv.data, mv.rows),
                                    (mg.ty, mg.data, mg.rows),
                                    (tb.t.ty, tb.data, tb.shape().1),
                                    (ta.t.ty, ta.data, ta.shape().1),
                                ];
                                kernels::hip::hip_dense_gdp_layer(
                                    &g.hip_verify_x[..kept * dm],
                                    kept,
                                    dm,
                                    &in_mats,
                                    hs,
                                    wg,
                                    ng,
                                    self.h.ssm_decay_min,
                                    self.h.rms_eps,
                                    mo.ty,
                                    mo.data,
                                    mo.rows,
                                    &mut dummy_out,
                                )
                                .or_else(err)
                            })();
                            restored = load_ok.is_ok();
                        }
                    }
                    if let Some(g) = self.gdp[l].as_mut() {
                        g.hip_verify_active = false;
                        g.hip_verify_x.clear();
                        if restored {
                            g.verifying = false;
                            g.log_n = 0;
                            g.gpu_ahead = true;
                            g.gpu_stale = false;
                        } else {
                            kernels::hip::record_fallback("gdp_verify_gpu_replay_failed");
                        }
                    }
                }
            }
        }

        // Roll back + replay any remaining CPU-verified GDP layers in parallel across cores.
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
            #[cfg(feature = "hip")]
            {
                g.gpu_ahead = false;
                g.gpu_stale = true;
            }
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

    /// Worker loop (`torc-run <model> serve-tp`) for TP rank 1 or PP ranks `1..world`.
    pub fn serve_tp_worker(&mut self) -> Result<()> {
        if self.tp.is_none() || self.tp_rank() == 0 {
            return err("serve_tp_worker requires TORC_TP_WORLD>=2 and TORC_TP_RANK>=1");
        }
        let is_mid = self.is_pp_mid();
        let is_hybrid_r1 = self.is_hybrid_pp_tp() && self.tp_rank() == 1;
        let is_hybrid_r2 = self.is_hybrid_pp_tp() && self.tp_rank() == 2;
        let (sl0_init, sl1_init) = self.stage_range();
        eprintln!(
            "torc-run: NemoChonk {} rank {}/{} worker ready (layers {sl0_init}..{sl1_init})",
            if self.is_hybrid_pp_tp() {
                "HYBRID-PP3-TP2"
            } else if self.is_pp() {
                "PP"
            } else {
                "TP"
            },
            self.tp_rank(),
            self.tp_world()
        );
        let nv = self.h.n_vocab;
        let mut dummy_logits: Vec<f32> = Vec::new();
        loop {
            let cmd = self.tp.as_mut().unwrap().comm.recv_cmd()?;
            match cmd.op {
                crate::tp::OP_FWD => {
                    let _decode_width = (cmd.tokens.len() <= 8).then(crate::pool::Width::decode);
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
                crate::tp::OP_RESET => {
                    if is_mid || is_hybrid_r1 {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    }
                    self.reset_local();
                }
                crate::tp::OP_VERIFY_BEGIN => {
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    }
                    self.verify_begin_local();
                }
                crate::tp::OP_VERIFY_COMMIT => {
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    }
                    self.verify_commit_local(cmd.pos0 as usize);
                }
                crate::tp::OP_MARK_SAVE => {
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    }
                    self.save_mark_local(cmd.pos0 as usize);
                }
                crate::tp::OP_MARK_LOAD => {
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    }
                    self.load_mark_local(cmd.pos0 as usize)?;
                }
                crate::tp::OP_DISK_MARK_SAVE => {
                    if cmd.tokens.len() != 4 {
                        return err("nemochonk tp: OP_DISK_MARK_SAVE bad payload");
                    }
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    }
                    let key = (cmd.tokens[0] as u64) | ((cmd.tokens[1] as u64) << 32);
                    let ident = (cmd.tokens[2] as u64) | ((cmd.tokens[3] as u64) << 32);
                    let include_mtp = (cmd.flags & 1) != 0 && self.has_mtp();
                    let pinned = (cmd.flags & 2) != 0;
                    let ok_local = self.save_disk_mark_local(key, ident, cmd.pos0 as usize, include_mtp, pinned);
                    if is_mid {
                        let down_ok = self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().exchange_u32(u32::from(ok_local))?;
                        let _ = self.tp.as_mut().unwrap().comm.exchange_u32(u32::from(ok_local && down_ok == 1))?;
                    } else {
                        let _ = self.tp.as_mut().unwrap().comm.exchange_u32(u32::from(ok_local))?;
                    }
                }
                crate::tp::OP_DISK_MARK_LOAD => {
                    if cmd.tokens.len() != 4 {
                        return err("nemochonk tp: OP_DISK_MARK_LOAD bad payload");
                    }
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    }
                    let key = (cmd.tokens[0] as u64) | ((cmd.tokens[1] as u64) << 32);
                    let ident = (cmd.tokens[2] as u64) | ((cmd.tokens[3] as u64) << 32);
                    let pinned = (cmd.flags & 2) != 0;
                    let local_res = self.load_disk_mark_local(key, ident, cmd.pos0 as usize, pinned);
                    if is_mid {
                        let down_ok = self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().exchange_u32(u32::from(local_res.is_some()))?;
                        let up_ok = self.tp.as_mut().unwrap().comm.exchange_u32(u32::from(local_res.is_some() && down_ok == 1))?;
                        if up_ok != 1 {
                            self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&crate::tp::TpCmd {
                                op: crate::tp::OP_RESET,
                                pos0: 0,
                                flags: 0,
                                tokens: Vec::new(),
                            })?;
                        }
                        if local_res.is_none() || down_ok != 1 || up_ok != 1 {
                            self.reset_local();
                        }
                    } else {
                        let peer_ok = self.tp.as_mut().unwrap().comm.exchange_u32(u32::from(local_res.is_some()))?;
                        if local_res.is_none() || peer_ok != 1 {
                            self.reset_local();
                        }
                    }
                }
                crate::tp::OP_PP_STAGE => {
                    if cmd.tokens.len() < 6 {
                        return err("nemochonk pp: OP_PP_STAGE short payload");
                    }
                    let toks = &cmd.tokens[6..];
                    let n = toks.len();
                    let _decode_width = (n <= 8).then(crate::pool::Width::decode);
                    let want_logits = (cmd.flags & 1) != 0;
                    let all_logits = (cmd.flags & 2) != 0;
                    let argmax_only = (cmd.flags & 4) != 0;
                    let mtp_fill = (cmd.flags & 16) != 0;
                    let mtp_note_only = (cmd.flags & 32) != 0;
                    if is_hybrid_r2 {
                        self.pp_mtp_flags = cmd.flags;
                    }
                    if (cmd.flags & 8) != 0 {
                        self.verify_begin_local();
                    } else {
                        self.clear_verifying_local();
                    }
                    let dm = self.h.d_model;
                    let mut streams = vec![0.0f32; n * self.h.n_stream * dm];
                    self.tp.as_mut().unwrap().comm.pp_recv_stage_carry(&cmd.tokens[..6], &mut streams)?;
                    let (sl0, sl1) = self.stage_range();
                    let n_rows = if all_logits { n } else { 1 };
                    if is_mid || self.is_pp_mid() {
                        let carry_out = self
                            .forward_range(toks, cmd.pos0, Some(Carry { streams }), sl0, sl1, None)?
                            .ok_or_else(|| format::Error("nemochonk pp: mid stage produced no carry".into()))?;
                        self.tp
                            .as_mut()
                            .unwrap()
                            .comm
                            .pp_next_mut()
                            .unwrap()
                            .pp_send_stage(cmd.pos0, cmd.flags, toks, &carry_out.streams)?;
                        if argmax_only {
                            let picks = self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().pp_recv_u32s(n_rows)?;
                            self.tp.as_mut().unwrap().comm.pp_send_u32s(&picks)?;
                        } else if want_logits {
                            let topk = pp_logits_topk(nv);
                            if topk > 0 {
                                let packed = self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().pp_recv_u32s(n_rows * 2 * topk)?;
                                self.tp.as_mut().unwrap().comm.pp_send_u32s(&packed)?;
                            } else {
                                let need = n_rows * nv;
                                if dummy_logits.len() < need {
                                    dummy_logits.resize(need, 0.0);
                                }
                                self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().pp_recv_f32s(&mut dummy_logits[..need])?;
                                self.tp.as_mut().unwrap().comm.pp_send_f32s(&dummy_logits[..need])?;
                            }
                        }
                    } else {
                        let has_h2s = self.tp.as_ref().is_some_and(|t| t.head_2s.is_some() && t.head_half.is_some());
                        let topk = pp_logits_topk(nv);
                        if argmax_only && has_h2s {
                            let _ = self.forward_range(toks, cmd.pos0, Some(Carry { streams }), sl0, sl1, None)?;
                            let mut picks = vec![0u32; n_rows];
                            let x_head = if all_logits {
                                &self.last_hidden[..n * dm]
                            } else {
                                &self.last_hidden[(n - 1) * dm..n * dm]
                            };
                            let tp = self.tp.as_mut().unwrap();
                            let hh = tp.head_half.as_ref().unwrap();
                            let h2s = tp.head_2s.as_mut().unwrap();
                            for r in 0..n_rows {
                                let ((id, _), _, _) = h2s.eval_local_row(&x_head[r * dm..(r + 1) * dm], hh, 0, None);
                                picks[r] = id;
                                // Early-exit speculative verify: stop at first rejected draft token (0-ULP bit-identical!)
                                if all_logits && r + 1 < n && id != toks[r + 1] {
                                    break;
                                }
                            }
                            self.tp.as_mut().unwrap().comm.pp_send_u32s(&picks)?;
                        } else if argmax_only || want_logits {
                            let need = n_rows * nv;
                            if dummy_logits.len() < need {
                                dummy_logits.resize(need, 0.0);
                            }
                            let _ = self.forward_range(
                                toks,
                                cmd.pos0,
                                Some(Carry { streams }),
                                sl0,
                                sl1,
                                Some((&mut dummy_logits[..need], all_logits)),
                            )?;
                            if argmax_only {
                                let picks: Vec<u32> = (0..n_rows)
                                    .map(|r| crate::ops::argmax(&dummy_logits[r * nv..(r + 1) * nv]) as u32)
                                    .collect();
                                self.tp.as_mut().unwrap().comm.pp_send_u32s(&picks)?;
                            } else if topk > 0 {
                                let packed = pack_topk_logits(&dummy_logits[..need], n_rows, nv, topk);
                                self.tp.as_mut().unwrap().comm.pp_send_u32s(&packed)?;
                            } else {
                                self.tp.as_mut().unwrap().comm.pp_send_f32s(&dummy_logits[..need])?;
                            }
                        } else {
                            let _ = self.forward_range(toks, cmd.pos0, Some(Carry { streams }), sl0, sl1, None)?;
                        }
                        if self.mtp.is_some() {
                            if mtp_note_only {
                                let _ = self.mtp_note_tokens(toks);
                                self.pp_mtp_skipped = true;
                            } else if mtp_fill {
                                if self.pp_mtp_skipped && !self.pp_mtp_restarted {
                                    let kv_s = if cmd.pos0 > 0 && self.pp_prev_h.is_some() {
                                        cmd.pos0 as usize - 1
                                    } else {
                                        cmd.pos0 as usize
                                    };
                                    self.mtp_set_kv_start(kv_s);
                                    self.pp_mtp_restarted = true;
                                }
                                if cmd.pos0 > 0
                                    && let Some(ph) = self.pp_prev_h.clone()
                                {
                                    self.mtp_prefill_kv(&toks[0..1], &ph, cmd.pos0 - 1)?;
                                }
                                if n > 1 {
                                    let h_slice = self.last_hidden[..(n - 1) * dm].to_vec();
                                    self.mtp_prefill_kv(&toks[1..n], &h_slice, cmd.pos0)?;
                                }
                            }
                            if self.last_hidden.len() >= n * dm {
                                let tail0 = (n - 1) * dm;
                                let tail = self.last_hidden[tail0..tail0 + dm].to_vec();
                                self.pp_prev_h = Some(tail.clone());
                                self.pp_h_last = tail;
                            }
                        }
                    }
                }
                crate::tp::OP_PP_MTP_DRAFT => {
                    let dmax = cmd.flags as usize;
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                        let reply = self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().pp_recv_u32s(1 + dmax)?;
                        self.tp.as_mut().unwrap().comm.pp_send_u32s(&reply)?;
                    } else {
                        let _decode_width = crate::pool::Width::decode();
                        let mut drafts = Vec::with_capacity(dmax);
                        if cmd.tokens.len() >= 2 && self.mtp.is_some() && self.pp_h_last.len() == self.h.d_model {
                            let mut cur_tok = cmd.tokens[0];
                            let conf_thr = f32::from_bits(cmd.tokens[1]);
                            let mut cur_h = self.pp_h_last.clone();
                            for step in 0..dmax {
                                let (dtok, conf, next_h) = self.mtp_step(cur_tok, &cur_h, cmd.pos0 + step as u32)?;
                                if conf_thr > 0.0 && conf < conf_thr {
                                    break;
                                }
                                drafts.push(dtok);
                                cur_tok = dtok;
                                cur_h = next_h;
                            }
                        }
                        let mut reply = vec![0u32; 1 + dmax];
                        reply[0] = drafts.len() as u32;
                        reply[1..1 + drafts.len()].copy_from_slice(&drafts);
                        self.tp.as_mut().unwrap().comm.pp_send_u32s(&reply)?;
                    }
                }
                crate::tp::OP_PP_MTP_NOTE => {
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    } else {
                        let _ = self.mtp_note_tokens(&cmd.tokens);
                    }
                }
                crate::tp::OP_PP_MTP_FILL => {
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    } else {
                        let _decode_width = crate::pool::Width::decode();
                        if cmd.tokens.len() >= 2 && self.mtp.is_some() {
                            let cur_tok = cmd.tokens[0];
                            let bonus = cmd.tokens[1];
                            let acc = (cmd.flags & 0xFFFF) as usize;
                            let used_suffix = ((cmd.flags >> 16) & 1) != 0;
                            let dm = self.h.d_model;
                            let prev_h_last = if used_suffix && self.pp_h_last.len() == dm {
                                Some(self.pp_h_last.clone())
                            } else {
                                None
                            };
                            if self.last_hidden.len() >= (acc + 1) * dm {
                                self.pp_h_last.resize(dm, 0.0);
                                self.pp_h_last.copy_from_slice(&self.last_hidden[acc * dm..(acc + 1) * dm]);
                                self.pp_prev_h = Some(self.pp_h_last.clone());
                            }
                            if let Some(ref ph) = prev_h_last
                                && cmd.pos0 > 0
                            {
                                self.mtp_prefill_kv(&[cur_tok], ph, cmd.pos0 - 1)?;
                            }
                            if acc > 0 && cmd.tokens.len() >= 2 + acc {
                                let h_sync = self.last_hidden[..acc * dm].to_vec();
                                self.mtp_prefill_kv(&cmd.tokens[2..2 + acc], &h_sync, cmd.pos0)?;
                            }
                            let _ = self.mtp_note_tokens(&[cur_tok, bonus]);
                        }
                    }
                }
                crate::tp::OP_BATCH_FWD => {
                    let _decode_width = crate::pool::Width::decode();
                    let b = cmd.pos0 as usize;
                    let want_logits = (cmd.flags & 0x8000_0000) != 0;
                    let slot_ctx = (cmd.flags & 0x7FFF_FFFF).max(2048);
                    if cmd.tokens.len() == 3 * b {
                        let slot_ids: Vec<usize> = cmd.tokens[0..b].iter().map(|&x| x as usize).collect();
                        let positions = &cmd.tokens[b..2 * b];
                        let toks = &cmd.tokens[2 * b..3 * b];
                        let max_slot = slot_ids.iter().copied().max().unwrap_or(0) + 1;
                        self.ensure_slots(max_slot, slot_ctx);
                        let carry_in = if self.is_pp() {
                            let mut st = vec![0.0f32; b * self.h.n_stream * self.h.d_model];
                            self.tp.as_mut().unwrap().comm.pp_recv_f32s(&mut st)?;
                            Some(st)
                        } else {
                            None
                        };
                        if is_mid {
                            self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                            let mut mid_out = Vec::new();
                            let _ = self.forward_batch_slots_impl(
                                &slot_ids,
                                toks,
                                positions,
                                slot_ctx,
                                carry_in,
                                Some(&mut mid_out),
                                None,
                            )?;
                            self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().pp_send_f32s(&mid_out)?;
                            if want_logits {
                                let topk = pp_logits_topk(nv);
                                if topk > 0 {
                                    let packed = self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().pp_recv_u32s(b * 2 * topk)?;
                                    self.tp.as_mut().unwrap().comm.pp_send_u32s(&packed)?;
                                } else {
                                    let need = b * nv;
                                    if dummy_logits.len() < need {
                                        dummy_logits.resize(need, 0.0);
                                    }
                                    self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().pp_recv_f32s(&mut dummy_logits[..need])?;
                                    self.tp.as_mut().unwrap().comm.pp_send_f32s(&dummy_logits[..need])?;
                                }
                            } else {
                                let picks = self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().pp_recv_u32s(b)?;
                                self.tp.as_mut().unwrap().comm.pp_send_u32s(&picks)?;
                            }
                        } else if want_logits {
                            let need = b * nv;
                            if dummy_logits.len() < need {
                                dummy_logits.resize(need, 0.0);
                            }
                            let _ = self.forward_batch_slots_impl(
                                &slot_ids,
                                toks,
                                positions,
                                slot_ctx,
                                carry_in,
                                None,
                                Some(&mut dummy_logits[..need]),
                            )?;
                            if self.is_pp() {
                                let topk = pp_logits_topk(nv);
                                if topk > 0 {
                                    let packed = pack_topk_logits(&dummy_logits[..need], b, nv, topk);
                                    self.tp.as_mut().unwrap().comm.pp_send_u32s(&packed)?;
                                } else {
                                    self.tp.as_mut().unwrap().comm.pp_send_f32s(&dummy_logits[..need])?;
                                }
                            }
                        } else {
                            let picks = self.forward_batch_slots_impl(&slot_ids, toks, positions, slot_ctx, carry_in, None, None)?;
                            if self.is_pp() {
                                self.tp.as_mut().unwrap().comm.pp_send_u32s(&picks)?;
                            }
                        }
                    }
                }
                crate::tp::OP_SLOT_SWAP => {
                    if is_mid {
                        self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    }
                    let s = cmd.pos0 as usize;
                    let slot_ctx = cmd.flags.max(2048);
                    self.ensure_slots(s + 1, slot_ctx);
                    self.swap_slot_local(s);
                }
                crate::tp::OP_HYBRID_PP_STAGE if is_hybrid_r1 && !self.is_pp() => {
                    self.begin_three_stage()?;
                }
                crate::tp::OP_HYBRID_SYNC_STATE if is_hybrid_r2 => {
                    self.send_tail_state(cmd.pos0 as usize, cmd.flags as usize)?;
                    self.reset_local();
                }
                crate::tp::OP_HYBRID_SYNC_STATE if is_hybrid_r1 && self.is_pp() => {
                    self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd)?;
                    self.finish_three_stage(cmd.pos0 as usize, cmd.flags as usize)?;
                }
                crate::tp::OP_SHUTDOWN => {
                    if is_mid || is_hybrid_r1 {
                        let _ = self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().send_cmd(&cmd);
                    }
                    break;
                }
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
        self.forward_batch_slots_run(slot_ids, tokens, positions, slot_ctx, None)
    }

    /// Coalesced multi-slot batched decode returning full `[B * n_vocab]` logits on Rank 0 (for non-greedy / sampled slots).
    pub fn forward_batch_slots_logits(
        &mut self,
        slot_ids: &[usize],
        tokens: &[u32],
        positions: &[u32],
        slot_ctx: u32,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _ = self.forward_batch_slots_run(slot_ids, tokens, positions, slot_ctx, Some(out_logits))?;
        Ok(())
    }

    fn forward_batch_slots_run(
        &mut self,
        slot_ids: &[usize],
        tokens: &[u32],
        positions: &[u32],
        slot_ctx: u32,
        out_logits: Option<&mut [f32]>,
    ) -> Result<Vec<u32>> {
        let b = tokens.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        if slot_ids.len() != b || positions.len() != b {
            return err("nemochonk: forward_batch_slots length mismatch");
        }
        let sc = (slot_ctx & 0x7FFF_FFFF).max(2048);
        let max_slot = slot_ids.iter().copied().max().unwrap_or(0) + 1;
        self.ensure_slots(max_slot, sc);
        let want_logits = out_logits.is_some();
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
                flags: sc | if want_logits { 0x8000_0000 } else { 0 },
                tokens: payload,
            })?;
        }
        self.forward_batch_slots_impl(slot_ids, tokens, positions, sc, None, None, out_logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batch_slots_impl(
        &mut self,
        slot_ids: &[usize],
        tokens: &[u32],
        positions: &[u32],
        _slot_ctx: u32,
        carry_in: Option<Vec<f32>>,
        carry_out: Option<&mut Vec<f32>>,
        out_logits: Option<&mut [f32]>,
    ) -> Result<Vec<u32>> {
        let n = tokens.len();
        for (b, &pos) in positions.iter().enumerate() {
            if pos == 0 {
                self.reset_slot(slot_ids[b]);
            }
        }
        let dm = self.h.d_model;
        let ns = self.h.n_stream;
        let t0 = std::time::Instant::now();
        let mut streams = match carry_in {
            Some(st) => st,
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
        let (sl0, sl1) = self.stage_range();
        for l in sl0..sl1 {
            let t_hc = std::time::Instant::now();
            let has_moe = matches!(self.layers[l].ffn, FfnWeights::Moe { .. });
            if let FfnWeights::Moe { ref hc_moe_read, ref pre_exp_norm, .. } = self.layers[l].ffn {
                let norm = pre_exp_norm.as_deref().unwrap_or(&self.layers[l].attn_norm);
                hc_read_dual(
                    &streams,
                    &self.layers[l].hc_attn_read,
                    &self.layers[l].attn_norm,
                    &mut cur,
                    hc_moe_read,
                    norm,
                    &mut shortcut,
                    self.h.rms_eps,
                    dm,
                    n,
                );
            } else {
                hc_read(&streams, &self.layers[l].hc_attn_read, &self.layers[l].attn_norm, self.h.rms_eps, dm, n, &mut cur);
            }
            prof_add(0, t_hc);
            if tp_ov && has_moe && self.tp_mixer_sharded_for_n(l, n) {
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
                let ffn_norm = self.layers[l].ffn_norm.as_ref().unwrap();
                hc_write_and_read(
                    &mut streams,
                    &self.layers[l].hc_attn_mix,
                    &self.layers[l].hc_attn_write,
                    &upd,
                    &self.layers[l].hc_ffn_read,
                    ffn_norm,
                    self.h.rms_eps,
                    dm,
                    n,
                    &mut cur,
                );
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
                    if self.tp_mixer_sharded_for_n(l, n) {
                        let t_ar = std::time::Instant::now();
                        self.tp.as_mut().unwrap().comm.all_reduce_sum(&mut upd)?;
                        prof_add(3, t_ar);
                    }
                }
                if let Some(ffn_norm) = &self.layers[l].ffn_norm {
                    let t_hc2 = std::time::Instant::now();
                    hc_write_and_read(
                        &mut streams,
                        &self.layers[l].hc_attn_mix,
                        &self.layers[l].hc_attn_write,
                        &upd,
                        &self.layers[l].hc_ffn_read,
                        ffn_norm,
                        self.h.rms_eps,
                        dm,
                        n,
                        &mut cur,
                    );
                    prof_add(0, t_hc2);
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
                } else {
                    let t_hc2 = std::time::Instant::now();
                    hc_write(&mut streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, &upd, dm, n);
                    prof_add(0, t_hc2);
                }
            }
        }
        if let Some(co) = carry_out {
            *co = streams;
            return Ok(Vec::new());
        }
        if self.is_pp() && self.tp_rank() == 0 {
            let nv = self.h.n_vocab;
            let tp = self.tp.as_mut().unwrap();
            tp.comm.pp_send_f32s(&streams)?;
            if let Some(out_lg) = out_logits {
                let topk = pp_logits_topk(nv);
                if topk > 0 {
                    let packed = tp.comm.pp_recv_u32s(n * 2 * topk)?;
                    unpack_topk_logits(&packed, out_lg, n, nv, topk);
                } else {
                    tp.comm.pp_recv_f32s(&mut out_lg[..n * nv])?;
                }
                return Ok(Vec::new());
            }
            return tp.comm.pp_recv_u32s(n);
        }
        let t_head = std::time::Instant::now();
        hc_read(&streams, &self.hc_head_read, &self.output_norm, self.h.rms_eps, dm, n, &mut cur);
        let nv = self.h.n_vocab;
        let picks = if let Some(out_lg) = out_logits {
            if let Some(tp) = self.tp.as_mut()
                && let Some(hh) = &tp.head_half
            {
                if tp.comm.cfg.mode == crate::tp::TpMode::Pipe {
                    mm_group(&mut [(hh.as_mat(), &mut out_lg[..n * nv])], &cur, dm, n);
                } else {
                    let half = hh.rows;
                    let mut local_lg = vec![0.0f32; n * half];
                    mm_group(&mut [(hh.as_mat(), &mut local_lg)], &cur, dm, n);
                    tp.comm.gather_vocab_halves(&local_lg, &mut out_lg[..n * nv], n, nv)?;
                }
            } else {
                let head = self.w.head()?;
                mm_group(&mut [(Mat::of(&head), &mut out_lg[..n * nv])], &cur, dm, n);
            }
            Vec::new()
        } else if let Some(tp) = self.tp.as_mut()
            && let Some(hh) = &tp.head_half
        {
            if tp.comm.cfg.mode == crate::tp::TpMode::Pipe {
                if let Some(ref mut h2s) = tp.head_2s {
                    (0..n).map(|r| h2s.eval_local_row(&cur[r * dm..(r + 1) * dm], hh, 0, None).0.0).collect()
                } else {
                    let mut lg = vec![0.0f32; n * nv];
                    mm_group(&mut [(hh.as_mat(), &mut lg)], &cur, dm, n);
                    (0..n).map(|r| crate::ops::argmax(&lg[r * nv..(r + 1) * nv]) as u32).collect()
                }
            } else {
                maybe_dump_head_x(&cur, n, dm, tp.comm.cfg.rank);
                if let Some(ref mut rq) = tp.rabitq_head {
                    let half = hh.rows;
                    let row_base = (tp.comm.cfg.rank * half) as u32;
                    let hh_mat = hh.as_mat();
                    let mut local_best = Vec::with_capacity(n);
                    for r in 0..n {
                        let (bi, bv) = rq.eval_argmax(&cur[r * dm..(r + 1) * dm], None, hh_mat, half);
                        local_best.push((row_base + bi, bv));
                    }
                    let merged = tp.comm.reduce_argmax_rows(&local_best)?;
                    merged.into_iter().map(|(id, _)| id).collect()
                } else if let Some(ref mut h2s) = tp.head_2s {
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
            #[cfg(feature = "hip")]
            if !sharded
                && n <= 16
                && kernels::hip::hip_gdp_enabled()
                && kernels::hip::hip_dense_enabled()
                && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
            {
                if !kernels::hip::hip_gdp_batch_enabled() {
                    kernels::hip::record_fallback("gdp_batch_opt_in_off");
                } else if d == 128
                    && v == 64
                    && r == 3
                    && (ng == 24 || ng == 12)
                    && dm.is_multiple_of(128)
                    && d_g.is_multiple_of(128)
                {
                    let dc = &self.dense_cache[l];
                    let (tq_r, tk_r, tv_r, tg_r, to_r);
                    let mq = if let Some(ref om) = dc.attn_q { om.as_mat() } else { tq_r = self.w.layer(lu, "attn_q.weight")?; Mat::of(&tq_r) };
                    let mk = if let Some(ref om) = dc.attn_k { om.as_mat() } else { tk_r = self.w.layer(lu, "attn_k.weight")?; Mat::of(&tk_r) };
                    let mv = if let Some(ref om) = dc.attn_v { om.as_mat() } else { tv_r = self.w.layer(lu, "attn_v.weight")?; Mat::of(&tv_r) };
                    let mg = if let Some(ref om) = dc.attn_gate { om.as_mat() } else { tg_r = self.w.layer(lu, "attn_gate.weight")?; Mat::of(&tg_r) };
                    let mo = if let Some(ref om) = dc.attn_output { om.as_mat() } else { to_r = self.w.layer(lu, "attn_output.weight")?; Mat::of(&to_r) };
                    let t_beta = self.w.layer(lu, "ssm_beta.weight")?;
                    let t_alpha = self.w.layer(lu, "ssm_alpha.weight")?;
                    let is_hip_proj = |ty: u32, cols: usize| -> bool {
                        (ty == 8 && cols.is_multiple_of(32))
                            || (ty == 14 && cols.is_multiple_of(256))
                            || (ty == 40 && cols.is_multiple_of(128))
                    };
                    if is_hip_proj(mq.ty, dm)
                        && is_hip_proj(mk.ty, dm)
                        && is_hip_proj(mv.ty, dm)
                        && is_hip_proj(mg.ty, dm)
                        && is_hip_proj(t_beta.t.ty, dm)
                        && is_hip_proj(t_alpha.t.ty, dm)
                        && is_hip_proj(mo.ty, d_g)
                    {
                        if self.hip_gdp_weights[l].is_none() {
                            let MixerWeights::Gdp { conv1d, a, dt_bias, ssm_norm } = &self.layers[l].mixer else { unreachable!() };
                            match kernels::hip::HipGdpWeights::new(ng, conv1d, a, dt_bias, ssm_norm) {
                                Ok(w) => self.hip_gdp_weights[l] = Some(w),
                                Err(e) => return err(format!("hip gdp batch_slots weights alloc failed: {e}")),
                            }
                        }
                        // Ensure all slot states are allocated and uploaded to GPU before fused launch.
                        for &sid in slot_ids {
                            let state = self.slot_gdp[sid][l].as_mut().expect("slot GDP state");
                            if state.hip_state.is_none() {
                                match kernels::hip::HipGdpState::new(ng) {
                                    Ok(hs) => state.hip_state = Some(hs),
                                    Err(e) => return err(format!("hip gdp batch_slots state alloc failed: {e}")),
                                }
                            }
                            if state.gpu_stale {
                                let hs = state.hip_state.as_ref().unwrap();
                                if let Err(e) = hs.upload(&state.conv, &state.ssm) {
                                    return err(format!("hip gdp batch_slots state upload failed: {e}"));
                                }
                                state.gpu_stale = false;
                            }
                        }
                        let wg = self.hip_gdp_weights[l].as_ref().unwrap();
                        let state_refs: Vec<&kernels::hip::HipGdpState> = slot_ids
                            .iter()
                            .map(|&sid| self.slot_gdp[sid][l].as_ref().unwrap().hip_state.as_ref().unwrap())
                            .collect();
                        let in_mats = [
                            (mq.ty, mq.data, mq.rows),
                            (mk.ty, mk.data, mk.rows),
                            (mv.ty, mv.data, mv.rows),
                            (mg.ty, mg.data, mg.rows),
                            (t_beta.t.ty, t_beta.data, t_beta.shape().1),
                            (t_alpha.t.ty, t_alpha.data, t_alpha.shape().1),
                        ];
                        if let Err(e) = kernels::hip::hip_dense_gdp_batch_slots(
                            x,
                            dm,
                            &in_mats,
                            &state_refs,
                            wg,
                            ng,
                            self.h.ssm_decay_min,
                            self.h.rms_eps,
                            mo.ty,
                            mo.data,
                            mo.rows,
                            out,
                        ) {
                            for &sid in slot_ids {
                                let state = self.slot_gdp[sid][l].as_mut().expect("slot GDP state");
                                state.gpu_ahead = false;
                                state.gpu_stale = true;
                            }
                            return err(format!("hip dense gdp_batch_slots failed: {e}"));
                        }
                        for &sid in slot_ids {
                            let state = self.slot_gdp[sid][l].as_mut().expect("slot GDP state");
                            state.gpu_ahead = true;
                            state.gpu_stale = false;
                        }
                        prof_add(1, t0);
                        return Ok(());
                    } else {
                        kernels::hip::record_fallback("gdp_batch_unsupported_ty");
                    }
                } else {
                    kernels::hip::record_fallback("gdp_batch_shape");
                }
            }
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
            #[cfg(feature = "hip")]
            let ran_hip_gdp_slots = if kernels::hip::hip_gdp_enabled()
                && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                && d == 128
                && v == 64
                && r == 3
                && (ng == 24 || ng == 12)
            {
                if self.hip_gdp_weights[l].is_none() {
                    let MixerWeights::Gdp { conv1d, a, dt_bias, ssm_norm } = &self.layers[l].mixer else { unreachable!() };
                    match kernels::hip::HipGdpWeights::new(ng, conv1d, a, dt_bias, ssm_norm) {
                        Ok(w) => self.hip_gdp_weights[l] = Some(w),
                        Err(e) => return err(format!("hip gdp slot weights alloc failed: {e}")),
                    }
                }
                let wg = self.hip_gdp_weights[l].as_ref().unwrap();
                let decay_min = self.h.ssm_decay_min;
                let rms_eps = self.h.rms_eps;
                for b in 0..n {
                    let state = self.slot_gdp[slot_ids[b]][l].as_mut().expect("slot GDP state");
                    if state.hip_state.is_none() {
                        match kernels::hip::HipGdpState::new(ng) {
                            Ok(hs) => state.hip_state = Some(hs),
                            Err(e) => return err(format!("hip gdp slot state alloc failed: {e}")),
                        }
                    }
                    let hs = state.hip_state.as_ref().unwrap();
                    if state.gpu_stale {
                        if let Err(e) = hs.upload(&state.conv, &state.ssm) {
                            return err(format!("hip gdp slot state upload failed: {e}"));
                        }
                        state.gpu_stale = false;
                    }
                    if let Err(e) = kernels::hip::hip_gdp_scan(
                        hs,
                        wg,
                        &q_buf[b * d_q..(b + 1) * d_q],
                        &k_buf[b * d_k..(b + 1) * d_k],
                        &v_buf[b * d_v..(b + 1) * d_v],
                        &gate_buf[b * d_g..(b + 1) * d_g],
                        &beta[b * ng * r..(b + 1) * ng * r],
                        &g_val[b * ng..(b + 1) * ng],
                        1,
                        ng,
                        decay_min,
                        rms_eps,
                        &mut rec_out[b * d_g..(b + 1) * d_g],
                    ) {
                        state.gpu_ahead = false;
                        state.gpu_stale = true;
                        return err(format!("hip gdp slot scan failed: {e}"));
                    }
                    state.gpu_ahead = true;
                    state.gpu_stale = false;
                }
                true
            } else {
                false
            };
            #[cfg(not(feature = "hip"))]
            let ran_hip_gdp_slots = false;
            if !ran_hip_gdp_slots {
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
                    #[cfg(feature = "hip")]
                    state.ensure_host_current()?;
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
                    #[cfg(feature = "hip")]
                    {
                        state.gpu_stale = true;
                        state.gpu_ahead = false;
                    }
                }
                let eps = self.h.rms_eps;
                let rp = SyncPtr::new(rec_out);
                let gb_ref = &*gate_buf;
                each(n, &|t| {
                    let ro = unsafe { rp.slice(t * d_g, d_g) };
                    let ga = &gb_ref[t * d_g..(t + 1) * d_g];
                    mul_silu_inplace(ro, ga);
                    for hi in 0..ng {
                        rms_norm_inplace(&mut ro[hi * v..(hi + 1) * v], &ssm_norm[hi * v..(hi + 1) * v], eps);
                    }
                });
            }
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
        let use_tp_mqa = self.tp_mixer_sharded_for_n(l, n);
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
            #[cfg(feature = "hip")]
            let hip_mqa_m = kernels::hip::hip_mqa_mode();
            #[cfg(feature = "hip")]
            let batch_iq_pre = if max_any > top_k {
                let mut sp_idx = Vec::new();
                for b in 0..n {
                    if positions[b] as usize + 1 > top_k {
                        sp_idx.push(b);
                    }
                }
                if !sp_idx.is_empty() {
                    let t_iq = self.w.layer(lu, "indexer.attn_q_b.weight")?;
                    if sp_idx.len() == n {
                        for b in 0..n {
                            layer_norm(&mut x_ln[b * dm..(b + 1) * dm], &x[b * dm..(b + 1) * dm], &iqn, &iqnb, self.h.ln_eps);
                        }
                        if t_iq.t.ty != 0 {
                            mm_group(&mut [(Mat::of(&t_iq), &mut iq[..n * inh * idim])], &x_ln[..n * dm], dm, n);
                        } else {
                            mm_any(&t_iq, &x_ln[..n * dm], &mut iq[..n * inh * idim], n);
                        }
                    } else {
                        let sn = sp_idx.len();
                        let mut sx = vec![0.0f32; sn * dm];
                        let mut siq = vec![0.0f32; sn * inh * idim];
                        for (i, &b) in sp_idx.iter().enumerate() {
                            layer_norm(&mut sx[i * dm..(i + 1) * dm], &x[b * dm..(b + 1) * dm], &iqn, &iqnb, self.h.ln_eps);
                        }
                        if t_iq.t.ty != 0 {
                            mm_group(&mut [(Mat::of(&t_iq), &mut siq)], &sx, dm, sn);
                        } else {
                            mm_any(&t_iq, &sx, &mut siq, sn);
                        }
                        for (i, &b) in sp_idx.iter().enumerate() {
                            iq[b * inh * idim..(b + 1) * inh * idim].copy_from_slice(&siq[i * inh * idim..(i + 1) * inh * idim]);
                        }
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            #[cfg(not(feature = "hip"))]
            let batch_iq_pre = false;
            let mut ik_n = [0.0f32; 256];
            #[cfg(feature = "hip")]
            let mut did_hip_batch = false;
            #[cfg(feature = "hip")]
            if n > 1
                && n <= 16
                && hip_mqa_m > 0
                && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                && hd == 256
                && nh <= 16
                && inh == 4
                && idim == 128
            {
                if !kernels::hip::hip_mqa_batch_enabled() {
                    kernels::hip::record_fallback("mqa_batch_opt_in_off");
                } else {
                    let min_avail = kernels::hip::hip_mqa_min_avail();
                    let all_ok = (0..n).all(|b| {
                        let avail = positions[b] as usize + 1;
                        let mqa = self.slot_mqa[slot_ids[b]][l].as_ref().expect("slot MQA state");
                        mqa.kv.fmt() == crate::layers::attn::KvFmt::I8
                            && !mqa.kv.ring
                            && (hip_mqa_m >= 2 || avail >= min_avail)
                    });
                    if all_ok {
                        let mut slot_qi8: Vec<[i8; 4 * 128]> = vec![[0i8; 4 * 128]; n];
                        let mut slot_qwt: Vec<[f32; 4]> = vec![[0.0f32; 4]; n];
                        let mut slot_sparse: Vec<bool> = vec![false; n];
                        let mut slot_sync_lo: Vec<usize> = vec![0; n];
                        let mut slot_kv_s: Vec<usize> = vec![0; n];
                        let w_scale = 1.0f32 / ((idim * inh) as f32).sqrt();
                        for b in 0..n {
                            let pos = positions[b] as usize;
                            let avail = pos + 1;
                            let mqa = self.slot_mqa[slot_ids[b]][l].as_mut().expect("slot MQA state");
                            mqa.kv.put_row(0, pos, hd, &k[b * hd..(b + 1) * hd], &v[b * hd..(b + 1) * hd]);
                            layer_norm(&mut ik_n[..idim], &ik[b * idim..(b + 1) * idim], &ikn, &iknb, self.h.ln_eps);
                            mqa.put_idx_k(pos, &ik_n[..idim]);
                            let kv_s = mqa.kv_start.min(avail);
                            slot_kv_s[b] = kv_s;
                            slot_sync_lo[b] = mqa.kv.gpu_lo.min(pos);
                            if mqa.hip_cache.is_none() {
                                match kernels::hip::HipMqaCache::new(mqa.kv.cap) {
                                    Ok(c) => mqa.hip_cache = Some(c),
                                    Err(e) => return err(format!("hip mqa batch cache alloc failed: {e}")),
                                }
                            }
                            if avail.saturating_sub(kv_s) > top_k {
                                slot_sparse[b] = true;
                                let iqb = &mut iq[b * inh * idim..(b + 1) * inh * idim];
                                if !batch_iq_pre {
                                    let xl = &mut x_ln[b * dm..(b + 1) * dm];
                                    layer_norm(xl, &x[b * dm..(b + 1) * dm], &iqn, &iqnb, self.h.ln_eps);
                                    let t_iq = self.w.layer(lu, "indexer.attn_q_b.weight")?;
                                    mm_any(&t_iq, xl, iqb, 1);
                                }
                                let iwb = &mut iw[b * inh..(b + 1) * inh];
                                if !fuse_ip {
                                    mm_any(t_ip.as_ref().unwrap(), &x[b * dm..(b + 1) * dm], iwb, 1);
                                }
                                for hi in 0..inh {
                                    let qs = quant8(&iqb[hi * idim..(hi + 1) * idim], &mut slot_qi8[b][hi * idim..(hi + 1) * idim]);
                                    slot_qwt[b][hi] = qs * (iwb[hi] * w_scale);
                                }
                            }
                        }
                        let scale = 1.0f32 / (hd as f32).sqrt();
                        let mut reqs: Vec<kernels::hip::MqaSlotReq<'_>> = Vec::with_capacity(n);
                        for (b, att_slot) in att.chunks_exact_mut(qd).enumerate() {
                            let pos = positions[b] as usize;
                            let avail = pos + 1;
                            let mqa = self.slot_mqa[slot_ids[b]][l].as_ref().expect("slot MQA state");
                            reqs.push(kernels::hip::MqaSlotReq {
                                cache: mqa.hip_cache.as_ref().unwrap(),
                                k: &mqa.kv.k,
                                v: &mqa.kv.v,
                                ks: &mqa.kv.k_scale,
                                vs: &mqa.kv.v_scale,
                                ik: &mqa.idx_k,
                                iks: &mqa.idx_ks,
                                sync_lo: slot_sync_lo[b],
                                sync_hi: avail,
                                q: &q[b * qd..(b + 1) * qd],
                                qi8: if slot_sparse[b] { &slot_qi8[b] } else { &[] },
                                qwt: if slot_sparse[b] { &slot_qwt[b] } else { &[] },
                                pos0: pos,
                                n: 1,
                                kv_start: slot_kv_s[b],
                                att_out: att_slot,
                            });
                        }
                        match kernels::hip::hip_mqa_forward_batch_slots(&mut reqs, nh, top_k, scale) {
                            Ok(()) => {
                                for b in 0..n {
                                    self.slot_mqa[slot_ids[b]][l].as_mut().unwrap().kv.gpu_lo = positions[b] as usize + 1;
                                }
                                did_hip_batch = true;
                            }
                            Err(e) => {
                                for b in 0..n {
                                    self.slot_mqa[slot_ids[b]][l].as_mut().unwrap().kv.gpu_lo = 0;
                                }
                                return err(format!("hip mqa_batch_slots failed: {e}"));
                            }
                        }
                    } else {
                        kernels::hip::record_fallback("mqa_batch_ineligible");
                    }
                }
            }
            #[cfg(not(feature = "hip"))]
            let did_hip_batch = false;
            for b in if did_hip_batch { n..n } else { 0..n } {
                let pos = positions[b] as usize;
                let avail = pos + 1;
                let mqa = self.slot_mqa[slot_ids[b]][l].as_mut().expect("slot MQA state");
                mqa.kv.put_row(0, pos, hd, &k[b * hd..(b + 1) * hd], &v[b * hd..(b + 1) * hd]);
                layer_norm(&mut ik_n[..idim], &ik[b * idim..(b + 1) * idim], &ikn, &iknb, self.h.ln_eps);
                mqa.put_idx_k(pos, &ik_n[..idim]);
                #[cfg(feature = "hip")]
                let did_hip_slot = if hip_mqa_m > 0
                    && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                    && hd == 256
                    && nh <= 16
                    && inh == 4
                    && idim == 128
                    && mqa.kv.fmt() == crate::layers::attn::KvFmt::I8
                    && !mqa.kv.ring
                    && (hip_mqa_m >= 2 || avail >= kernels::hip::hip_mqa_min_avail())
                {
                    let kv_s = mqa.kv_start.min(avail);
                    let sync_lo = mqa.kv.gpu_lo.min(pos);
                    if mqa.hip_cache.is_none() {
                        match kernels::hip::HipMqaCache::new(mqa.kv.cap) {
                            Ok(c) => mqa.hip_cache = Some(c),
                            Err(e) => return err(format!("hip mqa slot cache alloc failed: {e}")),
                        }
                    }
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    let res = if avail.saturating_sub(kv_s) <= top_k {
                        kernels::hip::hip_mqa_forward(
                            mqa.hip_cache.as_ref().unwrap(),
                            &mqa.kv.k, &mqa.kv.v, &mqa.kv.k_scale, &mqa.kv.v_scale,
                            &mqa.idx_k, &mqa.idx_ks,
                            sync_lo, avail,
                            &q[b * qd..(b + 1) * qd], &[], &[],
                            pos, 1, nh, kv_s, top_k, scale,
                            &mut att[b * qd..(b + 1) * qd],
                        )
                    } else {
                        let iqb = &mut iq[b * inh * idim..(b + 1) * inh * idim];
                        if !batch_iq_pre {
                            let xl = &mut x_ln[b * dm..(b + 1) * dm];
                            layer_norm(xl, &x[b * dm..(b + 1) * dm], &iqn, &iqnb, self.h.ln_eps);
                            let t_iq = self.w.layer(lu, "indexer.attn_q_b.weight")?;
                            mm_any(&t_iq, xl, iqb, 1);
                        }
                        let iwb = &mut iw[b * inh..(b + 1) * inh];
                        if !fuse_ip {
                            mm_any(t_ip.as_ref().unwrap(), &x[b * dm..(b + 1) * dm], iwb, 1);
                        }
                        let w_scale = 1.0f32 / ((idim * inh) as f32).sqrt();
                        let mut qi8 = [0i8; 4 * 128];
                        let mut qwt = [0.0f32; 4];
                        for hi in 0..inh {
                            let qs = quant8(&iqb[hi * idim..(hi + 1) * idim], &mut qi8[hi * idim..(hi + 1) * idim]);
                            qwt[hi] = qs * (iwb[hi] * w_scale);
                        }
                        kernels::hip::hip_mqa_forward(
                            mqa.hip_cache.as_ref().unwrap(),
                            &mqa.kv.k, &mqa.kv.v, &mqa.kv.k_scale, &mqa.kv.v_scale,
                            &mqa.idx_k, &mqa.idx_ks,
                            sync_lo, avail,
                            &q[b * qd..(b + 1) * qd], &qi8, &qwt,
                            pos, 1, nh, kv_s, top_k, scale,
                            &mut att[b * qd..(b + 1) * qd],
                        )
                    };
                    match res {
                        Ok(()) => {
                            mqa.kv.gpu_lo = avail;
                            true
                        }
                        Err(e) => {
                            mqa.kv.gpu_lo = 0;
                            return err(format!("hip mqa slot failed: {e}"));
                        }
                    }
                } else {
                    false
                };
                #[cfg(not(feature = "hip"))]
                let did_hip_slot = false;
                if did_hip_slot {
                    continue;
                }
                if pos + 1 <= top_k {
                    fa.run_block(&mqa.kv, &q[b * qd..(b + 1) * qd], qd, 1, positions[b], &mut att[b * qd..(b + 1) * qd], None);
                } else {
                    let iqb = &mut iq[b * inh * idim..(b + 1) * inh * idim];
                    if !batch_iq_pre {
                        let xl = &mut x_ln[b * dm..(b + 1) * dm];
                        layer_norm(xl, &x[b * dm..(b + 1) * dm], &iqn, &iqnb, self.h.ln_eps);
                        let t_iq = self.w.layer(lu, "indexer.attn_q_b.weight")?;
                        mm_any(&t_iq, xl, iqb, 1);
                    }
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
                    #[cfg(target_arch = "aarch64")]
                    if inh == 4 && idim == 128 && std::arch::is_aarch64_feature_detected!("dotprod") {
                        let ws = [
                            qs[0] * iwb[0] * w_scale,
                            qs[1] * iwb[1] * w_scale,
                            qs[2] * iwb[2] * w_scale,
                            qs[3] * iwb[3] * w_scale,
                        ];
                        // SAFETY: `dotprod` checked, `inh == 4 && idim == 128`, slices cover `avail`.
                        unsafe {
                            score_indexer_4x128_neon(&mqa.idx_k, &mqa.idx_ks, &qi8[..512], ws, avail, &mut scores);
                        }
                    } else {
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
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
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
        let is_pp_r0 = self.is_pp() && self.tp_rank() == 0;
        let pp_vbit = if is_pp_r0 {
            let vb = if self.verify_armed { 8u32 } else { 0u32 };
            self.verify_armed = false;
            vb
        } else {
            0u32
        };
        if !is_pp_r0
            && let Some(tp) = self.tp.as_mut()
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
        // Run owned layers without triggering a second OP_FWD broadcast, then compute vocab argmax (or hand off in PP=2).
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
        let (sl0, sl1) = if is_pp_r0 { (0, self.pp_split()) } else { (0, self.h.n_layer) };
        for l in sl0..sl1 {
            let t_hc = std::time::Instant::now();
            let has_moe = matches!(self.layers[l].ffn, FfnWeights::Moe { .. });
            if let FfnWeights::Moe { ref hc_moe_read, ref pre_exp_norm, .. } = self.layers[l].ffn {
                let norm = pre_exp_norm.as_deref().unwrap_or(&self.layers[l].attn_norm);
                hc_read_dual(
                    &streams,
                    &self.layers[l].hc_attn_read,
                    &self.layers[l].attn_norm,
                    &mut cur,
                    hc_moe_read,
                    norm,
                    &mut shortcut,
                    self.h.rms_eps,
                    dm,
                    n,
                );
            } else {
                hc_read(&streams, &self.layers[l].hc_attn_read, &self.layers[l].attn_norm, self.h.rms_eps, dm, n, &mut cur);
            }
            if self.dcap.as_ref().is_some_and(|c| c.targets.contains(&(l as u32))) {
                self.cap_layer_tap(l as u32, &streams, &cur, n);
            }
            prof_add(0, t_hc);
            if (tp_ov
                && has_moe
                && (self.tp_mixer_sharded_for_n(l, n) || (self.is_hybrid_pp_tp() && n >= nemo_npu_min_n())))
                || (self.is_pp_exec() && has_moe && n >= nemo_npu_min_n())
            {
                if n >= nemo_npu_min_n() {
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
                    let ffn_norm = self.layers[l].ffn_norm.as_ref().unwrap();
                    hc_write_and_read(
                        &mut streams,
                        &self.layers[l].hc_attn_mix,
                        &self.layers[l].hc_attn_write,
                        &upd,
                        &self.layers[l].hc_ffn_read,
                        ffn_norm,
                        self.h.rms_eps,
                        dm,
                        n,
                        &mut cur,
                    );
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
                if let Some(ffn_norm) = &self.layers[l].ffn_norm {
                    let t_hc2 = std::time::Instant::now();
                    hc_write_and_read(
                        &mut streams,
                        &self.layers[l].hc_attn_mix,
                        &self.layers[l].hc_attn_write,
                        &upd,
                        &self.layers[l].hc_ffn_read,
                        ffn_norm,
                        self.h.rms_eps,
                        dm,
                        n,
                        &mut cur,
                    );
                    prof_add(0, t_hc2);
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
                } else {
                    let t_hc2 = std::time::Instant::now();
                    hc_write(&mut streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, &upd, dm, n);
                    prof_add(0, t_hc2);
                }
            }
        }
        if is_pp_r0 {
            let n_rows = if all_rows { n } else { 1 };
            let mflags = self.pp_mtp_flags;
            self.pp_mtp_flags = 0;
            let flags = 5u32 | if all_rows { 2 } else { 0 } | pp_vbit | mflags;
            let tp = self.tp.as_mut().unwrap();
            tp.comm.pp_send_stage(pos0, flags, tokens, &streams)?;
            return tp.comm.pp_recv_u32s(n_rows);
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
            if let Some(ref mut rq) = tp.rabitq_head {
                let half = hh.rows;
                let row_base = (tp.comm.cfg.rank * half) as u32;
                let hh_mat = hh.as_mat();
                let mut local_best = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let (bi, bv) = rq.eval_argmax(&x_head[r * dm..(r + 1) * dm], None, hh_mat, half);
                    local_best.push((row_base + bi, bv));
                }
                let merged = tp.comm.reduce_argmax_rows(&local_best)?;
                merged.into_iter().map(|(id, _)| id).collect()
            } else if let Some(ref mut h2s) = tp.head_2s {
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
            let head_mat = Mat::of(&head);
            if let Some(ref mut rq) = self.local_rabitq_head {
                let mut out = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let (id, _) = rq.eval_argmax(&x_head[r * dm..(r + 1) * dm], None, head_mat, nv);
                    out.push(id);
                }
                out
            } else {
                let mut lg = vec![0.0f32; n_rows * nv];
                mm_group(&mut [(head_mat, &mut lg)], x_head, dm, n_rows);
                (0..n_rows).map(|r| crate::ops::argmax(&lg[r * nv..(r + 1) * nv]) as u32).collect()
            }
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
        let is_pp_r0 = self.is_pp() && self.tp_rank() == 0 && l0 == 0 && l1 == self.h.n_layer && carry_in.is_none();
        let pp_vbit = if is_pp_r0 {
            let vb = if self.verify_armed { 8u32 } else { 0u32 };
            self.verify_armed = false;
            vb
        } else {
            0u32
        };
        let l1_run = if is_pp_r0 { self.pp_split() } else { l1 };
        // Rank 0 broadcasts this forward pass to rank 1 immediately before embedding (in TP modes)!
        if !is_pp_r0
            && let Some(tp) = self.tp.as_mut()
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
                if n >= 32 && !crate::pool::in_job() {
                    let stp = SyncPtr::new(&mut st);
                    let emb_ty = emb.t.ty;
                    each(n, &|t| {
                        // SAFETY: each token `t` owns disjoint `t * ns * dm .. (t + 1) * ns * dm`.
                        let dst = unsafe { stp.slice(t * ns * dm, ns * dm) };
                        kops::dequantize(emb_ty, &raw[t * rb..(t + 1) * rb], &mut dst[..dm]);
                        let (first, rest) = dst.split_at_mut(dm);
                        for s in 1..ns {
                            rest[(s - 1) * dm..s * dm].copy_from_slice(first);
                        }
                    });
                } else {
                    let mut row = vec![0.0f32; dm];
                    for t in 0..n {
                        kops::dequantize(emb.t.ty, &raw[t * rb..(t + 1) * rb], &mut row);
                        for s in 0..ns {
                            st[(t * ns + s) * dm..(t * ns + s + 1) * dm].copy_from_slice(&row);
                        }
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

        for l in l0..l1_run {
            let t_hc = std::time::Instant::now();
            // DFlash2 target_layers [1, 11, 20, 30] match `modeling_nemochonk.py:859` (`streams[:, :, 0, :]`, un-normed!)
            let has_moe = matches!(self.layers[l].ffn, FfnWeights::Moe { .. });
            if let FfnWeights::Moe { ref hc_moe_read, ref pre_exp_norm, .. } = self.layers[l].ffn {
                let norm = pre_exp_norm.as_deref().unwrap_or(&self.layers[l].attn_norm);
                hc_read_dual(
                    &streams,
                    &self.layers[l].hc_attn_read,
                    &self.layers[l].attn_norm,
                    &mut cur,
                    hc_moe_read,
                    norm,
                    &mut shortcut,
                    self.h.rms_eps,
                    dm,
                    n,
                );
            } else {
                hc_read(&streams, &self.layers[l].hc_attn_read, &self.layers[l].attn_norm, self.h.rms_eps, dm, n, &mut cur);
            }
            if self.dcap.as_ref().is_some_and(|c| c.targets.contains(&(l as u32))) {
                self.cap_layer_tap(l as u32, &streams, &cur, n);
            }
            prof_add(0, t_hc);

            if (tp_ov
                && has_moe
                && (self.tp_mixer_sharded_for_n(l, n) || (self.is_hybrid_pp_tp() && n >= nemo_npu_min_n())))
                || (self.is_pp_exec() && has_moe && n >= nemo_npu_min_n())
            {
                if n >= nemo_npu_min_n() {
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
                    let ffn_norm = self.layers[l].ffn_norm.as_ref().unwrap();
                    hc_write_and_read(
                        &mut streams,
                        &self.layers[l].hc_attn_mix,
                        &self.layers[l].hc_attn_write,
                        &upd,
                        &self.layers[l].hc_ffn_read,
                        ffn_norm,
                        self.h.rms_eps,
                        dm,
                        n,
                        &mut cur,
                    );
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

                // Feed-forward: None, Dense, or Latent MoE
                if let Some(ffn_norm) = &self.layers[l].ffn_norm {
                    let t_hc2 = std::time::Instant::now();
                    hc_write_and_read(
                        &mut streams,
                        &self.layers[l].hc_attn_mix,
                        &self.layers[l].hc_attn_write,
                        &upd,
                        &self.layers[l].hc_ffn_read,
                        ffn_norm,
                        self.h.rms_eps,
                        dm,
                        n,
                        &mut cur,
                    );
                    prof_add(0, t_hc2);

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
                } else {
                    let t_hc2 = std::time::Instant::now();
                    hc_write(&mut streams, &self.layers[l].hc_attn_mix, &self.layers[l].hc_attn_write, &upd, dm, n);
                    prof_add(0, t_hc2);
                }
            }
        }

        if is_pp_r0 {
            let mflags = self.pp_mtp_flags;
            self.pp_mtp_flags = 0;
            let flags = match &logits {
                None => 0u32,
                Some((_, false)) => 1u32,
                Some((_, true)) => 3u32,
            } | pp_vbit
                | mflags;
            let tp = self.tp.as_mut().unwrap();
            tp.comm.pp_send_stage(pos0, flags, tokens, &streams)?;
            if let Some((out_logits, all_logits)) = logits {
                let nv = self.h.n_vocab;
                let n_rows = if all_logits { n } else { 1 };
                let topk = pp_logits_topk(nv);
                if topk > 0 {
                    let packed = tp.comm.pp_recv_u32s(n_rows * 2 * topk)?;
                    unpack_topk_logits(&packed, out_logits, n_rows, nv, topk);
                } else {
                    tp.comm.pp_recv_f32s(&mut out_logits[..n_rows * nv])?;
                }
            }
            return Ok(None);
        }

        if l1 < self.h.n_layer {
            return Ok(Some(Carry { streams }));
        }

        let t_head = std::time::Instant::now();
        hc_read(&streams, &self.hc_head_read, &self.output_norm, self.h.rms_eps, dm, n, &mut cur);
        self.cap_tap(self.h.n_layer as u32, &cur, n);
        // Keep last hidden state(s) for native sm125 MTP head or PP=3 LmHead2S
        if self.is_hybrid_pp_tp() && self.tp_rank() == 2 {
            let rows = (self.pp_mtp_flags >> 8) as usize;
            if rows > n || self.pp_h_last.len() + rows * dm > BLOCK_MAX * dm {
                return err("pp3_tp2: bad hidden-state range");
            }
            self.pp_h_last.extend_from_slice(&cur[(n - rows) * dm..n * dm]);
        } else if self.mtp.is_some() || self.tp.as_ref().is_some_and(|t| t.head_2s.is_some()) {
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
                if tp.comm.cfg.mode == crate::tp::TpMode::Pipe {
                    mm_group(&mut [(hh.as_mat(), &mut out_logits[..n_rows * nv])], x_head, dm, n_rows);
                } else {
                    let half = hh.rows;
                    let mut local_lg = vec![0.0f32; n_rows * half];
                    mm_group(&mut [(hh.as_mat(), &mut local_lg)], x_head, dm, n_rows);
                    tp.comm.gather_vocab_halves(&local_lg, &mut out_logits[..n_rows * nv], n_rows, nv)?;
                }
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
        if n >= 16 && ne <= 512 && !crate::pool::in_job() {
            let mut sel_e = vec![0u16; n * k_used];
            let mut sel_w = vec![0.0f32; n * k_used];
            let sep = SyncPtr::new(&mut sel_e);
            let swp = SyncPtr::new(&mut sel_w);
            let bias_on_logits = self.h.bias_on_logits;
            let w_norm = self.h.w_norm;
            let w_scale = self.h.w_scale;
            each(n, &|t| {
                let lr = &r_logits[t * ne..(t + 1) * ne];
                let mut scored = [(0.0f32, 0.0f32, 0usize); 512];
                for e in 0..ne {
                    let p = sigmoid(lr[e]);
                    let sel = (if bias_on_logits { lr[e] } else { p }) + exp_probs_b[e];
                    scored[e] = (sel, p, e);
                }
                let sl = &mut scored[..ne];
                let cmp = |a: &(f32, f32, usize), b: &(f32, f32, usize)| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2));
                sl.select_nth_unstable_by(k_used - 1, cmp);
                let top = &mut sl[..k_used];
                top.sort_by(cmp);
                let sum_p: f32 = if w_norm {
                    top.iter().map(|x| x.1).sum::<f32>().max(1e-20)
                } else {
                    1.0
                };
                // SAFETY: each token `t` owns disjoint `t * k_used .. (t + 1) * k_used`.
                let de = unsafe { sep.slice(t * k_used, k_used) };
                let dw = unsafe { swp.slice(t * k_used, k_used) };
                for (i, &(_, p, e)) in top.iter().enumerate() {
                    de[i] = e as u16;
                    dw[i] = (p / sum_p) * w_scale;
                }
            });
            let mut cnts = [0u32; 512];
            for &e in &sel_e {
                cnts[e as usize] += 1;
            }
            let mut by_exp: Vec<Vec<(usize, f32)>> = (0..ne)
                .map(|e| {
                    let c = cnts[e] as usize;
                    if c > 0 { Vec::with_capacity(c) } else { Vec::new() }
                })
                .collect();
            for t in 0..n {
                let base = t * k_used;
                for i in 0..k_used {
                    by_exp[sel_e[base + i] as usize].push((t, sel_w[base + i]));
                }
            }
            let mut active: Vec<(u32, Vec<(usize, f32)>)> = by_exp
                .into_iter()
                .enumerate()
                .filter(|(_, v)| !v.is_empty())
                .map(|(e, v)| (e as u32, v))
                .collect();
            active.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));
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

        if self.single_owner(l) && self.tp.as_ref().unwrap().experts[l].is_empty() {
            active.clear();
        }
        let d_ff_exp_full = self.h.ff_exp_len[l];
        let is_pp = self.is_pp_exec();
        let need_mix_ar = !is_pp && self.tp_mixer_sharded_for_n(l, n);
        // Hide NPU `attn_output` behind ~12–16% of routed experts, hide `pending_mix` RDMA (TP only) behind ~16%,
        // then run `hc_write_and_read` and overlap fused NPU `shexp + hot experts` behind the remaining ~67–87% of CPU routed experts!
        let mut hc2_done = false;
        let mut sh_up_npu = false;
        let mut sh_fused_npu = false;
        let mut sh_fused_done = false;
        let mut sh_h_early: Vec<f32> = Vec::new();
        let mut latent_out = if out_pending && active.len() >= 16 && nemo_shexp_overlap() && crate::npu::usable() {
            let prep = self.prepare_moe_experts(lu, &latent_in, &mut active, n);
            let hot_min_m = nemo_npu_hot_min_m();
            let want_hot = nemo_npu_hot_mb() > 0 && nemo_shexp_fuse() && (is_pp || !self.is_hybrid_pp_tp());
            let k_hot_fixed = nemo_npu_hot_k();
            let m_hot_fixed = nemo_npu_hot_m();
            let use_fixed_hot = n >= 512;
            let mut npu_hot_items: Vec<(u32, Vec<(usize, f32)>)> = Vec::new();
            let mut npu_hot_ids_vec: Vec<(i32, i32)> = Vec::new();
            let mut cpu_active: Vec<(u32, Vec<(usize, f32)>)> = Vec::with_capacity(active.len());
            if want_hot {
                let cap_hot = if use_fixed_hot { k_hot_fixed } else { k_hot_fixed.max(32) };
                let min_m = hot_min_m;
                let total_act = active.len();
                for (idx, (e, mut items)) in active.into_iter().enumerate() {
                    let rem_after = total_act - 1 - idx;
                    if items.len() >= min_m
                        && npu_hot_items.len() < cap_hot
                        && (cpu_active.len() + rem_after) >= 16
                        && let Some(ids) = crate::npu::nemo_hot_ids(l, e as usize, items.len())
                    {
                        if use_fixed_hot {
                            // Split oversized hot experts across multiple NPU slots instead of dumping them back onto CPU!
                            while items.len() > m_hot_fixed && npu_hot_items.len() + 1 < cap_hot {
                                let tail = items.split_off(m_hot_fixed);
                                npu_hot_items.push((e, items));
                                npu_hot_ids_vec.push(ids);
                                items = tail;
                            }
                            if items.len() > m_hot_fixed {
                                let tail = items.split_off(m_hot_fixed);
                                cpu_active.push((e, tail));
                            }
                        }
                        if items.len() >= min_m && npu_hot_items.len() < cap_hot {
                            npu_hot_items.push((e, items));
                            npu_hot_ids_vec.push(ids);
                        } else if !items.is_empty() {
                            cpu_active.push((e, items));
                        }
                    } else {
                        cpu_active.push((e, items));
                    }
                }
            } else {
                cpu_active = active;
            }
            let hot_tok_sum: u64 = npu_hot_items.iter().map(|(_, v)| v.len() as u64).sum();
            let cpu_tok_sum: u64 = cpu_active.iter().map(|(_, v)| v.len() as u64).sum();
            MOE_TOTAL_TOKS.fetch_add(hot_tok_sum + cpu_tok_sum, Ordering::Relaxed);
            let mut part_a = Vec::with_capacity(cpu_active.len().div_ceil(6));
            let mut part_b1 = Vec::with_capacity(if !need_mix_ar { 0 } else { cpu_active.len().div_ceil(6) });
            let mut part_b2 = Vec::with_capacity(cpu_active.len());
            if !need_mix_ar {
                for (i, item) in cpu_active.into_iter().enumerate() {
                    if i % 8 == 0 {
                        part_a.push(item);
                    } else {
                        part_b2.push(item);
                    }
                }
            } else {
                for (i, item) in cpu_active.into_iter().enumerate() {
                    match i % 6 {
                        0 => part_a.push(item),
                        1 => part_b1.push(item),
                        _ => part_b2.push(item),
                    }
                }
            }
            let mut lo = vec![0.0f32; n * lat];
            self.run_moe_experts_slice(lu, group, &latent_in, &part_a, n, &prep, &mut lo);
            self.finish_deferred_attn_output(l, is_recr, n, upd)?;
            if need_mix_ar {
                let t_ar = std::time::Instant::now();
                let pending_mix = self.tp.as_mut().unwrap().comm.all_reduce_start(upd)?;
                prof_add(if is_recr { 1 } else { 3 }, t_ar);
                self.run_moe_experts_slice(lu, group, &latent_in, &part_b1, n, &prep, &mut lo);
                let t_arf = std::time::Instant::now();
                self.tp.as_mut().unwrap().comm.all_reduce_finish(pending_mix, upd)?;
                prof_add(if is_recr { 1 } else { 3 }, t_arf);
            }

            let t_hc2 = std::time::Instant::now();
            let ffn_norm = self.layers[l].ffn_norm.as_ref().unwrap();
            hc_write_and_read(
                streams,
                &self.layers[l].hc_attn_mix,
                &self.layers[l].hc_attn_write,
                upd,
                &self.layers[l].hc_ffn_read,
                ffn_norm,
                self.h.rms_eps,
                dm,
                n,
                cur,
            );
            hc2_done = true;
            prof_add(0, t_hc2);

            let t_shu = std::time::Instant::now();
            let (t_su_r, t_sd_r);
            let m_su = if let Some(ref om) = self.dense_cache[l].ffn_up_shexp {
                om.as_mat()
            } else {
                t_su_r = self.w.layer(lu, "ffn_up_shexp.weight")?;
                Mat::of(&t_su_r)
            };
            let m_sd = if let Some(ref om) = self.dense_cache[l].ffn_down_shexp {
                om.as_mat()
            } else {
                t_sd_r = self.w.layer(lu, "ffn_down_shexp.weight")?;
                Mat::of(&t_sd_r)
            };
            let mut hot_out_buf: Vec<f32> = Vec::new();
            let mut hot_in_buf: Vec<f32> = Vec::new();
            let mut hot_offs: Vec<usize> = Vec::new();
            if nemo_shexp_fuse() {
                // Bucket padded slot count to multiples of 4 (<= k_hot_fixed) so gallocr caches at most ~5 shapes with minimal dummy waste!
                let k_pad = if use_fixed_hot && !npu_hot_items.is_empty() {
                    npu_hot_items.len().next_multiple_of(4).min(k_hot_fixed).max(npu_hot_items.len())
                } else {
                    npu_hot_items.len()
                };
                let mut hot_specs: Vec<(i32, i32, *const f32, usize, usize, *mut f32)> = Vec::with_capacity(k_pad);
                if !npu_hot_items.is_empty() {
                    if use_fixed_hot {
                        let total_m = k_pad * m_hot_fixed;
                        hot_in_buf.resize(total_m * lat, 0.0);
                        hot_out_buf.resize(total_m * lat, 0.0);
                        for (hi, ((_, items), &(uid, did))) in npu_hot_items.iter().zip(&npu_hot_ids_vec).enumerate() {
                            let off_m = hi * m_hot_fixed;
                            hot_offs.push(off_m * lat);
                            for (j, &(tok, _)) in items.iter().enumerate() {
                                hot_in_buf[(off_m + j) * lat..(off_m + j + 1) * lat]
                                    .copy_from_slice(&latent_in[tok * lat..(tok + 1) * lat]);
                            }
                            let xp = unsafe { hot_in_buf.as_ptr().add(off_m * lat) };
                            let yp = unsafe { hot_out_buf.as_mut_ptr().add(off_m * lat) };
                            hot_specs.push((uid, did, xp, lat, m_hot_fixed, yp));
                        }
                        let &(duid, ddid) = &npu_hot_ids_vec[0];
                        for hi in npu_hot_items.len()..k_pad {
                            let off_m = hi * m_hot_fixed;
                            let xp = unsafe { hot_in_buf.as_ptr().add(off_m * lat) };
                            let yp = unsafe { hot_out_buf.as_mut_ptr().add(off_m * lat) };
                            hot_specs.push((duid, ddid, xp, lat, m_hot_fixed, yp));
                        }
                    } else {
                        let total_m: usize = npu_hot_items.iter().map(|(_, it)| it.len()).sum();
                        hot_in_buf.resize(total_m * lat, 0.0);
                        hot_out_buf.resize(total_m * lat, 0.0);
                        let mut off_m = 0usize;
                        for ((_, items), &(uid, did)) in npu_hot_items.iter().zip(&npu_hot_ids_vec) {
                            let m = items.len();
                            hot_offs.push(off_m * lat);
                            for (j, &(tok, _)) in items.iter().enumerate() {
                                hot_in_buf[(off_m + j) * lat..(off_m + j + 1) * lat]
                                    .copy_from_slice(&latent_in[tok * lat..(tok + 1) * lat]);
                            }
                            let xp = unsafe { hot_in_buf.as_ptr().add(off_m * lat) };
                            let yp = unsafe { hot_out_buf.as_mut_ptr().add(off_m * lat) };
                            hot_specs.push((uid, did, xp, lat, m, yp));
                            off_m += m;
                        }
                    }
                }
                // SAFETY: `cur`, `upd`, `hot_in_buf`, and `hot_out_buf` stay valid & untouched until `npu::finish()`.
                sh_fused_npu = unsafe {
                    crate::npu::apply_begin_ffn2_multi(
                        Some((m_su, m_sd, cur.as_ptr(), n, upd.as_mut_ptr())),
                        &hot_specs,
                    )
                };
            }
            if !sh_fused_npu {
                if !npu_hot_items.is_empty() {
                    part_b2.append(&mut npu_hot_items);
                }
                sh_h_early.resize(n * d_ff_exp_full, 0.0);
                // SAFETY: `sh_h_early` and `cur` remain live and untouched until `npu::finish()` below.
                sh_up_npu = unsafe { crate::npu::apply_begin(&mut [(m_su, &mut sh_h_early)], cur, n) };
            }
            prof_add(6, t_shu);

            self.run_moe_experts_slice(lu, group, &latent_in, &part_b2, n, &prep, &mut lo);
            if sh_fused_npu && !npu_hot_items.is_empty() {
                let t_hf = std::time::Instant::now();
                let ok = crate::npu::finish();
                sh_fused_npu = false;
                if ok {
                    sh_fused_done = true;
                    NPU_HOT_TOKS.fetch_add(hot_tok_sum, Ordering::Relaxed);
                    for (hi, (_, items)) in npu_hot_items.iter().enumerate() {
                        let base = hot_offs[hi];
                        for (j, &(tok, wt)) in items.iter().enumerate() {
                            let src = &hot_out_buf[base + j * lat..base + (j + 1) * lat];
                            let dst = &mut lo[tok * lat..(tok + 1) * lat];
                            for c in 0..lat {
                                dst[c] += wt * src[c];
                            }
                        }
                    }
                } else {
                    self.run_moe_experts_slice(lu, group, &latent_in, &npu_hot_items, n, &prep, &mut lo);
                }
                prof_add(7, t_hf);
            }
            self.maybe_promote_experts(lu, &part_a, n);
            self.maybe_promote_experts(lu, &part_b1, n);
            self.maybe_promote_experts(lu, &part_b2, n);
            if !npu_hot_items.is_empty() {
                self.maybe_promote_experts(lu, &npu_hot_items, n);
            }
            lo
        } else if out_pending && active.len() >= 16 {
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
            let pending_mix = if need_mix_ar {
                let t_ar = std::time::Instant::now();
                let p = self.tp.as_mut().unwrap().comm.all_reduce_start(upd)?;
                prof_add(if is_recr { 1 } else { 3 }, t_ar);
                Some(p)
            } else {
                None
            };
            self.run_moe_experts_slice(lu, group, &latent_in, &part_b, n, &prep, &mut lo);
            self.maybe_promote_experts(lu, &part_a, n);
            self.maybe_promote_experts(lu, &part_b, n);
            if let Some(p) = pending_mix {
                let t_arf = std::time::Instant::now();
                self.tp.as_mut().unwrap().comm.all_reduce_finish(p, upd)?;
                prof_add(if is_recr { 1 } else { 3 }, t_arf);
            }
            lo
        } else {
            if out_pending {
                self.finish_deferred_attn_output(l, is_recr, n, upd)?;
            }
            let pending_mix = if need_mix_ar {
                let t_ar = std::time::Instant::now();
                let p = self.tp.as_mut().unwrap().comm.all_reduce_start(upd)?;
                prof_add(if is_recr { 1 } else { 3 }, t_ar);
                Some(p)
            } else {
                None
            };
            let lo = self.run_moe_experts_only(lu, group, &latent_in, active, n)?;
            if let Some(p) = pending_mix {
                let t_arf = std::time::Instant::now();
                self.tp.as_mut().unwrap().comm.all_reduce_finish(p, upd)?;
                prof_add(if is_recr { 1 } else { 3 }, t_arf);
            }
            lo
        };

        // Immediately kick off the 1.5 MiB `latent_out` all-reduce asynchronously behind hc_write/hc_read + shared expert (TP only)!
        let pending_lat = if !is_pp {
            let t_lat_s = std::time::Instant::now();
            let p = self.tp.as_mut().unwrap().comm.all_reduce_start(&latent_out)?;
            prof_add(6, t_lat_s);
            Some(p)
        } else {
            None
        };

        if !hc2_done {
            let t_hc2 = std::time::Instant::now();
            let ffn_norm = self.layers[l].ffn_norm.as_ref().unwrap();
            hc_write_and_read(
                streams,
                &self.layers[l].hc_attn_mix,
                &self.layers[l].hc_attn_write,
                upd,
                &self.layers[l].hc_ffn_read,
                ffn_norm,
                self.h.rms_eps,
                dm,
                n,
                cur,
            );
            prof_add(0, t_hc2);
        }

        let t_sh = std::time::Instant::now();
        TL_MOE_SCRATCH.with(|cell| -> Result<()> {
            let mut sc = cell.borrow_mut();
            let fused_ok = if sh_fused_done {
                true
            } else if sh_fused_npu {
                crate::npu::finish()
            } else {
                false
            };
            if fused_ok {
                ensure_f32(&mut sc.routed_up, n * dm);
                let routed_up = &mut sc.routed_up[..n * dm];
                if let Some(p) = pending_lat {
                    self.tp.as_mut().unwrap().comm.all_reduce_finish(p, &mut latent_out)?;
                }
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
                if let Some(ref om) = self.dense_cache[l].ffn_latent_up {
                    mm_group(&mut [(om.as_mat(), routed_up)], &latent_out, lat, n);
                } else {
                    let t_lup = self.w.layer(lu, "ffn_latent_up.weight")?;
                    mm_group(&mut [(Mat::of(&t_lup), routed_up)], &latent_out, lat, n);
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
                return Ok(());
            }
            if !sh_up_npu {
                ensure_f32(&mut sc.sh_h, n * d_ff_exp_full);
            }
            ensure_f32(&mut sc.routed_up, n * dm);
            let MoeScratch { sh_h: sc_sh_h, routed_up, .. } = &mut *sc;
            let sh_h: &mut [f32] = if sh_up_npu {
                &mut sh_h_early[..n * d_ff_exp_full]
            } else {
                &mut sc_sh_h[..n * d_ff_exp_full]
            };
            let routed_up = &mut routed_up[..n * dm];

            let sh_up_ok = if sh_up_npu { crate::npu::finish() } else { false };
            #[cfg(feature = "hip")]
            let sh_hip_fused = if !sh_up_ok
                && pending_lat.is_none()
                && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                && kernels::hip::hip_dense_enabled()
                && kernels::hip::hip_dense_fast_enabled()
            {
                let (tu_r, td_r, tl_r);
                let tu = if let Some(ref om) = self.dense_cache[l].ffn_up_shexp {
                    om.as_mat()
                } else {
                    tu_r = self.w.layer(lu, "ffn_up_shexp.weight")?;
                    Mat::of(&tu_r)
                };
                let td = if let Some(ref om) = self.dense_cache[l].ffn_down_shexp {
                    om.as_mat()
                } else {
                    td_r = self.w.layer(lu, "ffn_down_shexp.weight")?;
                    Mat::of(&td_r)
                };
                let tl = if let Some(ref om) = self.dense_cache[l].ffn_latent_up {
                    om.as_mat()
                } else {
                    tl_r = self.w.layer(lu, "ffn_latent_up.weight")?;
                    Mat::of(&tl_r)
                };
                let up_ok = (tu.ty == 8 && dm.is_multiple_of(32)) || (tu.ty == 14 && dm.is_multiple_of(256));
                let dn_ok_ty =
                    (td.ty == 8 && d_ff_exp_full.is_multiple_of(32)) || (td.ty == 14 && d_ff_exp_full.is_multiple_of(256));
                let lup_ok_ty = (tl.ty == 8 && lat.is_multiple_of(32)) || (tl.ty == 14 && lat.is_multiple_of(256));
                if kernels::hip::hip_moe_sh_fuse_enabled() && up_ok && dn_ok_ty && lup_ok_ty {
                    if let Err(err) = kernels::hip::hip_dense_moe_shared_and_up(
                        cur,
                        &latent_out,
                        &r_norm,
                        n,
                        dm,
                        lat,
                        d_ff_exp_full,
                        tu.ty,
                        tu.data,
                        td.ty,
                        td.data,
                        tl.ty,
                        tl.data,
                        self.h.relu_clamp,
                        self.h.rms_eps,
                        upd,
                    ) {
                        panic!("HIP fused moe_shared_and_up failed: {err}");
                    }
                    prof_add(6, t_sh);
                    return Ok(());
                } else if up_ok && dn_ok_ty {
                    if let Err(err) = kernels::hip::hip_dense_ffn_relu2(
                        cur,
                        n,
                        dm,
                        tu.ty,
                        tu.data,
                        d_ff_exp_full,
                        td.ty,
                        td.data,
                        dm,
                        self.h.relu_clamp,
                        upd,
                    ) {
                        panic!("HIP shared expert ffn_relu2 failed: {err}");
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            };
            #[cfg(not(feature = "hip"))]
            let sh_hip_fused = false;

            let sharded_shexp = !sh_up_ok
                && !sh_hip_fused
                && !is_pp
                && n < nemo_npu_min_n()
                && self
                    .tp
                    .as_ref()
                    .is_some_and(|t| l < t.layers.len() && t.layers[l].ffn_up_shexp.is_some() && t.layers[l].ffn_down_shexp.is_some());

            if sharded_shexp {
                let half_sh = d_ff_exp_full / 2;
                let sh_sub = &mut sh_h[..n * half_sh];
                {
                    let tl = &self.tp.as_ref().unwrap().layers[l];
                    let su = tl.ffn_up_shexp.as_ref().unwrap().as_mat();
                    let sd = tl.ffn_down_shexp.as_ref().unwrap().as_mat();
                    mm_group_cpu(&mut [(su, sh_sub)], cur, dm, n);
                    clamped_relu2_inplace(sh_sub, self.h.relu_clamp);
                    mm_group_cpu(&mut [(sd, upd)], sh_sub, half_sh, n);
                }
                if let Some(p) = pending_lat {
                    self.tp.as_mut().unwrap().comm.all_reduce_finish(p, &mut latent_out)?;
                }
                // Overlap sharded shared-expert all-reduce behind rms_norm + ffn_latent_up!
                let pending_sh = self.tp.as_mut().unwrap().comm.all_reduce_start(upd)?;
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
                if let Some(ref om) = self.dense_cache[l].ffn_latent_up {
                    mm_group_cpu(&mut [(om.as_mat(), routed_up)], &latent_out, lat, n);
                } else {
                    let t_lup = self.w.layer(lu, "ffn_latent_up.weight")?;
                    mm_group_cpu(&mut [(Mat::of(&t_lup), routed_up)], &latent_out, lat, n);
                }
                self.tp.as_mut().unwrap().comm.all_reduce_finish(pending_sh, upd)?;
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
                return Ok(());
            }

            let dn_npu = if sh_hip_fused {
                false
            } else {
                if !sh_up_ok {
                    // Shared expert up (overlapped with in-flight `pending_lat` RDMA + NPU/CPU split!)
                    if let Some(ref om) = self.dense_cache[l].ffn_up_shexp {
                        mm_group(&mut [(om.as_mat(), sh_h)], cur, dm, n);
                    } else {
                        let t_su = self.w.layer(lu, "ffn_up_shexp.weight")?;
                        mm_group(&mut [(Mat::of(&t_su), sh_h)], cur, dm, n);
                    }
                }
                clamped_relu2_inplace(sh_h, self.h.relu_clamp);

                // Launch `ffn_down_shexp` asynchronously on NPU while finishing `pending_lat` + `rms_norm` + CPU `ffn_latent_up`!
                if let Some(ref om) = self.dense_cache[l].ffn_down_shexp {
                    // SAFETY: `sh_h` and `upd` stay alive until `npu::finish()` below.
                    unsafe { crate::npu::apply_begin(&mut [(om.as_mat(), upd)], sh_h, n) }
                } else {
                    let t_sd = self.w.layer(lu, "ffn_down_shexp.weight")?;
                    unsafe { crate::npu::apply_begin(&mut [(Mat::of(&t_sd), upd)], sh_h, n) }
                }
            };

            if let Some(p) = pending_lat {
                self.tp.as_mut().unwrap().comm.all_reduce_finish(p, &mut latent_out)?;
            }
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
            let dn_ok = if sh_hip_fused { true } else if dn_npu { crate::npu::finish() } else { false };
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

            let npu_overlap = n >= nemo_npu_min_n() && crate::npu::usable();
            let verifying = self.gdp[l].as_ref().is_some_and(|s| s.verifying);
            let use_pipe = npu_overlap
                && !verifying
                && n >= 128
                && crate::switches::get("TORC_NPU_PIPE").is_none_or(|v| v != "0");

            let (tq_r, tk_r, tv_r, tg_r);
            let (mut tbeta_r, mut talpha_r) = (None, None);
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
                let mq = if let Some(ref om) = dc.attn_q { om.as_mat() } else { tq_r = self.w.layer(lu, "attn_q.weight")?; Mat::of(&tq_r) };
                let mk = if let Some(ref om) = dc.attn_k { om.as_mat() } else { tk_r = self.w.layer(lu, "attn_k.weight")?; Mat::of(&tk_r) };
                let mv = if let Some(ref om) = dc.attn_v { om.as_mat() } else { tv_r = self.w.layer(lu, "attn_v.weight")?; Mat::of(&tv_r) };
                let mg = if let Some(ref om) = dc.attn_gate { om.as_mat() } else { tg_r = self.w.layer(lu, "attn_gate.weight")?; Mat::of(&tg_r) };
                tbeta_r = Some(self.w.layer(lu, "ssm_beta.weight")?);
                talpha_r = Some(self.w.layer(lu, "ssm_alpha.weight")?);
                let tb = tbeta_r.as_ref().unwrap();
                let ta = talpha_r.as_ref().unwrap();
                let ok = tb.t.ty != 0 && ta.t.ty != 0;
                (mq, mk, mv, mg, Mat::of(tb), Mat::of(ta), ok)
            };

            let mut gate_pending = false;
            let mut moe_pending = false;
            let mut s1_moe_done = false;
            let ssm_norm_vec;
            let ssm_norm: &[f32];
            let q_scale = 1.0f32 / (d as f32).sqrt();

            #[cfg(feature = "hip")]
            let gpu_verify_active = self.gdp[l].as_ref().is_some_and(|g| g.hip_verify_active);
            #[cfg(feature = "hip")]
            if kernels::hip::hip_gdp_enabled()
                && kernels::hip::hip_dense_enabled()
                && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                && !use_pipe
                && !defer_out_finish
                && d == 128
                && v == 64
                && r == 3
                && (ng == 24 || ng == 12)
                && has_npu_ba
            {
                let is_hip_proj = |ty: u32, cols: usize| -> bool {
                    (ty == 8 && cols.is_multiple_of(32))
                        || (ty == 14 && cols.is_multiple_of(256))
                        || (ty == 40 && cols.is_multiple_of(128))
                };
                if verifying && !gpu_verify_active {
                    kernels::hip::record_fallback("gdp_single_verifying_cpu");
                } else if ![mq.ty, mk.ty, mv.ty, mg.ty, mb.ty, ma.ty].iter().all(|&ty| is_hip_proj(ty, dm)) {
                    kernels::hip::record_fallback("gdp_single_unsupported_in_ty");
                } else {
                    let to_r_hip;
                    let to_hip = if sharded {
                        self.tp.as_ref().unwrap().layers[l].attn_output.as_ref().unwrap().as_mat()
                    } else if let Some(ref om) = self.dense_cache[l].attn_output {
                        om.as_mat()
                    } else {
                        to_r_hip = self.w.layer(lu, "attn_output.weight")?;
                        Mat::of(&to_r_hip)
                    };
                    if is_hip_proj(to_hip.ty, d_g) {
                        let t0 = std::time::Instant::now();
                        if self.hip_gdp_weights[l].is_none() {
                            let MixerWeights::Gdp { conv1d, a, dt_bias, ssm_norm: sn } = &self.layers[l].mixer else { unreachable!() };
                            match kernels::hip::HipGdpWeights::new(ng, conv1d, a, dt_bias, sn) {
                                Ok(w) => self.hip_gdp_weights[l] = Some(w),
                                Err(e) => return err(format!("hip gdp weights alloc failed: {e}")),
                            }
                        }
                        let wg = self.hip_gdp_weights[l].as_ref().unwrap();
                        let state = self.gdp[l].as_mut().expect("GDP state");
                        if state.hip_state.is_none() {
                            match kernels::hip::HipGdpState::new(ng) {
                                Ok(hs) => state.hip_state = Some(hs),
                                Err(e) => return err(format!("hip gdp state alloc failed: {e}")),
                            }
                        }
                        if state.gpu_stale {
                            let hs = state.hip_state.as_ref().unwrap();
                            if let Err(e) = hs.upload(&state.conv, &state.ssm) {
                                return err(format!("hip gdp state upload failed: {e}"));
                            }
                            state.gpu_stale = false;
                        }
                        if gpu_verify_active {
                            state.hip_verify_x.clear();
                            state.hip_verify_x.extend_from_slice(&x[..n * dm]);
                            state.log_n = n;
                        }
                        let hs = state.hip_state.as_ref().unwrap();
                        let in_mats: [(u32, &[u8], usize); 6] = [
                            (mq.ty, mq.data, mq.rows),
                            (mk.ty, mk.data, mk.rows),
                            (mv.ty, mv.data, mv.rows),
                            (mg.ty, mg.data, mg.rows),
                            (mb.ty, mb.data, mb.rows),
                            (ma.ty, ma.data, ma.rows),
                        ];
                        if let Err(e) = kernels::hip::hip_dense_gdp_layer(
                            x,
                            n,
                            dm,
                            &in_mats,
                            hs,
                            wg,
                            ng,
                            self.h.ssm_decay_min,
                            self.h.rms_eps,
                            to_hip.ty,
                            to_hip.data,
                            to_hip.rows,
                            out,
                        ) {
                            state.gpu_ahead = false;
                            state.gpu_stale = true;
                            return err(format!("hip gdp fused layer failed: {e}"));
                        }
                        state.gpu_ahead = true;
                        state.gpu_stale = false;
                        prof_add(1, t0);
                        return Ok((false, false));
                    } else {
                        kernels::hip::record_fallback("gdp_single_unsupported_out_ty");
                    }
                }
            }

            if use_pipe && has_npu_ba {
                let m = n / 2;
                let nm = n - m;
                let br = ng * r;
                let t0 = std::time::Instant::now();
                let mut a_ok = false;
                if nemo_gdp_s1_overlap()
                    && let Some((shortcut, ref mut r_logits, ref mut latent_in)) = moe_overlap
                {
                    let t_gate = self.w.layer(lu, "ffn_gate_inp.weight")?;
                    if t_gate.t.ty != 0 {
                        let t_ldown_r;
                        let m_ldown = if let Some(ref om) = self.dense_cache[l].ffn_latent_down {
                            om.as_mat()
                        } else {
                            t_ldown_r = self.w.layer(lu, "ffn_latent_down.weight")?;
                            Mat::of(&t_ldown_r)
                        };
                        // SAFETY: Half-Block A output slices stay live & untouched until `npu::finish()` right below.
                        let a_pending = unsafe {
                            crate::npu::apply_begin(
                                &mut [
                                    (mq, &mut q_buf[..m * d_q]),
                                    (mk, &mut k_buf[..m * d_k]),
                                    (mv, &mut v_buf[..m * d_v]),
                                    (mb, &mut beta[..m * br]),
                                    (ma, &mut g_val[..m * ng]),
                                ],
                                &x[..m * dm],
                                m,
                            )
                        };
                        if a_pending {
                            let tm = std::time::Instant::now();
                            mm_group_cpu(
                                &mut [(Mat::of(&t_gate), &mut r_logits[..]), (m_ldown, &mut latent_in[..])],
                                shortcut,
                                dm,
                                n,
                            );
                            prof_add(6, tm);
                            s1_moe_done = true;
                            a_ok = crate::npu::finish();
                        }
                    }
                }
                if !a_ok {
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
                }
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

                // Stage 3: Full `[attn_gate]` (+ optional MoE router/ldown if not done in Stage 1) on NPU || Half-Block B pack+conv1d+rec on CPU!
                if !s1_moe_done
                    && let Some((shortcut, ref mut r_logits, ref mut latent_in)) = moe_overlap
                {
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
                #[cfg(feature = "hip")]
                state.ensure_host_current()?;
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
                #[cfg(feature = "hip")]
                {
                    state.gpu_stale = true;
                    state.gpu_ahead = false;
                }
                prof_add(2, t1);
            }

            let mut moe_done = s1_moe_done;
            if gate_pending {
                let t_fin = std::time::Instant::now();
                let ok = crate::npu::finish();
                prof_add(1, t_fin);
                if ok {
                    moe_done = moe_done || moe_pending;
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
                    rms_norm_inplace(
                        &mut ro[hi * v..(hi + 1) * v],
                        &ssm_norm_vec[hi * v..(hi + 1) * v],
                        eps,
                    );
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
            let out_pending = if defer_out_finish && n >= nemo_npu_min_n() && crate::npu::usable() {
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
        if self.tp_mixer_sharded_for_n(l, n) {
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
        let use_tp_mqa = self.tp_mixer_sharded_for_n(l, n);
        let res = self.run_mqa_impl(lu, x, pos0, n, &iqn, &iqnb, &ikn, &iknb, &mut mqa, out, use_tp_mqa, true, moe_overlap, defer_out_finish);
        self.mqa[l] = Some(mqa);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn run_mqa_impl(
        &mut self,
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
        allow_idx_shard: bool,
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
            let MqaScratch { q, k, v, ik, iw, att, x_ln, iq, sel_rows, sel_nv, sel_dirty, sel_set_pos } = &mut *sc;
            let q = &mut q[..n * qd];
            let k = &mut k[..n * hd];
            let v = &mut v[..n * hd];
            let ik = &mut ik[..n * idim];
            let att = &mut att[..n * qd];

            let fuse_ip = {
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
                if !fuse_ik {
                    mm_any(&t_ik, x, ik, n);
                }
                fuse_ip
            };

            let t1 = std::time::Instant::now();
            // Write KV cache (NoPE — no rotary embedding) + quantize Lightning Indexer keys in parallel when `n >= 16`.
            if n >= 16 && mqa.kv.fmt() == crate::layers::attn::KvFmt::I8 && !mqa.kv.ring {
                let p0 = pos0 as usize;
                mqa.kv.gpu_lo = mqa.kv.gpu_lo.min(p0);
                mqa.kv.q8.hi = mqa.kv.q8.hi.min(p0);
                let k_src = &*k;
                let v_src = &*v;
                let ik_ref = &*ik;
                let kv_k_dst = SyncPtr::new(&mut mqa.kv.k);
                let kv_v_dst = SyncPtr::new(&mut mqa.kv.v);
                let kv_ks_dst = SyncPtr::new(&mut mqa.kv.k_scale);
                let kv_vs_dst = SyncPtr::new(&mut mqa.kv.v_scale);
                let ik_dst = SyncPtr::new(&mut mqa.idx_k);
                let iks_dst = SyncPtr::new(&mut mqa.idx_ks);
                let ln_eps = self.h.ln_eps;
                each(n, &|t| {
                    let pos = p0 + t;
                    // SAFETY: each token `t` owns disjoint `pos * hd .. (pos + 1) * hd` and `pos * idim .. (pos + 1) * idim`.
                    unsafe {
                        *kv_ks_dst.at(pos) = quant8(&k_src[t * hd..(t + 1) * hd], kv_k_dst.slice(pos * hd, hd));
                        *kv_vs_dst.at(pos) = quant8(&v_src[t * hd..(t + 1) * hd], kv_v_dst.slice(pos * hd, hd));
                    }
                    let mut ik_n = [0.0f32; 256];
                    let sl = &mut ik_n[..idim];
                    layer_norm(sl, &ik_ref[t * idim..(t + 1) * idim], idx_k_norm, idx_k_norm_b, ln_eps);
                    let sc = quant8(sl, unsafe { ik_dst.slice(pos * idim, idim) });
                    unsafe { *iks_dst.at(pos) = sc };
                });
            } else {
                for t in 0..n {
                    mqa.kv.put_row(0, pos0 as usize + t, hd, &k[t * hd..(t + 1) * hd], &v[t * hd..(t + 1) * hd]);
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
            }

            let fa = if use_tp_mqa { &self.fattn } else { &self.fattn_full };
            let kv_s = mqa.kv_start.min(max_pos);
            #[cfg(feature = "hip")]
            let hip_mqa_m = kernels::hip::hip_mqa_mode();
            #[cfg(feature = "hip")]
            let use_hip_mqa = hip_mqa_m > 0
                && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                && hd == 256
                && nh <= 16
                && inh == 4
                && idim == 128
                && mqa.kv.fmt() == crate::layers::attn::KvFmt::I8
                && !mqa.kv.ring
                && (hip_mqa_m >= 2 || n >= 4 || max_pos.saturating_sub(kv_s) >= kernels::hip::hip_mqa_min_avail());
            #[cfg(not(feature = "hip"))]
            let use_hip_mqa = false;
            let mut moe_pending = false;
            if max_pos.saturating_sub(kv_s) <= top_k {
                // Start async MoE `[ffn_gate_inp, ffn_latent_down]` on NPU while CPU runs dense causal MQA!
                if n >= nemo_npu_min_n()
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
                let mut ran_hip_dense = false;
                #[cfg(feature = "hip")]
                if use_hip_mqa {
                    mqa.kv.gpu_lo = mqa.kv.gpu_lo.min(pos0 as usize);
                    let sync_lo = mqa.kv.gpu_lo;
                    if mqa.hip_cache.is_none() {
                        match kernels::hip::HipMqaCache::new(mqa.kv.cap) {
                            Ok(c) => mqa.hip_cache = Some(c),
                            Err(e) => return err(format!("hip mqa cache alloc failed: {e}")),
                        }
                    }
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    match kernels::hip::hip_mqa_forward(
                        mqa.hip_cache.as_ref().unwrap(),
                        &mqa.kv.k, &mqa.kv.v, &mqa.kv.k_scale, &mqa.kv.v_scale,
                        &mqa.idx_k, &mqa.idx_ks,
                        sync_lo, max_pos,
                        q, &[], &[],
                        pos0 as usize, n, nh, kv_s, top_k, scale,
                        att,
                    ) {
                        Ok(()) => {
                            mqa.kv.gpu_lo = max_pos;
                            ran_hip_dense = true;
                        }
                        Err(e) => {
                            mqa.kv.gpu_lo = 0;
                            return err(format!("hip mqa dense failed: {e}"));
                        }
                    }
                }
                if !ran_hip_dense && kv_s == 0 {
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
                } else if !ran_hip_dense {
                    let stride = max_pos;
                    let need_sel = n * stride;
                    if sel_rows.len() < need_sel {
                        sel_rows.resize(need_sel, 0);
                    }
                    for &idx in sel_dirty.iter() {
                        if idx < sel_rows.len() {
                            sel_rows[idx] = 0;
                        }
                    }
                    sel_dirty.clear();
                    sel_nv.resize(n, u32::MAX);
                    for t in 0..n {
                        let av = pos0 as usize + t + 1;
                        for p in kv_s..av {
                            let idx = t * stride + p;
                            sel_rows[idx] = 1;
                            sel_dirty.push(idx);
                        }
                        sel_nv[t] = av as u32;
                    }
                    let sel = Sel { rows: &sel_rows[..need_sel], nv: sel_nv, stride, kp: 1 };
                    fa.run_block(&mqa.kv, q, qd, n, pos0, att, Some(&sel));
                    for &idx in sel_dirty.iter() {
                        sel_rows[idx] = 0;
                    }
                    sel_dirty.clear();
                }
            } else {
                // Lightning Indexer: select top_k causal positions per token
                let tp_rank_opt = (allow_idx_shard && !self.is_pp_exec() && n >= 64 && nemo_idx_shard())
                    .then(|| self.tp.as_ref().map(|tp| tp.comm.cfg.rank))
                    .flatten();
                let n_mid = n / 2;
                let (my_t0, my_t1) = match tp_rank_opt {
                    Some(0) => (0, n_mid),
                    Some(_) => (n_mid, n),
                    None => (0, n),
                };
                let my_n = my_t1 - my_t0;
                let x_ln = &mut x_ln[..n * dm];
                let iq = &mut iq[..n * inh * idim];
                let iw = &mut iw[..n * inh];
                let xlp = SyncPtr::new(x_ln);
                let ln_eps = self.h.ln_eps;
                each(my_n, &|li| {
                    let t = my_t0 + li;
                    // SAFETY: disjoint `[t*dm..(t+1)*dm]`
                    let dst = unsafe { xlp.slice(t * dm, dm) };
                    layer_norm(dst, &x[t * dm..(t + 1) * dm], idx_q_norm, idx_q_norm_b, ln_eps);
                });
                {
                    let t_iq = self.w.layer(lu, "indexer.attn_q_b.weight")?;
                    if my_n > 0 {
                        let x_ln_sub = &x_ln[my_t0 * dm..my_t1 * dm];
                        let iq_sub = &mut iq[my_t0 * inh * idim..my_t1 * inh * idim];
                        if t_iq.t.ty != 0 {
                            mm_group(&mut [(Mat::of(&t_iq), iq_sub)], x_ln_sub, dm, my_n);
                        } else {
                            mm_any(&t_iq, x_ln_sub, iq_sub, my_n);
                        }
                    }
                    if !fuse_ip {
                        let t_ip = self.w.layer(lu, "indexer.proj.weight")?;
                        mm_any(&t_ip, x, iw, n);
                    }
                }
                let w_scale = 1.0f32 / ((idim * inh) as f32).sqrt();
                for v_w in iw.iter_mut() {
                    *v_w *= w_scale;
                }
                // Now launch async MoE `[ffn_gate_inp, ffn_latent_down]` on NPU while CPU scores Lightning Indexer + runs Flash MQA!
                if n >= nemo_npu_min_n()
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
                let mut ran_hip_sparse = false;
                #[cfg(feature = "hip")]
                if use_hip_mqa && tp_rank_opt.is_none() {
                    mqa.kv.gpu_lo = mqa.kv.gpu_lo.min(pos0 as usize);
                    let sync_lo = mqa.kv.gpu_lo;
                    let mut qi8 = vec![0i8; n * inh * idim];
                    let mut qwt = vec![0.0f32; n * inh];
                    let iq_ro = &*iq;
                    let iw_ro = &*iw;
                    if n >= 16 {
                        let qi8_p = SyncPtr::new(&mut qi8);
                        let qwt_p = SyncPtr::new(&mut qwt);
                        each(n, &|t| {
                            for hi in 0..inh {
                                // SAFETY: disjoint token rows `t`.
                                unsafe {
                                    let dst = qi8_p.slice((t * inh + hi) * idim, idim);
                                    let qs = quant8(&iq_ro[(t * inh + hi) * idim..(t * inh + hi + 1) * idim], dst);
                                    *qwt_p.at(t * inh + hi) = qs * iw_ro[t * inh + hi];
                                }
                            }
                        });
                    } else {
                        for t in 0..n {
                            for hi in 0..inh {
                                let qs = quant8(
                                    &iq_ro[(t * inh + hi) * idim..(t * inh + hi + 1) * idim],
                                    &mut qi8[(t * inh + hi) * idim..(t * inh + hi + 1) * idim],
                                );
                                qwt[t * inh + hi] = qs * iw_ro[t * inh + hi];
                            }
                        }
                    }
                    if mqa.hip_cache.is_none() {
                        match kernels::hip::HipMqaCache::new(mqa.kv.cap) {
                            Ok(c) => mqa.hip_cache = Some(c),
                            Err(e) => return err(format!("hip mqa cache alloc failed: {e}")),
                        }
                    }
                    let scale = 1.0f32 / (hd as f32).sqrt();
                    match kernels::hip::hip_mqa_forward(
                        mqa.hip_cache.as_ref().unwrap(),
                        &mqa.kv.k, &mqa.kv.v, &mqa.kv.k_scale, &mqa.kv.v_scale,
                        &mqa.idx_k, &mqa.idx_ks,
                        sync_lo, max_pos,
                        q, &qi8, &qwt,
                        pos0 as usize, n, nh, kv_s, top_k, scale,
                        att,
                    ) {
                        Ok(()) => {
                            mqa.kv.gpu_lo = max_pos;
                            ran_hip_sparse = true;
                        }
                        Err(e) => {
                            mqa.kv.gpu_lo = 0;
                            return err(format!("hip mqa sparse failed: {e}"));
                        }
                    }
                }
                if !ran_hip_sparse {
                let stride = max_pos;
                #[cfg(target_arch = "aarch64")]
                let fast_idx = inh == 4 && idim == 128 && std::arch::is_aarch64_feature_detected!("dotprod");
                #[cfg(target_arch = "aarch64")]
                let can_flat_mqa = fast_idx
                    && n > 8
                    && kv_s == 0
                    && tp_rank_opt.is_none()
                    && nemo_flat_mqa()
                    && mqa.kv.fmt() == crate::layers::attn::KvFmt::I8
                    && !mqa.kv.ring
                    && hd.is_multiple_of(16)
                    && !crate::switches::on("TORC_GPU");
                #[cfg(not(target_arch = "aarch64"))]
                let can_flat_mqa = false;

                let need_sel = if can_flat_mqa { 0 } else { n * stride };
                if !can_flat_mqa {
                    let old_len = sel_rows.len();
                    let grew = sel_rows.capacity() < need_sel;
                    if old_len < need_sel {
                        sel_rows.resize(need_sel, 0);
                    }
                    if !sel_dirty.is_empty() {
                        if sel_dirty.len() <= need_sel / 8 {
                            for &idx in sel_dirty.iter() {
                                if idx < sel_rows.len() {
                                    sel_rows[idx] = 0;
                                }
                            }
                        } else {
                            let clr = old_len.min(sel_rows.len());
                            sel_rows[..clr].fill(0);
                        }
                        sel_dirty.clear();
                    }
                    if grew {
                        advise_hugepage(sel_rows);
                    }
                }
                if sel_set_pos.len() < n * top_k {
                    sel_set_pos.resize(n * top_k, 0);
                }
                let mut used_set_pos = false;
                let mut ran_flat_mqa = false;
                sel_nv.resize(n, u32::MAX);
                sel_nv.fill(u32::MAX);
                let idx_k = &mqa.idx_k;
                let idx_ks = &mqa.idx_ks;
                let iq_ref = &*iq;
                let iw_ref = &*iw;

                #[cfg(target_arch = "aarch64")]
                let handled_multi = if fast_idx && n <= 8 && !crate::pool::in_job() {
                    let mut qi8_all = [[0i8; 512]; 8];
                    let mut ws_all = [[0.0f32; 4]; 8];
                    let mut avails = [0usize; 8];
                    let mut max_av = 0usize;
                    for t in 0..n {
                        let av = pos0 as usize + t + 1;
                        if av.saturating_sub(kv_s) > top_k {
                            avails[t] = av;
                            max_av = max_av.max(av);
                            let wr = &iw_ref[t * 4..(t + 1) * 4];
                            for hi in 0..4 {
                                let qs = quant8(
                                    &iq_ref[(t * 4 + hi) * 128..(t * 4 + hi + 1) * 128],
                                    &mut qi8_all[t][hi * 128..(hi + 1) * 128],
                                );
                                ws_all[t][hi] = qs * wr[hi];
                            }
                        }
                    }
                    if max_av.saturating_sub(kv_s) > top_k {
                        let span_av = max_av - kv_s;
                        let n_chunks = if span_av >= 8192 { 32 } else if span_av >= 2048 { 16 } else { 8 };
                        let chunk_len = ((span_av.div_ceil(n_chunks) + 1) / 2) * 2;
                        let actual_chunks = span_av.div_ceil(chunk_len.max(2));
                        let mut parts: Vec<Vec<Vec<(f32, usize)>>> = (0..actual_chunks)
                            .map(|_| (0..n).map(|_| Vec::with_capacity(chunk_len)).collect())
                            .collect();
                        let pp = SyncPtr::new(&mut parts);
                        crate::pool::par_for_token(actual_chunks, &|ci| {
                            let j0 = kv_s + ci * chunk_len;
                            let j1 = (j0 + chunk_len).min(max_av);
                            if j0 >= j1 {
                                return;
                            }
                            // SAFETY: each chunk `ci` owns disjoint `parts[ci]`.
                            let dst = unsafe { &mut *pp.at(ci) };
                            unsafe {
                                score_indexer_multi_4x128_neon(
                                    idx_k,
                                    idx_ks,
                                    &qi8_all[..n],
                                    &ws_all[..n],
                                    &avails[..n],
                                    j0,
                                    j1,
                                    dst,
                                );
                            }
                        });
                        let mut merged: Vec<Vec<(f32, usize)>> = (0..n)
                            .map(|t| Vec::with_capacity(avails[t].saturating_sub(kv_s)))
                            .collect();
                        for ch_vec in parts {
                            for (t, mut sv) in ch_vec.into_iter().enumerate() {
                                merged[t].append(&mut sv);
                            }
                        }
                        let mp = SyncPtr::new(&mut merged);
                        let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                        if n > 1 {
                            crate::pool::par_for_token(n, &|t| {
                                if avails[t].saturating_sub(kv_s) <= top_k {
                                    return;
                                }
                                let sv = unsafe { &mut *mp.at(t) };
                                sv.select_nth_unstable_by(top_k - 1, cmp);
                            });
                        } else if avails[0].saturating_sub(kv_s) > top_k {
                            merged[0].select_nth_unstable_by(top_k - 1, cmp);
                        }
                        sel_dirty.reserve(n * top_k);
                        for t in 0..n {
                            if avails[t].saturating_sub(kv_s) <= top_k {
                                if kv_s > 0 {
                                    let av = pos0 as usize + t + 1;
                                    for pos in kv_s..av {
                                        let idx = t * stride + pos;
                                        sel_rows[idx] = 1;
                                        sel_dirty.push(idx);
                                    }
                                    sel_nv[t] = av as u32;
                                }
                                continue;
                            }
                            for &(_, pos) in &merged[t][..top_k] {
                                let idx = t * stride + pos;
                                sel_rows[idx] = 1;
                                sel_dirty.push(idx);
                            }
                            sel_nv[t] = avails[t] as u32;
                        }
                    }
                    true
                } else if fast_idx && n > 8 && kv_s == 0 {
                    used_set_pos = !can_flat_mqa;
                    let srp = SyncPtr::new(sel_rows);
                    let snp = SyncPtr::new(sel_nv);
                    let ssp = SyncPtr::new(sel_set_pos);
                    const QT: usize = 32;
                    let n_tiles = my_n.div_ceil(QT);
                    let row_words = top_k + 1;
                    let half_pad = n.div_ceil(2);
                    let mut send_idx: Vec<u32> = if tp_rank_opt.is_some() {
                        vec![u32::MAX; half_pad * row_words]
                    } else {
                        Vec::new()
                    };
                    let sip = SyncPtr::new(&mut send_idx);
                    let has_tp_ex = tp_rank_opt.is_some();
                    let use_i8mm = has_i8mm();
                    each(n_tiles, &|ti| {
                        let li0 = ti * QT;
                        let li1 = (li0 + QT).min(my_n);
                        let tq = li1 - li0;
                        let mut qi8_all = [[0i8; 512]; QT];
                        let mut ws_all = [[0.0f32; 4]; QT];
                        let mut avails = [0usize; QT];
                        let mut max_av = 0usize;
                        for q in 0..tq {
                            let t = my_t0 + li0 + q;
                            let av = pos0 as usize + t + 1;
                            if av > top_k {
                                avails[q] = av;
                                max_av = max_av.max(av);
                                let wr = &iw_ref[t * 4..(t + 1) * 4];
                                for hi in 0..4 {
                                    let qs = quant8(
                                        &iq_ref[(t * 4 + hi) * 128..(t * 4 + hi + 1) * 128],
                                        &mut qi8_all[q][hi * 128..(hi + 1) * 128],
                                    );
                                    ws_all[q][hi] = qs * wr[hi];
                                }
                            }
                        }
                        if max_av <= top_k {
                            return;
                        }
                        thread_local! {
                            static TL_TOPK_SCORES: core::cell::RefCell<Vec<Vec<(f32, u32)>>> =
                                const { core::cell::RefCell::new(Vec::new()) };
                        }
                        TL_TOPK_SCORES.with(|cell| {
                            let mut bufs = cell.borrow_mut();
                            if bufs.len() < QT {
                                bufs.resize_with(QT, Vec::new);
                            }
                            unsafe {
                                if use_i8mm {
                                    score_indexer_topk_multi_4x128_i8mm(
                                        idx_k,
                                        idx_ks,
                                        &qi8_all[..tq],
                                        &ws_all[..tq],
                                        &avails[..tq],
                                        max_av,
                                        top_k,
                                        &mut bufs[..tq],
                                    );
                                } else {
                                    score_indexer_topk_multi_4x128_neon(
                                        idx_k,
                                        idx_ks,
                                        &qi8_all[..tq],
                                        &ws_all[..tq],
                                        &avails[..tq],
                                        max_av,
                                        top_k,
                                        &mut bufs[..tq],
                                    );
                                }
                            }
                            for q in 0..tq {
                                if avails[q] <= top_k {
                                    continue;
                                }
                                let li = li0 + q;
                                let t = my_t0 + li;
                                let set_dst = unsafe { ssp.slice(t * top_k, top_k) };
                                if can_flat_mqa {
                                    for (k_i, &(_, pos)) in bufs[q][..top_k].iter().enumerate() {
                                        set_dst[k_i] = pos;
                                    }
                                } else {
                                    let row = unsafe { srp.slice(t * stride, stride) };
                                    for (k_i, &(_, pos)) in bufs[q][..top_k].iter().enumerate() {
                                        row[pos as usize] = 1;
                                        set_dst[k_i] = pos;
                                    }
                                }
                                unsafe { *snp.at(t) = avails[q] as u32 };
                                if has_tp_ex {
                                    let pack = unsafe { sip.slice(li * row_words, row_words) };
                                    pack[0] = avails[q] as u32;
                                    pack[1..1 + top_k].copy_from_slice(set_dst);
                                }
                            }
                        });
                    });
                    if let Some(rank) = tp_rank_opt {
                        let mut recv_idx = vec![u32::MAX; half_pad * row_words];
                        // SAFETY: `u32` arrays have 4-byte size/alignment; byte views cover exact slice lengths.
                        let send_b = unsafe {
                            core::slice::from_raw_parts(send_idx.as_ptr().cast::<u8>(), send_idx.len() * 4)
                        };
                        let recv_b = unsafe {
                            core::slice::from_raw_parts_mut(recv_idx.as_mut_ptr().cast::<u8>(), recv_idx.len() * 4)
                        };
                        self.tp.as_mut().unwrap().comm.exchange_bytes(send_b, recv_b)?;
                        let (peer_t0, peer_t1) = if rank == 0 { (n_mid, n) } else { (0, n_mid) };
                        let srp2 = SyncPtr::new(sel_rows);
                        let snp2 = SyncPtr::new(sel_nv);
                        let ssp2 = SyncPtr::new(sel_set_pos);
                        let recv_ro = &recv_idx;
                        each(peer_t1 - peer_t0, &|li| {
                            let pack = &recv_ro[li * row_words..(li + 1) * row_words];
                            let av_u = pack[0];
                            if av_u != u32::MAX {
                                let t = peer_t0 + li;
                                // SAFETY: disjoint token row `t` across `peer_t0..peer_t1`.
                                let row = unsafe { srp2.slice(t * stride, stride) };
                                let set_dst = unsafe { ssp2.slice(t * top_k, top_k) };
                                set_dst.copy_from_slice(&pack[1..1 + top_k]);
                                for &pos in set_dst.iter() {
                                    row[pos as usize] = 1;
                                }
                                unsafe { *snp2.at(t) = av_u };
                            }
                        });
                    }
                    if can_flat_mqa {
                        let n_dense = (0..n).take_while(|&t| sel_nv[t] == u32::MAX).count();
                        if n_dense > 0 {
                            fa.run_block(&mqa.kv, &q[..n_dense * qd], qd, n_dense, pos0, &mut att[..n_dense * qd], None);
                        }
                        if n_dense < n {
                            let scale = 1.0f32 / (hd as f32).sqrt();
                            run_flat_mqa_selected_i8(
                                &mqa.kv,
                                &q[n_dense * qd..],
                                nh,
                                hd,
                                scale,
                                n - n_dense,
                                top_k,
                                &mut sel_set_pos[n_dense * top_k..n * top_k],
                                &mut att[n_dense * qd..],
                            );
                        }
                        ran_flat_mqa = true;
                    }
                    sel_dirty.clear();
                    true
                } else {
                    false
                };
                #[cfg(not(target_arch = "aarch64"))]
                let handled_multi = false;

                if !handled_multi {
                    let srp = SyncPtr::new(sel_rows);
                    let snp = SyncPtr::new(sel_nv);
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
                            let row = unsafe { srp.slice(t * stride, stride) };
                            for &(_, pos) in &scores[..top_k] {
                                row[pos] = 1;
                            }
                        });
                        unsafe { *snp.at(t) = avail as u32 };
                    });
                }
                if !ran_flat_mqa {
                    #[cfg(feature = "gpu")]
                    let gpu_hi = {
                        mqa.kv.qsa = true;
                        mqa.kv.ix_npool = stride;
                        mqa.kv.ix_kp = 1;
                        core::mem::swap(&mut mqa.kv.sel, sel_rows);
                        core::mem::swap(&mut mqa.kv.nv, sel_nv);
                        let hi = crate::gpu::run_block(&mqa.kv, fa, q, qd, n, pos0 as usize, att);
                        if hi.is_none() {
                            let sel = Sel { rows: &mqa.kv.sel[..need_sel], nv: &mqa.kv.nv, stride, kp: 1 };
                            fa.run_block(&mqa.kv, q, qd, n, pos0, att, Some(&sel));
                        }
                        core::mem::swap(&mut mqa.kv.sel, sel_rows);
                        core::mem::swap(&mut mqa.kv.nv, sel_nv);
                        hi
                    };
                    #[cfg(not(feature = "gpu"))]
                    let gpu_hi: Option<usize> = {
                        let sel = Sel { rows: &sel_rows[..need_sel], nv: sel_nv, stride, kp: 1 };
                        fa.run_block(&mqa.kv, q, qd, n, pos0, att, Some(&sel));
                        None
                    };
                    if !sel_dirty.is_empty() {
                        for &idx in sel_dirty.iter() {
                            sel_rows[idx] = 0;
                        }
                        sel_dirty.clear();
                    } else if used_set_pos {
                        let srp = SyncPtr::new(sel_rows);
                        let nv_ro: &[u32] = sel_nv;
                        let pos_ro: &[u32] = sel_set_pos;
                        each(n, &|t| {
                            if nv_ro[t] != u32::MAX {
                                // SAFETY: each token `t` owns disjoint `t * stride .. (t + 1) * stride`.
                                let row = unsafe { srp.slice(t * stride, stride) };
                                for &pos in &pos_ro[t * top_k..(t + 1) * top_k] {
                                    row[pos as usize] = 0;
                                }
                            }
                        });
                    } else {
                        let srp = SyncPtr::new(sel_rows);
                        each(n, &|t| {
                            // SAFETY: disjoint `[t * stride .. (t + 1) * stride]`.
                            unsafe { srp.slice(t * stride, stride) }.fill(0);
                        });
                    }
                    if let Some(hi) = gpu_hi {
                        mqa.kv.gpu_lo = hi;
                    }
                }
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
            let out_pending = if defer_out_finish && n >= nemo_npu_min_n() && crate::npu::usable() {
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
            let use_sharded_ffn = self.tp_dense_ffn_sharded(l)
                && (self.tp.as_ref().is_some_and(|t| t.comm.cfg.mode == crate::tp::TpMode::Full)
                    || n >= nemo_npu_min_n());
            if use_sharded_ffn {
                let ff = self.h.ff_len[l] / 2;
                let tp = self.tp.as_mut().unwrap();
                let tu = tp.layers[l].ffn_up.as_ref().unwrap().as_mat();
                let td = tp.layers[l].ffn_down.as_ref().unwrap().as_mat();
                if !(n >= nemo_npu_min_n() && nemo_ffn_fuse() && crate::npu::run_ffn2(tu, td, x, n, out)) {
                    ensure_f32(&mut sc.dense_h, n * ff);
                    let h = &mut sc.dense_h[..n * ff];
                    mm_group(&mut [(tu, h)], x, dm, n);
                    clamped_relu2_inplace(h, self.h.relu_clamp);
                    mm_group(&mut [(td, out)], h, ff, n);
                }
                tp.comm.all_reduce_sum(out)?;
            } else {
                let ff = self.h.ff_len[l];
                let (tu_r, td_r);
                let tu = if let Some(ref om) = self.dense_cache[l].ffn_up {
                    om.as_mat()
                } else {
                    tu_r = self.w.layer(lu, "ffn_up.weight")?;
                    Mat::of(&tu_r)
                };
                let td = if let Some(ref om) = self.dense_cache[l].ffn_down {
                    om.as_mat()
                } else {
                    td_r = self.w.layer(lu, "ffn_down.weight")?;
                    Mat::of(&td_r)
                };
                if !(n >= nemo_npu_min_n() && nemo_ffn_fuse() && crate::npu::run_ffn2(tu, td, x, n, out)) {
                    #[cfg(feature = "hip")]
                    let did_hip_ffn = if kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                        && kernels::hip::hip_dense_enabled()
                        && kernels::hip::hip_dense_fast_enabled()
                        && ((tu.ty == 8 && dm.is_multiple_of(32)) || (tu.ty == 14 && dm.is_multiple_of(256)))
                        && ((td.ty == 8 && ff.is_multiple_of(32)) || (td.ty == 14 && ff.is_multiple_of(256)))
                    {
                        if let Err(err) = kernels::hip::hip_dense_ffn_relu2(
                            x,
                            n,
                            dm,
                            tu.ty,
                            tu.data,
                            ff,
                            td.ty,
                            td.data,
                            dm,
                            self.h.relu_clamp,
                            out,
                        ) {
                            panic!("HIP dense_ffn ffn_relu2 failed: {err}");
                        }
                        true
                    } else {
                        false
                    };
                    #[cfg(not(feature = "hip"))]
                    let did_hip_ffn = false;
                    if !did_hip_ffn {
                        ensure_f32(&mut sc.dense_h, n * ff);
                        let h = &mut sc.dense_h[..n * ff];
                        mm_group(&mut [(tu, h)], x, dm, n);
                        clamped_relu2_inplace(h, self.h.relu_clamp);
                        mm_group(&mut [(td, out)], h, ff, n);
                    }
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
        let mut has_q3k = false;
        let mut has_q4x4 = false;
        let mut has_ggml_k = false;
        let mut has_ggml_g = false;
        let mut has_fitq2 = false;
        let mut first_fitq2: Option<usize> = None;
        if let Some(exps) = tp_exps {
            for &(e, ref items) in active.iter() {
                let slot = &exps[e as usize];
                slot.hits.fetch_add(items.len() as u32, Ordering::Relaxed);
                match &slot.w {
                    ExpWeights::Fitq2(u, d) if u.ty == kernels::TY_FITQ2 && d.ty == kernels::TY_FITQ2 => {
                        has_fitq2 = true;
                        if first_fitq2.is_none() {
                            first_fitq2 = Some(e as usize);
                        }
                    }
                    ExpWeights::Fitq2(u, d) => {
                        if matches!(u.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39) || matches!(d.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39) {
                            has_ggml_g = true;
                        }
                        if !matches!(u.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39) || !matches!(d.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39) {
                            has_ggml_k = true;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    ExpWeights::Q4KLay { .. } => has_q4k = true,
                    #[cfg(target_arch = "aarch64")]
                    ExpWeights::Q3KLay { .. } | ExpWeights::Q2KLay { .. } | ExpWeights::MixedLay { .. } => has_q3k = true,
                    #[cfg(target_arch = "aarch64")]
                    ExpWeights::Q4X4 { .. } => has_q4x4 = true,
                }
            }
        }
        let nb_in = lat / QK;
        let want_q8k = has_q4k || has_q3k || has_ggml_k;
        let want_q8g = has_q4x4 || has_ggml_g;
        let x_q8_all: Option<Q8> = if want_q8k || want_q8g {
            let mut xq = Q8::new(n * nb_in);
            let fill_both = want_q8k && want_q8g;
            let want_groups = want_q8g && !want_q8k;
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
        #[cfg(feature = "hip")]
        if !active.is_empty()
            && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
            && !crate::switches::is("TORC_HIP_MOE_BATCH", "0")
        {
            let t1 = std::time::Instant::now();
            let is_tp_layer = self.tp.as_ref().is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty());
            let d_ff_exp_full = self.h.ff_exp_len[lu as usize];
            let d_ff_exp = if is_tp_layer && !self.is_pp_exec() && !self.single_owner(lu as usize) {
                d_ff_exp_full / 2
            } else {
                d_ff_exp_full
            };
            let tp_exps: Option<&[ExpSlot]> = if is_tp_layer {
                Some(&self.tp.as_ref().unwrap().experts[lu as usize])
            } else if lu as usize == self.h.n_layer && !self.mtp_experts.is_empty() {
                Some(&self.mtp_experts)
            } else {
                None
            };
            let mut hip_active: Vec<(kernels::fitq2::Fitq2View<'_>, kernels::fitq2::Fitq2View<'_>, &[(usize, f32)])> =
                Vec::with_capacity(active.len());
            let mut all_ok = true;
            for &(e, ref items) in &active {
                let pair = if let Some(exps) = tp_exps {
                    match &exps[e as usize].w {
                        ExpWeights::Fitq2(u, d) if u.ty == kernels::TY_FITQ2 && d.ty == kernels::TY_FITQ2 => {
                            kernels::fitq2::Fitq2View::parse(&u.data).zip(kernels::fitq2::Fitq2View::parse(&d.data))
                        }
                        _ => None,
                    }
                } else if let Ok((pack, shape)) = self.w.expert(group, e) {
                    if shape.up.ty == kernels::TY_FITQ2 && shape.down.ty == kernels::TY_FITQ2 {
                        kernels::fitq2::Fitq2View::parse(shape.up.of(pack))
                            .zip(kernels::fitq2::Fitq2View::parse(shape.down.of(pack)))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((uv, dv)) = pair {
                    hip_active.push((uv, dv, items.as_slice()));
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                let mut latent_out = vec![0.0f32; n * lat];
                match kernels::hip::fitq2_hip_moe_layer(
                    latent_in,
                    lat,
                    d_ff_exp,
                    n,
                    self.h.relu_clamp,
                    &hip_active,
                    &mut latent_out,
                ) {
                    Ok(true) => {
                        prof_add(7, t1);
                        self.maybe_promote_experts(lu, &active, n);
                        return Ok(latent_out);
                    }
                    Ok(false) => {}
                    Err(e) => return err(format!("hip moe layer {lu}: {e}")),
                }
            }
        }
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
        let d_ff_exp = if is_tp_layer && !self.is_pp_exec() && !self.single_owner(lu as usize) {
            d_ff_exp_full / 2
        } else {
            d_ff_exp_full
        };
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
                                                    kernels::neon::q45k_lay_matmul(
                                                        false,
                                                        up,
                                                        d_ff,
                                                        &q_in[..m * nb_in],
                                                        m,
                                                        hb.as_mut_ptr(),
                                                        d_ff,
                                                    );
                                                }
                                            }
                                            if hq.k.len() < m * nb_h {
                                                hq.k.resize(m * nb_h, kernels::BlockQ8K::default());
                                                hq.g.resize(m * nb_h, kernels::Groups32::default());
                                            }
                                            for j in 0..m {
                                                let row_h = &mut hb[j * d_ff..(j + 1) * d_ff];
                                                unsafe { clamped_relu2_slice_neon(row_h, clamp) };
                                                kops::q8k_quantize_one(
                                                    false,
                                                    false,
                                                    row_h,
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
                                                    kernels::neon::q45k_lay_matmul(
                                                        false,
                                                        dn,
                                                        e_lat,
                                                        &hq.k[..m * nb_h],
                                                        m,
                                                        dst.as_mut_ptr(),
                                                        e_lat,
                                                    );
                                                }
                                            }
                                        });
                                    });
                                });
                            });
                            return;
                        }
                        #[cfg(target_arch = "aarch64")]
                        ExpWeights::Q3KLay { up, dn, d_ff, lat: e_lat } => {
                            let d_ff = *d_ff;
                            let e_lat = *e_lat;
                            let nb_h = d_ff / QK;
                            let xq_all = xq_all_ref.unwrap();
                            thread_local! {
                                static TL_Q8K3_IN: core::cell::RefCell<Vec<kernels::BlockQ8K>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_Q83_H: core::cell::RefCell<Q8> = core::cell::RefCell::new(Q8::default());
                                static TL_PK6: core::cell::RefCell<Vec<kernels::neon::PackedQ6>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_HB_K3: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                            }
                            TL_Q8K3_IN.with(|c_in| {
                                TL_Q83_H.with(|c_hq| {
                                    TL_PK6.with(|c_pk| {
                                        TL_HB_K3.with(|c_hb| {
                                            let mut q_in = c_in.borrow_mut();
                                            let mut hq = c_hq.borrow_mut();
                                            let mut pk6 = c_pk.borrow_mut();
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
                                                    let plen = kernels::neon::pack_q6_len(m, nb_in);
                                                    if pk6.len() < plen {
                                                        pk6.resize(plen, kernels::neon::PackedQ6::default());
                                                    }
                                                    kernels::neon::pack_q6(&q_in[..m * nb_in], m, &mut pk6[..plen]);
                                                    kernels::neon::gemm_q3_lay(up, d_ff, &pk6[..plen], m, nb_in, hb.as_mut_ptr(), d_ff);
                                                } else {
                                                    kernels::neon::q3k_lay_matmul(
                                                        up,
                                                        d_ff,
                                                        &q_in[..m * nb_in],
                                                        m,
                                                        hb.as_mut_ptr(),
                                                        d_ff,
                                                    );
                                                }
                                            }
                                            if hq.k.len() < m * nb_h {
                                                hq.k.resize(m * nb_h, kernels::BlockQ8K::default());
                                                hq.g.resize(m * nb_h, kernels::Groups32::default());
                                            }
                                            for j in 0..m {
                                                let row_h = &mut hb[j * d_ff..(j + 1) * d_ff];
                                                unsafe { clamped_relu2_slice_neon(row_h, clamp) };
                                                kops::q8k_quantize_one(
                                                    false,
                                                    false,
                                                    row_h,
                                                    hq.sub_mut(j * nb_h..(j + 1) * nb_h),
                                                );
                                            }
                                            unsafe {
                                                if m >= 4 && has_i8mm() {
                                                    let plen = kernels::neon::pack_q6_len(m, nb_h);
                                                    if pk6.len() < plen {
                                                        pk6.resize(plen, kernels::neon::PackedQ6::default());
                                                    }
                                                    kernels::neon::pack_q6(&hq.k[..m * nb_h], m, &mut pk6[..plen]);
                                                    kernels::neon::gemm_q3_lay(dn, e_lat, &pk6[..plen], m, nb_h, dst.as_mut_ptr(), e_lat);
                                                } else {
                                                    kernels::neon::q3k_lay_matmul(
                                                        dn,
                                                        e_lat,
                                                        &hq.k[..m * nb_h],
                                                        m,
                                                        dst.as_mut_ptr(),
                                                        e_lat,
                                                    );
                                                }
                                            }
                                        });
                                    });
                                });
                            });
                            return;
                        }
                        #[cfg(target_arch = "aarch64")]
                        ExpWeights::Q2KLay { up, dn, d_ff, lat: e_lat }
                        | ExpWeights::MixedLay { up, dn, d_ff, lat: e_lat, .. } => {
                            let (up_ty, dn_ty) = match &exps[e as usize].w {
                                ExpWeights::MixedLay { up_ty, dn_ty, .. } => (*up_ty, *dn_ty),
                                _ => (10, 10),
                            };
                            let d_ff = *d_ff;
                            let e_lat = *e_lat;
                            let nb_h = d_ff / QK;
                            let xq_all = xq_all_ref.unwrap();
                            thread_local! {
                                static TL_Q8K2_IN: core::cell::RefCell<Vec<kernels::BlockQ8K>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_Q82_H: core::cell::RefCell<Q8> = core::cell::RefCell::new(Q8::default());
                                static TL_PK6_2: core::cell::RefCell<Vec<kernels::neon::PackedQ6>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_PKK_2: core::cell::RefCell<Vec<kernels::neon::PackedK>> = const { core::cell::RefCell::new(Vec::new()) };
                                static TL_HB_K2: core::cell::RefCell<Vec<f32>> = core::cell::RefCell::new(Vec::new());
                            }
                            TL_Q8K2_IN.with(|c_in| {
                                TL_Q82_H.with(|c_hq| {
                                    TL_PK6_2.with(|c_pk6| {
                                        TL_PKK_2.with(|c_pkk| {
                                            TL_HB_K2.with(|c_hb| {
                                                let mut q_in = c_in.borrow_mut();
                                                let mut hq = c_hq.borrow_mut();
                                                let mut pk6 = c_pk6.borrow_mut();
                                                let mut pkk = c_pkk.borrow_mut();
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
                                                klay_gemm_or_sdot_ty(
                                                    up_ty,
                                                    up,
                                                    d_ff,
                                                    &q_in[..m * nb_in],
                                                    m,
                                                    nb_in,
                                                    hb.as_mut_ptr(),
                                                    d_ff,
                                                    &mut pk6,
                                                    &mut pkk,
                                                );
                                                if hq.k.len() < m * nb_h {
                                                    hq.k.resize(m * nb_h, kernels::BlockQ8K::default());
                                                    hq.g.resize(m * nb_h, kernels::Groups32::default());
                                                }
                                                for j in 0..m {
                                                    let row_h = &mut hb[j * d_ff..(j + 1) * d_ff];
                                                    unsafe { clamped_relu2_slice_neon(row_h, clamp) };
                                                    kops::q8k_quantize_one(
                                                        false,
                                                        false,
                                                        row_h,
                                                        hq.sub_mut(j * nb_h..(j + 1) * nb_h),
                                                    );
                                                }
                                                klay_gemm_or_sdot_ty(
                                                    dn_ty,
                                                    dn,
                                                    e_lat,
                                                    &hq.k[..m * nb_h],
                                                    m,
                                                    nb_h,
                                                    dst.as_mut_ptr(),
                                                    e_lat,
                                                    &mut pk6,
                                                    &mut pkk,
                                                );
                                            });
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
                                            let pack_m = if fitq2_batch_exact() { m > 8 } else { m > 1 };
                                            if let Some(a8_all) = a8_all_ref {
                                                let n_blk = a8_all.blocks_per_row;
                                                a8_in.prepare_space(m, lat, uv.rot_in, pack_m);
                                                for (j, &(tok, _)) in items.iter().enumerate() {
                                                    a8_in.q8_linear[j * lat..(j + 1) * lat]
                                                        .copy_from_slice(&a8_all.q8_linear[tok * lat..(tok + 1) * lat]);
                                                    a8_in.sx[j * n_blk..(j + 1) * n_blk]
                                                        .copy_from_slice(&a8_all.sx[tok * n_blk..(tok + 1) * n_blk]);
                                                    a8_in.sum_a[j * n_blk..(j + 1) * n_blk]
                                                        .copy_from_slice(&a8_all.sum_a[tok * n_blk..(tok + 1) * n_blk]);
                                                }
                                                if pack_m {
                                                    a8_in.pack_mm2x8();
                                                }
                                            } else {
                                                if gx.len() < m * lat {
                                                    gx.resize(m * lat, 0.0);
                                                }
                                                for (j, &(tok, _)) in items.iter().enumerate() {
                                                    gx[j * lat..(j + 1) * lat].copy_from_slice(&latent_in[tok * lat..(tok + 1) * lat]);
                                                }
                                                a8_in.prepare_from_f32(&gx[..m * lat], lat, m, uv.cols_k, uv.rot_in, uv.suh_bits, pack_m);
                                            }
                                            if hb.len() < m * d_ff_exp {
                                                hb.resize(m * d_ff_exp, 0.0);
                                            }
                                            kernels::fitq2::fitq2_matmul_range(&uv, &a8_in, &mut hb[..m * d_ff_exp], d_ff_exp, 0, uv.rows_n / 16);
                                            clamped_relu2_inplace(&mut hb[..m * d_ff_exp], clamp);
                                            a8_h.prepare_from_f32(&hb[..m * d_ff_exp], d_ff_exp, m, dv.cols_k, dv.rot_in, dv.suh_bits, pack_m);
                                            kernels::fitq2::fitq2_matmul_range(&dv, &a8_h, dst, lat, 0, dv.rows_n / 16);
                                        });
                                    });
                                });
                            });
                            return;
                        }
                        ExpWeights::Fitq2(up_o, dn_o) => {
                            if up_o.ty != kernels::TY_FITQ2 && dn_o.ty != kernels::TY_FITQ2 && let Some(xq_all) = xq_all_ref {
                                let nb_h = d_ff_exp / QK;
                                let need_in_g = matches!(up_o.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39);
                                let need_dn_g = matches!(dn_o.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39);
                                thread_local! {
                                    static TL_GG_IN: core::cell::RefCell<Q8> = core::cell::RefCell::new(Q8::default());
                                    static TL_GG_H: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                                    static TL_GG_HQ: core::cell::RefCell<Q8> = core::cell::RefCell::new(Q8::default());
                                }
                                TL_GG_IN.with(|c_in| {
                                    TL_GG_H.with(|c_hb| {
                                        TL_GG_HQ.with(|c_hq| {
                                            let mut qin = c_in.borrow_mut();
                                            let mut hb = c_hb.borrow_mut();
                                            let mut hq = c_hq.borrow_mut();
                                            if qin.k.len() < m * nb_in {
                                                qin.k.resize(m * nb_in, kernels::BlockQ8K::default());
                                                qin.g.resize(m * nb_in, kernels::Groups32::default());
                                            }
                                            for (j, &(tok, _)) in items.iter().enumerate() {
                                                if need_in_g {
                                                    qin.g[j * nb_in..(j + 1) * nb_in]
                                                        .copy_from_slice(&xq_all.g[tok * nb_in..(tok + 1) * nb_in]);
                                                } else {
                                                    qin.k[j * nb_in..(j + 1) * nb_in]
                                                        .copy_from_slice(&xq_all.k[tok * nb_in..(tok + 1) * nb_in]);
                                                }
                                            }
                                            if hb.len() < m * d_ff_exp {
                                                hb.resize(m * d_ff_exp, 0.0);
                                            }
                                            let qin_v = kernels::Q8s { k: &qin.k[..m * nb_in], g: &qin.g[..m * nb_in] };
                                            apply_group_multi(&mut [(up_o.as_mat(), &mut hb[..m * d_ff_exp])], qin_v, m);
                                            if hq.k.len() < m * nb_h {
                                                hq.k.resize(m * nb_h, kernels::BlockQ8K::default());
                                                hq.g.resize(m * nb_h, kernels::Groups32::default());
                                            }
                                            for j in 0..m {
                                                let row_h = &mut hb[j * d_ff_exp..(j + 1) * d_ff_exp];
                                                #[cfg(target_arch = "aarch64")]
                                                unsafe {
                                                    clamped_relu2_slice_neon(row_h, clamp);
                                                }
                                                #[cfg(not(target_arch = "aarch64"))]
                                                clamped_relu2_inplace(row_h, clamp);
                                                kops::q8k_quantize_one(false, need_dn_g, row_h, hq.sub_mut(j * nb_h..(j + 1) * nb_h));
                                            }
                                            let hq_v = kernels::Q8s { k: &hq.k[..m * nb_h], g: &hq.g[..m * nb_h] };
                                            apply_group_multi(&mut [(dn_o.as_mat(), dst)], hq_v, m);
                                        });
                                    });
                                });
                                return;
                            }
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
                if lat.is_multiple_of(16) {
                    use core::arch::aarch64::*;
                    let dp = dst.as_mut_ptr();
                    let ep = exp_ro.as_ptr();
                    unsafe {
                        let mut c = 0usize;
                        while c < lat {
                            let mut d0 = vld1q_f32(dp.add(c));
                            let mut d1 = vld1q_f32(dp.add(c + 4));
                            let mut d2 = vld1q_f32(dp.add(c + 8));
                            let mut d3 = vld1q_f32(dp.add(c + 12));
                            for &(off, wt) in row {
                                let sp = ep.add(off + c);
                                let vw = vdupq_n_f32(wt);
                                d0 = vfmaq_f32(d0, vld1q_f32(sp), vw);
                                d1 = vfmaq_f32(d1, vld1q_f32(sp.add(4)), vw);
                                d2 = vfmaq_f32(d2, vld1q_f32(sp.add(8)), vw);
                                d3 = vfmaq_f32(d3, vld1q_f32(sp.add(12)), vw);
                            }
                            vst1q_f32(dp.add(c), d0);
                            vst1q_f32(dp.add(c + 4), d1);
                            vst1q_f32(dp.add(c + 8), d2);
                            vst1q_f32(dp.add(c + 12), d3);
                            c += 16;
                        }
                    }
                    return;
                }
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
        let is_tp_layer = !self.is_pp_exec()
            && (self.single_owner(lu as usize)
                || self
                    .tp
                    .as_ref()
                    .is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty()));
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
        let dm = self.h.d_model;
        let lat = self.h.moe_latent;
        let ne = self.h.n_expert;
        let k_used = self.h.n_used;
        let is_tp_layer = self.tp.as_ref().is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty());
        if self.single_owner(lu as usize) && !is_tp_layer {
            return Ok(vec![0.0; n * lat]);
        }
        let d_ff_exp_full = self.h.ff_exp_len[lu as usize];
        let d_ff_exp = if is_tp_layer && !self.is_pp_exec() && !self.single_owner(lu as usize) {
            d_ff_exp_full / 2
        } else {
            d_ff_exp_full
        };

        #[cfg(target_arch = "aarch64")]
        if (2..=8).contains(&n)
            && ne <= 512
            && k_used <= 32
            && d_ff_exp.is_multiple_of(512)
            && lat.is_multiple_of(128)
        {
            let has_tp_exps = is_tp_layer || (lu as usize == self.h.n_layer && !self.mtp_experts.is_empty());
            if has_tp_exps {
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
                let mut pair_exp = [0u32; 256];
                let mut pair_wt = [0.0f32; 256];
                TL_MOE_SCRATCH.with(|cell| {
                    let mut sc = cell.borrow_mut();
                    ensure_f32(&mut sc.r_logits, n * ne);
                    let r_logits = &mut sc.r_logits[..n * ne];
                    if t_gate.t.ty != 0 {
                        mm_group(&mut [(Mat::of(&t_gate), r_logits), (m_ldown, &mut latent_in)], x_routed, dm, n);
                    } else {
                        mm_any(&t_gate, x_routed, r_logits, n);
                        mm_group(&mut [(m_ldown, &mut latent_in)], x_routed, dm, n);
                    }
                    for t in 0..n {
                        let lr = &r_logits[t * ne..(t + 1) * ne];
                        let mut scored = [(0.0f32, 0.0f32, 0u32); 512];
                        for e in 0..ne {
                            let p = sigmoid(lr[e]);
                            let sel = (if self.h.bias_on_logits { lr[e] } else { p }) + exp_probs_b[e];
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
                        for (rank, &(_, p, e)) in top.iter().enumerate() {
                            pair_exp[t * k_used + rank] = e;
                            pair_wt[t * k_used + rank] = (p / sum_p) * self.h.w_scale;
                        }
                    }
                });
                prof_add(6, t0);

                let t1 = std::time::Instant::now();
                let exps: &[ExpSlot] = if is_tp_layer {
                    &self.tp.as_ref().unwrap().experts[lu as usize]
                } else {
                    &self.mtp_experts
                };
                let mut latent_out = vec![0.0f32; n * lat];
                run_routed_small_batch_zero_ulp(
                    exps,
                    &latent_in,
                    &pair_exp,
                    &pair_wt,
                    n,
                    k_used,
                    lat,
                    d_ff_exp,
                    self.h.relu_clamp,
                    &mut latent_out,
                );
                prof_add(7, t1);
                if let Some(cfg) = self.exp_cache
                    && n >= cfg.promote_min_n
                    && self.exp_promoted_net_bytes < cfg.max_gross_bytes
                {
                    let mut active_ids: Vec<(u32, Vec<(usize, f32)>)> = Vec::with_capacity(n * k_used);
                    for i in 0..n * k_used {
                        let e = pair_exp[i];
                        if !active_ids.iter().any(|x| x.0 == e) {
                            active_ids.push((e, Vec::new()));
                        }
                    }
                    self.maybe_promote_experts(lu, &active_ids, n);
                }
                return Ok(latent_out);
            }
        }

        let (latent_in, active) = self.run_moe_route_and_ldown(lu, x_routed, exp_probs_b, n)?;
        if n > 1 {
            return self.run_moe_experts_only(lu, group, &latent_in, active, n);
        }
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
        #[cfg(feature = "hip")]
        if n_act > 0
            && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
            && !crate::switches::is("TORC_HIP_MOE_BATCH", "0")
        {
            let mut hip_active: Vec<(kernels::fitq2::Fitq2View<'_>, kernels::fitq2::Fitq2View<'_>, &[(usize, f32)])> =
                Vec::with_capacity(n_act);
            let mut all_ok = true;
            for &(e, ref items) in &active {
                let pair = if let Some(exps) = tp_exps {
                    match &exps[e as usize].w {
                        ExpWeights::Fitq2(u, d) if u.ty == kernels::TY_FITQ2 && d.ty == kernels::TY_FITQ2 => {
                            kernels::fitq2::Fitq2View::parse(&u.data).zip(kernels::fitq2::Fitq2View::parse(&d.data))
                        }
                        _ => None,
                    }
                } else if let Ok((pack, shape)) = self.w.expert(group, e) {
                    if shape.up.ty == kernels::TY_FITQ2 && shape.down.ty == kernels::TY_FITQ2 {
                        kernels::fitq2::Fitq2View::parse(shape.up.of(pack))
                            .zip(kernels::fitq2::Fitq2View::parse(shape.down.of(pack)))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((uv, dv)) = pair {
                    hip_active.push((uv, dv, items.as_slice()));
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                match kernels::hip::fitq2_hip_moe_layer(
                    &latent_in,
                    lat,
                    d_ff_exp,
                    1,
                    clamp,
                    &hip_active,
                    &mut latent_out,
                ) {
                    Ok(true) => {
                        prof_add(7, t1);
                        self.maybe_promote_experts(lu, &active, n);
                        return Ok(latent_out);
                    }
                    Ok(false) => {}
                    Err(e) => return err(format!("hip moe decode layer {lu}: {e}")),
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        let (mut all_klay, mut all_q4x4, mut all_fitq2) = (tp_exps.is_some(), tp_exps.is_some(), tp_exps.is_some());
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
                            all_klay = false;
                            all_q4x4 = false;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    ExpWeights::Q4KLay { .. }
                    | ExpWeights::Q3KLay { .. }
                    | ExpWeights::Q2KLay { .. }
                    | ExpWeights::MixedLay { .. } => {
                        all_q4x4 = false;
                        all_fitq2 = false;
                    }
                    #[cfg(target_arch = "aarch64")]
                    ExpWeights::Q4X4 { .. } => {
                        all_klay = false;
                        all_fitq2 = false;
                    }
                }
            }
        }

        // Fast path A (ARM64): all active experts promoted to Q4_K+KLAY / Q3_K+KLAY -> 40-task up + 40-task down across 8 cores, zero alloc!
        #[cfg(target_arch = "aarch64")]
        if let Some(exps) = tp_exps
            && all_klay
            && d_ff_exp.is_multiple_of(512)
            && lat.is_multiple_of(128)
        {
            let nb_in = lat / QK;
            let nb_h = d_ff_exp / QK;
            let up_q4k_quad = nb_in * kernels::neon::q45k_lay_bytes(false);
            let dn_q4k_quad = nb_h * kernels::neon::q45k_lay_bytes(false);
            let up_q3k_quad = nb_in * kernels::neon::Q3_LAY_BYTES;
            let dn_q3k_quad = nb_h * kernels::neon::Q3_LAY_BYTES;
            let up_chunks = d_ff_exp / 512;
            let dn_step = if lat.is_multiple_of(192) { 192 } else { 128 };
            let dn_chunks = lat / dn_step;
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
                    let q0 = (ci * 512) / 4;
                    let q1 = ((ci + 1) * 512) / 4;
                    let mut hb = [0.0f32; 512];
                    unsafe {
                        match &exps[e as usize].w {
                            ExpWeights::Q4KLay { up, .. } => {
                                kernels::neon::q45k_lay_matmul(false, &up[q0 * up_q4k_quad..q1 * up_q4k_quad], 512, xk_ref, 1, hb.as_mut_ptr(), 512);
                            }
                            ExpWeights::Q3KLay { up, .. } => {
                                kernels::neon::q3k_lay_matmul(&up[q0 * up_q3k_quad..q1 * up_q3k_quad], 512, xk_ref, 1, hb.as_mut_ptr(), 512);
                            }
                            ExpWeights::Q2KLay { up, .. } => {
                                let qs = nb_in * kernels::neon::Q232_LAY_BYTES;
                                kernels::neon::q232_lay_matmul(&up[q0 * qs..q1 * qs], 512, xk_ref, 1, hb.as_mut_ptr(), 512);
                            }
                            ExpWeights::MixedLay { up, up_ty, .. } => {
                                let qs = klay_quad_bytes(*up_ty, nb_in);
                                klay_matmul_ty(*up_ty, &up[q0 * qs..q1 * qs], 512, xk_ref, 1, hb.as_mut_ptr(), 512);
                            }
                            _ => unreachable!(),
                        }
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
                    let r0 = ci * dn_step;
                    let q0 = r0 / 4;
                    let q1 = (r0 + dn_step) / 4;
                    let dst = unsafe { pp.slice(ai * lat + r0, dn_step) };
                    unsafe {
                        match &exps[e as usize].w {
                            ExpWeights::Q4KLay { dn, .. } => {
                                kernels::neon::q45k_lay_matmul(
                                    false,
                                    &dn[q0 * dn_q4k_quad..q1 * dn_q4k_quad],
                                    dn_step,
                                    &hk_ref[ai * nb_h..(ai + 1) * nb_h],
                                    1,
                                    dst.as_mut_ptr(),
                                    dn_step,
                                );
                            }
                            ExpWeights::Q3KLay { dn, .. } => {
                                kernels::neon::q3k_lay_matmul(
                                    &dn[q0 * dn_q3k_quad..q1 * dn_q3k_quad],
                                    dn_step,
                                    &hk_ref[ai * nb_h..(ai + 1) * nb_h],
                                    1,
                                    dst.as_mut_ptr(),
                                    dn_step,
                                );
                            }
                            ExpWeights::Q2KLay { dn, .. } => {
                                let qs = nb_h * kernels::neon::Q232_LAY_BYTES;
                                kernels::neon::q232_lay_matmul(
                                    &dn[q0 * qs..q1 * qs],
                                    dn_step,
                                    &hk_ref[ai * nb_h..(ai + 1) * nb_h],
                                    1,
                                    dst.as_mut_ptr(),
                                    dn_step,
                                );
                            }
                            ExpWeights::MixedLay { dn, dn_ty, .. } => {
                                let qs = klay_quad_bytes(*dn_ty, nb_h);
                                klay_matmul_ty(
                                    *dn_ty,
                                    &dn[q0 * qs..q1 * qs],
                                    dn_step,
                                    &hk_ref[ai * nb_h..(ai + 1) * nb_h],
                                    1,
                                    dst.as_mut_ptr(),
                                    dn_step,
                                );
                            }
                            _ => unreachable!(),
                        }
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
            if kernels::fitq2::prefers_whole_matrix_dispatch() {
                let mut u_views: Vec<kernels::fitq2::Fitq2View<'_>> = Vec::with_capacity(n_act);
                let mut d_views: Vec<kernels::fitq2::Fitq2View<'_>> = Vec::with_capacity(n_act);
                for ai in 0..n_act {
                    let (e, _) = active[ai];
                    let ExpWeights::Fitq2(ref u, ref d) = exps[e as usize].w else { unreachable!() };
                    u_views.push(kernels::fitq2::Fitq2View::parse(&u.data).expect("FTQ2 up"));
                    d_views.push(kernels::fitq2::Fitq2View::parse(&d.data).expect("FTQ2 dn"));
                }
                let exp_refs: Vec<(
                    Option<&kernels::fitq2::Fitq2View<'_>>,
                    &kernels::fitq2::Fitq2View<'_>,
                    &kernels::fitq2::Fitq2View<'_>,
                    f32,
                )> = (0..n_act)
                    .map(|ai| (None, &u_views[ai], &d_views[ai], active[ai].1[0].1))
                    .collect();
                let mut moe_out = vec![0.0f32; lat];
                if kernels::fitq2::fitq2_moe_m1_metal(
                    &latent_in,
                    lat,
                    d_ff_exp,
                    1,
                    clamp,
                    0.0,
                    &exp_refs,
                    &mut moe_out,
                ) {
                    for i in 0..lat {
                        latent_out[i] += moe_out[i];
                    }
                } else {
                    let mut h_all = vec![0.0f32; n_act * d_ff_exp];
                    {
                        let h_ptr = h_all.as_mut_ptr();
                        let mut u_batch: Vec<(&kernels::fitq2::Fitq2View<'_>, &kernels::fitq2::Fitq2A8, &mut [f32], usize)> =
                            Vec::with_capacity(n_act);
                        for (ai, uv) in u_views.iter().enumerate() {
                            let a8_in = &a8_in_list[if same_up_suh { 0 } else { ai }];
                            let ys = unsafe { std::slice::from_raw_parts_mut(h_ptr.add(ai * d_ff_exp), d_ff_exp) };
                            u_batch.push((uv, a8_in, ys, d_ff_exp));
                        }
                        kernels::fitq2::fitq2_matmul_batch(&mut u_batch);
                    }
                    let mut dn_a8s: Vec<kernels::fitq2::Fitq2A8> =
                        (0..n_act).map(|_| kernels::fitq2::Fitq2A8::default()).collect();
                    for a8 in &mut dn_a8s {
                        a8.prepare_space(1, d_ff_exp, 128, false);
                    }
                    let hp = SyncPtr::new(&mut h_all);
                    let dp_a8 = SyncPtr::new(&mut dn_a8s);
                    let dv_ref = &d_views;
                    crate::pool::par_for_token(n_act, &|ai| {
                        let sub = unsafe { hp.slice(ai * d_ff_exp, d_ff_exp) };
                        clamped_relu2_inplace(sub, clamp);
                        let a8 = unsafe { &mut *dp_a8.at(ai) };
                        a8.prepare_from_f32(sub, d_ff_exp, 1, d_ff_exp, dv_ref[ai].rot_in, dv_ref[ai].suh_bits, false);
                    });
                    let mut partials = vec![0.0f32; n_act * lat];
                    {
                        let p_ptr = partials.as_mut_ptr();
                        let mut d_batch: Vec<(&kernels::fitq2::Fitq2View<'_>, &kernels::fitq2::Fitq2A8, &mut [f32], usize)> =
                            Vec::with_capacity(n_act);
                        for (ai, dv) in d_views.iter().enumerate() {
                            let ys = unsafe { std::slice::from_raw_parts_mut(p_ptr.add(ai * lat), lat) };
                            d_batch.push((dv, &dn_a8s[ai], ys, lat));
                        }
                        kernels::fitq2::fitq2_matmul_batch(&mut d_batch);
                    }
                    for ai in 0..n_act {
                        let wt = active[ai].1[0].1;
                        let src = &partials[ai * lat..(ai + 1) * lat];
                        for i in 0..lat {
                            latent_out[i] += src[i] * wt;
                        }
                    }
                }
            } else {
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
                if kernels::fitq2::prefers_whole_matrix_dispatch_for_m(1) {
                    if ci != 0 {
                        return;
                    }
                    thread_local! {
                        static H_SCRATCH_W: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                    }
                    H_SCRATCH_W.with(|cell| {
                        let mut hb = cell.borrow_mut();
                        if hb.len() < d_ff_exp {
                            hb.resize(d_ff_exp, 0.0);
                        }
                        kernels::fitq2::fitq2_matmul_range(&uv, a8_in, &mut hb[..d_ff_exp], d_ff_exp, 0, uv.rows_n / 16);
                        for c in 0..up_chunks {
                            let cr0 = c * 512;
                            let sub = &mut hb[cr0..cr0 + 512];
                            clamped_relu2_inplace(sub, clamp);
                            let q_dst = unsafe { hqp.slice(ai * d_ff_exp + cr0, 512) };
                            let sx_dst = unsafe { hsp.slice(ai * n_blk_h + c * 4, 4) };
                            let sum_dst = unsafe { hmp.slice(ai * n_blk_h + c * 4, 4) };
                            let suh_c = dv.suh_bits.map(|sb| &sb[cr0 / 32..(cr0 + 512) / 32]);
                            kernels::fitq2::Fitq2A8::finish_row_slice(sub, q_dst, sx_dst, sum_dst, 128, 128, suh_c);
                        }
                    });
                    return;
                }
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
                    let whole = kernels::fitq2::prefers_whole_matrix_dispatch_for_m(1);
                    if whole && ci != 0 {
                        return;
                    }
                    let r0 = ci * 128;
                    let (nt0, nt1) = (r0 / 16, (r0 + 128) / 16);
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
                let has_ggml_k = active.iter().any(|&(e, _)| {
                    matches!(&exps[e as usize].w, ExpWeights::Fitq2(u, d) if u.ty != kernels::TY_FITQ2 && (!matches!(u.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39) || !matches!(d.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39)))
                });
                let has_ggml_g = active.iter().any(|&(e, _)| {
                    matches!(&exps[e as usize].w, ExpWeights::Fitq2(u, d) if u.ty != kernels::TY_FITQ2 && (matches!(u.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39) || matches!(d.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39)))
                });
                let has_q4k_mix = has_ggml_k
                    || active.iter().any(|&(e, _)| {
                        matches!(
                            exps[e as usize].w,
                            ExpWeights::Q4KLay { .. }
                                | ExpWeights::Q3KLay { .. }
                                | ExpWeights::Q2KLay { .. }
                                | ExpWeights::MixedLay { .. }
                        )
                    });
                let has_q4x4_mix = has_ggml_g
                    || active.iter().any(|&(e, _)| matches!(exps[e as usize].w, ExpWeights::Q4X4 { .. }));
                let up_chunks = d_ff_exp / 512;
                let dn_chunks = lat / 128;
                let n_blk_h128 = d_ff_exp / 128;
                // Pre-prepare Fitq2A8 only for the FITQ2 subset
                let mut a8_in_list: Vec<Option<kernels::fitq2::Fitq2A8>> = (0..n_act).map(|_| None).collect();
                for (ai, &(e, _)) in active.iter().enumerate() {
                    if let ExpWeights::Fitq2(ref u, _) = exps[e as usize].w
                        && u.ty == kernels::TY_FITQ2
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
                let up_q3k_quad = nb_in * kernels::neon::Q3_LAY_BYTES;
                let dn_q3k_quad = nb_h * kernels::neon::Q3_LAY_BYTES;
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
                            ExpWeights::Q3KLay { up, .. } => {
                                let (q0, q1) = (r0 / 4, (r0 + 512) / 4);
                                let mut hb = [0.0f32; 512];
                                unsafe {
                                    kernels::neon::q3k_lay_matmul(&up[q0 * up_q3k_quad..q1 * up_q3k_quad], 512, xk_ref, 1, hb.as_mut_ptr(), 512);
                                }
                                clamped_relu2_inplace(&mut hb, clamp);
                                let mut dg = [kernels::Groups32::default(); 2];
                                let kd = unsafe { hkp.slice(ai * nb_h + ci * 2, 2) };
                                kops::q8k_quantize_one(false, false, &hb, kernels::Q8m { k: kd, g: &mut dg });
                            }
                            ExpWeights::Q2KLay { up, .. } | ExpWeights::MixedLay { up, .. } => {
                                let up_ty = match &exps[e as usize].w {
                                    ExpWeights::MixedLay { up_ty, .. } => *up_ty,
                                    _ => 10,
                                };
                                let qs = klay_quad_bytes(up_ty, nb_in);
                                let (q0, q1) = (r0 / 4, (r0 + 512) / 4);
                                let mut hb = [0.0f32; 512];
                                unsafe {
                                    klay_matmul_ty(up_ty, &up[q0 * qs..q1 * qs], 512, xk_ref, 1, hb.as_mut_ptr(), 512);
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
                            ExpWeights::Fitq2(u, d) if u.ty != kernels::TY_FITQ2 => {
                                let u_rb = u.data.len() / u.rows;
                                let mut hb = [0.0f32; 512];
                                let xv = kernels::Q8s { k: xk_ref, g: xg_ref };
                                crate::moe::dot_rows(u.ty, &u.data[r0 * u_rb..(r0 + 512) * u_rb], u_rb, xv, &mut hb);
                                clamped_relu2_inplace(&mut hb, clamp);
                                if matches!(d.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39) {
                                    let mut dk = [kernels::BlockQ8K::default(); 2];
                                    let gd = unsafe { hgp.slice(ai * nb_h + ci * 2, 2) };
                                    kops::q8k_quantize_one(false, true, &hb, kernels::Q8m { k: &mut dk, g: gd });
                                } else {
                                    let mut dg = [kernels::Groups32::default(); 2];
                                    let kd = unsafe { hkp.slice(ai * nb_h + ci * 2, 2) };
                                    kops::q8k_quantize_one(false, false, &hb, kernels::Q8m { k: kd, g: &mut dg });
                                }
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
                                    if kernels::fitq2::prefers_whole_matrix_dispatch_for_m(1) {
                                        if ci != 0 {
                                            return;
                                        }
                                        kernels::fitq2::fitq2_matmul_range(&uv, a8_in, &mut hb[..d_ff_exp], d_ff_exp, 0, uv.rows_n / 16);
                                        for c in 0..up_chunks {
                                            let cr0 = c * 512;
                                            let sub = &mut hb[cr0..cr0 + 512];
                                            clamped_relu2_inplace(sub, clamp);
                                            let q_dst = unsafe { hqp.slice(ai * d_ff_exp + cr0, 512) };
                                            let sx_dst = unsafe { hsp.slice(ai * n_blk_h128 + c * 4, 4) };
                                            let sum_dst = unsafe { hmp.slice(ai * n_blk_h128 + c * 4, 4) };
                                            let suh_c = dv.suh_bits.map(|sb| &sb[cr0 / 32..(cr0 + 512) / 32]);
                                            kernels::fitq2::Fitq2A8::finish_row_slice(sub, q_dst, sx_dst, sum_dst, 128, 128, suh_c);
                                        }
                                        return;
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
                            ExpWeights::Q3KLay { dn, .. } => {
                                let (q0, q1) = (r0 / 4, (r0 + 128) / 4);
                                let dst = unsafe { pp.slice(ai * lat + r0, 128) };
                                unsafe {
                                    kernels::neon::q3k_lay_matmul(&dn[q0 * dn_q3k_quad..q1 * dn_q3k_quad], 128, &hk_ref[ai * nb_h..(ai + 1) * nb_h], 1, dst.as_mut_ptr(), 128);
                                }
                                for v in dst.iter_mut() { *v *= wt; }
                            }
                            ExpWeights::Q2KLay { dn, .. } | ExpWeights::MixedLay { dn, .. } => {
                                let dn_ty = match &exps[e as usize].w {
                                    ExpWeights::MixedLay { dn_ty, .. } => *dn_ty,
                                    _ => 10,
                                };
                                let qs = klay_quad_bytes(dn_ty, nb_h);
                                let (q0, q1) = (r0 / 4, (r0 + 128) / 4);
                                let dst = unsafe { pp.slice(ai * lat + r0, 128) };
                                unsafe {
                                    klay_matmul_ty(dn_ty, &dn[q0 * qs..q1 * qs], 128, &hk_ref[ai * nb_h..(ai + 1) * nb_h], 1, dst.as_mut_ptr(), 128);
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
                            ExpWeights::Fitq2(_, d) if d.ty != kernels::TY_FITQ2 => {
                                let d_rb = d.data.len() / d.rows;
                                let dst = unsafe { pp.slice(ai * lat + r0, 128) };
                                let hv = if matches!(d.ty, 2 | 3 | 6 | 7 | 8 | 20 | 39) {
                                    kernels::Q8s { k: &[], g: &hg_ref[ai * nb_h..(ai + 1) * nb_h] }
                                } else {
                                    kernels::Q8s { k: &hk_ref[ai * nb_h..(ai + 1) * nb_h], g: &[] }
                                };
                                crate::moe::dot_rows(d.ty, &d.data[r0 * d_rb..(r0 + 128) * d_rb], d_rb, hv, dst);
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
                                    let whole = kernels::fitq2::prefers_whole_matrix_dispatch_for_m(1);
                                    if whole && ci != 0 {
                                        return;
                                    }
                                    let dst_full = unsafe { pp.slice(ai * lat, lat) };
                                    let (nt0, nt1) = if whole { (0, dv.rows_n / 16) } else { (r0 / 16, (r0 + 128) / 16) };
                                    kernels::fitq2::fitq2_matmul_range(&dv, &a8_h, dst_full, lat, nt0, nt1);
                                    let range = if whole { 0..lat } else { r0..r0 + 128 };
                                    for v in &mut dst_full[range] { *v *= wt; }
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
            // Fast non-TP CPU tile-split path for FITQ2 experts (shared a8_in + TL_MOE_SCRATCH, zero per-expert allocs).
            if tp_exps.is_none()
                && !kernels::fitq2::prefers_whole_matrix_dispatch_for_m(1)
                && n_act > 0
                && d_ff_exp.is_multiple_of(512)
                && lat.is_multiple_of(128)
            {
                let mut pairs: Vec<(kernels::fitq2::Fitq2View<'_>, kernels::fitq2::Fitq2View<'_>)> =
                    Vec::with_capacity(n_act);
                let mut ok = true;
                for &(e, _) in &active {
                    if let Ok((pack, shape)) = self.w.expert(group, e)
                        && shape.up.ty == kernels::TY_FITQ2
                        && shape.down.ty == kernels::TY_FITQ2
                        && let (Some(uv), Some(dv)) = (
                            kernels::fitq2::Fitq2View::parse(shape.up.of(pack)),
                            kernels::fitq2::Fitq2View::parse(shape.down.of(pack)),
                        )
                        && uv.rot_in == 128
                        && dv.rot_in == 128
                        && uv.cols_k == lat
                        && uv.rows_n == d_ff_exp
                        && dv.cols_k == d_ff_exp
                        && dv.rows_n == lat
                    {
                        pairs.push((uv, dv));
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let suh0 = pairs[0].0.suh_bits;
                    let same_up_suh = pairs.iter().all(|(uv, _)| uv.suh_bits == suh0);
                    let a8_in_list: Vec<kernels::fitq2::Fitq2A8> = if same_up_suh {
                        let mut a8 = kernels::fitq2::Fitq2A8::default();
                        a8.prepare_from_f32(&latent_in, lat, 1, lat, 128, suh0, false);
                        vec![a8]
                    } else {
                        let mut list: Vec<kernels::fitq2::Fitq2A8> =
                            (0..n_act).map(|_| kernels::fitq2::Fitq2A8::default()).collect();
                        for a8 in &mut list {
                            a8.prepare_space(1, lat, 128, false);
                        }
                        let lp = SyncPtr::new(&mut list);
                        let li = &latent_in;
                        crate::pool::par_for_token(n_act, &|ai| {
                            let a8 = unsafe { &mut *lp.at(ai) };
                            a8.prepare_from_f32(li, lat, 1, lat, 128, pairs[ai].0.suh_bits, false);
                        });
                        list
                    };
                    let up_chunks = d_ff_exp / 512;
                    let dn_chunks = lat / 128;
                    let n_blk_h = d_ff_exp / 128;
                    TL_MOE_SCRATCH.with(|cell| {
                        let mut sc = cell.borrow_mut();
                        if sc.dec_h_fq8.len() < n_act * d_ff_exp {
                            sc.dec_h_fq8.resize(n_act * d_ff_exp, 0);
                        }
                        if sc.dec_h_fsx.len() < n_act * n_blk_h {
                            sc.dec_h_fsx.resize(n_act * n_blk_h, 0.0);
                        }
                        if sc.dec_h_fsum.len() < n_act * n_blk_h {
                            sc.dec_h_fsum.resize(n_act * n_blk_h, 0);
                        }
                        if sc.dec_partials.len() < n_act * lat {
                            sc.dec_partials.resize(n_act * lat, 0.0);
                        }
                        let MoeScratch { dec_h_fq8, dec_h_fsx, dec_h_fsum, dec_partials, .. } = &mut *sc;
                        let hqp = SyncPtr::new(dec_h_fq8);
                        let hsp = SyncPtr::new(dec_h_fsx);
                        let hmp = SyncPtr::new(dec_h_fsum);
                        let a8_ref = &a8_in_list;
                        let pairs_ref = &pairs;
                        crate::pool::par_for_token(n_act * up_chunks, &|ti| {
                            let ai = ti / up_chunks;
                            let ci = ti % up_chunks;
                            let (uv, dv) = pairs_ref[ai];
                            let a8_in = &a8_ref[if same_up_suh { 0 } else { ai }];
                            let r0 = ci * 512;
                            let dn_suh_chunk = dv.suh_bits.map(|sb| &sb[r0 / 32..(r0 + 512) / 32]);
                            thread_local! {
                                static NT_H_SCRATCH: core::cell::RefCell<Vec<f32>> =
                                    const { core::cell::RefCell::new(Vec::new()) };
                            }
                            NT_H_SCRATCH.with(|c| {
                                let mut hb = c.borrow_mut();
                                if hb.len() < d_ff_exp {
                                    hb.resize(d_ff_exp, 0.0);
                                }
                                kernels::fitq2::fitq2_matmul_range(&uv, a8_in, &mut hb[..d_ff_exp], d_ff_exp, r0 / 16, (r0 + 512) / 16);
                                let sub = &mut hb[r0..r0 + 512];
                                clamped_relu2_inplace(sub, clamp);
                                let q_dst = unsafe { hqp.slice(ai * d_ff_exp + r0, 512) };
                                let sx_dst = unsafe { hsp.slice(ai * n_blk_h + ci * 4, 4) };
                                let sum_dst = unsafe { hmp.slice(ai * n_blk_h + ci * 4, 4) };
                                kernels::fitq2::Fitq2A8::finish_row_slice(sub, q_dst, sx_dst, sum_dst, 128, 128, dn_suh_chunk);
                            });
                        });
                        let pp = SyncPtr::new(&mut dec_partials[..n_act * lat]);
                        let (hq_ref, hs_ref, hm_ref) = (&*dec_h_fq8, &*dec_h_fsx, &*dec_h_fsum);
                        crate::pool::par_for_token(n_act * dn_chunks, &|ti| {
                            let ai = ti / dn_chunks;
                            let ci = ti % dn_chunks;
                            let wt = active[ai].1[0].1;
                            let dv = pairs_ref[ai].1;
                            let r0 = ci * 128;
                            thread_local! {
                                static NT_DN_A8: core::cell::RefCell<kernels::fitq2::Fitq2A8> =
                                    core::cell::RefCell::new(kernels::fitq2::Fitq2A8::default());
                            }
                            NT_DN_A8.with(|c| {
                                let mut a8_h = c.borrow_mut();
                                a8_h.prepare_space(1, d_ff_exp, 128, false);
                                a8_h.q8_linear.copy_from_slice(&hq_ref[ai * d_ff_exp..(ai + 1) * d_ff_exp]);
                                a8_h.sx.copy_from_slice(&hs_ref[ai * n_blk_h..(ai + 1) * n_blk_h]);
                                a8_h.sum_a.copy_from_slice(&hm_ref[ai * n_blk_h..(ai + 1) * n_blk_h]);
                                let dst_full = unsafe { pp.slice(ai * lat, lat) };
                                kernels::fitq2::fitq2_matmul_range(&dv, &a8_h, dst_full, lat, r0 / 16, (r0 + 128) / 16);
                                for v in &mut dst_full[r0..r0 + 128] {
                                    *v *= wt;
                                }
                            });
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
            }
            // Fallback non-TP / non-aarch64
            let mut partials = vec![0.0f32; n_act * lat];
            let mut metal_done = false;
            if tp_exps.is_none() && kernels::fitq2::prefers_whole_matrix_dispatch() {
                let mut parsed: Vec<(kernels::fitq2::Fitq2View<'_>, kernels::fitq2::Fitq2View<'_>, f32)> =
                    Vec::with_capacity(n_act);
                let mut all_ok = true;
                for ai in 0..n_act {
                    let (e, ref items) = active[ai];
                    let wt = items[0].1;
                    if let Ok((pack, shape)) = self.w.expert(group, e)
                        && shape.up.ty == kernels::TY_FITQ2
                        && shape.down.ty == kernels::TY_FITQ2
                        && let (Some(uv), Some(dv)) = (
                            kernels::fitq2::Fitq2View::parse(shape.up.of(pack)),
                            kernels::fitq2::Fitq2View::parse(shape.down.of(pack)),
                        )
                    {
                        parsed.push((uv, dv, wt));
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    let exp_refs: Vec<(
                        Option<&kernels::fitq2::Fitq2View<'_>>,
                        &kernels::fitq2::Fitq2View<'_>,
                        &kernels::fitq2::Fitq2View<'_>,
                        f32,
                    )> = parsed.iter().map(|(u, d, w)| (None, u, d, *w)).collect();
                    let mut moe_out = vec![0.0f32; lat];
                    if kernels::fitq2::fitq2_moe_m1_metal(
                        &latent_in,
                        lat,
                        d_ff_exp,
                        1,
                        clamp,
                        0.0,
                        &exp_refs,
                        &mut moe_out,
                    ) {
                        for i in 0..lat {
                            latent_out[i] += moe_out[i];
                        }
                        metal_done = true;
                    }
                }
            }
            if !metal_done {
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
        let is_tp_layer = !self.is_pp_exec()
            && (self.single_owner(lu as usize)
                || self
                    .tp
                    .as_ref()
                    .is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty()));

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
            #[cfg(feature = "hip")]
            if pending_ar.is_none()
                && kernels::fitq2::active_backend() == kernels::fitq2::Fitq2Backend::Hip
                && kernels::hip::hip_dense_enabled()
                && kernels::hip::hip_moe_sh_fuse_enabled()
            {
                let (tu_r, td_r, tl_r);
                let tu = if let Some(ref om) = self.dense_cache[lu as usize].ffn_up_shexp {
                    om.as_mat()
                } else {
                    tu_r = self.w.layer(lu, "ffn_up_shexp.weight")?;
                    Mat::of(&tu_r)
                };
                let td = if let Some(ref om) = self.dense_cache[lu as usize].ffn_down_shexp {
                    om.as_mat()
                } else {
                    td_r = self.w.layer(lu, "ffn_down_shexp.weight")?;
                    Mat::of(&td_r)
                };
                let tl = if let Some(ref om) = self.dense_cache[lu as usize].ffn_latent_up {
                    om.as_mat()
                } else {
                    tl_r = self.w.layer(lu, "ffn_latent_up.weight")?;
                    Mat::of(&tl_r)
                };
                let up_ok = (tu.ty == 8 && dm.is_multiple_of(32)) || (tu.ty == 14 && dm.is_multiple_of(256));
                let dn_ok = (td.ty == 8 && d_ff_exp_full.is_multiple_of(32)) || (td.ty == 14 && d_ff_exp_full.is_multiple_of(256));
                let lup_ok = (tl.ty == 8 && lat.is_multiple_of(32)) || (tl.ty == 14 && lat.is_multiple_of(256));
                if up_ok && dn_ok && lup_ok {
                    if let Err(err) = kernels::hip::hip_dense_moe_shared_and_up(
                        x_shared,
                        latent_out,
                        routed_norm,
                        n,
                        dm,
                        lat,
                        d_ff_exp_full,
                        tu.ty,
                        tu.data,
                        td.ty,
                        td.data,
                        tl.ty,
                        tl.data,
                        clamp,
                        self.h.rms_eps,
                        out,
                    ) {
                        panic!("HIP fused moe_shared_and_up failed: {err}");
                    }
                    return Ok(());
                }
            }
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
        let npu_sh_started = if n >= nemo_npu_min_n() && crate::npu::usable() {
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
            let tok_id = if bi < dv {
                if mtp.fitq2_draft_ids.is_empty() {
                    bi as u32
                } else {
                    mtp.fitq2_draft_ids[bi]
                }
            } else {
                mtp.noted[bi - dv]
            };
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
        if self.is_pp() && self.tp_rank() == 0 {
            if !tokens.is_empty()
                && let Some(tp) = self.tp.as_mut()
            {
                tp.comm.send_cmd(&crate::tp::TpCmd {
                    op: crate::tp::OP_PP_MTP_NOTE,
                    pos0: 0,
                    flags: 0,
                    tokens: tokens.to_vec(),
                })?;
            }
            return Ok(());
        }
        let Some(ref mut mtp) = self.mtp else { return Ok(()) };
        if mtp.fitq2_draft_q4.is_some() && !tokens.is_empty() {
            let head_t = self.w.head()?;
            if let Some(view) = kernels::fitq2::Fitq2View::parse(head_t.data) {
                let cols = view.cols_k;
                let ob = (cols / 256) * 144;
                let mut gbuf = Vec::new();
                let mut cached_g = usize::MAX;
                let mut row_q4 = vec![0u8; ob];
                for &t in tokens {
                    let t = t as usize;
                    if t >= mtp.is_noted.len() || mtp.is_noted[t] || mtp.noted.len() >= 4096 {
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
            } else if head_t.t.ty != kernels::TY_FITQ2 && kernels::dequant::block_geometry(head_t.t.ty).is_some() {
                let cols = head_t.shape().0;
                let rb = head_t.row_bytes();
                let ob = (cols / 256) * 144;
                let mut row_f = vec![0.0f32; cols];
                let mut row_q4 = vec![0u8; ob];
                for &t in tokens {
                    let t = t as usize;
                    if t >= mtp.is_noted.len() || mtp.is_noted[t] || mtp.noted.len() >= 4096 {
                        continue;
                    }
                    kernels::ops::dequantize(head_t.t.ty, &head_t.data[t * rb..(t + 1) * rb], &mut row_f);
                    quantize_row_q4_k(&row_f, &mut row_q4);
                    mtp.noted_q4.extend_from_slice(&row_q4);
                    mtp.noted.push(t as u32);
                    mtp.is_noted[t] = true;
                }
            }
        }
        Ok(())
    }

    /// Sets the first populated KV/indexer position in MTP's MQA cache (`TORC_MTP_TAIL`).
    pub fn mtp_set_kv_start(&mut self, start: usize) {
        if let Some(ref mut mtp) = self.mtp {
            mtp.mqa.kv_start = start;
        }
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
            let ehp = SyncPtr::new(&mut eh);
            let enm = &mtp.enorm;
            let hnm = &mtp.hnorm;
            each(n, &|t| {
                // SAFETY: each token `t` owns disjoint `eh[t*2*dm .. (t+1)*2*dm]`.
                let dst = unsafe { ehp.slice(t * 2 * dm, 2 * dm) };
                kops::dequantize(emb.t.ty, &raw[t * rb..(t + 1) * rb], &mut dst[..dm]);
                rms_norm_inplace(&mut dst[..dm], enm, eps);
                rms_norm(&mut dst[dm..2 * dm], &h_rows[t * dm..(t + 1) * dm], hnm, eps);
            });
            let mut x = vec![0.0f32; n * dm];
            if let Some(ref om) = self.dense_cache[lu as usize].mtp_eh_proj {
                mm_group(&mut [(om.as_mat(), &mut x)], &eh, 2 * dm, n);
            } else {
                let t_eh = self.w.layer(lu, "nextn.eh_proj.weight")?;
                mm_group(&mut [(Mat::of(&t_eh), &mut x)], &eh, 2 * dm, n);
            }
            let mut cur = vec![0.0f32; n * dm];
            let cp = SyncPtr::new(&mut cur);
            let anm = &mtp.attn_norm;
            each(n, &|t| {
                // SAFETY: disjoint `[t*dm .. (t+1)*dm]`.
                rms_norm(unsafe { cp.slice(t * dm, dm) }, &x[t * dm..(t + 1) * dm], anm, eps);
            });
            let hd = self.h.head_dim;
            let idim = self.h.idx_head_dim;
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
            let mut k = vec![0.0f32; n * hd];
            let mut v = vec![0.0f32; n * hd];
            let mut ik = vec![0.0f32; n * idim];
            if t_ik.t.ty != 0 {
                mm_group(&mut [(mk, &mut k), (mv, &mut v), (Mat::of(&t_ik), &mut ik)], &cur, dm, n);
            } else {
                mm_group(&mut [(mk, &mut k), (mv, &mut v)], &cur, dm, n);
                mm_any(&t_ik, &cur, &mut ik, n);
            }
            for t in 0..n {
                mtp.mqa.kv.put_row(0, pos0 as usize + t, hd, &k[t * hd..(t + 1) * hd], &v[t * hd..(t + 1) * hd]);
            }
            if n >= 16 {
                let ik_dst = SyncPtr::new(&mut mtp.mqa.idx_k);
                let iks_dst = SyncPtr::new(&mut mtp.mqa.idx_ks);
                let ln_eps = self.h.ln_eps;
                let ikn = &mtp.idx_k_norm;
                let iknb = &mtp.idx_k_norm_b;
                let p0 = pos0 as usize;
                each(n, &|t| {
                    let mut ik_n = [0.0f32; 256];
                    let sl = &mut ik_n[..idim];
                    layer_norm(sl, &ik[t * idim..(t + 1) * idim], ikn, iknb, ln_eps);
                    let pos = p0 + t;
                    let sc = quant8(sl, unsafe { ik_dst.slice(pos * idim, idim) });
                    unsafe { *iks_dst.at(pos) = sc };
                });
            } else {
                let mut ik_n = vec![0.0f32; idim];
                for t in 0..n {
                    layer_norm(&mut ik_n, &ik[t * idim..(t + 1) * idim], &mtp.idx_k_norm, &mtp.idx_k_norm_b, self.h.ln_eps);
                    mtp.mqa.put_idx_k(pos0 as usize + t, &ik_n);
                }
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
        let pack_m = if fitq2_batch_exact() { m > 8 } else { m > 1 };
        let uv = kernels::fitq2::Fitq2View::parse(up.data).expect("FTQ2 up");
        let dv = kernels::fitq2::Fitq2View::parse(down.data).expect("FTQ2 down");
        let mut a8_in = kernels::fitq2::Fitq2A8::default();
        a8_in.prepare_from_f32(x, d_in, m, uv.cols_k, uv.rot_in, uv.suh_bits, pack_m);
        kernels::fitq2::fitq2_matmul_range(&uv, &a8_in, h, d_ff, 0, uv.rows_n / 16);
        clamped_relu2_inplace(&mut h[..m * d_ff], clamp);
        let mut a8_h = kernels::fitq2::Fitq2A8::default();
        a8_h.prepare_from_f32(h, d_ff, m, dv.cols_k, dv.rot_in, dv.suh_bits, pack_m);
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

#[inline]
fn nemo_hc_fuse() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !crate::switches::is("TORC_NEMO_HC_FUSE", "0"));
    *ON
}

#[inline]
fn nemo_npu_min_n() -> usize {
    static MIN_N: std::sync::LazyLock<usize> =
        std::sync::LazyLock::new(|| crate::switches::num::<usize>("TORC_NPU_MIN_N").unwrap_or(64).max(1));
    *MIN_N
}

#[inline]
fn tp_shard_shexp() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::is("TORC_TP_SHARD_SHEXP", "1"));
    *ON
}

#[inline]
fn tp_adaptive_ffn() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !crate::switches::is("TORC_TP_ADAPTIVE_FFN", "0"));
    *ON
}

#[inline]
fn tp_adaptive_mqa() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !crate::switches::is("TORC_TP_ADAPTIVE_MQA", "0"));
    *ON
}

#[inline]
fn fitq2_batch_exact() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !crate::switches::is("TORC_FITQ2_BATCH_EXACT", "0"));
    *ON
}

#[inline]
fn nemo_shexp_overlap() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !crate::switches::is("TORC_NEMO_SHEXP_OVERLAP", "0"));
    *ON
}

#[inline]
fn nemo_gdp_s1_overlap() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| !crate::switches::is("TORC_NEMO_GDP_S1_OVERLAP", "0"));
    *ON
}

#[inline]
fn nemo_flat_mqa_exact() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::is("TORC_NEMO_FLAT_MQA_EXACT", "1"));
    *ON
}

/// Single-sweep 8-head ARMv8.6 `SMMLA` flat MQA helper (`Q8_0` 32-dim query sub-blocks + `Q8_0` 8-pick softmax sub-blocks).
/// Reads each selected `i8` K row and each non-underflowed `i8` V row ONCE across all 8 heads simultaneously!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "i8mm")]
#[allow(clippy::too_many_arguments)]
unsafe fn flat_mqa_pass_8h_i8mm(
    k_base: *const i8,
    v_base: *const i8,
    ks_base: *const f32,
    vs_base: *const f32,
    qt_h0: *const f32,
    hd: usize,
    scale: f32,
    picks: &[u32],
    sc_interleaved: &mut [f32],
    ot_h0: *mut f32,
) {
    use core::arch::aarch64::*;
    let top_k = picks.len();
    let nb32 = hd / 32;
    debug_assert!(hd <= 256 && hd.is_multiple_of(32) && sc_interleaved.len() >= 8 * top_k);

    unsafe {
        // 1. Quantize 8 query heads in 32-dim Q8_0 sub-blocks & pre-pack into 4 SMMLA head-pair tiles (`2 KiB` L1 stack).
        let mut q_sc = [[0.0f32; 8]; 8]; // [sb][head 0..8]
        let mut qi8 = [[0i8; 256]; 8];
        for hr in 0..8 {
            let qrow = qt_h0.add(hr * hd);
            for sb in 0..nb32 {
                let d0 = sb * 32;
                let mut vmax = vdupq_n_f32(0.0);
                for u in (0..32).step_by(4) {
                    vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(qrow.add(d0 + u))));
                }
                let amax = vmaxvq_f32(vmax);
                q_sc[sb][hr] = amax * (1.0 / 127.0);
                let inv = vdupq_n_f32(if amax > 0.0 { 127.0 / amax } else { 0.0 });
                for u in (0..32).step_by(16) {
                    let f0 = vmulq_f32(vld1q_f32(qrow.add(d0 + u)), inv);
                    let f1 = vmulq_f32(vld1q_f32(qrow.add(d0 + u + 4)), inv);
                    let f2 = vmulq_f32(vld1q_f32(qrow.add(d0 + u + 8)), inv);
                    let f3 = vmulq_f32(vld1q_f32(qrow.add(d0 + u + 12)), inv);
                    let s0 = vqmovn_s32(vcvtnq_s32_f32(f0));
                    let s1 = vqmovn_s32(vcvtnq_s32_f32(f1));
                    let s2 = vqmovn_s32(vcvtnq_s32_f32(f2));
                    let s3 = vqmovn_s32(vcvtnq_s32_f32(f3));
                    let b01 = vqmovn_s16(vcombine_s16(s0, s1));
                    let b23 = vqmovn_s16(vcombine_s16(s2, s3));
                    vst1q_s8(qi8[hr].as_mut_ptr().add(d0 + u), vcombine_s8(b01, b23));
                }
            }
        }
        let mut qp_mm = [[[vdupq_n_s8(0); 4]; 8]; 4]; // [hp 0..4][sb 0..8][k 0..4]
        for hp in 0..4 {
            let pa = qi8[2 * hp].as_ptr();
            let pb = qi8[2 * hp + 1].as_ptr();
            for sb in 0..nb32 {
                let d0 = sb * 32;
                let a0 = vreinterpretq_s64_s8(vld1q_s8(pa.add(d0)));
                let b0 = vreinterpretq_s64_s8(vld1q_s8(pb.add(d0)));
                qp_mm[hp][sb][0] = vreinterpretq_s8_s64(vzip1q_s64(a0, b0));
                qp_mm[hp][sb][1] = vreinterpretq_s8_s64(vzip2q_s64(a0, b0));
                let a1 = vreinterpretq_s64_s8(vld1q_s8(pa.add(d0 + 16)));
                let b1 = vreinterpretq_s64_s8(vld1q_s8(pb.add(d0 + 16)));
                qp_mm[hp][sb][2] = vreinterpretq_s8_s64(vzip1q_s64(a1, b1));
                qp_mm[hp][sb][3] = vreinterpretq_s8_s64(vzip2q_s64(a1, b1));
            }
        }

        // 2. Single-sweep Q·K across all 8 heads, 2 picks per SMMLA pass (`K[pos]` read ONCE!).
        let scp = sc_interleaved.as_mut_ptr();
        let mut vmax03 = vdupq_n_f32(f32::NEG_INFINITY);
        let mut vmax47 = vdupq_n_f32(f32::NEG_INFINITY);
        let mut pi = 0usize;
        while pi + 2 <= top_k {
            let p0 = *picks.get_unchecked(pi) as usize;
            let p1 = *picks.get_unchecked(pi + 1) as usize;
            if pi + 6 < top_k {
                let pf0 = k_base.add((*picks.get_unchecked(pi + 6) as usize) * hd);
                let pf1 = k_base.add((*picks.get_unchecked(pi + 7.min(top_k - 1)) as usize) * hd);
                core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) pf0, options(nostack, preserves_flags));
                core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) pf1, options(nostack, preserves_flags));
            }
            let kp0 = k_base.add(p0 * hd);
            let kp1 = k_base.add(p1 * hd);
            let mut f0_03 = vdupq_n_f32(0.0);
            let mut f0_47 = vdupq_n_f32(0.0);
            let mut f1_03 = vdupq_n_f32(0.0);
            let mut f1_47 = vdupq_n_f32(0.0);
            for sb in 0..nb32 {
                let d0 = sb * 32;
                let ka0 = vreinterpretq_s64_s8(vld1q_s8(kp0.add(d0)));
                let kb0 = vreinterpretq_s64_s8(vld1q_s8(kp1.add(d0)));
                let kv0 = vreinterpretq_s8_s64(vzip1q_s64(ka0, kb0));
                let kv1 = vreinterpretq_s8_s64(vzip2q_s64(ka0, kb0));
                let ka1 = vreinterpretq_s64_s8(vld1q_s8(kp0.add(d0 + 16)));
                let kb1 = vreinterpretq_s64_s8(vld1q_s8(kp1.add(d0 + 16)));
                let kv2 = vreinterpretq_s8_s64(vzip1q_s64(ka1, kb1));
                let kv3 = vreinterpretq_s8_s64(vzip2q_s64(ka1, kb1));

                let mut acc = [vdupq_n_s32(0); 4];
                for hp in 0..4 {
                    let qm = &qp_mm[hp][sb];
                    let s = smmla_s32(vdupq_n_s32(0), qm[0], kv0);
                    let s = smmla_s32(s, qm[1], kv1);
                    let s = smmla_s32(s, qm[2], kv2);
                    acc[hp] = smmla_s32(s, qm[3], kv3);
                }
                let qsc03 = vld1q_f32(q_sc[sb].as_ptr());
                let qsc47 = vld1q_f32(q_sc[sb].as_ptr().add(4));
                f0_03 = vfmaq_f32(f0_03, vcvtq_f32_s32(vuzp1q_s32(acc[0], acc[1])), qsc03);
                f1_03 = vfmaq_f32(f1_03, vcvtq_f32_s32(vuzp2q_s32(acc[0], acc[1])), qsc03);
                f0_47 = vfmaq_f32(f0_47, vcvtq_f32_s32(vuzp1q_s32(acc[2], acc[3])), qsc47);
                f1_47 = vfmaq_f32(f1_47, vcvtq_f32_s32(vuzp2q_s32(acc[2], acc[3])), qsc47);
            }
            let sf0 = vdupq_n_f32(scale * (*ks_base.add(p0)));
            let sf1 = vdupq_n_f32(scale * (*ks_base.add(p1)));
            let s0_03 = vmulq_f32(f0_03, sf0);
            let s0_47 = vmulq_f32(f0_47, sf0);
            let s1_03 = vmulq_f32(f1_03, sf1);
            let s1_47 = vmulq_f32(f1_47, sf1);
            vmax03 = vmaxq_f32(vmax03, vmaxq_f32(s0_03, s1_03));
            vmax47 = vmaxq_f32(vmax47, vmaxq_f32(s0_47, s1_47));
            vst1q_f32(scp.add(pi * 8), s0_03);
            vst1q_f32(scp.add(pi * 8 + 4), s0_47);
            vst1q_f32(scp.add((pi + 1) * 8), s1_03);
            vst1q_f32(scp.add((pi + 1) * 8 + 4), s1_47);
            pi += 2;
        }
        if pi < top_k {
            let p0 = *picks.get_unchecked(pi) as usize;
            let kp0 = k_base.add(p0 * hd);
            let mut f0_03 = vdupq_n_f32(0.0);
            let mut f0_47 = vdupq_n_f32(0.0);
            for sb in 0..nb32 {
                let d0 = sb * 32;
                let ka0 = vreinterpretq_s64_s8(vld1q_s8(kp0.add(d0)));
                let kv0 = vreinterpretq_s8_s64(vzip1q_s64(ka0, ka0));
                let kv1 = vreinterpretq_s8_s64(vzip2q_s64(ka0, ka0));
                let ka1 = vreinterpretq_s64_s8(vld1q_s8(kp0.add(d0 + 16)));
                let kv2 = vreinterpretq_s8_s64(vzip1q_s64(ka1, ka1));
                let kv3 = vreinterpretq_s8_s64(vzip2q_s64(ka1, ka1));
                let mut acc = [vdupq_n_s32(0); 4];
                for hp in 0..4 {
                    let qm = &qp_mm[hp][sb];
                    let s = smmla_s32(vdupq_n_s32(0), qm[0], kv0);
                    let s = smmla_s32(s, qm[1], kv1);
                    let s = smmla_s32(s, qm[2], kv2);
                    acc[hp] = smmla_s32(s, qm[3], kv3);
                }
                let qsc03 = vld1q_f32(q_sc[sb].as_ptr());
                let qsc47 = vld1q_f32(q_sc[sb].as_ptr().add(4));
                f0_03 = vfmaq_f32(f0_03, vcvtq_f32_s32(vuzp1q_s32(acc[0], acc[1])), qsc03);
                f0_47 = vfmaq_f32(f0_47, vcvtq_f32_s32(vuzp1q_s32(acc[2], acc[3])), qsc47);
            }
            let sf0 = vdupq_n_f32(scale * (*ks_base.add(p0)));
            let s0_03 = vmulq_f32(f0_03, sf0);
            let s0_47 = vmulq_f32(f0_47, sf0);
            vmax03 = vmaxq_f32(vmax03, s0_03);
            vmax47 = vmaxq_f32(vmax47, s0_47);
            vst1q_f32(scp.add(pi * 8), s0_03);
            vst1q_f32(scp.add(pi * 8 + 4), s0_47);
        }

        // 3. Softmax & fold `v_scale[pos]` + `1 / sum[h]`.
        let mut m_arr = [0.0f32; 8];
        vst1q_f32(m_arr.as_mut_ptr(), vmax03);
        vst1q_f32(m_arr.as_mut_ptr().add(4), vmax47);
        let mut sums = [0.0f32; 8];
        for p_idx in 0..top_k {
            let vs = *vs_base.add(*picks.get_unchecked(p_idx) as usize);
            let row = scp.add(p_idx * 8);
            for hr in 0..8 {
                let e = crate::act::expf(*row.add(hr) - m_arr[hr]);
                sums[hr] += e;
                *row.add(hr) = e * vs;
            }
        }
        let inv_sums: [f32; 8] = core::array::from_fn(|hr| if sums[hr] > 0.0 { 1.0 / sums[hr] } else { 0.0 });

        // 4. Single-sweep P·V across 8 heads × 8 picks at a time via SMMLA (`V[pos]` read ONCE, exact-zero blocks skipped!).
        let mut pb = 0usize;
        while pb + 8 <= top_k {
            if pb + 16 <= top_k {
                for j in 0..4 {
                    let pfp = v_base.add((*picks.get_unchecked(pb + 8 + j * 2) as usize) * hd);
                    core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) pfp, options(nostack, preserves_flags));
                }
            }
            let mut w_blk = [[0.0f32; 8]; 8]; // [hr][j 0..8]
            let mut amax = [0.0f32; 8];
            let mut any_max = 0.0f32;
            for j in 0..8 {
                let row = scp.add((pb + j) * 8);
                for hr in 0..8 {
                    let v = (*row.add(hr)) * inv_sums[hr];
                    w_blk[hr][j] = v;
                    let a = v.abs();
                    if a > amax[hr] {
                        amax[hr] = a;
                    }
                }
            }
            for &a in &amax {
                if a > any_max {
                    any_max = a;
                }
            }
            if any_max > 0.0 {
                let mut wi8 = [[0i8; 8]; 8];
                let mut ws = [0.0f32; 8];
                for hr in 0..8 {
                    let a = amax[hr];
                    ws[hr] = a * (1.0 / 127.0);
                    let inv = if a > 0.0 { 127.0 / a } else { 0.0 };
                    for j in 0..8 {
                        wi8[hr][j] = (w_blk[hr][j] * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
                let mut w_pack = [vdupq_n_s8(0); 4];
                for hp in 0..4 {
                    let lo = vld1_s8(wi8[2 * hp].as_ptr());
                    let hi = vld1_s8(wi8[2 * hp + 1].as_ptr());
                    w_pack[hp] = vcombine_s8(lo, hi);
                }
                let vp: [*const i8; 8] = core::array::from_fn(|j| v_base.add((*picks.get_unchecked(pb + j) as usize) * hd));
                let mut d = 0usize;
                while d < hd {
                    let r0 = vld1q_s8(vp[0].add(d));
                    let r1 = vld1q_s8(vp[1].add(d));
                    let r2 = vld1q_s8(vp[2].add(d));
                    let r3 = vld1q_s8(vp[3].add(d));
                    let r4 = vld1q_s8(vp[4].add(d));
                    let r5 = vld1q_s8(vp[5].add(d));
                    let r6 = vld1q_s8(vp[6].add(d));
                    let r7 = vld1q_s8(vp[7].add(d));

                    // 3-level NEON transpose of 8 rows x 16 cols -> 8 SMMLA B-tiles `[col_{2k}[0..8], col_{2k+1}[0..8]]`.
                    let t0_lo = vreinterpretq_s16_s8(vzip1q_s8(r0, r1));
                    let t0_hi = vreinterpretq_s16_s8(vzip2q_s8(r0, r1));
                    let t1_lo = vreinterpretq_s16_s8(vzip1q_s8(r2, r3));
                    let t1_hi = vreinterpretq_s16_s8(vzip2q_s8(r2, r3));
                    let t2_lo = vreinterpretq_s16_s8(vzip1q_s8(r4, r5));
                    let t2_hi = vreinterpretq_s16_s8(vzip2q_s8(r4, r5));
                    let t3_lo = vreinterpretq_s16_s8(vzip1q_s8(r6, r7));
                    let t3_hi = vreinterpretq_s16_s8(vzip2q_s8(r6, r7));

                    let u0 = vreinterpretq_s32_s16(vzip1q_s16(t0_lo, t1_lo));
                    let u1 = vreinterpretq_s32_s16(vzip2q_s16(t0_lo, t1_lo));
                    let u2 = vreinterpretq_s32_s16(vzip1q_s16(t0_hi, t1_hi));
                    let u3 = vreinterpretq_s32_s16(vzip2q_s16(t0_hi, t1_hi));
                    let v0 = vreinterpretq_s32_s16(vzip1q_s16(t2_lo, t3_lo));
                    let v1 = vreinterpretq_s32_s16(vzip2q_s16(t2_lo, t3_lo));
                    let v2 = vreinterpretq_s32_s16(vzip1q_s16(t2_hi, t3_hi));
                    let v3 = vreinterpretq_s32_s16(vzip2q_s16(t2_hi, t3_hi));

                    let b_tiles = [
                        vreinterpretq_s8_s32(vzip1q_s32(u0, v0)),
                        vreinterpretq_s8_s32(vzip2q_s32(u0, v0)),
                        vreinterpretq_s8_s32(vzip1q_s32(u1, v1)),
                        vreinterpretq_s8_s32(vzip2q_s32(u1, v1)),
                        vreinterpretq_s8_s32(vzip1q_s32(u2, v2)),
                        vreinterpretq_s8_s32(vzip2q_s32(u2, v2)),
                        vreinterpretq_s8_s32(vzip1q_s32(u3, v3)),
                        vreinterpretq_s8_s32(vzip2q_s32(u3, v3)),
                    ];

                    for hp in 0..4 {
                        let wp = w_pack[hp];
                        let wsa = vdupq_n_f32(ws[2 * hp]);
                        let wsb = vdupq_n_f32(ws[2 * hp + 1]);
                        let opa = ot_h0.add((2 * hp) * hd + d);
                        let opb = ot_h0.add((2 * hp + 1) * hd + d);
                        for m in 0..4 {
                            let c0 = smmla_s32(vdupq_n_s32(0), wp, b_tiles[2 * m]);
                            let c1 = smmla_s32(vdupq_n_s32(0), wp, b_tiles[2 * m + 1]);
                            let ia = vcombine_s32(vget_low_s32(c0), vget_low_s32(c1));
                            let ib = vcombine_s32(vget_high_s32(c0), vget_high_s32(c1));
                            vst1q_f32(opa.add(4 * m), vfmaq_f32(vld1q_f32(opa.add(4 * m)), vcvtq_f32_s32(ia), wsa));
                            vst1q_f32(opb.add(4 * m), vfmaq_f32(vld1q_f32(opb.add(4 * m)), vcvtq_f32_s32(ib), wsb));
                        }
                    }
                    d += 16;
                }
            }
            pb += 8;
        }
        while pb < top_k {
            let pos = *picks.get_unchecked(pb) as usize;
            let vp = v_base.add(pos * hd);
            let row = scp.add(pb * 8);
            for hr in 0..8 {
                let w = (*row.add(hr)) * inv_sums[hr];
                if w == 0.0 {
                    continue;
                }
                let op = ot_h0.add(hr * hd);
                for d in 0..hd {
                    *op.add(d) += w * (*vp.add(d) as f32);
                }
            }
            pb += 1;
        }
    }
}

/// Lossless / `SMMLA` flat `O(top_k)` NEON MQA kernel for `KvFmt::I8` (`n_kv = 1`, `hd % 16 == 0`).
/// Scores 8 query heads per pass via ARMv8.6 `SMMLA` (`flat_mqa_pass_8h_i8mm`) or 4 query heads in FP32 NEON
/// (`TORC_NEMO_FLAT_MQA_EXACT=1`), reading each selected `i8` K and V row once without `sel_rows` page scans.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn run_flat_mqa_selected_i8(
    kv: &crate::layers::attn::KvCache,
    q: &[f32],
    nh: usize,
    hd: usize,
    scale: f32,
    n_sel: usize,
    top_k: usize,
    sel_pos: &mut [u32],
    out: &mut [f32],
) {
    use core::arch::aarch64::*;
    let qd = nh * hd;
    debug_assert!(hd.is_multiple_of(16) && q.len() >= n_sel * qd && out.len() >= n_sel * qd && sel_pos.len() >= n_sel * top_k);
    let sp_ptr = SyncPtr::new(sel_pos);
    let op_ptr = SyncPtr::new(out);
    let use_i8mm = has_i8mm() && hd <= 256 && hd.is_multiple_of(32) && !nemo_flat_mqa_exact();

    each(n_sel, &|t| {
        let k_base = kv.k.as_ptr();
        let v_base = kv.v.as_ptr();
        let ks_base = kv.k_scale.as_ptr();
        let vs_base = kv.v_scale.as_ptr();
        // SAFETY: each token `t` owns disjoint `t * top_k .. (t + 1) * top_k` and `t * qd .. (t + 1) * qd`.
        let picks = unsafe { sp_ptr.slice(t * top_k, top_k) };
        picks.sort_unstable();
        let qt = &q[t * qd..(t + 1) * qd];
        let ot = unsafe { op_ptr.slice(t * qd, qd) };
        ot.fill(0.0);

        thread_local! {
            static TL_FLAT_SC: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
        }
        TL_FLAT_SC.with(|cell| {
            let mut sc = cell.borrow_mut();
            let need_sc = 8 * top_k;
            if sc.len() < need_sc {
                sc.resize(need_sc, 0.0);
            }
            let mut h0 = 0usize;
            if use_i8mm {
                while h0 + 8 <= nh {
                    unsafe {
                        flat_mqa_pass_8h_i8mm(
                            k_base,
                            v_base,
                            ks_base,
                            vs_base,
                            qt.as_ptr().add(h0 * hd),
                            hd,
                            scale,
                            picks,
                            &mut sc[..8 * top_k],
                            ot.as_mut_ptr().add(h0 * hd),
                        );
                    }
                    h0 += 8;
                }
            }
            while h0 + 4 <= nh {
                unsafe {
                    let qp0 = qt.as_ptr().add(h0 * hd);
                    let qp1 = qp0.add(hd);
                    let qp2 = qp1.add(hd);
                    let qp3 = qp2.add(hd);
                    let sc0 = sc.as_mut_ptr();
                    let sc1 = sc0.add(top_k);
                    let sc2 = sc1.add(top_k);
                    let sc3 = sc2.add(top_k);
                    let (mut m0, mut m1, mut m2, mut m3) =
                        (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);

                    for pi in 0..top_k {
                        let pos = *picks.get_unchecked(pi) as usize;
                        if pi + 4 < top_k {
                            let pf_pos = *picks.get_unchecked(pi + 4) as usize;
                            let pfp = k_base.add(pf_pos * hd);
                            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) pfp, options(nostack, preserves_flags));
                        }
                        let kp = k_base.add(pos * hd);
                        let (mut a0, mut a1, mut a2, mut a3) =
                            (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                        let mut d = 0usize;
                        while d < hd {
                            let kb = vld1q_s8(kp.add(d));
                            let kl = vmovl_s8(vget_low_s8(kb));
                            let kh = vmovl_high_s8(kb);
                            let kf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(kl)));
                            let kf1 = vcvtq_f32_s32(vmovl_high_s16(kl));
                            let kf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(kh)));
                            let kf3 = vcvtq_f32_s32(vmovl_high_s16(kh));

                            a0 = vfmaq_f32(a0, vld1q_f32(qp0.add(d)), kf0);
                            a0 = vfmaq_f32(a0, vld1q_f32(qp0.add(d + 4)), kf1);
                            a0 = vfmaq_f32(a0, vld1q_f32(qp0.add(d + 8)), kf2);
                            a0 = vfmaq_f32(a0, vld1q_f32(qp0.add(d + 12)), kf3);

                            a1 = vfmaq_f32(a1, vld1q_f32(qp1.add(d)), kf0);
                            a1 = vfmaq_f32(a1, vld1q_f32(qp1.add(d + 4)), kf1);
                            a1 = vfmaq_f32(a1, vld1q_f32(qp1.add(d + 8)), kf2);
                            a1 = vfmaq_f32(a1, vld1q_f32(qp1.add(d + 12)), kf3);

                            a2 = vfmaq_f32(a2, vld1q_f32(qp2.add(d)), kf0);
                            a2 = vfmaq_f32(a2, vld1q_f32(qp2.add(d + 4)), kf1);
                            a2 = vfmaq_f32(a2, vld1q_f32(qp2.add(d + 8)), kf2);
                            a2 = vfmaq_f32(a2, vld1q_f32(qp2.add(d + 12)), kf3);

                            a3 = vfmaq_f32(a3, vld1q_f32(qp3.add(d)), kf0);
                            a3 = vfmaq_f32(a3, vld1q_f32(qp3.add(d + 4)), kf1);
                            a3 = vfmaq_f32(a3, vld1q_f32(qp3.add(d + 8)), kf2);
                            a3 = vfmaq_f32(a3, vld1q_f32(qp3.add(d + 12)), kf3);
                            d += 16;
                        }
                        let sf = scale * (*ks_base.add(pos));
                        let s0 = vaddvq_f32(a0) * sf;
                        let s1 = vaddvq_f32(a1) * sf;
                        let s2 = vaddvq_f32(a2) * sf;
                        let s3 = vaddvq_f32(a3) * sf;
                        *sc0.add(pi) = s0;
                        *sc1.add(pi) = s1;
                        *sc2.add(pi) = s2;
                        *sc3.add(pi) = s3;
                        if s0 > m0 { m0 = s0; }
                        if s1 > m1 { m1 = s1; }
                        if s2 > m2 { m2 = s2; }
                        if s3 > m3 { m3 = s3; }
                    }

                    let (mut sum0, mut sum1, mut sum2, mut sum3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for pi in 0..top_k {
                        let vs = *vs_base.add(*picks.get_unchecked(pi) as usize);
                        let e0 = crate::act::expf(*sc0.add(pi) - m0);
                        let e1 = crate::act::expf(*sc1.add(pi) - m1);
                        let e2 = crate::act::expf(*sc2.add(pi) - m2);
                        let e3 = crate::act::expf(*sc3.add(pi) - m3);
                        sum0 += e0;
                        sum1 += e1;
                        sum2 += e2;
                        sum3 += e3;
                        *sc0.add(pi) = e0 * vs;
                        *sc1.add(pi) = e1 * vs;
                        *sc2.add(pi) = e2 * vs;
                        *sc3.add(pi) = e3 * vs;
                    }

                    let op0 = ot.as_mut_ptr().add(h0 * hd);
                    let op1 = op0.add(hd);
                    let op2 = op1.add(hd);
                    let op3 = op2.add(hd);
                    for pi in 0..top_k {
                        let pos = *picks.get_unchecked(pi) as usize;
                        if pi + 4 < top_k {
                            let pf_pos = *picks.get_unchecked(pi + 4) as usize;
                            let pfp = v_base.add(pf_pos * hd);
                            core::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) pfp, options(nostack, preserves_flags));
                        }
                        let vp = v_base.add(pos * hd);
                        let w0 = vdupq_n_f32(*sc0.add(pi));
                        let w1 = vdupq_n_f32(*sc1.add(pi));
                        let w2 = vdupq_n_f32(*sc2.add(pi));
                        let w3 = vdupq_n_f32(*sc3.add(pi));
                        let mut d = 0usize;
                        while d < hd {
                            let vb = vld1q_s8(vp.add(d));
                            let vl = vmovl_s8(vget_low_s8(vb));
                            let vh = vmovl_high_s8(vb);
                            let vf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vl)));
                            let vf1 = vcvtq_f32_s32(vmovl_high_s16(vl));
                            let vf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(vh)));
                            let vf3 = vcvtq_f32_s32(vmovl_high_s16(vh));

                            vst1q_f32(op0.add(d), vfmaq_f32(vld1q_f32(op0.add(d)), vf0, w0));
                            vst1q_f32(op0.add(d + 4), vfmaq_f32(vld1q_f32(op0.add(d + 4)), vf1, w0));
                            vst1q_f32(op0.add(d + 8), vfmaq_f32(vld1q_f32(op0.add(d + 8)), vf2, w0));
                            vst1q_f32(op0.add(d + 12), vfmaq_f32(vld1q_f32(op0.add(d + 12)), vf3, w0));

                            vst1q_f32(op1.add(d), vfmaq_f32(vld1q_f32(op1.add(d)), vf0, w1));
                            vst1q_f32(op1.add(d + 4), vfmaq_f32(vld1q_f32(op1.add(d + 4)), vf1, w1));
                            vst1q_f32(op1.add(d + 8), vfmaq_f32(vld1q_f32(op1.add(d + 8)), vf2, w1));
                            vst1q_f32(op1.add(d + 12), vfmaq_f32(vld1q_f32(op1.add(d + 12)), vf3, w1));

                            vst1q_f32(op2.add(d), vfmaq_f32(vld1q_f32(op2.add(d)), vf0, w2));
                            vst1q_f32(op2.add(d + 4), vfmaq_f32(vld1q_f32(op2.add(d + 4)), vf1, w2));
                            vst1q_f32(op2.add(d + 8), vfmaq_f32(vld1q_f32(op2.add(d + 8)), vf2, w2));
                            vst1q_f32(op2.add(d + 12), vfmaq_f32(vld1q_f32(op2.add(d + 12)), vf3, w2));

                            vst1q_f32(op3.add(d), vfmaq_f32(vld1q_f32(op3.add(d)), vf0, w3));
                            vst1q_f32(op3.add(d + 4), vfmaq_f32(vld1q_f32(op3.add(d + 4)), vf1, w3));
                            vst1q_f32(op3.add(d + 8), vfmaq_f32(vld1q_f32(op3.add(d + 8)), vf2, w3));
                            vst1q_f32(op3.add(d + 12), vfmaq_f32(vld1q_f32(op3.add(d + 12)), vf3, w3));
                            d += 16;
                        }
                    }

                    for (op, sum) in [(op0, sum0), (op1, sum1), (op2, sum2), (op3, sum3)] {
                        let inv = vdupq_n_f32(if sum > 0.0 { 1.0 / sum } else { 0.0 });
                        let mut d = 0usize;
                        while d < hd {
                            vst1q_f32(op.add(d), vmulq_f32(vld1q_f32(op.add(d)), inv));
                            d += 4;
                        }
                    }
                }
                h0 += 4;
            }
            while h0 < nh {
                let qp0 = &qt[h0 * hd..(h0 + 1) * hd];
                let sc0 = &mut sc[..top_k];
                let mut m0 = f32::NEG_INFINITY;
                for (pi, &pos_u) in picks.iter().enumerate() {
                    let pos = pos_u as usize;
                    let kr = &kv.k[pos * hd..(pos + 1) * hd];
                    let dot: f32 = qp0.iter().zip(kr.iter()).map(|(&a, &b)| a * (b as f32)).sum();
                    let s0 = dot * scale * kv.k_scale[pos];
                    sc0[pi] = s0;
                    if s0 > m0 { m0 = s0; }
                }
                let mut sum0 = 0.0f32;
                for (pi, &pos_u) in picks.iter().enumerate() {
                    let e0 = crate::act::expf(sc0[pi] - m0);
                    sum0 += e0;
                    sc0[pi] = e0 * kv.v_scale[pos_u as usize];
                }
                let oh = &mut ot[h0 * hd..(h0 + 1) * hd];
                for (pi, &pos_u) in picks.iter().enumerate() {
                    let pos = pos_u as usize;
                    let vr = &kv.v[pos * hd..(pos + 1) * hd];
                    let w = sc0[pi];
                    for d in 0..hd {
                        oh[d] += w * (vr[d] as f32);
                    }
                }
                if sum0 > 0.0 {
                    let inv = 1.0 / sum0;
                    for v in oh.iter_mut() {
                        *v *= inv;
                    }
                }
                h0 += 1;
            }
        });
    });
}

#[inline]
fn nemo_idx_shard() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::is("TORC_NEMO_IDX_SHARD", "1"));
    *ON
}

#[inline]
fn dflash_tap_cur() -> bool {
    static ON: std::sync::LazyLock<bool> =
        std::sync::LazyLock::new(|| crate::switches::is("TORC_DFLASH_TAP", "cur"));
    *ON
}

/// Stack-routed, L2-tiled `0-ULP` batch-invariant MoE expert executor for `1 <= n <= 8` tokens.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
fn run_routed_small_batch_zero_ulp(
    exps: &[ExpSlot],
    latent_in: &[f32],
    pair_exp: &[u32],
    pair_wt: &[f32],
    n: usize,
    k_used: usize,
    lat: usize,
    d_ff_exp: usize,
    clamp: f32,
    latent_out: &mut [f32],
) {
    #[derive(Clone, Copy)]
    struct RouteGroup {
        exp: u32,
        cnt: u8,
        pairs: [u16; 8],
        toks: [u8; 8],
    }
    let total_pairs = n * k_used;
    let mut exp_to_grp = [u16::MAX; 512];
    let mut groups = [RouteGroup { exp: 0, cnt: 0, pairs: [0; 8], toks: [0; 8] }; 256];
    let mut n_groups = 0usize;
    let (mut has_q4k, mut has_q4x4, mut has_fitq2) = (false, false, false);

    for t in 0..n {
        for rank in 0..k_used {
            let pidx = t * k_used + rank;
            let e = pair_exp[pidx] as usize;
            let gi = if e < 512 && exp_to_grp[e] != u16::MAX {
                exp_to_grp[e] as usize
            } else {
                let g = n_groups;
                n_groups += 1;
                if e < 512 {
                    exp_to_grp[e] = g as u16;
                }
                groups[g].exp = e as u32;
                g
            };
            let c = groups[gi].cnt as usize;
            groups[gi].pairs[c] = pidx as u16;
            groups[gi].toks[c] = t as u8;
            groups[gi].cnt += 1;
        }
    }
    for g in &groups[..n_groups] {
        let slot = &exps[g.exp as usize];
        slot.hits.fetch_add(g.cnt as u32, Ordering::Relaxed);
        match &slot.w {
            ExpWeights::Q4KLay { .. }
            | ExpWeights::Q3KLay { .. }
            | ExpWeights::Q2KLay { .. }
            | ExpWeights::MixedLay { .. } => has_q4k = true,
            ExpWeights::Q4X4 { .. } => has_q4x4 = true,
            ExpWeights::Fitq2(..) => has_fitq2 = true,
        }
    }

    let nb_in = lat / QK;
    let nb_h = d_ff_exp / QK;
    let up_chunks = d_ff_exp / 512;
    let dn_chunks = if !has_fitq2 && lat.is_multiple_of(192) { lat / 192 } else { lat / 128 };
    let dn_step = lat / dn_chunks;
    let n_blk_h128 = d_ff_exp / 128;

    let mut fitq2_in: Vec<Option<Vec<kernels::fitq2::Fitq2A8>>> = if has_fitq2 {
        (0..n_groups).map(|_| None).collect()
    } else {
        Vec::new()
    };
    if has_fitq2 {
        for gi in 0..n_groups {
            let g = &groups[gi];
            if let ExpWeights::Fitq2(ref u, _) = exps[g.exp as usize].w
                && let Some(uv) = kernels::fitq2::Fitq2View::parse(&u.data)
            {
                let cnt = g.cnt as usize;
                let mut list = Vec::with_capacity(cnt);
                for m in 0..cnt {
                    let t = g.toks[m] as usize;
                    let mut a8 = kernels::fitq2::Fitq2A8::default();
                    a8.prepare_from_f32(&latent_in[t * lat..(t + 1) * lat], lat, 1, lat, uv.rot_in, uv.suh_bits, false);
                    list.push(a8);
                }
                fitq2_in[gi] = Some(list);
            }
        }
    }
    let fitq2_in_ref = &fitq2_in;

    let up_q4k_quad = nb_in * kernels::neon::q45k_lay_bytes(false);
    let dn_q4k_quad = nb_h * kernels::neon::q45k_lay_bytes(false);
    let up_q3k_quad = nb_in * kernels::neon::Q3_LAY_BYTES;
    let dn_q3k_quad = nb_h * kernels::neon::Q3_LAY_BYTES;
    let up_q4x_quad = nb_in * 8 * kernels::neon::Q4X4_GROUP;
    let dn_q4x_quad = nb_h * 8 * kernels::neon::Q4X4_GROUP;

    TL_MOE_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if (has_q4k || has_q4x4) && sc.dec_x_q8.k.len() < n * nb_in {
            sc.dec_x_q8 = Q8::new(n * nb_in);
        }
        if has_q4k || has_q4x4 {
            quant_f32_to_q8_mode(latent_in, lat, n, &mut sc.dec_x_q8, has_q4k, has_q4x4);
        }
        if has_q4k && sc.dec_h_q8k.len() < total_pairs * nb_h {
            sc.dec_h_q8k.resize(total_pairs * nb_h, kernels::BlockQ8K::default());
        }
        if has_q4x4 && sc.dec_h_q8g.len() < total_pairs * nb_h {
            sc.dec_h_q8g.resize(total_pairs * nb_h, kernels::Groups32::default());
        }
        if has_fitq2 {
            if sc.dec_h_fq8.len() < total_pairs * d_ff_exp {
                sc.dec_h_fq8.resize(total_pairs * d_ff_exp, 0);
            }
            if sc.dec_h_fsx.len() < total_pairs * n_blk_h128 {
                sc.dec_h_fsx.resize(total_pairs * n_blk_h128, 0.0);
            }
            if sc.dec_h_fsum.len() < total_pairs * n_blk_h128 {
                sc.dec_h_fsum.resize(total_pairs * n_blk_h128, 0);
            }
        }
        if sc.dec_partials.len() < total_pairs * lat {
            sc.dec_partials.resize(total_pairs * lat, 0.0);
        }

        let MoeScratch { dec_x_q8, dec_h_q8k, dec_h_q8g, dec_h_fq8, dec_h_fsx, dec_h_fsum, dec_partials, .. } = &mut *sc;
        let xk_ref = if has_q4k { &dec_x_q8.k[..n * nb_in] } else { &[] };
        let xg_ref = if has_q4x4 { &dec_x_q8.g[..n * nb_in] } else { &[] };
        let hkp = SyncPtr::new(dec_h_q8k);
        let hgp = SyncPtr::new(dec_h_q8g);
        let hqp = SyncPtr::new(dec_h_fq8);
        let hsp = SyncPtr::new(dec_h_fsx);
        let hmp = SyncPtr::new(dec_h_fsum);
        let groups_ref = &groups[..n_groups];

        crate::pool::par_for_token(n_groups * up_chunks, &|ti| {
            let gi = ti / up_chunks;
            let ci = ti % up_chunks;
            let g = &groups_ref[gi];
            let cnt = g.cnt as usize;
            let r0 = ci * 512;
            match &exps[g.exp as usize].w {
                ExpWeights::Q4KLay { up, .. } => {
                    let (q0, q1) = (r0 / 4, (r0 + 512) / 4);
                    let w_sl = &up[q0 * up_q4k_quad..q1 * up_q4k_quad];
                    let mut m = 0usize;
                    while m < cnt {
                        let take = (cnt - m).min(5);
                        let mut xk_loc = [kernels::BlockQ8K::default(); 5 * 16];
                        debug_assert!(nb_in <= 16);
                        for v in 0..take {
                            let tok = g.toks[m + v] as usize;
                            xk_loc[v * nb_in..(v + 1) * nb_in].copy_from_slice(&xk_ref[tok * nb_in..(tok + 1) * nb_in]);
                        }
                        let mut hb = [0.0f32; 5 * 512];
                        unsafe {
                            kernels::neon::q45k_lay_matmul(false, w_sl, 512, &xk_loc[..take * nb_in], take, hb.as_mut_ptr(), 512);
                        }
                        clamped_relu2_inplace(&mut hb[..take * 512], clamp);
                        for v in 0..take {
                            let pidx = g.pairs[m + v] as usize;
                            let mut dg = [kernels::Groups32::default(); 2];
                            let kd = unsafe { hkp.slice(pidx * nb_h + ci * 2, 2) };
                            kops::q8k_quantize_one(false, false, &hb[v * 512..(v + 1) * 512], kernels::Q8m { k: kd, g: &mut dg });
                        }
                        m += take;
                    }
                }
                ExpWeights::Q3KLay { up, .. } => {
                    let (q0, q1) = (r0 / 4, (r0 + 512) / 4);
                    let w_sl = &up[q0 * up_q3k_quad..q1 * up_q3k_quad];
                    let mut m = 0usize;
                    while m < cnt {
                        let take = (cnt - m).min(5);
                        let mut xk_loc = [kernels::BlockQ8K::default(); 5 * 16];
                        debug_assert!(nb_in <= 16);
                        for v in 0..take {
                            let tok = g.toks[m + v] as usize;
                            xk_loc[v * nb_in..(v + 1) * nb_in].copy_from_slice(&xk_ref[tok * nb_in..(tok + 1) * nb_in]);
                        }
                        let mut hb = [0.0f32; 5 * 512];
                        unsafe {
                            kernels::neon::q3k_lay_matmul(w_sl, 512, &xk_loc[..take * nb_in], take, hb.as_mut_ptr(), 512);
                        }
                        clamped_relu2_inplace(&mut hb[..take * 512], clamp);
                        for v in 0..take {
                            let pidx = g.pairs[m + v] as usize;
                            let mut dg = [kernels::Groups32::default(); 2];
                            let kd = unsafe { hkp.slice(pidx * nb_h + ci * 2, 2) };
                            kops::q8k_quantize_one(false, false, &hb[v * 512..(v + 1) * 512], kernels::Q8m { k: kd, g: &mut dg });
                        }
                        m += take;
                    }
                }
                ExpWeights::Q2KLay { up, .. } | ExpWeights::MixedLay { up, .. } => {
                    let up_ty = match &exps[g.exp as usize].w {
                        ExpWeights::MixedLay { up_ty, .. } => *up_ty,
                        _ => 10,
                    };
                    let qs = klay_quad_bytes(up_ty, nb_in);
                    let (q0, q1) = (r0 / 4, (r0 + 512) / 4);
                    let w_sl = &up[q0 * qs..q1 * qs];
                    let mut m = 0usize;
                    while m < cnt {
                        let take = (cnt - m).min(5);
                        let mut xk_loc = [kernels::BlockQ8K::default(); 5 * 16];
                        debug_assert!(nb_in <= 16);
                        for v in 0..take {
                            let tok = g.toks[m + v] as usize;
                            xk_loc[v * nb_in..(v + 1) * nb_in].copy_from_slice(&xk_ref[tok * nb_in..(tok + 1) * nb_in]);
                        }
                        let mut hb = [0.0f32; 5 * 512];
                        unsafe {
                            klay_matmul_ty(up_ty, w_sl, 512, &xk_loc[..take * nb_in], take, hb.as_mut_ptr(), 512);
                        }
                        clamped_relu2_inplace(&mut hb[..take * 512], clamp);
                        for v in 0..take {
                            let pidx = g.pairs[m + v] as usize;
                            let mut dg = [kernels::Groups32::default(); 2];
                            let kd = unsafe { hkp.slice(pidx * nb_h + ci * 2, 2) };
                            kops::q8k_quantize_one(false, false, &hb[v * 512..(v + 1) * 512], kernels::Q8m { k: kd, g: &mut dg });
                        }
                        m += take;
                    }
                }
                ExpWeights::Q4X4 { up, .. } => {
                    let (q0, q1) = (r0 / 4, (r0 + 512) / 4);
                    let w_sl = &up[q0 * up_q4x_quad..q1 * up_q4x_quad];
                    for m in 0..cnt {
                        let tok = g.toks[m] as usize;
                        let pidx = g.pairs[m] as usize;
                        let mut hb = [0.0f32; 512];
                        unsafe {
                            kernels::neon::q4x4_matmul(w_sl, 512, &xg_ref[tok * nb_in..(tok + 1) * nb_in], 1, hb.as_mut_ptr(), 512);
                        }
                        clamped_relu2_inplace(&mut hb, clamp);
                        let mut dk = [kernels::BlockQ8K::default(); 2];
                        let gd = unsafe { hgp.slice(pidx * nb_h + ci * 2, 2) };
                        kops::q8k_quantize_one(false, true, &hb, kernels::Q8m { k: &mut dk, g: gd });
                    }
                }
                ExpWeights::Fitq2(u, d) => {
                    let uv = kernels::fitq2::Fitq2View::parse(&u.data).expect("FTQ2 up");
                    let dv = kernels::fitq2::Fitq2View::parse(&d.data).expect("FTQ2 dn");
                    let a8_list = fitq2_in_ref[gi].as_ref().unwrap();
                    let dn_suh_chunk = dv.suh_bits.map(|sb| &sb[r0 / 32..(r0 + 512) / 32]);
                    thread_local! {
                        static SB_H_SCRATCH: core::cell::RefCell<Vec<f32>> = const { core::cell::RefCell::new(Vec::new()) };
                    }
                    SB_H_SCRATCH.with(|cell| {
                        let mut hb = cell.borrow_mut();
                        if hb.len() < d_ff_exp {
                            hb.resize(d_ff_exp, 0.0);
                        }
                        for m in 0..cnt {
                            let pidx = g.pairs[m] as usize;
                            if kernels::fitq2::prefers_whole_matrix_dispatch_for_m(1) {
                                if ci != 0 {
                                    return;
                                }
                                kernels::fitq2::fitq2_matmul_range(&uv, &a8_list[m], &mut hb[..d_ff_exp], d_ff_exp, 0, uv.rows_n / 16);
                                for c in 0..up_chunks {
                                    let cr0 = c * 512;
                                    let sub = &mut hb[cr0..cr0 + 512];
                                    clamped_relu2_inplace(sub, clamp);
                                    let q_dst = unsafe { hqp.slice(pidx * d_ff_exp + cr0, 512) };
                                    let sx_dst = unsafe { hsp.slice(pidx * n_blk_h128 + c * 4, 4) };
                                    let sum_dst = unsafe { hmp.slice(pidx * n_blk_h128 + c * 4, 4) };
                                    let suh_c = dv.suh_bits.map(|sb| &sb[cr0 / 32..(cr0 + 512) / 32]);
                                    kernels::fitq2::Fitq2A8::finish_row_slice(sub, q_dst, sx_dst, sum_dst, 128, 128, suh_c);
                                }
                                continue;
                            }
                            kernels::fitq2::fitq2_matmul_range(&uv, &a8_list[m], &mut hb[..d_ff_exp], d_ff_exp, r0 / 16, (r0 + 512) / 16);
                            let sub = &mut hb[r0..r0 + 512];
                            clamped_relu2_inplace(sub, clamp);
                            let q_dst = unsafe { hqp.slice(pidx * d_ff_exp + r0, 512) };
                            let sx_dst = unsafe { hsp.slice(pidx * n_blk_h128 + ci * 4, 4) };
                            let sum_dst = unsafe { hmp.slice(pidx * n_blk_h128 + ci * 4, 4) };
                            kernels::fitq2::Fitq2A8::finish_row_slice(sub, q_dst, sx_dst, sum_dst, 128, 128, dn_suh_chunk);
                        }
                    });
                }
            }
        });

        let pp = SyncPtr::new(&mut dec_partials[..total_pairs * lat]);
        let (hk_ref, hg_ref, hq_ref, hs_ref, hm_ref) =
            (&*dec_h_q8k, &*dec_h_q8g, &*dec_h_fq8, &*dec_h_fsx, &*dec_h_fsum);

        crate::pool::par_for_token(n_groups * dn_chunks, &|ti| {
            let gi = ti / dn_chunks;
            let ci = ti % dn_chunks;
            let g = &groups_ref[gi];
            let cnt = g.cnt as usize;
            let r0 = ci * dn_step;
            match &exps[g.exp as usize].w {
                ExpWeights::Q4KLay { dn, .. } => {
                    let (q0, q1) = (r0 / 4, (r0 + dn_step) / 4);
                    let w_sl = &dn[q0 * dn_q4k_quad..q1 * dn_q4k_quad];
                    let mut m = 0usize;
                    while m < cnt {
                        let take = (cnt - m).min(5);
                        let mut hk_loc = Vec::new();
                        let mut hk_stk = [kernels::BlockQ8K::default(); 5 * 16];
                        let hk_slice: &mut [kernels::BlockQ8K] = if take * nb_h <= hk_stk.len() {
                            &mut hk_stk[..take * nb_h]
                        } else {
                            hk_loc.resize(take * nb_h, kernels::BlockQ8K::default());
                            &mut hk_loc[..]
                        };
                        for v in 0..take {
                            let pidx = g.pairs[m + v] as usize;
                            hk_slice[v * nb_h..(v + 1) * nb_h].copy_from_slice(&hk_ref[pidx * nb_h..(pidx + 1) * nb_h]);
                        }
                        let mut yb = [0.0f32; 5 * 192];
                        unsafe {
                            kernels::neon::q45k_lay_matmul(false, w_sl, dn_step, hk_slice, take, yb.as_mut_ptr(), dn_step);
                        }
                        for v in 0..take {
                            let pidx = g.pairs[m + v] as usize;
                            let wt = pair_wt[pidx];
                            let dst = unsafe { pp.slice(pidx * lat + r0, dn_step) };
                            for i in 0..dn_step {
                                dst[i] = yb[v * dn_step + i] * wt;
                            }
                        }
                        m += take;
                    }
                }
                ExpWeights::Q3KLay { dn, .. } => {
                    let (q0, q1) = (r0 / 4, (r0 + dn_step) / 4);
                    let w_sl = &dn[q0 * dn_q3k_quad..q1 * dn_q3k_quad];
                    let mut m = 0usize;
                    while m < cnt {
                        let take = (cnt - m).min(5);
                        let mut hk_loc = Vec::new();
                        let mut hk_stk = [kernels::BlockQ8K::default(); 5 * 16];
                        let hk_slice: &mut [kernels::BlockQ8K] = if take * nb_h <= hk_stk.len() {
                            &mut hk_stk[..take * nb_h]
                        } else {
                            hk_loc.resize(take * nb_h, kernels::BlockQ8K::default());
                            &mut hk_loc[..]
                        };
                        for v in 0..take {
                            let pidx = g.pairs[m + v] as usize;
                            hk_slice[v * nb_h..(v + 1) * nb_h].copy_from_slice(&hk_ref[pidx * nb_h..(pidx + 1) * nb_h]);
                        }
                        let mut yb = [0.0f32; 5 * 192];
                        unsafe {
                            kernels::neon::q3k_lay_matmul(w_sl, dn_step, hk_slice, take, yb.as_mut_ptr(), dn_step);
                        }
                        for v in 0..take {
                            let pidx = g.pairs[m + v] as usize;
                            let wt = pair_wt[pidx];
                            let dst = unsafe { pp.slice(pidx * lat + r0, dn_step) };
                            for i in 0..dn_step {
                                dst[i] = yb[v * dn_step + i] * wt;
                            }
                        }
                        m += take;
                    }
                }
                ExpWeights::Q2KLay { dn, .. } | ExpWeights::MixedLay { dn, .. } => {
                    let dn_ty = match &exps[g.exp as usize].w {
                        ExpWeights::MixedLay { dn_ty, .. } => *dn_ty,
                        _ => 10,
                    };
                    let qs = klay_quad_bytes(dn_ty, nb_h);
                    let (q0, q1) = (r0 / 4, (r0 + dn_step) / 4);
                    let w_sl = &dn[q0 * qs..q1 * qs];
                    let mut m = 0usize;
                    while m < cnt {
                        let take = (cnt - m).min(5);
                        let mut hk_loc = Vec::new();
                        let mut hk_stk = [kernels::BlockQ8K::default(); 5 * 16];
                        let hk_slice: &mut [kernels::BlockQ8K] = if take * nb_h <= hk_stk.len() {
                            &mut hk_stk[..take * nb_h]
                        } else {
                            hk_loc.resize(take * nb_h, kernels::BlockQ8K::default());
                            &mut hk_loc[..]
                        };
                        for v in 0..take {
                            let pidx = g.pairs[m + v] as usize;
                            hk_slice[v * nb_h..(v + 1) * nb_h].copy_from_slice(&hk_ref[pidx * nb_h..(pidx + 1) * nb_h]);
                        }
                        let mut yb = [0.0f32; 5 * 192];
                        unsafe {
                            klay_matmul_ty(dn_ty, w_sl, dn_step, hk_slice, take, yb.as_mut_ptr(), dn_step);
                        }
                        for v in 0..take {
                            let pidx = g.pairs[m + v] as usize;
                            let wt = pair_wt[pidx];
                            let dst = unsafe { pp.slice(pidx * lat + r0, dn_step) };
                            for i in 0..dn_step {
                                dst[i] = yb[v * dn_step + i] * wt;
                            }
                        }
                        m += take;
                    }
                }
                ExpWeights::Q4X4 { dn, .. } => {
                    let (q0, q1) = (r0 / 4, (r0 + dn_step) / 4);
                    let w_sl = &dn[q0 * dn_q4x_quad..q1 * dn_q4x_quad];
                    for m in 0..cnt {
                        let pidx = g.pairs[m] as usize;
                        let wt = pair_wt[pidx];
                        let dst = unsafe { pp.slice(pidx * lat + r0, dn_step) };
                        unsafe {
                            kernels::neon::q4x4_matmul(w_sl, dn_step, &hg_ref[pidx * nb_h..(pidx + 1) * nb_h], 1, dst.as_mut_ptr(), dn_step);
                        }
                        for v in dst.iter_mut() {
                            *v *= wt;
                        }
                    }
                }
                ExpWeights::Fitq2(_, d) => {
                    let dv = kernels::fitq2::Fitq2View::parse(&d.data).expect("FTQ2 dn");
                    thread_local! {
                        static SBDN_A8_TL: core::cell::RefCell<kernels::fitq2::Fitq2A8> =
                            core::cell::RefCell::new(kernels::fitq2::Fitq2A8::default());
                    }
                    SBDN_A8_TL.with(|cell| {
                        let mut a8_h = cell.borrow_mut();
                        a8_h.prepare_space(1, d_ff_exp, 128, false);
                        let whole = kernels::fitq2::prefers_whole_matrix_dispatch_for_m(1);
                        if whole && ci != 0 {
                            return;
                        }
                        for m in 0..cnt {
                            let pidx = g.pairs[m] as usize;
                            let wt = pair_wt[pidx];
                            a8_h.q8_linear.copy_from_slice(&hq_ref[pidx * d_ff_exp..(pidx + 1) * d_ff_exp]);
                            a8_h.sx.copy_from_slice(&hs_ref[pidx * n_blk_h128..(pidx + 1) * n_blk_h128]);
                            a8_h.sum_a.copy_from_slice(&hm_ref[pidx * n_blk_h128..(pidx + 1) * n_blk_h128]);
                            let dst_full = unsafe { pp.slice(pidx * lat, lat) };
                            let (nt0, nt1) = if whole { (0, dv.rows_n / 16) } else { (r0 / 16, (r0 + dn_step) / 16) };
                            kernels::fitq2::fitq2_matmul_range(&dv, &a8_h, dst_full, lat, nt0, nt1);
                            let range = if whole { 0..lat } else { r0..r0 + dn_step };
                            for v in &mut dst_full[range] {
                                *v *= wt;
                            }
                        }
                    });
                }
            }
        });

        for t in 0..n {
            let out_row = &mut latent_out[t * lat..(t + 1) * lat];
            for rank in 0..k_used {
                let pidx = t * k_used + rank;
                let src = &dec_partials[pidx * lat..(pidx + 1) * lat];
                for i in 0..lat {
                    out_row[i] += src[i];
                }
            }
        }
    });
}

#[inline]
fn hc_read_row_scalar(s0: &[f32], s1: &[f32], s2: &[f32], w: &[f32; 3], norm: &[f32], eps: f32, dst: &mut [f32]) {
    let dm = dst.len();
    let (w0, w1, w2) = (w[0], w[1], w[2]);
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
}

#[inline]
fn hc_write_row_scalar(st: &mut [f32], mix: &[f32; 9], w: &[f32; 3], u: &[f32], dm: usize) {
    for c in 0..dm {
        let (a0, a1, a2) = (st[c], st[dm + c], st[2 * dm + c]);
        let uc = u[c];
        st[c] = mix[0] * a0 + mix[1] * a1 + mix[2] * a2 + w[0] * uc;
        st[dm + c] = mix[3] * a0 + mix[4] * a1 + mix[5] * a2 + w[1] * uc;
        st[2 * dm + c] = mix[6] * a0 + mix[7] * a1 + mix[8] * a2 + w[2] * uc;
    }
}

/// Static 3-stream HC read + RMS norm: `out[t] = rms_norm(sum_{s=0..3} w[s] * streams[t, s], norm, eps)`.
fn hc_read(streams: &[f32], w: &[f32; 3], norm: &[f32], eps: f32, dm: usize, n: usize, out: &mut [f32]) {
    let fuse = nemo_hc_fuse();
    let op = SyncPtr::new(out);
    each(n, &|t| {
        let s0 = &streams[(t * 3) * dm..(t * 3 + 1) * dm];
        let s1 = &streams[(t * 3 + 1) * dm..(t * 3 + 2) * dm];
        let s2 = &streams[(t * 3 + 2) * dm..(t * 3 + 3) * dm];
        // SAFETY: disjoint `[t*dm..(t+1)*dm]`
        let dst = unsafe { op.slice(t * dm, dm) };
        #[cfg(target_arch = "aarch64")]
        if fuse {
            // SAFETY: NEON is baseline on aarch64 and all slices have length >= dm.
            unsafe {
                use std::arch::aarch64::*;
                let (vw0, vw1, vw2) = (vdupq_n_f32(w[0]), vdupq_n_f32(w[1]), vdupq_n_f32(w[2]));
                let (mut acc0, mut acc1, mut acc2, mut acc3) =
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let (p0, p1, p2, pd) = (s0.as_ptr(), s1.as_ptr(), s2.as_ptr(), dst.as_mut_ptr());
                let mut c = 0usize;
                while c + 16 <= dm {
                    let v0 = vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(p0.add(c)), vw0), vld1q_f32(p1.add(c)), vw1), vld1q_f32(p2.add(c)), vw2);
                    let v1 = vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(p0.add(c + 4)), vw0), vld1q_f32(p1.add(c + 4)), vw1), vld1q_f32(p2.add(c + 4)), vw2);
                    let v2 = vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(p0.add(c + 8)), vw0), vld1q_f32(p1.add(c + 8)), vw1), vld1q_f32(p2.add(c + 8)), vw2);
                    let v3 = vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(p0.add(c + 12)), vw0), vld1q_f32(p1.add(c + 12)), vw1), vld1q_f32(p2.add(c + 12)), vw2);
                    vst1q_f32(pd.add(c), v0);
                    vst1q_f32(pd.add(c + 4), v1);
                    vst1q_f32(pd.add(c + 8), v2);
                    vst1q_f32(pd.add(c + 12), v3);
                    acc0 = vfmaq_f32(acc0, v0, v0);
                    acc1 = vfmaq_f32(acc1, v1, v1);
                    acc2 = vfmaq_f32(acc2, v2, v2);
                    acc3 = vfmaq_f32(acc3, v3, v3);
                    c += 16;
                }
                let mut ss = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3))) as f64;
                while c < dm {
                    let v = w[0] * *p0.add(c) + w[1] * *p1.add(c) + w[2] * *p2.add(c);
                    *pd.add(c) = v;
                    ss += (v * v) as f64;
                    c += 1;
                }
                let inv = 1.0f32 / ((ss / dm as f64) as f32 + eps).sqrt();
                let vinv = vdupq_n_f32(inv);
                let pn = norm.as_ptr();
                let mut k = 0usize;
                while k + 16 <= dm {
                    vst1q_f32(pd.add(k), vmulq_f32(vmulq_f32(vld1q_f32(pd.add(k)), vinv), vld1q_f32(pn.add(k))));
                    vst1q_f32(pd.add(k + 4), vmulq_f32(vmulq_f32(vld1q_f32(pd.add(k + 4)), vinv), vld1q_f32(pn.add(k + 4))));
                    vst1q_f32(pd.add(k + 8), vmulq_f32(vmulq_f32(vld1q_f32(pd.add(k + 8)), vinv), vld1q_f32(pn.add(k + 8))));
                    vst1q_f32(pd.add(k + 12), vmulq_f32(vmulq_f32(vld1q_f32(pd.add(k + 12)), vinv), vld1q_f32(pn.add(k + 12))));
                    k += 16;
                }
                while k < dm {
                    *pd.add(k) = *pd.add(k) * inv * *pn.add(k);
                    k += 1;
                }
            }
            return;
        }
        let _ = fuse;
        hc_read_row_scalar(s0, s1, s2, w, norm, eps, dst);
    });
}

/// Fused dual 3-stream HC read + RMS norm (`hc_attn_read` + `hc_moe_read`) in one sweep over `streams`.
#[allow(clippy::too_many_arguments)]
fn hc_read_dual(
    streams: &[f32],
    wa: &[f32; 3],
    norm_a: &[f32],
    out_a: &mut [f32],
    wb: &[f32; 3],
    norm_b: &[f32],
    out_b: &mut [f32],
    eps: f32,
    dm: usize,
    n: usize,
) {
    if !nemo_hc_fuse() {
        hc_read(streams, wa, norm_a, eps, dm, n, out_a);
        hc_read(streams, wb, norm_b, eps, dm, n, out_b);
        return;
    }
    let opa = SyncPtr::new(out_a);
    let opb = SyncPtr::new(out_b);
    each(n, &|t| {
        let s0 = &streams[(t * 3) * dm..(t * 3 + 1) * dm];
        let s1 = &streams[(t * 3 + 1) * dm..(t * 3 + 2) * dm];
        let s2 = &streams[(t * 3 + 2) * dm..(t * 3 + 3) * dm];
        // SAFETY: disjoint `[t*dm..(t+1)*dm]`
        let dsta = unsafe { opa.slice(t * dm, dm) };
        let dstb = unsafe { opb.slice(t * dm, dm) };
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64 and all slices have length >= dm.
            unsafe {
                use std::arch::aarch64::*;
                let (va0, va1, va2) = (vdupq_n_f32(wa[0]), vdupq_n_f32(wa[1]), vdupq_n_f32(wa[2]));
                let (vb0, vb1, vb2) = (vdupq_n_f32(wb[0]), vdupq_n_f32(wb[1]), vdupq_n_f32(wb[2]));
                let (mut ssa0, mut ssa1, mut ssb0, mut ssb1) =
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let (p0, p1, p2) = (s0.as_ptr(), s1.as_ptr(), s2.as_ptr());
                let (pa, pb) = (dsta.as_mut_ptr(), dstb.as_mut_ptr());
                let mut c = 0usize;
                while c + 8 <= dm {
                    let (x0_0, x0_1) = (vld1q_f32(p0.add(c)), vld1q_f32(p0.add(c + 4)));
                    let (x1_0, x1_1) = (vld1q_f32(p1.add(c)), vld1q_f32(p1.add(c + 4)));
                    let (x2_0, x2_1) = (vld1q_f32(p2.add(c)), vld1q_f32(p2.add(c + 4)));
                    let a0 = vfmaq_f32(vfmaq_f32(vmulq_f32(x0_0, va0), x1_0, va1), x2_0, va2);
                    let a1 = vfmaq_f32(vfmaq_f32(vmulq_f32(x0_1, va0), x1_1, va1), x2_1, va2);
                    let b0 = vfmaq_f32(vfmaq_f32(vmulq_f32(x0_0, vb0), x1_0, vb1), x2_0, vb2);
                    let b1 = vfmaq_f32(vfmaq_f32(vmulq_f32(x0_1, vb0), x1_1, vb1), x2_1, vb2);
                    vst1q_f32(pa.add(c), a0);
                    vst1q_f32(pa.add(c + 4), a1);
                    vst1q_f32(pb.add(c), b0);
                    vst1q_f32(pb.add(c + 4), b1);
                    ssa0 = vfmaq_f32(ssa0, a0, a0);
                    ssa1 = vfmaq_f32(ssa1, a1, a1);
                    ssb0 = vfmaq_f32(ssb0, b0, b0);
                    ssb1 = vfmaq_f32(ssb1, b1, b1);
                    c += 8;
                }
                let mut ssa = vaddvq_f32(vaddq_f32(ssa0, ssa1)) as f64;
                let mut ssb = vaddvq_f32(vaddq_f32(ssb0, ssb1)) as f64;
                while c < dm {
                    let (u0, u1, u2) = (*p0.add(c), *p1.add(c), *p2.add(c));
                    let va = wa[0] * u0 + wa[1] * u1 + wa[2] * u2;
                    let vb = wb[0] * u0 + wb[1] * u1 + wb[2] * u2;
                    *pa.add(c) = va;
                    *pb.add(c) = vb;
                    ssa += (va * va) as f64;
                    ssb += (vb * vb) as f64;
                    c += 1;
                }
                let inv_a = 1.0f32 / ((ssa / dm as f64) as f32 + eps).sqrt();
                let inv_b = 1.0f32 / ((ssb / dm as f64) as f32 + eps).sqrt();
                let (via, vib) = (vdupq_n_f32(inv_a), vdupq_n_f32(inv_b));
                let (pna, pnb) = (norm_a.as_ptr(), norm_b.as_ptr());
                let mut k = 0usize;
                while k + 8 <= dm {
                    vst1q_f32(pa.add(k), vmulq_f32(vmulq_f32(vld1q_f32(pa.add(k)), via), vld1q_f32(pna.add(k))));
                    vst1q_f32(pa.add(k + 4), vmulq_f32(vmulq_f32(vld1q_f32(pa.add(k + 4)), via), vld1q_f32(pna.add(k + 4))));
                    vst1q_f32(pb.add(k), vmulq_f32(vmulq_f32(vld1q_f32(pb.add(k)), vib), vld1q_f32(pnb.add(k))));
                    vst1q_f32(pb.add(k + 4), vmulq_f32(vmulq_f32(vld1q_f32(pb.add(k + 4)), vib), vld1q_f32(pnb.add(k + 4))));
                    k += 8;
                }
                while k < dm {
                    *pa.add(k) = *pa.add(k) * inv_a * *pna.add(k);
                    *pb.add(k) = *pb.add(k) * inv_b * *pnb.add(k);
                    k += 1;
                }
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            hc_read_row_scalar(s0, s1, s2, wa, norm_a, eps, dsta);
            hc_read_row_scalar(s0, s1, s2, wb, norm_b, eps, dstb);
        }
    });
}

/// Static 3-stream HC write: `new_s[s] = sum_k mix[s*3 + k] * old_s[k] + w[s] * upd`.
fn hc_write(streams: &mut [f32], mix: &[f32; 9], w: &[f32; 3], upd: &[f32], dm: usize, n: usize) {
    let fuse = nemo_hc_fuse();
    let sp = SyncPtr::new(streams);
    each(n, &|t| {
        // SAFETY: disjoint `[t*3*dm..(t+1)*3*dm]`
        let st = unsafe { sp.slice(t * 3 * dm, 3 * dm) };
        let u = &upd[t * dm..(t + 1) * dm];
        #[cfg(target_arch = "aarch64")]
        if fuse {
            // SAFETY: NEON is baseline on aarch64 and `st` has length 3 * dm.
            unsafe {
                use std::arch::aarch64::*;
                let (m0, m1, m2) = (vdupq_n_f32(mix[0]), vdupq_n_f32(mix[1]), vdupq_n_f32(mix[2]));
                let (m3, m4, m5) = (vdupq_n_f32(mix[3]), vdupq_n_f32(mix[4]), vdupq_n_f32(mix[5]));
                let (m6, m7, m8) = (vdupq_n_f32(mix[6]), vdupq_n_f32(mix[7]), vdupq_n_f32(mix[8]));
                let (vw0, vw1, vw2) = (vdupq_n_f32(w[0]), vdupq_n_f32(w[1]), vdupq_n_f32(w[2]));
                let p0 = st.as_mut_ptr();
                let p1 = p0.add(dm);
                let p2 = p0.add(2 * dm);
                let pu = u.as_ptr();
                let mut c = 0usize;
                while c + 8 <= dm {
                    let (a0_0, a0_1) = (vld1q_f32(p0.add(c)), vld1q_f32(p0.add(c + 4)));
                    let (a1_0, a1_1) = (vld1q_f32(p1.add(c)), vld1q_f32(p1.add(c + 4)));
                    let (a2_0, a2_1) = (vld1q_f32(p2.add(c)), vld1q_f32(p2.add(c + 4)));
                    let (uc_0, uc_1) = (vld1q_f32(pu.add(c)), vld1q_f32(pu.add(c + 4)));
                    vst1q_f32(p0.add(c), vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_0, m0), a1_0, m1), a2_0, m2), uc_0, vw0));
                    vst1q_f32(p0.add(c + 4), vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_1, m0), a1_1, m1), a2_1, m2), uc_1, vw0));
                    vst1q_f32(p1.add(c), vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_0, m3), a1_0, m4), a2_0, m5), uc_0, vw1));
                    vst1q_f32(p1.add(c + 4), vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_1, m3), a1_1, m4), a2_1, m5), uc_1, vw1));
                    vst1q_f32(p2.add(c), vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_0, m6), a1_0, m7), a2_0, m8), uc_0, vw2));
                    vst1q_f32(p2.add(c + 4), vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_1, m6), a1_1, m7), a2_1, m8), uc_1, vw2));
                    c += 8;
                }
                while c < dm {
                    let (a0, a1, a2, uc) = (*p0.add(c), *p1.add(c), *p2.add(c), *pu.add(c));
                    *p0.add(c) = mix[0] * a0 + mix[1] * a1 + mix[2] * a2 + w[0] * uc;
                    *p1.add(c) = mix[3] * a0 + mix[4] * a1 + mix[5] * a2 + w[1] * uc;
                    *p2.add(c) = mix[6] * a0 + mix[7] * a1 + mix[8] * a2 + w[2] * uc;
                    c += 1;
                }
            }
            return;
        }
        let _ = fuse;
        hc_write_row_scalar(st, mix, w, u, dm);
    });
}

/// Fused mid-layer `hc_write` (`hc_attn_mix` + `hc_attn_write`) + `hc_read` (`hc_ffn_read` + `ffn_norm`) in one sweep.
#[allow(clippy::too_many_arguments)]
fn hc_write_and_read(
    streams: &mut [f32],
    mix: &[f32; 9],
    ww: &[f32; 3],
    upd: &[f32],
    wr: &[f32; 3],
    norm: &[f32],
    eps: f32,
    dm: usize,
    n: usize,
    out: &mut [f32],
) {
    if !nemo_hc_fuse() {
        hc_write(streams, mix, ww, upd, dm, n);
        hc_read(streams, wr, norm, eps, dm, n, out);
        return;
    }
    let sp = SyncPtr::new(streams);
    let op = SyncPtr::new(out);
    each(n, &|t| {
        // SAFETY: disjoint `[t*3*dm..(t+1)*3*dm]` and `[t*dm..(t+1)*dm]`
        let st = unsafe { sp.slice(t * 3 * dm, 3 * dm) };
        let dst = unsafe { op.slice(t * dm, dm) };
        let u = &upd[t * dm..(t + 1) * dm];
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64 and slices are bounded by dm.
            unsafe {
                use std::arch::aarch64::*;
                let (m0, m1, m2) = (vdupq_n_f32(mix[0]), vdupq_n_f32(mix[1]), vdupq_n_f32(mix[2]));
                let (m3, m4, m5) = (vdupq_n_f32(mix[3]), vdupq_n_f32(mix[4]), vdupq_n_f32(mix[5]));
                let (m6, m7, m8) = (vdupq_n_f32(mix[6]), vdupq_n_f32(mix[7]), vdupq_n_f32(mix[8]));
                let (vw0, vw1, vw2) = (vdupq_n_f32(ww[0]), vdupq_n_f32(ww[1]), vdupq_n_f32(ww[2]));
                let (vr0, vr1, vr2) = (vdupq_n_f32(wr[0]), vdupq_n_f32(wr[1]), vdupq_n_f32(wr[2]));
                let (mut acc0, mut acc1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let p0 = st.as_mut_ptr();
                let p1 = p0.add(dm);
                let p2 = p0.add(2 * dm);
                let pu = u.as_ptr();
                let pd = dst.as_mut_ptr();
                let mut c = 0usize;
                while c + 8 <= dm {
                    let (a0_0, a0_1) = (vld1q_f32(p0.add(c)), vld1q_f32(p0.add(c + 4)));
                    let (a1_0, a1_1) = (vld1q_f32(p1.add(c)), vld1q_f32(p1.add(c + 4)));
                    let (a2_0, a2_1) = (vld1q_f32(p2.add(c)), vld1q_f32(p2.add(c + 4)));
                    let (uc_0, uc_1) = (vld1q_f32(pu.add(c)), vld1q_f32(pu.add(c + 4)));
                    let ns0_0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_0, m0), a1_0, m1), a2_0, m2), uc_0, vw0);
                    let ns0_1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_1, m0), a1_1, m1), a2_1, m2), uc_1, vw0);
                    let ns1_0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_0, m3), a1_0, m4), a2_0, m5), uc_0, vw1);
                    let ns1_1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_1, m3), a1_1, m4), a2_1, m5), uc_1, vw1);
                    let ns2_0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_0, m6), a1_0, m7), a2_0, m8), uc_0, vw2);
                    let ns2_1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(a0_1, m6), a1_1, m7), a2_1, m8), uc_1, vw2);
                    vst1q_f32(p0.add(c), ns0_0);
                    vst1q_f32(p0.add(c + 4), ns0_1);
                    vst1q_f32(p1.add(c), ns1_0);
                    vst1q_f32(p1.add(c + 4), ns1_1);
                    vst1q_f32(p2.add(c), ns2_0);
                    vst1q_f32(p2.add(c + 4), ns2_1);
                    let v0 = vfmaq_f32(vfmaq_f32(vmulq_f32(ns0_0, vr0), ns1_0, vr1), ns2_0, vr2);
                    let v1 = vfmaq_f32(vfmaq_f32(vmulq_f32(ns0_1, vr0), ns1_1, vr1), ns2_1, vr2);
                    vst1q_f32(pd.add(c), v0);
                    vst1q_f32(pd.add(c + 4), v1);
                    acc0 = vfmaq_f32(acc0, v0, v0);
                    acc1 = vfmaq_f32(acc1, v1, v1);
                    c += 8;
                }
                let mut ss = vaddvq_f32(vaddq_f32(acc0, acc1)) as f64;
                while c < dm {
                    let (a0, a1, a2, uc) = (*p0.add(c), *p1.add(c), *p2.add(c), *pu.add(c));
                    let ns0 = mix[0] * a0 + mix[1] * a1 + mix[2] * a2 + ww[0] * uc;
                    let ns1 = mix[3] * a0 + mix[4] * a1 + mix[5] * a2 + ww[1] * uc;
                    let ns2 = mix[6] * a0 + mix[7] * a1 + mix[8] * a2 + ww[2] * uc;
                    *p0.add(c) = ns0;
                    *p1.add(c) = ns1;
                    *p2.add(c) = ns2;
                    let v = wr[0] * ns0 + wr[1] * ns1 + wr[2] * ns2;
                    *pd.add(c) = v;
                    ss += (v * v) as f64;
                    c += 1;
                }
                let inv = 1.0f32 / ((ss / dm as f64) as f32 + eps).sqrt();
                let vinv = vdupq_n_f32(inv);
                let pn = norm.as_ptr();
                let mut k = 0usize;
                while k + 16 <= dm {
                    vst1q_f32(pd.add(k), vmulq_f32(vmulq_f32(vld1q_f32(pd.add(k)), vinv), vld1q_f32(pn.add(k))));
                    vst1q_f32(pd.add(k + 4), vmulq_f32(vmulq_f32(vld1q_f32(pd.add(k + 4)), vinv), vld1q_f32(pn.add(k + 4))));
                    vst1q_f32(pd.add(k + 8), vmulq_f32(vmulq_f32(vld1q_f32(pd.add(k + 8)), vinv), vld1q_f32(pn.add(k + 8))));
                    vst1q_f32(pd.add(k + 12), vmulq_f32(vmulq_f32(vld1q_f32(pd.add(k + 12)), vinv), vld1q_f32(pn.add(k + 12))));
                    k += 16;
                }
                while k < dm {
                    *pd.add(k) = *pd.add(k) * inv * *pn.add(k);
                    k += 1;
                }
            }
            return;
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            hc_write_row_scalar(st, mix, ww, u, dm);
            hc_read_row_scalar(&st[..dm], &st[dm..2 * dm], &st[2 * dm..], wr, norm, eps, dst);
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
        let clen = c1 - c0;
        #[cfg(target_arch = "aarch64")]
        if clen == CHUNK {
            use core::arch::aarch64::*;
            // Keep all 256 channels' 3-tap history + 4-tap weights in L1D cache (`7 KiB`) and sweep `1 KiB` contiguous
            // cache lines per token (`t` outer, `16`-float cache-line inner -> 4x fewer DRAM reads/writes, 64x fewer TLB misses!).
            unsafe {
                let mut h0 = [vdupq_n_f32(0.0); 64];
                let mut h1 = [vdupq_n_f32(0.0); 64];
                let mut h2 = [vdupq_n_f32(0.0); 64];
                let mut w0 = [vdupq_n_f32(0.0); 64];
                let mut w1 = [vdupq_n_f32(0.0); 64];
                let mut w2 = [vdupq_n_f32(0.0); 64];
                let mut w3 = [vdupq_n_f32(0.0); 64];
                for v in 0..64 {
                    let c = c0 + v * 4;
                    h0[v] = vld1q_f32(hp.at(c));
                    h1[v] = vld1q_f32(hp.at(ch + c));
                    h2[v] = vld1q_f32(hp.at(2 * ch + c));
                    w0[v] = vld1q_f32([w[c * 4], w[(c + 1) * 4], w[(c + 2) * 4], w[(c + 3) * 4]].as_ptr());
                    w1[v] = vld1q_f32([w[c * 4 + 1], w[(c + 1) * 4 + 1], w[(c + 2) * 4 + 1], w[(c + 3) * 4 + 1]].as_ptr());
                    w2[v] = vld1q_f32([w[c * 4 + 2], w[(c + 1) * 4 + 2], w[(c + 2) * 4 + 2], w[(c + 3) * 4 + 2]].as_ptr());
                    w3[v] = vld1q_f32([w[c * 4 + 3], w[(c + 1) * 4 + 3], w[(c + 2) * 4 + 3], w[(c + 3) * 4 + 3]].as_ptr());
                }
                let qp = qkv.as_ptr();
                for t in 0..n {
                    let row_in = qp.add(t * ch + c0);
                    let row_out = op.at(t * ch + c0);
                    for v in 0..64 {
                        let x = vld1q_f32(row_in.add(v * 4));
                        let y = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(h0[v], w0[v]), h1[v], w1[v]), h2[v], w2[v]), x, w3[v]);
                        vst1q_f32(row_out.add(v * 4), vsiluq_f32(y));
                        h0[v] = h1[v];
                        h1[v] = h2[v];
                        h2[v] = x;
                    }
                }
                for v in 0..64 {
                    let c = c0 + v * 4;
                    vst1q_f32(hp.at(c), h0[v]);
                    vst1q_f32(hp.at(ch + c), h1[v]);
                    vst1q_f32(hp.at(2 * ch + c), h2[v]);
                }
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if clen.is_multiple_of(4) {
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

/// Precomputed per-(head, 16-token chunk) WY Gram and decay factors (`M = 48` rank-1 Householder steps, `~12.5 KiB`).
/// Shared across both 32-row halves of a GDP head so Gram inner products run once per head in parallel.
#[inline]
fn nemo_gdp_bf16() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::arch::is_aarch64_feature_detected!("bf16") && !crate::switches::is("TORC_NEMO_GDP_BF16", "0")
        });
        *ON
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[cfg(target_arch = "aarch64")]
#[repr(align(64))]
#[derive(Clone)]
struct Wy16GramBf16 {
    /// `[K(48); Q(16)]` packed as `32` row-pairs × `32` k-blocks × `8` bf16 (`16 KiB`), ready for `bfmmla`.
    kq_bf16: [[u16; 32 * 8]; 32],
    /// `K^T[128][48]` packed as `64` col-pairs × `12` m-blocks × `8` bf16 (`12 KiB`), ready for Step-D `bfmmla`.
    kt_bf16: [[u16; 12 * 8]; 64],
    a_mat: [[f32; 48]; 48],
    b_mat: [[f32; 48]; 16],
    gam0_p: [f32; 48],
    gam0_q: [f32; 16],
    gam_end_u: [f32; 48],
    beta: [f32; 48],
    gam_end_s0: f32,
}

#[cfg(target_arch = "aarch64")]
impl Default for Wy16GramBf16 {
    fn default() -> Self {
        Self {
            kq_bf16: [[0; 32 * 8]; 32],
            kt_bf16: [[0; 12 * 8]; 64],
            a_mat: [[0.0; 48]; 48],
            b_mat: [[0.0; 48]; 16],
            gam0_p: [0.0; 48],
            gam0_q: [0.0; 16],
            gam_end_u: [0.0; 48],
            beta: [0.0; 48],
            gam_end_s0: 1.0,
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "bf16")]
unsafe fn pack_pair_128_bf16(p0: *const f32, p1: *const f32, dst: *mut u16) {
    unsafe {
        core::arch::asm!(
            "mov {cnt}, #32",
            "2:",
            "ldr q0, [{p0}], #16",
            "ldr q1, [{p1}], #16",
            "bfcvtn  v2.4h, v0.4s",
            "bfcvtn2 v2.8h, v1.4s",
            "str q2, [{dst}], #16",
            "subs {cnt}, {cnt}, #1",
            "b.ne 2b",
            p0 = inout(reg) p0 => _,
            p1 = inout(reg) p1 => _,
            dst = inout(reg) dst => _,
            cnt = out(reg) _,
            out("v0") _, out("v1") _, out("v2") _,
        );
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "bf16")]
unsafe fn gdp_precompute_wy16_gram_bf16(
    gram: &mut Wy16GramBf16,
    mixed_ro: &[f32],
    beta: &[f32],
    g_val: &[f32],
    hi: usize,
    t0: usize,
    ng: usize,
    ch: usize,
    d_q: usize,
    q_scale: f32,
) {
    use core::arch::aarch64::*;
    let mut kq_ptrs = [core::ptr::null::<f32>(); 64];
    let mut gamma = [1.0f64; 48];
    let mp = mixed_ro.as_ptr();
    unsafe {
        for tau in 0..16 {
            let t = t0 + tau;
            let base = t * ch;
            kq_ptrs[48 + tau] = mp.add(base + hi * 128);
            kq_ptrs[3 * tau] = mp.add(base + d_q + hi * 128);
            kq_ptrs[3 * tau + 1] = mp.add(base + d_q + (ng + hi) * 128);
            kq_ptrs[3 * tau + 2] = mp.add(base + d_q + (2 * ng + hi) * 128);
            gamma[3 * tau] = g_val[t * ng + hi].exp() as f64;
            gram.beta[3 * tau] = beta[t * ng * 3 + hi];
            gram.beta[3 * tau + 1] = beta[t * ng * 3 + ng + hi];
            gram.beta[3 * tau + 2] = beta[t * ng * 3 + 2 * ng + hi];
        }
        // Pack `[K(48); Q(16)]` (`64 x 128`) as `32` row-pairs of BF16 `2x4` tiles.
        for rp in 0..32 {
            pack_pair_128_bf16(kq_ptrs[2 * rp], kq_ptrs[2 * rp + 1], gram.kq_bf16[rp].as_mut_ptr());
        }
        // Pack `K^T[128][48]` as `64` col-pairs × `12` m-blocks of BF16 `2x4` tiles via 4x4 NEON transpose + bfcvtn.
        for mb in 0..12 {
            let (p0, p1, p2, p3) = (kq_ptrs[4 * mb], kq_ptrs[4 * mb + 1], kq_ptrs[4 * mb + 2], kq_ptrs[4 * mb + 3]);
            let mut c = 0usize;
            while c < 128 {
                let r0 = vld1q_f32(p0.add(c));
                let r1 = vld1q_f32(p1.add(c));
                let r2 = vld1q_f32(p2.add(c));
                let r3 = vld1q_f32(p3.add(c));
                let t01_a = vtrn1q_f32(r0, r1);
                let t01_b = vtrn2q_f32(r0, r1);
                let t23_a = vtrn1q_f32(r2, r3);
                let t23_b = vtrn2q_f32(r2, r3);
                let c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01_a), vreinterpretq_f64_f32(t23_a)));
                let c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01_b), vreinterpretq_f64_f32(t23_b)));
                let c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01_a), vreinterpretq_f64_f32(t23_a)));
                let c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01_b), vreinterpretq_f64_f32(t23_b)));
                let d0 = gram.kt_bf16[c / 2].as_mut_ptr().add(mb * 8);
                let d1 = gram.kt_bf16[c / 2 + 1].as_mut_ptr().add(mb * 8);
                core::arch::asm!(
                    "bfcvtn  v20.4h, {c0:v}.4s",
                    "bfcvtn2 v20.8h, {c1:v}.4s",
                    "str q20, [{d0}]",
                    "bfcvtn  v21.4h, {c2:v}.4s",
                    "bfcvtn2 v21.8h, {c3:v}.4s",
                    "str q21, [{d1}]",
                    c0 = in(vreg) c0,
                    c1 = in(vreg) c1,
                    c2 = in(vreg) c2,
                    c3 = in(vreg) c3,
                    d0 = in(reg) d0,
                    d1 = in(reg) d1,
                    out("v20") _, out("v21") _,
                );
                c += 4;
            }
        }
        let mut gam = [[0.0f64; 49]; 49];
        for a in 0..=48 {
            gam[a][a] = 1.0;
            for b in (a + 1)..=48 {
                gam[a][b] = gam[a][b - 1] * gamma[b - 1];
            }
        }
        gram.gam_end_s0 = gam[0][48] as f32;
        for i in 0..48 {
            gram.gam0_p[i] = gam[0][i + 1] as f32;
            gram.gam_end_u[i] = gam[i + 1][48] as f32;
        }
        // Compute `A[48][48] = K @ K^T` and `B[16][48] = Q @ K^T` in 2x2 tiles via BFMMLA (16 FMAs/insn)!
        let mut dots_kk = [[0.0f32; 48]; 48];
        for ip in 0..24 {
            let ap = gram.kq_bf16[ip].as_ptr();
            for mp_i in 0..=ip {
                let bp = gram.kq_bf16[mp_i].as_ptr();
                let mut o = [0.0f32; 4];
                core::arch::asm!(
                    "movi v0.4s, #0",
                    "mov {cnt}, #32",
                    "2:",
                    "ldr q1, [{ap}], #16",
                    "ldr q2, [{bp}], #16",
                    "bfmmla v0.4s, v1.8h, v2.8h",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "str q0, [{o}]",
                    ap = inout(reg) ap => _,
                    bp = inout(reg) bp => _,
                    cnt = out(reg) _,
                    o = in(reg) o.as_mut_ptr(),
                    out("v0") _, out("v1") _, out("v2") _,
                );
                let (i0, i1, m0, m1) = (2 * ip, 2 * ip + 1, 2 * mp_i, 2 * mp_i + 1);
                dots_kk[i0][m0] = o[0];
                dots_kk[i0][m1] = o[1];
                dots_kk[i1][m0] = o[2];
                dots_kk[i1][m1] = o[3];
            }
        }
        for i in 0..48 {
            for m in 0..i {
                gram.a_mat[i][m] = (gam[m + 1][i + 1] * (dots_kk[i][m] as f64)) as f32;
            }
        }
        let qs = q_scale as f64;
        for tp in 0..8 {
            let qp = gram.kq_bf16[24 + tp].as_ptr();
            let t0_i = 2 * tp;
            let t1_i = t0_i + 1;
            gram.gam0_q[t0_i] = (qs * gam[0][3 * t0_i + 3]) as f32;
            gram.gam0_q[t1_i] = (qs * gam[0][3 * t1_i + 3]) as f32;
            let max_mp = (3 * t1_i + 3).div_ceil(2);
            for mp_i in 0..max_mp {
                let bp = gram.kq_bf16[mp_i].as_ptr();
                let mut o = [0.0f32; 4];
                core::arch::asm!(
                    "movi v0.4s, #0",
                    "mov {cnt}, #32",
                    "2:",
                    "ldr q1, [{qp}], #16",
                    "ldr q2, [{bp}], #16",
                    "bfmmla v0.4s, v1.8h, v2.8h",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "str q0, [{o}]",
                    qp = inout(reg) qp => _,
                    bp = inout(reg) bp => _,
                    cnt = out(reg) _,
                    o = in(reg) o.as_mut_ptr(),
                    out("v0") _, out("v1") _, out("v2") _,
                );
                let (m0, m1) = (2 * mp_i, 2 * mp_i + 1);
                let se0 = 3 * t0_i + 3;
                let se1 = 3 * t1_i + 3;
                if m0 < se0 {
                    gram.b_mat[t0_i][m0] = (qs * gam[m0 + 1][se0] * (o[0] as f64)) as f32;
                }
                if m1 < se0 {
                    gram.b_mat[t0_i][m1] = (qs * gam[m1 + 1][se0] * (o[1] as f64)) as f32;
                }
                if m0 < se1 {
                    gram.b_mat[t1_i][m0] = (qs * gam[m0 + 1][se1] * (o[2] as f64)) as f32;
                }
                if m1 < se1 {
                    gram.b_mat[t1_i][m1] = (qs * gam[m1 + 1][se1] * (o[3] as f64)) as f32;
                }
            }
        }
    }
}

/// ARMv8.6 `FEAT_BF16` (`BFMMLA`, `925 GFLOP/s` on 8 Oryon cores) WY Chunk-16 half-head recurrence solver!
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "bf16")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdp_apply_wy16_half_bf16(
    st_half: &mut [f32],
    gram: &Wy16GramBf16,
    mixed_ro: &[f32],
    hi: usize,
    r0: usize,
    t0: usize,
    ng: usize,
    ch: usize,
    d_q: usize,
    d_k: usize,
    out_ptr: *mut f32,
) {
    use core::arch::aarch64::*;
    let mp = mixed_ro.as_ptr();
    let sp = st_half.as_mut_ptr();
    unsafe {
        // Pack `st_half[32][128]` into `16` BF16 row-pairs (`8 KiB` L1d).
        let mut s_bf16 = [[0u16; 32 * 8]; 16];
        for rp in 0..16 {
            pack_pair_128_bf16(sp.add((2 * rp) * 128), sp.add((2 * rp + 1) * 128), s_bf16[rp].as_mut_ptr());
        }

        // GEMM 1: `pq_col[64][32] = (S_0[32][128] @ KQ^T[128][64])^T` via 4x8 BFMMLA tiles + UZP1/UZP2 store!
        let mut pq_col = [[0.0f32; 32]; 64];
        for rp in (0..16).step_by(2) {
            let rb = 2 * rp;
            for cp in (0..32).step_by(4) {
                let ap0 = s_bf16[rp].as_ptr();
                let ap1 = s_bf16[rp + 1].as_ptr();
                let bp0 = gram.kq_bf16[cp].as_ptr();
                let bp1 = gram.kq_bf16[cp + 1].as_ptr();
                let bp2 = gram.kq_bf16[cp + 2].as_ptr();
                let bp3 = gram.kq_bf16[cp + 3].as_ptr();
                let j0 = 2 * cp;
                let p0 = pq_col[j0].as_mut_ptr().add(rb);
                let p1 = pq_col[j0 + 1].as_mut_ptr().add(rb);
                let p2 = pq_col[j0 + 2].as_mut_ptr().add(rb);
                let p3 = pq_col[j0 + 3].as_mut_ptr().add(rb);
                let p4 = pq_col[j0 + 4].as_mut_ptr().add(rb);
                let p5 = pq_col[j0 + 5].as_mut_ptr().add(rb);
                let p6 = pq_col[j0 + 6].as_mut_ptr().add(rb);
                let p7 = pq_col[j0 + 7].as_mut_ptr().add(rb);
                core::arch::asm!(
                    "movi v0.4s, #0", "movi v1.4s, #0", "movi v2.4s, #0", "movi v3.4s, #0",
                    "movi v4.4s, #0", "movi v5.4s, #0", "movi v6.4s, #0", "movi v7.4s, #0",
                    "mov {cnt}, #32",
                    "2:",
                    "ldr q16, [{ap0}], #16",
                    "ldr q17, [{ap1}], #16",
                    "ldr q18, [{bp0}], #16",
                    "ldr q19, [{bp1}], #16",
                    "ldr q20, [{bp2}], #16",
                    "ldr q21, [{bp3}], #16",
                    "bfmmla v0.4s, v16.8h, v18.8h",
                    "bfmmla v1.4s, v16.8h, v19.8h",
                    "bfmmla v2.4s, v16.8h, v20.8h",
                    "bfmmla v3.4s, v16.8h, v21.8h",
                    "bfmmla v4.4s, v17.8h, v18.8h",
                    "bfmmla v5.4s, v17.8h, v19.8h",
                    "bfmmla v6.4s, v17.8h, v20.8h",
                    "bfmmla v7.4s, v17.8h, v21.8h",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    "uzp1 v16.4s, v0.4s, v4.4s", "uzp2 v17.4s, v0.4s, v4.4s",
                    "uzp1 v18.4s, v1.4s, v5.4s", "uzp2 v19.4s, v1.4s, v5.4s",
                    "uzp1 v20.4s, v2.4s, v6.4s", "uzp2 v21.4s, v2.4s, v6.4s",
                    "uzp1 v22.4s, v3.4s, v7.4s", "uzp2 v23.4s, v3.4s, v7.4s",
                    "str q16, [{p0}]", "str q17, [{p1}]",
                    "str q18, [{p2}]", "str q19, [{p3}]",
                    "str q20, [{p4}]", "str q21, [{p5}]",
                    "str q22, [{p6}]", "str q23, [{p7}]",
                    ap0 = inout(reg) ap0 => _,
                    ap1 = inout(reg) ap1 => _,
                    bp0 = inout(reg) bp0 => _,
                    bp1 = inout(reg) bp1 => _,
                    bp2 = inout(reg) bp2 => _,
                    bp3 = inout(reg) bp3 => _,
                    cnt = out(reg) _,
                    p0 = in(reg) p0, p1 = in(reg) p1, p2 = in(reg) p2, p3 = in(reg) p3,
                    p4 = in(reg) p4, p5 = in(reg) p5, p6 = in(reg) p6, p7 = in(reg) p7,
                    out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                    out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _, out("v22") _, out("v23") _,
                );
            }
        }

        // Step B: 8-register triangular solve for `u_buf[48][32]` (`6 KiB` L1 stack).
        let mut u_buf = [[0.0f32; 32]; 48];
        for i in 0..48 {
            let vg0 = vdupq_n_f32(gram.gam0_p[i]);
            let pp = pq_col[i].as_ptr();
            let mut w0 = vmulq_f32(vld1q_f32(pp), vg0);
            let mut w1 = vmulq_f32(vld1q_f32(pp.add(4)), vg0);
            let mut w2 = vmulq_f32(vld1q_f32(pp.add(8)), vg0);
            let mut w3 = vmulq_f32(vld1q_f32(pp.add(12)), vg0);
            let mut w4 = vmulq_f32(vld1q_f32(pp.add(16)), vg0);
            let mut w5 = vmulq_f32(vld1q_f32(pp.add(20)), vg0);
            let mut w6 = vmulq_f32(vld1q_f32(pp.add(24)), vg0);
            let mut w7 = vmulq_f32(vld1q_f32(pp.add(28)), vg0);
            let arow = &gram.a_mat[i];
            for m in 0..i {
                let va = vdupq_n_f32(arow[m]);
                let up = u_buf[m].as_ptr();
                w0 = vfmaq_f32(w0, vld1q_f32(up), va);
                w1 = vfmaq_f32(w1, vld1q_f32(up.add(4)), va);
                w2 = vfmaq_f32(w2, vld1q_f32(up.add(8)), va);
                w3 = vfmaq_f32(w3, vld1q_f32(up.add(12)), va);
                w4 = vfmaq_f32(w4, vld1q_f32(up.add(16)), va);
                w5 = vfmaq_f32(w5, vld1q_f32(up.add(20)), va);
                w6 = vfmaq_f32(w6, vld1q_f32(up.add(24)), va);
                w7 = vfmaq_f32(w7, vld1q_f32(up.add(28)), va);
            }
            let tau = i / 3;
            let step = i % 3;
            let vp = mp.add((t0 + tau) * ch + d_q + d_k + (step * ng + hi) * 64 + r0);
            let vb = vdupq_n_f32(gram.beta[i]);
            let dst_u = u_buf[i].as_mut_ptr();
            vst1q_f32(dst_u, vmulq_f32(vsubq_f32(vld1q_f32(vp), w0), vb));
            vst1q_f32(dst_u.add(4), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(4)), w1), vb));
            vst1q_f32(dst_u.add(8), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(8)), w2), vb));
            vst1q_f32(dst_u.add(12), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(12)), w3), vb));
            vst1q_f32(dst_u.add(16), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(16)), w4), vb));
            vst1q_f32(dst_u.add(20), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(20)), w5), vb));
            vst1q_f32(dst_u.add(24), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(24)), w6), vb));
            vst1q_f32(dst_u.add(28), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(28)), w7), vb));
        }

        // Step C: emit all 16 token outputs.
        for tau in 0..16 {
            let vgq = vdupq_n_f32(gram.gam0_q[tau]);
            let qp = pq_col[48 + tau].as_ptr();
            let mut o0 = vmulq_f32(vld1q_f32(qp), vgq);
            let mut o1 = vmulq_f32(vld1q_f32(qp.add(4)), vgq);
            let mut o2 = vmulq_f32(vld1q_f32(qp.add(8)), vgq);
            let mut o3 = vmulq_f32(vld1q_f32(qp.add(12)), vgq);
            let mut o4 = vmulq_f32(vld1q_f32(qp.add(16)), vgq);
            let mut o5 = vmulq_f32(vld1q_f32(qp.add(20)), vgq);
            let mut o6 = vmulq_f32(vld1q_f32(qp.add(24)), vgq);
            let mut o7 = vmulq_f32(vld1q_f32(qp.add(28)), vgq);
            let brow = &gram.b_mat[tau];
            for m in 0..(3 * tau + 3) {
                let vb = vdupq_n_f32(brow[m]);
                let up = u_buf[m].as_ptr();
                o0 = vfmaq_f32(o0, vld1q_f32(up), vb);
                o1 = vfmaq_f32(o1, vld1q_f32(up.add(4)), vb);
                o2 = vfmaq_f32(o2, vld1q_f32(up.add(8)), vb);
                o3 = vfmaq_f32(o3, vld1q_f32(up.add(12)), vb);
                o4 = vfmaq_f32(o4, vld1q_f32(up.add(16)), vb);
                o5 = vfmaq_f32(o5, vld1q_f32(up.add(20)), vb);
                o6 = vfmaq_f32(o6, vld1q_f32(up.add(24)), vb);
                o7 = vfmaq_f32(o7, vld1q_f32(up.add(28)), vb);
            }
            let od = out_ptr.add((t0 + tau) * ng * 64 + hi * 64 + r0);
            vst1q_f32(od, o0);
            vst1q_f32(od.add(4), o1);
            vst1q_f32(od.add(8), o2);
            vst1q_f32(od.add(12), o3);
            vst1q_f32(od.add(16), o4);
            vst1q_f32(od.add(20), o5);
            vst1q_f32(od.add(24), o6);
            vst1q_f32(od.add(28), o7);
        }

        // Step D: scale `u_buf[m] *= gam_end_u[m]`, transpose+pack into `u_bf16[16][12*8]`, then update `st_half[32][128]` via BFMMLA!
        let mut u_bf16 = [[0u16; 12 * 8]; 16];
        for mb in 0..12 {
            let g0 = vdupq_n_f32(gram.gam_end_u[4 * mb]);
            let g1 = vdupq_n_f32(gram.gam_end_u[4 * mb + 1]);
            let g2 = vdupq_n_f32(gram.gam_end_u[4 * mb + 2]);
            let g3 = vdupq_n_f32(gram.gam_end_u[4 * mb + 3]);
            let (p0, p1, p2, p3) = (
                u_buf[4 * mb].as_ptr(),
                u_buf[4 * mb + 1].as_ptr(),
                u_buf[4 * mb + 2].as_ptr(),
                u_buf[4 * mb + 3].as_ptr(),
            );
            let mut r = 0usize;
            while r < 32 {
                let r0v = vmulq_f32(vld1q_f32(p0.add(r)), g0);
                let r1v = vmulq_f32(vld1q_f32(p1.add(r)), g1);
                let r2v = vmulq_f32(vld1q_f32(p2.add(r)), g2);
                let r3v = vmulq_f32(vld1q_f32(p3.add(r)), g3);
                let t01_a = vtrn1q_f32(r0v, r1v);
                let t01_b = vtrn2q_f32(r0v, r1v);
                let t23_a = vtrn1q_f32(r2v, r3v);
                let t23_b = vtrn2q_f32(r2v, r3v);
                let c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01_a), vreinterpretq_f64_f32(t23_a)));
                let c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01_b), vreinterpretq_f64_f32(t23_b)));
                let c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01_a), vreinterpretq_f64_f32(t23_a)));
                let c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01_b), vreinterpretq_f64_f32(t23_b)));
                let d0 = u_bf16[r / 2].as_mut_ptr().add(mb * 8);
                let d1 = u_bf16[r / 2 + 1].as_mut_ptr().add(mb * 8);
                core::arch::asm!(
                    "bfcvtn  v20.4h, {c0:v}.4s",
                    "bfcvtn2 v20.8h, {c1:v}.4s",
                    "str q20, [{d0}]",
                    "bfcvtn  v21.4h, {c2:v}.4s",
                    "bfcvtn2 v21.8h, {c3:v}.4s",
                    "str q21, [{d1}]",
                    c0 = in(vreg) c0,
                    c1 = in(vreg) c1,
                    c2 = in(vreg) c2,
                    c3 = in(vreg) c3,
                    d0 = in(reg) d0,
                    d1 = in(reg) d1,
                    out("v20") _, out("v21") _,
                );
                r += 4;
            }
        }
        let vgs0 = vdupq_n_f32(gram.gam_end_s0);
        for rp in (0..16).step_by(2) {
            let s0p = sp.add((2 * rp) * 128);
            let s1p = sp.add((2 * rp + 1) * 128);
            let s2p = sp.add((2 * rp + 2) * 128);
            let s3p = sp.add((2 * rp + 3) * 128);
            for cp in (0..64).step_by(4) {
                let c0 = 2 * cp;
                let ap0 = u_bf16[rp].as_ptr();
                let ap1 = u_bf16[rp + 1].as_ptr();
                let bp0 = gram.kt_bf16[cp].as_ptr();
                let bp1 = gram.kt_bf16[cp + 1].as_ptr();
                let bp2 = gram.kt_bf16[cp + 2].as_ptr();
                let bp3 = gram.kt_bf16[cp + 3].as_ptr();
                let (mut v0, mut v1, mut v2, mut v3): (float32x4_t, float32x4_t, float32x4_t, float32x4_t);
                let (mut v4, mut v5, mut v6, mut v7): (float32x4_t, float32x4_t, float32x4_t, float32x4_t);
                core::arch::asm!(
                    "movi {v0:v}.4s, #0", "movi {v1:v}.4s, #0", "movi {v2:v}.4s, #0", "movi {v3:v}.4s, #0",
                    "movi {v4:v}.4s, #0", "movi {v5:v}.4s, #0", "movi {v6:v}.4s, #0", "movi {v7:v}.4s, #0",
                    "mov {cnt}, #12",
                    "2:",
                    "ldr q16, [{ap0}], #16",
                    "ldr q17, [{ap1}], #16",
                    "ldr q18, [{bp0}], #16",
                    "ldr q19, [{bp1}], #16",
                    "ldr q20, [{bp2}], #16",
                    "ldr q21, [{bp3}], #16",
                    "bfmmla {v0:v}.4s, v16.8h, v18.8h",
                    "bfmmla {v1:v}.4s, v16.8h, v19.8h",
                    "bfmmla {v2:v}.4s, v16.8h, v20.8h",
                    "bfmmla {v3:v}.4s, v16.8h, v21.8h",
                    "bfmmla {v4:v}.4s, v17.8h, v18.8h",
                    "bfmmla {v5:v}.4s, v17.8h, v19.8h",
                    "bfmmla {v6:v}.4s, v17.8h, v20.8h",
                    "bfmmla {v7:v}.4s, v17.8h, v21.8h",
                    "subs {cnt}, {cnt}, #1",
                    "b.ne 2b",
                    ap0 = inout(reg) ap0 => _,
                    ap1 = inout(reg) ap1 => _,
                    bp0 = inout(reg) bp0 => _,
                    bp1 = inout(reg) bp1 => _,
                    bp2 = inout(reg) bp2 => _,
                    bp3 = inout(reg) bp3 => _,
                    cnt = out(reg) _,
                    v0 = out(vreg) v0, v1 = out(vreg) v1, v2 = out(vreg) v2, v3 = out(vreg) v3,
                    v4 = out(vreg) v4, v5 = out(vreg) v5, v6 = out(vreg) v6, v7 = out(vreg) v7,
                    out("v16") _, out("v17") _, out("v18") _, out("v19") _,
                    out("v20") _, out("v21") _,
                );
                // Reassemble 2x2 tiles into 4-wide row updates: `trn1_f64(va, vb) = row0[0..4]`, `trn2_f64(va, vb) = row1[0..4]`.
                let u0a = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(v0), vreinterpretq_f64_f32(v1)));
                let u1a = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(v0), vreinterpretq_f64_f32(v1)));
                let u0b = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(v2), vreinterpretq_f64_f32(v3)));
                let u1b = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(v2), vreinterpretq_f64_f32(v3)));
                let u2a = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(v4), vreinterpretq_f64_f32(v5)));
                let u3a = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(v4), vreinterpretq_f64_f32(v5)));
                let u2b = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(v6), vreinterpretq_f64_f32(v7)));
                let u3b = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(v6), vreinterpretq_f64_f32(v7)));
                vst1q_f32(s0p.add(c0), vfmaq_f32(u0a, vld1q_f32(s0p.add(c0)), vgs0));
                vst1q_f32(s0p.add(c0 + 4), vfmaq_f32(u0b, vld1q_f32(s0p.add(c0 + 4)), vgs0));
                vst1q_f32(s1p.add(c0), vfmaq_f32(u1a, vld1q_f32(s1p.add(c0)), vgs0));
                vst1q_f32(s1p.add(c0 + 4), vfmaq_f32(u1b, vld1q_f32(s1p.add(c0 + 4)), vgs0));
                vst1q_f32(s2p.add(c0), vfmaq_f32(u2a, vld1q_f32(s2p.add(c0)), vgs0));
                vst1q_f32(s2p.add(c0 + 4), vfmaq_f32(u2b, vld1q_f32(s2p.add(c0 + 4)), vgs0));
                vst1q_f32(s3p.add(c0), vfmaq_f32(u3a, vld1q_f32(s3p.add(c0)), vgs0));
                vst1q_f32(s3p.add(c0 + 4), vfmaq_f32(u3b, vld1q_f32(s3p.add(c0 + 4)), vgs0));
            }
        }
    }
}

#[derive(Clone)]
struct Wy16Gram {
    kq_t: [[f32; 64]; 128],
    a_mat: [[f32; 48]; 48],
    b_mat: [[f32; 48]; 16],
    gam0_p: [f32; 48],
    gam0_q: [f32; 16],
    gam_end_u: [f32; 48],
    beta: [f32; 48],
    gam_end_s0: f32,
}

#[cfg(target_arch = "aarch64")]
impl Default for Wy16Gram {
    fn default() -> Self {
        Self {
            kq_t: [[0.0; 64]; 128],
            a_mat: [[0.0; 48]; 48],
            b_mat: [[0.0; 48]; 16],
            gam0_p: [0.0; 48],
            gam0_q: [0.0; 16],
            gam_end_u: [0.0; 48],
            beta: [0.0; 48],
            gam_end_s0: 1.0,
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot128_neon(a: *const f32, b: *const f32) -> f32 {
    use core::arch::aarch64::*;
    unsafe {
        let (mut s0, mut s1, mut s2, mut s3) =
            (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut c = 0usize;
        while c < 128 {
            s0 = vfmaq_f32(s0, vld1q_f32(a.add(c)), vld1q_f32(b.add(c)));
            s1 = vfmaq_f32(s1, vld1q_f32(a.add(c + 4)), vld1q_f32(b.add(c + 4)));
            s2 = vfmaq_f32(s2, vld1q_f32(a.add(c + 8)), vld1q_f32(b.add(c + 8)));
            s3 = vfmaq_f32(s3, vld1q_f32(a.add(c + 12)), vld1q_f32(b.add(c + 12)));
            c += 16;
        }
        vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)))
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn gdp_precompute_wy16_gram(
    gram: &mut Wy16Gram,
    mixed_ro: &[f32],
    beta: &[f32],
    g_val: &[f32],
    hi: usize,
    t0: usize,
    ng: usize,
    ch: usize,
    d_q: usize,
    q_scale: f32,
) {
    use core::arch::aarch64::*;
    let mut kq_ptrs = [core::ptr::null::<f32>(); 64];
    let mut gamma = [1.0f64; 48];
    let mp = mixed_ro.as_ptr();
    unsafe {
        for tau in 0..16 {
            let t = t0 + tau;
            let base = t * ch;
            kq_ptrs[48 + tau] = mp.add(base + hi * 128);
            kq_ptrs[3 * tau] = mp.add(base + d_q + hi * 128);
            kq_ptrs[3 * tau + 1] = mp.add(base + d_q + (ng + hi) * 128);
            kq_ptrs[3 * tau + 2] = mp.add(base + d_q + (2 * ng + hi) * 128);
            gamma[3 * tau] = g_val[t * ng + hi].exp() as f64;
            gram.beta[3 * tau] = beta[t * ng * 3 + hi];
            gram.beta[3 * tau + 1] = beta[t * ng * 3 + ng + hi];
            gram.beta[3 * tau + 2] = beta[t * ng * 3 + 2 * ng + hi];
        }
        // Pre-transpose `[K; Q]` (`64 x 128`) into `gram.kq_t[128][64]` once per head-chunk via 4x4 NEON `vtrn`.
        let mut j = 0usize;
        while j < 64 {
            let (p0, p1, p2, p3) = (kq_ptrs[j], kq_ptrs[j + 1], kq_ptrs[j + 2], kq_ptrs[j + 3]);
            let mut c = 0usize;
            while c < 128 {
                let r0 = vld1q_f32(p0.add(c));
                let r1 = vld1q_f32(p1.add(c));
                let r2 = vld1q_f32(p2.add(c));
                let r3 = vld1q_f32(p3.add(c));
                let t01_a = vtrn1q_f32(r0, r1);
                let t01_b = vtrn2q_f32(r0, r1);
                let t23_a = vtrn1q_f32(r2, r3);
                let t23_b = vtrn2q_f32(r2, r3);
                let c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01_a), vreinterpretq_f64_f32(t23_a)));
                let c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01_b), vreinterpretq_f64_f32(t23_b)));
                let c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01_a), vreinterpretq_f64_f32(t23_a)));
                let c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01_b), vreinterpretq_f64_f32(t23_b)));
                vst1q_f32(gram.kq_t[c].as_mut_ptr().add(j), c0);
                vst1q_f32(gram.kq_t[c + 1].as_mut_ptr().add(j), c1);
                vst1q_f32(gram.kq_t[c + 2].as_mut_ptr().add(j), c2);
                vst1q_f32(gram.kq_t[c + 3].as_mut_ptr().add(j), c3);
                c += 4;
            }
            j += 4;
        }
        let mut gam = [[0.0f64; 49]; 49];
        for a in 0..=48 {
            gam[a][a] = 1.0;
            for b in (a + 1)..=48 {
                gam[a][b] = gam[a][b - 1] * gamma[b - 1];
            }
        }
        gram.gam_end_s0 = gam[0][48] as f32;
        for i in 0..48 {
            gram.gam0_p[i] = gam[0][i + 1] as f32;
            gram.gam_end_u[i] = gam[i + 1][48] as f32;
            for m in 0..i {
                let d = dot128_neon(kq_ptrs[m], kq_ptrs[i]);
                gram.a_mat[i][m] = (gam[m + 1][i + 1] * (d as f64)) as f32;
            }
        }
        let qs = q_scale as f64;
        for tau in 0..16 {
            let se = 3 * tau + 3;
            gram.gam0_q[tau] = (qs * gam[0][se]) as f32;
            for m in 0..se {
                let d = dot128_neon(kq_ptrs[m], kq_ptrs[48 + tau]);
                gram.b_mat[tau][m] = (qs * gam[m + 1][se] * (d as f64)) as f32;
            }
        }
    }
}

/// Applies exact closed-form WY Chunk-16 (`M = 48` rank-1 steps) to one 32-row L1d-resident state half (`st_half[32][128]`).
/// Sweeps `st_half` (`16 KiB`) only once for `[P | Q0] = S_0 [K^T | Q^T]` and once for `S_48 = gam * S_0 + U_tilde^T K`
/// using 4x16 register-blocked NEON `vfmaq_laneq_f32` GEMMs (`0` horizontal reduction stalls).
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn gdp_apply_wy16_half_neon(
    st_half: &mut [f32],
    gram: &Wy16Gram,
    mixed_ro: &[f32],
    hi: usize,
    r0: usize,
    t0: usize,
    ng: usize,
    ch: usize,
    d_q: usize,
    d_k: usize,
    out_ptr: *mut f32,
) {
    use core::arch::aarch64::*;
    let mp = mixed_ro.as_ptr();
    let sp = st_half.as_mut_ptr();
    unsafe {
        let mut k_ptrs = [core::ptr::null::<f32>(); 48];
        for tau in 0..16 {
            let base = (t0 + tau) * ch;
            k_ptrs[3 * tau] = mp.add(base + d_q + hi * 128);
            k_ptrs[3 * tau + 1] = mp.add(base + d_q + (ng + hi) * 128);
            k_ptrs[3 * tau + 2] = mp.add(base + d_q + (2 * ng + hi) * 128);
        }
        let kq_t = &gram.kq_t;

        // GEMM 1: `pq_col[64][32] = (st_half[32][128] * kq_t[128][64])^T` via 4x16 NEON FMA tiles + 4x4 register transpose.
        let mut pq_col = [[0.0f32; 32]; 64];
        let mut r_blk = 0usize;
        while r_blk < 32 {
            let s0p = sp.add(r_blk * 128);
            let s1p = sp.add((r_blk + 1) * 128);
            let s2p = sp.add((r_blk + 2) * 128);
            let s3p = sp.add((r_blk + 3) * 128);
            let mut j_blk = 0usize;
            while j_blk < 64 {
                let (mut c00, mut c01, mut c02, mut c03) =
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let (mut c10, mut c11, mut c12, mut c13) =
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let (mut c20, mut c21, mut c22, mut c23) =
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let (mut c30, mut c31, mut c32, mut c33) =
                    (vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let mut c = 0usize;
                while c < 128 {
                    let sv0 = vld1q_f32(s0p.add(c));
                    let sv1 = vld1q_f32(s1p.add(c));
                    let sv2 = vld1q_f32(s2p.add(c));
                    let sv3 = vld1q_f32(s3p.add(c));

                    let bp0 = kq_t[c].as_ptr().add(j_blk);
                    let (b0, b1, b2, b3) = (vld1q_f32(bp0), vld1q_f32(bp0.add(4)), vld1q_f32(bp0.add(8)), vld1q_f32(bp0.add(12)));
                    c00 = vfmaq_laneq_f32::<0>(c00, b0, sv0);
                    c01 = vfmaq_laneq_f32::<0>(c01, b1, sv0);
                    c02 = vfmaq_laneq_f32::<0>(c02, b2, sv0);
                    c03 = vfmaq_laneq_f32::<0>(c03, b3, sv0);
                    c10 = vfmaq_laneq_f32::<0>(c10, b0, sv1);
                    c11 = vfmaq_laneq_f32::<0>(c11, b1, sv1);
                    c12 = vfmaq_laneq_f32::<0>(c12, b2, sv1);
                    c13 = vfmaq_laneq_f32::<0>(c13, b3, sv1);
                    c20 = vfmaq_laneq_f32::<0>(c20, b0, sv2);
                    c21 = vfmaq_laneq_f32::<0>(c21, b1, sv2);
                    c22 = vfmaq_laneq_f32::<0>(c22, b2, sv2);
                    c23 = vfmaq_laneq_f32::<0>(c23, b3, sv2);
                    c30 = vfmaq_laneq_f32::<0>(c30, b0, sv3);
                    c31 = vfmaq_laneq_f32::<0>(c31, b1, sv3);
                    c32 = vfmaq_laneq_f32::<0>(c32, b2, sv3);
                    c33 = vfmaq_laneq_f32::<0>(c33, b3, sv3);

                    let bp1 = kq_t[c + 1].as_ptr().add(j_blk);
                    let (b0, b1, b2, b3) = (vld1q_f32(bp1), vld1q_f32(bp1.add(4)), vld1q_f32(bp1.add(8)), vld1q_f32(bp1.add(12)));
                    c00 = vfmaq_laneq_f32::<1>(c00, b0, sv0);
                    c01 = vfmaq_laneq_f32::<1>(c01, b1, sv0);
                    c02 = vfmaq_laneq_f32::<1>(c02, b2, sv0);
                    c03 = vfmaq_laneq_f32::<1>(c03, b3, sv0);
                    c10 = vfmaq_laneq_f32::<1>(c10, b0, sv1);
                    c11 = vfmaq_laneq_f32::<1>(c11, b1, sv1);
                    c12 = vfmaq_laneq_f32::<1>(c12, b2, sv1);
                    c13 = vfmaq_laneq_f32::<1>(c13, b3, sv1);
                    c20 = vfmaq_laneq_f32::<1>(c20, b0, sv2);
                    c21 = vfmaq_laneq_f32::<1>(c21, b1, sv2);
                    c22 = vfmaq_laneq_f32::<1>(c22, b2, sv2);
                    c23 = vfmaq_laneq_f32::<1>(c23, b3, sv2);
                    c30 = vfmaq_laneq_f32::<1>(c30, b0, sv3);
                    c31 = vfmaq_laneq_f32::<1>(c31, b1, sv3);
                    c32 = vfmaq_laneq_f32::<1>(c32, b2, sv3);
                    c33 = vfmaq_laneq_f32::<1>(c33, b3, sv3);

                    let bp2 = kq_t[c + 2].as_ptr().add(j_blk);
                    let (b0, b1, b2, b3) = (vld1q_f32(bp2), vld1q_f32(bp2.add(4)), vld1q_f32(bp2.add(8)), vld1q_f32(bp2.add(12)));
                    c00 = vfmaq_laneq_f32::<2>(c00, b0, sv0);
                    c01 = vfmaq_laneq_f32::<2>(c01, b1, sv0);
                    c02 = vfmaq_laneq_f32::<2>(c02, b2, sv0);
                    c03 = vfmaq_laneq_f32::<2>(c03, b3, sv0);
                    c10 = vfmaq_laneq_f32::<2>(c10, b0, sv1);
                    c11 = vfmaq_laneq_f32::<2>(c11, b1, sv1);
                    c12 = vfmaq_laneq_f32::<2>(c12, b2, sv1);
                    c13 = vfmaq_laneq_f32::<2>(c13, b3, sv1);
                    c20 = vfmaq_laneq_f32::<2>(c20, b0, sv2);
                    c21 = vfmaq_laneq_f32::<2>(c21, b1, sv2);
                    c22 = vfmaq_laneq_f32::<2>(c22, b2, sv2);
                    c23 = vfmaq_laneq_f32::<2>(c23, b3, sv2);
                    c30 = vfmaq_laneq_f32::<2>(c30, b0, sv3);
                    c31 = vfmaq_laneq_f32::<2>(c31, b1, sv3);
                    c32 = vfmaq_laneq_f32::<2>(c32, b2, sv3);
                    c33 = vfmaq_laneq_f32::<2>(c33, b3, sv3);

                    let bp3 = kq_t[c + 3].as_ptr().add(j_blk);
                    let (b0, b1, b2, b3) = (vld1q_f32(bp3), vld1q_f32(bp3.add(4)), vld1q_f32(bp3.add(8)), vld1q_f32(bp3.add(12)));
                    c00 = vfmaq_laneq_f32::<3>(c00, b0, sv0);
                    c01 = vfmaq_laneq_f32::<3>(c01, b1, sv0);
                    c02 = vfmaq_laneq_f32::<3>(c02, b2, sv0);
                    c03 = vfmaq_laneq_f32::<3>(c03, b3, sv0);
                    c10 = vfmaq_laneq_f32::<3>(c10, b0, sv1);
                    c11 = vfmaq_laneq_f32::<3>(c11, b1, sv1);
                    c12 = vfmaq_laneq_f32::<3>(c12, b2, sv1);
                    c13 = vfmaq_laneq_f32::<3>(c13, b3, sv1);
                    c20 = vfmaq_laneq_f32::<3>(c20, b0, sv2);
                    c21 = vfmaq_laneq_f32::<3>(c21, b1, sv2);
                    c22 = vfmaq_laneq_f32::<3>(c22, b2, sv2);
                    c23 = vfmaq_laneq_f32::<3>(c23, b3, sv2);
                    c30 = vfmaq_laneq_f32::<3>(c30, b0, sv3);
                    c31 = vfmaq_laneq_f32::<3>(c31, b1, sv3);
                    c32 = vfmaq_laneq_f32::<3>(c32, b2, sv3);
                    c33 = vfmaq_laneq_f32::<3>(c33, b3, sv3);
                    c += 4;
                }
                for (sub, (r0v, r1v, r2v, r3v)) in [
                    (0usize, (c00, c10, c20, c30)),
                    (4, (c01, c11, c21, c31)),
                    (8, (c02, c12, c22, c32)),
                    (12, (c03, c13, c23, c33)),
                ] {
                    let t01_a = vtrn1q_f32(r0v, r1v);
                    let t01_b = vtrn2q_f32(r0v, r1v);
                    let t23_a = vtrn1q_f32(r2v, r3v);
                    let t23_b = vtrn2q_f32(r2v, r3v);
                    let col0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01_a), vreinterpretq_f64_f32(t23_a)));
                    let col1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t01_b), vreinterpretq_f64_f32(t23_b)));
                    let col2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01_a), vreinterpretq_f64_f32(t23_a)));
                    let col3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t01_b), vreinterpretq_f64_f32(t23_b)));
                    vst1q_f32(pq_col[j_blk + sub].as_mut_ptr().add(r_blk), col0);
                    vst1q_f32(pq_col[j_blk + sub + 1].as_mut_ptr().add(r_blk), col1);
                    vst1q_f32(pq_col[j_blk + sub + 2].as_mut_ptr().add(r_blk), col2);
                    vst1q_f32(pq_col[j_blk + sub + 3].as_mut_ptr().add(r_blk), col3);
                }
                j_blk += 16;
            }
            r_blk += 4;
        }

        // Step B: 8-register triangular solve for `u_buf[48][32]` (`6 KiB` L1 stack, zero touches of `st_half`!).
        let mut u_buf = [[0.0f32; 32]; 48];
        for i in 0..48 {
            let vg0 = vdupq_n_f32(gram.gam0_p[i]);
            let pp = pq_col[i].as_ptr();
            let mut w0 = vmulq_f32(vld1q_f32(pp), vg0);
            let mut w1 = vmulq_f32(vld1q_f32(pp.add(4)), vg0);
            let mut w2 = vmulq_f32(vld1q_f32(pp.add(8)), vg0);
            let mut w3 = vmulq_f32(vld1q_f32(pp.add(12)), vg0);
            let mut w4 = vmulq_f32(vld1q_f32(pp.add(16)), vg0);
            let mut w5 = vmulq_f32(vld1q_f32(pp.add(20)), vg0);
            let mut w6 = vmulq_f32(vld1q_f32(pp.add(24)), vg0);
            let mut w7 = vmulq_f32(vld1q_f32(pp.add(28)), vg0);
            let arow = &gram.a_mat[i];
            for m in 0..i {
                let va = vdupq_n_f32(arow[m]);
                let up = u_buf[m].as_ptr();
                w0 = vfmaq_f32(w0, vld1q_f32(up), va);
                w1 = vfmaq_f32(w1, vld1q_f32(up.add(4)), va);
                w2 = vfmaq_f32(w2, vld1q_f32(up.add(8)), va);
                w3 = vfmaq_f32(w3, vld1q_f32(up.add(12)), va);
                w4 = vfmaq_f32(w4, vld1q_f32(up.add(16)), va);
                w5 = vfmaq_f32(w5, vld1q_f32(up.add(20)), va);
                w6 = vfmaq_f32(w6, vld1q_f32(up.add(24)), va);
                w7 = vfmaq_f32(w7, vld1q_f32(up.add(28)), va);
            }
            let tau = i / 3;
            let step = i % 3;
            let vp = mp.add((t0 + tau) * ch + d_q + d_k + (step * ng + hi) * 64 + r0);
            let vb = vdupq_n_f32(gram.beta[i]);
            let dst_u = u_buf[i].as_mut_ptr();
            vst1q_f32(dst_u, vmulq_f32(vsubq_f32(vld1q_f32(vp), w0), vb));
            vst1q_f32(dst_u.add(4), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(4)), w1), vb));
            vst1q_f32(dst_u.add(8), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(8)), w2), vb));
            vst1q_f32(dst_u.add(12), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(12)), w3), vb));
            vst1q_f32(dst_u.add(16), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(16)), w4), vb));
            vst1q_f32(dst_u.add(20), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(20)), w5), vb));
            vst1q_f32(dst_u.add(24), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(24)), w6), vb));
            vst1q_f32(dst_u.add(28), vmulq_f32(vsubq_f32(vld1q_f32(vp.add(28)), w7), vb));
        }

        // Step C: emit all 16 token outputs `out[(t0 + tau) * ng * 64 + hi * 64 + r0 .. + 32]`.
        for tau in 0..16 {
            let vgq = vdupq_n_f32(gram.gam0_q[tau]);
            let qp = pq_col[48 + tau].as_ptr();
            let mut o0 = vmulq_f32(vld1q_f32(qp), vgq);
            let mut o1 = vmulq_f32(vld1q_f32(qp.add(4)), vgq);
            let mut o2 = vmulq_f32(vld1q_f32(qp.add(8)), vgq);
            let mut o3 = vmulq_f32(vld1q_f32(qp.add(12)), vgq);
            let mut o4 = vmulq_f32(vld1q_f32(qp.add(16)), vgq);
            let mut o5 = vmulq_f32(vld1q_f32(qp.add(20)), vgq);
            let mut o6 = vmulq_f32(vld1q_f32(qp.add(24)), vgq);
            let mut o7 = vmulq_f32(vld1q_f32(qp.add(28)), vgq);
            let brow = &gram.b_mat[tau];
            for m in 0..(3 * tau + 3) {
                let vb = vdupq_n_f32(brow[m]);
                let up = u_buf[m].as_ptr();
                o0 = vfmaq_f32(o0, vld1q_f32(up), vb);
                o1 = vfmaq_f32(o1, vld1q_f32(up.add(4)), vb);
                o2 = vfmaq_f32(o2, vld1q_f32(up.add(8)), vb);
                o3 = vfmaq_f32(o3, vld1q_f32(up.add(12)), vb);
                o4 = vfmaq_f32(o4, vld1q_f32(up.add(16)), vb);
                o5 = vfmaq_f32(o5, vld1q_f32(up.add(20)), vb);
                o6 = vfmaq_f32(o6, vld1q_f32(up.add(24)), vb);
                o7 = vfmaq_f32(o7, vld1q_f32(up.add(28)), vb);
            }
            let od = out_ptr.add((t0 + tau) * ng * 64 + hi * 64 + r0);
            vst1q_f32(od, o0);
            vst1q_f32(od.add(4), o1);
            vst1q_f32(od.add(8), o2);
            vst1q_f32(od.add(12), o3);
            vst1q_f32(od.add(16), o4);
            vst1q_f32(od.add(20), o5);
            vst1q_f32(od.add(24), o6);
            vst1q_f32(od.add(28), o7);
        }

        // Step D: pre-scale `u_buf[m] *= gam_end_u[m]`, then ONE 4x16 NEON FMA rank-48 update of `st_half[32][128]`!
        for m in 0..48 {
            let vge = vdupq_n_f32(gram.gam_end_u[m]);
            let up = u_buf[m].as_mut_ptr();
            let mut r = 0usize;
            while r < 32 {
                vst1q_f32(up.add(r), vmulq_f32(vld1q_f32(up.add(r)), vge));
                r += 4;
            }
        }
        let vgs0 = vdupq_n_f32(gram.gam_end_s0);
        let mut r_blk = 0usize;
        while r_blk < 32 {
            let s0p = sp.add(r_blk * 128);
            let s1p = sp.add((r_blk + 1) * 128);
            let s2p = sp.add((r_blk + 2) * 128);
            let s3p = sp.add((r_blk + 3) * 128);
            let mut c_blk = 0usize;
            while c_blk < 128 {
                let mut a00 = vmulq_f32(vld1q_f32(s0p.add(c_blk)), vgs0);
                let mut a01 = vmulq_f32(vld1q_f32(s0p.add(c_blk + 4)), vgs0);
                let mut a02 = vmulq_f32(vld1q_f32(s0p.add(c_blk + 8)), vgs0);
                let mut a03 = vmulq_f32(vld1q_f32(s0p.add(c_blk + 12)), vgs0);
                let mut a10 = vmulq_f32(vld1q_f32(s1p.add(c_blk)), vgs0);
                let mut a11 = vmulq_f32(vld1q_f32(s1p.add(c_blk + 4)), vgs0);
                let mut a12 = vmulq_f32(vld1q_f32(s1p.add(c_blk + 8)), vgs0);
                let mut a13 = vmulq_f32(vld1q_f32(s1p.add(c_blk + 12)), vgs0);
                let mut a20 = vmulq_f32(vld1q_f32(s2p.add(c_blk)), vgs0);
                let mut a21 = vmulq_f32(vld1q_f32(s2p.add(c_blk + 4)), vgs0);
                let mut a22 = vmulq_f32(vld1q_f32(s2p.add(c_blk + 8)), vgs0);
                let mut a23 = vmulq_f32(vld1q_f32(s2p.add(c_blk + 12)), vgs0);
                let mut a30 = vmulq_f32(vld1q_f32(s3p.add(c_blk)), vgs0);
                let mut a31 = vmulq_f32(vld1q_f32(s3p.add(c_blk + 4)), vgs0);
                let mut a32 = vmulq_f32(vld1q_f32(s3p.add(c_blk + 8)), vgs0);
                let mut a33 = vmulq_f32(vld1q_f32(s3p.add(c_blk + 12)), vgs0);

                for m in 0..48 {
                    let u4 = vld1q_f32(u_buf[m].as_ptr().add(r_blk));
                    let kp = k_ptrs[m].add(c_blk);
                    let (k0, k1, k2, k3) = (vld1q_f32(kp), vld1q_f32(kp.add(4)), vld1q_f32(kp.add(8)), vld1q_f32(kp.add(12)));
                    a00 = vfmaq_laneq_f32::<0>(a00, k0, u4);
                    a01 = vfmaq_laneq_f32::<0>(a01, k1, u4);
                    a02 = vfmaq_laneq_f32::<0>(a02, k2, u4);
                    a03 = vfmaq_laneq_f32::<0>(a03, k3, u4);
                    a10 = vfmaq_laneq_f32::<1>(a10, k0, u4);
                    a11 = vfmaq_laneq_f32::<1>(a11, k1, u4);
                    a12 = vfmaq_laneq_f32::<1>(a12, k2, u4);
                    a13 = vfmaq_laneq_f32::<1>(a13, k3, u4);
                    a20 = vfmaq_laneq_f32::<2>(a20, k0, u4);
                    a21 = vfmaq_laneq_f32::<2>(a21, k1, u4);
                    a22 = vfmaq_laneq_f32::<2>(a22, k2, u4);
                    a23 = vfmaq_laneq_f32::<2>(a23, k3, u4);
                    a30 = vfmaq_laneq_f32::<3>(a30, k0, u4);
                    a31 = vfmaq_laneq_f32::<3>(a31, k1, u4);
                    a32 = vfmaq_laneq_f32::<3>(a32, k2, u4);
                    a33 = vfmaq_laneq_f32::<3>(a33, k3, u4);
                }

                vst1q_f32(s0p.add(c_blk), a00);
                vst1q_f32(s0p.add(c_blk + 4), a01);
                vst1q_f32(s0p.add(c_blk + 8), a02);
                vst1q_f32(s0p.add(c_blk + 12), a03);
                vst1q_f32(s1p.add(c_blk), a10);
                vst1q_f32(s1p.add(c_blk + 4), a11);
                vst1q_f32(s1p.add(c_blk + 8), a12);
                vst1q_f32(s1p.add(c_blk + 12), a13);
                vst1q_f32(s2p.add(c_blk), a20);
                vst1q_f32(s2p.add(c_blk + 4), a21);
                vst1q_f32(s2p.add(c_blk + 8), a22);
                vst1q_f32(s2p.add(c_blk + 12), a23);
                vst1q_f32(s3p.add(c_blk), a30);
                vst1q_f32(s3p.add(c_blk + 4), a31);
                vst1q_f32(s3p.add(c_blk + 8), a32);
                vst1q_f32(s3p.add(c_blk + 12), a33);
                c_blk += 16;
            }
            r_blk += 4;
        }
    }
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
    // Split each head's 64 independent state rows into 2x32-row halves (`16 KiB` L1d, 24 or 48 balanced tasks across 8 cores),
    // and run exact closed-form WY Chunk-16 (`M = 48`) NEON block-GEMM updates when `TORC_NEMO_GDP_WY=1`.
    if (ng == 12 || ng == 24) && v == 64 && d == 128 && r == 3 && n >= 16 && !crate::pool::in_job() {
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
        #[cfg(target_arch = "aarch64")]
        if nemo_gdp_wy() {
            let n_chunks = n / 16;
            let n_wy = n_chunks * 16;
            if nemo_gdp_bf16() {
                thread_local! {
                    static TL_WY_GRAMS_BF16: core::cell::RefCell<Vec<Wy16GramBf16>> = const { core::cell::RefCell::new(Vec::new()) };
                }
                TL_WY_GRAMS_BF16.with(|cell| {
                    let mut grams = cell.borrow_mut();
                    let need_g = ng * n_chunks;
                    if grams.len() < need_g {
                        grams.resize_with(need_g, Wy16GramBf16::default);
                        advise_hugepage(unsafe {
                            core::slice::from_raw_parts(
                                grams.as_ptr().cast::<u8>(),
                                grams.len() * core::mem::size_of::<Wy16GramBf16>(),
                            )
                        });
                    }
                    let gp = SyncPtr::new(&mut grams[..need_g]);
                    each(need_g, &|idx| {
                        let hi = idx / n_chunks;
                        let ci = idx % n_chunks;
                        // SAFETY: each `(hi, ci)` owns disjoint `grams[idx]`.
                        let g = unsafe { &mut *gp.at(idx) };
                        unsafe {
                            gdp_precompute_wy16_gram_bf16(g, mixed_ro, beta, g_val, hi, ci * 16, ng, ch, d_q, q_scale);
                        }
                    });
                    let grams_ro: &[Wy16GramBf16] = &grams[..need_g];
                    each(ng * 2, &|ti| {
                        let hi = ti / 2;
                        let half = ti % 2;
                        let r0 = half * 32;
                        // SAFETY: each `(hi, half)` owns disjoint 32-row half of `ssm` and disjoint 32-elem half of `out`.
                        let st_half = unsafe { sp.slice(hi * state_stride + r0 * d, 32 * d) };
                        for ci in 0..n_chunks {
                            unsafe {
                                gdp_apply_wy16_half_bf16(
                                    st_half,
                                    &grams_ro[hi * n_chunks + ci],
                                    mixed_ro,
                                    hi,
                                    r0,
                                    ci * 16,
                                    ng,
                                    ch,
                                    d_q,
                                    d_k,
                                    op.at(0),
                                );
                            }
                        }
                        for t in n_wy..n {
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
                });
                return;
            }
            thread_local! {
                static TL_WY_GRAMS: core::cell::RefCell<Vec<Wy16Gram>> = const { core::cell::RefCell::new(Vec::new()) };
            }
            TL_WY_GRAMS.with(|cell| {
                let mut grams = cell.borrow_mut();
                let need_g = ng * n_chunks;
                if grams.len() < need_g {
                    grams.resize_with(need_g, Wy16Gram::default);
                    advise_hugepage(unsafe {
                        core::slice::from_raw_parts(
                            grams.as_ptr().cast::<u8>(),
                            grams.len() * core::mem::size_of::<Wy16Gram>(),
                        )
                    });
                }
                let gp = SyncPtr::new(&mut grams[..need_g]);
                each(need_g, &|idx| {
                    let hi = idx / n_chunks;
                    let ci = idx % n_chunks;
                    // SAFETY: each `(hi, ci)` owns disjoint `grams[idx]`.
                    let g = unsafe { &mut *gp.at(idx) };
                    unsafe {
                        gdp_precompute_wy16_gram(g, mixed_ro, beta, g_val, hi, ci * 16, ng, ch, d_q, q_scale);
                    }
                });
                let grams_ro: &[Wy16Gram] = &grams[..need_g];
                each(ng * 2, &|ti| {
                    let hi = ti / 2;
                    let half = ti % 2;
                    let r0 = half * 32;
                    // SAFETY: each `(hi, half)` owns disjoint 32-row half of `ssm` and disjoint 32-elem half of `out`.
                    let st_half = unsafe { sp.slice(hi * state_stride + r0 * d, 32 * d) };
                    for ci in 0..n_chunks {
                        unsafe {
                            gdp_apply_wy16_half_neon(
                                st_half,
                                &grams_ro[hi * n_chunks + ci],
                                mixed_ro,
                                hi,
                                r0,
                                ci * 16,
                                ng,
                                ch,
                                d_q,
                                d_k,
                                op.at(0),
                            );
                        }
                    }
                    for t in n_wy..n {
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
            });
            return;
        }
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
        let tol = if nemo_gdp_bf16() { 1.5e-2 } else { 5e-5 };
        assert!(max_o < tol && max_s < tol, "half-head WY split diverged: max_o={max_o} max_s={max_s} (tol={tol})");
    }

    #[test]
    fn gdp_wy_chunk16_matches_sequential_67tok_ng12_and_ng24() {
        let _g = crate::pool::one_caller();
        for ng in [12usize, 24] {
            let (d, v, r, n) = (128usize, 64usize, 3usize, 67usize);
            let ch = ng * (d + d * r + v * r);
            let q_scale = 1.0f32 / (d as f32).sqrt();
            let mut s_full: Vec<f32> = (0..ng * v * d).map(|i| ((i * 29 + 11) % 103) as f32 * 0.01 - 0.5).collect();
            let mut s_wy = s_full.clone();
            let mut m_full: Vec<f32> = (0..n * ch).map(|i| ((i * 23 + 3) % 97) as f32 * 0.02 - 0.9).collect();
            let mut m_wy = m_full.clone();
            let beta: Vec<f32> = (0..n * ng * r).map(|i| 0.15 + ((i * 17) % 60) as f32 * 0.01).collect();
            let g_val: Vec<f32> = (0..n * ng).map(|i| -0.02 - ((i * 11) % 25) as f32 * 0.015).collect();
            let mut o_wy = vec![0.0f32; n * ng * v];
            run_gdp_rec(&mut s_wy, None, &mut m_wy, &beta, &g_val, ng, d, v, r, ch, n, q_scale, &mut o_wy);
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
                    gdp_head_step(
                        st,
                        q,
                        [k0, k1, k2],
                        [v0, v1, v2],
                        alpha,
                        betas,
                        q_scale,
                        &mut o_full[t * ng * v + hi * v..t * ng * v + (hi + 1) * v],
                        v,
                        d,
                    );
                }
            }
            let max_o = o_wy.iter().zip(&o_full).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_s = s_wy.iter().zip(&s_full).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let tol = if nemo_gdp_bf16() { 2.5e-2 } else { 5e-5 };
            assert!(max_o < tol && max_s < tol, "ng={ng} WY-67 diverged: max_o={max_o} max_s={max_s} (tol={tol})");
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn indexer_i8mm_matches_dotprod_0ulp() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") || !std::arch::is_aarch64_feature_detected!("i8mm") {
            return;
        }
        let nq = 7usize;
        let max_av = 131usize;
        let top_k = 32usize;
        let mut qi8_all = [[0i8; 512]; 7];
        let mut ws_all = [[0.0f32; 4]; 7];
        let avails = [131usize, 130, 99, 64, 33, 32, 128];
        for q in 0..nq {
            for i in 0..512 {
                qi8_all[q][i] = (((q * 73 + i * 19 + 5) % 241) as i32 - 120) as i8;
            }
            ws_all[q] = [0.021 * (q as f32 + 1.0), -0.015, 0.037, -0.009];
        }
        let idx_k: Vec<i8> = (0..max_av * 128).map(|i| (((i * 31 + 13) % 251) as i32 - 125) as i8).collect();
        let idx_ks: Vec<f32> = (0..max_av).map(|i| 0.012 + (i as f32) * 0.0007).collect();
        let mut out_dot: Vec<Vec<(f32, u32)>> = (0..nq).map(|_| Vec::new()).collect();
        let mut out_mm: Vec<Vec<(f32, u32)>> = (0..nq).map(|_| Vec::new()).collect();
        unsafe {
            score_indexer_topk_multi_4x128_neon(&idx_k, &idx_ks, &qi8_all, &ws_all, &avails, max_av, top_k, &mut out_dot);
            score_indexer_topk_multi_4x128_i8mm(&idx_k, &idx_ks, &qi8_all, &ws_all, &avails, max_av, top_k, &mut out_mm);
        }
        let cmp = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        for q in 0..nq {
            out_dot[q].sort_by(cmp);
            out_mm[q].sort_by(cmp);
            assert_eq!(out_dot[q].len(), out_mm[q].len(), "q={q} len");
            for (a, b) in out_dot[q].iter().zip(&out_mm[q]) {
                assert!(a.0.to_bits() == b.0.to_bits() && a.1 == b.1, "q={q} mismatch {a:?} vs {b:?}");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn gemm_q45k_lay_matches_matmul_0ulp() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") || !std::arch::is_aarch64_feature_detected!("i8mm") {
            return;
        }
        let (rows, cols) = (16usize, 512usize);
        let nb = cols / 256;
        let rb = nb * 144;
        let src: Vec<f32> = (0..rows * cols).map(|i| ((i * 37 + 7) % 113) as f32 * 0.02 - 1.1).collect();
        let mut q4 = vec![0u8; rows * rb];
        for r in 0..rows {
            quantize_row_q4_k(&src[r * cols..(r + 1) * cols], &mut q4[r * rb..(r + 1) * rb]);
        }
        let quad = nb * kernels::neon::q45k_lay_bytes(false);
        let mut lay = vec![0u8; (rows / 4) * quad];
        for q in 0..(rows / 4) {
            kernels::neon::q45k_lay4(false, &q4[q * 4 * rb..(q + 1) * 4 * rb], rb, nb, &mut lay[q * quad..(q + 1) * quad]);
        }
        for m in [1usize, 4, 5, 7, 15, 16] {
            let xf: Vec<f32> = (0..m * cols).map(|i| ((i * 41 + 9) % 97) as f32 * 0.03 - 1.4).collect();
            let mut xq = Q8::new(m * nb);
            for j in 0..m {
                kops::q8k_quantize_one(false, false, &xf[j * cols..(j + 1) * cols], xq.sub_mut(j * nb..(j + 1) * nb));
            }
            let mut y_dot = vec![0.0f32; m * rows];
            let mut y_mm = vec![0.0f32; m * rows];
            let mut pkk = vec![kernels::neon::PackedK::default(); kernels::neon::pack_k_len(m, nb)];
            kernels::neon::pack_k(&xq.k[..m * nb], m, &mut pkk);
            unsafe {
                kernels::neon::q45k_lay_matmul(false, &lay, rows, &xq.k[..m * nb], m, y_dot.as_mut_ptr(), rows);
                kernels::neon::gemm_q45k_lay(false, &lay, rows, &pkk, m, nb, y_mm.as_mut_ptr(), rows);
            }
            for i in 0..m * rows {
                assert_eq!(y_dot[i].to_bits(), y_mm[i].to_bits(), "m={m} idx={i}: {} vs {}", y_dot[i], y_mm[i]);
            }
        }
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

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn gdp_head_step_avx512_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        let (v_dim, d) = (64usize, 128usize);
        for &alpha in &[1.0f32, 0.87f32] {
            let st0: Vec<f32> = (0..v_dim * d).map(|i| (((i * 31 + 5) % 97) as f32 / 48.0) - 1.0).collect();
            let q: Vec<f32> = (0..d).map(|i| (((i * 19 + 3) % 89) as f32 / 44.0) - 1.0).collect();
            let k0: Vec<f32> = (0..d).map(|i| (((i * 17 + 1) % 83) as f32 / 41.0) - 1.0).collect();
            let k1: Vec<f32> = (0..d).map(|i| (((i * 23 + 7) % 79) as f32 / 39.0) - 1.0).collect();
            let k2: Vec<f32> = (0..d).map(|i| (((i * 13 + 11) % 73) as f32 / 36.0) - 1.0).collect();
            let v0: Vec<f32> = (0..v_dim).map(|i| (((i * 7 + 3) % 61) as f32 / 30.0) - 1.0).collect();
            let v1: Vec<f32> = (0..v_dim).map(|i| (((i * 11 + 5) % 59) as f32 / 29.0) - 1.0).collect();
            let v2: Vec<f32> = (0..v_dim).map(|i| (((i * 13 + 9) % 53) as f32 / 26.0) - 1.0).collect();
            let betas = [0.21f32, 0.34, 0.17];
            let q_scale = 0.08838835f32;

            let mut st_ref = st0.clone();
            let mut out_ref = vec![0.0f32; v_dim];
            if alpha != 1.0 { for x in &mut st_ref { *x *= alpha; } }
            for p in 0..3 {
                let kp = [&k0[..], &k1[..], &k2[..]][p];
                let vp = [&v0[..], &v1[..], &v2[..]][p];
                for r in 0..v_dim {
                    let row = &mut st_ref[r * d..(r + 1) * d];
                    let pred = kops::dot_f32(row, kp);
                    let delta = (vp[r] - pred) * betas[p];
                    for c in 0..d { row[c] += delta * kp[c]; }
                }
            }
            for r in 0..v_dim {
                out_ref[r] = kops::dot_f32(&st_ref[r * d..(r + 1) * d], &q) * q_scale;
            }

            let mut st_avx = st0;
            let mut out_avx = vec![0.0f32; v_dim];
            gdp_head_step(
                &mut st_avx, &q, [&k0, &k1, &k2], [&v0, &v1, &v2],
                alpha, betas, q_scale, &mut out_avx, v_dim, d,
            );
            let ds = st_ref.iter().zip(&st_avx).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let do_ = out_ref.iter().zip(&out_avx).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(ds < 1e-5 && do_ < 1e-5, "alpha={alpha} ds={ds} do={do_}");
        }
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

        // Also test `eval_mat_argmax` with caller-provided `Q8s` and live `audit = true`.
        let mut h2s_mat = LmHead2S::build_from_mat(head.as_mat(), rank, None).expect("build_from_mat");
        h2s_mat.audit = true;
        let mut xq = Q8::new(dm / QK);
        for q in 0..12usize {
            let mut x = vec![0.0f32; dm];
            for c in 0..dm {
                x[c] = ((q as f32 * 0.71 + (c % 32) as f32 * 0.13).sin()) * 1.1
                    + (((q * 19 + c * 7) % 53) as f32 / 53.0 - 0.5) * 0.25;
            }
            kops::q8k_quantize(&x, xq.view_mut());
            let mut full_lg = vec![0.0f32; rows];
            head.as_mat().apply(xq.view(), &mut full_lg);
            let want = crate::ops::argmax(&full_lg) as u32;
            let (got, got_v) = h2s_mat.eval_mat_argmax(&x, Some(xq.view()), head.as_mat(), rows);
            assert_eq!(got, want, "eval_mat_argmax q={q}: got={got} ({got_v}) vs want={want} ({})", full_lg[want as usize]);
        }
        assert_eq!(h2s_mat.audit_mismatch, 0, "eval_mat_argmax audit mismatch!");
        assert_eq!(h2s_mat.audit_ok, 12);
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

    #[test]
    fn fused_neon_hc_matches_scalar_reference() {
        let _g = crate::pool::one_caller();
        for &(dm, n) in &[(3072usize, 1usize), (3072, 4), (311, 5)] {
            let streams: Vec<f32> = (0..n * 3 * dm).map(|i| (i as f32 * 0.037).sin() * 1.3 - (i as f32 * 0.011).cos() * 0.7).collect();
            let upd: Vec<f32> = (0..n * dm).map(|i| (i as f32 * 0.053).cos() * 0.9).collect();
            let norm_a: Vec<f32> = (0..dm).map(|i| 0.8 + (i as f32 * 0.019).sin() * 0.2).collect();
            let norm_b: Vec<f32> = (0..dm).map(|i| 1.1 + (i as f32 * 0.023).cos() * 0.15).collect();
            let wa = [0.45f32, -0.25, 0.80];
            let wb = [-0.15f32, 0.65, 0.35];
            let ww = [0.30f32, -0.40, 0.50];
            let mix = [0.92f32, 0.04, 0.04, 0.03, 0.93, 0.04, 0.05, 0.03, 0.92];
            let eps = 1e-5f32;

            let (mut ref_a, mut ref_b) = (vec![0.0f32; n * dm], vec![0.0f32; n * dm]);
            for t in 0..n {
                let s0 = &streams[(t * 3) * dm..(t * 3 + 1) * dm];
                let s1 = &streams[(t * 3 + 1) * dm..(t * 3 + 2) * dm];
                let s2 = &streams[(t * 3 + 2) * dm..(t * 3 + 3) * dm];
                hc_read_row_scalar(s0, s1, s2, &wa, &norm_a, eps, &mut ref_a[t * dm..(t + 1) * dm]);
                hc_read_row_scalar(s0, s1, s2, &wb, &norm_b, eps, &mut ref_b[t * dm..(t + 1) * dm]);
            }
            let (mut got_a, mut got_b) = (vec![0.0f32; n * dm], vec![0.0f32; n * dm]);
            hc_read_dual(&streams, &wa, &norm_a, &mut got_a, &wb, &norm_b, &mut got_b, eps, dm, n);
            let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(max_diff(&ref_a, &got_a) < 1e-5, "dual a diff={}", max_diff(&ref_a, &got_a));
            assert!(max_diff(&ref_b, &got_b) < 1e-5, "dual b diff={}", max_diff(&ref_b, &got_b));

            let mut st_ref = streams.clone();
            let mut out_ref = vec![0.0f32; n * dm];
            for t in 0..n {
                let st = &mut st_ref[t * 3 * dm..(t + 1) * 3 * dm];
                hc_write_row_scalar(st, &mix, &ww, &upd[t * dm..(t + 1) * dm], dm);
                hc_read_row_scalar(&st[..dm], &st[dm..2 * dm], &st[2 * dm..], &wa, &norm_a, eps, &mut out_ref[t * dm..(t + 1) * dm]);
            }
            let mut st_got = streams.clone();
            let mut out_got = vec![0.0f32; n * dm];
            hc_write_and_read(&mut st_got, &mix, &ww, &upd, &wa, &norm_a, eps, dm, n, &mut out_got);
            assert!(max_diff(&st_ref, &st_got) < 1e-5, "write st diff={}", max_diff(&st_ref, &st_got));
            assert!(max_diff(&out_ref, &out_got) < 1e-5, "write+read out diff={}", max_diff(&out_ref, &out_got));
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn small_batch_routed_moe_is_zero_ulp_invariant_and_multi_indexer_exact() {
        let _g = crate::pool::one_caller();
        let (lat, d_ff, n_exp, k_used) = (768usize, 512usize, 8usize, 4usize);
        let (nb_in, nb_h) = (lat / 256, d_ff / 256);
        let up_4k_quad = nb_in * kernels::neon::q45k_lay_bytes(false);
        let dn_4k_quad = nb_h * kernels::neon::q45k_lay_bytes(false);
        let up_4x_quad = nb_in * 8 * kernels::neon::Q4X4_GROUP;
        let dn_4x_quad = nb_h * 8 * kernels::neon::Q4X4_GROUP;

        let mut slots = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let up_f: Vec<f32> = (0..d_ff * lat).map(|i| ((i + e * 37) as f32 * 0.031).sin() * 0.4).collect();
            let dn_f: Vec<f32> = (0..lat * d_ff).map(|i| ((i + e * 53) as f32 * 0.029).cos() * 0.4).collect();
            if e % 3 != 2 {
                let rb_u = nb_in * 144;
                let mut lay_u = vec![0u8; (d_ff / 4) * up_4k_quad];
                let mut tmp_u = vec![0u8; 4 * rb_u];
                for qi in 0..d_ff / 4 {
                    for r in 0..4 {
                        quantize_row_q4_k(&up_f[(qi * 4 + r) * lat..(qi * 4 + r + 1) * lat], &mut tmp_u[r * rb_u..(r + 1) * rb_u]);
                    }
                    kernels::neon::q45k_lay4(false, &tmp_u, rb_u, nb_in, &mut lay_u[qi * up_4k_quad..(qi + 1) * up_4k_quad]);
                }
                let rb_d = nb_h * 144;
                let mut lay_d = vec![0u8; (lat / 4) * dn_4k_quad];
                let mut tmp_d = vec![0u8; 4 * rb_d];
                for qi in 0..lat / 4 {
                    for r in 0..4 {
                        quantize_row_q4_k(&dn_f[(qi * 4 + r) * d_ff..(qi * 4 + r + 1) * d_ff], &mut tmp_d[r * rb_d..(r + 1) * rb_d]);
                    }
                    kernels::neon::q45k_lay4(false, &tmp_d, rb_d, nb_h, &mut lay_d[qi * dn_4k_quad..(qi + 1) * dn_4k_quad]);
                }
                slots.push(ExpSlot {
                    w: ExpWeights::Q4KLay { up: lay_u, dn: lay_d, d_ff, lat },
                    hits: std::sync::atomic::AtomicU32::new(0),
                });
            } else {
                let rb_u = nb_in * 8 * 18;
                let mut lay_u = vec![0u8; (d_ff / 4) * up_4x_quad];
                let mut tmp_u = vec![0u8; 4 * rb_u];
                for qi in 0..d_ff / 4 {
                    for r in 0..4 {
                        quantize_row_q4_0(&up_f[(qi * 4 + r) * lat..(qi * 4 + r + 1) * lat], &mut tmp_u[r * rb_u..(r + 1) * rb_u]);
                    }
                    kernels::neon::q4_0_repack4(&tmp_u, rb_u, nb_in, &mut lay_u[qi * up_4x_quad..(qi + 1) * up_4x_quad]);
                }
                let rb_d = nb_h * 8 * 18;
                let mut lay_d = vec![0u8; (lat / 4) * dn_4x_quad];
                let mut tmp_d = vec![0u8; 4 * rb_d];
                for qi in 0..lat / 4 {
                    for r in 0..4 {
                        quantize_row_q4_0(&dn_f[(qi * 4 + r) * d_ff..(qi * 4 + r + 1) * d_ff], &mut tmp_d[r * rb_d..(r + 1) * rb_d]);
                    }
                    kernels::neon::q4_0_repack4(&tmp_d, rb_d, nb_h, &mut lay_d[qi * dn_4x_quad..(qi + 1) * dn_4x_quad]);
                }
                slots.push(ExpSlot {
                    w: ExpWeights::Q4X4 { up: lay_u, dn: lay_d, d_ff, lat },
                    hits: std::sync::atomic::AtomicU32::new(0),
                });
            }
        }

        let n = 6usize;
        let x_all: Vec<f32> = (0..n * lat).map(|i| (i as f32 * 0.071).sin() * 1.2 - 0.3).collect();
        let pair_exp: [u32; 24] = [
            0, 2, 1, 5,
            0, 1, 3, 2,
            0, 2, 4, 6,
            0, 5, 2, 7,
            1, 0, 2, 3,
            4, 2, 0, 1,
        ];
        let pair_wt: [f32; 24] = [
            0.40, 0.30, 0.20, 0.10,
            0.35, 0.25, 0.25, 0.15,
            0.50, 0.20, 0.20, 0.10,
            0.45, 0.25, 0.18, 0.12,
            0.33, 0.27, 0.22, 0.18,
            0.38, 0.29, 0.19, 0.14,
        ];

        let mut single_outs = vec![0.0f32; n * lat];
        for t in 0..n {
            run_routed_small_batch_zero_ulp(
                &slots,
                &x_all[t * lat..(t + 1) * lat],
                &pair_exp[t * k_used..(t + 1) * k_used],
                &pair_wt[t * k_used..(t + 1) * k_used],
                1,
                k_used,
                lat,
                d_ff,
                16.0,
                &mut single_outs[t * lat..(t + 1) * lat],
            );
        }

        for &bs in &[2usize, 4, 6] {
            let mut batch_out = vec![0.0f32; bs * lat];
            run_routed_small_batch_zero_ulp(
                &slots,
                &x_all[..bs * lat],
                &pair_exp[..bs * k_used],
                &pair_wt[..bs * k_used],
                bs,
                k_used,
                lat,
                d_ff,
                16.0,
                &mut batch_out,
            );
            for t in 0..bs {
                for i in 0..lat {
                    let a = single_outs[t * lat + i];
                    let b = batch_out[t * lat + i];
                    assert_eq!(a.to_bits(), b.to_bits(), "0-ULP mismatch at bs={bs} t={t} i={i}: {a} vs {b}");
                }
            }
        }

        if std::arch::is_aarch64_feature_detected!("dotprod") {
            let max_av = 93usize;
            let idx_k: Vec<i8> = (0..max_av * 128).map(|i| (((i * 29 + 11) % 251) as i32 - 125) as i8).collect();
            let idx_ks: Vec<f32> = (0..max_av).map(|i| 0.01 + (i as f32) * 0.002).collect();
            let mut qi8_all = [[0i8; 512]; 5];
            let mut ws_all = [[0.0f32; 4]; 5];
            let avails = [89usize, 90, 91, 92, 93];
            for q in 0..5 {
                for i in 0..512 {
                    qi8_all[q][i] = (((i * 17 + q * 41 + 3) % 239) as i32 - 119) as i8;
                }
                ws_all[q] = [0.02 * (q as f32 + 1.0), -0.015, 0.035, -0.01];
            }
            let mut multi: Vec<Vec<(f32, usize)>> = (0..5).map(|_| Vec::new()).collect();
            unsafe {
                score_indexer_multi_4x128_neon(&idx_k, &idx_ks, &qi8_all, &ws_all, &avails, 0, 40, &mut multi);
                score_indexer_multi_4x128_neon(&idx_k, &idx_ks, &qi8_all, &ws_all, &avails, 40, max_av, &mut multi);
            }
            for q in 0..5 {
                let mut single = Vec::new();
                unsafe {
                    score_indexer_4x128_neon(&idx_k, &idx_ks, &qi8_all[q], ws_all[q], avails[q], &mut single);
                }
                assert_eq!(multi[q].len(), single.len());
                for j in 0..single.len() {
                    assert_eq!(multi[q][j].0.to_bits(), single[j].0.to_bits(), "indexer 0-ULP mismatch q={q} j={j}");
                    assert_eq!(multi[q][j].1, single[j].1);
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn q3k_lay_direct_matches_gemm_and_flat_mqa_matches_fattn_lossless() {
        let _g = crate::pool::one_caller();
        // 1. Direct Q3KLay quantizer: `gemm_q3_lay` (`SMMLA`) == `q3k_lay_matmul` (`SDOT`) 0-ULP, and high SNR vs FP32!
        if has_i8mm() {
            let (rows, k, m) = (32usize, 512usize, 7usize);
            let nb = k / 256;
            let quad = nb * kernels::neon::Q3_LAY_BYTES;
            let mut st = 0x9e37_79b9_7f4a_7c15u64;
            let mut next_g = || -> f32 {
                let mut acc = 0.0f32;
                for _ in 0..4 {
                    st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
                    let mut z = (st ^ (st >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                    z ^= z >> 31;
                    acc += ((z >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5;
                }
                acc
            };
            let w_f: Vec<f32> = (0..rows * k).map(|_| next_g() * 0.05).collect();
            let mut w_lay = vec![0u8; (rows / 4) * quad];
            for qi in 0..rows / 4 {
                quantize_quad_q3k_lay(&w_f[qi * 4 * k..(qi + 1) * 4 * k], k, &mut w_lay[qi * quad..(qi + 1) * quad]);
            }
            let x_f: Vec<f32> = (0..m * k).map(|_| next_g() * 0.85).collect();
            let mut q8 = Q8::new(m * nb);
            for v in 0..m {
                kops::q8k_quantize_one(false, false, &x_f[v * k..(v + 1) * k], q8.sub_mut(v * nb..(v + 1) * nb));
            }
            let mut pk6 = vec![kernels::neon::PackedQ6::default(); kernels::neon::pack_q6_len(m, nb)];
            kernels::neon::pack_q6(&q8.k, m, &mut pk6);
            let mut y_gemm = vec![0.0f32; m * rows];
            let mut y_sdot = vec![0.0f32; m * rows];
            unsafe {
                kernels::neon::gemm_q3_lay(&w_lay, rows, &pk6, m, nb, y_gemm.as_mut_ptr(), rows);
                kernels::neon::q3k_lay_matmul(&w_lay, rows, &q8.k, m, y_sdot.as_mut_ptr(), rows);
            }
            let (mut err2, mut ref2) = (0.0f64, 0.0f64);
            for v in 0..m {
                for r in 0..rows {
                    let idx = v * rows + r;
                    assert_eq!(y_gemm[idx].to_bits(), y_sdot[idx].to_bits(), "Q3KLay 0-ULP mismatch v={v} r={r}");
                    let ref_v: f32 = (0..k).map(|c| w_f[r * k + c] * x_f[v * k + c]).sum();
                    err2 += ((y_gemm[idx] - ref_v) as f64).powi(2);
                    ref2 += (ref_v as f64).powi(2);
                }
            }
            let rel_rmse = (err2 / ref2.max(1e-12)).sqrt();
            assert!(rel_rmse < 0.16, "Q3KLay relative RMSE too high: {rel_rmse}");
        }

        // 2. Flat MQA `run_flat_mqa_selected_i8` matches `Fattn::run_block` on both 4-head FP32 (< 1e-5) and 8-head SMMLA (< 3e-3)!
        for (nh, tol) in [(4usize, 1e-5f32), (8usize, 3e-3f32)] {
            let (hd, cap, pos0, n_sel, top_k) = (256usize, 768usize, 600usize, 12usize, 64usize);
            let qd = nh * hd;
            let scale = 1.0f32 / (hd as f32).sqrt();
            let mut kv = crate::layers::attn::KvCache::with_fmt(1, hd, cap, crate::layers::attn::KvFmt::I8);
            for p in 0..(pos0 + n_sel) {
                let kr: Vec<f32> = (0..hd).map(|d| ((p * 31 + d * 7) as f32 * 0.037).sin()).collect();
                let vr: Vec<f32> = (0..hd).map(|d| ((p * 17 + d * 11) as f32 * 0.041).cos()).collect();
                kv.put_row(0, p, hd, &kr, &vr);
            }
            let q: Vec<f32> = (0..n_sel * qd).map(|i| ((i * 23 + 5) as f32 * 0.053).sin()).collect();
            let stride = pos0 + n_sel;
            let mut sel_rows = vec![0u8; n_sel * stride];
            let mut sel_nv = vec![0u32; n_sel];
            let mut sel_pos = vec![0u32; n_sel * top_k];
            for t in 0..n_sel {
                let av = pos0 + t + 1;
                sel_nv[t] = av as u32;
                // Deliberately insert picks out-of-order to verify `sort_unstable` inside `run_flat_mqa_selected_i8`.
                for k_i in 0..top_k {
                    let pos = (k_i * 9 + t * 5) % av;
                    let mut p_uniq = pos;
                    while sel_rows[t * stride + p_uniq] != 0 {
                        p_uniq = (p_uniq + 1) % av;
                    }
                    sel_rows[t * stride + p_uniq] = 1;
                    sel_pos[t * top_k + (top_k - 1 - k_i)] = p_uniq as u32;
                }
            }
            let fa = Fattn::new(nh, 1, hd, Some(scale), 0);
            let sel = Sel { rows: &sel_rows, nv: &sel_nv, stride, kp: 1 };
            let mut out_ref = vec![0.0f32; n_sel * qd];
            fa.run_block(&kv, &q, qd, n_sel, pos0 as u32, &mut out_ref, Some(&sel));

            let mut out_flat = vec![0.0f32; n_sel * qd];
            run_flat_mqa_selected_i8(&kv, &q, nh, hd, scale, n_sel, top_k, &mut sel_pos, &mut out_flat);
            let diff = out_ref
                .iter()
                .zip(out_flat.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(diff < tol, "flat MQA (nh={nh}) vs Fattn max_diff={diff} (tol={tol})");
        }
    }
}
