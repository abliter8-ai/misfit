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
pub const BLOCK_MAX: usize = 1024;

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

/// Exact `ggml_compute_forward_clamped_relu2`: `if x <= 0 { 0 } else { (limit * tanh(x / limit))^2 }`.
#[inline]
fn clamped_relu2_inplace(x: &mut [f32], limit: f32) {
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

/// `build_gdn_l2_norm`: `x / sqrt(sum(x^2) + eps)`.
#[inline]
fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let mut ss = 0.0f64;
    for &v in x.iter() {
        ss += (v * v) as f64;
    }
    let inv = 1.0f32 / ((ss as f32) + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Matrix-vector / matrix-matrix helper: tries NPU (`n >= 32`), then direct `TY_FITQ2` from f32
/// (zero Q8 roundtrip!), else Q8_K `apply_group_multi`.
fn mm_group(jobs: &mut [(Mat<'_>, &mut [f32])], x: &[f32], cols: usize, n: usize) {
    if jobs.is_empty() || n == 0 {
        return;
    }
    if crate::npu::apply(jobs, x, n) {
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
            for (m, y) in jobs.iter_mut() {
                let view = kernels::fitq2::Fitq2View::parse(m.data).expect("FTQ2 view");
                fitq2_mm_par(&view, &a8, y, m.rows, n);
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
    quant_f32_to_q8(x, cols, n, &mut xq);
    apply_group_multi(jobs, xq.view(), n);
}

fn quant_f32_to_q8(x: &[f32], cols: usize, n: usize, xq: &mut Q8) {
    let nb = cols / QK;
    if n < 8 || crate::pool::in_job() {
        for t in 0..n {
            kops::q8k_quantize(&x[t * cols..(t + 1) * cols], xq.view_mut().sub(t * nb..(t + 1) * nb));
        }
    } else {
        let v = xq.view_mut();
        let gp = SyncPtr::new(v.g);
        let bp = SyncPtr::new(v.k);
        crate::pool::par_for(n, &|t| {
            // SAFETY: each token `t` owns disjoint Q8 blocks `t*nb..(t+1)*nb`.
            let sub = unsafe { kernels::Q8m { g: gp.slice(t * nb, nb), k: bp.slice(t * nb, nb) } };
            kops::q8k_quantize(&x[t * cols..(t + 1) * cols], sub);
        });
    }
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
        // F32 matrix `[cols, rows]`
        let w = t.f32s().expect("f32 tensor");
        let yp = SyncPtr::new(y);
        each(n, &|ti| {
            let xr = &x[ti * cols..(ti + 1) * cols];
            // SAFETY: each token `ti` owns `ti*rows..(ti+1)*rows`.
            let yr = unsafe { yp.slice(ti * rows, rows) };
            for r in 0..rows {
                yr[r] = kops::dot_f32(xr, &w[r * cols..(r + 1) * cols]);
            }
        });
    } else {
        mm_group(&mut [(Mat::of(t), y)], x, cols, n);
    }
}

/// 4-row NEON FMA rank-3 Householder Gated Delta Product step for one head (`S[v_dim][d_state]` = `64 x 128`).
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
        // 1. Decay state once on step 0: S *= alpha
        if alpha != 1.0 {
            let va = vdupq_n_f32(alpha);
            let total = v_dim * 128;
            let mut i = 0usize;
            while i < total {
                vst1q_f32(sp.add(i), vmulq_f32(vld1q_f32(sp.add(i)), va));
                vst1q_f32(sp.add(i + 4), vmulq_f32(vld1q_f32(sp.add(i + 4)), va));
                vst1q_f32(sp.add(i + 8), vmulq_f32(vld1q_f32(sp.add(i + 8)), va));
                vst1q_f32(sp.add(i + 12), vmulq_f32(vld1q_f32(sp.add(i + 12)), va));
                i += 16;
            }
        }
        // 2. Three Householder delta updates (4 state rows at a time, k loaded once per 4 rows)
        for p in 0..3 {
            let kp = k_steps[p].as_ptr();
            let vp = v_steps[p];
            let beta = betas[p];
            let mut r = 0usize;
            while r < v_dim {
                let s0 = sp.add(r * 128);
                let s1 = sp.add((r + 1) * 128);
                let s2 = sp.add((r + 2) * 128);
                let s3 = sp.add((r + 3) * 128);
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut a2 = vdupq_n_f32(0.0);
                let mut a3 = vdupq_n_f32(0.0);
                let mut b0 = vdupq_n_f32(0.0);
                let mut b1 = vdupq_n_f32(0.0);
                let mut b2 = vdupq_n_f32(0.0);
                let mut b3 = vdupq_n_f32(0.0);
                let mut c = 0usize;
                while c < 128 {
                    let kv0 = vld1q_f32(kp.add(c));
                    let kv1 = vld1q_f32(kp.add(c + 4));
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
                let d0 = vdupq_n_f32((vp[r] - vaddvq_f32(vaddq_f32(a0, b0))) * beta);
                let d1 = vdupq_n_f32((vp[r + 1] - vaddvq_f32(vaddq_f32(a1, b1))) * beta);
                let d2 = vdupq_n_f32((vp[r + 2] - vaddvq_f32(vaddq_f32(a2, b2))) * beta);
                let d3 = vdupq_n_f32((vp[r + 3] - vaddvq_f32(vaddq_f32(a3, b3))) * beta);
                let mut c = 0usize;
                while c < 128 {
                    let kv0 = vld1q_f32(kp.add(c));
                    let kv1 = vld1q_f32(kp.add(c + 4));
                    vst1q_f32(s0.add(c), vfmaq_f32(vld1q_f32(s0.add(c)), kv0, d0));
                    vst1q_f32(s0.add(c + 4), vfmaq_f32(vld1q_f32(s0.add(c + 4)), kv1, d0));
                    vst1q_f32(s1.add(c), vfmaq_f32(vld1q_f32(s1.add(c)), kv0, d1));
                    vst1q_f32(s1.add(c + 4), vfmaq_f32(vld1q_f32(s1.add(c + 4)), kv1, d1));
                    vst1q_f32(s2.add(c), vfmaq_f32(vld1q_f32(s2.add(c)), kv0, d2));
                    vst1q_f32(s2.add(c + 4), vfmaq_f32(vld1q_f32(s2.add(c + 4)), kv1, d2));
                    vst1q_f32(s3.add(c), vfmaq_f32(vld1q_f32(s3.add(c)), kv0, d3));
                    vst1q_f32(s3.add(c + 4), vfmaq_f32(vld1q_f32(s3.add(c + 4)), kv1, d3));
                    c += 8;
                }
                r += 4;
            }
        }
        // 3. Read output: out[r] = dot(S[r], q) * q_scale
        let qp = q.as_ptr();
        let mut r = 0usize;
        while r < v_dim {
            let s0 = sp.add(r * 128);
            let s1 = sp.add((r + 1) * 128);
            let s2 = sp.add((r + 2) * 128);
            let s3 = sp.add((r + 3) * 128);
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut b0 = vdupq_n_f32(0.0);
            let mut b1 = vdupq_n_f32(0.0);
            let mut b2 = vdupq_n_f32(0.0);
            let mut b3 = vdupq_n_f32(0.0);
            let mut c = 0usize;
            while c < 128 {
                let qv0 = vld1q_f32(qp.add(c));
                let qv1 = vld1q_f32(qp.add(c + 4));
                a0 = vfmaq_f32(a0, vld1q_f32(s0.add(c)), qv0);
                b0 = vfmaq_f32(b0, vld1q_f32(s0.add(c + 4)), qv1);
                a1 = vfmaq_f32(a1, vld1q_f32(s1.add(c)), qv0);
                b1 = vfmaq_f32(b1, vld1q_f32(s1.add(c + 4)), qv1);
                a2 = vfmaq_f32(a2, vld1q_f32(s2.add(c)), qv0);
                b2 = vfmaq_f32(b2, vld1q_f32(s2.add(c + 4)), qv1);
                a3 = vfmaq_f32(a3, vld1q_f32(s3.add(c)), qv0);
                b3 = vfmaq_f32(b3, vld1q_f32(s3.add(c + 4)), qv1);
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

fn build_fitq2_draft_q4(data: &[u8], rows: usize, cols: usize) -> Option<Vec<u8>> {
    let view = kernels::fitq2::Fitq2View::parse(data)?;
    if !rows.is_multiple_of(128) || !cols.is_multiple_of(32) || view.rows_n < rows || view.cols_k != cols {
        return None;
    }
    let ob = (cols / 32) * 18;
    let mut out = vec![0u8; rows * ob];
    let ng = rows / 128;
    let op = SyncPtr::new(&mut out);
    crate::pool::par_for(ng, &|g| {
        let mut gbuf = vec![0f32; 128 * cols];
        if kernels::fitq2::fitq2_dequant_group128_f32(&view, g, &mut gbuf) {
            // SAFETY: each group g owns disjoint [g*128*ob .. (g+1)*128*ob] bytes.
            let dst = unsafe { op.slice(g * 128 * ob, 128 * ob) };
            for rl in 0..128 {
                quantize_row_q4_0(&gbuf[rl * cols..(rl + 1) * cols], &mut dst[rl * ob..(rl + 1) * ob]);
            }
        }
    });
    Some(out)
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

/// Active 2-rank Tensor Parallel state (RDMA primary + tuned TCP fallback).
struct TpState {
    comm: crate::tp::TpComm,
    /// Per-layer RAM-resident sharded routed experts (`experts[l][e] = (up_half, down_half)`).
    experts: Vec<Vec<(OwnedMat, OwnedMat)>>,
    /// Per-layer sharded dense weights (`n_layer` entries).
    layers: Vec<TpLayerWeights>,
    /// Vocab-parallel `output.weight` half (`nv / 2` rows).
    head_half: Option<OwnedMat>,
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
    /// Rank-0 RAM-resident full experts for native MTP layer (`blk.40`) when TP=2 skips `ecache`.
    mtp_experts: Vec<(OwnedMat, OwnedMat)>,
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
                            "nemochonk mtp: built FITQ2 Q4_0 draft head ({dv}x{}, {:.1} MiB in {:.2} s)",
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

        let (tp, fattn, mtp_experts) = if let Some(cfg) = tp_cfg {
            let t_tp = std::time::Instant::now();
            let rank = cfg.rank;
            let world = cfg.world;
            if world != 2 || rank >= 2 {
                return err(format!("nemochonk tp: only world=2 supported (got rank={rank} world={world})"));
            }
            let full_tp = cfg.mode == crate::tp::TpMode::Full;
            let comm = crate::tp::TpComm::connect(cfg)?;

            // 1. Shard all 28 MoE layers' routed experts into RAM-resident half-width slabs via pread (zero mmap bloat).
            let raw_file = std::fs::File::open(path)
                .map_err(|e| format::Error(format!("nemochonk tp open {path}: {e}")))?;
            let mut experts: Vec<Vec<(OwnedMat, OwnedMat)>> = (0..h.n_layer).map(|_| Vec::new()).collect();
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

                use rayon::prelude::*;
                let layer_exps: Result<Vec<(OwnedMat, OwnedMat)>> = (0..ne)
                    .into_par_iter()
                    .map(|e| {
                        let mut pack = vec![0u8; pb];
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::FileExt;
                            raw_file
                                .read_exact_at(&mut pack, base_off + (e as u64) * (pb as u64))
                                .map_err(|er| format::Error(format!("tp pread l={l} e={e}: {er}")))?;
                        }
                        #[cfg(not(unix))]
                        {
                            let (p, _) = w.expert(group, e as u32)?;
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
                        Ok((
                            OwnedMat { ty: kernels::TY_FITQ2, rows: half_ff, cols: h.moe_latent, data: up_data },
                            OwnedMat { ty: kernels::TY_FITQ2, rows: h.moe_latent, cols: half_ff, data: dn_data },
                        ))
                    })
                    .collect();
                let le_vec = layer_exps?;
                for (u, d) in &le_vec {
                    total_exp_bytes += u.data.len() + d.data.len();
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

            // 2. Shard dense layers in Full TP=2 mode (32 GDP + 8 MQA + 4 dense FFN) + vocab-parallel head
            let mut tp_layers: Vec<TpLayerWeights> = (0..h.n_layer).map(|_| TpLayerWeights::default()).collect();
            let mut total_dense_bytes: usize = 0;
            if full_tp {
                let ng_full = h.ssm_n_group;
                let ng_half = ng_full / 2;
                let h0 = rank * ng_half;
                let h1 = h0 + ng_half;
                let d_s = h.ssm_d_state;
                let v_s = h.ssm_v_dim;
                let r_s = h.ssm_r;
                let ch_half = ng_half * (d_s + d_s * r_s + v_s * r_s);

                for l in 0..h.n_layer {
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
                            // Q part: heads h0..h1
                            c_new.extend_from_slice(&conv1d[4 * (h0 * d_s)..4 * (h1 * d_s)]);
                            // K part: 3 updates x heads h0..h1
                            let k_base = ng_full * d_s;
                            for u in 0..r_s {
                                let off = k_base + u * ng_full * d_s;
                                c_new.extend_from_slice(&conv1d[4 * (off + h0 * d_s)..4 * (off + h1 * d_s)]);
                            }
                            // V part: 3 updates x heads h0..h1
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
                    if matches!(layers[l].ffn, FfnWeights::Dense) {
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
            let head_half = Some(slice_fitq2_owned(&head, rank * nv_half, (rank + 1) * nv_half, None)?);
            eprintln!(
                "nemochonk tp: rank {rank}/2 sharded experts {:.1} MiB + dense {:.1} MiB in {:.2} s",
                total_exp_bytes as f64 / 1048576.0,
                total_dense_bytes as f64 / 1048576.0,
                t_tp.elapsed().as_secs_f64()
            );

            let tp_state = TpState { comm, experts, layers: tp_layers, head_half };
            // Upload this rank's sharded dense matrices (+ replicated latent/shared) onto Hexagon NPU!
            if full_tp {
                let mut npu_mats: Vec<Mat<'_>> = Vec::new();
                for l in 0..h.n_layer {
                    let tl = &tp_state.layers[l];
                    for opt in [
                        &tl.attn_q, &tl.attn_k, &tl.attn_v, &tl.attn_gate, &tl.attn_output,
                        &tl.ffn_up, &tl.ffn_down,
                    ] {
                        if let Some(om) = opt {
                            npu_mats.push(om.as_mat());
                        }
                    }
                    let lu = l as u32;
                    for name in ["ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"] {
                        if let Some(t) = w.tensor(&format!("blk.{lu}.{name}")) {
                            npu_mats.push(Mat::of(&t));
                        }
                    }
                    if !h.is_recr(l) {
                        for name in ["attn_k.weight", "attn_v.weight"] {
                            if let Some(t) = w.tensor(&format!("blk.{lu}.{name}")) {
                                npu_mats.push(Mat::of(&t));
                            }
                        }
                    }
                }
                crate::npu::load_mats(&npu_mats);
            } else {
                crate::npu::load(&w, h.n_layer as u32, &[]);
            }
            let nh_local = if full_tp { h.n_head / 2 } else { h.n_head };
            let fa = Fattn::new(nh_local, 1, h.head_dim, Some(1.0 / (h.head_dim as f32).sqrt()), 0);
            // Cache blk.40 (MTP) experts in RAM on rank 0 when TORC_MTP > 0 (~330 MiB) so drafting has zero NVMe reads.
            let mut mtp_exps: Vec<(OwnedMat, OwnedMat)> = Vec::new();
            let want_mtp = crate::switches::get("TORC_MTP").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) > 0;
            if rank == 0 && want_mtp && let Some(ref mtp_l) = mtp {
                let le = w.layer_experts(mtp_l.group);
                let ne = le.n_expert as usize;
                let pb = le.pack.bytes as usize;
                let base_off = w.file.header.experts.offset + le.first;
                let shape = &le.pack;
                use rayon::prelude::*;
                let loaded: Result<Vec<(OwnedMat, OwnedMat)>> = (0..ne)
                    .into_par_iter()
                    .map(|e| {
                        let mut pack = vec![0u8; pb];
                        #[cfg(unix)]
                        {
                            use std::os::unix::fs::FileExt;
                            raw_file
                                .read_exact_at(&mut pack, base_off + (e as u64) * (pb as u64))
                                .map_err(|er| format::Error(format!("tp mtp pread e={e}: {er}")))?;
                        }
                        #[cfg(not(unix))]
                        {
                            let (p, _) = w.expert(mtp_l.group, e as u32)?;
                            pack.copy_from_slice(p);
                        }
                        Ok((
                            OwnedMat { ty: shape.up.ty, rows: shape.up.rows as usize, cols: shape.up.cols as usize, data: shape.up.of(&pack).to_vec() },
                            OwnedMat { ty: shape.down.ty, rows: shape.down.rows as usize, cols: shape.down.cols as usize, data: shape.down.of(&pack).to_vec() },
                        ))
                    })
                    .collect();
                mtp_exps = loaded?;
                let mb: usize = mtp_exps.iter().map(|(u, d)| u.data.len() + d.data.len()).sum();
                eprintln!("nemochonk tp: rank 0 cached MTP blk.40 experts ({:.1} MiB in RAM)", mb as f64 / 1048576.0);
            }
            (Some(tp_state), fa, mtp_exps)
        } else {
            // 1-box / pipeline: upload full dense projections onto Hexagon NPU when TORC_NPU=1.
            crate::npu::load(&w, h.n_layer as u32, &[]);
            let fa = Fattn::new(h.n_head, 1, h.head_dim, Some(1.0 / (h.head_dim as f32).sqrt()), 0);
            (None, fa, Vec::new())
        };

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
            mtp_experts,
        })
    }

    pub fn is_tp(&self) -> bool {
        self.tp.is_some()
    }

    pub fn tp_rank(&self) -> usize {
        self.tp.as_ref().map_or(0, |t| t.comm.cfg.rank)
    }

    fn tp_full(&self) -> bool {
        self.tp.as_ref().is_some_and(|t| t.comm.cfg.mode == crate::tp::TpMode::Full)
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
        }
        self.dflash_clear();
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

    /// Begins a revertible verify block (saves GDP base state before running `k + 1` tokens).
    pub fn verify_begin(&mut self) {
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            let _ = tp.comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_VERIFY_BEGIN,
                pos0: 0,
                flags: 0,
                tokens: Vec::new(),
            });
        }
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
            g.base_conv.copy_from_slice(&g.conv);
            g.base_ssm.copy_from_slice(&g.ssm);
            g.verifying = true;
            g.log_n = 0;
        }
    }

    /// Finishes a revertible verify block keeping the first `kept` tokens (`1 <= kept <= n_verify`).
    pub fn verify_commit(&mut self, kept: usize) {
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
        let full_tp = self.tp_full();
        let ng = if full_tp { self.h.ssm_n_group / 2 } else { self.h.ssm_n_group };
        let d = self.h.ssm_d_state;
        let v = self.h.ssm_v_dim;
        let r = self.h.ssm_r;
        let ch = if full_tp { ng * (d + d * r + v * r) } else { self.h.conv_channels() };
        let q_scale = 1.0f32 / (d as f32).sqrt();
        for (l, g_opt) in self.gdp.iter_mut().enumerate() {
            let Some(g) = g_opt.as_mut() else { continue };
            if !g.verifying {
                continue;
            }
            g.verifying = false;
            if kept >= g.log_n {
                g.log_n = 0;
                continue;
            }
            // Roll back to base and replay only `0..kept` tokens from saved pre-conv inputs
            g.conv.copy_from_slice(&g.base_conv);
            g.ssm.copy_from_slice(&g.base_ssm);
            if kept > 0 {
                let MixerWeights::Gdp { conv1d, .. } = &self.layers[l].mixer else { unreachable!() };
                let mut mixed = vec![0.0f32; kept * ch];
                run_conv1d_silu(&mut g.conv, &g.log_qkv[..kept * ch], conv1d, ch, kept, &mut mixed);
                let mut dummy_out = vec![0.0f32; kept * ng * v];
                run_gdp_rec(
                    &mut g.ssm,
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
        }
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

    fn forward_argmax_impl(&mut self, tokens: &[u32], pos0: u32, all_rows: bool) -> Result<Vec<u32>> {
        let n = tokens.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        if let Some(tp) = self.tp.as_mut()
            && tp.comm.cfg.rank == 0
        {
            let flags = 5u32 | if all_rows { 2 } else { 0 };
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
            let flags = match &logits {
                None => 0u32,
                Some((_, false)) => 1u32,
                Some((_, true)) => 3u32,
            };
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

    fn run_gdp(&mut self, l: usize, x: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
        let lu = l as u32;
        let full_tp = self.tp_full();
        let dm = self.h.d_model;
        let ng = if full_tp { self.h.ssm_n_group / 2 } else { self.h.ssm_n_group };
        let d = self.h.ssm_d_state;
        let v = self.h.ssm_v_dim;
        let r = self.h.ssm_r;
        let ch = ng * (d + d * r + v * r);
        let d_q = ng * d;
        let d_k = ng * d * r;
        let d_v = ng * v * r;
        let d_g = ng * v;

        let t0 = std::time::Instant::now();
        let mut q_buf = vec![0.0f32; n * d_q];
        let mut k_buf = vec![0.0f32; n * d_k];
        let mut v_buf = vec![0.0f32; n * d_v];
        let mut gate_buf = vec![0.0f32; n * d_g];
        let mut beta = vec![0.0f32; n * ng * r];
        let mut g_val = vec![0.0f32; n * ng];
        if full_tp {
            let tl = &self.tp.as_ref().unwrap().layers[l];
            mm_group(
                &mut [
                    (tl.attn_q.as_ref().unwrap().as_mat(), &mut q_buf),
                    (tl.attn_k.as_ref().unwrap().as_mat(), &mut k_buf),
                    (tl.attn_v.as_ref().unwrap().as_mat(), &mut v_buf),
                    (tl.attn_gate.as_ref().unwrap().as_mat(), &mut gate_buf),
                ],
                x,
                dm,
                n,
            );
            mm_owned_mat(&tl.ssm_beta.as_ref().unwrap().as_mat(), x, &mut beta, n);
            mm_owned_mat(&tl.ssm_alpha.as_ref().unwrap().as_mat(), x, &mut g_val, n);
        } else {
            let tq = self.w.layer(lu, "attn_q.weight")?;
            let tk = self.w.layer(lu, "attn_k.weight")?;
            let tv = self.w.layer(lu, "attn_v.weight")?;
            let tg = self.w.layer(lu, "attn_gate.weight")?;
            let t_beta = self.w.layer(lu, "ssm_beta.weight")?;
            let t_alpha = self.w.layer(lu, "ssm_alpha.weight")?;
            mm_group(
                &mut [
                    (Mat::of(&tq), &mut q_buf),
                    (Mat::of(&tk), &mut k_buf),
                    (Mat::of(&tv), &mut v_buf),
                    (Mat::of(&tg), &mut gate_buf),
                ],
                x,
                dm,
                n,
            );
            mm_any(&t_beta, x, &mut beta, n);
            mm_any(&t_alpha, x, &mut g_val, n);
        }
        prof_add(1, t0);

        let t1 = std::time::Instant::now();
        // Pack `[q | k | v]` per token into contiguous `qkv[n * ch]`
        let mut qkv = vec![0.0f32; n * ch];
        for t in 0..n {
            let row = &mut qkv[t * ch..(t + 1) * ch];
            row[..d_q].copy_from_slice(&q_buf[t * d_q..(t + 1) * d_q]);
            row[d_q..d_q + d_k].copy_from_slice(&k_buf[t * d_k..(t + 1) * d_k]);
            row[d_q + d_k..].copy_from_slice(&v_buf[t * d_v..(t + 1) * d_v]);
        }
        // Sigmoid beta; softplus + scale + clamp g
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
        let state = self.gdp[l].as_mut().expect("GDP state");
        if state.verifying {
            state.log_n = n;
            state.log_qkv = qkv.clone();
            state.log_beta = beta.clone();
            state.log_g = g_val.clone();
        }
        let mut mixed = vec![0.0f32; n * ch];
        run_conv1d_silu(&mut state.conv, &qkv, conv1d, ch, n, &mut mixed);

        let q_scale = 1.0f32 / (d as f32).sqrt();
        let mut rec_out = vec![0.0f32; n * d_g];
        run_gdp_rec(&mut state.ssm, &mut mixed, &beta, &g_val, ng, d, v, r, ch, n, q_scale, &mut rec_out);

        // Gated RMS norm: `rec_out *= silu(gate_buf)`, per-head RMS norm (`v=64`), multiply by `ssm_norm[1536]`
        let eps = self.h.rms_eps;
        each(n, &|t| {
            // SAFETY: each token `t` writes its own disjoint slice in `rec_out`? Use SyncPtr.
            let _ = t;
        });
        let rp = SyncPtr::new(&mut rec_out);
        each(n, &|t| {
            // SAFETY: disjoint `[t*d_g .. (t+1)*d_g]`
            let ro = unsafe { rp.slice(t * d_g, d_g) };
            let ga = &gate_buf[t * d_g..(t + 1) * d_g];
            for i in 0..d_g {
                ro[i] *= silu(ga[i]);
            }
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
        if full_tp {
            let tp = self.tp.as_mut().unwrap();
            let to = tp.layers[l].attn_output.as_ref().unwrap().as_mat();
            mm_group(&mut [(to, out)], &rec_out, d_g, n);
            tp.comm.all_reduce_sum(out)?;
        } else {
            let to = self.w.layer(lu, "attn_output.weight")?;
            mm_group(&mut [(Mat::of(&to), out)], &rec_out, d_g, n);
        }
        prof_add(1, t2);
        Ok(())
    }

    fn run_mqa(&mut self, l: usize, x: &[f32], pos0: u32, n: usize, out: &mut [f32]) -> Result<()> {
        let lu = l as u32;
        let MixerWeights::Mqa { idx_q_norm, idx_q_norm_b, idx_k_norm, idx_k_norm_b } = &self.layers[l].mixer else {
            unreachable!()
        };
        let (iqn, iqnb, ikn, iknb) = (idx_q_norm.clone(), idx_q_norm_b.clone(), idx_k_norm.clone(), idx_k_norm_b.clone());
        let mut mqa = self.mqa[l].take().expect("MQA state");
        let use_tp_mqa = self.tp_full();
        let res = self.run_mqa_impl(lu, x, pos0, n, &iqn, &iqnb, &ikn, &iknb, &mut mqa, out, use_tp_mqa);
        self.mqa[l] = Some(mqa);
        res?;
        if use_tp_mqa {
            let t_ar = std::time::Instant::now();
            self.tp.as_mut().unwrap().comm.all_reduce_sum(out)?;
            prof_add(3, t_ar);
        }
        Ok(())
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
    ) -> Result<()> {
        let dm = self.h.d_model;
        let nh = if use_tp_mqa { self.h.n_head / 2 } else { self.h.n_head };
        let hd = self.h.head_dim;
        let qd = nh * hd;
        let t0 = std::time::Instant::now();
        let tk = self.w.layer(lu, "attn_k.weight")?;
        let tv = self.w.layer(lu, "attn_v.weight")?;
        let mut q = vec![0.0f32; n * qd];
        let mut k = vec![0.0f32; n * hd];
        let mut v = vec![0.0f32; n * hd];
        if use_tp_mqa {
            let tq = self.tp.as_ref().unwrap().layers[lu as usize].attn_q.as_ref().unwrap().as_mat();
            mm_group(&mut [(tq, &mut q), (Mat::of(&tk), &mut k), (Mat::of(&tv), &mut v)], x, dm, n);
        } else {
            let tq = self.w.layer(lu, "attn_q.weight")?;
            mm_group(&mut [(Mat::of(&tq), &mut q), (Mat::of(&tk), &mut k), (Mat::of(&tv), &mut v)], x, dm, n);
        }
        prof_add(3, t0);

        let t1 = std::time::Instant::now();
        // Write KV cache (NoPE — no rotary embedding)
        for t in 0..n {
            mqa.kv.put_row(0, pos0 as usize + t, hd, &k[t * hd..(t + 1) * hd], &v[t * hd..(t + 1) * hd]);
        }
        // Indexer K projection + LayerNorm + store in quantized idx_k cache
        let idim = self.h.idx_head_dim;
        let inh = self.h.idx_n_head;
        let t_ik = self.w.layer(lu, "indexer.attn_k.weight")?;
        let mut ik = vec![0.0f32; n * idim];
        mm_any(&t_ik, x, &mut ik, n);
        let mut ik_n = vec![0.0f32; idim];
        for t in 0..n {
            layer_norm(&mut ik_n, &ik[t * idim..(t + 1) * idim], idx_k_norm, idx_k_norm_b, self.h.ln_eps);
            mqa.put_idx_k(pos0 as usize + t, &ik_n);
        }

        let top_k = self.h.idx_top_k;
        let max_pos = pos0 as usize + n;
        let mut att = vec![0.0f32; n * qd];
        let fa = if use_tp_mqa { &self.fattn } else { &self.fattn_full };
        if max_pos <= top_k {
            // Dense causal MQA (exact, zero indexer scoring overhead)
            fa.run_block(&mqa.kv, &q, qd, n, pos0, &mut att, None);
        } else {
            // Lightning Indexer: select top_k causal positions per token
            let mut x_ln = vec![0.0f32; n * dm];
            let xlp = SyncPtr::new(&mut x_ln);
            let ln_eps = self.h.ln_eps;
            each(n, &|t| {
                // SAFETY: disjoint `[t*dm..(t+1)*dm]`
                let dst = unsafe { xlp.slice(t * dm, dm) };
                layer_norm(dst, &x[t * dm..(t + 1) * dm], idx_q_norm, idx_q_norm_b, ln_eps);
            });
            let t_iq = self.w.layer(lu, "indexer.attn_q_b.weight")?;
            let t_ip = self.w.layer(lu, "indexer.proj.weight")?;
            let mut iq = vec![0.0f32; n * inh * idim];
            let mut iw = vec![0.0f32; n * inh];
            mm_any(&t_iq, &x_ln, &mut iq, n);
            mm_any(&t_ip, x, &mut iw, n);
            let w_scale = 1.0f32 / ((idim * inh) as f32).sqrt();
            for v_w in iw.iter_mut() {
                *v_w *= w_scale;
            }
            let stride = max_pos;
            let mut sel_rows = vec![0u8; n * stride];
            let mut sel_nv = vec![u32::MAX; n];
            let srp = SyncPtr::new(&mut sel_rows);
            let snp = SyncPtr::new(&mut sel_nv);
            let idx_k = &mqa.idx_k;
            let idx_ks = &mqa.idx_ks;
            each(n, &|t| {
                let avail = pos0 as usize + t + 1;
                if avail <= top_k {
                    return;
                }
                // Quantize this token's 4 indexer query heads to i8 + per-head scale
                let mut qi8 = vec![0i8; inh * idim];
                let mut qs = [0.0f32; 8];
                for hi in 0..inh {
                    qs[hi] = quant8(&iq[(t * inh + hi) * idim..(t * inh + hi + 1) * idim], &mut qi8[hi * idim..(hi + 1) * idim]);
                }
                let wr = &iw[t * inh..(t + 1) * inh];
                let mut scores: Vec<(f32, usize)> = Vec::with_capacity(avail);
                let mut dots = [0i32; 8];
                for j in 0..avail {
                    ix8_dots(&idx_k[j * idim..(j + 1) * idim], &qi8, idim, &mut dots[..inh]);
                    let ks = idx_ks[j];
                    let mut sc = 0.0f32;
                    for hi in 0..inh {
                        let qk = dots[hi] as f32 * qs[hi] * ks;
                        if qk > 0.0 {
                            sc += qk * wr[hi];
                        }
                    }
                    scores.push((sc, j));
                }
                let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                scores.select_nth_unstable_by(top_k - 1, cmp);
                // SAFETY: each token `t` owns row `t` in `sel_rows` and slot `t` in `sel_nv`
                let row = unsafe { srp.slice(t * stride, stride) };
                for &(_, pos) in &scores[..top_k] {
                    row[pos] = 1;
                }
                unsafe { *snp.at(t) = avail as u32 };
            });
            let sel = Sel { rows: &sel_rows, nv: &sel_nv, stride, kp: 1 };
            fa.run_block(&mqa.kv, &q, qd, n, pos0, &mut att, Some(&sel));
        }
        prof_add(4, t1);

        let t2 = std::time::Instant::now();
        if use_tp_mqa {
            let to = self.tp.as_ref().unwrap().layers[lu as usize].attn_output.as_ref().unwrap().as_mat();
            mm_group(&mut [(to, out)], &att, qd, n);
        } else {
            let to = self.w.layer(lu, "attn_output.weight")?;
            mm_group(&mut [(Mat::of(&to), out)], &att, qd, n);
        }
        prof_add(3, t2);
        Ok(())
    }

    fn run_dense_ffn(&mut self, lu: u32, x: &[f32], n: usize, out: &mut [f32]) -> Result<()> {
        let t0 = std::time::Instant::now();
        let dm = self.h.d_model;
        if self.tp_full() {
            let l = lu as usize;
            let ff = self.h.ff_len[l] / 2;
            let mut h = vec![0.0f32; n * ff];
            let tp = self.tp.as_mut().unwrap();
            let tu = tp.layers[l].ffn_up.as_ref().unwrap().as_mat();
            let td = tp.layers[l].ffn_down.as_ref().unwrap().as_mat();
            mm_group(&mut [(tu, &mut h)], x, dm, n);
            clamped_relu2_inplace(&mut h, self.h.relu_clamp);
            mm_group(&mut [(td, out)], &h, ff, n);
            tp.comm.all_reduce_sum(out)?;
        } else {
            let ff = self.h.ff_len[lu as usize];
            let tu = self.w.layer(lu, "ffn_up.weight")?;
            let td = self.w.layer(lu, "ffn_down.weight")?;
            let mut h = vec![0.0f32; n * ff];
            mm_group(&mut [(Mat::of(&tu), &mut h)], x, dm, n);
            clamped_relu2_inplace(&mut h, self.h.relu_clamp);
            mm_group(&mut [(Mat::of(&td), out)], &h, ff, n);
        }
        prof_add(5, t0);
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
        let dm = self.h.d_model;
        let lat = self.h.moe_latent;
        let ne = self.h.n_expert;
        let k_used = self.h.n_used;
        let is_tp_layer = self.tp.as_ref().is_some_and(|t| (lu as usize) < t.experts.len() && !t.experts[lu as usize].is_empty());
        let d_ff_exp_full = self.h.ff_exp_len[lu as usize];
        let d_ff_exp = if is_tp_layer { d_ff_exp_full / 2 } else { d_ff_exp_full };

        let t0 = std::time::Instant::now();
        // 1. Router logits + latent_down on `x_routed`
        let t_gate = self.w.layer(lu, "ffn_gate_inp.weight")?;
        let t_ldown = self.w.layer(lu, "ffn_latent_down.weight")?;
        let mut r_logits = vec![0.0f32; n * ne];
        let mut latent_in = vec![0.0f32; n * lat];
        mm_any(&t_gate, x_routed, &mut r_logits, n);
        mm_group(&mut [(Mat::of(&t_ldown), &mut latent_in)], x_routed, dm, n);

        // Top-k sigmoid routing with bias on score (default) or logit
        let mut top_ids = vec![0u32; n * k_used];
        let mut top_w = vec![0.0f32; n * k_used];
        let mut by_exp: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ne];
        for t in 0..n {
            let lr = &r_logits[t * ne..(t + 1) * ne];
            let mut scored: Vec<(f32, f32, usize)> = Vec::with_capacity(ne);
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
            for (i, &(_, p, e)) in scored.iter().enumerate() {
                let wt = (p / sum_p) * self.h.w_scale;
                top_ids[t * k_used + i] = e as u32;
                top_w[t * k_used + i] = wt;
                by_exp[e].push((t, wt));
            }
        }
        prof_add(6, t0);

        // 2. Active routed experts in latent space (`768 -> 4096 -> 768`, NO gate, clamped_relu2)
        let t1 = std::time::Instant::now();
        let mut latent_out = vec![0.0f32; n * lat];
        let mut active: Vec<(u32, Vec<(usize, f32)>)> = by_exp
            .into_iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .map(|(e, v)| (e as u32, v))
            .collect();
        active.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(a.0.cmp(&b.0)));

        let clamp = self.h.relu_clamp;
        let tp_exps: Option<&[(OwnedMat, OwnedMat)]> = if is_tp_layer {
            Some(&self.tp.as_ref().unwrap().experts[lu as usize])
        } else if lu as usize == self.h.n_layer && !self.mtp_experts.is_empty() {
            Some(&self.mtp_experts)
        } else {
            None
        };
        if n == 1 {
            // Decode: run the 10 active experts in parallel across all cores
            let mut partials = vec![0.0f32; active.len() * lat];
            let pp = SyncPtr::new(&mut partials);
            let w_ref = &self.w;
            let li_ref = &latent_in;
            let run_one = |ai: usize| {
                let (e, ref items) = active[ai];
                let wt = items[0].1;
                let mut h = vec![0.0f32; d_ff_exp];
                // SAFETY: each expert `ai` owns disjoint slice `ai*lat..(ai+1)*lat`
                let dst = unsafe { pp.slice(ai * lat, lat) };
                if let Some(exps) = tp_exps {
                    let (ref up_o, ref dn_o) = exps[e as usize];
                    run_expert_2mat(&up_o.as_mat(), &dn_o.as_mat(), li_ref, lat, d_ff_exp, 1, clamp, &mut h, dst);
                } else {
                    let (pack, shape) = w_ref.expert(group, e).expect("expert pack");
                    let up_m = Mat { ty: shape.up.ty, rows: shape.up.rows as usize, cols: shape.up.cols as usize, data: shape.up.of(pack) };
                    let dn_m = Mat { ty: shape.down.ty, rows: shape.down.rows as usize, cols: shape.down.cols as usize, data: shape.down.of(pack) };
                    run_expert_2mat(&up_m, &dn_m, li_ref, lat, d_ff_exp, 1, clamp, &mut h, dst);
                }
                for v in dst.iter_mut() {
                    *v *= wt;
                }
            };
            crate::pool::par_for_token(active.len(), &run_one);
            for ai in 0..active.len() {
                let src = &partials[ai * lat..(ai + 1) * lat];
                for i in 0..lat {
                    latent_out[i] += src[i];
                }
            }
        } else {
            // Prefill / verify: run active experts in parallel, accumulate per-token outputs deterministically
            let mut expert_outs: Vec<Vec<f32>> = active.iter().map(|(_, items)| vec![0.0f32; items.len() * lat]).collect();
            let ptrs: Vec<usize> = expert_outs.iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
            let w_ref = &self.w;
            let li_ref = &latent_in;
            crate::pool::par_for(active.len(), &|ai| {
                let (e, ref items) = active[ai];
                let m = items.len();
                let mut gx = vec![0.0f32; m * lat];
                for (j, &(tok, _)) in items.iter().enumerate() {
                    gx[j * lat..(j + 1) * lat].copy_from_slice(&li_ref[tok * lat..(tok + 1) * lat]);
                }
                let mut h = vec![0.0f32; m * d_ff_exp];
                // SAFETY: `ptrs[ai]` points exclusively to `expert_outs[ai]` of length `m * lat`.
                let dst = unsafe { std::slice::from_raw_parts_mut(ptrs[ai] as *mut f32, m * lat) };
                if let Some(exps) = tp_exps {
                    let (ref up_o, ref dn_o) = exps[e as usize];
                    run_expert_2mat(&up_o.as_mat(), &dn_o.as_mat(), &gx, lat, d_ff_exp, m, clamp, &mut h, dst);
                } else {
                    let (pack, shape) = w_ref.expert(group, e).expect("expert pack");
                    let up_m = Mat { ty: shape.up.ty, rows: shape.up.rows as usize, cols: shape.up.cols as usize, data: shape.up.of(pack) };
                    let dn_m = Mat { ty: shape.down.ty, rows: shape.down.rows as usize, cols: shape.down.cols as usize, data: shape.down.of(pack) };
                    run_expert_2mat(&up_m, &dn_m, &gx, lat, d_ff_exp, m, clamp, &mut h, dst);
                }
            });
            for (ai, (_, items)) in active.iter().enumerate() {
                let eo = &expert_outs[ai];
                for (j, &(tok, wt)) in items.iter().enumerate() {
                    let src = &eo[j * lat..(j + 1) * lat];
                    let dst = &mut latent_out[tok * lat..(tok + 1) * lat];
                    for c in 0..lat {
                        dst[c] += wt * src[c];
                    }
                }
            }
        }
        prof_add(7, t1);

        let t2 = std::time::Instant::now();
        // 3. In TP=2: overlap the tiny `latent=768` (`1.5 KB` BF16/tok) RDMA WRITE behind shared-expert compute!
        let overlap = is_tp_layer && self.tp.as_ref().unwrap().comm.cfg.overlap;
        let pending_ar = if is_tp_layer && overlap {
            Some(self.tp.as_mut().unwrap().comm.all_reduce_start(&latent_out)?)
        } else {
            if is_tp_layer {
                self.tp.as_mut().unwrap().comm.all_reduce_sum(&mut latent_out)?;
            }
            None
        };

        let t_lup = self.w.layer(lu, "ffn_latent_up.weight")?;
        let t_su = self.w.layer(lu, "ffn_up_shexp.weight")?;
        let t_sd = self.w.layer(lu, "ffn_down_shexp.weight")?;
        let mut sh_h = vec![0.0f32; n * d_ff_exp_full];
        mm_group(&mut [(Mat::of(&t_su), &mut sh_h)], x_shared, dm, n);
        clamped_relu2_inplace(&mut sh_h, clamp);
        mm_group(&mut [(Mat::of(&t_sd), out)], &sh_h, d_ff_exp_full, n);

        if let Some(p) = pending_ar {
            self.tp.as_mut().unwrap().comm.all_reduce_finish(p, &mut latent_out)?;
        }
        for t in 0..n {
            rms_norm_inplace(&mut latent_out[t * lat..(t + 1) * lat], routed_norm, self.h.rms_eps);
        }
        let mut routed_up = vec![0.0f32; n * dm];
        mm_group(&mut [(Mat::of(&t_lup), &mut routed_up)], &latent_out, lat, n);
        for i in 0..n * dm {
            out[i] += routed_up[i];
        }
        prof_add(6, t2);
        Ok(())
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
        let t_eh = self.w.layer(lu, "nextn.eh_proj.weight")?;
        let mut x = vec![0.0f32; dm];
        mm_group(&mut [(Mat::of(&t_eh), &mut x)], &eh, 2 * dm, 1);

        // 2. Attention norm + MQA + residual
        let mut cur = vec![0.0f32; dm];
        rms_norm(&mut cur, &x, &mtp.attn_norm, eps);
        let mut attn_out = vec![0.0f32; dm];
        self.run_mqa_impl(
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

        // 4. Head logits (fast Q4_0 FITQ2 draft head + dynamic noted tokens, cut draft vocab, or full vocab)
        let head = self.w.head()?;
        let (best_tok, conf) = if let Some(ref draft_q4) = mtp.fitq2_draft_q4 {
            let dv = mtp.fitq2_draft_v;
            let k_noted = mtp.noted.len();
            let mut xq = Q8::new(dm / QK);
            kops::q8k_quantize(&h_out, xq.view_mut());
            let mut scores = vec![0.0f32; dv + k_noted];
            let head_m = Mat { ty: 2, rows: dv, cols: dm, data: draft_q4 };
            if k_noted == 0 {
                crate::moe::apply_group_multi(&mut [(head_m, &mut scores[..])], xq.view(), 1);
            } else {
                let noted_m = Mat { ty: 2, rows: k_noted, cols: dm, data: &mtp.noted_q4 };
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

    /// Feeds committed prompt/accepted tokens into MTP's MQA cache (lightweight single-layer update).
    pub fn mtp_prefill_kv(&mut self, tokens: &[u32], h_rows: &[f32], pos0: u32) -> Result<()> {
        let Some(mut mtp) = self.mtp.take() else { return Ok(()) };
        let res = (|| -> Result<()> {
            let n = tokens.len();
            if n == 0 {
                return Ok(());
            }
            if mtp.fitq2_draft_q4.is_some() {
                let head_t = self.w.head()?;
                if let Some(view) = kernels::fitq2::Fitq2View::parse(head_t.data) {
                    let cols = view.cols_k;
                    let ob = (cols / 32) * 18;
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
                        quantize_row_q4_0(&gbuf[(t % 128) * cols..(t % 128 + 1) * cols], &mut row_q4);
                        mtp.noted_q4.extend_from_slice(&row_q4);
                        mtp.noted.push(t as u32);
                        mtp.is_noted[t] = true;
                    }
                }
            }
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
            let t_eh = self.w.layer(lu, "nextn.eh_proj.weight")?;
            let mut x = vec![0.0f32; n * dm];
            mm_group(&mut [(Mat::of(&t_eh), &mut x)], &eh, 2 * dm, n);
            let mut cur = vec![0.0f32; n * dm];
            for t in 0..n {
                rms_norm(&mut cur[t * dm..(t + 1) * dm], &x[t * dm..(t + 1) * dm], &mtp.attn_norm, eps);
            }
            let hd = self.h.head_dim;
            let tk = self.w.layer(lu, "attn_k.weight")?;
            let tv = self.w.layer(lu, "attn_v.weight")?;
            let mut k = vec![0.0f32; n * hd];
            let mut v = vec![0.0f32; n * hd];
            mm_group(&mut [(Mat::of(&tk), &mut k), (Mat::of(&tv), &mut v)], &cur, dm, n);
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
fn run_conv1d_silu(conv_hist: &mut [f32], qkv: &[f32], w: &[f32], ch: usize, n: usize, out: &mut [f32]) {
    let hp = SyncPtr::new(conv_hist);
    let op = SyncPtr::new(out);
    const CHUNK: usize = 256;
    each(ch.div_ceil(CHUNK), &|ci| {
        let c0 = ci * CHUNK;
        let c1 = (c0 + CHUNK).min(ch);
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

/// Runs rank-3 Householder GDP recurrence over `n` tokens across all `ng = 24` heads in parallel.
#[allow(clippy::too_many_arguments)]
fn run_gdp_rec(
    ssm: &mut [f32],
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
    let mp = SyncPtr::new(mixed);
    let op = SyncPtr::new(out);
    each(ng, &|hi| {
        // SAFETY: each head `hi` owns disjoint state `hi*state_stride..`, disjoint q/k slices in `mixed`, and disjoint output head `hi`.
        let st = unsafe { sp.slice(hi * state_stride, state_stride) };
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
        let mut x = [-3.0f32, 0.0, 1.0, 16.0, 100.0];
        clamped_relu2_inplace(&mut x, 16.0);
        assert_eq!(x[0], 0.0);
        assert_eq!(x[1], 0.0);
        let e2 = (16.0f32 * (1.0f32 / 16.0).tanh()).powi(2);
        assert!((x[2] - e2).abs() < 1e-6);
        let e3 = (16.0f32 * 1.0f32.tanh()).powi(2);
        assert!((x[3] - e3).abs() < 1e-5);
        assert!((x[4] - 256.0).abs() < 1e-2);
    }
}
