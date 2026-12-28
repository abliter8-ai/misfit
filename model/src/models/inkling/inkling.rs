//! inkling.rs - Inkling 2 Mini (general.architecture inkling2_loop).
//!
//! How it differs from the other models here:
//! - 24 layers of weights make 48 layer passes a token: layers 6 to 17 run three times. Every pass has its own keys,
//!   values and convolution state. From the second pass on, each looped layer's inputs take a message from the pass
//!   before (a mix of that pass's block outputs) through a low-rank control: (1 - forget) x + gain message.
//! - The layers come in blocks of six. A block's first layer starts a new residual stream, and the stream it leaves
//!   joins a list that later layers mix back in (a softmax over the list and the current stream, by learned queries)
//!   before attention, before the experts and before the head.
//! - Attention has no rotary positions. Each query makes a small vector (16 a head) that, against a learned table by
//!   distance, gives a bias for every key up to 1024 positions back, and a sink logit of its own that takes a share of
//!   the weight and points at nothing. Queries and keys are clipped to a norm, values are normed, and the output is
//!   gated. Five layers of six look back over a window of 1024 positions; the sixth sees everything, with its queries
//!   scaled up slowly with the position.
//! - Short causal convolutions (4 taps, the last 3 inputs kept) follow the keys, the values, the attention output and
//!   the experts' output; on the full-attention layers the keys' and values' taps also depend on the input.
//! - The routed experts (128, 8 a token) are picked by sigmoid scores plus a bias, weighted by the scores alone
//!   (normed to sum 1, times 8), and use SITU: beta tanh(gate / beta) sigmoid(gate) * lb tanh(up / lb).
//!
//! A block of n tokens runs every matrix product for all n at once; each token's numbers are the same bits as a block
//! of one.

use crate::moe::{Mat, apply_group_multi};
use crate::ops::rms_norm;
use crate::pool::SyncPtr;
use crate::weights::Weights;
use format::meta::{Meta, Value};
use format::{BlockKind, Result, err};
use kernels::{Q8, QK, ops as kops};

/// The most tokens one call of forward takes.
pub const BLOCK_MAX: usize = 1024;

/// Positions a sliding-window pass's ring keeps past its window and one block: how far a conversation can run on
/// from a mark before going back to that mark means reading the prompt again (Ink::ring_lost).
const RING_SLACK: usize = 4096;

#[derive(Clone, Debug)]
pub struct InkHp {
    /// the layers of weights, and the layer passes a token makes
    pub n_layer: usize,
    pub n_pass: usize,
    pub d_model: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// the vocabulary (the embedding and the head are padded past it)
    pub n_vocab: usize,
    pub eps: f32,
    /// the sliding window, and which layers have it
    pub window: usize,
    pub swa: Vec<bool>,
    pub n_expert: usize,
    pub n_used: usize,
    /// the experts' width, and that padded to whole 256-number blocks (as the converter pads gate's and up's rows)
    pub d_ff: usize,
    pub d_ff_pad: usize,
    /// the convolutions' taps
    pub n_conv: usize,
    /// layers a block
    pub block: usize,
    /// the relative-position vector's length a head, and how far back the bias table goes
    pub n_rel: usize,
    pub extent: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub w_scale: f32,
    pub softcap: f32,
    /// the looped layers [start, end), how many times they run, and the control's rank
    pub loop_start: usize,
    pub loop_end: usize,
    pub loop_count: usize,
    pub rank: usize,
}

fn up256(n: usize) -> usize {
    n.div_ceil(QK) * QK
}

impl InkHp {
    pub fn from_meta(metadata: &[u8]) -> Result<InkHp> {
        let m = Meta::parse(metadata)?;
        let arch = m.str("general.architecture").unwrap_or("");
        if arch != "inkling2_loop" {
            return err(format!("not an Inkling 2 file ({arch})"));
        }
        let missing = |k: &str| format::Error(format!("missing {arch}.{k}"));
        let need = |k: &str| m.arch_u32(k).map(|v| v as usize).ok_or_else(|| missing(k));
        let needf = |k: &str| m.arch_f32(k).ok_or_else(|| missing(k));
        let n_layer = need("block_count")?;
        // a count that is the same for every layer, stored as one number or as a list
        let same = |k: &str| -> Result<usize> {
            if let Some(v) = m.arch_u32(k) {
                return Ok(v as usize);
            }
            let v = m.ints(&m.arch_key(k)).ok_or_else(|| missing(k))?;
            match v.first() {
                Some(&a) if v.len() == n_layer && v.iter().all(|&b| b == a) && a > 0 => Ok(a as usize),
                _ => err(format!("{arch}.{k}: layers that differ are not built in MISFIT yet")),
            }
        };
        let swa = match m.get(&m.arch_key("attention.sliding_window_pattern")) {
            Some(Value::Array(_, v)) if v.len() == n_layer => {
                v.iter().map(|x| matches!(x, Value::Bool(true))).collect::<Vec<bool>>()
            }
            _ => return Err(missing("attention.sliding_window_pattern")),
        };
        let d_ff = same("expert_feed_forward_length")?;
        let (loop_start, loop_end, loop_count) = (need("loop.start")?, need("loop.end")?, need("loop.count")?);
        let block = need("attn_res.block_size")?;
        let h = InkHp {
            n_layer,
            n_pass: n_layer + (loop_count.max(1) - 1) * loop_end.saturating_sub(loop_start),
            d_model: need("embedding_length")?,
            n_head: same("attention.head_count")?,
            n_head_kv: same("attention.head_count_kv")?,
            head_dim: need("attention.key_length")?,
            n_vocab: need("vocab_size_unpadded")?,
            eps: needf("attention.layer_norm_rms_epsilon")?,
            window: need("attention.sliding_window")?,
            swa,
            n_expert: need("expert_count")?,
            n_used: same("expert_used_count")?,
            d_ff,
            d_ff_pad: up256(d_ff),
            n_conv: need("shortconv.l_cache")?,
            block,
            n_rel: need("attention.relative_length")?,
            extent: need("attention.relative_extent")?,
            qk_clip: needf("attention.qk_clip")?,
            rel_clip: needf("attention.relative_clip")?,
            log_floor: need("attention.log_scale_floor")? as f32,
            log_alpha: needf("attention.log_scale_alpha")?,
            situ_beta: needf("activation.situ_beta")?,
            situ_lb: needf("activation.situ_linear_beta")?,
            w_scale: m.arch_f32("expert_weights_scale").unwrap_or(1.0),
            softcap: m.arch_f32("final_logit_softcapping").unwrap_or(0.0),
            loop_start,
            loop_end,
            loop_count,
            rank: need("loop.gate_rank")?,
        };
        if h.n_head_kv == 0
            || !h.n_head.is_multiple_of(h.n_head_kv)
            || !h.d_model.is_multiple_of(QK)
            || !(h.n_head * h.head_dim).is_multiple_of(QK)
            || h.n_conv != 4
            || block == 0
            || loop_count < 2
            || loop_start == 0
            || loop_start >= loop_end
            || loop_end > n_layer
            || !loop_start.is_multiple_of(block)
            || !loop_end.is_multiple_of(block)
            || h.extent != h.window
            || !h.swa[0]
            || m.arch_u32("loop.varying").unwrap_or(0) != 0
        {
            return err("Inkling 2: a shape this build cannot run");
        }
        Ok(h)
    }
}

/// A looped layer's control for one input (the query's, the keys', the values' or the experts'): down (rank x 2
/// d_model), gain and forget (d_model x rank each).
struct Ctrl {
    down: Vec<f32>,
    gain: Vec<f32>,
    forget: Vec<f32>,
}

/// What a looped layer has besides its weights: its four message queries (4 x d_model) and controls.
struct Loop {
    msg_query: Vec<f32>,
    ctrl: [Ctrl; 4],
}

/// A layer's own numbers (its matrices stay in the file).
struct ILayer {
    /// the sliding-window layers' one input norm, or the full-attention layers' three (query, keys, values)
    in_norm: Vec<Vec<f32>>,
    q_clip: Vec<f32>,
    rel_bias: Vec<f32>,
    rel_clip: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    attn_conv: Vec<f32>,
    ffn_conv: Vec<f32>,
    /// the queries that mix the earlier blocks into the attention's inputs (one, or three on a full-attention layer;
    /// none on the first layer) and into the experts' input
    attn_query: Vec<f32>,
    ffn_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    router: Vec<f32>,
    pick_bias: Vec<f32>,
    group: u32,
    looped: Option<Loop>,
}

/// One layer pass's state: its keys and values (so a prompt that extends an earlier one finds them) in the shared
/// engine's cache (attn::KvCache, a key head at a time; TORC_KV picks its format, int8 by default; a ring of its last
/// positions on a sliding-window pass that keeps one), and the last three inputs of its four convolutions (keys,
/// values, attention output, the experts' output), oldest first.
struct Pass {
    kc: crate::attn::KvCache,
    hist: Vec<f32>,
    /// TORC_GPU_ATTN=1 (gpu builds) on a pass that keeps every position: the GPU tier may take a share of its prompt
    /// blocks' attention, reading kc itself (gpu::run_block_ink)
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    card: bool,
}

/// Whether prompt blocks' attention may go to the GPU tier (a gpu build with TORC_GPU_ATTN=1).
fn gpu_attn() -> bool {
    cfg!(feature = "gpu") && crate::switches::on("TORC_GPU_ATTN")
}

/// The time spent in each phase of forward, summed over calls (TORC_PROF=1).
pub static PROF: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];
pub const PHASES: [&str; 9] = [
    "embed, mixes and head",
    "inputs",
    "q, k, v products",
    "convolutions and clips",
    "attention",
    "output",
    "router",
    "experts",
    "expert sums",
];

pub struct Ink {
    pub h: InkHp,
    pub w: Weights,
    layers: Vec<ILayer>,
    pass: Vec<Pass>,
    tok_norm: Vec<f32>,
    out_norm: Vec<f32>,
    out_query: Vec<f32>,
    pub n_ctx: u32,
    /// the sliding-window passes' cache length when they keep a ring of their last positions (None: every pass
    /// keeps the whole context)
    ring: Option<usize>,
    /// optional DFlash/DFlash2 feature capture: ascending tap indices (`0..=n_calls()`), per-tap buffers, row cap.
    dcap: Option<(Vec<u32>, Vec<Vec<f32>>, usize)>,
}

/// What a token block's passes carry from one layer pass to the next (forward_range): the stream, the earlier
/// blocks' outputs, from the loop's start its input (stream and blocks) and, from its second pass, the pass before's
/// blocks and output. Each vector is n x d_model; to_f32 / from_f32 send it between machines.
#[derive(Clone)]
pub struct Carry {
    pub x: Vec<f32>,
    pub blocks: Vec<Vec<f32>>,
    pub prelude: Option<(Vec<f32>, Vec<Vec<f32>>)>,
    pub bank: Option<(Vec<Vec<f32>>, Vec<f32>)>,
}

impl Carry {
    /// As words: a header of counts (blocks; prelude present and its blocks; bank present and its blocks) as f32
    /// bits, then every vector in that order.
    pub fn to_f32(&self) -> Vec<f32> {
        let (pn, pb) = self.prelude.as_ref().map_or((0, 0), |p| (1, p.1.len()));
        let (bn, bb) = self.bank.as_ref().map_or((0, 0), |b| (1, b.0.len()));
        let mut v: Vec<f32> = [self.blocks.len(), pn, pb, bn, bb].iter().map(|&k| f32::from_bits(k as u32)).collect();
        v.extend(&self.x);
        for b in &self.blocks {
            v.extend(b);
        }
        if let Some((px, pbs)) = &self.prelude {
            v.extend(px);
            for b in pbs {
                v.extend(b);
            }
        }
        if let Some((bbs, bo)) = &self.bank {
            for b in bbs {
                v.extend(b);
            }
            v.extend(bo);
        }
        v
    }

    /// The carry to_f32 made, for vectors of len floats each.
    pub fn from_f32(v: &[f32], len: usize) -> Result<Carry> {
        if v.len() < 5 {
            return err("carry: too short");
        }
        let k: Vec<usize> = v[..5].iter().map(|f| f.to_bits() as usize).collect();
        // the counts come over the link: a sum that overflows is a wrong length, not a wrap
        let want = (|| {
            let b = k[1].checked_mul(k[2].checked_add(1)?)?;
            let c = k[3].checked_mul(k[4].checked_add(1)?)?;
            1usize.checked_add(k[0])?.checked_add(b)?.checked_add(c)?.checked_mul(len)?.checked_add(5)
        })();
        if want != Some(v.len()) {
            return err("carry: wrong length");
        }
        let mut at = 5;
        let mut take = || {
            let r = v[at..at + len].to_vec();
            at += len;
            r
        };
        let x = take();
        let blocks = (0..k[0]).map(|_| take()).collect();
        let prelude = if k[1] == 1 {
            let px = take();
            Some((px, (0..k[2]).map(|_| take()).collect()))
        } else {
            None
        };
        let bank = if k[3] == 1 {
            let bbs: Vec<Vec<f32>> = (0..k[4]).map(|_| take()).collect();
            Some((bbs, take()))
        } else {
            None
        };
        Ok(Carry { x, blocks, prelude, bank })
    }
}

/// Runs f(i) for i in 0..n: on this thread for a single item, else over the pool (each item writes only its own
/// rows, so the bits are the same either way).
fn each(n: usize, f: &(dyn Fn(usize) + Sync)) {
    if n < 2 { (0..n).for_each(f) } else { crate::pool::par_for(n, f) }
}

/// The rows of x (n x d) quantised for the matrix products.
fn quant(x: &[f32], n: usize, d: usize) -> Q8 {
    let nb = d / QK;
    let mut q = Q8::new(n * nb);
    let qp = crate::pool::Q8Ptr::new(q.view_mut());
    // SAFETY: item t owns token t's blocks of q
    each(n, &|t| kops::q8k_quantize(&x[t * d..(t + 1) * d], unsafe { qp.slice(t * nb, nb) }));
    q
}

/// x over its root mean square (no weights).
fn rms(out: &mut [f32], x: &[f32], eps: f32) {
    let mut ss = 0.0f64;
    for &v in x {
        ss += v as f64 * v as f64;
    }
    let scale = 1.0f32 / ((ss / x.len() as f64) as f32 + eps).sqrt();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * scale;
    }
}

/// Whether the NPU tier runs Inkling's SITU feed-forwards (set at load), so its hot experts may go there.
static SITU_NPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Fast local FP32 dot product matching `sgemm_nt_4x4_neon` bit-for-bit (4-lane NEON FMA + `vpaddq_f32`).
#[inline]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let n = a.len();
        // SAFETY: slice lengths match and pointer offsets stay strictly `< n`.
        unsafe {
            let (ap, bp) = (a.as_ptr(), b.as_ptr());
            let mut c = vdupq_n_f32(0.0);
            let mut p = 0;
            while p + 4 <= n {
                c = vfmaq_f32(c, vld1q_f32(ap.add(p)), vld1q_f32(bp.add(p)));
                p += 4;
            }
            let r = vpaddq_f32(vpaddq_f32(c, c), vpaddq_f32(c, c));
            let mut s = vgetq_lane_f32::<0>(r);
            while p < n {
                s = (*ap.add(p)).mul_add(*bp.add(p), s);
                p += 1;
            }
            s
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        kops::dot_f32(a, b)
    }
}

/// Computes 4 FP32 dot products (`a . b0..b3`) in lockstep, bit-identical to `sgemm_nt_4x4_neon` and `dot_f32_fast`.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f32_1x4_neon(
    a: *const f32,
    b0: *const f32,
    b1: *const f32,
    b2: *const f32,
    b3: *const f32,
    k: usize,
) -> [f32; 4] {
    use core::arch::aarch64::*;
    // SAFETY: caller guarantees each pointer has at least `k` valid f32s.
    unsafe {
        let mut c0 = vdupq_n_f32(0.0);
        let mut c1 = vdupq_n_f32(0.0);
        let mut c2 = vdupq_n_f32(0.0);
        let mut c3 = vdupq_n_f32(0.0);
        let mut p = 0;
        while p + 4 <= k {
            let va = vld1q_f32(a.add(p));
            c0 = vfmaq_f32(c0, va, vld1q_f32(b0.add(p)));
            c1 = vfmaq_f32(c1, va, vld1q_f32(b1.add(p)));
            c2 = vfmaq_f32(c2, va, vld1q_f32(b2.add(p)));
            c3 = vfmaq_f32(c3, va, vld1q_f32(b3.add(p)));
            p += 4;
        }
        let r = vpaddq_f32(vpaddq_f32(c0, c1), vpaddq_f32(c2, c3));
        let mut out = [0.0f32; 4];
        vst1q_f32(out.as_mut_ptr(), r);
        while p < k {
            let av = *a.add(p);
            out[0] = av.mul_add(*b0.add(p), out[0]);
            out[1] = av.mul_add(*b1.add(p), out[1]);
            out[2] = av.mul_add(*b2.add(p), out[2]);
            out[3] = av.mul_add(*b3.add(p), out[3]);
            p += 1;
        }
        out
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sgemm_nt_4x4_neon(
    a0: *const f32,
    a1: *const f32,
    a2: *const f32,
    a3: *const f32,
    b0: *const f32,
    b1: *const f32,
    b2: *const f32,
    b3: *const f32,
    k: usize,
    out: &mut [[f32; 4]; 4],
) {
    use core::arch::aarch64::*;
    // SAFETY: caller guarantees each row pointer has at least `k` valid f32s.
    unsafe {
        let mut c00 = vdupq_n_f32(0.0);
        let mut c01 = vdupq_n_f32(0.0);
        let mut c02 = vdupq_n_f32(0.0);
        let mut c03 = vdupq_n_f32(0.0);
        let mut c10 = vdupq_n_f32(0.0);
        let mut c11 = vdupq_n_f32(0.0);
        let mut c12 = vdupq_n_f32(0.0);
        let mut c13 = vdupq_n_f32(0.0);
        let mut c20 = vdupq_n_f32(0.0);
        let mut c21 = vdupq_n_f32(0.0);
        let mut c22 = vdupq_n_f32(0.0);
        let mut c23 = vdupq_n_f32(0.0);
        let mut c30 = vdupq_n_f32(0.0);
        let mut c31 = vdupq_n_f32(0.0);
        let mut c32 = vdupq_n_f32(0.0);
        let mut c33 = vdupq_n_f32(0.0);
        let mut p = 0;
        while p + 4 <= k {
            let va0 = vld1q_f32(a0.add(p));
            let va1 = vld1q_f32(a1.add(p));
            let va2 = vld1q_f32(a2.add(p));
            let va3 = vld1q_f32(a3.add(p));
            let vb0 = vld1q_f32(b0.add(p));
            let vb1 = vld1q_f32(b1.add(p));
            let vb2 = vld1q_f32(b2.add(p));
            let vb3 = vld1q_f32(b3.add(p));
            c00 = vfmaq_f32(c00, va0, vb0);
            c01 = vfmaq_f32(c01, va0, vb1);
            c02 = vfmaq_f32(c02, va0, vb2);
            c03 = vfmaq_f32(c03, va0, vb3);
            c10 = vfmaq_f32(c10, va1, vb0);
            c11 = vfmaq_f32(c11, va1, vb1);
            c12 = vfmaq_f32(c12, va1, vb2);
            c13 = vfmaq_f32(c13, va1, vb3);
            c20 = vfmaq_f32(c20, va2, vb0);
            c21 = vfmaq_f32(c21, va2, vb1);
            c22 = vfmaq_f32(c22, va2, vb2);
            c23 = vfmaq_f32(c23, va2, vb3);
            c30 = vfmaq_f32(c30, va3, vb0);
            c31 = vfmaq_f32(c31, va3, vb1);
            c32 = vfmaq_f32(c32, va3, vb2);
            c33 = vfmaq_f32(c33, va3, vb3);
            p += 4;
        }
        let r0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
        let r1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
        let r2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
        let r3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));
        vst1q_f32(out[0].as_mut_ptr(), r0);
        vst1q_f32(out[1].as_mut_ptr(), r1);
        vst1q_f32(out[2].as_mut_ptr(), r2);
        vst1q_f32(out[3].as_mut_ptr(), r3);
        while p < k {
            let (av0, av1, av2, av3) = (*a0.add(p), *a1.add(p), *a2.add(p), *a3.add(p));
            let (bv0, bv1, bv2, bv3) = (*b0.add(p), *b1.add(p), *b2.add(p), *b3.add(p));
            out[0][0] = av0.mul_add(bv0, out[0][0]);
            out[0][1] = av0.mul_add(bv1, out[0][1]);
            out[0][2] = av0.mul_add(bv2, out[0][2]);
            out[0][3] = av0.mul_add(bv3, out[0][3]);
            out[1][0] = av1.mul_add(bv0, out[1][0]);
            out[1][1] = av1.mul_add(bv1, out[1][1]);
            out[1][2] = av1.mul_add(bv2, out[1][2]);
            out[1][3] = av1.mul_add(bv3, out[1][3]);
            out[2][0] = av2.mul_add(bv0, out[2][0]);
            out[2][1] = av2.mul_add(bv1, out[2][1]);
            out[2][2] = av2.mul_add(bv2, out[2][2]);
            out[2][3] = av2.mul_add(bv3, out[2][3]);
            out[3][0] = av3.mul_add(bv0, out[3][0]);
            out[3][1] = av3.mul_add(bv1, out[3][1]);
            out[3][2] = av3.mul_add(bv2, out[3][2]);
            out[3][3] = av3.mul_add(bv3, out[3][3]);
            p += 1;
        }
    }
}

/// Computes `C[m, n] = A[m, k] @ B[n, k]^T` on a single thread using token-major 4x4 NEON tiles.
fn sgemm_nt_tile(
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    while i + 4 <= m {
        let mut j = 0;
        let mut block = [[0.0f32; 4]; 4];
        while j + 4 <= n {
            // SAFETY: loop bounds guarantee rows `i..i+4` of `a`, `j..j+4` of `b`, and length `k`.
            unsafe {
                sgemm_nt_4x4_neon(
                    a.as_ptr().add(i * lda),
                    a.as_ptr().add((i + 1) * lda),
                    a.as_ptr().add((i + 2) * lda),
                    a.as_ptr().add((i + 3) * lda),
                    b.as_ptr().add(j * ldb),
                    b.as_ptr().add((j + 1) * ldb),
                    b.as_ptr().add((j + 2) * ldb),
                    b.as_ptr().add((j + 3) * ldb),
                    k,
                    &mut block,
                );
            }
            for r in 0..4 {
                c[(i + r) * ldc + j..(i + r) * ldc + j + 4].copy_from_slice(&block[r]);
            }
            j += 4;
        }
        while j < n {
            let bj = &b[j * ldb..j * ldb + k];
            for r in 0..4 {
                c[(i + r) * ldc + j] = dot_f32_fast(&a[(i + r) * lda..(i + r) * lda + k], bj);
            }
            j += 1;
        }
        i += 4;
    }
    while i < m {
        let ai = &a[i * lda..i * lda + k];
        let mut j = 0;
        #[cfg(target_arch = "aarch64")]
        while j + 4 <= n {
            // SAFETY: loop bounds guarantee `ai` and rows `j..j+4` of `b` have length `k`.
            let vals = unsafe {
                dot_f32_1x4_neon(
                    ai.as_ptr(),
                    b.as_ptr().add(j * ldb),
                    b.as_ptr().add((j + 1) * ldb),
                    b.as_ptr().add((j + 2) * ldb),
                    b.as_ptr().add((j + 3) * ldb),
                    k,
                )
            };
            c[i * ldc + j..i * ldc + j + 4].copy_from_slice(&vals);
            j += 4;
        }
        while j < n {
            c[i * ldc + j] = dot_f32_fast(ai, &b[j * ldb..j * ldb + k]);
            j += 1;
        }
        i += 1;
    }
}

/// Parallel `C[m, n] = A[m, k] @ B[n, k]^T` split over 16-row token tiles.
fn sgemm_nt_f32(
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    m: usize,
    n: usize,
    k: usize,
) {
    const MT: usize = 16;
    let cp = SyncPtr::new(c);
    each(m.div_ceil(MT), &|ti| {
        let i0 = ti * MT;
        let rows = (i0 + MT).min(m) - i0;
        // SAFETY: each tile owns disjoint contiguous rows `i0..i0+rows` of `c`.
        let ct = unsafe { cp.slice(i0 * ldc, rows * ldc) };
        sgemm_nt_tile(&a[i0 * lda..], lda, b, ldb, ct, ldc, rows, n, k);
    });
}

/// x scaled down to a length of at most `limit`, after an optional scale a number.
fn clip(x: &mut [f32], scale: Option<&[f32]>, limit: f32) {
    if let Some(s) = scale {
        for (v, k) in x.iter_mut().zip(s) {
            *v *= k;
        }
    }
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt() + 1e-6;
    let f = (limit / norm).clamp(0.0, 1.0);
    for v in x.iter_mut() {
        *v *= f;
    }
}

/// The mix over the depth: each token's earlier block outputs and its current stream, each over its root mean
/// square, weighted by a softmax of their products with each of the `nq` queries (over the square root of the width).
/// n x nq x dm.
fn mix(blocks: &[Vec<f32>], cur: &[f32], query: &[f32], n: usize, dm: usize) -> Vec<f32> {
    let nq = query.len() / dm;
    let k = blocks.len() + 1;
    let mut out = vec![0.0f32; n * nq * dm];
    let op = SyncPtr::new(&mut out);
    let scale = 1.0 / (dm as f32).sqrt();
    each(n, &|t| {
        let mut st = crate::scratch::buf::<f32>("ink.mix_st", k * dm);
        for (i, b) in blocks.iter().enumerate() {
            rms(&mut st[i * dm..(i + 1) * dm], &b[t * dm..(t + 1) * dm], 1e-6);
        }
        rms(&mut st[(k - 1) * dm..k * dm], &cur[t * dm..(t + 1) * dm], 1e-6);
        // SAFETY: item t owns token t's rows of out
        let o = unsafe { op.slice(t * nq * dm, nq * dm) };
        let mut s_stack = [0.0f32; 32];
        let mut s_vec = Vec::new();
        let s: &mut [f32] = if k <= 32 {
            &mut s_stack[..k]
        } else {
            s_vec.resize(k, 0.0);
            &mut s_vec[..]
        };
        for j in 0..nq {
            let q = &query[j * dm..(j + 1) * dm];
            let mut mx = f32::NEG_INFINITY;
            for (i, si) in s.iter_mut().enumerate() {
                let row = &st[i * dm..(i + 1) * dm];
                let d = dot_f32_fast(row, q);
                let v = d * scale;
                *si = v;
                if v > mx {
                    mx = v;
                }
            }
            let mut sum = 0.0f32;
            for si in s.iter_mut() {
                let e = crate::act::expf(*si - mx);
                *si = e;
                sum += e;
            }
            let inv_sum = 1.0 / sum;
            let oj = &mut o[j * dm..(j + 1) * dm];
            for (i, &e) in s.iter().enumerate() {
                let p = e * inv_sum;
                kops::axpy_f32(oj, p, &st[i * dm..(i + 1) * dm]);
            }
        }
    });
    out
}

/// A looped layer's input with the message of the pass before: (1 - forget) x + gain message, gain and forget each
/// tanh of a rank-wide product of x and the message over their root mean squares. In place, n rows of dm.
/// `msg` holds each token's message at `t * msg_stride + msg_off .. + dm`.
fn control(
    x: &mut [f32],
    msg: &[f32],
    msg_stride: usize,
    msg_off: usize,
    c: &Ctrl,
    n: usize,
    dm: usize,
    rank: usize,
) {
    let mut g = vec![0.0f32; n * 2 * dm];
    {
        let gp = SyncPtr::new(&mut g);
        each(n, &|t| {
            // SAFETY: item t owns token t's row of g
            let gt = unsafe { gp.slice(t * 2 * dm, 2 * dm) };
            let mt = &msg[t * msg_stride + msg_off..t * msg_stride + msg_off + dm];
            rms(&mut gt[..dm], &x[t * dm..(t + 1) * dm], 1e-6);
            rms(&mut gt[dm..], mt, 1e-6);
        });
    }
    let mut low = vec![0.0f32; n * rank];
    if n > 1 {
        sgemm_nt_f32(&g, 2 * dm, &c.down, 2 * dm, &mut low, rank, n, rank, 2 * dm);
        const MT: usize = 16;
        const NC: usize = 64;
        let xp = SyncPtr::new(x);
        let low_ref = &low;
        each(n.div_ceil(MT), &|ti| {
            let t0 = ti * MT;
            let rows = (t0 + MT).min(n) - t0;
            let mut g_tile = [0.0f32; MT * NC];
            let mut f_tile = [0.0f32; MT * NC];
            let low_t = &low_ref[t0 * rank..];
            let mut j0 = 0;
            while j0 < dm {
                let cols = (j0 + NC).min(dm) - j0;
                sgemm_nt_tile(low_t, rank, &c.gain[j0 * rank..], rank, &mut g_tile, NC, rows, cols, rank);
                sgemm_nt_tile(low_t, rank, &c.forget[j0 * rank..], rank, &mut f_tile, NC, rows, cols, rank);
                for r in 0..rows {
                    let t = t0 + r;
                    let mt = &msg[t * msg_stride + msg_off + j0..t * msg_stride + msg_off + j0 + cols];
                    // SAFETY: each tile owns disjoint token rows `t0..t0+rows` of `x`.
                    let xt = unsafe { xp.slice(t * dm + j0, cols) };
                    let gt = &g_tile[r * NC..r * NC + cols];
                    let ft = &f_tile[r * NC..r * NC + cols];
                    for ((xv, &mv), (&gv, &fv)) in xt.iter_mut().zip(mt).zip(gt.iter().zip(ft)) {
                        let gain = crate::act::tanhf(gv);
                        let forget = crate::act::tanhf(fv);
                        *xv = (*xv - forget * *xv) + gain * mv;
                    }
                }
                j0 += NC;
            }
        });
        return;
    }
    {
        let lp = SyncPtr::new(&mut low);
        let per = rank.div_ceil(CTRL_SPLIT);
        each(n * CTRL_SPLIT, &|i| {
            let (t, s) = (i / CTRL_SPLIT, i % CTRL_SPLIT);
            let (r0, r1) = ((s * per).min(rank), ((s + 1) * per).min(rank));
            let gt = &g[t * 2 * dm..(t + 1) * 2 * dm];
            // SAFETY: item i owns ranks r0..r1 of token t
            let lt = unsafe { lp.slice(t * rank + r0, r1 - r0) };
            let mut o_idx = 0;
            #[cfg(target_arch = "aarch64")]
            while o_idx + 4 <= lt.len() {
                let r = r0 + o_idx;
                let vals = unsafe {
                    dot_f32_1x4_neon(
                        gt.as_ptr(),
                        c.down.as_ptr().add(r * 2 * dm),
                        c.down.as_ptr().add((r + 1) * 2 * dm),
                        c.down.as_ptr().add((r + 2) * 2 * dm),
                        c.down.as_ptr().add((r + 3) * 2 * dm),
                        2 * dm,
                    )
                };
                lt[o_idx..o_idx + 4].copy_from_slice(&vals);
                o_idx += 4;
            }
            while o_idx < lt.len() {
                let r = r0 + o_idx;
                lt[o_idx] = dot_f32_fast(&c.down[r * 2 * dm..(r + 1) * 2 * dm], gt);
                o_idx += 1;
            }
        });
    }
    let xp = SyncPtr::new(x);
    let per = dm.div_ceil(CTRL_SPLIT);
    each(n * CTRL_SPLIT, &|i| {
        let (t, s) = (i / CTRL_SPLIT, i % CTRL_SPLIT);
        let (i0, i1) = ((s * per).min(dm), ((s + 1) * per).min(dm));
        // SAFETY: item i owns numbers i0..i1 of token t's row of x
        let xt = unsafe { xp.slice(t * dm + i0, i1 - i0) };
        let mt = &msg[t * msg_stride + msg_off + i0..t * msg_stride + msg_off + i1];
        let lt = &low[t * rank..(t + 1) * rank];
        let mut j = 0;
        #[cfg(target_arch = "aarch64")]
        while j + 4 <= xt.len() {
            let idx = i0 + j;
            let gv = unsafe {
                dot_f32_1x4_neon(
                    lt.as_ptr(),
                    c.gain.as_ptr().add(idx * rank),
                    c.gain.as_ptr().add((idx + 1) * rank),
                    c.gain.as_ptr().add((idx + 2) * rank),
                    c.gain.as_ptr().add((idx + 3) * rank),
                    rank,
                )
            };
            let fv = unsafe {
                dot_f32_1x4_neon(
                    lt.as_ptr(),
                    c.forget.as_ptr().add(idx * rank),
                    c.forget.as_ptr().add((idx + 1) * rank),
                    c.forget.as_ptr().add((idx + 2) * rank),
                    c.forget.as_ptr().add((idx + 3) * rank),
                    rank,
                )
            };
            for k in 0..4 {
                let gain = crate::act::tanhf(gv[k]);
                let forget = crate::act::tanhf(fv[k]);
                let xv = &mut xt[j + k];
                *xv = (*xv - forget * *xv) + gain * mt[j + k];
            }
            j += 4;
        }
        while j < xt.len() {
            let idx = i0 + j;
            let gain = crate::act::tanhf(dot_f32_fast(&c.gain[idx * rank..(idx + 1) * rank], lt));
            let forget = crate::act::tanhf(dot_f32_fast(&c.forget[idx * rank..(idx + 1) * rank], lt));
            let xv = &mut xt[j];
            *xv = (*xv - forget * *xv) + gain * mt[j];
            j += 1;
        }
    });
}

/// How many runs a token's control is split into, so a single token's work spreads over the pool.
const CTRL_SPLIT: usize = 16;

/// A causal convolution of 4 taps with its residual, in place over n rows of c numbers, in token order: each
/// number's last three inputs come from `hist` (3 x c, oldest first), which moves on. `taps` is c x 4, the last tap
/// on the current input. `dynamic` adds taps that depend on the input (n rows of heads x 4, a head's first tap on
/// the current input). The sum with the input is scaled by 1 / sqrt(taps + 1), the dynamic taps counted too.
#[inline(always)]
fn conv_step(h0: f32, h1: f32, h2: f32, cur: f32, w: &[f32], tap: Option<&[f32]>, scale: f32) -> f32 {
    let mut out = (((h0 * w[0]) + (h1 * w[1])) + (h2 * w[2])) + (cur * w[3]);
    if let Some(t) = tap {
        out = (((out + cur * t[0]) + h2 * t[1]) + h1 * t[2]) + h0 * t[3];
    }
    (cur + out) * scale
}

fn convolve_snap(
    x: &mut [f32],
    n: usize,
    c: usize,
    taps: &[f32],
    dynamic: Option<(&[f32], usize)>,
    hist: &mut [f32],
    snap: Option<(&mut [f32], usize, usize)>,
) {
    let scale = 1.0 / ((if dynamic.is_some() { 8.0f32 } else { 4.0 }) + 1.0).sqrt();
    if let Some((snaps, stride, base)) = snap {
        let sp = SyncPtr::new(snaps);
        let xp = SyncPtr::new(x);
        let hp = SyncPtr::new(hist);
        let chunk = 128usize;
        let run = |ci: usize| {
            let (i0, i1) = (ci * chunk, ((ci + 1) * chunk).min(c));
            for i in i0..i1 {
                let w = &taps[i * 4..i * 4 + 4];
                // SAFETY: each chunk owns disjoint channel `i` across all `t`, `hist`, and `snaps`.
                let (mut h0, mut h1, mut h2) = unsafe { (*hp.at(i), *hp.at(c + i), *hp.at(2 * c + i)) };
                if let Some((d, heads)) = dynamic {
                    let hh = i / (c / heads);
                    for t in 0..n {
                        // SAFETY: disjoint channel `i` and disjoint `t`.
                        unsafe {
                            let xti = xp.at(t * c + i);
                            let cur = *xti;
                            let tap = &d[(t * heads + hh) * 4..(t * heads + hh) * 4 + 4];
                            *xti = conv_step(h0, h1, h2, cur, w, Some(tap), scale);
                            h0 = h1;
                            h1 = h2;
                            h2 = cur;
                            let dst = t * stride + base + i;
                            *sp.at(dst) = h0;
                            *sp.at(dst + c) = h1;
                            *sp.at(dst + 2 * c) = h2;
                        }
                    }
                } else {
                    for t in 0..n {
                        // SAFETY: disjoint channel `i` and disjoint `t`.
                        unsafe {
                            let xti = xp.at(t * c + i);
                            let cur = *xti;
                            *xti = conv_step(h0, h1, h2, cur, w, None, scale);
                            h0 = h1;
                            h1 = h2;
                            h2 = cur;
                            let dst = t * stride + base + i;
                            *sp.at(dst) = h0;
                            *sp.at(dst + c) = h1;
                            *sp.at(dst + 2 * c) = h2;
                        }
                    }
                }
                // SAFETY: disjoint channel `i`.
                unsafe {
                    *hp.at(i) = h0;
                    *hp.at(c + i) = h1;
                    *hp.at(2 * c + i) = h2;
                }
            }
        };
        if n > 1 && c >= 256 {
            crate::pool::par_for(c.div_ceil(chunk), &run);
        } else {
            for ci in 0..c.div_ceil(chunk) {
                run(ci);
            }
        }
        return;
    }
    if n > 1 && c >= 256 {
        const CHUNK: usize = 128;
        let xp = SyncPtr::new(x);
        let hp = SyncPtr::new(hist);
        crate::pool::par_for(c.div_ceil(CHUNK), &|ci| {
            let (i0, i1) = (ci * CHUNK, ((ci + 1) * CHUNK).min(c));
            for i in i0..i1 {
                let w = &taps[i * 4..i * 4 + 4];
                // SAFETY: each chunk owns disjoint channel `i` across all `t` and all 3 `hist` slots.
                let (mut h0, mut h1, mut h2) = unsafe { (*hp.at(i), *hp.at(c + i), *hp.at(2 * c + i)) };
                if let Some((d, heads)) = dynamic {
                    let hh = i / (c / heads);
                    for t in 0..n {
                        // SAFETY: disjoint channel `i`.
                        unsafe {
                            let xti = xp.at(t * c + i);
                            let cur = *xti;
                            let tap = &d[(t * heads + hh) * 4..(t * heads + hh) * 4 + 4];
                            *xti = conv_step(h0, h1, h2, cur, w, Some(tap), scale);
                            h0 = h1;
                            h1 = h2;
                            h2 = cur;
                        }
                    }
                } else {
                    for t in 0..n {
                        // SAFETY: disjoint channel `i`.
                        unsafe {
                            let xti = xp.at(t * c + i);
                            let cur = *xti;
                            *xti = conv_step(h0, h1, h2, cur, w, None, scale);
                            h0 = h1;
                            h1 = h2;
                            h2 = cur;
                        }
                    }
                }
                // SAFETY: disjoint channel `i`.
                unsafe {
                    *hp.at(i) = h0;
                    *hp.at(c + i) = h1;
                    *hp.at(2 * c + i) = h2;
                }
            }
        });
        return;
    }
    for t in 0..n {
        let xt = &mut x[t * c..(t + 1) * c];
        for i in 0..c {
            let w = &taps[i * 4..i * 4 + 4];
            let (h0, h1, h2, cur) = (hist[i], hist[c + i], hist[2 * c + i], xt[i]);
            let tap = dynamic.map(|(d, heads)| {
                let hh = i / (c / heads);
                &d[(t * heads + hh) * 4..(t * heads + hh) * 4 + 4]
            });
            xt[i] = conv_step(h0, h1, h2, cur, w, tap, scale);
            hist[i] = h1;
            hist[c + i] = h2;
            hist[2 * c + i] = cur;
        }
    }
}

impl Ink {
    pub fn load(path: &str, n_ctx: u32) -> Result<Ink> {
        // ARM: the experts on large pages by default (TORC_EXPERTS_LARGE=0 turns it off). Small pages make the first
        // pass slow and leave the experts' products waiting on address translation when each token asks for other
        // experts; the mapped pages are handed back after the copy there (weights.rs), so only one copy is held
        if cfg!(target_arch = "aarch64") && !crate::switches::given("TORC_EXPERTS_LARGE") {
            crate::switches::set("TORC_EXPERTS_LARGE", "1");
        }
        let w = Weights::load(path)?;
        let h = InkHp::from_meta(&w.file.metadata)?;
        crate::pipe::set_ident(
            &w.file.header.model_id,
            w.file.header.file_bytes,
            h.n_layer as u32,
            h.d_model as u32,
            0,
            w.file.tensors.len(),
            n_ctx,
        );
        // the prompt block a server reads with when neither TORC_BLOCK nor the tune file chose one (tune::block): 512
        // on one machine, 256 on two (twice the blocks, so the two machines' halves overlap more)
        crate::tune::set_block_rule(if crate::switches::given("TORC_PIPE") { 256 } else { 512 });
        crate::tune::set_reads_block();
        let (dm, kvd) = (h.d_model, h.n_head_kv * h.head_dim);
        let mut layers = Vec::with_capacity(h.n_layer);
        for l in 0..h.n_layer {
            let lw = l as u32;
            let group = w
                .file
                .blocks
                .iter()
                .find(|b| b.layer == lw && b.kind == BlockKind::Moe && b.experts.is_some())
                .and_then(|b| b.experts)
                .ok_or_else(|| format::Error(format!("layer {l}: no routed experts")))?;
            let x = w.layer_experts(group);
            let want_w = if x.pack.gate.ty == kernels::TY_FITQ2 { h.d_ff } else { h.d_ff_pad };
            if x.n_expert as usize != h.n_expert || x.d_in as usize != dm || x.width as usize != want_w {
                return err(format!(
                    "layer {l}: experts of {} x {} x {}, expected {} x {} x {} (convert the GGUF again)",
                    x.n_expert, x.d_in, x.width, h.n_expert, dm, want_w
                ));
            }
            let f = |s: &str| -> Result<Vec<f32>> { w.layer(lw, s)?.f32s() };
            let in_norm = if h.swa[l] {
                vec![f("attn_norm.weight")?]
            } else {
                vec![f("attn_q_inp_norm.weight")?, f("attn_k_inp_norm.weight")?, f("attn_v_inp_norm.weight")?]
            };
            let looped = if (h.loop_start..h.loop_end).contains(&l) {
                let ctrl = |p: &str| -> Result<Ctrl> {
                    Ok(Ctrl {
                        down: f(&format!("loop_{p}_ctrl_down.weight"))?,
                        gain: f(&format!("loop_{p}_ctrl_gain.weight"))?,
                        forget: f(&format!("loop_{p}_ctrl_forget.weight"))?,
                    })
                };
                Some(Loop {
                    msg_query: f("loop_msg_query.weight")?,
                    ctrl: [ctrl("q")?, ctrl("k")?, ctrl("v")?, ctrl("ffn")?],
                })
            } else {
                None
            };
            let ly = ILayer {
                in_norm,
                q_clip: f("attn_q_clip.weight")?,
                rel_bias: f("attn_rel_bias.weight")?,
                rel_clip: f("attn_rel_clip.weight")?,
                k_conv: f("attn_k_conv.weight")?,
                v_conv: f("attn_v_conv.weight")?,
                attn_conv: f("attn_post_conv.weight")?,
                ffn_conv: f("ffn_post_conv.weight")?,
                attn_query: if l > 0 { f("attn_res_query.weight")? } else { Vec::new() },
                ffn_query: f("ffn_res_query.weight")?,
                ffn_norm: f("ffn_norm.weight")?,
                router: f("ffn_gate_inp.weight")?,
                pick_bias: f("exp_probs_b.bias")?,
                group,
                looped,
            };
            if ly.rel_bias.len() != h.n_rel * h.extent
                || ly.q_clip.len() != h.n_head * h.head_dim
                || ly.k_conv.len() != kvd * 4
                || ly.attn_query.len()
                    != if l == 0 {
                        0
                    } else if h.swa[l] {
                        dm
                    } else {
                        3 * dm
                    }
            {
                return err(format!("layer {l}: a tensor of an unexpected shape"));
            }
            layers.push(ly);
        }
        // a layer pass's state: the passes after the first come after the layers, a looped stretch at a time. A
        // sliding-window pass reads only its last `window` positions, so it keeps a ring of window + a block +
        // RING_SLACK of them (the cache is indexed by position modulo its length everywhere), not the whole context:
        // at 32k positions the 40 such passes would otherwise hold 10.7 GB. TORC_INK_RING=0 keeps every position.
        // The GPU tier's Inkling kernel is written for this file's shape: 16 numbers a relative vector, a bias table
        // 1024 back
        let card = gpu_attn() && h.n_rel == 16 && h.extent == 1024;
        if gpu_attn() && !card {
            eprintln!(
                "TORC_GPU_ATTN: this Inkling file's attention shape isn't one the GPU tier runs; the CPU does it"
            );
        }
        // the cache's format: TORC_KV, else int8 with a scale a row (a quarter of f32's bytes to read for each token
        // written, which is most of writing at depth, for about the drift f32 shows). With TORC_GPU_ATTN the card
        // reads every pass's prompt blocks from this cache (int8 or 16-bit rows), and the shared engine runs the
        // CPU's share of each block; the tier reads rows by position, so with it the sliding-window passes keep every
        // position too (no ring: at 32k about 2.7 GB more at int8), and an f32 cache, which it leaves to the CPU,
        // keeps its rings
        let kvf = crate::attn::kv_switch()?.unwrap_or(crate::attn::KvFmt::I8);
        let card = card && kvf != crate::attn::KvFmt::F32;
        let ring = (!crate::switches::is("TORC_INK_RING", "0") && !card)
            .then_some((h.window + BLOCK_MAX + RING_SLACK).next_multiple_of(256))
            .filter(|&c| c < n_ctx as usize);
        let span = h.loop_end - h.loop_start;
        let pass = (0..h.n_pass)
            .map(|s| {
                let l = if s < h.n_layer { s } else { h.loop_start + (s - h.n_layer) % span };
                let cap = match ring {
                    Some(c) if h.swa[l] => c,
                    _ => n_ctx as usize,
                };
                let mut kc = crate::attn::KvCache::with_fmt(h.n_head_kv, h.head_dim, cap, kvf);
                kc.ring = cap < n_ctx as usize;
                Pass { hist: vec![0.0; 3 * (2 * kvd + 2 * dm)], card: card && !kc.ring, kc }
            })
            .collect();
        let tok_norm = w.need("token_embd_norm.weight")?.f32s()?;
        let out_norm = w.need("output_norm.weight")?.f32s()?;
        let out_query = w.need("output_res_query.weight")?.f32s()?;
        // TORC_NPU=1: the dense products of big prompt blocks on the NPU (attention's q, gate, k, v and output),
        // uploaded once for every pass that uses them, and with a usage profile (TORC_NPU_PROFILE, or this machine's
        // own) each layer's most used experts too, whose feed-forwards the NPU runs with SITU; off, nothing changes
        crate::npu::load(&w, h.n_layer as u32, &layers.iter().map(|ly: &ILayer| ly.group).collect::<Vec<_>>());
        if crate::npu::up() {
            let ok = crate::npu::set_situ(h.situ_beta, h.situ_lb);
            SITU_NPU.store(ok, std::sync::atomic::Ordering::Relaxed);
            eprintln!("npu: SITU feed-forwards {}", if ok { "on" } else { "not available: no experts there" });
        }
        Ok(Ink { h, w, layers, pass, tok_norm, out_norm, out_query, n_ctx, ring, dcap: None })
    }

    /// Whether positions written up to `upto` have overwritten what going back to a mark after `p` tokens would read:
    /// the sliding-window passes' ring holds each position until `cap` later ones, and reading on from p needs the
    /// window before it. Always false when every pass keeps the whole context.
    pub fn ring_lost(&self, p: usize, upto: usize) -> bool {
        self.ring.is_some_and(|cap| upto + self.h.window >= p + 1 + cap)
    }

    pub fn n_vocab(&self) -> usize {
        self.h.n_vocab
    }

    /// Every pass's convolution state, end to end: with the keys and values (in each pass's cache), the model's whole
    /// state after the tokens read so far. A prompt can go on from position p only with the state as it was at p.
    pub fn conv_state(&self) -> Vec<f32> {
        self.pass.iter().flat_map(|p| p.hist.iter().copied()).collect()
    }

    /// Puts conv_state back.
    pub fn set_conv_state(&mut self, state: &[f32]) -> Result<()> {
        if state.len() != self.pass.iter().map(|p| p.hist.len()).sum::<usize>() {
            return err("a convolution state of another shape");
        }
        let mut at = 0;
        for p in &mut self.pass {
            let n = p.hist.len();
            p.hist.copy_from_slice(&state[at..at + n]);
            at += n;
        }
        Ok(())
    }

    pub fn conv_state_len(&self) -> usize {
        self.pass.iter().map(|p| p.hist.len()).sum()
    }

    /// DFlash/DFlash2: capture rows entering `layers` (`0..n_calls()`) and final output norm at `n_calls()`.
    pub fn dflash_capture(&mut self, layers: &[u32], cap: usize) {
        if layers.is_empty() {
            self.dcap = None;
            return;
        }
        let mut ls = layers.to_vec();
        ls.sort_unstable();
        ls.dedup();
        let n = ls.len();
        self.dcap = Some((ls, vec![Vec::new(); n], cap));
    }

    pub fn dflash_features(&mut self) -> Vec<f32> {
        self.dcap.as_mut().map_or_else(Vec::new, |(_, b, _)| {
            let mut out = Vec::with_capacity(b.iter().map(|v| v.len()).sum());
            for v in b.iter_mut() {
                out.append(v);
            }
            out
        })
    }

    pub fn dflash_clear(&mut self) {
        if let Some((_, b, _)) = self.dcap.as_mut() {
            for v in b.iter_mut() {
                v.clear();
            }
        }
    }

    /// Runs a verification block of `tokens` at `pos0`, returning logits for all rows (`tokens.len() * n_vocab`) and
    /// per-position full `conv_state` snapshots (`snaps[r]` = state after consuming `tokens[..=r]`).
    pub fn verify_with_snaps(
        &mut self,
        tokens: &[u32],
        pos0: u32,
        logits: &mut [f32],
        snaps: &mut [f32],
    ) -> Result<()> {
        let total = self.n_calls();
        let stride = self.conv_state_len();
        if snaps.len() < tokens.len() * stride {
            return err("verify_with_snaps: snapshot buffer too small");
        }
        self.forward_range_snaps(tokens, pos0, None, 0, total, Some((logits, true)), Some((snaps, stride)))?;
        Ok(())
    }

    /// The positions of pass `s`'s cache a sequence going on from `npos` reads: every one before it on a full pass,
    /// the last `window` on a sliding-window pass.
    fn kept_rows(&self, s: usize, npos: usize) -> std::ops::Range<usize> {
        let h = &self.h;
        let span = h.loop_end - h.loop_start;
        let l = if s < h.n_layer { s } else { h.loop_start + (s - h.n_layer) % span };
        (if h.swa[l] { (npos + 1).saturating_sub(h.window) } else { 0 })..npos
    }

    /// A chat's state after `npos` tokens, for a saved chat on disk (chat/saved.rs): `conv` (the convolution state at
    /// npos, which a mark keeps), then each pass's keys and values at the positions going on from npos reads
    /// (kept_rows), a key head at a time. As bytes: npos and conv's length (u32), conv's f32s, then each row in its
    /// cache's format (attn::KvCache::put_row_bytes; f32 rows are 4 bytes a number).
    pub fn state_bytes_at(&self, npos: usize, conv: &[f32]) -> Vec<u8> {
        let (nkv, hd) = (self.h.n_head_kv, self.h.head_dim);
        let mut b = Vec::new();
        b.extend((npos as u32).to_le_bytes());
        b.extend((conv.len() as u32).to_le_bytes());
        for x in conv {
            b.extend(x.to_le_bytes());
        }
        for (s, p) in self.pass.iter().enumerate() {
            let rows = self.kept_rows(s, npos);
            for which in [false, true] {
                for g in 0..nkv {
                    for q in rows.clone() {
                        p.kc.put_row_bytes(g, q, hd, which, &mut b);
                    }
                }
            }
        }
        b
    }

    /// The bytes of one cache row of pass `s` in state_bytes_at.
    fn row_bytes(&self, s: usize) -> usize {
        self.pass[s].kc.row_bytes(self.h.head_dim)
    }

    /// Puts state_bytes_at back: the convolution state, and the keys and values at their positions. Fails, writing
    /// nothing, if the bytes are not this model's at this context (every check comes before the first write).
    pub fn set_state_bytes_at(&mut self, npos: usize, b: &[u8]) -> Result<()> {
        let (nkv, hd) = (self.h.n_head_kv, self.h.head_dim);
        let word = |i: usize| u32::from_le_bytes(b[4 * i..4 * i + 4].try_into().unwrap()) as usize;
        let conv_len: usize = self.pass.iter().map(|p| p.hist.len()).sum();
        let kv_bytes: usize =
            (0..self.pass.len()).map(|s| 2 * nkv * self.kept_rows(s, npos).len() * self.row_bytes(s)).sum();
        if npos > self.n_ctx as usize
            || b.len() < 8
            || b.len() != 8 + 4 * conv_len + kv_bytes
            || word(0) != npos
            || word(1) != conv_len
        {
            return err("a saved chat of another shape or length");
        }
        let conv: Vec<f32> =
            b[8..8 + 4 * conv_len].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        self.set_conv_state(&conv)?;
        let mut at = 8 + 4 * conv_len;
        for s in 0..self.pass.len() {
            let (r, rb) = (self.kept_rows(s, npos), self.row_bytes(s));
            let p = &mut self.pass[s];
            for which in [false, true] {
                for g in 0..nkv {
                    for q in r.clone() {
                        p.kc.set_row_bytes(g, q, hd, which, &b[at..at + rb]);
                        at += rb;
                    }
                }
            }
        }
        Ok(())
    }

    /// Forgets the sequence: every pass's convolution state back to zeros (keys and values are overwritten as the
    /// positions are read again).
    pub fn reset(&mut self) {
        for p in &mut self.pass {
            p.hist.fill(0.0);
        }
    }

    /// n tokens at positions pos0.. (1 to BLOCK_MAX of them; the convolution state must be the one after position
    /// pos0 - 1, as it is when the sequence is read in order, or put back by set_conv_state): writes the
    /// logits of the last one (or of all n when `all` is set, n x n_vocab) into logits.
    pub fn forward(&mut self, tokens: &[u32], pos0: u32, logits: &mut [f32], all: bool) -> Result<()> {
        let total = self.n_calls();
        self.forward_range(tokens, pos0, None, 0, total, Some((logits, all)))?;
        Ok(())
    }

    /// The layer passes a token makes, in order: the prelude's layers, the looped layers loop_count times, the rest.
    pub fn n_calls(&self) -> usize {
        let h = &self.h;
        h.loop_start + (h.loop_end - h.loop_start) * h.loop_count + (h.n_layer - h.loop_end)
    }

    /// Call c of n_calls: (the pass's state index, its layer, its loop pass or None outside the loop).
    pub fn call(&self, c: usize) -> (usize, usize, Option<usize>) {
        let h = &self.h;
        let span = h.loop_end - h.loop_start;
        if c < h.loop_start {
            return (c, c, None);
        }
        let c2 = c - h.loop_start;
        if c2 < span * h.loop_count {
            let (pass, i) = (c2 / span, c2 % span);
            let l = h.loop_start + i;
            let s = if pass == 0 { l } else { h.n_layer + (pass - 1) * span + i };
            return (s, l, Some(pass));
        }
        let l = h.loop_end + (c2 - span * h.loop_count);
        (l, l, None)
    }

    /// The length of Carry::to_f32 for n tokens stopped before pass `from`: the header, then every vector it holds,
    /// counted by walking the passes as forward_range does (the pipeline worker reads exactly this many).
    pub fn carry_len(&self, from: usize, n: usize) -> usize {
        // a control request (no tokens) carries nothing, not even the header
        if n == 0 {
            return 0;
        }
        let h = &self.h;
        let (mut blocks, mut prelude, mut bank) = (0usize, None::<usize>, None::<usize>);
        for ci in 0..from.min(self.n_calls()) {
            let (_, l, pass) = self.call(ci);
            if let Some(p) = pass
                && l == h.loop_start
            {
                if p == 0 {
                    prelude = Some(blocks);
                } else if let Some(nb0) = prelude {
                    bank = Some(blocks.saturating_sub(nb0 + 1));
                    blocks = nb0;
                }
            }
            if l.is_multiple_of(h.block) {
                blocks += 1;
            }
        }
        let vectors = 1 + blocks + prelude.map_or(0, |pb| 1 + pb) + bank.map_or(0, |bb| bb + 1);
        5 + vectors * n * h.d_model
    }

    /// forward over layer passes from..to (of n_calls): from 0 it starts with the embedding, otherwise from `carry`
    /// (what a run up to `from` returned); at n_calls it ends with the head into `out`. Returns the carry when it stops
    /// short of the end. Two machines split a token's passes this way (pipe.rs) with the same steps in the same order
    /// as one machine, so the same bits.
    pub fn forward_range(
        &mut self,
        tokens: &[u32],
        pos0: u32,
        carry: Option<Carry>,
        from: usize,
        to: usize,
        out: Option<(&mut [f32], bool)>,
    ) -> Result<Option<Carry>> {
        self.forward_range_snaps(tokens, pos0, carry, from, to, out, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_range_snaps(
        &mut self,
        tokens: &[u32],
        pos0: u32,
        carry: Option<Carry>,
        from: usize,
        to: usize,
        out: Option<(&mut [f32], bool)>,
        mut snaps: Option<(&mut [f32], usize)>,
    ) -> Result<Option<Carry>> {
        let h = self.h.clone();
        let n = tokens.len();
        let _w = (n <= 16).then(crate::pool::Width::decode);
        let dm = h.d_model;
        let total = self.n_calls();
        if n == 0 || n > BLOCK_MAX || pos0 as usize + n > self.n_ctx as usize || from > to || to > total {
            return err(format!("a block of 1 to {BLOCK_MAX} tokens inside the context"));
        }
        if pos0 == 0 {
            // a new sequence: the convolution state of the passes this run makes (only those: on a split, the passes
            // before `from` have already read this block)
            for ci in from..to {
                let s = self.call(ci).0;
                self.pass[s].hist.fill(0.0);
            }
        }
        let emb = self.w.need("token_embd.weight")?;
        let (rb, nv) = (emb.row_bytes(), emb.shape().1);
        let mut c = match carry {
            Some(c) if from > 0 => c,
            None if from == 0 => {
                let mut lap = crate::Laps::start(&PROF);
                // the embedding (padded rows in the file), normed
                let mut x = vec![0.0f32; n * dm];
                let mut row = vec![0.0f32; emb.shape().0];
                for (t, &tok) in tokens.iter().enumerate() {
                    if tok as usize >= h.n_vocab {
                        return err("token out of range");
                    }
                    kops::dequantize(emb.t.ty, &emb.data[tok as usize * rb..(tok as usize + 1) * rb], &mut row);
                    rms_norm(&mut x[t * dm..(t + 1) * dm], &row[..dm], &self.tok_norm, h.eps);
                }
                lap.lap(0);
                Carry { x, blocks: Vec::new(), prelude: None, bank: None }
            }
            _ => return err("forward_range: a carry is needed exactly when starting past the first pass"),
        };
        for ci in from..to {
            let (s, l, pass) = self.call(ci);
            if let Some(pass) = pass
                && l == h.loop_start
            {
                if pass == 0 {
                    // every pass over the looped layers starts from here
                    c.prelude = Some((c.x.clone(), c.blocks.clone()));
                } else {
                    // from the second on, with the messages of the one before: its blocks after the first looped one,
                    // and its output
                    let (px, pb) = c.prelude.clone().unwrap();
                    let nb0 = pb.len();
                    c.bank = Some((c.blocks[nb0 + 1..].to_vec(), std::mem::replace(&mut c.x, px)));
                    c.blocks = pb;
                }
            }
            let msg = match (pass, &c.bank, &self.layers[l].looped) {
                (Some(p), Some((b, o)), Some(lp)) if p > 0 => Some(mix(b, o, &lp.msg_query, n, dm)),
                _ => None,
            };
            if let Some((ls, bufs, cap)) = self.dcap.as_mut()
                && let Ok(i) = ls.binary_search(&(ci as u32))
            {
                let b = &mut bufs[i];
                b.extend_from_slice(&c.x[..n * dm]);
                if *cap > 0 && b.len() > *cap * dm {
                    b.drain(..b.len() - *cap * dm);
                }
            }
            let pass_off = s * self.pass[0].hist.len();
            let snap_arg = snaps.as_mut().map(|(buf, stride)| (&mut **buf, *stride, pass_off));
            self.layer(s, l, &mut c.x, &mut c.blocks, msg.as_deref(), pos0, n, snap_arg)?;
        }
        if to < total {
            return Ok(Some(c));
        }
        let want_final_tap = self.dcap.as_ref().is_some_and(|(ls, _, _)| ls.binary_search(&(total as u32)).is_ok());
        if out.is_none() && !want_final_tap {
            return Ok(None);
        }
        // the output: the mix, the norm, the head, the soft cap
        let mut lap = crate::Laps::start(&PROF);
        let all = out.as_ref().is_some_and(|(_, a)| *a);
        let first = if all || want_final_tap { 0 } else { n - 1 };
        let m_all = n - first;
        let mixed = mix(&c.blocks, &c.x, &self.out_query, n, dm);
        let mut xo = vec![0.0f32; m_all * dm];
        for t in first..n {
            rms_norm(
                &mut xo[(t - first) * dm..(t - first + 1) * dm],
                &mixed[t * dm..(t + 1) * dm],
                &self.out_norm,
                h.eps,
            );
        }
        if want_final_tap
            && let Some((ls, bufs, cap)) = self.dcap.as_mut()
            && let Ok(i) = ls.binary_search(&(total as u32))
        {
            let b = &mut bufs[i];
            b.extend_from_slice(&xo[..n * dm]);
            if *cap > 0 && b.len() > *cap * dm {
                b.drain(..b.len() - *cap * dm);
            }
        }
        let Some((logits, all)) = out else {
            lap.lap(0);
            return Ok(None);
        };
        let xo_head = if all { &xo[..] } else { &xo[(m_all - 1) * dm..] };
        let m = if all { n } else { 1 };
        if logits.len() < m * h.n_vocab {
            return err("logits buffer too small");
        }
        let head = self.w.need("output.weight")?;
        let mut full = vec![0.0f32; m * nv];
        apply_group_multi(&mut [(Mat::of(&head), &mut full[..])], quant(xo_head, m, dm).view(), m);
        for t in 0..m {
            for (o, &v) in logits[t * h.n_vocab..(t + 1) * h.n_vocab].iter_mut().zip(&full[t * nv..]) {
                *o = if h.softcap != 0.0 { (v / h.softcap).tanh() * h.softcap } else { v };
            }
        }
        lap.lap(0);
        Ok(None)
    }

    /// Layer pass `s` (on layer `l`'s weights) over the block's streams `x`, with the pass before's messages (n x 4
    /// x d_model: for the query, the keys, the values and the experts) where it is a later pass of a looped layer.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &mut self,
        s: usize,
        l: usize,
        x: &mut Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        msg: Option<&[f32]>,
        pos0: u32,
        n: usize,
        mut snap: Option<(&mut [f32], usize, usize)>,
    ) -> Result<()> {
        let h = &self.h;
        let lw = l as u32;
        let (dm, hd, nh, nkv) = (h.d_model, h.head_dim, h.n_head, h.n_head_kv);
        let (qd, kvd, nr) = (nh * hd, nkv * hd, h.n_rel);
        let swa = h.swa[l];
        let ly = &self.layers[l];
        let st = &mut self.pass[s];
        let mut lap = crate::Laps::start(&PROF);
        // 1. the attention's inputs: the mix of the earlier blocks (one, or one each for the query, the keys and the
        // values), the messages, the norms
        let mut ins: Vec<Vec<f32>> = if ly.attn_query.is_empty() {
            vec![x.clone()]
        } else {
            let mixed = mix(blocks, x, &ly.attn_query, n, dm);
            let nq = ly.attn_query.len() / dm;
            (0..nq)
                .map(|j| {
                    let mut v = vec![0.0f32; n * dm];
                    for t in 0..n {
                        v[t * dm..(t + 1) * dm].copy_from_slice(&mixed[(t * nq + j) * dm..(t * nq + j + 1) * dm]);
                    }
                    v
                })
                .collect()
        };
        if let (Some(m), Some(lp)) = (msg, &ly.looped) {
            // the messages make the three inputs differ
            while ins.len() < 3 {
                ins.push(ins[0].clone());
            }
            for (j, v) in ins.iter_mut().enumerate() {
                control(v, m, 4 * dm, j * dm, &lp.ctrl[j], n, dm, h.rank);
            }
        }
        for (j, v) in ins.iter_mut().enumerate() {
            let wn = &ly.in_norm[if ly.in_norm.len() == 3 { j } else { 0 }];
            let vp = SyncPtr::new(v);
            each(n, &|t| {
                // SAFETY: item t owns token t's row
                let r = unsafe { vp.slice(t * dm, dm) };
                let mut tmp = crate::scratch::buf::<f32>("ink.norm_tmp", dm);
                tmp.copy_from_slice(r);
                rms_norm(r, &tmp, wn, h.eps);
            });
        }
        let qs: Vec<Q8> = ins.iter().map(|v| quant(v, n, dm)).collect();
        lap.lap(1);
        let (qi, ki, vi) = (0, (ins.len() - 1).min(1), ins.len() - 1);
        // 2. the products: queries, relative vectors, sinks and the output's gate from the query's input; keys and
        // values (and their taps on a full-attention layer) from their own
        let t_ = |s: &str| self.w.layer(lw, s);
        let (mut q, mut rel, mut sink, mut gate) =
            (vec![0.0f32; n * qd], vec![0.0f32; n * nh * nr], vec![0.0f32; n * nh], vec![0.0f32; n * qd]);
        let (mut kk, mut vv) = (vec![0.0f32; n * kvd], vec![0.0f32; n * kvd]);
        let (mut ktap, mut vtap) = (vec![0.0f32; n * nkv * 4], vec![0.0f32; n * nkv * 4]);
        {
            let (tq, tr, ts, tg) =
                (t_("attn_q.weight")?, t_("attn_rel.weight")?, t_("attn_sink_proj.weight")?, t_("attn_gate.weight")?);
            // TORC_NPU=1 (npu.rs): a big prompt block's q, gate, k and v products on the NPU, from the f32 inputs (not
            // bit-identical: checked by tolerance); the small ones (relative vectors, sinks, the taps) stay here
            if crate::npu::apply(&mut [(Mat::of(&tq), &mut q[..]), (Mat::of(&tg), &mut gate[..])], &ins[qi], n) {
                apply_group_multi(&mut [(Mat::of(&tr), &mut rel[..]), (Mat::of(&ts), &mut sink[..])], qs[qi].view(), n);
            } else {
                apply_group_multi(
                    &mut [
                        (Mat::of(&tq), &mut q[..]),
                        (Mat::of(&tr), &mut rel[..]),
                        (Mat::of(&ts), &mut sink[..]),
                        (Mat::of(&tg), &mut gate[..]),
                    ],
                    qs[qi].view(),
                    n,
                );
            }
            let (tk, tv) = (t_("attn_k.weight")?, t_("attn_v.weight")?);
            let (npu_k, npu_v) = if ki == vi {
                let both = crate::npu::apply(&mut [(Mat::of(&tk), &mut kk[..]), (Mat::of(&tv), &mut vv[..])], &ins[ki], n);
                if both {
                    (true, true)
                } else {
                    (
                        crate::npu::apply(&mut [(Mat::of(&tk), &mut kk[..])], &ins[ki], n),
                        crate::npu::apply(&mut [(Mat::of(&tv), &mut vv[..])], &ins[vi], n),
                    )
                }
            } else {
                (
                    crate::npu::apply(&mut [(Mat::of(&tk), &mut kk[..])], &ins[ki], n),
                    crate::npu::apply(&mut [(Mat::of(&tv), &mut vv[..])], &ins[vi], n),
                )
            };
            if swa {
                if !npu_k {
                    apply_group_multi(&mut [(Mat::of(&tk), &mut kk[..])], qs[ki].view(), n);
                }
                if !npu_v {
                    apply_group_multi(&mut [(Mat::of(&tv), &mut vv[..])], qs[vi].view(), n);
                }
            } else {
                let (pk, pv) = (t_("attn_k_conv_proj.weight")?, t_("attn_v_conv_proj.weight")?);
                if npu_k {
                    apply_group_multi(&mut [(Mat::of(&pk), &mut ktap[..])], qs[ki].view(), n);
                } else {
                    apply_group_multi(
                        &mut [(Mat::of(&tk), &mut kk[..]), (Mat::of(&pk), &mut ktap[..])],
                        qs[ki].view(),
                        n,
                    );
                }
                if npu_v {
                    apply_group_multi(&mut [(Mat::of(&pv), &mut vtap[..])], qs[vi].view(), n);
                } else {
                    apply_group_multi(
                        &mut [(Mat::of(&tv), &mut vv[..]), (Mat::of(&pv), &mut vtap[..])],
                        qs[vi].view(),
                        n,
                    );
                }
            }
        }
        lap.lap(2);
        let (hk, rest) = st.hist.split_at_mut(3 * kvd);
        let (hv, rest) = rest.split_at_mut(3 * kvd);
        let (ha, hf) = rest.split_at_mut(3 * dm);
        convolve_snap(
            &mut kk,
            n,
            kvd,
            &ly.k_conv,
            (!swa).then_some((&ktap[..], nkv)),
            hk,
            snap.as_mut().map(|(b, st, po)| (&mut **b, *st, *po)),
        );
        convolve_snap(
            &mut vv,
            n,
            kvd,
            &ly.v_conv,
            (!swa).then_some((&vtap[..], nkv)),
            hv,
            snap.as_mut().map(|(b, st, po)| (&mut **b, *st, *po + 3 * kvd)),
        );
        // the clips and norms, the keys and values into the cache
        {
            let (qp, rp) = (SyncPtr::new(&mut q), SyncPtr::new(&mut rel));
            let (kp, vp) = (SyncPtr::new(&mut kk), SyncPtr::new(&mut vv));
            each(n, &|t| {
                let pos = pos0 as usize + t;
                // the full-attention layers' queries grow slowly with the position
                let tau = if swa { 1.0 } else { 1.0 + h.log_alpha * ((pos + 1) as f32 / h.log_floor).max(1.0).ln() };
                // SAFETY: item t owns token t's rows and its position's rows of the cache
                let (qt, rt) = unsafe { (qp.slice(t * qd, qd), rp.slice(t * nh * nr, nh * nr)) };
                // SAFETY: as above, token t's rows of k and v
                let (kt, vt) = unsafe { (kp.slice(t * kvd, kvd), vp.slice(t * kvd, kvd)) };
                for hh in 0..nh {
                    let qh = &mut qt[hh * hd..(hh + 1) * hd];
                    clip(qh, Some(&ly.q_clip[hh * hd..(hh + 1) * hd]), h.qk_clip);
                    let rh = &mut rt[hh * nr..(hh + 1) * nr];
                    clip(rh, Some(&ly.rel_clip[hh * nr..(hh + 1) * nr]), h.rel_clip);
                    for v in qh.iter_mut().chain(rh.iter_mut()) {
                        *v *= tau;
                    }
                }
                for g in 0..nkv {
                    clip(&mut kt[g * hd..(g + 1) * hd], None, h.qk_clip);
                    let vh = &mut vt[g * hd..(g + 1) * hd];
                    let mut tmp = crate::scratch::buf::<f32>("ink.vnorm_tmp", hd);
                    tmp.copy_from_slice(vh);
                    rms(vh, &tmp, h.eps);
                }
            });
        }
        // then into the cache, in its format (TORC_KV; int8 by default)
        for t in 0..n {
            for g in 0..nkv {
                let r = t * kvd + g * hd..t * kvd + (g + 1) * hd;
                st.kc.put_row(g, pos0 as usize + t, hd, &kk[r.clone()], &vv[r]);
            }
        }
        lap.lap(3);
        // 3. attention: each head's scores over the keys it sees, plus the bias by distance less the query's sink
        // logit, softmaxed with the sink's zero beside them
        let mut att = vec![0.0f32; n * qd];
        {
            // the shared engine (fattn.rs) with Inkling's bias by distance and per-token sink (Extras), on the pass's
            // cache (TORC_KV: f32, 16 or 8; int8 by default); then the output's gate
            let kc = &st.kc;
            let (scale, win) = (1.0 / (hd as f32).sqrt(), if swa { h.window } else { 0 });
            let f = crate::fattn::Fattn::new(nh, nkv, hd, Some(scale), win);
            // tokens a..b's extras (their rows of the relative vectors and sinks)
            let ex = |a: usize, b: usize| crate::fattn::Extras {
                rel: &rel[a * nh * nr..b * nh * nr],
                relb: &ly.rel_bias,
                nr,
                ext: h.extent,
                sink: &sink[a * nh..b * nh],
            };
            // TORC_GPU_ATTN=1: the card takes the block's first tokens, reading this cache, the shared engine the rest;
            // from the first block on (Inkling's short prompts gain from the card too, unlike the shared default)
            #[cfg(feature = "gpu")]
            let on_gpu = match st.card {
                true => {
                    let ink = crate::gpu::InkExtras { rel: &rel, relb: &ly.rel_bias, snq: &sink };
                    crate::gpu::run_block_ink(
                        kc,
                        (nh, nkv, hd, scale, win),
                        &ink,
                        0,
                        &q,
                        qd,
                        n,
                        pos0 as usize,
                        &mut att,
                        &mut |a, b, o: &mut [f32]| {
                            f.run_block_ex(kc, &q[a * qd..], qd, b - a, pos0 + a as u32, o, None, Some(&ex(a, b)))
                        },
                    )
                }
                false => None,
            };
            #[cfg(not(feature = "gpu"))]
            let on_gpu: Option<usize> = None;
            match on_gpu {
                Some(hi) => st.kc.gpu_lo = hi,
                None => f.run_block_ex(kc, &q, qd, n, pos0, &mut att, None, Some(&ex(0, n))),
            }
            let gp = SyncPtr::new(&mut att);
            each(n, &|t| {
                // SAFETY: item t owns token t's row of att
                let o = unsafe { gp.slice(t * qd, qd) };
                for (a, g) in o.iter_mut().zip(&gate[t * qd..(t + 1) * qd]) {
                    *a *= crate::act::sigmoid(*g);
                }
            });
        }
        lap.lap(4);
        let mut out = vec![0.0f32; n * dm];
        {
            let two = t_("attn_output.weight")?;
            if !crate::npu::apply(&mut [(Mat::of(&two), &mut out[..])], &att, n) {
                apply_group_multi(&mut [(Mat::of(&two), &mut out[..])], quant(&att, n, qd).view(), n);
            }
        }
        convolve_snap(
            &mut out,
            n,
            dm,
            &ly.attn_conv,
            None,
            ha,
            snap.as_mut().map(|(b, st, po)| (&mut **b, *st, *po + 6 * kvd)),
        );
        // a block's first layer starts a new stream; the one it leaves joins the blocks
        if l.is_multiple_of(h.block) {
            blocks.push(std::mem::replace(x, out));
        } else {
            for (a, b) in x.iter_mut().zip(&out) {
                *a += b;
            }
        }
        lap.lap(5);
        // 4. the routed experts, on the mix of the blocks (with the pass before's message), normed
        let mut xn = mix(blocks, x, &ly.ffn_query, n, dm);
        if let (Some(m), Some(lp)) = (msg, &ly.looped) {
            control(&mut xn, m, 4 * dm, 3 * dm, &lp.ctrl[3], n, dm, h.rank);
        }
        {
            let vp = SyncPtr::new(&mut xn);
            each(n, &|t| {
                // SAFETY: item t owns token t's row
                let r = unsafe { vp.slice(t * dm, dm) };
                let mut tmp = crate::scratch::buf::<f32>("ink.norm_tmp", dm);
                tmp.copy_from_slice(r);
                rms_norm(r, &tmp, &ly.ffn_norm, h.eps);
            });
        }
        // the router: sigmoid scores, the top n_used by score plus bias (an equal one goes to the lower id), weighted
        // by the scores alone over their sum, times the scale
        let mut choice: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        {
            let ne = h.n_expert;
            if n > 1 {
                let mut score = vec![0.0f32; n * ne];
                sgemm_nt_f32(&xn, dm, &ly.router, dm, &mut score, ne, n, ne, dm);
                let cp = SyncPtr::new(&mut choice);
                let score_ref = &score;
                each(n, &|t| {
                    let row = &score_ref[t * ne..(t + 1) * ne];
                    let mut lg: Vec<(usize, f32, f32)> = (0..ne)
                        .map(|e| {
                            let p = crate::act::sigmoid(row[e]);
                            (e, p + ly.pick_bias[e], p)
                        })
                        .collect();
                    let k = h.n_used.min(ne);
                    let cmp = |a: &(usize, f32, f32), b: &(usize, f32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
                    if k < ne && k > 0 {
                        lg.select_nth_unstable_by(k - 1, cmp);
                        lg.truncate(k);
                    }
                    lg.sort_by(cmp);
                    let sum: f32 = lg.iter().map(|c| c.2).sum::<f32>() + 1e-20;
                    // SAFETY: item t owns choice[t]
                    unsafe { cp.slice(t, 1)[0] = lg.iter().map(|&(e, _, p)| (e, p / sum * h.w_scale)).collect() };
                });
            } else {
                let mut score = vec![0.0f32; ne];
                {
                    let sp = SyncPtr::new(&mut score);
                    let per = ne.div_ceil(CTRL_SPLIT);
                    let xt = &xn[..dm];
                    each(CTRL_SPLIT, &|s| {
                        let (e0, e1) = ((s * per).min(ne), ((s + 1) * per).min(ne));
                        // SAFETY: item s owns experts e0..e1
                        let st = unsafe { sp.slice(e0, e1 - e0) };
                        let mut j = 0;
                        #[cfg(target_arch = "aarch64")]
                        while j + 4 <= st.len() {
                            let e = e0 + j;
                            let ds = unsafe {
                                dot_f32_1x4_neon(
                                    xt.as_ptr(),
                                    ly.router.as_ptr().add(e * dm),
                                    ly.router.as_ptr().add((e + 1) * dm),
                                    ly.router.as_ptr().add((e + 2) * dm),
                                    ly.router.as_ptr().add((e + 3) * dm),
                                    dm,
                                )
                            };
                            for k in 0..4 {
                                st[j + k] = crate::act::sigmoid(ds[k]);
                            }
                            j += 4;
                        }
                        while j < st.len() {
                            let e = e0 + j;
                            let d = dot_f32_fast(&ly.router[e * dm..(e + 1) * dm], xt);
                            st[j] = crate::act::sigmoid(d);
                            j += 1;
                        }
                    });
                }
                let mut lg: Vec<(usize, f32, f32)> = (0..ne)
                    .map(|e| {
                        let p = score[e];
                        (e, p + ly.pick_bias[e], p)
                    })
                    .collect();
                lg.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                lg.truncate(h.n_used);
                let sum: f32 = lg.iter().map(|c| c.2).sum::<f32>() + 1e-20;
                choice[0] = lg.iter().map(|&(e, _, p)| (e, p / sum * h.w_scale)).collect();
            }
        }
        crate::npu::record(lw, &choice);
        lap.lap(6);
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); h.n_expert];
        for (t, c) in choice.iter().enumerate() {
            for &(e, _) in c {
                users[e].push(t);
            }
        }
        let mut moe = vec![0.0f32; n * dm];
        let mut picks: Vec<(u8, u32, f32)> = if n > 1 { vec![(0, 0, 0.0); n * h.n_used] } else { Vec::new() };
        let mut dall: Vec<f32> = Vec::new();
        let (ff, ffp) = (h.d_ff, h.d_ff_pad);
        if n == 1 {
            // one token: FITQ2 uses the same direct FP32 expert wave as verify (no Q8 round-trip, matches n > 1 parity)
            let ids: Vec<u32> = choice[0].iter().map(|c| c.0 as u32).collect();
            let packs = self.w.experts_of(lw, ly.group, &ids)?;
            let k = ids.len();
            if packs.iter().all(|(_, pack)| {
                pack.gate.ty == kernels::TY_FITQ2
                    && pack.up.ty == kernels::TY_FITQ2
                    && pack.down.ty == kernels::TY_FITQ2
            }) {
                let mut jobs = Vec::with_capacity(k);
                for (i, &(pk, pack)) in packs.iter().enumerate() {
                    jobs.push(crate::moe::EJob {
                        mats: crate::moe::mats_of(pk, pack),
                        toks: vec![0],
                        g0: i,
                    });
                }
                let mut y = vec![0.0f32; k * dm];
                let (beta, lb) = (h.situ_beta, h.situ_lb);
                let situ = |gate: &[f32], up: &[f32], h_out: &mut [f32]| {
                    crate::act::situ_row(beta, lb, gate, up, h_out);
                };
                crate::moe::run_ejobs_fitq2_f32(situ, &jobs, &xn, dm, &mut y);
                for (i, &(_, wgt)) in choice[0].iter().enumerate() {
                    kops::axpy_f32(&mut moe, wgt, &y[i * dm..(i + 1) * dm]);
                }
            } else {
                fn piece<'a>(pk: &'a [u8], p: &format::Piece) -> Mat<'a> {
                    Mat {
                        ty: p.ty,
                        rows: p.rows as usize,
                        cols: p.cols as usize,
                        data: &pk[p.at as usize..][..p.bytes as usize],
                    }
                }
                let xq = quant(&xn, 1, dm);
                let mut gu = vec![0.0f32; 2 * k * ffp];
                {
                    let mut jobs: Vec<(Mat, &mut [f32])> = Vec::with_capacity(2 * k);
                    for (i, part) in gu.chunks_mut(ffp).enumerate() {
                        let (pk, pack) = packs[i / 2];
                        let mut m = piece(pk, if i % 2 == 0 { &pack.gate } else { &pack.up });
                        if m.ty != kernels::TY_FITQ2 {
                            // only the expert's ff real rows: the converter pads gate and up to ffp rows of zeros, whose
                            // outputs SITU never reads (each real row is the same dot product, so the same bits)
                            let rb = m.data.len() / m.rows;
                            m.data = &m.data[..ff * rb];
                            m.rows = ff;
                        }
                        jobs.push((m, part));
                    }
                    crate::moe::apply_group(&mut jobs, xq.view());
                }
                let mut y = vec![0.0f32; k * dm];
                {
                    let yp = SyncPtr::new(&mut y);
                    let (gu, packs) = (&gu, &packs);
                    let (beta, lb) = (h.situ_beta, h.situ_lb);
                    each(k, &|i| {
                        let (g, u) =
                            (&gu[2 * i * ffp..(2 * i + 1) * ffp], &gu[(2 * i + 1) * ffp..(2 * i + 2) * ffp]);
                        let mut row = vec![0.0f32; ffp];
                        crate::act::situ_row(beta, lb, &g[..ff], &u[..ff], &mut row[..ff]);
                        let mut hq = Q8::new(ffp / QK);
                        kops::q8k_quantize(&row, hq.view_mut());
                        let (pk, pack) = packs[i];
                        let d = piece(pk, &pack.down);
                        // SAFETY: item i owns expert i's row of y
                        let ys = unsafe { yp.slice(i * dm, dm) };
                        if d.ty == kernels::TY_FITQ2 {
                            crate::moe::fitq2_dot_rows(&d, hq.view(), ys);
                        } else {
                            crate::moe::dot_rows(d.ty, d.data, d.data.len() / d.rows, hq.view(), ys);
                        }
                    });
                }
                for (i, &(_, wgt)) in choice[0].iter().enumerate() {
                    kops::axpy_f32(&mut moe, wgt, &y[i * dm..(i + 1) * dm]);
                }
            }
        }
        // the layer's hot experts with enough tokens go to the NPU (its graph, SITU in f32), started before the CPU
        // takes the rest and collected after (TORC_NPU_HOT_MIN tokens at least; rows padded to 32s, at least 64)
        let hot = if n > 1 && SITU_NPU.load(std::sync::atomic::Ordering::Relaxed) {
            crate::npu::hot(lw, n)
        } else {
            Vec::new()
        };
        let hot_min: usize = crate::switches::num("TORC_NPU_HOT_MIN").unwrap_or(1);
        // (expert, NPU ids, first staging row, rows)
        let mut on_npu: Vec<(usize, [i32; 3], usize, usize)> = Vec::new();
        let mut hot_rows = 0;
        for &(e, ids) in hot.iter().filter(|h| users[h.0].len() >= hot_min).take(64) {
            let pad = users[e].len().div_ceil(32).max(2) * 32;
            on_npu.push((e, ids, hot_rows, pad));
            hot_rows += pad;
        }
        let mut hot_x = vec![0.0f32; hot_rows * dm];
        let mut hot_y = vec![0.0f32; hot_rows * dm];
        for &(e, _, r0, _) in &on_npu {
            for (r, &t) in users[e].iter().enumerate() {
                hot_x[(r0 + r) * dm..(r0 + r + 1) * dm].copy_from_slice(&xn[t * dm..(t + 1) * dm]);
            }
        }
        let groups: Vec<crate::npu::Ffn> = on_npu
            .iter()
            .map(|&(_, ids, r0, pad)| crate::npu::Ffn {
                ids,
                x: hot_x[r0 * dm..].as_ptr(),
                n: pad,
                y: hot_y[r0 * dm..].as_mut_ptr(),
            })
            .collect();
        // finished below, or by its drop when an expert cannot be read before that.
        // SAFETY: hot_x holds every group's rows (they are copied in) and hot_y their outputs, untouched until then;
        // both were made before it, so they outlive it
        let started = if groups.is_empty() { None } else { unsafe { crate::npu::start_ffns(&groups, dm) } };
        let mut skip = vec![false; h.n_expert];
        if started.is_some() {
            for &(e, ..) in &on_npu {
                skip[e] = true;
            }
        }
        // a block's experts (those not on the NPU) as one wave, as the shared MoE layer runs them (moe::run_ejobs):
        // every expert's gate and up chunks in one sweep of the pool, then every token's SITU, then every down chunk,
        // instead of an expert at a time with three fork-joins each. The same products and the same SITU, so the same
        // bits.
        if n > 1 {
            let ids: Vec<u32> =
                (0..h.n_expert).filter(|&e| !users[e].is_empty() && !skip[e]).map(|e| e as u32).collect();
            if !ids.is_empty() {
                let packs = self.w.experts_of(lw, ly.group, &ids)?;
                let mut jobs = Vec::with_capacity(ids.len());
                let mut g0 = 0;
                for (i, &e) in ids.iter().enumerate() {
                    let (pk, pack) = packs[i];
                    let toks = users[e as usize].clone();
                    let k = toks.len();
                    jobs.push(crate::moe::EJob { mats: crate::moe::mats_of(pk, pack), toks, g0 });
                    g0 += k;
                }
                dall.resize(g0 * dm, 0.0);
                let (beta, lb) = (h.situ_beta, h.situ_lb);
                let situ = |gate: &[f32], up: &[f32], h: &mut [f32]| {
                    crate::act::situ_row(beta, lb, gate, up, h);
                };
                if jobs.iter().all(|j| j.mats.iter().all(|m| m.ty == kernels::TY_FITQ2)) {
                    crate::moe::run_ejobs_fitq2_f32(situ, &jobs, &xn, dm, &mut dall);
                } else {
                    let xq = quant(&xn, n, dm);
                    crate::moe::run_ejobs_with(false, situ, &jobs, xq.view(), dm / QK, dm, &mut dall);
                }
                for (j, &e) in jobs.iter().zip(&ids) {
                    let e = e as usize;
                    for (i, &t) in j.toks.iter().enumerate() {
                        if let Some((rank, &(_, wgt))) = choice[t].iter().enumerate().find(|(_, c)| c.0 == e) {
                            picks[t * h.n_used + rank] = (1, (j.g0 + i) as u32, wgt);
                        }
                    }
                }
            }
        }
        if let Some(graph) = started {
            if graph.finish() {
                for &(e, _, r0, _) in &on_npu {
                    for (r, &t) in users[e].iter().enumerate() {
                        if let Some((rank, &(_, wgt))) = choice[t].iter().enumerate().find(|(_, c)| c.0 == e) {
                            picks[t * h.n_used + rank] = (2, (r0 + r) as u32, wgt);
                        }
                    }
                }
            } else {
                return err(format!("npu: the hot experts' graph failed; this pass fails{}", crate::npu::after_fail()));
            }
        }
        lap.lap(7);
        if n > 1 {
            let nu = h.n_used;
            let mp = SyncPtr::new(&mut moe);
            let (picks, dall, hot_y) = (&picks, &dall, &hot_y);
            each(n, &|t| {
                // SAFETY: item t owns token t's row of moe.
                let dst = unsafe { mp.slice(t * dm, dm) };
                for rank in 0..nu {
                    let (src, row, wgt) = picks[t * nu + rank];
                    let ri = row as usize;
                    if src == 1 {
                        kops::axpy_f32(dst, wgt, &dall[ri * dm..(ri + 1) * dm]);
                    } else if src == 2 {
                        kops::axpy_f32(dst, wgt, &hot_y[ri * dm..(ri + 1) * dm]);
                    }
                }
            });
        }
        convolve_snap(
            &mut moe,
            n,
            dm,
            &ly.ffn_conv,
            None,
            hf,
            snap.as_mut().map(|(b, st, po)| (&mut **b, *st, *po + 6 * kvd + 3 * dm)),
        );
        for (a, b) in x.iter_mut().zip(&moe) {
            *a += b;
        }
        lap.lap(8);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sgemm_nt_f32_matches_scalar() {
        let _g = crate::pool::one_caller();
        for &(m, n, k) in &[(35usize, 67usize, 131usize), (16, 64, 4608), (16, 128, 2304)] {
            let mut s = 0x1234_5678_9abc_def0u64 ^ ((m * 13 + n * 7 + k) as u64);
            let mut next = || {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s & 0xffff) as f32 / 32768.0 - 1.0) * 0.25
            };
            let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let mut got = vec![0.0f32; m * n];
            sgemm_nt_f32(&a, k, &b, k, &mut got, n, m, n, k);
            let mut max_err = 0.0f32;
            for i in 0..m {
                for j in 0..n {
                    let mut ref_v = 0.0f64;
                    for p in 0..k {
                        ref_v += a[i * k + p] as f64 * b[j * k + p] as f64;
                    }
                    let err = (got[i * n + j] as f64 - ref_v).abs() as f32;
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
            assert!(max_err < 1e-4, "shape {m}x{n}x{k}: max_err={max_err}");
        }
    }

    #[test]
    fn sgemm_nt_f32_bit_exact_across_m() {
        let _g = crate::pool::one_caller();
        for &(n, k) in &[(64usize, 64usize), (67, 131), (256, 2304)] {
            for &m in &[1usize, 2, 3, 4, 5, 6, 9, 17] {
                let mut s = 0xdead_beef_cafe_babeu64 ^ ((m * 31 + n * 17 + k) as u64);
                let mut next = || {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s & 0xffff) as f32 / 32768.0 - 1.0) * 0.25
                };
                let a: Vec<f32> = (0..m * k).map(|_| next()).collect();
                let b: Vec<f32> = (0..n * k).map(|_| next()).collect();
                let mut got = vec![0.0f32; m * n];
                sgemm_nt_f32(&a, k, &b, k, &mut got, n, m, n, k);
                for i in 0..m {
                    for j in 0..n {
                        let ref_v = dot_f32_fast(&a[i * k..(i + 1) * k], &b[j * k..(j + 1) * k]);
                        #[cfg(target_arch = "aarch64")]
                        assert_eq!(
                            got[i * n + j].to_bits(),
                            ref_v.to_bits(),
                            "shape {m}x{n}x{k} ({i},{j}): got={} ref={ref_v}",
                            got[i * n + j]
                        );
                        #[cfg(not(target_arch = "aarch64"))]
                        assert!(
                            (got[i * n + j] - ref_v).abs() < 1e-6,
                            "shape {m}x{n}x{k} ({i},{j}): got={} ref={ref_v}",
                            got[i * n + j]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn convolve_snap_matches_sequential() {
        let _g = crate::pool::one_caller();
        let (n, c, heads) = (6usize, 256usize, 8usize);
        let taps: Vec<f32> = (0..c * 4).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let dyn_taps: Vec<f32> = (0..n * heads * 4).map(|i| ((i % 17) as f32 - 8.0) * 0.04).collect();
        let x0: Vec<f32> = (0..n * c).map(|i| ((i % 29) as f32 - 14.0) * 0.03).collect();
        for with_dyn in [false, true] {
            let mut x_block = x0.clone();
            let mut h_block = vec![0.1f32; 3 * c];
            let mut snaps = vec![0.0f32; n * 3 * c];
            let dyn_arg = with_dyn.then_some((&dyn_taps[..], heads));
            convolve_snap(&mut x_block, n, c, &taps, dyn_arg, &mut h_block, Some((&mut snaps, 3 * c, 0)));
            let mut h_seq = vec![0.1f32; 3 * c];
            for t in 0..n {
                let mut row = x0[t * c..(t + 1) * c].to_vec();
                let d_row = with_dyn.then_some((&dyn_taps[t * heads * 4..(t + 1) * heads * 4], heads));
                convolve_snap(&mut row, 1, c, &taps, d_row, &mut h_seq, None);
                assert!(
                    row.iter().zip(&x_block[t * c..(t + 1) * c]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "output bit mismatch with_dyn={with_dyn} at t={t}"
                );
                assert!(
                    h_seq.iter().zip(&snaps[t * 3 * c..(t + 1) * 3 * c]).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "snap bit mismatch with_dyn={with_dyn} at t={t}"
                );
            }
        }
    }
}
