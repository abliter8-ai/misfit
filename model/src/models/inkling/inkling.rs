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
    router_q8: Option<OwnedMat>,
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

/// Owned byte buffer for load-time unpacked dense or routed-expert weights (`Mat` view borrows from here).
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

/// Optional load-time unpacked dense attention matrices (`TORC_INK_DENSE_CACHE=q4_k|q5_k|q6_k`).
#[derive(Default)]
struct InkDenseCache {
    q: Option<OwnedMat>,
    k: Option<OwnedMat>,
    v: Option<OwnedMat>,
    gate: Option<OwnedMat>,
    out: Option<OwnedMat>,
}

/// Optional load-time unpacked routed expert triple (`TORC_INK_EXP_CACHE=q4_k|q5_k|q6_k`).
/// `gate`/`up` are `d_ff x d_model`; `down` is zero-padded along columns to `d_model x d_ff_pad`.
struct InkExpTriple {
    gate: OwnedMat,
    up: OwnedMat,
    down: OwnedMat,
}

const INK_EXP_MIXED: u32 = 99;

fn parse_ink_cache_ty(key: &str, default_ty: u32) -> Option<u32> {
    match crate::switches::get(key).as_deref() {
        Some("mixed") | Some("mix") | Some("code") => Some(INK_EXP_MIXED),
        Some("q2_k") | Some("q2k") | Some("Q2_K") => Some(10),
        Some("q3_k") | Some("q3k") | Some("Q3_K") => Some(11),
        Some("q4_k") | Some("q4k") | Some("Q4_K") => Some(12),
        Some("q5_k") | Some("q5k") | Some("Q5_K") => Some(13),
        Some("q6_k") | Some("q6k") | Some("Q6_K") => Some(14),
        Some("1") | Some("on") | Some("true") => Some(default_ty),
        _ => None,
    }
}

/// Code-matched KLAY target type for a single FITQ2 matrix:
/// `<= 2.5 bpw` (`fq1p5`/`fq2`/`fq2p5`) -> `Q2_K` (10), `3.0-3.5 bpw` (`fq3`/`fq3p5`) -> `Q3_K` (11),
/// `>= 4.0 bpw` (`fq4`+, incl. down projections) -> `Q4_K` (12).
fn pick_mixed_klay_ty(m: &Mat<'_>) -> u32 {
    if let Some(v) = kernels::fitq2::Fitq2View::parse(m.data)
        && let Some(idx) = kernels::fitq2::code_index(v.code_id)
    {
        let k_x4 = kernels::fitq2::CODE_TABLE[idx].k_x4;
        if k_x4 <= 10 {
            return 10;
        } else if k_x4 <= 14 {
            return 11;
        }
    }
    12
}

fn slice_ggml_cols_local(ty: u32, data: &[u8], rows: usize, cols_full: usize, c0: usize, c1: usize) -> Option<Vec<u8>> {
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

fn slice_row_owned(t: &crate::weights::TensorRef<'_>, r0: usize, r1: usize) -> Result<OwnedMat> {
    if t.t.ty == kernels::TY_FITQ2 {
        let data = kernels::fitq2::slice_fitq2_rows(t.data, r0, r1, None)
            .ok_or_else(|| format::Error(format!("inkling tp: failed row slice {} [{r0}..{r1}]", t.t.name)))?;
        Ok(OwnedMat { ty: kernels::TY_FITQ2, rows: r1 - r0, cols: t.shape().0, data })
    } else {
        let rb = t.row_bytes();
        if r0 > r1 || r1 * rb > t.data.len() {
            return err(format!("inkling tp: bad ggml row slice {} [{r0}..{r1}]", t.t.name));
        }
        Ok(OwnedMat { ty: t.t.ty, rows: r1 - r0, cols: t.shape().0, data: t.data[r0 * rb..r1 * rb].to_vec() })
    }
}

fn slice_col_owned(t: &crate::weights::TensorRef<'_>, c0: usize, c1: usize) -> Result<OwnedMat> {
    if t.t.ty == kernels::TY_FITQ2 {
        let data = kernels::fitq2::slice_fitq2_cols(t.data, c0, c1)
            .ok_or_else(|| format::Error(format!("inkling tp: failed col slice {} [{c0}..{c1}]", t.t.name)))?;
        Ok(OwnedMat { ty: kernels::TY_FITQ2, rows: t.shape().1, cols: c1 - c0, data })
    } else {
        let data = slice_ggml_cols_local(t.t.ty, t.data, t.shape().1, t.shape().0, c0, c1)
            .ok_or_else(|| format::Error(format!("inkling tp: failed ggml col slice {} [{c0}..{c1}]", t.t.name)))?;
        Ok(OwnedMat { ty: t.t.ty, rows: t.shape().1, cols: c1 - c0, data })
    }
}

struct InkTpDense {
    q: OwnedMat,
    k: OwnedMat,
    v: OwnedMat,
    gate: OwnedMat,
    out: OwnedMat,
    rel: OwnedMat,
    sink: OwnedMat,
    ktap: Option<OwnedMat>,
    vtap: Option<OwnedMat>,
}

struct InkTpState {
    comm: crate::tp::TpComm,
    rank: usize,
    world: usize,
    dense: Vec<InkTpDense>,
    head_half: OwnedMat,
    nv_full: usize,
    nv_half: usize,
    marks: Vec<Option<Vec<f32>>>,
    verify_snaps: Vec<f32>,
}

enum HeadMode<'a> {
    None,
    FullLogits(&'a mut [f32], bool),
    Argmax(&'a mut Vec<u32>, bool),
}

fn alloc_pass(
    h: &InkHp,
    nkv: usize,
    n_ctx: u32,
    kvf: crate::attn::KvFmt,
    ring: Option<usize>,
    card: bool,
) -> Vec<Pass> {
    let (dm, kvd) = (h.d_model, nkv * h.head_dim);
    let span = h.loop_end - h.loop_start;
    (0..h.n_pass)
        .map(|s| {
            let l = if s < h.n_layer { s } else { h.loop_start + (s - h.n_layer) % span };
            let cap = match ring {
                Some(c) if h.swa[l] => c,
                _ => n_ctx as usize,
            };
            let mut kc = crate::attn::KvCache::with_fmt(nkv, h.head_dim, cap, kvf);
            kc.ring = cap < n_ctx as usize;
            // Only full-attention passes use the Adreno GPU tier; SWA passes keep their compact ring buffer.
            Pass { hist: vec![0.0; 3 * (2 * kvd + 2 * dm)], card: card && !h.swa[l] && !kc.ring, kc }
        })
        .collect()
}

fn ink_ring(h: &InkHp, n_ctx: u32) -> Option<usize> {
    (!crate::switches::is("TORC_INK_RING", "0"))
        .then_some((h.window + BLOCK_MAX + RING_SLACK).next_multiple_of(256))
        .filter(|&c| c < n_ctx as usize)
}

pub struct Ink {
    pub h: InkHp,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_graph: Option<kernels::metal::MetalInkGraph>,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_graph_tried: bool,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_state_dirty_cpu: bool,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_conv_dirty_cpu: bool,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_kv_dirty_lo: usize,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_kv_dirty_hi: usize,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_state_dirty_gpu: bool,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_gpu_kv_lo: usize,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_gpu_kv_hi: usize,
    #[cfg(all(target_os = "macos", feature = "metal"))]
    metal_max_pos_written: usize,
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
    /// optional unpacked dense attention weights (`TORC_INK_DENSE_CACHE`)
    dense_cache: Vec<InkDenseCache>,
    /// optional unpacked routed experts `[layer][expert]` (`TORC_INK_EXP_CACHE`; `None` for peer experts in TP=2)
    exp_cache: Vec<Vec<Option<InkExpTriple>>>,
    /// local attention head counts (equal to `h.n_head` / `h.n_head_kv` on single-box, halved in TP=2)
    nh_local: usize,
    nkv_local: usize,
    /// optional 2-rank Tensor Parallelism state (`TORC_TP_WORLD=2`)
    tp: Option<InkTpState>,
    /// KV cache format and GPU-tier eligibility saved for `ensure_slots`
    kvf: crate::attn::KvFmt,
    card_enabled: bool,
    /// Independent per-slot KV+conv states for continuous multi-slot batching (`ensure_slots` / `forward_batch_slots`).
    slot_pass: Vec<Vec<Pass>>,
    slot_ctx: u32,
    /// Optional exact 2-stage vocabulary head (`TORC_LM_HEAD_2S=<rank>`) for single-box greedy argmax.
    head_2s: Option<crate::models::nemochonk::nemochonk::LmHead2S>,
    /// Optional opt-in Subspace-Deflated Split-RaBitQ head (`MISFIT_LM_HEAD_RABITQ=1`).
    rabitq_head: Option<crate::rabitq_head::RabitqHead>,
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
    if n < 2 {
        (0..n).for_each(f);
    } else if n <= 16 {
        crate::pool::par_for_token(n, f);
    } else {
        crate::pool::par_for(n, f);
    }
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

/// Parallel `C[m, n] = A[m, k] @ B[n, k]^T` split over 16-row token tiles (or over output columns when `m == 1`
/// and `n >= 32`, keeping Inkling's 48-pass `128 × 2304` decode router across all 8 cores).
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
    if m == 1 && n >= 32 {
        const NT: usize = 16;
        let cp = SyncPtr::new(c);
        crate::pool::par_for_token(n.div_ceil(NT), &|ti| {
            let j0 = ti * NT;
            let cols = (j0 + NT).min(n) - j0;
            // SAFETY: each tile owns disjoint columns `j0..j0+cols` of row 0 of `c`.
            let ct = unsafe { cp.slice(j0, cols) };
            sgemm_nt_tile(a, lda, &b[j0 * ldb..], ldb, ct, cols, 1, cols, k);
        });
        return;
    }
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

/// Single-pass sum-of-squares (f64) + dot products against 1 or 3 query vectors without materializing `st`.
#[inline]
fn sq_and_dots_1(row: &[f32], q0: &[f32]) -> (f64, f32) {
    debug_assert_eq!(row.len(), q0.len());
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let n = row.len();
        unsafe {
            let (rp, qp0) = (row.as_ptr(), q0.as_ptr());
            let mut sq0 = vdupq_n_f64(0.0);
            let mut sq1 = vdupq_n_f64(0.0);
            let mut d0 = vdupq_n_f32(0.0);
            let mut p = 0;
            while p + 4 <= n {
                let rv = vld1q_f32(rp.add(p));
                let lo = vcvt_f64_f32(vget_low_f32(rv));
                let hi = vcvt_high_f64_f32(rv);
                sq0 = vfmaq_f64(sq0, lo, lo);
                sq1 = vfmaq_f64(sq1, hi, hi);
                d0 = vfmaq_f32(d0, rv, vld1q_f32(qp0.add(p)));
                p += 4;
            }
            let mut ss = vaddvq_f64(vaddq_f64(sq0, sq1));
            let r0 = vpaddq_f32(vpaddq_f32(d0, d0), vpaddq_f32(d0, d0));
            let mut s0 = vgetq_lane_f32::<0>(r0);
            while p < n {
                let v = *rp.add(p);
                ss += (v as f64) * (v as f64);
                s0 = v.mul_add(*qp0.add(p), s0);
                p += 1;
            }
            return (ss, s0);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut ss = 0.0f64;
        let mut s0 = 0.0f32;
        for (&v, &q) in row.iter().zip(q0) {
            ss += v as f64 * v as f64;
            s0 = v.mul_add(q, s0);
        }
        (ss, s0)
    }
}

#[inline]
fn sq_and_dots_3(row: &[f32], q0: &[f32], q1: &[f32], q2: &[f32]) -> (f64, [f32; 3]) {
    debug_assert_eq!(row.len(), q0.len());
    debug_assert_eq!(row.len(), q1.len());
    debug_assert_eq!(row.len(), q2.len());
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        let n = row.len();
        unsafe {
            let (rp, qp0, qp1, qp2) = (row.as_ptr(), q0.as_ptr(), q1.as_ptr(), q2.as_ptr());
            let mut sq0 = vdupq_n_f64(0.0);
            let mut sq1 = vdupq_n_f64(0.0);
            let mut d0 = vdupq_n_f32(0.0);
            let mut d1 = vdupq_n_f32(0.0);
            let mut d2 = vdupq_n_f32(0.0);
            let mut p = 0;
            while p + 4 <= n {
                let rv = vld1q_f32(rp.add(p));
                let lo = vcvt_f64_f32(vget_low_f32(rv));
                let hi = vcvt_high_f64_f32(rv);
                sq0 = vfmaq_f64(sq0, lo, lo);
                sq1 = vfmaq_f64(sq1, hi, hi);
                d0 = vfmaq_f32(d0, rv, vld1q_f32(qp0.add(p)));
                d1 = vfmaq_f32(d1, rv, vld1q_f32(qp1.add(p)));
                d2 = vfmaq_f32(d2, rv, vld1q_f32(qp2.add(p)));
                p += 4;
            }
            let mut ss = vaddvq_f64(vaddq_f64(sq0, sq1));
            let mut s0 = vgetq_lane_f32::<0>(vpaddq_f32(vpaddq_f32(d0, d0), vpaddq_f32(d0, d0)));
            let mut s1 = vgetq_lane_f32::<0>(vpaddq_f32(vpaddq_f32(d1, d1), vpaddq_f32(d1, d1)));
            let mut s2 = vgetq_lane_f32::<0>(vpaddq_f32(vpaddq_f32(d2, d2), vpaddq_f32(d2, d2)));
            while p < n {
                let v = *rp.add(p);
                ss += (v as f64) * (v as f64);
                s0 = v.mul_add(*qp0.add(p), s0);
                s1 = v.mul_add(*qp1.add(p), s1);
                s2 = v.mul_add(*qp2.add(p), s2);
                p += 1;
            }
            return (ss, [s0, s1, s2]);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut ss = 0.0f64;
        let (mut s0, mut s1, mut s2) = (0.0f32, 0.0f32, 0.0f32);
        for (((&v, &a), &b), &c) in row.iter().zip(q0).zip(q1).zip(q2) {
            ss += v as f64 * v as f64;
            s0 = v.mul_add(a, s0);
            s1 = v.mul_add(b, s1);
            s2 = v.mul_add(c, s2);
        }
        (ss, [s0, s1, s2])
    }
}

/// The mix over the depth: each token's earlier block outputs and its current stream, each over its root mean
/// square, weighted by a softmax of their products with each of the `nq` queries (over the square root of the width).
/// n x nq x dm. Computed directly over `blocks`/`cur` with zero normalized-copy (`st`) buffer.
fn mix(blocks: &[Vec<f32>], cur: &[f32], query: &[f32], n: usize, dm: usize) -> Vec<f32> {
    let nq = query.len() / dm;
    let k = blocks.len() + 1;
    let mut out = vec![0.0f32; n * nq * dm];
    let op = SyncPtr::new(&mut out);
    let scale = 1.0 / (dm as f32).sqrt();
    let inv_dm = 1.0 / dm as f64;
    let row_of = |i: usize, t: usize| -> &[f32] {
        let src = if i < blocks.len() { blocks[i].as_slice() } else { cur };
        &src[t * dm..(t + 1) * dm]
    };
    let work = |t: usize| {
        // SAFETY: item t owns token t's rows of out
        let o = unsafe { op.slice(t * nq * dm, nq * dm) };
        if nq == 1 || nq == 3 {
            let mut inv_stack = [0.0f32; 64];
            let mut inv_vec = Vec::new();
            let inv: &mut [f32] = if k <= 64 {
                &mut inv_stack[..k]
            } else {
                inv_vec.resize(k, 0.0);
                &mut inv_vec[..]
            };
            if nq == 1 {
                let mut s_stack = [0.0f32; 64];
                let mut s_vec = Vec::new();
                let s: &mut [f32] = if k <= 64 {
                    &mut s_stack[..k]
                } else {
                    s_vec.resize(k, 0.0);
                    &mut s_vec[..]
                };
                let q0 = &query[..dm];
                let mut mx = f32::NEG_INFINITY;
                for i in 0..k {
                    let (ss, d0) = sq_and_dots_1(row_of(i, t), q0);
                    let r = 1.0f32 / ((ss * inv_dm) as f32 + 1e-6).sqrt();
                    let v = (d0 * r) * scale;
                    inv[i] = r;
                    s[i] = v;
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
                let oj = &mut o[..dm];
                for i in 0..k {
                    let w = (s[i] * inv_sum) * inv[i];
                    kops::axpy_f32(oj, w, row_of(i, t));
                }
            } else {
                let mut s_stack = [0.0f32; 3 * 64];
                let mut s_vec = Vec::new();
                let s_all: &mut [f32] = if k <= 64 {
                    &mut s_stack[..3 * k]
                } else {
                    s_vec.resize(3 * k, 0.0);
                    &mut s_vec[..]
                };
                let (q0, q1, q2) = (&query[..dm], &query[dm..2 * dm], &query[2 * dm..3 * dm]);
                let mut mx = [f32::NEG_INFINITY; 3];
                for i in 0..k {
                    let (ss, ds) = sq_and_dots_3(row_of(i, t), q0, q1, q2);
                    let r = 1.0f32 / ((ss * inv_dm) as f32 + 1e-6).sqrt();
                    inv[i] = r;
                    for j in 0..3 {
                        let v = (ds[j] * r) * scale;
                        s_all[j * k + i] = v;
                        if v > mx[j] {
                            mx[j] = v;
                        }
                    }
                }
                for j in 0..3 {
                    let s = &mut s_all[j * k..(j + 1) * k];
                    let mut sum = 0.0f32;
                    for si in s.iter_mut() {
                        let e = crate::act::expf(*si - mx[j]);
                        *si = e;
                        sum += e;
                    }
                    let inv_sum = 1.0 / sum;
                    for (si, &r) in s.iter_mut().zip(inv.iter()) {
                        *si = (*si * inv_sum) * r;
                    }
                }
                // Accumulate all 3 output mixes in a single sweep over `blocks`/`cur`
                let (o0, rest) = o.split_at_mut(dm);
                let (o1, o2) = rest.split_at_mut(dm);
                for i in 0..k {
                    let row = row_of(i, t);
                    let (w0, w1, w2) = (s_all[i], s_all[k + i], s_all[2 * k + i]);
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        use core::arch::aarch64::*;
                        let (vw0, vw1, vw2) = (vdupq_n_f32(w0), vdupq_n_f32(w1), vdupq_n_f32(w2));
                        let (rp, p0, p1, p2) = (row.as_ptr(), o0.as_mut_ptr(), o1.as_mut_ptr(), o2.as_mut_ptr());
                        let mut p = 0;
                        while p + 4 <= dm {
                            let rv = vld1q_f32(rp.add(p));
                            vst1q_f32(p0.add(p), vfmaq_f32(vld1q_f32(p0.add(p)), vw0, rv));
                            vst1q_f32(p1.add(p), vfmaq_f32(vld1q_f32(p1.add(p)), vw1, rv));
                            vst1q_f32(p2.add(p), vfmaq_f32(vld1q_f32(p2.add(p)), vw2, rv));
                            p += 4;
                        }
                        while p < dm {
                            let rv = *rp.add(p);
                            *p0.add(p) = w0.mul_add(rv, *p0.add(p));
                            *p1.add(p) = w1.mul_add(rv, *p1.add(p));
                            *p2.add(p) = w2.mul_add(rv, *p2.add(p));
                            p += 1;
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        kops::axpy_f32(o0, w0, row);
                        kops::axpy_f32(o1, w1, row);
                        kops::axpy_f32(o2, w2, row);
                    }
                }
            }
            return;
        }
        // Generic `nq` fallback (still avoids materializing `st`).
        let mut inv = vec![0.0f32; k];
        for i in 0..k {
            let row = row_of(i, t);
            let mut ss = 0.0f64;
            for &v in row {
                ss += v as f64 * v as f64;
            }
            inv[i] = 1.0f32 / ((ss * inv_dm) as f32 + 1e-6).sqrt();
        }
        let mut s = vec![0.0f32; k];
        for j in 0..nq {
            let q = &query[j * dm..(j + 1) * dm];
            let mut mx = f32::NEG_INFINITY;
            for i in 0..k {
                let v = (dot_f32_fast(row_of(i, t), q) * inv[i]) * scale;
                s[i] = v;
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
            for i in 0..k {
                kops::axpy_f32(oj, (s[i] * inv_sum) * inv[i], row_of(i, t));
            }
        }
    };
    if n == 1 {
        work(0);
    } else {
        each(n, &work);
    }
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
    let mut g = crate::scratch::buf::<f32>("ink.ctrl_g", n * 2 * dm);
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
    let mut low = crate::scratch::buf::<f32>("ink.ctrl_low", n * rank);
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

#[allow(clippy::too_many_arguments)]
fn eval_ink_head(
    h: &InkHp,
    w: &Weights,
    tp: Option<&mut InkTpState>,
    head_2s: Option<&mut crate::models::nemochonk::nemochonk::LmHead2S>,
    rabitq_head: Option<&mut crate::rabitq_head::RabitqHead>,
    xo_head: &[f32],
    m: usize,
    mut mode: HeadMode<'_>,
) -> Result<()> {
    let dm = h.d_model;
    match mode {
        HeadMode::None => Ok(()),
        HeadMode::Argmax(ref mut out_ids, _) => {
            out_ids.clear();
            out_ids.reserve(m);
            if let Some(tp_st) = tp {
                let (nv_half, rank) = (tp_st.nv_half, tp_st.rank);
                let mut local_half = vec![0.0f32; m * nv_half];
                apply_group_multi(
                    &mut [(tp_st.head_half.as_mat(), &mut local_half[..])],
                    quant(xo_head, m, dm).view(),
                    m,
                );
                let base = rank * nv_half;
                let mut local_best = Vec::with_capacity(m);
                for t in 0..m {
                    let row = &local_half[t * nv_half..(t + 1) * nv_half];
                    let valid = h.n_vocab.saturating_sub(base).min(nv_half);
                    let (mut best_id, mut best_v) = (u32::MAX, f32::NEG_INFINITY);
                    for (r, &v) in row[..valid].iter().enumerate() {
                        if v > best_v {
                            best_v = v;
                            best_id = (base + r) as u32;
                        }
                    }
                    local_best.push((best_id, best_v));
                }
                let reduced = tp_st.comm.reduce_argmax_rows(&local_best)?;
                for (id, _) in reduced {
                    out_ids.push(id);
                }
            } else if m == 1 && let Some(rq) = rabitq_head {
                let head = w.need("output.weight")?;
                let hm = Mat::of(&head);
                let xq = quant(xo_head, 1, dm);
                let (id, _) = rq.eval_argmax(&xo_head[..dm], Some(xq.view()), hm, h.n_vocab);
                out_ids.push(id);
            } else if m == 1 && let Some(h2s) = head_2s {
                let head = w.need("output.weight")?;
                let hm = Mat::of(&head);
                let xq = quant(xo_head, 1, dm);
                let (id, _) = h2s.eval_mat_argmax(&xo_head[..dm], Some(xq.view()), hm, h.n_vocab);
                out_ids.push(id);
            } else {
                let head = w.need("output.weight")?;
                let nv = head.shape().1;
                let mut full = vec![0.0f32; m * nv];
                apply_group_multi(&mut [(Mat::of(&head), &mut full[..])], quant(xo_head, m, dm).view(), m);
                for t in 0..m {
                    let row = &full[t * nv..t * nv + h.n_vocab];
                    out_ids.push(crate::ops::argmax(row) as u32);
                }
            }
            Ok(())
        }
        HeadMode::FullLogits(ref mut logits, _) => {
            if logits.len() < m * h.n_vocab {
                return err("logits buffer too small");
            }
            if let Some(tp_st) = tp {
                let (nv_full, nv_half, rank) = (tp_st.nv_full, tp_st.nv_half, tp_st.rank);
                let mut local_half = vec![0.0f32; m * nv_half];
                apply_group_multi(
                    &mut [(tp_st.head_half.as_mat(), &mut local_half[..])],
                    quant(xo_head, m, dm).view(),
                    m,
                );
                let mut full = vec![0.0f32; if rank == 0 { m * nv_full } else { 0 }];
                tp_st.comm.gather_vocab_halves(&local_half, &mut full, m, nv_full)?;
                if rank == 0 {
                    for t in 0..m {
                        for (o, &v) in logits[t * h.n_vocab..(t + 1) * h.n_vocab].iter_mut().zip(&full[t * nv_full..]) {
                            *o = if h.softcap != 0.0 { (v / h.softcap).tanh() * h.softcap } else { v };
                        }
                    }
                }
            } else {
                let head = w.need("output.weight")?;
                let nv = head.shape().1;
                let mut full = vec![0.0f32; m * nv];
                apply_group_multi(&mut [(Mat::of(&head), &mut full[..])], quant(xo_head, m, dm).view(), m);
                for t in 0..m {
                    for (o, &v) in logits[t * h.n_vocab..(t + 1) * h.n_vocab].iter_mut().zip(&full[t * nv..]) {
                        *o = if h.softcap != 0.0 { (v / h.softcap).tanh() * h.softcap } else { v };
                    }
                }
            }
            Ok(())
        }
    }
}

impl Ink {
    pub fn load(path: &str, n_ctx: u32) -> Result<Ink> {
        let dense_cache_ty = parse_ink_cache_ty("TORC_INK_DENSE_CACHE", 13);
        let exp_cache_ty = parse_ink_cache_ty("TORC_INK_EXP_CACHE", 12);
        // Keep raw FITQ2 experts mmap-backed by default on Linux ARM64 (avoiding an 8.64 GiB anonymous THP duplicate
        // that slows 16K decode and causes swap at 4x32K). Callers can still opt in via MISFIT_EXPERTS_LARGE=1.
        if exp_cache_ty.is_none()
            && cfg!(all(target_arch = "aarch64", not(target_os = "linux")))
            && !crate::switches::given("TORC_EXPERTS_LARGE")
        {
            crate::switches::set("TORC_EXPERTS_LARGE", "1");
        }
        let mut w = Weights::load(path)?;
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
            let router_f32 = f("ffn_gate_inp.weight")?;
            let router_q8 = if crate::switches::on("TORC_INK_ROUTER_Q8") && dm.is_multiple_of(32) {
                let nb = dm / 32;
                let rb = nb * 34;
                let mut data = vec![0u8; h.n_expert * rb];
                for e in 0..h.n_expert {
                    crate::models::nemochonk::nemochonk::quantize_row_q8_0(
                        &router_f32[e * dm..(e + 1) * dm],
                        &mut data[e * rb..(e + 1) * rb],
                    );
                }
                Some(OwnedMat { ty: 8, rows: h.n_expert, cols: dm, data })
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
                router: router_f32,
                router_q8,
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
        let ring = ink_ring(&h, n_ctx);
        let tok_norm = w.need("token_embd_norm.weight")?.f32s()?;
        let out_norm = w.need("output_norm.weight")?.f32s()?;
        let out_query = w.need("output_res_query.weight")?.f32s()?;
        let tp_cfg = crate::tp::TpConfig::from_env();
        let (nh_local, nkv_local, mut tp) = if let Some(cfg) = tp_cfg {
            if cfg.world != 2 || cfg.rank >= 2 {
                return err(format!("inkling tp: unsupported rank={} world={} (expected world=2)", cfg.rank, cfg.world));
            }
            if crate::switches::given("TORC_PIPE") {
                return err("inkling tp: TORC_TP_WORLD=2 cannot be combined with TORC_PIPE");
            }
            if !h.n_head.is_multiple_of(2) || !h.n_head_kv.is_multiple_of(2) {
                return err("inkling tp: head counts must be divisible by 2");
            }
            let rank = cfg.rank;
            let world = cfg.world;
            let comm = crate::tp::TpComm::connect(cfg)?;
            let nh_l = h.n_head / 2;
            let nkv_l = h.n_head_kv / 2;
            let qd_l = nh_l * h.head_dim;
            let kvd_l = nkv_l * h.head_dim;
            let nr = h.n_rel;
            let t_tp = std::time::Instant::now();
            let mut tp_dense: Vec<InkTpDense> = Vec::with_capacity(h.n_layer);
            let mut dense_bytes = 0usize;
            for (l, ly) in layers.iter_mut().enumerate() {
                let lw = l as u32;
                let q = slice_row_owned(&w.layer(lw, "attn_q.weight")?, rank * qd_l, (rank + 1) * qd_l)?;
                let gate = slice_row_owned(&w.layer(lw, "attn_gate.weight")?, rank * qd_l, (rank + 1) * qd_l)?;
                let k = slice_row_owned(&w.layer(lw, "attn_k.weight")?, rank * kvd_l, (rank + 1) * kvd_l)?;
                let v = slice_row_owned(&w.layer(lw, "attn_v.weight")?, rank * kvd_l, (rank + 1) * kvd_l)?;
                let out = slice_col_owned(&w.layer(lw, "attn_output.weight")?, rank * qd_l, (rank + 1) * qd_l)?;
                let rel = slice_row_owned(&w.layer(lw, "attn_rel.weight")?, rank * nh_l * nr, (rank + 1) * nh_l * nr)?;
                let sink = slice_row_owned(&w.layer(lw, "attn_sink_proj.weight")?, rank * nh_l, (rank + 1) * nh_l)?;
                let (ktap, vtap) = if h.swa[l] {
                    (None, None)
                } else {
                    (
                        Some(slice_row_owned(
                            &w.layer(lw, "attn_k_conv_proj.weight")?,
                            rank * nkv_l * 4,
                            (rank + 1) * nkv_l * 4,
                        )?),
                        Some(slice_row_owned(
                            &w.layer(lw, "attn_v_conv_proj.weight")?,
                            rank * nkv_l * 4,
                            (rank + 1) * nkv_l * 4,
                        )?),
                    )
                };
                dense_bytes += q.data.len()
                    + gate.data.len()
                    + k.data.len()
                    + v.data.len()
                    + out.data.len()
                    + rel.data.len()
                    + sink.data.len()
                    + ktap.as_ref().map_or(0, |m| m.data.len())
                    + vtap.as_ref().map_or(0, |m| m.data.len());
                ly.q_clip = ly.q_clip[rank * qd_l..(rank + 1) * qd_l].to_vec();
                ly.rel_clip = ly.rel_clip[rank * nh_l * nr..(rank + 1) * nh_l * nr].to_vec();
                ly.k_conv = ly.k_conv[rank * kvd_l * 4..(rank + 1) * kvd_l * 4].to_vec();
                ly.v_conv = ly.v_conv[rank * kvd_l * 4..(rank + 1) * kvd_l * 4].to_vec();
                tp_dense.push(InkTpDense { q, k, v, gate, out, rel, sink, ktap, vtap });
            }
            let head = w.need("output.weight")?;
            let nv_full = head.shape().1;
            if !nv_full.is_multiple_of(2) {
                return err(format!("inkling tp: output vocab rows {nv_full} not divisible by 2"));
            }
            let nv_half = nv_full / 2;
            let head_half = slice_row_owned(&head, rank * nv_half, (rank + 1) * nv_half)?;
            eprintln!(
                "inkling tp: rank {rank}/{world} sharded dense {:.1} MiB + head {:.1} MiB (nh={nh_l}, nkv={nkv_l}, nv_half={nv_half}) in {:.2} s",
                dense_bytes as f64 / 1048576.0,
                head_half.data.len() as f64 / 1048576.0,
                t_tp.elapsed().as_secs_f64()
            );
            (
                nh_l,
                nkv_l,
                Some(InkTpState {
                    comm,
                    rank,
                    world,
                    dense: tp_dense,
                    head_half,
                    nv_full,
                    nv_half,
                    marks: Vec::new(),
                    verify_snaps: Vec::new(),
                }),
            )
        } else {
            (h.n_head, h.n_head_kv, None)
        };
        let pass = alloc_pass(&h, nkv_local, n_ctx, kvf, ring, card);
        // TORC_NPU=1: the dense products of big prompt blocks on the NPU (attention's q, gate, k, v and output),
        // uploaded once for every pass that uses them, and with a usage profile (TORC_NPU_PROFILE, or this machine's
        // own) each layer's most used experts too, whose feed-forwards the NPU runs with SITU; off, nothing changes
        let groups: Vec<u32> = layers.iter().map(|ly: &ILayer| ly.group).collect();
        if let Some(ref tp_st) = tp {
            let mut dense_mats: Vec<Mat<'_>> = Vec::with_capacity(h.n_layer * 5);
            for td in &tp_st.dense {
                dense_mats.push(td.q.as_mat());
                dense_mats.push(td.k.as_mat());
                dense_mats.push(td.v.as_mat());
                dense_mats.push(td.gate.as_mat());
                dense_mats.push(td.out.as_mat());
            }
            crate::npu::load_with_dense(&w, &dense_mats, h.n_layer as u32, &groups, Some((tp_st.rank, tp_st.world)));
        } else {
            crate::npu::load(&w, h.n_layer as u32, &groups);
        }
        if crate::npu::up() {
            let ok = crate::npu::set_situ(h.situ_beta, h.situ_lb);
            SITU_NPU.store(ok, std::sync::atomic::Ordering::Relaxed);
            eprintln!("npu: SITU feed-forwards {}", if ok { "on" } else { "not available: no experts there" });
        }
        // Build optional in-RAM GGML+KLAY dense & routed-expert caches AFTER `npu::load` so NPU keys stay pinned to
        // the original mmap/sharded tensor addresses and raw mmap expert pages can be dropped once repacked.
        let mut dense_cache: Vec<InkDenseCache> = Vec::new();
        let mut exp_cache: Vec<Vec<Option<InkExpTriple>>> = Vec::new();
        let exp_filter = tp.as_ref().map(|t| (t.rank, t.world));
        #[cfg(target_arch = "aarch64")]
        if crate::repack::klay_on() {
            let rc_ok = crate::switches::num::<usize>("TORC_RC").unwrap_or(64).is_multiple_of(4);
            if let Some(dty) = dense_cache_ty
                && crate::repack::klay_type_on(dty)
            {
                let td = std::time::Instant::now();
                let mut d_mats = 0usize;
                dense_cache.reserve(h.n_layer);
                let mut unpack_mat = |m: Mat<'_>| -> Option<OwnedMat> {
                    if m.ty != kernels::TY_FITQ2 {
                        return None;
                    }
                    let (ty, rows, cols, data) =
                        crate::models::nemochonk::nemochonk::unpack_fitq2_to_ggml_padded(&m, dty, m.cols)?;
                    d_mats += 1;
                    Some(OwnedMat { ty, rows, cols, data })
                };
                if let Some(ref tp_st) = tp {
                    for s in &tp_st.dense {
                        dense_cache.push(InkDenseCache {
                            q: unpack_mat(s.q.as_mat()),
                            k: unpack_mat(s.k.as_mat()),
                            v: unpack_mat(s.v.as_mat()),
                            gate: unpack_mat(s.gate.as_mat()),
                            out: unpack_mat(s.out.as_mat()),
                        });
                    }
                } else {
                    for l in 0..h.n_layer {
                        let lw = l as u32;
                        let mut unpack_opt = |name: &str| -> Option<OwnedMat> {
                            let t = w.layer(lw, name).ok()?;
                            unpack_mat(Mat::of(&t))
                        };
                        dense_cache.push(InkDenseCache {
                            q: unpack_opt("attn_q.weight"),
                            k: unpack_opt("attn_k.weight"),
                            v: unpack_opt("attn_v.weight"),
                            gate: unpack_opt("attn_gate.weight"),
                            out: unpack_opt("attn_output.weight"),
                        });
                    }
                }
                let mut klay_batch: Vec<(&[u8], usize, usize, u32)> = Vec::new();
                for dc in &dense_cache {
                    for om in [&dc.q, &dc.k, &dc.v, &dc.gate, &dc.out].into_iter().flatten() {
                        if om.rows.is_multiple_of(4) && crate::repack::find(&om.data, om.rows).is_none() {
                            klay_batch.push((&om.data, om.rows, om.cols, om.ty));
                        }
                    }
                }
                let kb = if klay_batch.is_empty() { 0 } else { crate::repack::register_many_klay(&klay_batch) };
                let mut dropped = 0usize;
                if rc_ok {
                    for (l, dc) in dense_cache.iter().enumerate() {
                        for om in [&dc.q, &dc.k, &dc.v, &dc.gate, &dc.out].into_iter().flatten() {
                            if om.rows.is_multiple_of(4) && crate::repack::find(&om.data, om.rows).is_some() {
                                dropped += crate::models::nemochonk::nemochonk::release_shadow_pages(&om.data);
                            }
                        }
                        // In TP=2, reclaim sharded FITQ2 source pages once repacked into KLAY; keep the Vec virtual
                        // addresses alive as stable NPU lookup keys (npu::apply hashes pointers without reading data).
                        if let Some(ref mut tp_st) = tp {
                            let td = &mut tp_st.dense[l];
                            for (cached, src) in [
                                (&dc.q, &td.q),
                                (&dc.k, &td.k),
                                (&dc.v, &td.v),
                                (&dc.gate, &td.gate),
                                (&dc.out, &td.out),
                            ] {
                                if let Some(cm) = cached
                                    && cm.rows.is_multiple_of(4)
                                    && crate::repack::find(&cm.data, cm.rows).is_some()
                                {
                                    dropped += crate::models::nemochonk::nemochonk::release_shadow_pages(&src.data);
                                }
                            }
                        }
                    }
                }
                eprintln!(
                    "inkling dense-klay: ty={dty} {d_mats} matrices ({:.1} MiB packed, {:.1} MiB shadow reclaimed) in {:.2} s",
                    kb as f64 / 1048576.0,
                    dropped as f64 / 1048576.0,
                    td.elapsed().as_secs_f64()
                );
            }
            if let Some(ety) = exp_cache_ty
                && (ety == INK_EXP_MIXED || crate::repack::klay_type_on(ety))
            {
                // Stop the background mmap warm-up thread before releasing raw expert mmap pages.
                w.stop_warm();
                let te = std::time::Instant::now();
                let mut total_packed = 0usize;
                let mut total_shadow = 0usize;
                #[allow(unused_mut)]
                let mut total_mmap_drop = 0usize;
                let mut local_count = 0usize;
                let mut counts = [0usize; 3];
                let mut ok_all = true;
                exp_cache.reserve(h.n_layer);
                for ly in &layers {
                    let mut le: Vec<Option<InkExpTriple>> = Vec::with_capacity(h.n_expert);
                    let mut layer_ok = true;
                    for e in 0..h.n_expert {
                        if exp_filter.is_some_and(|(r, world)| e % world != r) {
                            le.push(None);
                            continue;
                        }
                        let Ok((slot, lay)) = w.expert(ly.group, e as u32) else {
                            layer_ok = false;
                            break;
                        };
                        let [gm, um, dm_raw] = crate::moe::mats_of(slot, lay);
                        let tg_ty = if ety == INK_EXP_MIXED { pick_mixed_klay_ty(&gm) } else { ety };
                        let tu_ty = if ety == INK_EXP_MIXED { pick_mixed_klay_ty(&um) } else { ety };
                        let td_ty = if ety == INK_EXP_MIXED { pick_mixed_klay_ty(&dm_raw) } else { ety };
                        for tt in [tg_ty, tu_ty, td_ty] {
                            match tt {
                                10 => counts[0] += 1,
                                11 => counts[1] += 1,
                                _ => counts[2] += 1,
                            }
                        }
                        let (Some((gt, gr, gc, gd)), Some((ut, ur, uc, ud)), Some((dt, dr, dc, dd))) = (
                            crate::models::nemochonk::nemochonk::unpack_fitq2_to_ggml_padded(&gm, tg_ty, h.d_model),
                            crate::models::nemochonk::nemochonk::unpack_fitq2_to_ggml_padded(&um, tu_ty, h.d_model),
                            crate::models::nemochonk::nemochonk::unpack_fitq2_to_ggml_padded(&dm_raw, td_ty, h.d_ff_pad),
                        ) else {
                            layer_ok = false;
                            break;
                        };
                        le.push(Some(InkExpTriple {
                            gate: OwnedMat { ty: gt, rows: gr, cols: gc, data: gd },
                            up: OwnedMat { ty: ut, rows: ur, cols: uc, data: ud },
                            down: OwnedMat { ty: dt, rows: dr, cols: dc, data: dd },
                        }));
                        local_count += 1;
                    }
                    if !layer_ok {
                        ok_all = false;
                        break;
                    }
                    let mut klay_batch: Vec<(&[u8], usize, usize, u32)> = Vec::with_capacity(h.n_expert * 3);
                    for tr in le.iter().flatten() {
                        for om in [&tr.gate, &tr.up, &tr.down] {
                            if om.rows.is_multiple_of(4) && crate::repack::find(&om.data, om.rows).is_none() {
                                klay_batch.push((&om.data, om.rows, om.cols, om.ty));
                            }
                        }
                    }
                    total_packed += crate::repack::register_many_klay(&klay_batch);
                    if rc_ok {
                        for tr in le.iter().flatten() {
                            for om in [&tr.gate, &tr.up, &tr.down] {
                                if om.rows.is_multiple_of(4) && crate::repack::find(&om.data, om.rows).is_some() {
                                    total_shadow += crate::models::nemochonk::nemochonk::release_shadow_pages(&om.data);
                                }
                            }
                        }
                    }
                    #[cfg(target_os = "linux")]
                    if w.is_mapped() {
                        let (at, n_bytes) = w.file.experts[ly.group as usize].span();
                        let base = (w.file.expert_region.offset + at) as usize;
                        let end = base + n_bytes as usize;
                        total_mmap_drop +=
                            crate::models::nemochonk::nemochonk::release_shadow_pages(&w.mapped()[base..end]);
                    }
                    exp_cache.push(le);
                }
                if ok_all {
                    eprintln!(
                        "inkling exp-klay: ty={ety} (q2={}/q3={}/q4+={}) {local_count} local experts across {} layers ({:.1} MiB packed, {:.1} MiB shadow + {:.1} MiB mmap reclaimed) in {:.2} s",
                        counts[0],
                        counts[1],
                        counts[2],
                        h.n_layer,
                        total_packed as f64 / 1048576.0,
                        total_shadow as f64 / 1048576.0,
                        total_mmap_drop as f64 / 1048576.0,
                        te.elapsed().as_secs_f64()
                    );
                } else {
                    eprintln!("inkling exp-klay: skipped (unexpected expert format in layer)");
                    exp_cache.clear();
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        let _ = (dense_cache_ty, exp_cache_ty, exp_filter);
        // Optional load-time lossless FITQ2 -> plain8 CPU expansion (MISFIT_FITQ2_EXPAND_PRELOAD=dense|hot:<N>|all).
        // Expands ONLY locally owned slabs (respecting TP=2 sharding) in parallel at load time, preserving 0-bit exact
        // FITQ2 semantics without secondary quantisation.
        if let Some(mode) = crate::switches::get(concat!("TORC_", "FITQ2_EXPAND_PRELOAD")) {
            let mode_s = mode.trim().to_ascii_lowercase();
            let (do_dense, hot_k, do_all) = if mode_s == "dense" {
                (true, 0usize, false)
            } else if mode_s == "all" {
                (true, h.n_expert, true)
            } else if let Some(rest) = mode_s.strip_prefix("hot:") {
                (true, rest.parse::<usize>().unwrap_or(16), false)
            } else {
                (false, 0, false)
            };
            if do_dense {
                let te = std::time::Instant::now();
                let mut slabs: Vec<&[u8]> = Vec::new();
                if dense_cache.is_empty() {
                    if let Some(ref tp_st) = tp {
                        for s in &tp_st.dense {
                            for m in [&s.q, &s.k, &s.v, &s.gate, &s.out] {
                                if m.ty == kernels::TY_FITQ2 {
                                    slabs.push(&m.data);
                                }
                            }
                        }
                    } else {
                        for l in 0..h.n_layer {
                            let lw = l as u32;
                            for name in [
                                "attn_q.weight",
                                "attn_k.weight",
                                "attn_v.weight",
                                "attn_gate.weight",
                                "attn_output.weight",
                            ] {
                                if let Ok(t) = w.layer(lw, name)
                                    && t.t.ty == kernels::TY_FITQ2
                                {
                                    slabs.push(t.data);
                                }
                            }
                        }
                    }
                }
                if (do_all || hot_k > 0) && exp_cache.is_empty() {
                    // Optional hot-expert ordering from MISFIT_NPU_PROFILE / TORC_NPU_PROFILE (u32 counts [n_layer * n_expert]).
                    let usage_counts: Option<Vec<u32>> = crate::switches::get("TORC_NPU_PROFILE")
                        .and_then(|p| std::fs::read(p).ok())
                        .and_then(|b| {
                            let need = h.n_layer * h.n_expert * 4;
                            if b.len() >= need {
                                Some(
                                    b[..need]
                                        .chunks_exact(4)
                                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                        .collect(),
                                )
                            } else {
                                None
                            }
                        });
                    for (l_idx, ly) in layers.iter().enumerate() {
                        let mut local_exps: Vec<usize> = (0..h.n_expert)
                            .filter(|&e| !exp_filter.is_some_and(|(r, world)| e % world != r))
                            .collect();
                        if !do_all {
                            if let Some(ref cnts) = usage_counts {
                                let base = l_idx * h.n_expert;
                                local_exps.sort_by(|&a, &b| cnts[base + b].cmp(&cnts[base + a]).then(a.cmp(&b)));
                            }
                            local_exps.truncate(hot_k);
                        }
                        for e in local_exps {
                            if let Ok((slot, lay)) = w.expert(ly.group, e as u32) {
                                for m in crate::moe::mats_of(slot, lay) {
                                    if m.ty == kernels::TY_FITQ2 {
                                        slabs.push(m.data);
                                    }
                                }
                            }
                        }
                    }
                }
                let n_workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8);
                let next_idx = std::sync::atomic::AtomicUsize::new(0);
                std::thread::scope(|s| {
                    for _ in 0..n_workers {
                        s.spawn(|| loop {
                            let i = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if i >= slabs.len() {
                                break;
                            }
                            kernels::fitq2::pre_expand_fitq2_slab(slabs[i]);
                        });
                    }
                });
                kernels::fitq2::lock_fitq2_expand_cache();
                let (cnt, bytes, _) = kernels::fitq2::fitq2_expand_stats();
                eprintln!(
                    "inkling fitq2-expand: mode={mode_s} requested={} expanded={} ({:.1} MiB) in {:.2} s",
                    slabs.len(),
                    cnt,
                    bytes as f64 / 1048576.0,
                    te.elapsed().as_secs_f64()
                );
            }
        }
        let rabitq_head = if tp.is_none() {
            w.need("output.weight").ok().and_then(|t| crate::rabitq_head::RabitqHead::from_env_mat(Mat::of(&t)))
        } else {
            None
        };
        let head_2s = if tp.is_none() && rabitq_head.is_none() {
            w.need("output.weight")
                .ok()
                .and_then(|t| crate::models::nemochonk::nemochonk::LmHead2S::from_env_mat(Mat::of(&t)))
        } else {
            None
        };
        Ok(Ink {
            h,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_graph: None,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_graph_tried: false,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_state_dirty_cpu: false,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_conv_dirty_cpu: false,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_kv_dirty_lo: usize::MAX,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_kv_dirty_hi: 0,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_state_dirty_gpu: false,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_gpu_kv_lo: usize::MAX,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_gpu_kv_hi: 0,
            #[cfg(all(target_os = "macos", feature = "metal"))]
            metal_max_pos_written: 0,
            w,
            layers,
            pass,
            tok_norm,
            out_norm,
            out_query,
            n_ctx,
            ring,
            dcap: None,
            dense_cache,
            exp_cache,
            nh_local,
            nkv_local,
            tp,
            kvf,
            card_enabled: card,
            slot_pass: Vec::new(),
            slot_ctx: n_ctx,
            head_2s,
            rabitq_head,
        })
    }

    /// Returns `true` when 2-rank Tensor Parallelism (`TORC_TP_WORLD=2`) is active.
    pub fn is_tp(&self) -> bool {
        self.tp.is_some()
    }

    pub fn lm_head_2s_summary_and_reset(&mut self) -> Option<String> {
        self.rabitq_head
            .as_mut()
            .and_then(crate::rabitq_head::RabitqHead::summary_and_reset)
            .or_else(|| self.head_2s.as_mut().and_then(crate::models::nemochonk::nemochonk::LmHead2S::summary_and_reset))
    }

    #[inline]
    fn is_tp_rank0(&self) -> bool {
        self.tp.as_ref().is_some_and(|t| t.rank == 0)
    }

    /// Allocates (non-destructively when `slot_ctx` matches) `n_slots` independent KV+conv states (SWA passes keep
    /// their compact ring buffer when `slot_ctx` exceeds it) for coalesced multi-slot continuous batching.
    pub fn ensure_slots(&mut self, n_slots: usize, slot_ctx: u32) {
        if self.slot_ctx != slot_ctx {
            let sring = ink_ring(&self.h, slot_ctx);
            self.slot_pass = (0..n_slots)
                .map(|_| alloc_pass(&self.h, self.nkv_local, slot_ctx, self.kvf, sring, self.card_enabled))
                .collect();
            self.slot_ctx = slot_ctx;
        } else if self.slot_pass.len() < n_slots {
            let sring = ink_ring(&self.h, slot_ctx);
            let need = n_slots - self.slot_pass.len();
            for _ in 0..need {
                self.slot_pass.push(alloc_pass(&self.h, self.nkv_local, slot_ctx, self.kvf, sring, self.card_enabled));
            }
        }
    }

    /// Swaps `slot_id`'s KV+conv state with `self.pass` so `forward`, `ring_lost`, and `conv_state` operate on that slot.
    pub fn swap_slot(&mut self, slot_id: usize, slot_ctx: u32) -> Result<()> {
        if self.is_tp_rank0() {
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_SLOT_SWAP,
                pos0: slot_id as u32,
                flags: slot_ctx,
                tokens: Vec::new(),
            })?;
        }
        self.swap_slot_local(slot_id, slot_ctx)
    }

    fn swap_slot_local(&mut self, slot_id: usize, slot_ctx: u32) -> Result<()> {
        if slot_id >= self.slot_pass.len() {
            return err(format!("inkling swap_slot: slot {slot_id} out of range ({})", self.slot_pass.len()));
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        self.sync_metal_to_cpu();
        std::mem::swap(&mut self.pass, &mut self.slot_pass[slot_id]);
        #[cfg(all(target_os = "macos", feature = "metal"))]
        self.mark_metal_cpu_dirty_all(slot_ctx as usize);
        self.n_ctx = slot_ctx;
        self.ring = ink_ring(&self.h, slot_ctx);
        Ok(())
    }

    /// Clears `slot_id`'s convolution history (KV rows are overwritten as positions are read again).
    pub fn reset_slot(&mut self, slot_id: usize) {
        if self.is_tp_rank0() {
            let _ = self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_RESET,
                pos0: slot_id as u32,
                flags: 1,
                tokens: Vec::new(),
            });
        }
        self.reset_slot_local(slot_id);
    }

    fn reset_slot_local(&mut self, slot_id: usize) {
        if let Some(passes) = self.slot_pass.get_mut(slot_id) {
            for p in passes {
                p.hist.fill(0.0);
            }
        }
    }

    /// Saves the active `self.pass` convolution state on TP rank 1 under `mark_id` (no-op on single-box).
    pub fn save_mark(&mut self, mark_id: usize) -> Result<()> {
        if self.is_tp_rank0() {
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_MARK_SAVE,
                pos0: mark_id as u32,
                flags: 0,
                tokens: Vec::new(),
            })?;
        }
        Ok(())
    }

    /// Restores `local_conv` on rank 0 (or single-box) and instructs TP rank 1 to restore its matching `mark_id`.
    pub fn load_mark(&mut self, mark_id: usize, local_conv: &[f32]) -> Result<()> {
        self.set_conv_state(local_conv)?;
        if self.is_tp_rank0() {
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_MARK_LOAD,
                pos0: mark_id as u32,
                flags: 0,
                tokens: Vec::new(),
            })?;
        }
        Ok(())
    }

    /// Restores `local_snap` after speculative verify rejection and tells TP rank 1 to restore snapshot `acc`.
    pub fn commit_verify_snap(&mut self, acc: usize, local_snap: &[f32]) -> Result<()> {
        self.set_conv_state(local_snap)?;
        if self.is_tp_rank0() {
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_VERIFY_COMMIT,
                pos0: acc as u32,
                flags: 0,
                tokens: Vec::new(),
            })?;
        }
        Ok(())
    }

    /// Coalesced multi-slot decode: runs one token per distinct slot in `slots` simultaneously, sharing all dense
    /// projections, routed expert waves, and the output head scan across all `b = slots.len()` users while keeping
    /// each slot's convolution history and KV cache strictly isolated. All slots must reside in `self.slot_pass`.
    pub fn forward_batch_slots(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        positions: &[u32],
        logits: &mut [f32],
    ) -> Result<()> {
        if self.is_tp_rank0() {
            let mut payload = Vec::with_capacity(slots.len() * 3);
            payload.extend(slots.iter().map(|&s| s as u32));
            payload.extend_from_slice(positions);
            payload.extend_from_slice(tokens);
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_BATCH_FWD,
                pos0: slots.len() as u32,
                flags: (self.slot_ctx & 0x7FFF_FFFF) | 0x8000_0000,
                tokens: payload,
            })?;
        }
        self.forward_batch_slots_local(slots, tokens, positions, HeadMode::FullLogits(logits, true))
    }

    /// Greedy coalesced multi-slot decode returning only argmax token IDs (`b * 8` bytes over RDMA in TP=2).
    pub fn forward_batch_slots_argmax(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        positions: &[u32],
    ) -> Result<Vec<u32>> {
        if self.is_tp_rank0() {
            let mut payload = Vec::with_capacity(slots.len() * 3);
            payload.extend(slots.iter().map(|&s| s as u32));
            payload.extend_from_slice(positions);
            payload.extend_from_slice(tokens);
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_BATCH_FWD,
                pos0: slots.len() as u32,
                flags: self.slot_ctx & 0x7FFF_FFFF,
                tokens: payload,
            })?;
        }
        let mut ids = Vec::with_capacity(slots.len());
        self.forward_batch_slots_local(slots, tokens, positions, HeadMode::Argmax(&mut ids, true))?;
        Ok(ids)
    }

    fn forward_batch_slots_local(
        &mut self,
        slots: &[usize],
        tokens: &[u32],
        positions: &[u32],
        head_mode: HeadMode<'_>,
    ) -> Result<()> {
        let b = slots.len();
        if b == 0 || b != tokens.len() || b != positions.len() {
            return err("inkling forward_batch_slots: mismatched batch lengths");
        }
        for (i, &sl) in slots.iter().enumerate() {
            if sl >= self.slot_pass.len() {
                return err(format!("inkling forward_batch_slots: slot {sl} out of range"));
            }
            if slots[..i].contains(&sl) {
                return err(format!("inkling forward_batch_slots: duplicate slot {sl} in batch"));
            }
            if positions[i] as usize >= self.slot_ctx as usize {
                return err(format!(
                    "inkling forward_batch_slots: pos {} >= slot_ctx {}",
                    positions[i], self.slot_ctx
                ));
            }
        }
        let h = self.h.clone();
        let dm = h.d_model;
        let _w = crate::pool::Width::decode();
        for t in 0..b {
            if positions[t] == 0 {
                for p in &mut self.slot_pass[slots[t]] {
                    p.hist.fill(0.0);
                }
            }
        }
        let emb = self.w.need("token_embd.weight")?;
        let rb = emb.row_bytes();
        let mut x = vec![0.0f32; b * dm];
        let mut row = vec![0.0f32; emb.shape().0];
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= h.n_vocab {
                return err("token out of range");
            }
            kops::dequantize(emb.t.ty, &emb.data[tok as usize * rb..(tok as usize + 1) * rb], &mut row);
            rms_norm(&mut x[t * dm..(t + 1) * dm], &row[..dm], &self.tok_norm, h.eps);
        }
        let mut c = Carry { x, blocks: Vec::new(), prelude: None, bank: None };
        let total = self.n_calls();
        for ci in 0..total {
            let (s, l, pass) = self.call(ci);
            if let Some(pass) = pass
                && l == h.loop_start
            {
                if pass == 0 {
                    c.prelude = Some((c.x.clone(), c.blocks.clone()));
                } else {
                    let (px, pb) = c.prelude.clone().unwrap();
                    let nb0 = pb.len();
                    c.bank = Some((c.blocks[nb0 + 1..].to_vec(), std::mem::replace(&mut c.x, px)));
                    c.blocks = pb;
                }
            }
            let msg = match (pass, &c.bank, &self.layers[l].looped) {
                (Some(p), Some((bk, o)), Some(lp)) if p > 0 => Some(mix(bk, o, &lp.msg_query, b, dm)),
                _ => None,
            };
            self.layer_batch_slots(slots, s, l, &mut c.x, &mut c.blocks, msg.as_deref(), positions)?;
        }
        let mixed = mix(&c.blocks, &c.x, &self.out_query, b, dm);
        let mut xo = vec![0.0f32; b * dm];
        for t in 0..b {
            rms_norm(&mut xo[t * dm..(t + 1) * dm], &mixed[t * dm..(t + 1) * dm], &self.out_norm, h.eps);
        }
        eval_ink_head(&h, &self.w, self.tp.as_mut(), self.head_2s.as_mut(), self.rabitq_head.as_mut(), &xo, b, head_mode)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_batch_slots(
        &mut self,
        slots: &[usize],
        s: usize,
        l: usize,
        x: &mut Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        msg: Option<&[f32]>,
        positions: &[u32],
    ) -> Result<()> {
        let h = &self.h;
        let lw = l as u32;
        let n = slots.len();
        let (dm, hd, nh, nkv) = (h.d_model, h.head_dim, self.nh_local, self.nkv_local);
        let (qd, kvd, nr) = (nh * hd, nkv * hd, h.n_rel);
        let swa = h.swa[l];
        let ly = &self.layers[l];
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
            while ins.len() < 3 {
                ins.push(ins[0].clone());
            }
            for (j, v) in ins.iter_mut().enumerate() {
                control(v, m, 4 * dm, j * dm, &lp.ctrl[j], n, dm, h.rank);
            }
        }
        for (j, v) in ins.iter_mut().enumerate() {
            let wn = &ly.in_norm[if ly.in_norm.len() == 3 { j } else { 0 }];
            if n == 1 {
                let mut tmp = crate::scratch::buf::<f32>("ink.norm_tmp", dm);
                tmp.copy_from_slice(&v[..dm]);
                rms_norm(&mut v[..dm], &tmp, wn, h.eps);
            } else {
                let vp = SyncPtr::new(v);
                each(n, &|t| {
                    // SAFETY: item t owns token t's row
                    let r = unsafe { vp.slice(t * dm, dm) };
                    let mut tmp = crate::scratch::buf::<f32>("ink.norm_tmp", dm);
                    tmp.copy_from_slice(r);
                    rms_norm(r, &tmp, wn, h.eps);
                });
            }
        }
        let mut qs: Vec<Option<Q8>> = (0..ins.len()).map(|_| None).collect();
        let dc = self.dense_cache.get(l);
        let tp_d = self.tp.as_ref().map(|t| &t.dense[l]);
        let (qi, ki, vi) = (0, (ins.len() - 1).min(1), ins.len() - 1);
        let t_ = |name: &str| self.w.layer(lw, name);
        let (mut q, mut rel, mut sink, mut gate) =
            (vec![0.0f32; n * qd], vec![0.0f32; n * nh * nr], vec![0.0f32; n * nh], vec![0.0f32; n * qd]);
        let (mut kk, mut vv) = (vec![0.0f32; n * kvd], vec![0.0f32; n * kvd]);
        let (mut ktap, mut vtap) = (vec![0.0f32; n * nkv * 4], vec![0.0f32; n * nkv * 4]);
        {
            let xqi = qs[qi].get_or_insert_with(|| quant(&ins[qi], n, dm)).view();
            if let Some(td) = tp_d {
                let mq = dc.and_then(|d| d.q.as_ref()).map_or_else(|| td.q.as_mat(), OwnedMat::as_mat);
                let mg = dc.and_then(|d| d.gate.as_ref()).map_or_else(|| td.gate.as_mat(), OwnedMat::as_mat);
                apply_group_multi(
                    &mut [(mq, &mut q[..]), (td.rel.as_mat(), &mut rel[..]), (td.sink.as_mat(), &mut sink[..]), (mg, &mut gate[..])],
                    xqi,
                    n,
                );
                let mk = dc.and_then(|d| d.k.as_ref()).map_or_else(|| td.k.as_mat(), OwnedMat::as_mat);
                let mv = dc.and_then(|d| d.v.as_ref()).map_or_else(|| td.v.as_mat(), OwnedMat::as_mat);
                if swa {
                    let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                    apply_group_multi(&mut [(mk, &mut kk[..])], xki, n);
                    let xvi = qs[vi].get_or_insert_with(|| quant(&ins[vi], n, dm)).view();
                    apply_group_multi(&mut [(mv, &mut vv[..])], xvi, n);
                } else {
                    let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                    apply_group_multi(&mut [(mk, &mut kk[..]), (td.ktap.as_ref().unwrap().as_mat(), &mut ktap[..])], xki, n);
                    let xvi = qs[vi].get_or_insert_with(|| quant(&ins[vi], n, dm)).view();
                    apply_group_multi(&mut [(mv, &mut vv[..]), (td.vtap.as_ref().unwrap().as_mat(), &mut vtap[..])], xvi, n);
                }
            } else {
                let (tq, tr, ts, tg) =
                    (t_("attn_q.weight")?, t_("attn_rel.weight")?, t_("attn_sink_proj.weight")?, t_("attn_gate.weight")?);
                let mq = dc.and_then(|d| d.q.as_ref()).map_or_else(|| Mat::of(&tq), OwnedMat::as_mat);
                let mg = dc.and_then(|d| d.gate.as_ref()).map_or_else(|| Mat::of(&tg), OwnedMat::as_mat);
                apply_group_multi(
                    &mut [
                        (mq, &mut q[..]),
                        (Mat::of(&tr), &mut rel[..]),
                        (Mat::of(&ts), &mut sink[..]),
                        (mg, &mut gate[..]),
                    ],
                    xqi,
                    n,
                );
                let (tk, tv) = (t_("attn_k.weight")?, t_("attn_v.weight")?);
                let mk = dc.and_then(|d| d.k.as_ref()).map_or_else(|| Mat::of(&tk), OwnedMat::as_mat);
                let mv = dc.and_then(|d| d.v.as_ref()).map_or_else(|| Mat::of(&tv), OwnedMat::as_mat);
                if swa {
                    let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                    apply_group_multi(&mut [(mk, &mut kk[..])], xki, n);
                    let xvi = qs[vi].get_or_insert_with(|| quant(&ins[vi], n, dm)).view();
                    apply_group_multi(&mut [(mv, &mut vv[..])], xvi, n);
                } else {
                    let (pk, pv) = (t_("attn_k_conv_proj.weight")?, t_("attn_v_conv_proj.weight")?);
                    let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                    apply_group_multi(&mut [(mk, &mut kk[..]), (Mat::of(&pk), &mut ktap[..])], xki, n);
                    let xvi = qs[vi].get_or_insert_with(|| quant(&ins[vi], n, dm)).view();
                    apply_group_multi(&mut [(mv, &mut vv[..]), (Mat::of(&pv), &mut vtap[..])], xvi, n);
                }
            }
        }
        // Per-slot k/v convs, clips, norms, KV writes, and attention (each slot has its own ring/full KV and hist).
        let mut att = vec![0.0f32; n * qd];
        let (scale, win) = (1.0 / (hd as f32).sqrt(), if swa { h.window } else { 0 });
        let f = crate::fattn::Fattn::new(nh, nkv, hd, Some(scale), win);
        for t in 0..n {
            let st = &mut self.slot_pass[slots[t]][s];
            let (hk, rest) = st.hist.split_at_mut(3 * kvd);
            let (hv, _) = rest.split_at_mut(3 * kvd);
            convolve_snap(
                &mut kk[t * kvd..(t + 1) * kvd],
                1,
                kvd,
                &ly.k_conv,
                (!swa).then_some((&ktap[t * nkv * 4..(t + 1) * nkv * 4], nkv)),
                hk,
                None,
            );
            convolve_snap(
                &mut vv[t * kvd..(t + 1) * kvd],
                1,
                kvd,
                &ly.v_conv,
                (!swa).then_some((&vtap[t * nkv * 4..(t + 1) * nkv * 4], nkv)),
                hv,
                None,
            );
            let pos = positions[t] as usize;
            let tau = if swa { 1.0 } else { 1.0 + h.log_alpha * ((pos + 1) as f32 / h.log_floor).max(1.0).ln() };
            let qt = &mut q[t * qd..(t + 1) * qd];
            let rt = &mut rel[t * nh * nr..(t + 1) * nh * nr];
            for hh in 0..nh {
                let qh = &mut qt[hh * hd..(hh + 1) * hd];
                clip(qh, Some(&ly.q_clip[hh * hd..(hh + 1) * hd]), h.qk_clip);
                let rh = &mut rt[hh * nr..(hh + 1) * nr];
                clip(rh, Some(&ly.rel_clip[hh * nr..(hh + 1) * nr]), h.rel_clip);
                for v in qh.iter_mut().chain(rh.iter_mut()) {
                    *v *= tau;
                }
            }
            let kt = &mut kk[t * kvd..(t + 1) * kvd];
            let vt = &mut vv[t * kvd..(t + 1) * kvd];
            let mut vtmp = [0.0f32; 128];
            let mut vtmp_vec = Vec::new();
            for g in 0..nkv {
                clip(&mut kt[g * hd..(g + 1) * hd], None, h.qk_clip);
                let vh = &mut vt[g * hd..(g + 1) * hd];
                if hd <= vtmp.len() {
                    vtmp[..hd].copy_from_slice(vh);
                    rms(vh, &vtmp[..hd], h.eps);
                } else {
                    if vtmp_vec.len() != hd {
                        vtmp_vec.resize(hd, 0.0);
                    }
                    vtmp_vec.copy_from_slice(vh);
                    rms(vh, &vtmp_vec, h.eps);
                }
                st.kc.put_row(g, pos, hd, &kt[g * hd..(g + 1) * hd], vh);
            }
            let ex = crate::fattn::Extras {
                rel: &rel[t * nh * nr..(t + 1) * nh * nr],
                relb: &ly.rel_bias,
                nr,
                ext: h.extent,
                sink: &sink[t * nh..(t + 1) * nh],
            };
            f.run_block_ex(&st.kc, &q[t * qd..], qd, 1, positions[t], &mut att[t * qd..(t + 1) * qd], None, Some(&ex));
        }
        if n == 1 {
            for (a, g) in att[..qd].iter_mut().zip(&gate[..qd]) {
                *a *= crate::act::sigmoid(*g);
            }
        } else {
            let gp = SyncPtr::new(&mut att);
            each(n, &|t| {
                // SAFETY: item t owns token t's row of att
                let o = unsafe { gp.slice(t * qd, qd) };
                for (a, g) in o.iter_mut().zip(&gate[t * qd..(t + 1) * qd]) {
                    *a *= crate::act::sigmoid(*g);
                }
            });
        }
        let mut out = vec![0.0f32; n * dm];
        {
            let qatt = quant(&att, n, qd);
            if let Some(td) = tp_d {
                let mwo = dc.and_then(|d| d.out.as_ref()).map_or_else(|| td.out.as_mat(), OwnedMat::as_mat);
                apply_group_multi(&mut [(mwo, &mut out[..])], qatt.view(), n);
            } else {
                let two = t_("attn_output.weight")?;
                let mwo = dc.and_then(|d| d.out.as_ref()).map_or_else(|| Mat::of(&two), OwnedMat::as_mat);
                apply_group_multi(&mut [(mwo, &mut out[..])], qatt.view(), n);
            }
        }
        if let Some(tp_st) = self.tp.as_mut() {
            tp_st.comm.all_reduce_sum(&mut out)?;
        }
        for t in 0..n {
            let st = &mut self.slot_pass[slots[t]][s];
            let ha = &mut st.hist[6 * kvd..6 * kvd + 3 * dm];
            convolve_snap(&mut out[t * dm..(t + 1) * dm], 1, dm, &ly.attn_conv, None, ha, None);
        }
        if l.is_multiple_of(h.block) {
            blocks.push(std::mem::replace(x, out));
        } else {
            for (a, b) in x.iter_mut().zip(&out) {
                *a += b;
            }
        }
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
        let mut choice: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n];
        {
            let ne = h.n_expert;
            let mut score = vec![0.0f32; n * ne];
            if let Some(ref rq) = ly.router_q8 {
                let xq = quant(&xn, n, dm);
                apply_group_multi(&mut [(rq.as_mat(), &mut score[..])], xq.view(), n);
            } else {
                sgemm_nt_f32(&xn, dm, &ly.router, dm, &mut score, ne, n, ne, dm);
            }
            for t in 0..n {
                let row = &score[t * ne..(t + 1) * ne];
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
                choice[t] = lg.iter().map(|&(e, _, p)| (e, p / sum * h.w_scale)).collect();
            }
        }
        let tp_rw = self.tp.as_ref().map(|t| (t.rank, t.world));
        let keep_exp = |e: usize| tp_rw.is_none_or(|(r, world)| e % world == r);
        let mut moe = vec![0.0f32; n * dm];
        let (ff, ffp) = (h.d_ff, h.d_ff_pad);
        let (beta, lb) = (h.situ_beta, h.situ_lb);
        if n == 1
            && let Some(ec) = self.exp_cache.get(l)
        {
            let mut local_ids = [0usize; 32];
            let mut local_wgt = [0.0f32; 32];
            let mut k = 0usize;
            for &(e, wgt) in &choice[0] {
                if keep_exp(e) && k < local_ids.len() {
                    local_ids[k] = e;
                    local_wgt[k] = wgt;
                    k += 1;
                }
            }
            if k > 0 {
                let xq = quant(&xn, 1, dm);
                let xqv = xq.view();
                let mut y = crate::scratch::buf::<f32>("ink.moe_y", k * dm);
                let yp = SyncPtr::new(&mut y);
                let ids_ref = &local_ids[..k];
                // Single-sweep 1-barrier MoE: each core runs one expert's gate, up, SITU, quant, and down in L1.
                crate::pool::par_for_token(k, &|i| {
                    let tr = ec[ids_ref[i]].as_ref().expect("local expert in exp_cache");
                    let mut g = crate::scratch::buf::<f32>("ink.moe_g", ff);
                    let mut u = crate::scratch::buf::<f32>("ink.moe_u", ff);
                    let mut row = crate::scratch::buf::<f32>("ink.moe_row", ffp);
                    if ff < ffp {
                        row[ff..ffp].fill(0.0);
                    }
                    let gm = tr.gate.as_mat();
                    let um = tr.up.as_mat();
                    let dm_mat = tr.down.as_mat();
                    crate::moe::dot_rows(gm.ty, gm.data, gm.data.len() / gm.rows, xqv, &mut g);
                    crate::moe::dot_rows(um.ty, um.data, um.data.len() / um.rows, xqv, &mut u);
                    crate::act::situ_row(beta, lb, &g, &u, &mut row[..ff]);
                    let mut hq = Q8::new(ffp / QK);
                    kops::q8k_quantize(&row, hq.view_mut());
                    // SAFETY: item `i` owns expert `i`'s row of `y`.
                    let ys = unsafe { yp.slice(i * dm, dm) };
                    crate::moe::dot_rows(dm_mat.ty, dm_mat.data, dm_mat.data.len() / dm_mat.rows, hq.view(), ys);
                });
                for i in 0..k {
                    kops::axpy_f32(&mut moe, local_wgt[i], &y[i * dm..(i + 1) * dm]);
                }
            }
        } else {
            let mut users: Vec<Vec<usize>> = vec![Vec::new(); h.n_expert];
            for (t, c) in choice.iter().enumerate() {
                for &(e, _) in c {
                    users[e].push(t);
                }
            }
            let ids: Vec<u32> = (0..h.n_expert)
                .filter(|&e| keep_exp(e) && !users[e].is_empty())
                .map(|e| e as u32)
                .collect();
            if !ids.is_empty() {
                let mut jobs = Vec::with_capacity(ids.len());
                let mut g0 = 0;
                if let Some(ec) = self.exp_cache.get(l) {
                    for &e in &ids {
                        let tr = ec[e as usize].as_ref().expect("local expert in exp_cache");
                        let toks = users[e as usize].clone();
                        let k = toks.len();
                        jobs.push(crate::moe::EJob {
                            mats: [tr.gate.as_mat(), tr.up.as_mat(), tr.down.as_mat()],
                            toks,
                            g0,
                        });
                        g0 += k;
                    }
                } else {
                    let packs = self.w.experts_of(lw, ly.group, &ids)?;
                    for (i, &e) in ids.iter().enumerate() {
                        let (pk, pack) = packs[i];
                        let toks = users[e as usize].clone();
                        let k = toks.len();
                        jobs.push(crate::moe::EJob { mats: crate::moe::mats_of(pk, pack), toks, g0 });
                        g0 += k;
                    }
                }
                let all_fitq2 = jobs.iter().all(|j| j.mats.iter().all(|m| m.ty == kernels::TY_FITQ2));
                let mut metal_done = false;
                if n == 1 && all_fitq2 && kernels::fitq2::prefers_whole_matrix_dispatch() {
                    let mut parsed: Vec<(
                        kernels::fitq2::Fitq2View<'_>,
                        kernels::fitq2::Fitq2View<'_>,
                        kernels::fitq2::Fitq2View<'_>,
                        f32,
                    )> = Vec::with_capacity(jobs.len());
                    for (j, &e) in jobs.iter().zip(&ids) {
                        let e = e as usize;
                        let wgt = choice[0].iter().find(|c| c.0 == e).map_or(0.0, |c| c.1);
                        let gv = kernels::fitq2::Fitq2View::parse(j.mats[0].data).expect("FTQ2 gate");
                        let uv = kernels::fitq2::Fitq2View::parse(j.mats[1].data).expect("FTQ2 up");
                        let dv = kernels::fitq2::Fitq2View::parse(j.mats[2].data).expect("FTQ2 down");
                        parsed.push((gv, uv, dv, wgt));
                    }
                    let exp_refs: Vec<(
                        Option<&kernels::fitq2::Fitq2View<'_>>,
                        &kernels::fitq2::Fitq2View<'_>,
                        &kernels::fitq2::Fitq2View<'_>,
                        f32,
                    )> = parsed.iter().map(|(g, u, d, w)| (Some(g), u, d, *w)).collect();
                    metal_done = kernels::fitq2::fitq2_moe_m1_metal(
                        &xn[..dm],
                        dm,
                        ff,
                        0,
                        beta,
                        lb,
                        &exp_refs,
                        &mut moe[..dm],
                    );
                }
                if !metal_done {
                    let mut dall = vec![0.0f32; g0 * dm];
                    let situ = |g: &[f32], u: &[f32], hout: &mut [f32]| {
                        crate::act::situ_row(beta, lb, g, u, hout);
                    };
                    if all_fitq2 {
                        crate::moe::run_ejobs_fitq2_f32(situ, &jobs, &xn, dm, &mut dall);
                    } else {
                        let xq = quant(&xn, n, dm);
                        crate::moe::run_ejobs_with(false, situ, &jobs, xq.view(), dm / QK, dm, &mut dall);
                    }
                    let mut picks = vec![(0u32, 0.0f32); n * h.n_used];
                    for (j, &e) in jobs.iter().zip(&ids) {
                        let e = e as usize;
                        for (i, &t) in j.toks.iter().enumerate() {
                            if let Some((rank, &(_, wgt))) = choice[t].iter().enumerate().find(|(_, c)| c.0 == e) {
                                picks[t * h.n_used + rank] = ((j.g0 + i) as u32, wgt);
                            }
                        }
                    }
                    let nu = h.n_used;
                    let mp = SyncPtr::new(&mut moe);
                    each(n, &|t| {
                        // SAFETY: item t owns token t's row of moe.
                        let dst = unsafe { mp.slice(t * dm, dm) };
                        for rank in 0..nu {
                            let (row, wgt) = picks[t * nu + rank];
                            let ri = row as usize;
                            if wgt != 0.0 {
                                kops::axpy_f32(dst, wgt, &dall[ri * dm..(ri + 1) * dm]);
                            }
                        }
                    });
                }
            }
        }
        if let Some(tp_st) = self.tp.as_mut() {
            tp_st.comm.all_reduce_sum(&mut moe)?;
        }
        for t in 0..n {
            let st = &mut self.slot_pass[slots[t]][s];
            let hf = &mut st.hist[6 * kvd + 3 * dm..];
            convolve_snap(&mut moe[t * dm..(t + 1) * dm], 1, dm, &ly.ffn_conv, None, hf, None);
        }
        for (a, b) in x.iter_mut().zip(&moe) {
            *a += b;
        }
        Ok(())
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if self.metal_state_dirty_gpu
            && let Some(g) = self.metal_graph.as_ref()
        {
            let mut out = Vec::with_capacity(self.conv_state_len());
            for (s, p) in self.pass.iter().enumerate() {
                let start = out.len();
                out.resize(start + p.hist.len(), 0.0);
                g.sync_conv_from_gpu(s, &mut out[start..]);
            }
            return out;
        }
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            let hi = self.metal_max_pos_written.max(self.metal_gpu_kv_hi).max(self.metal_kv_dirty_hi).min(self.n_ctx as usize);
            self.metal_conv_dirty_cpu = true;
            if hi > 0 {
                self.metal_state_dirty_cpu = true;
                self.metal_kv_dirty_lo = 0;
                self.metal_kv_dirty_hi = self.metal_kv_dirty_hi.max(hi);
            }
            self.metal_state_dirty_gpu = false;
            self.metal_gpu_kv_lo = usize::MAX;
            self.metal_gpu_kv_hi = 0;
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
        if self.is_tp_rank0() {
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_FWD,
                pos0,
                flags: 1 | 2 | 8,
                tokens: tokens.to_vec(),
            })?;
        }
        let total = self.n_calls();
        let stride = self.conv_state_len();
        if snaps.len() < tokens.len() * stride {
            return err("verify_with_snaps: snapshot buffer too small");
        }
        self.forward_range_snaps_local(
            tokens,
            pos0,
            None,
            0,
            total,
            HeadMode::FullLogits(logits, true),
            Some((snaps, stride)),
        )?;
        Ok(())
    }

    /// Greedy speculative verification returning argmax token IDs (`tokens.len() * 8` bytes over RDMA in TP=2)
    /// while recording per-position full `conv_state` snapshots for exact rollback via [`commit_verify_snap`].
    pub fn verify_argmax_with_snaps(
        &mut self,
        tokens: &[u32],
        pos0: u32,
        snaps: &mut [f32],
    ) -> Result<Vec<u32>> {
        if self.is_tp_rank0() {
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_FWD,
                pos0,
                flags: 1 | 2 | 4 | 8,
                tokens: tokens.to_vec(),
            })?;
        }
        let total = self.n_calls();
        let stride = self.conv_state_len();
        if snaps.len() < tokens.len() * stride {
            return err("verify_argmax_with_snaps: snapshot buffer too small");
        }
        let mut ids = Vec::with_capacity(tokens.len());
        self.forward_range_snaps_local(
            tokens,
            pos0,
            None,
            0,
            total,
            HeadMode::Argmax(&mut ids, true),
            Some((snaps, stride)),
        )?;
        Ok(ids)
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
        let (nkv, hd) = (self.nkv_local, self.h.head_dim);
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if self.metal_state_dirty_gpu
            && let Some(g) = self.metal_graph.as_ref()
        {
            let mut b = Vec::new();
            b.extend((npos as u32).to_le_bytes());
            b.extend((conv.len() as u32).to_le_bytes());
            for x in conv {
                b.extend(x.to_le_bytes());
            }
            for (s, p) in self.pass.iter().enumerate() {
                let rows = self.kept_rows(s, npos);
                let mut kc = p.kc.clone();
                Self::pull_gpu_kv_into(nkv, hd, g, s, rows.start, rows.end, &mut kc);
                for which in [false, true] {
                    for g_h in 0..nkv {
                        for q in rows.clone() {
                            kc.put_row_bytes(g_h, q, hd, which, &mut b);
                        }
                    }
                }
            }
            return b;
        }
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
        let (nkv, hd) = (self.nkv_local, self.h.head_dim);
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
        self.mark_metal_cpu_dirty_range(0, npos);
        Ok(())
    }

    /// Forgets the sequence: every pass's convolution state back to zeros (keys and values are overwritten as the
    /// positions are read again).
    pub fn reset(&mut self) {
        if self.is_tp_rank0() {
            let _ = self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_RESET,
                pos0: u32::MAX,
                flags: 0,
                tokens: Vec::new(),
            });
        }
        self.reset_local();
    }

    fn reset_local(&mut self) {
        for p in &mut self.pass {
            p.hist.fill(0.0);
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        {
            if let Some(g) = self.metal_graph.as_mut() {
                g.clear_state();
            }
            self.metal_state_dirty_cpu = false;
            self.metal_conv_dirty_cpu = false;
            self.metal_kv_dirty_lo = usize::MAX;
            self.metal_kv_dirty_hi = 0;
            self.metal_state_dirty_gpu = false;
            self.metal_gpu_kv_lo = usize::MAX;
            self.metal_gpu_kv_hi = 0;
        }
    }

    /// Runs `tokens` without computing the output head (skips the 492 MB head GEMM and collective on prefill blocks).
    pub fn forward_no_logits(&mut self, tokens: &[u32], pos0: u32) -> Result<()> {
        if self.is_tp_rank0() {
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_FWD,
                pos0,
                flags: 0,
                tokens: tokens.to_vec(),
            })?;
        }
        let total = self.n_calls();
        self.forward_range_snaps_local(tokens, pos0, None, 0, total, HeadMode::None, None)?;
        Ok(())
    }

    /// Greedy forward pass returning only the last row's argmax token ID (8 bytes over RDMA in TP=2).
    pub fn forward_argmax(&mut self, tokens: &[u32], pos0: u32) -> Result<u32> {
        if self.is_tp_rank0() {
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_FWD,
                pos0,
                flags: 1 | 4,
                tokens: tokens.to_vec(),
            })?;
        }
        let total = self.n_calls();
        let mut ids = Vec::with_capacity(1);
        self.forward_range_snaps_local(tokens, pos0, None, 0, total, HeadMode::Argmax(&mut ids, false), None)?;
        ids.into_iter().next().ok_or_else(|| format::Error("forward_argmax: missing argmax output".into()))
    }

    /// n tokens at positions pos0.. (1 to BLOCK_MAX of them; the convolution state must be the one after position
    /// pos0 - 1, as it is when the sequence is read in order, or put back by set_conv_state): writes the
    /// logits of the last one (or of all n when `all` is set, n x n_vocab) into logits.
    pub fn forward(&mut self, tokens: &[u32], pos0: u32, logits: &mut [f32], all: bool) -> Result<()> {
        if self.is_tp_rank0() {
            self.tp.as_mut().unwrap().comm.send_cmd(&crate::tp::TpCmd {
                op: crate::tp::OP_FWD,
                pos0,
                flags: 1 | if all { 2 } else { 0 },
                tokens: tokens.to_vec(),
            })?;
        }
        let total = self.n_calls();
        self.forward_range_snaps_local(tokens, pos0, None, 0, total, HeadMode::FullLogits(logits, all), None)?;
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
        let mode = match out {
            Some((lg, all)) => HeadMode::FullLogits(lg, all),
            None => HeadMode::None,
        };
        self.forward_range_snaps_local(tokens, pos0, carry, from, to, mode, None)
    }

    /// Worker loop (`misfit-run <model> serve-tp`) for Inkling 2 Mini TP=2 rank 1.
    pub fn serve_tp_worker(&mut self) -> Result<()> {
        if self.tp.is_none() || self.is_tp_rank0() {
            return err("inkling serve_tp_worker requires TORC_TP_WORLD=2 and TORC_TP_RANK=1");
        }
        let (rank, world) = self.tp.as_ref().map(|t| (t.rank, t.world)).unwrap();
        eprintln!("misfit-run: Inkling 2 TP rank {rank}/{world} worker ready");
        let nv = self.h.n_vocab;
        let total = self.n_calls();
        let stride = self.conv_state_len();
        let mut dummy_logits: Vec<f32> = Vec::new();
        let mut dummy_ids: Vec<u32> = Vec::new();
        loop {
            let cmd = self.tp.as_mut().unwrap().comm.recv_cmd()?;
            match cmd.op {
                crate::tp::OP_FWD => {
                    let want_logits = (cmd.flags & 1) != 0;
                    let all_logits = (cmd.flags & 2) != 0;
                    let argmax_only = (cmd.flags & 4) != 0;
                    let with_snaps = (cmd.flags & 8) != 0;
                    let mut snaps_opt = if with_snaps {
                        let mut s = std::mem::take(&mut self.tp.as_mut().unwrap().verify_snaps);
                        let need = cmd.tokens.len() * stride;
                        if s.len() < need {
                            s.resize(need, 0.0);
                        }
                        Some(s)
                    } else {
                        None
                    };
                    let mode = if !want_logits {
                        HeadMode::None
                    } else if argmax_only {
                        HeadMode::Argmax(&mut dummy_ids, all_logits)
                    } else {
                        let need = if all_logits { cmd.tokens.len() * nv } else { nv };
                        if dummy_logits.len() < need {
                            dummy_logits.resize(need, 0.0);
                        }
                        HeadMode::FullLogits(&mut dummy_logits[..need], all_logits)
                    };
                    let res = {
                        let snap_arg = snaps_opt.as_deref_mut().map(|b| (b, stride));
                        self.forward_range_snaps_local(&cmd.tokens, cmd.pos0, None, 0, total, mode, snap_arg)
                    };
                    if let Some(s) = snaps_opt {
                        self.tp.as_mut().unwrap().verify_snaps = s;
                    }
                    res?;
                }
                crate::tp::OP_VERIFY_COMMIT => {
                    let acc = cmd.pos0 as usize;
                    let off = acc * stride;
                    let snap = {
                        let tp_st = self.tp.as_ref().unwrap();
                        if off + stride > tp_st.verify_snaps.len() {
                            return err("inkling tp: OP_VERIFY_COMMIT snapshot out of range");
                        }
                        tp_st.verify_snaps[off..off + stride].to_vec()
                    };
                    self.set_conv_state(&snap)?;
                }
                crate::tp::OP_RESET => {
                    if cmd.flags == 1 {
                        self.reset_slot_local(cmd.pos0 as usize);
                    } else {
                        self.reset_local();
                    }
                }
                crate::tp::OP_MARK_SAVE => {
                    let mark_id = cmd.pos0 as usize;
                    let st = self.conv_state();
                    let tp_st = self.tp.as_mut().unwrap();
                    if tp_st.marks.len() <= mark_id {
                        tp_st.marks.resize(mark_id + 1, None);
                    }
                    tp_st.marks[mark_id] = Some(st);
                }
                crate::tp::OP_MARK_LOAD => {
                    let mark_id = cmd.pos0 as usize;
                    let st = self
                        .tp
                        .as_ref()
                        .unwrap()
                        .marks
                        .get(mark_id)
                        .and_then(|o| o.clone())
                        .ok_or_else(|| format::Error(format!("inkling tp: OP_MARK_LOAD missing mark {mark_id}")))?;
                    self.set_conv_state(&st)?;
                }
                crate::tp::OP_SLOT_SWAP => {
                    let slot_id = cmd.pos0 as usize;
                    let slot_ctx = cmd.flags.max(2048);
                    self.ensure_slots(slot_id + 1, slot_ctx);
                    self.swap_slot_local(slot_id, slot_ctx)?;
                }
                crate::tp::OP_BATCH_FWD => {
                    let b = cmd.pos0 as usize;
                    let want_logits = (cmd.flags & 0x8000_0000) != 0;
                    let slot_ctx = (cmd.flags & 0x7FFF_FFFF).max(2048);
                    if cmd.tokens.len() != 3 * b {
                        return err("inkling tp: OP_BATCH_FWD bad payload length");
                    }
                    let slot_ids: Vec<usize> = cmd.tokens[0..b].iter().map(|&x| x as usize).collect();
                    let positions = &cmd.tokens[b..2 * b];
                    let toks = &cmd.tokens[2 * b..3 * b];
                    let max_slot = slot_ids.iter().copied().max().unwrap_or(0) + 1;
                    self.ensure_slots(max_slot, slot_ctx);
                    if want_logits {
                        let need = b * nv;
                        if dummy_logits.len() < need {
                            dummy_logits.resize(need, 0.0);
                        }
                        self.forward_batch_slots_local(
                            &slot_ids,
                            toks,
                            positions,
                            HeadMode::FullLogits(&mut dummy_logits[..need], true),
                        )?;
                    } else {
                        self.forward_batch_slots_local(
                            &slot_ids,
                            toks,
                            positions,
                            HeadMode::Argmax(&mut dummy_ids, true),
                        )?;
                    }
                }
                crate::tp::OP_SHUTDOWN => return Ok(()),
                other => return err(format!("inkling tp: unexpected opcode {other}")),
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_range_snaps_local(
        &mut self,
        tokens: &[u32],
        pos0: u32,
        carry: Option<Carry>,
        from: usize,
        to: usize,
        mut head_mode: HeadMode<'_>,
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
            #[cfg(all(target_os = "macos", feature = "metal"))]
            if from == 0 {
                if let Some(g) = self.metal_graph.as_mut() {
                    g.clear_state();
                }
                self.metal_state_dirty_cpu = false;
                self.metal_conv_dirty_cpu = false;
                self.metal_kv_dirty_lo = usize::MAX;
                self.metal_kv_dirty_hi = 0;
                self.metal_state_dirty_gpu = false;
                self.metal_gpu_kv_lo = usize::MAX;
                self.metal_gpu_kv_hi = 0;
            }
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if n == 1
            && from == 0
            && to == total
            && self.tp.is_none()
            && self.head_2s.is_none()
            && self.rabitq_head.is_none()
            && self.dcap.is_none()
            && snaps.is_none()
            && self.slot_pass.is_empty()
            && kernels::fitq2::prefers_whole_matrix_dispatch()
            && !crate::switches::is("TORC_METAL_GRAPH", "0")
            && (pos0 as usize) < (self.n_ctx as usize)
        {
            if !self.metal_graph_tried {
                self.metal_graph_tried = true;
                self.metal_graph = self.try_build_metal_graph();
            }
            if self.metal_graph.is_some() {
                if self.metal_state_dirty_cpu || self.metal_conv_dirty_cpu {
                    self.sync_cpu_to_metal();
                }
                let emb = self.w.need("token_embd.weight")?;
                let tok = tokens[0];
                if tok as usize >= h.n_vocab {
                    return err("token out of range");
                }
                let rb = emb.row_bytes();
                let mut row = vec![0.0f32; emb.shape().0];
                kops::dequantize(emb.t.ty, &emb.data[tok as usize * rb..(tok as usize + 1) * rb], &mut row);
                let mut x_in = vec![0.0f32; dm];
                rms_norm(&mut x_in, &row[..dm], &self.tok_norm, h.eps);
                let mut g = self.metal_graph.take().unwrap();
                let res = match head_mode {
                    HeadMode::None => g.step_mode(&x_in, pos0, 0, None),
                    HeadMode::FullLogits(ref mut logits, _) => {
                        if logits.len() < h.n_vocab {
                            self.metal_graph = Some(g);
                            return err("logits buffer too small");
                        }
                        g.step_mode(&x_in, pos0, 1, Some(&mut logits[..h.n_vocab]))
                    }
                    HeadMode::Argmax(ref mut out_ids, _) => {
                        g.step_mode(&x_in, pos0, 2, None).map(|id_opt| {
                            if let Some(id) = id_opt {
                                out_ids.clear();
                                out_ids.push(id);
                            }
                            id_opt
                        })
                    }
                };
                self.metal_graph = Some(g);
                match res {
                    Ok(_) => {
                        self.metal_state_dirty_gpu = true;
                        let p0 = pos0 as usize;
                        self.metal_gpu_kv_lo = self.metal_gpu_kv_lo.min(p0);
                        self.metal_gpu_kv_hi = self.metal_gpu_kv_hi.max(p0 + 1);
                        self.metal_max_pos_written = self.metal_max_pos_written.max(p0 + 1);
                        return Ok(None);
                    }
                    Err(e) => {
                        eprintln!("inkling metal-graph: step failed ({e}); disabling graph and falling back to CPU");
                        self.metal_graph = None;
                    }
                }
            }
        }
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if self.metal_state_dirty_gpu {
            self.sync_metal_to_cpu();
        }
        let emb = self.w.need("token_embd.weight")?;
        let rb = emb.row_bytes();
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
        #[cfg(all(target_os = "macos", feature = "metal"))]
        if self.metal_graph.is_some() {
            self.mark_metal_cpu_dirty_range(pos0 as usize, pos0 as usize + n);
        }
        if to < total {
            return Ok(Some(c));
        }
        let want_final_tap = self.dcap.as_ref().is_some_and(|(ls, _, _)| ls.binary_search(&(total as u32)).is_ok());
        let has_head = !matches!(head_mode, HeadMode::None);
        if !has_head && !want_final_tap {
            return Ok(None);
        }
        // the output: the mix, the norm, the head, the soft cap
        let mut lap = crate::Laps::start(&PROF);
        let want_all = match &head_mode {
            HeadMode::FullLogits(_, a) | HeadMode::Argmax(_, a) => *a,
            HeadMode::None => false,
        };
        let first = if want_all || want_final_tap { 0 } else { n - 1 };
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
        if !has_head {
            lap.lap(0);
            return Ok(None);
        }
        let xo_head = if want_all { &xo[..] } else { &xo[(m_all - 1) * dm..] };
        let m = if want_all { n } else { 1 };
        eval_ink_head(&h, &self.w, self.tp.as_mut(), self.head_2s.as_mut(), self.rabitq_head.as_mut(), xo_head, m, head_mode)?;
        lap.lap(0);
        Ok(None)
    }

    /// Layer pass `s` (on layer `l`'s weights) over the block's streams `x`, with the pass before's messages (n x 4
    /// x d_model: for the query, the keys, the values and the experts) where it is a later pass of a looped layer.
    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn mark_metal_cpu_dirty_range(&mut self, lo: usize, hi: usize) {
        self.metal_state_dirty_cpu = true;
        self.metal_conv_dirty_cpu = true;
        self.metal_kv_dirty_lo = self.metal_kv_dirty_lo.min(lo);
        self.metal_kv_dirty_hi = self.metal_kv_dirty_hi.max(hi);
        self.metal_max_pos_written = self.metal_max_pos_written.max(hi);
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn mark_metal_cpu_dirty_all(&mut self, ctx_len: usize) {
        self.metal_state_dirty_cpu = true;
        self.metal_conv_dirty_cpu = true;
        self.metal_kv_dirty_lo = 0;
        self.metal_kv_dirty_hi = ctx_len;
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn pull_gpu_kv_into(
        nkv: usize,
        hd: usize,
        g: &kernels::metal::MetalInkGraph,
        s: usize,
        lo: usize,
        hi: usize,
        kc: &mut crate::attn::KvCache,
    ) {
        if hi <= lo {
            return;
        }
        let cap = kc.cap;
        let mut p = if kc.ring && hi > lo + cap { hi - cap } else { lo };
        let hi_c = hi.min(if kc.ring { p + cap } else { cap });
        let mut k16_buf = Vec::new();
        let mut v16_buf = Vec::new();
        let mut kf = vec![0.0f32; hd];
        let mut vf = vec![0.0f32; hd];
        while p < hi_c {
            let slot0 = if kc.ring { p % cap } else { p };
            let chunk = (hi_c - p).min(cap - slot0);
            let need = nkv * chunk * hd;
            k16_buf.resize(need, 0);
            v16_buf.resize(need, 0);
            g.sync_kv_range_from_gpu(s, slot0, chunk, &mut k16_buf, &mut v16_buf);
            for gh in 0..nkv {
                for j in 0..chunk {
                    let off = (gh * chunk + j) * hd;
                    for d in 0..hd {
                        kf[d] = kernels::f16_to_f32(k16_buf[off + d]);
                        vf[d] = kernels::f16_to_f32(v16_buf[off + d]);
                    }
                    kc.put_row(gh, p + j, hd, &kf, &vf);
                }
            }
            p += chunk;
        }
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn sync_metal_to_cpu(&mut self) {
        if !self.metal_state_dirty_gpu {
            return;
        }
        let Some(g) = self.metal_graph.take() else {
            self.metal_state_dirty_gpu = false;
            return;
        };
        let lo = self.metal_gpu_kv_lo;
        let hi = self.metal_gpu_kv_hi;
        for s in 0..self.pass.len() {
            g.sync_conv_from_gpu(s, &mut self.pass[s].hist);
            if hi > lo {
                Self::pull_gpu_kv_into(self.nkv_local, self.h.head_dim, &g, s, lo, hi, &mut self.pass[s].kc);
            }
        }
        self.metal_graph = Some(g);
        self.metal_state_dirty_gpu = false;
        self.metal_gpu_kv_lo = usize::MAX;
        self.metal_gpu_kv_hi = 0;
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn sync_cpu_to_metal(&mut self) {
        let Some(mut g) = self.metal_graph.take() else {
            return;
        };
        let nkv = self.nkv_local;
        let hd = self.h.head_dim;
        let do_kv = self.metal_state_dirty_cpu && self.metal_kv_dirty_hi > self.metal_kv_dirty_lo;
        let lo = self.metal_kv_dirty_lo;
        let hi = self.metal_kv_dirty_hi;
        let mut k16_buf = Vec::new();
        let mut v16_buf = Vec::new();
        for (s, p) in self.pass.iter().enumerate() {
            if self.metal_conv_dirty_cpu {
                g.sync_conv_to_gpu(s, &p.hist);
            }
            if do_kv {
                let kc = &p.kc;
                let cap = kc.cap;
                let mut pos = if kc.ring && hi > lo + cap { hi - cap } else { lo };
                let hi_c = hi.min(if kc.ring { pos + cap } else { cap });
                while pos < hi_c {
                    let slot0 = if kc.ring { pos % cap } else { pos };
                    let chunk = (hi_c - pos).min(cap - slot0);
                    let need = nkv * chunk * hd;
                    k16_buf.resize(need, 0);
                    v16_buf.resize(need, 0);
                    let fmt = kc.fmt();
                    for gh in 0..nkv {
                        for j in 0..chunk {
                            let sl = if kc.ring { (pos + j) % cap } else { pos + j };
                            let r = gh * cap + sl;
                            let src_at = r * hd;
                            let dst_at = (gh * chunk + j) * hd;
                            match fmt {
                                crate::attn::KvFmt::I8 => {
                                    let ks = kc.k_scale[r];
                                    let vs = kc.v_scale[r];
                                    for d in 0..hd {
                                        k16_buf[dst_at + d] = kernels::q8k::f32_to_f16(kc.k[src_at + d] as f32 * ks);
                                        v16_buf[dst_at + d] = kernels::q8k::f32_to_f16(kc.v[src_at + d] as f32 * vs);
                                    }
                                }
                                crate::attn::KvFmt::I16 => {
                                    let ks = kc.k_scale[r];
                                    let vs = kc.v_scale[r];
                                    for d in 0..hd {
                                        k16_buf[dst_at + d] = kernels::q8k::f32_to_f16(kc.k16[src_at + d] as f32 * ks);
                                        v16_buf[dst_at + d] = kernels::q8k::f32_to_f16(kc.v16[src_at + d] as f32 * vs);
                                    }
                                }
                                crate::attn::KvFmt::F32 => {
                                    for d in 0..hd {
                                        k16_buf[dst_at + d] = kernels::q8k::f32_to_f16(kc.k32[src_at + d]);
                                        v16_buf[dst_at + d] = kernels::q8k::f32_to_f16(kc.v32[src_at + d]);
                                    }
                                }
                            }
                        }
                    }
                    g.sync_kv_range_to_gpu(s, slot0, chunk, &k16_buf, &v16_buf);
                    pos += chunk;
                }
            }
        }
        self.metal_graph = Some(g);
        self.metal_state_dirty_cpu = false;
        self.metal_conv_dirty_cpu = false;
        self.metal_kv_dirty_lo = usize::MAX;
        self.metal_kv_dirty_hi = 0;
    }

    #[cfg(all(target_os = "macos", feature = "metal"))]
    fn try_build_metal_graph(&self) -> Option<kernels::metal::MetalInkGraph> {
        use kernels::metal::{MetalFitq2MatDesc, MetalInkConfig, MetalInkExpertDesc, MetalInkGraph, MetalInkLayerDesc, MetalInkMatRef};
        if self.tp.is_some() || !self.dense_cache.is_empty() || !self.exp_cache.is_empty() {
            return None;
        }
        let h = &self.h;
        if h.n_expert > 256 || !h.d_model.is_multiple_of(128) || !h.d_ff.is_multiple_of(128) || h.head_dim != 128 {
            eprintln!("inkling metal-graph: skip (unsupported shape dm={} ff={} ne={} hd={})", h.d_model, h.d_ff, h.n_expert, h.head_dim);
            return None;
        }
        let use_exp = crate::switches::is("TORC_FITQ2_METAL_EXPAND", "1");
        let head = self.w.need("output.weight").ok()?;
        if head.t.ty != 8u32 {
            eprintln!("inkling metal-graph: skip (output.weight ty={} != Q8_0)", head.t.ty);
            return None;
        }
        let prep_mat = |lw: u32, name: &str| -> Option<MetalFitq2MatDesc> {
            let t = self.w.layer(lw, name).ok()?;
            if t.t.ty != kernels::TY_FITQ2 {
                return None;
            }
            let view = kernels::fitq2::Fitq2View::parse(t.data)?;
            MetalInkGraph::prepare_mat_desc(&view, use_exp).ok()
        };
        let t0 = std::time::Instant::now();
        let mut layer_descs = Vec::with_capacity(h.n_layer);
        let mut all_exp_descs: Vec<Vec<MetalInkExpertDesc>> = Vec::with_capacity(h.n_layer);
        for l in 0..h.n_layer {
            let lw = l as u32;
            let ly = &self.layers[l];
            let q = prep_mat(lw, "attn_q.weight")?;
            let k = prep_mat(lw, "attn_k.weight")?;
            let v = prep_mat(lw, "attn_v.weight")?;
            let gate = prep_mat(lw, "attn_gate.weight")?;
            let out = prep_mat(lw, "attn_output.weight")?;
            let rel_t = self.w.layer(lw, "attn_rel.weight").ok()?;
            let sink_t = self.w.layer(lw, "attn_sink_proj.weight").ok()?;
            if rel_t.t.ty != 8u32 || sink_t.t.ty != 8u32 {
                return None;
            }
            let (ktap_ptr, ktap_bytes, vtap_ptr, vtap_bytes) = if h.swa[l] {
                (std::ptr::null(), 0, std::ptr::null(), 0)
            } else {
                let kt = self.w.layer(lw, "attn_k_conv_proj.weight").ok()?;
                let vt = self.w.layer(lw, "attn_v_conv_proj.weight").ok()?;
                if kt.t.ty != 8u32 || vt.t.ty != 8u32 {
                    return None;
                }
                (kt.data.as_ptr(), kt.data.len(), vt.data.as_ptr(), vt.data.len())
            };
            let mut min_addr = usize::MAX;
            let mut max_end = 0usize;
            for e in 0..h.n_expert {
                let (pk, _) = self.w.expert(ly.group, e as u32).ok()?;
                let a = pk.as_ptr() as usize;
                let end = a + pk.len();
                if a < min_addr { min_addr = a; }
                if end > max_end { max_end = end; }
            }
            let mut exp_vec = Vec::with_capacity(h.n_expert);
            let make_ref = |bytes: &[u8]| -> Option<MetalInkMatRef> {
                let view = kernels::fitq2::Fitq2View::parse(bytes)?;
                let tiles_addr = view.tiles_bytes.as_ptr() as usize;
                let srow_addr = view.srow_f32.as_ptr() as usize;
                let mut flags = 0i32;
                let suh_off = if let Some(s) = view.suh_bits {
                    flags |= 1;
                    (s.as_ptr() as usize - min_addr) as u64
                } else {
                    0
                };
                let svh_off = if let Some(s) = view.svh_bits {
                    flags |= 2;
                    (s.as_ptr() as usize - min_addr) as u64
                } else {
                    0
                };
                let zero_off = if let Some(s) = view.svh_zero {
                    flags |= 4;
                    (s.as_ptr() as usize - min_addr) as u64
                } else {
                    0
                };
                Some(MetalInkMatRef {
                    tiles_off: (tiles_addr - min_addr) as u64,
                    srow_off: (srow_addr - min_addr) as u64,
                    suh_off,
                    svh_off,
                    zero_off,
                    code_idx: view.code_idx as i32,
                    words_per_tile: view.words_per_tile as i32,
                    centre_x2: view.centre_x2,
                    rot_in: view.rot_in as i32,
                    rot_out: view.rot_out as i32,
                    flags,
                    unit: view.unit,
                    _pad: 0,
                })
            };
            for e in 0..h.n_expert {
                let (pk, pack) = self.w.expert(ly.group, e as u32).ok()?;
                if pack.gate.ty != kernels::TY_FITQ2
                    || pack.up.ty != kernels::TY_FITQ2
                    || pack.down.ty != kernels::TY_FITQ2
                {
                    return None;
                }
                let mats = crate::moe::mats_of(pk, pack);
                exp_vec.push(MetalInkExpertDesc {
                    gate: make_ref(mats[0].data)?,
                    up: make_ref(mats[1].data)?,
                    down: make_ref(mats[2].data)?,
                });
            }
            all_exp_descs.push(exp_vec);
            let mut in_norm_ptrs = [std::ptr::null(); 3];
            for (i, n) in ly.in_norm.iter().enumerate().take(3) {
                in_norm_ptrs[i] = n.as_ptr();
            }
            let (msg_q, c_down, c_gain, c_forg) = if let Some(ref lp) = ly.looped {
                (
                    lp.msg_query.as_ptr(),
                    [lp.ctrl[0].down.as_ptr(), lp.ctrl[1].down.as_ptr(), lp.ctrl[2].down.as_ptr(), lp.ctrl[3].down.as_ptr()],
                    [lp.ctrl[0].gain.as_ptr(), lp.ctrl[1].gain.as_ptr(), lp.ctrl[2].gain.as_ptr(), lp.ctrl[3].gain.as_ptr()],
                    [lp.ctrl[0].forget.as_ptr(), lp.ctrl[1].forget.as_ptr(), lp.ctrl[2].forget.as_ptr(), lp.ctrl[3].forget.as_ptr()],
                )
            } else {
                (std::ptr::null(), [std::ptr::null(); 4], [std::ptr::null(); 4], [std::ptr::null(); 4])
            };
            layer_descs.push(MetalInkLayerDesc {
                swa: if h.swa[l] { 1 } else { 0 },
                looped: if ly.looped.is_some() { 1 } else { 0 },
                n_in_norm: ly.in_norm.len() as i32,
                n_attn_query: (ly.attn_query.len() / h.d_model) as i32,
                q,
                k,
                v,
                gate,
                out,
                rel_ptr: rel_t.data.as_ptr(),
                rel_bytes: rel_t.data.len(),
                sink_ptr: sink_t.data.as_ptr(),
                sink_bytes: sink_t.data.len(),
                ktap_ptr,
                ktap_bytes,
                vtap_ptr,
                vtap_bytes,
                in_norm: in_norm_ptrs,
                ffn_norm: ly.ffn_norm.as_ptr(),
                q_clip: ly.q_clip.as_ptr(),
                rel_clip: ly.rel_clip.as_ptr(),
                rel_bias: ly.rel_bias.as_ptr(),
                k_conv: ly.k_conv.as_ptr(),
                v_conv: ly.v_conv.as_ptr(),
                attn_conv: ly.attn_conv.as_ptr(),
                ffn_conv: ly.ffn_conv.as_ptr(),
                attn_query: if ly.attn_query.is_empty() { std::ptr::null() } else { ly.attn_query.as_ptr() },
                ffn_query: ly.ffn_query.as_ptr(),
                router: ly.router.as_ptr(),
                pick_bias: ly.pick_bias.as_ptr(),
                msg_query: msg_q,
                ctrl_down: c_down,
                ctrl_gain: c_gain,
                ctrl_forget: c_forg,
                exp_base_ptr: min_addr as *const core::ffi::c_void,
                exp_base_len: max_end - min_addr,
                experts_ptr: all_exp_descs[l].as_ptr(),
            });
        }
        let pass_caps: Vec<i32> = self.pass.iter().map(|p| p.kc.cap as i32).collect();
        let mut pass_layers = vec![0i32; h.n_pass];
        let mut pass_loops = vec![-1i32; h.n_pass];
        for ci in 0..self.n_calls() {
            let (s, l, lp) = self.call(ci);
            pass_layers[s] = l as i32;
            pass_loops[s] = lp.map_or(-1, |v| v as i32);
        }
        let cfg = MetalInkConfig {
            n_layer: h.n_layer as i32,
            n_pass: h.n_pass as i32,
            dm: h.d_model as i32,
            n_head: h.n_head as i32,
            n_head_kv: h.n_head_kv as i32,
            head_dim: h.head_dim as i32,
            n_vocab: h.n_vocab as i32,
            n_vocab_pad: head.shape().1 as i32,
            window: h.window as i32,
            n_expert: h.n_expert as i32,
            n_used: h.n_used as i32,
            d_ff: h.d_ff as i32,
            block: h.block as i32,
            n_rel: h.n_rel as i32,
            extent: h.extent as i32,
            loop_start: h.loop_start as i32,
            loop_end: h.loop_end as i32,
            loop_count: h.loop_count as i32,
            rank: h.rank as i32,
            use_expanded: if use_exp { 1 } else { 0 },
            eps: h.eps,
            qk_clip: h.qk_clip,
            rel_clip: h.rel_clip,
            log_floor: h.log_floor,
            log_alpha: h.log_alpha,
            situ_beta: h.situ_beta,
            situ_lb: h.situ_lb,
            w_scale: h.w_scale,
            softcap: h.softcap,
            out_norm_ptr: self.out_norm.as_ptr(),
            out_query_ptr: self.out_query.as_ptr(),
            out_head_q8_ptr: head.data.as_ptr(),
            out_head_q8_bytes: head.data.len(),
            pass_cap_ptr: pass_caps.as_ptr(),
            pass_layer_ptr: pass_layers.as_ptr(),
            pass_loop_ptr: pass_loops.as_ptr(),
        };
        match MetalInkGraph::create(&cfg, &layer_descs) {
            Ok(g) => {
                eprintln!(
                    "inkling metal-graph: ready ({} layers, {} passes, dense_expand={}, ctx={}, {:.2} s)",
                    h.n_layer,
                    h.n_pass,
                    use_exp,
                    self.n_ctx,
                    t0.elapsed().as_secs_f64()
                );
                Some(g)
            }
            Err(e) => {
                eprintln!("inkling metal-graph: create failed ({e}); using legacy path");
                None
            }
        }
    }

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
        let (dm, hd, nh, nkv) = (h.d_model, h.head_dim, self.nh_local, self.nkv_local);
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
            if n == 1 {
                let mut tmp = crate::scratch::buf::<f32>("ink.norm_tmp", dm);
                tmp.copy_from_slice(&v[..dm]);
                rms_norm(&mut v[..dm], &tmp, wn, h.eps);
            } else {
                let vp = SyncPtr::new(v);
                each(n, &|t| {
                    // SAFETY: item t owns token t's row
                    let r = unsafe { vp.slice(t * dm, dm) };
                    let mut tmp = crate::scratch::buf::<f32>("ink.norm_tmp", dm);
                    tmp.copy_from_slice(r);
                    rms_norm(r, &tmp, wn, h.eps);
                });
            }
        }
        let mut qs: Vec<Option<Q8>> = (0..ins.len()).map(|_| None).collect();
        let dc = self.dense_cache.get(l);
        let tp_d = self.tp.as_ref().map(|t| &t.dense[l]);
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
            if let Some(td) = tp_d {
                let mq = dc.and_then(|d| d.q.as_ref()).map_or_else(|| td.q.as_mat(), OwnedMat::as_mat);
                let mg = dc.and_then(|d| d.gate.as_ref()).map_or_else(|| td.gate.as_mat(), OwnedMat::as_mat);
                let xqi = qs[qi].get_or_insert_with(|| quant(&ins[qi], n, dm)).view();
                if crate::npu::apply(&mut [(td.q.as_mat(), &mut q[..]), (td.gate.as_mat(), &mut gate[..])], &ins[qi], n) {
                    apply_group_multi(&mut [(td.rel.as_mat(), &mut rel[..]), (td.sink.as_mat(), &mut sink[..])], xqi, n);
                } else {
                    apply_group_multi(
                        &mut [(mq, &mut q[..]), (td.rel.as_mat(), &mut rel[..]), (td.sink.as_mat(), &mut sink[..]), (mg, &mut gate[..])],
                        xqi,
                        n,
                    );
                }
                let mk = dc.and_then(|d| d.k.as_ref()).map_or_else(|| td.k.as_mat(), OwnedMat::as_mat);
                let mv = dc.and_then(|d| d.v.as_ref()).map_or_else(|| td.v.as_mat(), OwnedMat::as_mat);
                let (npu_k, npu_v) = if ki == vi {
                    if crate::npu::apply(&mut [(td.k.as_mat(), &mut kk[..]), (td.v.as_mat(), &mut vv[..])], &ins[ki], n) {
                        (true, true)
                    } else {
                        (
                            crate::npu::apply(&mut [(td.k.as_mat(), &mut kk[..])], &ins[ki], n),
                            crate::npu::apply(&mut [(td.v.as_mat(), &mut vv[..])], &ins[vi], n),
                        )
                    }
                } else {
                    (
                        crate::npu::apply(&mut [(td.k.as_mat(), &mut kk[..])], &ins[ki], n),
                        crate::npu::apply(&mut [(td.v.as_mat(), &mut vv[..])], &ins[vi], n),
                    )
                };
                if swa {
                    if !npu_k {
                        let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                        apply_group_multi(&mut [(mk, &mut kk[..])], xki, n);
                    }
                    if !npu_v {
                        let xvi = qs[vi].get_or_insert_with(|| quant(&ins[vi], n, dm)).view();
                        apply_group_multi(&mut [(mv, &mut vv[..])], xvi, n);
                    }
                } else {
                    let pk = td.ktap.as_ref().unwrap().as_mat();
                    let pv = td.vtap.as_ref().unwrap().as_mat();
                    let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                    if npu_k {
                        apply_group_multi(&mut [(pk, &mut ktap[..])], xki, n);
                    } else {
                        apply_group_multi(&mut [(mk, &mut kk[..]), (pk, &mut ktap[..])], xki, n);
                    }
                    let xvi = qs[vi].get_or_insert_with(|| quant(&ins[vi], n, dm)).view();
                    if npu_v {
                        apply_group_multi(&mut [(pv, &mut vtap[..])], xvi, n);
                    } else {
                        apply_group_multi(&mut [(mv, &mut vv[..]), (pv, &mut vtap[..])], xvi, n);
                    }
                }
            } else {
                let (tq, tr, ts, tg) =
                    (t_("attn_q.weight")?, t_("attn_rel.weight")?, t_("attn_sink_proj.weight")?, t_("attn_gate.weight")?);
                let mq = dc.and_then(|d| d.q.as_ref()).map_or_else(|| Mat::of(&tq), OwnedMat::as_mat);
                let mg = dc.and_then(|d| d.gate.as_ref()).map_or_else(|| Mat::of(&tg), OwnedMat::as_mat);
                // TORC_NPU=1 (npu.rs): a big prompt block's q, gate, k and v products on the NPU, from the f32 inputs (not
                // bit-identical: checked by tolerance); the small ones (relative vectors, sinks, the taps) stay here.
                // Always key NPU lookups off the original mmap `Mat::of(&t)` pointer.
                let xqi = qs[qi].get_or_insert_with(|| quant(&ins[qi], n, dm)).view();
                if crate::npu::apply(&mut [(Mat::of(&tq), &mut q[..]), (Mat::of(&tg), &mut gate[..])], &ins[qi], n) {
                    apply_group_multi(&mut [(Mat::of(&tr), &mut rel[..]), (Mat::of(&ts), &mut sink[..])], xqi, n);
                } else {
                    apply_group_multi(
                        &mut [
                            (mq, &mut q[..]),
                            (Mat::of(&tr), &mut rel[..]),
                            (Mat::of(&ts), &mut sink[..]),
                            (mg, &mut gate[..]),
                        ],
                        xqi,
                        n,
                    );
                }
                let (tk, tv) = (t_("attn_k.weight")?, t_("attn_v.weight")?);
                let mk = dc.and_then(|d| d.k.as_ref()).map_or_else(|| Mat::of(&tk), OwnedMat::as_mat);
                let mv = dc.and_then(|d| d.v.as_ref()).map_or_else(|| Mat::of(&tv), OwnedMat::as_mat);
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
                    // Lazy Q8: when NPU handles k and v on SWA layers, ins[ki]/ins[vi] are never quantized on CPU.
                    if ki == vi && !npu_k && !npu_v {
                        let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                        apply_group_multi(&mut [(mk, &mut kk[..]), (mv, &mut vv[..])], xki, n);
                    } else {
                        if !npu_k {
                            let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                            apply_group_multi(&mut [(mk, &mut kk[..])], xki, n);
                        }
                        if !npu_v {
                            let xvi = qs[vi].get_or_insert_with(|| quant(&ins[vi], n, dm)).view();
                            apply_group_multi(&mut [(mv, &mut vv[..])], xvi, n);
                        }
                    }
                } else {
                    let (pk, pv) = (t_("attn_k_conv_proj.weight")?, t_("attn_v_conv_proj.weight")?);
                    if ki == vi && !npu_k && !npu_v {
                        let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                        apply_group_multi(
                            &mut [
                                (mk, &mut kk[..]),
                                (Mat::of(&pk), &mut ktap[..]),
                                (mv, &mut vv[..]),
                                (Mat::of(&pv), &mut vtap[..]),
                            ],
                            xki,
                            n,
                        );
                    } else {
                        let xki = qs[ki].get_or_insert_with(|| quant(&ins[ki], n, dm)).view();
                        if npu_k {
                            apply_group_multi(&mut [(Mat::of(&pk), &mut ktap[..])], xki, n);
                        } else {
                            apply_group_multi(&mut [(mk, &mut kk[..]), (Mat::of(&pk), &mut ktap[..])], xki, n);
                        }
                        let xvi = qs[vi].get_or_insert_with(|| quant(&ins[vi], n, dm)).view();
                        if npu_v {
                            apply_group_multi(&mut [(Mat::of(&pv), &mut vtap[..])], xvi, n);
                        } else {
                            apply_group_multi(&mut [(mv, &mut vv[..]), (Mat::of(&pv), &mut vtap[..])], xvi, n);
                        }
                    }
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
                        4096,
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
            if let Some(td) = tp_d {
                let mwo = dc.and_then(|d| d.out.as_ref()).map_or_else(|| td.out.as_mat(), OwnedMat::as_mat);
                if !crate::npu::apply(&mut [(td.out.as_mat(), &mut out[..])], &att, n) {
                    apply_group_multi(&mut [(mwo, &mut out[..])], quant(&att, n, qd).view(), n);
                }
            } else {
                let two = t_("attn_output.weight")?;
                let mwo = dc.and_then(|d| d.out.as_ref()).map_or_else(|| Mat::of(&two), OwnedMat::as_mat);
                if !crate::npu::apply(&mut [(Mat::of(&two), &mut out[..])], &att, n) {
                    apply_group_multi(&mut [(mwo, &mut out[..])], quant(&att, n, qd).view(), n);
                }
            }
        }
        if let Some(tp_st) = self.tp.as_mut() {
            tp_st.comm.all_reduce_sum(&mut out)?;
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
        if n == 1 {
            let mut tmp = crate::scratch::buf::<f32>("ink.norm_tmp", dm);
            tmp.copy_from_slice(&xn[..dm]);
            rms_norm(&mut xn[..dm], &tmp, &ly.ffn_norm, h.eps);
        } else {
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
                if let Some(ref rq) = ly.router_q8 {
                    let xq = quant(&xn, n, dm);
                    apply_group_multi(&mut [(rq.as_mat(), &mut score[..])], xq.view(), n);
                } else {
                    sgemm_nt_f32(&xn, dm, &ly.router, dm, &mut score, ne, n, ne, dm);
                }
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
            } else if let Some(ref rq) = ly.router_q8 {
                let mut score = [0.0f32; 256];
                let xq = quant(&xn, 1, dm);
                let rm = rq.as_mat();
                let rb = rm.data.len() / rm.rows;
                let sp = SyncPtr::new(&mut score);
                let n_split = 8usize;
                let per = ne.div_ceil(n_split);
                each(n_split, &|s| {
                    let (e0, e1) = ((s * per).min(ne), ((s + 1) * per).min(ne));
                    if e0 < e1 {
                        // SAFETY: item s owns experts e0..e1
                        let st = unsafe { sp.slice(e0, e1 - e0) };
                        crate::moe::dot_rows(rm.ty, &rm.data[e0 * rb..e1 * rb], rb, xq.view(), st);
                    }
                });
                let mut lg = [(0usize, 0.0f32, 0.0f32); 256];
                for e in 0..ne {
                    let p = crate::act::sigmoid(score[e]);
                    lg[e] = (e, p + ly.pick_bias[e], p);
                }
                let k = h.n_used.min(ne);
                let cmp = |a: &(usize, f32, f32), b: &(usize, f32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
                if k < ne && k > 0 {
                    lg[..ne].select_nth_unstable_by(k - 1, cmp);
                }
                let top = &mut lg[..k];
                top.sort_by(cmp);
                let sum: f32 = top.iter().map(|c| c.2).sum::<f32>() + 1e-20;
                choice[0] = top.iter().map(|&(e, _, p)| (e, p / sum * h.w_scale)).collect();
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
        let tp_rw = self.tp.as_ref().map(|t| (t.rank, t.world));
        let keep_exp = |e: usize| tp_rw.is_none_or(|(r, world)| e % world == r);
        let mut moe = vec![0.0f32; n * dm];
        let mut picks: Vec<(u8, u32, f32)> = if n > 1 { vec![(0, 0, 0.0); n * h.n_used] } else { Vec::new() };
        let mut dall: Vec<f32> = Vec::new();
        let (ff, ffp) = (h.d_ff, h.d_ff_pad);
        if n == 1 {
            // one token: single-sweep 1-barrier L1-hot KLAY experts when enabled (skipping 129-Vec `users` alloc),
            // else raw FITQ2 direct FP32 expert wave.
            let mut local_ids = [0u32; 32];
            let mut local_wgt = [0.0f32; 32];
            let mut k = 0usize;
            for &(e, wgt) in &choice[0] {
                if keep_exp(e) && k < local_ids.len() {
                    local_ids[k] = e as u32;
                    local_wgt[k] = wgt;
                    k += 1;
                }
            }
            if k > 0 {
                let ids = &local_ids[..k];
                if let Some(ec) = self.exp_cache.get(l) {
                    let xq = quant(&xn, 1, dm);
                    let xqv = xq.view();
                    let mut y = crate::scratch::buf::<f32>("ink.moe_y", k * dm);
                    let yp = SyncPtr::new(&mut y);
                    let (beta, lb) = (h.situ_beta, h.situ_lb);
                    crate::pool::par_for_token(k, &|i| {
                        let tr = ec[ids[i] as usize].as_ref().expect("local expert in exp_cache");
                        let mut g = crate::scratch::buf::<f32>("ink.moe_g", ff);
                        let mut u = crate::scratch::buf::<f32>("ink.moe_u", ff);
                        let mut row = crate::scratch::buf::<f32>("ink.moe_row", ffp);
                        if ff < ffp {
                            row[ff..ffp].fill(0.0);
                        }
                        let gm = tr.gate.as_mat();
                        let um = tr.up.as_mat();
                        let dm_mat = tr.down.as_mat();
                        crate::moe::dot_rows(gm.ty, gm.data, gm.data.len() / gm.rows, xqv, &mut g);
                        crate::moe::dot_rows(um.ty, um.data, um.data.len() / um.rows, xqv, &mut u);
                        crate::act::situ_row(beta, lb, &g, &u, &mut row[..ff]);
                        let mut hq = Q8::new(ffp / QK);
                        kops::q8k_quantize(&row, hq.view_mut());
                        // SAFETY: item `i` owns expert `i`'s row of `y`.
                        let ys = unsafe { yp.slice(i * dm, dm) };
                        crate::moe::dot_rows(dm_mat.ty, dm_mat.data, dm_mat.data.len() / dm_mat.rows, hq.view(), ys);
                    });
                    for i in 0..k {
                        kops::axpy_f32(&mut moe, local_wgt[i], &y[i * dm..(i + 1) * dm]);
                    }
                } else {
                    let packs = self.w.experts_of(lw, ly.group, ids)?;
                    if packs.iter().all(|(_, pack)| {
                        pack.gate.ty == kernels::TY_FITQ2
                            && pack.up.ty == kernels::TY_FITQ2
                            && pack.down.ty == kernels::TY_FITQ2
                    }) {
                        let (beta, lb) = (h.situ_beta, h.situ_lb);
                        let mut metal_done = false;
                        if kernels::fitq2::prefers_whole_matrix_dispatch() {
                            let mut parsed: Vec<(
                                kernels::fitq2::Fitq2View<'_>,
                                kernels::fitq2::Fitq2View<'_>,
                                kernels::fitq2::Fitq2View<'_>,
                                f32,
                            )> = Vec::with_capacity(k);
                            for (i, &(pk, pack)) in packs.iter().enumerate() {
                                let mats = crate::moe::mats_of(pk, pack);
                                let gv = kernels::fitq2::Fitq2View::parse(mats[0].data).expect("FTQ2 gate");
                                let uv = kernels::fitq2::Fitq2View::parse(mats[1].data).expect("FTQ2 up");
                                let dv = kernels::fitq2::Fitq2View::parse(mats[2].data).expect("FTQ2 down");
                                parsed.push((gv, uv, dv, local_wgt[i]));
                            }
                            let exp_refs: Vec<(
                                Option<&kernels::fitq2::Fitq2View<'_>>,
                                &kernels::fitq2::Fitq2View<'_>,
                                &kernels::fitq2::Fitq2View<'_>,
                                f32,
                            )> = parsed.iter().map(|(g, u, d, w)| (Some(g), u, d, *w)).collect();
                            metal_done = kernels::fitq2::fitq2_moe_m1_metal(
                                &xn[..dm],
                                dm,
                                ff,
                                0,
                                beta,
                                lb,
                                &exp_refs,
                                &mut moe[..dm],
                            );
                        }
                        if !metal_done {
                            let mut jobs = Vec::with_capacity(k);
                            for (i, &(pk, pack)) in packs.iter().enumerate() {
                                jobs.push(crate::moe::EJob {
                                    mats: crate::moe::mats_of(pk, pack),
                                    toks: vec![0],
                                    g0: i,
                                });
                            }
                            let mut y = vec![0.0f32; k * dm];
                            let situ = |gate: &[f32], up: &[f32], h_out: &mut [f32]| {
                                crate::act::situ_row(beta, lb, gate, up, h_out);
                            };
                            crate::moe::run_ejobs_fitq2_f32(situ, &jobs, &xn, dm, &mut y);
                            for (i, &wgt) in local_wgt[..k].iter().enumerate() {
                                kops::axpy_f32(&mut moe, wgt, &y[i * dm..(i + 1) * dm]);
                            }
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
                        for (i, &wgt) in local_wgt[..k].iter().enumerate() {
                            kops::axpy_f32(&mut moe, wgt, &y[i * dm..(i + 1) * dm]);
                        }
                    }
                }
            }
        }
        // the layer's hot experts with enough tokens go to the NPU (its graph, SITU in f32), started before the CPU
        // takes the rest and collected after (TORC_NPU_HOT_MIN tokens at least; rows padded to 32s, at least 64)
        let mut users: Vec<Vec<usize>> = if n > 1 { vec![Vec::new(); h.n_expert] } else { Vec::new() };
        if n > 1 {
            for (t, c) in choice.iter().enumerate() {
                for &(e, _) in c {
                    users[e].push(t);
                }
            }
        }
        let hot = if n > 1 && SITU_NPU.load(std::sync::atomic::Ordering::Relaxed) {
            crate::npu::hot(lw, n)
        } else {
            Vec::new()
        };
        let hot_min: usize = crate::switches::num("TORC_NPU_HOT_MIN").unwrap_or(1);
        // (expert, NPU ids, first staging row, rows)
        let mut on_npu: Vec<(usize, [i32; 3], usize, usize)> = Vec::new();
        let mut hot_rows = 0;
        for &(e, ids) in hot.iter().filter(|h| keep_exp(h.0) && users[h.0].len() >= hot_min).take(64) {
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
            let ids: Vec<u32> = (0..h.n_expert)
                .filter(|&e| keep_exp(e) && !users[e].is_empty() && !skip[e])
                .map(|e| e as u32)
                .collect();
            if !ids.is_empty() {
                let mut jobs = Vec::with_capacity(ids.len());
                let mut g0 = 0;
                if let Some(ec) = self.exp_cache.get(l) {
                    for &e in &ids {
                        let tr = ec[e as usize].as_ref().expect("local expert in exp_cache");
                        let toks = users[e as usize].clone();
                        let k = toks.len();
                        jobs.push(crate::moe::EJob {
                            mats: [tr.gate.as_mat(), tr.up.as_mat(), tr.down.as_mat()],
                            toks,
                            g0,
                        });
                        g0 += k;
                    }
                } else {
                    let packs = self.w.experts_of(lw, ly.group, &ids)?;
                    for (i, &e) in ids.iter().enumerate() {
                        let (pk, pack) = packs[i];
                        let toks = users[e as usize].clone();
                        let k = toks.len();
                        jobs.push(crate::moe::EJob { mats: crate::moe::mats_of(pk, pack), toks, g0 });
                        g0 += k;
                    }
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
        if let Some(tp_st) = self.tp.as_mut() {
            tp_st.comm.all_reduce_sum(&mut moe)?;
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

    #[test]
    fn padded_kquant_moe_matches_scalar_ref() {
        let _g = crate::pool::one_caller();
        // Verify Inkling's real padded shape: gate/up (1152 x 2304), down (2304 x 1152 zero-padded to 1280).
        // Use a smaller shape multiple of 256 (dm=256, ff=384, ff_pad=512) to keep debug tests fast while exercising
        // trailing zero-padding in `down`, `situ_row`, and both non-fused and KLAY/dot paths.
        let (dm, ff, ffp) = (256usize, 384usize, 512usize);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s & 0xffff) as f32 / 32768.0 - 1.0) * 0.2
        };
        let mut mk_fitq2 = |rows: usize, cols: usize| -> (Vec<u8>, Vec<f32>) {
            // Build a valid minimal TY_FITQ2 slab (plain8 / f16 scales) via nemochonk's quantizer path is complex;
            // instead test direct Q4_K / Q5_K padded quantization + moe::run_ejobs_with against scalar f32 ref.
            let mut f = vec![0.0f32; rows * cols];
            for v in &mut f {
                *v = next();
            }
            (Vec::new(), f)
        };
        let (_, gw) = mk_fitq2(ff, dm);
        let (_, uw) = mk_fitq2(ff, dm);
        let (_, dw) = mk_fitq2(dm, ff);
        // Zero-pad down rows from ff (384) -> ffp (512).
        let mut dw_pad = vec![0.0f32; dm * ffp];
        for r in 0..dm {
            dw_pad[r * ffp..r * ffp + ff].copy_from_slice(&dw[r * ff..(r + 1) * ff]);
        }
        // Build Q4_K (ty=12) and Q5_K (ty=13) matrices via existing dequant/quantize helpers (check block geometry).
        let pack_k = |w: &[f32], rows: usize, cols: usize, ty: u32| -> Vec<u8> {
            let (bs, qk) = kernels::dequant::block_geometry(ty).unwrap();
            let rb = (cols / qk) * bs;
            let mut out = vec![0u8; rows * rb];
            for r in 0..rows {
                let row = &w[r * cols..(r + 1) * cols];
                let dst = &mut out[r * rb..(r + 1) * rb];
                for (b, o) in dst.chunks_exact_mut(bs).enumerate() {
                    let v = &row[b * 256..b * 256 + 256];
                    let mut s_sub = [0.0f32; 8];
                    let mut m_sub = [0.0f32; 8];
                    let (mut max_s, mut max_m) = (0.0f32, 0.0f32);
                    let qmax = if ty == 13 { 31.0f32 } else { 15.0f32 };
                    for j in 0..8 {
                        let (mut xmin, mut xmax) = (0.0f32, 0.0f32);
                        for l in 0..32 {
                            let x = v[32 * j + l];
                            xmin = xmin.min(x);
                            xmax = xmax.max(x);
                        }
                        s_sub[j] = (xmax - xmin) / qmax;
                        m_sub[j] = -xmin;
                        max_s = max_s.max(s_sub[j]);
                        max_m = max_m.max(m_sub[j]);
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
                    if ty == 13 {
                        let (qh, ql) = o[16..176].split_at_mut(32);
                        qh.fill(0);
                        for g in 0..4 {
                            let d1 = d_eff * ls[2 * g] as f32;
                            let m1 = dm_eff * lm[2 * g] as f32;
                            let d2 = d_eff * ls[2 * g + 1] as f32;
                            let m2 = dm_eff * lm[2 * g + 1] as f32;
                            let i1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
                            let i2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };
                            for l in 0..32 {
                                let q1 = ((v[64 * g + l] + m1) * i1).round_ties_even().clamp(0.0, 31.0) as u8;
                                let q2 = ((v[64 * g + 32 + l] + m2) * i2).round_ties_even().clamp(0.0, 31.0) as u8;
                                ql[32 * g + l] = (q1 & 0x0F) | ((q2 & 0x0F) << 4);
                                if q1 >= 16 { qh[l] |= 1u8 << (2 * g); }
                                if q2 >= 16 { qh[l] |= 2u8 << (2 * g); }
                            }
                        }
                    } else {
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
            }
            out
        };
        let (beta, lb) = (1.0f32, 10.0f32);
        let n = 4usize;
        let x: Vec<f32> = (0..n * dm).map(|_| next()).collect();
        let xq = quant(&x, n, dm);
        let mut ref_y = vec![0.0f32; n * dm];
        for t in 0..n {
            let xt = &x[t * dm..(t + 1) * dm];
            let mut gv = vec![0.0f32; ff];
            let mut uv = vec![0.0f32; ff];
            for r in 0..ff {
                gv[r] = kops::dot_f32(&gw[r * dm..(r + 1) * dm], xt);
                uv[r] = kops::dot_f32(&uw[r * dm..(r + 1) * dm], xt);
            }
            let mut hv = vec![0.0f32; ff];
            crate::act::situ_row(beta, lb, &gv, &uv, &mut hv);
            for r in 0..dm {
                ref_y[t * dm + r] = kops::dot_f32(&dw[r * ff..(r + 1) * ff], &hv);
            }
        }
        for ty in [12u32, 13u32] {
            let gb = pack_k(&gw, ff, dm, ty);
            let ub = pack_k(&uw, ff, dm, ty);
            let db = pack_k(&dw_pad, dm, ffp, ty);
            // Reference using dequantized Q4_K/Q5_K weights isolates padding/SITU/kernel correctness from 4-bit weight noise.
            let deq_mat = |buf: &[u8], rows: usize, cols: usize| -> Vec<f32> {
                let rb = buf.len() / rows;
                let mut out = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    kops::dequantize(ty, &buf[r * rb..(r + 1) * rb], &mut out[r * cols..(r + 1) * cols]);
                }
                out
            };
            let gd = deq_mat(&gb, ff, dm);
            let ud = deq_mat(&ub, ff, dm);
            let dd = deq_mat(&db, dm, ffp);
            let mut ref_dq = vec![0.0f32; n * dm];
            for t in 0..n {
                let xt = &x[t * dm..(t + 1) * dm];
                let mut gv = vec![0.0f32; ff];
                let mut uv = vec![0.0f32; ff];
                for r in 0..ff {
                    gv[r] = kops::dot_f32(&gd[r * dm..(r + 1) * dm], xt);
                    uv[r] = kops::dot_f32(&ud[r * dm..(r + 1) * dm], xt);
                }
                let mut hv = vec![0.0f32; ffp];
                crate::act::situ_row(beta, lb, &gv, &uv, &mut hv[..ff]);
                for r in 0..dm {
                    ref_dq[t * dm + r] = kops::dot_f32(&dd[r * ffp..(r + 1) * ffp], &hv);
                }
            }
            let jobs = [crate::moe::EJob {
                mats: [
                    Mat { ty, rows: ff, cols: dm, data: &gb },
                    Mat { ty, rows: ff, cols: dm, data: &ub },
                    Mat { ty, rows: dm, cols: ffp, data: &db },
                ],
                toks: (0..n).collect(),
                g0: 0,
            }];
            let mut got = vec![0.0f32; n * dm];
            crate::moe::run_ejobs_with(
                false,
                |g, u, h| crate::act::situ_row(beta, lb, g, u, h),
                &jobs,
                xq.view(),
                dm / QK,
                dm,
                &mut got,
            );
            let rel_err = |a: &[f32], b: &[f32]| -> f64 {
                let num: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
                let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
                (num / den.max(1e-12)).sqrt()
            };
            let rel_dq = rel_err(&got, &ref_dq);
            let rel_fp = rel_err(&got, &ref_y);
            assert!(rel_dq < 0.02, "ty={ty} rel_dq={rel_dq:.5} (vs dequantized weights) >= 0.02");
            let lim = if ty == 12 { 0.16 } else { 0.09 };
            assert!(rel_fp < lim, "ty={ty} rel_fp={rel_fp:.4} (compound 3-matrix vs f32) >= {lim}");
        }
    }

    #[test]
    fn tp_collectives_and_vocab_mask_parity() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap().to_string();
        drop(listener);
        let mk_cfg = |rank: usize| crate::tp::TpConfig {
            rank,
            world: 2,
            addr: addr.clone(),
            next_addr: String::new(),
            wire: crate::tp::WireDtype::F32,
            wire_prefill: crate::tp::WireDtype::F32,
            wire_q8_min: 32768,
            mode: crate::tp::TpMode::Full,
            overlap: false,
            rdma_mode: "0".into(),
            rdma_dev: String::new(),
            rdma_ip: String::new(),
            rdma_chunk: 256 * 1024,
            rdma_rails: 1,
            rdma_decode_dual: false,
        };
        let cfg0 = mk_cfg(0);
        let cfg1 = mk_cfg(1);
        let t0 = std::thread::spawn(move || -> (Vec<f32>, Vec<(u32, f32)>, Vec<f32>) {
            let mut comm = crate::tp::TpComm::connect(cfg0).expect("r0 connect");
            let mut v = vec![1.5f32, -2.0, 3.25, 0.0];
            comm.all_reduce_sum(&mut v).expect("r0 all_reduce");
            // Unpadded vocab is 10, padded nv_full is 16 (nv_half = 8); rank 0 owns 0..8 (all valid).
            let (n_vocab, nv_full, nv_half) = (10usize, 16usize, 8usize);
            let local_half = vec![0.1f32, 0.5, 4.2, -1.0, 0.3, 0.0, 2.0, 1.0];
            let valid = n_vocab.min(nv_half);
            let (mut bid, mut bv) = (u32::MAX, f32::NEG_INFINITY);
            for (r, &x) in local_half[..valid].iter().enumerate() {
                if x > bv {
                    bv = x;
                    bid = r as u32;
                }
            }
            let reduced = comm.reduce_argmax_rows(&[(bid, bv)]).expect("r0 argmax");
            let mut full = vec![0.0f32; nv_full];
            comm.gather_vocab_halves(&local_half, &mut full, 1, nv_full).expect("r0 gather");
            (v, reduced, full)
        });
        let t1 = std::thread::spawn(move || -> (Vec<f32>, Vec<(u32, f32)>) {
            let mut comm = crate::tp::TpComm::connect(cfg1).expect("r1 connect");
            let mut v = vec![2.5f32, 5.0, -0.25, 7.0];
            comm.all_reduce_sum(&mut v).expect("r1 all_reduce");
            // Rank 1 owns 8..16; valid are only 8, 9. Padded tail row 12 has +1000.0 and MUST be masked out!
            let (n_vocab, nv_full, nv_half) = (10usize, 16usize, 8usize);
            let local_half = vec![1.0f32, 9.5, -2.0, 0.0, 1000.0, 500.0, 0.0, 0.0];
            let base = nv_half;
            let valid = n_vocab.saturating_sub(base).min(nv_half);
            let (mut bid, mut bv) = (u32::MAX, f32::NEG_INFINITY);
            for (r, &x) in local_half[..valid].iter().enumerate() {
                if x > bv {
                    bv = x;
                    bid = (base + r) as u32;
                }
            }
            let reduced = comm.reduce_argmax_rows(&[(bid, bv)]).expect("r1 argmax");
            let mut full = Vec::new();
            comm.gather_vocab_halves(&local_half, &mut full, 1, nv_full).expect("r1 gather");
            (v, reduced)
        });
        let (v0, arg0, full0) = t0.join().expect("r0 join");
        let (v1, arg1) = t1.join().expect("r1 join");
        assert_eq!(v0, vec![4.0, 3.0, 3.0, 7.0]);
        assert_eq!(v1, vec![4.0, 3.0, 3.0, 7.0]);
        // Must pick global id 9 (value 9.5), NOT padded tail id 12 (value 1000.0).
        assert_eq!(arg0, vec![(9, 9.5)]);
        assert_eq!(arg1, vec![(9, 9.5)]);
        assert_eq!(full0[2], 4.2);
        assert_eq!(full0[9], 9.5);
        assert_eq!(full0[12], 1000.0);
    }
}
