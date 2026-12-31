//! dflash.rs - the DFlash and DFlash2 drafter (architecture `dflash`).
//!
//! A DFlash draft is a small plain transformer without embeddings or a head of its own: it shares the main model's
//! `token_embd` and `output`. Its KV cache holds, for every committed token, a key/value pair projected from the
//! *concatenation of the inputs of `target_layers` of the main model* at that token (through `fc`, RMS-normed once):
//! the draft therefore sees the main model's own layer states, not its own. To draft, one block of `1 + k` rows - the
//! last committed token followed by `k` mask tokens - runs through the draft's layers with attention over the cache
//! rows plus the block itself in **both directions** (the block is not causal); each row's logits suggest the token
//! after its position. One block pass proposes k tokens, which the main model verifies in one verify block.
//!
//! DFlash2 adds per-layer dynamic depthwise causal convolutions before and after attention and FFN (`attn_conv_*`,
//! `ffn_conv_*`), an optional `token_embd_norm`, per-layer sliding-window / RoPE patterns, optional final logit
//! softcapping, and a low-rank predecessor/successor bigram selector (`selector_*`) that scores the top-k candidates
//! sequentially from the anchor token.
//!
//! The cache matches the attention cache's shape: int8 rows with one scale per (row, KV head), read by the same
//! integer kernels fattn's fast scores use. It is also a sliding window: `load`'s `win` caps the rows, and `inject`
//! drops the oldest ones when the window fills. Bit-exactness is unaffected either way - the main model verifies every
//! proposal.

use crate::hparams::Hparams;
use crate::layers::attn::quant8;
use crate::layers::fattn::{FAST_HD_MAX, drafter_dots, drafter_quantize};
use crate::moe::{Mat, MoeLayer, apply_group_multi, moe_tokens};
use crate::ops::{rms_norm, rms_norm_inplace, rope_neox, rope_pairs, rope_row};
use crate::pool::SyncPtr;
use crate::weights::Weights;
use format::meta::{Meta, Value};
use format::{BlockKind, Result, err};
use kernels::{Q8, QK, ops as kops};

struct Selector {
    rank: usize,
    top_k: usize,
    n_vocab: usize,
}

/// Compact Q4_K vocab-filtered draft head (`MISFIT_MTP_DRAFT_V` / `MISFIT_MTP_SMART_VOCAB`, inspired by
/// Cheblan's MTP vocab-filter in `fastasfuck`). Evaluates a prioritized ASCII/code/Latin subset of `output.weight`
/// quantized to Q4_K (~36 MiB at 32K rows vs 220 MiB full Q6_K), shrinking DSpark's `base_logits` sweep 5–6x while
/// the target model's full verifier guarantees 100% bit-exact output.
pub(crate) struct SmartDraftHead {
    pub(crate) ids: Vec<u32>,
    pub(crate) q4_k: Vec<u8>,
    pub(crate) cols: usize,
}

pub(crate) fn select_smart_draft_ids(meta_bytes: &[u8], n_vocab: usize, dv: usize, smart: bool) -> (Vec<u32>, [usize; 5]) {
    if dv == 0 || dv >= n_vocab {
        return (Vec::new(), [0; 5]);
    }
    if !smart {
        return ((0..dv as u32).collect(), [0; 5]);
    }
    let Ok(m) = Meta::parse(meta_bytes) else {
        eprintln!("smart-vocab: failed to parse metadata; falling back to prefix 0..{dv}");
        return ((0..dv as u32).collect(), [0; 5]);
    };
    let Some(Value::Array(_, toks)) = m.get("tokenizer.ggml.tokens") else {
        eprintln!("smart-vocab: missing tokenizer.ggml.tokens; falling back to prefix 0..{dv}");
        return ((0..dv as u32).collect(), [0; 5]);
    };
    if toks.len() < n_vocab {
        eprintln!(
            "smart-vocab: tokenizer.ggml.tokens len {} < n_vocab {n_vocab}; falling back to prefix 0..{dv}",
            toks.len()
        );
        return ((0..dv as u32).collect(), [0; 5]);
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
    let types_opt = match m.get("tokenizer.ggml.token_type") {
        Some(Value::Array(_, v)) if v.len() >= n_vocab => Some(v),
        _ => None,
    };
    let tail_keep = n_vocab.saturating_sub(1024);
    let mut ranked: Vec<(u8, u32)> = Vec::with_capacity(n_vocab);
    let mut raw = Vec::with_capacity(64);
    for id in 0..n_vocab {
        let is_special = types_opt
            .and_then(|ts| ts.get(id))
            .is_some_and(|v| matches!(v, Value::Int(3 | 4)));
        if id < 1024 || id >= tail_keep || is_special {
            ranked.push((0, id as u32));
            continue;
        }
        let Some(Value::Str(s)) = toks.get(id) else {
            ranked.push((4, id as u32));
            continue;
        };
        let s_plain = s.strip_prefix('\u{2581}').unwrap_or(s);
        if !s_plain.is_empty() && s_plain.bytes().all(|b| matches!(b, 0x09 | 0x0A | 0x0D | 0x20..=0x7E)) {
            ranked.push((if s_plain.len() <= 5 { 1 } else { 2 }, id as u32));
            continue;
        }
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
        if ok_gpt2 && !raw.is_empty() && raw.iter().all(|&b| matches!(b, 0x09 | 0x0A | 0x0D | 0x20..=0x7E)) {
            ranked.push((if raw.len() <= 5 { 1 } else { 2 }, id as u32));
            continue;
        }
        if s_plain.chars().all(|c| c <= '\u{03FF}' || ('\u{2000}'..='\u{22FF}').contains(&c)) {
            ranked.push((3, id as u32));
        } else {
            ranked.push((4, id as u32));
        }
    }
    ranked.sort_unstable();
    let mut kept_buckets = [0usize; 5];
    let mut ids: Vec<u32> = Vec::with_capacity(dv);
    for (b, id) in ranked.into_iter().take(dv) {
        kept_buckets[(b as usize).min(4)] += 1;
        ids.push(id);
    }
    ids.sort_unstable();
    (ids, kept_buckets)
}

pub(crate) fn build_smart_draft_head(main: &Weights, nv_use: usize) -> Option<SmartDraftHead> {
    let want_dv = crate::switches::num::<usize>("TORC_MTP_DRAFT_V").unwrap_or(0);
    if want_dv == 0 || want_dv >= nv_use {
        return None;
    }
    let head = main.head().ok()?;
    let (cols, rows) = head.shape();
    if head.t.ty == kernels::TY_FITQ2 || !cols.is_multiple_of(256) || head.row_bytes() == 0 {
        return None;
    }
    kernels::dequant::block_geometry(head.t.ty)?;
    let dv = (want_dv.min(nv_use).min(rows) / 128) * 128;
    if dv == 0 || dv >= nv_use {
        return None;
    }
    let smart = !crate::switches::is("TORC_MTP_SMART_VOCAB", "0");
    let t0 = std::time::Instant::now();
    let (ids, buckets) = select_smart_draft_ids(&main.file.metadata, nv_use, dv, smart);
    if ids.len() != dv {
        return None;
    }
    let ob = (cols / 256) * 144;
    let mut q4_k = vec![0u8; dv * ob];
    let op = SyncPtr::new(&mut q4_k);
    let rb = head.row_bytes();
    let hty = head.t.ty;
    let hdata = head.data;
    crate::pool::par_for(dv, &|i| {
        let id = ids[i] as usize;
        let mut row_f = vec![0.0f32; cols];
        kops::dequantize(hty, &hdata[id * rb..(id + 1) * rb], &mut row_f);
        // SAFETY: each `i` owns disjoint `[i * ob .. (i + 1) * ob]`.
        let dst = unsafe { op.slice(i * ob, ob) };
        crate::models::nemochonk::nemochonk::quantize_row_q4_k_pub(&row_f, dst);
    });
    eprintln!(
        "smart-vocab: built {} Q4_K draft head ({dv}/{nv_use}x{cols}, {:.1} MiB in {:.2} s; \
         special/head/tail={} ascii<=5={} ascii>5={} latin/math={} other={})",
        if smart { "smart" } else { "prefix" },
        q4_k.len() as f64 / 1048576.0,
        t0.elapsed().as_secs_f64(),
        buckets[0],
        buckets[1],
        buckets[2],
        buckets[3],
        buckets[4],
    );
    Some(SmartDraftHead { ids, q4_k, cols })
}

struct DsparkHead {
    rank: usize,
    n_vocab: usize,
    n_vocab_draft: usize,
    w2_bias: Option<Vec<f32>>,
    conf_w: Option<Vec<f32>>,
    conf_b: f32,
}

struct ConvMeta {
    k: usize,
    g: usize,
    proj_dim: usize,
}

/// Snapshot of DFlash/DFlash2 sliding-window KV cache and stream counters for exact multi-turn prefix rewinds.
#[derive(Clone)]
pub struct DflashSnap {
    ck: Vec<Vec<Vec<i8>>>,
    cks: Vec<Vec<Vec<f32>>>,
    cv: Vec<Vec<Vec<i8>>>,
    cvs: Vec<Vec<Vec<f32>>>,
    nrs: usize,
    total: usize,
}

pub struct Dflash {
    /// the draft file's weights, tensors and metadata
    w: Weights,
    pub h: Hparams,
    /// the mask token that fills the block after the anchor (the draft's padding token id)
    pub mask: u32,
    /// the main model's layer inputs the draft reads, ascending
    pub target_layers: Vec<u32>,
    /// the draft's own maximum block (`dflash.block_size`; k = block_size for anchor-first DSpark, else block_size - 1)
    pub block_size: usize,
    /// anchor-first DSpark (`dflash.sample_from_anchor = true`): slot 0 (anchor) predicts draft token 0
    pub sample_from_anchor: bool,
    /// optional embedding norm (present on Inkling DFlash2 drafts)
    tok_norm: Option<Vec<f32>>,
    /// enc.output_norm, after fc, and the draft's own final norm
    enc_norm: Vec<f32>,
    out_norm: Vec<f32>,
    attn_norm: Vec<Vec<f32>>,
    ffn_norm: Vec<Vec<f32>>,
    q_norm: Vec<Vec<f32>>,
    k_norm: Vec<Vec<f32>>,
    /// optional DFlash2 conv metadata and per-layer base tables (`[2 * conv_k * dm]`)
    conv: Option<ConvMeta>,
    attn_conv_base: Vec<Option<Vec<f32>>>,
    ffn_conv_base: Vec<Option<Vec<f32>>>,
    /// optional DFlash2 bigram selector
    selector: Option<Selector>,
    /// optional DSpark semi-autoregressive Markov + confidence head
    dspark: Option<DsparkHead>,
    /// optional lazy-built Q4_K vocab-filtered draft head (`MISFIT_MTP_DRAFT_V`, initialized once on first propose)
    draft_head: Option<Option<SmartDraftHead>>,
    /// optional logit scale and softcap (from `dflash.*` metadata)
    logit_scale: f32,
    softcap: f32,
    softcap_post: bool,
    /// sliding window width and per-layer SWA / RoPE masks
    sliding_window: usize,
    swa_pattern: Vec<bool>,
    rope_pattern: Vec<bool>,
    /// each layer's dense FFN, stored by the converter as the layer's one expert (like qwen35)
    moe: Vec<MoeLayer>,
    /// the injected cache: per layer and KV head, one int8 row per cached token, keys normed and rotated at their
    /// positions; `cks`/`cvs` hold the rows' scales
    ck: Vec<Vec<Vec<i8>>>,
    cks: Vec<Vec<Vec<f32>>>,
    cv: Vec<Vec<Vec<i8>>>,
    cvs: Vec<Vec<Vec<f32>>>,
    /// the most rows the cache holds: the sliding window (the whole context when `load` gets no smaller window)
    capw: usize,
    /// rows the window currently holds
    nrs: usize,
    /// positions injected so far: the next injected row sits at position `total` in the main model's stream
    total: usize,
}

/// DFlash2 dynamic depthwise causal conv over a single block of `n` tokens (`side` = 0 pre-op, 1 post-op).
/// `base` is `[2, k, dm]` (`(side * k + tap) * dm + c`), `dynamic` is `[n, 2, k, ng]` (`((t * 2 + side) * k + tap) * ng + c/g`).
fn dflash2_conv(
    hidden: &[f32],
    dynamic: &[f32],
    base: &[f32],
    side: usize,
    n: usize,
    dm: usize,
    k: usize,
    g: usize,
    out: &mut [f32],
) {
    let ng = dm / g;
    let proj_dim = 2 * k * ng;
    let n_taps = k.min(n);
    out.fill(0.0);
    for t in 0..n {
        let dyn_side = &dynamic[t * proj_dim + side * k * ng..];
        let o_row = &mut out[t * dm..(t + 1) * dm];
        for tap in 0..n_taps {
            if t < tap {
                continue;
            }
            let h_row = &hidden[(t - tap) * dm..(t - tap + 1) * dm];
            let b_row = &base[(side * k + tap) * dm..(side * k + tap + 1) * dm];
            let d_row = &dyn_side[tap * ng..(tap + 1) * ng];
            for grp in 0..ng {
                let d_val = d_row[grp];
                let c0 = grp * g;
                for c in c0..c0 + g {
                    o_row[c] += (b_row[c] + d_val) * h_row[c];
                }
            }
        }
    }
}

fn meta_bool_array(meta: &Meta, key: &str, nl: usize, default: bool) -> Vec<bool> {
    match meta.get(key) {
        Some(Value::Array(_, v)) if v.len() == nl => v.iter().map(|x| matches!(x, Value::Bool(true))).collect(),
        _ => vec![default; nl],
    }
}

/// Adds `coef * (vr[i] as f32)` into `out[i]`, matching scalar IEEE-754 rounding bit-for-bit.
#[inline]
fn axpy_i8_f32(out: &mut [f32], coef: f32, vr: &[i8]) {
    let n = out.len().min(vr.len());
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; loop bounds keep all loads/stores inside `n`.
        unsafe {
            let vc = vdupq_n_f32(coef);
            let op = out.as_mut_ptr();
            let vp = vr.as_ptr();
            let mut i = 0usize;
            while i + 16 <= n {
                let q = vld1q_s8(vp.add(i));
                let lo16 = vmovl_s8(vget_low_s8(q));
                let hi16 = vmovl_s8(vget_high_s8(q));
                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
                let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
                let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
                let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
                vst1q_f32(op.add(i), vaddq_f32(vld1q_f32(op.add(i)), vmulq_f32(vc, f0)));
                vst1q_f32(op.add(i + 4), vaddq_f32(vld1q_f32(op.add(i + 4)), vmulq_f32(vc, f1)));
                vst1q_f32(op.add(i + 8), vaddq_f32(vld1q_f32(op.add(i + 8)), vmulq_f32(vc, f2)));
                vst1q_f32(op.add(i + 12), vaddq_f32(vld1q_f32(op.add(i + 12)), vmulq_f32(vc, f3)));
                i += 16;
            }
            while i < n {
                *op.add(i) += coef * *vp.add(i) as f32;
                i += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
    for (o, &val) in out[..n].iter_mut().zip(&vr[..n]) {
        *o += coef * val as f32;
    }
}

impl Dflash {
    /// The draft: a `dflash` file converted to .torc (BF16 drafts are requantized to Q8_0 before converting), with
    /// the cache holding at most `win` rows (the main model's context when `win` is larger).
    pub fn load(path: &str, n_ctx: usize, win: usize) -> Result<Dflash> {
        let w = Weights::load_with(path, false)?;
        let meta = Meta::parse(&w.file.metadata)?;
        let arch = meta.str("general.architecture").unwrap_or("");
        if arch != "dflash" {
            return err(format!("{path}: architecture {arch} is not a dflash draft"));
        }
        let h = Hparams::from_file(&w.file)?;
        let mask = meta
            .u32("tokenizer.ggml.mask_token_id")
            .or_else(|| meta.u32("tokenizer.ggml.padding_token_id"))
            .ok_or_else(|| format::Error(format!("{path}: no mask/padding token id to use as the draft's mask")))?;
        let target_layers = meta
            .ints("dflash.target_layers")
            .ok_or_else(|| format::Error(format!("{path}: no dflash.target_layers")))?;
        let target_layers: Vec<u32> = target_layers.into_iter().map(|v| v as u32).collect();
        let block_size = meta.u32("dflash.block_size").unwrap_or(16) as usize;
        let has_dspark = w.tensor("markov_w1.weight").is_some();
        let sample_from_anchor = match meta.get("dflash.sample_from_anchor") {
            Some(Value::Bool(b)) => *b,
            _ => has_dspark,
        };
        if !(2..=32).contains(&block_size) {
            return err(format!("{path}: dflash.block_size {block_size} out of range"));
        }
        if target_layers.is_empty() || target_layers.windows(2).any(|w| w[0] >= w[1]) {
            return err(format!("{path}: dflash.target_layers {target_layers:?} must be ascending"));
        }
        let dm = h.d_model as usize;
        let nl = h.n_layer as usize;
        let tok_norm = w.tensor("token_embd_norm.weight").map(|t| t.f32s()).transpose()?;
        let layer = |s: &str| -> Result<Vec<f32>> { w.need(s)?.f32s() };
        let (enc_norm, out_norm) = (layer("enc.output_norm.weight")?, layer("output_norm.weight")?);
        let conv_k = meta.u32("dflash.conv_kernel_size").unwrap_or(0) as usize;
        let conv_g = meta.u32("dflash.conv_group_size").unwrap_or(0) as usize;
        let conv = if conv_k > 0 && conv_g > 0 {
            if dm % conv_g != 0 {
                return err(format!("{path}: d_model {dm} not divisible by dflash.conv_group_size {conv_g}"));
            }
            let ng = dm / conv_g;
            Some(ConvMeta { k: conv_k, g: conv_g, proj_dim: 2 * conv_k * ng })
        } else {
            None
        };
        let selector = if w.tensor("selector_hidden.weight").is_some() {
            let rank = meta.u32("dflash.selector_rank").unwrap_or(0) as usize;
            let top_k = meta.u32("dflash.selector_top_k").unwrap_or(0) as usize;
            let sp = w.need("selector_predecessor.weight")?;
            let ss = w.need("selector_successor.weight")?;
            let n_vocab = sp.shape().1.min(ss.shape().1);
            if rank == 0 || top_k == 0 || sp.shape().0 != rank || ss.shape().0 != rank {
                return err(format!("{path}: invalid DFlash2 selector metadata/shapes"));
            }
            Some(Selector { rank, top_k, n_vocab })
        } else {
            None
        };
        let dspark = if let Some(w1) = w.tensor("markov_w1.weight") {
            let w2 = w.need("markov_w2.weight")?;
            let rank = w1.shape().0;
            let n_vocab = w1.shape().1;
            let n_vocab_draft = w2.shape().1;
            if rank == 0 || w2.shape().0 != rank {
                return err(format!("{path}: invalid DSpark markov_w1/w2 shapes"));
            }
            let w2_bias = w.tensor("markov_w2.bias").map(|t| t.f32s()).transpose()?;
            let conf_w = match w.tensor("conf_proj.weight") {
                Some(t) => {
                    let cols = t.shape().0;
                    if cols != dm + rank {
                        return err(format!("{path}: conf_proj.weight cols {cols} != {}", dm + rank));
                    }
                    let mut v = vec![0.0f32; cols];
                    kops::dequantize(t.t.ty, &t.data[..t.row_bytes()], &mut v);
                    Some(v)
                }
                None => None,
            };
            let conf_b = match w.tensor("conf_proj.bias") {
                Some(t) => t.f32s()?.first().copied().unwrap_or(0.0),
                None => 0.0,
            };
            Some(DsparkHead { rank, n_vocab, n_vocab_draft, w2_bias, conf_w, conf_b })
        } else {
            None
        };
        let logit_scale = meta.f32("dflash.logit_scale").unwrap_or(0.0);
        let softcap = meta.f32("dflash.final_logit_softcapping").unwrap_or(0.0);
        let softcap_post = matches!(meta.get("dflash.selector_softcap_after_correction"), Some(Value::Bool(true)));
        let sliding_window = meta.u32("dflash.attention.sliding_window").unwrap_or(0) as usize;
        let swa_pattern = meta_bool_array(&meta, "dflash.attention.sliding_window_pattern", nl, sliding_window > 0);
        let rope_pattern = meta_bool_array(&meta, "dflash.attention.rope_pattern", nl, true);
        let (
            mut attn_norm,
            mut ffn_norm,
            mut q_norm,
            mut k_norm,
            mut attn_conv_base,
            mut ffn_conv_base,
            mut moe,
        ) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for l in 0..h.n_layer {
            attn_norm.push(w.layer(l, "attn_norm.weight")?.f32s()?);
            ffn_norm.push(w.layer(l, "ffn_norm.weight")?.f32s()?);
            q_norm.push(w.layer(l, "attn_q_norm.weight")?.f32s()?);
            k_norm.push(w.layer(l, "attn_k_norm.weight")?.f32s()?);
            let ab = w.tensor(&format!("blk.{l}.attn_conv_base")).map(|t| t.f32s()).transpose()?;
            let fb = w.tensor(&format!("blk.{l}.ffn_conv_base")).map(|t| t.f32s()).transpose()?;
            if let Some(c) = &conv {
                if let Some(b) = &ab
                    && b.len() != 2 * c.k * dm
                {
                    return err(format!("{path}: blk.{l}.attn_conv_base len {} != {}", b.len(), 2 * c.k * dm));
                }
                if let Some(b) = &fb
                    && b.len() != 2 * c.k * dm
                {
                    return err(format!("{path}: blk.{l}.ffn_conv_base len {} != {}", b.len(), 2 * c.k * dm));
                }
                if ab.is_some() && w.tensor(&format!("blk.{l}.attn_conv_proj.weight")).is_none() {
                    return err(format!("{path}: blk.{l}.attn_conv_proj.weight missing"));
                }
                if fb.is_some() && w.tensor(&format!("blk.{l}.ffn_conv_proj.weight")).is_none() {
                    return err(format!("{path}: blk.{l}.ffn_conv_proj.weight missing"));
                }
            }
            attn_conv_base.push(ab);
            ffn_conv_base.push(fb);
            // the converter gathered the layer's dense ffn_gate/up/down into a one-expert pack, on the block
            let g = w
                .file
                .blocks
                .iter()
                .find(|b| b.layer == l && b.kind == BlockKind::Moe && b.experts.is_some())
                .or_else(|| w.file.blocks.iter().find(|b| b.layer == l && b.experts.is_some()))
                .and_then(|b| b.experts)
                .ok_or_else(|| format::Error(format!("{path}: draft layer {l}: no feed-forward record")))?;
            moe.push(MoeLayer::load(&w, l, g)?);
        }
        let (nkv, hd) = (h.n_head_kv as usize, h.head_dim as usize);
        let all_swa = sliding_window > 0 && swa_pattern.iter().all(|&b| b);
        let capw = if all_swa {
            win.clamp(1, n_ctx.max(1)).min(sliding_window.max(block_size)).max(block_size)
        } else {
            win.clamp(1, n_ctx.max(1)).max(block_size)
        };
        Ok(Dflash {
            w,
            h,
            mask,
            target_layers,
            block_size,
            sample_from_anchor,
            tok_norm,
            enc_norm,
            out_norm,
            attn_norm,
            ffn_norm,
            q_norm,
            k_norm,
            conv,
            attn_conv_base,
            ffn_conv_base,
            selector,
            dspark,
            draft_head: None,
            logit_scale,
            softcap,
            softcap_post,
            sliding_window,
            swa_pattern,
            rope_pattern,
            moe,
            ck: vec![vec![vec![0i8; capw * hd]; nkv]; nl],
            cks: vec![vec![vec![0.0f32; capw]; nkv]; nl],
            cv: vec![vec![vec![0i8; capw * hd]; nkv]; nl],
            cvs: vec![vec![vec![0.0f32; capw]; nkv]; nl],
            capw,
            nrs: 0,
            total: 0,
        })
    }

    pub fn is_dflash2(&self) -> bool {
        self.selector.is_some()
    }

    pub fn is_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    /// Maximum draft tokens per pass (`block_size` for anchor-first DSpark, `block_size - 1` for DFlash/DFlash2).
    pub fn max_draft(&self) -> usize {
        if self.sample_from_anchor { self.block_size } else { self.block_size.saturating_sub(1) }
    }

    /// The window's width in rows (the capture cap: features older than this are dropped before injection).
    pub fn window_cap(&self) -> usize {
        self.capw
    }

    /// The committed rows the cache still holds: the window's tail of the rows injected so far.
    pub fn rows(&self) -> usize {
        self.nrs
    }

    /// Total committed stream positions injected since load or reset.
    pub fn total_rows(&self) -> usize {
        self.total
    }

    pub fn reset(&mut self) {
        self.nrs = 0;
        self.total = 0;
    }

    /// Snapshots the sliding-window KV cache and stream counters so multi-turn prefix rewinds restore exact drafter state.
    pub fn snapshot(&self) -> DflashSnap {
        DflashSnap {
            ck: self.ck.clone(),
            cks: self.cks.clone(),
            cv: self.cv.clone(),
            cvs: self.cvs.clone(),
            nrs: self.nrs,
            total: self.total,
        }
    }

    /// Restores a previously captured `DflashSnap`.
    pub fn restore(&mut self, snap: &DflashSnap) {
        self.ck.clone_from(&snap.ck);
        self.cks.clone_from(&snap.cks);
        self.cv.clone_from(&snap.cv);
        self.cvs.clone_from(&snap.cvs);
        self.nrs = snap.nrs;
        self.total = snap.total;
    }

    /// Inject n rows: `feat` is the main model's capture of those rows - one block of n x d_model per target layer,
    /// in the order `target_layers` gives - read at positions `total + skip_before..` of the main model's stream.
    pub fn inject(&mut self, feat: &[f32], n: usize, skip_before: usize) -> Result<()> {
        let h = self.h.clone();
        let (dm, nkv, hd) = (h.d_model as usize, h.n_head_kv as usize, h.head_dim as usize);
        let kvd = nkv * hd;
        let wide = self.target_layers.len() * dm;
        if feat.len() != self.target_layers.len() * n * dm {
            return err(format!("dflash inject: {} feature values for {n} rows", feat.len()));
        }
        if n == 0 {
            self.total += skip_before;
            return Ok(());
        }
        let np = n;
        let off = np.saturating_sub(self.capw);
        let n = np - off;
        let mut keep = self.nrs;
        if keep + n > self.capw {
            let drop = keep + n - self.capw;
            for l in 0..self.ck.len() {
                for k in 0..nkv {
                    self.ck[l][k].copy_within(drop * hd..keep * hd, 0);
                    self.cv[l][k].copy_within(drop * hd..keep * hd, 0);
                    self.cks[l][k].copy_within(drop..keep, 0);
                    self.cvs[l][k].copy_within(drop..keep, 0);
                }
            }
            keep -= drop;
        }
        let mut fr = crate::scratch::buf::<f32>("dflash.fr", n * wide);
        for (i, _) in self.target_layers.iter().enumerate() {
            for t in 0..n {
                fr[t * wide + i * dm..t * wide + (i + 1) * dm]
                    .copy_from_slice(&feat[i * np * dm + (off + t) * dm..][..dm]);
            }
        }
        let mut xn = crate::scratch::buf::<f32>("dflash.x", n * dm);
        let mut xq = Q8::new(n * (wide / QK));
        for t in 0..n {
            kops::q8k_quantize(
                &fr[t * wide..(t + 1) * wide],
                xq.view_mut().sub(t * (wide / QK)..(t + 1) * (wide / QK)),
            );
        }
        let fc = self.w.need("fc.weight")?;
        apply_group_multi(&mut [(Mat::of(&fc), &mut xn[..])], xq.view(), n);
        for t in 0..n {
            rms_norm_inplace(&mut xn[t * dm..(t + 1) * dm], &self.enc_norm, h.eps);
        }
        let mut xq2 = Q8::new(n * (dm / QK));
        for t in 0..n {
            kops::q8k_quantize(&xn[t * dm..(t + 1) * dm], xq2.view_mut().sub(t * (dm / QK)..(t + 1) * (dm / QK)));
        }
        let half = (h.n_rot / 2) as usize;
        for l in 0..h.n_layer as usize {
            let (tk, tv) = (self.w.layer(l as u32, "attn_k.weight")?, self.w.layer(l as u32, "attn_v.weight")?);
            let mut kk = crate::scratch::buf::<f32>("dflash.kk", n * kvd);
            let mut vv = crate::scratch::buf::<f32>("dflash.vv", n * kvd);
            let mut jobs = [(Mat::of(&tk), &mut kk[..]), (Mat::of(&tv), &mut vv[..])];
            apply_group_multi(&mut jobs, xq2.view(), n);
            let use_rope = self.rope_pattern[l];
            for t in 0..n {
                let (pos, w) = (self.total + skip_before + off + t, keep + t);
                let (mut cs, mut sn) = (vec![0.0f32; half], vec![0.0f32; half]);
                if use_rope {
                    rope_row(&mut cs, &mut sn, pos as u32, h.n_rot, h.rope_base);
                }
                for k in 0..nkv {
                    let mut v = kk[t * kvd + k * hd..t * kvd + (k + 1) * hd].to_vec();
                    rms_norm_inplace(&mut v, &self.k_norm[l], h.eps);
                    if use_rope {
                        if h.rope_pairs {
                            rope_pairs(&mut v, h.n_rot as usize, &cs, &sn);
                        } else {
                            rope_neox(&mut v, h.n_rot as usize, &cs, &sn);
                        }
                    }
                    self.cks[l][k][w] = quant8(&v, &mut self.ck[l][k][w * hd..w * hd + hd]);
                    self.cvs[l][k][w] =
                        quant8(&vv[t * kvd + k * hd..t * kvd + (k + 1) * hd], &mut self.cv[l][k][w * hd..w * hd + hd]);
                }
            }
        }
        self.nrs = keep + n;
        self.total += skip_before + np;
        Ok(())
    }

    /// One draft pass: the block [last at pos0, `k` mask rows after it] through the draft, and each row's best token
    /// as a proposal. `main` gives the shared embedding and the shared head; `nv_unpad` caps logits to the target
    /// model's unpadded vocabulary (so padded rows on Inkling/Qwen are never proposed). The block's own rows are never
    /// cached.
    pub fn propose(
        &mut self,
        main: &Weights,
        last: u32,
        pos0: u32,
        k: usize,
        nv_unpad: usize,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let h = self.h.clone();
        let (dm, nh, nkv, hd) = (h.d_model as usize, h.n_head as usize, h.n_head_kv as usize, h.head_dim as usize);
        let (qd, kvd, group) = (nh * hd, nkv * hd, nh / nkv);
        let n = if self.sample_from_anchor { k } else { k + 1 };
        let draft_beg = if self.sample_from_anchor { 0 } else { 1 };
        if n > self.capw {
            return err(format!("dflash propose: block of {n} rows wider than the draft window {}", self.capw));
        }
        let toks = std::iter::once(last).chain(std::iter::repeat(self.mask)).take(n).collect::<Vec<_>>();
        let emb = main.need("token_embd.weight")?;
        let rb = emb.row_bytes();
        let emb_cols = emb.shape().0;
        let raw = main.table_rows("token_embd.weight", &toks)?;
        let mut x = vec![0.0f32; n * dm];
        let mut erow = vec![0.0f32; emb_cols];
        for t in 0..n {
            kops::dequantize(emb.t.ty, &raw[t * rb..(t + 1) * rb], &mut erow);
            if let Some(tn) = &self.tok_norm {
                rms_norm(&mut x[t * dm..(t + 1) * dm], &erow[..dm], tn, h.eps);
            } else {
                x[t * dm..(t + 1) * dm].copy_from_slice(&erow[..dm]);
            }
        }
        let half = (h.n_rot / 2) as usize;
        let mut xn = vec![0.0f32; n * dm];
        let mut xconv = vec![0.0f32; n * dm];
        let mut fo = vec![0.0f32; n * dm];
        let mut xq = Q8::new(n * (dm / QK));
        let mut big = vec![0.0f32; n * qd];
        let mut kk = vec![0.0f32; n * kvd];
        let mut vv = vec![0.0f32; n * kvd];
        let mut kn = vec![0.0f32; n * kvd];
        let mut att = vec![0.0f32; n * qd];
        let mut attn_dyn = vec![0.0f32; self.conv.as_ref().map_or(0, |c| n * c.proj_dim)];
        let mut ffn_dyn = vec![0.0f32; self.conv.as_ref().map_or(0, |c| n * c.proj_dim)];
        let nrs = self.rows();
        let cache_pos0 = self.total.saturating_sub(nrs);
        for l in 0..h.n_layer as usize {
            for t in 0..n {
                rms_norm(&mut xn[t * dm..(t + 1) * dm], &x[t * dm..(t + 1) * dm], &self.attn_norm[l], h.eps);
                kops::q8k_quantize(&xn[t * dm..(t + 1) * dm], xq.view_mut().sub(t * (dm / QK)..(t + 1) * (dm / QK)));
            }
            let has_attn_conv = if let (Some(c), Some(base)) = (&self.conv, &self.attn_conv_base[l]) {
                let tp = self.w.layer(l as u32, "attn_conv_proj.weight")?;
                apply_group_multi(&mut [(Mat::of(&tp), &mut attn_dyn[..])], xq.view(), n);
                dflash2_conv(&xn, &attn_dyn, base, 0, n, dm, c.k, c.g, &mut xconv);
                for t in 0..n {
                    kops::q8k_quantize(
                        &xconv[t * dm..(t + 1) * dm],
                        xq.view_mut().sub(t * (dm / QK)..(t + 1) * (dm / QK)),
                    );
                }
                true
            } else {
                false
            };
            let (tq, tk, tv) = (
                self.w.layer(l as u32, "attn_q.weight")?,
                self.w.layer(l as u32, "attn_k.weight")?,
                self.w.layer(l as u32, "attn_v.weight")?,
            );
            let mut jobs = [(Mat::of(&tq), &mut big[..]), (Mat::of(&tk), &mut kk[..]), (Mat::of(&tv), &mut vv[..])];
            apply_group_multi(&mut jobs, xq.view(), n);
            let use_rope = self.rope_pattern[l];
            let (mut cs, mut sn) = (vec![0.0f32; half], vec![0.0f32; half]);
            kn.copy_from_slice(&kk);
            for t in 0..n {
                if use_rope {
                    rope_row(&mut cs, &mut sn, pos0 + t as u32, h.n_rot, h.rope_base);
                }
                for q in 0..nh {
                    let v = &mut big[t * qd + q * hd..t * qd + (q + 1) * hd];
                    rms_norm_inplace(v, &self.q_norm[l], h.eps);
                    if use_rope {
                        if h.rope_pairs {
                            rope_pairs(v, h.n_rot as usize, &cs, &sn);
                        } else {
                            rope_neox(v, h.n_rot as usize, &cs, &sn);
                        }
                    }
                }
                for k_i in 0..nkv {
                    let v = &mut kn[t * kvd + k_i * hd..t * kvd + (k_i + 1) * hd];
                    rms_norm_inplace(v, &self.k_norm[l], h.eps);
                    if use_rope {
                        if h.rope_pairs {
                            rope_pairs(v, h.n_rot as usize, &cs, &sn);
                        } else {
                            rope_neox(v, h.n_rot as usize, &cs, &sn);
                        }
                    }
                }
            }
            let scale = 1.0f32 / (hd as f32).sqrt();
            let swa = if self.swa_pattern[l] { self.sliding_window } else { 0 };
            let len = nrs + n;
            let c_chunks = (group * n).div_ceil(8);
            let att_ptr = SyncPtr::new(&mut att);
            let (ck_l, cks_l, cv_l, cvs_l) = (&self.ck[l], &self.cks[l], &self.cv[l], &self.cvs[l]);
            let (big_ref, kn_ref, vv_ref) = (&big, &kn, &vv);
            crate::pool::par_for(nkv * c_chunks, &|task| {
                let kh = task / c_chunks;
                let c = (task % c_chunks) * 8;
                let m = 8.min(group * n - c);
                let (ckh, csh) = (&ck_l[kh], &cks_l[kh]);
                let (cvh, vs) = (&cv_l[kh], &cvs_l[kh]);
                let mut sc = crate::scratch::buf::<f32>("dflash.sc", 8 * len);
                let mut sums = vec![[0i32; 8]; nrs];
                let (mut q16, mut step) = ([[0i16; FAST_HD_MAX]; 8], [0.0f32; 8]);
                for u in 0..m {
                    let i = c + u;
                    let (qh, j) = (kh * group + i / n, i % n);
                    step[u] = drafter_quantize(&big_ref[j * qd + qh * hd..j * qd + qh * hd + hd], &mut q16[u][..hd]);
                }
                drafter_dots::<8>(ckh, nrs, &q16, hd, &mut sums);
                for r in 0..nrs {
                    let ksc = csh[r] * scale;
                    let kpos = cache_pos0 + r;
                    for u in 0..m {
                        let i = c + u;
                        let j = i % n;
                        let qpos = pos0 as usize + j;
                        sc[u * len + r] = if swa > 0 && qpos >= kpos + swa {
                            f32::NEG_INFINITY
                        } else {
                            sums[r][u] as f32 * step[u] * ksc
                        };
                    }
                }
                for b in 0..n {
                    for u in 0..m {
                        let i = c + u;
                        let (qh, j) = (kh * group + i / n, i % n);
                        sc[u * len + nrs + b] = kops::dot_f32(
                            &big_ref[j * qd + qh * hd..j * qd + qh * hd + hd],
                            &kn_ref[b * kvd + kh * hd..b * kvd + kh * hd + hd],
                        ) * scale;
                    }
                }
                for u in 0..m {
                    let i = c + u;
                    let (qh, j) = (kh * group + i / n, i % n);
                    let row = &mut sc[u * len..u * len + len];
                    let mut mx = f32::NEG_INFINITY;
                    for v in row.iter() {
                        mx = mx.max(*v);
                    }
                    let mut sum = 0.0f32;
                    for v in row.iter_mut() {
                        *v = (*v - mx).exp();
                        sum += *v;
                    }
                    let inv = 1.0f32 / sum;
                    // SAFETY: each `(kh, c + u)` maps bijectively to a unique `(qh, j)` head slice in `att`.
                    let out = unsafe { att_ptr.slice(j * qd + qh * hd, hd) };
                    out.fill(0.0);
                    for r in 0..nrs {
                        let coef = row[r] * inv * vs[r];
                        if coef == 0.0 {
                            continue;
                        }
                        axpy_i8_f32(out, coef, &cvh[r * hd..r * hd + hd]);
                    }
                    for b in 0..n {
                        let p = row[nrs + b] * inv;
                        if p == 0.0 {
                            continue;
                        }
                        let vr = &vv_ref[b * kvd + kh * hd..b * kvd + kh * hd + hd];
                        for (o, &val) in out.iter_mut().zip(vr) {
                            *o += p * val;
                        }
                    }
                }
            });
            let to = self.w.layer(l as u32, "attn_output.weight")?;
            let mut xq2 = Q8::new(n * (qd / QK));
            for t in 0..n {
                kops::q8k_quantize(&att[t * qd..(t + 1) * qd], xq2.view_mut().sub(t * (qd / QK)..(t + 1) * (qd / QK)));
            }
            let mut ox = vec![0.0f32; n * dm];
            apply_group_multi(&mut [(Mat::of(&to), &mut ox[..])], xq2.view(), n);
            if has_attn_conv && let (Some(c), Some(base)) = (&self.conv, &self.attn_conv_base[l]) {
                dflash2_conv(&ox, &attn_dyn, base, 1, n, dm, c.k, c.g, &mut xconv);
                for (dst, &v) in x.iter_mut().zip(&xconv) {
                    *dst += v;
                }
            } else {
                for (dst, &v) in x.iter_mut().zip(&ox) {
                    *dst += v;
                }
            }
            for t in 0..n {
                rms_norm(&mut xn[t * dm..(t + 1) * dm], &x[t * dm..(t + 1) * dm], &self.ffn_norm[l], h.eps);
                kops::q8k_quantize(&xn[t * dm..(t + 1) * dm], xq.view_mut().sub(t * (dm / QK)..(t + 1) * (dm / QK)));
            }
            if let (Some(c), Some(base)) = (&self.conv, &self.ffn_conv_base[l]) {
                let tp = self.w.layer(l as u32, "ffn_conv_proj.weight")?;
                apply_group_multi(&mut [(Mat::of(&tp), &mut ffn_dyn[..])], xq.view(), n);
                dflash2_conv(&xn, &ffn_dyn, base, 0, n, dm, c.k, c.g, &mut xconv);
                for t in 0..n {
                    kops::q8k_quantize(
                        &xconv[t * dm..(t + 1) * dm],
                        xq.view_mut().sub(t * (dm / QK)..(t + 1) * (dm / QK)),
                    );
                }
                fo.fill(0.0);
                moe_tokens(&self.w, &self.moe[l], &xconv, xq.view(), &mut fo, n)?;
                dflash2_conv(&fo, &ffn_dyn, base, 1, n, dm, c.k, c.g, &mut xconv);
                for (dst, &v) in x.iter_mut().zip(&xconv) {
                    *dst += v;
                }
            } else {
                moe_tokens(&self.w, &self.moe[l], &xn, xq.view(), &mut x, n)?;
            }
        }
        // Anchor-first DSpark predicts from rows 0..k; DFlash/DFlash2 skip row 0 (anchor) and predict rows 1..=k.
        let mut xq_k = Q8::new(k * (dm / QK));
        for j in 0..k {
            let t = j + draft_beg;
            rms_norm(&mut xn[j * dm..(j + 1) * dm], &x[t * dm..(t + 1) * dm], &self.out_norm, h.eps);
            kops::q8k_quantize(&xn[j * dm..(j + 1) * dm], xq_k.view_mut().sub(j * (dm / QK)..(j + 1) * (dm / QK)));
        }
        let head = main.head()?;
        let nv_full = head.shape().1;
        let nv_use = if nv_unpad > 0 { nv_unpad.min(nv_full) } else { nv_full };

        if let Some(ds) = &self.dspark {
            let nv_bias = nv_use.min(ds.n_vocab_draft);
            let smart_head = self.draft_head.get_or_insert_with(|| build_smart_draft_head(main, nv_bias));
            let (row_stride, map_ids): (usize, Option<&[u32]>) = if let Some(sh) = smart_head.as_ref() {
                (sh.ids.len(), Some(&sh.ids[..]))
            } else {
                (nv_full, None)
            };
            let mut logits = crate::scratch::buf::<f32>("dflash.logits", k * row_stride);
            if let Some(sh) = smart_head.as_ref() {
                let dmat = Mat { ty: 12, rows: sh.ids.len(), cols: sh.cols, data: &sh.q4_k };
                apply_group_multi(&mut [(dmat, &mut logits[..])], xq_k.view(), k);
            } else {
                apply_group_multi(&mut [(Mat::of(&head), &mut logits[..])], xq_k.view(), k);
            }
            let w1 = self.w.need("markov_w1.weight")?;
            let w2 = self.w.need("markov_w2.weight")?;
            let w1_rb = w1.row_bytes();
            let w2_rb = w2.row_bytes();
            let w2_ty = w2.t.ty;
            let w2_data = w2.data;
            let mut prev_vec = vec![0.0f32; ds.rank];
            let mut rbuf = vec![0.0f32; ds.rank];
            let mut cands: Vec<(f32, usize)> = Vec::with_capacity(512);
            let mut ids = Vec::with_capacity(k);
            let mut confs = Vec::with_capacity(k);
            let mut prev_tok = last;
            for j in 0..k {
                let prev_id = prev_tok.min(ds.n_vocab as u32 - 1);
                let raw_prev = self.w.table_rows("markov_w1.weight", &[prev_id])?;
                kops::dequantize(w1.t.ty, &raw_prev[..w1_rb], &mut prev_vec);
                let conf_opt = ds.conf_w.as_ref().map(|cw| {
                    let dot = kops::dot_f32(&cw[..dm], &xn[j * dm..(j + 1) * dm])
                        + kops::dot_f32(&cw[dm..dm + ds.rank], &prev_vec)
                        + ds.conf_b;
                    crate::ops::sigmoid(dot)
                });
                let base_len = map_ids.map_or(nv_bias, |m| m.len());
                let base_row = &logits[j * row_stride..j * row_stride + base_len];
                let w2b = ds.w2_bias.as_deref();
                // Fast top-candidate shortlist over `base_row + w2_bias` (typically ~40-256 rows instead of 130K,
                // ~0.1 ms total; the target model still verifies every proposal bit-for-bit).
                let mut best_base = f32::NEG_INFINITY;
                let mut best_base_r = 0usize;
                for (pos_i, &v) in base_row.iter().enumerate() {
                    let r = map_ids.map_or(pos_i, |m| m[pos_i] as usize);
                    let b = v + w2b.map_or(0.0, |wb| wb[r]);
                    if b > best_base {
                        best_base = b;
                        best_base_r = r;
                    }
                }
                cands.clear();
                let mut cut = best_base - 11.0;
                for (pos_i, &v) in base_row.iter().enumerate() {
                    let r = map_ids.map_or(pos_i, |m| m[pos_i] as usize);
                    let b = v + w2b.map_or(0.0, |wb| wb[r]);
                    if b >= cut {
                        cands.push((b, r));
                    }
                }
                if cands.len() < 16 {
                    cands.clear();
                    cut = best_base - 16.0;
                    for (pos_i, &v) in base_row.iter().enumerate() {
                        let r = map_ids.map_or(pos_i, |m| m[pos_i] as usize);
                        let b = v + w2b.map_or(0.0, |wb| wb[r]);
                        if b >= cut {
                            cands.push((b, r));
                        }
                    }
                }
                if cands.len() > 256 {
                    let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                    cands.select_nth_unstable_by(255, cmp);
                    cands.truncate(256);
                }
                if cands.is_empty() {
                    cands.push((best_base, best_base_r));
                }
                let mut best_idx = best_base_r;
                let mut best_val = f32::NEG_INFINITY;
                for &(b, r) in &cands {
                    kops::dequantize(w2_ty, &w2_data[r * w2_rb..(r + 1) * w2_rb], &mut rbuf);
                    let sc = b + kops::dot_f32(&rbuf, &prev_vec);
                    if sc > best_val || (sc == best_val && r < best_idx) {
                        best_val = sc;
                        best_idx = r;
                    }
                }
                let chosen = best_idx;
                let conf = conf_opt.unwrap_or(1.0);
                ids.push(chosen as u32);
                confs.push(conf);
                prev_tok = chosen as u32;
            }
            return Ok((ids, confs));
        }

        let mut logits = crate::scratch::buf::<f32>("dflash.logits", k * nv_full);
        apply_group_multi(&mut [(Mat::of(&head), &mut logits[..])], xq_k.view(), k);

        if let Some(sel) = &self.selector {
            let nv_sel = nv_use.min(sel.n_vocab);
            let top_k = sel.top_k.min(nv_sel);
            if self.logit_scale != 0.0 {
                for j in 0..k {
                    for v in &mut logits[j * nv_full..j * nv_full + nv_sel] {
                        *v *= self.logit_scale;
                    }
                }
            }
            if self.softcap > 0.0 && !self.softcap_post {
                let sc = self.softcap;
                let inv = 1.0 / sc;
                for j in 0..k {
                    for v in &mut logits[j * nv_full..j * nv_full + nv_sel] {
                        *v = (*v * inv).tanh() * sc;
                    }
                }
            }
            let t_sh = self.w.need("selector_hidden.weight")?;
            let mut gate = vec![0.0f32; k * sel.rank];
            apply_group_multi(&mut [(Mat::of(&t_sh), &mut gate[..])], xq_k.view(), k);
            let sp = self.w.need("selector_predecessor.weight")?;
            let ss = self.w.need("selector_successor.weight")?;
            let sp_rb = sp.row_bytes();
            let ss_rb = ss.row_bytes();
            let mut prev_vec = vec![0.0f32; sel.rank];
            let mut cond = vec![0.0f32; sel.rank];
            let mut succ_vec = vec![0.0f32; sel.rank];
            let mut cands: Vec<(f32, u32)> = Vec::with_capacity(nv_sel);
            let mut scores = vec![0.0f32; top_k];
            let mut ids = Vec::with_capacity(k);
            let mut confs = Vec::with_capacity(k);
            let mut prev_tok = last;
            for j in 0..k {
                let row = &logits[j * nv_full..j * nv_full + nv_sel];
                cands.clear();
                cands.extend(row.iter().enumerate().map(|(idx, &v)| (v, idx as u32)));
                let cmp = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                if top_k < cands.len() {
                    cands.select_nth_unstable_by(top_k - 1, cmp);
                    cands.truncate(top_k);
                }
                cands.sort_by(cmp);
                let prev_id = prev_tok.min(sel.n_vocab as u32 - 1);
                let raw_prev = self.w.table_rows("selector_predecessor.weight", &[prev_id])?;
                kops::dequantize(sp.t.ty, &raw_prev[..sp_rb], &mut prev_vec);
                let g_row = &gate[j * sel.rank..(j + 1) * sel.rank];
                for r in 0..sel.rank {
                    cond[r] = prev_vec[r] * g_row[r];
                }
                let cand_ids: Vec<u32> = cands.iter().map(|&(_, id)| id).collect();
                let raw_succ = self.w.table_rows("selector_successor.weight", &cand_ids)?;
                for c in 0..top_k {
                    kops::dequantize(ss.t.ty, &raw_succ[c * ss_rb..(c + 1) * ss_rb], &mut succ_vec);
                    let mut sc = cands[c].0 + kops::dot_f32(&succ_vec, &cond);
                    if self.softcap > 0.0 && self.softcap_post {
                        sc = (sc / self.softcap).tanh() * self.softcap;
                    }
                    scores[c] = sc;
                }
                let best_c = crate::ops::argmax(&scores) as usize;
                let mx = scores[best_c];
                let sum: f32 = scores.iter().map(|v| (v - mx).exp()).sum();
                let chosen = cand_ids[best_c];
                ids.push(chosen);
                confs.push(1.0 / sum);
                prev_tok = chosen;
            }
            return Ok((ids, confs));
        }

        let mut ids = Vec::with_capacity(k);
        let mut confs = Vec::with_capacity(k);
        for j in 0..k {
            let row = &logits[j * nv_full..j * nv_full + nv_use];
            let a = crate::ops::argmax(row) as usize;
            let sum: f32 = row.iter().map(|v| (v - row[a]).exp()).sum();
            ids.push(a as u32);
            confs.push(1.0 / sum);
        }
        Ok((ids, confs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axpy_i8_f32_matches_scalar() {
        for &hd in &[128usize, 256] {
            let mut got: Vec<f32> = (0..hd).map(|i| (i as f32) * 0.125 - 7.5).collect();
            let mut want = got.clone();
            let vr: Vec<i8> = (0..hd).map(|i| (((i * 37 + 11) % 255) as i32 - 127) as i8).collect();
            let coef = 0.031_738_28f32;
            axpy_i8_f32(&mut got, coef, &vr);
            for (o, &v) in want.iter_mut().zip(&vr) {
                *o += coef * v as f32;
            }
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "hd={hd}");
        }
    }

    #[test]
    fn dflash2_conv_matches_scalar_ref() {
        let (n, dm, k, g) = (5usize, 8usize, 2usize, 4usize);
        let ng = dm / g;
        let hidden: Vec<f32> = (0..n * dm).map(|i| (i as f32) * 0.1 + 0.5).collect();
        let base: Vec<f32> = (0..2 * k * dm).map(|i| (i as f32) * 0.05 - 0.2).collect();
        let dynamic: Vec<f32> = (0..n * 2 * k * ng).map(|i| (i as f32) * 0.03 + 0.1).collect();
        for side in 0..2 {
            let mut got = vec![0.0f32; n * dm];
            dflash2_conv(&hidden, &dynamic, &base, side, n, dm, k, g, &mut got);
            for t in 0..n {
                for c in 0..dm {
                    let mut acc = 0.0f32;
                    for tap in 0..k {
                        if t >= tap {
                            let b = base[(side * k + tap) * dm + c];
                            let d = dynamic[((t * 2 + side) * k + tap) * ng + (c / g)];
                            acc += (b + d) * hidden[(t - tap) * dm + c];
                        }
                    }
                    assert!((got[t * dm + c] - acc).abs() < 1e-6, "side={side} t={t} c={c}");
                }
            }
        }
    }
}
