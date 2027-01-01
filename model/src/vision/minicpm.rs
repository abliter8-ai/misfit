//! minicpm.rs - independent MiniCPM-o 5.5 BF16 SigLIP vision tower (`minicpmv4_7_vision`), inserted 2x2
//! window-attention merger (`vit_merger`), and 2x2 downsample MLP (`resampler.mlp.0`).
//!
//! Zero dependency on external `faf` services, binaries, or libraries: loads weights directly from a validated
//! BF16 `.faf` v7 pack (`minicpm_pack::FafVisionPack`) and executes deterministically over `crate::pool` (split by
//! output rows, never across a reduction sum, so results repeat bit-for-bit across thread counts).
//!
//! Optional GPU (`--features hip`) and XDNA 2 AIE2P runners plug in behind the same `MiniCpmBackend` interface
//! while preserving the CPU oracle for verification and explicit fallback reporting.

use super::minicpm_pack::{FafVisionPack, f32_to_bf16_rne};
use crate::pool::{self, SyncPtr};
use std::time::Instant;

/// Architectural parameters validated against `vision.faf` metadata.
#[derive(Clone, Debug)]
pub struct MiniCpmVisionConfig {
    pub hidden_size: usize,       // 1152
    pub intermediate_size: usize, // 4304
    pub merger_ffn_size: usize,   // 17216
    pub num_heads: usize,         // 16
    pub head_dim: usize,          // 72
    pub depth: usize,             // 27
    pub insert_layer_id: usize,   // 6 (checked against golden fixture: 0-indexed after layer 5 vs 6)
    pub patch_size: usize,        // 14
    pub image_size: usize,        // 980 -> 70x70 learned pos table (4900)
    pub num_positions: usize,     // 4900
    pub out_hidden_size: usize,   // 2048
    pub eps: f32,                 // 1e-6
    pub patch_in_cols: usize,     // 588 (3 * 14 * 14)
    pub patch_padded_cols: usize, // 592 in pack
}

#[derive(Clone, Debug)]
pub struct LinearBf16 {
    pub rows: usize,
    pub cols: usize,
    /// Row-major BF16 weights (`rows * cols`).
    pub weight_bf16: Vec<u16>,
    /// Bias (`rows`), widened to f32.
    pub bias: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct LayerNormParams {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct EncoderLayerWeights {
    pub ln1: LayerNormParams,
    pub qkv: LinearBf16,
    pub out_proj: LinearBf16,
    pub ln2: LayerNormParams,
    pub fc1: LinearBf16,
    pub fc2: LinearBf16,
}

#[derive(Clone, Debug)]
pub struct VitMergerWeights {
    pub ln1: LayerNormParams,
    pub qkv: LinearBf16,
    pub out_proj: LinearBf16,
    pub pre_norm: LayerNormParams,
    pub linear_1: LinearBf16,
    pub linear_2: LinearBf16,
}

#[derive(Clone, Debug)]
pub struct ResamplerWeights {
    pub pre_norm: LayerNormParams,
    pub linear_1: LinearBf16,
    pub linear_2: LinearBf16,
}

/// Complete BF16 weights for MiniCPM-o 5.5 vision + merger + resampler.
pub struct MiniCpmVision {
    pub cfg: MiniCpmVisionConfig,
    /// Patch embedding weights sliced to unpadded `1152 x 588` (after verifying trailing columns are zero).
    pub patch_weight_bf16: Vec<u16>,
    pub patch_bias: Vec<f32>,
    pub pos_emb_bf16: Vec<u16>,
    pub layers: Vec<EncoderLayerWeights>,
    pub vit_merger: VitMergerWeights,
    pub post_ln: LayerNormParams,
    pub resampler: ResamplerWeights,
}

/// Intermediate reference checkpoints and final embeddings produced by a vision forward pass.
#[derive(Clone, Debug)]
pub struct VisionCheckpoints {
    pub tgt_h: usize,
    pub tgt_w: usize,
    pub embed_out: Vec<f32>,   // [H*W, 1152]
    pub layer5_out: Vec<f32>,  // [H*W, 1152]
    pub merger_out: Vec<f32>,  // [(H/2)*(W/2), 1152]
    pub post_ln_out: Vec<f32>, // [(H/2)*(W/2), 1152]
    pub resampler_out: Vec<f32>, // [(H/4)*(W/4), 2048]
    pub stage_ms: StageTimings,
}

#[derive(Clone, Debug, Default)]
pub struct StageTimings {
    pub embed_ms: f64,
    pub layers_pre_ms: f64,
    pub merger_ms: f64,
    pub layers_post_ms: f64,
    pub post_ln_ms: f64,
    pub resampler_ms: f64,
    pub total_ms: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuMode {
    /// Pure scalar reference (strictly portable, used as ground-truth oracle for kernels).
    Scalar,
    /// Deterministic SIMD/AVX2/AVX-512 FMA tiled GEMM (row-split across `crate::pool`).
    Fast,
}

impl MiniCpmVision {
    /// Load and strictly validate all 347 tensors from `vision.faf`.
    pub fn load_faf(path: &str) -> Result<Self, String> {
        let pack = FafVisionPack::open(path)?;
        let get_usize = |k: &str| -> Result<usize, String> {
            pack.kv
                .get(k)
                .ok_or_else(|| format!("missing kv {k}"))?
                .parse::<usize>()
                .map_err(|e| format!("invalid kv {k}: {e}"))
        };
        let hidden_size = get_usize("hidden_size")?;
        let intermediate_size = get_usize("intermediate_size")?;
        let num_heads = get_usize("num_heads")?;
        let depth = get_usize("depth")?;
        let insert_layer_id = get_usize("insert_layer_id")?;
        let patch_size = get_usize("patch_size")?;
        let image_size = get_usize("image_size")?;
        let out_hidden_size = get_usize("out_hidden_size")?;
        let eps: f32 = pack
            .kv
            .get("layer_norm_eps")
            .ok_or("missing kv layer_norm_eps")?
            .parse()
            .map_err(|e| format!("invalid layer_norm_eps: {e}"))?;

        if hidden_size == 0 || !hidden_size.is_multiple_of(num_heads) {
            return Err(format!("hidden_size {hidden_size} not divisible by num_heads {num_heads}"));
        }
        if image_size == 0 || !image_size.is_multiple_of(patch_size) {
            return Err(format!("image_size {image_size} not divisible by patch_size {patch_size}"));
        }
        let side = image_size / patch_size;
        let num_positions = side * side;
        let head_dim = hidden_size / num_heads;
        let patch_in_cols = 3 * patch_size * patch_size;

        let pe_info = pack
            .tensors
            .get("vpm.embeddings.patch_embedding.weight")
            .ok_or("missing vpm.embeddings.patch_embedding.weight")?;
        if pe_info.dims.len() != 2 || pe_info.dims[0] != hidden_size || pe_info.dims[1] < patch_in_cols {
            return Err(format!("unexpected patch_embedding.weight shape {:?}", pe_info.dims));
        }
        let patch_padded_cols = pe_info.dims[1];
        let pe_raw = pack.tensor_bf16("vpm.embeddings.patch_embedding.weight", &[hidden_size, patch_padded_cols])?;
        let mut patch_weight_bf16 = Vec::with_capacity(hidden_size * patch_in_cols);
        for r in 0..hidden_size {
            let row = &pe_raw[r * patch_padded_cols..(r + 1) * patch_padded_cols];
            for &pad_v in &row[patch_in_cols..] {
                if pad_v != 0 {
                    return Err(format!(
                        "patch_embedding.weight row {r} has non-zero padding value {pad_v:#x} past col {patch_in_cols}"
                    ));
                }
            }
            patch_weight_bf16.extend_from_slice(&row[..patch_in_cols]);
        }
        let patch_bias = pack.tensor_f32("vpm.embeddings.patch_embedding.bias", &[hidden_size])?;
        let pos_emb_bf16 = pack.tensor_bf16("vpm.embeddings.position_embedding.weight", &[num_positions, hidden_size])?;

        let load_ln = |prefix: &str, dim: usize| -> Result<LayerNormParams, String> {
            Ok(LayerNormParams {
                weight: pack.tensor_f32(&format!("{prefix}.weight"), &[dim])?,
                bias: pack.tensor_f32(&format!("{prefix}.bias"), &[dim])?,
            })
        };
        let load_lin = |prefix: &str, rows: usize, cols: usize| -> Result<LinearBf16, String> {
            Ok(LinearBf16 {
                rows,
                cols,
                weight_bf16: pack.tensor_bf16(&format!("{prefix}.weight"), &[rows, cols])?,
                bias: pack.tensor_f32(&format!("{prefix}.bias"), &[rows])?,
            })
        };

        let mut layers = Vec::with_capacity(depth);
        for i in 0..depth {
            let p = format!("vpm.encoder.layers.{i}");
            layers.push(EncoderLayerWeights {
                ln1: load_ln(&format!("{p}.layer_norm1"), hidden_size)?,
                qkv: load_lin(&format!("{p}.self_attn.qkv"), 3 * hidden_size, hidden_size)?,
                out_proj: load_lin(&format!("{p}.self_attn.out_proj"), hidden_size, hidden_size)?,
                ln2: load_ln(&format!("{p}.layer_norm2"), hidden_size)?,
                fc1: load_lin(&format!("{p}.mlp.fc1"), intermediate_size, hidden_size)?,
                fc2: load_lin(&format!("{p}.mlp.fc2"), hidden_size, intermediate_size)?,
            });
        }

        let m_in = hidden_size * 4;
        let m_ff_info = pack
            .tensors
            .get("vpm.vit_merger.linear_1.weight")
            .ok_or("missing vpm.vit_merger.linear_1.weight")?;
        if m_ff_info.dims.len() != 2 || m_ff_info.dims[1] != m_in {
            return Err(format!("unexpected vit_merger.linear_1.weight dims {:?}", m_ff_info.dims));
        }
        let merger_ffn_size = m_ff_info.dims[0];

        let vit_merger = VitMergerWeights {
            ln1: load_ln("vpm.vit_merger.layer_norm1", hidden_size)?,
            qkv: load_lin("vpm.vit_merger.self_attn.qkv", 3 * hidden_size, hidden_size)?,
            out_proj: load_lin("vpm.vit_merger.self_attn.out_proj", hidden_size, hidden_size)?,
            pre_norm: load_ln("vpm.vit_merger.pre_norm", m_in)?,
            linear_1: load_lin("vpm.vit_merger.linear_1", merger_ffn_size, m_in)?,
            linear_2: load_lin("vpm.vit_merger.linear_2", hidden_size, merger_ffn_size)?,
        };

        let post_ln = load_ln("vpm.post_layernorm", hidden_size)?;
        let resampler = ResamplerWeights {
            pre_norm: load_ln("resampler.mlp.0.pre_norm", m_in)?,
            linear_1: load_lin("resampler.mlp.0.linear_1", m_in, m_in)?,
            linear_2: load_lin("resampler.mlp.0.linear_2", out_hidden_size, m_in)?,
        };

        // Ensure no unexpected extra tensors were silently ignored.
        let expected_tensors = 3 + depth * 12 + 12 + 2 + 6;
        if pack.tensors.len() != expected_tensors {
            return Err(format!(
                "{path}: unexpected tensor count {} (expected {expected_tensors} for depth={depth})",
                pack.tensors.len()
            ));
        }

        Ok(Self {
            cfg: MiniCpmVisionConfig {
                hidden_size,
                intermediate_size,
                merger_ffn_size,
                num_heads,
                head_dim,
                depth,
                insert_layer_id,
                patch_size,
                image_size,
                num_positions,
                out_hidden_size,
                eps,
                patch_in_cols,
                patch_padded_cols,
            },
            patch_weight_bf16,
            patch_bias,
            pos_emb_bf16,
            layers,
            vit_merger,
            post_ln,
            resampler,
        })
    }

    /// Nearest-neighbor 2D position ids matching `transformers.vision_utils.get_vision_nearest_position_ids`.
    pub fn nearest_position_ids(&self, h: usize, w: usize) -> Vec<usize> {
        let side = self.cfg.image_size / self.cfg.patch_size;
        let inv = 1.0f32 / side as f32;
        // torch.arange(1/side, 1.0, 1/side) in f32 (length side - 1)
        let mut boundaries = Vec::with_capacity(side.saturating_sub(1));
        let mut k = 1usize;
        while k < side {
            let b = k as f32 * inv;
            if b < 1.0f32 {
                boundaries.push(b);
            }
            k += 1;
        }
        let bucket = |coord: f32| -> usize {
            // right=True: count of boundaries <= coord
            let mut idx = 0usize;
            while idx < boundaries.len() && boundaries[idx] <= coord {
                idx += 1;
            }
            idx.min(side - 1)
        };
        let mut ids = Vec::with_capacity(h * w);
        for r in 0..h {
            let bh = bucket(r as f32 / h as f32);
            for c in 0..w {
                let bw = bucket(c as f32 / w as f32);
                ids.push(bh * side + bw);
            }
        }
        ids
    }

    /// Unfold packed `pixel_values` (`[3, P, N * P]`) into patch-major matrix `[N, 3 * P * P]`.
    pub fn unpack_patches(&self, pixel_values: &[f32], n_patches: usize) -> Result<Vec<f32>, String> {
        let p = self.cfg.patch_size;
        let expect = 3 * p * n_patches * p;
        if pixel_values.len() != expect {
            return Err(format!("pixel_values length {} != expected {expect} for {n_patches} patches", pixel_values.len()));
        }
        let cp = 3 * p * p;
        let mut patches = vec![0.0f32; n_patches * cp];
        let plane_stride = p * n_patches * p;
        let row_stride = n_patches * p;
        for patch_i in 0..n_patches {
            let dst = &mut patches[patch_i * cp..(patch_i + 1) * cp];
            for c in 0..3 {
                for py in 0..p {
                    let src_off = c * plane_stride + py * row_stride + patch_i * p;
                    let dst_off = c * p * p + py * p;
                    dst[dst_off..dst_off + p].copy_from_slice(&pixel_values[src_off..src_off + p]);
                }
            }
        }
        Ok(patches)
    }

    /// 2x2 window reorder index for `(h, w)` grid divisible by 2.
    pub fn window_index_2x2(h: usize, w: usize) -> Result<Vec<usize>, String> {
        if !h.is_multiple_of(2) || !w.is_multiple_of(2) {
            return Err(format!("grid ({h}, {w}) must be divisible by 2x2 window kernel"));
        }
        let mut idx = Vec::with_capacity(h * w);
        for by in 0..h / 2 {
            for bx in 0..w / 2 {
                let y0 = by * 2;
                let x0 = bx * 2;
                idx.push(y0 * w + x0);
                idx.push(y0 * w + x0 + 1);
                idx.push((y0 + 1) * w + x0);
                idx.push((y0 + 1) * w + x0 + 1);
            }
        }
        Ok(idx)
    }

    /// Run full MiniCPM-o 5.5 vision tower + merger + resampler on frozen `pixel_values` `[3, 14, N*14]` and `tgt_sizes`.
    /// `insert_after_layer`: 0-indexed encoder layer after which `vit_merger` is inserted (e.g. `6` matches HF
    /// `if layer_index == insert_layer_id`, `5` inserts immediately after `layers[5]`).
    /// `round_bf16_act`: when true, rounds stage outputs/linear inputs to BF16 RNE matching BF16 PyTorch eager mode.
    pub fn forward_cpu(
        &self,
        pixel_values: &[f32],
        tgt_h: usize,
        tgt_w: usize,
        mode: CpuMode,
        insert_after_layer: usize,
        round_bf16_act: bool,
    ) -> Result<VisionCheckpoints, String> {
        if !tgt_h.is_multiple_of(4) || !tgt_w.is_multiple_of(4) {
            return Err(format!("tgt_sizes ({tgt_h}, {tgt_w}) must be divisible by 4 for two 2x2 merges"));
        }
        if insert_after_layer >= self.cfg.depth {
            return Err(format!("insert_after_layer {insert_after_layer} >= depth {}", self.cfg.depth));
        }

        let t_all = Instant::now();
        let mut st = StageTimings::default();
        let d = self.cfg.hidden_size;
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim;
        let eps = self.cfg.eps;
        let n = tgt_h * tgt_w;

        // 1. Patch embedding + nearest-neighbor 2D positional embedding
        let t0 = Instant::now();
        let patches = self.unpack_patches(pixel_values, n)?;
        let mut x = linear_bf16_cpu(&patches, n, &self.patch_weight_bf16, self.cfg.patch_in_cols, &self.patch_bias, d, mode);
        let pos_ids = self.nearest_position_ids(tgt_h, tgt_w);
        for p in 0..n {
            let src = &self.pos_emb_bf16[pos_ids[p] * d..(pos_ids[p] + 1) * d];
            let dst = &mut x[p * d..(p + 1) * d];
            for j in 0..d {
                dst[j] += bf16_to_f32(src[j]);
            }
        }
        if round_bf16_act {
            round_inplace_bf16(&mut x);
        }
        let embed_out = x.clone();
        st.embed_ms = t0.elapsed().as_secs_f64() * 1e3;

        // 2. Encoder layers 0..=insert_after_layer
        let t1 = Instant::now();
        let mut layer5_out = Vec::new();
        for li in 0..=insert_after_layer {
            x = encoder_layer_cpu(&x, n, &self.layers[li], nh, hd, eps, mode, round_bf16_act);
            if li == 5 {
                layer5_out = x.clone();
            }
        }
        st.layers_pre_ms = t1.elapsed().as_secs_f64() * 1e3;

        // 3. Inserted 2x2 window-attention merger (`vit_merger`)
        let t2 = Instant::now();
        let m_tokens = n / 4;
        let win_idx = Self::window_index_2x2(tgt_h, tgt_w)?;
        let ln1 = layernorm_cpu(&x, n, d, &self.vit_merger.ln1, eps, round_bf16_act);
        let mut ln_w = vec![0.0f32; n * d];
        let mut res_w = vec![0.0f32; n * d];
        for (dst_i, &src_i) in win_idx.iter().enumerate() {
            ln_w[dst_i * d..(dst_i + 1) * d].copy_from_slice(&ln1[src_i * d..(src_i + 1) * d]);
            res_w[dst_i * d..(dst_i + 1) * d].copy_from_slice(&x[src_i * d..(src_i + 1) * d]);
        }
        let qkv = linear_bf16_cpu(&ln_w, n, &self.vit_merger.qkv.weight_bf16, d, &self.vit_merger.qkv.bias, 3 * d, mode);
        let attn = windowed_attn_cpu(&qkv, m_tokens, 4, nh, hd, round_bf16_act);
        let attn_out = linear_bf16_cpu(&attn, n, &self.vit_merger.out_proj.weight_bf16, d, &self.vit_merger.out_proj.bias, d, mode);
        let mut hw = vec![0.0f32; n * d];
        for i in 0..n * d {
            hw[i] = res_w[i] + attn_out[i];
        }
        if round_bf16_act {
            round_inplace_bf16(&mut hw);
        }
        let mut patch_res = vec![0.0f32; m_tokens * d];
        for wi in 0..m_tokens {
            for j in 0..d {
                let s = hw[(wi * 4) * d + j]
                    + hw[(wi * 4 + 1) * d + j]
                    + hw[(wi * 4 + 2) * d + j]
                    + hw[(wi * 4 + 3) * d + j];
                patch_res[wi * d + j] = s * 0.25;
            }
        }
        let m_in = 4 * d;
        let pre = layernorm_cpu(&hw, m_tokens, m_in, &self.vit_merger.pre_norm, eps, round_bf16_act);
        let mut h1 = linear_bf16_cpu(
            &pre,
            m_tokens,
            &self.vit_merger.linear_1.weight_bf16,
            m_in,
            &self.vit_merger.linear_1.bias,
            self.cfg.merger_ffn_size,
            mode,
        );
        gelu_tanh_inplace(&mut h1, round_bf16_act);
        let mut m_out = linear_bf16_cpu(
            &h1,
            m_tokens,
            &self.vit_merger.linear_2.weight_bf16,
            self.cfg.merger_ffn_size,
            &self.vit_merger.linear_2.bias,
            d,
            mode,
        );
        for i in 0..m_tokens * d {
            m_out[i] += patch_res[i];
        }
        if round_bf16_act {
            round_inplace_bf16(&mut m_out);
        }
        let merger_out = m_out;
        x = merger_out.clone();
        st.merger_ms = t2.elapsed().as_secs_f64() * 1e3;

        // 4. Encoder layers (insert_after_layer + 1)..depth
        let t3 = Instant::now();
        for li in (insert_after_layer + 1)..self.cfg.depth {
            x = encoder_layer_cpu(&x, m_tokens, &self.layers[li], nh, hd, eps, mode, round_bf16_act);
        }
        st.layers_post_ms = t3.elapsed().as_secs_f64() * 1e3;

        // 5. Post-layernorm
        let t4 = Instant::now();
        let post_ln_out = layernorm_cpu(&x, m_tokens, d, &self.post_ln, eps, round_bf16_act);
        st.post_ln_ms = t4.elapsed().as_secs_f64() * 1e3;

        // 6. Resampler (`MiniCPMV4_7DownsampleMLP`: 2x2 spatial merge + LN + Linear + exact GELU + Linear)
        let t5 = Instant::now();
        let h2 = tgt_h / 2;
        let w2 = tgt_w / 2;
        let r_idx = Self::window_index_2x2(h2, w2)?;
        let r_tokens = m_tokens / 4;
        let mut r_flat = vec![0.0f32; m_tokens * d];
        for (dst_i, &src_i) in r_idx.iter().enumerate() {
            r_flat[dst_i * d..(dst_i + 1) * d].copy_from_slice(&post_ln_out[src_i * d..(src_i + 1) * d]);
        }
        let r_pre = layernorm_cpu(&r_flat, r_tokens, m_in, &self.resampler.pre_norm, eps, round_bf16_act);
        let mut r_h = linear_bf16_cpu(&r_pre, r_tokens, &self.resampler.linear_1.weight_bf16, m_in, &self.resampler.linear_1.bias, m_in, mode);
        gelu_exact_inplace(&mut r_h, round_bf16_act);
        let mut resampler_out = linear_bf16_cpu(
            &r_h,
            r_tokens,
            &self.resampler.linear_2.weight_bf16,
            m_in,
            &self.resampler.linear_2.bias,
            self.cfg.out_hidden_size,
            mode,
        );
        if round_bf16_act {
            round_inplace_bf16(&mut resampler_out);
        }
        st.resampler_ms = t5.elapsed().as_secs_f64() * 1e3;
        st.total_ms = t_all.elapsed().as_secs_f64() * 1e3;

        Ok(VisionCheckpoints {
            tgt_h,
            tgt_w,
            embed_out,
            layer5_out,
            merger_out,
            post_ln_out,
            resampler_out,
            stage_ms: st,
        })
    }

    /// Run a single encoder block (`layer_idx`) on input `[n_tokens, 1152]` — used for block-level HIP/XDNA checks.
    pub fn forward_block_cpu(
        &self,
        layer_idx: usize,
        input: &[f32],
        n_tokens: usize,
        mode: CpuMode,
        round_bf16_act: bool,
    ) -> Result<Vec<f32>, String> {
        let ly = self.layers.get(layer_idx).ok_or_else(|| format!("layer_idx {layer_idx} out of range"))?;
        if input.len() != n_tokens * self.cfg.hidden_size {
            return Err("input shape mismatch".into());
        }
        Ok(encoder_layer_cpu(input, n_tokens, ly, self.cfg.num_heads, self.cfg.head_dim, self.cfg.eps, mode, round_bf16_act))
    }

    /// Create a device-resident HIP runner (reusable across frames with zero weight re-upload).
    #[cfg(feature = "hip")]
    pub fn create_hip(&self, max_tokens: usize) -> Result<kernels::hip::minicpm_vit::HipMiniCpmVit, String> {
        use kernels::hip::minicpm_vit::{HipMiniCpmVit, HipVitCreateDesc, HipVitLayerDesc, HipVitLinDesc, HipVitLnDesc};
        let mk_lin = |l: &LinearBf16| HipVitLinDesc {
            w: l.weight_bf16.as_ptr(),
            b: l.bias.as_ptr(),
            rows: l.rows as i32,
            cols: l.cols as i32,
        };
        let mk_ln = |l: &LayerNormParams| HipVitLnDesc {
            w: l.weight.as_ptr(),
            b: l.bias.as_ptr(),
            dim: l.weight.len() as i32,
        };
        let layers: Vec<HipVitLayerDesc> = self
            .layers
            .iter()
            .map(|ly| HipVitLayerDesc {
                ln1: mk_ln(&ly.ln1),
                qkv: mk_lin(&ly.qkv),
                out_proj: mk_lin(&ly.out_proj),
                ln2: mk_ln(&ly.ln2),
                fc1: mk_lin(&ly.fc1),
                fc2: mk_lin(&ly.fc2),
            })
            .collect();
        let desc = HipVitCreateDesc {
            hidden_size: self.cfg.hidden_size as i32,
            intermediate_size: self.cfg.intermediate_size as i32,
            merger_ffn_size: self.cfg.merger_ffn_size as i32,
            num_heads: self.cfg.num_heads as i32,
            head_dim: self.cfg.head_dim as i32,
            depth: self.cfg.depth as i32,
            patch_in_cols: self.cfg.patch_in_cols as i32,
            num_positions: self.cfg.num_positions as i32,
            out_hidden_size: self.cfg.out_hidden_size as i32,
            eps: self.cfg.eps,
            max_tokens: max_tokens as i32,
            patch_w: self.patch_weight_bf16.as_ptr(),
            patch_b: self.patch_bias.as_ptr(),
            pos_emb: self.pos_emb_bf16.as_ptr(),
            layers: layers.as_ptr(),
            m_ln1: mk_ln(&self.vit_merger.ln1),
            m_qkv: mk_lin(&self.vit_merger.qkv),
            m_out: mk_lin(&self.vit_merger.out_proj),
            m_pre: mk_ln(&self.vit_merger.pre_norm),
            m_l1: mk_lin(&self.vit_merger.linear_1),
            m_l2: mk_lin(&self.vit_merger.linear_2),
            post_ln: mk_ln(&self.post_ln),
            r_pre: mk_ln(&self.resampler.pre_norm),
            r_l1: mk_lin(&self.resampler.linear_1),
            r_l2: mk_lin(&self.resampler.linear_2),
        };
        // SAFETY: `self` and `layers` outlive the synchronous upload call.
        unsafe { HipMiniCpmVit::create(&desc) }
    }

    /// Run MiniCPM-o 5.5 vision + merger + resampler on an already-initialized HIP device context.
    #[cfg(feature = "hip")]
    pub fn forward_hip_with(
        &self,
        hip: &mut kernels::hip::minicpm_vit::HipMiniCpmVit,
        patches_bf16: &[u16],
        tgt_h: usize,
        tgt_w: usize,
        insert_after_layer: usize,
        round_bf16_act: bool,
        want_intermediates: bool,
    ) -> Result<VisionCheckpoints, String> {
        if !tgt_h.is_multiple_of(4) || !tgt_w.is_multiple_of(4) {
            return Err(format!("tgt_sizes ({tgt_h}, {tgt_w}) must be divisible by 4"));
        }
        let n = tgt_h * tgt_w;
        let m_tokens = n / 4;
        let r_tokens = m_tokens / 4;
        let d = self.cfg.hidden_size;
        let pos_ids: Vec<i32> = self.nearest_position_ids(tgt_h, tgt_w).into_iter().map(|x| x as i32).collect();
        let win_idx1: Vec<i32> = Self::window_index_2x2(tgt_h, tgt_w)?.into_iter().map(|x| x as i32).collect();
        let win_idx2: Vec<i32> = Self::window_index_2x2(tgt_h / 2, tgt_w / 2)?.into_iter().map(|x| x as i32).collect();
        let mut embed_out = if want_intermediates { vec![0.0f32; n * d] } else { Vec::new() };
        let mut layer5_out = if want_intermediates { vec![0.0f32; n * d] } else { Vec::new() };
        let mut merger_out = if want_intermediates { vec![0.0f32; m_tokens * d] } else { Vec::new() };
        let mut post_ln_out = if want_intermediates { vec![0.0f32; m_tokens * d] } else { Vec::new() };
        let mut resampler_out = vec![0.0f32; r_tokens * self.cfg.out_hidden_size];

        let t0 = Instant::now();
        let sms = hip.forward(
            patches_bf16,
            &pos_ids,
            &win_idx1,
            &win_idx2,
            n,
            insert_after_layer,
            round_bf16_act,
            want_intermediates.then_some(embed_out.as_mut_slice()),
            want_intermediates.then_some(layer5_out.as_mut_slice()),
            want_intermediates.then_some(merger_out.as_mut_slice()),
            want_intermediates.then_some(post_ln_out.as_mut_slice()),
            Some(resampler_out.as_mut_slice()),
        )?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        Ok(VisionCheckpoints {
            tgt_h,
            tgt_w,
            embed_out,
            layer5_out,
            merger_out,
            post_ln_out,
            resampler_out,
            stage_ms: StageTimings {
                embed_ms: sms[0],
                layers_pre_ms: sms[1],
                merger_ms: sms[2],
                layers_post_ms: sms[3],
                post_ln_ms: sms[4],
                resampler_ms: sms[5],
                total_ms: wall_ms,
            },
        })
    }

    /// Unfold packed BF16 `pixel_values` (`[3, P, N * P]`) directly into patch-major BF16 `[N, 3 * P * P]`.
    pub fn unpack_patches_bf16(&self, pixel_values_bf16: &[u16], n_patches: usize) -> Result<Vec<u16>, String> {
        let p = self.cfg.patch_size;
        let expect = 3 * p * n_patches * p;
        if pixel_values_bf16.len() != expect {
            return Err(format!("pixel_values length {} != expected {expect}", pixel_values_bf16.len()));
        }
        let cp = 3 * p * p;
        let mut patches = vec![0u16; n_patches * cp];
        let plane_stride = p * n_patches * p;
        let row_stride = n_patches * p;
        for patch_i in 0..n_patches {
            let dst = &mut patches[patch_i * cp..(patch_i + 1) * cp];
            for c in 0..3 {
                for py in 0..p {
                    let src_off = c * plane_stride + py * row_stride + patch_i * p;
                    let dst_off = c * p * p + py * p;
                    dst[dst_off..dst_off + p].copy_from_slice(&pixel_values_bf16[src_off..src_off + p]);
                }
            }
        }
        Ok(patches)
    }
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn round_inplace_bf16(v: &mut [f32]) {
    for x in v.iter_mut() {
        *x = bf16_to_f32(f32_to_bf16_rne(*x));
    }
}

fn encoder_layer_cpu(
    x: &[f32],
    n: usize,
    ly: &EncoderLayerWeights,
    nh: usize,
    hd: usize,
    eps: f32,
    mode: CpuMode,
    round_bf16: bool,
) -> Vec<f32> {
    let d = nh * hd;
    let ln1 = layernorm_cpu(x, n, d, &ly.ln1, eps, round_bf16);
    let qkv = linear_bf16_cpu(&ln1, n, &ly.qkv.weight_bf16, d, &ly.qkv.bias, 3 * d, mode);
    let attn = windowed_attn_cpu(&qkv, 1, n, nh, hd, round_bf16);
    let attn_out = linear_bf16_cpu(&attn, n, &ly.out_proj.weight_bf16, d, &ly.out_proj.bias, d, mode);
    let mut h = vec![0.0f32; n * d];
    for i in 0..n * d {
        h[i] = x[i] + attn_out[i];
    }
    if round_bf16 {
        round_inplace_bf16(&mut h);
    }
    let ln2 = layernorm_cpu(&h, n, d, &ly.ln2, eps, round_bf16);
    let mut ff = linear_bf16_cpu(&ln2, n, &ly.fc1.weight_bf16, d, &ly.fc1.bias, ly.fc1.rows, mode);
    gelu_tanh_inplace(&mut ff, round_bf16);
    let ff_out = linear_bf16_cpu(&ff, n, &ly.fc2.weight_bf16, ly.fc1.rows, &ly.fc2.bias, d, mode);
    for i in 0..n * d {
        h[i] += ff_out[i];
    }
    if round_bf16 {
        round_inplace_bf16(&mut h);
    }
    h
}

pub fn layernorm_cpu(x: &[f32], n_rows: usize, dim: usize, p: &LayerNormParams, eps: f32, round_bf16: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; n_rows * dim];
    let out_p = SyncPtr::new(&mut out);
    pool::par_for(n_rows, &|r| {
        let out_p = out_p;
        let row = &x[r * dim..(r + 1) * dim];
        let mut sum = 0.0f64;
        for &v in row {
            sum += v as f64;
        }
        let mean = (sum / dim as f64) as f32;
        let mut var = 0.0f64;
        for &v in row {
            let dv = (v - mean) as f64;
            var += dv * dv;
        }
        let inv = 1.0f32 / ((var / dim as f64) as f32 + eps).sqrt();
        // SAFETY: row `r` is disjoint across tasks.
        let dst = unsafe { std::slice::from_raw_parts_mut(out_p.0.add(r * dim), dim) };
        for j in 0..dim {
            let y = (row[j] - mean) * inv * p.weight[j] + p.bias[j];
            dst[j] = if round_bf16 { bf16_to_f32(f32_to_bf16_rne(y)) } else { y };
        }
    });
    out
}

/// Exact-tanh GELU (`gelu_pytorch_tanh`).
#[inline]
pub fn gelu_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const K: f32 = 0.044_715;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + K * x * x * x)).tanh())
}

/// Exact erf GELU (`nn.GELU()`), using A&S 7.1.26 rational erf approximation (max err < 1.5e-7).
#[inline]
pub fn gelu_exact_f32(x: f32) -> f32 {
    const INV_SQRT2: f64 = 0.707_106_781_186_547_6;
    let z = x as f64 * INV_SQRT2;
    let erf = erf_f64(z);
    (0.5 * x as f64 * (1.0 + erf)) as f32
}

#[inline]
fn erf_f64(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    sign * y
}

fn gelu_tanh_inplace(v: &mut [f32], round_bf16: bool) {
    for x in v.iter_mut() {
        let y = gelu_tanh_f32(*x);
        *x = if round_bf16 { bf16_to_f32(f32_to_bf16_rne(y)) } else { y };
    }
}

fn gelu_exact_inplace(v: &mut [f32], round_bf16: bool) {
    for x in v.iter_mut() {
        let y = gelu_exact_f32(*x);
        *x = if round_bf16 { bf16_to_f32(f32_to_bf16_rne(y)) } else { y };
    }
}

/// Bidirectional multi-head attention over `n_win` independent windows of length `seq` tokens.
/// Input `qkv` is `[n_win * seq, 3 * nh * hd]` with layout `[Q; K; V]` per token row.
pub fn windowed_attn_cpu(
    qkv: &[f32],
    n_win: usize,
    seq: usize,
    nh: usize,
    hd: usize,
    round_bf16: bool,
) -> Vec<f32> {
    let d = nh * hd;
    let total = n_win * seq;
    let scale = (hd as f32).powf(-0.5);
    let mut out = vec![0.0f32; total * d];
    let out_p = SyncPtr::new(&mut out);
    let tasks = n_win * nh;
    pool::par_for(tasks, &|task| {
        let out_p = out_p;
        let wi = task / nh;
        let h = task % nh;
        let base_tok = wi * seq;
        let mut scores = vec![0.0f32; seq];
        for qi in 0..seq {
            let qr = &qkv[(base_tok + qi) * 3 * d + h * hd..(base_tok + qi) * 3 * d + (h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for ki in 0..seq {
                let kr = &qkv[(base_tok + ki) * 3 * d + d + h * hd..(base_tok + ki) * 3 * d + d + (h + 1) * hd];
                let mut s = 0.0f32;
                for j in 0..hd {
                    s = qr[j].mul_add(kr[j], s);
                }
                let sc = s * scale;
                scores[ki] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_e = 0.0f32;
            for s in scores.iter_mut() {
                let e = (*s - max_s).exp();
                *s = e;
                sum_e += e;
            }
            let inv = 1.0f32 / sum_e;
            for s in scores.iter_mut() {
                *s *= inv;
                if round_bf16 {
                    *s = bf16_to_f32(f32_to_bf16_rne(*s));
                }
            }
            // SAFETY: (wi, h) slice across (qi, 0..hd) is unique per task.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_p.0.add((base_tok + qi) * d + h * hd), hd) };
            for j in 0..hd {
                let mut acc = 0.0f32;
                for ki in 0..seq {
                    let vv = qkv[(base_tok + ki) * 3 * d + 2 * d + h * hd + j];
                    acc = scores[ki].mul_add(vv, acc);
                }
                dst[j] = if round_bf16 { bf16_to_f32(f32_to_bf16_rne(acc)) } else { acc };
            }
        }
    });
    out
}

/// Deterministic `Y[m, n] = sum_k X[m, k] * W[n, k] + b[n]`, parallelised over output rows `n` (or `(m_block, n_block)`
/// tiles that never split across `k`, preserving exact determinism across thread counts!).
pub fn linear_bf16_cpu(
    x: &[f32],
    m: usize,
    w_bf16: &[u16],
    k: usize,
    bias: &[f32],
    n: usize,
    mode: CpuMode,
) -> Vec<f32> {
    let mut y = vec![0.0f32; m * n];
    let y_p = SyncPtr::new(&mut y);
    let n_tile = 16usize;
    let n_tiles = n.div_ceil(n_tile);
    pool::par_for(n_tiles, &|ti| {
        let y_p = y_p;
        let r0 = ti * n_tile;
        let r1 = (r0 + n_tile).min(n);
        match mode {
            CpuMode::Scalar => {
                for r in r0..r1 {
                    let wr = &w_bf16[r * k..(r + 1) * k];
                    let b = bias[r];
                    for tok in 0..m {
                        let xr = &x[tok * k..(tok + 1) * k];
                        let mut acc = 0.0f32;
                        for j in 0..k {
                            acc = xr[j].mul_add(bf16_to_f32(wr[j]), acc);
                        }
                        // SAFETY: each tile owns disjoint output column range `r0..r1` for all rows `tok`.
                        unsafe {
                            *y_p.0.add(tok * n + r) = acc + b;
                        }
                    }
                }
            }
            CpuMode::Fast => {
                // Tile `m` in blocks of 4 and widen each weight row once across the batch.
                let mut wf = vec![0.0f32; (r1 - r0) * k];
                for (lr, r) in (r0..r1).enumerate() {
                    let wr = &w_bf16[r * k..(r + 1) * k];
                    let dst = &mut wf[lr * k..(lr + 1) * k];
                    for j in 0..k {
                        dst[j] = bf16_to_f32(wr[j]);
                    }
                }
                let mut tok = 0usize;
                while tok < m {
                    let tm = (m - tok).min(8);
                    for (lr, r) in (r0..r1).enumerate() {
                        let wr = &wf[lr * k..(lr + 1) * k];
                        let b = bias[r];
                        for dt in 0..tm {
                            let xr = &x[(tok + dt) * k..(tok + dt + 1) * k];
                            let acc = dot_f32_fast(xr, wr);
                            // SAFETY: disjoint output columns `r0..r1`.
                            unsafe {
                                *y_p.0.add((tok + dt) * n + r) = acc + b;
                            }
                        }
                    }
                    tok += tm;
                }
            }
        }
    });
    y
}

#[inline]
fn dot_f32_fast(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: runtime check above confirms AVX2+FMA.
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut acc = 0.0f32;
    for j in 0..a.len() {
        acc = a[j].mul_add(b[j], acc);
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let len = a.len();
    let (mut c0, mut c1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    let mut i = 0usize;
    unsafe {
        while i + 16 <= len {
            let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
            let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
            let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
            let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
            c0 = _mm256_fmadd_ps(a0, b0, c0);
            c1 = _mm256_fmadd_ps(a1, b1, c1);
            i += 16;
        }
        if i + 8 <= len {
            let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
            let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
            c0 = _mm256_fmadd_ps(a0, b0, c0);
            i += 8;
        }
        let s = _mm256_add_ps(c0, c1);
        let hi = _mm256_extractf128_ps::<1>(s);
        let lo = _mm256_castps256_ps128(s);
        let t = _mm_add_ps(lo, hi);
        let t = _mm_add_ps(t, _mm_movehl_ps(t, t));
        let t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
        let mut acc = _mm_cvtss_f32(t);
        while i < len {
            acc = a[i].mul_add(b[i], acc);
            i += 1;
        }
        acc
    }
}

/// Numerical agreement statistics between candidate and reference slices.
#[derive(Clone, Debug)]
pub struct DiffStats {
    pub name: String,
    pub len: usize,
    pub cosine: f64,
    pub rel_l2: f64,
    pub max_abs: f64,
    pub non_finite: usize,
    pub sha256_hex: String,
}

pub fn compare_slices(name: &str, cand: &[f32], reference: &[f32]) -> Result<DiffStats, String> {
    if cand.len() != reference.len() {
        return Err(format!("{name}: length mismatch cand={} vs ref={}", cand.len(), reference.len()));
    }
    let mut dot = 0.0f64;
    let mut nc = 0.0f64;
    let mut nr = 0.0f64;
    let mut diff2 = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut non_finite = 0usize;
    let mut hasher = blake3::Hasher::new();
    for (&c, &r) in cand.iter().zip(reference.iter()) {
        hasher.update(&c.to_le_bytes());
        if !c.is_finite() || !r.is_finite() {
            non_finite += 1;
            continue;
        }
        let cf = c as f64;
        let rf = r as f64;
        dot += cf * rf;
        nc += cf * cf;
        nr += rf * rf;
        let d = (cf - rf).abs();
        diff2 += d * d;
        if d > max_abs {
            max_abs = d;
        }
    }
    let denom = (nc * nr).sqrt();
    let cosine = if denom > 0.0 { dot / denom } else { 0.0 };
    let rel_l2 = if nr > 0.0 { (diff2 / nr).sqrt() } else { diff2.sqrt() };
    Ok(DiffStats {
        name: name.to_string(),
        len: cand.len(),
        cosine,
        rel_l2,
        max_abs,
        non_finite,
        sha256_hex: hasher.finalize().to_hex().to_string(),
    })
}

pub fn hash_f32_slice(v: &[f32]) -> String {
    let mut h = blake3::Hasher::new();
    for &x in v {
        h.update(&x.to_le_bytes());
    }
    h.finalize().to_hex().to_string()
}

pub fn accept_checkpoint(s: &DiffStats) -> bool {
    if s.non_finite > 0 {
        return false;
    }
    match s.name.as_str() {
        "vpm.embed_out" => s.cosine >= 0.9999,
        "vpm.layer5_out" | "vpm.merger_out" | "vpm.post_ln_out" => s.cosine >= 0.9995,
        "resampler_out" => s.cosine >= 0.9995 && s.rel_l2 < 0.025,
        _ => s.cosine >= 0.9995,
    }
}
