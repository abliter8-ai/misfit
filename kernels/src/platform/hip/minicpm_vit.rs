//! minicpm_vit.rs - Safe Rust FFI wrapper for `minicpm_vit_hip.hip` (Wave32 BF16 WMMA vision tower + merger + resampler).

use std::ffi::c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipVitLinDesc {
    pub w: *const u16,
    pub b: *const f32,
    pub rows: i32,
    pub cols: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipVitLnDesc {
    pub w: *const f32,
    pub b: *const f32,
    pub dim: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipVitLayerDesc {
    pub ln1: HipVitLnDesc,
    pub qkv: HipVitLinDesc,
    pub out_proj: HipVitLinDesc,
    pub ln2: HipVitLnDesc,
    pub fc1: HipVitLinDesc,
    pub fc2: HipVitLinDesc,
}

#[repr(C)]
pub struct HipVitCreateDesc {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub merger_ffn_size: i32,
    pub num_heads: i32,
    pub head_dim: i32,
    pub depth: i32,
    pub patch_in_cols: i32,
    pub num_positions: i32,
    pub out_hidden_size: i32,
    pub eps: f32,
    pub max_tokens: i32,
    pub patch_w: *const u16,
    pub patch_b: *const f32,
    pub pos_emb: *const u16,
    pub layers: *const HipVitLayerDesc,
    pub m_ln1: HipVitLnDesc,
    pub m_qkv: HipVitLinDesc,
    pub m_out: HipVitLinDesc,
    pub m_pre: HipVitLnDesc,
    pub m_l1: HipVitLinDesc,
    pub m_l2: HipVitLinDesc,
    pub post_ln: HipVitLnDesc,
    pub r_pre: HipVitLnDesc,
    pub r_l1: HipVitLinDesc,
    pub r_l2: HipVitLinDesc,
}

/// Dimension metadata validated before passing raw pointers to HIP.
#[derive(Clone, Copy, Debug)]
pub struct VitShapeSpec {
    pub hidden_size: usize,
    pub out_hidden_size: usize,
    pub patch_in_cols: usize,
    pub num_positions: usize,
    pub depth: usize,
    pub max_tokens: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn validate_forward_bounds(
    spec: &VitShapeSpec,
    patches_bf16: &[u16],
    pos_ids: &[i32],
    win_idx1: &[i32],
    win_idx2: &[i32],
    n_tokens: usize,
    insert_after_layer: usize,
    out_embed_len: Option<usize>,
    out_layer5_len: Option<usize>,
    out_merger_len: Option<usize>,
    out_post_ln_len: Option<usize>,
    out_resampler_len: Option<usize>,
) -> Result<(), String> {
    if n_tokens == 0 || n_tokens > spec.max_tokens || !n_tokens.is_multiple_of(16) {
        return Err(format!(
            "invalid n_tokens={n_tokens} (expected 1..={} divisible by 16)",
            spec.max_tokens
        ));
    }
    if insert_after_layer >= spec.depth {
        return Err(format!(
            "insert_after_layer={insert_after_layer} out of range (depth={})",
            spec.depth
        ));
    }
    let m_tokens = n_tokens / 4;
    let r_tokens = m_tokens / 4;
    let exp_patches = n_tokens
        .checked_mul(spec.patch_in_cols)
        .ok_or_else(|| "patches length overflow".to_string())?;
    if patches_bf16.len() != exp_patches {
        return Err(format!(
            "patches_bf16 len={} != expected {}",
            patches_bf16.len(),
            exp_patches
        ));
    }
    if pos_ids.len() != n_tokens {
        return Err(format!("pos_ids len={} != expected {n_tokens}", pos_ids.len()));
    }
    for (i, &pid) in pos_ids.iter().enumerate() {
        if pid < 0 || (pid as usize) >= spec.num_positions {
            return Err(format!(
                "pos_ids[{i}]={pid} out of range [0, {})",
                spec.num_positions
            ));
        }
    }
    if win_idx1.len() != n_tokens {
        return Err(format!("win_idx1 len={} != expected {n_tokens}", win_idx1.len()));
    }
    for (i, &wi) in win_idx1.iter().enumerate() {
        if wi < 0 || (wi as usize) >= n_tokens {
            return Err(format!("win_idx1[{i}]={wi} out of range [0, {n_tokens})"));
        }
    }
    if win_idx2.len() != m_tokens {
        return Err(format!("win_idx2 len={} != expected {m_tokens}", win_idx2.len()));
    }
    for (i, &wi) in win_idx2.iter().enumerate() {
        if wi < 0 || (wi as usize) >= m_tokens {
            return Err(format!("win_idx2[{i}]={wi} out of range [0, {m_tokens})"));
        }
    }
    let exp_nd = n_tokens * spec.hidden_size;
    let exp_md = m_tokens * spec.hidden_size;
    let exp_rd = r_tokens * spec.out_hidden_size;
    if let Some(l) = out_embed_len && l != exp_nd {
        return Err(format!("out_embed len={l} != expected {exp_nd}"));
    }
    if let Some(l) = out_layer5_len && l != exp_nd {
        return Err(format!("out_layer5 len={l} != expected {exp_nd}"));
    }
    if let Some(l) = out_merger_len && l != exp_md {
        return Err(format!("out_merger len={l} != expected {exp_md}"));
    }
    if let Some(l) = out_post_ln_len && l != exp_md {
        return Err(format!("out_post_ln len={l} != expected {exp_md}"));
    }
    if let Some(l) = out_resampler_len && l != exp_rd {
        return Err(format!("out_resampler len={l} != expected {exp_rd}"));
    }
    Ok(())
}

unsafe extern "C" {
    fn misfit_minicpm_vit_hip_create(d: *const HipVitCreateDesc) -> *mut c_void;
    fn misfit_minicpm_vit_hip_destroy(handle: *mut c_void);
    fn misfit_minicpm_vit_hip_forward(
        handle: *mut c_void,
        patches_bf16: *const u16,
        pos_ids: *const i32,
        win_idx1: *const i32,
        win_idx2: *const i32,
        n_tokens: i32,
        insert_after_layer: i32,
        round_bf16: i32,
        out_embed: *mut f32,
        out_layer5: *mut f32,
        out_merger: *mut f32,
        out_post_ln: *mut f32,
        out_resampler: *mut f32,
        out_stage_ms: *mut f64,
    ) -> i32;
}

/// Device-resident HIP context holding BF16 weights and reusable workspace for MiniCPM-o 5.5 vision.
pub struct HipMiniCpmVit {
    ptr: *mut c_void,
    spec: VitShapeSpec,
}

// SAFETY: handle is only accessed under `&mut self` (serialized stream execution).
unsafe impl Send for HipMiniCpmVit {}

impl Drop for HipMiniCpmVit {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: created by `misfit_minicpm_vit_hip_create` and freed once.
            unsafe { misfit_minicpm_vit_hip_destroy(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl HipMiniCpmVit {
    /// Upload all BF16 weights into two contiguous device slabs and allocate workspace for up to `max_tokens`.
    ///
    /// # Safety
    /// All pointers inside `desc` must remain valid for the duration of this call (data is copied to device).
    pub unsafe fn create(desc: &HipVitCreateDesc) -> Result<Self, String> {
        if desc.head_dim != 72
            || desc.max_tokens <= 0
            || desc.max_tokens % 16 != 0
            || desc.depth <= 0
            || desc.hidden_size <= 0
            || desc.num_heads <= 0
            || desc.num_heads * desc.head_dim != desc.hidden_size
            || desc.patch_in_cols <= 0
            || desc.num_positions <= 0
            || desc.out_hidden_size <= 0
            || desc.patch_w.is_null()
            || desc.patch_b.is_null()
            || desc.pos_emb.is_null()
            || desc.layers.is_null()
        {
            return Err("invalid HipVitCreateDesc dimensions or null pointers".into());
        }
        let ptr = unsafe { misfit_minicpm_vit_hip_create(desc as *const HipVitCreateDesc) };
        if ptr.is_null() {
            return Err("misfit_minicpm_vit_hip_create failed (check head_dim=72, bounds, and GTT availability)".into());
        }
        let spec = VitShapeSpec {
            hidden_size: desc.hidden_size as usize,
            out_hidden_size: desc.out_hidden_size as usize,
            patch_in_cols: desc.patch_in_cols as usize,
            num_positions: desc.num_positions as usize,
            depth: desc.depth as usize,
            max_tokens: desc.max_tokens as usize,
        };
        Ok(Self { ptr, spec })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        patches_bf16: &[u16],
        pos_ids: &[i32],
        win_idx1: &[i32],
        win_idx2: &[i32],
        n_tokens: usize,
        insert_after_layer: usize,
        round_bf16: bool,
        mut out_embed: Option<&mut [f32]>,
        mut out_layer5: Option<&mut [f32]>,
        mut out_merger: Option<&mut [f32]>,
        mut out_post_ln: Option<&mut [f32]>,
        mut out_resampler: Option<&mut [f32]>,
    ) -> Result<[f64; 7], String> {
        validate_forward_bounds(
            &self.spec,
            patches_bf16,
            pos_ids,
            win_idx1,
            win_idx2,
            n_tokens,
            insert_after_layer,
            out_embed.as_deref().map(|s| s.len()),
            out_layer5.as_deref().map(|s| s.len()),
            out_merger.as_deref().map(|s| s.len()),
            out_post_ln.as_deref().map(|s| s.len()),
            out_resampler.as_deref().map(|s| s.len()),
        )?;
        let mut stage_ms = [0.0f64; 7];
        let p_opt = |o: &mut Option<&mut [f32]>| -> *mut f32 {
            match o {
                Some(s) => s.as_mut_ptr(),
                None => std::ptr::null_mut(),
            }
        };
        // SAFETY: all input/index/output bounds verified above by `validate_forward_bounds`.
        let rc = unsafe {
            misfit_minicpm_vit_hip_forward(
                self.ptr,
                patches_bf16.as_ptr(),
                pos_ids.as_ptr(),
                win_idx1.as_ptr(),
                win_idx2.as_ptr(),
                n_tokens as i32,
                insert_after_layer as i32,
                if round_bf16 { 1 } else { 0 },
                p_opt(&mut out_embed),
                p_opt(&mut out_layer5),
                p_opt(&mut out_merger),
                p_opt(&mut out_post_ln),
                p_opt(&mut out_resampler),
                stage_ms.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("misfit_minicpm_vit_hip_forward failed with rc={rc}"));
        }
        Ok(stage_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> VitShapeSpec {
        VitShapeSpec {
            hidden_size: 1152,
            out_hidden_size: 2048,
            patch_in_cols: 588,
            num_positions: 4900,
            depth: 27,
            max_tokens: 1056,
        }
    }

    #[test]
    fn forward_bounds_accepts_valid_and_rejects_bad() {
        let s = spec();
        let n = 16usize;
        let patches = vec![0u16; n * s.patch_in_cols];
        let pos = vec![0i32; n];
        let w1: Vec<i32> = (0..n as i32).collect();
        let w2: Vec<i32> = (0..(n / 4) as i32).collect();
        assert!(validate_forward_bounds(
            &s, &patches, &pos, &w1, &w2, n, 6,
            Some(n * 1152), Some(n * 1152), Some((n / 4) * 1152), Some((n / 4) * 1152), Some((n / 16) * 2048)
        ).is_ok());

        // Bad layer
        assert!(validate_forward_bounds(&s, &patches, &pos, &w1, &w2, n, 27, None, None, None, None, None).is_err());
        // Bad token count
        assert!(validate_forward_bounds(&s, &patches, &pos, &w1, &w2, 15, 6, None, None, None, None, None).is_err());
        assert!(validate_forward_bounds(&s, &patches, &pos, &w1, &w2, 1072, 6, None, None, None, None, None).is_err());
        // Short patches slice
        assert!(validate_forward_bounds(&s, &patches[..10], &pos, &w1, &w2, n, 6, None, None, None, None, None).is_err());
        // Out-of-range pos_id
        let mut bad_pos = pos.clone();
        bad_pos[0] = 4900;
        assert!(validate_forward_bounds(&s, &patches, &bad_pos, &w1, &w2, n, 6, None, None, None, None, None).is_err());
        // Out-of-range win_idx1 / win_idx2
        let mut bad_w1 = w1.clone();
        bad_w1[0] = 16;
        assert!(validate_forward_bounds(&s, &patches, &pos, &bad_w1, &w2, n, 6, None, None, None, None, None).is_err());
        let mut bad_w2 = w2.clone();
        bad_w2[0] = -1;
        assert!(validate_forward_bounds(&s, &patches, &pos, &w1, &bad_w2, n, 6, None, None, None, None, None).is_err());
        // Short output slice
        assert!(validate_forward_bounds(&s, &patches, &pos, &w1, &w2, n, 6, None, None, None, None, Some(10)).is_err());
    }
}
