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
        let ptr = unsafe { misfit_minicpm_vit_hip_create(desc as *const HipVitCreateDesc) };
        if ptr.is_null() {
            return Err("misfit_minicpm_vit_hip_create failed (check head_dim=72 and GTT availability)".into());
        }
        Ok(Self { ptr })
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
        let mut stage_ms = [0.0f64; 7];
        let p_opt = |o: &mut Option<&mut [f32]>| -> *mut f32 {
            match o {
                Some(s) => s.as_mut_ptr(),
                None => std::ptr::null_mut(),
            }
        };
        // SAFETY: slice pointers match `n_tokens` checked in `minicpm.rs` before call.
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
