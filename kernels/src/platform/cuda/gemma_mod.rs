//! gemma_mod - Safe Rust wrapper over the full-GPU-resident dense Gemma 4 CUDA runtime (`gemma_cuda.cu`).

use crate::fitq2::Fitq2View;
use std::ffi::{CStr, c_char, c_void};

#[repr(C)]
pub struct CudaFitq2Desc {
    pub tiles: *const u32,
    pub tiles_bytes: usize,
    pub srow: *const f32,
    pub suh_bits: *const u32,
    pub suh_words: usize,
    pub svh_bits: *const u32,
    pub svh_zero: *const u32,
    pub svh_words: usize,
    pub code_idx: i32,
    pub rows_n: i32,
    pub cols_k: i32,
    pub words_per_tile: i32,
    pub centre_x2: i32,
    pub unit: f32,
    pub rot_in: i32,
    pub rot_out: i32,
    pub flags: u32,
}

impl CudaFitq2Desc {
    pub fn from_view(v: &Fitq2View<'_>) -> Result<Self, String> {
        if v.rot_in != 128 && v.rot_in > 1 {
            return Err(format!("gemma_cuda: unsupported rot_in={} (expected 128 or <=1)", v.rot_in));
        }
        if v.rot_out != 128 && v.rot_out > 1 {
            return Err(format!("gemma_cuda: unsupported rot_out={} (expected 128 or <=1)", v.rot_out));
        }
        let suh_words = v.cols_k.div_ceil(32);
        let svh_words = v.rows_n.div_ceil(32);
        Ok(Self {
            tiles: v.tiles_bytes.as_ptr() as *const u32,
            tiles_bytes: v.tiles_bytes.len(),
            srow: v.srow_f32.as_ptr(),
            suh_bits: v.suh_bits.map_or(std::ptr::null(), |s| s.as_ptr()),
            suh_words: if v.suh_bits.is_some() { suh_words } else { 0 },
            svh_bits: v.svh_bits.map_or(std::ptr::null(), |s| s.as_ptr()),
            svh_zero: v.svh_zero.map_or(std::ptr::null(), |s| s.as_ptr()),
            svh_words: if v.svh_bits.is_some() || v.svh_zero.is_some() { svh_words } else { 0 },
            code_idx: v.code_idx as i32,
            rows_n: v.rows_n as i32,
            cols_k: v.cols_k as i32,
            words_per_tile: v.words_per_tile as i32,
            centre_x2: v.centre_x2,
            unit: v.unit,
            rot_in: v.rot_in as i32,
            rot_out: v.rot_out as i32,
            flags: v.flags,
        })
    }
}

#[repr(C)]
pub struct CudaDraftMatDesc {
    pub data: *const u8,
    pub bytes: usize,
    pub ty: i32,
    pub rows: i32,
    pub cols: i32,
}

unsafe extern "C" {
    fn misfit_gemma_cuda_create(
        n_layer: i32,
        d_model: i32,
        n_ff: i32,
        n_head: i32,
        n_vocab: i32,
        n_ctx: i32,
        window: i32,
        eps: f32,
        softcap: f32,
        kv_full: i32,
        hd_full: i32,
        n_rot_full: i32,
        base_full: f32,
        kv_swa: i32,
        hd_swa: i32,
        n_rot_swa: i32,
        base_swa: f32,
        max_m: i32,
        use_graphs: i32,
        embd_q8: *const u8,
        embd_q8_bytes: usize,
        rope_freqs: *const f32,
        rope_freqs_len: usize,
        out_norm: *const f32,
        head_desc: *const CudaFitq2Desc,
        out_handle: *mut *mut c_void,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_add_layer(
        handle: *mut c_void,
        layer_idx: i32,
        swa: i32,
        has_v: i32,
        layer_scale: f32,
        attn_norm: *const f32,
        q_norm: *const f32,
        k_norm: *const f32,
        post_attn: *const f32,
        ffn_norm: *const f32,
        post_ffw: *const f32,
        wq: *const CudaFitq2Desc,
        wk: *const CudaFitq2Desc,
        wv: *const CudaFitq2Desc,
        wo: *const CudaFitq2Desc,
        wg: *const CudaFitq2Desc,
        wu: *const CudaFitq2Desc,
        wd: *const CudaFitq2Desc,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_forward(
        handle: *mut c_void,
        h_tokens: *const u32,
        n_tok: i32,
        pos0: i32,
        apply_softcap: i32,
        h_logits: *mut f32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_set_rabitq(
        handle: *mut c_void,
        rows: i32,
        dm: i32,
        rank: i32,
        z_thresh: f32,
        exact_mode: i32,
        u: *const f32,
        p_q8: *const u8,
        e_pq: *const f32,
        rot_s1: *const u32,
        rot_s2: *const u32,
        rot_perm: *const u32,
        code1: *const u8,
        popcnt1: *const u16,
        scale1: *const f32,
        sigma1: *const f32,
        norm_perp: *const f32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_rabitq_last_stats(handle: *mut c_void, out_surv: *mut i32, out_overflow: *mut i32) -> i32;

    fn misfit_gemma_cuda_forward_argmax(
        handle: *mut c_void,
        tok_id: u32,
        pos0: i32,
        out_tok: *mut i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_draft_init(
        handle: *mut c_void,
        n_layer: i32,
        dm: i32,
        dt: i32,
        n_ff: i32,
        n_head: i32,
        nv: i32,
        eps: f32,
        pre: *const CudaDraftMatDesc,
        post: *const CudaDraftMatDesc,
        head: *const CudaDraftMatDesc,
        out_norm: *const f32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_draft_add_layer(
        handle: *mut c_void,
        l: i32,
        swa: i32,
        hd: i32,
        n_rot: i32,
        layer_scale: f32,
        attn_norm: *const f32,
        q_norm: *const f32,
        post_attn: *const f32,
        ffn_norm: *const f32,
        post_ffw: *const f32,
        wq: *const CudaDraftMatDesc,
        wo: *const CudaDraftMatDesc,
        wg: *const CudaDraftMatDesc,
        wu: *const CudaDraftMatDesc,
        wd: *const CudaDraftMatDesc,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_draft_set_vocab_map(
        handle: *mut c_void,
        ids: *const i32,
        len: i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_spec_round(
        handle: *mut c_void,
        tok0: u32,
        pos0: i32,
        n_draft_req: i32,
        p_min: f32,
        out_acc_toks: *mut u32,
        out_n_acc: *mut i32,
        out_next_tok: *mut u32,
        out_n_drafted: *mut i32,
        out_draft_ms: *mut f32,
        out_verify_ms: *mut f32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_alloc_slots(
        handle: *mut c_void,
        n_slots: i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_bind_slot(handle: *mut c_void, slot_id: i32);

    fn misfit_gemma_cuda_sync_draft_hid(handle: *mut c_void);

    fn misfit_gemma_cuda_forward_batch_slots(
        handle: *mut c_void,
        h_slots: *const i32,
        h_tokens: *const u32,
        h_positions: *const i32,
        m: i32,
        apply_softcap: i32,
        h_logits_out: *mut f32,
        h_argmax_out: *mut i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_gemma_cuda_destroy(handle: *mut c_void);
}

fn err_str(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
}

pub struct GemmaCuda {
    handle: *mut c_void,
    pub max_m: usize,
    pub n_vocab: usize,
    pub use_graphs: bool,
}

// SAFETY: All GPU state is owned by this handle and accessed only via &mut self.
unsafe impl Send for GemmaCuda {}

impl Drop for GemmaCuda {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { misfit_gemma_cuda_destroy(self.handle) };
        }
    }
}

pub struct GemmaCudaConfig<'a> {
    pub n_layer: usize,
    pub d_model: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_vocab: usize,
    pub n_ctx: usize,
    pub window: usize,
    pub eps: f32,
    pub softcap: f32,
    pub kv_full: usize,
    pub hd_full: usize,
    pub n_rot_full: usize,
    pub base_full: f32,
    pub kv_swa: usize,
    pub hd_swa: usize,
    pub n_rot_swa: usize,
    pub base_swa: f32,
    pub max_m: usize,
    pub use_graphs: bool,
    pub embd_q8: &'a [u8],
    pub rope_freqs: Option<&'a [f32]>,
    pub out_norm: &'a [f32],
    pub head: &'a Fitq2View<'a>,
}

impl GemmaCuda {
    pub fn create(cfg: &GemmaCudaConfig<'_>) -> Result<Self, String> {
        let _ = super::device_info()?;
        let head_desc = CudaFitq2Desc::from_view(cfg.head)?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_create(
                cfg.n_layer as i32,
                cfg.d_model as i32,
                cfg.n_ff as i32,
                cfg.n_head as i32,
                cfg.n_vocab as i32,
                cfg.n_ctx as i32,
                cfg.window as i32,
                cfg.eps,
                cfg.softcap,
                cfg.kv_full as i32,
                cfg.hd_full as i32,
                cfg.n_rot_full as i32,
                cfg.base_full,
                cfg.kv_swa as i32,
                cfg.hd_swa as i32,
                cfg.n_rot_swa as i32,
                cfg.base_swa,
                cfg.max_m as i32,
                cfg.use_graphs as i32,
                cfg.embd_q8.as_ptr(),
                cfg.embd_q8.len(),
                cfg.rope_freqs.map_or(std::ptr::null(), |r| r.as_ptr()),
                cfg.rope_freqs.map_or(0, |r| r.len()),
                cfg.out_norm.as_ptr(),
                &head_desc,
                &mut handle,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(Self { handle, max_m: cfg.max_m, n_vocab: cfg.n_vocab, use_graphs: cfg.use_graphs })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_layer(
        &mut self,
        layer_idx: usize,
        swa: bool,
        layer_scale: f32,
        attn_norm: &[f32],
        q_norm: &[f32],
        k_norm: &[f32],
        post_attn: &[f32],
        ffn_norm: &[f32],
        post_ffw: &[f32],
        wq: &Fitq2View<'_>,
        wk: &Fitq2View<'_>,
        wv: Option<&Fitq2View<'_>>,
        wo: &Fitq2View<'_>,
        wg: &Fitq2View<'_>,
        wu: &Fitq2View<'_>,
        wd: &Fitq2View<'_>,
    ) -> Result<(), String> {
        let dq = CudaFitq2Desc::from_view(wq)?;
        let dk = CudaFitq2Desc::from_view(wk)?;
        let dv = match wv {
            Some(v) => Some(CudaFitq2Desc::from_view(v)?),
            None => None,
        };
        let do_ = CudaFitq2Desc::from_view(wo)?;
        let dg = CudaFitq2Desc::from_view(wg)?;
        let du = CudaFitq2Desc::from_view(wu)?;
        let dd = CudaFitq2Desc::from_view(wd)?;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_add_layer(
                self.handle,
                layer_idx as i32,
                swa as i32,
                dv.is_some() as i32,
                layer_scale,
                attn_norm.as_ptr(),
                q_norm.as_ptr(),
                k_norm.as_ptr(),
                post_attn.as_ptr(),
                ffn_norm.as_ptr(),
                post_ffw.as_ptr(),
                &dq,
                &dk,
                dv.as_ref().map_or(std::ptr::null(), |d| d),
                &do_,
                &dg,
                &du,
                &dd,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }

    pub fn forward(&mut self, tokens: &[u32], pos0: u32, apply_softcap: bool, logits: &mut [f32]) -> Result<(), String> {
        if logits.len() < self.n_vocab {
            return Err("GemmaCuda::forward: logits buffer too small".to_string());
        }
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_forward(
                self.handle,
                tokens.as_ptr(),
                tokens.len() as i32,
                pos0 as i32,
                apply_softcap as i32,
                logits.as_mut_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn set_rabitq(
        &mut self,
        rows: usize,
        dm: usize,
        rank: usize,
        z_thresh: f32,
        exact_mode: bool,
        u: &[f32],
        p_q8: &[u8],
        e_pq: &[f32],
        rot_s1: &[u32],
        rot_s2: &[u32],
        rot_perm: &[u32],
        code1: &[u8],
        popcnt1: &[u16],
        scale1: &[f32],
        sigma1: &[f32],
        norm_perp: &[f32],
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_set_rabitq(
                self.handle,
                rows as i32,
                dm as i32,
                rank as i32,
                z_thresh,
                exact_mode as i32,
                u.as_ptr(),
                p_q8.as_ptr(),
                e_pq.as_ptr(),
                rot_s1.as_ptr(),
                rot_s2.as_ptr(),
                rot_perm.as_ptr(),
                code1.as_ptr(),
                popcnt1.as_ptr(),
                scale1.as_ptr(),
                sigma1.as_ptr(),
                norm_perp.as_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }

    pub fn rabitq_last_stats(&self) -> (i32, i32) {
        let (mut s, mut ov) = (0i32, 0i32);
        unsafe { misfit_gemma_cuda_rabitq_last_stats(self.handle, &mut s, &mut ov) };
        (s, ov)
    }

    pub fn forward_argmax(&mut self, tok_id: u32, pos0: u32) -> Result<u32, String> {
        let mut out = 0i32;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_forward_argmax(
                self.handle,
                tok_id,
                pos0 as i32,
                &mut out,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(out as u32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_init(
        &mut self,
        n_layer: usize,
        dm: usize,
        dt: usize,
        n_ff: usize,
        n_head: usize,
        nv: usize,
        eps: f32,
        pre: &CudaDraftMatDesc,
        post: &CudaDraftMatDesc,
        head: &CudaDraftMatDesc,
        out_norm: &[f32],
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_draft_init(
                self.handle,
                n_layer as i32,
                dm as i32,
                dt as i32,
                n_ff as i32,
                n_head as i32,
                nv as i32,
                eps,
                pre,
                post,
                head,
                out_norm.as_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draft_add_layer(
        &mut self,
        l: usize,
        swa: bool,
        hd: usize,
        n_rot: usize,
        layer_scale: f32,
        attn_norm: &[f32],
        q_norm: &[f32],
        post_attn: &[f32],
        ffn_norm: &[f32],
        post_ffw: &[f32],
        wq: &CudaDraftMatDesc,
        wo: &CudaDraftMatDesc,
        wg: &CudaDraftMatDesc,
        wu: &CudaDraftMatDesc,
        wd: &CudaDraftMatDesc,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_draft_add_layer(
                self.handle,
                l as i32,
                swa as i32,
                hd as i32,
                n_rot as i32,
                layer_scale,
                attn_norm.as_ptr(),
                q_norm.as_ptr(),
                post_attn.as_ptr(),
                ffn_norm.as_ptr(),
                post_ffw.as_ptr(),
                wq,
                wo,
                wg,
                wu,
                wd,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }

    pub fn draft_set_vocab_map(&mut self, ids: &[i32]) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_draft_set_vocab_map(
                self.handle,
                if ids.is_empty() { std::ptr::null() } else { ids.as_ptr() },
                ids.len() as i32,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }

    pub fn spec_round(
        &mut self,
        tok0: u32,
        pos0: u32,
        n_draft: usize,
        p_min: f32,
    ) -> Result<(Vec<u32>, u32, usize, f32, f32), String> {
        let mut acc = [0u32; 8];
        let mut n_acc = 0i32;
        let mut next_tok = 0u32;
        let mut n_drafted = 0i32;
        let mut draft_ms = 0f32;
        let mut verify_ms = 0f32;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_spec_round(
                self.handle,
                tok0,
                pos0 as i32,
                n_draft as i32,
                p_min,
                acc.as_mut_ptr(),
                &mut n_acc,
                &mut next_tok,
                &mut n_drafted,
                &mut draft_ms,
                &mut verify_ms,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok((acc[..n_acc as usize].to_vec(), next_tok, n_drafted as usize, draft_ms, verify_ms))
    }

    pub fn alloc_slots(&mut self, n_slots: usize) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_alloc_slots(
                self.handle,
                n_slots as i32,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }

    pub fn bind_slot(&mut self, slot_id: usize) {
        unsafe { misfit_gemma_cuda_bind_slot(self.handle, slot_id as i32) };
    }

    pub fn sync_draft_hid(&mut self) {
        unsafe { misfit_gemma_cuda_sync_draft_hid(self.handle) };
    }

    pub fn forward_batch_slots(
        &mut self,
        slots: &[i32],
        tokens: &[u32],
        positions: &[i32],
        apply_softcap: bool,
        logits_out: Option<&mut [f32]>,
        argmax_out: Option<&mut [i32]>,
    ) -> Result<(), String> {
        let m = tokens.len();
        if m == 0 || slots.len() != m || positions.len() != m {
            return Err("GemmaCuda::forward_batch_slots: mismatched slice lengths".to_string());
        }
        let lptr = match logits_out {
            Some(buf) => {
                if buf.len() < m * self.n_vocab {
                    return Err("GemmaCuda::forward_batch_slots: logits buffer too small".to_string());
                }
                buf.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let aptr = match argmax_out {
            Some(buf) => {
                if buf.len() < m {
                    return Err("GemmaCuda::forward_batch_slots: argmax buffer too small".to_string());
                }
                buf.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gemma_cuda_forward_batch_slots(
                self.handle,
                slots.as_ptr(),
                tokens.as_ptr(),
                positions.as_ptr(),
                m as i32,
                apply_softcap as i32,
                lptr,
                aptr,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }
}
