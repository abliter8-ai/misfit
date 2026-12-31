//! metal - Safe Rust wrapper over the native Apple Silicon Metal FITQ 2.0 backend (`fitq2_metal.mm`).
//! Compiled only on macOS when `--features metal` is enabled (`cfg(fitq2_metal)`).

use crate::fitq2::{Fitq2A8, Fitq2View, apply_output_epilogue};
use std::collections::HashMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalDeviceInfo {
    pub name: String,
    pub recommended_max_working_set_bytes: u64,
    pub unified_memory: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MetalStats {
    pub dispatches: u64,
    pub cmd_buffers: u64,
    pub bytes_read: u64,
    pub expand_dispatches: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SlabKey {
    tiles_ptr: usize,
    tiles_len: usize,
    srow_ptr: usize,
    code_id: i32,
    rows_n: usize,
    cols_k: usize,
    fingerprint: u64,
}

struct MetalSlabHandle(*mut c_void);

// SAFETY: MetalSlab buffers are immutable after upload/expand and access is synchronized in C++.
unsafe impl Send for MetalSlabHandle {}

impl Drop for MetalSlabHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { misfit_fitq2_metal_free_slab(self.0) };
        }
    }
}

#[repr(C)]
struct MetalBatchJob {
    handle: *mut c_void,
    code_idx: i32,
    rows_n: i32,
    cols_k: i32,
    words_per_tile: i32,
    centre_x2: i32,
    unit: f32,
    m: i32,
    a8_block: i32,
    a8_linear: *const i8,
    sx: *const f32,
    sum_a: *const i32,
    dst: *mut f32,
    y_stride: i32,
    use_expanded: i32,
    rot_out: i32,
    svh: *const u32,
    svh_words: usize,
    svh_zero: *const u32,
    svh_zero_words: usize,
    out_gpu_epi_done: *mut i32,
}

unsafe extern "C" {
    fn misfit_fitq2_metal_init(
        out_name: *mut c_char,
        name_cap: i32,
        out_max_working_set: *mut u64,
        out_unified: *mut i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_metal_upload_slab(
        tiles: *const u32,
        tiles_bytes: usize,
        srow: *const f32,
        rows_n: usize,
        code_idx: i32,
        cols_k: i32,
        words_per_tile: i32,
        out_handle: *mut *mut c_void,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_metal_free_slab(handle: *mut c_void);

    fn misfit_fitq2_metal_ensure_expanded(handle: *mut c_void, err_buf: *mut c_char, err_cap: i32) -> i32;

    fn misfit_fitq2_metal_raw_mac_s32(
        handle: *mut c_void,
        code_idx: i32,
        rows_n: i32,
        cols_k: i32,
        words_per_tile: i32,
        m: i32,
        a8_linear: *const i8,
        out_s32: *mut i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_metal_matmul_range(
        handle: *mut c_void,
        code_idx: i32,
        rows_n: i32,
        cols_k: i32,
        words_per_tile: i32,
        centre_x2: i32,
        unit: f32,
        m: i32,
        a8_block: i32,
        a8_linear: *const i8,
        sx: *const f32,
        sum_a: *const i32,
        dst: *mut f32,
        y_stride: i32,
        nt_begin: i32,
        nt_end: i32,
        use_expanded: i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_metal_matmul_tiled_fp(
        handle: *mut c_void,
        code_idx: i32,
        rows_n: i32,
        cols_k: i32,
        words_per_tile: i32,
        centre_x2: i32,
        unit: f32,
        m: i32,
        x_f32: *const f32,
        dst: *mut f32,
        y_stride: i32,
        use_fp16_act: i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_metal_matmul_batch(
        jobs: *const MetalBatchJob,
        n_jobs: i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_metal_stats(
        out_dispatches: *mut u64,
        out_cmd_buffers: *mut u64,
        out_bytes_read: *mut u64,
        out_expands: *mut u64,
    );
}

fn err_str(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
}

pub fn device_info() -> Result<MetalDeviceInfo, String> {
    static INFO: OnceLock<Result<MetalDeviceInfo, String>> = OnceLock::new();
    INFO.get_or_init(|| {
        let mut name_buf = [0 as c_char; 256];
        let mut err_buf = [0 as c_char; 512];
        let mut max_ws = 0u64;
        let mut unified = 0i32;
        let rc = unsafe {
            misfit_fitq2_metal_init(
                name_buf.as_mut_ptr(),
                name_buf.len() as i32,
                &mut max_ws,
                &mut unified,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(MetalDeviceInfo {
            name: err_str(&name_buf),
            recommended_max_working_set_bytes: max_ws,
            unified_memory: unified != 0,
        })
    })
    .clone()
}

pub fn stats() -> MetalStats {
    let mut s = MetalStats::default();
    unsafe {
        misfit_fitq2_metal_stats(&mut s.dispatches, &mut s.cmd_buffers, &mut s.bytes_read, &mut s.expand_dispatches);
    }
    s
}

fn slab_fingerprint(view: &Fitq2View<'_>) -> u64 {
    let tiles = view.tiles_u32();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x1000_0000_01b3);
    };
    mix(&mut h, view.code_id as u64);
    mix(&mut h, view.rows_n as u64);
    mix(&mut h, view.cols_k as u64);
    if !tiles.is_empty() {
        mix(&mut h, tiles[0] as u64);
        mix(&mut h, tiles[tiles.len() / 2] as u64);
        mix(&mut h, tiles[tiles.len() - 1] as u64);
    }
    if !view.srow_f32.is_empty() {
        mix(&mut h, view.srow_f32[0].to_bits() as u64);
        mix(&mut h, view.srow_f32[view.srow_f32.len() - 1].to_bits() as u64);
    }
    h
}

fn get_or_upload_slab(view: &Fitq2View<'_>) -> Result<*mut c_void, String> {
    static CACHE: OnceLock<Mutex<HashMap<SlabKey, MetalSlabHandle>>> = OnceLock::new();
    let map_mu = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = SlabKey {
        tiles_ptr: view.tiles_bytes.as_ptr() as usize,
        tiles_len: view.tiles_bytes.len(),
        srow_ptr: view.srow_f32.as_ptr() as usize,
        code_id: view.code_id,
        rows_n: view.rows_n,
        cols_k: view.cols_k,
        fingerprint: slab_fingerprint(view),
    };
    let mut map = map_mu.lock().unwrap();
    if let Some(h) = map.get(&key) {
        return Ok(h.0);
    }
    let mut handle: *mut c_void = core::ptr::null_mut();
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_metal_upload_slab(
            view.tiles_u32().as_ptr(),
            view.tiles_bytes.len(),
            view.srow_f32.as_ptr(),
            view.rows_n,
            view.code_idx as i32,
            view.cols_k as i32,
            view.words_per_tile as i32,
            &mut handle,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    map.insert(key, MetalSlabHandle(handle));
    Ok(handle)
}

pub fn raw_mac_s32(view: &Fitq2View<'_>, a8: &Fitq2A8, out_s32: &mut [i32]) -> Result<(), String> {
    device_info()?;
    let handle = get_or_upload_slab(view)?;
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_metal_raw_mac_s32(
            handle,
            view.code_idx as i32,
            view.rows_n as i32,
            view.cols_k as i32,
            view.words_per_tile as i32,
            a8.m as i32,
            a8.q8_linear.as_ptr(),
            out_s32.as_mut_ptr(),
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    Ok(())
}

pub fn matmul_range_mode(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
    use_expanded: bool,
) -> Result<(), String> {
    if nt_begin >= nt_end || a8.m == 0 {
        return Ok(());
    }
    device_info()?;
    let handle = get_or_upload_slab(view)?;
    let mut err_buf = [0 as c_char; 512];
    if use_expanded {
        let rc = unsafe { misfit_fitq2_metal_ensure_expanded(handle, err_buf.as_mut_ptr(), err_buf.len() as i32) };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
    }
    let rc = unsafe {
        misfit_fitq2_metal_matmul_range(
            handle,
            view.code_idx as i32,
            view.rows_n as i32,
            view.cols_k as i32,
            view.words_per_tile as i32,
            view.centre_x2,
            view.unit,
            a8.m as i32,
            a8.a8_block as i32,
            a8.q8_linear.as_ptr(),
            a8.sx.as_ptr(),
            a8.sum_a.as_ptr(),
            dst.as_mut_ptr(),
            y_stride as i32,
            nt_begin as i32,
            nt_end as i32,
            if use_expanded { 1 } else { 0 },
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
    Ok(())
}

pub fn matmul_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) -> Result<(), String> {
    static EXPAND: OnceLock<bool> = OnceLock::new();
    let use_expanded = *EXPAND.get_or_init(|| crate::switches::on("TORC_FITQ2_METAL_EXPAND"));
    matmul_range_mode(view, a8, dst, y_stride, nt_begin, nt_end, use_expanded)
}

/// Dispatches multiple whole-matrix FITQ 2.0 matmuls in a single Metal command buffer.
pub fn matmul_batch(jobs: &mut [(&Fitq2View<'_>, &Fitq2A8, &mut [f32], usize)]) -> Result<(), String> {
    if jobs.is_empty() {
        return Ok(());
    }
    static EXPAND: OnceLock<bool> = OnceLock::new();
    let use_expanded = *EXPAND.get_or_init(|| crate::switches::on("TORC_FITQ2_METAL_EXPAND"));
    device_info()?;
    let mut c_jobs: Vec<MetalBatchJob> = Vec::with_capacity(jobs.len());
    let mut gpu_epi_done: Vec<i32> = vec![0; jobs.len()];
    let mut err_buf = [0 as c_char; 512];
    for (idx, (view, a8, dst, y_stride)) in jobs.iter_mut().enumerate() {
        if a8.m == 0 {
            continue;
        }
        let handle = get_or_upload_slab(view)?;
        if use_expanded {
            let rc = unsafe { misfit_fitq2_metal_ensure_expanded(handle, err_buf.as_mut_ptr(), err_buf.len() as i32) };
            if rc != 0 {
                return Err(err_str(&err_buf));
            }
        }
        let (svh, svh_words) = view.svh_bits.map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()));
        let (svh_zero, svh_zero_words) = view.svh_zero.map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()));
        // Skip GPU epilogue when DeltaNet reorder flag (bit 1) is set — CPU epilogue handles reorder.
        let can_gpu_epi = (view.flags & 2) == 0;
        c_jobs.push(MetalBatchJob {
            handle,
            code_idx: view.code_idx as i32,
            rows_n: view.rows_n as i32,
            cols_k: view.cols_k as i32,
            words_per_tile: view.words_per_tile as i32,
            centre_x2: view.centre_x2,
            unit: view.unit,
            m: a8.m as i32,
            a8_block: a8.a8_block as i32,
            a8_linear: a8.q8_linear.as_ptr(),
            sx: a8.sx.as_ptr(),
            sum_a: a8.sum_a.as_ptr(),
            dst: dst.as_mut_ptr(),
            y_stride: *y_stride as i32,
            use_expanded: if use_expanded { 1 } else { 0 },
            rot_out: if can_gpu_epi { view.rot_out as i32 } else { 1 },
            svh: if can_gpu_epi { svh } else { std::ptr::null() },
            svh_words: if can_gpu_epi { svh_words } else { 0 },
            svh_zero: if can_gpu_epi { svh_zero } else { std::ptr::null() },
            svh_zero_words: if can_gpu_epi { svh_zero_words } else { 0 },
            out_gpu_epi_done: if can_gpu_epi { &mut gpu_epi_done[idx] } else { std::ptr::null_mut() },
        });
    }
    if c_jobs.is_empty() {
        return Ok(());
    }
    let rc = unsafe {
        misfit_fitq2_metal_matmul_batch(c_jobs.as_ptr(), c_jobs.len() as i32, err_buf.as_mut_ptr(), err_buf.len() as i32)
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    for (idx, (view, a8, dst, y_stride)) in jobs.iter_mut().enumerate() {
        if a8.m > 0 && gpu_epi_done[idx] == 0 {
            apply_output_epilogue(view, a8.m, dst, *y_stride, 0, view.rows_n / 16);
        }
    }
    Ok(())
}

pub fn matmul_tiled_fp(
    view: &Fitq2View<'_>,
    x_f32: &[f32],
    m: usize,
    dst: &mut [f32],
    y_stride: usize,
    use_fp16_act: bool,
) -> Result<(), String> {
    if m == 0 {
        return Ok(());
    }
    device_info()?;
    let handle = get_or_upload_slab(view)?;
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_metal_matmul_tiled_fp(
            handle,
            view.code_idx as i32,
            view.rows_n as i32,
            view.cols_k as i32,
            view.words_per_tile as i32,
            view.centre_x2,
            view.unit,
            m as i32,
            x_f32.as_ptr(),
            dst.as_mut_ptr(),
            y_stride as i32,
            if use_fp16_act { 1 } else { 0 },
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    apply_output_epilogue(view, m, dst, y_stride, 0, view.rows_n / 16);
    Ok(())
}

// ============================================================================
// GPU-Resident Single-Command-Buffer Qwen3.5 M=1 Decode Graph Wrapper
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MetalFitq2MatDesc {
    pub slab_handle: *mut c_void,
    pub code_idx: i32,
    pub rows_n: i32,
    pub cols_k: i32,
    pub words_per_tile: i32,
    pub centre_x2: i32,
    pub unit: f32,
    pub rot_in: i32,
    pub rot_out: i32,
    pub suh_ptr: *const u32,
    pub suh_words: usize,
    pub svh_ptr: *const u32,
    pub svh_words: usize,
    pub svh_zero_ptr: *const u32,
    pub svh_zero_words: usize,
}

impl Default for MetalFitq2MatDesc {
    fn default() -> Self {
        Self {
            slab_handle: std::ptr::null_mut(),
            code_idx: 0,
            rows_n: 0,
            cols_k: 0,
            words_per_tile: 0,
            centre_x2: 0,
            unit: 0.0,
            rot_in: 1,
            rot_out: 1,
            suh_ptr: std::ptr::null(),
            suh_words: 0,
            svh_ptr: std::ptr::null(),
            svh_words: 0,
            svh_zero_ptr: std::ptr::null(),
            svh_zero_words: 0,
        }
    }
}

pub fn prepare_mat_desc(view: &Fitq2View<'_>, use_expanded: bool) -> Result<MetalFitq2MatDesc, String> {
    let handle = get_or_upload_slab(view)?;
    if use_expanded {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe { misfit_fitq2_metal_ensure_expanded(handle, err_buf.as_mut_ptr(), err_buf.len() as i32) };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
    }
    Ok(MetalFitq2MatDesc {
        slab_handle: handle,
        code_idx: view.code_idx as i32,
        rows_n: view.rows_n as i32,
        cols_k: view.cols_k as i32,
        words_per_tile: view.words_per_tile as i32,
        centre_x2: view.centre_x2,
        unit: view.unit,
        rot_in: view.rot_in as i32,
        rot_out: view.rot_out as i32,
        suh_ptr: view.suh_bits.map_or(std::ptr::null(), |s| s.as_ptr()),
        suh_words: view.suh_bits.map_or(0, |s| s.len()),
        svh_ptr: view.svh_bits.map_or(std::ptr::null(), |s| s.as_ptr()),
        svh_words: view.svh_bits.map_or(0, |s| s.len()),
        svh_zero_ptr: view.svh_zero.map_or(std::ptr::null(), |s| s.as_ptr()),
        svh_zero_words: view.svh_zero.map_or(0, |s| s.len()),
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MetalQwenLayerDesc {
    pub is_attn: i32,
    pub attn_norm_ptr: *const f32,
    pub ffn_norm_ptr: *const f32,
    pub ffn_gate: MetalFitq2MatDesc,
    pub ffn_up: MetalFitq2MatDesc,
    pub ffn_down: MetalFitq2MatDesc,
    pub attn_qkv: MetalFitq2MatDesc,
    pub attn_gate: MetalFitq2MatDesc,
    pub ssm_out: MetalFitq2MatDesc,
    pub conv_taps_ptr: *const f32,
    pub dt_bias_ptr: *const f32,
    pub a_ptr: *const f32,
    pub beta_w_ptr: *const f32,
    pub alpha_w_ptr: *const f32,
    pub norm_w_ptr: *const f32,
    pub attn_q: MetalFitq2MatDesc,
    pub attn_k: MetalFitq2MatDesc,
    pub attn_v: MetalFitq2MatDesc,
    pub attn_out: MetalFitq2MatDesc,
    pub q_norm_ptr: *const f32,
    pub k_norm_ptr: *const f32,
    pub gated: i32,
    pub is_short_conv: i32,
    pub sliding: i32,
    pub post_attn_norm_ptr: *const f32,
    pub post_ffn_norm_ptr: *const f32,
    pub head_gate_w_ptr: *const f32,
}

impl Default for MetalQwenLayerDesc {
    fn default() -> Self {
        Self {
            is_attn: 0,
            attn_norm_ptr: std::ptr::null(),
            ffn_norm_ptr: std::ptr::null(),
            ffn_gate: MetalFitq2MatDesc::default(),
            ffn_up: MetalFitq2MatDesc::default(),
            ffn_down: MetalFitq2MatDesc::default(),
            attn_qkv: MetalFitq2MatDesc::default(),
            attn_gate: MetalFitq2MatDesc::default(),
            ssm_out: MetalFitq2MatDesc::default(),
            conv_taps_ptr: std::ptr::null(),
            dt_bias_ptr: std::ptr::null(),
            a_ptr: std::ptr::null(),
            beta_w_ptr: std::ptr::null(),
            alpha_w_ptr: std::ptr::null(),
            norm_w_ptr: std::ptr::null(),
            attn_q: MetalFitq2MatDesc::default(),
            attn_k: MetalFitq2MatDesc::default(),
            attn_v: MetalFitq2MatDesc::default(),
            attn_out: MetalFitq2MatDesc::default(),
            q_norm_ptr: std::ptr::null(),
            k_norm_ptr: std::ptr::null(),
            gated: 0,
            is_short_conv: 0,
            sliding: 0,
            post_attn_norm_ptr: std::ptr::null(),
            post_ffn_norm_ptr: std::ptr::null(),
            head_gate_w_ptr: std::ptr::null(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MetalQwenConfig {
    pub n_layers: i32,
    pub dm: i32,
    pub n_ff: i32,
    pub vocab: i32,
    pub cap: i32,
    pub eps: f32,
    pub ds: i32,
    pub nkh: i32,
    pub nv: i32,
    pub dc: i32,
    pub cc: i32,
    pub hd: i32,
    pub nh: i32,
    pub nkv: i32,
    pub n_rot: i32,
    pub use_expanded: i32,
    pub out_norm_ptr: *const f32,
    pub lm_head: MetalFitq2MatDesc,
    pub short_conv: i32,
    pub sliding_window: i32,
    pub n_rot_swa: i32,
}

unsafe extern "C" {
    fn misfit_qwen_metal_create(
        cfg: *const MetalQwenConfig,
        layers: *const MetalQwenLayerDesc,
        out_graph: *mut *mut c_void,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_qwen_metal_destroy(graph: *mut c_void);
    fn misfit_qwen_metal_clear_state(graph: *mut c_void);
    fn misfit_qwen_metal_sync_rec_to_gpu(
        graph: *mut c_void,
        l: i32,
        conv: *const f32,
        conv_len: usize,
        ssm: *const u16,
        ssm_len: usize,
    );
    fn misfit_qwen_metal_sync_rec_to_cpu(
        graph: *mut c_void,
        l: i32,
        conv: *mut f32,
        conv_len: usize,
        ssm: *mut u16,
        ssm_len: usize,
    );
    fn misfit_qwen_metal_sync_kv_to_gpu(
        graph: *mut c_void,
        l: i32,
        kvh: i32,
        pos: i32,
        k_f16: *const u16,
        v_f16: *const u16,
    );
    fn misfit_qwen_metal_sync_kv_range_to_gpu(
        graph: *mut c_void,
        l: i32,
        kvh: i32,
        pos0: i32,
        npos: i32,
        k_f16: *const u16,
        v_f16: *const u16,
    );
    fn misfit_qwen_metal_sync_kv_to_cpu(
        graph: *mut c_void,
        l: i32,
        kvh: i32,
        pos: i32,
        k_f16: *mut u16,
        v_f16: *mut u16,
    );
    fn misfit_qwen_metal_step(
        graph: *mut c_void,
        x_in: *const f32,
        pos: i32,
        cs: *const f32,
        sn: *const f32,
        cs_swa: *const f32,
        sn_swa: *const f32,
        logits_out: *mut f32,
        output_mode: i32,
        out_argmax_id: *mut u32,
        out_argmax_score: *mut f32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_qwen_metal_attach_rabitq(graph: *mut c_void, desc: *const MetalRabitqDesc) -> i32;
    fn misfit_qwen_metal_rabitq_stats(graph: *mut c_void, out: *mut MetalRabitqStats, reset: i32) -> i32;
    fn misfit_qwen_metal_verify_batch(
        graph: *mut c_void,
        x_in: *const f32,
        m: i32,
        pos0: i32,
        cs_in: *const f32,
        sn_in: *const f32,
        hidden_out: *mut f32,
        picks_out: *mut u32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_qwen_metal_commit_verify(graph: *mut c_void, kept: i32);
}

#[repr(C)]
pub struct MetalRabitqDesc {
    pub rows: i32,
    pub dm: i32,
    pub rank: i32,
    pub k0: i32,
    pub max_check: i32,
    pub exact_mode: i32,
    pub audit: i32,
    pub z_thresh: f32,
    pub u: *const f32,
    pub p_q8: *const u8,
    pub p_q8_bytes: usize,
    pub e_pq: *const f32,
    pub rot_s1: *const u32,
    pub rot_s1_words: usize,
    pub rot_s2: *const u32,
    pub rot_s2_words: usize,
    pub rot_perm: *const u32,
    pub code1: *const u8,
    pub code1_bytes: usize,
    pub code2_mag: *const u8,
    pub code2_bytes: usize,
    pub scale1: *const f32,
    pub sigma1: *const f32,
    pub scale2: *const f32,
    pub sigma2: *const f32,
    pub norm_perp: *const f32,
    pub w_norm: *const f32,
}

#[repr(C)]
#[derive(Default, Debug, Clone, Copy)]
pub struct MetalRabitqStats {
    pub calls: u64,
    pub s1_surv_sum: u64,
    pub s2_surv_sum: u64,
    pub seed_groups_sum: u64,
    pub surv_groups_sum: u64,
    pub fallbacks: u64,
    pub audit_ok: u64,
    pub audit_miss: u64,
    pub max_miss_diff: f32,
}

pub struct MetalQwenGraph {
    raw: *mut c_void,
}

// SAFETY: MetalQwenGraph is owned by a single Model and synchronized internally in C++.
unsafe impl Send for MetalQwenGraph {}

impl Drop for MetalQwenGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { misfit_qwen_metal_destroy(self.raw) };
        }
    }
}

impl MetalQwenGraph {
    pub fn create(cfg: &MetalQwenConfig, layers: &[MetalQwenLayerDesc]) -> Result<Self, String> {
        device_info()?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_qwen_metal_create(cfg, layers.as_ptr(), &mut raw, err_buf.as_mut_ptr(), err_buf.len() as i32)
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(Self { raw })
    }

    pub fn clear_state(&mut self) {
        unsafe { misfit_qwen_metal_clear_state(self.raw) };
    }

    pub fn attach_rabitq(&mut self, desc: &MetalRabitqDesc) -> bool {
        unsafe { misfit_qwen_metal_attach_rabitq(self.raw, desc) == 0 }
    }

    pub fn rabitq_stats(&self, reset: bool) -> Option<MetalRabitqStats> {
        let mut out = MetalRabitqStats::default();
        let rc = unsafe { misfit_qwen_metal_rabitq_stats(self.raw, &mut out, if reset { 1 } else { 0 }) };
        if rc == 0 { Some(out) } else { None }
    }

    pub fn verify_batch(
        &mut self,
        x_in: &[f32],
        m: usize,
        pos0: u32,
        cs_in: &[f32],
        sn_in: &[f32],
        hidden_out: &mut [f32],
        picks_out: &mut [u32],
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_qwen_metal_verify_batch(
                self.raw,
                x_in.as_ptr(),
                m as i32,
                pos0 as i32,
                cs_in.as_ptr(),
                sn_in.as_ptr(),
                hidden_out.as_mut_ptr(),
                picks_out.as_mut_ptr(),
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }

    pub fn commit_verify(&mut self, kept: usize) {
        unsafe { misfit_qwen_metal_commit_verify(self.raw, kept as i32) };
    }

    pub fn sync_rec_to_gpu(&mut self, l: usize, conv: &[f32], ssm: &[u16]) {
        unsafe {
            misfit_qwen_metal_sync_rec_to_gpu(
                self.raw,
                l as i32,
                conv.as_ptr(),
                conv.len(),
                ssm.as_ptr(),
                ssm.len(),
            );
        }
    }

    pub fn sync_rec_to_cpu(&self, l: usize, conv: &mut [f32], ssm: &mut [u16]) {
        unsafe {
            misfit_qwen_metal_sync_rec_to_cpu(
                self.raw,
                l as i32,
                conv.as_mut_ptr(),
                conv.len(),
                ssm.as_mut_ptr(),
                ssm.len(),
            );
        }
    }

    pub fn sync_kv_to_gpu(&mut self, l: usize, kvh: usize, pos: usize, k_f16: &[u16], v_f16: &[u16]) {
        unsafe {
            misfit_qwen_metal_sync_kv_to_gpu(
                self.raw,
                l as i32,
                kvh as i32,
                pos as i32,
                k_f16.as_ptr(),
                v_f16.as_ptr(),
            );
        }
    }

    pub fn sync_kv_range_to_gpu(
        &mut self,
        l: usize,
        kvh: usize,
        pos0: usize,
        npos: usize,
        k_f16: &[u16],
        v_f16: &[u16],
    ) {
        unsafe {
            misfit_qwen_metal_sync_kv_range_to_gpu(
                self.raw,
                l as i32,
                kvh as i32,
                pos0 as i32,
                npos as i32,
                k_f16.as_ptr(),
                v_f16.as_ptr(),
            );
        }
    }

    pub fn sync_kv_to_cpu(&self, l: usize, kvh: usize, pos: usize, k_f16: &mut [u16], v_f16: &mut [u16]) {
        unsafe {
            misfit_qwen_metal_sync_kv_to_cpu(
                self.raw,
                l as i32,
                kvh as i32,
                pos as i32,
                k_f16.as_mut_ptr(),
                v_f16.as_mut_ptr(),
            );
        }
    }

    pub fn step(
        &mut self,
        x_in: &[f32],
        pos: u32,
        cs: &[f32],
        sn: &[f32],
        cs_swa: &[f32],
        sn_swa: &[f32],
        logits_out: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let (l_ptr, want) = match logits_out {
            Some(s) => (s.as_mut_ptr(), 1),
            None => (std::ptr::null_mut(), 0),
        };
        let (cs_s, sn_s) = if cs_swa.is_empty() {
            (std::ptr::null(), std::ptr::null())
        } else {
            (cs_swa.as_ptr(), sn_swa.as_ptr())
        };
        let rc = unsafe {
            misfit_qwen_metal_step(
                self.raw,
                x_in.as_ptr(),
                pos as i32,
                cs.as_ptr(),
                sn.as_ptr(),
                cs_s,
                sn_s,
                l_ptr,
                want,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    }

    /// Runs a full Metal decode step and reduces the full vocabulary logits to `(best_id, best_score)`
    /// directly on the GPU (8-byte readback, zero host logits allocation, exact lowest-global-ID tie rule).
    pub fn step_argmax(
        &mut self,
        x_in: &[f32],
        pos: u32,
        cs: &[f32],
        sn: &[f32],
        cs_swa: &[f32],
        sn_swa: &[f32],
    ) -> Result<(u32, f32), String> {
        let mut err_buf = [0 as c_char; 512];
        let (cs_s, sn_s) = if cs_swa.is_empty() {
            (std::ptr::null(), std::ptr::null())
        } else {
            (cs_swa.as_ptr(), sn_swa.as_ptr())
        };
        let mut best_id: u32 = 0;
        let mut best_score: f32 = 0.0;
        let rc = unsafe {
            misfit_qwen_metal_step(
                self.raw,
                x_in.as_ptr(),
                pos as i32,
                cs.as_ptr(),
                sn.as_ptr(),
                cs_s,
                sn_s,
                std::ptr::null_mut(),
                2,
                &mut best_id,
                &mut best_score,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok((best_id, best_score))
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MetalMoeMatRef {
    tiles: *const u32,
    tiles_bytes: usize,
    srow: *const f32,
    suh: *const u32,
    suh_words: usize,
    svh: *const u32,
    svh_words: usize,
    svh_zero: *const u32,
    svh_zero_words: usize,
    code_idx: i32,
    rows_n: i32,
    cols_k: i32,
    words_per_tile: i32,
    centre_x2: i32,
    unit: f32,
    rot_in: i32,
    rot_out: i32,
}

impl MetalMoeMatRef {
    fn empty() -> Self {
        Self {
            tiles: std::ptr::null(),
            tiles_bytes: 0,
            srow: std::ptr::null(),
            suh: std::ptr::null(),
            suh_words: 0,
            svh: std::ptr::null(),
            svh_words: 0,
            svh_zero: std::ptr::null(),
            svh_zero_words: 0,
            code_idx: 0,
            rows_n: 0,
            cols_k: 0,
            words_per_tile: 0,
            centre_x2: 0,
            unit: 0.0,
            rot_in: 1,
            rot_out: 1,
        }
    }

    fn from_view(v: &Fitq2View<'_>) -> Self {
        let (suh, suh_words) = v.suh_bits.map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()));
        let (svh, svh_words) = v.svh_bits.map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()));
        let (svh_zero, svh_zero_words) = v.svh_zero.map_or((std::ptr::null(), 0), |s| (s.as_ptr(), s.len()));
        Self {
            tiles: v.tiles_bytes.as_ptr() as *const u32,
            tiles_bytes: v.tiles_bytes.len(),
            srow: v.srow_f32.as_ptr(),
            suh,
            suh_words,
            svh,
            svh_words,
            svh_zero,
            svh_zero_words,
            code_idx: v.code_idx as i32,
            rows_n: v.rows_n as i32,
            cols_k: v.cols_k as i32,
            words_per_tile: v.words_per_tile as i32,
            centre_x2: v.centre_x2,
            unit: v.unit,
            rot_in: v.rot_in as i32,
            rot_out: v.rot_out as i32,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MetalMoeExpertDesc {
    gate: MetalMoeMatRef,
    up: MetalMoeMatRef,
    down: MetalMoeMatRef,
    weight: f32,
}

unsafe extern "C" {
    fn misfit_fitq2_metal_register_region(ptr: *const c_void, len: usize, err_buf: *mut c_char, err_cap: i32) -> i32;
    fn misfit_fitq2_metal_unregister_region(ptr: *const c_void);
    fn misfit_fitq2_metal_moe_m1(
        x_in: *const f32,
        dm: i32,
        d_ff: i32,
        act_kind: i32,
        param0: f32,
        param1: f32,
        experts: *const MetalMoeExpertDesc,
        n_act: i32,
        out_f32: *mut f32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
}

pub fn register_mmap_region(ptr: *const u8, len: usize) -> Result<(), String> {
    if ptr.is_null() || len == 0 {
        return Ok(());
    }
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_metal_register_region(ptr as *const c_void, len, err_buf.as_mut_ptr(), err_buf.len() as i32)
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    Ok(())
}

pub fn unregister_mmap_region(ptr: *const u8) {
    if !ptr.is_null() {
        unsafe { misfit_fitq2_metal_unregister_region(ptr as *const c_void) };
    }
}

/// Runs a single-CB concurrent GPU MoE layer (M=1). Returns Ok(true) if handled on GPU, Ok(false) if
/// weights are outside registered zero-copy regions (caller should fall back).
pub fn moe_m1(
    x_in: &[f32],
    dm: usize,
    d_ff: usize,
    act_kind: i32,
    param0: f32,
    param1: f32,
    experts: &[(Option<&Fitq2View<'_>>, &Fitq2View<'_>, &Fitq2View<'_>, f32)],
    out_f32: &mut [f32],
) -> Result<bool, String> {
    let mut descs: Vec<MetalMoeExpertDesc> = Vec::with_capacity(experts.len());
    for &(g, u, d, w) in experts {
        descs.push(MetalMoeExpertDesc {
            gate: g.map_or_else(MetalMoeMatRef::empty, MetalMoeMatRef::from_view),
            up: MetalMoeMatRef::from_view(u),
            down: MetalMoeMatRef::from_view(d),
            weight: w,
        });
    }
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_metal_moe_m1(
            x_in.as_ptr(),
            dm as i32,
            d_ff as i32,
            act_kind,
            param0,
            param1,
            descs.as_ptr(),
            descs.len() as i32,
            out_f32.as_mut_ptr(),
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc == -2 {
        return Ok(false);
    }
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    Ok(true)
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MetalQ6kJob {
    w: *const u8,
    w_bytes: usize,
    rows_n: i32,
    cols_k: i32,
    dst: *mut f32,
}

unsafe extern "C" {
    fn misfit_metal_q6k_gemv_batch(
        x_in: *const f32,
        cols_k: i32,
        jobs: *const MetalQ6kJob,
        n_jobs: i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
}

pub fn q6k_gemv_batch(x_in: &[f32], cols_k: usize, jobs: &mut [(&[u8], usize, &mut [f32])]) -> Result<bool, String> {
    if jobs.is_empty() {
        return Ok(true);
    }
    let mut c_jobs: Vec<MetalQ6kJob> = Vec::with_capacity(jobs.len());
    for (w, rows, dst) in jobs.iter_mut() {
        c_jobs.push(MetalQ6kJob {
            w: w.as_ptr(),
            w_bytes: w.len(),
            rows_n: *rows as i32,
            cols_k: cols_k as i32,
            dst: dst.as_mut_ptr(),
        });
    }
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_metal_q6k_gemv_batch(
            x_in.as_ptr(),
            cols_k as i32,
            c_jobs.as_ptr(),
            c_jobs.len() as i32,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc == -2 {
        return Ok(false);
    }
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    Ok(true)
}

// ============================================================================
// Inkling 2 Mini single-command-buffer Metal graph (`MetalInkGraph`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalInkMatRef {
    pub tiles_off: u64,
    pub srow_off: u64,
    pub suh_off: u64,
    pub svh_off: u64,
    pub zero_off: u64,
    pub code_idx: i32,
    pub words_per_tile: i32,
    pub centre_x2: i32,
    pub rot_in: i32,
    pub rot_out: i32,
    pub flags: i32,
    pub unit: f32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MetalInkExpertDesc {
    pub gate: MetalInkMatRef,
    pub up: MetalInkMatRef,
    pub down: MetalInkMatRef,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MetalInkLayerDesc {
    pub swa: i32,
    pub looped: i32,
    pub n_in_norm: i32,
    pub n_attn_query: i32,
    pub q: MetalFitq2MatDesc,
    pub k: MetalFitq2MatDesc,
    pub v: MetalFitq2MatDesc,
    pub gate: MetalFitq2MatDesc,
    pub out: MetalFitq2MatDesc,
    pub rel_ptr: *const u8,
    pub rel_bytes: usize,
    pub sink_ptr: *const u8,
    pub sink_bytes: usize,
    pub ktap_ptr: *const u8,
    pub ktap_bytes: usize,
    pub vtap_ptr: *const u8,
    pub vtap_bytes: usize,
    pub in_norm: [*const f32; 3],
    pub ffn_norm: *const f32,
    pub q_clip: *const f32,
    pub rel_clip: *const f32,
    pub rel_bias: *const f32,
    pub k_conv: *const f32,
    pub v_conv: *const f32,
    pub attn_conv: *const f32,
    pub ffn_conv: *const f32,
    pub attn_query: *const f32,
    pub ffn_query: *const f32,
    pub router: *const f32,
    pub pick_bias: *const f32,
    pub msg_query: *const f32,
    pub ctrl_down: [*const f32; 4],
    pub ctrl_gain: [*const f32; 4],
    pub ctrl_forget: [*const f32; 4],
    pub exp_base_ptr: *const c_void,
    pub exp_base_len: usize,
    pub experts_ptr: *const MetalInkExpertDesc,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct MetalInkConfig {
    pub n_layer: i32,
    pub n_pass: i32,
    pub dm: i32,
    pub n_head: i32,
    pub n_head_kv: i32,
    pub head_dim: i32,
    pub n_vocab: i32,
    pub n_vocab_pad: i32,
    pub window: i32,
    pub n_expert: i32,
    pub n_used: i32,
    pub d_ff: i32,
    pub block: i32,
    pub n_rel: i32,
    pub extent: i32,
    pub loop_start: i32,
    pub loop_end: i32,
    pub loop_count: i32,
    pub rank: i32,
    pub use_expanded: i32,
    pub eps: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub w_scale: f32,
    pub softcap: f32,
    pub out_norm_ptr: *const f32,
    pub out_query_ptr: *const f32,
    pub out_head_q8_ptr: *const u8,
    pub out_head_q8_bytes: usize,
    pub pass_cap_ptr: *const i32,
    pub pass_layer_ptr: *const i32,
    pub pass_loop_ptr: *const i32,
}

unsafe extern "C" {
    fn misfit_ink_metal_create(
        cfg: *const MetalInkConfig,
        layers: *const MetalInkLayerDesc,
        out_graph: *mut *mut c_void,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_ink_metal_destroy(graph: *mut c_void);
    fn misfit_ink_metal_clear_state(graph: *mut c_void);
    fn misfit_ink_metal_sync_conv_to_gpu(graph: *mut c_void, pass_idx: i32, hist: *const f32, len: usize);
    fn misfit_ink_metal_sync_conv_from_gpu(graph: *mut c_void, pass_idx: i32, hist: *mut f32, len: usize);
    fn misfit_ink_metal_sync_kv_range_to_gpu(
        graph: *mut c_void,
        pass_idx: i32,
        slot0: i32,
        count: i32,
        k_f16: *const u16,
        v_f16: *const u16,
    );
    fn misfit_ink_metal_sync_kv_range_from_gpu(
        graph: *mut c_void,
        pass_idx: i32,
        slot0: i32,
        count: i32,
        k_f16: *mut u16,
        v_f16: *mut u16,
    );
    fn misfit_ink_metal_step(
        graph: *mut c_void,
        x_in: *const f32,
        pos: i32,
        output_mode: i32,
        out_logits: *mut f32,
        out_argmax: *mut u32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
}

pub struct MetalInkGraph {
    raw: *mut c_void,
}

// SAFETY: MetalInkGraph is owned by a single Ink instance and synchronized in C++.
unsafe impl Send for MetalInkGraph {}

impl Drop for MetalInkGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { misfit_ink_metal_destroy(self.raw) };
        }
    }
}

impl MetalInkGraph {
    pub fn prepare_mat_desc(view: &Fitq2View<'_>, use_expanded: bool) -> Result<MetalFitq2MatDesc, String> {
        let handle = get_or_upload_slab(view)?;
        if use_expanded {
            let mut err_buf = [0 as c_char; 512];
            let rc = unsafe { misfit_fitq2_metal_ensure_expanded(handle, err_buf.as_mut_ptr(), err_buf.len() as i32) };
            if rc != 0 {
                return Err(err_str(&err_buf));
            }
        }
        Ok(MetalFitq2MatDesc {
            slab_handle: handle,
            code_idx: view.code_idx as i32,
            rows_n: view.rows_n as i32,
            cols_k: view.cols_k as i32,
            words_per_tile: view.words_per_tile as i32,
            centre_x2: view.centre_x2,
            unit: view.unit,
            rot_in: view.rot_in as i32,
            rot_out: view.rot_out as i32,
            suh_ptr: view.suh_bits.map_or(std::ptr::null(), |s| s.as_ptr()),
            suh_words: view.suh_bits.map_or(0, |s| s.len()),
            svh_ptr: view.svh_bits.map_or(std::ptr::null(), |s| s.as_ptr()),
            svh_words: view.svh_bits.map_or(0, |s| s.len()),
            svh_zero_ptr: view.svh_zero.map_or(std::ptr::null(), |s| s.as_ptr()),
            svh_zero_words: view.svh_zero.map_or(0, |s| s.len()),
        })
    }

    pub fn create(cfg: &MetalInkConfig, layers: &[MetalInkLayerDesc]) -> Result<Self, String> {
        device_info()?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_ink_metal_create(cfg, layers.as_ptr(), &mut raw, err_buf.as_mut_ptr(), err_buf.len() as i32)
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(Self { raw })
    }

    pub fn clear_state(&mut self) {
        unsafe { misfit_ink_metal_clear_state(self.raw) };
    }

    pub fn sync_conv_to_gpu(&mut self, pass_idx: usize, hist: &[f32]) {
        unsafe { misfit_ink_metal_sync_conv_to_gpu(self.raw, pass_idx as i32, hist.as_ptr(), hist.len()) };
    }

    pub fn sync_conv_from_gpu(&self, pass_idx: usize, hist: &mut [f32]) {
        unsafe { misfit_ink_metal_sync_conv_from_gpu(self.raw, pass_idx as i32, hist.as_mut_ptr(), hist.len()) };
    }

    pub fn sync_kv_range_to_gpu(&mut self, pass_idx: usize, slot0: usize, count: usize, k_f16: &[u16], v_f16: &[u16]) {
        unsafe {
            misfit_ink_metal_sync_kv_range_to_gpu(
                self.raw,
                pass_idx as i32,
                slot0 as i32,
                count as i32,
                k_f16.as_ptr(),
                v_f16.as_ptr(),
            );
        }
    }

    pub fn sync_kv_range_from_gpu(
        &self,
        pass_idx: usize,
        slot0: usize,
        count: usize,
        k_f16: &mut [u16],
        v_f16: &mut [u16],
    ) {
        unsafe {
            misfit_ink_metal_sync_kv_range_from_gpu(
                self.raw,
                pass_idx as i32,
                slot0 as i32,
                count as i32,
                k_f16.as_mut_ptr(),
                v_f16.as_mut_ptr(),
            );
        }
    }

    /// Runs all 48 Inkling passes inside a single Metal command buffer.
    /// `output_mode`: 0 = skip head, 1 = full logits (with softcap), 2 = GPU argmax (8-byte readback).
    pub fn step_mode(
        &mut self,
        x_in: &[f32],
        pos: u32,
        output_mode: i32,
        out_logits: Option<&mut [f32]>,
    ) -> Result<Option<u32>, String> {
        let mut err_buf = [0 as c_char; 512];
        let mut argmax_id: u32 = 0;
        let out_l = match out_logits {
            Some(s) => s.as_mut_ptr(),
            None => std::ptr::null_mut(),
        };
        let out_a = if output_mode == 2 { &mut argmax_id as *mut u32 } else { std::ptr::null_mut() };
        let rc = unsafe {
            misfit_ink_metal_step(
                self.raw,
                x_in.as_ptr(),
                pos as i32,
                output_mode,
                out_l,
                out_a,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(if output_mode == 2 { Some(argmax_id) } else { None })
    }
}
