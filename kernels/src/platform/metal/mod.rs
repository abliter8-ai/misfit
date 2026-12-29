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
    let mut err_buf = [0 as c_char; 512];
    for (view, a8, dst, y_stride) in jobs.iter_mut() {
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
    for (view, a8, dst, y_stride) in jobs.iter_mut() {
        if a8.m > 0 {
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
