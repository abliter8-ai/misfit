//! hip - Safe Rust wrapper over the native ROCm HIP FITQ 2.0 backend (`fitq2_hip.hip`).
//! Compiled only when `--features hip` is enabled (`cfg(fitq2_hip)`).

use crate::fitq2::{Fitq2A8, Fitq2View, apply_output_epilogue};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HipDeviceInfo {
    pub dev_id: i32,
    pub name: String,
    pub arch: String,
    pub integrated: bool,
    pub warp_size: i32,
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

struct HipSlabHandle(*mut c_void);

// SAFETY: device pointers inside HipSlab are immutable after upload and only read by synchronized launches.
unsafe impl Send for HipSlabHandle {}

impl Drop for HipSlabHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: handle was returned by misfit_fitq2_hip_upload_slab and freed once on drop.
            unsafe {
                misfit_fitq2_hip_free_slab(self.0);
            }
        }
    }
}

unsafe extern "C" {
    fn misfit_fitq2_hip_init(
        dev_spec: *const c_char,
        out_dev_id: *mut i32,
        out_name: *mut c_char,
        name_cap: i32,
        out_arch: *mut c_char,
        arch_cap: i32,
        out_integrated: *mut i32,
        out_warp_size: *mut i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_hip_upload_slab(
        tiles: *const u32,
        tiles_bytes: usize,
        srow: *const f32,
        rows_n: usize,
        svh_bits: *const u32,
        svh_zero: *const u32,
        svh_words: usize,
        out_handle: *mut *mut c_void,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_hip_free_slab(handle: *mut c_void);

    fn misfit_fitq2_hip_matmul_range(
        slab_handle: *mut c_void,
        code_idx: i32,
        rows_n: i32,
        cols_k: i32,
        words_per_tile: i32,
        centre_x2: i32,
        unit: f32,
        rot_out: i32,
        flags: u32,
        m: i32,
        a8_block: i32,
        a8_linear: *const i8,
        sx: *const f32,
        sum_a: *const i32,
        dst: *mut f32,
        y_stride: i32,
        nt_begin: i32,
        nt_end: i32,
        out_did_epilogue: *mut i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_hip_raw_mac_s32(
        slab_handle: *mut c_void,
        code_idx: i32,
        rows_n: i32,
        cols_k: i32,
        words_per_tile: i32,
        m: i32,
        a8_linear: *const i8,
        out_s32: *mut i32,
        use_wmma: i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_hip_reset_scratch();
}

fn err_str(buf: &[c_char]) -> String {
    // SAFETY: C helper always NUL-terminates `buf`.
    unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
}

/// Initializes the selected ROCm HIP device once (respecting `TORC_HIP_DEV`; defaults to `gfx1151`).
pub fn device_info() -> Result<HipDeviceInfo, String> {
    static INFO: OnceLock<Result<HipDeviceInfo, String>> = OnceLock::new();
    INFO.get_or_init(|| {
        let dev_env = crate::switches::get("TORC_HIP_DEV");
        let c_spec = dev_env.as_deref().and_then(|s| {
            let t = s.trim();
            if t.is_empty() { None } else { CString::new(t).ok() }
        });
        let mut dev_id = -1i32;
        let mut integrated = 0i32;
        let mut warp_size = 0i32;
        let mut name_buf = [0 as c_char; 256];
        let mut arch_buf = [0 as c_char; 128];
        let mut err_buf = [0 as c_char; 512];
        // SAFETY: output buffers are valid and NUL-terminated by the C helper.
        let rc = unsafe {
            misfit_fitq2_hip_init(
                c_spec.as_ref().map_or(core::ptr::null(), |s| s.as_ptr()),
                &mut dev_id,
                name_buf.as_mut_ptr(),
                name_buf.len() as i32,
                arch_buf.as_mut_ptr(),
                arch_buf.len() as i32,
                &mut integrated,
                &mut warp_size,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(HipDeviceInfo {
            dev_id,
            name: err_str(&name_buf),
            arch: err_str(&arch_buf),
            integrated: integrated != 0,
            warp_size,
        })
    })
    .clone()
}

fn fnv1a_u32(mut h: u64, v: u32) -> u64 {
    h ^= v as u64;
    h.wrapping_mul(0x0100_0000_01B3)
}

fn slab_fingerprint(view: &Fitq2View<'_>) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    h = fnv1a_u32(h, view.code_id as u32);
    h = fnv1a_u32(h, view.rows_n as u32);
    h = fnv1a_u32(h, view.cols_k as u32);
    h = fnv1a_u32(h, view.flags);
    h = fnv1a_u32(h, view.unit.to_bits());
    let tiles = view.tiles_u32();
    let n = tiles.len();
    for i in 0..8.min(n) {
        h = fnv1a_u32(h, tiles[i]);
    }
    if n > 8 {
        let mid = n / 2;
        for i in mid..mid.saturating_add(4).min(n) {
            h = fnv1a_u32(h, tiles[i]);
        }
        for i in n.saturating_sub(8)..n {
            h = fnv1a_u32(h, tiles[i]);
        }
    }
    let sr = view.srow_f32;
    for i in 0..4.min(sr.len()) {
        h = fnv1a_u32(h, sr[i].to_bits());
    }
    for i in sr.len().saturating_sub(4)..sr.len() {
        h = fnv1a_u32(h, sr[i].to_bits());
    }
    if let Some(sv) = view.svh_bits {
        for &w in sv.iter().take(4) {
            h = fnv1a_u32(h, w);
        }
    }
    if let Some(sz) = view.svh_zero {
        for &w in sz.iter().take(4) {
            h = fnv1a_u32(h, w);
        }
    }
    h
}

fn slab_cache() -> &'static Mutex<HashMap<SlabKey, HipSlabHandle>> {
    static CACHE: OnceLock<Mutex<HashMap<SlabKey, HipSlabHandle>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Releases all cached device-resident FITQ2 weight slabs and reusable device scratch buffers.
pub fn clear_weight_cache() {
    if let Ok(mut map) = slab_cache().lock() {
        map.clear();
    }
    // SAFETY: releases global scratch buffers guarded by C++ mutex.
    unsafe {
        misfit_fitq2_hip_reset_scratch();
    }
}

fn with_uploaded_slab<R>(
    view: &Fitq2View<'_>,
    f: impl FnOnce(*mut c_void) -> Result<R, String>,
) -> Result<R, String> {
    let _info = device_info()?;
    let tiles = view.tiles_u32();
    let key = SlabKey {
        tiles_ptr: tiles.as_ptr() as usize,
        tiles_len: view.tiles_bytes.len(),
        srow_ptr: view.srow_f32.as_ptr() as usize,
        code_id: view.code_id,
        rows_n: view.rows_n,
        cols_k: view.cols_k,
        fingerprint: slab_fingerprint(view),
    };
    let mut guard = slab_cache().lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains_key(&key) {
        let mut handle: *mut c_void = core::ptr::null_mut();
        let mut err_buf = [0 as c_char; 512];
        let svh_words = view.rows_n.div_ceil(32);
        // SAFETY: all slices live through upload; errors are returned cleanly.
        let rc = unsafe {
            misfit_fitq2_hip_upload_slab(
                tiles.as_ptr(),
                view.tiles_bytes.len(),
                view.srow_f32.as_ptr(),
                view.rows_n,
                view.svh_bits.map_or(core::ptr::null(), |s| s.as_ptr()),
                view.svh_zero.map_or(core::ptr::null(), |s| s.as_ptr()),
                if view.svh_bits.is_some() || view.svh_zero.is_some() { svh_words } else { 0 },
                &mut handle,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        guard.insert(key, HipSlabHandle(handle));
    }
    let handle = guard.get(&key).expect("just inserted").0;
    f(handle)
}

/// Runs FITQ 2.0 matmul over tile range `nt_begin..nt_end` on the selected ROCm HIP device.
pub fn fitq2_hip_matmul_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) -> Result<(), String> {
    if nt_begin >= nt_end || a8.m == 0 {
        return Ok(());
    }
    let mut did_epilogue = 0i32;
    let mut err_buf = [0 as c_char; 512];
    let dst_ptr = dst.as_mut_ptr();
    with_uploaded_slab(view, |handle| {
        // SAFETY: Fitq2View/Fitq2A8/dst dimensions match contract; errors propagate cleanly.
        let rc = unsafe {
            misfit_fitq2_hip_matmul_range(
                handle,
                view.code_idx as i32,
                view.rows_n as i32,
                view.cols_k as i32,
                view.words_per_tile as i32,
                view.centre_x2,
                view.unit,
                view.rot_out as i32,
                view.flags,
                a8.m as i32,
                a8.a8_block as i32,
                a8.q8_linear.as_ptr(),
                a8.sx.as_ptr(),
                a8.sum_a.as_ptr(),
                dst_ptr,
                y_stride as i32,
                nt_begin as i32,
                nt_end as i32,
                &mut did_epilogue,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    })?;
    if did_epilogue == 0 {
        apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
    }
    Ok(())
}

/// Exact integer `u8 * s8 -> s32` raw MAC on HIP (`use_wmma = false` for Wave32 `sudot4` GEMV,
/// `true` for Wave32 `wmma_iu8`).
pub fn fitq2_hip_raw_mac_s32(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    out_s32: &mut [i32],
    use_wmma: bool,
) -> Result<(), String> {
    let mut err_buf = [0 as c_char; 512];
    let out_ptr = out_s32.as_mut_ptr();
    with_uploaded_slab(view, |handle| {
        // SAFETY: slice lengths match matrix dimensions.
        let rc = unsafe {
            misfit_fitq2_hip_raw_mac_s32(
                handle,
                view.code_idx as i32,
                view.rows_n as i32,
                view.cols_k as i32,
                view.words_per_tile as i32,
                a8.m as i32,
                a8.q8_linear.as_ptr(),
                out_ptr,
                if use_wmma { 1 } else { 0 },
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(())
    })
}
