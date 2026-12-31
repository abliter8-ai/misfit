//! cuda - Safe Rust wrapper over the native NVIDIA CUDA FITQ 2.0 backend (`fitq2_cuda.cu`).
//! Compiled when `--features cuda` is enabled (`cfg(fitq2_cuda)`).

pub mod gemma_mod;
pub use gemma_mod::{CudaDraftMatDesc, GemmaCuda, GemmaCudaConfig};

use crate::fitq2::{Fitq2A8, Fitq2View, apply_deltanet_reorder, apply_output_epilogue};
use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceInfo {
    pub dev_id: i32,
    pub name: String,
    pub major: i32,
    pub minor: i32,
    pub total_mem_bytes: u64,
    pub free_mem_bytes: u64,
}

impl CudaDeviceInfo {
    pub fn arch_string(&self) -> String {
        format!("sm_{}{}", self.major, self.minor)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CudaStats {
    pub launches: u64,
    pub syncs: u64,
    pub bytes_read: u64,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub cached_slabs: usize,
    pub cached_bytes: usize,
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

struct CudaSlabHandle {
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: CUDA slab allocations are immutable after upload and all launches synchronize inside C++.
unsafe impl Send for CudaSlabHandle {}
unsafe impl Sync for CudaSlabHandle {}

impl Drop for CudaSlabHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: returned by misfit_fitq2_cuda_upload_slab, freed once on Drop.
            unsafe { misfit_fitq2_cuda_free_slab(self.ptr) };
        }
    }
}

struct SlabCache {
    map: HashMap<SlabKey, (Arc<CudaSlabHandle>, u64)>,
    order: VecDeque<(SlabKey, u64)>,
    total_bytes: usize,
    next_gen: u64,
    limit_bytes: usize,
}

impl SlabCache {
    fn new(limit_bytes: usize) -> Self {
        Self { map: HashMap::new(), order: VecDeque::new(), total_bytes: 0, next_gen: 1, limit_bytes }
    }

    fn evict_to_fit(&mut self, incoming: usize) {
        if self.limit_bytes == 0 || self.total_bytes.saturating_add(incoming) <= self.limit_bytes {
            return;
        }
        let mut deferred = VecDeque::new();
        while self.total_bytes.saturating_add(incoming) > self.limit_bytes {
            let Some((k, g)) = self.order.pop_front() else { break };
            let stale_or_busy = match self.map.get(&k) {
                Some((_, cur_g)) if *cur_g != g => continue,
                Some((arc, _)) => Arc::strong_count(arc) > 1,
                None => continue,
            };
            if stale_or_busy {
                deferred.push_back((k, g));
                continue;
            }
            if let Some((arc, _)) = self.map.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(arc.bytes);
                drop(arc);
            }
        }
        while let Some(item) = deferred.pop_back() {
            self.order.push_front(item);
        }
    }

    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
        self.total_bytes = 0;
    }
}

#[repr(C)]
struct CudaBatchJob {
    handle: *mut c_void,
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
}

unsafe extern "C" {
    fn misfit_fitq2_cuda_init(
        req_dev: i32,
        out_dev_id: *mut i32,
        out_name: *mut c_char,
        name_cap: i32,
        out_major: *mut i32,
        out_minor: *mut i32,
        out_total_mem: *mut u64,
        out_free_mem: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_cuda_upload_slab(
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

    fn misfit_fitq2_cuda_free_slab(handle: *mut c_void);

    fn misfit_fitq2_cuda_raw_mac_s32(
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

    fn misfit_fitq2_cuda_matmul_range(
        handle: *mut c_void,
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

    fn misfit_fitq2_cuda_matmul_batch(
        jobs: *const CudaBatchJob,
        n_jobs: i32,
        out_did_epilogue: *mut i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_cuda_stats(
        out_launches: *mut u64,
        out_syncs: *mut u64,
        out_bytes_read: *mut u64,
        out_h2d_bytes: *mut u64,
        out_d2h_bytes: *mut u64,
    );
}

fn err_str(buf: &[c_char]) -> String {
    // SAFETY: C++ always writes NUL-terminated ASCII/UTF-8 into err_buf.
    unsafe { CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned() }
}

fn slab_fingerprint(tiles: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let n = tiles.len();
    for &idx in &[0, n / 4, n / 2, (3 * n) / 4, n.saturating_sub(8)] {
        if idx < n {
            for &b in &tiles[idx..(idx + 8).min(n)] {
                h ^= b as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        }
    }
    h
}

pub fn device_info() -> Result<CudaDeviceInfo, String> {
    static INFO: OnceLock<Result<CudaDeviceInfo, String>> = OnceLock::new();
    INFO.get_or_init(|| {
        let req_dev = crate::switches::num::<i32>("MISFIT_CUDA_DEVICE").unwrap_or(-1);
        let mut dev_id = 0i32;
        let mut name_buf = [0 as c_char; 256];
        let mut err_buf = [0 as c_char; 512];
        let (mut maj, mut min) = (0i32, 0i32);
        let (mut total, mut free) = (0u64, 0u64);
        let rc = unsafe {
            misfit_fitq2_cuda_init(
                req_dev,
                &mut dev_id,
                name_buf.as_mut_ptr(),
                name_buf.len() as i32,
                &mut maj,
                &mut min,
                &mut total,
                &mut free,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(CudaDeviceInfo {
            dev_id,
            name: err_str(&name_buf),
            major: maj,
            minor: min,
            total_mem_bytes: total,
            free_mem_bytes: free,
        })
    })
    .clone()
}

fn cache() -> &'static Mutex<SlabCache> {
    static CACHE: OnceLock<Mutex<SlabCache>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let limit_mb = crate::switches::num::<usize>("MISFIT_CUDA_CACHE_MB").unwrap_or(0);
        let limit_bytes = if limit_mb > 0 {
            limit_mb.saturating_mul(1 << 20)
        } else {
            // Default: keep 1.5 GiB VRAM headroom above free memory reported at init.
            device_info()
                .map(|i| i.free_mem_bytes.saturating_sub(1536 << 20) as usize)
                .unwrap_or(0)
        };
        Mutex::new(SlabCache::new(limit_bytes))
    })
}

pub fn clear_weight_cache() {
    cache().lock().unwrap_or_else(|e| e.into_inner()).clear();
}

pub fn stats() -> CudaStats {
    let mut s = CudaStats::default();
    unsafe {
        misfit_fitq2_cuda_stats(
            &mut s.launches,
            &mut s.syncs,
            &mut s.bytes_read,
            &mut s.h2d_bytes,
            &mut s.d2h_bytes,
        );
    }
    let c = cache().lock().unwrap_or_else(|e| e.into_inner());
    s.cached_slabs = c.map.len();
    s.cached_bytes = c.total_bytes;
    s
}

#[cfg(test)]
pub fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner())
}

fn get_or_upload_slab(view: &Fitq2View<'_>) -> Result<Arc<CudaSlabHandle>, String> {
    let key = SlabKey {
        tiles_ptr: view.tiles_bytes.as_ptr() as usize,
        tiles_len: view.tiles_bytes.len(),
        srow_ptr: view.srow_f32.as_ptr() as usize,
        code_id: view.code_id,
        rows_n: view.rows_n,
        cols_k: view.cols_k,
        fingerprint: slab_fingerprint(view.tiles_bytes),
    };
    {
        let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
        let g = c.next_gen;
        if let Some((arc, cur_gen)) = c.map.get_mut(&key) {
            *cur_gen = g;
            let ret = Arc::clone(arc);
            c.next_gen += 1;
            c.order.push_back((key, g));
            return Ok(ret);
        }
    }

    let _ = device_info()?;
    let svh_words = view.rows_n.div_ceil(32);
    let has_mask = view.svh_bits.is_some() || view.svh_zero.is_some();
    let incoming_bytes = view.tiles_bytes.len()
        + view.rows_n * 4
        + if has_mask {
            svh_words * 4 * (view.svh_bits.is_some() as usize + view.svh_zero.is_some() as usize)
        } else {
            0
        };

    let mut handle: *mut c_void = std::ptr::null_mut();
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_cuda_upload_slab(
            view.tiles_bytes.as_ptr() as *const u32,
            view.tiles_bytes.len(),
            view.srow_f32.as_ptr(),
            view.rows_n,
            view.svh_bits.map_or(std::ptr::null(), |v| v.as_ptr()),
            view.svh_zero.map_or(std::ptr::null(), |v| v.as_ptr()),
            if has_mask { svh_words } else { 0 },
            &mut handle,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    let arc = Arc::new(CudaSlabHandle { ptr: handle, bytes: incoming_bytes });
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    c.evict_to_fit(incoming_bytes);
    let g = c.next_gen;
    c.next_gen += 1;
    c.total_bytes = c.total_bytes.saturating_add(incoming_bytes);
    c.map.insert(key, (Arc::clone(&arc), g));
    c.order.push_back((key, g));
    Ok(arc)
}

pub fn fitq2_cuda_raw_mac_s32(view: &Fitq2View<'_>, a8_linear: &[i8], m: usize, out_s32: &mut [i32]) -> Result<(), String> {
    if a8_linear.len() < m * view.cols_k || out_s32.len() < m * view.rows_n {
        return Err("fitq2_cuda_raw_mac_s32: buffer too small".to_string());
    }
    let slab = get_or_upload_slab(view)?;
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_cuda_raw_mac_s32(
            slab.ptr,
            view.code_idx as i32,
            view.rows_n as i32,
            view.cols_k as i32,
            view.words_per_tile as i32,
            m as i32,
            a8_linear.as_ptr(),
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

pub fn fitq2_cuda_matmul_range(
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
    let slab = get_or_upload_slab(view)?;
    let mut did_epilogue = 0i32;
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_cuda_matmul_range(
            slab.ptr,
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
            dst.as_mut_ptr(),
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
    if did_epilogue == 0 {
        apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
    } else if nt_begin == 0 && nt_end * 16 == view.rows_n && view.flags != 0 {
        apply_deltanet_reorder(view.flags, view.rows_n, a8.m, dst, y_stride);
    }
    Ok(())
}

pub fn matmul_batch(jobs: &mut [(&Fitq2View<'_>, &Fitq2A8, &mut [f32], usize)]) -> Result<(), String> {
    if jobs.is_empty() {
        return Ok(());
    }
    let mut slabs = Vec::with_capacity(jobs.len());
    let mut raw_jobs = Vec::with_capacity(jobs.len());
    for (view, a8, dst, y_stride) in jobs.iter_mut() {
        let slab = get_or_upload_slab(view)?;
        raw_jobs.push(CudaBatchJob {
            handle: slab.ptr,
            code_idx: view.code_idx as i32,
            rows_n: view.rows_n as i32,
            cols_k: view.cols_k as i32,
            words_per_tile: view.words_per_tile as i32,
            centre_x2: view.centre_x2,
            unit: view.unit,
            rot_out: view.rot_out as i32,
            flags: view.flags,
            m: a8.m as i32,
            a8_block: a8.a8_block as i32,
            a8_linear: a8.q8_linear.as_ptr(),
            sx: a8.sx.as_ptr(),
            sum_a: a8.sum_a.as_ptr(),
            dst: dst.as_mut_ptr(),
            y_stride: *y_stride as i32,
        });
        slabs.push(slab);
    }
    let mut did = vec![0i32; raw_jobs.len()];
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_cuda_matmul_batch(
            raw_jobs.as_ptr(),
            raw_jobs.len() as i32,
            did.as_mut_ptr(),
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    for (i, (view, a8, dst, y_stride)) in jobs.iter_mut().enumerate() {
        if did[i] == 0 {
            apply_output_epilogue(view, a8.m, dst, *y_stride, 0, view.rows_n / 16);
        } else if view.flags != 0 {
            apply_deltanet_reorder(view.flags, view.rows_n, a8.m, dst, *y_stride);
        }
    }
    Ok(())
}
