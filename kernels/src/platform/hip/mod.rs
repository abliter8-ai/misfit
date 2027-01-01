//! hip - Safe Rust wrapper over the native ROCm HIP FITQ 2.0 backend (`fitq2_hip.hip`).
//! Compiled only when `--features hip` is enabled (`cfg(fitq2_hip)`).

use crate::fitq2::{Fitq2A8, Fitq2View, apply_output_epilogue};
use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Instant;

pub mod minicpm_vit;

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

struct HipSlabHandle {
    ptr: *mut c_void,
    bytes: usize,
}

// SAFETY: device pointers inside HipSlab are immutable after upload and only read by synchronized launches.
unsafe impl Send for HipSlabHandle {}
unsafe impl Sync for HipSlabHandle {}

impl Drop for HipSlabHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: handle was returned by misfit_fitq2_hip_upload_slab and freed once on drop.
            unsafe {
                misfit_fitq2_hip_free_slab(self.ptr);
            }
        }
    }
}

struct SlabCache {
    map: HashMap<SlabKey, (Arc<HipSlabHandle>, u64)>,
    order: VecDeque<(SlabKey, u64)>,
    total_bytes: usize,
    next_gen: u64,
    limit_bytes: usize,
}

impl SlabCache {
    fn new(limit_bytes: usize) -> Self {
        Self { map: HashMap::new(), order: VecDeque::new(), total_bytes: 0, next_gen: 1, limit_bytes }
    }

    fn evict_to_fit(&mut self, incoming: usize) -> usize {
        if self.limit_bytes == 0 || self.total_bytes.saturating_add(incoming) <= self.limit_bytes {
            return 0;
        }
        let mut evicted = 0usize;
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
                evicted += 1;
                drop(arc);
            }
        }
        while let Some(item) = deferred.pop_back() {
            self.order.push_front(item);
        }
        evicted
    }

    fn evict_all_unused(&mut self) -> usize {
        let mut evicted = 0usize;
        let keys: Vec<SlabKey> = self
            .map
            .iter()
            .filter_map(|(k, (arc, _))| (Arc::strong_count(arc) == 1).then_some(*k))
            .collect();
        for k in keys {
            if let Some((arc, _)) = self.map.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(arc.bytes);
                evicted += 1;
                drop(arc);
            }
        }
        self.order.retain(|(k, g)| self.map.get(k).is_some_and(|(_, cg)| cg == g));
        evicted
    }
}

#[repr(C)]
struct MoeExpertRaw {
    up_slab: *mut c_void,
    dn_slab: *mut c_void,
    up_code_idx: i32,
    dn_code_idx: i32,
    up_words_per_tile: i32,
    dn_words_per_tile: i32,
    up_centre_x2: i32,
    dn_centre_x2: i32,
    up_unit: f32,
    dn_unit: f32,
    row_off: i32,
    m_rows: i32,
    m1_wt: f32,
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
        suh_bits: *const u32,
        suh_words: usize,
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
        mode: i32,
        out_did_epilogue: *mut i32,
        out_is_wmma: *mut i32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_hip_matmul_f32(
        slab_handle: *mut c_void,
        code_idx: i32,
        rows_n: i32,
        cols_k: i32,
        words_per_tile: i32,
        centre_x2: i32,
        unit: f32,
        rot_in: i32,
        rot_out: i32,
        flags: u32,
        m: i32,
        x_f32: *const f32,
        x_stride: i32,
        dst: *mut f32,
        y_stride: i32,
        nt_begin: i32,
        nt_end: i32,
        mode: i32,
        out_did_epilogue: *mut i32,
        out_is_wmma: *mut i32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_hip_matmul_f32_resident(
        slab_handle: *mut c_void,
        code_idx: i32,
        rows_n: i32,
        cols_k: i32,
        rot_in: i32,
        rot_out: i32,
        m: i32,
        x_f32: *const f32,
        dst: *mut f32,
        mode: i32,
        iters: i32,
        out_gpu_ns_per_iter: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_hip_matmul_a8_resident(
        slab_handle: *mut c_void,
        code_idx: i32,
        rows_n: i32,
        cols_k: i32,
        words_per_tile: i32,
        centre_x2: i32,
        unit: f32,
        rot_out: i32,
        m: i32,
        a8_block: i32,
        a8_linear: *const i8,
        sx: *const f32,
        sum_a: *const i32,
        dst: *mut f32,
        mode: i32,
        iters: i32,
        out_gpu_ns_per_iter: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_hip_moe_layer_a16(
        latent_in: *const f32,
        lat: i32,
        d_ff: i32,
        n_tok: i32,
        relu_clamp: f32,
        n_act: i32,
        shared_up_suh: i32,
        experts: *const MoeExpertRaw,
        total_rows: i32,
        tok_idx: *const i32,
        tok_offs: *const i32,
        tok_src: *const i32,
        tok_wt: *const f32,
        latent_out: *mut f32,
        out_gpu_ns: *mut u64,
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

    fn misfit_fitq2_hip_moe_layer(
        latent_in: *const f32,
        lat: i32,
        d_ff: i32,
        n_tok: i32,
        relu_clamp: f32,
        n_act: i32,
        shared_up_suh: i32,
        experts: *const MoeExpertRaw,
        total_rows: i32,
        tok_idx: *const i32,
        tok_offs: *const i32,
        tok_src: *const i32,
        tok_wt: *const f32,
        latent_out: *mut f32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_fitq2_hip_reset_scratch();

    fn misfit_dense_hip_upload_slab(
        ty: u32,
        raw: *const u8,
        raw_bytes: usize,
        rows_n: usize,
        cols_k: usize,
        out_handle: *mut *mut c_void,
        out_bytes: *mut usize,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_dense_hip_free_slab(handle: *mut c_void);

    fn misfit_dense_hip_mm_group(
        x_f32: *const f32,
        m: i32,
        cols_k: i32,
        jobs: *const DenseJobRaw,
        n_jobs: i32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_dense_hip_ffn_relu2(
        x_f32: *const f32,
        m: i32,
        cols_k: i32,
        up_slab: *mut c_void,
        up_ty: u32,
        hidden_n: i32,
        down_slab: *mut c_void,
        down_ty: u32,
        rows_out: i32,
        relu_clamp: f32,
        y_out: *mut f32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_dense_hip_moe_shared_and_up(
        x_shared: *const f32,
        latent_out: *const f32,
        routed_norm: *const f32,
        m: i32,
        dm: i32,
        lat: i32,
        hidden_n: i32,
        up_slab: *mut c_void,
        up_ty: u32,
        down_slab: *mut c_void,
        down_ty: u32,
        lup_slab: *mut c_void,
        lup_ty: u32,
        relu_clamp: f32,
        rms_eps: f32,
        y_out: *mut f32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_dense_hip_reset_scratch();

    fn misfit_mqa_hip_alloc_cache(
        cap: i32,
        out_handle: *mut *mut c_void,
        out_bytes: *mut usize,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_mqa_hip_free_cache(handle: *mut c_void);

    fn misfit_mqa_hip_forward(
        cache_handle: *mut c_void,
        h_k: *const i8,
        h_v: *const i8,
        h_ks: *const f32,
        h_vs: *const f32,
        h_ik: *const i8,
        h_iks: *const f32,
        sync_lo: i32,
        sync_hi: i32,
        h_q: *const f32,
        h_qi8: *const i8,
        h_qwt: *const f32,
        pos0: i32,
        n: i32,
        nh: i32,
        kv_start: i32,
        top_k: i32,
        attn_scale: f32,
        h_att_out: *mut f32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_mqa_hip_forward_batch_slots(
        reqs: *const MqaSlotReqRaw,
        n_slots: i32,
        nh: i32,
        top_k: i32,
        attn_scale: f32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;

    fn misfit_mqa_hip_reset_scratch();

    fn misfit_gdp_hip_alloc_state(
        ng: i32,
        out_handle: *mut *mut c_void,
        out_bytes: *mut usize,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_gdp_hip_free_state(handle: *mut c_void);
    fn misfit_gdp_hip_upload_state(
        handle: *mut c_void,
        h_conv: *const f32,
        h_ssm: *const f32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_gdp_hip_download_state(
        handle: *mut c_void,
        h_conv: *mut f32,
        h_ssm: *mut f32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_gdp_hip_copy_state(
        dst_handle: *mut c_void,
        src_handle: *mut c_void,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_gdp_hip_upload_weights(
        ng: i32,
        h_conv1d: *const f32,
        h_a: *const f32,
        h_dt_bias: *const f32,
        h_ssm_norm: *const f32,
        out_handle: *mut *mut c_void,
        out_bytes: *mut usize,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_gdp_hip_free_weights(handle: *mut c_void);
    fn misfit_gdp_hip_scan(
        state_handle: *mut c_void,
        weights_handle: *mut c_void,
        h_q: *const f32,
        h_k: *const f32,
        h_v: *const f32,
        h_gate: *const f32,
        h_beta: *const f32,
        h_alpha: *const f32,
        n: i32,
        ng: i32,
        decay_min: f32,
        rms_eps: f32,
        h_rec_out: *mut f32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_gdp_hip_reset_scratch();
    fn misfit_dense_hip_gdp_layer(
        x_f32: *const f32,
        m: i32,
        cols_k: i32,
        in_jobs: *const DenseGdpProjRaw,
        gdp_state: *mut c_void,
        gdp_weights: *mut c_void,
        ng: i32,
        decay_min: f32,
        rms_eps: f32,
        out_proj: *const DenseGdpProjRaw,
        y_out: *mut f32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_dense_hip_gdp_batch_slots(
        x_f32: *const f32,
        n_slots: i32,
        cols_k: i32,
        in_jobs: *const DenseGdpProjRaw,
        gdp_states: *const *mut c_void,
        gdp_weights: *mut c_void,
        ng: i32,
        decay_min: f32,
        rms_eps: f32,
        out_proj: *const DenseGdpProjRaw,
        y_out: *mut f32,
        out_gpu_ns: *mut u64,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseJobRaw {
    slab: *mut c_void,
    ty: u32,
    rows_n: i32,
    dst: *mut f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseGdpProjRaw {
    slab: *mut c_void,
    ty: u32,
    rows_n: i32,
    code_idx: i32,
    rot_in: i32,
    rot_out: i32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MqaSlotReqRaw {
    cache_handle: *mut c_void,
    h_k: *const i8,
    h_v: *const i8,
    h_ks: *const f32,
    h_vs: *const f32,
    h_ik: *const i8,
    h_iks: *const f32,
    sync_lo: i32,
    sync_hi: i32,
    h_q: *const f32,
    h_qi8: *const i8,
    h_qwt: *const f32,
    pos0: i32,
    n: i32,
    kv_start: i32,
    h_att_out: *mut f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DenseKey {
    ptr: usize,
    len: usize,
    ty: u32,
    rows_n: usize,
    cols_k: usize,
    fingerprint: u64,
}

struct DenseSlabHandle {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for DenseSlabHandle {}
unsafe impl Sync for DenseSlabHandle {}

impl Drop for DenseSlabHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { misfit_dense_hip_free_slab(self.ptr) };
        }
    }
}

struct DenseSlabCache {
    map: HashMap<DenseKey, Arc<DenseSlabHandle>>,
    total_bytes: usize,
}

fn dense_cache() -> &'static RwLock<DenseSlabCache> {
    static DCACHE: OnceLock<RwLock<DenseSlabCache>> = OnceLock::new();
    DCACHE.get_or_init(|| RwLock::new(DenseSlabCache { map: HashMap::new(), total_bytes: 0 }))
}

fn dense_fingerprint(ty: u32, data: &[u8], rows_n: usize, cols_k: usize) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    h = fnv1a_u32(h, ty);
    h = fnv1a_u32(h, rows_n as u32);
    h = fnv1a_u32(h, cols_k as u32);
    h = fnv1a_u32(h, data.len() as u32);
    let n = data.len();
    for i in (0..n.min(32)).step_by(4) {
        if i + 4 <= n {
            h = fnv1a_u32(h, u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]));
        }
    }
    if n > 64 {
        let mid = (n / 2) & !3;
        for i in (mid..n.min(mid + 16)).step_by(4) {
            if i + 4 <= n {
                h = fnv1a_u32(h, u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]));
            }
        }
        let tail = (n - 32) & !3;
        for i in (tail..n).step_by(4) {
            if i + 4 <= n {
                h = fnv1a_u32(h, u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]));
            }
        }
    }
    h
}

/// Returns `true` when native HIP dense `Q6_K`/`Q8_0` offload is enabled (`TORC_HIP_DENSE`, default `1`).
pub fn hip_dense_enabled() -> bool {
    !crate::switches::is("TORC_HIP_DENSE", "0")
}

/// Opt-in GPU-resident single-stream HIP decode graph for dense Qwen3.5 / Qwen3.8 / LFM3 models.
/// Default `false` until hardware-qualified; set `MISFIT_HIP_GRAPH=1` to enable.
#[inline]
pub fn hip_graph_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switches::on("TORC_HIP_GRAPH"))
}

/// Returns the configured GTT slab pool chunk size in MiB (`TORC_HIP_SLAB_POOL_MB`, default `64`, `0` disables pooling).
pub fn hip_slab_pool_mb() -> usize {
    crate::switches::num::<usize>("TORC_HIP_SLAB_POOL_MB").unwrap_or(64)
}

/// Returns `true` when UMA coherent zero-copy mapped staging is enabled (`TORC_HIP_UMA`, default `1` on integrated GPUs).
pub fn hip_uma_enabled() -> bool {
    !crate::switches::is("TORC_HIP_UMA", "0")
}

/// Returns `true` when Wave 3B-1 fast dense HIP kernels are enabled (`TORC_HIP_DENSE_FAST`, default `1`).
pub fn hip_dense_fast_enabled() -> bool {
    !crate::switches::is("TORC_HIP_DENSE_FAST", "0")
}

/// Returns `true` when bank-conflict-free `128x64` / `64x64` dense WMMA prefill tiling is enabled (`TORC_HIP_DENSE_WMMA256`, default `1`).
pub fn hip_dense_wmma256_enabled() -> bool {
    !crate::switches::is("TORC_HIP_DENSE_WMMA256", "0")
}

/// Returns `true` when lossless contiguous 224-byte `Q6_K` row-block upload layout is enabled (`TORC_HIP_Q6K_CONTIG`, default `1`).
pub fn hip_q6k_contig_enabled() -> bool {
    !crate::switches::is("TORC_HIP_Q6K_CONTIG", "0")
}

/// Returns `true` when fused single-host MoE `shared + rms_norm + latent_up + add` on GPU is enabled (`TORC_HIP_MOE_SH_FUSE`, default `1`).
pub fn hip_moe_sh_fuse_enabled() -> bool {
    !crate::switches::is("TORC_HIP_MOE_SH_FUSE", "0")
}

/// Returns `true` when experimental Wave 3B-4 MoE prefill optimisations are enabled (`TORC_HIP_MOE_FAST`, default `0`: rejected after measuring +1.09s slower on 21.4K cold prefill).
pub fn hip_moe_fast_enabled() -> bool {
    crate::switches::is("TORC_HIP_MOE_FAST", "1")
}

/// Returns the native HIP MQA + Lightning Indexer mode (`TORC_HIP_MQA`): `0` off, `1` auto (default), `2` force all calls.
pub fn hip_mqa_mode() -> u8 {
    match crate::switches::get("TORC_HIP_MQA").as_deref() {
        Some("0") => 0,
        Some("2") | Some("force") => 2,
        _ => 1,
    }
}

/// Returns the minimum available context length for `TORC_HIP_MQA=1` auto dispatch (`TORC_HIP_MQA_MIN_AVAIL`, default `0`).
pub fn hip_mqa_min_avail() -> usize {
    crate::switches::num::<usize>("TORC_HIP_MQA_MIN_AVAIL").unwrap_or(0)
}

/// Returns `true` when fused device-resident HIP GDP layer execution is enabled (`TORC_HIP_GDP`, default `1`).
pub fn hip_gdp_enabled() -> bool {
    !crate::switches::is("TORC_HIP_GDP", "0")
}

/// Returns `true` when opt-in fused multi-slot parallel HIP GDP batching is enabled (`TORC_HIP_GDP_BATCH=1`, default `0` until hardware qualification).
pub fn hip_gdp_batch_enabled() -> bool {
    hip_gdp_enabled() && hip_dense_enabled() && crate::switches::is("TORC_HIP_GDP_BATCH", "1")
}

/// Returns `true` when opt-in GPU-resident speculative GDP verification & rollback is enabled (`TORC_HIP_GDP_VERIFY=1`, default `0` until hardware qualification).
pub fn hip_gdp_verify_enabled() -> bool {
    hip_gdp_enabled() && crate::switches::is("TORC_HIP_GDP_VERIFY", "1")
}

/// Returns `true` when opt-in multi-slot batched HIP MQA execution (1 sync/layer) is enabled (`TORC_HIP_MQA_BATCH=1`, default `0` until hardware qualification).
pub fn hip_mqa_batch_enabled() -> bool {
    hip_mqa_mode() != 0 && crate::switches::is("TORC_HIP_MQA_BATCH", "1")
}

/// Returns `true` when opt-in multi-row `M=2..8` dense GEMV fusion is enabled (`TORC_HIP_DENSE_BATCH_M=1`, default `0` until hardware qualification).
pub fn hip_dense_batch_m_enabled() -> bool {
    hip_dense_fast_enabled() && crate::switches::is("TORC_HIP_DENSE_BATCH_M", "1")
}

/// Per-layer device-resident GDP state (`conv [3, ch]` + `ssm [ng, 64, 128]`).
pub struct HipGdpState {
    ptr: *mut c_void,
    ng: usize,
    ch: usize,
    ssm_len: usize,
    bytes: usize,
}

unsafe impl Send for HipGdpState {}
unsafe impl Sync for HipGdpState {}

impl Drop for HipGdpState {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { misfit_gdp_hip_free_state(self.ptr) };
        }
    }
}

impl HipGdpState {
    pub fn new(ng: usize) -> Result<Self, String> {
        let _info = device_info()?;
        let mut handle: *mut c_void = core::ptr::null_mut();
        let mut bytes = 0usize;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gdp_hip_alloc_state(ng as i32, &mut handle, &mut bytes, err_buf.as_mut_ptr(), err_buf.len() as i32)
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        let ch = ng * (128 + 3 * 128 + 3 * 64);
        Ok(Self { ptr: handle, ng, ch, ssm_len: ng * 64 * 128, bytes })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn upload(&self, conv: &[f32], ssm: &[f32]) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gdp_hip_upload_state(self.ptr, conv.as_ptr(), ssm.as_ptr(), err_buf.as_mut_ptr(), err_buf.len() as i32)
        };
        if rc != 0 { Err(err_str(&err_buf)) } else { Ok(()) }
    }

    pub fn download(&self, conv: &mut [f32], ssm: &mut [f32]) -> Result<(), String> {
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gdp_hip_download_state(self.ptr, conv.as_mut_ptr(), ssm.as_mut_ptr(), err_buf.as_mut_ptr(), err_buf.len() as i32)
        };
        if rc != 0 { Err(err_str(&err_buf)) } else { Ok(()) }
    }

    pub fn download_vecs(&self) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mut conv = vec![0.0f32; 3 * self.ch];
        let mut ssm = vec![0.0f32; self.ssm_len];
        self.download(&mut conv, &mut ssm)?;
        Ok((conv, ssm))
    }

    /// Device-to-device copy of GDP state (`conv` + `ssm`) from `src` into `self` with zero host round-trip.
    pub fn copy_from(&self, src: &HipGdpState) -> Result<(), String> {
        if self.ng != src.ng {
            return Err(format!("HipGdpState::copy_from ng mismatch: {} vs {}", self.ng, src.ng));
        }
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gdp_hip_copy_state(self.ptr, src.ptr, err_buf.as_mut_ptr(), err_buf.len() as i32)
        };
        if rc != 0 { Err(err_str(&err_buf)) } else { Ok(()) }
    }

    pub fn ng(&self) -> usize {
        self.ng
    }
}

/// Immutable per-layer GDP weights on device (`conv1d`, `a`, `dt_bias`, `ssm_norm`).
pub struct HipGdpWeights {
    ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for HipGdpWeights {}
unsafe impl Sync for HipGdpWeights {}

impl Drop for HipGdpWeights {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { misfit_gdp_hip_free_weights(self.ptr) };
        }
    }
}

impl HipGdpWeights {
    pub fn new(ng: usize, conv1d: &[f32], a: &[f32], dt_bias: &[f32], ssm_norm: &[f32]) -> Result<Self, String> {
        let _info = device_info()?;
        let mut handle: *mut c_void = core::ptr::null_mut();
        let mut bytes = 0usize;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_gdp_hip_upload_weights(
                ng as i32,
                conv1d.as_ptr(),
                a.as_ptr(),
                dt_bias.as_ptr(),
                ssm_norm.as_ptr(),
                &mut handle,
                &mut bytes,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(Self { ptr: handle, bytes })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Runs standalone exact-F32 GDP scan on HIP (used by unit tests and `run_gdp_batch_slots`).
#[allow(clippy::too_many_arguments)]
pub fn hip_gdp_scan(
    state: &HipGdpState,
    weights: &HipGdpWeights,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    gate: &[f32],
    beta: &[f32],
    alpha: &[f32],
    n: usize,
    ng: usize,
    decay_min: f32,
    rms_eps: f32,
    rec_out: &mut [f32],
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    let rc = unsafe {
        misfit_gdp_hip_scan(
            state.ptr,
            weights.ptr,
            q.as_ptr(),
            k.as_ptr(),
            v.as_ptr(),
            gate.as_ptr(),
            beta.as_ptr(),
            alpha.as_ptr(),
            n as i32,
            ng as i32,
            decay_min,
            rms_eps,
            rec_out.as_mut_ptr(),
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if let Some(st) = t0 {
        let in_b = ((q.len() + k.len() + v.len() + gate.len() + beta.len() + alpha.len()) * 4) as u64;
        let out_b = (rec_out.len() * 4) as u64;
        PROF.gdp_calls.fetch_add(1, Ordering::Relaxed);
        PROF.sync_calls.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add(in_b, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add(out_b, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

fn prepare_gdp_proj(
    ty: u32,
    data: &[u8],
    rows_n: usize,
    cols_k: usize,
    dense_handles: &mut Vec<Arc<DenseSlabHandle>>,
    fitq2_handles: &mut Vec<Arc<HipSlabHandle>>,
    q6: &mut u64,
    q8: &mut u64,
    fq: &mut u64,
) -> Result<DenseGdpProjRaw, String> {
    if ty == 40 {
        let view = Fitq2View::parse(data).ok_or_else(|| "invalid FITQ2 tensor header in GDP projection".to_string())?;
        if view.rows_n != rows_n || view.cols_k != cols_k {
            return Err(format!(
                "FITQ2 GDP projection shape mismatch: header {}x{}, expected {}x{}",
                view.rows_n, view.cols_k, rows_n, cols_k
            ));
        }
        let h = get_or_upload_slab(&view)?;
        let raw = DenseGdpProjRaw {
            slab: h.ptr,
            ty: 40,
            rows_n: rows_n as i32,
            code_idx: view.code_idx as i32,
            rot_in: view.rot_in as i32,
            rot_out: view.rot_out as i32,
            flags: view.flags,
        };
        fitq2_handles.push(h);
        *fq += 1;
        Ok(raw)
    } else if ty == 8 || ty == 14 {
        let h = get_or_upload_dense_slab(ty, data, rows_n, cols_k)?;
        let raw = DenseGdpProjRaw {
            slab: h.ptr,
            ty,
            rows_n: rows_n as i32,
            code_idx: 0,
            rot_in: 0,
            rot_out: 0,
            flags: 0,
        };
        dense_handles.push(h);
        if ty == 14 { *q6 += 1; } else { *q8 += 1; }
        Ok(raw)
    } else {
        Err(format!("unsupported GDP projection tensor type {ty}"))
    }
}

/// Fused device-resident GDP layer: `x -> [q,k,v,gate,beta,alpha] -> gdp_scan_kernel -> attn_output -> y_out` (1 sync!).
/// Supports mixed `Q8_0 (8)`, `Q6_K (14)`, and native `TY_FITQ2 (40)` projections (including DeltaNet 24x3/12x3 reorder on GPU).
#[allow(clippy::too_many_arguments)]
pub fn hip_dense_gdp_layer(
    x_f32: &[f32],
    m: usize,
    cols_k: usize,
    in_mats: &[(u32, &[u8], usize); 6],
    state: &HipGdpState,
    weights: &HipGdpWeights,
    ng: usize,
    decay_min: f32,
    rms_eps: f32,
    out_ty: u32,
    out_data: &[u8],
    rows_out: usize,
    y_out: &mut [f32],
) -> Result<(), String> {
    if m == 0 || cols_k == 0 || rows_out == 0 {
        return Ok(());
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let mut dense_handles: Vec<Arc<DenseSlabHandle>> = Vec::with_capacity(7);
    let mut fitq2_handles: Vec<Arc<HipSlabHandle>> = Vec::with_capacity(7);
    let mut raw_jobs: [DenseGdpProjRaw; 6] = [DenseGdpProjRaw {
        slab: core::ptr::null_mut(), ty: 0, rows_n: 0, code_idx: 0, rot_in: 0, rot_out: 0, flags: 0,
    }; 6];
    let (mut q6, mut q8, mut fq) = (0u64, 0u64, 0u64);
    for i in 0..6 {
        let (ty, data, rn) = in_mats[i];
        raw_jobs[i] = prepare_gdp_proj(ty, data, rn, cols_k, &mut dense_handles, &mut fitq2_handles, &mut q6, &mut q8, &mut fq)?;
    }
    let d_g = ng * 64;
    let out_raw = prepare_gdp_proj(out_ty, out_data, rows_out, d_g, &mut dense_handles, &mut fitq2_handles, &mut q6, &mut q8, &mut fq)?;
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    let rc = unsafe {
        misfit_dense_hip_gdp_layer(
            x_f32.as_ptr(),
            m as i32,
            cols_k as i32,
            raw_jobs.as_ptr(),
            state.ptr,
            weights.ptr,
            ng as i32,
            decay_min,
            rms_eps,
            &out_raw,
            y_out.as_mut_ptr(),
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    drop(fitq2_handles);
    drop(dense_handles);
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if let Some(st) = t0 {
        if q6 > 0 { PROF.q6k_calls.fetch_add(q6, Ordering::Relaxed); }
        if q8 > 0 { PROF.q8_0_calls.fetch_add(q8, Ordering::Relaxed); }
        if fq > 0 { PROF.gdp_fitq2_projs.fetch_add(fq, Ordering::Relaxed); }
        if m >= 2 && m <= 8 && hip_dense_batch_m_enabled() && (q6 + q8) > 0 {
            PROF.dense_batch_m_calls.fetch_add(1, Ordering::Relaxed);
        }
        PROF.gdp_calls.fetch_add(1, Ordering::Relaxed);
        PROF.sync_calls.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add((m * cols_k * 4) as u64, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add((m * rows_out * 4) as u64, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Fused device-resident multi-slot GDP layer: runs 6 batched input projections (`M = states.len()`),
/// parallel `gdp_scan_batch_slots_kernel` across all independent slot states, and `attn_output` in ONE sync.
/// Supports mixed `Q8_0 (8)`, `Q6_K (14)`, and native `TY_FITQ2 (40)` projections.
#[allow(clippy::too_many_arguments)]
pub fn hip_dense_gdp_batch_slots(
    x_f32: &[f32],
    cols_k: usize,
    in_mats: &[(u32, &[u8], usize); 6],
    states: &[&HipGdpState],
    weights: &HipGdpWeights,
    ng: usize,
    decay_min: f32,
    rms_eps: f32,
    out_ty: u32,
    out_data: &[u8],
    rows_out: usize,
    y_out: &mut [f32],
) -> Result<(), String> {
    let n_slots = states.len();
    if n_slots == 0 || cols_k == 0 || rows_out == 0 {
        return Ok(());
    }
    if n_slots > 16 {
        return Err(format!("hip_dense_gdp_batch_slots supports up to 16 slots, got {n_slots}"));
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let mut dense_handles: Vec<Arc<DenseSlabHandle>> = Vec::with_capacity(7);
    let mut fitq2_handles: Vec<Arc<HipSlabHandle>> = Vec::with_capacity(7);
    let mut raw_jobs: [DenseGdpProjRaw; 6] = [DenseGdpProjRaw {
        slab: core::ptr::null_mut(), ty: 0, rows_n: 0, code_idx: 0, rot_in: 0, rot_out: 0, flags: 0,
    }; 6];
    let (mut q6, mut q8, mut fq) = (0u64, 0u64, 0u64);
    for i in 0..6 {
        let (ty, data, rn) = in_mats[i];
        raw_jobs[i] = prepare_gdp_proj(ty, data, rn, cols_k, &mut dense_handles, &mut fitq2_handles, &mut q6, &mut q8, &mut fq)?;
    }
    let d_g = ng * 64;
    let out_raw = prepare_gdp_proj(out_ty, out_data, rows_out, d_g, &mut dense_handles, &mut fitq2_handles, &mut q6, &mut q8, &mut fq)?;
    let mut state_ptrs = [core::ptr::null_mut::<c_void>(); 16];
    for (i, s) in states.iter().enumerate() {
        state_ptrs[i] = s.ptr;
    }
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    let rc = unsafe {
        misfit_dense_hip_gdp_batch_slots(
            x_f32.as_ptr(),
            n_slots as i32,
            cols_k as i32,
            raw_jobs.as_ptr(),
            state_ptrs.as_ptr(),
            weights.ptr,
            ng as i32,
            decay_min,
            rms_eps,
            &out_raw,
            y_out.as_mut_ptr(),
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    drop(fitq2_handles);
    drop(dense_handles);
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if let Some(st) = t0 {
        if q6 > 0 { PROF.q6k_calls.fetch_add(q6, Ordering::Relaxed); }
        if q8 > 0 { PROF.q8_0_calls.fetch_add(q8, Ordering::Relaxed); }
        if fq > 0 { PROF.gdp_fitq2_projs.fetch_add(fq, Ordering::Relaxed); }
        if n_slots >= 2 && n_slots <= 8 && hip_dense_batch_m_enabled() && (q6 + q8) > 0 {
            PROF.dense_batch_m_calls.fetch_add(1, Ordering::Relaxed);
        }
        PROF.gdp_calls.fetch_add(1, Ordering::Relaxed);
        PROF.gdp_batch_calls.fetch_add(1, Ordering::Relaxed);
        PROF.sync_calls.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add((n_slots * cols_k * 4) as u64, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add((n_slots * rows_out * 4) as u64, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Per-layer device mirror of CPU-owned `KvFmt::I8` MQA KV + Lightning Indexer keys.
pub struct HipMqaCache {
    ptr: *mut c_void,
    cap: usize,
    bytes: usize,
}

// SAFETY: device memory inside HipMqaCache is accessed strictly under the C++ MQA stream mutex.
unsafe impl Send for HipMqaCache {}
unsafe impl Sync for HipMqaCache {}

impl Drop for HipMqaCache {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { misfit_mqa_hip_free_cache(self.ptr) };
        }
    }
}

impl HipMqaCache {
    pub fn new(cap: usize) -> Result<Self, String> {
        let _info = device_info()?;
        let mut handle: *mut c_void = core::ptr::null_mut();
        let mut bytes = 0usize;
        let mut err_buf = [0 as c_char; 512];
        let rc = unsafe {
            misfit_mqa_hip_alloc_cache(
                cap as i32,
                &mut handle,
                &mut bytes,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(Self { ptr: handle, cap, bytes })
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Runs native HIP sparse NoPE MQA + exact int8 Lightning Indexer over `cache` after syncing `[sync_lo, sync_hi)`.
#[allow(clippy::too_many_arguments)]
pub fn hip_mqa_forward(
    cache: &HipMqaCache,
    k: &[i8],
    v: &[i8],
    ks: &[f32],
    vs: &[f32],
    ik: &[i8],
    iks: &[f32],
    sync_lo: usize,
    sync_hi: usize,
    q: &[f32],
    qi8: &[i8],
    qwt: &[f32],
    pos0: usize,
    n: usize,
    nh: usize,
    kv_start: usize,
    top_k: usize,
    attn_scale: f32,
    att_out: &mut [f32],
) -> Result<(), String> {
    if n == 0 || nh == 0 {
        return Ok(());
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    let qi8_ptr = if qi8.is_empty() { core::ptr::null() } else { qi8.as_ptr() };
    let qwt_ptr = if qwt.is_empty() { core::ptr::null() } else { qwt.as_ptr() };
    let rc = unsafe {
        misfit_mqa_hip_forward(
            cache.ptr,
            k.as_ptr(),
            v.as_ptr(),
            ks.as_ptr(),
            vs.as_ptr(),
            ik.as_ptr(),
            iks.as_ptr(),
            sync_lo as i32,
            sync_hi as i32,
            q.as_ptr(),
            qi8_ptr,
            qwt_ptr,
            pos0 as i32,
            n as i32,
            nh as i32,
            kv_start as i32,
            top_k as i32,
            attn_scale,
            att_out.as_mut_ptr(),
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if let Some(st) = t0 {
        let sync_n = sync_hi.saturating_sub(sync_lo);
        let q_bytes = (n * nh * 256 * 4) as u64;
        let kv_bytes = (sync_n * 652) as u64;
        let qi_bytes = (qi8.len() + qwt.len() * 4) as u64;
        PROF.mqa_calls.fetch_add(1, Ordering::Relaxed);
        PROF.sync_calls.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add(q_bytes + kv_bytes + qi_bytes, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add(q_bytes, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Per-slot descriptor for `hip_mqa_forward_batch_slots`.
pub struct MqaSlotReq<'a> {
    pub cache: &'a HipMqaCache,
    pub k: &'a [i8],
    pub v: &'a [i8],
    pub ks: &'a [f32],
    pub vs: &'a [f32],
    pub ik: &'a [i8],
    pub iks: &'a [f32],
    pub sync_lo: usize,
    pub sync_hi: usize,
    pub q: &'a [f32],
    pub qi8: &'a [i8],
    pub qwt: &'a [f32],
    pub pos0: usize,
    pub n: usize,
    pub kv_start: usize,
    pub att_out: &'a mut [f32],
}

/// Runs native HIP sparse NoPE MQA + exact int8 Lightning Indexer across up to 16 independent slots in ONE stream sync.
pub fn hip_mqa_forward_batch_slots(
    reqs: &mut [MqaSlotReq<'_>],
    nh: usize,
    top_k: usize,
    attn_scale: f32,
) -> Result<(), String> {
    let n_slots = reqs.len();
    if n_slots == 0 || nh == 0 {
        return Ok(());
    }
    if n_slots > 16 {
        return Err(format!("hip_mqa_forward_batch_slots supports up to 16 slots, got {n_slots}"));
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let mut raw_reqs: Vec<MqaSlotReqRaw> = Vec::with_capacity(n_slots);
    let mut h2d_bytes = 0u64;
    let mut d2h_bytes = 0u64;
    for r in reqs.iter_mut() {
        raw_reqs.push(MqaSlotReqRaw {
            cache_handle: r.cache.ptr,
            h_k: r.k.as_ptr(),
            h_v: r.v.as_ptr(),
            h_ks: r.ks.as_ptr(),
            h_vs: r.vs.as_ptr(),
            h_ik: r.ik.as_ptr(),
            h_iks: r.iks.as_ptr(),
            sync_lo: r.sync_lo as i32,
            sync_hi: r.sync_hi as i32,
            h_q: r.q.as_ptr(),
            h_qi8: if r.qi8.is_empty() { core::ptr::null() } else { r.qi8.as_ptr() },
            h_qwt: if r.qwt.is_empty() { core::ptr::null() } else { r.qwt.as_ptr() },
            pos0: r.pos0 as i32,
            n: r.n as i32,
            kv_start: r.kv_start as i32,
            h_att_out: r.att_out.as_mut_ptr(),
        });
        if pl > 0 {
            let q_b = (r.n * nh * 256 * 4) as u64;
            let kv_b = (r.sync_hi.saturating_sub(r.sync_lo) * 652) as u64;
            let qi_b = (r.qi8.len() + r.qwt.len() * 4) as u64;
            h2d_bytes += q_b + kv_b + qi_b;
            d2h_bytes += q_b;
        }
    }
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    let rc = unsafe {
        misfit_mqa_hip_forward_batch_slots(
            raw_reqs.as_ptr(),
            n_slots as i32,
            nh as i32,
            top_k as i32,
            attn_scale,
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if let Some(st) = t0 {
        PROF.mqa_calls.fetch_add(n_slots as u64, Ordering::Relaxed);
        PROF.mqa_batch_calls.fetch_add(1, Ordering::Relaxed);
        PROF.sync_calls.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add(h2d_bytes, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add(d2h_bytes, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

fn get_or_upload_dense_slab(ty: u32, data: &[u8], rows_n: usize, cols_k: usize) -> Result<Arc<DenseSlabHandle>, String> {
    let _info = device_info()?;
    let key = DenseKey {
        ptr: data.as_ptr() as usize,
        len: data.len(),
        ty,
        rows_n,
        cols_k,
        fingerprint: dense_fingerprint(ty, data, rows_n, cols_k),
    };
    {
        let cache = dense_cache().read().unwrap_or_else(|e| e.into_inner());
        if let Some(arc) = cache.map.get(&key) {
            if prof_level() > 0 {
                PROF.slab_hits.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Arc::clone(arc));
        }
    }
    let mut cache = dense_cache().write().unwrap_or_else(|e| e.into_inner());
    if let Some(arc) = cache.map.get(&key) {
        if prof_level() > 0 {
            PROF.slab_hits.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Arc::clone(arc));
    }
    let mut handle: *mut c_void = core::ptr::null_mut();
    let mut bytes = 0usize;
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_dense_hip_upload_slab(
            ty,
            data.as_ptr(),
            data.len(),
            rows_n,
            cols_k,
            &mut handle,
            &mut bytes,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    let arc = Arc::new(DenseSlabHandle { ptr: handle, bytes });
    cache.map.insert(key, Arc::clone(&arc));
    cache.total_bytes = cache.total_bytes.saturating_add(bytes);
    if prof_level() > 0 {
        PROF.slab_misses.fetch_add(1, Ordering::Relaxed);
        PROF.slab_allocs.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    }
    Ok(arc)
}

/// Pre-uploads a dense `Q8_0` (`ty=8`) or `Q6_K` (`ty=14`) tensor slab onto the HIP device.
pub fn prewarm_dense_slab(ty: u32, data: &[u8], rows_n: usize, cols_k: usize) -> Result<usize, String> {
    if !((ty == 8 && cols_k.is_multiple_of(32)) || (ty == 14 && cols_k.is_multiple_of(256))) {
        return Ok(0);
    }
    let arc = get_or_upload_dense_slab(ty, data, rows_n, cols_k)?;
    Ok(arc.bytes)
}

/// Executes a batch of dense `Q8_0`/`Q6_K` matrices sharing FP32 input `x_f32 [m, cols_k]` in one HIP stream sync.
pub fn hip_dense_mm_group(
    x_f32: &[f32],
    m: usize,
    cols_k: usize,
    jobs: &mut [(u32, &[u8], usize, &mut [f32])],
) -> Result<(), String> {
    if jobs.is_empty() || m == 0 {
        return Ok(());
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let mut handles: Vec<Arc<DenseSlabHandle>> = Vec::with_capacity(jobs.len());
    let mut raw_jobs: Vec<DenseJobRaw> = Vec::with_capacity(jobs.len());
    let mut q6k_cnt = 0u64;
    let mut q80_cnt = 0u64;
    let mut d2h_bytes = 0u64;
    for (ty, data, rows_n, dst) in jobs.iter_mut() {
        let h = get_or_upload_dense_slab(*ty, data, *rows_n, cols_k)?;
        raw_jobs.push(DenseJobRaw { slab: h.ptr, ty: *ty, rows_n: *rows_n as i32, dst: dst.as_mut_ptr() });
        handles.push(h);
        if *ty == 14 { q6k_cnt += 1; } else if *ty == 8 { q80_cnt += 1; }
        d2h_bytes += (m * *rows_n * 4) as u64;
    }
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    let rc = unsafe {
        misfit_dense_hip_mm_group(
            x_f32.as_ptr(),
            m as i32,
            cols_k as i32,
            raw_jobs.as_ptr(),
            raw_jobs.len() as i32,
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    drop(handles);
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if let Some(st) = t0 {
        if q6k_cnt > 0 { PROF.q6k_calls.fetch_add(q6k_cnt, Ordering::Relaxed); }
        if q80_cnt > 0 { PROF.q8_0_calls.fetch_add(q80_cnt, Ordering::Relaxed); }
        if m >= 2 && m <= 8 && hip_dense_batch_m_enabled() && (q6k_cnt + q80_cnt) > 0 {
            PROF.dense_batch_m_calls.fetch_add(1, Ordering::Relaxed);
        }
        PROF.sync_calls.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add((m * cols_k * 4) as u64, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add(d2h_bytes, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Executes a device-resident dense FFN / shared expert: `y_out = down(clamped_relu2(up(x_f32), relu_clamp))`.
/// Keeps the `hidden_n`-wide intermediate on device with zero D2H/H2D round-trip and one stream sync.
#[allow(clippy::too_many_arguments)]
pub fn hip_dense_ffn_relu2(
    x_f32: &[f32],
    m: usize,
    cols_k: usize,
    up_ty: u32,
    up_data: &[u8],
    hidden_n: usize,
    down_ty: u32,
    down_data: &[u8],
    rows_out: usize,
    relu_clamp: f32,
    y_out: &mut [f32],
) -> Result<(), String> {
    if m == 0 || cols_k == 0 || hidden_n == 0 || rows_out == 0 {
        return Ok(());
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let up_h = get_or_upload_dense_slab(up_ty, up_data, hidden_n, cols_k)?;
    let dn_h = get_or_upload_dense_slab(down_ty, down_data, rows_out, hidden_n)?;
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    let rc = unsafe {
        misfit_dense_hip_ffn_relu2(
            x_f32.as_ptr(),
            m as i32,
            cols_k as i32,
            up_h.ptr,
            up_ty,
            hidden_n as i32,
            dn_h.ptr,
            down_ty,
            rows_out as i32,
            relu_clamp,
            y_out.as_mut_ptr(),
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    drop(up_h);
    drop(dn_h);
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if let Some(st) = t0 {
        let mut q6 = 0u64;
        let mut q8 = 0u64;
        if up_ty == 14 { q6 += 1; } else if up_ty == 8 { q8 += 1; }
        if down_ty == 14 { q6 += 1; } else if down_ty == 8 { q8 += 1; }
        if q6 > 0 { PROF.q6k_calls.fetch_add(q6, Ordering::Relaxed); }
        if q8 > 0 { PROF.q8_0_calls.fetch_add(q8, Ordering::Relaxed); }
        PROF.sync_calls.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add((m * cols_k * 4) as u64, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add((m * rows_out * 4) as u64, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Fused single-host MoE tail:
/// `y_out = down_shexp(clamped_relu2(up_shexp(x_shared), relu_clamp)) + latent_up(rms_norm(latent_out, routed_norm, rms_eps))`
/// Runs all 3 projections, activations, RMSNorm, and residual add in ONE stream sync with zero intermediate D2H/H2D.
#[allow(clippy::too_many_arguments)]
pub fn hip_dense_moe_shared_and_up(
    x_shared: &[f32],
    latent_out: &[f32],
    routed_norm: &[f32],
    m: usize,
    dm: usize,
    lat: usize,
    hidden_n: usize,
    up_ty: u32,
    up_data: &[u8],
    down_ty: u32,
    down_data: &[u8],
    lup_ty: u32,
    lup_data: &[u8],
    relu_clamp: f32,
    rms_eps: f32,
    y_out: &mut [f32],
) -> Result<(), String> {
    if m == 0 || dm == 0 || lat == 0 || hidden_n == 0 {
        return Ok(());
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let up_h = get_or_upload_dense_slab(up_ty, up_data, hidden_n, dm)?;
    let dn_h = get_or_upload_dense_slab(down_ty, down_data, dm, hidden_n)?;
    let lup_h = get_or_upload_dense_slab(lup_ty, lup_data, dm, lat)?;
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    let rc = unsafe {
        misfit_dense_hip_moe_shared_and_up(
            x_shared.as_ptr(),
            latent_out.as_ptr(),
            routed_norm.as_ptr(),
            m as i32,
            dm as i32,
            lat as i32,
            hidden_n as i32,
            up_h.ptr,
            up_ty,
            dn_h.ptr,
            down_ty,
            lup_h.ptr,
            lup_ty,
            relu_clamp,
            rms_eps,
            y_out.as_mut_ptr(),
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    drop(lup_h);
    drop(dn_h);
    drop(up_h);
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if let Some(st) = t0 {
        let mut q6 = 0u64;
        let mut q8 = 0u64;
        for ty in [up_ty, down_ty, lup_ty] {
            if ty == 14 { q6 += 1; } else if ty == 8 { q8 += 1; }
        }
        if q6 > 0 { PROF.q6k_calls.fetch_add(q6, Ordering::Relaxed); }
        if q8 > 0 { PROF.q8_0_calls.fetch_add(q8, Ordering::Relaxed); }
        PROF.sync_calls.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add(((m * dm + m * lat + lat) * 4) as u64, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add((m * dm * 4) as u64, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

// Optional lightweight profiling (`TORC_HIP_PROF=1` host/bytes/cache/fallbacks, `=2` adds HIP event GPU ns).
struct HipProf {
    fitq2_gemv_calls: AtomicU64,
    fitq2_wmma_calls: AtomicU64,
    fitq2_moe_m1_calls: AtomicU64,
    fitq2_moe_batch_calls: AtomicU64,
    q6k_calls: AtomicU64,
    q8_0_calls: AtomicU64,
    mqa_calls: AtomicU64,
    mqa_batch_calls: AtomicU64,
    gdp_calls: AtomicU64,
    gdp_batch_calls: AtomicU64,
    gdp_fitq2_projs: AtomicU64,
    gdp_verify_calls: AtomicU64,
    gdp_verify_rollbacks: AtomicU64,
    dense_batch_m_calls: AtomicU64,
    sync_calls: AtomicU64,
    h2d_bytes: AtomicU64,
    d2h_bytes: AtomicU64,
    slab_hits: AtomicU64,
    slab_misses: AtomicU64,
    slab_allocs: AtomicU64,
    slab_evictions: AtomicU64,
    wall_ns: AtomicU64,
    gpu_ns: AtomicU64,
    cached_bytes: AtomicUsize,
}

static PROF: HipProf = HipProf {
    fitq2_gemv_calls: AtomicU64::new(0),
    fitq2_wmma_calls: AtomicU64::new(0),
    fitq2_moe_m1_calls: AtomicU64::new(0),
    fitq2_moe_batch_calls: AtomicU64::new(0),
    q6k_calls: AtomicU64::new(0),
    q8_0_calls: AtomicU64::new(0),
    mqa_calls: AtomicU64::new(0),
    mqa_batch_calls: AtomicU64::new(0),
    gdp_calls: AtomicU64::new(0),
    gdp_batch_calls: AtomicU64::new(0),
    gdp_fitq2_projs: AtomicU64::new(0),
    gdp_verify_calls: AtomicU64::new(0),
    gdp_verify_rollbacks: AtomicU64::new(0),
    dense_batch_m_calls: AtomicU64::new(0),
    sync_calls: AtomicU64::new(0),
    h2d_bytes: AtomicU64::new(0),
    d2h_bytes: AtomicU64::new(0),
    slab_hits: AtomicU64::new(0),
    slab_misses: AtomicU64::new(0),
    slab_allocs: AtomicU64::new(0),
    slab_evictions: AtomicU64::new(0),
    wall_ns: AtomicU64::new(0),
    gpu_ns: AtomicU64::new(0),
    cached_bytes: AtomicUsize::new(0),
};

fn fallback_map() -> &'static std::sync::Mutex<HashMap<&'static str, u64>> {
    static MAP: OnceLock<std::sync::Mutex<HashMap<&'static str, u64>>> = OnceLock::new();
    MAP.get_or_init(|| std::sync::Mutex::new(HashMap::new()))
}

/// Records an explicit reason why a HIP fused/batched path fell back to a slower or CPU path (reported by `MISFIT_HIP_PROF=1`).
pub fn record_fallback(reason: &'static str) {
    if prof_level() == 0 {
        return;
    }
    if let Ok(mut m) = fallback_map().lock() {
        *m.entry(reason).or_insert(0) += 1;
    }
}

/// Records a GPU-resident speculative GDP verification pass (and whether a partial rollback occurred).
pub fn record_gdp_verify(rollback: bool) {
    if prof_level() == 0 {
        return;
    }
    PROF.gdp_verify_calls.fetch_add(1, Ordering::Relaxed);
    if rollback {
        PROF.gdp_verify_rollbacks.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn prof_level() -> u8 {
    static LVL: OnceLock<u8> = OnceLock::new();
    *LVL.get_or_init(|| match crate::switches::get("TORC_HIP_PROF").as_deref() {
        Some("2") => 2,
        Some("1") => 1,
        _ => 0,
    })
}

/// Returns and resets accumulated HIP profiling counters when `MISFIT_HIP_PROF` (`TORC_HIP_PROF`) is `1` or `2`.
pub fn prof_summary_and_reset() -> Option<String> {
    if prof_level() == 0 {
        return None;
    }
    let gemv = PROF.fitq2_gemv_calls.swap(0, Ordering::Relaxed);
    let wmma = PROF.fitq2_wmma_calls.swap(0, Ordering::Relaxed);
    let moe1 = PROF.fitq2_moe_m1_calls.swap(0, Ordering::Relaxed);
    let moeb = PROF.fitq2_moe_batch_calls.swap(0, Ordering::Relaxed);
    let q6k = PROF.q6k_calls.swap(0, Ordering::Relaxed);
    let q80 = PROF.q8_0_calls.swap(0, Ordering::Relaxed);
    let mqa = PROF.mqa_calls.swap(0, Ordering::Relaxed);
    let mqab = PROF.mqa_batch_calls.swap(0, Ordering::Relaxed);
    let gdp = PROF.gdp_calls.swap(0, Ordering::Relaxed);
    let gdpb = PROF.gdp_batch_calls.swap(0, Ordering::Relaxed);
    let gdpfq = PROF.gdp_fitq2_projs.swap(0, Ordering::Relaxed);
    let gdpv = PROF.gdp_verify_calls.swap(0, Ordering::Relaxed);
    let gdpr = PROF.gdp_verify_rollbacks.swap(0, Ordering::Relaxed);
    let dbm = PROF.dense_batch_m_calls.swap(0, Ordering::Relaxed);
    let syncs = PROF.sync_calls.swap(0, Ordering::Relaxed);
    let h2d = PROF.h2d_bytes.swap(0, Ordering::Relaxed);
    let d2h = PROF.d2h_bytes.swap(0, Ordering::Relaxed);
    let hits = PROF.slab_hits.swap(0, Ordering::Relaxed);
    let miss = PROF.slab_misses.swap(0, Ordering::Relaxed);
    let allocs = PROF.slab_allocs.swap(0, Ordering::Relaxed);
    let evict = PROF.slab_evictions.swap(0, Ordering::Relaxed);
    let wall_ns = PROF.wall_ns.swap(0, Ordering::Relaxed);
    let gpu_ns = PROF.gpu_ns.swap(0, Ordering::Relaxed);
    let cached_mb = PROF.cached_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
    let fb_str = if let Ok(mut m) = fallback_map().lock() {
        if m.is_empty() {
            String::from("none")
        } else {
            let mut items: Vec<(&'static str, u64)> = m.drain().collect();
            items.sort_by_key(|(k, _)| *k);
            items.into_iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(",")
        }
    } else {
        String::from("err")
    };
    Some(format!(
        "hip_prof: gemv={gemv} wmma={wmma} moe_m1={moe1} moe_batch={moeb} q6k={q6k} q8_0={q80} \
         mqa={mqa} mqa_batch={mqab} gdp={gdp} gdp_batch={gdpb} gdp_fitq2={gdpfq} \
         gdp_verify={gdpv} gdp_rollback={gdpr} dense_batch_m={dbm} syncs={syncs} \
         h2d_mb={:.2} d2h_mb={:.2} hits={hits} miss={miss} allocs={allocs} evict={evict} \
         cached_mb={cached_mb:.1} wall_ms={:.2} gpu_ms={:.2} fallbacks=[{fb_str}]",
        h2d as f64 / (1024.0 * 1024.0),
        d2h as f64 / (1024.0 * 1024.0),
        wall_ns as f64 / 1e6,
        gpu_ns as f64 / 1e6
    ))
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
    if let Some(su) = view.suh_bits {
        for &w in su.iter().take(4) {
            h = fnv1a_u32(h, w);
        }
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

fn slab_byte_size(view: &Fitq2View<'_>) -> usize {
    let mut bytes = view.tiles_bytes.len().saturating_add(view.rows_n.saturating_mul(4));
    let svh_words = view.rows_n.div_ceil(32);
    if view.svh_bits.is_some() {
        bytes = bytes.saturating_add(svh_words.saturating_mul(4));
    }
    if view.svh_zero.is_some() {
        bytes = bytes.saturating_add(svh_words.saturating_mul(4));
    }
    if view.suh_bits.is_some() {
        bytes = bytes.saturating_add(view.cols_k.div_ceil(32).saturating_mul(4));
    }
    bytes
}

fn default_cache_limit_bytes() -> usize {
    crate::switches::num::<usize>("TORC_HIP_CACHE_MB")
        .map(|mb| mb.saturating_mul(1024 * 1024))
        .unwrap_or(0)
}

fn slab_cache() -> &'static RwLock<SlabCache> {
    static CACHE: OnceLock<RwLock<SlabCache>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(SlabCache::new(default_cache_limit_bytes())))
}

/// Releases all cached device-resident FITQ2 weight slabs and reusable device scratch buffers.
pub fn clear_weight_cache() {
    if let Ok(mut cache) = slab_cache().write() {
        cache.map.clear();
        cache.order.clear();
        cache.total_bytes = 0;
        PROF.cached_bytes.store(0, Ordering::Relaxed);
    }
    if let Ok(mut dc) = dense_cache().write() {
        dc.map.clear();
        dc.total_bytes = 0;
    }
    // SAFETY: releases global scratch buffers guarded by C++ mutex.
    unsafe {
        misfit_fitq2_hip_reset_scratch();
        misfit_dense_hip_reset_scratch();
        misfit_mqa_hip_reset_scratch();
        misfit_gdp_hip_reset_scratch();
    }
}

/// Current total bytes held in the HIP FITQ2 slab cache.
pub fn cached_slab_bytes() -> usize {
    slab_cache().read().map(|c| c.total_bytes).unwrap_or(0)
}

/// Number of FITQ2 slabs currently cached on device.
pub fn cached_slab_count() -> usize {
    slab_cache().read().map(|c| c.map.len()).unwrap_or(0)
}

#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: OnceLock<std::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(())).lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
fn set_cache_limit_bytes_for_test(limit_bytes: usize) {
    if let Ok(mut cache) = slab_cache().write() {
        cache.limit_bytes = limit_bytes;
        let ev = cache.evict_to_fit(0);
        if ev > 0 && prof_level() > 0 {
            PROF.slab_evictions.fetch_add(ev as u64, Ordering::Relaxed);
        }
        PROF.cached_bytes.store(cache.total_bytes, Ordering::Relaxed);
    }
}

fn get_or_upload_slab(view: &Fitq2View<'_>) -> Result<Arc<HipSlabHandle>, String> {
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
    // Fast path: shared read lock only, clone Arc, drop lock before GPU execution.
    {
        let cache = slab_cache().read().unwrap_or_else(|e| e.into_inner());
        if let Some((arc, _)) = cache.map.get(&key) {
            if prof_level() > 0 {
                PROF.slab_hits.fetch_add(1, Ordering::Relaxed);
            }
            return Ok(Arc::clone(arc));
        }
    }

    let need_bytes = slab_byte_size(view);
    let mut cache = slab_cache().write().unwrap_or_else(|e| e.into_inner());
    if let Some((arc, _)) = cache.map.get(&key) {
        if prof_level() > 0 {
            PROF.slab_hits.fetch_add(1, Ordering::Relaxed);
        }
        return Ok(Arc::clone(arc));
    }
    if cache.limit_bytes > 0 && need_bytes > cache.limit_bytes {
        return Err(format!(
            "HIP FITQ2 slab ({:.2} MiB) exceeds configured cache limit ({:.2} MiB)",
            need_bytes as f64 / (1024.0 * 1024.0),
            cache.limit_bytes as f64 / (1024.0 * 1024.0)
        ));
    }
    let evicted = cache.evict_to_fit(need_bytes);
    if evicted > 0 && prof_level() > 0 {
        PROF.slab_evictions.fetch_add(evicted as u64, Ordering::Relaxed);
    }

    let upload_once = || -> Result<*mut c_void, String> {
        let mut handle: *mut c_void = core::ptr::null_mut();
        let mut err_buf = [0 as c_char; 512];
        let svh_words = view.rows_n.div_ceil(32);
        let suh_words = view.cols_k.div_ceil(32);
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
                view.suh_bits.map_or(core::ptr::null(), |s| s.as_ptr()),
                if view.suh_bits.is_some() { suh_words } else { 0 },
                &mut handle,
                err_buf.as_mut_ptr(),
                err_buf.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err_buf));
        }
        Ok(handle)
    };

    let handle = match upload_once() {
        Ok(h) => h,
        Err(_first_err) => {
            let ev2 = cache.evict_all_unused();
            if ev2 > 0 && prof_level() > 0 {
                PROF.slab_evictions.fetch_add(ev2 as u64, Ordering::Relaxed);
            }
            PROF.cached_bytes.store(cache.total_bytes, Ordering::Relaxed);
            upload_once()?
        }
    };

    let arc = Arc::new(HipSlabHandle { ptr: handle, bytes: need_bytes });
    let entry_gen = cache.next_gen;
    cache.next_gen = cache.next_gen.wrapping_add(1);
    cache.map.insert(key, (Arc::clone(&arc), entry_gen));
    cache.order.push_back((key, entry_gen));
    cache.total_bytes = cache.total_bytes.saturating_add(need_bytes);
    PROF.cached_bytes.store(cache.total_bytes, Ordering::Relaxed);
    if prof_level() > 0 {
        PROF.slab_misses.fetch_add(1, Ordering::Relaxed);
        PROF.slab_allocs.fetch_add(1, Ordering::Relaxed);
        PROF.h2d_bytes.fetch_add(need_bytes as u64, Ordering::Relaxed);
    }
    Ok(arc)
}

/// Runs FITQ 2.0 matmul over tile range `nt_begin..nt_end` on the selected ROCm HIP device.
/// `mode`: `0` = auto crossover, `1` = force Wave32 GEMV, `2` = force Wave32 WMMA.
pub fn fitq2_hip_matmul_range_mode(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
    mode: i32,
) -> Result<(), String> {
    if nt_begin >= nt_end || a8.m == 0 {
        return Ok(());
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let slab = get_or_upload_slab(view)?;
    let mut did_epilogue = 0i32;
    let mut is_wmma = 0i32;
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    // SAFETY: slab Arc keeps device memory alive with cache RwLock released; dimensions match contract.
    let rc = unsafe {
        misfit_fitq2_hip_matmul_range(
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
            mode,
            &mut did_epilogue,
            &mut is_wmma,
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if did_epilogue == 0 {
        apply_output_epilogue(view, a8.m, dst, y_stride, nt_begin, nt_end);
    }
    if let Some(st) = t0 {
        let row_width = (nt_end - nt_begin) * 16;
        let h2d = (a8.m * view.cols_k) + (a8.m * (view.cols_k / a8.a8_block)) * 8;
        let d2h = a8.m * row_width * 4;
        if is_wmma != 0 {
            PROF.fitq2_wmma_calls.fetch_add(1, Ordering::Relaxed);
        } else {
            PROF.fitq2_gemv_calls.fetch_add(1, Ordering::Relaxed);
        }
        PROF.h2d_bytes.fetch_add(h2d as u64, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add(d2h as u64, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HipFitq2Mode {
    Auto,
    A16,
    A8,
    A16Gemv,
    A16Wmma,
    A8Gemv,
    A8Wmma,
}

impl HipFitq2Mode {
    pub fn from_env() -> Self {
        match crate::switches::get("TORC_HIP_FITQ2_MODE").as_deref().map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("a16") => Self::A16,
            Some("a8") => Self::A8,
            Some("a16_gemv") => Self::A16Gemv,
            Some("a16_wmma") => Self::A16Wmma,
            Some("a8_gemv") => Self::A8Gemv,
            Some("a8_wmma") => Self::A8Wmma,
            _ => Self::Auto,
        }
    }

    pub fn use_a16(self) -> bool {
        matches!(self, Self::Auto | Self::A16 | Self::A16Gemv | Self::A16Wmma)
    }

    pub fn kind_code(self) -> i32 {
        match self {
            Self::A16Gemv | Self::A8Gemv => 1,
            Self::A16Wmma | Self::A8Wmma => 2,
            Self::Auto | Self::A16 | Self::A8 => 0,
        }
    }
}

/// Runs FITQ 2.0 A16 FP16 matmul directly from FP32 `x_f32` (`mode`: `0=auto`, `1=gemv`, `2=wmma`).
#[allow(clippy::too_many_arguments)]
pub fn fitq2_hip_matmul_f32_mode(
    view: &Fitq2View<'_>,
    x_f32: &[f32],
    x_stride: usize,
    m: usize,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
    mode: i32,
) -> Result<(), String> {
    if nt_begin >= nt_end || m == 0 {
        return Ok(());
    }
    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let slab = get_or_upload_slab(view)?;
    let mut did_epilogue = 0i32;
    let mut is_wmma = 0i32;
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    // SAFETY: slab Arc keeps device memory alive with cache RwLock released; dimensions match contract.
    let rc = unsafe {
        misfit_fitq2_hip_matmul_f32(
            slab.ptr,
            view.code_idx as i32,
            view.rows_n as i32,
            view.cols_k as i32,
            view.words_per_tile as i32,
            view.centre_x2,
            view.unit,
            view.rot_in as i32,
            view.rot_out as i32,
            view.flags,
            m as i32,
            x_f32.as_ptr(),
            x_stride as i32,
            dst.as_mut_ptr(),
            y_stride as i32,
            nt_begin as i32,
            nt_end as i32,
            mode,
            &mut did_epilogue,
            &mut is_wmma,
            gpu_ns_ptr,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if did_epilogue == 0 {
        apply_output_epilogue(view, m, dst, y_stride, nt_begin, nt_end);
    }
    if let Some(st) = t0 {
        let row_width = (nt_end - nt_begin) * 16;
        let h2d = m * view.cols_k * 4;
        let d2h = m * row_width * 4;
        if is_wmma != 0 {
            PROF.fitq2_wmma_calls.fetch_add(1, Ordering::Relaxed);
        } else {
            PROF.fitq2_gemv_calls.fetch_add(1, Ordering::Relaxed);
        }
        PROF.h2d_bytes.fetch_add(h2d as u64, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add(d2h as u64, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Benchmarks device-resident A16 FP16 matmul (steady-state `hipEvent` ns/iter + output verification buffer).
pub fn fitq2_hip_matmul_f32_resident(
    view: &Fitq2View<'_>,
    x_f32: &[f32],
    m: usize,
    dst: &mut [f32],
    mode: i32,
    iters: usize,
) -> Result<u64, String> {
    let slab = get_or_upload_slab(view)?;
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_hip_matmul_f32_resident(
            slab.ptr,
            view.code_idx as i32,
            view.rows_n as i32,
            view.cols_k as i32,
            view.rot_in as i32,
            view.rot_out as i32,
            m as i32,
            x_f32.as_ptr(),
            dst.as_mut_ptr(),
            mode,
            iters as i32,
            &mut gpu_ns,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    Ok(gpu_ns)
}

/// Benchmarks device-resident A8 IU8 matmul (steady-state `hipEvent` ns/iter + output verification buffer).
pub fn fitq2_hip_matmul_a8_resident(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    mode: i32,
    iters: usize,
) -> Result<u64, String> {
    let slab = get_or_upload_slab(view)?;
    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let rc = unsafe {
        misfit_fitq2_hip_matmul_a8_resident(
            slab.ptr,
            view.code_idx as i32,
            view.rows_n as i32,
            view.cols_k as i32,
            view.words_per_tile as i32,
            view.centre_x2,
            view.unit,
            view.rot_out as i32,
            a8.m as i32,
            a8.a8_block as i32,
            a8.q8_linear.as_ptr(),
            a8.sx.as_ptr(),
            a8.sum_a.as_ptr(),
            dst.as_mut_ptr(),
            mode,
            iters as i32,
            &mut gpu_ns,
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    Ok(gpu_ns)
}

/// Runs FITQ 2.0 matmul over tile range `nt_begin..nt_end` using the auto GEMV/WMMA crossover.
pub fn fitq2_hip_matmul_range(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    dst: &mut [f32],
    y_stride: usize,
    nt_begin: usize,
    nt_end: usize,
) -> Result<(), String> {
    fitq2_hip_matmul_range_mode(view, a8, dst, y_stride, nt_begin, nt_end, 0)
}

/// Pre-uploads a FITQ 2.0 slab into the device cache, returning its approximate device bytes.
pub fn prewarm_fitq2_slab(view: &Fitq2View<'_>) -> Result<usize, String> {
    let arc = get_or_upload_slab(view)?;
    Ok(arc.bytes)
}

/// Runs a full device-resident batched FITQ 2.0 MoE layer (`up` -> `WHT-128` -> `svh` -> `clamped_relu2`
/// -> `suh` -> `WHT-128` -> `A8` -> `down` -> `WHT-128` -> `svh` -> deterministic weighted reduce).
///
/// Returns `Ok(false)` only when shapes/flags fall outside the fused kernel contract; propagates real
/// HIP errors explicitly as `Err(...)`.
#[allow(clippy::too_many_arguments)]
pub fn fitq2_hip_moe_layer<'a>(
    latent_in: &[f32],
    lat: usize,
    d_ff: usize,
    n_tok: usize,
    relu_clamp: f32,
    active: &[(Fitq2View<'a>, Fitq2View<'a>, &[(usize, f32)])],
    latent_out: &mut [f32],
) -> Result<bool, String> {
    if n_tok == 0 || active.is_empty() {
        return Ok(true);
    }
    if !lat.is_multiple_of(128) || !d_ff.is_multiple_of(128) {
        return Ok(false);
    }
    let n_act = active.len();
    let mut total_rows = 0usize;
    for (uv, dv, items) in active {
        if uv.rot_in != 128
            || uv.rot_out != 128
            || dv.rot_in != 128
            || dv.rot_out != 128
            || uv.flags != 0
            || dv.flags != 0
            || uv.cols_k != lat
            || uv.rows_n != d_ff
            || dv.cols_k != d_ff
            || dv.rows_n != lat
        {
            return Ok(false);
        }
        total_rows = total_rows.saturating_add(items.len());
    }
    if n_tok == 1 && n_act > 64 {
        return Ok(false);
    }
    if n_tok > 1 && total_rows > 65_536 {
        return Ok(false);
    }
    if latent_in.len() < n_tok * lat || latent_out.len() < n_tok * lat {
        return Err("fitq2_hip_moe_layer buffer length mismatch".to_string());
    }

    let pl = prof_level();
    let t0 = (pl > 0).then(Instant::now);
    let suh0 = active[0].0.suh_bits;
    let shared_up_suh = active.iter().all(|(uv, _, _)| uv.suh_bits == suh0);

    // Hold Arc handles alive across the entire GPU execution so eviction cannot drop active slabs.
    let mut handles: Vec<Arc<HipSlabHandle>> = Vec::with_capacity(n_act * 2);
    let mut raw_exps: Vec<MoeExpertRaw> = Vec::with_capacity(n_act);
    let mut row_off = 0usize;
    for (uv, dv, items) in active {
        let up_h = get_or_upload_slab(uv)?;
        let dn_h = get_or_upload_slab(dv)?;
        raw_exps.push(MoeExpertRaw {
            up_slab: up_h.ptr,
            dn_slab: dn_h.ptr,
            up_code_idx: uv.code_idx as i32,
            dn_code_idx: dv.code_idx as i32,
            up_words_per_tile: uv.words_per_tile as i32,
            dn_words_per_tile: dv.words_per_tile as i32,
            up_centre_x2: uv.centre_x2,
            dn_centre_x2: dv.centre_x2,
            up_unit: uv.unit,
            dn_unit: dv.unit,
            row_off: row_off as i32,
            m_rows: items.len() as i32,
            m1_wt: if n_tok == 1 && !items.is_empty() { items[0].1 } else { 0.0 },
        });
        handles.push(up_h);
        handles.push(dn_h);
        row_off += items.len();
    }

    let (tok_idx, tok_offs, tok_src, tok_wt) = if n_tok > 1 {
        let mut ti = Vec::with_capacity(total_rows);
        let mut per_tok: Vec<Vec<(i32, f32)>> = vec![Vec::new(); n_tok];
        let mut ro = 0usize;
        for (_, _, items) in active {
            for (j, &(tok, wt)) in items.iter().enumerate() {
                ti.push(tok as i32);
                per_tok[tok].push(((ro + j) as i32, wt));
            }
            ro += items.len();
        }
        let mut offs = Vec::with_capacity(n_tok + 1);
        let mut srcs = Vec::with_capacity(total_rows);
        let mut wts = Vec::with_capacity(total_rows);
        offs.push(0i32);
        for row in per_tok {
            for (sr, wt) in row {
                srcs.push(sr);
                wts.push(wt);
            }
            offs.push(srcs.len() as i32);
        }
        (ti, offs, srcs, wts)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    let mut gpu_ns = 0u64;
    let mut err_buf = [0 as c_char; 512];
    let gpu_ns_ptr = if pl >= 2 { &mut gpu_ns as *mut u64 } else { core::ptr::null_mut() };
    // SAFETY: `handles` keeps all device slabs alive; index/buffer sizes match contract.
    let use_a16 = HipFitq2Mode::from_env().use_a16();
    let rc = fitq2_hip_moe_layer_ffi(
        use_a16,
        latent_in,
        lat,
        d_ff,
        n_tok,
        relu_clamp,
        n_act,
        shared_up_suh,
        &raw_exps,
        total_rows,
        &tok_idx,
        &tok_offs,
        &tok_src,
        &tok_wt,
        latent_out,
        gpu_ns_ptr,
        &mut err_buf,
    );
    drop(handles);
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    if let Some(st) = t0 {
        let h2d = n_tok * lat * 4 + if n_tok > 1 { total_rows * 16 + (n_tok + 1) * 4 } else { n_act * 112 };
        let d2h = n_tok * lat * 4;
        if n_tok == 1 {
            PROF.fitq2_moe_m1_calls.fetch_add(1, Ordering::Relaxed);
        } else {
            PROF.fitq2_moe_batch_calls.fetch_add(1, Ordering::Relaxed);
        }
        PROF.h2d_bytes.fetch_add(h2d as u64, Ordering::Relaxed);
        PROF.d2h_bytes.fetch_add(d2h as u64, Ordering::Relaxed);
        PROF.wall_ns.fetch_add(st.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if pl >= 2 {
            PROF.gpu_ns.fetch_add(gpu_ns, Ordering::Relaxed);
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn fitq2_hip_moe_layer_ffi(
    use_a16: bool,
    latent_in: &[f32],
    lat: usize,
    d_ff: usize,
    n_tok: usize,
    relu_clamp: f32,
    n_act: usize,
    shared_up_suh: bool,
    raw_exps: &[MoeExpertRaw],
    total_rows: usize,
    tok_idx: &[i32],
    tok_offs: &[i32],
    tok_src: &[i32],
    tok_wt: &[f32],
    latent_out: &mut [f32],
    gpu_ns_ptr: *mut u64,
    err_buf: &mut [c_char; 512],
) -> i32 {
    unsafe {
        if use_a16 {
            misfit_fitq2_hip_moe_layer_a16(
                latent_in.as_ptr(), lat as i32, d_ff as i32, n_tok as i32, relu_clamp, n_act as i32,
                if shared_up_suh { 1 } else { 0 }, raw_exps.as_ptr(), total_rows as i32,
                if n_tok > 1 { tok_idx.as_ptr() } else { core::ptr::null() },
                if n_tok > 1 { tok_offs.as_ptr() } else { core::ptr::null() },
                if n_tok > 1 { tok_src.as_ptr() } else { core::ptr::null() },
                if n_tok > 1 { tok_wt.as_ptr() } else { core::ptr::null() },
                latent_out.as_mut_ptr(), gpu_ns_ptr, err_buf.as_mut_ptr(), err_buf.len() as i32,
            )
        } else {
            misfit_fitq2_hip_moe_layer(
                latent_in.as_ptr(), lat as i32, d_ff as i32, n_tok as i32, relu_clamp, n_act as i32,
                if shared_up_suh { 1 } else { 0 }, raw_exps.as_ptr(), total_rows as i32,
                if n_tok > 1 { tok_idx.as_ptr() } else { core::ptr::null() },
                if n_tok > 1 { tok_offs.as_ptr() } else { core::ptr::null() },
                if n_tok > 1 { tok_src.as_ptr() } else { core::ptr::null() },
                if n_tok > 1 { tok_wt.as_ptr() } else { core::ptr::null() },
                latent_out.as_mut_ptr(), gpu_ns_ptr, err_buf.as_mut_ptr(), err_buf.len() as i32,
            )
        }
    }
}

/// Explicit mode variant of `fitq2_hip_moe_layer` (used by parity tests comparing A8 and A16).
#[allow(clippy::too_many_arguments)]
pub fn fitq2_hip_moe_layer_with_mode<'a>(
    use_a16: bool,
    latent_in: &[f32],
    lat: usize,
    d_ff: usize,
    n_tok: usize,
    relu_clamp: f32,
    active: &[(Fitq2View<'a>, Fitq2View<'a>, &[(usize, f32)])],
    latent_out: &mut [f32],
) -> Result<bool, String> {
    if n_tok == 0 || active.is_empty() {
        return Ok(true);
    }
    let n_act = active.len();
    let mut total_rows = 0usize;
    for (_, _, items) in active {
        total_rows += items.len();
    }
    let suh0 = active[0].0.suh_bits;
    let shared_up_suh = active.iter().all(|(uv, _, _)| uv.suh_bits == suh0);
    let mut handles: Vec<Arc<HipSlabHandle>> = Vec::with_capacity(n_act * 2);
    let mut raw_exps: Vec<MoeExpertRaw> = Vec::with_capacity(n_act);
    let mut row_off = 0usize;
    for (uv, dv, items) in active {
        let up_h = get_or_upload_slab(uv)?;
        let dn_h = get_or_upload_slab(dv)?;
        raw_exps.push(MoeExpertRaw {
            up_slab: up_h.ptr, dn_slab: dn_h.ptr,
            up_code_idx: uv.code_idx as i32, dn_code_idx: dv.code_idx as i32,
            up_words_per_tile: uv.words_per_tile as i32, dn_words_per_tile: dv.words_per_tile as i32,
            up_centre_x2: uv.centre_x2, dn_centre_x2: dv.centre_x2,
            up_unit: uv.unit, dn_unit: dv.unit,
            row_off: row_off as i32, m_rows: items.len() as i32,
            m1_wt: if n_tok == 1 && !items.is_empty() { items[0].1 } else { 0.0 },
        });
        handles.push(up_h); handles.push(dn_h);
        row_off += items.len();
    }
    let (tok_idx, tok_offs, tok_src, tok_wt) = if n_tok > 1 {
        let mut ti = Vec::with_capacity(total_rows);
        let mut per_tok: Vec<Vec<(i32, f32)>> = vec![Vec::new(); n_tok];
        let mut ro = 0usize;
        for (_, _, items) in active {
            for (j, &(tok, wt)) in items.iter().enumerate() {
                ti.push(tok as i32);
                per_tok[tok].push(((ro + j) as i32, wt));
            }
            ro += items.len();
        }
        let mut offs = Vec::with_capacity(n_tok + 1);
        let mut srcs = Vec::with_capacity(total_rows);
        let mut wts = Vec::with_capacity(total_rows);
        offs.push(0i32);
        for row in per_tok {
            for (sr, wt) in row { srcs.push(sr); wts.push(wt); }
            offs.push(srcs.len() as i32);
        }
        (ti, offs, srcs, wts)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };
    let mut err_buf = [0 as c_char; 512];
    let rc = fitq2_hip_moe_layer_ffi(
        use_a16, latent_in, lat, d_ff, n_tok, relu_clamp, n_act, shared_up_suh,
        &raw_exps, total_rows, &tok_idx, &tok_offs, &tok_src, &tok_wt,
        latent_out, core::ptr::null_mut(), &mut err_buf,
    );
    drop(handles);
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    Ok(true)
}

/// Exact integer `u8 * s8 -> s32` raw MAC on HIP (`use_wmma = false` for Wave32 `sudot4` GEMV,
/// `true` for Wave32 `wmma_iu8`).
pub fn fitq2_hip_raw_mac_s32(
    view: &Fitq2View<'_>,
    a8: &Fitq2A8,
    out_s32: &mut [i32],
    use_wmma: bool,
) -> Result<(), String> {
    let slab = get_or_upload_slab(view)?;
    let mut err_buf = [0 as c_char; 512];
    // SAFETY: slab Arc keeps device memory alive; slice lengths match matrix dimensions.
    let rc = unsafe {
        misfit_fitq2_hip_raw_mac_s32(
            slab.ptr,
            view.code_idx as i32,
            view.rows_n as i32,
            view.cols_k as i32,
            view.words_per_tile as i32,
            a8.m as i32,
            a8.q8_linear.as_ptr(),
            out_s32.as_mut_ptr(),
            if use_wmma { 1 } else { 0 },
            err_buf.as_mut_ptr(),
            err_buf.len() as i32,
        )
    };
    if rc != 0 {
        return Err(err_str(&err_buf));
    }
    Ok(())
}

// ============================================================================
// GPU-resident single-stream HIP M=1 decode graph (Qwen3.5 / Qwen3.8 / LFM3)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipFitq2MatDesc {
    pub slab_handle: *mut c_void,
    pub code_idx: i32,
    pub rows_n: i32,
    pub cols_k: i32,
    pub words_per_tile: i32,
    pub centre_x2: i32,
    pub unit: f32,
    pub rot_in: i32,
    pub rot_out: i32,
}

impl Default for HipFitq2MatDesc {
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
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipQwenLayerDesc {
    pub is_attn: i32,
    pub is_short_conv: i32,
    pub gated: i32,
    pub sliding: i32,
    pub attn_norm_ptr: *const f32,
    pub post_attn_norm_ptr: *const f32,
    pub ffn_norm_ptr: *const f32,
    pub post_ffn_norm_ptr: *const f32,
    pub attn_qkv: HipFitq2MatDesc,
    pub attn_gate: HipFitq2MatDesc,
    pub ssm_out: HipFitq2MatDesc,
    pub conv_taps_ptr: *const f32,
    pub dt_bias_ptr: *const f32,
    pub a_ptr: *const f32,
    pub beta_w_ptr: *const f32,
    pub alpha_w_ptr: *const f32,
    pub norm_w_ptr: *const f32,
    pub attn_q: HipFitq2MatDesc,
    pub attn_k: HipFitq2MatDesc,
    pub attn_v: HipFitq2MatDesc,
    pub attn_out: HipFitq2MatDesc,
    pub q_norm_ptr: *const f32,
    pub k_norm_ptr: *const f32,
    pub head_gate_w_ptr: *const f32,
    pub ffn_gate: HipFitq2MatDesc,
    pub ffn_up: HipFitq2MatDesc,
    pub ffn_down: HipFitq2MatDesc,
}

impl Default for HipQwenLayerDesc {
    fn default() -> Self {
        Self {
            is_attn: 0,
            is_short_conv: 0,
            gated: 0,
            sliding: 0,
            attn_norm_ptr: std::ptr::null(),
            post_attn_norm_ptr: std::ptr::null(),
            ffn_norm_ptr: std::ptr::null(),
            post_ffn_norm_ptr: std::ptr::null(),
            attn_qkv: HipFitq2MatDesc::default(),
            attn_gate: HipFitq2MatDesc::default(),
            ssm_out: HipFitq2MatDesc::default(),
            conv_taps_ptr: std::ptr::null(),
            dt_bias_ptr: std::ptr::null(),
            a_ptr: std::ptr::null(),
            beta_w_ptr: std::ptr::null(),
            alpha_w_ptr: std::ptr::null(),
            norm_w_ptr: std::ptr::null(),
            attn_q: HipFitq2MatDesc::default(),
            attn_k: HipFitq2MatDesc::default(),
            attn_v: HipFitq2MatDesc::default(),
            attn_out: HipFitq2MatDesc::default(),
            q_norm_ptr: std::ptr::null(),
            k_norm_ptr: std::ptr::null(),
            head_gate_w_ptr: std::ptr::null(),
            ffn_gate: HipFitq2MatDesc::default(),
            ffn_up: HipFitq2MatDesc::default(),
            ffn_down: HipFitq2MatDesc::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipQwenConfig {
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
    pub short_conv: i32,
    pub sliding_window: i32,
    pub n_rot_swa: i32,
    pub out_norm_ptr: *const f32,
    pub lm_head: HipFitq2MatDesc,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipRabitqHeadDesc {
    pub rows: i32,
    pub dm: i32,
    pub rank: i32,
    pub exact_mode: i32,
    pub z_thresh: f32,
    pub u: *const f32,
    pub p_q8: *const u8,
    pub e_pq: *const f32,
    pub rot_s1: *const u32,
    pub rot_s2: *const u32,
    pub rot_perm: *const u32,
    pub code1: *const u8,
    pub popcnt1: *const u16,
    pub scale1: *const f32,
    pub sigma1: *const f32,
    pub norm_perp: *const f32,
}

unsafe extern "C" {
    fn misfit_qwen_hip_create(
        cfg: *const HipQwenConfig,
        layers: *const HipQwenLayerDesc,
        out_graph: *mut *mut c_void,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_qwen_hip_destroy(graph: *mut c_void);
    fn misfit_qwen_hip_clear_state(graph: *mut c_void);
    fn misfit_qwen_hip_sync_rec_to_gpu(
        graph: *mut c_void,
        l: i32,
        conv: *const f32,
        conv_len: usize,
        ssm: *const u16,
        ssm_len: usize,
    );
    fn misfit_qwen_hip_sync_rec_to_cpu(
        graph: *mut c_void,
        l: i32,
        conv: *mut f32,
        conv_len: usize,
        ssm: *mut u16,
        ssm_len: usize,
    );
    fn misfit_qwen_hip_sync_kv_bulk_to_gpu(
        graph: *mut c_void,
        l: i32,
        kvh: i32,
        npos: i32,
        k_f16: *const u16,
        v_f16: *const u16,
    );
    fn misfit_qwen_hip_sync_kv_bulk_to_cpu(
        graph: *mut c_void,
        l: i32,
        kvh: i32,
        npos: i32,
        k_f16: *mut u16,
        v_f16: *mut u16,
    );
    fn misfit_qwen_hip_step(
        graph: *mut c_void,
        x_in: *const f32,
        pos: i32,
        cs: *const f32,
        sn: *const f32,
        cs_swa: *const f32,
        sn_swa: *const f32,
        logits_out: *mut f32,
        want_logits: i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_qwen_hip_set_rabitq(
        graph: *mut c_void,
        desc: *const HipRabitqHeadDesc,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
    fn misfit_qwen_hip_step_argmax(
        graph: *mut c_void,
        x_in: *const f32,
        pos: i32,
        cs: *const f32,
        sn: *const f32,
        cs_swa: *const f32,
        sn_swa: *const f32,
        out_tok: *mut i32,
        err_buf: *mut c_char,
        err_cap: i32,
    ) -> i32;
}

/// Opaque pinned handle keeping a cached HIP slab alive for the lifetime of `HipQwenGraph`.
pub struct PinnedHipSlab(#[allow(dead_code)] Arc<HipSlabHandle>);

/// Uploads (or reuses cached) HIP slab for `view`, returning its C descriptor and pinned handle.
pub fn prepare_qwen_mat_desc(view: &Fitq2View<'_>) -> Result<(HipFitq2MatDesc, PinnedHipSlab), String> {
    let slab = get_or_upload_slab(view)?;
    let desc = HipFitq2MatDesc {
        slab_handle: slab.ptr,
        code_idx: view.code_idx as i32,
        rows_n: view.rows_n as i32,
        cols_k: view.cols_k as i32,
        words_per_tile: view.words_per_tile as i32,
        centre_x2: view.centre_x2,
        unit: view.unit,
        rot_in: view.rot_in as i32,
        rot_out: view.rot_out as i32,
    };
    Ok((desc, PinnedHipSlab(slab)))
}

pub struct HipQwenGraph {
    raw: *mut c_void,
    _pinned_slabs: Vec<PinnedHipSlab>,
}

// SAFETY: HipQwenGraph is owned by a single Model instance and synchronized on its dedicated HIP stream.
unsafe impl Send for HipQwenGraph {}

impl Drop for HipQwenGraph {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: raw was created by misfit_qwen_hip_create and destroyed once before pinned slabs drop.
            unsafe { misfit_qwen_hip_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

impl HipQwenGraph {
    pub fn create(
        cfg: &HipQwenConfig,
        layers: &[HipQwenLayerDesc],
        pinned_slabs: Vec<PinnedHipSlab>,
    ) -> Result<Self, String> {
        let _ = device_info()?;
        let mut raw: *mut c_void = std::ptr::null_mut();
        let mut err = [0 as c_char; 256];
        let rc = unsafe {
            misfit_qwen_hip_create(
                cfg,
                layers.as_ptr(),
                &mut raw,
                err.as_mut_ptr(),
                err.len() as i32,
            )
        };
        if rc != 0 || raw.is_null() {
            return Err(err_str(&err));
        }
        Ok(Self { raw, _pinned_slabs: pinned_slabs })
    }

    pub fn clear_state(&mut self) {
        unsafe { misfit_qwen_hip_clear_state(self.raw) };
    }

    pub fn sync_rec_to_gpu(&mut self, l: usize, conv: &[f32], ssm: &[u16]) {
        unsafe {
            misfit_qwen_hip_sync_rec_to_gpu(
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
            misfit_qwen_hip_sync_rec_to_cpu(
                self.raw,
                l as i32,
                conv.as_mut_ptr(),
                conv.len(),
                ssm.as_mut_ptr(),
                ssm.len(),
            );
        }
    }

    pub fn sync_kv_bulk_to_gpu(&mut self, l: usize, kvh: usize, npos: usize, k_f16: &[u16], v_f16: &[u16]) {
        unsafe {
            misfit_qwen_hip_sync_kv_bulk_to_gpu(
                self.raw,
                l as i32,
                kvh as i32,
                npos as i32,
                k_f16.as_ptr(),
                v_f16.as_ptr(),
            );
        }
    }

    pub fn sync_kv_bulk_to_cpu(&self, l: usize, kvh: usize, npos: usize, k_f16: &mut [u16], v_f16: &mut [u16]) {
        unsafe {
            misfit_qwen_hip_sync_kv_bulk_to_cpu(
                self.raw,
                l as i32,
                kvh as i32,
                npos as i32,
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
        logits: Option<&mut [f32]>,
    ) -> Result<(), String> {
        let (logits_ptr, want) = match logits {
            Some(buf) => (buf.as_mut_ptr(), 1),
            None => (std::ptr::null_mut(), 0),
        };
        let mut err = [0 as c_char; 256];
        let rc = unsafe {
            misfit_qwen_hip_step(
                self.raw,
                x_in.as_ptr(),
                pos as i32,
                if cs.is_empty() { std::ptr::null() } else { cs.as_ptr() },
                if sn.is_empty() { std::ptr::null() } else { sn.as_ptr() },
                if cs_swa.is_empty() { std::ptr::null() } else { cs_swa.as_ptr() },
                if sn_swa.is_empty() { std::ptr::null() } else { sn_swa.as_ptr() },
                logits_ptr,
                want,
                err.as_mut_ptr(),
                err.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err));
        }
        Ok(())
    }

    pub fn set_rabitq(&mut self, desc: &HipRabitqHeadDesc) -> Result<(), String> {
        let mut err = [0 as c_char; 256];
        let rc = unsafe {
            misfit_qwen_hip_set_rabitq(
                self.raw,
                desc,
                err.as_mut_ptr(),
                err.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err));
        }
        Ok(())
    }

    pub fn step_argmax(
        &mut self,
        x_in: &[f32],
        pos: u32,
        cs: &[f32],
        sn: &[f32],
        cs_swa: &[f32],
        sn_swa: &[f32],
    ) -> Result<u32, String> {
        let mut out_tok = 0i32;
        let mut err = [0 as c_char; 256];
        let rc = unsafe {
            misfit_qwen_hip_step_argmax(
                self.raw,
                x_in.as_ptr(),
                pos as i32,
                if cs.is_empty() { std::ptr::null() } else { cs.as_ptr() },
                if sn.is_empty() { std::ptr::null() } else { sn.as_ptr() },
                if cs_swa.is_empty() { std::ptr::null() } else { cs_swa.as_ptr() },
                if sn_swa.is_empty() { std::ptr::null() } else { sn_swa.as_ptr() },
                &mut out_tok,
                err.as_mut_ptr(),
                err.len() as i32,
            )
        };
        if rc != 0 {
            return Err(err_str(&err));
        }
        Ok(out_tok as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitq2::{CODE_FQ2, CODE_FQ3P5, build_test_slab, fitq2_matmul_range_scalar};

    #[test]
    fn hip_concurrent_threads_and_reload_fingerprint() {
        let _tg = test_lock();
        clear_weight_cache();
        let (n, k) = (128usize, 256usize);
        let slab = Arc::new(build_test_slab(CODE_FQ3P5, n, k, 128, 128, 0x1111_2222, true));
        let x: Arc<Vec<f32>> = Arc::new((0..4 * k).map(|i| (((i * 29 + 3) % 97) as f32 / 48.0) - 1.0).collect());
        let view0 = Fitq2View::parse(&slab).unwrap();
        let mut a8_0 = Fitq2A8::default();
        a8_0.prepare_from_f32(&x, k, 4, k, view0.rot_in, view0.suh_bits, false);
        let mut y_ref = vec![0.0f32; 4 * n];
        fitq2_matmul_range_scalar(&view0, &a8_0, &mut y_ref, n, 0, n / 16);
        let y_ref = Arc::new(y_ref);

        let mut handles = Vec::new();
        for tid in 0..8usize {
            let s = Arc::clone(&slab);
            let xv = Arc::clone(&x);
            let yr = Arc::clone(&y_ref);
            handles.push(std::thread::spawn(move || {
                let v = Fitq2View::parse(&s).unwrap();
                let mut a8 = Fitq2A8::default();
                a8.prepare_from_f32(&xv, k, 4, k, v.rot_in, v.suh_bits, false);
                let mut y = vec![0.0f32; 4 * n];
                for _ in 0..4 {
                    fitq2_hip_matmul_range(&v, &a8, &mut y, n, 0, n / 16).expect("concurrent hip matmul");
                    let d = y.iter().zip(yr.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(d < 1e-3, "thread {tid} mismatch d={d}");
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // Reuse the exact same host buffer address with mutated weight slab bytes -> fingerprint must force re-upload.
        let mut buf = build_test_slab(CODE_FQ2, n, k, 128, 128, 0xAAAA_BBBB, false);
        let alt = build_test_slab(CODE_FQ2, n, k, 128, 128, 0xCCCC_DDDD, false);
        let mut a8_1 = Fitq2A8::default();
        {
            let v1 = Fitq2View::parse(&buf).unwrap();
            a8_1.prepare_from_f32(&x, k, 1, k, v1.rot_in, v1.suh_bits, false);
            let mut y1 = vec![0.0f32; n];
            fitq2_hip_matmul_range(&v1, &a8_1, &mut y1, n, 0, n / 16).unwrap();
        }
        buf.copy_from_slice(&alt);
        let v2 = Fitq2View::parse(&buf).unwrap();
        a8_1.prepare_from_f32(&x, k, 1, k, v2.rot_in, v2.suh_bits, false);
        let mut y2_hip = vec![0.0f32; n];
        let mut y2_sc = vec![0.0f32; n];
        fitq2_hip_matmul_range(&v2, &a8_1, &mut y2_hip, n, 0, n / 16).unwrap();
        fitq2_matmul_range_scalar(&v2, &a8_1, &mut y2_sc, n, 0, n / 16);
        let d_mut = y2_hip.iter().zip(&y2_sc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d_mut < 1e-3, "mutated slab at reused address returned stale GPU weights: d={d_mut}");

        clear_weight_cache();
        assert_eq!(cached_slab_count(), 0);
        assert_eq!(cached_slab_bytes(), 0);
    }

    #[test]
    fn hip_cache_eviction_respects_limit() {
        let _tg = test_lock();
        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                set_cache_limit_bytes_for_test(0);
                clear_weight_cache();
            }
        }
        let _rg = ResetGuard;
        clear_weight_cache();
        let (n, k) = (128usize, 256usize);
        let s1 = build_test_slab(CODE_FQ2, n, k, 128, 128, 0x101, false);
        let s2 = build_test_slab(CODE_FQ2, n, k, 128, 128, 0x202, false);
        let s3 = build_test_slab(CODE_FQ2, n, k, 128, 128, 0x303, false);
        let v1 = Fitq2View::parse(&s1).unwrap();
        let v2 = Fitq2View::parse(&s2).unwrap();
        let v3 = Fitq2View::parse(&s3).unwrap();
        let one_bytes = slab_byte_size(&v1);
        set_cache_limit_bytes_for_test(one_bytes * 2);

        let _ = get_or_upload_slab(&v1).unwrap();
        let _ = get_or_upload_slab(&v2).unwrap();
        assert_eq!(cached_slab_count(), 2);
        let _ = get_or_upload_slab(&v3).unwrap();
        assert_eq!(cached_slab_count(), 2);
        assert!(cached_slab_bytes() <= one_bytes * 2);

        set_cache_limit_bytes_for_test(one_bytes / 2);
        let err = get_or_upload_slab(&v1).err().expect("oversized slab must fail cleanly");
        assert!(err.contains("exceeds configured cache limit"), "unexpected err: {err}");

        set_cache_limit_bytes_for_test(0);
        clear_weight_cache();
    }

    fn f32_to_f16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x7F_FFFF;
        if exp == 255 {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let e = exp - 127 + 15;
        if e >= 31 {
            return sign | 0x7C00;
        }
        if e <= 0 {
            if e < -10 { return sign; }
            let m = mant | 0x80_0000;
            return sign | (m >> (14 - e)) as u16;
        }
        sign | ((e as u16) << 10) | ((mant + 0x1000) >> 13) as u16
    }

    fn make_q8_0_raw(rows_n: usize, cols_k: usize, seed: u64) -> Vec<u8> {
        let nb = cols_k / 32;
        let mut out = vec![0u8; rows_n * nb * 34];
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        let mut next = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        for r in 0..rows_n {
            for b in 0..nb {
                let off = (r * nb + b) * 34;
                let d = 0.005 + ((next() % 100) as f32) * 0.0002;
                out[off..off + 2].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
                for j in 0..32 {
                    out[off + 2 + j] = (((next() % 251) as i32) - 125) as i8 as u8;
                }
            }
        }
        out
    }

    fn make_q6_k_raw(rows_n: usize, cols_k: usize, seed: u64) -> Vec<u8> {
        let nb = cols_k / 256;
        let mut out = vec![0u8; rows_n * nb * 210];
        let mut s = seed ^ 0x517C_C1B7_2722_0A95;
        let mut next = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        for r in 0..rows_n {
            for b in 0..nb {
                let off = (r * nb + b) * 210;
                for j in 0..192 {
                    out[off + j] = (next() & 0xFF) as u8;
                }
                for j in 0..16 {
                    out[off + 192 + j] = (((next() % 63) as i32) - 31) as i8 as u8;
                }
                let d = 0.001 + ((next() % 50) as f32) * 0.0001;
                out[off + 208..off + 210].copy_from_slice(&f32_to_f16_bits(d).to_le_bytes());
            }
        }
        out
    }

    fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-30)
    }

    #[test]
    fn hip_q6k_and_q8_0_parity() {
        let _tg = test_lock();
        clear_weight_cache();
        for &(rows_n, cols_k) in &[(256usize, 512usize), (768usize, 4096usize)] {
            let q8_raw = make_q8_0_raw(rows_n, cols_k, 0x1234 + rows_n as u64);
            let q6_raw = make_q6_k_raw(rows_n, cols_k, 0x5678 + rows_n as u64);
            let mut w8 = vec![0.0f32; rows_n * cols_k];
            let mut w6 = vec![0.0f32; rows_n * cols_k];
            assert!(crate::dequant::dequantize(8, &q8_raw, &mut w8));
            assert!(crate::dequant::dequantize(14, &q6_raw, &mut w6));

            let ms: &[usize] = if cols_k == 512 {
                &[1, 2, 4, 5, 8, 9, 17, 33, 65, 130]
            } else {
                &[1, 4, 17, 65, 130]
            };
            for &m in ms {
                let x: Vec<f32> = (0..m * cols_k)
                    .map(|i| (((i * 29 + 7) % 1009) as f32 / 504.0) - 1.0)
                    .collect();
                let mut ref8 = vec![0.0f32; m * rows_n];
                let mut ref6 = vec![0.0f32; m * rows_n];
                for mi in 0..m {
                    for r in 0..rows_n {
                        let (mut s8, mut s6) = (0.0f64, 0.0f64);
                        for c in 0..cols_k {
                            let xv = x[mi * cols_k + c] as f64;
                            s8 += w8[r * cols_k + c] as f64 * xv;
                            s6 += w6[r * cols_k + c] as f64 * xv;
                        }
                        ref8[mi * rows_n + r] = s8 as f32;
                        ref6[mi * rows_n + r] = s6 as f32;
                    }
                }
                let mut y8 = vec![0.0f32; m * rows_n];
                let mut y6 = vec![0.0f32; m * rows_n];
                let mut jobs: Vec<(u32, &[u8], usize, &mut [f32])> = vec![
                    (8, &q8_raw, rows_n, &mut y8),
                    (14, &q6_raw, rows_n, &mut y6),
                ];
                hip_dense_mm_group(&x, m, cols_k, &mut jobs).expect("hip_dense_mm_group");
                let cs8 = cosine_f32(&y8, &ref8);
                let cs6 = cosine_f32(&y6, &ref6);
                let err8 = y8.iter().zip(&ref8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let err6 = y6.iter().zip(&ref6).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(cs8 > 0.9999 && (m <= 8 && err8 < 2e-3 || m >= 9 && cs8 > 0.9999),
                    "Q8_0 {rows_n}x{cols_k} m={m}: cs={cs8} err={err8}");
                assert!(cs6 > 0.9999 && (m <= 8 && err6 < 2e-3 || m >= 9 && cs6 > 0.9999),
                    "Q6_K {rows_n}x{cols_k} m={m}: cs={cs6} err={err6}");
            }
        }
        clear_weight_cache();
    }

    #[test]
    fn hip_dense_ffn_relu2_and_wmma64_parity() {
        let _tg = test_lock();
        clear_weight_cache();

        // 1) Narrow-N m=1 (split-K KG=4) and batched mixed Q6_K + Q8_0 m=1 parity
        let cols_k = 3072usize;
        let shapes: &[(u32, usize, u64)] = &[
            (14, 768, 0x101),
            (14, 1536, 0x102),
            (14, 3072, 0x103),
            (14, 4096, 0x104),
            (8, 24, 0x201),
            (8, 72, 0x202),
            (8, 128, 0x203),
            (8, 512, 0x204),
        ];
        let mut raws: Vec<(u32, usize, Vec<u8>, Vec<f32>)> = Vec::new();
        for &(ty, rn, seed) in shapes {
            let raw = if ty == 8 { make_q8_0_raw(rn, cols_k, seed) } else { make_q6_k_raw(rn, cols_k, seed) };
            let mut wf = vec![0.0f32; rn * cols_k];
            assert!(crate::dequant::dequantize(ty, &raw, &mut wf));
            raws.push((ty, rn, raw, wf));
        }
        let x1: Vec<f32> = (0..cols_k).map(|i| (((i * 37 + 11) % 997) as f32 / 498.0) - 1.0).collect();
        // Individual narrow-N checks
        for &(ty, rn, ref raw, ref wf) in &raws {
            if rn <= 768 {
                let mut ref_y = vec![0.0f32; rn];
                for r in 0..rn {
                    let mut s = 0.0f64;
                    for c in 0..cols_k { s += wf[r * cols_k + c] as f64 * x1[c] as f64; }
                    ref_y[r] = s as f32;
                }
                let mut got_y = vec![0.0f32; rn];
                let mut jobs: Vec<(u32, &[u8], usize, &mut [f32])> = vec![(ty, raw, rn, &mut got_y)];
                hip_dense_mm_group(&x1, 1, cols_k, &mut jobs).expect("narrow m=1");
                let cs = cosine_f32(&got_y, &ref_y);
                let err = got_y.iter().zip(&ref_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(cs > 0.99999 && err < 2e-3, "narrow ty={ty} rn={rn}: cs={cs} err={err}");
            }
        }
        // Mixed 4x Q6_K + 2x Q8_0 single-call batch m=1 (exercises batched kernels + KG=4 Q8 batch)
        let batch_idx = [0usize, 1, 2, 3, 4, 5];
        let mut outs: Vec<Vec<f32>> = batch_idx.iter().map(|&i| vec![0.0f32; raws[i].1]).collect();
        {
            let mut jobs: Vec<(u32, &[u8], usize, &mut [f32])> = batch_idx
                .iter()
                .zip(outs.iter_mut())
                .map(|(&i, y)| (raws[i].0, raws[i].2.as_slice(), raws[i].1, y.as_mut_slice()))
                .collect();
            hip_dense_mm_group(&x1, 1, cols_k, &mut jobs).expect("batched m=1");
        }
        for (slot, &i) in batch_idx.iter().enumerate() {
            let (ty, rn, _, ref wf) = raws[i];
            let mut ref_y = vec![0.0f32; rn];
            for r in 0..rn {
                let mut s = 0.0f64;
                for c in 0..cols_k { s += wf[r * cols_k + c] as f64 * x1[c] as f64; }
                ref_y[r] = s as f32;
            }
            let cs = cosine_f32(&outs[slot], &ref_y);
            let err = outs[slot].iter().zip(&ref_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cs > 0.99999 && err < 2e-3, "batch slot={slot} ty={ty} rn={rn}: cs={cs} err={err}");
        }

        // 2) Device-resident fused FFN ReLU^2 across M = 1, 4, 17, 65
        let (k, h, n_out) = (512usize, 512usize, 512usize);
        let relu_clamp = 20.0f32;
        let up_raw = make_q6_k_raw(h, k, 0x333);
        let dn_raw = make_q6_k_raw(n_out, h, 0x444);
        let mut up_f = vec![0.0f32; h * k];
        let mut dn_f = vec![0.0f32; n_out * h];
        assert!(crate::dequant::dequantize(14, &up_raw, &mut up_f));
        assert!(crate::dequant::dequantize(14, &dn_raw, &mut dn_f));
        for &m in &[1usize, 4, 17, 65] {
            let x: Vec<f32> = (0..m * k).map(|i| (((i * 23 + 5) % 1013) as f32 / 506.0) - 1.0).collect();
            let mut mid_ref = vec![0.0f32; m * h];
            for mi in 0..m {
                for r in 0..h {
                    let mut s = 0.0f64;
                    for c in 0..k { s += up_f[r * k + c] as f64 * x[mi * k + c] as f64; }
                    let v = s as f32;
                    mid_ref[mi * h + r] = if v <= 0.0 {
                        0.0
                    } else {
                        let t = relu_clamp * (v / relu_clamp).tanh();
                        t * t
                    };
                }
            }
            let mut y_ref = vec![0.0f32; m * n_out];
            for mi in 0..m {
                for r in 0..n_out {
                    let mut s = 0.0f64;
                    for c in 0..h { s += dn_f[r * h + c] as f64 * mid_ref[mi * h + c] as f64; }
                    y_ref[mi * n_out + r] = s as f32;
                }
            }
            let mut y_got = vec![0.0f32; m * n_out];
            hip_dense_ffn_relu2(&x, m, k, 14, &up_raw, h, 14, &dn_raw, n_out, relu_clamp, &mut y_got)
                .expect("hip_dense_ffn_relu2");
            let cs = cosine_f32(&y_got, &y_ref);
            assert!(cs > 0.9998, "ffn_relu2 m={m}: cs={cs}");
        }
        clear_weight_cache();
    }

    fn mqa_cpu_ref(
        k: &[i8],
        v: &[i8],
        ks: &[f32],
        vs: &[f32],
        ik: &[i8],
        iks: &[f32],
        q: &[f32],
        qi8: &[i8],
        qwt: &[f32],
        pos0: usize,
        n: usize,
        nh: usize,
        kv_start: usize,
        top_k: usize,
        attn_scale: f32,
    ) -> Vec<f32> {
        let hd = 256usize;
        let idim = 128usize;
        let inh = 4usize;
        let mut out = vec![0.0f32; n * nh * hd];
        for t in 0..n {
            let max_p = pos0 + t + 1;
            let avail = max_p.saturating_sub(kv_start);
            let sel: Vec<usize> = if avail <= top_k {
                (kv_start..max_p).collect()
            } else {
                let mut scores: Vec<(f32, usize)> = Vec::with_capacity(avail);
                for j in kv_start..max_p {
                    let mut sc = 0.0f32;
                    let ksc = iks[j];
                    for hi in 0..inh {
                        let mut dot = 0i32;
                        for d in 0..idim {
                            dot += ik[j * idim + d] as i32 * qi8[(t * inh + hi) * idim + d] as i32;
                        }
                        if dot > 0 {
                            sc += (dot as f32 * qwt[t * inh + hi]) * ksc;
                        }
                    }
                    scores.push((sc, j));
                }
                let cmp = |a: &(f32, usize), b: &(f32, usize)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
                scores.select_nth_unstable_by(top_k - 1, cmp);
                let mut ids: Vec<usize> = scores[..top_k].iter().map(|&(_, p)| p).collect();
                ids.sort_unstable();
                ids
            };
            for h in 0..nh {
                let qp = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let mut logits = Vec::with_capacity(sel.len());
                let mut m_max = f32::NEG_INFINITY;
                for &p in &sel {
                    let mut dot = 0.0f32;
                    let ksc = ks[p] * attn_scale;
                    for d in 0..hd {
                        dot += qp[d] * (k[p * hd + d] as f32 * ksc);
                    }
                    logits.push(dot);
                    if dot > m_max { m_max = dot; }
                }
                let mut l_sum = 0.0f32;
                let mut acc = [0.0f32; 256];
                for (&p, &lg) in sel.iter().zip(logits.iter()) {
                    let w = (lg - m_max).exp();
                    l_sum += w;
                    let vsc = vs[p];
                    for d in 0..hd {
                        acc[d] += w * (v[p * hd + d] as f32 * vsc);
                    }
                }
                let inv = if l_sum > 0.0 { 1.0 / l_sum } else { 0.0 };
                let dst = &mut out[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                for d in 0..hd { dst[d] = acc[d] * inv; }
            }
        }
        out
    }

    #[test]
    fn hip_mqa_indexer_and_attn_parity() {
        let _tg = test_lock();
        clear_weight_cache();
        let cap = 4096usize;
        let hd = 256usize;
        let idim = 128usize;
        let inh = 4usize;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();

        let mut s = 0xDEAD_BEEF_1234_5678u64;
        let mut next = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let mut k = vec![0i8; cap * hd];
        let mut v = vec![0i8; cap * hd];
        let mut ks = vec![0.0f32; cap];
        let mut vs = vec![0.0f32; cap];
        let mut ik = vec![0i8; cap * idim];
        let mut iks = vec![0.0f32; cap];
        for p in 0..cap {
            ks[p] = 0.01 + ((next() % 100) as f32) * 0.0005;
            vs[p] = 0.01 + ((next() % 100) as f32) * 0.0005;
            iks[p] = 0.01 + ((next() % 100) as f32) * 0.0003;
            for d in 0..hd {
                k[p * hd + d] = (((next() % 251) as i32) - 125) as i8;
                v[p * hd + d] = (((next() % 251) as i32) - 125) as i8;
            }
            for d in 0..idim {
                ik[p * idim + d] = (((next() % 251) as i32) - 125) as i8;
            }
        }
        // Plant exact equal-score ties across blocks to verify chronological tie-breaking.
        let tie_ik: Vec<i8> = (0..idim).map(|d| ((d % 17) as i8) - 8).collect();
        for &p in &[10usize, 11, 200, 201, 202, 500, 1000, 1500, 2000, 2040, 2045] {
            ik[p * idim..(p + 1) * idim].copy_from_slice(&tie_ik);
            iks[p] = 0.05;
        }

        let cache = HipMqaCache::new(cap).expect("HipMqaCache::new");
        let mut synced = 0usize;

        // 1) Dense causal checks (nh=16 and nh=8, kv_start=0 and 37, n=1,4,17,64, pos0=0,127,512)
        for &(nh, kv_start, pos0, n, force_resync) in &[
            (16usize, 0usize, 0usize, 1usize, false),
            (16, 0, 127, 4, false),
            (16, 0, 512, 17, false),
            (16, 37, 512, 64, false),
            (8, 0, 127, 1, false),
            (8, 37, 512, 17, true), // exercises sync_lo=0 full resync
        ] {
            let max_pos = pos0 + n;
            let q: Vec<f32> = (0..n * nh * hd).map(|i| (((i * 31 + pos0 + 7) % 997) as f32 / 498.0) - 1.0).collect();
            let sync_lo = if force_resync { 0 } else { synced.min(pos0) };
            let mut got = vec![0.0f32; n * nh * hd];
            hip_mqa_forward(
                &cache, &k, &v, &ks, &vs, &ik, &iks, sync_lo, max_pos,
                &q, &[], &[], pos0, n, nh, kv_start, 2048, attn_scale, &mut got,
            ).expect("hip_mqa_forward dense");
            synced = synced.max(max_pos);
            let ref_y = mqa_cpu_ref(&k, &v, &ks, &vs, &ik, &iks, &q, &[], &[], pos0, n, nh, kv_start, 2048, attn_scale);
            let cs = cosine_f32(&got, &ref_y);
            let err = got.iter().zip(&ref_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cs > 0.999999 && err < 1e-4, "dense nh={nh} kvs={kv_start} pos0={pos0} n={n}: cs={cs} err={err}");
        }

        // 2) Sparse Lightning Indexer checks (top_k=64 and top_k=2048, small n<4 & WMMA n>=4, splits>1 & splits=1)
        for &(top_k, pos0, n, nh, sync_zero) in &[
            (64usize, 2048usize, 1usize, 16usize, true), // bulk >2048 sync + small indexer + ties
            (64, 2048, 2, 16, false),
            (64, 2048, 4, 16, false),                    // WMMA indexer + splits>1
            (64, 2500, 17, 16, false),                   // WMMA indexer + splits=1
            (2048, 2048, 1, 16, false),                  // full top_k=2048 + small + splits=32
            (2048, 2048, 4, 8, false),                   // full top_k=2048 + WMMA + nh=8
            (2048, 2500, 17, 16, false),                 // full top_k=2048 + WMMA + splits=1
            (2048, 2500, 64, 16, false),
        ] {
            let max_pos = pos0 + n;
            let q: Vec<f32> = (0..n * nh * hd).map(|i| (((i * 19 + pos0 + 3) % 1009) as f32 / 504.0) - 1.0).collect();
            // Include uniform query heads on row 0 to trigger exact equal-score ties against tie_ik rows.
            let mut qi8 = vec![0i8; n * inh * idim];
            let mut qwt = vec![0.0f32; n * inh];
            for t in 0..n {
                for hi in 0..inh {
                    qwt[t * inh + hi] = 0.02 + ((t + hi) as f32) * 0.005;
                    for d in 0..idim {
                        qi8[(t * inh + hi) * idim + d] = if t == 0 {
                            tie_ik[d]
                        } else {
                            (((t * 37 + hi * 13 + d * 7) % 121) as i32 - 60) as i8
                        };
                    }
                }
            }
            let sync_lo = if sync_zero { 0 } else { synced.min(pos0) };
            let mut got = vec![0.0f32; n * nh * hd];
            hip_mqa_forward(
                &cache, &k, &v, &ks, &vs, &ik, &iks, sync_lo, max_pos,
                &q, &qi8, &qwt, pos0, n, nh, 0, top_k, attn_scale, &mut got,
            ).expect("hip_mqa_forward sparse");
            synced = synced.max(max_pos);
            let ref_y = mqa_cpu_ref(&k, &v, &ks, &vs, &ik, &iks, &q, &qi8, &qwt, pos0, n, nh, 0, top_k, attn_scale);
            let cs = cosine_f32(&got, &ref_y);
            let err = got.iter().zip(&ref_y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cs > 0.99999 && err < 2e-4, "sparse top_k={top_k} pos0={pos0} n={n} nh={nh}: cs={cs} err={err}");
        }
        clear_weight_cache();
    }

    fn gdp_cpu_ref(
        conv: &mut [f32],
        ssm: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        gate: &[f32],
        beta: &[f32],
        alpha: &[f32],
        conv1d: &[f32],
        a: &[f32],
        dt_bias: &[f32],
        ssm_norm: &[f32],
        ng: usize,
        n: usize,
        decay_min: f32,
        rms_eps: f32,
    ) -> Vec<f32> {
        let d = 128usize;
        let vv = 64usize;
        let r = 3usize;
        let d_q = ng * d;
        let d_k = r * ng * d;
        let d_v = r * ng * vv;
        let ch = d_q + d_k + d_v;
        let d_g = ng * vv;
        let q_scale = 1.0f32 / (d as f32).sqrt();
        let silu = |x: f32| x / (1.0f32 + (-x).exp());
        let l2 = |s: &mut [f32]| {
            let ss: f64 = s.iter().map(|&x| (x as f64) * (x as f64)).sum();
            let inv = 1.0f32 / ((ss as f32) + 1e-6f32).sqrt();
            for x in s.iter_mut() { *x *= inv; }
        };
        let mut out = vec![0.0f32; n * d_g];
        for t in 0..n {
            let mut qkv = vec![0.0f32; ch];
            qkv[..d_q].copy_from_slice(&q[t * d_q..(t + 1) * d_q]);
            qkv[d_q..d_q + d_k].copy_from_slice(&k[t * d_k..(t + 1) * d_k]);
            qkv[d_q + d_k..].copy_from_slice(&v[t * d_v..(t + 1) * d_v]);
            let mut mixed = vec![0.0f32; ch];
            for c in 0..ch {
                let h0 = conv[c];
                let h1 = conv[ch + c];
                let h2 = conv[2 * ch + c];
                let x = qkv[c];
                let y = h0 * conv1d[c * 4] + h1 * conv1d[c * 4 + 1] + h2 * conv1d[c * 4 + 2] + x * conv1d[c * 4 + 3];
                mixed[c] = silu(y);
                conv[c] = h1;
                conv[ch + c] = h2;
                conv[2 * ch + c] = x;
            }
            for hi in 0..ng {
                l2(&mut mixed[hi * d..(hi + 1) * d]);
                for p in 0..r {
                    let o = d_q + (p * ng + hi) * d;
                    l2(&mut mixed[o..o + d]);
                }
                let xa = alpha[t * ng + hi] + dt_bias[hi];
                let sp = if xa > 20.0 { xa } else { (1.0f32 + xa.exp()).ln() };
                let mut gv = sp * a[hi];
                if decay_min < 0.0 { gv = gv.clamp(decay_min, 0.0); }
                let alp = gv.exp();
                let st = &mut ssm[hi * vv * d..(hi + 1) * vv * d];
                for x in st.iter_mut() { *x *= alp; }
                for p in 0..r {
                    let bp = 1.0f32 / (1.0f32 + (-beta[t * r * ng + p * ng + hi]).exp());
                    let kp = &mixed[d_q + (p * ng + hi) * d..d_q + (p * ng + hi + 1) * d];
                    let vp = &mixed[d_q + d_k + (p * ng + hi) * vv..d_q + d_k + (p * ng + hi + 1) * vv];
                    for row in 0..vv {
                        let rs = &mut st[row * d..(row + 1) * d];
                        let pred: f32 = rs.iter().zip(kp).map(|(&x, &y)| x * y).sum();
                        let delta = (vp[row] - pred) * bp;
                        for col in 0..d { rs[col] += delta * kp[col]; }
                    }
                }
                let qp = &mixed[hi * d..(hi + 1) * d];
                let dst = &mut out[t * d_g + hi * vv..t * d_g + (hi + 1) * vv];
                let mut ss = 0.0f32;
                for row in 0..vv {
                    let rs = &st[row * d..(row + 1) * d];
                    let ro: f32 = rs.iter().zip(qp).map(|(&x, &y)| x * y).sum::<f32>() * q_scale;
                    let g = silu(gate[t * d_g + hi * vv + row]);
                    let val = ro * g;
                    dst[row] = val;
                    ss += val * val;
                }
                let inv_rms = 1.0f32 / (ss / vv as f32 + rms_eps).sqrt();
                for row in 0..vv {
                    dst[row] *= inv_rms * ssm_norm[hi * vv + row];
                }
            }
        }
        out
    }

    #[test]
    fn hip_gdp_scan_and_fused_layer_parity() {
        let _tg = test_lock();
        clear_weight_cache();
        let d = 128usize;
        let vv = 64usize;
        let r = 3usize;
        let rms_eps = 1e-5f32;

        // 1) Standalone exact-F32 scan parity: ng=24 & ng=12, n=1,4,17,64, decay_min=-10 & 0, continuity + roundtrip
        for &(ng, decay_min) in &[(24usize, -10.0f32), (12usize, 0.0f32)] {
            let d_q = ng * d;
            let d_k = r * ng * d;
            let d_v = r * ng * vv;
            let ch = d_q + d_k + d_v;
            let d_g = ng * vv;
            let conv1d: Vec<f32> = (0..ch * 4).map(|i| (((i * 17 + 3) % 101) as f32 / 200.0) - 0.25).collect();
            let a: Vec<f32> = (0..ng).map(|i| -0.05 - (i as f32) * 0.02).collect();
            let dt_bias: Vec<f32> = (0..ng).map(|i| ((i as f32) * 0.07) - 0.5).collect();
            let ssm_norm: Vec<f32> = (0..d_g).map(|i| 0.7 + ((i % 29) as f32) * 0.02).collect();
            let w_gpu = HipGdpWeights::new(ng, &conv1d, &a, &dt_bias, &ssm_norm).expect("HipGdpWeights::new");
            let st_gpu = HipGdpState::new(ng).expect("HipGdpState::new");
            let mut conv_cpu = vec![0.0f32; 3 * ch];
            let mut ssm_cpu = vec![0.0f32; ng * vv * d];

            for &n in &[1usize, 4, 17, 64] {
                let mk = |len: usize, mul: usize, add: usize| -> Vec<f32> {
                    (0..len).map(|i| (((i * mul + add + n * 11) % 251) as f32 / 250.0) - 0.5).collect()
                };
                let q = mk(n * d_q, 13, 1);
                let k = mk(n * d_k, 19, 5);
                let v = mk(n * d_v, 23, 7);
                let gate = mk(n * d_g, 29, 11);
                let beta = mk(n * r * ng, 31, 13);
                let alpha = mk(n * ng, 37, 17);
                let mut got = vec![0.0f32; n * d_g];
                hip_gdp_scan(&st_gpu, &w_gpu, &q, &k, &v, &gate, &beta, &alpha, n, ng, decay_min, rms_eps, &mut got)
                    .expect("hip_gdp_scan");
                let ref_y = gdp_cpu_ref(&mut conv_cpu, &mut ssm_cpu, &q, &k, &v, &gate, &beta, &alpha,
                    &conv1d, &a, &dt_bias, &ssm_norm, ng, n, decay_min, rms_eps);
                let cs = cosine_f32(&got, &ref_y);
                let err = got.iter().zip(&ref_y).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(cs > 0.999999 && err < 5e-5, "gdp scan ng={ng} dm={decay_min} n={n}: cs={cs} err={err}");
            }
            // Verify download/upload roundtrip matches CPU state
            let (c_dl, s_dl) = st_gpu.download_vecs().expect("download_vecs");
            let cerr = c_dl.iter().zip(&conv_cpu).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            let serr = s_dl.iter().zip(&ssm_cpu).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(cerr < 1e-6 && serr < 5e-5, "gdp state roundtrip ng={ng}: cerr={cerr} serr={serr}");
            st_gpu.upload(&c_dl, &s_dl).expect("upload");
        }

        // 2) Fused device-resident dense GDP layer parity across m = 1, 4, 17, 65 (ng=12, k=512, rows_out=512)
        let ng = 12usize;
        let cols_k = 512usize;
        let rows_out = 512usize;
        let d_q = ng * d;
        let d_k = r * ng * d;
        let d_v = r * ng * vv;
        let d_g = ng * vv;
        let ch = d_q + d_k + d_v;
        let raw_q = make_q6_k_raw(d_q, cols_k, 0x111);
        let raw_k = make_q6_k_raw(d_k, cols_k, 0x222);
        let raw_v = make_q6_k_raw(d_v, cols_k, 0x333);
        let raw_g = make_q6_k_raw(d_g, cols_k, 0x444);
        let raw_b = make_q8_0_raw(r * ng, cols_k, 0x555);
        let raw_a = make_q8_0_raw(ng, cols_k, 0x666);
        let raw_o = make_q6_k_raw(rows_out, d_g, 0x777);
        let deq = |ty: u32, raw: &[u8], rn: usize, ck: usize| -> Vec<f32> {
            let mut wf = vec![0.0f32; rn * ck];
            assert!(crate::dequant::dequantize(ty, raw, &mut wf));
            wf
        };
        let wq = deq(14, &raw_q, d_q, cols_k);
        let wk = deq(14, &raw_k, d_k, cols_k);
        let wv = deq(14, &raw_v, d_v, cols_k);
        let wg = deq(14, &raw_g, d_g, cols_k);
        let wb = deq(8, &raw_b, r * ng, cols_k);
        let wa = deq(8, &raw_a, ng, cols_k);
        let wo = deq(14, &raw_o, rows_out, d_g);
        let conv1d: Vec<f32> = (0..ch * 4).map(|i| (((i * 13 + 7) % 103) as f32 / 250.0) - 0.2).collect();
        let a_vec: Vec<f32> = (0..ng).map(|i| -0.04 - (i as f32) * 0.015).collect();
        let dt_bias: Vec<f32> = (0..ng).map(|i| ((i as f32) * 0.05) - 0.3).collect();
        let ssm_norm: Vec<f32> = (0..d_g).map(|i| 0.8 + ((i % 23) as f32) * 0.015).collect();
        let w_gpu = HipGdpWeights::new(ng, &conv1d, &a_vec, &dt_bias, &ssm_norm).expect("HipGdpWeights::new");
        let st_gpu = HipGdpState::new(ng).expect("HipGdpState::new");
        let mut conv_cpu = vec![0.0f32; 3 * ch];
        let mut ssm_cpu = vec![0.0f32; ng * vv * d];
        let mm = |w: &[f32], x: &[f32], m: usize, rn: usize, ck: usize| -> Vec<f32> {
            let mut y = vec![0.0f32; m * rn];
            for mi in 0..m {
                for row in 0..rn {
                    let mut s = 0.0f64;
                    for col in 0..ck { s += w[row * ck + col] as f64 * x[mi * ck + col] as f64; }
                    y[mi * rn + row] = s as f32;
                }
            }
            y
        };
        let in_mats: [(u32, &[u8], usize); 6] = [
            (14, raw_q.as_slice(), d_q),
            (14, raw_k.as_slice(), d_k),
            (14, raw_v.as_slice(), d_v),
            (14, raw_g.as_slice(), d_g),
            (8, raw_b.as_slice(), r * ng),
            (8, raw_a.as_slice(), ng),
        ];
        for &m in &[1usize, 4, 17, 65] {
            let x: Vec<f32> = (0..m * cols_k).map(|i| (((i * 23 + 9 + m) % 997) as f32 / 498.0) - 1.0).collect();
            let q = mm(&wq, &x, m, d_q, cols_k);
            let k = mm(&wk, &x, m, d_k, cols_k);
            let v = mm(&wv, &x, m, d_v, cols_k);
            let g = mm(&wg, &x, m, d_g, cols_k);
            let b = mm(&wb, &x, m, r * ng, cols_k);
            let al = mm(&wa, &x, m, ng, cols_k);
            let rec_ref = gdp_cpu_ref(&mut conv_cpu, &mut ssm_cpu, &q, &k, &v, &g, &b, &al,
                &conv1d, &a_vec, &dt_bias, &ssm_norm, ng, m, -10.0, rms_eps);
            let y_ref = mm(&wo, &rec_ref, m, rows_out, d_g);
            let mut y_got = vec![0.0f32; m * rows_out];
            hip_dense_gdp_layer(
                &x, m, cols_k, &in_mats, &st_gpu, &w_gpu, ng, -10.0, rms_eps,
                14, &raw_o, rows_out, &mut y_got,
            ).expect("hip_dense_gdp_layer");
            let cs = cosine_f32(&y_got, &y_ref);
            assert!(cs > 0.9998, "fused gdp_layer m={m}: cs={cs}");
        }
        clear_weight_cache();
    }

    #[test]
    fn hip_dense_wmma256_and_contig_q6k_parity() {
        let _tg = test_lock();
        let shapes: &[(usize, usize)] = &[(72, 3072), (256, 768), (512, 256)];
        let ms: &[usize] = &[1, 2, 4, 8, 9, 17, 60, 64, 65, 128, 133];
        for &(wmma256, q6contig) in &[("1", "1"), ("1", "0"), ("0", "1"), ("0", "0")] {
            unsafe {
                std::env::set_var("MISFIT_HIP_DENSE_WMMA256", wmma256);
                std::env::set_var("MISFIT_HIP_Q6K_CONTIG", q6contig);
                std::env::set_var("TORC_HIP_DENSE_WMMA256", wmma256);
                std::env::set_var("TORC_HIP_Q6K_CONTIG", q6contig);
            }
            clear_weight_cache();
            for &(rows_n, cols_k) in shapes {
                let q8_raw = make_q8_0_raw(rows_n, cols_k, 0xA100 + rows_n as u64);
                let q6_raw = make_q6_k_raw(rows_n, cols_k, 0xB200 + rows_n as u64);
                let mut w8 = vec![0.0f32; rows_n * cols_k];
                let mut w6 = vec![0.0f32; rows_n * cols_k];
                assert!(crate::dequant::dequantize(8, &q8_raw, &mut w8));
                assert!(crate::dequant::dequantize(14, &q6_raw, &mut w6));
                for &m in ms {
                    let x: Vec<f32> = (0..m * cols_k)
                        .map(|i| (((i * 31 + 13 + m) % 997) as f32 / 498.0) - 1.0)
                        .collect();
                    let mut ref8 = vec![0.0f32; m * rows_n];
                    let mut ref6 = vec![0.0f32; m * rows_n];
                    for mi in 0..m {
                        for r in 0..rows_n {
                            let (mut s8, mut s6) = (0.0f64, 0.0f64);
                            for c in 0..cols_k {
                                let xv = x[mi * cols_k + c] as f64;
                                s8 += w8[r * cols_k + c] as f64 * xv;
                                s6 += w6[r * cols_k + c] as f64 * xv;
                            }
                            ref8[mi * rows_n + r] = s8 as f32;
                            ref6[mi * rows_n + r] = s6 as f32;
                        }
                    }
                    let mut y8 = vec![0.0f32; m * rows_n];
                    let mut y6 = vec![0.0f32; m * rows_n];
                    let mut jobs: Vec<(u32, &[u8], usize, &mut [f32])> = vec![
                        (8, &q8_raw, rows_n, &mut y8),
                        (14, &q6_raw, rows_n, &mut y6),
                    ];
                    hip_dense_mm_group(&x, m, cols_k, &mut jobs).expect("hip_dense_mm_group");
                    let cs8 = cosine_f32(&y8, &ref8);
                    let cs6 = cosine_f32(&y6, &ref6);
                    let err8 = y8.iter().zip(&ref8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    let err6 = y6.iter().zip(&ref6).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(cs8 > 0.99999 && (m > 8 || err8 < 2e-3),
                        "wmma256={wmma256} q6c={q6contig} Q8_0 {rows_n}x{cols_k} m={m}: cs={cs8} err={err8}");
                    assert!(cs6 > 0.99999 && (m > 8 || err6 < 2e-3),
                        "wmma256={wmma256} q6c={q6contig} Q6_K {rows_n}x{cols_k} m={m}: cs={cs6} err={err6}");
                }
            }
        }
        unsafe {
            std::env::remove_var("MISFIT_HIP_DENSE_WMMA256");
            std::env::remove_var("MISFIT_HIP_Q6K_CONTIG");
            std::env::remove_var("TORC_HIP_DENSE_WMMA256");
            std::env::remove_var("TORC_HIP_Q6K_CONTIG");
        }
        clear_weight_cache();
    }

    #[test]
    fn hip_dense_moe_shared_and_up_parity() {
        let _tg = test_lock();
        clear_weight_cache();
        let (dm, lat, hidden) = (512usize, 256usize, 512usize);
        let relu_clamp = 20.0f32;
        let rms_eps = 1e-5f32;
        let rn: Vec<f32> = (0..lat).map(|i| 0.75 + ((i % 19) as f32) * 0.02).collect();
        for &(up_ty, dn_ty, lup_ty) in &[(14u32, 14u32, 14u32), (8u32, 14u32, 8u32)] {
            let up_raw = if up_ty == 8 { make_q8_0_raw(hidden, dm, 0xC101) } else { make_q6_k_raw(hidden, dm, 0xC101) };
            let dn_raw = if dn_ty == 8 { make_q8_0_raw(dm, hidden, 0xC202) } else { make_q6_k_raw(dm, hidden, 0xC202) };
            let lup_raw = if lup_ty == 8 { make_q8_0_raw(dm, lat, 0xC303) } else { make_q6_k_raw(dm, lat, 0xC303) };
            let mut up_f = vec![0.0f32; hidden * dm];
            let mut dn_f = vec![0.0f32; dm * hidden];
            let mut lup_f = vec![0.0f32; dm * lat];
            assert!(crate::dequant::dequantize(up_ty, &up_raw, &mut up_f));
            assert!(crate::dequant::dequantize(dn_ty, &dn_raw, &mut dn_f));
            assert!(crate::dequant::dequantize(lup_ty, &lup_raw, &mut lup_f));
            for &m in &[1usize, 4, 17, 65, 129] {
                let xs: Vec<f32> = (0..m * dm).map(|i| (((i * 23 + 7 + m) % 997) as f32 / 498.0) - 1.0).collect();
                let lo: Vec<f32> = (0..m * lat).map(|i| (((i * 17 + 5 + m) % 991) as f32 / 495.0) - 1.0).collect();
                let mut mid_ref = vec![0.0f32; m * hidden];
                for mi in 0..m {
                    for r in 0..hidden {
                        let mut s = 0.0f64;
                        for c in 0..dm { s += up_f[r * dm + c] as f64 * xs[mi * dm + c] as f64; }
                        let v = s as f32;
                        mid_ref[mi * hidden + r] = if v <= 0.0 {
                            0.0
                        } else {
                            let t = relu_clamp * (v / relu_clamp).tanh();
                            t * t
                        };
                    }
                }
                let mut sh_ref = vec![0.0f32; m * dm];
                for mi in 0..m {
                    for r in 0..dm {
                        let mut s = 0.0f64;
                        for c in 0..hidden { s += dn_f[r * hidden + c] as f64 * mid_ref[mi * hidden + c] as f64; }
                        sh_ref[mi * dm + r] = s as f32;
                    }
                }
                let mut lo_n = vec![0.0f32; m * lat];
                for mi in 0..m {
                    let row = &lo[mi * lat..(mi + 1) * lat];
                    let ss: f32 = row.iter().map(|&v| v * v).sum();
                    let inv = 1.0f32 / (ss / lat as f32 + rms_eps).sqrt();
                    for c in 0..lat { lo_n[mi * lat + c] = row[c] * inv * rn[c]; }
                }
                let mut y_ref = vec![0.0f32; m * dm];
                for mi in 0..m {
                    for r in 0..dm {
                        let mut s = 0.0f64;
                        for c in 0..lat { s += lup_f[r * lat + c] as f64 * lo_n[mi * lat + c] as f64; }
                        y_ref[mi * dm + r] = sh_ref[mi * dm + r] + s as f32;
                    }
                }
                let mut y_got = vec![0.0f32; m * dm];
                hip_dense_moe_shared_and_up(
                    &xs, &lo, &rn, m, dm, lat, hidden,
                    up_ty, &up_raw, dn_ty, &dn_raw, lup_ty, &lup_raw,
                    relu_clamp, rms_eps, &mut y_got,
                ).expect("hip_dense_moe_shared_and_up");
                let cs = cosine_f32(&y_got, &y_ref);
                let err = y_got.iter().zip(&y_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let max_mag = y_ref.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                let rel = err / max_mag;
                assert!(cs > 0.9999 && (m > 8 || (cs > 0.999999 && rel < 1e-5)),
                    "moe_shared_and_up ({up_ty},{dn_ty},{lup_ty}) m={m}: cs={cs} err={err} rel={rel} max_mag={max_mag}");
            }
        }
        clear_weight_cache();
    }

    #[test]
    fn hip_moe_prefill_a16_fast_parity() {
        let _tg = test_lock();
        clear_weight_cache();
        let (lat, d_ff, n_tok) = (128usize, 256usize, 64usize);
        let relu_clamp = 20.0f32;
        let codes: &[usize] = &[4, 5, 6, 7, 8, 9, 10, 4];
        let counts: &[usize] = &[1, 5, 16, 17, 25, 32, 33, 45];
        let total_assign: usize = counts.iter().sum();
        let blobs: Vec<(Vec<u8>, Vec<u8>)> = codes
            .iter()
            .enumerate()
            .map(|(i, &ci)| {
                let code_id = crate::fitq2::CODE_TABLE[ci].code_id;
                (
                    build_test_slab(code_id, d_ff, lat, 128, 128, 0x5100 + i as u64, true),
                    build_test_slab(code_id, lat, d_ff, 128, 128, 0x6200 + i as u64, true),
                )
            })
            .collect();
        let mut item_vecs: Vec<Vec<(usize, f32)>> = Vec::new();
        for (ei, &cnt) in counts.iter().enumerate() {
            let mut v = Vec::with_capacity(cnt);
            for j in 0..cnt {
                let tok = (ei * 7 + j * 3) % n_tok;
                let wt = 0.1 + ((j % 5) as f32) * 0.05;
                v.push((tok, wt));
            }
            item_vecs.push(v);
        }
        assert!(total_assign > n_tok);
        let active: Vec<(Fitq2View<'_>, Fitq2View<'_>, &[(usize, f32)])> = blobs
            .iter()
            .zip(item_vecs.iter())
            .map(|((ub, db), iv)| (Fitq2View::parse(ub).unwrap(), Fitq2View::parse(db).unwrap(), iv.as_slice()))
            .collect();
        let latent_in: Vec<f32> = (0..n_tok * lat).map(|i| (((i * 29 + 3) % 997) as f32 / 498.0) - 1.0).collect();

        let mut out_fast = vec![0.0f32; n_tok * lat];
        let mut out_slow = vec![0.0f32; n_tok * lat];
        unsafe {
            std::env::set_var("MISFIT_HIP_MOE_FAST", "1");
            std::env::set_var("TORC_HIP_MOE_FAST", "1");
        }
        clear_weight_cache();
        assert!(fitq2_hip_moe_layer_with_mode(true, &latent_in, lat, d_ff, n_tok, relu_clamp, &active, &mut out_fast).unwrap());

        unsafe {
            std::env::set_var("MISFIT_HIP_MOE_FAST", "0");
            std::env::set_var("TORC_HIP_MOE_FAST", "0");
        }
        clear_weight_cache();
        assert!(fitq2_hip_moe_layer_with_mode(true, &latent_in, lat, d_ff, n_tok, relu_clamp, &active, &mut out_slow).unwrap());

        unsafe {
            std::env::remove_var("MISFIT_HIP_MOE_FAST");
            std::env::remove_var("TORC_HIP_MOE_FAST");
        }
        clear_weight_cache();
        let cs = cosine_f32(&out_fast, &out_slow);
        let err = out_fast.iter().zip(&out_slow).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(cs > 0.99999 && err < 1e-4, "moe_prefill fast vs slow: cs={cs} err={err}");
    }

    #[test]
    fn hip_dense_gdp_batch_slots_parity() {
        let _tg = test_lock();
        clear_weight_cache();
        let (ng, d, v, r) = (12usize, 128usize, 64usize, 3usize);
        let (cols_k, rows_out) = (512usize, 512usize);
        let (d_q, d_k, d_v, d_g) = (ng * d, r * ng * d, r * ng * v, ng * v);
        let ch = d_q + d_k + d_v;
        let rms_eps = 1e-6f32;
        let n_slots = 4usize;

        let raw_q = make_q6_k_raw(d_q, cols_k, 0xA01);
        let raw_k = make_q6_k_raw(d_k, cols_k, 0xA02);
        let raw_v = make_q6_k_raw(d_v, cols_k, 0xA03);
        let raw_g = make_q6_k_raw(d_g, cols_k, 0xA04);
        let raw_b = make_q8_0_raw(r * ng, cols_k, 0xA05);
        let raw_a = make_q8_0_raw(ng, cols_k, 0xA06);
        let raw_o = make_q6_k_raw(rows_out, d_g, 0xA07);

        let deq = |ty: u32, raw: &[u8], rn: usize, ck: usize| -> Vec<f32> {
            let mut w = vec![0.0f32; rn * ck];
            assert!(crate::dequant::dequantize(ty, raw, &mut w));
            w
        };
        let (wq, wk, wv, wg) = (
            deq(14, &raw_q, d_q, cols_k),
            deq(14, &raw_k, d_k, cols_k),
            deq(14, &raw_v, d_v, cols_k),
            deq(14, &raw_g, d_g, cols_k),
        );
        let (wb, wa, wo) = (
            deq(8, &raw_b, r * ng, cols_k),
            deq(8, &raw_a, ng, cols_k),
            deq(14, &raw_o, rows_out, d_g),
        );
        let conv1d: Vec<f32> = (0..ch * 4).map(|i| (((i * 19 + 3) % 101) as f32 / 100.0) - 0.5).collect();
        let a_vec: Vec<f32> = (0..ng).map(|i| -0.05 - (i as f32) * 0.01).collect();
        let dt_bias: Vec<f32> = (0..ng).map(|i| ((i as f32) * 0.07) - 0.3).collect();
        let ssm_norm: Vec<f32> = (0..d_g).map(|i| 0.8 + ((i % 13) as f32) * 0.03).collect();
        let w_gpu = HipGdpWeights::new(ng, &conv1d, &a_vec, &dt_bias, &ssm_norm).expect("weights");

        let mut conv_cpus: Vec<Vec<f32>> = Vec::new();
        let mut ssm_cpus: Vec<Vec<f32>> = Vec::new();
        let mut st_gpus: Vec<HipGdpState> = Vec::new();
        for s in 0..n_slots {
            let conv: Vec<f32> = (0..3 * ch).map(|i| (((i * 13 + s * 37) % 97) as f32 / 194.0) - 0.25).collect();
            let ssm: Vec<f32> = (0..ng * v * d).map(|i| (((i * 7 + s * 53) % 89) as f32 / 356.0) - 0.125).collect();
            let st = HipGdpState::new(ng).expect("slot state");
            st.upload(&conv, &ssm).expect("upload slot state");
            conv_cpus.push(conv);
            ssm_cpus.push(ssm);
            st_gpus.push(st);
        }

        let in_mats = [
            (14, raw_q.as_slice(), d_q),
            (14, raw_k.as_slice(), d_k),
            (14, raw_v.as_slice(), d_v),
            (14, raw_g.as_slice(), d_g),
            (8, raw_b.as_slice(), r * ng),
            (8, raw_a.as_slice(), ng),
        ];
        let mm = |w: &[f32], x: &[f32], m: usize, rn: usize, ck: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; m * rn];
            for mi in 0..m {
                for r0 in 0..rn {
                    let mut s = 0.0f64;
                    for c in 0..ck { s += w[r0 * ck + c] as f64 * x[mi * ck + c] as f64; }
                    out[mi * rn + r0] = s as f32;
                }
            }
            out
        };

        for step in 0..3usize {
            let x: Vec<f32> = (0..n_slots * cols_k)
                .map(|i| (((i * 29 + step * 71 + 11) % 997) as f32 / 498.0) - 1.0)
                .collect();
            let mut y_ref = vec![0.0f32; n_slots * rows_out];
            for s in 0..n_slots {
                let xs = &x[s * cols_k..(s + 1) * cols_k];
                let q = mm(&wq, xs, 1, d_q, cols_k);
                let k = mm(&wk, xs, 1, d_k, cols_k);
                let v = mm(&wv, xs, 1, d_v, cols_k);
                let g = mm(&wg, xs, 1, d_g, cols_k);
                let b = mm(&wb, xs, 1, r * ng, cols_k);
                let al = mm(&wa, xs, 1, ng, cols_k);
                let rec = gdp_cpu_ref(
                    &mut conv_cpus[s], &mut ssm_cpus[s],
                    &q, &k, &v, &g, &b, &al,
                    &conv1d, &a_vec, &dt_bias, &ssm_norm,
                    ng, 1, -10.0, rms_eps,
                );
                let yo = mm(&wo, &rec, 1, rows_out, d_g);
                y_ref[s * rows_out..(s + 1) * rows_out].copy_from_slice(&yo);
            }
            let refs: Vec<&HipGdpState> = st_gpus.iter().collect();
            let mut y_got = vec![0.0f32; n_slots * rows_out];
            hip_dense_gdp_batch_slots(
                &x, cols_k, &in_mats, &refs, &w_gpu, ng, -10.0, rms_eps,
                14, &raw_o, rows_out, &mut y_got,
            ).expect("hip_dense_gdp_batch_slots");
            let cs = cosine_f32(&y_got, &y_ref);
            assert!(cs > 0.9998, "gdp_batch_slots step={step}: cs={cs}");
        }
        clear_weight_cache();
    }

    #[test]
    fn hip_dense_gdp_fitq2_mixed_parity() {
        let _tg = test_lock();
        clear_weight_cache();
        let (ng, d, v, r) = (12usize, 128usize, 64usize, 3usize);
        let (cols_k, rows_out) = (512usize, 512usize);
        let (d_q, d_k, d_v, d_g) = (ng * d, r * ng * d, r * ng * v, ng * v);
        let ch = d_q + d_k + d_v;
        let rms_eps = 1e-6f32;

        // Native FITQ2 projections (CRUCIBLE 3.15 style) mixed with Q8_0 narrow beta/alpha projections.
        let code_id = crate::fitq2::CODE_TABLE[7].code_id; // fq3p5
        let fq_q = build_test_slab(code_id, d_q, cols_k, 128, 128, 0xF101, true);
        let mut fq_k = build_test_slab(code_id, d_k, cols_k, 128, 128, 0xF102, true);
        let mut fq_v = build_test_slab(code_id, d_v, cols_k, 128, 128, 0xF103, true);
        // Set FITQ2_FLAG_REORDER_DELTANET_12X3 (bit 1 = 2) at header offset 56 on k and v to verify GPU reorder kernel.
        fq_k[56..60].copy_from_slice(&(2u32).to_le_bytes());
        fq_v[56..60].copy_from_slice(&(2u32).to_le_bytes());
        let fq_g = build_test_slab(code_id, d_g, cols_k, 128, 128, 0xF104, true);
        let raw_b = make_q8_0_raw(r * ng, cols_k, 0xF105);
        let raw_a = make_q8_0_raw(ng, cols_k, 0xF106);
        let fq_o = build_test_slab(code_id, rows_out, d_g, 128, 128, 0xF107, true);

        let conv1d: Vec<f32> = (0..ch * 4).map(|i| (((i * 19 + 3) % 101) as f32 / 100.0) - 0.5).collect();
        let a_vec: Vec<f32> = (0..ng).map(|i| -0.05 - (i as f32) * 0.01).collect();
        let dt_bias: Vec<f32> = (0..ng).map(|i| ((i as f32) * 0.07) - 0.3).collect();
        let ssm_norm: Vec<f32> = (0..d_g).map(|i| 0.8 + ((i % 13) as f32) * 0.03).collect();
        let w_gpu = HipGdpWeights::new(ng, &conv1d, &a_vec, &dt_bias, &ssm_norm).expect("weights");

        let conv0: Vec<f32> = (0..3 * ch).map(|i| (((i * 13 + 7) % 97) as f32 / 194.0) - 0.25).collect();
        let ssm0: Vec<f32> = (0..ng * v * d).map(|i| (((i * 7 + 11) % 89) as f32 / 356.0) - 0.125).collect();
        let st_single = HipGdpState::new(ng).expect("single state");
        let st_copy = HipGdpState::new(ng).expect("copy state");
        st_single.upload(&conv0, &ssm0).expect("upload");
        st_copy.copy_from(&st_single).expect("copy_from");

        let in_mats = [
            (40, fq_q.as_slice(), d_q),
            (40, fq_k.as_slice(), d_k),
            (40, fq_v.as_slice(), d_v),
            (40, fq_g.as_slice(), d_g),
            (8, raw_b.as_slice(), r * ng),
            (8, raw_a.as_slice(), ng),
        ];

        let x: Vec<f32> = (0..2 * cols_k).map(|i| (((i * 31 + 5) % 997) as f32 / 498.0) - 1.0).collect();
        let mut y_single = vec![0.0f32; rows_out];
        hip_dense_gdp_layer(
            &x[..cols_k], 1, cols_k, &in_mats, &st_single, &w_gpu, ng, -10.0, rms_eps,
            40, &fq_o, rows_out, &mut y_single,
        ).expect("hip_dense_gdp_layer fitq2");

        let mut y_batch = vec![0.0f32; rows_out];
        let refs = [&st_copy];
        hip_dense_gdp_batch_slots(
            &x[..cols_k], cols_k, &in_mats, &refs, &w_gpu, ng, -10.0, rms_eps,
            40, &fq_o, rows_out, &mut y_batch,
        ).expect("hip_dense_gdp_batch_slots fitq2");
        let cs = cosine_f32(&y_single, &y_batch);
        assert!(cs > 0.99999, "fitq2 gdp single vs batch_slots(1): cs={cs}");
        clear_weight_cache();
    }

    #[test]
    fn hip_mqa_batch_slots_parity() {
        let _tg = test_lock();
        clear_weight_cache();
        let (nh, top_k, cap) = (8usize, 32usize, 64usize);
        let attn_scale = (256.0f32).powf(-0.5);
        let n_slots = 4usize;

        let mut caches = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        let mut kss = Vec::new();
        let mut vss = Vec::new();
        let mut iks = Vec::new();
        let mut ikss = Vec::new();
        let mut qs = Vec::new();
        let mut qi8s = Vec::new();
        let mut qwts = Vec::new();
        let mut pos0s = Vec::new();
        let mut att_refs = Vec::new();

        for s in 0..n_slots {
            let pos0 = if s % 2 == 0 { 12 + s * 3 } else { 40 + s * 4 }; // mix dense (<=top_k) and sparse (>top_k)
            let c1 = HipMqaCache::new(cap).expect("cache");
            let c2 = HipMqaCache::new(cap).expect("cache2");
            let k: Vec<i8> = (0..cap * 256).map(|i| (((i * 13 + s * 7) % 127) as i8) - 63).collect();
            let v: Vec<i8> = (0..cap * 256).map(|i| (((i * 17 + s * 11) % 127) as i8) - 63).collect();
            let ks_v: Vec<f32> = (0..cap).map(|i| 0.01 + ((i % 7) as f32) * 0.002).collect();
            let vs_v: Vec<f32> = (0..cap).map(|i| 0.01 + ((i % 5) as f32) * 0.003).collect();
            let ik: Vec<i8> = (0..cap * 128).map(|i| (((i * 19 + s * 5) % 127) as i8) - 63).collect();
            let iks_v: Vec<f32> = (0..cap).map(|i| 0.02 + ((i % 9) as f32) * 0.001).collect();
            let q: Vec<f32> = (0..nh * 256).map(|i| (((i * 23 + s * 29) % 199) as f32 / 99.5) - 1.0).collect();
            let qi8: Vec<i8> = (0..4 * 128).map(|i| (((i * 7 + s * 13) % 127) as i8) - 63).collect();
            let qwt: Vec<f32> = vec![0.25; 4];
            let mut att_ref = vec![0.0f32; nh * 256];
            hip_mqa_forward(
                &c1, &k, &v, &ks_v, &vs_v, &ik, &iks_v, 0, pos0 + 1,
                &q, &qi8, &qwt, pos0, 1, nh, 0, top_k, attn_scale, &mut att_ref,
            ).expect("seq mqa");
            caches.push(c2);
            ks.push(k);
            vs.push(v);
            kss.push(ks_v);
            vss.push(vs_v);
            iks.push(ik);
            ikss.push(iks_v);
            qs.push(q);
            qi8s.push(qi8);
            qwts.push(qwt);
            pos0s.push(pos0);
            att_refs.push(att_ref);
        }

        let mut att_gots: Vec<Vec<f32>> = (0..n_slots).map(|_| vec![0.0f32; nh * 256]).collect();
        let mut reqs: Vec<MqaSlotReq<'_>> = Vec::with_capacity(n_slots);
        for (s, att_got) in att_gots.iter_mut().enumerate() {
            reqs.push(MqaSlotReq {
                cache: &caches[s],
                k: &ks[s],
                v: &vs[s],
                ks: &kss[s],
                vs: &vss[s],
                ik: &iks[s],
                iks: &ikss[s],
                sync_lo: 0,
                sync_hi: pos0s[s] + 1,
                q: &qs[s],
                qi8: &qi8s[s],
                qwt: &qwts[s],
                pos0: pos0s[s],
                n: 1,
                kv_start: 0,
                att_out: att_got.as_mut_slice(),
            });
        }
        hip_mqa_forward_batch_slots(&mut reqs, nh, top_k, attn_scale).expect("batch mqa");
        for s in 0..n_slots {
            let cs = cosine_f32(&att_gots[s], &att_refs[s]);
            let err = att_gots[s].iter().zip(&att_refs[s]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(cs > 0.999999 && err < 1e-5, "mqa_batch_slots slot={s}: cs={cs} err={err}");
        }
        clear_weight_cache();
    }
}
