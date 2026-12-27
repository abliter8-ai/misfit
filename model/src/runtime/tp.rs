//! tp.rs - Zero-allocation 2-rank Tensor Parallel collective engine (native USB4 RDMA primary + tuned TCP fallback).
//!
//! Designed for NemoChonk-Nano 95B A7B TP=2 across two Snapdragon X nodes (`snap1 <-> snap2`) and reusable for all
//! future multi-box models:
//! - Primary transport: `libibverbs` RC `IBV_WR_RDMA_WRITE_WITH_IMM` over 1–4 USB4 RDMA rails (`thunderbolt_ibverbs`),
//!   chunked at `<= 256 KiB` (avoiding the 1 MiB TX cliff) with pre-registered 4 KiB-aligned double-buffers and
//!   tight-spin CQ polling.
//! - Fallback transport: tuned TCP (`TCP_NODELAY`, `TCP_QUICKACK`, `SO_BUSY_POLL`) with pre-allocated buffers for
//!   day-1 parity checks and non-RDMA hosts.
//! - Supports `BF16` (default, 2x smaller wire payloads) and `F32` (exact control) wire formats, async split-phase
//!   `all_reduce_start` / `all_reduce_finish` (for overlapping MoE latent reduces behind shared-expert compute),
//!   tiny vocab-parallel `reduce_topk`, and low-latency control broadcast (`OP_FWD`, `OP_RESET`, `OP_VERIFY_*`).

#[allow(unused_imports)]
use format::{Result, err};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Collective profiling counters (`TORC_PROF=1`).
pub static TP_SYNCS: AtomicU64 = AtomicU64::new(0);
pub static TP_WIRE_BYTES: AtomicU64 = AtomicU64::new(0);
pub static TP_WAIT_NS: AtomicU64 = AtomicU64::new(0);
pub static TP_POST_NS: AtomicU64 = AtomicU64::new(0);
pub static TP_PACK_NS: AtomicU64 = AtomicU64::new(0);

/// Wire activation format for `all_reduce_sum`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireDtype {
    F32,
    Bf16,
    Q8,
}

/// Returns the serialized byte length of `count` elements under `wire`.
#[inline]
pub const fn wire_bytes(wire: WireDtype, count: usize) -> usize {
    match wire {
        WireDtype::F32 => count * 4,
        WireDtype::Bf16 => count * 2,
        WireDtype::Q8 => count.div_ceil(32) * 36,
    }
}

/// TP sharding mode (`TORC_TP_MODE=full|smart|moe`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TpMode {
    /// Full TP=2: split 32 GDP + 8 MQA + 4 dense FFN + 28 latent MoE + vocab head (73 syncs/pass).
    Full,
    /// Smart TP=2: split ONLY the 28 MoE layers' mixers + 28 latent MoE + vocab head (57 syncs/pass, ZERO blocking
    /// layer syncs — 12 non-MoE layers & 4 dense FFNs stay replicated in fast dense cache!).
    Smart,
    /// Selective TP=2: replicate dense trunk, split only 28 latent MoE + vocab head (29 syncs/pass, all overlapped).
    MoeOnly,
}

/// Rank & topology config parsed from environment switches.
#[derive(Clone, Debug)]
pub struct TpConfig {
    pub rank: usize,
    pub world: usize,
    pub addr: String,
    pub wire: WireDtype,
    pub wire_prefill: WireDtype,
    pub mode: TpMode,
    pub overlap: bool,
    pub rdma_mode: String,
    pub rdma_dev: String,
    pub rdma_ip: String,
    pub rdma_chunk: u32,
    pub rdma_rails: i32,
}

impl TpConfig {
    /// Selects `wire_prefill` for large 32-aligned chunked prefill all-reduces and `wire` otherwise.
    #[inline]
    pub fn wire_for(&self, count: usize) -> WireDtype {
        let candidate = if count >= 32768 && count.is_multiple_of(32) {
            self.wire_prefill
        } else {
            self.wire
        };
        if candidate == WireDtype::Q8 && !count.is_multiple_of(32) {
            WireDtype::Bf16
        } else {
            candidate
        }
    }

    /// Returns `Some(TpConfig)` when `TORC_TP_WORLD=2` (or `> 1`) is configured.
    pub fn from_env() -> Option<Self> {
        let world: usize = crate::switches::get("TORC_TP_WORLD").and_then(|v| v.parse().ok()).unwrap_or(1);
        if world <= 1 {
            return None;
        }
        let rank: usize = crate::switches::get("TORC_TP_RANK").and_then(|v| v.parse().ok()).unwrap_or(0);
        let addr = crate::switches::get("TORC_TP_ADDR").unwrap_or_else(|| "127.0.0.1:19400".into());
        let wire = match crate::switches::get("TORC_TP_WIRE").as_deref() {
            Some("f32") | Some("fp32") => WireDtype::F32,
            Some("q8") | Some("q8_0") => WireDtype::Q8,
            _ => WireDtype::Bf16,
        };
        let wire_prefill = match crate::switches::get("TORC_TP_WIRE_PREFILL").as_deref() {
            Some("f32") | Some("fp32") => WireDtype::F32,
            Some("bf16") => WireDtype::Bf16,
            _ => WireDtype::Q8,
        };
        let mode = match crate::switches::get("TORC_TP_MODE").as_deref() {
            Some("moe") | Some("selective") => TpMode::MoeOnly,
            Some("smart") | Some("hybrid") => TpMode::Smart,
            _ => TpMode::Full,
        };
        let overlap = crate::switches::get("TORC_TP_OVERLAP").is_none_or(|v| v != "0");
        let rdma_mode = crate::switches::get("TORC_TP_RDMA").unwrap_or_else(|| "auto".into());
        let rdma_dev = crate::switches::get("TORC_RDMA_DEV").unwrap_or_default();
        let rdma_ip = crate::switches::get("TORC_RDMA_IP").unwrap_or_default();
        let rdma_chunk = crate::switches::get("TORC_RDMA_CHUNK").and_then(|v| v.parse().ok()).unwrap_or(256 * 1024);
        let rdma_rails = crate::switches::get("TORC_RDMA_RAILS").and_then(|v| v.parse().ok()).unwrap_or(4);
        Some(TpConfig { rank, world, addr, wire, wire_prefill, mode, overlap, rdma_mode, rdma_dev, rdma_ip, rdma_chunk, rdma_rails })
    }
}

/// Worker control opcodes sent from rank 0 -> rank 1.
pub const OP_FWD: u32 = 1;
pub const OP_RESET: u32 = 2;
pub const OP_VERIFY_BEGIN: u32 = 3;
pub const OP_VERIFY_COMMIT: u32 = 4;
pub const OP_SHUTDOWN: u32 = 5;
pub const OP_MARK_SAVE: u32 = 6;
pub const OP_MARK_LOAD: u32 = 7;
pub const OP_BATCH_FWD: u32 = 8;
pub const OP_DISK_MARK_SAVE: u32 = 9;
pub const OP_DISK_MARK_LOAD: u32 = 10;

/// Control command exchanged between rank 0 and rank 1 before each pass.
#[derive(Clone, Debug)]
pub struct TpCmd {
    pub op: u32,
    pub pos0: u32,
    pub flags: u32,
    pub tokens: Vec<u32>,
}

/// Handle for an in-flight async `all_reduce_start` -> `all_reduce_finish`.
#[cfg_attr(not(torc_rdma), allow(dead_code))]
pub struct PendingReduce {
    slot: u32,
    seq: u32,
    rail_mask: i32,
    count: usize,
    wire: WireDtype,
    use_rdma: bool,
    t0: Instant,
}

#[cfg(torc_rdma)]
mod ffi {
    use core::ffi::{c_char, c_int};

    pub const MAX_RAILS: usize = 4;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct RailInfo {
        pub qpn: u32,
        pub psn: u32,
        pub lid: u16,
        pub mtu: u16,
        pub rkey: u32,
        pub rx_addr: u64,
        pub gid: [u8; 16],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct Handshake {
        pub magic: u32,
        pub n_rails: u32,
        pub rails: [RailInfo; MAX_RAILS],
    }

    #[repr(C)]
    pub struct RdmaCtx {
        _opaque: [u8; 0],
    }

    unsafe extern "C" {
        pub fn torc_rdma_open(
            dev_filter: *const c_char,
            local_ipv4: *const c_char,
            max_rails: c_int,
            max_chunk: u32,
            local_hs: *mut Handshake,
        ) -> *mut RdmaCtx;
        pub fn torc_rdma_connect(ctx: *mut RdmaCtx, remote_hs: *const Handshake) -> c_int;
        pub fn torc_rdma_tx_slot(ctx: *mut RdmaCtx, slot: u32) -> *mut u8;
        pub fn torc_rdma_rx_slot(ctx: *mut RdmaCtx, slot: u32) -> *mut u8;
        pub fn torc_rdma_slot_size() -> u32;
        #[allow(dead_code)]
        pub fn torc_rdma_num_rails(ctx: *const RdmaCtx) -> c_int;
        pub fn torc_rdma_rail_name(ctx: *const RdmaCtx, rail: c_int) -> *const c_char;
        pub fn torc_rdma_post_write_imm(ctx: *mut RdmaCtx, slot: u32, bytes: u32, imm_data: u32) -> c_int;
        pub fn torc_rdma_wait_imm_tcp(ctx: *mut RdmaCtx, rail_mask: c_int, expected_imm: u32, tcp_fd: c_int) -> c_int;
        pub fn torc_rdma_close(ctx: *mut RdmaCtx);
    }
}

#[cfg(torc_rdma)]
struct RdmaTransport {
    ctx: *mut ffi::RdmaCtx,
    slot_bytes: usize,
    n_rails: usize,
    rail_names: String,
}

#[cfg(torc_rdma)]
unsafe impl Send for RdmaTransport {}
#[cfg(torc_rdma)]
unsafe impl Sync for RdmaTransport {}

#[cfg(torc_rdma)]
impl Drop for RdmaTransport {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: ctx was returned by torc_rdma_open and dropped once.
            unsafe { ffi::torc_rdma_close(self.ctx) };
            self.ctx = core::ptr::null_mut();
        }
    }
}

static TP_OPEN: std::sync::Mutex<Vec<(u64, TcpStream)>> = std::sync::Mutex::new(Vec::new());
static TP_NEXT_OPEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn register_tp_socket(s: &TcpStream) -> u64 {
    let id = TP_NEXT_OPEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if let Ok(cloned) = s.try_clone() {
        TP_OPEN.lock().unwrap_or_else(|p| p.into_inner()).push((id, cloned));
    }
    id
}

/// Closes every open TP control socket so peers detect shutdown (called from stop.rs on SIGTERM).
pub(crate) fn close_all() {
    for (_, s) in TP_OPEN.lock().unwrap_or_else(|p| p.into_inner()).iter() {
        let _ = s.shutdown(std::net::Shutdown::Both);
    }
}

/// Active 2-rank TP communicator (RDMA hot path when available, tuned TCP fallback).
pub struct TpComm {
    pub cfg: TpConfig,
    tcp: TcpStream,
    open_id: u64,
    #[cfg(torc_rdma)]
    rdma: Option<RdmaTransport>,
    seq: u32,
    tcp_tx: Vec<u8>,
    tcp_rx: Vec<u8>,
}

#[cfg(target_os = "linux")]
fn tune_tcp_socket(s: &TcpStream) {
    use std::os::unix::io::AsRawFd;
    const SOL_SOCKET: i32 = 1;
    const SO_KEEPALIVE: i32 = 9;
    const IPPROTO_TCP: i32 = 6;
    const TCP_KEEPIDLE: i32 = 4;
    const TCP_KEEPINTVL: i32 = 5;
    const TCP_KEEPCNT: i32 = 6;
    const SO_BUSY_POLL: i32 = 46;
    const TCP_QUICKACK: i32 = 12;
    unsafe extern "C" {
        fn setsockopt(fd: i32, level: i32, optname: i32, optval: *const i32, optlen: u32) -> i32;
    }
    let fd = s.as_raw_fd();
    let one: i32 = 1;
    let poll_us: i32 = 100;
    let keepidle: i32 = 5;
    let keepintvl: i32 = 2;
    let keepcnt: i32 = 3;
    // SAFETY: standard POSIX setsockopt calls on live fd.
    unsafe {
        let _ = setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &raw const one, 4);
        let _ = setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &raw const poll_us, 4);
        let _ = setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &raw const one, 4);
        let _ = setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &raw const keepidle, 4);
        let _ = setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &raw const keepintvl, 4);
        let _ = setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &raw const keepcnt, 4);
    }
}

#[cfg(not(target_os = "linux"))]
fn tune_tcp_socket(_s: &TcpStream) {}

#[cfg(target_os = "linux")]
fn rearm_quickack(s: &TcpStream) {
    use std::os::unix::io::AsRawFd;
    const IPPROTO_TCP: i32 = 6;
    const TCP_QUICKACK: i32 = 12;
    unsafe extern "C" {
        fn setsockopt(fd: i32, level: i32, optname: i32, optval: *const i32, optlen: u32) -> i32;
    }
    let one: i32 = 1;
    // SAFETY: valid live fd.
    unsafe {
        let _ = setsockopt(s.as_raw_fd(), IPPROTO_TCP, TCP_QUICKACK, &raw const one, 4);
    }
}

#[cfg(not(target_os = "linux"))]
fn rearm_quickack(_s: &TcpStream) {}

impl TpComm {
    /// Connects rank 0 (listener) and rank 1 (connector) over TCP, then upgrades to native RDMA if enabled & available.
    pub fn connect(cfg: TpConfig) -> Result<Self> {
        #[allow(unused_mut)]
        let mut tcp = if cfg.rank == 0 {
            let bind_addr = if cfg.addr.starts_with(':') {
                format!("0.0.0.0{}", cfg.addr)
            } else {
                cfg.addr.clone()
            };
            let listener = TcpListener::bind(&bind_addr)
                .map_err(|e| format::Error(format!("tp rank 0 bind {bind_addr}: {e}")))?;
            eprintln!("tp: rank 0 listening on {bind_addr} (waiting for rank 1)...");
            let (stream, peer) = listener
                .accept()
                .map_err(|e| format::Error(format!("tp rank 0 accept: {e}")))?;
            eprintln!("tp: rank 0 accepted rank 1 from {peer}");
            stream
        } else {
            let mut last_err = String::new();
            let mut conn = None;
            for _ in 0..300 {
                match TcpStream::connect(&cfg.addr) {
                    Ok(s) => {
                        conn = Some(s);
                        break;
                    }
                    Err(e) => {
                        last_err = e.to_string();
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
            }
            conn.ok_or_else(|| format::Error(format!("tp rank 1 connect {}: {last_err}", cfg.addr)))?
        };
        let _ = tcp.set_nodelay(true);
        tune_tcp_socket(&tcp);

        // Exchange bootstrap banner & optional RDMA QP handshake
        #[cfg(torc_rdma)]
        let rdma = Self::negotiate_rdma(&cfg, &mut tcp)?;

        let transport_desc = {
            #[cfg(torc_rdma)]
            {
                if let Some(r) = &rdma {
                    format!("RDMA ({} rail(s): {}, chunk {} KiB)", r.n_rails, r.rail_names, cfg.rdma_chunk / 1024)
                } else {
                    "TCP (SO_BUSY_POLL+QUICKACK)".to_string()
                }
            }
            #[cfg(not(torc_rdma))]
            {
                "TCP (NODELAY)".to_string()
            }
        };
        eprintln!(
            "tp: rank {}/{} ready via {transport_desc}, wire={:?}, mode={:?}, overlap={}",
            cfg.rank, cfg.world, cfg.wire, cfg.mode, cfg.overlap
        );

        let open_id = register_tp_socket(&tcp);
        Ok(TpComm {
            cfg,
            tcp,
            open_id,
            #[cfg(torc_rdma)]
            rdma,
            seq: 1,
            tcp_tx: Vec::with_capacity(64 * 1024),
            tcp_rx: Vec::with_capacity(64 * 1024),
        })
    }

    #[cfg(all(torc_rdma, unix))]
    #[inline]
    fn tcp_raw_fd(&self) -> core::ffi::c_int {
        use std::os::unix::io::AsRawFd;
        self.tcp.as_raw_fd()
    }

    #[cfg(all(torc_rdma, not(unix)))]
    #[inline]
    fn tcp_raw_fd(&self) -> core::ffi::c_int {
        -1
    }

    #[cfg(torc_rdma)]
    fn negotiate_rdma(cfg: &TpConfig, tcp: &mut TcpStream) -> Result<Option<RdmaTransport>> {
        let want_rdma = cfg.rdma_mode != "0" && cfg.rdma_mode != "off" && cfg.rdma_mode != "false";
        let force_rdma = cfg.rdma_mode == "1" || cfg.rdma_mode == "on" || cfg.rdma_mode == "true";

        let mut local_hs = ffi::Handshake::default();
        let ctx = if want_rdma {
            let dev_c = std::ffi::CString::new(cfg.rdma_dev.as_str()).unwrap();
            let ip_c = std::ffi::CString::new(cfg.rdma_ip.as_str()).unwrap();
            // SAFETY: valid C strings and output handshake struct.
            unsafe {
                ffi::torc_rdma_open(dev_c.as_ptr(), ip_c.as_ptr(), cfg.rdma_rails, cfg.rdma_chunk, &mut local_hs)
            }
        } else {
            core::ptr::null_mut()
        };

        let hs_size = core::mem::size_of::<ffi::Handshake>();
        let mut local_bytes = vec![0u8; hs_size];
        // SAFETY: Handshake is repr(C) POD.
        unsafe {
            core::ptr::copy_nonoverlapping((&raw const local_hs).cast::<u8>(), local_bytes.as_mut_ptr(), hs_size);
        }
        let mut remote_bytes = vec![0u8; hs_size];
        if cfg.rank == 0 {
            tcp.write_all(&local_bytes).map_err(|e| format::Error(format!("tp rdma hs write: {e}")))?;
            tcp.read_exact(&mut remote_bytes).map_err(|e| format::Error(format!("tp rdma hs read: {e}")))?;
        } else {
            tcp.read_exact(&mut remote_bytes).map_err(|e| format::Error(format!("tp rdma hs read: {e}")))?;
            tcp.write_all(&local_bytes).map_err(|e| format::Error(format!("tp rdma hs write: {e}")))?;
        }
        let mut remote_hs = ffi::Handshake::default();
        // SAFETY: Handshake is repr(C) POD.
        unsafe {
            core::ptr::copy_nonoverlapping(remote_bytes.as_ptr(), (&raw mut remote_hs).cast::<u8>(), hs_size);
        }

        if ctx.is_null() || remote_hs.n_rails == 0 {
            if !ctx.is_null() {
                // SAFETY: valid open context.
                unsafe { ffi::torc_rdma_close(ctx) };
            }
            if force_rdma {
                return err("TORC_TP_RDMA=1 requested, but RDMA device missing on local or remote rank");
            }
            return Ok(None);
        }

        // SAFETY: ctx valid, remote_hs populated.
        let active = unsafe { ffi::torc_rdma_connect(ctx, &remote_hs) };
        if active <= 0 {
            unsafe { ffi::torc_rdma_close(ctx) };
            if force_rdma {
                return err(format!("torc_rdma_connect failed with code {active}"));
            }
            eprintln!("tp: RDMA connect failed ({active}), falling back to TCP");
            return Ok(None);
        }

        // Barrier over TCP so both sides are guaranteed RTS before first RDMA write
        let sync = [0xA5u8; 4];
        let mut ack = [0u8; 4];
        if cfg.rank == 0 {
            tcp.write_all(&sync).map_err(|e| format::Error(format!("tp rts sync w: {e}")))?;
            tcp.read_exact(&mut ack).map_err(|e| format::Error(format!("tp rts sync r: {e}")))?;
        } else {
            tcp.read_exact(&mut ack).map_err(|e| format::Error(format!("tp rts sync r: {e}")))?;
            tcp.write_all(&sync).map_err(|e| format::Error(format!("tp rts sync w: {e}")))?;
        }

        let mut names = Vec::new();
        for ri in 0..active {
            // SAFETY: valid rail index.
            let p = unsafe { ffi::torc_rdma_rail_name(ctx, ri) };
            let s = unsafe { std::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned();
            names.push(s);
        }
        let slot_bytes = unsafe { ffi::torc_rdma_slot_size() } as usize;
        Ok(Some(RdmaTransport { ctx, slot_bytes, n_rails: active as usize, rail_names: names.join(",") }))
    }

    pub fn is_rdma(&self) -> bool {
        #[cfg(torc_rdma)]
        {
            self.rdma.is_some()
        }
        #[cfg(not(torc_rdma))]
        {
            false
        }
    }

    #[inline]
    fn next_seq(&mut self) -> (u32, u32) {
        let s = self.seq;
        self.seq = self.seq.wrapping_add(1);
        if self.seq == 0 {
            self.seq = 1;
        }
        (s, s & 1)
    }

    /// Starts an asynchronous `all_reduce_sum` (RDMA WRITE flies immediately while caller does independent compute).
    pub fn all_reduce_start(&mut self, buf: &[f32]) -> Result<PendingReduce> {
        let t0 = Instant::now();
        let count = buf.len();
        let wire = self.cfg.wire_for(count);
        let bytes = wire_bytes(wire, count);
        #[allow(unused_variables)]
        let (seq, slot) = self.next_seq();
        TP_SYNCS.fetch_add(1, Ordering::Relaxed);
        TP_WIRE_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);

        #[cfg(torc_rdma)]
        if let Some(rdma) = &self.rdma {
            if bytes <= rdma.slot_bytes {
                // SAFETY: tx_slot returns valid buffer of `slot_bytes >= bytes`.
                let tx_slice = unsafe { core::slice::from_raw_parts_mut(ffi::torc_rdma_tx_slot(rdma.ctx, slot), bytes) };
                pack_f32_to_wire(buf, tx_slice, wire);
                TP_PACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                let tpost = Instant::now();
                let mask = unsafe { ffi::torc_rdma_post_write_imm(rdma.ctx, slot, bytes as u32, seq) };
                TP_POST_NS.fetch_add(tpost.elapsed().as_nanos() as u64, Ordering::Relaxed);
                if mask <= 0 {
                    return err(format!("tp rdma post_write_imm failed: {mask}"));
                }
                return Ok(PendingReduce { slot, seq, rail_mask: mask, count, wire, use_rdma: true, t0: Instant::now() });
            }
        }

        // TCP path (or payload > 8 MiB RDMA slot): pack now, exchange in finish
        self.tcp_tx.resize(bytes, 0);
        pack_f32_to_wire(buf, &mut self.tcp_tx[..bytes], wire);
        TP_PACK_NS.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(PendingReduce { slot, seq, rail_mask: 0, count, wire, use_rdma: false, t0: Instant::now() })
    }

    /// Completes an in-flight `all_reduce_start` and accumulates peer's tensor into `buf`.
    pub fn all_reduce_finish(&mut self, p: PendingReduce, buf: &mut [f32]) -> Result<()> {
        debug_assert_eq!(buf.len(), p.count);
        let bytes = wire_bytes(p.wire, p.count);

        #[cfg(torc_rdma)]
        if p.use_rdma {
            let tcp_fd = self.tcp_raw_fd();
            let rdma = self.rdma.as_ref().expect("rdma active");
            let tw = Instant::now();
            // SAFETY: valid ctx & rail_mask from post_write_imm.
            let rc = unsafe { ffi::torc_rdma_wait_imm_tcp(rdma.ctx, p.rail_mask, p.seq, tcp_fd) };
            TP_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if rc == -44 {
                return err("tp: peer disconnected");
            }
            if rc != 0 {
                return err(format!("tp rdma wait_imm failed: {rc}"));
            }
            let tp = Instant::now();
            // SAFETY: rx_slot holds peer's `bytes` written before imm arrived.
            let rx_slice = unsafe { core::slice::from_raw_parts(ffi::torc_rdma_rx_slot(rdma.ctx, p.slot), bytes) };
            unpack_wire_add_f32(rx_slice, buf, p.wire);
            TP_PACK_NS.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
            return Ok(());
        }

        // Tuned TCP symmetric exchange (rank 0 writes first, rank 1 reads first? No: small payloads fit in socket buf,
        // so simultaneous write then read avoids 2x serialization for <= 64 KiB, chunked for larger!)
        let tw = Instant::now();
        self.tcp_rx.resize(bytes, 0);
        const TCP_CHUNK: usize = 64 * 1024;
        let mut off = 0;
        while off < bytes {
            let take = (bytes - off).min(TCP_CHUNK);
            if self.cfg.rank == 0 {
                self.tcp.write_all(&self.tcp_tx[off..off + take]).map_err(|e| format::Error(format!("tp tcp w: {e}")))?;
                self.tcp.read_exact(&mut self.tcp_rx[off..off + take]).map_err(|e| format::Error(format!("tp tcp r: {e}")))?;
                rearm_quickack(&self.tcp);
            } else {
                self.tcp.read_exact(&mut self.tcp_rx[off..off + take]).map_err(|e| format::Error(format!("tp tcp r: {e}")))?;
                rearm_quickack(&self.tcp);
                self.tcp.write_all(&self.tcp_tx[off..off + take]).map_err(|e| format::Error(format!("tp tcp w: {e}")))?;
            }
            off += take;
        }
        TP_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let tp = Instant::now();
        unpack_wire_add_f32(&self.tcp_rx[..bytes], buf, p.wire);
        TP_PACK_NS.fetch_add(tp.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let _ = p.t0;
        Ok(())
    }

    /// Blocking `all_reduce_sum` in place (handles arbitrarily large prefill buffers by chunking to RDMA slot size).
    pub fn all_reduce_sum(&mut self, buf: &mut [f32]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let max_elems = match self.cfg.wire_for(buf.len()) {
            WireDtype::F32 => 2 * 1024 * 1024, // 8 MiB
            WireDtype::Bf16 => 4 * 1024 * 1024, // 8 MiB
            WireDtype::Q8 => 7_456_512, // 8 MiB at 36 B / 32 floats
        };
        if buf.len() <= max_elems {
            let p = self.all_reduce_start(buf)?;
            return self.all_reduce_finish(p, buf);
        }
        for chunk in buf.chunks_mut(max_elems) {
            let p = self.all_reduce_start(chunk)?;
            self.all_reduce_finish(p, chunk)?;
        }
        Ok(())
    }

    /// Exchanges small raw byte buffers of identical length `n` (for `reduce_topk` or `all_gather`).
    pub fn exchange_bytes(&mut self, send: &[u8], recv: &mut [u8]) -> Result<()> {
        debug_assert_eq!(send.len(), recv.len());
        let bytes = send.len();
        #[allow(unused_variables)]
        let (seq, slot) = self.next_seq();
        TP_SYNCS.fetch_add(1, Ordering::Relaxed);
        TP_WIRE_BYTES.fetch_add(bytes as u64, Ordering::Relaxed);

        #[cfg(torc_rdma)]
        if let Some(rdma) = &self.rdma {
            if bytes <= rdma.slot_bytes {
                let tcp_fd = self.tcp_raw_fd();
                let tw = Instant::now();
                // SAFETY: valid RDMA slot buffer.
                unsafe {
                    let tx = core::slice::from_raw_parts_mut(ffi::torc_rdma_tx_slot(rdma.ctx, slot), bytes);
                    tx.copy_from_slice(send);
                    let mask = ffi::torc_rdma_post_write_imm(rdma.ctx, slot, bytes as u32, seq);
                    if mask <= 0 {
                        return err(format!("tp rdma exchange post failed: {mask}"));
                    }
                    let rc = ffi::torc_rdma_wait_imm_tcp(rdma.ctx, mask, seq, tcp_fd);
                    if rc == -44 {
                        return err("tp: peer disconnected");
                    }
                    if rc != 0 {
                        return err(format!("tp rdma exchange wait failed: {rc}"));
                    }
                    let rx = core::slice::from_raw_parts(ffi::torc_rdma_rx_slot(rdma.ctx, slot), bytes);
                    recv.copy_from_slice(rx);
                }
                TP_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
                return Ok(());
            }
        }

        let tw = Instant::now();
        if self.cfg.rank == 0 {
            self.tcp.write_all(send).map_err(|e| format::Error(format!("tp ex w: {e}")))?;
            self.tcp.read_exact(recv).map_err(|e| format::Error(format!("tp ex r: {e}")))?;
            rearm_quickack(&self.tcp);
        } else {
            self.tcp.read_exact(recv).map_err(|e| format::Error(format!("tp ex r: {e}")))?;
            rearm_quickack(&self.tcp);
            self.tcp.write_all(send).map_err(|e| format::Error(format!("tp ex w: {e}")))?;
        }
        TP_WAIT_NS.fetch_add(tw.elapsed().as_nanos() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Exchanges one `u32` status word between ranks 0 and 1.
    pub fn exchange_u32(&mut self, val: u32) -> Result<u32> {
        let send = val.to_le_bytes();
        let mut recv = [0u8; 4];
        self.exchange_bytes(&send, &mut recv)?;
        Ok(u32::from_le_bytes(recv))
    }

    /// Rank 0 sends a control command (e.g. `OP_FWD` + tokens) to rank 1; rank 1 receives it.
    /// Uses RDMA when available (fast ~10 us wakeup!) with fixed-size header or TCP for > slot.
    pub fn send_cmd(&mut self, cmd: &TpCmd) -> Result<()> {
        debug_assert_eq!(self.cfg.rank, 0);
        let n = cmd.tokens.len();
        let total = 16 + n * 4;
        self.tcp_tx.resize(total, 0);
        self.tcp_tx[0..4].copy_from_slice(&cmd.op.to_le_bytes());
        self.tcp_tx[4..8].copy_from_slice(&cmd.pos0.to_le_bytes());
        self.tcp_tx[8..12].copy_from_slice(&cmd.flags.to_le_bytes());
        self.tcp_tx[12..16].copy_from_slice(&(n as u32).to_le_bytes());
        for (i, &t) in cmd.tokens.iter().enumerate() {
            self.tcp_tx[16 + i * 4..20 + i * 4].copy_from_slice(&t.to_le_bytes());
        }

        #[cfg(torc_rdma)]
        if self.rdma.as_ref().is_some_and(|r| total <= r.slot_bytes) {
            let (seq, slot) = self.next_seq();
            let rdma = self.rdma.as_ref().unwrap();
            unsafe {
                let tx = core::slice::from_raw_parts_mut(ffi::torc_rdma_tx_slot(rdma.ctx, slot), total);
                tx.copy_from_slice(&self.tcp_tx[..total]);
                let mask = ffi::torc_rdma_post_write_imm(rdma.ctx, slot, total as u32, seq);
                if mask <= 0 {
                    return err(format!("tp rdma send_cmd failed: {mask}"));
                }
            }
            return Ok(());
        }
        self.tcp.write_all(&self.tcp_tx[..total]).map_err(|e| format::Error(format!("tp cmd w: {e}")))?;
        Ok(())
    }

    /// Rank 1 receives the next control command from rank 0.
    pub fn recv_cmd(&mut self) -> Result<TpCmd> {
        debug_assert_eq!(self.cfg.rank, 1);
        #[cfg(torc_rdma)]
        if self.rdma.is_some() {
            let tcp_fd = self.tcp_raw_fd();
            let (seq, slot) = self.next_seq();
            let rdma = self.rdma.as_ref().unwrap();
            // SAFETY: rank 0 sent matching `(seq, slot)` on rail 0 (or striped if > chunk, always <= 256 KiB for cmds).
            let rc = unsafe { ffi::torc_rdma_wait_imm_tcp(rdma.ctx, 1, seq, tcp_fd) };
            if rc == -44 {
                return err("tp: peer disconnected");
            }
            if rc != 0 {
                return err(format!("tp rdma recv_cmd failed: {rc}"));
            }
            let rx = unsafe { core::slice::from_raw_parts(ffi::torc_rdma_rx_slot(rdma.ctx, slot), rdma.slot_bytes) };
            let op = u32::from_le_bytes(rx[0..4].try_into().unwrap());
            let pos0 = u32::from_le_bytes(rx[4..8].try_into().unwrap());
            let flags = u32::from_le_bytes(rx[8..12].try_into().unwrap());
            let n = u32::from_le_bytes(rx[12..16].try_into().unwrap()) as usize;
            let mut tokens = Vec::with_capacity(n);
            for i in 0..n {
                tokens.push(u32::from_le_bytes(rx[16 + i * 4..20 + i * 4].try_into().unwrap()));
            }
            return Ok(TpCmd { op, pos0, flags, tokens });
        }

        let mut hdr = [0u8; 16];
        self.tcp.read_exact(&mut hdr).map_err(|e| format::Error(format!("tp cmd r hdr: {e}")))?;
        let op = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
        let pos0 = u32::from_le_bytes(hdr[4..8].try_into().unwrap());
        let flags = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        let n = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        let mut raw = vec![0u8; n * 4];
        if n > 0 {
            self.tcp.read_exact(&mut raw).map_err(|e| format::Error(format!("tp cmd r toks: {e}")))?;
        }
        rearm_quickack(&self.tcp);
        let mut tokens = Vec::with_capacity(n);
        for i in 0..n {
            tokens.push(u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()));
        }
        Ok(TpCmd { op, pos0, flags, tokens })
    }

    /// Gathers vocab-parallel full logits `[n * nv]` (each rank owns `nv/2` rows) into rank 0's `full_logits`.
    /// Respects `self.cfg.wire` (`Bf16` cuts the 256 KiB per-token logit transfer in half!).
    pub fn gather_vocab_halves(&mut self, local_half: &[f32], full_out: &mut [f32], n_rows: usize, nv: usize) -> Result<()> {
        let half = nv / 2;
        let wire = if self.cfg.wire == WireDtype::Q8 && !half.is_multiple_of(32) {
            WireDtype::Bf16
        } else {
            self.cfg.wire
        };
        let row_bytes = wire_bytes(wire, half);
        let elems = n_rows * half;
        let bytes = n_rows * row_bytes;
        let mut send_raw = vec![0u8; bytes];
        let mut peer_raw = vec![0u8; bytes];
        if wire == WireDtype::Q8 {
            for r in 0..n_rows {
                pack_f32_to_wire(&local_half[r * half..(r + 1) * half], &mut send_raw[r * row_bytes..(r + 1) * row_bytes], wire);
            }
        } else {
            pack_f32_to_wire(&local_half[..elems], &mut send_raw, wire);
        }
        self.exchange_bytes(&send_raw, &mut peer_raw)?;
        if self.cfg.rank == 0 {
            for r in 0..n_rows {
                full_out[r * nv..r * nv + half].copy_from_slice(&local_half[r * half..(r + 1) * half]);
                let dst = &mut full_out[r * nv + half..(r + 1) * nv];
                match wire {
                    WireDtype::F32 => {
                        let peer_f32 = unsafe { core::slice::from_raw_parts(peer_raw.as_ptr().cast::<f32>(), elems) };
                        dst.copy_from_slice(&peer_f32[r * half..(r + 1) * half]);
                    }
                    WireDtype::Bf16 => {
                        let peer_u16 = unsafe { core::slice::from_raw_parts(peer_raw.as_ptr().cast::<u16>(), elems) };
                        for (d, &b) in dst.iter_mut().zip(&peer_u16[r * half..(r + 1) * half]) {
                            *d = f32::from_bits((b as u32) << 16);
                        }
                    }
                    WireDtype::Q8 => {
                        dst.fill(0.0);
                        unpack_wire_add_f32(&peer_raw[r * row_bytes..(r + 1) * row_bytes], dst, WireDtype::Q8);
                    }
                }
            }
        }
        Ok(())
    }

    /// Fast 8-byte argmax reduction across vocab-parallel halves (`(best_id, best_val)` per row).
    pub fn reduce_argmax_rows(&mut self, local_best: &[(u32, f32)]) -> Result<Vec<(u32, f32)>> {
        let n = local_best.len();
        let mut tx = vec![0u8; n * 8];
        for (i, &(id, val)) in local_best.iter().enumerate() {
            tx[i * 8..i * 8 + 4].copy_from_slice(&id.to_le_bytes());
            tx[i * 8 + 4..i * 8 + 8].copy_from_slice(&val.to_le_bytes());
        }
        let mut rx = vec![0u8; n * 8];
        self.exchange_bytes(&tx, &mut rx)?;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let (lid, lv) = local_best[i];
            let rid = u32::from_le_bytes(rx[i * 8..i * 8 + 4].try_into().unwrap());
            let rv = f32::from_le_bytes(rx[i * 8 + 4..i * 8 + 8].try_into().unwrap());
            if rv > lv || (rv == lv && rid < lid) {
                out.push((rid, rv));
            } else {
                out.push((lid, lv));
            }
        }
        Ok(out)
    }

    pub fn prof_summary_and_reset() -> (u64, u64, f64, f64) {
        let syncs = TP_SYNCS.swap(0, Ordering::Relaxed);
        let bytes = TP_WIRE_BYTES.swap(0, Ordering::Relaxed);
        let wait_ms = TP_WAIT_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
        let pack_ms = TP_PACK_NS.swap(0, Ordering::Relaxed) as f64 / 1e6;
        (syncs, bytes, wait_ms, pack_ms)
    }
}

impl Drop for TpComm {
    fn drop(&mut self) {
        TP_OPEN.lock().unwrap_or_else(|p| p.into_inner()).retain(|o| o.0 != self.open_id);
        if self.cfg.rank == 0 {
            let _ = self.send_cmd(&TpCmd { op: OP_SHUTDOWN, pos0: 0, flags: 0, tokens: Vec::new() });
        }
        let _ = self.tcp.shutdown(std::net::Shutdown::Both);
    }
}

/// Packs `src` f32 values into wire buffer (`F32` raw copy or RNE-rounded `BF16`).
#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    #[inline]
    unsafe fn as_ptr(self) -> *const T {
        self.0
    }
    #[inline]
    unsafe fn as_mut_ptr(self) -> *mut T {
        self.0
    }
}

#[inline]
fn pack_q8_block(src: &[f32], dst: &mut [u8]) {
    debug_assert!(src.len() <= 32 && dst.len() >= 36);
    #[cfg(target_arch = "aarch64")]
    if src.len() == 32 {
        // SAFETY: `src` has 32 f32s and `dst` has 36 bytes; NEON is baseline on aarch64.
        unsafe {
            use core::arch::aarch64::*;
            let sp = src.as_ptr();
            let v0 = vld1q_f32(sp);
            let v1 = vld1q_f32(sp.add(4));
            let v2 = vld1q_f32(sp.add(8));
            let v3 = vld1q_f32(sp.add(12));
            let v4 = vld1q_f32(sp.add(16));
            let v5 = vld1q_f32(sp.add(20));
            let v6 = vld1q_f32(sp.add(24));
            let v7 = vld1q_f32(sp.add(28));
            let m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
            let m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
            let m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
            let m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
            let m = vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67));
            let max_abs = vmaxvq_f32(m);
            let dp = dst.as_mut_ptr();
            if max_abs == 0.0 || !max_abs.is_finite() {
                core::ptr::write_bytes(dp, 0, 36);
                return;
            }
            let scale = max_abs / 127.0_f32;
            core::ptr::copy_nonoverlapping(scale.to_le_bytes().as_ptr(), dp, 4);
            let inv = vdupq_n_f32(127.0_f32 / max_abs);
            let lo_c = vdupq_n_s32(-127);
            let hi_c = vdupq_n_s32(127);
            let q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(v0, inv)), lo_c), hi_c);
            let q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(v1, inv)), lo_c), hi_c);
            let q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(v2, inv)), lo_c), hi_c);
            let q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(v3, inv)), lo_c), hi_c);
            let q4 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(v4, inv)), lo_c), hi_c);
            let q5 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(v5, inv)), lo_c), hi_c);
            let q6 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(v6, inv)), lo_c), hi_c);
            let q7 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(v7, inv)), lo_c), hi_c);
            let p0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            let p1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            let p2 = vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5));
            let p3 = vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7));
            let b0 = vcombine_s8(vqmovn_s16(p0), vqmovn_s16(p1));
            let b1 = vcombine_s8(vqmovn_s16(p2), vqmovn_s16(p3));
            vst1q_s8(dp.add(4).cast::<i8>(), b0);
            vst1q_s8(dp.add(20).cast::<i8>(), b1);
            return;
        }
    }
    let mut max_abs = 0.0_f32;
    for &v in src {
        let av = v.abs();
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() {
        dst[..36].fill(0);
        return;
    }
    let scale = max_abs / 127.0_f32;
    let inv = 127.0_f32 / max_abs;
    dst[..4].copy_from_slice(&scale.to_le_bytes());
    for (i, &v) in src.iter().enumerate() {
        dst[4 + i] = ((v * inv).round().clamp(-127.0, 127.0) as i8) as u8;
    }
    for d in &mut dst[4 + src.len()..36] {
        *d = 0;
    }
}

#[inline]
fn unpack_q8_add_block(src: &[u8], dst: &mut [f32]) {
    debug_assert!(src.len() >= 36 && dst.len() <= 32);
    let scale = f32::from_le_bytes([src[0], src[1], src[2], src[3]]);
    if scale == 0.0 {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if dst.len() == 32 {
        // SAFETY: `src` has 36 bytes and `dst` has 32 f32s; NEON is baseline on aarch64.
        unsafe {
            use core::arch::aarch64::*;
            let vs = vdupq_n_f32(scale);
            let sp = src.as_ptr().add(4).cast::<i8>();
            let dp = dst.as_mut_ptr();
            let q0 = vld1q_s8(sp);
            let q1 = vld1q_s8(sp.add(16));
            let h0 = vmovl_s8(vget_low_s8(q0));
            let h1 = vmovl_high_s8(q0);
            let h2 = vmovl_s8(vget_low_s8(q1));
            let h3 = vmovl_high_s8(q1);
            macro_rules! fma4 {
                ($s16:expr, $lane_off:expr) => {{
                    let w_lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16($s16)));
                    let w_hi = vcvtq_f32_s32(vmovl_high_s16($s16));
                    let p0 = dp.add($lane_off);
                    let p1 = dp.add($lane_off + 4);
                    vst1q_f32(p0, vfmaq_f32(vld1q_f32(p0), vs, w_lo));
                    vst1q_f32(p1, vfmaq_f32(vld1q_f32(p1), vs, w_hi));
                }};
            }
            fma4!(h0, 0);
            fma4!(h1, 8);
            fma4!(h2, 16);
            fma4!(h3, 24);
            return;
        }
    }
    for (i, d) in dst.iter_mut().enumerate() {
        *d += (src[4 + i] as i8 as f32) * scale;
    }
}

#[inline]
fn pack_bf16_slice(src: &[f32], dst: &mut [u8]) {
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `i + 8 <= src.len()` and `dst` covers `2 * src.len()` bytes.
        unsafe {
            use core::arch::aarch64::*;
            let r7fff = vdupq_n_u32(0x7FFF);
            let one = vdupq_n_u32(1);
            while i + 8 <= src.len() {
                let sp = src.as_ptr().add(i).cast::<u32>();
                let b0 = vld1q_u32(sp);
                let b1 = vld1q_u32(sp.add(4));
                let r0 = vaddq_u32(b0, vaddq_u32(r7fff, vandq_u32(vshrq_n_u32::<16>(b0), one)));
                let r1 = vaddq_u32(b1, vaddq_u32(r7fff, vandq_u32(vshrq_n_u32::<16>(b1), one)));
                let packed = vcombine_u16(vshrn_n_u32::<16>(r0), vshrn_n_u32::<16>(r1));
                vst1q_u16(dst.as_mut_ptr().add(i * 2).cast::<u16>(), packed);
                i += 8;
            }
        }
    }
    while i < src.len() {
        let b = src[i].to_bits();
        let round = 0x7FFFu32 + ((b >> 16) & 1);
        let hw = ((b.wrapping_add(round) >> 16) as u16).to_le_bytes();
        dst[i * 2] = hw[0];
        dst[i * 2 + 1] = hw[1];
        i += 1;
    }
}

#[inline]
fn unpack_bf16_add_slice(src: &[u8], dst: &mut [f32]) {
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: `i + 8 <= dst.len()` and `src` covers `2 * dst.len()` bytes.
        unsafe {
            use core::arch::aarch64::*;
            while i + 8 <= dst.len() {
                let u = vld1q_u16(src.as_ptr().add(i * 2).cast::<u16>());
                let f0 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(u))));
                let f1 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(u)));
                let p0 = dst.as_mut_ptr().add(i);
                let p1 = p0.add(4);
                vst1q_f32(p0, vaddq_f32(vld1q_f32(p0), f0));
                vst1q_f32(p1, vaddq_f32(vld1q_f32(p1), f1));
                i += 8;
            }
        }
    }
    while i < dst.len() {
        let b = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
        dst[i] += f32::from_bits((b as u32) << 16);
        i += 1;
    }
}

pub fn pack_f32_to_wire(src: &[f32], dst: &mut [u8], wire: WireDtype) {
    debug_assert!(dst.len() >= wire_bytes(wire, src.len()));
    match wire {
        WireDtype::F32 => {
            // SAFETY: little-endian f32 bytes.
            let raw = unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<u8>(), src.len() * 4) };
            dst[..raw.len()].copy_from_slice(raw);
        }
        WireDtype::Bf16 => {
            if src.len() >= 32768 && !crate::pool::in_job() {
                let workers = 8usize;
                let chunk = (src.len().div_ceil(workers).div_ceil(8).max(1)) * 8;
                let sp = SyncPtr(src.as_ptr().cast_mut());
                let dp = SyncPtr(dst.as_mut_ptr());
                let len = src.len();
                crate::pool::par_for(workers, &|t| {
                    let lo = t * chunk;
                    if lo >= len {
                        return;
                    }
                    let hi = (lo + chunk).min(len);
                    // SAFETY: disjoint `[lo..hi]` ranges across workers within `[0..len]`.
                    let (s, d) = unsafe {
                        (
                            core::slice::from_raw_parts(sp.as_ptr().add(lo), hi - lo),
                            core::slice::from_raw_parts_mut(dp.as_mut_ptr().add(lo * 2), (hi - lo) * 2),
                        )
                    };
                    pack_bf16_slice(s, d);
                });
            } else {
                pack_bf16_slice(src, dst);
            }
        }
        WireDtype::Q8 => {
            let blocks = src.len().div_ceil(32);
            if src.len() >= 16384 && !crate::pool::in_job() {
                let workers = 8usize;
                let b_per = blocks.div_ceil(workers).max(1);
                let sp = SyncPtr(src.as_ptr().cast_mut());
                let dp = SyncPtr(dst.as_mut_ptr());
                let len = src.len();
                crate::pool::par_for(workers, &|t| {
                    let b0 = t * b_per;
                    if b0 >= blocks {
                        return;
                    }
                    let b1 = (b0 + b_per).min(blocks);
                    for b in b0..b1 {
                        let lo = b * 32;
                        let hi = (lo + 32).min(len);
                        // SAFETY: disjoint 32-float / 36-byte blocks across workers.
                        let (s, d) = unsafe {
                            (
                                core::slice::from_raw_parts(sp.as_ptr().add(lo), hi - lo),
                                core::slice::from_raw_parts_mut(dp.as_mut_ptr().add(b * 36), 36),
                            )
                        };
                        pack_q8_block(s, d);
                    }
                });
            } else {
                for b in 0..blocks {
                    let lo = b * 32;
                    let hi = (lo + 32).min(src.len());
                    pack_q8_block(&src[lo..hi], &mut dst[b * 36..(b + 1) * 36]);
                }
            }
        }
    }
}

/// Unpacks wire buffer (`F32`, `BF16`, or `Q8`) and adds element-wise into `dst`.
#[inline]
pub fn unpack_wire_add_f32(src: &[u8], dst: &mut [f32], wire: WireDtype) {
    debug_assert!(src.len() >= wire_bytes(wire, dst.len()));
    match wire {
        WireDtype::F32 => {
            // SAFETY: 4-byte aligned RDMA/Vec buffer of length dst.len() * 4.
            let vals = unsafe { core::slice::from_raw_parts(src.as_ptr().cast::<f32>(), dst.len()) };
            for (d, &v) in dst.iter_mut().zip(vals.iter()) {
                *d += v;
            }
        }
        WireDtype::Bf16 => {
            if dst.len() >= 32768 && !crate::pool::in_job() {
                let workers = 8usize;
                let chunk = (dst.len().div_ceil(workers).div_ceil(8).max(1)) * 8;
                let sp = SyncPtr(src.as_ptr().cast_mut());
                let dp = SyncPtr(dst.as_mut_ptr());
                let len = dst.len();
                crate::pool::par_for(workers, &|t| {
                    let lo = t * chunk;
                    if lo >= len {
                        return;
                    }
                    let hi = (lo + chunk).min(len);
                    // SAFETY: disjoint `[lo..hi]` ranges across workers within `[0..len]`.
                    let (s, d) = unsafe {
                        (
                            core::slice::from_raw_parts(sp.as_ptr().add(lo * 2), (hi - lo) * 2),
                            core::slice::from_raw_parts_mut(dp.as_mut_ptr().add(lo), hi - lo),
                        )
                    };
                    unpack_bf16_add_slice(s, d);
                });
            } else {
                unpack_bf16_add_slice(src, dst);
            }
        }
        WireDtype::Q8 => {
            let blocks = dst.len().div_ceil(32);
            if dst.len() >= 16384 && !crate::pool::in_job() {
                let workers = 8usize;
                let b_per = blocks.div_ceil(workers).max(1);
                let sp = SyncPtr(src.as_ptr().cast_mut());
                let dp = SyncPtr(dst.as_mut_ptr());
                let len = dst.len();
                crate::pool::par_for(workers, &|t| {
                    let b0 = t * b_per;
                    if b0 >= blocks {
                        return;
                    }
                    let b1 = (b0 + b_per).min(blocks);
                    for b in b0..b1 {
                        let lo = b * 32;
                        let hi = (lo + 32).min(len);
                        // SAFETY: disjoint 36-byte / 32-float blocks across workers.
                        let (s, d) = unsafe {
                            (
                                core::slice::from_raw_parts(sp.as_ptr().add(b * 36), 36),
                                core::slice::from_raw_parts_mut(dp.as_mut_ptr().add(lo), hi - lo),
                            )
                        };
                        unpack_q8_add_block(s, d);
                    }
                });
            } else {
                for b in 0..blocks {
                    let lo = b * 32;
                    let hi = (lo + 32).min(dst.len());
                    unpack_q8_add_block(&src[b * 36..(b + 1) * 36], &mut dst[lo..hi]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_pack_unpack_add_roundtrip() {
        let a = vec![1.25f32, -3.5, 0.0, 42.125, -0.0078125];
        let b = vec![2.5f32, 1.5, -0.5, 0.25, 0.0078125];
        let mut wire = vec![0u8; b.len() * 2];
        pack_f32_to_wire(&b, &mut wire, WireDtype::Bf16);
        let mut sum = a.clone();
        unpack_wire_add_f32(&wire, &mut sum, WireDtype::Bf16);
        for i in 0..a.len() {
            assert!((sum[i] - (a[i] + b[i])).abs() < 1e-2, "idx {i}: {} vs {}", sum[i], a[i] + b[i]);
        }
    }

    #[test]
    fn q8_pack_unpack_add_roundtrip() {
        let _g = crate::pool::one_caller();
        for n in [160usize, 65536] {
            let a: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.19).sin()) * 2.5).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.37).cos()) * 4.0).collect();
            let mut wire = vec![0u8; wire_bytes(WireDtype::Q8, b.len())];
            pack_f32_to_wire(&b, &mut wire, WireDtype::Q8);
            let mut sum = a.clone();
            unpack_wire_add_f32(&wire, &mut sum, WireDtype::Q8);
            for i in 0..n {
                assert!((sum[i] - (a[i] + b[i])).abs() < 0.05, "n={n} idx {i}: {} vs {}", sum[i], a[i] + b[i]);
            }
        }
        let n = 65536usize;
        let a: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.13).sin()) * 3.0).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.29).cos()) * 5.0).collect();
        let mut wire = vec![0u8; wire_bytes(WireDtype::Bf16, n)];
        pack_f32_to_wire(&b, &mut wire, WireDtype::Bf16);
        let mut sum = a.clone();
        unpack_wire_add_f32(&wire, &mut sum, WireDtype::Bf16);
        for i in 0..n {
            assert!((sum[i] - (a[i] + b[i])).abs() < 0.05, "bf16 idx {i}: {} vs {}", sum[i], a[i] + b[i]);
        }
        let cfg = TpConfig {
            rank: 0, world: 2, addr: String::new(), wire: WireDtype::Bf16, wire_prefill: WireDtype::Q8,
            mode: TpMode::Smart, overlap: true, rdma_mode: "0".into(), rdma_dev: String::new(),
            rdma_ip: String::new(), rdma_chunk: 262144, rdma_rails: 1,
        };
        assert_eq!(cfg.wire_for(3072), WireDtype::Bf16);
        assert_eq!(cfg.wire_for(32768), WireDtype::Q8);
        assert_eq!(cfg.wire_for(32770), WireDtype::Bf16);
    }

    #[test]
    fn tcp_loopback_all_reduce_and_cmd() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        drop(listener);
        let addr_c = addr.clone();

        let h0 = std::thread::spawn(move || {
            let cfg = TpConfig {
                rank: 0, world: 2, addr, wire: WireDtype::F32, wire_prefill: WireDtype::Q8, mode: TpMode::Full, overlap: true,
                rdma_mode: "0".into(), rdma_dev: String::new(), rdma_ip: String::new(), rdma_chunk: 262144, rdma_rails: 1,
            };
            let mut tp = TpComm::connect(cfg).unwrap();
            tp.send_cmd(&TpCmd { op: OP_FWD, pos0: 12, flags: 1, tokens: vec![7, 8, 9] }).unwrap();
            let mut v = vec![1.0f32, 2.0, 3.0, 4.0];
            tp.all_reduce_sum(&mut v).unwrap();
            let top = tp.reduce_argmax_rows(&[(10, 2.5)]).unwrap();
            (v, top)
        });
        let h1 = std::thread::spawn(move || {
            let cfg = TpConfig {
                rank: 1, world: 2, addr: addr_c, wire: WireDtype::F32, wire_prefill: WireDtype::Q8, mode: TpMode::Full, overlap: true,
                rdma_mode: "0".into(), rdma_dev: String::new(), rdma_ip: String::new(), rdma_chunk: 262144, rdma_rails: 1,
            };
            let mut tp = TpComm::connect(cfg).unwrap();
            let cmd = tp.recv_cmd().unwrap();
            assert_eq!(cmd.op, OP_FWD);
            assert_eq!(cmd.pos0, 12);
            assert_eq!(cmd.tokens, vec![7, 8, 9]);
            let mut v = vec![10.0f32, 20.0, 30.0, 40.0];
            tp.all_reduce_sum(&mut v).unwrap();
            let top = tp.reduce_argmax_rows(&[(99, 5.25)]).unwrap();
            (v, top)
        });
        let (v0, t0) = h0.join().unwrap();
        let (v1, t1) = h1.join().unwrap();
        assert_eq!(v0, vec![11.0, 22.0, 33.0, 44.0]);
        assert_eq!(v1, vec![11.0, 22.0, 33.0, 44.0]);
        assert_eq!(t0, vec![(99, 5.25)]);
        assert_eq!(t1, vec![(99, 5.25)]);
    }
}
