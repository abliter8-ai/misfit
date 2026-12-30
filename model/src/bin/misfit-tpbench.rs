//! misfit-tpbench: standalone TP/RDMA transport replay microbenchmark (zero model compute).
//! Replays exact Inkling TP=2 payload sizes (BF16 decode, Q4/Q8 prefill blocks) via `TpComm::all_reduce_sum`,
//! reporting per-sync latency percentiles, pack/post/wait/unpack split, and wire throughput on both ranks.

use model::tp::{TpComm, TpConfig};
use std::time::{Duration, Instant};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str| -> Option<String> {
        args.iter()
            .find_map(|a| a.strip_prefix(k).and_then(|r| r.strip_prefix('=')).map(str::to_string))
    };
    let elems: usize = opt("elems").and_then(|v| v.parse().ok()).unwrap_or(2_359_296);
    let iters: usize = opt("iters").and_then(|v| v.parse().ok()).unwrap_or(300);
    let warmup: usize = opt("warmup").and_then(|v| v.parse().ok()).unwrap_or(16);
    let skew_us: u64 = opt("skew_us").and_then(|v| v.parse().ok()).unwrap_or(0);

    let Some(cfg) = TpConfig::from_env() else {
        eprintln!("misfit-tpbench: set MISFIT_TP_WORLD=2, MISFIT_TP_RANK=0|1, MISFIT_TP_ADDR=...");
        std::process::exit(2);
    };
    let rank = cfg.rank;
    let wire = cfg.wire_for(elems);
    let mut comm = TpComm::connect(cfg).unwrap_or_else(|e| {
        eprintln!("misfit-tpbench: connect failed: {}", e.0);
        std::process::exit(1);
    });

    // Deterministic non-zero values matching realistic activation scale
    let base: Vec<f32> = (0..elems)
        .map(|i| (((i.wrapping_mul(2654435761) >> 16) & 0x3ff) as f32 - 512.0) * 0.002 + (rank as f32) * 0.05)
        .collect();
    let mut buf = base.clone();

    for _ in 0..warmup {
        buf.copy_from_slice(&base);
        if let Err(e) = comm.all_reduce_sum(&mut buf) {
            eprintln!("misfit-tpbench: warmup failed: {}", e.0);
            std::process::exit(1);
        }
    }

    let _ = TpComm::prof_detail_and_reset();
    let mut lats_us = Vec::with_capacity(iters);
    let t_all = Instant::now();
    for _ in 0..iters {
        buf.copy_from_slice(&base);
        if rank == 1 && skew_us > 0 {
            let ts = Instant::now();
            while ts.elapsed() < Duration::from_micros(skew_us) {
                std::hint::spin_loop();
            }
        }
        let t0 = Instant::now();
        if let Err(e) = comm.all_reduce_sum(&mut buf) {
            eprintln!("misfit-tpbench: iter failed: {}", e.0);
            std::process::exit(1);
        }
        lats_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let wall_s = t_all.elapsed().as_secs_f64();
    let (syncs, bytes, pack_ms, post_ms, wait_ms, unpack_ms) = TpComm::prof_detail_and_reset();
    lats_us.sort_by(|a, b| a.total_cmp(b));
    let pct = |p: f64| -> f64 {
        if lats_us.is_empty() {
            return 0.0;
        }
        let idx = ((lats_us.len() - 1) as f64 * p).round() as usize;
        lats_us[idx.min(lats_us.len() - 1)] / 1000.0
    };
    let mean_ms = lats_us.iter().sum::<f64>() / lats_us.len().max(1) as f64 / 1000.0;
    let wire_mib = bytes as f64 / 1_048_576.0;
    let uni_mibs = if wall_s > 0.0 { wire_mib / wall_s } else { 0.0 };
    let bidir_mibs = uni_mibs * 2.0;

    println!(
        "TPBENCH rank={rank} wire={wire:?} elems={elems} iters={iters} skew_us={skew_us} \
         syncs={syncs} wire_mib={wire_mib:.2} wall_s={wall_s:.3} uni_mibs={uni_mibs:.1} bidir_mibs={bidir_mibs:.1} \
         lat_ms(mean={mean_ms:.3} p50={:.3} p95={:.3} p99={:.3} max={:.3}) \
         prof_ms(pack={pack_ms:.1} post={post_ms:.1} wait={wait_ms:.1} unpack={unpack_ms:.1})",
        pct(0.50),
        pct(0.95),
        pct(0.99),
        pct(1.00)
    );
}
