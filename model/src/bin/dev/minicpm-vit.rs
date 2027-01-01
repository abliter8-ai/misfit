//! minicpm-vit - standalone MiniCPM-o 5.5 BF16 vision + merger + resampler fixture runner.
//!
//! Kept independent of chat so numerical parity, repeatability, HIP control, and XDNA 2 candidates can be validated
//! directly against frozen `golden_vision_ref.safetensors` outputs before adding a serving vision head.

use model::vision::minicpm::{
    CpuMode, MiniCpmVision, VisionCheckpoints, accept_checkpoint, compare_slices, hash_f32_slice,
};
use model::vision::minicpm_pack::SafetensorsFile;
use serde_json::json;
use std::time::{Duration, Instant};

#[cfg(unix)]
fn clock_monotonic_s() -> f64 {
    #[repr(C)]
    struct Timespec {
        tv_sec: i64,
        tv_nsec: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clk_id: i32, tp: *mut Timespec) -> i32;
    }
    #[cfg(target_os = "linux")]
    const CLOCK_MONOTONIC: i32 = 1;
    #[cfg(not(target_os = "linux"))]
    const CLOCK_MONOTONIC: i32 = 6;
    let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `ts` is a valid initialized stack struct matching POSIX `struct timespec`.
    unsafe { clock_gettime(CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

#[cfg(not(unix))]
fn clock_monotonic_s() -> f64 {
    0.0
}

fn wait_start_file(path: &str, run_id: &str, timeout_s: f64) -> Result<f64, String> {
    let t0 = Instant::now();
    loop {
        if let Ok(txt) = std::fs::read_to_string(path) {
            let parts: Vec<&str> = txt.split_whitespace().collect();
            if parts.len() == 2 && parts[0] == run_id
                && let Ok(v) = parts[1].parse::<f64>()
            {
                return Ok(v);
            }
        }
        if t0.elapsed().as_secs_f64() > timeout_s {
            return Err(format!("start_file_timeout:{path}"));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn f32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

fn build_variants_bf16(patches: &[u16], n_patches: usize, cp: usize, tgt_w: usize, enabled: bool) -> Vec<Vec<u16>> {
    if !enabled {
        return vec![patches.to_vec()];
    }
    // v0: exact golden input
    let v0 = patches.to_vec();
    // v1: horizontal patch flip within each row
    let mut v1 = vec![0u16; patches.len()];
    let tgt_h = n_patches / tgt_w;
    for r in 0..tgt_h {
        for c in 0..tgt_w {
            let src = (r * tgt_w + c) * cp;
            let dst = (r * tgt_w + (tgt_w - 1 - c)) * cp;
            v1[dst..dst + cp].copy_from_slice(&patches[src..src + cp]);
        }
    }
    // v2: 0.96x scale
    let v2: Vec<u16> = patches.iter().map(|&b| f32_to_bf16_rne(bf16_to_f32(b) * 0.96)).collect();
    // v3: 1.04x scale
    let v3: Vec<u16> = patches.iter().map(|&b| f32_to_bf16_rne(bf16_to_f32(b) * 1.04)).collect();
    vec![v0, v1, v2, v3]
}

fn build_variants_f32(patches_bf16_vars: &[Vec<u16>], pv: &[f32], enabled: bool) -> Vec<Vec<f32>> {
    let _ = patches_bf16_vars;
    if !enabled {
        return vec![pv.to_vec()];
    }
    let v0 = pv.to_vec();
    let v1: Vec<f32> = pv.iter().map(|&x| x * 0.96).collect();
    let v2: Vec<f32> = pv.iter().map(|&x| x * 1.04).collect();
    vec![v0, v1, v2]
}

fn usage() -> ! {
    eprintln!(
        "usage: minicpm-vit --pack <vision.faf> --ref <golden_vision_ref.safetensors> \
         [--backend cpu-scalar|cpu|hip] [--threads N] [--insert-after 5|6] [--round-bf16] \
         [--repeat N] [--fps F --seconds S] [--run-id ID] [--start-file FILE] \
         [--alternate-inputs] [--dump-dir <dir>] [--json-out <file>]"
    );
    std::process::exit(2);
}

pub fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    let mut pack_path = String::new();
    let mut ref_path = String::new();
    let mut backend = "cpu".to_string();
    let mut threads = 0usize;
    let mut insert_after = 6usize;
    let mut round_bf16 = false;
    let mut repeat = 1usize;
    let mut dump_dir = String::new();
    let mut json_out = String::new();
    let mut run_id = "standalone".to_string();
    let mut start_file = String::new();
    let mut alternate_inputs = false;
    let mut fps = 0.0f64;
    let mut seconds = 0.0f64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pack" => { pack_path = args.get(i + 1).cloned().unwrap_or_default(); i += 2; }
            "--ref" => { ref_path = args.get(i + 1).cloned().unwrap_or_default(); i += 2; }
            "--backend" => { backend = args.get(i + 1).cloned().unwrap_or_default(); i += 2; }
            "--threads" => { threads = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0); i += 2; }
            "--insert-after" => { insert_after = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(6); i += 2; }
            "--round-bf16" => { round_bf16 = true; i += 1; }
            "--repeat" => { repeat = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(1).max(1); i += 2; }
            "--fps" => { fps = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0.0); i += 2; }
            "--seconds" => { seconds = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0.0); i += 2; }
            "--run-id" => { run_id = args.get(i + 1).cloned().unwrap_or_default(); i += 2; }
            "--start-file" => { start_file = args.get(i + 1).cloned().unwrap_or_default(); i += 2; }
            "--alternate-inputs" => { alternate_inputs = true; i += 1; }
            "--dump-dir" => { dump_dir = args.get(i + 1).cloned().unwrap_or_default(); i += 2; }
            "--json-out" => { json_out = args.get(i + 1).cloned().unwrap_or_default(); i += 2; }
            other => { eprintln!("unknown arg: {other}"); usage(); }
        }
    }
    if pack_path.is_empty() || ref_path.is_empty() {
        usage();
    }
    if threads > 0 && model::pool::init(threads).threads == 0 {
        eprintln!("minicpm-vit: failed to init pool");
        std::process::exit(1);
    }

    let t_load = Instant::now();
    let vis = MiniCpmVision::load_faf(&pack_path).unwrap_or_else(|e| {
        eprintln!("minicpm-vit: load pack failed: {e}");
        std::process::exit(1);
    });
    let load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let rf = SafetensorsFile::open(&ref_path).unwrap_or_else(|e| {
        eprintln!("minicpm-vit: load ref failed: {e}");
        std::process::exit(1);
    });

    let (ts_shape, ts) = rf.i32_vec("tgt_sizes").unwrap_or_else(|e| panic!("{e}"));
    if ts_shape != [1, 2] || ts.len() != 2 || ts[0] <= 0 || ts[1] <= 0 {
        eprintln!("minicpm-vit: invalid tgt_sizes shape={ts_shape:?} values={ts:?}");
        std::process::exit(1);
    }
    let (tgt_h, tgt_w) = (ts[0] as usize, ts[1] as usize);
    let (pv_shape, pv) = rf.bf16_to_f32("pixel_values").unwrap_or_else(|e| panic!("{e}"));
    let (_, pv_bf16) = rf.bf16_raw("pixel_values").unwrap_or_else(|e| panic!("{e}"));
    let patches_bf16 = vis.unpack_patches_bf16(&pv_bf16, tgt_h * tgt_w).unwrap_or_else(|e| panic!("{e}"));
    let (_, ref_embed) = rf.bf16_to_f32("vpm.embed_out").unwrap_or_else(|e| panic!("{e}"));
    let (_, ref_l5) = rf.bf16_to_f32("vpm.layer5_out").unwrap_or_else(|e| panic!("{e}"));
    let (_, ref_merger) = rf.bf16_to_f32("vpm.merger_out").unwrap_or_else(|e| panic!("{e}"));
    let (_, ref_post) = rf.bf16_to_f32("vpm.post_ln_out").unwrap_or_else(|e| panic!("{e}"));
    let (_, ref_resamp) = rf.bf16_to_f32("resampler_out").unwrap_or_else(|e| panic!("{e}"));

    println!(
        "minicpm-vit: loaded pack in {load_ms:.1} ms | depth={} d={} heads={} ff={} merger_ff={} out={} \
         tgt_sizes=({tgt_h},{tgt_w}) pixel_values={pv_shape:?} backend={backend} insert_after={insert_after} \
         round_bf16={round_bf16} alt_inputs={alternate_inputs}",
        vis.cfg.depth, vis.cfg.hidden_size, vis.cfg.num_heads, vis.cfg.intermediate_size,
        vis.cfg.merger_ffn_size, vis.cfg.out_hidden_size
    );

    #[cfg(feature = "hip")]
    let mut hip_ctx = if backend == "hip" {
        let th = Instant::now();
        let ctx = vis.create_hip(tgt_h * tgt_w).unwrap_or_else(|e| {
            eprintln!("minicpm-vit: HIP init failed: {e}");
            std::process::exit(1);
        });
        println!("minicpm-vit: HIP weights uploaded in {:.1} ms", th.elapsed().as_secs_f64() * 1e3);
        Some(ctx)
    } else {
        None
    };

    let mut run_once = |b: &str, p_f32: &[f32], p_bf16: &[u16], want_inter: bool| -> VisionCheckpoints {
        match b {
            "cpu-scalar" => vis.forward_cpu(p_f32, tgt_h, tgt_w, CpuMode::Scalar, insert_after, round_bf16).unwrap_or_else(|e| panic!("{e}")),
            "cpu" => vis.forward_cpu(p_f32, tgt_h, tgt_w, CpuMode::Fast, insert_after, round_bf16).unwrap_or_else(|e| panic!("{e}")),
            "hip" => {
                #[cfg(feature = "hip")]
                {
                    vis.forward_hip_with(hip_ctx.as_mut().unwrap(), p_bf16, tgt_h, tgt_w, insert_after, round_bf16, want_inter)
                        .unwrap_or_else(|e| panic!("{e}"))
                }
                #[cfg(not(feature = "hip"))]
                {
                    let _ = (p_bf16, want_inter);
                    eprintln!("minicpm-vit: backend=hip requires --features hip");
                    std::process::exit(2);
                }
            }
            other => {
                let _ = (p_bf16, want_inter);
                eprintln!("minicpm-vit: unsupported backend {other}");
                std::process::exit(2);
            }
        }
    };

    // Warm/parity run(s) strictly on unmodified golden frame
    let mut hashes = Vec::new();
    let mut run_ms = Vec::new();
    let mut last_ck: Option<VisionCheckpoints> = None;
    for r in 0..repeat {
        let ck = run_once(&backend, &pv, &patches_bf16, true);
        let h = hash_f32_slice(&ck.resampler_out);
        println!(
            "run {}/{repeat}: total={:.2} ms (embed={:.2} pre={:.2} merger={:.2} post={:.2} post_ln={:.2} resamp={:.2}) blake3={}",
            r + 1, ck.stage_ms.total_ms, ck.stage_ms.embed_ms, ck.stage_ms.layers_pre_ms,
            ck.stage_ms.merger_ms, ck.stage_ms.layers_post_ms, ck.stage_ms.post_ln_ms,
            ck.stage_ms.resampler_ms, &h[..16]
        );
        hashes.push(h);
        run_ms.push(ck.stage_ms.total_ms);
        last_ck = Some(ck);
    }

    let ck = last_ck.unwrap();
    let checks = [
        ("vpm.embed_out", ck.embed_out.as_slice(), ref_embed.as_slice()),
        ("vpm.layer5_out", ck.layer5_out.as_slice(), ref_l5.as_slice()),
        ("vpm.merger_out", ck.merger_out.as_slice(), ref_merger.as_slice()),
        ("vpm.post_ln_out", ck.post_ln_out.as_slice(), ref_post.as_slice()),
        ("resampler_out", ck.resampler_out.as_slice(), ref_resamp.as_slice()),
    ];

    let mut all_pass = true;
    let mut stats_json = Vec::new();
    for (name, cand, rvec) in checks {
        let s = compare_slices(name, cand, rvec).unwrap_or_else(|e| panic!("{e}"));
        let ok = accept_checkpoint(&s);
        if !ok {
            all_pass = false;
        }
        println!(
            "  [{status}] {name:16} len={len:7} cos={cos:.6} rel_l2={l2:.6} max_abs={mx:.6} non_finite={nf} b3={b3}",
            status = if ok { "PASS" } else { "FAIL" },
            len = s.len, cos = s.cosine, l2 = s.rel_l2, mx = s.max_abs, nf = s.non_finite, b3 = &s.sha256_hex[..16]
        );
        stats_json.push(json!({
            "name": s.name, "len": s.len, "cosine": s.cosine, "rel_l2": s.rel_l2,
            "max_abs": s.max_abs, "non_finite": s.non_finite, "blake3": s.sha256_hex, "pass": ok,
        }));
    }

    let repeatable = hashes.iter().all(|h| h == &hashes[0]);
    println!("repeatability: {} ({repeat} run(s))", if repeatable { "EXACT" } else { "DIFF" });

    if !dump_dir.is_empty() {
        std::fs::create_dir_all(&dump_dir).unwrap();
        for (fname, slice) in [
            ("vpm.embed_out.f32", &ck.embed_out),
            ("vpm.layer5_out.f32", &ck.layer5_out),
            ("vpm.merger_out.f32", &ck.merger_out),
            ("vpm.post_ln_out.f32", &ck.post_ln_out),
            ("resampler_out.f32", &ck.resampler_out),
        ] {
            let mut b = Vec::with_capacity(slice.len() * 4);
            for &x in slice {
                b.extend_from_slice(&x.to_le_bytes());
            }
            std::fs::write(format!("{dump_dir}/{fname}"), &b).unwrap();
        }
    }

    // Optional monotonic paced frame stream with newest-pending-frame replacement policy
    let mut stream_json = json!(null);
    let mut t_start_abs = 0.0f64;
    if fps > 0.0 && seconds > 0.0 {
        let bf16_vars = build_variants_bf16(&patches_bf16, tgt_h * tgt_w, vis.cfg.patch_in_cols, tgt_w, alternate_inputs);
        let f32_vars = build_variants_f32(&bf16_vars, &pv, alternate_inputs);
        let period_s = 1.0 / fps;
        let total_frames = (seconds * fps).round() as usize;
        println!("READY run_id={run_id} mono={:.6}", clock_monotonic_s());
        t_start_abs = if !start_file.is_empty() {
            wait_start_file(&start_file, &run_id, 240.0).unwrap_or_else(|e| {
                eprintln!("minicpm-vit: {e}");
                std::process::exit(1);
            })
        } else {
            clock_monotonic_s()
        };
        println!("pacing stream: {total_frames} frames @ {fps:.2} fps ({seconds:.1} s) policy=newest_pending...");

        let mut records: Vec<serde_json::Value> = Vec::with_capacity(total_frames);
        let mut next_frame = 0usize;
        let mut pending: Option<(usize, f64)> = None;
        let mut late_or_dropped = 0usize;

        let enqueue = |now_abs: f64, next_f: &mut usize, pend: &mut Option<(usize, f64)>, recs: &mut Vec<serde_json::Value>, late_c: &mut usize| {
            while *next_f < total_frames {
                let due_abs = t_start_abs + (*next_f as f64) * period_s;
                if due_abs <= now_abs {
                    if let Some((old_f, old_due_abs)) = pend.take() {
                        *late_c += 1;
                        recs.push(json!({
                            "frame": old_f,
                            "due_ms": (old_due_abs - t_start_abs) * 1e3,
                            "abs_release_mono": old_due_abs,
                            "abs_start_mono": null,
                            "abs_done_mono": null,
                            "start_ms": null,
                            "done_ms": null,
                            "exec_ms": null,
                            "e2e_from_due_ms": null,
                            "late_or_dropped": true,
                            "status": "dropped_replaced",
                        }));
                    }
                    *pend = Some((*next_f, due_abs));
                    *next_f += 1;
                } else {
                    break;
                }
            }
        };

        while next_frame < total_frames || pending.is_some() {
            let now_abs = clock_monotonic_s();
            enqueue(now_abs, &mut next_frame, &mut pending, &mut records, &mut late_or_dropped);
            if let Some((f_idx, due_abs)) = pending.take() {
                let arrive_abs = clock_monotonic_s();
                let vi_b = f_idx % bf16_vars.len();
                let vi_f = f_idx % f32_vars.len();
                let c = run_once(&backend, &f32_vars[vi_f], &bf16_vars[vi_b], false);
                let done_abs = clock_monotonic_s();
                let e2e_ms = (done_abs - due_abs) * 1e3;
                let exec_ms = (done_abs - arrive_abs) * 1e3;
                let fin_ok = c.resampler_out.iter().all(|v| v.is_finite());
                let late = (!fin_ok) || (e2e_ms > period_s * 1e3);
                if late {
                    late_or_dropped += 1;
                }
                records.push(json!({
                    "frame": f_idx,
                    "variant_id": vi_b,
                    "due_ms": (due_abs - t_start_abs) * 1e3,
                    "arrive_ms": (arrive_abs - t_start_abs) * 1e3,
                    "start_ms": (arrive_abs - t_start_abs) * 1e3,
                    "done_ms": (done_abs - t_start_abs) * 1e3,
                    "abs_release_mono": due_abs,
                    "abs_start_mono": arrive_abs,
                    "abs_done_mono": done_abs,
                    "exec_ms": exec_ms,
                    "e2e_from_due_ms": e2e_ms,
                    "late_or_dropped": late,
                    "status": if !fin_ok { "failed" } else if late { "late" } else { "on_time" },
                    "blake3_16": &hash_f32_slice(&c.resampler_out)[..16],
                    "stage_ms": {
                        "embed": c.stage_ms.embed_ms, "pre": c.stage_ms.layers_pre_ms,
                        "merger": c.stage_ms.merger_ms, "post": c.stage_ms.layers_post_ms,
                        "post_ln": c.stage_ms.post_ln_ms, "resampler": c.stage_ms.resampler_ms,
                        "total": c.stage_ms.total_ms,
                    }
                }));
                continue;
            }
            if next_frame < total_frames {
                let due_abs = t_start_abs + (next_frame as f64) * period_s;
                let rem = due_abs - clock_monotonic_s();
                if rem > 0.0 {
                    std::thread::sleep(Duration::from_secs_f64(rem.min(0.01)));
                }
            }
        }
        records.sort_by_key(|r| r["frame"].as_u64().unwrap_or(0));
        let mut e2es: Vec<f64> = records.iter().filter_map(|r| r["e2e_from_due_ms"].as_f64()).collect();
        e2es.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = e2es.get(e2es.len() / 2).copied();
        let p95 = e2es.get(((e2es.len() as f64 * 0.95) as usize).min(e2es.len().saturating_sub(1))).copied();
        let worst = e2es.last().copied();
        println!("stream done: {total_frames} frames, late_or_dropped={late_or_dropped}, e2e p50={p50:?} p95={p95:?} max={worst:?}");
        stream_json = json!({
            "policy": "newest_pending",
            "fps": fps,
            "seconds": seconds,
            "total_frames": total_frames,
            "late_or_dropped": late_or_dropped,
            "e2e_p50_ms": p50,
            "e2e_p95_ms": p95,
            "e2e_max_ms": worst,
            "frames": records,
        });
    }

    if !json_out.is_empty() {
        let doc = json!({
            "run_id": run_id,
            "t_start_abs": t_start_abs,
            "backend": backend,
            "threads": threads,
            "insert_after": insert_after,
            "round_bf16": round_bf16,
            "alternate_inputs": alternate_inputs,
            "load_ms": load_ms,
            "tgt_sizes": [tgt_h, tgt_w],
            "all_pass": all_pass,
            "repeatable": repeatable,
            "run_ms": run_ms,
            "checkpoints": stats_json,
            "stream": stream_json,
        });
        std::fs::write(&json_out, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
    }

    if !all_pass {
        std::process::exit(1);
    }
}
