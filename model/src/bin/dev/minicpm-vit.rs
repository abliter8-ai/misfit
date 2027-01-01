//! minicpm-vit - standalone MiniCPM-o 5.5 BF16 vision + merger + resampler fixture runner.
//!
//! Kept independent of chat so numerical parity, repeatability, HIP control, and XDNA 2 candidates can be validated
//! directly against frozen `golden_vision_ref.safetensors` outputs before adding a serving vision head.

use model::vision::minicpm::{
    CpuMode, MiniCpmVision, VisionCheckpoints, accept_checkpoint, compare_slices, hash_f32_slice,
};
use model::vision::minicpm_pack::SafetensorsFile;
use serde_json::json;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "usage: minicpm-vit --pack <vision.faf> --ref <golden_vision_ref.safetensors> \
         [--backend cpu-scalar|cpu|hip] [--threads N] [--insert-after 5|6] [--round-bf16] \
         [--repeat N] [--fps F --seconds S] [--dump-dir <dir>] [--json-out <file>]"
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
    let mut fps = 0.0f64;
    let mut seconds = 0.0f64;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pack" => {
                pack_path = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--ref" => {
                ref_path = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--backend" => {
                backend = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--threads" => {
                threads = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0);
                i += 2;
            }
            "--insert-after" => {
                insert_after = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(6);
                i += 2;
            }
            "--round-bf16" => {
                round_bf16 = true;
                i += 1;
            }
            "--repeat" => {
                repeat = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(1).max(1);
                i += 2;
            }
            "--fps" => {
                fps = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                i += 2;
            }
            "--seconds" => {
                seconds = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(0.0);
                i += 2;
            }
            "--dump-dir" => {
                dump_dir = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--json-out" => {
                json_out = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            other => {
                eprintln!("unknown arg: {other}");
                usage();
            }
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
         tgt_sizes=({tgt_h},{tgt_w}) pixel_values={pv_shape:?} backend={backend} insert_after={insert_after} round_bf16={round_bf16}",
        vis.cfg.depth,
        vis.cfg.hidden_size,
        vis.cfg.num_heads,
        vis.cfg.intermediate_size,
        vis.cfg.merger_ffn_size,
        vis.cfg.out_hidden_size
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
    let mut run_once = |b: &str, want_inter: bool| -> VisionCheckpoints {
        match b {
            "cpu-scalar" => vis
                .forward_cpu(&pv, tgt_h, tgt_w, CpuMode::Scalar, insert_after, round_bf16)
                .unwrap_or_else(|e| panic!("{e}")),
            "cpu" => vis
                .forward_cpu(&pv, tgt_h, tgt_w, CpuMode::Fast, insert_after, round_bf16)
                .unwrap_or_else(|e| panic!("{e}")),
            "hip" => {
                #[cfg(feature = "hip")]
                {
                    vis.forward_hip_with(
                        hip_ctx.as_mut().unwrap(),
                        &patches_bf16,
                        tgt_h,
                        tgt_w,
                        insert_after,
                        round_bf16,
                        want_inter,
                    )
                    .unwrap_or_else(|e| panic!("{e}"))
                }
                #[cfg(not(feature = "hip"))]
                {
                    let _ = want_inter;
                    eprintln!("minicpm-vit: backend=hip requires --features hip");
                    std::process::exit(2);
                }
            }
            other => {
                let _ = want_inter;
                eprintln!("minicpm-vit: unsupported backend {other}");
                std::process::exit(2);
            }
        }
    };
    let _ = &patches_bf16;

    // Warm/parity run(s)
    let mut hashes = Vec::new();
    let mut run_ms = Vec::new();
    let mut last_ck: Option<VisionCheckpoints> = None;
    for r in 0..repeat {
        let ck = run_once(&backend, true);
        let h = hash_f32_slice(&ck.resampler_out);
        println!(
            "run {}/{repeat}: total={:.2} ms (embed={:.2} pre={:.2} merger={:.2} post={:.2} post_ln={:.2} resamp={:.2}) blake3={}",
            r + 1,
            ck.stage_ms.total_ms,
            ck.stage_ms.embed_ms,
            ck.stage_ms.layers_pre_ms,
            ck.stage_ms.merger_ms,
            ck.stage_ms.layers_post_ms,
            ck.stage_ms.post_ln_ms,
            ck.stage_ms.resampler_ms,
            &h[..16]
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
            len = s.len,
            cos = s.cosine,
            l2 = s.rel_l2,
            mx = s.max_abs,
            nf = s.non_finite,
            b3 = &s.sha256_hex[..16]
        );
        stats_json.push(json!({
            "name": s.name,
            "len": s.len,
            "cosine": s.cosine,
            "rel_l2": s.rel_l2,
            "max_abs": s.max_abs,
            "non_finite": s.non_finite,
            "blake3": s.sha256_hex,
            "pass": ok,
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

    // Optional monotonic paced frame stream (for paired GPU-contention trials)
    let mut stream_json = json!(null);
    if fps > 0.0 && seconds > 0.0 {
        let period_s = 1.0 / fps;
        let total_frames = (seconds * fps).round() as usize;
        println!("pacing stream: {total_frames} frames @ {fps:.2} fps ({seconds:.1} s)...");
        let t_start = Instant::now();
        let mut records = Vec::with_capacity(total_frames);
        let mut late_frames = 0usize;
        for f_idx in 0..total_frames {
            let due_s = f_idx as f64 * period_s;
            let now_s = t_start.elapsed().as_secs_f64();
            if due_s > now_s {
                std::thread::sleep(std::time::Duration::from_secs_f64(due_s - now_s));
            }
            let arrive_s = t_start.elapsed().as_secs_f64();
            let c = run_once(&backend, false);
            let done_s = t_start.elapsed().as_secs_f64();
            let e2e_ms = (done_s - due_s) * 1e3;
            let exec_ms = (done_s - arrive_s) * 1e3;
            let late = (done_s - due_s) > period_s;
            if late {
                late_frames += 1;
            }
            records.push(json!({
                "frame": f_idx,
                "due_ms": due_s * 1e3,
                "arrive_ms": arrive_s * 1e3,
                "done_ms": done_s * 1e3,
                "exec_ms": exec_ms,
                "e2e_from_due_ms": e2e_ms,
                "late_or_dropped": late,
                "blake3_16": &hash_f32_slice(&c.resampler_out)[..16],
                "stage_ms": {
                    "embed": c.stage_ms.embed_ms,
                    "pre": c.stage_ms.layers_pre_ms,
                    "merger": c.stage_ms.merger_ms,
                    "post": c.stage_ms.layers_post_ms,
                    "post_ln": c.stage_ms.post_ln_ms,
                    "resampler": c.stage_ms.resampler_ms,
                    "total": c.stage_ms.total_ms,
                }
            }));
        }
        let mut e2es: Vec<f64> = records.iter().map(|r| r["e2e_from_due_ms"].as_f64().unwrap()).collect();
        e2es.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let p50 = e2es[e2es.len() / 2];
        let p95 = e2es[((e2es.len() as f64 * 0.95) as usize).min(e2es.len() - 1)];
        let worst = *e2es.last().unwrap();
        println!(
            "stream done: {total_frames} frames, late_or_dropped={late_frames}, e2e p50={p50:.2} ms p95={p95:.2} ms max={worst:.2} ms"
        );
        stream_json = json!({
            "fps": fps,
            "seconds": seconds,
            "total_frames": total_frames,
            "late_or_dropped": late_frames,
            "e2e_p50_ms": p50,
            "e2e_p95_ms": p95,
            "e2e_max_ms": worst,
            "frames": records,
        });
    }

    if !json_out.is_empty() {
        let doc = json!({
            "backend": backend,
            "threads": threads,
            "insert_after": insert_after,
            "round_bf16": round_bf16,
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
