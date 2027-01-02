//! torc-run <model.torc> <tokens.int32> [n] [threads|auto] [dump=logits.f32]: decodes the tokens one by one and writes
//! each position's logits (float32 x n x n_vocab). This is the reference format that every other path is compared
//! against.

use model::plan::{Plans, conf};
use std::io::Write;
use std::time::Instant;

/// u32 values to the dump file in native byte order
fn put_u32s(d: &mut std::io::BufWriter<std::fs::File>, v: &[u32]) {
    use std::io::Write;
    for x in v {
        d.write_all(&x.to_ne_bytes()).unwrap();
    }
}

/// f32 slice as bytes for the dump file
fn bytemuck_cast(v: &[f32]) -> &[u8] {
    // SAFETY: f32 is 4 bytes, has no padding and is Copy; the slice's own length bounds the view, and it lives only as
    // long as the caller's slice
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// TORC_PROF: the phase tables as milliseconds per prompt token, for a prompt of np tokens just read.
fn prompt_phases(np: usize) {
    if !model::switches::on("TORC_PROF") {
        return;
    }
    for (name, phases, table) in model::phase_tables() {
        let parts: Vec<String> = phases
            .iter()
            .zip(table)
            .map(|(p, ns)| (p, ns.load(std::sync::atomic::Ordering::Relaxed)))
            .filter(|(_, ns)| *ns > 0)
            .map(|(p, ns)| format!("{p} {:.4}", ns as f64 / 1e6 / np as f64))
            .collect();
        if !parts.is_empty() {
            eprintln!("prefill ms per token {name}: {}", parts.join(", "));
        }
    }
}

/// The phase tables back to zero.
fn clear_phases() {
    for (_, _, table) in model::phase_tables() {
        for a in table {
            a.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

pub fn main() {
    model::set_npu_env();
    model::pool::timer_1ms_if_asked();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: misfit-run <model.torc> <tokens.int32> [n] [threads|auto] [dump=logits.f32]");
        std::process::exit(2);
    }
    eprintln!("misfit-run: switches {}", model::switches::listed());
    match kernels::fitq2::backend_status() {
        Ok(info) => {
            if model::switches::given("TORC_HIP")
                || model::switches::given("TORC_FITQ2_BACKEND")
                || info.selected == kernels::fitq2::Fitq2Backend::Hip
                || info.fallback_reason.is_some()
            {
                let mut line = format!("misfit-run: fitq2 backend={}", info.selected.name());
                if let Some(arch) = info.hip_arch.as_deref() {
                    line.push_str(&format!(" arch={arch}"));
                }
                if let Some(dev) = info.hip_device_name.as_deref() {
                    line.push_str(&format!(" device=\"{dev}\""));
                }
                if let Some(why) = info.fallback_reason.as_deref() {
                    line.push_str(&format!(" fallback=\"{why}\""));
                }
                eprintln!("{line}");
            }
        }
        Err(msg) => {
            eprintln!("misfit-run: fitq2 backend error: {msg}");
            std::process::exit(2);
        }
    }
    let dump = args.iter().find_map(|a| a.strip_prefix("dump="));
    // block=N: read the tokens in blocks of N (Model::prefill, with every position's logits) rather than one by one.
    // Unset, a run that only needs the last row's logits reads the way the server does, with its block (TORC_BLOCK,
    // else the tuned value, else the rule: 512 on one machine's CPU); block=1 asks for the token-by-token read
    let block: usize = args.iter().find_map(|a| a.strip_prefix("block=")).and_then(|v| v.parse().ok()).unwrap_or(0);
    // the positional arguments are what is left once the name=value options and the flags are taken out
    const OPTIONS: [&str; 20] = [
        "dump=",
        "block=",
        "reads=",
        "spec=",
        "gen=",
        "mtp=",
        "plan=",
        "ref=",
        "serve-ep=",
        "serve-pipe=",
        "ctx=",
        "dflash=",
        "dmax=",
        "dwin=",
        "dconf=",
        "dflash-dump=",
        "bench-batch=",
        "threads=",
        "embed=",
        "planes=",
    ];
    const FLAGS: [&str; 7] = ["nologits", "warmup", "pipespec", "lastlogits", "klayall", "serve-tp", "serve-units"];
    let pos: Vec<&String> =
        args.iter().filter(|a| !OPTIONS.iter().any(|o| a.starts_with(o)) && !FLAGS.contains(&a.as_str())).collect();
    // a pipeline, TP, batch-bench, unit-stream, or expert worker reads no tokens, so the tokens file may be left out
    let serving = args.iter().any(|a| {
        a.starts_with("serve-pipe=")
            || a.starts_with("serve-ep=")
            || a == "serve-tp"
            || a == "serve-units"
            || a.starts_with("bench-batch=")
    });
    // an Inkling 2 file: a pipeline worker runs Inkling's own forward pass (below)
    let arch_name = pos.first().and_then(|p| {
        format::read::Model::open(p)
            .ok()
            .and_then(|f| format::meta::Meta::parse(&f.metadata).ok())
            .and_then(|mm| mm.str("general.architecture").map(str::to_string))
    });
    let inkling = arch_name.as_deref() == Some("inkling2_loop");
    let nemochonk = arch_name.as_deref() == Some("nemochonk");
    if serving {
        // Ctrl+C and the like: the main machine's connection and the NPU are let go (stop.rs)
        model::stop::install(|| true);
    }
    // a pipeline worker loads ahead only its own layers (pipe::own_layers), so it says so before the model loads.
    // Not Inkling's: own_layers counts layers by the qwen engine's split, and Inkling's split counts layer passes
    // (its machines take TORC_CACHE_LAYERS when they need a share, as one machine does)
    if args.iter().any(|a| a.starts_with("serve-pipe=")) && !inkling && !nemochonk {
        model::pipe::set_worker();
        // its NPU's hot experts come from this machine's usage of its own layers, as torc-server's do
        model::npu::own_usage(true);
    }
    let raw = match pos.get(1) {
        Some(p) => std::fs::read(p).unwrap_or_else(|e| {
            eprintln!("cannot read the tokens file {p}: {e}");
            std::process::exit(2)
        }),
        None if serving => Vec::new(),
        None => {
            eprintln!("usage: misfit-run <model.torc> <tokens.int32> [n] [threads] [options]");
            std::process::exit(2)
        }
    };
    let mut tokens: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    if let Some(n) = pos.get(2).and_then(|s| s.parse::<usize>().ok()) {
        tokens.truncate(n);
    }
    // threads: a number, or auto (the default) for every logical CPU of the fastest core class
    let asked: usize = args
        .iter()
        .find_map(|a| a.strip_prefix("threads="))
        .and_then(|v| v.parse().ok())
        .or_else(|| pos.get(3).and_then(|s| s.parse().ok()))
        .unwrap_or(0);
    let threads = model::pool::init(asked).threads as i32;
    eprintln!("threads: {threads}{}", if asked == 0 { " (auto: the fastest cores)" } else { "" });
    let t0 = Instant::now();
    // ctx=N: the context (falls back to TORC_CTX, else 4096). A TP/pipeline worker needs the main machine's context.
    let n_ctx = args
        .iter()
        .find_map(|a| a.strip_prefix("ctx="))
        .and_then(|v| v.parse::<u32>().ok())
        .or_else(|| model::switches::num::<u32>("TORC_CTX"))
        .unwrap_or(4096);
    // serve-pipe=PORT on an Inkling 2 file: the worker runs Inkling's own forward pass over the same pipeline
    // (models/inkling/pipe.rs)
    if let Some(port) = args.iter().find_map(|a| a.strip_prefix("serve-pipe=")).and_then(|v| v.parse::<u16>().ok())
        && inkling
    {
        let mut m = model::models::inkling::inkling::Ink::load(pos[0], n_ctx).unwrap_or_else(|e| {
            eprintln!("misfit-run: {e}");
            std::process::exit(1)
        });
        if let Err(e) = model::models::inkling::pipe::serve(&mut m, port) {
            eprintln!("misfit-run: {e}");
        }
        return;
    }
    if let Some(port) = args.iter().find_map(|a| a.strip_prefix("serve-pipe=")).and_then(|v| v.parse::<u16>().ok())
        && nemochonk
    {
        let mut m = model::models::nemochonk::nemochonk::Nemo::load(pos[0], n_ctx).unwrap_or_else(|e| {
            eprintln!("misfit-run: {e}");
            std::process::exit(1)
        });
        if let Err(e) = model::models::nemochonk::pipe::serve(&mut m, port) {
            eprintln!("misfit-run: {e}");
        }
        return;
    }
    if nemochonk && let Some(spec) = args.iter().find_map(|a| a.strip_prefix("bench-batch=")) {
        // bench-batch=B1,B2,...:STEPS — true concurrent multi-slot batched decode benchmark + B=1 parity check!
        let (bs_str, steps_str) = spec.split_once(':').unwrap_or((spec, "48"));
        let steps: usize = steps_str.parse().unwrap_or(48);
        let bs: Vec<usize> = bs_str.split(',').filter_map(|s| s.parse::<usize>().ok()).filter(|&b| b >= 1).collect();
        let mut m = match model::models::nemochonk::nemochonk::Nemo::load(pos[0], n_ctx) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("misfit-run: {e}");
                std::process::exit(1);
            }
        };
        let tok = model::tok::Tokenizer::open(pos[0]).expect("tokenizer");
        let prompts = [
            "<s>[INST]Explain how RDMA Write bypasses the remote CPU and OS kernel in three sentences.[/INST]",
            "<s>[INST]Write a clean Rust function that computes dot product of two i8 slices.[/INST]",
            "<s>[INST]List four key architectural advantages of Snapdragon Oryon ARMv8.6 cores.[/INST]",
            "<s>[INST]Compare 2-rail USB4 RDMA against TCP sockets for 2-box tensor parallelism.[/INST]",
            "<s>[INST]Summarize the memory bandwidth roofline of sparse MoE decoding.[/INST]",
            "<s>[INST]Explain why hugepages reduce TLB misses during long-context inference.[/INST]",
            "<s>[INST]Describe how speculative decoding verifies multiple draft tokens in one pass.[/INST]",
            "<s>[INST]Give a concise overview of Gated Delta Product linear attention.[/INST]",
        ];
        let mut enc: Vec<Vec<u32>> = prompts.iter().map(|p| tok.encode(p, true).unwrap_or_else(|_| vec![1, 2])).collect();
        // Normalize all prompts to same token length so step-0 starts cleanly in lockstep
        let plen = enc.iter().map(|v| v.len()).min().unwrap_or(8);
        for v in &mut enc {
            v.truncate(plen);
        }
        let max_b = bs.iter().copied().max().unwrap_or(4).min(enc.len());
        m.ensure_slots(max_b, n_ctx.min(4096));
        let mut ref_slot0: Vec<u32> = Vec::new();
        for &b in &bs {
            let b = b.min(enc.len());
            for s in 0..b {
                m.reset_slot(s);
            }
            let slot_ids: Vec<usize> = (0..b).collect();
            let mut cur_toks: Vec<u32> = vec![0; b];
            // Prefill each slot token-by-token (short ~20-tok prompt) using batched slots so both ranks stay in sync
            for p in 0..plen {
                let step_toks: Vec<u32> = (0..b).map(|s| enc[s][p]).collect();
                let step_pos: Vec<u32> = vec![p as u32; b];
                cur_toks = m.forward_batch_slots(&slot_ids, &step_toks, &step_pos, n_ctx.min(4096)).expect("prefill batch");
            }
            // Timed concurrent decode across all B independent chats!
            let _ = model::tp::TpComm::prof_summary_and_reset();
            let t0 = Instant::now();
            let mut gen0: Vec<u32> = Vec::with_capacity(steps);
            gen0.push(cur_toks[0]);
            for st in 0..steps {
                let step_pos: Vec<u32> = vec![(plen + st) as u32; b];
                cur_toks = m.forward_batch_slots(&slot_ids, &cur_toks, &step_pos, n_ctx.min(4096)).expect("decode batch");
                gen0.push(cur_toks[0]);
            }
            let dt = t0.elapsed().as_secs_f64();
            let total_toks = b * steps;
            let agg_tps = total_toks as f64 / dt;
            let per_tps = steps as f64 / dt;
            let (syncs, bytes, wms, _) = model::tp::TpComm::prof_summary_and_reset();
            if b == 1 {
                ref_slot0 = gen0.clone();
            }
            let parity = if ref_slot0.is_empty() {
                "ref".to_string()
            } else {
                let mcnt = ref_slot0.iter().zip(&gen0).take_while(|(a, b)| a == b).count();
                format!("{mcnt}/{}", ref_slot0.len())
            };
            println!(
                "BATCH_BENCH B={b} steps={steps} wall={dt:.3}s agg_tps={agg_tps:.2} per_stream_tps={per_tps:.2} ms_per_step={:.2} tp_syncs={syncs} tp_wait_ms={wms:.1} wire_mb={:.2} slot0_parity={parity}",
                dt * 1e3 / steps as f64,
                bytes as f64 / 1048576.0,
            );
        }
        return;
    }
    if inkling && args.iter().any(|a| a == "serve-tp") {
        let mut m = match model::models::inkling::inkling::Ink::load(pos[0], n_ctx) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("misfit-run: {e}");
                std::process::exit(1);
            }
        };
        let res = m.serve_tp_worker();
        drop(m);
        model::npu::close();
        if let Err(e) = res {
            eprintln!("misfit-run: {e}");
            std::process::exit(1);
        }
        return;
    }
    if nemochonk && args.iter().any(|a| a == "serve-tp") {
        let mut m = match model::models::nemochonk::nemochonk::Nemo::load(pos[0], n_ctx) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("misfit-run: {e}");
                std::process::exit(1);
            }
        };
        let res = m.serve_tp_worker();
        drop(m);
        model::npu::close();
        if let Err(e) = res {
            eprintln!("misfit-run: {e}");
            std::process::exit(1);
        }
        return;
    }
    if nemochonk {
        let mut m = match model::models::nemochonk::nemochonk::Nemo::load(pos[0], n_ctx) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("misfit-run: {e}");
                std::process::exit(1);
            }
        };
        let nv = m.n_vocab();
        let blk = if block == 0 { 1 } else { block.min(model::models::nemochonk::nemochonk::BLOCK_MAX) };
        eprintln!("loaded {} (nemochonk, {} layers, vocab {nv}) in {:.1} s", pos[0], m.h.n_layer, t0.elapsed().as_secs_f64());
        let mut out = dump.map(|p| {
            std::io::BufWriter::new(std::fs::File::create(p).unwrap_or_else(|e| {
                eprintln!("misfit-run: cannot create {p}: {e}");
                std::process::exit(1);
            }))
        });
        let mut lg = vec![0.0f32; blk * nv];
        let mut last_row = vec![0.0f32; nv];
        let tf = Instant::now();
        let mut pos0 = 0usize;
        for chunk in tokens.chunks(blk) {
            let need = chunk.len() * nv;
            if let Err(e) = m.forward(chunk, pos0 as u32, &mut lg[..need], true) {
                eprintln!("misfit-run: forward failed at pos {pos0}: {e}");
                std::process::exit(1);
            }
            if let Some(w) = out.as_mut() {
                w.write_all(bytemuck_cast(&lg[..need])).unwrap_or_else(|e| {
                    eprintln!("misfit-run: write dump failed: {e}");
                    std::process::exit(1);
                });
            }
            let off = (chunk.len() - 1) * nv;
            last_row.copy_from_slice(&lg[off..off + nv]);
            pos0 += chunk.len();
        }
        if let Some(mut w) = out {
            w.flush().unwrap_or_else(|e| {
                eprintln!("misfit-run: flush dump failed: {e}");
                std::process::exit(1);
            });
        }
        let s = tf.elapsed().as_secs_f64();
        let top = last_row
            .iter()
            .enumerate()
            .fold((0usize, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
        eprintln!("last: top {} ({:.4})", top.0, top.1);
        eprintln!("{} tokens in blocks of {blk}: {s:.2} s = {:.1} tok/s", tokens.len(), tokens.len() as f64 / s.max(1e-9));
        #[cfg(feature = "hip")]
        if model::switches::num::<u32>("TORC_HIP_PROF").unwrap_or(0) > 0
            && let Some(line) = kernels::hip::prof_summary_and_reset()
        {
            eprintln!("{line}");
        }
        drop(m);
        return;
    }
    let mut m = match model::Model::load(pos[0], n_ctx) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("misfit-run: {e}");
            std::process::exit(1);
        }
    };
    let nv = m.n_vocab().expect("vocab");
    eprintln!("loaded {} ({} layers, vocab {nv}) in {:.1} s", pos[0], m.h.n_layer, t0.elapsed().as_secs_f64());
    // klayall: every layer's experts laid out now, as torc-server does at load, so a profile's first blocks don't pay
    // for the layout (each layer's first use otherwise lays it out, inside the MoE "jobs" phase)
    if args.iter().any(|a| a == "klayall") {
        match m.w.klay_all_now() {
            Ok(s) if s > 0.0 => eprintln!("klay: every layer laid out at load in {s:.1} s"),
            Ok(_) => {}
            Err(e) => {
                eprintln!("misfit-run: {e}");
                std::process::exit(1);
            }
        }
    }
    // serve-ep=PORT: this machine is the other half of a two-machine prompt (ep.rs) and serves experts until it is
    // stopped
    if let Some(port) = args.iter().find_map(|a| a.strip_prefix("serve-ep=")).and_then(|v| v.parse::<u16>().ok()) {
        if let Err(e) = model::ep::serve(&m.w, port) {
            eprintln!("misfit-run: {e}");
        }
        return;
    }
    // serve-pipe=PORT: this machine runs the second half of the layers of a two-machine pipeline (pipe.rs) until it is
    // stopped
    if let Some(port) = args.iter().find_map(|a| a.strip_prefix("serve-pipe=")).and_then(|v| v.parse::<u16>().ok()) {
        if let Err(e) = model::pipe::serve(&mut m, port) {
            eprintln!("misfit-run: {e}");
        }
        return;
    }
    if args.iter().any(|a| a == "serve-units") {
        let blk = if block > 0 { block } else { model::tune::block() };
        if let Err(e) = serve_units(&mut m, nv, n_ctx, blk) {
            eprintln!("misfit-run serve-units: {e}");
            std::process::exit(1);
        }
        return;
    }
    let embed_args: Vec<&str> = args.iter().filter_map(|a| a.strip_prefix("embed=")).collect();
    if !embed_args.is_empty() {
        let dm = m.h.d_model as usize;
        let np = tokens.len();
        let mut spans: Vec<(u32, Vec<f32>)> = Vec::with_capacity(embed_args.len());
        for spec in embed_args {
            let (start_s, path) = spec.split_once(':').unwrap_or_else(|| {
                eprintln!("misfit-run: invalid embed= spec '{spec}' (expected start:path.f32)");
                std::process::exit(2);
            });
            let start: u32 = start_s.parse().unwrap_or_else(|_| {
                eprintln!("misfit-run: invalid embed start '{start_s}'");
                std::process::exit(2);
            });
            let rows = load_f32_rows(path, dm).unwrap_or_else(|e| {
                eprintln!("misfit-run: {e}");
                std::process::exit(2);
            });
            let n_rows = rows.len() / dm;
            if start as usize + n_rows > np {
                eprintln!("misfit-run: embed span {start}+{n_rows} exceeds prompt len {np}");
                std::process::exit(2);
            }
            spans.push((start, rows));
        }
        let planes: Vec<[u32; 4]> = if let Some(p_path) = args.iter().find_map(|a| a.strip_prefix("planes=")) {
            let raw_p = std::fs::read(p_path).unwrap_or_else(|e| {
                eprintln!("misfit-run: cannot read planes file {p_path}: {e}");
                std::process::exit(2);
            });
            if raw_p.len() != np * 16 {
                eprintln!("misfit-run: planes file size {} != expected {} ({np} * 16)", raw_p.len(), np * 16);
                std::process::exit(2);
            }
            raw_p
                .chunks_exact(16)
                .map(|c| {
                    [
                        u32::from_le_bytes(c[0..4].try_into().unwrap()),
                        u32::from_le_bytes(c[4..8].try_into().unwrap()),
                        u32::from_le_bytes(c[8..12].try_into().unwrap()),
                        u32::from_le_bytes(c[12..16].try_into().unwrap()),
                    ]
                })
                .collect()
        } else {
            (0..np).map(|p| [p as u32; 4]).collect()
        };
        if let Err(e) = m.set_vision(spans, Vec::new(), planes) {
            eprintln!("misfit-run: set_vision failed: {e}");
            std::process::exit(1);
        }
    }
    let mut out = dump.map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("dump file")));
    // gen=N [mtp=D]: greedy generation of N tokens after the prompt (the n tokens read), either plain (one decode per
    // token) or with D drafts a pass from the MTP block, each pass verified by one exact block. The ids must be the
    // same either way; they are printed as a hash and the first few.
    if let Some(ng) = args.iter().find_map(|a| a.strip_prefix("gen=")).and_then(|v| v.parse::<usize>().ok()) {
        // at most 16 drafts a pass (the size of the planner's table in model::plan, and torc-server's limit)
        let d =
            args.iter().find_map(|a| a.strip_prefix("mtp=")).and_then(|v| v.parse::<usize>().ok()).unwrap_or(0).min(16);
        // plan=1: d is a ceiling, and the draft planner (model::plan::DraftPlan) picks each pass's drafts (0..=d).
        let planned = args.iter().any(|a| a == "plan=1");
        // the chain steps' total time and count without the planner (TORC_PLANLOG)
        let (mut chain_secs, mut chain_steps) = (0.0f64, 0usize);
        let mut pj: Box<dyn Plans> = model::plan::planner();
        let bins = model::switches::get("TORC_DRAFTS");
        if let (true, Some(f)) = (planned, &bins) {
            pj.load(f);
        }
        // TORC_PLANLOG=1: one line a pass (drafts offered, taken and kept, its time, and the costs it was planned on)
        let planlog = model::switches::on("TORC_PLANLOG");
        let mut plog: Vec<String> = Vec::new();
        let argmax = model::ops::argmax;
        let np = tokens.len();
        // a hidden row: d_model wide, or the streams (hc x d_model) for qwen4exp's MTP block
        let dm = m.hidden_width();
        // warmup: an untimed plain generation of the same prompt and length, then a reset to the zero state. The expert
        // cache keeps what that pass loaded, so both timed runs start from the same, already warm, cache
        if args.iter().any(|a| a == "warmup") {
            let tw = Instant::now();
            let mut lw = vec![0.0f32; np * nv];
            m.prefill(&tokens, 0, &mut lw).expect("warm-up prefill");
            let mut tk = argmax(&lw[(np - 1) * nv..np * nv]) as u32;
            let mut l1 = vec![0.0f32; nv];
            for i in 0..ng {
                m.decode(tk, (np + i) as u32, &mut l1).expect("warm-up decode");
                tk = argmax(&l1) as u32;
            }
            m.clear_states();
            eprintln!("warm-up generation: {:.2} s", tw.elapsed().as_secs_f64());
        }
        // dflash=<draft.torc> [dmax=K] [dwin=W]: the DFlash drafter instead of the MTP block (dflash.rs). It reads
        // the main model's layer inputs, so capture starts before the prompt is read; every prompt row is injected
        // once, and each pass's kept rows after its verify. dwin caps the draft's KV cache to the W most recent
        // rows (the whole context by default). dconf cuts a pass's proposal tail at the first draft the drafter
        // itself scores under that softmax confidence (0 = off), so a doubtful pass verifies fewer wasted rows.
        let dpath = args.iter().find_map(|a| a.strip_prefix("dflash="));
        let dwin = args
            .iter()
            .find_map(|a| a.strip_prefix("dwin="))
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(n_ctx as usize);
        let dconf: f32 = args.iter().find_map(|a| a.strip_prefix("dconf=")).and_then(|v| v.parse().ok()).unwrap_or(0.0);
        let mut df =
            dpath.map(|p| model::models::qwen::dflash::Dflash::load(p, n_ctx as usize, dwin).expect("dflash draft"));
        if let Some(df) = df.as_ref() {
            m.dflash_capture(&df.target_layers, df.window_cap());
        }
        // lastlogits: read the prompt as the server reads it, in blocks of block= with no logits, then the last token
        // alone for its row. Otherwise the whole prompt is one block with every row's logits, and an 8k prompt then
        // holds 8 GB of logits. The ids are the same either way on the CPU, since a token's bits do not depend on its
        // block - with one exception: a KDA layer's chunked prefill (TORC_GDN_CHUNK) folds inside its chunk, so those
        // layers' bits do move with the block. It is off by default, which is why these two reads match
        // a gen run only needs the last row's logits: reading the prompt the way the server does (blocks with no
        // logits, then the last token alone) keeps an 8k+ prompt from paying a full head GEMM per row. dflash
        // capture fires per block, so the feature rows come out the same either way
        let last = (args.iter().any(|a| a == "lastlogits") || ng > 0) && np > 1;
        // unset, that read uses the server's block: an unset block here meant one token at a time, which costs an 8k
        // prompt twice its time and keeps every chunked prefill kernel out of the run
        let blk = if block > 0 { block } else { model::tune::block() };
        let mut lg = vec![0.0f32; if last { nv } else { np * nv }];
        // reads=N: the prompt read N times in this process, each from the zero state and each timed (the first also
        // pays for what a load leaves to the first use); the last one is the read the reply goes on from
        let reads: usize = args.iter().find_map(|a| a.strip_prefix("reads=")).and_then(|v| v.parse().ok()).unwrap_or(1);
        for r in 1..reads.max(1) {
            clear_phases();
            let tp = Instant::now();
            let one = if last {
                m.prefill_blocks(&tokens[..np - 1], blk, false, &mut |_, _| {})
                    .and_then(|_| m.prefill(&tokens[np - 1..], (np - 1) as u32, &mut lg))
            } else {
                m.prefill(&tokens, 0, &mut lg)
            };
            if let Err(e) = one {
                eprintln!("prefill failed: {e}");
                std::process::exit(1);
            }
            let pf = tp.elapsed().as_secs_f64();
            eprintln!("read {r} of {reads}: prefill {np} tokens in {pf:.3} s = {:.0} tok/s", np as f64 / pf);
            prompt_phases(np);
            m.clear_states();
        }
        clear_phases();
        // with MTP, log the prompt's hidden rows as the server does (its MTP start reads them)
        if last && d > 0 {
            m.log_hidden();
        }
        let tp = Instant::now();
        let read = if last {
            m.prefill_blocks(&tokens[..np - 1], blk, false, &mut |_, _| {})
                .and_then(|_| m.prefill(&tokens[np - 1..], (np - 1) as u32, &mut lg))
        } else {
            m.prefill(&tokens, 0, &mut lg)
        };
        if let Err(e) = read {
            eprintln!("prefill failed: {e}");
            std::process::exit(1);
        }
        let pf = tp.elapsed().as_secs_f64();
        eprintln!("prefill {np} tokens in {pf:.3} s = {:.0} tok/s", np as f64 / pf);
        let lg_last = if last { 0 } else { (np - 1) * nv };
        // TORC_PIPE_PULL=1: the prompt on two machines and the reply on this one, with the worker's layer states pulled
        // back
        if model::switches::on("TORC_PIPE_PULL")
            && let Err(e) = m.pull_states(np)
        {
            eprintln!("pull failed: {e}");
            std::process::exit(1);
        }
        let mut t = argmax(&lg[lg_last..lg_last + nv]) as u32;
        let mut ids: Vec<u32> = Vec::with_capacity(ng + 16);
        // TORC_PROF: the phase tables still hold the prompt's work; print it before the reset (the decode report below
        // reads the same tables, from here on)
        prompt_phases(np);
        // from here on the profile tables hold the reply's work alone, without the prompt's
        m.prof = Default::default();
        for a in &model::pipe::TRIP {
            a.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        let cache0 = m.w.cache.as_ref().map(|c| c.stats());
        clear_phases();
        let mut t1 = Instant::now();
        let (mut passes, mut drafted, mut accepted) = (0usize, 0usize, 0usize);
        // passes and seconds by pass size; kept / verified by position in the chain
        let mut sizes = vec![(0usize, 0.0f64); d + 2];
        let mut at = vec![(0usize, 0usize); d];
        // pipespec: two machines as a layer pipeline, speculating. While the worker runs its half of token p, this
        // machine runs its half of the MTP block's draft for p + 1 inside a revertible step. When p's logits come back,
        // a right draft goes to the worker at once; a wrong one is dropped and the true token's half is run. The worker
        // only ever sees the true tokens, and the ids must equal those of plain gen.
        if let Some(df) = df.as_mut() {
            // one block pass proposes dmax tokens (at most the draft's block_size - 1 mask rows); the pass keeps the
            // greedy-matching prefix plus the verify block's own bonus token
            let max_k = df.max_draft();
            let kmax = args
                .iter()
                .find_map(|a| a.strip_prefix("dmax="))
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(max_k)
                .min(max_k);
            let kind = if df.is_dspark() {
                "dspark"
            } else if df.is_dflash2() {
                "dflash2"
            } else {
                "dflash"
            };
            eprintln!(
                "{kind}: {} draft layers, block {}, k={kmax}, features from layers {:?}",
                df.h.n_layer, df.block_size, df.target_layers
            );
            let f = m.dflash_features();
            // dflash-dump=PATH: the prompt's feature rows and the first two passes' rows, proposals and drafts, for
            // checking the draft block against an offline reference
            let mut dout = args
                .iter()
                .find_map(|a| a.strip_prefix("dflash-dump="))
                .map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("dflash dump")));
            if let Some(d) = dout.as_mut() {
                use std::io::Write;
                let nl = df.target_layers.len() as u32;
                let dmd = m.h.d_model as usize;
                let nr = f.len() / nl as usize / dmd;
                // a capped capture hands back only the window's tail: nr counts those rows, they sit at the end of
                // the prompt (positions np - nr..np)
                let hdr: [u32; 6] = [nr as u32, nl, m.h.d_model, m.h.n_rot, kmax as u32, df.block_size as u32];
                put_u32s(d, &hdr);
                d.write_all(bytemuck_cast(&f)).unwrap();
            }
            let nr = f.len() / (df.target_layers.len() * m.h.d_model as usize);
            df.inject(&f, nr, np - nr).expect("dflash prompt rows");
            t1 = Instant::now();
            let mut p = np; // position of t
            let mut vl: Vec<f32> = Vec::new();
            let (mut passes, mut drafted, mut accepted) = (0usize, 0usize, 0usize);
            // seconds spent in: the draft block, the verify with its commit, and the injection of the kept rows
            let mut tm = [0.0f64; 3];
            while ids.len() < ng {
                ids.push(t);
                let mut k = kmax.min((n_ctx as usize).saturating_sub(p + 1));
                passes += 1;
                let tk = Instant::now();
                let (mut drafts, confs) = df.propose(&m.w, t, p as u32, k, nv).expect("dflash propose");
                if dconf > 0.0 {
                    // the drafter's own softmax: from the first proposal it doubts onward, drop the tail - verifying
                    // a row the draft itself expects to miss is pure cost
                    if let Some(j) = confs.iter().position(|c| *c < dconf) {
                        drafts.truncate(j);
                    }
                    k = drafts.len();
                }
                tm[0] += tk.elapsed().as_secs_f64();
                let mut input = vec![t];
                input.extend_from_slice(&drafts);
                vl.resize(input.len() * nv, 0.0);
                let tk = Instant::now();
                m.verify(&input, p as u32, &mut vl).expect("verify");
                let mut acc = 0;
                while acc < k && argmax(&vl[acc * nv..(acc + 1) * nv]) as u32 == drafts[acc] {
                    acc += 1;
                }
                let bonus = argmax(&vl[acc * nv..(acc + 1) * nv]) as u32;
                m.commit(acc + 1);
                tm[1] += tk.elapsed().as_secs_f64();
                // the pass's kept rows go into the draft cache: the capture holds one input.len() row block per
                // feature layer, and the first acc + 1 rows of each are the kept positions
                let tk = Instant::now();
                let f = m.dflash_features();
                if let Some(d) = dout.as_mut() {
                    use std::io::Write;
                    if passes <= 2 {
                        let hdr: [u32; 3] = [p as u32, input.len() as u32, (acc + 1) as u32];
                        put_u32s(d, &hdr);
                        put_u32s(d, &input);
                        put_u32s(d, &drafts);
                        d.write_all(bytemuck_cast(&f)).unwrap();
                    }
                }
                let dmd = m.h.d_model as usize;
                let nf = df.target_layers.len();
                let mut kept = Vec::with_capacity(nf * (acc + 1) * dmd);
                for i in 0..nf {
                    for r in 0..acc + 1 {
                        kept.extend_from_slice(&f[i * input.len() * dmd + r * dmd..][..dmd]);
                    }
                }
                df.inject(&kept, acc + 1, 0).expect("dflash inject");
                tm[2] += tk.elapsed().as_secs_f64();
                drafted += k;
                accepted += acc;
                ids.extend_from_slice(&drafts[..acc]);
                p += acc + 1;
                t = bonus;
            }
            ids.truncate(ng);
            let inv = 1e3 / passes.max(1) as f64;
            eprintln!(
                "ms a pass: draft block {:.2}, verify and commit {:.2}, inject {:.2}",
                tm[0] * inv,
                tm[1] * inv,
                tm[2] * inv
            );
            eprintln!(
                "dflash: {passes} passes, {accepted} of {drafted} drafts kept ({:.0}%), {:.2} tokens a pass",
                100.0 * accepted as f64 / drafted.max(1) as f64,
                ng as f64 / passes.max(1) as f64
            );
        } else if args.iter().any(|a| a == "pipespec") {
            m.mtp_note(&tokens).expect("note");
            m.mtp_note(&[t]).expect("note");
            let mut rows: Vec<u32> = tokens[1..].to_vec();
            rows.push(t);
            let hid = m.hidden.clone();
            let mut dl = vec![0.0f32; m.draft_width()];
            let tm = Instant::now();
            m.mtp(&rows, &hid, 0, &mut dl).expect("mtp");
            eprintln!("mtp block over the prompt ({} rows): {:.3} s", rows.len(), tm.elapsed().as_secs_f64());
            t1 = Instant::now();
            let mut dft = m.draft_id(argmax(&dl));
            let mut p = np; // position of t
            let mut l1 = vec![0.0f32; nv];
            let st = m.half(t, p as u32).expect("half");
            m.half_send(t, p as u32, &st).expect("send");
            let (mut hit, mut tried) = (0usize, 0usize);
            // seconds spent: the draft's half, waiting for the reply, the true token's half after a miss, and the MTP
            // row
            let mut tm = [0.0f64; 4];
            loop {
                ids.push(t);
                let last = ids.len() >= ng;
                let tk = Instant::now();
                let sd = if last {
                    None
                } else {
                    m.spec_begin();
                    Some(m.half(dft, (p + 1) as u32).expect("draft half"))
                };
                tm[0] += tk.elapsed().as_secs_f64();
                let tk = Instant::now();
                m.half_recv(&mut l1).expect("recv");
                tm[1] += tk.elapsed().as_secs_f64();
                if last {
                    break;
                }
                let nt = argmax(&l1) as u32;
                let hp = m.hidden.clone();
                tried += 1;
                let tk = Instant::now();
                let st = if nt == dft {
                    hit += 1;
                    m.spec_end(true);
                    sd.unwrap()
                } else {
                    m.spec_end(false);
                    m.half(nt, (p + 1) as u32).expect("half")
                };
                m.half_send(nt, (p + 1) as u32, &st).expect("send");
                tm[2] += tk.elapsed().as_secs_f64();
                // the next draft: the MTP row pairing nt (at p + 1) with p's streams
                let tk = Instant::now();
                m.mtp_note(&[nt]).expect("note");
                dl.resize(m.draft_width(), 0.0);
                m.mtp(&[nt], &hp, p as u32, &mut dl).expect("mtp");
                dft = m.draft_id(argmax(&dl));
                tm[3] += tk.elapsed().as_secs_f64();
                p += 1;
                t = nt;
            }
            let k = 1e3 / ids.len() as f64;
            eprintln!(
                "pipespec: {hit} of {tried} drafts right ({:.0}%); ms a token: draft half {:.2}, wait {:.2},                 true half after a miss {:.2}, mtp {:.2}",
                100.0 * hit as f64 / tried.max(1) as f64,
                tm[0] * k,
                tm[1] * k,
                tm[2] * k,
                tm[3] * k
            );
        } else if d == 0 {
            let mut l1 = vec![0.0f32; nv];
            // every generated position's logits folded into one FNV-1a hash of their bits, so a change of path
            // (TORC_HEAD_SPLIT, say) can be checked bit for bit without a dump
            let mut lh = 0xcbf29ce484222325u64;
            for i in 0..ng {
                ids.push(t);
                m.decode(t, (np + i) as u32, &mut l1).expect("decode");
                for v in &l1 {
                    lh = (lh ^ v.to_bits() as u64).wrapping_mul(0x100000001b3);
                }
                t = argmax(&l1) as u32;
            }
            eprintln!("logits hash {lh:016x} ({ng} positions)");
        } else {
            // the draft head notes the ids it has seen (the prompt, then every token generated); its rows are
            // m.draft_width() wide, and index i is token m.draft_id(i)
            m.mtp_note(&tokens).expect("note");
            m.mtp_note(&[t]).expect("note");
            // the MTP rows over the prompt: row i pairs token i + 1 (the first new token for the last row) with hidden
            // row i
            let mut rows: Vec<u32> = tokens[1..].to_vec();
            rows.push(t);
            let hid = m.hidden.clone();
            let wd = m.draft_width();
            let mut dl = vec![0.0f32; wd];
            let tm = Instant::now();
            let log = m.take_hidden_log().filter(|(s, l)| *s == 0 && l.len() == np * dm);
            let mut mh_last = if let Some((_, log)) = log {
                // lastlogits: as the server starts, run only the keys and values of the prompt rows, then the last row
                // in full
                m.mtp_fill(&rows[..np - 1], &log[..(np - 1) * dm], 0).expect("mtp fill");
                m.mtp(&rows[np - 1..], &log[(np - 1) * dm..], (np - 1) as u32, &mut dl).expect("mtp")
            } else {
                let mut mh = m.mtp(&rows, &hid, 0, &mut dl).expect("mtp");
                mh.split_off((np - 1) * dm)
            };
            // the MTP block over the prompt is prompt work, so it is timed separately from generation
            eprintln!("mtp block over the prompt ({} rows): {:.3} s", rows.len(), tm.elapsed().as_secs_f64());
            t1 = Instant::now();
            let mut d0 = m.draft_id(argmax(&dl));
            let mut c0 = conf(&dl);
            let mut p = np; // position of t
            let mut vl: Vec<f32> = Vec::new();
            let mut d1: Vec<f32> = Vec::new();
            // seconds spent in: the drafting chain, the verify, the commit, and the MTP rows after the pass
            let mut tm = [0.0f64; 4];
            let mut tk = Instant::now();
            let mut lapt = |i: usize, tk: &mut Instant| {
                let now = Instant::now();
                tm[i] += (now - *tk).as_secs_f64();
                *tk = now;
            };
            // plan=1: the last pass's commit runs at the start of the next pass, inside its time, just as a lazy replay
            // is paid for in the next forward (t(n) is forward time, replay included)
            let mut pending: Option<usize> = None;
            while ids.len() < ng {
                ids.push(t);
                // the chain: draft g comes from draft g - 1 and the block's own last hidden state, at position p - 1 +
                // g
                let mut drafts = vec![d0];
                let mut surv = vec![c0];
                let mut offered = 1;
                if planned {
                    d1.resize(m.draft_width(), 0.0);
                    while drafts.len() < d && pj.plan(&surv) == drafts.len() {
                        let g = drafts.len();
                        let tc = Instant::now();
                        let h1 = m.mtp(&[drafts[g - 1]], &mh_last, (p - 1 + g) as u32, &mut d1).expect("mtp");
                        surv.push(surv[g - 1] * conf(&d1));
                        drafts.push(m.draft_id(argmax(&d1)));
                        mh_last = h1;
                        pj.time_chain(tc.elapsed().as_secs_f64());
                    }
                    offered = drafts.len();
                    let nd = pj.pick(&surv);
                    drafts.truncate(nd);
                    surv.truncate(nd);
                }
                let tc = Instant::now();
                let mut chained = 0usize;
                d1.resize(m.draft_width(), 0.0);
                while !planned && !drafts.is_empty() && drafts.len() < d {
                    let g = drafts.len();
                    let h1 = m.mtp(&[drafts[g - 1]], &mh_last, (p - 1 + g) as u32, &mut d1).expect("mtp");
                    chained += 1;
                    drafts.push(m.draft_id(argmax(&d1)));
                    mh_last = h1;
                }
                chain_secs += tc.elapsed().as_secs_f64();
                chain_steps += chained;
                lapt(0, &mut tk);
                let nd = drafts.len();
                if planlog {
                    let est: Vec<String> = (1..=d + 1).map(|n| format!("{:.1}", 1e3 * pj.cost(n))).collect();
                    let sv: Vec<String> = surv.iter().map(|s| format!("{s:.2}")).collect();
                    let mean = chain_secs / chain_steps.max(1) as f64;
                    let step = if planned { pj.chain() } else { mean };
                    plog.push(format!(
                        "pass {passes} p {p}: offered {} took {nd} surv [{}] t [{}] chain {:.2}",
                        if planned { offered } else { nd },
                        sv.join(" "),
                        est.join(" "),
                        1e3 * step
                    ));
                }
                let mut input = vec![t];
                input.extend_from_slice(&drafts);
                vl.resize(input.len() * nv, 0.0);
                let tv = Instant::now();
                if let Some(k) = pending.take() {
                    m.commit(k);
                }
                let tvv = Instant::now();
                m.verify(&input, p as u32, &mut vl).expect("verify");
                let vt = tvv.elapsed().as_secs_f64();
                let dt = tv.elapsed().as_secs_f64();
                let mut acc = 0;
                while acc < nd && argmax(&vl[acc * nv..(acc + 1) * nv]) as u32 == drafts[acc] {
                    acc += 1;
                }
                let bonus = argmax(&vl[acc * nv..(acc + 1) * nv]) as u32;
                lapt(1, &mut tk);
                if planned {
                    pending = Some(acc + 1);
                } else {
                    m.commit(acc + 1);
                }
                lapt(2, &mut tk);
                if planned {
                    pj.record(&surv, acc, 1 + nd, vt);
                }
                if planlog {
                    plog.last_mut().unwrap().push_str(&format!(" -> kept {acc}, {:.1} ms", dt * 1e3));
                }
                let vh = m.hidden[..(acc + 1) * dm].to_vec();
                ids.extend_from_slice(&drafts[..acc]);
                passes += 1;
                drafted += nd;
                accepted += acc;
                sizes[1 + nd].0 += 1;
                sizes[1 + nd].1 += dt;
                for (i, a) in at[..nd].iter_mut().enumerate() {
                    a.0 += (i < acc) as usize;
                    a.1 += 1;
                }
                // the MTP rows of the kept positions again, this time on the main model's true hidden states
                let mut rows: Vec<u32> = drafts[..acc].to_vec();
                rows.push(bonus);
                m.mtp_note(&rows).expect("note");
                let wd = m.draft_width();
                let mut dl = vec![0.0f32; wd];
                let mut mh = m.mtp(&rows, &vh, p as u32, &mut dl).expect("mtp");
                d0 = m.draft_id(argmax(&dl));
                c0 = conf(&dl);
                mh_last = mh.split_off(acc * dm);
                p += acc + 1;
                t = bonus;
                lapt(3, &mut tk);
            }
            ids.truncate(ng);
            eprintln!(
                "ms a pass: chain {:.2}, verify {:.2}, commit {:.2}, mtp rows {:.2}",
                tm[0] * 1e3 / passes as f64,
                tm[1] * 1e3 / passes as f64,
                tm[2] * 1e3 / passes as f64,
                tm[3] * 1e3 / passes as f64
            );
        }
        let s = t1.elapsed().as_secs_f64();
        let hash = ids.iter().fold(0xcbf29ce484222325u64, |h, &v| (h ^ v as u64).wrapping_mul(0x100000001b3));
        eprintln!(
            "generated {ng} tokens in {s:.2} s = {:.2} tok/s, ids hash {hash:016x}, first {:?}",
            ng as f64 / s,
            &ids[..ids.len().min(12)]
        );
        if d > 0 {
            if planned {
                eprintln!("{}", pj.report(d + 1));
                if let Some(f) = &bins {
                    pj.save(f);
                }
            }
            let sz: Vec<String> = (1..sizes.len())
                .filter(|&n| sizes[n].0 > 0)
                .map(|n| format!("{n}: {}, {:.1}", sizes[n].0, sizes[n].1 * 1e3 / sizes[n].0 as f64))
                .collect();
            let ps: Vec<String> = at
                .iter()
                .enumerate()
                .filter(|(_, a)| a.1 > 0)
                .map(|(i, a)| format!("{}: {}/{}", i + 1, a.0, a.1))
                .collect();
            eprintln!("pass, tokens: passes, ms: {}; chain, position: kept/verified: {}", sz.join(" "), ps.join(" "));
            if planlog {
                eprintln!("{}", plog.join("\n"));
            }
            eprintln!(
                "mtp={d}: {passes} passes, {accepted} of {drafted} drafts accepted ({:.0}%), {:.2} tokens a pass",
                100.0 * accepted as f64 / drafted.max(1) as f64,
                ng as f64 / passes.max(1) as f64
            );
        }
        let un: Vec<String> = (1..=16)
            .filter_map(|n| {
                let c = model::moe::MOE_UNION[n][0].load(std::sync::atomic::Ordering::Relaxed);
                let e = model::moe::MOE_UNION[n][1].load(std::sync::atomic::Ordering::Relaxed);
                (c > 0).then(|| format!("n={n}: {:.1}", e as f64 / c as f64))
            })
            .collect();
        if !un.is_empty() {
            eprintln!("routed experts a layer by block size: {}", un.join(", "));
        }
        let p = m.prof;
        eprintln!(
            "ms per generated token: deltanet {:.2} attention {:.2} moe {:.2} output {:.2} norms {:.2}",
            p.rec * 1e3 / ng as f64,
            p.attn * 1e3 / ng as f64,
            p.moe * 1e3 / ng as f64,
            p.out * 1e3 / ng as f64,
            p.norm * 1e3 / ng as f64
        );
        {
            use std::sync::atomic::Ordering::Relaxed;
            let tn = model::pipe::TRIP[2].load(Relaxed);
            if tn > 0 {
                let (w, c) = (model::pipe::TRIP[0].load(Relaxed) as f64, model::pipe::TRIP[1].load(Relaxed) as f64);
                eprintln!(
                    "two boxes: {tn} passes, round trip {:.2} ms a pass, worker compute {:.2}, transfer+wait {:.2}",
                    w / 1e3 / tn as f64,
                    c / 1e3 / tn as f64,
                    (w - c) / 1e3 / tn as f64
                );
            }
        }
        if let Some(c) = &m.w.cache {
            let s = c.stats();
            eprintln!(
                "expert cache: {} requests, {:.1}% hits, {:.0} MB read, waited {:.2} s",
                s.asked,
                100.0 * s.resident as f64 / s.asked.max(1) as f64,
                s.loaded_bytes as f64 / 1e6,
                s.blocked
            );
            if let Some(a) = cache0 {
                let (rq, h) = (s.asked - a.asked, s.resident - a.resident);
                eprintln!(
                    "expert cache, generation only: {rq} requests, {:.1}% hits, {:.0} MB read, waited {:.2} s",
                    100.0 * h as f64 / rq.max(1) as f64,
                    (s.loaded_bytes - a.loaded_bytes) as f64 / 1e6,
                    s.blocked - a.blocked
                );
            }
        }
        let ts = &model::moe::TAIL_STATS;
        let (sk, cn) =
            (ts[0].load(std::sync::atomic::Ordering::Relaxed), ts[1].load(std::sync::atomic::Ordering::Relaxed));
        if cn > 0 {
            eprintln!("fast mode tail skip: {sk} of {cn} routed pairs skipped ({:.2}%)", 100.0 * sk as f64 / cn as f64);
        }
        for (name, phases, table) in model::phase_tables() {
            let ns: Vec<u64> = table.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
            if ns.iter().any(|&v| v > 0) {
                let parts: Vec<String> = phases
                    .iter()
                    .zip(&ns)
                    .filter(|(n, _)| **n != "-")
                    .map(|(n, &v)| format!("{n} {:.2}", v as f64 / 1e6 / ng as f64))
                    .collect();
                eprintln!("{name} ms/generated token: {}", parts.join(", "));
            }
        }
        if let Some((w, g)) = model::npu::stats() {
            eprintln!("npu: {g} graphs, {w:.3} s CPU waited on the NPU");
        }
        if let Some(b) = model::npu::busy_s() {
            eprintln!("npu: about {b:.3} s busy on graphs");
        }
        model::npu::write_profile(m.h.n_layer, m.h.n_expert);
        return;
    }
    // spec=SEED: the MTP verification path, teacher-forced. It runs passes of [token, d drafts] (d random in 0..=8),
    // where each draft is the true next token or, one time in five, a wrong one. A draft is accepted while it equals
    // the truth; the accepted rows' logits are written in position order and the rest of the block is rolled back. The
    // dump must equal plain decoding's bit for bit, whatever the drafts were.
    if let Some(seed) = args.iter().find_map(|a| a.strip_prefix("spec=")).and_then(|v| v.parse::<u64>().ok()) {
        let mut rng = seed | 1;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let (mut p, mut passes, mut kept_total) = (0usize, 0usize, 0usize);
        let mut lg: Vec<f32> = Vec::new();
        let t1 = Instant::now();
        while p < tokens.len() {
            let d = ((next() % 9) as usize).min(tokens.len() - p - 1);
            let mut input = vec![tokens[p]];
            for i in 0..d {
                let truth = tokens[p + 1 + i];
                input.push(if next() % 5 == 0 { (truth + 1 + (next() % 1000) as u32) % nv as u32 } else { truth });
            }
            lg.resize(input.len() * nv, 0.0);
            if let Err(e) = m.verify(&input, p as u32, &mut lg) {
                eprintln!("verify failed at {p}: {e}");
                std::process::exit(1);
            }
            let acc = (0..d).take_while(|&i| input[1 + i] == tokens[p + 1 + i]).count();
            if let Some(f) = out.as_mut() {
                let rows = &lg[..(acc + 1) * nv];
                let bytes = f32_bytes(rows);
                f.write_all(bytes).unwrap();
            }
            m.commit(acc + 1);
            p += acc + 1;
            passes += 1;
            kept_total += acc;
        }
        let s = t1.elapsed().as_secs_f64();
        eprintln!(
            "{} tokens in {passes} verify passes ({kept_total} drafts kept): {s:.1} s = {:.1} tok/s",
            tokens.len(),
            tokens.len() as f64 / s
        );
        return;
    }
    if block > 0 {
        let t1 = Instant::now();
        // nologits: read the prompt only, as llama-bench's pp test does (no vocabulary product per position)
        let none = args.iter().any(|a| a == "nologits");
        let mut lg = vec![0.0f32; if none { 0 } else { block * nv }];
        // ref=FILE: compare every position's logits with a reference dump of the same tokens (from a CPU run, or
        // another engine): top-1 agreement, the mean and largest |difference|, and the perplexity of the tokens under
        // each. This is the tolerance test for the NPU tier; the CPU path itself is compared with cmp, byte for byte
        let mut rf =
            args.iter().find_map(|a| a.strip_prefix("ref=")).map(|p| std::fs::File::open(p).expect("ref file"));
        let mut rl = vec![0.0f32; nv];
        let (mut same, mut npos, mut sum_d, mut max_d, mut nll_a, mut nll_b) = (0usize, 0usize, 0f64, 0f32, 0f64, 0f64);
        let lsm = |l: &[f32], t: usize| {
            let mx = l.iter().fold(f32::MIN, |a, &v| a.max(v)) as f64;
            let z: f64 = l.iter().map(|&v| (v as f64 - mx).exp()).sum();
            l[t] as f64 - mx - z.ln()
        };
        // TORC_PIPE: a two-machine layer pipeline with the blocks overlapping (dump= only; ref= and the block log need
        // one machine)
        if model::pipe::client().is_some() {
            let mut last = Vec::new();
            let r = m.prefill_blocks(&tokens, block, !none, &mut |_, lg| {
                if let Some(f) = out.as_mut() {
                    f.write_all(f32_bytes(lg)).unwrap();
                }
                if lg.len() >= nv {
                    last = lg[lg.len() - nv..].to_vec();
                }
            });
            if let Err(e) = r {
                eprintln!("prefill failed: {e}");
                std::process::exit(1);
            }
            if !none {
                lg[(tokens.len() - 1) % block * nv..][..nv].copy_from_slice(&last);
            }
        }
        for (b, chunk) in tokens.chunks(block).enumerate().filter(|_| model::pipe::client().is_none()) {
            let lg = &mut lg[..if none { 0 } else { chunk.len() * nv }];
            if let Err(e) = m.prefill(chunk, (b * block) as u32, lg) {
                eprintln!("prefill failed at block {b}: {e}");
                std::process::exit(1);
            }
            if let Some(f) = out.as_mut() {
                let bytes = f32_bytes(lg);
                f.write_all(bytes).unwrap();
            }
            if let (Some(f), false) = (rf.as_mut(), none) {
                use std::io::Read;
                for (j, row) in lg.chunks_exact(nv).enumerate() {
                    // SAFETY: rl holds nv f32s, viewed as bytes to read into
                    let bytes = unsafe { std::slice::from_raw_parts_mut(rl.as_mut_ptr().cast::<u8>(), nv * 4) };
                    f.read_exact(bytes).expect("ref file too short");
                    let am = |l: &[f32]| {
                        l.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
                    };
                    same += (am(row) == am(&rl)) as usize;
                    npos += 1;
                    for (a, r) in row.iter().zip(&rl) {
                        let d = (a - r).abs();
                        sum_d += d as f64;
                        max_d = max_d.max(d);
                    }
                    let p = b * block + j;
                    if p + 1 < tokens.len() {
                        let nt = tokens[p + 1] as usize;
                        nll_a -= lsm(row, nt);
                        nll_b -= lsm(&rl, nt);
                    }
                }
            }
        }
        let s = t1.elapsed().as_secs_f64();
        if npos > 0 {
            let k = (npos - 1).max(1) as f64;
            eprintln!(
                "vs ref: top-1 {same}/{npos}, mean |d| {:.4}, max |d| {max_d:.3}; perplexity {:.4} vs ref {:.4} ({:+.3}%)",
                sum_d / (npos * nv) as f64,
                (nll_a / k).exp(),
                (nll_b / k).exp(),
                100.0 * ((nll_a - nll_b) / k).exp_m1()
            );
        }
        if let Some((w, g)) = model::npu::stats() {
            eprintln!("npu: {g} graphs, {:.1} ms waited", w * 1e3);
        }
        if let Some((b, i, q, o)) = model::npu::copy_stats() {
            eprintln!(
                "npu: graphs built in {:.1} ms, inputs copied in {:.1} ms, queued in {:.1} ms, outputs out {:.1} ms",
                b * 1e3,
                i * 1e3,
                q * 1e3,
                o * 1e3
            );
        }
        let hp = model::moe::MOE_HOT.each_ref().map(|a| a.load(std::sync::atomic::Ordering::Relaxed));
        if hp[0] > 0 {
            eprintln!(
                "npu: hot experts took {} of {} routed pairs ({:.1}%)",
                hp[1],
                hp[0],
                100.0 * hp[1] as f64 / hp[0] as f64
            );
        }
        model::npu::write_profile(m.h.n_layer, m.h.n_expert);
        if !none {
            let top = lg[(tokens.len() - 1) % block * nv..][..nv]
                .iter()
                .enumerate()
                .fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
            eprintln!("last: top {} ({:.4})", top.0, top.1);
        }
        eprintln!("{} tokens in blocks of {block}: {s:.1} s = {:.1} tok/s", tokens.len(), tokens.len() as f64 / s);
        if model::ep::client().is_some() {
            let (se, wa) = model::ep::stats();
            eprintln!("two boxes: sending {se:.2} s, waiting for the worker {wa:.2} s");
        }
        let p = m.prof;
        eprintln!(
            "ms/token: deltanet {:.2} attention {:.2} moe {:.2} output {:.2} norms {:.2}",
            p.rec * 1e3 / tokens.len() as f64,
            p.attn * 1e3 / tokens.len() as f64,
            p.moe * 1e3 / tokens.len() as f64,
            p.out * 1e3 / tokens.len() as f64,
            p.norm * 1e3 / tokens.len() as f64
        );
        let a = &model::attn::ATTN_NS;
        let ld = |i: usize| a[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-6 / tokens.len() as f64;
        eprintln!(
            "attention ms/token: q/k/v {:.2}, core (scores, weights, values, merge) {:.2}, output {:.2} (its quantization {:.2})",
            ld(0),
            ld(1),
            ld(2),
            ld(3)
        );
        eprintln!("attention ms/token: preparation {:.2}, gate {:.2}", ld(4), ld(5));
        #[cfg(feature = "gpu")]
        if let Some((calls, [up, cpu, wait, back])) = model::gpu::stats() {
            eprintln!(
                "gpu attention: {calls} blocks; s writing {up:.2}, CPU's tokens {cpu:.2}, waiting {wait:.2}, reading back {back:.2}; share now {:.2}",
                model::gpu::share().unwrap_or(0.0)
            );
        }
        if let Some(c) = &m.w.cache {
            let s = c.stats();
            eprintln!(
                "expert cache: {} requests, {:.1}% hits, {:.0} MB read, waited {:.2} s",
                s.asked,
                100.0 * s.resident as f64 / s.asked.max(1) as f64,
                s.loaded_bytes as f64 / 1e6,
                s.blocked
            );
        }
        let ts = &model::moe::TAIL_STATS;
        let (sk, cn) =
            (ts[0].load(std::sync::atomic::Ordering::Relaxed), ts[1].load(std::sync::atomic::Ordering::Relaxed));
        if cn > 0 {
            eprintln!("fast mode tail skip: {sk} of {cn} routed pairs skipped ({:.2}%)", 100.0 * sk as f64 / cn as f64);
        }
        for (name, phases, table) in model::phase_tables() {
            let ns: Vec<u64> = table.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
            if ns.iter().any(|&v| v > 0) {
                let parts: Vec<String> = phases
                    .iter()
                    .zip(&ns)
                    .filter(|(n, _)| **n != "-")
                    .map(|(n, &v)| format!("{n} {:.2}", v as f64 / 1e6 / tokens.len() as f64))
                    .collect();
                eprintln!("{name} ms/token: {}", parts.join(", "));
            }
        }
        return;
    }
    let mut logits = vec![0.0f32; nv];
    // the first tokens warm the caches and the expert cache; the steady rate is timed from token `warm` on
    let warm = (tokens.len() / 4).min(32);
    let t1 = Instant::now();
    let mut t_steady = t1;
    let mut prof_warm = m.prof;
    for (p, &t) in tokens.iter().enumerate() {
        if p == warm {
            t_steady = Instant::now();
            prof_warm = m.prof;
        }
        if let Err(e) = m.decode(t, p as u32, &mut logits) {
            eprintln!("decode failed at {p}: {e}");
            std::process::exit(1);
        }
        if p < 4 || p + 1 == tokens.len() {
            let top = logits.iter().enumerate().fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
            eprintln!("pos {p}: token {t} -> top {} ({:.4})", top.0, top.1);
        }
        if let Some(f) = out.as_mut() {
            // one write per position (little-endian f32s are the platform's own bytes on aarch64 and x86)
            let bytes = f32_bytes(&logits);
            f.write_all(bytes).unwrap();
        }
    }
    let s = t1.elapsed().as_secs_f64();
    eprintln!("{} tokens in {s:.1} s: {:.2} tok/s", tokens.len(), tokens.len() as f64 / s);
    let steady = tokens.len() - warm;
    let ss = t_steady.elapsed().as_secs_f64();
    eprintln!(
        "steady ({steady} tokens after {warm} to warm up): {:.2} tok/s, {:.1} ms each",
        steady as f64 / ss,
        ss * 1e3 / steady as f64
    );
    let p = m.prof;
    let p = model::forward::Prof {
        rec: p.rec - prof_warm.rec,
        attn: p.attn - prof_warm.attn,
        moe: p.moe - prof_warm.moe,
        out: p.out - prof_warm.out,
        norm: p.norm - prof_warm.norm,
    };
    let ms = |v: f64| v * 1e3 / steady as f64;
    eprintln!(
        "steady, ms per token by part: deltanet {:.2}, attention {:.2}, moe {:.2}, output {:.2}, norms {:.2}",
        ms(p.rec),
        ms(p.attn),
        ms(p.moe),
        ms(p.out),
        ms(p.norm)
    );
    // what each part reads per token, and that over its time: a part near the machine's RAM read speed (hwscan's
    // figure) is bound by memory, one well under it by compute or by waiting
    let rd = token_bytes(&m, (warm + tokens.len() - 1) as f64 / 2.0);
    let gbs = |bytes: f64, t: f64| if t > 0.0 { bytes * steady as f64 / t / 1e9 } else { 0.0 };
    let all = rd.iter().sum::<f64>();
    eprintln!(
        "steady, MB read per token by part: deltanet {:.1}, attention {:.1}, moe {:.1}, output {:.1}; {:.1} in all",
        rd[0] / 1e6,
        rd[1] / 1e6,
        rd[2] / 1e6,
        rd[3] / 1e6,
        all / 1e6
    );
    eprintln!(
        "steady, GB/s by part: deltanet {:.1}, attention {:.1}, moe {:.1}, output {:.1}; {:.1} over the whole token",
        gbs(rd[0], p.rec),
        gbs(rd[1], p.attn),
        gbs(rd[2], p.moe),
        gbs(rd[3], p.out),
        all * steady as f64 / ss / 1e9
    );
    if let Some(c) = &m.w.cache {
        let s = c.stats();
        eprintln!(
            "expert cache: {} requests, {:.1}% hits, {:.0} MB read, waited {:.2} s",
            s.asked,
            100.0 * s.resident as f64 / s.asked.max(1) as f64,
            s.loaded_bytes as f64 / 1e6,
            s.blocked
        );
    }
}

/// The bytes one decoded token reads, by part (deltanet, attention, moe, output), at position pos: every tensor of the
/// part's layers, the top-k experts of each MoE layer, the attention cache up to pos (int8 keys and values with a scale
/// per head and position, the default) and the DeltaNet state, read and written back (fp16, the default). Norm
/// weights and the conv state are left out (a few KB a layer), as is the MTP block. A model's own layout
/// (qwen4exp's mixers) may read things this does not count.
fn token_bytes(m: &model::Model, pos: f64) -> [f64; 4] {
    let h = &m.h;
    let mut b = [0f64; 4];
    let attn = |l: u32| (l + 1).is_multiple_of(h.full_attention_interval);
    for t in &m.w.file.tensors {
        let bytes = t.bytes as f64;
        if let Some(rest) = t.name.strip_prefix("blk.") {
            let (Some(l), Some(what)) =
                rest.split_once('.').map_or((None, None), |(l, w)| (l.parse::<u32>().ok(), Some(w)))
            else {
                continue;
            };
            if l >= h.n_layer || what.contains("norm") {
                continue;
            }
            let part = if what.starts_with("ffn") {
                2
            } else if attn(l) {
                1
            } else {
                0
            };
            b[part] += bytes;
        } else if t.name == "output.weight" {
            b[3] += bytes;
        } else if t.name == "token_embd.weight" {
            b[3] += bytes / h.n_vocab.max(1) as f64;
        }
    }
    for e in &m.w.file.experts {
        if e.layer < h.n_layer {
            b[2] += e.n_used as f64 * e.pack.bytes as f64;
        }
    }
    let n_attn = (0..h.n_layer).filter(|&l| attn(l)).count() as f64;
    b[1] += n_attn * pos * h.n_head_kv as f64 * 2.0 * (h.head_dim as f64 + 4.0);
    if let Some(s) = &h.ssm {
        b[0] += (h.n_layer as f64 - n_attn) * 2.0 * (s.n_value_heads * s.ds * s.ds) as f64 * 2.0;
    }
    b
}

/// f32s viewed as their bytes (the platform's little-endian f32s, as the dump files hold them).
fn f32_bytes(v: &[f32]) -> &[u8] {
    // SAFETY: f32 has no padding and u8 no alignment; the byte slice covers exactly the f32s and borrows them
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Reads raw little-endian FP32 embedding rows (`n_rows * dm`), validating alignment and finiteness.
fn load_f32_rows(path: &str, dm: usize) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read embedding file {path}: {e}"))?;
    let stride = dm * 4;
    if bytes.is_empty() || !bytes.len().is_multiple_of(stride) {
        return Err(format!("embedding file {path} size {} is not a positive multiple of {stride}", bytes.len()));
    }
    let mut rows = Vec::with_capacity(bytes.len() / 4);
    for c in bytes.chunks_exact(4) {
        let v = f32::from_le_bytes(c.try_into().unwrap());
        if !v.is_finite() {
            return Err(format!("embedding file {path} contains non-finite value"));
        }
        rows.push(v);
    }
    Ok(rows)
}

/// Streaming multimodal unit runner over stdin/stdout (one JSON response line per command).
/// Commands: `RESET`, `UNIT <json>`, `QUIT`.
fn serve_units(m: &mut model::Model, nv: usize, n_ctx: u32, blk: usize) -> Result<(), String> {
    use std::io::BufRead;
    let dm = m.h.d_model as usize;
    let ready = serde_json::json!({
        "event": "ready",
        "d_model": dm,
        "n_vocab": nv,
        "n_ctx": n_ctx,
        "block": blk,
    });
    let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
    writeln!(stdout, "{ready}").map_err(|e| e.to_string())?;
    stdout.flush().map_err(|e| e.to_string())?;

    let mut pos_cursor: u32 = 0;
    let mut all_planes: Vec<[u32; 4]> = Vec::new();
    let mut has_mm = false;
    let mut lg = vec![0.0f32; nv];
    let mut l1 = vec![0.0f32; nv];
    let stdin = std::io::stdin();
    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "QUIT" {
            writeln!(stdout, "{{\"event\":\"bye\"}}").map_err(|e| e.to_string())?;
            stdout.flush().map_err(|e| e.to_string())?;
            return Ok(());
        }
        if trimmed == "RESET" {
            m.clear_states();
            m.set_vision(Vec::new(), Vec::new(), Vec::new()).map_err(|e| e.0)?;
            pos_cursor = 0;
            all_planes.clear();
            has_mm = false;
            writeln!(stdout, "{{\"event\":\"reset_ok\"}}").map_err(|e| e.to_string())?;
            stdout.flush().map_err(|e| e.to_string())?;
            continue;
        }
        let Some(payload) = trimmed.strip_prefix("UNIT ") else {
            return Err(format!("unknown command: {trimmed}"));
        };
        let cmd: serde_json::Value = serde_json::from_str(payload).map_err(|e| format!("bad UNIT json: {e}"))?;
        let unit_id = cmd.get("id").cloned().unwrap_or(serde_json::Value::Null);
        let tok_arr = cmd
            .get("tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "UNIT missing tokens array".to_string())?;
        if tok_arr.is_empty() {
            return Err("UNIT tokens array is empty".to_string());
        }
        let tokens: Vec<u32> = tok_arr
            .iter()
            .map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok()).ok_or_else(|| "invalid token id".to_string()))
            .collect::<Result<_, _>>()?;
        let gen_n = cmd.get("gen").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let top_k = cmd.get("top_k").and_then(|v| v.as_u64()).unwrap_or(5) as usize;
        let probe_tokens: Vec<u32> = cmd
            .get("probe_tokens")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_u64().and_then(|x| u32::try_from(x).ok())).collect())
            .unwrap_or_default();

        let mut spans: Vec<(u32, Vec<f32>)> = Vec::new();
        let mut n_span_rows = 0usize;
        if let Some(span_arr) = cmd.get("spans").and_then(|v| v.as_array()) {
            for sp in span_arr {
                let offset = sp
                    .get("offset")
                    .and_then(|v| v.as_u64())
                    .and_then(|x| u32::try_from(x).ok())
                    .ok_or_else(|| "span missing offset".to_string())?;
                let path = sp.get("path").and_then(|v| v.as_str()).ok_or_else(|| "span missing path".to_string())?;
                let rows = load_f32_rows(path, dm)?;
                let nr = rows.len() / dm;
                if let Some(exp) = sp.get("n_rows").and_then(|v| v.as_u64())
                    && exp as usize != nr
                {
                    return Err(format!("span {path} has {nr} rows, expected {exp}"));
                }
                if offset as usize + nr > tokens.len() {
                    return Err(format!("span {path} ({offset}+{nr}) exceeds unit tokens {}", tokens.len()));
                }
                n_span_rows += nr;
                spans.push((pos_cursor + offset, rows));
            }
        }
        let unit_start = pos_cursor;
        let base_t = all_planes.last().map_or(0u32, |p| p[0] + 1);
        if let Some(pl_arr) = cmd.get("planes").and_then(|v| v.as_array()) {
            if pl_arr.len() != tokens.len() {
                return Err(format!("planes len {} != tokens len {}", pl_arr.len(), tokens.len()));
            }
            for item in pl_arr {
                let arr = item.as_array().ok_or_else(|| "plane entry must be [t,h,w,s]".to_string())?;
                if arr.len() != 4 {
                    return Err("plane entry must have length 4".to_string());
                }
                let p4 = [
                    arr[0].as_u64().ok_or_else(|| "bad plane".to_string())? as u32,
                    arr[1].as_u64().ok_or_else(|| "bad plane".to_string())? as u32,
                    arr[2].as_u64().ok_or_else(|| "bad plane".to_string())? as u32,
                    arr[3].as_u64().ok_or_else(|| "bad plane".to_string())? as u32,
                ];
                all_planes.push(p4);
            }
        } else {
            for i in 0..tokens.len() {
                let t = base_t + i as u32;
                all_planes.push([t; 4]);
            }
        }
        if !spans.is_empty() {
            has_mm = true;
            m.set_vision(spans, Vec::new(), all_planes.clone()).map_err(|e| e.0)?;
        } else if has_mm {
            // Keep existing pos4/planes extended for text-only units in a multimodal session.
            m.set_vision(vec![(0, Vec::new())], Vec::new(), all_planes.clone()).map_err(|e| e.0)?;
        }
        let unit_t0 = Instant::now();
        let pf_t0 = Instant::now();
        let n = tokens.len();
        if n > blk {
            let split = n - blk;
            m.prefill_blocks_at(&tokens[..split], unit_start, blk, false, &mut |_, _| {}).map_err(|e| e.0)?;
            m.prefill_last(&tokens[split..], unit_start + split as u32, &mut lg).map_err(|e| e.0)?;
        } else {
            m.prefill_last(&tokens, unit_start, &mut lg).map_err(|e| e.0)?;
        }
        let prefill_ms = pf_t0.elapsed().as_secs_f64() * 1e3;
        if lg.iter().any(|v| !v.is_finite()) {
            return Err("non-finite logits after prefill_last".to_string());
        }
        if m.hidden.len() < dm || m.hidden[m.hidden.len() - dm..].iter().any(|v| !v.is_finite()) {
            return Err("non-finite hidden row after prefill_last".to_string());
        }
        let h_row = &m.hidden[m.hidden.len() - dm..];
        let hidden_l2 = h_row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        let hidden_hash = blake3::hash(f32_bytes(h_row)).to_hex().to_string();
        let logits_hash = blake3::hash(f32_bytes(&lg)).to_hex().to_string();

        let mut probes = serde_json::Map::new();
        for &pt in &probe_tokens {
            if (pt as usize) < nv {
                probes.insert(pt.to_string(), serde_json::json!(lg[pt as usize]));
            }
        }
        let mut top_idx: Vec<usize> = (0..nv).collect();
        let take_k = top_k.min(nv);
        if take_k > 0 {
            top_idx.select_nth_unstable_by(take_k - 1, |&a, &b| lg[b].total_cmp(&lg[a]).then_with(|| a.cmp(&b)));
            top_idx.truncate(take_k);
            top_idx.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]).then_with(|| a.cmp(&b)));
        }
        let top_json: Vec<serde_json::Value> =
            top_idx.iter().map(|&i| serde_json::json!([i, lg[i]])).collect();

        pos_cursor += n as u32;
        let dec_t0 = Instant::now();
        let mut gen_ids: Vec<u32> = Vec::with_capacity(gen_n);
        if gen_n > 0 {
            let mut next_tok = model::ops::argmax(&lg) as u32;
            for i in 0..gen_n {
                gen_ids.push(next_tok);
                let p = pos_cursor + i as u32;
                let t_plane = all_planes.last().map_or(p, |q| q[0] + 1);
                all_planes.push([t_plane; 4]);
                m.decode(next_tok, p, &mut l1).map_err(|e| e.0)?;
                if l1.iter().any(|v| !v.is_finite()) {
                    return Err(format!("non-finite logits at decode step {i}"));
                }
                next_tok = model::ops::argmax(&l1) as u32;
            }
            pos_cursor += gen_n as u32;
        }
        let decode_ms = dec_t0.elapsed().as_secs_f64() * 1e3;
        let total_ms = unit_t0.elapsed().as_secs_f64() * 1e3;

        let resp = serde_json::json!({
            "event": "unit_ok",
            "id": unit_id,
            "pos0": unit_start,
            "pos_end": pos_cursor,
            "n_tok": n,
            "n_span_rows": n_span_rows,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
            "total_ms": total_ms,
            "gen_ids": gen_ids,
            "top": top_json,
            "probes": probes,
            "logits_blake3": logits_hash,
            "hidden_blake3": hidden_hash,
            "hidden_l2": hidden_l2,
        });
        writeln!(stdout, "{resp}").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}
