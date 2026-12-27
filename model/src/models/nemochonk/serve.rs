//! serve.rs - NemoChonk-Nano 95B A7B server engine (`chat/serve.rs::Serve`).
//!
//! Supports:
//! - Plain autoregressive decode (1-box or 2-box USB4 pipeline via `TORC_PIPE`)
//! - DFlash2 speculative decoding (`TORC_DFLASH=<draft.torc>`, `TORC_DFLASH_K`, `TORC_DFLASH_CONF`)
//! - Native `sm125` MTP speculative decoding (`TORC_MTP=1..5`, `TORC_DRAFT_VOCAB=<file>`)
//! - Full per-phase profiling (`TORC_PROF=1`) and Hexagon NPU offload (`TORC_NPU=1`).

use super::chat::{Reader, prompt};
use super::nemochonk::{BLOCK_MAX, Nemo};
use crate::api::Chat;
use crate::serve::{Call, Reply, Serve};
use serde_json::Value;

const MARKS: usize = 4;
const _: () = assert!(MARKS <= crate::pipe::MARK_SLOTS);

struct Engine {
    m: Nemo,
    tok: crate::tok::Tokenizer,
    nv: usize,
    ctx: usize,
    seen: Vec<u32>,
    marks: Vec<(usize, Vec<f32>, usize)>,
    pipe: Option<super::pipe::Pipe>,
    stops: Vec<u32>,
    name: String,
    block: usize,
    kept: usize,
    timed: (usize, f64, f64, usize, f64),
    replies: u64,
    df: Option<crate::models::qwen::dflash::Dflash>,
    df_k: usize,
    df_conf: f32,
    mtp_d: usize,
    mtp_conf: f32,
}

impl Engine {
    fn rewind(&mut self, keep: usize) -> format::Result<usize> {
        if keep == self.seen.len() {
            return Ok(keep);
        }
        self.marks.retain(|(p, _, _)| *p <= keep);
        match self.marks.last() {
            Some((p, state, slot)) => {
                if let Some(pp) = self.pipe.as_mut() {
                    self.m.set_rec_state_range(0, pp.split, state)?;
                    pp.load(*slot)?;
                } else {
                    self.m.set_rec_state(state)?;
                }
                Ok(*p)
            }
            None => {
                self.m.reset();
                Ok(0)
            }
        }
    }

    fn recover(&mut self, toks: &[u32], last: &mut [f32], e: format::Error) -> format::Result<()> {
        if self.pipe.is_none() || toks.is_empty() {
            return Err(e);
        }
        let mut err = e;
        for tries in 1..=3 {
            eprintln!("torc-server: {}; reconnecting (try {tries} of 3)", err.0);
            self.marks.clear();
            self.m.reset();
            if let Some(pp) = self.pipe.as_mut() {
                pp.forget_pending();
            }
            let r = crate::pipe::reconnect().and_then(|_| {
                let mut p0 = 0;
                while p0 < toks.len() {
                    let p1 = (p0 + self.block).min(toks.len());
                    let b = toks[p0..p1].to_vec();
                    self.fwd(&b, p0 as u32, if p1 == toks.len() { Some(&mut *last) } else { None })?;
                    p0 = p1;
                }
                Ok(())
            });
            match r {
                Ok(()) => return Ok(()),
                Err(e2) => err = e2,
            }
        }
        Err(err)
    }

    fn fwd(&mut self, toks: &[u32], pos: u32, last: Option<&mut [f32]>) -> format::Result<()> {
        match (self.pipe.as_mut(), last) {
            (Some(pp), l) => pp.forward(&mut self.m, toks, pos, l),
            (None, Some(l)) => self.m.forward(toks, pos, l, false),
            (None, None) => {
                let _ = self.m.forward_range(toks, pos, None, 0, self.m.h.n_layer, None)?;
                Ok(())
            }
        }
    }
}

impl Serve for Engine {
    fn name(&self) -> &str {
        &self.name
    }

    fn count(&self, c: &Chat) -> usize {
        self.tok.encode(&prompt(c, &self.tok), true).map_or(0, |v| v.len())
    }

    fn reply(&mut self, c: &Chat, emit: &mut dyn FnMut(bool, &str) -> bool) -> format::Result<Reply> {
        let ids = self.tok.encode(&prompt(c, &self.tok), true).unwrap_or_default();
        if ids.is_empty() {
            return Err(format::Error("the prompt could not be tokenized".into()));
        }
        if ids.len() >= self.ctx {
            return Err(crate::chat::serve::too_long(ids.len(), self.ctx));
        }
        let max = c.max.min(self.ctx - ids.len());
        let tp = std::time::Instant::now();
        let prof_on = crate::switches::get("TORC_PROF").is_some_and(|v| v != "0");
        let ph0: [u64; 8] = std::array::from_fn(|i| super::nemochonk::PROF[i].load(std::sync::atomic::Ordering::Relaxed));
        let npu0 = crate::npu::stats();
        let npu_busy0 = crate::npu::busy_s().unwrap_or(0.0);
        let npu_cp0 = crate::npu::copy_stats().unwrap_or((0.0, 0.0, 0.0));

        let df_on = self.df.is_some() && self.pipe.is_none();
        let mtp_on = !df_on && self.mtp_d > 0 && self.m.has_mtp() && self.pipe.is_none();
        let keep_raw = self.seen.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        let keep = if df_on || mtp_on {
            // Fresh state when speculative cache cannot reuse prefix seamlessly
            self.m.reset();
            self.marks.clear();
            if let Some(d) = self.df.as_mut() {
                d.reset();
            }
            0
        } else {
            self.rewind(keep_raw)?
        };
        let mut last = vec![0.0f32; self.nv];
        let mut recovered = false;
        let mut p0 = keep;
        while p0 < ids.len() && !recovered {
            let p1 = (p0 + self.block).min(ids.len());
            let ids_b = ids[p0..p1].to_vec();
            let is_last = p1 == ids.len();
            if let Err(e) = self.fwd(&ids_b, p0 as u32, if is_last { Some(&mut last) } else { None }) {
                self.recover(&ids, &mut last, e)?;
                recovered = true;
            } else if mtp_on {
                // Feed MTP KV cache for prompt tokens (`h` at pos `i` pairs with token at pos `i+1`)
                // For simplicity, shift-align: `mtp` pairs `(tok[p+1], h[p])` at pos `p`
                if p1 > p0 + 1 {
                    let n_kv = p1 - p0 - 1;
                    let dm = self.m.h.d_model;
                    let h_slice = self.m.last_hidden[..n_kv * dm].to_vec();
                    self.m.mtp_prefill_kv(&ids[p0 + 1..p1], &h_slice, p0 as u32)?;
                }
            }
            p0 = p1;
        }
        let keep = if recovered { 0 } else { keep };
        let read = ids.len() - keep;
        let prompt_s = tp.elapsed().as_secs_f64();
        if prof_on && read > 0 {
            let r = read as f64;
            let ph_s: Vec<String> = super::nemochonk::PHASES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let d = super::nemochonk::PROF[i]
                        .load(std::sync::atomic::Ordering::Relaxed)
                        .saturating_sub(ph0[i]);
                    format!("{name}={:.2}s({:.2}ms/tok)", d as f64 / 1e9, d as f64 / 1e6 / r)
                })
                .collect();
            let npu1 = crate::npu::stats();
            let npu_busy1 = crate::npu::busy_s().unwrap_or(0.0);
            let npu_cp1 = crate::npu::copy_stats().unwrap_or((0.0, 0.0, 0.0));
            let npu_dt = match (npu0, npu1) {
                (Some((s0, c0)), Some((s1, c1))) => {
                    format!(
                        "npu_calls={} npu_wait={:.2}s npu_busy={:.2}s npu_cp(b={:.2}s,in={:.2}s,out={:.2}s)",
                        c1 - c0,
                        s1 - s0,
                        npu_busy1 - npu_busy0,
                        npu_cp1.0 - npu_cp0.0,
                        npu_cp1.1 - npu_cp0.1,
                        npu_cp1.2 - npu_cp0.2,
                    )
                }
                _ => "npu=off".to_string(),
            };
            let tp_dt = if self.m.is_tp() {
                let (syncs, bytes, wms, pms) = crate::tp::TpComm::prof_summary_and_reset();
                format!(" tp_syncs={syncs} wire={:.1}MB wait={wms:.1}ms pack={pms:.1}ms", bytes as f64 / 1048576.0)
            } else {
                String::new()
            };
            eprintln!("torc-prof nemo prompt read={read} wall={prompt_s:.2}s {npu_dt}{tp_dt}");
            eprintln!("torc-prof nemo phases: {}", ph_s.join(" | "));
        }
        self.seen = ids.clone();

        if df_on {
            let dm = self.m.h.d_model;
            let f = self.m.dflash_features();
            if let Some(d) = self.df.as_mut() {
                let nr = f.len() / (d.target_layers.len() * dm);
                if read >= nr {
                    d.inject(&f, nr, read - nr)?;
                }
            }
        }

        // Save mark after prompt (skip in TP=2 so rank 0 and rank 1 never drift across prefix rewinds)
        if !df_on && !mtp_on && !self.m.is_tp() {
            if self.marks.len() == MARKS {
                self.marks.remove(0);
            }
            let slot = (0..MARKS).find(|k| self.marks.iter().all(|m| m.2 != *k)).unwrap_or(0);
            let st = if let Some(pp) = self.pipe.as_mut() {
                let _ = pp.save(slot);
                self.m.rec_state_range(0, pp.split)
            } else {
                self.m.rec_state()
            };
            self.marks.push((ids.len(), st, slot));
        }

        let tg = std::time::Instant::now();
        let dph0: [u64; 8] = std::array::from_fn(|i| super::nemochonk::PROF[i].load(std::sync::atomic::Ordering::Relaxed));
        let (mut pend, mut n_out, mut n_think) = (Vec::<u8>::new(), 0usize, 0usize);
        let mut finish = "length";
        let mut reader = Reader::new();
        let mut pos = ids.len();
        let mut sp = crate::chat::serve::sampling(c);
        let greedy_tp = self.m.is_tp() && c.temperature <= 0.0 && c.presence_penalty == 0.0 && c.frequency_penalty == 0.0;
        let mut queue = std::collections::VecDeque::<u32>::new();
        let mut vl = Vec::<f32>::new();
        let (mut sp_passes, mut sp_drafted, mut sp_accepted) = (0usize, 0usize, 0usize);
        let mut sp_tm = [0.0f64; 3];
        let dm = self.m.h.d_model;
        let mut h_last = if mtp_on && self.m.last_hidden.len() >= dm {
            self.m.last_hidden[self.m.last_hidden.len() - dm..].to_vec()
        } else {
            Vec::new()
        };
        let mut t_cur = if max > 0 { Some(sp.pick(&last)) } else { None };

        while n_out < max {
            let t = match t_cur.take() {
                Some(x) => x,
                None => sp.pick(&last),
            };
            n_out += 1;
            if self.stops.contains(&t) {
                finish = "stop";
                break;
            }
            pend.extend(self.tok.decode(t));
            let cut = match std::str::from_utf8(&pend) {
                Ok(_) => pend.len(),
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(_) => pend.len(),
            };
            let piece = String::from_utf8_lossy(&pend[..cut]).into_owned();
            pend.drain(..cut);
            n_think += reader.thinking() as usize;
            if !reader.push(&piece, emit) {
                break;
            }
            if n_out == max || pos + 1 >= self.ctx {
                break;
            }
            if df_on {
                if let Some(nx) = queue.pop_front() {
                    t_cur = Some(nx);
                    pos += 1;
                    continue;
                }
                let nv = self.nv;
                let kmax = self.df_k.min(self.ctx.saturating_sub(pos + 1));
                let tk0 = std::time::Instant::now();
                let (mut drafts, confs) = self.df.as_mut().unwrap().propose(&self.m.w, t, pos as u32, kmax, nv)?;
                if self.df_conf > 0.0
                    && let Some(j) = confs.iter().position(|c| *c < self.df_conf)
                {
                    drafts.truncate(j);
                }
                let k = drafts.len();
                sp_tm[0] += tk0.elapsed().as_secs_f64();
                let mut input = Vec::with_capacity(k + 1);
                input.push(t);
                input.extend_from_slice(&drafts);
                let tk1 = std::time::Instant::now();
                self.m.verify_begin();
                let (acc, bonus) = if greedy_tp {
                    let picks = self.m.forward_argmax(&input, pos as u32, true)?;
                    let mut a = 0usize;
                    let b = loop {
                        let pick = picks[a];
                        if a == k || pick != drafts[a] {
                            break pick;
                        }
                        a += 1;
                    };
                    (a, b)
                } else {
                    vl.resize(input.len() * nv, 0.0);
                    self.m.forward(&input, pos as u32, &mut vl, true)?;
                    let mut a = 0usize;
                    let b = loop {
                        let pick = sp.pick(&vl[a * nv..(a + 1) * nv]);
                        if a == k || pick != drafts[a] {
                            break pick;
                        }
                        a += 1;
                    };
                    (a, b)
                };
                self.m.verify_commit(acc + 1);
                sp_tm[1] += tk1.elapsed().as_secs_f64();
                let tk2 = std::time::Instant::now();
                let f = self.m.dflash_features();
                let d = self.df.as_mut().unwrap();
                let nf = d.target_layers.len();
                let mut kept = Vec::with_capacity(nf * (acc + 1) * dm);
                for i in 0..nf {
                    for r in 0..acc + 1 {
                        kept.extend_from_slice(&f[i * input.len() * dm + r * dm..][..dm]);
                    }
                }
                d.inject(&kept, acc + 1, 0)?;
                sp_tm[2] += tk2.elapsed().as_secs_f64();
                self.seen.extend_from_slice(&input[..acc + 1]);
                queue.extend(drafts[..acc].iter().copied());
                queue.push_back(bonus);
                sp_passes += 1;
                sp_drafted += k;
                sp_accepted += acc;
                t_cur = queue.pop_front();
                pos += 1;
                continue;
            }
            if mtp_on {
                if let Some(nx) = queue.pop_front() {
                    t_cur = Some(nx);
                    pos += 1;
                    continue;
                }
                let nv = self.nv;
                let dmax = self.mtp_d.min(self.ctx.saturating_sub(pos + 1));
                let tk0 = std::time::Instant::now();
                let mut drafts = Vec::with_capacity(dmax);
                let mut cur_tok = t;
                let mut cur_h = h_last.clone();
                for step in 0..dmax {
                    let (dtok, conf, next_h) = self.m.mtp_step(cur_tok, &cur_h, (pos - 1 + step) as u32)?;
                    if self.mtp_conf > 0.0 && conf < self.mtp_conf {
                        break;
                    }
                    drafts.push(dtok);
                    cur_tok = dtok;
                    cur_h = next_h;
                }
                let k = drafts.len();
                sp_tm[0] += tk0.elapsed().as_secs_f64();
                let mut input = Vec::with_capacity(k + 1);
                input.push(t);
                input.extend_from_slice(&drafts);
                let tk1 = std::time::Instant::now();
                self.m.verify_begin();
                let (acc, bonus) = if greedy_tp {
                    let picks = self.m.forward_argmax(&input, pos as u32, true)?;
                    let mut a = 0usize;
                    let b = loop {
                        let pick = picks[a];
                        if a == k || pick != drafts[a] {
                            break pick;
                        }
                        a += 1;
                    };
                    (a, b)
                } else {
                    vl.resize(input.len() * nv, 0.0);
                    self.m.forward(&input, pos as u32, &mut vl, true)?;
                    let mut a = 0usize;
                    let b = loop {
                        let pick = sp.pick(&vl[a * nv..(a + 1) * nv]);
                        if a == k || pick != drafts[a] {
                            break pick;
                        }
                        a += 1;
                    };
                    (a, b)
                };
                self.m.verify_commit(acc + 1);
                // Save hidden state of the last accepted token (`acc`) for next MTP pass
                h_last.copy_from_slice(&self.m.last_hidden[acc * dm..(acc + 1) * dm]);
                sp_tm[1] += tk1.elapsed().as_secs_f64();
                // Sync MTP KV for accepted tokens past step 0 (step 0 already ran in mtp_step)
                let tk2 = std::time::Instant::now();
                if acc > 0 {
                    let h_sync = self.m.last_hidden[..acc * dm].to_vec();
                    self.m.mtp_prefill_kv(&drafts[..acc], &h_sync, pos as u32)?;
                }
                sp_tm[2] += tk2.elapsed().as_secs_f64();
                self.seen.extend_from_slice(&input[..acc + 1]);
                queue.extend(drafts[..acc].iter().copied());
                queue.push_back(bonus);
                sp_passes += 1;
                sp_drafted += k;
                sp_accepted += acc;
                t_cur = queue.pop_front();
                pos += 1;
                continue;
            }
            if greedy_tp {
                let picks = self.m.forward_argmax(&[t], pos as u32, false)?;
                t_cur = Some(picks[0]);
            } else if let Err(e) = self.fwd(&[t], pos as u32, Some(&mut last)) {
                let mut toks = self.seen.clone();
                toks.push(t);
                self.recover(&toks, &mut last, e)?;
            }
            self.seen.push(t);
            pos += 1;
        }

        self.kept = keep;
        self.timed = (read, prompt_s, prompt_s, n_out, tg.elapsed().as_secs_f64());
        self.replies += 1;
        if prof_on && n_out > 0 {
            let d = n_out as f64;
            let ph_s: Vec<String> = super::nemochonk::PHASES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let ns = super::nemochonk::PROF[i]
                        .load(std::sync::atomic::Ordering::Relaxed)
                        .saturating_sub(dph0[i]);
                    format!("{name}={:.2}s({:.2}ms/tok)", ns as f64 / 1e9, ns as f64 / 1e6 / d)
                })
                .collect();
            let tp_s = if self.m.is_tp() {
                let (syncs, bytes, wms, pms) = crate::tp::TpComm::prof_summary_and_reset();
                format!(
                    " tp_syncs={syncs} wire={:.2}MB wait={wms:.2}ms({:.2}ms/tok) pack={pms:.2}ms",
                    bytes as f64 / 1048576.0,
                    wms / d
                )
            } else {
                String::new()
            };
            eprintln!("torc-prof nemo decode n_out={n_out} wall={:.2}s{tp_s}", self.timed.4);
            eprintln!("torc-prof nemo decode phases: {}", ph_s.join(" | "));
        }
        if (df_on || mtp_on) && sp_passes > 0 {
            let inv = 1e3 / sp_passes as f64;
            let kind = if df_on { "DFlash2" } else { "MTP" };
            eprintln!(
                "torc-server: reply {} ({kind}): {n_out} tokens in {sp_passes} passes, {sp_accepted} of {sp_drafted} drafts kept ({:.1}%); ms/pass draft={:.2} verify={:.2} sync={:.2}",
                self.replies,
                100.0 * sp_accepted as f64 / sp_drafted.max(1) as f64,
                sp_tm[0] * inv,
                sp_tm[1] * inv,
                sp_tm[2] * inv
            );
        }
        reader.finish(emit);
        let calls: Vec<Call> = reader
            .calls
            .iter()
            .map(|(name, args)| Call {
                name: name.clone(),
                args: match serde_json::from_str(args) {
                    Ok(Value::Object(m)) => m,
                    _ => Default::default(),
                },
            })
            .collect();
        if !calls.is_empty() && finish == "stop" {
            finish = "tool_calls";
        }
        Ok(Reply { prompt: ids.len(), output: n_out, reasoning: n_think, finish, stop: None, calls })
    }

    fn kept(&self) -> usize {
        self.kept
    }

    fn timed(&self) -> (usize, f64, f64, usize, f64) {
        self.timed
    }

    fn replies(&self) -> u64 {
        self.replies
    }
}

pub fn open(path: &str, ctx: usize, name: Option<String>) -> Box<dyn Serve> {
    let t0 = std::time::Instant::now();
    let m = Nemo::load(path, ctx as u32).unwrap_or_else(|e| {
        eprintln!("{path}: {}", e.0);
        std::process::exit(1)
    });
    let tok = crate::tok::Tokenizer::open(path).unwrap_or_else(|e| {
        eprintln!("tokenizer: {}", e.0);
        std::process::exit(1)
    });
    let nv = m.n_vocab();
    let mut stops = Vec::new();
    if let Some(eos) =
        format::meta::Meta::parse(&m.w.file.metadata).ok().and_then(|x| x.u32("tokenizer.ggml.eos_token_id"))
    {
        stops.push(eos);
    }
    if stops.is_empty() {
        stops.push(2);
    }
    let name = name.unwrap_or_else(|| {
        std::path::Path::new(path).file_stem().map_or("nemochonk-nano".into(), |s| s.to_string_lossy().into_owned())
    });
    let mtp_d = match crate::switches::num::<usize>("TORC_MTP") {
        Some(d) => d.min(8),
        None => 0,
    };
    let mtp_conf = crate::switches::get("TORC_MTP_CONF").and_then(|v| v.parse::<f32>().ok()).unwrap_or(0.0);
    let mut e = Engine {
        m,
        tok,
        nv,
        ctx,
        seen: Vec::new(),
        marks: Vec::new(),
        pipe: None,
        stops,
        name,
        block: crate::tune::block().min(BLOCK_MAX),
        kept: 0,
        timed: (0, 0.0, 0.0, 0, 0.0),
        replies: 0,
        df: None,
        df_k: 0,
        df_conf: 0.0,
        mtp_d,
        mtp_conf,
    };
    e.pipe = super::pipe::Pipe::from_env(&e.m).unwrap_or_else(|er| {
        eprintln!("{}", er.0);
        std::process::exit(1)
    });
    // Warm-up turn
    let mut last = vec![0.0f32; nv];
    let _ = e.fwd(&[1u32; 4], 0, Some(&mut last));
    e.m.reset();
    if e.pipe.is_none()
        && let Some(dp) = crate::switches::get("TORC_DFLASH").filter(|s| !s.is_empty())
    {
        let win = crate::switches::num::<usize>("TORC_DFLASH_WIN").unwrap_or(ctx);
        let d = crate::models::qwen::dflash::Dflash::load(&dp, ctx, win).unwrap_or_else(|er| {
            eprintln!("{dp}: {}", er.0);
            std::process::exit(1)
        });
        let k = crate::switches::num::<usize>("TORC_DFLASH_K")
            .unwrap_or(d.block_size - 1)
            .min(d.block_size - 1);
        let conf = crate::switches::get("TORC_DFLASH_CONF")
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0);
        e.m.dflash_capture(&d.target_layers, d.window_cap());
        eprintln!(
            "torc-server: DFlash{} on ({} layers, block {}, k={k}, win={}, taps {:?})",
            if d.is_dflash2() { "2" } else { "" },
            d.h.n_layer,
            d.block_size,
            d.window_cap(),
            d.target_layers
        );
        e.df = Some(d);
        e.df_k = k;
        e.df_conf = conf;
    } else if e.pipe.is_none() && e.mtp_d > 0 && e.m.has_mtp() {
        eprintln!("torc-server: NemoChonk native MTP on (d={}, conf={})", e.mtp_d, e.mtp_conf);
    }
    eprintln!(
        "torc-server: NemoChonk ({}L, mtp={}), ctx {ctx}, loaded in {:.1} s (stops {:?})",
        e.m.h.n_layer,
        e.m.has_mtp(),
        t0.elapsed().as_secs_f64(),
        e.stops
    );
    Box::new(e)
}
