//! serve.rs - NemoChonk-Nano 95B A7B server engine (`chat/serve.rs::Serve`).
//!
//! Supports:
//! - Plain autoregressive decode (1-box or 2-box USB4 pipeline via `TORC_PIPE`)
//! - DFlash2 speculative decoding (`TORC_DFLASH=<draft.torc>`, `TORC_DFLASH_K`, `TORC_DFLASH_CONF`)
//! - Native `sm125` MTP speculative decoding (`TORC_MTP=1..5`, `TORC_DRAFT_VOCAB=<file>`)
//! - Full per-phase profiling (`TORC_PROF=1`) and Hexagon NPU offload (`TORC_NPU=1`).

use super::chat::{Reader, prompt_with_prefix_boundary};
use super::nemochonk::{BLOCK_MAX, Nemo};
use crate::api::Chat;
use crate::serve::{Call, Reply, Serve};
use serde_json::Value;

const MARKS: usize = 4;
const _: () = assert!(MARKS <= crate::pipe::MARK_SLOTS);

fn prefix_key(ident: u64, tokens: &[u32]) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(&ident.to_le_bytes());
    for t in tokens {
        h.update(&t.to_le_bytes());
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

fn compute_disk_ident(path: &str, m: &Nemo, nv: usize, mtp_on: bool) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(b"nemo-tekken-v1");
    h.update(path.as_bytes());
    h.update(&[0]);
    if let Ok(meta) = std::fs::metadata(path) {
        h.update(&meta.len().to_le_bytes());
        let mt = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        h.update(&mt.to_le_bytes());
    }
    for v in [m.h.n_layer as u64, m.h.d_model as u64, nv as u64, u64::from(mtp_on)] {
        h.update(&v.to_le_bytes());
    }
    let kv = crate::attn::kv_switch().ok().flatten().map_or("auto", |f| match f {
        crate::layers::attn::KvFmt::I8 => "8",
        crate::layers::attn::KvFmt::I16 => "16",
        crate::layers::attn::KvFmt::F32 => "f32",
    });
    h.update(kv.as_bytes());
    for var in ["TORC_TP_WORLD", "TORC_TP_RANK", "TORC_TP_MODE", "TORC_TP_WIRE", "TORC_TP_WIRE_PREFILL", "TORC_MTP_DRAFT_V", "TORC_DRAFT_VOCAB"] {
        h.update(var.as_bytes());
        h.update(crate::switches::get(var).unwrap_or_default().as_bytes());
        h.update(&[0]);
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

struct Engine {
    m: Nemo,
    tok: crate::tok::Tokenizer,
    nv: usize,
    ctx: usize,
    seen: Vec<u32>,
    marks: Vec<(usize, Vec<f32>, usize, Vec<f32>)>,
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
    suffix_draft: bool,
    disk_marks_on: bool,
    disk_ident: u64,
    pinned_index: Vec<Vec<u32>>,
    disk_index: Vec<Vec<u32>>,
}

impl Engine {
    fn rewind(&mut self, keep: usize) -> format::Result<(usize, Option<Vec<f32>>)> {
        if keep == self.seen.len() {
            let h = if self.m.last_hidden.len() >= self.m.h.d_model {
                Some(self.m.last_hidden[self.m.last_hidden.len() - self.m.h.d_model..].to_vec())
            } else {
                None
            };
            return Ok((keep, h));
        }
        self.marks.retain(|(p, _, _, _)| *p <= keep);
        match self.marks.last() {
            Some((p, state, slot, h_mark)) => {
                if self.m.is_tp() {
                    self.m.load_mark(*slot)?;
                } else if let Some(pp) = self.pipe.as_mut() {
                    self.m.set_rec_state_range(0, pp.split, state)?;
                    pp.load(*slot)?;
                } else {
                    self.m.set_rec_state(state)?;
                }
                Ok((*p, if h_mark.is_empty() { None } else { Some(h_mark.clone()) }))
            }
            None => {
                self.m.reset();
                Ok((0, None))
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

    fn save_checkpoint(&mut self, pos: usize, mtp_on: bool) {
        if self.marks.last().is_some_and(|m| m.0 == pos) {
            return;
        }
        if self.marks.len() == MARKS {
            self.marks.remove(0);
        }
        let slot = (0..MARKS).find(|k| self.marks.iter().all(|m| m.2 != *k)).unwrap_or(0);
        let dm = self.m.h.d_model;
        let h_mark = if mtp_on && self.m.last_hidden.len() >= dm {
            self.m.last_hidden[self.m.last_hidden.len() - dm..].to_vec()
        } else {
            Vec::new()
        };
        if self.m.is_tp() {
            let _ = self.m.save_mark(slot);
            self.marks.push((pos, Vec::new(), slot, h_mark));
        } else if let Some(pp) = self.pipe.as_mut() {
            let _ = pp.save(slot);
            let st = self.m.rec_state_range(0, pp.split);
            self.marks.push((pos, st, slot, h_mark));
        } else {
            let st = self.m.rec_state();
            self.marks.push((pos, st, slot, h_mark));
        }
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
        self.tok.encode(&prompt_with_prefix_boundary(c, &self.tok).0, true).map_or(0, |v| v.len())
    }

    fn reply(&mut self, c: &Chat, emit: &mut dyn FnMut(bool, &str) -> bool) -> format::Result<Reply> {
        let (prompt_str, prefix_byte_end) = prompt_with_prefix_boundary(c, &self.tok);
        let ids = self.tok.encode(&prompt_str, true).unwrap_or_default();
        if ids.is_empty() {
            return Err(format::Error("the prompt could not be tokenized".into()));
        }
        if ids.len() >= self.ctx {
            return Err(crate::chat::serve::too_long(ids.len(), self.ctx));
        }
        let sys_len = prefix_byte_end.and_then(|end| {
            let st = self.tok.encode(&prompt_str[..end], true).ok()?;
            (st.len() >= 512 && st.len() < ids.len() && ids[..st.len()] == st[..]).then_some(st.len())
        });
        let max = c.max.min(self.ctx - ids.len());
        let tp = std::time::Instant::now();
        let prof_on = crate::switches::get("TORC_PROF").is_some_and(|v| v != "0");
        let ph0: [u64; 8] = std::array::from_fn(|i| super::nemochonk::PROF[i].load(std::sync::atomic::Ordering::Relaxed));
        let npu0 = crate::npu::stats();
        let npu_busy0 = crate::npu::busy_s().unwrap_or(0.0);
        let npu_cp0 = crate::npu::copy_stats().unwrap_or((0.0, 0.0, 0.0, 0.0));

        let df_on = self.df.is_some() && self.pipe.is_none();
        let mtp_on = !df_on && self.mtp_d > 0 && self.m.has_mtp() && self.pipe.is_none();
        let keep_raw = self.seen.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        let (mut keep, mut h_at_keep) = if df_on {
            self.m.reset();
            self.marks.clear();
            if let Some(d) = self.df.as_mut() {
                d.reset();
            }
            (0, None)
        } else {
            self.rewind(keep_raw)?
        };
        if !df_on && self.disk_marks_on && self.pipe.is_none() {
            let t_lk = std::time::Instant::now();
            let mut candidates: Vec<(usize, bool, Vec<u32>)> = Vec::new();
            for t in &self.pinned_index {
                if t.len() < ids.len() && t.len() >= keep + 512 && ids.starts_with(t) {
                    candidates.push((t.len(), true, t.clone()));
                }
            }
            for t in &self.disk_index {
                if t.len() < ids.len() && t.len() >= keep + 512 && ids.starts_with(t) {
                    candidates.push((t.len(), false, t.clone()));
                }
            }
            candidates.sort_by_key(|c| std::cmp::Reverse((c.0, c.1)));
            let lookup_ms = t_lk.elapsed().as_secs_f64() * 1e3;
            for (n_tok, is_pinned, tok_prefix) in candidates {
                let t_load = std::time::Instant::now();
                let key = prefix_key(self.disk_ident, &tok_prefix);
                match self.m.load_disk_mark(key, self.disk_ident, n_tok, is_pinned)? {
                    Some(h_disk) => {
                        if mtp_on {
                            self.m.mtp_note_tokens(&ids[..n_tok])?;
                        }
                        self.marks.clear();
                        keep = n_tok;
                        h_at_keep = h_disk;
                        let restore_ms = t_load.elapsed().as_secs_f64() * 1e3;
                        eprintln!(
                            "torc-server: state_loaded kind={} matched={n_tok} total={} lookup_ms={lookup_ms:.2} restore_ms={restore_ms:.2}",
                            if is_pinned { "pinned" } else { "session" },
                            ids.len(),
                        );
                        break;
                    }
                    None => {
                        // Missing or corrupt on rank 0 or peer: reset cleanly and evict stale entry.
                        keep = 0;
                        h_at_keep = None;
                        self.marks.clear();
                        if is_pinned {
                            self.pinned_index.retain(|x| *x != tok_prefix);
                        } else {
                            self.disk_index.retain(|x| *x != tok_prefix);
                        }
                    }
                }
            }
        }
        let mut prev_h: Option<Vec<f32>> = h_at_keep;
        let mut last = vec![0.0f32; self.nv];
        let mut recovered = false;
        let mut p0 = keep;
        while p0 < ids.len() && !recovered {
            let mut p1 = (p0 + self.block).min(ids.len());
            let mut hit_sys_boundary = false;
            if !df_on && self.disk_marks_on && self.pipe.is_none()
                && let Some(sl) = sys_len
                && sl > p0 && sl <= p1
                && !self.pinned_index.iter().any(|t| t == &ids[..sl])
            {
                p1 = sl;
                hit_sys_boundary = true;
            }
            let ids_b = ids[p0..p1].to_vec();
            let is_last = p1 == ids.len();
            if let Err(e) = self.fwd(&ids_b, p0 as u32, if is_last { Some(&mut last) } else { None }) {
                self.recover(&ids, &mut last, e)?;
                recovered = true;
                prev_h = None;
            } else {
                if mtp_on {
                    let dm = self.m.h.d_model;
                    // Bridge seam across every block/disk-restore boundary (`(ids[p0], h[p0 - 1])` at `p0 - 1`).
                    if p0 > 0
                        && let Some(ref ph) = prev_h
                    {
                        self.m.mtp_prefill_kv(&ids[p0..p0 + 1], ph, (p0 - 1) as u32)?;
                    }
                    if p1 > p0 + 1 {
                        let n_kv = p1 - p0 - 1;
                        let h_slice = self.m.last_hidden[..n_kv * dm].to_vec();
                        self.m.mtp_prefill_kv(&ids[p0 + 1..p1], &h_slice, p0 as u32)?;
                    }
                    let blk_n = p1 - p0;
                    if self.m.last_hidden.len() >= blk_n * dm {
                        let tail0 = (blk_n - 1) * dm;
                        prev_h = Some(self.m.last_hidden[tail0..tail0 + dm].to_vec());
                    }
                }
                if hit_sys_boundary && crate::markfile::profile_keep() > 0 {
                    self.save_checkpoint(p1, mtp_on);
                    let t_sv = std::time::Instant::now();
                    let prefix_toks = ids[..p1].to_vec();
                    let key = prefix_key(self.disk_ident, &prefix_toks);
                    if let Ok(true) = self.m.save_disk_mark(key, self.disk_ident, p1, mtp_on, true)
                        && crate::markfile::save_pinned_tokens(key, self.disk_ident, &prefix_toks).is_ok()
                    {
                        self.pinned_index.push(prefix_toks);
                        eprintln!(
                            "torc-server: pinned_profile_saved tokens={p1} save_ms={:.2}",
                            t_sv.elapsed().as_secs_f64() * 1e3
                        );
                    }
                } else if !df_on && ids.len() > 2048 && p1 < ids.len() && p1 + self.block >= ids.len() {
                    self.save_checkpoint(p1, mtp_on);
                    if self.disk_marks_on
                        && self.pipe.is_none()
                        && ids.len() >= 8192
                        && crate::markfile::keep() > 0
                        && p1 >= sys_len.unwrap_or(0) + 2048
                        && !self.disk_index.iter().any(|t| t == &ids[..p1])
                    {
                        let t_sv = std::time::Instant::now();
                        let prefix_toks = ids[..p1].to_vec();
                        let key = prefix_key(self.disk_ident, &prefix_toks);
                        if let Ok(true) = self.m.save_disk_mark(key, self.disk_ident, p1, mtp_on, false)
                            && crate::markfile::save_tokens(key, self.disk_ident, &prefix_toks).is_ok()
                        {
                            self.disk_index.push(prefix_toks);
                            eprintln!(
                                "torc-server: session_mark_saved tokens={p1} save_ms={:.2}",
                                t_sv.elapsed().as_secs_f64() * 1e3
                            );
                        }
                    }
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
            let npu_cp1 = crate::npu::copy_stats().unwrap_or((0.0, 0.0, 0.0, 0.0));
            let npu_dt = match (npu0, npu1) {
                (Some((s0, c0)), Some((s1, c1))) => {
                    format!(
                        "npu_calls={} npu_wait={:.2}s npu_busy={:.2}s npu_cp(b={:.2}s,in={:.2}s,q={:.2}s,out={:.2}s)",
                        c1 - c0,
                        s1 - s0,
                        npu_busy1 - npu_busy0,
                        npu_cp1.0 - npu_cp0.0,
                        npu_cp1.1 - npu_cp0.1,
                        npu_cp1.2 - npu_cp0.2,
                        npu_cp1.3 - npu_cp0.3,
                    )
                }
                _ => "npu=off".to_string(),
            };
            let tp_dt = if self.m.is_tp() {
                let (syncs, bytes, wms, pms) = crate::tp::TpComm::prof_summary_and_reset();
                let post_ms = crate::tp::TP_POST_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6;
                format!(" tp_syncs={syncs} wire={:.1}MB wait={wms:.1}ms post={post_ms:.1}ms pack={pms:.1}ms", bytes as f64 / 1048576.0)
            } else {
                String::new()
            };
            let fb_calls = super::nemochonk::MM_CPU_FB_CALLS.swap(0, std::sync::atomic::Ordering::Relaxed);
            let fb_s = super::nemochonk::MM_CPU_FB_NS.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
            eprintln!("torc-prof nemo prompt read={read} wall={prompt_s:.2}s {npu_dt}{tp_dt} cpu_fb={fb_calls}({fb_s:.2}s)");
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

        // Save mark after prompt (works for single-box, pipeline, AND TP=2 via OP_MARK_SAVE, including MTP!)
        if !df_on {
            self.save_checkpoint(ids.len(), mtp_on);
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
        let (mut sp_passes, mut sp_drafted, mut sp_accepted, mut sp_sfx_passes) = (0usize, 0usize, 0usize, 0usize);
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
                let mut used_suffix = false;
                if self.suffix_draft && dmax > 0 {
                    // Zero-cost copy-from-context suffix drafter (4-gram then 3-gram reverse search over prompt + output)
                    let mut hist_tail = [0u32; 4];
                    let slen = self.seen.len();
                    for ng in [4usize, 3usize] {
                        if slen + 1 < ng || slen < ng {
                            continue;
                        }
                        for j in 0..ng - 1 {
                            hist_tail[j] = self.seen[slen - (ng - 1) + j];
                        }
                        hist_tail[ng - 1] = t;
                        let needle = &hist_tail[..ng];
                        let search_end = slen.saturating_sub(ng);
                        let mut found = None;
                        for start in (0..search_end).rev() {
                            if &self.seen[start..start + ng] == needle {
                                found = Some(start + ng);
                                break;
                            }
                        }
                        if let Some(mpos) = found {
                            let take = (self.seen.len() - mpos).min(dmax.max(4)).min(self.ctx.saturating_sub(pos + 1));
                            if take > 0 {
                                drafts.extend_from_slice(&self.seen[mpos..mpos + take]);
                                used_suffix = true;
                                sp_sfx_passes += 1;
                                break;
                            }
                        }
                    }
                }
                if !used_suffix {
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
                let prev_h_last = if used_suffix { Some(h_last.clone()) } else { None };
                h_last.copy_from_slice(&self.m.last_hidden[acc * dm..(acc + 1) * dm]);
                sp_tm[1] += tk1.elapsed().as_secs_f64();
                // Sync MTP KV for accepted tokens (if suffix skipped mtp_step(t), also fill (t, prev_h_last) at pos-1!)
                let tk2 = std::time::Instant::now();
                if let Some(ref ph) = prev_h_last {
                    self.m.mtp_prefill_kv(&[t], ph, (pos - 1) as u32)?;
                }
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
            if let Some(h2s) = self.m.lm_head_2s_summary_and_reset() {
                eprintln!("torc-prof nemo {h2s}");
            }
        }
        if (df_on || mtp_on) && sp_passes > 0 {
            let inv = 1e3 / sp_passes as f64;
            let kind = if df_on { "DFlash2" } else { "MTP" };
            let sfx_tag = if sp_sfx_passes > 0 { format!(" (suffix={sp_sfx_passes})") } else { String::new() };
            eprintln!(
                "torc-server: reply {} ({kind}{sfx_tag}): {n_out} tokens in {sp_passes} passes, {sp_accepted} of {sp_drafted} drafts kept ({:.1}%); ms/pass draft={:.2} verify={:.2} sync={:.2}",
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
    let disk_marks_on = crate::switches::get("TORC_NEMO_DISK_MARKS").is_none_or(|v| v != "0");
    let has_dflash = crate::switches::get("TORC_DFLASH").is_some_and(|s| !s.is_empty());
    let disk_ident = compute_disk_ident(path, &m, nv, !has_dflash && mtp_d > 0 && m.has_mtp());
    let pinned_index = if !has_dflash && disk_marks_on && crate::markfile::profile_keep() > 0 {
        crate::markfile::index_pinned(disk_ident)
    } else {
        Vec::new()
    };
    let disk_index = if !has_dflash && disk_marks_on && crate::markfile::keep() > 0 {
        crate::markfile::index(disk_ident)
    } else {
        Vec::new()
    };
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
        suffix_draft: crate::switches::on("TORC_SUFFIX_DRAFT"),
        disk_marks_on,
        disk_ident,
        pinned_index,
        disk_index,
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
