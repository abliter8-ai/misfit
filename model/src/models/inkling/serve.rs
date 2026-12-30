//! serve.rs - Inkling 2 Mini for torc-server (chat/serve.rs), one request at a time. Replies are greedy at
//! temperature 0, or sampled the way the Qwen engine samples (temperature, top_p, top_k, seed, penalties).
//!
//! The prompt is the model's own chat format (chat.rs), and the reply's messages go to the client as what they are:
//! thinking as reasoning, text as the text, a call as a tool call. It ends at <|content_model_end_sampling|>.
//!
//! A prompt that extends the last one reads only its new tokens. The keys and values are kept by position, but the
//! convolutions carry their last inputs along, so going on from a position needs their state as it was there. That
//! state is kept at the end of each prompt read (a mark): a next request that keeps the conversation up to there (the
//! usual case, the reply's reasoning dropped) goes on from the mark; one that differs earlier is read from the
//! nearest mark before, or from the start.

use super::chat::{Reader, prompt};
use super::inkling::{BLOCK_MAX, Ink};
use crate::api::Chat;
use crate::serve::{Call, Reply, Serve};
use serde_json::Value;

/// The marks kept: the ends of the last prompts read (on two machines, each in a worker mark slot of its own).
const MARKS: usize = 4;
const _: () = assert!(MARKS <= crate::pipe::MARK_SLOTS);

struct Engine {
    m: Ink,
    tok: crate::tok::Tokenizer,
    nv: usize,
    ctx: usize,
    /// the tokens the model has read, in order (its state is the one after them)
    seen: Vec<u32>,
    /// positions the convolution state is kept for, oldest first: (tokens read, state, the pipeline worker's mark
    /// slot holding its half)
    marks: Vec<(usize, Vec<f32>, usize)>,
    /// TORC_PIPE: the later layer passes on a second machine (pipe.rs)
    pipe: Option<super::pipe::Pipe>,
    stops: Vec<u32>,
    name: String,
    /// the prompt is read in blocks of this many tokens (TORC_BLOCK, at most BLOCK_MAX)
    block: usize,
    kept: usize,
    timed: (usize, f64, f64, usize, f64),
    replies: u64,
    /// chats saved on disk and loaded back (chat/saved.rs), on one machine without the GPU tier
    saved: crate::chat::saved::Saved,
    /// optional DFlash/DFlash2 drafter (TORC_DFLASH=<draft.torc>)
    df: Option<crate::models::qwen::dflash::Dflash>,
    df_k: usize,
    df_conf: f32,
    df_snaps: Vec<f32>,
    /// DFlash/DFlash2 KV snapshots aligned to `marks` positions for exact multi-turn prefix reuse.
    df_marks: Vec<(usize, crate::models::qwen::dflash::DflashSnap)>,
}

/// What saving a chat needs (chat/saved.rs): the model and the marks, since Inkling's state after a prompt is its
/// keys and values plus the convolution state as it was at the prompt's end, which a mark keeps.
struct Keep<'a> {
    m: &'a mut Ink,
    marks: &'a [(usize, Vec<f32>, usize)],
}

impl crate::chat::saved::Positional for Keep<'_> {
    /// Empty when no mark is kept at npos (the ring has gone past it): the chat is then not saved.
    fn state_bytes(&self, npos: usize) -> Vec<u8> {
        match self.marks.iter().find(|mk| mk.0 == npos) {
            Some(mk) => self.m.state_bytes_at(npos, &mk.1),
            None => Vec::new(),
        }
    }
    fn set_state_bytes(&mut self, npos: usize, b: &[u8]) -> format::Result<()> {
        self.m.set_state_bytes_at(npos, b)
    }
    // the saved file's layer count is its state's: one per layer pass, the looped layers' later passes included
    #[allow(clippy::misnamed_getters)]
    fn n_layer(&self) -> usize {
        self.m.h.n_pass
    }
}

impl Engine {
    /// The model's state made the one after ids[..p] for the largest p it can be (at most `keep`, which ids and the
    /// tokens read share): where it stands, a mark, or the start. Returns p.
    fn rewind(&mut self, keep: usize) -> format::Result<usize> {
        if keep == self.seen.len() {
            return Ok(keep);
        }
        self.marks.retain(|(p, _, _)| *p <= keep);
        match self.marks.last() {
            Some((p, state, slot)) => {
                if self.m.is_tp() {
                    self.m.load_mark(*slot, state)?;
                } else {
                    self.m.set_conv_state(state)?;
                }
                if let Some(pp) = self.pipe.as_mut() {
                    pp.load(*slot)?;
                }
                Ok(*p)
            }
            None => Ok(0),
        }
    }

    /// After an error on the link to the pipeline worker: a new connection (the worker's states start from zero),
    /// this machine's state from zero and no marks kept, then `toks` read again from position 0 with the last one's
    /// logits into `last`. Up to 3 tries; on one machine nothing is retried (its errors are not the link's). The
    /// bits do not depend on the blocks a sequence is read in, so the state is the one the error interrupted.
    fn recover(&mut self, toks: &[u32], last: &mut [f32], e: format::Error) -> format::Result<()> {
        if self.pipe.is_none() || toks.is_empty() {
            return Err(e);
        }
        let mut err = e;
        for tries in 1..=3 {
            eprintln!(
                "torc-server: {}; reconnecting, the {} tokens so far read again (try {tries} of 3)",
                err.0,
                toks.len()
            );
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

    /// A block through the model (both machines when piped), with the last row's logits into `last` when given; a
    /// piped block without them does not wait for the worker.
    fn fwd(&mut self, toks: &[u32], pos: u32, last: Option<&mut [f32]>) -> format::Result<()> {
        // a mark whose window the sliding-window passes' ring is about to overwrite can't be gone back to any more
        // (on two machines the worker's ring is the same length, so the same marks go there too)
        let upto = pos as usize + toks.len() - 1;
        let m = &self.m;
        self.marks.retain(|(p, _, _)| !m.ring_lost(*p, upto));
        match (self.pipe.as_mut(), last) {
            (Some(pp), l) => pp.forward(&mut self.m, toks, pos, l),
            (None, Some(l)) => self.m.forward(toks, pos, l, false),
            (None, None) => {
                let mut scratch = vec![0.0f32; self.nv];
                self.m.forward(toks, pos, &mut scratch, false)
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
        let ink0: [u64; 9] = std::array::from_fn(|i| super::inkling::PROF[i].load(std::sync::atomic::Ordering::Relaxed));
        let run0: [u64; 6] = std::array::from_fn(|i| crate::moe::RUN_NS[i].load(std::sync::atomic::Ordering::Relaxed));
        let attn0: Vec<u64> = crate::attn::ATTN_NS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
        let npu0 = crate::npu::stats();
        let npu_busy0 = crate::npu::busy_s().unwrap_or(0.0);
        // the longest prefix already read, kept one token short so the last prompt token runs for its logits
        let keep_raw = self.seen.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        let df_on = self.df.is_some() && self.pipe.is_none();
        let keep = if df_on {
            let synced = self.df.as_ref().is_some_and(|d| d.total_rows() == self.seen.len())
                && keep_raw == self.seen.len();
            let rewind_disabled = std::env::var("MISFIT_DFLASH_REWIND")
                .or_else(|_| std::env::var(concat!("TORC_", "DFLASH_REWIND")))
                .is_ok_and(|v| v == "0");
            let snap_pos = if !synced && !rewind_disabled {
                self.marks
                    .iter()
                    .filter(|(p, _, _)| *p <= keep_raw && self.df_marks.iter().any(|(dp, _)| *dp == *p))
                    .map(|(p, _, _)| *p)
                    .max()
            } else {
                None
            };
            if synced {
                keep_raw
            } else if let Some(sp) = snap_pos {
                self.m.dflash_clear();
                self.df_marks.retain(|(dp, _)| *dp <= sp);
                if let (Some(d), Some((_, snap))) = (self.df.as_mut(), self.df_marks.iter().rev().find(|(dp, _)| *dp == sp)) {
                    d.restore(snap);
                }
                sp
            } else {
                self.m.reset();
                self.m.dflash_clear();
                self.marks.clear();
                self.df_marks.clear();
                if let Some(d) = self.df.as_mut() {
                    d.reset();
                }
                0
            }
        } else {
            keep_raw
        };
        let mut last = vec![0.0f32; self.nv];
        let mut loaded = false;
        let mut t_cur: Option<u32> = None;
        // a chat saved on disk that the prompt begins with, when that is further on (and the chat being left saved,
        // from its mark, before anything here moves the state)
        let loaded_n = if df_on {
            0
        } else {
            self.saved.begin(&mut Keep { m: &mut self.m, marks: &self.marks }, &ids, keep)
        };
        // a mark gone back to through a broken link: the whole prompt is read again from a new connection
        let (keep, mut recovered) = if loaded_n > keep {
            // the marks past what the prompt and this machine share were over rows the load has written
            self.marks.retain(|(p, _, _)| *p <= keep);
            loaded = true;
            (loaded_n, false)
        } else {
            match self.rewind(keep) {
                Ok(k) => (k, false),
                Err(e) => {
                    self.recover(&ids, &mut last, e)?;
                    (0, true)
                }
            }
        };
        let _ = loaded;
        let greedy = c.temperature <= 0.0 && c.presence_penalty == 0.0 && c.frequency_penalty == 0.0;
        let tp0 = self.m.is_tp().then(crate::tp::TpComm::prof_detail_and_reset);
        self.seen = ids[..keep].to_vec();
        let mut p0 = keep;
        while p0 < ids.len() && !recovered {
            let p1 = (p0 + self.block).min(ids.len());
            let ids_b = ids[p0..p1].to_vec();
            if self.pipe.is_none() {
                let upto = p1 - 1;
                let m = &self.m;
                self.marks.retain(|(p, _, _)| !m.ring_lost(*p, upto));
                if p1 < ids.len() || max == 0 {
                    self.m.forward_no_logits(&ids_b, p0 as u32)?;
                } else if greedy {
                    t_cur = Some(self.m.forward_argmax(&ids_b, p0 as u32)?);
                } else {
                    self.m.forward(&ids_b, p0 as u32, &mut last, false)?;
                }
            } else if let Err(e) = self.fwd(&ids_b, p0 as u32, if p1 == ids.len() { Some(&mut last) } else { None }) {
                self.recover(&ids, &mut last, e)?;
                recovered = true;
            }
            p0 = p1;
        }
        // after a recovery the whole prompt was read again
        let keep = if recovered { 0 } else { keep };
        let read = ids.len() - keep;
        let prompt_s = tp.elapsed().as_secs_f64();
        if prof_on && read > 0 {
            let r = read as f64;
            let ink_s: Vec<String> = super::inkling::PHASES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let d = super::inkling::PROF[i].load(std::sync::atomic::Ordering::Relaxed).saturating_sub(ink0[i]);
                    format!("{name}={:.2}s({:.2}ms/tok)", d as f64 / 1e9, d as f64 / 1e6 / r)
                })
                .collect();
            let run_s: Vec<String> = crate::moe::RUN_PHASES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let d = crate::moe::RUN_NS[i].load(std::sync::atomic::Ordering::Relaxed).saturating_sub(run0[i]);
                    format!("{name}={:.2}s", d as f64 / 1e9)
                })
                .collect();
            let attn_s: Vec<String> = crate::attn::ATTN_PHASES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let d = crate::attn::ATTN_NS[i].load(std::sync::atomic::Ordering::Relaxed).saturating_sub(attn0[i]);
                    format!("{name}={:.2}s", d as f64 / 1e9)
                })
                .collect();
            let npu1 = crate::npu::stats();
            let npu_busy1 = crate::npu::busy_s().unwrap_or(0.0);
            let npu_dt = match (npu0, npu1) {
                (Some((s0, c0)), Some((s1, c1))) => format!("npu_calls={} npu_wait={:.2}s npu_busy={:.2}s", c1 - c0, s1 - s0, npu_busy1 - npu_busy0),
                _ => "npu=off".to_string(),
            };
            eprintln!("torc-prof ink prompt read={read} wall={prompt_s:.2}s {npu_dt}");
            if tp0.is_some() {
                let (syncs, bytes, pack_ms, post_ms, wait_ms, unpack_ms) = crate::tp::TpComm::prof_detail_and_reset();
                eprintln!(
                    "torc-prof ink tp: syncs={syncs} wire_mb={:.2} pack={pack_ms:.1}ms post={post_ms:.1}ms wait={wait_ms:.1}ms unpack={unpack_ms:.1}ms",
                    bytes as f64 / 1048576.0
                );
            }
            eprintln!("torc-prof ink phases: {}", ink_s.join(" | "));
            eprintln!("torc-prof ink moe_run: {}", run_s.join(" | "));
            eprintln!("torc-prof ink attn: {}", attn_s.join(" | "));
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
        if self.marks.len() == MARKS {
            self.marks.remove(0);
        }
        // the worker keeps its half of the mark in a slot no other mark kept here uses (a mark the broken link could
        // not take is not kept: the state itself is read again, so the reply goes on)
        let slot = (0..MARKS).find(|k| self.marks.iter().all(|m| m.2 != *k)).unwrap_or(0);
        let saved = if let Some(pp) = self.pipe.as_mut() {
            match pp.save(slot) {
                Err(e) => {
                    self.recover(&ids, &mut last, e)?;
                    false
                }
                Ok(()) => true,
            }
        } else if self.m.is_tp() {
            self.m.save_mark(slot)?;
            true
        } else {
            true
        };
        if saved {
            self.marks.push((ids.len(), self.m.conv_state(), slot));
            if df_on && let Some(d) = self.df.as_ref() {
                self.df_marks.retain(|(dp, _)| self.marks.iter().any(|(p, _, _)| p == dp));
                self.df_marks.push((ids.len(), d.snapshot()));
            }
        }
        self.saved.read(&ids);
        let dec_ink0: [u64; 9] = std::array::from_fn(|i| super::inkling::PROF[i].load(std::sync::atomic::Ordering::Relaxed));
        let dec_run0: [u64; 6] = std::array::from_fn(|i| crate::moe::RUN_NS[i].load(std::sync::atomic::Ordering::Relaxed));
        let dec_attn0: Vec<u64> = crate::attn::ATTN_NS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
        let dec_npu0 = crate::npu::stats();
        let dec_npu_busy0 = crate::npu::busy_s().unwrap_or(0.0);
        let dec_tp0 = (prof_on && self.m.is_tp()).then(crate::tp::TpComm::prof_detail_and_reset);
        let tg = std::time::Instant::now();
        let (mut pend, mut n_out, mut n_think) = (Vec::<u8>::new(), 0usize, 0usize);
        let mut finish = "length";
        let mut reader = Reader::new();
        let mut pos = ids.len();
        let mut sp = crate::chat::serve::sampling(c);
        let mut df_queue = std::collections::VecDeque::<u32>::new();
        let mut vl = Vec::<f32>::new();
        let (mut df_passes, mut df_drafted, mut df_accepted) = (0usize, 0usize, 0usize);
        let mut df_tm = [0.0f64; 4];
        if t_cur.is_none() && max > 0 {
            t_cur = Some(sp.pick(&last));
        }
        // no token asked for (max_tokens 0): the prompt is read and nothing is written, as on the Qwen engine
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
            // send whole UTF-8 characters only; a character split across tokens is held for the next one
            let cut = match std::str::from_utf8(&pend) {
                Ok(_) => pend.len(),
                Err(e) if e.error_len().is_none() => e.valid_up_to(),
                Err(_) => pend.len(),
            };
            let piece = String::from_utf8_lossy(&pend[..cut]).into_owned();
            pend.drain(..cut);
            n_think += reader.thinking() as usize;
            // the client has gone: the reply ends here
            if !reader.push(&piece, emit) {
                break;
            }
            if n_out == max || pos + 1 >= self.ctx {
                break;
            }
            if df_on {
                if let Some(nx) = df_queue.pop_front() {
                    t_cur = Some(nx);
                    pos += 1;
                    continue;
                }
                let dm = self.m.h.d_model;
                let nv = self.nv;
                let kmax = self.df_k.min(self.ctx.saturating_sub(pos + 1)).min(max.saturating_sub(n_out + 1));
                let tk0 = std::time::Instant::now();
                let (mut drafts, confs) = self.df.as_mut().unwrap().propose(&self.m.w, t, pos as u32, kmax, nv)?;
                if self.df_conf > 0.0
                    && let Some(j) = confs.iter().position(|c| *c < self.df_conf)
                {
                    drafts.truncate(j);
                }
                let k = drafts.len();
                df_tm[0] += tk0.elapsed().as_secs_f64();
                let mut input = Vec::with_capacity(k + 1);
                input.push(t);
                input.extend_from_slice(&drafts);
                vl.resize(input.len() * nv, 0.0);
                let stride = self.m.conv_state_len();
                let need_snaps = input.len() * stride;
                if self.df_snaps.len() < need_snaps {
                    self.df_snaps.resize(need_snaps, 0.0);
                }
                let tk1 = std::time::Instant::now();
                let (acc, bonus) = if greedy {
                    let picks = self.m.verify_argmax_with_snaps(&input, pos as u32, &mut self.df_snaps[..need_snaps])?;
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
                    self.m.verify_with_snaps(&input, pos as u32, &mut vl, &mut self.df_snaps[..need_snaps])?;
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
                df_tm[1] += tk1.elapsed().as_secs_f64();
                if acc + 1 < input.len() {
                    let tk_rb = std::time::Instant::now();
                    self.m.commit_verify_snap(acc, &self.df_snaps[acc * stride..(acc + 1) * stride])?;
                    df_tm[3] += tk_rb.elapsed().as_secs_f64();
                }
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
                df_tm[2] += tk2.elapsed().as_secs_f64();
                self.seen.extend_from_slice(&input[..acc + 1]);
                df_queue.extend(drafts[..acc].iter().copied());
                df_queue.push_back(bonus);
                df_passes += 1;
                df_drafted += k;
                df_accepted += acc;
                t_cur = df_queue.pop_front();
                pos += 1;
                continue;
            }
            if self.pipe.is_none() && greedy {
                t_cur = Some(self.m.forward_argmax(&[t], pos as u32)?);
            } else if let Err(e) = self.fwd(&[t], pos as u32, Some(&mut last)) {
                // the reply so far and t read again from a new connection; the reply goes on from there
                let mut toks = self.seen.clone();
                toks.push(t);
                self.recover(&toks, &mut last, e)?;
            }
            self.seen.push(t);
            pos += 1;
        }
        let dec_s = tg.elapsed().as_secs_f64();
        self.kept = keep;
        self.timed = (read, prompt_s, prompt_s, n_out, dec_s);
        self.replies += 1;
        if prof_on && n_out > 0 {
            let no = n_out as f64;
            let ink_s: Vec<String> = super::inkling::PHASES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let d = super::inkling::PROF[i].load(std::sync::atomic::Ordering::Relaxed).saturating_sub(dec_ink0[i]);
                    format!("{name}={:.2}s({:.2}ms/tok)", d as f64 / 1e9, d as f64 / 1e6 / no)
                })
                .collect();
            let run_s: Vec<String> = crate::moe::RUN_PHASES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let d = crate::moe::RUN_NS[i].load(std::sync::atomic::Ordering::Relaxed).saturating_sub(dec_run0[i]);
                    format!("{name}={:.2}s", d as f64 / 1e9)
                })
                .collect();
            let attn_s: Vec<String> = crate::attn::ATTN_PHASES
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let d = crate::attn::ATTN_NS[i].load(std::sync::atomic::Ordering::Relaxed).saturating_sub(dec_attn0[i]);
                    format!("{name}={:.2}s", d as f64 / 1e9)
                })
                .collect();
            let npu1 = crate::npu::stats();
            let npu_busy1 = crate::npu::busy_s().unwrap_or(0.0);
            let npu_dt = match (dec_npu0, npu1) {
                (Some((s0, c0)), Some((s1, c1))) => format!("npu_calls={} npu_wait={:.2}s npu_busy={:.2}s", c1 - c0, s1 - s0, npu_busy1 - dec_npu_busy0),
                _ => "npu=off".to_string(),
            };
            eprintln!("torc-prof ink decode out={n_out} wall={dec_s:.2}s {npu_dt}");
            if dec_tp0.is_some() {
                let (syncs, bytes, pack_ms, post_ms, wait_ms, unpack_ms) = crate::tp::TpComm::prof_detail_and_reset();
                eprintln!(
                    "torc-prof ink decode tp: syncs={syncs} wire_mb={:.2} pack={pack_ms:.1}ms post={post_ms:.1}ms wait={wait_ms:.1}ms unpack={unpack_ms:.1}ms",
                    bytes as f64 / 1048576.0
                );
            }
            eprintln!("torc-prof ink decode phases: {}", ink_s.join(" | "));
            eprintln!("torc-prof ink decode moe_run: {}", run_s.join(" | "));
            eprintln!("torc-prof ink decode attn: {}", attn_s.join(" | "));
        }
        if df_on && df_passes > 0 {
            let inv = 1e3 / df_passes as f64;
            let emitted_per_pass = (df_accepted + df_passes) as f64 / df_passes as f64;
            eprintln!(
                "torc-server: reply {}: {n_out} tokens in {df_passes} passes, {df_accepted} of {df_drafted} drafts kept ({:.1}%, {emitted_per_pass:.2} tok/pass); ms/pass draft={:.2} verify={:.2} inject={:.2} rollback={:.2}",
                self.replies,
                100.0 * df_accepted as f64 / df_drafted.max(1) as f64,
                df_tm[0] * inv,
                df_tm[1] * inv,
                df_tm[2] * inv,
                df_tm[3] * inv
            );
        }
        if let Some(h2s) = self.m.lm_head_2s_summary_and_reset() {
            eprintln!("torc-server: reply {}: {h2s}", self.replies);
        }
        crate::npu::usage_flush(&self.m.w, self.m.h.n_layer as u32, self.m.h.n_expert as u32);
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

    fn idle(&mut self) {
        self.saved.idle(&mut Keep { m: &mut self.m, marks: &self.marks });
    }
}

fn resolve_dflash_k(block_size: usize, env_k: Option<&str>, env_max: Option<&str>) -> (usize, Option<&'static str>) {
    let max_k = block_size.saturating_sub(1).max(1);
    let k = env_k
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(max_k)
        .clamp(1, max_k);
    let warn = env_max
        .filter(|s| !s.trim().is_empty())
        .map(|_| "MISFIT_DFLASH_MAX/TORC_DFLASH_MAX is ignored; use MISFIT_DFLASH_K to set draft depth");
    (k, warn)
}

fn slots_drafter_warning(dflash_env: Option<&str>, n_slots: usize) -> Option<String> {
    let path = dflash_env.map(str::trim).filter(|s| !s.is_empty())?;
    (n_slots >= 2).then(|| {
        format!(
            "torc-server: warning: MISFIT_SLOTS={n_slots} bypasses single-slot DFlash drafter ({path}); multi-slot drafting is not enabled"
        )
    })
}

/// Loads an Inkling 2 file for torc-server: the worker pool is up already, `ctx` is the context length and `name`
/// the name it is served under (the file's own when None).
pub fn open(path: &str, ctx: usize, name: Option<String>) -> Box<dyn Serve> {
    let t0 = std::time::Instant::now();
    crate::npu::own_usage(true);
    let m = Ink::load(path, ctx as u32).unwrap_or_else(|e| {
        eprintln!("{path}: {}", e.0);
        std::process::exit(1)
    });
    let tok = crate::tok::Tokenizer::open(path).unwrap_or_else(|e| {
        eprintln!("tokenizer: {}", e.0);
        std::process::exit(1)
    });
    let nv = m.n_vocab();
    // the end of the model's turn, and the file's own end token
    let mut stops: Vec<u32> = tok.find("<|content_model_end_sampling|>").into_iter().collect();
    if let Some(eos) =
        format::meta::Meta::parse(&m.w.file.metadata).ok().and_then(|x| x.u32("tokenizer.ggml.eos_token_id"))
        && !stops.contains(&eos)
    {
        stops.push(eos);
    }
    let name = name.unwrap_or_else(|| {
        std::path::Path::new(path).file_stem().map_or("inkling-2-mini".into(), |s| s.to_string_lossy().into_owned())
    });
    let mut e = Engine {
        m,
        tok,
        nv,
        ctx,
        seen: Vec::new(),
        marks: Vec::new(),
        stops,
        name,
        // TORC_BLOCK, else the tune file's (torc-tune), else Inkling's rule: 512 on one machine, 256 on two (Ink::load)
        block: crate::tune::block().min(BLOCK_MAX),
        pipe: None,
        kept: 0,
        timed: (0, 0.0, 0.0, 0, 0.0),
        replies: 0,
        // switched on below once it is known whether the model runs on one machine
        saved: crate::chat::saved::Saved::new(false, &[0; 32], ""),
        df: None,
        df_k: 0,
        df_conf: 0.0,
        df_snaps: Vec::new(),
        df_marks: Vec::new(),
    };
    // a warm-up turn, so the first request does not pay the first-use costs
    {
        e.pipe = super::pipe::Pipe::from_env(&e.m).unwrap_or_else(|er| {
            eprintln!("{}", er.0);
            std::process::exit(1)
        });
        if e.pipe.is_some() && e.m.is_tp() {
            eprintln!("torc-server: Inkling TP=2 cannot be combined with TORC_PIPE");
            std::process::exit(1);
        }
        // saved chats on disk: on one machine (a pipeline/TP worker's half of the state is not saved with them)
        e.saved = crate::chat::saved::Saved::new(e.pipe.is_none() && !e.m.is_tp(), &e.m.w.file.header.model_id, "inkling2");
        if e.m.is_tp() {
            let _ = e.m.forward_argmax(&[0u32; 16], 0);
            let _ = e.m.forward_argmax(&[0], 16);
        } else {
            let mut last = vec![0.0f32; nv];
            let _ = e.fwd(&[0u32; 16], 0, Some(&mut last));
            let _ = e.fwd(&[0], 16, Some(&mut last));
        }
        e.m.reset();
        if e.pipe.is_none()
            && let Some(dp) = crate::switches::get("TORC_DFLASH").filter(|s| !s.is_empty())
        {
            let win = crate::switches::num::<usize>("TORC_DFLASH_WIN").unwrap_or(ctx);
            let d = crate::models::qwen::dflash::Dflash::load(&dp, ctx, win).unwrap_or_else(|er| {
                eprintln!("{dp}: {}", er.0);
                std::process::exit(1)
            });
            let legacy_max = std::env::var("MISFIT_DFLASH_MAX")
                .ok()
                .or_else(|| std::env::var(concat!("TORC_", "DFLASH_MAX")).ok());
            let (k, k_warn) = resolve_dflash_k(
                d.block_size,
                crate::switches::get("TORC_DFLASH_K").as_deref(),
                legacy_max.as_deref(),
            );
            if let Some(w) = k_warn {
                eprintln!("torc-server: warning: {w}");
            }
            let conf = crate::switches::get("TORC_DFLASH_CONF")
                .and_then(|v| v.parse::<f32>().ok())
                .unwrap_or(0.0);
            e.m.dflash_capture(&d.target_layers, d.window_cap());
            eprintln!(
                "torc-server: DFlash{} on ({} layers, block {}, k={k}, conf={conf}, win={}, taps {:?})",
                if d.is_dflash2() { "2" } else { "" },
                d.h.n_layer,
                d.block_size,
                d.window_cap(),
                d.target_layers
            );
            e.df = Some(d);
            e.df_k = k;
            e.df_conf = conf;
        }
    }
    eprintln!("torc-server: Inkling 2, ctx {ctx}, loaded in {:.1} s (stops {:?})", t0.elapsed().as_secs_f64(), e.stops);
    Box::new(e)
}

struct DecodeReq {
    slot: usize,
    tok: u32,
    pos: u32,
    want_logits: bool,
}

enum DecodeOut {
    Pick(u32),
    Logits(Vec<f32>),
    Err(String),
}

struct HubState {
    busy: bool,
    active_decoders: usize,
    prefill_waiters: usize,
    pending: Vec<DecodeReq>,
    results: Vec<Option<DecodeOut>>,
}

struct InkBatchHub {
    m: std::cell::UnsafeCell<Ink>,
    state: std::sync::Mutex<HubState>,
    cv: std::sync::Condvar,
    nv: usize,
    slot_ctx: usize,
    block: usize,
}

// SAFETY: `Ink` inside `UnsafeCell` is exclusively accessed by the single thread that set `HubState::busy = true`
// under `state` mutex, with full acquire/release ordering enforced by `Mutex` + `Condvar`.
unsafe impl Send for InkBatchHub {}
unsafe impl Sync for InkBatchHub {}

struct ActiveDecoderGuard {
    hub: std::sync::Arc<InkBatchHub>,
    armed: bool,
}

impl Drop for ActiveDecoderGuard {
    fn drop(&mut self) {
        if self.armed {
            let mut g = self.hub.lock();
            g.active_decoders = g.active_decoders.saturating_sub(1);
            drop(g);
            self.hub.cv.notify_all();
        }
    }
}

impl InkBatchHub {
    fn lock(&self) -> std::sync::MutexGuard<'_, HubState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn acquire_exclusive(&self, as_prefill: bool) {
        let mut g = self.lock();
        if as_prefill {
            g.prefill_waiters += 1;
        }
        while g.busy {
            g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
        }
        if as_prefill {
            g.prefill_waiters = g.prefill_waiters.saturating_sub(1);
        }
        g.busy = true;
    }

    fn release_exclusive(&self, enter_decode: bool) {
        let mut g = self.lock();
        g.busy = false;
        if enter_decode {
            g.active_decoders += 1;
        }
        drop(g);
        self.cv.notify_all();
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_and_enter_decode(
        self: &std::sync::Arc<Self>,
        slot_id: usize,
        ids: &[u32],
        prev_seen: &[u32],
        marks: &mut Vec<(usize, Vec<f32>, usize)>,
        enter_decode: bool,
        greedy: bool,
        sp: &mut crate::models::qwen::sample::Sampling,
    ) -> format::Result<(usize, f64, Option<u32>, ActiveDecoderGuard)> {
        let tp = std::time::Instant::now();
        self.acquire_exclusive(true);
        // SAFETY: `acquire_exclusive` grants exclusive access to `self.m` until `release_exclusive`.
        let m = unsafe { &mut *self.m.get() };
        let sc = self.slot_ctx as u32;
        if let Err(e) = m.swap_slot(slot_id, sc) {
            self.release_exclusive(false);
            return Err(e);
        }
        let mut swapped_in = true;
        let res = (|| -> format::Result<(usize, Option<u32>)> {
            let keep_raw = prev_seen.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
            let keep = if keep_raw == prev_seen.len() {
                keep_raw
            } else {
                marks.retain(|(p, _, _)| *p <= keep_raw);
                match marks.last() {
                    Some((p, st, mk_slot)) => {
                        let gid = slot_id * MARKS + *mk_slot;
                        m.load_mark(gid, st)?;
                        *p
                    }
                    None => {
                        m.reset();
                        0
                    }
                }
            };
            let mut last = vec![0.0f32; self.nv];
            let mut first_tok = None;
            let mut p0 = keep;
            while p0 < ids.len() {
                let p1 = (p0 + self.block).min(ids.len());
                let upto = p1 - 1;
                marks.retain(|(p, _, _)| !m.ring_lost(*p, upto));
                if p1 < ids.len() || !enter_decode {
                    m.forward_no_logits(&ids[p0..p1], p0 as u32)?;
                } else if greedy {
                    first_tok = Some(m.forward_argmax(&ids[p0..p1], p0 as u32)?);
                } else {
                    m.forward(&ids[p0..p1], p0 as u32, &mut last, false)?;
                    first_tok = Some(sp.pick(&last));
                }
                p0 = p1;
                // Cooperative slice yield between prompt blocks so active streaming decoders never stall.
                if p0 < ids.len() && !self.lock().pending.is_empty() {
                    m.swap_slot(slot_id, sc)?;
                    swapped_in = false;
                    self.release_exclusive(false);
                    {
                        let mut g = self.lock();
                        while !g.pending.is_empty() && g.active_decoders > 0 {
                            let (ng, to) = self
                                .cv
                                .wait_timeout(g, std::time::Duration::from_millis(20))
                                .unwrap_or_else(|p| p.into_inner());
                            g = ng;
                            if to.timed_out() {
                                break;
                            }
                        }
                    }
                    self.acquire_exclusive(true);
                    m.swap_slot(slot_id, sc)?;
                    swapped_in = true;
                }
            }
            if marks.len() == MARKS {
                marks.remove(0);
            }
            let mk_slot = (0..MARKS).find(|k| marks.iter().all(|mk| mk.2 != *k)).unwrap_or(0);
            m.save_mark(slot_id * MARKS + mk_slot)?;
            marks.push((ids.len(), m.conv_state(), mk_slot));
            Ok((keep, first_tok))
        })();

        if swapped_in {
            let _ = m.swap_slot(slot_id, sc);
        }
        match res {
            Ok((keep, first_tok)) => {
                self.release_exclusive(enter_decode);
                let guard = ActiveDecoderGuard { hub: std::sync::Arc::clone(self), armed: enter_decode };
                Ok((keep, tp.elapsed().as_secs_f64(), first_tok, guard))
            }
            Err(e) => {
                self.release_exclusive(false);
                Err(e)
            }
        }
    }

    fn step_decode(&self, slot_id: usize, tok: u32, pos: u32, want_logits: bool) -> DecodeOut {
        let batch = {
            let mut g = self.lock();
            g.pending.push(DecodeReq { slot: slot_id, tok, pos, want_logits });
            self.cv.notify_all();
            let mut waited_coalesce = false;
            loop {
                if let Some(out) = g.results[slot_id].take() {
                    return out;
                }
                if !g.busy && g.prefill_waiters == 0 {
                    let target = g.active_decoders.max(1);
                    if g.pending.len() >= target || waited_coalesce {
                        g.busy = true;
                        break std::mem::take(&mut g.pending);
                    }
                    let (ng, to) = self
                        .cv
                        .wait_timeout(g, std::time::Duration::from_micros(1500))
                        .unwrap_or_else(|p| p.into_inner());
                    g = ng;
                    if to.timed_out() {
                        waited_coalesce = true;
                    }
                } else {
                    g = self.cv.wait(g).unwrap_or_else(|p| p.into_inner());
                }
            }
        };

        let b = batch.len();
        let slot_ids: Vec<usize> = batch.iter().map(|r| r.slot).collect();
        let toks: Vec<u32> = batch.iter().map(|r| r.tok).collect();
        let positions: Vec<u32> = batch.iter().map(|r| r.pos).collect();
        let any_want_logits = batch.iter().any(|r| r.want_logits);
        // SAFETY: `g.busy = true` acquired above gives exclusive access to `self.m`.
        let m = unsafe { &mut *self.m.get() };
        let outcomes: Vec<(usize, DecodeOut)> = if !any_want_logits {
            match m.forward_batch_slots_argmax(&slot_ids, &toks, &positions) {
                Ok(picks) => batch
                    .iter()
                    .zip(picks)
                    .map(|(req, p)| (req.slot, DecodeOut::Pick(p)))
                    .collect(),
                Err(e) => batch.iter().map(|req| (req.slot, DecodeOut::Err(e.0.clone()))).collect(),
            }
        } else {
            let mut lg = vec![0.0f32; b * self.nv];
            match m.forward_batch_slots(&slot_ids, &toks, &positions, &mut lg) {
                Ok(()) => batch
                    .iter()
                    .enumerate()
                    .map(|(i, req)| {
                        let row = &lg[i * self.nv..(i + 1) * self.nv];
                        if req.want_logits {
                            (req.slot, DecodeOut::Logits(row.to_vec()))
                        } else {
                            (req.slot, DecodeOut::Pick(crate::ops::argmax(row) as u32))
                        }
                    })
                    .collect(),
                Err(e) => batch.iter().map(|req| (req.slot, DecodeOut::Err(e.0.clone()))).collect(),
            }
        };

        let mut g = self.lock();
        let mut my_out = None;
        for (sl, out) in outcomes {
            if sl == slot_id {
                my_out = Some(out);
            } else {
                g.results[sl] = Some(out);
            }
        }
        g.busy = false;
        drop(g);
        self.cv.notify_all();
        my_out.unwrap_or_else(|| DecodeOut::Err("inkling slot batch: missing slot result".into()))
    }
}

struct SlotEngine {
    hub: std::sync::Arc<InkBatchHub>,
    slot_id: usize,
    tok: crate::tok::Tokenizer,
    stops: Vec<u32>,
    name: String,
    slot_ctx: usize,
    seen: Vec<u32>,
    marks: Vec<(usize, Vec<f32>, usize)>,
    kept: usize,
    timed: (usize, f64, f64, usize, f64),
    replies: u64,
}

impl Serve for SlotEngine {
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
        if ids.len() >= self.slot_ctx {
            return Err(crate::chat::serve::too_long(ids.len(), self.slot_ctx));
        }
        let max = c.max.min(self.slot_ctx - ids.len());
        let greedy = c.temperature <= 0.0 && c.presence_penalty == 0.0 && c.frequency_penalty == 0.0;
        let mut sp = crate::chat::serve::sampling(c);
        let (keep, prompt_s, first_tok, _decode_guard) =
            self.hub
                .prefill_and_enter_decode(self.slot_id, &ids, &self.seen, &mut self.marks, max > 0, greedy, &mut sp)?;
        let read = ids.len() - keep;
        self.seen = ids.clone();

        let tg = std::time::Instant::now();
        let (mut pend, mut n_out, mut n_think) = (Vec::<u8>::new(), 0usize, 0usize);
        let mut finish = "length";
        let mut reader = Reader::new();
        let mut pos = ids.len();
        let mut t_cur = first_tok;

        while n_out < max {
            let Some(t) = t_cur.take() else { break };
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
            if n_out == max || pos + 1 >= self.slot_ctx {
                break;
            }
            self.seen.push(t);
            match self.hub.step_decode(self.slot_id, t, pos as u32, !greedy) {
                DecodeOut::Pick(p) => t_cur = Some(p),
                DecodeOut::Logits(lg) => t_cur = Some(sp.pick(&lg)),
                DecodeOut::Err(msg) => return Err(format::Error(msg)),
            }
            pos += 1;
        }

        self.kept = keep;
        self.timed = (read, prompt_s, prompt_s, n_out, tg.elapsed().as_secs_f64());
        self.replies += 1;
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

/// Opens `n_slots` concurrent HTTP chat slots on Inkling 2 Mini with coalesced multi-slot continuous batching
/// (shared KLAY/NPU weights and one 492 MB output-head scan across all active decode slots).
pub fn open_slots(path: &str, ctx: usize, name: Option<String>, n_slots: usize) -> Vec<Box<dyn Serve + Send>> {
    if n_slots < 2 {
        eprintln!("torc-server: Inkling open_slots called with n_slots={n_slots}; use open() for 1 slot");
    }
    if let Some(w) = slots_drafter_warning(crate::switches::get("TORC_DFLASH").as_deref(), n_slots) {
        eprintln!("{w}");
    }
    let t0 = std::time::Instant::now();
    crate::npu::own_usage(true);
    let slot_ctx = crate::switches::num::<usize>("TORC_SLOT_CTX")
        .unwrap_or_else(|| (ctx / n_slots.max(1)).max(16384))
        .min(ctx)
        .max(2048);
    let mut m = Ink::load(path, slot_ctx as u32).unwrap_or_else(|e| {
        eprintln!("{path}: {}", e.0);
        std::process::exit(1)
    });
    let nv = m.n_vocab();
    let tok0 = crate::tok::Tokenizer::open(path).unwrap_or_else(|e| {
        eprintln!("tokenizer: {}", e.0);
        std::process::exit(1)
    });
    let mut stops: Vec<u32> = tok0.find("<|content_model_end_sampling|>").into_iter().collect();
    if let Some(eos) =
        format::meta::Meta::parse(&m.w.file.metadata).ok().and_then(|x| x.u32("tokenizer.ggml.eos_token_id"))
        && !stops.contains(&eos)
    {
        stops.push(eos);
    }
    let name = name.unwrap_or_else(|| {
        std::path::Path::new(path).file_stem().map_or("inkling-2-mini".into(), |s| s.to_string_lossy().into_owned())
    });
    m.ensure_slots(n_slots, slot_ctx as u32);
    // Warm up prefill and multi-slot decode paths so the first request pays no first-use cost.
    let sc = slot_ctx as u32;
    if m.swap_slot(0, sc).is_ok() {
        let _ = m.forward_no_logits(&[0u32; 16], 0);
        let _ = m.swap_slot(0, sc);
    }
    let sids: Vec<usize> = (0..n_slots).collect();
    let wtoks = vec![0u32; n_slots];
    let wpos = vec![0u32; n_slots];
    let _ = m.forward_batch_slots_argmax(&sids, &wtoks, &wpos);
    for s in 0..n_slots {
        m.reset_slot(s);
    }
    let hub = std::sync::Arc::new(InkBatchHub {
        m: std::cell::UnsafeCell::new(m),
        state: std::sync::Mutex::new(HubState {
            busy: false,
            active_decoders: 0,
            prefill_waiters: 0,
            pending: Vec::with_capacity(n_slots),
            results: (0..n_slots).map(|_| None).collect(),
        }),
        cv: std::sync::Condvar::new(),
        nv,
        slot_ctx,
        block: crate::tune::block().min(BLOCK_MAX),
    });
    eprintln!(
        "torc-server: Inkling 2 multi-slot batch hub ready (slots={n_slots}, slot_ctx={slot_ctx}, total_ctx={ctx}, loaded in {:.1} s, stops {:?})",
        t0.elapsed().as_secs_f64(),
        stops
    );
    (0..n_slots)
        .map(|i| {
            let tok = crate::tok::Tokenizer::open(path).unwrap_or_else(|e| {
                eprintln!("tokenizer: {}", e.0);
                std::process::exit(1)
            });
            Box::new(SlotEngine {
                hub: std::sync::Arc::clone(&hub),
                slot_id: i,
                tok,
                stops: stops.clone(),
                name: name.clone(),
                slot_ctx,
                seen: Vec::new(),
                marks: Vec::new(),
                kept: 0,
                timed: (0, 0.0, 0.0, 0, 0.0),
                replies: 0,
            }) as Box<dyn Serve + Send>
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_dflash_k_clamps_and_warns_on_legacy_max() {
        assert_eq!(resolve_dflash_k(8, None, None), (7, None));
        assert_eq!(resolve_dflash_k(8, Some("4"), None), (4, None));
        assert_eq!(resolve_dflash_k(8, Some("99"), None), (7, None));
        assert_eq!(resolve_dflash_k(8, Some("0"), None), (1, None));
        assert_eq!(resolve_dflash_k(8, None, Some("4")).0, 7);
        assert!(resolve_dflash_k(8, None, Some("4")).1.is_some());
        assert!(resolve_dflash_k(8, Some("4"), Some("4")).1.is_some());
        assert_eq!(resolve_dflash_k(8, Some("4"), Some("  ")).1, None);
    }

    #[test]
    fn slots_drafter_warning_flags_ignored_drafter() {
        assert!(slots_drafter_warning(None, 4).is_none());
        assert!(slots_drafter_warning(Some(""), 4).is_none());
        assert!(slots_drafter_warning(Some("/tmp/draft.torc"), 1).is_none());
        let w = slots_drafter_warning(Some("/tmp/draft.torc"), 2).expect("must warn");
        assert!(w.contains("MISFIT_SLOTS=2") && w.contains("bypasses"));
    }
}
