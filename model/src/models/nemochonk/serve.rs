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

fn parse_block_long() -> Option<(usize, usize)> {
    crate::switches::get("TORC_BLOCK_LONG").and_then(|v| {
        let mut it = v.split(',').map(|x| x.trim().parse::<usize>().ok());
        let b = it.next()??;
        let n = it.next().flatten().unwrap_or(2048);
        (b > 0).then_some((b.min(BLOCK_MAX), n))
    })
}

fn prefix_key(ident: u64, tokens: &[u32]) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(&ident.to_le_bytes());
    for t in tokens {
        h.update(&t.to_le_bytes());
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

/// Zero-cost copy-from-context suffix drafter (4-gram then 3-gram reverse search over `seen`).
pub(crate) fn find_suffix_draft(seen: &[u32], cur_tok: u32, max_take: usize) -> Vec<u32> {
    if max_take == 0 {
        return Vec::new();
    }
    let slen = seen.len();
    let mut hist_tail = [0u32; 4];
    for ng in [4usize, 3usize] {
        if slen < ng {
            continue;
        }
        for j in 0..ng - 1 {
            hist_tail[j] = seen[slen - (ng - 1) + j];
        }
        hist_tail[ng - 1] = cur_tok;
        let needle = &hist_tail[..ng];
        let search_end = slen.saturating_sub(ng);
        let mut found = None;
        for start in (0..search_end).rev() {
            if &seen[start..start + ng] == needle {
                found = Some(start + ng);
                break;
            }
        }
        if let Some(mpos) = found {
            let take = (slen - mpos).min(max_take);
            if take > 0 {
                return seen[mpos..mpos + take].to_vec();
            }
        }
    }
    Vec::new()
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
    for var in [
        "TORC_TP_WORLD",
        "TORC_TP_RANK",
        "TORC_TP_MODE",
        "TORC_PIPE_SPLIT",
        "TORC_TP_WIRE",
        "TORC_TP_WIRE_PREFILL",
        "TORC_ATTN_FAST",
        "TORC_ATTN_Q8",
        "TORC_MTP_DRAFT_V",
        "TORC_MTP_SMART_VOCAB",
        "TORC_DRAFT_VOCAB",
        "TORC_OVERRIDE_FILE",
        "TORC_OVERRIDE_HQ",
    ] {
        h.update(var.as_bytes());
        h.update(crate::switches::get(var).unwrap_or_default().as_bytes());
        h.update(&[0]);
    }
    if let Some(ov) = crate::switches::get("TORC_OVERRIDE_FILE").filter(|s| !s.is_empty())
        && let Ok(meta) = std::fs::metadata(&ov)
    {
        h.update(&meta.len().to_le_bytes());
        let mt = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_secs());
        h.update(&mt.to_le_bytes());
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
    block_long: Option<(usize, usize)>,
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
        let sfx_on = !df_on && self.suffix_draft && self.pipe.is_none();
        let spec_on = mtp_on || sfx_on;
        let keep_raw = self.seen.iter().zip(&ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        let (mut keep, mut h_at_keep) = if df_on {
            if keep_raw > 0 && keep_raw == self.seen.len() {
                (keep_raw, None)
            } else {
                self.m.reset();
                self.marks.clear();
                if let Some(d) = self.df.as_mut() {
                    d.reset();
                }
                (0, None)
            }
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
        let mtp_tail = if mtp_on {
            let raw = crate::switches::num::<usize>("TORC_MTP_TAIL").unwrap_or(if self.m.is_tp() { 2048 } else { 0 });
            if raw == 0 { 0 } else { raw.max(self.m.h.idx_top_k) }
        } else {
            0
        };
        let will_save_pinned = !df_on
            && self.disk_marks_on
            && self.pipe.is_none()
            && crate::markfile::profile_keep() > 0
            && sys_len.is_some_and(|sl| sl > keep && !self.pinned_index.iter().any(|t| t == &ids[..sl]));
        let mtp_tail_start = if mtp_tail > 0 && ids.len() > keep + mtp_tail {
            ids.len() - mtp_tail
        } else {
            0
        };
        // A trunk-only session mark carries no draft rows. Ignore the empty prefix
        // in the draft cache when the prompt resumes just before its last token.
        let mut skipped_mtp_kv = self.m.is_hybrid_pp_tp() && mtp_on && keep > 0 && prev_h.is_none();
        let mut restarted_mtp_kv = false;
        let mut p0 = keep;
        // A cold prompt goes through three independent stages. Return the final hidden rows
        // with the recurrent and attention states, so the two peers never rerun the MTP tail.
        let pp_end = ids.len().saturating_sub(2);
        let draft_rows = if mtp_on { mtp_tail.saturating_sub(1).min(pp_end) } else { 0 };
        let hybrid = self.m.is_hybrid_pp_tp()
            && p0 == 0
            && !df_on
            && pp_end >= self.block
            && (!mtp_on || (draft_rows > 0 && draft_rows <= super::nemochonk::BLOCK_MAX))
            && !will_save_pinned;
        if hybrid {
            self.m.prefill_hybrid_pp3(&ids[..pp_end], self.block, draft_rows)?;
            if mtp_on {
                let first = pp_end - draft_rows;
                self.m.mtp_note_tokens(&ids[..pp_end])?;
                self.m.mtp_set_kv_start(first);
                let hidden = std::mem::take(&mut self.m.last_hidden);
                let dm = self.m.h.d_model;
                for (i, ts) in ids[first + 1..pp_end].chunks(self.block).enumerate() {
                    let off = i * self.block;
                    self.m.mtp_prefill_kv(ts, &hidden[off * dm..(off + ts.len()) * dm], (first + off) as u32)?;
                }
                prev_h = Some(hidden[hidden.len() - dm..].to_vec());
                skipped_mtp_kv = first > 0;
                restarted_mtp_kv = true;
            }
            p0 = pp_end;
        }
        while p0 < ids.len() && !recovered {
            let step = match self.block_long {
                Some((bl, thr)) if ids.len() - p0 >= thr => bl,
                _ => self.block,
            };
            let mut p1 = (p0 + step).min(ids.len());
            if hybrid && p0 == pp_end && ids.len() > 2048 {
                // Reach the normal penultimate checkpoint, then compute the first logits on TP2.
                p1 = p0 + 1;
            }
            let mut hit_sys_boundary = false;
            if !df_on && self.disk_marks_on && self.pipe.is_none()
                && let Some(sl) = sys_len
                && sl > p0 && sl <= p1
                && !self.pinned_index.iter().any(|t| t == &ids[..sl])
            {
                p1 = sl;
                hit_sys_boundary = true;
            }
            if mtp_tail_start > p0 && mtp_tail_start < p1 && !(will_save_pinned && p1 <= sys_len.unwrap_or(0)) {
                p1 = mtp_tail_start;
            }
            let ids_b = ids[p0..p1].to_vec();
            let is_last = p1 == ids.len();
            let fill_for_pinned = will_save_pinned && p1 <= sys_len.unwrap_or(0);
            let skip_this_mtp = mtp_tail_start > 0 && p1 <= mtp_tail_start && !fill_for_pinned;
            if mtp_on && self.m.is_pp() {
                self.m.set_pp_mtp_flags(if skip_this_mtp { 32 } else { 16 });
                if skip_this_mtp {
                    skipped_mtp_kv = true;
                }
            }
            if let Err(e) = self.fwd(&ids_b, p0 as u32, if is_last { Some(&mut last) } else { None }) {
                self.recover(&ids, &mut last, e)?;
                recovered = true;
                prev_h = None;
                skipped_mtp_kv = false;
            } else {
                if mtp_on && !self.m.is_pp() {
                    let dm = self.m.h.d_model;
                    if skip_this_mtp {
                        let _ = self.m.mtp_note_tokens(&ids_b);
                        skipped_mtp_kv = true;
                    } else {
                        if skipped_mtp_kv && !restarted_mtp_kv {
                            let kv_s = if p0 > 0 && prev_h.is_some() { p0 - 1 } else { p0 };
                            self.m.mtp_set_kv_start(kv_s);
                            restarted_mtp_kv = true;
                        }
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
                    }
                    let blk_n = p1 - p0;
                    if self.m.last_hidden.len() >= blk_n * dm {
                        let tail0 = (blk_n - 1) * dm;
                        prev_h = Some(self.m.last_hidden[tail0..tail0 + dm].to_vec());
                    }
                }
                if hit_sys_boundary && crate::markfile::profile_keep() > 0 {
                    let inc_mtp = mtp_on && !skipped_mtp_kv;
                    self.save_checkpoint(p1, inc_mtp);
                    let t_sv = std::time::Instant::now();
                    let prefix_toks = ids[..p1].to_vec();
                    let key = prefix_key(self.disk_ident, &prefix_toks);
                    if let Ok(true) = self.m.save_disk_mark(key, self.disk_ident, p1, inc_mtp, true)
                        && crate::markfile::save_pinned_tokens(key, self.disk_ident, &prefix_toks).is_ok()
                    {
                        self.pinned_index.push(prefix_toks);
                        eprintln!(
                            "torc-server: pinned_profile_saved tokens={p1} save_ms={:.2}",
                            t_sv.elapsed().as_secs_f64() * 1e3
                        );
                    }
                } else if !df_on && ids.len() > 2048 && p1 < ids.len() && p1 + self.block >= ids.len() {
                    let inc_mtp = mtp_on && !skipped_mtp_kv;
                    self.save_checkpoint(p1, inc_mtp);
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
                        if let Ok(true) = self.m.save_disk_mark(key, self.disk_ident, p1, inc_mtp, false)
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
            let hot_toks = super::nemochonk::NPU_HOT_TOKS.swap(0, std::sync::atomic::Ordering::Relaxed);
            let tot_toks = super::nemochonk::MOE_TOTAL_TOKS.swap(0, std::sync::atomic::Ordering::Relaxed);
            let hot_pct = if tot_toks > 0 { 100.0 * hot_toks as f64 / tot_toks as f64 } else { 0.0 };
            eprintln!("torc-prof nemo prompt read={read} wall={prompt_s:.2}s {npu_dt}{tp_dt} cpu_fb={fb_calls}({fb_s:.2}s) npu_hot={hot_toks}/{tot_toks}({hot_pct:.1}%)");
            eprintln!("torc-prof nemo phases: {}", ph_s.join(" | "));
            #[cfg(feature = "hip")]
            if let Some(hs) = kernels::hip::prof_summary_and_reset() {
                eprintln!("torc-prof nemo prompt {hs}");
            }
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
        let greedy_tp = self.m.has_fast_argmax() && c.temperature <= 0.0 && c.presence_penalty == 0.0 && c.frequency_penalty == 0.0;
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
        let _decode_width = crate::pool::Width::decode();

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
            if spec_on {
                if let Some(nx) = queue.pop_front() {
                    t_cur = Some(nx);
                    pos += 1;
                    continue;
                }
                let nv = self.nv;
                let base_d = if mtp_on { self.mtp_d } else { 4 };
                let dmax = base_d.min(self.ctx.saturating_sub(pos + 1));
                let tk0 = std::time::Instant::now();
                let mut drafts = Vec::with_capacity(dmax);
                let mut used_suffix = false;
                if self.suffix_draft && dmax > 0 {
                    let max_take = dmax.max(4).min(self.ctx.saturating_sub(pos + 1));
                    let sfx = find_suffix_draft(&self.seen, t, max_take);
                    if !sfx.is_empty() {
                        drafts = sfx;
                        used_suffix = true;
                        sp_sfx_passes += 1;
                    }
                }
                if !used_suffix && mtp_on {
                    if self.m.is_pp() {
                        drafts = self.m.pp_mtp_draft(t, (pos - 1) as u32, dmax, self.mtp_conf)?;
                    } else {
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
                }
                // Standalone suffix mode with no n-gram match: fall through to zero-overhead single-token decode.
                if !mtp_on && drafts.is_empty() {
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
                    continue;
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
                if mtp_on {
                    if self.m.is_pp() {
                        self.m.pp_mtp_sync(t, &drafts[..acc], bonus, pos as u32, used_suffix)?;
                    } else {
                        // Save hidden state of the last accepted token (`acc`) for next MTP pass
                        let prev_h_last = if used_suffix { Some(h_last.clone()) } else { None };
                        h_last.copy_from_slice(&self.m.last_hidden[acc * dm..(acc + 1) * dm]);
                        // Sync MTP KV for accepted tokens (if suffix skipped mtp_step(t), also fill (t, prev_h_last) at pos-1!)
                        if let Some(ref ph) = prev_h_last {
                            self.m.mtp_prefill_kv(&[t], ph, (pos - 1) as u32)?;
                        }
                        if acc > 0 {
                            let h_sync = self.m.last_hidden[..acc * dm].to_vec();
                            self.m.mtp_prefill_kv(&drafts[..acc], &h_sync, pos as u32)?;
                        }
                        let _ = self.m.mtp_note_tokens(&[t, bonus]);
                    }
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
            #[cfg(feature = "hip")]
            if let Some(hs) = kernels::hip::prof_summary_and_reset() {
                eprintln!("torc-prof nemo decode {hs}");
            }
            if let Some(h2s) = self.m.lm_head_2s_summary_and_reset() {
                eprintln!("torc-prof nemo {h2s}");
            }
        }
        if (df_on || mtp_on || sfx_on) && sp_passes > 0 {
            let inv = 1e3 / sp_passes as f64;
            let kind = if df_on {
                "DFlash2"
            } else if mtp_on {
                "MTP"
            } else {
                "Suffix"
            };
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
    let block = crate::tune::block().min(BLOCK_MAX);
    let block_long = parse_block_long();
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
        block,
        block_long,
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
        eprintln!("torc-server: NemoChonk native MTP on (d={}, conf={}, suffix={})", e.mtp_d, e.mtp_conf, e.suffix_draft);
    } else if e.pipe.is_none() && e.suffix_draft {
        eprintln!("torc-server: NemoChonk standalone suffix drafting on (MTP off)");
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
    pinned_index: Vec<Vec<u32>>,
    disk_index: Vec<Vec<u32>>,
}

struct NemoBatchHub {
    m: std::cell::UnsafeCell<Nemo>,
    state: std::sync::Mutex<HubState>,
    cv: std::sync::Condvar,
    nv: usize,
    slot_ctx: usize,
    block: usize,
    block_long: Option<(usize, usize)>,
    disk_marks_on: bool,
    disk_ident: u64,
}

// SAFETY: `Nemo` inside `UnsafeCell` is exclusively accessed by the single thread that set `HubState::busy = true`
// under `state` mutex, with full acquire/release ordering enforced by `Mutex` + `Condvar`.
unsafe impl Send for NemoBatchHub {}
unsafe impl Sync for NemoBatchHub {}

struct ActiveDecoderGuard {
    hub: std::sync::Arc<NemoBatchHub>,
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

impl NemoBatchHub {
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

    fn prefill_and_enter_decode(
        self: &std::sync::Arc<Self>,
        slot_id: usize,
        ids: &[u32],
        prev_seen: &[u32],
        sys_len: Option<usize>,
        greedy: bool,
        enter_decode: bool,
        sp: &mut crate::models::qwen::sample::Sampling,
    ) -> format::Result<(usize, f64, Option<u32>, ActiveDecoderGuard)> {
        let tp = std::time::Instant::now();
        self.acquire_exclusive(true);
        // SAFETY: `self.acquire_exclusive` guarantees single-thread exclusive access until `release_exclusive`.
        let m = unsafe { &mut *self.m.get() };
        let sc = self.slot_ctx as u32;
        if let Err(e) = m.swap_slot(slot_id, sc) {
            self.release_exclusive(false);
            return Err(e);
        }
        let mut swapped_in = true;
        let res = (|| -> format::Result<(usize, Option<u32>)> {
            let keep_raw = prev_seen.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
            let mut keep = if keep_raw > 0 && keep_raw == prev_seen.len() {
                keep_raw
            } else {
                m.reset();
                0
            };
            if self.disk_marks_on {
                let mut candidates: Vec<(usize, bool, Vec<u32>)> = Vec::new();
                {
                    let g = self.lock();
                    for t in &g.pinned_index {
                        if t.len() < ids.len() && t.len() >= keep + 512 && ids.starts_with(t) {
                            candidates.push((t.len(), true, t.clone()));
                        }
                    }
                    for t in &g.disk_index {
                        if t.len() < ids.len() && t.len() >= keep + 512 && ids.starts_with(t) {
                            candidates.push((t.len(), false, t.clone()));
                        }
                    }
                }
                candidates.sort_by_key(|c| std::cmp::Reverse((c.0, c.1)));
                for (n_tok, is_pinned, tok_prefix) in candidates {
                    match m.load_disk_mark(prefix_key(self.disk_ident, &tok_prefix), self.disk_ident, n_tok, is_pinned)? {
                        Some(_) => {
                            keep = n_tok;
                            break;
                        }
                        None => {
                            keep = 0;
                            let mut g = self.lock();
                            if is_pinned {
                                g.pinned_index.retain(|x| *x != tok_prefix);
                            } else {
                                g.disk_index.retain(|x| *x != tok_prefix);
                            }
                        }
                    }
                }
            }

            let mut first_tok: Option<u32> = None;
            let mut last = Vec::new();
            let mut p0 = keep;
            while p0 < ids.len() {
                let step = match self.block_long {
                    Some((bl, thr)) if ids.len() - p0 >= thr => bl,
                    _ => self.block,
                };
                let mut p1 = (p0 + step).min(ids.len());
                let mut hit_sys = false;
                if self.disk_marks_on
                    && crate::markfile::profile_keep() > 0
                    && let Some(sl) = sys_len
                    && sl > p0 && sl <= p1
                    && !self.lock().pinned_index.iter().any(|t| t == &ids[..sl])
                {
                    p1 = sl;
                    hit_sys = true;
                }
                let is_last = p1 == ids.len();
                let chunk = &ids[p0..p1];
                if is_last {
                    if !enter_decode {
                        let _ = m.forward_range(chunk, p0 as u32, None, 0, m.h.n_layer, None)?;
                    } else if greedy && m.has_fast_argmax() {
                        let picks = m.forward_argmax(chunk, p0 as u32, false)?;
                        first_tok = Some(picks[0]);
                    } else {
                        last.resize(self.nv, 0.0);
                        m.forward(chunk, p0 as u32, &mut last, false)?;
                        first_tok = Some(sp.pick(&last));
                    }
                } else {
                    let _ = m.forward_range(chunk, p0 as u32, None, 0, m.h.n_layer, None)?;
                }
                if hit_sys {
                    let prefix_toks = ids[..p1].to_vec();
                    let key = prefix_key(self.disk_ident, &prefix_toks);
                    if let Ok(true) = m.save_disk_mark(key, self.disk_ident, p1, false, true)
                        && crate::markfile::save_pinned_tokens(key, self.disk_ident, &prefix_toks).is_ok()
                    {
                        let mut g = self.lock();
                        if !g.pinned_index.iter().any(|t| t == &prefix_toks) {
                            g.pinned_index.push(prefix_toks);
                        }
                    }
                }
                p0 = p1;
                // Cooperative slice yield between 1536-tok prefill blocks if streaming decoders are waiting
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

        // Execute coalesced multi-slot forward pass across all `B = batch.len()` active HTTP chats in ONE pass!
        let b = batch.len();
        let slot_ids: Vec<usize> = batch.iter().map(|r| r.slot).collect();
        let toks: Vec<u32> = batch.iter().map(|r| r.tok).collect();
        let positions: Vec<u32> = batch.iter().map(|r| r.pos).collect();
        let any_logits = batch.iter().any(|r| r.want_logits);
        let _decode_width = crate::pool::Width::decode();
        // SAFETY: `g.busy = true` acquired above gives exclusive access to `self.m`.
        let m = unsafe { &mut *self.m.get() };
        let outcomes: Vec<(usize, DecodeOut)> = if any_logits {
            let mut lg = vec![0.0f32; b * self.nv];
            match m.forward_batch_slots_logits(&slot_ids, &toks, &positions, self.slot_ctx as u32, &mut lg) {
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
        } else {
            match m.forward_batch_slots(&slot_ids, &toks, &positions, self.slot_ctx as u32) {
                Ok(picks) => batch
                    .iter()
                    .zip(picks)
                    .map(|(req, pick)| (req.slot, DecodeOut::Pick(pick)))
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
        my_out.unwrap_or_else(|| DecodeOut::Err("nemochonk slot batch: missing slot result".into()))
    }
}

struct SlotEngine {
    hub: std::sync::Arc<NemoBatchHub>,
    slot_id: usize,
    tok: crate::tok::Tokenizer,
    stops: Vec<u32>,
    name: String,
    slot_ctx: usize,
    seen: Vec<u32>,
    kept: usize,
    timed: (usize, f64, f64, usize, f64),
    replies: u64,
}

impl Serve for SlotEngine {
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
        if ids.len() >= self.slot_ctx {
            return Err(crate::chat::serve::too_long(ids.len(), self.slot_ctx));
        }
        let sys_len = prefix_byte_end.and_then(|end| {
            let st = self.tok.encode(&prompt_str[..end], true).ok()?;
            (st.len() >= 512 && st.len() < ids.len() && ids[..st.len()] == st[..]).then_some(st.len())
        });
        let max = c.max.min(self.slot_ctx - ids.len());
        let greedy = c.temperature <= 0.0 && c.presence_penalty == 0.0 && c.frequency_penalty == 0.0;
        let mut sp = crate::chat::serve::sampling(c);
        let (keep, prompt_s, first_tok, _decode_guard) =
            self.hub
                .prefill_and_enter_decode(self.slot_id, &ids, &self.seen, sys_len, greedy, max > 0, &mut sp)?;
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

/// Opens `n_slots` concurrent HTTP chat slots on NemoChonk-Nano with coalesced multi-slot continuous batching
/// (`forward_batch_slots` shares dense/MoE weights and all 57 RDMA syncs across all active slots in one pass).
pub fn open_slots(path: &str, ctx: usize, name: Option<String>, n_slots: usize) -> Vec<Box<dyn Serve + Send>> {
    if n_slots < 2 {
        eprintln!("torc-server: NemoChonk open_slots called with n_slots={n_slots}; use open() for 1 slot");
    }
    let t0 = std::time::Instant::now();
    let slot_ctx = crate::switches::num::<usize>("TORC_SLOT_CTX")
        .unwrap_or_else(|| (ctx / n_slots.max(1)).max(16384))
        .min(ctx)
        .max(2048);
    let mut m = Nemo::load(path, slot_ctx as u32).unwrap_or_else(|e| {
        eprintln!("{path}: {}", e.0);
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
    // Allocate all `n_slots` independent GDP + MQA KV states upfront & warm up both ranks
    m.ensure_slots(n_slots, slot_ctx as u32);
    let mut warm_lg = vec![0.0f32; nv];
    let _ = m.forward(&[1u32; 4], 0, &mut warm_lg, false);
    m.reset();
    let sids: Vec<usize> = (0..n_slots).collect();
    let wtoks = vec![1u32; n_slots];
    let wpos = vec![0u32; n_slots];
    let _ = m.forward_batch_slots(&sids, &wtoks, &wpos, slot_ctx as u32);
    for s in 0..n_slots {
        m.reset_slot(s);
    }

    let disk_marks_on = crate::switches::get("TORC_NEMO_DISK_MARKS").is_none_or(|v| v != "0");
    let disk_ident = compute_disk_ident(path, &m, nv, false);
    let pinned_index = if disk_marks_on && crate::markfile::profile_keep() > 0 {
        crate::markfile::index_pinned(disk_ident)
    } else {
        Vec::new()
    };
    let disk_index = if disk_marks_on && crate::markfile::keep() > 0 {
        crate::markfile::index(disk_ident)
    } else {
        Vec::new()
    };
    let hub = std::sync::Arc::new(NemoBatchHub {
        m: std::cell::UnsafeCell::new(m),
        state: std::sync::Mutex::new(HubState {
            busy: false,
            active_decoders: 0,
            prefill_waiters: 0,
            pending: Vec::with_capacity(n_slots),
            results: (0..n_slots).map(|_| None).collect(),
            pinned_index,
            disk_index,
        }),
        cv: std::sync::Condvar::new(),
        nv,
        slot_ctx,
        block: crate::tune::block().min(BLOCK_MAX),
        block_long: parse_block_long(),
        disk_marks_on,
        disk_ident,
    });
    eprintln!(
        "torc-server: NemoChonk multi-slot batch hub ready (slots={n_slots}, slot_ctx={slot_ctx}, total_ctx={ctx}, loaded in {:.1} s)",
        t0.elapsed().as_secs_f64()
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
                kept: 0,
                timed: (0, 0.0, 0.0, 0, 0.0),
                replies: 0,
            }) as Box<dyn Serve + Send>
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::find_suffix_draft;

    #[test]
    fn suffix_draft_prefers_4gram_and_falls_back_to_3gram() {
        // 4-gram [10, 11, 12, 13] appears earlier followed by [14, 15, 16, 17, 18]
        let seen = vec![1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 99, 10, 11, 12];
        assert_eq!(find_suffix_draft(&seen, 13, 4), vec![14, 15, 16, 17]);
        assert_eq!(find_suffix_draft(&seen, 13, 2), vec![14, 15]);
        // Only 3-gram [20, 21, 22] matches -> falls back cleanly
        let seen3 = vec![5, 20, 21, 22, 23, 24, 99, 88, 20, 21];
        assert_eq!(find_suffix_draft(&seen3, 22, 4), vec![23, 24, 99, 88]);
        // No match -> empty (standalone suffix path falls through to single-token decode)
        assert!(find_suffix_draft(&seen3, 777, 4).is_empty());
        // Short history & zero budget safety
        assert!(find_suffix_draft(&[1, 2], 3, 4).is_empty());
        assert!(find_suffix_draft(&seen, 13, 0).is_empty());
    }
}
