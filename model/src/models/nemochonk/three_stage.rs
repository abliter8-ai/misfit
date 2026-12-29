//! Three independent pipeline stages for cold prompts, then Smart TP on the two RDMA peers.
use super::*;
use crate::tp::{OP_HYBRID_PP_STAGE, OP_HYBRID_SYNC_STATE, TpCmd, TpMode};

use std::time::Instant;

pub(super) struct Layouts {
    mixers: Vec<MixerWeights>,
    layers: Vec<TpLayerWeights>,
}
impl Layouts {
    pub(super) fn new(n: usize, mixers: Vec<MixerWeights>) -> Self {
        Self { mixers, layers: (0..n).map(|_| TpLayerWeights::default()).collect() }
    }
    fn swap_dense(&mut self, tp: &mut TpState, layers: &mut [NLayer]) {
        std::mem::swap(&mut tp.layers, &mut self.layers);
        for (src, dst) in self.mixers.iter_mut().zip(&mut layers[tp.stage_l0..tp.stage_l1]) {
            std::mem::swap(src, &mut dst.mixer);
        }
    }
}

impl Nemo {
    /// Slices a full 24-head `GdpState` into `(conv_slice, ssm_slice)` for `target_rank` (`Some(0)` or `Some(1)`),
    /// or returns the full state if `target_rank.is_none()`.
    fn slice_gdp_for_rank(&self, g: &GdpState, target_rank: Option<usize>) -> (Vec<f32>, Vec<f32>) {
        let Some(r) = target_rank else {
            return (g.conv.clone(), g.ssm.clone());
        };
        let ng_full = self.h.ssm_n_group;
        let ng_half = ng_full / 2;
        let h0 = r * ng_half;
        let h1 = h0 + ng_half;
        let d_s = self.h.ssm_d_state;
        let v_s = self.h.ssm_v_dim;
        let r_s = self.h.ssm_r;
        let ch_full = ng_full * (d_s + d_s * r_s + v_s * r_s);
        let ch_half = ng_half * (d_s + d_s * r_s + v_s * r_s);
        let mut conv_out = Vec::with_capacity(3 * ch_half);
        let k_base = ng_full * d_s;
        let v_base = k_base + r_s * ng_full * d_s;
        for tap in 0..3 {
            let row = &g.conv[tap * ch_full..(tap + 1) * ch_full];
            conv_out.extend_from_slice(&row[h0 * d_s..h1 * d_s]);
            for u in 0..r_s {
                let off = k_base + u * ng_full * d_s;
                conv_out.extend_from_slice(&row[off + h0 * d_s..off + h1 * d_s]);
            }
            for u in 0..r_s {
                let off = v_base + u * ng_full * v_s;
                conv_out.extend_from_slice(&row[off + h0 * v_s..off + h1 * v_s]);
            }
        }
        let ssm_half = ng_half * v_s * d_s;
        let ssm_out = g.ssm[r * ssm_half..(r + 1) * ssm_half].to_vec();
        (conv_out, ssm_out)
    }

    /// Serializes stage `[l0..l1)` GDP & MQA state at `npos`. When `target_rank` is `Some(r)`, GDP layers that are
    /// TP-sharded in `TP=2` emit only rank `r`'s 12-head half; when `None`, emits full 24-head GDP states (rank 2 -> rank 1).
    fn pack_hybrid_stage_state(&self, l0: usize, l1: usize, npos: usize, target_rank: Option<usize>) -> Vec<u8> {
        let hd = self.h.head_dim;
        let mut out = Vec::new();
        for l in l0..l1 {
            if self.h.is_recr(l) {
                let g = self.gdp[l].as_ref().expect("hybrid GDP state");
                let slice_r = target_rank.filter(|_| self.tp_mixer_sharded(l));
                let (cv, sm) = self.slice_gdp_for_rank(g, slice_r);
                out.extend_from_slice(&(cv.len() as u32).to_le_bytes());
                out.extend_from_slice(&(sm.len() as u32).to_le_bytes());
                let cv_u8 = unsafe { core::slice::from_raw_parts(cv.as_ptr().cast::<u8>(), cv.len() * 4) };
                let sm_u8 = unsafe { core::slice::from_raw_parts(sm.as_ptr().cast::<u8>(), sm.len() * 4) };
                out.extend_from_slice(cv_u8);
                out.extend_from_slice(sm_u8);
            } else {
                let m = self.mqa[l].as_ref().expect("hybrid MQA state");
                append_mqa_slice(m, hd, npos, &mut out);
            }
        }
        out
    }

    /// Installs a serialized `[l0..l1)` stage blob into `self.gdp[l0..l1]` and `self.mqa[l0..l1]`.
    /// When `split_from_full` is `Some(my_rank)`, extracts `my_rank`'s half from full 24-head GDP entries and also
    /// builds the peer half blob for `1 - my_rank` into `peer_out`.
    fn unpack_hybrid_stage_state(
        &mut self,
        l0: usize,
        l1: usize,
        npos: usize,
        blob: &[u8],
        split_from_full: Option<usize>,
        mut peer_out: Option<&mut Vec<u8>>,
    ) -> Result<()> {
        let hd = self.h.head_dim;
        let idim = self.h.idx_head_dim;
        let mut cur = 0usize;
        for l in l0..l1 {
            if self.h.is_recr(l) {
                if cur + 8 > blob.len() {
                    return err("nemochonk hybrid: truncated GDP header");
                }
                let cv_len = u32::from_le_bytes(blob[cur..cur + 4].try_into().unwrap()) as usize;
                let sm_len = u32::from_le_bytes(blob[cur + 4..cur + 8].try_into().unwrap()) as usize;
                cur += 8;
                let half = split_from_full.is_none() && self.tp_mixer_sharded(l);
                let parts = if half { 2 } else { 1 };
                let h = &self.h;
                if cv_len != 3 * h.conv_channels() / parts
                    || sm_len != h.ssm_n_group * h.ssm_v_dim * h.ssm_d_state / parts
                {
                    return err("pp3_tp2: mismatched recurrent state geometry");
                }
                let end = cur + (cv_len + sm_len) * 4;
                if end > blob.len() {
                    return err("nemochonk hybrid: truncated GDP body");
                }
                let cv: Vec<f32> = blob[cur..cur + cv_len * 4]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                let sm: Vec<f32> = blob[cur + cv_len * 4..end]
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                cur = end;
                if let Some(my_rank) = split_from_full {
                    let full_g = GdpState {
                        conv: cv,
                        ssm: sm,
                        verifying: false,
                        base_conv: Vec::new(),
                        base_ssm: Vec::new(),
                        log_n: 0,
                        log_qkv: Vec::new(),
                        log_beta: Vec::new(),
                        log_g: Vec::new(),
                        #[cfg(feature = "hip")]
                        hip_state: None,
                        #[cfg(feature = "hip")]
                        hip_verify_base: None,
                        #[cfg(feature = "hip")]
                        hip_verify_active: false,
                        #[cfg(feature = "hip")]
                        hip_verify_x: Vec::new(),
                        #[cfg(feature = "hip")]
                        gpu_ahead: false,
                        #[cfg(feature = "hip")]
                        gpu_stale: false,
                    };
                    let sharded = self.tp_mixer_sharded(l);
                    let (my_cv, my_sm) = self.slice_gdp_for_rank(&full_g, sharded.then_some(my_rank));
                    let dst = self.gdp[l].as_mut().expect("hybrid dst GDP");
                    dst.conv = my_cv;
                    dst.ssm = my_sm;
                    if let Some(ref mut pout) = peer_out {
                        let (p_cv, p_sm) = self.slice_gdp_for_rank(&full_g, sharded.then_some(1 - my_rank));
                        pout.extend_from_slice(&(p_cv.len() as u32).to_le_bytes());
                        pout.extend_from_slice(&(p_sm.len() as u32).to_le_bytes());
                        let cv_u8 = unsafe { core::slice::from_raw_parts(p_cv.as_ptr().cast::<u8>(), p_cv.len() * 4) };
                        let sm_u8 = unsafe { core::slice::from_raw_parts(p_sm.as_ptr().cast::<u8>(), p_sm.len() * 4) };
                        pout.extend_from_slice(cv_u8);
                        pout.extend_from_slice(sm_u8);
                    }
                } else {
                    let dst = self.gdp[l].as_mut().expect("hybrid dst GDP");
                    dst.conv = cv;
                    dst.ssm = sm;
                }
            } else {
                if cur + 4 > blob.len() {
                    return err("nemochonk hybrid: truncated MQA header");
                }
                let start_mqa = cur;
                let kv_len = u32::from_le_bytes(blob[cur..cur + 4].try_into().unwrap()) as usize;
                cur += 4;
                let ik_len = npos * idim;
                let iks_len = npos * 4;
                let end = cur + kv_len + ik_len + iks_len;
                if end > blob.len() {
                    return err("nemochonk hybrid: truncated MQA payload");
                }
                let sl = ParsedMqaSlice {
                    kv_bytes: &blob[cur..cur + kv_len],
                    idx_k: &blob[cur + kv_len..cur + kv_len + ik_len],
                    idx_ks: &blob[cur + kv_len + ik_len..end],
                };
                restore_mqa_slice(self.mqa[l].as_mut().expect("hybrid dst MQA"), hd, npos, &sl)?;
                if let Some(ref mut pout) = peer_out {
                    pout.extend_from_slice(&blob[start_mqa..end]);
                }
                cur = end;
            }
        }
        if cur != blob.len() {
            return err("pp3_tp2: excess stage bytes");
        }
        Ok(())
    }

    pub(super) fn begin_three_stage(&mut self) -> Result<()> {
        let tp = self.tp.as_mut().unwrap();
        let phase = self.phase.as_mut().unwrap();
        phase.swap_dense(tp, &mut self.layers);
        let h = &self.h;
        for l in tp.stage_l0..tp.stage_l1 {
            if h.is_recr(l) {
                self.gdp[l] = Some(GdpState::new(h.conv_channels(), h.ssm_n_group, h.ssm_v_dim, h.ssm_d_state));
            }
        }
        // Both ranks have consumed the same Smart command before changing the sequence space.
        tp.comm.cfg.mode = TpMode::Pipe;
        Ok(())
    }

    pub(super) fn send_tail_state(&mut self, npos: usize, rows: usize) -> Result<()> {
        if npos > self.n_ctx as usize || rows > BLOCK_MAX || rows * self.h.d_model != self.pp_h_last.len() {
            return err("pp3_tp2: tail token count mismatch");
        }
        let mut state = self.pack_hybrid_stage_state(self.hybrid_split, self.h.n_layer, npos, None);
        // Keep only the hidden rows needed to rebuild the draft cache on rank 0.
        state.extend(self.pp_h_last.iter().flat_map(|x| x.to_le_bytes()));
        self.tp.as_mut().unwrap().comm.send_blob_tcp(&state)
    }

    pub(super) fn finish_three_stage(&mut self, npos: usize, rows: usize) -> Result<()> {
        if npos > self.n_ctx as usize || rows > npos || rows > BLOCK_MAX {
            return err("pp3_tp2: invalid state position");
        }
        let hidden_bytes = rows * self.h.d_model * 4;
        let begin = Instant::now();
        let (lo, hi) = self.stage_range();
        let rank = self.tp_rank();
        let tp = self.tp.as_mut().unwrap();
        tp.comm.cfg.mode = TpMode::HybridPpTp;
        let phase = self.phase.as_mut().unwrap();
        phase.swap_dense(tp, &mut self.layers);

        // A stage holds full recurrent state. Only split layers the decode mixer actually shards.
        let mut outgoing = self.pack_hybrid_stage_state(lo, hi, npos, Some(1 - rank));
        for l in lo..hi {
            if self.h.is_recr(l) && self.tp_mixer_sharded(l) {
                let (conv, ssm) = self.slice_gdp_for_rank(self.gdp[l].as_ref().unwrap(), Some(rank));
                let g = self.gdp[l].as_mut().unwrap();
                g.conv = conv;
                g.ssm = ssm;
            }
        }
        if rank == 1 {
            let tail = self.tp.as_mut().unwrap().comm.pp_next_mut().unwrap().recv_blob_tcp()?;
            let (tail, hidden) = split_hidden(&tail, hidden_bytes)?;
            self.unpack_hybrid_stage_state(hi, self.h.n_layer, npos, tail, Some(1), Some(&mut outgoing))?;
            outgoing.extend_from_slice(hidden);
        }
        // Retire each sent range in place, keeping at most one small RDMA burst in flight.
        // Preserve the wire's symmetric padding without a second full state allocation.
        let comm = &mut self.tp.as_mut().unwrap().comm;
        let sent = outgoing.len();
        let mut length = [0u8; 8];
        comm.exchange_bytes(&(sent as u64).to_le_bytes(), &mut length)?;
        let received = u64::from_le_bytes(length) as usize;
        if received.max(sent) > crate::tp::MAX_HYBRID_BLOB_BYTES * 2 {
            return err("pp3_tp2: excessive state length");
        }
        outgoing.resize(sent.max(received), 0);
        let mut scratch = vec![0u8; 128 * 1024];
        for chunk in outgoing.chunks_mut(scratch.len()) {
            let tx = &mut scratch[..chunk.len()];
            tx.copy_from_slice(chunk);
            comm.exchange_bytes(tx, chunk)?;
        }
        outgoing.truncate(received);
        let (incoming, hidden) = split_hidden(&outgoing, if rank == 0 { hidden_bytes } else { 0 })?;
        if rank == 0 {
            self.last_hidden = hidden.chunks_exact(4).map(|p| f32::from_le_bytes(p.try_into().unwrap())).collect();
        }
        let (a, b) = if rank == 0 { (hi, self.h.n_layer) } else { (0, lo) };
        self.unpack_hybrid_stage_state(a, b, npos, incoming, None, None)?;
        eprintln!(
            "nemochonk three-stage: rank {rank} state {npos} tx={} rx={} elapsed={:.3}s",
            sent,
            incoming.len(),
            begin.elapsed().as_secs_f64()
        );
        drop(outgoing);
        let tp = self.tp.as_mut().unwrap();
        if tp.comm.exchange_u32(npos as u32)? != npos as u32 {
            return err("three-stage handoff: peer at a different token position");
        }
        Ok(())
    }

    pub fn prefill_hybrid_pp3(&mut self, tokens: &[u32], block: usize, rows: usize) -> Result<()> {
        if !self.is_hybrid_pp_tp()
            || self.tp_rank() != 0
            || tokens.is_empty()
            || block == 0
            || rows > BLOCK_MAX
            || rows > tokens.len()
            || tokens.len() > self.n_ctx as usize
        {
            return err("pp3_tp2: invalid cold prefix");
        }
        let start = Instant::now();
        self.tp.as_mut().unwrap().comm.send_cmd(&TpCmd {
            op: OP_HYBRID_PP_STAGE,
            pos0: 0,
            flags: 0,
            tokens: Vec::new(),
        })?;
        self.begin_three_stage()?;
        let pre = Instant::now();
        for (i, chunk) in tokens.chunks(block).enumerate() {
            // High flag bits request the exact tail, including a partial first block.
            let take = tail_rows(i * block, chunk.len(), tokens.len() - rows);
            self.pp_mtp_flags = (take as u32) << 8;
            self.forward_range(chunk, (i * block) as u32, None, 0, self.h.n_layer, None)?;
        }
        let tp = self.tp.as_mut().unwrap();
        tp.comm.send_cmd(&TpCmd {
            op: OP_HYBRID_SYNC_STATE,
            pos0: tokens.len() as u32,
            flags: rows as u32,
            tokens: Vec::new(),
        })?;
        tp.comm.pp_drain_acks()?;
        let end = Instant::now();
        self.finish_three_stage(tokens.len(), rows)?;
        eprintln!(
            "nemochonk three-stage: {} tokens tail={rows} load={:.3}s pipe={:.3}s handoff={:.3}s total={:.3}s",
            tokens.len(),
            (pre - start).as_secs_f64(),
            (end - pre).as_secs_f64(),
            end.elapsed().as_secs_f64(),
            start.elapsed().as_secs_f64()
        );
        Ok(())
    }
}

fn split_hidden(data: &[u8], bytes: usize) -> Result<(&[u8], &[u8])> {
    let n = data.len().checked_sub(bytes).ok_or_else(|| format::Error("pp3_tp2: truncated hidden state".into()))?;
    Ok(data.split_at(n))
}

fn tail_rows(pos: usize, count: usize, first: usize) -> usize {
    count.saturating_sub(first.saturating_sub(pos))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_hidden_rows_on_partial_blocks() {
        for n in [1024_usize, 2047, 2048, 2050, 45882, 126974] {
            for rows in [0, 1, 63, 1024, 2048, 4096] {
                let k = n.min(rows);
                let selected: usize = (0..n).step_by(1024).map(|p| tail_rows(p, (n - p).min(1024), n - k)).sum();
                assert_eq!(selected, k);
            }
        }
        assert!(split_hidden(&[0; 7], 8).is_err());
        assert_eq!(split_hidden(&[0; 11], 8).unwrap().0.len(), 3);
    }
}
