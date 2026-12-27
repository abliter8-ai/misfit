//! pipe.rs - NemoChonk-Nano 95B over two machines through the shared layer pipeline (`runtime/pipe.rs`).
//!
//! Lead machine runs layers `0..split` (`Nemo::forward_range`) and sends `Carry::streams` (`n * 3 * d_model` floats,
//! 36 KiB/tok) over the USB4 link to the worker (`torc-run <model.torc> serve-pipe=<port> ctx=<ctx>`), which runs
//! layers `split..n_layer` and the output head. Both boxes use their own CPUs and Hexagon NPUs concurrently on prompt
//! blocks!

use super::nemochonk::{Carry, Nemo};
use crate::pipe::{self as sp, Worker};
use format::{Result, err};

pub struct Pipe {
    pub split: usize,
    pending: usize,
    topk: usize,
}

impl Pipe {
    pub fn from_env(m: &Nemo) -> Result<Option<Pipe>> {
        if !crate::switches::given("TORC_PIPE") {
            return Ok(None);
        }
        let total = m.h.n_layer;
        let split =
            crate::switches::num::<usize>("TORC_PIPE_SPLIT").filter(|&s| s > 0 && s < total).unwrap_or(total / 2);
        if sp::client().is_none() {
            return err("two boxes (pipeline): TORC_PIPE is set but there is no worker");
        }
        let topk = crate::switches::num::<usize>("TORC_PIPE_TOPK").unwrap_or(0);
        eprintln!("two boxes (pipeline): NemoChonk layers 0..{split} here, {split}..{total} there");
        Ok(Some(Pipe { split, pending: 0, topk }))
    }

    pub fn forget_pending(&mut self) {
        self.pending = 0;
    }

    fn drain(&mut self, s: &mut sp::Conn) -> Result<()> {
        while self.pending > 0 {
            sp::recv(s, &mut [])?;
            self.pending -= 1;
        }
        Ok(())
    }

    pub fn forward(&mut self, m: &mut Nemo, tokens: &[u32], pos0: u32, logits: Option<&mut [f32]>) -> Result<()> {
        let carry = m.forward_range(tokens, pos0, None, 0, self.split, None)?.expect("carry short of end");
        let res = carry.streams;
        if res.len() != m.carry_len(tokens.len()) {
            return err("two boxes (pipeline): carry length mismatch");
        }
        let want = match (&logits, self.topk) {
            (None, _) => 0,
            (Some(_), 0) => 1,
            (Some(_), k) => 1 | (k as u32) << sp::TOPK_SHIFT,
        };
        let cl = sp::client().ok_or_else(|| format::Error("two boxes (pipeline): no worker".into()))?;
        let mut s = cl.lock().unwrap_or_else(|p| p.into_inner());
        s.send(sp::request(self.split, pos0, tokens, want, &res))
            .map_err(|e| format::Error(format!("two boxes (pipeline): {e}")))?;
        match logits {
            Some(out) => {
                self.drain(&mut s)?;
                if self.topk == 0 {
                    sp::recv(&mut s, out)?;
                } else {
                    let mut v = vec![0.0f32; 2 * self.topk];
                    sp::recv(&mut s, &mut v)?;
                    out.fill(f32::NEG_INFINITY);
                    let (vals, ids) = v.split_at(self.topk);
                    for (&x, id) in vals.iter().zip(ids) {
                        if let Some(o) = out.get_mut(id.to_bits() as usize) {
                            *o = x;
                        }
                    }
                }
            }
            None => self.pending += 1,
        }
        Ok(())
    }

    fn control(&mut self, op: u32) -> Result<()> {
        let cl = sp::client().ok_or_else(|| format::Error("two boxes (pipeline): no worker".into()))?;
        let mut s = cl.lock().unwrap_or_else(|p| p.into_inner());
        self.drain(&mut s)?;
        s.send(sp::request(self.split, 0, &[], op, &[]))
            .map_err(|e| format::Error(format!("two boxes (pipeline): {e}")))?;
        sp::recv(&mut s, &mut [])
    }

    pub fn save(&mut self, slot: usize) -> Result<()> {
        self.control(sp::OP_SAVE | sp::slot_bits(slot))
    }

    pub fn load(&mut self, slot: usize) -> Result<()> {
        self.control(sp::OP_LOAD | sp::slot_bits(slot))
    }
}

struct NemoWorker<'a> {
    m: &'a mut Nemo,
    slots: [Option<(usize, Vec<f32>)>; sp::MARK_SLOTS],
    logits: Vec<f32>,
}

impl Worker for NemoWorker<'_> {
    fn n_ctx(&self) -> usize {
        self.m.n_ctx as usize
    }

    fn res_len(&self, _l0: usize, n: usize) -> usize {
        self.m.carry_len(n)
    }

    fn clear_states(&mut self) {
        self.m.reset();
    }

    fn clear_marks(&mut self) {
        self.slots = Default::default();
    }

    fn usage_flush(&self) {
        crate::npu::usage_flush(&self.m.w, self.m.h.n_layer as u32, self.m.h.n_expert as u32);
    }

    fn worker_mark(&mut self, _op: u32, _key: u64, _l0: usize, _npos: usize) -> Result<bool> {
        Ok(false)
    }

    fn head_rows(&self, _xq: kernels::Q8s, _r0: usize, _r1: usize) -> Result<Vec<f32>> {
        err("two boxes (pipeline): NemoChonk head is not split")
    }

    fn hc_back(
        &mut self,
        tokens: &[u32],
        pos0: u32,
        l0: usize,
        res: Vec<f32>,
        want: u32,
        _early: &mut dyn FnMut(&[u8]) -> std::io::Result<()>,
    ) -> Result<Vec<f32>> {
        let n = tokens.len();
        let total = self.m.h.n_layer;
        if l0 == 0 || l0 >= total || pos0 > self.m.n_ctx {
            return err(format!("bad pipeline request: split {l0}, pos {pos0} ({total} layers)"));
        }
        if n == 0 {
            if want & sp::OP_RESET != 0 {
                self.m.reset();
            } else if want & sp::OP_SAVE != 0 {
                self.slots[sp::slot_of(want)] = Some((l0, self.m.rec_state_range(l0, total)));
            } else if want & sp::OP_LOAD != 0 {
                let k = sp::slot_of(want);
                let Some((sl0, st)) = &self.slots[k] else { return err(format!("no mark in slot {k}")) };
                self.m.set_rec_state_range(*sl0, total, st)?;
            } else {
                return err(format!("bad pipeline control {want:#x}"));
            }
            return Ok(Vec::new());
        }
        let mode = want & 3;
        let k = (want >> sp::TOPK_SHIFT) as usize;
        if mode > 1 || (k > 0 && mode != 1) {
            return err(format!("bad pipeline want {want:#x}"));
        }
        let carry = Carry { streams: res };
        if mode == 0 {
            self.m.forward_range(tokens, pos0, Some(carry), l0, total, None)?;
            return Ok(Vec::new());
        }
        self.m.forward_range(tokens, pos0, Some(carry), l0, total, Some((&mut self.logits, false)))?;
        Ok(if k > 0 { sp::topk(&self.logits, k.min(self.logits.len())) } else { self.logits.clone() })
    }
}

pub fn serve(m: &mut Nemo, port: u16) -> Result<()> {
    let nv = m.n_vocab();
    sp::serve(&mut NemoWorker { m, slots: Default::default(), logits: vec![0.0; nv] }, port)
}
