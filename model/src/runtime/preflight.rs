//! preflight.rs - "will this run": a GGUF (before it is converted) or a ToRc file checked against what this build can
//! run, with the checks the load itself makes: the architecture, every weight's type, the model's hyperparameters and
//! each layer's experts. So a model that would stop at load stops here instead, in a second or two and by name,
//! before the time and the disk space go on converting it. `torc plan <file>` prints it; `torc convert-gguf` and the
//! app ask it first.

use crate::models;
use format::read::Model as File;
use format::{Result, err};

/// What the check found about a model that can run.
pub struct Preflight {
    pub arch: String,
    /// the ToRc file's size (a GGUF converts to about the same)
    pub file_bytes: u64,
    pub layers: u32,
    /// the machine's installed memory, where it is known
    pub ram: Option<u64>,
    /// what the load's fit test counts of the file (the file less its n-gram table), and the most it allows on this
    /// machine (weights::fit_need)
    pub need: u64,
    pub room: Option<u64>,
}

impl Preflight {
    /// One line on how the model fits this machine's memory.
    pub fn memory_note(&self) -> String {
        let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
        // the load's own rule, so that this line says what the load will do
        match self.ram {
            Some(r) if self.room.is_some_and(|m| self.need <= m) => {
                format!("{:.1} GB, fits in this machine's {:.0} GB of memory", gb(self.file_bytes), gb(r))
            }
            Some(r) => format!(
                "{:.1} GB, and {:.1} GB of it would have to stay in memory, where this machine ({:.0} GB) has room for \
                 {:.1} GB now: the experts that don't fit are read from the disk as they are needed, which is slower \
                 (EXPERT-CACHE.md)",
                gb(self.file_bytes),
                gb(self.need),
                gb(r),
                gb(self.room.unwrap_or(0))
            ),
            None => format!("{:.1} GB", gb(self.file_bytes)),
        }
    }
}

/// Checks a model file: a GGUF by its name (.gguf, or the first part of a split one), else a ToRc file.
pub fn check_path(path: &str) -> Result<Preflight> {
    let f = if path.to_ascii_lowercase().ends_with(".gguf") {
        format::convert::plan_gguf(path)?
    } else {
        File::open(path)?
    };
    check(&f)
}

/// Whether layer `l` has routed experts, found as the loads find them (a dense model's FFN is its layer's one expert).
fn has_experts(f: &File, l: u32) -> bool {
    f.blocks.iter().any(|b| b.layer == l && b.experts.is_some())
}

/// Whether layer `l` has a complete dense feed-forward (used by dense Gemma 4 checkpoints).
fn has_dense_ffn(f: &File, l: u32) -> bool {
    let has = |suffix: &str| {
        let name = format!("blk.{l}.{suffix}");
        f.tensors.iter().any(|t| t.name == name)
    };
    has("ffn_gate.weight") && has("ffn_up.weight") && has("ffn_down.weight")
}

/// The checks, on a file as read (or as a GGUF would become, format::convert::plan_gguf).
pub fn check(f: &File) -> Result<Preflight> {
    let arch = f.header.arch.clone();
    // a drafter is not a model: it has no token_embd and no output of its own, so it loads as a drafter and saying so
    // beats the "isn't one ToRc runs yet" message, which would tell the reader the file is unsupported
    if arch == "dflash" {
        return err("its architecture is dflash: a drafter, not a model - pass it as dflash=<file> to a Ling 3.0 run");
    }
    if !models::ARCHS.contains(&arch.as_str()) {
        let named = if arch.is_empty() { "unnamed" } else { arch.as_str() };
        return err(format!(
            "its architecture, {named}, isn't one MISFIT runs yet (it runs {})",
            models::ARCHS.join(", ")
        ));
    }
    if let Some((name, ty)) = crate::weights::unsupported_weight(f) {
        return err(crate::weights::unsupported_message(&name, ty));
    }
    // the hyperparameters, read and checked by the model's own code, then each layer's experts, which every load needs
    let layers = if models::QWEN_ENGINE.contains(&arch.as_str()) {
        models::qwen::hparams::Hparams::from_file(f)?.n_layer
    } else if arch == "gemma4" {
        models::gemma::gemma::GemmaHp::from_meta(&f.metadata)?.n_layer as u32
    } else if arch == "inkling2_loop" {
        models::inkling::inkling::InkHp::from_meta(&f.metadata)?.n_layer as u32
    } else if arch == "nemochonk" {
        models::nemochonk::nemochonk::NemoHp::from_meta(&f.metadata)?.n_layer as u32
    } else {
        models::gptoss::gptoss::OssHp::from_meta(&f.metadata)?.n_layer as u32
    };
    // the qwen4exp MTP block shipped on its own (the release's mtp-*.gguf sidecar): it holds that one block, not
    // the model, and loads through TORC_MTP_FILE - the per-layer experts check describes a model
    let sidecar = f.tensors.iter().any(|t| t.name.ends_with("nextn.eh_proj.weight"));
    if !sidecar
        && arch != "nemochonk"
        && let Some(l) = (0..layers).find(|&l| !has_experts(f, l) && !(arch == "gemma4" && has_dense_ffn(f, l)))
    {
        if arch == "gemma4" {
            return err(format!(
                "layer {l} has neither routed experts nor a complete dense feed-forward \
                 (ffn_gate.weight, ffn_up.weight, ffn_down.weight)"
            ));
        }
        return err(format!(
            "layer {l} has no routed experts: MISFIT runs {arch} as a mixture-of-experts model, and this one is \
             dense"
        ));
    }
    let (need, room) = crate::weights::fit_need(f);
    Ok(Preflight { arch, file_bytes: f.header.file_bytes, layers, ram: crate::weights::total_phys(), need, room })
}

#[cfg(test)]
mod tests {
    use format::read::Model as File;
    use format::write::plan;
    use format::*;

    /// A one-layer MoE laid out in memory as `arch`, its experts' gate of type `gate_ty`.
    fn tiny(arch: &str, gate_ty: u32) -> File {
        let piece = |name: &str, ty: u32, rows: u32, cols: u32, at| Piece {
            name: name.into(),
            ty,
            rows,
            cols,
            at,
            bytes: matrix_bytes(ty, rows as u64, cols as u64).unwrap(),
            origin: Origin::default(),
            stride: 0,
        };
        let gate = piece("blk.0.ffn_gate_exps.weight", gate_ty, 64, 256, 0);
        let up = piece("blk.0.ffn_up_exps.weight", 8, 64, 256, page_up(gate.bytes));
        let down = piece("blk.0.ffn_down_exps.weight", 8, 256, 64, page_up(up.at + up.bytes));
        let pack_bytes = page_up(down.at + down.bytes);
        let t = |name: &str, dims: [u64; 4]| Tensor {
            name: name.into(),
            ty: 0,
            n_dims: 2,
            dims,
            bytes: 4 * dims[0] * dims[1],
            ..Default::default()
        };
        let d = Directory {
            metadata: 0u64.to_le_bytes().to_vec(),
            source: None,
            tensors: vec![t("token_embd.weight", [256, 10, 1, 1]), t("blk.0.ffn_gate_inp.weight", [256, 3, 1, 1])],
            experts: vec![Experts {
                layer: 0,
                n_expert: 3,
                n_used: 2,
                d_in: 256,
                width: 64,
                first: 0,
                pack: Pack { bytes: pack_bytes, gate, up, down },
                crcs: vec![],
            }],
        };
        File::from_plan("tiny.gguf", plan(d, arch).unwrap())
    }

    /// An architecture ToRc doesn't run is refused by name before anything else is looked at, and a weight type with
    /// no kernel is refused naming the weight, as the load would refuse it.
    #[test]
    fn what_cannot_run_is_refused_by_name() {
        let e = super::check(&tiny("clip", 8)).err().expect("clip refused").0;
        assert!(e.contains("its architecture, clip, isn't one MISFIT runs yet"), "{e}");
        let e = super::check(&tiny("qwen35moe", 15)).err().expect("Q8_K refused").0;
        assert!(e.contains("blk.0.ffn_gate_exps.weight is Q8_K (ggml type 15), a type MISFIT has no kernel for"), "{e}");
    }

    fn tiny_gemma4_dense(include_down: bool) -> File {
        let mut meta = Vec::new();
        let mut n_kv = 0u64;
        let mut push_kv = |key: &str, vtype: u32, payload: &[u8]| {
            meta.extend_from_slice(&(key.len() as u64).to_le_bytes());
            meta.extend_from_slice(key.as_bytes());
            meta.extend_from_slice(&vtype.to_le_bytes());
            meta.extend_from_slice(payload);
            n_kv += 1;
        };
        for (k, s) in [("general.architecture", "gemma4")] {
            let mut p = (s.len() as u64).to_le_bytes().to_vec();
            p.extend_from_slice(s.as_bytes());
            push_kv(k, 8, &p);
        }
        for (k, v) in [
            ("gemma4.block_count", 2u32),
            ("gemma4.embedding_length", 256),
            ("gemma4.attention.head_count", 4),
            ("gemma4.attention.head_count_kv", 2),
            ("gemma4.attention.key_length", 64),
            ("gemma4.attention.key_length_swa", 64),
            ("gemma4.rope.dimension_count", 64),
            ("gemma4.rope.dimension_count_swa", 64),
            ("gemma4.attention.sliding_window", 1024),
        ] {
            push_kv(k, 4, &v.to_le_bytes());
        }
        for (k, v) in [
            ("gemma4.rope.freq_base", 1000000.0f32),
            ("gemma4.rope.freq_base_swa", 10000.0f32),
            ("gemma4.attention.layer_norm_rms_epsilon", 1e-6f32),
        ] {
            push_kv(k, 6, &v.to_le_bytes());
        }
        let mut pat = 7u32.to_le_bytes().to_vec();
        pat.extend_from_slice(&2u64.to_le_bytes());
        pat.extend_from_slice(&[1u8, 0u8]);
        push_kv("gemma4.attention.sliding_window_pattern", 9, &pat);
        let mut metadata = n_kv.to_le_bytes().to_vec();
        metadata.extend_from_slice(&meta);

        let t = |name: &str, dims: [u64; 4]| Tensor {
            name: name.into(),
            ty: 0,
            n_dims: 2,
            dims,
            bytes: 4 * dims[0] * dims[1],
            ..Default::default()
        };
        let mut tensors = vec![
            t("token_embd.weight", [256, 16, 1, 1]),
            t("blk.0.ffn_gate.weight", [256, 64, 1, 1]),
            t("blk.0.ffn_up.weight", [256, 64, 1, 1]),
            t("blk.1.ffn_gate.weight", [256, 64, 1, 1]),
            t("blk.1.ffn_up.weight", [256, 64, 1, 1]),
            t("blk.1.ffn_down.weight", [64, 256, 1, 1]),
        ];
        if include_down {
            tensors.push(t("blk.0.ffn_down.weight", [64, 256, 1, 1]));
        }
        let d = Directory { metadata, source: None, tensors, experts: vec![] };
        File::from_plan("tiny-gemma4-dense.gguf", plan(d, "gemma4").unwrap())
    }

    #[test]
    fn gemma4_dense_preflight_checks_ffn_completeness() {
        let ok = super::check(&tiny_gemma4_dense(true)).expect("dense gemma4 accepted");
        assert_eq!(ok.arch, "gemma4");
        assert_eq!(ok.layers, 2);
        let e = super::check(&tiny_gemma4_dense(false)).err().expect("incomplete dense gemma4 refused").0;
        assert!(e.contains("neither routed experts nor a complete dense feed-forward"), "{e}");
    }
}
