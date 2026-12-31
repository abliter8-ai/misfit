# IP-652 — Dense Gemma 4 Graph & EXL3/FITQ2 Safetensors Importer

## Goal

Unblock all dense Gemma 4 checkpoints in the MISFIT FITQ2 catalogue (12B Unified and 31B Heretic) for local CPU loading, conversion, planning, and verified inference:

1. Add dense FFN support and optional separate `output.weight` support to `model/src/models/gemma/gemma.rs` and `model/src/runtime/preflight.rs`, keeping the existing MoE 26B-A4B path intact.
2. Extend `tools/fitq2_import.py` (`exl3_fitq` format) to stream-convert Gemma 4 dense checkpoints (`gemma4_unified_text` and `gemma4_text`) — including trellis-coded token embeddings (`embed_tokens.signs` + `embed_tokens.trellis`), proportional RoPE (`rope_freqs.weight`), separate `lm_head` (`FTQ2`), and `gemma4` tokenizer metadata — into compact `.gguf` files for `misfit convert-gguf`.

## Attribution

- Dense Gemma 4 graph flow (attention, norms, dense GeGLU FFN, `layer_output_scale`, optional untied `output` head, logit softcap): verified against `ggml-org/llama.cpp` `src/models/gemma4.cpp` (MIT License) and the live SNAP-GGUF header metadata.
- Trellis-coded token embedding decoder (`mul1_codebook`, tail-biting ring unpacking, orthonormal 256-wide Walsh-Hadamard transform, sign flip): ported to pure NumPy from `turboderp-org/exllamav3` (`exllamav3/modules/quant/exl3_lib/ngram_codec.py`, commit `a7c9ade2940f58281d77a556699ccb3c1bfe8454`, MIT License, Copyright (c) 2025 Turboderp).

## Scope & Changes

1. **`model/src/models/gemma/gemma.rs`**
   - Wrap MoE-only per-layer fields (`pre_ffw_2`, `post_ffw_1`, `post_ffw_2`, `gate_inp_scale`, `moe`) in `Option<GemmaMoe>`.
   - Support dense layers (`moe: None`): require `ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight`, and `post_ffw_norm.weight`. Run:
     - `dall = ffn_down(GELU_tanh(ffn_gate(rms_norm(x, ffn_norm))) * ffn_up(rms_norm(x, ffn_norm)))`
     - `x = (resid + rms_norm(dall, post_ffw_norm)) * layer_output_scale`
   - Support optional separate `output.weight` (validate matching `(d_model, n_vocab)` shape). Skip `requant()` and keep `head = None` when the head tensor is `TY_FITQ2`, `TORC_HEAD=file`, or `TORC_NPU=pure`.
   - Refuse `TORC_NPU=pure` explicitly on dense models (`npu_gemma.rs` remains MoE-only) and skip `npu::load` when layers are dense.
   - Guard `n_expert()` when no MoE layers exist (returns `0`).

2. **`model/src/runtime/preflight.rs`**
   - For `arch == "gemma4"`, accept a layer that either has routed experts (`BlockKind::Moe`) or has a complete dense FFN (`ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight`).
   - Keep rejecting incomplete layers and keep all other MoE-only architectures unchanged.

3. **`tools/fitq2_import.py` (+ `tools/test_fitq2_import.py`)**
   - Add pure-NumPy `mul1` embedding ring decoder (`_decode_exl3_embed_group`, streaming row chunks into `Q8_0` `token_embd.weight`). Also support plain BF16/F16 `embed_tokens.weight` and optional `--embed-bf16 <path>` override (e.g., FLARE's `fitq2-embedding-bf16.safetensors`).
   - Add `import_exl3_fitq_gemma4()` dispatched from `import_exl3_fitq()` when `text_config.model_type` is `"gemma4_unified_text"`, `"gemma4_text"`, or `"gemma4"`.
   - Emit `rope_freqs.weight` (`[1.0] * int(round(half * partial_rotary_factor)) + [1e30] * rest` for `proportional` RoPE).
   - Skip vision/audio tensors (`model.vision_embedder.*`, `model.embed_vision.*`, `model.embed_audio.*`).
   - Map all dense text norms, projections, `layer_scalar`, `lm_head`, and `model.language_model.norm.weight` to llama.cpp/MISFIT `gemma4` GGUF names.
   - Build `gemma4.*` and `tokenizer.ggml.*` (`model = "gemma4"`) metadata from `config.json`, `tokenizer.json`, and `chat_template.jinja`.

## Verification Plan

1. **Rust unit tests (`torc-model`):**
   - Synthetic dense Gemma 4 preflight acceptance & rejection (missing `ffn_down.weight` fails).
   - Synthetic MoE Gemma 4 preflight still passes.
   - Synthetic dense Gemma 4 `forward()` numerical check against direct f32 reference (verifying attention, `k_eq_v`, proportional `rope_freqs`, dense GeGLU FFN, `post_ffw_norm`, `layer_output_scale`, separate `output.weight`, and softcap).
   - `cargo test --locked -p torc-model --test switches`.
2. **Python importer tests (`tools/test_fitq2_import.py`):**
   - Round-trip `mul1` embedding codec test against reference `pack_rows` -> `decode`.
   - Synthetic dense `gemma4_unified_text` `exl3_fitq` safetensors -> GGUF import test (validating headers, `rope_freqs`, `output.weight`, `token_embd.weight`, `gemma4.*` KVs, tokenizer KVs).
3. **Real-weight end-to-end check on M1 Max (using weights staged on `ruin-ultra`):**
   - Copy `abliter8-ai__Gemma-4-12B-it-FITQ2-2.5bpw` (5.0 GB) or `gemma-4-12b-it-fitq2-2.5bpw-snap.gguf` (5.2 GB) temporarily (updating registry if kept, or staging in scratch/testing and cleaning up carefully).
   - Run `misfit plan`, `misfit convert-gguf`, `misfit check`, and a real prompt through `misfit-gemma` / `misfit-server` comparing greedy output coherence, memory footprint, and `exl3_fitq` import vs `SNAP-GGUF`.
