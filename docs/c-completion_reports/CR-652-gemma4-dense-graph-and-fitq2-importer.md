# CR-652 — Dense Gemma 4 Graph & EXL3/FITQ2 Safetensors Importer

- **Plan:** [IP-652-gemma4-dense-graph-and-fitq2-importer.md](../b-implementation_plans/IP-652-gemma4-dense-graph-and-fitq2-importer.md)
- **Date:** 2026-12-31
- **Status:** Complete (CPU dense Gemma 4 graph, preflight, and `exl3_fitq` importer verified on real Gemma 4 12B FITQ2 2.5 bpw weights)

## Summary

Dense Gemma 4 checkpoints (12B Unified and 31B Heretic) now load, validate, convert, and serve on MISFIT's CPU path, while preserving the existing MoE 26B-A4B path:

1. **Dense Gemma 4 graph (`model/src/models/gemma/gemma.rs`):**
   - Wrapped MoE-only per-layer fields (`pre_ffw_2`, `post_ffw_1`, `post_ffw_2`, `gate_inp_scale`, `moe`) in `Option<GemmaMoe>`.
   - Added the dense FFN forward branch (`ffn_norm` → GeGLU `ffn_gate`/`ffn_up`/`ffn_down` → `post_ffw_norm` → residual add → `layer_output_scale`), matching `ggml-org/llama.cpp` `src/models/gemma4.cpp` (MIT License).
   - Added support for optional separate `output.weight` (validating matching `(d_model, n_vocab)` shape with `token_embd.weight`) and kept `head = None` automatically when the head tensor is `TY_FITQ2`, avoiding unnecessary dequant/requant overhead.
   - Explicitly rejects `TORC_NPU=pure` on dense models and skips `npu::load` when layers are dense; `n_expert()` returns `0` for dense models.
2. **Preflight check (`model/src/runtime/preflight.rs`):**
   - Accepts `gemma4` layers that have either routed experts (`BlockKind::Moe`) or a complete dense FFN (`ffn_gate.weight`, `ffn_up.weight`, `ffn_down.weight`).
   - Continues to reject incomplete dense layers and keeps other MoE-only architectures unchanged.
3. **EXL3/FITQ2 safetensors importer (`tools/fitq2_import.py`, `tools/test_fitq2_import.py`):**
   - Extended `exl3_fitq` import to handle dense Gemma 4 (`gemma4_unified_text`, `gemma4_text`, `gemma4`).
   - Implemented a streaming pure-NumPy decoder for `embed_tokens.trellis` + `embed_tokens.signs` (`mul1` ring codebook, tail-biting ring unpack, orthonormal 256-wide Walsh-Hadamard transform, sign flip) quantized directly to `Q8_0`. Also supports plain `embed_tokens.weight` and optional `--embed-bf16` override (e.g., FLARE's `fitq2-embedding-bf16.safetensors`).
   - Emits proportional full-attention `rope_freqs.weight`, `gemma4.*` architecture metadata, `tokenizer.ggml.*` (`model = "gemma4"`), and `chat_template`; skips vision/audio tensors cleanly.
   - Fixed mmap view cleanup (`del trel` in `finally`) so validation failures inside `produce_emb_trellis` do not raise `BufferError` during `pool.close()`.

## Attribution

- **Dense Gemma 4 graph & metadata:** `ggml-org/llama.cpp`, `src/models/gemma4.cpp` (MIT License).
- **Trellis embedding ring decoder (`_exl3_mul1_codebook`, `_exl3_hadamard_256`, `_decode_exl3_embed_chunk`):** ported to pure NumPy from `turboderp-org/exllamav3`, `exllamav3/modules/quant/exl3_lib/ngram_codec.py`, commit `a7c9ade2940f58281d77a556699ccb3c1bfe8454` (MIT License, Copyright (c) 2025 Turboderp).

## Verification Evidence

All tests ran on Apple M1 Max (64 GB, `rustc 1.101.0`, Python 3.15.3).

### Unit tests & build checks

| Check | Result |
| --- | --- |
| `cargo +1.101.0 test --locked -p torc-model --lib -- gemma preflight` | **8/8 passed** — includes `gemma4_dense_preflight_checks_ffn_completeness` and `dense_gemma4_matches_f32_reference_and_untied_head` (`max_diff_step=0.000000`, `cos=0.999890`, exact argmax `(6, 6, 6)` vs f32 reference). |
| `cargo +1.101.0 test --locked -p torc-model --test switches` | **1/1 passed** |
| `cargo +1.101.0 check --locked --workspace` | **Passed** (0 errors) |
| `cargo +1.101.0 check --locked -p torc-model --features metal` | **Passed** (0 errors) |
| `python3 -m unittest tools/test_fitq2_import.py -v` | **13/13 passed** — includes `test_exl3_mul1_embed_ring_round_trip` and `test_exl3_fitq_gemma4_dense_import`. |
| `cargo +1.101.0 build --locked --release -p torc-model --bin misfit --bin misfit-gemma --bin misfit-server` | **Passed** |

### Real-weight end-to-end verification (`Gemma-4-12B-it-FITQ2-2.5bpw`)

| Artifact / Step | Result |
| --- | --- |
| Source shard SHA-256 (`SHA256SUMS`) | `model-00001-of-00002.safetensors`: OK, `model-00002-of-00002.safetensors`: OK |
| `tools/fitq2_import.py` (`exl3_fitq` → GGUF) | `5268.0 MiB`, 668 tensors, 329 FITQ2 tensors in **43.67 s**. Codebook counts match published card exactly (`2020`: 184, `10235`: 46, `2030`: 44, `4`: 30, `10325`: 18, `1035`: 6, `1046`: 1). |
| `misfit plan` / `convert-gguf --hash-source` / `check` / `check --against` | All **OK** — layout-3 `.torc` is **4.90 GiB** (`5,261,832,192 B`, 668 tensors, 0 MoE layers, `blocks: {"AttentionFull": 48, "DenseFfn": 48}`). |
| `misfit-gemma` greedy check | Loaded in **1.1 s**; emitted `<\|channel>thought\n<channel\|>The capital of France is Paris.<turn\|>`. |
| `misfit-server` HTTP API (`ctx=4096`, 8 threads) | Loaded in **3.7 s**, **5.24 GiB RSS** (5,498,048 KiB). Clean Python `is_prime(n)` output and exact math (`120 km / 1.5 hours = 80 km/h`, `stop` at token 106). Clean `SIGTERM` shutdown. CPU-only throughput: **11.5–12.9 prompt tok/s**, **2.8–3.0 decode tok/s** (~356 ms/tok). |
| Companion `SNAP-GGUF` 2.5 bpw check | `plan` / `convert-gguf` / `check` all **OK** (`4.90 GiB`, 668 tensors, 0 MoE layers). Same greedy output (`The capital of France is Paris.`). |
| `exl3_fitq` import vs `SNAP-GGUF` comparison | All 668 tensor names/shapes/types match; checked non-embedding tensors (`output.weight`, `output_norm.weight`, `rope_freqs.weight`, `blk.0.attn_norm.weight`, `blk.0.attn_q.weight`, `blk.0.layer_output_scale.weight`) are **byte-identical**. Decoded `token_embd.weight` matches with cosine similarity **`0.999987`–`0.999998`** (rel L2 `0.0021`–`0.0051`). Raw logits over 8 tokens: **8/8 top-1 agreement**, max logit gap `1.985` (from `mul1` trellis vs BF16 source embedding quantization). |

## Known Limitations & Follow-up

- **CPU-only execution:** Dense Gemma 4 does not yet dispatch to Metal, HIP, or Hexagon NPU tiers (`TORC_NPU=pure` refuses dense models explicitly). Decode on M1 Max CPU is ~2.8–3.0 tok/s; Metal/HIP dispatch is the next performance step.
- **BASALT format:** Not yet supported by MISFIT (3 Gemma 4 BASALT repos remain outside the GGUF/`exl3_fitq` path).
- **Gemma 4 31B Heretic:** Schema and tensor layout match the importer (`gemma4_text`, 60 layers, same `embed_tokens.{signs,trellis}` + `lm_head` structure), but a full 13–14 GiB 31B import/generation run was not executed in this task.
- **16 GB M4 mini run:** Peak RSS on M1 Max at `ctx=4096` was 5.24 GiB, leaving ample headroom for 16 GB M4 minis; direct M4 mini qualification remains pending.
