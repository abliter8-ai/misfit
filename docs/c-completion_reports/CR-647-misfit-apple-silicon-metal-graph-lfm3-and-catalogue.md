# CR-647 — MISFIT Apple Silicon: Single-CB Metal Decode, LFM3-1.7B, and FITQ2 Catalogue Verification

- **Date:** 2026-12-29
- **Branch:** `agent-c/apple-fitq2`
- **Hardware:** Apple M1 Max (64 GB unified memory, 24-core GPU, 400 GB/s) and Apple M4 Mac mini (16 GB unified memory, 10-core GPU, 120 GB/s)
- **Scope:** Controlled 5-format Qwen3.5-2B comparison, GPU-resident single-command-buffer Metal decode with Flash-Decoding and `simdgroup_matrix` prefill, LFM3-1.7B FITQ 2.0 end-to-end support, Inkling 2 Mini 3.5 bpw, and NemoChonk Nano 95B 1.90 bpw + disk-mark prefix reuse.

---

## 1. Key Engineering Changes

1. **Load-time lossless `FITQ2 -> plain8` expansion (`MISFIT_FITQ2_EXPAND_MB` / `MISFIT_FITQ2_METAL_EXPAND`):**
   - Decodes packed FITQ 2.0 tiles into unsigned 8-bit `plain8` tiles once at load time while preserving original centres, units, scales, and Hadamard rotations.
   - Verified **0-bit exact** (`0.000e+00` KL, `128/128` top-1, `0.000000` max abs diff) across all 15 compressed codebooks on both CPU and Metal.
   - Hardware-adaptive rule confirmed across both Qwen3.5-2B and LFM3-1.7B: load-time expansion delivers +30–36% decode speedup on 400 GB/s M1 Max, while staying packed on Metal is optimal on 120 GB/s 16 GB M4 mini (zero extra RAM, zero swap).
2. **GPU-resident single-command-buffer Metal decode (`MetalQwenGraph`):**
   - Eliminated synchronous per-layer Metal dispatches (97 CBs/token -> 1 CB/token) with persistent GPU state buffers, 2-pass Flash-Decoding split-K GQA (`16`/`32` splits) + `simd_sum` reductions, and 0-bit exact `simdgroup_matrix<half, 8, 8>` -> `float` Metal prefill GEMM (`fitq2_matmul_expanded_sgmm`, 2.27× faster M1 Max prefill).
   - Hardened GPU state ownership across `seq_swap`, `seq_dup`, `save_rec`, `load_rec`, `try_save_mark`, `try_load_mark`, `state_bytes`, `set_state_bytes`, `commit`, and `markfile::NUMERICS` backend fingerprinting (`TORC_FITQ2_BACKEND`, `TORC_METAL_GRAPH`).
   - Interleaved `MISFIT_SLOTS=2` (`A1 -> B1 -> A2 -> B2`) matched independent fresh runs **4/4 exact** on both Macs.
3. **Native `LFM3-1.7B` importer, CPU graph, and single-CB Metal decode:**
   - Added `lfm3` architecture support (`format/src/convert.rs`, `model/src/models/mod.rs`, `hparams.rs`, `attn.rs`, `forward.rs`, `serve.rs`, `tools/fitq2_import.py`): 13 gated causal short-convolution layers (`conv_L_cache=7`), 5 sliding-attention layers (`window=256`, `theta=10000`), 6 global-attention layers (`theta=1000000`, zero-tail partial RoPE over full `head_dim`), per-head sigmoid attention output gates, sandwich RMSNorms (`post_operator_norm` / `post_ffn_norm`), and `<tool_call>` XML tool-call parsing.
   - Extended `MetalQwenGraph` with `lfm3_shortconv_f32`, `qwen_rmsnorm_add_f32`, `lfm3_attn_head_gate_f32`, dual-RoPE buffers, and sliding-window attention bounds.

---

## 2. Qwen3.5-2B Controlled Matrix (Identical Source, Prompts, `MTP=0` unless noted)

| Format | `.torc` Size | BF16 KL (128 tok) | M1 Max CPU (packed -> `plain8`) | M1 Max Metal (packed -> `plain8`) | M1 Max Prefill (CPU / Metal) | M4 mini CPU (packed -> `plain8`) | M4 mini Metal | M4 mini Prefill (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Q4_0` | 1.03 GiB | `0.0723` (`111/128`) | `43.9` (`82.4` MTP) | — | `136.6` | `64.0` | — | `92.1` |
| `Q8_0` | 1.88 GiB | `0.0014` (`123/128`) | `33.3` | — | `142.1` | `12.7` | — | `72.0` |
| `FITQ2 4.5 bpw` | 1.60 GiB | `0.0089` CPU / `0.0086` Metal | `19.5 -> 28.0` | `42.8 -> 58.0` | `128.1 / 220.5` | `35.2 -> 44.0` | `42.4` packed | `216.3` |
| `FITQ2 3.5 bpw` | 1.44 GiB | `0.0301` | `24.0 -> 32.3` | `45.0 -> 58.3` | `159.0` | `38.7` packed | — | `209.5` |
| `FITQ2 2.5 bpw` | 1.28 GiB | `0.1181` | `26.0 -> 30.4` | `45.4 -> 59.1` | `153.7` | `34.5` packed | — | `169.3` |

- **Long-context Flash-Decoding (`FITQ2 4.5 bpw`, 100% needle retrieval, `0.0 MB` swap delta):**
  - M1 Max (`metal plain8`): `1K` `61.2 tok/s` (`3.15 GiB`), `4K` `53.4 tok/s` (`3.28 GiB`), `16K` `38.0 tok/s` (`3.66 GiB`, 9.05× over pre-Flash-Decoding `4.2 tok/s`).
  - M4 mini (`metal packed`): `1K` `27.8 tok/s` (`3.13 GiB`), `4K` `21.3 tok/s` (`3.24 GiB`), `16K` `15.0 tok/s` (`3.65 GiB`, 2.27× speedup).

---

## 3. LFM3-1.7B Cross-Mac Matrix (Zero Swap Delta on Both Hosts)

| Bitrate | `.torc` Size | BF16 KL (128 tok, no BOS / w/ BOS) | M1 Max CPU (packed -> `plain8`) | M1 Max Metal (packed -> `plain8`) | M1 Max Prefill (CPU / Metal) | M4 mini CPU (packed -> `plain8`) | M4 mini Metal (packed / `plain8`) | M4 mini Prefill (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `4.5 bpw` | 1.22 GiB | `0.0281` / `0.0190` | `23.8 -> 30.9` | `50.9 -> 69.3` | `185.0 / 220.8` | `35.7 -> 43.7` | `46.3` / `46.2` | `289.2` |
| `3.5 bpw` | 1.05 GiB | `0.1016` | `21.7 -> 28.1` | `51.4 -> 69.4` | `232.8 / 216.8` | `38.7 -> 43.6` | `45.9` / `45.8` | `286.2` |
| `2.5 bpw` | 0.88 GiB | `0.3330` | `28.6 -> 29.8` | `52.1 -> 68.9` | `206.4 / 215.9` | `44.8` / `43.9` | `47.9` / `46.2` | `306.0` |

- **Boundary & application checks (`4.5 bpw`):** 513-token BOS + conv (`L_cache=7`) + sliding-window (`256`) boundary check achieved `0.0062` mean KL and **502/513 (97.9%)** top-1 agreement with BF16 (100% top-1 at positions `0, 6, 7, 8, 254, 255, 256, 257, 512`). Live HTTP passed arithmetic, Python coding, OpenAI `tool_calls`, and **100% needle retrieval at 1K, 4K, and 16K** (`3.46 GiB` RSS, `0` swap).

---

## 4. Larger Catalogue on M1 Max & M4 Mini Limits

- **Inkling 2 Mini 3.5 bpw (`9.93 GiB`, `1fe21b9e88cf52d9...`, `check --against` OK):**
  - Identical greedy outputs across `CPU packed`, `CPU plain8`, `CPU default cache`, and `Metal packed` (`0.0 MB` swap delta).
  - Live HTTP: `3.7–4.3 tok/s`, `10.4–10.9 GiB` RSS, arithmetic pass, **4K needle pass**.
  - Staged BF16 DFlash2 drafter (`0.93 GiB`) loaded cleanly with exact greedy agreement, but acceptance was only **0.2–0.3%** (`1.6–2.0 tok/s`), confirming a drafter matched to the abliterated target is needed before enabling drafting.
- **NemoChonk Nano 95B 1.90 bpw (`30.80 GiB`, `73b396a00b49e4d0...`, `check --against` OK) + Disk-Mark Prefix Reuse:**
  - Cold turn (2,326 prompt tokens): **38.36 s** TTFT, **40.95 s** total, `32.4 GiB` RSS (`0.0 MB` swap delta), `~11.3 tok/s` decode.
  - Restarted pinned disk-mark hit: restored 2,310/2,326 tokens in **69.93 ms** from a **42 MiB** mark file. TTFT fell to **0.88 s** (**43.6× faster**), total turn fell to **3.35 s** (**12.2× faster**), verbatim exact output match, `32.0 GiB` RSS, `0.0 MB` swap delta.
  - Safe misses verified on 1-word system-prompt mutation (`36.95 s` TTFT) and tool-description mutation (`37.42 s` TTFT).
- **16 GB M4 mini limits:** `Qwen3.5-2B` and `LFM3-1.7B` (all bitrates, up to 16K context) are the largest verified models with zero swap growth on the assigned 16 GB mini (currently constrained to `4.3 GiB` free disk).

---

## 5. Verification Gates

- `cargo check --locked --workspace` (CPU-only): PASS
- `cargo test --locked --release -p torc-kernels --lib fitq2 --features torc-kernels/metal`: 6/6 PASS (all 16 codes packed & expanded parity)
- `Qwen3.5-2B 4.5 bpw` Metal regression post-LFM3: `0.008617` KL (`121/128` top-1, `58.78 tok/s`): PASS
