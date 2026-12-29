# FITQ 2.0 Importer Consolidation Note (Agent C → Agent B)

- **Date:** 2026-12-29
- **Reference implementation:** `tools/fitq2_import.py` and `tools/test_fitq2_import.py` on branch `agent-c/apple-fitq2`.
- **Ownership:** Shared importer consolidation stays with Agent B. This note pins the verified `FITQ 2.0` (`Morrowmake/fitq` `d80d8ee94f7fbd4813824ce56d3904a7a16ea355`) manifest contract, tensor transforms, wire IDs, and golden cross-Mac hashes verified on `Qwen/Qwen3.5-2B`.

---

## 1. Verified `fitq_manifest.json` Schema (v2)

1. **Header fields:** `format == "FITQ"`, `version == 2`, `tile_order == "input_major"`, `tensors` (dict of tensor records; legacy `records` also accepted).
2. **Record kinds:**
   - `signs`: `parts.bits` → `<key>.signs` (`U32`, `[ceil(n/32)]`, LSB-first bitmask).
   - `packed`: `code` (`fq0p5`..`fq6`), `shape = [N, K]`, `rot_in`, `rot_out`, `sign_in` (key into `signs`), `unit`, `parts.streams` (`[K/16, N/16, W]` `U32`), `parts.s_row` (`[N]` `F32`), optional `parts.out_signs` (`[ceil(N/32)]` `U32`, omitted when `rot_out == 1`, e.g. `lm_head.weight`).
   - `plain8`: flat `[N, K]` `U8` (`parts.q`), packed into `[N/16, K/16, 64]` `U32` tiles with wire ID `8` (index `15`).
   - `int8row` (embeddings): `parts.u8` (`<name>.q`, `[V, D]` `U8`) and `parts.scale` (`<name>.scales`, `[V]` `F16`). Converted **0-bit losslessly** to GGUF `Q8_0` (`u8 - 128` as `i8`, repeating row `f16` scale per 32-element block).
   - `exact`: `dtype` (`BF16`/`F32`), `parts.data`. Note: `safetensors` numpy loader raises `TypeError` on `bfloat16`; read via `torch` (`framework="pt"`) and cast `.float().numpy()`.
3. **Tile order & `FTQ2` v2 header:**
   - Transpose `streams` from `[K/16, N/16, W]` → `[N/16, K/16, W]` (`FITQ2_SWIZZLE_ORYON_NT_KT_V1 = 1`) without transposing logical `[N, K]`.
   - Emit 64-byte `FTQ2` header with `FITQ2_VERSION = 2` and exact MISFIT wire `code_id`s from `kernels/src/quant/fitq2.rs` (`fq0p5=20050`, `fq0p75=20075`, `fq1=20100`, `fq1p25=20125`, `fq1p5=20150`, `fq1p75=20175`, `fq2=2020`, `fq2p5=10325`, `fq3=2030`, `fq3p5=10235`, `fq4=4`, `fq4p5=10345`, `fq5=1035`, `fq5p5=10355`, `fq6=1046`, `plain8=8`).

## 2. Qwen3.5 Dense Text Mapping Rules (`qwen35`)

- Derive all dimensions from `config.json` `text_config` (never hardcode 27B splits). For `Qwen3.5-2B`: `d_model=2048`, `d_ff=6144`, `n_layers=24` (18 `linear_attention`, 6 `full_attention` at `3,7,11,15,19,23`), `qkv=6144`, `z=2048`, `vocab=248320`, `nk=16`, `nv=16` (`nv_per_k=1`).
- **Norms:** Add `+1.0` to `Qwen3_5RMSNorm` weights (`input_layernorm`, `post_attention_layernorm`, `model.language_model.norm`, `q_norm`, `k_norm`). Do **not** add `+1.0` to `Qwen3_5RMSNormGated` (`linear_attn.norm` → `ssm_norm.weight`).
- **DeltaNet:** Transform `A_log` → `ssm_a = -exp(A_log)`. Squeeze `conv1d.weight` `[conv_dim, 1, 4]` → `[conv_dim, 4]` (GGUF dims `[4, conv_dim]`).
- **Tokenizer KVs:** `tokenizer.ggml.model = "gpt2"`, `tokenizer.ggml.pre = "qwen35"`, `add_bos_token = false`, `eos_token_id = 248044`, preserving `chat_template.jinja`.
- **Unmapped exact tensors:** Vision (`model.visual.*`) and MTP (`mtp.*`) are preserved in the canonical FITQ2 pack and explicitly accounted for in the import receipt when building a text-only `.torc`.

## 3. Golden Verification Hashes (`Qwen/Qwen3.5-2B` @ `15852e8c`)

| Artifact | Size | SHA-256 | Verified Parity |
| --- | --- | --- | --- |
| `Qwen3.5-2B` BF16 `model.safetensors-00001-of-00001.safetensors` | `4.2 GiB` | `aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1` | Pinned source |
| `qwen35-2b-fitq2-4.5.torc` (frozen cross-Mac baseline) | `1.60 GiB` | `c8d5e4aa29a31a731af552dea3b11e5c162119e77a06de4494a2cacacb2b8b1a` | `misfit check --against` OK; 128-tok KL `0.00889` vs BF16; **0.0 KL bit-exact** across M1 CPU, M4 CPU, M1 Metal (`seq` & `block=32`) |
| `qwen35-2b-fitq2-3.5.torc` | `1.44 GiB` | `6d85f960c909de9d` (prefix) | `misfit check --against` OK; 128-tok KL `0.03005` vs BF16 |
| `qwen35-2b-fitq2-2.5.torc` | `1.28 GiB` | `4419f5c75e651ac2` (prefix) | `misfit check --against` OK; 128-tok KL `0.11806` vs BF16 |

Unit tests: `python3 tools/test_fitq2_import.py` (tests `int8row -> Q8_0` bit-exactness, all 16 `FTQ2` code slabs, and bad-dimension rejection). Replay harness: `tools/qwen_ref_replay.py`.
