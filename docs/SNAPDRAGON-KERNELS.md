# Snapdragon X Purwa Kernels Reference

Here is what each kernel computes, why we built it for Snapdragon X Purwa, and where it lives.

---

### 1. FITQ 2.0 CPU Kernels (Oryon ARMv8.6)
Lives in [neon_fitq2.rs](../kernels/src/platform/cpu/neon_fitq2.rs) and [fitq2.rs](../kernels/src/quant/fitq2.rs).

- **NEON Fast Walsh–Hadamard Transform (`hadamard_neon_f32`)**
  - *What it does:* Rotates incoming 128-wide activation blocks using butterfly add/subtract passes before multiplying against FITQ 2.0 weights (and rotates outputs back when needed).
  - *Why it matters:* FITQ 2.0 compresses weights aggressively (down to 1.9 bpw) by spreading outlier energy evenly via Hadamard rotations. Doing this in NEON keeps rotation overhead negligible instead of bottlenecking every layer.
- **NEON A8 Activation Quantiser & `2×8` Tile Packer (`quantize_block_neon_a8`, `pack_mm2x8_neon`)**
  - *What it does:* Converts FP32 activations into signed 8-bit integers (`int8`) with per-block scales, and rearranges them into the `2×8` interleaved tile layout required by ARM's matrix-multiply instruction (`USMMLA`).
  - *Why it matters:* Preparing activations once per layer lets every expert and dense projection reuse them directly in hardware matrix units.
- **All 16 FITQ 2.0 Code Unpackers (`FQ0.5`–`FQ6` + `PLAIN8`)**
  - *What it does:* Decodes compressed `16×16` weight tiles from trellis and split-bit encodings straight into NEON registers as unsigned 8-bit integers, on the fly, without ever materialising an FP16/FP32 weight matrix in RAM.
  - *Why it matters:* Keeps all 82 compiled variants at **zero register spills** so Oryon's out-of-order pipeline stays fed directly from LPDDR5X bandwidth.
- **`USMMLA` / `USDOT` / `SDOT` Matrix-Multiply Family (`fitq2_i8mm_range`, `fitq2_dotprod_range`)**
  - *What it does:* Multiplies the decoded unsigned 8-bit weights against signed 8-bit activations using dedicated micro-kernels tuned by batch width (`M=1` uses `USDOT` for single-token decode; `M=2`, `M=4`, and general prefill use `USMMLA`, which does 32 multiply-accumulates per instruction).
  - *Why it matters:* Gives 2–4× higher compute throughput than scalar or standard NEON FP32 during multi-token speculative verification and CPU-side prefill.

---

### 2. Upgraded `KLAY` Quantised Kernels (Oryon ARMv8.6)
Lives in [neon.rs](../kernels/src/platform/cpu/neon.rs), [moe.rs](../model/src/layers/moe.rs), and [bf16.rs](../kernels/src/quant/bf16.rs).

- **5-Vector `KLAY` `SDOT` Sweeps (`q45k_lay_matmul`, `q6_lay_matmul`, `q3k_lay_matmul`)**
  - *What it does:* Multiplies 4 laid-out weight rows against up to **5** token vectors at once in a single memory pass (upstream ToRC capped this at 3 vectors).
  - *Why it matters:* With `MTP=4` speculative decoding, every verify pass runs 5 tokens together. Upstream had to read every active expert's weights from RAM **twice** (3 tokens, then 2 tokens); our 5-vector kernel reads each expert **once**, nearly halving decode memory traffic while staying bit-identical.
- **Oryon 96 KiB L1D `SMMLA` GEMM Tuning (`gemm_rows`)**
  - *What it does:* Doubles the stack-resident unpacked block buffer (`16 -> 32` blocks, ~50 KiB) and keeps `Q4_K` tiles resident across multiple token pairs.
  - *Why it matters:* Exploits Oryon's unusually large 96 KiB L1 data cache during `SMMLA` prefill and verify passes.
- **Chunked `IQ3_XXS` / `IQ3_S` / `IQ4_NL` `KLAY` Dispatch (`klay_matmul`)**
  - *What it does:* Loops batches larger than 3 vectors in `≤3`-vector chunks through the repacked `KLAY` kernels.
  - *Why it matters:* Fixes a bug where batches of 4+ tokens fell back to raw source pages that had already been freed after repacking (which caused corrupted output on `GSQ-RCO IQ3_XXS`).
- **F32×Q8_K Row Kernels (`f32_matmul_q8k`)**
  - *What it does:* Multiplies unquantised FP32/BF16 router and n-gram tables directly against `Q8_K` quantised activations.
  - *Why it matters:* Avoids dequantising activations back to FP32 just to run small high-precision router/table matrices.

---

### 3. NemoChonk-Specific Oryon CPU Kernels
Lives in [nemochonk.rs](../model/src/models/nemochonk/nemochonk.rs).

- **GDP Decode Kernel (`gdp_head_step_neon`)**
  - *What it does:* Updates NemoChonk's 32 recurrent Gated Delta Product layers during token generation — applying three rank-1 Householder updates and reading out the query across a head's `128×128` state matrix in L1-sized 4-row NEON strips.
  - *Why it matters:* Recurrent state updates are memory-bound; fusing all three Householder steps per strip reads and writes the state once instead of three times.
- **GDP Prefill `BFMMLA` Kernels (`gdp_precompute_wy16_gram_bf16`, `gdp_apply_wy16_half_bf16`, `pack_pair_128_bf16`)**
  - *What it does:* Reformulates 16 consecutive recurrent tokens into blocked WY matrix multiplications and executes the Gram matrices and state updates using hand-written **ARMv8.6 `BFMMLA` inline assembly** (bfloat16 `2×4 × 4×2` matrix-multiply accumulating in FP32).
  - *Why it matters:* Standard token-by-token recurrence would cripple 46K–128K prefill. Converting recurrence into `BFMMLA` blocks turns a sequential memory bottleneck into compute-dense matrix math (~4× faster prefill recurrence).
- **Lightning Indexer Scorers (`score_indexer_topk_multi_4x128_i8mm` + `DotProd` variants)**
  - *What it does:* For NemoChonk's 8 sparse attention layers, scores incoming queries against every past token's compressed `int8` indexer key (`4 heads × 128 dims`) using `SMMLA` (2 keys × 4 heads at once) or multi-query `SDOT` streaming, keeping only the top-K highest-scoring positions in a bounded reservoir.
  - *Why it matters:* At 46K–128K context, scanning all past tokens is expensive; streaming each key once from DRAM across multiple queries cuts indexer memory traffic up to 8×.
- **Sparse Flat MQA Kernel (`flat_mqa_pass_8h_i8mm`)**
  - *What it does:* Runs Multi-Query Attention over only the selected top-K positions directly against `Int8`-quantised KV cache, scoring 8 query heads simultaneously via `SMMLA`.
  - *Why it matters:* Eliminates FP16 KV dequantisation overhead and keeps long-context attention fast on CPU.
- **Fused Hyper-Connections (`hc_read`, `hc_read_dual`, `hc_write`, `hc_write_and_read`)**
  - *What it does:* Combines NemoChonk's 3-stream Hyper-Connection mixing, residual writes, next-sublayer reads, and RMSNorm into single NEON sweeps over the activation vector.
  - *Why it matters:* Without fusion, each layer would traverse the 3 residual streams 4–5 separate times in RAM; fusion cuts that bandwidth sharply across all 40 layers.
- **Fast Elementwise NEON Kernels (`clamped_relu2_slice_neon`, fast `expf`, `SiLU`, L2-norm)**
  - *What it does:* Vectorises NemoChonk's `clamped_relu2` MoE activation (`(limit · tanh(x/limit))²`), softmax/SiLU exponentials, and GDN L2 normalisation across 4 floats at a time.
  - *Why it matters:* Removes scalar math stalls inside every MoE expert and attention block.

---

### 4. Cluster Interconnect Wire-Packing Kernels
Lives in [tp.rs](../model/src/runtime/tp.rs).

- **Wire Pack / Unpack-Add (`pack_f32_to_wire`, `unpack_wire_add_f32`) & Top-K Logit Sparsifier**
  - *What it does:* Compresses FP32 activation/residual payloads into BF16 (2× smaller), Q8 (4× smaller), or Q4 (8× smaller) before sending over USB4 RDMA or 1GbE, and unpacks-and-accumulates directly on arrival. For sampled decode, reduces the 262K-vocab logit vector to just the top 512 `(token_id, logit)` pairs (64× smaller).
  - *Why it matters:* Keeps the 1GbE hop (`Node 1 -> Node 2`) and USB4 RDMA syncs out of the critical path on both prefill and sampled decode.

---

### 5. Hexagon v73 NPU Kernels & Graph Extensions (`misfit` / `torc`)
Lives in [split.rs](../kernels/src/platform/npu/split.rs), [wait.rs](../kernels/src/platform/npu/wait.rs), and [ggml.rs](../kernels/src/platform/npu/ggml.rs).

- **Fused `clamped_relu2` MoE Expert Graph (`set_clamped_relu2`)**
  - *What it does:* Submits the shared expert plus up to 48 hot routed experts per layer (`up -> clamped_relu2 -> down`) as one fused Hexagon HTP graph instead of bouncing back to CPU between `up` and `down`.
  - *Why it matters:* Eliminates host↔DSP round-trips and offloads the heaviest experts during prefill to the NPU.
- **Async Double-Buffered Dispatch (`new_graph` / `start_graph`) & Parallel Input Copy**
  - *What it does:* Runs NPU dense projections and hot-expert graphs asynchronously in the background while all 8 Oryon CPU cores chew through the remaining cold routed experts and RDMA transfers simultaneously.
  - *Why it matters:* This CPU+NPU overlap is the core reason 3-box prefill scales to **631 tok/s**.
- **Load-Time FITQ 2.0 → `Q4_0` NPU Repacker**
  - *What it does:* Converts FITQ 2.0 dense and hot-expert matrices into Hexagon's native `Q4_0` tensor format at startup (`~0.3 s` upload) so the NPU can execute FITQ 2.0 models directly.

---

### 6. Earlier `snapFIT` Kernels (llama.cpp / GGML Side)
Lives in the companion `abliter8-ai/snapFIT` repository (`kernels/`).

- **C++ FITQ 2.0 ARM `I8MM` Kernels** (`kernels/ggml_fitq2_arm_i8mm.cpp`) — the original C++ implementation of the FITQ 2.0 decoders and `USMMLA` loops before we ported them to Rust in MISFIT/ToRc.
- **Bit-Exact `PLAIN5`/`PLAIN6`/`PLAIN8` Runtime Repacker** (`kernels/snapfit_repack.cpp`) — expands slow-to-decode FITQ 2.0 slabs in RAM into flat 5/6/8-bit tiles with zero accuracy loss for faster `I8MM` decode.
- **Adreno X1-45 Vulkan Concurrent `M=1` Decode Kernel** (`kernels/vulkan/snapfit_vk_decode.cpp`) — splits single-token decode matrices horizontally so the Adreno iGPU computes the top rows through unified cached RAM at the same time the 8 Oryon CPU cores compute the bottom rows.
- **Multi-Process Hexagon `npud` Coprocessor Client** (`kernels/snapfit_npu.cpp`) — offloads grouped Q+K+V and gate+up prefill matmuls over local Unix sockets to isolated `npud` worker processes so llama.cpp could use Hexagon safely.
