**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![MISFIT. It wasn’t supposed to fit. More intelligence. Less silicon.](./docs/abliter8/hero.png)

# MISFIT

**It wasn’t supposed to fit.** MISFIT is a local Rust inference engine built to run compressed **FITQ2** large language models on everyday hardware — from 16 GB Apple Silicon minis, 16 GB RTX 5060 Ti GPUs, and 32 GB Snapdragon X Linux boxes to 64 GB Strix Point and 128 GB Strix Halo systems.

Start with a GGUF or FITQ2 safetensors checkpoint, check whether this build recognises it, convert it once to `.torc`, and serve it over OpenAI Chat Completions, OpenAI Responses, or Anthropic Messages APIs.

MISFIT grew from the abliter8 Snapdragon Linux fork of **[Rendeverance/ToRc](https://github.com/Rendeverance/ToRc/tree/2fd4641a9eebc7d220362d248dda99dd83abcc96)** (with `min_p`, server-side sampling defaults, `MISFIT_MODEL_NAME`, and per-slot status metrics ported from `ToRc v0.1.19`). For Snapdragon X Linux OS setup, Hexagon NPU FastRPC permissions, and dual-rail USB4 RDMA networking, pair MISFIT with **[abliter8-ai/snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux)** and **[abliter8-ai/thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs)**.

---

## Supported hardware at a glance

| <img src="https://artifacts.abliter8.ai/a8-github/strixhalo.PNG" width="84" alt="AMD Strix Halo" /> | <img src="https://artifacts.abliter8.ai/a8-github/strixpoint.PNG" width="84" alt="AMD Strix Point" /> | <img src="https://artifacts.abliter8.ai/a8-github/max.PNG" width="84" alt="Apple Silicon" /> | <img src="https://artifacts.abliter8.ai/a8-github/snap.PNG" width="84" alt="Snapdragon X" /> | <img src="https://get.abliter8.ai/doc-assets/other_icons/abliter8-nvidia.png" width="60" alt="NVIDIA CUDA" /> |
| :---: | :---: | :---: | :---: | :---: |
| **Strix Halo · 128 GB**<br/>`gfx1151` ROCm HIP<br/>Nano 95B: **35.7 tok/s** | **Strix Point · 64 GB**<br/>`gfx1150` HIP + WMMA<br/>Qwen3.5-2B: **48.2 tok/s** | **M1 Max & M4 mini**<br/>Single-CB Metal graphs<br/>LFM3-1.7B: **125.5 tok/s** | **1–3× Snapdragon X**<br/>Oryon + NPU + USB4 RDMA<br/>Qwen4 35B: **851.7 pp / 53.4 tg** | **RTX 5060 Ti · 16 GB**<br/>`sm_120` CUDA Graphs<br/>Gemma 4 12B: **232.6 tok/s**<br/>Gemma 4 31B: **100.0 tok/s** |

<details>
<summary><strong>Full hardware, model & verification breakdown</strong></summary>

| Hardware | Highlights & evidence |
| --- | --- |
| **NVIDIA RTX 5060 Ti, 16 GB** (`sm_120`, CUDA 13.3, `--features cuda`) | **Dense Gemma 4 12B & 31B, 100% GPU-resident** ([CR-653](./docs/c-completion_reports/CR-653-cuda-sm120-fitq2-backend.md), [CR-654](./docs/c-completion_reports/CR-654-nvidia-rtx5060ti-full-gpu-runtime.md), [CR-656](./docs/c-completion_reports/CR-656-nvidia-rtx5060ti-phase2-prefill-speculative-45bpw.md), [CR-657](./docs/c-completion_reports/CR-657-nvidia-rtx5060ti-kb32-kv-sampling-multislot.md), [CR-658](./docs/c-completion_reports/CR-658-nvidia-rtx5060ti-gemma4-31b-swa-ring-assistant.md)). Default `kb32` block-32 `Q8_0` KV (`-71%` Q8 KLD penalty), `cublasLt` INT8 IMMA prefill, INT8 Tensor Core FA-2, captured CUDA Graphs, GPU-resident assistant drafter, and multi-slot batching (`MISFIT_SLOTS=N`). **Gemma 4 12B 2.5 bpw:** **4,777.1** (4K) / **3,924.6** (16K) tok/s prefill. **Gemma 4 12B 4.5 bpw (`n7_v65536`):** **232.6** code / **266.4** needle / **138.3** math decode; **180.8–183.9** agg (`c=4`, `14.8×` lower TTFT); `38/40` implied with sampling fix. **Gemma 4 31B 3.0 bpw (`12.65 GiB`, SWA ring buffer, `Q4_0` assistant):** **100.0** math / **89.3** code / **80.1** prose (**89.8** mean, `15.7 GiB` VRAM, `8K` ctx); **4/4** plain needle recall to `16K` and **3/3** drafted to `12K`; **33/40 (82.5%)** on IP-615 (`4/4` tool calls). |
| **Strix Halo, 128 GB** (Radeon 8060S `gfx1151`, ROCm HIP) | **NemoChonk Nano 95B A7B · FITQ2 1.90 bpw** ([CR-644](./docs/c-completion_reports/CR-644-misfit-strix-halo-fitq2-optimisation-and-validation.md), qualified). Full `--features hip` build, `448–455` Wave32 kernels with 0 spills. Cold prompt: **737.1** (8K) / **768.9** (21K) / **721.3** (110.6K) tok/s; warm cached TTFT **842.6 ms**. Greedy decode: **35.7 tok/s** (`c=1`), **42.9–43.5 agg** (`c=4`), **55.5 agg** (`c=8`). `16K 4×10` quality **37/40 (92.5%)**, dual-needle recall PASS at `110.6K`, 0-error 30-minute soak (0 swap). |
| **Strix Point, 64 GB** (Radeon 890M `gfx1150`, ROCm HIP) | **Coalesced `16×2` GEMV, GPU Split-RaBitQ & 8-wave `iu8` WMMA** ([CR-646](./docs/c-completion_reports/CR-646-misfit-strix-point-gfx1150-qualification.md), [CR-655](./docs/c-completion_reports/CR-655-misfit-strix-point-gfx1150-decode-optimization.md); `70.6 GB/s` M=1 GEMV, AVX-512 `VPOPCNTDQ` Split-RaBitQ & lossless `plain6` v2). **Qwen3.5-2B 4.5 bpw:** **483.8** (2.2K) / **459.5** (5.8K) WMMA prompt; **48.24** short / **43.76** (5.8K) decode (`6.7×` over v1 `7.20`); 25.5K Hermes warm reuse **1.30 s**; 30-min soak **500/500** (`0` swap). **Qwen3.8 27B 2.5 bpw:** **43.69** (2.2K) / **41.56** (5.8K) WMMA prompt; **6.39** decode (`4.2×` over v1 `1.51`). **Inkling 2 Mini 3.5 bpw (`plain6` v2 hybrid):** **62.8** prompt / **7.98** decode (`+43–59%` vs `plain8`). **Nano 95B 1.90 bpw:** **229.2** prompt / **12.4** plain decode (**14.2** suffix-drafted, CPU/hybrid; exceeds 28.7 GiB GTT ceiling). |
| **Apple Silicon** (M1 Max 64 GB & M4 mini 16 GB, Metal) | **GPU argmax, Flash-Decoding, Native Metal Split-RaBitQ & `MetalInkGraph`** ([CR-646](./docs/c-completion_reports/CR-646-misfit-apple-silicon-fitq2-qwen35-and-stock-torc.md), [CR-647](./docs/c-completion_reports/CR-647-misfit-apple-silicon-metal-graph-lfm3-and-catalogue.md), [CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md), [docs](./docs/APPLE-SILICON-SPLIT-RABITQ.md)). **Qwen3.5-2B 4.5 bpw:** **368.5** (4K) / **308.7** (16K) prompt and **112.9** (1K) / **109.9** (4K) / **84.9** (16K, `95.2` pk) decode on M1 Max Metal (`plain8`, `262/262` Split-RaBitQ audit, `0` misses); **172.0** (1K) / **124.3** (16K) prompt and **28.5** (exp) / **32.4** (pk) decode on M4 mini. **LFM3-1.7B 4.5 bpw:** **125.5** (`107.2` at 16K) M1 Max / **29.7** pk M4 mini. **Inkling 2 Mini 3.5 bpw (`MetalInkGraph`):** **38.7 / 28.3** short (**24.2** `alice`, `5.75×` speedup). **Nano 95B 1.90 bpw (M1 Max):** **15.6 tok/s** Metal packed (`31.2 GiB` RSS). Dense Gemma 4 12B runs on CPU ([CR-652](./docs/c-completion_reports/CR-652-gemma4-dense-graph-and-fitq2-importer.md)); Metal graph pending. |
| **1 × Snapdragon X, 32 GB** (Oryon + Hexagon NPU, [snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux)) | **Single-box Qwen4, Inkling 2 Wave 2, MiniCPM5 & Split-RaBitQ** ([CR-646](./docs/c-completion_reports/CR-646-misfit-snapdragon-split-rabitq-inkling-attn-and-decode.md), [CR-650](./docs/c-completion_reports/CR-650-misfit-snapdragon-minicpm5-npu-rabitq-dspark.md), [CR-651–654](./docs/c-completion_reports/CR-654-misfit-snapdragon-qwen4-fused-att-front-and-split-overlap.md), [CR-655](./docs/c-completion_reports/CR-655-misfit-snapdragon-inkling2-q2k-mixed-and-q3k-hillclimb.md); 82 ARM64 symbols, 0 spills). **Qwen4-35B-A3B GSQ-RCO `IQ3_XXS` (`att_front` + `SPLIT_E=96` + `SmartDraftHead`):** **413.6** (4K) / **416.2** (8K) / **376.9** (16K) / **331.3** (32K) prompt (`446.3` 4K / `335.6` 32K `MTP=0`); **42.2** code / **45.8** math / **50.0** tool / **33.9–38.0** `1K–32K` decode (`2,948/2,948` Split-RaBitQ audit, `0` misses, `5/5` recall `1K–32K`). **MiniCPM5-15B-A2.5B `Q4_K_M` (Tri-Engine):** **622.2** (1K) / **303.1** (16K) / **191.6** (32K) prompt; **64.8** (1K) / **37.3** (32K) plain; **92.95** math / **72.36** tool / **57.64** code (`DSpark`); `2×32K` 0 swap. **Inkling 2 Mini 3.5 bpw (`mixed` `Q2/Q3/Q4`):** **30.43** (1K) / **29.82** (4K) / **27.97** (16K) plain @ `13.87 GiB`; **38.18** math / **31.48** code (`DFlash2 K=3`). **Qwen3.5-2B 4.5 bpw:** **56.32** exact `plain6` / **68.18** Split-RaBitQ. |
| **Snapdragon X Plus, 16 GB** (Surface Pro 11 `X1P-64-100`, [setup](./deploy/snapdragon-cluster/surface-pro11-x1p64100/README.md)) | **Tri-engine Linux bring-up** ([CR-648](./docs/c-completion_reports/CR-648-misfit-snapdragon-x-plus-surface-pro-11-bringup-and-tri-engine.md), `scmi_memlat` LPDDR5X-8448 fix, Queue-Monitor Hexagon NPU, 82 symbols, 0 spills). **Qwen3.5-2B 4.5 bpw:** **909.6 tok/s** 12.8K prefill (CPU + NPU + Adreno X1-85, +92% over CPU-only) / **70.2 tok/s** short decode (`plain6` + Split-RaBitQ, 0 swap). **Inkling 2 Mini 3.5 bpw (16 GB):** **131.9 tok/s** 5.1K prefill / **21.5 tok/s** plain (**22.3** drafted) native packed FITQ2. |
| **2–3 × Snapdragon X, 32 GB each** ([thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs) USB4 RDMA) | **2× `TP=2` NemoChonk-Nano 95B 1.90 bpw (`128K` ctx, [CR-656](./docs/c-completion_reports/CR-656-misfit-snapdragon-nemochonk-tp2-q232-and-hillclimb.md)):** `Q4_K`/`Q3_K` trunk + lossless `Q2_32` MTP draft + `NPU_HOT_MB=680`: **369.5** (16K) / **365.5** (28K) prompt (**+33% vs CR-631**); **41.2** math / **44.8** code / **39.7** JSON / **31.3** prose (`MTP=3`, `100%` recall, `0` swap); experimental all-`Q2_32` trunk **375.1** / **48.7** math. **2× `PP=2` Qwen4-35B-A3B GSQ-RCO `IQ3_XXS` (`40K` ctx, [CR-649](./docs/c-completion_reports/CR-649-misfit-snapdragon-qwen4-35b-gsq-rdma-rabitq.md)):** **851.7** (8K) / **831.5** (16K) / **698.9** (32K) prompt; **53.4** (1K) / **48.0** (16K) / **34.2** (32K) `pipespec`; **60.9** 2-slot (`3,344/3,344` audit, `0` misses). **2× `TP=2` Inkling 2 Mini 3.5 bpw (`mixed`, [CR-655](./docs/c-completion_reports/CR-655-misfit-snapdragon-inkling2-q2k-mixed-and-q3k-hillclimb.md)):** **264.4 / 18.06** (4K), **252.7 / 16.91** (16K, `8.38 GiB`/box); `4×16K` 2-replica **225.1 / 238.4 s** (`4/4` recall). **3× `PP=3` Nano 95B** (pre-rename): 617.3–621.4 prompt at 46K, 599.5 at 124K, 38/40 quality. |

The 3× `PP=3` Nano 95B row comes from the [pre-rename engine](https://github.com/abliter8-ai/misfit/commit/3ce57ce9a27f2897e975e16877500aad5fe760c8). All CUDA `sm_120`, Strix Halo, Strix Point, Apple Silicon Metal, 2× `TP=2` NemoChonk `Q2_32`, Qwen4 single-box / `PP=2`, MiniCPM5, Inkling 2, and Qwen3.5 Snapdragon rows are post-rename MISFIT commits. Prompt processing and reply generation are reported separately; plain greedy decoding and speculative/drafted decoding are never mixed.

</details>

---

## How MISFIT works

MISFIT keeps weights compressed in memory and routes work to the fastest exact path on each machine — full models or prompt batches on CUDA, Metal, ROCm HIP, or Hexagon NPU tiers, with single-token generation where memory bandwidth and latency win.

```mermaid
flowchart LR
    A["GGUF or FITQ2 Safetensors"] --> B["misfit convert / fitq2_import.py"]
    B --> C[".torc layout 3 (verified)"]
    C --> D["MISFIT Rust Runtime & Scheduler"]
    D --> E["Snapdragon X<br/>Oryon I8MM · Hexagon NPU<br/>USB4 RDMA TP=2 / PP=3"]
    D --> F["NVIDIA CUDA (sm_120)<br/>DP4A · INT8 IMMA<br/>SWA Ring · Assistant Draft"]
    D --> G["AMD Strix Halo & Point<br/>ROCm HIP Wave32<br/>gfx1151 / gfx1150 · WMMA"]
    D --> H["Apple Silicon<br/>Metal Single-CB Graphs<br/>M1 Max / M4 mini"]
    D --> I["x86-64 CPU<br/>AVX2 · AVX-VNNI<br/>AVX-512 VNNI / VPOPCNTDQ"]
    E & F & G & H & I --> J["OpenAI / Responses / Anthropic API<br/>+ Live Status Page"]
```

![Diagram of MISFIT's five-pronged attack showing how FITQ2 quantization, kb32 KV cache and SWA ring buffer, custom kernels and CUDA Graphs, GPU-resident assistant drafting with ranked draft vocabulary, and standalone Split-RaBitQ output-head screening combine on Gemma 4 12B 4.5 bpw (16 GB RTX 5060 Ti) to reach 4,659 tok/s 2K prefill, 232.6 tok/s code decode, 38/40 implied IP-615 quality, and 183.9 tok/s 4-slot aggregate throughput.](./docs/abliter8/multi_pronged_attack.png)

<details>
<summary><strong>How the five pieces compound (no single trick does it alone)</strong></summary>

- **FITQ2 compression (1.9–4.5 bits per weight):** Non-uniform codebook quantisation with 128-element Hadamard rotations keeps token probabilities much closer to BF16 than ordinary 4-bit formats, letting a 95B Mixture-of-Experts model fit in ~30.8 GiB and dense Gemma 4 31B fit 100% in 16 GiB VRAM.
- **Lossless load-time expansion (`plain6` / `plain8`) & `Q2_32`:** On machines with spare RAM, MISFIT unpacks FITQ2 tiles once at startup into bit-identical 6-bit (`plain6`) or 8-bit (`plain8`) SIMD-friendly layouts (AVX-512 VNNI, NEON, Metal, HIP). For Mixture-of-Experts on Snapdragon X, zero-overhead `Q2_K` (`336 B/quad`) and `Q2_32` (32-weight groups, 6-bit scales/mins, `0-ULP` `SDOT`==`SMMLA`) cut memory footprint and speed up prefill and drafting.
- **Split-RaBitQ vocabulary screening (opt-in):** Large vocabularies (200K–262K tokens) can take 20–30% of every generated token. Inspired by Cheblan's **Subspace-Deflated Split-RaBitQ** architecture in `fastasfuck` (FAF, `docs/SPLIT_RABITQ.md`) and implemented independently under MIT/Apache-2.0 on top of the RaBitQ and Extended RaBitQ papers across CPU (NEON + AVX-512 `VPOPCNTDQ`), Metal, HIP Wave32, and CUDA `sm_120`, `MISFIT_LM_HEAD_RABITQ=1` skips >99% of vocabulary rows, rescores survivors exactly, and falls back to the full head automatically on overflow.
- **Hybrid, speculative & multi-box execution:** Full-GPU CUDA Graphs with assistant drafting on `sm_120`, single-command-buffer Metal graphs (`MetalQwenGraph` and `MetalInkGraph`) on Apple Silicon, `HipQwenGraph` + 8-wave `iu8` WMMA prefill + `MISFIT_HIP_MIN_M` hybrid dispatch on AMD Radeon iGPUs, and Hexagon NPU + dual-rail USB4 RDMA `TP=2`/`PP=3` via [thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs) on Snapdragon X Linux.

</details>

---

## Subspace-Deflated Split-RaBitQ (key differentiator)

Large vocabularies (130K–262K tokens) turn the output head into a memory-bandwidth wall, often taking **20–30% of every generated token**. **Subspace-Deflated Split-RaBitQ** — a concept originated and named by **Cheblan** (`fastasfuck` / FAF, `docs/SPLIT_RABITQ.md`) — cuts that read down dramatically while keeping greedy output exact in live audits across **five** execution backends (ARM64 NEON, x86 AVX-512 `VPOPCNTDQ`, Apple Silicon Metal, AMD ROCm HIP Wave32, and NVIDIA CUDA `sm_120`).

![Four-stage visual explainer showing how Subspace-Deflated Split-RaBitQ cuts a 248,320-row 508.6 MB vocabulary head down to an 85.4 MB 1-bit Stage 1 screen, roughly 5 to 22 Stage 2 rows, and exact full-weight rescoring with 0 misses across 11,690+ audited tokens. Concept originated by Cheblan (fastasfuck).](./docs/abliter8/split_rabitq_explainer.png)

<details>
<summary><strong>Per-backend results, live audits, limits & how to enable</strong></summary>

Independently implemented under MIT/Apache-2.0 (zero AGPL code reused) on top of **Cheblan's** Subspace-Deflated Split-RaBitQ architecture, RaBitQ (`arXiv:2405.12497`), and Extended RaBitQ (`arXiv:2409.09913`). Opt-in and off by default; supports `FITQ2`, `Q8_0`, and `Q6_K` output heads with automatic fail-closed fallback on overflow, NaN, or deterministic `EXACT=1` mode.

| Platform & model | Full head vs Split-RaBitQ | Live audit | Source |
| --- | --- | --- | --- |
| **Snapdragon X · Qwen4 35B `Q6_K`** (`248K`) | **`3.98 → 1.09–1.10 ms`** (**3.62×** faster head, 92% DRAM roofline) | **`3,344 / 3,344`** (`830.4M` comps), **0 misses** | [CR-649](./docs/c-completion_reports/CR-649-misfit-snapdragon-qwen4-35b-gsq-rdma-rabitq.md) |
| **Snapdragon X · Qwen4 35B single-box** (`R=64`) | Opt-in default on `blk.40` MTP + `SmartDraftHead` runs | **`2,948 / 2,948`**, **0 misses** | [CR-651–654](./docs/c-completion_reports/CR-654-misfit-snapdragon-qwen4-fused-att-front-and-split-overlap.md) |
| **Snapdragon X · MiniCPM5 `Q6_K`** (`131K`) | `32.0–36.3` avg rows rescored, `0.0%` OOS fallback | **`3,463 / 3,463`** (`452.1M` comps), **0 misses** | [CR-650](./docs/c-completion_reports/CR-650-misfit-snapdragon-minicpm5-npu-rabitq-dspark.md) |
| **Snapdragon X · Qwen3.5-2B & Inkling 2** | **`68.18 tok/s`** Qwen3.5 (`+75%` vs packed); Inkling head **`4.23 → 1.29 ms`** (`-70%`) | **`1,408 / 1,408`** (`313.3M` comps), **0 misses** | [CR-646](./docs/c-completion_reports/CR-646-misfit-snapdragon-split-rabitq-inkling-attn-and-decode.md) |
| **Apple Silicon Metal · Qwen3.5-2B** | **508.6 MB → 85.4 MB** Stage-1 read (`R=64`, **-83%**); M4 mini **`+11–24%`** (`16K: 21.4 → 25.3 tok/s`) | **`262 / 262`**, **0 misses**, `0%` fallback | [CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md) · [docs](./docs/APPLE-SILICON-SPLIT-RABITQ.md) |
| **Strix Point · AVX-512 `VPOPCNTDQ` & HIP** | `HipQwenGraph` w3 Qwen3.5 **`43.2 → 48.2 tok/s`**; Qwen3.8 27B `-4 to -10 ms/tok` | **`267 / 267`** (CPU), **0 misses**, `0%` fallback | [CR-655](./docs/c-completion_reports/CR-655-misfit-strix-point-gfx1150-decode-optimization.md) |
| **RTX 5060 Ti `sm_120` CUDA · Gemma 4 12B** | **`1.86 → 0.63–0.73 ms`** head (`kb32` `56.3 → 59.9 tok/s` with overflow fallback) | **`7 / 7`** exact parity (overflow → full head) | [CR-654](./docs/c-completion_reports/CR-654-nvidia-rtx5060ti-full-gpu-runtime.md) · [CR-657](./docs/c-completion_reports/CR-657-nvidia-rtx5060ti-kb32-kv-sampling-multislot.md) |

**Where not to turn it on (honest limits):**
- **Hexagon v73 `HTP0`-only** ([harness](./tools/hexagon_htp0_rabitq/README.md)): `Q1_0` ran at `17.72 GB/s` vs `56.21 GB/s` for `Q4_0`, plus `~11 ms` per synchronous FastRPC call, so Stage 1 alone (`~18.55 ms`) tied the full `Q4_0` head (`~18.38 ms`).
- **2× `TP=2` sharded NemoChonk head** ([CR-656](./docs/c-completion_reports/CR-656-misfit-snapdragon-nemochonk-tp2-q232-and-hillclimb.md)): rejected after A/B testing on the already-halved sharded head.
- **Deterministic Cauchy-Schwarz (`EXACT=1`):** conservatively fell back on 100% of tokens on Qwen3.5-2B; the sub-Gaussian threshold (`Z=8.5`, opt-in) is what makes pruning practical, so use `MISFIT_LM_HEAD_RABITQ_AUDIT=1` when qualifying a new model or basis.

```sh
# Enable Split-RaBitQ (CPU / Metal / HIP) and audit every decode step against the full head
MISFIT_LM_HEAD_RABITQ=1 MISFIT_LM_HEAD_RABITQ_RANK=64 \
MISFIT_LM_HEAD_RABITQ_Z=8.5 MISFIT_LM_HEAD_RABITQ_AUDIT=1 \
  ./target/release/misfit-server model.torc 8080 auto 8192
```

On CUDA (`sm_120`), set `MISFIT_CUDA_RABITQ=1` instead.

</details>

---

## Latest speedups on `main`

![Grouped bar chart comparing previous decode speed against merged main across seven matched configurations: Qwen3.5-2B on Strix Point rose from 7.2 to 48.2 tok/s, Inkling 2 on M1 Max from 4.9 to 28.3, Qwen3.8 27B on Strix Point from 1.5 to 6.4, LFM3-1.7B on M1 Max from 69.3 to 125.5, Qwen3.5-2B 16K on M1 Max from 51.2 to 84.9, Qwen3.5-2B 16K on M4 mini from 15.6 to 25.3, and Inkling 2 6.1K on Strix Point from 5.3 to 8.0.](./docs/abliter8/wave_gains.png)

<details>
<summary><strong>Exact matched before → after rows</strong></summary>

| Model & host | Change | Previous (tok/s) | Merged `main` (tok/s) | Gain | Source |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen3.5-2B · Strix Point (short) | `HipQwenGraph` v1 → w3 + GPU Split-RaBitQ | 7.2 | **48.2** | **+570%** | [CR-655](./docs/c-completion_reports/CR-655-misfit-strix-point-gfx1150-decode-optimization.md) |
| Inkling 2 Mini · M1 Max (short) | Legacy Metal → single-CB `MetalInkGraph` | 4.9 | **28.3** | **+475%** | [CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md) |
| Qwen3.8 27B · Strix Point (short) | `HipQwenGraph` v1 → w3 + GPU Split-RaBitQ | 1.5 | **6.4** | **+323%** | [CR-655](./docs/c-completion_reports/CR-655-misfit-strix-point-gfx1150-decode-optimization.md) |
| LFM3-1.7B · M1 Max (`alice`) | `CR-647` → `CR-652` Metal `plain8` | 69.3 | **125.5** | **+81%** | [CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md) |
| Qwen3.5-2B 16K · M1 Max | `e50ed93` → `CR-652` Metal exp + Flash-Decode | 51.2 | **84.9** | **+66%** | [CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md) |
| Qwen3.5-2B 16K · M4 mini | `e50ed93` → `CR-652` Metal pk + Split-RaBitQ | 15.6 | **25.3** | **+62%** | [CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md) |
| Inkling 2 Mini 6.1K · Strix Point | Hybrid `plain8` → lossless `plain6` v2 | 5.3 | **8.0** | **+52%** | [CR-655](./docs/c-completion_reports/CR-655-misfit-strix-point-gfx1150-decode-optimization.md) |

</details>

---

## Decode and prompt reading across all model lines

![Grouped bar chart comparing plain and drafted decode tokens per second across all nine tested model lines on MISFIT: Gemma 4 12B 57.9 plain / 232.6 drafted on RTX 5060 Ti, LFM3-1.7B 125.5 on M1 Max, Qwen3.5-2B 112.9 on M1 Max, MiniCPM5-15B 64.8 / 93.0 on Snapdragon X, Gemma 4 31B 29.7 / 89.3 on RTX 5060 Ti, Qwen4 35B 23.6 / 53.4 on 2x Snapdragon X PP=2, NemoChonk 95B 35.7 / 44.8, Inkling 2 Mini 30.4 / 38.2, and Qwen3.8 27B 6.4 on Strix Point.](./docs/abliter8/models_overview.png)

![Horizontal bar chart of cold prompt reading speeds in tokens per second across flagship hosts, from Gemma 4 12B at 4,777.1 tok/s on RTX 5060 Ti down to Qwen3.5-2B at 368.5 tok/s on M1 Max Metal.](./docs/abliter8/prefill_overview.png)

<details>
<summary><strong>Exact model-line & prompt-reading table</strong></summary>

| Model | `.torc` size | Strongest tested host | Cold prompt tok/s | Plain decode | Drafted / speculative |
| --- | ---: | --- | ---: | ---: | ---: |
| **Gemma 4 12B** (`2.5` / `4.5 bpw`) | 4.90 / 7.44 GiB | RTX 5060 Ti 16 GB (`sm_120` CUDA) | **4,777.1** *(2.5 bpw, 4K)* / **3,924.6** *(16K)* | **57.9** code / **67.9** math / **59.9** `kb32` | **232.6** *(code)* / **266.4** *(needle)* / **183.9** *(`c=4`)* |
| **Gemma 4 31B Heretic** (`3.0 bpw`) | 12.65 GiB | RTX 5060 Ti 16 GB (`sm_120` CUDA) | **1,213.9** *(2K)* / **958.7** *(14K)* | **29.7** code / **30.0** math | **100.0** *(math)* / **89.3** *(code)* / **80.1** *(prose)* |
| **LFM3-1.7B** (4.5 bpw) | 1.22 GiB | M1 Max 64 GB Metal (`plain8`) | **292.6** *(1K)* / **243.1** *(16K)* | **125.5 tok/s** *(107.2 at 16K)* | — |
| **Qwen3.5-2B** (4.5 bpw) | 1.60 GiB | M1 Max Metal / Snap X Plus (16 GB) / Strix Point | **909.6** *(X Plus 12.8K, Tri-Engine)* / **483.8** *(gfx1150)* | **112.9** *(M1 Max)* / **70.2** *(X Plus)* / **48.2** *(gfx1150)* | — |
| **NemoChonk Nano 95B** (1.90 bpw) | 30.80 GiB | Strix Halo 128 GB (`gfx1151` HIP) / 2× Snap X `TP=2` (`128K`) | **768.9** *(Halo 21K)* / **369.5** *(2× Snap 16K)* | **35.7** *(Halo `c=1`; 55.5 `c=8`)* | **41.2–44.8** *(2× Snap `Q2_32` draft)* / **48.7** *(all-`Q2_32`)* |
| **Qwen4 35B A3B** (GSQ-RCO `IQ3_XXS`) | 52.62 GiB *(incl. 40 GB BF16 ngram)* | 2× Snap X `PP=2` / 1× Snap X (`ATT_FRONT` + `SPLIT_E=96`) | **851.7** *(2× 8K)* / **446.3** *(1× 4K `MTP=0`)* | **23.6** *(1-box FITQ2 4.0, pre-rename)* | **53.4** *(2× 1K)* / **60.9** *(2× 2-slot)* / **50.0** *(1× tool)* |
| **Inkling 2 Mini 26B** (3.5 bpw) | 9.93 GiB | 1–2× Snap X / M1 Max (`MetalInkGraph`) | **264.4** *(2× `TP=2` 4K)* / **252.7** *(16K)* | **30.43** *(1× Snap `mixed`)* / **28.3** *(M1 Max)* | **38.18** *(math)* / **31.48** *(code)* |
| **MiniCPM5-15B-A2.5B** (`Q4_K_M`) | 8.49 GiB | 1× Snap X 32 GB *(Tri-Engine + NPU + Split-RaBitQ)* | **622.2** *(1K)* / **303.1** *(16K)* / **191.6** *(32K)* | **64.8** *(1K)* / **48.1** *(16K)* / **37.3** *(32K)* | **93.0** *(math)* / **72.4** *(tool)* / **57.6** *(code)* |
| **Qwen3.8 27B Heretic** (2.5 bpw) | 9.61 GiB | Strix Point 64 GB (`gfx1150` HIP + WMMA + Split-RaBitQ) | **43.7** *(2.2K)* / **41.6** *(5.8K)* | **6.39 tok/s** *(4.2× vs v1)* | — |

</details>

---

## Same FITQ2 model across platforms

![Horizontal bar chart comparing Qwen3.5-2B 4.5 bpw decode across Apple Silicon, Snapdragon X and Strix Point: 112.9 tok/s on M1 Max Metal, 70.2 on Snapdragon X Plus, 68.2 on Snapdragon X with Split-RaBitQ, 56.3 on Snapdragon X exact plain6, 48.2 on Strix Point HIP w3, 33.8 on Strix Point AVX-512 plain6 v2, 32.4 on M4 mini Metal packed, and 7.2 on Strix Point HIP v1 baseline.](./docs/abliter8/qwen35_ladder.png)

<details>
<summary><strong>Exact test conditions & report links</strong></summary>

All eight runs execute the exact same `1.60 GiB` Qwen3.5-2B FITQ2 4.5 bpw `.torc` file with greedy decoding (`temperature=0`, `MTP=0`).

- **M1 Max 64 GB Metal (`plain8`, 1K):** `112.9 tok/s` ([CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md))
- **Snapdragon X Plus 16 GB (`plain6` + Split-RaBitQ, short):** `70.2 tok/s` ([CR-648](./docs/c-completion_reports/CR-648-misfit-snapdragon-x-plus-surface-pro-11-bringup-and-tri-engine.md))
- **Snapdragon X 32 GB (`plain6` + Split-RaBitQ, 640/640 audit, 0 misses):** `68.2 tok/s` ([CR-646](./docs/c-completion_reports/CR-646-misfit-snapdragon-split-rabitq-inkling-attn-and-decode.md))
- **Snapdragon X 32 GB (`plain6`, 0-bit exact):** `56.3 tok/s` ([CR-646](./docs/c-completion_reports/CR-646-misfit-snapdragon-split-rabitq-inkling-attn-and-decode.md))
- **Strix Point 64 GB HIP w3 (`16×2` + GPU Split-RaBitQ, short):** `48.2 tok/s` vs `7.2 tok/s` prior `HipQwenGraph` v1 ([CR-655](./docs/c-completion_reports/CR-655-misfit-strix-point-gfx1150-decode-optimization.md))
- **Strix Point 64 GB AVX-512 `plain6` v2 (`5.8K`):** `33.8 tok/s` ([CR-655](./docs/c-completion_reports/CR-655-misfit-strix-point-gfx1150-decode-optimization.md))
- **M4 mini 16 GB Metal packed + Split-RaBitQ (`1K`):** `32.4 tok/s` (`28.5` expanded at `172.0` prompt tok/s, [CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md))

</details>

---

## Dense Gemma 4 on a 16 GB RTX 5060 Ti

The **Gemma 4 12B `FITQ2 4.5 bpw`** pack (`7.44 GiB`) pairs **4,659 tok/s** (2K) / **3,685 tok/s** (16K) prefill and **232.6 tok/s** code (**266.4** needle) decode with **`38/40` (95.0%)** implied IP-615 quality and lower KL divergence from BF16 than both tested `Q4_K_M` GGUFs on raw WikiText-2 and chat — and **2× lower** than Unsloth `Q5_K_M` on raw WikiText-2.

![Grouped bar chart comparing plain and assistant-drafted decode for Gemma 4 12B 4.5 bpw and Gemma 4 31B 3.0 bpw on a 16 GB RTX 5060 Ti: 12B needle 2K 61.0 to 266.4 tok/s, 12B code 57.9 to 232.6, 12B math 67.9 to 138.3, 31B math 30.0 to 100.0, 31B code 29.7 to 89.3, and 31B prose 29.7 to 80.1.](./docs/abliter8/gemma4_rtx5060ti.png)

![Grouped bar chart comparing mean KL divergence from BF16 (lower is better) for Gemma 4 12B 4.5 bpw against Unsloth Q5_K_M, Unsloth Q4_K_M, and Bartowski Q4_K_M on raw WikiText-2 10x512 and held-out 4-domain chat 4x512.](./docs/abliter8/gemma4_12b_kld.png)

![Task scorecard for Gemma 4 31B 3.0 bpw on RTX 5060 Ti scoring 33 out of 40: MMLU-Pro STEM 9/10, LiveCodeBench v6 8/10, MATH-500 8/10, and IFEval and tools 8/10.](./docs/abliter8/gemma4_31b_tasks.png)

<details>
<summary><strong>CUDA runtime details, KLD vs GGUF table & caveats</strong></summary>

- **12B `4.5 bpw` (`7.44 GiB`, `n7_v65536`, `ctx=16K`):** `4,658.7` (2K) / `4,467.9` (4K) / `3,685.4` (16K, `+309` vs Basalt) tok/s prefill; `232.6` code / `266.4` needle / `138.3` math decode (`12,555 MiB` VRAM); `kb32` block-32 `Q8_0` KV default (`-71%` Q8 KLD penalty); multi-slot continuous batching **`180.8–183.9 tok/s` agg** (`c=4`, `14.8×` faster TTFT than queued 1-slot); sampling fix lifts implied IP-615 score to **`38/40 (95.0%)`** ([CR-656](./docs/c-completion_reports/CR-656-nvidia-rtx5060ti-phase2-prefill-speculative-45bpw.md), [CR-657](./docs/c-completion_reports/CR-657-nvidia-rtx5060ti-kb32-kv-sampling-multislot.md)).
- **31B `3.0 bpw` (`12.65 GiB`, SWA ring buffer, `Q4_0` assistant, `ctx=8K`):** `15,731 MiB` VRAM, `10.7×` smaller SWA KV, **4/4** plain needle recall to `16K` (`1,213.9 → 958.7` pp) and **3/3** drafted recall to `12K` (`123.8 → 105.1` tg). IP-615 sustained **`89.5 tok/s` HTTP** (`64.6%` draft acceptance, `5.52 tok/round`, `4/4` tool calls passing; `5` greedy loops hit the `4,096`-token cap) ([CR-658](./docs/c-completion_reports/CR-658-nvidia-rtx5060ti-gemma4-31b-swa-ring-assistant.md)).

Teacher-forced KLD vs BF16 (`misfit-kld` and `llama-perplexity` audited for identical formula and BOS handling; drafting and Split-RaBitQ disabled):

| Model / Engine | File size | WT2 `10×512` KLD / top-1 | WT2 `1×2048` KLD / top-1 | Chat 4-dom `4×512` KLD / top-1 |
| --- | ---: | ---: | ---: | ---: |
| **MISFIT `4.5 bpw` (`fp16` KV)** | 7.44 GiB | **`0.2659`** / **`81.10%`** | **`0.3971`** / **`76.44%`** | `0.2510` / `88.63%` |
| **MISFIT `4.5 bpw` (`kb32` KV, default)** | 7.44 GiB | **`0.3088`** / **`79.02%`** | — | `0.2734` / `87.65%` *(lowest chat PPL `22.39`, max KLD `11.28`)* |
| **MISFIT `4.5 bpw` (`q8h` KV, legacy)** | 7.44 GiB | `0.4135` / `76.04%` | `0.4640` / `75.07%` | `0.2702` / `88.53%` |
| Unsloth `Q5_K_M` (`llama.cpp`)\* | 7.83 GiB | `0.5606` / `76.04%` | `1.2233` / `61.19%` | **`0.1548`** / **`91.37%`** |
| Unsloth `Q4_K_M` (`llama.cpp`) | 6.63 GiB | `0.6124` / `72.00%` | `0.8025` / `67.55%` | `0.2890` / `86.96%` |
| Bartowski `Q4_K_M` (`llama.cpp`) | 7.13 GiB | `0.6551` / `71.41%` | `0.7830` / `69.70%` | `0.3549` / `87.55%` |
| MISFIT `3.5 bpw` (`q8h` KV) | 6.2 GiB | `0.9302` / `63.41%` | — | `0.7705` / `75.10%` |
| MISFIT `2.5 bpw` (`q8h` KV) | 5.0 GiB | `1.4059` / `54.35%` | — | `1.2990` / `66.96%` |

\* *Caveats:* Only `4.5 bpw` (`7.44 GiB`, between Bartowski `Q4_K_M` and Unsloth `Q5_K_M` in size) beats the `Q4_K_M`–`Q5_K_M` GGUFs; Unsloth `Q5_K_M` (`7.83 GiB`, `0.39 GiB` larger) won on the chat 4-domain corpus, while its raw WikiText-2 result was flagged as anomalous even with FlashAttention disabled.

</details>

---

## File size vs fidelity

![FITQ2 4.5 bpw (1.60 GiB, 0.0089 KLD) achieves 8x lower divergence than Q4_0 (1.03 GiB, 0.0723 KLD).](./docs/abliter8/qwen35_fidelity.png)

<details>
<summary><strong>Controlled 5-format study (Qwen3.5-2B)</strong></summary>

Identical base weights, prompts, and 128-token evaluation window (`MTP=0`, [CR-647](./docs/c-completion_reports/CR-647-misfit-apple-silicon-metal-graph-lfm3-and-catalogue.md), decode refreshed in [CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md)). Lower Kullback–Leibler divergence (KLD) means token probabilities stayed closer to BF16:

| Format | `.torc` size | Mean BF16 KLD | M1 Max decode (`CR-647` → `CR-652`) |
| --- | ---: | ---: | ---: |
| `Q8_0` | 1.88 GiB | `0.0014` | 33.3 / 17.2–19.6 tok/s (CPU) |
| **FITQ2 4.5 bpw** | **1.60 GiB** | **`0.0089`** | **58.0–61.2** → **109.7–112.9 tok/s** (Metal `plain8`) |
| **FITQ2 3.5 bpw** | **1.44 GiB** | **`0.0301`** | **58.3** → **110.0 tok/s** (Metal `plain8`) |
| `Q4_0` | 1.03 GiB | `0.0723` | 43.9 / 56.1–56.5 tok/s (CPU) |
| FITQ2 2.5 bpw | 1.28 GiB | `0.1181` | **59.1** → **109.1 tok/s** (Metal `plain8`) |

</details>

---

## NemoChonk Nano 95B across platforms & Strix Halo scaling

![Grouped bar chart comparing NemoChonk Nano 95B 1.90 bpw decode across 2x Snapdragon X TP=2, Strix Halo, 3x Snapdragon X PP=3, M1 Max and Strix Point.](./docs/abliter8/nano95b_ladder.png)

![37 of 40 correct on Strix Halo HIP: 10/10 on Maths, 10/10 on STEM, 10/10 on IFEval Tool, and 7/10 on LiveCodeBench v6.](./docs/abliter8/halo_tasks.png)

![Aggregate decode on Strix Halo scales from 35.7 tokens/s at 1 slot to 42.9 at 4 slots (spin=0, 86 W) and 55.5 tokens/s at 8 slots with zero swap.](./docs/abliter8/halo_concurrency.png)

<details>
<summary><strong>NemoChonk Nano 95B & Strix Halo methodology notes</strong></summary>

- **2× Snapdragon X `TP=2` (`128K` ctx, [CR-656](./docs/c-completion_reports/CR-656-misfit-snapdragon-nemochonk-tp2-q232-and-hillclimb.md)):** `Q4_K`/`Q3_K` trunk + lossless `Q2_32` MTP draft + `NPU_HOT_MB=680` hits **369.5** (16K) / **365.5** (28K) prompt (**+33% vs CR-631**) and **41.2** math / **44.8** code / **39.7** JSON / **31.3** prose (`MTP=3`, `100%` recall, `0` swap). The experimental all-`Q2_32` trunk reaches **375.1** / **48.7** math (code plain `34.9`), with documented formatting degradation from the 2-bit trunk, so `Q2_32` stays opt-in for the trunk and default for the lossless `blk.40` draft.
- **Strix Halo (`gfx1151`, [CR-644](./docs/c-completion_reports/CR-644-misfit-strix-halo-fitq2-optimisation-and-validation.md)):** Pinned 1.90 bpw `.torc` (`30.80 GiB`, full 262K vocabulary, greedy, zero drafting) scored **37/40 (92.5%)** on `16K 4×10`, passed dual-needle recall at **110.6K tokens**, and completed a **30-minute mixed soak** (`240` requests, `0` errors, `0` swap). `MISFIT_SPIN_US=0` with `threads=8` at 4 slots cut CPU burn by **89.6%** and socket power by **23.2 W** (`86.2 W` vs `109.4 W`) for a `1.4%` throughput trade-off.

</details>

---

## Run locally

Use Rust `1.101.0` or newer (prefix commands with `+1.101.0` if your default toolchain is older; required for `stdarch_neon_dotprod` on ARM64) and the [build requirements for your platform](./GUIDE.md#what-you-need).

```sh
git clone https://github.com/abliter8-ai/misfit.git
cd misfit
cargo build --locked --release --workspace
./target/release/misfit-server --archs
./target/release/misfit plan model.gguf
./target/release/misfit convert-gguf model.gguf model.torc
./target/release/misfit check model.torc --against model.gguf
MISFIT_STATUS=1 ./target/release/misfit-server model.torc 8080 auto 4096
```

With the server running, open [the local status page](http://localhost:8080/) or check readiness:

```sh
curl -fsS http://localhost:8080/health
```

<details>
<summary><strong>Platform build flags, client options & SNAP-GGUF check history</strong></summary>

- **NVIDIA CUDA (`sm_120`):** add `--features torc-model/cuda` to `cargo build` (default `kb32` KV, `cublasLt` IMMA prefill, Tensor Core FA-2, optional `MISFIT_CUDA_RABITQ=1` and `MISFIT_SLOTS=N`).
- **Apple Silicon Metal:** add `--features torc-model/metal` to `cargo build` and set `MISFIT_FITQ2_BACKEND=metal` (optional `MISFIT_LM_HEAD_RABITQ=1`; see [docs/APPLE-SILICON-SPLIT-RABITQ.md](./docs/APPLE-SILICON-SPLIT-RABITQ.md)).
- **AMD ROCm HIP (`gfx1151` / `gfx1150`):** add `--features torc-model/hip` (set `MISFIT_HIP_ARCH=gfx1150` on Strix Point).
- **Snapdragon X Linux (Oryon + Hexagon NPU + USB4 RDMA):** set up the OS, FastRPC group, and USB4 RDMA drivers using **[abliter8-ai/snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux)** and **[abliter8-ai/thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs)**, then build with `RUSTFLAGS="-C target-cpu=oryon-1"`.
- **Clients & APIs:** OpenAI Chat Completions, Responses, or Anthropic Messages (with `min_p` and optional server-side defaults via `MISFIT_TEMPERATURE`, `MISFIT_TOP_P`, `MISFIT_TOP_K`, `MISFIT_MIN_P`, `MISFIT_PRESENCE_PENALTY`, `MISFIT_FREQUENCY_PENALTY`, and `MISFIT_MODEL_NAME`). See the [user guide](./GUIDE.md), [Auto-tune](./AUTOTUNE.md), and [SWITCHES.md](./SWITCHES.md).
- **SNAP-GGUF file checks (28 Dec 2026, [`64807e4`](https://github.com/abliter8-ai/misfit/commit/64807e486e73f521b4668da81907d04095f1ebb2)):** NemoChonk Nano 1.90 bpw, Inkling 2 Mini 3.5 bpw, and Qwen3.8 27B Heretic (2.5 & 3.5 bpw) passed `misfit plan` on first check. Dense Gemma 4 12B (2.5 / 3.5 / 4.5 bpw) and 31B (3.0 bpw) were originally rejected and now load, import (`exl3_fitq` + `mul1` trellis embeddings), and serve on CPU ([CR-652](./docs/c-completion_reports/CR-652-gemma4-dense-graph-and-fitq2-importer.md)) and CUDA `sm_120` ([CR-653–658](./docs/c-completion_reports/CR-658-nvidia-rtx5060ti-gemma4-31b-swa-ring-assistant.md)). Metal/HIP acceleration for dense Gemma 4 and BASALT pack support remain pending.

</details>

## Moving from ToRc

Existing `.torc` files, saved profiles, `torc*` commands, `TORC_*` settings and `/torc/` routes remain usable. New installs use `misfit`, `misfit-server`, `misfit-run` and `MISFIT_*`. Desktop engine updates are disabled. Keep your previous installation until you have tested the replacement. See [migration and rollback](./docs/migration.md).

## Related repositories & development

- **Companion hardware repos:** [abliter8-ai/snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux) (Snapdragon X1 Linux install kit, FastRPC & Purwa fixes) · [abliter8-ai/thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs) (native USB4 RDMA driver fork)
- **Docs & specs:** [Build, test and contribute](./CONTRIBUTING.md) · [Runtime switches](./SWITCHES.md) · [File format](./FORMAT.md) · [Two machines](./TWO-BOX.md) · [Expert cache](./EXPERT-CACHE.md) · [Vision](./VISION.md) · [Apple Silicon Split-RaBitQ](./docs/APPLE-SILICON-SPLIT-RABITQ.md)
- **Evidence, harnesses & history:** [Completion reports](./docs/c-completion_reports/README.md) · [Hexagon `HTP0`-only Split-RaBitQ harness](./tools/hexagon_htp0_rabitq/README.md) · [Snapdragon cluster architecture](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) · [Deployment examples](./deploy/snapdragon-cluster/README.md) · [Original ToRc README](https://github.com/Rendeverance/ToRc/blob/2fd4641a9eebc7d220362d248dda99dd83abcc96/README.md) · [Historical results](./RESULTS.md) · [History](./CHANGELOG.md)

```sh
cargo test --locked --release --workspace
cargo test --locked --release --manifest-path desktop/Cargo.toml
```

## Credits and licences

Thanks to Rendeverance and the ToRc contributors, to Cheblan (`fastasfuck` / FAF), who originated and named the Subspace-Deflated Split-RaBitQ architecture (`docs/SPLIT_RABITQ.md`) and the MTP smart vocab-filter draft-head concept that inspired MISFIT's independent MIT/Apache-2.0 implementations built on the RaBitQ (arXiv:2405.12497) and Extended RaBitQ (arXiv:2409.09913) papers (with zero AGPL code reused), to `ggml-org/llama.cpp` (MIT) for dense Gemma 4 graph/KLD references, to `turboderp-org/exllamav3` (MIT) for the `mul1` trellis embedding decoder port, and to Infernix (Apache-2.0) and Basalt (MIT) for INT8 Tensor Core FlashAttention-2 tiling references. See [MIT](./LICENSE-MIT), [Apache 2.0](./LICENSE-APACHE), [NOTICE](./NOTICE), [third-party notices](./THIRD-PARTY-NOTICES.md) and the [USB4 component notes](./vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md). Model weights and bundled components retain their own terms.
