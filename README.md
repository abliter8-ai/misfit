**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![MISFIT. It wasn’t supposed to fit. More intelligence. Less silicon.](./docs/abliter8/hero.png)

# MISFIT

**It wasn’t supposed to fit.** MISFIT is a local Rust inference engine built to run compressed **FITQ2** large language models on everyday hardware — from 16 GB Apple Silicon minis, 16 GB RTX 5060 Ti GPUs, and 32 GB Snapdragon X Linux boxes to 64 GB Strix Point and 128 GB Strix Halo systems.

Start with a GGUF or FITQ2 safetensors checkpoint, check whether this build recognises it, convert it once to `.torc`, and serve it over OpenAI Chat Completions, OpenAI Responses, or Anthropic Messages APIs.

MISFIT grew from the abliter8 Snapdragon Linux fork of **[Rendeverance/ToRc](https://github.com/Rendeverance/ToRc/tree/2fd4641a9eebc7d220362d248dda99dd83abcc96)** (with `min_p`, server-side sampling defaults, `MISFIT_MODEL_NAME`, and per-slot status metrics ported from `ToRc v0.1.19`). For Snapdragon X Linux OS setup, Hexagon NPU FastRPC permissions, and dual-rail USB4 RDMA networking, pair MISFIT with **[abliter8-ai/snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux)** and **[abliter8-ai/thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs)**.

---

## How MISFIT works

MISFIT keeps weights compressed in memory and picks the fastest exact path for each machine — routing full models or prompt batches to CUDA, Metal, ROCm HIP, or Hexagon NPU tiers while keeping single-token generation where memory bandwidth and latency win.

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

### Four ideas behind the speed

- **FITQ2 compression (1.9–4.5 bits per weight):** Non-uniform codebook quantisation with 128-element Hadamard rotations keeps token probabilities much closer to BF16 than ordinary 4-bit formats, letting a 95B Mixture-of-Experts model fit in ~30.8 GiB and dense Gemma 4 31B fit 100% in 16 GiB VRAM.
- **Lossless load-time expansion (`plain6` / `plain8`) & `Q2_32`:** On machines with spare RAM, MISFIT unpacks FITQ2 tiles once at startup into bit-identical 6-bit (`plain6`) or 8-bit (`plain8`) SIMD-friendly layouts (AVX-512 VNNI, NEON, Metal, HIP). For Mixture-of-Experts on Snapdragon X, zero-overhead `Q2_K` (`336 B/quad`) and `Q2_32` (32-weight groups, 6-bit scales/mins, `0-ULP` `SDOT`==`SMMLA`) cut memory footprint and speed up prefill and drafting.
- **Split-RaBitQ vocabulary screening (opt-in):** Large vocabularies (200K–262K tokens) can take 20–30% of every generated token. Inspired by Cheblan's **Subspace-Deflated Split-RaBitQ** architecture in `fastasfuck` (FAF, `docs/SPLIT_RABITQ.md`) and implemented independently under MIT/Apache-2.0 on top of the RaBitQ and Extended RaBitQ papers across CPU (NEON + AVX-512 `VPOPCNTDQ`), Metal, HIP Wave32, and CUDA `sm_120`, `MISFIT_LM_HEAD_RABITQ=1` skips >99% of vocabulary rows, rescores survivors exactly, and falls back to the full head automatically on overflow.
- **Hybrid, speculative & multi-box execution:** Full-GPU CUDA Graphs with assistant drafting on `sm_120`, single-command-buffer Metal graphs (`MetalQwenGraph` and `MetalInkGraph`) on Apple Silicon, `HipQwenGraph` + 8-wave `iu8` WMMA prefill + `MISFIT_HIP_MIN_M` hybrid dispatch on AMD Radeon iGPUs, and Hexagon NPU + dual-rail USB4 RDMA `TP=2`/`PP=3` via [thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs) on Snapdragon X Linux.

---

## Choose a model and machine

| | Hardware | Model and evidence |
| :---: | --- | --- |
| | **NVIDIA RTX 5060 Ti, 16 GB** (`sm_120`, CUDA 13.3, `--features cuda`) | **Dense Gemma 4 12B & 31B, 100% GPU-resident** ([CR-653](./docs/c-completion_reports/CR-653-cuda-sm120-fitq2-backend.md), [CR-654](./docs/c-completion_reports/CR-654-nvidia-rtx5060ti-full-gpu-runtime.md), [CR-656](./docs/c-completion_reports/CR-656-nvidia-rtx5060ti-phase2-prefill-speculative-45bpw.md), [CR-657](./docs/c-completion_reports/CR-657-nvidia-rtx5060ti-kb32-kv-sampling-multislot.md), [CR-658](./docs/c-completion_reports/CR-658-nvidia-rtx5060ti-gemma4-31b-swa-ring-assistant.md)). Default `kb32` block-32 `Q8_0` KV (`-71%` Q8 KLD penalty), `cublasLt` INT8 IMMA prefill, INT8 Tensor Core FA-2, captured CUDA Graphs, GPU-resident assistant drafter, and multi-slot batching (`MISFIT_SLOTS=N`). **Gemma 4 12B 2.5 bpw:** **4,777.1** (4K) / **3,924.6** (16K) tok/s prefill. **Gemma 4 12B 4.5 bpw (`n7_v65536`):** **232.6** code / **266.4** needle / **138.3** math decode; **180.8–183.9** agg (`c=4`, `14.8×` lower TTFT); `38/40` implied with sampling fix. **Gemma 4 31B 3.0 bpw (`12.65 GiB`, SWA ring buffer, `Q4_0` assistant):** **100.0** math / **89.3** code / **80.1** prose (**89.8** mean, `15.7 GiB` VRAM, `8K` ctx); **4/4** plain needle recall to `16K` and **3/3** drafted to `12K`; **33/40 (82.5%)** on IP-615 (`4/4` tool calls). |
| <img src="https://artifacts.abliter8.ai/a8-github/strixhalo.PNG" width="84" alt="AMD Strix Halo" /> | **Strix Halo, 128 GB** (Radeon 8060S `gfx1151`, ROCm HIP) | **NemoChonk Nano 95B A7B · FITQ2 1.90 bpw** ([CR-644](./docs/c-completion_reports/CR-644-misfit-strix-halo-fitq2-optimisation-and-validation.md), qualified). Full `--features hip` build, `448–455` Wave32 kernels with 0 spills. Cold prompt: **737.1** (8K) / **768.9** (21K) / **721.3** (110.6K) tok/s; warm cached TTFT **842.6 ms**. Greedy decode: **35.7 tok/s** (`c=1`), **42.9–43.5 agg** (`c=4`), **55.5 agg** (`c=8`). `16K 4×10` quality **37/40 (92.5%)**, dual-needle recall PASS at `110.6K`, 0-error 30-minute soak (0 swap). |
| <img src="https://artifacts.abliter8.ai/a8-github/strixpoint.PNG" width="84" alt="AMD Strix Point" /> | **Strix Point, 64 GB** (Radeon 890M `gfx1150`, ROCm HIP) | **Coalesced `16×2` GEMV, GPU Split-RaBitQ & 8-wave `iu8` WMMA** ([CR-646](./docs/c-completion_reports/CR-646-misfit-strix-point-gfx1150-qualification.md), [CR-655](./docs/c-completion_reports/CR-655-misfit-strix-point-gfx1150-decode-optimization.md); `70.6 GB/s` M=1 GEMV, AVX-512 `VPOPCNTDQ` Split-RaBitQ & lossless `plain6` v2). **Qwen3.5-2B 4.5 bpw:** **483.8** (2.2K) / **459.5** (5.8K) WMMA prompt; **48.24** short / **43.76** (5.8K) decode (`6.7×` over v1 `7.20`); 25.5K Hermes warm reuse **1.30 s**; 30-min soak **500/500** (`0` swap). **Qwen3.8 27B 2.5 bpw:** **43.69** (2.2K) / **41.56** (5.8K) WMMA prompt; **6.39** decode (`4.2×` over v1 `1.51`). **Inkling 2 Mini 3.5 bpw (`plain6` v2 hybrid):** **62.8** prompt / **7.98** decode (`+43–59%` vs `plain8`). **Nano 95B 1.90 bpw:** **229.2** prompt / **12.4** plain decode (**14.2** suffix-drafted, CPU/hybrid; exceeds 28.7 GiB GTT ceiling). |
| <img src="https://artifacts.abliter8.ai/a8-github/max.PNG" width="84" alt="Apple Silicon" /> | **Apple Silicon** (M1 Max 64 GB & M4 mini 16 GB, Metal) | **GPU argmax, Flash-Decoding, Native Metal Split-RaBitQ & `MetalInkGraph`** ([CR-646](./docs/c-completion_reports/CR-646-misfit-apple-silicon-fitq2-qwen35-and-stock-torc.md), [CR-647](./docs/c-completion_reports/CR-647-misfit-apple-silicon-metal-graph-lfm3-and-catalogue.md), [CR-652](./docs/c-completion_reports/CR-652-misfit-apple-silicon-speed-records-rabitq-mtp-and-catalogue.md), [docs](./docs/APPLE-SILICON-SPLIT-RABITQ.md)). **Qwen3.5-2B 4.5 bpw:** **368.5** (4K) / **308.7** (16K) prompt and **112.9** (1K) / **109.9** (4K) / **84.9** (16K, `95.2` pk) decode on M1 Max Metal (`plain8`, `262/262` Split-RaBitQ audit, `0` misses); **172.0** (1K) / **124.3** (16K) prompt and **28.5** (exp) / **32.4** (pk) decode on M4 mini. **LFM3-1.7B 4.5 bpw:** **125.5** (`107.2` at 16K) M1 Max / **29.7** pk M4 mini. **Inkling 2 Mini 3.5 bpw (`MetalInkGraph`):** **38.7 / 28.3** short (**24.2** `alice`, `5.75×` speedup). **Nano 95B 1.90 bpw (M1 Max):** **15.6 tok/s** Metal packed (`31.2 GiB` RSS). Dense Gemma 4 12B runs on CPU ([CR-652](./docs/c-completion_reports/CR-652-gemma4-dense-graph-and-fitq2-importer.md)); Metal graph pending. |
| <img src="https://artifacts.abliter8.ai/a8-github/snap.PNG" width="84" alt="Snapdragon X" /> | **1 × Snapdragon X, 32 GB** (Oryon + Hexagon NPU, [snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux)) | **Single-box Qwen4, Inkling 2 Wave 2, MiniCPM5 & Split-RaBitQ** ([CR-646](./docs/c-completion_reports/CR-646-misfit-snapdragon-split-rabitq-inkling-attn-and-decode.md), [CR-650](./docs/c-completion_reports/CR-650-misfit-snapdragon-minicpm5-npu-rabitq-dspark.md), [CR-651–654](./docs/c-completion_reports/CR-654-misfit-snapdragon-qwen4-fused-att-front-and-split-overlap.md), [CR-655](./docs/c-completion_reports/CR-655-misfit-snapdragon-inkling2-q2k-mixed-and-q3k-hillclimb.md); 82 ARM64 symbols, 0 spills). **Qwen4-35B-A3B GSQ-RCO `IQ3_XXS` (`att_front` + `SPLIT_E=96` + `SmartDraftHead`):** **413.6** (4K) / **416.2** (8K) / **376.9** (16K) / **331.3** (32K) prompt (`446.3` 4K / `335.6` 32K `MTP=0`); **42.2** code / **45.8** math / **50.0** tool / **33.9–38.0** `1K–32K` decode (`2,948/2,948` Split-RaBitQ audit, `0` misses, `5/5` recall `1K–32K`). **MiniCPM5-15B-A2.5B `Q4_K_M` (Tri-Engine):** **622.2** (1K) / **303.1** (16K) / **191.6** (32K) prompt; **64.8** (1K) / **37.3** (32K) plain; **92.95** math / **72.36** tool / **57.64** code (`DSpark`); `2×32K` 0 swap. **Inkling 2 Mini 3.5 bpw (`mixed` `Q2/Q3/Q4`):** **30.43** (1K) / **29.82** (4K) / **27.97** (16K) plain @ `13.87 GiB`; **38.18** math / **31.48** code (`DFlash2 K=3`). **Qwen3.5-2B 4.5 bpw:** **56.32** exact `plain6` / **68.18** Split-RaBitQ. |
| <img src="https://artifacts.abliter8.ai/a8-github/snap.PNG" width="84" alt="Snapdragon X Plus Surface Pro 11" /> | **Snapdragon X Plus, 16 GB** (Surface Pro 11 `X1P-64-100`, Oryon 10c + Hexagon v73 + Adreno X1-85, [setup](./deploy/snapdragon-cluster/surface-pro11-x1p64100/README.md)) | **Tri-engine Linux bring-up** ([CR-648](./docs/c-completion_reports/CR-648-misfit-snapdragon-x-plus-surface-pro-11-bringup-and-tri-engine.md), `scmi_memlat` LPDDR5X-8448 fix, Queue-Monitor `DSPQUEUE_QUEUE_MONITOR=2` Hexagon NPU, 82 symbols, 0 spills). **Qwen3.5-2B 4.5 bpw:** **909.6 tok/s** 12.8K prefill (CPU + NPU + Adreno X1-85, +92% over CPU-only) / **70.2 tok/s** short decode (`plain6` + Split-RaBitQ, 0 swap). **Inkling 2 Mini 3.5 bpw (16 GB):** **131.9 tok/s** 5.1K prefill / **21.5 tok/s** plain (**22.3** drafted) lossless native packed FITQ2. |
| <img src="https://artifacts.abliter8.ai/a8-github/snap.PNG" width="84" alt="Snapdragon X Cluster" /> | **2–3 × Snapdragon X, 32 GB each** ([thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs) USB4 RDMA) | **2× `TP=2` NemoChonk-Nano 95B 1.90 bpw (`128K` ctx, [CR-656](./docs/c-completion_reports/CR-656-misfit-snapdragon-nemochonk-tp2-q232-and-hillclimb.md)):** `Q4_K`/`Q3_K` trunk + lossless `Q2_32` MTP draft + `NPU_HOT_MB=680`: **369.5** (16K) / **365.5** (28K) prompt (**+33% vs CR-631**); **41.2** math / **44.8** code / **39.7** JSON / **31.3** prose (`MTP=3`, `100%` recall, `0` swap); experimental all-`Q2_32` trunk **375.1** / **48.7** math. **2× `PP=2` Qwen4-35B-A3B GSQ-RCO `IQ3_XXS` (`40K` ctx, [CR-649](./docs/c-completion_reports/CR-649-misfit-snapdragon-qwen4-35b-gsq-rdma-rabitq.md)):** **851.7** (8K) / **831.5** (16K) / **698.9** (32K) prompt; **53.4** (1K) / **48.0** (16K) / **34.2** (32K) `pipespec`; **60.9** 2-slot (`3,344/3,344` audit, `0` misses). **2× `TP=2` Inkling 2 Mini 3.5 bpw (`mixed`, [CR-655](./docs/c-completion_reports/CR-655-misfit-snapdragon-inkling2-q2k-mixed-and-q3k-hillclimb.md)):** **264.4 / 18.06** (4K), **252.7 / 16.91** (16K, `8.38 GiB`/box); `4×16K` 2-replica **225.1 / 238.4 s** (`4/4` recall). **3× `PP=3` Nano 95B** (pre-rename): 617.3–621.4 prompt at 46K, 599.5 at 124K, 38/40 quality. |

The 3× `PP=3` Nano 95B row comes from the [pre-rename engine](https://github.com/abliter8-ai/misfit/commit/3ce57ce9a27f2897e975e16877500aad5fe760c8). All CUDA `sm_120`, Strix Halo, Strix Point, Apple Silicon Metal, 2× `TP=2` NemoChonk `Q2_32`, Qwen4 single-box / `PP=2`, MiniCPM5, Inkling 2, and Qwen3.5 Snapdragon rows are post-rename MISFIT commits. Prompt processing and reply generation are separate measurements; plain greedy decoding and speculative/drafted decoding are reported separately.

---

## Benchmark highlights

### Latest verified speed records across model families

| Model | `.torc` size | Strongest tested host | Prompt tok/s | Plain decode | Drafted / speculative |
| --- | ---: | --- | ---: | ---: | ---: |
| **Gemma 4 12B** (`2.5` / `4.5 bpw`) | 4.90 / 7.44 GiB | RTX 5060 Ti 16 GB (`sm_120` CUDA) | **4,777.1** *(2.5 bpw, 4K)* / **3,924.6** *(16K)* | **59.9–67.9** *(4.5 bpw)* / **183.9** *(`c=4`)* | **232.6** *(code)* / **266.4** *(needle)* |
| **Gemma 4 31B Heretic** (`3.0 bpw`) | 12.65 GiB | RTX 5060 Ti 16 GB (`sm_120` CUDA) | **1,213.9** *(2K)* / **958.7** *(14K)* | **29.7–31.5** | **100.0** *(math)* / **89.3** *(code)* / **80.1** *(prose)* |
| **LFM3-1.7B** (4.5 bpw) | 1.22 GiB | M1 Max 64 GB Metal (`plain8`) | **292.6** *(1K)* / **243.1** *(16K)* | **125.5 tok/s** *(107.2 at 16K)* | — |
| **Qwen3.5-2B** (4.5 bpw) | 1.60 GiB | M1 Max Metal / Snapdragon X Plus (16 GB) / RTX 5060 Ti / Strix Point | **909.6** *(X Plus 12.8K, Tri-Engine)* / **483.8** *(gfx1150)* | **112.9** *(M1 Max)* / **70.2** *(X Plus)* / **48.2** *(gfx1150)* | — |
| **NemoChonk Nano 95B** (1.90 bpw) | 30.80 GiB | Strix Halo 128 GB (`gfx1151` HIP) / 2× Snapdragon X `TP=2` (`128K`) | **768.9** *(Halo 21K)* / **369.5** *(2× Snap 16K)* | **35.7** *(Halo `c=1`; 55.5 `c=8`)* / **44.6 agg** *(2× Snap `c=4`)* | **41.2–44.8** *(2× Snap `Q2_32` draft)* / **48.7** *(all-`Q2_32`)* |
| **Qwen4 35B A3B** (GSQ-RCO `IQ3_XXS`) | 52.62 GiB *(incl. 40 GB BF16 ngram)* | 2× Snapdragon X `PP=2` / 1× Snapdragon X (`att_front` + `SPLIT_E=96`) | **851.7** *(2× 8K)* / **446.3** *(1× 4K `MTP=0`)* | **23.6** *(1-box FITQ2 4.0, pre-rename)* | **53.4** *(2× 1K)* / **60.9** *(2× 2-slot)* / **50.0** *(1× tool)* |
| **Inkling 2 Mini 26B** (3.5 bpw) | 9.93 GiB | 1–2× Snapdragon X / M1 Max (`MetalInkGraph`) | **264.4** *(2× `TP=2` 4K)* / **252.7** *(16K)* | **30.43** *(1× Snap `mixed`)* / **28.3** *(M1 Max)* | **38.18** *(math)* / **31.48** *(code)* |
| **MiniCPM5-15B-A2.5B** (`Q4_K_M`) | 8.49 GiB | 1× Snapdragon X 32 GB *(Tri-Engine + NPU + Split-RaBitQ)* | **622.2** *(1K)* / **303.1** *(16K)* / **191.6** *(32K)* | **64.8** *(1K)* / **48.1** *(16K)* / **37.3** *(32K)* | **93.0** *(math)* / **72.4** *(tool)* / **57.6** *(code)* |
| **Qwen3.8 27B Heretic** (2.5 bpw) | 9.61 GiB | Strix Point 64 GB (`gfx1150` HIP + WMMA + Split-RaBitQ) | **43.7** *(2.2K)* / **41.6** *(5.8K)* | **6.39 tok/s** *(4.2× vs v1)* | — |

### Historical chart snapshots (`CR-644` / `CR-646` / `CR-647`)

The committed charts below capture the matched earlier baseline studies (`CR-644`, `CR-646`, `CR-647`) before the CUDA, `MetalInkGraph`, `HipQwenGraph` v3, and `Q2_32` campaigns above.

![Best verified single-stream plain decode per model (CR-644/646/647 snapshot): LFM3-1.7B 69.3 tokens/s on M1 Max Metal, Qwen3.5-2B 68.2 on Snapdragon X, NemoChonk Nano 95B 35.7 on Strix Halo, Qwen4 35B 23.6 on Snapdragon X, and Inkling 2 Mini 26B 22.8 at 17K on Snapdragon X.](./docs/abliter8/models_overview.png)

![Qwen3.5-2B 4.5 bpw (CR-646/647 snapshot): 68.2 tokens/s on Snapdragon X with Split-RaBitQ, 61.2 on M1 Max Metal, 56.3 on Snapdragon X lossless plain6, 42.4 on M4 mini Metal, 27.2 on Strix Point AVX-512 plain8, and 21.9 on Strix Point HIP hybrid.](./docs/abliter8/qwen35_ladder.png)

![FITQ2 4.5 bpw (1.60 GiB, 0.0089 KLD) achieves 8x lower divergence than Q4_0 (1.03 GiB, 0.0723 KLD).](./docs/abliter8/qwen35_fidelity.png)

Controlled five-format study on identical Qwen3.5-2B base weights, prompts, and 128-token evaluation window (`MTP=0`, [CR-647](./docs/c-completion_reports/CR-647-misfit-apple-silicon-metal-graph-lfm3-and-catalogue.md)). Lower Kullback–Leibler divergence (KLD) means token probabilities stayed closer to BF16:

| Format | `.torc` size | Mean BF16 KLD | M1 Max decode (`CR-647` / `CR-652`) |
| --- | ---: | ---: | ---: |
| `Q8_0` | 1.88 GiB | `0.0014` | 33.3 / 17.2–19.6 tok/s (CPU) |
| **FITQ2 4.5 bpw** | **1.60 GiB** | **`0.0089`** | **58.0–61.2** → **109.7–112.9 tok/s** (Metal `plain8`) |
| **FITQ2 3.5 bpw** | **1.44 GiB** | **`0.0301`** | **58.3** → **110.0 tok/s** (Metal `plain8`) |
| `Q4_0` | 1.03 GiB | `0.0723` | 43.9 / 56.1–56.5 tok/s (CPU) |
| FITQ2 2.5 bpw | 1.28 GiB | `0.1181` | **59.1** → **109.1 tok/s** (Metal `plain8`) |

![NemoChonk Nano 95B 1.90 bpw (CR-644/646/647 snapshot) reaches 35.7 tokens/s on Strix Halo HIP, 29.5 on 3x Snapdragon X PP=3 (pre-rename), 12.4 on Strix Point HIP, and 11.3 on M1 Max.](./docs/abliter8/nano95b_ladder.png)

![37 of 40 correct on Strix Halo HIP: 10/10 on Maths, 10/10 on STEM, 10/10 on IFEval Tool, and 7/10 on LiveCodeBench v6.](./docs/abliter8/halo_tasks.png)

![Aggregate decode on Strix Halo scales from 35.7 tokens/s at 1 slot to 42.9 at 4 slots (spin=0, 86 W) and 55.5 tokens/s at 8 slots with zero swap.](./docs/abliter8/halo_concurrency.png)

On a 128 GB Strix Halo (`gfx1151`), the pinned 1.90 bpw Nano 95B `.torc` (`30.80 GiB`, full 262K vocabulary, greedy, zero drafting) scored **37/40 (92.5%)** on the 16K 4×10 suite, passed dual-needle recall at **110.6K tokens**, and completed a **30-minute mixed soak** (240 requests, 0 errors, 0 swap). Setting `MISFIT_SPIN_US=0` with `threads=8` at 4 slots cut CPU burn by **89.6%** and socket power by **23.2 W** (86.2 W vs 109.4 W) for a 1.4% throughput trade-off ([CR-644](./docs/c-completion_reports/CR-644-misfit-strix-halo-fitq2-optimisation-and-validation.md)).

### Which SNAP-GGUF exports pass the file check?

On 28 December 2026, [MISFIT `64807e4`](https://github.com/abliter8-ai/misfit/commit/64807e486e73f521b4668da81907d04095f1ebb2) ran `misfit plan` on six exports under Linux x86-64:

- **Passed** · NemoChonk Nano 1.90 bpw, Inkling 2 Mini 3.5 bpw and Qwen3.8 27B Heretic at 2.5 and 3.5 bpw.
- **Originally rejected, now supported on CPU & CUDA** · Dense Gemma 4 12B (2.5 / 3.5 / 4.5 bpw) and 31B (3.0 bpw) now load, pass preflight, import via `tools/fitq2_import.py` (`exl3_fitq` + `mul1` trellis embeddings), and serve on CPU ([CR-652](./docs/c-completion_reports/CR-652-gemma4-dense-graph-and-fitq2-importer.md)) and NVIDIA CUDA `sm_120` ([CR-653](./docs/c-completion_reports/CR-653-cuda-sm120-fitq2-backend.md)–[CR-658](./docs/c-completion_reports/CR-658-nvidia-rtx5060ti-gemma4-31b-swa-ring-assistant.md)). Metal/HIP acceleration for dense Gemma 4 and BASALT pack support remain pending.

---

## Run locally

Use Rust `1.101.0` or newer (required for `stdarch_neon_dotprod` in `nemochonk.rs` on ARM64; prefix commands with `+1.101.0` if your default toolchain is older) and the [build requirements for your platform](./GUIDE.md#what-you-need). Supply your own GGUF (or convert FITQ2 safetensors with `tools/fitq2_import.py`) and leave disk space for both files. For a split GGUF, point the converter at the first part.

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

- **NVIDIA CUDA (`sm_120`):** add `--features torc-model/cuda` to `cargo build` (default `kb32` KV, `cublasLt` IMMA prefill, Tensor Core FA-2, optional `MISFIT_CUDA_RABITQ=1` and `MISFIT_SLOTS=N`).
- **Apple Silicon Metal:** add `--features torc-model/metal` to `cargo build` and set `MISFIT_FITQ2_BACKEND=metal` (optional `MISFIT_LM_HEAD_RABITQ=1`; see [docs/APPLE-SILICON-SPLIT-RABITQ.md](./docs/APPLE-SILICON-SPLIT-RABITQ.md)).
- **AMD ROCm HIP (`gfx1151` / `gfx1150`):** add `--features torc-model/hip` (set `MISFIT_HIP_ARCH=gfx1150` on Strix Point).
- **Snapdragon X Linux (Oryon + Hexagon NPU + USB4 RDMA):** set up the OS, FastRPC group, and USB4 RDMA drivers using **[abliter8-ai/snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux)** and **[abliter8-ai/thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs)**, then build with `RUSTFLAGS="-C target-cpu=oryon-1"`.

With the server running, open [the local status page](http://localhost:8080/) or check readiness from a second terminal:

```sh
curl -fsS http://localhost:8080/health
```

Clients can use OpenAI Chat Completions, Responses, or Anthropic Messages (with `min_p` and optional server-side sampling defaults via `MISFIT_TEMPERATURE`, `MISFIT_TOP_P`, `MISFIT_TOP_K`, `MISFIT_MIN_P`, `MISFIT_PRESENCE_PENALTY`, `MISFIT_FREQUENCY_PENALTY`, and `MISFIT_MODEL_NAME`). See the [user guide](./GUIDE.md), [Auto-tune](./AUTOTUNE.md), and [SWITCHES.md](./SWITCHES.md).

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
