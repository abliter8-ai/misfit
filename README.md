**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![MISFIT. It wasn’t supposed to fit. More intelligence. Less silicon.](./docs/abliter8/hero.png)

# MISFIT

**It wasn’t supposed to fit.** MISFIT is a local Rust inference engine built to run compressed **FITQ2** large language models on everyday hardware — from 16 GB Apple Silicon minis and 32 GB Snapdragon X Linux boxes to 64 GB Strix Point and 128 GB Strix Halo systems.

Start with a GGUF or FITQ2 safetensors checkpoint, check whether this build recognises it, convert it once to `.torc`, and serve it over OpenAI Chat Completions, OpenAI Responses, or Anthropic Messages APIs.

MISFIT grew from the abliter8 Snapdragon Linux fork of **[Rendeverance/ToRc](https://github.com/Rendeverance/ToRc/tree/2fd4641a9eebc7d220362d248dda99dd83abcc96)** (with `min_p`, server-side sampling defaults, `MISFIT_MODEL_NAME`, and per-slot status metrics ported from `ToRc v0.1.19`). For Snapdragon X Linux OS setup, Hexagon NPU FastRPC permissions, and dual-rail USB4 RDMA networking, pair MISFIT with **[abliter8-ai/snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux)** and **[abliter8-ai/thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs)**.

---

## How MISFIT works

MISFIT keeps weights compressed in memory and picks the fastest exact path for each machine — routing large prompt batches to GPUs or NPUs while keeping single-token generation where memory bandwidth and latency win.

```mermaid
flowchart LR
    A["GGUF or FITQ2 Safetensors"] --> B["misfit convert / fitq2_import.py"]
    B --> C[".torc layout 3 (verified)"]
    C --> D["MISFIT Rust Runtime & Scheduler"]
    D --> E["Snapdragon X<br/>Oryon I8MM · Hexagon NPU<br/>USB4 RDMA TP=2 / PP=3"]
    D --> F["AMD Strix Halo & Point<br/>ROCm HIP Wave32<br/>gfx1151 / gfx1150"]
    D --> G["Apple Silicon<br/>Metal Single-CB Graph<br/>M1 Max / M4 mini"]
    D --> H["x86-64 CPU<br/>AVX2 · AVX-VNNI<br/>AVX-512 VNNI"]
    E & F & G & H --> I["OpenAI / Responses / Anthropic API<br/>+ Live Status Page"]
```

### Four ideas behind the speed

- **FITQ2 compression (1.9–4.5 bits per weight):** Non-uniform codebook quantisation with 128-element Hadamard rotations keeps token probabilities much closer to BF16 than ordinary 4-bit formats, letting a 95B Mixture-of-Experts model fit in ~31 GiB.
- **Lossless load-time expansion (`plain6` / `plain8`):** On machines with spare RAM, MISFIT can unpack FITQ2 tiles once at startup into 6-bit (`plain6`) or 8-bit (`plain8`) SIMD-friendly layouts. The arithmetic is **0-bit identical** to packed FITQ2, trading a little RAM for up to 50–80% faster CPU and Metal decode.
- **Split-RaBitQ vocabulary screening (opt-in):** Large vocabularies (200K–262K tokens) can take 20–30% of every generated token on CPU. Inspired by Cheblan's **Subspace-Deflated Split-RaBitQ** architecture in `fastasfuck` (FAF, `docs/SPLIT_RABITQ.md`) and implemented independently under MIT/Apache-2.0 on top of the RaBitQ and Extended RaBitQ papers, MISFIT's `MISFIT_LM_HEAD_RABITQ=1` head skips 99.90–99.99% of vocabulary rows, rescores survivors against the exact weights, and falls back automatically if needed (4,752/4,752 audited tokens across FITQ2, `Q8_0`, and `Q6_K` heads — 1.14B comparisons, 0 misses).
- **Hybrid & multi-box execution:** On Strix Point (`MISFIT_HIP_MIN_M`), large prompts run on the Radeon iGPU while single-token decode runs on AVX-512 CPU. On Snapdragon X Linux, Hexagon NPU offloads prompt work and two or three boxes can link over native dual-rail USB4 RDMA via [thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs).

---

## Choose a model and machine

| | Hardware | Model and evidence |
| :---: | --- | --- |
| <img src="https://artifacts.abliter8.ai/a8-github/strixhalo.PNG" width="84" alt="AMD Strix Halo" /> | **Strix Halo, 128 GB** (Radeon 8060S `gfx1151`, ROCm HIP) | **NemoChonk Nano 95B A7B · FITQ2 1.90 bpw** ([CR-644](./docs/c-completion_reports/CR-644-misfit-strix-halo-fitq2-optimisation-and-validation.md), qualified). Full `--features hip` build, `448–455` Wave32 kernels with 0 spills. Cold prompt: **737.1** (8K) / **768.9** (21K) / **721.3** (110.6K) tok/s; warm cached TTFT **842.6 ms**. Greedy decode: **35.7 tok/s** (`c=1`), **42.9–43.5 agg** (`c=4`), **55.5 agg** (`c=8`). `16K 4×10` quality **37/40 (92.5%)**, dual-needle recall PASS at `110.6K`, 0-error 30-minute soak (0 swap). |
| <img src="https://artifacts.abliter8.ai/a8-github/strixpoint.PNG" width="84" alt="AMD Strix Point" /> | **Strix Point, 64 GB** (Radeon 890M `gfx1150`, ROCm HIP) | **Multi-model `gfx1150` qualification** ([CR-646](./docs/c-completion_reports/CR-646-misfit-strix-point-gfx1150-qualification.md), `463` Wave32 kernels, 0 spills, 64 MiB packed GTT slab pool, `MISFIT_HIP_MIN_M` hybrid dispatch). **Nano 95B 1.90 bpw:** 90.9–229.2 prompt / 10.6–12.4 plain decode (12.9–14.2 suffix-drafted, 0 swap). **Qwen3.5-2B 4.5 bpw:** 500–527 prompt / 26.5–27.2 decode AVX-512 `plain8`, or 392–418 GPU prompt / 21.1–21.9 hybrid decode. **Inkling 2 Mini 3.5 bpw:** 58.6–64.6 prompt / 7.7–8.4 hybrid decode. **Qwen3.8 27B 2.5 bpw:** 33.3–34.2 HIP prompt / 2.0–2.1 CPU decode. |
| <img src="https://artifacts.abliter8.ai/a8-github/max.PNG" width="84" alt="Apple Silicon" /> | **Apple Silicon** (M1 Max 64 GB & M4 mini 16 GB, Metal) | **Single-CB Metal FITQ2 & LFM3-1.7B** ([CR-646](./docs/c-completion_reports/CR-646-misfit-apple-silicon-fitq2-qwen35-and-stock-torc.md), [CR-647](./docs/c-completion_reports/CR-647-misfit-apple-silicon-metal-graph-lfm3-and-catalogue.md)). **Qwen3.5-2B 4.5 bpw:** **58.0–61.2 tok/s** decode on M1 Max Metal (`plain8`, 38.0 at 16K with Flash-Decoding, 220.5 prefill) and **42.4 tok/s** on M4 mini Metal (packed, 0 swap). **LFM3-1.7B 4.5 bpw:** **69.3 tok/s** M1 Max / **46.3 tok/s** M4 mini Metal (100% needle recall to 16K). **Nano 95B 1.90 bpw** on M1 Max: ~11.3 tok/s decode, 0 swap, **0.88 s** warm disk-mark TTFT (43.6× faster). Dense Gemma 4 12B on M4 awaits dense graph support. |
| <img src="https://artifacts.abliter8.ai/a8-github/snap.PNG" width="84" alt="Snapdragon X" /> | **1 × Snapdragon X, 32 GB** (Oryon + Hexagon NPU, [snapdragonx1-linux](https://github.com/abliter8-ai/snapdragonx1-linux)) | **Decode roofline, Split-RaBitQ & Tri-Engine** ([CR-643](./docs/c-completion_reports/CR-643-misfit-snapdragon-inkling2-fitq2-tp2-and-slots.md)–[CR-646](./docs/c-completion_reports/CR-646-misfit-snapdragon-split-rabitq-inkling-attn-and-decode.md), [CR-650](./docs/c-completion_reports/CR-650-misfit-snapdragon-minicpm5-npu-rabitq-dspark.md), 82 audited FITQ2 symbols, 0 spills). **MiniCPM5-15B-A2.5B `Q4_K_M` (zero-`Partials` base-2 FlashAttn + NPU + Adreno X1-45 `gqa16`):** **622.2** (1K) / **540.4** (4K) / **422.5** (8K) / **303.1** (16K, Tri-Engine) / **191.6** (32K, Tri-Engine) prompt tok/s; **64.8** (1K) / **48.1** (16K) / **37.3** (32K) plain; **92.95** math / **72.36** tool / **57.64** code (`DSpark Q4_0 K=3` + smart vocab filter, 3,463/3,463 Split-RaBitQ audit, 0 misses); **`2×32K` (`68.5K` total)** @ 20.27 GiB, 0 swap. **Qwen3.5-2B 4.5 bpw:** **56.32 tok/s** lossless `plain6` + fused dense FFN (0-bit exact) and **68.18 tok/s** with Split-RaBitQ (640/640 audit, 0 misses). **Inkling 2 Mini 3.5 bpw** ([CR-651](./docs/c-completion_reports/CR-651-misfit-snapdragon-inkling2-hc4-attention-mix-and-replicas-vs-tp2.md)): **159.2 / 28.69** (1K), **203.9 / 28.48** (4K), **190.0 / 25.56** (16K, 89.6 s TTFT) plain with register-zipped `smmla` + zero-`Partials` prefill + fused NEON `mix()`, and **36.2** math / **28.6** code / **28.4** tool (`DFlash2 K=3`). **Qwen4 35B 4.0 bpw** (pre-rename): 292.8 prompt / 23.56 decode tok/s. |
| <img src="https://artifacts.abliter8.ai/a8-github/snap.PNG" width="84" alt="Snapdragon X Plus Surface Pro 11" /> | **Snapdragon X Plus, 16 GB** (Surface Pro 11 `X1P-64-100`, Oryon 10c + Hexagon v73 + Adreno X1-85, [setup](./deploy/snapdragon-cluster/surface-pro11-x1p64100/README.md)) | **Tri-engine Linux bring-up** ([CR-648](./docs/c-completion_reports/CR-648-misfit-snapdragon-x-plus-surface-pro-11-bringup-and-tri-engine.md), `scmi_memlat` LPDDR5X-8448 fix, Queue-Monitor `DSPQUEUE_QUEUE_MONITOR=2` Hexagon NPU, 82 symbols, 0 spills). **Qwen3.5-2B 4.5 bpw:** **909.6 tok/s** 12.8K prefill (CPU + NPU + Adreno X1-85, +92% over CPU-only) / **70.2 tok/s** short decode (`plain6` + Split-RaBitQ, 0 swap). **Inkling 2 Mini 3.5 bpw (16 GB):** **131.9 tok/s** 5.1K prefill / **21.5 tok/s** plain (**22.3** drafted) lossless native packed FITQ2 (+35% over 8-core Snapdragon X native FITQ2). |
| <img src="https://artifacts.abliter8.ai/a8-github/snap.PNG" width="84" alt="Snapdragon X Cluster" /> | **2–3 × Snapdragon X, 32 GB each** ([thunderbolt-ibverbs](https://github.com/abliter8-ai/thunderbolt-ibverbs) USB4 RDMA) | **2× `PP=2` Qwen4-35B-A3B GSQ-RCO `IQ3_XXS` (40K ctx, 0 infer swap):** Native dual-rail `8×4 MiB` USB4 RDMA pipeline (`MISFIT_PIPE_RDMA=1`), dual Hexagon v73 NPUs (`MISFIT_NPU_SHARE=1`), `Q6_K` Act-PCA Split-RaBitQ (`3.62×` faster head, 3,344/3,344 audit, 0 misses), and built-in `blk.40` MTP ([CR-649](./docs/c-completion_reports/CR-649-misfit-snapdragon-qwen4-35b-gsq-rdma-rabitq.md)). **Prompt:** **550.8** (1K) / **775.9** (4K) / **851.7** (8K) / **831.5** (16K, 832.2 pk) / **698.9** (32K) tok/s. **Decode (`pipespec`):** **53.4** (1K, 54.8 pk) / **45.3–45.9** (4K) / **44.4–48.0** (16K, 48.7 pk) / **34.2** (32K) tok/s; **2-slot (`MISFIT_SLOTS=2`):** **60.9 tok/s** combined at short context (`50.4` at 4K, `47.0` at 16K). **2× `TP=2` Nano 95B 1.90 bpw (256K ctx, 0 swap):** O(1) MR + THP MRs + WR chaining lifted dual-rail USB4 RDMA `4.68×` (`826.4 MiB/s` `misfit-tpbench`, `1,083 MiB/s` `ib_write_bw`); **323–363 tok/s** prompt (4.8K–41K), **35.6–44.0 tok/s** `MTP=4` decode, **44.6 tok/s** agg plain (`c=4`, 4× 64K slots). **3× `PP=3` Nano 95B** (pre-rename): 617.3–621.4 prompt at 46K, 599.5 at 124K, 38/40 quality. **2× `TP=2` Inkling 2 Mini 3.5 bpw** ([CR-643](./docs/c-completion_reports/CR-643-misfit-snapdragon-inkling2-fitq2-tp2-and-slots.md), [CR-651](./docs/c-completion_reports/CR-651-misfit-snapdragon-inkling2-hc4-attention-mix-and-replicas-vs-tp2.md)): **188.1 / 18.80** (1K), **220.0 / 18.65** (4K), **252.4 / 18.08** (16K, 67.5 s TTFT, `12.5 GiB`/box, 0 swap); `4×16K` in **299.4 s** (`TP=2`) vs **229.8 s** (2 independent replicas, `1.30×` faster). |

The 3× `PP=3` Nano 95B and Qwen4 35B Snapdragon rows come from the [pre-rename engine](https://github.com/abliter8-ai/misfit/commit/3ce57ce9a27f2897e975e16877500aad5fe760c8). All Strix Halo, Strix Point, Apple Silicon Metal, 2× `TP=2` 256K Nano 95B, and Inkling / Qwen3.5 Snapdragon rows are post-rename MISFIT commits. Prompt processing and reply generation are separate measurements; plain greedy decoding and speculative/drafted decoding are reported separately.

---

## Benchmark highlights

### Verified decode across model families

![Best verified single-stream plain decode per model: LFM3-1.7B 69.3 tokens/s on M1 Max Metal, Qwen3.5-2B 68.2 on Snapdragon X, NemoChonk Nano 95B 35.7 on Strix Halo, Qwen4 35B 23.6 on Snapdragon X, and Inkling 2 Mini 26B 22.8 at 17K on Snapdragon X.](./docs/abliter8/models_overview.png)

| Model (FITQ2) | `.torc` size | Strongest tested host | Prompt tok/s | Plain decode | Drafted / speculative |
| --- | ---: | --- | ---: | ---: | ---: |
| **LFM3-1.7B** (4.5 bpw) | 1.22 GiB | M1 Max 64 GB Metal (`plain8`) | 220.8 | **69.3 tok/s** | — |
| **Qwen3.5-2B** (4.5 bpw) | 1.60 GiB | Snapdragon X Plus 16 GB *(Surface Pro 11, tri-engine)* / Snapdragon X 32 GB | **909.6** *(12.8K, NPU+GPU)* | **70.2 tok/s** *(68.2 on X1; 56.3 exact)* | — |
| **NemoChonk Nano 95B** (1.90 bpw) | 30.80 GiB | Strix Halo 128 GB (`gfx1151` HIP) / 2× Snapdragon X `TP=2` (256K) | **768.9** *(Halo 21K)* / **363.4** *(2× Snap)* | **35.7 tok/s** *(Halo `c=1`; 55.5 `c=8`)* / **44.6 agg** *(2× Snap `c=4`)* | **35.6–44.0** *(2× Snap `MTP=4`, 256K)* / 14.2 *(Strix Point)* |
| **Qwen4 35B A3B** (GSQ-RCO `IQ3_XXS`) | 52.62 GiB *(incl. 40 GB BF16 ngram)* | 2× Snapdragon X `PP=2` *(USB4 RDMA + dual NPU + Split-RaBitQ)* | **851.7** *(8K)* / **831.5** *(16K)* / **698.9** *(32K)* | `23.6` *(1-box FITQ2 4.0, pre-rename)* | **53.4** *(1K)* / **45.3–48.0** *(4K–16K)* / **60.9** *(2-slot)* |
| **Inkling 2 Mini 26B** (3.5 bpw) | 9.93 GiB | Snapdragon X 32 GB *(1–2 boxes, [CR-651](./docs/c-completion_reports/CR-651-misfit-snapdragon-inkling2-hc4-attention-mix-and-replicas-vs-tp2.md))* | **252.4** *(2× `TP=2`, 16K)* / **203.9** *(1-box, 4K)* | **28.7** *(1K)* / **25.6** *(16K)* | **36.2** *(math)* / **28.6** *(code)* / **28.4** *(tool)* |
| **MiniCPM5-15B-A2.5B** (`Q4_K_M`) | 8.49 GiB | 1× Snapdragon X 32 GB *(Tri-Engine + NPU + Split-RaBitQ)* | **622.2** *(1K)* / **303.1** *(16K)* / **191.6** *(32K)* | **64.8** *(1K)* / **48.1** *(16K)* / **37.3** *(32K)* | **93.0** *(math)* / **72.4** *(tool)* / **57.6** *(code)* |
| **Qwen3.8 27B Heretic** (2.5 bpw) | 9.61 GiB | Strix Point 64 GB (`gfx1150` / AVX-512) | 34.2 *(HIP)* | **2.1 tok/s** *(AVX-512 `plain8`)* | — |

### Same FITQ2 model across four platforms

![Qwen3.5-2B 4.5 bpw reached 68.2 tokens/s on Snapdragon X with Split-RaBitQ, 61.2 on M1 Max Metal, 56.3 on Snapdragon X lossless plain6, 42.4 on M4 mini Metal, 27.2 on Strix Point AVX-512 plain8, and 21.9 on Strix Point HIP hybrid.](./docs/abliter8/qwen35_ladder.png)

All six runs execute the exact same `1.60 GiB` Qwen3.5-2B FITQ2 4.5 bpw `.torc` file with greedy decoding (`temperature=0`, `MTP=0`). Snapdragon X Split-RaBitQ passed 640/640 live audits with 0 misses; all other bars are 0-bit identical to packed FITQ2. Sources: [CR-646 (Snapdragon)](./docs/c-completion_reports/CR-646-misfit-snapdragon-split-rabitq-inkling-attn-and-decode.md), [CR-646 (Strix Point)](./docs/c-completion_reports/CR-646-misfit-strix-point-gfx1150-qualification.md), [CR-647 (Apple Silicon)](./docs/c-completion_reports/CR-647-misfit-apple-silicon-metal-graph-lfm3-and-catalogue.md).

### File size vs fidelity

![FITQ2 4.5 bpw (1.60 GiB, 0.0089 KLD) achieves 8x lower divergence than Q4_0 (1.03 GiB, 0.0723 KLD).](./docs/abliter8/qwen35_fidelity.png)

Controlled five-format study on identical Qwen3.5-2B base weights, prompts, and 128-token evaluation window (`MTP=0`, [CR-647](./docs/c-completion_reports/CR-647-misfit-apple-silicon-metal-graph-lfm3-and-catalogue.md)). Lower Kullback–Leibler divergence (KLD) means token probabilities stayed closer to BF16:

| Format | `.torc` size | Mean BF16 KLD | M1 Max Metal decode |
| --- | ---: | ---: | ---: |
| `Q8_0` | 1.88 GiB | `0.0014` | 33.3 tok/s (CPU) |
| **FITQ2 4.5 bpw** | **1.60 GiB** | **`0.0089`** | **58.0–61.2 tok/s** (`plain8`) |
| **FITQ2 3.5 bpw** | **1.44 GiB** | **`0.0301`** | **58.3 tok/s** (`plain8`) |
| `Q4_0` | 1.03 GiB | `0.0723` | 43.9 tok/s (CPU) |
| FITQ2 2.5 bpw | 1.28 GiB | `0.1181` | 59.1 tok/s (`plain8`) |

### NemoChonk Nano 95B across four platforms

![NemoChonk Nano 95B 1.90 bpw reaches 35.7 tokens/s on Strix Halo HIP, 29.5 on 3x Snapdragon X PP=3 (pre-rename), 12.4 on Strix Point HIP, and 11.3 on M1 Max.](./docs/abliter8/nano95b_ladder.png)

### Nano 95B quality and multi-user scaling on Strix Halo

![37 of 40 correct on Strix Halo HIP: 10/10 on Maths, 10/10 on STEM, 10/10 on IFEval Tool, and 7/10 on LiveCodeBench v6.](./docs/abliter8/halo_tasks.png)

![Aggregate decode on Strix Halo scales from 35.7 tokens/s at 1 slot to 42.9 at 4 slots (spin=0, 86 W) and 55.5 tokens/s at 8 slots with zero swap.](./docs/abliter8/halo_concurrency.png)

On a 128 GB Strix Halo (`gfx1151`), the pinned 1.90 bpw Nano 95B `.torc` (`30.80 GiB`, full 262K vocabulary, greedy, zero drafting) scored **37/40 (92.5%)** on the 16K 4×10 suite, passed dual-needle recall at **110.6K tokens**, and completed a **30-minute mixed soak** (240 requests, 0 errors, 0 swap). Setting `MISFIT_SPIN_US=0` with `threads=8` at 4 slots cut CPU burn by **89.6%** and socket power by **23.2 W** (86.2 W vs 109.4 W) for a 1.4% throughput trade-off ([CR-644](./docs/c-completion_reports/CR-644-misfit-strix-halo-fitq2-optimisation-and-validation.md)).

### Which SNAP-GGUF exports pass the file check?

On 28 December 2026, [MISFIT `64807e4`](https://github.com/abliter8-ai/misfit/commit/64807e486e73f521b4668da81907d04095f1ebb2) ran `misfit plan` on six exports under Linux x86-64:

- **Passed** · NemoChonk Nano 1.90 bpw, Inkling 2 Mini 3.5 bpw and Qwen3.8 27B Heretic at 2.5 and 3.5 bpw.
- **Rejected** · Gemma 4 12B at 2.5 and 3.5 bpw. Its dense first layer lacks the routed experts expected by the current Gemma graph.

---

## Run locally

Use Rust `1.101.0` (or compatible) and the [build requirements for your platform](./GUIDE.md#what-you-need). Supply your own GGUF (or convert FITQ2 safetensors with `tools/fitq2_import.py`) and leave disk space for both files. For a split GGUF, point the converter at the first part.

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

- **Apple Silicon Metal:** add `--features torc-model/metal` to `cargo build` and set `MISFIT_FITQ2_BACKEND=metal`.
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
- **Docs & specs:** [Build, test and contribute](./CONTRIBUTING.md) · [Runtime switches](./SWITCHES.md) · [File format](./FORMAT.md) · [Two machines](./TWO-BOX.md) · [Expert cache](./EXPERT-CACHE.md) · [Vision](./VISION.md)
- **Evidence & history:** [Completion reports](./docs/c-completion_reports/README.md) · [Snapdragon cluster architecture](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) · [Deployment examples](./deploy/snapdragon-cluster/README.md) · [Original ToRc README](https://github.com/Rendeverance/ToRc/blob/2fd4641a9eebc7d220362d248dda99dd83abcc96/README.md) · [Historical results](./RESULTS.md) · [History](./CHANGELOG.md)

```sh
cargo test --locked --release --workspace
cargo test --locked --release --manifest-path desktop/Cargo.toml
```

## Credits and licences

Thanks to Rendeverance and the ToRc contributors, and to Cheblan (`fastasfuck` / FAF), who originated and named the Subspace-Deflated Split-RaBitQ architecture (`docs/SPLIT_RABITQ.md`) and the MTP smart vocab-filter draft-head concept that inspired MISFIT's independent MIT/Apache-2.0 implementations built on the RaBitQ (arXiv:2405.12497) and Extended RaBitQ (arXiv:2409.09913) papers (with zero AGPL code reused). See [MIT](./LICENSE-MIT), [Apache 2.0](./LICENSE-APACHE), [NOTICE](./NOTICE), [third-party notices](./THIRD-PARTY-NOTICES.md) and the [USB4 component notes](./vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md). Model weights and bundled components retain their own terms.
