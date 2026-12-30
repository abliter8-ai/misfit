**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![MISFIT. It wasn’t supposed to fit. More intelligence. Less silicon.](./docs/abliter8/hero.png)

# MISFIT

**It wasn’t supposed to fit.** MISFIT runs large language models locally in Rust. Start with a GGUF or FITQ2 safetensors checkpoint, check whether this build recognises it, then convert and serve it on your own hardware.

MISFIT grew from the abliter8 Snapdragon Linux fork of **[Rendeverance/ToRc](https://github.com/Rendeverance/ToRc/tree/2fd4641a9eebc7d220362d248dda99dd83abcc96)** (with `min_p`, server-side sampling defaults, `MISFIT_MODEL_NAME`, and per-slot status metrics ported from `ToRc v0.1.19`). ToRc provides the runtime, scheduler, model graphs, tokenisation, server and desktop foundation. abliter8 added native FITQ2 backends across ARMv8.6 (Oryon I8MM/SDOT + lossless `plain6`/`plain8` expansion), x86-64 (AVX2 / AVX-VNNI / AVX-512 VNNI), ROCm HIP (`gfx1151` and `gfx1150`), and Apple Silicon Metal; direct FITQ2 safetensors import (`tools/fitq2_import.py`); NemoChonk Nano, Inkling 2 Mini and LFM3-1.7B support; opt-in Subspace-Deflated Split-RaBitQ vocabulary screening; Linux FastRPC hardening; and native USB4 RDMA `TP=2` / `PP=3`.

## Choose a model and machine

| | Hardware | Model and evidence |
| :---: | --- | --- |
| <img src="https://artifacts.abliter8.ai/a8-github/strixhalo.PNG" width="84" alt="AMD Strix Halo" /> | **Strix Halo, 128 GB** (Radeon 8060S `gfx1151`, ROCm HIP) | **NemoChonk Nano 95B A7B · FITQ2 1.90 bpw** (`CR-644`, qualified). Full `--features hip` build, `448–455` Wave32 kernels with 0 spills. Cold prompt processing: **737.1** (8K) / **768.9** (21K) / **721.3** (110.6K) tokens/s; warm cached TTFT **842.6 ms**. Greedy decode: **35.7 tokens/s** (`c=1`), **42.9–43.5 agg** (`c=4`), **55.5 agg** (`c=8`). `16K 4×10` quality **37/40 (92.5%)**, `WT2-32K` PPL parity (`-0.00067` nats vs AVX-512), dual-needle recall PASS at `110.6K`, and a 0-error 30-minute soak (240 requests, 0 swap). |
| <img src="https://artifacts.abliter8.ai/a8-github/strixpoint.PNG" width="84" alt="AMD Strix Point" /> | **Strix Point, 64 GB** (Radeon 890M `gfx1150`, ROCm HIP) | **Multi-model `gfx1150` qualification** (`CR-646`, `463` Wave32 kernels, 0 spills, 64 MiB packed GTT slab pool, `MISFIT_HIP_MIN_M` hybrid dispatch). **Nano 95B 1.90 bpw:** 90.9–229.2 prompt and 10.6–12.4 decode tokens/s plain (12.9–14.2 with suffix drafting, 0 swap, 21.9 GiB peak GTT). **Qwen3.5-2B 4.5 bpw:** 500–527 prompt / 26.5–27.2 decode on AVX-512 `plain8`, or 392–418 GPU prompt / 21.1–21.9 hybrid decode (100% exact parity). **Inkling 2 Mini 3.5 bpw:** 58.6–64.6 prompt / 7.7–8.4 hybrid decode. **Qwen3.8 27B 2.5 bpw:** 33.3–34.2 HIP prompt / 2.0–2.1 CPU `plain8` decode. |
| <img src="https://artifacts.abliter8.ai/a8-github/max.PNG" width="84" alt="Apple Silicon" /> | **Apple Silicon** (M1 Max 64 GB & M4 mini 16 GB, Metal) | **Single-CB Metal FITQ2 & LFM3-1.7B** (`CR-646`, `CR-647`; plus subsequent single-CB MoE / `r2_f32a` Metal decode work). **Qwen3.5-2B 4.5 bpw:** **58.0–61.2 tokens/s** decode on M1 Max Metal (`plain8`, 38.0 at 16K with Flash-Decoding, 220.5 prefill) and **42.4 tokens/s** on M4 mini Metal (packed, 0 swap). **LFM3-1.7B 4.5 bpw:** **69.3 tokens/s** M1 Max Metal, **46.3 tokens/s** M4 mini Metal (100% needle recall to 16K). **Nano 95B 1.90 bpw** on M1 Max: ~11.3 tokens/s decode, 0 swap, and 43.6× faster warm TTFT (**0.88 s** vs 38.36 s) via pinned disk marks. **Inkling 2 Mini 3.5 bpw:** 3.7–4.3 tokens/s exact parity. Dense Gemma 4 12B on M4 awaits dense graph support. |
| <img src="https://artifacts.abliter8.ai/a8-github/snap.PNG" width="84" alt="Snapdragon X" /> | **1 × Snapdragon X, 32 GB** (Oryon ARMv8.6 + Hexagon NPU, Linux) | **Decode roofline & Split-RaBitQ** (`CR-643`–`CR-646`, 82 audited FITQ2 symbols, 0 spills). **Qwen3.5-2B 4.5 bpw:** **56.32 tokens/s** lossless `plain6` + fused dense FFN (0-bit exact) and **68.18 tokens/s** with opt-in Split-RaBitQ (640/640 audited exact matches, 0 misses). **Inkling 2 Mini 3.5 bpw:** **22.76 tokens/s** plain at 17K with dedicated `i8mm` attention + Split-RaBitQ (768/768 audited exact matches, 0 misses), 148.1 / 161.2 / 137.8 / 123.6 prompt tokens/s (1K–27K), and 28.94 (1K) / 23.58 (4K) drafted with DFlash2. **Qwen4 35B 4.0 bpw** (pre-rename): 292.8 prompt / 23.56 decode tokens/s. |
| <img src="https://artifacts.abliter8.ai/a8-github/snap.PNG" width="84" alt="Snapdragon X Cluster" /> | **2–3 × Snapdragon X, 32 GB each** (USB4 RDMA + 1GbE, Linux) | **3× `PP=3` Nano 95B 1.90 bpw** (pre-rename): 617.3 / 619.2 / 621.4 prompt tokens/s at 46K, 599.5 at 124K, 38/40 quality at 16K, 23.2–29.5 greedy decode tokens/s. **2× `TP=2` Nano 95B** (pre-rename): 279.8 prompt tokens/s at 46K (49/49 exact). **2× `TP=2` Inkling 2 Mini 3.5 bpw** (`CR-643`–`CR-644`): 173.0 / 183.6 / 168.3–175.3 / 157.2–158.8 prompt tokens/s (1K–27K), 25.96–27.35 (16K) and 25.51 (27K) drafted decode, 4× 32K slots with 0 swap. |

The Nano 95B and Qwen4 35B Snapdragon rows come from the [pre-rename engine](https://github.com/abliter8-ai/misfit/commit/3ce57ce9a27f2897e975e16877500aad5fe760c8). All Strix Halo, Strix Point, Apple Silicon Metal, and Inkling / Qwen3.5 Snapdragon rows are post-rename MISFIT commits. Prompt processing and reply generation are separate measurements; plain greedy decoding and speculative/drafted decoding are reported separately.

See the [completion reports](./docs/c-completion_reports/README.md), [hardware measurements](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) and [deployment examples](./deploy/snapdragon-cluster/README.md). A model family, file suffix or architecture name alone cannot establish that a specific export works.

### Which SNAP-GGUF exports pass the file check?

On 28 December 2026, [MISFIT `64807e4`](https://github.com/abliter8-ai/misfit/commit/64807e486e73f521b4668da81907d04095f1ebb2) ran `misfit plan` on six exports under Linux x86-64. The planner checks the model layout and estimates memory. Generation and device speed require separate tests.

- **Passed** · NemoChonk Nano 1.90 bpw, Inkling 2 Mini 3.5 bpw and Qwen3.8 27B Heretic at 2.5 and 3.5 bpw.
- **Rejected** · Gemma 4 12B at 2.5 and 3.5 bpw. Its dense first layer lacks the routed experts expected by the current Gemma graph.

The [pinned Nano GGUF](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-SNAP-GGUF/tree/edfed8cae395c09bbcb9825dd58aaffefcca9ba3) ends at block 39. It lacks the extra head that produced the two-machine Snapdragon speculative result. Its snapFIT measurements apply to that engine.

## Run locally

Use Rust `1.101.0` (or compatible) and the [build requirements for your platform](./GUIDE.md#what-you-need). Add `--features torc-model/metal` on Apple Silicon or `--features torc-model/hip` on ROCm/HIP hosts (see [SWITCHES.md](./SWITCHES.md) for backend and memory switches). Supply your own GGUF (or convert FITQ2 safetensors with `tools/fitq2_import.py`) and allow disk space for both files. For a split GGUF, point the converter at the first part.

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

Look for the architecture in the first command’s output and an `OK` result from `check`. The plan estimates weight fit. Leave room for context, working buffers and other applications. With the server running, open [the local status page](http://localhost:8080/) or check readiness from a second terminal.

```sh
curl -fsS http://localhost:8080/health
```

Clients can use OpenAI Chat Completions, Responses or Anthropic Messages (with `min_p` and optional server-side sampling defaults via `MISFIT_TEMPERATURE`, `MISFIT_TOP_P`, `MISFIT_TOP_K`, `MISFIT_MIN_P`, `MISFIT_PRESENCE_PENALTY`, `MISFIT_FREQUENCY_PENALTY`, and `MISFIT_MODEL_NAME`). See the [user guide](./GUIDE.md) for client setup and [Auto-tune](./AUTOTUNE.md) for device-specific settings. Images require a supported model and its matching projector.

## Moving from ToRc

Existing `.torc` files, saved profiles, `torc*` commands, `TORC_*` settings and `/torc/` routes remain usable. New installs use `misfit`, `misfit-server`, `misfit-run` and `MISFIT_*`. Desktop engine updates are disabled. Keep your previous installation until you have tested the replacement. See [migration and rollback](./docs/migration.md).

## Development

- [Build, test and contribute](./CONTRIBUTING.md) · [Runtime switches](./SWITCHES.md) · [File format](./FORMAT.md)
- [Two machines](./TWO-BOX.md) · [Expert cache](./EXPERT-CACHE.md) · [Vision](./VISION.md)
- [Original ToRc README](https://github.com/Rendeverance/ToRc/blob/2fd4641a9eebc7d220362d248dda99dd83abcc96/README.md) · [Historical results](./RESULTS.md) · [Completion reports](./docs/c-completion_reports/README.md) · [History](./CHANGELOG.md)

```sh
cargo test --locked --release --workspace
cargo test --locked --release --manifest-path desktop/Cargo.toml
```

## Credits and licences

Thanks to Rendeverance and the ToRc contributors. See [MIT](./LICENSE-MIT), [Apache 2.0](./LICENSE-APACHE), [NOTICE](./NOTICE), [third-party notices](./THIRD-PARTY-NOTICES.md) and the [USB4 component notes](./vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md). Model weights and bundled components retain their own terms.
