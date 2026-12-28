**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![MISFIT. It wasn’t supposed to fit. More intelligence. Less silicon.](./docs/abliter8/hero.png)

# MISFIT

**It wasn’t supposed to fit.** MISFIT runs large language models locally in Rust. Start with a checkpoint, check whether this build recognises it, then convert and serve it on your own hardware.

MISFIT grew from the abliter8 Snapdragon Linux fork of **[Rendeverance/ToRc](https://github.com/Rendeverance/ToRc/tree/2fd4641a9eebc7d220362d248dda99dd83abcc96)**. ToRc provides the runtime, scheduler, model graphs, tokenisation, server and desktop foundation. abliter8 added the Snapdragon FITQ2 kernels, NemoChonk Nano graph, Linux FastRPC work and multi-machine paths described below.

## Choose a model and machine

| Hardware | Model and weights | What has been tested |
| --- | --- | --- |
| 3 × Snapdragon X, 32 GB each, Linux | NemoChonk Nano 95B A7B · FITQ2 1.90 bpw | Historical three-stage pipeline. Three 46K prompt runs measured 617.3, 619.2 and 621.4 tokens/s. At 124K the rate was 599.5. The 16K quality suite scored 38/40. |
| 2 × Snapdragon X, 32 GB each, Linux | Same Nano model · FITQ2 1.90 bpw | Historical two-way tensor parallel run. 279.8 prompt tokens/s at 46K. All 49 batch comparisons matched exactly. |
| 1 × Snapdragon X, 32 GB, Linux | Qwen4 35B A3B · FITQ2 4.0 bpw | Historical single-machine run. 292.8 prompt tokens/s and 23.56 generated tokens/s. |
| M1 Max, 64 GB, macOS | LFM2.5 8B A1B · Q4_K_M | CPU compatibility check. Conversion matched the previous build byte for byte. Both command names served the model. |
| Strix Halo, 128 GB · M1 Max, 64 GB | Nano 95B · FITQ2 1.90 bpw | Preview targets. Same-checkpoint output checks and HIP or Metal measurements are pending. |
| M4, 16 GB | Gemma 4 12B · compact FITQ2 | Preview target. Dense import, memory fit and generation remain unverified. |

The Snapdragon figures come from the [pre-rename engine](https://github.com/abliter8-ai/misfit/commit/3ce57ce9a27f2897e975e16877500aad5fe760c8). Prompt processing and reply generation are separate measurements. The three-machine pipeline generated 23.2–29.5 tokens/s with greedy decoding and the stock head. A separate sidecar run reached 27.7–37.2. The two-machine 50.4 tokens/s observation was a short speculative run with reasoning output only. It does not predict sustained answer speed.

See the [hardware measurements](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) and [deployment examples](./deploy/snapdragon-cluster/README.md). A model family, file suffix or architecture name alone cannot establish that a specific export works.

## Run locally

Use stable Rust and the [build requirements for your platform](./GUIDE.md#what-you-need). The commands below use the CPU build. Supply your own GGUF and allow disk space for both files. For a split GGUF, point the converter at the first part.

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

Clients can use OpenAI Chat Completions, Responses or Anthropic Messages. See the [user guide](./GUIDE.md) for client setup and [Auto-tune](./AUTOTUNE.md) for device-specific settings. Images require a supported model and its matching projector.

## Moving from ToRc

Existing `.torc` files, saved profiles, `torc*` commands, `TORC_*` settings and `/torc/` routes remain usable. New installs use `misfit`, `misfit-server`, `misfit-run` and `MISFIT_*`. Desktop engine updates are disabled. Keep your previous installation until you have tested the replacement. See [migration and rollback](./docs/migration.md).

## Development

- [Build, test and contribute](./CONTRIBUTING.md) · [Runtime switches](./SWITCHES.md) · [File format](./FORMAT.md)
- [Two machines](./TWO-BOX.md) · [Expert cache](./EXPERT-CACHE.md) · [Vision](./VISION.md)
- [Original ToRc README](./docs/UPSTREAM_README.md) · [Historical results](./RESULTS.md) · [History](./CHANGELOG.md)

```sh
cargo test --locked --release --workspace
cargo test --locked --release --manifest-path desktop/Cargo.toml
```

## Credits and licences

Thanks to Rendeverance and the ToRc contributors. See [MIT](./LICENSE-MIT), [Apache 2.0](./LICENSE-APACHE), [NOTICE](./NOTICE), [third-party notices](./THIRD-PARTY-NOTICES.md) and the [USB4 component notes](./vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md). Model weights and bundled components retain their own terms.
