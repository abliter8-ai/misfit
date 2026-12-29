**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![MISFIT. It wasn’t supposed to fit. More intelligence. Less silicon.](./docs/abliter8/hero.png)

# MISFIT

**It wasn’t supposed to fit.** MISFIT runs large language models locally in Rust. Start with a checkpoint, check whether this build recognises it, then convert and serve it on your own hardware.

MISFIT grew from the abliter8 Snapdragon Linux fork of **[Rendeverance/ToRc](https://github.com/Rendeverance/ToRc/tree/2fd4641a9eebc7d220362d248dda99dd83abcc96)**. ToRc provides the runtime, scheduler, model graphs, tokenisation, server and desktop foundation. abliter8 added the Snapdragon FITQ2 kernels, NemoChonk Nano graph, Linux FastRPC work and multi-machine paths described below.

## Choose a model and machine

| Hardware | Model and evidence |
| --- | --- |
| 3 × Snapdragon X, 32 GB each | **NemoChonk Nano 95B A7B · FITQ2 1.90 bpw**. Linux pipeline. Three 46K prompt runs measured 617.3, 619.2 and 621.4 tokens/s. At 124K the rate was 599.5. The 16K quality suite scored 38/40. |
| 2 × Snapdragon X, 32 GB each | **Nano 95B A7B · FITQ2 1.90 bpw**. Linux tensor parallel run. 279.8 prompt tokens/s at 46K. All 49 batch comparisons matched exactly. |
| 1 × Snapdragon X, 32 GB | **Qwen4 35B A3B · FITQ2 4.0 bpw**. Linux. 292.8 prompt tokens/s and 23.56 generated tokens/s. |
| M1 Max, 64 GB | **LFM2.5 8B A1B · Q4_K_M**. macOS CPU check. Conversion matched the previous build byte for byte. Both command names served the model. |
| Strix Halo, 128 GB and M1 Max, 64 GB | **Nano 95B · FITQ2 1.90 bpw**. Preview. Same-checkpoint output checks and HIP or Metal measurements are pending. |
| M4, 16 GB | **Gemma 4 12B · compact FITQ2**. The current graph rejects dense 12B weights. The M4 fit test is pending. |

The Nano runs used the **v2-s125** conversion with a native multi-token prediction head in block 40. The Snapdragon figures come from the [pre-rename engine](https://github.com/abliter8-ai/misfit/commit/3ce57ce9a27f2897e975e16877500aad5fe760c8). Prompt processing and reply generation are separate measurements. The three-machine pipeline generated 23.2–29.5 tokens/s with greedy decoding and the stock head. A separate sidecar run reached 27.7–37.2. The two-machine 50.42 tokens/s observation was a short speculative run with reasoning output only. It does not predict sustained answer speed.

See the [hardware measurements](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) and [deployment examples](./deploy/snapdragon-cluster/README.md). A model family, file suffix or architecture name alone cannot establish that a specific export works.

### Which SNAP-GGUF exports pass the file check?

On 28 December 2026, [MISFIT `64807e4`](https://github.com/abliter8-ai/misfit/commit/64807e486e73f521b4668da81907d04095f1ebb2) ran `misfit plan` on six exports under Linux x86-64. The planner checks the model layout and estimates memory. Generation and device speed require separate tests.

- **Passed** · NemoChonk Nano 1.90 bpw, Inkling 2 Mini 3.5 bpw and Qwen3.8 27B Heretic at 2.5 and 3.5 bpw.
- **Rejected** · Gemma 4 12B at 2.5 and 3.5 bpw. Its dense first layer lacks the routed experts expected by the current Gemma graph.

The [pinned Nano GGUF](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-SNAP-GGUF/tree/edfed8cae395c09bbcb9825dd58aaffefcca9ba3) ends at block 39. It lacks the extra head that produced the two-machine speculative result. Its snapFIT measurements apply to that engine.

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
- [Original ToRc README](https://github.com/Rendeverance/ToRc/blob/2fd4641a9eebc7d220362d248dda99dd83abcc96/README.md) · [Historical results](./RESULTS.md) · [Completion reports](./docs/c-completion_reports/README.md) · [History](./CHANGELOG.md)

```sh
cargo test --locked --release --workspace
cargo test --locked --release --manifest-path desktop/Cargo.toml
```

## Credits and licences

Thanks to Rendeverance and the ToRc contributors. See [MIT](./LICENSE-MIT), [Apache 2.0](./LICENSE-APACHE), [NOTICE](./NOTICE), [third-party notices](./THIRD-PARTY-NOTICES.md) and the [USB4 component notes](./vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md). Model weights and bundled components retain their own terms.
