**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![abliter8-ai/torc on Snapdragon X Linux. The Hexagon NPU reads prompts while the Oryon CPU writes replies, with planned FITQ 2.0 and Linux two-box USB4 extensions.](./docs/abliter8/hero.png)

# ToRc (abliter8 Snapdragon Linux Fork)

Run larger language models faster on **32 GB Snapdragon X mini PCs** under Linux. This fork builds on [Rendeverance/ToRc](https://github.com/Rendeverance/ToRc) (`v0.1.18`) — a Rust engine with CPU, Hexagon NPU and USB4 two-box support — to bring in abliter8's FITQ 2.0 kernels, extra model architectures, native Hexagon IQ kernels, long-context NVMe paging and Linux FastRPC hardening.

This fork currently tracks upstream `v0.1.18` (`2fd4641a`) with no kernel or format changes merged yet. End-to-end Linux bare-metal and GenieX `v0.13.0` NPU benchmarks are in progress, and upstream's Windows Snapdragon X figures (`485 / 32 tok/s` one box, `718 / 41 tok/s` two boxes) have **not** yet been reproduced on Linux here.

[Source code](https://github.com/abliter8-ai/torc/tree/2fd4641a9eebc7d220362d248dda99dd83abcc96) · [Upstream Rendeverance/ToRc](https://github.com/Rendeverance/ToRc) · [Upstream README archive](./docs/UPSTREAM_README.md) · [GUIDE.md](./GUIDE.md) · [SWITCHES.md](./SWITCHES.md) · [TWO-BOX.md](./TWO-BOX.md)

## Who this fork is for

You run local models on **32 GB Snapdragon X** hardware under Linux and want interactive prompt reading (**prefill** — the wait before the first reply token) and fast single-user generation without a discrete GPU.

**More intelligence. less silicon.** ToRc already splits work between the Qualcomm Oryon CPU and the Hexagon neural processing unit (**NPU**) — and across a second mini PC over USB4. Rather than duplicate ToRc's Rust foundation inside a separate C++ fork, this repository brings abliter8's Snapdragon Linux work into ToRc directly.

## What exists today vs what we are building

No fork modifications have been merged yet. The table separates what upstream `v0.1.18` already delivers from the planned abliter8 additions.

| Capability | Today in upstream `v0.1.18` | Planned in `abliter8-ai/torc` |
| --- | --- | --- |
| **Core engine & quant paths** | Rust engine with `SMMLA` ARMv8.6 kernels, lossless `IQ3_S` / `IQ3_XXS` nibble repacking, fused MoE chunks, block-invariant paged attention, K/V-only MTP prompt fill, `TORC_CPU_FAST=1` | Keep upstream bit-exact CPU defaults and all existing parity guarantees |
| **Linux Snapdragon X & USB4 two-box** | Experimental Linux support; two-box USB4 layer pipeline tested on Windows (`pipe` protocol 16) | Reproduce, tune and harden bare-metal Ubuntu ARM64 single-box and USB4 two-box serving |
| **FITQ 2.0 compression** | Not supported | Port full FITQ 2.0 format loader and ARMv8.6 `I8MM` / `USDOT` kernels (all 16 codes) |
| **Extra model architectures** | `qwen4exp`, `gemma4`, `inkling2_loop`, `lfm2moe`, `qwen35moe`, `deepseek2`, `gpt-oss`, `ernie4_5-moe`, `bailingmoe3` | Add `NemoChonk-Nano-95B` and `LFM3` |
| **Native Hexagon IQ DSP kernels** | Uses GenieX `v0.13.0` `libggml-hexagon.so` whole-layer graphs (`TORC_NPU_PIPE=1`) | Integrate prebuilt native Hexagon `IQ2` / `IQ3_XXS` DSP kernels for lower-bit MoE prefill |
| **Long-context NVMe paging** | Disk-backed prompt marks (`marks/`) and expert cache streaming | Add 300K NVMe conversation/checkpoint paging and 512-token draft-head warm-up slicing |
| **Speculative drafting** | Native MTP block drafting and Gemma assistant drafter | Add curated 67.5K draft vocabulary, `DFlash2` drafter support and a long-context crossover guard |
| **Linux FastRPC reliability** | Basic graceful shutdown and `TORC_NPU_WAIT_S` timeout | Add `Unacc` CDSP memory-leak guards and hardened `SIGTERM` teardown checks |

## How the target engine splits work

On one box or two joined over USB4, the NPU handles large prompt batches (`TORC_NPU_PIPE=1`) while the CPU handles routed experts and writes replies with verified speculative drafting. Oversized models and deep histories page from NVMe.

```mermaid
flowchart LR
    P["Prompt (4K–300K tokens)"] --> S{"Two boxes over USB4?"}
    S -->|No| L1["Single node: all layers"]
    S -->|Yes| L2["Node A layers -> USB4 -> Node B layers"]
    L1 --> N["Hexagon NPU: whole-layer prompt overlap"]
    L2 --> N
    N --> D["Oryon CPU: SMMLA decode + MTP / DFlash2 verify"]
    M["NVMe SSD: expert & 300K context paging"] <--> D
    D --> O["Verified reply tokens"]
```

Upstream's complete Windows Snapdragon X measurements live in [PERFORMANCE.md](./PERFORMANCE.md) and [ACCURACY.md](./ACCURACY.md). Those figures are **not** copied here as Linux claims; Linux charts will be published only after bare-metal benchmarks finish on this fork.

## Build and check on Snapdragon X Linux

ARM64 Ubuntu Linux with Rust stable (`>= 1.85`, edition 2024; verified on `rustc 1.101.0`), `gcc`, `g++`, `cmake`, `pkg-config` and `git`. No model weights are required for the kernel tests.

```sh
git clone https://github.com/abliter8-ai/torc.git
cd torc
git checkout --detach 2fd4641a9eebc7d220362d248dda99dd83abcc96
cargo build --release --workspace
cargo test --release -p torc-kernels -- --test-threads=1
```

Release workspace build completes cleanly (`target/release/torc`, `torc-server`, `torc-run`, `torc-tune`, `npucheck`, `hwscan`). `torc-kernels` passes all 64 active tests across 3 binaries: `44 passed; 0 failed; 4 ignored` (unit), `2 passed; 0 failed; 0 ignored` (`gdn32`), `18 passed; 0 failed; 11 ignored` (`parity`). This checks CPU kernels and NPU guard logic only — not live NPU execution. [Check the source](https://github.com/abliter8-ai/torc/blob/2fd4641a9eebc7d220362d248dda99dd83abcc96/Cargo.toml)

## Convert a model and confirm the NPU ran

These commands are **verified in source** (`torc --help`, `GUIDE.md`, `SWITCHES.md`, `AGENTS.md`), pending full Linux end-to-end benchmarking in this fork. They require a compatible GGUF model, enough disk space for the converted `.torc` file, and [GenieX `v0.13.0` for Linux ARM64](https://github.com/qualcomm/GenieX/releases/tag/v0.13.0) (extracted so `libggml-base.so`, `libggml.so`, `libggml-hexagon.so` and `libggml-htp-v73.so` sit in the same directory) plus read/write access to `/dev/fastrpc-cdsp`.

```sh
# 1. Check compatibility, convert and verify byte-for-byte against the GGUF
./target/release/torc plan model.gguf
./target/release/torc convert-gguf model.gguf model.torc
./target/release/torc check model.torc
./target/release/torc check model.torc --against model.gguf

# 2. Smoke-test the Hexagon NPU backend before starting the server
export TORC_NPU_DIR=/path/to/geniex-cli-linux-arm64-v0.13.0/llama_cpp
export TORC_NPU=1
./target/release/npucheck model.torc

# 3. Serve with whole-layer NPU prompt overlap (stops cleanly on Ctrl+C / SIGTERM)
TORC_NPU_PIPE=1 ./target/release/torc-server model.torc 8080 auto 16384
```

A running server can silently fall back to CPU only. Check `GET http://127.0.0.1:8080/health` and confirm the response reports `"npu": "on"` (if not, read `"npu_why"`). Always stop with `Ctrl+C` or `SIGTERM` rather than `SIGKILL`, which on Linux can leave the Qualcomm FastRPC driver holding unreclaimed DSP memory until reboot.

## Support, upstream docs and licence

- **Issues and reports:** Open an issue in [abliter8-ai/torc](https://github.com/abliter8-ai/torc/issues) with the SoC, RAM, kernel version, commit SHA, model, exact flags, `GET /health` output and sanitised logs (strip credentials and private prompts).
- **Upstream reference:** Full upstream feature guide, desktop app, API reference, switches and Windows benchmarks are preserved in [docs/UPSTREAM_README.md](./docs/UPSTREAM_README.md), [GUIDE.md](./GUIDE.md), [SWITCHES.md](./SWITCHES.md), [FORMAT.md](./FORMAT.md), [TWO-BOX.md](./TWO-BOX.md), [EXPERT-CACHE.md](./EXPERT-CACHE.md), [VISION.md](./VISION.md), [PERFORMANCE.md](./PERFORMANCE.md) and [ACCURACY.md](./ACCURACY.md).
- **Contributions:** Follow [CONTRIBUTING.md](./CONTRIBUTING.md) and keep CPU paths bit-exact and tested with `cargo test --release -p torc-kernels -- --test-threads=1`.

ToRc is dual-licensed under **MIT** ([LICENSE-MIT](./LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](./LICENSE-APACHE)), keeping [NOTICE](./NOTICE) (`Copyright 2026 Rendeverance`, `https://github.com/Rendeverance/ToRc`). See [THIRD-PARTY-NOTICES.md](./THIRD-PARTY-NOTICES.md) and [THIRD-PARTY-LICENSES.md](./THIRD-PARTY-LICENSES.md) for upstream and dependency attributions (`ggml` / `llama.cpp`, Strata, `Qwen4Snap35B`, HexaDragon, Cephes, SageAttention, PowerInfer, MoE-Infinity and others). This repository ships no model weights; models retain their own licences.
