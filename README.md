**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![abliter8-ai/torc on Snapdragon X Linux. The Hexagon NPU reads prompts while the Oryon CPU writes replies across 1, 2 or 3 Snapdragon X mini PCs over USB4 RDMA and wired 1GbE.](./docs/abliter8/hero.png)

# ToRc (abliter8 Snapdragon Linux Fork)

Run 35B–95B mixture-of-experts language models at **600+ tok/s prompt reading** across **32 GB Snapdragon X mini PCs** under Linux — without a discrete GPU. This fork builds on [Rendeverance/ToRc](https://github.com/Rendeverance/ToRc) (`v0.1.18`) and diverges substantially from upstream with native FITQ 2.0 ARMv8.6 kernels, `NemoChonk-Nano 95B` support, 2-rail native USB4 RDMA Tensor Parallel (`TP=2`), 3-node hybrid Pipeline Parallel (`PP=3`), vendored `thunderbolt_ibverbs` kernel/userspace RDMA tooling, and Linux FastRPC hardening.

[Source code](https://github.com/abliter8-ai/torc) · [Upstream Rendeverance/ToRc](https://github.com/Rendeverance/ToRc) · [Cluster Deployment Bundle](./deploy/snapdragon-cluster/README.md) · [Hardware & Interconnect Reference](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) · [Vendored USB4 RDMA](./vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md) · [SWITCHES.md](./SWITCHES.md) · [RESULTS.md](./RESULTS.md) · [TWO-BOX.md](./TWO-BOX.md)

## Who this fork is for

You run large local language models on **32 GB Qualcomm Snapdragon X Purwa (`X1-26-100`)** mini PCs under Ubuntu ARM64 Linux and want fast long-context prompt ingestion (**prefill**) and verified speculative decoding across one, two, or three low-power boxes.

**More intelligence. less silicon.** Each Snapdragon X mini PC pairs an 8-core Oryon CPU (`~110 GB/s` effective LPDDR5X bandwidth) with a Hexagon v73 NPU (`~45 TOPS` INT8). Joining two boxes over native 2-rail USB4 RDMA (`0.08 ms` RTT) or three boxes in a hybrid USB4 RDMA + wired 1GbE pipeline turns three 32 GB mini PCs into a 96 GB unified inference cluster capable of running a 95B MoE model at **617–623 tok/s** cold prefill through **124K context** while preserving **95.0% (38/40)** on the frozen 16K 4×10 quality suite.

## How this fork diverges from upstream `v0.1.18`

| Capability | Upstream `Rendeverance/ToRc` (`v0.1.18`) | `abliter8-ai/torc` (Snapdragon Linux Fork) |
| --- | --- | --- |
| **FITQ 2.0 format & zero-spill ARM64 kernels** | Not supported | Native FITQ 2.0 loader + ARMv8.6 `I8MM`/`USDOT` kernels (`82/82` symbols audited at **0 inner-loop FP/NEON spills** via [`scripts/check-fitq2-spills.py`](./scripts/check-fitq2-spills.py)) + runtime `Q4_K+KLAY` 2 MiB THP dense/expert cache with shadow-page reclaim |
| **`NemoChonk-Nano 95B` hybrid MoE-Mamba architecture** | Not supported | Full support for 3-stream Hyper-Connections (fused NEON `f32`), 32 rank-3 Householder GDP layers (`BFMMLA` prefill), 8 NoPE MQA layers with `SMMLA` Lightning Indexer (`top_k=2048`), 28 latent-768 MoE layers (512 experts, top-10), native `blk.40` MTP drafting, and optional BF16 trunk override sidecars (`TORC_OVERRIDE_FILE`, e.g. BreadChonk v4.0) |
| **2-box native USB4 RDMA Tensor Parallel (`TP=2`)** | Windows USB4 TCP `pipe` only | Native `libibverbs` 2-rail USB4 RDMA (`usb4_rdma0` + `usb4_rdma1`, `~0.08 ms` RTT, `~2 GB/s`), adaptive NPU FFN/MQA sharding, Q4/Q8 wire compression, and `0-ULP` continuous batching parity (`49/49` exact) |
| **3-box hybrid linear-chain Pipeline Parallel (`PP=3`)** | Not supported | 3-rank linear chain (`TORC_TP_WORLD=3`, `TORC_TP_MODE=pipe`, `TORC_PIPE_SPLIT=14,27`) using credit-controlled zero-Wi-Fi 2-rail USB4 RDMA (`rank0 <-> rank1`) + wired 1GbE (`rank1 <-> rank2`), all 3 Hexagon NPUs with 640 hot experts each, 100% prewarmed stage experts, and `TORC_PP_LOGITS_TOPK=512` sampled logit compression (`2.62 MB -> 20 KB`) |
| **Vendored USB4 RDMA & cluster interconnect stack** | External / not included | Vendors [`vendor/thunderbolt-ibverbs/`](./vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md) (`v0.3.4`, GPL-2.0) kernel module, `rdma-core` `usb4_rdma` provider, `thunderbolt.ko` kernel patches, and full [`deploy/snapdragon-cluster/`](./deploy/snapdragon-cluster/README.md) systemd/modprobe/bring-up configs |
| **Linux Hexagon NPU & FastRPC hardening** | Basic Linux support | `8×1s` CDSP session-open retry (`0x72` recovery), `GGML_HEXAGON_POWER_MODE=burst` (avoids Purwa SSR crash), `256,256` Linux MBUF default, non-root `fastrpc` group & `SendSIGKILL=no` systemd discipline (`10/10` start/stop soak PASS) |
| **Cross-session NVMe prefix caching** | Disk prompt marks | Persistent NVMe prompt marks (`TORC_NEMO_DISK_MARKS=1`) delivering `12×–20.6×` restore speedup across restarts and cross-session agent runs |

## Verified bare-metal Snapdragon X Linux benchmarks

Measured on **Qualcomm Snapdragon X `X1-26-100` (32 GB LPDDR5X each, Ubuntu 26.04.1 ARM64, kernel `7.3.6-omarchy-usb4`)** with Oryon native ThinLTO builds and Hexagon v73 NPUs (`VmSwap = 0`).

| Configuration | Hardware | Cold Prefill (tok/s) | Decode (tok/s) | Concurrency | Quality & Reliability |
| --- | --- | --- | --- | --- | --- |
| **NemoChonk-Nano 95B FITQ 2.0 `1.90bpw` (`PP=3`)** | 3× 32 GB Purwa (USB4 RDMA + 1GbE, 3× NPU) | **617.3 / 619.2 / 621.4** (3 warm 46K reps; **623.3** peak; **609.6** @ 96K; **599.5** @ 124K) | **23.2–29.5** greedy stock (**23.6–37.7** w/ BreadChonk `Q5_K` sidecar); **23.4–26.1** sampled `temp=0.2` (`TORC_PP_LOGITS_TOPK=512`) | **41.14 agg** @ `c=4` (`TORC_SLOTS=4`, 32K/slot) | **38/40 (95.0%)** stock / **35/40 (87.5%)** BreadChonk `Q5_K` on frozen 16K 4×10 (`4/4` strict tools), 100% NIAH @ 124K, **10/10** CDSP soak PASS, `72.9 s` boot, `90.5 s` auto-rejoin |
| **NemoChonk-Nano 95B FITQ 2.0 `1.90bpw` (`TP=2`)** | 2× 32 GB Purwa (2-rail USB4 RDMA, 2× NPU) | **281.3** (22K) / **279.8** (46K) / **263.9** (96K) / **256.7** (124K) | **31.6–50.4** greedy (`MTP=4`: math 45.1, code 43.1, JSON 50.4) | **64.21 CLI / 55.68 HTTP agg** @ `B=8` (**49/49 `0-ULP`** parity) | 100% NIAH @ 124K, **20.6×** cross-session NVMe restore (`41.7 s -> 2.02 s`) |
| **Qwen4-35B-A3B FITQ 2.0 `4.0bpw`** | 1× 32 GB Purwa (1× NPU) | **273.7** (5.4K) / **292.8** (17.3K) | **23.56** greedy (`MTP`) | — | Companion `IQ3_XXS`: **392.3** (11K) / **334.8** (32K) pp, **36.84** tg, 100% needle recall |

**Trade-off between 2-box `TP=2` and 3-box `PP=3`:** `TP=2` streams active weights across two LPDDR5X buses in parallel (`~220 GB/s`), giving higher single-user greedy decode (`31–50 tok/s`) at `~280 tok/s` prefill. `PP=3` runs three Hexagon NPUs with zero intra-stage syncs (`617–623 tok/s` prefill, **2.2×–2.4× faster** than `TP=2`) and fits 100% of stage experts in 96 GB unified RAM with `5.3–8.6 GiB` free per node, while single-stream decode is sequential across the three stages (`~23–37 tok/s`). See [`docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md`](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) for the full CPU, NPU, iGPU, and interconnect timing analysis.

## How the 3-box pipeline splits work

```mermaid
flowchart LR
    P["Prompt (4K–128K tokens)"] --> R0["Rank 0: Layers 0..14\nHexagon NPU (640 hot experts)\nOryon CPU (Q4_K+KLAY)"]
    R0 <-->|"2-rail USB4 RDMA\n0.08 ms · ~2 GB/s\n(zero Wi-Fi)"| R1["Rank 1: Layers 14..27\nHexagon NPU (640 hot experts)\nOryon CPU (Q4_K+KLAY)"]
    R1 <-->|"Wired 1GbE\n0.23 ms · 117.7 MB/s\ntop-512 sampled logits"| R2["Rank 2: Layers 27..40\nlm_head + blk.40 MTP\nHexagon NPU (640 hot experts)"]
    R2 --> O["Verified tokens (MTP d=4 + suffix draft)"]
    NV["Local NVMe per node\n.torc weights + prefix marks"] -.-> R0
    NV -.-> R1
    NV -.-> R2
```

## Build and test on Snapdragon X Linux

Requires Ubuntu ARM64 Linux (`>= 24.04`), Rust stable (`>= 1.85`, edition 2024), `gcc`, `g++`, `cmake`, `pkg-config`, and `libibverbs-dev` (for USB4 RDMA builds).

```sh
git clone https://github.com/abliter8-ai/torc.git
cd torc

# Build Oryon-native ThinLTO release binaries (executed & verified on Snapdragon X X1-26-100)
RUSTFLAGS="-C target-cpu=oryon-1" cargo build --release --bin torc-server --bin torc-run

# Verify zero inner-loop FP/NEON spills across all 82 ARM64 FITQ2 symbols
python3 scripts/check-fitq2-spills.py target/release/torc-server

# Run transport, two-stage output head, and switch-documentation tests
cargo test -p torc-model --lib runtime::tp::tests
cargo test -p torc-model --lib lm_head_2s_exact_matches_full_argmax
cargo test -p torc-model --test switches
```

## Deploy a 2-node or 3-node Snapdragon X cluster

1. **Install the vendored USB4 RDMA stack** on Nodes 0 and 1 using [`vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md`](./vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md).
2. **Install the modprobe, USB4 bring-up, memory governor, CPU governor, and systemd units** from [`deploy/snapdragon-cluster/README.md`](./deploy/snapdragon-cluster/README.md).
3. **Confirm live NPU and RDMA readiness** before serving:
   - `ibv_devices` lists `usb4_rdma0` and `usb4_rdma1` on Nodes 0 and 1.
   - `GET http://<rank0>:8091/health` reports `{"status":"ok","npu":"on"}`.
   - Run ToRc as an unprivileged user in group `fastrpc` with `LimitMEMLOCK=infinity` (never `root`, which can open `/dev/fastrpc-cdsp-secure` and trip `fastrpc_mmap`), and always stop with `SIGTERM` (`SendSIGKILL=no`).

## Linux vs Windows on ARM

This fork is built and verified on **Ubuntu ARM64 Linux**, while preserving upstream Windows on ARM compatibility for the core engine:

- **Transfers cleanly to Windows on ARM:** FITQ 2.0 zero-spill ARMv8.6 CPU kernels, `NemoChonk-Nano 95B`, BreadChonk BF16 overrides, native `blk.40` MTP drafting, `0-ULP` batching, NVMe prefix marks, `TORC_PP_LOGITS_TOPK=512`, Hexagon v73 NPU acceleration (Windows even avoids Linux's 2.0 GiB FastRPC SMMU IOVA cap), and **3-node `PP=3` over TCP (`TORC_TP_RDMA=0`)** using Windows USB4 Networking or wired 1GbE.
- **Linux-only (does NOT transfer to Windows):** Native 2-rail USB4 RDMA (`vendor/thunderbolt-ibverbs/`, `libibverbs`, `TORC_TP_RDMA=1`), the `deploy/snapdragon-cluster/` kernel/modprobe/systemd/memlat/IRQ-pinning bundle, Linux `madvise(MADV_DONTNEED)` / `SO_BUSY_POLL` / `TCP_QUICKACK` paths, and the Linux FastRPC workarounds (`fastrpc` group, `TORC_NPU_MAX_MB=1800`, `SendSIGKILL=no`). Without native USB4 RDMA on Windows, prefer **Pipeline Parallel (`PP=2`/`PP=3`)** over `TP=2`.

See [Section 5 of the Hardware & Interconnect Reference](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md#5-linux-vs-windows-on-arm-what-transfers-and-what-does-not) for the full side-by-side matrix.

## Support, upstream docs and licences

- **Issues and reports:** Open an issue in [abliter8-ai/torc](https://github.com/abliter8-ai/torc/issues) with SoC, RAM, kernel version, commit SHA, model, exact env flags, `GET /health` output, and sanitised logs.
- **Documentation index:** [Cluster Deployment](./deploy/snapdragon-cluster/README.md) · [Hardware & Interconnect Reference](./docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) · [RESULTS.md](./RESULTS.md) · [SWITCHES.md](./SWITCHES.md) · [TWO-BOX.md](./TWO-BOX.md) · [GUIDE.md](./GUIDE.md) · [FORMAT.md](./FORMAT.md) · [EXPERT-CACHE.md](./EXPERT-CACHE.md) · [Upstream README archive](./docs/UPSTREAM_README.md).
- **Licences:** ToRc is dual-licensed under **MIT** ([LICENSE-MIT](./LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](./LICENSE-APACHE)), keeping [NOTICE](./NOTICE) (`Copyright 2026 Rendeverance`). The vendored kernel/RDMA driver in [`vendor/thunderbolt-ibverbs/`](./vendor/thunderbolt-ibverbs/LICENSE) is licensed separately under **GPL-2.0** (`hellas-ai/thunderbolt-ibverbs`); ToRc itself links dynamically against standard `libibverbs`. See [THIRD-PARTY-NOTICES.md](./THIRD-PARTY-NOTICES.md) and [THIRD-PARTY-LICENSES.md](./THIRD-PARTY-LICENSES.md) for all attributions. This repository ships no model weights.
