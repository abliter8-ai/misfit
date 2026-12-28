# Snapdragon X Purwa Multi-Node Hardware & Interconnect Engineering Reference

Historical measurements, bandwidth estimates, component timings, driver pitfalls, and topology selection rules for running large language models across **2-node** and **3-node** **Qualcomm Snapdragon X Purwa (`X1-26-100`, 32 GB LPDDR5X)** Linux clusters (`Ubuntu 26.04.1 ARM64`, kernel `7.3.6-omarchy-usb4`).

The measurements below predate the MISFIT rename. The 50.4 tokens/s TP=2 observation used a short reasoning-only output with speculative decoding. It does not establish a sustained answer rate. Bandwidth estimates are planning assumptions.

---

## 1. Per-Node Silicon Profile (Snapdragon X `X1-26-100`)

| Subsystem | Hardware Spec | Measured Effective Ceiling | Key Engineering Rule |
|---|---|---|---|
| **CPU (Oryon)** | 8 cores / 8 threads, 2.956 GHz, ARMv8.6-A (`I8MM`, `USDOT`, `BF16`/`BFMMLA`, `LSE`, `FP16`) | `~105–115 GB/s` practical multi-core STREAM (`~135 GB/s` LPDDR5X-8448 peak); `0` inner-loop register spills across 82 FITQ2 kernels with `-C target-cpu=oryon-1` + ThinLTO | Pin governor to `performance` (`schedutil` parks cores at 710 MHz between FastRPC bursts: `25.6 -> 29.5 tok/s` AND *lower* CPU utilisation). Use `MISFIT_DECODE_THREADS=7` so CPU 7 services USB4/NHI IRQs (`smp_affinity=0x80`). |
| **Memory (Unified LPDDR5X)** | 32 GB total (~30.7 GiB usable, 2 MiB THP supported) | Single-node active-weight bandwidth limit: `~110 GB/s / active_GB_per_tok`. `Q4_K+KLAY` 2 MiB THP (`MISFIT_KLAY_LARGE=1`) doubles decode speed vs raw FITQ2 | Reclaim dead pre-KLAY shadow pages (`madvise(MADV_DONTNEED)`); keep `>= 4–5 GiB` `MemAvailable` and `VmSwap=0` at full context. For 3-box `PP=3`, 96 GB aggregate RAM lets 100% of stage routed experts stay prewarmed in `Q4_K+KLAY` (~21–23 GiB RSS/box, 5.3–8.6 GiB free). |
| **Hexagon v73 NPU (CDSP)** | ~45 TOPS INT8 via FastRPC (`/dev/fastrpc-cdsp`) + `libggml-hexagon.so` (`v73`) | `~210–215 tok/s/box` effective NemoChonk prefill contribution (`617–623 tok/s` across 3 boxes = **96% scaling**); ~`1.75 GiB` max safe weights inside **2.0 GiB SMMU IOVA** (`domain_id 3`) | Ideal for compute-bound prompt ingestion (`n >= 32`, `MISFIT_BLOCK=1024`, dense projections + top-640 hot experts). Never use for single-token decode (`B=1` FastRPC dispatch latency > CPU `Q4_K+KLAY`). See §3 for mandatory FastRPC survival rules. |
| **Adreno X1-45 iGPU** | ~1.7 TFLOPS FP32, shares the same 135 GB/s LPDDR5X bus | Net negative when combined with Oryon + Hexagon NPU | **Leave idle for LLM serving.** Shares DDR bandwidth with Oryon + Hexagon without matching Hexagon INT8 TOPS or Oryon low-latency dispatch; concurrent iGPU kernels cause LPDDR5X memory-controller contention and slow end-to-end throughput. |
| **NVMe SSD** | Local PCIe Gen4 NVMe (~512 GB) | `~1–3 GB/s` sequential read; `12×–20.6×` prefix-cache restore vs cold prefill (`41.7 s -> 2.02 s` on 22K Hermes; `5.64 s -> 0.47 s` across full restart) | Always replicate `.torc` weights locally on every node (3-box boot drops `150.5 s -> 72.9 s`). Use `MISFIT_NEMO_DISK_MARKS=1` for persistent cross-session prefix caching. |

---

## 2. Network Interconnect Timings (Measured Bare-Metal)

| Link | Hardware & Driver | Measured RTT | Measured Bandwidth | Best Role | Hard Anti-Patterns |
|---|---|---:|---:|---|---|
| **2-Rail USB4 RDMA** | Rear USB4 host router (`15600000.usb4`), passive USB4 cable, patched `thunderbolt.ko` (`clx=0 dma_priority=7 dma_weight=15`) + `thunderbolt_ibverbs 0.3.4` (`native_tx_max_inflight=32`) | **~0.08 ms** (`< 100 µs`) | **~1.8–2.4 GB/s** bidirectional across `usb4_rdma0` + `usb4_rdma1` | **Tensor Parallel (`TP=2`)** all-reduces AND **Pipeline Parallel (`PP`)** hop 1 (`ctrl` + `stage carry` + `ack` + `reply` + `logits`) | Do **not** mix Wi-Fi TCP control commands with USB4 RDMA data transfers (use 100% credit-controlled RDMA). Note: the front USB-C port on Purwa mini PCs is USB 3.2 only — only the rear port supports USB4/XDomain RDMA. |
| **Wired 1GbE** | `enP5p1s0` (`r8169`), `SO_BUSY_POLL + TCP_NODELAY + TCP_QUICKACK` | **0.234 ms** | **117.7 MB/s** sustained TCP | **Pipeline Parallel (`PP=3`)** hop 2 (`node1 <-> node2`), where each 5-token verify stage carry is only `90 KB` (`~0.76 ms`) | **Never** ship full 131K-vocab `f32` logits (`5 × 131K × 4B = 2.62 MB` = **22.4 ms/pass**!). Always enable `MISFIT_PP_LOGITS_TOPK=512` (`20 KB` = **0.17 ms/pass**, `+25–35%` sampled decode). Never use 1GbE for `TP` all-reduces (`28–80` syncs/tok). |
| **Wi-Fi 7 (`ath12k`)** | `wlP4p1s0` | **2–24 ms** (spikes to `20–24 ms` under load!) | Variable | Management / SSH / Tailscale only | **Never put ANY inference traffic (even 16-byte control packets) on Wi-Fi.** Removing Wi-Fi TCP control packets from `PP=3` cut draft latency from `38–63 ms -> 8.9–13.9 ms` and verify from `93–102 ms -> 75–85 ms`. |

---

## 3. Hexagon v73 NPU & Linux FastRPC Survival Rules

Every one of these rules comes from a hard-won failure observed on live Snapdragon X Linux hardware:

1. **SMMU IOVA Ceiling is ~2.0 GiB (`domain_id 3`):**
   - Budget `MISFIT_NPU_MAX_MB=1800` (~`1,672–1,753 MiB` weights), `MISFIT_NPU_BUF_MB=128`, and **do not** override `GGML_HEXAGON_MBUF` (leave MISFIT's Linux default `256,256` intact; setting `64,64` causes `fastrpc_mmap` failures on 1024-token `62.4 MiB` warmup graphs).
2. **Never run as `root`:**
   - `/dev/fastrpc-cdsp-secure` is `crw------- root:root` while `/dev/fastrpc-cdsp` is `crw-rw---- root:fastrpc`. Running as `root` lets `libcdsprpc.so` open the secure device/context bank, which trips `fastrpc_mmap` at ~1.6 GiB. Always run as an unprivileged user in group `fastrpc` with `LimitMEMLOCK=infinity` (for RDMA `ibv_reg_mr`).
3. **Never `SIGKILL` a FastRPC process (`SendSIGKILL=no`):**
   - Abrupt process death leaves `qcom,fastrpc-cb` DMA-buf `unmmap` errors in `dmesg`, leaking SMMU IOVA until reboot. Always stop with `SIGTERM` and allow `TimeoutStopSec=45`.
4. **Isolate CDSP context banks (no orphaned NPU daemons):**
   - Verify `fuser -v /dev/fastrpc*` is empty before starting MISFIT. Legacy/orphaned NPU helper daemons (e.g., `npud`) squat on `compute-cb@1..2`, consuming ~2.9 GiB RAM and shrinking the remaining IOVA window.
5. **Handle transient `0x72` session-open errors:**
   - Back-to-back restarts occasionally return FastRPC error `0x72` on the first open. MISFIT's built-in `8×1s` CDSP open retry absorbs this cleanly (`10/10` start/stop soak PASS, 0 faults).
6. **Use `GGML_HEXAGON_POWER_MODE=burst`:**
   - Avoids Purwa CDSP `sleep_statsi.c:537` SSR crashes on session close while holding peak HTP clocks.

---

## 4. Choosing 2-Node `TP=2` vs 3-Node `PP=3` for Future Models

| Dimension | 2-Node `TP=2` (USB4 RDMA) | 3-Node `PP=3` (USB4 RDMA + Wired 1GbE) |
|---|---|---|
| **Usable Cluster RAM** | 64 GB (`~61 GiB` usable) | **96 GB (`~92 GiB` usable)** |
| **Prefill Scaling** | `~280 tok/s` (2× NPU + RDMA all-reduces every layer) | **`617–623 tok/s` (`2.2×–2.4×` faster**, 3× NPU, zero intra-stage syncs, `599.5 tok/s` @ 124K) |
| **Single-stream generation** | 25.0 tokens/s plain. The short 50.4 run used MTP=4. | Greedy 23.2–29.5 tokens/s stock or 27.7–37.2 with a sidecar. Sampled 17.6–20.8 at temperature 0.2. |
| **Multi-Stream Decode (`c=4..8`)** | `55.7` HTTP / `64.2` CLI agg tok/s (`B=8`, 0-ULP parity) | `41.1 agg tok/s` (`c=4`, overlaps all 3 stages concurrently) |
| **Best Model Fit** | Models `<= 40 GiB` active/cached footprint where single-user generation speed matters most | **Large MoEs (`60B–120B`) or long-context coding/RAG agents** where `>500 tok/s` prefill and 100% expert residency matter most |

### Decode Bandwidth Sanity Formula (For Sizing Any New Model on Purwa)

$$\text{Raw } B=1 \text{ plain decode ceiling} \approx \frac{\text{Effective Bandwidth}}{\text{Active Params (B)} \times \text{Bytes/Param}}$$

- **1 active box (`PP=3` sequential `B=1`):** `~110 GB/s / (7B × 0.56 B) ≈ 28 tok/s` plain bandwidth estimate (measured: `23.25 tok/s` plain, `27–37 tok/s` with `MTP=4`).
- **2 parallel boxes (`TP=2`):** `~220 GB/s / (7B × 0.56 B) ≈ 56 tok/s` plain bandwidth estimate before RDMA syncs (measured: `25.0 tok/s` plain, `31.6–50.4 tok/s` with `MTP=4`).
- **Speculative depth sweet spot on `PP=3`:** `MTP=4` beat `MTP=6` (`25.9–37.2` vs `19.6–21.1 tok/s`) because verifying 7 tokens through all 40 layers sequentially adds ~20–30 ms per pass while drafts 5–6 rarely accept.
- **Weight precision & MTP acceptance:** On BreadChonk v4.0 hybrid trunk overrides, `Q5_K` (`MISFIT_OVERRIDE_HQ=q5_k`) preserved `76–78%` MTP acceptance vs `45–48%` at `Q4_K`, more than offsetting its slightly higher byte cost.

---

## 5. Linux vs Windows on ARM: What Transfers and What Does Not

The Snapdragon cluster measurements here used **Ubuntu ARM64 Linux**. Because upstream `Rendeverance/ToRc` also targets **Windows on ARM (`aarch64-pc-windows-msvc`)**, the table below separates what transfers directly to Windows from what is strictly Linux-specific.

### What Transfers Directly to Windows on ARM

| Capability | Windows on ARM Status | Notes |
|---|---|---|
| **Core Rust engine & ARMv8.6 CPU kernels** | **Transfers** | FITQ 2.0 loader, zero-spill `I8MM`/`USDOT`/`BFMMLA` kernels, `Q4_K+KLAY`, fused NEON Hyper-Connections, and `SMMLA` Lightning Indexer are standard Rust + ARM64 intrinsics (`aarch64`). |
| **`NemoChonk-Nano 95B` + BreadChonk sidecar + MTP** | **Transfers** | Full hybrid architecture, `MISFIT_OVERRIDE_FILE` + `MISFIT_OVERRIDE_HQ=q5_k`, native `blk.40` MTP + suffix drafting, `0-ULP` continuous batching, and `MISFIT_NEMO_DISK_MARKS=1` persistent NVMe prefix marks are OS-agnostic. |
| **3-node `PP=3` linear-chain TCP + top-512 logits** | **Transfers (`MISFIT_TP_RDMA=0`)** | `MISFIT_TP_WORLD=3`, `MISFIT_TP_MODE=pipe`, `MISFIT_PIPE_SPLIT=14,27`, and `MISFIT_PP_LOGITS_TOPK=512` run over standard TCP sockets (`TCP_NODELAY`) over Windows USB4 Networking (`Thunderbolt Networking`) or wired 1GbE. |
| **Hexagon v73 NPU acceleration** | **Transfers (often simpler on Windows)** | Uses Windows `ggml-hexagon.dll` / QNN HTP (`MISFIT_NPU=1`). Windows avoids Linux's **2.0 GiB FastRPC SMMU IOVA cap** (upstream Windows defaults to `MISFIT_NPU_BUF_MB=0`, single buffer, `MISFIT_NPU_MAX_MB=0`), so Windows nodes can potentially map even more hot experts onto the NPU without hitting `fastrpc_mmap` limits. |
| **Silicon & topology rules (CPU, LPDDR5X, iGPU, NVMe)** | **Transfers** | The Oryon bandwidth formula (`~110 GB/s/box`), `MTP=4` > `MTP=6` on `PP=3`, leaving the Adreno X1-45 iGPU idle during LLM serving, keeping Wi-Fi off the inference path, and replicating `.torc` weights to local NVMe are hardware truths independent of OS. |

### What Does NOT Transfer to Windows (Linux-Only in This Fork)

| Component | Why It Is Linux-Only | Windows Equivalent / Impact |
|---|---|---|
| **2-Rail Native USB4 RDMA (`vendor/thunderbolt-ibverbs/`, `MISFIT_TP_RDMA=1`)** | `thunderbolt_ibverbs.ko`, the patched `thunderbolt.ko`, `rdma-core` `usb4_rdma`, and `libibverbs` are Linux kernel/userspace RDMA infrastructure. Windows has no `libibverbs` / USB4 Verbs driver. | Must set `MISFIT_TP_RDMA=0` and fall back to **Windows USB4 TCP Networking** or wired Ethernet. Because TCP has higher per-sync latency than `0.08 ms` USB4 RDMA, **`TP=2` (28–80 all-reduces/token) suffers disproportionately on Windows — strongly prefer `PP=2` or `PP=3` on Windows.** Also watch for the Windows USB4 network adapter TCP checksum-offload bug noted in [`TWO-BOX.md`](../TWO-BOX.md) (disable checksum offload on the USB4 adapter or verify transfers). |
| **Host tuning & cluster bundle (`deploy/snapdragon-cluster/`)** | Linux-specific: `modprobe.d` (`thunderbolt.ko` `clx=0 dma_priority=7 dma_weight=15`), `snap-usb4-bringup.sh` (`xhci-hcd` unbind), `snap-memlat.service` (`scmi_qcom_memlat_devfreq`), `cpufreq` `performance` governor, `/proc/irq/*/smp_affinity`, and `systemd` rank units. | Use Windows Power Plans ("Best Performance"), Windows Service / Task Scheduler units, and native Windows USB4/Qualcomm drivers. |
| **Linux virtual memory & socket tuning** | `MISFIT_FITQ2_DENSE_DROP_SRC=1` (`madvise(MADV_DONTNEED)` shadow-page reclaim), Linux 2 MiB THP (`MADV_HUGEPAGE`), and `SO_BUSY_POLL` / `TCP_QUICKACK` (`#[cfg(target_os = "linux")]`) do not exist on Windows. | Windows uses `VirtualAlloc` large pages (`SeLockMemoryPrivilege`, `MISFIT_LARGE_PAGES=1` default), `MISFIT_PIN=1` thread pinning by default, `MISFIT_TIMER_1MS` for 1 ms wait resolution, and `MISFIT_MAPLESS` to avoid Windows mapped-file read stalls. |
| **Linux FastRPC survival workarounds (§3)** | Non-root `fastrpc` group isolation (`/dev/fastrpc-cdsp-secure`), `SendSIGKILL=no` DMA-buf SMMU leak guard, `GGML_HEXAGON_MBUF=256,256`, `MISFIT_NPU_MAX_MB=1800`, and `GGML_HEXAGON_POWER_MODE=burst` (Purwa `sleep_statsi.c:537` SSR workaround) are specific to the Linux Qualcomm FastRPC kernel driver. | Not required on Windows QNN/FastRPC, though graceful shutdown (`Ctrl-C` / clean service stop) and avoiding concurrent NPU daemons remain good operational practice. |
