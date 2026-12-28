# Snapdragon X Linux Cluster Deployment Bundle (2-Node USB4 RDMA & 3-Node Hybrid PP=3)

These examples preserve the pre-rename ToRc service names, environment paths and binaries used by the Snapdragon control. MISFIT ships compatible commands. The measurements below are historical. The control ran across two or three **32 GB Qualcomm Snapdragon X Purwa (`X1-26-100`)** mini PCs on Ubuntu ARM64 (`7.3.6-omarchy-usb4`).

## Topology Overview

```text
  2-Node Tensor Parallel (TP=2) — 279.8 prompt tokens/s at 46K, 49/49 batch comparisons exact
  ┌──────────────────────────┐    2-rail USB4 RDMA (0.08 ms, ~2 GB/s)    ┌──────────────────────────┐
  │ Node 0 (Rank 0, :8091)   │ ◄═══════════════════════════════════════► │ Node 1 (Rank 1, worker)  │
  │ dummy0: <node-a-cidr>    │     usb4_rdma0 + usb4_rdma1               │ dummy0: <node-b-cidr>    │
  └──────────────────────────┘                                           └──────────────────────────┘

  3-Node Linear-Chain Pipeline Parallel (PP=3) — 617.3–621.4 prompt tokens/s at 46K, 96 GB total
  ┌──────────────────────────┐   2-rail USB4 RDMA    ┌──────────────────────────┐   Wired 1GbE (0.23 ms)   ┌──────────────────────────┐
  │ Node 0 (Rank 0, :8091)   │ ◄═══════════════════► │ Node 1 (Rank 1, worker)  │ ◄──────────────────────► │ Node 2 (Rank 2, tail)    │
  │ Layers 0..14 + NPU       │  zero-Wi-Fi credit    │ Layers 14..27 + NPU      │  117.7 MB/s TCP          │ Layers 27..40 + head+MTP │
  │ dummy0: <node-a-cidr>    │  RDMA ctrl+carry+ack  │ dummy0: <node-b-cidr>    │  MISFIT_PP_LOGITS_TOPK=512 │ + NPU, local NVMe copy   │
  └──────────────────────────┘                       └──────────────────────────┘                          └──────────────────────────┘
```

## Quick Install

1. **Build and install `thunderbolt_ibverbs` + patched `thunderbolt.ko` + `rdma-core` `usb4_rdma` provider** on Nodes 0 and 1 (see [`vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md`](../../vendor/thunderbolt-ibverbs/ABLITER8-NOTES.md)).
2. **Install modprobe rules on Nodes 0 and 1:**
   ```sh
   sudo cp modprobe.d/99-ip-rdma-tb.conf modprobe.d/99-ip-rdma-tbnet-blacklist.conf /etc/modprobe.d/
   ```
3. **Install bring-up scripts and base systemd services:**
   ```sh
   sudo install -m 755 scripts/snap-usb4-bringup.sh scripts/snap-usb4-rdma-up.sh /usr/local/sbin/
   sudo cp systemd/snap-memlat.service systemd/snap-cpu-performance.service /etc/systemd/system/
   # On USB4 RDMA nodes (Nodes 0 and 1):
   sudo cp systemd/snap-usb4.service systemd/snap-usb4-rdma.service /etc/systemd/system/
   echo 'RDMA_CIDR=<node-cidr>' | sudo tee /etc/default/snap-usb4-rdma   # use the corresponding CIDR on the peer node
   sudo systemctl daemon-reload
   sudo systemctl enable --now snap-memlat.service snap-cpu-performance.service snap-usb4.service snap-usb4-rdma.service
   ```
4. **Verify RDMA and FastRPC before starting MISFIT:**
   ```sh
   # Lenovo Purwa Mini only. Expect about 350 MHz on both USB4 clocks.
   sudo grep -E 'gcc_(usb4_0_master|aggre_usb4_0_axi)_clk ' /sys/kernel/debug/clk/clk_summary
   ibv_devices                 # Expect: usb4_rdma0 and usb4_rdma1 (Nodes 0 & 1)
   ls -la /dev/fastrpc-cdsp    # Expect: crw-rw---- root fastrpc (all 3 nodes)
   fuser -v /dev/fastrpc*      # Expect: empty (no stale/orphaned NPU daemons)
   ```
5. **Replicate `.torc` weights to local NVMe on all nodes** (cuts 3-box boot from `150.5 s` network-streamed to `72.9 s`), copy `env/nemochonk-pp3.env.example` to `/etc/torc/nemochonk-pp3.env`, adjust paths/IPs, and enable the rank units in `systemd/pp3/`.

## Critical Operational Rules

- **Never run MISFIT as `root`:** `root` can open `/dev/fastrpc-cdsp-secure`, which hits a smaller SMMU IOVA window and fails `fastrpc_mmap`. Always run as an unprivileged user in group `fastrpc` with `LimitMEMLOCK=infinity`.
- **Never set `SendSIGKILL=yes`:** Sending `SIGKILL` to a FastRPC process can leak CDSP SMMU IOVA mappings until reboot. Keep `KillSignal=SIGTERM`, `TimeoutStopSec=45`, `SendSIGKILL=no`.
- **Keep `GGML_HEXAGON_MBUF` at MISFIT's Linux default (`256,256`):** Overriding to `64,64` causes `fastrpc_mmap` failures on 1024-token warmup graphs (`62.4 MiB` scratch).
- **Keep Wi-Fi off the data path:** Even 20-byte control messages over Wi-Fi (`20–24 ms` RTT jitter) wreck speculative decode latency. Use USB4 RDMA (`0.08 ms`) on hop 1 and wired 1GbE (`0.23 ms`) on hop 2.

See [`docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md`](../../docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md) for measured CPU, NPU, iGPU, memory, and interconnect timings to guide future 2-node and 3-node model ports.

> **Linux-only deployment bundle:** Everything in `deploy/snapdragon-cluster/` and `vendor/thunderbolt-ibverbs/` is specific to ARM64 Linux (`thunderbolt_ibverbs`, `libibverbs`, `modprobe.d`, `scmi_qcom_memlat_devfreq`, `systemd`, and Linux FastRPC). On **Windows on ARM**, skip this bundle and run `PP=2`/`PP=3` over TCP (`MISFIT_TP_RDMA=0`) using Windows USB4 Networking or wired Ethernet — see [Linux vs Windows on ARM](../../docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md#5-linux-vs-windows-on-arm-what-transfers-and-what-does-not).
