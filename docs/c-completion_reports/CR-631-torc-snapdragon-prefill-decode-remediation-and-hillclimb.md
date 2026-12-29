---
id: CR-631
title: "Snapdragon X Prefill & Decode Remediation, 3-Box PP=3 Hill-Climb, and Post-Cutover Addendum"
date: 2026-12-28
status: complete
slug: torc-snapdragon-prefill-decode-remediation-and-hillclimb
repos:
  - abliter8-ai/misfit (pre-rename abliter8-ai/torc; commits 3ce57ce9a27f2897e975e16877500aad5fe760c8, 921dfdf)
hosts:
  - "Node 0 (Snapdragon X Purwa X1-26-100, 32 GB LPDDR5X, Oryon 8C + Hexagon v73 NPU — PP=3 rank 0)"
  - "Node 1 (Snapdragon X Purwa X1-26-100, 32 GB LPDDR5X, Oryon 8C + Hexagon v73 NPU — PP=3 rank 1)"
  - "Node 2 (Snapdragon X Purwa X1-26-100, 32 GB LPDDR5X, Oryon 8C + Hexagon v73 NPU — PP=3 rank 2)"
---

# CR-631 — Snapdragon X Prefill & Decode Remediation, 3-Box PP=3 Hill-Climb, and Post-Cutover Addendum

> **Note:** Public, PII-scrubbed historical completion report (pre-rename ToRc measurements). Private hostnames, IPs, paths, and internal fleet-orchestration references have been removed or normalized.

- **Date:** 2026-12-28
- **Status:** Complete (3-box `PP=3` deployed across Node 0 + Node 1 + Node 2)
- **Pinned Engine Commit:** [`3ce57ce`](https://github.com/abliter8-ai/misfit/commit/3ce57ce9a27f2897e975e16877500aad5fe760c8) (`gitleaks protect --staged -v`: 0 leaks; 22 files changed)
- **Verified Release Binaries (byte-identical across Node 0, Node 1, Node 2):**
  - `torc-server` — `sha256: 0faf05fc19a9e11da9ce6f536b62eed268fc0479aedb1fb0f014450475886182` (**82/82 ARM64 FITQ2 symbols: 0 inner-loop FP/NEON spills**)
  - `torc-run` — `sha256: e257d074b000c8121f661f9510543559ddc2cf45c852462980d21d2cbbe4abc0` (**82/82 ARM64 FITQ2 symbols: 0 inner-loop FP/NEON spills**)
  - Unit tests PASS: `runtime::tp::tests` (`4/4` including `tcp_loopback_pp3_linear_chain`) and `the_doc_lists_what_the_code_reads` (`PASS`).

---

## Executive Summary

This pass audited [CR-626](./CR-626-torc-snapdragon-fitq2-usb4-port.md), closed prefill/decode/batching/reliability gaps on the Snapdragon X Purwa (`X1-26-100`, 32 GB LPDDR5X, Oryon 8C + Hexagon v73 NPU) nodes, and scaled NemoChonk-Nano 95B FITQ 2.0 `1.90bpw` from a 2-box `TP=2` lane (`258 tok/s` prefill) to a **3-box linear-chain `PP=3` cluster** (`Node 0` -> 2-rail USB4 RDMA -> `Node 1` -> wired 1GbE -> `Node 2`) using all three Hexagon NPUs and local NVMe weights on all three hosts.

### Headline Measured Results (CR-626 Baseline vs CR-631)

| Metric | CR-626 Baseline (2-box TP=2) | 2-box TP=2 (`v4`) | 3-box PP=3 (`v1`) | Delta vs CR-626 |
|---|---:|---:|---:|---:|
| **46K Cold Prefill** | 258 tok/s | 279.8 tok/s | **617.3 / 619.2 / 621.4 tok/s** (3 warm reps; peak **623.3**, live **616.9**) | **+140% (2.41×)** |
| **96K / 124K Cold Prefill** | unmeasured | 263.9 / 256.7 tok/s | **609.6 / 599.5 tok/s** (100% NIAH recall) | **2.33× vs TP=2** |
| **22K Agent Cold / NVMe Restore** | broken cross-session timestamp | 281.3 pp / **2.02 s** restore (20.6× live 2-date speedup) | **577.1 pp** / **4.72 s** restore (live restart restore **5.64 s -> 0.47 s**, 12.0×) | Cross-session fixed |
| **Core Greedy Decode (MTP=4)** | ~31–44 tok/s | **31.6–50.4 tok/s** (math 45.1, code 43.1, JSON 50.4) | **23.2–29.5 tok/s** stock (**27.7–37.2 tok/s** w/ BreadChonk v4.0 sidecar) | Zero-Wi-Fi RDMA fix lifted PP=3 draft `38–63 ms -> 8.9–13.9 ms` |
| **Sampled Decode (`temp=0.2`)** | unmeasured | — | **17.6–20.8 tok/s** stock (**18.7–21.0 tok/s** BreadChonk) | — |
| **Multi-Stream Concurrency** | broken batch parity | **64.21 CLI / 55.68 HTTP agg** (`B=8`, **49/49 0-ULP parity**) | **23.25 (`c=1`) / 33.24 (`c=2`) / 41.14 (`c=4`) agg tok/s** (`TORC_SLOTS=4`) | Batch parity fixed |
| **Frozen 16K `4×10` Quality** | not run on 3-box | — | **38 / 40 (95.0%)** (`LCB 8/10`, `MATH 10/10`, `MMLU 10/10`, `IFEval+Tools 10/10` w/ `4/4` tools) | Preserved full accuracy |
| **CDSP NPU Start/Stop Soak** | intermittent 0x72 | 8×1s retry added | **10 / 10 PASS** (`26.3–28.0 s`, 0 NPU/fastrpc faults, 0 CMA leak) | Hardened |
| **Boot / Auto-Rejoin** | — | — | **72.91 s** full boot / **90.46 s** coordinated Node 0-only restart auto-rejoin | Verified live |
| **Post-46K Free RAM / Swap** | — | 4.45 GiB headroom | **`8.58 / 7.17 / 5.26 GiB` `MemAvailable`**, **`0` swap** across Node 0/1/2 | Verified live |
| **Qwen4-35B-A3B FITQ 2.0 4bpw (Node 2)** | 237.5 pp / 22.8 tg | — | **273.7 (5.4K) / 292.8 (17.3K) tok/s pp (+23.3%)**, **23.56 tok/s tg**; companion `IQ3_XXS` **392.3 / 334.8 pp, 36.84 tg** | **+23.3%** prefill |

---

## Engineering Changes Landed

### 1. Engine (commit `3ce57ce`)
- **Linear-Chain 3-Box Pipeline Parallel (`PP=3`):** Implemented 3-rank `TpMode::Pipe` (`TORC_TP_WORLD=3`, `TORC_PIPE_SPLIT=14,27`, `TORC_TP_NEXT_ADDR`) splitting NemoChonk-Nano 95B layers `0..14` (Node 0), `14..27` (Node 1), and `27..40` + `lm_head` + `blk.40` MTP (Node 2), with local NVMe weight loading on all 3 boxes (`73 s` boot vs `150.5 s` Ethernet streaming).
- **Credit-Controlled Zero-Wi-Fi USB4 RDMA for `PP=3`:** Eliminated all Node 0 ↔ Node 1 Wi-Fi TCP jitter (`20–24 ms` RTT spikes that had inflated draft latency to `38–63 ms`) by moving `send_cmd`, `recv_cmd`, fused `pp_send_stage` (cmd + tokens + carry in one RDMA write), 4-byte RDMA credit acks (`pp_acks_inflight < 2`), `pp_send_u32s`/`pp_recv_u32s`, and `pp_send_f32s`/`pp_recv_f32s` onto the 2-rail USB4 RDMA link (`0.08 ms`). Cut `draft` to `8.9–13.9 ms` and greedy `verify` to `75–85 ms`.
- **Oryon Native Codegen, Fused NEON HC, BFMMLA GDP, & Hexagon Hot Experts:** Built with `-C target-cpu=oryon-1`, ThinLTO, fused NEON `f32` Hyper-Connections, `BFMMLA` GDP prefill (`TORC_NEMO_GDP_BF16=1`), SMMLA Lightning Indexer, 640 hot experts per Hexagon v73 NPU (`TORC_NEMO_NPU_HOT_MB=1080`, `MIN_M=6`, `K=48`, `M=112`), 100% prewarmed `Q4_K+KLAY` stage experts (`TORC_FITQ2_EXP_PREWARM_MB=19456`), and `8×1s` CDSP session-open retry. Audited 82/82 ARM64 FITQ2 symbols: **0 inner-loop FP/NEON register spills**.
- **Continuous Batching 0-ULP Parity & Cross-Session Cache:** Fixed `B=1..8` small-batch parity (`49/49` exact `0-ULP` slot-0 matches; `64.21` CLI / `55.68` HTTP agg `tok/s` on `TP=2`) and stabilized system-prompt timestamps (`20.6×` live 2-date NVMe restore speedup: `41.71 s -> 2.02 s`).
- **BreadChonk v4.0 Sidecar Support:** Verified `TORC_OVERRIDE_FILE=<model-dir>/breadchonk_v4_72_bf16.safetensors` + `TORC_OVERRIDE_HQ=q5_k` (72-tensor BF16 trunk transplant) delivers `+9–32%` greedy decode lift (`32.24` math, `37.24` JSON, `21.02` sampled prose) at identical `618.5 tok/s` prefill. Kept staged as a 1-line opt-in sidecar while the `38/40`-verified standard NemoChonk ran by default.

### 2. Node Preparation & Service Hardening
- Replicated local NVMe `nemochonk-fitq2-1p9-s125.torc` (`30.53 GiB`, `SHA256 726901bc...`), `nemochonk_expert_counts.tsv`, and `breadchonk_v4_72_bf16.safetensors` across all three nodes.
- Removed the legacy `GGML_HEXAGON_MBUF=64,64` override so ToRc uses its built-in `256,256` Linux default for 1024-token warmup graphs; ran services with `User=<unprivileged-user>`, `SupplementaryGroups=fastrpc`, `LimitMEMLOCK=infinity`, and `SendSIGKILL=no`.
- Cleared two orphaned `npud` daemons on Node 2 that had held `/dev/fastrpc-cdsp` after reboot.
- Verified HTTP `200 OK` live completions direct and through a gateway after cutover.

---

## Bandwidth-Ceiling Analysis & Validation Notes

- **Hardware:** Qualcomm Snapdragon X Purwa (`X1-26-100`) LPDDR5X-8448 = `~135 GB/s` theoretical peak (`~105–115 GB/s` practical multi-core Oryon STREAM bandwidth).
- **NemoChonk-Nano 95B A7B (`Q4_K+KLAY` runtime unpacked active weights):** Active parameters ≈ `7B` × `~0.56 B/param` (`Q4_K` effective) ≈ `3.92 GB/token` across all 40 layers (`~1.31 GB/stage` per box in `PP=3`, `~1.96 GB/half` per box in `TP=2`).
  - **2-Box `TP=2` Decode Ceiling:** Two boxes stream `1.96 GB` in parallel over `~110 GB/s` each -> `~56 tok/s` raw ceiling without syncs; with ~28 RDMA syncs + KV/MTP overhead, plain single-stream lands at `~25.0 tok/s` (`c=1`), and MTP=4 reaches `31.6–50.4 tok/s`.
  - **3-Box `PP=3` Decode Ceiling:** Pipeline stages execute sequentially for `B=1` (1 active box at a time streaming `3.92 GB` total over `~110 GB/s` = `~28 tok/s` raw memory ceiling before KV, `lm_head`, 1GbE hop, and MTP draft/verify). Measured plain `B=1` is `~23.25 tok/s` and MTP=4 greedy is `23.2–29.5 tok/s` (`37.2 tok/s` JSON with BreadChonk) while `c=4` overlaps all 3 stages concurrently to reach `41.14 agg tok/s`.
  - **3-Box `PP=3` Prefill:** All 3 Hexagon v73 NPUs + 24 Oryon cores run in pipelined overlap across 1024-token chunks, reaching `617–623 tok/s` (`96%` 3-box scaling vs `~215 tok/s` single-box equivalent).
- **Qwen4-35B-A3B FITQ 2.0 `4.0bpw` (Node 2):** `3B` active × `~0.56 B/param` ≈ `1.68 GB/token` over `~110 GB/s` -> `~65 tok/s` raw ceiling; measured `23.56 tok/s` (`IQ3_XXS` `36.84 tok/s`) reflects DeltaNet recurrent state + CPU-side expert dispatch + MTP verification.
- **Unfilled / caveat items:** Per-run wall power was not measured (no individual smart-plug telemetry). `TP=2 v4` and `Qwen4 FITQ2 v2` results were 1-rep hill-climb runs without separate `4×10` quality runs (`4×10` was measured on the `PP=3 v1` weights at `38/40 = 95.0%`, including `4/4` strict tool calls). Every `TORC_*` flag was verified against `3ce57ce` source via `the_doc_lists_what_the_code_reads`.

---

## Post-Cutover Addendum (2026-12-28)

- **BreadChonk v4.0 `Q5_K` + `TORC_PP_LOGITS_TOPK=512` follow-up:**
  - Added `TORC_PP_LOGITS_TOPK=512` (`2.62 MB -> 20 KB` sampled logit wire transfer over 1GbE, `< 1e-8` tail probability mass), lifting sampled `temp=0.2` decode by **`+25–39%`** (`26.11` code / `25.15` JSON / `23.44` prose tok/s; greedy `32.47` math / `37.74` JSON / `27.19` code / `23.55` prose; `611.5 tok/s` 46K cold prefill; `20.28 tok/s` decode at 46K depth).
  - Frozen `16K` `4×10` quality on BreadChonk v4.0 `Q5_K` grafted onto `1.90bpw` FITQ 2.0 routed experts scored **`35/40 (87.5%)`** (`LCB 7/10`, `MATH 9/10`, `MMLU 10/10`, `IFEval+Tools 9/10` with `4/4` strict tools; `-3` pts vs stock `38/40 = 95.0%` due to trunk/expert calibration mismatch at `1.90bpw`). Stock `1.90bpw` + `TORC_PP_LOGITS_TOPK=512` remained the quality-optimal `1.90bpw` configuration.
- **Public fork vendoring (commit `921dfdf`):** Vendored `thunderbolt-ibverbs` (`v0.3.4`), `deploy/snapdragon-cluster/` (2-node & 3-node Linux cluster bundle), `docs/SNAPDRAGON-CLUSTER-ARCHITECTURE.md` (including Linux vs Windows on ARM transferability), and updated `README.md` / `RESULTS.md` / `AGENTS.md` (`0` audit blockers, `0` gitleaks findings).
