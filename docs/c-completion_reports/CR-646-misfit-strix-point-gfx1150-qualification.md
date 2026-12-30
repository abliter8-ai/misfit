---
id: CR-646
title: "CR-646 — MISFIT Stage 04A/07 Qualification on 64 GB AMD Ryzen AI 9 HX 370 Strix Point (Radeon 890M gfx1150)"
date: 2026-12-30
slug: misfit-strix-point-gfx1150-qualification
branch: perf/hx370-gfx1150
status: completed
testing:
  unit: true
  integration: true
  manual: true
deployed:
  production: false
---

# CR-646 — MISFIT Native `gfx1150` Qualification & Optimisation on 64 GB Strix Point (Radeon 890M)

> **Scope & Status:** Qualified on a live 64 GB AMD Ryzen AI 9 HX 370 Strix Point mini-PC (`12C/24T` Zen 5/5c with AVX-512 VNNI/BF16, `AMD Radeon 890M` `gfx1150` 16 CUs / 8 WGPs Wave32, dual-channel `DDR5-4800` `76.8 GB/s`, `4.0 GiB` BIOS VRAM carveout, `28.735 GiB` unconfigured Linux 50% TTM GTT limit) inside resource-bounded containers (`--memory=20g..34g`, `--cpus=10`, loopback-only ports) with zero BIOS, kernel, global ROCm, or production configuration changes. Strix Halo (`gfx1151`) hardware qualification remains **PENDING**.

---

## 1. Kernel Qualification & Wave32 Zero-Spill ISA Audit (`gfx1150`)

Built natively with `MISFIT_HIP_ARCH=gfx1150` / `MISFIT_HIP_DEV=gfx1150` (`HIP 7.16.0` / `AMD clang 24.0.0`, `rustc 1.96.0`):

- **HIP parity suite:** **`16 / 16` PASS** (`4.66 s`), including `hip_all_16_codes_gemv_and_wmma_parity`, `hip_a16_all_16_codes_gemv_and_wmma_parity`, `hip_moe_layer_matches_scalar_cpu`, `hip_dense_gdp_batch_slots_parity`, `hip_dense_gdp_fitq2_mixed_parity` (native `TY_FITQ2` + DeltaNet `12×3` GPU reorder), and `hip_mqa_batch_slots_parity`.
- **CPU FITQ2 parity suite:** **`11 / 11` PASS** (scalar, AVX2, AVX-VNNI, AVX-512 VNNI, lossless `plain8` expansion).
- **Switches coverage test (`torc-model --test switches`):** **PASS**.
- **Unbundled `gfx1150` HSACO ISA audit (`clang-offload-bundler` + `llvm-readobj --notes`):**

| Translation Unit | Kernels | Wavefront Size | Max VGPR | Max SGPR | Non-Zero Scratch Spills |
|---|---:|---:|---:|---:|---:|
| `fitq2_hip.o` | 398 | `[32]` | 179 | 53 | **0** |
| `dense_hip.o` | 57 | `[32]` | 137 | 52 | **0** |
| `mqa_hip.o` | 6 | `[32]` | 82 | 42 | **0** |
| `gdp_hip.o` | 2 | `[32]` | 99 | 50 | **0** |
| **Total** | **463** | **Wave32 only** | **179** | **53** | **0 spills** |

---

## 2. Engineering Improvements Landed on `perf/hx370-gfx1150`

1. **64 MiB Packed GTT Slab Pool (`MISFIT_HIP_SLAB_POOL_MB`, default `64`):**
   - Previously, `misfit_fitq2_hip_upload_slab` issued up to **5 separate `hipMalloc` + 5 `hipMemcpy` calls per FITQ2 tensor** (~`114,688` allocations for Nano 95B), risking KFD GTT page-table fragmentation past `gfx1150`'s `28.735 GiB` GTT ceiling.
   - Consolidated all 5 sub-buffers (`tiles`, `srow`, `svh_bits`, `svh_zero`, `suh_bits`) into a single 256-byte-aligned contiguous blob sub-allocated from refcounted 64 MiB KFD GTT chunks (returning chunks via `hipFree` when `live_refs == 0`).
   - Result: Nano 95B 1.90 SNAP ran cleanly at **`19.2–21.86 GiB` peak GTT** (`6.9+ GiB` below the `28.735 GiB` ceiling) with **`0` OOMs** and **`19.5–23.5 GiB` host RAM available**.
2. **Opt-In Hybrid CPU-Decode / GPU-Prefill Dispatch (`MISFIT_HIP_MIN_M`, default `0`):**
   - Models without a full-layer fused GPU decode graph (`qwen35`, `inkling2_loop`) execute ~`168` separate per-matrix `fitq2_hip_matmul_range` calls per decode token, paying host-GPU sync latency at `M=1` while excelling at `M >= 8` prefill.
   - `MISFIT_HIP_MIN_M=8` routes `M < 8` decode to AVX-512 VNNI (with automatic lossless `plain8` expansion when `MISFIT_FITQ2_EXPAND_MB` is set) while keeping `M >= 8` prefill on `gfx1150` HIP WMMA.
   - Result: Qwen3.5-2B hybrid decode jumped **`2.6×`** (`8.5 -> 21.9 tok/s`) with **`417.5 tok/s` GPU prefill** and **100% bit-exact SHA-256 parity**; Inkling 2 Mini 3.5 bpw hybrid achieved **`64.6 tok/s` 6.1K prefill** (fastest of all backends) + **`8.4 tok/s` decode** (`+36%` over pure HIP) with **100% exact SHA-256 parity**.
3. **Parameterised `HIP_ARCH` / `HIP_DEV` / `LLVM_OBJDUMP`** in `tools/bench/crucible_matrix_halo.sh` so the same hardened verification harness serves both `gfx1150` and `gfx1151`.
4. **Synced Agent C's latest Metal/Qwen commits (`2e0ae59`)** cleanly into both `feat/fitq2-consolidation` (`fb68ffd`) and `perf/hx370-gfx1150` (`1bcf874`).

---

## 3. Measured Model Benchmarks (`ruin` 64 GB Strix Point, `temperature = 0`)

### A. Qwen3.5-2B FITQ2 4.5 bpw (`1.60 GiB` `.torc`, 24 layers, 100% bit-exact SHA-256 across all 7 runs)

| Configuration (`8`–`12` threads) | `pp` (2.2K–5.8K tok/s) | `tg` (decode tok/s) | GPU Peak | GTT Peak | Avail Min | Greedy Parity |
|---|---:|---:|---:|---:|---:|---|
| `x86-avx-vnni` (8T) | 25.7–25.8 | 9.3–9.5 | 0% | 14 MiB | 40.6 GiB | `3/3` exact |
| `x86-avx512-vnni` (8T / 12T) | 56.7–63.1 | 10.8–11.7 | 0% | 14 MiB | 40.9 GiB | `3/3` exact |
| **`x86-avx512-vnni` + `plain8` (`EXPAND_MB=4096`, 8T)** | **500.2–527.4** | **26.5–27.2** | 0% | 14 MiB | 39.2 GiB | **`3/3` exact** |
| `hip` A16 / A8 (`gfx1150`, 8T) | 385.0–411.0 | 8.4–8.6 | 96% | 1,420 MiB | 39.8 GiB | `3/3` exact |
| **`hip` + `MIN_M=8` + `plain8` (Hybrid, 8T)** | **392.4–417.5** | **21.1–21.9** | 51% | 958 MiB | 38.3 GiB | **`3/3` exact** |

### B. Inkling 2 Mini FITQ2 3.5 bpw (`9.93 GiB` `.torc`, 26B MoE, 128 experts / 8 used)

| Configuration (`8` threads) | `pp` (2.2K–6.1K tok/s) | `tg` (decode tok/s) | GPU Peak | GTT Peak | Avail Min | Greedy Parity |
|---|---:|---:|---:|---:|---:|---|
| `x86-avx512-vnni` (packed) | 19.2 | 5.5–5.8 | 0% | 14 MiB | — | baseline |
| `x86-avx512-vnni` + `plain8` (`EXPAND_MB=20000`) | 55.6–57.1 | **9.0–9.4** | 0% | 14 MiB | 20.9 GiB | `2/2` exact |
| `hip` A16 (`gfx1150`) | 62.5–64.1 | 5.9–6.2 | 73% | 9,264 MiB | 30.8 GiB | 1/3 exact (needle) |
| **`hip` + `MIN_M=8` + `plain8` (Hybrid)** | **58.6–64.6** | **7.7–8.4** | 44% | 7,984 MiB | 12.8 GiB | **`3/3` exact vs CPU** |

### C. Qwen3.8 27B Heretic FITQ2 2.5 bpw (`9.61 GiB` `.torc`, 64 layers + built-in MTP block)

| Configuration (`8` threads) | `pp` (2.2K–5.8K tok/s) | `tg` (decode tok/s) | GPU Peak | GTT Peak | Avail Min | Greedy Parity |
|---|---:|---:|---:|---:|---:|---|
| `x86-avx512-vnni` + `plain8` (`EXPAND_MB=22000`, `MTP=0`) | 26.4–27.1 | **2.03–2.09** | 0% | 14 MiB | 19.1 GiB | baseline |
| `hip` A16 (`gfx1150`, `MTP=0`) | **33.3–34.2** | 1.38–1.47 | 95% | 9,976 MiB | 30.5 GiB | `2/3` exact |
| `hip` + `MIN_M=8` (`MTP=0`, no `plain8`) | 31.4–32.2 | 0.23 | 64% | 8,936 MiB | 31.6 GiB | `3/3` exact |
| `hip` + `MIN_M=8` + **`MTP=2`** (built-in head) | 31.5–32.1 | **0.49–0.54 (`2.3×` vs `MTP=0`)** | 65% | 9,390 MiB | 30.4 GiB | **`3/3` exact** |

### D. NemoChonk Nano 95B FITQ2 1.90 bpw SNAP (`30.80 GiB` `.torc`, `20 GiB` LRU GTT cache + `64 MiB` slab pool)

Single-client (`ctx=8192`, `MISFIT_HIP_SLAB_POOL_MB=64`, `MISFIT_HIP_CACHE_MB=20480`, `MISFIT_HIP_PREWARM=0`):
- **Plain AR (`SUFFIX=0`):** **`90.9–229.2 tok/s`** prefill (`2.1K`–`5.8K`), **`10.60–12.35 tok/s`** steady-state decode (`7.83 tok/s` cold first request). Peak GTT `21.86 GiB`, `19.45 GiB` RAM free, `0` swap, `60 °C` GPU.
- **Standalone Suffix Drafting (`SUFFIX=1`, `MTP=0`):** **`108.6–236.4 tok/s`** prefill, **`12.91–14.15 tok/s`** decode (**`+14.6%` to `+21.8%` faster**, `64.3–91.7%` acceptance), **`3 / 3` bit-exact SHA-256 parity**.

Warm steady-state isolated `c=4` multi-slot A/B (`ctx=32768`, `96` tokens/client × 4 = `384` tokens/batch):

| Case (`c=4`, warm `STEADY_1`) | Agg tok/s | Delta vs Control | Mean TTFT | Exact SHA-256 vs Control | Keep / Reject |
|---|---:|---:|---:|---|---|
| `ctrl_000` (`GDP=0, DENSE_M=0, MQA=0`) | 17.48 | baseline | 2,319 ms | `4/4` | Control |
| **`gdp_100`** (`MISFIT_HIP_GDP_BATCH=1`) | **18.20** | **`+4.1%`** | **1,953 ms (`-15.8%`)** | **`4/4` exact** | **KEEP** |
| **`mqa_001`** (`MISFIT_HIP_MQA_BATCH=1`) | **17.68** | **`+1.1%`** | **2,144 ms (`-7.5%`)** | **`4/4` exact** | **KEEP** |
| `dense_010` (`MISFIT_HIP_DENSE_BATCH_M=1`) | 17.43 | `-0.3%` | 2,470 ms (`+6.5%`) | `2/4` (**mismatch!**) | **REJECT (keep `default = 0`)** |
| Sustained 8-round `c=4` thermal soak (`184 s`) | **20.76** (steady peak) | — | **1,413 ms** | — | **PASS (`67.0 °C` GPU, `70.1 °C` CPU, `42.8 W`, `21.70 GiB` RAM free, `19.76 GiB` GTT, `0` new swap)** |

---

## 4. XDNA2 NPU Feasibility (`1022:17F0`, `amdxdna`)

- `/dev/accel/accel0` (`amdxdna` kernel module) and `libxrt-npu2 2.25.0` are present, but no AIE2P compiler (`aiecc.py`/`peano`) is installed on the host.
- Because the Strix Point XDNA2 NPU shares the same `76.8 GB/s` dual-channel DDR5-4800 bus as the Radeon 890M and Zen 5 CPU, memory-bound FITQ2 decode (`M=1..4`) cannot exceed the GPU/AVX-512 ceiling, and `gfx1150` WMMA already handles prefill at `229–417 tok/s`. **Recommendation:** defer XDNA2 FITQ2 offload; keep NPU work focused on Snapdragon Hexagon HTP or dedicated low-power embedding/reranker workloads.

---

## 5. Recommended Recipes & Transferable Strix Halo (`gfx1151`) Gains

### Reproducible Draft Recipes (64 GB Strix Point `gfx1150`)
- **Small dense FITQ2 (`<= 4B`, e.g. Qwen3.5-2B):** `MISFIT_FITQ2_BACKEND=x86-avx512-vnni MISFIT_FITQ2_EXPAND_MB=4096` (`8` threads) — `500–527 tok/s` pp, `27 tok/s` tg, `0` GTT used.
- **Mid-size MoE FITQ2 (Inkling 2 Mini 3.5 bpw):** `MISFIT_FITQ2_BACKEND=hip MISFIT_HIP_DEV=gfx1150 MISFIT_HIP_MIN_M=8 MISFIT_FITQ2_EXPAND_MB=20000` (`8` threads) — `64.6 tok/s` pp, `8.4 tok/s` tg, `100%` exact parity.
- **Nano 95B 1.90 SNAP (interactive single-user):** `MISFIT_FITQ2_BACKEND=hip MISFIT_HIP_DEV=gfx1150 MISFIT_HIP_SLAB_POOL_MB=64 MISFIT_HIP_CACHE_MB=20480 MISFIT_HIP_PREWARM=0 MISFIT_HIP_DROP_MMAP=1 MISFIT_SUFFIX_DRAFT=1` — `236 tok/s` pp, `12.9–14.2 tok/s` tg, `21.9 GiB` peak GTT.
- **Nano 95B 1.90 SNAP (concurrent `c=4`):** add `MISFIT_SLOTS=4 MISFIT_SLOT_CTX=8192 MISFIT_HIP_GDP_BATCH=1 MISFIT_HIP_MQA_BATCH=1` (keep `MISFIT_HIP_DENSE_BATCH_M=0`) — `18.2–20.8 tok/s` sustained aggregate, `1.4–2.0 s` TTFT, `19.8 GiB` peak GTT.

### Directly Transferable Back to Strix Halo (`gfx1151`, Validation Pending)
1. **`MISFIT_HIP_SLAB_POOL_MB=64`:** Eliminates ~`114K` individual `hipMalloc` calls on Nano 95B, cutting KFD TLB pressure and speeding up cold upload on `gfx1151` as well.
2. **`MISFIT_HIP_GDP_BATCH=1` + `MISFIT_HIP_MQA_BATCH=1`:** Verified `4/4` bit-exact parity and `-15.8%` / `-7.5%` TTFT wins on `gfx1150`; expected to deliver substantially larger `c=4` aggregate gains on `gfx1151`'s `3.3×` wider `256 GB/s` memory bus where sync latency dominates.
3. **Reject `MISFIT_HIP_DENSE_BATCH_M=1`:** Keep disabled (`default = 0`) until its `2/4` slot numerical mismatch and `-0.3%` regression are debugged.
4. **Qwen3.5 / Qwen3.8 GPU decode graph:** Bringing Agent C's single-command-buffer GPU decode graph pattern (`4cba4ee`) to HIP will unlock the `~4×` decode gap on Qwen3.5/Qwen3.8 without needing `plain8` RAM expansion.
