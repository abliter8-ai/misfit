# CR-648 · MISFIT Snapdragon X Plus (`X1P-64-100`, Surface Pro 11): Linux MemLat Fix, Queue-Monitor Hexagon v73 NPU, and Tri-Engine Execution

- **Status:** Complete (bring-up, hardware tuning, and verified Qwen3.5-2B + Inkling 2 Mini measurements)
- **Date:** 2026-12-30
- **Platform:** Microsoft Surface Pro 11th Edition (LCD), Snapdragon X Plus `X1P-64-100` (10× Oryon @ 3.42 GHz across `4+3+3` L2 clusters, Adreno X1-85 GPU, Hexagon v73 NPU, 16 GB LPDDR5X-8448), Linux ARM64 (`7.3.8`, Arch/Omarchy)
- **Base Commit:** `f150842` (`main`)
- **Verification Gate:** Oryon release build (`RUSTFLAGS="-C target-cpu=oryon-1"`) audited at **82/82 ARM64 FITQ2 kernel symbols, 0 inner-loop spills**; Vulkan GPU build (`--features gpu`); `misfit check` PASS on both `.torc` files; 100% bit-exact CPU output parity against Snapdragon X (`X1-26-100`) control; `GET /health` `"npu": "on"`; clean `SIGTERM` shutdown with `/dev/fastrpc*` handle release verified.

---

## 1. Executive Summary

Bringing MISFIT onto a 16 GB **Snapdragon X Plus `X1P-64-100` (Surface Pro 11)** under Linux uncovered and resolved three platform bottlenecks that apply broadly to Snapdragon X Plus / X Elite laptops running Linux:

1. **Missing SCMI MemLat DT node (`~45 GB/s → 101+ GB/s`):** The stock `x1p64100-microsoft-denali.dtb` omitted `/firmware/scmi/protocol@80`, leaving LPDDR5X pinned at low boot clocks (~45 GB/s). Adding `protocol@80 { reg = <0x80>; };` enabled Qualcomm's SCMI MemLat devfreq driver (`ddr` scaling `200–4,224 MHz` = LPDDR5X-8448, `llcc` `1,066 MHz`), lifting sustained 10-thread DRAM read bandwidth to **`101.0 GB/s`** and Qwen3.5-2B decode from **`15.8 → 69.28 tok/s`** (`+4.4×` with `MISFIT_PIN=1` + `MISFIT_SPIN_US=2000`).
2. **Hexagon v73 NPU on Windows-derived CDSP firmware (`CDSP.HT.2.9.c1-00078-HAMOA-1`):** OEM laptop CDSP firmware runs dspqueues in **Queue Monitor** mode and enforces strict build-hash matching between `qccdsp8380.mbn` and `fastrpc_shell_unsigned_3` (mismatched shells poison the QuRT ASID with `0x8000054f` / `AEE_EQURTBADASID`). Extracting the matching shells from the machine's OEM Windows DriverStore, installing Queue Monitor–patched `fastrpc` (`1.0.10-2`, `DSPQUEUE_QUEUE_MONITOR=2`), starting `cdsprpcd.service`, and cycling `remoteproc1` brought the Hexagon v73 NPU online cleanly (`"npu": "on"`).
3. **All three accelerators firing together (Oryon CPU + Hexagon v73 NPU + Adreno X1-85 GPU):**
   - **Qwen3.5-2B FITQ2 4.5 bpw (`1.60 GiB`):** 12.8K prompt prefill jumped from **`474.2 tok/s`** (CPU-only) → **`845.94 tok/s`** (+ Hexagon v73 NPU, `block 1024`) → **`909.61 tok/s`** (**+ Adreno X1-85 GPU**, `+92%` over CPU-only, 14.1 s for 12,804 tokens, `0 kB` swap). Short decode reached **`70.24 tok/s`** code / **`69.92 tok/s`** prose (`plain6` + Act-PCA Split-RaBitQ, 0 fallbacks).
   - **Inkling 2 Mini FITQ2 3.5 bpw (`9.93 GiB`):** Tailored to 16 GB RAM using **lossless native packed FITQ2** (no `Q4_K`/`Q5_K` KLAY expansion) + Hexagon v73 NPU (`500 MiB`, 95 dense products) + Adreno X1-85 GPU (`inkling 128x3 sinks` kernel) + Split-RaBitQ: **`131.88 tok/s`** 5.1K prefill, **`20.22 tok/s`** 5.1K decode, **`21.46 tok/s`** short code plain decode (**`22.34 tok/s`** with DFlash2 `K=3`). This beats the 8-core Snapdragon X (`X1-26-100`) by **~35%** on native packed FITQ2 (`21.46` vs `~15.5–16.0 tok/s`) and nearly matches 32 GB `Q4_K` KLAY speed (`22.1–22.8 tok/s`) in half the RAM.

---

## 2. Platform Fixes & Configuration

Reusable, PII-free config templates and the SCMI MemLat DTS overlay live under [deploy/snapdragon-cluster/surface-pro11-x1p64100/](../../deploy/snapdragon-cluster/surface-pro11-x1p64100/README.md).

### 2.1 LPDDR5X-8448 Memory Bandwidth (`scmi_memlat`)
- **Symptom:** Initial 10-thread Qwen3.5-2B decode measured `15.8–16.5 tok/s`; `/sys/class/devfreq/ddr` was absent.
- **Verification:** Probing `/sys/kernel/debug/scmi/0/raw/message` confirmed firmware advertises SCMI protocol `0x80` `v1.0` (`['0x60000', '0x0', '0x10000']`).
- **Fix:** Added `protocol@80 { reg = <0x80>; };` under `/firmware/scmi` in a new DTB (`x1p64100-microsoft-denali-memlat.dtb`, keeping stock DTB and UKI config backed up for rollback), rebuilt UKI, and rebooted.
- **Result:** `/sys/class/devfreq/ddr` (`200–4,224 MHz`, i.e., LPDDR5X-8448 = `8,448 MT/s` across 128-bit bus, `135.2 GB/s` theoretical), `llcc` (`1,066 MHz`), and `ddr-qos` came online. Measured 10-thread DRAM read bandwidth reached **`101.00 GB/s`** (`256 MiB` buffer).

### 2.2 10-Core `4+3+3` L2 Cluster Thread Tuning
- `X1P-64-100` arranges its 10 Oryon cores across three L2 clusters (`cpu0..3`, `cpu4..6`, `cpu7..9`, all @ `3,417 MHz`).
- Unpinned 10T decode suffered severe futex wake stalls across clusters (`47.3 tok/s`). Setting `MISFIT_PIN=1` + `MISFIT_SPIN_US=2000` lifted 10T decode to **`69.28 tok/s`** (`+46%`).

### 2.3 Hexagon v73 NPU (`CDSP.HT.2.9.c1-00078-HAMOA-1`)
- **Root causes resolved:**
  1. `0x8000054f` (`AEE_EQURTBADASID`): using `fastrpc_shell_unsigned_3` from a different OEM's CDSP build poisoned the unsigned-PD ASID. Extracting `CDSP/*` from the Surface's own OEM DriverStore (`qcnspmcdm_ext_cdsp8380.inf`, SHA-256 matched to `qccdsp8380.mbn`) and soft-restarting `remoteproc1` (`stop` → `start`) cleared the poisoned ASID (`fastrpc_test -d 3 -U 1` PASS).
  2. **Queue Monitor firmware:** Installing Omarchy's `fastrpc 1.0.10-2` package, running `cdsprpcd.service`, adding the unprivileged user to group `fastrpc`, and launching MISFIT with `DSPQUEUE_QUEUE_MONITOR=2` enabled full Hexagon v73 execution without hangs and with clean buffer release on `SIGTERM`.

---

## 3. Qwen3.5-2B FITQ2 4.5 bpw Results (`1.60 GiB`)

Frozen `.torc` (`c8d5e4aa29a31a731af552dea3b11e5c162119e77a06de4494a2cacacb2b8b1a`), greedy (`temperature=0`, `seed=42`, `MTP=0`), 10 Oryon threads, `ctx=16384`, `MISFIT_PIN=1`, `MISFIT_SPIN_US=2000`, `MISFIT_FITQ2_EXPAND_MB=2048` (`plain6`), `MISFIT_LM_HEAD_RABITQ=1` + Act-PCA basis (`R=128`, `z=8.5`):

| Configuration | Long Prompt Prefill | Long Prompt Decode | Short Decode (Code / Prose) | Peak RSS | Swap | Notes |
|---|---:|---:|---:|---:|---:|---|
| Pre-memlat baseline (10T unpinned, CPU) | — | — | `15.8 / 16.5 tok/s` | — | `0` | DDR stuck ~45 GB/s |
| Post-memlat CPU-only (10T, `PIN=1`, `SPIN_US=2000`) | `474.2 tok/s` *(11.2K)* | `62.14 tok/s` | `69.28 / 68.47 tok/s` | — | `0` | Bit-exact match to Snapdragon X control (`3cca67b0f5af` / `0e62ae525fff`) |
| CPU + Adreno X1-85 GPU only (`MISFIT_GPU_ATTN=1`) | `467.8 tok/s` *(11.2K)* | `62.08 tok/s` | — | — | `0` | Attention core `-3.8%`, but CPU GEMMs dominated |
| CPU + Hexagon v73 NPU (default block) | `803.85 tok/s` *(12.8K)* | `62.51 tok/s` | **`70.24 / 69.92 tok/s`** | `3.72 GiB` | `0` | 78 dense + 24 hot experts on NPU (`958 MiB`), 0 RaBitQ fallbacks |
| CPU + Hexagon v73 NPU (`MISFIT_BLOCK=512`) | `816.91 tok/s` *(12.8K)* | `62.69 tok/s` | — | — | `0` | Identical output (`sha=ba36200c7aa5`) |
| CPU + Hexagon v73 NPU (`MISFIT_BLOCK=1024`) | `845.94 tok/s` *(12.8K)* | `62.53 tok/s` | — | — | `0` | Identical output (`sha=ba36200c7aa5`) |
| **CPU + Hexagon v73 NPU + Adreno X1-85 (`MISFIT_BLOCK=1024`)** | **`909.61 tok/s`** *(12.8K)* | **`62.53 tok/s`** | — | — | **`0`** | **`+92%` prefill vs CPU-only**; X1-85 added `+63.7 tok/s` once NPU offloaded GEMMs |
| CPU + Hexagon v73 NPU + Adreno X1-85 (`MISFIT_BLOCK=2048`) | `882.47 tok/s` *(12.8K)* | `62.81 tok/s` | — | `4.55 GiB` | `0` | Larger scratch slightly below `B=1024` |

### Bandwidth Roofline Note (`X1P-64-100` vs `X1-26-100`)
Both `X1P-64-100` (10× 3.42 GHz) and `X1-26-100` (8× 2.97 GHz) share the same **128-bit LPDDR5X-8448 bus** (`135.2 GB/s` theoretical). On single-token 2B decode (`~1.09 GB/tok` `plain6+plain8` body), decode is memory-bandwidth bound (`70.24` vs `68.18 tok/s`). Where `X1P-64-100` breaks far ahead is **compute-bound prefill** (`909.61 tok/s` with all three accelerators) and **compute-heavy native packed FITQ2** (below).

---

## 4. Inkling 2 Mini FITQ2 3.5 bpw Results (`9.93 GiB` on 16 GB RAM)

Model `inkling2-fitq2-3p5.torc` (`9.93 GiB`, `656` tensors, `3,072` packs, `misfit check` PASS) + `inkling2-mini-dflash2-incoai-q8.torc` (`513 MiB`). Desktop session left ~11.0–12.2 GiB available RAM out of 15.1 GiB usable.

All runs used **lossless native packed FITQ2** (`MISFIT_KLAY=0`), 10 Oryon threads (`MISFIT_PIN=1`, `MISFIT_SPIN_US=2000`), `ctx=8192`, Hexagon v73 NPU (`DSPQUEUE_QUEUE_MONITOR=2`, `GGML_HEXAGON_POWER_MODE=burst`), Adreno X1-85 GPU (`MISFIT_GPU_ATTN=1`, `inkling 128x3 sinks` kernel), and Split-RaBitQ (`MISFIT_LM_HEAD_RABITQ=1`, `Q8_0` head, 0 fallbacks):

| Recipe | 5.1K Prefill | 5.1K Decode | Short Code Decode | Peak RSS (`VmHWM`) | `VmSwap` | Decision |
|---|---:|---:|---:|---:|---:|---|
| **Plain + NPU `500 MiB` (`block 1024`, resident)** | **`131.88 tok/s`** | **`20.22 tok/s`** | **`21.46 tok/s`** | `11.51 GiB` | `103 MiB` | **Best 16 GB recipe** (95 dense products on NPU) |
| Plain + NPU `900 MiB` (`block 512`, resident) | `126.57 tok/s` | `18.96 tok/s` | `20.66 tok/s` | `10.86 GiB` | `71 MiB` | Close second (120 dense + 62 hot experts on NPU) |
| + DFlash2 `K=3` + NPU `450 MiB` (resident) | `124.70 tok/s` | `16.25 tok/s` | **`22.34 tok/s`** | `11.79 GiB` | `208 MiB` | Faster on short code; tighter RAM & `m=4` expert spread hurt at 5.1K |
| Plain + NPU `1400 MiB` + dense `plain6` (`+511 MiB`) | `132.95 tok/s` | `10.04 tok/s` | `10.36 tok/s` | `10.55 GiB` | `1.45 GiB` | **Rejected** — crossed 16 GB RAM cliff into active swap |
| + DFlash2 `K=3` + NPU `1000 MiB` + `MISFIT_CACHE_MB=7500` | Timed out (`>240 s`) | — | — | — | — | **Rejected** — NVMe expert streaming stalls 5K prefill |

### Key Conclusions for 16 GB vs 32 GB Variants
- **+35% faster than 8-core Snapdragon X on native packed FITQ2:** `21.46 tok/s` short / `20.22 tok/s` at 5.1K vs `~15.5–16.0 tok/s` on `X1-26-100`, proving the +44% extra Oryon compute directly converts to throughput when FITQ2 unpacking is on the critical path.
- **Matches 32 GB `Q4_K` KLAY speed without lossy repacking:** `21.46 tok/s` lossless native FITQ2 sits right next to `X1-26-100`'s 32 GB `Q4_K`/`Q5_K` KLAY speed (`22.1–22.8 tok/s`).
- **32 GB Surface Pro 11 / X Elite laptops:** Removing the 16 GB RAM ceiling allows full `1.8 GiB` NPU hot-expert offload (~200+ experts), `16K–32K` context, dense `plain6` preloading, and DFlash2 simultaneously with `0` swap.
