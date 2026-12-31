# CR-658 — NVIDIA RTX 5060 Ti: Gemma 4 31B FITQ2 3.0 bpw + `Q4_0` Assistant Drafter & SWA Ring Buffer

**Status:** Verified on hardware (`sm_120`, RTX 5060 Ti `16,311 MiB` GDDR7)  
**Base commit:** `129b1f8` (`CR-657`)  
**Model:** Gemma 4 31B-it Heretic FITQ2 `3.0 bpw` (`12.65 GiB`, 60 layers: 50 SWA + 10 Full, `d_model=5376`, `n_ff=21504`, `n_head=32`, `kv_swa=16`, `kv_full=4`, `hd_swa=256`, `hd_full=512`, `k_eq_v=true`) + `gemma4-31b-assistant` (`Q4_0` head, 4 layers, `dm=1024`, `ff=8192`)

---

## Summary

Gemma 4 31B FITQ2 `3.0 bpw` runs **100% GPU-resident** on a single **16 GiB RTX 5060 Ti** — with its **GPU-resident `Q4_0` assistant drafter**, `cublasLt` INT8 Tensor Core prefill, `fa_i8_kb32` FlashAttention-2, and captured CUDA Graphs:

1. **Three surgical CUDA fixes enabled 31B (`d_model=5376`, `max_qd=16384`)**:
   - Raised `cublasLt` prefill guard from `max_qd <= 12288` to `max_qd <= 16384` and added `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, sm)` for `fitq2_prep_a8_row_h128_kernel` (`wo` needs `65,536 B > 48 KiB`).
   - Fixed a null-pointer dereference in `launch_rmsnorm_prep_m` when `nb = d_model / 128 > 32` (`31B`: `nb = 42`) and `xn_out == nullptr` by routing through `g.d_xn`.
   - Added a **sliding-window ring buffer** for `kb32` SWA layers (`kv_cap = min(n_ctx, window + max_m)`) across `gemma_cuda.cu` and `gemma_fa_i8.cuh` (prep, split decode, `fa_i8_kb32` prefill, assistant drafter, and multi-slot batch kernels). Cuts SWA KV by **10.7×** at `ctx=16,384` (`max_m=512`).
2. **Conversion integrity:** `misfit convert-gguf` converted the 14 GiB SNAP-GGUF to `12.65 GiB` `.torc` (`834` tensors, layout 3) in `26.6 s`, verified byte-for-byte with `misfit check --against` (`15.6 s`).
3. **Speed & context on 16 GiB:**
   - **Plain decode (`ctx=2K, max_m=512`, `15,407 MiB`, `3.8 s` load):** **`29.7–31.3 tok/s`** (`33.6–33.8 ms/tok`, ~`404 GB/s` effective GDDR7 streaming).
   - **With `Q4_0` assistant (`ctx=8K, max_m=512, n=7, full 262K vocab`, `15,731 MiB`, `4.6 s` load):** **`100.0 tok/s` math, `89.3 tok/s` code, `80.1 tok/s` prose (`89.8 tok/s` mean — ~3.0× plain decode!)**.
   - **Long context without drafter (`ctx=16K, max_m=512`, `15,779 MiB`, `4.4 s` load):** **4/4 exact needle recall** at `2K`, `4K`, `8K`, and `14K` (`1,213.9 → 958.7 tok/s` prefill, `31.5 → 26.9 tok/s` decode).
   - **Long context with GPU assistant (`ctx=12K, max_m=256, n=7, 65K`, `15,743 MiB`, `4.4 s` load):** **3/3 exact needle recall** at `2K` (`123.8 tok/s`), `8K` (`119.3 tok/s`), and `11K` (`105.1 tok/s`).
4. **Frozen IP-615 40-task suite (`ctx=8K, n=7, full vocab, temp=0.0, max_tokens=4096`):** **`33/40 (82.5%)`** (`livecodebench_v6` `8/10`, `math500` `8/10`, `mmlu_pro_stem` `9/10`, `ifeval_tool` `8/10` with `4/4` tool calls passing), **`89.5 tok/s` sustained HTTP** (`35,343` tokens in `394.8 s`, `64.6%` draft acceptance, `5.52 tok/round`, `stalls=0`). `5` items hit the `4,096`-token greedy repetition cap (`20,480 / 35,343 = 57.9%` of tokens).
5. **Split-RaBitQ `RQ_MAX_SURV` test (12B `z=8.5`):** Bumping `RQ_MAX_SURV` from `256` to `1,024` groups (`131,072` rows) still overflowed at `pos=16, 17, 18, 44, 46` and regressed `57.8 → 57.2 tok/s` (`7/7` exact), because Stage 1 filters at 128-row **group-max** granularity rather than per-row. Reverted `RQ_MAX_SURV` to `256` while keeping the exact fail-closed fallback from `CR-657`.

---

## 1. Context, VRAM & Draft Sweep (RTX 5060 Ti `16,311 MiB`)

Target + `Q4_0` assistant (`~284 MiB` net GPU footprint on top of target at `ctx=2K`), `kb32` KV, `MISFIT_CUDA_RABITQ=0`:

| Config | `ctx` / `max_m` | Draft (`n`, `p`, vocab) | VRAM (MiB) | Load (s) | Math / Code / Prose (tok/s) | Mean (tok/s) |
|---|---|---|---:|---:|---:|---:|
| Plain (`nodraft`) | `2048` / `512` | off | `15,407` | `3.8` | `30.0 / 29.7 / 29.7` | `29.8` |
| `nodraft` (SWA ring) | `16384` / `512` | off (CPU fallback skipped) | `15,779` | `4.4` | `30.0 / 29.7 / 29.7` | `29.8` |
| `asst_n7_v65k` | `2048` / `512` | `n=7, p=0.0, 65K` | `15,691` | `6.0` | `98.6 / 81.4 / 83.1` | `87.7` |
| `ctx12k_mm256_n7` | `12288` / `256` | `n=7, p=0.0, 65K` | `15,743` | `4.4` | `98.7 / 81.3 / 83.0` | `87.7` |
| `ctx8k_mm512_n5_v65k` | `8192` / `512` | `n=5, p=0.0, 65K` | `15,731` | `4.4` | `94.2 / 77.6 / 77.7` | `83.2` |
| `ctx8k_mm512_n6_v65k` | `8192` / `512` | `n=6, p=0.0, 65K` | `15,731` | `4.4` | `100.8 / 80.2 / 80.1` | `87.0` |
| `ctx8k_mm512_n7_v65k` | `8192` / `512` | `n=7, p=0.0, 65K` | `15,731` | `4.4` | `98.5 / 81.3 / 83.0` | `87.6` |
| `ctx8k_mm512_n7_v65k_p03` | `8192` / `512` | `n=7, p=0.3, 65K` | `15,731` | `4.5` | `98.4 / 81.6 / 83.2` | `87.7` |
| **`ctx8k_mm512_n7_vfull`** | **`8192` / `512`** | **`n=7, p=0.0, 262K`** | **`15,731`** | **`4.6`** | **`100.0 / 89.3 / 80.1`** | **`89.8`** |

Unlike 12B (where `65K` won because verify was `~19 ms`), 31B's `~45 ms` verify pass makes **full 262K draft vocab faster** because higher acceptance (`5.05 / 4.57 / 4.09 tok/round` vs `4.80 / 4.00 / 4.09`) outweighs the extra `1.8 ms` draft time (`5.4–5.6 ms` vs `3.6–3.7 ms`).

Note: `ctx=16384, max_m=256` barely missed fitting the GPU assistant drafter (`cudaMalloc: out of memory` during layer upload at `15,839 MiB`).

---

## 2. SWA Ring-Buffer Needle Recall

All needles past `1,536` tokens wrap around the 50 SWA layers' ring buffer while attending across the full 10 global layers:

| Mode | Needle | Prompt tokens | Prefill (tok/s) | Decode (tok/s) | Result |
|---|---|---:|---:|---:|---|
| `ctx=16K, max_m=512` (`nodraft`) | `2K` | `1,957` | `1,213.9` | `31.5` | PASS (`AZURE-7419`) |
| `ctx=16K, max_m=512` (`nodraft`) | `4K` | `3,877` | `1,157.6` | `30.7` | PASS (`AMBER-3310`) |
| `ctx=16K, max_m=512` (`nodraft`) | `8K` | `7,718` | `1,060.9` | `28.8` | PASS (`COBALT-9182`) |
| `ctx=16K, max_m=512` (`nodraft`) | `14K` | `13,478` | `958.7` | `26.9` | PASS (`EMERALD-5591`) |
| `ctx=12K, max_m=256` (`n=7, 65K`) | `2K` | `1,957` | `932.3` | **`123.8`** | PASS (`AZURE-7419`) |
| `ctx=12K, max_m=256` (`n=7, 65K`) | `8K` | `7,718` | `851.9` | **`119.3`** | PASS (`COBALT-9182`) |
| `ctx=12K, max_m=256` (`n=7, 65K`) | `11K` | `10,598` | `790.1` | **`105.1`** | PASS (`EMERALD-5591`) |

---

## 3. Frozen IP-615 40-Task Capability Suite (`temp=0.0`, `max_tokens=4096`)

Config: `ctx=8192, max_m=512, kb32, n=7, p=0.0, full 262K vocab, MISFIT_CUDA_RABITQ=0`:

| Benchmark | Pass | Notes |
|---|---:|---|
| `livecodebench_v6` | `8/10` | `abc388_d` & `arc195_e` hit 4,096t greedy cap |
| `math500` | `8/10` | `geometry/229` passed (1,103t); `algebra/1519` emitted exact `\frac{\sqrt{3}}{3}` inside unclosed `\boxed{` |
| `mmlu_pro_stem` | `9/10` | `MMLUPRO-10771` hit 4,096t greedy cap |
| `ifeval_tool` | `8/10` | **4/4 tool calls passed**; `ifeval_bullets_3` hit 4,096t cap; `ifeval_no_e` looped to 4,096t |
| **Overall** | **`33/40 (82.5%)`** | `stalls=0`, `degenerated=5`, **`20,480 / 35,343` (`57.9%`)** tokens in loops |

- **Sustained HTTP throughput:** **`89.5 tok/s`** (`35,343` tokens in `394.8 s`).
- **Inner speculative engine:** `6,409` rounds, `28,967 / 44,863` (`64.6%` accept), **`5.52 tok/round`**.

---

## 4. Split-RaBitQ Survivor-Cap Check (12B `z = 8.5`)

Tested `RQ_MAX_SURV=1024` groups (`131,072` rows) on Gemma 4 12B `4.5 bpw`, `kb32`, `z=8.5`:
- Overflows still fired at `pos=16, 17, 18, 44, 46` (`surv=1024>1024`).
- `7/7` exact parity vs full head (via `CR-657` fail-closed fallback), mean `tg = 57.2 tok/s` vs `57.8 tok/s` at `RQ_MAX_SURV=256` (`59.9 tok/s` at `z=4.5, RQ_MAX_SURV=256`).
- Cause: Stage 1 filters by **128-row group max**, which stays much looser than per-row screening at `z=8.5`. Reverted `RQ_MAX_SURV` to `256`.

---

## Verification & Hygiene

- Built cleanly with `cargo +1.101.0 build --release --features cuda --bin misfit-server` (`sm_120`, zero errors).
- GPU left idle after `SIGTERM` shutdown (`442 MiB` used; secondary GPU untouched at `245 MiB`).
- Changed files: `kernels/src/platform/cuda/{gemma_cuda.cu,gemma_fa_i8.cuh}`, `docs/c-completion_reports/CR-658-nvidia-rtx5060ti-gemma4-31b-swa-ring-assistant.md`.
- Public-repo hygiene scan verified clean (`rc=1`).
