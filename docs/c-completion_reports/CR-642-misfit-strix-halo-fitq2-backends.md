---
id: CR-642
title: "MISFIT Stage 04A: x86 AVX2/AVX-VNNI/AVX-512 VNNI and native HIP gfx1151 FITQ2 backends"
date: 2026-12-29
status: partial
slug: misfit-strix-halo-fitq2-backends
repos:
  - abliter8-ai/misfit
hosts:
  - "Strix Halo test host (ROCm 7.2.4 container, Radeon 8060S gfx1151 — hipcc ISA audit & C ABI verification)"
  - "Zen 5 test host (Ryzen AI 9 HX 370, rustc 1.96.0 — AVX2 / AVX-VNNI / AVX-512 VNNI tests, switches & fitq2bench)"
  - "Zen 3 test host (Ryzen 7 5800X, rustc 1.94.1 — AVX2 tests & fitq2bench)"
  - "Apple M1 Max host (64 GB, macOS, rustc 1.97.1 — ARM64 kernels tests & clippy)"
---

# CR-642 — MISFIT Stage 04A: x86 AVX2/AVX-VNNI/AVX-512 VNNI and native HIP `gfx1151` FITQ2 backends

> **Note:** Public, PII-scrubbed copy. Private hostnames, paths, and internal service details have been removed or normalized.

> **Verdict:** **PARTIAL** — Kernels and backend dispatch are landed (`abliter8-ai/misfit@f16d45b349dd5ab801900fdb70177199db640e98`) and verified on real Zen 3, Zen 5, Apple M1 Max, and Strix Halo `gfx1151` hardware with zero errors and zero GPU scratch spills. Full Rust `--features hip` binary linking and live end-to-end Strix Halo model serving remain open.

## 1. MISFIT Maturity Status

| Surface | Status | Boundary |
| --- | --- | --- |
| x86 AVX2 / AVX-VNNI / AVX-512 VNNI FITQ2 kernels + dispatch | **CPU verified** | Kernel parity, wide-`u8` saturation, switch docs, and single-thread `fitq2bench` passed on Zen 3 and Zen 5. |
| Native HIP `gfx1151` FITQ2 kernels (`fitq2_hip.hip`) | **Accelerated kernel verified (C ABI)** | `hipcc` ISA audit (0 spills, `slc dlc`, `v_dot4_i32_iu8`, `v_wmma_i32_16x16x16_iu8`) and C ABI driver passed across all 16/16 codes × 9 `M` sizes on real `gfx1151`. Not yet Rust-linked (`--features hip`) or end-to-end model-qualified. |
| End-to-end Strix Halo model serving (Nano 1.90 SNAP-GGUF / 3.15 CRUCIBLE) | **Not yet run** | Available Strix Halo hosts were occupied by active serving lanes (~6.9–13 GiB free RAM), lacked a Rust toolchain, and had no `.torc`/SNAP-GGUF FITQ2 weights staged on disk. |

## 2. Delivered

Commit [`f16d45b`](https://github.com/abliter8-ai/misfit/commit/f16d45b349dd5ab801900fdb70177199db640e98) (parent `2c75269`, 15 files, `+3338 / -42`) on `abliter8-ai/misfit` `main`:

- **Backend resolution and whole-matrix dispatch** (`kernels/src/quant/fitq2.rs`, `model/src/bin/torc-server.rs`, `model/src/layers/moe.rs`, `model/src/models/nemochonk/nemochonk.rs`, `SWITCHES.md`): Added `Fitq2Backend`, `Fitq2BackendInfo`, `resolve_backend()`, `backend_status()`, `backend_info()`, `active_backend()`, `prefers_whole_matrix_dispatch()`, and `try_fitq2_matmul_range()`. Documented `MISFIT_FITQ2_BACKEND`, `MISFIT_HIP`, and `MISFIT_HIP_DEV` (preserving `TORC_*` aliases). Server logs the selected backend/arch/device/fallback at startup and exits with code 2 when an explicitly forced backend is unavailable (no silent fallback). CPU row-tile splits are skipped when HIP prefers whole-matrix dispatch.
- **x86-64 FITQ2 kernels** (`kernels/src/platform/cpu/x86_fitq2.rs`, `kernels/src/platform/cpu/mod.rs`): AVX2+FMA Walsh-Hadamard (`hadamard_avx2_f32`) and A8 quantizer (`quantize_block_avx2_a8`), AVX-512 VNNI (`BM=4`, 4 rows/ZMM; checked before AVX-VNNI on Zen 5), AVX-VNNI (`BM=2`, 2 rows/YMM), and overflow-safe AVX2+FMA (`maddubs_epi16` for codes `0..=11`, `i16` widening for wide-`u8` codes `12..=15` where `u8` reaches `255` to prevent `maddubs` saturation).
- **Opt-in native ROCm HIP backend (`--features hip`, SPDX `MIT OR Apache-2.0`)** (`kernels/src/platform/hip/fitq2_hip.hip`, `kernels/src/platform/hip/mod.rs`, `kernels/build.rs`, `kernels/Cargo.toml`, `model/Cargo.toml`, `kernels/src/platform/mod.rs`, `kernels/src/lib.rs`): Targets `gfx1151` Wave32 with `0` bytes LDS, `0` VGPR scratch spills, `__builtin_nontemporal_load` (`slc dlc`) on weight tiles to protect the 32 MiB MALL, `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`) GEMV for `M=1..4`, `v_wmma_i32_16x16x16_iu8` WMMA for `M>=5`, on-device Wave32 WHT-128 + `svh`/`svh_zero` epilogue, explicit `gfx1151`-first device selection (excluding eGPUs such as `gfx1200`), resident content-fingerprinted slab cache (`SlabKey`), and reusable device scratch workspace.
- **Microbenchmark harness** (`kernels/examples/fitq2bench.rs`): Single-thread benchmark across `4096x4096` and `1536x4096`, codes `fq2`, `fq3p5`, `fq4`, and `plain8`, and `M ∈ {1, 4, 32}`.

## 3. Verification Evidence

### Strix Halo `gfx1151` (Radeon 8060S, `docker.io/rocm/dev-ubuntu-24.04:7.2.4`, ROCm 7.2.4, `ROCR_VISIBLE_DEVICES=0`)

- **Compile & ISA audit:** `hipcc -O3 -std=c++17 -fPIC -Wall -Wextra --offload-arch=gfx1151` succeeded with 0 warnings; `130` kernels; `scratch_store/load count: 0`; `private_segment_fixed_size non-zero: 0`; `max vgpr_count: 155`; `slc dlc count: 1486`; both `v_dot4_i32_iu8` and `v_wmma_i32_16x16x16_iu8` confirmed in ISA.
- **C ABI execution:** Selected `dev_id=0 name="Radeon 8060S Graphics" arch="gfx1151" integrated=1 warp_size=32`. Passed `ALL_HIP_TESTS_PASS` across all 16/16 FITQ2 codes (`fq0p5`..`plain8`) and all 9 `M` sizes (`1, 2, 3, 4, 5, 16, 17, 33, 65`) with 0-error exact raw `i32` MAC parity on GEMV & WMMA, extreme `plain8` `0xFF × -128/+127`, on-device WHT-128 epilogue cosine `>= 0.9999`, dead-row `== 0.0`, and `y_stride` guard band intact.
- **Co-resident smoke timing** (`4096x4096` `fq3p5`, 7.00 MiB tiles, including H2D/D2H, while existing services ran on the host): `M=1` `0.155 ms` (`47.4 GB/s eff`), `M=4` `0.119 ms` (`61.7 GB/s eff`), `M=32` `0.284 ms` (`25.8 GB/s eff`).

### Zen 5 test host (Ryzen AI 9 HX 370, rustc 1.96.0 — same x86 ISA as Strix Halo)

- **Tests & dispatch:** `cargo test --release -p torc-kernels --lib fitq2` passed `5/5` (`0.55s`); `cargo test -p torc-model --test switches` passed `1/1` (`0.01s`). Auto-selected `x86-avx512-vnni`; `MISFIT_VNNI=0` resolved to `x86-avx2`; forced `MISFIT_FITQ2_BACKEND=hip` surfaced `requested FITQ2 backend 'hip' is unavailable: binary was built without --features hip`.
- **Single-thread `fitq2bench`** (`max_err=0.00e0` on every row):

| Shape | Code | M | Scalar (ms) | AVX2 (ms) | AVX-VNNI (ms) | AVX-512 VNNI (ms) | Best speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4096x4096` | `fq2` | 1 | 9.491 | 2.291 | 2.199 | 1.794 | 5.3× |
| `4096x4096` | `fq2` | 4 | 37.958 | 5.064 | 4.679 | 2.209 | 17.2× |
| `4096x4096` | `fq2` | 32 | 228.959 | 31.690 | 28.358 | 13.699 | 16.7× |
| `4096x4096` | `fq3p5` | 1 | 13.007 | 6.885 | 6.699 | 5.184 | 2.5× |
| `4096x4096` | `fq3p5` | 4 | 51.151 | 14.135 | 13.577 | 5.108 | 10.0× |
| `4096x4096` | `fq3p5` | 32 | 406.904 | 113.875 | 108.894 | 43.318 | 9.4× |
| `4096x4096` | `fq4` | 1 | 7.780 | 3.032 | 3.036 | 3.051 | 2.6× (AVX2) |
| `4096x4096` | `fq4` | 4 | 30.974 | 6.746 | 6.319 | 3.227 | 9.6× |
| `4096x4096` | `fq4` | 32 | 245.085 | 52.623 | 50.073 | 25.562 | 9.6× |
| `4096x4096` | `plain8` | 1 | 3.617 | 0.697 | 0.579 | 1.187 | 6.2× (AVX-VNNI) |
| `4096x4096` | `plain8` | 4 | 14.460 | 1.712 | 1.244 | 1.484 | 11.6× (AVX-VNNI) |
| `4096x4096` | `plain8` | 32 | 125.151 | 16.129 | 10.921 | 12.168 | 11.5× (AVX-VNNI) |
| `1536x4096` | `fq2` | 1 | 2.689 | 0.658 | 0.634 | 0.528 | 5.1× |
| `1536x4096` | `fq2` | 4 | 10.779 | 1.440 | 1.340 | 0.688 | 15.7× |
| `1536x4096` | `fq2` | 32 | 84.636 | 11.439 | 10.454 | 5.292 | 16.0× |
| `1536x4096` | `fq3p5` | 1 | 4.764 | 2.604 | 2.556 | 1.994 | 2.4× |
| `1536x4096` | `fq3p5` | 4 | 19.191 | 5.277 | 5.167 | 2.055 | 9.3× |
| `1536x4096` | `fq3p5` | 32 | 150.760 | 42.311 | 42.291 | 16.587 | 9.1× |
| `1536x4096` | `fq4` | 1 | 2.892 | 1.137 | 1.093 | 1.146 | 2.6× (AVX-VNNI) |
| `1536x4096` | `fq4` | 4 | 11.518 | 2.546 | 2.406 | 1.292 | 8.9× |
| `1536x4096` | `fq4` | 32 | 92.724 | 19.821 | 17.833 | 9.770 | 9.5× |
| `1536x4096` | `plain8` | 1 | 1.405 | 0.215 | 0.158 | 0.530 | 8.9× (AVX-VNNI) |
| `1536x4096` | `plain8` | 4 | 5.969 | 0.517 | 0.342 | 0.557 | 17.5× (AVX-VNNI) |
| `1536x4096` | `plain8` | 32 | 43.930 | 3.828 | 2.854 | 4.415 | 15.4× (AVX-VNNI) |

### Zen 3 test host (Ryzen 7 5800X, rustc 1.94.1, pure AVX2)

- **Tests & bench:** `cargo test --release -p torc-kernels --lib fitq2` passed `5/5` (`0.56s`); auto-selected `x86-avx2`; forced `hip` surfaced the explicit missing-feature error.
- Single-thread `fitq2bench` achieved `max_err=0.00e0` across all shapes/codes with `1.7×–14.3×` speedups over scalar (e.g., `4096x4096 fq2 M=32`: `372.509 → 56.952 ms`, `6.5×`; `4096x4096 plain8 M=4`: `26.392 → 2.603 ms`, `10.1×`; `1536x4096 plain8 M=32`: `90.842 → 6.347 ms`, `14.3×`; `1536x4096 fq3p5 M=1`: `6.267 → 3.652 ms`, `1.7×`).

### Apple M1 Max host (64 GB, macOS, `aarch64-apple-darwin`, rustc 1.97.1)

- **Tests:** `cargo test --locked --release -p torc-kernels --lib fitq2` passed `4/4` (`0.36s`); `cargo clippy --locked -p torc-kernels --all-targets` reported only pre-existing `unknown_lints` for `clippy::chunks_exact_to_as_chunks`.

### Safety & Hygiene

- Existing services on the Strix Halo test host remained untouched and active.
- Temporary verification directories were removed after runs.
- `abliter8-ai/misfit` diff scanned clean for private hostnames, internal IPs, and local paths. New HIP code is licensed `MIT OR Apache-2.0` (no AGPL code).

## 4. Known Findings & Pre-existing Caveats

- **Zen 5 `plain8` micro-finding:** AVX-VNNI (`1.244 ms` at `4096x4096 M=4`) beats AVX-512 VNNI (`1.484 ms`) because `decode_4rows_zmm` gathers `plain8` words via `_mm512_setr_epi32` instead of a direct `_mm512_loadu_si512`. Easy follow-up optimisation.
- **Pre-existing toolchain gates (out of scope, untouched):**
  - Zen 3 test host (`rustc 1.94.1`): `torc-model` fails with `E0658: use of unstable library feature atomic_try_update` at `model/src/runtime/ecache_own.rs:193` (stabilised in Rust 1.96; builds cleanly on the Zen 5 test host with `rustc 1.96.0`).
  - Apple M1 Max host default `rustc 1.97.1`: `torc-model` fails with `E0658: use of unstable library feature stdarch_neon_dotprod` in `model/src/models/nemochonk/nemochonk.rs` ([CR-641](./CR-641-misfit-engine-identity.md) built with Rust `1.101.0` on macOS).

## 5. Not Yet Verified / Remaining Stage 04A Work

- Full Rust build and test run with `--features hip` (`cargo test --release -p torc-kernels --features hip --lib fitq2` and `cargo build --release --features torc-model/hip --bin misfit-server --bin misfit-run`) inside a ROCm 7.2.4 + Rust `>= 1.96` environment on a Strix Halo host.
- End-to-end conversion/plan check, load, numerical parity (CPU scalar/AVX-512 vs HIP), and serving benchmark of pinned NemoChonk Nano 1.90 SNAP-GGUF (and later 3.15 CRUCIBLE once the `exl3_fitq_safetensors` reader lands) on an idle Strix Halo host.
- Evaluate persistent device-side activations, KV, and grouped expert batching to eliminate host-device round-trips in `fitq2_matmul_range` before promoting HIP throughput claims.
