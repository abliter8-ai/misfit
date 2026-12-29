#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Reproducible Strix Halo (gfx1151) CRUCIBLE 1.90 & 3.15 import, parity, A/B batching, and MTP/suffix matrix.
# Hardware-dependent validation script: run on a dedicated Strix Halo host once released.
set -euo pipefail
umask 077

: "${WORK_ROOT:?Set an absolute private working directory}"
: "${MISFIT_SRC:?Set path to misfit checkout}"
: "${PYTHON_BIN:=python3}"
: "${BIN_DIR:=$WORK_ROOT/build/hip/release}"
: "${CPU_BIN_DIR:=$WORK_ROOT/build/cpu/release}"
: "${PORT:=18731}"
: "${THREADS:=8}"
: "${RUN_ID:=crucible-matrix-$(date -u +%Y%m%dT%H%M%SZ)}"

RUN="$WORK_ROOT/runs/$RUN_ID"
mkdir -p "$RUN"

echo "=== 0. UNIT & ISA SPILL GATE (gfx1151, 0 spills required) ==="
echo "  Expected pre-run checks on target ROCm 7.2.4 host:"
echo "    cargo test --locked --release -p torc-kernels --features hip --lib fitq2"
echo "    cargo test --locked --release -p torc-kernels --features hip --lib hip_dense_gdp_batch_slots_parity"
echo "    cargo test --locked --release -p torc-model --features hip --test switches"
echo "    $PYTHON_BIN $MISFIT_SRC/tools/test_fitq2_import.py -v"

import_pack() {
  local label="$1" pack_dir="$2" out_torc="$3"
  local tmp_gguf="$RUN/${label}.tmp.gguf"
  local receipt="$RUN/${label}.import.json"
  if [ -f "$out_torc" ]; then
    echo "=== REUSING VERIFIED $label: $out_torc ==="
    "$CPU_BIN_DIR/misfit" check "$out_torc"
    return 0
  fi
  echo "=== IMPORTING $label FROM $pack_dir ==="
  local extra=()
  if [ -n "${TEMPLATE_GGUF:-}" ]; then
    extra+=(--template-gguf "$TEMPLATE_GGUF")
  fi
  if [ -f "$pack_dir/mtp-s125-bf16-overlay.safetensors" ]; then
    extra+=(--mtp-overlay "$pack_dir/mtp-s125-bf16-overlay.safetensors")
  fi
  "$PYTHON_BIN" "$MISFIT_SRC/tools/fitq2_import.py" \
    "$pack_dir" \
    --format exl3_fitq \
    "${extra[@]}" \
    --out-gguf "$tmp_gguf" \
    --out-torc "$out_torc" \
    --misfit-bin "$CPU_BIN_DIR/misfit" \
    --receipt "$receipt"
  rm -f "$tmp_gguf"
}

run_server_case() {
  local tag="$1" model="$2" slots="$3" ctx="$4" mtp="$5" suffix="$6" gdp_batch="$7"
  local log="$RUN/${tag}.server.log"
  echo "=== CASE $tag (slots=$slots ctx=$ctx mtp=$mtp suffix=$suffix gdp_batch=$gdp_batch) ==="
  MISFIT_FITQ2_BACKEND=hip \
  MISFIT_HIP_DEV=gfx1151 \
  MISFIT_HIP_PREWARM=1 \
  MISFIT_HIP_MOE_BATCH=1 \
  MISFIT_HIP_FITQ2_MODE=a16 \
  MISFIT_HIP_DENSE=1 \
  MISFIT_HIP_DENSE_FAST=1 \
  MISFIT_HIP_DENSE_WMMA256=1 \
  MISFIT_HIP_Q6K_CONTIG=1 \
  MISFIT_HIP_MOE_SH_FUSE=1 \
  MISFIT_HIP_MOE_FAST=0 \
  MISFIT_HIP_MQA=1 \
  MISFIT_HIP_MQA_MIN_AVAIL=0 \
  MISFIT_HIP_GDP=1 \
  MISFIT_HIP_GDP_BATCH="$gdp_batch" \
  MISFIT_HIP_UMA=1 \
  MISFIT_BLOCK=512 \
  MISFIT_BLOCK_LONG=2048,2048 \
  MISFIT_SLOTS="$slots" \
  MISFIT_SLOT_CTX=32768 \
  MISFIT_SPIN_US=0 \
  MISFIT_MTP="$mtp" \
  MISFIT_SUFFIX_DRAFT="$suffix" \
  MISFIT_LM_HEAD_2S=0 \
  MISFIT_NEMO_DISK_MARKS=0 \
  "$BIN_DIR/misfit-server" "$model" "$PORT" "$THREADS" "$ctx" >"$log" 2>&1 &
  local spid=$!
  trap 'kill -TERM "$spid" 2>/dev/null || true; wait "$spid" 2>/dev/null || true' RETURN

  local ok=0
  for _ in $(seq 1 180); do
    if curl -fsS -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      ok=1
      break
    fi
    sleep 1
  done
  if [ "$ok" -ne 1 ]; then
    echo "FAIL health for $tag" >&2
    tail -n 40 "$log" >&2 || true
    return 1
  fi

  if [ -n "${BENCH_WL_PY:-}" ] && [ -n "${WL_DIR:-}" ]; then
    "$PYTHON_BIN" "$BENCH_WL_PY" "$PORT" "$WL_DIR" "$RUN/${tag}.wl.json" | tee "$RUN/${tag}.wl.log"
  fi
  if [ "$slots" -ge 2 ] && [ -n "${BENCH_CONC_PY:-}" ]; then
    "$PYTHON_BIN" "$BENCH_CONC_PY" "$PORT" "$RUN/${tag}.c${slots}.json" batch "$slots" | tee "$RUN/${tag}.c${slots}.log"
  fi

  kill -TERM "$spid" 2>/dev/null || true
  wait "$spid" 2>/dev/null || true
  trap - RETURN
  sleep 2
}

if [ -n "${PACK_190:-}" ]; then
  TORC_190="${TORC_190:-$WORK_ROOT/models/nemochonk-nano-fitq2-1.90bpw-crucible.torc}"
  import_pack "crucible_190" "$PACK_190" "$TORC_190"
  # Plain control + standalone suffix + MTP depth sweep + combined (enforce exact greedy output_sha256 parity)
  run_server_case "c190_plain_s1"      "$TORC_190" 1  32768 0 0 1
  run_server_case "c190_suffix_s1"     "$TORC_190" 1  32768 0 1 1
  run_server_case "c190_mtp2_s1"       "$TORC_190" 1  32768 2 0 1
  run_server_case "c190_mtp3_s1"       "$TORC_190" 1  32768 3 0 1
  run_server_case "c190_mtp4_s1"       "$TORC_190" 1  32768 4 0 1
  run_server_case "c190_mtp3_sfx_s1"   "$TORC_190" 1  32768 3 1 1
  # Multi-slot A/B: MISFIT_HIP_GDP_BATCH=0 (control) vs =1 (fused multi-slot GPU GDP + M=2..8 batched GEMV)
  run_server_case "c190_c4_gdpbatch0"  "$TORC_190" 4 131072 0 0 0
  run_server_case "c190_c4_gdpbatch1"  "$TORC_190" 4 131072 0 0 1
fi

if [ -n "${PACK_315:-}" ]; then
  TORC_315="${TORC_315:-$WORK_ROOT/models/nemochonk-nano-fitq2-3.15bpw-crucible.torc}"
  import_pack "crucible_315" "$PACK_315" "$TORC_315"
  run_server_case "c315_plain_s1"      "$TORC_315" 1  32768 0 0 1
  run_server_case "c315_suffix_s1"     "$TORC_315" 1  32768 0 1 1
  run_server_case "c315_mtp2_s1"       "$TORC_315" 1  32768 2 0 1
  run_server_case "c315_mtp3_s1"       "$TORC_315" 1  32768 3 0 1
  run_server_case "c315_mtp4_s1"       "$TORC_315" 1  32768 4 0 1
  run_server_case "c315_mtp3_sfx_s1"   "$TORC_315" 1  32768 3 1 1
  run_server_case "c315_c4_gdpbatch0"  "$TORC_315" 4 131072 0 0 0
  run_server_case "c315_c4_gdpbatch1"  "$TORC_315" 4 131072 0 0 1
fi

echo "CRUCIBLE_MATRIX_COMPLETE: $RUN"
