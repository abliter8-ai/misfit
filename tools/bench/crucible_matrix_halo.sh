#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Hardened Strix Halo (gfx1151) SNAP 1.90 control + CRUCIBLE 1.90 & 3.15 import, parity,
# paired A/B batching, GPU verify/rollback, and MTP/suffix verification matrix.
# Hardware-dependent validation script: run on a dedicated Strix Halo host once released.
set -euo pipefail
umask 077

# ---------------------------------------------------------------------------
# 1. Fail-fast input & tooling validation (no silent skips)
# ---------------------------------------------------------------------------
: "${WORK_ROOT:?Set an absolute private working directory}"
: "${MISFIT_SRC:?Set path to misfit checkout}"
: "${SNAP_190_TORC:?Set path to frozen SNAP 1.90 .torc control}"
: "${PACK_190:?Set path to CRUCIBLE 1.90 pack directory}"
: "${PACK_315:?Set path to CRUCIBLE 3.15 pack directory}"
: "${WL_DIR:?Set path to frozen workload fixtures directory}"
: "${BENCH_WL_PY:?Set path to workload benchmark driver}"
: "${BENCH_CONC_PY:?Set path to concurrency benchmark driver}"
: "${WATCH_RUN_PY:?Set path to 1-Hz CPU/RAM telemetry sampler}"
: "${WATCH_GPU_PY:?Set path to 1-Hz GPU telemetry sampler}"
: "${KL_PARITY_CMD:?Set command/script for full-logit KL parity gate (takes <torc> <out_json>)}"

: "${PYTHON_BIN:=python3}"
: "${HIP_ARCH:=gfx1151}"
: "${HIP_DEV:=$HIP_ARCH}"
: "${BIN_DIR:=$WORK_ROOT/build/hip/release}"
: "${CPU_BIN_DIR:=$WORK_ROOT/build/cpu/release}"
: "${PORT:=18731}"
: "${THREADS:=8}"
: "${AVAIL_FLOOR_GIB:=8}"
: "${PAIRED_REPEATS:=3}"
: "${RUN_ID:=crucible-matrix-${HIP_ARCH}-$(date -u +%Y%m%dT%H%M%SZ)}"

if [ "$PAIRED_REPEATS" -lt 3 ]; then
  echo "FAIL: PAIRED_REPEATS must be >= 3 (got $PAIRED_REPEATS)" >&2
  exit 1
fi

for req_file in \
  "$SNAP_190_TORC" "$BENCH_WL_PY" "$BENCH_CONC_PY" "$WATCH_RUN_PY" "$WATCH_GPU_PY" \
  "$BIN_DIR/misfit-server" "$CPU_BIN_DIR/misfit" "$MISFIT_SRC/tools/fitq2_import.py" \
  "$MISFIT_SRC/tools/test_fitq2_import.py"; do
  if [ ! -e "$req_file" ]; then
    echo "FAIL: required file missing: $req_file" >&2
    exit 1
  fi
done

for req_dir in "$PACK_190" "$PACK_315" "$WL_DIR"; do
  if [ ! -d "$req_dir" ]; then
    echo "FAIL: required directory missing: $req_dir" >&2
    exit 1
  fi
done

RUN="$WORK_ROOT/runs/$RUN_ID"
mkdir -p "$RUN"
echo "idle" > "$RUN/phase"
: > "$RUN/pids"

# ---------------------------------------------------------------------------
# 2. Continuous 1-Hz CPU / RAM / GPU telemetry with cleanup trap
# ---------------------------------------------------------------------------
WPID=""
GPID=""
SPID=""
cleanup() {
  echo "cooldown" > "$RUN/phase" || true
  if [ -n "$SPID" ]; then
    kill -TERM "$SPID" 2>/dev/null || true
    wait "$SPID" 2>/dev/null || true
    SPID=""
  fi
  sleep 2 || true
  if [ -n "$WPID" ]; then
    kill -INT "$WPID" 2>/dev/null || true
    wait "$WPID" 2>/dev/null || true
    WPID=""
  fi
  if [ -n "$GPID" ]; then
    kill -INT "$GPID" 2>/dev/null || true
    wait "$GPID" 2>/dev/null || true
    GPID=""
  fi
}
trap cleanup EXIT INT TERM

"$PYTHON_BIN" "$WATCH_RUN_PY" "$RUN" "$AVAIL_FLOOR_GIB" >"$RUN/watch_run.stdout.log" 2>&1 &
WPID=$!
"$PYTHON_BIN" "$WATCH_GPU_PY" "$RUN" >"$RUN/watch_gpu.stdout.log" 2>&1 &
GPID=$!
sleep 3
if ! kill -0 "$WPID" 2>/dev/null || ! kill -0 "$GPID" 2>/dev/null; then
  echo "FAIL: telemetry samplers failed to stay alive" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 3. Execute unit, switches, importer, and gfx1151 0-spill ISA gates
# ---------------------------------------------------------------------------
echo "gate_unit_and_isa" > "$RUN/phase"
echo "=== 0. EXECUTING UNIT, SWITCHES, IMPORTER & 0-SPILL ISA GATES ($HIP_ARCH) ==="
(
  cd "$MISFIT_SRC"
  CARGO_TARGET_DIR="$WORK_ROOT/build/hip" MISFIT_HIP_ARCH="$HIP_ARCH" MISFIT_HIP_DEV="$HIP_DEV" \
    cargo test --locked --release -p torc-kernels --features hip --lib fitq2 | tee "$RUN/gate_fitq2.log"
  CARGO_TARGET_DIR="$WORK_ROOT/build/hip" MISFIT_HIP_ARCH="$HIP_ARCH" MISFIT_HIP_DEV="$HIP_DEV" \
    cargo test --locked --release -p torc-kernels --features hip --lib hip_dense_gdp_batch_slots_parity | tee "$RUN/gate_gdp_batch.log"
  CARGO_TARGET_DIR="$WORK_ROOT/build/hip" MISFIT_HIP_ARCH="$HIP_ARCH" MISFIT_HIP_DEV="$HIP_DEV" \
    cargo test --locked --release -p torc-kernels --features hip --lib hip_dense_gdp_fitq2_mixed_parity | tee "$RUN/gate_gdp_fitq2.log"
  CARGO_TARGET_DIR="$WORK_ROOT/build/hip" MISFIT_HIP_ARCH="$HIP_ARCH" MISFIT_HIP_DEV="$HIP_DEV" \
    cargo test --locked --release -p torc-kernels --features hip --lib hip_mqa_batch_slots_parity | tee "$RUN/gate_mqa_batch.log"
  CARGO_TARGET_DIR="$WORK_ROOT/build/hip" MISFIT_HIP_ARCH="$HIP_ARCH" MISFIT_HIP_DEV="$HIP_DEV" \
    cargo test --locked --release -p torc-model --features hip --test switches | tee "$RUN/gate_switches.log"
  "$PYTHON_BIN" "$MISFIT_SRC/tools/test_fitq2_import.py" -v | tee "$RUN/gate_importer.log"
)

# Verify Wave32 + zero-spill ISA on target HIP arch by unbundling .hip_fatbin from compiled *_hip.o objects.
find_llvm_tool() {
  local tool="$1" override="$2"
  if [ -n "$override" ] && [ -x "$override" ]; then echo "$override"; return 0; fi
  if [ -x "/opt/rocm/llvm/bin/$tool" ]; then echo "/opt/rocm/llvm/bin/$tool"; return 0; fi
  if command -v "$tool" >/dev/null 2>&1; then command -v "$tool"; return 0; fi
  return 1
}
OBJCOPY_BIN="$(find_llvm_tool llvm-objcopy "${LLVM_OBJCOPY:-}" || true)"
BUNDLER_BIN="$(find_llvm_tool clang-offload-bundler "${CLANG_OFFLOAD_BUNDLER:-}" || true)"
READOBJ_BIN="$(find_llvm_tool llvm-readobj "${LLVM_READOBJ:-}" || true)"
if [ -n "$OBJCOPY_BIN" ] && [ -n "$BUNDLER_BIN" ] && [ -n "$READOBJ_BIN" ]; then
  "$PYTHON_BIN" - "$WORK_ROOT/build/hip/release/build" "$HIP_ARCH" "$OBJCOPY_BIN" "$BUNDLER_BIN" "$READOBJ_BIN" "$RUN/gate_isa_spills.json" <<'PY'
import glob, json, os, re, subprocess, sys, tempfile
build_dir, hip_arch, objcopy_bin, bundler_bin, readobj_bin, out_json = sys.argv[1:7]
objs = sorted(glob.glob(os.path.join(build_dir, "torc-kernels-*", "out", "*_hip.o")))
if not objs:
    sys.stderr.write(f"FAIL: no *_hip.o objects found under {build_dir}\n")
    sys.exit(1)
total_kernels = 0
spills = []
non_wave32 = []
per_obj = {}
with tempfile.TemporaryDirectory() as td:
    for obj in objs:
        base = os.path.basename(obj)
        fb = os.path.join(td, base + ".hipfb")
        co = os.path.join(td, base + ".co")
        subprocess.check_call([objcopy_bin, "--dump-section", f".hip_fatbin={fb}", obj], stderr=subprocess.DEVNULL)
        subprocess.check_call([
            bundler_bin, "--type=o", f"--targets=hipv4-amdgcn-amd-amdhsa--{hip_arch}",
            f"--input={fb}", f"--output={co}", "--unbundle",
        ], stderr=subprocess.DEVNULL)
        notes = subprocess.check_output([readobj_bin, "--notes", co], text=True, errors="ignore")
        names = re.findall(r"\.name:\s+(\S+)", notes)
        privs = [int(x) for x in re.findall(r"\.private_segment_fixed_size:\s+(\d+)", notes)]
        waves = [int(x) for x in re.findall(r"\.wavefront_size:\s+(\d+)", notes)]
        per_obj[base] = len(names)
        total_kernels += len(names)
        for nm, pv, wf in zip(names, privs, waves):
            if pv > 0:
                spills.append({"object": base, "kernel": nm, "private_segment_fixed_size": pv})
            if wf != 32:
                non_wave32.append({"object": base, "kernel": nm, "wavefront_size": wf})
res = {
    "hip_arch": hip_arch,
    "objects": per_obj,
    "total_kernels": total_kernels,
    "nonzero_scratch_count": len(spills),
    "non_wave32_count": len(non_wave32),
    "spills": spills[:20],
    "non_wave32": non_wave32[:20],
}
with open(out_json, "w") as f:
    json.dump(res, f, indent=2)
if total_kernels == 0:
    sys.stderr.write(f"FAIL: zero {hip_arch} kernels audited across {objs}\n")
    sys.exit(1)
if spills or non_wave32:
    sys.stderr.write(f"FAIL: {len(spills)} spills, {len(non_wave32)} non-Wave32 kernels on {hip_arch}\n")
    sys.exit(1)
print(f"ISA_GATE_OK {hip_arch}: {total_kernels} kernels audited across {len(objs)} objects (0 spills, 100% Wave32)")
PY
else
  echo "FAIL: llvm-objcopy, clang-offload-bundler, and llvm-readobj are required for $HIP_ARCH 0-spill gate" >&2
  exit 1
fi

# ---------------------------------------------------------------------------
# 4. Pack import + KL parity gate helper
# ---------------------------------------------------------------------------
import_pack() {
  local label="$1" pack_dir="$2" out_torc="$3"
  local tmp_gguf="$RUN/${label}.tmp.gguf"
  local receipt="$RUN/${label}.import.json"
  echo "import_${label}" > "$RUN/phase"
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

run_kl_parity_gate() {
  local label="$1" torc_path="$2"
  local out_json="$RUN/${label}.kl_parity.json"
  echo "kl_parity_${label}" > "$RUN/phase"
  echo "=== KL PARITY GATE: $label ==="
  $KL_PARITY_CMD "$torc_path" "$out_json"
  if [ ! -s "$out_json" ]; then
    echo "FAIL: KL parity evidence missing or empty: $out_json" >&2
    exit 1
  fi
}

verify_telemetry_window() {
  local tag="$1"
  "$PYTHON_BIN" - "$RUN/resources.jsonl" "$AVAIL_FLOOR_GIB" "$tag" <<'PY'
import json, sys
path, floor_gib, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3]
rows = []
with open(path) as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("phase") == tag:
            rows.append(r)
if not rows:
    sys.stderr.write(f"FAIL: no telemetry rows recorded for phase {tag}\n")
    sys.exit(1)
avail_min = min(r["mem_kib"]["MemAvailable"] / (1024 * 1024) for r in rows)
pswp0 = rows[0].get("vm", {}).get("pswpout", 0)
pswp1 = rows[-1].get("vm", {}).get("pswpout", 0)
if avail_min < floor_gib:
    sys.stderr.write(f"FAIL: {tag} avail_min={avail_min:.2f} GiB < floor {floor_gib:.2f} GiB\n")
    sys.exit(1)
if pswp1 > pswp0:
    sys.stderr.write(f"FAIL: {tag} swap activity detected (pswpout {pswp0} -> {pswp1})\n")
    sys.exit(1)
print(f"TELEMETRY_OK {tag}: rows={len(rows)} avail_min={avail_min:.2f}GiB pswpout_delta={pswp1 - pswp0}")
PY
}

verify_output_hashes() {
  local baseline_json="$1" candidate_json="$2" label="$3"
  "$PYTHON_BIN" - "$baseline_json" "$candidate_json" "$label" <<'PY'
import json, sys
base_p, cand_p, label = sys.argv[1], sys.argv[2], sys.argv[3]
with open(base_p) as f:
    base = json.load(f)
with open(cand_p) as f:
    cand = json.load(f)

def extract_hashes(obj):
    out = {}
    if isinstance(obj, dict):
        for list_key in ("results", "clients", "slots"):
            if list_key in obj and isinstance(obj[list_key], list):
                for i, r in enumerate(obj[list_key]):
                    if not isinstance(r, dict):
                        continue
                    k = r.get("name") or r.get("id") or r.get("slot") or str(i)
                    h = r.get("output_sha256")
                    if h:
                        out[str(k)] = h
        if not out and "output_sha256" in obj:
            out["default"] = obj["output_sha256"]
    elif isinstance(obj, list):
        for i, r in enumerate(obj):
            if isinstance(r, dict) and r.get("output_sha256"):
                out[str(r.get("name") or r.get("id") or r.get("slot") or str(i))] = r["output_sha256"]
    return out

bh = extract_hashes(base)
ch = extract_hashes(cand)
if not bh or not ch:
    sys.stderr.write(f"FAIL: missing output_sha256 in {base_p} or {cand_p} ({label})\n")
    sys.exit(1)
for k, v in bh.items():
    if ch.get(k) != v:
        sys.stderr.write(f"FAIL: output_sha256 mismatch for {label} workload={k}: base={v} cand={ch.get(k)}\n")
        sys.exit(1)
print(f"HASH_PARITY_OK {label}: {len(bh)}/{len(bh)} exact output_sha256 matches")
PY
}

# ---------------------------------------------------------------------------
# 5. Server runner with strict backend / MTP / profiling assertions
# ---------------------------------------------------------------------------
run_server_case() {
  local tag="$1" model="$2" slots="$3" ctx="$4" mtp="$5" suffix="$6"
  local gdp_batch="$7" dense_batch_m="$8" gdp_verify="$9" mqa_batch="${10}"
  local log="$RUN/${tag}.server.log"
  echo "$tag" > "$RUN/phase"
  echo "=== CASE $tag (slots=$slots ctx=$ctx mtp=$mtp suffix=$suffix gdp_batch=$gdp_batch dense_m=$dense_batch_m gdp_verify=$gdp_verify mqa_batch=$mqa_batch) ==="
  MISFIT_FITQ2_BACKEND=hip \
  MISFIT_HIP_DEV="$HIP_DEV" \
  MISFIT_HIP_PREWARM=1 \
  MISFIT_HIP_PROF=1 \
  MISFIT_HIP_MOE_BATCH=1 \
  MISFIT_HIP_FITQ2_MODE=a16 \
  MISFIT_HIP_DENSE=1 \
  MISFIT_HIP_DENSE_FAST=1 \
  MISFIT_HIP_DENSE_BATCH_M="$dense_batch_m" \
  MISFIT_HIP_DENSE_WMMA256=1 \
  MISFIT_HIP_Q6K_CONTIG=1 \
  MISFIT_HIP_MOE_SH_FUSE=1 \
  MISFIT_HIP_MOE_FAST=0 \
  MISFIT_HIP_MQA=1 \
  MISFIT_HIP_MQA_MIN_AVAIL=0 \
  MISFIT_HIP_MQA_BATCH="$mqa_batch" \
  MISFIT_HIP_GDP=1 \
  MISFIT_HIP_GDP_BATCH="$gdp_batch" \
  MISFIT_HIP_GDP_VERIFY="$gdp_verify" \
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
  SPID=$!
  echo "$SPID" > "$RUN/pids"

  local ok=0 health_json=""
  for _ in $(seq 1 180); do
    if ! kill -0 "$SPID" 2>/dev/null; then
      echo "FAIL: server exited early for $tag" >&2
      tail -n 60 "$log" >&2 || true
      exit 1
    fi
    if health_json="$(curl -fsS -m 2 "http://127.0.0.1:${PORT}/health" 2>/dev/null)"; then
      ok=1
      break
    fi
    sleep 1
  done
  if [ "$ok" -ne 1 ]; then
    echo "FAIL: health timeout for $tag" >&2
    tail -n 60 "$log" >&2 || true
    exit 1
  fi
  echo "$health_json" > "$RUN/${tag}.health.json"

  # Assert requested HIP backend is active and MTP head is present when mtp > 0.
  if ! grep -qi "$HIP_DEV" "$log"; then
    echo "FAIL: requested $HIP_DEV HIP backend not confirmed in $log" >&2
    exit 1
  fi
  if [ "$mtp" -gt 0 ]; then
    if ! grep -Eq "mtp|blk\.40|draft" "$log"; then
      echo "FAIL: mtp=$mtp requested for $tag but MTP head activation not found in $log" >&2
      exit 1
    fi
  fi

  "$PYTHON_BIN" "$BENCH_WL_PY" "$PORT" "$WL_DIR" "$RUN/${tag}.wl.json" | tee "$RUN/${tag}.wl.log"
  if [ "$slots" -ge 2 ]; then
    "$PYTHON_BIN" "$BENCH_CONC_PY" "$PORT" "$RUN/${tag}.c${slots}.json" batch "$slots" | tee "$RUN/${tag}.c${slots}.log"
  fi

  kill -TERM "$SPID" 2>/dev/null || true
  wait "$SPID" 2>/dev/null || true
  SPID=""
  : > "$RUN/pids"
  sleep 2

  verify_telemetry_window "$tag"
}

run_paired_ab() {
  local prefix="$1" model="$2" slots="$3" ctx="$4" mtp="$5" suffix="$6"
  local a_gb="$7" a_dm="$8" a_gv="$9" a_mb="${10}"
  local b_gb="${11}" b_dm="${12}" b_gv="${13}" b_mb="${14}"
  local hash_ref="${15}"
  for rep in $(seq 1 "$PAIRED_REPEATS"); do
    if [ $((rep % 2)) -eq 1 ]; then
      run_server_case "${prefix}_r${rep}_A" "$model" "$slots" "$ctx" "$mtp" "$suffix" "$a_gb" "$a_dm" "$a_gv" "$a_mb"
      run_server_case "${prefix}_r${rep}_B" "$model" "$slots" "$ctx" "$mtp" "$suffix" "$b_gb" "$b_dm" "$b_gv" "$b_mb"
    else
      run_server_case "${prefix}_r${rep}_B" "$model" "$slots" "$ctx" "$mtp" "$suffix" "$b_gb" "$b_dm" "$b_gv" "$b_mb"
      run_server_case "${prefix}_r${rep}_A" "$model" "$slots" "$ctx" "$mtp" "$suffix" "$a_gb" "$a_dm" "$a_gv" "$a_mb"
    fi
    verify_output_hashes "$hash_ref" "$RUN/${prefix}_r${rep}_A.wl.json" "${prefix}_r${rep}_A"
    verify_output_hashes "$hash_ref" "$RUN/${prefix}_r${rep}_B.wl.json" "${prefix}_r${rep}_B"
    if [ "$slots" -ge 2 ]; then
      verify_output_hashes "$RUN/${prefix}_r${rep}_A.c${slots}.json" "$RUN/${prefix}_r${rep}_B.c${slots}.json" "${prefix}_r${rep}_c${slots}"
    fi
  done
}

# ---------------------------------------------------------------------------
# 6. Frozen SNAP 1.90 control (all unverified optimisations OFF)
# ---------------------------------------------------------------------------
run_kl_parity_gate "snap190" "$SNAP_190_TORC"
run_server_case "snap190_ctrl_s1"   "$SNAP_190_TORC" 1  32768 0 0 0 0 0 0
run_server_case "snap190_suffix_s1" "$SNAP_190_TORC" 1  32768 0 1 0 0 0 0
verify_output_hashes "$RUN/snap190_ctrl_s1.wl.json" "$RUN/snap190_suffix_s1.wl.json" "snap190_suffix_s1"
# Interleaved paired A/B (>=3 repeats): c=4 multi-slot GDP_BATCH + MQA_BATCH (DENSE_BATCH_M kept OFF pending fix)
run_paired_ab "snap190_c4_batch" "$SNAP_190_TORC" 4 131072 0 0 \
  0 0 0 0 \
  1 0 0 1 \
  "$RUN/snap190_ctrl_s1.wl.json"

# ---------------------------------------------------------------------------
# 7. CRUCIBLE 1.90 & 3.15 packs (import -> KL parity -> plain/suffix/MTP -> paired A/B)
# ---------------------------------------------------------------------------
for pack_spec in "c190:$PACK_190:${TORC_190:-$WORK_ROOT/models/nemochonk-nano-fitq2-1.90bpw-crucible.torc}" \
                 "c315:$PACK_315:${TORC_315:-$WORK_ROOT/models/nemochonk-nano-fitq2-3.15bpw-crucible.torc}"; do
  IFS=: read -r plabel pdir ptorc <<<"$pack_spec"
  import_pack "$plabel" "$pdir" "$ptorc"
  run_kl_parity_gate "$plabel" "$ptorc"

  # Plain baseline (all opt-in flags OFF)
  run_server_case "${plabel}_plain_s1"    "$ptorc" 1 32768 0 0 0 0 0 0
  run_server_case "${plabel}_suffix_s1"   "$ptorc" 1 32768 0 1 0 0 0 0
  verify_output_hashes "$RUN/${plabel}_plain_s1.wl.json" "$RUN/${plabel}_suffix_s1.wl.json" "${plabel}_suffix_s1"

  # MTP depth sweep (control GDP_VERIFY=0) + exact greedy hash check
  for d in 2 3 4; do
    run_server_case "${plabel}_mtp${d}_s1" "$ptorc" 1 32768 "$d" 0 0 0 0 0
    verify_output_hashes "$RUN/${plabel}_plain_s1.wl.json" "$RUN/${plabel}_mtp${d}_s1.wl.json" "${plabel}_mtp${d}_s1"
  done
  # Paired A/B (>=3 repeats): GPU-resident speculative GDP verify/rollback (GDP_VERIFY=0 vs =1)
  run_paired_ab "${plabel}_mtp3_gdpverify" "$ptorc" 1 32768 3 1 \
    0 0 0 0 \
    0 0 1 0 \
    "$RUN/${plabel}_plain_s1.wl.json"
  # Paired A/B (>=3 repeats): c=4 multi-slot batching (GDP_BATCH + MQA_BATCH; DENSE_BATCH_M kept OFF pending fix)
  run_paired_ab "${plabel}_c4_batch" "$ptorc" 4 131072 0 0 \
    0 0 0 0 \
    1 0 0 1 \
    "$RUN/${plabel}_plain_s1.wl.json"
done

echo "CRUCIBLE_MATRIX_COMPLETE: $RUN"
