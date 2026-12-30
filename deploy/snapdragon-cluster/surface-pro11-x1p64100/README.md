# Surface Pro 11 (Snapdragon X Plus `X1P-64-100`) Linux Setup

Reproducible, PII-free configuration for running **MISFIT** with all three accelerators (**10-core Oryon CPU + Hexagon v73 NPU + Adreno X1-85 GPU**) on a **Microsoft Surface Pro 11th Edition (LCD)** running Linux ARM64 (tested on Arch/Omarchy Linux kernel `7.3.8`).

Full benchmark results and root-cause analysis: [CR-648](../../../docs/c-completion_reports/CR-648-misfit-snapdragon-x-plus-surface-pro-11-bringup-and-tri-engine.md).

---

## 1. Fix LPDDR5X-8448 Memory Bandwidth (`scmi_memlat`)

Stock `x1p64100-microsoft-denali.dtb` omits `/firmware/scmi/protocol@80`, leaving DRAM stuck around ~45 GB/s instead of full LPDDR5X-8448 (`4,224 MHz` / `8,448 MT/s`, `101+ GB/s` measured).

1. Confirm firmware supports SCMI protocol `0x80` (`qcom,scmi-memlat`):
   - Check `/sys/class/devfreq/` — if `ddr` is missing, apply `scmi-memlat-overlay.dts` (or patch `/firmware/scmi` in a copy of `x1p64100-microsoft-denali.dtb` to include `protocol@80 { reg = <0x80>; };`).
2. Keep the original DTB and bootloader config backed up before pointing your UKI/bootloader at the patched `x1p64100-microsoft-denali-memlat.dtb`, then rebuild UKI and reboot.
3. Verify after reboot:
   ```bash
   cat /sys/class/devfreq/ddr/available_frequencies   # expects up to 4224000000 (4,224 MHz = 8,448 MT/s)
   cat /sys/class/devfreq/llcc/cur_freq               # expects 1066000000
   ```

---

## 2. Enable Hexagon v73 NPU (Queue Monitor Firmware)

Microsoft Surface Pro 11 ships `CDSP.HT.2.9.c1-00078-HAMOA-1` firmware, which requires **both** OEM-matched CDSP shells and a Queue Monitor–patched `libcdsprpc.so`.

1. **Extract matching CDSP shells** from the device's own Windows DriverStore (`qcnspmcdm_ext_cdsp8380.inf_arm64_*/CDSP/`, verified by matching `qccdsp8380.mbn` SHA-256 against `/lib/firmware/qcom/x1e80100/microsoft/Denali/qccdsp8380.mbn.xz`) into `/usr/lib/dsp/cdsp/`:
   - `fastrpc_shell_unsigned_3`, `fastrpc_shell_3`, `libc++.so.1`, `libc++abi.so.1`, and companion `.so` files.
2. **Install Queue Monitor–patched `fastrpc`** (e.g. `omarchy/fastrpc >= 1.0.10-2` with `DSPQUEUE_QUEUE_MONITOR=2` support):
   ```bash
   sudo gpasswd -a "$USER" fastrpc
   sudo systemctl enable --now cdsprpcd.service
   ```
3. **Never run `misfit-server` as `root`** on the Hexagon NPU, and always stop it with **`SIGTERM`** (never `SIGKILL`) so FastRPC unmaps DSP buffers cleanly.
4. **If `0x8000054f` (`AEE_EQURTBADASID`) occurs** after fixing a mismatched shell, soft-restart the CDSP remoteproc to clear the poisoned ASID without rebooting:
   ```bash
   sudo systemctl stop cdsprpcd.service
   echo stop  | sudo tee /sys/class/remoteproc/remoteproc1/state
   sleep 1
   echo start | sudo tee /sys/class/remoteproc/remoteproc1/state
   sleep 2
   sudo systemctl start cdsprpcd.service
   fastrpc_test -d 3 -U 1 -t linux -a v68
   ```

---

## 3. Build & Launch

Build Oryon-native CPU and Vulkan GPU (`Adreno X1-85`) binaries and audit for 0 FITQ2 inner-loop spills:

```bash
export RUSTFLAGS="-C target-cpu=oryon-1"
cargo build --release --bin misfit --bin misfit-server --bin misfit-run
python3 scripts/check-fitq2-spills.py target/release/misfit-server

# Optional Vulkan Adreno X1-85 attention build:
CARGO_TARGET_DIR=target-gpu cargo build --release --features gpu --bin misfit-server
```

See `misfit-surface-pro11.env.example` for ready-to-use environment settings for **Qwen3.5-2B FITQ2 4.5 bpw** (`909.6 tok/s` 12.8K prefill / `70.2 tok/s` decode) and **Inkling 2 Mini FITQ2 3.5 bpw** (`131.9 tok/s` 5.1K prefill / `21.5 tok/s` lossless native FITQ2 decode on 16 GB).
