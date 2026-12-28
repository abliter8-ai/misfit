# Vendored `thunderbolt-ibverbs` (`v0.3.4`, commit `f1e5f48`) — abliter8 Snapdragon X Purwa Notes

- **Upstream repository:** [hellas-ai/thunderbolt-ibverbs](https://github.com/hellas-ai/thunderbolt-ibverbs)
- **Pinned upstream commit:** `f1e5f48` (`v0.3.4`, "Fix DKMS targets and test the documented install workflow")
- **Licence:** GNU General Public License v2.0 (`LICENSE` preserved verbatim in this directory). This vendored kernel module and `rdma-core` userspace provider retain their upstream GPL-2.0 licence; `ToRc` itself remains MIT / Apache-2.0 and links dynamically against standard `libibverbs` at runtime.

## Why this is vendored here

On Qualcomm Snapdragon X Purwa (`X1-26-100`) running Ubuntu ARM64 (`7.3.6-omarchy-usb4`), stock TCP-over-USB4 (`thunderbolt_net`) suffers from high CPU overhead and multi-millisecond tail jitter, while Wi-Fi 7 spikes to `20–24 ms` RTT under load. `thunderbolt_ibverbs` exposes two native USB4 RDMA rails (`usb4_rdma0`, `usb4_rdma1`) directly through standard `libibverbs`, delivering **~0.08 ms RTT** and **~1.8–2.4 GB/s** bidirectional throughput across a single passive USB4 cable between two Snapdragon X mini PCs.

## Build and install on Snapdragon X Ubuntu ARM64

### 1. Kernel patches (`thunderbolt.ko`)
Apply the patches in `kernel-workflow/patches/` (specifically `dma_priority`, `dma_weight`, `xdomain_lane_bonding`, `nhi-clear-pending-before-unmask`, and `xdomain-drain-protocol-callbacks`) when building `drivers/thunderbolt/thunderbolt.ko`, and install into `/lib/modules/$(uname -r)/updates/ip-rdma/thunderbolt.ko` followed by `depmod -a`.

### 2. Kernel module (`thunderbolt_ibverbs.ko`)
```sh
cd vendor/thunderbolt-ibverbs
make -C /lib/modules/$(uname -r)/build M=$(pwd)/kernel modules
sudo make -C /lib/modules/$(uname -r)/build M=$(pwd)/kernel modules_install
sudo depmod -a
```
Or install via DKMS using the included `dkms.conf`.

#### Purwa USB4 receive overflows

Build the module from this tree. On the Lenovo IdeaCentre Mini 01Q8X10 with
the X1E80100 USB4 controller, the device tree in the tested kernel enables
the USB4 master clock but leaves it at the 19.2 MHz reference rate. The
master and aggregate AXI clocks share a source. The driver now requests
the 350 MHz rate in the Qualcomm GCC table and checks the result before
starting DMA. The second rail reuses the clock. Other boards and controllers
keep their existing clock settings.

On deployed systems, replace the module selected by
`modinfo -n thunderbolt_ibverbs`. An older copy under `updates/` can take
precedence over `modules_install`. Back up that file and the matching boot
image first. Run `depmod` and refresh the matching initramfs if it includes
the module. Drain verbs clients on both peers before restarting the RDMA
units. The host controller can remain bound.

Check both peers after the restart. The tested board reported 349,999,951 Hz
on both clocks. Each rail should show `data_ready=1`.

```sh
cat /sys/module/thunderbolt_ibverbs/srcversion
modinfo -F srcversion thunderbolt_ibverbs
sudo grep -E 'gcc_(usb4_0_master|aggre_usb4_0_axi)_clk ' /sys/kernel/debug/clk/clk_summary
sudo grep 'data_ready=1' /sys/kernel/debug/thunderbolt_ibverbs/peers
```

With two rails, 32 in-flight TX descriptors per path and 256 KiB chunks,
18,000 bidirectional 24 KiB exchanges logged 59 RX overflows across the two
peers at 19.2 MHz and zero on the installed fix. Both runs compared every
payload byte. The baseline also had zero retransmissions, so check both
kernel journals for `RX overflow for ring` as well as the verbs counters.

### 3. Userspace `libibverbs` provider (`libusb4_rdma`)
Build `rdma-core` with `userspace/usb4_rdma` and the patches in `packaging/rdma-core-patches/` (see `packaging/test-rdma-patches.sh` for the exact sequence), install the resulting `libusb4_rdma-rdmav*.so` into `/usr/lib/aarch64-linux-gnu/libibverbs/` and `/etc/libibverbs.d/usb4_rdma.driver`, then run `sudo ldconfig`.

### 4. Host configuration & verification
Install the modprobe configs, bring-up scripts, and systemd units from [`deploy/snapdragon-cluster/`](../../deploy/snapdragon-cluster/README.md), then verify both rails are active:
```sh
ibv_devices
# Expected: usb4_rdma0 and usb4_rdma1
cat /sys/module/thunderbolt_ibverbs/parameters/native_tx_max_inflight
# Recommended runtime setting: 32
```
