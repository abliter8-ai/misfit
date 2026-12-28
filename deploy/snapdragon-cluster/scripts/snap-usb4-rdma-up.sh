#!/bin/bash
# Bring up 2-rail native USB4 RDMA (usb4_rdma0 + usb4_rdma1) over a direct peer cable.
# Set RDMA_CIDR per node in /etc/default/snap-usb4-rdma (e.g. 192.168.4.1/30 on rank 0, 192.168.4.2/30 on rank 1).
set -euo pipefail

[ -f /etc/default/snap-usb4-rdma ] && . /etc/default/snap-usb4-rdma
RDMA_CIDR="${RDMA_CIDR:-192.168.4.1/30}"
TX_MAX_INFLIGHT="${NATIVE_TX_MAX_INFLIGHT:-32}"

for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo performance > "$g" 2>/dev/null || true
done

ip link show dummy0 >/dev/null 2>&1 || ip link add dummy0 type dummy
ip addr flush dev dummy0 || true
ip addr add "$RDMA_CIDR" dev dummy0
ip link set dummy0 up

# Ensure Qualcomm USB4 NHI is probed
modprobe thunderbolt_qcom 2>/dev/null || true

# Wait up to 15 s for USB4 XDomain peer (0-*)
for _ in $(seq 30); do
    if ls /sys/bus/thunderbolt/devices/0-* >/dev/null 2>&1; then break; fi
    sleep 0.5
done

rmmod thunderbolt_net 2>/dev/null || true
echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || true
modprobe thunderbolt_ibverbs

# Wait up to 10 s for RDMA device registration
for _ in $(seq 20); do
    if ls /sys/class/infiniband/ 2>/dev/null | grep -q .; then break; fi
    sleep 0.5
done

echo "$TX_MAX_INFLIGHT" > /sys/module/thunderbolt_ibverbs/parameters/native_tx_max_inflight 2>/dev/null || true

# Pin USB4 / NHI interrupts to CPU 7 (0x80) so decode threads on CPUs 0..6 stay jitter-free
for irq in $(grep -iE "usb4|nhi" /proc/interrupts | cut -d: -f1 | tr -d " "); do
    echo 80 > "/proc/irq/$irq/smp_affinity" 2>/dev/null || true
done
