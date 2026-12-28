#!/bin/bash
# Bring up Qualcomm Snapdragon X Purwa USB4 host router 0 for peer-to-peer XDomain RDMA.
# Adjust EXPECTED_KVER if running a newer custom USB4-enabled kernel.
set -euo pipefail

EXPECTED_KVER="${SNAP_USB4_KVER:-7.3.6-omarchy-usb4}"
if [ -n "$EXPECTED_KVER" ] && [ "$(uname -r)" != "$EXPECTED_KVER" ]; then
    echo "snap-usb4-bringup: skipping on $(uname -r) (expected $EXPECTED_KVER)"
    exit 0
fi

# Unbind shared USB3 controller if bound to the rear USB4 port
if [ -e /sys/bus/platform/drivers/xhci-hcd/xhci-hcd.1.auto ]; then
    echo xhci-hcd.1.auto > /sys/bus/platform/drivers/xhci-hcd/unbind || true
fi

modprobe thunderbolt
modprobe thunderbolt_qcom start_trace_ms=0 usb3_tunnel=0 native_handoff=0

if [ -z "$(ls -A /sys/class/typec/ 2>/dev/null || true)" ]; then
    modprobe -r ucsi_glink 2>/dev/null || true
    modprobe ucsi_glink
fi
