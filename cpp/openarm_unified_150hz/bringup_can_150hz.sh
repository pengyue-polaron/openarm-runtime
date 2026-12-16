#!/usr/bin/env bash
# Hardware-verified SocketCAN FD bring-up for OpenArm 150 Hz unified C++ controller.
# Strictly enforces physical USB-port -> can0..can3 identity and configures CAN interfaces ONLY.
# NEVER enables motors or transmits CAN frames.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Works both in-repo (cpp/openarm_unified_150hz) and installed (cpp/install/bin or ~/openarm-oss/install/bin)
if [[ -f "${SCRIPT_DIR}/../../configs/system/openarm.toml" ]]; then
  DEFAULT_CFG="${SCRIPT_DIR}/../../configs/system/openarm.toml"
elif [[ -f "${SCRIPT_DIR}/../../../configs/system/openarm.toml" ]]; then
  DEFAULT_CFG="${SCRIPT_DIR}/../../../configs/system/openarm.toml"
else
  DEFAULT_CFG="${PWD}/configs/system/openarm.toml"
fi
RENAMER="/usr/local/sbin/openarm-can-rename"
SYS_CFG="${OPENARM_CAN_CONFIG:-${VLAI_CAN_CONFIG:-${DEFAULT_CFG}}}"

if [[ ! -x "${RENAMER}" ]]; then
  echo "[ERROR] Required USB-port CAN renamer missing: ${RENAMER}" >&2
  exit 1
fi
if [[ ! -f "${SYS_CFG}" ]]; then
  echo "[ERROR] Required CAN endpoint config missing: ${SYS_CFG}" >&2
  exit 1
fi

if [[ $# -eq 0 ]]; then
  IFACES=(can0 can1 can2 can3)
else
  IFACES=("$@")
fi

if pgrep -f "^([^[:space:]]*/)?openarm_unified_150hz([[:space:]]|$)" >/dev/null; then
    echo "[CAN ERROR] openarm_unified_150hz is currently running; refusing to bounce live CAN interfaces." >&2
    exit 1
fi

# Zero-sudo fast path: if can0..can3 are already mapped to the configured PEAK USB
# parentdevs and UP (e.g. brought up by openarm-can-rename.service), verify and return!
if python3 - "${SYS_CFG}" "${IFACES[@]}" <<'PY'
import ast, sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
wanted = sys.argv[2:]
endpoints = {}
cur = None
for raw in cfg_path.read_text(encoding="utf-8").splitlines():
    line = raw.split("#", 1)[0].strip()
    if line == "[[can.endpoints]]":
        if cur: endpoints[cur["interface"]] = cur["parentdev"]
        cur = {}
    elif line.startswith("["):
        if cur: endpoints[cur["interface"]] = cur["parentdev"]
        cur = None
    elif cur is not None and "=" in line:
        k, v = (p.strip() for p in line.split("=", 1))
        if k in {"interface", "parentdev"}:
            cur[k] = ast.literal_eval(v)
if cur: endpoints[cur["interface"]] = cur["parentdev"]

for iface in wanted:
    net = Path("/sys/class/net") / iface
    if not net.is_dir():
        sys.exit(1)
    drv = (net / "device/driver").resolve().name if (net / "device/driver").is_symlink() else ""
    pdev = (net / "device").resolve().name if (net / "device").exists() else ""
    flags = int((net / "flags").read_text().strip(), 16)
    is_up = bool(flags & 0x1)
    if drv != "peak_usb" or pdev != endpoints.get(iface) or not is_up:
        sys.exit(1)
sys.exit(0)
PY
then
    echo "[CAN] Verified ${IFACES[*]} already mapped (peak_usb) and UP (zero-sudo)."
    ip -br link show | grep -E '^can[0-3]\b' || true
    exit 0
fi

if [[ "${OPENARM_NO_SUDO:-0}" == 1 ]]; then
    echo "[CAN ERROR] Expected mapped and active CAN interfaces in unprivileged mode." >&2
    exit 1
fi
if [[ "${EUID}" -ne 0 ]] && ! sudo -n true 2>/dev/null; then
    echo "[CAN ERROR] CAN interfaces are not ready and current user has no sudo; ask admin to run 'sudo systemctl restart openarm-can-rename.service'." >&2
    exit 1
fi
SUDO_CMD=()
if [[ "${EUID}" -ne 0 ]]; then
    SUDO_CMD=(sudo)
fi

echo "[CAN] Enforcing physical USB-port -> can0..can3 identity..."
"${SUDO_CMD[@]}" "${RENAMER}" "${SYS_CFG}"

BROUGHT_UP=()
rollback() {
  local rc=$?
  if [[ ${rc} -ne 0 && ${#BROUGHT_UP[@]} -gt 0 ]]; then
    echo "[CAN] Error during bring-up; rolling back ${BROUGHT_UP[*]} to DOWN..." >&2
    for d in "${BROUGHT_UP[@]}"; do
      "${SUDO_CMD[@]}" ip link set "${d}" down 2>/dev/null || true
    done
  fi
  exit "${rc}"
}
trap rollback EXIT

for dev in "${IFACES[@]}"; do
  if [[ ! -d "/sys/class/net/${dev}" ]]; then
    echo "[ERROR] CAN interface missing after rename: ${dev}" >&2
    exit 1
  fi
  echo "[CAN] Configuring ${dev}: 1M/5M FD, restart-ms 100, txqueuelen 1000"
  "${SUDO_CMD[@]}" ip link set "${dev}" down
  "${SUDO_CMD[@]}" ip link set "${dev}" type can bitrate 1000000 dbitrate 5000000 fd on restart-ms 100
  "${SUDO_CMD[@]}" ip link set "${dev}" txqueuelen 1000
  "${SUDO_CMD[@]}" ip link set "${dev}" up
  BROUGHT_UP+=("${dev}")
done

# Mandatory 0.1 s settle after ip link set up so PEAK PCAN-USB FD firmware clears RX queues.
sleep 0.1
trap - EXIT

echo "[CAN] Interface summary:"
ip -br link show | grep -E '^can[0-3]\b' || true
