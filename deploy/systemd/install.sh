#!/usr/bin/env bash
set -euo pipefail

# Render and install OpenArm systemd units for the current user and repo path.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET_USER="${SUDO_USER:-$USER}"
TARGET_GROUP="$(id -gn "$TARGET_USER")"
TARGET_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"

render_unit() {
  local src="$1"
  local dst="/etc/systemd/system/$(basename "$src")"
  sed \
    -e "s|@USER@|${TARGET_USER}|g" \
    -e "s|@GROUP@|${TARGET_GROUP}|g" \
    -e "s|@HOME@|${TARGET_HOME}|g" \
    -e "s|@REPO_DIR@|${REPO_DIR}|g" \
    "$src" | sudo tee "$dst" >/dev/null
  echo "[OK] installed $dst (user=${TARGET_USER}, repo=${REPO_DIR})"
}

sudo install -m 0755 "$REPO_DIR/scripts/system/openarm-can-rename" /usr/local/sbin/openarm-can-rename
sudo install -m 0755 "$REPO_DIR/scripts/system/openarm-usb-tune" /usr/local/sbin/openarm-usb-tune
sudo install -m 0644 "$REPO_DIR/deploy/usb/99-openarm-realsense.rules" /etc/udev/rules.d/99-openarm-realsense.rules
sudo install -m 0644 "$REPO_DIR/deploy/usb/openarm-realsense-usb.conf" /etc/modprobe.d/openarm-realsense-usb.conf
render_unit "$REPO_DIR/deploy/systemd/openarm-can-rename.service"
render_unit "$REPO_DIR/deploy/systemd/openarm-usb-tune.service"
render_unit "$REPO_DIR/deploy/systemd/openarm-panel.service"

if systemctl list-unit-files nvpmodel.service >/dev/null 2>&1; then
  sudo install -m 0755 "$REPO_DIR/scripts/system/openarm-cpu-performance" /usr/local/sbin/openarm-cpu-performance
  render_unit "$REPO_DIR/deploy/systemd/openarm-cpu-performance.service"
else
  echo "[SKIP] openarm-cpu-performance.service (non-Jetson host)"
fi

sudo udevadm control --reload-rules
sudo udevadm trigger --action=change --subsystem-match=usb --subsystem-match=video4linux || true
sudo systemctl daemon-reload
sudo systemctl enable openarm-usb-tune.service openarm-can-rename.service openarm-panel.service
sudo systemctl restart openarm-usb-tune.service
sudo systemctl start openarm-can-rename.service openarm-panel.service
