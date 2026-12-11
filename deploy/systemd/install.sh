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
render_unit "$REPO_DIR/deploy/systemd/openarm-can-rename.service"
render_unit "$REPO_DIR/deploy/systemd/openarm-panel.service"

if systemctl list-unit-files nvpmodel.service >/dev/null 2>&1; then
  sudo install -m 0755 "$REPO_DIR/scripts/system/openarm-cpu-performance" /usr/local/sbin/openarm-cpu-performance
  render_unit "$REPO_DIR/deploy/systemd/openarm-cpu-performance.service"
else
  echo "[SKIP] openarm-cpu-performance.service (non-Jetson host)"
fi

sudo systemctl daemon-reload
sudo systemctl enable --now openarm-can-rename.service openarm-panel.service
