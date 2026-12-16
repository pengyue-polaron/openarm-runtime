set shell := ["bash", "-e", "-o", "pipefail", "-c"]
set quiet

repo := justfile_directory()
vpy := repo + "/.venv/bin/python"
uv := env("UV_BIN", "uv")
system_config := repo + "/configs/system/openarm.toml"
cpp_src := repo + "/cpp/openarm_unified_150hz"
cpp_build := repo + "/cpp/build/openarm_unified_150hz"
cpp_prefix := repo + "/cpp/install"
openarm_bin := env("OPENARM_BIN", cpp_prefix + "/bin/openarm_unified_150hz")
openarm_bringup := env("OPENARM_BRINGUP", cpp_prefix + "/bin/bringup_can_150hz.sh")
openarm_config := repo + "/configs/openarm/calibrated_openarm_params.json"
vl1s_sock := "/run/openarm/teleop-state.sock"
openarm_ctrl_sock := "/run/openarm/openarm-control.sock"
openarm_policy_sock := "/run/openarm/openarm-policy.sock"

default:
    @just --list

# === OpenArm OSS 150 Hz Control ===

# Bring up 4-bus CAN FD (1M/5M, USB-ID verified) and probe 32/32 MIT+DISABLED.
up:
    #!/usr/bin/env bash
    set -euo pipefail
    [[ -d /run/openarm && -w /run/openarm ]] || sudo install -d -m 0777 /run/openarm
    {{ openarm_bringup }}
    {{ openarm_bin }} --config {{ openarm_config }} --side both --mode teleop --probe-only

# Passive read-only 4-arm status check (never enables motors).
probe:
    #!/usr/bin/env bash
    set -euo pipefail
    ft_flag="$({{ vpy }} -c 'from pathlib import Path; from openarm_runtime.configuration import load_system_config; print("" if load_system_config(Path("{{ system_config }}")).ft_sensor.enabled else "--no-right-ft")')"
    [[ -d /run/openarm && -w /run/openarm ]] || sudo install -d -m 0777 /run/openarm
    # shellcheck disable=SC2086
    {{ openarm_bin }} --config {{ openarm_config }} --side both --mode teleop --probe-only ${ft_flag}

# Start 150 Hz bimanual teleop (desk-safe homing + graceful 4-stage park + 100 Hz VL1S).
# Right-arm FT payload compensation automatically follows `[ft_sensor].enabled` in openarm.toml.
teleop side="both" *args:
    #!/usr/bin/env bash
    set -euo pipefail
    ft_flag="$({{ vpy }} -c 'from pathlib import Path; from openarm_runtime.configuration import load_system_config; print("" if load_system_config(Path("{{ system_config }}")).ft_sensor.enabled else "--no-right-ft")')"
    [[ -d /run/openarm && -w /run/openarm ]] || sudo install -d -m 0777 /run/openarm
    {{ openarm_bringup }}
    run_prefix=()
    if [[ "${EUID}" -ne 0 ]] && [[ "$(ulimit -r 2>/dev/null || echo 0)" -lt 20 ]] && sudo -n true 2>/dev/null; then
        run_prefix=(sudo)
    fi
    # shellcheck disable=SC2086
    "${run_prefix[@]}" stdbuf -oL -eL {{ openarm_bin }} --config {{ openarm_config }} --side "{{ side }}" --mode teleop \
        --home-first --park-on-exit ${ft_flag} \
        --vl1s-socket {{ vl1s_sock }} --control-socket {{ openarm_ctrl_sock }} \
        --rt-priority 20 {{ args }}

teleop-left *args:
    just teleop left {{ args }}

teleop-right *args:
    just teleop right {{ args }}

# Start 150 Hz bimanual policy execution runner (OAP1 Unix DGRAM + 100 Hz VL1S).
policy-bimanual *args:
    #!/usr/bin/env bash
    set -euo pipefail
    ft_flag="$({{ vpy }} -c 'from pathlib import Path; from openarm_runtime.configuration import load_system_config; print("" if load_system_config(Path("{{ system_config }}")).ft_sensor.enabled else "--no-right-ft")')"
    if [[ "${OPENARM_NO_SUDO:-0}" == 1 ]]; then
        [[ -d /run/openarm && -w /run/openarm ]] || { echo "/run/openarm must be writable" >&2; exit 1; }
        {{ cpp_src }}/bringup_can_150hz.sh
    else
        [[ -d /run/openarm && -w /run/openarm ]] || sudo install -d -m 0777 /run/openarm
        {{ openarm_bringup }}
    fi
    run_prefix=()
    if [[ "${OPENARM_NO_SUDO:-0}" != 1 && "${EUID}" -ne 0 ]] && [[ "$(ulimit -r 2>/dev/null || echo 0)" -lt 20 ]] && sudo -n true 2>/dev/null; then
        run_prefix=(sudo)
    fi
    # shellcheck disable=SC2086
    "${run_prefix[@]}" {{ openarm_bin }} --config {{ openarm_config }} --side both --mode policy-exec \
        --home-first --park-on-exit ${ft_flag} \
        --policy-socket {{ openarm_policy_sock }} \
        --vl1s-socket {{ vl1s_sock }} --control-socket {{ openarm_ctrl_sock }} \
        --rt-priority 20 {{ args }}

# Gracefully stop OpenArm controller (Lift -> Ready -> Fold -> Roll -> Park; run twice for instant E-stop).
stop:
    #!/usr/bin/env bash
    set -euo pipefail
    pattern='^([^[:space:]]*/)?openarm_unified_150hz([[:space:]]|$)'
    mapfile -t pids < <(pgrep -f "$pattern" || true)
    if [ "${#pids[@]}" -eq 0 ]; then
        echo "ALL STOPPED"
        exit 0
    fi
    signal_controller() {
        kill "$@" 2>/dev/null || { [[ "${OPENARM_NO_SUDO:-0}" != 1 ]] && sudo -n kill "$@" 2>/dev/null; }
    }
    for pid in "${pids[@]}"; do
        signal_controller -INT "$pid" || true
    done
    for _ in $(seq 1 30); do
        alive=0
        for pid in "${pids[@]}"; do
            if signal_controller -0 "$pid"; then
                alive=1
                break
            fi
        done
        if [ "$alive" -eq 0 ]; then
            echo "ALL STOPPED"
            exit 0
        fi
        sleep 0.5
    done
    echo "STILL RUNNING (run 'just stop' again to skip park and disable immediately):" >&2
    ps -fp "${pids[@]}" >&2 || true
    exit 1

# Rebuild OpenArm OSS unified C++17 controller (zero X-Air).
oss-build:
    #!/usr/bin/env bash
    set -euo pipefail
    if [[ -f /opt/ros/humble/setup.bash ]]; then
        set +u
        source /opt/ros/humble/setup.bash
        set -u
    fi
    cmake -S {{ cpp_src }} \
          -B {{ cpp_build }} \
          -DCMAKE_PREFIX_PATH="{{ cpp_prefix }};${OPENARM_OSS_ROOT:-$HOME/openarm-oss}/install;/opt/ros/humble" \
          -DCMAKE_INSTALL_PREFIX="{{ cpp_prefix }}" \
          -DCMAKE_BUILD_TYPE=Release
    cmake --build {{ cpp_build }} -j"$(nproc)"
    cmake --install {{ cpp_build }}

# Offline verification: C++ CTest, --check-only (FT on/off), and zero-X-Air ldd audit.
oss-check:
    #!/usr/bin/env bash
    set -euo pipefail
    ctest --test-dir {{ cpp_build }} --output-on-failure
    {{ openarm_bin }} --config {{ openarm_config }} --side both --mode teleop --check-only
    {{ openarm_bin }} --config {{ openarm_config }} --side both --mode teleop --no-right-ft --check-only
    echo "=== ZERO-X-AIR LDD AUDIT ==="
    if ldd {{ openarm_bin }} | grep -E "libxarm|x-air|not found"; then
        echo "FAIL: forbidden X-Air or missing shared library!" >&2
        exit 1
    fi
    echo "PASS: openarm_unified_150hz verified offline with ZERO X-Air linkage."

# === Sim2Real / Real2Sim Digital Twin & Agent Skill Server ===

sim *args:
    {{ vpy }} -m openarm_runtime.cli sim {{ args }}

sim-mirror *args:
    {{ vpy }} -m openarm_runtime.cli sim-mirror {{ args }}

skill-server backend="sim" *args:
    {{ vpy }} -m openarm_runtime.cli skill-server --backend "{{ backend }}" {{ args }}

skill-mcp *args:
    {{ vpy }} -m openarm_runtime.cli skill-mcp {{ args }}

# === Remote 4090 Inference Lifecycle (Auto Start / Auto Stop) ===

infer-status *args:
    {{ vpy }} -m openarm_runtime.cli infer status {{ args }}

infer-start profile="unified" *args:
    {{ vpy }} -m openarm_runtime.cli infer start "{{ profile }}" {{ args }}

infer-stop profile="all":
    {{ vpy }} -m openarm_runtime.cli infer stop "{{ profile }}"

# Preview a grasp on the running skill server without moving the robot
graspgen-check *args:
    {{ vpy }} scripts/graspgen_check.py {{ args }}

# Generate printable A4 ChArUco board or run automated Eye-to-Hand calibration for Agent D455
calibrate-handeye *args:
    {{ vpy }} scripts/calibrate_handeye.py {{ args }}

infer-run profile *cmd:
    {{ vpy }} -m openarm_runtime.cli infer run "{{ profile }}" -- {{ cmd }}

# === Web Workspace, Cameras & Data Collection ===

panel:
    {{ vpy }} -m openarm_runtime.cli panel

panel-right:
    {{ vpy }} -m openarm_runtime.cli panel --side right

cameras action="start":
    {{ repo }}/scripts/camera_service.sh "{{ action }}"

camera-check samples="30" timeout="0.25":
    {{ repo }}/scripts/camera_service.sh start
    {{ vpy }} -m openarm_runtime.cli camera-check --config {{ system_config }} --samples "{{ samples }}" --timeout "{{ timeout }}"

# Stress-test all connected RealSense RGB+Depth streams with kernel CLOCK_MONOTONIC sync.
rgbd-bench duration="15" *args:
    {{ vpy }} -m openarm_runtime.cli rgbd-bench --duration "{{ duration }}" {{ args }}

# Stream all connected RealSense RGB+Depth cameras to disk via bounded async queues.
rgbd-record output_dir duration="30" *args:
    {{ vpy }} -m openarm_runtime.cli rgbd-record "{{ output_dir }}" --duration "{{ duration }}" {{ args }}

hardware *args:
    {{ vpy }} -m openarm_runtime.cli hardware {{ args }}

hardware-right *args:
    {{ vpy }} -m openarm_runtime.cli hardware --side right {{ args }}

reset:
    {{ vpy }} -m openarm_runtime.cli reset

reset-right:
    {{ vpy }} -m openarm_runtime.cli reset --side right

collect experiment task:
    {{ repo }}/scripts/collect.sh --task "{{ task }}" "{{ experiment }}"

collect-right experiment task:
    {{ repo }}/scripts/collect.sh --side right --task "{{ task }}" "{{ experiment }}"

dataset-doctor experiment *args:
    {{ vpy }} -m openarm_runtime.cli dataset doctor "{{ experiment }}" {{ args }}

dataset-doctor-right experiment *args:
    {{ vpy }} -m openarm_runtime.cli dataset doctor --side right "{{ experiment }}" {{ args }}

export-v21 experiment *args:
    {{ vpy }} -m openarm_runtime.cli dataset export-v21 "{{ experiment }}" {{ args }}

export-v21-right experiment *args:
    {{ vpy }} -m openarm_runtime.cli dataset export-v21 --side right "{{ experiment }}" {{ args }}

# === Code Quality ===

check:
    {{ vpy }} -m ruff check .
    {{ vpy }} -m ruff format --check .
