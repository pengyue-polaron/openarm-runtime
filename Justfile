set shell := ["bash", "-e", "-o", "pipefail", "-c"]
set quiet

repo := justfile_directory()
vpy := repo + "/.venv/bin/python"
uv := env("UV_BIN", "uv")
system_config := repo + "/configs/system/vlai_l1.toml"
openarm_root := env("OPENARM_OSS_ROOT", env("HOME") + "/openarm-oss")
openarm_bin := openarm_root + "/install/bin/openarm_unified_150hz"
openarm_bringup := openarm_root + "/install/bin/bringup_can_150hz.sh"
openarm_config := repo + "/configs/openarm/calibrated_openarm_params.json"
vl1s_sock := "/run/vlai-l1/teleop-state.sock"
openarm_ctrl_sock := "/run/vlai-l1/openarm-control.sock"
openarm_policy_sock := "/run/vlai-l1/openarm-policy.sock"

default:
    @just --list

# === OpenArm OSS Daily Commands (Zero X-Air, Simple Drop-In) ===

# Bring up 4-bus CAN FD (1M/5M, USB-ID verified) and probe 32/32 MIT+DISABLED.
up:
    sudo install -d -m 0777 /run/vlai-l1
    {{ openarm_bringup }}
    sudo {{ openarm_bin }} --config {{ openarm_config }} --side both --mode teleop --probe-only

# Passive read-only 4-arm status check (never enables motors).
probe:
    sudo install -d -m 0777 /run/vlai-l1
    sudo {{ openarm_bin }} --config {{ openarm_config }} --side both --mode teleop --probe-only

# Start 150 Hz OpenArm OSS teleop (v4 desk-safe home + graceful park + 100 Hz VL1S).
teleop side="both" *args:
    sudo install -d -m 0777 /run/vlai-l1
    {{ openarm_bringup }}
    sudo {{ openarm_bin }} --config {{ openarm_config }} --side "{{ side }}" --mode teleop \
        --home-first --park-on-exit \
        --vl1s-socket {{ vl1s_sock }} --control-socket {{ openarm_ctrl_sock }} \
        --rt-priority 20 {{ args }}

# Shortcuts for single-side or FT-sensor-removed teleop.
teleop-left *args:
    just teleop left {{ args }}

teleop-right *args:
    just teleop right {{ args }}

teleop-no-ft *args:
    just teleop both --no-right-ft {{ args }}

# Start 150 Hz bimanual policy execution runner (OAP1 Unix DGRAM socket, v4 desk-safe home/park).
policy-bimanual *args:
    sudo install -d -m 0777 /run/vlai-l1
    {{ openarm_bringup }}
    sudo {{ openarm_bin }} --config {{ openarm_config }} --side both --mode policy-exec \
        --home-first --park-on-exit \
        --policy-socket {{ openarm_policy_sock }} \
        --vl1s-socket {{ vl1s_sock }} --control-socket {{ openarm_ctrl_sock }} \
        --rt-priority 20 {{ args }}

policy-bimanual-no-ft *args:
    just policy-bimanual --no-right-ft {{ args }}

# === Sim2Real / Real2Sim Digital Twin & Agent Skill Server ===

# Start MuJoCo Sim2Real twin (OAP1/VL1S drop-in, mirrors to Web Workspace).
sim *args:
    {{ vpy }} -m vlai_l1_runtime.cli sim {{ args }}

# Start MuJoCo Real2Sim mirror subscribing to live hardware VL1S telemetry.
sim-mirror *args:
    {{ vpy }} -m vlai_l1_runtime.cli sim-mirror {{ args }}

# Start guarded IK / Motion Planner / GraspGen / Agent Skill HTTP server (:8780).
skill-server backend="sim" *args:
    {{ vpy }} -m vlai_l1_runtime.cli skill-server --backend "{{ backend }}" {{ args }}

# Start zero-dep MCP stdio bridge for LLM/VLM Agents (in-process sim or --skill-url).
skill-mcp *args:
    {{ vpy }} -m vlai_l1_runtime.cli skill-mcp {{ args }}

# Rebuild BOTH OpenArm OSS unified teleop and open-source policy runner (zero X-Air).
oss-build:
    #!/usr/bin/env bash
    set -euo pipefail
    set +u
    source /opt/ros/humble/setup.bash
    set -u
    cmake -S {{ openarm_root }}/src/openarm_unified_150hz \
          -B {{ openarm_root }}/build/openarm_unified_150hz \
          -DCMAKE_PREFIX_PATH="{{ openarm_root }}/install;/opt/ros/humble" \
          -DCMAKE_INSTALL_PREFIX="{{ openarm_root }}/install"
    cmake --build {{ openarm_root }}/build/openarm_unified_150hz -j4
    cmake --install {{ openarm_root }}/build/openarm_unified_150hz
    cmake -S {{ repo }}/native/openarm_follower \
          -B {{ repo }}/build/openarm-follower \
          -DVLAI_L1_USE_OPENARM_CAN=ON \
          -DOPENARM_UNIFIED_INCLUDE_DIR="{{ openarm_root }}/src/openarm_unified_150hz" \
          -DCMAKE_PREFIX_PATH="{{ openarm_root }}/install;/opt/ros/humble"
    cmake --build {{ repo }}/build/openarm-follower -j4

# Full offline verification: C++ ctest + check-only + zero-X-Air ldd audit.
oss-check:
    #!/usr/bin/env bash
    set -euo pipefail
    ctest --test-dir {{ openarm_root }}/build/openarm_unified_150hz --output-on-failure
    ctest --test-dir {{ repo }}/build/openarm-follower --output-on-failure
    {{ openarm_bin }} --config {{ openarm_config }} --side both --mode teleop --home-first --park-on-exit --check-only
    {{ openarm_bin }} --config {{ openarm_config }} --side both --mode teleop --no-right-ft --check-only
    echo "=== ZERO-X-AIR LDD AUDIT ==="
    for b in {{ openarm_bin }} {{ repo }}/build/openarm-follower/vlai_l1_automatic_follower; do
        echo "  checking $b"
        if ldd "$b" | grep -qE 'not found|libxarm'; then
            ldd "$b"
            echo "FAIL: forbidden or missing library in $b" >&2
            exit 1
        fi
    done
    echo "PASS: OpenArm OSS teleop + policy runner verified offline with ZERO X-Air linkage."

# Development

check:
    {{ vpy }} -m pytest
    {{ vpy }} -m ruff check .
    {{ vpy }} -m ruff format --check .

# Record a task's stationary Follower pose from the existing teleop state stream.
capture-start-pose-right task="push-distance":
    {{ vpy }} -m vlai_l1_runtime.start_pose \
        --config {{ system_config }} \
        --stationary-spec {{ repo }}/configs/tasks/pose_capture.json --task-id "{{ task }}"

# Replace a saved start only after a fresh stationary capture succeeds.
update-start-pose-right task="push-distance":
    {{ vpy }} -m vlai_l1_runtime.start_pose \
        --config {{ system_config }} \
        --stationary-spec {{ repo }}/configs/tasks/pose_capture.json --task-id "{{ task }}" --replace

task-check task="push-distance":
    {{ vpy }} -m vlai_l1_runtime.cli task check --config {{ system_config }} --task {{ repo }}/configs/tasks/{{ task }}.json

# Read only: requires an idle Follower with no motor owner. Never enables motors.
capture-start-pose-right-idle task:
    sudo {{ vpy }} -m vlai_l1_runtime.start_pose --config {{ system_config }} --task-id "{{ task }}" --idle

update-start-pose-right-idle task:
    sudo {{ vpy }} -m vlai_l1_runtime.start_pose --config {{ system_config }} --task-id "{{ task }}" --idle --replace

# MOVES HARDWARE. Run this resident command inside Jetson tmux when instructed.
task-start task output:
    sudo {{ vpy }} -m vlai_l1_runtime.cli task start --config {{ system_config }} --task {{ repo }}/configs/tasks/{{ task }}.json --output "{{ output }}"

task-status session:
    {{ vpy }} -m vlai_l1_runtime.cli task status --session "{{ session }}"

task-policy $session $actions="":
    #!/usr/bin/env bash
    set -euo pipefail
    args=()
    if [[ -n "$actions" ]]; then args=(--actions "$actions"); fi
    {{ vpy }} -m vlai_l1_runtime.cli task policy --session "$session" "${args[@]}"

# Normal completion returns to the task start and keeps the owner enabled.
task-finish session:
    {{ vpy }} -m vlai_l1_runtime.cli task finish --session "{{ session }}"

# Read the idle right Follower's current pose; never enables motors.
capture-park-pose-right:
    sudo {{ vpy }} -m vlai_l1_runtime.cli task record-park --config {{ system_config }}

# Record a task-specific park through existing stationary teleoperation feedback.
capture-task-park-pose-right task:
    {{ vpy }} -m vlai_l1_runtime.cli task record-park --config {{ system_config }} --task {{ repo }}/configs/tasks/{{ task }}.json --teleop

# Smoothly move the existing task owner to the parking pose and retain torque.
task-park session:
    {{ vpy }} -m vlai_l1_runtime.cli task park --session "{{ session }}"

# Explicit shutdown disables the Follower. This is not normal task completion.
task-shutdown session:
    {{ vpy }} -m vlai_l1_runtime.cli task shutdown --session "{{ session }}"

# Real live-IPC observations to pi0 predictions; does not send motor commands.
setup-inference:
    {{ uv }} pip install --python {{ vpy }} -r {{ repo }}/configs/inference/requirements.txt

# === Remote 4090 Inference Lifecycle (Auto Start / Auto Stop, No Motor Access) ===

# Show 4090 GPU memory and all managed inference service/tunnel states.
infer-status *args:
    {{ vpy }} -m vlai_l1_runtime.cli infer status {{ args }}

# Start remote 4090 service + Jetson SSH tunnel + warmup (profiles: pi0, unified, pour, wipe).
infer-start profile="unified" *args:
    {{ vpy }} -m vlai_l1_runtime.cli infer start "{{ profile }}" {{ args }}

# Stop remote 4090 service + tunnel to free VRAM immediately (profile or "all").
infer-stop profile="all":
    {{ vpy }} -m vlai_l1_runtime.cli infer stop "{{ profile }}"

# Auto-managed run: start 4090 profile, execute command, and auto-stop 4090 on exit / Ctrl+C.
infer-run profile *cmd:
    {{ vpy }} -m vlai_l1_runtime.cli infer run "{{ profile }}" -- {{ cmd }}

# Start/reuse Unified on work-pc:8809 and warm it with a saved real observation.
# Prediction only; never starts a motor owner.
inference-unified:
    {{ vpy }} {{ repo }}/scripts/inference/setup_unified.py

# Verify the existing 5090 contact-force Unified service through Jetson port 8811.
inference-contact:
    {{ vpy }} {{ repo }}/scripts/inference/warmup_unified.py --task push-spring

# Start/reuse the separate sand-pouring Unified service on 8810; replay warmup only.
inference-pour:
    {{ vpy }} {{ repo }}/scripts/inference/setup_pour.py

infer-right $task $distance_cm $output $samples="1":
    #!/usr/bin/env bash
    set -euo pipefail
    {{ vpy }} -m vlai_l1_runtime.pi0_inference \
        --config {{ system_config }} \
        --inference {{ repo }}/configs/inference/pi0_right.json \
        --task "$task" --distance-cm "$distance_cm" \
        --samples "$samples" --output "$output"

# x_air SDK preparation and commissioning observation

sdk-build:
    {{ repo }}/scripts/build_xair.sh

sdk-verify:
    {{ vpy }} -m vlai_l1_runtime.cli verify-xair --config {{ system_config }}

sdk-describe side="left":
    {{ vpy }} -m vlai_l1_runtime.cli describe-xair \
        --config {{ system_config }} \
        --side "{{ side }}"

sdk-prepare output="build/xair-assets":
    {{ vpy }} -m vlai_l1_runtime.cli prepare-xair \
        --config {{ system_config }} \
        --output "{{ repo }}/{{ output }}"

sdk-observe samples="3000" timeout="15":
    sudo install -d -o "$(id -un)" -g "$(id -gn)" /run/vlai-l1
    {{ vpy }} -m vlai_l1_runtime.cli observe-xair \
        --config {{ system_config }} \
        --side bimanual \
        --samples "{{ samples }}" \
        --timeout "{{ timeout }}"

sdk-start side="left":
    {{ vpy }} -m vlai_l1_runtime.cli verify-xair --config {{ system_config }}
    sudo {{ vpy }} -m vlai_l1_runtime.cli run-xair \
        --config {{ system_config }} \
        --side "{{ side }}"

sdk-start-right-only:
    {{ vpy }} -m vlai_l1_runtime.cli verify-xair --config {{ system_config }}
    sudo {{ vpy }} -m vlai_l1_runtime.cli run-xair \
        --config {{ system_config }} \
        --side right \
        --isolated-side

sdk-status:
    #!/usr/bin/env bash
    set -euo pipefail
    systemctl is-active xarm-teleop-left.service || true
    systemctl is-active xarm-teleop-right.service || true
    pgrep -af '[v]lai_l1_xair_sidecar|[u]nilateral_control' || true
    for interface in can0 can1 can2 can3; do
        echo "### ${interface}"
        ip -details -statistics link show "${interface}" | sed -n '1,18p'
        tc -s qdisc show dev "${interface}"
    done

# Stop OpenArm OSS (and any legacy sidecar) cleanly with verified park + disable.
stop:
    #!/usr/bin/env bash
    set -euo pipefail
    pattern='^([^[:space:]]*/)?(openarm_unified_150hz|vlai_l1_automatic_follower|vlai_l1_xair_sidecar)([[:space:]]|$)|[v]lai_l1_runtime\.cli run-xair'
    mapfile -t pids < <(pgrep -f "$pattern" || true)
    if [ "${#pids[@]}" -eq 0 ]; then
        echo "ALL STOPPED"
        exit 0
    fi
    sudo kill -INT "${pids[@]}" 2>/dev/null || true
    for _ in $(seq 1 30); do
        alive=0
        for pid in "${pids[@]}"; do
            if sudo kill -0 "$pid" 2>/dev/null; then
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

# Cameras and collection

setup-camera:
    {{ uv }} sync --frozen --python 3.12 --extra camera

setup-dataset:
    {{ uv }} sync --frozen --python 3.12 --extra camera --extra dataset

camera-list:
    #!/usr/bin/env bash
    set -euo pipefail
    shopt -s nullglob
    {
        for path in /dev/v4l/by-id/*; do
            device="$(readlink -f "${path}")"
            udevadm info --query=property --name="${device}" \
                | sed -n 's/^ID_SERIAL_SHORT=//p'
        done
    } | sort -u

camera-check samples="30" timeout="0.25":
    {{ repo }}/scripts/camera_service.sh start
    {{ vpy }} -m vlai_l1_runtime.cli camera-check \
        --config {{ system_config }} \
        --samples "{{ samples }}" \
        --timeout "{{ timeout }}"

# Start, stop, inspect, or read logs from the persistent cameras.
cameras action="start":
    {{ repo }}/scripts/camera_service.sh "{{ action }}"

# Check configured CAN and cameras without moving the robot.
hardware *args:
    {{ vpy }} -m vlai_l1_runtime.cli hardware {{ args }}

# Check only the commissioned right-side hardware.
hardware-right *args:
    {{ vpy }} -m vlai_l1_runtime.cli hardware --side right {{ args }}

# Open the bimanual Operator Panel.
panel:
    {{ vpy }} -m vlai_l1_runtime.cli panel

# Open the right-only Operator Panel.
panel-right:
    {{ vpy }} -m vlai_l1_runtime.cli panel --side right

# Move the bimanual robot to its tracked collection reset state.
reset:
    {{ vpy }} -m vlai_l1_runtime.cli reset

# Move only the right side to its tracked collection reset state.
reset-right:
    {{ vpy }} -m vlai_l1_runtime.cli reset --side right

# Reset and collect bimanual episodes into one experiment (FT + scale optional via collect-no-ft).
collect experiment task:
    {{ repo }}/scripts/collect.sh \
        --task "{{ task }}" \
        "{{ experiment }}"

# Collect bimanual episodes without FT sensor or scale (also disables right FT payload comp).
collect-no-ft experiment task:
    VLAI_COLLECT_NO_FT=1 VLAI_COLLECT_NO_SCALE=1 VLAI_OPENARM_NO_RIGHT_FT=1 \
    {{ repo }}/scripts/collect.sh \
        --task "{{ task }}" \
        "{{ experiment }}"

# Reset and collect right-only episodes into one experiment.
collect-right experiment task:
    {{ repo }}/scripts/collect.sh \
        --side right \
        --task "{{ task }}" \
        "{{ experiment }}"

# Collect right-only episodes without FT sensor or scale (also disables right FT payload comp).
collect-right-no-ft experiment task:
    VLAI_COLLECT_NO_FT=1 VLAI_COLLECT_NO_SCALE=1 VLAI_OPENARM_NO_RIGHT_FT=1 \
    {{ repo }}/scripts/collect.sh \
        --side right \
        --task "{{ task }}" \
        "{{ experiment }}"

# Validate a bimanual canonical dataset.
dataset-doctor experiment *args:
    {{ vpy }} -m vlai_l1_runtime.cli dataset doctor \
        "{{ experiment }}" {{ args }}

# Validate a right-only canonical dataset.
dataset-doctor-right experiment *args:
    {{ vpy }} -m vlai_l1_runtime.cli dataset doctor \
        --side right \
        "{{ experiment }}" {{ args }}

# Export a bimanual canonical dataset to LeRobot v2.1.
export-v21 experiment *args:
    {{ vpy }} -m vlai_l1_runtime.cli dataset export-v21 \
        "{{ experiment }}" {{ args }}

# Export a right-only canonical dataset to LeRobot v2.1.
export-v21-right experiment *args:
    {{ vpy }} -m vlai_l1_runtime.cli dataset export-v21 \
        --side right \
        "{{ experiment }}" {{ args }}

trim-leading-stillness source target:
    {{ vpy }} -m vlai_l1_runtime.cli dataset trim-leading-stillness \
        "{{ source }}" \
        "{{ target }}"

trim-leading-stillness-right source target:
    {{ vpy }} -m vlai_l1_runtime.cli dataset trim-leading-stillness \
        --side right \
        "{{ source }}" \
        "{{ target }}"

plan-leading-stillness source target:
    {{ vpy }} -m vlai_l1_runtime.cli dataset trim-leading-stillness \
        --dry-run \
        "{{ source }}" \
        "{{ target }}"

plan-leading-stillness-right source target:
    {{ vpy }} -m vlai_l1_runtime.cli dataset trim-leading-stillness \
        --side right \
        --dry-run \
        "{{ source }}" \
        "{{ target }}"
