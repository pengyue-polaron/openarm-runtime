# VLAI L1 Runtime

Runtime for the VLAI L1 robot: automatic policy execution, teleoperation collection,
cameras and datasets. Jetson source root: /home/nvidia/vlai-l1-runtime.
Default AI instructions are in [AGENTS.md](AGENTS.md); other documents are feature references.

## Inference workflow

Saved Follower start -> move -> hold -> continuous policy -> return and hold.
One automatic motor owner stays enabled throughout these normal stages. Run
persistent control in Jetson tmux through direct pengyue SSH. Reuse healthy
services and an existing healthy owner instead of restarting them.

### Task and start pose

Task definitions live in `configs/tasks/<id>.json`; saved starts live in
`data/start_poses/<id>.json`. The configured `push-distance` task requests 40 cm
and pins native `pi0-29999`, its deployment identity and inference/control specs
in `configs/tasks/push-distance.json`.

A saved start is reusable: teleoperation is only needed when capturing or changing
the pose. With teleoperation already active and the Follower positioned, run:

```bash
just capture-start-pose-right push-distance
```

To replace an existing start, use `just update-start-pose-right push-distance`
while teleoperation is active and the Follower is stationary. The old pose is
replaced atomically only after fresh feedback passes validation; a failed capture
leaves it intact. The new pose applies to the next task owner, and does not change
the separate parking pose. Initial capture refuses to overwrite an existing file.

With no motor owner and the right Follower stationary, use
`just capture-start-pose-right-idle TASK` (or `just update-start-pose-right-idle TASK`
to replace). This queries measured feedback without enabling or moving motors;
it requires the configured CAN connection and motor power. A failed query leaves
the saved pose intact. Use separate IDs such as `push-distance` and
`pour-mass-unified` to retain separate starts. Recording a pose does not create
a task definition or enable pouring inference.

Capture reads measured Follower J1-J7 plus gripper in SDK degrees from existing
IPC; settings are in `configs/tasks/pose_capture.json`. Before replacing the
teleoperation owner, park/support the arms because ending teleoperation can
remove holding effort. The automatic owner then moves from measured position to
the saved start. Subsequent inference runs do not require teleoperation.

### Services and execution

Inference deployment is on `asus4090` from pengyue (`work-pc` from Jetson), under
`/data/research/pengyue/vlai-distance-inference-20261108`. The ASUS user systemd
service is `vlai-pi0-live.service`; server source is
`scripts/inference/serve_native.py`. Jetson tmux session `vlai-policy-tunnel`
forwards local port 8808 to `work-pc:8808`, exposing `ws://127.0.0.1:8808`.
Use `just cameras status` to inspect the persistent camera service and
`just cameras` to start or reuse it. Check actual service state before restarting.

Before motion, check current motor ownership, the configured Follower CAN identity
and fresh feedback. Hardware changes can change USB/CAN numbering. Inspect only
devices needed by the selected task; old logs do not establish current hardware
health. Use a new output directory for each new owner and retain previous records.

| Command | Purpose |
|---|---|
| `just task-check push-distance` | Validate a new or changed task configuration. |
| `just task-start push-distance SESSION` | Start an owner, move to the saved start and hold; SESSION is a new output directory. |
| `just task-status SESSION` | Inspect owner state and arrival before requesting policy. |
| `just task-policy SESSION` | Run continuous policy; an optional positive action count is supported. |
| `just task-finish SESSION` | Return to the saved start and hold without disabling. |
| `just task-park SESSION` | Stop policy, move smoothly to the saved parking pose and hold. |
| `just task-shutdown SESSION` | Explicitly disable and exit. |

These are lifecycle operations, not checks to repeat indiscriminately. A healthy
owner already holding at the start can proceed directly to policy. Normal finish
retains torque; explicit shutdown and fault handling are separate paths.

For `task-start`, a DOWN/STOPPED CAN interface with retained error counters is
initialized once after exclusive ownership and physical identity checks. This
handles counters left over from a previous stopped session. The original
cumulative error/drop baseline is retained: initialization must produce healthy
live CAN status, followed by all 40 complete motor-feedback rounds and the native
disabled-motor check before enabling. Persistent/new errors or missing motor
replies still abort; neither failed preflight nor a running motor fault triggers
another initialization or automatic re-enable. The existing run report records
`startup_can_initialization` when retained counters were encountered.

Task OS-level CAN queries run in a separate read-only worker so slow `ip`/`tc`
calls cannot block producer heartbeats. Query subprocesses are time-limited;
failed or expired checks still stop the supervisor. The native CAN/motor guards
and producer timeout remain active. `maximum_os_health_check_s` in the run report
records the longest completed OS health check.

The right-Follower parking pose is stored separately in
`configs/poses/right_follower_park.json` by default. A task's optional `parking_pose`
selects a separate file, which must carry that task's identity. With the controller stopped and the arm
stationary, `just capture-park-pose-right` saves the current measured pose through
a bounded feedback query without enabling motors. It refuses an existing motor
owner and checks only the right Follower interface. To park a running task, use
`just task-park SESSION`; wait for `parked_hold` in `task-status`. Parking retains
the same owner, gains and fault guards, with smooth speed/acceleration-limited
references; it does not disable the arm or guarantee collision clearance.
Use `task-finish` to return from parking to the task start before another policy
run. `task-park` requires a running owner built with parking support; stopped
sessions cannot accept it. No camera or model inference is needed for parking.

### Unified whiteboard wiping

Use `just task-check wipe-board-unified` to validate the Unified task definition
and its recorded start pose. It uses the `Wipe the whiteboard.` prompt, both
right-side camera views, and causal right Follower joint and six-axis wrench
history. The server predicts 32 absolute joint and gripper samples at 30 Hz.
The checkpoint is the 5,000-update Torch run 25510503.
For this task, a delayed model response does not expire the captured policy
observation. Camera and joint feedback are checked when captured, while live
motor feedback, command heartbeat, and motor fault guards remain enforced.

The prediction service runs as `vlai-wipe-unified.service` on `5090-shanghai`
and reads the checkpoint from the 4090 data disk through the read-only
`vlai-wipe-unified-storage.service` mount.
Jetson's user service `vlai-wipe-unified-direct@8814.service` opens a direct
SSH tunnel to the 5090 and exposes the WebSocket on Jetson loopback port
8814. Check the tunnel with
`systemctl --user status vlai-wipe-unified-direct@8814.service`.
From the Jetson repository, run
`.venv/bin/python scripts/inference/wipe_replay.py` to verify the checkpoint,
feature identity and predictions against held-out dataset footage.

### Sand-pouring execution

The completed real VLAI sand-pouring Unified checkpoint is on `work-pc` at
`/data/research/pengyue/vlai-pour-inference-20261112/checkpoints/unified-pour-29999`.
The deployment root contains verified inference weights/normalization, exact
`source-v3/`, training identity, preparation statistics and FK geometry; see its
`README.md` for the input contract. It was trained for 50/100/200 g of sand
(30,000 updates, seed42), not water, and has no separate pouring pi0 baseline.
Its numerical input is `quantity_normalized = target_mass_g / 100`, not distance.
`just inference-pour` deploys/starts or reuses the separate
`vlai-pour-unified-live.service` on `work-pc:8810`, opens the Jetson
`vlai-pour-unified-tunnel`, and warms it using actual recorded sand-pouring
observations from `data/datasets-right-only/pour_sand_100g`. This does not access
motors. It uses source-v3 and the pouring force statistics/geometry in
`configs/inference/pour_unified/`; distance services and inputs remain separate.
Wait for both warmup passes to complete before requesting policy.

The default task `configs/tasks/pour-mass-unified.json` requests **100 g** with
the full training prompt `从250g沙子中倒100g`. To select 50 or 200 g, change both
`target_mass_g` and `prompt` in that file, run `just task-check pour-mass-unified`,
then warm and start a new task session. Warmup selects the matching local dataset.
The task rejects mixed distance/mass inputs and mismatched mass/prompt pairs.
`task-status` reports `target_mass_g`. Scale readings and privileged initial mass
are not policy inputs; there is no measured-mass automatic stop.

Pouring has separate motor settings in `configs/tasks/pour_follower_control.json`.
All eight Kp/Kd gains match the collection configuration recorded by the pouring
datasets (`c892986d...`); J7 uses Kp=25 and Kd=0.2. Pouring sets
`torque_limit_action` to `warn`. Measured torque above the configured thresholds
(J4 at 8 Nm and J7 at 3 Nm) produces a terminal warning at the start of each
excursion. `task-status` reports `native.torque_warnings` and `native.torque_nm`
in joint order. Other tasks can independently configure their torque response.
Transit reference speed and acceleration remain bounded. Position bounds,
temperature, motor status, feedback and protocol endpoint checks remain enforced. Drive parameters are not changed;
their current limits have not been verified. These changes align gains and remove the extra torque
shutdown rule, but do not establish full parity with the teleoperation SDK.
Loaded and emptied-cup validation remains outstanding. Pouring uses
`arrival_mode: settled`: start/return/park reference motion must finish (including
the command filter), with no pending motion, fresh motor feedback and 0.5 seconds
of stationary feedback. Every motor must stay within 3 deg/s and a 0.3-degree
position span. Offset from the saved position remains visible as a warning above
2 degrees but does not block policy. `task-status` reports completion, freshness,
settling duration and position warnings under `arrival`. Failure to settle within
5 seconds enters `arrival_failed_hold`, retaining holding effort. After settling,
an explicit `task-policy` rechecks freshness and readiness without repeating the
start motion; policy cannot start from a parked pose. Other tasks retain their
position arrival check. Configuration/code changes apply to a new owner, not an
already running process. Explicit finish/park remains available.

Record the independent start with
`just capture-start-pose-right pour-mass-unified` while teleoperation is active
and stationary; use `update-start-pose-right` to replace it. This does not change
`data/start_poses/push-distance.json`. After the normal supported handoff from
teleoperation and with no other motor owner, run in Jetson tmux:

```bash
tmux new -s pour-task
cd /home/nvidia/vlai-l1-runtime
SESSION=data/task-runs/pour-unified-001  # choose a new directory for each owner
just task-start pour-mass-unified "$SESSION"
```

In another terminal:

```bash
cd /home/nvidia/vlai-l1-runtime
SESSION=data/task-runs/pour-unified-001
just task-status "$SESSION"       # wait for ready
just task-policy "$SESSION" 32    # first bounded trial; returns to start and holds
# For a continuous episode once the bounded trial has been assessed:
just task-policy "$SESSION"
just task-finish "$SESSION"       # return to the pouring start and hold
just task-park "$SESSION"         # move to the separate parking pose and hold
```

Pouring uses `configs/poses/pour_mass_unified_park.json` as its independent park.
To replace it while right-side teleoperation is running and the Follower is
stationary, run `just capture-task-park-pose-right pour-mass-unified`. This reads
the existing feedback without motor commands and leaves both task starts and
the default pushing park unchanged. The task-specific park selection applies to
new task owners; do not restart an enabled owner merely to load code changes.

The existing camera recording, force-history freshness checks, motor guards and
shutdown path apply. The full causal history capacity is 16384 samples at 30 Hz;
exhaustion rejects policy and holds. Recorded-observation warmup verifies model
loading and bounded predictions, not live pouring accuracy or collision clearance.

### Spring contact-force Unified experiment

The completed 5,000-update checkpoint is served by the existing prediction-only
service on `5090` at `/home/cv/checkpoints/vlai-l1-contact-force-b8678f1-5k/unified`.
Its reverse connection exposes `ws://127.0.0.1:8811` on Jetson. The same model
accepts explicit 3, 6, and 9 N targets. `just inference-contact` checks this
existing service with two predictions from a real recorded spring episode; it
does not open motors or start another model server.

The task is `configs/tasks/push-spring.json`, initially set to 3 N. To request
6 or 9 N for a new owner, change both `target_force_n` and `prompt` to the
matching `Push the spring to a contact force of 6 N.` or `9 N.` instruction,
then run `just task-check push-spring` and `just inference-contact`. The serving
adapter converts the explicit target to its trained numerical input; the client
does not send `quantity_normalized`.

The spring task uses `configs/tasks/spring_follower_control.json`. Its software
torque thresholds produce warnings, with J1 at 13 Nm and J4 at 9 Nm. Position, temperature, motor status,
feedback and protocol endpoint faults still stop the task. The task failure
output includes the last native phase and feedback to distinguish transit from
hold.

New spring owners persist `report.json`, `task-status.json`, controller logs,
per-episode `predictions.jsonl`, and both camera videos under `SESSION`.
Each episode also writes `force-<timestamp>.csv` with the 30 Hz raw six-axis
force/torque sample used by Unified, the matching Follower joint positions,
and both source timestamps. Use the force columns to compare policy-run peaks.
Existing owners keep their startup logging settings.

The saved start is `data/start_poses/push-spring.json`, captured from a stationary
right Follower on 2026-12-02 under the current system config. Task startup still checks fresh feedback and
the live Follower before moving to it. In Jetson terminal 1:

```bash
cd /home/nvidia/vlai-l1-runtime
just task-check push-spring
just inference-contact
tmux new -s spring-owner
SESSION=data/task-runs/push-spring-001  # choose a new directory
just task-start push-spring "$SESSION"
```

In terminal 2, using the same `SESSION`:

```bash
cd /home/nvidia/vlai-l1-runtime
SESSION=data/task-runs/push-spring-001
just task-status "$SESSION"       # wait for ready
just task-policy "$SESSION"       # continuous; no action count
```

To stop a running episode from another terminal, run
`just task-finish data/task-runs/push-spring-001`; it returns to the saved start
and holds. `just task-policy` runs until explicitly finished, parked, or a fault rejects it.
The configured motor and feedback guards remain in force. No independent force
sensor collector may hold the HKVL serial port during Unified inference.

### Policy video recording

Automatic inference video is disabled by default with `RECORD_POLICY_VIDEO = False`
in `src/vlai_l1_runtime/task_runtime.py`; the spring, wipe-board baseline, and
wipe-board Unified tasks enable video and persistent logs specifically. Other tasks retain their existing recording
settings. When persistent logs are enabled without video, each episode writes
its prediction trace as `SESSION/predictions-<timestamp>.jsonl`.

Both wipe-board tasks retain the session directory, including policy videos, motor feedback,
predictions and fault reports, after normal completion or a fault exit.
After a wipe-board owner stops with verified motor disable, the same `SESSION`
can be passed to `just task-start wipe-board "$SESSION"` or
`just task-start wipe-board-unified "$SESSION"` again. The next run is
written under `SESSION/runs/run-0001/` (then `run-0002/`, and so on), preserving
the original run. Status and policy commands using `SESSION` resolve the newest
run. An active owner must finish or shut down before starting another run.

With video enabled, each live `task-policy` episode records AgentView and
right-wrist RGB through independent clients of the existing camera service. A separate
process encodes MJPEG AVI segments (900 frames each, nominal playback 30 fps)
under `SESSION/videos/policy-<timestamp>/`; inference waits for the first recorded
frame pair before producing targets. Encoding does not run in the motor loop.
Each camera CSV records source monotonic timestamps, sequence and stream epoch;
use these timestamps for synchronization and actual frame timing, not AVI duration.
The recorder keeps all completed segments, does not rotate away old episodes,
and records failures in `recording.json`. Normal finish/park stops recording;
recorder failure rejects policy and requests hold through the existing controller,
without an automatic motor disable. Hardware fault handling remains unchanged.
Disk space below 1 GiB or loss of camera frames fails recording explicitly.
`predictions.jsonl` preserves raw action chunks, observation/request/response
timestamps and measured joint state for diagnosing chunk-boundary discontinuities.
An abrupt power loss can leave the current AVI segment incomplete; earlier closed
segments remain available. Existing running owners do not load this new code;
the feature applies to a newly started task owner. Do not restart an enabled owner
merely to install recording.

### Model interface and motor control

Native pi0 consumes AgentView and right-wrist RGB, ordered joint8 degrees and
the full language prompt; its server adapter ignores the separate numeric
`target_distance_cm` field. Unified explicitly consumes that numeric distance
as well as measured force/FK history. Both output horizon32 at 30 Hz and validate
checkpoint identity. Camera/model/history work stays outside the motor loop.

### Unified execution

`just inference-unified` starts or reuses `vlai-unified-live.service` on `work-pc`
port 8809 and the Jetson tmux tunnel `vlai-unified-tunnel`. It warms the checkpoint
using an existing recorded observation, without motor access. Initial compilation
can take minutes; warmup must finish before requesting live policy. The pi0
service remains available on 8808.

Use `just task-start push-distance-unified SESSION` in Jetson tmux with a new
output directory. This task shares the existing `push-distance` start pose and
parking pose, but pins `unified-29999`. After `task-status` reports `ready`, a
first bounded trial is `just task-policy SESSION 32` (32 action samples, nominally
about 1.07 seconds, then automatic return to the start and hold). The existing
`task-finish`, `task-park`, and `task-shutdown` commands also apply. Live feedback
and ownership must still be healthy at startup; this is not an automatic fault retry.

Unified opens the HKVL force sensor exclusively for policy input. Do not run a
separate serial collector at the same time. Its 30 Hz measured history contains
the latest ten joint8/wrench6 samples and the full episode prefix of 22 features,
using assets in `configs/inference/unified/`. Startup padding repeats the first
real sample exactly as in training; no force samples are fabricated. Every new
policy episode resets the history. Capacity is 16384 samples (about 546 seconds at 30 Hz);
exhaustion, missing/stale force, or invalid alignment rejects policy and holds.
The serving entry point accepts `--history-capacity 16384` (the default), and
advertises that capacity to clients. Deploy `scripts/inference/serve_native.py`
as the inference host's `bin/serve_native.py` when upgrading the service.
Warmup preserves the measured prefix and pads the remaining entries with masked
zeros. Capacity changes require a new task process; existing motor owners keep
their loaded code. Training data and checkpoint weights retain their original
2048-sample setup; longer-history prediction checks do not validate pushing quality.
The prefix is never silently truncated. `task-status` exposes the loaded model,
prompt and target distance. Neither model has measured block-distance completion:
action counts limit execution length, not centimeters. Live Unified pushing
performance has not been validated by the prediction-only checks.

Policy executes chunks serially: finish the current 32-action chunk, wait for
native completion with no pending target and holding state, then capture a fresh
observation and predict the next chunk. There is no advance prefetch. Merely
emptying the Python queue is insufficient: the active and pending native commands
must also finish. The owner remains enabled and heartbeat updates continue during
inference; these intentional inter-chunk holds can appear as policy gaps in
telemetry. Horizon32 and the within-chunk 30 Hz clock are unchanged. The continuous
motor-reference filter remains active, so native completion is not a guarantee of
zero physical tracking error. A finite action budget also waits for its last
native sample to finish before ending recording and returning to the start.
Unified temporal alignment failures may retry with new camera frames for up to
100 ms after the first mismatch, in the prediction worker. The 50 ms alignment
limit, feedback freshness and source fault checks remain enforced. Expired data,
history gaps and sensor faults are not retried. Errors include source timestamps;
successful recorded predictions include alignment retry counts and elapsed time.

### Motor control

The 100 Hz motor loop continuously conditions the 30 Hz absolute joint targets
with a 0.15-second first-order filter and a 20 deg/s reference slew limit
(`TaskCommandFilter`). It starts from the last commanded holding position without
resetting at chunk boundaries or dropping holding effort. This introduces lag and
changes the speed of the sent reference. The shared motor controller uses
measured speed for feedback and settling without disarming for speed alone.
Desired velocity and feedforward torque remain zero. Start/return use smooth planned trajectories, with duration calculated
from distance and configured reference limits.

Optional `position_gains` in the task control JSON sets right-Follower-only Kp/Kd;
omitted values use system gains. J7 uses 50/0.4. Teleoperation gains are unchanged.
Telemetry separates `desired_deg` (model/planner) from `reference_deg` (sent
command). `applied_sequence` identifies the sample selected for filtering, not
physical arrival at its original target.

### Results and fault diagnosis

Historical chunk timing diagnosis: the earlier controller predicted 32 samples
at 30 Hz and prefetched with 16 queued samples remaining, then appended the new
chunk from sample zero. The current serial schedule removes this prefetch overlap.
Thus its new plan starts executing after the remaining old plan, without temporal
alignment to the observation. In the retained pi0 `push-pi0-20cm-001` log, 14
observation/chunk boundaries are about 1.07 s apart; new-chunk observation ages
are 0.606–0.626 s. Maximum desired-joint boundary jump is 7.713 degrees (J7),
versus 0.455 degrees at the within-chunk 95th percentile; reported queue gaps are
zero. This supports chunk discontinuity/time alignment as a jitter hypothesis,
not a proven physical cause or a Unified result. Horizon32 matches training;
changing it alone is not an established fix. The continuous 0.15 s command filter
and J7 PD dynamics also affect physical response. Use timestamped video and
prediction records to distinguish block-boundary corrections from oscillation
while a reference is held. No action scheduling or motor gains were changed by
the recording implementation.

Session `task-status.json`, `report.json` and controller logs describe execution
and cleanup. A current-session pointer identifies a directory, not a live owner.
Read the actual owner state and fresh feedback. Preserve the native fault when
diagnosing a stop rather than treating secondary cleanup errors as its cause.
If communication is lost, a disable request may not be verifiable;
`disabled_verified: false` must not be interpreted as disabled or holding.

Arrival and sustained execution have been demonstrated with the current gains
and filtering: `data/task-runs/push-distance-20261110T110947/task-status.json`
records 470 chunks and 15,008 sent targets (about 8 minutes 20 seconds at 30 Hz).
That run ended with a shared USB/CAN disconnect and unverified disable, as recorded
in its `report.json`. These records establish execution, not verified 10 cm block
displacement or task success. Hardware health must be assessed from current state,
not this historical fault. Native task/filter and Python task, position-gain and
supervision tests cover the implementation; rerun affected checks when it changes.

## Teleoperation and collection

| Command | Purpose |
|---|---|
| `just sdk-start-right-only` | Start isolated right-side teleoperation. |
| `just sdk-status` | Inspect runtime processes and CAN state. |
| `just collect-right TASK "instruction"` | Record the configured right-side dataset. |
| `just collect TASK "instruction"` | Record with the configured bimanual setup. |
| `just reset-right` / `just reset` | Run SDK alignment, then disable the selected pair(s). |
| `just stop` | Disable both pairs and lower their CAN links. |
| `just panel-right` | Open the Operator Panel on port 8766. |

Managed collection starts its own configured motor runtime; do not pre-start a
competing teleoperation owner. SDK startup and Reset cause alignment motion.
Use teleoperation to refine the recording start, then press Enter / Start recording.
During recording, Enter saves, `d` discards, `q` discards and quits.
Right-only save keeps teleoperation active at the current pose; discard resets.
Bimanual save/discard resets. Quitting collection disables the selected motors.
An automatic task's normal finish instead returns and holds.

Collection inputs and data formats: [Datasets](docs/DATASETS.md).
Additional tools: [HKVL serial capture](docs/HKVL_SERIAL.md) and
[temporary two-camera recording](docs/TEMPORARY_RECORDING.md).

## Cameras

`just cameras` starts or reuses the persistent owner.
Use `just cameras status`, `just cameras logs`, `just cameras stop`,
`just camera-list` or `just camera-check` as needed.
MJPEG preview is on port 8088. Collection consumes the service's raw frames;
ending collection leaves the camera service available. Panel/preview are
trusted-LAN services without authentication.

Camera identities, roles, image settings, motor identities, gains, bounds and
timeouts live in `configs/system/vlai_l1.toml`. Runtime clients use one device
owner rather than opening competing handles.

## Development

Initialize pinned dependencies with `git submodule update --init --recursive`
when absent. `just sdk-build` builds the SDK/sidecar without starting hardware.
`just sdk-verify`, `just sdk-describe right` and `just hardware` inspect setup.
Runtime contracts support Python 3.10; LeRobot collection/export use Python 3.12.

```bash
uv sync --dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

Run only checks relevant to the change and reuse results for unchanged inputs.
Implementation lives in `src/vlai_l1_runtime/` and `native/xair_sidecar/`.
Task/model configuration lives in `configs/tasks/` and `configs/inference/`.
