# OpenArm Runtime Architecture

`openarm-runtime` is the composition root for the 4-arm OpenArm v1.0 / v1.1
bimanual station. It pairs a **150 Hz C++17 SocketCAN FD real-time core** with
thin Python adapters built on the shared zero-dependency
[`embodied-ops`](https://github.com/pengyue-polaron/embodied-ops) (installed from PyPI) core.

## Layered Overview

```mermaid
flowchart TD
    Agent["LLM / VLM Agent · GraspGen · Policy Runner"]
    MCP["openarm_runtime/control/mcp_bridge.py<br/>(thin wrapper over embodied_ops.skills.SkillMcpBridge)"]
    HTTP["openarm_runtime/control/skill_server.py · skills_registry.py · grasp_pipeline.py<br/>(SkillExecutionGate + SkillRegistry + SkillHttpServer + run_skill_http_server)"]
    Inf["openarm_runtime/remote_inference.py &amp; embodied_ops.inference<br/>(ManagedInferenceLease + GraspGenHttpClient)"]
    Backends["Swappable Backends (StateReader + CameraReader)<br/>DryRunBackend · MuJoCoSimBackend · RealOap1Backend"]
    CamOwner["camera_service.py &amp; camera_bridge.py<br/>Single V4L2/RealSense Camera Owner"]
    CamPrev["camera_preview.py (CameraPreviewServer :8088)<br/>embodied_ops.runtime.ThreadedCameraPreviewServer"]
    CamIPC["camera_ipc.py<br/>Raw UDS /run/openarm/camera-bridge.sock (30 Hz recording)"]
    CPP["cpp/openarm_unified_150hz (C++17 · SocketCAN FD)<br/>OAP1 command UDS · VL1S state UDS · KDL RNE/gravity/FT"]

    Agent --> MCP --> HTTP
    Agent --> HTTP
    HTTP --> Inf
    HTTP --> Backends
    Backends -->|"Real: HttpCameraReader"| CamPrev
    CamOwner --> CamPrev
    CamOwner --> CamIPC
    Backends -->|"OAP1 / VL1S UDS"| CPP
```

## Ownership vs. `embodied-ops`

| Concern | Owned by `embodied-ops` (PyPI) | Owned by `openarm-runtime` |
| --- | --- | --- |
| Multi-arm state & freshness | `ArmSpec`, `ArmSample`, `RobotSnapshot` (`validate_against_specs`, skew/freshness) | `openarm_arm_specs()` (left/right 7-DOF + gripper), `VL1S` UDS decoding, unit conversion |
| Camera observation & preview | `CameraFrame`, `CameraReader`, `FreshCameraReader`, `ThreadedCameraPreviewServer`, `CameraPreviewHttpServer`, strict `HttpCameraReader` | `V4L2CameraSet` (`CameraDeviceReader`), raw UDS `camera-bridge.sock`, OpenCV JPEG encoding, MuJoCo twin camera rendering |
| Guarded skills & MCP | `SkillExecutionGate` (`CancellationToken`, `stop_generation`, `run_exclusive`), `SkillRegistry`, `SkillHttpServer`, `run_skill_http_server`, `SkillMcpBridge` | `skills_registry.py`, `grasp_pipeline.py`, `mink` QP-IK, `SceneCollisionChecker` (pedestal/desk/obstacles), bimanual quintic planner, hand-eye transforms |
| Remote inference & GraspGen | `InferenceEndpoint`, `ManagedInferenceLease`, `GraspGenHttpClient` | SSH/systemd GPU worker profiles, local SSH tunnels, 150 Hz `OAP1` policy runner |
| Datasets & background export | `AtomicLeRobotEpisode`, `IdleExportWorker`, `run_export_job`/`run_export_cli`, `OutputDirectoryTransaction`, LeRobot v3 validation & v3-to-v2.1 format engine | 16-DOF bimanual / 8-DOF right-only schema, raw recording + HKVL FT fusion, collection policies |
| Web Workspace & real-time control | `embodied_ops.workspace` (`aiohttp` server + React 19 / Three.js UI + dynamic SVG favicon) & `embodied_ops.operator_panel` | `cpp/openarm_unified_150hz`, MIT gains/KDL calibration, `:8766` OpenArm telemetry/3D twin adapter (`web_workspace.py`, `panel.py`) |

## Swappable Execution Backends

Every control backend in [`src/openarm_runtime/control/backends.py`](../src/openarm_runtime/control/backends.py)
implements both `embodied_ops.runtime.StateReader` and `CameraReader`:

| Backend | Hardware Required | State & Motion | Camera Output |
| --- | --- | --- | --- |
| `dryrun` (`DryRunBackend`) | None | Instant kinematic state updates (ideal for offline tests & planning validation) | Synthetic RGB-D block for grasp observations, no regular preview |
| `sim` (`MuJoCoSimBackend`) | None (`[sim]` extra) | In-process 1:1 MuJoCo physics twin with optional `VL1S` mirror to Web Workspace | Rendered MuJoCo views (`overview`, `topdown`, `agent`, `wrist_left`, `wrist_right`) |
| `real` (`RealOap1Backend`) | Jetson Thor / Orin NX + `openarm_unified_150hz --mode policy-exec` | Serialized 150 Hz `OAP1` commands + `VL1S` state listener + settle-phase STOP hold | Read-only `HttpCameraReader` targeting `CameraPreviewServer` (+ optional MuJoCo mirror `overview`/`topdown`) |

## GraspGen-X

Use the shared HTTP `POST /api/skills/invoke` endpoint or MCP tools. Call
`observe_scene(for_grasp=true)` for an agent JPEG and a local `frame_id`.
Pass that ID and a pixel rectangle `bbox_xyxy` (exclusive upper edges) to
`grasp_infer` for inspection or directly to `plan_grasp` for a preview.
Only `execute_grasp(plan_id)` moves the arms. The service keeps the latest
frame for up to 30 seconds and one pending plan. Execution consumes both.
STOP invalidates both the frame and pending plan. A null `grasp_held` means retention is unknown.

Set `OPENARM_GRASPGEN_URL` on the skill server (default `http://127.0.0.1:8816`).
The real backend uses the agent serial from `configs/system/openarm.toml`
and needs exclusive access to both D455 streams. Sim uses the MuJoCo agent
camera. To preview the dryrun block, run `just graspgen-check --bbox 300 220 340 260`
against a running dryrun skill server with GraspGen-X available.

## What stops motion

| Event | Controller response |
| --- | --- |
| No OAP1 command yet | Each follower holds its initial position. |
| An active OAP1 stream expires | The controller closes the policy socket. All selected followers hold their last commanded joints with zero target velocity and gravity compensation. A side without a command keeps its initial target. Late packets cannot restart motion. |
| Operator stops a parked-on-exit workflow | One interrupt requests parking, including during homing after initial hold verification. An explicit second interrupt retains its emergency meaning. |
| Motor feedback, tracking, or bus fault | The native fault path still takes precedence. A policy hold does not suppress hardware checks. |

A policy hold can remain powered indefinitely. Use normal stop to park before
starting a new policy session. The panel reports a slow shutdown as `stopping`.
Only the controller's final verification reports whether all axes disabled.

## Camera Split: Raw IPC vs. HTTP Preview

To guarantee **one exclusive owner per physical USB/RealSense camera** without
starving 30 Hz LeRobot recording:
1. **`camera_service.py` + `camera_bridge.py`** own the physical V4L2/RealSense
   devices once and fan out frames in parallel to two consumers:
2. **`camera_ipc.py`** serves copied uncompressed raw RGB frames over Unix
   domain socket `/run/openarm/camera-bridge.sock` for 30 Hz data collection and
   camera health checks.
3. **`camera_preview.py`** (`CameraPreviewServer`, built on
   `embodied_ops.runtime.ThreadedCameraPreviewServer` on `:8088`) encodes
   low-rate JPEGs and serves `/healthz`, `/{role}.mjpg`, and
   `/snapshot/{role}.jpg` (with `X-Frame-Seq` and `X-Frame-Age-Ms`). Browsers
   consume `:8088` directly, while the Python `RealOap1Backend` / skill server
   reads `:8088` via `HttpCameraReader` without touching camera drivers.

## Shared Skill Paradigm with Galaxea A1

Both `openarm-runtime` and `galaxea-a1-runtime` run on `embodied_ops.skills`:
- Identical discovery (`/api/skills/catalog`), invocation (`/api/skills/invoke`),
  non-blocking stop fast-path (`/api/skills/stop`), camera snapshots
  (`/api/camera/{role}.jpg`), and MCP stdio bridge (`SkillMcpBridge`).
- **Robot-specific payloads stay explicit**: OpenArm skills take bimanual
  `side` (`"left"` / `"right"`) and 7-joint vectors (`q_rad` / `q_deg`),
  whereas Galaxea A1 skills address a single 6-DOF arm.
