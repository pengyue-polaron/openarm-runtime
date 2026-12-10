"""Zero-dependency MCP (Model Context Protocol) JSON-RPC 2.0 stdio bridge.

Exposes OpenArm's guarded skills (`robot_get_state`, `robot_observe_scene`,
`robot_plan_move_eef`, `robot_move_eef`, `robot_plan_grasp`, `robot_execute_grasp`,
`robot_place`, `robot_set_gripper`, `robot_go_ready`, `robot_go_park`,
`robot_manage_obstacles`, `robot_stop`) directly as MCP tools for LLM/VLM Agents.

Runs either in-process (`--backend sim|dryrun`) or forwarding over HTTP to a
running `OpenArmSkillServer` (`--skill-url http://127.0.0.1:8780`).
"""

from __future__ import annotations

import json
import sys
import threading
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from .skill_server import OpenArmSkillService, build_skill_service

_MCP_PROTOCOL_VERSION = "2024-11-05"

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "robot_get_state",
        "description": "Read bimanual OpenArm joint angles, TCP poses, gripper widths, desk/self/obstacle clearances, and active contacts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "robot_observe_scene",
        "description": "Observe the station layout, active obstacles, camera extrinsics, and optionally capture a camera snapshot.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "camera": {"type": "string", "default": "agent"},
                "include_image_b64": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "robot_plan_move_eef",
        "description": "Dry-run 7-DOF IK and collision-free motion planning to a target end-effector pose without moving the robot.",
        "inputSchema": {
            "type": "object",
            "required": ["side", "position"],
            "properties": {
                "side": {"type": "string", "enum": ["left", "right"]},
                "position": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "quat_wxyz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "yaw_rad": {"type": "number", "default": 0.0},
                "pitch_tilt_rad": {"type": "number", "default": 0.25},
                "linear": {"type": "boolean", "default": False},
                "position_only": {"type": "boolean", "default": False},
                "frame": {"type": "string", "default": "base"},
            },
        },
    },
    {
        "name": "robot_move_eef",
        "description": "Plan, collision-verify, and execute a guarded end-effector motion for the left or right OpenArm.",
        "inputSchema": {
            "type": "object",
            "required": ["side", "position"],
            "properties": {
                "side": {"type": "string", "enum": ["left", "right"]},
                "position": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "quat_wxyz": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "yaw_rad": {"type": "number", "default": 0.0},
                "pitch_tilt_rad": {"type": "number", "default": 0.25},
                "linear": {"type": "boolean", "default": False},
                "speed_scale": {"type": "number", "default": 0.85},
                "frame": {"type": "string", "default": "base"},
                "stop_on_contact_n": {"type": "number"},
            },
        },
    },
    {
        "name": "robot_move_bimanual_eef",
        "description": "Simultaneously move both OpenArm end-effectors via coupled 14-DOF mink QP-IK with live desk and inter-arm self-collision avoidance.",
        "inputSchema": {
            "type": "object",
            "required": ["left", "right"],
            "properties": {
                "left": {"type": "object", "required": ["position"]},
                "right": {"type": "object", "required": ["position"]},
                "position_only": {"type": "boolean", "default": False},
                "speed_scale": {"type": "number", "default": 0.80},
                "frame": {"type": "string", "default": "base"},
            },
        },
    },
    {
        "name": "robot_plan_grasp",
        "description": "Rank and collision-verify one or more GraspGen 6-DoF grasp candidates without moving the robot.",
        "inputSchema": {
            "type": "object",
            "required": ["side"],
            "properties": {
                "side": {"type": "string", "enum": ["left", "right"]},
                "candidates": {"type": "array", "items": {"type": "object"}},
                "position": {"type": "array", "items": {"type": "number"}},
                "quat_wxyz": {"type": "array", "items": {"type": "number"}},
                "width_m": {"type": "number", "default": 0.06},
                "pregrasp_offset_m": {"type": "number", "default": 0.08},
                "lift_height_m": {"type": "number", "default": 0.10},
                "target_obstacle_id": {"type": "string"},
            },
        },
    },
    {
        "name": "robot_perceive_grasp",
        "description": (
            "Capture live agent-view D455 RGB-D, run remote RTX 4090 GraspGen-X for 6-DoF grasp proposals "
            "with OpenArm approach-cone ranking and fingertip offset, and plan (or execute) a collision-free grasp."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "side": {"type": "string", "enum": ["auto", "left", "right"], "default": "auto"},
                "bbox_xyxy": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4, "description": "Target [x1, y1, x2, y2] in raw agent RGB pixels (matching robot_observe_scene)."},
                "bbox_in_depth_frame": {"type": "boolean", "default": False},
                "debug_image_path": {"type": "string"},
                "desk_top_z": {"type": "number", "description": "Optional measured support surface height in base frame (m)."},
                "tip_backoff_m": {"type": "number", "default": 0.020},
                "close_open_frac": {"type": "number", "default": 0.0},
                "collision_filter": {"type": "boolean"},
                "execute": {"type": "boolean", "default": False},
                "speed_scale": {"type": "number", "default": 0.70},
            },
        },
    },
    {
        "name": "robot_execute_grasp",
        "description": "Rank GraspGen candidates and execute the top collision-free multi-stage grasp (approach -> descend -> close -> lift).",
        "inputSchema": {
            "type": "object",
            "required": ["side"],
            "properties": {
                "side": {"type": "string", "enum": ["left", "right"]},
                "candidates": {"type": "array", "items": {"type": "object"}},
                "position": {"type": "array", "items": {"type": "number"}},
                "quat_wxyz": {"type": "array", "items": {"type": "number"}},
                "width_m": {"type": "number", "default": 0.06},
                "pregrasp_offset_m": {"type": "number", "default": 0.08},
                "lift_height_m": {"type": "number", "default": 0.10},
                "target_obstacle_id": {"type": "string"},
                "contact_force_limit_n": {"type": "number"},
            },
        },
    },
    {
        "name": "robot_place",
        "description": "Execute a guarded multi-stage place (preplace -> descend -> open gripper -> retreat).",
        "inputSchema": {
            "type": "object",
            "required": ["side", "position"],
            "properties": {
                "side": {"type": "string", "enum": ["left", "right"]},
                "position": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 3,
                    "maxItems": 3,
                },
                "quat_wxyz": {"type": "array", "items": {"type": "number"}},
                "yaw_rad": {"type": "number", "default": 0.0},
                "preplace_height_m": {"type": "number", "default": 0.10},
                "release_open_frac": {"type": "number", "default": 0.85},
            },
        },
    },
    {
        "name": "robot_set_gripper",
        "description": "Open or close the left or right parallel gripper by normalized open_frac (0..1) or jaw width_m (0..0.088).",
        "inputSchema": {
            "type": "object",
            "required": ["side"],
            "properties": {
                "side": {"type": "string", "enum": ["left", "right"]},
                "open_frac": {"type": "number"},
                "width_m": {"type": "number"},
            },
        },
    },
    {
        "name": "robot_go_ready",
        "description": "Move both arms through the calibrated desk-safe homing sequence to the tabletop ready pose.",
        "inputSchema": {
            "type": "object",
            "properties": {"speed_scale": {"type": "number", "default": 0.8}},
        },
    },
    {
        "name": "robot_go_park",
        "description": "Retract both arms through the calibrated desk-safe reverse sequence to the compact rest pose.",
        "inputSchema": {
            "type": "object",
            "properties": {"speed_scale": {"type": "number", "default": 0.8}},
        },
    },
    {
        "name": "robot_manage_obstacles",
        "description": "Add, remove, list, or clear dynamic tabletop collision obstacles (box, cylinder, sphere) in base frame.",
        "inputSchema": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["add", "remove", "clear", "list"]},
                "id": {"type": "string"},
                "kind": {"type": "string", "enum": ["box", "cylinder", "sphere"]},
                "position": {"type": "array", "items": {"type": "number"}},
                "size": {"type": "array", "items": {"type": "number"}},
            },
        },
    },
    {
        "name": "robot_set_station",
        "description": "Read or update physical station bounds (such as measured tabletop/tray desk_top_z in meters).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "desk_top_z": {"type": "number"},
                "safety_margin_m": {"type": "number"},
            },
        },
    },
    {
        "name": "robot_stop",
        "description": "Immediately abort any in-flight robot motion.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class _HttpSkillProxy:
    """Forwards MCP tool invocations to a running OpenArmSkillServer over HTTP."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(f"{self.base_url}{path}", data=data, headers=headers, method=method)
        try:
            with urlopen(req, timeout=60.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return {"ok": False, **parsed}
            except json.JSONDecodeError:
                pass
            return {"ok": False, "error": f"HTTP {exc.code}: {raw}"}

    def dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "robot_get_state":
            return self._call("GET", "/api/state")
        if tool_name == "robot_observe_scene":
            cam = quote(str(args.get("camera", "agent")), safe="")
            inc = "1" if args.get("include_image_b64") else "0"
            return self._call("GET", f"/api/scene?camera={cam}&include_image={inc}")
        if tool_name == "robot_plan_move_eef":
            return self._call("POST", "/api/plan/move_eef", args)
        if tool_name == "robot_move_eef":
            return self._call("POST", "/api/skill/move_eef", args)
        if tool_name == "robot_move_bimanual_eef":
            return self._call("POST", "/api/skill/move_bimanual_eef", args)
        if tool_name == "robot_plan_grasp":
            return self._call("POST", "/api/plan/grasp", args)
        if tool_name == "robot_perceive_grasp":
            return self._call("POST", "/api/skill/perceive_grasp", args)
        if tool_name == "robot_execute_grasp":
            return self._call("POST", "/api/skill/grasp", args)
        if tool_name == "robot_place":
            return self._call("POST", "/api/skill/place", args)
        if tool_name == "robot_set_gripper":
            return self._call("POST", "/api/skill/gripper", args)
        if tool_name == "robot_go_ready":
            return self._call("POST", "/api/skill/ready", args)
        if tool_name == "robot_go_park":
            return self._call("POST", "/api/skill/park", args)
        if tool_name == "robot_set_station":
            return self._call("POST", "/api/station", args) if args else self._call("GET", "/api/station")
        if tool_name == "robot_stop":
            return self._call("POST", "/api/skill/stop", {})
        if tool_name == "robot_manage_obstacles":
            act = args.get("action")
            if act == "list":
                return self._call("GET", "/api/obstacles")
            if act == "clear":
                return self._call("POST", "/api/obstacles/clear", {})
            if act == "remove":
                return self._call("DELETE", f"/api/obstacles/{quote(str(args['id']), safe='')}")
            return self._call("POST", "/api/obstacles", args)
        raise ValueError(f"Unknown MCP tool: {tool_name}")


def dispatch_local_tool(
    service: OpenArmSkillService, tool_name: str, args: dict[str, Any]
) -> dict[str, Any]:
    if tool_name == "robot_get_state":
        return service.get_state()
    if tool_name == "robot_observe_scene":
        return service.observe_scene(
            camera=str(args.get("camera", "agent")),
            include_image_b64=bool(args.get("include_image_b64", False)),
        )
    if tool_name == "robot_plan_move_eef":
        _, res = service.plan_move_eef(args)
        return res
    if tool_name == "robot_move_eef":
        return service.move_eef(args)
    if tool_name == "robot_move_bimanual_eef":
        return service.move_bimanual_eef(args)
    if tool_name == "robot_plan_grasp":
        _, res = service.plan_grasp(args)
        return res
    if tool_name == "robot_perceive_grasp":
        return service.perceive_and_grasp(args)
    if tool_name == "robot_execute_grasp":
        return service.execute_grasp(args)
    if tool_name == "robot_place":
        return service.place(args)
    if tool_name == "robot_set_gripper":
        return service.set_gripper(args)
    if tool_name == "robot_go_ready":
        return service.go_ready(speed_scale=float(args.get("speed_scale", 0.8)))
    if tool_name == "robot_go_park":
        return service.go_park(speed_scale=float(args.get("speed_scale", 0.8)))
    if tool_name == "robot_set_station":
        return service.update_station(args) if args else service.get_station()
    if tool_name == "robot_stop":
        return service.stop()
    if tool_name == "robot_manage_obstacles":
        act = args.get("action")
        if act == "list":
            return {"ok": True, "obstacles": service.checker.list_obstacles()}
        if act == "clear":
            return service.clear_obstacles()
        if act == "remove":
            return service.remove_obstacle(str(args["id"]))
        return service.add_obstacle(args)
    raise ValueError(f"Unknown MCP tool: {tool_name}")


def handle_mcp_request(
    req: dict[str, Any],
    dispatch_fn: Any,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return response dict (or None for notifications)."""
    method = req.get("method")
    req_id = req.get("id")
    if method == "notifications/initialized" or req_id is None:
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": _MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "vlai-openarm-skills", "version": "1.0.0"},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        params = req.get("params") or {}
        name = str(params.get("name", ""))
        args = params.get("arguments") or {}
        try:
            result = dispatch_fn(name, args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "isError": not bool(result.get("ok", True)),
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {"type": "text", "text": json.dumps({"ok": False, "error": str(exc)})}
                    ],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_mcp_stdio(
    *,
    skill_url: str | None = None,
    backend: str = "sim",
) -> int:
    """Run MCP JSON-RPC 2.0 server over stdin/stdout (newline-delimited JSON)."""
    service: OpenArmSkillService | None = None
    if skill_url:
        proxy = _HttpSkillProxy(skill_url)
        dispatch_fn = proxy.dispatch
    else:
        service = build_skill_service(backend)
        dispatch_fn = lambda name, args: dispatch_local_tool(service, name, args)  # noqa: E731

    stdout_lock = threading.Lock()
    workers: list[threading.Thread] = []

    def _write_resp(resp: dict[str, Any] | None) -> None:
        if resp is None:
            return
        line_out = json.dumps(resp, ensure_ascii=False) + "\n"
        with stdout_lock:
            sys.stdout.write(line_out)
            sys.stdout.flush()

    def _run_async(request: dict[str, Any]) -> None:
        _write_resp(handle_mcp_request(request, dispatch_fn))

    try:
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            try:
                req = json.loads(text)
            except json.JSONDecodeError as exc:
                _write_resp(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": f"Parse error: {exc}"},
                    }
                )
                continue
            # Dispatch blocking tool calls on worker threads so robot_stop stays responsive
            tool_name = (
                (req.get("params") or {}).get("name") if req.get("method") == "tools/call" else None
            )
            if req.get("method") == "tools/call" and tool_name != "robot_stop":
                th = threading.Thread(target=_run_async, args=(req,), daemon=True)
                workers.append(th)
                th.start()
            else:
                _write_resp(handle_mcp_request(req, dispatch_fn))
        for th in workers:
            th.join(timeout=5.0)
    finally:
        if service is not None:
            service.close()
    return 0
