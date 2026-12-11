"""Single-source ``SkillRegistry`` schemas and HTTP ``RouteBinding``s for OpenArm."""

from __future__ import annotations

from typing import TYPE_CHECKING

from embodied_ops.skills import RouteBinding, SkillRegistry, SkillSpec

if TYPE_CHECKING:
    from .skill_server import OpenArmSkillService


def build_openarm_skill_registry(service: OpenArmSkillService) -> SkillRegistry:
    """Build the single-source ``embodied_ops.skills.SkillRegistry`` for OpenArm."""
    reg = SkillRegistry(robot_id="openarm", gate=service.gate)
    side_schema = {"type": "string", "enum": ["left", "right"]}
    pos_schema = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
    quat_schema = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}

    reg.register(
        SkillSpec(
            name="get_state",
            description="Read bimanual OpenArm joint angles, TCP poses, gripper widths, desk/self/obstacle clearances, and active contacts.",
            access="read",
        ),
        lambda _a, _c: service.get_state(),
    )
    reg.register(
        SkillSpec(
            name="observe_scene",
            description="Observe the station layout, active obstacles, camera extrinsics, and optionally capture a camera snapshot.",
            input_schema={
                "type": "object",
                "properties": {
                    "camera": {"type": "string", "default": "agent"},
                    "include_image_b64": {"type": "boolean", "default": False},
                },
            },
            access="read",
        ),
        lambda a, _c: service.observe_scene(
            camera=str(a.get("camera", "agent")),
            include_image_b64=bool(a.get("include_image_b64", False)),
        ),
    )
    reg.register(
        SkillSpec(
            name="plan_move_eef",
            description="Dry-run 7-DOF IK and collision-free motion planning to a target end-effector pose without moving the robot.",
            input_schema={
                "type": "object",
                "required": ["side", "position"],
                "properties": {
                    "side": side_schema,
                    "position": pos_schema,
                    "quat_wxyz": quat_schema,
                    "yaw_rad": {"type": "number", "default": 0.0},
                    "pitch_tilt_rad": {"type": "number", "default": 0.25},
                    "linear": {"type": "boolean", "default": False},
                    "position_only": {"type": "boolean", "default": False},
                    "frame": {"type": "string", "default": "base"},
                },
            },
            access="read",
        ),
        lambda a, _c: service.plan_move_eef(a)[1],
    )
    reg.register(
        SkillSpec(
            name="move_eef",
            description="Plan, collision-verify, and execute a guarded end-effector motion for the left or right OpenArm.",
            input_schema={
                "type": "object",
                "required": ["side", "position"],
                "properties": {
                    "side": side_schema,
                    "position": pos_schema,
                    "quat_wxyz": quat_schema,
                    "yaw_rad": {"type": "number", "default": 0.0},
                    "pitch_tilt_rad": {"type": "number", "default": 0.25},
                    "linear": {"type": "boolean", "default": False},
                    "speed_scale": {"type": "number", "default": 0.85},
                    "frame": {"type": "string", "default": "base"},
                    "stop_on_contact_n": {"type": "number"},
                },
            },
            access="mutate",
        ),
        lambda a, c: service.move_eef(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="move_bimanual_eef",
            description="Simultaneously move both OpenArm end-effectors via coupled 14-DOF IK with live desk and self-collision avoidance.",
            input_schema={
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
            access="mutate",
        ),
        lambda a, c: service.move_bimanual_eef(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="move_joints",
            description="Plan and execute a collision-verified 7-DOF joint-space move for left or right arm.",
            input_schema={
                "type": "object",
                "required": ["side"],
                "properties": {
                    "side": side_schema,
                    "q_rad": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 7,
                        "maxItems": 7,
                    },
                    "q_deg": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 7,
                        "maxItems": 7,
                    },
                    "speed_scale": {"type": "number", "default": 0.85},
                },
            },
            access="mutate",
        ),
        lambda a, c: service.move_joints(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="plan_grasp",
            description="Rank and collision-verify GraspGen 6-DoF grasp candidates without moving the robot.",
            input_schema={
                "type": "object",
                "required": ["side"],
                "properties": {
                    "side": side_schema,
                    "candidates": {"type": "array", "items": {"type": "object"}},
                    "position": pos_schema,
                    "quat_wxyz": quat_schema,
                    "width_m": {"type": "number", "default": 0.06},
                    "pregrasp_offset_m": {"type": "number", "default": 0.08},
                    "lift_height_m": {"type": "number", "default": 0.10},
                    "target_obstacle_id": {"type": "string"},
                },
            },
            access="read",
        ),
        lambda a, _c: service.plan_grasp(a)[1],
    )
    reg.register(
        SkillSpec(
            name="execute_grasp",
            description="Rank GraspGen candidates and execute the top collision-free multi-stage grasp.",
            input_schema={
                "type": "object",
                "required": ["side"],
                "properties": {
                    "side": side_schema,
                    "candidates": {"type": "array", "items": {"type": "object"}},
                    "position": pos_schema,
                    "quat_wxyz": quat_schema,
                    "width_m": {"type": "number", "default": 0.06},
                    "pregrasp_offset_m": {"type": "number", "default": 0.08},
                    "lift_height_m": {"type": "number", "default": 0.10},
                    "close_open_frac": {"type": "number", "default": 0.0},
                    "speed_scale": {"type": "number", "default": 0.80},
                    "contact_force_limit_n": {"type": "number"},
                },
            },
            access="mutate",
        ),
        lambda a, c: service.execute_grasp(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="perceive_grasp",
            description="Capture agent RGB-D, query GraspGen-X, and plan (or execute) a collision-free grasp.",
            input_schema={
                "type": "object",
                "properties": {
                    "side": {
                        "type": "string",
                        "enum": ["auto", "left", "right"],
                        "default": "auto",
                    },
                    "bbox_xyxy": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                    "execute": {"type": "boolean", "default": False},
                    "desk_top_z": {"type": "number"},
                    "speed_scale": {"type": "number", "default": 0.70},
                },
            },
            access="mutate",
        ),
        lambda a, c: service.perceive_and_grasp(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="place",
            description="Execute a guarded multi-stage place sequence (preplace -> descend -> release -> retract).",
            input_schema={
                "type": "object",
                "required": ["side", "position"],
                "properties": {
                    "side": side_schema,
                    "position": pos_schema,
                    "quat_wxyz": quat_schema,
                    "preplace_height_m": {"type": "number", "default": 0.10},
                    "release_open_frac": {"type": "number", "default": 0.85},
                    "speed_scale": {"type": "number", "default": 0.80},
                },
            },
            access="mutate",
        ),
        lambda a, c: service.place(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="set_gripper",
            description="Open or close the left or right gripper via open_frac (0..1) or width_m.",
            input_schema={
                "type": "object",
                "required": ["side"],
                "properties": {
                    "side": side_schema,
                    "open_frac": {"type": "number"},
                    "width_m": {"type": "number"},
                    "duration_s": {"type": "number", "default": 0.45},
                },
            },
            access="mutate",
        ),
        lambda a, c: service.set_gripper(a, token=c.token),
    )
    reg.register(
        SkillSpec(
            name="go_ready",
            description="Move both OpenArm arms through the calibrated desk-safe homing trajectory to READY.",
            input_schema={
                "type": "object",
                "properties": {"speed_scale": {"type": "number", "default": 0.8}},
            },
            access="mutate",
        ),
        lambda a, c: service.go_ready(speed_scale=float(a.get("speed_scale", 0.8)), token=c.token),
    )
    reg.register(
        SkillSpec(
            name="go_park",
            description="Return both OpenArm arms through the calibrated reverse desk-safe trajectory to PARK.",
            input_schema={
                "type": "object",
                "properties": {"speed_scale": {"type": "number", "default": 0.8}},
            },
            access="mutate",
        ),
        lambda a, c: service.go_park(speed_scale=float(a.get("speed_scale", 0.8)), token=c.token),
    )
    reg.register(
        SkillSpec(
            name="get_obstacles",
            description="List dynamic collision obstacles in the OpenArm station.",
            access="read",
        ),
        lambda _a, _c: {"ok": True, "obstacles": service.checker.list_obstacles()},
    )
    reg.register(
        SkillSpec(
            name="manage_obstacles",
            description="Add, remove, list, or clear dynamic collision obstacles in the OpenArm station.",
            input_schema={
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {"type": "string", "enum": ["list", "add", "remove", "clear"]},
                    "obstacle": {"type": "object"},
                    "obstacle_id": {"type": "string"},
                },
            },
            access="mutate",
        ),
        service._handle_manage_obstacles,
    )
    reg.register(
        SkillSpec(
            name="get_station",
            description="Read physical station bounds (desk_top_z, safety_margin_m).",
            access="read",
        ),
        lambda _a, _c: service.get_station(),
    )
    reg.register(
        SkillSpec(
            name="set_station",
            description="Atomically update physical station bounds (e.g., desk_top_z, safety_margin_m).",
            input_schema={"type": "object", "properties": {"desk_top_z": {"type": "number"}}},
            access="mutate",
            mcp_name="robot_set_station",
        ),
        lambda a, _c: service.update_station(a) if a else service.get_station(),
    )
    reg.register(
        SkillSpec(
            name="calibration",
            description="Read hand-eye camera extrinsics and intrinsics.",
            access="read",
        ),
        lambda _a, _c: {"ok": True, "cameras": service.calibration.to_dict()},
    )
    reg.register(
        SkillSpec(
            name="stop",
            description="Immediately signal cancellation of any executing or preparing skill.",
            access="control",
        ),
        lambda a, _c: service.stop(str(a.get("reason", "stop_requested"))),
    )
    return reg


def openarm_http_routes() -> tuple[RouteBinding, ...]:
    """Return ergonomic OpenArm REST routes bound onto ``SkillRegistry``."""
    return (
        RouteBinding("GET", "/api/state", "get_state"),
        RouteBinding(
            "GET",
            "/api/scene",
            "observe_scene",
            arg_builder=lambda _b, qs: {
                "camera": qs.get("camera", ["agent"])[0],
                "include_image_b64": qs.get("include_image", ["0"])[0] in ("1", "true", "yes"),
            },
        ),
        RouteBinding("GET", "/api/obstacles", "get_obstacles"),
        RouteBinding("GET", "/api/calibration", "calibration"),
        RouteBinding("GET", "/api/station", "get_station"),
        RouteBinding("POST", "/api/plan/move_eef", "plan_move_eef"),
        RouteBinding("POST", "/api/skill/move_eef", "move_eef"),
        RouteBinding("POST", "/api/skill/move_bimanual_eef", "move_bimanual_eef"),
        RouteBinding("POST", "/api/skill/move_joints", "move_joints"),
        RouteBinding("POST", "/api/plan/grasp", "plan_grasp"),
        RouteBinding("POST", "/api/skill/grasp", "execute_grasp"),
        RouteBinding("POST", "/api/skill/perceive_grasp", "perceive_grasp"),
        RouteBinding("POST", "/api/skill/place", "place"),
        RouteBinding("POST", "/api/skill/gripper", "set_gripper"),
        RouteBinding("POST", "/api/skill/ready", "go_ready"),
        RouteBinding("POST", "/api/skill/park", "go_park"),
        RouteBinding("POST", "/api/skill/stop", "stop"),
        RouteBinding(
            "POST",
            "/api/obstacles",
            "manage_obstacles",
            arg_builder=lambda b, _q: {"action": "add", "obstacle": b},
        ),
        RouteBinding(
            "POST",
            "/api/obstacles/clear",
            "manage_obstacles",
            arg_builder=lambda _b, _q: {"action": "clear"},
        ),
        RouteBinding("POST", "/api/station", "set_station"),
    )
