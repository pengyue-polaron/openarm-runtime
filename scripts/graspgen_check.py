#!/usr/bin/env python3
"""Read-only end-to-end check: live agent-only D455 RGB-D -> 4090 GraspGen-X -> Sim IK/collision plan."""
from __future__ import annotations

import argparse
from pathlib import Path

from vlai_l1_runtime.control.skill_server import build_skill_service


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", default="auto", choices=("auto", "left", "right"))
    ap.add_argument("--url", default="http://127.0.0.1:8816")
    ap.add_argument("--serial", default="251643060089")
    ap.add_argument("--debug-image", default="/tmp/graspgenx_debug.png")
    args = ap.parse_args()

    svc = build_skill_service("sim")
    svc.go_ready()
    res = svc.perceive_and_grasp(
        {
            "side": args.side,
            "serial": args.serial,
            "graspgen_url": args.url,
            "execute": False,
            "debug_image_path": args.debug_image,
        }
    )
    inf = res.get("inference", {})
    plan = res.get("plan") or {}
    model = inf.get("model")
    gripper = inf.get("gripper")
    pts = inf.get("object_points")
    n_raw = inf.get("num_raw")
    n_free = inf.get("num_collision_free")
    infer_ms = inf.get("infer_ms")
    print(f"[GRASPGEN-X] model={model} gripper={gripper} pts={pts} raw={n_raw} free={n_free} infer_ms={infer_ms}")
    ok = res.get("ok")
    side = res.get("selected_side")
    feas = plan.get("feasible_count")
    ev = plan.get("evaluated_count")
    score = plan.get("selected_score")
    reason = plan.get("reason") or res.get("reason")
    print(f"[SIM IK PLAN] ok={ok} side={side} feasible={feas}/{ev} score={score} reason={reason}")
    if Path(args.debug_image).exists():
        print(f"[DEBUG OVERLAY] saved -> {args.debug_image}")


if __name__ == "__main__":
    main()
