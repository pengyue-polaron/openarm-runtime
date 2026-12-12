#!/usr/bin/env python3
"""Preview a grasp on a running OpenArm skill server without commanding motion."""

from __future__ import annotations

import argparse
import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skill-url", default="http://127.0.0.1:8780")
    ap.add_argument("--side", default="auto", choices=("auto", "left", "right"))
    ap.add_argument("--bbox", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    args = ap.parse_args()

    def invoke(skill: str, **arguments: object) -> dict:
        request = Request(
            f"{args.skill_url.rstrip('/')}/api/skills/invoke",
            data=json.dumps({"skill": skill, "arguments": arguments}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except HTTPError as exc:
            raise SystemExit(f"{skill} failed: {exc.read().decode()}") from exc

    scene = invoke("observe_scene", for_grasp=True)
    plan = invoke(
        "plan_grasp",
        frame_id=scene["frame_id"],
        bbox_xyxy=args.bbox or [0, 0, scene["width"], scene["height"]],
        side=args.side,
    )
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
