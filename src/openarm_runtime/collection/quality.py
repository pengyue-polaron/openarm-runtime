"""Offline OpenArm v3 quality metrics. All differences and lookaheads are episode-local."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from ..contracts import FEATURE_NAMES
from ..control.openarm_model import OpenArmKinematics

OPENARM_THRESHOLDS = ((0.5,) * 7 + (1.0,)) * 2
JOINTS = [i for i, name in enumerate(FEATURE_NAMES) if "_joint_" in name]


@dataclass(frozen=True)
class ActionStepViolation:
    frame_index: int
    joint_name: str
    previous: float
    current: float
    step_deg: float
    limit_deg: float

    def describe(self) -> str:
        return (
            f"frame {self.frame_index - 1}->{self.frame_index} {self.joint_name}: "
            f"{self.previous:.6f}->{self.current:.6f} deg "
            f"(step={self.step_deg:+.6f}, limit={self.limit_deg:.6f})"
        )


def find_joint_action_step_violation(
    samples: Iterable[Sequence[float]],
    *,
    action_names: Sequence[str] = FEATURE_NAMES,
    max_step_deg: float,
) -> ActionStepViolation | None:
    """Return the first strict joint limit exceedance within one episode, excluding grippers."""
    if not np.isfinite(max_step_deg) or max_step_deg <= 0:
        raise ValueError("max_step_deg must be positive and finite")
    joints = [
        i
        for i, name in enumerate(action_names)
        if name.startswith(("joint_", "left_joint_", "right_joint_"))
    ]
    if not joints:
        raise ValueError("action_names must include joint names")
    previous = None
    for frame, sample in enumerate(samples):
        current = np.asarray(sample, dtype=float)
        if current.shape != (len(action_names),) or not np.isfinite(current).all():
            raise ValueError(f"Invalid action sample at frame {frame}")
        if previous is not None:
            for i in joints:
                step = float(current[i] - previous[i])
                if abs(step) > max_step_deg:
                    return ActionStepViolation(
                        frame,
                        action_names[i],
                        float(previous[i]),
                        float(current[i]),
                        step,
                        max_step_deg,
                    )
        previous = current.copy()
    return None


def _bounds(episodes: np.ndarray) -> np.ndarray:
    if episodes.ndim != 1:
        raise ValueError("Expected one episode index per frame")
    changes = np.flatnonzero(episodes[1:] != episodes[:-1]) + 1
    return np.r_[0, changes, len(episodes)] if len(episodes) else np.array([0])


def compute_active_indices(
    actions: np.ndarray,
    episode_indices: np.ndarray,
    *,
    window_steps: int = 15,
    thresholds: float | tuple[float, ...] = OPENARM_THRESHOLDS,
) -> np.ndarray:
    """Independent preview of openpi's action-only gate, with stride and terminal retention off."""
    values = np.asarray(actions, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    bounds = _bounds(np.asarray(episode_indices))
    limits = np.asarray(thresholds, dtype=float)
    if values.ndim != 2 or len(values) != bounds[-1] or not np.isfinite(values).all():
        raise ValueError("Expected finite actions aligned with episode indices")
    if (
        limits.shape not in ((), (values.shape[1],))
        or not np.isfinite(limits).all()
        or np.any(limits <= 0)
    ):
        raise ValueError("Expected positive finite thresholds, scalar or one per dimension")
    if window_steps < 1:
        raise ValueError("window_steps must be positive")

    keep = np.zeros(len(values), dtype=bool)
    for start, stop in pairwise(bounds):
        episode = values[start:stop]
        active = keep[start:stop]
        for k in range(1, min(window_steps + 1, len(episode))):
            active[:-k] |= (np.abs(episode[k:] - episode[:-k]) >= limits).any(axis=1)
        if not active.any():
            active[0] = True
    return np.flatnonzero(keep).astype(np.int64, copy=False)


def _still_runs(still: np.ndarray) -> tuple[int, int, int, int]:
    """Leading, interior, trailing and longest interior interval counts. All-idle is leading."""
    starts, ends = np.flatnonzero(np.diff(np.r_[False, still, False])).reshape(-1, 2).T
    lengths = ends - starts
    mid = lengths[(starts > 0) & (ends < len(still))]
    leading = lengths[0] if len(starts) and starts[0] == 0 else 0
    trailing = lengths[-1] if len(ends) and ends[-1] == len(still) and starts[-1] else 0
    return int(leading), int(mid.sum()), int(trailing), int(mid.max(initial=0))


def smoothness_metrics(
    actions: np.ndarray,
    episode_indices: np.ndarray,
    *,
    fps: float,
    max_step_deg: float = 5.0,
    still_step_deg: float = 0.1,
) -> dict:
    """Pool absolute speeds and squared third differences over all 14 arm joints and valid times.

    Stillness is the share of within-episode transitions below still_step_deg on all 16 axes.
    Count a violating transition once even when several joints exceed the limit.
    """
    values = np.asarray(actions, dtype=float)
    bounds = _bounds(np.asarray(episode_indices))
    if values.shape != (bounds[-1], len(FEATURE_NAMES)) or not np.isfinite(values).all():
        raise ValueError("Expected one finite 16-D action per row")
    if not all(np.isfinite(x) and x > 0 for x in (fps, max_step_deg, still_step_deg)):
        raise ValueError("fps and step limits must be positive and finite")
    steps, jerks, violations = [], [], []
    leading = middle = trailing = longest = 0
    for start, stop in pairwise(bounds):
        episode = values[start:stop]
        delta = np.diff(episode, axis=0)
        joints = delta[:, JOINTS]
        steps.append(np.abs(joints))
        jerks.append(np.diff(joints, n=2, axis=0) * fps**3)
        bad = np.flatnonzero((steps[-1] > max_step_deg).any(axis=1))
        if len(bad):
            first = find_joint_action_step_violation(episode, max_step_deg=max_step_deg)
            violations.append(
                {
                    "episode_index": int(episode_indices[start]),
                    "frames": (bad + 1).tolist(),
                    "first": asdict(first),
                }
            )
        head, mid, tail, pause = _still_runs((np.abs(delta) < still_step_deg).all(axis=1))
        leading += head
        middle += mid
        trailing += tail
        longest = max(longest, pause)
    speeds = np.concatenate(steps) if steps else np.empty((0, len(JOINTS)))
    jerk = np.concatenate(jerks) if jerks else np.empty((0, len(JOINTS)))
    intervals = max(1, len(speeds))
    return {
        "max_step_deg": float(speeds.max(initial=0)),
        "p95_speed_deg_s": float(np.percentile(speeds, 95) * fps) if speeds.size else 0.0,
        "rms_jerk_deg_s3": float(np.sqrt(np.mean(jerk**2))) if jerk.size else 0.0,
        "step_limit_deg": max_step_deg,
        "violation_frames": sum(len(item["frames"]) for item in violations),
        "violations": violations,
        "still_step_deg": still_step_deg,
        "leading_still_pct": 100 * leading / intervals,
        "mid_still_pct": 100 * middle / intervals,
        "trailing_still_pct": 100 * trailing / intervals,
        "longest_mid_pause_steps": longest,
        "longest_mid_pause_s": longest / fps,
    }


def _events(closure: np.ndarray, excursion_deg: float) -> dict[str, int]:
    """Estimate a first grasp and subsequent release from relative gripper travel."""
    events = {"start": 0}
    closing = np.flatnonzero(closure - np.minimum.accumulate(closure) >= excursion_deg)
    if len(closing):
        grasp = int(closing[0])
        events["grasp"] = grasp
        after = closure[grasp:]
        opening = np.flatnonzero(np.maximum.accumulate(after) - after >= excursion_deg)
        if len(opening):
            events["release"] = grasp + int(opening[0])
    return events


def spatial_diversity(
    states: np.ndarray, episode_indices: np.ndarray, *, gripper_excursion_deg: float = 10.0
) -> dict:
    """V10 URDF TCPs from measured joints. Missing gripper events contribute no points."""
    states = np.asarray(states, dtype=float)
    bounds = _bounds(np.asarray(episode_indices))
    if states.shape != (bounds[-1], len(FEATURE_NAMES)) or not np.isfinite(states).all():
        raise ValueError("Expected one finite 16-D state per row")
    if not np.isfinite(gripper_excursion_deg) or gripper_excursion_deg <= 0:
        raise ValueError("gripper_excursion_deg must be positive and finite")
    kin = OpenArmKinematics(prefer_mink=False)
    result = {}
    for side, offset in (("left", 0), ("right", 8)):
        closed, opened = kin.gripper_map_rad[side]
        positions = {"start": [], "grasp": [], "release": []}
        for start, stop in pairwise(bounds):
            arm = states[start:stop, offset : offset + 8]
            closure = arm[:, 7] * np.sign(closed - opened)
            for event, idx in _events(closure, gripper_excursion_deg).items():
                pose = kin.forward_kinematics(side, np.deg2rad(arm[idx, :7]))
                positions[event].append(pose.position * 1000)
        result[side] = {
            event: {
                "count": len(points),
                "span_mm": np.ptp(points, axis=0).tolist() if points else None,
                "std_mm": np.std(points, axis=0).tolist() if points else None,
            }
            for event, points in positions.items()
        }
    return result


def audit_dataset(
    root: Path,
    *,
    windows: Sequence[int] = (15, 30),
    thresholds: float | tuple[float, ...] = OPENARM_THRESHOLDS,
    max_step_deg: float = 5.0,
    still_step_deg: float = 0.1,
    gripper_excursion_deg: float = 10.0,
) -> tuple[dict, dict[int, np.ndarray]]:
    """Read only numeric Parquet columns, verifying global row identity before exporting indices."""
    import pyarrow.dataset as ds

    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError(f"{root}: expected LeRobot v3.0")
    for key in ("action", "observation.state"):
        if tuple(info["features"][key]["names"]) != FEATURE_NAMES:
            raise ValueError(f"{root}: unexpected {key} order")
    table = (
        ds.dataset(root / "data", format="parquet")
        .to_table(columns=["index", "frame_index", "episode_index", "action", "observation.state"])
        .sort_by("index")
    )
    rows = np.arange(len(table))
    if (
        not len(rows)
        or len(rows) != info["total_frames"]
        or not np.array_equal(table["index"].to_numpy(), rows)
    ):
        raise ValueError(f"{root}: missing or inconsistent global indices")
    episodes = table["episode_index"].to_numpy()
    bounds = _bounds(episodes)
    starts = bounds[:-1]
    if not np.array_equal(episodes[starts], np.arange(info["total_episodes"])):
        raise ValueError(f"{root}: inconsistent episode indices")
    if not np.array_equal(
        table["frame_index"].to_numpy(), rows - np.repeat(starts, np.diff(bounds))
    ):
        raise ValueError(f"{root}: inconsistent frame indices")
    actions = np.asarray(table["action"].to_pylist(), dtype=float)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=float)
    report = {
        "dataset": root.name,
        "fps": info["fps"],
        "total_frames": len(rows),
        "total_episodes": len(starts),
        "smoothness": smoothness_metrics(
            actions,
            episodes,
            fps=info["fps"],
            max_step_deg=max_step_deg,
            still_step_deg=still_step_deg,
        ),
        "gripper_excursion_deg": gripper_excursion_deg,
        "diversity": spatial_diversity(
            states, episodes, gripper_excursion_deg=gripper_excursion_deg
        ),
        "thresholds_deg": thresholds,
        "idle_preview": {},
    }
    selections = {}
    for window in windows:
        indices = compute_active_indices(
            actions, episodes, window_steps=window, thresholds=thresholds
        )
        selections[window] = indices
        skipped = len(rows) - len(indices)
        report["idle_preview"][str(window)] = {
            "kept_frames": len(indices),
            "skipped_frames": skipped,
            "skipped_pct": 100 * skipped / len(rows),
        }
    return report, selections
