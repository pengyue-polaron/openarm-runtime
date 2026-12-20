"""Audit canonical OpenArm LeRobot v3 exports from Parquet, without opening video or hardware."""

import argparse
import json
from pathlib import Path

from openarm_runtime.collection.quality import OPENARM_THRESHOLDS, audit_dataset


def print_tables(reports, windows):
    for i, report in enumerate(reports, 1):
        print(f"{i:2}  {report['dataset']}  ({report['fps']} Hz)")
    print("\nID  Eps  Frames  Max°  P95°/s  RMS jerk°/s³  Jumps  Still % lead/mid/tail  Max mid s")
    for i, report in enumerate(reports, 1):
        s = report["smoothness"]
        print(
            f"{i:2} {report['total_episodes']:4} {report['total_frames']:7} "
            f"{s['max_step_deg']:5.2f} {s['p95_speed_deg_s']:7.2f} {s['rms_jerk_deg_s3']:13.1f} "
            f"{s['violation_frames']:6}    {s['leading_still_pct']:5.2f}/{s['mid_still_pct']:5.2f}/"
            f"{s['trailing_still_pct']:5.2f}  {s['longest_mid_pause_s']:10.2f}"
        )
    print("\nTCP XYZ in mm, span / population std (episode count). Missing events shown as -")
    for i, report in enumerate(reports, 1):
        for side, events in report["diversity"].items():
            fields = []
            for event, stats in events.items():
                xyz = (
                    " / ".join(
                        ",".join(f"{x:.1f}" for x in stats[key]) for key in ("span_mm", "std_mm")
                    )
                    if stats["count"]
                    else "-"
                )
                fields.append(f"{event} ({stats['count']}) {xyz}")
            print(f"{i:2} {side:5}  " + "   ".join(fields))
    print("\nID  Starts" + "".join(f"   W={w} kept/skipped (%)" for w in windows))
    for i, report in [*enumerate(reports, 1), ("Σ", None)]:
        group = reports if report is None else [report]
        total = sum(r["total_frames"] for r in group)
        fields = []
        for w in windows:
            kept = sum(r["idle_preview"][str(w)]["kept_frames"] for r in group)
            fields.append(f"{kept:6}/{total - kept:<6} ({100 * (total - kept) / total:5.2f}%)")
        print(f"{i!s:>2} {total:7}  " + "  ".join(fields))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="+")
    parser.add_argument("--window-steps", type=int, nargs="+", default=[15, 30])
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=OPENARM_THRESHOLDS,
        help="Idle excursion in deg, scalar or 16 values in canonical order",
    )
    parser.add_argument("--max-step-deg", type=float, default=5.0)
    parser.add_argument("--still-step-deg", type=float, default=0.1)
    parser.add_argument("--gripper-excursion-deg", type=float, default=10.0)
    parser.add_argument("--json", type=Path, help="Write a full JSON report to this file")
    parser.add_argument(
        "--indices-dir", type=Path, help="Write <dir>/<dataset>/w<steps>/active_indices.json"
    )
    args = parser.parse_args(argv)
    if args.indices_dir and len({p.name for p in args.datasets}) != len(args.datasets):
        parser.error("Use unique dataset names when writing indices")
    thresholds = args.thresholds[0] if len(args.thresholds) == 1 else tuple(args.thresholds)
    reports = []
    for root in args.datasets:
        report, selections = audit_dataset(
            root,
            windows=args.window_steps,
            thresholds=thresholds,
            max_step_deg=args.max_step_deg,
            still_step_deg=args.still_step_deg,
            gripper_excursion_deg=args.gripper_excursion_deg,
        )
        reports.append(report)
        if args.indices_dir:
            for window, indices in selections.items():
                write_json(
                    args.indices_dir / root.name / f"w{window}" / "active_indices.json",
                    {
                        "dataset": root.name,
                        "total_frames": report["total_frames"],
                        "window_steps": window,
                        "thresholds_deg": thresholds,
                        "active_indices": indices.tolist(),
                    },
                )
    if args.json:
        write_json(args.json, reports)
    print(
        f"Joint jumps > {args.max_step_deg:g}°/step, still < {args.still_step_deg:g}°/step "
        f"on every axis, grasp/release estimated from {args.gripper_excursion_deg:g}° of gripper travel"
    )
    print_tables(reports, args.window_steps)


if __name__ == "__main__":
    main()
