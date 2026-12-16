"""Build the campaign review locally. Run 'clips' where the raw recordings live."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

ROLES = ("agent_5", "agent_4", "agent_2", "wrist_left")
OUTPUT = "task2_autofactory_dual_arm_4view_2x.gif"


def grid(images):
    a, b, c, d = [cv2.resize(im, (400, 300), interpolation=cv2.INTER_AREA) for im in images]
    return np.vstack((np.hstack((a, b)), np.hstack((c, d))))


def read_rows(root):
    return [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]


def location(root, row):
    return root.joinpath(*Path(row["out"]).parts[-2:])


def highlights(rows):
    """Choose separated layouts in measured 4D space, keeping temporal order."""
    eligible = [r for r in rows if r["status"] == "clean" and not r.get("retained_yellow")]
    xy = np.array([r["white"] + r["yellow"] for r in eligible])
    chosen = [0]
    while len(chosen) < min(len(eligible), 3):
        dist = np.linalg.norm(xy[:, None, :] - xy[chosen], axis=2)
        chosen.append(int(dist.min(1).argmax()))
    return [eligible[i] for i in sorted(chosen)]


def pour_frames(raw):
    with (raw / "samples.jsonl").open() as samples, (raw / "frames.bin").open("rb") as video:
        for i, line in enumerate(samples):
            if i % 4:
                continue
            spans = json.loads(line)["images"]
            views = []
            for role in ROLES:
                start, size, *_ = spans["observation.images." + role]
                video.seek(start)
                views.append(
                    cv2.imdecode(np.frombuffer(video.read(size), np.uint8), cv2.IMREAD_COLOR)
                )
            yield grid(views)


def moves(row):
    cap = cv2.VideoCapture(str(Path(row["out"]) / "transfer/right.avi"))
    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 15) > 0.01:
        raise ValueError("Missing 15 Hz right preview")
    n = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        if not n % 2:
            yield image, "RIGHT   /   REPOSITION"
        n += 1
    cap.release()
    if n < 100:
        raise ValueError("Truncated preview")
    for image in pour_frames(Path(row["raw"])):
        yield image, "LEFT   /   DRY POUR"


def overlay(image, row, label):
    ink = (35, 27, 14)
    white = (249, 249, 249)
    accent = (60, 201, 254) if "RIGHT" in label else (206, 227, 90)
    for i, name in enumerate(ROLES):
        x, y = 400 * (i % 2), 300 * (i // 2)
        cv2.rectangle(image, (x, y), (x + 110, y + 23), ink, -1)
        cv2.putText(
            image, name, (x + 8, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.49, white, 1, cv2.LINE_AA
        )
    image[:, 399:401] = ink
    image[299:301] = ink
    cv2.rectangle(image, (0, 570), (799, 599), ink, -1)
    cv2.rectangle(image, (0, 570), (5, 599), accent, -1)
    cv2.putText(
        image, f"T{row['attempt']:02d}     {label}", (16, 590), 0, 0.54, accent, 1, cv2.LINE_AA
    )
    w, y = row["white"], row["yellow"]
    cv2.putText(
        image,
        f"W ({w[0]:.0f}, {w[1]:+.0f})    Y ({y[0]:.0f}, {y[1]:+.0f}) mm    |    2x",
        (405, 590),
        0,
        0.50,
        white,
        1,
        cv2.LINE_AA,
    )
    return image


def clips(root, rows):
    cv2.setNumThreads(1)
    for row in highlights(rows):
        name = root / f"clip_{row['attempt']:02d}.avi"
        writer = cv2.VideoWriter(str(name), cv2.VideoWriter_fourcc(*"MJPG"), 15, (800, 600))
        if not writer.isOpened():
            raise ValueError(name)
        try:
            for image, label in moves(row):
                writer.write(overlay(image, row, label))
        finally:
            writer.release()
        print(name, flush=True)


def showcase(root, rows):
    selected = highlights(rows)
    args = []
    for row in selected:
        args += ["-i", str(root / f"clip_{row['attempt']:02d}.avi")]
    streams = "".join(f"[{i}:v]" for i in range(len(selected)))
    filters = (
        f"{streams}concat=n={len(selected)}:v=1:a=0,split[a][b];"
        "[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            *args,
            "-filter_complex",
            filters,
            "-loop",
            "0",
            str(root / OUTPUT),
        ],
        check=True,
    )


def table(root, rows):
    data = []
    for r in rows:
        if "peak" not in r:
            continue
        path = location(root, r)
        sim = json.loads((path / "simulation.json").read_text())
        right = json.loads((path / "transfer/simulation.json").read_text())
        p = r["peak"]
        data.append(
            {
                "attempt": r["attempt"],
                "status": r["status"],
                "frames": r["frames"],
                "seconds": round(r["frames"] / 30, 3),
                "white_x": r["white"][0],
                "white_y": r["white"][1],
                "yellow_x": r["yellow"][0],
                "yellow_y": r["yellow"][1],
                "white_post_x": r["post"][0][0],
                "white_post_y": r["post"][0][1],
                "spacing_mm": np.linalg.norm(np.subtract(r["white"], r["yellow"])),
                "shift_mm": r["shift_mm"],
                "peak_deg": p["tilt_deg"],
                "peak_gap_mm": p["clearance_mm"],
                "sim_caught": sim["caught"],
                "sim_rim_contacts": sim["rim_contacts"],
                "sim_right_tilt_deg": right["max_tilt_deg"],
                "sim_carry_mm": right["carry_min_mm"],
                **{f"gap_{k}": v for k, v in r["health"].get("camera_sequence_gaps", {}).items()},
                "notes": " | ".join(r["reasons"]),
            }
        )
        im = grid([cv2.imread(str(path / f"peak_{k}.jpg")) for k in ROLES])
        overlay(im, r, f"PEAK   {p['tilt_deg']:.1f} deg   {p['clearance_mm']:.1f} mm")
        cv2.imwrite(str(path / "peak_clearance.jpg"), im)
    with (root / "cycles.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for item in data for k in item)))
        writer.writeheader()
        writer.writerows(data)


def coverage(root, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch

    clean = [r for r in rows if r["status"] == "clean"]
    fg = "#172c43"
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.6))
    fig.subplots_adjust(top=0.76, bottom=0.20, left=0.08, right=0.97, wspace=0.25)
    fig.text(
        0.075, 0.91, "Task 2    /    Dual-arm layout coverage", color=fg, fontsize=22, weight="bold"
    )
    fig.text(
        0.075,
        0.845,
        f"{len(clean)} clean pours   •   {len(rows) - len(clean)} excluded   •   Five-camera estimates before each pour",
        color="#45566c",
        fontsize=13,
    )
    for ax, key, title, fill, edge in zip(
        axes,
        ("white", "yellow"),
        ("White source   /   left arm", "Yellow target   /   right arm"),
        ("#e3f4fc", "#ffde6a"),
        ("#0b677d", "#93560d"),
        strict=True,
    ):
        ax.set_title(title, loc="left", color=edge, weight="bold", pad=12)
        ax.set_xlabel("Base X (mm)")
        ax.set_ylabel("Base Y (mm)")
        ax.grid(color="#dce5ed", lw=0.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_facecolor("#f7f9fb")
        ax.set_xlim((280, 425) if key == "white" else (315, 425))
        ax.set_ylim((80, 210) if key == "white" else (-90, 20))
        used = []
        for r in rows:
            if key not in r:
                continue
            x, y = r[key]
            ok = r["status"] == "clean"
            color = edge if ok else "#a3aab4"
            ax.scatter(x, y, c=color, s=20, zorder=3)
            point = ax.transData.transform((x, y))
            for radius in range(0, 68, 5):
                angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                opts = point + radius * np.stack((np.cos(angle), np.sin(angle)), axis=1)
                possible = [
                    p
                    for p in opts
                    if all(np.linalg.norm(p - u) > 24 for u in used)
                    and ax.bbox.padded(-12).contains(*p)
                ]
                if possible:
                    break
            pos = possible[0] if possible else point
            used.append(pos)
            text = ax.transData.inverted().transform(pos)
            ax.add_artist(
                ConnectionPatch(
                    (x, y), text, "data", "data", axesA=ax, axesB=ax, color=color, lw=1.1
                )
            )
            ax.text(
                *text,
                str(r["attempt"]),
                ha="center",
                va="center",
                fontsize=9,
                color=fg,
                weight="bold",
                bbox={
                    "boxstyle": "circle,pad=.36",
                    "fc": fill if ok else "#e5e7eb",
                    "ec": color,
                    "lw": 1.2,
                },
            )
    fig.text(
        0.08,
        0.06,
        "Match attempt numbers across panels. Gray marks show excluded takes. Leader lines point to the measured centers.",
        color="#45566c",
        fontsize=10,
    )
    fig.savefig(root / "layout_coverage.png", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("actions", nargs="+", choices=["table", "coverage", "clips", "showcase"])
    args = parser.parse_args()
    for action in args.actions:
        {"table": table, "coverage": coverage, "clips": clips, "showcase": showcase}[action](
            args.root, read_rows(args.root)
        )
