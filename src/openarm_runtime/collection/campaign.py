"""Strict camera admission, durable attempt ledger and incremental v3 publication."""

import json
import os
from contextlib import contextmanager
from pathlib import Path

from .autonomous import record_episode

TASK = "Pick the white cup, dry pour into the yellow cup and set the white cup upright at the next spot."


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as stream:
        json.dump(obj, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def audit(path, roles):
    manifest = json.loads((path / "episode.json").read_text())
    health = manifest["episode_health"]
    if (
        manifest["status"] != "finalized"
        or manifest["disposition"] != "save"
        or manifest["automatic_export"]
        or manifest["fps"] != 30
        or not manifest["sampled_frames"]
        or tuple(manifest["camera_roles"]) != tuple(roles)
        or len(set(roles)) != 7
        or manifest["bag_id"] != path.name
    ):
        raise ValueError("Recording contract")
    issues = []
    previous = None
    count = 0
    expected = {"observation.images." + r for r in roles}
    end = 0
    with (path / "samples.jsonl").open() as f:
        for count, line in enumerate(f, 1):
            frame = json.loads(line)
            seq = frame["timing"]["camera_sequence"]
            if set(seq) != set(roles) or set(frame["images"]) != expected:
                raise ValueError(f"Missing camera at {count - 1}")
            for offset, length, h, w in sorted(frame["images"].values()):
                if offset != end or length <= 0 or (h, w) != (480, 640):
                    raise ValueError(f"Image span at {count - 1}")
                end += length
            if previous:
                for role in roles:
                    if seq[role] != previous[role] + 1:
                        issues.append(f"{role} frame {count - 1}: {previous[role]} -> {seq[role]}")
            previous = seq
    if count != manifest["sampled_frames"] or (path / "frames.bin").stat().st_size != end:
        raise ValueError("Frame count or payload length")
    gaps = health["camera_sequence_gaps"]
    if set(gaps) != set(roles) or any(gaps.values()):
        issues.append(f"sequence gaps {gaps}")
    for metric, limit in [
        ("max_robot_camera_skew_ns", 50_000_000),
        ("max_state_action_skew_ns", 50_000_000),
        ("max_camera_age_ns", 250_000_000),
    ]:
        if not 0 <= health[metric] < limit:
            issues.append(f"{metric}={health[metric]}")
    return count, health, issues


class Take:
    def __init__(self, client, cfg, name, *, task=TASK):
        self.args = client, cfg, name, task
        self.path = None
        self.issues = []

    @contextmanager
    def record(self):
        finished = False
        try:
            with record_episode(*self.args, defer_export=True) as path:
                self.path = path
                yield
                finished = True
        except Exception as exc:
            if not finished:
                raise
            self.issues.append(f"recorder: {exc}")

    def review(self, result):
        p = result["peak"]
        if (
            not 106 <= p["tilt_deg"] <= 115
            or not 18 <= p["clearance_mm"] <= 32
            or len(p["edge_px"]) < 3
            or sorted(p["edge_px"])[2] > 2
        ):
            self.issues.append(f"peak fit {p}")
        if result["shift_mm"] >= 2:
            self.issues.append(f"yellow shift {result['shift_mm']} mm")
        return self.admit(result)

    def admit(self, result):
        count, health = 0, {}
        if self.path is None:
            raise ValueError("Missing raw recording")
        if not self.issues:
            try:
                count, health, issues = audit(self.path, self.args[1].record_camera_roles)
                self.issues.extend(issues)
            except (KeyError, ValueError, OSError) as exc:
                self.issues.append(f"invalid raw: {exc}")
        if self.issues:
            target = self.path.parents[2] / "quarantine" / self.path.parent.name / self.path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            self.path.rename(target)
            self.path = target
        return dict(
            **result,
            frames=count,
            health=health,
            raw=str(self.path),
            reasons=self.issues,
            status="quarantine" if self.issues else "clean",
        )


class Ledger:
    def __init__(self, root):
        self.root = root
        self.path = root / "manifest.jsonl"
        self.rows = (
            [json.loads(line) for line in self.path.read_text().splitlines()]
            if self.path.exists()
            else []
        )

    @property
    def clean(self):
        return [r for r in self.rows if r["status"] == "clean"]

    def append(self, row):
        with self.path.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.rows.append(row)

    def status(self, phase, **info):
        obj = dict(phase=phase, attempts=len(self.rows), clean=len(self.clean), **info)
        write_json(self.root / "status.json", obj)
        print(json.dumps(obj), flush=True)

    def export(self, cfg, name, *, task=TASK):
        from .integrity import validate_v3_payloads
        from .raw_export import export_raw_recording

        root = cfg.dataset_root_for(name)
        frames = 0
        for i, row in enumerate(self.clean, 1):
            self.status("export", episode=i)
            path = Path(row["raw"])
            count, _, issues = audit(path, cfg.record_camera_roles)
            if issues or count != row["frames"] or path.parent.name != name:
                raise ValueError(f"Raw changed {path}: {issues}")
            result = export_raw_recording(path, config=cfg)
            if result.root != root or result.stored_frames != count:
                raise ValueError("Unexpected export")
            frames += count
            info = json.loads((root / "meta/info.json").read_text())
            if info["codebase_version"] != "v3.0" or not all(
                "observation.images." + k in info["features"] for k in cfg.record_camera_roles
            ):
                raise ValueError("Dataset schema")
        if frames:
            validate_v3_payloads(
                root,
                info=info,
                total_episodes=len(self.clean),
                total_frames=frames,
                expected_task=task,
            )
            self.status("verified", dataset=str(root), frames=frames)
        return frames


class Resample(ValueError):
    """Only a planning failure before any dispatch may select another layout."""


class Campaign:
    """One in-flight attempt. Never resume through an uncertain physical boundary."""

    def __init__(self, ledger, cfg, name, driver):
        self.ledger, self.cfg, self.name, self.driver = ledger, cfg, name, driver
        self.pending = ledger.root / "pending_episode.json"

    def run(self, goal=None, attempts=None):
        ledger, d = self.ledger, self.driver
        if self.pending.exists():
            raise RuntimeError("Unconfirmed physical reset")
        while not d.agent.stop_requested and (goal is None or len(ledger.clean) < goal):
            n = len(ledger.rows) + 1
            if attempts is not None and n > attempts:
                break

            def stage(phase, n=n):
                ledger.status(phase, attempt=n)
                if phase in ("PICK", "EXECUTE", "VALIDATE", "RESET", "RELOCALIZE"):
                    write_json(self.pending, {"attempt": n, "phase": phase, "task": d.task})

            stage("OBSERVE")
            d.observe(n)
            for proposal in range(d.proposals):
                stage("SAMPLE_LAYOUT")
                try:
                    d.sample(proposal)
                    stage("PLAN")
                    d.plan()
                    stage("VERIFY")
                    d.verify()
                    break
                except Resample as error:
                    ledger.status("rejected", reason=str(error))
            else:
                raise Resample("No verified layout")
            if d.agent.stop_requested:
                break
            d.agent.ready()
            take = Take(d.agent.client, self.cfg, self.name, task=d.task)
            stage("PICK")
            d.pick()
            stage("EXECUTE")
            result = d.execute(take)
            stage("VALIDATE")
            d.validate(result)
            stage("RESET")
            d.reset()
            stage("RELOCALIZE")
            post = d.relocalize()
            d.agent.ready()
            row = take.admit(dict(attempt=n, post=post, **result))
            ledger.append(row)
            self.pending.unlink()
            ledger.status("NEXT_EPISODE", outcome=row["status"])
