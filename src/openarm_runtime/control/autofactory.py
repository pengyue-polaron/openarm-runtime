"""Unified OpenArm factory. Explicit simulation goals export synchronized episodes."""

import argparse
import fcntl
import json
import signal
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from ..collection.campaign import TASK, Ledger, Take, write_json
from ..collection.configuration import load_collection_config
from . import cup_layouts as plans
from .agent_api import Agent, UnsupportedPick, idle, positions
from .cup_scene import Scene, require
from .real2sim_runner import check_recording

BEAD_TASK = "Pour the beads from White into Yellow and set White upright at the next spot."
PROFILE = Path("configs/collection/real2sim_7cam.toml")


def scene_seed(ledger, yellow_hint=None):
    """A confirmed transfer can precede its first recording on a resumed run."""
    checkpoint = ledger.root / "transfer.json"
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved["attempt"] == len(ledger.rows) + 1:
            require(yellow_hint is None, "Cannot override a verified pending transfer")
            return saved["positions"], True
    seeds = ledger.rows[-1]["post"] if ledger.rows else [plans.INITIAL_WHITE, plans.INITIAL_YELLOW]
    if yellow_hint is not None:
        require(np.isfinite(yellow_hint).all() and yellow_hint[0] >= 260, "Invalid yellow seed")
        return [seeds[0], yellow_hint], False
    return seeds, False


def collect(agent, ledger, cfg, name, session, layouts, limit, goal, initial, transferred):
    white, yellow = initial
    for i in range(len(ledger.rows), limit):
        if agent.stop_requested or len(ledger.clean) >= goal:
            break
        out = session / f"attempt_{i + 1:02d}"
        out.mkdir()
        target, dest = np.array(layouts[i]["layout"][2:])
        retained = None
        if transferred:
            require(np.linalg.norm(yellow - target) < 10, "Pending transfer no longer matches")
            saved = json.loads((ledger.root / "transfer.json").read_text())
            (out / "transfer").symlink_to(Path(saved["out"]) / "transfer", target_is_directory=True)
            transferred = False
        else:
            ledger.status("smoke" if not i else "reposition", attempt=i + 1, target=target.tolist())
            try:
                white, yellow = agent.reposition_cup(
                    "right", "yellow", target, white=white, yellow=yellow, out=out / "transfer"
                )
            except UnsupportedPick as exc:
                agent.safe_setdown()
                # One additional layout at the last verified yellow position
                # is allowed only after a supported, pre-transport reset.
                if not ledger.rows or ledger.rows[-1].get("retained_yellow"):
                    raise
                white, yellow = positions(agent.observe_scene(white, yellow, save=out / "reset"))
                plans.pour_plan(white, yellow, dest)
                retained = str(exc)
                ledger.status("retain_yellow", reason=retained)
            write_json(
                ledger.root / "transfer.json",
                {"attempt": i + 1, "out": str(out), "positions": [white.tolist(), yellow.tolist()]},
            )
        ledger.status(
            "pour",
            attempt=i + 1,
            white=white.tolist(),
            yellow=yellow.tolist(),
            dest=dest.tolist(),
            j7=agent.extrema,
        )
        take = Take(agent.client, cfg, name)
        try:
            result = agent.pour_cup("left", white, yellow, dest, out=out, record=take.record)
            row = take.review(result)
        except Exception as exc:
            if take.path:
                ledger.append(
                    {
                        "attempt": i + 1,
                        "status": "incomplete",
                        "raw": str(take.path),
                        "reasons": [str(exc)],
                        "out": str(out),
                        "post": [white.tolist(), yellow.tolist()],
                    }
                )
            raise
        ledger.append(dict(attempt=i + 1, out=str(out), retained_yellow=retained, **row))
        ledger.status(
            row["status"], reasons=row["reasons"], peak=result["peak"], shift=result["shift_mm"]
        )
        white, yellow = np.array(row["post"])
    return white, yellow


def collect_reciprocal(agent, ledger, cfg, name, session, layouts, goal, initial, diameter):
    """Commit only complete cycles. An interrupted half-cycle cannot be resumed blindly."""
    white, yellow = initial
    pending = ledger.root / "pending_reset.json"
    require(not pending.exists(), "Unconfirmed bead inventory after interrupted cycle")
    for i, (dest, reset) in enumerate(layouts):
        if i < len(ledger.rows):
            continue
        if agent.stop_requested or len(ledger.clean) >= goal:
            break
        out = session / f"attempt_{i + 1:02d}"
        out.mkdir()
        take = Take(agent.client, cfg, name, task=BEAD_TASK)
        ledger.status("pour", attempt=i + 1)
        write_json(pending, {"attempt": i + 1, "out": str(out), "phase": "forward"})
        result = agent.pour_cup(
            "left", white, yellow, dest, out=out, record=take.record, bead_mm=diameter
        )
        row = take.review(result)
        write_json(pending, {"attempt": i + 1, "phase": "reset", "forward": row})
        require(not agent.stop_requested, "Stop requested before reset")
        white, yellow = np.array(row["post"])
        require(np.linalg.norm(white - dest) < 8 and row["shift_mm"] < 2, "Forward displacement")
        ledger.status("reset", attempt=i + 1)
        after, peak = agent.return_beads(white, yellow, reset, bead_mm=diameter, out=out / "reset")
        require(peak["clearance_mm"] >= 10, "Reset below live clearance floor")
        row.update(
            attempt=i + 1,
            out=str(out),
            forward_post=row["post"],
            post=after.tolist(),
            reset_peak=peak,
        )
        ledger.append(row)
        pending.unlink()
        ledger.status(row["status"], reasons=row["reasons"])
        white, yellow = after
    return white, yellow


def run(args, ledger, cfg):
    root = ledger.root
    limit = args.attempts
    spec = {"dataset": args.name, "goal": args.goal, "attempts": limit}
    if args.reciprocal:
        spec.update(reciprocal=True, bead_mm=args.bead_mm)
        require(not (root / "pending_reset.json").exists(), "Unconfirmed reciprocal reset")
    contract = root / "campaign.json"
    if contract.exists():
        previous = json.loads(contract.read_text())
        require(
            {**previous, "goal": args.goal} == spec and args.goal >= previous["goal"],
            "Campaign mismatch",
        )
        if previous != spec:
            write_json(contract, spec)
    else:
        require(
            not cfg.dataset_root_for(args.name).exists() and not ledger.rows, "Destination in use"
        )
        write_json(contract, spec)
    if len(ledger.clean) >= args.goal or len(ledger.rows) >= limit:
        return
    idle()
    if args.reciprocal:
        from . import reciprocal

        # Each half calls verify_half on the measured pickup and its actual
        # destination. Keep the height/friction sweep in simulate only.
        rows = list(reciprocal.layouts(26, limit))
    else:
        sweep = root / "sweep.json"
        if not sweep.exists():
            plans.sweep(sweep, args.reference, 26, limit, args.jobs)
        rows = json.loads(sweep.read_text())
        require(
            len(rows) >= limit
            and all(
                r["left"]["caught"] == 24
                and not r["left"]["rim_contacts"]
                and not r["right"]["errors"]
                and not r["left"]["errors"]
                for r in rows
            ),
            "Missing simulation",
        )
    plans.register_left(args.reference)
    check_recording(cfg, args.name)
    session = root / time.strftime("session_%Y%m%d_%H%M%S")
    session.mkdir()
    seed, transferred = campaign_seed(ledger, args)
    with Scene(cfg, args.reference) as scene:
        agent = Agent(scene, session)

        def interrupt(*_):
            agent.stop_requested = True

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, interrupt)
        white, yellow = positions(agent.observe_scene(*seed, save=session / "before"))
        ledger.status("launch", session=str(session), white=white.tolist(), yellow=yellow.tolist())
        try:
            agent.launch()
            if args.reciprocal:
                collect_reciprocal(
                    agent,
                    ledger,
                    cfg,
                    args.name,
                    session,
                    rows,
                    args.goal,
                    (white, yellow),
                    args.bead_mm,
                )
            else:
                white, yellow = collect(
                    agent,
                    ledger,
                    cfg,
                    args.name,
                    session,
                    rows,
                    limit,
                    args.goal,
                    (white, yellow),
                    transferred,
                )
        finally:
            if agent.policy and agent.policy.poll() is None:
                ledger.status("setdown_and_park", stage=agent.stage, loaded=agent.loaded)
                try:
                    agent.safe_setdown_and_park()
                except Exception as exc:
                    traceback.print_exc()
                    ledger.status(
                        "intervention", stage=agent.stage, loaded=agent.loaded, error=str(exc)
                    )
                    # Never disconnect a potentially loaded owner on a Python exception.
                    try:
                        agent.policy.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        ledger.status(
                            "intervention",
                            stage=agent.stage,
                            loaded=agent.loaded,
                            error=str(exc),
                            policy_pid=agent.policy.pid,
                            shutdown="timeout, owner left running",
                        )
                    raise
                write_json(
                    session / "shutdown.json",
                    {
                        "health": scene.health(),
                        "j7": agent.extrema,
                        "openings": agent.calibrated,
                        "telemetry": [
                            str(p)
                            for p in set(Path("logs/teleop").glob("teleop-*.jsonl"))
                            - agent.prior_logs
                        ],
                    },
                )
                hints, _ = campaign_seed(ledger, args)
                scene.observe_scene(*hints, save=session / "parked")
            if agent.service:
                agent.service.close()


def campaign_seed(ledger, args):
    if args.reciprocal:
        from .reciprocal import INITIAL

        return (ledger.rows[-1]["post"] if ledger.rows else INITIAL), False
    return scene_seed(ledger, args.yellow_hint)


def daemon(args):
    """Shared live lifecycle. Only the explicit campaign entry can launch."""
    from ..collection.campaign import Campaign
    from .factory_tasks import Mug, Pour, Tube

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_collection_config(PROFILE)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger = Ledger(root)
        contract = root / "campaign.json"
        spec = {"task": args.task, "dataset": args.name, "bead_mm": args.bead_mm}
        if contract.exists():
            require(json.loads(contract.read_text()) == spec, "Campaign mismatch")
        else:
            require(
                not ledger.rows and not cfg.dataset_root_for(args.name).exists(),
                "Destination in use",
            )
            write_json(contract, spec)
        driver_type = {"task1": Tube, "task2": Pour, "task3": Mug}[args.task]
        require(not (root / "pending_episode.json").exists(), "Unconfirmed physical reset")
        if args.action == "run" and (args.goal is None or len(ledger.clean) < args.goal):
            idle()
            check_recording(cfg, args.name)
            session = root / time.strftime("session_%Y%m%d_%H%M%S")
            session.mkdir()
            if args.task == "task2":
                plans.register_left(args.reference)
            with Scene(cfg, args.reference, cups=args.task != "task1") as scene:
                agent = Agent(scene, session)
                driver = driver_type(agent, args)
                policy_config = None
                if args.task == "task3":
                    import task3_live

                    task3_live.OUT = session
                    policy_config = task3_live.jaw_config(session)

                def interrupt(*_):
                    agent.stop_requested = True

                for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
                    signal.signal(sig, interrupt)
                try:
                    agent.launch(policy_config=policy_config)
                    if args.task == "task3":
                        require(
                            "[J8] right jaw PD limit" in agent.log.read_text(), "J8 limit inactive"
                        )
                        driver.trial.jaw.worker.start()
                    from .real2sim_runner import tube_session

                    with tube_session():
                        Campaign(ledger, cfg, args.name, driver).run(args.goal, args.attempts)
                    require(agent.policy.poll() is None, "Policy exited before verified shutdown")
                finally:
                    try:
                        if agent.policy and agent.policy.poll() is None:
                            agent.safe_setdown_and_park()
                            ledger.status("PARK OK", verified_8axis_disabled="ALL_OK")
                    except Exception as exc:
                        ledger.status(
                            "intervention", stage=agent.stage, loaded=agent.loaded, error=str(exc)
                        )
                        raise
                    finally:
                        if args.task == "task3":
                            driver.trial.jaw.done.set()
                            if driver.trial.jaw.worker.is_alive():
                                driver.trial.jaw.worker.join()
                        if agent.service and (not agent.policy or agent.policy.poll() is not None):
                            agent.service.close()
        if ledger.clean:
            ledger.export(cfg, args.name, task=driver_type.task)
        if args.goal and len(ledger.clean) < args.goal:
            ledger.status("shortfall", goal=args.goal)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["observe", "status", "simulate", "run", "export"])
    p.add_argument("--task", choices=("task1", "task2", "task3"), default="task2")
    p.add_argument(
        "--tube",
        choices=("red", "yellow", "both"),
        help="Task 1 defaults to alternating red and yellow across episodes.",
    )
    p.add_argument(
        "--campaign",
        action="store_true",
        help="Use the shared persistent live campaign or export its ledger",
    )
    p.add_argument("--seed", type=int)
    p.add_argument("--scan", type=Path, help="Saved five-view Task 3 RGB-D directory")
    p.add_argument("--root", type=Path)
    p.add_argument("--name")
    p.add_argument(
        "--reciprocal",
        action="store_true",
        help="Task 2 White to Yellow and back. Simulation exports both halves. Live collection records the forward pour.",
    )
    p.add_argument(
        "--bead-mm",
        type=int,
        choices=(11, 6, 18),
        help="24 x 11 mm, 30 x 6 mm or 8 x 18 mm. Default sweep tests 11 and 6 mm.",
    )
    p.add_argument("--reference", type=Path, default=plans.REFERENCE)
    p.add_argument(
        "--goal", type=int, help="Episode count. Omit for legacy Task 2 and Task 3 sweeps."
    )
    p.add_argument("--attempts", type=int)
    p.add_argument(
        "--yellow-hint",
        type=float,
        nargs=2,
        metavar=("X_MM", "Y_MM"),
        help="Five-view fit seed only, for a relocated yellow cup",
    )
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    if args.campaign:
        if args.action not in ("run", "export") or not args.root or not args.name:
            p.error("--campaign requires run/export, --root and --name")
        if args.seed is not None or args.yellow_hint or args.tube not in (None, "red"):
            p.error("Unsupported live campaign option")
        if (
            args.action == "run"
            and args.task != "task2"
            and (not args.scan or not args.scan.is_dir())
        ):
            p.error("A registered parked scan is required")
        if args.task == "task2" and (not args.reciprocal or not args.bead_mm):
            p.error("Supply --reciprocal and the actual --bead-mm")
        if args.task != "task2" and (args.reciprocal or args.bead_mm):
            p.error("Bead parameters require Task 2")
        if any(x is not None and x < 1 for x in (args.goal, args.attempts)):
            p.error("Expected positive goal and attempt count")
        return daemon(args)
    if args.bead_mm is not None and not args.reciprocal:
        p.error("--bead-mm requires --reciprocal")
    if args.tube and args.task != "task1":
        p.error("--tube requires task1")
    if args.seed is not None and args.action != "simulate":
        p.error("--seed requires simulate")
    if args.task == "task1" and args.action != "simulate":
        p.error("Task 1 Route A requires a commissioned live observer. Use simulate.")
    if args.action == "simulate" and (
        args.task == "task1"
        or (args.goal is not None and (args.task == "task3" or args.reciprocal))
    ):
        if (
            args.reciprocal != (args.task == "task2")
            or args.yellow_hint
            or args.attempts is not None
        ):
            p.error("Use --goal and select --reciprocal only for task2")
        if args.scan and args.task not in ("task1", "task3"):
            p.error("--scan requires task1 or task3")
        if (args.goal is not None and args.goal < 1) or args.jobs < 1:
            p.error("Expected positive goal and jobs")
        from .factory_sim import simulate

        try:
            result = simulate(args)
        except Exception as exc:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "offline": True,
                        "action": "simulate",
                        "task": args.task,
                        "reason": str(exc),
                    }
                )
            )
            raise SystemExit(1) from exc
        print(json.dumps(result))
        return
    if args.reciprocal:
        if args.task != "task2" or args.scan or args.yellow_hint:
            p.error("--reciprocal requires Task 2 without --scan or --yellow-hint")
        if args.jobs < 1:
            p.error("--jobs must be positive")
        if args.action == "simulate":
            from .reciprocal import benchmark, qualified

            if args.attempts is not None or (args.goal is not None and args.goal < 1):
                p.error("Use --goal for the positive number of reciprocal cycles")
            loads = (args.bead_mm,) if args.bead_mm else (11, 6)
            rows = benchmark(
                args.root or Path("outputs/task2_reciprocal_sim"), args.goal or 5, args.jobs, loads
            )
            if not all(map(qualified, rows)):
                raise SystemExit("Reciprocal benchmark failed. See sim_results.csv")
            return
        if args.action == "run" and args.bead_mm is None:
            p.error("Select the actual load with --bead-mm for reciprocal collection")
        args.root = args.root or Path.home() / "scans/task2_reciprocal"
        args.name = args.name or "task2_reciprocal_v1"
    else:
        args.name = args.name or "task2_dual_arm_random_v1"
    if args.task == "task3":
        if args.action not in ("simulate", "observe"):
            p.error("Task 3 is offline only. Use simulate or observe with a saved scan.")
        if args.action == "observe" and not args.scan:
            p.error("Task 3 observe requires --scan")
        if args.goal is not None and args.goal < 1:
            p.error("Expected a positive simulation goal")
        from .hang_factory import offline

        return offline(args)
    if args.scan:
        p.error("--scan requires --task task3")
    root = (args.root or Path.home() / "scans/task2_autofactory").resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.action == "status":
        print((root / "status.json").read_text())
        return
    contract = root / "campaign.json"
    prior = json.loads(contract.read_text()) if contract.exists() else {}
    if prior and prior.get("reciprocal", False) != args.reciprocal:
        p.error("Campaign mode mismatch")
    if args.goal is None:
        args.goal = prior.get("goal", 15)
    if args.attempts is None:
        args.attempts = prior.get("attempts", 25)
    if not 1 <= args.goal <= args.attempts:
        p.error("Require 1 <= goal <= attempts")
    cfg = load_collection_config(PROFILE)
    if args.action == "observe":
        ledger = Ledger(root)
        hints, _ = campaign_seed(ledger, args)
        with Scene(cfg, args.reference) as scene:
            print(json.dumps(scene.observe_scene(*hints)))
        return
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "simulate":
            plans.sweep(root / "sweep.json", args.reference, 26, args.attempts, args.jobs)
            return
        ledger = Ledger(root)
        try:
            if args.action == "run":
                run(args, ledger, cfg)
            idle()
            frames = ledger.export(cfg, args.name, task=BEAD_TASK if args.reciprocal else TASK)
            if len(ledger.clean) < args.goal:
                ledger.status(
                    "shortfall",
                    goal=args.goal,
                    frames=frames,
                    dataset=str(cfg.dataset_root_for(args.name)) if frames else None,
                )
        except Exception as exc:
            traceback.print_exc()
            ledger.status("stopped", error=str(exc))
            raise


if __name__ == "__main__":
    main()
