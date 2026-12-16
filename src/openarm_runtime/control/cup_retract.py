"""Recovery from an interrupted right lift with both cups verified on the desk."""

import json
import os
import select
import signal
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline

from . import dry_pour as dp
from .agent_api import Agent, SkillClient, build_skill_service, positions
from .cup_scene import Scene, require
from .cup_transfer import PITCH, YAW, check_joints, pads, tabletop


def retract_path(left, right, opening, white, yellow):
    fk = dp.KIN.forward_kinematics("right", right + dp.BIAS)
    center = (
        fk.position * 1000
        + dp.BASE
        + fk.rotation @ dp.TOOL
        - dp.rot(YAW)[:, 0] * dp.OFFSET
        - [0, 0, 248]
    )
    require(np.linalg.norm(center[:2] - yellow) < 8 and 95 < center[2] < 115, "Not over desk cup")
    require(
        np.max(abs(left - dp.KIN.ready_rad["left"])) < 0.02 and 0.43 < opening < 0.52,
        "Unexpected hold",
    )
    samples = []

    def add(a, b, secs, initial=1.0, final=1.0):
        u, du = dp.progress(np.linspace(0, 1, round(dp.HZ * secs) + 1))
        path = CubicSpline(np.linspace(0, 1, len(b) + 1), [a, *b])
        for q, dq, g in zip(
            path(u), path(u, 1) * du[:, None] / secs, initial + u * (final - initial), strict=True
        ):
            samples.append(
                dp.TrajectorySample(len(samples) / dp.HZ, left, np.zeros(7), q, dq, 0.5, g)
            )

    add(right, [right], 0.8, opening, 1.0)
    upper = np.r_[center[:2], 172.0]
    back = upper - np.r_[dp.rot(YAW)[:2, 0] * 78, 0]
    for start, end in [(center, upper), (upper, back)]:
        add(
            samples[-1].q_right,
            [dp.joint([*p, YAW, 0, 0], pitch=PITCH) for p in np.linspace(start, end, 31)[1:]],
            1.0,
        )
    add(samples[-1].q_right, [dp.READY], 2.2)
    path = check_joints(samples)
    t = tabletop(
        {"source": dp.Pose(*(white * 0.001)), "target": dp.Pose(*(yellow * 0.001))},
        refined=True,
        visual=dp.calibrated,
    )
    t.set_bimanual_state(left, right + dp.BIAS, 0.5, 0.75)
    t.command_side("right", right + dp.BIAS, opening)
    mj.mj_step(t.model, t.data, nstep=350)
    print("Settled", t.data.body("target").xpos, t.data.body("target").xmat[8])
    m, d = t.model, t.data
    finger = pads(m, "right")
    checker = dp.SceneCollisionChecker(dp.KIN)
    names = [m.geom(i).name or m.body(m.geom_bodyid[i]).name for i in range(m.ngeom)]
    max_shift = 0.0
    for i, s in enumerate(samples):
        require(not checker.check_state(left, s.q_right).collision, "Arm collision")
        t.command_side("right", s.q_right + dp.BIAS, s.gripper_right, dq_rad_s=s.dq_right)
        for _ in range((i + 1) * 1000 // dp.HZ - i * 1000 // dp.HZ):
            mj.mj_step(m, d)
            for a, b in d.contact.geom:
                pair = {names[a], names[b]}
                require(
                    pair in ({"desk_top", "target"}, {"desk_top", "source"})
                    or (i < 120 and "target" in pair and (a in finger or b in finger)),
                    f"Collision {i} {pair}",
                )
            max_shift = max(max_shift, np.linalg.norm(d.body("target").xpos[:2] * 1000 - yellow))
            require(
                d.body("target").xmat[8] > np.cos(np.radians(5)) and max_shift < 2,
                f"Cup moved {i} {max_shift} {d.body('target').xmat[8]}",
            )
    print("Verified open lift retreat", center, max_shift, flush=True)
    return path


class AttachedPolicy:
    def __init__(self, pid):
        self.fd = os.pidfd_open(pid)

    def poll(self):
        return 0 if select.select([self.fd], [], [], 0)[0] else None

    def wait(self):
        select.select([self.fd], [], [])


def attach(agent, pid, left, right, opening):
    """Move VL1S reception to a passive listener before transferring the idle streamer."""
    proc = Path("/proc") / str(pid)
    old = os.pidfd_open(pid)
    require(
        b"scripts/openarm_autofactory.py" in (proc / "cmdline").read_bytes().split(b"\0"),
        "Wrong client",
    )
    import subprocess

    (child,) = map(int, subprocess.check_output(["pgrep", "-P", str(pid)]).split())
    require(
        (Path("/proc") / str(child) / "comm").read_text().strip() == "just", "Wrong policy parent"
    )
    agent.policy = AttachedPolicy(child)
    feedback = Path("/run/openarm/teleop-state.sock")
    staged = feedback.with_name(f"retract-{os.getpid()}.sock")
    rollback = staged.with_suffix(".prior")
    agent.service = build_skill_service("real", vl1s_socket=staged)
    agent.client = SkillClient(agent.service)
    backend = agent.service.backend
    require(
        staged.is_socket() and not backend._hold_active and backend.policy_socket.is_socket(),
        "Listener",
    )
    os.link(feedback, rollback)
    os.replace(staged, feedback)
    stopped = False
    try:
        deadline = time.monotonic() + 0.12
        while not backend.get_state().live and time.monotonic() < deadline:
            time.sleep(0.001)
        st = backend.get_state()
        require(
            st.live
            and np.max(abs(st.q_left - left)) < 0.004
            and np.max(abs(st.q_right - right)) < 0.004
            and abs(st.gripper_right - opening) < 0.006
            and abs(st.gripper_left - 0.5) < 0.03,
            "Hold changed",
        )
        # Quiesce only the waiting Python process. Its motor-owning child keeps running.
        signal.pidfd_send_signal(old, signal.SIGSTOP)
        stopped = True
        deadline = time.monotonic() + 0.025
        while "State:\tT" not in (proc / "status").read_text():
            require(time.monotonic() < deadline, "Client handoff")
        with backend._lock:
            backend._hold_ql, backend._hold_qr = left.copy(), right.copy()
            backend._hold_gl, backend._hold_gr = 0.5, opening
            backend._hold_active = True
    except BaseException:
        os.replace(rollback, feedback)
        if stopped:
            signal.pidfd_send_signal(old, signal.SIGCONT)
        raise
    backend._bound_vl1s_path = feedback
    rollback.unlink()
    # Former receiver is now stale and cannot send. It reaps the policy at exit.
    time.sleep(0.65)
    signal.pidfd_send_signal(old, signal.SIGCONT)
    backend.held_state()


def recover(root, pid):
    from .autofactory import PROFILE, load_collection_config, plans

    status = json.loads((root.parent / "status.json").read_text())
    require(
        status["phase"] == "intervention" and status["stage"] == "moving", "No pending recovery"
    )
    log = (root / "policy.log").read_text()
    require(
        "[LIVE]" in log and not any(x in log for x in ("[HOLD]", "FAULT", "[PARK]")),
        "Policy unavailable",
    )
    last = json.loads(Path("logs/teleop/latest.jsonl").read_text().splitlines()[-1])
    left, right = [np.radians(last[k + "_follower"]) for k in ("left", "right")]
    opening = dp.KIN.j8_rad_to_gripper_open_frac("right", np.radians(last["right_gripper"][1]))
    before = json.loads((root / "before/scene.json").read_text())
    with Scene(load_collection_config(PROFILE), plans.REFERENCE) as scene:
        require(before["hardware"] == scene.health(), "Hardware changed")
        white, yellow = positions(scene.observe_scene(*positions(before)))
        path = retract_path(left, right, opening, white, yellow)
        require(
            np.max(abs(positions(scene.observe_scene(white, yellow)) - [white, yellow])) < 1,
            "Scene changed",
        )
        agent = Agent(scene, root)
        attach(agent, pid, left, right, opening)
        try:
            agent.dispatch(check_joints(path.samples[:121]), "open", "right")
            require(agent.feedback()["right"]["gripper_open_frac"] > 0.9, "Not open")
            from dataclasses import replace

            agent.dispatch(
                check_joints([replace(s, t_s=i / dp.HZ) for i, s in enumerate(path.samples[120:])]),
                "ready",
                "right",
            )
            agent.safe_setdown_and_park()
            scene.observe_scene(white, yellow, save=root / "parked")
        finally:
            if agent.policy.poll() is None:
                agent.policy.wait()
            agent.service.close()


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument("client", type=int)
    args = p.parse_args()
    recover(args.session, args.client)
