"""Deploy/start or reuse pouring prediction, tunnel and replay warmup; no motor access."""

import shlex
import subprocess
import sys

from setup_unified import ROOT, SSH

REMOTE = "/data/research/pengyue/vlai-pour-inference-20261112"
SERVICE = "vlai-pour-unified-live.service"
TUNNEL = "vlai-pour-unified-tunnel"


def main():
    state = subprocess.run(
        [*SSH, f"systemctl --user is-active {SERVICE}"], capture_output=True, text=True
    )
    if state.returncode:
        if state.returncode not in (3, 4):
            raise RuntimeError(f"cannot inspect pouring service: {state.stderr.strip()}")
        subprocess.run([*SSH, f"mkdir -p {REMOTE}/bin {REMOTE}/tmp {REMOTE}/cache"], check=True)
        for local, remote_name in (
            (ROOT / "scripts/inference/serve_native.py", "serve_native.py"),
            (ROOT / "scripts/inference/pour_env.sh", "env.sh"),
            (ROOT / "configs/inference/pour_unified/features.json", "features.json"),
        ):
            subprocess.run(
                [
                    "scp",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=8",
                    str(local),
                    f"work-pc:{REMOTE}/bin/{remote_name}",
                ],
                check=True,
            )
        subprocess.run([*SSH, f"systemctl --user reset-failed {SERVICE}"], capture_output=True)
        launch = [
            "systemd-run",
            "--user",
            "--unit=" + SERVICE.removesuffix(".service"),
            "--property=MemoryMax=30G",
            "--property=MemorySwapMax=0",
            f"--working-directory={REMOTE}",
            "/bin/bash",
            "-lc",
            'source bin/env.sh; exec "$VLAI_PYTHON" bin/serve_native.py '
            "--kind unified --task pour_sand --features bin/features.json "
            '--checkpoint "$VLAI_INFERENCE_ROOT/checkpoints/unified-pour-29999" '
            "--port 8810 --history-capacity 16384",
        ]
        subprocess.run([*SSH, shlex.join(launch)], check=True)
    if subprocess.run(["tmux", "has-session", "-t", TUNNEL], capture_output=True).returncode:
        tunnel = [
            *SSH[:-1],
            "-NT",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-L",
            "8810:127.0.0.1:8810",
            SSH[-1],
        ]
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", TUNNEL, "exec " + shlex.join(tunnel)],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/inference/warmup_unified.py"),
            "--task",
            "pour-mass-unified",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
