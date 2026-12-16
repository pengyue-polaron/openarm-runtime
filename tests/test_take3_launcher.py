"""Exercise the workstation launcher without SSH, a station or a Mac."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("verdict", "fail", "exports"),
    [("1", False, True), ("0", False, False), ("", False, False), ("1", True, False)],
)
def test_workstation_decision(tmp_path, verdict, fail, exports):
    # Build a sealed PATH with only the commands used by the launcher.
    scripts = tmp_path / "repo/scripts"
    scripts.mkdir(parents=True)
    launcher = scripts / "task1_take3.sh"
    launcher.write_text(Path("scripts/task1_take3.sh").read_text())
    tools = tmp_path / ".local/bin"
    tools.mkdir(parents=True)
    for name in ("dirname", "mkdir", "python3"):
        (tools / name).symlink_to(shutil.which(name))
    trace = tmp_path / "trace"
    for name, body in {
        "ssh": 'case "$*" in *--execute-real*) exit "$RC" ;; esac',
        "rsync": "exit 0",
        "py-work-mac": """if [ "$1" = status ]; then echo '{"hostname":"pengyue-macbook-air","policy":1,"home":"/Users/pengyue","socket":"test-only"}'; fi""",
    }.items():
        exe = tools / name
        exe.write_text('#!/bin/bash\necho "${0##*/} $*" >> "$TRACE"\n' + body + "\n")
        exe.chmod(0o700)
    proc = subprocess.run(
        ["/bin/bash", launcher, "--execute-real"],
        input=verdict + "\n",
        text=True,
        capture_output=True,
        env={"PATH": str(tools), "HOME": str(tmp_path), "TRACE": str(trace), "RC": str(int(fail))},
    )
    assert proc.returncode == int(fail), proc.stderr
    log = trace.read_text()
    assert log.count("--execute-real") == 1
    assert ("--export-reviewed-success" in log) == exports
    assert log.count("py-work-mac status") == int(exports)
    assert log.count("--socket test-only put") == 2 * int(exports)
    assert "raw/" in log
