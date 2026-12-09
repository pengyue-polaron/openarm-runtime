import json
from threading import Event

import pytest

from vlai_l1_runtime.teleoperation.task_status_writer import TaskStatusWriter


def test_blocked_disk_coalesces_and_copies_snapshots(tmp_path, monkeypatch):
    entered, release, newest_written = Event(), Event(), Event()
    write = TaskStatusWriter._write
    seen = []

    def blocked(self, snapshot):
        if not seen:
            entered.set()
            assert release.wait(3)
        seen.append(snapshot)
        write(self, snapshot)
        if snapshot.get("seq") == 999:
            newest_written.set()

    monkeypatch.setattr(TaskStatusWriter, "_write", blocked)
    writer = TaskStatusWriter(tmp_path)
    terminal = {"phase": "stopped", "active": False, "disabled_verified": True}
    try:
        writer.submit({"seq": -1})
        assert entered.wait(1)
        for i in range(1000):
            status = {"seq": i, "native": {"q_deg": [i]}}
            writer.submit(status)
            status["native"]["q_deg"][0] = -100
        assert not seen  # submit never waits for the stalled disk
        assert writer.statistics()["snapshots_coalesced"] == 999
        release.set()
        assert newest_written.wait(1)
    finally:
        release.set()
        writer.finish(terminal)
    assert [s.get("seq") for s in seen] == [-1, 999, None]
    assert seen[1]["native"]["q_deg"] == [999]
    assert json.loads((tmp_path / "task-status.json").read_text()) == terminal
    with pytest.raises(RuntimeError, match="closed"):
        writer.submit({"phase": "policy"})


def test_terminal_remains_last_even_if_shutdown_join_times_out(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    write = TaskStatusWriter._write

    def blocked(self, snapshot):
        if snapshot["phase"] == "policy":
            entered.set()
            assert release.wait(3)
        write(self, snapshot)

    monkeypatch.setattr(TaskStatusWriter, "_write", blocked)
    writer = TaskStatusWriter(tmp_path)
    try:
        writer.submit({"phase": "policy"})
        assert entered.wait(1)
        writer.submit({"phase": "returned_hold"})
        with pytest.raises(TimeoutError, match="terminal status pending"):
            writer.finish({"phase": "stopped"}, timeout_s=0.01)
    finally:
        release.set()
        writer._thread.join(timeout=2)
    assert not writer._thread.is_alive()
    assert json.loads((tmp_path / "task-status.json").read_text()) == {"phase": "stopped"}


def test_disk_failure_is_reported_to_supervisor(tmp_path, monkeypatch):
    def broken(self, snapshot):
        raise OSError("disk full")

    monkeypatch.setattr(TaskStatusWriter, "_write", broken)
    writer = TaskStatusWriter(tmp_path)
    writer.submit({"phase": "policy"})
    writer._thread.join(timeout=1)
    assert not writer._thread.is_alive()
    with pytest.raises(RuntimeError, match="disk full"):
        writer.submit({"phase": "ready"})
    with pytest.raises(RuntimeError, match="disk full"):
        writer.finish({"phase": "stopped"})
