"""Unit tests for the remote 4090 inference lifecycle manager (pure offline mocks)."""

from __future__ import annotations

import pytest

from vlai_l1_runtime import remote_inference as ri


def test_profiles_and_validation() -> None:
    assert set(ri.INFERENCE_PROFILES) == {"pi0", "unified", "pour", "wipe"}
    p = ri.get_profile("unified")
    assert p.port == 8809
    assert p.unit_service == "vlai-unified-live.service"
    assert p.memory_max == "30G"
    with pytest.raises(ValueError, match="Unknown inference profile"):
        ri.get_profile("nonexistent")


def test_lease_auto_stops_on_normal_exit_and_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, str]] = []

    def fake_start(name: str, *, warmup: bool = True, **_: object) -> dict[str, object]:
        events.append(("start", name))
        return {"ok": True, "profile": name, "already_active": False, "warmed": warmup}

    def fake_stop(name: str) -> dict[str, object]:
        events.append(("stop", name))
        return {"ok": True, "profile": name, "remote_state": "inactive", "tunnel_closed": True}

    monkeypatch.setattr(ri, "start_profile", fake_start)
    monkeypatch.setattr(ri, "stop_profile", fake_stop)

    # Normal exit auto-stops
    with ri.RemoteInferenceLease("unified", warmup=False) as info:
        assert info["profile"] == "unified"
    assert events == [("start", "unified"), ("stop", "unified")]

    # Exception inside block STILL auto-stops so 4090 VRAM is never leaked
    events.clear()
    with pytest.raises(RuntimeError, match="boom"), ri.RemoteInferenceLease("pour", warmup=True):
        raise RuntimeError("boom")
    assert events == [("start", "pour"), ("stop", "pour")]


def test_run_with_profile_returns_child_exit_code_and_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stopped: list[str] = []
    monkeypatch.setattr(
        ri,
        "start_profile",
        lambda name, **_: {"ok": True, "profile": name, "already_active": False, "warmed": False},
    )
    monkeypatch.setattr(
        ri,
        "stop_profile",
        lambda name: stopped.append(name) or {"ok": True, "profile": name},
    )

    rc = ri.run_with_profile("pi0", ["python3", "-c", "import sys; sys.exit(0)"], warmup=False)
    assert rc == 0
    assert stopped == ["pi0"]

    rc_fail = ri.run_with_profile("pi0", ["python3", "-c", "import sys; sys.exit(7)"], warmup=False)
    assert rc_fail == 7
    assert stopped == ["pi0", "pi0"]
