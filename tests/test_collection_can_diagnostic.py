import json
import struct
import time
from pathlib import Path

from vlai_l1_runtime.collection.can_diagnostic import CollectionCanDiagnostic
from vlai_l1_runtime.configuration import load_system_config


def test_passive_diagnostic_records_error_and_motor_responses(monkeypatch, tmp_path):
    config = load_system_config(Path(__file__).resolve().parents[1] / "configs/system/vlai_l1.toml")
    diagnostic = CollectionCanDiagnostic(config, "can2", tmp_path / "run")
    frames = [
        struct.pack("=IB3x8s", 17, 8, b"12345678"),
        struct.pack("=IB3x8s", 0x20000004, 8, b"abcdefgh"),
    ]

    class Socket:
        def setsockopt(self, *_args):
            pass

        def settimeout(self, _timeout):
            pass

        def bind(self, _address):
            pass

        def recv(self, _size):
            if frames:
                return frames.pop(0)
            time.sleep(0.01)
            raise TimeoutError

        def close(self):
            pass

    monkeypatch.setattr(
        "vlai_l1_runtime.collection.can_diagnostic.socket.socket", lambda *_: Socket()
    )
    monkeypatch.setattr(
        "vlai_l1_runtime.collection.can_diagnostic._link_state",
        lambda _interface: {"state": "ERROR-ACTIVE", "berr_counter": {"rx": 1}},
    )
    with diagnostic:
        deadline = time.monotonic() + 1
        while frames and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not frames
    report = json.loads((tmp_path / "run" / "can-fault.json").read_text())
    assert report["motor_responses"]["joint_1"]["frames"] == 1
    assert report["can_error_frames"][0]["error_class"] == "0x00000004"
    assert report["recent_link_and_motor_history"]
    assert report["link_at_exit"]["berr_counter"]["rx"] == 1
