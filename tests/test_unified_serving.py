"""Serving history shapes must agree with the deployed capacity."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "vlai_test_serve_native",
    Path(__file__).resolve().parents[1] / "scripts/inference/serve_native.py",
)
SERVER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SERVER
SPEC.loader.exec_module(SERVER)


@pytest.fixture
def native_base(monkeypatch):
    module = ModuleType("forcevla_vlai.inputs")
    module.NativePi0Inputs = lambda dim: lambda data: {"base_field": "preserved"}
    monkeypatch.setitem(sys.modules, "forcevla_vlai.inputs", module)


def payload(capacity):
    return {
        "short_state": np.arange(140, dtype=np.float32).reshape(10, 14),
        "force_history_mask": np.ones(10, bool),
        "interaction_history": np.ones((capacity, 22), np.float32),
        "interaction_dt": np.full(capacity, 1 / 30, np.float32),
        "interaction_mask": np.ones(capacity, bool),
        "interaction_force_mask": np.ones(capacity, bool),
        "target_distance_cm": 10,
    }


def test_serving_preserves_all_16384_rows_and_native_state(native_base):
    data = payload(16384)
    data["interaction_history"][-1, 0] = 42
    result = SERVER.UnifiedServingInputs(16384)(data)
    assert result["base_field"] == "preserved"
    np.testing.assert_array_equal(result["state"][:, :14], data["short_state"])
    assert not result["state"][:, 14:].any()
    assert result["goal_normalized"] == 1
    assert result["interaction_history"][-1, 0] == 42
    assert result["interaction_mask"].sum() == 16384


@pytest.mark.parametrize(
    "key", ["interaction_history", "interaction_dt", "interaction_mask", "interaction_force_mask"]
)
@pytest.mark.parametrize("old_capacity", [2048, 8192])
def test_serving_rejects_old_capacity_arrays(native_base, key, old_capacity):
    data = payload(16384)
    data[key] = data[key][:old_capacity]
    with pytest.raises(ValueError, match=key):
        SERVER.UnifiedServingInputs(16384)(data)
