"""Pouring must retain mass units, training inputs and independent task identity."""

import json

import numpy as np
import pytest
from test_pi0_inference import CONFIG, NS, ROOT, images, state
from test_unified_serving import SERVER, native_base, payload  # noqa: F401

from vlai_l1_runtime.pi0_inference import Pi0ObservationBuilder, Pi0Spec
from vlai_l1_runtime.task_definition import load_task
from vlai_l1_runtime.unified_inference import UnifiedFeatures


def pouring_task():
    return load_task(CONFIG, ROOT / "configs/tasks/pour-mass-unified.json")


@pytest.mark.parametrize("mass", [50, 100, 200])
@pytest.mark.usefixtures("native_base")
def test_mass_observation_reaches_serving_without_distance(mass):
    task = pouring_task()
    builder = Pi0ObservationBuilder(
        CONFIG,
        Pi0Spec.load(task.inference_spec, kind="unified"),
        task=f"从250g沙子中倒{mass}g",
        target_mass_g=mass,
    )
    observation = builder.build(state(), images(), now_ns=NS)
    assert "target_distance_cm" not in observation.payload
    assert observation.payload["target_mass_g"] == mass
    assert observation.payload["quantity_normalized"] == mass / 100
    data = payload(16384)
    del data["target_distance_cm"]
    data.update(observation.payload)
    result = SERVER.UnifiedServingInputs(16384, task="pour_sand")(data)
    assert result["goal_normalized"] == mass / 100
    with pytest.raises(ValueError, match="mass target"):
        SERVER.UnifiedServingInputs(16384)(data)


@pytest.mark.parametrize("fault", ["distance", "normalization", "prompt", "untrained", "nan"])
@pytest.mark.usefixtures("native_base")
def test_pouring_service_rejects_wrong_units_or_prompt(fault):
    data = payload(16384)
    del data["target_distance_cm"]
    data.update(target_mass_g=100, quantity_normalized=1.0, prompt="从250g沙子中倒100g")
    if fault == "distance":
        data["target_distance_cm"] = 100
    elif fault == "normalization":
        data["quantity_normalized"] = 10.0
    elif fault == "prompt":
        data["prompt"] = "从250g沙子中倒50g"
    elif fault == "untrained":
        data.update(target_mass_g=75, quantity_normalized=0.75, prompt="从250g沙子中倒75g")
    else:
        data["quantity_normalized"] = float("nan")
    with pytest.raises(ValueError, match="must agree"):
        SERVER.UnifiedServingInputs(16384, task="pour_sand")(data)


def test_separate_pose_endpoint_and_force_statistics():
    pour = pouring_task()
    push = load_task(CONFIG, ROOT / "configs/tasks/push-distance-unified.json")
    assert pour.start_pose != push.start_pose
    assert pour.distance_cm is None
    assert pour.target_metadata == {"target_mass_g": 100}
    assert pour.expected_checkpoint != push.expected_checkpoint
    assert (
        Pi0Spec.load(pour.inference_spec, kind="unified").endpoint
        != Pi0Spec.load(push.inference_spec, kind="unified").endpoint
    )
    pf = UnifiedFeatures(pour.features_directory)
    df = UnifiedFeatures(push.features_directory)
    assert not np.array_equal(pf.mean, df.mean)
    normalized, _ = pf.encode(np.zeros(8), pf.mean)
    np.testing.assert_array_equal(normalized[:6], np.zeros(6))
    assert pf.settings["urdf_sha256"] == df.settings["urdf_sha256"]


@pytest.mark.parametrize("fault", ["mixed", "zero", "untrained", "prompt", "pi0"])
def test_pouring_manifest_rejects_ambiguous_contract(tmp_path, monkeypatch, fault):
    from vlai_l1_runtime import task_definition as definitions

    record = json.loads((ROOT / "configs/tasks/pour-mass-unified.json").read_text())
    if fault == "mixed":
        record["distance_cm"] = 100
    elif fault == "zero":
        record["target_mass_g"] = 0
    elif fault == "untrained":
        record["target_mass_g"] = 75
    elif fault == "prompt":
        record["prompt"] = "pour"
    else:
        record["expected_checkpoint"]["kind"] = "pi0"
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(record))
    original = definitions.contained_path
    monkeypatch.setattr(
        definitions,
        "contained_path",
        lambda root, value, **kw: (
            path if value == "test-pouring.json" else original(root, value, **kw)
        ),
    )
    with pytest.raises(ValueError, match=r"manifest|positive|pouring"):
        load_task(CONFIG, "test-pouring.json")
