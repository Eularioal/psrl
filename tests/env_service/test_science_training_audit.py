"""Require optimizer updates in addition to completed Science trajectories."""

import importlib.util
import json
from pathlib import Path

import pytest

PATH = (Path(__file__).resolve().parents[2]
        / "docs/env-worker-deep-dive/env-service-verification/scripts/run_rlinf_science_dynamic.py")
SPEC = importlib.util.spec_from_file_location("science_training_audit", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def log(success=1, norm=.2, steps=2):
    return "\n".join("SCIENCE_STEP_AUDIT=" + json.dumps({
        "step": step, "training": [{"actor/update_success": success, "actor/grad_norm": norm}] * 4,
    }) for step in range(1, steps + 1))


def test_two_policy_steps_contain_eight_optimizer_updates():
    assert MODULE.audit_training(log())["optimizer_updates"] == 8


@pytest.mark.parametrize("kwargs", [{"success": 0}, {"norm": float("nan")}, {"steps": 1}])
def test_incomplete_or_overflowed_training_is_rejected(kwargs):
    with pytest.raises(ValueError):
        MODULE.audit_training(log(**kwargs))


def test_long_protocol_requires_all_ten_steps():
    assert MODULE.audit_training(log(steps=10), expected_steps=10)["optimizer_updates"] == 40
    with pytest.raises(ValueError, match="all policy steps"):
        MODULE.audit_training(log(steps=2), expected_steps=10)


def test_rejected_resource_probe_preserves_the_actual_observation(tmp_path, monkeypatch):
    observation = {"idle": False, "processes": [], "devices": [["0", "gpu-a", "0", "1"]]}
    monkeypatch.setattr(MODULE, "sample", lambda: observation)
    with pytest.raises(RuntimeError, match="queue-preflight-gpu.json"):
        MODULE.queue_preflight(tmp_path)
    assert json.loads((tmp_path / "queue-preflight-gpu.json").read_text()) == observation
