"""Check that long GPU queues require accepted short work and physical release."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("author_followups", SCRIPTS / "run_author_followups.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def accepted_pair(tmp_path):
    short, long = tmp_path / "short", tmp_path / "long"
    common = dict(arms=["env_full"], workload="vision", benchmarks=["cifar"], groups_per_step=16,
                  trajectories_per_group=2, dataset_selections={"train": [32, 64]},
                  author_policy_files={}, comparison_conditions={}, source_manifest={},
                  profile_contract={"runtime_source": {}})
    for root, steps in ((short, 2), (long, 10)):
        (root / "source").mkdir(parents=True)
        put(root / "protocol.json", dict(common, steps=steps, expected={"commands": 64 * steps}))
    put(short / "queue.json", {"status": "complete"})
    put(short / "common-comparison.json", {"status": "complete", "arms": {
        "env_full": {"status": "complete", "steps": 2, "gpu_commands": 128, "physical_release": True}}})
    put(short / "env_full/status.json", {"status": "complete", "exit_code": 0, "physical_release": True})
    return short, long


def test_short_gate_rejects_unreleased_gpu_and_source_drift(tmp_path):
    short, long = accepted_pair(tmp_path)
    assert module.validate_short(short, long)["accepted"]
    status = short / "env_full/status.json"
    put(status, {"status": "complete", "exit_code": 0, "physical_release": False})
    with pytest.raises(ValueError, match="cleanup"):
        module.validate_short(short, long)
    put(status, {"status": "complete", "exit_code": 0, "physical_release": True})
    (long / "source/changed.py").write_text("changed")
    with pytest.raises(ValueError, match="source changed"):
        module.validate_short(short, long)


def test_failed_prerequisite_never_launches_gpu_work(tmp_path, monkeypatch):
    prior = tmp_path / "prior"
    put(prior / "status.json", {"status": "failed"})
    root = tmp_path / "followup"
    put(root / "plan.json", {"prerequisite": str(prior), "wait_s": 30, "max_total_s": 60, "queues": []})
    launched = []
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: launched.append(a))
    with pytest.raises(RuntimeError, match="Prerequisite failed"):
        module.main(root)
    assert not launched
    assert json.loads((root / "status.json").read_text())["status"] == "failed"


def test_partial_progress_waits_and_stop_remains_effective(tmp_path, monkeypatch):
    prior = tmp_path / "prior"
    prior.mkdir()
    (prior / "status.json").write_text('{"status":')
    root = tmp_path / "followup"
    put(root / "plan.json", {"prerequisite": str(prior), "wait_s": 30, "max_total_s": 60, "queues": []})
    launched = []
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **k: launched.append(a))
    monkeypatch.setattr(module.time, "sleep", lambda seconds: (root / "STOP").touch())
    with pytest.raises(KeyboardInterrupt):
        module.main(root)
    assert not launched
    status = json.loads((root / "status.json").read_text())
    assert status["status"] == "stopped"
    assert status["prerequisite_read_error"]
