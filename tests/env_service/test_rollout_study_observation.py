"""Check telemetry failures and strict reuse of accepted GPU evidence."""

# ruff: noqa: E402

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
from experiment_source import manifest
from launch_rollout_resource_validation import validate_completed_integration
from observe_rollout_resource_study import observe


def test_partial_progress_is_observed_without_stopping_and_later_recovers(tmp_path):
    (tmp_path / "supervisor").mkdir()
    status = tmp_path / "supervisor/status.json"
    status.write_text(json.dumps({"status": "calibration"}))
    root = tmp_path / "calibration-a"
    (root / "a").mkdir(parents=True)
    (root / "queue.json").write_text(json.dumps({"status": "running", "active_arm": "a"}))
    control = root / "a/env-control.json"
    control.write_text('{"events": [1,')
    with pytest.raises(json.JSONDecodeError):
        json.loads(control.read_text())
    first = observe(tmp_path)
    assert first["supervisor_status"] == "calibration"
    assert "JSONDecodeError" in first["queues"][0]["control_read_error"]
    assert json.loads(status.read_text())["status"] == "calibration"
    control.write_text(json.dumps({"events": [1], "error": None}))
    assert observe(tmp_path)["queues"][0]["control_read_error"] is None
    control.write_text(json.dumps({"error": "Real engine failure."}))
    assert observe(tmp_path)["queues"][0]["controller_error"] == "Real engine failure."


@pytest.fixture
def accepted_pair(tmp_path):
    integration, calibration = tmp_path / "integration", tmp_path / "calibration"
    for path in (integration, calibration):
        (path / "source").mkdir(parents=True)
        (path / "source/engine.py").write_text("version = 1\n")
    protocol = dict(stage="integration", runtime_fingerprint="runtime", policy_fingerprint="policy",
                    groups_per_step=16, workload="heterogeneous", benchmarks=["cifar"],
                    source_manifest=manifest(integration / "source"), expected={"trajectories": 32})
    (integration / "protocol.json").write_text(json.dumps(protocol))
    (calibration / "protocol.json").write_text(json.dumps(dict(protocol, stage="calibration")))
    (integration / "queue.json").write_text(json.dumps({"status": "complete"}))
    (integration / "a").mkdir()
    (integration / "a/status.json").write_text(json.dumps(dict(status="complete", exit_code=0, physical_release=True)))
    receipt = dict(stage="integration", accepted=True, runtime_fingerprint="runtime", policy_fingerprint="policy",
                   expected=protocol["expected"],
                   rows=[dict(arm="a", complete=True, workload={"physical_release": True})])
    (integration / "resource-acceptance.json").write_text(json.dumps(receipt))
    return integration, calibration


def test_exact_completed_integration_can_be_reused(accepted_pair):
    integration, calibration = accepted_pair
    assert validate_completed_integration(integration, [calibration]).endswith("resource-acceptance.json")


@pytest.mark.parametrize("change", ["partial_receipt", "source", "groups", "cleanup", "policy"])
def test_incomplete_or_changed_evidence_blocks_dispatch(accepted_pair, change):
    integration, calibration = accepted_pair
    if change == "partial_receipt":
        (integration / "resource-acceptance.json").write_text('{"accepted":')
    elif change == "source":
        (calibration / "source/engine.py").write_text("version = 2\n")
    else:
        path = integration / "a/status.json" if change == "cleanup" else calibration / "protocol.json"
        value = json.loads(path.read_text())
        key, replacement = {"groups": ("groups_per_step", 4), "cleanup": ("physical_release", False),
                            "policy": ("policy_fingerprint", "other")}[change]
        value[key] = replacement
        path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        validate_completed_integration(integration, [calibration])
