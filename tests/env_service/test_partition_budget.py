"""Check deadline failures before allocation and distinguish warnings from predictions."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "docs/env-worker-deep-dive/env-service-verification/scripts"
spec = importlib.util.spec_from_file_location("partition_budget", SCRIPTS / "partition_budget.py")
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)
SOURCE = "async def command(env):\n    await env.exec_gpu('work', timeout_sec=240)\n"


def report(**changes):
    settings = dict(arm_s=2100, episode_s=720, gpu_wait_s=600, command_s=240,
                    agent_source=SOURCE, groups=6, steps=2)
    return budget.budget_report(**{**settings, **changes})


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True, "600"])
def test_invalid_deadline_is_rejected(value):
    with pytest.raises(ValueError, match="positive finite"):
        report(gpu_wait_s=value)


def test_historical_limits_warn_without_changing_workload_or_deadlines():
    result = report()
    assert result["scenario"]["remaining_after_configured_limits_s"] == -360
    assert len(result["warnings"]) == 1
    assert result["limits_s"]["episode"] == 720
    assert result["workload"]["total_trajectories"] == 24
    assert result["workload"]["total_gpu_commands"] == 48
    assert result["workload"]["peak_concurrent_requests"] is None
    longer = report(episode_s=1200)
    assert longer["scenario"]["remaining_after_configured_limits_s"] == 120
    assert not longer["warnings"]
    assert "additional_waits" in longer["scenario"]["excluded_work"]


def test_nested_deadlines_are_reported():
    result = report(arm_s=720, episode_s=720, gpu_wait_s=900)
    assert len(result["warnings"]) == 3


@pytest.mark.parametrize("source", [
    "pass", "env.exec_gpu('work', timeout_sec=settings['timeout'])",
    "env.exec_gpu('work')", SOURCE + "\nenv.exec_gpu('work', timeout_sec=600)",
])
def test_unresolved_execution_limit_fails_closed(source):
    with pytest.raises(ValueError):
        report(agent_source=source)


def test_metadata_cannot_claim_a_different_execution_limit():
    with pytest.raises(ValueError, match="differs from executable"):
        report(command_s=600)


def test_invalid_cli_budget_stops_before_reference_access_or_output(tmp_path):
    output = tmp_path / "output"
    args = [sys.executable, str(SCRIPTS / "expanded_partition_batch.py")]
    for flag in ("reference", "model", "data", "local-python-site", "env-model"):
        args += [f"--{flag}", str(tmp_path / "does-not-exist")]
    args += ["--output", str(output), "--node-ip", "127.0.0.1", "--gpu-wait-timeout-s", "0", "--prepare-only"]
    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "positive finite" in result.stderr
    assert "FileNotFoundError" not in result.stderr
    assert not output.exists()
