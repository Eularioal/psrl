"""Reject ambiguous resource budgets before creating an experiment snapshot."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest


def test_missing_capacity_stops_before_preparation(tmp_path):
    script = Path(__file__).parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts/prepare_vision_fleet.py"
    output = tmp_path / "experiment"
    result = subprocess.run(
        [sys.executable, str(script), "--output", str(output), "--node", "127.0.0.1",
         "--local-python-site", str(tmp_path), "--study", "pressure", "--groups", "20"],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 2
    assert "--dedicated-gpu-budget-mib" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("capacities, expected", [([32768, 32768], 32768), ([16384, 92160], None), ([92160], None)])
def test_historical_capacity_requires_complete_consistent_telemetry(tmp_path, capacities, expected):
    script = Path(__file__).parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts/prepare_historical_initialization.py"
    function = next(node for node in ast.parse(script.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "historical_capacity")
    namespace = {"json": json}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), "exec"), namespace)
    (tmp_path / "resident").mkdir()
    units = [dict(unit_id=f"gpu-{i + 5}", gpu_memory_mb=value) for i, value in enumerate(capacities)]
    (tmp_path / "resident/telemetry.jsonl").write_text(json.dumps(dict(units=units)) + "\n")
    design = dict(args=dict(mode="resident"), gpu_budget=dict(dedicated_environment=[5, 6]))
    if expected is None:
        with pytest.raises(ValueError, match="unambiguous"):
            namespace["historical_capacity"](tmp_path, design)
    else:
        assert namespace["historical_capacity"](tmp_path, design) == expected
