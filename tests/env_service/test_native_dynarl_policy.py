"""Check the paper planner's decision boundaries independently of GPU execution."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
spec = importlib.util.spec_from_file_location("native_dynarl_policy", SCRIPTS / "native_dynarl_policy.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
NativePlanner = module.NativePlanner
ThroughputModel = module.ThroughputModel


def observations():
    return [
        {"component": component, "resources": resources, "queue": queue,
         "length": length, "rate": scale * resources}
        for component, scale in [("actor", 1), ("rollout", 2), ("inference", 20)]
        for resources in range(1, 5)
        for queue, length in [(16, 64), (32, 128)]
    ]


def ready(utilization=None):
    planner = NativePlanner(observations())
    for second in range(6):
        planner.sample(second, utilization or {0: .1, 1: .1, 2: .1})
    return planner


def choose(planner, **kwargs):
    return planner.choose(5, rollout=3, actor=1, inference=1,
                          valid_actor_sizes=[1, 2, 3, 4], queue=16, length=64, **kwargs)


def test_native_reallocation_improves_bottleneck_without_donating_all_rollout_cards():
    result = choose(ready())
    assert result["reason"] == "strict_improvement"
    assert 0 < result["release"] < 3
    assert result["predicted_rate"] > result["current_rate"]
    assert all(row["release"] < 3 for row in result["candidates"])


def test_more_than_eighty_percent_is_strict():
    planner = ready({0: .1, 1: .1, 2: .1, 3: .1, 4: .9})
    assert not planner.overprovisioned(5)


def test_short_or_stale_history_cannot_release():
    planner = NativePlanner(observations())
    planner.sample(5, {0: .1})
    assert not planner.overprovisioned(5)
    assert not ready().overprovisioned(9)


def test_missing_profile_cannot_be_replaced_by_request_count():
    planner = ready()
    planner.models["actor"] = ThroughputModel([])
    assert choose(planner)["reason"] == "profiling_coverage"
    assert choose(planner)["release"] == 0


def test_constant_bottleneck_does_not_trigger_migration():
    planner = ready()
    for model in planner.models.values():
        model.predict = lambda *args: 1.0
    assert choose(planner)["release"] == 0


def test_candidate_outside_calibration_range_is_rejected():
    model = ThroughputModel(observations())
    with pytest.raises(ValueError, match="outside"):
        model.predict(8, 16, 64)


@pytest.mark.parametrize("value", [float("nan"), -0.1, 1.1])
def test_bad_utilization_is_not_treated_as_idle(value):
    with pytest.raises(ValueError):
        NativePlanner(observations()).sample(1, {0: value})


def test_departed_replica_does_not_supply_utilization_history():
    planner = ready()
    planner.sample(6, {1: .1, 2: .1})
    assert set(planner.history) == {1, 2}
