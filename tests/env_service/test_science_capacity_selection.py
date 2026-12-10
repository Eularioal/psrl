"""Capacity calibration favors a measured higher cap without dropping the cost bound."""

import importlib.util
from pathlib import Path


def selector():
    path = (Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
            / "calibrate_science_capacity.py")
    spec = importlib.util.spec_from_file_location("science_capacity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.select_capacity


def points(*pairs):
    return [{"cap": cap, "work_s": seconds, "status": "complete"} for cap, seconds in pairs]


def test_selects_measured_higher_capacity_when_close():
    result = selector()(points((1, 90), (2, 50), (4, 54)))
    assert result["best_measured"] == 2
    assert result["selected"] == 4


def test_rejects_higher_capacity_when_slow_or_initial_scan_incomplete():
    choose = selector()
    assert choose(points((1, 90), (2, 50), (4, 60)))["selected"] == 2
    assert choose(points((2, 50), (4, 48)))["selected"] is None


def test_repeats_affect_selection_and_failed_points_are_ignored():
    data = points((1, 90), (2, 50), (4, 49), (2, 50), (4, 70))
    data.append({"cap": 4, "status": "failed", "work_s": 1})
    result = selector()(data)
    assert result["selected"] == 2
    assert result["samples"][4] == 2


def test_extended_scan_requires_all_repeats_before_recommending():
    choose = selector()
    data = points((2, 80), (4, 45), (8, 60)) * 2
    options = {"required_caps": (2, 4, 8), "minimum_samples": 3}
    assert choose(data, **options)["selected"] is None
    data += points((2, 82), (4, 46), (8, 62))
    result = choose(data, **options)
    assert result["selected"] == 4
    assert result["samples"] == {2: 3, 4: 3, 8: 3}
