"""Catch missing and unequal Docker hard caps before publishing performance results."""

import sys
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts")
)
from paper_gpu_comparison_runtime import audit_limits  # noqa: E402


def container(index, **limits):
    return {"Id": str(index), "HostConfig": {"Memory": 8 * 1024**3, **limits}}


def test_native_and_compose_cpu_limits_have_the_same_budget():
    rows = audit_limits([container(0, NanoCpus=2_000_000_000), container(1, CpuQuota=200000, CpuPeriod=100000)])
    assert [row["cpus"] for row in rows] == [2, 2]


def test_unlimited_cpu_or_memory_cannot_pass_budget_audit():
    for row in (container(0), container(0, NanoCpus=2_000_000_000, Memory=0)):
        with pytest.raises(ValueError, match="missing or excessive"):
            audit_limits([row])


def test_ninth_live_container_violates_fixed_host_budget():
    with pytest.raises(ValueError, match="eight-slot"):
        audit_limits([container(index, NanoCpus=2_000_000_000) for index in range(9)])
