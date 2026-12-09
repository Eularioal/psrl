"""Exercise real reservation records at the Science resource telemetry boundary."""

# ruff: noqa: E402

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
from psrl.workers.env_service.gpu_execution import GpuExecutionBackend, reservation_policy
from science_episode_owners import command_admission


def test_episode_backend_record_gets_devices_from_session_without_releasing_it():
    async def run():
        backend = GpuExecutionBackend(reservation_policy(dict(mode="episode", router_name="r", lease_id="l")))
        await backend.execute(AsyncMock(), AsyncMock(return_value="container"), timeout_sec=1, wait_timeout_sec=1)
        with pytest.raises(KeyError, match="gpu_indices"):
            backend.last_record["gpu_indices"]
        lease = SimpleNamespace(gpu_reservation="episode", unit_id="gpu-4", gpu_indices=(4,), node_ip="node")
        record = command_admission(backend.last_record, lease)
        assert record["gpu_indices"] == [4]
        assert record["capacity_released"] is False
        assert any(p["phase"] == "command_execution" for p in record["phases"])
    asyncio.run(run())


@pytest.mark.parametrize("arm", ["command_static", "rlinf_fixed_workflow", "dynarl_rollout", "env_full"])
def test_command_telemetry_keeps_actual_device_after_relocation(arm):
    lease = SimpleNamespace(gpu_indices=(4,), unit_id="gpu-4")
    actual = dict(reservation_mode="command", gpu_indices=[7], unit_id="gpu-7", capacity_released=True)
    assert command_admission(actual, lease) == actual
    with pytest.raises(ValueError, match="actual admitted GPU identity"):
        command_admission(dict(reservation_mode="command"), lease)
