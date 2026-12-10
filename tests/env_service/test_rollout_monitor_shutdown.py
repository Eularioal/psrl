"""Exercise final monitoring fences against real Unix socket shutdown and active faults."""

import asyncio
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))

from rollout_resource_service import ResourceEnvService  # noqa: E402
from science_env_bridge import unix_server  # noqa: E402


def service_fixture(tmp_path, steps):
    settings = dict(resource_policy="env_full", generation_devices=[1, 2, 4, 5, 6, 7],
                    policy_steps=steps, output=str(tmp_path), elastic=False)
    service = ResourceEnvService(settings, None)
    service.loads = {0: 0, 1: 0}
    service.states = {0: "resident", 1: "resident"}
    service.version = 1
    service.ready.set()

    async def bind():
        pass

    async def role(rank, state):
        service.states[rank] = state

    service._bind_training = bind
    service.role = role
    return service


async def arrive(service):
    return await asyncio.gather(*(service.barrier(rank, service.version) for rank in service.loads))


def test_final_barrier_prevents_querying_closed_real_endpoints(tmp_path):
    async def scenario():
        service = service_fixture(tmp_path, 1)
        path = tmp_path / "engine.sock"

        async def dispatch(request):
            return dict(ready=True, version=1, closed=False)

        server = await unix_server(path, dispatch)
        service.endpoints = {rank: {"socket": str(path)} for rank in service.loads}
        try:
            assert len(await service.poll_statuses()) == 2
            await arrive(service)
        finally:
            server.close()
            await server.wait_closed()
        with pytest.raises(ConnectionRefusedError):
            await service.engine(0, "status")
        await asyncio.wait_for(service.controller(), timeout=3)
        assert service.failed is None
        assert service.monitor_completed_version == 1
        assert [e["monitoring_complete_version"] for e in service.events if "monitoring_complete_version" in e] == [1]

    asyncio.run(scenario())


def test_final_barrier_waits_for_poll_already_in_flight(tmp_path):
    async def scenario():
        service = service_fixture(tmp_path, 1)
        entered, release = asyncio.Event(), asyncio.Event()

        async def engine(rank, method):
            entered.set()
            await release.wait()
            return dict(ready=True, version=1)

        service.engine = engine
        polling = asyncio.create_task(service.poll_statuses())
        await entered.wait()
        barrier = asyncio.create_task(arrive(service))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not barrier.done()
        assert service.monitor_completed_version is None
        release.set()
        await polling
        await barrier
        assert await service.poll_statuses() is None

    asyncio.run(scenario())


def test_intermediate_barrier_retains_live_fault_detection(tmp_path):
    async def scenario():
        service = service_fixture(tmp_path, 2)
        await arrive(service)
        assert service.monitor_completed_version is None
        service.endpoints = {0: {"socket": str(tmp_path / "missing.sock")},
                             1: {"socket": str(tmp_path / "missing.sock")}}
        with pytest.raises(FileNotFoundError):
            await asyncio.wait_for(service.controller(), timeout=3)
        assert service.failed is not None
        failures = [e for e in service.events if "controller_rpc_failed" in e]
        assert {e["controller_rpc_failed"] for e in failures} == {0, 1}
        assert all(e["at"] > 0 and e["version"] == 1 for e in failures)
        assert any("controller_failed" in e for e in service.events)

    asyncio.run(scenario())


def test_final_barrier_never_erases_an_existing_failure(tmp_path):
    async def scenario():
        service = service_fixture(tmp_path, 1)
        service.failed = "Observed active endpoint failure."
        with pytest.raises(RuntimeError, match="active endpoint"):
            await arrive(service)
        assert service.monitor_completed_version is None
        assert not service.barriers[1].is_set()

    asyncio.run(scenario())
