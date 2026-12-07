"""Exercise ownership boundaries used by the common Science backend."""

import asyncio
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
bridge_module = importlib.import_module("science_env_bridge")
NativeEngineBridge = bridge_module.NativeEngineBridge


class Engine:
    def __init__(self):
        self.calls = []

    async def collective_rpc(self, method, **kwargs):
        self.calls.append((method, kwargs))
        if method == "env_sharing_profile":
            return [{"transient_mb": 2000}]

    async def reset_prefix_cache(self):
        self.calls.append(("reset", {}))


def bridge():
    worker = SimpleNamespace(_async_engine=Engine(), _rank=0)
    instance = NativeEngineBridge(worker)
    instance.ready = instance._gpu_weights_valid = True
    instance.version = 2
    return instance


def test_retirement_preserves_running_resident_command_but_wake_waits_for_return():
    async def run():
        owner = bridge()
        assert await owner.acquire_env_command("A") == "resident"
        await owner.dispatch({"method": "state", "state": "retiring"})
        assert await owner.acquire_env_command("B") is None
        await owner.dispatch({"method": "sleep"})
        assert owner.worker._async_engine.calls[0] == ("sleep", {"kwargs": {"level": 1}})
        wake = asyncio.create_task(owner.dispatch({"method": "wake"}))
        await asyncio.sleep(0)
        assert not wake.done()
        await owner.release_env_command("A")
        assert (await wake)["version"] == 2
        assert not owner.sleeping
    asyncio.run(run())


def test_generation_and_sleep_require_draining():
    async def run():
        owner = bridge()
        owner.requests = 1
        with pytest.raises(RuntimeError, match="generation requests"):
            await owner.dispatch({"method": "sleep"})
        owner.sleeping = True
        with pytest.raises(RuntimeError, match="unavailable"):
            await owner.dispatch({"method": "generate"})
    asyncio.run(run())


def test_measured_headroom_and_weight_readiness_are_required():
    async def run():
        owner = bridge()
        with pytest.raises(ValueError, match="below profiled"):
            await owner.validate_env_sharing(2048, 1024)
        await owner.validate_env_sharing(8192, 1024)
        owner._gpu_weights_valid = False
        assert await owner.acquire_env_command("A") is None
    asyncio.run(run())


def test_episode_retains_lease_between_commands_until_explicit_finish():
    from science_episode_owners import EpisodeOwners

    async def run():
        events = []

        class Handle:
            lease = SimpleNamespace(gpu_reservation="episode")

            async def release(self):
                events.append("release")

        class Client:
            async def acquire(self, *args, **kwargs):
                events.append("acquire")
                return Handle()

        class Environment:
            async def start(self):
                events.append("start")

            async def stop(self):
                events.append("stop")

        async def reset(environment):
            events.append("reset")

        async def command(owner):
            events.append("command")
            return 7

        pool = EpisodeOwners(Client(), None, lambda *_: Environment(), reset)
        for _ in range(2):
            assert await pool.run("A", command, wait_timeout_s=1, execution_timeout_s=1) == 7
        assert events == ["acquire", "start", "command", "reset", "command", "reset"]
        await pool.finish("A")
        assert events[-2:] == ["stop", "release"]
    asyncio.run(run())


def test_native_offload_barrier_waits_for_every_trajectory_owner(tmp_path):
    from science_env_service import CommonEnvService

    async def run():
        service = CommonEnvService({"output": str(tmp_path), "elastic": False}, None)
        service.version = 1
        service.ready.set()
        first = asyncio.create_task(service.barrier(0, 1))
        await asyncio.sleep(0)
        assert not first.done()
        assert service.ready.is_set()
        await service.barrier(1, 1)
        assert (await first)["ok"]
        assert service.finished_version == 1
        assert not service.ready.is_set()
    asyncio.run(run())


@pytest.mark.parametrize("reservation,elastic", [("episode", False), ("command", False), ("command", True)])
def test_common_arm_config_passes_real_unit_contract(reservation, elastic):
    from psrl.workers.env_service.types import EnvUnit
    from science_env_service import router_config

    settings = {"reservation": reservation, "elastic": elastic, "gpus": [4, 5, 6, 7],
                "slots_per_gpu": 2, "tag": "test-common", "router_name": "test-common", "node_ip": "127.0.0.1"}
    units = [EnvUnit.from_mapping(row) for row in router_config(settings)["units"]]
    assert len(units) == (6 if elastic else 4)
    if reservation == "episode":
        assert all(unit.max_gpu_commands == 0 and unit.max_containers == 2 for unit in units)
        with pytest.raises(ValueError, match="command limits"):
            EnvUnit.from_mapping({**router_config(settings)["units"][0], "max_gpu_commands": 2})


def test_incomplete_preparation_is_rejected_before_resource_setup(tmp_path):
    from run_rlinf_science_dynamic import main

    args = SimpleNamespace(serve=None, tools=None, root=tmp_path, arms=["episode_static"])
    with pytest.raises(ValueError, match="preparation is incomplete"):
        main(args)
