"""Exercise actual control sockets and ownership failures without a GPU engine."""

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import replace

import pytest
from psrl.workers.env_service.control_rpc import METHOD, ControlClient, start_control_service

import grpc
from tests.env_service.test_gpu_commands import setup
from tests.env_service.test_gpu_sharing import Model, startup_router


@pytest.mark.asyncio
async def test_real_rpc_keeps_profile_checks_and_model_priority():
    model = Model()
    server, service, descriptor = await start_control_service(model, "replica", "127.0.0.1")
    client = ControlClient(descriptor)
    router = startup_router()
    try:
        router.prepare_gpu_bindings({"shared": client}, None)
        assert router._ledger._blocked_units == {"shared"}
        model.collective_rpc.assert_not_called()
        await router.activate_gpu_bindings()
        assert not router._ledger._blocked_units
        assert await client.acquire_env_command.remote("a") == "resident"
        wake = asyncio.create_task(model.wake())
        await asyncio.sleep(0)
        assert await client.acquire_env_command.remote("b") is None
        assert not wake.done()
        await client.release_env_command.remote("a")
        await asyncio.wait_for(wake, 1)
        assert not model._gpu_control.shared_commands
        with pytest.raises(ValueError, match="below"):
            await client.validate_env_sharing.remote(1, 4)
    finally:
        await client.close()
        await server.stop(0)


@pytest.mark.asyncio
async def test_unknown_method_and_wrong_capability_cannot_mutate_model():
    model = Model()
    server, service, descriptor = await start_control_service(model, "replica", "127.0.0.1")
    client = ControlClient(dict(descriptor, token="wrong"))
    channel = grpc.aio.insecure_channel(descriptor["address"])
    try:
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await client.acquire_env_command.remote("a")
        assert error.value.code() == grpc.StatusCode.PERMISSION_DENIED
        call = channel.unary_unary(METHOD, request_serializer=lambda x: json.dumps(x).encode())
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await call({"method": "wake"}, metadata=(("authorization", descriptor["token"]),), timeout=1)
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        assert not model._gpu_control.shared_commands and model.wakes == 0
    finally:
        await channel.close()
        await client.close()
        await server.stop(0)


@pytest.mark.asyncio
async def test_lost_acquire_reply_quarantines_budget_until_physical_cleanup():
    entered, release = asyncio.Event(), asyncio.Event()

    class SlowModel(Model):
        async def acquire_env_command(self, owner, reuse_sleeping=True):
            result = await super().acquire_env_command(owner, reuse_sleeping)
            entered.set()
            await release.wait()
            return result

    model = SlowModel()
    server, service, descriptor = await start_control_service(model, "replica", "127.0.0.1")
    client = ControlClient(descriptor, .1)
    ledger, scheduler, node, (lease, _, _), _ = setup()
    ledger._units["u"] = replace(ledger._units["u"], shared_rollout_replica_rank=0, model_headroom_mb=1)
    scheduler.shared_servers["u"] = client
    try:
        with pytest.raises(grpc.aio.AioRpcError) as error:
            await scheduler.acquire(lease.lease_id, "container", "request")
        assert error.value.code() == grpc.StatusCode.DEADLINE_EXCEEDED
        assert entered.is_set()
        assert "request" in model._gpu_control.shared_commands
        assert scheduler.requests["request"].state == "quarantined"
        assert "u" in ledger._blocked_units
        assert lease.lease_id in ledger._leases
        release.set()
        await asyncio.gather(*service.pending)
        await client.release_env_command.remote("request")
        assert not model._gpu_control.shared_commands
    finally:
        release.set()
        await client.close()
        await server.stop(0)


def test_client_import_and_serialization_do_not_load_inference_modules():
    script = """
import pickle, sys
from psrl.workers.env_service.control_rpc import ControlClient
client = ControlClient({'kind':'replica','address':'127.0.0.1:1','token':'test'})
assert pickle.loads(pickle.dumps(client)).descriptor == client.descriptor
assert not any(name in sys.modules for name in ('torch','vllm','ray'))
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=20, env=dict(os.environ, PYTHONNOUSERSITE="1"))


@pytest.mark.asyncio
async def test_rpc_reads_current_owner_state_and_preserves_weight_fences():
    model = Model()
    server, _, descriptor = await start_control_service(model, "replica", "127.0.0.1")
    client = ControlClient(descriptor)
    try:
        model._gpu_weights_valid = False
        assert await client.acquire_env_command.remote("a") is None
        model._gpu_weights_valid = True
        model._gpu_sync_active = True
        assert await client.acquire_env_command.remote("a") is None
        model._gpu_sync_active = False
        assert await client.acquire_env_command.remote("a") == "resident"
        before = await client.env_control_status.remote()
        assert before["shared_commands"] == {"a": "resident"}
        await client.release_env_command.remote("a")
        model._gpu_control.partition_state = "restoring"
        after = await client.env_control_status.remote()
        assert after == model.env_control_status()
        assert after["shared_commands"] == {}
        assert after["partition_state"] == "restoring"
        assert before["shared_commands"] == {"a": "resident"}
        assert await client.acquire_env_command.remote("b") is None
    finally:
        await client.close()
        await server.stop(0)


@pytest.mark.asyncio
async def test_rpc_reports_live_partition_samples_and_preserves_missing_load():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tests.env_service.test_gpu_commands import Remote
    from tests.env_service.test_live_partition import Coordinator

    coordinator = Coordinator()
    coordinator.instance_to_model_version = {("a", 0): 4}
    coordinator.replica_sync_tasks = {}
    coordinator._gateway_get_json = AsyncMock(return_value={"pending_request_num": 0})
    coordinator.router.partition_snapshot = AsyncMock(return_value={"u": {"waiting": 1, "shared_active": 0}})
    engine = SimpleNamespace(env_partition_load=AsyncMock(return_value=3))
    coordinator.server_handles = {"a": Remote(engine)}
    server, _, descriptor = await start_control_service(coordinator, "coordinator", "127.0.0.1")
    client = ControlClient(descriptor)
    try:
        await coordinator._env_partition_tick()
        first = await client.env_partition_status.remote()
        assert first["events"][-1]["load"] == 3
        engine.env_partition_load.return_value = 7
        await coordinator._env_partition_tick()
        second = await client.env_partition_status.remote()
        assert second == coordinator.env_partition_status()
        assert second["events"][-1]["load"] == 7
        assert first["events"][-1]["load"] == 3
        engine.env_partition_load.side_effect = TimeoutError("Live engine unavailable.")
        await coordinator._env_partition_tick()
        missing = await client.env_partition_status.remote()
        assert missing["events"][-1]["skipped"] == "live_load_unavailable"
        assert "load" not in missing["events"][-1]
        assert coordinator._env_partition_policy.low_since is None
    finally:
        await client.close()
        await server.stop(0)
