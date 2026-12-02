"""Keep owned container deletion reachable when GPU return confirmation fails."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.environments.docker.docker import DockerEnvironment
from psrl.workers.env_service.docker import ManagedDockerEnvironment
from psrl.workers.env_worker.harbor import EnvWorkerEnvironment


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [ManagedDockerEnvironment, EnvWorkerEnvironment])
@pytest.mark.parametrize("failure", ["mps", "jobs", "return", "delete", "both", "cancel", None])
async def test_stop_attempts_deletion_and_preserves_primary_error(provider, failure, monkeypatch, caplog):
    env = object.__new__(provider)
    env._mps = {"router_name": "unavailable", "lease_id": "owned"}
    env._prepared_commands = set()
    env._lifecycle_lock = asyncio.Lock()
    env._started, env._closed = True, False
    primary = asyncio.CancelledError() if failure == "cancel" else RuntimeError("Return confirmation failed.")
    deletion_error = OSError("Owned container deletion failed.")
    env._gpu_jobs = SimpleNamespace(close=AsyncMock(side_effect=primary if failure == "jobs" else None))
    env.wait_for_gpu_return = AsyncMock(side_effect=primary if failure == "return" else None)
    env._confirm_mps_return = AsyncMock(side_effect=primary if failure in ("mps", "both", "cancel") else None)
    delete = AsyncMock(side_effect=deletion_error if failure in ("delete", "both") else None)
    if provider is ManagedDockerEnvironment:
        monkeypatch.setattr(DockerEnvironment, "stop", delete)
    else:
        env._cleanup = delete
    expected = deletion_error if failure == "delete" else primary
    if failure is None:
        await env.stop(delete=True)
    else:
        with pytest.raises(type(expected)) as caught:
            await env.stop(delete=True)
        assert caught.value is expected
    delete.assert_awaited_once()
    assert env._gpu_stopping
    if failure == "both":
        assert "Owned container deletion failed" in caplog.text
    if provider is EnvWorkerEnvironment:
        assert env._closed and not env._started


@pytest.mark.asyncio
@pytest.mark.parametrize("deletion_fails", [False, True])
async def test_native_cleanup_acknowledgement_survives_return_failure(deletion_fails):
    env = object.__new__(EnvWorkerEnvironment)
    env._lifecycle_lock = asyncio.Lock()
    env._prepared_commands = set()
    env._mps = {"lease_id": "owned"}
    env._gpu_jobs = SimpleNamespace(close=AsyncMock())
    env.wait_for_gpu_return = AsyncMock()
    original = RuntimeError("Router unavailable.")
    env._confirm_mps_return = AsyncMock(side_effect=original)
    env._cleanup_pending = True
    env._sandbox_id = "owned"
    env.timings = {}
    env._worker = SimpleNamespace(
        destroy_sandbox=AsyncMock(side_effect=OSError("Delete failed.") if deletion_fails else None)
    )
    with pytest.raises(RuntimeError) as caught:
        await env.stop()
    assert caught.value is original
    env._worker.destroy_sandbox.assert_awaited_once_with("owned")
    assert env._cleanup_pending is deletion_fails
    assert ("cleanup_s" in env.timings) is not deletion_fails
