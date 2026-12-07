"""Verify bounded container reuse under concurrent demand and lifecycle failures."""

import asyncio
from builtins import ExceptionGroup
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from psrl.workers.env_service.environment_pool import EnvironmentPool, ManagedEnvironmentSlot, PoolAdmissionDeferred


class Resource:
    def __init__(self, key):
        self.key = key
        self.start = AsyncMock()
        self.reset = AsyncMock()
        self.stop = AsyncMock()


def factory_list():
    resources = []

    def factory(key):
        resource = Resource(key)
        resources.append(resource)
        return resource

    return factory, resources


@pytest.mark.asyncio
async def test_warm_growth_backpressure_reuse_and_trim():
    factory, resources = factory_list()
    pool = EnvironmentPool(factory, max_size=3, warm_size=1)
    await pool.warm()
    assert pool.snapshot() == {"idle": 1}
    async with pool.session() as first, pool.session() as second, pool.session() as third:
        assert len({first.key, second.key, third.key}) == 3
        assert pool.snapshot() == {"busy": 3}
        with pytest.raises(TimeoutError):
            async with pool.session(timeout_s=0.01):
                pytest.fail("The fourth borrower must wait.")
    async with pool.session() as reused:
        assert reused is first
    assert len(resources) == 3
    await pool.trim_idle(idle_seconds=0)
    assert pool.snapshot() == {}
    assert all(resource.stop.await_count == 1 for resource in resources)
    await pool.close()


@pytest.mark.asyncio
async def test_reset_must_finish_before_next_borrower():
    factory, resources = factory_list()
    pool = EnvironmentPool(factory, max_size=1, warm_size=1)
    await pool.warm()
    entered, proceed, acquired = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def reset():
        entered.set()
        await proceed.wait()

    resources[0].reset.side_effect = reset

    async def first():
        async with pool.session():
            pass

    async def second():
        async with pool.session():
            acquired.set()

    release = asyncio.create_task(first())
    await entered.wait()
    waiter = asyncio.create_task(second())
    await asyncio.sleep(0)
    assert not acquired.is_set()
    proceed.set()
    await asyncio.gather(release, waiter)
    await pool.close()


@pytest.mark.asyncio
async def test_failed_reset_and_delete_quarantines_capacity_until_retry():
    factory, resources = factory_list()
    pool = EnvironmentPool(factory, max_size=1)
    with pytest.raises(RuntimeError, match="dirty"):
        async with pool.session() as resource:
            resource.reset.side_effect = RuntimeError("dirty")
            resource.stop.side_effect = RuntimeError("daemon unavailable")
    assert pool.snapshot() == {"quarantined": 1}
    with pytest.raises(TimeoutError):
        async with pool.session(timeout_s=0.01):
            pytest.fail("Quarantined ownership must occupy capacity.")
    with pytest.raises(ExceptionGroup):
        await pool.close()
    resources[0].stop.side_effect = None
    await pool.close()
    assert pool.snapshot() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["start", "borrow", "reset"])
async def test_cancellation_keeps_cleanup_owned(phase):
    entered, proceed = asyncio.Event(), asyncio.Event()
    factory, resources = factory_list()

    async def blocking():
        entered.set()
        await proceed.wait()

    def configured(key):
        resource = factory(key)
        if phase == "start":
            resource.start.side_effect = blocking
        return resource

    pool = EnvironmentPool(configured, max_size=1)

    async def run():
        async with pool.session() as resource:
            if phase == "borrow":
                await blocking()
            if phase == "reset":
                resource.reset.side_effect = blocking

    task = asyncio.create_task(run())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    proceed.set()
    await pool.close(timeout_s=1)
    assert pool.snapshot() == {}
    assert resources[0].stop.await_count == 1


@pytest.mark.asyncio
async def test_close_drains_active_borrower_and_rejects_waiters():
    factory, resources = factory_list()
    pool = EnvironmentPool(factory, max_size=1)
    async with pool.session():
        with pytest.raises(TimeoutError):
            await pool.close(timeout_s=0.01)
        assert resources[0].stop.await_count == 0
        with pytest.raises(RuntimeError, match="closed"):
            async with pool.session():
                pass
    await pool.close()
    assert resources[0].stop.await_count == 1


@pytest.mark.asyncio
async def test_creation_parallelism_and_partial_start_failure():
    entered, proceed = asyncio.Event(), asyncio.Event()
    factory, resources = factory_list()
    active = peak = 0

    async def startup():
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        entered.set()
        try:
            await proceed.wait()
            raise RuntimeError("partial creation")
        finally:
            active -= 1

    def configured(key):
        resource = factory(key)
        resource.start.side_effect = startup
        return resource

    pool = EnvironmentPool(configured, max_size=3, creation_parallelism=1)

    async def borrower():
        with pytest.raises(RuntimeError, match="partial creation"):
            async with pool.session():
                pass

    tasks = [asyncio.create_task(borrower()) for _ in range(3)]
    await entered.wait()
    proceed.set()
    await asyncio.gather(*tasks)
    assert peak == 1
    assert len(resources) == 3
    assert all(resource.stop.await_count == 1 for resource in resources)
    await pool.close()


@pytest.mark.asyncio
async def test_reset_timeout_retires_resource():
    factory, resources = factory_list()
    pool = EnvironmentPool(factory, max_size=1, operation_timeout_s=0.02)
    with pytest.raises(TimeoutError):
        async with pool.session() as resource:
            resource.reset.side_effect = asyncio.Event().wait
    assert resources[0].stop.await_count == 1
    assert pool.snapshot() == {}
    await pool.close()


@pytest.mark.asyncio
async def test_managed_slot_preserves_admission_and_release_order():
    events = []
    lease = SimpleNamespace(gpu_reservation="command")
    handle = SimpleNamespace(lease=lease, release=AsyncMock(side_effect=lambda: events.append("release")))
    client = SimpleNamespace(acquire=AsyncMock(return_value=handle))
    environment = SimpleNamespace(
        start=AsyncMock(),
        finish_gpu_jobs=AsyncMock(side_effect=lambda: events.append("join")),
        wait_for_gpu_return=AsyncMock(side_effect=lambda: events.append("gpu_return")),
        stop=AsyncMock(side_effect=lambda: events.append("delete")),
        reset_gpu_observations=Mock(),
    )
    reset = AsyncMock(side_effect=lambda env: events.append("reset"))
    resource = ManagedEnvironmentSlot(
        "stable-owner",
        client=client,
        demand=SimpleNamespace(needs_gpu=True),
        build_environment=lambda key, admitted: environment,
        reset_task=reset,
    )
    pool = EnvironmentPool(lambda _: resource, max_size=1)
    for _ in range(3):
        async with pool.session() as owned:
            assert owned.environment is environment
    assert client.acquire.await_count == 1
    assert handle.release.await_count == 0
    assert events == ["join", "gpu_return", "reset", "gpu_return"] * 4
    assert environment.reset_gpu_observations.call_count == 4
    environment.stop.side_effect = RuntimeError("delete failed")
    with pytest.raises(ExceptionGroup):
        await pool.close()
    assert handle.release.await_count == 0
    environment.stop.side_effect = lambda: events.append("delete")
    await pool.close()
    assert events[-2:] == ["delete", "release"]


@pytest.mark.asyncio
async def test_episode_gpu_reservation_is_released_on_rejected_start():
    handle = SimpleNamespace(lease=SimpleNamespace(gpu_reservation="episode"), release=AsyncMock())
    slot = ManagedEnvironmentSlot(
        "owner",
        client=SimpleNamespace(acquire=AsyncMock(return_value=handle)),
        demand=SimpleNamespace(needs_gpu=True),
        build_environment=None,
        reset_task=None,
    )
    pool = EnvironmentPool(lambda _: slot, max_size=1)
    with pytest.raises(ValueError, match="command"):
        async with pool.session():
            pass
    handle.release.assert_awaited_once()
    await pool.close()


@pytest.mark.asyncio
async def test_host_limit_reuses_returned_owner_instead_of_waiting_for_new_capacity():
    factory, resources = factory_list()
    deferred = asyncio.Event()

    async def no_host_capacity():
        deferred.set()
        raise PoolAdmissionDeferred()

    def configured(key):
        resource = factory(key)
        if len(resources) > 1:
            resource.start.side_effect = no_host_capacity
        return resource

    pool = EnvironmentPool(configured, max_size=3)

    async def second():
        async with pool.session(timeout_s=1) as reused:
            assert reused is resources[0]

    async with pool.session():
        waiter = asyncio.create_task(second())
        await deferred.wait()
    await waiter
    await pool.close()
    assert resources[0].start.await_count == 1


@pytest.mark.asyncio
async def test_reuse_starts_a_new_gpu_job_budget_after_completed_work():
    from psrl.workers.env_service.gpu_jobs import GpuJobManager
    from psrl.workers.env_service.managed_execution import ManagedGpuExecution

    env = ManagedGpuExecution()
    env._init_gpu_execution(None)
    env._gpu_jobs = GpuJobManager(AsyncMock(), max_jobs=1)
    for _ in range(3):
        job_id = env._gpu_jobs.start("controlled program")["job_id"]
        await env._gpu_jobs.wait(job_id, released=True)
        env.reset_gpu_observations()
        assert env._gpu_jobs.jobs == {}
        assert env.last_gpu_command is None
    await env._gpu_jobs.close()


@pytest.mark.asyncio
async def test_reuse_keeps_live_gpu_job_observations():
    from psrl.workers.env_service.gpu_jobs import GpuJobManager
    from psrl.workers.env_service.managed_execution import ManagedGpuExecution

    env = ManagedGpuExecution()
    env._init_gpu_execution(None)
    finish = asyncio.Event()

    async def execute(job):
        await finish.wait()

    env._gpu_jobs = GpuJobManager(execute)
    job_id = env._gpu_jobs.start("controlled program")["job_id"]
    with pytest.raises(RuntimeError, match="unsettled"):
        env.reset_gpu_observations()
    assert job_id in env._gpu_jobs.jobs
    finish.set()
    await env._gpu_jobs.wait(job_id, released=True)
    env.reset_gpu_observations()
    await env._gpu_jobs.close()
