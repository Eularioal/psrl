"""Deterministic ownership and release tests for independent pool creation."""

import asyncio
from builtins import BaseExceptionGroup

import pytest
from psrl.workers.env_service.environment_pool import EnvironmentPool, PoolAdmissionDeferred


class Resource:
    def __init__(self, key, owners):
        self.key = key
        self.idx = len(owners)
        owners.append(self)
        self.entered = asyncio.Event()
        self.allow = asyncio.Event()
        self.clean = asyncio.Event()
        self.clean.set()
        self.stop_count = 0

    async def start(self):
        self.entered.set()
        if self.idx:
            await self.allow.wait()

    async def reset(self):
        await self.clean.wait()

    async def stop(self):
        self.stop_count += 1


async def use(pool):
    async with pool.session(timeout_s=2) as resource:
        return resource.idx


async def until(predicate):
    async with asyncio.timeout(1):
        while not predicate():
            await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [False, True])
async def test_busy_start_does_not_pin_waiter(first):
    owners = []
    pool = EnvironmentPool(lambda k: Resource(k, owners), max_size=2, first_ready=first, late_bind=True)
    async with pool.session():
        waiter = asyncio.create_task(use(pool))
        await until(lambda: len(owners) == 2 and owners[1].entered.is_set())
        assert not waiter.done()
    try:
        if first:
            assert await asyncio.wait_for(waiter, 1) == 0
        else:
            assert not waiter.done()
    finally:
        owners[1].allow.set()
        assert await waiter == (0 if first else 1)
        await pool.close()
    assert [o.stop_count for o in owners] == [1, 1]


@pytest.mark.asyncio
async def test_cancelled_borrower_does_not_lose_capacity_or_skip_reset():
    owners = []
    pool = EnvironmentPool(lambda k: Resource(k, owners), max_size=2, first_ready=True)
    async with pool.session():
        waiter = asyncio.create_task(use(pool))
        await until(lambda: len(owners) == 2 and owners[1].entered.is_set())
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        owners[1].clean.clear()
        owners[1].allow.set()
        next_use = asyncio.create_task(use(pool))
        await asyncio.sleep(0)
        assert not next_use.done()
        owners[1].clean.set()
        assert await next_use == 1
    await pool.close()
    assert [o.stop_count for o in owners] == [1, 1]


@pytest.mark.asyncio
async def test_orphaned_start_failure_visible_on_shutdown():
    owners = []
    pool = EnvironmentPool(lambda k: Resource(k, owners), max_size=2, first_ready=True)
    async with pool.session():
        task = asyncio.create_task(use(pool))
        await until(lambda: len(owners) == 2 and owners[1].entered.is_set())

        async def broken():
            raise RuntimeError("Reset failed")

        owners[1].reset = broken
    assert await task == 0
    owners[1].allow.set()
    with pytest.raises(BaseExceptionGroup) as error:
        await pool.close()
    assert "Reset failed" in str(error.value.exceptions[0])
    assert not pool.snapshot()


@pytest.mark.asyncio
async def test_first_ready_deferred_and_warm():
    owners = []

    def make(key):
        r = Resource(key, owners)
        r.allow.set()
        if not r.idx:

            async def deferred():
                raise PoolAdmissionDeferred()

            r.start = deferred
        return r

    pool = EnvironmentPool(make, max_size=3, warm_size=2, first_ready=True)
    await pool.warm(timeout_s=2)
    assert pool.snapshot() == {"idle": 2}
    await pool.close()
    assert all(o.stop_count == 1 for o in owners)
