import asyncio

import pytest
from psrl.workers.env_service.environment_pool import EnvironmentPool


@pytest.mark.asyncio
@pytest.mark.parametrize("opt", [False, True])
async def test_return_during_second_start(opt):
    seen = []
    issued = asyncio.Event()
    release = asyncio.Event()

    class Owner:
        def __init__(self, key):
            self.idx = len(seen)
            seen.append(self)

        async def start(self):
            if self.idx == 1:
                issued.set()
                await release.wait()

        async def reset(self):
            pass

        async def stop(self):
            pass

    pool = EnvironmentPool(Owner, max_size=3, creation_parallelism=1, late_bind=opt)

    async def run():
        async with pool.session(timeout_s=2) as slot:
            return slot.idx

    async with pool.session() as first:
        assert first.idx == 0
        a = asyncio.create_task(run())
        await asyncio.wait_for(issued.wait(), 1)
        b = asyncio.create_task(run())
        await asyncio.sleep(0)
        assert len(seen) == (2 if opt else 3)
    try:
        if opt:
            assert await asyncio.wait_for(b, 1) == 0
        else:
            assert not b.done()
    finally:
        release.set()
        assert await a == 1
        assert await b == (0 if opt else 2)
        await pool.close()
        assert not pool.snapshot()
