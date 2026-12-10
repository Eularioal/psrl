"""Reuse host containers while holding one admitted GPU through a Science trajectory."""

import asyncio
import time


class HeldEpisodeReservation:
    """Extend an acknowledged command grant through the final trajectory response."""

    mode = "episode"

    def __init__(self, original):
        self.original = original
        self.router_name, self.lease_id = original.router_name, original.lease_id
        self.grant = None
        self.released = False

    async def acquire(self, container_id, record, tag):
        if self.released:
            raise RuntimeError("Episode GPU reservation is already returned.")
        if self.grant is None:
            self.grant = record
            await self.original.acquire(container_id, record, tag)
        else:
            for key in ("epoch", "unit_id", "node_ip", "gpu_indices", "gpu_uuids"):
                record[key] = self.grant[key]
            record["admitted_at"] = time.time()
        record.update(holding_scope="episode", phase_request_id=self.grant["request_id"])

    async def finish(self, record, overlap):
        record["execution_finished_at"] = time.time()
        return False

    async def wait_return(self, record):
        return None

    async def cancel(self, record):
        if self.grant is not None and not self.released:
            await self.original.cancel(self.grant)
            self.released = True

    async def release(self):
        if self.grant is not None and not self.released:
            # Preserve each command receipt as evidence of capacity retained at command completion.
            returned = dict(self.grant)
            await self.original.wait_return(returned)
            self.released = True
            return returned


class EpisodePooledOwners:
    """Retain a pool checkout and a GPU grant until explicit trajectory completion."""

    def __init__(self, pool, reset, events):
        self.pool, self.reset, self.events = pool, reset, events
        self.owners = {}
        self.locks = {}

    async def run(self, task_id, operation, *, wait_timeout_s, execution_timeout_s):
        async with self.locks.setdefault(task_id, asyncio.Lock()):
            if task_id not in self.owners:
                context = self.pool.session(timeout_s=wait_timeout_s)
                owner = await context.__aenter__()
                backend = owner.environment._backend()
                policy = HeldEpisodeReservation(backend.policy)
                backend.policy = policy
                self.owners[task_id] = (context, owner, policy)
            context, owner, policy = self.owners[task_id]
            try:
                async with asyncio.timeout(execution_timeout_s):
                    result = await operation(owner)
                    await self.reset(owner.environment)
                    return result
            except BaseException as error:
                try:
                    await policy.release()
                finally:
                    try:
                        await context.__aexit__(type(error), error, error.__traceback__)
                    finally:
                        self.owners.pop(task_id, None)
                raise

    async def finish(self, task_id):
        async with self.locks.setdefault(task_id, asyncio.Lock()):
            entry = self.owners.get(task_id)
            if entry is None:
                return
            context, owner, policy = entry
            returned = await policy.release()
            self.events.append(dict(event="episode_gpu_return", task=task_id, at=time.time(), grant=returned))
            owner.environment._backend().policy = policy.original
            await context.__aexit__(None, None, None)
            del self.owners[task_id]

    async def close(self):
        await asyncio.gather(*(self.finish(key) for key in tuple(self.owners)))
