"""Retain a real episode lease through the final model response and container cleanup."""

import asyncio
from types import SimpleNamespace


def command_admission(record, lease):
    """Report episode devices from the owning lease and command devices from actual admission."""
    admission = dict(record)
    if admission["reservation_mode"] == "episode":
        if admission.get("holding_scope") == "episode":
            if (lease.gpu_reservation != "command" or not admission.get("gpu_indices")
                    or not admission.get("phase_request_id") or admission["capacity_released"]):
                raise ValueError("Pooled episode lacks its retained GPU phase grant.")
            return admission
        if lease.gpu_reservation != "episode" or not lease.gpu_indices:
            raise ValueError("Episode command requires an admitted GPU session lease.")
        admission.update(unit_id=lease.unit_id, gpu_indices=list(lease.gpu_indices), node_ip=lease.node_ip)
        if admission["capacity_released"]:
            raise ValueError("Episode capacity must remain owned until trajectory cleanup.")
    elif not admission.get("gpu_indices"):
        raise ValueError("Command execution requires actual admitted GPU identity.")
    return admission


class EpisodeOwners:
    def __init__(self, client, demand, build, reset):
        self.client, self.demand, self.build, self.reset = client, demand, build, reset
        self.owners = {}
        self.locks = {}

    async def run(self, task_id, operation, *, wait_timeout_s, execution_timeout_s):
        async with self.locks.setdefault(task_id, asyncio.Lock()):
            if task_id not in self.owners:
                handle = await self.client.acquire(task_id, self.demand, max_wait_s=wait_timeout_s)
                owner = SimpleNamespace(handle=handle, environment=None)
                self.owners[task_id] = owner
                if handle.lease.gpu_reservation != "episode":
                    raise RuntimeError("Episode protocol received a command lease.")
                owner.environment = self.build(task_id, handle.lease)
                await owner.environment.start()
            owner = self.owners[task_id]
            async with asyncio.timeout(execution_timeout_s):
                result = await operation(owner)
                await self.reset(owner.environment)
                return result

    async def finish(self, task_id):
        async with self.locks.setdefault(task_id, asyncio.Lock()):
            owner = self.owners.get(task_id)
            if owner is not None:
                if owner.environment is not None:
                    await owner.environment.stop()
                await owner.handle.release()
                del self.owners[task_id]
        self.locks.pop(task_id, None)

    async def close(self):
        await asyncio.gather(*(self.finish(key) for key in tuple(self.owners)))
