"""Bounded reuse of environments with an explicit task reset contract."""

from __future__ import annotations

import asyncio
import time
import uuid
from builtins import BaseExceptionGroup
from collections import Counter
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Protocol


class ReusableEnvironment(Protocol):
    """Own admission and partial startup until physical teardown succeeds."""

    async def start(self) -> None: ...

    async def reset(self) -> None:
        """Confirm quiescence and remove task state before another borrower enters."""
        ...

    async def stop(self) -> None:
        """Delete owned containers before returning their host reservations."""
        ...


class PoolAdmissionDeferred(Exception):
    """Host capacity is busy, so retry idle reuse before another creation attempt."""


@dataclass
class _Slot:
    resource: ReusableEnvironment
    state: str = "creating"
    idle_since: float = 0.0


class EnvironmentPool:
    """
    Reuse compatible environments while retaining their resource ownership.

    Each pool belongs to one task reset protocol and one admission scope. The
    factory constructs an allocation-free owner whose `start` performs admission.
    Failed teardown occupies capacity until a later `close` retries it.

    Args:
        factory: Construct an owner using a stable, unique slot identity.
        max_size: Maximum resident owners, including startup and failed cleanup.
        warm_size: Optional initial count, independent of subsequent growth.
        creation_parallelism: Maximum simultaneous startup operations.
        late_bind: Defer assigning new containers until startup capacity is available so a
            waiting session can use a returned, reset container in the meantime.
        first_ready: Let the pool own in-flight starts. Any waiter can take a reset
            resource even while a new one is being built. Implies late binding.
        operation_timeout_s: Deadline for each startup, reset and teardown.
    """

    def __init__(
        self,
        factory: Callable[[str], ReusableEnvironment],
        *,
        max_size: int,
        warm_size: int = 0,
        creation_parallelism: int = 2,
        late_bind: bool = False,
        first_ready: bool = False,
        operation_timeout_s: float = 120,
    ):
        if max_size < 1 or not 0 <= warm_size <= max_size or creation_parallelism < 1:
            raise ValueError("Pool sizes and creation parallelism must be valid positive bounds.")
        if operation_timeout_s <= 0:
            raise ValueError("Lifecycle operations require a positive timeout.")
        self.factory = factory
        self.max_size = max_size
        self.warm_size = warm_size
        self.operation_timeout_s = operation_timeout_s
        self._first_ready = first_ready
        self._waiting = 0
        self._start_errors: list[BaseException] = []
        self._start_bound = creation_parallelism if late_bind or first_ready else max_size
        self._creation = asyncio.Semaphore(creation_parallelism)
        self._changed = asyncio.Condition()
        self._slots: dict[str, _Slot] = {}
        self._maintenance: set[asyncio.Task] = set()
        self._closed = False

    def snapshot(self) -> dict[str, int]:
        """Return counts on the owning event loop, including quarantined owners."""
        return dict(Counter(slot.state for slot in self._slots.values()))

    def _track(self, operation):
        task = asyncio.create_task(operation)
        self._maintenance.add(task)

        def completed(done):
            self._maintenance.discard(done)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(completed)
        return task

    async def _owned(self, operation):
        return await asyncio.shield(self._track(operation))

    async def _stop(self, key: str) -> None:
        slot = self._slots[key]
        try:
            async with asyncio.timeout(self.operation_timeout_s):
                await slot.resource.stop()
        except BaseException:
            async with self._changed:
                slot.state = "quarantined"
                self._changed.notify_all()
            raise
        else:
            async with self._changed:
                del self._slots[key]
                self._changed.notify_all()

    async def _retire(self, key: str) -> None:
        async with self._changed:
            self._slots[key].state = "deleting"
            self._changed.notify_all()
        await self._stop(key)

    async def _acquire(self) -> tuple[str, ReusableEnvironment]:
        while True:
            try:
                return await self._claim_and_start()
            except PoolAdmissionDeferred:
                async with self._changed:
                    if self._closed or any(slot.state == "idle" for slot in self._slots.values()):
                        continue
                    try:
                        await asyncio.wait_for(self._changed.wait(), timeout=0.25)
                    except TimeoutError:
                        pass

    async def _prepare_idle(self, key: str) -> None:
        """Publish only reset resources. A timed-out waiter never owns this task."""
        slot = self._slots[key]
        try:
            async with self._creation:
                async with asyncio.timeout(self.operation_timeout_s):
                    await slot.resource.start()
                    await slot.resource.reset()
        except BaseException as error:
            try:
                await self._retire(key)
            except BaseException as cleanup_error:
                cleanup_error.add_note(f"Startup also failed: {error!r}")
                error = cleanup_error
            async with self._changed:
                self._start_errors.append(error)
                self._changed.notify_all()
        else:
            async with self._changed:
                slot.idle_since = time.monotonic()
                slot.state = "idle"
                self._changed.notify_all()

    async def _claim_ready(self) -> tuple[str, ReusableEnvironment]:
        async with self._changed:
            self._waiting += 1
            try:
                while True:
                    if self._closed:
                        raise RuntimeError("Environment pool is closed.")
                    if self._start_errors:
                        raise self._start_errors.pop(0)
                    for key, slot in self._slots.items():
                        if slot.state == "idle":
                            slot.state = "busy"
                            return key, slot.resource
                    starting = sum(slot.state == "creating" for slot in self._slots.values())
                    if len(self._slots) < self.max_size and starting < min(self._waiting, self._start_bound):
                        key = "env-pool-" + uuid.uuid4().hex
                        self._slots[key] = _Slot(self.factory(key))
                        self._track(self._prepare_idle(key))
                    await self._changed.wait()
            finally:
                self._waiting -= 1

    async def _claim_and_start(self) -> tuple[str, ReusableEnvironment]:
        if self._first_ready:
            return await self._claim_ready()
        async with self._changed:
            while True:
                if self._closed:
                    raise RuntimeError("Environment pool is closed.")
                for key, slot in self._slots.items():
                    if slot.state == "idle":
                        slot.state = "busy"
                        return key, slot.resource
                # Waiters without a startup permit can reuse a returned owner.
                # The condition also protects this count until the new slot exists.
                if len(self._slots) < self.max_size and sum(
                    s.state == "creating" for s in self._slots.values()
                ) < self._start_bound:
                    key = "env-pool-" + uuid.uuid4().hex
                    slot = _Slot(self.factory(key))
                    self._slots[key] = slot
                    break
                await self._changed.wait()
        try:
            async with self._creation:
                async with asyncio.timeout(self.operation_timeout_s):
                    await slot.resource.start()
                    await slot.resource.reset()
            async with self._changed:
                if self._closed:
                    raise RuntimeError("Environment pool closed during startup.")
                slot.state = "busy"
                self._changed.notify_all()
            return key, slot.resource
        except BaseException as error:
            try:
                await self._owned(self._retire(key))
            except BaseException as cleanup_error:
                error.add_note(f"Pool cleanup also failed: {cleanup_error!r}.")
            raise

    async def _return(self, key: str) -> None:
        slot = self._slots[key]
        async with self._changed:
            slot.state = "resetting"
        try:
            async with asyncio.timeout(self.operation_timeout_s):
                await slot.resource.reset()
        except BaseException as error:
            try:
                await self._retire(key)
            except BaseException as cleanup_error:
                error.add_note(f"Pool cleanup also failed: {cleanup_error!r}.")
            raise
        async with self._changed:
            retire = self._closed
            slot.state = "deleting" if retire else "idle"
            slot.idle_since = time.monotonic()
            self._changed.notify_all()
        if retire:
            await self._stop(key)

    @asynccontextmanager
    async def session(self, *, timeout_s: float = 120) -> AsyncIterator[ReusableEnvironment]:
        """Borrow exclusively through task completion, then reset or retire on failure."""
        async with asyncio.timeout(timeout_s):
            key, resource = await self._acquire()
        try:
            yield resource
        except BaseException as error:
            try:
                await self._owned(self._retire(key))
            except BaseException as cleanup_error:
                error.add_note(f"Pool cleanup also failed: {cleanup_error!r}.")
            raise
        else:
            await self._owned(self._return(key))

    async def warm(self, *, timeout_s: float = 120) -> None:
        """Prepare the configured initial count within one bounded startup phase."""
        from contextlib import AsyncExitStack

        async with AsyncExitStack() as stack:
            async with asyncio.timeout(timeout_s):
                for _ in range(self.warm_size):
                    await stack.enter_async_context(self.session(timeout_s=timeout_s))

    async def trim_idle(self, *, idle_seconds: float = 60) -> None:
        """Reclaim idle host reservations when the caller observes a quieter phase."""
        async with self._changed:
            now = time.monotonic()
            keys = [
                key
                for key, slot in self._slots.items()
                if slot.state == "idle" and now - slot.idle_since >= idle_seconds
            ]
            for key in keys:
                self._slots[key].state = "deleting"
        results = await asyncio.gather(*(self._owned(self._stop(key)) for key in keys), return_exceptions=True)
        errors = [result for result in results if isinstance(result, BaseException)]
        if errors:
            raise BaseExceptionGroup("Idle environment cleanup failed.", errors)

    async def close(self, *, timeout_s: float = 120) -> None:
        """Drain borrowers and delete owners, retaining failed deletions for retry."""
        async with asyncio.timeout(timeout_s):
            async with self._changed:
                self._closed = True
                self._changed.notify_all()
                await self._changed.wait_for(
                    lambda: all(slot.state in {"idle", "quarantined"} for slot in self._slots.values())
                )
                keys = list(self._slots)
                for key in keys:
                    self._slots[key].state = "deleting"
            results = await asyncio.gather(*(self._owned(self._stop(key)) for key in keys), return_exceptions=True)
            errors = [result for result in results if isinstance(result, BaseException)]
            errors.extend(error for error in self._start_errors if not isinstance(error, PoolAdmissionDeferred))
            self._start_errors.clear()
            if errors:
                raise BaseExceptionGroup("Environment pool cleanup failed.", errors)


class ManagedEnvironmentSlot:
    """
    Keep one Env lease and managed backend across compatible structured tasks.

    `reset_task` must validate the task's process and filesystem reset protocol.
    Callers retain artifacts before returning the slot. GPU reservations remain
    command scoped while CPU, RAM and container ownership last until `stop`.
    """

    def __init__(self, slot_id, *, client, demand, build_environment, reset_task):
        self.slot_id = slot_id
        self.client = client
        self.demand = demand
        self.build_environment = build_environment
        self.reset_task = reset_task
        self.handle = None
        self.environment = None

    async def start(self):
        from psrl.workers.env_service.client import EnvAdmissionTimeout

        try:
            self.handle = await self.client.acquire(self.slot_id, self.demand, max_wait_s=0)
        except EnvAdmissionTimeout as error:
            raise PoolAdmissionDeferred() from error
        if self.demand.needs_gpu and self.handle.lease.gpu_reservation != "command":
            raise ValueError("Reusable GPU tool slots require command reservations.")
        self.environment = self.build_environment(self.slot_id, self.handle.lease)
        await self.environment.start()

    async def reset(self):
        await self.environment.finish_gpu_jobs()
        await self.environment.wait_for_gpu_return()
        await self.reset_task(self.environment)
        await self.environment.wait_for_gpu_return()
        self.environment.reset_gpu_observations()

    async def stop(self):
        if self.environment is not None:
            await self.environment.stop()
        if self.handle is not None:
            await self.handle.release()
