"""Reuse compatible containers per resumable command while serializing each task."""

import asyncio
import math
from dataclasses import dataclass, field


@dataclass
class _TaskLane:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


class CommandToolPool:
    """
    Borrow a compatible environment only while a trusted tool command is running.

    The adapter restores all task state from task-owned artifacts on each call.
    Its pool reset preserves those artifacts and removes transient container state.
    Calls with the same task key serialize through execution and pool cleanup.
    """

    def __init__(self, pool):
        self.pool = pool
        self._lanes = {}
        self._operations = set()

    def _require_ready(self):
        if self.pool.snapshot().get("quarantined", 0):
            raise RuntimeError("Command pool has quarantined resources requiring verified cleanup.")

    async def run(self, task_key, operation, *, wait_timeout_s=120, execution_timeout_s=300):
        """Run one command with bounded admission and cancellation-owned cleanup."""
        if not isinstance(task_key, str) or not task_key:
            raise ValueError("A resumable tool command requires a nonempty task key.")
        if not all(math.isfinite(value) and 0 < value <= 3600 for value in (wait_timeout_s, execution_timeout_s)):
            raise ValueError("Tool command budgets must be finite and between zero and 3600 seconds.")
        work = asyncio.create_task(self._run(task_key, operation, wait_timeout_s, execution_timeout_s))
        self._operations.add(work)

        def completed(done):
            self._operations.discard(done)
            if not done.cancelled():
                done.exception()

        work.add_done_callback(completed)
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            work.cancel()
            try:
                await asyncio.shield(work)
            except BaseException:
                pass
            raise

    async def _run(self, task_key, operation, wait_timeout_s, execution_timeout_s):
        lane = self._lanes.setdefault(task_key, _TaskLane())
        lane.users += 1
        acquired = False
        deadline = asyncio.get_running_loop().time() + wait_timeout_s
        try:
            async with asyncio.timeout_at(deadline):
                await lane.lock.acquire()
                acquired = True
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise TimeoutError("Tool command admission deadline expired.")
            self._require_ready()
            async with self.pool.session(timeout_s=remaining) as resource:
                self._require_ready()
                async with asyncio.timeout(execution_timeout_s):
                    return await operation(resource)
        finally:
            if acquired:
                lane.lock.release()
            lane.users -= 1
            if lane.users == 0:
                del self._lanes[task_key]
