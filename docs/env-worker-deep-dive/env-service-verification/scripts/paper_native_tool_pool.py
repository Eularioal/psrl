"""Resize native RLinf tool groups while retaining pending Science requests."""

import asyncio

from paper_schedule_execution import Continuation


class NativeToolPoolEndpoint:
    """Keep a fixed sandbox budget while a factory changes physical GPU placement."""

    def __init__(self, factory, verify_release, *, slots, versions, wait_timeout_s=1200):
        if slots < 1 or set(versions) != {"model", "code", "data"} or not all(versions.values()):
            raise ValueError("The native tool pool requires a fixed slot budget and three version identities.")
        self.factory = factory
        self.verify_release = verify_release
        self.slots = slots
        self.versions = dict(versions)
        self.wait_timeout_s = wait_timeout_s
        self.condition = asyncio.Condition()
        self.accepting = False
        self.group = None
        self.devices = ()
        self.busy = set()
        self.pending = {}
        self.completed = {}
        self.cancelled = set()
        self.failure = None
        self.release_record = set()

    async def execute(self, payload):
        key = (payload["task_id"], payload["mode"])
        async with self.condition:
            if key in self.completed:
                return self.completed[key]
            if key in self.pending:
                raise ValueError("A Science command is already pending in the native tool pool.")
            self.pending[key] = dict(payload)
            try:
                async with asyncio.timeout(self.wait_timeout_s):
                    await self.condition.wait_for(
                        lambda: self.failure is not None or (self.accepting and len(self.busy) < self.slots)
                    )
                if self.failure is not None:
                    raise RuntimeError(
                        "The native tool pool is quarantined after a command failure."
                    ) from self.failure
                rank = next(rank for rank in range(self.slots) if rank not in self.busy)
                self.busy.add(rank)
                # Select and submit synchronously because `execute_on` mutates the group proxy.
                handle = self.group.execute_on(rank).execute_science(payload)
            except BaseException as error:
                if isinstance(error, asyncio.CancelledError):
                    self.cancelled.add(key)
                self.pending.pop(key)
                if "rank" in locals():
                    self.busy.discard(rank)
                self.condition.notify_all()
                raise
        task = asyncio.create_task(asyncio.to_thread(handle.wait))
        cancelled = False
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
            result = task.result()
            if not isinstance(result, list) or len(result) != 1:
                raise RuntimeError("Native tool RPC must return exactly one worker result.")
            self.completed[key] = result[0]
            if cancelled:
                raise asyncio.CancelledError
            return result[0]
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            self.failure = error
            raise
        finally:
            async with self.condition:
                self.busy.discard(rank)
                self.pending.pop(key)
                self.condition.notify_all()

    async def quiesce(self):
        async with self.condition:
            self.accepting = False
            await self.condition.wait_for(lambda: not self.busy)
            if self.failure is not None:
                raise RuntimeError("A failed command prevents safe native tool migration.") from self.failure
            payload = {key: dict(value) for key, value in self.pending.items()}
            return Continuation(
                "tool",
                self.versions["model"],
                self.versions["code"],
                self.versions["data"],
                tuple(f"{task}/{mode}" for task, mode in payload),
                payload,
            )

    async def offload(self):
        async with self.condition:
            if self.accepting or self.busy:
                raise RuntimeError("Native tool workers must finish commands before offload.")
        if self.group is not None:
            await asyncio.to_thread(self.group.stop_science().wait)
            await asyncio.to_thread(self.group._close)
            self.group = None
        self.release_record = set(await self.verify_release(self.devices))

    async def released_devices(self):
        return set(self.release_record)

    async def onload(self, devices, state):
        if self.group is not None or self.busy or self.accepting:
            raise RuntimeError("Native tool onload requires a drained and offloaded group.")
        if not devices or len(set(devices)) != len(devices) or len(devices) > self.slots:
            raise ValueError("Each assigned GPU requires at least one slot within the fixed sandbox budget.")
        if (state.model_version, state.code_version, state.data_version) != tuple(
            self.versions[name] for name in ("model", "code", "data")
        ):
            raise ValueError("Native tool state versions do not match the target pool.")
        mapping = tuple(devices[rank % len(devices)] for rank in range(self.slots))
        self.group = await self.factory(mapping)
        self.devices = tuple(devices)
        self.release_record = set()

    async def resume(self, state):
        async with self.condition:
            if self.group is None or self.failure is not None:
                raise RuntimeError("Native tool workers are not ready to resume.")
            if any(
                key not in self.pending and key not in self.completed and key not in self.cancelled
                for key in state.payload
            ):
                raise RuntimeError("A pending Science command lost its continuation during migration.")
            self.accepting = True
            self.condition.notify_all()
