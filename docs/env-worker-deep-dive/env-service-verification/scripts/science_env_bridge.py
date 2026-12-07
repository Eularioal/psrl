"""Adapt native RLinf engines to acknowledged Env ownership and portable requests."""

import asyncio
import copy
import json
import time
from pathlib import Path

from psrl.workers.gen.gpu_handoff import GpuControlGate, GpuHandoffMixin


async def rpc(path, method, timeout=1200, **payload):
    async with asyncio.timeout(timeout):
        reader, writer = await asyncio.open_unix_connection(path, limit=4 * 1024 * 1024)
        try:
            writer.write(json.dumps({"method": method, **payload}).encode() + b"\n")
            await writer.drain()
            reply = json.loads(await reader.readline())
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply
        finally:
            writer.close()
            await writer.wait_closed()


async def unix_server(path, dispatch):
    path = Path(path)
    if path.exists():
        raise RuntimeError(f"Control socket already exists: {str(path)!r}.")

    async def handle(reader, writer):
        try:
            request = json.loads(await asyncio.wait_for(reader.readline(), 10))
            result = await dispatch(request)
        except Exception as error:
            result = {"error": repr(error)}
        try:
            writer.write(json.dumps(result, allow_nan=False).encode() + b"\n")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_unix_server(handle, path=path, limit=4 * 1024 * 1024)
    path.chmod(0o600)
    return server


class NativeEngineBridge(GpuHandoffMixin):
    """Reuse the production control gate while retaining native training synchronization."""

    def __init__(self, worker):
        self.worker = worker
        self._gpu_control = GpuControlGate()
        self._gpu_weights_valid = False
        self._gpu_sync_active = False
        self.sleeping = False
        self.ready = False
        self.version = 0
        self.engine = self
        self.requests = 0

    async def is_sleeping(self):
        return self.sleeping

    async def collective_rpc(self, method):
        return await self.worker._async_engine.collective_rpc(method)

    async def dispatch(self, request):
        method = request["method"]
        if method == "status":
            return {"ready": self.ready, "version": self.version, "sleeping": self.sleeping,
                    "load": self.requests, **self.env_control_status()}
        if method == "state":
            await self.set_env_partition_state(request["state"])
            return {"ok": True}
        if method == "sleep":
            if self.requests:
                raise RuntimeError("Engine still has generation requests.")
            async with self._gpu_control.operation(retirement=True):
                await self.worker._async_engine.collective_rpc("sleep", kwargs={"level": 1})
                self.sleeping = True
            return {"ok": True, "version": self.version}
        if method == "wake":
            async with self._gpu_control.operation():
                await self.worker._async_engine.collective_rpc("wake_up")
                await self.worker._async_engine.reset_prefix_cache()
                self.sleeping = False
            return {"ok": True, "version": self.version}
        if method == "generate":
            if (not self.ready or self.sleeping
                    or self._gpu_control.partition_state not in ("resident", "draining_shared")):
                raise RuntimeError("Generation reached an unavailable engine.")
            self.requests += 1
            try:
                params = copy.deepcopy(self.worker._sampling_params)
                params.max_tokens = request["remaining"]
                result = (await self.worker.generate(input_ids=request["ids"], sampling_params=params))[0]
                if result is None:
                    return {"tokens": [], "finished": False}
                item = result.outputs[0]
                return {"tokens": list(item.token_ids), "finished": item.finish_reason not in (None, "abort"),
                        "version": self.version, "rank": self.worker._rank}
            finally:
                self.requests -= 1
        raise ValueError(f"Unknown engine bridge method {method!r}.")

    async def start(self):
        from psrl.workers.env_service.control_rpc import start_control_service

        config = self.worker._cfg.science
        path = f"{config.socket}.engine{self.worker._rank}"
        self.server = await unix_server(path, self.dispatch)
        self.grpc, self.control, descriptor = await start_control_service(self, "replica", config.node_ip)
        folder = Path(config.output) / "model-endpoints"
        folder.mkdir(exist_ok=True)
        target = folder / f"{self.worker._rank}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"rank": self.worker._rank, "socket": path, "control": descriptor,
                                         "created_at": time.time()}))
        temporary.chmod(0o600)
        temporary.replace(target)
