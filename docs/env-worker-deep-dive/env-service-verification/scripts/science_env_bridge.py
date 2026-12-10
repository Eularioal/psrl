"""Adapt native RLinf engines to acknowledged Env ownership and portable requests."""

import asyncio
import copy
import json
import time
import uuid
from contextlib import suppress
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
            with suppress(ConnectionError):
                await writer.wait_closed()


async def dispatch_until_disconnect(reader, dispatch, request):
    """Cancel request work when its caller leaves, retaining bounded cleanup."""
    operation = asyncio.create_task(dispatch(request))
    disconnected = asyncio.create_task(reader.read(1))
    try:
        done, _ = await asyncio.wait({operation, disconnected}, return_when=asyncio.FIRST_COMPLETED)
        if operation in done:
            return await operation
        operation.cancel()
        _, pending = await asyncio.wait({operation}, timeout=30)
        if pending:
            raise TimeoutError("Disconnected request did not finish cancellation within 30 seconds.")
        await asyncio.gather(operation, return_exceptions=True)
        return None
    finally:
        disconnected.cancel()
        await asyncio.gather(disconnected, return_exceptions=True)
        if not operation.done():
            operation.cancel()
            operation.add_done_callback(lambda task: None if task.cancelled() else task.exception())


async def unix_server(path, dispatch):
    path = Path(path)
    if path.exists():
        raise RuntimeError(f"Control socket already exists: {str(path)!r}.")

    async def handle(reader, writer):
        try:
            try:
                request = json.loads(await asyncio.wait_for(reader.readline(), 10))
                if request.get("method", "tool") in ("generate", "tool"):
                    result = await dispatch_until_disconnect(reader, dispatch, request)
                    if result is None:
                        return
                else:
                    # Ownership and weight transitions finish even if their caller disconnects.
                    result = await dispatch(request)
            except Exception as error:
                result = {"error": repr(error)}
            with suppress(ConnectionError):
                writer.write(json.dumps(result, allow_nan=False).encode() + b"\n")
                await writer.drain()
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    server = await asyncio.start_unix_server(handle, path=path, limit=4 * 1024 * 1024)
    path.chmod(0o600)
    return server


class TokenVocabulary:
    """Constrain generation to tokenizer IDs rather than padded model output rows."""

    def __init__(self, tokenizer):
        self.ids = sorted(set(tokenizer.get_vocab().values()))
        if not self.ids or any(type(token) is not int or token < 0 for token in self.ids):
            raise ValueError("Tokenizer vocabulary must contain nonnegative integer IDs.")
        self.members = frozenset(self.ids)

    def validate(self, tokens, phase):
        for index, token in enumerate(tokens):
            if type(token) is not int or token not in self.members:
                raise ValueError(
                    f"Invalid {phase} token {token!r} at position {index!r}. "
                    f"Tokenizer defines {len(self.ids)!r} IDs through {self.ids[-1]!r}."
                )

    def constrain(self, params):
        if params.allowed_token_ids is None:
            params.allowed_token_ids = self.ids
        else:
            self.validate(params.allowed_token_ids, "allowed")
            if not params.allowed_token_ids:
                raise ValueError("Allowed token IDs must be nonempty.")
        return params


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
        self.streams = {}
        self.migration_requested = False
        self.token_vocabulary = None
        self.failure = None
        self.unconfirmed_requests = {}
        self.stream_cleanup_timeout_s = 10

    async def is_sleeping(self):
        return self.sleeping

    async def collective_rpc(self, method):
        return await self.worker._async_engine.collective_rpc(method)

    async def dispatch(self, request):
        self.ensure_healthy()
        method = request["method"]
        if method == "status":
            return {"ready": self.ready, "version": self.version, "sleeping": self.sleeping,
                    "load": self.requests, "requests": [
                        {k: v for k, v in row.items() if k not in ("task", "started", "cancel_signal")}
                        | {"elapsed_s": time.monotonic() - row["started"]} for row in self.streams.values()
                    ], **self.env_control_status()}
        if method == "state":
            if request["state"] == "resident":
                self.migration_requested = False
            await self.set_env_partition_state(request["state"])
            return {"ok": True}
        if method == "sleep":
            if self.requests or self.streams or self.unconfirmed_requests:
                raise RuntimeError("Engine still has generation requests.")
            try:
                async with self._gpu_control.operation(retirement=True):
                    await self.worker._async_engine.collective_rpc("sleep", kwargs={"level": 1})
                    self.sleeping = True
            except BaseException as error:
                await self.quarantine("sleep", error)
                raise
            return {"ok": True, "version": self.version}
        if method == "wake":
            try:
                async with self._gpu_control.operation():
                    await self.worker._async_engine.collective_rpc("wake_up")
                    await self.worker._async_engine.reset_prefix_cache()
                    self.sleeping = False
            except BaseException as error:
                await self.quarantine("wake", error)
                raise
            return {"ok": True, "version": self.version}
        if method == "migrate":
            if self._gpu_control.partition_state != "draining_shared":
                raise RuntimeError("Migration requires closed central generation admission.")
            self.migration_requested = True
            count = len(self.streams)
            for row in tuple(self.streams.values()):
                row["migrating"] = True
                row["cancel_signal"].set()
                row["task"].cancel()
            return {"requested": count, "version": self.version}
        if method == "generate":
            if (not self.ready or self.sleeping
                    or self._gpu_control.partition_state not in ("resident", "draining_shared")):
                raise RuntimeError("Generation reached an unavailable engine.")
            version = self.version
            if request.get("expected_version", version) != version:
                raise RuntimeError("Generation requested a different policy version before admission.")
            if self.migration_requested:
                return {"tokens": [], "finished": False, "version": version, "rank": self.worker._rank}
            self.requests += 1
            try:
                if self.token_vocabulary is None:
                    self.token_vocabulary = TokenVocabulary(self.worker._tokenizer)
                self.validate_tokens(request["ids"], "input", request)
                params = self.token_vocabulary.constrain(copy.deepcopy(self.worker._sampling_params))
                remaining = request["remaining"]
                if type(remaining) is not int or remaining <= 0 or not request["ids"]:
                    raise ValueError("Generation requires a nonempty prompt and positive integer token budget.")
                limit = self.worker._cfg.runner.seq_length
                available = limit - len(request["ids"])
                if available <= 0:
                    raise ValueError(f"Prompt has {len(request['ids'])!r} tokens with context limit {limit!r}.")
                params.max_tokens = min(remaining, available)
                if params.max_tokens != remaining:
                    self.record_boundary("context_budget_clamped", request=request,
                                         requested_tokens=remaining, allowed_tokens=params.max_tokens)
                params.min_tokens = min(getattr(params, "min_tokens", 0), params.max_tokens)
                if request.get("migration_enabled", False):
                    result = await self.generate_stream(request, params, version)
                    self.validate_tokens(result["tokens"], "output", request)
                    return result
                try:
                    result = (await self.worker.generate(input_ids=request["ids"], sampling_params=params))[0]
                    await self.check_version(version)
                except BaseException as error:
                    await self.quarantine("ordinary_generation", error)
                    raise
                if result is None:
                    return {"tokens": [], "finished": False, "version": version, "rank": self.worker._rank}
                item = result.outputs[0]
                self.validate_tokens(list(item.token_ids), "output", request)
                return {"tokens": list(item.token_ids), "finished": item.finish_reason not in (None, "abort"),
                        "version": version, "rank": self.worker._rank}
            finally:
                self.requests -= 1
        raise ValueError(f"Unknown engine bridge method {method!r}.")

    def ensure_healthy(self):
        if self.failure is not None:
            raise RuntimeError(f"Engine is quarantined after an unconfirmed failure: {self.failure!r}.")

    def record_boundary(self, event, **fields):
        path = Path(self.worker._cfg.science.output) / f"generation-boundaries-rank-{self.worker._rank}.jsonl"
        with path.open("a") as log:
            log.write(json.dumps(dict(at=time.time(), event=event, rank=self.worker._rank,
                                      version=self.version, **fields)) + "\n")

    async def quarantine(self, identity, error):
        self.ready = False
        self._gpu_weights_valid = False
        self.failure = self.failure or repr(error)
        self.unconfirmed_requests[identity] = repr(error)
        await self.set_env_partition_state("quarantined")
        self.record_boundary("engine_quarantined", identity=identity, error=repr(error))

    async def check_version(self, expected):
        if self.version != expected:
            error = RuntimeError("Weights changed during an admitted generation.")
            await self.quarantine("weight_version", error)
            raise error

    async def await_stream(self, task, record):
        signal = asyncio.create_task(record["cancel_signal"].wait())
        try:
            done, _ = await asyncio.wait({task, signal}, return_when=asyncio.FIRST_COMPLETED)
            if task in done:
                await task
        finally:
            signal.cancel()
            await asyncio.gather(signal, return_exceptions=True)

    async def finish_stream(self, identity, task):
        if not task.done() and not task.cancelling():
            task.cancel()
        try:
            _, pending = await asyncio.wait({task}, timeout=self.stream_cleanup_timeout_s)
            if pending:
                raise TimeoutError("Generation consumer did not acknowledge cancellation.")
            if not task.cancelled():
                error = task.exception()
                if error is not None:
                    raise error
            async with asyncio.timeout(self.stream_cleanup_timeout_s):
                await self.worker._async_engine.abort(identity)
        except BaseException as error:
            await self.quarantine(identity, error)
            raise
        finally:
            self.streams.pop(identity, None)
            if not task.done():
                task.add_done_callback(lambda completed: None if completed.cancelled() else completed.exception())

    def validate_tokens(self, tokens, phase, request):
        try:
            self.token_vocabulary.validate(tokens, phase)
        except ValueError as error:
            path = Path(self.worker._cfg.science.output) / f"invalid-tokens-rank-{self.worker._rank}.jsonl"
            with path.open("a") as log:
                log.write(json.dumps(dict(
                    at=time.time(), phase=phase, rank=self.worker._rank, version=self.version,
                    request=request, tokens=list(tokens), error=str(error),
                )) + "\n")
            raise

    async def generate_stream(self, request, params, version):
        from vllm.sampling_params import RequestOutputKind

        params.output_kind = RequestOutputKind.CUMULATIVE
        identity = "env-" + uuid.uuid4().hex
        record = {"started": time.monotonic(), "prompt_tokens": len(request["ids"]),
                  "max_tokens": params.max_tokens, "generated_tokens": 0, "migrating": False}
        latest = None

        async def consume():
            nonlocal latest
            async for output in self.worker._async_engine.generate(
                prompt={"prompt_token_ids": request["ids"]}, sampling_params=params, request_id=identity,
            ):
                latest = output.outputs[0]
                record["generated_tokens"] = len(latest.token_ids)

        task = asyncio.create_task(consume())
        record["task"] = task
        record["cancel_signal"] = asyncio.Event()
        self.streams[identity] = record
        try:
            try:
                await self.await_stream(task, record)
            except asyncio.CancelledError:
                if not record["migrating"]:
                    raise
            await self.check_version(version)
            return {"tokens": list(latest.token_ids) if latest else [],
                    "finished": latest is not None and latest.finish_reason not in (None, "abort"),
                    "version": version, "rank": self.worker._rank, "migrated": record["migrating"]}
        finally:
            await self.finish_stream(identity, task)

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
