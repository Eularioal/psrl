"""Read actual scheduler utilization without changing request order or model kernels."""

import asyncio
import hashlib
import json
import time
import uuid

from science_env_bridge import NativeEngineBridge


class MeasuredEngineBridge(NativeEngineBridge):
    def __init__(self, worker):
        super().__init__(worker)
        self.last_stat = None
        self.last_stat_at = None

    async def dispatch(self, request):
        started = time.time()
        result = await super().dispatch(request)
        if request["method"] == "generate":
            result.update(
                service_started_at=started,
                service_finished_at=time.time(),
                service_input_tokens=len(request["ids"]),
                input_sha256=hashlib.sha256(json.dumps(request["ids"]).encode()).hexdigest(),
            )
        if request["method"] == "status":
            if self.worker._async_engine is None:
                return {**result, "ready": False, "closed": True, "kv": None}
            loggers = [logger for group in self.worker._async_engine.stat_loggers for logger in group]
            stats = [logger.last_scheduler_stats for logger in loggers if hasattr(logger, "last_scheduler_stats")]
            if len(stats) != 1:
                raise RuntimeError("Resource scheduling requires one real vLLM scheduler observation per replica.")
            stat = stats[0]
            if stat is not self.last_stat:
                self.last_stat, self.last_stat_at = stat, time.monotonic()
            kv = float(stat.gpu_cache_usage) if stat.num_running_reqs else 0.0
            if self.requests and (not stat.num_running_reqs or time.monotonic() - self.last_stat_at > 3):
                kv = None
            result.update(kv=kv, running=stat.num_running_reqs, waiting=stat.num_waiting_reqs, measured_at=time.time())
        return result

    async def generate_stream(self, request, params, version):
        """Preserve request progress through real engine abort and cross-device continuation."""
        from vllm.sampling_params import RequestOutputKind

        params.output_kind = RequestOutputKind.CUMULATIVE
        if request.get("probe_min_tokens"):
            params.min_tokens = params.max_tokens
        identity = f"dynarl/{request['completed_tools']}/{uuid.uuid4().hex}"
        record = dict(
            started=time.monotonic(),
            prompt_tokens=len(request["ids"]),
            max_tokens=request["remaining"],
            generated_tokens=0,
            migrating=False,
        )
        latest = None

        async def consume():
            nonlocal latest
            async for output in self.worker._async_engine.generate(
                prompt={"prompt_token_ids": request["ids"]}, sampling_params=params, request_id=identity
            ):
                latest = output.outputs[0]
                record["generated_tokens"] = len(latest.token_ids)

        task = asyncio.create_task(consume())
        record["task"] = task
        self.streams[identity] = record
        try:
            try:
                await task
            except asyncio.CancelledError:
                if not record["migrating"]:
                    raise
            if self.version != version:
                raise RuntimeError("Weights changed during a migrated generation request.")
            return dict(
                tokens=list(latest.token_ids) if latest else [],
                finished=latest is not None and latest.finish_reason not in (None, "abort"),
                version=version,
                rank=self.worker._rank,
                migrated=record["migrating"],
            )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await self.worker._async_engine.abort(identity)
            self.streams.pop(identity, None)
