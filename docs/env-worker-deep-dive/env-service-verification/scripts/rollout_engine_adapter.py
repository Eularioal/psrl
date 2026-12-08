"""Read actual scheduler utilization without changing request order or model kernels."""

import time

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
                service_started_at=started, service_finished_at=time.time(), service_input_tokens=len(request["ids"])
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
