"""Run formal Env admission and native model controls on a shared Science protocol."""

import argparse
import asyncio
import importlib.util
import json
import os
import signal
import time
import uuid
from pathlib import Path

from science_command_service import ScienceCommandService
from science_env_bridge import rpc, unix_server
from science_tool_jobs import ScienceToolJobs


class CommonEnvService:
    def __init__(self, settings, router):
        import psrl

        path = Path(psrl.__file__).parent / "workers/gen/rollout_coordination/env_partition.py"
        spec = importlib.util.spec_from_file_location("science_production_partition", path)
        policy_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(policy_module)

        self.settings = settings
        self.router = router
        self.tools = ScienceCommandService(settings)
        self.tool_jobs = ScienceToolJobs(self.dispatch)
        self.endpoints = {}
        self.states = {}
        self.loads = {0: 0, 1: 0}
        self.backlog = 0
        self.ready = asyncio.Event()
        self.change = asyncio.Lock()
        self.events = []
        self.arrivals = {}
        self.barriers = {}
        self.version = 0
        self.finished_version = 0
        self.bound = False
        self.failed = None
        self.policy = policy_module.PartitionPolicy({
            "interval_s": 1, "min_replicas": 1, "request_capacity": 8,
            "shrink_fraction": 0.75, "restore_fraction": 0.9,
            "shrink_window_s": 10, "restore_window_s": 2, "cooldown_s": 10,
            "independent_idle_history": True,
        })

    def save(self):
        target = Path(self.settings["output"]) / "env-control.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"events": self.events, "states": self.states,
                                         "version": self.version, "error": self.failed,
                                         "tool_jobs": self.tool_jobs.events}, indent=2))
        temporary.replace(target)

    async def engine(self, rank, method, **payload):
        return await rpc(self.endpoints[rank]["socket"], method, **payload)

    async def role(self, rank, role, engine_role=None):
        await self.router.set_partition_unit_state.remote(f"gpu-{rank + 1}", role)
        await self.engine(rank, "state", state=engine_role or role)
        self.states[rank] = role
        self.events.append({"at": time.time(), "rank": rank, "state": role})
        self.save()

    async def transition(self, rank, action):
        try:
            async with asyncio.timeout(360):
                if action == "borrow":
                    # Central admission closes before the first remote acknowledgement.
                    self.states[rank] = "draining_shared"
                    await self.role(rank, "draining_shared")
                    if self.settings.get("migration", {}).get("enabled") and self.loads[rank]:
                        from science_migration_policy import migration_decision

                        destination = next(i for i, state in self.states.items() if state == "resident")
                        source_status, target_status = await asyncio.gather(
                            self.engine(rank, "status"), self.engine(destination, "status")
                        )
                        decision = migration_decision(source_status, target_status, self.settings["migration"])
                        self.events.append({"at": time.time(), "migration_decision": decision, "rank": rank})
                        if decision["action"] == "migrate":
                            await self.engine(rank, "migrate")
                    while self.loads[rank]:
                        await asyncio.sleep(0.05)
                    await self.role(rank, "draining", "retiring")
                    await self.engine(rank, "sleep")
                    physical = await self.router.verify_partition_sleep.remote(f"gpu-{rank + 1}", 8192)
                    await self.role(rank, "borrowed", "sleeping")
                    self.events.append({"at": time.time(), "rank": rank, "sleep_verified": physical})
                else:
                    await self.role(rank, "restoring")
                    reply = await self.engine(rank, "wake")
                    if reply["version"] != self.version:
                        raise RuntimeError("Restored inference weights have a different version.")
                    await self.role(rank, "resident")
            self.policy.changed()
        except BaseException:
            self.states[rank] = "quarantined"
            await self.router.set_partition_unit_state.remote(f"gpu-{rank + 1}", "quarantined")
            raise

    async def controller(self):
        from psrl.workers.env_service.control_rpc import ControlClient

        try:
            while True:
                await asyncio.sleep(1)
                folder = Path(self.settings["output"]) / "model-endpoints"
                if not self.endpoints:
                    files = [folder / f"{rank}.json" for rank in (0, 1)]
                    if not all(path.exists() for path in files):
                        continue
                    self.endpoints = {i: json.loads(p.read_text()) for i, p in enumerate(files)}
                statuses = await asyncio.gather(*(self.engine(i, "status") for i in (0, 1)))
                if not self.ready.is_set():
                    versions = {s["version"] for s in statuses}
                    if not all(s["ready"] for s in statuses) or len(versions) != 1:
                        continue
                    version = versions.pop()
                    if version <= self.finished_version:
                        continue
                    if self.settings["elastic"] and not self.bound:
                        for rank in (0, 1):
                            client = ControlClient(self.endpoints[rank]["control"], timeout_s=360)
                            profile = await self.router.bind_shared_rollout_gpu.remote(f"gpu-{rank + 1}", client)
                            self.events.append({"at": time.time(), "rank": rank, "sharing_profile": profile})
                        await self.router.configure_partition_commands.remote(self.settings["slots_per_gpu"])
                        self.bound = True
                    if version <= self.finished_version:
                        continue
                    self.version = version
                    self.states = {0: "resident", 1: "resident"}
                    if self.settings["elastic"]:
                        for rank in (0, 1):
                            await self.role(rank, "resident")
                    self.policy.invalidate()
                    if version > self.finished_version:
                        self.ready.set()
                if not self.settings["elastic"]:
                    continue
                async with self.change:
                    if not self.ready.is_set():
                        continue
                    active = [i for i, s in self.states.items() if s == "resident"]
                    borrowed = [i for i, s in self.states.items() if s == "borrowed"]
                    pressure = await self.router.partition_snapshot.remote()
                    demand = any(row["waiting"] or row["shared_active"] for row in pressure.values())
                    action = self.policy.observe(time.monotonic(), len(active), len(borrowed),
                                                 sum(self.loads.values()), self.backlog, demand)
                    self.events.append({"at": time.time(), "load": dict(self.loads), "backlog": self.backlog,
                                        "pressure": pressure, "action": action, "version": self.version})
                    self.save()
                    if action:
                        rank = min(active, key=lambda i: (self.loads[i], i)) if action == "borrow" else borrowed[0]
                        await self.transition(rank, action)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.failed = repr(error)
            self.ready.clear()
            self.save()
            raise

    async def generate(self, request):
        tokens = []
        version = None
        for handoff in range(3):
            self.backlog += 1
            rank = None
            try:
                async with asyncio.timeout(900):
                    while rank is None:
                        if self.failed:
                            raise RuntimeError(self.failed)
                        candidates = [i for i, s in self.states.items() if s == "resident" and self.loads[i] < 8]
                        if self.ready.is_set() and candidates:
                            if version is not None and version != self.version:
                                raise RuntimeError("A migrated request crossed a weight version barrier.")
                            version = self.version
                            rank = min(candidates, key=lambda i: (self.loads[i], i))
                            self.loads[rank] += 1
                        else:
                            await asyncio.sleep(0.02)
                self.backlog -= 1
                try:
                    result = await self.engine(
                        rank, "generate", ids=request["ids"] + tokens, remaining=request["remaining"] - len(tokens),
                        expected_version=version,
                        migration_enabled=self.settings.get("migration", {}).get("enabled", False),
                    )
                    if result.get("version") != version:
                        raise RuntimeError("Generation used a different policy version.")
                    if len(result["tokens"]) > request["remaining"] - len(tokens):
                        raise RuntimeError("Continuation exceeded its remaining token budget.")
                    tokens.extend(result["tokens"])
                    if result["finished"] or len(tokens) == request["remaining"]:
                        return {**result, "tokens": tokens, "finished": True, "handoffs": handoff}
                    self.events.append({"at": time.time(), "generation_handoff": rank,
                                        "tokens": len(tokens), "version": version})
                finally:
                    self.loads[rank] -= 1
            except BaseException:
                if rank is None:
                    self.backlog -= 1
                raise
        raise RuntimeError("Generation exhausted its bounded migration attempts.")

    async def barrier(self, rank, version):
        if rank not in (0, 1) or version != self.version:
            raise ValueError("Unexpected rollout barrier identity.")
        event = self.barriers.setdefault(version, asyncio.Event())
        arrived = self.arrivals.setdefault(version, set())
        arrived.add(rank)
        if len(arrived) == 2 and not event.is_set():
            self.ready.clear()
            self.finished_version = version
            async with self.change:
                if self.settings["elastic"]:
                    for replica, state in tuple(self.states.items()):
                        if state == "borrowed":
                            await self.transition(replica, "restore")
                    for replica in (0, 1):
                        await self.role(replica, "restoring")
                self.finished_version = version
                self.policy.invalidate()
                self.events.append({"at": time.time(), "barrier_version": version})
                self.save()
                event.set()
        async with asyncio.timeout(900):
            await event.wait()
        return {"ok": True}

    async def dispatch(self, request):
        if self.failed:
            raise RuntimeError(self.failed)
        if self.tools.warm_error:
            raise RuntimeError(self.tools.warm_error)
        method = request.get("method", "tool")
        if method == "tool_submit":
            return self.tool_jobs.submit(request)
        if method == "tool_status":
            return self.tool_jobs.status(request["key"])
        if method == "generate":
            return await self.generate(request)
        if method == "barrier":
            return await self.barrier(request["rank"], request["version"])
        if method == "finish":
            self.tool_jobs.finish(request["task_id"])
            await self.tools.finish(request["task_id"])
            return {"ok": True}
        if method == "tool":
            task = {"id": request["task_id"], "benchmark": request["benchmark"],
                    "epochs": request["epochs"], "learning_rate": request["learning_rate"]}
            return await self.tools.run(task, request["mode"])
        raise ValueError(f"Unknown Science request {method!r}.")


def router_config(settings):
    """Build mode-specific limits before starting any distributed processes."""
    units = []
    for gpu in settings["gpus"] + ([1, 2] if settings["elastic"] else []):
        unit = {"unit_id": f"gpu-{gpu}", "node_ip": settings["node_ip"], "cpu_quota": 8,
                "memory_mb": 32768,
                "max_containers": 4,
                "gpu_indices": [gpu], "gpu_memory_mb": 92160,
                "max_gpu_commands": settings["slots_per_gpu"],
                "gpu_reservation": "command",
                "command_gpu_pool": settings["tag"]}
        if gpu in (1, 2):
            unit.update(shared_rollout_replica_rank=gpu - 1, model_headroom_mb=8192, max_gpu_commands=1)
        units.append(unit)
    return {"router_name": settings["router_name"], "node_policy": "any",
                               "slot_ttl_s": 1200, "gpu_identity_backend": "ebpf", "units": units,
                               "command_placement_policy": settings.get("command_placement_policy", "first_fit"),
                               "gpu_sharing": {"max_command_s": 285, "safety_margin_mb": 1024}}


async def serve(settings):
    import ray
    from psrl.workers.env_service.router import create_env_router

    os.environ.pop("RAY_ADDRESS", None)
    directory = "/tmp/se-" + uuid.uuid4().hex[:8]
    os.environ["RAY_TMPDIR"] = directory
    ray.init(address="local", _node_ip_address=settings["node_ip"], _temp_dir=directory,
             num_gpus=0, num_cpus=24, namespace=settings["tag"], include_dashboard=False)
    config = router_config(settings)
    router = create_env_router(config)
    service = CommonEnvService(settings, router)
    controller = asyncio.create_task(service.controller())
    warming = asyncio.create_task(service.tools.warm()) if settings.get("warm_size", 0) else None
    server = await unix_server(settings["socket"], service.dispatch)
    stop = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(signum, stop.set)
    Path(settings["output"], "rlinf-tool-workers.json").write_text(json.dumps({
        "backend": "formal_env", "ready_at": time.time(), "router_name": settings["router_name"],
        "units": config["units"], "source": __file__, "reservation": settings["reservation"],
    }, indent=2))
    try:
        async with server:
            await stop.wait()
    finally:
        controller.cancel()
        await asyncio.gather(controller, return_exceptions=True)
        if warming is not None:
            await asyncio.gather(warming, return_exceptions=True)
        await service.tool_jobs.close()
        await service.tools.close()
        await router.close_gpu_control_clients.remote()
        service.save()
        Path(settings["socket"]).unlink(missing_ok=True)
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    asyncio.run(serve(json.loads(parser.parse_args().settings.read_text())))
