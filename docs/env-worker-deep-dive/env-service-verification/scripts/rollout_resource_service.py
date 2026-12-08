"""Execute rollout resource policies on native engines and the common Env command backend."""

import argparse
import asyncio
import json
import os
import signal
import time
import uuid
from pathlib import Path

import science_env_service as common
from rollout_resource_policies import RolloutResourcePolicy, legal_allocations
from rollout_training_gate import ReleasedTrainingGate


class ResourceEnvService(common.CommonEnvService):
    """Apply device decisions while retaining native data flow and training configuration."""

    def __init__(self, settings, router):
        super().__init__(settings, router)
        self.training = ReleasedTrainingGate()
        self.training_ready = asyncio.Event()
        self.resource_name = settings["resource_policy"]
        self.resource_policy = None
        if self.resource_name in ("rlinf_fixed_workflow", "dynarl_rollout"):
            self.resource_policy = RolloutResourcePolicy(
                self.resource_name,
                settings["resource_profile"],
                groups=settings["groups"],
            )
            if self.resource_policy.profile["runtime_fingerprint"] != settings["runtime_fingerprint"]:
                raise ValueError("Calibration runtime differs from the frozen comparison runtime.")
            if self.resource_policy.profile["calibration_task_hash"] == settings["test_task_hash"]:
                raise ValueError("Calibration and test tasks must be independent.")
        self.completed = {"rollout": 0, "tool": 0}
        self.queued_tools = 0
        self.mean_length = 256.0
        self.rate_window = None
        self.grpc = None

    def allocation(self):
        active = sum(state == "resident" for state in self.states.values())
        return {
            "training": int(not self.training.borrowed),
            "rollout": active,
            "tool": 4 + 2 - active + int(self.training.borrowed),
        }

    async def training_return(self, *, final):
        await self.router.set_partition_unit_state.remote("gpu-0", "restoring")
        await self.training.close(final=final)
        release = await self.router.verify_partition_sleep.remote("gpu-0", 8192)
        self.events.append(
            {"at": time.time(), "training_return": self.training.epoch, "final": final, "release": release}
        )
        self.save()

    async def apply_allocation(self, target, reason):
        before = self.allocation()
        if target not in legal_allocations(self.training.offered):
            raise ValueError("The policy selected an unsupported device allocation.")
        started = time.time()
        # Recall before taking another donor so a failed release never causes double ownership.
        if self.training.borrowed and target["training"]:
            await self.training_return(final=False)
        active = [rank for rank, state in self.states.items() if state == "resident"]
        borrowed = [rank for rank, state in self.states.items() if state == "borrowed"]
        for rank in borrowed[: max(0, target["rollout"] - len(active))]:
            await self.transition(rank, "restore")
        active = [rank for rank, state in self.states.items() if state == "resident"]
        for rank in sorted(active, key=lambda i: (self.loads[i], i))[: max(0, len(active) - target["rollout"])]:
            await self.transition(rank, "borrow")
        if not target["training"] and not self.training.borrowed:
            await self.router.verify_partition_sleep.remote("gpu-0", 8192)
            await self.training.borrow()
            await self.router.set_partition_unit_state.remote("gpu-0", "borrowed")
        actual = self.allocation()
        if actual != target:
            raise RuntimeError("Applied GPU ownership differs from the policy decision.")
        if self.resource_policy:
            self.resource_policy.changed()
        self.rate_window = None
        self.events.append(
            {
                "at": time.time(),
                "handoff_started_at": started,
                "reason": reason,
                "before": before,
                "target": target,
                "actual": actual,
                "devices": {
                    "training": [] if self.training.borrowed else [0],
                    "rollout": [rank + 1 for rank, state in self.states.items() if state == "resident"],
                    "tool": [4, 5, 6, 7]
                    + ([0] if self.training.borrowed else [])
                    + [rank + 1 for rank, state in self.states.items() if state == "borrowed"],
                },
            }
        )
        self.save()

    async def _bind_training(self):
        from psrl.workers.env_service.control_rpc import ControlClient, start_control_service

        self.grpc, self.control, descriptor = await start_control_service(
            self.training, "replica", self.settings["node_ip"]
        )
        client = ControlClient(descriptor, timeout_s=360)
        await self.router.bind_shared_rollout_gpu.remote("gpu-0", client)
        await self.router.set_partition_unit_state.remote("gpu-0", "restoring")
        self.training_ready.set()

    def update_rates(self, now, allocation, metrics):
        queued = self.backlog > 0 and self.queued_tools > allocation["tool"] * self.settings["slots_per_gpu"]
        if not queued:
            self.rate_window = None
            return
        if self.rate_window is None:
            self.rate_window = (now, allocation, dict(self.completed))
            return
        start, previous_allocation, counts = self.rate_window
        if allocation != previous_allocation:
            self.rate_window = None
            return
        if now - start < self.resource_policy.profile["monitor"]["window_s"]:
            return
        for role in ("rollout", "tool"):
            rate = (self.completed[role] - counts[role]) / (now - start)
            if rate > 0:
                row = {
                    "component": role,
                    "resources": allocation[role],
                    "rate": rate,
                    "queue": metrics[role]["queue"],
                    "length": metrics[role]["length"],
                }
                self.resource_policy.observe(row)
                self.events.append({"at": time.time(), "online_observation": row})
        self.rate_window = (now, allocation, dict(self.completed))

    async def controller(self):
        from psrl.workers.env_service.control_rpc import ControlClient

        try:
            await self._bind_training()
            while True:
                await asyncio.sleep(1)
                folder = Path(self.settings["output"]) / "model-endpoints"
                if not self.endpoints:
                    files = [folder / f"{rank}.json" for rank in (0, 1)]
                    if not all(path.exists() for path in files):
                        continue
                    self.endpoints = {i: json.loads(p.read_text()) for i, p in enumerate(files)}
                statuses = await asyncio.gather(*(self.engine(i, "status") for i in (0, 1)))
                if self.ready.is_set() and any(status.get("closed") for status in statuses):
                    raise RuntimeError("A generation engine closed before the rollout barrier.")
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
                            await self.router.bind_shared_rollout_gpu.remote(f"gpu-{rank + 1}", client)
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
                    if self.resource_policy:
                        self.resource_policy.invalidate()
                    self.events.append({"at": time.time(), "rollout_ready": version})
                    self.ready.set()
                if not self.settings["elastic"]:
                    continue
                async with self.change, asyncio.timeout(360):
                    if not self.ready.is_set():
                        continue
                    allocation = self.allocation()
                    if self.resource_name == "calibration":
                        target = dict(self.settings["calibration_allocation"])
                        if not self.training.offered and not target["training"]:
                            target["training"] = 1
                            target["tool"] -= 1
                        decision = {"allocation": target, "reason": "independent_calibration"}
                    elif self.resource_policy:
                        metrics = {
                            "training": {"queue": 1, "length": 1},
                            "rollout": {
                                "queue": max(1, sum(self.loads.values()) + self.backlog),
                                "length": max(1, self.mean_length),
                            },
                            "tool": {"queue": max(1, self.queued_tools), "length": 32},
                        }
                        pressure = await self.router.partition_snapshot.remote(include_dedicated=True)
                        active = [i for i, state in self.states.items() if state == "resident"]
                        if any(statuses[i].get("kv") is None for i in active):
                            self.resource_policy.invalidate()
                            continue
                        utilization = {
                            "training": {"gpu-0": 0.0} if self.training.offered and not self.training.borrowed else {},
                            "rollout": {f"gpu-{i + 1}": statuses[i]["kv"] for i in active},
                            "tool": {
                                unit: min(1.0, row["active"] / self.settings["slots_per_gpu"])
                                for unit, row in pressure.items()
                                if unit in {"gpu-4", "gpu-5", "gpu-6", "gpu-7"} or row["state"] == "borrowed"
                            },
                        }
                        now = time.monotonic()
                        self.update_rates(now, allocation, metrics)
                        decision = self.resource_policy.choose(
                            now,
                            allocation,
                            metrics,
                            utilization,
                            training_available=self.training.offered,
                            phase=self.version,
                        )
                    else:
                        pressure = await self.router.partition_snapshot.remote()
                        demand = self.queued_tools > 0 and any(
                            row["waiting"] or row["shared_active"] for row in pressure.values()
                        )
                        target = dict(allocation)
                        if demand and self.training.offered and not self.training.borrowed:
                            target["training"] = 0
                            target["tool"] += 1
                        else:
                            action = self.policy.observe(
                                time.monotonic(),
                                allocation["rollout"],
                                2 - allocation["rollout"],
                                sum(self.loads.values()),
                                self.backlog,
                                demand,
                            )
                            if action:
                                delta = -1 if action == "borrow" else 1
                                target["rollout"] += delta
                                target["tool"] -= delta
                        decision = {"allocation": target, "reason": "env_policy"}
                    self.events.append(
                        {
                            "at": time.time(),
                            "policy": self.resource_name,
                            "decision": decision,
                            "observed_allocation": allocation,
                        }
                    )
                    if decision["allocation"] != allocation:
                        await self.apply_allocation(decision["allocation"], decision["reason"])
                    self.save()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.failed = repr(error)
            self.ready.clear()
            self.save()
            raise

    async def dispatch(self, request):
        method = request.get("method", "tool")
        if method in ("training_released", "training_recall"):
            async with asyncio.timeout(360):
                await self.training_ready.wait()
                async with self.change:
                    if self.failed:
                        raise RuntimeError(self.failed)
                    epoch = request["epoch"]
                    if method == "training_released":
                        await self.router.verify_partition_sleep.remote("gpu-0", 8192)
                        await self.training.offer(epoch)
                        self.events.append({"at": time.time(), "training_released": epoch})
                        self.save()
                        return {"epoch": epoch, "released_verified": True}
                    if epoch != self.training.epoch:
                        raise RuntimeError("Training recall has a stale ownership epoch.")
                    await self.training_return(final=True)
                    if self.resource_policy:
                        self.resource_policy.invalidate()
                    return {"epoch": epoch, "training_owned": True}
        if method == "tool":
            self.queued_tools += 1
            try:
                result = await super().dispatch(request)
                self.completed["tool"] += 1
                return result
            finally:
                self.queued_tools -= 1
        if method == "generate":
            before = self.allocation() if self.ready.is_set() else None
            queue = self.backlog + sum(self.loads.values()) + 1
            result = await super().dispatch(request)
            self.completed["rollout"] += 1
            self.mean_length = len(request["ids"]) + len(result["tokens"])
            self.events.append(
                {
                    "at": time.time(),
                    "component_service": "rollout",
                    "before": before,
                    "after": self.allocation(),
                    "queue": queue,
                    "length": self.mean_length,
                    "started_at": result["service_started_at"],
                    "finished_at": result["service_finished_at"],
                    "rank": result["rank"],
                }
            )
            return result
        return await super().dispatch(request)


original_router_config = common.router_config


def router_config(settings):
    config = original_router_config(settings)
    training = dict(
        config["units"][0],
        unit_id="gpu-0",
        gpu_indices=[0],
        cpu_quota=1,
        memory_mb=1,
        shared_rollout_replica_rank=2,
        model_headroom_mb=8192,
        max_gpu_commands=1,
    )
    # Rank 2 is a control endpoint slot, not a third inference replica.
    training.update(gpu_reservation="command", command_gpu_pool=settings["tag"])
    config["units"].append(training)
    config["gpu_sharing"]["resident_enabled"] = settings["resource_policy"] == "env_full"
    return config


async def serve(settings):
    import ray
    from psrl.workers.env_service.router import create_env_router
    from science_env_bridge import unix_server

    os.environ.pop("RAY_ADDRESS", None)
    directory = "/tmp/rr-" + uuid.uuid4().hex[:8]
    os.environ["RAY_TMPDIR"] = directory
    ray.init(
        address="local",
        _node_ip_address=settings["node_ip"],
        _temp_dir=directory,
        num_gpus=0,
        num_cpus=24,
        namespace=settings["tag"],
        include_dashboard=False,
    )
    config = router_config(settings)
    router = create_env_router(config)
    service = ResourceEnvService(settings, router)
    controller = asyncio.create_task(service.controller())
    server = await unix_server(settings["socket"], service.dispatch)
    stop = asyncio.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(signum, stop.set)
    Path(settings["output"], "rlinf-tool-workers.json").write_text(
        json.dumps(
            {
                "backend": "fixed_workflow_resources",
                "ready_at": time.time(),
                "units": config["units"],
                "policy": settings["resource_policy"],
                "source": __file__,
            },
            indent=2,
        )
    )
    try:
        async with server:
            await stop.wait()
    finally:
        controller.cancel()
        await asyncio.gather(controller, return_exceptions=True)
        try:
            # Command cleanup still needs the training endpoint to acknowledge ownership returns.
            await service.tools.close()
            await router.close_gpu_control_clients.remote()
        finally:
            if service.grpc is not None:
                await service.grpc.stop(0)
            service.save()
            Path(settings["socket"]).unlink(missing_ok=True)
            ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings", type=Path)
    asyncio.run(serve(json.loads(parser.parse_args().settings.read_text())))
