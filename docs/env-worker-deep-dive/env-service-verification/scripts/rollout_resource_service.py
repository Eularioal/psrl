"""Execute rollout resource policies with reversible generation and environment ownership."""

import argparse
import asyncio
import json
import os
import signal
import time
import uuid
from pathlib import Path

import science_env_service as common
from rollout_resource_policies import RolloutResourcePolicy
from rollout_resource_topology import ResourceTopology
from rollout_service_metrics import ServiceWindows
from rollout_training_gate import ReleasedTrainingGate


class ResourceEnvService(common.CommonEnvService):
    """Keep the native training workflow while applying paper decisions to real devices."""

    def __init__(self, settings, router):
        super().__init__(settings, router)
        self.topology = ResourceTopology(tuple(settings["generation_devices"]))
        self.loads = {rank: 0 for rank in range(len(self.topology.generation_devices))}
        self.training = ReleasedTrainingGate()
        self.training_ready = asyncio.Event()
        self.resource_name = settings["resource_policy"]
        self.resource_policy = None
        if self.resource_name in ("rlinf_fixed_workflow", "dynarl_rollout"):
            if settings["slots_per_gpu"] <= 0:
                raise ValueError("The reconstructed slot models require a positive slot count.")
            self.resource_policy = RolloutResourcePolicy(
                self.resource_name, settings["resource_profile"], groups=settings["groups"], topology=self.topology
            )
            if self.resource_policy.profile["runtime_fingerprint"] != settings["runtime_fingerprint"]:
                raise ValueError("Calibration runtime differs from the frozen execution runtime.")
            if self.resource_policy.profile["calibration_task_hash"] == settings["test_task_hash"]:
                raise ValueError("Calibration and test samples must be independent.")
        self.queued_tools = 0
        self.pending_tools = {}
        self.mean_length = 256.0
        self.affinity = {}
        self.revision = 0
        self.transitioning = False
        self.windows = ServiceWindows()
        self.seen_generation_devices = set()
        self.seen_command_devices = set()
        self.probe_stage = 0
        self.grpc = None
        self.monitor_lock = asyncio.Lock()
        self.monitor_completed_version = None
        if type(settings["policy_steps"]) is not int or settings["policy_steps"] < 1:
            raise ValueError("Resource monitoring requires a positive policy step count.")

    def gpu(self, rank):
        return self.topology.generation_devices[rank]

    def allocation(self):
        active = sum(state == "resident" for state in self.states.values())
        return dict(
            training=int(not self.training.borrowed),
            rollout=active,
            tool=len(self.topology.generation_devices) - active + int(self.training.borrowed),
        )

    def change_epoch(self):
        self.revision += 1
        self.windows.reset()
        if self.resource_policy:
            self.resource_policy.changed()

    async def role(self, rank, role, engine_role=None):
        if self.settings["elastic"]:
            await self.router.set_partition_unit_state.remote(f"gpu-{self.gpu(rank)}", role)
        await self.engine(rank, "state", state=engine_role or role)
        self.states[rank] = role
        self.events.append(dict(at=time.time(), rank=rank, gpu=self.gpu(rank), state=role))
        self.save()

    async def transition(self, rank, action):
        try:
            async with asyncio.timeout(360):
                if action == "borrow":
                    self.states[rank] = "draining_shared"
                    await self.role(rank, "draining_shared")
                    if self.resource_name == "dynarl_rollout" and self.loads[rank]:
                        migration = await self.engine(rank, "migrate")
                        self.events.append(dict(at=time.time(), paper_workload_migration=rank, **migration))
                    while self.loads[rank]:
                        await asyncio.sleep(0.02)
                    await self.role(rank, "draining", "retiring")
                    await self.engine(rank, "sleep")
                    physical = await self.router.verify_partition_sleep.remote(f"gpu-{self.gpu(rank)}", 8192)
                    await self.role(rank, "borrowed", "sleeping")
                    self.events.append(dict(at=time.time(), rank=rank, sleep_verified=physical))
                else:
                    await self.role(rank, "restoring")
                    reply = await self.engine(rank, "wake")
                    if reply["version"] != self.version:
                        raise RuntimeError("A restored endpoint has a stale model version.")
                    await self.role(rank, "resident")
            self.policy.changed()
        except BaseException:
            self.states[rank] = "quarantined"
            if self.settings["elastic"]:
                await self.router.set_partition_unit_state.remote(f"gpu-{self.gpu(rank)}", "quarantined")
            raise

    async def training_return(self, *, final):
        self.transitioning = True
        self.change_epoch()
        # Keep one environment GPU available when recalling a trainer that was its sole host.
        active = [rank for rank, state in self.states.items() if state == "resident"]
        if self.training.borrowed and len(active) == len(self.topology.generation_devices):
            rank = min(active, key=lambda r: (self.loads[r], -self.gpu(r)))
            await self.transition(rank, "borrow")
        await self.router.set_partition_unit_state.remote("gpu-0", "restoring")
        await self.training.close(final=final)
        release = await self.router.verify_partition_sleep.remote("gpu-0", 8192)
        self.transitioning = False
        self.events.append(
            dict(
                at=time.time(),
                training_return=self.training.epoch,
                final=final,
                release=release,
                allocation=self.allocation(),
            )
        )
        self.save()

    async def apply_allocation(self, target, reason):
        before = self.allocation()
        if target not in self.topology.allocations(self.training.offered):
            raise ValueError("The policy selected an unsupported physical allocation.")
        self.transitioning = True
        self.change_epoch()
        started = time.time()
        if self.training.borrowed and target["training"]:
            await self.training_return(final=False)
            self.transitioning = True
        # Establish the trainer loan before consuming the last remaining environment card.
        if not target["training"] and not self.training.borrowed:
            await self.router.verify_partition_sleep.remote("gpu-0", 8192)
            await self.training.borrow()
            await self.router.set_partition_unit_state.remote("gpu-0", "borrowed")
        active = [r for r, state in self.states.items() if state == "resident"]
        borrowed = [r for r, state in self.states.items() if state == "borrowed"]
        for rank in borrowed[: max(0, target["rollout"] - len(active))]:
            await self.transition(rank, "restore")
        active = [r for r, state in self.states.items() if state == "resident"]
        for rank in sorted(active, key=lambda r: (self.loads[r], -self.gpu(r)))[
            : max(0, len(active) - target["rollout"])
        ]:
            await self.transition(rank, "borrow")
        actual = self.allocation()
        if actual != target:
            raise RuntimeError("The acknowledged device ownership differs from the selected plan.")
        self.change_epoch()
        self.transitioning = False
        self.events.append(
            dict(
                at=time.time(),
                handoff_started_at=started,
                reason=reason,
                before=before,
                target=target,
                actual=actual,
                devices={
                    "training": [] if self.training.borrowed else [0],
                    "rollout": [self.gpu(r) for r, state in self.states.items() if state == "resident"],
                    "tool": ([0] if self.training.borrowed else [])
                    + [self.gpu(r) for r, state in self.states.items() if state == "borrowed"],
                },
            )
        )
        self.save()

    async def _bind_training(self):
        from psrl.workers.env_service.control_rpc import ControlClient, start_control_service

        self.grpc, self.control, descriptor = await start_control_service(
            self.training, "replica", self.settings["node_ip"]
        )
        await self.router.bind_shared_rollout_gpu.remote("gpu-0", ControlClient(descriptor, timeout_s=360))
        await self.router.set_partition_unit_state.remote("gpu-0", "restoring")
        self.training_ready.set()

    async def initialize_version(self, statuses):
        from psrl.workers.env_service.control_rpc import ControlClient

        versions = {row["version"] for row in statuses}
        if not all(row["ready"] for row in statuses) or len(versions) != 1:
            return
        version = versions.pop()
        if version <= self.finished_version:
            return
        async with self.change:
            if self.settings["elastic"] and not self.bound:
                for rank in self.loads:
                    client = ControlClient(self.endpoints[rank]["control"], timeout_s=360)
                    await self.router.bind_shared_rollout_gpu.remote(f"gpu-{self.gpu(rank)}", client)
                await self.router.configure_partition_commands.remote(self.settings["slots_per_gpu"])
                self.bound = True
            self.version = version
            self.states = {rank: "resident" for rank in self.loads}
            for rank in self.loads:
                await self.role(rank, "resident")
            await self.apply_allocation(self.topology.initial, "initial_fixed_partition")
            if self.settings.get("integration_probe"):
                from probe_rollout_resource_migration import verify_migration

                await verify_migration(self)
            self.affinity.clear()
            self.policy.invalidate()
            self.events.append(dict(at=time.time(), rollout_ready=version))
            self.ready.set()
            self.save()

    def calibration_target(self):
        if self.settings.get("integration_probe"):
            if self.probe_stage == 0 and self.seen_generation_devices & {4, 5, 6, 7}:
                self.probe_stage = 1
            if self.probe_stage == 1 and 0 in self.seen_command_devices and self.seen_command_devices & {1, 2}:
                self.probe_stage = 2
            if self.probe_stage in (0, 2):
                return dict(training=1, rollout=3, tool=3)
            target = dict(training=0, rollout=1, tool=6)
        else:
            target = dict(self.settings["calibration_allocation"])
        if not self.training.offered and not target["training"]:
            target["training"] = 1
            target["rollout"] = min(target["rollout"], len(self.topology.generation_devices) - 1)
            target["tool"] = len(self.topology.generation_devices) - target["rollout"]
        return target

    def workload_metrics(self):
        return {
            "training": dict(queue=1, length=1),
            "rollout": dict(queue=max(1, sum(self.loads.values()) + self.backlog), length=max(1, self.mean_length)),
            "tool": dict(
                queue=max(1, self.queued_tools),
                length=sum(self.pending_tools.values()) / len(self.pending_tools) if self.pending_tools else 1,
            ),
        }

    async def poll_statuses(self):
        """Fence endpoint queries against acknowledgement of the final rollout barrier."""
        async with self.monitor_lock:
            if self.monitor_completed_version is not None:
                return None

            async def observe(rank):
                try:
                    return await self.engine(rank, "status")
                except Exception as error:
                    self.events.append(dict(at=time.time(), controller_rpc_failed=rank, method="status",
                                            version=self.version, finished_version=self.finished_version,
                                            error=repr(error)))
                    self.save()
                    raise

            outcomes = await asyncio.gather(*(observe(rank) for rank in self.loads), return_exceptions=True)
            for outcome in outcomes:
                if isinstance(outcome, BaseException):
                    raise outcome
            return outcomes

    async def controller(self):
        try:
            await self._bind_training()
            while True:
                await asyncio.sleep(1)
                if not self.endpoints:
                    folder = Path(self.settings["output"]) / "model-endpoints"
                    files = [folder / f"{rank}.json" for rank in self.loads]
                    if not all(path.exists() for path in files):
                        continue
                    self.endpoints = {rank: json.loads(p.read_text()) for rank, p in enumerate(files)}
                statuses = await self.poll_statuses()
                if statuses is None:
                    return
                if self.ready.is_set() and any(row.get("closed") for row in statuses):
                    raise RuntimeError("A generation endpoint closed before the version barrier.")
                if not self.ready.is_set():
                    await self.initialize_version(statuses)
                if not self.ready.is_set() or not self.settings["elastic"]:
                    continue
                async with self.change, asyncio.timeout(360):
                    if not self.ready.is_set():
                        continue
                    allocation = self.allocation()
                    if self.resource_name == "calibration":
                        decision = dict(allocation=self.calibration_target(), reason="independent_calibration")
                    elif self.resource_policy:
                        active = [rank for rank, state in self.states.items() if state == "resident"]
                        if any(statuses[rank].get("kv") is None for rank in active):
                            self.resource_policy.invalidate()
                            continue
                        pressure = await self.router.partition_snapshot.remote(include_dedicated=True)
                        usage = {
                            "training": {"gpu-0": 0.0} if self.training.offered and not self.training.borrowed else {},
                            "rollout": {f"gpu-{self.gpu(r)}": statuses[r]["kv"] for r in active},
                            "tool": {
                                unit: min(1.0, row["active"] / self.settings["slots_per_gpu"])
                                for unit, row in pressure.items()
                                if row["state"] == "borrowed"
                            },
                        }
                        decision = self.resource_policy.choose(
                            time.monotonic(),
                            allocation,
                            self.workload_metrics(),
                            usage,
                            training_available=self.training.offered,
                            phase=self.version,
                        )
                    else:
                        pressure = await self.router.partition_snapshot.remote()
                        demand = self.queued_tools > 0 and any(row["capacity_wait"] for row in pressure.values())
                        target = dict(allocation)
                        if demand and self.training.offered and not self.training.borrowed:
                            target.update(training=0, tool=target["tool"] + 1)
                        else:
                            action = self.policy.observe(
                                time.monotonic(),
                                allocation["rollout"],
                                len(self.loads) - allocation["rollout"],
                                sum(self.loads.values()),
                                self.backlog,
                                demand,
                            )
                            if action and (action != "borrow" or demand):
                                delta = -1 if action == "borrow" else 1
                                target["rollout"] += delta
                                target["tool"] -= delta
                            if target not in self.topology.allocations(self.training.offered):
                                target = dict(allocation)
                        decision = dict(allocation=target, reason="env_policy", capacity_wait=demand,
                                        active={k: v["active"] for k, v in pressure.items()})
                    self.events.append(
                        dict(
                            at=time.time(),
                            policy=self.resource_name,
                            decision=decision,
                            observed_allocation=allocation,
                        )
                    )
                    if decision["allocation"] != allocation:
                        await self.apply_allocation(decision["allocation"], decision["reason"])
                    self.save()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.failed = repr(error)
            self.ready.clear()
            self.events.append(dict(at=time.time(), controller_failed=repr(error), version=self.version,
                                    finished_version=self.finished_version))
            self.save()
            raise

    def record_service(self, role, row, revision, allocation):
        stable = not self.transitioning and revision == self.revision
        self.events.append(
            dict(
                at=time.time(),
                component_execution=role,
                before=allocation,
                after=self.allocation(),
                started_revision=revision,
                finished_revision=self.revision,
                throughput_eligible=stable,
                **row,
            )
        )
        if not stable:
            self.save()
            return
        event = dict(at=time.time(), component_service=role, before=allocation, after=self.allocation(), **row)
        self.events.append(event)
        observation = self.windows.observe(role, allocation[role], row, epoch=(self.version, revision))
        if observation is not None:
            self.events.append(dict(at=time.time(), service_observation=observation))
            if self.resource_policy:
                before = self.resource_policy.dynamic.models[role].predict(
                    observation["resources"], observation["queue"], observation["length"]
                )
                self.resource_policy.observe(observation)
                after = self.resource_policy.dynamic.models[role].predict(
                    observation["resources"], observation["queue"], observation["length"]
                )
                self.events.append(
                    dict(
                        at=time.time(),
                        online_observation=observation,
                        prediction_before=before,
                        prediction_after=after,
                    )
                )
        self.save()

    async def generate(self, request):
        tokens, version = [], None
        identity = request.get("session_id")
        for handoff in range(len(self.loads) + 2):
            self.backlog += 1
            rank = None
            try:
                async with asyncio.timeout(900):
                    while rank is None:
                        if self.failed:
                            raise RuntimeError(self.failed)
                        candidates = [
                            r for r, state in self.states.items() if state == "resident" and self.loads[r] < 8
                        ]
                        if self.ready.is_set() and candidates:
                            if version is not None and version != self.version:
                                raise RuntimeError("An in-flight request crossed the model version barrier.")
                            version = self.version
                            preferred = self.affinity.get(identity) if self.resource_name == "dynarl_rollout" else None
                            rank = (
                                preferred
                                if preferred in candidates
                                else min(candidates, key=lambda r: (self.loads[r], r))
                            )
                            self.loads[rank] += 1
                        else:
                            await asyncio.sleep(0.02)
                queue = max(1, self.backlog + sum(self.loads.values()))
                self.backlog -= 1
                revision, allocation = self.revision, self.allocation()
                try:
                    result = await self.engine(
                        rank,
                        "generate",
                        ids=request["ids"] + tokens,
                        remaining=request["remaining"] - len(tokens),
                        expected_version=version,
                        completed_tools=request.get("completed_tools", 0),
                        migration_enabled=self.resource_name == "dynarl_rollout",
                    )
                    if result.get("version") != version:
                        raise RuntimeError("A generation result has a stale model version.")
                    if len(result["tokens"]) > request["remaining"] - len(tokens):
                        raise RuntimeError("A migrated continuation exceeded its original token budget.")
                    tokens.extend(result["tokens"])
                    self.seen_generation_devices.add(self.gpu(rank))
                    self.mean_length = len(request["ids"]) + len(tokens)
                    if identity is not None:
                        self.affinity[identity] = rank
                    row = dict(
                        identity=uuid.uuid4().hex,
                        queue=queue,
                        length=self.mean_length,
                        started_at=result["service_started_at"],
                        finished_at=result["service_finished_at"],
                        rank=rank,
                        gpu=self.gpu(rank),
                        session_id=identity,
                        completed_tools=request.get("completed_tools", 0),
                        model_version=version,
                    )
                    self.record_service("rollout", row, revision, allocation)
                    if result["finished"] or len(tokens) == request["remaining"]:
                        return {**result, "tokens": tokens, "finished": True, "handoffs": handoff}
                    self.events.append(
                        dict(at=time.time(), generation_handoff=rank, tokens=len(tokens), version=version)
                    )
                finally:
                    self.loads[rank] -= 1
            except BaseException:
                if rank is None:
                    self.backlog -= 1
                raise
        raise RuntimeError("Generation exhausted the bounded migration budget.")

    async def barrier(self, rank, version):
        if rank not in self.loads or version != self.version or version > self.settings["policy_steps"]:
            raise ValueError("Unexpected native rollout barrier identity.")
        event = self.barriers.setdefault(version, asyncio.Event())
        arrived = self.arrivals.setdefault(version, set())
        arrived.add(rank)
        if len(arrived) == len(self.loads) and not event.is_set():
            self.ready.clear()
            self.finished_version = version
            async with self.change, self.monitor_lock:
                if self.failed:
                    raise RuntimeError(self.failed)
                self.change_epoch()
                for replica, state in tuple(self.states.items()):
                    if state == "borrowed":
                        await self.transition(replica, "restore")
                for replica in self.loads:
                    await self.role(replica, "restoring")
                self.policy.invalidate()
                self.events.append(dict(at=time.time(), barrier_version=version))
                if version == self.settings["policy_steps"]:
                    self.monitor_completed_version = version
                    self.events.append(dict(at=time.time(), monitoring_complete_version=version))
                self.save()
                event.set()
        async with asyncio.timeout(900):
            await event.wait()
        return {"ok": True}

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
                        self.events.append(dict(at=time.time(), training_released=epoch))
                        self.save()
                        return dict(epoch=epoch, released_verified=True)
                    if epoch != self.training.epoch:
                        raise RuntimeError("Training recall has a stale ownership epoch.")
                    await self.training_return(final=True)
                    return dict(epoch=epoch, training_owned=True)
        if method == "tool":
            self.queued_tools += 1
            identity = uuid.uuid4().hex
            length = request["epochs"] if request["mode"] == "train" else 1
            self.pending_tools[identity] = length
            revision, allocation = self.revision, self.allocation()
            queue = max(1, self.queued_tools)
            try:
                result = await super().dispatch(request)
                self.seen_command_devices.update(result["admission"]["gpu_indices"])
                phase = next(p for p in result["admission"]["phases"] if p["phase"] == "command_execution")
                self.record_service(
                    "tool",
                    dict(
                        identity=identity,
                        started_at=phase["started_at"],
                        finished_at=phase["finished_at"],
                        length=length,
                        queue=queue,
                    ),
                    revision,
                    allocation,
                )
                return result
            finally:
                self.queued_tools -= 1
                self.pending_tools.pop(identity)
        return await super().dispatch(request)


def router_config(settings):
    config = common.router_config({**settings, "elastic": False})
    if settings["elastic"]:
        template = config["units"][0]
        config["units"] = []
        for rank, gpu in enumerate(settings["generation_devices"]):
            unit = dict(
                template,
                unit_id=f"gpu-{gpu}",
                gpu_indices=[gpu],
                shared_rollout_replica_rank=rank,
                model_headroom_mb=8192,
                max_gpu_commands=settings["slots_per_gpu"],
            )
            if gpu not in settings["gpus"]:
                unit.update(cpu_quota=1, memory_mb=1)
            config["units"].append(unit)
    training = dict(
        config["units"][0],
        unit_id="gpu-0",
        gpu_indices=[0],
        cpu_quota=1,
        memory_mb=1,
        shared_rollout_replica_rank=len(settings["generation_devices"]),
        model_headroom_mb=8192,
        max_gpu_commands=settings["slots_per_gpu"],
        gpu_reservation="command",
        command_gpu_pool=settings["tag"],
    )
    config["units"].append(training)
    config["gpu_sharing"]["resident_enabled"] = settings["resource_policy"] == "env_full"
    if settings["resource_policy"] == "env_full":
        config["environment_units"] = [f"gpu-{i}" for i in settings["gpus"]]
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
            await service.tool_jobs.close()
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
