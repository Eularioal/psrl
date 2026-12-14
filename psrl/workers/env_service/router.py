"""Own environment leases and GPU grants while executors retain command payloads and output."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from collections.abc import Iterable, Mapping
from dataclasses import replace

from psrl.workers.env_service.command_gpu import GpuCommandScheduler
from psrl.workers.env_service.health import NodeHealth
from psrl.workers.env_service.ledger import EnvUnitLedger
from psrl.workers.env_service.node_policy import NodeRules, lint_units
from psrl.workers.env_service.process_identity import validate_identity_backend
from psrl.workers.env_service.router_contract import router_contract, verify_router_contract
from psrl.workers.env_service.types import (
    Admission,
    EnvDemand,
    EnvLease,
    EnvUnit,
    NodeCapacity,
    UnitSnapshot,
)

psrl_logger = logging.getLogger("psrl.env_service.router")
psrl_logger.setLevel(os.getenv("PSRL_LOGGING_LEVEL", "WARN"))

DEFAULT_ROUTER_NAME = "psrl_env_router"


class EnvRouterCore:
    """
    Serializes access to an `EnvUnitLedger` and runs the TTL reaper.

    A Ray async actor runs every method on one event loop, so ledger mutations never
    interleave. Each method here is synchronous inside, with no `await` between reading
    and writing ledger state.

    Args:
        config (Mapping): The `psrl.env_service` section as a plain dict. Reads `units`,
            `default_gpu_memory_mb`, `slot_ttl_s`, `node_policy`, `allow_node_ips`,
            `deny_node_ips`.
        train_rollout_node_ips (Iterable[str]): Nodes that host train, rollout, validation or
            reward-model GPUs.
    """

    def __init__(self, config: Mapping, train_rollout_node_ips: Iterable[str] = ()):
        train_rollout_node_ips = tuple(train_rollout_node_ips)
        self._startup_contract = router_contract(config, train_rollout_node_ips)
        self._gpu_identity_backend = validate_identity_backend(config.get("gpu_identity_backend", "procfs"))
        units = [EnvUnit.from_mapping(raw) for raw in (config.get("units") or ())]
        rules = NodeRules.build(
            policy=config.get("node_policy", "cpu_only"),
            train_rollout_node_ips=train_rollout_node_ips,
            allow_node_ips=config.get("allow_node_ips") or (),
            deny_node_ips=config.get("deny_node_ips") or (),
        )
        self._ledger = EnvUnitLedger(
            units,
            rules,
            default_gpu_memory_mb=int(config.get("default_gpu_memory_mb", 24000)),
            lease_ttl_s=float(config.get("slot_ttl_s", 1800.0)),
        )
        self._lending_config = dict(config.get("gpu_lending") or {})
        self._gpu_bindings = {}
        self._prepared_gpu_bindings = None
        self._gpu_commands = GpuCommandScheduler(self._ledger, self._gpu_command_node)
        self._gpu_commands.placement_policy = config.get("command_placement_policy", "least_pressure")
        self._gpu_commands.environment_units = frozenset(config.get("environment_units", ()))
        if not self._gpu_commands.environment_units.issubset(self._ledger._units):
            raise ValueError("Unknown dedicated environment unit.")
        if self._gpu_commands.placement_policy not in ("least_pressure", "first_fit", "fixed_rotation"):
            raise ValueError("Unknown GPU command placement policy.")
        sharing = dict(config.get("gpu_sharing") or {})
        self._sharing_margin_mb = int(sharing.get("safety_margin_mb", 1024))
        self._gpu_commands.shared_margin_mb = self._sharing_margin_mb
        self._gpu_commands.shared_max_command_s = float(sharing.get("max_command_s", 30))
        self._gpu_commands.reuse_sleeping = bool(sharing.get("reuse_sleeping", True))
        self._gpu_commands.resident_enabled = bool(sharing.get("resident_enabled", True))
        import math

        if self._sharing_margin_mb <= 0 or not (0 < self._gpu_commands.shared_max_command_s <= 300):
            raise ValueError("GPU sharing requires positive margin and a command deadline of at most 300 seconds.")
        if not math.isfinite(self._gpu_commands.shared_max_command_s):
            raise ValueError("GPU sharing command deadline must be finite.")
        self._warnings = lint_units(units, rules)
        for warning in self._warnings:
            psrl_logger.warning("env_service: %s", warning)
        psrl_logger.info(
            "EnvRouter ready: %d unit(s), policy=%s, train/rollout nodes=%s.",
            len(units),
            rules.policy.value,
            sorted(rules.train_rollout_node_ips),
        )
        self._reap_interval_s = max(1.0, float(config.get("slot_ttl_s", 1800.0)) / 10.0)
        self._reaper: asyncio.Task | None = None
        telemetry = dict(config.get("telemetry") or {})
        self._resource_interval_s = float(telemetry.get("interval_s", 5))
        self._resource_timeout_s = float(telemetry.get("timeout_s", 8))
        self._resource_max_age_s = float(telemetry.get("max_age_s", 15))
        if min(self._resource_interval_s, self._resource_timeout_s, self._resource_max_age_s) <= 0:
            raise ValueError("Resource telemetry interval, timeout and freshness bound must be positive.")
        self._resource_samples = {}
        self._resource_errors = {}

    def _ensure_reaper(self) -> None:
        """Start the reaper on the actor's own loop the first time any method runs."""
        if self._reaper is None or self._reaper.done():
            self._reaper = asyncio.get_running_loop().create_task(self._reap_forever())

    async def _reap_forever(self) -> None:
        while True:
            await asyncio.sleep(self._reap_interval_s)
            try:
                for lease in self._ledger.reap():
                    psrl_logger.warning(
                        "Reclaimed lease %s of session %s on unit %s after missed heartbeats.",
                        lease.lease_id,
                        lease.session_id,
                        lease.unit_id,
                    )
            except Exception:  # noqa: BLE001
                # One bad pass must not kill the control plane for good.
                psrl_logger.exception("Lease reaper pass failed. Continuing.")

    def _lending_unavailable(self, demand, node_ip):
        """Reject a permanently quarantined pool instead of polling it forever."""
        if not demand.needs_gpu:
            return False
        eligible = [
            unit
            for unit in self._ledger._units.values()
            if (node_ip is None or unit.node_ip == node_ip)
            and unit.has_gpu
            and self._ledger._rules.tier(unit, demand) is not None
        ]
        return bool(eligible) and all(
            unit.unit_id in self._gpu_bindings and self._gpu_bindings[unit.unit_id].phase == "quarantined"
            for unit in eligible
        )

    async def try_admit(
        self,
        session_id: str,
        demand: EnvDemand,
        node_ip: str | None = None,
        measured_gpu_used_mb: Mapping[int, float] | None = None,
    ) -> Admission:
        self._ensure_reaper()
        if self._lending_unavailable(demand, node_ip):
            return Admission(status="reject", reason="Eligible GPU lending units are quarantined.")
        return self._ledger.try_admit(session_id, demand, node_ip, measured_gpu_used_mb)

    def set_gpu_placement(self, gpu_indices):
        """Install a complete worker placement before admitting environment sessions."""
        if self._ledger._leases:
            raise RuntimeError("GPU placement cannot change while environment leases exist.")
        if any(int(index) < 0 for indices in gpu_indices.values() for index in indices):
            raise ValueError("GPU placement indices must be nonnegative.")
        rules = self._ledger._rules
        self._ledger._rules = replace(
            rules,
            train_rollout_gpu_indices={ip: frozenset(map(int, indices)) for ip, indices in gpu_indices.items()},
        )
        self._warnings = lint_units(list(self._ledger._units.values()), self._ledger._rules)

    def gpu_control_runtime_status(self):
        """Expose dependency residency without leaking control capabilities."""
        import sys

        return {
            "transport": "grpc-json",
            "torch_loaded": "torch" in sys.modules,
            "vllm_loaded": "vllm" in sys.modules,
            "inference_server_loaded": "psrl.workers.gen.vllm_async_server" in sys.modules,
            "coordinator_loaded": "psrl.workers.gen.rollout_coordination.coordinator" in sys.modules,
        }

    async def close_gpu_control_clients(self):
        """Close control channels only after all owned leases have been released."""
        from psrl.workers.env_service.control_rpc import ControlClient

        if self._ledger._leases:
            raise RuntimeError("Cannot close GPU controls with active environment leases.")
        if self._prepared_gpu_bindings is not None:
            servers, coordinator = self._prepared_gpu_bindings
            clients = [*servers.values(), coordinator, getattr(self, "_partition_coordinator", None)]
            await asyncio.gather(*(client.close() for client in clients if isinstance(client, ControlClient)))

    def prepare_gpu_bindings(self, servers, coordinator):
        """Load control handles while model initialization continues without opening admission."""
        if self._prepared_gpu_bindings is not None:
            raise ValueError("GPU bindings have already been prepared.")
        expected = {
            unit.unit_id
            for unit in self._ledger._units.values()
            if unit.rollout_replica_rank is not None or unit.shared_rollout_replica_rank is not None
        }
        if set(servers) != expected or not expected.issubset(self._ledger._blocked_units):
            raise ValueError("Prepared GPU bindings must cover all configured and blocked model units.")
        self._prepared_gpu_bindings = (dict(servers), coordinator)
        return len(servers)

    async def activate_gpu_bindings(self):
        """Validate prepared servers after model readiness before enabling their units."""
        if self._prepared_gpu_bindings is None:
            raise RuntimeError("GPU bindings have not been prepared.")
        servers, coordinator = self._prepared_gpu_bindings
        for unit_id, server in servers.items():
            unit = self._ledger._units[unit_id]
            if unit.shared_rollout_replica_rank is not None:
                await self.bind_shared_rollout_gpu(unit_id, server)
            else:
                await self.bind_rollout_gpu(unit_id, server, coordinator)

    async def bind_shared_rollout_gpu(self, unit_id, server):
        """Validate the model profile before making its shared command unit available."""
        unit = self._ledger._units[unit_id]
        if unit.shared_rollout_replica_rank is None or unit_id in self._gpu_commands.shared_servers:
            raise ValueError("Shared rollout binding is duplicate or not configured.")
        profile = await server.validate_env_sharing.remote(unit.model_headroom_mb, self._sharing_margin_mb)
        self._gpu_commands.shared_servers[unit_id] = server
        self._ledger._blocked_units.discard(unit_id)
        return profile

    async def shared_model_status(self):
        """Read model control fences without changing routing or admission."""
        return {
            unit: await server.env_control_status.remote()
            for unit, server in self._gpu_commands.shared_servers.items()
        }

    def configure_partition_commands(self, borrowed_command_cap):
        """Enable sleeping capacity only after the coordinator validates the topology."""
        if type(borrowed_command_cap) is not int or borrowed_command_cap < 0:
            raise ValueError("Use a positive command cap or zero for capacity-based admission.")
        self._gpu_commands.borrowed_command_cap = borrowed_command_cap
        self._gpu_commands.reuse_sleeping = True

    def bind_partition_controller(self, coordinator):
        """Expose controller telemetry through the existing named router."""
        self._partition_coordinator = coordinator

    async def partition_control_status(self):
        """Read allocation decisions without changing replica ownership."""
        if not hasattr(self, "_partition_coordinator"):
            return {}
        return await self._partition_coordinator.env_partition_status.remote()

    async def set_partition_unit_state(self, unit_id, state):
        """Close admissions before a model transition and reopen after acknowledgement."""
        await self._gpu_commands.set_partition_state(unit_id, state)

    def partition_snapshot(self, include_dedicated=False):
        """Return command pressure for the rollout partition controller."""
        return self._gpu_commands.partition_snapshot(include_dedicated=include_dedicated)

    async def verify_partition_sleep(self, unit_id, maximum_used_mb):
        """Require physical memory release before declaring a model card borrowed."""
        unit = self._ledger._units[unit_id]
        node = await self._gpu_command_node(unit.node_ip)
        # The supported topology is one device per complete model replica. Hold
        # the pool lock so command identities cannot be recycled during the sample.
        if len(unit.gpu_indices) != 1:
            raise ValueError("Partition sleep verification requires a single GPU.")
        async with self._gpu_commands._lock(unit_id):
            commands = [
                (r.lease_id, r.container_id, r.epoch)
                for r in self._gpu_commands.requests.values()
                if r.unit_id == unit_id and r.state in ("active", "returning")
            ]
            memory = await node.gpu_command_memory_snapshot.remote(unit.gpu_indices, commands)
            if memory["attribution_errors"]:
                raise RuntimeError("Cannot verify sleeping replica with ambiguous environment ownership.")
            reading = memory["devices"][unit.gpu_indices[0]]
            owned = sum(memory["owned_mb"].values())
            remaining = reading["used_mb"] - owned
            if not 0 <= remaining <= maximum_used_mb:
                raise RuntimeError("Sleeping replica did not release the expected physical GPU memory.")
            memory["non_environment_mb"] = remaining
            return memory

    async def set_gpu_phase(self, lease_id: str, phase: str, sequence: int):
        """Switch only a live lease whose unit has a verified rollout binding."""
        lease = self._ledger._leases.get(lease_id)
        if lease is None or not lease.gpu_lending or lease.unit_id not in self._gpu_bindings:
            raise RuntimeError("GPU handoff requires a live, configured borrowing lease.")
        binding = self._gpu_bindings[lease.unit_id]
        try:
            await binding.set_phase(
                lease, phase, sequence, is_live=lambda: self._ledger._leases.get(lease_id) is lease
            )
        except BaseException:
            if binding.phase == "quarantined":
                self._ledger._blocked_units.add(lease.unit_id)
                try:
                    await self.finish_gpu_lease(lease_id, lease.unit_id)
                    self._ledger.release(lease_id)
                except BaseException:
                    psrl_logger.exception("GPU handoff cleanup is unconfirmed. The unit remains blocked.")
            raise

    async def begin_gpu_container(self, lease_id: str, token: str):
        """Fence container creation against GPU return and expired leases."""
        lease = self._ledger._leases.get(lease_id)
        if lease is None or not lease.gpu_lending:
            raise RuntimeError("Container start requires a live GPU lending lease.")
        binding = self._gpu_bindings[lease.unit_id]
        if binding.lock.locked() or binding.owner != lease_id or binding.phase != "env":
            raise RuntimeError("Container start requires the environment GPU phase.")
        binding.starting.add(token)

    async def fail_gpu_container(self, lease_id: str, token: str):
        """Keep an ambiguous Docker start fenced until its outcome is reconciled."""
        for unit_id, binding in self._gpu_bindings.items():
            if binding.owner == lease_id and token in binding.starting:
                binding.phase = "quarantined"
                self._ledger._blocked_units.add(unit_id)
                return

    async def end_gpu_container(self, lease_id: str, token: str):
        """Acknowledge even a late container start so physical cleanup can proceed."""
        for binding in self._gpu_bindings.values():
            if binding.owner == lease_id:
                binding.starting.discard(token)
                return

    async def finish_gpu_lease(self, lease_id: str, unit_id: str):
        """Acknowledge physical cleanup before making a borrowed unit available."""
        binding = self._gpu_bindings.get(unit_id)
        if binding is not None:
            self._ledger._blocked_units.add(unit_id)
            await binding.finish(lease_id)
            self._ledger._blocked_units.discard(unit_id)

    async def reclaim_gpu_phases(self, node_ip: str):
        """Bound an environment phase even when the episode keeps heartbeating."""
        for unit_id, binding in self._gpu_bindings.items():
            if (
                binding.unit.node_ip == node_ip
                and binding.owner is not None
                and binding.deadline is not None
                and time.monotonic() >= binding.deadline
            ):
                lease_id = binding.owner
                try:
                    await self.finish_gpu_lease(lease_id, unit_id)
                    self._ledger.release(lease_id)
                except Exception:
                    psrl_logger.exception("Expired GPU phase remains quarantined after cleanup failure.")

    async def heartbeat(self, lease_id: str) -> bool:
        self._ensure_reaper()
        return self._ledger.heartbeat(lease_id)

    async def release(self, lease_id: str) -> bool:
        self._ensure_reaper()
        lease = self._ledger._leases.get(lease_id)
        if lease is not None and lease.gpu_execution_backend == "mps":
            lease.gpu_closing = True
            node = await self._gpu_command_node(lease.node_ip)
            await node.release_mps_lease.remote(lease.unit_id, lease_id)
        if lease is not None and lease.gpu_lending:
            await self.finish_gpu_lease(lease_id, lease.unit_id)
        if lease is not None and lease.gpu_reservation == "command":
            await self.finish_gpu_command_lease(lease_id, lease.unit_id)
        if lease is not None and not lease.gpu_lending and lease.gpu_reservation != "command":
            return self._ledger.retire(lease_id)
        return self._ledger.release(lease_id)

    async def _gpu_command_node(self, node_ip):
        raise RuntimeError("GPU command reservations require an attached node service.")

    async def submit_mps_job(
        self,
        lease_id,
        container_id,
        job_id,
        command,
        memory_mb,
        timeout_sec,
        wait_timeout_sec,
        cwd=None,
        env=None,
        tag="",
    ):
        lease = self._ledger._leases.get(lease_id)
        if lease is None or lease.gpu_closing or lease.gpu_execution_backend != "mps":
            raise RuntimeError("MPS execution requires a live MPS lease.")
        node = await self._gpu_command_node(lease.node_ip)
        return await node.submit_mps_job.remote(
            lease.unit_id,
            lease_id,
            container_id,
            job_id,
            command,
            memory_mb,
            timeout_sec,
            wait_timeout_sec,
            cwd,
            env or {},
            tag,
        )

    async def drain_mps_lease(self, lease_id):
        lease = self._ledger._leases[lease_id]
        if lease.gpu_execution_backend != "mps":
            raise RuntimeError("MPS drain requires an MPS lease.")
        lease.gpu_closing = True
        node = await self._gpu_command_node(lease.node_ip)
        await node.drain_mps_lease.remote(lease.unit_id, lease_id)

    async def mps_job_status(self, lease_id, job_id):
        lease = self._ledger._leases[lease_id]
        node = await self._gpu_command_node(lease.node_ip)
        return await node.mps_job_status.remote(lease.unit_id, lease_id, job_id)

    async def cancel_mps_job(self, lease_id, job_id):
        lease = self._ledger._leases[lease_id]
        node = await self._gpu_command_node(lease.node_ip)
        return await node.cancel_mps_job.remote(lease.unit_id, lease_id, job_id)

    async def acquire_gpu_command(self, lease_id, container_id, request_id, tag=""):
        self._ensure_reaper()
        if self._ledger._leases[lease_id].gpu_execution_backend == "mps":
            raise RuntimeError("MPS leases require job-level admission.")
        return await self._gpu_commands.acquire(lease_id, container_id, request_id, tag)

    async def gpu_job_reports(self, lease_id):
        lease = self._ledger._leases[lease_id]
        if lease.gpu_execution_backend == "mps":
            node = await self._gpu_command_node(lease.node_ip)
            return await node.mps_job_reports.remote(lease.unit_id, lease_id)
        return self._gpu_commands.reports(lease_id)

    async def gpu_job_telemetry(self, lease_id, request_id):
        lease = self._ledger._leases[lease_id]
        if lease.gpu_execution_backend == "mps":
            return (await self.mps_job_status(lease_id, request_id))["telemetry"]
        return await self._gpu_commands.telemetry(lease_id, request_id)

    async def require_gpu_attribution(self, lease_id):
        lease = self._gpu_commands._lease(lease_id)
        node = await self._gpu_command_node(lease.node_ip)
        return await node.check_gpu_attribution_support.remote(lease.gpu_indices)

    async def release_gpu_command(self, lease_id, request_id, epoch):
        return await self._gpu_commands.release(lease_id, request_id, epoch)

    async def begin_gpu_command_return(self, lease_id, request_id, epoch):
        """Own command cleanup before allowing its caller to continue model planning."""
        self._ensure_reaper()
        return await self._gpu_commands.begin_return(lease_id, request_id, epoch)

    async def gpu_command_return_status(self, lease_id, request_id, epoch):
        return self._gpu_commands.return_status(lease_id, request_id, epoch)

    async def wait_gpu_command_returns(self, lease_id):
        lease = self._ledger._leases[lease_id]
        if lease.gpu_execution_backend == "mps":
            reports = await self.gpu_job_reports(lease_id)
            if any(r["state"] not in ("completed", "cancelled", "failed") for r in reports):
                raise RuntimeError("MPS jobs have not returned all capacity.")
            return
        await self._gpu_commands.wait_returns(lease_id)

    async def cancel_gpu_command(self, lease_id, request_id):
        await self._gpu_commands.cancel(lease_id, request_id)

    async def finish_gpu_command_lease(self, lease_id, unit_id):
        await self._gpu_commands.finish(lease_id, unit_id)

    async def release_session(self, session_id: str) -> bool:
        self._ensure_reaper()
        lease_id = self._ledger._by_session.get(session_id)
        return await self.release(lease_id) if lease_id is not None else False

    async def cancel_wait(self, session_id: str) -> None:
        self._ledger.cancel_wait(session_id)

    async def pending_reaped(self, node_ip: str) -> list[EnvLease]:
        return self._ledger.pending_reaped(node_ip)

    async def acknowledge_reaped(self, node_ip: str, lease_id: str):
        self._ledger.acknowledge_reaped(node_ip, lease_id)

    async def snapshot(self) -> list[UnitSnapshot]:
        snapshots = []
        for snapshot in self._ledger.snapshot():
            sample, age, error = self._resource_state(snapshot.node_ip)
            measured = sample.get("units", {}).get(snapshot.unit_id, {})
            unit = self._ledger._units[snapshot.unit_id]
            if unit.gpu_execution_backend == "mps":
                try:
                    node = await self._gpu_command_node(unit.node_ip)
                    mps = await asyncio.wait_for(node.mps_snapshot.remote(unit.unit_id), timeout=5)
                    snapshot = replace(
                        snapshot,
                        gpu_commands_active=mps["active"],
                        gpu_commands_waiting=mps["waiting"],
                        declared_gpu_memory_mb=(
                            mps["reserved_mb"]
                            if unit.gpu_reservation == "command"
                            else snapshot.declared_gpu_memory_mb
                        ),
                    )
                    error = error or mps["error"]
                except Exception as exc:
                    error = f"MPS job telemetry unavailable: {exc}"
            snapshots.append(
                replace(
                    snapshot,
                    containers_running=measured.get("containers_running"),
                    containers_total=measured.get("containers_total"),
                    measured_memory_mb=measured.get("measured_memory_mb"),
                    measured_cpu_cores=measured.get("measured_cpu_cores"),
                    node_cpu_load_1m=sample.get("cpu_load_1m"),
                    node_cpu_count=sample.get("cpu_count"),
                    resource_sample_age_s=age,
                    resource_error=error or measured.get("error", ""),
                )
            )
        return snapshots

    def _resource_state(self, node_ip):
        reading = self._resource_samples.get(node_ip)
        age = None if reading is None else time.monotonic() - reading[0]
        error = self._resource_errors.get(node_ip, "")
        if reading is None:
            return {}, age, error or "No physical resource sample received."
        if error or age > self._resource_max_age_s:
            return {}, age, error or "Physical resource sample is stale."
        return reading[1], age, ""

    async def node_capacity(self) -> dict[str, NodeCapacity]:
        capacity = self._ledger.node_capacity()
        for ip, cap in capacity.items():
            sample, _, _ = self._resource_state(ip)
            load, cpus = sample.get("cpu_load_1m"), sample.get("cpu_count")
            capacity[ip] = replace(cap, node_load_per_cpu=load / cpus if load is not None and cpus else None)
        return capacity

    async def warnings(self) -> list[str]:
        return list(self._warnings)

    async def ping(self) -> bool:
        return True

    async def startup_contract(self):
        """Return the immutable startup identity used by clients before reuse."""
        import copy

        return copy.deepcopy(self._startup_contract)


try:
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    class RayEnvRouter(EnvRouterCore):
        """Own node services so cleanup survives the death of an episode worker."""

        def __init__(self, config, train_rollout_node_ips=()):
            super().__init__(config, train_rollout_node_ips)
            self._node_services = {}
            self._node_handles = {}
            self._nodes_closing = False
            prewarm = dict(config.get("prewarm") or {})
            self._node_start_timeout_s = float(prewarm.get("timeout_s", 30))
            concurrency = int(prewarm.get("max_concurrency", 4))
            if self._node_start_timeout_s <= 0 or concurrency <= 0:
                raise ValueError("Node startup timeout and concurrency must be positive.")
            self._node_start_slots = asyncio.Semaphore(concurrency)
            health = dict(config.get("health") or {})
            self._health_interval_s = float(health.get("interval_s", 5))
            self._health_timeout_s = float(health.get("timeout_s", 30))
            self._health_max_failures = int(health.get("max_failures", 3))
            if min(self._health_interval_s, self._health_timeout_s, self._health_max_failures) <= 0:
                raise ValueError("Health probe interval, timeout and retry budget must be positive.")
            self._node_health = {u.node_ip: NodeHealth() for u in self._ledger._units.values()}
            self._health_tasks = {}
            self._resource_tasks = {}

        async def _poll_node_resources(self, node_ip):
            unit_ids = tuple(u.unit_id for u in self._ledger._units.values() if u.node_ip == node_ip)
            while not self._nodes_closing:
                try:
                    async with asyncio.timeout(self._resource_timeout_s):
                        service, _ = await asyncio.shield(self._node_task(node_ip))
                        sample = await service.resource_snapshot.remote(unit_ids, self._resource_timeout_s / 2)
                    self._resource_samples[node_ip] = (time.monotonic(), sample)
                    self._resource_errors.pop(node_ip, None)
                except Exception as exc:
                    self._resource_errors[node_ip] = f"{type(exc).__name__}: {exc}"
                await asyncio.sleep(self._resource_interval_s)

        def _create_node(self, node_ip):
            from psrl.workers.env_service.node import EnvNodeService

            nodes = {node["NodeManagerAddress"]: node["NodeID"] for node in ray.nodes() if node["Alive"]}
            service = (
                ray.remote(num_cpus=0)(EnvNodeService)
                .options(scheduling_strategy=NodeAffinitySchedulingStrategy(nodes[node_ip], soft=False))
                .remote(ray.get_runtime_context().current_actor, node_ip, self._gpu_identity_backend)
            )
            return service

        async def _start_node(self, node_ip):
            service = None
            try:
                async with asyncio.timeout(self._node_start_timeout_s):
                    async with self._node_start_slots:
                        service = self._create_node(node_ip)
                        self._node_handles[node_ip] = service
                        url = await service.ready.remote()
                        units = [u for u in self._ledger._units.values() if u.node_ip == node_ip]
                        if any(u.gpu_reservation in ("command", "auto") for u in units):
                            await service.check_gpu_command_support.remote()
                        indices = tuple(sorted({i for u in units for i in u.gpu_indices}))
                        readings = await service.prepare.remote(indices)
                        self._validate_device_budgets(units, readings)
                        return service, url
            except BaseException:
                if service is not None:
                    ray.kill(service, no_restart=True)
                    self._node_handles.pop(node_ip, None)
                raise

        @staticmethod
        def _validate_device_budgets(units, readings):
            for unit in units:
                for index, budget in zip(unit.gpu_indices, unit.gpu_memory_per_device_mb):
                    if budget > readings[index]["total_mb"]:
                        raise ValueError(f"GPU {index} budget exceeds physical device capacity.")

        async def _check_node(self, node_ip):
            state = self._node_health[node_ip]
            try:
                async with asyncio.timeout(self._health_timeout_s):
                    task = self._node_services.get(node_ip)
                    if task is not None and task.done() and not task.cancelled() and task.exception():
                        self._node_services.pop(node_ip)
                    service, _ = await asyncio.shield(self._node_task(node_ip))
                    units = [u for u in self._ledger._units.values() if u.node_ip == node_ip]
                    indices = tuple(sorted({i for u in units for i in u.gpu_indices}))
                    readings = await service.prepare.remote(indices)
                    self._validate_device_budgets(units, readings)
                    if readings:
                        leases = [
                            (lease.lease_id, lease.unit_id, lease.gpu_indices)
                            for lease in self._ledger._leases.values()
                            if lease.node_ip == node_ip
                            and lease.gpu_indices
                            and lease.gpu_reservation == "episode"
                            and not lease.gpu_lending
                        ]
                        memory = await service.episode_gpu_memory_snapshot.remote(indices, leases)
                        self._ledger.report_measurement(
                            node_ip,
                            {i: r["used_mb"] for i, r in memory["devices"].items()},
                            owned_mb_by_device=memory["owned_mb_by_device"],
                            attribution_errors=memory["attribution_errors"],
                        )
                    pending = await service.cleanup.remote()
                    state.success(time.monotonic(), bool(pending))
            except Exception as exc:
                state.fail(time.monotonic(), exc)
                if isinstance(exc, ray.exceptions.RayActorError):
                    active = any(lease.node_ip == node_ip for lease in self._ledger._leases.values())
                    bound = any(binding.unit.node_ip == node_ip for binding in self._gpu_bindings.values())
                    gpu_cleanup = any(lease.gpu_indices for lease in self._ledger.pending_reaped(node_ip))
                    if not active and not bound and not gpu_cleanup:
                        self._node_services.pop(node_ip, None)
                        self._node_handles.pop(node_ip, None)
                        self._resource_errors[node_ip] = "Node service died. Awaiting fresh resource measurements."
            return state

        def _health_task(self, node_ip, *, force=False):
            if self._nodes_closing:
                return None
            state = self._node_health[node_ip]
            task = self._health_tasks.get(node_ip)
            if task is not None and not task.done():
                return task
            if state.failures >= self._health_max_failures:
                return None
            if force or time.monotonic() - state.checked_at >= self._health_interval_s:
                task = asyncio.create_task(self._check_node(node_ip))
                self._health_tasks[node_ip] = task
                return task
            return None

        async def node_diagnostics(self, node_ip):
            """Describe health and retained ownership without changing admission state."""
            if node_ip not in self._node_health:
                raise ValueError("Node has no configured environment unit.")
            state = self._node_health[node_ip]
            units = {u.unit_id for u in self._ledger._units.values() if u.node_ip == node_ip}
            return {
                "node_ip": node_ip,
                "healthy": state.available,
                "failures": state.failures,
                "retry_exhausted": state.failures >= self._health_max_failures,
                "error": state.error,
                "pending_cleanup": state.pending_cleanup,
                "active_leases": [x.lease_id for x in self._ledger._leases.values() if x.node_ip == node_ip],
                "pending_reaped": [x.lease_id for x in self._ledger.pending_reaped(node_ip)],
                "blocked_units": sorted(units & self._ledger._blocked_units),
                "gpu_commands": {
                    key: row.state
                    for key, row in self._gpu_commands.requests.items()
                    if row.unit_id in units and row.state != "completed"
                },
                "lending_phases": {key: binding.phase for key, binding in self._gpu_bindings.items() if key in units},
            }

        async def recover_node(self, node_ip):
            """Run one operator requested physical probe without clearing ownership or quarantine."""
            await self.node_diagnostics(node_ip)
            if self._nodes_closing:
                raise RuntimeError("Node services are closing.")
            task = self._health_tasks.get(node_ip)
            if task is None or task.done():
                state = self._node_health[node_ip]
                state.failures = 0
                state.error = "Administrative recovery is awaiting physical checks."
                task = asyncio.create_task(self._check_node(node_ip))
                self._health_tasks[node_ip] = task
            await asyncio.shield(task)
            return await self.node_diagnostics(node_ip)

        async def node_capacity(self):
            capacity = await super().node_capacity()
            for ip, cap in capacity.items():
                self._health_task(ip)
                state = self._node_health[ip]
                capacity[ip] = replace(cap, available=state.available, reason=state.error)
            return capacity

        def _node_task(self, node_ip):
            if self._nodes_closing:
                raise RuntimeError("Node services are closing.")
            if node_ip not in {u.node_ip for u in self._ledger._units.values()}:
                raise ValueError(f"Node {node_ip!r} has no configured environment unit.")
            if node_ip not in self._node_services:
                task = asyncio.create_task(self._start_node(node_ip))
                # Observe background failures while retaining them for the first consumer.
                task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
                self._node_services[node_ip] = task
            if node_ip not in self._resource_tasks:
                self._resource_tasks[node_ip] = asyncio.create_task(self._poll_node_resources(node_ip))
            return self._node_services[node_ip]

        async def begin_prewarm(self):
            """Submit one bounded startup per configured node without waiting for readiness."""
            nodes = sorted({u.node_ip for u in self._ledger._units.values()})
            for node_ip in nodes:
                self._node_task(node_ip)
            return nodes

        async def wait_prewarm(self):
            """Join the same startup tasks used by admission without creating leases."""
            nodes = await self.begin_prewarm()
            await asyncio.gather(*(asyncio.shield(self._node_task(ip)) for ip in nodes))
            return nodes

        async def shutdown_nodes(self):
            """Stop owned startup tasks and services after all leases have been released."""
            if self._ledger._leases:
                raise RuntimeError("Cannot close node services with active environment leases.")
            for node_ip in tuple(self._ledger._reaped):
                async with asyncio.timeout(self._health_timeout_s):
                    service, _ = await asyncio.shield(self._node_task(node_ip))
                    await service.cleanup.remote()
                if self._ledger._reaped.get(node_ip):
                    raise RuntimeError("Cannot close node services before physical cleanup is acknowledged.")
            self._nodes_closing = True
            for task in self._resource_tasks.values():
                task.cancel()
            await asyncio.gather(*self._resource_tasks.values(), return_exceptions=True)
            for task in self._health_tasks.values():
                task.cancel()
            await asyncio.gather(*self._health_tasks.values(), return_exceptions=True)
            tasks = list(self._node_services.values())
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            errors = []
            for service in list(self._node_handles.values()):
                try:
                    await asyncio.wait_for(service.close.remote(), timeout=5)
                except Exception as exc:
                    errors.append(repr(exc))
                finally:
                    ray.kill(service, no_restart=True)
            self._node_handles.clear()
            await self.close_gpu_control_clients()
            if errors:
                raise RuntimeError(f"Node service shutdown errors: {errors!r}.")

        async def _gpu_command_node(self, node_ip):
            node, _ = await asyncio.shield(self._node_task(node_ip))
            return node

        async def bind_rollout_gpu(self, unit_id, server, coordinator):
            """Bind a verified replica before this unit can admit an episode."""
            from psrl.workers.env_service.lending import GpuLendingBinding

            unit = self._ledger._units[unit_id]
            await server.validate_gpu_lending.remote()
            if unit_id in self._gpu_bindings or unit.rollout_replica_rank is None:
                raise ValueError("GPU lending binding is duplicate or not configured.")
            node, _ = await asyncio.shield(self._node_task(unit.node_ip))
            await node.gpu_lending_snapshot.remote(unit.gpu_indices)
            self._gpu_bindings[unit_id] = GpuLendingBinding(server, node, unit, self._lending_config, coordinator)
            self._ledger._blocked_units.discard(unit_id)

        async def try_admit(self, session_id, demand, node_ip=None, measured_gpu_used_mb=None):
            if self._lending_unavailable(demand, node_ip):
                return Admission(status="reject", reason="Eligible GPU lending units are quarantined.")
            self._ensure_reaper()
            self._ledger.reap()
            node_ips = [node_ip] if node_ip else list({unit.node_ip for unit in self._ledger._units.values()})
            urls = {}
            for ip in node_ips:
                if ip not in self._node_health:
                    return Admission(status="reject", reason="Node has no configured environment unit.")
                state = self._node_health[ip]
                task = self._health_task(ip, force=state.available)
                if task is not None:
                    await asyncio.shield(task)
                if state.available and not self._ledger._reaped.get(ip):
                    _, urls[ip] = await asyncio.shield(self._node_task(ip))
            if urls:
                admission = self._ledger.try_admit(session_id, demand, node_ip, reap=False, available_node_ips=urls)
                if admission.lease is not None:
                    if admission.lease.gpu_execution_backend == "mps":
                        lease = self._ledger._leases[admission.lease.lease_id]
                        service = await self._gpu_command_node(lease.node_ip)
                        try:
                            lease.mps_pipe, lease.mps_ipc = await service.register_mps_lease.remote(
                                self._ledger._units[lease.unit_id], lease
                            )
                        except Exception:
                            self._ledger.retire(lease.lease_id)
                            raise
                        admission = replace(admission, lease=replace(lease))
                    return replace(
                        admission, lease=replace(admission.lease, node_service_url=urls[admission.lease.node_ip])
                    )
                if node_ip or len(urls) == len(node_ips):
                    return admission
            if all(self._node_health[ip].failures >= self._health_max_failures for ip in node_ips):
                return Admission(status="reject", reason="Node health retry budget exhausted.")
            return Admission(status="wait", reason="Eligible nodes are full, unhealthy or awaiting cleanup.")

    # No Ray CPU reservation: this actor does bookkeeping, and reserving a core could
    # fail to schedule on a fully packed cluster.
    EnvRouter = ray.remote(num_cpus=0)(RayEnvRouter)
except ImportError:  # pragma: no cover
    EnvRouter = None


def create_env_router(config: Mapping, train_rollout_node_ips: Iterable[str] = ()):
    """
    Create (or reuse) the named router actor and wait until it answers.

    Args:
        config (Mapping): The `psrl.env_service` section as a plain dict.
        train_rollout_node_ips (Iterable[str]): Nodes hosting train or rollout GPUs.

    Returns:
        ray.actor.ActorHandle: A handle to the router.
    """
    import ray

    if EnvRouter is None:  # pragma: no cover
        raise RuntimeError("Ray is required to create the EnvRouter actor.")
    name = str(config.get("router_name", DEFAULT_ROUTER_NAME))
    train_rollout_node_ips = tuple(train_rollout_node_ips)
    expected = router_contract(config, train_rollout_node_ips)
    handle = EnvRouter.options(name=name, get_if_exists=True).remote(dict(config), train_rollout_node_ips)
    try:
        actual = ray.get(handle.startup_contract.remote())
    except AttributeError as exc:
        raise ValueError("EnvRouter has no startup contract. Stop the incompatible service after cleanup.") from exc
    verify_router_contract(expected, actual)
    if (config.get("prewarm") or {}).get("enable", True):
        ray.get(handle.begin_prewarm.remote())
    return handle
