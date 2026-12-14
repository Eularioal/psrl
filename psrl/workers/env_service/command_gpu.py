"""Serialize GPU command reservations while retaining host resource leases."""

import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass


@dataclass
class CommandRequest:
    """Identify one command across retries and delayed acknowledgements."""

    lease_id: str
    container_id: str
    unit_id: str
    state: str = "waiting"
    epoch: int = 0
    error: str | None = None
    returned_at: float | None = None
    tag: str = ""
    telemetry: dict | None = None
    admission_memory: dict | None = None
    shared_owner: str | None = None
    shared_mode: str | None = None
    baseline: dict | None = None
    gpu_uuids: tuple[str, ...] = ()
    fixed_target: str | None = None
    capacity_wait: bool = False


class GpuCommandScheduler:
    """Reserve before enabling devices and revoke devices before releasing capacity."""

    def __init__(self, ledger, get_node):
        self.ledger = ledger
        self.get_node = get_node
        self.locks = defaultdict(asyncio.Lock)
        self.requests: dict[str, CommandRequest] = {}
        self.epochs: dict[str, int] = defaultdict(int)
        self.returns: dict[str, asyncio.Task] = {}
        self.return_timeout_s = 30.0
        self.shared_servers = {}
        self.shared_deadlines = {}
        self.shared_max_command_s = 30.0
        self.reuse_sleeping = True
        self.resident_enabled = True
        self.shared_margin_mb = 1024
        self.placement_policy = "least_pressure"
        self.environment_units = frozenset()
        self.rotation = defaultdict(int)
        self.partition_states = {}
        self.borrowed_command_cap = 0
        self.partition_returns = defaultdict(int)

    async def set_partition_state(self, unit_id, state):
        """Serialize role changes with pending admission and physical return."""
        if unit_id not in self.shared_servers:
            raise ValueError("Partition changes require a bound rollout unit.")
        if state not in ("resident", "draining", "draining_shared", "borrowed", "restoring", "quarantined"):
            raise ValueError("Unknown command pool partition state.")
        async with self._lock(unit_id):
            self.partition_states[unit_id] = state

    def partition_snapshot(self, include_dedicated=False):
        """Expose pressure in each pool without changing host lease ownership."""
        result = {}
        units = self.shared_servers
        if include_dedicated:
            units = {
                unit.unit_id for unit in self.ledger._units.values()
                if unit.gpu_indices and unit.gpu_reservation == "command"
            }
        for unit_id in units:
            lock = self._lock(unit_id)
            peers = [r for r in self.requests.values() if self._lock(r.unit_id) is lock]
            result[unit_id] = {
                "capacity_wait": sum(r.state == "waiting" and r.capacity_wait for r in peers),
                "state": self.partition_states.get(unit_id, "resident"),
                "waiting": sum(r.state == "waiting" for r in peers),
                "shared_active": sum(r.shared_owner is not None and r.state in ("active", "returning") for r in peers),
                "active": sum(r.unit_id == unit_id and r.state in ("active", "returning") for r in peers),
                "returned_commands": self.partition_returns[lock],
            }
        return result

    def _lease(self, lease_id):
        lease = self.ledger._leases.get(lease_id)
        if lease is None or lease.gpu_reservation != "command" or not lease.gpu_indices:
            raise RuntimeError("GPU commands require a live command reservation lease.")
        if lease.gpu_closing:
            raise RuntimeError("GPU command lease is closing for cleanup.")
        return lease

    def _node_indices(self, node_ip):
        return tuple(
            sorted({i for unit in self.ledger._units.values() if unit.node_ip == node_ip for i in unit.gpu_indices})
        )

    def _lock(self, unit_id):
        unit = self.ledger._units[unit_id]
        key = (unit.node_ip, unit.command_gpu_pool) if unit.command_gpu_pool else unit_id
        return self.locks[key]

    def _candidates(self, lease):
        home = self.ledger._units[lease.unit_id]
        if not lease.gpu_candidate_unit_ids:
            return (home,)
        allowed = set(lease.gpu_candidate_unit_ids)
        return tuple(u for u in self.ledger.command_candidates(home, lease.demand) if u.unit_id in allowed)

    def _admission(self, request):
        unit = self.ledger._units[request.unit_id]
        return {
            "status": "granted",
            "epoch": request.epoch,
            "unit_id": request.unit_id,
            "node_ip": unit.node_ip,
            "gpu_indices": unit.gpu_indices,
            "gpu_uuids": request.gpu_uuids,
        }

    async def acquire(self, lease_id, container_id, request_id, tag=""):
        """Try available devices in the local pool without charging host resources again."""
        lease = self._lease(lease_id)
        async with self._lock(lease.unit_id):
            lease = self._lease(lease_id)
            request = self.requests.get(request_id)
            if request is not None:
                if (request.lease_id, request.container_id, request.tag) != (lease_id, container_id, tag):
                    raise RuntimeError("GPU request identity does not match its owner.")
                if request.state == "active":
                    return self._admission(request)
                if request.state != "waiting":
                    raise RuntimeError("GPU command request is retired or quarantined.")
            else:
                if any(r.lease_id == lease_id and r.state in ("waiting", "active") for r in self.requests.values()):
                    raise RuntimeError("A lease may have only one pending GPU command.")
                request = CommandRequest(lease_id, container_id, lease.unit_id, tag=tag)
                self.requests[request_id] = request
                self.ledger._gpu_command_waiters[request_id] = lease.unit_id
            if any(r.lease_id == lease_id and r.state in ("returning", "quarantined") for r in self.requests.values()):
                return {"status": "wait"}
            candidates = self._candidates(lease)
            if not lease.gpu_candidate_unit_ids and lease.unit_id in self.ledger._blocked_units:
                raise RuntimeError("GPU command unit awaits verified cleanup.")
            # One FIFO per explicit local pool prevents younger sessions from bypassing waiters.
            lock = self._lock(lease.unit_id)
            head = next(k for k, r in self.requests.items() if r.state == "waiting" and self._lock(r.unit_id) is lock)
            if head != request_id:
                return {"status": "wait"}
            request.capacity_wait = False
            if self.placement_policy == "fixed_rotation":
                # Bare Science adapter. Once assigned, the request waits for exactly this device.
                devices = sorted(u.unit_id for u in candidates if u.shared_rollout_replica_rank is None)
                if not devices:
                    raise RuntimeError("Fixed tool placement requires a dedicated device.")
                if request.fixed_target is None:
                    request.fixed_target = devices[self.rotation[lock] % len(devices)]
                    self.rotation[lock] += 1
                candidates = tuple(u for u in candidates if u.unit_id == request.fixed_target)
            primary = self.environment_units
            refused = set()
            candidates = sorted(
                candidates,
                key=lambda u: (
                    u.unit_id not in primary,
                    (
                        0
                        if u.shared_rollout_replica_rank is None
                        else 1
                        if self.partition_states.get(u.unit_id) == "borrowed"
                        else 2
                    ),
                    (
                        self.ledger._effective_gpu_mb(u, self.ledger._clock()) / u.gpu_memory_mb
                        if self.placement_policy == "least_pressure"
                        else 0
                    ),
                    u.unit_id != lease.unit_id if self.placement_policy == "least_pressure" else False,
                    u.unit_id,
                ),
            )
            for unit in candidates:
                if primary and unit.unit_id not in primary and refused != primary:
                    break
                if unit.unit_id in self.ledger._blocked_units:
                    continue
                role = self.partition_states.get(unit.unit_id, "resident")
                if unit.unit_id in primary and unit.shared_rollout_replica_rank is not None and role != "borrowed":
                    continue
                if role not in ("resident", "draining_shared", "borrowed"):
                    continue
                if unit.shared_rollout_replica_rank is not None and not self.resident_enabled and role != "borrowed":
                    continue
                active = sum(
                    r.unit_id == unit.unit_id and r.state in ("active", "returning", "quarantined")
                    for r in self.requests.values()
                )
                cap = self.borrowed_command_cap if role == "borrowed" else unit.max_gpu_commands
                if cap and active >= cap:
                    refused.add(unit.unit_id)
                    continue
                if self.ledger._declared_gpu_mb(unit) + lease.demand.gpu_memory_mb > unit.gpu_memory_mb:
                    refused.add(unit.unit_id)
                    continue
                request.unit_id = unit.unit_id
                try:
                    if unit.shared_rollout_replica_rank is not None:
                        server = self.shared_servers[unit.unit_id]
                        request.shared_owner = request_id
                        request.shared_mode = await server.acquire_env_command.remote(request_id, self.reuse_sleeping)
                        if request.shared_mode is None:
                            request.shared_owner = None
                            continue
                    result = await self._grant(lease, request, request_id, unit, lease_id, container_id)
                    if result["status"] == "granted":
                        return result
                    refused.add(unit.unit_id)
                    await self._release_model(request)
                except BaseException:
                    request.state = "quarantined"
                    self.ledger.block_gpu_cleanup(lease_id, unit.unit_id)
                    raise
            request.capacity_wait = bool(primary) and primary.issubset(refused)
            return {"status": "wait"}

    async def _grant(self, lease, request, request_id, unit, lease_id, container_id):
        node = await self.get_node(lease.node_ip)
        commands = [
            (r.lease_id, r.container_id, r.epoch)
            for r in self.requests.values()
            if r.unit_id == unit.unit_id and r.state in ("active", "returning")
        ]
        memory = await node.gpu_command_memory_snapshot.remote(self._node_indices(lease.node_ip), commands)
        if self.ledger._leases.get(lease_id) is not lease or unit.unit_id in self.ledger._blocked_units:
            raise RuntimeError("GPU command lease expired during telemetry.")
        readings = memory["devices"]
        request.baseline = readings
        self.ledger.report_measurement(lease.node_ip, {i: r["used_mb"] for i, r in readings.items()})
        if self.placement_policy == "fixed_rotation":
            # Plain conservative bound for the external tool: no attribution credits or ranking.
            used = sum(readings[i]["used_mb"] for i in unit.gpu_indices) + self.ledger._declared_gpu_mb(unit)
        else:
            used = self.ledger._effective_gpu_mb(unit, self.ledger._clock(), memory["owned_mb"])
        headroom = max(0, unit.model_headroom_mb - self.shared_margin_mb) if request.shared_mode == "sleeping" else 0
        used -= headroom * len(unit.gpu_indices)
        request.admission_memory = {
            "model_mode": request.shared_mode,
            "model_headroom_per_device_mb": unit.model_headroom_mb - headroom,
            "effective_mb": used,
            "owned_mb": memory["owned_mb"],
            "attribution_errors": memory["attribution_errors"],
        }
        physical_capacity = sum(readings[index]["total_mb"] for index in unit.gpu_indices)
        if used + lease.demand.gpu_memory_mb > min(unit.gpu_memory_mb, physical_capacity):
            return {"status": "wait"}
        device_used = (
            (used,)
            if len(unit.gpu_indices) == 1
            else tuple(x - headroom for x in self.ledger._effective_gpu_by_device(unit, self.ledger._clock()))
        )
        request.admission_memory["effective_per_device_mb"] = dict(zip(unit.gpu_indices, device_used))
        if any(
            occupied + requested > min(budget, readings[index]["total_mb"])
            for index, occupied, requested, budget in zip(
                unit.gpu_indices, device_used, lease.demand.device_memory(unit), unit.gpu_memory_per_device_mb
            )
        ):
            return {"status": "wait"}
        self.epochs[lease_id] += 1
        request.epoch = self.epochs[lease_id]
        request.state = "enabling"
        lease.gpu_active = True
        self.ledger._gpu_allocations[lease_id] = unit.unit_id
        if lease.gpu_candidate_indices:
            request.gpu_uuids = tuple(readings[i]["uuid"] for i in unit.gpu_indices)
        try:
            arguments = (lease_id, container_id, unit.gpu_indices, request.epoch)
            if lease.gpu_candidate_indices:
                await node.grant_gpu_command.remote(*arguments, candidate_indices=lease.gpu_candidate_indices)
            else:
                await node.grant_gpu_command.remote(*arguments)
            if self.ledger._leases.get(lease_id) is not lease:
                raise RuntimeError("GPU command lease expired during device activation.")
        except BaseException:
            request.state = "quarantined"
            self.ledger.block_gpu_cleanup(lease_id, unit.unit_id)
            raise
        request.state = "active"
        self.ledger._gpu_command_waiters.pop(request_id, None)
        if request.shared_owner:
            self.shared_deadlines[request_id] = asyncio.create_task(self._expire_shared(lease, request_id, request))
        return self._admission(request)

    async def _release_model(self, request):
        if request.shared_owner:
            await self.shared_servers[request.unit_id].release_env_command.remote(request.shared_owner)
            task = self.shared_deadlines.pop(request.shared_owner, None)
            if task is not None and task is not asyncio.current_task():
                task.cancel()
            request.shared_owner = None

    async def _expire_shared(self, lease, request_id, request):
        """Bound model control delay by removing only the timed out environment lease."""
        await asyncio.sleep(self.shared_max_command_s)
        async with self._lock(lease.unit_id):
            if request.state not in ("active", "returning") or not request.shared_owner:
                return
            lease.gpu_closing = True
            request.state = "quarantined"
            request.error = "Shared GPU command exceeded its service deadline."
            selected = self.ledger._units[request.unit_id]
            self.ledger.block_gpu_cleanup(lease.lease_id, request.unit_id)
            try:
                node = await self.get_node(lease.node_ip)
                async with asyncio.timeout(self.return_timeout_s):
                    await node.remove_gpu_lease.remote(lease.lease_id)
                    await node.confirm_gpu_return.remote(
                        selected.gpu_indices, request.baseline, selected.model_headroom_mb
                    )
                    await self._release_model(request)
                lease.gpu_active = False
            except Exception as exc:
                request.error += f" Cleanup unconfirmed: {exc!r}."

    def return_status(self, lease_id, request_id, epoch):
        """Read an owned command without allowing a stale acknowledgement to change state."""
        request = self.requests.get(request_id)
        if request is None or request.lease_id != lease_id or request.epoch != epoch:
            raise RuntimeError("GPU command release has a stale owner or epoch.")
        return {"state": request.state, "error": request.error, "returned_at": request.returned_at}

    async def begin_return(self, lease_id, request_id, epoch):
        """Acknowledge service ownership of a bounded return task while retaining capacity."""
        self.return_status(lease_id, request_id, epoch)
        request = self.requests[request_id]
        async with self._lock(request.unit_id):
            self.return_status(lease_id, request_id, epoch)
            if request.state in ("returning", "completed", "quarantined"):
                return self.return_status(lease_id, request_id, epoch)
            if request.state != "active":
                raise RuntimeError("GPU command is not in an active phase.")
            lease = self._lease(lease_id)
            request.state = "returning"
            self.returns[request_id] = asyncio.create_task(self._return(lease, request))
            return self.return_status(lease_id, request_id, epoch)

    async def _return(self, lease, request):
        """Perform device I/O outside the unit lock and commit the acknowledgement under it."""
        try:
            async with asyncio.timeout(self.return_timeout_s):
                node = await self.get_node(lease.node_ip)
                readings = await node.revoke_gpu_command.remote(
                    lease.lease_id,
                    request.container_id,
                    self.ledger._units[request.unit_id].gpu_indices,
                    request.epoch,
                    self._node_indices(lease.node_ip),
                )
            async with self._lock(request.unit_id):
                if self.ledger._leases.get(lease.lease_id) is not lease:
                    raise RuntimeError("GPU command lease expired during return.")
                if request.state != "returning":
                    raise RuntimeError("GPU command was quarantined before return completed.")
                self.ledger.report_measurement(lease.node_ip, {i: r["used_mb"] for i, r in readings.items()})
                request.telemetry = next(iter(readings.values())).get("task_telemetry")
                await self._release_model(request)
                lease.gpu_active = False
                self.ledger._gpu_allocations.pop(lease.lease_id, None)
                request.returned_at = time.time()
                request.state = "completed"
                self.partition_returns[self._lock(request.unit_id)] += 1
        except BaseException as exc:
            async with self._lock(request.unit_id):
                request.error = f"{type(exc).__name__}: {exc}"
                request.state = "quarantined"
                self.ledger.block_gpu_cleanup(lease.lease_id, request.unit_id)

    async def release(self, lease_id, request_id, epoch):
        """Join service owned return without letting a cancelled caller abandon cleanup."""
        await self.begin_return(lease_id, request_id, epoch)
        request = self.requests[request_id]
        task = self.returns.get(request_id)
        if task is not None:
            await asyncio.shield(task)
        status = {"state": request.state, "error": request.error, "returned_at": request.returned_at}
        if status["state"] != "completed":
            raise RuntimeError(f"GPU command return failed: {status['error']}")
        return status

    async def cancel(self, lease_id, request_id):
        """Retire a queued request or return an acknowledged active command."""
        request = self.requests.get(request_id)
        if request is None:
            lease = self._lease(lease_id)
            async with self._lock(lease.unit_id):
                request = self.requests.get(request_id)
                if request is None:
                    self.requests[request_id] = CommandRequest(lease_id, "", lease.unit_id, "cancelled")
                    return
        if request.lease_id != lease_id:
            raise RuntimeError("Cannot cancel another lease's GPU command.")
        async with self._lock(request.unit_id):
            if request.state == "waiting":
                request.state = "cancelled"
                self.ledger._gpu_command_waiters.pop(request_id, None)
                return
            active = request.state in ("active", "returning", "quarantined")
        if active:
            await self.release(lease_id, request_id, request.epoch)

    async def wait_returns(self, lease_id):
        """Reject deferred command failures before an episode result is accepted."""
        lease = self._lease(lease_id)
        async with self._lock(lease.unit_id):
            requests = [(key, r) for key, r in self.requests.items() if r.lease_id == lease_id]
            pending = [self.returns[key] for key, _ in requests if key in self.returns]
        if pending:
            await asyncio.shield(asyncio.gather(*pending))
        for _, request in requests:
            if request.state not in ("completed", "cancelled"):
                raise RuntimeError(f"GPU command is not safely completed: {request.state}, {request.error}")

    def reports(self, lease_id):
        self._lease(lease_id)
        return [
            {
                "request_id": key,
                "tag": request.tag,
                "unit_id": request.unit_id,
                "gpu_indices": self.ledger._units[request.unit_id].gpu_indices,
                "gpu_uuids": request.gpu_uuids,
                "state": request.state,
                "telemetry": request.telemetry,
                "admission_memory": request.admission_memory,
            }
            for key, request in self.requests.items()
            if request.lease_id == lease_id
        ]

    async def telemetry(self, lease_id, request_id):
        lease = self._lease(lease_id)
        request = self.requests.get(request_id)
        if request is None:
            return None
        if request.lease_id != lease_id:
            raise RuntimeError("GPU telemetry request belongs to another lease.")
        if request.state not in ("active", "returning"):
            return request.telemetry
        node = await self.get_node(lease.node_ip)
        return await node.gpu_job_telemetry.remote(lease_id, request.container_id, request.epoch)

    async def finish(self, lease_id, unit_id):
        """Remove the lease's containers before retiring uncertain command state."""
        async with self._lock(unit_id):
            lease = self.ledger._leases.get(lease_id)
            if lease is not None:
                lease.gpu_closing = True
            self.ledger.block_gpu_cleanup(lease_id, unit_id)
            self.ledger.block_gpu_cleanup(lease_id, self.ledger._gpu_allocations.get(lease_id, unit_id))
            pending = [
                self.returns[k] for k, r in self.requests.items() if r.lease_id == lease_id and k in self.returns
            ]
        if pending:
            await asyncio.shield(asyncio.gather(*pending))
        async with self._lock(unit_id):
            self.ledger.block_gpu_cleanup(lease_id, unit_id)
            self.ledger.block_gpu_cleanup(lease_id, self.ledger._gpu_allocations.get(lease_id, unit_id))
            unit = self.ledger._units[unit_id]
            node = await self.get_node(unit.node_ip)
            await node.remove_gpu_lease.remote(lease_id)
            readings = await node.gpu_lending_snapshot.remote(self._node_indices(unit.node_ip))
            self.ledger.report_measurement(unit.node_ip, {i: r["used_mb"] for i, r in readings.items()})
            for key in [key for key, request in self.requests.items() if request.lease_id == lease_id]:
                request = self.requests[key]
                if request.shared_owner:
                    if request.baseline is not None:
                        selected = self.ledger._units[request.unit_id]
                        await node.confirm_gpu_return.remote(
                            selected.gpu_indices, request.baseline, selected.model_headroom_mb
                        )
                    await self._release_model(request)
                del self.requests[key]
                self.returns.pop(key, None)
                self.ledger._gpu_command_waiters.pop(key, None)
            self.epochs.pop(lease_id, None)
            lease = self.ledger._leases.get(lease_id)
            if lease is not None:
                lease.gpu_active = False
            self.ledger._gpu_allocations.pop(lease_id, None)
            for blocked in tuple(self.ledger._gpu_cleanup_pending.get(lease_id, ())):
                self.ledger.confirm_gpu_cleanup(lease_id, blocked)
