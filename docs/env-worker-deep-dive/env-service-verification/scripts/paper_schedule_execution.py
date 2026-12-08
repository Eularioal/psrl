"""Execute paper allocations through explicit component migration contracts."""

import asyncio
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Continuation:
    """Keep model, code and data versions with transferable pending work."""

    component: str
    model_version: str
    code_version: str
    data_version: str
    pending_ids: tuple[str, ...]
    payload: object


class MigrationEndpoint(Protocol):
    """Expose the paper's interruptible migration operations."""

    async def quiesce(self) -> Continuation: ...

    async def offload(self) -> None: ...

    async def released_devices(self) -> set[str]: ...

    async def onload(self, devices: tuple[str, ...], state: Continuation) -> None: ...

    async def resume(self, state: Continuation) -> None: ...


class MigrationCoordinator:
    """Fence admission until all donors physically release and recipients load."""

    def __init__(self, endpoints, placement, *, quiesce_order, timeout_s=60):
        self.endpoints = endpoints
        self.placement = {name: tuple(devices) for name, devices in placement.items()}
        self.devices = {device for devices in placement.values() for device in devices}
        self.timeout_s = timeout_s
        self.quiesce_order = tuple(quiesce_order)
        if len(self.quiesce_order) != len(endpoints) or set(self.quiesce_order) != set(endpoints):
            raise ValueError("Migration requires an explicit drain order covering every component.")
        self.lock = asyncio.Lock()
        self.failed = False
        self.saved_states = {}
        self.events = []
        self._validate(self.placement)

    def _validate(self, placement):
        devices = [device for group in placement.values() for device in group]
        if set(placement) != set(self.endpoints) or any(not group for group in placement.values()):
            raise ValueError("Every live component needs an endpoint and a nonempty placement.")
        if len(set(devices)) != len(devices) or not set(devices) <= self.devices:
            raise ValueError("Exclusive paper allocations require unique physical GPU identities.")

    async def migrate(self, placement):
        placement = {name: tuple(devices) for name, devices in placement.items()}
        self._validate(placement)
        async with self.lock:
            if self.failed:
                raise RuntimeError("A failed handoff requires explicit recovery before further scheduling.")
            changed = [name for name in self.quiesce_order if placement[name] != self.placement[name]]
            if not changed:
                return
            states = {}
            try:
                async with asyncio.timeout(self.timeout_s):
                    # A producer may need a final tool response to reach its interruption boundary.
                    self.saved_states = {}
                    for name in changed:
                        state = await self.endpoints[name].quiesce()
                        states[name] = state
                        self.saved_states[name] = state
                        if state.component != name or len(state.pending_ids) != len(set(state.pending_ids)):
                            raise RuntimeError("Migration state has invalid component or request identity.")
                        if not all((state.model_version, state.code_version, state.data_version)):
                            raise RuntimeError("Migration state must retain model, code and data versions.")
                    self.events.append(dict(phase="quiesced", components=changed))
                    await self._settle(self.endpoints[name].offload() for name in changed)
                    released = await asyncio.gather(*(self.endpoints[name].released_devices() for name in changed))
                    for name, actual in zip(changed, released):
                        if set(self.placement[name]) != set(actual):
                            raise RuntimeError(f"Physical release is unconfirmed for {name!r}.")
                    self.events.append(dict(phase="released", placement=self.placement))
                    await self._settle(self.endpoints[name].onload(placement[name], states[name]) for name in changed)
                    self.events.append(dict(phase="loaded", placement=placement))
                    for name in reversed(changed):
                        await self.endpoints[name].resume(states[name])
                self.placement = placement
                self.events.append(dict(phase="committed", placement=placement))
            except BaseException:
                self.failed = True
                self.events.append(
                    dict(
                        phase="failed",
                        components=changed,
                        saved_pending={name: state.pending_ids for name, state in states.items()},
                    )
                )
                raise

    @staticmethod
    async def _settle(operations):
        results = await asyncio.gather(*operations, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result


@dataclass(frozen=True)
class ComparisonBudget:
    """Freeze the permitted resources and workload of one performance arm."""

    gpu_uuids: tuple[str, ...]
    tool_cpu_cores: int
    tool_memory_bytes: int
    total_cpu_cores: int
    total_memory_bytes: int
    model_hash: str
    tasks_hash: str
    source_hash: str
    steps: int
    groups_per_step: int
    trajectories_per_group: int
    max_model_requests: int
    command_timeout_s: int
    arm_timeout_s: int
    calibration_budget_s: int
    backend: str

    def __post_init__(self):
        values = (
            self.tool_cpu_cores,
            self.tool_memory_bytes,
            self.total_cpu_cores,
            self.total_memory_bytes,
            self.steps,
            self.groups_per_step,
            self.trajectories_per_group,
            self.max_model_requests,
            self.command_timeout_s,
            self.arm_timeout_s,
            self.calibration_budget_s,
        )
        if any(value <= 0 for value in values) or not self.gpu_uuids:
            raise ValueError("Comparison budgets must be positive and include physical GPU identities.")
        if len(self.gpu_uuids) != len(set(self.gpu_uuids)):
            raise ValueError("The physical GPU budget contains duplicate identities.")
        if self.tool_cpu_cores > self.total_cpu_cores or self.tool_memory_bytes > self.total_memory_bytes:
            raise ValueError("The tool budget exceeds the whole job budget.")
        if not all((self.model_hash, self.tasks_hash, self.source_hash, self.backend)):
            raise ValueError("Comparison budgets require versioned model, tasks, source and backend.")


REQUIRED_CAPABILITIES = {
    "rlinf_paper": {"cycle_profile", "temporal_offload", "spatial_pipeline", "batch_granularity", "plan_applied"},
    "dynarl_paper": {
        "all_component_prediction",
        "tool_reallocation",
        "native_reshard",
        "physical_handoff",
        "request_priority",
        "engine_prefix_match",
        "online_model_update",
    },
    "episode_static": {"episode_holding", "fixed_first_fit"},
    "command_static": {"command_release", "fixed_first_fit"},
    "env_full": {"command_release", "resident_surplus", "whole_gpu_lending"},
}


def validate_comparison(budgets, capabilities):
    """Reject unfair budgets and unimplemented formal arms before GPU launch."""
    required = set(REQUIRED_CAPABILITIES)
    if set(budgets) != required or set(capabilities) != required:
        raise ValueError("Formal comparison requires both paper baselines, both static pools and Env full.")
    first = next(iter(budgets.values()))
    if first.steps not in (2, 10):
        raise ValueError("Formal comparisons require the established two or ten step workload.")
    for name, budget in budgets.items():
        if budget != first:
            raise ValueError(f"Resource or workload budget differs for {name!r}.")
        missing = REQUIRED_CAPABILITIES[name] - set(capabilities[name])
        if missing:
            raise ValueError(f"Execution evidence missing for {name!r}: {sorted(missing)!r}.")
