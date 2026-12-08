"""Apply paper resource decisions within the unchanged rollout and training workflow."""

import hashlib
import json
import math
from pathlib import Path

from paper_dynarl_scheduler import Component, DynamicPlanner
from paper_rlinf_scheduler import CycleProfile, WorkflowPlanner
from rollout_resource_topology import ResourceTopology

ROLES = ("training", "rollout", "tool")


def legal_allocations(training_available):
    return ResourceTopology().allocations(training_available)


class RolloutResourcePolicy:
    """Separate the paper allocation rules from device ownership and command execution."""

    def __init__(self, name, profile, *, groups, topology=None):
        if name not in ("rlinf_fixed_workflow", "dynarl_rollout"):
            raise ValueError(f"Unknown rollout resource policy {name!r}.")
        self.name, self.groups = name, groups
        self.topology = topology or ResourceTopology()
        raw = Path(profile).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.profile = json.loads(raw)
        if self.profile["groups"] != groups or self.profile["schema"] != 2:
            raise ValueError("Calibration must match the fixed rollout batch and current topology schema.")
        if not self.profile.get("calibration_task_hash") or not self.profile.get("runtime_fingerprint"):
            raise ValueError("Calibration requires independent task and runtime fingerprints.")
        if self.profile["generation_devices"] != list(self.topology.generation_devices):
            raise ValueError("Calibration and execution must have identical physical endpoint coverage.")
        self.rows = self.profile["joint_profiles"]
        legal = self.topology.allocations(True)
        for row in self.rows:
            if row["allocation"] not in legal or sum(r["allocation"] == row["allocation"] for r in self.rows) != 1:
                raise ValueError("Each joint profile must identify one unique executable placement.")
            if (
                not row.get("evidence")
                or not math.isfinite(row["rollout_s"])
                or row["rollout_s"] <= 0
                or not math.isfinite(row["handoff_s"])
                or row["handoff_s"] < 0
            ):
                raise ValueError("Joint profiles require measured execution and handoff costs.")
        for available in (False, True):
            if self.topology.balanced_cycle(available) not in [r["allocation"] for r in self.rows]:
                raise ValueError("Both balanced RLinf cycle placements require actual calibration.")
        counts = {role: tuple(sorted({a[role] for a in legal})) for role in ROLES}
        components = [
            Component("training", counts["training"], True, 1, allow_idle_zero=True),
            Component("rollout", counts["rollout"], True, self.profile["requests_per_trajectory"]),
            Component("tool", counts["tool"], True, self.profile["commands_per_trajectory"]),
        ]
        self.dynamic = DynamicPlanner(components, self.profile["observations"], **self.profile["monitor"])
        for role in ("rollout", "tool"):
            for count in counts[role]:
                self.dynamic.models[role].predict(count, 8, 32)

    def invalidate(self):
        for monitor in self.dynamic.monitors.values():
            monitor.history.clear()

    def changed(self):
        self.invalidate()

    def _fixed_plan(self, training_available):
        # RLinf Section 3.4 collapses cycles and distributes their computation evenly.
        counts = self.topology.balanced_cycle(training_available)
        row = next(r for r in self.rows if r["allocation"] == counts)
        generation = counts["rollout"]
        devices = generation + counts["tool"]
        measured = CycleProfile(
            seconds=row["rollout_s"],
            peak_bytes=row["peak_bytes"],
            capacity_bytes=row["capacity_bytes"],
            evidence=row["evidence"],
            placement=(("rollout", tuple(range(generation))), ("tool", tuple(range(generation, devices)))),
        )
        planner = WorkflowPlanner(
            {"rollout": ["tool"], "tool": ["rollout"]}, {}, {}, {(("rollout", "tool"), devices, self.groups): measured}
        )
        plan = planner.search(devices, self.groups, [self.groups])
        return dict(
            allocation=counts,
            seconds=plan.total_s + row["handoff_s"],
            evidence=plan.evidence,
            mode=plan.mode,
            chunk=plan.chunk,
            reason="paper_balanced_cycle",
            cycle_rule="Even partition, odd GPU remainder assigned to generation.",
        )

    def choose(self, now, allocation, metrics, utilization, *, training_available, phase):
        legal = self.topology.allocations(training_available)
        if allocation not in legal:
            raise ValueError("Observed allocation is outside the executable ownership states.")
        if self.name == "rlinf_fixed_workflow":
            return self._fixed_plan(training_available)
        for role, workers in utilization.items():
            if role in self.dynamic.monitors:
                self.dynamic.sample(role, now, workers)
        return self.dynamic.choose(
            now, allocation, metrics, self.topology.total, inactive=("training",), allowed_allocations=legal
        )

    def observe(self, row):
        if row["component"] == "training":
            raise ValueError("An idle training owner has no rollout service rate.")
        self.dynamic.observe(row)
