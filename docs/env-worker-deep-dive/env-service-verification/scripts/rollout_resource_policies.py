"""Select GPU ownership without changing the fixed rollout or training workflow."""

import hashlib
import json
import math
from pathlib import Path

from paper_dynarl_scheduler import Component, DynamicPlanner
from paper_rlinf_scheduler import CycleProfile, WorkflowPlanner

ROLES = ("training", "rollout", "tool")


def legal_allocations(training_available, *, replicas=2, dedicated=4):
    """Enumerate allocations implementable by precreated replicas and one idle trainer."""
    return [
        {"training": 1 - loan, "rollout": generation, "tool": dedicated + replicas - generation + loan}
        for loan in range(1 + int(training_available))
        for generation in range(replicas, 0, -1)
    ]


class RolloutResourcePolicy:
    """Retain paper decisions and explicit restrictions on the backend action space."""

    def __init__(self, name, profile, *, groups, replicas=2, dedicated=4):
        if name not in ("rlinf_fixed_workflow", "dynarl_rollout"):
            raise ValueError(f"Unknown rollout resource policy {name!r}.")
        self.name = name
        self.groups = groups
        self.replicas = replicas
        self.dedicated = dedicated
        raw = Path(profile).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.profile = json.loads(raw)
        if self.profile["groups"] != groups or self.profile["schema"] != 1:
            raise ValueError("Calibration must match the fixed rollout batch size and schema.")
        if not self.profile.get("calibration_task_hash") or not self.profile.get("runtime_fingerprint"):
            raise ValueError("Calibration needs independent task and runtime fingerprints.")
        self.rows = self.profile["joint_profiles"]
        legal = legal_allocations(True, replicas=replicas, dedicated=dedicated)
        if len(self.rows) != len(legal) or any(sum(row["allocation"] == a for row in self.rows) != 1 for a in legal):
            raise ValueError("Every legal physical allocation needs exactly one measured joint profile.")
        for row in self.rows:
            if (
                not row.get("evidence")
                or any(not math.isfinite(row[key]) or row[key] < 0 for key in ("rollout_s", "handoff_s"))
                or row["rollout_s"] <= 0
            ):
                raise ValueError("Joint timings require positive measured execution and nonnegative handoff costs.")
        components = [
            Component("training", (0, 1), True, 1, allow_idle_zero=True),
            Component("rollout", tuple(range(1, replicas + 1)), True, self.profile["requests_per_trajectory"]),
            Component(
                "tool",
                tuple(range(dedicated, dedicated + replicas + 1)),
                True,
                self.profile["commands_per_trajectory"],
            ),
        ]
        self.dynamic = DynamicPlanner(components, self.profile["observations"], **self.profile["monitor"])
        self.selected_phase = None
        self.selected = None

    def invalidate(self):
        """Drop utilization histories across transitions and failed telemetry."""
        for monitor in self.dynamic.monitors.values():
            monitor.history.clear()

    def changed(self):
        self.invalidate()

    def _fixed_plan(self, legal):
        candidates = []
        for row in self.rows:
            counts = row["allocation"]
            if counts not in legal:
                continue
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
                {"rollout": ["tool"], "tool": ["rollout"]},
                {},
                {},
                {(("rollout", "tool"), devices, self.groups): measured},
            )
            plan = planner.search(devices, self.groups, [self.groups])
            candidates.append(
                {
                    "allocation": counts,
                    "seconds": plan.total_s + row["handoff_s"],
                    "evidence": plan.evidence,
                    "mode": plan.mode,
                    "chunk": plan.chunk,
                }
            )
        return min(candidates, key=lambda row: row["seconds"]), candidates

    def choose(self, now, allocation, metrics, utilization, *, training_available, phase):
        """Return a physical count decision with evidence, without invoking a backend."""
        legal = legal_allocations(training_available, replicas=self.replicas, dedicated=self.dedicated)
        if allocation not in legal:
            raise ValueError("The observed allocation is outside the backend's legal ownership states.")
        if self.name == "rlinf_fixed_workflow":
            phase = (phase, training_available)
            if self.selected_phase != phase:
                self.selected, candidates = self._fixed_plan(legal)
                self.selected_phase = phase
            else:
                candidates = []
            return {**self.selected, "reason": "fixed_workflow_measured_plan", "candidates": candidates}
        for role, workers in utilization.items():
            if role in self.dynamic.monitors:
                self.dynamic.sample(role, now, workers)
        # The trainer is a reclaimable owner during rollout, not a throughput bottleneck while idle.
        inactive = ("training",)
        return self.dynamic.choose(
            now,
            allocation,
            metrics,
            self.replicas + self.dedicated + 1,
            inactive=inactive,
            allowed_allocations=legal,
        )

    def observe(self, row):
        """Update only measurements collected under a stable physical allocation."""
        if row["component"] == "training":
            raise ValueError("An idle training owner has no rollout service rate.")
        self.dynamic.observe(row)
