"""Implement DynaRL resource planning and request ordering without Env policies."""

import math
from dataclasses import dataclass
from itertools import product

from native_dynarl_policy import NativePlanner, ThroughputModel


@dataclass(frozen=True)
class Component:
    """Describe legal GPU counts and work per completed trajectory."""

    name: str
    sizes: tuple[int, ...]
    dynamic: bool
    work_per_trajectory: float
    allow_idle_zero: bool = False

    def __post_init__(self):
        minimum = 0 if self.allow_idle_zero else 1
        if not self.name or not self.sizes or any(type(size) is not int or size < minimum for size in self.sizes):
            raise ValueError("A component requires a name and positive feasible GPU sizes.")
        if len(set(self.sizes)) != len(self.sizes) or not math.isfinite(self.work_per_trajectory):
            raise ValueError("Component sizes must be unique and work must be finite.")
        if self.work_per_trajectory <= 0:
            raise ValueError("Component work per trajectory must be positive.")


class CalibratedThroughput(ThroughputModel):
    """Require each proposed allocation to have actual profiling evidence."""

    def __init__(self, observations):
        self.calibration = None
        super().__init__(observations)
        self.calibration = tuple(self.rows)
        self.online = []

    def observe(self, row):
        super().observe(row)
        if self.calibration is not None:
            # Retain calibration coverage when a long run revisits an infrequent allocation.
            self.online = [*self.online, dict(row)][-256:]
            self.rows = [*self.calibration, *self.online]

    def predict(self, resources, queue, length):
        if resources not in {row["resources"] for row in self.rows}:
            raise ValueError(f"GPU count {resources!r} has no measured profile.")
        if not all(math.isfinite(value) and value > 0 for value in (queue, length)):
            raise ValueError("Prediction metrics must be positive and finite.")
        return super().predict(resources, queue, length)


class DynamicPlanner:
    """Apply Algorithm 1 across all active components in the resource pool."""

    def __init__(self, components, observations, *, window_s=4.0, low=0.2, fraction=0.8):
        components = tuple(components)
        self.components = {component.name: component for component in components}
        if len(components) != len(self.components):
            raise ValueError("Component names must be unique.")
        self.models = {
            name: CalibratedThroughput([row for row in observations if row["component"] == name])
            for name in self.components
        }
        self.monitors = {
            component.name: NativePlanner([], window_s=window_s, low=low, fraction=fraction)
            for component in components
            if component.dynamic
        }

    def sample(self, name, now, workers):
        self.monitors[name].sample(now, workers)

    def observe(self, row):
        self.models[row["component"]].observe(row)

    def choose(self, now, allocation, metrics, total_resources, *, inactive=(), allowed_allocations=None):
        inactive = frozenset(inactive)
        if not inactive <= allocation.keys() or inactive == allocation.keys():
            raise ValueError("Inactive components must leave at least one active component.")
        if set(allocation) != set(metrics) or not set(allocation) <= self.components.keys():
            raise ValueError("Allocation and metrics must describe the same active components.")
        if sum(allocation.values()) > total_resources:
            raise ValueError("The current allocation exceeds the physical GPU budget.")
        for name, count in allocation.items():
            if count not in self.components[name].sizes:
                raise ValueError(f"Illegal current allocation for {name!r}.")
            if count == 0 and name not in inactive:
                raise ValueError("Only an explicitly inactive component may have zero GPUs.")

        def score(candidate):
            rates = {
                name: self.models[name].predict(count, metrics[name]["queue"], metrics[name]["length"])
                / self.components[name].work_per_trajectory
                for name, count in candidate.items()
                if name not in inactive
            }
            return min(rates.values()), rates

        current_rate, current_rates = score(allocation)
        result = dict(
            allocation=dict(allocation),
            current_rate=current_rate,
            predicted_rate=current_rate,
            rates=current_rates,
            donor=None,
            reason="no_feasible_reduction",
            candidates=[],
        )
        best_rate = -math.inf
        for donor in self.components:
            if donor not in allocation or donor not in self.monitors:
                continue
            monitor = self.monitors[donor]
            if len(monitor.history) != allocation[donor] or not monitor.overprovisioned(now):
                continue
            recipients = [name for name in allocation if name != donor]
            for reduced in sorted(self.components[donor].sizes):
                if reduced >= allocation[donor]:
                    continue
                freed = allocation[donor] - reduced
                options = [
                    [
                        size
                        for size in self.components[name].sizes
                        if allocation[name] <= size <= allocation[name] + freed
                    ]
                    for name in recipients
                ]
                # Exact bounded search instantiates the paper's unspecified SearchAllocation helper.
                for sizes in product(*options):
                    if sum(size - allocation[name] for name, size in zip(recipients, sizes)) != freed:
                        continue
                    candidate = dict(zip(recipients, sizes), **{donor: reduced})
                    if any(count == 0 and name not in inactive for name, count in candidate.items()):
                        continue
                    if allowed_allocations is not None and candidate not in allowed_allocations:
                        continue
                    row = dict(allocation=candidate, donor=donor)
                    try:
                        rate, rates = score(candidate)
                    except ValueError as error:
                        row["rejected"] = str(error)
                        result["candidates"].append(row)
                        continue
                    row["predicted_rate"] = rate
                    result["candidates"].append(row)
                    if rate > best_rate:
                        best_rate = rate
                        result.update(
                            allocation=candidate,
                            predicted_rate=rate,
                            rates=rates,
                            donor=donor,
                            reason="best_feasible_reduction",
                        )
            # Algorithm 1 returns the first dynamic component meeting its donor predicate.
            break
        # Section 5.1.2 adds the commit condition omitted from Algorithm 1's pseudocode:
        # enact the best feasible candidate only when it strictly improves current throughput.
        if result["donor"] is not None and result["predicted_rate"] <= current_rate:
            result["uncommitted_proposal"] = {
                "allocation": result["allocation"],
                "predicted_rate": result["predicted_rate"],
                "donor": result["donor"],
            }
            result.update(
                allocation=dict(allocation),
                predicted_rate=current_rate,
                rates=current_rates,
                donor=None,
                reason="no_strict_improvement",
            )
        return result


@dataclass(frozen=True)
class Request:
    """Carry semantic progress and engine measured prefix affinity."""

    request_id: str
    completed_tool_calls: int
    matched_prefix_tokens: int
    arrival: int
    model_version: str
    cache_version: str


def select_batch(requests, limit):
    """Apply Algorithm 2 with stable arrival order for equal priority."""
    requests = list(requests)
    if limit < 0 or len({request.request_id for request in requests}) != len(requests):
        raise ValueError("Batch limit and unique request identities are required.")
    for request in requests:
        if min(request.completed_tool_calls, request.matched_prefix_tokens, request.arrival) < 0:
            raise ValueError("Request priority values must be nonnegative.")
        if request.matched_prefix_tokens and request.model_version != request.cache_version:
            raise ValueError("Matched cache tokens belong to a different model version.")
    return sorted(
        requests, key=lambda request: (-request.completed_tool_calls, -request.matched_prefix_tokens, request.arrival)
    )[:limit]
