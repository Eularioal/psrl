"""Measure each component separately so alternating tool and generation bursts update models."""

import math
import statistics
from collections import defaultdict


def union_seconds(intervals):
    end, duration = -math.inf, 0.0
    for start, finish in sorted(intervals):
        if not math.isfinite(start) or not math.isfinite(finish) or finish <= start:
            raise ValueError("Service intervals require increasing finite timestamps.")
        duration += max(0.0, finish - max(start, end))
        end = max(end, finish)
    return duration


def observation(role, resources, rows):
    seconds = union_seconds((r["started_at"], r["finished_at"]) for r in rows)
    return dict(
        component=role,
        resources=resources,
        queue=statistics.mean(r["queue"] for r in rows),
        length=statistics.mean(r["length"] for r in rows),
        rate=len(rows) / seconds,
        completed_units=len(rows),
        service_s=seconds,
        evidence_ids=[r["identity"] for r in rows],
        scope="component_service",
    )


class ServiceWindows:
    """Accumulate actual completions independently for each stable component allocation."""

    def __init__(self, window_s=4.0, minimum_samples=4):
        if window_s <= 0 or minimum_samples < 1:
            raise ValueError("Service sampling requires a positive window and sample count.")
        self.window_s, self.minimum_samples = window_s, minimum_samples
        self.rows = defaultdict(list)
        self.identities = set()

    def observe(self, role, resources, row, *, epoch):
        identity = (role, row["identity"])
        if identity in self.identities:
            raise ValueError("A service completion cannot update the predictor twice.")
        self.identities.add(identity)
        union_seconds([(row["started_at"], row["finished_at"])])
        if resources < 1 or min(row["queue"], row["length"]) <= 0:
            raise ValueError("Resource counts and workload metrics must be positive.")
        key = (role, resources, epoch)
        rows = self.rows[key]
        rows.append(dict(row))
        elapsed = max(r["finished_at"] for r in rows) - min(r["started_at"] for r in rows)
        if len(rows) < self.minimum_samples or elapsed < self.window_s:
            return None
        result = observation(role, resources, rows)
        del self.rows[key]
        return result

    def reset(self):
        self.rows.clear()
