"""Reconstruct DynaRL Algorithm 1 without importing PSRL resource controllers."""

import math
from collections import deque

import numpy as np


class ThroughputModel:
    """Fit measured samples per second with a small, explicitly specified regression."""

    def __init__(self, observations):
        self.rows = []
        for row in observations:
            self.observe(row)

    def observe(self, row):
        values = [row[key] for key in ("resources", "queue", "length", "rate")]
        if not all(math.isfinite(float(value)) and value > 0 for value in values):
            raise ValueError("Throughput observations require finite positive measurements.")
        self.rows.append(dict(row))
        self.rows = self.rows[-256:]

    @staticmethod
    def features(resources, queue, length):
        return [1.0, math.log(resources), math.log1p(queue), math.log(length)]

    def predict(self, resources, queue, length):
        if len(self.rows) < 4:
            raise ValueError("At least four measured profiling observations are required.")
        measured = [row["resources"] for row in self.rows]
        if not min(measured) <= resources <= max(measured):
            raise ValueError("Candidate resources lie outside the measured profiling range.")
        x = np.array([self.features(row["resources"], row["queue"], row["length"]) for row in self.rows])
        y = np.log([row["rate"] for row in self.rows])
        ridge = np.eye(4) * 1e-3
        ridge[0, 0] = 0
        weights = np.linalg.solve(x.T @ x + ridge, x.T @ y)
        value = float(np.exp(np.clip(np.dot(self.features(resources, queue, length), weights), -30, 30)))
        if not math.isfinite(value):
            raise ValueError("The throughput prediction is nonfinite.")
        return value


class NativePlanner:
    """Plan native rollout to actor transfers at the author's migration boundaries."""

    def __init__(self, observations, *, window_s=4.0, low=0.2, fraction=0.8):
        if not window_s > 0 or not 0 < low <= 1 or not 0 <= fraction < 1:
            raise ValueError("Invalid sustained utilization thresholds.")
        self.window_s, self.low, self.fraction = window_s, low, fraction
        self.history = {}
        self.models = {
            name: ThroughputModel([row for row in observations if row["component"] == name])
            for name in ("rollout", "actor", "inference")
        }

    def sample(self, now, utilization):
        for worker in tuple(self.history):
            if worker not in utilization:
                del self.history[worker]
        for worker, value in utilization.items():
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("KV utilization must be a measured fraction between zero and one.")
            history = self.history.setdefault(worker, deque())
            if history and now <= history[-1][0]:
                raise ValueError("Utilization samples must advance in time.")
            history.append((now, value))
            while len(history) > 2 and history[1][0] <= now - self.window_s:
                history.popleft()

    def overprovisioned(self, now):
        low_count = 0
        if not self.history:
            return False
        for history in self.history.values():
            if history[0][0] > now - self.window_s or now - history[-1][0] > 2:
                return False
            points = list(history)
            if any(right[0] - left[0] > 2 for left, right in zip(points, points[1:])):
                return False
            integral = sum(
                value * (right[0] - max(left, now - self.window_s))
                for (left, value), right in zip(points, points[1:])
                if right[0] > now - self.window_s
            )
            integral += points[-1][1] * (now - max(points[-1][0], now - self.window_s))
            low_count += integral / self.window_s < self.low
        return low_count / len(self.history) > self.fraction

    def choose(self, now, *, rollout, actor, inference, valid_actor_sizes, queue, length):
        decision = {"release": 0, "reason": "utilization_window", "candidates": []}
        if not self.overprovisioned(now):
            return decision

        def score(generation, training):
            return min(
                self.models["rollout"].predict(generation, queue, length),
                self.models["actor"].predict(training, queue, length),
                self.models["inference"].predict(inference, queue, length),
            )

        try:
            best = score(rollout, actor)
        except ValueError as error:
            decision.update(reason="profiling_coverage", detail=str(error))
            return decision
        decision.update(reason="no_strict_improvement", current_rate=best)
        for target in sorted(valid_actor_sizes):
            released = target - actor
            if not 0 < released < rollout:
                continue
            try:
                rate = score(rollout - released, target)
            except ValueError as error:
                decision["candidates"].append({"release": released, "rejected": str(error)})
                continue
            decision["candidates"].append({"release": released, "predicted_rate": rate})
            if rate > best:
                best = rate
                decision.update(release=released, reason="strict_improvement", predicted_rate=rate)
        return decision
