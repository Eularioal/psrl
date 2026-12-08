"""Project DynaRL Algorithm 1 onto one inference pool and one GPU tool pool."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DynaRLSample:
    """Observe active KV use and cumulative service counts on one allocation."""

    kv_usage: tuple[float | None, ...]
    model_completed: int | None
    environment_returned: int | None
    model_queued: bool
    environment_queued: bool


class ThroughputFit:
    """Update the scale of an offline capacity curve from saturated observations."""

    def __init__(self, rates):
        self.rates = rates
        self.xx = self.xy = 4.0

    def update(self, devices, observed_rate):
        # Normalize each observation by the profiled rate for its allocation.
        self.xx = 0.9 * self.xx + 1.0
        self.xy = 0.9 * self.xy + observed_rate / self.rates[devices]

    def predict(self, devices):
        return self.rates[devices] * self.xy / self.xx


class DynaRLPolicy:
    """Find a persistent donor, then maximize the predicted bottleneck rate."""

    def __init__(self, config):
        self.config = config
        path = config.get("dynarl_profile")
        if not path:
            raise ValueError("DynaRL requires a measured throughput profile.")
        raw = Path(path).read_bytes()
        profile = json.loads(raw)
        self.profile_sha256 = hashlib.sha256(raw).hexdigest()
        self.initial_environment_gpus = profile["initial_environment_gpus"]
        self.requests_per_trajectory = profile["model_requests_per_trajectory"]
        self.commands_per_trajectory = profile["gpu_commands_per_trajectory"]
        for value in (self.initial_environment_gpus, self.requests_per_trajectory, self.commands_per_trajectory):
            if type(value) is not int or value < 1:
                raise ValueError("DynaRL profile counts must be positive integers.")
        self.inference = ThroughputFit(self._rates(profile["model_requests_per_s"], start=1))
        self.environment = ThroughputFit(
            self._rates(profile["environment_commands_per_s"], start=self.initial_environment_gpus)
        )
        self.training_rate = profile.get("fixed_training_trajectories_per_s")
        if self.training_rate is not None and not self._positive(self.training_rate):
            raise ValueError("DynaRL training rate must be finite and positive.")
        self.low_threshold = config["dynarl_low_utilization"]
        self.low_fraction = config["dynarl_low_worker_fraction"]
        if not (0 < self.low_threshold <= 1 and 0 <= self.low_fraction < 1):
            raise ValueError("DynaRL donor thresholds must be fractions in range.")
        self.history = deque()
        self.invalidate()

    @staticmethod
    def _positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    @classmethod
    def _rates(cls, values, *, start):
        if not isinstance(values, list) or not values or any(not cls._positive(rate) for rate in values):
            raise ValueError("DynaRL expects positive profiled rates in ascending device count order.")
        return dict(enumerate(values, start=start))

    def validate_pool(self, inference_replicas, dedicated_gpus):
        """Require a profile entry for each reachable allocation."""
        if not self.config["min_replicas"] <= inference_replicas:
            raise ValueError("DynaRL minimum replicas exceed the available pool.")
        if dedicated_gpus != self.initial_environment_gpus:
            raise ValueError("DynaRL profile and dedicated GPU counts differ.")
        for replicas in range(self.config["min_replicas"], inference_replicas + 1):
            env_gpus = dedicated_gpus + inference_replicas - replicas
            if replicas not in self.inference.rates or env_gpus not in self.environment.rates:
                raise ValueError("DynaRL profile does not cover all reachable allocations.")

    def invalidate(self):
        """Restart the observation window while retaining the learned rate scales."""
        self.history.clear()
        self.last_sample = None
        self.high_since = None
        self.rate_windows = {}
        self.estimate = {}

    def changed(self):
        """Start a new sample window after a physical role change."""
        self.invalidate()

    def _average_usage(self, now, usage):
        self.history.append((now, usage))
        window = self.config["shrink_window_s"]
        start = now - window
        while len(self.history) > 1 and self.history[1][0] <= start:
            self.history.popleft()
        if self.history[0][0] > start:
            return ()
        averages = [0.0] * len(usage)
        for (timestamp, sample), (next_timestamp, _) in zip(self.history, list(self.history)[1:]):
            weight = (next_timestamp - max(start, timestamp)) / window
            for index, value in enumerate(sample):
                averages[index] += weight * value
        return tuple(averages)

    def _update_rates(self, now, active, borrowed, sample):
        window = self.config["shrink_window_s"]
        for fit, devices, queued, count in (
            (self.inference, active, sample.model_queued, sample.model_completed),
            (
                self.environment,
                self.initial_environment_gpus + borrowed,
                sample.environment_queued,
                sample.environment_returned,
            ),
        ):
            if not queued or count is None:
                self.rate_windows.pop(fit, None)
                continue
            then, before = self.rate_windows.setdefault(fit, (now, count))
            if count < before:
                self.rate_windows[fit] = (now, count)
            elif now - then >= window:
                fit.update(devices, (count - before) / (now - then))
                self.rate_windows[fit] = (now, count)

    def _predict(self, inference_replicas, environment_gpus):
        inference = self.inference.predict(inference_replicas) / self.requests_per_trajectory
        environment = self.environment.predict(environment_gpus) / self.commands_per_trajectory
        throughput = min(inference, environment)
        if self.training_rate is not None:
            throughput = min(throughput, self.training_rate)
        return {
            "inference_replicas": inference_replicas,
            "environment_gpus": environment_gpus,
            "inference_trajectories_per_s": inference,
            "environment_trajectories_per_s": environment,
            "bottleneck_trajectories_per_s": throughput,
        }

    def observe(self, now, active, borrowed, load, backlog, pressure, *, sample):
        """Evaluate feasible reductions once sustained low KV use identifies a donor."""
        c = self.config
        if self.last_sample is not None and not 0 < now - self.last_sample <= 3 * c["interval_s"]:
            self.invalidate()
        self.last_sample = now
        self.estimate = {}
        # Retain the common controller's service protection for multi-turn demand returning during a loan.
        high = borrowed and (backlog > 0 or load > active * c["request_capacity"] * c["restore_fraction"])
        self.high_since = (self.high_since if self.high_since is not None else now) if high else None
        if self.high_since is not None and now - self.high_since >= c["restore_window_s"]:
            self.estimate["reason"] = "inference_recall"
            return "restore"
        if len(sample.kv_usage) != active or any(
            value is None or not math.isfinite(value) or not 0 <= value <= 1 for value in sample.kv_usage
        ):
            self.history.clear()
            self.rate_windows.clear()
            self.estimate["reason"] = "kv_sample_unavailable"
            return None
        self._update_rates(now, active, borrowed, sample)
        averages = self._average_usage(now, sample.kv_usage)
        low_workers = [i for i, avg in enumerate(averages) if avg < self.low_threshold]
        self.estimate = {
            "kv_window_averages": averages,
            "low_worker_indices": low_workers,
            "window_ready": bool(averages),
        }
        if not averages or len(low_workers) <= active * self.low_fraction or not pressure or backlog:
            return None
        dedicated = self.initial_environment_gpus + borrowed
        candidates = [self._predict(active, dedicated)]
        for release in range(1, min(len(low_workers), active - c["min_replicas"]) + 1):
            if load <= (active - release) * c["request_capacity"]:
                candidates.append(self._predict(active - release, dedicated + release))
        # Incumbent and smaller changes come first, so equal predictions keep the current or smaller move.
        best = max(candidates, key=lambda row: row["bottleneck_trajectories_per_s"])
        self.estimate.update(candidates=candidates, target_inference_replicas=best["inference_replicas"])
        if best["inference_replicas"] < active:
            return "borrow"
        return None
