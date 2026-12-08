"""Describe realizable allocations independently of policies and backend transitions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ResourceTopology:
    generation_devices: tuple[int, ...] = (1, 2, 4, 5, 6, 7)
    training_device: int = 0
    initial_generation: int = 2

    def __post_init__(self):
        if len(set(self.generation_devices)) != len(self.generation_devices):
            raise ValueError("Generation endpoints require distinct physical devices.")
        if self.training_device in self.generation_devices:
            raise ValueError("The fixed trainer and native generation actors require disjoint placements.")
        if not 1 <= self.initial_generation < len(self.generation_devices):
            raise ValueError("The initial allocation must leave generation and environment capacity.")

    @property
    def total(self):
        return len(self.generation_devices) + 1

    @property
    def initial(self):
        return dict(
            training=1, rollout=self.initial_generation, tool=len(self.generation_devices) - self.initial_generation
        )

    def allocations(self, training_available):
        result = []
        for loan in range(1 + int(training_available)):
            available = len(self.generation_devices) + loan
            for generation in range(1, min(len(self.generation_devices), available - 1) + 1):
                result.append(dict(training=1 - loan, rollout=generation, tool=available - generation))
        return result

    def balanced_cycle(self, training_available):
        """Evenly split the rollout SCC, assigning an odd remainder to its first role."""
        available = len(self.generation_devices) + int(training_available)
        generation = (available + 1) // 2
        allocation = dict(training=int(not training_available), rollout=generation, tool=available - generation)
        if allocation not in self.allocations(training_available):
            raise ValueError("The paper's balanced cycle placement is not executable on this topology.")
        return allocation

    def calibration_allocations(self):
        """Cover every component GPU count and both balanced RLinf cycle placements."""
        return [self.balanced_cycle(False)] + [a for a in self.allocations(True) if not a["training"]]
