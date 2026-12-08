"""Reconstruct RLinf Section 3.4 from measured workflow profiles."""

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations, product

import networkx as nx


class MissingProfile(ValueError):
    """Identify an unmeasured execution configuration."""


@dataclass(frozen=True)
class Profile:
    """Describe one measured chunk in groups, seconds and GPU bytes."""

    seconds: float
    peak_bytes: int
    capacity_bytes: int
    evidence: str

    def __post_init__(self):
        if not math.isfinite(self.seconds) or self.seconds <= 0:
            raise ValueError("Profile time must be finite and positive.")
        if not 0 <= self.peak_bytes <= self.capacity_bytes or not self.evidence:
            raise ValueError("Profile memory and evidence must establish feasibility.")


@dataclass(frozen=True)
class CycleProfile(Profile):
    """Keep the measured internal placement of a cyclic computation."""

    placement: tuple[tuple[str, tuple[int, ...]], ...]


@dataclass(frozen=True)
class Plan:
    """Retain a placement tree and its batch timing model for execution."""

    mode: str
    roles: tuple[str, ...]
    devices: int
    chunk: int
    batches: int
    first_s: float
    period_s: float
    total_s: float
    children: tuple = ()
    evidence: tuple[str, ...] = ()
    switch_s: float = 0
    cycle_placement: tuple[tuple[str, tuple[int, ...]], ...] = ()

    def placements(self, offset=0):
        if self.mode == "cycle":
            return {role: tuple(index + offset for index in devices) for role, devices in self.cycle_placement}
        if not self.children:
            if len(self.roles) != 1:
                raise ValueError("A collapsed cycle must retain its physical child placement.")
            return {self.roles[0]: tuple(range(offset, offset + self.devices))}
        result = {}
        for child in self.children:
            result.update(child.placements(offset))
            if self.mode in ("pipeline", "cycle"):
                offset += child.devices
        return result


def estimate_execution(plan, edges):
    """Evaluate batch dependencies including temporal barriers inside a pipeline."""
    graph = nx.DiGraph()

    def expand(node, prefix):
        if node.mode in ("leaf", "cycle"):
            jobs = [(prefix, index) for index in range(node.batches)]
            for job in jobs:
                graph.add_node(job, seconds=node.first_s)
            graph.add_edges_from(zip(jobs, jobs[1:]))
            groups = [job for job in jobs for _ in range(node.chunk)]
            return {role: groups for role in node.roles}
        left, right = node.children
        left_jobs = expand(left, prefix + (0,))
        right_jobs = expand(right, prefix + (1,))
        if node.mode == "temporal":
            barrier = (prefix, "switch")
            graph.add_node(barrier, seconds=node.switch_s)
            graph.add_edges_from((jobs[-1], barrier) for jobs in left_jobs.values())
            graph.add_edges_from((barrier, jobs[0]) for jobs in right_jobs.values())
        elif node.mode != "pipeline":
            raise ValueError(f"Unknown execution mode {node.mode!r}.")
        return {**left_jobs, **right_jobs}

    jobs_by_role = expand(plan, ())
    for left, right in edges:
        if left in jobs_by_role and right in jobs_by_role:
            graph.add_edges_from(
                (source, sink) for source, sink in zip(jobs_by_role[left], jobs_by_role[right]) if source != sink
            )
    finishes = {}
    for job in nx.topological_sort(graph):
        finishes[job] = max((finishes[parent] for parent in graph.predecessors(job)), default=0)
        finishes[job] += graph.nodes[job]["seconds"]
    completions = [
        max(finishes[jobs[index]] for jobs in jobs_by_role.values()) for index in range(plan.chunk * plan.batches)
    ]
    period = max((right - left for left, right in zip(completions, completions[1:])), default=completions[0])
    return replace(plan, first_s=completions[0], period_s=period, total_s=max(finishes.values()))


class WorkflowPlanner:
    """Search dependency cuts, temporal sharing, pipeline splits and chunk sizes."""

    def __init__(self, graph, profiles, switch_costs, cycle_profiles=None):
        self.graph = nx.DiGraph(graph)
        if not self.graph or any(not isinstance(role, str) for role in self.graph):
            raise ValueError("The workflow needs named component nodes.")
        self.profiles = profiles
        self.switch_costs = switch_costs
        self.cycle_profiles = cycle_profiles or {}
        self.components = tuple(sorted(tuple(sorted(scc)) for scc in nx.strongly_connected_components(self.graph)))
        self.component_of = {role: index for index, roles in enumerate(self.components) for role in roles}
        self.dag = nx.DiGraph()
        self.dag.add_nodes_from(range(len(self.components)))
        self.dag.add_edges_from(
            (self.component_of[left], self.component_of[right])
            for left, right in self.graph.edges
            if self.component_of[left] != self.component_of[right]
        )
        self.missing = set()

    def _cuts(self, nodes):
        for count in range(1, len(nodes)):
            for chosen in combinations(nodes, count):
                left, right = frozenset(chosen), frozenset(nodes) - frozenset(chosen)
                if any(a in right and b in left for a, b in self.dag.edges):
                    continue
                yield tuple(sorted(left)), tuple(sorted(right))

    def _leaf(self, index, devices, chunk, batches):
        roles = self.components[index]
        if len(roles) == 1 and not self.graph.has_edge(roles[0], roles[0]):
            key = (roles[0], devices, chunk)
            profile = self.profiles.get(key)
            if profile is None:
                self.missing.add(key)
                return None
            return Plan(
                "leaf",
                roles,
                devices,
                chunk,
                batches,
                profile.seconds,
                profile.seconds,
                batches * profile.seconds,
                evidence=(profile.evidence,),
            )
        # A cycle needs a measured joint cost because calls can wait on one another.
        key = (roles, devices, chunk)
        profile = self.cycle_profiles.get(key)
        if profile is None:
            self.missing.add(key)
            return None
        if not isinstance(profile, CycleProfile):
            raise ValueError("A cycle profile must retain its measured internal placement.")
        placement = dict(profile.placement)
        if len(placement) != len(profile.placement) or set(placement) != set(roles):
            raise ValueError("Cycle placement must identify every component exactly once.")
        if any(not ids or len(ids) != len(set(ids)) for ids in placement.values()):
            raise ValueError("Each cycle component needs a nonempty, unique GPU list.")
        if {index for ids in placement.values() for index in ids} != set(range(devices)):
            raise ValueError("Cycle placement must match the measured device budget.")
        return Plan(
            "cycle",
            roles,
            devices,
            chunk,
            batches,
            profile.seconds,
            profile.seconds,
            batches * profile.seconds,
            evidence=(profile.evidence,),
            cycle_placement=profile.placement,
        )

    def search(self, devices, total_groups, chunks):
        if devices < 1 or total_groups < 1 or not chunks:
            raise ValueError("Search requires positive resources, groups and chunk choices.")
        if any(chunk < 1 or total_groups % chunk for chunk in chunks):
            raise ValueError("Each chunk must divide the unchanged total work.")
        self.missing.clear()

        @lru_cache(None)
        def visit(nodes, count):
            if len(nodes) == 1:
                leaves = [self._leaf(nodes[0], count, chunk, total_groups // chunk) for chunk in chunks]
                return tuple(leaf for leaf in leaves if leaf is not None)
            candidates = []
            for source, sink in self._cuts(nodes):
                for left, right in product(visit(source, count), visit(sink, count)):
                    chunk = math.gcd(left.chunk, right.chunk)
                    batches = total_groups // chunk
                    key = (left.roles, right.roles, count, left.chunk, right.chunk)
                    switch = self.switch_costs.get(key)
                    if switch is None:
                        self.missing.add(("switch", *key))
                        continue
                    if not math.isfinite(switch) or switch < 0:
                        raise ValueError("Switch cost must be a measured nonnegative time.")
                    total = left.total_s + switch + right.total_s
                    candidates.append(
                        estimate_execution(
                            Plan(
                                "temporal",
                                tuple(sorted(left.roles + right.roles)),
                                count,
                                chunk,
                                batches,
                                left.total_s + switch + right.first_s,
                                right.period_s,
                                total,
                                (left, right),
                                switch_s=switch,
                            ),
                            self.graph.edges,
                        )
                    )
                # Both endpoint splits are legal, including one GPU for the sink.
                for left_count in range(1, count):
                    for left, right in product(visit(source, left_count), visit(sink, count - left_count)):
                        chunk = math.gcd(left.chunk, right.chunk)
                        batches = total_groups // chunk
                        first = left.first_s + right.first_s
                        period = max(left.period_s, right.period_s)
                        total = max(first + (batches - 1) * period, left.total_s, right.total_s)
                        candidates.append(
                            estimate_execution(
                                Plan(
                                    "pipeline",
                                    tuple(sorted(left.roles + right.roles)),
                                    count,
                                    chunk,
                                    batches,
                                    first,
                                    period,
                                    total,
                                    (left, right),
                                ),
                                self.graph.edges,
                            )
                        )
            # A parent's temporal barrier can reverse a locally faster alternative.
            if len(candidates) > 50000:
                raise ValueError("Workflow search exceeds its explicit candidate budget.")
            return tuple(candidates)

        candidates = visit(tuple(self.dag), devices)
        if not candidates:
            raise MissingProfile(f"No feasible measured workflow plan. Missing {sorted(map(str, self.missing))!r}.")
        return min(candidates, key=lambda plan: (plan.total_s, plan.chunk, plan.mode))
