"""Validate paper scheduling against small exhaustive oracles and failure traces."""

# ruff: noqa: E402

import asyncio
import sys
from dataclasses import replace
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
from paper_dynarl_scheduler import Component, DynamicPlanner, Request, select_batch
from paper_rlinf_scheduler import CycleProfile, MissingProfile, Profile, WorkflowPlanner
from paper_schedule_execution import ComparisonBudget, Continuation, MigrationCoordinator, validate_comparison


def profile(seconds):
    return Profile(seconds, 100, 200, "cpu-test-fixture")


def test_rlinf_checks_both_endpoints_of_gpu_partition():
    planner = WorkflowPlanner(
        {"rollout": ["actor"], "actor": []}, {("rollout", 1, 1): profile(2), ("actor", 1, 1): profile(3)}, {}
    )
    result = planner.search(2, 4, [1])
    assert result.mode == "pipeline"
    assert result.total_s == 14
    assert result.placements() == {"rollout": (0,), "actor": (1,)}


def test_rlinf_temporal_switch_cost_can_change_winner():
    profiles = {(role, count, 1): profile(2 if count == 1 else 1) for role in ("rollout", "actor") for count in (1, 2)}
    key = (("rollout",), ("actor",), 2, 1, 1)
    fast = WorkflowPlanner({"rollout": ["actor"]}, profiles, {key: 0}).search(2, 4, [1])
    slow = WorkflowPlanner({"rollout": ["actor"]}, profiles, {key: 5}).search(2, 4, [1])
    assert (fast.mode, fast.total_s) == ("temporal", 8)
    assert (slow.mode, slow.total_s) == ("pipeline", 10)


def test_rlinf_granularity_changes_cost_without_changing_work():
    planner = WorkflowPlanner(
        {"rollout": ["actor"]},
        {(role, 1, chunk): profile(seconds) for role in ("rollout", "actor") for chunk, seconds in ((1, 3), (2, 4))},
        {},
    )
    result = planner.search(2, 8, [1, 2])
    assert (result.chunk, result.batches, result.total_s) == (2, 4, 20)


def test_science_cycle_uses_joint_measurement_and_keeps_both_components():
    graph = {"rollout": ["tool", "actor"], "tool": ["rollout"], "actor": []}
    cycle = CycleProfile(5, 100, 200, "cpu-test-fixture", (("rollout", (0,)), ("tool", (1,))))
    planner = WorkflowPlanner(graph, {("actor", 1, 1): profile(1)}, {}, {(("rollout", "tool"), 2, 1): cycle})
    result = planner.search(3, 2, [1])
    assert result.total_s == 11
    assert result.placements() == {"rollout": (0,), "tool": (1,), "actor": (2,)}
    with pytest.raises(MissingProfile):
        WorkflowPlanner(graph, {("actor", 1, 1): profile(1)}, {}).search(3, 2, [1])


def test_cycle_retains_measured_layout_without_equal_role_gpu_assumption():
    graph = {"rollout": ["tool"], "tool": ["rollout"]}
    cycle = CycleProfile(5, 100, 200, "joint-measurement", (("rollout", (0, 1)), ("tool", (2,))))
    result = WorkflowPlanner(graph, {}, {}, {(("rollout", "tool"), 3, 1): cycle}).search(3, 2, [1])
    assert result.placements() == {"rollout": (0, 1), "tool": (2,)}
    with pytest.raises(ValueError, match="measured internal placement"):
        WorkflowPlanner(graph, {}, {}, {(("rollout", "tool"), 3, 1): profile(5)}).search(3, 2, [1])


def test_dependency_cuts_include_parallel_branch_orderings():
    planner = WorkflowPlanner({"r": ["a", "b"], "a": ["t"], "b": ["t"], "t": []}, {}, {})
    cuts = [
        {role for index in left for role in planner.components[index]} for left, _ in planner._cuts(tuple(planner.dag))
    ]
    assert {"r", "a"} in cuts
    assert {"r", "b"} in cuts


def test_components_can_choose_different_batch_granularities():
    planner = WorkflowPlanner({"rollout": ["actor"]}, {("rollout", 1, 1): profile(1), ("actor", 1, 2): profile(3)}, {})
    result = planner.search(2, 4, [1, 2])
    assert [child.chunk for child in result.children] == [1, 2]
    assert result.total_s == 8


def test_hybrid_plan_preserves_full_temporal_barrier_inside_pipeline():
    from paper_rlinf_scheduler import Plan, estimate_execution

    source = Plan("leaf", ("r",), 1, 1, 4, 2, 2, 8)
    first = Plan("leaf", ("i",), 1, 1, 4, 10, 10, 40)
    last = Plan("leaf", ("a",), 1, 1, 4, 1, 1, 4)
    temporal = Plan("temporal", ("i", "a"), 1, 1, 4, 0, 0, 0, (first, last))
    pipeline = Plan("pipeline", ("r", "i", "a"), 2, 1, 4, 0, 0, 0, (source, temporal))
    # The first inference starts at second 2, four finish at 42, then training ends at 46.
    assert estimate_execution(pipeline, (("r", "i"), ("i", "a"))).total_s == 46


def test_independent_components_do_not_gain_an_artificial_pipeline_dependency():
    planner = WorkflowPlanner({"a": [], "b": []}, {("a", 1, 1): profile(2), ("b", 1, 1): profile(3)}, {})
    assert planner.search(2, 4, [1]).total_s == 12


def test_fork_join_graph_preserves_parallel_branches():
    graph = {"r": ["a", "b"], "a": ["t"], "b": ["t"], "t": []}
    planner = WorkflowPlanner(
        graph, {(role, 1, 1): profile(seconds) for role, seconds in (("r", 1), ("a", 2), ("b", 3), ("t", 1))}, {}
    )
    assert planner.search(4, 2, [1]).total_s == 8


def dynamic_planner(tool_rate=1):
    components = [
        Component("rollout", (1, 2, 3), True, 3),
        Component("tool", (1, 2, 3), False, 2),
        Component("actor", (1, 2, 3), False, 1),
    ]
    rows = [
        dict(component=name, resources=count, queue=queue, length=128, rate=rate * count)
        for name, rate in (("rollout", 30), ("tool", tool_rate), ("actor", 100))
        for count in (1, 2, 3)
        for queue in (16, 32)
    ]
    planner = DynamicPlanner(components, rows)
    for second in range(6):
        planner.sample("rollout", second, {"gpu0": 0.1, "gpu1": 0.1, "gpu2": 0.1})
    return planner


def test_dynarl_reallocates_to_tool_bottleneck_instead_of_forcing_actor():
    planner = dynamic_planner()
    result = planner.choose(
        5, dict(rollout=3, tool=1, actor=1), {name: dict(queue=16, length=128) for name in planner.components}, 5
    )
    assert result["allocation"] == dict(rollout=1, tool=3, actor=1)
    assert result["predicted_rate"] > result["current_rate"]
    assert sum(result["allocation"].values()) == 5


def test_dynarl_work_units_are_normalized_to_trajectories():
    planner = dynamic_planner()
    result = planner.choose(
        5, dict(rollout=3, tool=1, actor=1), {name: dict(queue=16, length=128) for name in planner.components}, 5
    )
    assert result["current_rate"] == pytest.approx(0.5, rel=0.01)


def test_dynarl_missing_middle_allocation_is_not_invented():
    planner = dynamic_planner()
    planner.models["tool"].rows = [row for row in planner.models["tool"].rows if row["resources"] != 2]
    with pytest.raises(ValueError, match="no measured profile"):
        planner.models["tool"].predict(2, 16, 128)


def test_dynarl_changed_worker_set_requires_a_new_complete_window():
    planner = dynamic_planner()
    planner.sample("rollout", 6, {"new0": 0.1, "gpu1": 0.1, "gpu2": 0.1})
    result = planner.choose(
        6, dict(rollout=3, tool=1, actor=1), {name: dict(queue=16, length=128) for name in planner.components}, 5
    )
    assert result["donor"] is None


def test_request_priority_uses_tool_progress_then_actual_cache_match():
    queue = [
        Request("early", 0, 1024, 0, "v1", "v1"),
        Request("late", 2, 0, 1, "v1", "v1"),
        Request("warm", 2, 64, 2, "v1", "v1"),
        Request("warm-tie", 2, 64, 3, "v1", "v1"),
    ]
    assert [request.request_id for request in select_batch(queue, 3)] == ["warm", "warm-tie", "late"]
    with pytest.raises(ValueError, match="different model version"):
        select_batch([replace(queue[0], cache_version="v0")], 1)


class Endpoint:
    def __init__(self, name, devices, trace, released=True):
        self.name, self.devices, self.trace, self.released = name, devices, trace, released

    async def quiesce(self):
        self.trace.append((self.name, "quiesce"))
        return Continuation(self.name, "weights1", "code2", "dataset3", (self.name + "-pending",), {"turn": 2})

    async def offload(self):
        self.trace.append((self.name, "offload"))

    async def released_devices(self):
        self.trace.append((self.name, "verify"))
        return set(self.devices) if self.released else set()

    async def onload(self, devices, state):
        self.trace.append((self.name, "onload"))
        assert state.payload["turn"] == 2
        self.devices = devices

    async def resume(self, state):
        self.trace.append((self.name, "resume"))
        assert state.pending_ids == (self.name + "-pending",)


def test_migration_preserves_state_and_waits_for_all_physical_releases():
    trace = []
    endpoints = {"rollout": Endpoint("rollout", ("a", "b"), trace), "tool": Endpoint("tool", ("c",), trace)}
    runtime = MigrationCoordinator(
        endpoints, {name: endpoint.devices for name, endpoint in endpoints.items()}, quiesce_order=("rollout", "tool")
    )
    asyncio.run(runtime.migrate({"rollout": ("a",), "tool": ("b", "c")}))
    first_load = next(index for index, (_, action) in enumerate(trace) if action == "onload")
    assert sum(action == "verify" for _, action in trace[:first_load]) == 2
    assert runtime.placement["tool"] == ("b", "c")
    assert runtime.saved_states["rollout"].code_version == "code2"


def test_unconfirmed_release_blocks_reuse_and_retains_recovery_state():
    trace = []
    endpoints = {"rollout": Endpoint("rollout", ("a", "b"), trace, False), "tool": Endpoint("tool", ("c",), trace)}
    runtime = MigrationCoordinator(
        endpoints, {name: endpoint.devices for name, endpoint in endpoints.items()}, quiesce_order=("rollout", "tool")
    )
    with pytest.raises(RuntimeError, match="Physical release"):
        asyncio.run(runtime.migrate({"rollout": ("a",), "tool": ("b", "c")}))
    assert not any(action == "onload" for _, action in trace)
    assert runtime.saved_states["tool"].pending_ids == ("tool-pending",)
    assert runtime.failed


def test_producer_can_finish_its_tool_call_before_tool_admission_closes():
    async def exercise():
        trace = []
        accepting = {"tool": True}

        class Tool(Endpoint):
            async def quiesce(self):
                accepting["tool"] = False
                return await super().quiesce()

            async def resume(self, state):
                accepting["tool"] = True
                await super().resume(state)

        class Rollout(Endpoint):
            async def quiesce(self):
                await asyncio.sleep(0)
                if not accepting["tool"]:
                    raise RuntimeError("The last tool request cannot finish after tool admission closes.")
                return await super().quiesce()

            async def resume(self, state):
                assert accepting["tool"]
                await super().resume(state)

        endpoints = {"rollout": Rollout("rollout", ("a", "b"), trace), "tool": Tool("tool", ("c",), trace)}
        with pytest.raises(RuntimeError, match="last tool request"):
            await asyncio.gather(*(endpoint.quiesce() for endpoint in endpoints.values()))
        accepting["tool"] = True
        runtime = MigrationCoordinator(
            endpoints,
            {name: endpoint.devices for name, endpoint in endpoints.items()},
            quiesce_order=("rollout", "tool"),
        )
        await runtime.migrate({"rollout": ("a",), "tool": ("b", "c")})
        assert runtime.events[-1]["phase"] == "committed"

    asyncio.run(exercise())


def test_original_host_budget_mismatch_is_rejected_before_launch():
    budget = ComparisonBudget(
        ("gpu0", "gpu1"), 16, 64, 32, 128, "model", "tasks", "code", 2, 48, 2, 16, 1200, 3000, 300, "fixed-engine"
    )
    from paper_schedule_execution import REQUIRED_CAPABILITIES

    budgets = {name: budget for name in REQUIRED_CAPABILITIES}
    validate_comparison(budgets, REQUIRED_CAPABILITIES)
    budgets["env_full"] = replace(budget, tool_cpu_cores=32, tool_memory_bytes=128)
    with pytest.raises(ValueError, match="differs"):
        validate_comparison(budgets, REQUIRED_CAPABILITIES)


def test_planner_only_baseline_cannot_pass_execution_acceptance():
    budget = ComparisonBudget(
        ("gpu0",), 16, 64, 32, 128, "model", "tasks", "code", 2, 48, 2, 16, 1200, 3000, 300, "fixed-engine"
    )
    from paper_schedule_execution import REQUIRED_CAPABILITIES

    capabilities = {name: set(items) for name, items in REQUIRED_CAPABILITIES.items()}
    capabilities["dynarl_paper"].remove("tool_reallocation")
    with pytest.raises(ValueError, match="tool_reallocation"):
        validate_comparison({name: budget for name in capabilities}, capabilities)


def test_natural_three_gpu_calibration_does_not_cover_one_and_two_gpus():
    from paper_profile_coverage import audit_profiles, profiling_grid

    grid = profiling_grid([Component("rollout", (1, 2, 3), True, 3)], [16], [128])
    sample = dict(
        component="rollout",
        resources=3,
        queue=16,
        length=128,
        measurement_id="one",
        scope="component_service",
        task_id="cal-1",
        source_hash="hash",
        evidence="trace",
        completed_units=16,
        elapsed_s=2,
    )
    result = audit_profiles(grid, [sample], repetitions=1, calibration_tasks=["cal-1"], evaluation_tasks=["test-1"])
    assert not result["complete"]
    assert {row["resources"] for row in result["missing"]} == {1, 2}
    with pytest.raises(ValueError, match="overlap"):
        audit_profiles(grid, [sample], repetitions=1, calibration_tasks=["cal-1"], evaluation_tasks=["cal-1"])


def test_prediction_acceptance_detects_large_holdout_error():
    from paper_profile_coverage import prediction_error

    assert not prediction_error([dict(measured=10, predicted=20)], max_relative_error=0.2)["complete"]


def test_native_tool_endpoint_keeps_budget_and_pending_requests_across_resize():
    from types import SimpleNamespace

    from paper_native_tool_pool import NativeToolPoolEndpoint

    async def exercise():
        mappings = []

        class Group:
            def execute_on(self, rank):
                self.rank = rank
                return self

            def execute_science(self, payload):
                result = dict(payload, device=mappings[-1][self.rank])
                return SimpleNamespace(wait=lambda: [result])

            def stop_science(self):
                return SimpleNamespace(wait=lambda: None)

            def _close(self):
                pass

        async def factory(mapping):
            mappings.append(mapping)
            return Group()

        async def verify(devices):
            return set(devices)

        pool = NativeToolPoolEndpoint(factory, verify, slots=4, versions=dict(model="m", code="c", data="d"))
        state = await pool.quiesce()
        await pool.onload(("gpu0",), state)
        await pool.resume(state)
        assert (await pool.execute(dict(task_id="first", mode="train")))["device"] == "gpu0"
        state = await pool.quiesce()
        pending = asyncio.create_task(pool.execute(dict(task_id="second", mode="verify")))
        await asyncio.sleep(0)
        assert not pending.done()
        state = await pool.quiesce()
        await pool.offload()
        assert await pool.released_devices() == {"gpu0"}
        await pool.onload(("gpu1", "gpu2"), state)
        await pool.resume(state)
        result = await pending
        assert result["device"] in ("gpu1", "gpu2")
        assert mappings == [("gpu0",) * 4, ("gpu1", "gpu2", "gpu1", "gpu2")]
        assert await pool.execute(dict(task_id="second", mode="verify")) == result

    asyncio.run(exercise())
