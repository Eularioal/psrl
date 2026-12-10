"""Check fixed workflow policy execution and training recall before any GPU restoration."""

# ruff: noqa: E402

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "docs/env-worker-deep-dive/env-service-verification/scripts"
sys.path.insert(0, str(SCRIPTS))
from rollout_resource_policies import RolloutResourcePolicy, legal_allocations
from rollout_resource_service import ResourceEnvService, router_config
from rollout_resource_topology import ResourceTopology
from rollout_service_metrics import ServiceWindows
from rollout_training_adapter import RecallChannel
from rollout_training_gate import ReleasedTrainingGate


def test_supervisor_rejects_missing_local_checkout_before_gpu_dispatch(tmp_path, monkeypatch):
    from launch_rollout_resource_validation import main

    root = tmp_path / "output"
    args = SimpleNamespace(
        output=root, integration=tmp_path / "integration", calibration=[tmp_path / "calibration"],
        wait_s=1, author_repo=tmp_path / "absent", groups=16, reuse_completed_integration=False,
    )

    def unexpected_node_access(*args, **kwargs):
        pytest.fail("GPU node discovery ran before preparation dependency validation.")

    monkeypatch.setattr("launch_rollout_resource_validation.node_for", unexpected_node_access)
    monkeypatch.setattr("launch_rollout_resource_validation.signal.signal", lambda *args: None)
    with pytest.raises(ValueError, match="Preparation host .* has no author checkout"):
        main(args)
    status = json.loads((root / "status.json").read_text())
    assert status["status"] == "stopped"
    assert status["completed"] == []


def test_calibration_copy_preserves_directory_links_and_exact_manifest(tmp_path):
    from experiment_source import manifest
    from prepare_rollout_resource_comparison import retain_round_source

    calibration = tmp_path / "calibration"
    frozen = calibration / "source"
    (frozen / "rules").mkdir(parents=True)
    (frozen / "rules" / "example.py").write_text("VALUE = 1\n")
    (frozen / "alias").symlink_to("rules", target_is_directory=True)
    expected = manifest(frozen)
    (calibration / "protocol.json").write_text(json.dumps({
        "stage": "calibration", "source_manifest": expected, "arms": ["a"],
    }))
    (calibration / "resource-acceptance.json").write_text(json.dumps({"accepted": True}))
    root = tmp_path / "next"
    source = root / "source"
    source.mkdir(parents=True)
    (source / "new_worktree_change.py").write_text("VALUE = 2\n")
    retain_round_source(calibration, source, root)
    assert (source / "alias").is_symlink()
    assert (source / "alias" / "example.py").read_text() == "VALUE = 1\n"
    assert manifest(source) == expected
    audit = json.loads((root / "round-source-audit.json").read_text())
    assert "new_worktree_change.py" in audit["working_tree_drift"]


def profile_data():
    observations = []
    for role, counts, speed in (("rollout", range(1, 7), 100), ("tool", range(1, 7), 1)):
        for count in counts:
            for queue in (8, 16):
                for length in (16, 32):
                    observations.append(
                        {
                            "component": role,
                            "resources": count,
                            "queue": queue,
                            "length": length,
                            "rate": count * speed,
                        }
                    )
    return {
        "schema": 2,
        "generation_devices": list(ResourceTopology().generation_devices),
        "groups": 16,
        "calibration_task_hash": "cpu-fixture-calibration",
        "runtime_fingerprint": "cpu-fixture",
        "requests_per_trajectory": 3,
        "commands_per_trajectory": 2,
        "monitor": {"window_s": 2, "low": 0.2, "fraction": 0.8},
        "observations": observations,
        "joint_profiles": [
            {
                "allocation": a,
                "rollout_s": 100 / a["tool"],
                "handoff_s": 0.01,
                "peak_bytes": 1,
                "capacity_bytes": 2,
                "evidence": "cpu-fixture",
            }
            for a in legal_allocations(True)
        ],
    }


def make_policy(tmp_path, name):
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile_data()))
    return RolloutResourcePolicy(name, path, groups=16)


def test_rlinf_fixed_plan_uses_actual_joint_measurements_and_preserves_batch(tmp_path):
    policy = make_policy(tmp_path, "rlinf_fixed_workflow")
    first = policy.choose(0, legal_allocations(False)[0], {}, {}, training_available=True, phase=1)
    assert first["allocation"] == {"training": 0, "rollout": 4, "tool": 3}, (
        "The paper balanced cycle placement must be applied."
    )
    assert first["chunk"] == 16, "The original whole rollout batch must be preserved."
    assert first["mode"] == "cycle", "The generation and tool loop must retain its measured joint cost."
    second = policy.choose(1, legal_allocations(False)[0], {}, {}, training_available=False, phase=1)
    assert second["allocation"] == {"training": 1, "rollout": 3, "tool": 3}, (
        "Recall must rebalance the remaining six devices."
    )


def test_dynarl_can_donate_idle_training_then_generation_to_tools(tmp_path):
    policy = make_policy(tmp_path, "dynarl_rollout")
    allocation = {"training": 1, "rollout": 2, "tool": 4}
    metrics = {role: {"queue": 16, "length": 32} for role in allocation}
    usage = {
        "training": {"gpu-0": 0},
        "rollout": {"gpu-1": 0, "gpu-2": 0},
        "tool": {f"gpu-{i}": 1 for i in range(4, 8)},
    }
    for now in (0, 1, 2):
        result = policy.choose(now, allocation, metrics, usage, training_available=True, phase=1)
    assert result["allocation"] == {"training": 0, "rollout": 2, "tool": 5}, "The first donor must be training."
    policy.changed()
    allocation = result["allocation"]
    usage["training"] = {}
    usage["tool"]["gpu-0"] = 1
    for now in (3, 4, 5):
        result = policy.choose(now, allocation, metrics, usage, training_available=True, phase=1)
    assert result["allocation"] == {"training": 0, "rollout": 1, "tool": 6}, "Generation must donate next."


def test_missing_allocation_profiles_fail_before_execution(tmp_path):
    path = tmp_path / "profile.json"
    data = profile_data()
    data["joint_profiles"] = [
        r for r in data["joint_profiles"] if r["allocation"] != ResourceTopology().balanced_cycle(True)
    ]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Both balanced"):
        RolloutResourcePolicy("rlinf_fixed_workflow", path, groups=16)


def test_training_recall_closes_admission_before_waiting_for_physical_return():
    async def scenario():
        gate = ReleasedTrainingGate()
        assert await gate.acquire_env_command("too-early") is None, "Resident training must reject commands."
        await gate.offer(1)
        await gate.borrow()
        assert await gate.acquire_env_command("command-A") == "sleeping", "An acknowledged loan must admit."
        recall = asyncio.create_task(gate.close(final=True))
        await asyncio.sleep(0)
        assert not recall.done(), "Training must wait for the old command."
        assert await gate.acquire_env_command("command-B") is None, "Recall must reject younger commands."
        await gate.release_env_command("command-A")
        await recall
        await gate.offer(2)
        with pytest.raises(RuntimeError, match="advance"):
            await gate.offer(1)

    asyncio.run(scenario())


def test_data_channel_recalls_before_the_caller_can_convert_the_batch():
    events = []

    class Channel:
        def get(self):
            events.append("CPU data received")
            return object()

    channel = RecallChannel(Channel(), lambda: events.append("physical recall acknowledged"))
    channel.get()
    events.append("GPU conversion allowed")
    assert events == ["CPU data received", "physical recall acknowledged", "GPU conversion allowed"], (
        "The backend must retain data order and fence GPU work."
    )


class Remote:
    def __init__(self, function):
        self.remote = function


def bare_service():
    service = ResourceEnvService.__new__(ResourceEnvService)
    service.topology = ResourceTopology()
    service.states = {rank: "resident" if rank < 2 else "borrowed" for rank in range(6)}
    service.loads = {rank: 0 for rank in range(6)}
    service.revision = 0
    service.transitioning = False
    service.windows = ServiceWindows()
    service.training = ReleasedTrainingGate()
    service.resource_policy = None
    service.events = []
    service.rate_window = None
    service.save = lambda: None
    roles = {}

    async def set_role(unit, state):
        roles[unit] = state

    async def verify(unit, limit):
        assert not service.training.owners, "Release verification must follow actual command return."
        return {"non_environment_mb": 100}

    async def transition(rank, action):
        service.states[rank] = "borrowed" if action == "borrow" else "resident"

    service.router = SimpleNamespace(set_partition_unit_state=Remote(set_role), verify_partition_sleep=Remote(verify))
    service.transition = transition
    return service


def test_policy_plan_executes_both_donors_and_exact_physical_device_sets():
    async def scenario():
        service = bare_service()
        await service.training.offer(1)
        await service.apply_allocation({"training": 0, "rollout": 1, "tool": 6}, "cpu-fixture")
        event = service.events[-1]
        assert event["actual"] == event["target"], "The decision must match the acknowledged allocation."
        devices = event["devices"]
        combined = sum(devices.values(), [])
        assert sorted(combined) == [0, 1, 2, 4, 5, 6, 7], "Each controllable physical GPU must have one owner."
        assert len(combined) == len(set(combined)), "A GPU cannot have two exclusive owners."
        await service.training.acquire_env_command("in-flight")
        returning = asyncio.create_task(service.training_return(final=True))
        await asyncio.sleep(0)
        assert not returning.done(), "Recall must include command completion."
        await service.training.release_env_command("in-flight")
        await returning
        assert service.allocation() == {"training": 1, "rollout": 1, "tool": 5}, "Training must own its original GPU."

    asyncio.run(scenario())


def test_training_control_slot_cannot_host_a_baseline_episode():
    from psrl.workers.env_service.types import EnvUnit

    settings = {
        "gpus": [4, 5, 6, 7],
        "generation_devices": list(ResourceTopology().generation_devices),
        "elastic": False,
        "node_ip": "127.0.0.1",
        "slots_per_gpu": 2,
        "reservation": "episode",
        "tag": "cpu-fixture",
        "router_name": "cpu-fixture",
        "resource_policy": "episode_static",
    }
    config = router_config(settings)
    units = [EnvUnit.from_mapping(unit) for unit in config["units"]]
    assert len(units) == 5, "Static inference cards must stay outside the environment pool."
    assert units[-1].cpu_quota < 2 and units[-1].memory_mb < 8192, "The control slot cannot admit a tool container."
    assert not config["gpu_sharing"]["resident_enabled"], "Static comparison must exclude resident sharing."


def test_native_pipeline_cannot_restore_before_the_first_data_recall(monkeypatch):
    from rollout_training_adapter import actor_class

    events = []

    class NativeActor:
        def run_training(self, channel):
            events.append("load GPU model and optimizer")
            assert channel.get() == "first", "Prefetch must retain the first result."
            assert channel.get() == "second", "Later results must retain their original order."
            return "done"

    module = SimpleNamespace(MegatronActor=NativeActor)
    monkeypatch.setitem(sys.modules, "rlinf.workers.actor.megatron_actor_worker", module)
    actor = actor_class()()
    actor.resource_offered = True

    def recall():
        events.append("recall acknowledged")
        actor.resource_offered = False

    actor.recall_training = recall
    data = iter(("first", "second"))

    class Channel:
        def get(self):
            value = next(data)
            events.append("received " + value)
            return value

    assert actor.run_training(Channel()) == "done", "Native training must still complete."
    assert events == ["received first", "recall acknowledged", "load GPU model and optimizer", "received second"], (
        "The original early model load must be fenced without changing sample order."
    )


def test_dedicated_pressure_is_measured_without_changing_existing_snapshot_scope():
    from psrl.workers.env_service.command_gpu import GpuCommandScheduler
    from psrl.workers.env_service.ledger import EnvUnitLedger
    from psrl.workers.env_service.node_policy import NodeRules
    from psrl.workers.env_service.types import EnvUnit

    unit = EnvUnit(
        "gpu-4",
        "node",
        8,
        32768,
        (4,),
        4,
        92160,
        gpu_reservation="command",
        command_gpu_pool="pool",
        max_gpu_commands=1,
    )
    ledger = EnvUnitLedger([unit], NodeRules.build(policy="any"))
    scheduler = GpuCommandScheduler(ledger, None)
    scheduler.requests["running"] = SimpleNamespace(unit_id="gpu-4", state="active", shared_owner=None)
    assert scheduler.partition_snapshot() == {}, "The model controller's default snapshot must retain its scope."
    measured = scheduler.partition_snapshot(include_dedicated=True)
    assert measured["gpu-4"]["active"] == 1, "The resource policy must see actual dedicated GPU commands."


def test_closed_engine_reports_absence_without_inventing_zero_utilization():
    from rollout_engine_adapter import MeasuredEngineBridge

    async def scenario():
        bridge = MeasuredEngineBridge(SimpleNamespace(_async_engine=None))
        bridge.ready = True
        result = await bridge.dispatch({"method": "status"})
        assert result["closed"] and not result["ready"], "A stopped engine must report its real lifecycle state."
        assert result["kv"] is None, "Missing utilization must stay missing."

    asyncio.run(scenario())


@pytest.mark.parametrize("rollout_rate", [30, 100])
def test_dynarl_selects_best_candidate_but_commits_only_strict_improvement(rollout_rate):
    from paper_dynarl_scheduler import Component, DynamicPlanner

    planner = DynamicPlanner(
        [Component("rollout", (1, 2), True, 1), Component("tool", (1, 2), False, 1)],
        [],
        window_s=2,
    )
    # Exact predictors isolate the commit rule from regression approximation error.
    planner.models = {
        "rollout": SimpleNamespace(predict=lambda resources, queue, length: rollout_rate * resources),
        "tool": SimpleNamespace(predict=lambda resources, queue, length: 100 * resources),
    }
    for now in (0, 1, 2):
        planner.sample("rollout", now, {"gpu1": 0, "gpu2": 0})
    result = planner.choose(
        2, dict(rollout=2, tool=1), {name: dict(queue=8, length=32) for name in planner.components}, 3
    )
    assert result["allocation"] == dict(rollout=2, tool=1)
    assert result["uncommitted_proposal"]["allocation"] == dict(rollout=1, tool=2)
    assert result["uncommitted_proposal"]["predicted_rate"] <= result["current_rate"]
    assert result["predicted_rate"] == result["current_rate"]
    assert result["reason"] == "no_strict_improvement"


def test_calibration_and_evaluation_split_keeps_labels_and_images_aligned(tmp_path):
    import numpy as np
    from prepare_rollout_resource_comparison import partition_dataset

    for stage in ("calibration", "evaluation"):
        for task in ("cifar", "coco"):
            root = tmp_path / stage / task
            (root / "public").mkdir(parents=True)
            (root / "private").mkdir()
            np.savez(root / "public/images.npz", train_x=np.arange(8), test_x=np.arange(4))
            (root / "public/train_labels.json").write_text(json.dumps(list(range(8))))
            (root / "private/test_labels.json").write_text(json.dumps(list(range(4))))
        partition_dataset(tmp_path / stage, stage == "calibration", ["cifar", "coco"])
    for task in ("cifar", "coco"):
        for key, label in (("train_x", "public/train_labels.json"), ("test_x", "private/test_labels.json")):
            parts = []
            for stage in ("calibration", "evaluation"):
                root = tmp_path / stage / task
                with np.load(root / "public/images.npz") as arrays:
                    values = arrays[key].tolist()
                assert values == json.loads((root / label).read_text())
                parts.append(set(values))
            assert parts[0].isdisjoint(parts[1])
            assert parts[0] | parts[1] == set(range(8 if key == "train_x" else 4))


def test_profile_fingerprints_keep_backend_changes_distinct_from_policy_changes():
    from prepare_rollout_resource_comparison import fingerprints

    initial = {"rollout_training_adapter.py": "a", "paper_dynarl_scheduler.py": "b", "audit_rollout_resources.py": "c"}
    backend, policy = fingerprints(initial)
    assert fingerprints(dict(initial, **{"paper_dynarl_scheduler.py": "d"}))[0] == backend
    assert fingerprints(dict(initial, **{"paper_dynarl_scheduler.py": "d"}))[1] != policy
    assert fingerprints(dict(initial, **{"rollout_training_adapter.py": "d"}))[0] != backend
    assert fingerprints(dict(initial, **{"audit_rollout_resources.py": "d"})) == (backend, policy)


def test_resource_space_includes_all_feasible_generation_environment_splits():
    topology = ResourceTopology()
    assert len(topology.allocations(False)) == 5
    assert len(topology.allocations(True)) == 11
    assert {a["rollout"] for a in topology.allocations(True)} == set(range(1, 7))
    assert {a["tool"] for a in topology.allocations(True)} == set(range(1, 7))
    assert all(sum(a.values()) == 7 and min(a["rollout"], a["tool"]) > 0 for a in topology.allocations(True))
    assert topology.balanced_cycle(True) == dict(training=0, rollout=4, tool=3)


def test_environment_donor_can_expand_generation_to_six_replicas(tmp_path):
    policy = make_policy(tmp_path, "dynarl_rollout")
    policy.dynamic.models["rollout"] = SimpleNamespace(predict=lambda count, queue, length: 10 * count)
    policy.dynamic.models["tool"] = SimpleNamespace(predict=lambda count, queue, length: 100 * count)
    allocation = dict(training=0, rollout=1, tool=6)
    usage = {"training": {}, "rollout": {"generation": 1}, "tool": {str(g): 0 for g in range(6)}}
    metrics = {role: dict(queue=16, length=32) for role in allocation}
    for now in (0, 1, 2):
        result = policy.choose(now, allocation, metrics, usage, training_available=True, phase=1)
    assert result["allocation"] == dict(training=0, rollout=6, tool=1)
    assert result["donor"] == "tool"
    assert result["predicted_rate"] > result["current_rate"]


def test_recall_retains_environment_capacity_after_generation_expands():
    async def scenario():
        service = bare_service()
        await service.training.offer(1)
        await service.apply_allocation(dict(training=0, rollout=6, tool=1), "test expansion")
        assert service.events[-1]["devices"]["rollout"] == [1, 2, 4, 5, 6, 7]
        await service.training_return(final=True)
        assert service.allocation() == dict(training=1, rollout=5, tool=1)
        assert not service.training.borrowed

    asyncio.run(scenario())


def test_alternating_service_bursts_update_without_simultaneous_queue_pressure():
    windows = ServiceWindows(window_s=4, minimum_samples=4)
    result = None
    for index, start in enumerate((0, 0.2, 20, 20.2)):
        result = windows.observe(
            "rollout",
            2,
            dict(identity=str(index), started_at=start, finished_at=start + 0.1, queue=8, length=128),
            epoch=1,
        )
    assert result["completed_units"] == 4
    assert result["service_s"] == pytest.approx(0.4)
    assert result["rate"] == pytest.approx(10)
    assert result["component"] == "rollout"
    with pytest.raises(ValueError, match="twice"):
        windows.observe("rollout", 2, dict(identity="3", started_at=30, finished_at=31, queue=8, length=128), epoch=1)


def test_uneven_fast_cycle_profile_cannot_override_rlinf_paper_rule(tmp_path):
    values = profile_data()
    for row in values["joint_profiles"]:
        row["rollout_s"] = 1000 if row["allocation"] == ResourceTopology().balanced_cycle(True) else 1
    path = tmp_path / "cycle.json"
    path.write_text(json.dumps(values))
    policy = RolloutResourcePolicy("rlinf_fixed_workflow", path, groups=16)
    result = policy.choose(0, ResourceTopology().initial, {}, {}, training_available=True, phase=1)
    assert result["allocation"] == dict(training=0, rollout=4, tool=3)
    assert result["seconds"] >= 1000


def test_acceptance_rejects_nominal_policy_without_online_effects():
    from audit_rollout_resources import audit_policy_events

    with pytest.raises(ValueError, match="actual online"):
        audit_policy_events("dynarl_rollout", [], "policy_acceptance", 2)
    with pytest.raises(ValueError, match="partial request"):
        audit_policy_events("integration", [], "integration", 1)
    events = [
        dict(online_observation=dict(component=role), prediction_before=1, prediction_after=2)
        for role in ("rollout", "tool")
    ]
    result = audit_policy_events("dynarl_rollout", events, "policy_acceptance", 2)
    assert result["online_updates"] == 2, "Each component requires a real updated prediction."


def test_migration_probe_preserves_actual_prefix_and_original_budget():
    import hashlib

    from probe_rollout_resource_migration import verify_migration

    async def scenario():
        service = bare_service()
        service.version = 1
        running, migrated = asyncio.Event(), asyncio.Event()
        requests = []

        async def role(rank, state):
            service.states[rank] = state

        async def engine(rank, method, **request):
            if method == "status":
                await running.wait()
                return dict(requests=[dict(generated_tokens=4)])
            if method == "migrate":
                migrated.set()
                return dict(requested=1, version=1)
            assert method == "generate", "Only actual generation calls belong in this probe."
            requests.append((rank, request))
            if rank == 0:
                running.set()
                await migrated.wait()
                return dict(tokens=[50, 51, 52, 53], migrated=True, finished=False, version=1)
            return dict(
                tokens=[54] * request["remaining"],
                finished=True,
                version=1,
                input_sha256=hashlib.sha256(json.dumps(request["ids"]).encode()).hexdigest(),
            )

        service.engine, service.role = engine, role
        await verify_migration(service)
        assert requests[1][1]["ids"] == [42] * 128 + [50, 51, 52, 53], "Continuation must include generated tokens."
        assert requests[1][1]["remaining"] == 252, "Migration must preserve the original total token budget."
        assert service.allocation() == service.topology.initial, "Validation must restore the initial partition."

    asyncio.run(scenario())


def test_online_updates_preserve_infrequent_allocation_calibration():
    from paper_dynarl_scheduler import CalibratedThroughput

    seed = [dict(resources=count, queue=8, length=32, rate=count * 10) for count in range(1, 7)]
    model = CalibratedThroughput(seed)
    for _ in range(300):
        model.observe(dict(resources=1, queue=8, length=32, rate=11))
    assert len(model.rows) == len(seed) + 256, "Online history must stay bounded while preserving calibration."
    assert model.predict(6, 8, 32) > 0, "An infrequent allocation must remain available after a long stable phase."


def test_all_shared_command_pool_admits_host_only_after_binding():
    from psrl.workers.env_service.ledger import EnvUnitLedger
    from psrl.workers.env_service.node_policy import NodeRules
    from psrl.workers.env_service.types import EnvDemand, EnvUnit

    unit = EnvUnit(
        "shared",
        "node",
        2,
        8192,
        (4,),
        1,
        90000,
        gpu_reservation="command",
        command_gpu_pool="pool",
        shared_rollout_replica_rank=0,
        model_headroom_mb=8192,
    )
    ledger = EnvUnitLedger([unit], NodeRules.build(policy="any"))
    demand = EnvDemand(2, 8192, True, 4096)
    assert ledger.try_admit("A", demand, "node").status == "wait", "Unbound endpoints must remain fenced."
    ledger._blocked_units.discard("shared")
    admitted = ledger.try_admit("A", demand, "node")
    assert admitted.status == "granted", "All shared GPU pools still need independent host leases."
    assert not admitted.lease.gpu_active, "Host admission must not grant GPU access."
    assert admitted.lease.gpu_candidate_unit_ids == ("shared",), "Command selection must retain its control gate."
    assert ledger.try_admit("B", demand, "node").status == "wait", "Host CPU and memory limits still apply."
    ledger.block_gpu_cleanup(admitted.lease.lease_id, "shared")
    ledger.release(admitted.lease.lease_id)
    assert ledger.try_admit("C", demand, "node").status == "wait", "Unconfirmed cleanup must keep admission closed."


def test_calibration_contract_ignores_locations_but_rejects_model_drift():
    from prepare_rollout_resource_comparison import workload_config

    base = dict(
        runner=dict(max_steps=1, output_dir="cal", experiment_name="cal", seq_length=1024),
        data=dict(train_data_paths=["cal.jsonl"], rollout_batch_size=16),
        science=dict(paper_priority=False),
        actor=dict(precision="fp16"),
    )
    other = json.loads(json.dumps(base))
    other["runner"].update(max_steps=10, output_dir="test", experiment_name="test")
    other["data"]["train_data_paths"] = ["test.jsonl"]
    other["science"]["paper_priority"] = True
    assert workload_config(base) == workload_config(other), "Only stage controls and locations may differ."
    other["actor"]["precision"] = "bf16"
    assert workload_config(base) != workload_config(other), "Precision changes invalidate measured calibration."


def test_language_calibration_and_evaluation_are_disjoint(tmp_path):
    from prepare_rollout_resource_comparison import partition_dataset

    tasks = ["languageModelingFineWeb", "naturalLanguageInferenceMNLI"]
    for stage in ("calibration", "evaluation"):
        for task in tasks:
            for split in ("public", "private"):
                folder = tmp_path / stage / task / split
                folder.mkdir(parents=True)
                (folder / "rows.json").write_text(json.dumps([{"id": i} for i in range(8)]))
        selections = partition_dataset(tmp_path / stage, stage == "calibration", tasks)
        assert len(selections) == 4
    for task in tasks:
        for split in ("public", "private"):
            parts = [json.loads((tmp_path / stage / task / split / "rows.json").read_text())
                     for stage in ("calibration", "evaluation")]
            assert [len(rows) for rows in parts] == [4, 4]
            assert {row["id"] for row in parts[0]}.isdisjoint(row["id"] for row in parts[1])
            assert {row["id"] for rows in parts for row in rows} == set(range(8))


@pytest.mark.parametrize("transitioning,revision", [(True, 0), (False, 1)])
def test_generation_evidence_survives_resource_transitions(transitioning, revision):
    from audit_rollout_resources import audit_policy_events

    service = bare_service()
    service.version = 1
    allocation = service.allocation()
    service.transitioning, service.revision = transitioning, revision
    saves = []
    service.save = lambda: saves.append(len(service.events))
    service.events.append(dict(migration_probe=dict(accepted=True, source_physically_released=True)))
    row = dict(identity="request-A", started_at=1.0, finished_at=2.0, queue=4, length=128, gpu=4)
    service.record_service("rollout", row, 0, allocation)
    result = audit_policy_events("integration", service.events, "integration", 1)
    assert result["used_generation_gpus"] == [4]
    execution = service.events[-1]
    assert execution["component_execution"] == "rollout"
    assert not execution["throughput_eligible"]
    assert execution["before"] == execution["after"], "Equal counts do not prove stable ownership."
    assert not service.windows.identities, "Transition completions must stay outside throughput fitting."
    assert not any("component_service" in event for event in service.events)
    assert saves, "Excluded throughput samples still require durable execution evidence."


def test_stable_completions_keep_single_throughput_sample():
    service = bare_service()
    service.version = 1
    row = dict(identity="request-B", started_at=1.0, finished_at=2.0, queue=4, length=128, gpu=1)
    service.record_service("rollout", row, 0, service.allocation())
    assert len([e for e in service.events if "component_execution" in e]) == 1
    assert len([e for e in service.events if "component_service" in e]) == 1
    assert service.events[0]["throughput_eligible"]
    assert service.windows.identities == {("rollout", "request-B")}


def test_migration_probe_alone_cannot_replace_workload_generation():
    from audit_rollout_resources import audit_policy_events

    events = [dict(migration_probe=dict(accepted=True, source_physically_released=True, destination_gpu=4))]
    with pytest.raises(ValueError, match="initially environmental"):
        audit_policy_events("integration", events, "integration", 1)
