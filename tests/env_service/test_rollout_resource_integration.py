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
from rollout_training_adapter import RecallChannel
from rollout_training_gate import ReleasedTrainingGate


def profile_data():
    observations = []
    for role, counts, speed in (("rollout", (1, 2), 100), ("tool", (4, 5, 6), 1)):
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
        "schema": 1,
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
    assert first["allocation"] == {"training": 0, "rollout": 1, "tool": 6}, "Measured winner must be applied."
    assert first["chunk"] == 16, "The original whole rollout batch must be preserved."
    assert first["mode"] == "cycle", "The generation and tool loop must retain its measured joint cost."
    second = policy.choose(1, legal_allocations(False)[0], {}, {}, training_available=False, phase=1)
    assert second["allocation"] == {"training": 1, "rollout": 1, "tool": 5}, "Recall must exclude the trainer."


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
    data["joint_profiles"].pop()
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Every legal"):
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
    service.states = {0: "resident", 1: "resident"}
    service.loads = {0: 0, 1: 0}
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
        partition_dataset(tmp_path / stage, stage == "calibration")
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
