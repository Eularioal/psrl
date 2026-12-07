"""Check constructor ordering while replacing GPU workers and Ray with controlled services."""

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).parents[2] / "psrl/trainer/ppo/ray_trainer.py"


def startup_block():
    """Extract the production service preparation block without importing GPU engines."""
    tree = ast.parse(SOURCE.read_text())
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PSRL_RayPPOTrainer")
    constructor = next(node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    start = next(index for index, node in enumerate(constructor.body)
                 if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ps_manager_ready"
                                                        for t in node.targets)) - 1
    end = next(index for index, node in enumerate(constructor.body)
               if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
               and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "_init_dump_executor")
    return compile(ast.Module(body=constructor.body[start:end + 1], type_ignores=[]), str(SOURCE), "exec")


@pytest.mark.parametrize("failed", [False, True])
def test_data_preparation_overlaps_service_but_failure_blocks_following_work(failed):
    events = []
    pending = object()
    trainer = SimpleNamespace(
        _init_ps_manager=lambda: pending,
        _init_tokenizer=lambda: events.append("tokenizer"),
        _init_data_processor=lambda: events.append("data"),
        _init_dump_executor=lambda: events.append("dump"),
    )

    def gateway(port):
        assert port is pending
        return SimpleNamespace(launch_router=SimpleNamespace(remote=lambda: events.append("gateway_submitted")))

    def get(ref):
        assert ref is pending
        assert events == ["gateway_submitted", "tokenizer", "data"]
        if failed:
            raise RuntimeError("Service startup failed.")
        events.append("service_ready")
        return 12345

    trainer.init_rollout_gateway = gateway
    namespace = dict(self=trainer, ray=SimpleNamespace(get=get), time=SimpleNamespace(perf_counter=lambda: 0),
                     psrl_logger=logging.getLogger(__name__))
    if failed:
        with pytest.raises(RuntimeError, match="Service startup failed"):
            exec(startup_block(), namespace)
        assert "dump" not in events
        assert not hasattr(trainer, "ps_manager_grpc_port")
    else:
        exec(startup_block(), namespace)
        assert trainer.ps_manager_grpc_port == 12345
        assert events[-2:] == ["service_ready", "dump"]


def test_pipeline_managers_are_prepared_once_without_starting_dispatch():
    """Preparing managers must preserve their identities until the later dispatch phase."""
    tree = ast.parse(SOURCE.read_text())
    trainer_class = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                         and node.name == "PSRL_RayPPOTrainer")
    methods = {node.name: node for node in trainer_class.body if isinstance(node, ast.FunctionDef)}
    created = []

    class ActorType:
        def options(self, **kwargs):
            return self

        def remote(self, *args, **kwargs):
            handle = object()
            created.append(handle)
            return handle

    namespace = dict(
        ray=SimpleNamespace(remote=lambda cls: ActorType()),
        PSRL_AgentLoopManager=object, RewardLoopManager=object,
        NodeAffinitySchedulingStrategy=lambda **kwargs: None,
        resolve_active_managers=lambda config: [],
    )
    for name in ("init_agent_loop_manager", "init_reward_manager"):
        exec(compile(ast.Module(body=[methods[name]], type_ignores=[]), str(SOURCE), "exec"), namespace)
    trainer = SimpleNamespace(
        agent_loop_manager=None, reward_manager=None,
        config=SimpleNamespace(psrl=SimpleNamespace(reward_service_ip="test"), reward=object()),
        data_queue_size=1, max_concurrency=1, agent_loop_workers=[], reward_loop_workers=[],
        ps_manager_handle=object(), data_processor=object(), rollout_coordinator=object(),
        group_post_process_fn=None, buffer_post_process_fn=None, env_router_handle=object(),
        agent_worker_node_ips=[], ip_to_node_id={"test": "node"}, tokenizer=object(), processor=None,
        reward_model_to_manager={}, init_reward_loop_workers=lambda: None,
    )
    for name in ("init_agent_loop_manager", "init_reward_manager"):
        setattr(trainer, name, lambda name=name: namespace[name](trainer))
    trainer.init_agent_loop_manager()
    trainer.init_reward_manager()
    before = (trainer.agent_loop_manager, trainer.reward_manager)
    trainer.init_agent_loop_manager()
    trainer.init_reward_manager()
    assert len(created) == 2, "Preparation and fit must reuse the same two managers."
    assert before == (trainer.agent_loop_manager, trainer.reward_manager), "Manager identities must remain stable."
