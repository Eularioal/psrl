"""Execute production cleanup paths with local substitutes for distributed resources."""

import ast
import importlib.util
import logging
import os
import pickle
import socket
import sys
from pathlib import Path
from time import perf_counter
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("cleanup_under_test", ROOT / "psrl/utils/cleanup.py")
cleanup = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = cleanup
spec.loader.exec_module(cleanup)


def load_function(name, namespace, class_name=None):
    tree = ast.parse((ROOT / "psrl/trainer/main_ppo.py").read_text())
    nodes = (
        tree.body
        if class_name is None
        else next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    )
    node = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    scope = dict(
        cleanup_scope=cleanup.cleanup_scope,
        close_replay_buffer=cleanup.close_replay_buffer,
        psrl_logger=logging.getLogger("test.cleanup"),
        logging=logging,
        os=os,
        socket=socket,
        perf_counter=perf_counter,
        **namespace,
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), "main_ppo.py", "exec"), scope)
    return scope[name]


def install(monkeypatch, name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize("failure", ["registration", "constructor", "init_workers", "fit", "cleanup", None])
def test_task_runner_cleans_all_created_resources(monkeypatch, failure):
    events = []
    original = ValueError("Original task failure.")

    def action(name):
        events.append(name)
        if name == failure:
            raise original
        if failure in ("fit", "cleanup") and name in ("env_close", "buffer_close"):
            raise OSError(f"Injected {name} failure.")

    class Trainer:
        def __init__(self, **kwargs):
            action("constructor")

        def init_workers(self):
            action("init_workers")
            self.replay_buffer = SimpleNamespace(close=lambda: action("buffer_close"))

        def fit(self):
            action("fit")

        def stop_env_service(self):
            action("env_close")

    install(monkeypatch, "transfer_queue", init=lambda config: action("tq_init"), close=lambda: action("tq_close"))
    install(monkeypatch, "psrl.trainer.ppo.ray_trainer", PSRL_RayPPOTrainer=Trainer)
    runner = SimpleNamespace(role_worker_mapping={}, init_resource_pool_mgr=lambda config: None)
    for method in (
        "add_actor_rollout_worker",
        "add_critic_worker",
        "add_ref_policy_worker",
        "add_reward_model_worker",
        "add_dummy_worker",
    ):
        setattr(runner, method, lambda config: None)
    runner.add_actor_rollout_worker = lambda config: action("registration")
    run = load_function("run", {}, "TaskRunner")
    config = OmegaConf.create({"transfer_queue": {}})
    if failure is None:
        run(runner, config)
    elif failure == "cleanup":
        with pytest.raises(cleanup.CleanupError) as captured:
            run(runner, config)
        assert len(captured.value.failures) == 2
    else:
        with pytest.raises(ValueError) as captured:
            run(runner, config)
        assert captured.value is original
    assert events[-1] == "tq_close"
    if failure not in ("registration", "constructor", "init_workers"):
        assert events[-3:] == ["env_close", "buffer_close", "tq_close"]
    elif failure == "init_workers":
        assert events[-2:] == ["env_close", "tq_close"]


@pytest.mark.parametrize("failure", ["create", "wait", None])
def test_driver_disconnects_even_when_actor_creation_or_execution_fails(monkeypatch, failure):
    events = []
    original = ValueError("Remote job failed.")

    def action(name):
        events.append(name)
        if name == failure:
            raise original

    class Runner:
        @classmethod
        def options(cls, **kwargs):
            return cls

        @classmethod
        def remote(cls):
            action("create")
            return SimpleNamespace(run=SimpleNamespace(remote=lambda config: "job"))

    ray = SimpleNamespace(
        is_initialized=lambda: True,
        shutdown=lambda: action("shutdown"),
        get_runtime_context=lambda: SimpleNamespace(gcs_address="local-test"),
        get=lambda job: action("wait"),
        timeline=lambda **kwargs: action("timeline"),
    )
    install(monkeypatch, "verl.utils.device", is_cuda_available=False)
    run = load_function("run_ppo", dict(ray=ray, _reserve_excess_nodes=lambda config: []))
    config = SimpleNamespace(global_profiler=SimpleNamespace(tool=None), ray_kwargs={"timeline_json_file": "trace"})
    if failure:
        with pytest.raises(ValueError) as captured:
            run(config, Runner)
        assert captured.value is original
    else:
        run(config, Runner)
        assert events[-2:] == ["timeline", "shutdown"]
    assert events[-1] == "shutdown"


def test_cleanup_errors_can_cross_process_boundary():
    error = cleanup.CleanupError([("resource", OSError("Close failed."))])
    restored = pickle.loads(pickle.dumps(error))
    assert restored.failures[0][0] == "resource"
    assert isinstance(restored.failures[0][1], OSError)


def test_cancellation_preserved_after_cleanup_failure():
    original = KeyboardInterrupt()
    events = []
    with pytest.raises(KeyboardInterrupt) as captured:
        with cleanup.cleanup_scope() as register:
            register("last", lambda: events.append("last"))
            register("broken", lambda: (_ for _ in ()).throw(OSError("Close failed.")))
            raise original
    assert captured.value is original
    assert events == ["last"]
