"""Run the released RLinf placement search without replacing its decision rules."""

import hashlib
import importlib
import math
import sys
import tarfile
from argparse import Namespace
from pathlib import Path

POLICY_DIRS = ("toolkits/auto_placement/", "rlinf/scheduler/dynamic_scheduler/")


def verify_sources(author, archive):
    """Compare every policy Python file with the fixed author Git archive."""
    author = Path(author).resolve()
    expected = {}
    with tarfile.open(archive) as stream:
        for member in stream.getmembers():
            if member.isfile() and member.name.endswith(".py") and member.name.startswith(POLICY_DIRS):
                expected[member.name] = hashlib.sha256(stream.extractfile(member).read()).hexdigest()
    actual = {
        str(path.relative_to(author)): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in POLICY_DIRS for path in (author / directory).rglob("*.py")
    }
    if not expected or actual != expected:
        raise ValueError("Executed author scheduling files differ from the pinned archive.")
    return actual


def search_static(author, config, costs, *, devices=4):
    """Translate measured backend costs into the author's reasoning workflow API.

    Science tools remain on their separately declared environment devices.
    Rollout cost includes the multi-turn tool interaction on that fixed pool.
    """
    if devices < 1 or set(costs) != {"actor", "inference", "rollout"}:
        raise ValueError("Static placement requires all three measured component costs.")
    if any(not math.isfinite(value) or value <= 0 for value in costs.values()):
        raise ValueError("Component costs must be finite positive seconds.")
    author = Path(author).resolve()
    toolkit = author / "toolkits/auto_placement"
    for name in ("util", "node", "placement", "workflow", "fitter", "auto_placement_worker"):
        previous = sys.modules.get(name)
        if previous is not None and Path(previous.__file__).resolve().parent != toolkit:
            raise ValueError(f"Author module {name!r} is shadowed by another installation.")
    sys.path[:0] = [str(toolkit), str(author)]
    util = importlib.import_module("util")
    worker_module = importlib.import_module("auto_placement_worker")
    if Path(worker_module.__file__).resolve().parent != toolkit:
        raise ValueError("The placement search did not load from the pinned author source.")
    # The adapter describes backend capacity. All cost models and search remain author code.
    util._GLOBAL_CONFIG = Namespace(
        task_type="reasoning", total_gpus=devices,
        group_size=config["algorithm"]["group_size"],
        n_minibatches=config["algorithm"]["n_minibatches"],
        rollout_batch_size=config["data"]["rollout_batch_size"],
        seq_length=config["runner"]["seq_length"],
        max_running_requests=config["rollout"]["max_running_requests"],
        gpu_memory_utilization=config["rollout"]["gpu_memory_utilization"],
        components_config={name: Namespace(model_parallel_size=1, max_world_size=devices,
                                           collocated_cost_total=seconds) for name, seconds in costs.items()},
    )
    graph = {"rollout": ["inference"], "inference": ["actor"], "actor": []}
    if not config["algorithm"]["recompute_logprobs"]:
        graph = {"rollout": ["actor"], "actor": []}
    worker = worker_module.AutoPlacementWorker(None, None, graph)
    result = worker.run()
    if result is None:
        raise ValueError("The author search found no executable placement.")
    placements = {node.role: list(ids) for node, ids in result.placement.items()}
    if result.is_hybrid():
        raise ValueError("The author reasoning backend does not support hybrid execution plans.")
    return {"mode": result.mode.value, "devices": devices, "placements": placements,
            "predicted_seconds": result.total_cost, "measured_costs": dict(costs),
            "decision_source": str(Path(worker_module.__file__).resolve()),
            "scope": "Author reasoning GPU plan with fixed external Science tool pool."}


def apply_static(config, plan):
    """Apply the author plan to the actual runner placement, including temporal sharing."""
    placements = plan["placements"]
    if not {"actor", "rollout"} <= placements.keys():
        raise ValueError("A runnable author plan must include actor and rollout.")
    for ids in placements.values():
        if not ids or ids != list(range(ids[0], ids[-1] + 1)) or min(ids) < 0 or max(ids) >= plan["devices"]:
            raise ValueError("Author reasoning placement must use contiguous declared devices.")
    cluster = config["cluster"]
    cluster.update(auto_scheduler=False, use_pre_process_policy=False, use_wait_before_last_iter_policy=False)
    if plan["mode"] == "collocated":
        if any(ids != placements["actor"] for ids in placements.values()):
            raise ValueError("A collocated plan must place all roles on the same devices.")
        ids = placements["actor"]
        cluster["component_placement"] = {"actor,rollout": f"{ids[0]}-{ids[-1]}", "reward": "all"}
    elif plan["mode"] == "disaggregated":
        flat = [gpu for ids in placements.values() for gpu in ids]
        if len(flat) != len(set(flat)):
            raise ValueError("A disaggregated plan must have disjoint component devices.")
        cluster["component_placement"] = {
            **{role: f"{ids[0]}-{ids[-1]}" for role, ids in placements.items()}, "reward": "all"}
    else:
        raise ValueError(f"Unsupported author schedule mode {plan['mode']!r}.")
    return config
