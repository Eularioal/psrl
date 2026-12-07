"""Replay historical startup configurations against one current frozen implementation."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from experiment_source import manifest
from prepare_initialization_diagnostic import BOUNDARY, READY
from prepare_vision_fleet import BASE_ARMS, read, replace_once, save


def historical_capacity(arm, design):
    """Resolve the actual budget from telemetry when old arguments omitted it."""
    explicit = design["args"].get("dedicated_gpu_budget_mib")
    if explicit is not None:
        return explicit
    units = {f"gpu-{index}" for index in design["gpu_budget"]["dedicated_environment"]}
    log = arm / design["args"]["mode"] / "telemetry.jsonl"
    for line in log.read_text().splitlines():
        row = json.loads(line)
        samples = {unit["unit_id"]: unit["gpu_memory_mb"] for unit in row.get("units", [])
                   if unit["unit_id"] in units}
        values = set(samples.values())
        if set(samples) == units and len(values) == 1:
            return values.pop()
    raise ValueError(f"No unambiguous historical capacity in {str(arm)!r}.")


def prepare(args):
    base, root = args.base.resolve(), args.output.resolve()
    audit = read(base / "source-input-audit.json")
    current = {f"{name}/{key}": value for name in audit["source_roots"]
               for key, value in manifest(Path(audit["repo"]) / name).items()}
    if current != audit["input_manifest"]:
        raise ValueError("Current application differs from the freshly prepared base. Freeze it again.")
    root.mkdir(exist_ok=False)
    shutil.copy2(__file__, root / "prepare.py")
    shutil.copytree(base / "frozen", root / "frozen", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    replace_once(root / "frozen/psrl/trainer/ppo/ray_trainer.py", BOUNDARY, READY + BOUNDARY)
    frozen = manifest(root / "frozen")
    shutil.copytree(base / "runner", root / "runner", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ("poll-runtime.py", "startup-observer.py", "source-input-audit.json"):
        (root / name).write_text((base / name).read_text().replace(str(base), str(root)))
    (root / "STOP").write_text("Initialization diagnostics only. Use DIAGNOSTIC_STOP to cancel.\n")
    cases, audits = [], {}
    for spec in args.reference:
        name, reference = spec.split("=", 1)
        reference = Path(reference).resolve()
        case = root / name
        case.mkdir()
        cases.append(name)
        audits[name] = {}
        task_hash = None
        for policy in BASE_ARMS:
            prior = reference / policy
            original = read(prior / "design.json")
            target = case / policy
            target.mkdir()
            (target / "source").symlink_to(root / "frozen", target_is_directory=True)
            tasks = prior / "tasks.parquet"
            shutil.copy2(tasks, target / "tasks.parquet")
            digest = hashlib.sha256(tasks.read_bytes()).hexdigest()
            if task_hash is not None and digest != task_hash:
                raise ValueError("Historical policy tasks differ. Refusing a matched replay.")
            task_hash = digest
            design = read(base / "g20-2" / policy / "design.json")
            runtime = {key: design["args"][key] for key in ("repo", "local_python_site")}
            design["args"].update(original["args"])
            design["args"].update(runtime)
            capacity = historical_capacity(prior, original)
            design["args"].update(output=str(target), node_ip=args.node,
                                  local_python_site=str(root / "frozen/dependencies"),
                                  arm_timeout=1200, total_timeout=1200, episode_timeout_s=900,
                                  gpu_wait_timeout_s=600, initialization_only=True,
                                  dedicated_gpu_budget_mib=capacity)
            if args.runtime_image:
                # Diagnostics stop before any environment task is dispatched.
                # Record the preflight image replacement; never call it an exact
                # container-environment reproduction of the historical run.
                design["args"]["image"] = args.runtime_image
            design.update(gpu_budget=original["gpu_budget"], steps_per_arm=0, training_episodes_per_arm=0,
                          comparison="Historical startup configuration with current implementation. Zero dispatch.")
            save(target / "design.json", design)
            save(target / "source-manifest.json", frozen)
            differences = {key: [original["args"].get(key), design["args"].get(key)]
                           for key in original["args"].keys() | design["args"].keys()
                           if original["args"].get(key) != design["args"].get(key)}
            permitted = {"repo", "output", "node_ip", "local_python_site", "arm_timeout", "total_timeout",
                         "episode_timeout_s", "gpu_wait_timeout_s", "initialization_only", "dedicated_gpu_budget_mib",
                         "resident_enabled", "resident_pressure_gib"}
            if args.runtime_image:
                permitted.add("image")
            if set(differences) - permitted:
                raise ValueError(f"Unplanned historical configuration difference: {differences!r}.")
            audits[name][policy] = dict(reference=str(prior), task_sha256=digest, differences=differences,
                                       effective_capacity_mib=capacity, actual_work=dict(steps=0, trajectories=0),
                                       exact_container_image=original["args"]["image"] == design["args"]["image"])
        save(case / "protocol.json", dict(reference=str(reference), purpose="Initialization only", actual_steps=0))
    save(root / "case-equivalence.json", audits)
    config = read(base / "poll-config.json")
    for key in ("prepare_command", "cleanup_command"):
        config[key] = [value.replace(str(base), str(root)) for value in config[key]]
    command = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", args.node,
               "nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]
    config.update(root=str(root), node=args.node, gpu_uuids=subprocess.check_output(command, text=True, timeout=15).split(),
                  cases=cases, initial_stable_idle_s=600, wait_budget_s=1200, total_budget_s=10800)
    save(root / "poll-config.json", config)
    save(root / "plan.json", dict(cases=cases, policies=BASE_ARMS, total_budget_s=10800,
                                  per_arm_budget_s=1200, attempts_per_arm=1, actual_training_steps=0,
                                  scope="Current application, original model, task bytes, layout, capacity and configured steps.",
                                  stop="First failure, deadline, DIAGNOSTIC_STOP, or completion."))
    print(f"Prepared {len(cases)} historical configurations with three policies each.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--reference", action="append", required=True)
    parser.add_argument("--runtime-image", help="Explicit preflight-only image replacement; recorded as a deviation.")
    prepare(parser.parse_args())
