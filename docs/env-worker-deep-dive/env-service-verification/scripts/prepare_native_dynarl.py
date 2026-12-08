"""Freeze native DynaRL reconstruction with resident tools and complete Env controls."""

import argparse
import difflib
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import yaml
from omegaconf import OmegaConf

from experiment_source import manifest
from prepare_rlinf_science_dynamic import SCRIPTS, write
from prepare_science_common_backend import main as prepare_common
from prepare_vision_fleet import replace_once


def prepare(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepare_common(args)
    root = args.output.resolve()
    source = root / "source"
    author = source / "rlinf-author"
    originals = {str(p.relative_to(source)): p.read_text() for p in source.rglob("*.py")}
    for name in ("native_dynarl_policy.py", "native_dynarl_runtime.py", "native_owned_cleanup.py"):
        shutil.copy2(SCRIPTS / name, source / name)
    runner = source / "run_rlinf_science_dynamic.py"
    content = runner.read_text()
    start = content.index('        ids = []\n', content.index('    finally:', content.index('def run_arm(')))
    end = content.index('        ray.shutdown()\n', start)
    runner.write_text(content[:start] + '''        from native_owned_cleanup import cleanup_owned
        status["container_cleanup"] = cleanup_owned(settings["tag"])
''' + content[end:])
    replace_once(runner, '        if status["status"] == "completed_workload" and final["idle"]:',
                 '        if status["status"] == "completed_workload" and final["idle"] and status["container_cleanup"]["complete"]:')
    replace_once(runner, '        nodes = [n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]]',
                 '''        from native_owned_cleanup import restore_cleanup_signal
        restore_cleanup_signal()
        nodes = [n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]]''')
    manager = author / "rlinf/scheduler/dynamic_scheduler/manager.py"
    manager.write_text(manager.read_text() + "\nfrom native_dynarl_runtime import install_manager\ninstall_manager(globals())\n")
    compute = author / "rlinf/workers/megatron_worker.py"
    compute.write_text(compute.read_text() + "\nfrom native_dynarl_runtime import instrument_compute\ninstrument_compute(MegatronWorker)\n")
    rollout = source / "rlinf_science_rollout.py"
    rollout.write_text(rollout.read_text() + "\nfrom native_dynarl_runtime import instrument_rollout\ninstrument_rollout(ScienceVLLMWorker)\n")

    target = root / "dynarl_native"
    shutil.copytree(root / "rlinf_dynamic", target)
    cfg = yaml.safe_load((target / "config.yaml").read_text())
    cfg["runner"].update(output_dir=str(target), experiment_name="dynarl_native")
    cfg["science"].update(output=str(target), socket=cfg["science"]["socket"] + "-dynarl")
    cfg["science"]["native_dynarl"] = {"enabled": True, "window_s": 4.0, "profile": str(args.profile.resolve())}
    (target / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    settings = json.loads((target / "tools.json").read_text())
    settings.update(output=str(target / "episodes"), tag=settings["tag"] + "-dynarl", socket=cfg["science"]["socket"])
    write(target / "tools.json", settings)

    arms = ["dynarl_native", "env_full", "command_static", "episode_static"]
    author_utils = author / "rlinf/scheduler/dynamic_scheduler/utils.py"
    spec = importlib.util.spec_from_file_location("native_dynarl_author_utils", author_utils)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    valid_sizes = {}
    for name in [*arms, "rlinf_dynamic", "rlinf_static"]:
        path = root / name / "config.yaml"
        cfg = yaml.safe_load(path.read_text())
        cfg["data"]["rollout_batch_size"] = args.groups
        cfg["science"].setdefault("native_dynarl", {"enabled": False})
        valid_sizes[name] = module.get_valid_dp_sizes(OmegaConf.create(cfg), 4, 1)
        if not {1, 3, 4}.issubset(valid_sizes[name]):
            raise ValueError(f"The native study requires measured actor sizes 1, 3 and 4, got {valid_sizes[name]!r}.")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        settings = json.loads((root / name / "tools.json").read_text())
        if not settings.get("backend") == "env" and settings.get("container_lifecycle") == "trajectory":
            raise ValueError("Native controls must preserve resident tool containers.")

    rows = [json.loads(line) for line in (root / "tasks.jsonl").read_text().splitlines()]
    with (root / "tasks.jsonl").open("w") as stream:
        for index in range(args.groups * args.steps):
            row = dict(rows[index % len(rows)])
            row["prompt"] = f"Science task {index}:" + row["prompt"].split(":", 1)[1]
            stream.write(json.dumps(row) + "\n")

    audit = source / "audit_science_common_backend.py"
    text = audit.read_text().replace('name == "rlinf_dynamic"', 'name in ("rlinf_dynamic", "rlinf_static", "dynarl_native")')
    text = text.replace('name != "rlinf_dynamic"', 'name not in ("rlinf_dynamic", "rlinf_static", "dynarl_native")')
    text = text.replace('"scheduler_unchanged": True', '"scheduler_unchanged": protocol["scheduler_unchanged"]')
    text = text.replace('    if all(row["status"] == "complete" for row in arms.values()):',
                        '    if protocol.get("calibration") and all(row["status"] == "complete" for row in arms.values()):\n'
                        '        result["status"] = "complete"\n'
                        '    if "env_full" in arms and all(row["status"] == "complete" for row in arms.values()):')
    audit.write_text(text)
    patch = []
    for filename, before in originals.items():
        after = (source / filename).read_text()
        if before != after:
            patch.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                             fromfile="native-input/" + filename, tofile="reconstruction/" + filename))
    (root / "native-reconstruction.patch").write_text("".join(patch))
    protocol = json.loads((root / "protocol.json").read_text())
    protocol.update(arms=arms, groups_per_step=args.groups, author_dp_preflight=valid_sizes,
                    expected={"trajectories": args.groups * args.steps * 2,
                              "commands": args.groups * args.steps * 4,
                              "logical_model_requests": args.groups * args.steps * 6},
                    source_manifest=manifest(source), scheduler_unchanged=False,
                    scheduler_files=manifest(author / "rlinf/scheduler/dynamic_scheduler"),
                    max_arm_s=3000 if args.steps == 2 else 6000,
                    tasks_sha256=hashlib.sha256((root / "tasks.jsonl").read_bytes()).hexdigest(),
                    baseline_identity="Paper Algorithm 1 reconstruction on native RLinf. Not author released Algorithm 1 code.",
                    policy_scope="Native rollout to actor transfers and original migration and resharding. Algorithm 2 excluded.",
                    profiling_scope="Independent 48-group calibration with legal DP=3. Explicit local log-linear ridge regression.")
    protocol["max_queue_s"] = len(arms) * protocol["max_arm_s"] + 600
    protocol["comparison_conditions"]["dynarl_native"] = dict(
        protocol["comparison_conditions"]["rlinf_dynamic"],
        decision="Paper Algorithm 1 reconstruction with calibrated throughput and sustained KV utilization")
    write(root / "protocol.json", protocol)
    shutil.copy2(SCRIPTS / "prepare_native_dynarl.py", root / "prepare-native.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--steps", type=int, choices=(2, 10), default=2)
    parser.add_argument("--groups", type=int, default=48)
    prepare(parser.parse_args())
