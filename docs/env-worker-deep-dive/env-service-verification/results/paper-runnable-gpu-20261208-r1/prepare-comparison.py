"""Freeze runnable native policies and Env controls without claiming full paper reproduction."""

import argparse
import hashlib
import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml
from experiment_source import manifest
from omegaconf import OmegaConf
from prepare_paper_priority_training import install_priority
from prepare_rlinf_science_dynamic import COMMIT, REPO, SCRIPTS, write
from prepare_science_common_backend import main as prepare_common
from prepare_vision_fleet import replace_once

ARMS = ["rlinf_dynamic", "rlinf_priority", "command_static", "env_full", "episode_static"]
LABELS = {
    "rlinf_dynamic": "RLinf public request-count dynamic policy",
    "rlinf_priority": "RLinf public dynamic policy plus DynaRL Algorithm 2 ablation",
    "command_static": "Command static pool",
    "episode_static": "Episode static pool",
    "env_full": "Env command release, resident surplus sharing and whole-GPU lending",
}


def prepare_case(root, args, steps):
    prepare_common(SimpleNamespace(output=root, author_repo=args.author_repo, node=args.node, steps=steps))
    source = root / "source"
    install_priority(source)
    for name in ("native_owned_cleanup.py", "paper_gpu_comparison_runtime.py"):
        shutil.copy2(SCRIPTS / name, source / name)
    runner = source / "run_rlinf_science_dynamic.py"
    training_runner = source / "rlinf-author/rlinf/runners/reasoning_runner.py"
    replace_once(
        training_runner,
        '                with self.timer("step"):\n',
        "                import time as science_step_clock\n"
        "                science_step_started = science_step_clock.time()\n"
        '                with self.timer("step"):\n',
    )
    replace_once(
        training_runner,
        '                        "step": self.global_steps, "at": science_time.time(),\n',
        '                        "step": self.global_steps, "at": science_time.time(),\n'
        '                        "started_at": science_step_started,\n',
    )
    content = runner.read_text()
    start = content.index("        ids = []\n", content.index("    finally:", content.index("def run_arm(")))
    end = content.index("        ray.shutdown()\n", start)
    runner.write_text(
        content[:start]
        + "        from native_owned_cleanup import cleanup_owned\n"
        + '        status["container_cleanup"] = cleanup_owned(settings["tag"])\n'
        + content[end:]
    )
    replace_once(
        runner,
        '        if status["status"] == "completed_workload" and final["idle"]:',
        '        if status["status"] == "completed_workload" and final["idle"]'
        ' and status["container_cleanup"]["complete"]:',
    )
    replace_once(
        runner,
        '        nodes = [n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]]',
        "        from native_owned_cleanup import restore_cleanup_signal\n"
        "        restore_cleanup_signal()\n"
        '        nodes = [n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]]',
    )
    replace_once(
        runner,
        '                status["heartbeat_at"] = time.time()\n',
        "                from paper_gpu_comparison_runtime import sample_container_limits\n"
        '                sample_container_limits(settings["tag"], arm)\n'
        '                status["heartbeat_at"] = time.time()\n',
    )
    priority = root / "rlinf_priority"
    shutil.copytree(root / "rlinf_dynamic", priority)
    config = yaml.safe_load((priority / "config.yaml").read_text())
    config["runner"].update(output_dir=str(priority), experiment_name="rlinf_priority")
    config["science"].update(output=str(priority), socket=config["science"]["socket"] + "-priority")
    (priority / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    settings = json.loads((priority / "tools.json").read_text())
    settings.update(
        output=str(priority / "episodes"), tag=settings["tag"] + "-priority", socket=config["science"]["socket"]
    )
    write(priority / "tools.json", settings)

    utils = source / "rlinf-author/rlinf/scheduler/dynamic_scheduler/utils.py"
    spec = importlib.util.spec_from_file_location("paper_gpu_author_utils", utils)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ARMS:
        path = root / name / "config.yaml"
        config = yaml.safe_load(path.read_text())
        config["data"]["rollout_batch_size"] = 48
        config["science"]["paper_priority"] = name == "rlinf_priority"
        config["rollout"]["vllm"]["enable_prefix_caching"] = True
        sizes = module.get_valid_dp_sizes(OmegaConf.create(config), 4, 1)
        if not {1, 3, 4} <= set(sizes):
            raise ValueError(f"Invalid native actor DP sizes: {sizes!r}.")
        path.write_text(yaml.safe_dump(config, sort_keys=False))
        settings_path = root / name / "tools.json"
        settings = json.loads(settings_path.read_text())
        if settings.get("backend") == "env":
            settings["pool_slots"] = 8
        write(settings_path, settings)

    dataset = root / "tasks.jsonl"
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    expanded = []
    for index in range(48 * steps):
        row = dict(rows[index % len(rows)])
        row["prompt"] = f"Science task {index}:" + row["prompt"].split(":", 1)[1]
        expanded.append(json.dumps(row))
    dataset.write_text("\n".join(expanded) + "\n")

    audit = source / "audit_science_common_backend.py"
    content = audit.read_text().replace('name == "rlinf_dynamic"', 'name in ("rlinf_dynamic", "rlinf_priority")')
    content = content.replace('name != "rlinf_dynamic"', 'name not in ("rlinf_dynamic", "rlinf_priority")')
    content = content.replace("versus full native RLinf", "versus the native RLinf public dynamic policy")
    audit.write_text(content)
    replace_once(
        audit,
        '        first_step = training["records"][0]["at"]\n',
        '        row["policy_step_sum_s"] = sum(r["at"] - r["started_at"] for r in training["records"])\n'
        '        row["entry_to_first_step_start_s"] = training["records"][0]["started_at"] - status["started_at"]\n'
        '        first_step = training["records"][0]["at"]\n',
    )
    protocol = json.loads((root / "protocol.json").read_text())
    protocol.update(
        arms=ARMS,
        labels=LABELS,
        groups_per_step=48,
        expected=dict(trajectories=96 * steps, commands=192 * steps, logical_model_requests=288 * steps),
        max_arm_s=3000 if steps == 2 else 6000,
        max_queue_s=(3000 if steps == 2 else 6000) * len(ARMS) + 300,
        tasks_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        source_manifest=manifest(source),
        formal_paper_comparison=False,
        policy_scope="Public RLinf request-count policy and DynaRL Algorithm 2 ablation; "
        "RLinf workflow-plan execution and DynaRL Algorithm 1 joint reallocation excluded.",
        repetitions=1,
        host_budget="Eight live tool containers, each capped at two CPUs and 8 GiB; "
        "16 CPU and 64 GiB total tool cap. Whole-job host memory is not hard-capped.",
        sampling="Identical model request limits and task amounts; actual output token counts are reported.",
    )
    conditions = protocol["comparison_conditions"]
    conditions["rlinf_priority"] = dict(conditions["rlinf_dynamic"], request_order="DynaRL Algorithm 2")
    for name in ARMS:
        conditions[name]["max_containers"] = 8
    conditions["common"]["prefix_cache"] = True
    conditions["interpretation"] = (
        "RLinf versus RLinf priority changes request scheduling only. Command versus Env full isolates sharing "
        "and borrowing. Episode versus Command includes holding and container reuse. "
        "All tool pools have the same total CPU/memory/container cap; no independently tuned partition search."
    )
    write(root / "protocol.json", protocol)
    write(root / "prepared.json", dict(arms=ARMS, complete=True, formal_paper_comparison=False))
    native = args.author_repo.parent
    quote = shlex.quote
    script = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh >/dev/null",
        f"export PSRL_WORKSPACE={quote(str(REPO))}",
        "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2"
        " OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2",
        f"export CPATH={quote(str(native / 'cpython311/Include'))}",
        f"export TRITON_CACHE_DIR={quote(str(native / 'triton-cache'))}",
        "export CUDA_HOME=/usr/local/cuda DOCKER_HOST=unix:///tmp/psrl-vision-docker-20261129/docker.sock",
        "export PSRL_RLINF_NODE_GPU_BUDGET=4",
        f"export RLINF_CODE_WORKING_DIR={quote(str(source / 'rlinf-author/rlinf'))}",
        "export PYTHONPATH="
        + quote(":".join(map(str, (source / "rlinf-author", source, native / "megatron", native / "reshard")))),
        "unset DOCKER_CONTEXT RAY_ADDRESS DYNA_RL_PRIORITY_TRACE",
        f"cd {quote(str(root))}",
        "exec "
        + shlex.join(
            [
                str(native / "native311/bin/python"),
                "-u",
                str(source / "run_rlinf_science_dynamic.py"),
                "--root",
                str(root),
                "--arms",
                *ARMS,
            ]
        ),
        "",
    ]
    (root / "launch.sh").write_text("\n".join(script))


def main(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    before = manifest(SCRIPTS)
    for steps in (2, 10):
        prepare_case(root / f"g48-{steps}", args, steps)
    manifests = [json.loads((root / f"g48-{steps}/protocol.json").read_text())["source_manifest"] for steps in (2, 10)]
    if manifests[0] != manifests[1] or before != manifest(SCRIPTS):
        raise ValueError("Source changed during paired preparation.")
    shutil.copy2(SCRIPTS / "run_paper_gpu_comparison.py", root / "supervisor.py")
    shutil.copy2(Path(__file__), root / "prepare-comparison.py")
    write(
        root / "plan.json",
        dict(
            arms=ARMS,
            labels=LABELS,
            steps=[2, 10],
            groups_per_step=48,
            node=args.node,
            author_commit=COMMIT,
            head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            attempts_per_arm=1,
            max_total_s=46200,
            max_short_arm_s=3000,
            max_long_arm_s=6000,
            stop="First failed arm, STOP marker, source drift, resource cap violation or deadline stops later arms.",
            formal_paper_comparison=False,
            framework_scripts=before,
            supervisor_sha256=hashlib.sha256((root / "supervisor.py").read_bytes()).hexdigest(),
        ),
    )
    print(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, required=True)
    parser.add_argument("--node", required=True)
    main(parser.parse_args())
