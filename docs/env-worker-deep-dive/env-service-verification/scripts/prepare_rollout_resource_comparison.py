"""Freeze a fixed training workflow and selectable rollout GPU ownership policies."""

import argparse
import hashlib
import json
import shlex
import shutil
from pathlib import Path

import yaml
from experiment_source import manifest
from prepare_paper_priority_training import install_priority
from prepare_rlinf_science_dynamic import COMMIT, REPO, SCRIPTS, write
from prepare_science_common_backend import main as prepare_common
from prepare_vision_fleet import replace_once
from rollout_resource_policies import RolloutResourcePolicy
from rollout_resource_topology import ResourceTopology

MODULES = (
    "check_science_token_contract.py",
    "rollout_resource_policies.py",
    "rollout_resource_topology.py",
    "rollout_service_metrics.py",
    "rollout_resource_service.py",
    "rollout_training_adapter.py",
    "rollout_training_gate.py",
    "rollout_engine_adapter.py",
    "rollout_local_rendezvous.py",
    "probe_rollout_resource_migration.py",
    "probe_rollout_tool_contract.py",
    "paper_dynarl_scheduler.py",
    "paper_rlinf_scheduler.py",
    "native_dynarl_policy.py",
    "native_owned_cleanup.py",
    "paper_gpu_comparison_runtime.py",
    "audit_rollout_resources.py",
)
COMPARISON_ARMS = ("episode_static", "command_static", "rlinf_fixed_workflow", "dynarl_rollout", "env_full")
POLICY_FILES = {
    "rollout_resource_policies.py",
    "paper_dynarl_scheduler.py",
    "paper_rlinf_scheduler.py",
    "native_dynarl_policy.py",
}


def fingerprints(files):
    """Separate measured backend costs from policy and postprocessing code versions."""

    def digest(selected):
        return hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()

    backend = {
        name: value
        for name, value in files.items()
        if name not in POLICY_FILES and name != "audit_rollout_resources.py"
    }
    policy = {name: value for name, value in files.items() if name in POLICY_FILES}
    return digest(backend), digest(policy)


def partition_dataset(root, calibration, benchmarks):
    """Keep calibration and held out examples disjoint for every selected task."""
    import numpy as np

    selections = {}
    for benchmark in benchmarks:
        folder = root / benchmark
        images = folder / "public/images.npz"
        if not images.exists():
            for split in ("public", "private"):
                path = folder / split / "rows.json"
                rows = json.loads(path.read_text())
                minimum = 4 if split == "public" else 2
                if len(rows) < minimum or len(rows) % 2:
                    raise ValueError("Language calibration needs nonempty disjoint train and score partitions.")
                start, end = (0, len(rows) // 2) if calibration else (len(rows) // 2, len(rows))
                path.write_text(json.dumps(rows[start:end]) + "\n")
                selections[f"{benchmark}/{split}"] = [start, end]
            continue
        with np.load(images, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        for key, labels in (
            ("train_x", images.parent / "train_labels.json"),
            ("test_x", images.parent.parent / "private/test_labels.json"),
        ):
            values = json.loads(labels.read_text())
            count = len(arrays[key])
            if count % 2 or count != len(values):
                raise ValueError("Independent calibration requires equal image and label partitions.")
            start, end = (0, count // 2) if calibration else (count // 2, count)
            arrays[key] = arrays[key][start:end]
            labels.write_text(json.dumps(values[start:end]) + "\n")
            selections[f"{images.parent.parent.name}/{key}"] = [start, end]
        np.savez_compressed(images, **arrays)
    if len(selections) != 2 * len(benchmarks) or not benchmarks:
        raise ValueError("Every Science task needs independent training and scoring samples.")
    return selections


def freeze_profile(path, root, fingerprint):
    """Bind decisions to completed calibration evidence and an immutable local copy."""
    content = path.read_bytes()
    profile = json.loads(content)
    for calibration in map(Path, profile["calibration_roots"]):
        protocol = json.loads((calibration / "protocol.json").read_text())
        receipt = json.loads((calibration / "resource-acceptance.json").read_text())
        if (
            protocol["stage"] != "calibration"
            or not receipt["accepted"]
            or json.loads((calibration / "queue.json").read_text())["status"] != "complete"
            or profile["calibration_task_hash"] != protocol["tasks_sha256"]
            or profile["calibration_source_manifest"] != protocol["source_manifest"]
            or fingerprints(protocol["source_manifest"])[0] != fingerprint
            or profile["runtime_fingerprint"] != fingerprint
        ):
            raise ValueError("Measured profiles require completed calibration on this backend.")
        if manifest(calibration / "source") != protocol["source_manifest"]:
            raise ValueError("Calibration source changed after its real GPU execution.")
    destination = root / "resource-profile.json"
    destination.write_bytes(content)
    return destination, hashlib.sha256(content).hexdigest()


def retain_round_source(calibration, source, root):
    """Keep later arms on the same measured round while recording concurrent worktree changes."""
    protocol = json.loads((calibration / "protocol.json").read_text())
    receipt = json.loads((calibration / "resource-acceptance.json").read_text())
    frozen = manifest(calibration / "source")
    if protocol["stage"] != "calibration" or not receipt["accepted"] or frozen != protocol["source_manifest"]:
        raise ValueError("Round reuse requires unchanged, accepted calibration source.")
    current = manifest(source)
    write(
        root / "round-source-audit.json",
        {
            "frozen_from": str(calibration),
            "purpose": "Continue the same calibrated comparison round",
            "current_preparation_manifest": current,
            "execution_manifest": frozen,
            "working_tree_drift": sorted(k for k in current.keys() | frozen.keys() if current.get(k) != frozen.get(k)),
        },
    )
    shutil.rmtree(source)
    shutil.copytree(
        calibration / "source", source, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    if manifest(source) != frozen:
        raise ValueError("Copied round source differs from the accepted calibration snapshot.")
    return calibration / protocol["arms"][0] / "config.yaml"


def workload_config(config):
    """Remove only output locations and stage controls from the calibration configuration contract."""
    result = json.loads(json.dumps(config))
    for key in ("max_steps", "output_dir", "experiment_name"):
        result["runner"].pop(key, None)
    result["data"].pop("train_data_paths", None)
    result.pop("science", None)
    return result


def install_backend(source):
    """Patch only the frozen backend entry points, keeping author scheduling sources unchanged."""
    executor = source / "rlinf-author/rlinf/hybrid_engines/vllm/vllm_0_8_5/executor.py"
    replace_once(
        executor,
        '        distributed_init_method = get_distributed_init_method(\n'
        '            "127.0.0.1", get_open_port()\n'
        '        )\n',
        '        from rollout_local_rendezvous import create_local_rendezvous\n'
        '        self._local_rendezvous_dir, distributed_init_method = create_local_rendezvous()\n',
    )
    entry = source / "rlinf-author/examples/reasoning/main_grpo.py"
    replace_once(
        entry,
        "    actor_worker_cls = get_actor_worker(cfg)\n",
        "    from rollout_training_adapter import actor_class\n    actor_worker_cls = actor_class()\n",
    )
    worker = source / "rlinf_science_rollout.py"
    replace_once(
        worker,
        "            from science_env_bridge import NativeEngineBridge\n",
        "            from rollout_engine_adapter import MeasuredEngineBridge as NativeEngineBridge\n",
    )
    install_priority(source)
    replace_once(
        worker,
        '                result = await rpc(self._cfg.science.socket, "generate", ids=ids, remaining=remaining)\n',
        "                from paper_request_context import ACTIVE_TRAJECTORY\n"
        "                current = ACTIVE_TRAJECTORY.get()\n"
        '                result = await rpc(self._cfg.science.socket, "generate", ids=ids, remaining=remaining,\n'
        '                                   session_id=current.task["id"], completed_tools=len(current.tools))\n',
    )
    native_worker = source / "rlinf-author/rlinf/workers/rollout/vllm/vllm_worker.py"
    replace_once(
        native_worker,
        '            engine_kwargs["scheduler_cls"] = "paper_vllm_priority.DynaRLScheduler"\n',
        "            import os\n"
        '            os.environ["DYNA_RL_PRIORITY_TRACE"] = str(self._cfg.science.output) + "/priority-trace"\n'
        '            engine_kwargs["scheduler_cls"] = "paper_vllm_priority.DynaRLScheduler"\n',
    )
    runner = source / "run_rlinf_science_dynamic.py"
    replace_once(
        runner,
        '    os.environ["PSRL_RLINF_NODE_GPU_BUDGET"] = "4"\n',
        '    os.environ["PSRL_RLINF_NODE_GPU_BUDGET"] = "8"\n',
    )
    replace_once(
        runner,
        "                           num_gpus=4, num_cpus=32, include_dashboard=False)",
        "                           num_gpus=8, num_cpus=32, include_dashboard=False)",
    )
    replace_once(
        runner, 'str(root / "source/science_env_service.py")', 'str(root / "source/rollout_resource_service.py")'
    )
    content = runner.read_text()
    if content.count("source/audit_science_common_backend.py") != 2:
        raise ValueError("The native runner must have one audit existence check and one invocation.")
    content = content.replace("source/audit_science_common_backend.py", "source/audit_rollout_resources.py")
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


def validate_native_config(config):
    """Refuse topology or workflow changes that the native training adapter cannot implement."""
    cluster = config["cluster"]
    if cluster["auto_scheduler"] or cluster["use_pre_process_policy"]:
        raise ValueError("Native dynamic training resizing must stay disabled in the fixed workflow comparison.")
    placement = cluster["component_placement"]
    if {key: str(placement[key]) for key in ("actor", "rollout", "inference")} != {
        "actor": "0",
        "rollout": "1-2,4-7",
        "inference": "3",
    }:
        raise ValueError(
            "This native adapter supports one trainer, six generator endpoints and one fixed forward GPU."
        )
    if config["runner"]["enable_dynamic_batch_size"]:
        raise ValueError("The comparison must preserve fixed batch boundaries.")
    if not all(config["actor"][key] for key in ("offload_weight", "offload_grad", "offload_optimizer")):
        raise ValueError("Training lending requires all native model state offload paths.")


def reward_worker_count(groups, limit=8):
    """Keep every reward worker quota aligned with complete rollout groups."""
    if type(groups) is not int or groups < 1 or type(limit) is not int or limit < 1:
        raise ValueError("Reward placement requires positive integer groups and worker limits.")
    return max(workers for workers in range(1, min(groups, limit) + 1) if groups % workers == 0)


def main(args):
    reward_workers = reward_worker_count(args.groups)
    if args.stage == "comparison" and args.steps not in (2, 10):
        raise ValueError("Formal comparisons require two or ten policy steps.")
    if args.stage == "comparison" and (args.profile is None or args.acceptance is None):
        raise ValueError("Formal comparison requires measured calibration and GPU integration acceptance.")
    if args.stage == "policy_acceptance" and (args.profile is None or args.steps != 2):
        raise ValueError(
            "Policy acceptance requires measured calibration and two bounded steps with a weight version transition."
        )
    if args.stage == "integration" and args.steps != 1:
        raise ValueError("The bounded integration probe uses one step.")
    prepare_common(args)
    root = args.output.resolve()
    source = root / "source"
    common_protocol = json.loads((root / "protocol.json").read_text())
    selections = partition_dataset(root / "datasets", args.stage == "calibration", common_protocol["benchmarks"])
    for name in MODULES:
        shutil.copy2(SCRIPTS / name, source / name)
    install_backend(source)
    round_config = None
    if getattr(args, "frozen_round", None) is not None:
        if args.stage not in ("policy_acceptance", "comparison"):
            raise ValueError("A new calibration or integration attempt must use the latest working tree.")
        round_config = retain_round_source(args.frozen_round, source, root)
    frozen_manifest = manifest(source)
    fingerprint, policy_fingerprint = fingerprints(frozen_manifest)
    profile_path, profile_hash = (None, None)
    if args.profile:
        profile_path, profile_hash = freeze_profile(args.profile, root, fingerprint)
    base = root / "command_static"
    if args.stage in ("comparison", "policy_acceptance"):
        arms = list(COMPARISON_ARMS)
        if args.stage == "comparison":
            acceptance = json.loads(args.acceptance.read_text())
            if (
                not acceptance["accepted"]
                or acceptance["runtime_fingerprint"] != fingerprint
                or acceptance["stage"] != "policy_acceptance"
                or acceptance.get("policy_fingerprint") != policy_fingerprint
                or acceptance.get("profile_sha256") != profile_hash
            ):
                raise ValueError("Both policies need real execution acceptance on this exact frozen runtime.")
        for name in ("rlinf_fixed_workflow", "dynarl_rollout"):
            policy = RolloutResourcePolicy(name, profile_path, groups=args.groups)
            if policy.profile["runtime_fingerprint"] != fingerprint:
                raise ValueError("Calibration must cover this exact frozen runtime.")
    elif args.stage == "integration":
        arms = ["integration"]
    else:
        selected = getattr(args, "calibration_indices", None)
        selected = list(range(len(ResourceTopology().calibration_allocations()))) if selected is None else selected
        arms = [f"calibration-{index}" for index in selected]
    dataset = root / "tasks.jsonl"
    rows = [json.loads(line) for line in dataset.read_text().splitlines()]
    expanded = []
    for index in range(args.groups * args.steps):
        row = dict(rows[index % len(rows)])
        row["prompt"] = f"{args.stage} Science task {index}:" + row["prompt"].split(":", 1)[1]
        expanded.append(json.dumps(row))
    dataset.write_text("\n".join(expanded) + "\n")
    task_hash = hashlib.sha256(
        json.dumps(
            {"requests": hashlib.sha256(dataset.read_bytes()).hexdigest(), "dataset": manifest(root / "datasets")},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    targets = ResourceTopology().calibration_allocations()
    conditions = {}
    for index, name in enumerate(arms):
        arm = root / name
        if not arm.exists():
            shutil.copytree(base, arm)
        config = yaml.safe_load((arm / "config.yaml").read_text())
        config["cluster"].update(auto_scheduler=False, use_pre_process_policy=False)
        config["cluster"]["component_placement"]["rollout"] = "1-2,4-7"
        config["cluster"]["component_placement"]["reward"] = (
            "all" if reward_workers == 8 else "0" if reward_workers == 1 else f"0-{reward_workers - 1}"
        )
        config["data"]["rollout_batch_size"] = args.groups
        config["rollout"]["vllm"]["enable_prefix_caching"] = True
        config["runner"].update(output_dir=str(arm), experiment_name=name)
        tag = "resource-" + hashlib.sha256(str(arm).encode()).hexdigest()[:12]
        socket = "/tmp/" + tag + ".sock"
        config["science"].update(
            output=str(arm),
            socket=socket,
            env_backend=True,
            node_ip=args.node,
            paper_priority=name == "dynarl_rollout",
        )
        validate_native_config(config)
        if round_config and workload_config(config) != workload_config(yaml.safe_load(round_config.read_text())):
            raise ValueError("Training configuration drifted from this round's calibrated workload.")
        (arm / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        settings = json.loads((arm / "tools.json").read_text())
        settings.update(
            output=str(arm),
            tag=tag,
            socket=socket,
            router_name=tag,
            backend="env",
            elastic=name not in ("episode_static", "command_static"),
            resource_policy=name if args.stage in ("comparison", "policy_acceptance") else "calibration",
            pool_slots=8,
            slots_per_gpu=1,
            groups=args.groups,
            policy_steps=args.steps,
            generation_devices=list(ResourceTopology().generation_devices),
            integration_probe=args.stage == "integration",
            runtime_fingerprint=fingerprint,
            test_task_hash=task_hash,
            reservation="episode" if name == "episode_static" else "command",
            warm_size=0,
            cpu_prepare=False,
            migration={"enabled": False},
        )
        if args.stage in ("integration", "calibration"):
            settings["calibration_allocation"] = (
                targets[-1] if args.stage == "integration" else targets[int(name.split("-")[-1])]
            )
        if profile_path:
            settings["resource_profile"] = str(profile_path)
        write(arm / "tools.json", settings)
        conditions[name] = {
            "resource_policy": settings["resource_policy"],
            "gpu_holding": settings["reservation"],
            "native_training_resize": False,
            "resident_sharing": name == "env_full",
            "training_offload": "common",
            "calibration_allocation": settings.get("calibration_allocation"),
            "container_reuse": name != "episode_static",
            "paper_priority": name == "dynarl_rollout",
            "request_affinity": name == "dynarl_rollout",
            "partial_request_migration": name == "dynarl_rollout",
        }
    protocol = json.loads((root / "protocol.json").read_text())
    protocol.update(
        arms=arms,
        stage=args.stage,
        groups_per_step=args.groups,
        runtime_fingerprint=fingerprint,
        policy_fingerprint=policy_fingerprint,
        profile_sha256=profile_hash,
        source_manifest=frozen_manifest,
        tasks_sha256=task_hash,
        dataset_selections=selections,
        reward_workers=reward_workers,
        dataset_manifest=manifest(root / "datasets"),
        workload_assets={
            "nlp_assets": str(args.nlp_assets.resolve()) if getattr(args, "nlp_assets", None) else None,
            "fineweb_source": str(args.fineweb_source.resolve()) if getattr(args, "fineweb_source", None) else None,
        },
        source_commit=COMMIT,
        generation_devices=list(ResourceTopology().generation_devices),
        feasible_allocations=ResourceTopology().allocations(True),
        max_arm_s=1200 if args.steps <= 2 else 6000,
        max_queue_s=(
            len(arms) * (1200 if args.steps <= 2 else 6000) + 300 + (650 if args.stage == "integration" else 0)
        ),
        expected={
            "trajectories": args.groups * 2 * args.steps,
            "commands": args.groups * 4 * args.steps,
            "logical_model_requests": args.groups * 6 * args.steps,
        },
        comparison_conditions=conditions,
        scope="Fixed workflow GPU ownership policy adaptation. Training rank and batch order fixed. "
        "Forward GPU 3 remains protected. Single training rank can lend only after offload. "
        "Six precreated generation endpoints, one to six active, and one to six environment devices. "
        "The entire feasible count space is available. Trainer and forward topology remain fixed. "
        "Eight containers, two CPUs and 8 GiB each. One command per GPU. "
        "Episode container lifecycle remains a separately disclosed difference.",
    )
    write(root / "protocol.json", protocol)
    write(
        root / "prepared.json",
        {"complete": True, "stage": args.stage, "arms": arms, "runtime_fingerprint": fingerprint},
    )
    native = args.author_repo.parent
    command = [
        str(native / "native311/bin/python"),
        "-u",
        str(source / "run_rlinf_science_dynamic.py"),
        "--root",
        str(root),
        "--arms",
        *arms,
    ]
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "test -x " + shlex.quote(str(native / "native311/bin/python")),
        "test -f " + shlex.quote(str(native / "cpython311/Include/Python.h")),
        "test -d " + shlex.quote(str(native / "megatron/megatron")),
        "test -d " + shlex.quote(str(native / "reshard")),
        "source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh >/dev/null",
        "export PSRL_WORKSPACE=" + shlex.quote(str(REPO)),
        "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 "
        "OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2",
        "export CPATH=" + shlex.quote(str(native / "cpython311/Include")),
        "export TRITON_CACHE_DIR=" + shlex.quote(str(native / "triton-cache")),
        "export CUDA_HOME=/usr/local/cuda DOCKER_HOST=unix:///tmp/psrl-vision-docker-20261129/docker.sock",
        "export RLINF_CODE_WORKING_DIR=" + shlex.quote(str(source / "rlinf-author/rlinf")),
        "export PYTHONPATH="
        + shlex.quote(":".join(map(str, [source / "rlinf-author", source, native / "megatron", native / "reshard"]))),
        "unset DOCKER_CONTEXT RAY_ADDRESS DYNA_RL_PRIORITY_TRACE",
        shlex.join([
            str(native / "native311/bin/python"), str(source / "check_science_token_contract.py"),
            "--model", yaml.safe_load((root / arms[0] / "config.yaml").read_text())["rollout"]["model"]["model_path"],
            "--output", str(root / "token-contract-preflight.json"),
        ]),
        "exec " + shlex.join(command),
        "",
    ]
    if args.stage == "integration":
        lines.insert(-2, shlex.join([
            str(json.loads((root / arms[0] / "tools.json").read_text())["python"]),
            str(source / "probe_rollout_tool_contract.py"),
            "--settings", str(root / arms[0] / "tools.json"),
            "--output", str(root / "tool-contract-probe"),
        ]))
    (root / "launch.sh").write_text("\n".join(lines))
    shutil.copy2(Path(__file__), root / "prepare-resources.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, default=Path("/tmp/psrl-native-baselines-20261204/rlinf"))
    parser.add_argument("--node", required=True)
    parser.add_argument(
        "--stage", choices=("integration", "calibration", "policy_acceptance", "comparison"), required=True
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--groups", type=int, default=16)
    parser.add_argument("--calibration-indices", nargs="+", type=int)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--frozen-round", type=Path)
    parser.add_argument("--workload", choices=("vision", "language", "heterogeneous"), default="vision")
    parser.add_argument("--nlp-assets", type=Path)
    parser.add_argument("--fineweb-source", type=Path)
    main(parser.parse_args())
