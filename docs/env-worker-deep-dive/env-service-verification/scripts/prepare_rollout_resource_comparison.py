"""Freeze a fixed training workflow and selectable rollout GPU ownership policies."""

import argparse
import hashlib
import json
import shlex
import shutil
from pathlib import Path

import yaml
from experiment_source import manifest
from prepare_rlinf_science_dynamic import COMMIT, REPO, SCRIPTS, write
from prepare_science_common_backend import main as prepare_common
from prepare_vision_fleet import replace_once
from rollout_resource_policies import RolloutResourcePolicy, legal_allocations

MODULES = (
    "rollout_resource_policies.py",
    "rollout_resource_service.py",
    "rollout_training_adapter.py",
    "rollout_training_gate.py",
    "rollout_engine_adapter.py",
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


def partition_dataset(root, calibration):
    """Use disjoint real image examples for calibration and held out execution."""
    import numpy as np

    selections = {}
    for images in sorted(root.glob("*/public/images.npz")):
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
    if len(selections) != 4:
        raise ValueError("Both Science benchmarks need independent training and scoring samples.")
    return selections


def freeze_profile(path, root, fingerprint):
    """Bind decisions to completed calibration evidence and an immutable local copy."""
    content = path.read_bytes()
    profile = json.loads(content)
    calibration = Path(profile["calibration_root"])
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


def install_backend(source):
    """Patch only the frozen backend entry points, keeping author scheduling sources unchanged."""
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
    runner = source / "run_rlinf_science_dynamic.py"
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
        "rollout": "1-2",
        "inference": "3",
    }:
        raise ValueError("This native adapter supports one trainer, two generators and one fixed forward GPU.")
    if config["runner"]["enable_dynamic_batch_size"]:
        raise ValueError("The comparison must preserve fixed batch boundaries.")
    if not all(config["actor"][key] for key in ("offload_weight", "offload_grad", "offload_optimizer")):
        raise ValueError("Training lending requires all native model state offload paths.")


def main(args):
    if args.stage == "comparison" and args.steps not in (2, 10):
        raise ValueError("Formal comparisons require two or ten policy steps.")
    if args.stage == "comparison" and (args.profile is None or args.acceptance is None):
        raise ValueError("Formal comparison requires measured calibration and GPU integration acceptance.")
    if args.stage == "policy_acceptance" and (args.profile is None or args.steps != 1):
        raise ValueError("Policy acceptance requires measured calibration and exactly one bounded step.")
    if args.stage == "integration" and args.steps != 1:
        raise ValueError("The bounded integration probe uses one step.")
    prepare_common(args)
    root = args.output.resolve()
    source = root / "source"
    selections = partition_dataset(root / "datasets", args.stage == "calibration")
    for name in MODULES:
        shutil.copy2(SCRIPTS / name, source / name)
    install_backend(source)
    frozen_manifest = manifest(source)
    fingerprint, policy_fingerprint = fingerprints(frozen_manifest)
    profile_path, profile_hash = (None, None)
    if args.profile:
        profile_path, profile_hash = freeze_profile(args.profile, root, fingerprint)
    base = root / "command_static"
    if args.stage in ("comparison", "policy_acceptance"):
        arms = list(COMPARISON_ARMS) if args.stage == "comparison" else ["rlinf_fixed_workflow", "dynarl_rollout"]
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
        arms = [f"calibration-{index}" for index in range(4)]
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
    targets = legal_allocations(True)
    conditions = {}
    for index, name in enumerate(arms):
        arm = root / name
        if not arm.exists():
            shutil.copytree(base, arm)
        config = yaml.safe_load((arm / "config.yaml").read_text())
        config["cluster"].update(auto_scheduler=False, use_pre_process_policy=False)
        config["data"]["rollout_batch_size"] = args.groups
        config["rollout"]["vllm"]["enable_prefix_caching"] = True
        config["runner"].update(output_dir=str(arm), experiment_name=name)
        tag = "resource-" + hashlib.sha256(str(arm).encode()).hexdigest()[:12]
        socket = "/tmp/" + tag + ".sock"
        config["science"].update(output=str(arm), socket=socket, env_backend=True, node_ip=args.node)
        validate_native_config(config)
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
            runtime_fingerprint=fingerprint,
            test_task_hash=task_hash,
            reservation="episode" if name == "episode_static" else "command",
            warm_size=0,
            cpu_prepare=False,
            migration={"enabled": False},
        )
        if args.stage in ("integration", "calibration"):
            settings["calibration_allocation"] = targets[-1] if args.stage == "integration" else targets[index]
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
        dataset_manifest=manifest(root / "datasets"),
        source_commit=COMMIT,
        max_arm_s=1200 if args.steps <= 2 else 6000,
        max_queue_s=len(arms) * (1200 if args.steps <= 2 else 6000) + 300,
        expected={
            "trajectories": args.groups * 2 * args.steps,
            "commands": args.groups * 4 * args.steps,
            "logical_model_requests": args.groups * 6 * args.steps,
        },
        comparison_conditions=conditions,
        scope="Fixed workflow GPU ownership policy adaptation. Training rank and batch order fixed. "
        "Forward GPU 3 remains protected. Single training rank can lend only after offload. "
        "At most two precreated generation replicas. No training or generation scale-out. "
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
        "exec " + shlex.join(command),
        "",
    ]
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
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--acceptance", type=Path)
    main(parser.parse_args())
