"""Freeze bounded partition, mechanism, or startup comparisons for one idle node."""

import argparse
import ast
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from expanded_partition_batch import EXTERNAL_PARTITION_POLICIES
from experiment_source import freeze_current, manifest
from partition_budget import validate_deadlines
from psrl.workers.gen.dynarl_policy import DynaRLPolicy

REPO = Path(__file__).resolve().parents[4]
BASE = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
REFERENCE = BASE / "results/vision-cap4-20261130"
PYTHON = "/apdcephfs_zwfy10/share_303541817/lhy/anaconda3/envs/psrl_smg_new/bin/python"
BASE_ARMS = ["episode_static", "command_static", "command_elastic"]
DYNA_POLICY = "dynarl_algorithm1"
NETWORK_PREFLIGHT = '''
# Check Harbor's auxiliary images before starting GPU model processes.
probe_image = "alpine:3.23.4@sha256:5b10f432ef3da1b8d4c7eb6c487f2f5a8f096bc91145e68878dd4a5019afde11"
sidecar_image = "harbor-prebuilt:harbor-docker-egress-control-sidecar--b1e6760734a9e6f6"
for auxiliary_image in (probe_image, sidecar_image):
    run(['docker', 'image', 'inspect', auxiliary_image], check=True)
probe_script = (
    "if [ ! -f /proc/config.gz ]; then exit 0; fi; "
    "zcat /proc/config.gz 2>/dev/null | grep -qE '^CONFIG_NFT_FIB_INET=[ym]'"
)
probe_name = 'psrl-network-preflight-' + str(os.getpid())
try:
    run(['docker', 'run', '--rm', '--name', probe_name, '--network', 'none',
         probe_image, 'sh', '-c', probe_script], check=True, timeout=30)
finally:
    run(['docker', 'rm', '-f', probe_name])
(root/'network-preflight.json').write_text(json.dumps({
    'at': time.time(), 'status': 'passed', 'probe_image': probe_image,
    'sidecar_image': sidecar_image, 'kernel_probe_exit': 0,
    'scope': 'Cached images and Harbor kernel probe; task network policy still enforced by Harbor.'
}, indent=2))
'''


def fix_runtime_startup(runtime):
    """Wait within a fixed budget for a newly spawned, owned Docker daemon."""
    replace_once(runtime, "    owner = {'pid':daemon.pid,", """    identity_deadline = time.monotonic() + 2
    expected_command = '\\0'.join(command) + '\\0'
    while True:
        spawned_identity = identity(daemon.pid)
        if spawned_identity and spawned_identity['cmd'] == expected_command:
            break
        assert daemon.poll() is None, 'Owned Docker daemon exited before identity capture.'
        if time.monotonic() >= identity_deadline:
            raise TimeoutError('Owned Docker identity was not ready within two seconds.')
        time.sleep(.02)
    owner = {'pid':daemon.pid,""")
    replace_once(runtime, """    for _ in range(30):
        if run(['docker','info'],timeout=5).returncode == 0:
            break
        assert daemon.poll() is None, 'Owned Docker daemon exited.'
        time.sleep(1)
    else:
        raise TimeoutError('Owned Docker daemon startup exceeded the budget.')
""", """    ready_deadline = time.monotonic() + 60
    while time.monotonic() < ready_deadline:
        assert daemon.poll() is None, 'Owned Docker daemon exited.'
        remaining = ready_deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Owned Docker daemon startup exceeded the 60 second budget.')
        try:
            if run(['docker','info'],timeout=min(5, remaining)).returncode == 0:
                break
        except subprocess.TimeoutExpired:
            pass
        time.sleep(min(1, max(0, ready_deadline-time.monotonic())))
    else:
        raise TimeoutError('Owned Docker daemon startup exceeded the 60 second budget.')
""")


def read(path):
    return json.loads(path.read_text())


def isolate_hydra_outputs(runner):
    """Keep runtime configuration snapshots outside the immutable source tree."""
    replace_once(
        runner,
        "        overrides = [\n",
        "        overrides = [\n            f\"hydra.run.dir={arm / 'hydra'}\",\n",
    )


def refresh_origin_validation(runner, current_runner):
    """Apply current provenance checks while retaining the historical workload protocol."""
    current = current_runner.read_text()
    function = next(node for node in ast.parse(current).body
                    if isinstance(node, ast.FunctionDef) and node.name == "module_origins_match")
    implementation = ast.get_source_segment(current, function)
    replace_once(runner, "def gpu_layout(", implementation + "\n\n\ndef gpu_layout(")
    replace_once(
        runner,
        "any(not Path(driver_imports[name]).is_relative_to(root) for name, root in expected.items())",
        "not module_origins_match(driver_imports, expected)",
    )
    replace_once(
        runner,
        'any(not Path(record["worker_imports"][name]).is_relative_to(root) for name, root in expected.items())',
        'not module_origins_match(record["worker_imports"], expected)',
    )


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def replace_once(path, old, new):
    code = path.read_text()
    if code.count(old) != 1:
        raise ValueError(f"Expected one replacement in {path!r} for {old!r}.")
    code = code.replace(old, new, 1)
    compile(code, str(path), "exec")
    path.write_text(code)


def prepare(args):
    runtime_site = args.local_python_site.resolve()
    for package in ("transformers", "huggingface_hub"):
        if not (runtime_site / package / "__init__.py").is_file():
            raise ValueError(f"Missing frozen runtime package {package!r} in {str(runtime_site)!r}.")
    dynarl = args.study == "dynarl-policy"
    policy_ablation = args.study == "partition-policy-ablation" or dynarl
    scaled_workload = args.study == "pressure" or policy_ablation
    if scaled_workload and args.groups not in (20, 40):
        raise ValueError("Scaled vision studies require 20 or 40 prompt groups per step.")
    if policy_ablation and tuple(args.steps) != (2, 10):
        raise ValueError("Partition policy ablations use the two and ten step protocols.")
    if args.rollout_replicas is not None and args.study != "pressure":
        raise ValueError("A fixed replica count is supported only for pressure comparisons.")
    if args.arm_order is not None and (
        args.study != "pressure" or sorted(args.arm_order) != sorted(BASE_ARMS)
    ):
        raise ValueError("Pressure arm order must contain each of the three policies once.")
    if dynarl != (args.dynarl_profile is not None):
        raise ValueError("Use a measured throughput profile with the DynaRL policy study.")
    if dynarl:
        policy = DynaRLPolicy({
            "dynarl_profile": args.dynarl_profile,
            "dynarl_low_utilization": 0.2,
            "dynarl_low_worker_fraction": 0.8,
            "min_replicas": 1,
        })
        policy.validate_pool(3, 3)
    root = args.output.resolve()
    expected = read(REFERENCE / "vision-2/command_static/source-manifest.json")
    if manifest(REFERENCE / "frozen") != expected:
        raise ValueError("Reference harness or dependencies changed.")
    root.mkdir(exist_ok=False)
    shutil.copy2(__file__, root / "prepare.py")
    frozen = root / "frozen"
    shutil.copytree(REFERENCE / "frozen", frozen, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    runtime_manifest = manifest(runtime_site)
    shutil.copytree(
        runtime_site, frozen / "dependencies", dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    copied_manifest = manifest(frozen / "dependencies")
    if any(copied_manifest.get(name) != digest for name, digest in runtime_manifest.items()):
        raise ValueError("Runtime dependencies changed while freezing the experiment.")
    save(root / "runtime-site-manifest.json", runtime_manifest)
    audit = freeze_current(REPO, frozen, root)
    vision = frozen / "examples/mlgym_bench/vision.py"
    replace_once(vision, "*, epochs=2, training_hook=None", "*, epochs=2, training_hook=None, learning_rate=3e-3")
    replace_once(vision, "lr=3e-3)", "lr=learning_rate)")
    replace_once(
        frozen / "psrl/workers/env_service/ledger.py", "                    self._load(item[1], demand, now),\n", ""
    )
    runner = frozen / "integrated_partition_training.py"
    refresh_origin_validation(runner, SCRIPTS / "integrated_partition_training.py")
    isolate_hydra_outputs(runner)
    replace_once(
        runner,
        'gpu_memory_mb=16384 if gpu in layout["dedicated_environment"] else 92160,',
        'gpu_memory_mb=args.dedicated_gpu_budget_mib if gpu in layout["dedicated_environment"] else 92160,',
    )
    replace_once(
        runner, "                max_containers=16,",
        '                max_containers=args.dedicated_cap if args.gpu_reservation == "episode" else 16,',
    )
    shutil.copy2(SCRIPTS / "resident_gpu_pressure.py", frozen / "resident_gpu_pressure.py")
    replace_once(runner, "    router = None\n    try:\n", "    router = None\n    pressures = []\n    try:\n")
    replace_once(runner, '            mark_startup("driver_launch_started")\n', '''            from resident_gpu_pressure import ResidentPressure
            pressure_gib = getattr(args, "resident_pressure_gib", 0)
            for gpu in layout["dedicated_environment"] if pressure_gib else []:
                pressure_dir = arm / f"pressure-{gpu}"
                pressure_dir.mkdir()
                pressure = ResidentPressure(gpu, pressure_gib, pressure_dir, args.arm_timeout)
                pressures.append(pressure)
                record.setdefault("resident_pressure", []).append(pressure.start())
            mark_startup("driver_launch_started")
''')
    replace_once(runner, "    finally:\n        for process in psutil.Process().children(recursive=True):\n", "    finally:\n        record['pressure_cleanup'] = [pressure.stop() for pressure in pressures]\n        for process in psutil.Process().children(recursive=True):\n")
    code = runner.read_text()
    old = code[code.index("def gpu_layout("):code.index("def prepare(")]
    replace_once(runner, old, '''def gpu_layout(rollout_replicas):
    if rollout_replicas not in (1, 2, 3):
        raise ValueError("Expected one to three inference replicas.")
    return {"training": [0, 1], "rollout": list(range(2, 2 + rollout_replicas)),
            "dedicated_environment": list(range(2 + rollout_replicas, 8))}


''')
    replace_once(runner, '"psrl.env_service.gpu_sharing.sync_overlap=True",',
                 '"psrl.env_service.gpu_sharing.sync_overlap=True",\n'
                 '                    f"psrl.env_service.gpu_sharing.resident_enabled={args.resident_enabled}",')
    if policy_ablation:
        override = 'f"psrl.env_service.elastic_partition.enable={args.elastic_partition}",'
        replace_once(
            runner,
            override,
            override + '\n                    f"++psrl.env_service.elastic_partition.decision_policy={args.partition_decision_policy}",',
        )
    if dynarl:
        shutil.copy2(args.dynarl_profile, frozen / "dynarl-profile.json")
        if hashlib.sha256((frozen / "dynarl-profile.json").read_bytes()).hexdigest() != policy.profile_sha256:
            raise ValueError("The DynaRL profile changed during preparation.")
        replace_once(
            runner,
            'f"++psrl.env_service.elastic_partition.decision_policy={args.partition_decision_policy}",',
            'f"++psrl.env_service.elastic_partition.decision_policy={args.partition_decision_policy}",\n'
            '                    f"psrl.env_service.elastic_partition.dynarl_profile={args.dynarl_profile}",',
        )
    frozen_hash = manifest(frozen)
    save(root / "frozen-source-diff.json", {
        name: {"reference": expected.get(name), "current": frozen_hash.get(name)}
        for name in sorted(expected.keys() | frozen_hash.keys()) if expected.get(name) != frozen_hash.get(name)
    })
    shutil.copytree(SCRIPTS, root / "runner", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(SCRIPTS / "guarded_partition_queue.py", root / "poll-guard.py")
    for name in ("poll-runtime.py", "poll-launch-pinned.sh", "startup-observer.py"):
        (root / name).write_text((REFERENCE / name).read_text().replace(str(REFERENCE), str(root)))
    runtime = root / "poll-runtime.py"
    fix_runtime_startup(runtime)
    runtime.write_text(runtime.read_text() + NETWORK_PREFLIGHT)
    if args.study == "mechanisms":
        cases = [(f"vision-{steps}", steps, 3, "overlap") for steps in args.steps]
        arms = BASE_ARMS + ["command_shared", "command_lending"]
    elif args.study == "calibration":
        cases = [(f"e{6-replicas}r{replicas}-{steps}", steps, replicas, "overlap")
                 for steps in args.steps for replicas in (3, 2, 1)]
        arms = BASE_ARMS
    elif args.study == "startup":
        cases = [(f"{variant}-{steps}", steps, 3, variant)
                 for steps in args.steps for variant in ("serial", "overlap")]
        arms = BASE_ARMS
        if not args.serial_source or not args.serial_source.is_file():
            raise ValueError("Startup comparison requires the recorded pre-change trainer source.")
        shutil.copy2(args.serial_source, root / "serial-ray-trainer.py")
    elif scaled_workload:
        replicas = args.rollout_replicas or 3
        cases = [(f"g{args.groups}-{steps}", steps, replicas, "overlap") for steps in args.steps]
        extra_policies = [DYNA_POLICY] if dynarl else list(EXTERNAL_PARTITION_POLICIES)
        arms = BASE_ARMS + extra_policies if policy_ablation else (
            args.arm_order or BASE_ARMS
        )
        if dynarl:
            arms = [DYNA_POLICY, *BASE_ARMS]
    else:
        cases = [("vision-2", 2, 3, "overlap")]
        arms = BASE_ARMS
    for name, steps, replicas, variant in cases:
        reference_steps = 10 if steps == 30 else steps
        source = REFERENCE / f"vision-{reference_steps}"
        case = root / name
        case.mkdir()
        shutil.copytree(source / "datasets", case / "datasets")
        shutil.copy2(source / "tasks.parquet", case / "tasks.parquet")
        shutil.copy2(root / "source-input-audit.json", case / "source-input-audit.json")
        layout = {"training": [0, 1], "rollout": list(range(2, 2 + replicas)),
                  "dedicated_environment": list(range(2 + replicas, 8))}
        protocol = read(source / "protocol.json")
        protocol["expected"] = {
            key: steps if key == "steps" else value * steps // reference_steps
            for key, value in protocol["expected"].items()
        }
        protocol["benchmark_trajectories"] = {
            key: value * steps // reference_steps
            for key, value in protocol["benchmark_trajectories"].items()
        }
        protocol["resident_pressure_gib_per_environment_gpu"] = args.resident_pressure_gib
        protocol["dedicated_gpu_budget_mib"] = args.dedicated_gpu_budget_mib
        for key in ("repeat_of", "retry_of", "purpose", "changes", "infrastructure_change", "optimization_files"):
            protocol.pop(key, None)
        protocol.update(source_commit=audit["commit"], reference=str(source), gpu_layout=layout,
                        arms=arms, study=args.study, parameter_service_startup=variant,
                        comparison="Same-node paired policies with fixed work, capacity, image, and code per case.",
                        label=f"{args.study} {name}",
                        historical_comparison_limit=(
                            "Compare policies within each case. "
                            "Startup serial differs only in recorded trainer source."
                        ))
        limits = protocol["limits"]
        for key, value in (
            ("arm_s", args.arm_timeout_s),
            ("episode_s", args.episode_timeout_s),
            ("gpu_wait_s", args.gpu_wait_timeout_s),
        ):
            if value is not None:
                limits[key] = value
        validate_deadlines(arm_s=limits["arm_s"], episode_s=limits["episode_s"], gpu_wait_s=limits["gpu_wait_s"])
        protocol["arm_budget_s"] = limits["arm_s"]
        for item, digest in protocol["data_sha256"].items():
            assert hashlib.sha256((case / "datasets" / item).read_bytes()).hexdigest() == digest
        assert hashlib.sha256((case / "tasks.parquet").read_bytes()).hexdigest() == protocol["tasks_sha256"]
        if scaled_workload:
            import pandas as pd

            factor = args.groups // protocol["groups_per_step"]
            tasks = pd.read_parquet(case / "tasks.parquet")
            required_rows = (steps + 1) * args.groups
            repeats = (required_rows + len(tasks) - 1) // len(tasks)
            tasks = pd.concat([tasks] * repeats, ignore_index=True).iloc[:required_rows].copy()
            tasks["extra_info"] = [
                {**entry, "task_name": f"{entry['benchmark']}-{index}"}
                for index, entry in enumerate(tasks["extra_info"])
            ]
            tasks.to_parquet(case / "tasks.parquet", index=False)
            protocol["reference_tasks_sha256"] = protocol["tasks_sha256"]
            protocol["tasks_sha256"] = hashlib.sha256((case / "tasks.parquet").read_bytes()).hexdigest()
            protocol["groups_per_step"] = args.groups
            protocol["expected"] = {key: value if key == "steps" else value * factor
                                    for key, value in protocol["expected"].items()}
            protocol["benchmark_trajectories"] = {
                key: value * factor for key, value in protocol["benchmark_trajectories"].items()
            }
            protocol["pressure_change"] = (
                "Increase actual prompt groups per step. Keep models, tasks, per-command work, "
                f"{6 - replicas} environment GPUs and {replicas} inference GPUs, "
                "memory budgets and limits identical across policies."
            )
        if policy_ablation:
            protocol["partition_decision_policies"] = {
                name: name if name in extra_policies else "full" for name in arms
            }
        if dynarl:
            protocol["dynarl_profile_sha256"] = policy.profile_sha256
            expected = protocol["expected"]
            if (
                expected["requests"] != expected["trajectories"] * policy.requests_per_trajectory
                or expected["commands"] != expected["trajectories"] * policy.commands_per_trajectory
            ):
                raise ValueError("DynaRL profile action counts differ from the workload.")
        save(case / "protocol.json", protocol)
        case_hash = None
        for arm_name in arms:
            ref_name = arm_name if arm_name in BASE_ARMS else "command_elastic"
            arm = case / arm_name
            arm.mkdir()
            shutil.copytree(frozen, arm / "source")
            if variant == "serial":
                shutil.copy2(root / "serial-ray-trainer.py", arm / "source/psrl/trainer/ppo/ray_trainer.py")
            shutil.copy2(case / "tasks.parquet", arm / "tasks.parquet")
            design = read(source / ref_name / "design.json")
            design["args"].update(steps=steps, resident_pressure_gib=args.resident_pressure_gib)
            design["args"]["dedicated_gpu_budget_mib"] = args.dedicated_gpu_budget_mib
            design["steps_per_arm"] = steps
            design["args"].update(output=str(arm), data=str(case / "datasets"), node_ip=args.node,
                                  rollout_replicas=replicas, repo=str(REPO),
                                  local_python_site=str(arm / "source/dependencies"),
                                  resident_enabled=arm_name != "command_lending",
                                  elastic_partition=arm_name in ("command_elastic", "command_lending"))
            design["args"].update(
                arm_timeout=limits["arm_s"],
                total_timeout=limits["arm_s"],
                episode_timeout_s=limits["episode_s"],
                gpu_wait_timeout_s=limits["gpu_wait_s"],
            )
            design.update(commit=audit["commit"], gpu_budget=layout, comparison=protocol["comparison"],
                          mechanism=arm_name, parameter_service_startup=variant, limits=limits)
            if scaled_workload:
                design["args"]["groups"] = args.groups
                design["training_episodes_per_arm"] = protocol["expected"]["trajectories"]
                design["benchmark_trajectories"] = protocol["benchmark_trajectories"]
                design["pressure_change"] = protocol["pressure_change"]
            if policy_ablation:
                design["args"].update(
                    partition_decision_policy=protocol["partition_decision_policies"][arm_name],
                    elastic_partition=arm_name == "command_elastic" or arm_name in extra_policies,
                )
            if dynarl:
                design["args"]["dynarl_profile"] = str(arm / "source/dynarl-profile.json")
                if arm_name == DYNA_POLICY:
                    design["args"]["dynarl_profile_sha256"] = policy.profile_sha256
            save(arm / "design.json", design)
            arm_hash = manifest(arm / "source")
            if case_hash is not None and arm_hash != case_hash:
                raise ValueError("Sources differ between policies in the same case.")
            case_hash = arm_hash
            save(arm / "source-manifest.json", arm_hash)
            print(f"Prepared {root.name}/{name}/{arm_name}.", flush=True)
        save(case / "source-diff.json", {key: {"common": frozen_hash.get(key), "case": case_hash.get(key)}
                                         for key in frozen_hash.keys() | case_hash.keys()
                                         if frozen_hash.get(key) != case_hash.get(key)})
    config = read(REFERENCE / "poll-config.json")
    query = ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"]
    if args.node != "28.49.198.250":
        query = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", args.node, *query]
    uuids = subprocess.check_output(query, text=True, timeout=15).split()
    assert len(uuids) == 8 and len(set(uuids)) == 8
    config.update(root=str(root), node=args.node, gpu_uuids=uuids, cases=[c[0] for c in cases],
                  wait_budget_s=7200, stable_idle_s=60,
                  initial_stable_idle_s=3600 if policy_ablation else 1800,
                  poll_s=60, total_budget_s=args.budget_s)
    for key in ("prepare_command", "cleanup_command"):
        config[key] = [part.replace(str(REFERENCE), str(root)) for part in config[key]]
    save(root / "poll-config.json", config)
    save(root / "plan.json", dict(node=args.node, study=args.study, cases=cases, arms=arms,
                                  total_budget_s=args.budget_s, wait_budget_s=7200, attempts_per_arm=1,
                                  commit=audit["commit"],
                                  stop_condition="Completion, first failure, external stop, or deadline."))
    print(f"Ready: {root}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--node", required=True)
    parser.add_argument("--local-python-site", required=True, type=Path)
    parser.add_argument(
        "--study",
        choices=("mechanisms", "calibration", "startup", "smoke", "pressure", "partition-policy-ablation",
                 "dynarl-policy"),
        required=True,
    )
    parser.add_argument("--groups", type=int, default=10)
    parser.add_argument("--dynarl-profile", type=Path)
    parser.add_argument("--rollout-replicas", type=int, choices=(1, 2, 3))
    parser.add_argument("--steps", type=int, nargs="+", choices=(2, 10, 30), default=(2, 10))
    parser.add_argument("--resident-pressure-gib", type=int, choices=(0, 80, 84), default=0)
    parser.add_argument("--dedicated-gpu-budget-mib", type=int, choices=(16384, 32768, 92160), required=True)
    parser.add_argument("--arm-order", nargs=3, choices=BASE_ARMS)
    parser.add_argument("--arm-timeout-s", type=int)
    parser.add_argument("--episode-timeout-s", type=int)
    parser.add_argument("--gpu-wait-timeout-s", type=int)
    parser.add_argument("--serial-source", type=Path)
    parser.add_argument("--budget-s", type=int, default=43200)
    prepare(parser.parse_args())
