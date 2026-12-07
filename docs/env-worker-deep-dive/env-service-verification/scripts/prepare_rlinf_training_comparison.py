"""Prepare a four arm Science workload including an independent RLinf tool pool."""

import argparse
import hashlib
import io
import shutil
import subprocess
import tarfile
import textwrap
from pathlib import Path
from types import SimpleNamespace

from prepare_vision_fleet import SCRIPTS, manifest, prepare, read, replace_once, save

AUTHOR_COMMIT = "0488c53be432f76233f83d6429bd4bd65a732138"
BASELINE = "rlinf_native_tools"
TOOL_FILES = (
    "rlinf_vision_pool.py",
    "rlinf_science_tool_worker.py",
    "compare_rlinf_science_tools.py",
    "native_science_container.py",
)


def adapt_source(source, *, aligned=False):
    for name in TOOL_FILES:
        shutil.copy2(SCRIPTS / name, source / name)

    worker = source / "partition_worker.py"
    if '"--checkpoint"' not in worker.read_text():
        replace_once(
            worker,
            "    args = parser.parse_args()",
            """    parser.add_argument("--checkpoint", type=Path, default=Path("/artifact/model.pt"))
    args = parser.parse_args()""",
        )
        replace_once(worker, '        Path("/artifact/model.pt"),', "        args.checkpoint,")

    agent = source / "integrated_partition_agent.py"
    replace_once(
        agent,
        "from psrl.workers.env_service.types import EnvDemand",
        "from psrl.workers.env_service.types import EnvDemand\nfrom rlinf_vision_pool import run_tool",
    )
    replace_once(
        agent,
        """        self.client = EnvServiceClient.from_config(
            OmegaConf.to_container(context.config.psrl.env_service, resolve=True)
        )
        self.settings = json.loads(Path(os.environ["PARTITION_SETTINGS"]).read_text())""",
        """        self.settings = json.loads(Path(os.environ["PARTITION_SETTINGS"]).read_text())
        self.client = None
        if not self.settings.get("rlinf_socket"):
            self.client = EnvServiceClient.from_config(
                OmegaConf.to_container(context.config.psrl.env_service, resolve=True)
            )""",
    )
    code = agent.read_text()
    begin = code.index("            handle = await self.client.acquire")
    end = code.index("            async def command(mode):", begin)
    setup = code[begin:end].rstrip()
    replace_once(
        agent,
        code[begin:end],
        "            if self.client is not None:\n" + textwrap.indent(setup, "    ") + "\n"
        '            else:\n                record["gpu_reservation"] = "command"\n\n',
    )
    replace_once(
        agent,
        "            async def command(mode):\n                started = time.time()\n",
        """            async def command(mode):
                started = time.time()
                if socket := settings.get("rlinf_socket"):
                    reply = await run_tool(
                        socket, settings["gpu_wait_timeout_s"] + 295,
                        task_id=folder.name, mode=mode, submitted_at=started,
                        benchmark=request["extra_info"]["benchmark"],
                        epochs=int(request["extra_info"]["updates"]), learning_rate=learning_rate,
                    )
                    record["commands"].append({
                        "mode": mode, "started_at": started, "finished_at": time.time(), **reply,
                    })
                    save()
                    return reply["result"]
""",
    )

    runner = source / "integrated_partition_training.py"
    replace_once(runner, "    pressures = []\n    try:\n", "    pressures = []\n    tool_pool = None\n    try:\n")
    replace_once(
        runner,
        '        save(arm / "settings.json", settings)\n',
        """        native_tool_pool = getattr(args, "rlinf_native_tools", False)
        if native_tool_pool:
            from rlinf_vision_pool import ToolPoolProcess

            socket_path = f"/tmp/{tag}-rlinf.sock"
            settings["rlinf_socket"] = socket_path
            episodes_dir = arm / "episodes"
            episodes_dir.mkdir()
            tool_settings = dict(
                settings, output=str(episodes_dir), tag=f"{tag}-rlinf", socket=socket_path,
                node_ip=args.node_ip, python=sys.executable, author_commit=args.rlinf_author_commit,
                gpus=gpu_layout(args.rollout_replicas)["dedicated_environment"],
                slots_per_gpu=args.dedicated_cap, benchmarks=args.rlinf_benchmarks,
                wait_timeout_s=args.gpu_wait_timeout_s, command_timeout_s=285,
            )
            tool_pool = ToolPoolProcess(tool_settings, arm, address)
            mark_startup("rlinf_tool_pool_started")
            tool_pool.launch()
        save(arm / "settings.json", settings)
""",
    )
    replace_once(
        runner,
        '            "psrl.env_service.enable=True",\n',
        '            f"psrl.env_service.enable={not native_tool_pool}",\n',
    )
    replace_once(
        runner,
        '"psrl.env_service.units=" + yaml.safe_dump(units,',
        '"psrl.env_service.units=" + yaml.safe_dump([] if native_tool_pool else units,',
    )
    replace_once(
        runner,
        "            while child.poll() is None:\n",
        """            while child.poll() is None:
                if tool_pool is not None:
                    workers = tool_pool.ready_workers()
                    if workers is not None and "rlinf_tool_workers" not in record:
                        record["rlinf_tool_workers"] = workers
                        mark_startup("rlinf_tool_pool_ready")
""",
    )
    replace_once(
        runner,
        "        if router:\n            try:\n                ray.get(router.shutdown_nodes.remote()",
        """        if tool_pool is not None:
            try:
                record["rlinf_tool_cleanup"] = tool_pool.stop()
            except Exception as exc:
                record["rlinf_tool_cleanup_error"] = repr(exc)
        if router:
            try:
                ray.get(router.shutdown_nodes.remote()""",
    )
    if aligned:
        replace_once(
            agent,
            "from rlinf_vision_pool import run_tool",
            "from rlinf_vision_pool import run_tool\n"
            "from native_science_container import create_environment, identify_container",
        )
        replace_once(
            agent,
            "            if self.client is not None:\n",
            '            record["container_prepare_started_at"] = time.time()\n'
            "            if self.client is not None:\n",
        )
        replace_once(
            agent,
            """            else:
                record["gpu_reservation"] = "command"
""",
            """            else:
                record["gpu_reservation"] = "command"
                environment = create_environment(settings, folder, artifact)
                await environment.start(force_build=False)
                await identify_container(settings, folder)
            record["container_ready_at"] = time.time()
            record["container_lifecycle"] = "trajectory"
            save()
""",
        )
        replace_once(
            agent,
            """                if environment:
                    await environment.stop(delete=True)""",
            """                if environment:
                    record["container_stop_started_at"] = time.time()
                    await environment.stop(delete=True)
                    record["container_removed_at"] = time.time()""",
        )
        replace_once(
            runner,
            '            settings["rlinf_socket"] = socket_path',
            """            settings["rlinf_socket"] = socket_path
            settings["native_gpu_indices"] = gpu_layout(args.rollout_replicas)["dedicated_environment"]""",
        )
        replace_once(
            runner,
            "                slots_per_gpu=args.dedicated_cap, benchmarks=args.rlinf_benchmarks,",
            """                slots_per_gpu=args.dedicated_cap, benchmarks=args.rlinf_benchmarks,
                container_lifecycle="trajectory", trajectory_tag=tag,""",
        )
        replace_once(
            runner,
            'f"psrl.env_service.elastic_partition.enable={args.elastic_partition}",',
            """f"psrl.env_service.elastic_partition.enable={args.elastic_partition}",
                    f"++psrl.env_service.elastic_partition.decision_policy={args.partition_decision_policy}",""",
        )


def adapt_audits(runner, *, aligned=False):
    batch = runner / "expanded_partition_batch.py"
    replace_once(
        batch,
        '    "command_static": ("fixed", "command"),',
        '    "command_static": ("fixed", "command"),\n    "rlinf_native_tools": ("fixed", "command"),',
    )
    if aligned:
        replace_once(
            batch,
            '    "command_elastic": ("resident", "command"),',
            '    "command_elastic": ("resident", "command"),\n    "history_peak": ("resident", "command"),',
        )
    replace_once(
        batch,
        "        supervisor.update(\n            work=work,",
        """        if settings.get("rlinf_native_tools"):
            config = yaml.safe_load((out / mode / "hydra/.hydra/config.yaml").read_text())
            env_config = config["psrl"]["env_service"]
            assignments = json.loads((out / mode / "rlinf-tool-workers.json").read_text())
            placement_counts = Counter(item["index"] for item in assignments["assignments"])
            expected_counts = {gpu: settings["dedicated_cap"] for gpu in design["gpu_budget"]["dedicated_environment"]}
            launch = json.loads((out / mode / "status.json").read_text())
            policy_verified = (
                not env_config["enable"] and not env_config["units"]
                and placement_counts == expected_counts
                and assignments["author_commit"] == settings["rlinf_author_commit"]
                and Path(assignments["author_source"]).is_relative_to(source / "rlinf-author")
                and all(item["admission"].get("allocator") == "rlinf_static_tools"
                        for row in records for item in row["commands"])
                and "rlinf_tool_cleanup" in launch and not launch.get("rlinf_tool_cleanup_error")
            )
            supervisor["rlinf_tool_path_verified"] = policy_verified
        supervisor.update(
            work=work,""",
    )
    if aligned:
        replace_once(
            batch,
            "        supervisor.update(\n            work=work,",
            """        lifecycle_verified = len(records) == expected["trajectories"] and all(
            row.get("container_lifecycle") == "trajectory"
            and len(row["queries"]) == 3 and len(row["commands"]) == 2
            and row["queries"][0]["finished_at"] <= row["container_prepare_started_at"]
            <= row["container_ready_at"] <= row["commands"][0]["started_at"]
            and row["queries"][-1]["finished_at"] <= row["container_stop_started_at"]
            <= row["container_removed_at"] <= row["finished_at"]
            for row in records
        )
        supervisor["container_lifecycle_verified"] = lifecycle_verified
        policy_verified = policy_verified and lifecycle_verified
        supervisor.update(
            work=work,""",
        )
    replace_once(
        batch,
        'for baseline in ("episode_static", "command_static", *EXTERNAL_PARTITION_POLICIES):',
        'for baseline in ("episode_static", "command_static", "rlinf_native_tools", *EXTERNAL_PARTITION_POLICIES):',
    )
    followup = runner / "partition_followup.py"
    replace_once(
        followup,
        '        if (container["Config"].get("Labels") or {}).get("com.docker.compose.project") in projects:\n',
        """        labels = container["Config"].get("Labels") or {}
        native_pool = labels.get("external.rlinf.study", "").startswith("integrated-") and any(
            Path(mount.get("Source", "/")) == (output / "fixed/episodes")
            for mount in container.get("Mounts", [])
        )
        if labels.get("com.docker.compose.project") in projects or native_pool:
""",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--node", required=True)
    parser.add_argument("--local-python-site", required=True, type=Path)
    parser.add_argument("--rlinf-repo", required=True, type=Path)
    parser.add_argument("--aligned-lifecycle", action="store_true")
    parser.add_argument("--steps", nargs="+", type=int, choices=(2, 10), default=[2, 10])
    args = parser.parse_args()
    root = args.output.resolve()
    args.rlinf_repo = args.rlinf_repo.resolve()
    upstream = subprocess.check_output(
        ["git", "-C", str(args.rlinf_repo), "archive", AUTHOR_COMMIT, "rlinf", "LICENSE"],
    )
    prepare(
        SimpleNamespace(
            output=root,
            node=args.node,
            local_python_site=args.local_python_site,
            study="pressure",
            groups=20,
            rollout_replicas=3,
            steps=tuple(args.steps),
            resident_pressure_gib=0,
            dedicated_gpu_budget_mib=92160,
            arm_order=None,
            arm_timeout_s=None,
            episode_timeout_s=None,
            gpu_wait_timeout_s=None,
            serial_source=None,
            budget_s=28800,
        )
    )
    frozen = root / "frozen"
    # Archive from the pinned commit to exclude local DynaRL startup changes.
    with tarfile.open(fileobj=io.BytesIO(upstream)) as archive:
        archive.extractall(frozen / "rlinf-author", filter="data")
    adapt_source(frozen, aligned=args.aligned_lifecycle)
    adapt_audits(root / "runner", aligned=args.aligned_lifecycle)
    changed = TOOL_FILES + ("integrated_partition_agent.py", "integrated_partition_training.py", "partition_worker.py")
    updated_hashes = {name: hashlib.sha256((frozen / name).read_bytes()).hexdigest() for name in changed}
    author_hashes = {f"rlinf-author/{name}": digest for name, digest in manifest(frozen / "rlinf-author").items()}
    plan = read(root / "plan.json")
    arms = [BASELINE, "command_static", "command_elastic", "episode_static"]
    if args.aligned_lifecycle:
        arms.insert(3, "history_peak")
    plan.update(study="rlinf-native-science-training", arms=arms, rlinf_author_commit=AUTHOR_COMMIT)
    plan["container_lifecycle"] = "trajectory" if args.aligned_lifecycle else "native_warm_pool"
    for case, *_ in plan["cases"]:
        case_dir = root / case
        protocol = read(case_dir / "protocol.json")
        protocol.update(
            arms=arms if protocol["expected"]["steps"] == 2 else list(reversed(arms)),
            rlinf_author_commit=AUTHOR_COMMIT,
        )
        save(case_dir / "protocol.json", protocol)
        reference = case_dir / "command_static"
        fourth = case_dir / BASELINE
        shutil.copytree(reference, fourth)
        design = read(fourth / "design.json")
        design["args"].update(
            output=str(fourth),
            local_python_site=str(fourth / "source/dependencies"),
            rlinf_native_tools=True,
            rlinf_author_commit=AUTHOR_COMMIT,
            rlinf_benchmarks=protocol["benchmarks"],
            resident_enabled=False,
        )
        design.update(mechanism=BASELINE)
        save(fourth / "design.json", design)
        if args.aligned_lifecycle:
            peak = case_dir / "history_peak"
            shutil.copytree(case_dir / "command_elastic", peak)
            design = read(peak / "design.json")
            design["args"].update(output=str(peak), local_python_site=str(peak / "source/dependencies"))
            design["mechanism"] = "history_peak"
            save(peak / "design.json", design)
        for name in arms:
            destination = case_dir / name
            if args.aligned_lifecycle:
                design = read(destination / "design.json")
                design["args"]["partition_decision_policy"] = "history_peak" if name == "history_peak" else "full"
                save(destination / "design.json", design)
            source = destination / "source"
            for filename in changed:
                shutil.copy2(frozen / filename, source / filename)
            shutil.copytree(frozen / "rlinf-author", source / "rlinf-author")
            source_manifest = destination / "source-manifest.json"
            save(source_manifest, read(source_manifest) | updated_hashes | author_hashes)
    save(root / "plan.json", plan)


if __name__ == "__main__":
    main()
