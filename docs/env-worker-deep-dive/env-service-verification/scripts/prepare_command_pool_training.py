"""Freeze a real PSRL comparison of managed command-level container reuse."""

import argparse
import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace

from prepare_vision_fleet import SCRIPTS, manifest, prepare, read, replace_once, save


def adapt(source):
    for name in ("science_command_service.py", "compare_science_environment_pool.py"):
        shutil.copy2(SCRIPTS / name, source / name)
    worker = source / "partition_worker.py"
    replace_once(
        worker,
        "    args = parser.parse_args()",
        '    parser.add_argument("--checkpoint", type=Path, default=Path("/artifact/model.pt"))\n'
        "    args = parser.parse_args()",
    )
    replace_once(worker, '        Path("/artifact/model.pt"),', "        args.checkpoint,")
    agent = source / "integrated_partition_agent.py"
    replace_once(agent, "import yaml\n", "import yaml\nimport ray\n")
    replace_once(
        agent,
        "from psrl.workers.env_service.types import EnvDemand",
        "from psrl.workers.env_service.types import EnvDemand\n"
        "from compare_science_environment_pool import check_artifact, seal_or_check_artifact",
    )
    code = agent.read_text()
    begin = code.index("            handle = await self.client.acquire")
    end = code.index("            async def command(mode):", begin)
    setup = code[begin:end]
    import textwrap

    code = (
        code[:begin]
        + (
            '            if not settings.get("command_pool_actor"):\n'
            + textwrap.indent(setup, "    ")
            + '            else:\n                record["gpu_reservation"] = "command"\n\n'
        )
        + code[end:]
    )
    agent.write_text(code)
    replace_once(
        agent,
        "            async def command(mode):\n                started = time.time()\n",
        """            task = {"id": folder.name, "benchmark": request["extra_info"]["benchmark"],
                    "epochs": int(request["extra_info"]["updates"]), "learning_rate": learning_rate}
            async def command(mode):
                started = time.time()
                if actor_name := settings.get("command_pool_actor"):
                    pool = ray.get_actor(actor_name, namespace=settings["command_pool_namespace"])
                    reply = await pool.run.remote(task, mode)
                    record["commands"].append({"mode": mode, "started_at": started,
                                               "finished_at": time.time(), **reply})
                    save()
                    return reply["result"]
                if mode == "verify":
                    check_artifact(folder, task, settings)
""",
    )
    replace_once(
        agent,
        '                record["commands"].append(\n',
        "                seal_or_check_artifact(folder, task, settings, mode)\n"
        '                record["commands"].append(\n',
    )
    runner = source / "integrated_partition_training.py"
    replace_once(runner, "    pressures = []\n", "    pressures = []\n    command_pool = None\n")
    replace_once(
        runner,
        '        save(arm / "settings.json", settings)\n',
        """        settings["protocol_digest"] = args.tool_protocol_digest
        if getattr(args, "command_container_pool", False):
            settings["command_pool_actor"] = tag + "-command-pool"
            settings["command_pool_namespace"] = ray.get_runtime_context().namespace
        save(arm / "settings.json", settings)
""",
    )
    replace_once(
        runner,
        "        overrides = [\n",
        """        if getattr(args, "command_container_pool", False):
            from science_command_service import ScienceCommandService
            service_settings = dict(settings, python=sys.executable, node_ip=args.node_ip,
                                    pool_slots=sum(unit["max_containers"] for unit in units))
            command_pool = ray.remote(num_cpus=1, max_concurrency=128)(ScienceCommandService).options(
                name=settings["command_pool_actor"],
                runtime_env={"env_vars": {"PYTHONPATH": env["PYTHONPATH"], "DOCKER_HOST": os.environ["DOCKER_HOST"]}}
            ).remote(service_settings)
        overrides = [
""",
    )
    replace_once(
        runner,
        '            f"++ray_kwargs.ray_init.address={address}",',
        '            f"++ray_kwargs.ray_init.address={address}",\n'
        '            f"++ray_kwargs.ray_init.namespace={tag}",',
    )
    # Equal host slot capacity makes lifecycle reuse measurable at fixed resources.
    replace_once(
        runner,
        'max_containers=args.dedicated_cap if args.gpu_reservation == "episode" else 16,',
        "max_containers=args.dedicated_cap,",
    )
    replace_once(
        runner,
        "        if router:\n            try:\n                ray.get(router.shutdown_nodes.remote()",
        """        if command_pool is not None:
            try:
                record["command_pool_cleanup"] = ray.get(command_pool.close.remote(), timeout=90)
            except Exception as exc:
                record["command_pool_cleanup_error"] = repr(exc)
        if router:
            try:
                ray.get(router.shutdown_nodes.remote()""",
    )
    for path in (agent, runner):
        compile(path.read_text(), str(path), "exec")


def main(args):
    prepare(
        SimpleNamespace(
            output=args.output,
            node=args.node,
            local_python_site=args.local_python_site,
            study="pressure",
            groups=20,
            rollout_replicas=3,
            steps=(2,),
            resident_pressure_gib=0,
            dedicated_gpu_budget_mib=92160,
            arm_order=None,
            arm_timeout_s=2700,
            episode_timeout_s=1800,
            gpu_wait_timeout_s=1200,
            serial_source=None,
            budget_s=14400,
        )
    )
    root = args.output.resolve()
    adapt(root / "frozen")
    case = root / "g20-2"
    target = case / "command_elastic_pool"
    shutil.copytree(case / "command_elastic", target)
    arms = ["command_elastic_pool", "command_elastic", "command_static", "episode_static"]
    protocol = read(case / "protocol.json")
    protocol.update(
        arms=arms,
        study="real-psrl-command-container-pool",
        container_slots_per_unit=4,
        simulated_model_wait_s=0,
        purpose="Real model actions and policy updates with the same GPU and host limits.",
    )
    digest = hashlib.sha256(
        (case / "tasks.parquet").read_bytes()
        + (root / "frozen/partition_worker.py").read_bytes()
        + (root / "frozen/examples/mlgym_bench/vision.py").read_bytes()
        + str(sorted(protocol["data_sha256"].items())).encode()
    ).hexdigest()
    for name in arms:
        arm = case / name
        design = read(arm / "design.json")
        design["args"].update(
            output=str(arm),
            local_python_site=str(arm / "source/dependencies"),
            command_container_pool=name.endswith("_pool"),
            tool_protocol_digest=digest,
        )
        design["mechanism"] = name
        save(arm / "design.json", design)
        for filename in (
            "science_command_service.py",
            "compare_science_environment_pool.py",
            "integrated_partition_agent.py",
            "integrated_partition_training.py",
            "partition_worker.py",
        ):
            shutil.copy2(root / "frozen" / filename, arm / "source" / filename)
        save(arm / "source-manifest.json", manifest(arm / "source"))
    save(case / "protocol.json", protocol)
    batch = root / "runner/expanded_partition_batch.py"
    replace_once(
        batch,
        '    "command_elastic": ("resident", "command"),',
        '    "command_elastic": ("resident", "command"),\n    "command_elastic_pool": ("resident", "command"),',
    )
    config = read(root / "poll-config.json")
    config.update(initial_stable_idle_s=0, stable_idle_s=0, wait_budget_s=600)
    save(root / "poll-config.json", config)
    plan = read(root / "plan.json")
    plan.update(
        arms=arms,
        study=protocol["study"],
        host_capacity="Four containers per unit in all groups.",
        next_gate="Inspect real two-step result before scheduling the ten-step extension.",
    )
    save(root / "plan.json", plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--local-python-site", type=Path, required=True)
    main(parser.parse_args())
