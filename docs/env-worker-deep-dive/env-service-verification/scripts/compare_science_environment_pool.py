"""Measure real Science tools with fresh Env containers, pooled Env and RLinf tools."""

import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def read_result(stdout):
    for line in stdout.splitlines():
        if line.startswith("PARTITION_RESULT="):
            result = json.loads(line.removeprefix("PARTITION_RESULT="))
            if result["cuda"] != 1 or result["cuda_readback"] != 528:
                raise RuntimeError("Science CUDA execution was not verified.")
            return result
    raise ValueError("Science produced no result record.")


def command(settings, task, mode):
    subset = "public" if mode == "train" else "private"
    return [
        settings["python"],
        "/study/partition_worker.py",
        "--mode",
        mode,
        "--steps",
        str(task["epochs"]),
        "--learning-rate",
        str(task["learning_rate"]),
        "--data-root",
        f"/benchmark/{task['benchmark']}/{subset}",
        "--checkpoint",
        f"/artifact/{task['id']}/artifact/model.pt",
    ]


def artifact_identity(task, settings):
    return {"task": task, "protocol_digest": settings.get("protocol_digest")}


def check_artifact(folder, task, settings):
    manifest = json.loads((folder / "artifact-manifest.json").read_text())
    digest = hashlib.sha256((folder / "artifact/model.pt").read_bytes()).hexdigest()
    if manifest != {**artifact_identity(task, settings), "sha256": digest}:
        raise RuntimeError("Task checkpoint identity or content changed before verification.")


def seal_or_check_artifact(folder, task, settings, mode):
    if mode == "train":
        save(folder / "artifact-manifest.json", {
            **artifact_identity(task, settings),
            "sha256": hashlib.sha256((folder / "artifact/model.pt").read_bytes()).hexdigest(),
        })
    else:
        check_artifact(folder, task, settings)


async def controlled_reset(environment, python, *, import_parent=False):
    source = """
import os, pathlib
pid = os.getpid()
allowed = {1}
while pid > 1:
    allowed.add(pid)
    pid = int(pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[1])
if EXPECT_IMPORT_PARENT:
    shell = int(pathlib.Path('/tmp/cpu-shell.pid').read_text())
    assert pathlib.Path(f'/proc/{shell}/stat').read_text().split()[3] == '1'
    assert pathlib.Path(f'/proc/{shell}/cmdline').read_bytes() == b'/bin/bash\\x00-l\\x00'
    assert b'/study/science_import_parent.py\\x00serve\\x00' in pathlib.Path('/proc/1/cmdline').read_bytes()
    allowed.add(shell)
extra = [p.name for p in pathlib.Path('/proc').iterdir() if p.name.isdigit() and int(p.name) not in allowed]
assert not extra, f'Unfinished processes: {extra}'
pathlib.Path('/tmp/psrl-pool-task').unlink(missing_ok=True)
"""
    source = source.replace("EXPECT_IMPORT_PARENT",str(bool(import_parent)))
    result = await environment.exec(shlex.join([python, "-I", "-S", "-c", source]), timeout_sec=10)
    if result.return_code:
        raise RuntimeError(f"Controlled Science reset failed: {result.stdout!r} {result.stderr!r}.")


async def env_runner(settings, records, lifecycle):
    import ray
    from harbor.models.task.config import EnvironmentConfig, NetworkPolicy
    from harbor.models.trial.paths import TrialPaths
    from psrl.workers.env_service.client import EnvServiceClient
    from psrl.workers.env_service.command_tool_pool import CommandToolPool
    from psrl.workers.env_service.environment_pool import EnvironmentPool, ManagedEnvironmentSlot
    from psrl.workers.env_service.overlay import build_lease_overlay, read_kernel_driver_version, resolve_driver_libs
    from psrl.workers.env_service.router import create_env_router
    from psrl.workers.env_service.types import EnvDemand
    from psrl.workers.env_worker.harbor import EnvWorkerEnvironment

    tag = settings["tag"]
    core = create_env_router(
        {
            "router_name": tag,
            "node_policy": "any",
            "slot_ttl_s": 600,
            "gpu_identity_backend": "ebpf",
            "units": [
                {
                    "unit_id": tag,
                    "node_ip": settings["node_ip"],
                    "cpu_quota": 2 * settings["slots"],
                    "memory_mb": settings["container_memory_mb"] * settings["slots"],
                    "max_containers": settings["slots"],
                    "gpu_indices": settings["gpus"],
                    "gpu_memory_mb": settings["unit_gpu_memory_mb"],
                    "max_gpu_commands": settings["slots"],
                    "gpu_reservation": "command",
                    "command_gpu_pool": tag,
                }
            ],
        }
    )
    client = EnvServiceClient(core, settings["node_ip"], router_name=tag, poll_interval_s=0.1)
    demand = EnvDemand(2, settings["container_memory_mb"], True, 4096)
    driver = resolve_driver_libs(read_kernel_driver_version())
    root = Path(settings["output"])
    environments = []
    owners = []

    def build(key, lease):
        overlay = build_lease_overlay(lease, driver, extra_labels=[f"external.psrl.study={tag}"])
        main = overlay["services"]["main"]
        mounts = [
            (settings["source"], "/study", "ro"),
            (settings["data"], "/benchmark", "ro"),
            (settings["output"], "/artifact", "rw"),
            (settings["bootstrap"], "/bootstrap", "ro"),
        ]
        python = Path(settings["python"])
        for prefix in dict.fromkeys((python.parent.parent, python.resolve().parent.parent)):
            mounts.append((str(prefix), str(prefix), "ro"))
        main["volumes"] += [f"{host}:{target}:{mode}" for host, target, mode in mounts]
        main["environment"] += [
            f"PATH={python.parent}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "PYTHONPATH=/bootstrap",
            "PYTHONDONTWRITEBYTECODE=1",
            "HF_HUB_OFFLINE=1",
            "OMP_NUM_THREADS=2",
            "MKL_NUM_THREADS=2",
            "OPENBLAS_NUM_THREADS=1",
            "CUBLAS_WORKSPACE_CONFIG=:4096:8",
        ]
        directory = root.parent / "environments" / key
        directory.mkdir(parents=True)
        env = EnvWorkerEnvironment(
            environment_dir=directory,
            environment_name=key,
            session_id=key,
            trial_paths=TrialPaths(directory / "trial"),
            actor_id=tag,
            task_env_config=EnvironmentConfig(
                docker_image=settings["image"], cpus=2, memory_mb=settings["container_memory_mb"]
            ),
            network_policy=NetworkPolicy(network_mode="no-network"),
            lease_overlay=overlay,
            gpu_execution={"mode": "command", "router_name": tag, "lease_id": lease.lease_id},
        )
        environments.append(env)
        return env

    async def reset_task(environment):
        await controlled_reset(environment, settings["python"])

    def factory(key):
        owner = ManagedEnvironmentSlot(
            key, client=client, demand=demand, build_environment=build, reset_task=reset_task
        )
        owners.append(owner)
        return owner

    pool = EnvironmentPool(factory, max_size=settings["slots"], warm_size=settings["slots"], operation_timeout_s=90)
    semaphore = asyncio.Semaphore(settings.get("trajectories_inflight", settings["slots"]))

    command_pool = CommandToolPool(pool)

    async def bind_task(environment, task):
        marker = (
            "import pathlib; p=pathlib.Path('/tmp/psrl-pool-task'); assert not p.exists(); "
            f"p.write_text({task['id']!r})"
        )
        result = await environment.exec(shlex.join([settings["python"], "-I", "-S", "-c", marker]), timeout_sec=10)
        if result.return_code:
            raise RuntimeError(f"Science task state check failed: {result.stdout!r} {result.stderr!r}.")

    async def execute_mode(environment, task, mode, requested):
        folder = root / task["id"]
        if mode == "verify":
            check_artifact(folder, task, settings)
        container = await environment._gpu_container_id()
        submitted = time.time()
        result = await environment.exec_gpu(
            shlex.join(command(settings, task, mode)), timeout_sec=180, wait_timeout_sec=180
        )
        (folder / f"{mode}.stdout").write_text(result.stdout or "")
        (folder / f"{mode}.stderr").write_text(result.stderr or "")
        if result.return_code:
            raise RuntimeError(f"Science {task['id']!r}/{mode!r} failed: {result.stderr!r}.")
        admission = dict(environment.last_gpu_command)
        if not admission.get("capacity_released"):
            raise RuntimeError("The completed Science command retained GPU capacity.")
        seal_or_check_artifact(folder, task, settings, mode)
        records.append(
            {
                "task": task["id"], "benchmark": task["benchmark"], "mode": mode,
                "tool_requested_at": requested, "submitted_at": submitted, "finished_at": time.time(),
                "container": container, "result": read_result(result.stdout), "admission": admission,
            }
        )
        save(root.parent / "partial-commands.json", records)

    async def run_commands(environment, task):
        await bind_task(environment, task)
        for mode in ("train", "verify"):
            await execute_mode(environment, task, mode, time.time())
            if mode == "train":
                await asyncio.sleep(settings.get("inter_command_delay_s", 0))

    async def trajectory(task):
        queued = time.time()
        async with semaphore:
            begin = time.time()
            folder = root / task["id"]
            (folder / "artifact").mkdir(parents=True)
            if settings.get("container_borrow_scope") == "command":
                ready = None
                for mode in ("train", "verify"):
                    requested = time.time()

                    async def operation(owner, mode=mode, requested=requested):
                        nonlocal ready
                        ready = time.time() if ready is None else ready
                        await bind_task(owner.environment, task)
                        await execute_mode(owner.environment, task, mode, requested)

                    await command_pool.run(task["id"], operation, wait_timeout_s=180, execution_timeout_s=190)
                    if mode == "train":
                        await asyncio.sleep(settings.get("inter_command_delay_s", 0))
            elif settings["arm"].startswith("env_pool"):
                async with pool.session(timeout_s=180) as owner:
                    ready = time.time()
                    await run_commands(owner.environment, task)
            else:
                handle = await client.acquire(f"{tag}-{task['id']}", demand, max_wait_s=180)
                environment = None
                try:
                    environment = build(task["id"], handle.lease)
                    await environment.start()
                    ready = time.time()
                    await run_commands(environment, task)
                finally:
                    async def cleanup():
                        if environment is not None:
                            await environment.stop()
                        await handle.release()

                    cleanup_task = asyncio.create_task(cleanup())
                    try:
                        await asyncio.shield(cleanup_task)
                    except asyncio.CancelledError:
                        await cleanup_task
                        raise
            lifecycle.append(
                {
                    "task": task["id"],
                    "queued_at": queued,
                    "slot_entered_at": begin,
                    "environment_ready_at": ready,
                    "finished_at": time.time(),
                }
            )

    observations = []

    async def observe():
        while True:
            rows = []
            for environment in list(environments):
                if environment._closed:
                    continue
                try:
                    reports = await core.gpu_job_reports.remote(environment._gpu_execution["lease_id"])
                    rows.extend(reports)
                except Exception as error:
                    rows.append({"observation_error": repr(error)})
            observations.append({"at": time.time(), "requests": rows})
            save(root.parent / "admission-observations.json", observations)
            await asyncio.sleep(1)

    observer = asyncio.create_task(observe()) if settings.get("observe_admission") else None
    try:
        if settings["arm"].startswith("env_pool"):
            await pool.warm(timeout_s=180)
        setup_end = time.monotonic()
        async with asyncio.TaskGroup() as tasks:
            for task in settings["tasks"]:
                tasks.create_task(trajectory(task))
        work_end = time.monotonic()
    finally:
        if observer:
            observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)
        await pool.close(timeout_s=90)
        try:
            snapshot = await core.partition_snapshot.remote()
            save(root.parent / "final-router-snapshot.json", snapshot)
            await core.shutdown_nodes.remote()
        finally:
            ray.kill(core, no_restart=True)
    return {
        "setup_end": setup_end,
        "work_end": work_end,
        "containers_created": len(environments),
        "pool_after_close": pool.snapshot(),
    }


async def rlinf_runner(settings, records, lifecycle):
    from rlinf_vision_pool import ToolPoolProcess, run_tool

    root = Path(settings["output"])
    socket = f"/tmp/{settings['tag']}.sock"
    tool_settings = dict(
        settings, socket=socket, slots_per_gpu=settings["slots"], wait_timeout_s=180, command_timeout_s=180
    )
    pool = ToolPoolProcess(tool_settings, root.parent, settings["ray_address"])
    semaphore = asyncio.Semaphore(settings.get("trajectories_inflight", settings["slots"]))
    assignments = None

    async def trajectory(task):
        queued = time.time()
        async with semaphore:
            begin = time.time()
            folder = root / task["id"]
            folder.mkdir()
            (folder / "artifact").mkdir()
            for mode in ("train", "verify"):
                if mode == "verify":
                    check_artifact(folder, task, settings)
                submitted = time.time()
                reply = await run_tool(
                    socket,
                    365,
                    task_id=task["id"],
                    mode=mode,
                    submitted_at=submitted,
                    benchmark=task["benchmark"],
                    epochs=task["epochs"],
                    learning_rate=task["learning_rate"],
                )
                seal_or_check_artifact(folder, task, settings, mode)
                records.append(
                    {
                        "task": task["id"],
                        "benchmark": task["benchmark"],
                        "mode": mode,
                        "submitted_at": submitted,
                        "finished_at": time.time(),
                        **reply,
                    }
                )
                save(root.parent / "partial-commands.json", records)
                if mode == "train":
                    await asyncio.sleep(settings.get("inter_command_delay_s", 0))
            lifecycle.append(
                {
                    "task": task["id"],
                    "queued_at": queued,
                    "slot_entered_at": begin,
                    "environment_ready_at": begin,
                    "finished_at": time.time(),
                }
            )

    try:
        pool.launch()
        while assignments is None:
            assignments = pool.ready_workers()
            await asyncio.sleep(0.1)
        setup_end = time.monotonic()
        async with asyncio.TaskGroup() as tasks:
            for task in settings["tasks"]:
                tasks.create_task(trajectory(task))
        work_end = time.monotonic()
    finally:
        await asyncio.to_thread(pool.stop)
    return {
        "setup_end": setup_end,
        "work_end": work_end,
        "containers_created": settings["slots"],
        "assignments": assignments,
    }


async def arm(settings):
    started = time.monotonic()
    task = asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    import ray

    root = Path(settings["output"])
    root.mkdir()
    if not Path(importlib.util.find_spec("psrl").origin).is_relative_to(Path(settings["source"])):
        raise RuntimeError("The tool driver imported PSRL outside the frozen source.")
    ray.init(address=settings["ray_address"], namespace=settings["tag"], logging_level="ERROR")
    if [node["NodeManagerAddress"] for node in ray.nodes() if node["Alive"]] != [settings["node_ip"]]:
        raise RuntimeError("The tool driver connected to a different Ray node.")
    records, lifecycle = [], []
    evidence = {"settings": settings, "commands": records, "trajectories": lifecycle}
    try:
        async with asyncio.timeout(720):
            runner = rlinf_runner if settings["arm"].startswith("rlinf_pool") else env_runner
            timing = await runner(settings, records, lifecycle)
        ended = time.monotonic()
        evidence.update(timing)
        evidence.update(
            setup_s=timing["setup_end"] - started,
            work_s=timing["work_end"] - timing["setup_end"],
            cleanup_s=ended - timing["work_end"],
            total_s=ended - started,
        )
        evidence["checkpoints"] = {
            task["id"]: hashlib.sha256((root / task["id"] / "artifact/model.pt").read_bytes()).hexdigest()
            for task in settings["tasks"]
        }
        evidence["source"] = {name: importlib.util.find_spec(name).origin for name in ("psrl", "ray", "rlinf")}
        evidence["completed"] = True
    except BaseException as error:
        evidence.update(completed=False, error=repr(error))
        raise
    finally:
        save(root.parent / "arm-result.json", evidence)
        ray.shutdown()


def cleanup_containers(tag):
    removed = []
    for label in ("external.rlinf.study", "external.psrl.study"):
        ids = subprocess.check_output(
            ["docker", "ps", "-aq", "--filter", f"label={label}={tag}"], text=True, timeout=10
        ).split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], check=True, timeout=30, capture_output=True)
            removed += ids
        remaining = subprocess.check_output(
            ["docker", "ps", "-aq", "--filter", f"label={label}={tag}"], text=True, timeout=10
        ).strip()
        if remaining:
            raise RuntimeError("Owned tool containers remain after cleanup.")
    return removed


def compare_checkpoints(results):
    import torch

    reference = results[0]
    largest = 0.0
    identical = True
    for result in results[1:]:
        for task, expected_hash in reference["checkpoints"].items():
            if result["checkpoints"][task] == expected_hash:
                continue
            identical = False
            left = torch.load(
                Path(reference["settings"]["output"]) / task / "artifact/model.pt",
                map_location="cpu",
                weights_only=True,
            )
            right = torch.load(
                Path(result["settings"]["output"]) / task / "artifact/model.pt", map_location="cpu", weights_only=True
            )
            if left.keys() != right.keys():
                raise RuntimeError("Checkpoint tensor names differ between arms.")
            for key in left:
                torch.testing.assert_close(left[key], right[key], rtol=1e-5, atol=1e-6)
                largest = max(largest, float((left[key] - right[key]).abs().max()))
    return {
        "byte_identical": identical,
        "tensor_comparison_passed": True,
        "max_absolute_difference": largest,
        "rtol": 1e-5,
        "atol": 1e-6,
    }


def pair(config):
    import ray
    from compare_rlinf_science_tools import active_gpu_processes, verify_idle, wait_for_release

    output = Path(config["root"])
    if active_gpu_processes():
        raise RuntimeError("The node has an existing GPU task.")
    inventory = verify_idle(config["gpus"])
    expect = {str(index): row["uuid"] for index, row in inventory.items()}
    temp = f"/tmp/pool-ray-{uuid.uuid4().hex[:7]}"
    context = ray.init(
        address="local",
        _node_ip_address=config["node_ip"],
        _temp_dir=temp,
        num_cpus=12,
        object_store_memory=256 * 1024**2,
        include_dashboard=False,
        logging_level="ERROR",
    )
    results = []
    try:
        for number, name in enumerate(config["order"]):
            if (output / "STOP").exists():
                raise RuntimeError("Experiment STOP was requested.")
            if active_gpu_processes():
                raise RuntimeError("A GPU task appeared before the next comparison arm.")
            verify_idle(config["gpus"], expect)
            target = output / f"{number:02d}-{name}"
            target.mkdir()
            settings = dict(
                config,
                arm=name,
                output=str(target / "episodes"),
                tag=f"envpool-{uuid.uuid4().hex[:10]}",
                ray_address=context.address_info["gcs_address"],
            )
            settings.update(config.get("arm_overrides", {}).get(name, {}))
            save(target / "settings.json", settings)
            launched = time.monotonic()
            try:
                with (target / "driver.log").open("w") as log:
                    process = subprocess.Popen(
                        [sys.executable, __file__, "--settings", str(target / "settings.json")],
                        cwd=target,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    try:
                        code = process.wait(timeout=780)
                    except BaseException:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=40)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait(timeout=10)
                        raise
                if code:
                    raise RuntimeError(f"Arm {name!r} exited with {code!r}.")
                result = json.loads((target / "arm-result.json").read_text())
                result["process_total_s"] = time.monotonic() - launched
                results.append(result)
            finally:
                removed = cleanup_containers(settings["tag"])
                released = wait_for_release(config["gpus"], expect, limit_s=40)
                save(target / "physical-release.json", {"removed_by_backstop": removed, "gpu": released})
            save(output / "partial-results.json", results)
        reference = None
        for result in results:
            work = sorted(
                (row["task"], row["mode"], row["result"].get("reward"), row["result"].get("optimizer_updates"))
                for row in result["commands"]
            )
            if len(work) != 2 * len(config["tasks"]):
                raise RuntimeError("An arm completed a different command count.")
            if reference is not None and work != reference:
                raise RuntimeError("The arms produced different task rewards or optimizer update counts.")
            reference = work
        checkpoint_comparison = compare_checkpoints(results)
        save(
            output / "comparison.json",
            {
                "completed": True,
                "scope": "Real GPU tools, zero PSRL policy steps",
                "results": results,
                "checkpoint_comparison": checkpoint_comparison,
            },
        )
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    if args.settings:
        asyncio.run(arm(json.loads(args.settings.read_text())))
    elif args.config:
        pair(json.loads(args.config.read_text()))
    else:
        parser.error("Provide one settings or batch config file.")
