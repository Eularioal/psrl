"""Compare Science GPU tool execution through native RLinf placement and PSRL Env."""

import argparse
import asyncio
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pynvml
import ray
from rlinf_science_tool_worker import ScienceToolWorker, docker, read_result, vision_argv


def gpu_inventory():
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True, timeout=8,
    ).splitlines()
    # Some NVML interfaces charge driver-reserved memory to used memory.
    framebuffer = {
        device.strip(): int(memory.strip())
        for device, memory in (line.split(",", 1) for line in rows)
    }
    inventory = {}
    pynvml.nvmlInit()
    try:
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode()
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            uuid = pynvml.nvmlDeviceGetUUID(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode()
            inventory[index] = {
                "index": index, "minor": pynvml.nvmlDeviceGetMinorNumber(handle), "uuid": uuid,
                "driver": driver, "memory_mib": framebuffer[uuid],
            }
    finally:
        pynvml.nvmlShutdown()
    return inventory


def driver_mounts(version):
    if not re.fullmatch(r"\d+(?:\.\d+)+", version):
        raise ValueError(f"Invalid NVIDIA driver version {version!r}.")
    libs = []
    for name, targets in (
        ("libcuda", ("libcuda.so.1", "libcuda.so")),
        ("libnvidia-ml", ("libnvidia-ml.so.1",)),
        ("libnvidia-ptxjitcompiler", ("libnvidia-ptxjitcompiler.so.1",)),
    ):
        paths = (Path(directory) / f"{name}.so.{version}" for directory in (
            "/usr/lib64", "/usr/lib/x86_64-linux-gnu", "/usr/lib",
        ))
        host = next((path for path in paths if path.is_file()), None)
        if host is None:
            raise FileNotFoundError(f"Missing host library {name!r} for driver {version!r}.")
        libs.extend((str(host), f"/usr/lib64/{target}") for target in targets)
    return libs


def active_gpu_processes():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=8,
    ).splitlines()


def verify_idle(devices, expect=None):
    inventory = gpu_inventory()
    chosen = {index: inventory[index] for index in devices}
    if expect is not None and any(chosen[i]["uuid"] != expect[str(i)] for i in devices):
        raise RuntimeError("The physical GPU inventory changed.")
    occupied = {line.split(",", 1)[0].strip() for line in active_gpu_processes()}
    if any(row["memory_mib"] >= 64 or row["uuid"] in occupied for row in chosen.values()):
        raise RuntimeError(f"The selected GPUs are busy: {chosen!r}.")
    return chosen


def wait_for_release(devices, expect, limit_s=25):
    deadline = time.monotonic() + limit_s
    while True:
        try:
            return verify_idle(devices, expect)
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
        time.sleep(0.5)


def clean_containers(tag):
    filters = ("external.rlinf.study", "external.psrl.study")
    for label in filters:
        ids = docker(["ps", "-aq", "--filter", f"label={label}={tag}"]).stdout.split()
        if ids:
            docker(["rm", "-f", *ids])


async def run_tasks(settings, workers, execute):
    records = []
    start = time.monotonic()

    async def trajectory(task):
        worker = workers[task % len(workers)]
        for mode in ("train", "verify"):
            records.append(await execute(worker, str(task), mode, time.time()))

    async with asyncio.TaskGroup() as tasks:
        for task in range(settings["tasks"]):
            tasks.create_task(trajectory(task))
    merged = sorted(records, key=lambda row: (row["task"], row["mode"]))
    return {"batch_s": time.monotonic() - start, "commands": merged}


async def rlinf_arm(settings, devices):
    from rlinf.agents.tool_call.schema import ToolChannelRequest
    from rlinf.scheduler import Channel, Cluster, FlexiblePlacementStrategy

    cluster = Cluster(num_nodes=1)
    if len(ray.nodes()) != 1 or ray.nodes()[0]["NodeManagerAddress"] != settings["node_ip"]:
        raise RuntimeError("RLinf connected to an unexpected Ray node.")
    placement = FlexiblePlacementStrategy([[device["index"]] for device in devices])
    group = ScienceToolWorker.create_group(settings).launch(cluster, placement, name=settings["tag"])
    ranks = range(len(devices))
    assigned = []
    try:
        for rank, device in enumerate(devices):
            assigned.extend(await asyncio.to_thread(group.execute_on(rank).prepare(device).wait))
        requests = Channel.create(f"{settings['tag']}-requests")
        results = Channel.create(f"{settings['tag']}-results")
        await asyncio.to_thread(group.init_worker(requests, results).wait)
        await asyncio.to_thread(group.start_server().wait)
        started = time.monotonic()

        async def execute(_rank, task_id, mode, submitted_at):
            key = f"{task_id}/{mode}"
            request = ToolChannelRequest(
                session_id=key, request_type="execute", tool_name="science",
                tool_args={"task_id": task_id, "mode": mode, "submitted_at": submitted_at},
            )
            async with asyncio.timeout(285):
                await requests.put(request, async_op=True).async_wait()
                answer = await results.get(key=key, async_op=True).async_wait()
            if not answer.success:
                raise RuntimeError(f"RLinf Science command {key!r} failed. {answer.result}")
            return answer.result

        return await run_tasks(settings, ranks, execute) | {
            "assignments": assigned, "setup_s": started - settings["arm_started"],
        }
    finally:
        try:
            await asyncio.to_thread(group.stop_server().wait)
        finally:
            try:
                await asyncio.to_thread(group.stop_science().wait)
            finally:
                await asyncio.to_thread(group._close)


async def psrl_arm(settings, devices):
    from harbor.models.task.config import EnvironmentConfig, NetworkPolicy
    from harbor.models.trial.paths import TrialPaths
    from psrl.workers.env_service.overlay import build_lease_overlay, read_kernel_driver_version, resolve_driver_libs
    from psrl.workers.env_service.router import create_env_router
    from psrl.workers.env_service.types import EnvDemand
    from psrl.workers.env_worker.harbor import EnvWorkerEnvironment

    ray.init(address=os.environ["RAY_ADDRESS"], namespace=settings["tag"])
    if ray.nodes()[0]["NodeManagerAddress"] != settings["node_ip"]:
        raise RuntimeError("PSRL connected to an unexpected Ray node.")
    units = [
        {"unit_id": f"tool-{gpu['index']}", "node_ip": settings["node_ip"], "cpu_quota": 2,
         "memory_mb": 16384, "max_containers": 1, "gpu_indices": [gpu["index"]],
         "gpu_memory_mb": 16384, "max_gpu_commands": 1,
         "gpu_reservation": "command", "command_gpu_pool": settings["tag"]}
        for gpu in devices
    ]
    core = create_env_router(dict(
        router_name=settings["tag"], units=units, node_policy="any", slot_ttl_s=600, gpu_identity_backend="ebpf",
    ))
    libs = resolve_driver_libs(read_kernel_driver_version())
    envs, leases = [], []
    output = Path(settings["output"])
    try:
        for index, unit in enumerate(units):
            token = f"{settings['tag']}-{index}"
            admission = await core.try_admit.remote(token, EnvDemand(2, 16384, True, 4096), settings["node_ip"])
            lease = admission.lease
            if not lease or lease.unit_id != unit["unit_id"]:
                raise RuntimeError(f"PSRL failed to admit tool session {token!r}.")
            leases.append(lease)
            overlay = build_lease_overlay(
                lease, libs, extra_labels=[f"external.psrl.study={settings['tag']}"]
            )
            main = overlay["services"]["main"]
            python = str(Path(settings["python"]).parent.parent)
            main["volumes"] += [f"{settings['source']}:/study:ro", f"{settings['data']}:/benchmark:ro",
                                f"{output}:/artifact:rw", f"{python}:{python}:ro"]
            main["environment"] += [
                "PYTHONDONTWRITEBYTECODE=1", "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2",
                "OPENBLAS_NUM_THREADS=1", "CUBLAS_WORKSPACE_CONFIG=:4096:8",
            ]
            environment_dir = output / f"environment-{index}"
            environment_dir.mkdir()
            environment = EnvWorkerEnvironment(
                environment_dir=environment_dir, environment_name=token, session_id=token,
                trial_paths=TrialPaths(output / f"trial-{index}"), actor_id=settings["tag"],
                task_env_config=EnvironmentConfig(docker_image=settings["image"], cpus=2, memory_mb=16384),
                network_policy=NetworkPolicy(network_mode="no-network"), lease_overlay=overlay,
                gpu_execution={"mode": "command", "router_name": settings["tag"], "lease_id": lease.lease_id},
            )
            envs.append(environment)
            await environment.start()
        started = time.monotonic()

        async def execute(environment, task_id, mode, submitted_at):
            artifact = output / task_id
            artifact.mkdir(exist_ok=True)
            argv = vision_argv(settings["python"], mode, settings["epochs"], settings["learning_rate"])
            argv.extend(("--checkpoint", f"/artifact/{task_id}/model.pt"))
            try:
                remaining_wait = 165 - (time.time() - submitted_at)
                if remaining_wait <= 0:
                    raise TimeoutError("The Science request expired before GPU admission.")
                result = await environment.exec_gpu(
                    shlex.join(argv), timeout_sec=120, wait_timeout_sec=remaining_wait,
                )
            except Exception as error:
                diagnosis = {
                    "error": repr(error), "admission": getattr(error, "record", environment.last_gpu_command),
                    "partition": await core.partition_snapshot.remote(),
                }
                (artifact / f"{mode}-failure.json").write_text(json.dumps(diagnosis, default=str, indent=2) + "\n")
                raise
            (artifact / f"{mode}.stdout").write_text(result.stdout or "")
            (artifact / f"{mode}.stderr").write_text(result.stderr or "")
            if result.return_code:
                raise RuntimeError(f"PSRL command {task_id!r}/{mode!r} exited with {result.return_code!r}.")
            reservation = dict(environment.last_gpu_command)
            if not reservation.get("capacity_released"):
                raise RuntimeError(f"PSRL command {task_id!r}/{mode!r} did not return its resource.")
            return {
                "task": task_id, "mode": mode, "submitted_at": submitted_at,
                "finished_at": time.time(), "admission": reservation, "result": read_result(result.stdout),
            }

        # One provider owns a container, so retain its record until the caller copies it.
        locks = {id(environment): asyncio.Lock() for environment in envs}

        async def serialized_execute(environment, task_id, mode, submitted_at):
            async with asyncio.timeout(285):
                async with locks[id(environment)]:
                    return await execute(environment, task_id, mode, submitted_at)

        return await run_tasks(settings, envs, serialized_execute) | {
            "assignments": units, "setup_s": started - settings["arm_started"],
        }
    finally:
        results = await asyncio.gather(*(env.stop() for env in envs), return_exceptions=True)
        results += await asyncio.gather(
            *(core.release.remote(lease.lease_id) for lease in leases), return_exceptions=True,
        )
        try:
            await core.shutdown_nodes.remote()
        finally:
            ray.kill(core, no_restart=True)
        errors = [item for item in results if isinstance(item, Exception)]
        if errors:
            raise ExceptionGroup("PSRL tool cleanup failed.", errors)


async def arm(settings):
    os.environ["RAY_ADDRESS"] = settings["ray_address"]
    devices = list(verify_idle(settings["gpus"], settings["uuids"]).values())
    code = importlib.util.find_spec("rlinf" if settings["arm"] == "rlinf" else "psrl")
    settings["arm_started"] = time.monotonic()
    try:
        runner = rlinf_arm if settings["arm"] == "rlinf" else psrl_arm
        result = await runner(settings, devices)
        result["runtime_source"] = code.origin
    finally:
        ray.shutdown()
    result["arm_s"] = time.monotonic() - settings["arm_started"]
    output = Path(settings["output"])
    (output / "comparison-arm.json").write_text(json.dumps(result, indent=2) + "\n")


def summarize(row):
    commands = row["commands"]
    work = {
        "trajectories": len({record["task"] for record in commands}),
        "commands": len(commands),
        "optimizer_updates": sum(record["result"]["updates"] for record in commands if record["mode"] == "train"),
        "verification_rewards": [record["result"]["reward"] for record in commands if record["mode"] == "verify"],
    }
    waits = [
        (record["admission"]["admitted_at"] if "admission" in record else record["started_at"])
        - record["submitted_at"]
        for record in commands
    ]
    return {key: row[key] for key in ("batch_s", "setup_s", "arm_s", "runtime_source")} | {
        "work": work, "command_wait_sum_s": sum(waits), "command_wait_max_s": max(waits),
    }


def pair(args):
    if args.tasks < len(args.gpus) or args.epochs < 1 or len(set(args.gpus)) != len(args.gpus):
        raise ValueError("Each validated GPU needs work and an independent device identity.")
    inventory = verify_idle(args.gpus)
    uuids = {str(index): row["uuid"] for index, row in inventory.items()}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    ray_dir = f"/tmp/rlinf-probe-{uuid.uuid4().hex[:6]}"
    ctx = ray.init(address="local", _node_ip_address=args.node_ip, _temp_dir=ray_dir,
                   include_dashboard=False, num_cpus=12, logging_level="ERROR")
    try:
        metrics = {}
        for arm_name in args.order:
            target = output / arm_name
            target.mkdir()
            tag = f"rlinf-compare-{uuid.uuid4().hex[:10]}"
            settings = {
                "arm": arm_name, "tag": tag, "node_ip": args.node_ip, "gpus": args.gpus, "uuids": uuids,
                "source": str(args.source.resolve()), "data": str(args.data.resolve()), "output": str(target),
                "image": args.image, "python": str(args.python), "tasks": args.tasks, "epochs": args.epochs,
                "learning_rate": args.learning_rate, "ray_address": ctx.address_info["gcs_address"],
                "driver_mounts": driver_mounts(next(iter(inventory.values()))["driver"]),
            }
            (target / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
            try:
                with (target / "driver.log").open("w") as stream:
                    subprocess.run([sys.executable, __file__, "--settings", str(target / "settings.json")],
                                   stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=360)
                row = json.loads((target / "comparison-arm.json").read_text())
                metrics[arm_name] = summarize(row)
            finally:
                clean_containers(tag)
                final = wait_for_release(args.gpus, uuids)
                (target / "physical-release.json").write_text(json.dumps(final, indent=2) + "\n")
        work = [result["work"] for result in metrics.values()]
        if any(item != work[0] for item in work) or work[0]["commands"] != 2 * args.tasks:
            raise RuntimeError(f"The arms completed different GPU tool work: {work!r}.")
        report = {
            "scope": "Ready container pools with all trajectories submitted to independent tool paths.",
            "alignment": {
                "containers_per_gpu": 1, "commands_per_container": 1, "container_reuse": "whole_arm",
                "arrival": "all_train_commands_at_batch_start_then_verify_after_train",
                "rlinf_scheduler": "author_Channel_and_ToolWorker",
                "psrl_scheduler": "Env_command_admission",
                "psrl_container_assignment": "round_robin_with_per_container_serialization",
                "rlinf_container_assignment": "author_shared_input_channel",
                "dynamic_lending_measured": False,
            },
            "arms": metrics,
        }
        (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("settings", "source", "data", "output", "python"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--node-ip")
    parser.add_argument("--image")
    parser.add_argument("--gpus", type=int, nargs="+", default=[5, 6])
    parser.add_argument("--tasks", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--order", nargs=2, choices=("rlinf", "psrl"), default=("rlinf", "psrl"))
    args = parser.parse_args()
    if args.settings:
        asyncio.run(arm(json.loads(args.settings.read_text())))
    else:
        if not all(getattr(args, key) for key in ("source", "data", "output", "python", "node_ip", "image")):
            parser.error("The pair requires source, data, output, Python, node IP, and image.")
        if len(set(args.order)) != 2:
            parser.error("Run each arm once.")
        pair(args)
