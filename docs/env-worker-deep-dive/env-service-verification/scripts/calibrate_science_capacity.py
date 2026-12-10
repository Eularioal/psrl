"""Bound a single-GPU Science capacity scan, including setup and owned cleanup."""

import argparse
import asyncio
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from statistics import median


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def select_capacity(points, tolerance=.10, required_caps=(1, 2, 4), minimum_samples=1):
    """Choose the largest measured cap within a declared distance from the best time."""
    samples = {}
    for point in points:
        if point.get("status") == "complete":
            samples.setdefault(point["cap"], []).append(point["work_s"])
    if set(samples) != set(required_caps) or any(len(v) < minimum_samples for v in samples.values()):
        return {"status": "inconclusive", "selected": None,
                "reason": "Every declared cap requires the declared number of completed samples."}
    times = {cap: median(values) for cap, values in samples.items()}
    best = min(times, key=times.get)
    selected = max(cap for cap, seconds in times.items() if seconds <= times[best] * (1 + tolerance))
    return {"status": "complete", "selected": selected, "best_measured": best,
            "median_work_s": times, "samples": {cap: len(values) for cap, values in samples.items()},
            "tolerance_fraction": tolerance,
            "rule": "Largest actually measured cap within 10% of the fastest median; capacity checks remain active."}


async def measure_point(root, template, cap, index, budget, trajectories=4):
    import ray
    from psrl.workers.env_service.router import create_env_router
    from science_command_service import ScienceCommandService
    from science_env_service import router_config

    folder = root / f"point-{index}-cap{cap}"
    folder.mkdir()
    tag = "cap-" + uuid.uuid4().hex[:10]
    settings = dict(template, output=str(folder), tag=tag, router_name=tag, socket=f"/tmp/{tag}.sock",
                    gpus=[4], slots_per_gpu=cap, pool_slots=trajectories, warm_size=trajectories,
                    reservation="command", elastic=False, cpu_prepare=False, migration={"enabled": False})
    save(folder / "settings.json", settings)
    config = router_config(settings)
    for unit in config["units"]:
        unit.update(max_containers=trajectories, cpu_quota=2 * trajectories,
                    memory_mb=settings["container_memory_mb"] * trajectories)
    save(folder / "router-config.json", config)
    router = create_env_router(config)
    service = ScienceCommandService(settings)
    started = time.monotonic()
    results = []
    tasks = [{"id": uuid.uuid5(uuid.NAMESPACE_URL, f"{root}:{index}:{i}").hex,
              "benchmark": template["benchmarks"][i % len(template["benchmarks"])],
              "epochs": 32, "learning_rate": .001}
             for i in range(trajectories)]

    async def trajectory(task):
        (folder / "episodes" / task["id"] / "artifact").mkdir(parents=True)
        rows = []
        for mode in ("train", "verify"):
            reply = await service.run(task, mode)
            rows.append(reply)
        await service.finish(task["id"])
        results.append({"benchmark": task["benchmark"], "id": task["id"], "commands": rows})

    point = {"cap": cap, "index": index, "status": "running", "started_at": time.time()}
    try:
        async with asyncio.timeout(budget):
            await service.warm()
            if service.warm_error:
                raise RuntimeError(service.warm_error)
            ready = time.monotonic()
            async with asyncio.TaskGroup() as group:
                for task in tasks:
                    group.create_task(trajectory(task))
            work_end = time.monotonic()
        commands = [command for result in results for command in result["commands"]]
        released = all(command["admission"]["capacity_released"] for command in commands)
        if len(commands) != trajectories * 2 or not released:
            raise RuntimeError("Calibration did not finish and release the declared command workload.")
        events = sorted([(c["admission"]["admitted_at"], 1) for c in commands]
                        + [(c["admission"]["released_at"], -1) for c in commands])
        active = peak = 0
        for _, delta in events:
            active += delta
            peak = max(peak, active)
        if peak > cap:
            raise RuntimeError("Measured command concurrency exceeded the configured cap.")
        point.update(status="completed_workload", setup_s=ready-started, work_s=work_end-ready,
                     commands=trajectories * 2, trajectories=trajectories, peak_admitted_commands=peak,
                     rewards=sorted((r["benchmark"], r["commands"][1]["result"]["reward"]) for r in results))
    finally:
        try:
            await service.close()
            await router.close_gpu_control_clients.remote()
            await router.shutdown_nodes.remote()
        finally:
            ray.kill(router, no_restart=True)
        point.update(finished_at=time.time(), total_s=time.monotonic()-started)
        if point["status"] == "completed_workload":
            point["status"] = "complete"
        save(folder / "commands.json", results)
        save(folder / "result.json", point)
    return point


async def worker(args):
    import ray

    template = json.loads((args.root / "env_full/tools.json").read_text())
    root = args.root / "calibration"
    directory = "/tmp/sc-" + uuid.uuid4().hex[:8]
    os.environ["RAY_TMPDIR"] = directory
    os.environ.pop("RAY_ADDRESS", None)
    ray.init(address="local", _node_ip_address=template["node_ip"], _temp_dir=directory,
             num_gpus=0, num_cpus=24, include_dashboard=False)
    task = asyncio.current_task()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    points = []
    deadline = time.monotonic() + args.worker_budget - 45
    try:
        candidates = [2, 4, 8, 8, 2, 4, 4, 8, 2] if args.extended_scan else [2, 1, 4]
        trajectories = 8 if args.extended_scan else 4
        for index in range(9 if args.extended_scan else 5):
            remaining = deadline - time.monotonic()
            if remaining < 45:
                break
            if index == 3 and not args.extended_scan:
                best_two = sorted(points, key=lambda row: row["work_s"])[:2]
                candidates.extend(row["cap"] for row in reversed(best_two))
            try:
                point = await measure_point(root, template, candidates[index], index,
                                            min(remaining, 210 if args.extended_scan else 150), trajectories)
            except TimeoutError:
                save(root / "budget-stop.json", {"point": index, "cap": candidates[index], "at": time.time(),
                                                 "reason": "Bounded point budget ended; completed points retained."})
                break
            points.append(point)
            save(root / "points.json", points)
            if any(row["rewards"] != points[0]["rewards"] for row in points):
                raise RuntimeError("Fixed-action task rewards changed across calibration caps.")
        selection = select_capacity(points, required_caps=(2, 4, 8) if args.extended_scan else (1, 2, 4),
                                    minimum_samples=3 if args.extended_scan else 1)
        selection.update(points=len(points), policy_steps=0, commands=trajectories*2*len(points),
                         scope=f"One dedicated H20, {trajectories} fixed trajectories per point, no LLM. "
                               "Identical precreated-container fixture for all caps; setup reported separately. "
                               "CPU prepared execution and generation migration disabled.")
        save(root / "selection.json", selection)
    finally:
        ray.shutdown()


def supervise(args):
    from run_rlinf_science_dynamic import sample, stop_process

    root = args.root / "calibration"
    root.mkdir(exist_ok=False)
    started = time.monotonic()
    max_total = 1200 if args.extended_scan else 480
    status = {"status": "preflight", "started_at": time.time(), "max_total_s": max_total}
    process = None
    with Path("/tmp/psrl-vision-startup-optimized-20261130.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        before = sample()
        save(root / "preflight.json", before)
        if not before["idle"]:
            raise RuntimeError("Calibration requires an idle node.")
        try:
            subprocess.run([sys.executable, str(args.root / "poll-runtime.py"), "prepare"],
                           check=True, timeout=100)
            settings = json.loads((args.root / "env_full/tools.json").read_text())
            budget = max(1, max_total - (time.monotonic()-started) - 75)
            status.update(status="running", worker_budget_s=budget)
            save(root / "status.json", status)
            with (root / "worker.log").open("w") as log:
                process = subprocess.Popen(
                    [settings["python"], "-u", __file__, "--root", str(args.root), "--worker",
                     "--worker-budget", str(budget-20), *(["--extended-scan"] if args.extended_scan else [])],
                    env=dict(os.environ, PYTHONPATH=settings["source"]), stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True,
                )
                code = process.wait(timeout=budget)
            if code:
                raise RuntimeError(f"Calibration worker exited with {code}.")
            status["status"] = json.loads((root / "selection.json").read_text())["status"]
        except BaseException as error:
            status.update(status="failed", error=repr(error))
            raise
        finally:
            stop_process(process)
            settings = json.loads((args.root / "env_full/tools.json").read_text())
            for config in root.glob("point-*/settings.json"):
                tag = json.loads(config.read_text())["tag"]
                ids = subprocess.check_output(["docker", "ps", "-aq", "--filter",
                                               f"label=external.psrl.study={tag}"], text=True, timeout=10).split()
                if ids:
                    subprocess.run(["docker", "rm", "-f", *ids], check=True, timeout=20, capture_output=True)
            subprocess.run([sys.executable, str(args.root / "poll-runtime.py"), "cleanup"], timeout=45, check=False)
            final = sample()
            save(root / "physical-release.json", final)
            status.update(finished_at=time.time(), total_s=time.monotonic()-started, physical_release=final["idle"])
            save(root / "status.json", status)
            if not final["idle"]:
                raise RuntimeError("Calibration physical cleanup is incomplete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--worker-budget", type=float, default=360)
    parser.add_argument("--extended-scan", action="store_true",
                        help="Eight ready trajectories; balanced three repeats of caps 2/4/8; 1200 s total bound.")
    args = parser.parse_args()
    if args.worker:
        asyncio.run(worker(args))
    else:
        def terminate(signum, frame):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, terminate)
        supervise(args)
