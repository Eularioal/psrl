"""Run bounded real Science trajectories with the original RLinf scheduler."""

import argparse
import asyncio
import fcntl
import json
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sample():
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True, timeout=10,
    )
    devices = [line.split(",") for line in rows.splitlines()]
    return {"at": time.time(), "processes": processes.splitlines(), "devices": devices,
            "idle": not processes.strip() and len(devices) == 8
            and all(float(row[2]) < 64 and float(row[3]) == 0 for row in devices)}


def stop_process(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=35)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)


def audit_training(log, expected_steps=2, minibatches=4):
    decoder = json.JSONDecoder()
    records = [decoder.raw_decode(part)[0] for part in log.split("SCIENCE_STEP_AUDIT=")[1:]]
    if [record["step"] for record in records] != list(range(1, expected_steps + 1)):
        raise ValueError("Science training did not report all policy steps.")
    for record in records:
        metrics = record["training"]
        if len(metrics) != minibatches:
            raise ValueError("Science training reported a different minibatch count.")
        for row in metrics:
            if row.get("actor/update_success") != 1 or not math.isfinite(row.get("actor/grad_norm", math.nan)):
                raise ValueError("Science optimizer update failed or produced a nonfinite gradient.")
    return {"steps": expected_steps, "optimizer_updates": expected_steps * minibatches, "records": records}


def tools_main(config):
    import ray

    settings = json.loads(config.read_text())
    os.environ.pop("RAY_ADDRESS", None)
    os.environ["PSRL_RLINF_NODE_GPU_BUDGET"] = "8"
    ray_dir = "/tmp/st-" + uuid.uuid4().hex[:8]
    os.environ["RAY_TMPDIR"] = ray_dir
    context = ray.init(address="local", _node_ip_address=settings["node_ip"], _temp_dir=ray_dir,
                       num_gpus=8, num_cpus=24, include_dashboard=False)
    service = None
    try:
        service = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--serve", str(config)],
            env=dict(os.environ, RAY_ADDRESS=context.address_info["gcs_address"]), start_new_session=True,
        )
        code = service.wait()
        if code:
            raise RuntimeError(f"The tool service exited with status {code!r}.")
    finally:
        stop_process(service)
        ray.shutdown()


def run_arm(root, name):
    import ray

    arm = root / name
    settings = json.loads((arm / "tools.json").read_text())
    protocol = json.loads((root / "protocol.json").read_text())
    budget = protocol["max_arm_s"]
    status = {"arm": name, "started_at": time.time(), "status": "preflight", "pid": os.getpid()}
    status_file = arm / "status.json"
    write(status_file, status)
    before = sample()
    write(arm / "preflight-gpu.json", before)
    if not before["idle"]:
        raise RuntimeError("The node has external GPU work.")
    subprocess.run(["docker", "info"], timeout=10, check=True, capture_output=True)
    subprocess.run(["docker", "image", "inspect", settings["image"]], timeout=10, check=True, capture_output=True)
    tools_process = child = None
    tool_log = model_log = None
    ray_dir = "/tmp/sd-" + uuid.uuid4().hex[:8]
    os.environ["RAY_TMPDIR"] = ray_dir
    os.environ["PSRL_RLINF_NODE_GPU_BUDGET"] = "4"
    os.environ.pop("RAY_ADDRESS", None)
    staged = None
    try:
        if settings.get("local_tf"):
            import tempfile

            staged = tempfile.TemporaryDirectory(prefix="psrl-tf-", dir="/tmp")
            directory = Path(staged.name) / "lib"
            record = subprocess.check_output(
                [settings["python"], "-B", str(root / "source/science_tf_local.py"), str(directory)],
                text=True, timeout=120,
            )
            write(arm / "tf-stage.json", dict(json.loads(record), directory=str(directory)))
        context = ray.init(address="local", _node_ip_address=settings["node_ip"], _temp_dir=ray_dir,
                           num_gpus=4, num_cpus=32, include_dashboard=False)
        nodes = [n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]]
        if nodes != [settings["node_ip"]]:
            raise RuntimeError(f"Unexpected training Ray nodes {nodes!r}.")
        env = dict(os.environ, RAY_ADDRESS=context.address_info["gcs_address"])
        tool_log = (arm / "tools.log").open("w")
        tool_command = [sys.executable, str(Path(__file__).resolve()), "--tools", str(arm / "tools.json")]
        tool_env = env
        if settings.get("backend") == "env":
            tool_command = [settings["python"], str(root / "source/science_env_service.py"), str(arm / "tools.json")]
            tool_env = dict(env, PYTHONPATH=str(root / "source"))
            tool_env.pop("RAY_ADDRESS", None)
        tools_process = subprocess.Popen(
            tool_command, env=tool_env, stdout=tool_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        model_log = (arm / "driver.log").open("w")
        child = subprocess.Popen(
            ["timeout", "-k", "20", str(budget - 150), sys.executable, "-u",
             str(root / "source/rlinf-author/examples/reasoning/main_grpo.py"),
             "--config-path", str(arm), "--config-name", "config"],
            cwd=root, env=env, stdout=model_log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        status.update(status="running", child_pid=child.pid, tools_pid=tools_process.pid,
                      ray_address=context.address_info["gcs_address"])
        with (arm / "gpu.jsonl").open("w") as telemetry:
            while child.poll() is None:
                status["heartbeat_at"] = time.time()
                write(status_file, status)
                if tools_process.poll() is not None:
                    raise RuntimeError("The Science tool service exited before training.")
                if time.time() - status["started_at"] > 300 and not (arm / "rlinf-tool-workers.json").exists():
                    raise TimeoutError("The Science tool service did not become ready within five minutes.")
                if time.time() - status["started_at"] > budget:
                    raise TimeoutError("The Science arm exceeded its complete job budget.")
                try:
                    telemetry.write(json.dumps(sample()) + "\n")
                    telemetry.flush()
                except (OSError, subprocess.SubprocessError) as error:
                    telemetry.write(json.dumps({"at": time.time(), "missing": repr(error)}) + "\n")
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
        status["exit_code"] = child.returncode
        if child.returncode:
            raise RuntimeError(f"Science training exited with status {child.returncode!r}.")
        training = audit_training((arm / "driver.log").read_text(errors="replace"), protocol["steps"])
        write(arm / "training-audit.json", training)
        trajectories = [json.loads(p.read_text()) for p in (arm / "trajectories").glob("*.json")]
        if (len(trajectories) != protocol["expected"]["trajectories"]
                or any(len(t["tools"]) != 2 or t["model_requests"] != 3 for t in trajectories)):
            raise RuntimeError("Science completed a different trajectory workload.")
        status.update(status="completed_workload", trajectories=len(trajectories),
                      commands=sum(len(t["tools"]) for t in trajectories),
                      model_requests=sum(t["model_requests"] for t in trajectories),
                      steps=training["steps"], optimizer_updates=training["optimizer_updates"])
    except BaseException as error:
        status.update(status="failed", error=repr(error))
        write(status_file, status)
        raise
    finally:
        stop_process(child)
        stop_process(tools_process)
        if tool_log:
            tool_log.close()
        if model_log:
            model_log.close()
        ids = []
        for label in ("external.rlinf.study", "external.psrl.study"):
            ids += subprocess.check_output(
                ["docker", "ps", "-aq", "--filter", f"label={label}={settings['tag']}"], text=True, timeout=10,
            ).split()
        if ids:
            subprocess.run(["docker", "rm", "-f", *ids], timeout=30, check=True, capture_output=True)
        ray.shutdown()
        if staged is not None:
            staged.cleanup()
            status["local_removed"] = not Path(staged.name).exists()
        final = None
        for _ in range(30):
            try:
                final = sample()
                if final["idle"]:
                    break
            except (OSError, subprocess.SubprocessError) as error:
                final = {"idle": False, "missing": repr(error)}
            time.sleep(1)
        write(arm / "gpu-release.json", final)
        status.update(finished_at=time.time(), physical_release=final["idle"])
        if status["status"] == "completed_workload" and final["idle"]:
            status["status"] = "complete"
        write(status_file, status)
    if status["status"] != "complete":
        raise RuntimeError("The experiment did not complete physical cleanup.")


def queue_preflight(root):
    """Save the resource observation before deciding whether the queue can start."""
    before = sample()
    write(root / "queue-preflight-gpu.json", before)
    if not before["idle"]:
        raise RuntimeError("Node resource preflight did not pass. See queue-preflight-gpu.json.")


def main(args):
    if args.serve:
        from rlinf_vision_pool import serve

        asyncio.run(serve(json.loads(args.serve.read_text())))
        return
    if args.tools:
        tools_main(args.tools)
        return
    root = args.root.resolve()
    for arm in args.arms:
        for filename in ("tools.json", "config.yaml"):
            if not (root / arm / filename).is_file():
                raise ValueError(f"Experiment preparation is incomplete for {arm!r}: {filename!r}.")
    queue = {"status": "running", "started_at": time.time(), "pid": os.getpid(), "completed": []}
    lock_path = Path("/tmp/psrl-vision-startup-optimized-20261130.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            queue_preflight(root)
            subprocess.run([sys.executable, str(root / "poll-runtime.py"), "prepare"], check=True, timeout=150)
            for arm in args.arms:
                queue["active_arm"] = arm
                write(root / "queue.json", queue)
                run_arm(root, arm)
                queue["completed"].append(arm)
            if (root / "source/audit_science_common_backend.py").exists():
                subprocess.run([sys.executable, str(root / "source/audit_science_common_backend.py"), str(root)],
                               check=True, timeout=90)
                from experiment_source import manifest

                expected = json.loads((root / "protocol.json").read_text())["source_manifest"]
                actual = manifest(root / "source")
                changed = sorted(key for key in expected.keys() | actual.keys()
                                 if expected.get(key) != actual.get(key))
                write(root / "source-final-audit.json", {"changed": changed, "unchanged": not changed,
                                                        "file_count": len(expected)})
                if changed:
                    raise ValueError("Frozen source changed during the comparison.")
            queue["status"] = "complete"
        except BaseException as error:
            queue.update(status="failed", error=repr(error))
            raise
        finally:
            subprocess.run([sys.executable, str(root / "poll-runtime.py"), "cleanup"], check=False, timeout=90)
            queue["finished_at"] = time.time()
            write(root / "queue.json", queue)


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--tools", type=Path)
    parser.add_argument("--serve", type=Path)
    parser.add_argument("--arms", nargs="+", default=["rlinf_dynamic", "rlinf_static"])
    main(parser.parse_args())
