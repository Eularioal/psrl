"""Trace one CPU preparation process while matched peers import concurrently; owns its Docker resources."""

import argparse
import concurrent.futures
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def run(args):
    root = args.root.resolve()
    config = json.loads((root / "settings.json").read_text())
    local = Path(config["local"])
    local.mkdir(exist_ok=False)
    names = []
    started = time.monotonic()
    deadline = started + 600
    report = {"status": "preflight", "started_at": time.time(), "budget_s": 600,
              "gpu_commands": 0, "policy_steps": 0, "rounds": []}
    env = dict(os.environ, DOCKER_HOST="unix:///tmp/psrl-vision-docker-20261129/docker.sock")
    env.pop("DOCKER_CONTEXT", None)

    def command(values, timeout=30):
        return subprocess.run(values, env=env, check=True, capture_output=True, text=True, timeout=timeout)

    def host_state():
        from probe_science_cpu_prepare import snapshot

        data = {"driver_cpu_snapshot": snapshot()}
        for path in ("/proc/pressure/cpu", "/proc/pressure/memory", "/proc/pressure/io", "/proc/stat"):
            try:
                data[path] = Path(path).read_text()
            except OSError as error:
                data[path] = {"error": str(error)}
        return data

    def execute(index, label):
        benchmark = ("imageClassificationCifar10", "imageCaptioningCOCO")[index % 2]
        output = f"/probe/{label}-{index}.json"
        result = command(["docker", "exec", names[index], config["python"],
                          "/study/probe_science_cpu_prepare.py", "--output", output,
                          "--benchmark", benchmark, "--gate", f"/probe/{label}.go"], timeout=75)
        data = json.loads((local / f"{label}-{index}.json").read_text())
        data["container"] = names[index]
        data["driver_stdout"] = result.stdout
        return data

    with Path("/tmp/psrl-vision-startup-optimized-20261130.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.path.insert(0, str(root / "source"))
        from run_rlinf_science_dynamic import sample

        before = sample()
        save(root / "preflight.json", before)
        if not before["idle"]:
            raise RuntimeError("CPU attribution requires an idle node and the experiment startup lock.")
        try:
            command([sys.executable, str(root / "poll-runtime.py"), "prepare"], timeout=100)
            for i in range(16):
                name = f"{config['tag']}-{i}"
                names.append(name)
                argv = ["docker", "run", "-d", "--name", name, "--network", "none", "--cpus", "2",
                        "--memory", "8g", "--label", f"external.psrl.study={config['tag']}",
                        "-v", f"{root / 'source'}:/study:ro", "-v", f"{local}:/probe:rw",
                        "-v", f"{config['data']}:/benchmark:ro", "-v", f"{config['bootstrap']}:/bootstrap:ro",
                        "-e", "PYTHONPATH=/bootstrap", "-e", "OMP_NUM_THREADS=2", "-e", "MKL_NUM_THREADS=2",
                        "-e", "OPENBLAS_NUM_THREADS=1", "-e", "HF_HUB_OFFLINE=1"]
                python = Path(config["python"])
                for prefix in dict.fromkeys((python.parent.parent, python.resolve().parent.parent)):
                    argv += ["-v", f"{prefix}:{prefix}:ro"]
                command([*argv, "--entrypoint", "sleep", config["image"], "600"])
            save(root / "container-inspect.json", json.loads(command(["docker", "inspect", *names]).stdout))
            report["status"] = "running"
            save(root / "status.json", report)
            for index, (parallel, cpus) in enumerate([(8, 2), (16, 2)]):
                if time.monotonic() + 90 > deadline:
                    raise TimeoutError("Bounded CPU attribution budget ended before the next round.")
                command(["docker", "update", "--cpus", str(cpus), *names])
                label = f"round-{index}-p{parallel}-cpu{cpus}"
                start = time.monotonic()
                host_before = host_state()
                with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as executor:
                    futures = [executor.submit(execute, i, label) for i in range(parallel)]
                    ready_deadline = time.monotonic() + 30
                    while len(list(local.glob(f"{label}-*.json.ready"))) < parallel:
                        if time.monotonic() > ready_deadline:
                            raise TimeoutError("Trace peers did not reach the common gate.")
                        time.sleep(0.05)
                    top = command(["docker", "top", names[0], "-eo", "pid,args"]).stdout
                    pids = [line.split()[0] for line in top.splitlines()
                            if "/study/probe_science_cpu_prepare.py" in line]
                    if len(pids) != 1:
                        raise RuntimeError(f"Ambiguous trace target: {top}")
                    trace_path = local / f"{label}.strace"
                    with (local / f"{label}.strace.stderr").open("w") as trace_err:
                        tracer = subprocess.Popen(["strace", "-f", "-tt", "-T", "-s", "200",
                                                   "-o", str(trace_path), "-p", pids[0]], stderr=trace_err)
                        try:
                            attach_deadline = time.monotonic() + 5
                            while True:
                                status = Path(f"/proc/{pids[0]}/status").read_text()
                                if f"TracerPid:\t{tracer.pid}\n" in status:
                                    break
                                if tracer.poll() is not None or time.monotonic() > attach_deadline:
                                    raise RuntimeError("Trace attachment failed.")
                                time.sleep(0.02)
                            (local / f"{label}.go").touch()
                            rows = [future.result() for future in futures]
                            tracer.wait(timeout=10)
                        finally:
                            if tracer.poll() is None:
                                tracer.terminate()
                                tracer.wait(timeout=5)
                record = {"parallel": parallel, "cpu_quota": cpus, "commands": rows,
                          "batch_s": time.monotonic() - start, "host_before": host_before,
                          "host_after": host_state()}
                save(root / f"{label}.json", record)
                report["rounds"].append({"file": label + ".json", "batch_s": record["batch_s"]})
                save(root / "status.json", report)
            report["status"] = "complete"
        except BaseException as error:
            report.update(status="failed", error=repr(error))
            raise
        finally:
            if names:
                subprocess.run(["docker", "rm", "-f", *names], env=env, capture_output=True, timeout=45)
            remaining = command(["docker", "ps", "-aq", "--filter", f"label=external.psrl.study={config['tag']}"])
            report["containers_released"] = not remaining.stdout.strip()
            subprocess.run([sys.executable, str(root / "poll-runtime.py"), "cleanup"], env=env, timeout=45)
            report.update(finished_at=time.time(), total_s=time.monotonic()-started, final_gpu=sample())
            save(root / "status.json", report)
            shutil.copytree(local, root / "raw-local", dirs_exist_ok=True)
            if not report["containers_released"] or not report["final_gpu"]["idle"]:
                raise RuntimeError("CPU attribution cleanup requires inspection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    run(args)
