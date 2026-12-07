"""Launch one prepared tool comparison after a bounded continuous idle observation."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def sample():
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).splitlines()
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    ).strip()
    parsed = [line.split(",") for line in rows]
    idle = bool(parsed) and not processes and all(float(row[2]) < 64 and float(row[3]) == 0 for row in parsed)
    return {"idle": idle, "gpus": rows, "processes": processes}


def main(args):
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    since = None
    previous = None
    status = args.output / "guard-status.json"
    if status.exists():
        last = json.loads(status.read_text())
        if last.get("status") == "observing" and last.get("idle") and time.time() - last["at"] < 90:
            since = time.monotonic() - (time.time() - last["at"] + last.get("idle_seconds", 0))
            previous = time.monotonic() - (time.time() - last["at"])
    with Path("/tmp/psrl-vision-startup-optimized-20261130.lock").open("a+") as lock:
        while time.monotonic() - started < args.wait_seconds:
            if (args.output / "STOP").exists():
                break
            row = {"at": time.time()}
            acquired = False
            try:
                row.update(sample())
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                now = time.monotonic()
                if previous is not None and now - previous > 90:
                    since = None
                previous = now
                since = (since if since is not None else now) if row["idle"] else None
                row["idle_seconds"] = 0 if since is None else now - since
                row["status"] = "observing"
                if row["idle"] and row["idle_seconds"] >= args.idle_seconds and (args.output / "READY").exists():
                    launch = args.output / "launch.sh"
                    if not launch.is_file():
                        raise RuntimeError("Prepared launch script is missing.")
                    row["status"] = "launching"
                    lock.seek(0)
                    lock.truncate()
                    lock.write(json.dumps({"pid": os.getpid(), "root": str(args.output), "status": "running",
                                           "started_at": time.time(), "stop_file": str(args.output / "STOP")}))
                    lock.flush()
                    (args.output / "guard-status.json").write_text(json.dumps(row, indent=2))
                    with (args.output / "batch.log").open("a") as stream:
                        process = subprocess.Popen(
                            ["bash", str(launch)],
                            stdin=subprocess.DEVNULL,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        deadline = time.monotonic() + 3600
                        try:
                            while process.poll() is None:
                                if (args.output / "STOP").exists() or time.monotonic() >= deadline:
                                    raise TimeoutError("Tool comparison reached STOP or its deadline.")
                                time.sleep(10)
                        except BaseException as error:
                            os.killpg(process.pid, signal.SIGTERM)
                            try:
                                process.wait(timeout=60)
                            except subprocess.TimeoutExpired:
                                os.killpg(process.pid, signal.SIGKILL)
                                process.wait(timeout=10)
                            row["error"] = repr(error)
                    row.update(status="finished", returncode=process.returncode, finished_at=time.time())
                    (args.output / "guard-status.json").write_text(json.dumps(row, indent=2))
                    return
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                since = None
                row.update(status="blocked", error=repr(error))
            finally:
                if acquired:
                    fcntl.flock(lock, fcntl.LOCK_UN)
            with (args.output / "idle-observations.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            (args.output / "guard-status.json").write_text(json.dumps(row, indent=2))
            time.sleep(60)
    (args.output / "guard-status.json").write_text(json.dumps({"status": "stopped", "at": time.time()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--idle-seconds", type=float, default=0)
    parser.add_argument("--wait-seconds", type=float, default=7200)
    args = parser.parse_args()
    (args.output).mkdir(parents=True, exist_ok=True)
    (args.output / "guard.pid").write_text(str(os.getpid()))
    main(args)
