"""Run two bounded native pressure comparisons independently of the client connection."""

import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "status.json"


def save(value):
    temporary = STATE.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(STATE)


def preflight(case):
    protocol = json.loads((case / "protocol.json").read_text())
    for name, expected in protocol["source_manifest"].items():
        actual = hashlib.sha256((case / "source" / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen source changed at {name!r}.")
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=10, check=True)
    devices = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True)
    rows = [row.split(",") for row in devices.stdout.splitlines()]
    (case / "physical-prelaunch.json").write_text(json.dumps({"at": time.time(), "processes": result.stdout, "gpus": rows}, indent=2))
    if result.stdout.strip() or len(rows) != 8 or any(float(r[2]) >= 64 or float(r[3]) != 0 for r in rows):
        return False
    with open("/tmp/psrl-vision-startup-optimized-20261130.lock", "a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
    return True


def main():
    plan = json.loads((ROOT / "plan.json").read_text())
    state = {"status": "preflight", "pid": os.getpid(), "started_at": time.time(), "completed": []}
    child = None
    deadline = time.monotonic() + plan["max_total_s"]
    try:
        for case_name in plan["cases"]:
            case = Path(case_name)
            state.update(active_case=case.name, status="waiting")
            save(state)
            wait_until = min(deadline, time.monotonic() + plan["wait_budget_s"])
            while not preflight(case):
                if time.monotonic() >= wait_until or (ROOT / "STOP").exists():
                    raise TimeoutError("Resource wait budget or stop condition reached.")
                time.sleep(30)
            if (ROOT / "STOP").exists():
                raise RuntimeError("Stop marker exists.")
            with (case / "launch.log").open("w") as log:
                child = subprocess.Popen(["bash", str(case / "launch.sh")], stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                state.update(status="running", child_pid=child.pid)
                save(state)
                while child.poll() is None:
                    if time.monotonic() >= deadline or (ROOT / "STOP").exists():
                        raise TimeoutError("Matrix deadline or stop condition reached.")
                    state["heartbeat_at"] = time.time()
                    save(state)
                    time.sleep(15)
                if child.returncode:
                    raise RuntimeError(f"Case {case.name!r} exited with {child.returncode!r}.")
            queue = json.loads((case / "queue.json").read_text())
            if queue["status"] != "complete":
                raise RuntimeError("Case did not finish its cleanup and source audit.")
            state["completed"].append(case.name)
            child = None
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                state["cleanup_pending"] = True
        state["finished_at"] = time.time()
        save(state)


if __name__ == "__main__":
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    main()
