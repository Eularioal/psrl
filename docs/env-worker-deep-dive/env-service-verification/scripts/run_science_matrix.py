"""Run a bounded sequence of frozen Science comparisons with source and failure gates."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from experiment_source import manifest
from run_rlinf_science_dynamic import stop_process, write


def read_status(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def check_source(root):
    audit = json.loads((root / "source-input-audit.json").read_text())
    repo = Path(audit["repo"])
    actual = {f"{name}/{key}": value for name in audit["source_roots"]
              for key, value in manifest(repo / name).items()}
    expected = audit["input_manifest"]
    changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    write(root / "source-drift-before-start.json", {"changed": changed})
    if changed:
        raise ValueError(f"Application changed before a new comparison: {changed!r}.")
    expected = json.loads((root / "protocol.json").read_text())["source_manifest"]
    if expected != manifest(root / "source"):
        raise ValueError("Frozen source changed before a new comparison.")
    harness = json.loads((root / "harness-input.json").read_text())
    changed = [name for name, digest in harness["files"].items()
               if hashlib.sha256((Path(harness["directory"]) / name).read_bytes()).hexdigest() != digest]
    if changed:
        raise ValueError(f"Experiment harness changed before a new comparison: {changed!r}.")


def main(root):
    config = json.loads((root / "matrix.json").read_text())
    status = {"status": "running", "started_at": time.time(), "completed": []}
    deadline = time.monotonic() + config["max_total_s"]
    child = None
    index = 0
    try:
        for index, item in enumerate(config["cases"]):
            case = Path(item)
            status["active_case"] = case.name
            write(root / "matrix-status.json", status)
            if index != 0:
                check_source(case)
                with (case / "launch.log").open("w") as log:
                    child = subprocess.Popen(["bash", str(case / "launch.sh")],
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                if (root / "STOP").exists() or (case / "STOP").exists():
                    raise RuntimeError("The experiment stop marker is present.")
                if time.monotonic() >= deadline:
                    raise TimeoutError("The matrix reached its total time budget.")
                current = read_status(case / "queue.json")
                if current and current["status"] == "failed":
                    raise RuntimeError(f"Comparison {case.name!r} failed: {current!r}.")
                if current and current["status"] == "complete":
                    break
                if child is not None and child.poll() is not None:
                    raise RuntimeError(f"Comparison process exited before completion with {child.returncode!r}.")
                time.sleep(30)
            if child is not None:
                child.wait(timeout=30)
                child = None
            status["completed"].append(case.name)
            write(root / "matrix-status.json", status)
        status["status"] = "complete"
    except BaseException as error:
        status.update(status="failed", error=repr(error))
        raise
    finally:
        stop_process(child)
        if index == 0 and status["status"] == "failed":
            pid = config["first_pid"]
            try:
                command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
                if str(config["cases"][0]).encode() in command:
                    os.kill(pid, signal.SIGTERM)
            except (FileNotFoundError, ProcessLookupError):
                pass
        status["finished_at"] = time.time()
        write(root / "matrix-status.json", status)


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
