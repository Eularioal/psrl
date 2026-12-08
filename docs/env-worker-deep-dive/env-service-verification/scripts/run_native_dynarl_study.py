"""Run bounded profiling and the native DynaRL versus complete Env matrix."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from native_dynarl_runtime import read_rows


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def build_profile(root):
    folder = root / "calibration/rlinf_dynamic/native-profile"
    files = [folder / "rollout-progress.jsonl", folder / "compute-actor.jsonl", folder / "compute-inference.jsonl"]
    observations = [row for path in files for row in read_rows(path)]
    coverage = {}
    for component, required in (("rollout", [1, 3]), ("actor", [1, 3]), ("inference", [1, 1])):
        rows = [row for row in observations if row["component"] == component]
        resources = [row["resources"] for row in rows]
        adequate = len(rows) >= 4 and min(resources) <= required[0] and max(resources) >= required[1]
        coverage[component] = {"count": len(rows), "resources": sorted(set(resources)), "adequate": adequate}
    record = {"observations": observations, "coverage": coverage,
              "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in files if p.exists()},
              "method": "Explicit local log-linear ridge regression, not the authors' unavailable fitted model"}
    save(root / "profile.json", record)
    if not all(row["adequate"] for row in coverage.values()):
        raise ValueError(f"Independent profiling has insufficient resource coverage: {coverage!r}.")


def verify_source(case):
    sys.path.insert(0, str(case / "source"))
    from experiment_source import manifest

    expected = json.loads((case / "protocol.json").read_text())["source_manifest"]
    actual = manifest(case / "source")
    changed = sorted(name for name in expected.keys() | actual.keys() if expected.get(name) != actual.get(name))
    if changed:
        raise ValueError(f"Frozen source changed: {changed!r}.")
    return {"unchanged": True, "file_count": len(actual)}


def summarize(root, state):
    sys.path.insert(0, str(root / "g48-2/source"))
    from audit_science_common_backend import audit
    from audit_science_native_dynamic import audit_arm

    result = {"status": state["status"], "cases": {}, "error": state.get("error"),
              "identity": "Native RLinf Algorithm 1 reconstruction versus complete Env scheduling on common training assets.",
              "limits": "Local predictor, TP=1 replicas, Algorithm 2 excluded. Native bridge replaces production SMG/NIXL."}
    calibration = root / "calibration/rlinf_dynamic"
    if (calibration / "status.json").exists():
        result["calibration"] = audit_arm(calibration)
    for name in ("g48-2", "g48-10"):
        case = root / name
        try:
            result["cases"][name] = audit(case)
            arm = case / "dynarl_native"
            decisions = read_rows(arm / "native-profile/decisions.jsonl")
            result["cases"][name]["paper_decisions"] = len(decisions)
            result["cases"][name]["paper_release_actions"] = sum(row["release"] > 0 for row in decisions)
        except Exception as error:
            result["cases"][name] = {"status": "audit_failed", "error": repr(error)}
    if (root / "profile.json").exists():
        result["profile_coverage"] = json.loads((root / "profile.json").read_text())["coverage"]
    save(root / "completed-summary.json", result)
    from summarize_native_dynarl import summarize as report

    report(root)


def run(root):
    state = {"status": "running", "started_at": time.time(), "pid": os.getpid(), "completed": []}
    child = None
    deadline = time.monotonic() + 43200
    try:
        for name in ("calibration", "g48-2", "g48-10"):
            if name == "g48-2":
                build_profile(root)
            case = root / name
            verify_source(case)
            state.update(active_case=name)
            with (case / "launch.log").open("w") as log:
                child = subprocess.Popen(["bash", str(case / "launch.sh")], stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                state["child_pid"] = child.pid
                while child.poll() is None:
                    state["heartbeat_at"] = time.time()
                    save(root / "status.json", state)
                    if time.monotonic() >= deadline or (root / "STOP").exists():
                        raise TimeoutError("Native study reached its deadline or stop marker.")
                    time.sleep(15)
                if child.returncode:
                    raise RuntimeError(f"Native study case {name!r} exited with {child.returncode!r}.")
                save(case / "source-final-audit.json", verify_source(case))
                state["completed"].append(name)
                child = None
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="failed", error=repr(error))
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                state["cleanup_pending"] = True
        state["finished_at"] = time.time()
        save(root / "status.json", state)
        summarize(root, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    run(parser.parse_args().root.resolve())
