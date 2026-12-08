"""Run a bounded calibration and native comparison, then save a completion audit."""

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
    observations = []
    files = [folder / "rollout-progress.jsonl", folder / "compute-actor.jsonl", folder / "compute-inference.jsonl"]
    for path in files:
        observations.extend(read_rows(path))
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


def summarize(root, state):
    sys.path.insert(0, str(root / "evaluation/source"))
    from audit_science_native_dynamic import audit_arm

    result = {"status": state["status"], "arms": {}, "error": state.get("error"),
              "identity": "Native RLinf controls and paper Algorithm 1 reconstruction. Fresh trajectory containers.",
              "limits": "Single GPU model replicas, fixed GPU tools, author migration boundaries. Algorithm 2 excluded."}
    calibration = root / "calibration/rlinf_dynamic"
    if (calibration / "status.json").exists():
        result["calibration"] = audit_arm(calibration)
        containers = [json.loads(p.read_text()) for p in (calibration / "episodes").glob("*/native-container.json")]
        result["calibration"].update(fresh_containers=len(containers),
                                     all_removed=bool(containers) and all("removed_at" in item for item in containers))
    if (root / "profile.json").exists():
        result["profile_coverage"] = json.loads((root / "profile.json").read_text())["coverage"]
    for name in ("rlinf_static", "rlinf_dynamic", "dynarl_native"):
        arm = root / "evaluation" / name
        if not (arm / "status.json").exists():
            result["arms"][name] = {"status": "not_started"}
            continue
        row = audit_arm(arm)
        if row.get("status") == "complete":
            containers = [json.loads(p.read_text()) for p in (arm / "episodes").glob("*/native-container.json")]
            row["fresh_containers"] = len(containers)
            row["all_removed"] = bool(containers) and all("removed_at" in item for item in containers)
            row["one_container_per_trajectory"] = len(containers) == row["trajectories"]
            decisions = read_rows(arm / "native-profile/decisions.jsonl")
            row["paper_decisions"] = len(decisions)
            row["paper_release_actions"] = sum(item["release"] > 0 for item in decisions)
        result["arms"][name] = row
    paper = result["arms"]["dynarl_native"]
    for reference in ("rlinf_static", "rlinf_dynamic"):
        base = result["arms"][reference]
        if paper.get("status") == base.get("status") == "complete":
            old, new = base["group_entry_to_cleanup_s"], paper["group_entry_to_cleanup_s"]
            result.setdefault("comparison", {})[reference] = {"paper_saved_s": old - new,
                                                               "paper_saved_pct": 100 * (old - new) / old}
    save(root / "completed-summary.json", result)


def run(root):
    state = {"status": "running", "started_at": time.time(), "pid": os.getpid(), "completed": []}
    child = None
    deadline = time.monotonic() + 14400
    try:
        for name in ("calibration", "evaluation"):
            case = root / name
            if name == "evaluation":
                build_profile(root)
            protocol = json.loads((case / "protocol.json").read_text())
            for filename, digest in protocol["source_manifest"].items():
                if hashlib.sha256((case / "source" / filename).read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Frozen source changed at {filename!r}.")
            with (case / "launch.log").open("w") as log:
                child = subprocess.Popen(["bash", str(case / "launch.sh")], stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                state.update(active_case=name, child_pid=child.pid)
                while child.poll() is None:
                    state["heartbeat_at"] = time.time()
                    save(root / "status.json", state)
                    if time.monotonic() >= deadline or (root / "STOP").exists():
                        raise TimeoutError("Native study reached its deadline or stop marker.")
                    time.sleep(15)
                if child.returncode:
                    raise RuntimeError(f"Native study case {name!r} exited with {child.returncode!r}.")
                changed = [filename for filename, digest in protocol["source_manifest"].items()
                           if hashlib.sha256((case / "source" / filename).read_bytes()).hexdigest() != digest]
                save(case / "source-final-audit.json", {"changed": changed, "unchanged": not changed})
                if changed:
                    raise ValueError("Frozen source changed during native execution.")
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
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                state["cleanup_pending"] = True
        state["finished_at"] = time.time()
        save(root / "status.json", state)
        summarize(root, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    run(parser.parse_args().root.resolve())
