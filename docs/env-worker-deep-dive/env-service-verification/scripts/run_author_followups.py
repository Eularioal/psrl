"""Run prepared long comparisons after accepted short runs and physical GPU release."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from experiment_source import manifest
from observe_rollout_resource_study import read_progress
from run_rlinf_science_dynamic import sample, write


def validate_short(short, long):
    """Require complete workload and cleanup with the same measured execution contract."""
    short_protocol = json.loads((short / "protocol.json").read_text())
    long_protocol = json.loads((long / "protocol.json").read_text())
    queue = json.loads((short / "queue.json").read_text())
    result = json.loads((short / "common-comparison.json").read_text())
    if queue["status"] != "complete" or result["status"] != "complete":
        raise ValueError("The short comparison did not finish and pass acceptance.")
    for key in ("arms", "workload", "benchmarks", "groups_per_step", "trajectories_per_group",
                "dataset_selections", "author_policy_files", "comparison_conditions"):
        if short_protocol[key] != long_protocol[key]:
            raise ValueError(f"The long comparison changed the short comparison condition {key!r}.")
    if short_protocol["steps"] != 2 or long_protocol["steps"] != 10:
        raise ValueError("Follow-up requires an accepted two-step run and a prepared ten-step run.")
    for key, value in short_protocol["expected"].items():
        if long_protocol["expected"][key] != 5 * value:
            raise ValueError("Long comparison workload must be five times the accepted short workload.")
    for root, protocol in ((short, short_protocol), (long, long_protocol)):
        if manifest(root / "source") != protocol["source_manifest"]:
            raise ValueError(f"Frozen execution source changed in {str(root)!r}.")
    contracts = []
    for protocol in (short_protocol, long_protocol):
        contract = dict(protocol["profile_contract"])
        contract["runtime_source"] = {key: value for key, value in contract["runtime_source"].items()
                                      if key != "audit_science_common_backend.py"}
        contracts.append(contract)
    if contracts[0] != contracts[1]:
        raise ValueError("The long execution contract differs from the accepted short run.")
    for name in long_protocol["arms"]:
        status = json.loads((short / name / "status.json").read_text())
        row = result["arms"][name]
        if (status["status"] != "complete" or status["exit_code"] != 0
                or not status["physical_release"] or row["status"] != "complete"
                or not row["physical_release"]):
            raise ValueError(f"Short comparison cleanup is not complete for {name!r}.")
        if row["steps"] != 2 or row["gpu_commands"] != short_protocol["expected"]["commands"]:
            raise ValueError(f"Short comparison workload is incomplete for {name!r}.")
    return {"accepted": True, "short": str(short), "long": str(long), "at": time.time()}


def idle_and_unlocked():
    observed = sample()
    with Path("/tmp/psrl-vision-startup-optimized-20261130.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            observed["startup_lock_available"] = True
        except BlockingIOError:
            observed["startup_lock_available"] = False
    return observed


def main(root):
    plan = json.loads((root / "plan.json").read_text())
    if (root / "status.json").exists():
        raise ValueError("Follow-up already has execution evidence. Prepare a new attempt.")
    state = dict(status="waiting", started_at=time.time(), pid=os.getpid(), completed=[], retry_budget=0)
    child = None
    deadline = time.monotonic() + plan["max_total_s"]

    def check():
        state["heartbeat_at"] = time.time()
        write(root / "status.json", state)
        if (root / "STOP").exists():
            raise KeyboardInterrupt
        if time.monotonic() >= deadline:
            raise TimeoutError("Follow-up reached its total execution budget.")

    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        wait_deadline = time.monotonic() + plan["wait_s"]
        while True:
            check()
            prerequisite, error = read_progress(Path(plan["prerequisite"]) / "status.json")
            state.update(prerequisite_status=prerequisite.get("status"), prerequisite_read_error=error)
            if prerequisite.get("status") == "complete":
                break
            if prerequisite.get("status") in ("failed", "stopped"):
                raise RuntimeError("Prerequisite failed. Long comparisons remain unstarted.")
            if time.monotonic() >= wait_deadline:
                raise TimeoutError("Prerequisite did not finish within the waiting budget.")
            time.sleep(15)
        for entry in plan["queues"]:
            case, short = Path(entry["root"]), Path(entry["short"])
            state.update(status="validating", active_case=str(case))
            check()
            write(case / "short-to-long-acceptance.json", validate_short(short, case))
            if (case / "queue.json").exists():
                raise ValueError("The long comparison already has execution evidence.")
            idle_deadline = time.monotonic() + plan["idle_wait_s"]
            while True:
                state["status"] = "waiting_for_idle_node"
                check()
                try:
                    observed = idle_and_unlocked()
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    observed = dict(at=time.time(), idle=False, error=repr(error))
                write(case / "launch-node-check.json", observed)
                if observed["idle"] and observed.get("startup_lock_available"):
                    break
                if time.monotonic() >= idle_deadline:
                    raise TimeoutError("Node or startup lock remained occupied.")
                time.sleep(15)
            protocol = json.loads((case / "protocol.json").read_text())
            case_deadline = min(deadline, time.monotonic() + protocol["max_queue_s"])
            with (case / "supervisor.log").open("w") as log:
                child = subprocess.Popen(["bash", str(case / "launch.sh")], stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                state.update(status="running", child_pid=child.pid)
                while child.poll() is None:
                    check()
                    if time.monotonic() >= case_deadline:
                        raise TimeoutError("A long comparison exceeded its queue budget.")
                    try:
                        child.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        pass
                if child.returncode:
                    raise RuntimeError(f"Long comparison exited with {child.returncode!r}.")
            result = json.loads((case / "common-comparison.json").read_text())
            queue = json.loads((case / "queue.json").read_text())
            if result["status"] != "complete" or queue["status"] != "complete":
                raise ValueError("Long comparison did not pass workload and physical cleanup acceptance.")
            state["completed"].append(str(case))
            child = None
        state["status"] = "complete"
    except BaseException as error:
        state.update(status="stopped" if isinstance(error, KeyboardInterrupt) else "failed", error=repr(error))
        raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=180)
            except subprocess.TimeoutExpired:
                state["cleanup_pending"] = True
        state["finished_at"] = time.time()
        write(root / "status.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root.resolve())
