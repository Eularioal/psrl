"""After the legacy matrix, calibrate once and validate a changed command cap."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from experiment_source import manifest, record_drift
from run_rlinf_science_dynamic import stop_process, write


def configure_validation(root, selected):
    protocol = json.loads((root / "protocol.json").read_text())
    for name in ("env_full", "command_static", "episode_static", "env_full_cap2"):
        path = root / name / "tools.json"
        settings = json.loads(path.read_text())
        settings["slots_per_gpu"] = 2 if name == "env_full_cap2" else selected
        write(path, settings)
    protocol["arms"] = ["env_full_cap2", "env_full", "command_static", "episode_static"]
    protocol["control"]["env_full"]["borrowed_commands_per_gpu"] = selected
    conditions = protocol["comparison_conditions"]
    conditions["common"]["dedicated_gpu_slots"] = "Per-arm, recorded below"
    conditions["env_full_cap2"] = dict(conditions["env_full"], dedicated_gpu_slots=2)
    for name in ("env_full", "command_static", "episode_static"):
        conditions[name]["dedicated_gpu_slots"] = selected
    conditions["episode_static"]["max_containers"] = 4 * selected
    conditions["optimization_scope"] = (
        "Legacy execution with all three new switches disabled. Env full cap2 is the contemporaneous reference. "
        "Selected cap applies equally to Episode/Command/full dedicated GPUs, and to borrowed GPUs in full. "
        "Resident inference sharing remains cap1. CPU/container budgets stay fixed."
    )
    conditions.pop("rlinf_dynamic", None)
    protocol["capacity_calibration"] = json.loads((root / "calibration/selection.json").read_text())
    write(root / "protocol.json", protocol)
    write(root / "selected-configurations.json", {
        name: json.loads((root / name / "tools.json").read_text()) for name in protocol["arms"]
    })


def run_child(command, log_path, budget):
    process = None
    try:
        with log_path.open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            code = process.wait(timeout=budget)
        if code:
            raise RuntimeError(f"Follow-up stage exited with {code}: {log_path!s}.")
    finally:
        stop_process(process)


def main(args):
    root = args.root.resolve()
    status = {"status": "waiting_legacy", "pid": os.getpid(), "started_at": time.time(),
              "wait_budget_s": 15000, "calibration_budget_s": 480,
              "validation_steps_per_arm": 2, "attempts_per_stage": 1}
    output = root / "followup-status.json"
    write(output, status)
    try:
        deadline = time.monotonic() + 15000
        while time.monotonic() < deadline:
            try:
                queue = json.loads((args.wait_root / "queue.json").read_text())
            except (OSError, ValueError):
                queue = {"status": "unknown"}
            if queue["status"] == "complete":
                break
            if queue["status"] == "failed":
                raise RuntimeError("Legacy experiment failed; calibration and validation remain unstarted.")
            time.sleep(30)
        else:
            raise TimeoutError("Bounded wait for legacy comparison expired.")
        drift_path = root / "source-drift-before-start.json"
        record_drift(root / "source-input-audit.json", drift_path)
        if json.loads(drift_path.read_text())["changed_since_preparation"]:
            raise RuntimeError("Application changed while queued; prepare a fresh comparison before starting GPUs.")
        harness = json.loads((root / "harness-input.json").read_text())
        changed = [name for name, digest in harness["files"].items()
                   if not (Path(harness["directory"]) / name).is_file()
                   or hashlib.sha256((Path(harness["directory"]) / name).read_bytes()).hexdigest() != digest]
        write(root / "harness-drift-before-start.json", {"changed": changed})
        if changed:
            raise RuntimeError("Experiment harness changed while queued; prepare fresh inputs before starting GPUs.")
        expected = json.loads((root / "protocol.json").read_text())["source_manifest"]
        if manifest(root / "source") != expected:
            raise RuntimeError("Prepared calibration source changed before execution.")
        status.update(status="calibrating", calibration_started_at=time.time())
        write(output, status)
        run_child([sys.executable, str(root / "source/calibrate_science_capacity.py"), "--root", str(root)],
                  root / "calibration.log", 540)
        selection = json.loads((root / "calibration/selection.json").read_text())
        if selection["status"] != "complete":
            status.update(status="inconclusive", reason="Calibration budget ended before a complete initial scan.")
            return
        if selection["selected"] == 2:
            status.update(status="complete",
                          reason="Calibration retained cap2; legacy ten-step arms validate this setting.")
            return
        configure_validation(root, selection["selected"])
        status.update(status="validating", selected=selection["selected"], validation_started_at=time.time())
        write(output, status)
        run_child(["bash", str(root / "validation-launch.sh")], root / "validation.log", 12000)
        status["status"] = "complete"
    except BaseException as error:
        status.update(status="failed", error=repr(error))
        raise
    finally:
        status["finished_at"] = time.time()
        write(output, status)


if __name__ == "__main__":
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--wait-root", required=True, type=Path)
    main(parser.parse_args())
