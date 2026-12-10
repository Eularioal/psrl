"""Observe author-policy validation without controlling or cancelling GPU jobs."""

import argparse
import json
import time
from pathlib import Path

from observe_rollout_resource_study import read_progress


def observe(root, stages):
    state, error = read_progress(root / "status.json")
    rows = []
    for folder in stages:
        queue, queue_error = read_progress(folder / "queue.json")
        name = queue.get("active_arm")
        row = dict(folder=str(folder), state=queue.get("status"), active_arm=name,
                   completed=queue.get("completed", []), read_error=queue_error)
        if name:
            arm = folder / name
            progress, progress_error = read_progress(arm / "status.json")
            pool, pool_error = read_progress(arm / "pool-events.json")
            control, control_error = read_progress(arm / "env-control.json")
            row.update(arm_status=progress.get("status"), arm_error=progress.get("error"),
                       controller_error=control.get("error"),
                       trajectories=len(list((arm / "trajectories").glob("*.json"))),
                       commands=sum(e.get("event") == "command" for e in pool.get("events", [])),
                       physical_release=progress.get("physical_release"),
                       telemetry_errors=[e for e in (progress_error, pool_error, control_error) if e])
        rows.append(row)
    return dict(at=time.time(), supervisor_status=state.get("status"), supervisor_error=state.get("error"),
                supervisor_read_error=error, stages=rows)


def main(args):
    stages = args.stages or [args.integration, args.calibration, args.root / "comparison"]
    if any(stage is None for stage in stages):
        raise ValueError("Provide explicit stages or both integration and calibration roots.")
    deadline = time.monotonic() + args.budget_s
    while time.monotonic() < deadline:
        if not args.root.is_dir():
            time.sleep(1)
            continue
        value = observe(args.root, stages)
        with (args.root / "observations.jsonl").open("a") as stream:
            stream.write(json.dumps(value) + "\n")
        temporary = args.root / "observation-status.tmp"
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(args.root / "observation-status.json")
        if value["supervisor_status"] in ("complete", "failed", "stopped"):
            return
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--integration", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--stages", type=Path, nargs="+")
    parser.add_argument("--budget-s", type=float, default=12600)
    main(parser.parse_args())
