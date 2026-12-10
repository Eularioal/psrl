"""Observe progress in a separate process without controlling experiment lifetime."""

import argparse
import json
import time
from pathlib import Path


def read_progress(path):
    """Report unavailable telemetry explicitly and try again on the next observation."""
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("Progress must be a JSON object.")
        return value, None
    except (OSError, ValueError) as error:
        return {}, repr(error)


def observe(root):
    state, error = read_progress(root / "supervisor/status.json")
    queues = []
    paths = list(root.glob("calibration-*/queue.json"))
    paths += list((root / "supervisor/study").glob("*/queue.json"))
    for path in paths:
        queue, queue_error = read_progress(path)
        arm = path.parent / str(queue.get("active_arm"))
        control, control_error = read_progress(arm / "env-control.json")
        queues.append(dict(queue=str(path.parent.relative_to(root)), status=queue.get("status"),
                           active_arm=queue.get("active_arm"), completed=queue.get("completed", []),
                           trajectory_files=len(list((arm / "trajectories").glob("*.json"))),
                           controller_error=control.get("error"),
                           queue_read_error=queue_error, control_read_error=control_error))
    return dict(at=time.time(), supervisor_status=state.get("status"),
                supervisor_error=state.get("error"), supervisor_read_error=error, queues=queues)


def main(args):
    if args.budget_s <= 0 or args.interval_s <= 0:
        raise ValueError("Observation budgets must be positive.")
    deadline = time.monotonic() + args.budget_s
    while time.monotonic() < deadline:
        value = observe(args.root)
        with (args.root / "observations.jsonl").open("a") as log:
            log.write(json.dumps(value) + "\n")
        temporary = args.root / "observation-status.tmp"
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(args.root / "observation-status.json")
        if value["supervisor_status"] in ("complete", "stopped", "failed"):
            break
        time.sleep(min(args.interval_s, max(0, deadline - time.monotonic())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--budget-s", type=int, default=25200)
    parser.add_argument("--interval-s", type=int, default=60)
    main(parser.parse_args())
