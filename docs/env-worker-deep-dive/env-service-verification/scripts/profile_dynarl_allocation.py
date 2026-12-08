"""Build a DynaRL capacity prior from separate completed Command static calibrations."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def busy_rate(intervals, minimum_active):
    """Count completions during intervals with at least one outstanding operation per GPU."""
    events = defaultdict(lambda: [0, 0])
    for start, end in intervals:
        if not (math.isfinite(start) and math.isfinite(end) and end > start):
            raise ValueError("Invalid calibration interval.")
        events[start][0] += 1
        events[end][1] += 1
    active, duration, completed, previous = 0, 0.0, 0, min(events)
    for now, (starts, ends) in sorted(events.items()):
        if active >= minimum_active:
            duration += now - previous
            completed += ends
        active += starts - ends
        previous = now
    if not completed or not duration:
        raise ValueError("Calibration has no completed work in busy intervals.")
    return {"duration_s": duration, "completed": completed, "operations_per_s": completed / duration}


def read_calibration(case):
    protocol = json.loads((case / "protocol.json").read_text())
    arm = case / "command_static"
    record = json.loads((arm / "fixed/status.json").read_text())
    design = json.loads((arm / "design.json").read_text())
    if record.get("exit_code") != 0 or record.get("physical_release_verified") is not True:
        raise ValueError(f"Calibration did not finish and release resources at {str(case)!r}.")
    comparison = json.loads((case / "comparison.json").read_text())["arms"]["command_static"]
    if not comparison.get("complete_workload") or comparison.get("work") != protocol["expected"]:
        raise ValueError(f"Calibration did not verify the expected workload at {str(case)!r}.")
    model, environment = [], []
    counts = set()
    source = hashlib.sha256()
    for path in sorted((arm / "fixed/episodes").glob("*/episode.json")):
        raw = path.read_bytes()
        source.update(hashlib.sha256(raw).digest())
        row = json.loads(raw)
        if row["status"] != "complete":
            raise ValueError(f"Unfinished calibration episode at {str(path)!r}.")
        counts.add((len(row["queries"]), len(row["commands"])))
        model.extend((item["started_at"], item["finished_at"]) for item in row["queries"])
        for item in row["commands"]:
            admission = item["admission"]
            if admission["reservation_mode"] != "command" or not admission["capacity_released"]:
                raise ValueError(f"Calibration needs confirmed command return at {str(path)!r}.")
            environment.append((admission["admitted_at"], admission["released_at"]))
    expected = protocol["expected"]
    if (
        len(counts) != 1
        or len(model) != expected["requests"]
        or len(environment) != expected["commands"]
        or expected["trajectories"] * counts.copy().pop()[0] != len(model)
    ):
        raise ValueError("Calibration traces differ from the frozen workload.")
    requests, commands = counts.pop()
    layout = protocol["gpu_layout"]
    replicas, cards = len(layout["rollout"]), len(layout["dedicated_environment"])
    return {
        "node": design["args"]["node_ip"],
        "model": protocol["model"],
        "tasks_sha256": protocol["tasks_sha256"],
        "dedicated_cap": protocol["dedicated_cap"],
        "dedicated_gpu_budget_mib": protocol.get("dedicated_gpu_budget_mib", 16384),
        "source_manifest_sha256": hashlib.sha256((arm / "source-manifest.json").read_bytes()).hexdigest(),
        "inference_replicas": replicas,
        "environment_gpus": cards,
        "requests_per_trajectory": requests,
        "commands_per_trajectory": commands,
        "model_observation": busy_rate(model, replicas),
        "environment_observation": busy_rate(environment, cards),
        "trace_sha256": source.hexdigest(),
        "case": case.name,
    }


def build_profile(cases):
    rows = sorted(map(read_calibration, cases), key=lambda row: row["inference_replicas"])
    reference = rows[0]
    for field in (
        "node",
        "model",
        "tasks_sha256",
        "source_manifest_sha256",
        "dedicated_cap",
        "dedicated_gpu_budget_mib",
        "requests_per_trajectory",
        "commands_per_trajectory",
    ):
        if any(row[field] != reference[field] for row in rows):
            raise ValueError(f"Calibration runs differ in {field!r}.")
    if [row["inference_replicas"] for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Provide one calibration run for each inference replica count starting at one.")
    environment_cards = [row["environment_gpus"] for row in reversed(rows)]
    base = environment_cards[0]
    if environment_cards != list(range(base, base + len(rows))):
        raise ValueError("Calibration must trade one environment card per inference replica.")
    # Keep the profile portable. The input locations are supplied by the calibration command.
    for row in rows:
        del row["node"]
    return {
        "initial_environment_gpus": base,
        "model_requests_per_trajectory": reference["requests_per_trajectory"],
        "gpu_commands_per_trajectory": reference["commands_per_trajectory"],
        "model_requests_per_s": [row["model_observation"]["operations_per_s"] for row in rows],
        "environment_commands_per_s": [row["environment_observation"]["operations_per_s"] for row in reversed(rows)],
        "calibration": {
            "method": "Completion rate during intervals with at least one outstanding operation per card.",
            "runs": rows,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile = build_profile(args.cases)
    with args.output.open("x") as output:
        json.dump(profile, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
