"""Compare published borrowing rules on the same completed Science tool traces."""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from replay_partition_batches import (
    HEADROOM_GIB,
    POLICY,
    POOL_MEMORY_GIB,
    SLEEP_S,
    TICK_S,
    WAKE_AND_SYNC_S,
    Replay,
    Scenario,
)

ARMS = {
    "episode_static": ("episode_static", "full"),
    "command_static": ("command_static", "full"),
    "sharing_only": ("command_sharing", "full"),
    "rlinf_request_count": ("command_elastic", "rlinf_request_count"),
    "firepool_quota": ("command_elastic", "firepool_quota"),
    "full": ("command_elastic", "full"),
}


def read_case(case, name):
    """Extract durations before scheduling and after physical command release."""
    protocol = json.loads((case / "protocol.json").read_text())
    expected = protocol["expected"]
    arm = json.loads((case / "status.json").read_text())["arms"]["command_static"]
    if not arm["work_verified"] or not arm["physical_release_verified"]:
        raise ValueError(f"The Command static input at {str(case)!r} is incomplete.")

    trace_dir = case / "command_static/fixed/episodes"
    paths = sorted(trace_dir.glob("*/episode.json"))
    digest = hashlib.sha256()
    rows = []
    for path in paths:
        content = path.read_bytes()
        digest.update(hashlib.sha256(content).digest())
        rows.append(json.loads(content))
    if len(rows) != expected["trajectories"]:
        raise ValueError(f"Expected {expected['trajectories']!r} completed traces at {str(case)!r}.")
    rows.sort(key=lambda row: row["queries"][0]["started_at"])
    groups = Counter(row["parent_id"] for row in rows)
    if Counter(groups.values()) != {2: protocol["groups_per_step"] * expected["steps"]}:
        raise ValueError(f"Invalid grouping for the two trajectories per question at {str(case)!r}.")
    durations, sessions = [], []
    for row in rows:
        queries, commands = row["queries"], row["commands"]
        if row["status"] != "complete" or len(queries) != 3 or [c["mode"] for c in commands] != ["train", "verify"]:
            raise ValueError(f"Unexpected execution for trace {row['uid']!r}.")
        admissions = [command["admission"] for command in commands]
        if any(item["reservation_mode"] != "command" or not item["capacity_released"] for item in admissions):
            raise ValueError(f"Unverified physical command return for trace {row['uid']!r}.")
        inference = [request["finished_at"] - request["started_at"] for request in queries]
        holds = [item["released_at"] - item["admitted_at"] for item in admissions]
        setup = admissions[0]["requested_at"] - queries[0]["finished_at"]
        cleanup = row["finished_at"] - queries[-1]["finished_at"]
        phases = (inference[0], holds[0], inference[1], holds[1], inference[2])
        if any(not math.isfinite(value) or value <= 0 for value in (*phases, setup, cleanup)):
            raise ValueError(f"Invalid phase length for trace {row['uid']!r}.")
        durations.append(phases)
        sessions.append((setup, cleanup))

    layout = protocol["gpu_layout"]
    env_budget = protocol["env_gpu_memory_mib"]
    if env_budget % 1024:
        raise ValueError(f"Expected a whole GiB environment reservation at {str(case)!r}.")
    scenario = Scenario(
        name=name,
        replicas=len(layout["rollout"]),
        environment_gpus=len(layout["dedicated_environment"]),
        trajectories=len(rows),
        model=protocol["model"],
        bench="CIFAR-10+COCO",
        env_memory_gib=env_budget // 1024,
        env_concurrency=protocol["dedicated_cap"],
    )
    first = rows[0]["queries"][0]["started_at"]
    source = {
        "trace_count": len(rows),
        "question_groups": len(groups),
        "groups_per_step": protocol["groups_per_step"],
        "trajectories_per_group": 2,
        "recorded_steps": expected["steps"],
        "commands": expected["commands"],
        "requests": expected["requests"],
        "source_commit": protocol["source_commit"],
        "trace_list_sha256": digest.hexdigest(),
        "observed_rollout_span_s": max(row["finished_at"] for row in rows) - first,
        "first_request_arrival_spread_s": rows[-1]["queries"][0]["started_at"] - first,
        "median_setup_s": statistics.median(setup for setup, _ in sessions),
        "median_cleanup_s": statistics.median(cleanup for _, cleanup in sessions),
    }
    if source["commands"] != 2 * len(rows) or source["requests"] != 3 * len(rows):
        raise ValueError(f"Unexpected work counts at {str(case)!r}.")
    return scenario, source, durations, sessions


def replay(scenario, source, durations, sessions):
    results = {}
    for name, (placement, rule) in ARMS.items():
        arm = Replay(scenario, durations, placement, session_times=sessions, decision_policy=rule)
        result = arm.run()
        last = arm.jobs[arm.last_finished_job]
        result.update(
            gpu_waited=sum(wait > 0 for wait in arm.env_wait),
            gpu_wait_p95_s=sorted(arm.env_wait)[math.ceil(0.95 * len(arm.env_wait)) - 1],
            transition_requests=arm.transition_requests,
            final_roles=arm.role,
            last_trajectory={
                "profile_index": arm.last_finished_job,
                "preparation_s": last.setup_s,
                "cleanup_s": last.cleanup_s,
                "admission_wait_s": last.admission_wait_s,
                "service_times_s": list(last.durations),
            },
            trajectories=arm.finished,
            requests=len(arm.requests),
        )
        if (
            arm.finished != source["trace_count"]
            or len(arm.requests) != source["requests"]
            or sum(arm.placements.values()) != source["commands"]
            or any(arm.env_running.values())
            or any(arm.model_running.values())
        ):
            raise AssertionError(f"Replay left unfinished work in arm {name!r}.")
        results[name] = result
    return {"scenario": asdict(scenario), "input": source, "strategies": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--pressure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-history-peak", action="store_true")
    args = parser.parse_args()
    if args.include_history_peak:
        ARMS["history_peak"] = ("command_elastic", "history_peak")
        POLICY.update(peak_history_s=30, peak_warmup_s=6, peak_cooldown_s=6, peak_capacity_fraction=0.8)
    studies = []
    for name in ("vision", "pressure"):
        scenario, source, phases, sessions = read_case(getattr(args, name), name)
        for slowdown in (1.25, 2):
            studies.append(replay(replace(scenario, shared_slowdown=slowdown), source, phases, sessions))
    policy_source = Path(__file__).resolve().parents[4] / "psrl/workers/gen/rollout_coordination/env_partition.py"
    results = {
        "decision_source_sha256": hashlib.sha256(policy_source.read_bytes()).hexdigest(),
        "measurement": "Discrete CPU replay from the first model request through the last trajectory cleanup.",
        "input_service_times": "Command static durations with GPU admission wait excluded.",
        "tick_s": TICK_S,
        "device_budget_gib": POOL_MEMORY_GIB,
        "model_headroom_gib": HEADROOM_GIB,
        "sleep_s": SLEEP_S,
        "wake_and_sync_s": WAKE_AND_SYNC_S,
        "full_policy": POLICY,
        "firepool_publication_and_recall_s": [10, 15],
        "studies": studies,
    }
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for study in studies:
        scenario = study["scenario"]
        print(
            scenario["name"], scenario["shared_slowdown"],
            {name: (row["batch_s"], row["p95_request_s"], row["total_gpu_wait_s"], row["role_events"])
             for name, row in study["strategies"].items()},
        )


if __name__ == "__main__":
    main()
