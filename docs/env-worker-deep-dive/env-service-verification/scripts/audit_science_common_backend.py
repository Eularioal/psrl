"""Compare completed Env and native RLinf jobs on one frozen training protocol."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from audit_science_native_dynamic import audit_arm
from run_rlinf_science_dynamic import audit_training


def audit(root):
    protocol = json.loads((root / "protocol.json").read_text())
    source = root / "source/rlinf-author/rlinf/scheduler/dynamic_scheduler"
    if any(hashlib.sha256((source / name).read_bytes()).hexdigest() != digest
           for name, digest in protocol["scheduler_files"].items()):
        raise ValueError("Native scheduler changed after the common freeze.")
    arms = {}
    for name in protocol["arms"]:
        path = root / name
        if not (path / "status.json").exists():
            arms[name] = {"status": "pending"}
            continue
        row = audit_arm(path)
        arms[name] = row
        if row["status"] != "complete":
            continue
        trajectories = [json.loads(p.read_text()) for p in (path / "trajectories").glob("*.json")]
        commands = [command for trajectory in trajectories for command in trajectory["tools"]]
        requested = [c.get("pool_requested_at", c["admission"]["requested_at"]) for c in commands]
        row["tool_request_to_gpu_admission_mean_s"] = mean(
            c["admission"]["admitted_at"] - start for c, start in zip(commands, requested, strict=True)
        )
        status = json.loads((path / "status.json").read_text())
        training = audit_training((path / "driver.log").read_text(errors="replace"), protocol["steps"])
        first_step = training["records"][0]["at"]
        last_step = training["records"][-1]["at"]
        row["entry_to_first_policy_step_end_s"] = first_step - status["started_at"]
        row["first_policy_step_end_to_cleanup_s"] = status["finished_at"] - first_step
        row["last_policy_step_end_to_cleanup_s"] = status["finished_at"] - last_step
        row["tool_request_timestamp_origin"] = (
            "Client submission" if name == "rlinf_dynamic" else "Env service after lazy dependency setup"
        )
        row["group_entry_to_first_tool_request_s"] = min(requested) - status["started_at"]
        row["first_tool_request_to_cleanup_s"] = status["finished_at"] - min(requested)
        containers = {c["container"] for c in commands if c.get("container")}
        row["unique_containers_used"] = len(containers) if containers else None
        row["actual_gpu_commands"] = dict(Counter(
            c["admission"]["unit_id"] for c in commands
        ))
        if name != "rlinf_dynamic":
            pool = json.loads((path / "pool-events.json").read_text())
            row["containers_created"] = sum(e["event"] == "create" for e in pool["events"])
            finished = [e["task"] for e in pool["events"] if e["event"] == "trajectory_finished"]
            if (len(finished) != protocol["expected"]["trajectories"]
                    or len(set(finished)) != protocol["expected"]["trajectories"] or pool["pool"]):
                raise ValueError("Env did not finish and release its complete trajectory workload.")
            expected = "episode" if name == "episode_static" else "command"
            if any(c["admission"].get("reservation_mode") != expected for c in commands):
                raise ValueError("Observed GPU holding mode differs from the arm label.")
            if expected == "command" and any(not c["admission"]["capacity_released"] for c in commands):
                raise ValueError("A command returned without physical GPU release.")
            control = json.loads((path / "env-control.json").read_text())
            if control["error"]:
                raise ValueError("Env partition controller failed.")
            events = control["events"]
            row["whole_gpu_borrows"] = sum(e.get("state") == "borrowed" for e in events)
            row["weight_version_barriers"] = [e["barrier_version"] for e in events if "barrier_version" in e]
            if row["weight_version_barriers"] != list(range(1, protocol["steps"] + 1)):
                raise ValueError("Env did not close all training version barriers.")
            placements = Counter()
            for command in commands:
                admission = command["admission"]
                unit = admission["unit_id"]
                if unit not in ("gpu-1", "gpu-2"):
                    placements["dedicated"] += 1
                    continue
                rank = int(unit[-1]) - 1
                prior = [e for e in events if e.get("rank") == rank and "state" in e
                         and e["at"] <= admission["admitted_at"]]
                placements[prior[-1]["state"] if prior else "unknown"] += 1
            row["placement_modes_at_admission"] = dict(placements)
        else:
            assignments = json.loads((path / "rlinf-tool-workers.json").read_text())["assignments"]
            row["containers_created"] = len(assignments)
    result = {"status": "incomplete", "arms": arms, "scheduler_unchanged": True,
              "scope": "Complete Env execution and scheduling versus full native RLinf on shared Megatron assets. "
                       "The experiment uses a native engine bridge rather than production SMG and NIXL.",
              "timing": "Arm entry through physical cleanup. Common daemon preparation excluded. "
                        "Comparable phase split uses the identical first policy step audit callback. "
                        "First tool timestamps have different collection sites and are diagnostic only.",
              "repetitions": 1, "steps": protocol["steps"], "expected": protocol["expected"],
              "comparison_conditions": protocol.get("comparison_conditions", {})}
    if all(row["status"] == "complete" for row in arms.values()):
        complete = arms["env_full"]["group_entry_to_cleanup_s"]
        result.update(status="complete", env_full_vs={
            name: {"saved_s": row["group_entry_to_cleanup_s"] - complete,
                   "saved_pct": 100 * (1 - complete / row["group_entry_to_cleanup_s"])}
            for name, row in arms.items() if name != "env_full"
        })
    (root / "common-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2))
