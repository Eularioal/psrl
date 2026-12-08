"""Build fixed workflow placement costs and component service observations from GPU calibration."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from prepare_rollout_resource_comparison import fingerprints
from rollout_resource_policies import RolloutResourcePolicy


def union_seconds(intervals):
    """Count overlapping service intervals once instead of including upstream idle gaps."""
    end = float("-inf")
    duration = 0.0
    for start, finish in sorted(intervals):
        if finish <= start:
            raise ValueError("Service intervals require increasing timestamps.")
        duration += max(0.0, finish - max(start, end))
        end = max(end, finish)
    return duration


def collect(root, output):
    protocol = json.loads((root / "protocol.json").read_text())
    acceptance = json.loads((root / "resource-acceptance.json").read_text())
    if protocol["stage"] != "calibration" or not acceptance["accepted"]:
        raise ValueError("Profile fitting requires completed independent GPU calibration.")
    joint, observations = [], []
    for name in protocol["arms"]:
        arm = root / name
        settings = json.loads((arm / "tools.json").read_text())
        events = json.loads((arm / "env-control.json").read_text())["events"]
        times = []
        for version in range(1, protocol["steps"] + 1):
            start = next(e["at"] for e in events if e.get("rollout_ready") == version)
            end = next(e["at"] for e in events if e.get("barrier_version") == version)
            times.append(end - start)
        target = settings["calibration_allocation"]
        if target not in [e["actual"] for e in events if "actual" in e] and target != {
            "training": 1,
            "rollout": 2,
            "tool": 4,
        }:
            raise ValueError("Calibration never executed its declared initial allocation.")
        telemetry = [json.loads(line) for line in (arm / "gpu.jsonl").read_text().splitlines()]
        peaks = [float(d[2]) for row in telemetry for d in row.get("devices", [])]
        if not peaks:
            raise ValueError("Calibration has no measured GPU memory telemetry.")
        joint.append(
            {
                "allocation": target,
                "rollout_s": statistics.mean(times),
                "handoff_s": 0.0,
                "handoff_included_in_rollout_s": True,
                "peak_bytes": int(max(peaks) * 1024**2),
                "capacity_bytes": 96 * 1024**3,
                "evidence": str(arm / "env-control.json"),
                "repetitions": len(times),
                "mandatory_training_recall": True,
            }
        )
        requests = [
            e
            for e in events
            if e.get("component_service") == "rollout" and e["before"] == e["after"] and e["before"] is not None
        ]
        commands = [e for e in json.loads((arm / "pool-events.json").read_text())["events"] if e["event"] == "command"]
        changes = [(float("-inf"), {"training": 1, "rollout": 2, "tool": 4})]
        changes += [(e["at"], e["actual"]) for e in events if "actual" in e]
        for event in events:
            if "training_return" in event:
                before = max((r for r in changes if r[0] <= event["at"]), key=lambda r: r[0])[1]
                if not before["training"]:
                    changes.append((event["at"], dict(before, training=1, tool=before["tool"] - 1)))
        changes.sort(key=lambda row: row[0])

        def allocation(at, changes=changes):
            return max((row for row in changes if row[0] <= at), key=lambda row: row[0])[1]

        intervals = []
        transitions = [(e["handoff_started_at"], e["at"]) for e in events if "handoff_started_at" in e]
        for command in commands:
            phases = command["admission"]["phases"]
            service = next(row for row in phases if row["phase"] == "command_execution")
            start, end = service["started_at"], service["finished_at"]
            before, after = allocation(start), allocation(end)
            if before != after or any(start < right and end > left for left, right in transitions):
                continue
            queue = sum(e["pool_requested_at"] <= start < e["finished_at"] for e in commands)
            intervals.append(
                {
                    "before": before,
                    "started_at": start,
                    "finished_at": end,
                    "length": 32 if command["mode"] == "train" else 1,
                    "queue": max(1, queue),
                }
            )
        for role, records in (("rollout", requests), ("tool", intervals)):
            for count in sorted({row["before"][role] for row in records}):
                measured = sorted(
                    (row for row in records if row["before"][role] == count), key=lambda row: row["started_at"]
                )
                # Disjoint sample groups retain real overlapping service intervals and measured workload lengths.
                for offset in range(0, len(measured), max(1, len(measured) // 4)):
                    group = measured[offset : offset + max(1, len(measured) // 4)]
                    elapsed = union_seconds((row["started_at"], row["finished_at"]) for row in group)
                    observations.append(
                        {
                            "component": role,
                            "resources": count,
                            "queue": statistics.mean(row["queue"] for row in group),
                            "length": statistics.mean(row["length"] for row in group),
                            "rate": len(group) / elapsed,
                            "completed_units": len(group),
                            "service_s": elapsed,
                            "evidence": str(arm),
                            "scope": "component_service",
                        }
                    )
    result = {
        "schema": 1,
        "groups": protocol["groups_per_step"],
        "calibration_task_hash": protocol["tasks_sha256"],
        "runtime_fingerprint": fingerprints(protocol["source_manifest"])[0],
        "calibration_root": str(root),
        "calibration_source_manifest": protocol["source_manifest"],
        "requests_per_trajectory": 3,
        "commands_per_trajectory": 2,
        "joint_profiles": joint,
        "observations": observations,
        "monitor": {"window_s": 4.0, "low": 0.2, "fraction": 0.8},
        "scope": "Measured fixed workflow placement with mandatory trainer recall. "
        "Tool utilization measures occupied command slots. Training donation uses an explicit idle fence. "
        "No calibrated predictor error claim before held-out measurements.",
    }
    output.write_text(json.dumps(result, indent=2) + "\n")
    policy = RolloutResourcePolicy("dynarl_rollout", output, groups=protocol["groups_per_step"])
    for role, counts in (("rollout", (1, 2)), ("tool", (4, 5, 6))):
        for count in counts:
            policy.dynamic.models[role].predict(count, 8, 32)
    (output.with_suffix(".sha256")).write_text(hashlib.sha256(output.read_bytes()).hexdigest() + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.root, args.output)
