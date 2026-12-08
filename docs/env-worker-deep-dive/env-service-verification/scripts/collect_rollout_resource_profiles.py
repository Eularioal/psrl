"""Build fixed workflow placement costs and component service observations from GPU calibration."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from prepare_rollout_resource_comparison import fingerprints
from rollout_resource_policies import RolloutResourcePolicy
from rollout_service_metrics import observation


def collect_root(root):
    protocol = json.loads((root / "protocol.json").read_text())
    acceptance = json.loads((root / "resource-acceptance.json").read_text())
    if (
        protocol["stage"] != "calibration"
        or not acceptance["accepted"]
        or json.loads((root / "queue.json").read_text())["status"] != "complete"
    ):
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
        for role in ("rollout", "tool"):
            records = [
                e
                for e in events
                if e.get("component_service") == role and e["before"] == e["after"] and e["before"] is not None
            ]
            for count in sorted({row["before"][role] for row in records}):
                measured = sorted(
                    (row for row in records if row["before"][role] == count), key=lambda row: row["started_at"]
                )
                size = max(1, len(measured) // 4)
                for offset in range(0, len(measured), size):
                    row = observation(role, count, measured[offset : offset + size])
                    observations.append(dict(row, evidence=str(arm)))
    result = {
        "schema": 2,
        "generation_devices": protocol["generation_devices"],
        "groups": protocol["groups_per_step"],
        "calibration_task_hash": protocol["tasks_sha256"],
        "runtime_fingerprint": fingerprints(protocol["source_manifest"])[0],
        "calibration_roots": [str(root)],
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
    return result


def collect(roots, output):
    profiles = [collect_root(root) for root in roots]
    if not profiles:
        raise ValueError("At least one completed calibration queue is required.")
    result = dict(profiles[0], calibration_roots=[], joint_profiles=[], observations=[])
    keys = (
        "schema",
        "generation_devices",
        "groups",
        "calibration_task_hash",
        "runtime_fingerprint",
        "calibration_source_manifest",
        "requests_per_trajectory",
        "commands_per_trajectory",
        "monitor",
    )
    for profile in profiles:
        if any(profile[key] != result[key] for key in keys):
            raise ValueError("Parallel calibration queues require identical code, data, workload and topology.")
        for key in ("calibration_roots", "joint_profiles", "observations"):
            result[key].extend(profile[key])
    temporary = output.with_suffix(".pending.json")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    RolloutResourcePolicy("dynarl_rollout", temporary, groups=result["groups"])
    temporary.replace(output)
    output.with_suffix(".sha256").write_text(hashlib.sha256(output.read_bytes()).hexdigest() + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.roots, args.output)
