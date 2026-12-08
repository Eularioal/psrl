"""Require real work, exclusive GPU identity and acknowledged training recall."""

import hashlib
import json
import sys
from pathlib import Path


def audit(root):
    protocol = json.loads((root / "protocol.json").read_text())
    if (
        protocol.get("profile_sha256")
        and hashlib.sha256((root / "resource-profile.json").read_bytes()).hexdigest() != protocol["profile_sha256"]
    ):
        raise ValueError("The measured policy profile changed during execution.")
    rows = []
    for name in protocol["arms"]:
        arm = root / name
        status = json.loads((arm / "status.json").read_text())
        if status["status"] != "complete" or not status["physical_release"]:
            raise ValueError(f"Arm {name!r} has no complete workload and physical cleanup.")
        control = json.loads((arm / "env-control.json").read_text())
        if control["error"]:
            raise ValueError(f"Resource controller failed for {name!r}.")
        events = control["events"]
        handoffs = [e for e in events if "actual" in e]
        decisions = [e for e in events if e.get("policy") == name and "decision" in e]
        if protocol["stage"] == "policy_acceptance" and not decisions:
            raise ValueError("The selected paper policy never made a decision in the real execution loop.")
        for event in handoffs:
            if event["target"] != event["actual"]:
                raise ValueError("The physical allocation differs from the selected plan.")
            devices = sum(event["devices"].values(), [])
            if len(devices) != len(set(devices)) or sorted(devices) != [0, 1, 2, 4, 5, 6, 7]:
                raise ValueError("A controllable device is missing or has multiple exclusive owners.")
        returned = {e["training_return"] for e in events if e.get("final")}
        offered = {e["training_released"] for e in events if "training_released" in e}
        if offered != returned or offered != set(range(1, protocol["steps"] + 1)):
            raise ValueError("Each training epoch needs a matched physical recall.")
        commands = [e for e in json.loads((arm / "pool-events.json").read_text())["events"] if e["event"] == "command"]
        used = {gpu for e in commands for gpu in e["admission"].get("gpu_indices", [])}
        if len(commands) != protocol["expected"]["commands"]:
            raise ValueError("The tool command count differs from the fixed protocol.")
        if any(e["result"].get("cuda_readback") != 528 for e in commands):
            raise ValueError("A tool command has no successful real CUDA readback.")
        if name in ("episode_static", "command_static") and not used <= {4, 5, 6, 7}:
            raise ValueError("A static arm ran tools outside its independent GPU pool.")
        if protocol["stage"] == "integration" and (0 not in used or not used & {1, 2}):
            raise ValueError("Integration must execute real tool commands on both training and inference loans.")
        limits = [json.loads(line) for line in (arm / "container-limits.jsonl").read_text().splitlines()]
        if any("violation" in row for row in limits) or not any(row.get("containers") for row in limits):
            raise ValueError("Actual Docker limit evidence is missing or violated.")
        rows.append(
            {
                "arm": name,
                "complete": True,
                "commands": len(commands),
                "used_tool_gpus": sorted(used),
                "handoffs": len(handoffs),
                "policy_decisions": len(decisions),
                "training_epochs_recalled": sorted(returned),
                "total_s": status["finished_at"] - status["started_at"],
            }
        )
    result = {
        "accepted": True,
        "stage": protocol["stage"],
        "runtime_fingerprint": protocol["runtime_fingerprint"],
        "policy_fingerprint": protocol.get("policy_fingerprint"),
        "profile_sha256": protocol.get("profile_sha256"),
        "rows": rows,
        "evidence": str(root),
        "paper_system_reproduction": False,
    }
    (root / "resource-acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
