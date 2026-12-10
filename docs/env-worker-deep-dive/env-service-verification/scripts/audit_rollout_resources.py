"""Require real work, exclusive GPU identity and acknowledged training recall."""

import hashlib
import json
import sys
from pathlib import Path

from audit_science_native_dynamic import audit_arm
from rollout_resource_topology import ResourceTopology


def audit_policy_events(name, events, stage, steps):
    """Reject nominal policy wiring without its measurable execution effects."""
    generations = [e for e in events if e.get("component_execution") == "rollout"]
    used = sorted({e["gpu"] for e in generations})
    updates = [e for e in events if "online_observation" in e]
    probes = [e["migration_probe"] for e in events if "migration_probe" in e]
    if stage == "integration":
        if not any(p["accepted"] and p["source_physically_released"] for p in probes):
            raise ValueError("Integration requires real partial request continuation across devices.")
        if not set(used) & {4, 5, 6, 7}:
            raise ValueError("Integration requires generation on an initially environmental device.")
    if stage == "policy_acceptance":
        if steps != 2:
            raise ValueError("Policy acceptance requires a real model version transition.")
        if name == "dynarl_rollout":
            changed = {
                e["online_observation"]["component"]
                for e in updates
                if e["prediction_before"] != e["prediction_after"]
            }
            if changed != {"rollout", "tool"}:
                raise ValueError("Both component throughput models require actual online updates.")
        if name == "rlinf_fixed_workflow" and not set(used) & {4, 5, 6, 7}:
            raise ValueError("The balanced RLinf cycle placement never expanded real generation.")
    for event in events:
        if event.get("policy") != name or "decision" not in event:
            continue
        decision = event["decision"]
        if name == "dynarl_rollout" and decision["allocation"] != event["observed_allocation"]:
            if decision["predicted_rate"] <= decision["current_rate"]:
                raise ValueError("DynaRL committed a change without predicted strict improvement.")
        if name == "rlinf_fixed_workflow":
            allocation = decision["allocation"]
            if allocation != ResourceTopology().balanced_cycle(not allocation["training"]):
                raise ValueError("The RLinf cycle allocation differs from the paper balanced rule.")
    return dict(used_generation_gpus=used, online_updates=len(updates), migration_probes=probes)


def audit_priority(arm):
    rows = [json.loads(line) for path in arm.glob("priority-trace.*.jsonl") for line in path.read_text().splitlines()]
    progress = set()
    for row in rows:
        keys = [(-r["completed_tools"], -r["matched_tokens"]) for r in row["requests"]]
        if keys != sorted(keys):
            raise ValueError("Actual vLLM admission differs from DynaRL Algorithm 2.")
        progress.update(r["completed_tools"] for r in row["requests"])
    if progress != {0, 1, 2}:
        raise ValueError("Actual engine priority evidence must cover all three Science request stages.")
    return dict(scheduling_events=len(rows), completed_tool_counts=sorted(progress))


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
        workload = audit_arm(arm)
        training = json.loads((arm / "training-audit.json").read_text())
        control = json.loads((arm / "env-control.json").read_text())
        if control["error"]:
            raise ValueError(f"Resource controller failed for {name!r}.")
        events = control["events"]
        completion = [e["monitoring_complete_version"] for e in events if "monitoring_complete_version" in e]
        if completion != [protocol["steps"]]:
            raise ValueError(f"Resource monitoring did not finish at the final rollout barrier for {name!r}.")
        policy_evidence = audit_policy_events(name, events, protocol["stage"], protocol["steps"])
        if name == "dynarl_rollout":
            policy_evidence["priority"] = audit_priority(arm)
        handoffs = [e for e in events if "actual" in e]
        decisions = [e for e in events if e.get("policy") == name and "decision" in e]
        paper_acceptance = protocol["stage"] == "policy_acceptance" and name in (
            "rlinf_fixed_workflow", "dynarl_rollout"
        )
        if paper_acceptance and not decisions:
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
        pool = json.loads((arm / "pool-events.json").read_text())
        commands = [e for e in pool["events"] if e["event"] == "command"]
        finished = [e["task"] for e in pool["events"] if e["event"] == "trajectory_finished"]
        if (
            len(finished) != protocol["expected"]["trajectories"]
            or len(set(finished)) != len(finished)
            or pool["pool"]
        ):
            raise ValueError("The fixed trajectory workload has not completely released its container pool.")
        holding = "episode" if name == "episode_static" else "command"
        if any(e["admission"]["reservation_mode"] != holding for e in commands):
            raise ValueError("Observed GPU holding differs from the named comparison arm.")
        if holding == "command" and any(not e["admission"]["capacity_released"] for e in commands):
            raise ValueError("A command has no confirmed physical resource return.")
        if [e["barrier_version"] for e in events if "barrier_version" in e] != list(range(1, protocol["steps"] + 1)):
            raise ValueError("Training weight versions have incomplete rollout barriers.")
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
                **policy_evidence,
                "complete": True,
                "commands": len(commands),
                "used_tool_gpus": sorted(used),
                "handoffs": len(handoffs),
                "policy_decisions": len(decisions),
                "training_epochs_recalled": sorted(returned),
                "total_s": status["finished_at"] - status["started_at"],
                "workload": workload,
                "step_rollout_ready_to_update_s": [
                    record["at"] - next(e["at"] for e in events if e.get("rollout_ready") == record["step"])
                    for record in training["records"]
                ],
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
        "steps": protocol["steps"],
        "repetitions": 1,
        "expected": protocol["expected"],
        "comparison_conditions": protocol["comparison_conditions"],
        "timing": "total_s covers arm entry through physical cleanup, excluding shared daemon preparation. "
        "Per-step durations start at engines ready and end at the original policy update audit; "
        "they exclude initial model setup and are not isolated backward-pass timings.",
    }
    if protocol["stage"] == "comparison":
        complete = next(row["total_s"] for row in rows if row["arm"] == "env_full")
        result["env_full_vs"] = {
            row["arm"]: {"saved_s": row["total_s"] - complete, "saved_pct": 100 * (1 - complete / row["total_s"])}
            for row in rows
            if row["arm"] != "env_full"
        }
    (root / "resource-acceptance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
