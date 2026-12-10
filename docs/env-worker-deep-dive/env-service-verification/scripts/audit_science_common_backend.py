"""Compare completed Env and native RLinf jobs on one frozen training protocol."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import yaml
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
        config = yaml.safe_load((path / "config.yaml").read_text())
        model_control = config["science"].get("env_backend", False)
        formal_tools = model_control or config["science"].get("formal_tools", False)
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
            "Env service after lazy dependency setup" if formal_tools else "Client submission"
        )
        row["group_entry_to_first_tool_request_s"] = min(requested) - status["started_at"]
        row["first_tool_request_to_cleanup_s"] = status["finished_at"] - min(requested)
        containers = {c["container"] for c in commands if c.get("container")}
        row["unique_containers_used"] = len(containers) if containers else None
        row["actual_gpu_commands"] = dict(Counter(
            c["admission"]["unit_id"] for c in commands
        ))
        if formal_tools:
            pool = json.loads((path / "pool-events.json").read_text())
            row["containers_created"] = sum(e["event"] == "create" for e in pool["events"])
            finished = [e["task"] for e in pool["events"] if e["event"] == "trajectory_finished"]
            if (len(finished) != protocol["expected"]["trajectories"]
                    or len(set(finished)) != protocol["expected"]["trajectories"] or pool["pool"]):
                raise ValueError("Env did not finish and release its complete trajectory workload.")
            settings = json.loads((path / "tools.json").read_text())
            if settings.get("portable_tools", False):
                control = json.loads((path / "env-control.json").read_text())
                jobs = control["tool_jobs"]
                submitted = [e["key"] for e in jobs if e["event"] == "submit"]
                completed = [e["key"] for e in jobs if e["event"] == "completed"]
                if (len(submitted) != len(commands) or len(set(submitted)) != len(commands)
                        or sorted(submitted) != sorted(completed)):
                    raise ValueError("Portable tools duplicated or lost an action.")
                row["tool_reattachments"] = sum(e["event"] == "reattach" for e in jobs)
            expected = settings["reservation"]
            if any(c["admission"].get("reservation_mode") != expected for c in commands):
                raise ValueError("Observed GPU holding mode differs from the arm label.")
            if expected == "command" and any(not c["admission"]["capacity_released"] for c in commands):
                raise ValueError("A command returned without physical GPU release.")
            if settings.get("pooled_episode", False):
                returns = {e["task"]: e for e in pool["events"] if e["event"] == "episode_gpu_return"}
                if len(returns) != len(trajectories):
                    raise ValueError("Episode GPU returns do not cover every completed trajectory.")
                for trajectory in trajectories:
                    admissions = [c["admission"] for c in trajectory["tools"]]
                    returned = returns[trajectory["task"]["id"]]
                    grant = returned["grant"]
                    if (len({a["phase_request_id"] for a in admissions}) != 1
                            or any(a["capacity_released"] for a in admissions)
                            or not grant["capacity_released"]
                            or grant["request_id"] != admissions[0]["phase_request_id"]
                            or returned["at"] < max(c["finished_at"] for c in trajectory["tools"])):
                        raise ValueError("Episode did not retain and return the same GPU phase.")
            if settings.get("portable_tools", False):
                limits = [json.loads(line) for line in (path / "container-limits.jsonl").read_text().splitlines()]
                if any("violation" in item for item in limits) or not any(item.get("containers") for item in limits):
                    raise ValueError("Actual common container limits are missing or violated.")
                if name != "env_full" and any(
                    not set(c["admission"]["gpu_indices"]) <= {4, 5, 6, 7} for c in commands
                ):
                    raise ValueError("A fixed tool pool used a model GPU.")
        else:
            assignments = json.loads((path / "rlinf-tool-workers.json").read_text())["assignments"]
            row["containers_created"] = len(assignments)
        if model_control:
            control = json.loads((path / "env-control.json").read_text())
            if control["error"]:
                raise ValueError("Env partition controller failed.")
            events = control["events"]
            initial = [(e["handoff_started_at"], e["at"]) for e in events
                       if e.get("reason") == "initial_fixed_partition"]
            borrows = [e for e in events if e.get("state") == "borrowed"]
            row["initial_pool_offloads"] = sum(any(start <= e["at"] <= end for start, end in initial)
                                               for e in borrows)
            row["whole_gpu_borrows"] = len(borrows) - row["initial_pool_offloads"]
            row["training_gpu_borrows"] = sum(
                e.get("before", {}).get("training") == 1 and e.get("target", {}).get("training") == 0
                for e in events if "actual" in e
            )
            row["weight_version_barriers"] = [e["barrier_version"] for e in events if "barrier_version" in e]
            if row["weight_version_barriers"] != list(range(1, protocol["steps"] + 1)):
                raise ValueError("Env did not close all training version barriers.")
            if config["science"].get("resource_backend", False):
                finished_monitor = [e["monitoring_complete_version"] for e in events
                                    if "monitoring_complete_version" in e]
                offered = {e["training_released"] for e in events if "training_released" in e}
                returned = {e["training_return"] for e in events if e.get("final")}
                if (finished_monitor != [protocol["steps"]] or offered != returned
                        or offered != set(range(1, protocol["steps"] + 1))):
                    raise ValueError("Training recall or final resource-monitor barrier is incomplete.")
                for event in (e for e in events if "actual" in e):
                    devices = sum(event["devices"].values(), [])
                    if (event["actual"] != event["target"] or len(devices) != len(set(devices))
                            or sorted(devices) != [0, 1, 2, 4, 5, 6, 7]):
                        raise ValueError("A resource transition differs from its acknowledged ownership.")
            placements = Counter()
            for command in commands:
                admission = command["admission"]
                unit = admission["unit_id"]
                gpu = int(unit.split("-")[-1])
                if gpu == 0 and config["science"].get("resource_backend", False):
                    placements["training_loan"] += 1
                    continue
                if not any(e.get("gpu") == gpu and "state" in e for e in events) and unit not in ("gpu-1", "gpu-2"):
                    placements["dedicated"] += 1
                    continue
                prior = [e for e in events if e.get("gpu", e.get("rank", -10) + 1) == gpu and "state" in e
                         and e["at"] <= admission["admitted_at"]]
                state = prior[-1]["state"] if prior else "unknown"
                if gpu in settings["gpus"] and state == "borrowed":
                    state = "dedicated"
                placements[state] += 1
            row["placement_modes_at_admission"] = dict(placements)
    result = {"status": "incomplete", "arms": arms, "scheduler_unchanged": True,
              "scope": protocol.get("scope", "Common Megatron assets with the declared model and tool adapters."),
              "timing": "Arm entry through physical cleanup. Common daemon preparation excluded. "
                        "Comparable phase split uses the identical first policy step audit callback. "
                        "First tool timestamps have different collection sites and are diagnostic only.",
              "repetitions": 1, "steps": protocol["steps"], "expected": protocol["expected"],
              "comparison_conditions": protocol.get("comparison_conditions", {})}
    if all(row["status"] == "complete" for row in arms.values()):
        result["status"] = "complete"
    result["acceptance_only"] = protocol.get("stage") == "author_integration"
    if result["status"] == "complete" and "env_full" in arms and not result["acceptance_only"]:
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
