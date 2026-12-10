"""Report warmup, CPU preparation and migration separately from complete job timings."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def audit(root):
    protocol = json.loads((root / "protocol.json").read_text())
    arms = {}
    for name in protocol["arms"]:
        folder = root / name
        if not (folder / "status.json").exists():
            arms[name] = {"status": "pending"}
            continue
        status = json.loads((folder / "status.json").read_text())
        row = {"status": status["status"], "configuration": protocol["optimization_settings"].get(name, {})}
        arms[name] = row
        if status["status"] != "complete":
            continue
        trajectories = [json.loads(path.read_text()) for path in (folder / "trajectories").glob("*.json")]
        commands = [tool for trajectory in trajectories for tool in trajectory["tools"]]
        phases = defaultdict(list)
        imports = []
        for command in commands:
            result = command["result"]
            entry = result["prepared_monotonic_s"] - result["preparation_s"]
            for phase in result["phases"]:
                phases[phase["phase"]].append(phase["elapsed_s"])
                if phase["phase"] == "torch_import":
                    imports.append((entry + phase["started_s"], entry + phase["finished_s"]))
        row.update(total_s=status["finished_at"] - status["started_at"], steps=status["steps"],
                   trajectories=len(trajectories), commands=len(commands),
                   phase_means_s={name: mean(values) for name, values in phases.items()},
                   cpu_prepared_commands=len(phases["cpu_data_read"]),
                   tokens=sum(sum(t["response_mask"]) for t in trajectories))
        events = sorted([(start, 1) for start, end in imports] + [(end, -1) for start, end in imports])
        active = peak = 0
        busy = 0.0
        prior = events[0][0] if events else 0
        for at, delta in events:
            if active:
                busy += at - prior
            active += delta
            peak = max(peak, active)
            prior = at
        row["torch_import_concurrency"] = {
            "peak": peak,
            "active_mean_while_busy": sum(end - start for start, end in imports) / busy if busy else 0,
            "scope": "Same-host monotonic phase intervals; concurrency is observed, CPU saturation is unmeasured.",
        }
        training = json.loads((folder / "training-audit.json").read_text())
        first = training["records"][0]["at"]
        last = training["records"][-1]["at"]
        row["entry_to_first_step_end_s"] = first - status["started_at"]
        row["following_steps_s"] = last - first
        row["cleanup_s"] = status["finished_at"] - last
        holds = [c["admission"]["released_at"] - c["admission"]["admitted_at"] for c in commands
                 if c["admission"].get("reservation_mode") == "command"
                 and "released_at" in c["admission"]]
        row["command_gpu_holding_mean_s"] = mean(holds) if holds else None
        if (folder / "pool-events.json").exists():
            events = json.loads((folder / "pool-events.json").read_text())["events"]
            warm = [event for event in events if event["event"] == "warm_ready"]
            row["warm"] = [{"duration_s": event["at"] - event["started_at"],
                            "ready_after_entry_s": event["at"] - status["started_at"],
                            "count": event["count"]} for event in warm]
            row["containers_created"] = sum(event["event"] == "create" for event in events)
            controls = json.loads((folder / "env-control.json").read_text())["events"]
            row["whole_gpu_borrows"] = sum(event.get("state") == "borrowed" for event in controls)
            row["migration_decisions"] = [event["migration_decision"] for event in controls
                                          if "migration_decision" in event]
            row["actual_generation_handoffs"] = sum("generation_handoff" in event for event in controls)
            row["version_barriers"] = [event["barrier_version"] for event in controls if "barrier_version" in event]
    result = {"arms": arms, "steps": protocol["steps"], "expected": protocol["expected"],
              "conditions": protocol["comparison_conditions"],
              "timing": "Entry through physical cleanup. One sequential run per arm. "
                        "Prepared program timing includes GPU admission wait. "
                        "Compare individual phases, not raw preparation sums."}
    pairs = [("env_full_base", "env_full_warm"), ("env_full_warm", "env_full_prepared"),
             ("env_full_prepared", "env_full"), ("command_static", "env_full"), ("episode_static", "env_full")]
    result["comparisons"] = [
        {"before": a, "after": b, "saved_s": arms[a]["total_s"] - arms[b]["total_s"],
         "saved_pct": 100 * (1 - arms[b]["total_s"] / arms[a]["total_s"])}
        for a, b in pairs if arms[a]["status"] == arms[b]["status"] == "complete"
    ]
    (root / "todo-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    return {"arms": {name: {k: v for k, v in row.items() if k in (
        "status", "total_s", "cpu_prepared_commands", "whole_gpu_borrows", "actual_generation_handoffs", "warm"
    )} for name, row in arms.items()}, "comparisons": result["comparisons"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2))
