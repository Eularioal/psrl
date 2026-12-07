"""Audit native Science training, migration state, and completed paired jobs."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

from run_rlinf_science_dynamic import audit_training


def audit_arm(path):
    status = json.loads((path / "status.json").read_text())
    if status["status"] != "complete" or not status["physical_release"]:
        return {"status": status["status"]}
    log = (path / "driver.log").read_text(errors="replace")
    protocol = json.loads((path.parent / "protocol.json").read_text())
    training = audit_training(log, protocol["steps"])
    expected_trajectories = protocol["expected"]["trajectories"]
    rows = [json.loads(p.read_text()) for p in (path / "trajectories").glob("*.json")]
    if len(rows) != expected_trajectories or len({row["task"]["id"] for row in rows}) != expected_trajectories:
        raise ValueError("Science trajectory count or identity changed.")
    commands = []
    for row in rows:
        if len(row["tools"]) != 2 or row["model_requests"] != 3:
            raise ValueError("Science workload differs from the paired protocol.")
        if len(row["tokens"]) != len(row["response_mask"]) or set(row["response_mask"]) != {0, 1}:
            raise ValueError("Science response masks lost model or tool positions.")
        for mode, reply in zip(("train", "verify"), row["tools"], strict=True):
            result = reply["result"]
            if result["cuda"] != 1 or result["cuda_readback"] != 528:
                raise ValueError("Science CUDA readback failed.")
            stdout = (path / "episodes" / row["task"]["id"] / f"{mode}.stdout").read_text()
            if stdout.count("PARTITION_RESULT=") != 1:
                raise ValueError("Science command has an incomplete saved result.")
            commands.append(reply)
        if not math.isfinite(row["tools"][-1]["result"]["reward"]):
            raise ValueError("Science score is not finite.")
    requests = [c["admission"]["requested_at"] for c in commands]
    waits = [c["admission"]["admitted_at"] - c["admission"]["requested_at"] for c in commands]
    gradients = [m["actor/grad_norm"] for r in training["records"] for m in r["training"]]
    return {
        "status": "complete", "steps": training["steps"], "optimizer_updates": training["optimizer_updates"],
        "trajectories": len(rows), "gpu_commands": len(commands),
        "logical_model_requests": sum(r["model_requests"] for r in rows),
        "group_entry_to_cleanup_s": status["finished_at"] - status["started_at"],
        "group_entry_to_first_tool_request_s": min(requests) - status["started_at"],
        "first_to_last_policy_step_end_s": training["records"][-1]["at"] - training["records"][0]["at"],
        "command_wait_mean_s": mean(waits),
        "command_compute_mean_s": mean(c["result"]["compute_s"] for c in commands),
        "command_preparation_mean_s": mean(c["result"]["preparation_s"] for c in commands),
        "command_wall_mean_s": mean(c["result"]["task_wall_s"] for c in commands),
        "initialized_rollout_engines": re.findall(r"\[LLM dp (\d+)\] VLLM engine initialized", log),
        "model_tokens": sum(sum(r["response_mask"]) for r in rows),
        "score_mean": mean(r["tools"][-1]["result"]["reward"] for r in rows),
        "migrated_trajectories": sum(r["migration_boundaries"] > 0 for r in rows),
        "migration_boundaries": sum(r["migration_boundaries"] for r in rows),
        "actor_world_sizes": [int(v) for v in re.findall(r"new_parallel_strategy = \{'world_size': (\d+)", log)],
        "grad_norm_range": [min(gradients), max(gradients)], "physical_release": True,
    }


def main(root):
    protocol = json.loads((root / "protocol.json").read_text())
    source = root / "source/rlinf-author/rlinf/scheduler/dynamic_scheduler"
    actual = {key: hashlib.sha256((source / key).read_bytes()).hexdigest()
              for key in protocol["scheduler_files"]}
    if actual != protocol["scheduler_files"] or not protocol["scheduler_unchanged"]:
        raise ValueError("Author scheduling code differs from the recorded protocol.")
    arms = {name: audit_arm(root / name) if (root / name / "status.json").exists() else {"status": "pending"}
            for name in ("rlinf_dynamic", "rlinf_static")}
    result = {"scheduler_unchanged": True, "arms": arms, "status": "incomplete",
              "scope": "Same native RLinf training backend and Science tool pool. Dynamic scheduling toggle only. "
                       "This pair does not compare the complete PSRL Env scheme.",
              "timing_boundary": "Arm entry through its physical cleanup. "
                                 "Common Docker daemon setup precedes both arms. "
                                 "Entry to first tool request includes initialization and first model generation."}
    if all(row["status"] == "complete" for row in arms.values()):
        dynamic = arms["rlinf_dynamic"]["group_entry_to_cleanup_s"]
        static = arms["rlinf_static"]["group_entry_to_cleanup_s"]
        result.update(status="complete", dynamic_saved_s=static - dynamic,
                      dynamic_saved_pct=100 * (static - dynamic) / static)
    target = root / "native-comparison.json"
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
