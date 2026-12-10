"""Use completed independent GPU profiling to run the released placement search."""

import argparse
import json
import math
from pathlib import Path

import yaml
from audit_science_common_backend import audit
from author_gpu_policy import search_static, verify_sources
from experiment_source import manifest


def build(root):
    protocol = json.loads((root / "protocol.json").read_text())
    queue = json.loads((root / "queue.json").read_text())
    arm = root / "rlinf_author_profile"
    status = json.loads((arm / "status.json").read_text())
    if protocol["stage"] != "author_calibration" or queue["completed"] != ["rlinf_author_profile"]:
        raise ValueError("Author profiling must finish successfully before plan selection.")
    if status["status"] != "complete" or not status["physical_release"] or status["exit_code"]:
        raise ValueError("Author profiling did not complete workload and physical cleanup.")
    if manifest(root / "source") != protocol["source_manifest"]:
        raise ValueError("Author profiling source changed during execution.")
    audited = audit(root)
    if audited["status"] != "complete":
        raise ValueError("Offline workload and cleanup validation did not pass.")
    costs = {}
    evidence = {}
    for role, method in [("actor", "run_training"), ("inference", "run_inference"), ("rollout", "rollout")]:
        rows = []
        per_rank = {}
        for path in sorted((arm / "author-costs").glob(f"{method}-*.jsonl")):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                seconds = row["author_timer_delta_s"].get(method)
                if seconds is None or not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError(f"Missing positive author timer for {method!r}.")
                per_rank[row["rank"]] = per_rank.get(row["rank"], 0) + seconds
                rows.append(row)
        if set(per_rank) != set(range(4)):
            raise ValueError(f"The four-GPU calibration lacks a measured rank for {role!r}.")
        costs[role] = max(per_rank.values()) / protocol["steps"]
        evidence[role] = {"per_rank_seconds": per_rank, "samples": len(rows),
                          "boundary": "Original worker timer, maximum across parallel ranks per policy step"}
    config = yaml.safe_load((arm / "config.yaml").read_text())
    author = root / "source/rlinf-author"
    files = verify_sources(author, root / "author.tar")
    plan = search_static(author, config, costs, devices=4)
    return {"plan": plan, "author_files": files, "calibration_root": str(root), "evidence": evidence,
            "profile_contract": protocol["profile_contract"],
            "calibration_selections": protocol["dataset_selections"],
            "calibration_queue_status": queue["status"],
            "completed_workload_revalidated": True,
            "audit_source": str(Path(__file__).with_name("audit_science_common_backend.py").resolve()),
            "test_sample_independent": True,
            "independence_rule": "Calibration uses the first data half, evaluation uses the second half.",
            "scope": "Author released reasoning scheduler with fixed external GPU tool pool."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["plan"], indent=2))
