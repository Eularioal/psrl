"""Prepare higher arrival pressure with original author scheduling and explicit Env arms."""

import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[4]
SCRIPTS = ROOT.parents[1] / "scripts"
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SCRIPTS))
from experiment_source import manifest
from prepare_science_common_backend import main as prepare


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    cases = []
    for steps in (2, 10):
        case = ROOT / f"g48-{steps}"
        prepare(SimpleNamespace(output=case, steps=steps, node="29.162.247.148",
                                author_repo=Path("/tmp/psrl-native-baselines-20261204/rlinf"),
                                todo_study=False, workload="vision", nlp_assets=None, fineweb_source=None))
        template = [json.loads(line) for line in (case / "tasks.jsonl").read_text().splitlines()]
        with (case / "tasks.jsonl").open("w") as stream:
            for index in range(48 * steps):
                row = dict(template[index % len(template)])
                row["prompt"] = row["prompt"].replace(row["prompt"].split(":", 1)[0], f"Science task {index}", 1)
                stream.write(json.dumps(row) + "\n")
        protocol = json.loads((case / "protocol.json").read_text())
        protocol.update(groups_per_step=48, expected={"trajectories": steps * 96,
                        "commands": steps * 192, "logical_model_requests": steps * 288},
                        max_arm_s=3000 if steps == 2 else 6000,
                        baseline_identity="Pinned public RLinf native dynamic scheduler, not DynaRL paper Algorithm 1.",
                        pressure_change="Native reference uses 16 groups per step. This study uses 48. Model and role partition follow the native comparison.")
        protocol["max_queue_s"] = 4 * protocol["max_arm_s"] + 600
        for arm in [*protocol["arms"], "rlinf_static"]:
            config_file = case / arm / "config.yaml"
            config = yaml.safe_load(config_file.read_text())
            config["data"]["rollout_batch_size"] = 48
            config_file.write_text(yaml.safe_dump(config, sort_keys=False))
            # The author preserves complete rollout groups within each DP rank.
            import importlib.util
            from omegaconf import OmegaConf
            author_utils = case / "source/rlinf-author/rlinf/scheduler/dynamic_scheduler/utils.py"
            spec = importlib.util.spec_from_file_location("pressure_author_utils", author_utils)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            valid = module.get_valid_dp_sizes(OmegaConf.create(config), 4, 1)
            if 4 not in valid:
                raise ValueError(f"Author full-world initialization requires DP=4, got {valid!r}")
            protocol.setdefault("author_dp_preflight", {})[arm] = valid
        protocol["tasks_sha256"] = hashlib.sha256((case / "tasks.jsonl").read_bytes()).hexdigest()
        save(case / "protocol.json", protocol)
        prior = ROOT.parent / "science-diversity-heterogeneous-10-20261208-r1"
        launch = (prior / "launch.sh").read_text().replace(str(prior), str(case))
        (case / "launch.sh").write_text(launch)
        assert manifest(case / "source") == protocol["source_manifest"]
        cases.append(str(case))
    shutil.copy2(SCRIPTS / "run_science_matrix.py", ROOT / "run-matrix.py")
    save(ROOT / "plan.json", {"cases": cases, "node": "29.162.247.148", "groups_per_step": 48,
          "max_total_s": 37200, "wait_budget_s": 1800, "attempts_per_arm": 1,
          "arms": ["rlinf_dynamic", "env_full", "command_static", "episode_static"],
          "source": "Current worktree frozen separately for each step count before launch",
          "scope": "Original public scheduler versus Env, same native Megatron and vLLM execution assets",
          "paper_algorithm1": "Not included. Existing Algorithm 1 plus PSRL result is a policy ablation."})
    print(ROOT)


if __name__ == "__main__":
    main()
