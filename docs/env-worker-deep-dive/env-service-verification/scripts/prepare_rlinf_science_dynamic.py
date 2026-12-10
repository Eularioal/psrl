"""Freeze current Science code and unchanged author dynamic scheduling logic."""

import argparse
import contextlib
import hashlib
import inspect
import json
import shutil
import subprocess
import tarfile
import uuid
from pathlib import Path

import yaml
from experiment_source import freeze_current, manifest
from prepare_vision_fleet import replace_once

COMMIT = "0488c53be432f76233f83d6429bd4bd65a732138"
DEFAULT_TOOL_EPOCHS = 32
SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parents[3]
RESULTS = SCRIPTS.parent / "results"
REFERENCE = RESULTS / "psrl-command-pool-training-20261207-r2/g20-2/command_elastic_pool"
FILES = ["science_multiturn_state.py", "science_rollout_result.py", "rlinf_science_rollout.py", "rlinf_vision_pool.py",
         "rlinf_science_tool_worker.py", "compare_rlinf_science_tools.py", "run_rlinf_science_dynamic.py",
         "science_native_generation.py", "science_env_bridge.py", "author_cost_probe.py"]


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main(args):
    steps = args.steps
    if steps < 1:
        raise ValueError("Policy steps must be positive.")
    tool_epochs = getattr(args, "tool_epochs", DEFAULT_TOOL_EPOCHS)
    if not 1 <= tool_epochs <= 1024:
        raise ValueError("Science tool training epochs must be between 1 and 1024.")
    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    source = root / "source"
    source.mkdir()
    shutil.copy2(REFERENCE.parents[1] / "poll-runtime.py", root / "poll-runtime.py")
    archive_path = root / "author.tar"
    subprocess.run(["git", "-C", str(args.author_repo), "archive", "-o", str(archive_path), COMMIT],
                   check=True, timeout=90)
    author = source / "rlinf-author"
    author.mkdir()
    with tarfile.open(archive_path) as archive:
        archive.extractall(author, filter="data")
    patch = SCRIPTS / "rlinf-author-h20-compat.patch"
    shutil.copy2(patch, root / patch.name)
    subprocess.run(["patch", "-p1", "--batch", "--forward", "-i", str(root / patch.name)],
                   cwd=author, check=True, timeout=30, capture_output=True)
    with (root / "freeze.log").open("w") as log, contextlib.redirect_stdout(log):
        freeze_current(REPO, source, root)
    vision = source / "examples/mlgym_bench/vision.py"
    replace_once(vision, "*, epochs=2, training_hook=None", "*, epochs=2, training_hook=None, learning_rate=3e-3")
    replace_once(vision, "lr=3e-3)", "lr=learning_rate)")
    namespace = {"__name__": "vision_preflight"}
    exec(compile(vision.read_text(), str(vision), "exec"), namespace)
    inspect.signature(namespace["evaluate"]).bind(
        "train", Path("public"), Path("model.pt"), Path("private"), epochs=tool_epochs, learning_rate=0.001
    )
    for name in FILES:
        shutil.copy2(SCRIPTS / name, source / name)
    shutil.copy2(SCRIPTS / "partition_vision_worker.py", source / "partition_worker.py")
    shutil.copytree(REFERENCE / "source/bootstrap", source / "bootstrap",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(REFERENCE.parent / "datasets", root / "datasets")
    replace_once(author / "examples/reasoning/main_grpo.py",
                 "rollout_worker_cls = get_rollout_backend_worker(cfg)",
                 "from rlinf_science_rollout import ScienceVLLMWorker\n    rollout_worker_cls = ScienceVLLMWorker")
    replace_once(author / "rlinf/runners/reasoning_runner.py",
                 "                    self.global_steps += 1\n",
                 '''                    self.global_steps += 1
                    import json as science_json
                    import time as science_time
                    print("SCIENCE_STEP_AUDIT=" + science_json.dumps({
                        "step": self.global_steps, "at": science_time.time(),
                        "rollout": actor_rollout_metrics, "training": actor_training_metrics,
                    }, default=float), flush=True)
''')
    replace_once(author / "rlinf/workers/rollout/vllm/vllm_worker.py",
                 """                        rollout_result = RolloutResult.from_vllm_seq_group(
                            group,
                            self._return_logprobs,
                        )""",
                 "                        rollout_result = self.make_science_result(group)")
    replace_once(source / "rlinf_vision_pool.py",
                 '            folder = Path(self.settings["output"]) / task_id\n',
                 '            folder = Path(self.settings["output"]) / task_id\n'
                 '            folder.mkdir(parents=True, exist_ok=True)\n')
    replace_once(source / "rlinf_vision_pool.py",
                 '        requests = Channel.create(f"{settings[\'tag\']}-requests")',
                 '''        checked = set()
        for assignment in assignments:
            if assignment["index"] in checked:
                continue
            probe = docker(["exec", assignment["container"], settings["python"], "-c",
                            "import torch; assert (torch.arange(32, device='cuda')+1).sum().item()==528"],
                           timeout=60)
            checked.add(assignment["index"])
        requests = Channel.create(f"{settings['tag']}-requests")''')
    workload = getattr(args, "workload", "vision")
    visual = ["imageClassificationCifar10", "imageCaptioningCOCO"]
    language = ["languageModelingFineWeb", "naturalLanguageInferenceMNLI"]
    benchmarks = {"vision": visual, "language": language, "heterogeneous": visual + language}[workload]
    if workload != "vision":
        if args.nlp_assets is None or args.fineweb_source is None:
            raise ValueError("Language tasks require explicit assets and FineWeb source.")
        for task in language:
            shutil.copytree(args.nlp_assets / task, root / "datasets" / task)
        shutil.copytree(args.nlp_assets / "bert", root / "datasets/bert")
        shutil.copy2(args.fineweb_source, root / "datasets/languageModelingFineWeb/upstream.py")
        shutil.copy2(args.nlp_assets / "model.json", root / "datasets/nlp-model-provenance.json")
    dataset = root / "tasks.jsonl"
    with dataset.open("w") as out:
        for i in range(16 * steps):
            benchmark = benchmarks[i % len(benchmarks)]
            row = {"prompt": f"Science task {i}: train {benchmark}. Choose one learning rate from "
                   "0.0003, 0.001, 0.003. Give the number first, then a brief explanation.\nAssistant:",
                   "solutions": [json.dumps({"benchmark": benchmark, "epochs": tool_epochs})]}
            out.write(json.dumps(row) + "\n")
    template = RESULTS / "rlinf-original-dynamic-20261207/author-model-legacy-wake/probe.yaml"
    cfg = yaml.safe_load(template.read_text())
    cfg["runner"].update(seq_length=1024, max_steps=steps, max_epochs=1)
    cfg["actor"]["optim"]["loss_scale"] = 1
    cfg["rollout"].update(max_running_requests=8)
    cfg["rollout"]["vllm"].update(max_num_batched_tokens=2048)
    cfg["data"].update(train_data_paths=[str(dataset)], max_prompt_length=256, shuffle=False)
    cfg["algorithm"]["sampling_params"]["max_new_tokens"] = 96
    for name in ("rlinf_dynamic", "rlinf_static"):
        arm = root / name
        arm.mkdir()
        (arm / "episodes").mkdir()
        tag = "science-native-" + uuid.uuid4().hex[:8]
        socket = "/tmp/" + tag + ".sock"
        cfg["cluster"].update(auto_scheduler=name == "rlinf_dynamic",
                               use_pre_process_policy=name == "rlinf_dynamic")
        cfg["runner"].update(output_dir=str(arm), experiment_name=name)
        cfg["science"] = {"socket": socket, "output": str(arm)}
        (arm / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        write(arm / "tools.json", {
            "source": str(source), "output": str(arm / "episodes"), "data": str(root / "datasets"),
            "bootstrap": str(source / "bootstrap"), "tag": tag, "socket": socket, "node_ip": args.node,
            "python": "/apdcephfs_zwfy10/share_303541817/lhy/anaconda3/envs/psrl_smg_new/bin/python",
            "author_commit": COMMIT, "gpus": [4, 5, 6, 7], "slots_per_gpu": 2,
            "image": "psrl-vision-runtime:20261129", "container_memory_mb": 8192,
            "benchmarks": benchmarks, "wait_timeout_s": 1200, "command_timeout_s": 285,
        })
    scheduler = manifest(author / "rlinf/scheduler/dynamic_scheduler")
    with tarfile.open(archive_path) as archive:
        original = {
            key: hashlib.sha256(archive.extractfile("rlinf/scheduler/dynamic_scheduler/" + key).read()).hexdigest()
            for key in scheduler
        }
    if original != scheduler:
        raise RuntimeError("Author dynamic scheduling logic changed during preparation.")
    write(root / "protocol.json", {
        "stage": "Native dynamic Science integration and same-backend scheduler ablation",
        "author_commit": COMMIT, "scheduler_files": scheduler, "scheduler_unchanged": True,
        "source_manifest": manifest(source), "data_manifest": manifest(root / "datasets"),
        "steps": steps, "groups_per_step": 16, "trajectories_per_group": 2,
        "workload": workload, "benchmarks": benchmarks, "tool_epochs": tool_epochs,
        "expected": {"trajectories": 32 * steps, "commands": 64 * steps, "logical_model_requests": 96 * steps},
        "gpu_roles": {"initial_actor": [0], "initial_rollout": [1, 2], "inference": [3], "tools": [4, 5, 6, 7]},
        "max_arm_s": 2850 if steps <= 2 else 3600, "attempts_per_arm": 1, "stop_on_first_failure": True,
        "scope": "Original dynamic managers, online actor scaling and migration stay enabled. "
                 "Task adapters retain pending tools and mask tool observations. "
                 "Static arm uses the same training backend. Env full comparison follows integration acceptance.",
    })
    shutil.copy2(SCRIPTS / "prepare_rlinf_science_dynamic.py", root / "prepare.py")
    print(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--steps", type=int, default=2)
    main(parser.parse_args())
