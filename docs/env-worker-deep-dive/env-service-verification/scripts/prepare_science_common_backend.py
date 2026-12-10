"""Freeze native RLinf and formal Env arms with identical Science training assets."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import yaml
from experiment_source import manifest
from prepare_rlinf_science_dynamic import SCRIPTS, write
from prepare_rlinf_science_dynamic import main as prepare_native
from prepare_vision_fleet import replace_once


def main(args):
    prepare_native(args)
    root = args.output.resolve()
    source = root / "source"
    sys.path.insert(0, str(source))
    for name in ("science_env_bridge.py", "science_env_service.py", "science_command_service.py",
                 "science_tool_jobs.py", "science_episode_pool.py", "science_episode_owners.py",
                 "compare_science_environment_pool.py",
                 "audit_science_common_backend.py", "audit_science_native_dynamic.py", "experiment_source.py",
                 "partition_prepared_worker.py", "science_migration_policy.py"):
        shutil.copy2(SCRIPTS / name, source / name)
    worker = source / "rlinf-author/rlinf/hybrid_engines/vllm/vllm_0_8_5/worker.py"
    replace_once(worker, "    def offload_model_weights(self) -> None:\n", '''    def determine_available_memory(self):
        available = super().determine_available_memory()
        total = torch.cuda.get_device_properties(self.device).total_memory
        self._science_profile_mb = (total * self.cache_config.gpu_memory_utilization - available) / 1024**2
        return available

    def env_sharing_profile(self):
        return {"transient_mb": self._science_profile_mb,
                "profile_kind": "conservative_peak_including_weights"}

    def offload_model_weights(self) -> None:
''')
    static = root / "rlinf_static"
    base_config = yaml.safe_load((static / "config.yaml").read_text())
    base_tools = json.loads((static / "tools.json").read_text())
    todo = getattr(args, "todo_study", False)
    env_arms = ["episode_static", "command_static", "env_full"]
    if todo:
        env_arms += ["env_full_base", "env_full_warm", "env_full_prepared"]
    for name in env_arms:
        arm = root / name
        arm.mkdir()
        (arm / "episodes").mkdir()
        cfg = json.loads(json.dumps(base_config))
        tag = f"env-common-{name}-" + hashlib.sha256(str(root).encode()).hexdigest()[:8]
        socket = f"/tmp/{tag}.sock"
        cfg["runner"].update(output_dir=str(arm), experiment_name=name)
        cfg["science"] = {"socket": socket, "output": str(arm), "env_backend": True, "node_ip": args.node}
        (arm / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        settings = dict(base_tools, output=str(arm), tag=tag, socket=socket, router_name=tag,
                        backend="env", reservation="episode" if name == "episode_static" else "command",
                        pool_slots=16, env_gpu_memory_mb=4096, gpu_wait_timeout_s=1200,
                        elastic=name.startswith("env_full"))
        settings.update(warm_size=0, cpu_prepare=False, migration={"enabled": False})
        if todo:
            warm_arms = ("command_static", "env_full", "env_full_warm", "env_full_prepared")
            settings["warm_size"] = 4 if name in warm_arms else 0
            settings["cpu_prepare"] = name in ("command_static", "env_full", "env_full_prepared")
            settings["migration"] = {"enabled": name == "env_full", "minimum_progress_tokens": 16,
                                     "prefill_tokens_per_s": 2000, "fixed_s": 2,
                                     "destination_interference_s_per_request": .5, "minimum_saved_s": 5}
        from psrl.workers.env_service.types import EnvUnit
        from science_env_service import router_config

        for unit in router_config(settings)["units"]:
            EnvUnit.from_mapping(unit)
        write(arm / "tools.json", settings)
    protocol = json.loads((root / "protocol.json").read_text())
    protocol.update(
        stage="Common native Megatron and vLLM backend with formal Env execution and partition control",
        arms=["rlinf_dynamic", *env_arms],
        source_manifest=manifest(source),
        max_queue_s=(len(env_arms) + 1) * protocol["max_arm_s"] + 600,
        scope="Native RLinf managers and actor resizing stay unchanged in the native arm. "
              "Env arms use formal EnvRouter, ledger, identity attribution, managed execution and control gates. "
              "The experimental bridge maps native engines to generation admission, resident sharing and level-one "
              "sleep restoration. Full uses the production independent-idle PartitionPolicy. "
              "All arms use identical tasks, model and training code. Whole-job timing includes each service startup "
              "and verified cleanup. The common Docker daemon preparation is outside arm timing.",
        control={"env_full": {"independent_idle_history": True, "shrink_window_s": 10,
                              "model_headroom_mb": 8192, "safety_margin_mb": 1024,
                              "shared_commands_per_gpu": 1, "borrowed_commands_per_gpu": 2},
                 "weight_sync": "Restore all borrowed replicas at the step barrier before native synchronization",
                 "mps": False, "same_step_restore": "Level one preserves current weights and resets prefix cache"},
    )
    protocol["comparison_conditions"] = {
        "common": {"model": "DeepSeek-R1-Distill-Qwen-1.5B", "precision": "float16",
                   "benchmarks": base_tools["benchmarks"], "tool_epochs": protocol["tool_epochs"],
                   "gpu_model": "H20", "gpu_count": 8, "dedicated_gpu_slots": 2,
                   "container_cpus": 2, "container_memory_mib": 8192,
                   "max_sequence_tokens": 1024, "max_tokens_per_model_request": 96,
                   "generation_max_running_per_replica": 8, "mps": False,
                   "training_backend": "Author Megatron 0.11 and vLLM 0.8.5",
                   "timing": "Arm entry through physical cleanup. Common Docker daemon preparation excluded."},
        "episode_static": {"gpu_holding": "trajectory", "container_lifecycle": "one per trajectory",
                           "max_containers": 8, "formal_env_cleanup": True, "shared_gpu": False,
                           "whole_gpu_borrow": False, "native_dynamic_policy": False},
        "command_static": {"gpu_holding": "command", "container_lifecycle": "reset and reuse",
                           "max_containers": 16, "formal_env_cleanup": True, "shared_gpu": False,
                           "whole_gpu_borrow": False, "native_dynamic_policy": False},
        "env_full": {"gpu_holding": "command", "container_lifecycle": "reset and reuse",
                     "max_containers": 16, "formal_env_cleanup": True, "shared_gpu": True,
                     "whole_gpu_borrow": True, "native_dynamic_policy": False},
        "rlinf_dynamic": {"gpu_holding": "fixed tool worker", "container_lifecycle": "resident per worker",
                          "max_containers": 8, "formal_env_cleanup": False, "shared_gpu": False,
                          "whole_gpu_borrow": False, "native_dynamic_policy": True},
        "interpretation": "Command versus full isolates sharing and borrowing with the same container pool. "
                          "Episode versus Command combines GPU holding granularity and cross-trajectory reuse. "
                          "Native dynamic preserves author request migration and actor resizing. "
                          "Container count and host resource caps are method differences, recorded explicitly.",
    }
    protocol["todo_study"] = todo
    protocol["optimization_settings"] = {
        name: {key: json.loads((root / name / "tools.json").read_text()).get(key)
               for key in ("warm_size", "cpu_prepare", "migration")} for name in env_arms
    }
    if todo:
        protocol["comparison_conditions"]["optimization_scope"] = (
            "Command static and final full both use CPU warmup and prepared execution. "
            "Full base, warm, prepared, final isolate cumulative additions on identical tasks. "
            "Migration costs are configured estimates. Decisions and actual handoffs are recorded separately."
        )
    else:
        protocol["comparison_conditions"]["optimization_scope"] = (
            "Container reuse retained. New warmup, CPU prepared execution and Env generation migration disabled. "
            "Native RLinf generation migration and actor resizing retained."
        )
    write(root / "protocol.json", protocol)
    shutil.copy2(SCRIPTS / "prepare_science_common_backend.py", root / "prepare-common.py")
    (root / "prepared.json").write_text(json.dumps({"arms": protocol["arms"], "complete": True}) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, default=Path("/tmp/psrl-native-baselines-20261204/rlinf"))
    parser.add_argument("--node", default="29.162.247.148")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--todo-study", action="store_true")
    parser.add_argument("--workload", choices=("vision", "language", "heterogeneous"), default="vision")
    parser.add_argument("--nlp-assets", type=Path)
    parser.add_argument("--fineweb-source", type=Path)
    main(parser.parse_args())
