"""Prepare author GPU policies on the common Megatron, vLLM and Science backend."""

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import yaml
from science_tool_profiles import PROFILES, add_tool_arguments
from author_common_backend import install, validate_conditions
from author_gpu_policy import apply_static, verify_sources
from experiment_source import manifest
from prepare_rlinf_science_dynamic import DEFAULT_TOOL_EPOCHS, REPO, SCRIPTS, write
from prepare_rollout_resource_comparison import partition_dataset
from prepare_science_common_backend import main as prepare_common
from prepare_vision_fleet import replace_once


def main(args):
    if args.stage == "comparison" and args.plan is None:
        raise ValueError("The author static comparison needs a measured, frozen placement plan.")
    args.steps = getattr(args, "steps", 2) if args.stage == "comparison" else 1
    if args.stage == "comparison" and args.steps not in (2, 10):
        raise ValueError("Formal comparisons require two or ten policy steps.")
    max_arm_s = getattr(args, "max_arm_s", None)
    if max_arm_s is None:
        max_arm_s = 3600 if args.steps == 10 else 1500
    if max_arm_s <= 150:
        raise ValueError("The arm budget must cover the 150-second cleanup reserve.")
    max_new_tokens = getattr(args, "max_new_tokens", 96)
    seq_length = getattr(args, "seq_length", 1024)
    if not 1 <= max_new_tokens < seq_length:
        raise ValueError("The generation budget must fit within the sequence length.")
    args.todo_study = False
    profile_name = getattr(args, "tool_profile", "classic")
    profile = PROFILES[profile_name]
    late_bind = getattr(args, "late_bind_containers", False)
    env_binding = profile.resolve_binding(getattr(args, "env_binding", "default"))
    bert = getattr(args, "env_preload_bert", False)
    local_tf = getattr(args, "env_local_transformers", False)
    if profile.shared_bert and (bert or late_bind):
        raise ValueError("The ready16 profile already sets shared BERT import and Env-only first-ready binding.")
    if (bert or local_tf or profile.shared_bert) and (not profile.cpu_import_parent or args.workload == "vision"):
        raise ValueError("Transformer options require a CPU import parent with a language or mixed workload.")
    scripts = (
        "science_tf_local.py", "science_import_parent.py", "science_tool_profiles.py",
        "author_gpu_policy.py", "author_cost_probe.py", "science_native_generation.py",
        "native_owned_cleanup.py", "check_science_token_contract.py",
    )
    missing = [name for name in scripts if not (SCRIPTS / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete Science snapshot before dataset preparation: {missing}")
    prepare_common(args)
    root = args.output.resolve()
    source = root / "source"
    for name in scripts:
        shutil.copy2(SCRIPTS / name, source / name)
    install(source)
    author_files = verify_sources(source / "rlinf-author", root / "author.tar")
    entry = source / "rlinf-author/examples/reasoning/main_grpo.py"
    replace_once(entry, "    actor_worker_cls = actor_class() if cfg.science.get('resource_backend', False) "
                 "else get_actor_worker(cfg)",
                 "    from author_cost_probe import instrument_actor\n"
                 "    actor_worker_cls = instrument_actor(actor_class() if cfg.science.get('resource_backend', False) "
                 "else get_actor_worker(cfg))")
    replace_once(entry, '        inference_worker_cls = get_inference_backend_worker(cfg, "actor")',
                 '        from author_cost_probe import instrument_actor\n'
                 '        inference_worker_cls = instrument_actor(get_inference_backend_worker(cfg, "actor"))')
    runner = source / "run_rlinf_science_dynamic.py"
    content = runner.read_text()
    start = content.index("        ids = []\n", content.index("    finally:", content.index("def run_arm(")))
    end = content.index("        ray.shutdown()\n", start)
    runner.write_text(content[:start] + "        from native_owned_cleanup import cleanup_owned\n"
                      + '        status["container_cleanup"] = cleanup_owned(settings["tag"])\n' + content[end:])
    replace_once(runner, '        if status["status"] == "completed_workload" and final["idle"]:',
                 '        if status["status"] == "completed_workload" and final["idle"]'
                 ' and status["container_cleanup"]["complete"]:')
    replace_once(runner, '        nodes = [n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]]',
                 '        from native_owned_cleanup import restore_cleanup_signal\n'
                 '        restore_cleanup_signal()\n'
                 '        nodes = [n["NodeManagerAddress"] for n in ray.nodes() if n["Alive"]]')
    arms = {"calibration": ["rlinf_author_profile"],
            "integration": ["dynarl_author", "episode_static", "env_full"],
            "comparison": ["episode_static", "command_static", "rlinf_author", "dynarl_author", "env_full"],
            }[args.stage]
    plan = json.loads(args.plan.read_text()) if args.plan else None
    if plan is not None:
        if plan["author_files"] != author_files or plan["test_sample_independent"] is not True:
            raise ValueError("The author plan lacks matching source and independent profiling evidence.")
        shutil.copy2(args.plan, root / "author-plan.json")
    template_tools = json.loads((root / "command_static/tools.json").read_text())
    selections = partition_dataset(root / "datasets", args.stage == "calibration", template_tools["benchmarks"])
    if plan is not None:
        calibrated = plan["calibration_selections"]
        if set(calibrated) != set(selections) or any(
            calibrated[key][1] > selections[key][0] for key in selections
        ):
            raise ValueError("Evaluation samples overlap or differ from the independent calibration workload.")
    for name in arms:
        arm = root / name
        arm.mkdir(exist_ok=True)
        resource = name in ("episode_static", "command_static", "env_full")
        original = name if resource else "rlinf_dynamic" if name == "dynarl_author" else "rlinf_static"
        config = yaml.safe_load((root / original / "config.yaml").read_text())
        config["algorithm"]["sampling_params"]["max_new_tokens"] = max_new_tokens
        config["runner"]["seq_length"] = seq_length
        tag = "author-" + hashlib.sha256(str(arm).encode()).hexdigest()[:16]
        socket = "/tmp/" + tag + ".sock"
        config["runner"].update(output_dir=str(arm), experiment_name=name)
        config["rollout"]["vllm"]["enable_prefix_caching"] = True
        config["science"].update(socket=socket, output=str(arm), env_backend=resource,
                                 resource_backend=resource,
                                 formal_tools=True, paper_priority=False, author_profile=args.stage == "calibration")
        if resource:
            config["cluster"].update(auto_scheduler=False, use_pre_process_policy=False)
            config["cluster"]["component_placement"]["rollout"] = "1-2,4-7"
            config["science"].update(node_ip=args.node)
        elif name == "rlinf_author_profile":
            apply_static(config, {"mode": "collocated", "devices": 4,
                                  "placements": {"actor": list(range(4)), "rollout": list(range(4))}})
        elif name == "rlinf_author":
            apply_static(config, plan["plan"])
        elif args.wait_before_last_iter or profile_name == "ready16":
            config["cluster"]["use_wait_before_last_iter_policy"] = True
        config["cluster"]["component_placement"]["reward"] = "0-3"
        if args.stage == "calibration":
            # Separate task IDs and prompts from evaluation before collecting any measured costs.
            rows = [json.loads(line) for line in (root / "tasks.jsonl").read_text().splitlines()]
            for index, row in enumerate(rows):
                row["prompt"] = row["prompt"].replace(f"task {index}:", f"calibration task {index + 100000}:")
            tasks = root / "calibration-tasks.jsonl"
            tasks.write_text("".join(json.dumps(row) + "\n" for row in rows))
            config["data"]["train_data_paths"] = [str(tasks)]
        (arm / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        settings = dict(template_tools, output=str(arm), socket=socket, tag=tag, router_name=tag,
                        elastic=False, warm_size=0, cpu_prepare=False,
                        reservation="command", migration={"enabled": False})
        settings.update(resource_backend=resource, elastic=name == "env_full", portable_tools=True,
                        pooled_episode=name == "episode_static",
                        reservation="episode" if name == "episode_static" else "command",
                        resource_policy=name, groups=config["data"]["rollout_batch_size"],
                        policy_steps=args.steps, generation_devices=[1, 2, 4, 5, 6, 7],
                        integration_probe=False)
        settings.update(profile.settings(name, bert=bert, local_tf=local_tf, env_binding=env_binding), late_bind=late_bind)
        write(arm / "tools.json", settings)
    write(root / "fairness-config-audit.json", validate_conditions(
        root, arms, profile_name=profile_name, bert=bert, local_tf=local_tf, env_binding=env_binding
    ))
    protocol = json.loads((root / "protocol.json").read_text())
    protocol.update(dataset_selections=selections, stage="author_" + args.stage, arms=arms,
                    author_policy_files=author_files,
                    source_manifest=manifest(source), max_arm_s=max_arm_s,
                    max_queue_s=max_arm_s * len(arms) + 180,
                    scope="Released author scheduling on identical Megatron/vLLM and formal Science tools. "
                          f"Four initial tool GPUs and {profile.pool_slots} reusable containers. "
                          "RLinf executes its searched temporal or spatial placement. DynaRL retains native "
                          "preprocessing, workload migration, actor resizing, inference completion release "
                          "and the configured final-iteration policy. No local equal-card rule.")
    protocol["comparison_conditions"] = {
        "common": {"model": "DeepSeek-R1-Distill-Qwen-1.5B", "precision": "float16",
                   "benchmarks": template_tools["benchmarks"], "container_pool": profile.pool_slots,
                   "shared_bert": profile.shared_bert, "commands_per_gpu": profile.slots_per_gpu or None, "tool_profile": profile_name,
                   "model_gpus": [0, 1, 2, 3], "environment_gpus": [4, 5, 6, 7], "mps": False,
                   "tool_epochs": protocol["tool_epochs"], "max_new_tokens": max_new_tokens,
                   "seq_length": seq_length},
        "policy_sources": {name: ("Env policy or static control" if name in
            ("episode_static", "command_static", "env_full") else "Author source, unmodified scheduling modules")
                           for name in arms},
        "env_only_options": {"preload_bert": bert, "local_transformers": local_tf, "binding": env_binding},
        "tool_adapter": f"All groups use {profile.pool_slots} reusable containers, identical resource limits "
                        "and portable tools. "
                        "Episode retains one GPU phase through trajectory completion. "
                        f"External tool placement for author policies is {profile.settings('rlinf_author')['command_placement_policy']}. "
                        "Env full additionally shares and borrows model GPUs through the resource controller.",
    }
    protocol["profile_contract"] = {"late_bind": late_bind, "tool_profile": profile_name, "model": config["rollout"]["model"]["model_path"],
        "groups": config["data"]["rollout_batch_size"], "group_size": config["algorithm"]["group_size"],
        "tool_epochs": protocol["tool_epochs"],
        "max_new_tokens": max_new_tokens,
        "seq_length": config["runner"]["seq_length"],
        "max_running_requests": config["rollout"]["max_running_requests"],
        "runtime_source": {key: value for key, value in manifest(source).items()
                           if key not in ("author-plan.json",)}}
    if plan is not None:
        # The offline audit does not participate in GPU execution or measured costs.
        measured = dict(plan["profile_contract"])
        measured.setdefault("tool_profile", "classic")
        measured.setdefault("late_bind", False)
        measured.setdefault("tool_epochs", DEFAULT_TOOL_EPOCHS)
        measured.setdefault("max_new_tokens", 96)
        current = dict(protocol["profile_contract"])
        for contract in (measured, current):
            contract["runtime_source"] = {key: value for key, value in contract["runtime_source"].items()
                                          if key != "audit_science_common_backend.py"}
        if measured != current:
            raise ValueError("Measured author profile does not match the frozen execution contract.")
        protocol["calibration_audit_change"] = {
            "measured": plan["profile_contract"]["runtime_source"].get("audit_science_common_backend.py"),
            "current": protocol["profile_contract"]["runtime_source"].get("audit_science_common_backend.py"),
            "scope": "Offline acceptance only, all measured runtime files must match."}
    write(root / "protocol.json", protocol)
    write(root / "prepared.json", {"complete": True, "arms": arms, "stage": protocol["stage"]})
    native = args.author_repo.parent
    paths = [source / "rlinf-author", source, native / "megatron", native / "reshard"]
    lines = ["#!/usr/bin/env bash", "set -euo pipefail",
             "source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh >/dev/null",
             "export PSRL_WORKSPACE=" + shlex.quote(str(REPO)),
             "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 "
             "OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2",
             "export CPATH=" + shlex.quote(str(native / "cpython311/Include")),
             "export TRITON_CACHE_DIR=" + shlex.quote(str(native / "triton-cache")),
             "export CUDA_HOME=/usr/local/cuda DOCKER_HOST=unix:///tmp/psrl-vision-docker-20261129/docker.sock",
             "export RLINF_CODE_WORKING_DIR=" + shlex.quote(str(source / "rlinf-author/rlinf")),
             "export PYTHONPATH=" + shlex.quote(":".join(map(str, paths))),
             "unset RAY_ADDRESS DOCKER_CONTEXT DYNA_RL_PRIORITY_TRACE",
             shlex.join([str(native / "native311/bin/python"), str(source / "check_science_token_contract.py"),
                         "--model", config["rollout"]["model"]["model_path"],
                         "--output", str(root / "token-contract-preflight.json")]),
             "exec " + shlex.join([str(native / "native311/bin/python"), "-u",
                                    str(source / "run_rlinf_science_dynamic.py"),
                                    "--root", str(root), "--arms", *arms])]
    (root / "launch.sh").write_text("\n".join(lines) + "\n")
    shutil.copy2(Path(__file__), root / "prepare-author.py")
    subprocess.run(["bash", "-n", str(root / "launch.sh")], check=True)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--stage", choices=("calibration", "integration", "comparison"), required=True)
    parser.add_argument("--steps", type=int, choices=(2, 10), default=2)
    add_tool_arguments(parser)
    parser.add_argument("--max-arm-s", type=int)
    parser.add_argument("--tool-epochs", type=int, default=DEFAULT_TOOL_EPOCHS)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--seq-length", type=int, default=1024)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--wait-before-last-iter", action="store_true")
    parser.add_argument("--workload", choices=("vision", "language", "heterogeneous"), default="vision")
    parser.add_argument("--nlp-assets", type=Path)
    parser.add_argument("--fineweb-source", type=Path)
    main(parser.parse_args())
