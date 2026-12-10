"""Install common execution guards with separate native-author and Env policy entry points."""

import json
import shutil

import yaml
from prepare_rlinf_science_dynamic import SCRIPTS
from prepare_rollout_resource_comparison import MODULES
from prepare_vision_fleet import replace_once


def validate_conditions(root, arms):
    """Reject workload or host-budget differences outside the declared GPU policies."""
    shared = None
    evidence = {}
    for name in arms:
        arm = root / name
        config = yaml.safe_load((arm / "config.yaml").read_text())
        tools = json.loads((arm / "tools.json").read_text())
        runner = {k: v for k, v in config["runner"].items() if k not in ("output_dir", "experiment_name")}
        signature = {k: config[k] for k in config if k not in ("runner", "science", "cluster")}
        signature["runner"] = runner
        signature["tool_budget"] = {k: tools[k] for k in (
            "pool_slots", "slots_per_gpu", "container_memory_mb", "env_gpu_memory_mb", "gpus",
            "gpu_wait_timeout_s", "benchmarks", "warm_size", "cpu_prepare", "image", "python", "data")}
        if shared is not None and signature != shared:
            raise ValueError(f"Common workload or execution budget differs for {name!r}.")
        shared = signature
        if config["cluster"]["component_placement"]["reward"] != "0-3":
            raise ValueError("All methods need the same four CPU reward workers.")
        if tools["pool_slots"] != 8 or tools["slots_per_gpu"] != 1:
            raise ValueError("The common pool requires eight containers and one command per GPU.")
        evidence[name] = dict(placement=config["cluster"]["component_placement"],
                              gpu_holding=tools["reservation"], elastic=tools["elastic"],
                              resource_backend=tools["resource_backend"], portable_tools=tools["portable_tools"])
    return dict(accepted=True, common=shared, policies=evidence,
                scope="Configuration fairness. Real actions, source identity, workload and cleanup "
                      "are audited after execution.")


def install(source):
    for name in (*MODULES, "paper_request_context.py"):
        shutil.copy2(SCRIPTS / name, source / name)
    executor = source / "rlinf-author/rlinf/hybrid_engines/vllm/vllm_0_8_5/executor.py"
    replace_once(executor,
                 '        distributed_init_method = get_distributed_init_method(\n'
                 '            "127.0.0.1", get_open_port()\n        )\n',
                 '        from rollout_local_rendezvous import create_local_rendezvous\n'
                 '        self._local_rendezvous_dir, distributed_init_method = create_local_rendezvous()\n')
    entry = source / "rlinf-author/examples/reasoning/main_grpo.py"
    replace_once(entry, "    actor_worker_cls = get_actor_worker(cfg)",
                 "    from rollout_training_adapter import actor_class\n"
                 "    actor_worker_cls = actor_class() if cfg.science.get('resource_backend', False) "
                 "else get_actor_worker(cfg)")
    state = source / "science_multiturn_state.py"
    state.write_text(state.read_text() + "\nfrom paper_request_context import install_trajectory_context\n"
                     "install_trajectory_context(ScienceTrajectory)\n")
    worker = source / "rlinf_science_rollout.py"
    replace_once(worker, "            from science_env_bridge import NativeEngineBridge\n",
                 "            from rollout_engine_adapter import MeasuredEngineBridge as NativeEngineBridge\n")
    replace_once(worker,
                 '                result = await rpc(self._cfg.science.socket, "generate", '
                 'ids=ids, remaining=remaining)\n',
                 '                from paper_request_context import ACTIVE_TRAJECTORY\n'
                 '                current = ACTIVE_TRAJECTORY.get()\n'
                 '                result = await rpc(self._cfg.science.socket, "generate", '
                 'ids=ids, remaining=remaining,\n'
                 '                                   session_id=current.task["id"], '
                 'completed_tools=len(current.tools))\n')
    runner = source / "run_rlinf_science_dynamic.py"
    replace_once(runner, '    os.environ["PSRL_RLINF_NODE_GPU_BUDGET"] = "4"\n',
                 '    model_gpu_count = 8 if settings.get("resource_backend", False) else 4\n'
                 '    os.environ["PSRL_RLINF_NODE_GPU_BUDGET"] = str(model_gpu_count)\n')
    replace_once(runner, '                           num_gpus=4, num_cpus=32, include_dashboard=False)',
                 '                           num_gpus=model_gpu_count, num_cpus=32, include_dashboard=False)')
    replace_once(runner, 'str(root / "source/science_env_service.py")',
                 'str(root / "source" / ("rollout_resource_service.py" if settings.get("resource_backend", False) '
                 'else "science_env_service.py"))')

    replace_once(runner, '                status["heartbeat_at"] = time.time()\n',
                 '                from paper_gpu_comparison_runtime import sample_container_limits\n'
                 '                sample_container_limits(settings["tag"], arm)\n'
                 '                status["heartbeat_at"] = time.time()\n')
