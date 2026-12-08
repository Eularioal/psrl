"""Freeze a native Science acceptance run for DynaRL request priority."""

import argparse
import json
import shutil
from pathlib import Path

import yaml
from experiment_source import manifest
from prepare_native_dynarl import prepare
from prepare_rlinf_science_dynamic import SCRIPTS, write
from prepare_vision_fleet import replace_once


def install_priority(source):
    """Install the same request metadata and engine adapter in a fresh snapshot."""
    for filename in ("paper_request_context.py", "paper_vllm_priority.py"):
        shutil.copy2(SCRIPTS / filename, source / filename)
    state = source / "science_multiturn_state.py"
    state.write_text(
        state.read_text()
        + (
            "\nfrom paper_request_context import install_trajectory_context\n"
            "install_trajectory_context(ScienceTrajectory)\n"
        )
    )
    worker = source / "rlinf-author/rlinf/workers/rollout/vllm/vllm_worker.py"
    replace_once(
        worker,
        "            request_id = str(next(self._request_counter))\n",
        "            from paper_request_context import request_id as paper_request_id\n"
        "            request_id = paper_request_id(str(next(self._request_counter)))\n",
    )
    replace_once(
        worker,
        "        engine_args: EngineArgs = EngineArgs(**engine_kwargs)\n",
        '        if self._cfg.science.get("paper_priority", False):\n'
        '            engine_kwargs["scheduler_cls"] = "paper_vllm_priority.DynaRLScheduler"\n'
        "        engine_args: EngineArgs = EngineArgs(**engine_kwargs)\n",
    )


def main(args):
    args.profile = args.output / "unused-profile.json"
    prepare(args)
    root = args.output.resolve()
    source = root / "source"
    install_priority(source)
    config_path = root / "rlinf_dynamic/config.yaml"
    config = yaml.safe_load(config_path.read_text())
    config["science"]["paper_priority"] = True
    config["rollout"]["vllm"]["enable_prefix_caching"] = True
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    protocol = json.loads((root / "protocol.json").read_text())
    protocol.update(
        arms=["rlinf_dynamic"],
        calibration=True,
        source_manifest=manifest(source),
        baseline_identity="Native RLinf migration with reconstructed DynaRL Algorithm 2 acceptance only.",
        policy_scope="Request ordering integration, not a complete DynaRL performance baseline.",
        profiling_scope="No throughput predictor calibration or performance comparison.",
    )
    write(root / "protocol.json", protocol)
    shutil.copy2(Path(__file__), root / "prepare-priority.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--groups", type=int, default=48)
    main(parser.parse_args())
