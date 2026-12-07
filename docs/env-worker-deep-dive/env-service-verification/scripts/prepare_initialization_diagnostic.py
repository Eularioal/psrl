"""Prepare the zero-pressure vision case and stop before any rollout is dispatched."""

import argparse
import hashlib
import json
from pathlib import Path

from experiment_source import manifest
from prepare_vision_fleet import BASE_ARMS, prepare, read, replace_once, save

BOUNDARY = '        # Start data pipeline\n'
READY = '''        # This common diagnostic patch exits before any dispatcher starts.
        import json as startup_json
        import os as startup_os
        from pathlib import Path as StartupPath

        startup_settings = StartupPath(startup_os.environ["PARTITION_SETTINGS"])
        startup_result = {
            "ready_at": time.time(),
            "boundary": "Models, initial weights, GPU bindings and pipeline managers ready. No dispatch.",
            "training_steps": self.global_steps,
            "total_training_steps_configured": self.total_training_steps,
        }
        (startup_settings.parent / "initialization-ready.json").write_text(
            startup_json.dumps(startup_result, indent=2) + "\\n"
        )
        psrl_logger.info("Initialization diagnostic ready. Exiting before rollout dispatch.")
        return

'''


def prepare_diagnostic(args):
    """Freeze current application code and apply one shared observation-only patch."""
    prepare(argparse.Namespace(
        output=args.output, node=args.node, local_python_site=args.local_python_site,
        study="pressure", groups=20, rollout_replicas=3, steps=[2],
        resident_pressure_gib=0, dedicated_gpu_budget_mib=92160,
        arm_order=BASE_ARMS, arm_timeout_s=1200, episode_timeout_s=900,
        gpu_wait_timeout_s=600, serial_source=None, budget_s=4200,
    ))
    root = args.output.resolve()
    case = root / "g20-2"
    # A training queue must never consume these diagnostic arms.
    (root / "STOP").write_text("Initialization diagnostics only. Do not launch the training queue.\n")
    common_hash = None
    for policy in BASE_ARMS:
        arm = case / policy
        source = arm / "source"
        trainer = source / "psrl/trainer/ppo/ray_trainer.py"
        before = hashlib.sha256(trainer.read_bytes()).hexdigest()
        replace_once(trainer, BOUNDARY, READY + BOUNDARY)
        after = hashlib.sha256(trainer.read_bytes()).hexdigest()
        design = read(arm / "design.json")
        design["args"]["initialization_only"] = True
        design.update(
            steps_per_arm=0, training_episodes_per_arm=0,
            comparison="Initialization only with identical 2-step vision configuration. Zero dispatched work.",
            diagnostic_patch={"file": "psrl/trainer/ppo/ray_trainer.py", "before": before, "after": after},
        )
        save(arm / "design.json", design)
        current = manifest(source)
        if common_hash is not None and common_hash != current:
            raise ValueError("Initialization diagnostic sources must match across policies.")
        common_hash = current
        save(arm / "source-manifest.json", current)
    plan = read(root / "plan.json")
    plan.update(
        status="prepared_not_launched", scope="Initialization only. No new training experiments.",
        boundary="From arm launch to managers bound, before any rollout dispatcher starts.",
        per_arm_budget_s=1200, attempts_per_arm=1,
        gpu_precondition="All eight devices must be physically free at launch. No automatic waiting.",
        actual_work={"steps": 0, "trajectories": 0, "commands": 0, "model_requests": 0},
    )
    save(root / "plan.json", plan)
    save(root / "initialization-common-patch.json", {"boundary": BOUNDARY, "insertion": READY})


def run_diagnostic(arm):
    """Run exactly one prepared diagnostic with a physical release check and no retry."""
    from partition_followup import run_prepared

    arm = arm.resolve()
    design = read(arm / "design.json")
    if not design["args"].get("initialization_only") or design["steps_per_arm"] != 0:
        raise ValueError("Refusing to run a training arm through the initialization diagnostic.")
    if (arm / "supervisor.json").exists():
        raise ValueError("Use a new output directory for another initialization attempt.")
    if manifest(arm / "source") != read(arm / "source-manifest.json"):
        raise ValueError("The frozen initialization source changed.")
    args = argparse.Namespace(**design["args"], budget_s=1200)
    args.output = arm
    run_prepared(args, arm / "source", gpu_indices=range(8))
    if read(arm / "supervisor.json")["status"] != "complete":
        raise RuntimeError("Initialization diagnostic failed. Inspect the preserved evidence before retrying.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-arm", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--node")
    parser.add_argument("--local-python-site", type=Path)
    args = parser.parse_args()
    if args.run_arm:
        run_diagnostic(args.run_arm)
    elif args.output and args.node and args.local_python_site:
        prepare_diagnostic(args)
    else:
        parser.error("Preparation needs output, node and local-python-site, or supply one run-arm.")
