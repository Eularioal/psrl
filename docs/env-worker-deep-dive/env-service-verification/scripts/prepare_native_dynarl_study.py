"""Prepare one frozen native DynaRL and Env study with bounded independent profiling."""

import argparse
import hashlib
import json
import shlex
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

from experiment_source import manifest
from prepare_native_dynarl import prepare
from prepare_rlinf_science_dynamic import COMMIT, REPO, SCRIPTS, write


def main(args):
    root = args.output.resolve()
    root.mkdir(exist_ok=False, parents=True)
    harness_before = manifest(SCRIPTS)
    cases = []
    for name, steps in (("calibration", 2), ("g48-2", 2), ("g48-10", 10)):
        case = root / name
        prepare(SimpleNamespace(output=case, steps=steps, groups=48, node=args.node,
                                profile=root / "profile.json", author_repo=args.author_repo))
        if name == "calibration":
            path = case / "tasks.jsonl"
            path.write_text(path.read_text().replace("Science task ", "Science calibration task "))
        protocol = json.loads((case / "protocol.json").read_text())
        arms = ["rlinf_dynamic"] if name == "calibration" else protocol["arms"]
        protocol.update(arms=arms, calibration=name == "calibration",
                        tasks_sha256=hashlib.sha256((case / "tasks.jsonl").read_bytes()).hexdigest())
        write(case / "protocol.json", protocol)
        source = case / "source"
        native = args.author_repo.parent
        quote = shlex.quote
        script = ["#!/usr/bin/env bash", "set -euo pipefail",
                  "source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh >/dev/null",
                  f"export PSRL_WORKSPACE={quote(str(REPO))}",
                  "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2",
                  f"export CPATH={quote(str(native / 'cpython311/Include'))}",
                  f"export TRITON_CACHE_DIR={quote(str(native / 'triton-cache'))}",
                  "export CUDA_HOME=/usr/local/cuda",
                  "export DOCKER_HOST=unix:///tmp/psrl-vision-docker-20261129/docker.sock",
                  "export PSRL_RLINF_NODE_GPU_BUDGET=4",
                  f"export RLINF_CODE_WORKING_DIR={quote(str(source / 'rlinf-author/rlinf'))}",
                  "export PYTHONPATH=" + quote(":".join(map(str, (source / "rlinf-author", source, native / "megatron", native / "reshard")))),
                  "unset DOCKER_CONTEXT RAY_ADDRESS", f"cd {quote(str(case))}",
                  "exec " + shlex.join([str(native / "native311/bin/python"), "-u", str(source / "run_rlinf_science_dynamic.py"),
                                         "--root", str(case), "--arms", *arms]), ""]
        (case / "launch.sh").write_text("\n".join(script))
        cases.append(case)
    expected = json.loads((cases[0] / "protocol.json").read_text())["source_manifest"]
    for case in cases:
        if expected != json.loads((case / "protocol.json").read_text())["source_manifest"]:
            raise ValueError("The study cases were prepared from different source contents.")
    harness_after = manifest(SCRIPTS)
    if harness_after != harness_before:
        raise ValueError("The experiment scripts changed during preparation.")
    supervisor = root / "supervisor-source"
    supervisor.mkdir()
    for filename in ("run_native_dynarl_study.py", "summarize_native_dynarl.py", "native_dynarl_runtime.py", "native_dynarl_policy.py"):
        shutil.copy2(SCRIPTS / filename, supervisor / filename)
    write(root / "plan.json", {"cases": [str(p) for p in cases], "node": args.node, "author_commit": COMMIT,
          "groups_per_step": 48, "steps": [2, 10], "calibration_steps": 2,
          "max_total_s": 43200, "max_short_arm_s": 3000, "max_long_arm_s": 6000,
          "attempts_per_arm": 1, "arms": ["dynarl_native", "env_full", "command_static", "episode_static"],
          "source": "Current worktree frozen before launch. All three case source manifests are identical.",
          "scope": "Resident native Science tools and Algorithm 1 reconstruction versus complete Env on common native Megatron/vLLM.",
          "limits": "Not full paper reproduction. Local predictor, TP=1, Algorithm 2 excluded. No production SMG/NIXL.",
          "lifecycle": "Native 8 resident containers, Env command/full up to 16 resettable containers, episode up to 8 per-trajectory containers.",
          "stop": "First failure, insufficient profile coverage, root STOP marker or total deadline stops the queue.",
          "supervisor_manifest": manifest(supervisor), "harness_manifest": harness_before})
    (root / "experiment-summary.md").write_text("# DynaRL 与完整 Env 对照\n\n实验已准备，结果尚未产生。完成或停止后由后台监督器自动汇总。\n\n[实验计划](plan.json) · [后台状态](status.json)\n")
    print(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, required=True)
    parser.add_argument("--node", required=True)
    main(parser.parse_args())
