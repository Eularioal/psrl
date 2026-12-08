"""Freeze current Science code for a bounded native tool migration probe."""

import argparse
import hashlib
import json
import shlex
import shutil
from pathlib import Path

from experiment_source import manifest
from prepare_rlinf_science_dynamic import REPO, SCRIPTS, write
from prepare_rlinf_science_dynamic import main as prepare_native


def main(args):
    args.steps = 2
    prepare_native(args)
    root = args.output.resolve()
    source = root / "source"
    names = (
        "paper_native_tool_pool.py",
        "paper_science_tool_worker.py",
        "paper_schedule_execution.py",
        "probe_paper_tool_migration.py",
        "native_owned_cleanup.py",
    )
    for filename in names:
        shutil.copy2(SCRIPTS / filename, source / filename)
    settings = json.loads((root / "rlinf_dynamic/tools.json").read_text())
    settings.update(gpus=[4, 5, 6], output=str(root / "probe/episodes"), tag=root.name)
    (root / "probe/episodes").mkdir(parents=True)
    source_manifest = manifest(source)
    settings["versions"] = dict(
        model="science-checkpoint-v1",
        code=hashlib.sha256(json.dumps(source_manifest, sort_keys=True).encode()).hexdigest(),
        data=hashlib.sha256(json.dumps(manifest(root / "datasets"), sort_keys=True).encode()).hexdigest(),
    )
    write(root / "probe/settings.json", settings)
    write(
        root / "probe/protocol.json",
        dict(
            source_manifest=source_manifest,
            slots=2,
            max_probe_s=400,
            author_commit=settings["author_commit"],
            versions=settings["versions"],
            gpu_indices=settings["gpus"],
            scope="Native RLinf tool migration. Two Science commands, zero PSRL policy training steps.",
        ),
    )
    quote = shlex.quote
    native = args.author_repo.parent
    python = native / "native311/bin/python"
    preflight = (
        'from pathlib import Path; from run_rlinf_science_dynamic import queue_preflight; queue_preflight(Path("."))'
    )
    script = [
        "#!/usr/bin/env bash",
        "set -uo pipefail",
        "source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh >/dev/null",
        f"export PSRL_WORKSPACE={quote(str(REPO))}",
        "export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1",
        f"export CPATH={quote(str(native / 'cpython311/Include'))}",
        "export CUDA_HOME=/usr/local/cuda DOCKER_HOST=unix:///tmp/psrl-vision-docker-20261129/docker.sock",
        "export PSRL_RLINF_NODE_GPU_BUDGET=8",
        "unset DOCKER_CONTEXT RAY_ADDRESS",
        f"export RLINF_CODE_WORKING_DIR={quote(str(source / 'rlinf-author/rlinf'))}",
        "export PYTHONPATH="
        + quote(":".join(map(str, (source / "rlinf-author", source, native / "megatron", native / "reshard")))),
        f"cd {quote(str(root))}",
        "exec 9>/tmp/psrl-vision-startup-optimized-20261130.lock",
        "flock -n 9 || exit 75",
        f"{quote(str(python))} -c {quote(preflight)} || exit 76",
        f"{quote(str(python))} poll-runtime.py prepare || exit 77",
        f"timeout -k 30 400 {quote(str(python))} -u source/probe_paper_tool_migration.py"
        " --settings probe/settings.json",
        "probe_exit=$?",
        'echo "$probe_exit" > probe/exit-code.txt',
        f"{quote(str(python))} poll-runtime.py cleanup",
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader > probe/release-processes.txt",
        "nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader > probe/release-gpus.txt",
        'exit "$probe_exit"',
        "",
    ]
    (root / "launch-probe.sh").write_text("\n".join(script))
    shutil.copy2(Path(__file__), root / "prepare-probe.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--author-repo", type=Path, required=True)
    parser.add_argument("--node", required=True)
    main(parser.parse_args())
